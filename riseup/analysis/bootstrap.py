"""Resampling as weights: the bootstrap draws behind every experiment interval.

A **bootstrap draw** resamples the people scored, with replacement, and
recomputes the metric on the draw; the spread of the draws is the interval.
Drawing a person twice is the
same computation as giving their rows weight 2, so a draw is represented here as
**integer weights**, one per row, and every metric takes them as
``sample_weight`` (``sklearn.metrics`` treats integer weights exactly as
repeated rows; ``tests/analysis/test_metrics.py`` holds that). The metric code
is then the same for the estimate and for every draw.

Two ways of drawing:

- :func:`stratified_cluster_weights` -- resample **clusters** (people) within
  each **stratum**, keeping each stratum's count. Used for every metric over
  scores: a fold's draw always holds every class, so AUROC is always defined,
  and a person's rows -- every set membership of a reused control, every
  session of theirs at ``level`` ``session`` -- move together. The cluster is
  the participant at every level.
- :func:`cluster_strata` -- the stratum of each cluster, one definition per
  target kind. For ``value`` there is none: every person is in one
  stratum; nor for ``none`` (a clustering task with no
  labelling: no class to keep the count of). For ``classes`` it is the **set of classes
  the person holds**, encoded as an integer bitmask over the class indices
  (``sum(1 << k)``). At ``level`` ``participant`` a person holds one class, so
  the bitmask maps the class index monotonically (binary: 1 negative, 2
  positive) and ``np.unique`` orders the strata as the class index did: the
  draws are bit-identical to stratifying by class.
- :func:`cluster_weights` -- resample clusters with no strata. Used for the
  matched-pairs concordance, which is an average over **sets**.

**No interval where no draw can differ from the sample.** Each stratum keeps its
count in every draw, so a stratum of one cluster gives it weight 1 in every
draw. Where every stratum the statistic reads holds one cluster, every draw is
the sample itself, and its percentile interval would have width zero, which
reads as certainty. :func:`can_vary` says whether a draw can differ, and every
interval drawn from these weights has NaN bounds where it cannot; the estimate
is reported as it is (``docs/developer/analysis/developer-guide/architecture.md`` §4.1).
The draws themselves are left alone: constant draws are legitimate where a draw
can vary (an AUROC of 1.0 on a large, perfectly separated fold), and NaN draws
would be counted as undefined.

**The mean over rounds.** A statistic read in several rounds, each on its own
people (the outer folds of a cross-validation), is reported as the mean of the
rounds' estimates, never as one estimate on the pooled rows, since each round's
model is calibrated on its own. Its interval is :func:`mean_of_rounds`': the
percentile interval of the per-draw means over rounds. The one definition,
read by the experiments' tables and by a pooled explanation.

That **people interval** holds each round's model fixed and treats the rounds
as independent. In cross-validation they are not: each part is scored by one
round and trains every other round's model, so the rounds' values move
together, and the people interval is narrower than the spread of the procedure
that made them. :func:`corrected_t_interval` is a second reading beside it, not
a replacement: Nadeau and Bengio's corrected resampled t interval on the
rounds' values, which estimates the uncertainty of the procedure's expected
score, the variation across training runs included. It is wider, and noisy with
K - 1 degrees of freedom. It is a function of the per-round values every record
already holds, so it is computed whenever it is read and stored nowhere.

**No corrected interval where the rounds agree exactly.** Where every round's value
is one value (``models.schema.scores_tie`` between the smallest and the largest:
equal, or one score stored as two floats), the rounds' sample variance is zero and
the t interval has no spread to estimate: its bounds are NaN, as the people
interval's are where no draw can differ (above), and for the same reason, since an
interval of width zero reads as certainty. It is the t distribution's own limit:
``scipy.stats.t`` takes a positive scale only, and gives NaN at a scale of 0. The
trivial baseline's AUROC of 0.5 in every round is the common case.
"""

from __future__ import annotations

import typing as t
import zlib

import numpy as np

from riseup.models import schema

__all__ = [
    "can_vary",
    "cluster_strata",
    "cluster_weights",
    "corrected_t_interval",
    "draw_seed",
    "mean_of_rounds",
    "percentile_interval",
    "stratified_cluster_weights",
]


def draw_seed(seed: int, *parts: object) -> np.random.Generator:
    """A generator seeded by ``seed`` and a description of what is drawn.

    The same (seed, description) always gives the same draws, whatever else
    was computed before -- so two rungs scored on the same people are resampled
    identically, which is what makes a paired difference paired.
    """
    words = [zlib.crc32(repr(p).encode("utf-8")) for p in parts]
    return np.random.default_rng([int(seed), *words])


def _counts(n_members: int, n_draws: int, rng: np.random.Generator) -> np.ndarray:
    """(n_draws, n_members) counts of how often each member is drawn, ``n_members`` draws each."""
    picks = rng.integers(0, n_members, size=(n_draws, n_members))
    flat = picks + (np.arange(n_draws)[:, None] * n_members)
    return np.bincount(flat.ravel(), minlength=n_draws * n_members).reshape(n_draws, n_members)


def _class_set(clusters: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """``classes``: each row's cluster's set of class indices, as ``sum(1 << k)``."""
    labels = np.asarray(labels).astype(np.int64)
    if labels.size and (labels.min() < 0 or labels.max() > 62):
        raise ValueError("class indices must lie in [0, 62] to be encoded as a bitmask")
    uniq, codes = np.unique(clusters, return_inverse=True)
    masks = np.zeros(len(uniq), dtype=np.int64)
    np.bitwise_or.at(masks, codes, np.left_shift(np.int64(1), labels))
    return masks[codes]


def _one_stratum(clusters: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """``value`` and ``none``: every cluster in one stratum -- people resampled within the fold, no stratum.

    A number names no class to keep the count of, and a task with no labelling
    has none either, so a draw resamples the
    fold's people as one group.
    """
    return np.zeros(len(np.asarray(clusters)), dtype=np.int64)


#: The stratum rule of each target kind (``models.tasks.spec.TARGET_KINDS``; a
#: test holds the two in step). ``order`` is reserved.
_STRATUM_RULES: dict[str, t.Callable[[np.ndarray, np.ndarray], np.ndarray]] = {
    "classes": _class_set, "value": _one_stratum, "none": _one_stratum}


def cluster_strata(clusters: np.ndarray, labels: np.ndarray, *, target_kind: str) -> np.ndarray:
    """One stratum per row: its cluster's stratum under ``target_kind`` (module docstring).

    Parameters
    ----------
    clusters : ndarray
        One cluster label per row (a participant id).
    labels : ndarray
        One target per row: for ``classes``, the class index (an integer).
    target_kind : str
        The task's target kind (``TaskSpec.target_kind``).

    Returns
    -------
    ndarray of int64
        Constant within a cluster.

    Raises
    ------
    ValueError
        A target kind with no stratum rule.
    """
    if target_kind not in _STRATUM_RULES:
        raise ValueError(f"no bootstrap stratum is defined for target kind {target_kind!r}; "
                         f"defined: {sorted(_STRATUM_RULES)}")
    return _STRATUM_RULES[target_kind](np.asarray(clusters), np.asarray(labels))


def stratified_cluster_weights(
    clusters: np.ndarray, strata: np.ndarray, n_draws: int, rng: np.random.Generator
) -> np.ndarray:
    """Row weights for ``n_draws`` draws of clusters within strata.

    Parameters
    ----------
    clusters : ndarray
        One cluster label per row (a participant id).
    strata : ndarray
        One stratum per row (:func:`cluster_strata`), constant within a cluster.
    n_draws : int
    rng : numpy.random.Generator

    Returns
    -------
    ndarray of float64, shape (n_draws, n_rows)
        How many times each row's cluster was drawn in each draw. Each stratum
        keeps its number of clusters in every draw.

    Raises
    ------
    ValueError
        A cluster whose stratum varies across its rows (it has one stratum, or
        the draw would depend on which row was written last).
    """
    uniq, codes = np.unique(clusters, return_inverse=True)
    strata = np.asarray(strata)
    cluster_stratum = np.empty(len(uniq), dtype=strata.dtype)
    cluster_stratum[codes] = strata
    if not np.array_equal(cluster_stratum[codes], strata):
        raise ValueError("a cluster's stratum varies across its rows; each cluster has one stratum")
    weights = np.zeros((n_draws, len(uniq)), dtype="float64")
    for stratum in np.unique(cluster_stratum):
        members = np.flatnonzero(cluster_stratum == stratum)
        weights[:, members] = _counts(len(members), n_draws, rng)
    return weights[:, codes]


def cluster_weights(clusters: np.ndarray, n_draws: int, rng: np.random.Generator) -> np.ndarray:
    """Row weights for ``n_draws`` draws of clusters with no strata; shape (n_draws, n_rows)."""
    uniq, codes = np.unique(clusters, return_inverse=True)
    return _counts(len(uniq), n_draws, rng).astype("float64")[:, codes]


def can_vary(clusters: np.ndarray, strata: np.ndarray | None = None) -> bool:
    """Whether a draw can differ from the sample: some stratum holds two or more distinct clusters.

    Parameters
    ----------
    clusters : ndarray
        The cluster of each row the statistic reads (a participant id, or a
        matched set). These may be fewer than the weights cover: a novelty
        reading over the start holders reads only them, so its draws vary only
        if theirs can.
    strata : ndarray, optional
        Each row's stratum (:func:`cluster_strata`), constant within a cluster.
        ``None`` for :func:`cluster_weights`, which draws every cluster from one
        pool: then two or more clusters can vary.

    Returns
    -------
    bool
        ``False`` where every stratum holds one cluster, or no row is read:
        every draw is then the sample itself, and the interval is NaN (module
        docstring).
    """
    clusters = np.asarray(clusters)
    if strata is None:
        return len(np.unique(clusters)) >= 2
    strata = np.asarray(strata)
    if len(strata) != len(clusters):
        raise ValueError("one stratum per row: clusters and strata differ in length")
    if not len(clusters):
        return False
    _, first = np.unique(clusters, return_index=True)
    _, per_stratum = np.unique(strata[first], return_counts=True)
    return bool(per_stratum.max() >= 2)


def percentile_interval(draws: np.ndarray, alpha: float) -> tuple[float, float]:
    """The percentile interval of the finite draws; ``(nan, nan)`` with none."""
    finite = np.asarray(draws, dtype="float64")
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return float("nan"), float("nan")
    low, high = np.quantile(finite, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(low), float(high)


def mean_of_rounds(estimates: t.Sequence[float], draws: t.Sequence[np.ndarray], varies: t.Sequence[bool],
                   alpha: float) -> tuple[float, float, float]:
    """The mean over rounds of a statistic, and its people-resampling interval (module docstring).

    Parameters
    ----------
    estimates : sequence of float
        Each round's estimate.
    draws : sequence of ndarray
        Each round's bootstrap draws of the statistic, one 1-d array per round, all of one length (draw *b* of
        every round is the same resampling step); length 0 where no draw was made.
    varies : sequence of bool
        Whether each round's draws can differ from its sample (:func:`can_vary`).
    alpha : float
        The interval's level: ``1 - alpha`` is covered.

    Returns
    -------
    tuple of float
        ``(estimate, low, high)``: the mean of the estimates; the percentile interval of the draws' means over
        rounds, a draw where any round's value is not finite left out (:func:`percentile_interval`). The bounds
        are NaN where no round can vary or no draw was made.
    """
    nan = float("nan")
    estimate = float(np.array(list(estimates), dtype="float64").mean())
    arrays = [np.asarray(d, dtype="float64") for d in draws]
    if not arrays or not any(bool(v) for v in varies) or any(a.size == 0 for a in arrays):
        return estimate, nan, nan
    low, high = percentile_interval(np.mean(np.vstack(arrays), axis=0), alpha)
    return estimate, low, high


def corrected_t_interval(values: t.Sequence[float], alpha: float) -> tuple[float, float]:
    """Nadeau and Bengio's corrected resampled t interval for the mean of K cross-validation rounds' values: a
    standard correction for the overlap between the rounds' training sets (Bouckaert and Frank's K-fold form), not an
    exact interval.

    The interval is ``x̄ ± t(1 - alpha/2, K - 1) · sqrt((1/K + 1/(K - 1)) · s²)``, where ``x̄`` is the rounds' mean
    and ``s²`` their sample variance (``ddof=1``). Nadeau and Bengio's correction adds ``n_test/n_train`` to the
    ``1/K`` of the plain t interval, for the correlation between rounds whose training sets overlap; in K-fold
    cross-validation every round tests on one part and trains on the other ``K - 1``, so ``n_test/n_train`` is
    ``1/(K - 1)`` (Bouckaert and Frank's K-fold form). The quantile is ``scipy.stats.t``'s.

    It estimates the uncertainty of the **procedure's** expected score: what the same fitting and choosing would
    give on new data of this size, the variation across training runs included. The people interval
    (:func:`mean_of_rounds`) holds each round's model fixed and leaves that variation out, so this interval is
    usually wider; but it rests on K values (K - 1 degrees of freedom), so it is itself noisy, and where the rounds
    happen to agree it can come out narrower than the people interval. It is a symmetric t interval, not
    range-respecting: for a bounded metric a bound can pass the metric's range (an AUROC's high bound above 1), and
    it is not clipped. It is a second reading beside the people interval, not a replacement for it.

    Parameters
    ----------
    values : sequence of float
        One value per round: each round's metric, or each round's importance.
    alpha : float
        The interval's level: ``1 - alpha`` is covered.

    Returns
    -------
    tuple of float
        ``(low, high)``; ``(nan, nan)`` where there are fewer than two values, any value is not finite, or every
        value is one value (``models.schema.scores_tie`` between the smallest and the largest), whose sample variance
        is zero (module docstring: an interval of width zero reads as certainty).

    References
    ----------
    Nadeau, C. and Bengio, Y. (2003). Inference for the generalization error. *Machine Learning*, 52, 239-281.

    Bouckaert, R. R. and Frank, E. (2004). Evaluating the replicability of significance tests for comparing
    learning algorithms. *Advances in Knowledge Discovery and Data Mining (PAKDD 2004)*, 3-12.
    """
    from scipy import stats

    nan = float("nan")
    x = np.asarray(list(values), dtype="float64")
    k = x.size
    if k < 2 or not np.isfinite(x).all() or bool(schema.scores_tie(float(x.min()), float(x.max()))):
        return nan, nan
    centre = float(x.mean())
    half = float(stats.t.ppf(1.0 - alpha / 2.0, k - 1) * np.sqrt((1.0 / k + 1.0 / (k - 1)) * x.var(ddof=1)))
    return centre - half, centre + half
