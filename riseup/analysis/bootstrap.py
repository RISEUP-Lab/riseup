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
is reported as it is (``docs/analysis/developer-guide/architecture.md`` §4.1).
The draws themselves are left alone: constant draws are legitimate where a draw
can vary (an AUROC of 1.0 on a large, perfectly separated fold), and NaN draws
would be counted as undefined.
"""

from __future__ import annotations

import typing as t
import zlib

import numpy as np

__all__ = [
    "can_vary",
    "cluster_strata",
    "cluster_weights",
    "draw_seed",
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
