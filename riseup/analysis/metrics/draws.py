"""A registered metric under many people-resampling draws at once: every draw's value in one pass.

A **draw** of ``analysis.bootstrap`` is a row of weights, one per row scored: how many times the row's person was
drawn. A draw's **value** is the metric's own function (``registry.Metric.fn``) on the rows the draw holds, those of
positive weight, with their weights; NaN where the function raises ``ValueError`` (a draw holding one class:
undefined, as the experiments' tables count it). :func:`value` is that definition, one draw at a time.

:func:`values` gives every draw's value at once. A ``sklearn.metrics`` call spends most of its time checking its
inputs, about a millisecond whatever their size, so a thousand draws scored one call each take about a second, and
permutation importance scores its predictions once per input and repeat. The metrics it is scored by are the
selection metrics that read the scores alone; for all of them but two (:data:`VECTORISED`) the draws are scored
together: the rows are sorted once, and the draws are taken a chunk at a time, at most :data:`CHUNK_ELEMENTS`
draw-by-row elements per array, so the memory held stays bounded whatever the number of draws.

- **AUROC**, and each class of the macro one-vs-rest AUROC, is the Mann-Whitney count: each positive row's weight
  times the negative weight scored below it, counted twice, plus the negative weight tied with it, summed and
  divided by twice the product of the two classes' weights. A tie counts one half, as the area under the ROC
  curve counts it. With whole-number weights every sum is a whole number, held exactly, so the value is the exact
  ratio rounded once; scikit-learn's trapezoid over the curve is the same quantity with rounding along the way.
- **Average precision** is scikit-learn's step sum over the groups of tied scores, taken from the highest score
  down: each group's gain in recall times the precision at it.
- **The Brier score, the log loss, MAE, MSE and RMSE** are weighted means of a per-row term computed once (the log
  loss's probability clipped to [eps, 1 - eps], as scikit-learn clips it); **R²** is one minus the weighted sum of
  squared errors over the weighted sum of squares about the draw's own weighted mean.

The vectorised form is used only where it covers the rows: float64 scores and whole-number or float64 targets,
all finite (scikit-learn computes in float32 on float32 scores, and whole numbers of a narrow type would wrap in a
difference); the targets 0 and 1 (or a multiclass task's class indices); the scores in [0, 1] for a metric of
probabilities; and, for a multiclass task, each row's probabilities summing to 1 as the metric's function tests
it: ``numpy.allclose`` for the macro one-vs-rest AUROC (which takes three classes or more, as scikit-learn's does),
a relative tolerance of the square root of the float epsilon for the log loss, under which scikit-learn warns.
Elsewhere :func:`value` scores every draw. A draw the form does
not cover is scored by :func:`value` too, so it takes the metric's own value, NaN where that is undefined: one
holding no row, one missing a class for a ranking metric (AUROC, average precision), one whose target is constant
for R² or has a standard deviation under a hundredth of its mean (each difference from the mean then keeps too few
digits for the two orders of sums to agree), and any whose vectorised value is not finite. Any other metric is scored by :func:`value`, draw by draw: a decision (at a
threshold or at the most probable class) or a calibration reading, which no importance is scored by, and the two
selection metrics without a form. The concordance counts, under each draw, the weighted pairs of different
targets that the predictions order alike, which no one sort of the rows gives. One class against the rest
(``auroc_ovr:<class>``) has the binary AUROC's function, which reads that class's scores only once its caller has
reduced the task to the class, so it is left to the function as called.

A vectorised value is the same quantity computed in another order of floating-point operations: a sum over the
rows includes a draw's rows of weight zero, which :func:`value` drops before the metric's own sum, so a draw's
value can differ from :func:`value`'s in the last bits: relative to the value's size, since a weighted mean of
large terms (squared errors of a daily step count) carries its rounding at that scale.
``tests/analysis/test_metric_draws.py`` holds every form within :data:`TOLERANCE` of :func:`value` on the same
weights, relative to the larger of 1 and the value, with tied scores, rows of weight zero, draws holding one
class, probabilities cast from float32 and large regression targets.
"""

from __future__ import annotations

import typing as t

import numpy as np

from riseup.analysis.metrics.registry import Metric
from riseup.models import schema

__all__ = ["CHUNK_ELEMENTS", "TOLERANCE", "VECTORISED", "value", "values"]

#: The most draw-by-row elements one array of a chunk holds (float64: 8 MiB). A chunk of draws holds a few such
#: arrays at once (the draws' weights in the order of the scores, and each class's share of them), so the memory a
#: call holds beyond the weights it is given stays near a few tens of MiB whatever the number of draws.
CHUNK_ELEMENTS: int = 2**20

#: How far a vectorised value may lie from :func:`value`'s, relative to the larger of 1 and the value:
#: ``|vectorised - value| <= TOLERANCE * max(1, |value|)``. Measured differences stay within a few float64 epsilons
#: of the value (4.4e-16 relative); the bound leaves room for longer sums, and is absolute (1e-12) for a value of
#: at most 1, such as an AUROC or an R² near 0.
TOLERANCE: float = 1e-12

#: Scores one chunk of draws: ``(n_chunk, n_rows)`` weights -> (each draw's value, which draws to score one at a
#: time instead).
_Chunk = t.Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


def value(metric: Metric, y_true: np.ndarray, y_score: np.ndarray, sample_weight: np.ndarray | None = None) -> float:
    """One draw's value (module docstring): the metric on the rows of positive weight, NaN where it is undefined.

    Parameters
    ----------
    metric : registry.Metric
        A registered metric with a function (not model-reported) that reads no threshold and no other rung's
        predictions.
    y_true, y_score : numpy.ndarray
        As ``metric.fn`` reads them.
    sample_weight : numpy.ndarray, optional
        One weight per row; ``None`` for the rows as they are (the score over everyone).

    Returns
    -------
    float
        NaN where ``metric.fn`` raises ``ValueError``.
    """
    y, s, weights = y_true, y_score, sample_weight
    if weights is not None:
        keep = weights > 0
        y, s, weights = y[keep], s[keep], weights[keep]
    try:
        return float(metric.fn(y, s, sample_weight=weights, threshold=None))
    except ValueError:  # a draw holding one class: undefined, as the experiments' tables count it
        return float("nan")


def values(metric: Metric, y_true: np.ndarray, y_score: np.ndarray, weights: np.ndarray, *,
           chunk_elements: int = CHUNK_ELEMENTS) -> np.ndarray:
    """Every draw's value (module docstring): vectorised where the metric has a form and it covers the rows, else
    :func:`value` per draw.

    Parameters
    ----------
    metric : registry.Metric
        As :func:`value`.
    y_true, y_score : numpy.ndarray
        As ``metric.fn`` reads them, one entry (or score row) per row.
    weights : numpy.ndarray
        ``(n_draws, n_rows)``: each draw's weights (``bootstrap.stratified_cluster_weights``).
    chunk_elements : int
        The most draw-by-row elements one array of a chunk holds (:data:`CHUNK_ELEMENTS`).

    Returns
    -------
    numpy.ndarray
        ``(n_draws,)`` float64: draw *b*'s value equals ``value(metric, y_true, y_score, weights[b])`` to within
        rounding, :data:`TOLERANCE` relative to the larger of 1 and the value (module docstring).

    Raises
    ------
    ValueError
        Weights that are not one row of one weight per row scored for each draw.
    """
    weights = np.asarray(weights, dtype="float64")
    if weights.ndim != 2 or weights.shape[1] != len(y_true) or len(y_score) != len(y_true):
        raise ValueError(f"draws' weights of shape {weights.shape} for {len(y_true)} target(s) and {len(y_score)} "
                         "score(s): one weight per row scored, per draw")
    n_draws, n_rows = weights.shape
    out = np.empty(n_draws, dtype="float64")
    score = _vectorised(metric, np.asarray(y_true), np.asarray(y_score))
    if score is None or n_rows == 0 or not weights.min(initial=0.0) >= 0:  # a NaN or negative weight: one at a time
        for b in range(n_draws):
            out[b] = value(metric, y_true, y_score, weights[b])
        return out
    step = max(1, int(chunk_elements) // n_rows)
    for start in range(0, n_draws, step):
        chunk = np.ascontiguousarray(weights[start:start + step])  # a gather along the rows reads each draw in place
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            got, alone = score(chunk)
        out[start:start + len(chunk)] = got
        for b in np.flatnonzero(alone | ~np.isfinite(got)):
            out[start + b] = value(metric, y_true, y_score, chunk[b])
    return out


# --- what a form covers -----------------------------------------------------------------------------


def _finite(y: np.ndarray, s: np.ndarray) -> bool:
    """Float64 scores and whole-number or float64 targets, all finite: the forms compute in float64, as the
    metric's function does on these types, and a difference of whole numbers of a narrow type cannot wrap."""
    return (s.dtype == np.float64 and (y.dtype == np.float64 or np.issubdtype(y.dtype, np.integer))
            and bool(np.isfinite(s).all()) and bool(np.isfinite(y).all()))


def _binary(y: np.ndarray, s: np.ndarray) -> bool:
    """A binary task's rows: one finite score per row, the targets 0 and 1."""
    return s.ndim == 1 and y.ndim == 1 and _finite(y, s) and bool(np.isin(y, (0, 1)).all())


def _probabilities(s: np.ndarray) -> bool:
    return bool(((s >= 0) & (s <= 1)).all())


def _multiclass(y: np.ndarray, s: np.ndarray, *, min_classes: int) -> bool:
    """A multiclass task's rows: an ``(n, k)`` probability array of at least ``min_classes`` columns, the targets
    class indices. Whether the rows sum to 1 is each metric's own test (:func:`_sums_for_auroc`,
    :func:`_sums_for_log_loss`)."""
    if s.ndim != 2 or y.ndim != 1 or s.shape[1] < min_classes or not _finite(y, s) or not _probabilities(s):
        return False
    return bool(np.isin(y, np.arange(s.shape[1])).all())


def _sums_for_auroc(s: np.ndarray) -> bool:
    """Rows summing to 1 as scikit-learn's multiclass AUROC requires (``numpy.allclose``, else it refuses): loose
    enough for probabilities cast from float32, whose rows sum to 1 within about 1e-7."""
    return bool(np.allclose(1, s.sum(axis=1)))


def _sums_for_log_loss(s: np.ndarray) -> bool:
    """Rows summing to 1 as scikit-learn's log loss tests them (a relative tolerance of the square root of the float
    epsilon, else it warns and goes on): rows it would warn about are scored one draw at a time, with its warning."""
    return bool(np.isclose(s.sum(axis=1), 1.0, rtol=np.sqrt(np.finfo("float64").eps)).all())


def _regression(y: np.ndarray, s: np.ndarray) -> bool:
    return s.ndim == 1 and y.ndim == 1 and _finite(y, s)


# --- the pieces the forms share ---------------------------------------------------------------------


def _mann_whitney(y01: np.ndarray, s: np.ndarray) -> _Chunk:
    """The AUROC of one class against the rest under each draw (module docstring), and the draws missing a class.

    The negatives are sorted once; under each draw, the running sum of their weights gives, for each positive, the
    negative weight scored below it and at or below it (found once by ``searchsorted``), and twice the pairs it
    wins is their sum. A draw's positives are read in any order, so only the negatives are sorted."""
    positive = np.flatnonzero(y01)
    negative = np.flatnonzero(~y01)
    negative = negative[np.argsort(s[negative], kind="stable")]
    ranked = s[negative]
    below = np.searchsorted(ranked, s[positive], side="left")
    upto = np.searchsorted(ranked, s[positive], side="right")

    def score(chunk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        running = np.empty((len(chunk), len(negative) + 1))
        running[:, 0] = 0.0
        np.cumsum(np.take(chunk, negative, axis=1), axis=1, out=running[:, 1:])
        wins = np.take(chunk, positive, axis=1)
        pairs = (wins * (np.take(running, below, axis=1) + np.take(running, upto, axis=1))).sum(axis=1)
        positives, negatives = wins.sum(axis=1), running[:, -1]
        return pairs / (2.0 * positives * negatives), (positives <= 0) | (negatives <= 0)

    return score


def _weighted_mean(term: np.ndarray, chunk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    total = chunk.sum(axis=1)
    return (chunk * term).sum(axis=1) / total, total <= 0


# --- the forms --------------------------------------------------------------------------------------


def _auroc(y: np.ndarray, s: np.ndarray) -> _Chunk | None:
    return _mann_whitney(y == 1, s) if _binary(y, s) else None


def _auprc(y: np.ndarray, s: np.ndarray) -> _Chunk | None:
    """Average precision: the rows sorted from the highest score down once, each group of tied scores one
    threshold, as scikit-learn's ``precision_recall_curve`` has them."""
    if not _binary(y, s):
        return None
    order = np.argsort(s, kind="stable")[::-1]
    ranked = s[order]
    starts = np.flatnonzero(np.r_[True, ranked[1:] != ranked[:-1]])
    tied = len(starts) < len(order)
    positive = (y[order] == 1).astype("float64")

    def score(chunk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        weight = np.take(chunk, order, axis=1)
        hits = weight * positive
        if tied:
            weight, hits = np.add.reduceat(weight, starts, axis=1), np.add.reduceat(hits, starts, axis=1)
        tps, decided = np.cumsum(hits, axis=1), np.cumsum(weight, axis=1)
        precision = np.divide(tps, decided, out=np.zeros_like(tps), where=decided != 0)
        gain = np.diff(tps / tps[:, -1:], axis=1, prepend=0.0)
        return (gain * precision).sum(axis=1), (tps[:, -1] <= 0) | (decided[:, -1] - tps[:, -1] <= 0)

    return score


def _brier(y: np.ndarray, s: np.ndarray) -> _Chunk | None:
    if not (_binary(y, s) and _probabilities(s)):
        return None
    term = (y.astype("float64") - s) ** 2
    return lambda chunk: _weighted_mean(term, chunk)


def _clipped_loss(p: np.ndarray) -> np.ndarray:
    """``-log(p)``, ``p`` clipped to [eps, 1 - eps] as scikit-learn's log loss clips it."""
    eps = np.finfo("float64").eps
    return -np.log(np.clip(p, eps, 1 - eps))


def _log_loss(y: np.ndarray, s: np.ndarray) -> _Chunk | None:
    if not (_binary(y, s) and _probabilities(s)):
        return None
    term = np.where(y == 1, _clipped_loss(s), _clipped_loss(1 - s))
    return lambda chunk: _weighted_mean(term, chunk)


def _log_loss_multiclass(y: np.ndarray, s: np.ndarray) -> _Chunk | None:
    if not (_multiclass(y, s, min_classes=2) and _sums_for_log_loss(s)):
        return None
    term = _clipped_loss(s[np.arange(len(y)), y.astype(np.int64)])
    return lambda chunk: _weighted_mean(term, chunk)


def _auroc_ovr_macro(y: np.ndarray, s: np.ndarray) -> _Chunk | None:
    """Three classes or more: with two columns scikit-learn reads the task as binary and refuses the scores."""
    if not (_multiclass(y, s, min_classes=3) and _sums_for_auroc(s)):
        return None
    per_class = [_mann_whitney(y == k, s[:, k]) for k in range(s.shape[1])]

    def score(chunk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        found = [one(chunk) for one in per_class]
        return (np.stack([auc for auc, _ in found], axis=1).mean(axis=1),
                np.logical_or.reduce([alone for _, alone in found]))

    return score


def _mae(y: np.ndarray, s: np.ndarray) -> _Chunk | None:
    if not _regression(y, s):
        return None
    term = np.abs(s - y)
    return lambda chunk: _weighted_mean(term, chunk)


def _mse(y: np.ndarray, s: np.ndarray) -> _Chunk | None:
    if not _regression(y, s):
        return None
    term = (y - s) ** 2
    return lambda chunk: _weighted_mean(term, chunk)


def _rmse(y: np.ndarray, s: np.ndarray) -> _Chunk | None:
    mse = _mse(y, s)
    if mse is None:
        return None

    def score(chunk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        found, alone = mse(chunk)
        return np.sqrt(found), alone

    return score


#: R² is scored one draw at a time where the draw's target has a mean more than this many standard deviations
#: from 0 (:func:`_r2`): each difference from the mean then keeps fewer digits than :data:`TOLERANCE` needs.
_NARROW: float = 100.0


def _r2(y: np.ndarray, s: np.ndarray) -> _Chunk | None:
    if not _regression(y, s):
        return None
    y = y.astype("float64")
    squared = (y - s) ** 2

    def score(chunk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        total = chunk.sum(axis=1)
        mean = (chunk * y).sum(axis=1) / total
        spread = (chunk * (y - mean[:, None]) ** 2).sum(axis=1)
        held = chunk > 0
        constant = np.where(held, y, np.inf).min(axis=1) == np.where(held, y, -np.inf).max(axis=1)
        # A target whose spread is small beside its mean (a standard deviation under a hundredth of it) loses digits
        # in each difference from the mean, differently in another order of sums: scored one draw at a time.
        narrow = spread * _NARROW**2 < total * mean**2
        return 1.0 - (chunk * squared).sum(axis=1) / spread, (total <= 0) | constant | narrow

    return score


#: (metric, task kind) -> its vectorised form: the selection metrics that read the scores alone, which are what
#: permutation importance is scored by (``riseup.run.explain.scoring_for``). A form takes the targets and scores
#: as the metric's function reads them and returns ``None`` where it does not cover them (module docstring).
VECTORISED: dict[tuple[str, str], t.Callable[[np.ndarray, np.ndarray], _Chunk | None]] = {
    ("auroc", schema.BINARY): _auroc,
    ("auprc", schema.BINARY): _auprc,
    ("brier", schema.BINARY): _brier,
    ("log_loss", schema.BINARY): _log_loss,
    ("auroc_ovr_macro", schema.MULTICLASS): _auroc_ovr_macro,
    ("log_loss", schema.MULTICLASS): _log_loss_multiclass,
    ("mae", schema.REGRESSION): _mae,
    ("mse", schema.REGRESSION): _mse,
    ("rmse", schema.REGRESSION): _rmse,
    ("r2", schema.REGRESSION): _r2,
}


def _vectorised(metric: Metric, y: np.ndarray, s: np.ndarray) -> _Chunk | None:
    """The metric's vectorised form on these rows, or ``None``: no form, or a form that does not cover them.

    A metric is matched by its name and its one task kind, and a per-class metric (``auroc_ovr:<class>``, whose
    function is the binary AUROC's) never is."""
    if metric.one_vs_rest is not None or len(metric.kinds) != 1:
        return None
    form = VECTORISED.get((metric.name, metric.kinds[0]))
    return None if form is None else form(y, s)
