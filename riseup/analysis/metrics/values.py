"""The regression metrics: a point prediction scored against a number, registered for the ``regression`` task kind.

A **regression** task's target is a number in the scale's own units (an HDRS
total at a visit); a model's prediction is one number per row in the same
units (``models.schema.OUTPUT_KINDS["regression"]``). The metrics:

=====================  ===========================================  ==========  ==========  ======
metric                 what                                         direction   selectable  spread
=====================  ===========================================  ==========  ==========  ======
``mae``                mean absolute error                          lower       yes         no
``mse``                mean squared error                           lower       yes         no
``rmse``               root mean squared error                      lower       yes         no
``r2``                 coefficient of determination                 higher      yes         yes
``skill``              1 − MSE / MSE of ``dummy_mean``, same rows   higher      no          yes
``mean_error``         mean of (predicted − observed)               none        no          no
``calibration_slope``  least-squares slope of observed on predicted none        no          no
``concordance``        Harrell's C over pairs of different values   higher      yes         no
=====================  ===========================================  ==========  ==========  ======

- **MAE chooses**: it is in the target's own units, and it is not moved
  by the spread of the people scored.
- **Spread-dependent** (``r2``, ``skill``): both divide by an error that grows
  with the target's variance in the people scored, so a sample with a wider
  spread scores higher for the same errors, as AUPRC moves with prevalence.
  Reported on the representative sample where the task names one, otherwise
  on everyone with a note.
- **Calibration readings** (``mean_error``, ``calibration_slope``) have an
  ideal value (0, 1) and no better direction: reported, never chosen on.
  They declare ``greater_is_better=None``.
- **``skill`` is relative** to the ``dummy_mean`` rung's predictions for the
  same rows (``reference_model``), passed as ``y_reference=``. It is not
  selectable: at fit time no other rung's predictions exist.
- **``concordance``** is what a regression's permutation control is read on:
  under a random permutation of the observed values
  its expectation is one half, as AUROC's is, so
  ``analysis.permutation``'s arithmetic holds unchanged.

Every function has the signature
``fn(y_true, y_score, *, sample_weight=None, threshold=None, y_reference=None) -> float``;
``threshold`` is ignored (a regression has none) and ``y_reference`` is read
by ``skill`` only. ``sample_weight`` is how the bootstrap resamples: a person
drawn twice is the same computation as their rows weighted 2
(``analysis.bootstrap``). **A value undefined on the rows given raises**
``ValueError`` (no rows, no weight, a constant target for ``r2``, a constant
prediction for ``calibration_slope``, a perfect reference for ``skill``, every
pair tied on the target for ``concordance``), never a number standing in for
it: the evaluator counts it as undefined.

The functions wrap ``sklearn.metrics`` (``mean_absolute_error``,
``mean_squared_error``, ``root_mean_squared_error``, ``r2_score``), numpy's
weighted mean and covariance, and ``scipy.stats.kendalltau``.
They live here rather than in ``metrics.regression``, whose public
``skill(model_error, control_error)`` and ``masked_mse`` serve the single-run
path, so that a registered name and a helper of the same name cannot be
confused; the registered ``skill`` computes its ratio with that
helper, the one definition of the formula.
"""

from __future__ import annotations

import numpy as np

from riseup.analysis.metrics import regression
from riseup.analysis.metrics.registry import SCORES, Metric
from riseup.analysis.metrics.registry import register
from riseup.models import schema

__all__ = [
    "calibration_slope",
    "concordance",
    "mae",
    "mean_error",
    "mse",
    "r2",
    "rmse",
    "skill",
]

#: The family every regression metric is in: the one a point prediction admits
#: (``models.schema.metrics_apply_to("regression")``).
_REGRESSION_FAMILY = "regression"

#: The rung ``skill`` is relative to: the floor predicting the fit's mean.
SKILL_REFERENCE_MODEL: str = "dummy_mean"


def _arrays(y_true, y_score, sample_weight) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """The observed values, the predictions and the weights as float arrays, refusing what no metric is defined on.

    Raises ``ValueError`` on rows of different lengths, a non-finite value or
    weight, a negative weight, no rows, or no positive weight.
    """
    y = np.asarray(y_true, dtype="float64").ravel()
    s = np.asarray(y_score, dtype="float64").ravel()
    if y.shape != s.shape:
        raise ValueError(f"{y.size} observed value(s) against {s.size} prediction(s)")
    if y.size == 0:
        raise ValueError("no rows to score")
    if not (np.isfinite(y).all() and np.isfinite(s).all()):
        raise ValueError("a regression metric needs finite observed values and predictions")
    if sample_weight is None:
        return y, s, None
    w = np.asarray(sample_weight, dtype="float64").ravel()
    if w.shape != y.shape:
        raise ValueError(f"{w.size} weight(s) for {y.size} row(s)")
    if not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("sample_weight must be finite and non-negative")
    if not (w > 0).any():
        raise ValueError("no row has a positive weight")
    return y, s, w


def _constant(values: np.ndarray, w: np.ndarray | None) -> bool:
    """Whether every row with weight takes one value (exactly, not to rounding)."""
    held = values if w is None else values[w > 0]
    return bool(held.min() == held.max())


def mae(y_true, y_score, *, sample_weight=None, threshold=None, y_reference=None) -> float:
    """Mean absolute error, in the target's units: ``sklearn.metrics.mean_absolute_error``."""
    from sklearn.metrics import mean_absolute_error

    y, s, w = _arrays(y_true, y_score, sample_weight)
    return float(mean_absolute_error(y, s, sample_weight=w))


def mse(y_true, y_score, *, sample_weight=None, threshold=None, y_reference=None) -> float:
    """Mean squared error, in the target's units squared: ``sklearn.metrics.mean_squared_error``."""
    from sklearn.metrics import mean_squared_error

    y, s, w = _arrays(y_true, y_score, sample_weight)
    return float(mean_squared_error(y, s, sample_weight=w))


def rmse(y_true, y_score, *, sample_weight=None, threshold=None, y_reference=None) -> float:
    """Root mean squared error, in the target's units: ``sklearn.metrics.root_mean_squared_error``."""
    from sklearn.metrics import root_mean_squared_error

    y, s, w = _arrays(y_true, y_score, sample_weight)
    return float(root_mean_squared_error(y, s, sample_weight=w))


def r2(y_true, y_score, *, sample_weight=None, threshold=None, y_reference=None) -> float:
    """The coefficient of determination, 1 − SS_res / SS_tot: ``sklearn.metrics.r2_score``.

    SS_tot is the spread of the observed values about their own (weighted) mean
    on these rows, so the value moves with that spread (spread-dependent).

    Raises
    ------
    ValueError
        A constant target: SS_tot is zero and R² undefined. scikit-learn would
        return 1.0 or 0.0 there (``force_finite``), a number standing for
        nothing, so it is refused before the call.
    """
    from sklearn.metrics import r2_score

    y, s, w = _arrays(y_true, y_score, sample_weight)
    if _constant(y, w):
        raise ValueError("R² is undefined on a constant target: every row scored has the same observed value")
    return float(r2_score(y, s, sample_weight=w))


def skill(y_true, y_score, *, sample_weight=None, threshold=None, y_reference=None) -> float:
    """Skill against a reference rung: 1 − MSE(``y_score``) / MSE(``y_reference``) on the same rows.

    ``y_reference`` is the ``dummy_mean`` rung's predictions for the same rows
    (:data:`SKILL_REFERENCE_MODEL`). 0 is *no better than the floor*, 1 a
    perfect prediction; a model worse than the floor scores below 0. The ratio
    is ``metrics.regression.skill``'s, the one definition.

    **R² ≤ skill** wherever both are defined: ``dummy_mean``
    predicts one constant, and no constant has a smaller squared error on these
    rows than their own weighted mean, which is what R² divides by. The two are
    equal only when the floor's constant is exactly that mean, which it is not:
    the floor is fitted on other people (its fit set), and under ``per_person``
    weighting it is fitted on people, not on rows, so it is not the best
    constant even on its own rows. Skill is spread-dependent for R²'s reason.

    Raises
    ------
    TypeError
        No ``y_reference``: a caller's error, not an undefined value.
    ValueError
        The reference is perfect on these rows (its MSE is zero, the ratio
        undefined), or the rows are not scorable (:func:`mse`).
    """
    if y_reference is None:
        raise TypeError(f"skill is relative to the {SKILL_REFERENCE_MODEL!r} rung: pass its predictions for the "
                        "same rows as y_reference=")
    model_error = mse(y_true, y_score, sample_weight=sample_weight)
    reference_error = mse(y_true, y_reference, sample_weight=sample_weight)
    if reference_error == 0:
        raise ValueError(f"skill is undefined: the reference {SKILL_REFERENCE_MODEL!r} predicts these rows exactly")
    return regression.skill(model_error, reference_error)


def mean_error(y_true, y_score, *, sample_weight=None, threshold=None, y_reference=None) -> float:
    """The (weighted) mean of predicted − observed: positive means over-prediction; 0 is calibrated in the mean.

    ``numpy.average``. A calibration reading: reported, never chosen on.
    """
    y, s, w = _arrays(y_true, y_score, sample_weight)
    return float(np.average(s - y, weights=w))


def calibration_slope(y_true, y_score, *, sample_weight=None, threshold=None, y_reference=None) -> float:
    """The least-squares slope of observed on predicted: 1 is calibrated, below 1 predictions too spread out.

    The (weighted) covariance of predicted and observed over the (weighted)
    variance of predicted (``numpy.cov`` with ``aweights``, whose
    normalisation cancels in the ratio, so integer weights are repeated rows).
    A calibration reading: reported, never chosen on.

    Raises
    ------
    ValueError
        A constant prediction: the line has no slope, as a floor's
        predictions are.
    """
    y, s, w = _arrays(y_true, y_score, sample_weight)
    if _constant(s, w):
        raise ValueError("the calibration slope is undefined on a constant prediction: the predictions do not vary")
    covariance = np.cov(s, y, aweights=w)
    return float(covariance[0, 1] / covariance[0, 0])


def concordance(y_true, y_score, *, sample_weight=None, threshold=None, y_reference=None) -> float:
    """Harrell's C: over every pair of rows with different observed values, the share the predictions order alike.

    A pair counts 1 when the row with the larger observed value has the larger
    prediction, 0 when it has the smaller, and **one half when the two
    predictions tie**; pairs tied on the observed value are not counted. With
    weights a pair weighs ``w_i * w_j``, so integer weights are repeated rows
    (the bootstrap's draw). Under a random permutation of the observed values
    its expectation is 0.5: chance, as AUROC's is (for a 0/1 target it *is*
    AUROC). Exact for a continuous target too.

    It is Somers' D of the prediction on the observed value, mapped to [0, 1]:
    ``C = 1/2 + (n_c − n_d) / (2 P)``, with ``n_c − n_d`` (concordant less
    discordant pairs) from ``scipy.stats.kendalltau`` (``τ_b · √((n0 − n1)(n0 − n2))``,
    rounded to the integer it is) and ``P`` the pairs untied on the observed
    value. ``kendalltau`` counts in O(n log n), where ``scipy.stats.somersd``
    builds a dense contingency table that is quadratic in time on continuous
    predictions (2.7 s at 1,000 rows, against 1,000 draws per bootstrap cell).

    Raises
    ------
    TypeError
        A weight that is not a whole number: the weighted pair count is
        defined here for counts (a draw of people), and a fraction is a
        caller's error rather than an undefined value.
    ValueError
        No pair has different observed values (C is undefined), or the rows
        are not scorable.
    """
    from scipy.stats import kendalltau

    y, s, w = _arrays(y_true, y_score, sample_weight)
    if w is not None:
        if not np.array_equal(w, np.round(w)):
            raise TypeError("concordance takes whole-number weights (a draw of people with replacement)")
        counts = w.astype("int64")
        y, s = np.repeat(y, counts), np.repeat(s, counts)
    n = y.size
    pairs = n * (n - 1) // 2
    tied_observed = _tied_pairs(y)
    untied = pairs - tied_observed
    if untied == 0:
        raise ValueError("concordance is undefined: no two rows scored have different observed values")
    tied_predicted = _tied_pairs(s)
    if tied_predicted == pairs:
        return 0.5  # every prediction equal: each untied pair counts one half
    tau = float(kendalltau(s, y, variant="b").statistic)
    net = round(tau * np.sqrt(pairs - tied_predicted) * np.sqrt(untied))
    return 0.5 + net / (2 * untied)


def _tied_pairs(values: np.ndarray) -> int:
    """The number of pairs of rows sharing a value."""
    _, counts = np.unique(values, return_counts=True)
    return int((counts * (counts - 1) // 2).sum())


_R = (schema.REGRESSION,)

for _metric in (
    Metric("mae", _R, False, False, mae, greater_is_better=False, reads=SCORES, family=_REGRESSION_FAMILY,
           description="mean absolute error, in the target's units; the selection metric"),
    Metric("mse", _R, False, False, mse, greater_is_better=False, reads=SCORES, family=_REGRESSION_FAMILY,
           description="mean squared error, in the target's units squared"),
    Metric("rmse", _R, False, False, rmse, greater_is_better=False, reads=SCORES, family=_REGRESSION_FAMILY,
           description="root mean squared error, in the target's units"),
    Metric("r2", _R, False, False, r2, reads=SCORES, family=_REGRESSION_FAMILY, spread_dependent=True,
           description="coefficient of determination; moves with the target's spread"),
    Metric("skill", _R, False, False, skill, reads=SCORES, family=_REGRESSION_FAMILY, selectable=False,
           spread_dependent=True, reference_model=SKILL_REFERENCE_MODEL,
           description="1 - MSE / MSE of the dummy_mean rung on the same rows; moves with the target's spread"),
    Metric("mean_error", _R, False, False, mean_error, greater_is_better=None, reads=SCORES,
           family=_REGRESSION_FAMILY, selectable=False,
           description="mean of predicted - observed; positive is over-prediction; 0 is calibrated"),
    Metric("calibration_slope", _R, False, False, calibration_slope, greater_is_better=None, reads=SCORES,
           family=_REGRESSION_FAMILY, selectable=False,
           description="least-squares slope of observed on predicted; 1 is calibrated"),
    Metric("concordance", _R, False, False, concordance, reads=SCORES, family=_REGRESSION_FAMILY, chance=0.5,
           description="Harrell's C over pairs with different observed values; chance is one half"),
):
    register(_metric)
