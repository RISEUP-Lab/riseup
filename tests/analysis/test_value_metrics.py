"""The regression metrics (``analysis.metrics.values``): values with known answers, weights, undefined cases.

``concordance`` is held against a brute-force pairwise reference on random data
with ties and integer weights, against AUROC on a 0/1 target, and at chance
(one half) under permutations of the observed values. The
registrations for the ``regression`` task kind are held to each metric's
declared properties (:data:`DECLARED`).
"""

from __future__ import annotations

import itertools
import time

import numpy as np
import pytest

from riseup.analysis.metrics import values
from riseup.analysis.metrics import registry
from riseup.models import schema

FUNCTIONS = {
    "mae": values.mae, "mse": values.mse, "rmse": values.rmse, "r2": values.r2,
    "mean_error": values.mean_error, "calibration_slope": values.calibration_slope,
    "concordance": values.concordance,
}


def _brute_concordance(y, s, w=None) -> float:
    """Harrell's C by definition: every ordered pair with y_i < y_j, weighted w_i * w_j, a prediction tie one half."""
    w = np.ones(len(y), dtype="int64") if w is None else np.asarray(w, dtype="int64")
    num = den = 0
    for i in range(len(y)):
        for j in range(len(y)):
            if y[i] < y[j]:
                pair = int(w[i]) * int(w[j])
                den += pair
                num += pair * (2 if s[i] < s[j] else 1 if s[i] == s[j] else 0)
    if den == 0:
        raise ValueError("no pair")
    return num / (2 * den)


def _data(seed=0, n=50):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 30, n).astype(float)
    s = y + rng.normal(0, 5, n)
    w = rng.integers(0, 4, n).astype(float)
    w[0] = 1.0
    return y, s, w


# --- values with known answers --------------------------------------------------------


def test_the_errors_have_their_hand_computed_values():
    y, s = np.array([1.0, 2.0, 3.0, 4.0]), np.array([2.0, 2.0, 1.0, 6.0])  # errors +1, 0, -2, +2
    assert values.mae(y, s) == pytest.approx(5 / 4)
    assert values.mse(y, s) == pytest.approx(9 / 4)
    assert values.rmse(y, s) == pytest.approx(1.5)
    assert values.mean_error(y, s) == pytest.approx(1 / 4)  # positive: over-prediction on the whole
    assert values.r2(y, s) == pytest.approx(1 - 9 / 5)  # SS_res 9, SS_tot 5


def test_calibration_slope_is_the_slope_of_observed_on_predicted():
    s = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    assert values.calibration_slope(2.0 + 0.5 * s, s) == pytest.approx(0.5)
    assert values.calibration_slope(s, s) == pytest.approx(1.0)
    rng = np.random.default_rng(3)
    y, p = rng.normal(size=200), rng.normal(size=200)
    assert values.calibration_slope(y, p) == pytest.approx(np.polyfit(p, y, 1)[0])


def test_skill_is_one_minus_the_ratio_of_squared_errors_against_the_reference():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    s = np.array([1.5, 2.0, 3.0, 3.5])
    floor = np.full(4, 2.0)
    expected = 1 - values.mse(y, s) / values.mse(y, floor)
    assert values.skill(y, s, y_reference=floor) == pytest.approx(expected)
    assert values.skill(y, floor, y_reference=floor) == 0.0
    assert values.skill(y, y, y_reference=floor) == 1.0


def test_r2_is_at_most_skill_against_any_constant_reference():
    """No constant beats the rows' own mean, which R² divides by."""
    rng = np.random.default_rng(4)
    for _ in range(50):
        y, s = rng.normal(size=30), rng.normal(size=30)
        w = rng.integers(1, 4, 30).astype(float)
        constant = np.full(30, rng.normal())
        assert values.r2(y, s, sample_weight=w) <= values.skill(y, s, sample_weight=w, y_reference=constant) + 1e-12


def test_a_threshold_is_ignored():
    y, s, _ = _data()
    for name, fn in FUNCTIONS.items():
        assert fn(y, s, threshold=0.5) == fn(y, s), name


# --- weights ---------------------------------------------------------------------------


def test_integer_weights_are_the_same_computation_as_repeated_rows():
    """What lets the bootstrap pass a draw as sample_weight."""
    for seed in range(5):
        y, s, w = _data(seed)
        repeated = np.repeat(np.arange(len(y)), w.astype(int))
        reference = s[::-1].copy()
        for name, fn in FUNCTIONS.items():
            assert fn(y, s, sample_weight=w) == pytest.approx(fn(y[repeated], s[repeated]), rel=1e-12), name
        assert values.skill(y, s, sample_weight=w, y_reference=reference) == pytest.approx(
            values.skill(y[repeated], s[repeated], y_reference=reference[repeated]), rel=1e-12)


def test_concordance_refuses_a_weight_that_is_not_a_whole_number():
    y, s, _ = _data()
    with pytest.raises(TypeError, match="whole-number"):
        values.concordance(y, s, sample_weight=np.full(len(y), 0.5))


# --- undefined values raise -------------------------------------------------------------


def test_no_rows_no_weight_or_a_non_finite_value_is_undefined_everywhere():
    for name, fn in FUNCTIONS.items():
        with pytest.raises(ValueError):
            fn(np.array([]), np.array([]))
        with pytest.raises(ValueError):
            fn(np.array([1.0, 2.0]), np.array([1.0, 2.0]), sample_weight=np.zeros(2))
        with pytest.raises(ValueError):
            fn(np.array([1.0, np.nan]), np.array([1.0, 2.0]))
        with pytest.raises(ValueError):
            fn(np.array([1.0, 2.0]), np.array([1.0, 2.0, 3.0]))
        with pytest.raises(ValueError):
            fn(np.array([1.0, 2.0]), np.array([1.0, 2.0]), sample_weight=np.array([1.0, -1.0]))


def test_r2_on_a_constant_target_raises_never_a_number():
    with pytest.raises(ValueError, match="constant target"):
        values.r2(np.full(5, 3.0), np.arange(5.0))
    # Constant among the rows that carry weight: a draw that kept one value only.
    with pytest.raises(ValueError, match="constant target"):
        values.r2(np.array([3.0, 3.0, 9.0]), np.arange(3.0), sample_weight=np.array([1.0, 2.0, 0.0]))


def test_calibration_slope_on_a_constant_prediction_raises_never_a_number():
    with pytest.raises(ValueError, match="constant prediction"):
        values.calibration_slope(np.arange(5.0), np.full(5, 0.1))  # a floor's predictions


def test_skill_against_a_perfect_reference_raises_and_without_one_is_a_caller_error():
    y = np.array([1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="exactly"):
        values.skill(y, y + 1, y_reference=y)
    with pytest.raises(TypeError, match="y_reference"):
        values.skill(y, y)


def test_concordance_with_every_pair_tied_on_the_target_raises():
    with pytest.raises(ValueError, match="different observed values"):
        values.concordance(np.full(4, 2.0), np.arange(4.0))
    with pytest.raises(ValueError, match="different observed values"):
        values.concordance(np.array([1.0]), np.array([0.0]))


# --- concordance -------------------------------------------------------------------------


def test_concordance_is_the_brute_force_pair_count_with_ties_and_integer_weights():
    rng = np.random.default_rng(20261018)
    checked = 0
    for _ in range(600):
        n = int(rng.integers(2, 25))
        y = rng.integers(0, int(rng.integers(1, 6)), n).astype(float)
        s = rng.integers(0, int(rng.integers(1, 6)), n).astype(float) if rng.random() < 0.7 else rng.normal(size=n)
        w = rng.integers(0, 4, n).astype(float)
        try:
            expected = _brute_concordance(y, s, w)
        except ValueError:
            with pytest.raises(ValueError):
                values.concordance(y, s, sample_weight=w)
            continue
        assert values.concordance(y, s, sample_weight=w) == pytest.approx(expected, abs=1e-15)
        assert values.concordance(y, s) == pytest.approx(_brute_concordance(y, s), abs=1e-15)
        checked += 1
    assert checked > 300


def test_concordance_on_a_continuous_target_is_exact():
    rng = np.random.default_rng(7)
    y, s = rng.normal(size=120), rng.normal(size=120)
    assert values.concordance(y, s) == pytest.approx(_brute_concordance(y, s), abs=1e-15)


def test_concordance_on_a_two_valued_target_is_auroc():
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(8)
    y = rng.integers(0, 2, 200).astype(float)
    s = np.round(rng.normal(size=200) + y, 1)  # ties in the prediction
    w = rng.integers(1, 4, 200).astype(float)
    assert values.concordance(y, s) == pytest.approx(roc_auc_score(y, s), abs=1e-12)
    assert values.concordance(y, s, sample_weight=w) == pytest.approx(roc_auc_score(y, s, sample_weight=w), abs=1e-12)


def test_concordance_orders_and_ties():
    y = np.array([1.0, 2.0, 3.0])
    assert values.concordance(y, np.array([0.1, 0.2, 0.3])) == 1.0
    assert values.concordance(y, np.array([0.3, 0.2, 0.1])) == 0.0
    assert values.concordance(y, np.full(3, 7.0)) == 0.5  # a floor: every pair a tie, each one half


def test_concordance_under_every_permutation_of_the_target_averages_one_half_exactly():
    """Its chance level is 0.5, as AUROC's is, so the control's arithmetic holds."""
    y = np.array([1.0, 1.0, 2.0, 4.0, 4.0, 9.0])
    s = np.array([0.3, 0.1, 0.1, 0.9, 0.5, 0.2])
    draws = [values.concordance(y[list(order)], s) for order in itertools.permutations(range(len(y)))]
    assert np.mean(draws) == pytest.approx(0.5, abs=1e-12)


def test_concordance_under_random_permutations_is_centred_on_one_half():
    rng = np.random.default_rng(11)
    y = rng.integers(0, 53, 300).astype(float)  # an HDRS-like total, with ties
    s = y + rng.normal(0, 8, 300)
    draws = np.array([values.concordance(rng.permutation(y), s) for _ in range(2000)])
    assert abs(draws.mean() - 0.5) < 3 * draws.std(ddof=1) / np.sqrt(len(draws))
    assert values.concordance(y, s) > 0.8


def test_concordance_is_not_quadratic():
    """A bootstrap cell computes it 1,000 times on up to a few thousand rows, so it never compares pairs one by
    one."""
    rng = np.random.default_rng(12)
    y, s = rng.normal(size=20_000), rng.normal(size=20_000)  # 2e8 pairs: a pairwise count would take minutes
    start = time.perf_counter()
    values.concordance(y, s, sample_weight=rng.integers(0, 3, 20_000).astype(float))
    assert time.perf_counter() - start < 2.0


# --- registered for the regression task kind -----------------------------------------------

#: name -> (greater_is_better, selectable, spread_dependent, reference_model): each metric's declared properties.
DECLARED = {
    "mae": (False, True, False, None),
    "mse": (False, True, False, None),
    "rmse": (False, True, False, None),
    "r2": (True, True, True, None),
    "skill": (True, False, True, "dummy_mean"),
    "mean_error": (None, False, False, None),
    "calibration_slope": (None, False, False, None),
    "concordance": (True, True, False, None),
}


def test_the_regression_metrics_are_registered():
    assert registry.metric_names(schema.REGRESSION) == sorted(DECLARED)
    for name, (greater, selectable, spread, reference) in DECLARED.items():
        metric = registry.get_metric(name, schema.REGRESSION, output_kind="regression")
        assert (metric.greater_is_better, metric.selectable, metric.spread_dependent, metric.reference_model) == (
            greater, selectable, spread, reference), name
        assert metric.family == "regression" and metric.reads == registry.SCORES, name
        assert not metric.needs_threshold and not metric.prevalence_dependent and not metric.needs_probability
        assert metric.kinds == (schema.REGRESSION,)


def test_a_regression_metric_is_refused_on_a_class_output_and_a_class_metric_on_a_point_prediction():
    for output_kind in ("probability", "score"):
        with pytest.raises(registry.MetricError, match="'regression' metric"):
            registry.get_metric("mae", schema.REGRESSION, output_kind=output_kind)
    with pytest.raises(registry.MetricError, match="admits"):
        registry.get_metric("auroc", schema.BINARY, output_kind="regression")
    with pytest.raises(registry.MetricError, match="does not apply to a regression task"):
        registry.get_metric("auroc", schema.REGRESSION)
    with pytest.raises(registry.MetricError, match="does not apply to a binary task"):
        registry.get_metric("mae", schema.BINARY)
