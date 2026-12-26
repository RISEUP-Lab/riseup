"""A metric under many draws at once (``analysis.metrics.draws``), held to the metric's own function draw by draw.

What it pins, on made-up rows with tied scores and people drawn as the bootstrap draws them, plus draws built by
hand (one holding one class, one holding no row, one whose target is constant, rows of weight zero):

- every vectorised form gives each draw the value ``draws.value`` gives the same weights, within
  ``draws.TOLERANCE`` relative to the larger of 1 and the value, and NaN where it gives NaN, on targets at the
  scale of a daily step count too;
- probabilities cast from float32, whose rows sum to 1 within about 1e-7, are scored together by the macro
  one-vs-rest AUROC, which accepts them, and one draw at a time by the log loss, which warns about them;
- the forms are exactly the selection metrics that read the scores alone but the concordance and one class
  against the rest, which are scored one draw at a time, as are rows a form does not cover (scores outside
  [0, 1], rows not summing to 1, two classes for the macro AUROC, scores that are not float64, a target of a
  narrow whole-number type, a target narrow beside its mean for R²);
- the draws are taken a chunk at a time, the chunk bounded by ``chunk_elements``, and the chunk size moves no value;
- the importance scorer's draws are the vectorised values of the weights it drew, which are the bootstrap's as
  before.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from riseup.analysis import bootstrap, importance
from riseup.analysis.metrics import draws, registry
from riseup.models import schema
from tests.analysis._rows import people

N_ROWS = 240
N_DRAWS = 60


def _metric(name: str, kind: str) -> registry.Metric:
    return registry.get_metric(name, kind, output_kind="regression" if kind == schema.REGRESSION else None)


def _weights(y: np.ndarray, *, classes: bool, rng: np.random.Generator) -> np.ndarray:
    """The bootstrap's draws of people (three rows each), then draws built by hand.

    Draw 0 holds one class (the classes' first only) or, for values, one target; draw 1 holds no row; draw 2
    holds three rows; draw 3 gives weight zero to every other row."""
    clusters = np.arange(len(y)) // 3
    strata = bootstrap.cluster_strata(clusters, y.astype(np.int64) if classes else y,
                                      target_kind="classes" if classes else "value")
    weights = bootstrap.stratified_cluster_weights(clusters, strata, N_DRAWS, rng)
    weights[0] = np.where(y == y[0], weights[0], 0.0) if classes else np.where(y == y[1], 1.0, 0.0)
    weights[1] = 0.0
    weights[2] = 0.0
    weights[2, :3] = [1.0, 2.0, 1.0]
    weights[3, ::2] = 0.0
    return weights


def _binary(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    y = (rng.random(N_ROWS) < 0.3).astype(int)
    s = np.round(np.clip(rng.normal(0.4 + 0.2 * y, 0.2), 0, 1), 2)  # rounded: many ties
    s[:4] = [0.0, 1.0, 0.0, 1.0]  # the log loss's clipping
    return y, s


def _multiclass(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    y = rng.choice(3, N_ROWS, p=[0.5, 0.3, 0.2])
    counts = np.array([rng.multinomial(20, p) for p in rng.dirichlet(np.ones(3), N_ROWS)])
    return y, counts / 20.0  # twentieths: many ties, each row summing to 1


def _values(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    y = np.round(rng.normal(20, 8, N_ROWS))
    return y, np.round(y + rng.normal(0, 4, N_ROWS), 1)


_DATA = {schema.BINARY: _binary, schema.MULTICLASS: _multiclass, schema.REGRESSION: _values}


def _one_at_a_time(metric: registry.Metric, y: np.ndarray, s: np.ndarray, weights: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.array([draws.value(metric, y, s, w) for w in weights])


def _together(metric: registry.Metric, y: np.ndarray, s: np.ndarray, weights: np.ndarray, **kwargs) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return draws.values(metric, y, s, weights, **kwargs)


def _assert_close(got: np.ndarray, expected: np.ndarray) -> None:
    """NaN in the same draws; elsewhere within ``draws.TOLERANCE`` relative to the larger of 1 and the value."""
    assert np.array_equal(np.isnan(got), np.isnan(expected))
    held = ~np.isnan(expected)
    scale = np.maximum(1.0, np.abs(expected[held]))
    assert np.max(np.abs(got[held] - expected[held]) / scale, initial=0.0) <= draws.TOLERANCE


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize(("name", "kind"), sorted(draws.VECTORISED))
def test_every_vectorised_draw_is_the_metrics_own_value_within_rounding(name, kind, seed):
    rng = np.random.default_rng(seed)
    y, s = _DATA[kind](rng)
    weights = _weights(y, classes=kind != schema.REGRESSION, rng=rng)
    metric = _metric(name, kind)
    assert draws._vectorised(metric, y, s) is not None  # the rows are ones the form covers
    expected = _one_at_a_time(metric, y, s, weights)
    got = _together(metric, y, s, weights)
    _assert_close(got, expected)
    assert np.isfinite(expected[4:]).all()  # the bootstrap's draws are all defined
    assert np.isnan(expected[1])  # a draw holding no row is undefined
    if name in {"auroc", "auroc_ovr_macro"}:
        assert np.isnan(got[0])  # a draw holding one class is undefined for the AUROC, as before
    if name == "auprc":
        assert got[0] == expected[0]  # scored one at a time: scikit-learn's own value for one class
    if name == "r2":
        assert np.isnan(got[0])  # and a constant target for R²


@pytest.mark.parametrize("name", ["mae", "mse", "rmse", "r2"])
def test_a_regression_draw_on_daily_step_counts_is_the_metrics_own_value_relative_to_its_size(name):
    rng = np.random.default_rng(0)
    y = np.round(rng.gamma(4, 2000, 3000))  # about 8,000 steps a day: squared errors near 1e6
    s = y + rng.normal(0, 0.3 * y.std(), len(y))
    clusters = np.arange(len(y))
    strata = bootstrap.cluster_strata(clusters, y, target_kind="value")
    weights = bootstrap.stratified_cluster_weights(clusters, strata, 100, rng)
    metric = _metric(name, schema.REGRESSION)
    assert draws._vectorised(metric, y, s) is not None
    _assert_close(_together(metric, y, s, weights), _one_at_a_time(metric, y, s, weights))


def _float32_softmax(rng: np.random.Generator, n: int, k: int) -> np.ndarray:
    """Probabilities as a float32 model returns them (xgboost, torch), cast to float64 as the scored rows hold them:
    each row sums to 1 within about 1e-7, not within the square root of the float epsilon."""
    z = rng.normal(0, 2, (n, k)).astype("float32")
    p = np.exp(z - z.max(axis=1, keepdims=True))
    return (p / p.sum(axis=1, keepdims=True)).astype("float32").astype("float64")


def test_probabilities_cast_from_float32_are_scored_together_by_the_auroc_and_one_at_a_time_by_the_log_loss():
    rng = np.random.default_rng(0)
    s = _float32_softmax(rng, N_ROWS, 4)
    assert np.abs(s.sum(axis=1) - 1).max() > np.sqrt(np.finfo("float64").eps)  # beyond the log loss's test
    y = rng.integers(0, 4, N_ROWS)
    weights = _weights(y, classes=True, rng=rng)
    auroc = _metric("auroc_ovr_macro", schema.MULTICLASS)
    assert draws._vectorised(auroc, y, s) is not None  # scikit-learn's AUROC accepts the rows (numpy.allclose)
    _assert_close(_together(auroc, y, s, weights), _one_at_a_time(auroc, y, s, weights))
    loss = _metric("log_loss", schema.MULTICLASS)
    assert draws._vectorised(loss, y, s) is None  # scikit-learn's log loss warns about them
    np.testing.assert_array_equal(_together(loss, y, s, weights), _one_at_a_time(loss, y, s, weights))


def test_the_forms_are_the_selection_metrics_of_the_scores_but_the_concordance_and_one_class():
    scored_by = set()
    for kind in (schema.BINARY, schema.MULTICLASS, schema.REGRESSION):
        for name in registry.metric_names(kind):
            if "<class>" in name:
                continue
            metric = _metric(name, kind)
            if (metric.selectable and metric.reads == registry.SCORES and not metric.needs_threshold
                    and metric.reference_model is None):
                scored_by.add((name, kind))
    assert set(draws.VECTORISED) == scored_by - {("concordance", schema.REGRESSION)}


@pytest.mark.parametrize(("name", "kind"), [("concordance", schema.REGRESSION), ("auroc_ovr:1", schema.MULTICLASS),
                                            ("accuracy", schema.MULTICLASS), ("mean_error", schema.REGRESSION)])
def test_a_metric_without_a_form_is_scored_one_draw_at_a_time(name, kind):
    rng = np.random.default_rng(0)
    y, s = _DATA[kind](rng)
    weights = _weights(y, classes=kind != schema.REGRESSION, rng=rng)
    metric = _metric(name, kind)
    assert draws._vectorised(metric, y, s) is None
    expected = _one_at_a_time(metric, y, s, weights)
    np.testing.assert_array_equal(_together(metric, y, s, weights), expected)


def test_rows_a_form_does_not_cover_are_scored_one_draw_at_a_time():
    rng = np.random.default_rng(0)
    y, s = _binary(rng)
    weights = _weights(y, classes=True, rng=rng)
    outside = s.copy()
    outside[5] = 1.5  # not a probability: the Brier score refuses it on the draws holding the row
    brier = _metric("brier", schema.BINARY)
    assert draws._vectorised(brier, y, outside) is None
    np.testing.assert_array_equal(_together(brier, y, outside, weights), _one_at_a_time(brier, y, outside, weights))
    classes, scores = _multiclass(rng)
    scores = scores * 0.9  # rows summing to 0.9: scikit-learn warns, so every draw is scored one at a time
    loss = _metric("log_loss", schema.MULTICLASS)
    assert draws._vectorised(loss, classes, scores) is None
    np.testing.assert_array_equal(_together(loss, classes, scores, weights),
                                  _one_at_a_time(loss, classes, scores, weights))
    negative = weights.copy()
    negative[7, 3] = -1.0  # a weight the per-draw definition drops: every draw is scored one at a time
    auroc = _metric("auroc", schema.BINARY)
    np.testing.assert_array_equal(_together(auroc, y, s, negative), _one_at_a_time(auroc, y, s, negative))
    assert draws._vectorised(auroc, y, s.astype("float32")) is None  # scikit-learn computes in float32 on them
    two = np.column_stack([1 - s, s])  # two columns: scikit-learn reads the task as binary and refuses them
    macro = _metric("auroc_ovr_macro", schema.MULTICLASS)
    assert draws._vectorised(macro, y, two) is None
    np.testing.assert_array_equal(_together(macro, y, two, weights), _one_at_a_time(macro, y, two, weights))
    values, predictions = _values(rng)
    mae = _metric("mae", schema.REGRESSION)
    narrow = (np.abs(values).astype("uint8"), np.abs(predictions).round().astype("uint8"))  # differences would wrap
    assert draws._vectorised(mae, *narrow) is None
    np.testing.assert_array_equal(_together(mae, *narrow, weights), _one_at_a_time(mae, *narrow, weights))
    assert draws._vectorised(mae, values.astype("int64"), predictions) is not None  # whole numbers read exactly
    offset = (values + 1e8, predictions + 1e8)  # a mean ten million standard deviations from 0
    r2 = _metric("r2", schema.REGRESSION)
    np.testing.assert_array_equal(_together(r2, *offset, weights), _one_at_a_time(r2, *offset, weights))


def test_the_draws_are_scored_a_bounded_chunk_at_a_time_and_the_chunk_moves_no_value(monkeypatch):
    rng = np.random.default_rng(0)
    y, s = _binary(rng)
    weights = _weights(y, classes=True, rng=rng)
    metric = _metric("auroc", schema.BINARY)
    whole = _together(metric, y, s, weights)
    form = draws.VECTORISED[("auroc", schema.BINARY)]
    seen: list[tuple[int, int]] = []

    def recording(y_, s_):
        score = form(y_, s_)
        return lambda chunk: (seen.append(chunk.shape), score(chunk))[1]

    monkeypatch.setitem(draws.VECTORISED, ("auroc", schema.BINARY), recording)
    small = _together(metric, y, s, weights, chunk_elements=7 * N_ROWS)
    assert seen and max(n for n, _ in seen) == 7 and sum(n for n, _ in seen) == N_DRAWS
    np.testing.assert_array_equal(small, whole)


def test_the_scorers_draws_are_the_vectorised_values_of_the_bootstraps_weights():
    rows = people(30, 1, score=lambda case, rng: round(rng.uniform(0.2, 0.9) if case else rng.uniform(0.0, 0.7), 2))
    start = np.datetime64("2031-01-05")
    rows["window_start"] = [start + np.timedelta64(7 * (i % 3), "D") for i in range(len(rows))]
    rows["window_end"] = rows["window_start"] + np.timedelta64(7, "D")
    scorer = importance.ImportanceScorer(task_kind=schema.BINARY, task_level="participant", metric="auroc",
                                         level="participant", positive_class="case", aggregation="mean_probability",
                                         n_draws=200, seed=3)
    scored = scorer(rows)
    clusters, y, s = scorer._arrays(rows)
    strata = bootstrap.cluster_strata(clusters, y.astype(np.int64), target_kind="classes")
    drawn = bootstrap.stratified_cluster_weights(clusters, strata, 200,
                                                 bootstrap.draw_seed(3, "explain", "auroc", "participant"))
    assert np.array_equal(scorer._weights, drawn)  # the seeds and the weights drawn are the bootstrap's
    one_at_a_time = _one_at_a_time(scorer._metric, y, s, drawn)
    _assert_close(np.array([scored[f"draw_{b:05d}"] for b in range(200)]), one_at_a_time)
    value, reading, _ = scorer.reading(rows)
    assert value == scored["score"] and np.array_equal(reading, draws.values(scorer._metric, y, s, drawn))
