"""Feature effects: ALE with its spread, c-ICE, and which inputs are read.

What it pins, on known answers:

- our ALE equals ``effector``'s, uncentred, on ``effector``'s own equal-width edges, for a single model and for
  each round of a pooled reading, and its spread is ``effector``'s heterogeneity in the effect's units;
- the quantile grid, the distinct-value grid and ``ALEPlot``'s centring match hand computations, and the
  quantile grid's bins shrink for a small round;
- the ALE of a linear model is a straight line with its coefficient's slope;
- the pooled ALE of identical models equals the plain ALE on the pooled units, and a round leaving a bin empty
  writes no curve and is listed;
- units missing the input are left out and counted, the model reading every other input as it is;
- c-ICE lines start at 0 at the grid's first point and reproduce scikit-learn's ``partial_dependence``;
- the default inputs follow the pooled permutation losses, and are refused without them;
- the rows pass ``effects.parquet``'s gate, ALE's and c-ICE's joined into one table without a warning; the loops
  over inputs show ``tqdm`` bars; the prediction count the dry run is given bounds the predictions made.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from riseup.models import explain, registry
from riseup.models.explain import effects, tables
from tests.models.explain import _known

pytest.importorskip("sklearn")
effector = pytest.importorskip("effector")

WIDE = 5000.0  # the input of interest's range: effector widens its last edge by 1e-8, a share 1e-8 / bin width


def _logistic(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def _model(a: float = 2.0, b: float = 1.0):
    """A smooth classifier with an interaction: the probability as an array of one column, and as effector reads it."""

    def array(A: np.ndarray) -> np.ndarray:
        x = A[:, 0] / WIDE
        return _logistic(a * np.sin(3.0 * x) + b * A[:, 1] - 1.5 * x * A[:, 2])

    def predict(frame: pd.DataFrame) -> np.ndarray:
        return array(frame.to_numpy(dtype="float64"))[:, None]

    return array, predict


def _units(n: int, *, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"x": rng.uniform(0.0, WIDE, n), "u": rng.normal(size=n), "v": rng.normal(size=n)})


def _effector_edges_and_curve(X: pd.DataFrame, array, *, n_bins: int, axis_limits=None):
    ale = effector.ALE(X.to_numpy(), array, nof_instances="all", axis_limits=axis_limits)
    ale.fit([0], centering=False, binning_method=effector.axis_partitioning.Fixed(nof_bins=n_bins,
                                                                                    min_points_per_bin=0))
    payload = ale.payload(0)
    edges = np.asarray(payload["limits"], dtype="float64")
    return edges, ale.eval(0, edges, centering=False), payload


def test_our_ale_is_effectors_uncentred_on_its_own_edges_and_its_spread_is_effectors():
    X = _units(600, seed=0)
    array, predict = _model()
    edges, theirs, payload = _effector_edges_and_curve(X, array, n_bins=10)
    found = effects.curve(effects.bin_sums(predict, X, "x", edges, outputs=["case"]))
    np.testing.assert_allclose(found.uncentred[:, 0], theirs, rtol=0, atol=1e-10)
    np.testing.assert_array_equal(found.count, payload["points_per_bin"])
    # effector's heterogeneity is the variance of the secants (local effects over the bin's width)
    np.testing.assert_allclose(found.spread[1:, 0], np.sqrt(payload["bin_variance"]) * (edges[1] - edges[0]),
                               rtol=1e-7, atol=0)
    assert np.isnan(found.spread[0, 0])


def test_each_rounds_ale_is_effectors_for_its_own_model_on_its_own_units():
    rounds = {0: _units(500, seed=1), 1: _units(400, seed=2)}
    models = {0: _model(2.0, 1.0), 1: _model(-1.0, 0.5)}
    pooled = pd.concat(rounds.values(), ignore_index=True).to_numpy()
    limits = np.vstack([pooled.min(axis=0), pooled.max(axis=0)])
    sums = {}
    for part, X in rounds.items():
        edges, theirs, _ = _effector_edges_and_curve(X, models[part][0], n_bins=8, axis_limits=limits.copy())
        if part == 0:
            shared = edges
        np.testing.assert_array_equal(edges, shared)  # one grid, every round read on it
        sums[part] = effects.bin_sums(models[part][1], X, "x", shared, outputs=["case"])
        np.testing.assert_allclose(effects.curve(sums[part]).uncentred[:, 0], theirs, rtol=0, atol=1e-10)
    # the pooled increment of a bin is the unit-weighted mean of the rounds' increments
    pooled_curve = effects.curve(effects.merge(sums.values()))
    increments = {p: np.diff(effects.curve(s).uncentred[:, 0]) for p, s in sums.items()}
    weighted = sum(sums[p].count * increments[p] for p in sums) / sum(sums[p].count for p in sums)
    np.testing.assert_allclose(np.diff(pooled_curve.uncentred[:, 0]), weighted, rtol=0, atol=1e-12)
    rows = effects.ale_rows({"x": sums}, scale="probability")
    tables.assert_effects(rows.rows)
    assert set(rows.rows["round"]) == {"all", "0", "1"}
    assert rows.inputs == {"x": {"n_units_missing": 0, "rounds_without_curve": []}}


def test_the_quantile_grid_and_the_distinct_value_grid_match_hand_computations():
    rng = np.random.default_rng(3)
    values = rng.permutation(np.arange(1.0, 101.0))
    with_gaps = np.concatenate([values, [np.nan] * 7])
    # 100 distinct values, 4 bins: the empirical distribution's inverse at 0, 1/4, 1/2, 3/4, 1
    np.testing.assert_array_equal(effects.grid(with_gaps, n_bins=4), [1.0, 25.0, 50.0, 75.0, 100.0])
    # ties: 60 zeros then 1..40; 100 units cut to 10 bins; the quantiles 0.1 .. 0.6 all fall on 0, then 10, 20, ...
    tied = np.concatenate([np.zeros(60), np.arange(1.0, 41.0)])
    np.testing.assert_array_equal(effects.grid([tied[:50], tied[50:]], n_bins=20, min_bin_units=5),
                                  [0.0, 10.0, 20.0, 30.0, 40.0])
    # at most n_bins + 1 distinct values: the values themselves, a level never skipped
    levels = np.array([5.0, 0.0, 1.0, 2.0, 2.0, 0.0, np.nan])
    np.testing.assert_array_equal(effects.grid(levels, n_bins=3), [0.0, 1.0, 2.0, 5.0])
    np.testing.assert_array_equal(effects.grid(levels, n_bins=2, min_bin_units=1), [0.0, 1.0, 5.0])
    assert len(effects.grid(np.array([3.0, 3.0, np.nan]))) == 1  # a constant input: no bin
    assert len(effects.grid(np.array([np.nan]))) == 0


def test_the_bins_shrink_for_a_small_round():
    assert effects.n_bins_for([500, 500, 45]) == 4  # 45 // 10
    assert effects.n_bins_for([500, 500], n_bins=20) == 20
    assert effects.n_bins_for([500, 0]) == 20  # a round observing none is left out of the rule
    assert effects.n_bins_for([5]) == 1 and effects.n_bins_for([]) == 0
    rounds = [np.arange(500.0), np.arange(500.0) + 0.5, np.arange(45.0) + 0.25]
    assert len(effects.grid(rounds)) == 5
    assert len(effects.grid(rounds, min_bin_units=1)) == effects.DEFAULT_ALE_BINS + 1


def test_alepplots_centring_and_the_curve_from_sums_match_hand_computations():
    np.testing.assert_allclose(effects.centre(np.array([0.0, 1.0, 3.0]), np.array([1, 3])),
                               [-1.625, -0.625, 1.375])
    sums = effects.BinSums(edges=np.array([0.0, 1.0, 2.0]), outputs=["case"], count=np.array([2, 1]),
                           total=np.array([[2.0], [-1.0]]), squares=np.array([[2.5], [1.0]]), n_missing=0)
    found = effects.curve(sums)
    np.testing.assert_allclose(found.uncentred[:, 0], [0.0, 1.0, 0.0])
    np.testing.assert_allclose(found.value[:, 0], [-0.5, 0.5, -0.5])
    np.testing.assert_allclose(found.spread[1:, 0], [0.5, 0.0])
    # the local effects by hand: f = x^2 on units at 0, 0.5 (bin 0) and 2 (bin 1)
    X = pd.DataFrame({"x": [0.0, 0.5, 2.0]})
    by_hand = effects.bin_sums(lambda frame: frame[["x"]].to_numpy() ** 2, X, "x", np.array([0.0, 1.0, 2.0]),
                               outputs=["value"])
    np.testing.assert_array_equal(by_hand.count, [2, 1])
    np.testing.assert_allclose(by_hand.total[:, 0], [2.0, 3.0])


def test_the_ale_of_a_linear_model_is_a_straight_line_with_its_coefficients_slope():
    X, _ = _known.linear_values(n=800, seed=4)
    beta = np.array(list(_known.BETA.values()))
    found = effects.curve(effects.bin_sums(lambda frame: frame.to_numpy() @ beta[:, None], X, "signal",
                                           effects.grid(X["signal"].to_numpy()), outputs=["prediction"]))
    np.testing.assert_allclose(found.uncentred[:, 0], _known.BETA["signal"] * (found.edges - found.edges[0]),
                               atol=1e-10)
    np.testing.assert_allclose(found.spread[1:, 0], 0.0, atol=1e-6)  # every unit crosses its bin alike


def test_the_pooled_ale_of_identical_models_is_the_plain_ale_of_the_pooled_units():
    X = _units(900, seed=5)
    _, predict = _model()
    edges = effects.grid(X["x"].to_numpy())
    parts = {k: X.iloc[k::3] for k in range(3)}
    pooled = effects.curve(effects.merge(effects.bin_sums(predict, part, "x", edges, outputs=["case"])
                                         for part in parts.values()))
    plain = effects.curve(effects.bin_sums(predict, X, "x", edges, outputs=["case"]))
    np.testing.assert_allclose(pooled.value, plain.value, atol=1e-12)
    np.testing.assert_allclose(pooled.spread[1:], plain.spread[1:], atol=1e-9)
    np.testing.assert_array_equal(pooled.count, plain.count)
    single = effects.ale_rows({"x": {None: effects.bin_sums(predict, X, "x", edges, outputs=["case"])}},
                              scale="probability")
    tables.assert_effects(single.rows)
    assert set(single.rows["round"]) == {"all"} and single.rows["n_units"].iloc[1:].sum() == len(X)


def test_a_round_leaving_a_bin_empty_writes_no_curve_and_is_listed():
    X = _units(600, seed=6)
    _, predict = _model()
    edges = effects.grid(X["x"].to_numpy(), n_bins=6)
    low = X.loc[X["x"] < np.median(X["x"])]
    high = X.loc[X["x"] >= np.median(X["x"])]
    sums = {0: effects.bin_sums(predict, X.iloc[::2], "x", edges, outputs=["case"]),
            1: effects.bin_sums(predict, low, "x", edges, outputs=["case"]),
            2: effects.bin_sums(predict, high, "x", edges, outputs=["case"])}
    found = effects.ale_rows({"x": sums}, scale="probability")
    tables.assert_effects(found.rows)
    assert found.inputs["x"]["rounds_without_curve"] == [1, 2]
    assert set(found.rows["round"]) == {"all", "0"}
    constant = effects.ale_rows({"c": {0: effects.bin_sums(predict, X.assign(c=1.0), "c", np.array([1.0]),
                                                           outputs=["case"])}}, scale="probability")
    assert constant.rows.empty and constant.inputs["c"]["rounds_without_curve"] == [0]


def test_units_missing_the_input_are_left_out_and_counted_and_other_gaps_reach_the_model():
    X = _units(300, seed=7)
    X.loc[X.index[::10], "x"] = np.nan
    X.loc[X.index[1::7], "u"] = np.nan
    seen = []

    def predict(frame: pd.DataFrame) -> np.ndarray:
        seen.append(frame.copy())
        return np.nan_to_num(frame.to_numpy(dtype="float64")).sum(axis=1, keepdims=True)

    sums = effects.bin_sums(predict, X, "x", effects.grid(X["x"].to_numpy()), outputs=["value"])
    assert sums.n_missing == 30 and int(sums.count.sum()) == 270
    assert all(frame["x"].notna().all() for frame in seen)
    assert any(frame["u"].isna().any() for frame in seen)
    assert all(set(frame.index) <= set(X.index[X["x"].notna()]) for frame in seen)  # rows keep their index
    assert effects.ale_rows({"x": {3: sums}}, scale="target_units").inputs["x"]["n_units_missing"] == 30


def test_predictions_of_another_shape_or_not_finite_are_refused():
    X = _units(50, seed=8)
    edges = effects.grid(X["x"].to_numpy())
    with pytest.raises(ValueError, match="shape"):
        effects.bin_sums(lambda frame: np.zeros(len(frame)), X, "x", edges, outputs=["case"])
    with pytest.raises(ValueError, match="not finite"):
        effects.bin_sums(lambda frame: np.full((len(frame), 1), np.nan), X, "x", edges, outputs=["case"])
    with pytest.raises(ValueError, match="outside the grid"):
        effects.bin_sums(lambda frame: np.zeros((len(frame), 1)), X, "x", edges[1:], outputs=["case"])


def _keys(n: int, *, people: int) -> pd.DataFrame:
    start = pd.Timestamp("2031-01-05") + pd.to_timedelta(np.arange(n), unit="D")
    return pd.DataFrame({"participant_id": [f"kp{i % people:03d}" for i in range(n)], "window_start": start,
                         "window_end": start + pd.Timedelta(7, "D")})


def test_ice_lines_start_at_zero_and_reproduce_scikit_learns_partial_dependence():
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.inspection import partial_dependence

    X, y = _known.linear_values(n=300, seed=9)
    X["noise_b"] = np.arange(300) % 5  # an integer column, cast for partial_dependence
    estimator = HistGradientBoostingRegressor(max_iter=20).fit(X, y)
    edges = effects.grid(X["signal"].to_numpy(), n_bins=6)
    lines = effects.ice_lines(lambda frame: estimator.predict(frame)[:, None], X, "signal", edges, n_outputs=1)
    theirs = partial_dependence(estimator, X, ["signal"], kind="individual", method="brute",
                                custom_values={"signal": edges})["individual"][0]
    np.testing.assert_allclose(lines[:, :, 0], theirs, atol=1e-12)
    keys = _keys(300, people=60)
    rows = effects.ice_rows(lambda frame: estimator.predict(frame)[:, None], X, keys,
                            {"signal": edges, "noise_b": effects.grid(X["noise_b"].to_numpy())},
                            outputs=["prediction"], part=2, scale="target_units")
    assert (rows.loc[rows["position"] == 0, "value"] == 0.0).all()
    assert set(rows["round"]) == {"2"} and rows["spread"].isna().all() and rows["n_units"].isna().all()
    first = rows.loc[(rows["input"] == "signal") & (rows["participant_id"] == "kp000")
                     & (rows["window_start"] == keys["window_start"][0])].sort_values("position")
    np.testing.assert_allclose(first["value"], theirs[0] - theirs[0, 0], atol=1e-12)
    pooled = effects.ale_rows({c: {2: effects.bin_sums(lambda frame: estimator.predict(frame)[:, None], X, c, g,
                                                       outputs=["prediction"])}
                               for c, g in (("signal", edges), ("noise_b", effects.grid(X["noise_b"].to_numpy())))},
                              scale="target_units")
    tables.assert_effects(pd.concat([pooled.rows, rows], ignore_index=True))


def test_ice_reads_every_output_and_leaves_out_a_unit_missing_the_input():
    X = _units(40, seed=10)
    X.loc[X.index[:4], "x"] = np.nan
    edges = effects.grid(X["x"].to_numpy(), n_bins=5)

    def predict(frame: pd.DataFrame) -> np.ndarray:  # three classes' probabilities
        z = np.column_stack([frame["x"] / WIDE, frame["u"], -frame["x"] / WIDE * frame["v"]])
        return np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)

    lines = effects.ice_lines(predict, X.iloc[4:], "x", edges, n_outputs=3)
    for k, point in enumerate(edges):
        np.testing.assert_allclose(lines[:, k, :], predict(X.iloc[4:].assign(x=point)), atol=1e-12)
    rows = effects.ice_rows(predict, X, _keys(40, people=40), {"x": edges}, outputs=["a", "b", "c"], part=None,
                            scale="probability")
    assert rows.groupby("output")["participant_id"].nunique().eq(36).all()
    assert set(rows["round"]) == {"all"}


def test_ale_and_ice_rows_join_into_one_table_that_passes_its_gate_without_a_warning():
    import warnings

    X = _units(60, seed=12)
    keys = _keys(60, people=20)
    edges = {"x": effects.grid(X["x"].to_numpy(), n_bins=5)}
    _, predict = _model()
    sums = {"x": {None: effects.round_sums(predict, X, edges, outputs=["case"])["x"]}}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        joined = effects.concat_rows([effects.ale_rows(sums, scale="probability").rows,
                                      effects.ice_rows(predict, X.iloc[:9], keys.iloc[:9], edges, outputs=["case"],
                                                       part=None, scale="probability")])
    tables.assert_effects(joined)
    assert joined["method"].value_counts().to_dict() == {"ice": 9 * len(edges["x"]), "ale": len(edges["x"])}
    assert effects.concat_rows([tables.empty_effects()]).empty


def test_the_shim_is_what_partial_dependence_needs_and_the_permutation_predictor_is_not():
    from sklearn.base import is_regressor
    from sklearn.inspection import partial_dependence

    from riseup.models.explain import permutation

    shim = effects._Estimator(lambda frame: np.zeros((len(frame), 1)))
    assert is_regressor(shim)
    X = _units(10, seed=11)
    with pytest.raises(AttributeError, match="__sklearn_tags__"):
        partial_dependence(permutation._Predictor(lambda frame: np.zeros(len(frame))), X, ["x"], kind="individual",
                           method="brute", custom_values={"x": np.array([0.0, 1.0])})


def test_the_ice_sample_is_seeded_and_takes_one_unit_per_person():
    keys = _keys(400, people=80)
    rows = effects.ice_sample(keys, n_people=50, seed=(3, 1))
    assert len(rows) == 50 and keys.loc[rows, "participant_id"].is_unique
    np.testing.assert_array_equal(rows, effects.ice_sample(keys, n_people=50, seed=(3, 1)))
    assert not np.array_equal(rows, effects.ice_sample(keys, n_people=50, seed=(3, 2)))
    few = effects.ice_sample(_keys(30, people=6), n_people=50, seed=0)
    assert len(few) == 6


def _importance(group_losses: dict[str, float], input_losses: dict[str, float]) -> pd.DataFrame:
    rows = [{"kind": "group", "input": k, "value": v} for k, v in group_losses.items()]
    rows += [{"kind": "input", "input": k, "value": v} for k, v in input_losses.items()]
    frame = pd.DataFrame(rows).assign(method="permutation", output="case", statistic="loss_of_score", round="all",
                                      scale="auroc", ci_low=np.nan, ci_high=np.nan, n_people=50, n_units=200)
    by_round = frame.assign(round="0", value=-frame["value"])  # a round's rows are not read
    return pd.concat([frame, by_round], ignore_index=True)[tables.IMPORTANCE_COLUMNS].astype(tables.IMPORTANCE_DTYPES)


def test_the_default_inputs_follow_the_pooled_group_then_own_loss():
    groups = {"steps": ["s1", "s2", "s3"], "hr": ["h1", "h2"], "sleep": ["z1"]}
    importance = _importance({"steps": 0.2, "hr": 0.05, "sleep": 0.1},
                             {"s1": 0.01, "s2": 0.08, "s3": 0.03, "h1": 0.04, "h2": 0.0, "z1": 0.02, "lone": 0.5})
    tables.assert_importance(importance)
    # "lone" belongs to no group: its own loss stands as its group's
    assert effects.default_inputs(importance, groups) == ["lone", "s2", "s3", "z1", "h1", "h2"]
    assert effects.default_inputs(importance, groups, n=4, per_group=1) == ["lone", "s2", "z1", "h1"]
    with pytest.raises(explain.ExplainRefused, match="permutation"):
        effects.default_inputs(importance.loc[importance["kind"] == "group"], groups)


def test_the_bars_run_over_the_inputs_and_the_count_bounds_the_predictions(monkeypatch):
    bars = []

    def recording(iterable=None, **kwargs):
        bars.append((kwargs.get("desc"), len(iterable), kwargs.get("disable")))
        return iterable

    monkeypatch.setattr(effects, "tqdm", recording)
    X = _units(200, seed=12)
    grids = {c: effects.grid(X[c].to_numpy(), n_bins=10) for c in X.columns}
    made = []

    def predict(frame: pd.DataFrame) -> np.ndarray:
        made.append(len(frame))
        return frame.to_numpy(dtype="float64")[:, :1]

    effects.round_sums(predict, X, grids, outputs=["value"], progress=True)
    sample = effects.ice_sample(_keys(200, people=40), n_people=15, seed=0)
    effects.ice_rows(predict, X.iloc[sample], _keys(200, people=40).iloc[sample], grids, outputs=["value"], part=0,
                     scale="target_units", progress=True)
    assert bars == [("ALE inputs", 3, False), ("ICE inputs", 3, False)]
    assert sum(made) == effects.ale_predictions(200, n_inputs=3, n_ice_units=15, n_bins=10)


def test_a_table_models_ale_rises_with_the_one_input_the_label_depends_on():
    model = registry.MODELS.build("hgb", max_iter=30).fit(*_known.one_feature(seed=1), n_classes=2, seed=0)
    X, _ = _known.one_feature(seed=13, missing=True)
    grids = {c: effects.grid(X[c].to_numpy()) for c in X.columns}
    found = effects.ale_rows({c: {None: s} for c, s in effects.round_sums(
        lambda frame: model.predict(frame)[:, [1]], X, grids, outputs=["case"]).items()}, scale="probability")
    tables.assert_effects(found.rows)
    ranges = found.rows.groupby("input")["value"].agg(lambda v: v.max() - v.min())
    assert ranges["signal"] > 0.5
    assert ranges.drop("signal").max() < ranges["signal"] / 3
    assert found.inputs["noise_b"]["n_units_missing"] == len(X.iloc[::9])
