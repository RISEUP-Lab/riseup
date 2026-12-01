"""``models.novelty.contrast``: the directional contrast.

The statistic on a fixture with a known residual correlation, against a hand computation written from the module's
formulas; the contrast in the scorer, online and seeded leave-one-out, the rung's own features scored as every rung's
are (the person's half); the target's pure parts; and each refusal of the rung and its field with its reason.
"""

from __future__ import annotations

import copy
import dataclasses

import numpy as np
import pandas as pd
import pytest

from riseup.models import experiment as ex
from riseup.models import registry
from riseup.models.novelty import contrast, scorer
from riseup.models.novelty import experiment as novelty_experiment
from riseup.preprocessing.windowing import stream
from riseup.preprocessing.windowing.features import day as day_features
from tests.models.novelty import test_scorer as fixtures

FEATURES = ("hr_waking_mean", "hr_sleep_min", "steps_total")
V = np.array([1.0, 1.0, -1.0])
#: The residuals' correlation the fixture is drawn with: heart rates together, steps against them.
TRUE_R = np.array([[1.0, 0.6, -0.4], [0.6, 1.0, -0.3], [-0.4, -0.3, 1.0]])
TARGET = np.array([[1.0, 0.2, -0.1], [0.2, 1.0, -0.05], [-0.1, -0.05, 1.0]])


def _rows(n: int = 40, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.multivariate_normal(np.zeros(3), TRUE_R * np.outer([3.0, 2.0, 400.0], [3.0, 2.0, 400.0]), size=n)


def _by_hand(rows: np.ndarray, target: np.ndarray, today: np.ndarray):
    """The module's formulas, loop by loop: s (ddof 1), R (Pearson), λ (Schäfer and Strimmer's appendix A, the
    products of each day's centred and scaled residuals), R̂ and c."""
    n, k = rows.shape
    mean = [sum(rows[m, i] for m in range(n)) / n for i in range(k)]
    s = [np.sqrt(sum((rows[m, i] - mean[i]) ** 2 for m in range(n)) / (n - 1)) for i in range(k)]
    x = [[(rows[m, i] - mean[i]) / s[i] for i in range(k)] for m in range(n)]
    R = np.eye(k)
    var = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            if i == j:
                continue
            w = [x[m][i] * x[m][j] for m in range(n)]
            wbar = sum(w) / n
            R[i, j] = n / (n - 1) * wbar
            var[i, j] = n / (n - 1) ** 3 * sum((wm - wbar) ** 2 for wm in w)
    off = [(i, j) for i in range(k) for j in range(k) if i != j]
    denominator = sum((R[i, j] - target[i, j]) ** 2 for i, j in off)
    lam = 0.0 if denominator == 0 else min(1.0, max(0.0, sum(var[i, j] for i, j in off) / denominator))
    shrunk = lam * target + (1 - lam) * R
    inverse = np.linalg.inv(shrunk)
    z = np.array([today[i] / s[i] for i in range(k)])
    c = (V @ inverse @ z) / np.sqrt(V @ inverse @ V)
    return np.array(s), R, lam, shrunk, c


# --- the statistic ---------------------------------------------------------------------------------------------------


def test_s_r_lambda_and_c_equal_a_hand_computation_on_a_known_correlation():
    rows = _rows(n=200)
    today = np.array([4.0, 3.0, -600.0])
    s, R, lam, shrunk, c = _by_hand(rows, TARGET, today)
    held = contrast.statistic(rows, TARGET)
    np.testing.assert_allclose(held.sd, s, rtol=1e-12)
    np.testing.assert_allclose(held.correlation, R, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(held.correlation, np.corrcoef(rows, rowvar=False), atol=1e-12)
    assert held.intensity == pytest.approx(lam, rel=1e-12) and 0 < lam < 1
    np.testing.assert_allclose(held.shrunk, shrunk, rtol=1e-12, atol=1e-14)
    assert contrast.value(today, rows, V, TARGET) == pytest.approx(c, rel=1e-12)
    # The fixture's correlation is recovered (200 days), and the shrunk one lies between it and the target.
    assert np.abs(R - TRUE_R).max() < 0.15
    assert np.all((shrunk - np.minimum(R, TARGET) >= -1e-12) & (np.maximum(R, TARGET) - shrunk >= -1e-12))


def test_with_the_target_equal_to_r_c_does_not_move_with_lambda():
    rows = _rows(seed=1)
    held = contrast.statistic(rows, TARGET)
    z = np.array([1.5, 0.5, -1.0])
    values = [contrast.contrast_of(z, V, contrast.shrink(held.correlation, held.correlation, lam))
              for lam in (0.0, 0.2, 0.5, 0.9, 1.0)]
    assert np.ptp(values) < 1e-12
    # And a target equal to R gives a zero denominator, so λ = 0.
    assert contrast.statistic(rows, held.correlation).intensity == 0.0


def test_a_shift_along_v_raises_c_more_than_one_of_the_same_length_orthogonal_to_it():
    """Lengths and orthogonality under R̂ (the metric R̂⁻¹): a unit shift along v raises c by exactly 1, its SD under
    no shift; a unit shift R̂-orthogonal to v moves it by nothing."""
    rows = _rows(seed=2)
    shrunk = contrast.statistic(rows, TARGET).shrunk
    inverse = np.linalg.inv(shrunk)
    along = V / np.sqrt(V @ inverse @ V)
    u = np.array([1.0, -2.0, 0.5])
    across = u - (V @ inverse @ u) / (V @ inverse @ V) * V
    across = across / np.sqrt(across @ inverse @ across)
    assert along @ inverse @ along == pytest.approx(1.0) and across @ inverse @ across == pytest.approx(1.0)
    z0 = np.array([0.3, -0.2, 0.1])
    base = contrast.contrast_of(z0, V, shrunk)
    raised_along = contrast.contrast_of(z0 + along, V, shrunk) - base
    raised_across = contrast.contrast_of(z0 + across, V, shrunk) - base
    assert raised_along == pytest.approx(1.0) and abs(raised_across) < 1e-12
    assert raised_along > raised_across
    # Under no shift its SD is 1 when R̂ is the residuals' correlation, however strongly they correlate.
    draws = np.random.default_rng(3).multivariate_normal(np.zeros(3), shrunk, size=20_000)
    assert np.std([contrast.contrast_of(z, V, shrunk) for z in draws[:4000]]) == pytest.approx(1.0, abs=0.05)


def test_no_contrast_with_a_feature_missing_too_few_days_a_constant_feature_or_a_singular_r_hat():
    """The module's choice 2 (a feature missing) and choice 3 (the other three cases): no contrast that day."""
    rows = _rows(seed=4)
    assert np.isnan(contrast.value(np.array([1.0, np.nan, 2.0]), rows, V, TARGET))           # choice 2
    assert np.isnan(contrast.value(np.ones(3), rows[:2], V, TARGET))                         # choice 3: < 3 days
    assert not np.isnan(contrast.value(np.ones(3), rows[:3], V, TARGET))
    constant = rows.copy()
    constant[:, 1] = 5.0
    assert np.isnan(contrast.value(np.ones(3), constant, V, TARGET))                         # choice 3: s_k = 0
    # Three days of three features: R is singular, so with λ = 0 (a target equal to R) R̂ is too.
    three = rows[:3]
    singular = contrast.moments(three)[2]
    assert np.linalg.matrix_rank(singular) < 3
    assert np.isnan(contrast.value(np.ones(3), three, V, singular))
    # A history day with a feature missing is not a complete day: it is left out, not imputed.
    holed = np.vstack([rows, [[np.nan, 1.0, 1.0]]])
    assert contrast.value(np.ones(3), holed, V, TARGET) == contrast.value(np.ones(3), rows, V, TARGET)


def test_the_leave_one_out_contrast_reads_the_other_seed_days_only():
    rows = _rows(n=28, seed=5)
    out = contrast.leave_one_out(rows, V, TARGET)
    for s in (0, 13, 27):
        assert out[s] == contrast.value(rows[s], np.delete(rows, s, axis=0), V, TARGET)


def test_the_direction_vector_is_plus_one_high_and_minus_one_low():
    assert contrast.direction_vector(FEATURES, {"steps_total": "low", "hr_waking_mean": "high",
                                                "hr_sleep_min": "high"}) == (1.0, 1.0, -1.0)
    with pytest.raises(ValueError, match="no one-sided direction"):
        contrast.direction_vector(FEATURES, {"steps_total": "low"})


# --- the target's pure parts -----------------------------------------------------------------------------------------


def test_a_peer_contributes_with_min_days_complete_days_and_the_target_is_their_plain_mean():
    rows = _rows(n=30, seed=6)
    holed = rows.copy()
    holed[:5, 0] = np.nan
    matrix, n, why = contrast.peer_correlation(holed, min_days=25)
    assert why == "contributes" and n == 25
    np.testing.assert_allclose(matrix, np.corrcoef(rows[5:], rowvar=False), atol=1e-12)
    assert contrast.peer_correlation(holed, min_days=26)[2] == "short"
    constant = rows.copy()
    constant[:, 2] = 0.0
    assert contrast.peer_correlation(constant, min_days=3)[2] == "constant"
    a, b = np.corrcoef(_rows(seed=7), rowvar=False), np.corrcoef(_rows(seed=8), rowvar=False)
    np.testing.assert_allclose(contrast.target_of([a, b]), (a + b) / 2)                    # choice 5
    with pytest.raises(ValueError, match="no target"):
        contrast.target_of([])


def test_the_peers_run_the_median_forecaster_at_the_window_setting_with_gate_none():
    config = contrast.scorer_config(FEATURES, {"window": "lagged", "window_days": 60, "lag_days": 7},
                                    min_history_days=30, reset_after_days=365)
    assert config.forecasters == (("directional_contrast", "median"),) and config.gate == "none"       # choice 4
    assert (config.window, config.window_days, config.lag_days) == ("lagged", 60, 7)
    assert config.features == FEATURES and config.contrast is None and config.reset_after_days == 365
    assert contrast.window_setting({"window": "expanding", "gate": "vote", "q_update": 0.8}) == {"window": "expanding"}
    assert contrast.window_key({"window": "lagged", "window_days": 60, "lag_days": 7}) == \
        "window=lagged,window_days=60,lag_days=7"


def test_the_id_hashes_what_decides_the_target():
    settings = {"people": ["pretrain_fit", "pretrain_select"], "min_days": 20, "sample_shards": 4, "seed": 0}
    base = dict(settings=settings, features=FEATURES, v=V, window={"window": "expanding"}, common_mode_id="cm-a",
                split_id="s", canonical_build_id="b",
                unit={"epoch_length_s": 3600, "day_start_hour": 12, "min_worn_hours": 16, "reset_after_days": 365},
                min_history_days=30, day={"max_signal_value": 15000, "hourly_wear_rule": "flag_or_signal"},
                people_fingerprint="p")
    first = contrast.identity(**base)["id"]
    assert first.startswith("ct-") and contrast.identity(**base)["id"] == first
    for key, other in [("settings", {**settings, "min_days": 14}), ("features", FEATURES[::-1]),
                       ("v", [1.0, 1.0, 1.0]), ("window", {"window": "lagged", "window_days": 60, "lag_days": 7}),
                       ("common_mode_id", None), ("split_id", "t"), ("canonical_build_id", "c"),
                       ("unit", {**base["unit"], "reset_after_days": 14}), ("min_history_days", 28),
                       ("day", {**base["day"], "max_signal_value": None}), ("people_fingerprint", "q")]:
        assert contrast.identity(**{**base, key: other})["id"] != first, key
    # A setting the window does not read is not in it: the gate and q_update never move a target.
    assert contrast.identity(**{**base, "window": {"window": "expanding", "gate": "vote"}})["id"] == first


# --- the contrast in the scorer --------------------------------------------------------------------------------------


DIRECTION = (("hr_sleep_min", "high"), ("hr_waking_mean", "high"), ("steps_total", "low"))


def _contrast_config(window="expanding", gate="none", target=TARGET, **kw):
    names = day_features.FEATURES
    lag = kw.pop("lag_days", 7 if window == "lagged" else None)
    return scorer.ScorerConfig(
        forecasters=(("directional_contrast", "median"),), window=window, window_days=60, lag_days=lag, gate=gate,
        q_update=0.8 if gate == "vote" else None, domains=(("contrast", FEATURES),), direction=DIRECTION,
        min_history_days=30, reset_after_days=kw.pop("reset_after_days", 14),
        contrast=scorer.Contrast(positions=tuple(names.index(f) for f in FEATURES), v=tuple(V),
                                 target=tuple(map(tuple, target))))


def _inputs(person, config):
    epochs, nights = person
    days = stream.stream_windows(epochs, nights, day_start_hour=12, min_worn_hours=16, epoch_length_s=3600)
    features = day_features.day_features(days, max_signal_value=15000, hourly_wear_rule="flag_or_signal",
                                         features=config.features)
    return days, features


NONE = scorer.PersonEvents(known=pd.DatetimeIndex([]), over=pd.DatetimeIndex([]))


def test_the_scorer_computes_c_from_the_window_and_its_history_and_seeds_it_leave_one_out():
    config = _contrast_config()
    days, features = _inputs(fixtures._person(200), config)
    run = scorer._run(days, features, NONE, config, score=True)
    picked = list(config.contrast.positions)
    c = run.residual[0, :, len(config.features)]
    scored = np.flatnonzero(run.processed & ~run.burn_in)
    seeds = np.flatnonzero(run.burn_in & run.has_history)
    assert len(seeds) == 15 and len(scored) > 100
    residual = run.residual[0][:, picked]
    np.testing.assert_array_equal(c[seeds], contrast.leave_one_out(residual[seeds], V, TARGET))
    for i in scored[[0, 40, -1]]:            # expanding, gate none, no restart: the history is every earlier one
        history = np.flatnonzero(run.has_history[:i])
        assert c[i] == contrast.value(residual[i], residual[history], V, TARGET)
    assert np.isfinite(c[scored]).all() and abs(np.std(c[scored]) - 1.0) < 0.25


@pytest.mark.parametrize("window", ["expanding", "lagged"])
def test_the_rungs_features_are_scored_as_every_rungs_and_the_domain_is_the_contrast(window):
    """Under gate none the feature scores are the plain median detector's (no domain moves them); the one domain is
    the contrast's; M = 2 has no score (one domain)."""
    config = _contrast_config(window=window)
    plain = dataclasses.replace(config, contrast=None, domains=fixtures.DOMAINS)
    days, features = _inputs(fixtures._person(200), config)
    scores, feats = scorer.score_person(days, features, NONE, config)
    _, plain_feats = scorer.score_person(days, features, NONE, plain)
    named = [scorer.feature_output(f) for f in config.features]
    pd.testing.assert_frame_equal(feats.loc[feats["output"].isin(named)].reset_index(drop=True),
                                  plain_feats.loc[plain_feats["output"].isin(named)].reset_index(drop=True))
    assert set(feats["output"].astype(str)) == {*named, "domain.contrast"}
    assert "feature.contrast" not in set(feats["output"].astype(str))
    outputs = set(scores["output"].astype(str))
    assert {"daily.m1", "z.m1"} <= outputs and not {"daily.m2", "z.m2"} & outputs
    daily = scores.loc[scores["output"] == "daily.m1"].set_index("date")["value"]
    domain = feats.loc[feats["output"] == "domain.contrast"].set_index("date")["value"]
    pd.testing.assert_series_equal(daily, domain, check_names=False)           # M = 1 reads the one domain


@pytest.mark.parametrize("window, gate", [("expanding", "vote"), ("expanding", "none"), ("lagged", "vote"),
                                          ("lagged", "none")])
def test_online_no_contrast_reads_a_later_day_of_the_person(window, gate):
    """The person's half: changing everything after a window's date changes no score dated on or
    before it, the contrast's domain score and the internal contrast included."""
    config = _contrast_config(window=window, gate=gate)
    base = _inputs(fixtures._person(seed=0), config)
    epochs, nights = fixtures._person(seed=0)
    cut = pd.Timestamp("2022-04-10 12:00")
    other_e, other_n = fixtures._person(seed=99)
    epochs = pd.concat([epochs.loc[epochs["timestamp"] < cut], other_e.loc[other_e["timestamp"] >= cut]])
    nights = pd.concat([nights.loc[nights["wake_time"] < cut], other_n.loc[other_n["wake_time"] >= cut]])
    changed = _inputs((epochs.reset_index(drop=True), nights.reset_index(drop=True)), config)
    for a, b in zip(scorer.score_person(*base, NONE, config), scorer.score_person(*changed, NONE, config)):
        upto = lambda t: t.loc[t["date"] <= pd.Timestamp("2022-04-10")].reset_index(drop=True)  # noqa: E731
        pd.testing.assert_frame_equal(upto(a), upto(b))
        assert not a.equals(b)
    first = scorer._run(*base, NONE, config, score=True)
    second = scorer._run(*changed, NONE, config, score=True)
    upto = np.asarray(base[0].dates <= pd.Timestamp("2022-04-10"))
    np.testing.assert_array_equal(first.residual[0, upto, -1], second.residual[0, upto, -1])


def test_the_residual_path_is_the_scorers_and_refuses_what_it_cannot_run():
    config = contrast.scorer_config(FEATURES, {"window": "expanding"}, min_history_days=30, reset_after_days=14)
    full = dataclasses.replace(_contrast_config(), contrast=None, domains=fixtures.DOMAINS)
    days, features = _inputs(fixtures._person(200), full)
    dates, residuals = scorer.history_residuals(days, features, config)
    run = scorer._run(days, features, NONE, full, score=True)
    picked = [day_features.FEATURES.index(f) for f in FEATURES]
    np.testing.assert_array_equal(residuals, run.residual[0][run.has_history][:, picked])
    assert list(dates) == list(days.dates[run.has_history])
    with pytest.raises(ValueError, match="gate none"):
        scorer.history_residuals(days, features, dataclasses.replace(config, gate="vote", q_update=0.8))
    with pytest.raises(ValueError, match="gate none"):
        scorer.history_residuals(days, features, _contrast_config())


def test_the_config_refuses_a_contrast_it_cannot_score():
    good = _contrast_config()
    with pytest.raises(ValueError, match="one domain"):
        dataclasses.replace(good, domains=(("contrast", FEATURES), ("x", ("TST",))))
    with pytest.raises(ValueError, match="ensemble"):
        dataclasses.replace(good, forecasters=(("a", "median"), ("b", "median_weekend")))
    with pytest.raises(ValueError, match="disagrees"):
        dataclasses.replace(good, direction=(("hr_sleep_min", "low"), ("hr_waking_mean", "high"),
                                             ("steps_total", "low")))
    with pytest.raises(ValueError, match="correlation matrix"):
        scorer.Contrast(positions=(0, 1), v=(1.0, 1.0), target=((1.0, 0.5), (0.4, 1.0)))
    with pytest.raises(ValueError, match="two or more"):
        scorer.Contrast(positions=(0,), v=(1.0,), target=((1.0,),))


# --- the model and the experiment spec -------------------------------------------------------------------------------


def test_the_model_is_a_label_free_stream_rung_that_fits_nothing_on_a_test_person():
    spec = registry.MODELS.get("directional_contrast").spec
    assert spec.input_kind == "stream" and not spec.needs_labels and not spec.fits_across_people
    model = registry.MODELS.build("directional_contrast", window="expanding", gate="none",
                                  direction=dict(DIRECTION))
    assert model.members == (("directional_contrast", "median"),) and model.weightless_facts() == {}
    config = model.config(domains={"contrast": list(FEATURES)}, features=day_features.FEATURES, min_history_days=30,
                          reset_after_days=14, target=TARGET)
    assert config.contrast.v == (1.0, 1.0, -1.0)
    assert [day_features.FEATURES[p] for p in config.contrast.positions] == list(FEATURES)
    with pytest.raises(ValueError, match="peers' target"):
        model.config(domains={"contrast": list(FEATURES)}, features=day_features.FEATURES, min_history_days=30,
                     reset_after_days=14)
    kept = dataclasses.replace(model, target_id="ct-0123456789abcdef")
    assert kept.weightless_facts() == {"contrast_target": "ct-0123456789abcdef"}
    assert "target_id" not in kept.setting()


def _spec(**changes):
    from tests.models.novelty.test_experiment_spec import SPEC

    raw = copy.deepcopy(SPEC)
    raw["direction"] = {"steps_total": "low", "hr_waking_mean": "high", "hr_sleep_min": "high"}
    raw["alarm_grids"] = {"grid": [{**SPEC["alarm_grids"]["grid"][0], "top_m": [1]}]}
    raw["rungs"] = {"contrast": {"model": "directional_contrast", "alarm_grid": "grid",
                                 "domains": {"contrast": list(FEATURES)},
                                 "params": {"window_days": 60, "lag_days": 7, "q_update": 0.8},
                                 "search": copy.deepcopy(SPEC["rungs"]["median"]["search"])}}
    raw["contrast"] = {"people": ["pretrain_fit", "pretrain_select"], "min_days": 20, "sample_shards": 4, "seed": 0}
    for key, value in changes.items():
        if value is None:
            raw.pop(key, None)
        else:
            raw[key] = value
    return raw


def _with_rung(**changes):
    raw = _spec()
    raw["rungs"]["contrast"].update(changes)
    return raw


def test_the_spec_loads_and_its_inputs_carry_the_field():
    spec = ex.load_experiment(_spec())
    rung = spec.rungs[0]
    assert spec.novelty["contrast"] == {"people": ["pretrain_fit", "pretrain_select"], "min_days": 20, "sample_shards": 4, "seed": 0}
    inputs = novelty_experiment.stream_inputs(rung, spec, common_mode={"id": "cm-x"})[0]
    assert inputs["contrast"] == spec.novelty["contrast"] and inputs["common_mode"] == {"id": "cm-x"}
    assert novelty_experiment.selection_subsets(spec) == ("task_fit", "task_select")
    other = ex.load_experiment(_spec(contrast={"people": ["pretrain_fit"], "min_days": 20, "sample_shards": 4, "seed": 0}))
    assert novelty_experiment.stream_inputs(other.rungs[0], other)[0] != novelty_experiment.stream_inputs(rung, spec)[0]
    # Without common_mode (an experiment with the field and no term is admitted: its target is unadjusted).
    assert "common_mode" not in ex.load_experiment(_spec()).novelty
    windows = novelty_experiment.window_settings(rung, spec)
    assert windows == [{"window": "expanding"}, {"window": "lagged", "window_days": 60, "lag_days": 7}]


@pytest.mark.parametrize("changes, reason", [
    (dict(domains={"contrast": list(FEATURES), "sleep": ["TST"]}), "exactly one domain"),
    (dict(domains={"contrast": ["hr_waking_mean"]}), "two or more features"),
    (dict(domains={"contrast": ["hr_waking_mean", "peak_activity_hour"]}), "circular"),
    (dict(domains={"contrast": ["hr_waking_mean", "TST"]}), "no one-sided direction"),
    (dict(params={"members": ["median_forecaster", "median_weekend_forecaster"], "window_days": 60}),
     "ensemble's members"),
])
def test_each_refused_rung_is_refused_with_its_reason(changes, reason):
    raw = _with_rung(**changes)
    if "peak_activity_hour" in str(changes):
        raw["direction"]["peak_activity_hour"] = "high"      # a direction given, and still refused: it is circular
    with pytest.raises(ex.ExperimentError, match=reason):
        ex.load_experiment(raw)


def test_an_ensemble_asked_for_by_the_search_is_refused_too():
    raw = _spec()
    raw["rungs"]["contrast"]["search"]["parameters"]["members"] = {"values": [["median_forecaster"]]}
    with pytest.raises(ex.ExperimentError, match="ensemble's members"):
        ex.load_experiment(raw)


@pytest.mark.parametrize("field, reason", [
    ({"people": ["pretrain_fit", "pretrain_select"], "min_days": 20, "sample_shards": 4}, "every key required"),
    ({"people": ["pretrain_held_out"], "min_days": 20, "sample_shards": 4, "seed": 0}, "contrast.people"),
    ({"people": ["pretrain_fit"], "min_days": 2, "sample_shards": 4, "seed": 0}, "min_days"),
    ({"people": ["pretrain_fit"], "min_days": 20, "sample_shards": None, "seed": 0}, "seed is null exactly"),
    ({"people": ["pretrain_fit"], "min_days": 20, "sample_shards": 0, "seed": 0}, "sample_shards"),
])
def test_the_field_is_checked_for_its_form(field, reason):
    with pytest.raises(ex.ExperimentError, match=reason):
        ex.load_experiment(_spec(contrast=field))
    assert ex.load_experiment(_spec(contrast={"people": ["pretrain_select"], "min_days": 3, "sample_shards": None,
                                              "seed": None})).novelty["contrast"]["sample_shards"] is None


def test_the_field_is_required_with_a_contrast_rung_and_refused_without_one():
    with pytest.raises(ex.ExperimentError, match="no contrast field"):
        ex.load_experiment(_spec(contrast=None))
    from tests.models.novelty.test_experiment_spec import SPEC

    with pytest.raises(ex.ExperimentError, match="no rung's model is 'directional_contrast'"):
        ex.load_experiment({**copy.deepcopy(SPEC), "contrast": _spec()["contrast"]})


def test_a_target_record_fitted_under_another_burn_in_count_is_refused_not_reused(tmp_path):
    """For the contrast target: its peers' residuals are the scorer's, so its record carries the burn-in count
    (``scorer.BURN_IN_MARKS``), and a record without it (fitted before it was recorded) or under another is out of
    date (``contrast.TargetOutOfDate``), naming the file and ``--overwrite``; one under this code's count is read
    back."""
    import json

    settings = {"people": ["pretrain_fit"], "sample_shards": None, "seed": None, "min_days": 28}
    path = contrast.target_path(tmp_path, "ct-0123456789abcdef")
    path.parent.mkdir(parents=True)
    held = {"id": "ct-0123456789abcdef", "settings": settings, "target": TARGET.tolist()}
    for record, said in ((held, "it was made before they were recorded"),
                         ({**held, **scorer.BURN_IN_MARKS, "burn_in_days": "calendar"}, "'calendar'")):
        path.write_text(json.dumps(record), encoding="utf-8", newline="\n")
        with pytest.raises(contrast.TargetOutOfDate, match="--overwrite") as refused:
            contrast.read(tmp_path, "ct-0123456789abcdef", settings=settings)
        assert str(path) in str(refused.value) and said in refused.value.said and refused.value.path == path
    path.write_text(json.dumps({**held, **scorer.BURN_IN_MARKS}), encoding="utf-8", newline="\n")
    assert contrast.read(tmp_path, "ct-0123456789abcdef", settings=settings)["burn_in_days"] == "noon_valid"
