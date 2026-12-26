"""``analysis.novelty.diagnostics``: the per-round and per-output diagnostics, on hand counts.

The hand fixture is two people over 100 days from 1 January 2022, both in ``task_fit``, both core:

- ``a``: a start anchored on day 60 (hit stretch days 4-59 at ``hot_pre`` 56), cold days 70-99; ``daily.m1`` 0.8 on
  the stretch and 0.4 / 0.6 alternating on the cold days;
- ``b``: no start, cold all 100 days, ``daily.m1`` 0.5 everywhere.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from riseup.analysis.novelty import alarms, calibrate, diagnostics, layout, readings
from riseup.analysis.novelty.calibrate import Configuration
from tests.analysis.novelty import _pairs
from tests.analysis.novelty import test_evaluation as ev

DAY0 = pd.Timestamp("2022-01-01")
THRESHOLD = alarms.parse_policy({"policy": "threshold"})


def _units(rows):
    """``(person, kind, start day, end day, anchor day or None, subset, core)``, days from :data:`DAY0`."""
    out = []
    for person, kind, lo, hi, anchor, subset, core in rows:
        out.append({"participant_id": person, "kind": kind, "start": DAY0 + pd.Timedelta(lo, "D"),
                    "end": DAY0 + pd.Timedelta(hi, "D"), "label_state": "hot_onset" if kind == "hot" else "cold",
                    "start_key": None if anchor is None else f"{person}{anchor}",
                    "anchor": pd.NaT if anchor is None else DAY0 + pd.Timedelta(anchor, "D"),
                    "hot_pre": None if anchor is None else 56, "hot_post": None if anchor is None else 7,
                    "task_set": subset, "outer_fold": 0, "representative": core})
    return pd.DataFrame(out).astype({"participant_id": "string", "kind": "string", "label_state": "string",
                                     "start_key": "string", "hot_pre": "Int64", "hot_post": "Int64",
                                     "task_set": "string", "outer_fold": "Int64", "representative": "boolean"})


def _scores(values: dict[str, dict[str, np.ndarray]]) -> pd.DataFrame:
    """Each person's outputs on their days, and a ``burn_in`` row of 0 on every day holding a value (a round writes
    one on every window it scores)."""
    frames = []
    for person, outputs in values.items():
        days: set[int] = set()
        for output, series in outputs.items():
            cols = np.flatnonzero(~np.isnan(series))
            days.update(int(c) for c in cols)
            frames.append(pd.DataFrame({"participant_id": person, "date": DAY0 + pd.to_timedelta(cols, unit="D"),
                                        "output": output, "value": series[cols]}))
        cols = np.array(sorted(days), dtype="int64")
        for flag in ("burn_in", "frozen"):
            frames.append(pd.DataFrame({"participant_id": person, "date": DAY0 + pd.to_timedelta(cols, unit="D"),
                                        "output": flag, "value": 0.0}))
    return pd.concat(frames, ignore_index=True)


def _hand():
    a = np.full(100, np.nan)
    a[4:60] = 0.8
    a[70:100] = np.where(np.arange(70, 100) % 2 == 0, 0.4, 0.6)
    b = np.full(100, 0.5)
    scores = _scores({"a": {"daily.m1": a}, "b": {"daily.m1": b}})
    units = _units([("a", "hot", 4, 66, 60, "task_fit", True), ("a", "cold", 70, 99, None, "task_fit", True),
                    ("b", "cold", 0, 99, None, "task_fit", True)])
    return layout.build(scores, units, None, outputs=["daily.m1"]), scores


def _part(lay, label="task_fit", subsets=("task_fit",)):
    return diagnostics.part_of(lay, label, subsets)


def test_a_contrast_is_the_hot_mean_less_the_cold_mean_in_cold_sds():
    lay, _ = _hand()
    sums = diagnostics.OutputSums(lay, ["daily.m1"])
    sums.add_grid("daily.m1", lay.series.values["daily.m1"])
    [row] = diagnostics.contrasts(sums, _part(lay), round_id="r", directions={}, bootstrap_n=0, seed=0, alpha=0.05)
    # The holder's 56 stretch days at 0.8 against her own 30 cold days, 0.4 and 0.6 alternating: mean 0.5, SD 0.1.
    assert row["hot_mean"] == pytest.approx(0.8) and row["cold_mean"] == pytest.approx(0.5)
    assert row["cold_sd"] == pytest.approx(0.1) and row["difference"] == pytest.approx(0.3)
    assert row["difference_sd"] == pytest.approx(3.0)
    assert (row["n_starts"], row["n_people"], row["n_hot_days"], row["n_cold_days"]) == (1, 1, 56, 30)
    assert row["direction"] == diagnostics.DIRECTIONAL and np.isnan(row["ci_low"])


def test_the_contrasts_daily_difference_is_the_score_contrasts():
    """``contrasts``' daily.m1 row reads what ``readings.score_contrast`` reads (the same days, the same people)."""
    lay = ev._fixture()
    sums = diagnostics.OutputSums(lay, ["daily.m1"])
    sums.add_grid("daily.m1", lay.series.values["daily.m1"])
    [row] = diagnostics.contrasts(sums, _part(lay, "task_evaluate", ("task_evaluate",)), round_id="r",
                                  directions={}, bootstrap_n=50, seed=0, alpha=0.1)
    contrast = readings.score_contrast(lay, m=1, subset="task_evaluate", bootstrap_n=0, seed=0, alpha=0.1)
    for key in ("hot_mean", "cold_mean", "difference", "n_starts", "n_people", "n_hot_days", "n_cold_days"):
        assert row[key] == pytest.approx(contrast[key]), key
    assert row["ci_low"] <= row["difference_sd"] <= row["ci_high"]


def _feature_rows(lay, scores, *, people=None):
    """``feature.x`` = the daily score's mirror (1 − value) and ``domain.d`` = the daily score, as feature rows."""
    rows = scores.loc[scores["output"] == "daily.m1"]
    if people is not None:
        rows = rows.loc[rows["participant_id"].isin(people)]
    out = pd.concat([rows.assign(output="feature.x", value=1.0 - rows["value"]), rows.assign(output="domain.d")])
    return out.astype({"participant_id": "category", "output": "category"}).reset_index(drop=True)


def test_a_dormant_days_feature_scores_reach_no_diagnostic():
    """A feature or domain score stored on a dormant day is skipped, as the daily score of that day is."""
    lay, scores = _hand()
    dormant = np.zeros(lay.series.restart.shape, dtype=bool)
    a = lay.people.get_loc("a")
    dormant[a, 10:20] = True
    told = dataclasses.replace(lay, series=dataclasses.replace(lay.series, dormant=dormant))
    sums = diagnostics.OutputSums(told, ["feature.x", "domain.d"])
    sums.add_rows(_feature_rows(told, scores))
    plain = diagnostics.OutputSums(lay, ["feature.x", "domain.d"])
    plain.add_rows(_feature_rows(lay, scores))
    assert (plain.hot_n[:, a] - sums.hot_n[:, a]).tolist() == [10, 10]
    b = lay.people.get_loc("b")
    assert (plain.cold_n[:, b] == sums.cold_n[:, b]).all()


def test_feature_rows_reduced_a_block_at_a_time_equal_one_block_and_carry_their_direction():
    lay, scores = _hand()
    whole = diagnostics.OutputSums(lay, ["feature.x", "domain.d"])
    whole.add_rows(_feature_rows(lay, scores))
    blocks = diagnostics.OutputSums(lay, ["feature.x", "domain.d"])
    for person in ("b", "a"):
        blocks.add_rows(_feature_rows(lay, scores, people=[person]))
    rows = {}
    for name, sums in (("whole", whole), ("blocks", blocks)):
        rows[name] = diagnostics.contrasts(sums, _part(lay), round_id="r", directions={"feature.x": "low"},
                                           bootstrap_n=0, seed=0, alpha=0.05)
    assert rows["whole"] == rows["blocks"]
    by = {r["output"]: r for r in rows["whole"]}
    assert by["feature.x"]["direction"] == "low" and by["domain.d"]["direction"] == diagnostics.DIRECTIONAL
    assert by["feature.x"]["difference_sd"] == pytest.approx(-3.0) and by["domain.d"]["difference_sd"] == pytest.approx(3.0)


def test_a_subset_read_on_its_host_equals_it_read_on_its_own_layout():
    """One pass serves every subset: a part's rows are those its own layout gives."""
    lay, scores = _hand()
    units = _units([("a", "hot", 4, 66, 60, "task_select", True), ("a", "cold", 70, 99, None, "task_select", True),
                    ("b", "cold", 0, 99, None, "task_fit", True)])
    host = layout.build(scores, units, None, outputs=["daily.m1"])
    own = layout.build(scores, units.loc[units["participant_id"] == "a"], None, outputs=["daily.m1"])
    found = {}
    for name, lay_, subsets in (("host", host, ("task_fit", "task_select")), ("own", own, ("task_select",))):
        sums = diagnostics.OutputSums(lay_, ["daily.m1"])
        sums.add_grid("daily.m1", lay_.series.values["daily.m1"])
        part = diagnostics.part_of(lay_, "task_select", ("task_select",))
        found[name] = (diagnostics.contrasts(sums, part, round_id="r", directions={}, bootstrap_n=30, seed=1,
                                             alpha=0.1),
                       diagnostics.aligned_outputs(sums, part, round_id="r", seed=1, alpha=0.1, n_draws=30))
    assert found["host"] == found["own"]


def test_the_aligned_outputs_read_each_day_from_the_anchor_and_the_cold_days():
    lay, _ = _hand()
    sums = diagnostics.OutputSums(lay, ["daily.m1"])
    sums.add_grid("daily.m1", lay.series.values["daily.m1"])
    rows = diagnostics.aligned_outputs(sums, _part(lay), round_id="r", seed=0, alpha=0.05, n_draws=0)
    by = {r["offset_days"]: r for r in rows}
    assert by[-56]["mean"] == pytest.approx(0.8) and by[-56]["n"] == 1
    assert by[10]["mean"] == pytest.approx(0.4) and by[11]["mean"] == pytest.approx(0.6)
    assert -57 not in by and 0 not in by           # no value there: no row (absence is not data)
    assert set(by) == set(range(-56, 0)) | set(range(10, 40)) | {None}
    # The cold row: every cold day of the subset's people, both of them (130 days, 30 at a mean of 0.5 and 100 at 0.5).
    assert by[None]["mean"] == pytest.approx(0.5) and by[None]["n"] == 2


def test_the_calendar_share_is_large_with_a_date_effect_and_about_zero_without():
    rng = np.random.default_rng(0)
    people = [f"p{i}" for i in range(40)]
    noise = {p: rng.normal(0.5, 0.05, 100) for p in people}
    effect = np.where(np.arange(100) % 7 >= 5, 0.2, 0.0)           # the weekend raises everyone's score
    units = _units([(p, "cold", 0, 99, None, "task_fit", True) for p in people])
    out = {}
    for name, add in (("effect", effect), ("none", 0.0)):
        lay = layout.build(_scores({p: {"daily.m1": noise[p] + add} for p in people}), units, None,
                           outputs=["daily.m1"])
        sums = diagnostics.OutputSums(lay, ["daily.m1"])
        sums.add_grid("daily.m1", lay.series.values["daily.m1"])
        [out[name]] = diagnostics.calendar(sums, _part(lay), ("task_fit",), round_id="r")
    # The weekend's share of the variance: 0.2² · (2/7)(5/7) over that plus the noise's 0.05², 0.766.
    share = 0.04 * (2 / 7) * (5 / 7) / (0.04 * (2 / 7) * (5 / 7) + 0.05 ** 2)
    assert out["effect"]["epsilon_squared"] == pytest.approx(share, abs=0.03)
    assert out["effect"]["eta_squared"] > out["effect"]["epsilon_squared"]
    assert abs(out["none"]["epsilon_squared"]) < 0.02 < out["none"]["eta_squared"]
    assert (out["none"]["n_dates"], out["none"]["n_days"], out["none"]["n_people"]) == (100, 4000, 40)


def test_a_configurations_readings_equal_the_readings_of_the_same_detector():
    lay = ev._fixture()
    det = ev._detector(lay)
    table = readings.read(lay, det, subset="task_evaluate", bootstrap_n=0, seed=0, alpha=0.05, surrogate=False)
    al = diagnostics.alarms_on(lay, det.configuration, det.threshold, quiet_period=det.quiet_period)
    part = _part(lay, "task_evaluate", ("task_evaluate",))
    found = diagnostics.read_alarms(lay, al, part, quiet_period=det.quiet_period,
                                    fractions=diagnostics.shift_fractions(lay, part, seed=0))
    assert found["sensitivity"] == ev._get(table, "sensitivity", lead_days=0, budget=None, stratum=None)["value"]
    assert found["false_alarm_rate"] == pytest.approx(
        ev._get(table, "false_alarm_rate", population="controls", budget=1.0)["value"])
    assert found["chance_analytic"] == pytest.approx(ev._get(table, "chance_analytic", lead_days=0, stratum=None)["value"])
    # The rate-matched floor: the start holders' (p1, p4) alarms on their scored cold windows, 1 over 180.
    assert found["chance_rate_matched"] == pytest.approx(np.mean([min(1, 56 / 180), min(1, 39 / 180)]))
    assert found["chance_rate_matched"] == pytest.approx(
        ev._get(table, "chance_rate_matched", lead_days=0, stratum=None, reading="primary")["value"])
    assert found["n_starts"] == 2 and 0 <= found["chance_time_shift_p"] <= 1


def test_the_shifted_alarms_are_the_series_shifted_by_the_drawn_fraction():
    """Moving each alarm by the shift equals shifting the series (``readings``' surrogate), draw by draw."""
    lay = ev._fixture()
    det = ev._detector(lay)
    al = diagnostics.alarms_on(lay, det.configuration, det.threshold, quiet_period=det.quiet_period)
    part = _part(lay, "task_evaluate", ("task_evaluate",))
    fractions = diagnostics.shift_fractions(lay, part, seed=3)
    found = diagnostics.shifted_sensitivity(al, part, fractions)
    alarm = alarms.alarm_days(lay.series, det.configuration.policy, 1, det.threshold, quiet_period=det.quiet_period)
    scored = readings._scored(lay, det)
    starts = lay.starts
    expected = np.zeros(fractions.shape[0])
    for b in range(fractions.shape[0]):
        hits = 0
        for row, lo, hi in zip(starts["row"], starts["lo"], starts["hi"]):
            cols = np.flatnonzero(scored[row])
            n = cols.size
            shift = 1 + int(np.floor(fractions[b, np.searchsorted(part.people, row)] * (n - 1))) if n > 1 else 0
            moved = alarm[row, cols][(np.arange(n) - shift) % n]
            hits += bool(moved[(cols >= lo) & (cols <= hi)].any())
        expected[b] = hits / len(starts)
    np.testing.assert_array_equal(found, expected)


def _random_layout(n_people: int, *, plant: float, seed: int):
    """``n_people`` over 400 days, daily scores uniform; every fourth person a start on day 300, its stretch's scores
    raised by ``plant``."""
    rng = np.random.default_rng(seed)
    values, rows = {}, []
    for i in range(n_people):
        person = f"q{i:03d}"
        series = rng.random(400)
        if i % 4 == 0:
            series[244:300] = np.minimum(1.0, series[244:300] + plant)
            rows.append((person, "hot", 244, 307, 300, "task_fit", True))
            rows.append((person, "cold", 0, 200, None, "task_fit", True))
        else:
            rows.append((person, "cold", 0, 399, None, "task_fit", True))
        values[person] = {"daily.m1": series}
    units = _units(rows)
    lay = layout.build(_scores(values), units, None, outputs=["daily.m1"])
    # Each case's control: the next person, cold on all 400 days.
    return _pairs.paired(lay, units, [(f"q{i:03d}", f"q{i + 1:03d}") for i in range(0, n_people - 1, 4)],
                         hot_pre=56, hot_post=7)


@pytest.mark.parametrize("plant, small", [(0.0, False), (0.6, True)])
def test_the_null_maximum_is_small_only_with_a_signal(plant, small):
    lay = _random_layout(200, plant=plant, seed=5)
    part = _part(lay)
    fractions = diagnostics.shift_fractions(lay, part, seed=0)
    observed, draws = [], []
    for threshold in (0.97, 0.98, 0.99, 0.995):
        configuration = Configuration(m=1, policy=THRESHOLD)
        al = diagnostics.alarms_on(lay, configuration, threshold, quiet_period=56)
        observed.append(al.hit[part.starts].mean())
        draws.append(diagnostics.shifted_sensitivity(al, part, fractions))
    rows = diagnostics.null_max_rows({"r": np.array(observed)}, {"r": np.column_stack(draws)})
    rung, overall = rows
    assert rung["scope"] == "rung" and overall["scope"] == "overall" and rung["n_configurations"] == 4
    assert rung["p_value"] == overall["p_value"]
    if small:
        assert rung["p_value"] < 0.05 and rung["observed_max"] > rung["null_q95"]
    else:
        assert rung["p_value"] > 0.2 and rung["observed_max"] <= rung["null_q95"]


def test_the_overall_null_maximum_takes_the_maximum_over_every_rungs_configurations():
    draws = {"a": np.array([[0.1, 0.2], [0.3, 0.0], [0.2, 0.2]]), "b": np.array([[0.4], [0.1], [0.0]])}
    observed = {"a": np.array([0.25, 0.3]), "b": np.array([0.35])}
    rows = {r["rung"]: r for r in diagnostics.null_max_rows(observed, draws)}
    assert rows["overall"]["observed_max"] == 0.35 and rows["overall"]["n_configurations"] == 3
    assert rows["overall"]["null_mean"] == pytest.approx(np.mean([0.4, 0.3, 0.2]))
    assert rows["overall"]["p_value"] == pytest.approx((1 + 1) / (3 + 1))     # one draw (0.4) at or above 0.35
    assert rows["a"]["p_value"] == pytest.approx((1 + 1) / (3 + 1))          # 0.3 >= 0.3 once
    only_a = {r["rung"]: r for r in diagnostics.null_max_rows(observed, draws, rungs=["a"])}
    assert only_a["overall"]["observed_max"] == 0.3


def test_a_detectors_null_maximum_is_over_its_rungs_between_the_rung_rows_and_the_overall_row():
    """A detector's row (``scope`` ``detector``, its name in ``rung``) takes the maximum over its competing rungs'
    configurations; a detector with none has no row; the overall row stays over every competing rung."""
    draws = {"a": np.array([[0.1, 0.2], [0.3, 0.0], [0.2, 0.2]]), "b": np.array([[0.4], [0.1], [0.0]]),
             "c": np.array([[0.05], [0.5], [0.1]])}
    observed = {"a": np.array([0.25, 0.3]), "b": np.array([0.35]), "c": np.array([0.2])}
    rows = diagnostics.null_max_rows(observed, draws, rungs=["a", "b", "c"],
                                     detectors={"idiographic": ["a", "b"], "comparator": ["c"], "season": []})
    assert [(r["scope"], r["rung"]) for r in rows] == [("rung", "a"), ("rung", "b"), ("rung", "c"),
                                                       ("detector", "idiographic"), ("detector", "comparator"),
                                                       ("overall", "overall")]
    by = {r["rung"]: r for r in rows}
    alone = {r["rung"]: r for r in diagnostics.null_max_rows({k: observed[k] for k in "ab"},
                                                             {k: draws[k] for k in "ab"})}
    for column in ("observed_max", "null_mean", "null_q95", "p_value", "n_configurations"):
        assert by["idiographic"][column] == alone["overall"][column], column
    assert by["comparator"]["observed_max"] == 0.2 and by["comparator"]["n_configurations"] == 1
    assert by["overall"]["n_configurations"] == 4 and by["overall"]["observed_max"] == 0.35


def test_the_replications_pick_is_the_best_test_fit_score_and_a_tie_is_drawn_with_the_seed():
    a = {"key": "r1|M1", "task_fit_score": 0.3}
    b = {"key": "r2|M1", "task_fit_score": 0.4}
    c = {"key": "r3|M2", "task_fit_score": 0.4}
    assert diagnostics.pick([a], seed=0, what="x") is a
    assert diagnostics.pick([], seed=0, what="x") is None
    drawn = {diagnostics.pick([a, b, c], seed=s, what="x")["key"] for s in range(20)}
    assert drawn == {"r2|M1", "r3|M2"}
    assert diagnostics.pick([a, b, c], seed=4, what="x") is diagnostics.pick([a, b, c], seed=4, what="x")
    # A pick whose within-person reference is not above 1 is compared marked down and shown without the mark.
    held_out = {**a, "task_fit_score": 0.9 - calibrate.NOT_ABOVE_1}
    assert diagnostics.pick([a, held_out], seed=0, what="x") is a
    reading = {k: 0.5 for k in ("sensitivity", "ci_low", "ci_high", "false_alarm_rate", "chance_analytic",
                                "chance_time_shift", "chance_time_shift_p", "n_starts")}
    row = diagnostics.replication_row("rung", {**held_out, "round": "r1", "configuration": "M1", "threshold": 0.9,
                                               "task_fit_sensitivity": 0.9, "n_starts_task_fit": 3,
                                               "task_select": reading})
    assert row["task_fit_score"] == pytest.approx(0.9)
    none = diagnostics.replication_row("overall", None)
    assert none["chosen_round"] is None and np.isnan(none["task_select_sensitivity"])


def test_the_replications_pick_counts_two_scores_a_rounding_error_apart_as_a_tie():
    """Two ``task_fit_score``s a unit in the last place apart are one score (``models.schema.scores_tie``): the seed
    draws between them, where exact equality always took the larger float."""
    a = {"key": "r1|M1", "task_fit_score": 0.5833333333333333}
    b = {"key": "r2|M1", "task_fit_score": 0.5833333333333334}
    c = {"key": "r3|M2", "task_fit_score": 0.58}
    drawn = {diagnostics.pick([a, b, c], seed=s, what="x")["key"] for s in range(20)}
    assert drawn == {"r1|M1", "r2|M1"}


def test_a_replication_candidate_reads_its_test_fit_choice_on_test_select():
    lay = _random_layout(120, plant=0.6, seed=2)
    downstream = calibrate.parse_downstream({"strict": 1.0, "lenient": 1.0}, [1], [{"policy": "threshold"}],
                                            quiet_period=56)
    chosen = calibrate.select(lay, downstream, seed=0).chosen
    part = _part(lay)
    al = diagnostics.alarms_on(lay, chosen.configuration, chosen.threshold, quiet_period=56)
    read = diagnostics.read_alarms(lay, al, part, quiet_period=56,
                                   fractions=diagnostics.shift_fractions(lay, part, seed=0),
                                   weights=diagnostics.part_weights(lay, part, 100, seed=0, what="t"), alpha=0.1)
    row = diagnostics.replication_row("rung", diagnostics.replication_candidate("round-1", chosen, read))
    assert row["task_fit_sensitivity"] == pytest.approx(chosen.hit_rate)
    assert row["task_select_sensitivity"] == pytest.approx(read["sensitivity"])
    assert row["task_select_ci_low"] <= row["task_select_sensitivity"] <= row["task_select_ci_high"]
    assert row["configuration"] == "M1:threshold" and row["n_starts_task_fit"] == len(lay.starts)


def test_a_round_is_read_end_to_end_and_a_failed_round_says_so():
    lay = _random_layout(80, plant=0.6, seed=7)
    subsets_in = [("task_fit", ("task_fit",))]
    grid = [diagnostics.RoundConfiguration(Configuration(m=1, policy=THRESHOLD), t) for t in (0.97, 0.99)]
    found = diagnostics.read_round({"task_fit": lay}, subsets_in, round_id="r", setting="{}",
                                   daily_outputs=["daily.m1"], feature_frames=None, feature_outputs=[], directions={},
                                   configurations=grid, chosen=grid[1], selection_label="task_fit", quiet_period=56,
                                   bootstrap_n=20, seed=0, alpha=0.1)
    assert found["draws"].shape == (readings.SURROGATE_DRAWS, 2) and found["observed"].shape == (2,)
    [rounds_row] = found["rows"]["rounds"]
    assert rounds_row["configuration"] == "M1:threshold" and rounds_row["threshold"] == 0.99
    assert rounds_row["sensitivity"] == found["observed"][1]
    tables = {name: diagnostics.frame(name, rows) for name, rows in found["rows"].items()}
    assert list(tables["rounds"].columns) == diagnostics.TABLE_COLUMNS["rounds"]
    failed = diagnostics.read_round({"task_fit": lay}, subsets_in, round_id="r", setting="{}",
                                    daily_outputs=["daily.m1"], feature_frames=None, feature_outputs=[],
                                    directions={}, configurations=[], chosen=None, selection_label="task_fit",
                                    quiet_period=56, bootstrap_n=0, seed=0, alpha=0.1)
    [row] = failed["rows"]["rounds"]
    assert row["configuration"] is None and np.isnan(row["sensitivity"]) and row["n_starts"] == len(lay.starts)
    assert failed["draws"].shape == (readings.SURROGATE_DRAWS, 0)


def test_hosts_are_the_subsets_no_other_holds():
    subsets_in = [("task_fit+task_select", ("task_fit", "task_select")), ("task_select", ("task_select",)),
                  ("task_evaluate", ("task_evaluate",))]
    assert diagnostics.hosts(subsets_in) == [("task_fit+task_select", ("task_fit", "task_select")),
                                            ("task_evaluate", ("task_evaluate",))]
    assert diagnostics.hosts([("task_select", ("task_select",))]) == [("task_select", ("task_select",))]


def test_every_table_frame_has_its_columns_and_types():
    for name, columns in diagnostics.TABLE_COLUMNS.items():
        frame = diagnostics.frame(name, [])
        assert list(frame.columns) == columns
    frame = diagnostics.frame("aligned_outputs", [{"task_set": "s", "round": "r", "output": "o", "offset_days": None,
                                                    "mean": 0.5, "ci_low": 0.4, "ci_high": 0.6, "n": 3}])
    assert str(frame["offset_days"].dtype) == "Int64" and frame["offset_days"].isna().all()
    assert str(frame["task_set"].dtype) == "string"


def test_the_over_day_is_not_frozen_in_a_layout_of_a_person_scored_across_an_episode():
    """A person scored by ``models.novelty.scorer`` across an episode (``tests/models/novelty/test_scorer.py``'s fixture:
    every hour worn from 1 January, a ``known`` on 31 May and its ``over`` on 26 July, the first day after the
    dormancy), laid out with the ``frozen`` flag. The scorer writes
    ``frozen`` 1 from 31 May to 25 July and 0 on the window dated 26 July, the new burn-in's first day, and the
    analysis reads it so (``readings._flag``): no reading sets that window aside for being frozen."""
    from riseup.models.novelty import scorer
    from riseup.preprocessing.windowing import stream
    from riseup.preprocessing.windowing.features import day
    from tests.models.novelty import test_scorer as fixture

    epochs, nights = fixture._person(300)
    days = stream.stream_windows(epochs, nights, day_start_hour=12, min_worn_hours=16, epoch_length_s=3600)
    events = scorer.PersonEvents(pd.DatetimeIndex([pd.Timestamp("2022-05-31")]),
                                 pd.DatetimeIndex([pd.Timestamp("2022-07-26")]))
    config = fixture._config()
    feats = day.day_features(days, max_signal_value=15000, hourly_wear_rule="flag_or_signal", features=config.features)
    scores, _ = scorer.score_person(days, feats, events, config)
    over = pd.Timestamp("2022-07-26")
    assert scores.loc[(scores["date"] == over) & (scores["output"] == "frozen"), "value"].tolist() == [0.0]

    units = _units([(fixture.PID, "cold", 0, 299, None, "task_fit", True)])
    lay = layout.build(scores, units, None, outputs=["daily.m1"], flags=("frozen",))
    frozen = readings._flag(lay, "frozen")[0]
    column = lambda date: lay.series.day_of(0, int(np.datetime64(date, "D").astype("int64")))  # noqa: E731
    assert frozen[column("2022-05-31")] and frozen[column("2022-07-25")]
    assert not frozen[column("2022-07-26")] and not frozen[column("2022-05-30")]
    assert int(frozen.sum()) == 56                       # 31 May to 25 July, between known and over, and nothing else
