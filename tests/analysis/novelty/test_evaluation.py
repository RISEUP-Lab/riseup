"""``analysis.novelty``: calibration, the selection score and the readings, on hand counts.

A fixture of four people over 200 days from 1 January 2022, daily scores 0.3 but where an alarm is placed:

- ``p1`` (core): a start anchored on 27 May (column 146), cold January to March (90 days); alarms on column 20
  (cold: a false alarm) and column 120 (in the stretch: a hit, lead 26 days);
- ``p2`` (core): cold all 200 days, unscored from column 150 on (50 silent cold days); alarms on columns 10
  and 100 (two false alarms);
- ``p3`` (not core): cold all 200 days; an alarm on column 50 (a false alarm outside the core);
- ``p4`` (core): a start anchored on 27 May with a record on 10 May (column 129) inside its stretch, cold
  January to March; an alarm on column 135, after the record: late, never a hit.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from riseup.analysis.metrics import episodes
from riseup.analysis.novelty import alarms, calibrate, layout, measures, profiles, readings
from riseup.analysis.novelty.calibrate import Configuration
from tests.analysis.novelty import _pairs

DAY0 = pd.Timestamp("2022-01-01")
N_DAYS = 200
THRESHOLD = alarms.parse_policy({"policy": "threshold"})


def _scores(values: dict[str, dict[str, np.ndarray]], *, burn_in: dict[str, list[int]] | None = None) -> pd.DataFrame:
    """Each person's outputs on their days, and a ``burn_in`` row on every day holding a value or listed in
    ``burn_in`` (1 there, 0 elsewhere), as a round writes one on every window it scores."""
    frames = []
    for person, outputs in values.items():
        days: set[int] = set()
        for output, series in outputs.items():
            cols = np.flatnonzero(~np.isnan(series))
            days.update(int(c) for c in cols)
            frames.append(pd.DataFrame({"participant_id": person, "date": DAY0 + pd.to_timedelta(cols, unit="D"),
                                        "output": output, "value": series[cols]}))
        burning = set((burn_in or {}).get(person, []))
        cols = np.array(sorted(days | burning), dtype="int64")
        frames.append(pd.DataFrame({"participant_id": person, "date": DAY0 + pd.to_timedelta(cols, unit="D"),
                                    "output": "burn_in", "value": [float(c in burning) for c in cols]}))
        frames.append(pd.DataFrame({"participant_id": person, "date": DAY0 + pd.to_timedelta(cols, unit="D"),
                                    "output": "frozen", "value": 0.0}))
    return pd.concat(frames, ignore_index=True)


def _units(rows: list[tuple]) -> pd.DataFrame:
    """``(person, kind, start, end, anchor or None, subset, representative)``."""
    out = []
    for person, kind, start, end, anchor, subset, representative in rows:
        out.append({"participant_id": person, "kind": kind, "start": pd.Timestamp(start), "end": pd.Timestamp(end),
                    "label_state": "hot_onset" if kind == "hot" else "cold",
                    "start_key": None if anchor is None else anchor,
                    "anchor": pd.NaT if anchor is None else pd.Timestamp(anchor),
                    "hot_pre": None if anchor is None else 56, "hot_post": None if anchor is None else 7,
                    "task_set": subset, "outer_fold": 0, "representative": representative})
    frame = pd.DataFrame(out)
    return frame.astype({"participant_id": "string", "kind": "string", "label_state": "string",
                         "start_key": "string", "hot_pre": "Int64", "hot_post": "Int64", "task_set": "string",
                         "outer_fold": "Int64", "representative": "boolean"})


def _paired(lay: layout.Layout, units: pd.DataFrame, pairs: list[tuple[str, str]]) -> layout.Layout:
    return _pairs.paired(lay, units, pairs, hot_pre=56, hot_post=7)


def _daily(alarm_cols, *, missing=()):
    out = np.full(N_DAYS, 0.3)
    out[list(alarm_cols)] = 0.95
    out[list(missing)] = np.nan
    return out


def _fixture() -> layout.Layout:
    scores = _scores({
        "p1": {"daily.m1": _daily([20, 120])},
        "p2": {"daily.m1": _daily([10, 100], missing=range(150, 200))},
        "p3": {"daily.m1": _daily([50])},
        "p4": {"daily.m1": _daily([135])},
    })
    units = _units([
        ("p1", "hot", "2022-04-01", "2022-06-03", "2022-05-27", "task_evaluate", True),
        ("p1", "cold", "2022-01-01", "2022-03-31", None, "task_evaluate", True),
        ("p2", "cold", "2022-01-01", "2022-07-19", None, "task_evaluate", True),
        ("p3", "cold", "2022-01-01", "2022-07-19", None, "task_evaluate", False),
        ("p4", "hot", "2022-04-01", "2022-06-03", "2022-05-27", "task_evaluate", True),
        ("p4", "cold", "2022-01-01", "2022-03-31", None, "task_evaluate", True),
    ])
    known = pd.DataFrame({"participant_id": ["p4"], "label_start": [pd.Timestamp("2022-05-10")]})
    return _paired(layout.build(scores, units, known, outputs=["daily.m1"]), units, [("p1", "p2"), ("p4", "p3")])


def _detector(lay: layout.Layout, threshold: float = 0.9) -> readings.Detector:
    return readings.Detector(configuration=Configuration(m=1, policy=THRESHOLD), threshold=threshold, quiet_period=56,
                             budget=1.0, grid=np.array([threshold]), secondary={})


def _get(table: pd.DataFrame, metric: str, **where) -> pd.Series:
    """The one row of ``metric`` where every ``where`` holds; over the whole start set (``stratum`` null) unless a
    ``stratum`` is asked for."""
    rows = table.loc[table["metric"] == metric]
    where = {"stratum": None, **where}
    for key, value in where.items():
        rows = rows.loc[rows[key].isna()] if value is None else rows.loc[rows[key] == value]
    assert len(rows) == 1, (metric, where, rows)
    return rows.iloc[0]


def test_the_layout_places_cold_days_and_stretches_on_each_persons_grid():
    lay = _fixture()
    assert list(lay.people) == ["p1", "p2", "p3", "p4"]
    assert lay.cold_days.tolist() == [90, 200, 200, 90] and lay.controls.tolist() == [True, True, False, True]
    assert lay.cold.sum(axis=1).tolist() == [90, 200, 200, 90]
    starts = lay.starts.set_index("participant_id")
    assert starts.loc["p1", ["lo", "hi", "anchor_col", "late_lo", "late_hi"]].tolist() == [90, 145, 146, 146, 153]
    assert starts.loc["p4", ["hi", "late_lo"]].tolist() == [128, 129] and bool(starts.loc["p4", "shortened"])
    assert lay.has_start.tolist() == [True, False, False, True]


def test_the_readings_equal_a_hand_count():
    lay = _fixture()
    table = readings.read(lay, _detector(lay), subset="task_evaluate", bootstrap_n=0, seed=0, alpha=0.05,
                          surrogate=False)
    # Starts: p1 hits with a 26-day lead; p4's alarm follows its record, so it is late, never a hit.
    assert _get(table, "sensitivity", lead_days=0, budget=None)["value"] == 0.5
    assert _get(table, "lead_time_median")["value"] == 26.0
    assert _get(table, "sensitivity", lead_days=28, budget=None)["value"] == 0.0     # a lead of 26 is under 28
    assert _get(table, "sensitivity", lead_days=14, budget=None)["value"] == 0.5
    assert _get(table, "shortened_starts")["value"] == 1 and _get(table, "emptied_starts")["value"] == 0
    assert _get(table, "unwinnable_share")["value"] == 0.0
    # Cold days: three false alarms in the core over 380 cold days (p2's silent ones counted); p3's outside it.
    assert _get(table, "false_alarm_rate", population="controls", budget=1.0)["value"] == pytest.approx(3 / (380 / 365.25))
    assert _get(table, "false_alarm_rate", population="everyone", budget=1.0)["value"] == pytest.approx(
        4 / (580 / 365.25))
    assert _get(table, "false_alarm_rate", population="controls_without_start", budget=1.0)["value"] == pytest.approx(
        2 / (200 / 365.25))
    assert _get(table, "false_alarm_people_share")["value"] == pytest.approx(2 / 3)
    assert _get(table, "cold_days_scored_share")["value"] == pytest.approx(330 / 380)
    assert _get(table, "false_alarm_rate_scored")["value"] == pytest.approx(3 / (330 / 365.25))
    # Floor (a): six alarms over 750 scored windows; p1's stretch holds 56 scored windows, p4's 39 (1 April to
    # 9 May: the record ends it). Neither is longer than R = 56 days, so each holds at most one alarm and its chance
    # is p * L: (56 + 39) / 2 * p, not 1 - (1 - p)^L's 0.3487.
    p = 6 / 750
    floor = _get(table, "chance_analytic", lead_days=0)
    assert floor["value"] == pytest.approx((56 * p + 39 * p) / 2) == pytest.approx(0.38)
    assert pd.isna(floor["note"]) and pd.isna(floor["stratum"])
    assert list(table.columns) == readings.READING_COLUMNS
    # The strata: the anchor years (both anchors are in 2022), the months and the lead-time bins.
    strata = set(table["stratum"].dropna())
    assert {s for s in strata if s.startswith("anchor_year=")} == {"anchor_year=2022"}
    assert {s.split("=")[0] for s in strata} == {"anchor_year", "month", "calendar_month", "lead"}


def test_the_time_shift_surrogate_is_seeded_and_read_as_a_p_value():
    lay = _fixture()
    det = _detector(lay)
    one = readings.read(lay, det, subset="task_evaluate", bootstrap_n=0, seed=4, alpha=0.05)
    two = readings.read(lay, det, subset="task_evaluate", bootstrap_n=0, seed=4, alpha=0.05)
    p_value = _get(one, "chance_time_shift_p", lead_days=0)["value"]
    assert p_value == _get(two, "chance_time_shift_p", lead_days=0)["value"]
    assert 1 / 201 <= p_value <= 1.0 and _get(one, "chance_time_shift_p", lead_days=0)["n"] == 200
    surrogate = _get(one, "chance_time_shift", lead_days=0)["value"]
    assert 0.0 <= surrogate <= 0.5      # p4 can never be hit, so a shifted draw hits at most p1


def _pseudo(lay: layout.Layout) -> pd.DataFrame:
    """Two pseudo-episodes anchored on 27 May (column 146): p2's (core; its alarm on column 100 is in the stretch, a
    hit) and p3's (not core; its alarm on column 50 is not)."""
    frame = pd.DataFrame({"participant_id": pd.array(["p2", "p3"], dtype="string"),
                          "start_key": pd.array(["2022-05-27"] * 2, dtype="string"),
                          "anchor": pd.to_datetime(["2022-05-27"] * 2), "hot_pre": pd.array([56, 56], dtype="Int64"),
                          "hot_post": pd.array([7, 7], dtype="Int64"),
                          "task_set": pd.array(["task_evaluate"] * 2, dtype="string"),
                          "representative": pd.array([True, False], dtype="boolean")})
    return lay.with_starts(frame, None).starts


def test_the_pseudo_episodes_are_a_start_set_of_their_own_that_moves_no_other_row():
    """The matched pseudo-episodes read as a start set (``reading`` ``pseudo_episodes``) at the detector's
    threshold, on a hand count, and every other row -- the primary's time-shift surrogate included -- is what a
    reading without them gives: their surrogate is drawn on a seed stream of its own."""
    lay = _fixture()
    det = _detector(lay)
    kwargs = dict(subset="task_evaluate", bootstrap_n=20, seed=3, alpha=0.05)
    without = readings.read(lay, det, **kwargs)
    with_pseudo = readings.read(lay, det, pseudo=_pseudo(lay), **kwargs)
    mine = (with_pseudo["reading"] == readings.PSEUDO).to_numpy(dtype=bool)
    pd.testing.assert_frame_equal(with_pseudo.loc[~mine].reset_index(drop=True), without, check_exact=True)
    pseudo = with_pseudo.loc[mine]
    sens = _get(pseudo, "sensitivity", lead_days=0, budget=None)
    assert sens["value"] == 0.5 and sens["n"] == 2 and sens["note"] == readings.PSEUDO_NOTE
    # p2's hit leads its pseudo-anchor by 46 days, so it is a hit at every lead up to 28.
    assert _get(pseudo, "sensitivity", lead_days=28, budget=None)["value"] == 0.5
    assert set(pseudo.loc[pseudo["metric"] == "sensitivity", "note"]) == {readings.PSEUDO_NOTE}
    # Floor (a): six alarms over 750 scored windows (p2 is unscored from column 150), each stretch 56 scored windows.
    assert _get(pseudo, "chance_analytic", lead_days=0, budget=None)["value"] == pytest.approx(6 / 750 * 56)
    assert {"chance_time_shift", "chance_time_shift_p", "burn_in_share"} <= set(pseudo["metric"])


def test_the_position_matched_floor_sums_each_windows_rate_at_its_days_since_the_burn_in():
    """``chance_position_matched`` on hand counts. The fixture's rows hold no burn-in window (a detector with none, as the
    population comparator), so each person's days since the latest burn-in ended count from their first processed
    window, the grid's first column (``readings.NO_BURN_IN_NOTE``). Both stretches (p1 columns 90-145, p4 90-128, cut by
    its record) lie in the band [90, 180), whose scored, non-frozen cold windows are p2's 90-149 and p3's 90-179: one
    alarm (p2 on 100) over 150 windows. The stretches hold 56 and 39 windows."""
    lay = _fixture()
    table = readings.read(lay, _detector(lay), subset="task_evaluate", bootstrap_n=0, seed=0, alpha=0.05,
                          surrogate=False)
    row = _get(table, "chance_position_matched", lead_days=0, budget=None)
    assert row["value"] == pytest.approx((56 + 39) / 2 / 150)
    assert row["note"] == f"{readings.POSITION_NOTE}; {readings.NO_BURN_IN_NOTE}"
    # A lead of 28 days leaves both stretches columns 90 to 118 (anchors on column 146): 29 windows each.
    assert _get(table, "chance_position_matched", lead_days=28, budget=None)["value"] == pytest.approx(29 / 150)
    # The false alarms by days since the burn-in ended are read too: p1's (column 20) and p2's (10) in [0, 90), p2's
    # second (100) in [90, 180); the core's cold days there are p1's and p4's 0-89 and p2's 0-89, then p2's 90-179.
    assert _get(table, "false_alarm_rate_since_burn_in_0_90")["value"] == pytest.approx(2 / (270 / 365.25))
    assert _get(table, "false_alarm_rate_since_burn_in_90_180")["value"] == pytest.approx(1 / (90 / 365.25))
    assert _get(table, "false_alarm_rate_since_burn_in_0_90")["note"] == readings.NO_BURN_IN_NOTE


def _burn_in_fixture(subset: str = "task_evaluate", extra: dict | None = None) -> layout.Layout:
    """Two people of 400 days, each with a burn-in on columns 0 to 9, so column c is c − 10 days since it ended. q2 alarms
    on 15 and 200, q1 on 20; q1's stretch (columns 244 to 299, anchor 300) lies 234 to 289 days in, the band [180, 365),
    whose scored cold windows (q1's 190–243 and 308–374, q2's 190–374: 306) hold one alarm. ``extra``: more people of
    the same shape, name -> (their alarm columns, their subset), cold all 400 days, with no start."""
    n_days = 400

    def daily(alarm_cols):
        out = np.full(n_days, 0.3)
        out[list(alarm_cols)] = 0.95
        out[:10] = np.nan
        return out

    extra = dict(extra or {})
    people = {"q1": daily([20]), "q2": daily([15, 200]), **{k: daily(v[0]) for k, v in extra.items()}}
    scores = _scores({k: {"daily.m1": v} for k, v in people.items()}, burn_in={k: list(range(10)) for k in people})
    day = lambda col: str((DAY0 + pd.Timedelta(col, "D")).date())  # noqa: E731
    units = _units([
        ("q1", "hot", day(244), day(307), day(300), subset, True),
        ("q1", "cold", day(0), day(243), None, subset, True),
        ("q1", "cold", day(308), day(399), None, subset, True),
        ("q2", "cold", day(0), day(399), None, subset, True),
        *[(k, "cold", day(0), day(399), None, v[1], True) for k, v in extra.items()],
    ])
    return layout.build(scores, units, None, outputs=["daily.m1"])


def test_the_position_matched_floor_reads_the_rate_where_the_stretch_sits_in_the_run():
    """:func:`_burn_in_fixture`: floor (a) spreads the three alarms over all 780 scored windows; the position-matched
    floor reads the stretch's own band, where the detector alarms less than in its first month (two alarms over 60
    windows)."""
    lay = _burn_in_fixture()
    table = readings.read(lay, _detector(lay), subset="task_evaluate", bootstrap_n=0, seed=0, alpha=0.05,
                          surrogate=False)
    assert _get(table, "chance_position_matched", lead_days=0, budget=None)["value"] == pytest.approx(56 / 306)
    assert _get(table, "chance_analytic", lead_days=0, budget=None)["value"] == pytest.approx(56 * 3 / 780)


def test_the_intervals_resample_people_within_their_strata(monkeypatch):
    seen = []
    from riseup.analysis import bootstrap
    real = bootstrap.stratified_cluster_weights

    def spy(clusters, strata, n, rng):
        seen.append((np.asarray(clusters).tolist(), np.asarray(strata).tolist()))
        return real(clusters, strata, n, rng)

    monkeypatch.setattr(bootstrap, "stratified_cluster_weights", spy)
    lay = _fixture()
    table = readings.read(lay, _detector(lay), subset="task_evaluate", bootstrap_n=50, seed=0, alpha=0.1,
                          surrogate=False)
    assert seen and seen[0] == (["p1", "p2", "p3", "p4"], [1, 0, 0, 1])
    row = _get(table, "sensitivity", lead_days=0, budget=None)
    assert row["ci_low"] <= row["value"] <= row["ci_high"]


def _calibration_layout(values: dict[str, np.ndarray], cold_end: str = "2022-06-30") -> layout.Layout:
    scores = _scores({p: {"daily.m1": v, "daily.m2": v} for p, v in values.items()})
    rows = []
    for person in values:
        rows.append((person, "cold", "2022-01-01", cold_end, None, "task_select", True))
    rows.append(("s", "hot", "2022-04-01", "2022-06-03", "2022-05-27", "task_select", True))
    units = _units(rows)
    lay = layout.build(scores, units, None, outputs=["daily.m1", "daily.m2"], people=sorted({*values, "s"}))
    return _paired(lay, units, [("s", sorted(p for p in values if p != "s")[0])])


def test_the_threshold_is_the_smallest_candidate_from_which_every_larger_one_meets_the_budget():
    rng = np.random.default_rng(0)
    values = {f"c{i}": rng.uniform(0, 1, N_DAYS) for i in range(6)}
    values["s"] = rng.uniform(0, 1, N_DAYS)
    lay = _calibration_layout(values)
    downstream = calibrate.parse_downstream({"strict": 4.0, "lenient": 4.0}, [1], [{"policy": "threshold"}],
                                            quiet_period=7)
    cal = calibrate.calibrate(lay, downstream.configurations()[0], downstream)
    assert cal.reachable and cal.grid.size <= calibrate.CANDIDATES
    # By brute force: every candidate's rate from its own alarm days on the core's cold days (one alarm a run at
    # R = 7), and the first candidate from which every larger one keeps within the budget.
    core = lay.controls & (lay.cold_days > 0)
    years = lay.cold_days[core].sum() / episodes.PERSON_YEAR_DAYS
    rates = [(alarms.alarm_days(lay.series, THRESHOLD, 1, c, quiet_period=7) & lay.cold)[core].sum() / years
             for c in cal.grid]
    first_ok = next(i for i in range(len(rates)) if all(r <= 4.0 for r in rates[i:]))
    assert cal.index == first_ok and cal.rate == pytest.approx(rates[first_ok]) and cal.rate <= 4.0
    record = cal.record()
    assert record["threshold"] == cal.grid[first_ok] and record["label"] == "M1:threshold"


def _hand(counted, cold_years: float = 1.0) -> calibrate.Calibration:
    """A calibrated configuration with hand-made false-alarm counts at each candidate (``threshold_at`` reads only
    ``counted`` and ``cold_years``)."""
    counted = np.asarray(counted, dtype="int64")
    return calibrate.Calibration(configuration=Configuration(m=1, policy=THRESHOLD), budget=2.0,
                                 grid=np.linspace(0.0, 1.0, counted.size), counted=counted, cold_years=cold_years,
                                 index=None, n_starts=1)


def _smallest_within(cal: calibrate.Calibration, budget: float) -> int | None:
    """The earlier rule: the smallest candidate within the budget, a dip included."""
    ok = np.flatnonzero(cal.counted <= budget * cal.cold_years)
    return int(ok[0]) if ok.size else None


def test_a_dip_within_the_budget_between_larger_candidates_above_it_is_not_the_threshold():
    # Candidate 2 dips within the budget of 2 between candidates 1 and 3 above it: the old rule picked the dip,
    # the rule takes candidate 4, from which every larger candidate keeps within it.
    cal = _hand([9, 4, 1, 3, 1, 0])
    assert _smallest_within(cal, 2.0) == 2
    assert calibrate.threshold_at(cal, 2.0) == 4
    # A dip with the largest candidate above the budget leaves no threshold.
    assert calibrate.threshold_at(_hand([9, 1, 3]), 2.0) is None and _smallest_within(_hand([9, 1, 3]), 2.0) == 1
    # The budget is per cold person-year: 2 a year over half a year is one false alarm.
    assert calibrate.threshold_at(_hand([3, 1, 2, 1, 0], cold_years=0.5), 2.0) == 3
    assert calibrate.threshold_at(_hand([]), 2.0) is None


def test_the_threshold_rule_is_in_what_a_rounds_selection_score_hashes():
    """A round's ``metrics.json`` entry is keyed by its scoring configuration, which hashes ``Downstream.record``: with
    the rule in it, an entry calibrated by the earlier rule is never read back as this rule's."""
    downstream = calibrate.parse_downstream({"strict": 1.0, "lenient": 2.0}, [1], [{"policy": "threshold"}],
                                            quiet_period=90)
    assert downstream.record()["threshold_rule"] == calibrate.THRESHOLD_RULE
    assert downstream.record()["quiet_period_days"] == 90


@pytest.mark.parametrize("counted", [[9, 5, 3, 2, 1, 0], [2, 2, 1, 1, 0], [7, 7, 7], [0, 0, 0], [5, 3, 3, 0]])
@pytest.mark.parametrize("budget", [0.0, 1.0, 2.0, 3.0, 10.0])
def test_a_monotone_curve_gives_the_threshold_it_gave_before(counted, budget):
    cal = _hand(counted)
    assert calibrate.threshold_at(cal, budget) == _smallest_within(cal, budget)


def test_calibrate_passes_over_a_dip_the_alarm_runs_make_and_the_lenient_budget_follows_the_same_rule():
    """False alarms that do not fall steadily, made by the alarms themselves: under R = 1 a low threshold fires on
    every one of three days, one run (one false alarm); a higher one fires on the first and third, two runs; higher
    still, only on a day that is not cold. The counts along the candidates run 1, then 2, then 0."""
    control = np.full(N_DAYS, 0.1)
    control[[20, 22]] = 0.9
    control[21] = 0.5
    control[190] = 0.99                                    # scored, after the control's cold days end (column 180)
    scores = _scores({"c": {"daily.m1": control}, "s": {"daily.m1": np.full(N_DAYS, 0.1)}})
    units = _units([("c", "cold", "2022-01-01", "2022-06-30", None, "task_select", True),
                    ("s", "hot", "2022-04-01", "2022-06-03", "2022-05-27", "task_select", True)])
    lay = _paired(layout.build(scores, units, None, outputs=["daily.m1"], people=["c", "s"]), units, [("s", "c")])
    years = lay.cold_days[lay.controls].sum() / episodes.PERSON_YEAR_DAYS          # 181 days
    # Strict 3 a person-year (1.49 false alarms here) and lenient 5 (2.48): the dip of one false alarm meets the
    # strict budget, the two that follow it do not; the lenient budget holds every candidate.
    downstream = calibrate.parse_downstream({"strict": 3.0, "lenient": 5.0}, [1], [{"policy": "threshold"}],
                                            quiet_period=1)
    cal = calibrate.calibrate(lay, downstream.configurations()[0], downstream)
    steps = [int(c) for i, c in enumerate(cal.counted) if i == 0 or c != cal.counted[i - 1]]
    assert steps == [1, 2, 0]
    above = np.flatnonzero(cal.counted == 2)
    assert _smallest_within(cal, 3.0) == 0                 # the old rule: the dip, at the lowest candidate
    assert cal.index == above[-1] + 1 and cal.threshold > 0.9 and cal.false_alarms == 0
    assert all(c <= 3.0 * years for c in cal.counted[cal.index:])
    assert cal.lenient_index == calibrate.threshold_at(cal, 5.0) == 0
    record = cal.record()
    assert record["candidate"] == cal.index and record["lenient"]["candidate"] == 0


def test_a_configuration_that_cannot_reach_the_budget_is_recorded_and_left_out():
    # Every day at the top of the scale: the top candidate still fires every quiet period.
    values = {f"c{i}": np.ones(N_DAYS) for i in range(3)}
    values["s"] = np.ones(N_DAYS)
    lay = _calibration_layout(values)
    downstream = calibrate.parse_downstream({"strict": 1.0, "lenient": 1.0}, [1], [{"policy": "threshold"}],
                                            quiet_period=7)
    cal = calibrate.calibrate(lay, downstream.configurations()[0], downstream)
    assert not cal.reachable and np.isnan(cal.score) and cal.record()["reachable"] is False
    with pytest.raises(calibrate.Unreachable, match="M1:threshold"):
        calibrate.select(lay, downstream, seed=0)


def test_two_configurations_tied_on_sensitivity_go_to_the_fewer_false_alarms():
    # One core person cold for 181 days and a start holder; M = 1 and M = 2 both hit the start, and the
    # calibrated M = 2 leaves fewer false alarms on the cold days.
    m1 = np.full(N_DAYS, 0.1)
    m2 = np.full(N_DAYS, 0.1)
    m1[[10, 40]] = 0.8          # two cold alarms at the smallest threshold under the budget
    m2[[10]] = 0.8              # one
    hit = np.full(N_DAYS, 0.1)
    hit[120] = 0.9
    scores = _scores({"c": {"daily.m1": m1, "daily.m2": m2}, "s": {"daily.m1": hit, "daily.m2": hit}})
    units = _units([("c", "cold", "2022-01-01", "2022-06-30", None, "task_select", True),
                    ("s", "hot", "2022-04-01", "2022-06-03", "2022-05-27", "task_select", True)])
    lay = _paired(layout.build(scores, units, None, outputs=["daily.m1", "daily.m2"]), units, [("s", "c")])
    downstream = calibrate.parse_downstream({"strict": 5.0, "lenient": 5.0}, [1, 2],
                                            [{"policy": "threshold"}], quiet_period=7)
    selection = calibrate.select(lay, downstream, seed=0)
    by_label = {c.configuration.label(): c for c in selection.calibrations}
    assert by_label["M1:threshold"].improvement == by_label["M2:threshold"].improvement == 1.0
    assert by_label["M2:threshold"].false_alarms < by_label["M1:threshold"].false_alarms
    assert selection.chosen.configuration.label() == "M2:threshold" and not selection.tie_drawn
    # The tie term is below half of one pair's share; the start holder has no cold day, so no within-person reference
    # either, and both scores are marked for it.
    for cal in selection.calibrations:
        score, marked = calibrate.unmarked(cal.score)
        assert marked and 0 <= cal.improvement - score < 0.5 / cal.counts.n_paired
    assert selection.record()["downstream"]["label"] == "M2:threshold"


def test_an_exact_tie_is_drawn_with_the_seed_and_flagged():
    values = {"c": np.full(N_DAYS, 0.1), "s": np.full(N_DAYS, 0.1)}
    values["s"][120] = 0.9
    lay = _calibration_layout(values)
    downstream = calibrate.parse_downstream({"strict": 5.0, "lenient": 5.0}, [1, 2],
                                            [{"policy": "threshold"}], quiet_period=7)
    one = calibrate.select(lay, downstream, seed=3)
    assert one.tie_drawn and one.chosen.configuration == calibrate.select(lay, downstream, seed=3).chosen.configuration


def test_two_scores_a_rounding_error_apart_are_a_tie_drawn_with_the_seed(monkeypatch):
    """One score computed as two floats a unit in the last place apart (``models.schema.scores_tie``) is a tie: the
    seed draws between the two configurations and the draw is flagged, where exact equality took the larger float."""
    values = {"c": np.full(N_DAYS, 0.1), "s": np.full(N_DAYS, 0.1)}
    lay = _calibration_layout(values)
    downstream = calibrate.parse_downstream({"strict": 5.0, "lenient": 5.0}, [1, 2],
                                            [{"policy": "threshold"}], quiet_period=7)
    scores = dict(zip((c.label() for c in downstream.configurations()), (0.5833333333333333, 0.5833333333333334)))

    def stand_in(_layout, configuration, _downstream):
        return dataclasses.make_dataclass("C", ["configuration", "reachable", "score"])(
            configuration, True, scores[configuration.label()])

    monkeypatch.setattr(calibrate, "calibrate", stand_in)
    chosen = {calibrate.select(lay, downstream, seed=s).chosen.configuration.label() for s in range(20)}
    assert chosen == set(scores)
    assert all(calibrate.select(lay, downstream, seed=s).tie_drawn for s in range(3))
    # A real difference is no tie.
    scores["M1:threshold"] = 0.58
    one = calibrate.select(lay, downstream, seed=0)
    assert one.chosen.configuration.label() == "M2:threshold" and not one.tie_drawn



def test_the_configurations_calibrated_in_threads_give_what_one_thread_gives(monkeypatch):
    """``calibrate.select`` calibrates a round's configurations in threads sharing the layout
    (``calibrate.CALIBRATION_THREADS``): every configuration's record and the choice are those of one thread."""
    values = {"c": np.full(N_DAYS, 0.1), "s": np.full(N_DAYS, 0.1)}
    values["c"][[10, 40, 70]] = [0.7, 0.8, 0.9]
    values["s"][[100, 120]] = [0.6, 0.9]
    lay = _calibration_layout(values)
    downstream = calibrate.parse_downstream({"strict": 5.0, "lenient": 5.0}, [1, 2],
                                            [{"policy": "threshold"}, {"policy": "k_of_n", "k": 2, "n": 3}],
                                            quiet_period=7)
    threaded = calibrate.select(lay, downstream, seed=1)
    monkeypatch.setattr(calibrate, "CALIBRATION_THREADS", 1)
    single = calibrate.select(lay, downstream, seed=1)
    assert [c.record() for c in threaded.calibrations] == [c.record() for c in single.calibrations]
    assert threaded.record() == single.record()

@pytest.mark.parametrize("budget, top_m, policies, message", [
    ({"strict": 0, "lenient": 1}, [1], [{"policy": "threshold"}], "positive"),
    ({"false_alarms_per_person_year": 1}, [1], [{"policy": "threshold"}], "strict"),
    ({"strict": 2, "lenient": 1}, [1], [{"policy": "threshold"}], "at least the strict"),
    ({"strict": 1, "lenient": 2}, [3], [{"policy": "threshold"}], "top_m"),
    ({"strict": 1, "lenient": 2}, [1, 1], [{"policy": "threshold"}], "distinct"),
    ({"strict": 1, "lenient": 2}, [1], [], "non-empty"),
    ({"strict": 1, "lenient": 2}, [1], [{"policy": "threshold"}, {"policy": "threshold"}], "repeats"),
])
def test_a_downstream_grid_off_its_form_is_refused(budget, top_m, policies, message):
    with pytest.raises(ValueError, match=message):
        calibrate.parse_downstream(budget, top_m, policies, quiet_period=56)


# --- secondary budgets: read at the chosen configuration, choosing nothing ------------------------------------------


#: A condition's two budgets with another condition's two as secondary budgets, both below the strict.
WITH_SECONDARY = {"strict": 4.0, "lenient": 12.0, "secondary": {"other_strict": 1.0, "other_lenient": 2.0}}


def _without_secondary(budget: dict) -> dict:
    return {k: v for k, v in budget.items() if k != calibrate.SECONDARY}


def test_secondary_budgets_are_parsed_by_name_after_the_conditions_own():
    downstream = calibrate.parse_downstream(WITH_SECONDARY, [1], [{"policy": "threshold"}], quiet_period=7)
    assert (downstream.budget, downstream.lenient) == (4.0, 12.0)
    assert downstream.secondary_budgets == {"other_strict": 1.0, "other_lenient": 2.0}
    assert list(downstream.budgets.items()) == [("strict", 4.0), ("lenient", 12.0), ("other_strict", 1.0),
                                                ("other_lenient", 2.0)]
    assert calibrate.budget_names(WITH_SECONDARY) == {4.0: "strict", 12.0: "lenient", 1.0: "other_strict",
                                                      2.0: "other_lenient"}
    # Without the entry, exactly the two budgets as before; a lenient equal to the strict is named once.
    plain = calibrate.parse_downstream({"strict": 1, "lenient": 2}, [1], [{"policy": "threshold"}], quiet_period=7)
    assert plain.secondary == () and plain.budgets == {"strict": 1.0, "lenient": 2.0}
    assert calibrate.budget_names({"strict": 1, "lenient": 1}) == {1.0: "strict"}
    # The grid parser reads the same field.
    grid = calibrate.parse_grid("g", WITH_SECONDARY, [{"top_m": [1], "alarm_policies": [{"policy": "threshold"}]}],
                                quiet_period=7)
    assert grid.secondary == downstream.secondary


@pytest.mark.parametrize("secondary, message", [
    ({"strict": 1.0}, "other than 'strict' and 'lenient'"),
    ({"lenient": 1.0}, "other than 'strict' and 'lenient'"),
    ({"1st": 1.0}, "identifier"),
    ({"other strict": 1.0}, "identifier"),
    ({"": 1.0}, "identifier"),
    ({"other": 0}, "positive"),
    ({"other": -1.0}, "positive"),
    ({"other": float("inf")}, "positive"),
    ({"other": float("nan")}, "positive"),
    ({"other": True}, "positive"),
    ({"other": "1"}, "positive"),
    ({"other": 4.0}, "prints as the 'strict' budget does"),
    ({"other": 12}, "prints as the 'lenient' budget does"),
    ({"one": 1.0, "two": 1.0}, "prints as the 'one' budget does"),
    # Values that differ but print alike (``f"{v:g}"``, the form the record and leaderboard (b) key budgets by).
    ({"one": 1.0, "two": 1.0000001}, r"prints as the 'one' budget does \(1\)"),
    ({"other": 4.0000001}, r"prints as the 'strict' budget does \(4\)"),
    ({"other": 11.9999999}, r"prints as the 'lenient' budget does \(12\)"),
    ([1.0, 2.0], "maps each secondary budget's name"),
    (1.0, "maps each secondary budget's name"),
    ({}, "at least one"),
])
def test_a_secondary_budget_off_its_form_is_refused(secondary, message):
    with pytest.raises(ValueError, match=message):
        calibrate.parse_downstream({"strict": 4.0, "lenient": 12.0, "secondary": secondary}, [1],
                                   [{"policy": "threshold"}], quiet_period=7)


def test_a_lenient_budget_printing_as_the_strict_one_is_refused_and_one_equal_to_it_is_not():
    """The record keys each budget by ``f"{value:g}"``: a lenient budget that differs from the strict one only past
    its sixth significant digit would share the strict one's threshold and stratum. One equal to it is read once."""
    with pytest.raises(ValueError, match="prints as the strict one"):
        calibrate.parse_downstream({"strict": 1.0, "lenient": 1.0000001}, [1], [{"policy": "threshold"}],
                                   quiet_period=7)
    same = calibrate.parse_downstream({"strict": 1.0, "lenient": 1.0}, [1], [{"policy": "threshold"}], quiet_period=7)
    assert same.budgets == {"strict": 1.0, "lenient": 1.0}


def test_a_budget_field_with_another_entry_is_refused():
    with pytest.raises(ValueError, match="secondary"):
        calibrate.parse_downstream({"strict": 1.0, "lenient": 2.0, "extra": {"x": 1.0}}, [1],
                                   [{"policy": "threshold"}], quiet_period=7)


def _random_layout(seed: int = 0) -> layout.Layout:
    rng = np.random.default_rng(seed)
    values = {f"c{i}": rng.uniform(0, 1, N_DAYS) for i in range(6)}
    values["s"] = rng.uniform(0, 1, N_DAYS)
    return _calibration_layout(values)


def test_a_secondary_budget_below_the_strict_gives_a_threshold_at_or_above_the_strict_one():
    """A secondary budget is read off the same calibration with the chosen configuration fixed, by the threshold
    rule: below the strict budget, the threshold is the strict one's or higher, and it keeps its budget."""
    lay = _random_layout()
    downstream = calibrate.parse_downstream(WITH_SECONDARY, [1], [{"policy": "threshold"}], quiet_period=7)
    selection = calibrate.select(lay, downstream, seed=0)
    det = readings.detector(selection, downstream)
    chosen = selection.chosen
    assert list(det.thresholds()) == [4.0, 12.0, 1.0, 2.0]
    for budget in (1.0, 2.0):
        k = calibrate.threshold_at(chosen, budget)
        assert det.secondary[budget] == chosen.grid[k] >= det.threshold
        assert chosen.counted[k] <= budget * chosen.cold_years
    assert det.secondary[1.0] >= det.secondary[2.0] >= det.threshold >= det.secondary[12.0]


def test_a_secondary_budget_follows_the_threshold_rule_past_a_dip_the_strict_threshold_keeps():
    """False alarms that rise again as the threshold rises (9, 4, 1, 3, 1, 0 along the candidates): at the strict
    budget of 3 the threshold is candidate 2, from which every larger candidate keeps within 3. At a secondary budget
    of 2, candidate 2 also keeps within it, but candidate 3 above it does not: the threshold rule
    (``calibrate.threshold_at``) takes candidate 4, where the smallest candidate within the budget would take the
    dip, candidate 2."""
    cal = dataclasses.replace(_hand([9, 4, 1, 3, 1, 0]), budget=3.0, index=2)
    assert calibrate.threshold_at(cal, 3.0) == 2 and _smallest_within(cal, 2.0) == 2
    selection = calibrate.Selection(calibrations=(cal,), chosen=cal, tie_drawn=False)
    downstream = calibrate.parse_downstream({"strict": 3.0, "lenient": 3.0, "secondary": {"tighter": 2.0}}, [1],
                                            [{"policy": "threshold"}], quiet_period=7)
    det = readings.detector(selection, downstream)
    assert det.threshold == cal.grid[2]
    assert det.secondary == {2.0: cal.grid[4]}
    assert det.thresholds() == {3.0: cal.grid[2], 2.0: cal.grid[4]}


def test_the_secondary_budgets_choose_nothing():
    """Adding secondary budgets leaves what a round's selection score hashes (``Downstream.record``), every
    configuration's calibration, the choice and its record as they were, and moves no threshold the record holds."""
    lay = _random_layout(1)
    policies = [{"policy": "threshold"}, {"policy": "k_of_n", "k": 2, "n": 3}]
    plain = calibrate.parse_downstream(_without_secondary(WITH_SECONDARY), [1, 2], policies, quiet_period=7)
    more = calibrate.parse_downstream(WITH_SECONDARY, [1, 2], policies, quiet_period=7)
    assert more.record() == plain.record()
    one, two = calibrate.select(lay, plain, seed=0), calibrate.select(lay, more, seed=0)
    assert two.record() == one.record() and two.chosen.configuration == one.chosen.configuration
    det_one, det_two = readings.detector(one, plain), readings.detector(two, more)
    assert det_two.record() == det_one.record()
    assert {b: t for b, t in det_two.thresholds().items() if b in (4.0, 12.0)} == det_one.thresholds()


def test_a_chosen_configuration_no_candidate_keeps_within_a_secondary_budget_reads_it_unreached():
    """The highest candidate still raises one false alarm on the controls' cold days (c's 0.99 on a cold day), more
    than a budget of 0.1 a person-year allows over their two cold person-years: the secondary budget has no
    threshold, and the readings and the measures say so, as at the lenient budget."""
    values = {f"c{i}": np.full(N_DAYS, 0.1) for i in range(3)}
    values["c0"][10] = 0.99
    values["s"] = np.full(N_DAYS, 0.1)
    values["s"][120] = 0.9
    lay = _calibration_layout(values)
    budget = {"strict": 4.0, "lenient": 12.0, "secondary": {"tight": 0.1}}
    downstream = calibrate.parse_downstream(budget, [1], [{"policy": "threshold"}], quiet_period=7)
    selection = calibrate.select(lay, downstream, seed=0)
    assert selection.chosen.reachable                              # the choice, at the strict budget, is unaffected
    det = readings.detector(selection, downstream)
    assert det.secondary[0.1] is None and det.thresholds()[0.1] is None
    table = readings.read(lay, det, subset="task_select", bootstrap_n=0, seed=0, alpha=0.05, surrogate=False)
    row = _get(table, "sensitivity", budget=0.1)
    assert np.isnan(row["value"]) and row["note"] == readings.UNREACHED_NOTE == calibrate.UNREACHED_NOTE
    found = measures.read(lay, det, subset="task_select", bootstrap_n=0, seed=0, alpha=0.05).rows
    gain = _get(found, "improvement_over_chance", budget=0.1)
    assert np.isnan(gain["value"]) and gain["note"] == calibrate.UNREACHED_NOTE
    assert not ((found["budget"] == 0.1) & (found["metric"] == "warns")).any()


def test_the_curve_aligned_table_and_score_contrast_read_the_fixture():
    lay = _fixture()
    det = readings.Detector(configuration=Configuration(m=1, policy=THRESHOLD), threshold=0.9, quiet_period=56,
                            budget=1.0, grid=np.array([0.2, 0.9, 1.0]), secondary={})
    swept = measures.curve(lay, det, subset="task_evaluate")
    at = swept.set_index("threshold")
    # p1 hits (column 120); p4's alarm on column 135 is on a hot day (the curve's hit rate does not cut a stretch
    # at a record).
    assert at.loc[0.9, "hit_rate"] == 1.0
    assert at.loc[0.9, "false_alarms_per_person_year"] == pytest.approx(3 / (380 / 365.25))
    assert at.loc[1.0, "hit_rate"] == 0.0 and at.loc[1.0, "false_alarms_per_person_year"] == 0.0
    table = readings.aligned(lay, det, subset="task_evaluate", bootstrap_n=0, seed=0, alpha=0.05)
    assert len(table) == 2 * readings.ALIGNED_DAYS + 2
    on = table.set_index("offset_days")
    assert on.loc[-26, "mean_score"] == pytest.approx((0.95 + 0.3) / 2)   # p1's hit day beside p4's ordinary one
    assert table["offset_days"].isna().sum() == 1
    contrast = readings.score_contrast(lay, m=1, subset="task_evaluate", bootstrap_n=20, seed=0, alpha=0.1)
    assert contrast["n_people"] == 2 and contrast["n_starts"] == 2
    # Hit-stretch days: p1's 56 with one 0.95, p4's 39; cold days of p1 and p4: 180 with one 0.95.
    assert contrast["hot_mean"] == pytest.approx((95 * 0.3 + 0.65) / 95)
    assert contrast["cold_mean"] == pytest.approx((180 * 0.3 + 0.65) / 180)


def test_posthoc_readings_fire_at_the_fixed_level_in_the_experiments_direction():
    lay = _fixture()
    q = np.full(N_DAYS, 0.5)
    q[120] = 0.01            # unusually low on p1's hit day: fires two-sided and low, never high
    rows = _scores({"p1": {"feature.steps_total": q, "domain.activity": np.where(q < 0.5, 0.97, 0.5)},
                    "p4": {"feature.steps_total": np.full(N_DAYS, 0.5), "domain.activity": np.full(N_DAYS, 0.5)}})
    low = readings.posthoc(rows, lay, direction={"steps_total": "low"}, subset="task_evaluate", bootstrap_n=0,
                           seed=0, alpha=0.05)
    high = readings.posthoc(rows, lay, direction={"steps_total": "high"}, subset="task_evaluate", bootstrap_n=0,
                            seed=0, alpha=0.05)

    def value(table, kind, name, metric):
        row = table.loc[(table["kind"] == kind) & (table["name"] == name) & (table["metric"] == metric)]
        return float(row["value"].iloc[0])

    assert value(low, "feature", "steps_total", "sensitivity") == 0.5
    assert value(high, "feature", "steps_total", "sensitivity") == 0.0
    assert value(low, "domain", "activity", "sensitivity") == 0.5
    assert value(low, "feature", "steps_total", "lead_time_median") == 26.0
    assert value(low, "feature", "steps_total", "first_to_fire_rate") == 1.0
    assert value(low, "feature", "steps_total", "alarm_intensity") == pytest.approx((1 / 56 + 0) / 2)



def test_posthoc_readings_laid_out_a_block_of_people_at_a_time_equal_the_whole_frames():
    """``readings.posthoc`` given frames each holding whole people (a round's parts a few at a time) gives the
    readings one frame gives, intervals included; a name only a later frame holds starts from no firing for the
    people before it; a person in two frames is refused."""
    lay = _fixture()
    q = np.full(N_DAYS, 0.5)
    q[[100, 120]] = [0.03, 0.01]
    rows = _scores({"p1": {"feature.steps_total": q, "domain.activity": np.where(q < 0.5, 0.97, 0.5)},
                    "p4": {"feature.steps_total": np.full(N_DAYS, 0.5), "domain.activity": np.full(N_DAYS, 0.5),
                           "feature.TST": np.where(np.arange(N_DAYS) % 9 == 0, 0.99, 0.4)}})
    kwargs = {"direction": {"steps_total": "low"}, "subset": "task_evaluate", "bootstrap_n": 50, "seed": 2,
              "alpha": 0.05}
    whole = readings.posthoc(rows, lay, **kwargs)
    pid = rows["participant_id"].astype(str)
    blocks = readings.posthoc(iter([rows.loc[pid == "p1"], rows.loc[pid == "p4"]]), lay, **kwargs)
    pd.testing.assert_frame_equal(blocks, whole, check_exact=True)
    assert set(whole.loc[whole["kind"] == "feature", "name"]) == {"steps_total", "TST"}
    with pytest.raises(ValueError, match="two frames"):
        readings.posthoc([rows.loc[pid == "p1"], rows], lay, **kwargs)

def test_the_time_shift_floor_equals_a_hand_count_when_no_shift_can_hit():
    # One start holder: their stretch (columns 90-145) holds one scored window, the alarm's (column 120); every
    # other scored window lies outside it. A circular shift by 1..n-1 moves the alarm off that window, so no draw
    # hits: each draw's sensitivity is 0, and the observed hit's p-value is (0 + 1) / (200 + 1).
    values = np.full(N_DAYS, np.nan)
    values[:80] = 0.3
    values[120] = 0.95
    values[160:] = 0.3
    scores = _scores({"p1": {"daily.m1": values}})
    units = _units([("p1", "hot", "2022-04-01", "2022-06-03", "2022-05-27", "task_evaluate", True),
                    ("p1", "cold", "2022-01-01", "2022-03-21", None, "task_evaluate", True)])
    lay = layout.build(scores, units, None, outputs=["daily.m1"])
    table = readings.read(lay, _detector(lay), subset="task_evaluate", bootstrap_n=0, seed=0, alpha=0.05)
    assert _get(table, "sensitivity", lead_days=0, budget=None)["value"] == 1.0
    assert _get(table, "chance_time_shift", lead_days=0)["value"] == 0.0
    assert _get(table, "chance_time_shift_p", lead_days=0)["value"] == pytest.approx(1 / 201)
    # Floor (a): one alarm over 121 scored windows. The 56-day stretch holds one scored window, so the random
    # alarm has one chance, as the detector has: not 56. At a lead of
    # 28 days the stretch ends on column 118, before that window: no chance at all.
    p = 1 / 121
    assert _get(table, "chance_analytic", lead_days=0)["value"] == pytest.approx(p)
    assert _get(table, "chance_analytic", lead_days=14)["value"] == pytest.approx(p)
    assert _get(table, "chance_analytic", lead_days=28)["value"] == 0.0


def test_floor_a_is_not_a_number_where_a_stretch_is_longer_than_the_quiet_period():
    # The fixture's detector at R = 30: p1's stretch is 56 calendar days and p4's 39, so either can hold two alarms
    # 30 days apart and floor (a) is not exact. The row is NaN and its note names floor (b) and the longest
    # stretch at that lead (p1's: the anchor is column 146, so a lead of 1 still ends it on column 145, 56 days; 7,
    # on 139, 50 days; 14, on 132, 43). At a lead of at least 28 days each stretch ends on column 118, 29 days: no
    # longer than R, so floor (a) applies there, at the same six alarms over 750 scored windows.
    lay = _fixture()
    det = dataclasses.replace(_detector(lay), quiet_period=30)
    table = readings.read(lay, det, subset="task_evaluate", bootstrap_n=0, seed=0, alpha=0.05, surrogate=True)
    for lead, longest in ((0, 56), (1, 56), (7, 50), (14, 43)):
        row = _get(table, "chance_analytic", lead_days=lead)
        assert np.isnan(row["value"]) and row["n"] == 2
        assert row["note"] == (f"not applicable: a stretch longer than the quiet period (R = 30 < {longest} "
                               "days) can hold two alarms; read chance_time_shift (floor b)")
        # Floor (b) is read as before: it shifts the alarm series and needs no exactness condition.
        assert np.isfinite(_get(table, "chance_time_shift", lead_days=lead)["value"])
        # The note is the floors' alone: the sensitivity at every lead carries none.
        assert pd.isna(_get(table, "sensitivity", lead_days=lead, budget=None)["note"])
        assert np.isnan(_get(table, "chance_position_matched", lead_days=lead)["value"])
    at_28 = _get(table, "chance_analytic", lead_days=28)
    assert at_28["value"] == pytest.approx(29 * 6 / 750) and pd.isna(at_28["note"])
    # A start set with no scored start says so.
    empty = lay.starts.iloc[0:0]
    none = readings.read(lay, det, subset="task_evaluate", bootstrap_n=0, seed=0, alpha=0.05, surrogate=False,
                         readings={"nobody": empty})
    row = _get(none, "sensitivity", reading="nobody")
    assert np.isnan(row["value"]) and row["note"] == readings.NO_START_NOTE


def test_a_secondary_budget_rows_say_why_where_the_budget_is_out_of_reach():
    # Budget 12 at R = 56 is above the 6.52 alarms a person-year the quiet period allows: its rows carry the
    # note. Budget 0.5, here with no candidate meeting it, says the calibration reached none; budget 2 is plain.
    lay = _fixture()
    det = dataclasses.replace(_detector(lay), secondary={0.5: None, 1.0: 0.9, 2.0: 0.9, 12.0: 0.9})
    table = readings.read(lay, det, subset="task_evaluate", bootstrap_n=0, seed=0, alpha=0.05, surrogate=False)
    over = _get(table, "sensitivity", budget=12.0)
    assert over["value"] == 0.5 and over["note"].startswith("unreachable by construction: at R = 56")
    assert _get(table, "false_alarm_rate", budget=12.0)["note"] == over["note"]
    assert np.isnan(_get(table, "sensitivity", budget=0.5)["value"])
    assert _get(table, "sensitivity", budget=0.5)["note"] == readings.UNREACHED_NOTE
    assert pd.isna(_get(table, "sensitivity", budget=2.0)["note"])


def test_the_rate_matched_floor_reads_the_start_holders_own_cold_windows():
    # The start holders p1 and p4 have 90 scored cold windows each (January to March) and one alarm on them
    # (p1's column 20): p_h = 1 / 180. The core (p1, p2, p4) has 330 scored, non-frozen cold windows (p2's last 50
    # cold days are unscored) and three alarms on them: 3 / 330. Their ratio is 330 / 540.
    lay = _fixture()
    table = readings.read(lay, _detector(lay), subset="task_evaluate", bootstrap_n=0, seed=0, alpha=0.05,
                          surrogate=False)
    p_h = 1 / 180
    matched = _get(table, "chance_rate_matched", lead_days=0)
    assert matched["value"] == pytest.approx((56 * p_h + 39 * p_h) / 2) and matched["n"] == 2
    assert matched["note"] == readings.RATE_MATCHED_NOTE and "not a better floor" in matched["note"]
    ratio = _get(table, "holder_cold_alarm_ratio")
    assert ratio["value"] == pytest.approx(330 / 540) and ratio["n"] == 2 and pd.isna(ratio["lead_days"])
    assert ratio["note"] == readings.HOLDER_RATIO_NOTE
    # At a lead of 28 days each stretch holds 29 scored windows.
    assert _get(table, "chance_rate_matched", lead_days=28)["value"] == pytest.approx(29 * p_h)
    # With bootstrap draws the ratio carries an interval.
    drawn = readings.read(lay, _detector(lay), subset="task_evaluate", bootstrap_n=50, seed=0, alpha=0.1,
                          surrogate=False)
    row = _get(drawn, "holder_cold_alarm_ratio")
    assert np.isfinite(row["ci_low"]) and row["ci_low"] <= row["value"] <= row["ci_high"]
    # Where a stretch is longer than R the rate-matched floor is not applicable either.
    short = readings.read(lay, dataclasses.replace(_detector(lay), quiet_period=30), subset="task_evaluate",
                          bootstrap_n=0, seed=0, alpha=0.05, surrogate=False)
    row = _get(short, "chance_rate_matched", lead_days=0)
    assert np.isnan(row["value"]) and row["note"].startswith("not applicable")


def test_the_secondary_budgets_carry_both_floors_read_on_their_own_alarms():
    # Budget 4 at threshold 0.2: every scored day is over it, so each person alarms every R = 56 days from column 0:
    # p1 at 0, 56, 112, 168; p2 at 0, 56, 112 (unscored from 150); p3 and p4 four each: 15 alarms over 750 scored
    # windows, p = 0.02. Both stretches hold the alarm at column 112: sensitivity 1; floor (a)
    # mean(min(1, 0.02 * 56), min(1, 0.02 * 39)) = (1 + 0.78) / 2. Budget 2 at the detector's own threshold reads the
    # same alarms as the primary rows, shifted by the same draws: its floors equal the primary's.
    lay = _fixture()
    det = dataclasses.replace(_detector(lay), secondary={2.0: 0.9, 4.0: 0.2})
    table = readings.read(lay, det, subset="task_evaluate", bootstrap_n=0, seed=3, alpha=0.05)
    assert _get(table, "sensitivity", budget=4.0)["value"] == 1.0
    assert _get(table, "chance_analytic", budget=4.0)["value"] == pytest.approx((1 + 0.78) / 2)
    assert _get(table, "false_alarm_rate", budget=4.0)["value"] == pytest.approx(7 / (380 / 365.25))
    shifted = _get(table, "chance_time_shift", budget=4.0)
    assert 0.0 <= shifted["value"] <= 1.0 and shifted["lead_days"] == 0
    assert _get(table, "chance_time_shift_p", budget=4.0)["n"] == readings.SURROGATE_DRAWS
    for metric in ("chance_analytic", "chance_time_shift", "chance_time_shift_p"):
        assert _get(table, metric, budget=2.0)["value"] == pytest.approx(
            _get(table, metric, budget=None, lead_days=0)["value"])
    # The primary rows are what they were before the secondary rows were added: the draws are drawn once.
    alone = readings.read(lay, _detector(lay), subset="task_evaluate", bootstrap_n=0, seed=3, alpha=0.05)
    assert _get(alone, "chance_time_shift", budget=None, lead_days=0)["value"] == pytest.approx(
        _get(table, "chance_time_shift", budget=None, lead_days=0)["value"])


def _two_year_layout(*, flags=()) -> layout.Layout:
    # 500 days from 1 January 2022. y1's start is anchored on 27 May 2022 (column 146), an alarm in its stretch on
    # column 120: a hit. y2's start is anchored on 1 March 2023 (column 424), its stretch (columns 368-423) silent: a
    # miss; y2's one alarm is on column 300, a cold day.
    days = 500
    v1, v2 = np.full(days, 0.3), np.full(days, 0.3)
    v1[120], v2[300] = 0.95, 0.95
    outputs = {"y1": {"daily.m1": v1}, "y2": {"daily.m1": v2}}
    for name in flags:
        for person in outputs:
            outputs[person][name] = np.zeros(days)
    scores = _scores(outputs)
    units = _units([("y1", "hot", "2022-04-01", "2022-06-03", "2022-05-27", "task_select", True),
                    ("y1", "cold", "2022-01-01", "2022-03-31", None, "task_select", True),
                    ("y2", "hot", "2023-01-04", "2023-03-08", "2023-03-01", "task_select", True),
                    ("y2", "cold", "2022-01-01", "2022-12-31", None, "task_select", True)])
    return layout.build(scores, units, None, outputs=["daily.m1"], flags=flags)


def test_the_primary_starts_are_read_by_calendar_year_of_their_anchor():
    # Two alarms over 1,000 scored windows: p = 0.002, so each year's floor (a) is 0.002 * 56. Each year holds one
    # start, so the two years' surrogate means average to the whole set's.
    lay = _two_year_layout()
    table = readings.read(lay, _detector(lay), subset="task_select", bootstrap_n=0, seed=1, alpha=0.05)
    assert _get(table, "sensitivity", lead_days=0, budget=None)["value"] == 0.5
    for year, hit in ((2022, 1.0), (2023, 0.0)):
        stratum = f"anchor_year={year}"
        row = _get(table, "sensitivity", stratum=stratum)
        assert row["value"] == hit and row["n"] == 1 and row["lead_days"] == 0 and np.isnan(row["budget"])
        assert row["reading"] == readings.PRIMARY
        assert _get(table, "chance_analytic", stratum=stratum)["value"] == pytest.approx(0.002 * 56)
        assert _get(table, "chance_time_shift_p", stratum=stratum)["n"] == readings.SURROGATE_DRAWS
    by_year = [_get(table, "chance_time_shift", stratum=f"anchor_year={y}")["value"] for y in (2022, 2023)]
    assert np.mean(by_year) == pytest.approx(_get(table, "chance_time_shift", lead_days=0, budget=None)["value"])
    # The anchor-year strata hold the primary set's lead-0 sensitivity and floors.
    strata = table.loc[table["stratum"].str.startswith("anchor_year=").fillna(False).to_numpy(dtype=bool)]
    assert set(strata["metric"]) == {"sensitivity", "chance_analytic", "chance_time_shift", "chance_time_shift_p"}
    assert set(strata["reading"]) == {readings.PRIMARY} and (strata["lead_days"] == 0).all()


def test_the_curve_reads_the_pairs_at_every_candidate_and_equals_the_measures_at_the_threshold():
    # The fixture swept at 0.2, 0.9 and 1.0: the controls' false alarms per person-year (runs), the hit rate,
    # the chance reference and the improvement from the pairs (p1 with p2, p4 with p3).
    lay = _fixture()
    det = dataclasses.replace(_detector(lay), grid=np.array([0.2, 0.9, 1.0]))
    swept = measures.curve(lay, det, subset="task_select")
    assert list(swept.columns) == measures.CURVE_COLUMNS
    at = swept.set_index("threshold")
    assert at.loc[1.0, "hit_rate"] == 0.0 and at.loc[1.0, "false_alarms_per_person_year"] == 0.0
    table = measures.read(lay, det, subset="task_select", bootstrap_n=0, seed=0, alpha=0.05).rows
    for metric in ("hit_rate", "chance_reference", "improvement_over_chance"):
        row = table.loc[(table["metric"] == metric) & (table["budget"] == 1.0)].iloc[0]
        assert at.loc[0.9, metric] == pytest.approx(row["value"])
    rate = table.loc[(table["metric"] == "false_alarms_per_person_year") & (table["population"] == "controls")
                     & table["stratum"].isna() & (table["budget"] == 1.0)].iloc[0]
    assert at.loc[0.9, "false_alarms_per_person_year"] == pytest.approx(rate["value"])
    # The false alarms are non-decreasing as the threshold falls, for the single-day policy.
    assert (np.diff(swept["false_alarms_per_person_year"].to_numpy()) <= 0).all()


def test_the_null_z_on_the_core_cold_days_and_the_top_tenths_share_of_false_alarms():
    # One core person, cold for all 20 days, z alternating 0, 1, 0, 1 ...: mean 0.5, SD 0.5, lag-1 correlation -1,
    # lag-2 +1. A second core person with no z adds nothing but their false alarms.
    z = np.tile([0.0, 1.0], 10)
    daily = np.full(20, 0.3)
    scores = _scores({"a": {"daily.m1": daily, "z.m1": z}, "b": {"daily.m1": daily}})
    units = _units([("a", "cold", "2022-01-01", "2022-01-20", None, "task_select", True),
                    ("b", "cold", "2022-01-01", "2022-01-20", None, "task_select", True)])
    lay = layout.build(scores, units, None, outputs=["daily.m1", "z.m1"])
    table = readings.read(lay, _detector(lay), subset="task_select", bootstrap_n=0, seed=0, alpha=0.05,
                          surrogate=False)
    assert _get(table, "z_null_mean")["value"] == pytest.approx(0.5) and _get(table, "z_null_mean")["n"] == 20
    assert _get(table, "z_null_sd")["value"] == pytest.approx(0.5)
    assert _get(table, "z_null_quantile", stratum="q=0.5")["value"] == pytest.approx(0.5)
    assert _get(table, "z_null_autocorrelation", stratum="lag=1")["value"] == pytest.approx(-1.0)
    assert _get(table, "z_null_autocorrelation", stratum="lag=2")["value"] == pytest.approx(1.0)
    assert _get(table, "z_null_autocorrelation", stratum="lag=7")["n"] == 13
    # No alarm at 0.9: the top tenth's share has no false alarm to share, and says so.
    top = _get(table, "false_alarm_top_decile_share")
    assert np.isnan(top["value"]) and top["note"] == readings.NO_FALSE_ALARM_NOTE
    # The fixture's core: p2 raised 2 false alarms, p1 1, p4 0; its top tenth is one person, with 2 of 3.
    lay = _fixture()
    table = readings.read(lay, _detector(lay), subset="task_evaluate", bootstrap_n=0, seed=0, alpha=0.05,
                          surrogate=False)
    top = _get(table, "false_alarm_top_decile_share")
    assert top["value"] == pytest.approx(2 / 3) and top["n"] == 3
    assert not (table["metric"] == "z_null_mean").any()      # the fixture lays out no z: no row


def test_the_cores_false_alarms_are_read_by_month(monkeypatch):
    # January 2022: p1, p2 and p4 are cold all 31 days; p1's alarm on column 20 and p2's on column 10 are false:
    # 2 over 93 cold days. April 2022: only p2 is cold (30 days), with its alarm on column 100 (11 April).
    lay = _fixture()
    table = readings.read(lay, _detector(lay), subset="task_evaluate", bootstrap_n=20, seed=0, alpha=0.1,
                          surrogate=False)
    january = _get(table, "false_alarm_rate", stratum="month=2022-01")
    assert january["value"] == pytest.approx(2 / (93 / 365.25)) and january["n"] == 3
    assert january["note"] == readings.ON_GRID_NOTE and january["population"] == "controls"
    assert np.isfinite(january["ci_low"])
    assert _get(table, "false_alarm_rate", stratum="month=2022-04")["value"] == pytest.approx(1 / (30 / 365.25))
    assert _get(table, "false_alarm_rate", stratum="calendar_month=01")["value"] == pytest.approx(january["value"])
    # p3, outside the core, raised its false alarm in February: no February false alarm is counted.
    assert _get(table, "false_alarm_rate", stratum="month=2022-02")["value"] == 0.0
    # The headline rate is still the one over every cold day.
    assert _get(table, "false_alarm_rate", population="controls", budget=1.0)["value"] == pytest.approx(3 / (380 / 365.25))
    # Dated a person at a time, the rows are the same.
    monkeypatch.setattr(readings, "MONTH_BLOCK", 1)
    one = readings.read(lay, _detector(lay), subset="task_evaluate", bootstrap_n=20, seed=0, alpha=0.1,
                        surrogate=False)
    pd.testing.assert_frame_equal(one, table)


def test_the_hits_leads_are_placed_against_where_a_random_alarms_would_fall():
    # The longest stretch is 56 days: eight bins of a week. p1's hit (lead 26) is in 22-28. A random alarm's hits
    # fall on the stretches' scored windows alike: p1's 56 (seven a bin), p4's 39 at leads 18 to 56.
    lay = _fixture()
    table = readings.read(lay, _detector(lay), subset="task_evaluate", bootstrap_n=0, seed=0, alpha=0.05,
                          surrogate=False)
    bins = table.loc[table["metric"] == "lead_time_share", "stratum"].tolist()
    assert bins == [f"lead={a}-{a + 6}" for a in range(1, 57, 7)]
    assert _get(table, "lead_time_share", stratum="lead=22-28")["value"] == 1.0
    assert _get(table, "lead_time_share", stratum="lead=1-7")["value"] == 0.0
    assert _get(table, "lead_time_share_chance", stratum="lead=22-28")["value"] == pytest.approx(14 / 95)
    assert _get(table, "lead_time_share_chance", stratum="lead=1-7")["value"] == pytest.approx(7 / 95)
    assert _get(table, "lead_time_share_chance", stratum="lead=15-21")["value"] == pytest.approx(11 / 95)
    assert table.loc[table["metric"] == "lead_time_share_chance", "value"].sum() == pytest.approx(1.0)
    # No late window is read: no alarm can follow a record (the detector is dormant from it).
    assert "chance_late_analytic" not in set(table["metric"]) and "late_detection_share" not in set(table["metric"])


def test_a_reading_whose_control_is_only_in_its_own_label_file_keeps_its_pair():
    """A sensitivity labelling with a label file of its own (a larger population than the task's): its
    matched control ``x`` is in that file and not in the task's. On the task's cold days (the record step before
    ``experiments.novelty._reading_cold``) the pair is refused, ``x`` being outside the layout; on the reading's own
    layout (``experiments.novelty._reading_layout``) ``x`` is cold on every day of the case's hot days, keeps its
    pair, and its false alarm, on one of its own cold days, is counted."""
    from riseup.experiments import novelty

    control = _daily([10])                                  # a false alarm on 11 January, a cold day of x's
    scores = _scores({"s": {"daily.m1": _daily([120])}, "c": {"daily.m1": _daily([])}, "x": {"daily.m1": control}})
    task = _units([("s", "hot", "2022-04-01", "2022-06-03", "2022-05-27", "task_select", True),
                   ("s", "cold", "2022-01-01", "2022-03-31", None, "task_select", True),
                   ("c", "cold", "2022-01-01", "2022-07-19", None, "task_select", True)])
    reading_cold = _units([("s", "cold", "2022-01-01", "2022-03-31", None, "task_select", True),
                           ("c", "cold", "2022-01-01", "2022-07-19", None, "task_select", True),
                           ("x", "cold", "2022-01-01", "2022-07-19", None, "task_select", True)])
    hot = task.loc[task["kind"] == "hot"]
    starts = hot[["participant_id", "start_key", "anchor", "start", "end", "hot_pre", "hot_post", "task_set",
                  "representative"]].reset_index(drop=True)
    sets = pd.DataFrame([{"set_id": 0, "task": "state", "labelling": "x_state__own", "case_state": "hot_onset",
                          "role": role, "participant_id": person, "rank": rank, "window_start": hot["start"].iloc[0],
                          "window_end": hot["end"].iloc[0]} for rank, (role, person) in enumerate([("case", "s"),
                                                                                                   ("control", "x")])])
    subsets = pd.Series(["task_select"] * 3, index=["s", "c", "x"])
    matched = profiles.match_episodes(hot[["participant_id", "start", "end", "anchor", "label_state", "task_set"]],
                                      sets, labelling="x_state__own", subsets=subsets, selection=["task_select"],
                                      hot_pre=56, hot_post=7)
    pairs = {"x_state__own": (matched, True, {})}
    # The task's cold days: x is in no unit of the task, so its pair is left out.
    lay = layout.build(scores, task, None, outputs=["daily.m1"], people=["c", "s"]).with_starts(starts, None)
    before = novelty._paired(lay, pairs, "x_state__own", task)
    assert len(before.pairs) == 0
    assert before.pairs.refused.set_index("reason").loc["control_outside_layout", "n_pairs"] == 1
    # The reading's own file: x is cold throughout the case's hot days, so the pair is kept.
    own, cold = novelty._reading_layout(scores, ["task_select"], starts, None, reading_cold, outputs=["daily.m1"],
                                        records=None)
    after = novelty._paired(own, pairs, "x_state__own", cold)
    assert len(after.pairs) == 1 and after.people[after.pairs.control[0]] == "x"
    assert after.controls.tolist() == [after.people[i] == "x" for i in range(after.n_people)]
    table = measures.read(after, _detector(after), subset="task_select", reading="x_state__own", bootstrap_n=0,
                          seed=0, alpha=0.05).rows
    rows = table.loc[(table["budget"] == 1.0) & table["stratum"].isna()].set_index("metric")
    assert rows.loc["improvement_over_chance", "n"] == 1 and rows.loc["improvement_over_chance", "value"] == 1.0
    fa = table.loc[(table["metric"] == "false_alarms_per_person_year") & (table["population"] == "controls")
                   & (table["budget"] == 1.0) & table["stratum"].isna()]
    assert fa["value"].iloc[0] == pytest.approx(1 / (200 / episodes.PERSON_YEAR_DAYS))


# --- the candidate thresholds ----------------------------------------------------------------------------------------


def test_the_candidates_are_spread_evenly_in_the_log_of_the_share_of_days_at_or_above():
    """A million days valued 1 … 1,000,000: the steps are a constant ratio of the share at or above, so the largest
    candidates are one day apart, where evenly spaced quantiles leave a thousand days between the two largest."""
    grid = calibrate.spread(np.random.default_rng(0).permutation(np.arange(1.0, 1_000_001.0)))
    assert 700 < grid.size <= calibrate.CANDIDATES and (np.diff(grid) > 0).all()
    assert grid[:3].tolist() == [1.0, 13_735.0, 27_281.0]              # 100 %, 98.6 % and 97.3 % of days at or above
    assert grid[-3:].tolist() == [999_998.0, 999_999.0, 1_000_000.0]   # three days, two days, one day
    share = (1_000_001 - grid) / 1_000_000
    ratio = share[1:200] / share[:199]
    assert ratio.max() - ratio.min() < 1e-3 and ratio.mean() == pytest.approx(10 ** (-6 / 999), rel=1e-3)
    # About one false alarm a person-year of single days: the share of days is 1 / 365.25, and a step moves it 1.4 %.
    near = np.searchsorted(-share, -1 / 365.25)
    assert share[near - 1] / share[near] < 1.02


def test_a_statistic_of_few_distinct_values_gives_every_one_of_them():
    """A count of days in alarm takes few values: none is skipped, however rare (one day in a million holds 7)."""
    values = np.random.default_rng(0).choice([0.0, 1.0, 2.0, 3.0], 1_000_000, p=[0.9, 0.07, 0.02, 0.01])
    values[123_456] = 7.0
    assert calibrate.spread(values).tolist() == [0.0, 1.0, 2.0, 3.0, 7.0]
    assert calibrate.spread(np.arange(900.0)).size == 900 and calibrate.spread(np.empty(0)).size == 0


def test_every_candidate_is_a_value_the_statistic_takes_and_the_extremes_are_candidates():
    values = np.random.default_rng(1).standard_normal(50_000)
    grid = calibrate.spread(values.copy())
    assert np.isin(grid, values).all() and grid[0] == values.min() and grid[-1] == values.max()
    assert grid.size <= calibrate.CANDIDATES


def test_the_scoring_configuration_records_the_candidates_rule():
    """Entries calibrated on other candidates hash another configuration, so they are never read back."""
    down = calibrate.parse_downstream({"strict": 1.0, "lenient": 2.0}, [1], [{"policy": "threshold"}], quiet_period=7)
    assert down.record()["candidates"] == {"rule": "log_share_at_or_above", "n": 1000}
    assert calibrate.CANDIDATES_RULE == "log_share_at_or_above"
