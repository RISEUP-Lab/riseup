"""Further readings of a novelty record,
on hand counts.

- **The position-matched floor on the diagnostics' rows**: ``rounds`` and ``replication`` read it as
  ``readings.read`` does at lead 0, each part from its own people's rates; beside it the ``lift``.
- **False alarms by days since a bridged gap**: a fixture person with gaps of 20, 40 and 400 days under
  ``reset_after_days`` 365, a second whose record ends with cold days past the grid, a third whose only gap ends on a
  frozen window.
- **A detector with no burn-in** (the population comparator): both readings are defined, counted from the person's
  first processed window, and their rows say so.
- **The alarm profile**: alarms at known offsets from two anchors, every column against a count made day by
  day.
- **Old records**: a table written before the new columns reads back with them NaN; a record without the alarm
  profile reads ``None`` for it; a record whose random-alarm check is the form before the quiet period is refused
  where the check is read (its measures, its curve, its leaderboard (b)).
"""

from __future__ import annotations

import math
import types

import numpy as np
import pandas as pd
import pytest

from riseup.analysis.io import results as results_store
from riseup.analysis.novelty import diagnostics, layout, readings
from riseup.analysis.novelty.calibrate import Configuration
from riseup.preprocessing import schema
from tests.analysis.novelty import test_evaluation as ev

DAY0 = pd.Timestamp("2022-01-01")
YEAR = 365.25


def _day(col: int) -> str:
    return str((DAY0 + pd.Timedelta(col, "D")).date())


def _stream(spans: dict[str, list[tuple[int, int, str]]], alarms_at: dict[str, list[int]]) -> pd.DataFrame:
    """A round's ``scores`` rows as the scorer writes them: every processed window (``spans``: per person, ``(first
    day, last day, kind)``, kind ``burn``, ``scored`` or ``frozen``) has ``joined``, ``frozen`` and ``burn_in`` rows,
    and every window but a burn-in one a ``daily.m1`` of 0.3, or 0.95 on ``alarms_at``'s days."""
    frames = []
    for person, parts in spans.items():
        for lo, hi, kind in parts:
            days = np.arange(lo, hi + 1)
            dates = DAY0 + pd.to_timedelta(days, unit="D")
            flags = {"joined": 1.0, "frozen": float(kind == "frozen"), "burn_in": float(kind == "burn")}
            for output, value in flags.items():
                frames.append(pd.DataFrame({"participant_id": person, "date": dates, "output": output,
                                            "value": value}))
            if kind != "burn":
                values = np.where(np.isin(days, alarms_at.get(person, [])), 0.95, 0.3)
                frames.append(pd.DataFrame({"participant_id": person, "date": dates, "output": "daily.m1",
                                            "value": values}))
    return pd.concat(frames, ignore_index=True)


def _detector(quiet_period: int = 56) -> readings.Detector:
    return readings.Detector(configuration=Configuration(m=1, policy=ev.THRESHOLD), threshold=0.9,
                             quiet_period=quiet_period, budget=1.0, grid=np.array([0.9]), secondary={})


def _rows(table: pd.DataFrame, prefix: str) -> pd.DataFrame:
    keep = table["stratum"].astype("string").str.startswith(prefix).fillna(False).to_numpy(dtype=bool)
    return table.loc[keep].set_index("stratum")


# --- the position-matched floor and the lift on the diagnostics' rows --------------------------------------------


def test_the_rounds_rows_read_the_position_matched_floor_of_each_parts_own_people():
    """The position-matched columns. ``ev._burn_in_fixture``'s two people in ``task_fit`` and a third, q3,
    in ``task_select``, alarming on columns 250 and 320 (240 and 310 days after its burn-in: the band [180, 365)). The
    ``task_fit`` part's floor is the readings' 56 / 306 on its own layout (one alarm over 306 windows in that band), q3
    moving nothing; over both sets the band holds q3's 185 windows and two more alarms: 56 × 3 / 491."""
    lay = ev._burn_in_fixture("task_fit", extra={"q3": ([250, 320], "task_select")})
    det = _detector()
    subsets_in = [("task_fit+task_select", ("task_fit", "task_select")), ("task_fit", ("task_fit",))]
    chosen = diagnostics.RoundConfiguration(det.configuration, det.threshold)
    found = diagnostics.read_round({"task_fit+task_select": lay}, subsets_in, round_id="r", setting="{}",
                                   daily_outputs=["daily.m1"], feature_frames=None, feature_outputs=[],
                                   directions={}, configurations=[chosen], chosen=chosen,
                                   selection_label="task_fit+task_select", quiet_period=det.quiet_period,
                                   bootstrap_n=0, seed=0, alpha=0.05)
    rows = {r["task_set"]: r for r in found["rows"]["rounds"]}
    assert rows["task_fit"]["chance_position_matched"] == pytest.approx(56 / 306)
    assert rows["task_fit+task_select"]["chance_position_matched"] == pytest.approx(56 * 3 / 491)
    # As readings.read reads it on the part laid out on its own.
    alone = lay.take(pd.Series(lay.subset, dtype=object).eq("task_fit").to_numpy(dtype=bool))
    table = readings.read(alone, det, subset="task_fit", bootstrap_n=0, seed=0, alpha=0.05, surrogate=False)
    assert rows["task_fit"]["chance_position_matched"] == pytest.approx(
        ev._get(table, "chance_position_matched", lead_days=0, budget=None)["value"])
    # The lift: the sensitivity over floor (b), on every row; frame order puts the new columns last before rung.
    for row in rows.values():
        assert row["lift"] == pytest.approx(diagnostics.lift(row["sensitivity"], row["chance_time_shift"]),
                                            nan_ok=True)
    frame = diagnostics.frame("rounds", found["rows"]["rounds"])
    assert list(frame.columns)[-2:] == ["chance_position_matched", "lift"]


def test_the_replication_row_reads_the_same_floor_and_lift_on_test_select():
    lay = ev._burn_in_fixture("task_select")
    det = _detector()
    part = diagnostics.part_of(lay, "task_select", ("task_select",))
    al = diagnostics.alarms_on(lay, det.configuration, det.threshold, quiet_period=det.quiet_period,
                               band=diagnostics.position_bands(lay))
    read = diagnostics.read_alarms(lay, al, part, quiet_period=det.quiet_period,
                                   fractions=diagnostics.shift_fractions(lay, part, seed=0))
    chosen = types.SimpleNamespace(configuration=det.configuration, threshold=det.threshold, score=0.1,
                                   hit_rate=0.0, n_starts=1)
    row = diagnostics.replication_row("rung", diagnostics.replication_candidate("r", chosen, read))
    assert row["task_select_chance_position_matched"] == pytest.approx(56 / 306)
    assert row["task_select_lift"] == pytest.approx(diagnostics.lift(read["sensitivity"], read["chance_time_shift"]),
                                                    nan_ok=True)
    assert set(diagnostics.replication_row("overall", None)) == set(diagnostics.TABLE_COLUMNS["replication"])
    # Without the bands the floor is not read (NaN), never a number made of nothing.
    bare = diagnostics.alarms_on(lay, det.configuration, det.threshold, quiet_period=det.quiet_period)
    assert math.isnan(diagnostics.read_alarms(lay, bare, part, quiet_period=det.quiet_period,
                                              fractions=diagnostics.shift_fractions(lay, part, seed=0))
                      ["chance_position_matched"])


def test_the_lift_is_the_sensitivity_over_floor_b_and_nan_where_that_floor_is_zero_or_missing():
    assert diagnostics.lift(0.2, 0.05) == pytest.approx(4.0)
    assert diagnostics.lift(0.0, 0.05) == 0.0
    for floor in (0.0, float("nan")):
        assert math.isnan(diagnostics.lift(0.2, floor))
    assert math.isnan(diagnostics.lift(float("nan"), 0.1))


# --- the false alarms by days since a bridged gap -----------------------------------------------------------------


def _gap_fixture() -> layout.Layout:
    """``reset_after_days`` 365, every person core but g4, cold days throughout:

    - g1: burn-in 0-9; gaps of 20 (100-119: under 28 days, no bridged gap), 40 (200-239: bridged, ends on 240) and 400
      days (400-799: a restart on 800, burn-in 800-809); alarms on 50, 250, 300, 350 and 850; cold 0-949 (its grid
      ends on 899, the longest record, so 900-949 lie past it);
    - g2: burn-in 0-9; a gap of 30 days (100-129: bridged, ends on 130), scored to 599; alarms on 20, 140 and 550;
      cold 0-1000 (900-1000 past the grid, 770 days and more after the gap);
    - g3: burn-in 0-9; a gap of 30 days ending on a frozen window (130-159 frozen), then a restart (burn-in 160-169):
      no bridged gap; an alarm on 200; cold 0-299;
    - g4 (not core): g2's record, an alarm on 145.
    """
    spans = {
        "g1": [(0, 9, "burn"), (10, 99, "scored"), (120, 199, "scored"), (240, 399, "scored"), (800, 809, "burn"),
               (810, 899, "scored")],
        "g2": [(0, 9, "burn"), (10, 99, "scored"), (130, 599, "scored")],
        "g3": [(0, 9, "burn"), (10, 99, "scored"), (130, 159, "frozen"), (160, 169, "burn"), (170, 299, "scored")],
        "g4": [(0, 9, "burn"), (10, 99, "scored"), (130, 599, "scored")],
    }
    scores = _stream(spans, {"g1": [50, 250, 300, 350, 850], "g2": [20, 140, 550], "g3": [200], "g4": [145]})
    units = ev._units([("g1", "cold", _day(0), _day(949), None, "task_fit", True),
                       ("g2", "cold", _day(0), _day(1000), None, "task_fit", True),
                       ("g3", "cold", _day(0), _day(299), None, "task_fit", True),
                       ("g4", "cold", _day(0), _day(1000), None, "task_fit", False)])
    return layout.build(scores, units, None, outputs=["daily.m1"], flags=layout.FLAG_OUTPUTS)


def test_the_false_alarms_by_days_since_a_bridged_gap_equal_a_hand_count():
    """By band (days since the gap's end; g1's after 240, g2's after 130):

    ======== ============================================ ========================== ==============
    band     g1                                           g2                         false alarms
    ======== ============================================ ========================== ==============
    0-30     240-269 (30)                                 130-159 (30)               250, 140
    30-90    270-329 (60)                                 160-219 (60)               300
    90-365   330-604 (275, the 400-day gap's days in)     220-494 (275)              350
    365-plus 605-799 (195; the restart on 800 ends it)    495-1000 (506, 101 past)   550
    none     0-239 and 800-949 (390)                      0-129 (130)                50, 850, 20, g3's 200
    ======== ============================================ ========================== ==============

    and g3's 300 cold days are all none (its gap ends on a frozen window). The bands add up to the headline rate."""
    lay = _gap_fixture()
    table = readings.read(lay, _detector(quiet_period=1), subset="task_fit", bootstrap_n=0, seed=0, alpha=0.05,
                          surrogate=False, reset_after_days=365)
    rows = _rows(table, f"{readings.SINCE_GAP_STRATUM}=")
    expected = {"0-30": (2, 60), "30-90": (1, 120), "90-365": (1, 550), "365-plus": (1, 701), "none": (4, 820)}
    assert list(rows.index) == [f"{readings.SINCE_GAP_STRATUM}={k}" for k in expected]
    for band, (alarms_, days) in expected.items():
        row = rows.loc[f"{readings.SINCE_GAP_STRATUM}={band}"]
        assert row["value"] == pytest.approx(alarms_ / (days / YEAR)), band
        assert row["metric"] == "false_alarm_rate" and row["population"] == "controls" and pd.isna(row["budget"])
        assert row["note"] == readings.GAP_NOTE
    assert rows["n"].tolist() == [2, 2, 2, 2, 3]
    headline = ev._get(table, "false_alarm_rate", population="controls", budget=1.0)["value"]
    assert headline == pytest.approx(9 / (2251 / YEAR))
    # Without the task's reset_after_days the rows are not read.
    bare = readings.read(lay, _detector(quiet_period=1), subset="task_fit", bootstrap_n=0, seed=0, alpha=0.05,
                         surrogate=False)
    assert _rows(bare, f"{readings.SINCE_GAP_STRATUM}=").empty


def test_the_gap_bands_add_up_to_every_cold_day_and_every_false_alarm_person_by_person():
    lay = _gap_fixture()
    alarm = readings._alarms(lay, _detector(quiet_period=1), 0.9)
    cold_n, false_n = readings._gap_bands(lay, alarm, reset_after_days=365)
    np.testing.assert_array_equal(cold_n.sum(axis=1), lay.cold_days)
    np.testing.assert_array_equal(false_n.sum(axis=1), (alarm & lay.cold).sum(axis=1))
    # A layout that does not mark the processed windows (no frozen flag) has no such reading.
    import dataclasses
    assert readings._gap_bands(dataclasses.replace(lay, flags={}), alarm, reset_after_days=365) is None


# --- a detector with no burn-in (the population comparator) -------------------------------------------------------


def test_with_no_burn_in_both_readings_count_from_the_first_processed_window_and_say_so():
    """Two people as the comparator writes them (``burn_in`` 0 on every processed window), ``reset_after_days`` 365.
    c1: windows 0-99 and 140-399 (a bridged gap of 40 days, ends on 140), alarms on 150 and 300, cold 0-399. c2: windows
    0-399, alarms on 20 and 200, a start anchored on 300 (stretch 244-299), cold 0-243 and 308-399.

    The position-matched floor: c2's stretch lies 244-299 days from c2's first window, the band [180, 365), whose cold
    windows (c1's 180-364, c2's 180-243 and 308-364: 306) hold two alarms (c1's 300, c2's 200): 56 × 2 / 306. The gap
    bands: c1's 140-169 (0-30, the alarm on 150), 170-229 (30-90), 230-399 (90-365, the alarm on 300), 0-139 none; c2's
    336 cold days none (alarms on 20 and 200)."""
    spans = {"c1": [(0, 99, "scored"), (140, 399, "scored")], "c2": [(0, 399, "scored")]}
    scores = _stream(spans, {"c1": [150, 300], "c2": [20, 200]})
    units = ev._units([("c1", "cold", _day(0), _day(399), None, "task_fit", True),
                       ("c2", "hot", _day(244), _day(307), _day(300), "task_fit", True),
                       ("c2", "cold", _day(0), _day(243), None, "task_fit", True),
                       ("c2", "cold", _day(308), _day(399), None, "task_fit", True)])
    lay = layout.build(scores, units, None, outputs=["daily.m1"], flags=layout.FLAG_OUTPUTS)
    assert not lay.series.restart.any()
    table = readings.read(lay, _detector(), subset="task_fit", bootstrap_n=0, seed=0, alpha=0.05, surrogate=False,
                          reset_after_days=365)
    row = ev._get(table, "chance_position_matched", lead_days=0, budget=None)
    assert row["value"] == pytest.approx(56 * 2 / 306)
    assert row["note"] == f"{readings.POSITION_NOTE}; {readings.NO_BURN_IN_NOTE}"
    rows = _rows(table, f"{readings.SINCE_GAP_STRATUM}=")
    s = readings.SINCE_GAP_STRATUM
    assert rows.loc[f"{s}=0-30", "value"] == pytest.approx(1 / (30 / YEAR))
    assert rows.loc[f"{s}=30-90", "value"] == 0.0
    assert rows.loc[f"{s}=90-365", "value"] == pytest.approx(1 / (170 / YEAR))
    assert math.isnan(rows.loc[f"{s}=365-plus", "value"]) and rows.loc[f"{s}=365-plus", "n"] == 0
    assert rows.loc[f"{s}=none", "value"] == pytest.approx(2 / ((140 + 336) / YEAR))
    assert set(rows["note"]) == {f"{readings.GAP_NOTE}; {readings.NO_BURN_IN_NOTE}"}
    # The diagnostics' rounds row reads the same floor.
    part = diagnostics.part_of(lay, "task_fit", ("task_fit",))
    al = diagnostics.alarms_on(lay, _detector().configuration, 0.9, quiet_period=56,
                               band=diagnostics.position_bands(lay))
    found = diagnostics.read_alarms(lay, al, part, quiet_period=56,
                                    fractions=diagnostics.shift_fractions(lay, part, seed=0))
    assert found["chance_position_matched"] == pytest.approx(56 * 2 / 306)


# --- the alarm profile --------------------------------------------------------------------------------------------


H_ANCHOR = {"h1": 400, "h2": 500}
H_ALARMS = {"h1": [100, 370, 405], "h2": [470, 590], "c3": [50, 250]}
H_FROZEN = (400, 430)
H_COLD = {"h1": (0, 300), "h2": (0, 400), "c3": (0, 599)}


def _profile_fixture() -> layout.Layout:
    """Three core people over 600 days, burn-in 0-9: h1 anchored on 400 (dormant 400-430, a score of 0.95 stored at
    offsets -300, -30 and +5, the last on a dormant day, which no alarm policy reads), h2 anchored on 500 (alarms at
    -30 and +90), c3 with no start (alarms on 50 and 250); cold days h1 0-300, h2 0-400, c3 0-599."""
    spans = {"h1": [(0, 9, "burn"), (10, 399, "scored"), (400, 430, "frozen"), (431, 599, "scored")],
             "h2": [(0, 9, "burn"), (10, 599, "scored")], "c3": [(0, 9, "burn"), (10, 599, "scored")]}
    rows = [(p, "cold", _day(lo), _day(hi), None, "task_fit", True) for p, (lo, hi) in H_COLD.items()]
    rows += [(p, "hot", _day(a - 56), _day(a + 7), _day(a), "task_fit", True) for p, a in H_ANCHOR.items()]
    return layout.build(_stream(spans, H_ALARMS), ev._units(rows), None, outputs=["daily.m1"],
                        flags=layout.FLAG_OUTPUTS)


def _hand_profile():
    """The alarm profile counted day by day: the band rates over every scored cold window, then per bin each anchor's
    windows with a score (days 10-599 less h1's dormant days, whose stored scores the layout withholds), their
    alarms and their bands' rates. No window with a score is dormant, so the frozen count is 0."""
    edges = readings.POSITION_BANDS
    band_of = lambda day: max(k for k, e in enumerate(edges) if day - 10 >= e)  # noqa: E731
    windows, alarms_ = np.zeros(len(edges)), np.zeros(len(edges))
    for person, (lo, hi) in H_COLD.items():
        for day in range(max(lo, 10), hi + 1):
            if person == "h1" and H_FROZEN[0] <= day <= H_FROZEN[1]:
                continue
            windows[band_of(day)] += 1
            alarms_[band_of(day)] += day in H_ALARMS[person]
    rates = alarms_ / windows
    bins = []
    for a in range(-364, 182, 14):
        n = hits = frozen = chance = 0
        for person, anchor in H_ANCHOR.items():
            for day in range(anchor + a, anchor + a + 14):
                if not 10 <= day <= 599 or (person == "h1" and H_FROZEN[0] <= day <= H_FROZEN[1]):
                    continue
                n += 1
                hits += day in H_ALARMS[person]
                chance += rates[band_of(day)]
        bins.append((a, a + 13, n, hits, frozen, chance))
    return bins, alarms_.sum() / windows.sum()


def test_the_alarm_profile_equals_a_hand_count_of_alarms_at_known_offsets():
    """Bin 4 ([-308, -295]) holds h1's alarm at -300 over both anchors' 28 windows; bin 23 ([-42, -29])
    both alarms at -30; bin 26 ([0, 13]) h2's 14 windows alone and no alarm: h1 is dormant on all of its 14, and the
    0.95 stored at +5 raises none; bin 28 ([28, 41]) 25 windows, h1 dormant on three; bin 32 ([84, 97]) h2's at +90;
    h2's record ends at +99, so bin 33 holds 16 windows and the last five h1's 14 alone."""
    lay = _profile_fixture()
    det = _detector(quiet_period=7)
    part = diagnostics.part_of(lay, "task_fit", ("task_fit",))
    al = diagnostics.alarms_on(lay, det.configuration, det.threshold, quiet_period=det.quiet_period,
                               band=diagnostics.position_bands(lay), profile=True)
    rows = diagnostics.alarm_profile(lay, al, part, round_id="r", configuration="M1:threshold", bootstrap_n=200,
                                     seed=0, alpha=0.05)
    frame = diagnostics.frame("alarm_profile", rows)
    assert len(frame) == 39 and frame["offset_start"].iloc[26] == 0 and frame["offset_end"].iloc[-1] == 181
    bins, cold_rate = _hand_profile()
    for (lo, hi, n, hits, frozen, chance), (_, row) in zip(bins, frame.iterrows()):
        assert (row["offset_start"], row["offset_end"], row["n_windows"]) == (lo, hi, n)
        assert row["alarm_rate"] == pytest.approx(hits / n)
        assert row["frozen_share"] == pytest.approx(frozen / n)
        assert row["chance_position_matched"] == pytest.approx(chance / n)
        assert row["cold_rate"] == pytest.approx(cold_rate) == pytest.approx(3 / 1272)
        assert row["n_starts"] == (2 if n > 14 else 1)             # one start alone where h1 is dormant throughout
        if row["n_starts"] == 2:
            assert row["ci_low"] <= row["alarm_rate"] <= row["ci_high"]
        else:  # h1's start alone: no draw can differ from one holder, so no interval (bootstrap.can_vary)
            assert np.isnan(row["ci_low"]) and np.isnan(row["ci_high"])
    by_start = frame.set_index("offset_start")
    assert by_start.loc[-308, "alarm_rate"] == pytest.approx(1 / 28)
    assert by_start.loc[-42, "alarm_rate"] == pytest.approx(2 / 28)
    assert by_start.loc[0, "alarm_rate"] == 0 and by_start.loc[0, "n_windows"] == 14
    assert by_start.loc[28, "n_windows"] == 25 and (frame["frozen_share"] == 0).all()
    assert by_start.loc[84, "alarm_rate"] == pytest.approx(1 / 28) and by_start.loc[98, "n_windows"] == 16
    # In a round's diagnostics, at its chosen configuration, beside its rounds row; none for a round with none.
    chosen = diagnostics.RoundConfiguration(det.configuration, det.threshold)
    found = diagnostics.read_round({"task_fit": lay}, [("task_fit", ("task_fit",))], round_id="r", setting="{}",
                                   daily_outputs=["daily.m1"], feature_frames=None, feature_outputs=[],
                                   directions={}, configurations=[chosen], chosen=chosen, selection_label="task_fit",
                                   quiet_period=7, bootstrap_n=200, seed=0, alpha=0.05)
    pd.testing.assert_frame_equal(diagnostics.frame("alarm_profile", found["rows"]["alarm_profile"]), frame)
    failed = diagnostics.read_round({"task_fit": lay}, [("task_fit", ("task_fit",))], round_id="r", setting="{}",
                                    daily_outputs=["daily.m1"], feature_frames=None, feature_outputs=[],
                                    directions={}, configurations=[], chosen=None, selection_label="task_fit",
                                    quiet_period=7, bootstrap_n=0, seed=0, alpha=0.05)
    assert failed["rows"]["alarm_profile"] == []


def test_the_alarm_profile_needs_its_counts():
    lay = _profile_fixture()
    part = diagnostics.part_of(lay, "task_fit", ("task_fit",))
    al = diagnostics.alarms_on(lay, _detector().configuration, 0.9, quiet_period=7)
    with pytest.raises(ValueError, match="profile=True"):
        diagnostics.alarm_profile(lay, al, part, round_id="r", configuration="c", bootstrap_n=0, seed=0, alpha=0.05)


# --- old records ------------------------------------------------------------------------------------------------


def _write(root, analysis_id: str, name: str, frame: pd.DataFrame, *, record: dict | None = None) -> None:
    """A novelty table and its record (``record.json``: by default today's ``novelty.diagnostics`` entry)."""
    import json

    where = results_store.analysis_dir(root, analysis_id)
    where.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(where / f"novelty_{name}.parquet", index=False)
    body = {"novelty": {"diagnostics": diagnostics.record_entry()}} if record is None else record
    (where / "record.json").write_text(json.dumps(body), encoding="utf-8", newline="\n")


@pytest.mark.parametrize("name", sorted(diagnostics.ADDED_COLUMNS))
def test_a_table_written_before_its_new_columns_reads_back_with_them_nan(tmp_path, name):
    analysis_id = "ex-0123456789abcdef"
    old = [c for c in results_store.novelty_columns(name) if c not in diagnostics.ADDED_COLUMNS[name]]
    frame = pd.DataFrame({c: pd.Series([1.0, 2.0]) if c not in ("rung",) else ["a", "b"] for c in old})
    _write(tmp_path, analysis_id, name, frame)
    got = results_store.read_novelty_table(tmp_path, analysis_id, name)
    assert list(got.columns) == results_store.novelty_columns(name)
    for column in diagnostics.ADDED_COLUMNS[name]:
        assert got[column].isna().all() and str(got[column].dtype) == "float64"
    pd.testing.assert_frame_equal(got[old], frame)
    # Any other column list is refused: a column missing that is not one of the added ones, or the order moved.
    _write(tmp_path, analysis_id, name, frame.drop(columns=[old[1]]))
    with pytest.raises(schema.SchemaError, match="written before them"):
        results_store.read_novelty_table(tmp_path, analysis_id, name)
    _write(tmp_path, analysis_id, name, frame[[old[1], old[0], *old[2:]]])
    with pytest.raises(schema.SchemaError):
        results_store.read_novelty_table(tmp_path, analysis_id, name)


@pytest.mark.parametrize("name", diagnostics.CHANCE_RANDOM_TABLES)
def test_a_record_whose_random_alarm_check_is_the_old_form_is_refused_where_it_is_read(tmp_path, name):
    """A record whose novelty.diagnostics does not say chance_random_form "renewal" holds under chance_random
    a figure today's code would not write (the Poisson figure, with no form; under "quiet_period", min(1, λd/365.25),
    a figure even where today's check has none): its measures and its curve are refused, naming --rescore and what
    the record holds; its other tables still read."""
    analysis_id = "ex-0123456789abcdef"
    frame = pd.DataFrame({c: pd.Series([1.0, 2.0]) if c != "rung" else ["a", "b"]
                          for c in results_store.novelty_columns(name)})
    assert diagnostics.record_entry()["chance_random_form"] == diagnostics.CHANCE_RANDOM_FORM == "renewal"
    old_entry = {k: v for k, v in diagnostics.record_entry().items() if k != "chance_random_form"}
    for record, held in (({"novelty": {"diagnostics": old_entry}}, "the form without a quiet period"),
                         ({"novelty": {}}, "the form without a quiet period"),
                         ({"novelty": {"diagnostics": {**old_entry, "chance_random_form": "quiet_period"}}},
                          r"min\(1, rate \* hot days / 365.25\)"),
                         ({"novelty": {"diagnostics": {**old_entry, "chance_random_form": "poisson"}}},
                          "a form this code does not know")):
        _write(tmp_path, analysis_id, name, frame, record=record)
        with pytest.raises(schema.SchemaError, match=f"{held}.*--rescore"):
            results_store.read_novelty_table(tmp_path, analysis_id, name)
    rounds = pd.DataFrame({c: pd.Series([1.0]) if c != "rung" else ["a"] for c in results_store.novelty_columns("rounds")})
    _write(tmp_path, analysis_id, "rounds", rounds, record={"novelty": {"diagnostics": old_entry}})
    assert len(results_store.read_novelty_table(tmp_path, analysis_id, "rounds")) == 1
    _write(tmp_path, analysis_id, name, frame)
    assert list(results_store.read_novelty_table(tmp_path, analysis_id, name).columns) == list(frame.columns)


def test_a_curve_without_the_poisson_column_is_refused_never_read_with_it_nan(tmp_path):
    """A curve lacking chance_random_poisson was written before the quiet-period check, so its record is refused for
    its form first, naming --rescore; the curve has no entry in ADDED_COLUMNS, so even beside today's record such a
    column list is refused, never read back with the column NaN."""
    assert "curve" not in diagnostics.ADDED_COLUMNS
    analysis_id = "ex-0123456789abcdef"
    old = [c for c in results_store.novelty_columns("curve") if c != "chance_random_poisson"]
    frame = pd.DataFrame({c: pd.Series([1.0, 2.0]) if c != "rung" else ["a", "b"] for c in old})
    old_entry = {k: v for k, v in diagnostics.record_entry().items() if k != "chance_random_form"}
    _write(tmp_path, analysis_id, "curve", frame, record={"novelty": {"diagnostics": old_entry}})
    with pytest.raises(schema.SchemaError, match="--rescore"):
        results_store.read_novelty_table(tmp_path, analysis_id, "curve")
    _write(tmp_path, analysis_id, "curve", frame)
    with pytest.raises(schema.SchemaError, match="columns must be exactly"):
        results_store.read_novelty_table(tmp_path, analysis_id, "curve")


def test_an_old_novelty_records_leaderboard_is_refused_where_it_is_read(tmp_path):
    """At leaderboard (b): a novelty record's results hold chance_random, an earlier figure in a record that
    does not say chance_random_form "renewal", so ``read_experiment`` refuses the record, naming --rescore; a record of
    today's form reads, and a record of another task kind, which holds no such check, is not asked for the mark."""
    import json

    from riseup.models import schema as models_schema

    analysis_id = "ex-0123456789abcdef"
    where = results_store.analysis_dir(tmp_path, analysis_id)
    where.mkdir(parents=True)
    pd.DataFrame(columns=models_schema.experiment_result_columns("classes")).astype(
        models_schema.experiment_result_dtypes("classes")).to_parquet(where / results_store.RESULTS)
    pd.DataFrame(columns=models_schema.paired_columns("classes")).astype(
        models_schema.paired_dtypes("classes")).to_parquet(where / results_store.PAIRED)

    def record(task_kind: str, novelty: dict | None) -> None:
        body = {"units": {"task_kind": task_kind}, **({} if novelty is None else {"novelty": novelty})}
        (where / results_store.RECORD).write_text(json.dumps(body), encoding="utf-8", newline="\n")

    old_entry = {k: v for k, v in diagnostics.record_entry().items() if k != "chance_random_form"}
    for novelty in ({"diagnostics": old_entry}, {}, {"diagnostics": {**old_entry, "chance_random_form": "poisson"}},
                    {"diagnostics": {**old_entry, "chance_random_form": "quiet_period"}}):
        record(models_schema.NOVELTY, novelty)
        with pytest.raises(schema.SchemaError, match="--rescore") as refused:
            results_store.read_experiment(tmp_path, analysis_id)
        assert f"{results_store.RESULTS} of experiment {analysis_id}" in str(refused.value)
    record(models_schema.NOVELTY, {"diagnostics": diagnostics.record_entry()})
    assert len(results_store.read_experiment(tmp_path, analysis_id).results) == 0
    record(models_schema.BINARY, None)
    assert len(results_store.read_experiment(tmp_path, analysis_id).results) == 0


def test_a_record_without_the_alarm_profile_reads_none_for_it(tmp_path):
    assert "alarm_profile" in results_store.NOVELTY_TABLES
    assert results_store.read_novelty_table(tmp_path, "ex-0123456789abcdef", "alarm_profile") is None
    assert results_store.novelty_columns("alarm_profile") == [*diagnostics.TABLE_COLUMNS["alarm_profile"], "rung"]
    assert "alarm_profile" in diagnostics.STATEMENTS


# --- a reading whose own people cannot be resampled has no interval -----------------------------------------------


def test_a_reading_on_one_start_holder_has_no_interval_and_the_same_estimate():
    """``readings.read`` resamples the subset's people within two strata (holds a start or not), and each reading has
    its interval only where a draw can differ on the people it reads (``bootstrap.can_vary``). With h2 left out, h1
    is the one start holder: the sensitivity, which reads the holders alone, gets NaN bounds instead of an interval
    of width zero, and its value is the one read with no draws. The core's false-alarm rate reads h1 and c3, one in
    each stratum, so it has none either. With h1 and h2 both holders the sensitivity keeps its interval, and the core's
    three people theirs."""
    lay = _profile_fixture()
    det = _detector(quiet_period=7)

    def sensitivity_and_core(table):
        keep = ((table["metric"] == "sensitivity") & (table["reading"] == readings.PRIMARY)
                & (table["lead_days"] == 0) & table["stratum"].isna() & table["budget"].isna())
        core = (table["metric"] == "false_alarm_rate") & (table["population"] == "controls") & table["stratum"].isna()
        core &= table["budget"] == det.budget
        (s,), (c,) = table.loc[keep].itertuples(), table.loc[core].itertuples()
        return s, c

    alone = lay.take(np.asarray(lay.people.astype(str)) != "h2")
    for layout_, holders in ((alone, 1), (lay, 2)):
        drawn = sensitivity_and_core(readings.read(layout_, det, subset="task_fit", bootstrap_n=200, seed=0,
                                                   alpha=0.05, surrogate=False))
        bare = sensitivity_and_core(readings.read(layout_, det, subset="task_fit", bootstrap_n=0, seed=0,
                                                  alpha=0.05, surrogate=False))
        for row, without in zip(drawn, bare):
            assert row.value == pytest.approx(without.value)
            assert math.isfinite(row.ci_low) == math.isfinite(row.ci_high) == (holders == 2)
        assert drawn[0].n == holders
