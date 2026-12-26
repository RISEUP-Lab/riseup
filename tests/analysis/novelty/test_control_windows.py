"""The detector's alarms in the windows a study names in its controls' lives: the days compared
(``analysis.novelty.within_person.window_days``), the ratio (``window_counts``) and the rows
(``analysis.novelty.measures.by_control_windows``).

Person C and Person D are controls who sat exams. ``before_exam`` (``within_person``) holds the days before an exam,
``near_exam`` (``left_out``) the days before any exam to its own, and ``new_job`` (``false_alarms``) the days from a new
job. Every person is valid from day 0, 1 January 2020, so on day *d* the detector has learned from *d* days. Person A is
a case, whose days no count here reads.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pandas as pd
import pytest

from riseup.analysis.novelty import calibrate, layout, measures, readings, within_person
from riseup.preprocessing.outcomes import control_windows as cw
from tests.analysis.novelty.test_within_person import CONFIGURATION, DAY0, _alarm, _date, _layout

DECLARED = {
    "before_exam": cw.ControlWindows(cw.WITHIN_PERSON, "the 20 days before an exam", ("low_mood",), "near_exam"),
    "near_exam": cw.ControlWindows(cw.LEFT_OUT, "from 20 days before any exam to its day", ("low_mood",)),
    "new_job": cw.ControlWindows(cw.FALSE_ALARMS, "10 days from a new job", ("low_mood",))}
BOOT = {"bootstrap_n": 200, "seed": 0, "alpha": 0.05}


def _rows(*rows) -> pd.DataFrame:
    """Windows ``(person, name, first day, last day)``, in the table's columns."""
    return pd.DataFrame([(p, name, _date(a), _date(b)) for p, name, a, b in rows], columns=list(cw.WINDOW_COLUMNS))


def _named(rows: pd.DataFrame, name: str) -> pd.DataFrame:
    return rows.loc[rows["name"] == name]


def _detector(lenient: float | None = 0.2) -> readings.Detector:
    """Alarms at 0.9 at the strict budget; at the lenient one, above 0.2, every day (``None``: no threshold)."""
    return readings.Detector(configuration=CONFIGURATION, threshold=0.9, quiet_period=1, budget=1.0,
                             grid=np.array([0.9]), secondary={2.0: lenient})


def _read(lay: layout.Layout, rows: pd.DataFrame, names=("before_exam",), **kwargs) -> pd.DataFrame:
    return measures.by_control_windows(lay, kwargs.pop("det", _detector()), rows, {n: DECLARED[n] for n in names},
                                       **{"subset": "s", **BOOT, **kwargs})


def _row(table: pd.DataFrame, metric: str, stratum: str, budget: float | None = 1.0) -> pd.Series:
    keep = (table["metric"] == metric) & (table["stratum"] == stratum)
    keep &= table["budget"].isna() if budget is None else table["budget"] == budget
    (row,) = table.loc[keep.fillna(False).to_numpy(dtype=bool)].itertuples()
    return row


#: Person C's exam on day 115 and Person D's on day 60, and another of Person C's on day 154, whose 20 days before it
#: start too near the first exam's for a window of their own: only ``near_exam`` holds them.
EXAMS = _rows(("C", "before_exam", 95, 114), ("C", "near_exam", 95, 115), ("C", "near_exam", 134, 154),
              ("D", "before_exam", 40, 59), ("D", "near_exam", 40, 60),
              ("A", "before_exam", 70, 89), ("Z", "before_exam", 10, 29))       # a case's, and one of another set
PEOPLE = {"A": {"record": 410, "cold": [(60, 199)], "alarm": [70, 75, 80, 150]},
          "C": {"cold": [(60, 239)], "control": True, "alarm": [65, 100, 110, 140, 150, 170, 200]},
          "D": {"cold": [(0, 89)], "control": True, "alarm": [10, 50, 70]}}


def test_the_two_ratios_worked_out_by_hand():
    """Person C's window lies in the band of 90 to 179 days learned: 20 days, 2 in alarm. Their other cold days of that
    band are 70, 3 in alarm (140, 150, 170); without the days near an exam (115 and 134 to 154, 22 days) they are 48, 1
    in alarm. Person D's window lies in the first band: 20 days, 1 in alarm, against 70 with 2 (10, 70), and 69 with
    the same 2 without day 60. Person C's days in the other bands are compared with nothing.

    First ratio: (2·70/90 + 1·70/90) ÷ (3·20/90 + 2·20/90) = 210/100 = 2.1.
    Second: (2·48/68 + 1·69/89) ÷ (1·20/68 + 2·20/89) = 2.1870/0.7436 = 2.941.
    """
    lay = _layout(PEOPLE)
    alarm, c, d = _alarm(lay), *(list(lay.people).index(p) for p in "CD")
    windows, near = _named(EXAMS, "before_exam"), _named(EXAMS, "near_exam")
    days = within_person.window_days(lay, windows)
    first = within_person.window_counts(lay, alarm, days)
    second = within_person.window_counts(lay, alarm, within_person.window_days(lay, windows, left_out=near))
    assert first.hot[c].tolist() == second.hot[c].tolist() == [0, 20, 0, 0, 0]
    assert first.hot_alarm[c].tolist() == second.hot_alarm[c].tolist() == [0, 2, 0, 0, 0]
    assert first.cold[c].tolist() == [30, 70, 60, 0, 0] and first.cold_alarm[c].tolist() == [1, 3, 1, 0, 0]
    assert second.cold[c].tolist() == [30, 48, 60, 0, 0] and second.cold_alarm[c].tolist() == [1, 1, 1, 0, 0]
    assert first.hot[d].tolist() == [20, 0, 0, 0, 0] and first.hot_alarm[d].tolist() == [1, 0, 0, 0, 0]
    assert first.cold[d].tolist() == [70, 0, 0, 0, 0] and first.cold_alarm[d].tolist() == [2, 0, 0, 0, 0]
    assert second.cold[d].tolist() == [69, 0, 0, 0, 0] and second.cold_alarm[d].tolist() == [2, 0, 0, 0, 0]
    assert first.compared.sum() == 2 and days.windows.tolist() == [0, 1, 1]         # Person A's is not read
    np.testing.assert_array_equal((first.hot + first.cold)[[c, d]], within_person.cold_by_band(lay)[[c, d]])
    by_hand = (2 * 48 / 68 + 1 * 69 / 89) / (1 * 20 / 68 + 2 * 20 / 89)
    assert first.ratio() == pytest.approx(2.1) and second.ratio() == pytest.approx(by_hand)
    assert by_hand == pytest.approx(2.941, abs=1e-3)

    table = _read(lay, EXAMS)
    assert set(table["reading"]) == {measures.CONTROL_WINDOWS} and set(table["population"]) == {"controls"}
    assert list(table.columns) == list(measures.MEASURE_COLUMNS)
    for stratum, value in (("kind=before_exam", 2.1), ("kind=before_exam;without=near_exam", by_hand)):
        row = _row(table, "within_person_ratio", stratum)
        assert row.value == pytest.approx(value) and row.n == 2 and row.ci_low <= value <= row.ci_high
        assert _row(table, "above_1", stratum).value == float(row.ci_low > 1)
        assert _row(table, "within_person_ratio", stratum, 2.0).value == pytest.approx(1)     # every day in alarm
        held = _row(table, "windows", stratum, None)
        assert held.value == 2 and held.n == 2 and pd.isna(held.note)


def test_the_second_comparison_leaves_out_exactly_the_windows_days():
    """The days compared the second time are the first's less the days of ``near_exam`` outside the windows; the days
    inside are the same, though every one of them is near an exam."""
    lay = _layout(PEOPLE)
    windows, near = _named(EXAMS, "before_exam"), _named(EXAMS, "near_exam")

    def days(found: within_person.WindowDays, inside: bool) -> set[tuple[int, int]]:
        keep = found.inside == inside
        listed = list(zip(found.rows[keep].tolist(), found.cols[keep].tolist()))
        assert len(listed) == len(set(listed))                                                # each day once
        return set(listed)

    first, second = within_person.window_days(lay, windows), within_person.window_days(lay, windows, left_out=near)
    c, d = (list(lay.people).index(p) for p in "CD")
    assert days(first, True) == days(second, True) == {(c, k) for k in range(95, 115)} | {(d, k) for k in range(40, 60)}
    assert days(first, False) - days(second, False) == {(c, k) for k in [115, *range(134, 155)]} | {(d, 60)}
    assert days(second, False) < days(first, False) and not days(first, True) & days(first, False)


def test_cold_days_off_the_grid_are_dated_and_left_out_like_any_other():
    """Person C is valid on days 0 to 99 and cold from day -20 to day 139. The 20 days before their first stored window
    count in the first band and the 40 past their last in the band reached there, 100 days learned, as
    ``cold_by_band`` counts them; a window or a left-out window over them takes them by their dates. None is in alarm.
    """
    lay = _layout({"C": {"cold": [(-20, 139)], "days": 100, "control": True, "alarm": [5, 95]}}, n_days=100)
    alarm = _alarm(lay)
    assert lay.cold_before.tolist() == [[0, -20, -1]] and lay.cold_beyond.tolist() == [[0, 100, 139]]
    rows = _rows(("C", "before_exam", -25, -16), ("C", "before_exam", 90, 109), ("C", "near_exam", -25, -15),
                 ("C", "near_exam", 90, 110), ("C", "near_exam", 130, 150))
    windows, near = _named(rows, "before_exam"), _named(rows, "near_exam")
    first = within_person.window_counts(lay, alarm, within_person.window_days(lay, windows))
    second = within_person.window_counts(lay, alarm, within_person.window_days(lay, windows, left_out=near))
    assert first.hot[0].tolist() == [5, 20, 0, 0, 0] and first.cold[0].tolist() == [105, 30, 0, 0, 0]
    np.testing.assert_array_equal(first.hot + first.cold, within_person.cold_by_band(lay))
    assert first.hot_alarm[0].tolist() == [0, 1, 0, 0, 0] and first.cold_alarm[0].tolist() == [1, 0, 0, 0, 0]
    # Day -15 before the grid; day 110 and days 130 to 139 past it.
    assert (first.cold - second.cold)[0].tolist() == [1, 11, 0, 0, 0]
    np.testing.assert_array_equal(first.hot, second.hot)

    # The false alarms' windows are counted as ``around_events`` counts their days: from the first stored window on.
    jobs = _rows(("C", "new_job", -25, -16), ("C", "new_job", -5, 4), ("C", "new_job", 120, 129))
    assert within_person.windows_held(lay, jobs).tolist() == [2]

    # A narrower layout keeps them, and one built by hand without them is refused rather than read short.
    both = _layout({"A": {"cold": [(-5, 9)], "days": 100},
                    "C": {"cold": [(-20, 139)], "days": 100, "control": True, "alarm": [5, 95]}}, n_days=100)
    taken = both.take(np.asarray(both.people == "C"))
    assert taken.cold_before.tolist() == [[0, -20, -1]]
    np.testing.assert_array_equal(within_person.window_counts(
        taken, _alarm(taken), within_person.window_days(taken, windows)).cold, first.cold)
    with pytest.raises(ValueError, match="does not date the cold days off its grid"):
        within_person.window_days(dataclasses.replace(lay, cold_before=None), windows)


def test_windows_over_the_pseudo_episodes_give_the_controls_own_ratio():
    """The windows' days stand where the pseudo-episodes' days do: over the same days, the same ratio, people and
    draws as ``within_person_ratio_controls``."""
    rng = np.random.default_rng(7)
    people, pairs, rows = {}, [], []
    for i in range(12):
        record = int(rng.integers(300, 700))
        people[f"a{i:02d}"] = {"record": record, "cold": [(60, 199)]}
        people[f"c{i:02d}"] = {"cold": [(60, 999)], "control": True,
                               "alarm": np.flatnonzero(rng.random(1000) < 0.05).tolist()}
        pairs.append((f"a{i:02d}", f"c{i:02d}"))
        rows.append((f"c{i:02d}", "before_exam", record - 90, record - 1))
    lay = _layout(people, pairs)
    det = _detector(lenient=None)
    own = measures.read(lay, det, subset="s", **BOOT).rows
    (own,) = own.loc[((own["metric"] == "within_person_ratio_controls") & (own["budget"] == 1.0))
                     .fillna(False).to_numpy(dtype=bool)].itertuples()
    row = _row(_read(lay, _rows(*rows), det=det), "within_person_ratio", "kind=before_exam")
    assert (row.value, row.ci_low, row.ci_high, row.n) == (own.value, own.ci_low, own.ci_high, own.n)


@pytest.mark.parametrize("reacts", [False, True])
def test_only_a_detector_that_reacts_to_the_windows_has_a_ratio_above_1(reacts):
    """600 controls, a window of 30 days each, alarms on one day in twenty. A detector blind to the windows gives a ratio
    near 1, its interval across it; one that alarms three times as often inside them gives about 3, above 1. So it is
    with the days near an exam left out, on which the reacting detector alarms more too. Over simulated cohorts of this
    size the blind detector's ratio spreads by about 0.036 around 1, so the 0.15 allowed is four times that."""
    rng = np.random.default_rng(11)
    people, rows = {}, []
    for i in range(600):
        exam, name = int(rng.integers(200, 500)), f"c{i:03d}"
        again = exam + 60                                               # a second exam, too near for a window of its own
        rate = np.full(700, 0.05)
        if reacts:
            rate[exam - 30:exam] = rate[again - 30:again] = 0.15
        people[name] = {"cold": [(60, 699)], "control": True, "alarm": np.flatnonzero(rng.random(700) < rate).tolist()}
        rows += [(name, "before_exam", exam - 30, exam - 1), (name, "near_exam", exam - 30, exam),
                 (name, "near_exam", again - 30, again)]
    table = _read(_layout(people, n_days=700), _rows(*rows))
    first = _row(table, "within_person_ratio", "kind=before_exam")
    second = _row(table, "within_person_ratio", "kind=before_exam;without=near_exam")
    for row in (first, second):
        above = _row(table, "above_1", row.stratum).value
        assert row.n == 600
        if reacts:
            assert row.value > 2 and row.ci_low > 1 and above == 1
        else:
            assert row.value == pytest.approx(1, abs=0.15) and row.ci_low < 1 < row.ci_high and above == 0
    assert not reacts or second.value > first.value              # the second exam's days no longer dilute the first's


def test_false_alarm_windows_are_read_as_other_events_are_in_rows_of_their_own():
    """``new_job``'s rows are those ``around_events`` gives for the same windows, the event on the window's first day,
    under this reading's name; the count of windows beside them is of those that hold a cold day."""
    lay = _layout(PEOPLE)
    rows = _rows(("C", "new_job", 98, 107), ("C", "new_job", 300, 309), ("D", "new_job", 45, 54), ("A", "new_job", 70, 79))
    table = _read(lay, rows, names=("new_job",))
    events = rows.rename(columns={"name": "kind"}).assign(event_start=rows["window_start"])
    expected = measures.around_events(lay, _detector(), events, subset="s", **BOOT)
    found = table.loc[(table["metric"] != "windows").to_numpy(dtype=bool)].reset_index(drop=True)
    assert set(expected["reading"]) == {measures.OTHER_EVENTS} and set(table["reading"]) == {measures.CONTROL_WINDOWS}
    pd.testing.assert_frame_equal(found.drop(columns="reading"), expected.drop(columns="reading"))
    # 20 cold days inside, two false alarms (day 100 of Person C, day 50 of Person D); outside 250 days and eight.
    inside = _row(table, "false_alarms_per_person_year", "kind=new_job;inside")
    outside = _row(table, "false_alarms_per_person_year", "kind=new_job;outside")
    assert inside.value == pytest.approx(365.25 * 2 / 20) and outside.value == pytest.approx(365.25 * 8 / 250)
    assert _row(table, "rate_ratio", "kind=new_job").value == pytest.approx((2 / 20) / (8 / 250))
    held = _row(table, "windows", "kind=new_job", None)
    assert held.value == 2 and held.n == 2                       # Person C's second window is on no cold day


def test_a_name_with_nothing_to_read_says_so():
    """No window of the people read; windows whose band holds no other cold day; and a budget no threshold keeps."""
    lay = _layout(PEOPLE)
    none = _read(lay, _rows(("Z", "before_exam", 95, 114)), names=("before_exam", "new_job"))
    for stratum in ("kind=before_exam", "kind=before_exam;without=near_exam", "kind=new_job"):
        row = _row(none, "windows", stratum, None)
        assert row.value == 0 and row.n == 0 and row.note == measures.NO_WINDOW_NOTE
    row = _row(none, "within_person_ratio", "kind=before_exam")
    assert math.isnan(row.value) and row.n == 0 and row.note.startswith(measures.NO_WINDOW_NOTE)
    assert not (none["stratum"] == "kind=new_job;inside").any()

    whole = _read(lay, _rows(("D", "before_exam", 0, 89)), det=_detector(lenient=None))
    row = _row(whole, "within_person_ratio", "kind=before_exam")
    assert math.isnan(row.value) and row.n == 0 and row.note.startswith(measures.NO_WINDOW_RATIO_NOTE)
    held = _row(whole, "windows", "kind=before_exam", None)
    assert held.value == 0 and held.note == measures.NO_WINDOW_RATIO_NOTE

    one = _read(lay, _named(EXAMS, "before_exam").query("participant_id == 'C'"), det=_detector(lenient=None))
    row = _row(one, "within_person_ratio", "kind=before_exam")
    assert row.value == pytest.approx((2 / 20) / (3 / 70)) and row.n == 1 and math.isnan(row.ci_low)
    assert row.note == measures.FEW_CONTROLS_NOTE and _row(one, "above_1", "kind=before_exam").value == 0
    row = _row(one, "within_person_ratio", "kind=before_exam", 2.0)
    assert math.isnan(row.value) and row.note == calibrate.UNREACHED_NOTE


def test_a_window_is_dated_on_its_persons_own_calendar():
    """Two people whose stored windows start on different days: a window's dates, not its place in the grid, say which
    days it holds."""
    frame = _layout(PEOPLE)
    shifted = dataclasses.replace(frame, series=dataclasses.replace(
        frame.series, first_day=frame.series.first_day + np.array([0, 0, 31])))
    c, d = (list(frame.people).index(p) for p in "CD")
    moved = _rows(("C", "before_exam", 95, 114), ("D", "before_exam", 40 + 31, 59 + 31))
    found = within_person.window_days(shifted, moved)
    assert sorted(found.cols[found.inside & (found.rows == d)].tolist()) == list(range(40, 60))
    assert sorted(found.cols[found.inside & (found.rows == c)].tolist()) == list(range(95, 115))
    assert _date(0) == DAY0
