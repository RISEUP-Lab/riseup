"""``analysis.novelty.within_person``: hot days against the same person's cold days at the same length of learning.

The days learned are held to the scorer's own restarts, the ratio to hand counts, and the reference to people to whom
nothing happens but whose detector alarms more the longer it has learned: the ratio over their days as they stand is
well above 1, the reference near it.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pandas as pd
import pytest

from riseup.analysis.metrics import episodes
from riseup.analysis.novelty import alarms, calibrate, diagnostics, layout, measures, readings, within_person
from riseup.models.novelty import scorer
from tests.analysis.novelty import _pairs

DAY0 = pd.Timestamp("2020-01-01")
THRESHOLD = alarms.parse_policy({"policy": "threshold"})
CONFIGURATION = calibrate.Configuration(m=1, policy=THRESHOLD)
H = 90


def _date(day: int) -> pd.Timestamp:
    return DAY0 + pd.Timedelta(day, "D")


def _records(rows: list[tuple[str, int]]) -> pd.DataFrame:
    return pd.DataFrame({"participant_id": pd.array([p for p, _ in rows], dtype="string"),
                         "label_start": pd.to_datetime([_date(d) for _, d in rows])})


def _series(valid: np.ndarray, dormant: np.ndarray | None = None) -> alarms.DaySeries:
    """People ``p0``, ``p1``, ... valid on the days ``valid`` marks, day 0 on 1 January 2020."""
    first = int((DAY0 - pd.Timestamp("1970-01-01")).days)
    return alarms.DaySeries(people=pd.Index([f"p{i}" for i in range(len(valid))]),
                            first_day=np.full(len(valid), first, dtype="int64"), values={},
                            restart=np.zeros(valid.shape, dtype=bool), valid=valid, dormant=dormant)


# --- days learned ----------------------------------------------------------------------------------------------------


def test_days_learned_restart_after_a_record_and_not_after_a_silence():
    # p0: a record on day 100, dormant to day 156. p1: no valid day from 20 to 49, a silence.
    valid = np.ones((2, 200), dtype=bool)
    valid[1, 20:50] = False
    dormant = np.zeros_like(valid)
    dormant[0, 100:157] = True
    learned = within_person.days_learned(_series(valid, dormant), _records([("p0", 100), ("elsewhere", 5)]))
    assert learned.shape == (2, 201)                                      # one column more: every day past the grid
    assert learned[0, [0, 99, 100, 157, 158, 199, 200]].tolist() == [0, 99, 0, 0, 1, 42, 43]
    assert learned[1, [19, 20, 49, 50, 51, 200]].tolist() == [19, 20, 20, 20, 21, 170]


def test_a_dormancy_without_a_valid_day_still_starts_learning_again():
    # Nothing worn from the record on day 100 to day 159: no dormant day is marked, and only the record date tells.
    valid = np.ones((1, 200), dtype=bool)
    valid[0, 100:160] = False
    series = _series(valid, np.zeros_like(valid))
    assert within_person.days_learned(series, _records([("p0", 100)]))[0, [99, 160, 161]].tolist() == [99, 0, 1]
    assert within_person.days_learned(series, None)[0, [99, 160, 161]].tolist() == [99, 100, 101]


def test_days_learned_are_the_scorers():
    """On random wear and records, the days since the scorer last learned afresh (``scorer.window_states``)."""
    rng = np.random.default_rng(5)
    n_days, seen = 900, set()
    for person in range(60):
        worn = rng.random(n_days) < rng.choice([0.6, 0.95])
        for start in rng.integers(0, n_days, 5):                          # gaps, some longer than a silence
            worn[start:start + int(rng.integers(5, 90))] = False
        dates = np.sort(rng.choice(n_days, int(rng.integers(0, 4)), replace=False))
        first = int((DAY0 - pd.Timestamp("1970-01-01")).days)
        events = scorer.PersonEvents(known=pd.DatetimeIndex([_date(int(d)) for d in dates]),
                                     over=pd.DatetimeIndex([_date(int(d) + 57) for d in dates]))
        states = scorer.window_states(first + np.arange(n_days), worn, events, min_history_days=56, silence_days=15)
        expected, count = np.full(n_days, -1), 0
        for day in np.flatnonzero(states.eligible & ~states.dormant):
            count = 0 if states.restart[day] == scorer.RESTART_AFRESH else count
            expected[day] = count
            count += 1
        found = within_person.days_learned(_series(worn[None], states.dormant[None]),
                                           _records([("p0", int(d)) for d in dates]))[0, :-1]
        awake = expected >= 0
        np.testing.assert_array_equal(found[awake], expected[awake])
        seen |= set(states.restart[states.eligible].tolist())
    assert {scorer.RESTART_AFRESH, scorer.RESTART_KEEP} <= seen           # both restarts were met


def test_the_bands_and_their_names():
    assert within_person.LEARNED_BANDS == (0, 90, 180, 365, 730)
    assert within_person.LEARNED_LABELS == ("0-89", "90-179", "180-364", "365-729", "730+")
    days = np.array([0, 89, 90, 179, 180, 364, 365, 729, 730, 4000])
    assert within_person.band_of(days).tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]


# --- the counts, by hand ---------------------------------------------------------------------------------------------


def _layout(people: dict[str, dict], pairs: list[tuple[str, str]] = (), *, n_days: int = 1000,
            known: pd.DataFrame | None = None, records: pd.DataFrame | None = None) -> layout.Layout:
    """Each person's ``alarm`` days (score 0.95, 0.3 elsewhere), ``cold`` spans (first, last), a ``record`` day (hot the
    90 days before it), and whether they are a ``control``; valid on days 0 to ``days`` − 1 (every day by default)."""
    scores, units = [], []
    for person, facts in people.items():
        days = np.arange(facts.get("days", n_days))
        value = np.where(np.isin(days, list(facts.get("alarm", []))), 0.95, 0.3)
        date = DAY0 + pd.to_timedelta(days, "D")
        for output, values in (("daily.m1", value), ("burn_in", 0.0 * days), ("frozen", 0.0 * days)):
            scores.append(pd.DataFrame({"participant_id": person, "date": date, "output": output, "value": values}))
        spans = [("cold", a, b, None) for a, b in facts.get("cold", [])]
        if "record" in facts:
            spans.append(("hot", facts["record"] - H, facts["record"] - 1, facts["record"]))
        for kind, a, b, anchor in spans:
            units.append({"participant_id": person, "kind": kind, "start": _date(a), "end": _date(b),
                          "label_state": "hot_onset" if kind == "hot" else "cold",
                          "start_key": None if anchor is None else str(anchor),
                          "anchor": pd.NaT if anchor is None else _date(anchor),
                          "hot_pre": None if anchor is None else H, "hot_post": None if anchor is None else 0,
                          "task_set": "task_select", "outer_fold": 0, "representative": bool(facts.get("control"))})
    units = pd.DataFrame(units).astype({"participant_id": "string", "kind": "string", "label_state": "string",
                                        "start_key": "string", "hot_pre": "Int64", "hot_post": "Int64",
                                        "task_set": "string", "outer_fold": "Int64", "representative": "boolean"})
    lay = layout.build(pd.concat(scores, ignore_index=True), units, known, outputs=["daily.m1"], records=records)
    return _pairs.paired(lay, units, list(pairs), hot_pre=H, hot_post=0) if pairs else lay


def _alarm(lay: layout.Layout) -> np.ndarray:
    return alarms.alarm_days(lay.series, THRESHOLD, 1, 0.9, quiet_period=1)


def _read(lay: layout.Layout, bootstrap_n: int = 0) -> pd.DataFrame:
    det = readings.Detector(configuration=CONFIGURATION, threshold=0.9, quiet_period=1, budget=1.0,
                            grid=np.array([0.9]), secondary={})
    return measures.read(lay, det, subset="s", bootstrap_n=bootstrap_n, seed=0, alpha=0.05).rows


def _row(table: pd.DataFrame, metric: str, stratum: str | None = None, population: str | None = None) -> pd.Series:
    keep = (table["metric"] == metric) & (table["stratum"].isna() if stratum is None else table["stratum"] == stratum)
    if population is not None:
        keep &= table["population"] == population
    (row,) = table.loc[keep.fillna(False).to_numpy(dtype=bool)].itertuples()
    return row


def test_a_hot_day_is_compared_with_cold_days_of_its_own_band():
    # Hot on days 320 to 409: 45 days with 320 to 364 days learned, 45 with 365 to 409. Cold on days 60 to 199, 20 of
    # them with 180 or more learned, and on days 500 to 599, all with 365 or more.
    lay = _layout({"a": {"record": 410, "cold": [(60, 199), (500, 599)], "alarm": [70, 190, 330, 400, 401, 550]}})
    counts = within_person.case_counts(lay, _alarm(lay))
    assert counts.hot.tolist() == [[0, 0, 45, 45, 0]] and counts.cold.tolist() == [[30, 90, 20, 100, 0]]
    assert counts.hot_alarm.tolist() == [[0, 0, 1, 2, 0]] and counts.cold_alarm.tolist() == [[1, 0, 1, 1, 0]]
    by_hand = (1 * 20 / 65 + 2 * 100 / 145) / (1 * 45 / 65 + 1 * 45 / 145)
    assert counts.ratio() == pytest.approx(by_hand) and counts.hot_share == 1.0
    table = _read(lay)
    assert _row(table, "within_person_ratio").value == pytest.approx(by_hand)
    assert _row(table, "within_person_ratio").n == 1 and _row(table, "within_person_hot_days_share").value == 1.0


def test_a_hot_day_without_a_cold_day_in_its_band_enters_neither_sum():
    # Cold up to 199 days learned only: the 45 hot days with 365 or more have nothing to be compared with.
    lay = _layout({"a": {"record": 410, "cold": [(60, 199)], "alarm": [190, 330, 400]}})
    counts = within_person.case_counts(lay, _alarm(lay))
    assert counts.ratio() == pytest.approx((1 * 20 / 65) / (1 * 45 / 65)) and counts.hot_share == 0.5
    # No cold day in alarm in a band the hot days share: no ratio, and the row says why.
    lay = _layout({"a": {"record": 410, "cold": [(60, 199)], "alarm": [70, 330]}})
    row = _row(_read(lay), "within_person_ratio")
    assert math.isnan(row.value) and "a cold day in alarm in one stratum" in row.note
    assert _row(_read(lay), "above_1").value == 0


def test_cold_days_past_the_grid_stay_in_the_last_band_reached():
    # Valid on 100 days, cold to day 109: ten cold days past the grid, at 100 days learned; five before the first window.
    lay = _layout({"a": {"cold": [(60, 109)], "days": 100}, "b": {"cold": [(-5, 9)], "days": 100}}, n_days=100)
    assert within_person.cold_by_band(lay).tolist() == [[30, 20, 0, 0, 0], [15, 0, 0, 0, 0]]


def test_the_draws_are_the_ratio_of_the_people_drawn():
    rng = np.random.default_rng(1)
    hot, cold = rng.integers(0, 40, (6, 5)).astype(float), rng.integers(0, 200, (6, 5)).astype(float)
    counts = within_person.Counts(hot_alarm=np.floor(hot / 3), hot=hot, cold_alarm=np.floor(cold / 9), cold=cold)
    weights = rng.integers(0, 3, (20, 6)).astype(float)
    expected = [episodes.mantel_haenszel_ratio(counts.hot_alarm.ravel(), hot.ravel(), counts.cold_alarm.ravel(),
                                               cold.ravel(), sample_weight=np.repeat(w, 5)) for w in weights]
    np.testing.assert_allclose(counts.draws(weights), expected)
    assert math.isnan(counts.draws(np.zeros((1, 6)))[0])


def test_the_days_learned_follow_the_records_the_round_was_scored_with():
    # A sensitivity labelling's own record dates place its starts; the detector learned by the task's.
    facts = {"a": {"record": 410, "cold": [(60, 199)]}}
    task, own = _records([("a", 100)]), _records([("a", 150)])
    lay = _layout(facts, known=own, records=task)
    band = lay.learned_band
    np.testing.assert_array_equal(band, _layout(facts, known=task).learned_band)
    assert not np.array_equal(band, _layout(facts, known=own).learned_band)
    np.testing.assert_array_equal(lay.with_starts(lay.starts, own).learned_band, band)
    np.testing.assert_array_equal(lay.take(np.array([True])).learned_band, band)


# --- the checks on the controls --------------------------------------------------------------------------------------


def test_the_controls_ratio_reads_each_pseudo_day_once_against_their_other_cold_days():
    # c serves two cases whose hot days overlap: 320 to 409 and 340 to 429, 110 days, 45 of them under 365 learned.
    lay = _layout({"a": {"record": 410, "cold": [(60, 199)]}, "b": {"record": 430, "cold": [(60, 199)]},
                   "c": {"cold": [(60, 999)], "control": True, "alarm": [200, 350, 400, 700]}}, [("a", "c"), ("b", "c")])
    counts = within_person.control_counts(lay, _alarm(lay))
    c = list(lay.people).index("c")
    assert counts.hot[c].tolist() == [0, 0, 45, 65, 0]
    assert counts.cold[c].tolist() == [30, 90, 185 - 45, 365 - 65, 270]
    assert counts.hot_alarm[c].tolist() == [0, 0, 1, 1, 0] and counts.cold_alarm[c].tolist() == [0, 0, 1, 1, 0]
    assert counts.hot.sum() == 110 and counts.compared.sum() == 1         # the cases are not read
    row = _row(_read(lay), "within_person_ratio_controls")
    assert row.value == pytest.approx((140 / 185 + 300 / 365) / (45 / 185 + 65 / 365))
    assert row.population == "controls" and row.n == 1


def test_the_controls_false_alarms_by_days_learned():
    lay = _layout({"a": {"record": 410, "cold": [(60, 199)]},
                   "c": {"cold": [(60, 999)], "control": True, "alarm": [200, 350, 351, 400, 700]},
                   "d": {"cold": [(60, 99)], "control": True, "alarm": [70]}}, [("a", "c")])
    table = _read(lay)
    for stratum, alarms_, days, n in [("0-89", 1, 60, 2), ("90-179", 0, 100, 2), ("180-364", 2, 185, 1),
                                      ("365-729", 2, 365, 1), ("730+", 0, 270, 1)]:
        row = _row(table, "false_alarms_per_person_year", f"days_learned={stratum}", "controls")
        assert row.value == pytest.approx(365.25 * alarms_ / days) and row.n == n, stratum
    short = _read(_layout({"a": {"record": 410, "cold": [(60, 199)]}, "c": {"cold": [(60, 600)], "control": True}},
                          [("a", "c")]))
    row = _row(short, "false_alarms_per_person_year", "days_learned=730+", "controls")
    assert math.isnan(row.value) and row.n == 0 and row.note == measures.NO_COLD_DAY_IN_BAND_NOTE


# --- nothing happens before a record ---------------------------------------------------------------------------------


def test_a_detector_that_alarms_more_the_longer_it_learns_does_not_pass_for_a_warning():
    """No alarm depends on the record. The detector raises none until it has learned from 365 days, and then one day in
    twenty; the hot days come late in each record. The ratio over the days as they stand says the hot days are special,
    the reference that they are not."""
    rng = np.random.default_rng(3)
    people = {}
    for i in range(150):
        record = int(rng.integers(500, 900))
        days = np.arange(record)
        people[f"a{i:03d}"] = {"record": record, "cold": [(56, record - 181)], "days": record,
                               "alarm": np.flatnonzero((days >= 365) & (rng.random(record) < 0.05)).tolist()}
    lay = _layout(people)
    counts = within_person.case_counts(lay, _alarm(lay))
    as_they_stand = episodes.mantel_haenszel_ratio(*(v.sum(axis=1) for v in (counts.hot_alarm, counts.hot,
                                                                             counts.cold_alarm, counts.cold)))
    table = _read(lay, bootstrap_n=400)
    row = _row(table, "within_person_ratio")
    assert as_they_stand > 1.8
    assert row.ci_low < 1 < row.ci_high and row.value == pytest.approx(1, abs=0.15)
    assert _row(table, "above_1").value == 0


# --- the choice ------------------------------------------------------------------------------------------------------


def _calibration(improvement: float, ratio: float) -> calibrate.Calibration:
    hits = np.arange(20) < round(20 * improvement)
    counts = calibrate.PairCounts(hits=hits, chance=np.zeros(20))
    return calibrate.Calibration(configuration=CONFIGURATION, budget=1.0, grid=np.array([0.5]), counted=np.array([2]),
                                 cold_years=2.0, index=0, n_starts=20, at=(counts, counts), within_person_ratio=ratio)


def test_the_largest_improvement_is_chosen_among_the_references_above_1(monkeypatch):
    lay = _layout({"a": {"record": 410, "cold": [(60, 199)]}, "c": {"cold": [(60, 999)], "control": True}}, [("a", "c")])
    down = calibrate.parse_downstream({"strict": 1, "lenient": 2}, [1, 2],
                                      [{"policy": "threshold"}, {"policy": "k_of_n", "k": 2, "n": 3}], quiet_period=1)
    names = [c.label() for c in down.configurations()]

    def chosen(found: dict[str, tuple[float, float]]) -> str:
        monkeypatch.setattr(calibrate, "calibrate",
                            lambda _lay, c, _down: dataclasses.replace(_calibration(*found[c.label()]), configuration=c))
        return calibrate.select(lay, down, seed=0).chosen.configuration.label()

    # The largest improvement has a reference of 1 or less, or none: passed over for the largest that has one above.
    assert chosen(dict(zip(names, [(0.9, 0.8), (0.8, math.nan), (0.3, 1.2), (0.2, 4.0)]))) == names[2]
    assert chosen(dict(zip(names, [(0.9, 1.0), (0.1, 1.01), (0.0, 3.0), (0.5, 0.5)]))) == names[1]
    # None above 1: the largest improvement of them all.
    assert chosen(dict(zip(names, [(0.2, 0.9), (0.4, 0.7), (0.3, 1.0), (0.1, math.nan)]))) == names[1]


def test_a_trials_score_carries_the_rule_and_can_be_read_without_it():
    for improvement in (0.0, 0.35, 1.0):
        above, below = _calibration(improvement, 1.5), _calibration(improvement, 0.9)
        assert above.above_1 and not below.above_1 and below.score == pytest.approx(above.score - calibrate.NOT_ABOVE_1)
        assert calibrate.unmarked(above.score) == (above.score, False)
        assert calibrate.unmarked(below.score) == (pytest.approx(above.score), True)
    assert _calibration(0.0, 1.5).score > _calibration(1.0, 0.9).score
    assert calibrate.unmarked(-1.5) == (-1.5, False) and calibrate.unmarked(-2.0) == (1.0, True)   # the two ranges' ends
    assert _calibration(0.5, math.nan).record()["within_person_ratio"] is None


def test_calibrating_reads_the_reference_at_the_strict_threshold():
    lay = _layout({"a": {"record": 410, "cold": [(60, 199), (500, 599)], "alarm": [190, 330, 400, 550]},
                   "c": {"cold": [(60, 999)], "control": True, "alarm": [100]}}, [("a", "c")])
    down = calibrate.parse_downstream({"strict": 1, "lenient": 2}, [1], [{"policy": "threshold"}], quiet_period=1)
    found = calibrate.calibrate(lay, CONFIGURATION, down)
    alarm = alarms.alarm_days(lay.series, THRESHOLD, 1, found.threshold, quiet_period=1)
    assert found.within_person_ratio == pytest.approx(within_person.case_counts(lay, alarm).ratio())
    assert found.record()["within_person_ratio"] == found.within_person_ratio
    recorded = down.record()["choice"]
    assert recorded == {"rule": calibrate.CHOICE_RULE, "days_learned": [0, 90, 180, 365, 730]}


# --- records of the earlier form -------------------------------------------------------------------------------------


@pytest.mark.parametrize("held, says", [({}, "records no within_person_form"),
                                        ({"within_person_form": "other"}, "records within_person_form 'other'")])
def test_a_record_of_another_form_is_refused(held, says):
    with pytest.raises(ValueError, match=says):
        diagnostics.check_within_person_form({"novelty": {"diagnostics": held}}, "novelty_measures")
    diagnostics.check_within_person_form({"novelty": {"diagnostics": diagnostics.record_entry()}}, "novelty_measures")
