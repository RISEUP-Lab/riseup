"""``analysis.novelty.separation``: a start's strongest score against that of a window in which nothing happened.

The people are invented. Each has a score on every day of their record unless a day is said to have none; a case's hot
window is the 90 days before their record.
"""

from __future__ import annotations

import dataclasses
import typing as t

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from riseup.analysis import bootstrap
from riseup.analysis.novelty import alarms, calibrate, layout, measures, readings, separation
from tests.analysis.novelty import _pairs

DAY0 = pd.Timestamp("2020-01-01")
H = 90
POLICY = alarms.parse_policy({"policy": "threshold"})


def _layout(people: dict[str, dict], pairs: t.Sequence[tuple[str, str]] = (), *, n_days: int = 800) -> layout.Layout:
    """Each person's ``scores`` (``{day: score}``, 0.3 on the others, or an array of all), the days ``without`` one,
    the day their Fitbit record ``begins`` (0), their ``cold`` spans (first, last), and the day of a case's ``record``;
    every other person is a control, cold throughout."""
    scores, units = [], []
    for person, facts in people.items():
        given = facts.get("scores", {})
        value = np.full(n_days, 0.3) if isinstance(given, dict) else np.array(given, dtype="float64")
        if isinstance(given, dict):
            value[list(given)] = list(given.values())
        value[list(facts.get("without", []))] = np.nan
        date = DAY0 + pd.to_timedelta(np.arange(n_days), "D")
        for output, values in (("daily.m1", value), ("burn_in", np.zeros(n_days)), ("frozen", np.zeros(n_days))):
            rows = pd.DataFrame({"participant_id": person, "date": date, "output": output, "value": values})
            scores.append(rows.iloc[facts.get("begins", 0):])
        record = facts.get("record")
        spans = [("cold", a, b) for a, b in facts.get("cold", [] if record else [(0, n_days - 1)])]
        spans += [("hot", record - H, record - 1)] if record else []
        for kind, a, b in spans:
            hot = kind == "hot"
            units.append({"participant_id": person, "kind": kind, "start": DAY0 + pd.Timedelta(a, "D"),
                          "end": DAY0 + pd.Timedelta(b, "D"), "label_state": "hot_onset" if hot else "cold",
                          "start_key": str(record) if hot else None,
                          "anchor": DAY0 + pd.Timedelta(record, "D") if hot else pd.NaT,
                          "hot_pre": H if hot else None, "hot_post": 0 if hot else None, "task_set": "task_select",
                          "outer_fold": 1, "representative": record is None})
    units = pd.DataFrame(units).astype({"participant_id": "string", "kind": "string", "label_state": "string",
                                        "start_key": "string", "hot_pre": "Int64", "hot_post": "Int64",
                                        "task_set": "string", "outer_fold": "Int64", "representative": "boolean"})
    lay = layout.build(pd.concat(scores, ignore_index=True), units, None, people=sorted(people))
    return _pairs.paired(lay, units, list(pairs), hot_pre=H, hot_post=0) if pairs else lay


def _detector(policy: alarms.AlarmPolicy = POLICY, *, quiet_period: int = 1) -> readings.Detector:
    return readings.Detector(configuration=calibrate.Configuration(m=1, policy=policy), threshold=0.9,
                             quiet_period=quiet_period, budget=1.0, grid=np.array([0.9]), secondary={})


def _read(lay: layout.Layout, det: readings.Detector | None = None, *, bootstrap_n: int = 0) -> measures.Measures:
    return measures.read(lay, det or _detector(), subset="task_select", bootstrap_n=bootstrap_n, seed=0, alpha=0.05)


def _row(table: pd.DataFrame, metric: str, stratum: str | None = None) -> pd.Series:
    mask = (table["metric"] == metric) & (table["stratum"].isna() if stratum is None else table["stratum"] == stratum)
    (at,) = np.flatnonzero(mask.fillna(False).to_numpy(dtype=bool))
    return table.iloc[at]


def _daily(lay: layout.Layout) -> np.ndarray:
    return lay.series.values["daily.m1"]


# --- the measure ---------------------------------------------------------------------------------------------------


def _compared(start, score, reference, weight) -> separation.Compared:
    return separation.Compared(start=np.array(start), score=np.array(score), reference=np.array(reference),
                               weight=np.array(weight, dtype="float64"), left_out={})


def test_the_separation_counts_the_comparisons_a_start_wins_and_half_of_the_ties():
    # 0.9 beats 0.6 and 0.3; 0.6 ties with 0.6 and beats 0.3: 3.5 of 4.
    assert _compared([0, 1], [0.9, 0.6], [0.6, 0.3], [1, 1]).value() == pytest.approx(3.5 / 4)
    assert _compared([0, 1], [0.3, 0.3], [0.3, 0.3], [1, 1]).value() == 0.5
    assert np.isnan(_compared([], [], [], []).value())


def test_it_is_the_area_under_the_curve_over_windows_under_every_draws_weights():
    rng = np.random.default_rng(3)
    start = np.sort(rng.integers(0, 12, 40))
    score, reference = rng.integers(0, 8, 40) / 8, rng.integers(0, 7, 40) / 8                       # many ties
    found = _compared(start, score, reference, 1 / np.bincount(start)[start])
    weights = rng.integers(0, 3, (450, 12)).astype("float64")                                       # over two blocks
    truth = np.r_[np.ones(40), np.zeros(40)]
    expected = [roc_auc_score(truth, np.r_[score, reference], sample_weight=np.tile(w[start] * found.weight, 2))
                for w in weights]
    np.testing.assert_allclose(found.draws(weights), expected)
    assert np.isnan(found.draws(np.zeros((2, 12)))).all()


# --- against the pseudo-episodes ------------------------------------------------------------------------------------


def test_a_worked_example_against_the_controls():
    """A's strongest score on her hot days (days 210 to 299) is 0.8, her control D's on the same dates 0.5; B's is 0.5,
    his control F's 0.7. A's 0.9 on day 205 and D's 0.95 on day 300 lie outside the window. A beats 0.5 and 0.7, B
    ties with 0.5 and loses to 0.7: 2.5 of 4."""
    lay = _layout({"A": {"record": 300, "scores": {205: 0.9, 250: 0.8}}, "B": {"record": 300, "scores": {299: 0.5}},
                   "D": {"scores": {210: 0.5, 300: 0.95}}, "F": {"scores": {260: 0.7}}}, [("A", "D"), ("B", "F")])
    found = separation.against_pseudo_episodes(lay, _daily(lay))
    assert found.score.tolist() == [0.8, 0.5] and found.reference.tolist() == [0.5, 0.7]
    row = _row(_read(lay).rows, "separation")
    assert row["value"] == pytest.approx(2.5 / 4) and row["n"] == 2 and pd.isna(row["budget"])


def test_only_the_days_on_which_both_have_a_score_are_read():
    """A's 0.8 falls on a day without a score of her control D: the next strongest day they share is read."""
    people = {"A": {"record": 300, "scores": {250: 0.8, 260: 0.6}}, "D": {"scores": {251: 0.9}, "without": [250]}}
    lay = _layout(people, [("A", "D")])
    found = separation.against_pseudo_episodes(lay, _daily(lay))
    assert found.score.tolist() == [0.6] and found.reference.tolist() == [0.9]
    # And D's 0.9 is not read once A has no score on its day.
    people["A"]["without"] = [251]
    lay = _layout(people, [("A", "D")])
    assert separation.against_pseudo_episodes(lay, _daily(lay)).reference.tolist() == [0.3]


@pytest.mark.parametrize("begins", [{"A": 40}, {"D": 70}, {"A": 5, "D": 150}, {"D": 256}])
def test_the_pseudo_episode_is_on_the_same_dates_whenever_each_record_began(begins):
    """D's 0.5 on day 250 is outside a record that began on day 256: the days before it are not read on either side."""
    people = {"A": {"record": 300, "scores": {250: 0.8, 270: 0.6}}, "D": {"scores": {250: 0.5, 299: 0.4, 300: 0.95}}}
    lay = _layout({p: {**facts, "begins": begins.get(p, 0)} for p, facts in people.items()}, [("A", "D")])
    found = separation.against_pseudo_episodes(lay, _daily(lay))
    expected = ([0.6], [0.4]) if begins.get("D") == 256 else ([0.8], [0.5])
    assert (found.score.tolist(), found.reference.tolist()) == expected


def test_a_start_without_a_control_or_a_shared_day_is_left_out_and_counted():
    lay = _layout({"A": {"record": 300}, "B": {"record": 300, "without": range(255, 300)}, "C": {"record": 400},
                   "D": {}, "F": {"without": range(200, 255)}}, [("A", "D"), ("B", "F")])
    table = _read(lay, bootstrap_n=20).rows
    row = _row(table, "separation")
    assert (row["value"], row["n"], row["note"]) == (0.5, 1, measures.FEW_GROUPS_NOTE) and np.isnan(row["ci_low"])
    for reason in ("no_control", "no_shared_scored_day"):
        left = _row(table, "separation_left_out", f"reason={reason}")
        assert (left["value"], left["n"], left["population"]) == (1, 1, "cases")
    alone = _row(_read(_layout({"A": {"record": 300}})).rows, "separation")
    assert np.isnan(alone["value"]) and alone["note"] == measures.NO_PAIR_NOTE


def test_a_start_shares_its_weight_among_its_controls():
    lay = _layout({"A": {"record": 300, "scores": {250: 0.6}}, "D": {"scores": {250: 0.9}}, "F": {}}, [("A", "D")])
    lay = dataclasses.replace(lay, pairs=dataclasses.replace(
        lay.pairs, start=np.array([0, 0]), control=lay.people.get_indexer(["D", "F"])))
    found = separation.against_pseudo_episodes(lay, _daily(lay))
    assert found.weight.tolist() == [0.5, 0.5] and found.starts.tolist() == [0] and found.value() == pytest.approx(0.5)


# --- against the case's own ordinary windows ------------------------------------------------------------------------


def test_the_ordinary_windows_are_cold_as_long_as_the_hot_one_and_share_no_day():
    cold = np.ones(1000, dtype=bool)
    cold[[100, 500]] = False                                        # runs of 100, 399 and 499 days
    firsts = set()
    for seed in range(40):
        ends = separation.ordinary_windows(cold, H, np.random.default_rng(seed))
        assert len(ends) == 1 + 4 + 5 and (np.diff(ends) >= H).all()
        assert all(cold[e - H + 1:e + 1].all() and e - H + 1 >= 0 for e in ends)
        firsts.add(int(ends[0]))
    assert len(firsts) > 5 and firsts <= set(range(89, 100))        # not always from the first day of the run
    assert separation.ordinary_windows(cold[:80], H, np.random.default_rng(0)).size == 0


def test_a_worked_example_against_the_own_windows():
    """The last day of A's hot window (days 510 to 599) opens with 599 days learned, in the band of 365 to 729. Of her
    cold days, 1 to 360 end four windows, all in lower bands, and 390 to 479 one in the same band. Its strongest score
    is 0.7, on its 11th day from the end. Her strongest is 0.9, on the 20th day from the end, on which the window has no
    score, so her 0.8 on the 11th is read; her 0.99 on day 100 is in no window of the band."""
    lay = _layout({"A": {"record": 600, "scores": {589: 0.8, 580: 0.9, 469: 0.7, 100: 0.99}, "without": [460],
                         "cold": [(1, 360), (390, 479)]}})
    found = separation.against_own_windows(lay, _daily(lay), seed=0)
    assert (found.start.tolist(), found.score.tolist(), found.reference.tolist()) == ([0], [0.8], [0.7])
    row = _row(_read(lay).rows, "separation_own_windows")
    assert (row["value"], row["n"]) == (1.0, 1) and pd.isna(row["budget"])


def test_at_most_five_windows_are_read_and_they_share_one_weight():
    lay = _layout({"A": {"record": 2900, "cold": [(740, 2700)]}, "B": {"record": 1000, "cold": [(740, 900)]}},
                  n_days=3000)
    found = separation.against_own_windows(lay, _daily(lay), seed=0)
    assert np.bincount(found.start).tolist() == [separation.OWN_WINDOWS, 1]
    assert np.bincount(found.start, weights=found.weight) == pytest.approx([1, 1])


def test_a_start_without_an_own_window_is_left_out_and_counted():
    """B's only cold days end when less had been learned than on her hot days, C has fewer than 90 in a row, and E's
    window holds no score."""
    lay = _layout({"A": {"record": 700, "cold": [(400, 520)]}, "B": {"record": 700, "cold": [(100, 300)]},
                   "C": {"record": 700, "cold": [(400, 480), (490, 520)]},
                   "E": {"record": 700, "cold": [(400, 520)], "without": range(400, 521)}})
    table = _read(lay).rows
    assert _row(table, "separation_own_windows")["n"] == 1
    assert _row(table, "separation_own_windows_left_out", "reason=no_own_window")["value"] == 2
    assert _row(table, "separation_own_windows_left_out", "reason=no_shared_scored_day")["value"] == 1
    none = _row(_read(lay.take(np.asarray(lay.people == "B"))).rows, "separation_own_windows")
    assert np.isnan(none["value"]) and none["n"] == 0 and none["note"] == measures.NO_SHARED_DAY_NOTE


def test_the_windows_are_the_seeds_the_cases_and_the_records():
    rng = np.random.default_rng(0)
    lay = _layout({p: {"record": 2900, "cold": [(740, 2700)], "scores": rng.random(3000)} for p in "AB"}, n_days=3000)
    first = separation.against_own_windows(lay, _daily(lay), seed=0)
    again = separation.against_own_windows(lay.take(np.asarray(lay.people == "B")), _daily(lay)[1:], seed=0)
    assert first.reference[first.start == 1].tolist() == again.reference.tolist()      # whoever else is read
    halved = separation.against_own_windows(lay, _daily(lay) / 2, seed=0)              # another detector, same windows
    np.testing.assert_allclose(halved.reference, first.reference / 2)
    assert separation.against_own_windows(lay, _daily(lay), seed=1).reference.tolist() != first.reference.tolist()


# --- what it reads of the detector, and the draws -------------------------------------------------------------------


def test_the_silence_after_an_alarm_hides_no_score():
    """An alarm on day 205 keeps the detector silent through the hot window, so the start is not hit; its strongest
    score is read all the same."""
    lay = _layout({"A": {"record": 300, "scores": {205: 0.95, 250: 0.95}}, "D": {}}, [("A", "D")])
    table = _read(lay, _detector(quiet_period=H)).rows
    assert table.loc[(table["metric"] == "hit_rate") & table["stratum"].isna(), "value"].tolist() == [0.0]
    assert _row(table, "separation")["value"] == 1.0


def test_an_accumulating_policy_is_read_by_what_it_has_gathered():
    policy = alarms.parse_policy({"policy": "ewma", "lambda": 0.3})
    lay = _layout({"A": {"record": 300, "scores": {d: 0.8 for d in range(240, 260)}},
                   "D": {"scores": {250: 0.9}}}, [("A", "D")])
    series = dataclasses.replace(lay.series, values={**lay.series.values, policy.statistic(1): _daily(lay)})
    lay = dataclasses.replace(lay, series=series)
    found = separation.against_pseudo_episodes(lay, alarms.free_statistic(lay.series, policy, 1))
    assert found.value() == 1.0 and separation.against_pseudo_episodes(lay, _daily(lay)).value() == 0.0
    assert _row(_read(lay, _detector(policy)).rows, "separation")["value"] == 1.0


def test_its_intervals_come_from_the_draws_of_the_improvement():
    """With two scores only, a start's strongest one says whether it is hit, so in every draw the separation is one half
    plus half the improvement over chance."""
    rng = np.random.default_rng(1)
    people, pairs = {}, []
    for i in range(30):
        people[f"case{i:02d}"] = {"record": 300, "scores": {250: 0.95} if rng.random() < 0.6 else {}}
        people[f"control{i:02d}"] = {"scores": {260: 0.95} if rng.random() < 0.3 else {}}
        pairs.append((f"case{i:02d}", f"control{max(i, 2):02d}"))                           # three cases share one
    lay = _layout(people, pairs, n_days=320)
    got = _read(lay, bootstrap_n=300)
    row = _row(got.rows, "separation")
    gain = got.rows.loc[(got.rows["metric"] == "improvement_over_chance") & got.rows["stratum"].isna()].iloc[0]
    assert gain["value"] > 0 and row["value"] == pytest.approx(0.5 + gain["value"] / 2)
    low, high = bootstrap.percentile_interval(0.5 + got.draws[1.0] / 2, 0.05)
    assert (row["ci_low"], row["ci_high"]) == pytest.approx((low, high)) and low < row["value"] < high


def test_people_to_whom_nothing_happens_separate_at_one_half():
    """Two hundred cases and their controls with random scores, some people's twice as spread as others' and a third of
    the days without one: both separations lie near one half, inside their intervals."""
    rng = np.random.default_rng(2)
    people, pairs = {}, []
    for i in range(200):
        record = int(rng.integers(500, 780))
        for person in (f"case{i:03d}", f"control{i:03d}"):
            scores = 0.5 + rng.choice([0.1, 0.2]) * rng.standard_normal(800)
            people[person] = {"scores": scores, "without": np.flatnonzero(rng.random(800) < 1 / 3)}
        people[f"case{i:03d}"] |= {"record": record, "cold": [(60, record - 181)]}
        pairs.append((f"case{i:03d}", f"control{i:03d}"))
    table = _read(_layout(people, pairs), bootstrap_n=300).rows
    for metric in ("separation", "separation_own_windows"):
        row = _row(table, metric)
        assert abs(row["value"] - 0.5) < 0.06 and row["ci_low"] < 0.5 < row["ci_high"], metric
    assert _row(table, "separation")["n"] == 200
    assert 50 < _row(table, "separation_own_windows")["n"] < 200
