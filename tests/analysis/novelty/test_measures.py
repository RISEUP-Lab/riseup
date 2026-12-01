"""The novelty evaluation, on fictional people, in the shapes a novelty study's files take:

- the label file's hot units are runs of hot days, here ``hot_window`` ``[90, 0]``, each run's anchor the record day;
- the matched sets hold one row per member per start, the window the whole hot window ``[s − 90, s − 1]``, with
  ``match_rule``.

Person A (a case) is recorded on 1 March 2023: her hot window is 1 December 2022 to 28 February 2023, and
after a silence her hot days are 1 December to 14 January (45 days). Person D, her control, is cold throughout.
Person E has the same window, all 90 days hot, also matched to D. Alarms are placed as daily scores of 0.95 (0.3
elsewhere), read by the ``threshold`` policy at 0.9 with a refractory period of one day, so a run of alarm days is
possible.
"""

from __future__ import annotations

import dataclasses
import typing as t

import numpy as np
import pandas as pd
import pytest

from riseup.analysis import bootstrap
from riseup.analysis.metrics import episodes, get_metric
from riseup.analysis.novelty import alarms, calibrate, layout, measures, profiles, readings
from riseup.analysis.novelty.calibrate import Configuration

DAY0 = pd.Timestamp("2022-06-01")
N_DAYS = 400                                   # to 5 July 2023
POLICY = alarms.parse_policy({"policy": "threshold"})
CONFIGURATION = Configuration(m=1, policy=POLICY)
H = 90
LABELLING = "study_a"


def _col(date: str) -> int:
    return int((pd.Timestamp(date) - DAY0).days)


def _scores(alarm_dates: dict[str, list[str]], missing: dict[str, tuple[str, str]] | None = None) -> pd.DataFrame:
    """Daily scores of 0.3, 0.95 on the alarm dates, none (an unscored day, not valid: no ``burn_in`` row) from the
    first to the last of ``missing``'s pair of dates, both in; a ``burn_in`` row of 0 on every other day (the noon
    valid days)."""
    frames = []
    dates_all = DAY0 + pd.to_timedelta(np.arange(N_DAYS), "D")
    for person, dates in alarm_dates.items():
        values = np.full(N_DAYS, 0.3)
        values[[_col(d) for d in dates]] = 0.95
        if missing and person in missing:
            lo, hi = missing[person]
            values[_col(lo):_col(hi) + 1] = np.nan
        frames.append(pd.DataFrame({"participant_id": person, "date": dates_all, "output": "daily.m1",
                                    "value": values}))
        valid = ~np.isnan(values)
        frames.append(pd.DataFrame({"participant_id": person, "date": dates_all[valid], "output": "burn_in",
                                    "value": 0.0}))
    return pd.concat(frames, ignore_index=True)


def _units(rows: list[tuple]) -> pd.DataFrame:
    """``(person, kind, start, end, anchor or None, representative)``, every one in ``task_select``."""
    out = []
    for person, kind, start, end, anchor, representative in rows:
        out.append({"participant_id": person, "kind": kind, "start": pd.Timestamp(start), "end": pd.Timestamp(end),
                    "label_state": "hot_onset" if kind == "hot" else "cold",
                    "start_key": None if anchor is None else anchor,
                    "anchor": pd.NaT if anchor is None else pd.Timestamp(anchor),
                    "hot_pre": None if anchor is None else H, "hot_post": None if anchor is None else 0,
                    "task_set": "task_select", "outer_fold": 1, "representative": representative})
    return pd.DataFrame(out).astype({"participant_id": "string", "kind": "string", "label_state": "string",
                                     "start_key": "string", "hot_pre": "Int64", "hot_post": "Int64",
                                     "task_set": "string", "outer_fold": "Int64", "representative": "boolean"})


def _sets(pairs: list[tuple[int, str, str, list[str]]], labelling: str = LABELLING) -> pd.DataFrame:
    """``(set_id, case, record day, controls)``: one row per member per start, the whole window."""
    rows = []
    for set_id, case, record, controls in pairs:
        end = pd.Timestamp(record) - pd.Timedelta(1, "D")
        start = pd.Timestamp(record) - pd.Timedelta(H, "D")
        for rank, person in enumerate([case, *controls]):
            rows.append({"set_id": set_id, "task": "state", "labelling": labelling, "case_state": "hot_onset",
                         "role": "case" if rank == 0 else "control", "participant_id": person, "rank": rank,
                         "window_start": start, "window_end": end, "match_rule": 0})
    return pd.DataFrame(rows)


ALL_COLD = ("2022-06-01", "2023-07-05")


def _layout(alarm_dates: dict[str, list[str]], unit_rows: list[tuple], set_rows: list[tuple],
            missing: dict[str, tuple[str, str]] | None = None, *, labelling: str = LABELLING,
            other_sets: t.Sequence[tuple[str, list[tuple]]] = ()) -> layout.Layout:
    """The layout of ``unit_rows`` with the pairs of ``labelling``'s sets ``set_rows`` placed, read from a matched-sets
    file that also holds ``other_sets`` (``(labelling, set rows)``, other labellings' sets)."""
    units = _units(unit_rows)
    people = sorted(set(units["participant_id"].astype(str)) | set(alarm_dates))
    lay = layout.build(_scores({p: alarm_dates.get(p, []) for p in people}, missing), units, None, people=people)
    hot = units.loc[units["kind"] == "hot", ["participant_id", "start", "end", "anchor", "label_state", "task_set",
                                             "start_key"]]
    subsets = pd.Series("task_select", index=people)
    sets = pd.concat([_sets(set_rows, labelling), *(_sets(rows, name) for name, rows in other_sets)],
                     ignore_index=True)
    matched = profiles.match_episodes(hot, sets, labelling=labelling, subsets=subsets,
                                      selection=["task_select"], hot_pre=H, hot_post=0)
    return lay.with_pairs(matched, units)


def _person_a_and_d(a_alarms: list[str], d_alarms: list[str]) -> layout.Layout:
    return _layout({"A": a_alarms, "D": d_alarms},
                   [("A", "hot", "2022-12-01", "2023-01-14", "2023-03-01", False),
                    ("A", "cold", "2022-06-01", "2022-11-30", None, False),
                    ("D", "cold", *ALL_COLD, None, True)],
                   [(1, "A", "2023-03-01", ["D"])])


def _detector(threshold: float = 0.9, lenient: float | None = 0.9, refractory: int = 1) -> readings.Detector:
    return readings.Detector(configuration=CONFIGURATION, threshold=threshold, refractory=refractory, budget=1.0,
                             grid=np.array([threshold]), secondary={} if lenient is None else {2.0: lenient})


def _alarm(lay: layout.Layout) -> np.ndarray:
    return alarms.alarm_days(lay.series, POLICY, 1, 0.9, refractory=1)


def _row(table: pd.DataFrame, metric: str, **where) -> pd.Series:
    """The one row of ``metric`` where every ``where`` holds, over the whole start set (``stratum`` null) unless a
    ``stratum`` is asked for."""
    where = {"stratum": None, **where}
    mask = table["metric"] == metric
    for key, value in where.items():
        mask &= (table[key] == value).fillna(False) if value is not None else table[key].isna()
    found = table.loc[mask.to_numpy(dtype=bool)]
    assert len(found) == 1, (metric, where, found)
    return found.iloc[0]


# --- the hot days and the pairs ----------------------------------------------------------------------------------


def test_hot_days_are_the_runs_before_the_record():
    lay = _person_a_and_d([], [])
    assert lay.starts["n_hot"].tolist() == [45]
    days = lay.hot.of(0)
    assert days.min() == layout._days(pd.Series([pd.Timestamp("2022-12-01")]))[0]
    assert days.max() == layout._days(pd.Series([pd.Timestamp("2023-01-14")]))[0]


def test_an_alarm_that_began_before_the_hot_window_hits_it():
    # A start is hit when in alarm on one of its hot days, whenever that alarm began. Person A's window opens on
    # 1 December 2022; her alarm has been on since 25 November and ends on 2 December, with no new onset inside.
    lay = _person_a_and_d([], [])
    alarm = np.zeros_like(_alarm(lay))
    a = int(np.flatnonzero(lay.people == "A")[0])
    alarm[a, _col("2022-11-25"):_col("2022-12-02") + 1] = True
    assert lay.in_alarm_on_hot(alarm).tolist() == [True]


def test_the_hit_rate_reads_every_start_and_the_paired_hit_rate_the_starts_with_a_control():
    # A start left without a control counts in the hit rate, given over all scored starts and over the paired ones;
    # the chance reference and the improvement read the paired ones only.
    counts = calibrate.PairCounts(hits=np.array([True, False, True]), chance=np.array([0.5, 0.0, np.nan]))
    assert (counts.hit_rate, counts.hit_rate_paired, counts.chance_reference, counts.improvement) == pytest.approx(
        (2 / 3, 0.5, 0.25, 0.25))


def test_two_runs_of_one_start_are_one_start():
    units = _units([("A", "hot", "2022-12-01", "2022-12-20", "2023-03-01", False),
                    ("A", "hot", "2023-01-10", "2023-02-28", "2023-03-01", False)])
    starts, hot = layout.hot_days(layout.starts_frame(units))
    assert len(starts) == 1 and hot.counts.tolist() == [20 + 50]
    assert hot.one_run().tolist() == [False]                     # two runs, 21 December to 9 January apart


def test_one_run_tells_each_start_whose_hot_days_are_consecutive():
    """``HotDays.one_run``: Person A's 45 hot days are one run; a start of two runs is not; one of two adjoining runs
    is; a start of one day, and one a record emptied, are one run."""
    assert _person_a_and_d([], []).hot.one_run().tolist() == [True]
    units = _units([("A", "hot", "2022-12-01", "2022-12-20", "2023-03-01", False),
                    ("A", "hot", "2022-12-21", "2023-02-28", "2023-03-01", False),
                    ("E", "hot", "2022-12-01", "2022-12-10", "2023-03-01", False),
                    ("E", "hot", "2022-12-12", "2023-02-28", "2023-03-01", False)])
    _, hot = layout.hot_days(layout.starts_frame(units))
    assert hot.counts.tolist() == [90, 89] and hot.one_run().tolist() == [True, False]
    hot = layout.HotDays(indptr=np.array([0, 1, 1, 3]), days=np.array([5, 8, 10]))
    assert hot.one_run().tolist() == [True, True, False]


def test_todays_units_read_the_days_before_the_anchor():
    units = _units([("A", "hot", "2022-12-01", "2023-03-08", "2023-03-01", False)])
    units["hot_pre"], units["hot_post"] = pd.array([90], dtype="Int64"), pd.array([7], dtype="Int64")
    _, hot = layout.hot_days(layout.starts_frame(units))
    assert hot.counts.tolist() == [90]


def test_a_hit_is_an_alarm_on_a_hot_day_only():
    assert not _person_a_and_d(["2023-02-01"], []).in_alarm_on_hot(_alarm(_person_a_and_d(["2023-02-01"], [])))[0]
    lay = _person_a_and_d(["2023-01-14"], [])
    assert lay.in_alarm_on_hot(_alarm(lay))[0]
    lay = _person_a_and_d(["2022-12-03", "2022-12-20", "2023-01-05"], [])
    assert lay.in_alarm_on_hot(_alarm(lay)).tolist() == [True]          # several alarms: one hit


def test_the_pseudo_episode_is_the_case_hot_days_on_the_control():
    lay = _person_a_and_d([], ["2023-01-10"])
    pairs = lay.pairs
    assert len(pairs) == 1 and pairs.match_rule.tolist() == [0]
    alarm = _alarm(lay)
    assert lay.in_alarm_on_hot(alarm, rows=pairs.control, items=pairs.start).tolist() == [True]
    lay = _person_a_and_d([], ["2023-02-01"])
    alarm = _alarm(lay)
    assert lay.in_alarm_on_hot(alarm, rows=lay.pairs.control, items=lay.pairs.start).tolist() == [False]
    d = int(np.flatnonzero(lay.people == "D")[0])
    assert episodes.alarm_runs(alarm, lay.cold).counted[d] == 1         # still a false alarm on D's cold days


def test_the_spread_reads_only_the_controls_with_a_person_year_of_cold_days():
    # The spread is over the controls with at least one person-year of cold days. Person D
    # has 400 cold days and no false alarm; Person G, 200 cold days and one: G counts in the rate, not in the spread.
    lay = _layout({"A": [], "E": [], "D": [], "G": ["2022-07-01"]},
                  [("A", "hot", "2022-12-01", "2023-02-28", "2023-03-01", False),
                   ("E", "hot", "2022-09-01", "2022-11-29", "2022-11-30", False),
                   ("D", "cold", *ALL_COLD, None, True),
                   ("G", "cold", "2022-06-01", "2022-12-17", None, True)],
                  [(1, "A", "2023-03-01", ["D"]), (2, "E", "2022-11-30", ["G"])])
    table = measures.read(lay, _detector(lenient=None), subset="s", bootstrap_n=0, seed=0, alpha=0.05).rows
    assert _row(table, "share_without_false_alarm", budget=1.0)["value"] == 1.0
    assert _row(table, "false_alarms_per_person_year", budget=1.0, stratum="decile=0.5")["value"] == 0.0
    controls = _row(table, "false_alarms_per_person_year", population="controls", budget=1.0)
    assert controls["value"] == pytest.approx(1 / ((N_DAYS + 200) / episodes.PERSON_YEAR_DAYS))


def test_two_starts_sharing_a_control_give_it_two_pseudo_episodes():
    lay = _layout({"A": [], "E": [], "D": ["2023-02-01"]},
                  [("A", "hot", "2022-12-01", "2023-01-14", "2023-03-01", False),
                   ("E", "hot", "2022-12-01", "2023-02-28", "2023-03-01", False),
                   ("D", "cold", *ALL_COLD, None, True)],
                  [(1, "A", "2023-03-01", ["D"]), (2, "E", "2023-03-01", ["D"])])
    pairs = lay.pairs
    assert len(pairs) == 2
    chance = lay.in_alarm_on_hot(_alarm(lay), rows=pairs.control, items=pairs.start)
    by_case = dict(zip(lay.starts["participant_id"].astype(str).to_numpy()[pairs.start], chance))
    assert by_case == {"A": False, "E": True}


def test_a_control_not_cold_on_the_pseudo_episode_is_refused_and_counted():
    lay = _layout({"A": [], "D": []},
                  [("A", "hot", "2022-12-01", "2023-01-14", "2023-03-01", False),
                   ("D", "cold", "2022-06-01", "2022-12-31", None, True)],
                  [(1, "A", "2023-03-01", ["D"])])
    assert len(lay.pairs) == 0
    refused = lay.pairs.refused.set_index("reason")
    assert refused.loc["control_not_cold", "n_pairs"] == 1
    # The measures say it per set read, the start's case as its people, and the start, left without
    # its control, in unpaired_starts; a layout narrowed to D alone keeps no refused pair of a start it does not hold.
    table = measures.read(lay, _detector(lenient=None), subset="s", bootstrap_n=0, seed=0, alpha=0.05).rows
    cold = _row(table, "pairs_refused", stratum="reason=control_not_cold")
    assert (cold["value"], cold["n"], cold["population"]) == (1, 1, "cases")
    outside = _row(table, "pairs_refused", stratum="reason=control_outside_layout")
    assert (outside["value"], outside["n"]) == (0, 0)
    assert _row(table, "unpaired_starts", budget=1.0)["value"] == 1
    d_only = lay.take(np.asarray(lay.people.astype(str)) == "D")
    assert d_only.pairs.refused_start.size == 0
    a_only = lay.take(np.asarray(lay.people.astype(str)) == "A")
    assert a_only.pairs.refused_start.tolist() == [0] and a_only.pairs.refused_reason.tolist() == ["control_not_cold"]


def test_match_episodes_reads_a_whole_hot_window_and_refuses_one_of_another_length():
    units = _units([("A", "hot", "2022-12-01", "2023-01-14", "2023-03-01", False),
                    ("D", "cold", *ALL_COLD, None, True)])
    hot = units.loc[units["kind"] == "hot"]
    subsets = pd.Series("task_select", index=["A", "D"])
    got = profiles.match_episodes(hot, _sets([(1, "A", "2023-03-01", ["D"])]), labelling=LABELLING,
                                  subsets=subsets, selection=["task_select"], hot_pre=H, hot_post=0)
    assert got.members["rank"].tolist() == [0, 1] and got.match_rule.to_dict() == {1: 0}
    bad = _sets([(1, "A", "2023-03-01", ["D"])]).assign(window_end=pd.Timestamp("2023-02-20"))
    with pytest.raises(ValueError, match="days long"):
        profiles.match_episodes(hot, bad, labelling=LABELLING, subsets=subsets, selection=["task_select"],
                                hot_pre=H, hot_post=0)


# --- false alarms as runs ----------------------------------------------------------------------------------------


def test_a_run_that_begins_before_the_cold_days_is_dated_by_its_first_cold_day():
    # A run is dated by its first cold day, not by its own first day. Here the run covers
    # columns 3-7 and the cold days begin at column 5 (the days before it unscorable, as after a margin ends).
    cold = np.zeros((1, 10), dtype=bool)
    cold[0, 5:] = True
    alarm = np.zeros((1, 10), dtype=bool)
    alarm[0, 3:8] = True
    runs = episodes.alarm_runs(alarm, cold)
    assert runs.counted.tolist() == [1] and runs.rows.tolist() == [0] and runs.cols.tolist() == [5]


def test_runs_count_once_and_a_quiet_day_ends_them():
    cold = np.ones((2, 10), dtype=bool)
    alarm = np.zeros((2, 10), dtype=bool)
    alarm[0, [3, 4, 5]] = True
    alarm[1, [3, 4, 6]] = True
    runs = episodes.alarm_runs(alarm, cold)
    assert runs.counted.tolist() == [1, 2] and runs.cols.tolist() == [3, 3, 6]


def test_a_run_counts_if_any_day_is_cold_dated_by_its_first_cold_day():
    # Person B: cold to 26 December 2021 (cols 0-5 here from 21 Dec), margin 27 Dec-2 Jan, hot 3-9 Jan.
    cold = np.zeros((1, 20), dtype=bool)
    cold[0, :6] = True
    alarm = np.zeros((1, 20), dtype=bool)
    alarm[0, 4:15] = True                                                # 25 Dec to 4 Jan
    runs = episodes.alarm_runs(alarm, cold)
    assert runs.counted.tolist() == [1] and runs.cols.tolist() == [4]
    alarm[0, :] = False
    alarm[0, 6:15] = True                                                # 27 Dec to 4 Jan: no cold day
    assert episodes.alarm_runs(alarm, cold).counted.tolist() == [0]


def test_a_run_across_the_end_of_a_pseudo_episode_is_a_chance_hit_and_one_false_alarm():
    lay = _person_a_and_d([], ["2023-02-27", "2023-02-28", "2023-03-01"])
    lay = _layout({"A": [], "D": ["2023-02-27", "2023-02-28", "2023-03-01"]},
                  [("A", "hot", "2022-12-01", "2023-02-28", "2023-03-01", False),
                   ("D", "cold", *ALL_COLD, None, True)],
                  [(1, "A", "2023-03-01", ["D"])])
    alarm = _alarm(lay)
    assert lay.in_alarm_on_hot(alarm, rows=lay.pairs.control, items=lay.pairs.start).tolist() == [True]
    runs = episodes.alarm_runs(alarm, lay.cold)
    d = int(np.flatnonzero(lay.people == "D")[0])
    assert runs.counted[d] == 1 and runs.cols.tolist() == [_col("2023-02-27")]


def test_the_streaming_count_of_run_policy_equals_alarm_runs_on_random_grids():
    rng = np.random.default_rng(7)
    n_people, n_days = 9, 80
    values = rng.random((n_people, n_days))
    values[rng.random((n_people, n_days)) < 0.2] = np.nan               # a day with no score ends a run
    series = alarms.DaySeries(people=pd.Index([f"p{i}" for i in range(n_people)]),
                              first_day=np.zeros(n_people, dtype="int64"), values={"daily.m1": values},
                              restart=rng.random((n_people, n_days)) < 0.02)
    mask = rng.random((n_people, n_days)) < 0.6
    grid = np.array([0.2, 0.4, 0.6, 0.8, 0.95])
    for refractory in (1, 2):
        run = alarms.run_policy(series, POLICY, 1, grid, refractory=refractory, count_mask=mask)
        for k, threshold in enumerate(grid):
            alarm = alarms.alarm_days(series, POLICY, 1, threshold, refractory=refractory)
            np.testing.assert_array_equal(run.counted[:, k], episodes.alarm_runs(alarm, mask).counted)


def test_false_alarms_per_person_year_pool_the_controls_each_once():
    days = np.array([730.5, 182.625, 547.875])
    assert episodes.false_alarm_rate(days, np.array([3, 1, 0])) == pytest.approx(1.0)


def test_time_in_warning():
    assert episodes.time_in_warning([211], [5]) == pytest.approx(0.0237, abs=1e-4)
    assert episodes.time_in_warning([211, 154], [5, 0]) == pytest.approx(5 / 365)


# --- chance, improvement and the other measures -------------------------------------------------------------------


def test_chance_is_the_mean_over_a_start_controls_and_a_start_without_one_adds_nothing():
    chance = np.array([0.5, 0.0, np.nan])
    assert episodes.chance_reference(None, chance) == pytest.approx(0.25)
    hits = np.array([1.0, 0.0, 1.0])
    assert episodes.improvement_over_chance(chance, hits) == pytest.approx(((1 - 0.5) + (0 - 0)) / 2)


def test_improvement_over_chance_of_a_worked_example():
    hit = np.array([1] * 5 + [0] * 7 + [1] * 6 + [0] * 2, dtype=float)
    chance = np.array([1] * 5 + [0] * 7 + [0] * 6 + [1] * 2, dtype=float)
    assert episodes.sensitivity(None, hit) == pytest.approx(0.55)
    assert episodes.chance_reference(None, chance) == pytest.approx(0.35)
    assert episodes.improvement_over_chance(chance, hit) == pytest.approx(0.20)
    weights = np.ones(20)
    weights[12] = 2                                                     # a draw doubling one "case only" pair
    assert episodes.improvement_over_chance(chance, hit, sample_weight=weights) == pytest.approx(5 / 21)


def test_the_random_alarm_check():
    """The quiet-period share λd/365.25 where the hot window is as long as the quiet period (for example 27% and 41%
    at d = q = 50 and λ = 2 and 3), and the Poisson form beside it, 1 − e^(−λd/365.25) (24% and 34%)."""
    for days, rate, quiet, poisson in ((50, 2, 0.2738, 0.2395), (50, 3, 0.4107, 0.3368), (10, 5, 0.1369, 0.1279),
                                       (10, 8, 0.2190, 0.1967)):
        assert episodes.chance_random([days], [rate], quiet_period=days) == pytest.approx(quiet, abs=1e-4)
        assert episodes.chance_random_poisson([days], [rate]) == pytest.approx(poisson, abs=1e-4)
    assert episodes.chance_random([50, 25], [2, 2], quiet_period=50) == pytest.approx(2 * 37.5 / 365.25)  # the mean
    # Weighted, one start's 50 hot days outlasting q = 10 (the renewal share, 0.7456), the other's 10 not.
    assert episodes.chance_random([50, 10], [8, 8], quiet_period=10, sample_weight=[1, 3]) == pytest.approx(
        (0.7456 + 3 * 0.2190) / 4, abs=1e-4)
    for check, kwargs in ((episodes.chance_random, {"quiet_period": 50}), (episodes.chance_random_poisson, {})):
        assert check([0], [3], **kwargs) == 0.0 and check([50], [0], **kwargs) == 0.0
        with pytest.raises(ValueError, match="non-negative"):
            check([50], [-1], **kwargs)
    # chance_analytic shares the capped mean, weighted.
    assert episodes.chance_analytic(np.array([1, 2, 20]), 0.1, sample_weight=[1, 1, 2]) == pytest.approx(
        (0.1 + 0.2 + 2 * 1.0) / 4)
    assert episodes.chance_analytic(np.array([1, 2, 0]), 0.1) == pytest.approx(0.1)
    assert "chance_random_poisson" not in episodes.REPORTED_METRICS
    assert episodes.PERSON_YEAR_DAYS == 365.25


def test_the_random_alarm_check_beyond_the_quiet_period_is_the_renewal_share():
    """A start whose d hot days outlast the quiet period q is hit with probability
    1 − e^(−μ(d − q)) / (1 + μq), μ = p / (1 − pq), p = λ/365.25; at d = q that is λd/365.25, and below it the share
    stays λd/365.25. For example, λ = 2, d = 100, q = 50: 50.2%, between the Poisson form (42.2%) and λd/365.25
    (54.8%); λ = 3: 70.6%."""
    for days, rate, q, share in ((100, 2, 50, 0.50188), (100, 3, 50, 0.70643), (20, 5, 10, 0.26348),
                                 (20, 8, 10, 0.41002)):
        assert episodes.chance_random([days], [rate], quiet_period=q) == pytest.approx(share, abs=1e-5)
    exact = episodes.chance_random([100], [2], quiet_period=50)
    assert episodes.chance_random_poisson([100], [2]) < exact < 2 * 100 / 365.25
    # Continuous at d = q, and λd/365.25 below it, whatever q.
    for q in (10, 30, 50):
        at = episodes.chance_random([q], [3], quiet_period=q)
        assert at == pytest.approx(3 * q / 365.25)
        assert episodes.chance_random([q + 1e-9], [3], quiet_period=q) == pytest.approx(at)
        assert episodes.chance_random([q - 3], [3], quiet_period=q) == pytest.approx(3 * (q - 3) / 365.25)
    # With no quiet period the renewal process is the Poisson process.
    for days, rate in ((50, 2), (20, 8), (365, 3)):
        assert episodes.chance_random([days], [rate], quiet_period=0) == pytest.approx(
            episodes.chance_random_poisson([days], [rate]))


def test_the_random_alarm_check_is_refused_at_a_rate_the_quiet_period_cannot_reach():
    """pq ≥ 1 (λ ≥ 365.25 / q) leaves alarms q days apart no random wait: refused, never clipped to 1."""
    with pytest.raises(episodes.QuietPeriodRateError,
                       match=r"365.25 / q = 4.06 false alarms a person-year at a quiet period of q = 90"):
        episodes.chance_random([90], [12], quiet_period=90)
    assert issubclass(episodes.QuietPeriodRateError, ValueError)
    with pytest.raises(episodes.QuietPeriodRateError, match="rate below"):
        episodes.chance_random([7, 90], [365.25 / 90, 1], quiet_period=90)            # exactly 365.25 / q: refused
    with pytest.raises(ValueError, match="non-negative quiet period") as other:
        episodes.chance_random([90], [1], quiet_period=-1)
    assert not isinstance(other.value, episodes.QuietPeriodRateError)          # a fault, not a reading
    assert episodes.chance_random([90], [4], quiet_period=90) < 1.0                   # just below 365.25 / 90


def _renewal_hits(rate: float, days: float, q: float, n: int, seed: int) -> np.ndarray:
    """Whether each of ``n`` windows of ``days`` days, placed at random, holds an alarm of an independent renewal
    process: alarms of one day, each gap ``q`` plus an exponential wait whose mean makes the mean gap ``365.25 /
    rate``. Each process starts with an alarm at 0 and is read from a time drawn uniformly 20 to 40 mean gaps on, by
    which its start is forgotten (the wait's exponential part makes the gaps non-lattice)."""
    rng = np.random.default_rng(seed)
    mean_gap = 365.25 / rate
    wait = mean_gap - q
    opens = rng.uniform(20 * mean_gap, 40 * mean_gap, n)
    alarm = np.zeros(n)
    behind = np.ones(n, dtype=bool)
    while behind.any():                                    # the first alarm at or after each window opens
        at = np.flatnonzero(behind)
        alarm[at] += q + rng.exponential(wait, at.size)
        behind[at] = alarm[at] < opens[at]
    return alarm <= opens + days


@pytest.mark.parametrize("rate, days, q", [(2, 100, 50), (3, 100, 50), (5, 20, 10), (8, 20, 10), (2, 25, 50),
                                           (3, 50, 50), (2, 100, 0)])
def test_the_random_alarm_check_matches_a_simulation_of_the_renewal_process(rate, days, q):
    """The share against 200,000 independent windows of a seeded simulation, within four of the simulation's
    standard errors, √(s(1 − s)/n), about 0.0045 at a share of a half; the windows longer than the quiet period, as
    long as it, shorter, and with none."""
    n = 200_000
    hits = _renewal_hits(rate, days, q, n, seed=20261127)
    simulated = float(hits.mean())
    tolerance = 4 * np.sqrt(simulated * (1 - simulated) / n)
    assert episodes.chance_random([days], [rate], quiet_period=q) == pytest.approx(simulated, abs=tolerance)


def _whole_day_share(rate: float, q: int, hot: np.ndarray) -> float:
    """The exact share of windows whose days ``hot`` (bool, one per calendar day of the window) are hit by random
    one-day alarms on whole days with a quiet period of ``q`` days: a day-by-day chain over the days since the last
    alarm, ``1..q`` (``q`` meaning ``q`` or more, when an alarm may fire, with probability ``a``), started in its
    stationary law. Each gap is ``q`` days plus a geometric wait, ``a`` set so the mean gap is ``365.25 / rate``, as
    ``analysis.novelty.alarms`` holds an alarm on day t off until day t + q. An alarm on a day not hot is no hit."""
    mean_gap = 365.25 / rate
    a = 1.0 / (mean_gap - q + 1.0)
    mass = np.full(q, 1.0 / mean_gap)
    mass[q - 1] = 1.0 - (q - 1) / mean_gap
    for is_hot in hot:
        fired = mass[q - 1] * a
        step = np.zeros(q)
        step[1:q - 1] = mass[0:q - 2]
        step[q - 1] = mass[q - 2] + mass[q - 1] * (1 - a)
        if not is_hot:
            step[0] = fired                                # survives the day; tomorrow is one day since the alarm
        mass = step
    return 1.0 - float(mass.sum())


def _runs(*lengths: int) -> np.ndarray:
    """A window's days as runs, hot first: ``(45, 30, 45)`` is 45 hot days, 30 not, 45 hot."""
    return np.concatenate([np.full(n, k % 2 == 0) for k, n in enumerate(lengths)])


def test_a_split_starts_share_of_d_consecutive_days_is_at_or_above_its_whole_day_share_at_the_settings_checked():
    """A start whose hot days fall in more than one run is given the share of d consecutive days. For the
    settings and splits below (for example q = 50 at λ = 2 and 3), that is at or above the split window's exact
    share on whole days: 41.1% against 35.8-41.1% for 50 hot days as two runs of 25 at λ = 3, 70.6% against 65.4%
    for two 50-day runs 20 days apart. Checked for these cases only; nothing here says it holds in general. The chain
    itself gives λd/365.25 for one run of d ≤ q days."""
    for rate, q in ((2, 50), (3, 50), (5, 10), (8, 10)):
        assert _whole_day_share(rate, q, _runs(q)) == pytest.approx(rate * q / 365.25)
        assert _whole_day_share(rate, q, _runs(q // 2)) == pytest.approx(rate * (q // 2) / 365.25)
    cases = [(rate, 50, split) for rate in (2, 3) for split in ((25, 1, 25), (25, 6, 25), (25, 20, 25), (25, 40, 25),
                                                                  (25, 70, 25), (25, 300, 25), (35, 20, 15),
                                                                  (50, 20, 50), (50, 35, 50), (70, 20, 30))]
    cases += [(rate, 10, split) for rate in (5, 8) for split in ((6, 1, 4), (6, 4, 4), (6, 14, 4), (10, 7, 10),
                                                                 (10, 20, 10))]
    for rate, q, split in cases:
        hot = _runs(*split)
        d = int(hot.sum())
        assert episodes.chance_random([d], [rate], quiet_period=q) >= _whole_day_share(rate, q, hot) - 1e-12, (
            rate, q, split)
    assert _whole_day_share(3, 50, _runs(25, 40, 25)) == pytest.approx(0.358, abs=1e-3)   # the lowest of the gaps
    assert _whole_day_share(3, 50, _runs(25, 20, 25)) == pytest.approx(0.389, abs=1e-3)
    assert _whole_day_share(3, 50, _runs(50, 20, 50)) == pytest.approx(0.6535, abs=1e-3)
    assert episodes.chance_random([100], [3], quiet_period=50) == pytest.approx(0.706, abs=1e-3)


def test_the_mantel_haenszel_ratio():
    assert episodes.mantel_haenszel_ratio([9, 0], [90, 45], [9, 3], [900, 300]) == pytest.approx(6.765, abs=1e-3)
    assert episodes.mantel_haenszel_ratio([9], [90], [90], [900]) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        episodes.mantel_haenszel_ratio([9], [90], [0], [900])


def test_the_reported_metrics_are_registered_and_the_old_ones_retired():
    assert get_metric("improvement_over_chance", "novelty").selectable
    for name in ("hit_rate", "chance_reference", "chance_random", "false_alarms_per_person_year", "time_in_warning",
                 "within_person_ratio"):
        assert not get_metric(name, "novelty").selectable
    for name in ("sensitivity_at_budget", "late_detection_share"):
        with pytest.raises(Exception):
            get_metric(name, "novelty")


# --- the measures on a set ---------------------------------------------------------------------------------------


def _three_pairs(a_alarms=(), d_alarms=(), f_alarms=(), g_alarms=()) -> layout.Layout:
    return _layout({"A": list(a_alarms), "E": [], "D": list(d_alarms), "F": list(f_alarms), "G": list(g_alarms)},
                   [("A", "hot", "2022-12-01", "2023-02-28", "2023-03-01", False),
                    ("A", "cold", "2022-06-01", "2022-11-30", None, False),
                    ("E", "hot", "2022-12-01", "2023-02-28", "2023-03-01", False),
                    ("D", "cold", *ALL_COLD, None, True),
                    ("F", "cold", *ALL_COLD, None, True),
                    ("G", "cold", *ALL_COLD, None, True)],
                   [(1, "A", "2023-03-01", ["D"]), (2, "E", "2023-03-01", ["F"])])


def test_measures_read_the_pairs_at_both_budgets():
    lay = _three_pairs(a_alarms=["2023-02-10"], f_alarms=["2022-12-20"], g_alarms=["2022-08-01"])
    got = measures.read(lay, _detector(), subset="task_select", bootstrap_n=50, seed=0, alpha=0.05)
    table = got.rows
    for budget in (1.0, 2.0):
        assert _row(table, "hit_rate", budget=budget)["value"] == pytest.approx(0.5)
        assert _row(table, "chance_reference", budget=budget)["value"] == pytest.approx(0.5)
        assert _row(table, "improvement_over_chance", budget=budget)["value"] == pytest.approx(0.0)
        assert _row(table, "unpaired_starts", budget=budget)["value"] == 0
    controls = _row(table, "false_alarms_per_person_year", budget=1.0, population="controls", stratum=None)
    cold_years = 3 * N_DAYS / episodes.PERSON_YEAR_DAYS
    assert controls["value"] == pytest.approx(2 / cold_years) and controls["n"] == 3
    assert set(got.draws) == {1.0, 2.0} and got.draws[1.0].shape == (50,)


def test_swapping_each_pair_flips_the_sign_of_the_improvement():
    # The case's and the control's scores swapped on every pair negate the improvement.
    first = _three_pairs(a_alarms=["2023-02-10"], d_alarms=[], f_alarms=["2022-12-20"])
    swapped = _three_pairs(a_alarms=[], d_alarms=["2023-02-10"], f_alarms=[])
    swapped = _layout({"A": [], "E": ["2022-12-20"], "D": ["2023-02-10"], "F": [], "G": []},
                      [("A", "hot", "2022-12-01", "2023-02-28", "2023-03-01", False),
                       ("A", "cold", "2022-06-01", "2022-11-30", None, False),
                       ("E", "hot", "2022-12-01", "2023-02-28", "2023-03-01", False),
                       ("D", "cold", *ALL_COLD, None, True), ("F", "cold", *ALL_COLD, None, True),
                       ("G", "cold", *ALL_COLD, None, True)],
                      [(1, "A", "2023-03-01", ["D"]), (2, "E", "2023-03-01", ["F"])])
    a = measures.read(first, _detector(), subset="s", bootstrap_n=0, seed=0, alpha=0.05).rows
    b = measures.read(swapped, _detector(), subset="s", bootstrap_n=0, seed=0, alpha=0.05).rows
    value = _row(a, "improvement_over_chance", budget=1.0)["value"]
    assert value == pytest.approx(0.0)                                    # one case hit, one control hit
    first = _three_pairs(a_alarms=["2023-02-10"], f_alarms=[])
    a = measures.read(first, _detector(), subset="s", bootstrap_n=0, seed=0, alpha=0.05).rows
    swapped = _three_pairs(d_alarms=["2023-02-10"])
    b = measures.read(swapped, _detector(), subset="s", bootstrap_n=0, seed=0, alpha=0.05).rows
    assert _row(a, "improvement_over_chance", budget=1.0)["value"] == pytest.approx(0.5)
    assert _row(b, "improvement_over_chance", budget=1.0)["value"] == pytest.approx(-0.5)


def test_a_case_draw_carries_the_start_and_its_pseudo_episode():
    lay = _three_pairs(a_alarms=["2023-02-10"], d_alarms=["2022-12-20"])
    people = np.asarray(lay.people.astype(str))
    weights = measures._draws(people, lay.has_start, 200, 0, measures.CASE_DRAWS, "s", "primary")
    assert (weights[:, ~lay.has_start] == 0).all()                       # controls are not in a case draw
    start_w = weights[:, lay.starts["row"].to_numpy(dtype="int64")]
    hits = np.array([1.0, 0.0])
    chance = np.array([1.0, 0.0])
    drawn = measures._weighted(start_w, hits - chance, np.ones(2, bool))
    assert np.allclose(drawn, 0.0)                                       # A's hit and D's chance hit weigh alike


def test_the_controls_serving_several_starts_and_the_spread():
    lay = _layout({"A": [], "E": [], "D": ["2022-07-01"]},
                  [("A", "hot", "2022-12-01", "2023-01-14", "2023-03-01", False),
                   ("E", "hot", "2022-12-01", "2023-02-28", "2023-03-01", False),
                   ("D", "cold", *ALL_COLD, None, True)],
                  [(1, "A", "2023-03-01", ["D"]), (2, "E", "2023-03-01", ["D"])])
    table = measures.read(lay, _detector(lenient=None), subset="s", bootstrap_n=0, seed=0, alpha=0.05).rows
    assert _row(table, "controls_serving_several")["value"] == 1
    assert _row(table, "starts_served_by_several")["value"] == 2
    assert _row(table, "share_without_false_alarm", budget=1.0)["value"] == 0.0
    assert _row(table, "false_alarms_per_person_year", budget=1.0, stratum="decile=0.5")["value"] == pytest.approx(
        1 / (N_DAYS / episodes.PERSON_YEAR_DAYS))


def test_the_improvement_within_the_last_d_days():
    # A in alarm 19 days before her record, D 71 days before it: the pair adds 0, then 1, then 0.
    lay = _layout({"A": ["2023-02-10"], "D": ["2022-12-20"]},
                  [("A", "hot", "2022-12-01", "2023-02-28", "2023-03-01", False),
                   ("D", "cold", *ALL_COLD, None, True)],
                  [(1, "A", "2023-03-01", ["D"])])
    table = measures.read(lay, _detector(lenient=None), subset="s", bootstrap_n=0, seed=0, alpha=0.05).rows
    within = table.loc[table["metric"] == "improvement_within"].set_index("lead_days")["value"]
    assert within[18] == 0 and within[19] == 1 and within[70] == 1 and within[71] == 0 and within[90] == 0
    starts = table.loc[table["metric"] == "share_in_alarm_starts"].set_index("lead_days")["value"]
    pseudo = table.loc[table["metric"] == "share_in_alarm_pseudo"].set_index("lead_days")["value"]
    assert (starts[19], pseudo[19], starts[71], pseudo[71]) == (1.0, 0.0, 0.0, 1.0)


def test_the_cases_false_alarms_and_the_within_person_ratio():
    lay = _layout({"A": ["2022-07-01", "2023-01-05"], "D": []},
                  [("A", "hot", "2022-12-01", "2023-02-28", "2023-03-01", False),
                   ("A", "cold", "2022-06-01", "2022-11-30", None, False),
                   ("D", "cold", *ALL_COLD, None, True)],
                  [(1, "A", "2023-03-01", ["D"])])
    table = measures.read(lay, _detector(lenient=None), subset="s", bootstrap_n=0, seed=0, alpha=0.05).rows
    cases = _row(table, "false_alarms_per_person_year", population="cases", budget=1.0)
    assert cases["value"] == pytest.approx(1 / (183 / episodes.PERSON_YEAR_DAYS))
    controls = _row(table, "false_alarms_per_person_year", population="controls", budget=1.0, stratum=None)
    assert controls["value"] == 0.0
    ratio = _row(table, "within_person_ratio", budget=1.0)["value"]
    n1, n0 = 90, 183
    assert ratio == pytest.approx((1 * n0 / (n1 + n0)) / (1 * n1 / (n1 + n0)))


def test_the_burden():
    lay = _three_pairs(a_alarms=["2023-02-10"], g_alarms=["2022-08-01"])
    table = measures.read(lay, _detector(lenient=None), subset="s", bootstrap_n=0, seed=0, alpha=0.05,
                          population=(10_000.0, 500)).rows
    rate = 1 / (3 * N_DAYS / episodes.PERSON_YEAR_DAYS)
    assert _row(table, "burden", budget=1.0)["value"] == pytest.approx(rate * 10_000 / (0.5 * 500))


def test_compare_takes_differences_over_the_same_case_draws():
    x = measures.read(_three_pairs(a_alarms=["2023-02-10"]), _detector(lenient=None), subset="s", bootstrap_n=100,
                      seed=3, alpha=0.05)
    y = measures.read(_three_pairs(), _detector(lenient=None), subset="s", bootstrap_n=100, seed=3, alpha=0.05)
    out = measures.compare({"x": x, "y": y}, [("x", "y"), ("x", "missing")], subset="s", alpha=0.05)
    assert len(out) == 1 and out.iloc[0]["value"] == pytest.approx(0.5)


# --- the linked groups -------------------------------------------------------------------------------------------
#
# Two hot windows serve every start below: one recorded on 1 March 2023 (hot 1 December 2022 to 28 February 2023),
# one on 1 October 2022 (hot 3 July to 30 September 2022).

MARCH = ("2022-12-01", "2023-02-28", "2023-03-01")
OCTOBER = ("2022-07-03", "2022-09-30", "2022-10-01")


def _chain(alarm_dates: dict[str, list[str]] | None = None) -> layout.Layout:
    """A chain of shared controls: Person A's start and Person B's March start are matched to
    Person D, B's October start and Person C's to Person E, so A, B and C form one group; Person F, matched to
    Person G, is a group of her own."""
    dates = {p: [] for p in "ABCDEFG"} | (alarm_dates or {})
    return _layout(dates,
                   [("A", "hot", *MARCH, False), ("A", "cold", "2022-06-01", "2022-11-30", None, False),
                    ("B", "hot", *MARCH, False), ("B", "hot", *OCTOBER, False),
                    ("C", "hot", *OCTOBER, False),
                    ("F", "hot", *MARCH, False),
                    ("D", "cold", *ALL_COLD, None, True), ("E", "cold", *ALL_COLD, None, True),
                    ("G", "cold", *ALL_COLD, None, True)],
                   [(1, "A", MARCH[2], ["D"]), (2, "B", MARCH[2], ["D"]), (3, "B", OCTOBER[2], ["E"]),
                    (4, "C", OCTOBER[2], ["E"]), (5, "F", MARCH[2], ["G"])])


def _groups(lay: layout.Layout) -> dict[str, int]:
    return dict(zip(lay.people.astype(str), lay.linked_groups().tolist()))


def test_a_chain_of_cases_through_shared_controls_is_one_linked_group():
    lay = _chain()
    groups = _groups(lay)
    assert groups["A"] == groups["B"] == groups["C"] != groups["F"]
    assert groups["D"] == groups["E"] == groups["G"] == -1                   # controls hold no start: no case group
    assert (groups["A"], groups["F"]) == (0, 3)                              # numbered by the first case's id rank
    table = measures.read(lay, _detector(lenient=None), subset="s", bootstrap_n=0, seed=0, alpha=0.05).rows
    assert _row(table, "linked_groups")["value"] == 2 and _row(table, "linked_groups")["n"] == 4
    largest = _row(table, "largest_linked_group_cases")
    assert (largest["value"], largest["n"]) == (3, 3)                       # the group's own cases: A, B and C
    most = _row(table, "largest_linked_group_starts")
    assert (most["value"], most["n"]) == (4, 3)                             # A's, B's two and C's, of three cases
    # A count of people has those people as its n: D and E serve two starts each, G one; n is D and E, not all three.
    several = _row(table, "controls_serving_several")
    assert (several["value"], several["n"]) == (2, 2)
    served = _row(table, "starts_served_by_several")
    assert (served["value"], served["n"]) == (4, 5)                         # a count of starts keeps its base: every pair


def test_each_group_rows_n_is_the_people_its_count_is_of():
    # Person P holds three starts, none sharing a control; Persons Q and R share S. The most cases in a group is two
    # (Q and R), of two people; the most starts is three (P's), of one person.
    june = ("2023-03-03", "2023-05-31", "2023-06-01")
    lay = _layout({p: [] for p in "PQRS"},
                  [("P", "hot", *OCTOBER, False), ("P", "hot", *MARCH, False), ("P", "hot", *june, False),
                   ("Q", "hot", *MARCH, False), ("R", "hot", *MARCH, False),
                   ("S", "cold", *ALL_COLD, None, True)],
                  [(1, "P", OCTOBER[2], []), (2, "P", MARCH[2], []), (3, "P", june[2], []),
                   (4, "Q", MARCH[2], ["S"]), (5, "R", MARCH[2], ["S"])])
    table = measures.read(lay, _detector(lenient=None), subset="s", bootstrap_n=0, seed=0, alpha=0.05).rows
    assert (_row(table, "linked_groups")["value"], _row(table, "linked_groups")["n"]) == (2, 3)
    largest = _row(table, "largest_linked_group_cases")
    assert (largest["value"], largest["n"]) == (2, 2)
    most = _row(table, "largest_linked_group_starts")
    assert (most["value"], most["n"]) == (3, 1)


def test_a_person_both_case_and_control_joins_the_groups_through_both_roles():
    # B is a case (October, matched to D) and the control of A's March start, cold from 1 October; C, matched to E,
    # shares nobody.
    lay = _layout({p: [] for p in "ABCDE"},
                  [("A", "hot", *MARCH, False),
                   ("B", "hot", *OCTOBER, True), ("B", "cold", "2022-10-01", ALL_COLD[1], None, True),
                   ("C", "hot", *MARCH, False),
                   ("D", "cold", *ALL_COLD, None, True), ("E", "cold", *ALL_COLD, None, True)],
                  [(1, "A", MARCH[2], ["B"]), (2, "B", OCTOBER[2], ["D"]), (3, "C", MARCH[2], ["E"])])
    assert len(lay.pairs) == 3
    groups = _groups(lay)
    assert groups["A"] == groups["B"] != groups["C"]


def test_a_set_without_a_control_leaves_its_case_a_group_of_its_own_unless_another_start_links_it():
    # A's only set has no control; C's March set has none either, but C's October start shares D with B's.
    lay = _layout({p: [] for p in "ABCD"},
                  [("A", "hot", *MARCH, False), ("B", "hot", *MARCH, False),
                   ("C", "hot", *MARCH, False), ("C", "hot", *OCTOBER, False),
                   ("D", "cold", *ALL_COLD, None, True)],
                  [(1, "A", MARCH[2], []), (2, "B", MARCH[2], ["D"]), (3, "C", MARCH[2], []),
                   (4, "C", OCTOBER[2], ["D"])])
    groups = _groups(lay)
    assert groups["B"] == groups["C"] != groups["A"]
    table = measures.read(lay, _detector(lenient=None), subset="s", bootstrap_n=0, seed=0, alpha=0.05).rows
    assert _row(table, "linked_groups")["value"] == 2
    assert _row(table, "unpaired_starts", budget=1.0)["value"] == 2


def test_two_labellings_never_link_each_others_groups():
    # One matched-sets file: the primary labelling matches A to D and B to E; another matches both to D.
    people = {p: [] for p in "ABDE"}
    units = [("A", "hot", *MARCH, False), ("B", "hot", *MARCH, False),
             ("D", "cold", *ALL_COLD, None, True), ("E", "cold", *ALL_COLD, None, True)]
    primary = [(1, "A", MARCH[2], ["D"]), (2, "B", MARCH[2], ["E"])]
    other = [(3, "A", MARCH[2], ["D"]), (4, "B", MARCH[2], ["D"])]
    groups = _groups(_layout(people, units, primary, other_sets=[("study_b", other)]))
    assert groups["A"] != groups["B"]
    groups = _groups(_layout(people, units, other, labelling="study_b", other_sets=[(LABELLING, primary)]))
    assert groups["A"] == groups["B"]


def test_a_case_draw_keeps_a_linked_group_together_with_all_its_starts_and_pseudo_episodes():
    # A, B and C are hit on all four of their starts and their controls never alarm (each pair adds 1); F and G
    # add 0. Drawing the two groups gives an improvement of 1 (A-B-C twice), 4/5 (once each) or 0 (F twice):
    # drawing the four cases one by one would give others (A, F, F, F: 1/4).
    lay = _chain({"A": ["2023-02-10"], "B": ["2023-02-10", "2022-08-15"], "C": ["2022-08-15"]})
    people = list(lay.people.astype(str))
    weights = measures._draws(lay.linked_groups(), lay.has_start, 200, 0, measures.CASE_DRAWS, "s", "primary")
    a, b, c, f = (people.index(p) for p in "ABCF")
    assert (weights[:, a] == weights[:, b]).all() and (weights[:, b] == weights[:, c]).all()
    assert (weights[:, a] + weights[:, f] == 2).all()                        # two groups drawn each time
    start_w = weights[:, lay.starts["row"].to_numpy(dtype="int64")]
    pair_w = start_w[:, lay.pairs.start]                                     # a pseudo-episode rides on its start
    group = lay.linked_groups()[lay.starts["row"].to_numpy(dtype="int64")[lay.pairs.start]]   # each pair's case's
    for g in np.unique(group):
        assert (pair_w[:, group == g] == pair_w[:, group == g][:, :1]).all()
    got = measures.read(lay, _detector(lenient=None), subset="s", bootstrap_n=200, seed=0, alpha=0.05)
    assert _row(got.rows, "improvement_over_chance", budget=1.0)["value"] == pytest.approx(0.8)
    drawn = np.round(got.draws[1.0], 9)
    assert set(drawn.tolist()) <= {0.0, 0.8, 1.0} and 0.8 in drawn


def test_one_linked_group_gives_no_case_side_interval_and_the_cases_false_alarms_stay_per_person():
    # A and E share D: one group, so no draw differs on the starts; their false alarms are drawn case by case.
    lay = _layout({"A": ["2022-07-01"], "E": ["2022-08-01", "2022-09-01"], "D": []},
                  [("A", "hot", *MARCH, False), ("A", "cold", "2022-06-01", "2022-11-30", None, False),
                   ("E", "hot", *MARCH, False), ("E", "cold", "2022-06-01", "2022-11-30", None, False),
                   ("D", "cold", *ALL_COLD, None, True)],
                  [(1, "A", MARCH[2], ["D"]), (2, "E", MARCH[2], ["D"])])
    table = measures.read(lay, _detector(lenient=None), subset="s", bootstrap_n=200, seed=0, alpha=0.05).rows
    for metric in ("hit_rate", "chance_reference", "improvement_over_chance", "within_person_ratio"):
        assert np.isnan(_row(table, metric, budget=1.0)["ci_low"]), metric
    cases = _row(table, "false_alarms_per_person_year", population="cases", budget=1.0)
    assert np.isfinite(cases["ci_low"]) and cases["ci_low"] < cases["ci_high"]


def test_with_no_shared_control_the_case_draws_are_each_case_on_their_own():
    # Regression on the per-case behaviour: A and E have a control each, so every group is one case, and the case
    # draws, their improvements and their intervals are those of resampling the cases one by one.
    lay = _three_pairs(a_alarms=["2023-02-10"], f_alarms=["2022-12-20"])
    people = np.asarray(lay.people.astype(str))
    groups = lay.linked_groups()
    assert sorted(groups[lay.has_start].tolist()) == [0, 1]
    per_case = measures._draws(people, lay.has_start, 300, 7, measures.CASE_DRAWS, "s", "primary")
    by_group = measures._draws(groups, lay.has_start, 300, 7, measures.CASE_DRAWS, "s", "primary")
    assert np.array_equal(per_case, by_group)
    got = measures.read(lay, _detector(lenient=None), subset="s", bootstrap_n=300, seed=7, alpha=0.05)
    start_w = per_case[:, lay.starts["row"].to_numpy(dtype="int64")]
    diff = np.array([1.0, -1.0])                                             # A hit, D quiet; E missed, F in alarm
    assert np.allclose(got.draws[1.0], measures._weighted(start_w, diff, np.ones(2, bool)))
    low, high = bootstrap.percentile_interval(got.draws[1.0], 0.05)
    row = _row(got.rows, "improvement_over_chance", budget=1.0)
    assert (row["ci_low"], row["ci_high"]) == (low, high)


#: The case-side rows with an interval from the case draws, at the strict budget (the valid-days pairs' in their
#: stratum, the lead-time curve at its full lead).
CASE_SIDE = [("hit_rate", {}), ("hit_rate_paired", {}), ("chance_reference", {}), ("improvement_over_chance", {}),
             ("beats_chance", {}), ("within_person_ratio", {}), ("above_1", {}), ("burden", {}),
             ("improvement_within", {"lead_days": 90}), ("hit_rate", {"stratum": measures.VALID_DAYS_PAIRS}),
             ("chance_reference", {"stratum": measures.VALID_DAYS_PAIRS}),
             ("improvement_over_chance", {"stratum": measures.VALID_DAYS_PAIRS})]


def _case_side(table: pd.DataFrame, metric: str, where: dict) -> pd.Series:
    if "lead_days" in where:
        mask = (table["metric"] == metric) & (table["budget"] == 1.0) & (table["lead_days"] == where["lead_days"])
        found = table.loc[mask.fillna(False).to_numpy(dtype=bool)]
        assert len(found) == 1, (metric, where)
        return found.iloc[0]
    return _row(table, metric, budget=1.0, **where)


def test_a_case_side_row_without_an_interval_says_its_cases_form_fewer_than_two_groups():
    # A and E share D: one group. Every case-side row has no interval and says why; beats_chance and above_1 read 0,
    # with the note. The cases' false alarms, drawn person by person, have an interval and no note.
    one_group = _layout({"A": ["2022-07-01", "2023-02-10"], "E": ["2022-08-01", "2022-09-01"], "D": []},
                        [("A", "hot", *MARCH, False), ("A", "cold", "2022-06-01", "2022-11-30", None, False),
                         ("E", "hot", *MARCH, False), ("E", "cold", "2022-06-01", "2022-11-30", None, False),
                         ("D", "cold", *ALL_COLD, None, True)],
                        [(1, "A", MARCH[2], ["D"]), (2, "E", MARCH[2], ["D"])])
    table = measures.read(one_group, _detector(lenient=None), subset="s", bootstrap_n=100, seed=0, alpha=0.05,
                          population=(10_000.0, 500)).rows
    for metric, where in CASE_SIDE:
        row = _case_side(table, metric, where)
        assert np.isnan(row["ci_low"]) and measures.FEW_GROUPS_NOTE in str(row["note"]), (metric, where)
    assert _row(table, "beats_chance", budget=1.0)["value"] == 0.0
    assert _row(table, "above_1", budget=1.0)["value"] == 0.0
    cases = _row(table, "false_alarms_per_person_year", population="cases", budget=1.0)
    assert np.isfinite(cases["ci_low"]) and pd.isna(cases["note"])
    # One case alone: no interval, and the same note.
    alone = measures.read(_person_a_and_d(["2023-02-10"], []), _detector(lenient=None), subset="s", bootstrap_n=100,
                          seed=0, alpha=0.05).rows
    assert _row(alone, "beats_chance", budget=1.0)["note"] == measures.FEW_GROUPS_NOTE
    # Two groups: an interval, and no such note anywhere.
    two = measures.read(_three_pairs(a_alarms=["2023-02-10"]), _detector(lenient=None), subset="s", bootstrap_n=100,
                        seed=0, alpha=0.05).rows
    assert not two["note"].astype(str).str.contains(measures.FEW_GROUPS_NOTE, regex=False).any()


def test_compare_pairs_two_rungs_over_the_same_linked_groups():
    # Two rungs on the chain: both hit A's, B's and C's four starts; only the second hits F's. Their improvements
    # differ by 0 on each start of the group A-B-C and by -1 on F's, so a paired draw over the two groups gives
    # 0 (A-B-C twice), -1/5 (once each) or -1 (F twice): drawing cases one by one would give others (A, B, F, F:
    # -2/5), and so would draws that pair the rungs over different people.
    group_hits = {"A": ["2023-02-10"], "B": ["2023-02-10", "2022-08-15"], "C": ["2022-08-15"]}
    x = measures.read(_chain(group_hits), _detector(lenient=None), subset="s", bootstrap_n=300, seed=5, alpha=0.05)
    y = measures.read(_chain(group_hits | {"F": ["2023-02-10"]}), _detector(lenient=None), subset="s",
                      bootstrap_n=300, seed=5, alpha=0.05)
    assert x.cases == y.cases                                                # the same cases and groups
    drawn = np.round(x.draws[1.0] - y.draws[1.0], 9)
    assert set(drawn.tolist()) <= {0.0, -0.2, -1.0} and -0.2 in drawn
    out = measures.compare({"x": x, "y": y}, [("x", "y")], subset="s", alpha=0.05)
    assert out.iloc[0]["value"] == pytest.approx(-0.2)
    low, high = bootstrap.percentile_interval(x.draws[1.0] - y.draws[1.0], 0.05)
    assert (out.iloc[0]["ci_low"], out.iloc[0]["ci_high"]) == (low, high)


def test_the_lead_time_curve_the_valid_days_pairs_and_the_burden_draw_the_groups():
    # Two groups of two cases, each with one start hit and one missed (A and B share D; C and E share G), and each
    # control with one false alarm on the same cold days. Every group draw then gives a hit rate and an improvement of
    # 1/2 and the same false alarms: the intervals of the lead-time curve, of the valid-days pairs and of the burden
    # have no width. Drawing the cases one by one would give some draws all hits, others none.
    lay = _layout({"A": ["2023-02-10"], "B": [], "C": ["2023-02-10"], "E": [], "D": ["2022-07-01"],
                   "G": ["2022-07-01"]},
                  [("A", "hot", *MARCH, False), ("B", "hot", *MARCH, False), ("C", "hot", *MARCH, False),
                   ("E", "hot", *MARCH, False), ("D", "cold", *ALL_COLD, None, True),
                   ("G", "cold", *ALL_COLD, None, True)],
                  [(1, "A", MARCH[2], ["D"]), (2, "B", MARCH[2], ["D"]), (3, "C", MARCH[2], ["G"]),
                   (4, "E", MARCH[2], ["G"])])
    table = measures.read(lay, _detector(lenient=None), subset="s", bootstrap_n=200, seed=0, alpha=0.05,
                          population=(10_000.0, 500)).rows
    assert _row(table, "linked_groups")["value"] == 2
    valid_days = {"stratum": measures.VALID_DAYS_PAIRS}
    for metric, where in [("improvement_within", {"lead_days": 90}), ("hit_rate", valid_days),
                          ("improvement_over_chance", valid_days), ("burden", {})]:
        row = _case_side(table, metric, where)
        assert row["ci_low"] == pytest.approx(row["value"]) and row["ci_high"] == pytest.approx(row["value"]), metric
    assert _case_side(table, "improvement_within", {"lead_days": 90})["value"] == pytest.approx(0.5)


# --- the calibration and the choice ------------------------------------------------------------------------------


def test_the_choice_reads_the_improvement_not_the_hit_rate():
    def calibration(hit: float, chance: float) -> calibrate.Calibration:
        n = 20
        hits = np.zeros(n, dtype=bool)
        hits[:int(round(hit * n))] = True
        chances = np.zeros(n)
        chances[:int(round(chance * n))] = 1.0
        counts = calibrate.PairCounts(hits=hits, chance=chances)
        return calibrate.Calibration(configuration=CONFIGURATION, budget=1.0, grid=np.array([0.5]),
                                     counted=np.array([2]), cold_years=2.0, index=0, n_starts=n, at=(counts, counts))

    p, q = calibration(0.50, 0.40), calibration(0.45, 0.25)
    assert q.score > p.score                                              # Q's 20 points beat P's 10


def test_calibrate_sets_both_thresholds_on_the_controls_and_needs_pairs():
    lay = _three_pairs(a_alarms=["2023-02-10"], d_alarms=["2022-07-01"], g_alarms=["2022-08-01", "2022-09-01"])
    downstream = calibrate.parse_downstream({"strict": 1, "lenient": 2}, [1], [{"policy": "threshold"}],
                                            refractory=1)
    cal = calibrate.calibrate(lay, CONFIGURATION, downstream)
    assert cal.reachable and cal.lenient_index is not None and cal.lenient_threshold <= cal.threshold
    assert cal.counts.n_paired == 2
    record = cal.record()
    assert {"improvement_over_chance", "chance_reference", "hit_rate", "lenient"} <= set(record)
    unpaired = layout.Layout(**{**lay.__dict__, "pairs": None})
    with pytest.raises(ValueError, match="matched control"):
        calibrate.calibrate(unpaired, CONFIGURATION, downstream)


def test_two_budgets_parsed_and_checked():
    ok = calibrate.parse_downstream({"strict": 1, "lenient": 2}, [1], [{"policy": "threshold"}], refractory=1)
    assert ok.budgets == {"strict": 1.0, "lenient": 2.0}
    for bad in ({"strict": 2, "lenient": 1}, {"strict": 0, "lenient": 1}, {"false_alarms_per_person_year": 1}):
        with pytest.raises(ValueError):
            calibrate.parse_downstream(bad, [1], [{"policy": "threshold"}], refractory=1)


def test_the_valid_days_pairs_keep_both_sides_watched_on_half_the_hot_days():
    # 90 hot days; A valid on 50 of them, D on 40 (dropped); E and F on 45 each (kept, 45 = ceil(90 / 2)).
    # The case side alone keeps both starts (A's 50 and E's 45).
    lay = _layout({"A": ["2023-02-10"], "D": [], "E": ["2023-02-10"], "F": ["2023-02-11"]},
                  [("A", "hot", "2022-12-01", "2023-02-28", "2023-03-01", False),
                   ("E", "hot", "2022-12-01", "2023-02-28", "2023-03-01", False),
                   ("D", "cold", *ALL_COLD, None, True), ("F", "cold", *ALL_COLD, None, True)],
                  [(1, "A", "2023-03-01", ["D"]), (2, "E", "2023-03-01", ["F"])],
                  missing={"A": ("2022-12-01", "2023-01-09"),
                           "D": ("2022-12-01", "2023-01-19"),
                           "E": ("2022-12-01", "2023-01-14"), "F": ("2022-12-01", "2023-01-14")})
    table = measures.read(lay, _detector(lenient=None), subset="s", bootstrap_n=0, seed=0, alpha=0.05).rows
    kept = table.loc[table["stratum"] == measures.VALID_DAYS_PAIRS]
    assert _row(kept, "pairs_dropped", budget=1.0, stratum=measures.VALID_DAYS_PAIRS)["value"] == 1
    case_side = _row(kept, "case_side_starts", stratum=measures.VALID_DAYS_PAIRS)
    assert case_side["value"] == 2 and case_side["n"] == 2 and np.isnan(case_side["budget"])
    assert _row(kept, "hit_rate", budget=1.0, stratum=measures.VALID_DAYS_PAIRS)["value"] == 1.0                   # E
    assert _row(kept, "chance_reference", budget=1.0, stratum=measures.VALID_DAYS_PAIRS)["value"] == 1.0           # F
    assert _row(kept, "improvement_over_chance", budget=1.0, stratum=measures.VALID_DAYS_PAIRS)["value"] == 0.0
    # The whole set's improvement is A's pair (1) and E's (0): 0.5.
    assert _row(table, "improvement_over_chance", budget=1.0, stratum=None)["value"] == pytest.approx(0.5)


def _without_scores(lay_rows: pd.DataFrame, person: str, lo: str, hi: str) -> pd.DataFrame:
    """The rows less ``person``'s daily scores from ``lo`` to ``hi`` (both in), their ``burn_in`` rows kept: valid days
    this detector does not score (a burn-in window, a day with too few domains for *M*)."""
    dates = pd.to_datetime(lay_rows["date"])
    drop = ((lay_rows["participant_id"] == person) & (lay_rows["output"] == "daily.m1")
            & (dates >= pd.Timestamp(lo)) & (dates <= pd.Timestamp(hi)))
    return lay_rows.loc[~drop.to_numpy(dtype=bool)].reset_index(drop=True)


def test_the_valid_days_pairs_count_noon_valid_days_whatever_the_detector_scores():
    """The valid days are the round's burn_in rows, the same for every detector. D's detector scores none of
    the 60 days of 1 December to 29 January (its rows hold burn_in there, so they are valid days): the pair A-D is
    kept, as it would be under a detector scoring them all; read on the scored days, it would be dropped."""
    unit_rows = [("A", "hot", "2022-12-01", "2023-02-28", "2023-03-01", False), ("D", "cold", *ALL_COLD, None, True)]
    units = _units(unit_rows)
    scores = _without_scores(_scores({"A": ["2023-02-10"], "D": []}), "D", "2022-12-01", "2023-01-29")
    lay = layout.build(scores, units, None, people=["A", "D"])
    hot = units.loc[units["kind"] == "hot", ["participant_id", "start", "end", "anchor", "label_state", "task_set",
                                             "start_key"]]
    matched = profiles.match_episodes(hot, _sets([(1, "A", "2023-03-01", ["D"])]), labelling=LABELLING,
                                      subsets=pd.Series("task_select", index=["A", "D"]), selection=["task_select"],
                                      hot_pre=H, hot_post=0)
    lay = lay.with_pairs(matched, units)
    assert lay.series.valid[1, _col("2022-12-01"):_col("2023-01-29") + 1].all()
    assert np.isnan(lay.series.values["daily.m1"][1, _col("2022-12-01"):_col("2023-01-29") + 1]).all()
    table = measures.read(lay, _detector(lenient=None), subset="s", bootstrap_n=0, seed=0, alpha=0.05).rows
    assert _row(table, "pairs_dropped", budget=1.0, stratum=measures.VALID_DAYS_PAIRS)["value"] == 0
    assert _row(table, "hit_rate", budget=1.0, stratum=measures.VALID_DAYS_PAIRS)["n"] == 1
    assert _row(table, "case_side_starts", stratum=measures.VALID_DAYS_PAIRS)["value"] == 1


def test_the_layout_refuses_a_score_on_a_day_with_no_burn_in_row_and_carries_the_valid_days():
    """The burn_in guarantee (models.schema.BURN_IN_OUTPUT): a value on a day without a burn_in row is refused, rows
    with no burn_in at all included; the valid days ride through Layout.take; a series built by hand has none, and
    the valid-days rows say so."""
    unit_rows = [("A", "hot", "2022-12-01", "2023-02-28", "2023-03-01", False), ("D", "cold", *ALL_COLD, None, True)]
    units = _units(unit_rows)
    scores = _scores({"A": ["2023-02-10"], "D": []})
    lay = layout.build(scores, units, None, people=["A", "D"])
    assert lay.series.valid is not None and lay.series.valid.all()
    taken = lay.take(np.array([False, True]))
    np.testing.assert_array_equal(taken.series.valid, lay.series.valid[[1]])
    stray = scores.loc[~((scores["participant_id"] == "D") & (scores["output"] == "burn_in")
                         & (pd.to_datetime(scores["date"]) == pd.Timestamp("2022-12-25"))).to_numpy(dtype=bool)]
    with pytest.raises(ValueError, match=r"1 value\(s\) of daily.m1 on 1 person\(s\)' days with no burn_in row"):
        layout.build(stray, units, None, people=["A", "D"])
    with pytest.raises(ValueError, match="no burn_in row"):
        layout.build(scores.loc[scores["output"] != "burn_in"], units, None, people=["A", "D"])
    by_hand = layout.Layout(**{**lay.__dict__, "series": alarms.DaySeries(
        people=lay.series.people, first_day=lay.series.first_day, values=lay.series.values,
        restart=lay.series.restart)})
    table = measures.read(by_hand, _detector(lenient=None), subset="s", bootstrap_n=0, seed=0, alpha=0.05).rows
    assert _row(table, "case_side_starts", stratum=measures.VALID_DAYS_PAIRS)["note"] == measures.NO_VALID_DAYS_NOTE


def test_a_start_of_two_runs_is_one_start_through_the_layout_the_pairs_and_the_counts():
    # A 180-day window with two runs of hot days, 3 December 2022 to 9 January 2023 and
    # 1 February to 28 February 2023, both units sharing the start's key and anchor (its record, 1 March 2023).
    from riseup.models.novelty import experiment as novelty_experiment

    rows = [("A", "hot", "2022-12-03", "2023-01-09", "2023-03-01", False),
            ("A", "hot", "2023-02-01", "2023-02-28", "2023-03-01", False),
            ("D", "cold", *ALL_COLD, None, True)]
    units = _units(rows)
    lay = _layout({"A": ["2023-02-10"], "D": ["2023-01-20"]}, rows, [(1, "A", "2023-03-01", ["D"])])
    assert len(lay.starts) == 1 and lay.starts["n_hot"].tolist() == [38 + 28]
    assert len(lay.pairs) == 1                                         # the set's case found by person and anchor
    alarm = _alarm(lay)
    assert lay.in_alarm_on_hot(alarm).tolist() == [True]               # 10 February: in the second run
    # D's 20 January alarm falls between the runs: not a hot day, so no chance hit.
    assert lay.in_alarm_on_hot(alarm, rows=lay.pairs.control, items=lay.pairs.start).tolist() == [False]
    counts = novelty_experiment.counts(units)
    assert counts.set_index("task_set").loc["task_select", "n_starts"] == 1
    table = measures.read(lay, _detector(lenient=None), subset="s", bootstrap_n=0, seed=0, alpha=0.05).rows
    assert _row(table, "improvement_over_chance", budget=1.0)["value"] == 1.0


def _person_g(alarm_dates: list[str]) -> layout.Layout:
    """Person G, a control cold on 730 days from 1 January 2022, her detector scored every day."""
    dates = pd.date_range("2022-01-01", periods=730, freq="D")
    values = np.full(730, 0.3)
    values[[dates.get_loc(pd.Timestamp(d)) for d in alarm_dates]] = 0.95
    scores = pd.concat([pd.DataFrame({"participant_id": "G", "date": dates, "output": "daily.m1", "value": values}),
                        pd.DataFrame({"participant_id": "G", "date": dates, "output": "burn_in", "value": 0.0})],
                       ignore_index=True)
    units = _units([("G", "cold", "2022-01-01", "2023-12-31", None, True)])
    return layout.build(scores, units, None, people=["G"])


def _injection() -> pd.DataFrame:
    day = pd.Timestamp("2022-06-01")
    return pd.DataFrame({"participant_id": ["G"], "kind": ["injection"], "event_start": [day], "event_end": [day],
                         "window_start": [day], "window_end": [pd.Timestamp("2022-06-12")]})


def test_the_alarms_around_other_events_of_person_g():
    # One false alarm inside the 12-day window, 1 to 12 June (9 June), one outside (1 October): 30 against 0.51 a
    # person-year, over 12 and 730 - 12 = 718 cold days.
    lay = _person_g(["2022-06-09", "2022-10-01"])
    table = measures.around_events(lay, _detector(lenient=None), _injection(), subset="s", bootstrap_n=0, seed=0,
                                   alpha=0.05)
    inside = _row(table, "false_alarms_per_person_year", stratum="kind=injection;inside", budget=1.0)["value"]
    outside = _row(table, "false_alarms_per_person_year", stratum="kind=injection;outside", budget=1.0)["value"]
    assert inside == pytest.approx(1 / (12 / 365.25)) and outside == pytest.approx(1 / (718 / 365.25))
    assert _row(table, "rate_ratio", stratum="kind=injection", budget=1.0)["value"] == pytest.approx(
        inside / outside)
    assert _row(table, "false_alarms_in_excess", stratum="kind=injection", budget=1.0)["value"] == pytest.approx(
        1 - outside * 12 / 365.25, abs=1e-3)
    share = _row(table, "share_in_alarm", stratum="kind=injection;offset=8", budget=1.0)
    assert share["value"] == 1.0 and share["n"] == 1
    # A run from 31 May to 2 June is dated 31 May: outside the window.
    lay = _person_g(["2022-05-31", "2022-06-01", "2022-06-02"])
    table = measures.around_events(lay, _detector(lenient=None), _injection(), subset="s", bootstrap_n=0, seed=0,
                                   alpha=0.05)
    assert _row(table, "false_alarms_per_person_year", stratum="kind=injection;inside", budget=1.0)["value"] == 0


def test_the_random_alarm_check_reads_the_hot_days_at_the_quiet_period_and_the_poisson_form_beside():
    """With D's one false alarm in 400 cold days, λ = 365.25/400, A's 45 hot days at R = 90 give
    λd/365.25 = 45/400, whether her calendar window is 90 days or 180 (the hot days decide); at R = 30 they outlast the
    quiet period and give the renewal share, 0.11175 (μ = 0.0025 / 0.925); the Poisson figure 1 - exp(-45/400) stands
    beside it in every case. The curve reads the same at the detector's threshold."""
    expected_poisson = -np.expm1(-45 / 400)
    for hot_pre, refractory, expected in ((H, 90, 45 / 400), (180, 90, 45 / 400), (H, 30, 0.11175)):
        lay = _person_a_and_d(["2022-07-01"], ["2022-07-01"])
        lay = dataclasses.replace(lay, starts=lay.starts.assign(
            lo=lay.starts["anchor_col"] - hot_pre, hi=lay.starts["anchor_col"] - 1))
        det = _detector(lenient=None, refractory=refractory)
        table = measures.read(lay, det, subset="s", bootstrap_n=0, seed=0, alpha=0.05).rows
        quiet = _row(table, "chance_random", budget=1.0)
        poisson = _row(table, "chance_random_poisson", budget=1.0)
        assert quiet["value"] == pytest.approx(expected, abs=1e-5) and pd.isna(quiet["note"])
        assert poisson["value"] == pytest.approx(expected_poisson) and pd.isna(poisson["note"])
        curve = measures.curve(lay, det, subset="s")
        assert curve["chance_random"].iloc[0] == pytest.approx(expected, abs=1e-5)
        assert curve["chance_random_poisson"].iloc[0] == pytest.approx(expected_poisson)
    assert list(curve.columns) == measures.CURVE_COLUMNS


def test_the_random_alarm_check_counts_the_starts_whose_hot_days_fall_in_more_than_one_run():
    """A's hot days are two runs (1-20 December and 10 January to 28 February), E's one run of 90 days.
    Both get the share of their d hot days as consecutive days; the row's note names the one split start
    (measures.SPLIT_HOT_DAYS_NOTE); a reading whose starts are all one run has no note."""
    split = _layout({"A": [], "E": [], "D": ["2022-07-01"]},
                    [("A", "hot", "2022-12-01", "2022-12-20", "2023-03-01", False),
                     ("A", "hot", "2023-01-10", "2023-02-28", "2023-03-01", False),
                     ("A", "cold", "2022-06-01", "2022-11-30", None, False),
                     ("E", "hot", "2022-12-01", "2023-02-28", "2023-03-01", False),
                     ("D", "cold", *ALL_COLD, None, True)],
                    [(1, "A", "2023-03-01", ["D"]), (2, "E", "2023-03-01", ["D"])])
    assert split.hot.one_run().tolist() == [False, True] and split.hot.counts.tolist() == [70, 90]
    det = _detector(lenient=None, refractory=90)
    row = _row(measures.read(split, det, subset="s", bootstrap_n=0, seed=0, alpha=0.05).rows, "chance_random",
               budget=1.0)
    assert row["note"] == measures.SPLIT_HOT_DAYS_NOTE.format(n=1)
    assert row["note"] == ("starts whose hot days fall in more than one run, each given the share of its d hot days as "
                           "consecutive days: 1")
    assert row["value"] == pytest.approx(episodes.chance_random([70, 90], [365.25 / 400] * 2, quiet_period=90))
    one = _person_a_and_d(["2022-07-01"], ["2022-07-01"])
    row = _row(measures.read(one, det, subset="s", bootstrap_n=0, seed=0, alpha=0.05).rows, "chance_random",
               budget=1.0)
    assert pd.isna(row["note"])


def test_the_random_alarm_check_has_no_number_at_a_rate_the_quiet_period_cannot_reach():
    """D alarms every 90 days from the first, keeping R = 90: five false alarms in her 400 cold days, λ = 4.57 a
    person-year, above 365.25 / 90 = 4.06, which the edges of a finite run of cold days allow. The check is refused
    there: no number, the one note (measures.QUIET_PERIOD_RATE_NOTE), in the measures and the curve (which has no
    note); the Poisson figure stands. Any other refusal of the check is a fault, and propagates."""
    d_alarms = [str((DAY0 + pd.Timedelta(90 * k, "D")).date()) for k in range(5)]
    lay = _person_a_and_d(["2022-07-01"], d_alarms)
    det = _detector(lenient=None, refractory=90)
    table = measures.read(lay, det, subset="s", bootstrap_n=0, seed=0, alpha=0.05).rows
    assert _row(table, "false_alarms_per_person_year", population="controls", budget=1.0)["value"] == pytest.approx(
        5 * 365.25 / 400)
    quiet = _row(table, "chance_random", budget=1.0)
    assert np.isnan(quiet["value"]) and quiet["note"] == measures.QUIET_PERIOD_RATE_NOTE
    assert _row(table, "chance_random_poisson", budget=1.0)["value"] == pytest.approx(-np.expm1(-45 * 5 / 400))
    curve = measures.curve(lay, det, subset="s")
    assert np.isnan(curve["chance_random"].iloc[0]) and np.isfinite(curve["chance_random_poisson"].iloc[0])
    assert "note" not in curve.columns
    with pytest.raises(ValueError, match="non-negative"):                       # not caught: a fault, not a reading
        measures._chance_random(np.array([90]), -1.0, 90)
