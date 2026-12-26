"""``analysis.novelty.alarms``: the alarm policies on stored scores."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from riseup.analysis.novelty import alarms


def _series(values: dict[str, list[float]], restart: list[bool] | None = None) -> alarms.DaySeries:
    n = len(next(iter(values.values())))
    return alarms.DaySeries(people=pd.Index(["p"]), first_day=np.array([0]),
                            values={k: np.array([v], dtype="float64") for k, v in values.items()},
                            restart=np.array([restart or [False] * n]))


def _days(series, policy, threshold, quiet_period=1, m=1):
    return list(np.flatnonzero(alarms.alarm_days(series, policy, m, threshold, quiet_period=quiet_period)[0]))


def test_cusum_and_ewma_fire_after_a_step_shift_and_not_before():
    z = [0.0] * 30 + [1.5] * 30
    series = _series({"z.m1": z})
    cusum = alarms.parse_policy({"policy": "cusum", "reference": 0.5})
    ewma = alarms.parse_policy({"policy": "ewma", "lambda": 0.1})
    first_cusum = _days(series, cusum, 3.0, quiet_period=100)[0]
    first_ewma = _days(series, ewma, 0.8, quiet_period=100)[0]
    assert 30 <= first_cusum <= 33 and 30 <= first_ewma < 60
    # C accumulates 1.0 a day after the shift: it reaches 3 on the third shifted day.
    assert first_cusum == 32


def test_the_threshold_policy_reads_the_daily_score():
    series = _series({"daily.m1": [0.2, 0.99, 0.3, np.nan, 0.995]})
    assert _days(series, alarms.parse_policy({"policy": "threshold"}), 0.99) == [1, 4]


def test_k_of_n_counts_calendar_days_an_unscored_day_not_anomalous():
    # Days 0 and 2 high, day 1 unscored: 2 of the last 3 calendar days on day 2.
    series = _series({"daily.m1": [0.99, np.nan, 0.99, 0.1, 0.1, 0.99, 0.1, 0.1, 0.99]})
    two_of_three = alarms.parse_policy({"policy": "k_of_n", "k": 2, "n": 3})
    assert _days(series, two_of_three, 0.9) == [2]
    # Day 5 and day 8 are three days apart: never two within three calendar days.
    two_of_five = alarms.parse_policy({"policy": "k_of_n", "k": 2, "n": 5})
    assert _days(series, two_of_five, 0.9) == [2, 8]   # after day 2's alarm the window restarts empty


def test_k_of_n_never_alarms_on_an_unscored_day_when_the_hold_off_ends():
    # Day 1's alarm holds off until day 8; days 6 and 7 are over the threshold, so on day 8 two of the last three
    # calendar days are, but day 8 has no score: nothing to judge, so no alarm falls there (nor on day 9, 1 of 3).
    series = _series({"daily.m1": [1, 1, 0, 0, 0, 0, 1, 1, np.nan, 0, 0]})
    two_of_three = alarms.parse_policy({"policy": "k_of_n", "k": 2, "n": 3})
    assert _days(series, two_of_three, 0.5, quiet_period=7) == [1]
    unscored = np.isnan(series.values["daily.m1"])
    run = alarms.run_policy(series, two_of_three, 1, np.array([0.5]), quiet_period=7, count_mask=unscored)
    assert run.counted[0, 0] == 0 and run.n_alarms[0, 0] == 1


@pytest.mark.parametrize("spec", [{"policy": "threshold"}, {"policy": "k_of_n", "k": 2, "n": 3},
                                  {"policy": "k_of_n", "k": 3, "n": 5}, {"policy": "cusum", "reference": 0.5},
                                  {"policy": "ewma", "lambda": 0.1}])
def test_every_policy_alarms_only_on_a_scored_day(spec):
    # The readings' floors draw their alarms from the scored windows: an alarm elsewhere none could produce.
    rng = np.random.default_rng(11)
    policy = alarms.parse_policy(spec)
    values = rng.normal(1.0, 1.0, 400) if policy.reads_z else rng.uniform(0, 1, 400)
    values[rng.random(400) < 0.3] = np.nan
    series = _series({policy.statistic(1): list(values)}, list(rng.random(400) < 0.02))
    fired_somewhere = False
    for threshold in (0.3, 0.6, 1.5, 3.0):
        for quiet_period in (1, 7, 56):
            fired = alarms.alarm_days(series, policy, 1, threshold, quiet_period=quiet_period)[0]
            fired_somewhere |= bool(fired.any())
            assert not (fired & np.isnan(values)).any()
    assert fired_somewhere


def test_the_quiet_period_holds_and_the_statistic_restarts_after_an_alarm():
    z = [2.0] * 20
    series = _series({"z.m1": z})
    cusum = alarms.parse_policy({"policy": "cusum", "reference": 0.5})
    # C gains 1.5 a day: 3.0 on day 1; restarted at 0, it reaches 3.0 again two days later, held off until day 1 + 7.
    assert _days(series, cusum, 3.0, quiet_period=7) == [1, 8, 15]
    threshold = alarms.parse_policy({"policy": "threshold"})
    assert _days(_series({"daily.m1": [1.0] * 20}), threshold, 0.5, quiet_period=7) == [0, 7, 14]


def test_a_scorer_reset_restarts_the_statistic():
    z = [1.0] * 6 + [1.0] * 6
    restart = [False] * 6 + [True] + [False] * 5
    series = _series({"z.m1": z}, restart)
    cusum = alarms.parse_policy({"policy": "cusum", "reference": 0.5})
    free = alarms.free_statistic(series, cusum, 1)[0]
    assert list(free[:6]) == [0.5, 1.0, 1.5, 2.0, 2.5, 3.0] and free[6] == 0.5


def test_an_unscored_day_carries_the_statistic_over():
    series = _series({"z.m1": [1.0, np.nan, 1.0]})
    free = alarms.free_statistic(series, alarms.parse_policy({"policy": "cusum", "reference": 0.5}), 1)[0]
    assert free[0] == 0.5 and np.isnan(free[1]) and free[2] == 1.0


def test_run_policy_counts_masked_alarms_and_first_alarms_in_windows_for_every_threshold():
    series = _series({"daily.m1": [0.1, 0.5, 0.95, 0.2, 0.99]})
    policy = alarms.parse_policy({"policy": "threshold"})
    run = alarms.run_policy(series, policy, 1, np.array([0.4, 0.9, 0.97]), quiet_period=1,
                            count_mask=np.array([[True, True, False, True, True]]), windows=[(0, 2, 4)])
    assert run.counted[0].tolist() == [2, 1, 1]          # days 1 and 4 / day 4 / day 4
    assert run.n_alarms[0].tolist() == [3, 2, 1]
    assert run.first[0].tolist() == [2, 2, 4] and run.n_in[0].tolist() == [2, 2, 1]
    # One threshold through run_policy and through alarm_days: the same stepping.
    assert _days(series, policy, 0.9) == [2, 4]


@pytest.mark.parametrize("value, message", [
    ({"policy": "median"}, "one of"), ({"policy": "k_of_n", "k": 4, "n": 3}, "k <= n"),
    ({"policy": "cusum"}, "exactly"), ({"policy": "ewma", "lambda": 0}, "lambda"),
])
def test_a_policy_off_its_form_is_refused(value, message):
    with pytest.raises(ValueError, match=message):
        alarms.parse_policy(value)


def test_day_series_lays_out_each_persons_own_calendar():
    scores = pd.DataFrame({
        "participant_id": ["a", "a", "a", "a", "b"],
        "date": pd.to_datetime(["2022-01-01", "2022-01-03", "2022-01-02", "2022-01-02", "2022-02-01"]),
        "output": ["daily.m1", "daily.m1", "burn_in", "frozen", "daily.m1"],
        "value": [0.1, 0.3, 1.0, 0.0, 0.7]})
    series = alarms.day_series(scores, ["daily.m1"])
    assert list(series.people) == ["a", "b"] and series.n_days == 3
    a = series.values["daily.m1"][0]
    assert a[0] == 0.1 and np.isnan(a[1]) and a[2] == 0.3 and series.restart[0].tolist() == [False, True, False]
    assert series.values["daily.m1"][1][0] == 0.7 and np.isnan(series.values["daily.m1"][1][1:]).all()


@pytest.mark.parametrize("spec", [{"policy": "threshold"}, {"policy": "k_of_n", "k": 2, "n": 5},
                                  {"policy": "cusum", "reference": 0.5}, {"policy": "ewma", "lambda": 0.1}])
def test_many_people_of_different_lengths_step_as_each_alone(spec, monkeypatch):
    # People ordered longest first and stepped in blocks: the same alarms as one person at a time.
    rng = np.random.default_rng(3)
    lengths = [40, 7, 0, 25, 40, 13]
    policy = alarms.parse_policy(spec)
    name = policy.statistic(1)
    grid = np.full((len(lengths), 40), np.nan)
    restart = np.zeros(grid.shape, dtype=bool)
    for i, n in enumerate(lengths):
        grid[i, :n] = rng.normal(0.8, 1.0, n) if policy.reads_z else rng.uniform(0, 1, n)
        grid[i, rng.random(40) < 0.15] = np.nan
        restart[i, :n] = rng.random(n) < 0.05
    many = alarms.DaySeries(people=pd.Index([f"p{i}" for i in range(len(lengths))]),
                            first_day=np.zeros(len(lengths), dtype="int64"), values={name: grid}, restart=restart)
    thresholds = np.array([0.5, 0.8, 1.5, 2.5])
    monkeypatch.setattr(alarms, "MAX_CELLS", 7)   # one person a block (its four thresholds), then thresholds alone
    monkeypatch.setattr(alarms, "BLOCK_PEOPLE", 4)
    run = alarms.run_policy(many, policy, 1, thresholds, quiet_period=3, count_mask=np.ones(grid.shape, dtype=bool),
                            windows=[(0, 5, 20), (3, 0, 39), (2, 0, 10)])
    for i in range(len(lengths)):
        alone = alarms.DaySeries(people=pd.Index(["x"]), first_day=np.zeros(1, dtype="int64"),
                                 values={name: grid[i:i + 1]}, restart=restart[i:i + 1])
        for k, threshold in enumerate(thresholds):
            days = alarms.alarm_days(alone, policy, 1, threshold, quiet_period=3)[0]
            assert run.n_alarms[i, k] == days.sum() == run.counted[i, k]
            assert (alarms.alarm_days(many, policy, 1, threshold, quiet_period=3)[i] == days).all()
            for w, (row, lo, hi) in enumerate([(0, 5, 20), (3, 0, 39), (2, 0, 10)]):
                if row == i:
                    inside = np.flatnonzero(days[lo:hi + 1])
                    assert run.first[w, k] == (lo + inside[0] if inside.size else -1)
                    assert run.n_in[w, k] == inside.size
