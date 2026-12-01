"""``windowing/features/day.py``: a streamed day's features.

Every feature computed by hand on a built window and compared; the wear rule's guard reads no later
data; the cap and the wear rule are the ones ``classical`` and ``tables/daily`` define.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing.tables import daily
from riseup.preprocessing.windowing import classical
from riseup.preprocessing.windowing.features import day
from tests.preprocessing.windowing.test_stream import _epochs, _nights, _windows


def test_the_features_equal_a_hand_computation():
    """The window dated 2 March (noon 1 March to noon 2 March): hours 0-11 are 12:00-23:00 on 1 March."""
    steps = [0.0] * 12 + [float(i) for i in range(12, 36)] + [0.0] * 12
    steps[12 + 3] = 20000.0                    # 15:00 on 1 March: above the bound, nulled
    hr = [80.0] * 48
    for h in range(23, 31):                    # 23:00 on 1 March to 06:00 on 2 March asleep: hr 50 + h - 23
        hr[h] = 50.0 + (h - 23)
    epochs = _epochs("2022-03-01 00:00", 48, steps=steps, hr=hr)
    nights = _nights([("2022-03-01", "2022-03-01 23:30", "2022-03-02 06:30", 400, 20, True)])
    days = _windows(epochs, nights)
    f = day.day_features(days, max_signal_value=15000, hourly_wear_rule="flag").iloc[1]
    window = np.array(steps[12:36])
    window[3] = np.nan                         # nulled by the bound
    assert f["steps_total"] == np.nansum(window)
    assert f["worn_hours"] == 24
    # The sleep 23:30-06:30 overlaps window hours 11 (23:00) to 18 (06:00): eight hours.
    asleep = np.zeros(24, dtype=bool)
    asleep[11:19] = True
    wh = np.array(hr[12:36])
    assert f["hr_waking_mean"] == pytest.approx(wh[~asleep].mean())
    assert f["hr_sleep_min"] == wh[asleep].min()
    assert f["peak_activity_hour"] == 23.0     # steps rise through the window; its last hour has the most
    # The least active 5-hour run of worn hours with a count each: hours 4-8 (hour 3 is null).
    assert f["l5_start"] == 4.0
    assert (f["TST"], f["WASO"]) == (400.0, 20.0)
    assert (f["sleep_onset"], f["wake_time"], f["midpoint"]) == (11.5, 18.5, 15.0)


def test_waking_heart_rate_needs_a_main_sleep():
    f = day.day_features(_windows(_epochs("2022-03-01 00:00", 48)), max_signal_value=None, hourly_wear_rule="flag")
    assert f["hr_waking_mean"].isna().all() and f["hr_sleep_min"].isna().all()


def test_the_wear_rules_guard_reads_no_later_data():
    """flag_or_signal rescues a stepping hour only once a determined wear_flag has been seen up to the window: a
    device first reporting wear later must not change an earlier window."""
    undetermined = [None] * 48
    later = [None] * 48 + [True] * 24
    steps = [10.0] * 72
    alone = day.day_features(_windows(_epochs("2022-03-01 00:00", 48, steps=steps[:48], wear=undetermined)),
                             max_signal_value=None, hourly_wear_rule="flag_or_signal")
    with_later = day.day_features(_windows(_epochs("2022-03-01 00:00", 72, steps=steps, wear=later)),
                                  max_signal_value=None, hourly_wear_rule="flag_or_signal")
    pd.testing.assert_frame_equal(alone.iloc[:2], with_later.iloc[:2])
    assert alone["steps_total"].isna().all()              # nothing determined yet: no hour counts worn
    assert with_later["steps_total"].iloc[3] == 12 * 10.0  # once determined, the stepping hours count


def test_the_guard_once_determined_rescues_a_stepping_undetermined_hour():
    wear = [True] * 24 + [None] * 24
    f = day.day_features(_windows(_epochs("2022-03-01 00:00", 48, wear=wear)), max_signal_value=None,
                         hourly_wear_rule="flag_or_signal")
    flag = day.day_features(_windows(_epochs("2022-03-01 00:00", 48, wear=wear)), max_signal_value=None,
                            hourly_wear_rule="flag")
    assert f["steps_total"].iloc[1] == 24 * 100.0 and flag["steps_total"].iloc[1] == 12 * 100.0


def test_effective_wear_is_the_hourly_summarys_rule():
    """The public array form gives what the whole-record rule always gave (nullable OR, the guard)."""
    wear = np.array([1.0, 0.0, np.nan, np.nan])
    steps = np.array([0.0, 5.0, 5.0, 0.0])
    assert np.array_equal(daily.effective_wear(wear, steps, "flag_or_signal", determined=True),
                          np.array([1.0, 1.0, 1.0, np.nan]), equal_nan=True)
    assert np.array_equal(daily.effective_wear(wear, steps, "flag_or_signal", determined=False), wear, equal_nan=True)
    assert np.array_equal(daily.effective_wear(wear, steps, "flag", determined=True), wear, equal_nan=True)


def test_the_bound_is_the_sweeps():
    assert list(classical.implausible(np.array([1.0, 15000.0, 15001.0, np.nan]), 15000.0)) == [False, False, True,
                                                                                                False]
    assert not classical.implausible(np.array([1e9]), None).any()


def test_a_circular_feature_is_declared():
    assert day.CIRCULAR == {"peak_activity_hour": 24.0} and set(day.CIRCULAR) <= set(day.FEATURES)


def test_an_unknown_wear_rule_is_refused():
    with pytest.raises(ValueError, match="hourly_wear_rule"):
        day.day_features(_windows(_epochs("2022-03-01", 24)), max_signal_value=None, hourly_wear_rule="signal")


# --- the extra features --------------------------------------------------------------------------------------------------


def test_the_default_frame_is_the_first_lists_and_the_extras_come_only_when_asked():
    days = _windows(_epochs("2022-03-01 00:00", 72), _nights([("2022-03-01", "2022-03-01 23:30",
                                                              "2022-03-02 06:30", 400, 20, True)]))
    default = day.day_features(days, max_signal_value=15000, hourly_wear_rule="flag")
    assert list(default.columns) == list(day.FEATURES)
    every = day.day_features(days, max_signal_value=15000, hourly_wear_rule="flag", features=day.ALL_FEATURES)
    assert list(every.columns) == list(day.ALL_FEATURES) == list(day.FEATURES + day.EXTRA_FEATURES)
    pd.testing.assert_frame_equal(every[list(day.FEATURES)], default)    # the first list's values are unchanged
    some = day.day_features(days, max_signal_value=15000, hourly_wear_rule="flag",
                            features=["hr_sleep_rest", "steps_total"])
    assert list(some.columns) == ["steps_total", "hr_sleep_rest"]         # ALL_FEATURES' order, whatever was given
    for bad in (["steps_total", "steps_total"], ["hr_resting"]):
        with pytest.raises(ValueError, match="features are distinct names"):
            day.day_features(days, max_signal_value=15000, hourly_wear_rule="flag", features=bad)
    assert not set(day.EXTRA_FEATURES) & set(day.CIRCULAR)


def test_hr_sleep_rest_equals_a_hand_computation():
    """The window dated 2 March; the sleep 23:30-06:30 overlaps window hours 11-18 (23:00 to 06:00). Of those, the
    hours whose step count is exactly 0 and whose heart rate is present count: 11 and 12 (steps 0), not 13 (5
    steps), not 14 (20,000 steps, nulled by the bound: a missing count is not 0), not 15 (no count), 16 and 17
    (0), not 18 (0 steps, no heart rate)."""
    steps = [100.0] * 48
    hr = [80.0] * 48
    window = {11: (0.0, 52.0), 12: (0.0, 54.0), 13: (5.0, 40.0), 14: (20000.0, 41.0), 15: (np.nan, 42.0),
              16: (0.0, 56.0), 17: (0.0, 60.0), 18: (0.0, np.nan)}
    for k, (s, h) in window.items():
        steps[12 + k], hr[12 + k] = s, h
    nights = _nights([("2022-03-01", "2022-03-01 23:30", "2022-03-02 06:30", 400, 20, True)])
    days = _windows(_epochs("2022-03-01 00:00", 48, steps=steps, hr=hr), nights)
    f = day.day_features(days, max_signal_value=15000, hourly_wear_rule="flag", features=day.ALL_FEATURES)
    assert f["hr_sleep_rest"].iloc[1] == pytest.approx((52.0 + 54.0 + 56.0 + 60.0) / 4)
    assert f["hr_sleep_min"].iloc[1] == 40.0                  # the first list's minimum reads every asleep hour
    assert np.isnan(f["hr_sleep_rest"].iloc[0])               # the window dated 1 March has no main sleep
    still = list(steps)
    for k in (11, 12, 16, 17):
        still[12 + k] = 1.0                                   # no asleep hour at zero steps: missing
    g = day.day_features(_windows(_epochs("2022-03-01 00:00", 48, steps=still, hr=hr), nights),
                         max_signal_value=15000, hourly_wear_rule="flag", features=["hr_sleep_rest"])
    assert np.isnan(g["hr_sleep_rest"].iloc[1])


def _activity_person(n_days: int, *, slope_from: int, late_slope: float, sleepless: tuple[int, ...] = ()):
    """``n_days`` of hourly epochs from midnight of 1 March, every hour worn, a night 23:30-06:30 before each date
    but those in ``sleepless`` (days since 1 March), and a waking heart rate exactly ``60 + β · log1p(steps)``:
    β = 2 before day ``slope_from`` and ``late_slope`` from it on. Steps cycle through 0-399 so log1p(steps) varies."""
    hours = n_days * 24
    stamps = pd.date_range("2022-03-01 00:00", periods=hours, freq="h")
    steps = (np.arange(hours) * 37 % 400).astype(float)
    beta = np.where(np.arange(hours) // 24 >= slope_from, late_slope, 2.0)
    hr = 60.0 + beta * np.log1p(steps)
    epochs = _epochs("2022-03-01 00:00", hours, steps=steps, hr=hr)
    nights = [(str((d - pd.Timedelta(1, "D")).date()), f"{(d - pd.Timedelta(1, 'D')).date()} 23:30",
               f"{d.date()} 06:30", 400, 20, True)
              for i, d in enumerate(pd.date_range("2022-03-01", periods=n_days, freq="D")) if i not in sleepless]
    return epochs, _nights(nights), stamps


def _waking_hours(days, i: int) -> np.ndarray:
    """Window ``i``'s waking hours, as hr_waking_mean reads them: worn, overlapping no part of its main sleep."""
    onset, wake = days.sleep["onset_h"].iloc[i], days.sleep["wake_h"].iloc[i]
    k = np.arange(24)
    return ~((onset < k + 1) & (wake > k))


def test_hr_activity_adj_freezes_the_persons_slope_once_a_week_of_earlier_hours_holds_it():
    """Every window with a main sleep has 16 waking hours (the sleep 23:30-06:30 overlaps window hours 11-18). The
    window dated 1 March holds the 12 hours from midnight to noon, 7 of them asleep (00:00-06:00), so 5 waking. The
    earlier windows first hold 168 hours at the window dated 13 March (5 + 11 x 16 = 181; at 12 March, 165). β is
    the slope over them, exactly 2, and stays 2 although the heart rate's slope is 5 from 20 March: from the window
    dated 21 March each value is the mean of 60 + (5 - 2) log1p(steps) over its waking hours. Before 13 March:
    missing."""
    epochs, nights, _ = _activity_person(30, slope_from=19, late_slope=5.0)
    days = _windows(epochs, nights)
    f = day.day_features(days, max_signal_value=15000, hourly_wear_rule="flag", features=day.ALL_FEATURES)
    dates = list(days.dates)
    first = dates.index(pd.Timestamp("2022-03-13"))
    assert f["hr_activity_adj"].iloc[:first].isna().all()
    assert f["hr_activity_adj"].iloc[first:dates.index(pd.Timestamp("2022-03-20"))].to_numpy() == pytest.approx(60.0)
    for i in range(dates.index(pd.Timestamp("2022-03-21")), len(dates) - 1):
        waking = _waking_hours(days, i)
        x = np.log1p(days.steps[i][waking])
        assert f["hr_activity_adj"].iloc[i] == pytest.approx(np.mean(60.0 + 3.0 * x)), dates[i]
    # One window fewer of history before 13 March (no main sleep on 5 March: no waking hours that window): the
    # earlier windows reach 168 hours one window later.
    epochs, nights, _ = _activity_person(30, slope_from=19, late_slope=5.0, sleepless=(4,))
    days = _windows(epochs, nights)
    g = day.day_features(days, max_signal_value=15000, hourly_wear_rule="flag", features=["hr_activity_adj"])
    assert np.isnan(g["hr_activity_adj"].iloc[first]) and g["hr_activity_adj"].iloc[first + 1] == pytest.approx(60.0)
    assert np.isnan(g["hr_activity_adj"].iloc[list(days.dates).index(pd.Timestamp("2022-03-05"))])


def test_hr_activity_adj_waits_for_activity_that_varies():
    """No variance in log1p(steps) among the earlier hours: no slope, so no value, however many hours."""
    epochs, nights, _ = _activity_person(20, slope_from=99, late_slope=2.0)
    epochs["steps"] = 0.0
    f = day.day_features(_windows(epochs, nights), max_signal_value=15000, hourly_wear_rule="flag",
                         features=["hr_activity_adj"])
    assert f["hr_activity_adj"].isna().all()


@pytest.mark.parametrize("rule", ["flag", "flag_or_signal"])
def test_no_feature_reads_a_later_window(rule):
    """At the feature level and for every feature of ALL_FEATURES: changing every epoch and night after
    the window dated D changes no feature dated D or earlier."""
    rng = np.random.default_rng(3)
    epochs, nights, _ = _activity_person(40, slope_from=99, late_slope=2.0)
    epochs["hr_avg"] = epochs["hr_avg"] + rng.normal(0, 3, len(epochs))
    epochs.loc[epochs["timestamp"].dt.hour.isin([1, 2, 3]), "steps"] = 0.0
    cut = pd.Timestamp("2022-03-25 12:00")                    # the end of the window dated 25 March
    later = epochs["timestamp"] >= cut
    other = epochs.copy()
    other.loc[later, "steps"] = rng.poisson(900, int(later.sum())).astype(float)
    other.loc[later, "hr_avg"] = rng.normal(95, 9, int(later.sum()))
    other.loc[later, "wear_flag"] = pd.array(rng.random(int(later.sum())) < 0.7, dtype="boolean")
    other_nights = nights.copy()
    moved = other_nights["wake_time"] >= cut
    other_nights.loc[moved, "wake_time"] = other_nights.loc[moved, "wake_time"] + pd.Timedelta(90, "min")
    a = day.day_features(_windows(epochs, nights), max_signal_value=15000, hourly_wear_rule=rule,
                         features=day.ALL_FEATURES)
    b = day.day_features(_windows(other, other_nights), max_signal_value=15000, hourly_wear_rule=rule,
                         features=day.ALL_FEATURES)
    upto = (_windows(epochs, nights).dates <= pd.Timestamp("2022-03-25"))
    pd.testing.assert_frame_equal(a.loc[upto], b.loc[upto])
    assert a["hr_activity_adj"].loc[upto].notna().any()       # the slope was formed before the cut, and read
    assert not a.loc[~upto].equals(b.loc[~upto])              # the later windows did move
