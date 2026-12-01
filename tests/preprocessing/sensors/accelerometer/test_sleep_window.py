"""Tests for riseup.preprocessing.sensors.accelerometer.sleep_window.

Monkeypatched-skdh tests check day_window wiring (GetDayWindowIndices and
Sleep must receive matching (base, period)), the internal_wear_*_thresh=0.0
defaults (and that sleep_kwargs can override them), wear-bool-to-bouts
conversion, and nightly/minute_sleep table shaping -- including the Gotcha D
join between sleep_aux's 0-indexed "day n" and the main results dict's
1-indexed "Day N" for a mix of detected-TSO and no-TSO nights (fast,
deterministic). One real-skdh smoke test runs actual GetDayWindowIndices/
Sleep on a synthetic fixture engineered to trigger TSO detection. The
real-recording test kept apart from this file guards against the return of
the internal-wear-gate bug. Three tests hold the one deprecation notice
detect_sleep silences: skdh's day windowing still raises it, nothing else is
silenced, and sleep detection and staging raise no notice at all.
"""

import re
import warnings

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing.sensors.accelerometer import sleep_window


class _FakeGetDayWindowIndices:
    last_init_kwargs: dict = {}

    def __init__(self, bases, periods):
        _FakeGetDayWindowIndices.last_init_kwargs = {"bases": bases, "periods": periods}
        self._bases = bases
        self._periods = periods

    def predict(self, *, time, fs=None):
        key = (self._bases[0], self._periods[0])
        return {"day_ends": {key: np.array([[0, len(time) - 1]])}}


class _FakeSleep:
    last_init_kwargs: dict = {}
    last_predict_kwargs: dict = {}

    def __init__(self, **kwargs):
        _FakeSleep.last_init_kwargs = kwargs
        self.sleep_aux = None

    def predict(self, **kwargs):
        _FakeSleep.last_predict_kwargs = kwargs
        # Day 2 has a detected TSO; days 1 and 3 do not (NaN, no sleep_aux entry) --
        # matches skdh's real behavior (sleep_aux only stores TSO-found nights).
        self.sleep_aux = {
            "start time": [pd.Timestamp("2026-01-02 12:00:00")],
            "day n": [1],  # 0-indexed -> nightly's "Day N" 2
            "rest predictions": [np.array([0, 0, 1, 1, 0])],
            "tso indices": [(1, 4)],
        }
        return {
            "Day N": [1, 2, 3],
            "Date": ["2026-01-01", "2026-01-02", "2026-01-03"],
            "Total Minutes": [1440.0, 1440.0, 1440.0],
            "Wear Minutes": [1000.0, 1200.0, 900.0],
            "TSO Start Timestamp": [np.nan, 1767355260.0, np.nan],
            "TSO Start": [np.nan, "2026-01-02 12:01:00.000000", np.nan],
            "TSO Duration": [np.nan, 3.0, np.nan],
            "total sleep time": [np.nan, 2.0, np.nan],
        }


@pytest.fixture
def fake_skdh(monkeypatch):
    monkeypatch.setattr(sleep_window, "GetDayWindowIndices", _FakeGetDayWindowIndices)
    monkeypatch.setattr(sleep_window, "Sleep", _FakeSleep)


# --- day_window wiring -------------------------------------------------


def test_day_window_passed_matching_to_both_gdwi_and_sleep(fake_skdh):
    time = pd.date_range("2026-01-01", periods=10, freq="1s")
    accel = np.tile([0.0, 0.0, 1.0], (10, 1))
    wear = np.ones(10, dtype=bool)

    sleep_window.detect_sleep(time, accel, wear, day_window=(0, 24))

    assert _FakeGetDayWindowIndices.last_init_kwargs == {"bases": [0], "periods": [24]}
    assert _FakeSleep.last_init_kwargs["day_window"] == (0, 24)


def test_save_per_minute_results_always_true(fake_skdh):
    time = pd.date_range("2026-01-01", periods=10, freq="1s")
    accel = np.tile([0.0, 0.0, 1.0], (10, 1))
    wear = np.ones(10, dtype=bool)

    sleep_window.detect_sleep(time, accel, wear)

    assert _FakeSleep.last_init_kwargs["save_per_minute_results"] is True


def test_sleep_kwargs_passed_through(fake_skdh):
    time = pd.date_range("2026-01-01", periods=10, freq="1s")
    accel = np.tile([0.0, 0.0, 1.0], (10, 1))
    wear = np.ones(10, dtype=bool)

    sleep_window.detect_sleep(time, accel, wear, sleep_kwargs={"min_rest_block": 15})

    assert _FakeSleep.last_init_kwargs["min_rest_block"] == 15


def test_internal_wear_thresholds_default_to_zero(fake_skdh):
    time = pd.date_range("2026-01-01", periods=10, freq="1s")
    accel = np.tile([0.0, 0.0, 1.0], (10, 1))
    wear = np.ones(10, dtype=bool)

    sleep_window.detect_sleep(time, accel, wear)

    assert _FakeSleep.last_init_kwargs["internal_wear_temp_thresh"] == 0.0
    assert _FakeSleep.last_init_kwargs["internal_wear_move_thresh"] == 0.0


def test_internal_wear_thresholds_overridable_via_sleep_kwargs(fake_skdh):
    time = pd.date_range("2026-01-01", periods=10, freq="1s")
    accel = np.tile([0.0, 0.0, 1.0], (10, 1))
    wear = np.ones(10, dtype=bool)

    sleep_window.detect_sleep(
        time, accel, wear, sleep_kwargs={"internal_wear_temp_thresh": 25.0}
    )

    assert _FakeSleep.last_init_kwargs["internal_wear_temp_thresh"] == 25.0
    assert _FakeSleep.last_init_kwargs["internal_wear_move_thresh"] == 0.0  # untouched default


def test_wear_bool_converted_to_bout_pairs_before_sleep_predict(fake_skdh):
    time = pd.date_range("2026-01-01", periods=10, freq="1s")
    accel = np.tile([0.0, 0.0, 1.0], (10, 1))
    wear = np.array([True, True, True, False, False, True, True, True, False, False])

    sleep_window.detect_sleep(time, accel, wear)

    np.testing.assert_array_equal(
        _FakeSleep.last_predict_kwargs["wear"], np.array([[0, 2], [5, 7]])
    )


# --- nightly / minute_sleep shaping, incl. Gotcha D join -----------------


def test_nightly_has_one_row_per_day_with_nan_tso_for_undetected_nights(fake_skdh):
    time = pd.date_range("2026-01-01", periods=10, freq="1s")
    accel = np.tile([0.0, 0.0, 1.0], (10, 1))
    wear = np.ones(10, dtype=bool)

    result = sleep_window.detect_sleep(time, accel, wear)
    nightly = result["nightly"]

    assert nightly["day_n"].tolist() == [1, 2, 3]
    assert nightly["tso_start"].isna().tolist() == [True, False, True]
    assert nightly.loc[1, "tso_start"] == pd.Timestamp("2026-01-02 12:01:00")
    assert nightly.loc[1, "tso_duration_min"] == 3.0
    assert nightly.loc[1, "tso_end"] == pd.Timestamp("2026-01-02 12:04:00")


def test_nightly_carries_other_skdh_endpoint_metrics_snake_cased(fake_skdh):
    time = pd.date_range("2026-01-01", periods=10, freq="1s")
    accel = np.tile([0.0, 0.0, 1.0], (10, 1))
    wear = np.ones(10, dtype=bool)

    result = sleep_window.detect_sleep(time, accel, wear)

    assert "total_sleep_time" in result["nightly"].columns
    assert "wear_minutes" in result["nightly"].columns


def test_minute_sleep_joins_via_day_n_plus_one_not_row_position(fake_skdh):
    time = pd.date_range("2026-01-01", periods=10, freq="1s")
    accel = np.tile([0.0, 0.0, 1.0], (10, 1))
    wear = np.ones(10, dtype=bool)

    result = sleep_window.detect_sleep(time, accel, wear)
    minute_sleep = result["minute_sleep"]

    # sleep_aux's "day n"=1 (0-indexed) must land on nightly's Day N=2, not
    # positionally on the first (and only) sleep_aux row.
    assert (minute_sleep["day_n"] == 2).all()
    # minutes tso_start - 1 = 0 to tso_stop + 1 = 5, capped at the five scored minutes: the
    # minute at tso_stop (it holds wake_time) is carried beyond skdh's floored end, and the
    # minute before tso_start for an offset first window's onset epoch
    assert minute_sleep["asleep"].tolist() == [False, False, True, True, False]
    expected_timestamps = pd.to_datetime(
        ["2026-01-02 12:00:00", "2026-01-02 12:01:00", "2026-01-02 12:02:00",
         "2026-01-02 12:03:00", "2026-01-02 12:04:00"]
    )
    pd.testing.assert_series_equal(
        minute_sleep["timestamp"], pd.Series(expected_timestamps, name="timestamp")
    )


def test_minute_sleep_empty_when_no_night_has_a_detected_tso(monkeypatch):
    class _NoTsoSleep(_FakeSleep):
        def predict(self, **kwargs):
            self.sleep_aux = {"start time": [], "day n": [], "rest predictions": [], "tso indices": []}
            return {
                "Day N": [1],
                "Date": ["2026-01-01"],
                "TSO Start Timestamp": [np.nan],
                "TSO Start": [np.nan],
                "TSO Duration": [np.nan],
            }

    monkeypatch.setattr(sleep_window, "GetDayWindowIndices", _FakeGetDayWindowIndices)
    monkeypatch.setattr(sleep_window, "Sleep", _NoTsoSleep)

    time = pd.date_range("2026-01-01", periods=10, freq="1s")
    accel = np.tile([0.0, 0.0, 1.0], (10, 1))
    wear = np.ones(10, dtype=bool)

    result = sleep_window.detect_sleep(time, accel, wear)

    assert len(result["minute_sleep"]) == 0
    assert list(result["minute_sleep"].columns) == ["day_n", "timestamp", "asleep"]


# --- real skdh, synthetic fixture engineered to trigger TSO detection ----


def test_real_skdh_detects_tso_and_minute_sleep_matches_duration():
    rng = np.random.default_rng(0)
    fs = 20.0
    n = int(2 * 24 * 3600 * fs)
    time = pd.date_range("2026-01-01 08:00:00", periods=n, freq="50ms")
    unix_time = np.asarray(time, dtype="datetime64[ns]").astype("int64") / 1e9
    hours = (unix_time / 3600) % 24
    night = (hours >= 23) | (hours < 7)

    accel = np.zeros((n, 3))
    accel[:, 2] = 1.0
    accel[~night] += rng.normal(0, 0.3, size=(np.sum(~night), 3))
    accel[night] += rng.normal(0, 0.005, size=(np.sum(night), 3))
    accel[night, 2] = 0.98
    temperature = np.where(night, 32.0, 28.0) + rng.normal(0, 0.1, n)
    wear = np.ones(n, dtype=bool)

    result = sleep_window.detect_sleep(
        time, accel, wear, temperature=temperature, sleep_kwargs={"min_day_hours": 1}
    )

    nightly = result["nightly"]
    minute_sleep = result["minute_sleep"]
    assert nightly["tso_start"].notna().any()  # at least one night detected a TSO

    detected = nightly[nightly["tso_start"].notna()].iloc[0]
    night_rows = minute_sleep[minute_sleep["day_n"] == detected["day_n"]]
    # from the minute before the one holding sleep onset to the one after the
    # minute holding wake_time: skdh's floored [tso_start, tso_stop) plus three,
    # so two to four minutes more than the fractional duration
    assert 2 < len(night_rows) - detected["tso_duration_min"] < 4
    assert night_rows["timestamp"].is_monotonic_increasing


# --- consecutive day windows meet exactly ----------------------------------------

from skdh.preprocessing import GetDayWindowIndices  # noqa: E402

from riseup.preprocessing import timebase  # noqa: E402
from riseup.preprocessing.sensors.accelerometer import staging  # noqa: E402

from .test_staging import _epochs  # noqa: E402

#: A 12.5 Hz recording starting here has a sample 40 ms either side of every
#: noon, and skdh (0.17.15) ends each day window at one of them and starts the
#: next at the other.
_TIED_START = "2026-01-05 11:00:31.160"


def _axis(start, days, hz=12.5):
    period_ns = int(round(1e9 / hz))
    t0 = pd.Timestamp(start).value
    return (t0 + np.arange(int(days * 86400 * hz), dtype=np.int64) * period_ns).view("datetime64[ns]")


def _skdh_windows(time):
    unix_time = timebase.to_unix_seconds(time)
    return GetDayWindowIndices(bases=[12], periods=[24]).predict(time=unix_time, fs=12.5)["day_ends"][(12, 24)]


def test_meeting_takes_each_end_from_the_next_start_and_keeps_the_rest():
    windows = np.array([[0, 100], [101, 200], [199, 300]])
    met = sleep_window.meet_day_windows(windows)
    assert met.tolist() == [[0, 101], [101, 199], [199, 300]]
    assert windows.tolist() == [[0, 100], [101, 200], [199, 300]]  # a copy
    assert sleep_window.meet_day_windows(np.array([[0, 9]])).tolist() == [[0, 9]]


def test_skdh_can_leave_a_sample_at_noon_in_no_window_and_meeting_closes_it():
    time = _axis(_TIED_START, 3)
    windows = _skdh_windows(time)
    assert windows[0, 1] == windows[1, 0] - 1, "skdh's day windows no longer leave this hole"
    met = sleep_window.meet_day_windows(windows)
    assert (met[:-1, 1] == met[1:, 0]).all()


def test_every_minute_lies_in_exactly_one_window_whatever_the_start():
    # Starts 1 ms apart over five samples' worth: skdh leaves a hole at some of them.
    holes = 0
    for shift_ms in range(400):
        time = _axis(pd.Timestamp("2026-01-05 11:00:31") + pd.Timedelta(milliseconds=shift_ms), 2.5)
        windows = _skdh_windows(time)
        holes += int((windows[:-1, 1] != windows[1:, 0]).any())
        met = sleep_window.meet_day_windows(windows)
        starts, ends = time[met[:, 0]], time[met[:, 1]]
        minutes = pd.date_range(pd.Timestamp(starts[0]).ceil("min"), pd.Timestamp(ends[-1]), freq="min").values
        within = (minutes[:, None] >= starts[None, :]) & (minutes[:, None] < ends[None, :])
        assert (within.sum(axis=1) == 1).all(), shift_ms
        assert np.datetime64("2026-01-06T12:00:00") in minutes
    assert holes > 0, "no start left skdh's windows with a hole: the sweep no longer exercises the fix"


@pytest.mark.parametrize("start", ["2026-01-05 11:00:31.159", _TIED_START])  # the second is +1 ms
def test_an_epoch_at_exactly_noon_is_staged(start):
    rng = np.random.default_rng(0)
    time = _axis(start, 2.2)
    n = len(time)
    hours = (time.astype("datetime64[ns]").astype("int64") / 3.6e12) % 24
    night = (hours >= 23) | (hours < 7)
    accel = np.zeros((n, 3))
    accel[:, 2] = 1.0
    accel[~night] += rng.normal(0, 0.3, size=(np.sum(~night), 3))
    accel[night] += rng.normal(0, 0.005, size=(np.sum(night), 3))
    result = sleep_window.detect_sleep(time, accel, np.ones(n, dtype=bool), fs=12.5,
                                       sleep_kwargs={"min_day_hours": 1})
    nightly = result["nightly"].sort_values("day_n")
    assert (nightly["day_end_timestamp"].to_numpy()[:-1] == nightly["day_start_timestamp"].to_numpy()[1:]).all()

    minutes = pd.date_range(pd.Timestamp(time[0]).floor("min"), pd.Timestamp(time[-1]), freq="min")
    assert (minutes == pd.Timestamp("2026-01-06 12:00:00")).any()
    staged = staging.stage_sleep(_epochs(minutes), result["nightly"], result["minute_sleep"])
    assert staged["sleep_stage"].notna().all()


# --- NumPy's generic-timedelta notice, raised inside skdh's day windowing -------

_GENERIC_TIMEDELTA = (
    "The 'generic' unit for NumPy timedelta is deprecated, and will raise an error in the future."
)


def _deprecations(record):
    return [w for w in record if issubclass(w.category, DeprecationWarning)]


def test_skdhs_day_windowing_still_raises_the_notice_detect_sleep_silences():
    # A start on a whole millisecond still has a sub-microsecond part in float
    # unix seconds, and skdh's day windowing raises NumPy's notice on it. When
    # this stops (pandas 3, or a skdh that steps its window edges another way),
    # sleep_window.DAY_WINDOW_DEPRECATION is a dead filter and goes.
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        _skdh_windows(_axis(_TIED_START, 3))
    notices = _deprecations(record)
    assert notices, "skdh's day windowing no longer raises the notice: drop the filter"
    for w in notices:
        assert re.match(sleep_window.DAY_WINDOW_DEPRECATION["message"], str(w.message))
        assert w.filename.replace("\\", "/").endswith("skdh/preprocessing/window_days.py")


def test_sleep_detection_and_staging_raise_no_deprecation_notice():
    # The guard the real-recording test keeps on the whole path, here on a
    # synthetic recording, so it also runs where no recording is.
    rng = np.random.default_rng(0)
    time = _axis(_TIED_START, 2.2)
    hours = (time.astype("int64") / 3.6e12) % 24
    night = (hours >= 23) | (hours < 7)
    accel = np.zeros((len(time), 3))
    accel[:, 2] = 1.0
    accel[~night] += rng.normal(0, 0.3, size=(np.sum(~night), 3))
    accel[night] += rng.normal(0, 0.005, size=(np.sum(night), 3))
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        result = sleep_window.detect_sleep(time, accel, np.ones(len(time), dtype=bool), fs=12.5,
                                           sleep_kwargs={"min_day_hours": 1})
        minutes = pd.date_range(pd.Timestamp(time[0]).floor("min"), pd.Timestamp(time[-1]), freq="min")
        staging.stage_sleep(_epochs(minutes), result["nightly"], result["minute_sleep"])
    assert result["minute_sleep"].shape[0] > 0
    assert _deprecations(record) == []


class _NoisyGetDayWindowIndices(_FakeGetDayWindowIndices):
    def predict(self, *, time, fs=None):
        window_days = "skdh.preprocessing.window_days"
        warnings.warn_explicit(_GENERIC_TIMEDELTA, DeprecationWarning, "window_days.py", 1, module=window_days)
        warnings.warn_explicit("another notice", DeprecationWarning, "window_days.py", 2, module=window_days)
        warnings.warn_explicit(_GENERIC_TIMEDELTA, DeprecationWarning, "frame.py", 3, module="pandas.core.frame")
        warnings.warn_explicit(_GENERIC_TIMEDELTA, DeprecationWarning, "other.py", 4,
                               module=window_days + "_other")
        warnings.warn_explicit(_GENERIC_TIMEDELTA, UserWarning, "window_days.py", 5, module=window_days)
        return super().predict(time=time, fs=fs)


def test_detect_sleep_silences_only_that_notice_from_that_module(monkeypatch):
    monkeypatch.setattr(sleep_window, "GetDayWindowIndices", _NoisyGetDayWindowIndices)
    monkeypatch.setattr(sleep_window, "Sleep", _FakeSleep)
    time = pd.date_range("2026-01-01", periods=10, freq="1s")
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        sleep_window.detect_sleep(time, np.tile([0.0, 0.0, 1.0], (10, 1)), np.ones(10, dtype=bool))
        warnings.warn_explicit(_GENERIC_TIMEDELTA, DeprecationWarning, "window_days.py", 6,
                               module="skdh.preprocessing.window_days")
    assert sorted(w.lineno for w in record) == [2, 3, 4, 5, 6]
