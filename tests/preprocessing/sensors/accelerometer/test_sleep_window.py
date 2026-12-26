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
from riseup.preprocessing.sensors.accelerometer import sleep_episodes, staging  # noqa: E402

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


# --- the settings and the inputs, refused before any work ------------------------------------------

import inspect  # noqa: E402

from riseup.preprocessing.sensors.accelerometer import nonwear  # noqa: E402


class _MustNotRun:
    """A stand-in for skdh's day windowing that fails the test if it is reached."""

    def __init__(self, *args, **kwargs):
        raise AssertionError("the day windowing ran before the settings were checked")


def _short_signal(n=10):
    return (pd.date_range("2026-01-01", periods=n, freq="1s"), np.tile([0.0, 0.0, 1.0], (n, 1)),
            np.ones(n, dtype=bool))


@pytest.mark.parametrize(
    "kwargs, error, match",
    [
        ({"sleep_kwargs": {"min_rest_blok": 15}}, TypeError, r"sleep_kwargs holds \['min_rest_blok'\]"),
        ({"sleep_kwargs": {"day_window": (0, 24)}}, TypeError, "must not hold"),
        ({"sleep_kwargs": {"save_per_minute_results": False}}, TypeError, "must not hold"),
        ({"sleep_kwargs": [("min_rest_block", 15)]}, TypeError, "sleep_kwargs must be a dict"),
        ({"fs": 0}, ValueError, "fs must be above 0"),
        ({"fs": float("nan")}, ValueError, "fs must be a finite number"),
        ({"fs": "20"}, TypeError, "fs must be a number"),
        ({"day_window": (24, 24)}, ValueError, "start hour"),
    ],
)
def test_a_bad_setting_is_refused_before_the_day_windowing(monkeypatch, kwargs, error, match):
    monkeypatch.setattr(sleep_window, "GetDayWindowIndices", _MustNotRun)
    with pytest.raises(error, match=match):
        sleep_window.detect_sleep(*_short_signal(), **kwargs)


def test_an_unknown_name_is_refused_with_the_names_the_library_takes():
    with pytest.raises(TypeError, match="it takes .*'min_rest_block'"):
        sleep_window.check_settings(sleep_kwargs={"min_rest_blok": 15})
    sleep_window.check_settings(sleep_kwargs={"min_rest_block": 15, "internal_wear_temp_thresh": 25.0})


def test_check_settings_takes_the_step_s_own_names_and_defaults():
    step = inspect.signature(sleep_window.detect_sleep).parameters
    for name, parameter in inspect.signature(sleep_window.check_settings).parameters.items():
        assert parameter.kind is parameter.KEYWORD_ONLY
        assert step[name].default == parameter.default


def test_zone_aware_times_are_refused_not_converted(monkeypatch):
    monkeypatch.setattr(sleep_window, "GetDayWindowIndices", _MustNotRun)
    time, accel, wear = _short_signal()
    with pytest.raises(ValueError, match="time zone"):
        sleep_window.detect_sleep(time.tz_localize("Europe/London"), accel, wear)


@pytest.mark.parametrize("which", ["wear_short", "wear_long", "accel", "temperature"])
def test_arrays_that_do_not_line_up_with_the_times_are_refused_by_name(monkeypatch, which):
    monkeypatch.setattr(sleep_window, "GetDayWindowIndices", _MustNotRun)
    time, accel, wear = _short_signal()
    temperature = None
    if which == "wear_short":
        wear = wear[:-1]
    elif which == "wear_long":
        wear = np.ones(11, dtype=bool)
    elif which == "accel":
        accel = accel[:-1]
    else:
        temperature = np.ones(9)
    name = which.split("_")[0]
    with pytest.raises(ValueError, match=f"{name} must"):
        sleep_window.detect_sleep(time, accel, wear, temperature=temperature)


# --- a hole in the times is warned of, and the pipeline's gap filling leaves none ---------------------


def _holed(fs=4.0, hours=2.0, hole_s=600.0):
    n = int(hours * 3600 * fs)
    time = pd.date_range("2026-01-01 20:00:00", periods=n, freq=pd.Timedelta(1 / fs, unit="s")).to_numpy()
    keep = np.ones(n, dtype=bool)
    keep[int(1800 * fs):int((1800 + hole_s) * fs)] = False
    rng = np.random.default_rng(0)
    accel = np.array([0.0, 0.0, 1.0]) + rng.normal(0, 0.05, (keep.sum(), 3))
    return time[keep], accel


@pytest.mark.parametrize("fs", [4.0, None])
def test_a_hole_is_warned_of_with_its_count_and_its_length(fake_skdh, fs):
    time, accel = _holed()
    with pytest.warns(UserWarning, match=r"time has 1 hole\(s\) .* the longest 600\.2 s"):
        sleep_window.detect_sleep(time, accel, np.ones(len(time), dtype=bool), fs=fs)


def test_times_without_a_hole_give_no_warning(fake_skdh):
    time, accel, wear = _short_signal(100)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sleep_window.detect_sleep(time, accel, wear, fs=1.0)


def test_the_pipeline_s_gap_filling_leaves_no_hole_to_warn_of(fake_skdh):
    """The non-wear step fills each hole before sleep detection, so the chain never warns."""
    time, accel = _holed()
    filled = nonwear.process(time, accel, fs=4.0, wear_kwargs={"window_length": 15, "window_skip": 5})
    assert filled["filled"].any()
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="time has")
        sleep_window.detect_sleep(filled["time"], filled["accel"], filled["wear_flag"], fs=4.0)


# --- exact times, and how near an edge the method can place a sleep period -------------------------------


def _still_between(start, hours, still, hz):
    """A recording of ``hours`` from ``start``: the arm still between the two times of ``still``, moving outside."""
    time = _axis(start, hours / 24, hz=hz)
    rng = np.random.default_rng(3)
    accel = np.zeros((len(time), 3))
    accel[:, 2] = 1.0
    moving = ~((time >= np.datetime64(still[0])) & (time < np.datetime64(still[1])))
    accel[moving] += rng.normal(0, 0.4, size=(int(moving.sum()), 3))
    return time, accel


@pytest.mark.parametrize("hz", [12.5, 25, 32, 64])
def test_the_sleep_times_lie_exactly_on_the_steps_of_the_recordings_own_clock(hz):
    # The start is off a whole second by an amount no float of unix seconds holds.
    start = "2026-01-05 18:00:31.123456789"
    time, accel = _still_between(start, 16, ("2026-01-05T23:10", "2026-01-06T06:40"), hz)
    nightly = sleep_window.detect_sleep(time, accel, np.ones(len(time), dtype=bool), fs=hz)["nightly"]
    night = nightly.iloc[0]
    for edge in (night["tso_start"], night["tso_end"]):
        since_start = edge.value - pd.Timestamp(start).value
        assert since_start % 5_000_000_000 == 0  # HDCZA's five-second steps, to the nanosecond
    assert night["tso_end"] - night["tso_start"] == pd.Timedelta(round(night["tso_duration_min"] * 60), "s")
    assert nightly["tso_start"].dtype == nightly["tso_end"].dtype == "datetime64[ns]"


def test_a_night_says_when_its_day_window_opens_recorded_or_not():
    time, accel = _still_between("2026-01-05 18:00", 16, ("2026-01-05T23:10", "2026-01-06T06:40"), 12.5)
    worn = np.ones(len(time), dtype=bool)
    noon = sleep_window.detect_sleep(time, accel, worn, fs=12.5)["nightly"]
    assert noon["day_window_start"].tolist() == [pd.Timestamp("2026-01-05 12:00")]
    assert noon["day_window_start"].dtype == "datetime64[ns]"
    evening = sleep_window.detect_sleep(time, accel, worn, fs=12.5, day_window=(15, 24))["nightly"]
    assert evening["day_window_start"].tolist() == [pd.Timestamp("2026-01-05 15:00")]


@pytest.mark.parametrize("extra_s", [0, 2.4, 4.96])
def test_rest_at_either_edge_of_the_data_is_placed_within_the_reach_the_night_check_allows(extra_s):
    """``sleep_episodes.SLEEP_EDGE_REACH`` against the library: an upgrade that moved it would fail here."""
    reach, step = sleep_episodes.SLEEP_EDGE_REACH, pd.Timedelta(5, "s")
    hours = 15 + extra_s / 3600
    time, accel = _still_between("2026-01-05 23:00:31.16", hours, ("2026-01-05T00:00", "2026-01-06T07:00"), 12.5)
    night = sleep_window.detect_sleep(time, accel, np.ones(len(time), dtype=bool), fs=12.5)["nightly"].iloc[0]
    onset_gap = night["tso_start"] - pd.Timestamp(night["day_start_timestamp"])
    assert reach - step <= onset_gap < reach

    time, accel = _still_between("2026-01-05 16:00:31.16", hours, ("2026-01-05T23:00", "2026-01-07T00:00"), 12.5)
    night = sleep_window.detect_sleep(time, accel, np.ones(len(time), dtype=bool), fs=12.5)["nightly"].iloc[0]
    wake_gap = pd.Timestamp(night["day_end_timestamp"]) - night["tso_end"]
    # One sample of skdh's 20 Hz clock less than a whole step, where the last block is just complete.
    assert reach - step - pd.Timedelta(50, "ms") <= wake_gap < reach
