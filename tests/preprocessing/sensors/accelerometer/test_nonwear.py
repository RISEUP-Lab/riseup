"""Tests for riseup.preprocessing.sensors.accelerometer.nonwear.

Monkeypatched-skdh tests check the wrapper's own index->boolean conversion,
method selection/validation, and the wear-passthrough wiring into FillGaps
(fast, deterministic) -- covering both the default "accel_threshold" backend
and the "detach" backend. Two real-skdh smoke tests run the actual
AccelThresholdWearDetection/DETACH/FillGaps, each sized past that backend's
own internal minimum-window requirements (accel_threshold needs hours of
data for its default 60-minute windows; DETACH's default 1-second windows
work on a much smaller fixture).
"""

import inspect
import warnings

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing.sensors.accelerometer import nonwear


# --- detect_wear, method selection/validation ----------------------------


def test_detect_wear_rejects_unknown_method():
    time = pd.date_range("2026-01-01", periods=5, freq="1s")
    with pytest.raises(ValueError):
        nonwear.detect_wear(time, np.zeros((5, 3)), method="bogus")


def test_detect_wear_detach_requires_temperature():
    time = pd.date_range("2026-01-01", periods=5, freq="1s")
    with pytest.raises(ValueError):
        nonwear.detect_wear(time, np.zeros((5, 3)), method="detach")


# --- detect_wear, monkeypatched AccelThresholdWearDetection (default) ----


def test_detect_wear_default_method_is_accel_threshold(monkeypatch):
    captured = {}

    def fake_predict(self, **kwargs):
        captured["called"] = True
        return {"wear": np.array([[0, 4]])}

    monkeypatch.setattr(nonwear.AccelThresholdWearDetection, "predict", fake_predict)
    time = pd.date_range("2026-01-01", periods=5, freq="1s")

    nonwear.detect_wear(time, np.zeros((5, 3)), fs=1.0)

    assert captured["called"] is True


def test_detect_wear_accel_threshold_converts_index_pairs_to_boolean_mask(monkeypatch):
    monkeypatch.setattr(
        nonwear.AccelThresholdWearDetection,
        "predict",
        lambda self, **kwargs: {"wear": np.array([[0, 2], [5, 7]])},
    )
    time = pd.date_range("2026-01-01", periods=10, freq="1s")

    wear = nonwear.detect_wear(time, np.zeros((10, 3)), fs=1.0)

    expected = np.array(
        [True, True, True, False, False, True, True, True, False, False]
    )
    np.testing.assert_array_equal(wear, expected)


def test_detect_wear_accel_threshold_no_wear_bouts_all_false(monkeypatch):
    monkeypatch.setattr(
        nonwear.AccelThresholdWearDetection,
        "predict",
        lambda self, **kwargs: {"wear": np.empty((0, 2), dtype=int)},
    )
    time = pd.date_range("2026-01-01", periods=5, freq="1s")
    wear = nonwear.detect_wear(time, np.zeros((5, 3)), fs=1.0)
    assert not wear.any()


def test_detect_wear_accel_threshold_does_not_require_temperature(monkeypatch):
    monkeypatch.setattr(
        nonwear.AccelThresholdWearDetection,
        "predict",
        lambda self, **kwargs: {"wear": np.array([[0, 4]])},
    )
    time = pd.date_range("2026-01-01", periods=5, freq="1s")
    wear = nonwear.detect_wear(time, np.zeros((5, 3)), fs=1.0)  # no temperature passed
    assert wear.all()


# --- detect_wear, monkeypatched DETACH (method="detach") -----------------


def test_detect_wear_detach_converts_index_pairs_to_boolean_mask(monkeypatch):
    monkeypatch.setattr(
        nonwear.DETACH,
        "predict",
        lambda self, **kwargs: {"wear": np.array([[0, 2], [5, 7]])},
    )
    time = pd.date_range("2026-01-01", periods=10, freq="1s")
    accel = np.zeros((10, 3))
    temperature = np.zeros(10)

    wear = nonwear.detect_wear(time, accel, temperature, method="detach", fs=1.0)

    expected = np.array(
        [True, True, True, False, False, True, True, True, False, False]
    )
    np.testing.assert_array_equal(wear, expected)


def test_detect_wear_detach_no_wear_bouts_all_false(monkeypatch):
    monkeypatch.setattr(
        nonwear.DETACH,
        "predict",
        lambda self, **kwargs: {"wear": np.empty((0, 2), dtype=int)},
    )
    time = pd.date_range("2026-01-01", periods=5, freq="1s")
    wear = nonwear.detect_wear(
        time, np.zeros((5, 3)), np.zeros(5), method="detach", fs=1.0
    )
    assert not wear.any()


def _still_then_moving(still_h, moving_h):
    """One sample a second: hours lying still, then hours of movement."""
    rng = np.random.default_rng(0)
    still, moving = still_h * 3600, moving_h * 3600
    noise = np.concatenate([rng.normal(0, 0.001, (still, 3)), rng.normal(0, 0.1, (moving, 3))])
    return pd.date_range("2026-01-01", periods=still + moving, freq="1s"), noise + [0, 0, 1]


@pytest.mark.parametrize("still_h, moving_h, temperature_c", [(1, 0, 20.0), (1, 47, 24.0)],
                         ids=["never-worn", "still-then-moving-in-the-cool"])
def test_a_recording_detach_finds_never_worn_reads_as_not_worn_throughout(still_h, moving_h, temperature_c):
    """The library ends in an IndexError here (test_library_pins.py): the mask is False throughout, as the default
    method's is on a recording never worn."""
    time, accel = _still_then_moving(still_h, moving_h)
    temperature = np.full(len(time), temperature_c)
    wear = nonwear.detect_wear(time, accel, temperature, method="detach", fs=1.0)
    assert wear.shape == (len(time),) and wear.dtype == bool and not wear.any()
    result = nonwear.process(time, accel, temperature, method="detach", fs=1.0)
    assert not result["wear_flag"].any() and result["wear_fraction_recorded"] == 0.0


def test_any_other_index_error_from_detach_is_raised(monkeypatch):
    time, accel = _still_then_moving(1, 0)
    temperature = np.full(len(time), 20.0)

    # From inside predict, but from a function it calls.
    def fails(*args, **kwargs):
        raise IndexError("index -1 is out of bounds for axis 0 with size 0")

    with monkeypatch.context() as patched:
        patched.setitem(inspect.unwrap(nonwear.DETACH.predict).__globals__, "moving_max", fails)
        with pytest.raises(IndexError, match="index -1"):
            nonwear.detect_wear(time, accel, temperature, method="detach", fs=1.0)

    # In predict itself, but with worn stretches in hand.
    with monkeypatch.context() as patched:
        patched.setitem(inspect.unwrap(nonwear.DETACH.predict).__globals__, "invert_indices",
                        lambda *args: (np.array([0]), np.array([5])))
        patched.setitem(inspect.unwrap(nonwear.DETACH.predict).__globals__, "isclose", fails)
        with pytest.raises(IndexError, match="index -1"):
            nonwear.detect_wear(time, accel, temperature, method="detach", fs=1.0)

    # From something standing in for predict.
    monkeypatch.setattr(nonwear.DETACH, "predict", fails)
    with pytest.raises(IndexError, match="index -1"):
        nonwear.detect_wear(time, accel, temperature, method="detach", fs=1.0)


# --- bool_mask_to_bouts, round-trip against detect_wear's own convention --


def test_bool_mask_to_bouts_round_trips_with_detect_wear_expansion(monkeypatch):
    original_bouts = np.array([[0, 2], [5, 7]])
    monkeypatch.setattr(
        nonwear.AccelThresholdWearDetection,
        "predict",
        lambda self, **kwargs: {"wear": original_bouts},
    )
    time = pd.date_range("2026-01-01", periods=10, freq="1s")
    wear = nonwear.detect_wear(time, np.zeros((10, 3)), fs=1.0)

    bouts = nonwear.bool_mask_to_bouts(wear)

    np.testing.assert_array_equal(bouts, original_bouts)


def test_bool_mask_to_bouts_no_wear_returns_empty():
    bouts = nonwear.bool_mask_to_bouts(np.zeros(10, dtype=bool))
    assert bouts.shape == (0, 2)


def test_bool_mask_to_bouts_all_worn_single_bout():
    bouts = nonwear.bool_mask_to_bouts(np.ones(5, dtype=bool))
    np.testing.assert_array_equal(bouts, [[0, 4]])


# --- fill_gaps, monkeypatched FillGaps -----------------------------------


def test_fill_gaps_passes_wear_as_alignable_stream_with_fill_value(monkeypatch):
    captured = {}

    def fake_predict(self, *, time, **kwargs):
        captured["fill_values"] = self.fill_values
        captured["wear_in"] = kwargs["wear"]
        return {
            "time": time,
            "accel": kwargs["accel"],
            "temperature": kwargs["temperature"],
            "wear": kwargs["wear"],
            "filled": kwargs["filled"],
        }

    monkeypatch.setattr(nonwear.FillGaps, "predict", fake_predict)
    time = pd.date_range("2026-01-01", periods=5, freq="1s")
    accel = np.ones((5, 3))
    temperature = np.full(5, 20.0)
    wear = np.array([True, True, False, True, True])

    result = nonwear.fill_gaps(time, accel, temperature, wear, fs=1.0)

    assert captured["fill_values"]["wear"] is False
    np.testing.assert_array_equal(captured["wear_in"], wear)
    np.testing.assert_array_equal(result["wear_flag"], wear)
    assert result["time"].dtype == np.dtype("datetime64[ns]")


def test_fill_gaps_with_fs_none_does_not_pass_fs_key(monkeypatch):
    # Regression test: FillGaps.predict computes fs internally via
    # `kwargs.get("fs", <fallback>)`, which only falls back when the "fs"
    # key is absent from kwargs -- an explicitly-passed fs=None is returned
    # as-is and crashes downstream skdh code. fill_gaps must omit the "fs"
    # key entirely when the caller didn't supply one.
    captured = {}

    def fake_predict(self, *, time, **kwargs):
        captured["kwargs"] = kwargs
        return {
            "time": time,
            "accel": kwargs["accel"],
            "temperature": kwargs["temperature"],
            "wear": kwargs["wear"],
            "filled": kwargs["filled"],
        }

    monkeypatch.setattr(nonwear.FillGaps, "predict", fake_predict)
    time = pd.date_range("2026-01-01", periods=5, freq="1s")

    nonwear.fill_gaps(time, np.ones((5, 3)), np.zeros(5), np.ones(5, dtype=bool))

    assert "fs" not in captured["kwargs"]


def test_fill_gaps_fill_values_override_merges_over_defaults(monkeypatch):
    captured = {}

    def fake_predict(self, *, time, **kwargs):
        captured["fill_values"] = self.fill_values
        return {"time": time, "accel": kwargs["accel"], "temperature": kwargs["temperature"], "wear": kwargs["wear"],
                "filled": kwargs["filled"]}

    monkeypatch.setattr(nonwear.FillGaps, "predict", fake_predict)
    time = pd.date_range("2026-01-01", periods=3, freq="1s")

    nonwear.fill_gaps(
        time,
        np.ones((3, 3)),
        np.zeros(3),
        np.ones(3, dtype=bool),
        fs=1.0,
        fill_values={"temperature": -1.0},
    )

    assert captured["fill_values"]["temperature"] == -1.0
    assert captured["fill_values"]["wear"] is False  # default preserved
    assert captured["fill_values"]["accel"] == [0.0, 0.0, 1.0]  # default preserved


# --- process, monkeypatched end to end -----------------------------------


def test_process_chains_detect_wear_into_fill_gaps(monkeypatch):
    monkeypatch.setattr(
        nonwear.AccelThresholdWearDetection,
        "predict",
        lambda self, **kwargs: {"wear": np.array([[0, 4]])},
    )

    def fake_fill_predict(self, *, time, **kwargs):
        return {
            "time": time,
            "accel": kwargs["accel"],
            "temperature": kwargs["temperature"],
            "wear": kwargs["wear"],
            "filled": kwargs["filled"],
        }

    monkeypatch.setattr(nonwear.FillGaps, "predict", fake_fill_predict)
    time = pd.date_range("2026-01-01", periods=5, freq="1s")

    result = nonwear.process(time, np.ones((5, 3)), np.zeros(5), fs=1.0)

    assert result["wear_flag"].all()


def test_process_method_detach_uses_detach_backend(monkeypatch):
    monkeypatch.setattr(
        nonwear.DETACH, "predict", lambda self, **kwargs: {"wear": np.array([[0, 4]])}
    )

    def fake_fill_predict(self, *, time, **kwargs):
        return {
            "time": time,
            "accel": kwargs["accel"],
            "temperature": kwargs["temperature"],
            "wear": kwargs["wear"],
            "filled": kwargs["filled"],
        }

    monkeypatch.setattr(nonwear.FillGaps, "predict", fake_fill_predict)
    time = pd.date_range("2026-01-01", periods=5, freq="1s")

    result = nonwear.process(time, np.ones((5, 3)), np.zeros(5), method="detach", fs=1.0)

    assert result["wear_flag"].all()


# --- real skdh, synthetic data sized past each backend's minimum window --


def test_real_skdh_accel_threshold_detects_a_still_block_and_fills_a_gap():
    # AccelThresholdWearDetection's default 60-minute/15-minute windows need
    # hours of data, unlike DETACH's much finer default -- sized accordingly.
    rng = np.random.default_rng(0)
    fs = 1.0
    n = int(48 * 3600 * fs)  # 48 hours
    time = pd.date_range("2026-01-01", periods=n, freq=pd.Timedelta(seconds=1 / fs))
    accel = np.zeros((n, 3))
    accel[:, 2] = 1.0
    accel += rng.normal(0, 0.05, size=(n, 3))  # movement noise -> worn baseline
    temperature = np.full(n, 21.0)  # irrelevant to this backend

    still_block = slice(int(20 * 3600 * fs), int(24 * 3600 * fs))  # 4h dead still
    accel[still_block] = [0.0, 0.0, 1.0]

    wear = nonwear.detect_wear(time, accel, fs=fs)
    assert wear.shape == (n,)
    assert wear[:still_block.start].all()  # clearly worn before the still block
    assert not wear[still_block].all()  # still block is not all flagged worn

    # introduce a real gap by dropping a chunk of samples before filling
    keep = np.ones(n, dtype=bool)
    keep[300:310] = False
    result = nonwear.fill_gaps(
        time[keep], accel[keep], temperature[keep], wear[keep], fs=fs
    )

    assert len(result["time"]) == n  # gap re-filled back to continuous
    assert not result["wear_flag"][300:310].any()  # filled samples marked unworn


def test_real_skdh_detach_detects_wear_and_fills_a_gap():
    rng = np.random.default_rng(0)
    fs = 1.0
    n = 700  # >> the ~5-minute rolling windows DETACH needs internally
    time = pd.date_range("2026-01-01", periods=n, freq=pd.Timedelta(seconds=1 / fs))
    accel = np.zeros((n, 3))
    accel[:, 2] = 1.0
    accel += rng.normal(0, 0.05, size=(n, 3))  # movement noise -> worn
    temperature = np.full(n, 30.5)  # warm, plausible skin contact

    wear = nonwear.detect_wear(time, accel, temperature, method="detach", fs=fs)
    assert wear.shape == (n,)
    assert wear.dtype == bool

    # introduce a real gap by dropping a chunk of samples before filling
    keep = np.ones(n, dtype=bool)
    keep[300:310] = False
    result = nonwear.fill_gaps(
        time[keep], accel[keep], temperature[keep], wear[keep], fs=fs
    )

    assert len(result["time"]) == n  # gap re-filled back to continuous
    assert not result["wear_flag"][300:310].any()  # filled samples marked unworn


# --- temperature-free devices (ActiGraph .gt3x) ------------------------------
#
# skdh's FillGaps selects the streams it fills by type
# (`isinstance(kwargs.get(i), ndarray)`), so an absent temperature is simply
# not one of them. An earlier revision required temperature here on the
# stated grounds that "fill_gaps always needs it"; these tests pin down that
# it does not, so the requirement cannot quietly return.


def test_fill_gaps_without_temperature_returns_none_not_keyerror():
    n, fs = 20000, 20.0
    time = np.datetime64("2026-01-01T00:00:00") + (
        np.arange(n) * (1e9 / fs)
    ).astype("timedelta64[ns]")
    accel = np.zeros((n, 3))
    accel[:, 2] = 1.0
    wear = np.ones(n, dtype=bool)

    result = nonwear.fill_gaps(time, accel, None, wear, fs=fs)

    # The key is present and None -- never absent, so a caller cannot mistake
    # "this device records no temperature" for "this run lost the channel".
    assert "temperature" in result
    assert result["temperature"] is None
    assert len(result["time"]) == n
    assert result["wear_flag"].all()


def test_fill_gaps_identical_accel_with_and_without_temperature():
    n, fs = 20000, 20.0
    time = np.datetime64("2026-01-01T00:00:00") + (
        np.arange(n) * (1e9 / fs)
    ).astype("timedelta64[ns]")
    rng = np.random.default_rng(0)
    accel = rng.normal(0, 0.05, (n, 3))
    accel[:, 2] += 1.0
    wear = np.ones(n, dtype=bool)

    with_temp = nonwear.fill_gaps(time, accel, np.full(n, 30.0), wear, fs=fs)
    without = nonwear.fill_gaps(time, accel, None, wear, fs=fs)

    # Temperature is carried, never consulted: dropping it must not perturb
    # the accelerometer stream the rest of the pipeline actually uses.
    np.testing.assert_array_equal(with_temp["accel"], without["accel"])
    np.testing.assert_array_equal(with_temp["wear_flag"], without["wear_flag"])


def test_process_runs_without_temperature():
    # Sized like the accel_threshold smoke test above: that backend's default
    # 60-minute windows need hours of data, not minutes.
    fs = 1.0
    n = int(48 * 3600 * fs)
    time = np.datetime64("2026-01-01T00:00:00") + (
        np.arange(n) * (1e9 / fs)
    ).astype("timedelta64[ns]")
    accel = np.zeros((n, 3))
    accel[:, 2] = 1.0

    result = nonwear.process(time, accel, None, fs=fs)

    assert result["temperature"] is None
    assert len(result["wear_flag"]) == len(result["time"])


def test_detach_without_temperature_still_raises():
    # The backend that genuinely needs temperature must keep saying so.
    n = 100
    time = np.datetime64("2026-01-01T00:00:00") + (
        np.arange(n) * np.timedelta64(50, "ms")
    )
    accel = np.zeros((n, 3))
    accel[:, 2] = 1.0

    with pytest.raises(ValueError, match="temperature is required"):
        nonwear.process(time, accel, None, method="detach")


def test_process_reports_the_pre_fill_wear_fraction_beside_the_filled_one(monkeypatch):
    """`wear_flag.mean()` over the gap-filled series counts
    every synthetic sample as unworn, so a recording with a timing gap reads
    lower than its wearer deserves; the recorded-samples denominator rides
    beside it. Five recorded samples, three worn; the fill appends five
    synthetic ones -- recorded 0.6, filled 0.3."""
    monkeypatch.setattr(
        nonwear.AccelThresholdWearDetection,
        "predict",
        lambda self, **kwargs: {"wear": np.array([[0, 2]])},
    )

    def fake_fill_predict(self, *, time, **kwargs):
        pad = np.zeros(5, dtype=bool)
        return {
            "time": np.concatenate([time, time[-1] + np.arange(1, 6)]),
            "accel": np.concatenate([kwargs["accel"], np.tile([0.0, 0.0, 1.0], (5, 1))]),
            "wear": np.concatenate([kwargs["wear"], pad]),
            "filled": np.concatenate([kwargs["filled"], ~pad]),
        }

    monkeypatch.setattr(nonwear.FillGaps, "predict", fake_fill_predict)
    time = pd.date_range("2026-01-01", periods=5, freq="1s")

    result = nonwear.process(time, np.ones((5, 3)), None, fs=1.0)

    assert result["wear_fraction_recorded"] == pytest.approx(0.6)
    assert float(np.mean(result["wear_flag"])) == pytest.approx(0.3)


# --- the record of which samples the fill wrote --------------------------


def test_fill_gaps_records_exactly_the_samples_it_wrote():
    # Real FillGaps: the `filled` stream is True where, and only where, the library wrote a
    # sample, so it agrees with the fill values it placed there and with nothing else.
    fs = 10.0
    time = pd.date_range("2026-01-01", periods=300, freq="100ms")
    keep = np.r_[0:100, 160:300]
    rng = np.random.default_rng(1)
    accel = rng.normal(0.0, 0.2, (300, 3))[keep]
    result = nonwear.fill_gaps(time[keep], accel, np.full(len(keep), 30.0), np.ones(len(keep), dtype=bool), fs=fs)

    filled = result["filled"]
    assert filled.dtype == np.dtype(bool) and len(filled) == 300
    np.testing.assert_array_equal(np.flatnonzero(filled), np.arange(100, 160))
    np.testing.assert_array_equal(result["accel"][~filled], accel)
    assert (result["accel"][filled] == [0.0, 0.0, 1.0]).all()
    assert not result["wear_flag"][filled].any()


def test_fill_gaps_records_nothing_where_there_is_no_gap():
    time = pd.date_range("2026-01-01", periods=50, freq="100ms")
    result = nonwear.fill_gaps(time, np.zeros((50, 3)), None, np.ones(50, dtype=bool), fs=10.0)
    assert result["filled"].shape == (50,) and not result["filled"].any()


def test_the_filled_record_is_not_a_fill_value_a_caller_can_override(monkeypatch):
    captured = {}

    def fake_predict(self, *, time, **kwargs):
        captured["fill_values"] = dict(self.fill_values)
        return {"time": time, "accel": kwargs["accel"], "wear": kwargs["wear"], "filled": kwargs["filled"]}

    monkeypatch.setattr(nonwear.FillGaps, "predict", fake_predict)
    time = pd.date_range("2026-01-01", periods=3, freq="1s")
    # Not a fill value, so a caller's own is refused rather than overridden.
    with pytest.raises(ValueError, match="fill_values holds"):
        nonwear.fill_gaps(time, np.ones((3, 3)), None, np.ones(3, dtype=bool), fs=1.0,
                          fill_values={nonwear.FILLED_STREAM: False})
    nonwear.fill_gaps(time, np.ones((3, 3)), None, np.ones(3, dtype=bool), fs=1.0,
                      fill_values={"wear": False})
    assert captured["fill_values"][nonwear.FILLED_STREAM] is True
    assert nonwear.FILLED_STREAM not in nonwear.DEFAULT_FILL_VALUES


# --- the settings, refused before any work --------------------------------------------------------


@pytest.mark.parametrize(
    "settings, error, match",
    [
        ({"fs": 0}, ValueError, "fs must be above 0"),
        ({"fs": float("inf")}, ValueError, "fs must be a finite number"),
        ({"method": "van_hees"}, ValueError, "method must be one of"),
        ({"wear_kwargs": {"sd_threshold": 0.01}}, TypeError, r"wear_kwargs holds \['sd_threshold'\]"),
        ({"method": "detach", "wear_kwargs": {"sd_crit": 0.01}}, TypeError, "DETACH does not take"),
        ({"wear_kwargs": 0.013}, TypeError, "wear_kwargs must be a dict"),
        ({"fill_values": {"temp": 0.0}}, ValueError, r"fill_values holds \['temp'\]"),
        ({"fill_values": [0.0, 0.0, 1.0]}, TypeError, "fill_values must be a dict"),
    ],
)
def test_check_settings_refuses_by_name(settings, error, match):
    with pytest.raises(error, match=match):
        nonwear.check_settings(**settings)


def test_check_settings_accepts_each_method_s_own_names():
    nonwear.check_settings(method="accel_threshold", wear_kwargs={"sd_crit": 0.01, "window_length": 30})
    nonwear.check_settings(method="detach", wear_kwargs={"sd_thresh": 0.01},
                           fill_values={"accel": [0.0, 0.0, 1.0], "temperature": 0.0, "wear": False})


def test_check_settings_takes_the_step_s_own_names_and_defaults():
    import inspect

    step = inspect.signature(nonwear.process).parameters
    for name, parameter in inspect.signature(nonwear.check_settings).parameters.items():
        assert parameter.kind is parameter.KEYWORD_ONLY
        assert step[name].default == parameter.default


def test_an_unknown_wear_setting_is_refused_before_the_detector_runs(monkeypatch):
    def must_not_run(*args, **kwargs):
        raise AssertionError("the detector ran before the settings were checked")

    monkeypatch.setattr(nonwear.AccelThresholdWearDetection, "predict", must_not_run)
    time = pd.date_range("2026-01-01", periods=10, freq="1s")
    with pytest.raises(TypeError, match="wear_kwargs"):
        nonwear.process(time, np.ones((10, 3)), wear_kwargs={"window": 30})


def test_zone_aware_times_are_refused_rather_than_returned_in_utc():
    """The filled times are rebuilt from the times given; a zone would bring them back in UTC."""
    time = pd.date_range("2026-01-01", periods=10, freq="1s", tz="Europe/London")
    with pytest.raises(ValueError, match="time zone"):
        nonwear.process(time, np.ones((10, 3)))
    with pytest.raises(ValueError, match="time zone"):
        nonwear.fill_gaps(time, np.ones((10, 3)), None, np.ones(10, dtype=bool))


def test_a_session_worn_throughout_raises_no_division_warning_from_the_wear_rules():
    # scikit-digital-health pads a session worn throughout with two non-wear blocks of length 0 and divides by their
    # sum; the infinite ratio compares as the library intends, so that one warning says nothing to the user.
    fs = 12.5
    n = int(fs * 3600 * 6)  # a worn stretch of 3 hours or less at a recording's start counts as not worn
    time = np.datetime64("2025-01-01T00:00:00") + (np.arange(n) / fs * 1e9).astype("timedelta64[ns]")
    accel = np.random.default_rng(0).normal(0, 0.2, (n, 3)) + np.array([0.0, 0.0, 1.0])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        wear = nonwear.detect_wear(time, accel, fs=fs)
    assert wear.all()
    assert not [w for w in caught if "divide by zero" in str(w.message)]
