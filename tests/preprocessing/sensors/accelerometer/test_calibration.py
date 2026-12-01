"""Tests for riseup.preprocessing.sensors.accelerometer.calibration.

Monkeypatched-skdh tests check the wrapper's own unix-seconds conversion
and empty-dict normalization (fast, deterministic). One real-skdh smoke
test runs the actual CalibrateAccelerometer on synthetic data sized past
its min_hours floor. The real-ICL test is skip-guarded via icl_data_root
(conftest.py).
"""

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing.sensors.accelerometer import calibration


# --- timebase.to_unix_seconds (one definition) ------------------------------


def test_to_unix_seconds_round_trips():
    from riseup.preprocessing import timebase

    time = pd.date_range("2026-01-01", periods=5, freq="1s")
    seconds = timebase.to_unix_seconds(time)
    back = pd.to_datetime(seconds * 1e9, unit="ns")
    np.testing.assert_array_equal(
        back.values.astype("datetime64[ns]"),
        pd.DatetimeIndex(time).values.astype("datetime64[ns]"),
    )


# --- calibrate, monkeypatched skdh --------------------------------------


def test_calibrate_normalizes_insufficient_data_to_predictable_dict(monkeypatch):
    monkeypatch.setattr(
        calibration.CalibrateAccelerometer, "predict", lambda self, **kwargs: {}
    )
    time = pd.date_range("2026-01-01", periods=5, freq="1s")
    accel = np.ones((5, 3))

    result = calibration.calibrate(time, accel)

    assert result["calibrated"] is False
    assert result["accel"] is accel
    assert result["offset"] is None
    assert result["scale"] is None
    assert result["temperature_scale"] is None


def test_calibrate_passes_through_successful_result(monkeypatch):
    captured = {}

    def fake_predict(self, *, time, accel, fs, apply, temperature):
        captured["time"] = time
        captured["fs"] = fs
        return {
            "accel": accel * 2,
            "offset": np.array([0.1, 0.1, 0.1]),
            "scale": np.array([1.0, 1.0, 1.0]),
            "temperature scale": np.array([0.0, 0.0, 0.0]),
        }

    monkeypatch.setattr(calibration.CalibrateAccelerometer, "predict", fake_predict)
    time = pd.date_range("2026-01-01", periods=5, freq="1s")
    accel = np.ones((5, 3))

    result = calibration.calibrate(time, accel, fs=1.0)

    assert result["calibrated"] is True
    np.testing.assert_array_equal(result["accel"], accel * 2)
    np.testing.assert_array_equal(result["temperature_scale"], np.zeros(3))
    # time was converted to unix seconds before being handed to skdh
    assert captured["time"].dtype == np.float64
    assert captured["fs"] == 1.0


# --- real skdh, synthetic data sized past min_hours ---------------------


def test_calibrate_runs_real_skdh_on_synthetic_data():
    rng = np.random.default_rng(0)
    fs = 10.0
    n = int(73 * 3600 * fs)  # just over the default 72-hour floor
    time = pd.date_range("2026-01-01", periods=n, freq="100ms")
    accel = np.zeros((n, 3))
    accel[:, 2] = 1.0
    accel += rng.normal(0, 0.05, size=(n, 3))
    temperature = np.full(n, 28.0)

    result = calibration.calibrate(time, accel, temperature=temperature, fs=fs)

    assert result["accel"].shape == accel.shape
    if result["calibrated"]:
        assert result["offset"] is not None
        assert result["scale"] is not None


# --- a rejected fit is not a calibration ---------------------------------------------------------


def _still_orientations(fs, hours_each, orientations, *, offset=0.0, scale=1.0, seed=0):
    """Still periods in the given gravity orientations, distorted by a known offset and scale."""
    rng = np.random.default_rng(seed)
    n_each = int(hours_each * 3600 * fs)
    blocks = []
    for g in orientations:
        block = np.tile(np.asarray(g, dtype=float), (n_each, 1))
        blocks.append(block + rng.normal(0, 0.002, size=block.shape))
    true = np.concatenate(blocks)
    measured = true / scale - offset  # so that (measured + offset) * scale is the truth
    time = pd.date_range("2026-01-01", periods=len(true), freq=f"{int(1000 / fs)}ms")
    return time, measured


_SIX = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]


def test_an_accepted_fit_is_applied_and_reported():
    time, accel = _still_orientations(2.0, 2.0, _SIX, offset=0.03, scale=1.02)
    result = calibration.calibrate(time, accel, fs=2.0, min_hours=12)
    assert result["calibrated"] is True
    assert result["rejected_fit"] is None
    assert result["accel"] is not accel
    np.testing.assert_allclose(result["offset"], 0.03, atol=5e-3)
    np.testing.assert_allclose(result["scale"], 1.02, atol=5e-3)
    assert result["temperature_term"] is False
    # The applied fit's coefficients, as plain lists for the QC record.
    fit = result["applied_fit"]
    assert set(fit) == {"offset", "scale", "temperature_scale"}
    assert all(len(v) == 3 and all(isinstance(x, float) for x in v) for v in fit.values())
    np.testing.assert_allclose(fit["offset"], np.ravel(result["offset"]))
    np.testing.assert_allclose(fit["scale"], np.ravel(result["scale"]))


def test_a_rejected_fit_leaves_the_signal_and_is_kept_apart_with_skdhs_own_warning():
    # Still in one orientation only: the sphere is not populated, the fit never succeeds, and
    # skdh returns the input array beside its last coefficients, warning and nothing else.
    time, accel = _still_orientations(2.0, 13.0, [(0, 0, 1)])
    with pytest.warns(UserWarning, match="Recalibration not done"):
        result = calibration.calibrate(time, accel, fs=2.0, min_hours=12)
    assert result["calibrated"] is False
    assert result["accel"] is accel
    assert result["offset"] is None and result["scale"] is None
    assert result["applied_fit"] is None
    fit = result["rejected_fit"]
    assert set(fit) == {"offset", "scale", "temperature_scale"}
    assert all(len(v) == 3 and all(isinstance(x, float) for x in v) for v in fit.values())


def test_too_little_data_attempts_no_fit():
    time, accel = _still_orientations(2.0, 1.0, _SIX)
    with pytest.warns(UserWarning, match="No Calibration performed"):
        result = calibration.calibrate(time, accel, fs=2.0, min_hours=12)
    assert result["calibrated"] is False and result["rejected_fit"] is None
    assert result["applied_fit"] is None
    assert result["accel"] is accel


def test_skdh_rounds_min_hours_up_to_a_multiple_of_twelve():
    # What --calibration-min-hours means: skdh rounds the hours up to a multiple of 12.
    assert calibration.CalibrateAccelerometer(min_hours=24).min_hours == 24
    assert calibration.CalibrateAccelerometer(min_hours=13).min_hours == 24
    assert calibration.CalibrateAccelerometer(min_hours=6).min_hours == 12


def test_an_accepted_fit_with_apply_false_is_reported_but_not_applied(monkeypatch):
    def fake_predict(self, *, time, accel, fs, apply, temperature):
        assert apply is True  # skdh always applies: that is how a rejection is detected
        return {"accel": accel + 1, "offset": np.zeros(3), "scale": np.ones(3),
                "temperature scale": np.zeros((1, 3))}

    monkeypatch.setattr(calibration.CalibrateAccelerometer, "predict", fake_predict)
    accel = np.ones((5, 3))
    result = calibration.calibrate(pd.date_range("2026-01-01", periods=5, freq="1s"), accel,
                                   apply=False)
    assert result["calibrated"] is False and result["accel"] is accel
    assert result["offset"] is not None and result["rejected_fit"] is None
    assert result["applied_fit"] is None  # nothing was applied


# --- the temperature term runs only on the sensor's own temperature ----------------------------


def test_a_skin_thermometer_is_not_given_to_the_calibration():
    temperature = np.full(4, 33.0)
    assert calibration.temperature_for_calibration(temperature, "skin") is None
    assert calibration.temperature_for_calibration(temperature, "device") is temperature
    # a pathway that declares nothing keeps the channel, as before
    assert calibration.temperature_for_calibration(temperature, None) is temperature
    assert calibration.temperature_for_calibration(None, "device") is None
    with pytest.raises(ValueError, match="temperature_kind"):
        calibration.temperature_for_calibration(temperature, "wrist")


def test_the_record_says_whether_the_term_ran(monkeypatch):
    monkeypatch.setattr(calibration.CalibrateAccelerometer, "predict", lambda self, **kw: {})
    time = pd.date_range("2026-01-01", periods=5, freq="1s")
    accel = np.ones((5, 3))
    assert calibration.calibrate(time, accel, temperature=np.ones(5))["temperature_term"] is True
    assert calibration.calibrate(time, accel)["temperature_term"] is False


# --- real ICL data, skip-guarded --------------------------------------------


def test_calibrate_real_icl_sub001(icl_data_root):
    from riseup.preprocessing.datasets.axivity import adapt, fetch

    # Real signal, read through the Axivity adapter -- the one path there is.
    df, _ = adapt.adapt_subject(fetch.fetch_subject(icl_data_root, "sub-001", progress=False))
    accel = df[["x", "y", "z"]].to_numpy()
    temperature = df["temperature"].to_numpy()

    result = calibration.calibrate(df["time"], accel, temperature=temperature)

    assert result["calibrated"] is True  # a long recording clears the 72-hour default floor
    assert np.all(np.isfinite(result["offset"]))
    assert np.all(np.isfinite(result["scale"]))
    assert result["accel"].shape == accel.shape
