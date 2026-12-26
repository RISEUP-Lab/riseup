"""Tests for riseup.preprocessing.sensors.accelerometer.calibration.

Every test runs skdh's real fit on synthetic signals. The pin tests hold the
module's loop to ``skdh.preprocessing.CalibrateAccelerometer.predict``: with
the gravity band and the gain bound switched off and the last fit rejected
whatever its error (``apply_fit_above_target=False``), the outcome, the
coefficients and the corrected signal are skdh's own, exactly, on a recording
of ``min_hours`` or more and on one shorter than 12 hours. On a recording in
between, which skdh's code leaves uncalibrated while its documentation and van
Hees et al. (2014) fit all of it, the module fits all of it: the tests hold
that to skdh's outcome with ``min_hours`` set to the recording's length. The
real-ICL test is skip-guarded via icl_data_root (conftest.py).
"""

import warnings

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


def _mixed_gains():
    """Six orientations, each read both 10 % too high and 10 % too low, 12 hours in all: the fit lowers the error
    (from 0.1 g) but no correction brings it below 0.01 g."""
    high, low = (_still_orientations(2.0, 1.0, _SIX, scale=s)[1] for s in (1 / 1.1, 1 / 0.9))
    time, _ = _still_orientations(2.0, 2.0, _SIX)
    return time, np.concatenate([high, low])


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


def test_a_rejected_fit_leaves_the_signal_and_is_kept_apart_with_a_warning():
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
    with pytest.warns(UserWarning, match=r"Less than 12 hours of data \(6\.0 hours\)\. No Calibration performed"):
        result = calibration.calibrate(time, accel, fs=2.0, min_hours=12)
    assert result["calibrated"] is False and result["rejected_fit"] is None
    assert result["applied_fit"] is None
    assert result["accel"] is accel
    assert result["fit_report"] is None


# --- a recording shorter than min_hours: fitted on all of it, from 12 hours ----------------------


def test_the_default_is_the_methods_72_hours_and_the_floor_12():
    import inspect

    assert calibration.DEFAULT_MIN_HOURS == 72.0 and calibration.MIN_FIT_HOURS == 12
    assert inspect.signature(calibration.calibrate).parameters["min_hours"].default == calibration.DEFAULT_MIN_HOURS


@pytest.mark.parametrize("runner", ["axivity", "e4", "eplus"])
def test_every_command_takes_the_one_default(runner):
    """One default on every device: no command lowers it, as the E4 and EmbracePlus commands once did to calibrate
    their shorter sessions, which the fit on all of a short session now does."""
    import importlib

    module = importlib.import_module(f"riseup.run.{runner}")
    required = {"eplus": ["--min-block-s", "60"]}
    args = module.build_parser().parse_args(["--data-root", "/tmp/x", *required.get(runner, [])])
    assert args.calibration_min_hours == calibration.DEFAULT_MIN_HOURS
    assert type(args.calibration_min_hours) is float  # 72.0, not 72: the build settings' fingerprint reads the type


def test_the_12_hour_floor_is_a_build_setting_so_a_resume_across_it_is_refused(tmp_path):
    """The floor decides stored values (a session holding 12 hours up to ``min_hours`` was used as recorded before it,
    and is fitted now) and no flag sets it: a build records it, so a build begun without it is not resumed with it,
    even at the same ``--calibration-min-hours``."""
    from riseup.preprocessing.build_settings import BuildSettingsMismatch
    from riseup.preprocessing.io import canonical
    from riseup.run import _entry, axivity

    assert calibration.BUILD_SETTINGS["calibration_min_fit_hours"] == calibration.MIN_FIT_HOURS
    args = axivity.build_parser().parse_args(["--data-root", "/tmp/x"])
    before = {k: v for k, v in calibration.BUILD_SETTINGS.items() if k != "calibration_min_fit_hours"}
    started = _entry.build_settings("axivity", args, constants=before)
    now = _entry.build_settings("axivity", args, constants=calibration.BUILD_SETTINGS)
    assert started.settings["calibration_min_hours"] == now.settings["calibration_min_hours"] == 72.0
    assert now.settings["calibration_min_fit_hours"] == 12 and started.fingerprint != now.fingerprint
    canonical.start_build(tmp_path, command="test", overwrite=True, settings=started)
    with pytest.raises(BuildSettingsMismatch, match="the fewest hours of signal the calibration fits: started with none, now 12"):
        canonical.start_build(tmp_path, command="test", overwrite=False, settings=now)


def test_a_recording_shorter_than_min_hours_and_of_12_hours_or_more_is_fitted_on_all_of_it():
    # 15 hours in six orientations, against the default 72: one fit, on every sample.
    time, accel = _still_orientations(2.0, 2.5, _SIX, offset=0.03, scale=1.02)
    result = calibration.calibrate(time, accel, fs=2.0)
    assert result["calibrated"] is True and result["rejected_fit"] is None
    np.testing.assert_allclose(result["offset"], 0.03, atol=5e-3)
    np.testing.assert_allclose(result["scale"], 1.02, atol=5e-3)
    report = result["fit_report"]
    assert report["hours_used"] == 15.0
    assert report["n_still_windows"] == 15 * 360  # every 10-second window of the 15 hours


def test_a_fit_on_all_of_a_shorter_recording_is_rejected_by_the_same_tests():
    # One orientation for 13 hours: the still windows do not reach both sides of every axis.
    time, accel = _still_orientations(2.0, 13.0, [(0, 0, 1)])
    with pytest.warns(UserWarning, match="Recalibration not done"):
        result = calibration.calibrate(time, accel, fs=2.0)
    assert result["calibrated"] is False and result["accel"] is accel
    assert result["rejected_reason"] == "sphere" and result["fit_report"]["hours_used"] == 13.0
    # A gain of 1.3 passes skdh's error test, and the bound refuses it on a short recording as on a long one.
    time, accel = _still_orientations(2.0, 2.0, _SIX, scale=1.3)
    with pytest.warns(UserWarning, match="Recalibration not done"):
        bounded = calibration.calibrate(time, accel, fs=2.0)
    assert bounded["calibrated"] is False and bounded["rejected_reason"] == "gain"
    # The band, too: the six hours held at the range limit stay out of an 18-hour recording's one fit.
    time, accel = _rail_stuck()
    banded = _ours(time, accel, fs=2.0)
    assert banded["calibrated"] is True and banded["fit_report"]["hours_used"] == 18.0
    assert banded["fit_report"]["n_still_windows_outside_band_in_fit"] == 6 * 360


def test_the_floor_is_at_least_12_hours_as_skdh_counts_them():
    time, accel = _still_orientations(2.0, 2.0, _SIX, offset=0.03, scale=1.02)
    n = int(12 * 3600 * 2.0)
    assert len(accel) == n  # exactly 12 hours
    fitted = _ours(time, accel, fs=2.0)
    assert fitted["calibrated"] is True and fitted["fit_report"]["hours_used"] == 12.0
    with pytest.warns(UserWarning, match="Less than 12 hours of data"):
        short = calibration.calibrate(time[: n - 1], accel[: n - 1], fs=2.0)
    assert short["calibrated"] is False and short["fit_report"] is None and short["rejected_fit"] is None
    # skdh's own boundary at its least min_hours, 12: a 12-hour recording is fitted, one sample fewer is not.
    assert _skdh_alone(time, accel, fs=2.0, min_hours=12)
    assert not _skdh_alone(time[: n - 1], accel[: n - 1], fs=2.0, min_hours=12)


def test_a_recording_shorter_than_a_rounded_min_hours_is_fitted_on_all_of_it():
    # 30 hours round up to 36: a 32-hour recording is shorter than the first fit's 36, so the one fit reads all 32.
    time, accel = _still_orientations(2.0, 32 / 6, _SIX, offset=0.03, scale=1.02)
    assert calibration.CalibrateAccelerometer(min_hours=30).min_hours == 36
    result = _ours(time, accel, fs=2.0, min_hours=30)
    assert result["calibrated"] is True and result["fit_report"]["hours_used"] == 32.0
    assert result["fit_report"]["n_still_windows"] == 32 * 360


def test_without_fs_the_hours_are_counted_from_the_timestamps():
    # fs=None: the rate is read from the timestamps (2 Hz here), and the floor and the all-data fit follow it.
    time, accel = _still_orientations(2.0, 2.5, _SIX, offset=0.03, scale=1.02)
    fitted = _ours(time, accel)
    assert fitted["calibrated"] is True and fitted["fit_report"]["hours_used"] == 15.0
    n = int(10 * 3600 * 2.0)
    with pytest.warns(UserWarning, match=r"Less than 12 hours of data \(10\.0 hours\)"):
        short = calibration.calibrate(time[:n], accel[:n])
    assert short["calibrated"] is False and short["fit_report"] is None


def test_skdh_rounds_min_hours_up_to_a_multiple_of_twelve():
    # What --calibration-min-hours means: skdh rounds the hours up to a multiple of 12.
    assert calibration.CalibrateAccelerometer(min_hours=24).min_hours == 24
    assert calibration.CalibrateAccelerometer(min_hours=13).min_hours == 24
    assert calibration.CalibrateAccelerometer(min_hours=6).min_hours == 12


def test_an_accepted_fit_with_apply_false_is_reported_but_not_applied():
    time, accel = _still_orientations(2.0, 2.0, _SIX, offset=0.03, scale=1.02)
    result = calibration.calibrate(time, accel, fs=2.0, min_hours=12, apply=False)
    assert result["calibrated"] is False and result["accel"] is accel
    assert result["offset"] is not None and result["rejected_fit"] is None
    assert result["applied_fit"] is None  # nothing was applied
    np.testing.assert_allclose(result["scale"], 1.02, atol=5e-3)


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


def test_the_record_says_whether_the_term_ran():
    time = pd.date_range("2026-01-01", periods=5, freq="1s")
    accel = np.ones((5, 3))
    with pytest.warns(UserWarning, match="No Calibration performed"):
        assert calibration.calibrate(time, accel, temperature=np.ones(5))["temperature_term"] is True
        assert calibration.calibrate(time, accel)["temperature_term"] is False


# --- the loop is skdh's own: with the band and the gain bound off, skdh's outcome exactly -------

#: The module's three rules switched off (the band, the gain bound, and applying a last fit that did not meet the
#: target): what is left is skdh's own loop.
_SKDHS_OWN = dict(gravity_band_g=None, max_gain_difference=None, apply_fit_above_target=False)


def _skdh_alone(time, accel, *, temperature=None, fs=None, **settings):
    """skdh's public method on the same input, as the module called it before it had its own loop."""
    from riseup.preprocessing import timebase

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return calibration.CalibrateAccelerometer(**settings).predict(
            time=timebase.to_unix_seconds(time), accel=accel, fs=fs, apply=True, temperature=temperature)


def _ours(time, accel, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return calibration.calibrate(time, accel, **kwargs)


def _rail_stuck(fs=2.0, hours_stuck=6.0, seed=3):
    """Six still orientations, with hours in the middle where the x axis is held at an E4's highest
    reading (1.984 g): the first 12 hours hold three orientations and the stuck stretch."""
    time, accel = _still_orientations(fs, 2.0, _SIX, offset=0.01, scale=1.01, seed=seed)
    rng = np.random.default_rng(seed)
    n = int(hours_stuck * 3600 * fs)
    stuck = np.tile([1.984375, 0.2, -0.6], (n, 1)) + rng.normal(0, 0.002, size=(n, 3))
    stuck[:, 0] = 1.984375
    half = len(accel) // 2
    accel = np.concatenate([accel[:half], stuck, accel[half:]])
    return pd.date_range("2026-01-01", periods=len(accel), freq=f"{int(1000 / fs)}ms"), accel


def _pin_cases():
    fs = 2.0
    cases = {}
    time, accel = _still_orientations(fs, 2.0, _SIX, offset=0.03, scale=1.02)
    cases["accepted"] = dict(time=time, accel=accel, fs=fs, min_hours=12)
    cases["accepted, rate read off the time stamps"] = dict(time=time, accel=accel, min_hours=12)
    time, accel = _still_orientations(fs, 13.0, [(0, 0, 1)])
    cases["rejected: one orientation"] = dict(time=time, accel=accel, fs=fs, min_hours=12)
    # 12 h + 12 h + five samples: the last stretch adds less than one window.
    n = int(24 * 3600 * fs) + 5
    cases["rejected: a last stretch shorter than a window"] = dict(
        time=time[:n], accel=accel[:n], fs=fs, min_hours=12)
    time, accel = _still_orientations(fs, 1.0, _SIX)
    cases["too short"] = dict(time=time, accel=accel, fs=fs, min_hours=12)
    # The first 12 h hold one orientation, so the fit is accepted only once the stretch grows.
    time, accel = _still_orientations(fs, 2.5, [(0, 0, 1)] * 6 + _SIX, offset=-0.02, scale=0.98, seed=1)
    cases["accepted on a longer stretch"] = dict(time=time, accel=accel[: len(accel) - 7], fs=fs, min_hours=12)
    cases["accepted on a longer stretch"]["time"] = time[: len(accel) - 7]
    # A temperature that drifts, and a reading that drifts with it.
    time, accel = _still_orientations(fs, 2.0, _SIX, offset=0.02, scale=1.01, seed=2)
    temperature = 25.0 + 5.0 * np.sin(np.linspace(0, 12, len(accel)))
    accel = accel + (temperature - temperature.mean())[:, None] * np.array([[2e-3, -1e-3, 5e-4]])
    cases["accepted with the temperature term"] = dict(
        time=time, accel=accel, temperature=temperature, fs=fs, min_hours=12)
    time, accel = _rail_stuck()
    cases["an axis held at the range limit"] = dict(time=time, accel=accel, fs=fs, min_hours=12)
    # A last fit that lowers the error short of the target: skdh's code rejects it, the default applies it.
    time, accel = _mixed_gains()
    cases["an error lowered short of the target"] = dict(time=time, accel=accel, fs=fs, min_hours=12)
    cases["other settings"] = dict(time=time, accel=accel, fs=fs, min_hours=6, sphere_crit=0.5,
                                   sd_criteria=0.01, max_iter=50, tol=1e-8)
    return cases


_PIN_CASES = _pin_cases()


@pytest.mark.parametrize("name", list(_PIN_CASES))
def test_with_the_band_and_the_bound_off_the_loop_gives_skdhs_own_outcome_exactly(name):
    case = dict(_PIN_CASES[name])
    time, accel = case.pop("time"), case.pop("accel")
    theirs = _skdh_alone(time, accel, **case)
    ours = _ours(time, accel, **_SKDHS_OWN, **case)
    assert ours["gravity_band_g"] is None and ours["max_gain_difference"] is None

    if not theirs:  # shorter than 12 hours: nothing attempted
        assert ours["calibrated"] is False and ours["accel"] is accel
        assert ours["rejected_fit"] is None and ours["applied_fit"] is None and ours["fit_report"] is None
        return
    coefficients = {"offset": np.ravel(theirs["offset"]).tolist(), "scale": np.ravel(theirs["scale"]).tolist(),
                    "temperature_scale": np.ravel(theirs["temperature scale"]).tolist()}
    if theirs["accel"] is accel:  # skdh rejected: it returns the input itself
        assert ours["calibrated"] is False and ours["accel"] is accel
        assert ours["rejected_fit"] == coefficients and ours["applied_fit"] is None
    else:
        assert ours["calibrated"] is True
        assert ours["applied_fit"] == coefficients and ours["rejected_fit"] is None
        np.testing.assert_array_equal(ours["accel"], theirs["accel"])
        np.testing.assert_array_equal(ours["offset"], theirs["offset"])
        np.testing.assert_array_equal(ours["scale"], theirs["scale"])
        np.testing.assert_array_equal(ours["temperature_scale"], theirs["temperature scale"])
    assert ours["fit_report"]["n_still_windows_outside_band_in_fit"] is None


def _shorter_cases():
    """Recordings of at least 12 hours and shorter than the default ``min_hours``, each a whole number of 12 hours,
    so that skdh, given ``min_hours`` equal to the recording's length, fits all of it in one go."""
    fs = 2.0
    cases = {}
    time, accel = _still_orientations(fs, 2.0, _SIX, offset=0.03, scale=1.02)
    cases["accepted, 12 hours"] = dict(time=time, accel=accel, hours=12)
    # The first 12 hours hold one orientation: skdh with min_hours 12 would accept only the 24-hour fit.
    time, accel = _still_orientations(fs, 2.0, [(0, 0, 1)] * 6 + _SIX, offset=-0.02, scale=0.98, seed=1)
    cases["accepted, 24 hours"] = dict(time=time, accel=accel, hours=24)
    time, accel = _still_orientations(fs, 24.0, [(0, 0, 1)])
    cases["rejected, 24 hours"] = dict(time=time, accel=accel, hours=24)
    time, accel = _still_orientations(fs, 2.0, _SIX, offset=0.02, scale=1.01, seed=2)
    temperature = 25.0 + 5.0 * np.sin(np.linspace(0, 12, len(accel)))
    accel = accel + (temperature - temperature.mean())[:, None] * np.array([[2e-3, -1e-3, 5e-4]])
    cases["accepted with the temperature term, 12 hours"] = dict(time=time, accel=accel, hours=12,
                                                                 temperature=temperature)
    # The E4's usual case: a session shorter than min_hours whose fit lowers the error short of the target.
    time, accel = _mixed_gains()
    cases["rejected, an error lowered short of the target, 12 hours"] = dict(time=time, accel=accel, hours=12)
    return cases


_SHORTER_CASES = _shorter_cases()


@pytest.mark.parametrize("name", list(_SHORTER_CASES))
def test_a_shorter_recording_is_fitted_as_skdh_fits_it_with_min_hours_set_to_its_length(name):
    case = dict(_SHORTER_CASES[name])
    time, accel, hours = case.pop("time"), case.pop("accel"), case.pop("hours")
    assert len(accel) == int(hours * 3600 * 2.0)
    # skdh's own code attempts nothing on it at the default: here the module departs from it.
    assert not _skdh_alone(time, accel, fs=2.0, min_hours=calibration.DEFAULT_MIN_HOURS, **case)
    theirs = _skdh_alone(time, accel, fs=2.0, min_hours=hours, **case)
    ours = _ours(time, accel, fs=2.0, **_SKDHS_OWN, **case)
    assert ours["fit_report"]["hours_used"] == hours
    coefficients = {"offset": np.ravel(theirs["offset"]).tolist(), "scale": np.ravel(theirs["scale"]).tolist(),
                    "temperature_scale": np.ravel(theirs["temperature scale"]).tolist()}
    if theirs["accel"] is accel:
        assert name.startswith("rejected")
        assert ours["calibrated"] is False and ours["accel"] is accel and ours["rejected_fit"] == coefficients
    else:
        assert name.startswith("accepted")
        assert ours["calibrated"] is True and ours["applied_fit"] == coefficients
        np.testing.assert_array_equal(ours["accel"], theirs["accel"])


def test_the_pin_cases_reach_every_outcome():
    outcomes, lowered = set(), []
    for name, case in _PIN_CASES.items():
        case = dict(case)
        time, accel = case.pop("time"), case.pop("accel")
        result = _ours(time, accel, **_SKDHS_OWN, **case)
        outcomes.add("applied" if result["calibrated"] else
                     "rejected" if result["rejected_fit"] is not None else "not attempted")
        report = result["fit_report"]
        if result["rejected_reason"] == "error" and report["error_after_g"] < report["error_before_g"]:
            lowered.append(name)
            # the case apply_fit_above_target exists for: switched on alone, it applies the same fit
            applied = _ours(time, accel, **{**_SKDHS_OWN, "apply_fit_above_target": True}, **case)
            assert applied["calibrated"] is True and applied["target_met"] is False
            assert applied["applied_fit"] == result["rejected_fit"]
    assert outcomes == {"applied", "rejected", "not attempted"}
    # skdh's code rejects a fit that lowered the error short of the target, which the pin holds it to
    assert "an error lowered short of the target" in lowered
    # and the loop is entered more than once somewhere: a fit accepted past the first stretch
    later = dict(_PIN_CASES["accepted on a longer stretch"])
    report = _ours(later.pop("time"), later.pop("accel"), **_SKDHS_OWN, **later)["fit_report"]
    assert report["hours_used"] > 12


@pytest.mark.parametrize("name", [n for n in _PIN_CASES if n != "too short"])
def test_the_reported_errors_are_the_ones_skdhs_fit_tested(monkeypatch, name):
    # skdh's fit rounds its error before and after (`around`) and returns neither. Read them as it
    # rounds them, in the loop's last fit: that also holds `still_windows` to skdh's own rule.
    import skdh.preprocessing.calibrate as skdh_calibrate

    seen = []
    real_around = skdh_calibrate.around
    real_fit = calibration.CalibrateAccelerometer._do_iterative_closest_point_fit

    def spy(value, decimals=0):
        seen.append(float(real_around(value, decimals=decimals)))
        return real_around(value, decimals=decimals)

    def fit(self, store):
        seen.clear()
        return real_fit(self, store)

    monkeypatch.setattr(skdh_calibrate, "around", spy)
    monkeypatch.setattr(calibration.CalibrateAccelerometer, "_do_iterative_closest_point_fit", fit)
    case = dict(_PIN_CASES[name])
    report = _ours(case.pop("time"), case.pop("accel"), **_SKDHS_OWN, **case)["fit_report"]
    reported = [report["error_before_g"], report["error_after_g"]]
    if name.startswith("rejected"):
        # The sphere is not populated, so skdh computes the error before and makes no fit.
        assert seen == [reported[0]] and reported[1] == reported[0]
    else:
        assert len(seen) == 2 and seen == reported


# --- the gravity band -----------------------------------------------------------------------------


def test_the_band_keeps_windows_held_at_the_range_limit_out_of_the_fit():
    time, accel = _rail_stuck()
    banded = _ours(time, accel, fs=2.0, min_hours=12)
    assert banded["gravity_band_g"] == list(calibration.GRAVITY_BAND_G) == [0.5, 1.5]
    report = banded["fit_report"]
    # Six hours held at 1.984 g, each 10-s window still and about 2.08 g in size: all left out.
    assert report["n_still_windows_outside_band_in_fit"] == 6 * 360
    assert report["n_still_windows"] == 12 * 360
    assert banded["calibrated"] is True
    np.testing.assert_allclose(banded["scale"], 1.01, atol=5e-3)
    np.testing.assert_allclose(banded["offset"], 0.01, atol=5e-3)
    assert report["error_after_g"] < 0.01 and report["error_after_g"] < report["error_before_g"]
    assert report["hours_used"] == 18.0

    # The same recording without the stuck stretch gives the same fit to within the noise,
    # and without the band the stuck windows move it.
    keep = np.r_[0:6 * 7200, 12 * 7200:18 * 7200]
    clean = _ours(time[: 12 * 7200], accel[keep], fs=2.0, min_hours=12)
    np.testing.assert_allclose(banded["scale"], clean["scale"], atol=1e-3)
    unbanded = _ours(time, accel, fs=2.0, min_hours=12, gravity_band_g=None)
    fit = unbanded["applied_fit"] or unbanded["rejected_fit"]
    assert np.max(np.abs(np.asarray(fit["scale"]) - 1.01)) > 0.05


def test_the_band_leaves_a_recording_with_no_window_outside_it_exactly_as_it_was():
    for name in ("accepted", "accepted with the temperature term", "rejected: one orientation"):
        case = dict(_PIN_CASES[name])
        time, accel = case.pop("time"), case.pop("accel")
        banded, unbanded = _ours(time, accel, **case), _ours(time, accel, gravity_band_g=None, **case)
        # The count of windows left out is the one key that differs: 0 with the band, None without.
        assert banded["fit_report"]["n_still_windows_outside_band_in_fit"] == 0
        assert unbanded["fit_report"]["n_still_windows_outside_band_in_fit"] is None
        assert ({**banded["fit_report"], "n_still_windows_outside_band_in_fit": None} == unbanded["fit_report"])
        assert banded["applied_fit"] == unbanded["applied_fit"]
        assert banded["rejected_fit"] == unbanded["rejected_fit"]
        np.testing.assert_array_equal(banded["accel"], unbanded["accel"])


def test_the_band_takes_both_its_ends():
    means = np.array([[0.5, 0, 0], [1.5, 0, 0], [0.49, 0, 0], [1.51, 0, 0], [np.nan, 0, 0]])
    np.testing.assert_array_equal(calibration.within_gravity_band(means, (0.5, 1.5)),
                                  [True, True, False, False, False])
    assert calibration.within_gravity_band(means, None).all()


@pytest.mark.parametrize("band", [(1.0, 1.5), (0.5, 1.0), (1.5, 0.5), (-0.1, 1.5), (0.5,), "wide", 1.0])
def test_a_band_that_does_not_hold_one_g_is_refused(band):
    time = pd.date_range("2026-01-01", periods=5, freq="1s")
    with pytest.raises(ValueError, match="gravity_band_g"):
        calibration.calibrate(time, np.ones((5, 3)), gravity_band_g=band)


# --- the gain bound ---------------------------------------------------------------------------------


def test_a_fit_with_a_gain_outside_the_bound_is_rejected_and_the_signal_left_as_recorded():
    # A device reading 1 / 1.3 of gravity on every axis: each still window is about 0.77 g, inside the
    # band, and the fit that corrects it passes skdh's own test with a gain of 1.3.
    time, accel = _still_orientations(2.0, 2.0, _SIX, scale=1.3)
    unbounded = _ours(time, accel, fs=2.0, min_hours=12, max_gain_difference=None)
    assert unbounded["calibrated"] is True and unbounded["rejected_reason"] is None
    np.testing.assert_allclose(unbounded["scale"], 1.3, atol=5e-3)

    with pytest.warns(UserWarning, match="Recalibration not done"):
        bounded = calibration.calibrate(time, accel, fs=2.0, min_hours=12)
    assert bounded["max_gain_difference"] == calibration.MAX_GAIN_DIFFERENCE == 0.2
    assert bounded["calibrated"] is False and bounded["accel"] is accel
    assert bounded["offset"] is None and bounded["scale"] is None and bounded["applied_fit"] is None
    # The refused coefficients are kept, and why: the fit itself had passed the error test.
    assert bounded["rejected_fit"] == unbounded["applied_fit"]
    assert bounded["rejected_reason"] == "gain"
    assert bounded["fit_report"]["error_after_g"] < 0.01


def _nearly_all_stuck(fs=2.0):
    """23 hours lying still in many positions with the x axis held at an E4's highest reading, and a few
    minutes in the six orientations: what makes skdh accept a fit that shrinks the axes."""
    rng = np.random.default_rng(0)
    _, sound = _still_orientations(fs, 0.02, _SIX)
    n = int(600 * fs)
    stuck = []
    for _ in range(23 * 6):  # ten minutes in each position
        angle, size = rng.uniform(0, 2 * np.pi), np.sqrt(1 - rng.uniform(-1, 1) ** 2)
        block = np.tile([0.0, size * np.cos(angle), size * np.sin(angle)], (n, 1)) + rng.normal(0, 0.002, (n, 3))
        block[:, 0] = 1.984375
        stuck.append(block)
    half = len(sound) // 2
    accel = np.concatenate([sound[:half], *stuck, sound[half:]])
    return pd.date_range("2026-01-01", periods=len(accel), freq=f"{int(1000 / fs)}ms"), accel


def test_the_bound_refuses_the_degenerate_fit_a_stuck_axis_gives():
    time, accel = _nearly_all_stuck()
    degenerate = _ours(time, accel, fs=2.0, min_hours=12, **_SKDHS_OWN)
    assert degenerate["calibrated"] is True  # skdh's own test accepts it
    assert min(degenerate["applied_fit"]["scale"]) < 0.3
    bounded = _ours(time, accel, fs=2.0, min_hours=12, gravity_band_g=None)
    assert bounded["calibrated"] is False and bounded["accel"] is accel
    assert bounded["rejected_reason"] is not None


@pytest.mark.parametrize("gain, kept", [(1.2, True), (0.8, True), (1.21, False), (0.79, False), (-1.0, False),
                                        (float("nan"), False)])
def test_the_bound_keeps_both_its_ends_and_every_axis_must_be_inside(gain, kept):
    assert calibration.within_gain_bound([1.0, gain, 1.0], 0.2) is kept
    assert calibration.within_gain_bound([1.0, gain, 1.0], None) is True


def test_a_fit_outside_the_bound_is_made_again_on_more_hours_like_any_fit_not_accepted(monkeypatch):
    gains = iter([1.5, 1.02])

    def fit(self, store):
        return True, np.zeros(3), np.full(3, next(gains)), np.zeros((1, 3)), 0.0

    monkeypatch.setattr(calibration.CalibrateAccelerometer, "_do_iterative_closest_point_fit", fit)
    time, accel = _still_orientations(2.0, 4.0, _SIX)
    result = _ours(time, accel, fs=2.0, min_hours=12)
    assert result["calibrated"] is True and result["applied_fit"]["scale"] == [1.02] * 3
    assert result["fit_report"]["hours_used"] == 24.0


def test_a_rejected_fit_says_why():
    # Still in one orientation: the still windows do not reach both sides of every axis.
    time, accel = _still_orientations(2.0, 13.0, [(0, 0, 1)])
    assert _ours(time, accel, fs=2.0, min_hours=12)["rejected_reason"] == "sphere"
    # No still window at all.
    moving = np.random.default_rng(0).normal(0, 0.5, size=accel.shape)
    assert _ours(time, moving, fs=2.0, min_hours=12)["rejected_reason"] == "sphere"
    # Six orientations, each read both 10 % too high and 10 % too low: no correction brings them to 1 g. With the
    # last fit rejected whatever its error, as skdh's code ends, that is an "error"; by default the fit, which
    # lowers the error, is applied (test_a_last_fit_that_lowered_the_error_is_applied_above_the_target).
    time, accel = _mixed_gains()
    mixed = _ours(time, accel, fs=2.0, min_hours=12, apply_fit_above_target=False)
    assert mixed["rejected_fit"] is not None and mixed["rejected_reason"] == "error"
    assert set(calibration.REJECTED_REASONS) == {"error", "sphere", "gain"}
    # Nothing attempted, and a fit applied: no reason.
    assert _ours(time[:100], accel[:100], fs=2.0, min_hours=12)["rejected_reason"] is None
    time, accel = _still_orientations(2.0, 2.0, _SIX, offset=0.03, scale=1.02)
    assert _ours(time, accel, fs=2.0, min_hours=12)["rejected_reason"] is None


# --- the end of the loop: the last fit, when no fit met the target --------------------------------


def _calibrate_warning(time, accel, **kwargs):
    """``calibrate``'s outcome and the one warning it gave."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = calibration.calibrate(time, accel, **kwargs)
    (warning,) = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
    return result, warning


def _fit_never_meeting_the_target(monkeypatch, offset, scale):
    """Replace skdh's fit by one that returns the given coefficients and never meets the target."""
    def fit(self, store):
        return False, np.asarray(offset, dtype=float), np.asarray(scale, dtype=float), np.zeros((1, 3)), 0.0

    monkeypatch.setattr(calibration.CalibrateAccelerometer, "_do_iterative_closest_point_fit", fit)


def test_a_fit_that_meets_the_target_is_applied_with_target_met_and_no_warning():
    time, accel = _still_orientations(2.0, 2.0, _SIX, offset=0.03, scale=1.02)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any warning fails the test
        result = calibration.calibrate(time, accel, fs=2.0, min_hours=12)
    assert result["calibrated"] is True and result["target_met"] is True
    assert result["rejected_fit"] is None and result["rejected_reason"] is None
    report = result["fit_report"]
    assert report["error_after_g"] < calibration.TARGET_ERROR_G == 0.01
    assert report["error_after_g"] < report["error_before_g"]


def test_a_last_fit_that_lowered_the_error_is_applied_above_the_target():
    time, accel = _mixed_gains()
    result, warning = _calibrate_warning(time, accel, fs=2.0, min_hours=12)
    report = result["fit_report"]
    assert report["error_before_g"] == 0.1 and 0.01 <= report["error_after_g"] < report["error_before_g"]
    assert result["calibrated"] is True and result["target_met"] is False
    assert result["rejected_fit"] is None and result["rejected_reason"] is None
    assert result["accel"] is not accel and result["applied_fit"]["scale"] == np.ravel(result["scale"]).tolist()
    np.testing.assert_array_equal(result["accel"], (accel + result["offset"]) * result["scale"])
    assert warning.startswith("Recalibration applied above the target")
    assert (f"its calibration error stayed at or above 0.01 g (0.1 g before it, {report['error_after_g']:g} g after)"
            in warning)


def test_with_apply_fit_above_target_off_the_same_fit_is_rejected_as_skdhs_code_rejects_it():
    time, accel = _mixed_gains()
    applied = _ours(time, accel, fs=2.0, min_hours=12)
    result, warning = _calibrate_warning(time, accel, fs=2.0, min_hours=12, apply_fit_above_target=False)
    assert result["apply_fit_above_target"] is False and applied["apply_fit_above_target"] is True
    assert result["calibrated"] is False and result["accel"] is accel and result["target_met"] is None
    assert result["offset"] is None and result["applied_fit"] is None
    assert result["rejected_reason"] == "error" and result["rejected_fit"] == applied["applied_fit"]
    assert result["fit_report"] == applied["fit_report"]
    assert warning.startswith("Recalibration not done")
    assert "did not bring the calibration error below 0.01 g and below the error before it" in warning
    # skdh's own code, on the same recording, leaves it as recorded too.
    assert _skdh_alone(time, accel, fs=2.0, min_hours=12)["accel"] is accel


def test_a_last_fit_that_raised_the_error_is_rejected(monkeypatch):
    # A well-calibrated recording, and a fit that shifts the x axis by 0.05 g: the error rises.
    time, accel = _still_orientations(2.0, 2.0, _SIX)
    _fit_never_meeting_the_target(monkeypatch, offset=[0.05, 0.0, 0.0], scale=[1.0, 1.0, 1.0])
    result, warning = _calibrate_warning(time, accel, fs=2.0, min_hours=12)
    report = result["fit_report"]
    assert report["error_after_g"] > report["error_before_g"]
    assert result["calibrated"] is False and result["accel"] is accel and result["target_met"] is None
    assert result["rejected_reason"] == "error" and result["rejected_fit"]["offset"] == [0.05, 0.0, 0.0]
    assert warning.startswith("Recalibration not done") and "raised the calibration error" in warning


def test_a_last_fit_with_equal_errors_is_applied_as_not_higher(monkeypatch):
    # A shift too small to move the error at five decimals: the two errors are equal, which is not a rise.
    time, accel = _still_orientations(2.0, 2.0, _SIX)
    _fit_never_meeting_the_target(monkeypatch, offset=[1e-7, 0.0, 0.0], scale=[1.0, 1.0, 1.0])
    result, warning = _calibrate_warning(time, accel, fs=2.0, min_hours=12)
    report = result["fit_report"]
    assert report["error_after_g"] == report["error_before_g"] < 0.01
    assert result["calibrated"] is True and result["target_met"] is False
    assert result["applied_fit"]["offset"] == [1e-7, 0.0, 0.0]
    assert warning.startswith("Recalibration applied above the target")
    assert "it did not lower the calibration error" in warning


def test_a_last_fit_with_a_gain_outside_the_bound_is_rejected_whatever_its_error(monkeypatch):
    # A device reading 1 / 1.5 of gravity (each still window about 0.67 g, inside the band), and a fit that corrects
    # it with a gain of 1.5 but does not meet the target: skdh's code would call it an "error"; its gain is tested.
    time, accel = _still_orientations(2.0, 2.0, _SIX, scale=1.5)
    _fit_never_meeting_the_target(monkeypatch, offset=[0.0, 0.0, 0.0], scale=[1.5, 1.5, 1.5])
    result, warning = _calibrate_warning(time, accel, fs=2.0, min_hours=12)
    assert result["fit_report"]["error_after_g"] < result["fit_report"]["error_before_g"]
    assert result["calibrated"] is False and result["accel"] is accel and result["target_met"] is None
    assert result["rejected_reason"] == "gain" and result["rejected_fit"]["scale"] == [1.5, 1.5, 1.5]
    assert warning.startswith("Recalibration not done") and "rescales an axis by more than 0.2" in warning
    # With the last fit rejected as skdh's code rejects it, the gain is tested only on a fit that met the target.
    off = _ours(time, accel, fs=2.0, min_hours=12, apply_fit_above_target=False)
    assert off["calibrated"] is False and off["rejected_reason"] == "error"
    # With no bound, the fit lowered the error and is applied above the target.
    unbounded = _ours(time, accel, fs=2.0, min_hours=12, max_gain_difference=None)
    assert unbounded["calibrated"] is True and unbounded["target_met"] is False


def test_where_no_fit_could_be_made_nothing_is_applied_though_the_errors_are_equal():
    # One orientation: no fit is made, so the coefficients are the identity and the two errors equal, which
    # would pass "not higher" if the sphere were not tested first.
    time, accel = _still_orientations(2.0, 13.0, [(0, 0, 1)])
    result, warning = _calibrate_warning(time, accel, fs=2.0, min_hours=12)
    report = result["fit_report"]
    assert report["error_after_g"] == report["error_before_g"]
    assert result["rejected_fit"] == {"offset": [0.0] * 3, "scale": [1.0] * 3, "temperature_scale": [0.0] * 3}
    assert result["calibrated"] is False and result["target_met"] is None and result["rejected_reason"] == "sphere"
    assert warning.startswith("Recalibration not done") and "could not be made" in warning
    # One still window is not a fit either, and no still window at all leaves no error to compare.
    one = np.random.default_rng(0).normal(0, 0.5, size=accel.shape)
    one[:20] = [1.0, 0.0, 0.0]
    for moving in (one, np.random.default_rng(1).normal(0, 0.5, size=accel.shape)):
        outcome = _ours(time, moving, fs=2.0, min_hours=12)
        assert outcome["calibrated"] is False and outcome["rejected_reason"] == "sphere"
    assert _ours(time, one, fs=2.0, min_hours=12)["fit_report"]["n_still_windows"] == 1


def test_a_last_fit_applied_above_the_target_is_reported_and_not_applied_under_apply_false():
    time, accel = _mixed_gains()
    result, warning = _calibrate_warning(time, accel, fs=2.0, min_hours=12, apply=False)
    assert result["calibrated"] is False and result["accel"] is accel and result["applied_fit"] is None
    assert result["target_met"] is False and result["offset"] is not None and result["rejected_fit"] is None
    # Nothing is applied, and the warning says so.
    assert warning.startswith("Recalibration above the target reported, not applied (apply is False)")
    assert "on all of it, is kept, though its calibration error stayed at or above 0.01 g" in warning
    assert "is applied" not in warning


def test_a_last_fit_whose_error_is_not_a_number_is_rejected_for_its_error(monkeypatch):
    # An error after that is not a number is never "not higher": a test of `after > before` would apply this fit.
    time, accel = _still_orientations(2.0, 2.0, _SIX)
    _fit_never_meeting_the_target(monkeypatch, offset=[np.nan, 0.0, 0.0], scale=[1.0, 1.0, 1.0])
    result, warning = _calibrate_warning(time, accel, fs=2.0, min_hours=12)
    report = result["fit_report"]
    assert np.isnan(report["error_after_g"]) and not np.isnan(report["error_before_g"])
    assert result["rejected_reason"] == "error" and result["calibrated"] is False
    assert result["accel"] is accel and result["target_met"] is None and result["applied_fit"] is None
    assert warning.startswith("Recalibration not done")


def test_a_stretch_that_meets_the_target_with_a_gain_outside_the_bound_leaves_the_decision_to_the_last_fit(
    monkeypatch
):
    # 24 hours, so two fits: the first, on 12 hours, meets skdh's test with a gain of 1.5, which the bound refuses,
    # so the loop goes on; the last, on all 24, does not meet the target, and is decided as any last fit is.
    time, accel = _still_orientations(2.0, 4.0, _SIX, scale=1.02)

    def two_fits(last_scale):
        fits = iter([(True, np.full(3, 1.5)), (False, np.full(3, last_scale))])

        def fit(self, store):
            finished, scale = next(fits)
            return finished, np.zeros(3), scale, np.zeros((1, 3)), 0.0
        monkeypatch.setattr(calibration.CalibrateAccelerometer, "_do_iterative_closest_point_fit", fit)

    two_fits(1.02)  # the last fit corrects the 2 % and lowers the error: applied above the target
    result, warning = _calibrate_warning(time, accel, fs=2.0, min_hours=12)
    assert result["fit_report"]["hours_used"] == 24.0
    assert result["fit_report"]["error_after_g"] < result["fit_report"]["error_before_g"]
    assert result["calibrated"] is True and result["target_met"] is False
    assert result["applied_fit"]["scale"] == [1.02] * 3
    assert warning.startswith("Recalibration applied above the target")
    assert "no fit met the target with every gain within the bound" in warning
    two_fits(1.3)  # the last fit's gain is outside the bound too: rejected for it
    result = _ours(time, accel, fs=2.0, min_hours=12)
    assert result["calibrated"] is False and result["rejected_reason"] == "gain"
    assert result["rejected_fit"]["scale"] == [1.3] * 3
    # With the setting off, skdh's end: a last fit that did not meet the target is an "error", whatever its gain.
    two_fits(1.3)
    assert _ours(time, accel, fs=2.0, min_hours=12, apply_fit_above_target=False)["rejected_reason"] == "error"


def test_a_last_fit_applied_above_the_target_keeps_its_temperature_term(monkeypatch):
    # A recording 2 % low, with a temperature: the last fit corrects the 2 % and carries a temperature coefficient,
    # lowers the error short of the target, and is applied with its temperature term, as skdh applies one.
    time, accel = _still_orientations(2.0, 2.0, _SIX, scale=1.02)
    temperature = 25.0 + 2.0 * np.sin(np.linspace(0, 12, len(accel)))
    temperature_scale = np.array([[1e-4, -1e-4, 0.0]])

    def fit(self, store):
        return False, np.zeros(3), np.full(3, 1.02), temperature_scale, 25.0

    monkeypatch.setattr(calibration.CalibrateAccelerometer, "_do_iterative_closest_point_fit", fit)
    result, warning = _calibrate_warning(time, accel, temperature=temperature, fs=2.0, min_hours=12)
    assert result["temperature_term"] is True
    assert result["fit_report"]["error_after_g"] < result["fit_report"]["error_before_g"]
    assert result["calibrated"] is True and result["target_met"] is False
    assert result["applied_fit"]["temperature_scale"] == temperature_scale.ravel().tolist()
    np.testing.assert_array_equal(
        result["accel"], (accel + result["offset"]) * result["scale"] + (temperature - 25.0)[:, None] * temperature_scale)
    assert warning.startswith("Recalibration applied above the target")


def test_a_last_fit_failing_both_the_gain_bound_and_the_error_is_rejected_for_its_gain(monkeypatch):
    # A well-calibrated recording and a fit scaling every axis by 1.5: the error rises and the gain is outside the
    # bound. The gain is tested first, so it is the reason given.
    time, accel = _still_orientations(2.0, 2.0, _SIX)
    _fit_never_meeting_the_target(monkeypatch, offset=[0.0, 0.0, 0.0], scale=[1.5, 1.5, 1.5])
    result, warning = _calibrate_warning(time, accel, fs=2.0, min_hours=12)
    assert result["fit_report"]["error_after_g"] > result["fit_report"]["error_before_g"]
    assert result["calibrated"] is False and result["rejected_reason"] == "gain"
    assert "rescales an axis by more than 0.2" in warning
    # Without the bound, the same fit is rejected for the error it raised.
    assert _ours(time, accel, fs=2.0, min_hours=12, max_gain_difference=None)["rejected_reason"] == "error"


def test_applying_a_fit_above_the_target_is_a_build_setting_so_a_resume_across_it_is_refused(tmp_path):
    """The rule decides stored values (a session whose last fit lowered the error short of 0.01 g was used as
    recorded without it, and is corrected with it) and no flag sets it: a build records it."""
    import inspect

    from riseup.preprocessing.build_settings import BuildSettingsMismatch
    from riseup.preprocessing.io import canonical
    from riseup.run import _entry, axivity

    assert calibration.APPLY_FIT_ABOVE_TARGET is True
    assert inspect.signature(calibration.calibrate).parameters["apply_fit_above_target"].default is True
    assert calibration.BUILD_SETTINGS["calibration_apply_fit_above_target"] is True
    args = axivity.build_parser().parse_args(["--data-root", "/tmp/x"])
    before = {k: v for k, v in calibration.BUILD_SETTINGS.items() if k != "calibration_apply_fit_above_target"}
    started = _entry.build_settings("axivity", args, constants=before)
    now = _entry.build_settings("axivity", args, constants=calibration.BUILD_SETTINGS)
    assert now.settings["calibration_apply_fit_above_target"] is True and started.fingerprint != now.fingerprint
    canonical.start_build(tmp_path, command="test", overwrite=True, settings=started)
    with pytest.raises(BuildSettingsMismatch, match="applying a calibration fit that misses its error target: started with none, now on"):
        canonical.start_build(tmp_path, command="test", overwrite=False, settings=now)


@pytest.mark.parametrize("bound", [0.0, 1.0, -0.2, "wide", (0.8, 1.2)])
def test_a_gain_bound_that_is_no_share_of_one_is_refused(bound):
    time = pd.date_range("2026-01-01", periods=5, freq="1s")
    with pytest.raises(ValueError, match="max_gain_difference"):
        calibration.calibrate(time, np.ones((5, 3)), max_gain_difference=bound)


# --- real ICL data, skip-guarded --------------------------------------------


def test_calibrate_real_icl_sub001(icl_data_root):
    from riseup.preprocessing.datasets.axivity import adapt, fetch

    # Real signal, read through the Axivity adapter -- the one path there is.
    df, _ = adapt.adapt_subject(fetch.fetch_subject(icl_data_root, "sub-001", progress=False))
    accel = df[["x", "y", "z"]].to_numpy()
    temperature = df["temperature"].to_numpy()

    result = calibration.calibrate(df["time"], accel, temperature=temperature)

    assert result["calibrated"] is True  # a long recording: the first fit reads its first 72 hours
    assert np.all(np.isfinite(result["offset"]))
    assert np.all(np.isfinite(result["scale"]))
    assert result["accel"].shape == accel.shape


# --- the settings and the inputs, refused before any work ------------------------------------------


@pytest.mark.parametrize(
    "settings, error, match",
    [
        ({"fs": 0}, ValueError, "fs must be above 0"),
        ({"fs": float("inf")}, ValueError, "fs must be a finite number"),
        ({"apply": "yes"}, TypeError, "apply must be True or False"),
        ({"apply_fit_above_target": 1}, TypeError, "apply_fit_above_target must be True or False"),
        ({"sphere_crit": -0.1}, ValueError, "sphere_crit must be 0 or more"),
        ({"min_hours": -12}, ValueError, "min_hours must be 0 or more"),
        ({"min_hours": float("nan")}, ValueError, "min_hours must be a finite number"),
        ({"sd_criteria": 0}, ValueError, "sd_criteria must be above 0"),
        ({"max_iter": 0}, ValueError, "max_iter must be 1 or more"),
        ({"max_iter": 2.5}, ValueError, "max_iter must be a whole number"),
        ({"tol": -1e-10}, ValueError, "tol must be 0 or more"),
        ({"tol": "small"}, TypeError, "tol must be a number"),
        ({"gravity_band_g": (1.5, 0.5)}, ValueError, "gravity_band_g"),
        ({"max_gain_difference": 1.0}, ValueError, "max_gain_difference"),
    ],
)
def test_check_settings_refuses_by_name(settings, error, match):
    with pytest.raises(error, match=match):
        calibration.check_settings(**settings)


@pytest.mark.parametrize(
    "settings",
    [{}, {"fs": 32.0, "min_hours": 0, "sphere_crit": 0, "tol": 0, "max_iter": 1000.0},
     {"gravity_band_g": None, "max_gain_difference": None, "apply": False, "apply_fit_above_target": False}],
)
def test_check_settings_accepts_what_the_fit_can_use(settings):
    calibration.check_settings(**settings)


def test_check_settings_takes_the_step_s_own_names_and_defaults():
    import inspect

    step = inspect.signature(calibration.calibrate).parameters
    for name, parameter in inspect.signature(calibration.check_settings).parameters.items():
        assert parameter.kind is parameter.KEYWORD_ONLY
        assert step[name].default == parameter.default


def test_a_bad_setting_is_refused_before_the_fit_is_built(monkeypatch):
    def must_not_run(*args, **kwargs):
        raise AssertionError("the fit was built before the settings were checked")

    monkeypatch.setattr(calibration, "CalibrateAccelerometer", must_not_run)
    time = pd.date_range("2026-01-01", periods=5, freq="1s")
    with pytest.raises(ValueError, match="sd_criteria"):
        calibration.calibrate(time, np.ones((5, 3)), sd_criteria=0)


@pytest.mark.parametrize("which", ["accel", "temperature"])
def test_arrays_that_do_not_line_up_with_the_times_are_refused_by_name(which):
    time = pd.date_range("2026-01-01", periods=5, freq="1s")
    accel, temperature = np.ones((5, 3)), np.ones(5)
    if which == "accel":
        accel = np.ones((4, 3))
    else:
        temperature = np.ones(6)
    with pytest.raises(ValueError, match=f"{which} must"):
        calibration.calibrate(time, accel, temperature=temperature)
