"""Tests for riseup.preprocessing.sensors.accelerometer.axis_checks.

One synthetic hour at 4 Hz, a quarter of an hour for each kind of window, so
every share is a quarter and every rule is told apart from the others.
"""

import numpy as np
import pytest

from riseup.preprocessing.sensors.accelerometer import axis_checks, calibration

FS = 4.0
QUARTER = int(900 * FS)  # samples in 15 minutes
N_10S = 90  # 10-second windows in 15 minutes


def _hour(seed=0):
    rng = np.random.default_rng(seed)
    # 1. resting on the z axis, the sensor's own noise on every axis: still, about 1 g
    resting = np.tile([0.0, 0.0, 1.0], (QUARTER, 1)) + rng.normal(0, 0.002, (QUARTER, 3))
    # 2. the x axis held at the highest reading of a +/-2 g device, the others resting
    held = np.tile([0.0, 0.2, -0.6], (QUARTER, 1)) + rng.normal(0, 0.002, (QUARTER, 3))
    held[:, 0] = 1.984375
    # 3. the device moves on y and z while x does not change at all
    flat = np.tile([0.0, 0.0, 1.0], (QUARTER, 1)) + rng.normal(0, 0.1, (QUARTER, 3))
    flat[:, 0] = 0.25
    # 4. no axis changes at all: nothing moves, so nothing is flat *while moving*
    frozen = np.tile([0.0, 0.0, 1.0], (QUARTER, 1))
    return np.concatenate([resting, held, flat, frozen])


def _report(accel, **overrides):
    settings = dict(fs=FS, accel_range_g=2.0, sd_criteria=0.013, gravity_band_g=calibration.GRAVITY_BAND_G)
    return axis_checks.axis_report(accel, **{**settings, **overrides})


def test_each_rule_counts_its_own_quarter_of_the_hour():
    report = _report(_hour())
    assert tuple(report) == axis_checks.AXIS_REPORT_KEYS
    # GGIR: only the held quarter has over 30 % of an axis beyond 2 - 0.5 g.
    assert report["frac_windows_clipping"] == 0.25
    # UK Biobank: an unchanging axis beyond 1.5 g. The frozen quarter's axes are unchanging and within it.
    assert report["frac_windows_axis_stuck"] == 0.25
    # One axis unchanging while another moves: the third quarter, and not the frozen fourth.
    assert report["frac_windows_axis_flat_while_moving"] == 0.25
    # Still: the resting, held and frozen quarters; of them the held one is about 2.08 g in size.
    assert report["n_still_windows"] == 3 * N_10S
    assert report["n_still_windows_above_gravity_band"] == N_10S
    assert report["n_still_windows_below_gravity_band"] == 0


def test_an_axis_held_near_0_g_is_counted_below_the_band_where_no_rail_rule_sees_it():
    # Lying on the z axis, which reads a single count below 0 g instead of 1 g.
    rng = np.random.default_rng(0)
    accel = np.tile([0.2, 0.3, 0.0], (QUARTER, 1)) + rng.normal(0, 0.002, (QUARTER, 3))
    accel[:, 2] = -0.015625
    report = _report(accel)
    assert report["n_still_windows_below_gravity_band"] == N_10S
    assert report["n_still_windows_above_gravity_band"] == 0
    assert report["frac_windows_clipping"] == report["frac_windows_axis_stuck"] == 0.0


def test_one_sample_far_beyond_the_range_makes_its_window_clipping():
    accel = _hour()
    assert _report(accel[:QUARTER])["frac_windows_clipping"] == 0.0
    accel[10, 1] = -2.3  # beyond 1.5 x (2 - 0.5) g
    assert _report(accel[:QUARTER])["frac_windows_clipping"] == 1.0
    accel[10, 1] = -2.2  # near the range's end, but one sample is not 30 %
    assert _report(accel[:QUARTER])["frac_windows_clipping"] == 0.0


def test_a_check_that_cannot_run_is_none_never_zero():
    accel = _hour()
    undeclared = _report(accel, accel_range_g=None)
    assert undeclared["frac_windows_clipping"] is None
    assert undeclared["frac_windows_axis_stuck"] == 0.25
    unbanded = _report(accel, gravity_band_g=None)
    assert unbanded["n_still_windows_below_gravity_band"] is None
    assert unbanded["n_still_windows_above_gravity_band"] is None
    assert unbanded["n_still_windows"] == 3 * N_10S
    # Nine seconds: no whole window of either length.
    assert _report(accel[: int(9 * FS)]) == dict.fromkeys(axis_checks.AXIS_REPORT_KEYS)
    # Ten minutes: 10-second windows, no 15-minute one.
    short = _report(accel[: int(600 * FS)])
    assert short["frac_windows_clipping"] is None and short["n_still_windows"] == 60


def test_the_signal_is_left_as_it_was():
    accel = _hour()
    before = accel.copy()
    _report(accel)
    np.testing.assert_array_equal(accel, before)


@pytest.mark.parametrize("sd_criteria, n_still", [(0.013, 3 * N_10S), (0.0005, N_10S)])
def test_still_and_moving_follow_the_calibrations_criterion(sd_criteria, n_still):
    # Under a criterion below the sensor's noise only the frozen quarter is still, and the held
    # quarter's x axis is then flat while its other axes "move".
    report = _report(_hour(), sd_criteria=sd_criteria)
    assert report["n_still_windows"] == n_still
    assert report["frac_windows_axis_flat_while_moving"] == (0.25 if sd_criteria == 0.013 else 0.5)


def test_a_column_ordered_signal_is_read_in_place_and_counts_the_same():
    # A table's ``to_numpy()`` is column-ordered; reshaping such an array whole would copy it.
    accel = np.asfortranarray(_hour())
    assert accel.flags.f_contiguous and not accel.flags.c_contiguous
    assert _report(accel) == _report(np.ascontiguousarray(accel))
    # Every chunk the checks reshape is small: no (windows, samples, 3) copy of the recording.
    assert axis_checks._UNCHANGING_CHUNK_WINDOWS * calibration.window_samples(FS) * 3 * 8 < 2**25
    # More windows than one chunk holds, and a last chunk that is not full.
    long = np.asfortranarray(np.tile(_hour(), (13, 1)))
    assert len(long) // calibration.window_samples(FS) > axis_checks._UNCHANGING_CHUNK_WINDOWS
    assert _report(long) == _report(np.ascontiguousarray(long))
    assert _report(long)["frac_windows_axis_stuck"] == 0.25


@pytest.mark.parametrize("share, over", [(None, None), (float("nan"), None), (0.0, False), (0.01, False), (0.0101, True)])
def test_a_recording_is_over_the_clipped_limit_only_beyond_one_percent(share, over):
    assert axis_checks.exceeds_clipped_limit(share) is over


# --- the clipped share of each session, against the one limit --------------------------------------


def _checked_session(session_id, share, *, rails=(-2.0, 1.984375)):
    qc = {"frac_accel_axis_saturated": share}
    if rails is not None:
        qc["accel_rails_g"] = list(rails)
    return {"session_id": session_id, "qc": qc}


def test_each_session_is_held_to_the_clipped_limit_on_its_own():
    # The participant's own share is a mean over the sessions, so it cannot say which one is faulty.
    record = {"raw_signal_qc": {"frac_accel_axis_saturated": 0.006}, "sessions": [
        _checked_session("ses-01", 0.0002), _checked_session("ses-02", 0.031), _checked_session("ses-03", 0.01)]}
    assert axis_checks.clipped_sessions(record) == [
        ("ses-01", 0.0002, False), ("ses-02", 0.031, True), ("ses-03", 0.01, False)]


def test_a_record_from_before_the_rails_were_declared_is_not_checked():
    # Its share was counted against a symmetric range, which misses an E4's upper rail: 0.4 % stored
    # can be 89 % in truth, so neither a low nor a high one is a verdict.
    record = {"sessions": [_checked_session("ses-01", 0.004, rails=None), _checked_session("ses-02", 0.5, rails=None)]}
    assert axis_checks.clipped_sessions(record) == [("ses-01", None, None), ("ses-02", None, None)]


def test_a_device_with_no_declared_rails_is_not_checked():
    record = {"sessions": [{"session_id": "ses-01", "qc": {"frac_accel_axis_saturated": None, "accel_rails_g": None}}]}
    assert axis_checks.clipped_sessions(record) == [("ses-01", None, None)]


def test_a_vendor_record_has_no_session_to_check():
    assert axis_checks.clipped_sessions({"participant_id": "1", "n_nights": 3}) == []
