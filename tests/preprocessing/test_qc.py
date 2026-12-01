"""Tests for riseup.preprocessing.qc.

Pure unit tests on small synthetic arrays -- no disk I/O, no skdh
dependency, runs in CI even without data/ICL/.
"""

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing import qc


# --- check_timestamps_monotonic ------------------------------------------


def test_check_timestamps_monotonic_all_increasing_no_violations():
    time = pd.date_range("2026-01-01", periods=5, freq="1s")
    violations = qc.check_timestamps_monotonic(time)
    assert not violations.any()


def test_check_timestamps_monotonic_flags_repeat_and_backward_jump():
    time = pd.to_datetime(
        [
            "2026-01-01T00:00:00",
            "2026-01-01T00:00:01",
            "2026-01-01T00:00:01",  # repeat -- violation
            "2026-01-01T00:00:00",  # backward -- violation
            "2026-01-01T00:00:05",
        ]
    )
    violations = qc.check_timestamps_monotonic(time)
    np.testing.assert_array_equal(
        violations, [False, False, True, True, False]
    )


def test_check_timestamps_monotonic_single_sample_no_violation():
    time = pd.date_range("2026-01-01", periods=1, freq="1s")
    violations = qc.check_timestamps_monotonic(time)
    np.testing.assert_array_equal(violations, [False])


# --- accel_magnitude -----------------------------------------------------


def test_accel_magnitude_known_values():
    accel = np.array([[3.0, 4.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 1.0]])
    magnitude = qc.accel_magnitude(accel)
    np.testing.assert_allclose(magnitude, [5.0, 1.0, np.sqrt(3)])


# --- flag_out_of_range ---------------------------------------------------


def test_flag_out_of_range_inclusive_bounds_not_flagged():
    values = np.array([-8.0, 0.0, 8.0, 8.001, -8.001])
    flags = qc.flag_out_of_range(values, -8.0, 8.0, inclusive=True)
    np.testing.assert_array_equal(flags, [False, False, False, True, True])


def test_flag_out_of_range_exclusive_bounds_flagged():
    values = np.array([-8.0, 0.0, 8.0])
    flags = qc.flag_out_of_range(values, -8.0, 8.0, inclusive=False)
    np.testing.assert_array_equal(flags, [True, False, True])


def test_flag_out_of_range_nan_never_flagged():
    values = np.array([np.nan, 1.0, 100.0])
    flags = qc.flag_out_of_range(values, 0.0, 10.0)
    np.testing.assert_array_equal(flags, [False, False, True])


# --- saturation: a value at either of the device's rails ----------------------
#
# The E4's rails: an 8-bit two's-complement reading at 64 counts per g runs from
# -128 to +127 counts, so -2.000 to +1.984375 g, one count (1/64 g) apart.
E4_RAILS, E4_LSB = (-2.0, 127 / 64), 1 / 64


def test_flag_at_rails_flags_both_rails_and_values_within_half_a_step():
    values = np.array([-2.0, 127 / 64, -2.0 + 0.49 / 64, 127 / 64 - 0.49 / 64])
    assert qc.flag_at_rails(values, E4_RAILS, E4_LSB).all()


def test_flag_at_rails_does_not_flag_the_count_next_to_a_rail():
    values = np.array([-127 / 64, 126 / 64, 0.0, 1.0])
    assert not qc.flag_at_rails(values, E4_RAILS, E4_LSB).any()


def test_flag_at_rails_sees_the_positive_rail_a_symmetric_range_misses():
    # The bug this exists for: +1.984 g is the E4's positive rail, inside +/-2 g.
    value = np.array([127 / 64])
    assert not qc.flag_out_of_range(value, -2.0, 2.0, inclusive=False).any()
    assert qc.flag_at_rails(value, E4_RAILS, E4_LSB).all()


def test_flag_at_rails_flags_a_value_beyond_a_rail_and_never_nan():
    values = np.array([-2.5, 2.5, np.nan])
    assert qc.flag_at_rails(values, E4_RAILS, E4_LSB).tolist() == [True, True, False]


def test_flag_at_rails_keeps_the_shape_of_an_axis_array():
    accel = np.array([[0.0, 0.0, 127 / 64], [0.0, -2.0, 0.0], [0.0, 0.0, 1.0]])
    assert qc.flag_at_rails(accel, E4_RAILS, E4_LSB).any(axis=-1).tolist() == [True, True, False]


@pytest.mark.parametrize("rails, lsb", [((-2.0, 2.0), 0.0), ((-2.0, 2.0), -1.0), ((0.0, 1.0), 0.6)])
def test_flag_at_rails_refuses_a_step_that_describes_no_device(rails, lsb):
    with pytest.raises(ValueError):
        qc.flag_at_rails(np.zeros(3), rails, lsb)
