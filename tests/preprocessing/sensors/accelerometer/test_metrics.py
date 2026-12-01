"""Tests for riseup.preprocessing.sensors.accelerometer.metrics.

Pure unit tests on small, hand-checked synthetic arrays -- no disk I/O.
Hand-checked expected values also confirm enmo/mad still match this
module's previous hand-rolled formulas exactly now that they wrap
skdh.activity.metrics.metric_enmo/metric_mad (see signal_metrics.py's
docstring for why the single-window call reduces to the same math).
"""

import numpy as np

from riseup.preprocessing.sensors.accelerometer import metrics as signal_metrics


def test_enmo_zero_when_magnitude_is_exactly_one_g():
    accel = np.tile([0.0, 0.0, 1.0], (10, 1))
    assert signal_metrics.enmo(accel) == 0.0


def test_enmo_truncates_below_one_g_at_zero():
    # magnitudes 0.5 and 1.5 -> max(0, -0.5)=0, max(0, 0.5)=0.5 -> mean 0.25
    accel = np.array([[0.5, 0.0, 0.0], [1.5, 0.0, 0.0]])
    assert signal_metrics.enmo(accel) == 0.25


def test_mad_zero_for_constant_magnitude():
    accel = np.tile([0.0, 0.0, 2.0], (5, 1))
    assert signal_metrics.mad(accel) == 0.0


def test_mad_hand_checked():
    # magnitudes 1 and 3 -> mean 2, abs deviations [1, 1] -> mad 1
    accel = np.array([[1.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    assert signal_metrics.mad(accel) == 1.0


def test_enmo_single_sample_epoch():
    # wlen == 1 -- the partial-epoch edge case signal_metrics.py's docstring
    # flags explicitly.
    accel = np.array([[1.5, 0.0, 0.0]])
    assert signal_metrics.enmo(accel) == 0.5


def test_mad_single_sample_epoch():
    accel = np.array([[1.5, 0.0, 0.0]])
    assert signal_metrics.mad(accel) == 0.0
