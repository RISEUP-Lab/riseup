"""The skdh defaults that decide stored accelerometer values, pinned against the installed library.

These values are inherited, not chosen here, and nothing else would notice an upgrade changing
them. Each test states the value as ``methods/accelerometer.md``
documents it; a failure means the library changed under the package, and the page, the stored
stores and these tests all need revisiting together.

The non-wear tests drive ``nonwear.detect_wear`` on a synthetic signal at 1 Hz built from
stretches: ``"moving"`` (0.1 *g* noise on every axis), ``"still"`` (gravity on z, 1 m*g* noise),
or a block whose axes are each set explicitly.
"""

import numpy as np
import pandas as pd
import pytest
# riseup.preprocessing before skdh, so that LightGBM's stand-in runs first where LightGBM cannot load.
import riseup.preprocessing  # noqa: F401
import skdh.sleep.sleep as skdh_sleep
from skdh.preprocessing import DETACH, AccelThresholdWearDetection
from skdh.sleep.sleep_classification import compute_sleep_predictions
from skdh.sleep.tso import compute_tso_threshold

from riseup.preprocessing.sensors.accelerometer import nonwear, sleep_window

_FS = 1.0
_HOUR = int(3600 * _FS)


def _stretch(kind, hours, rng):
    n = int(hours * _HOUR)
    if kind == "moving":
        return np.array([0.0, 0.0, 1.0]) + rng.normal(0, 0.1, size=(n, 3))
    if kind == "still":
        return np.array([0.0, 0.0, 1.0]) + rng.normal(0, 0.001, size=(n, 3))
    return np.column_stack([axis(n) for axis in kind])  # one callable per axis


def _wear(*stretches, seed=0):
    rng = np.random.default_rng(seed)
    accel = np.concatenate([_stretch(kind, hours, rng) for kind, hours in stretches])
    time = pd.date_range("2026-01-01", periods=len(accel), freq="1s")
    return nonwear.detect_wear(time, accel, fs=_FS)


def _block(*stretches):
    """Sample indices of the third stretch, the block under test (8 h of movement either side)."""
    start = int(sum(h for _, h in stretches[:1]) * _HOUR)
    return slice(start, start + int(stretches[1][1] * _HOUR))


def _flat(value):
    return lambda n: np.full(n, float(value))


def _square(amplitude):
    """An axis whose SD is ``amplitude`` and whose range is twice it."""
    return lambda n: amplitude * np.where(np.arange(n) % 2, 1.0, -1.0)


def _spiked(height):
    """A flat axis with one spike of ``height`` every 15 min: SD ~2 m*g*, range ``height``."""
    return lambda n: np.where(np.arange(n) % 900 == 0, float(height), 0.0)


def _moving_axis(seed=1):
    rng = np.random.default_rng(seed)
    return lambda n: rng.normal(0, 0.1, size=n)


# --- non-wear: thresholds, axes, window placement, reclassification ----------------------------


def test_skdhs_non_wear_defaults_are_the_documented_ones():
    detector = AccelThresholdWearDetection()
    assert (detector.sd_crit, detector.range_crit) == (0.013, 0.067)
    assert (detector.wlen, detector.wskip) == (60, 15)
    assert detector.apply_setup_crit is True
    assert detector.ship_crit == [0, 0]


@pytest.mark.parametrize("amplitude, worn", [(0.012, False), (0.014, True)])
def test_an_axis_is_still_below_13_mg_of_sd(amplitude, worn):
    # x and y at the given SD (range twice it, under 67 mg either way), z flat: below 13 mg all
    # three axes are still and the block is non-wear; above it only z is, one axis, so worn.
    block = (_square(amplitude), _square(amplitude), _flat(1.0))
    stretches = (("moving", 8), (block, 3), ("moving", 8))
    assert _wear(*stretches)[_block(*stretches)].all() == worn


@pytest.mark.parametrize("height, worn", [(0.060, False), (0.070, True)])
def test_an_axis_is_still_below_67_mg_of_range_as_well(height, worn):
    # SD ~2 mg on x and y either way: the range alone decides, and SD and range must both hold.
    block = (_spiked(height), _spiked(height), _flat(1.0))
    stretches = (("moving", 8), (block, 3), ("moving", 8))
    assert _wear(*stretches)[_block(*stretches)].all() == worn


@pytest.mark.parametrize("n_still, worn", [(2, False), (1, True)])
def test_two_still_axes_make_non_wear_and_one_does_not(n_still, worn):
    axes = [_flat(0.0), _flat(0.0), _flat(1.0)]
    for i in range(3 - n_still):
        axes[i] = _moving_axis(seed=i)
    stretches = (("moving", 8), (tuple(axes), 3), ("moving", 8))
    assert _wear(*stretches)[_block(*stretches)].all() == worn


def test_the_window_is_placed_at_the_block_start_so_an_off_periods_last_45_min_read_worn():
    # Off from 8 h to 18 h. Each 60-min window, stepped every 15 min, decides the 15-min block it
    # starts at, so the last non-wear block is the one whose window ends at 18 h: 17 h 00 to
    # 17 h 15. GGIR's 2013 placement would centre the window; skdh's code does not.
    wear = _wear(("moving", 8), ("still", 10), ("moving", 8))
    off_start, off_end = 8 * _HOUR, 18 * _HOUR
    last_nonwear = off_end - 45 * 60
    assert not wear[off_start + 1:last_nonwear].any()
    assert wear[last_nonwear:off_end].all()


def test_a_short_wear_run_between_long_non_wear_is_reclassified_as_non_wear():
    # Worn for 2 h between two 4-h off periods: skdh's wear-run rule (a run of 3 h or less under
    # 80 % of the non-wear around it, or of 6 h or less under 30 %) makes it non-wear.
    stretches = (("moving", 8), ("still", 4), ("moving", 2), ("still", 4), ("moving", 8))
    wear = _wear(*stretches)
    worn_run = slice(12 * _HOUR, 14 * _HOUR)
    assert not wear[worn_run].any()
    # A 7-h worn run is too long for either rule and stays worn.
    wear = _wear(("moving", 8), ("still", 4), ("moving", 7), ("still", 4), ("moving", 8))
    assert wear[13 * _HOUR:18 * _HOUR].all()


# --- DETACH on a recording it finds never worn -------------------------------------------------


@pytest.mark.parametrize("still_h, moving_h, temperature_c", [(1, 0, 20.0), (1, 5, 24.0)],
                         ids=["never-worn", "still-then-moving-in-the-cool"])
def test_detach_still_ends_in_an_error_when_it_finds_no_worn_stretch(still_h, moving_h, temperature_c):
    # When this fails the library no longer raises: nonwear._detach_found_no_wear and the except beside it can go.
    rng = np.random.default_rng(0)
    accel = np.concatenate([_stretch("still", still_h, rng), _stretch("moving", moving_h, rng)])
    time = 1_767_225_600 + np.arange(len(accel)) / _FS
    with pytest.raises(IndexError, match="index -1 is out of bounds for axis 0 with size 0"):
        DETACH().predict(time=time, accel=accel, temperature=np.full(len(accel), temperature_c), fs=_FS)


# --- HDCZA's threshold clamp --------------------------------------------------------------------


class _RecordingSleep(skdh_sleep.Sleep):
    made: list = []

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        _RecordingSleep.made.append(self)


def _synthetic_nights():
    rng = np.random.default_rng(0)
    fs = 20.0
    n = int(2 * 24 * 3600 * fs)
    time = pd.date_range("2026-01-01 08:00:00", periods=n, freq="50ms")
    hours = (np.asarray(time, dtype="datetime64[ns]").astype("int64") / 3.6e12) % 24
    night = (hours >= 23) | (hours < 7)
    accel = np.zeros((n, 3))
    accel[:, 2] = 1.0
    accel[~night] += rng.normal(0, 0.3, size=(int(np.sum(~night)), 3))
    accel[night] += rng.normal(0, 0.005, size=(int(np.sum(night)), 3))
    return time, accel, np.ones(n, dtype=bool)


def test_hdcza_runs_with_skdhs_threshold_clamp_of_0_1_to_1_degree(monkeypatch):
    # skdh clamps the HDCZA threshold to [0.1, 1.0] degrees where GGIR clamps to [0.13, 0.50];
    # skdh's is followed, and detect_sleep overrides neither bound.
    monkeypatch.setattr(sleep_window, "Sleep", _RecordingSleep)
    time, accel, wear = _synthetic_nights()
    sleep_window.detect_sleep(time, accel, wear, sleep_kwargs={"min_day_hours": 1})
    proc = _RecordingSleep.made[-1]
    assert (proc.tso_min_thresh, proc.tso_max_thresh) == (0.1, 1.0)
    assert (proc.tso_perc, proc.tso_factor) == (10, 15.0)


def test_the_clamp_binds_at_both_ends():
    # The threshold is the 10th percentile of the 5-min angle-change median times 15, clamped.
    assert compute_tso_threshold(np.zeros(100), min_td=0.1, max_td=1.0) == 0.1
    assert compute_tso_threshold(np.full(100, 10.0), min_td=0.1, max_td=1.0) == 1.0
    assert compute_tso_threshold(np.full(100, 0.02), min_td=0.1, max_td=1.0) == pytest.approx(0.3)


# --- Cole-Kripke's scale factor -----------------------------------------------------------------


def test_sleep_scores_with_sf_0_243(monkeypatch):
    seen = []
    real = sleep_window._webster_predictions

    def spy(act_index, sf=0.243, rescore=True):
        seen.append(sf)
        return real(act_index, sf=sf, rescore=rescore)

    monkeypatch.setattr(sleep_window, "_webster_predictions", spy)
    time, accel, wear = _synthetic_nights()
    sleep_window.detect_sleep(time, accel, wear, sleep_kwargs={"min_day_hours": 1})
    assert seen and set(seen) == {0.243}


def test_cole_kripkes_kernel_and_scale_put_the_cut_at_an_activity_index_of_0_0444():
    # A minute is asleep when 0.243 x (the kernel applied to the activity index) is under 0.5.
    # The kernel's weights sum to 46.384, so on a constant index the cut is 0.5 / (0.243 x 46.384)
    # = 0.04436: 0.044 sleeps, 0.045 does not (an interior minute, clear of the edges).
    assert compute_sleep_predictions(np.full(30, 0.044), rescore=False)[15] == 1
    assert compute_sleep_predictions(np.full(30, 0.045), rescore=False)[15] == 0


# --- calibration: the private fit and rolling statistics the loop calls --------------------------


def test_skdhs_calibration_internals_are_the_ones_the_loop_calls():
    # `calibration.calibrate` runs skdh's fit inside its own loop, on skdh's rolling statistics.
    # Neither is public: these are the names and the shapes it relies on.
    import inspect

    import skdh.preprocessing.calibrate as skdh_calibrate
    from skdh.preprocessing import CalibrateAccelerometer

    fit = CalibrateAccelerometer._do_iterative_closest_point_fit
    assert list(inspect.signature(fit).parameters) == ["self", "store"]
    assert {"acc_rsd", "acc_rm", "tmp_rm"} <= set(dir(skdh_calibrate.Store))
    source = inspect.getsource(fit)
    # The stillness rule `calibration.still_windows` restates, and the test a fit is accepted by.
    assert "npall(store.acc_rsd < self.sd_crit, axis=1) & npall(" in source
    assert "abs(store.acc_rm) < 2, axis=1" in source
    assert "(cal_error_end < cal_error_start) and (cal_error_end < 0.01)" in source
    # The rule for attempting a fit, which `calibration.calibrate` restates to say why one was rejected.
    assert "acc_rm.min(axis=0) < -self.sphere_crit" in source and "acc_rm.max(axis=0) > self.sphere_crit" in source
    defaults = CalibrateAccelerometer()
    assert (defaults.sphere_crit, defaults.min_hours, defaults.sd_crit) == (0.3, 72, 0.013)
    assert (defaults.max_iter, defaults.tol) == (1000, 1e-10)
    # The loop: 10-second windows, and 12 hours added each time a fit is not accepted.
    loop = inspect.getsource(CalibrateAccelerometer.predict)
    assert "n10 = int(10 * fs)" in loop and "n12h = int(12 * 3600 * fs)" in loop
