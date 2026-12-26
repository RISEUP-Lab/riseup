"""Tests for riseup.preprocessing.sensors.accelerometer.regrid.

Each rule of the re-grid (the module docstring) is pinned on a small, hand-made
recording whose answer is worked out in the test. The last test runs the same
recordings through ``actipy.processing.resample``, whose rules these are, where
actipy is installed (RISE UP does not install it), and skips otherwise.
"""

import contextlib
import io

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing.sensors.accelerometer import regrid

#: An arbitrary start, deliberately not on a whole second.
T0 = pd.Timestamp("2026-03-05 10:00:00.123456789").value


def _at(*ms: float) -> np.ndarray:
    """Sample times ``ms`` milliseconds after :data:`T0`, int64 nanoseconds."""
    return T0 + np.array([round(m * 1_000_000) for m in ms], dtype=np.int64)


def _which(time_ns, hz, *, drop_unmatched=False, values=None):
    """Re-grid a column holding each sample's own index, so the output says which sample each tick took."""
    if values is None:
        values = np.arange(len(time_ns), dtype=float)[:, None]
    ticks, out = regrid.nearest_regrid(time_ns, values, hz=hz, drop_unmatched=drop_unmatched)
    return ticks, out


# --- the grid ---------------------------------------------------------------


def test_the_grid_starts_at_the_first_sample_and_steps_exactly():
    ticks, _ = _which(_at(0, 81, 158, 243, 322, 401), 12.5)
    assert ticks[0] == T0
    assert set(np.diff(ticks)) == {80_000_000}


def test_the_grid_ends_at_the_tick_nearest_the_last_sample():
    # A span of 2.5 periods rounds half to even, to 2: three ticks. 3.5 rounds to 4: five.
    assert regrid.n_ticks(0, 2_500_000_000, 1.0) == 3
    assert regrid.n_ticks(0, 3_500_000_000, 1.0) == 5


def test_the_span_is_counted_in_whole_microseconds():
    # 999 ns past the half period is still the half period; a whole microsecond is not.
    assert regrid.n_ticks(0, 2_500_000_999, 1.0) == 3
    assert regrid.n_ticks(0, 2_500_001_000, 1.0) == 4


def test_a_period_that_is_not_a_whole_number_of_nanoseconds_is_rounded_per_tick():
    ticks = regrid.grid_ticks(T0, 7, 30.0)
    expected = [T0 + round(k * 1e9 / 30) for k in range(7)]
    assert ticks.tolist() == expected


# --- matching ---------------------------------------------------------------


def test_each_tick_takes_the_nearest_sample_and_copies_it():
    # Ticks at 0, 1, 2, 3 s. 1 s: 1.6 s (0.6 away) beats 0.3 s (0.7 away).
    # 2 s: 1.6 s (0.4 away) beats 2.45 s (0.45 away). One sample serves two ticks.
    _, out = _which(_at(0, 300, 1600, 2450, 3000), 1.0)
    assert out[:, 0].tolist() == [0, 2, 2, 4]


@pytest.mark.parametrize("times", [(0, 500, 1500, 2000), (0, 400, 1600, 2000)])
def test_a_tie_goes_to_the_later_sample(times):
    _, out = _which(_at(*times), 1.0)
    assert out[1, 0] == 2  # 1 s is equally far from samples 1 and 2


def test_a_sample_serves_only_the_ticks_either_side_of_it():
    # 12 samples missing from a 12.5 Hz recording: the tick after the last
    # sample before the hole takes it, the tick before the first sample after
    # the hole takes that one, and the ten ticks between take nothing.
    time = T0 + np.arange(100, dtype=np.int64) * 80_000_000
    keep = np.r_[np.arange(40), np.arange(52, 100)]
    ticks, out = _which(time[keep], 12.5)
    assert len(ticks) == 100
    assert out[40, 0] == 39 and out[51, 0] == 40
    assert np.isnan(out[41:51, 0]).all()


def test_no_tick_takes_a_sample_more_than_a_second_away():
    # A grid slower than 1 Hz, where the one-second bound is what binds. Ticks
    # at 0, 2, 4, 6 s. At exactly 1 s the 3 s sample is taken (the bound is
    # inclusive); a nanosecond further and the 2 s tick takes nothing.
    _, at_bound = _which(np.r_[_at(0), T0 + 3_000_000_000, T0 + 6_000_000_000], 0.5)
    assert at_bound[:, 0].tolist() == [0, 1, 1, 2]
    _, past = _which(np.r_[_at(0), T0 + 3_000_000_001, T0 + 6_000_000_000], 0.5)
    assert past[0, 0] == 0 and np.isnan(past[1, 0]) and past[2:, 0].tolist() == [1, 2]


def test_a_faster_recording_is_thinned_to_its_nearest_samples():
    time = T0 + np.arange(41, dtype=np.int64) * 10_000_000  # 100 Hz for 0.4 s
    ticks, out = _which(time, 12.5)
    assert out[:, 0].tolist() == [0, 8, 16, 24, 32, 40]
    assert (ticks == time[[0, 8, 16, 24, 32, 40]]).all()


def test_matching_in_blocks_changes_nothing(monkeypatch):
    rng = np.random.default_rng(0)
    time = T0 + np.cumsum(rng.integers(70_000_000, 90_000_000, size=5_000)).astype(np.int64)
    whole = _which(time, 12.5)
    monkeypatch.setattr(regrid, "_BLOCK_TICKS", 7)
    blocked = _which(time, 12.5)
    assert np.array_equal(whole[0], blocked[0])
    assert np.array_equal(whole[1], blocked[1], equal_nan=True)


# --- unmatched ticks and NaN ------------------------------------------------


def test_dropping_removes_unmatched_ticks_and_any_tick_whose_sample_holds_a_nan():
    time = T0 + np.arange(100, dtype=np.int64) * 80_000_000
    keep = np.r_[np.arange(40), np.arange(52, 100)]
    values = np.column_stack([np.arange(100.0), np.full(100, 20.0)])[keep]
    values[5, 1] = np.nan  # a temperature NaN drops that sample's accelerometer value too
    ticks, out = regrid.nearest_regrid(time[keep], values, hz=12.5, drop_unmatched=True)
    assert len(ticks) == 100 - 10 - 1
    assert not np.isnan(out).any()
    assert 5.0 not in out[:, 0]


def test_keeping_returns_every_tick_with_nan_where_unmatched():
    time = T0 + np.arange(100, dtype=np.int64) * 80_000_000
    keep = np.r_[np.arange(40), np.arange(52, 100)]
    values = np.column_stack([np.arange(100.0), np.full(100, 20.0)])[keep]
    ticks, out = regrid.nearest_regrid(time[keep], values, hz=12.5, drop_unmatched=False)
    assert len(ticks) == 100
    assert np.isnan(out).all(axis=1).sum() == 10


def _on_the_grid(n=50):
    """A recording at 32 Hz exactly, as an E4 session is: a sample index and a temperature-like column."""
    time = T0 + np.arange(n, dtype=np.int64) * 31_250_000
    return time, np.column_stack([np.arange(float(n)), np.full(n, 31.0)])


@pytest.mark.parametrize("drop_unmatched", [True, False])
def test_a_recording_already_on_the_grid_without_a_nan_comes_back_as_recorded(drop_unmatched):
    time, values = _on_the_grid()
    ticks, out = regrid.nearest_regrid(time, values, hz=32.0, drop_unmatched=drop_unmatched)
    assert ticks is time and out is values  # the very arrays given: nothing copied, nothing moved


def test_on_the_grid_a_row_holding_a_nan_is_dropped_when_unmatched_ticks_are():
    time, values = _on_the_grid()
    values[3, 0] = np.nan  # a movement value missing
    values[7, 1] = np.nan  # a temperature missing drops that sample's movement value too
    ticks, out = regrid.nearest_regrid(time, values, hz=32.0, drop_unmatched=True)
    kept = np.setdiff1d(np.arange(50), [3, 7])
    assert np.array_equal(ticks, time[kept]) and np.array_equal(out, values[kept])
    assert not np.isnan(out).any()


def test_on_the_grid_the_rule_is_the_regrids_own(monkeypatch):
    """The shortcut drops what the re-grid itself drops from the same recording: every row holding a NaN."""
    time, values = _on_the_grid()
    values[[3, 20, 49], [0, 1, 0]] = np.nan
    shortcut = regrid.nearest_regrid(time, values, hz=32.0, drop_unmatched=True)
    monkeypatch.setattr(regrid, "is_uniform_at", lambda *a: False)
    regridded = regrid.nearest_regrid(time, values, hz=32.0, drop_unmatched=True)
    assert np.array_equal(shortcut[0], regridded[0]) and np.array_equal(shortcut[1], regridded[1])


def test_on_the_grid_keeping_returns_the_rows_holding_a_nan():
    time, values = _on_the_grid()
    values[3, 0] = np.nan
    ticks, out = regrid.nearest_regrid(time, values, hz=32.0, drop_unmatched=False)
    assert ticks is time and out is values  # NaN row included, as the re-grid keeps every tick


def test_two_samples_make_a_grid():
    ticks, out = _which(_at(0, 900), 1.0)
    assert ticks.tolist() == [T0, T0 + 1_000_000_000] and out[:, 0].tolist() == [0, 1]


# --- refusals ---------------------------------------------------------------


@pytest.mark.parametrize("times, words", [
    ((0, 1000, 1000, 2000), "repeated timestamps"),
    ((0, 2000, 1000, 3000), "go backwards"),
])
def test_a_recording_that_does_not_strictly_increase_is_refused(times, words):
    with pytest.raises(ValueError, match=words):
        _which(_at(*times), 1.0)


def test_a_single_sample_is_refused():
    with pytest.raises(ValueError, match="at least 2 samples"):
        _which(_at(0), 1.0)


def test_integer_values_are_refused():
    with pytest.raises(TypeError, match="float"):
        regrid.nearest_regrid(_at(0, 1000), np.array([[1], [2]]), hz=1.0, drop_unmatched=True)


# --- the same rules as actipy's resampler -----------------------------------


def _probes():
    rng = np.random.default_rng(42)

    def drifting(n, mean_ms, seed):
        r = np.random.default_rng(seed)
        steps = np.rint((mean_ms + 0.011 * mean_ms * np.sin(np.linspace(0, 20 * np.pi, n))
                         + r.normal(scale=0.006 * mean_ms, size=n)) * 1e6).astype(np.int64)
        return T0 + np.r_[0, np.cumsum(steps[:-1])]

    yield "nearest", _at(0, 300, 1600, 2450, 3000), 1.0
    yield "tie", _at(0, 500, 1500, 2000), 1.0
    yield "bound", np.r_[_at(0, 100), T0 + 3_000_000_000, T0 + 6_000_000_000], 1.0
    for hz in (100.0, 12.5, 2.0, 0.5, 0.25):
        yield f"hole at {hz} Hz", _at(0, 503, 1003, 4007, 4511, 9000, 9100), hz
    for d in (-2, -1, 0, 1, 999, 1000, 1001):
        yield f"end {d} ns", np.r_[_at(0), T0 + 1_000_000_007, T0 + 125 * 80_000_000 + 40_000_000 + d], 12.5
    for hz, mean_ms in ((12.5, 81.6), (12.5, 78.4), (25.0, 40.6), (100.0, 10.2), (64.0, 15.7)):
        time = drifting(60_000, mean_ms, int(hz))
        gaps = np.sort(rng.choice(np.arange(10, len(time) - 10), size=20, replace=False))
        keep = np.ones(len(time), bool)
        for start, width in zip(gaps, rng.choice([2, 3, 12, 300], size=20)):
            keep[start:start + width] = False
        yield f"drifting at {hz} Hz", time[keep], hz


@pytest.mark.parametrize("drop_unmatched", [True, False])
def test_the_rules_are_actipys(drop_unmatched):
    processing = pytest.importorskip("actipy.processing")
    rng = np.random.default_rng(0)
    for name, time, hz in _probes():
        n = len(time)
        frame = pd.DataFrame(
            {"x": rng.normal(size=n), "y": rng.normal(size=n), "z": rng.normal(size=n) + 1,
             "temperature": 20 + rng.normal(size=n)},
            index=pd.DatetimeIndex(time.view("datetime64[ns]"), name="time"),
        )
        frame.iloc[rng.random(n) < 1e-3, 1] = np.nan
        with contextlib.redirect_stdout(io.StringIO()):
            theirs, _ = processing.resample(frame.copy(), hz, dropna=drop_unmatched)
        ticks, out = regrid.nearest_regrid(
            frame.index.asi8, frame.to_numpy(), hz=hz, drop_unmatched=drop_unmatched)
        assert np.array_equal(theirs.index.asi8, ticks), name
        assert np.array_equal(theirs.to_numpy(), out, equal_nan=True), name
