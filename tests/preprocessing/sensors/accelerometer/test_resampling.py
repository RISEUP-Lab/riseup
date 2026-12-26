"""Tests for riseup.preprocessing.sensors.accelerometer.resampling.

These exercise the real backend (``regrid.py``, whose rules ``test_regrid.py``
pins) rather than a monkeypatched stand-in: the module is a thin wrapper whose
whole value is that the backend behaves as documented, so faking it would test
nothing worth testing. The arrays are small enough to keep the suite fast.
"""

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing.sensors.accelerometer import regrid
from riseup.preprocessing.sensors.accelerometer import resampling


def _drifting(n, *, start="2026-01-01T00:00:00.123", seed=0):
    """A recorded axis whose rate wanders, as a real Axivity AX6's does."""
    rng = np.random.default_rng(seed)
    steps = np.rint(
        81.6 + 0.9 * np.sin(np.linspace(0, np.pi, n)) + rng.normal(scale=0.5, size=n)
    ).astype(int)
    return pd.Timestamp(start) + pd.to_timedelta(np.cumsum(steps), unit="ms")


def _signal(n, seed=1):
    rng = np.random.default_rng(seed)
    accel = np.column_stack([rng.normal(size=n), rng.normal(size=n), np.ones(n)])
    return accel, np.full(n, 20.0)


def test_output_grid_is_strictly_uniform():
    time = _drifting(20_000)
    accel, temperature = _signal(len(time))

    result = resampling.resample_to_uniform(
        time, accel, temperature, target_hz=12.5
    )

    deltas = np.unique(np.diff(result["time"]))
    assert len(deltas) == 1 and deltas[0] == np.timedelta64(80_000_000, "ns")
    assert result["time"][0] == time[0].to_datetime64()


def test_grid_labels_are_real_wall_clock_times():
    """Each output sample carries the clock time it belongs to.

    This is what the fix is actually for: the previous behaviour labelled
    sample i with ``t0 + i/fs`` regardless of when it was really recorded.
    Nearest-neighbour re-gridding instead puts the value recorded nearest a
    given wall-clock instant into that instant's slot.
    """
    time = _drifting(20_000)
    accel, temperature = _signal(len(time))

    result = resampling.resample_to_uniform(
        time, accel, temperature, target_hz=12.5
    )

    # Every output tick must sit within half a grid step of a real sample.
    nearest = np.abs(
        result["time"][:, None] - time.to_numpy()[None, ::500]
    ).min(axis=1)
    assert nearest.min() < np.timedelta64(80, "ms")
    # And the grid must span the true recording, not a rate-derived guess.
    assert result["time"][-1] <= time[-1].to_datetime64() + np.timedelta64(80, "ms")


def test_recording_gap_becomes_a_real_time_hole_not_a_bridge():
    """A gap must survive as a gap, for nonwear.fill_gaps to handle.

    The re-grid's matching rules are what make this work: grid ticks with no
    nearby sample go unmatched and are dropped, leaving a genuine hole. An interpolating resampler would smear straight across it.
    """
    time = _drifting(20_000)
    keep = np.r_[np.arange(9_000), np.arange(12_000, len(time))]
    time = time[keep]
    accel, temperature = _signal(len(time))

    result = resampling.resample_to_uniform(
        time, accel, temperature, target_hz=12.5
    )

    gap = np.diff(result["time"]).max()
    assert gap > np.timedelta64(3, "m")
    assert result["provenance"]["n_unmatched"] > 0


def test_keeping_unmatched_ticks_preserves_the_full_grid():
    time = _drifting(20_000)
    keep = np.r_[np.arange(9_000), np.arange(12_000, len(time))]
    time = time[keep]
    accel, temperature = _signal(len(time))

    result = resampling.resample_to_uniform(
        time, accel, temperature, target_hz=12.5, drop_unmatched=False
    )

    deltas = np.unique(np.diff(result["time"]))
    assert len(deltas) == 1 and deltas[0] == np.timedelta64(80_000_000, "ns")
    assert np.isnan(result["accel"][:, 0]).sum() > 0
    assert result["provenance"]["n_unmatched"] == 0  # nothing was dropped


def test_provenance_reports_what_the_step_did():
    time = _drifting(20_000)
    accel, temperature = _signal(len(time))

    provenance = resampling.resample_to_uniform(
        time, accel, temperature, target_hz=12.5
    )["provenance"]

    assert provenance["backend"] == regrid.BACKEND == "riseup.nearest_regrid"
    assert provenance["target_hz"] == 12.5
    assert provenance["n_samples_in"] == 20_000
    assert provenance["drop_unmatched"] is True
    # The recorded rate is genuinely below nominal here, which is the whole
    # reason the re-grid changes the sample count.
    assert provenance["achieved_hz_in"] < 12.5
    assert provenance["n_samples_out"] == provenance["n_grid_ticks"]


def test_a_bound_that_is_not_whole_seconds_is_refused_not_cut():
    assert resampling._whole_seconds(2_000_000_000) == "2s"
    with pytest.raises(ValueError, match="whole number of seconds"):
        resampling._whole_seconds(1_500_000_000)


def test_the_recorded_match_tolerance_is_the_regrids_own_bound_as_stored():
    """Every QC record holds ``"1s"``, the string stores already carry, and it is the re-grid's bound read back:
    derived from ``regrid.MATCH_TOLERANCE_NS``, never restated beside it."""
    time = _drifting(2_000)
    accel, _ = _signal(len(time))
    provenance = resampling.resample_to_uniform(time, accel, target_hz=12.5)["provenance"]
    assert provenance["match_tolerance"] == resampling.BACKEND_MATCH_TOLERANCE == "1s"
    assert pd.Timedelta(resampling.BACKEND_MATCH_TOLERANCE).value == regrid.MATCH_TOLERANCE_NS


def test_temperature_is_optional_and_stays_aligned():
    time = _drifting(5_000)
    accel, temperature = _signal(len(time))
    temperature = np.linspace(15.0, 25.0, len(time))

    without = resampling.resample_to_uniform(time, accel, target_hz=12.5)
    assert without["temperature"] is None

    with_temp = resampling.resample_to_uniform(
        time, accel, temperature, target_hz=12.5
    )
    assert with_temp["temperature"].shape == (len(with_temp["time"]),)
    assert with_temp["temperature"][0] == pytest.approx(15.0)
    assert with_temp["temperature"][-1] == pytest.approx(25.0)


def test_a_bare_array_of_times_is_accepted():
    """Times with no index around them (no name to inherit) re-grid like any other."""
    time = pd.DatetimeIndex(_drifting(2_000)).to_numpy()  # no name at all
    accel, temperature = _signal(len(time))

    result = resampling.resample_to_uniform(
        time, accel, temperature, target_hz=12.5
    )

    assert len(result["time"]) > 0


@pytest.mark.parametrize("target_hz", [0, -1.0, float("nan"), float("inf")])
def test_non_positive_target_hz_raises(target_hz):
    time = _drifting(100)
    accel, temperature = _signal(len(time))

    with pytest.raises(ValueError, match="target_hz must be"):
        resampling.resample_to_uniform(
            time, accel, temperature, target_hz=target_hz
        )


def test_single_sample_raises():
    time = pd.DatetimeIndex(["2026-01-01T00:00:00"])
    accel = np.array([[0.0, 0.0, 1.0]])

    with pytest.raises(ValueError, match="at least 2 samples"):
        resampling.resample_to_uniform(time, accel, target_hz=12.5)


def test_duplicate_timestamps_are_refused_with_a_named_error():
    """A re-grid takes each tick's value from one sample, so a repeated time is
    refused here, with a message naming the count and the cause."""
    time = _drifting(64).to_numpy().copy()
    time[10] = time[9]
    with pytest.raises(ValueError, match="share a timestamp"):
        resampling.resample_to_uniform(time, _signal(64)[0], target_hz=64.0)


def test_the_resampler_needs_no_actipy(monkeypatch):
    """The re-grid is the core install's: it runs with actipy unimportable."""
    monkeypatch.setitem(__import__("sys").modules, "actipy", None)
    monkeypatch.setitem(__import__("sys").modules, "actipy.processing", None)
    time = _drifting(2_000)
    accel, temperature = _signal(len(time))
    result = resampling.resample_to_uniform(time, accel, temperature, target_hz=12.5)
    assert result["provenance"]["n_samples_out"] == len(result["time"]) > 0


@pytest.mark.parametrize("drop_unmatched", [True, False])
def test_a_float32_recording_gives_the_float64_result_bit_for_bit(drop_unmatched):
    """The re-grid runs in the recorded dtype (float32 off a .cwa) and casts after;
    the cast is exact and the re-grid only copies values, so the result is the one
    a float64 copy of the recording gives, NaN rows and a gap included."""
    time = _drifting(4_000).to_numpy().copy()
    time[2_000:] += np.timedelta64(5, "s")  # a gap the grid leaves unmatched
    accel, temperature = _signal(len(time))
    accel32 = (accel * 0.37).astype(np.float32)
    temperature32 = (temperature + np.linspace(0, 3, len(time))).astype(np.float32)
    accel32[100] = np.nan
    temperature32[200] = np.nan
    got = resampling.resample_to_uniform(time, accel32, temperature32, target_hz=12.5,
                                         drop_unmatched=drop_unmatched)
    expected = resampling.resample_to_uniform(time, accel32.astype(float), temperature32.astype(float),
                                              target_hz=12.5, drop_unmatched=drop_unmatched)
    for key in ("accel", "temperature"):
        assert got[key].dtype == np.float64 and got[key].flags.c_contiguous
        assert np.array_equal(got[key].view(np.int64), expected[key].view(np.int64))
    assert np.array_equal(got["time"], expected["time"])
    assert got["provenance"] == expected["provenance"]


def test_an_evenly_spaced_recording_loses_a_row_with_an_empty_cell_and_counts_it():
    """An E4 session is already on the clock: its rows come back as recorded, but one holding a missing value is
    dropped, as from any other recording, and the record counts it among the ticks dropped."""
    time = pd.date_range("2026-01-01", periods=320, freq=pd.Timedelta(1 / 32, unit="s"))
    accel, temperature = _signal(len(time))
    temperature[10] = np.nan
    accel[20, 1] = np.nan
    result = resampling.resample_to_uniform(time, accel, temperature, target_hz=32.0)
    kept = np.setdiff1d(np.arange(len(time)), [10, 20])
    assert np.array_equal(result["time"], time.to_numpy()[kept])
    assert np.array_equal(result["accel"], accel[kept]) and np.array_equal(result["temperature"], temperature[kept])
    assert result["provenance"]["n_samples_out"] == len(time) - 2
    assert result["provenance"]["n_unmatched"] == 2
    whole = resampling.resample_to_uniform(time, accel, temperature, target_hz=32.0, drop_unmatched=False)
    assert len(whole["time"]) == len(time) and np.isnan(whole["temperature"][10])


def test_an_axis_that_steps_back_without_repeating_reaches_the_regrid_s_refusal():
    """Unique but out of order: not a duplicate, so the re-grid refuses it, as before."""
    time = _drifting(64).to_numpy().copy()
    time[10], time[11] = time[11], time[10]
    with pytest.raises(ValueError, match="go backwards"):
        resampling.resample_to_uniform(time, _signal(64)[0], target_hz=12.5)


# --- the settings and the inputs, refused before any work ------------------------------------------


@pytest.mark.parametrize(
    "settings, error, match",
    [
        ({"target_hz": "32"}, TypeError, "target_hz must be a number"),
        ({"target_hz": True}, TypeError, "target_hz must be a number"),
        ({"target_hz": float("nan")}, ValueError, "target_hz must be a finite number"),
        ({"target_hz": 0}, ValueError, "target_hz must be above 0"),
        ({"target_hz": 12.5, "drop_unmatched": "yes"}, TypeError, "drop_unmatched must be True or False"),
        ({"target_hz": 12.5, "drop_unmatched": 1}, TypeError, "drop_unmatched must be True or False"),
    ],
)
def test_check_settings_refuses_by_name(settings, error, match):
    with pytest.raises(error, match=match):
        resampling.check_settings(**settings)


def test_check_settings_takes_the_step_s_own_names_and_defaults():
    import inspect

    step = inspect.signature(resampling.resample_to_uniform).parameters
    check = inspect.signature(resampling.check_settings).parameters
    for name, parameter in check.items():
        assert parameter.kind is parameter.KEYWORD_ONLY
        assert step[name].default == parameter.default


def test_the_step_checks_its_settings_before_reading_the_times():
    """A bad setting is refused even where the times could not be read at all."""
    with pytest.raises(TypeError, match="drop_unmatched"):
        resampling.resample_to_uniform(object(), np.zeros((2, 3)), target_hz=12.5, drop_unmatched=None)


def test_zone_aware_times_are_refused_not_converted():
    time = _drifting(64).tz_localize("Europe/London")
    with pytest.raises(ValueError, match="time zone"):
        resampling.resample_to_uniform(time, _signal(64)[0], target_hz=12.5)


@pytest.mark.parametrize("which", ["accel_rows", "accel_axes", "temperature"])
def test_arrays_that_do_not_line_up_with_the_times_are_refused_by_name(which):
    time = _drifting(64)
    accel, temperature = _signal(64)
    if which == "accel_rows":
        accel = accel[:-1]
    elif which == "accel_axes":
        accel = accel[:, :2]
    else:
        temperature = temperature[:-1]
    name = "accel" if which.startswith("accel") else "temperature"
    with pytest.raises(ValueError, match=f"{name} must"):
        resampling.resample_to_uniform(time, accel, temperature, target_hz=12.5)
