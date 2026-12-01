"""Tests for riseup.preprocessing.sensors.accelerometer.epoching.

Unit tests on small, hand-checked synthetic time series (clock alignment,
wear_flag all-samples-worn rollup, metrics selection, validation). One
real-ICL integration test, skip-guarded via icl_data_root (conftest.py).
"""

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing.sensors.accelerometer import epoching
from riseup.preprocessing.schema import EPOCH_COLUMNS


def _worn_signal(n: int, start: str = "2026-01-01 00:00:02", freq: str = "1s"):
    time = pd.date_range(start, periods=n, freq=freq)
    accel = np.tile([0.0, 0.0, 1.0], (n, 1))  # magnitude 1 everywhere -> enmo=mad=0
    wear = np.ones(n, dtype=bool)
    return time, accel, wear


# --- validation -----------------------------------------------------------


def test_rejects_epoch_length_outside_allowed_set():
    # 3600 s is a legal *aggregation* target, never a raw-epoching one: hourly
    # epoching of a raw signal destroys the sub-minute structure ENMO/MAD exist
    # to summarise. Per-function allow-lists, not one shared constant.
    time, accel, wear = _worn_signal(5)
    with pytest.raises(ValueError):
        epoching.epoch_raw_signal(
            time, accel, wear, participant_id="sub-001", source="icl_raw", epoch_length_s=3600
        )


@pytest.mark.parametrize("epoch_length_s", [1, 5, 10, 15, 30, 60])
def test_accepts_allowed_epoch_lengths(epoch_length_s):
    time, accel, wear = _worn_signal(5)
    result = epoching.epoch_raw_signal(
        time, accel, wear, participant_id="sub-001", source="icl_raw", epoch_length_s=epoch_length_s
    )
    assert len(result) > 0


def test_rejects_unknown_metric():
    time, accel, wear = _worn_signal(5)
    with pytest.raises(ValueError):
        epoching.epoch_raw_signal(
            time, accel, wear, participant_id="sub-001", source="icl_raw", metrics="jerk"
        )


def test_a_bin_with_no_samples_is_skipped_rather_than_crashing():
    # Two minutes of samples with the minute between them entirely absent -- a
    # gap the caller did not fill. The grouper still visits the empty bin, and
    # skdh refuses a zero-length window; the function's own `n_samples > 0`
    # filter only ran after the metrics, so it could not save it.
    time = np.concatenate(
        [
            pd.date_range("2026-01-01 00:00:00", periods=60, freq="1s").to_numpy(),
            pd.date_range("2026-01-01 00:02:00", periods=60, freq="1s").to_numpy(),
        ]
    )
    accel = np.tile([0.0, 0.0, 1.0], (120, 1))
    wear = np.ones(120, dtype=bool)

    result = epoching.epoch_raw_signal(
        time, accel, wear, participant_id="sub-001", source="icl_raw", epoch_length_s=60
    )

    assert list(result["timestamp"]) == [
        pd.Timestamp("2026-01-01 00:00:00"),
        pd.Timestamp("2026-01-01 00:02:00"),
    ]
    assert result["enmo"].notna().all()
    assert result["mad"].notna().all()


# --- clock alignment --------------------------------------------------------


def test_epoch_boundaries_are_clock_aligned_not_recording_start_aligned():
    # 10 samples at 1s starting 00:00:02 -> 5s bins fall at :00, :05, :10,
    # not at the recording's own start time.
    time, accel, wear = _worn_signal(10, start="2026-01-01 00:00:02", freq="1s")
    result = epoching.epoch_raw_signal(
        time, accel, wear, participant_id="sub-001", source="icl_raw", epoch_length_s=5
    )
    expected = pd.to_datetime(
        ["2026-01-01 00:00:00", "2026-01-01 00:00:05", "2026-01-01 00:00:10"]
    ).astype("datetime64[ns]")
    pd.testing.assert_series_equal(
        result["timestamp"], pd.Series(expected, name="timestamp"), check_index_type=False
    )


# --- wear_flag: all-samples-worn -------------------------------------------


def test_epoch_wear_flag_true_only_when_all_samples_worn():
    time = pd.date_range("2026-01-01 00:00:00", periods=5, freq="1s")
    accel = np.tile([0.0, 0.0, 1.0], (5, 1))
    wear = np.array([True, True, True, True, True])
    result = epoching.epoch_raw_signal(
        time, accel, wear, participant_id="sub-001", source="icl_raw", epoch_length_s=5
    )
    assert result["wear_flag"].tolist() == [True]


def test_epoch_wear_flag_false_if_any_sample_unworn():
    time = pd.date_range("2026-01-01 00:00:00", periods=5, freq="1s")
    accel = np.tile([0.0, 0.0, 1.0], (5, 1))
    wear = np.array([True, True, False, True, True])  # one non-wear sample mid-epoch
    result = epoching.epoch_raw_signal(
        time, accel, wear, participant_id="sub-001", source="icl_raw", epoch_length_s=5
    )
    assert result["wear_flag"].tolist() == [False]


def test_enmo_mad_computed_regardless_of_wear_flag():
    # a non-wear sample still contributes to enmo/mad -- wear_flag is a
    # separate filter, not a mask applied to the metric values.
    time = pd.date_range("2026-01-01 00:00:00", periods=2, freq="1s")
    accel = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.5]])
    wear = np.array([True, False])
    result = epoching.epoch_raw_signal(
        time, accel, wear, participant_id="sub-001", source="icl_raw", epoch_length_s=5
    )
    assert result["wear_flag"].tolist() == [False]
    assert result["enmo"].iloc[0] == pytest.approx(0.25)


# --- metrics selection -------------------------------------------------


def test_default_metrics_returns_both_enmo_and_mad():
    time, accel, wear = _worn_signal(5)
    result = epoching.epoch_raw_signal(time, accel, wear, participant_id="sub-001", source="icl_raw")
    assert not result["enmo"].isna().any()
    assert not result["mad"].isna().any()


def test_metrics_enmo_only_leaves_mad_null():
    time, accel, wear = _worn_signal(5)
    result = epoching.epoch_raw_signal(
        time, accel, wear, participant_id="sub-001", source="icl_raw", metrics="enmo"
    )
    assert not result["enmo"].isna().any()
    assert result["mad"].isna().all()


def test_metrics_mad_only_leaves_enmo_null():
    time, accel, wear = _worn_signal(5)
    result = epoching.epoch_raw_signal(
        time, accel, wear, participant_id="sub-001", source="icl_raw", metrics=["mad"]
    )
    assert not result["mad"].isna().any()
    assert result["enmo"].isna().all()


def test_metrics_can_specify_both_explicitly():
    time, accel, wear = _worn_signal(5)
    result = epoching.epoch_raw_signal(
        time, accel, wear, participant_id="sub-001", source="icl_raw", metrics=("enmo", "mad")
    )
    assert not result["enmo"].isna().any()
    assert not result["mad"].isna().any()


# --- output shape / schema conformance --------------------------------


def test_output_matches_canonical_epoch_schema():
    time, accel, wear = _worn_signal(5)
    result = epoching.epoch_raw_signal(
        time, accel, wear, participant_id="sub-042", source="icl_raw", epoch_length_s=1
    )
    assert list(result.columns) == EPOCH_COLUMNS
    assert (result["participant_id"] == "sub-042").all()
    assert (result["source"] == "icl_raw").all()
    assert (result["epoch_length_s"] == 1).all()
    assert result["steps"].isna().all()
    assert result["hr_avg"].isna().all()
    assert result["n_valid_minutes"].isna().all()
    assert result["sleep_stage"].isna().all()
    # No placeholder column is invented here: tso_detected is not in the
    # schema precisely because a value written to satisfy a dtype is
    # indistinguishable downstream from a measured one.
    assert "tso_detected" not in result.columns


# --- real ICL data, skip-guarded --------------------------------------------


def test_epoch_raw_signal_real_icl_sub001(icl_data_root):
    from riseup.preprocessing.sensors.accelerometer import calibration, nonwear
    from riseup.preprocessing.datasets.axivity import adapt, fetch

    # Real signal, read through the Axivity adapter -- the one path there is.
    df, _ = adapt.adapt_subject(fetch.fetch_subject(icl_data_root, "sub-001", progress=False))
    accel = df[["x", "y", "z"]].to_numpy()
    temperature = df["temperature"].to_numpy()

    calibrated = calibration.calibrate(df["time"], accel, temperature=temperature)
    processed = nonwear.process(df["time"], calibrated["accel"], temperature)

    result = epoching.epoch_raw_signal(
        processed["time"],
        processed["accel"],
        processed["wear_flag"],
        participant_id="sub-001",
        source="icl_raw",
        epoch_length_s=60,
    )

    span_s = (processed["time"][-1] - processed["time"][0]) / np.timedelta64(1, "s")
    assert abs(len(result) - span_s / 60) <= 2  # within a couple of boundary epochs
    assert result["wear_flag"].any()
    assert not result["wear_flag"].all()  # free-living wear has some off-body time
    assert result["enmo"].notna().all()
    assert result["mad"].notna().all()


# --- temp_avg ---------------------------------------------------------------
#
# The rule:
#   temp_avg = mean over the epoch's IN-BOUND samples, reported only where
#   in-bound / present >= min_temperature_coverage, else null.


BOUNDS_C = (10.0, 45.0)


def test_temp_avg_is_null_when_the_device_records_no_temperature():
    # ActiGraph .gt3x and every vendor path. The column is present and null --
    # a channel the device does not have, never a measured zero.
    time, accel, wear = _worn_signal(120, freq="1s")
    result = epoching.epoch_raw_signal(
        time, accel, wear, participant_id="sub-001", source="icl_raw", epoch_length_s=60
    )
    assert "temp_avg" in result.columns
    assert result["temp_avg"].isna().all()


def test_temp_avg_is_the_mean_of_the_epochs_samples():
    time, accel, wear = _worn_signal(120, start="2026-01-01 00:00:00", freq="1s")
    temperature = np.concatenate([np.full(60, 30.0), np.full(60, 34.0)])
    result = epoching.epoch_raw_signal(
        time, accel, wear, participant_id="sub-001", source="icl_raw", epoch_length_s=60,
        temperature=temperature, temperature_range_c=BOUNDS_C,
    )
    assert result["temp_avg"].tolist() == [30.0, 34.0]


def test_out_of_bound_samples_are_excluded_from_the_mean():
    # 40 samples at 33 degC and 20 at 99 degC. The mean must be 33.0 exactly --
    # including the implausible ones would give 55.0, and an epoch mean is
    # computed once, so a contaminated one cannot be repaired downstream.
    time, accel, wear = _worn_signal(60, start="2026-01-01 00:00:00", freq="1s")
    temperature = np.concatenate([np.full(40, 33.0), np.full(20, 99.0)])
    result = epoching.epoch_raw_signal(
        time, accel, wear, participant_id="sub-001", source="icl_raw", epoch_length_s=60,
        temperature=temperature, temperature_range_c=BOUNDS_C,
    )
    assert result["temp_avg"].tolist() == [33.0]


def test_coverage_below_the_threshold_nulls_the_epoch():
    # 20 of 60 samples in bound = 0.33 coverage, under the 0.5 default. The
    # failing-thermistor case: the accelerometer is fine, so wear_flag stays
    # True and nothing else in the schema would catch it.
    time, accel, wear = _worn_signal(60, start="2026-01-01 00:00:00", freq="1s")
    temperature = np.concatenate([np.full(20, 33.0), np.full(40, 99.0)])
    result = epoching.epoch_raw_signal(
        time, accel, wear, participant_id="sub-001", source="icl_raw", epoch_length_s=60,
        temperature=temperature, temperature_range_c=BOUNDS_C,
    )
    assert result["temp_avg"].isna().all()
    assert bool(result["wear_flag"].iloc[0]) is True


def test_coverage_exactly_at_the_threshold_is_kept():
    # >= , not > : 30 of 60 is coverage 0.5 and passes.
    time, accel, wear = _worn_signal(60, start="2026-01-01 00:00:00", freq="1s")
    temperature = np.concatenate([np.full(30, 33.0), np.full(30, 99.0)])
    result = epoching.epoch_raw_signal(
        time, accel, wear, participant_id="sub-001", source="icl_raw", epoch_length_s=60,
        temperature=temperature, temperature_range_c=BOUNDS_C,
    )
    assert result["temp_avg"].tolist() == [33.0]


def test_no_in_bound_sample_gives_null_not_nan_mean_of_nothing():
    time, accel, wear = _worn_signal(60, start="2026-01-01 00:00:00", freq="1s")
    result = epoching.epoch_raw_signal(
        time, accel, wear, participant_id="sub-001", source="icl_raw", epoch_length_s=60,
        temperature=np.full(60, 99.0), temperature_range_c=BOUNDS_C,
    )
    assert result["temp_avg"].isna().all()


def test_nan_samples_count_against_coverage_without_contributing():
    # An absent reading is not a plausible one. 20 real + 40 NaN = 0.33
    # coverage, so the epoch is nulled rather than reported as a 20-sample mean.
    time, accel, wear = _worn_signal(60, start="2026-01-01 00:00:00", freq="1s")
    temperature = np.concatenate([np.full(20, 33.0), np.full(40, np.nan)])
    result = epoching.epoch_raw_signal(
        time, accel, wear, participant_id="sub-001", source="icl_raw", epoch_length_s=60,
        temperature=temperature, temperature_range_c=BOUNDS_C,
    )
    assert result["temp_avg"].isna().all()


def test_temperature_without_a_bound_raises_rather_than_defaulting_one():
    # The caller owns the bound. Defaulting it in the
    # function body would decide, invisibly, which samples enter a mean that
    # cannot be recomputed later.
    time, accel, wear = _worn_signal(60, freq="1s")
    with pytest.raises(ValueError, match="temperature_range_c"):
        epoching.epoch_raw_signal(
            time, accel, wear, participant_id="sub-001", source="icl_raw",
            temperature=np.full(60, 33.0),
        )


@pytest.mark.parametrize("coverage", [-0.1, 1.5])
def test_rejects_a_coverage_outside_zero_one(coverage):
    time, accel, wear = _worn_signal(60, freq="1s")
    with pytest.raises(ValueError, match="min_temperature_coverage"):
        epoching.epoch_raw_signal(
            time, accel, wear, participant_id="sub-001", source="icl_raw",
            temperature=np.full(60, 33.0), temperature_range_c=BOUNDS_C,
            min_temperature_coverage=coverage,
        )


def test_the_gap_fill_value_is_outside_the_plausibility_bound():
    """The coupling that makes gap-fill removal automatic, pinned.

    ``nonwear.fill_gaps`` writes ``temperature=0.0`` degC at every synthetic
    sample, and ``temp_avg`` excludes out-of-bound samples -- so gap-fill is
    dropped from the mean without epoching needing to know which samples were
    synthetic. That is invisible coupling between two modules: if the fill value
    were ever changed to something plausible (say 20 degC), the filter would
    silently start averaging manufactured data. This test is the tripwire.
    """
    from riseup.preprocessing.sensors.accelerometer import nonwear
    from riseup.preprocessing.sensors_extraction import DEFAULT_TEMPERATURE_RANGE_C

    fill_value = nonwear.DEFAULT_FILL_VALUES["temperature"]
    lower, upper = DEFAULT_TEMPERATURE_RANGE_C
    assert not lower <= fill_value <= upper, (
        f"the gap-fill temperature {fill_value} degC now sits INSIDE the "
        f"plausibility bound {DEFAULT_TEMPERATURE_RANGE_C}, so synthetic samples "
        "would be averaged into temp_avg as if measured. Either restore an "
        "out-of-bound fill value or make epoching mask fills explicitly."
    )


# --- ENMO and MAD off slices: the same bits as off the groupby ---------------


def _noisy_signal(seed: int = 0):
    """Six minutes at 100 Hz, starting mid-minute, with a gap of 90 s that leaves one
    bin empty and two partial, and values whose squares do not add exactly."""
    rng = np.random.default_rng(seed)
    start = np.datetime64("2026-01-01T10:00:17.123", "ns")
    offsets = np.arange(6 * 60 * 100) * 10_000_000
    offsets = offsets[(offsets < 120 * 10**9) | (offsets >= 210 * 10**9)]
    time = start + offsets.astype("timedelta64[ns]")
    accel = rng.normal(0.0, 0.4, (len(time), 3)) + [0.1, -0.2, 0.97]
    return time, accel, rng.random(len(time)) > 0.01


def _groupby_metric(time, accel, metric, epoch_length_s=60):
    """ENMO or MAD per epoch the way epoching computed them before the slices:
    a frame holding the axes, grouped on the clock, the metric applied to each group."""
    frame = pd.DataFrame({"time": pd.to_datetime(np.asarray(time)), "x": accel[:, 0],
                          "y": accel[:, 1], "z": accel[:, 2]})
    grouped = frame.groupby(pd.Grouper(key="time", freq=f"{epoch_length_s}s"))
    sizes = grouped.size()
    values = epoching._per_epoch(grouped, metric)
    return values[sizes > 0].to_numpy()


@pytest.mark.parametrize("name", ["enmo", "mad"])
@pytest.mark.parametrize("epoch_length_s", [5, 60])
def test_the_slices_give_the_groupby_s_values_bit_for_bit(name, epoch_length_s):
    # The layout each epoch reaches skdh in decides the order numpy adds the three
    # squares in, so a value can move by a last bit; compared as integers, not floats.
    time, accel, wear = _noisy_signal()
    result = epoching.epoch_raw_signal(
        time, accel, wear, participant_id="sub-001", source="icl_raw", epoch_length_s=epoch_length_s
    )
    expected = _groupby_metric(time, accel, getattr(epoching.signal_metrics, name), epoch_length_s)
    got = result[name].to_numpy(dtype=float)
    assert len(got) == len(expected)
    assert np.array_equal(got.view(np.int64), expected.view(np.int64))


def test_an_axis_out_of_order_takes_the_groupby_and_gives_the_same_table():
    # The slices need the samples in time order; any other axis falls back to the
    # groupby, which sorts on the clock itself, and the table is the same.
    time, accel, wear = _noisy_signal(seed=1)
    order = np.random.default_rng(2).permutation(len(time))
    kwargs = dict(participant_id="sub-001", source="icl_raw", epoch_length_s=60)
    in_order = epoching.epoch_raw_signal(time, accel, wear, **kwargs)
    shuffled = epoching.epoch_raw_signal(time[order], accel[order], wear[order], **kwargs)
    pd.testing.assert_frame_equal(shuffled, in_order, check_exact=True)


def test_the_slices_refuse_bins_that_do_not_cover_the_signal():
    with pytest.raises(ValueError, match="the bins hold"):
        epoching._per_epoch_in_order(np.zeros((10, 3)), np.array([4, 5]), epoching.signal_metrics.enmo)
