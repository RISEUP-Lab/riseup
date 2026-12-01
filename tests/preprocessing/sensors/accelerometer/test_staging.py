"""Tests for riseup.preprocessing.sensors.accelerometer.staging.

Pure-function unit tests on small, hand-built `epochs`/`nightly`/
`minute_sleep` fixtures (no skdh/disk I/O) covering all three sleep_stage
values, the wear_flag override, epoch-length-agnostic minute lookup, input
validation (multi-subject, uncovered epoch), and row-order preservation.
One real-ICL integration test, skip-guarded via icl_data_root (conftest.py).
"""

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing.sensors.accelerometer import staging
from riseup.preprocessing.schema import EPOCH_COLUMNS

# Two synthetic nights, day_window=(12, 24) (noon-to-noon), matching the
# `day_start_timestamp`/`day_end_timestamp` strings skdh's own Sleep.predict()
# writes (see sleep_window.py's docstring for why these columns exist on
# `nightly` at all).
_NIGHTLY = pd.DataFrame(
    {
        "day_n": [1, 2],
        "day_start_timestamp": ["2026-01-01 12:00:00.000000", "2026-01-02 12:00:00.000000"],
        "day_end_timestamp": ["2026-01-02 12:00:00.000000", "2026-01-03 12:00:00.000000"],
        "tso_start": pd.to_datetime(["2026-01-01 22:00:00", pd.NaT]),
        "tso_end": pd.to_datetime(["2026-01-02 06:00:00", pd.NaT]),
    }
)

_MINUTE_SLEEP = pd.DataFrame(
    {
        "day_n": [1, 1],
        "timestamp": pd.to_datetime(["2026-01-01 23:00:00", "2026-01-01 23:05:00"]),
        "asleep": [True, False],
    }
)


def _epochs(
    timestamps, *, participant_id="sub-001", session_id="ses-001",
    epoch_length_s=60, wear_flag=None,
):
    n = len(timestamps)
    if wear_flag is None:
        wear_flag = [True] * n
    return pd.DataFrame(
        {
            "participant_id": pd.array([participant_id] * n, dtype="string"),
            "session_id": pd.array([session_id] * n, dtype="string"),
            "timestamp": pd.to_datetime(timestamps).astype("datetime64[ns]"),
            "epoch_length_s": [epoch_length_s] * n,
            "enmo": [0.0] * n,
            "mad": [0.0] * n,
            "steps": [np.nan] * n,
            "hr_avg": [np.nan] * n,
            "temp_avg": [np.nan] * n,
            "eda_scl_mean": [np.nan] * n,
            "eda_valid_fraction": [np.nan] * n,
            "eda_scr_count": [np.nan] * n,
            "eda_scr_amplitude_sum": [np.nan] * n,
            "bvp_quality_mean": [np.nan] * n,
            "n_valid_minutes": pd.array([pd.NA] * n, dtype="Int64"),
            "wear_flag": wear_flag,
            "sleep_stage": pd.array([pd.NA] * n, dtype="string"),
            "source": ["icl_raw"] * n,
        }
    )


# --- sleep_stage values -----------------------------------------------------


def test_asleep_minute_within_detected_tso():
    epochs = _epochs(["2026-01-01 23:00:00"])
    result = staging.stage_sleep(epochs, _NIGHTLY, _MINUTE_SLEEP)
    assert result["sleep_stage"].tolist() == ["asleep"]


def test_awake_in_spt_minute_within_detected_tso():
    epochs = _epochs(["2026-01-01 23:05:00"])
    result = staging.stage_sleep(epochs, _NIGHTLY, _MINUTE_SLEEP)
    assert result["sleep_stage"].tolist() == ["awake_in_spt"]


def test_wake_outside_tso_on_a_night_that_had_one():
    # daytime epoch, day 1 -- the night did detect a TSO, but this epoch is
    # outside [tso_start, tso_end).
    epochs = _epochs(["2026-01-01 15:00:00"])
    result = staging.stage_sleep(epochs, _NIGHTLY, _MINUTE_SLEEP)
    assert result["sleep_stage"].tolist() == ["wake"]


def test_wake_assumed_when_night_has_no_detected_tso():
    # day 2 never detected a TSO at all -- every epoch that day is an assumed
    # "wake". The epoch table does not say which of the two kinds of "wake"
    # this is; the interval table does, by having no row for that night -- see
    # test_sleep_episodes.py.
    epochs = _epochs(["2026-01-02 23:00:00"])
    result = staging.stage_sleep(epochs, _NIGHTLY, _MINUTE_SLEEP)
    assert result["sleep_stage"].tolist() == ["wake"]


def test_an_empty_nightly_nulls_every_stage_rather_than_raising():
    # HDCZA examined no day window at all (none reached skdh's min_day_hours),
    # which is not "every window misses this epoch". No epoch has a trustworthy
    # label, so every one gets <NA>, and the participant's other deployments
    # are not lost with it.
    epochs = _epochs(["2026-01-01 15:00:00", "2026-01-01 23:00:00"])
    result = staging.stage_sleep(epochs, _NIGHTLY.iloc[0:0], _MINUTE_SLEEP.iloc[0:0])
    assert result["sleep_stage"].isna().all()
    assert len(result) == 2


# --- wear_flag override ------------------------------------------------


def test_wear_flag_false_nulls_sleep_stage():
    epochs = _epochs(["2026-01-01 23:00:00"], wear_flag=[False])
    result = staging.stage_sleep(epochs, _NIGHTLY, _MINUTE_SLEEP)
    assert result["sleep_stage"].isna().tolist() == [True]


# --- epoch-length-agnostic minute lookup --------------------------------


def test_5s_epochs_within_the_same_minute_share_the_minute_sleep_label():
    epochs = _epochs(
        ["2026-01-01 23:00:00", "2026-01-01 23:00:05", "2026-01-01 23:00:55"],
        epoch_length_s=5,
    )
    result = staging.stage_sleep(epochs, _NIGHTLY, _MINUTE_SLEEP)
    assert result["sleep_stage"].tolist() == ["asleep", "asleep", "asleep"]


# --- row order preservation ---------------------------------------------


def test_output_row_order_matches_input_regardless_of_input_sort_order():
    epochs = _epochs(["2026-01-01 23:05:00", "2026-01-01 15:00:00", "2026-01-01 23:00:00"])
    result = staging.stage_sleep(epochs, _NIGHTLY, _MINUTE_SLEEP)
    assert result["timestamp"].tolist() == epochs["timestamp"].tolist()
    assert result["sleep_stage"].tolist() == ["awake_in_spt", "wake", "asleep"]


# --- output shape ---------------------------------------------------------


def test_output_matches_canonical_epoch_schema():
    epochs = _epochs(["2026-01-01 23:00:00"])
    result = staging.stage_sleep(epochs, _NIGHTLY, _MINUTE_SLEEP)
    assert list(result.columns) == EPOCH_COLUMNS


# --- validation ------------------------------------------------------------


def test_rejects_multi_subject_epochs():
    epochs = pd.concat(
        [_epochs(["2026-01-01 23:00:00"], participant_id=1), _epochs(["2026-01-01 23:00:00"], participant_id=2)],
        ignore_index=True,
    )
    with pytest.raises(ValueError):
        staging.stage_sleep(epochs, _NIGHTLY, _MINUTE_SLEEP)


def test_epoch_before_the_first_window_is_assigned_to_it():
    # Epochs before nightly's very first day_start_timestamp are a known,
    # handled artifact (see staging.py's docstring), not an error --
    # nothing in the recording precedes day 1.
    epochs = _epochs(["2025-12-31 23:00:00"])
    result = staging.stage_sleep(epochs, _NIGHTLY, _MINUTE_SLEEP)
    assert result["sleep_stage"].tolist() == ["wake"]


def test_epoch_in_a_genuine_gap_between_nightly_windows_raises():
    # day 2's row is missing entirely, leaving a real gap between day 1's
    # end (2026-01-02 12:00) and day 3's start (2026-01-03 12:00) -- unlike
    # the before-first/after-last edges, this is not the known snapping
    # artifact and should still raise.
    nightly_with_gap = pd.DataFrame(
        {
            "day_n": [1, 3],
            "day_start_timestamp": ["2026-01-01 12:00:00.000000", "2026-01-03 12:00:00.000000"],
            "day_end_timestamp": ["2026-01-02 12:00:00.000000", "2026-01-04 12:00:00.000000"],
            "tso_start": pd.to_datetime(["2026-01-01 22:00:00", pd.NaT]),
            "tso_end": pd.to_datetime(["2026-01-02 06:00:00", pd.NaT]),
        }
    )
    epochs = _epochs(["2026-01-02 15:00:00"])  # inside the gap
    with pytest.raises(ValueError):
        staging.stage_sleep(epochs, nightly_with_gap, _MINUTE_SLEEP)


def test_empty_minute_sleep_still_labels_wake_on_nights_with_a_detected_tso():
    # no per-minute rows at all (e.g. every TSO this recording detected was
    # elsewhere) -- an epoch inside a detected-TSO night but with no minute
    # match still falls through to "wake", not an error.
    empty_minute_sleep = pd.DataFrame(columns=["day_n", "timestamp", "asleep"]).astype(
        {"day_n": "int64", "timestamp": "datetime64[ns]", "asleep": "bool"}
    )
    epochs = _epochs(["2026-01-01 23:00:00"])
    result = staging.stage_sleep(epochs, _NIGHTLY, empty_minute_sleep)
    assert result["sleep_stage"].tolist() == ["wake"]


# --- which minute labels an epoch, and which epochs are in the window ---------------------------


def _night(tso_start, tso_end):
    return pd.DataFrame(
        {
            "day_n": [1],
            "day_start_timestamp": ["2026-01-01 11:59:59.989000"],
            "day_end_timestamp": ["2026-01-02 11:59:59.989000"],
            "tso_start": pd.to_datetime([tso_start]),
            "tso_end": pd.to_datetime([tso_end]),
        }
    )


def _minutes(stamps, asleep):
    return pd.DataFrame(
        {"day_n": [1] * len(stamps), "timestamp": pd.to_datetime(stamps), "asleep": asleep}
    )


def test_a_stamp_just_before_a_minute_labels_the_minute_its_data_covers():
    # skdh's day window starts at the sample nearest noon, 11:59:59.989, so its minute stamped
    # 23:00:59.989 holds the data of 23:01 bar 11 ms. Flooring gave that label to 23:00.
    minute_sleep = _minutes(["2026-01-01 23:00:59.989", "2026-01-01 23:01:59.989"], [True, False])
    epochs = _epochs(["2026-01-01 23:00:00", "2026-01-01 23:01:00", "2026-01-01 23:02:00"])
    result = staging.stage_sleep(epochs, _night("2026-01-01 22:00:00", "2026-01-02 06:00:00"),
                                 minute_sleep)
    # 23:00 has no minute in this sparse fixture, so it falls through to wake
    assert result["sleep_stage"].tolist() == ["wake", "asleep", "awake_in_spt"]


def test_a_stamp_just_after_a_minute_labels_that_minute():
    minute_sleep = _minutes(["2026-01-01 23:01:00.020"], [True])
    epochs = _epochs(["2026-01-01 23:01:00", "2026-01-01 23:02:00"])
    result = staging.stage_sleep(epochs, _night("2026-01-01 22:00:00", "2026-01-02 06:00:00"),
                                 minute_sleep)
    assert result["sleep_stage"].tolist() == ["asleep", "wake"]


def test_in_a_first_day_window_the_minute_holding_most_of_the_epoch_labels_it():
    # A session's first window starts at its first sample, at any second: a minute from
    # 23:00:40 covers 40 s of the 23:01 epoch and 20 s of 23:00, so it labels 23:01.
    minute_sleep = _minutes(["2026-01-01 22:59:40", "2026-01-01 23:00:40"], [False, True])
    epochs = _epochs(["2026-01-01 23:00:00", "2026-01-01 23:01:00"])
    result = staging.stage_sleep(epochs, _night("2026-01-01 22:00:00", "2026-01-02 06:00:00"),
                                 minute_sleep)
    assert result["sleep_stage"].tolist() == ["awake_in_spt", "asleep"]


def test_a_first_window_starting_on_the_half_minute_rounds_its_stamps_up_without_colliding():
    # A session whose first sample fell on :30.000: its first day window's
    # minutes are stamped hh:mm:30. Rounding half-to-even mapped two consecutive stamps onto one
    # minute and the join raised; each stamp now rounds up, to the next minute.
    stamps = ["2026-01-01 22:59:30", "2026-01-01 23:00:30", "2026-01-01 23:01:30",
              "2026-01-01 23:02:30"]
    minute_sleep = _minutes(stamps, [True, False, True, False])
    epochs = _epochs(["2026-01-01 23:00:00", "2026-01-01 23:01:00", "2026-01-01 23:02:00",
                      "2026-01-01 23:03:00"])
    result = staging.stage_sleep(epochs, _night("2026-01-01 22:00:00", "2026-01-02 06:00:00"),
                                 minute_sleep)
    assert result["sleep_stage"].tolist() == ["asleep", "awake_in_spt", "asleep", "awake_in_spt"]


def test_the_epoch_holding_wake_time_is_in_the_window_and_the_next_one_is_not():
    # The window ends at 06:00:30: the 06:00 epoch starts before it and takes the label of
    # skdh's minute at tso_stop; the 06:01 epoch is outside, whatever its minute says.
    minute_sleep = _minutes(["2026-01-02 05:59:00", "2026-01-02 06:00:00", "2026-01-02 06:01:00"],
                            [True, True, True])
    epochs = _epochs(["2026-01-02 05:59:00", "2026-01-02 06:00:00", "2026-01-02 06:01:00"])
    result = staging.stage_sleep(epochs, _night("2026-01-01 22:00:00", "2026-01-02 06:00:30"),
                                 minute_sleep)
    assert result["sleep_stage"].tolist() == ["asleep", "asleep", "wake"]


def test_an_onset_mid_minute_puts_the_epoch_holding_it_in_the_window():
    # Onset at 22:00:25 (HDCZA works in 5-s blocks): the 22:00 epoch's span overlaps the window,
    # as skdh's own minute holding onset is scored, so it is labelled; the 21:59 epoch, the minute
    # before floor(sleep_onset), ends before onset and is not, whatever its minute says.
    minute_sleep = _minutes(["2026-01-01 21:59:00", "2026-01-01 22:00:00", "2026-01-01 22:01:00"],
                            [True, True, True])
    epochs = _epochs(["2026-01-01 21:59:00", "2026-01-01 22:00:00", "2026-01-01 22:01:00"])
    result = staging.stage_sleep(epochs, _night("2026-01-01 22:00:25", "2026-01-02 06:00:00"),
                                 minute_sleep)
    assert result["sleep_stage"].tolist() == ["wake", "asleep", "asleep"]


def test_an_onset_on_a_minute_boundary_leaves_the_minute_before_out():
    # Onset at exactly 22:00: the 21:59 epoch ends at onset, so its span does not overlap.
    minute_sleep = _minutes(["2026-01-01 21:59:00", "2026-01-01 22:00:00"], [True, True])
    epochs = _epochs(["2026-01-01 21:59:00", "2026-01-01 22:00:00"])
    result = staging.stage_sleep(epochs, _night("2026-01-01 22:00:00", "2026-01-02 06:00:00"),
                                 minute_sleep)
    assert result["sleep_stage"].tolist() == ["wake", "asleep"]


def test_in_sleep_window_is_span_overlap_and_false_on_nat():
    # 60-s epochs against the window 22:00:25 to 06:00:30: the epoch holding onset and the one
    # holding wake time are in; the epoch ending at 22:00, the one starting at 06:01, and NaT
    # bounds are out.
    ts = pd.to_datetime(["2026-01-01 21:59", "2026-01-01 22:00", "2026-01-02 06:00",
                         "2026-01-02 06:01", "2026-01-01 23:00"])
    start = pd.to_datetime(["2026-01-01 22:00:25"] * 4 + [pd.NaT])
    end = pd.to_datetime(["2026-01-02 06:00:30"] * 4 + [pd.NaT])
    assert staging.in_sleep_window(ts, start, end, epoch_length_s=60).tolist() == [
        False, True, True, False, False]
    # an epoch ending exactly at onset does not overlap; 5-s epochs see the same edges
    on_minute = pd.to_datetime(["2026-01-01 22:00:00"])
    assert staging.in_sleep_window(pd.to_datetime(["2026-01-01 21:59:00"]), on_minute,
                                   pd.to_datetime(["2026-01-02 06:00"]),
                                   epoch_length_s=60).tolist() == [False]
    assert staging.in_sleep_window(pd.to_datetime(["2026-01-01 22:00:20"]),
                                   pd.to_datetime(["2026-01-01 22:00:25"]),
                                   pd.to_datetime(["2026-01-02 06:00"]),
                                   epoch_length_s=5).tolist() == [False]


# --- real ICL data, skip-guarded --------------------------------------------


def test_stage_sleep_real_icl_sub001(icl_data_root):
    from riseup.preprocessing.sensors.accelerometer import calibration, epoching, nonwear, sleep_window
    from riseup.preprocessing.datasets.axivity import adapt, fetch

    # Real signal, read through the Axivity adapter -- the one path there is.
    df, _ = adapt.adapt_subject(fetch.fetch_subject(icl_data_root, "sub-001", progress=False))
    accel = df[["x", "y", "z"]].to_numpy()
    temperature = df["temperature"].to_numpy()

    calibrated = calibration.calibrate(df["time"], accel, temperature=temperature)
    processed = nonwear.process(df["time"], calibrated["accel"], temperature)

    epochs = epoching.epoch_raw_signal(
        processed["time"],
        processed["accel"],
        processed["wear_flag"],
        participant_id=1,
        source="icl_raw",
        epoch_length_s=60,
    )
    sleep_result = sleep_window.detect_sleep(
        processed["time"], processed["accel"], processed["wear_flag"],
        temperature=processed["temperature"],
    )

    result = staging.stage_sleep(epochs, sleep_result["nightly"], sleep_result["minute_sleep"])

    assert list(result.columns) == EPOCH_COLUMNS
    assert len(result) == len(epochs)
    # some epochs should land in each of the three sleep_stage categories.
    assert set(result["sleep_stage"].dropna().unique()) == {"asleep", "awake_in_spt", "wake"}
    # wear_flag=False must always null sleep_stage.
    assert result.loc[~result["wear_flag"], "sleep_stage"].isna().all()
