"""Tests for riseup.preprocessing.sensors.accelerometer.sleep_episodes.

Pure-function unit tests on small, hand-built `epochs`/`nightly` fixtures
(no skdh/disk I/O) covering the canonical skdh-endpoint columns
(TST/WASO/sleep_latency/sleep_efficiency), the epoch-based diagnostic
columns (`*_epoch`)/coverage_fraction, the tso-boundary
sleep_onset/wake_time/midpoint convention, no-detected-TSO-night omission,
and input validation.
"""

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing.sensors.accelerometer import sleep_episodes as sleep
from riseup.preprocessing.schema import SLEEP_EPISODE_COLUMNS


def _epochs(
    rows, *, participant_id="sub-001", session_id="ses-001",
    epoch_length_s=60, source="icl_raw",
):
    # rows: list of (timestamp, sleep_stage) tuples. sleep_stage may be None.
    timestamps, stages = zip(*rows)
    return pd.DataFrame(
        {
            "participant_id": pd.array([participant_id] * len(rows), dtype="string"),
            "session_id": pd.array([session_id] * len(rows), dtype="string"),
            "timestamp": pd.to_datetime(timestamps).astype("datetime64[ns]"),
            "epoch_length_s": [epoch_length_s] * len(rows),
            "sleep_stage": pd.array(stages, dtype="string"),
            "source": [source] * len(rows),
        }
    )


def _nightly(
    night_date="2026-01-01",
    tso_start="2026-01-01 22:00:00",
    tso_end="2026-01-02 06:00:00",
    *,
    total_sleep_time=np.nan,
    wake_after_sleep_onset=np.nan,
    sleep_onset_latency=np.nan,
    percent_time_asleep=np.nan,
):
    tso_start_ts = pd.Timestamp(tso_start)
    tso_end_ts = pd.Timestamp(tso_end) if tso_end is not None else pd.NaT
    duration = (
        (tso_end_ts - tso_start_ts).total_seconds() / 60.0 if pd.notna(tso_end_ts) else np.nan
    )
    return pd.DataFrame(
        {
            "night_date": pd.to_datetime([night_date]),
            "tso_start": [tso_start_ts if tso_start is not None else pd.NaT],
            "tso_end": [tso_end_ts],
            "tso_duration_min": [duration],
            "total_sleep_time": [total_sleep_time],
            "wake_after_sleep_onset": [wake_after_sleep_onset],
            "sleep_onset_latency": [sleep_onset_latency],
            "percent_time_asleep": [percent_time_asleep],
        }
    )


# --- canonical TST/WASO/sleep_latency (skdh passthrough) ---------------------


def test_skdh_endpoints_passed_through_unmodified():
    epochs = _epochs([("2026-01-01 23:00:00", "asleep")])
    nightly = _nightly(
        total_sleep_time=350.0,
        wake_after_sleep_onset=20.0,
        sleep_onset_latency=10.0,
        percent_time_asleep=72.9,
    )
    result = sleep.aggregate_sleep_episodes(epochs, nightly)
    assert result["TST"].iloc[0] == pytest.approx(350.0)
    assert result["WASO"].iloc[0] == pytest.approx(20.0)
    assert result["sleep_latency"].iloc[0] == pytest.approx(10.0)
    # skdh's own PercentTimeAsleep, read off nightly -- deliberately NOT
    # TST / tso_duration_min (= 72.92%), which mixes quantization bases and
    # can exceed 100. The two numbers are close but not the same.
    assert result["sleep_efficiency"].iloc[0] == pytest.approx(72.9)


def test_two_nights_sharing_a_night_date_are_refused_not_fanned_out():
    # `nightly` is every session's HDCZA output concatenated. Two deployments
    # of one participant landing on the same night_date would fan the merge
    # out and fail the intervals gate much later, with a message about key
    # uniqueness rather than about the cause.
    epochs = _epochs([("2026-01-01 23:00:00", "asleep")])
    nightly = pd.concat([_nightly(), _nightly()], ignore_index=True)
    with pytest.raises(pd.errors.MergeError):
        sleep.aggregate_sleep_episodes(epochs, nightly)


def test_skdh_endpoints_nan_when_absent_from_nightly():
    epochs = _epochs([("2026-01-01 23:00:00", "asleep")])
    nightly = _nightly().drop(
        columns=[
            "total_sleep_time",
            "wake_after_sleep_onset",
            "sleep_onset_latency",
            "percent_time_asleep",
        ]
    )
    result = sleep.aggregate_sleep_episodes(epochs, nightly)
    assert np.isnan(result["TST"].iloc[0])
    assert np.isnan(result["WASO"].iloc[0])
    assert np.isnan(result["sleep_latency"].iloc[0])
    assert np.isnan(result["sleep_efficiency"].iloc[0])


# --- TST_epoch/WASO_epoch/coverage_fraction (epoch-based diagnostic) --------


def test_tst_waso_epoch_counted_from_epoch_sleep_stage():
    epochs = _epochs(
        [
            ("2026-01-01 22:00:00", "awake_in_spt"),
            ("2026-01-01 23:00:00", "asleep"),
            ("2026-01-02 00:00:00", "asleep"),
            ("2026-01-02 05:00:00", "wake"),  # unmatched-minute artifact, still in window
        ]
    )
    result = sleep.aggregate_sleep_episodes(epochs, _nightly())
    assert len(result) == 1
    assert result["TST_epoch"].iloc[0] == pytest.approx(2 * 60 / 60.0)  # 2 asleep epochs
    assert result["WASO_epoch"].iloc[0] == pytest.approx(1 * 60 / 60.0)  # 1 awake_in_spt epoch


def test_coverage_fraction_excludes_null_sleep_stage_epochs():
    epochs = _epochs(
        [
            ("2026-01-01 22:00:00", "asleep"),
            ("2026-01-01 23:00:00", None),  # non-wear gap inside the TSO window
            ("2026-01-02 00:00:00", "asleep"),
            ("2026-01-02 01:00:00", None),
        ]
    )
    result = sleep.aggregate_sleep_episodes(epochs, _nightly())
    assert result["coverage_fraction"].iloc[0] == pytest.approx(0.5)
    # TST_epoch undercounts (nulls drop out), matching staging.py's documented convention.
    assert result["TST_epoch"].iloc[0] == pytest.approx(2.0)


def test_sleep_latency_epoch_is_time_to_first_asleep_epoch():
    epochs = _epochs(
        [
            ("2026-01-01 22:00:00", "awake_in_spt"),
            ("2026-01-01 22:30:00", "awake_in_spt"),
            ("2026-01-01 23:00:00", "asleep"),
        ]
    )
    result = sleep.aggregate_sleep_episodes(epochs, _nightly())
    assert result["sleep_latency_epoch"].iloc[0] == pytest.approx(60.0)  # 22:00 -> 23:00


def test_the_epoch_holding_a_mid_minute_onset_is_counted_and_latency_stays_non_negative():
    # Onset at 22:00:25: the 22:00 epoch overlaps the window and belongs to this night, not the
    # previous one (matched by its end); the 21:59 epoch ends before onset and is not
    # counted. Latency runs from the start of the epoch holding onset, as skdh counts it from
    # the minute holding onset, so an asleep onset epoch gives 0, never a negative latency.
    epochs = _epochs(
        [
            ("2026-01-01 21:59:00", "wake"),
            ("2026-01-01 22:00:00", "asleep"),
            ("2026-01-01 22:01:00", "asleep"),
            ("2026-01-02 06:00:00", "asleep"),  # holds wake_time, 06:00:30
            ("2026-01-02 06:01:00", "wake"),
        ]
    )
    result = sleep.aggregate_sleep_episodes(
        epochs, _nightly(tso_start="2026-01-01 22:00:25", tso_end="2026-01-02 06:00:30"))
    assert len(result) == 1
    assert result["TST_epoch"].iloc[0] == pytest.approx(3.0)
    assert result["sleep_latency_epoch"].iloc[0] == pytest.approx(0.0)


def test_sleep_latency_epoch_nan_when_never_asleep():
    epochs = _epochs([("2026-01-01 22:00:00", "awake_in_spt")])
    result = sleep.aggregate_sleep_episodes(epochs, _nightly())
    assert np.isnan(result["sleep_latency_epoch"].iloc[0])


def test_sleep_efficiency_epoch_is_asleep_over_epochs_in_window():
    epochs = _epochs(
        [
            ("2026-01-01 22:00:00", "asleep"),
            ("2026-01-01 23:00:00", "asleep"),
            ("2026-01-02 00:00:00", "awake_in_spt"),
            ("2026-01-02 01:00:00", None),  # non-wear inside the TSO window
        ]
    )
    result = sleep.aggregate_sleep_episodes(epochs, _nightly())
    # Denominator is the night's own epoch count, not tso_duration_min, so
    # numerator and denominator share the epoch grid and the ratio is bounded.
    # 2 asleep of 4 epochs in the window -> 50%; the non-worn epoch correctly
    # counts against it, which is what this diagnostic exists to surface.
    assert result["sleep_efficiency_epoch"].iloc[0] == pytest.approx(50.0)


def test_sleep_efficiency_epoch_cannot_exceed_100():
    epochs = _epochs(
        [
            ("2026-01-01 22:00:00", "asleep"),
            ("2026-01-01 23:00:00", "asleep"),
        ]
    )
    # A short TSO window whose fractional duration is under the epoch count's
    # implied minutes -- the exact shape that put sleep_efficiency over 100%
    # when tso_duration_min was the denominator.
    nightly = _nightly(tso_end="2026-01-02 00:00:00")
    nightly["tso_duration_min"] = 1.5
    result = sleep.aggregate_sleep_episodes(epochs, nightly)
    assert result["sleep_efficiency_epoch"].iloc[0] <= 100.0


# --- sleep_onset/wake_time/midpoint -----------------------------------------


def test_sleep_onset_wake_time_are_tso_boundaries():
    epochs = _epochs([("2026-01-01 23:00:00", "asleep")])
    result = sleep.aggregate_sleep_episodes(epochs, _nightly())
    assert result["sleep_onset"].iloc[0] == pd.Timestamp("2026-01-01 22:00:00")
    assert result["wake_time"].iloc[0] == pd.Timestamp("2026-01-02 06:00:00")


def test_midpoint_is_halfway_between_onset_and_wake():
    epochs = _epochs([("2026-01-01 23:00:00", "asleep")])
    result = sleep.aggregate_sleep_episodes(epochs, _nightly())
    assert result["midpoint"].iloc[0] == pd.Timestamp("2026-01-02 02:00:00")


# --- no-detected-TSO nights omitted ------------------------------------------


def test_night_with_no_detected_tso_is_omitted():
    # This omission is where the "was a sleep window detected that night?"
    # fact lives: the epoch table does not carry tso_detected, so a night's
    # absence from this table IS the answer.
    epochs = _epochs(
        [
            ("2026-01-01 23:00:00", "asleep"),
            ("2026-01-02 23:00:00", "wake"),
        ]
    )
    nightly = pd.concat(
        [_nightly(), _nightly(night_date="2026-01-02", tso_start=None, tso_end=None)],
        ignore_index=True,
    )
    result = sleep.aggregate_sleep_episodes(epochs, nightly)
    assert len(result) == 1
    assert result["night_date"].iloc[0] == pd.Timestamp("2026-01-01")


def test_no_nights_with_tso_returns_empty_frame():
    epochs = _epochs([("2026-01-01 23:00:00", "wake")])
    nightly = _nightly(tso_start=None, tso_end=None)
    result = sleep.aggregate_sleep_episodes(epochs, nightly)
    assert result.empty
    assert list(result.columns) == SLEEP_EPISODE_COLUMNS


# --- output shape -------------------------------------------------------------


def test_prv_is_carried_through_when_nightly_supplies_it():
    """`sensors/bvp/prv.py` attaches the summary to `nightly`; this module only
    carries it. A cohort with no PPG never has the columns, and null is then the
    truthful answer -- 0 would read as "no variability" rather than "not
    measured"."""
    epochs = _epochs([("2026-01-01 23:00:00", "asleep")])

    without = sleep.aggregate_sleep_episodes(epochs, _nightly())
    for column in sleep.PRV_COLUMNS:
        assert without[column].isna().all(), column

    nightly = _nightly()
    nightly["prv_rmssd_mean"] = 42.5
    nightly["prv_n_windows_valid"] = 7
    nightly["prv_window_length_s"] = 300
    with_prv = sleep.aggregate_sleep_episodes(epochs, nightly)
    assert with_prv["prv_rmssd_mean"].tolist() == [42.5]
    assert with_prv["prv_n_windows_valid"].tolist() == [7]
    assert with_prv["prv_window_length_s"].tolist() == [300]
    # The ones nightly did not supply stay null rather than picking up a value.
    assert with_prv["prv_sdnn_mean"].isna().all()


def test_output_matches_canonical_sleep_episode_schema():
    epochs = _epochs([("2026-01-01 23:00:00", "asleep")])
    result = sleep.aggregate_sleep_episodes(epochs, _nightly())
    assert list(result.columns) == SLEEP_EPISODE_COLUMNS


# --- validation -----------------------------------------------------------


def test_rejects_multi_subject_epochs():
    epochs = pd.concat(
        [
            _epochs([("2026-01-01 23:00:00", "asleep")], participant_id=1),
            _epochs([("2026-01-01 23:00:00", "asleep")], participant_id=2),
        ],
        ignore_index=True,
    )
    with pytest.raises(ValueError):
        sleep.aggregate_sleep_episodes(epochs, _nightly())


def test_rejects_multi_epoch_length():
    epochs = pd.concat(
        [
            _epochs([("2026-01-01 23:00:00", "asleep")], epoch_length_s=60),
            _epochs([("2026-01-01 23:00:05", "asleep")], epoch_length_s=5),
        ],
        ignore_index=True,
    )
    with pytest.raises(ValueError):
        sleep.aggregate_sleep_episodes(epochs, _nightly())


# --- per-night plausibility QC (night_qc_pass / night_qc_flags) -------------


def _qc_flags(result):
    return set(str(result["night_qc_flags"].iloc[0]).split(",")) - {""}


def _plausible_night(**kwargs):
    """A nightly row that fires no QC flag, as the baseline to perturb."""
    defaults = dict(
        total_sleep_time=400.0,
        wake_after_sleep_onset=20.0,
        sleep_onset_latency=10.0,
        percent_time_asleep=83.3,
    )
    return _nightly(**{**defaults, **kwargs})


def _fully_worn_night():
    return _epochs([(f"2026-01-01 2{h}:00:00", "asleep") for h in (2, 3)])


def test_plausible_night_passes_with_no_flags():
    result = sleep.aggregate_sleep_episodes(_fully_worn_night(), _plausible_night())

    assert result["night_qc_pass"].iloc[0]
    assert _qc_flags(result) == set()


def test_impossible_sleep_efficiency_is_flagged_not_clamped():
    result = sleep.aggregate_sleep_episodes(
        _fully_worn_night(), _plausible_night(percent_time_asleep=100.35)
    )

    assert not result["night_qc_pass"].iloc[0]
    assert "EFFICIENCY_OUT_OF_RANGE" in _qc_flags(result)
    # Surfacing, not clamping -- the original value is still there to inspect.
    assert result["sleep_efficiency"].iloc[0] == pytest.approx(100.35)


def test_tst_exceeding_the_tso_window_is_flagged():
    result = sleep.aggregate_sleep_episodes(
        _fully_worn_night(), _plausible_night(total_sleep_time=500.0)  # window is 480 min
    )

    flags = _qc_flags(result)
    assert "TST_EXCEEDS_TSO" in flags
    assert "TST_WASO_EXCEEDS_TSO" in flags


def test_negative_endpoints_are_flagged():
    result = sleep.aggregate_sleep_episodes(
        _fully_worn_night(),
        _plausible_night(sleep_onset_latency=-5.0, wake_after_sleep_onset=-1.0),
    )

    assert {"NEGATIVE_LATENCY", "NEGATIVE_WASO"} <= _qc_flags(result)


def test_implausibly_short_sleep_period_is_flagged():
    # Implausibly short "nights": HDCZA's longest low-movement bout of the
    # day, accepted at any length because skdh's min_rest_period is dead code.
    epochs = _epochs([("2026-01-01 22:00:00", "asleep"), ("2026-01-01 22:30:00", "asleep")])
    nightly = _plausible_night(
        tso_end="2026-01-01 22:48:00", total_sleep_time=48.0, percent_time_asleep=100.0
    )

    result = sleep.aggregate_sleep_episodes(epochs, nightly)

    assert "TSO_TOO_SHORT" in _qc_flags(result)
    assert not result["night_qc_pass"].iloc[0]


def test_implausibly_long_sleep_period_is_flagged():
    epochs = _epochs([("2026-01-01 22:00:00", "asleep")])
    nightly = _plausible_night(tso_end="2026-01-02 12:00:00", total_sleep_time=700.0)

    assert "TSO_TOO_LONG" in _qc_flags(sleep.aggregate_sleep_episodes(epochs, nightly))


def test_low_coverage_night_is_flagged():
    epochs = _epochs(
        [
            ("2026-01-01 22:00:00", "asleep"),
            ("2026-01-01 23:00:00", None),
            ("2026-01-02 00:00:00", None),
            ("2026-01-02 01:00:00", None),
        ]
    )

    result = sleep.aggregate_sleep_episodes(epochs, _plausible_night())

    assert result["coverage_fraction"].iloc[0] == pytest.approx(0.25)
    assert "LOW_COVERAGE" in _qc_flags(result)


def test_night_whose_day_window_runs_past_the_recording_is_flagged():
    epochs = _fully_worn_night()
    nightly = _plausible_night()
    # skdh's own day-window columns; the window extends beyond the epochs, so
    # the night had only part of its 24h to detect a sleep period in.
    nightly["day_start_timestamp"] = pd.Timestamp("2026-01-01 12:00:00")
    nightly["day_end_timestamp"] = pd.Timestamp("2026-01-02 12:00:00")

    assert "TRUNCATED_DAY_WINDOW" in _qc_flags(sleep.aggregate_sleep_episodes(epochs, nightly))


def _night_at_a_deployment_edge(second_session_start):
    """ses-001's last night, whose day window runs past ses-001's final epoch.

    A later ses-002 starts at ``second_session_start``. The night's window ends
    at noon on 01-02 and ses-001's last epoch is 01-02 06:00.
    """
    first = _epochs(
        [(t, "asleep") for t in pd.date_range("2026-01-01 22:00", "2026-01-02 06:00", freq="60s")],
        session_id="ses-001",
    )
    second = _epochs(
        [(t, "wake") for t in pd.date_range(second_session_start, periods=600, freq="60s")],
        session_id="ses-002",
    )
    nightly = _plausible_night()
    nightly["session_id"] = pd.array(["ses-001"], dtype="string")
    nightly["day_start_timestamp"] = pd.Timestamp("2026-01-01 22:00:00")
    nightly["day_end_timestamp"] = pd.Timestamp("2026-01-02 12:00:00")
    return pd.concat([first, second], ignore_index=True), nightly


def test_a_night_cut_off_by_its_deployments_end_is_flagged_despite_a_later_one():
    # Measured against the participant's whole recording, a deployment weeks
    # later made this night look complete, and it passed QC as a real one.
    epochs, nightly = _night_at_a_deployment_edge("2026-02-01 10:00")
    assert "TRUNCATED_DAY_WINDOW" in _qc_flags(sleep.aggregate_sleep_episodes(epochs, nightly))


def test_a_night_whose_deployment_runs_straight_into_the_next_is_not_truncated():
    # Back-to-back sessions are one recording, so the window is fully covered.
    epochs, nightly = _night_at_a_deployment_edge("2026-01-02 06:01")
    assert "TRUNCATED_DAY_WINDOW" not in _qc_flags(sleep.aggregate_sleep_episodes(epochs, nightly))


def test_missing_day_window_columns_skip_the_truncation_check():
    # nightly's day-window columns aren't part of any schema this package
    # owns, so their absence must not raise.
    result = sleep.aggregate_sleep_episodes(_fully_worn_night(), _plausible_night())

    assert "TRUNCATED_DAY_WINDOW" not in _qc_flags(result)


def test_absent_skdh_endpoints_do_not_flag():
    # A NaN is un-checkable, not out of range -- qc.flag_out_of_range's own
    # contract. A vendor path leans on this for columns its source omits.
    nightly = _plausible_night().drop(
        columns=["sleep_onset_latency", "wake_after_sleep_onset"]
    )

    result = sleep.aggregate_sleep_episodes(_fully_worn_night(), nightly)

    assert _qc_flags(result) == set()
    assert result["night_qc_pass"].iloc[0]


def test_qc_bounds_are_caller_overridable():
    epochs = _epochs([("2026-01-01 22:00:00", "asleep")])
    nightly = _plausible_night(tso_end="2026-01-01 22:48:00", total_sleep_time=48.0)

    assert "TSO_TOO_SHORT" in _qc_flags(sleep.aggregate_sleep_episodes(epochs, nightly))
    relaxed = sleep.aggregate_sleep_episodes(epochs, nightly, min_tso_duration_min=30.0)
    assert "TSO_TOO_SHORT" not in _qc_flags(relaxed)


# --- attach_night_qc, called directly (public) -------------------------------


def test_attach_night_qc_is_public_and_mutates_in_place():
    result = pd.DataFrame(
        {
            "sleep_onset": pd.to_datetime(["2026-01-01 22:00:00"]),
            "wake_time": pd.to_datetime(["2026-01-02 06:00:00"]),
            "tso_duration_min": [480.0],
            "TST": [400.0],
            "WASO": [20.0],
            "sleep_efficiency": [83.3],
            "sleep_latency": [10.0],
            "coverage_fraction": [1.0],
        }
    )
    assert sleep.attach_night_qc(result, epoch_span=(
        pd.Timestamp("2026-01-01 00:00:00"), pd.Timestamp("2026-01-03 00:00:00")
    )) is None
    assert result["night_qc_pass"].tolist() == [True]
    assert result["night_qc_flags"].tolist() == [""]


def test_attach_night_qc_derives_tso_duration_when_not_supplied():
    # tso_duration_min is an skdh intermediate, not a SLEEP_EPISODE_COLUMNS
    # member -- a vendor source has the interval but not that column, and must
    # still get the same duration checks.
    without = pd.DataFrame(
        {
            "sleep_onset": pd.to_datetime(["2026-01-01 23:30:00"]),
            "wake_time": pd.to_datetime(["2026-01-02 00:30:00"]),  # 60 min: too short
            "TST": [50.0],
            "WASO": [5.0],
            "sleep_efficiency": [83.3],
            "sleep_latency": [5.0],
            "coverage_fraction": [1.0],
        }
    )
    sleep.attach_night_qc(without, epoch_span=(
        pd.Timestamp("2026-01-01 00:00:00"), pd.Timestamp("2026-01-03 00:00:00")
    ))
    assert "TSO_TOO_SHORT" in without["night_qc_flags"].iloc[0]


def test_a_supplied_tso_duration_wins_over_the_derived_one():
    # skdh's own duration is what its endpoints were computed against;
    # re-deriving it would reintroduce the basis mismatch this module avoids.
    frame = pd.DataFrame(
        {
            "sleep_onset": pd.to_datetime(["2026-01-01 22:00:00"]),
            "wake_time": pd.to_datetime(["2026-01-02 06:00:00"]),  # 480 min
            "tso_duration_min": [60.0],                             # but skdh says 60
            "TST": [50.0],
            "WASO": [5.0],
            "sleep_efficiency": [83.3],
            "sleep_latency": [5.0],
            "coverage_fraction": [1.0],
        }
    )
    sleep.attach_night_qc(frame, epoch_span=(
        pd.Timestamp("2026-01-01 00:00:00"), pd.Timestamp("2026-01-03 00:00:00")
    ))
    assert "TSO_TOO_SHORT" in frame["night_qc_flags"].iloc[0]


def test_every_flag_attach_night_qc_writes_is_in_the_declared_vocabulary():
    # A night that trips every check at once. The vocabulary is what the
    # dashboard's plain-words wording is checked against, so a code written
    # here and missing there would reach a reader as an unexplained code.
    result = pd.DataFrame(
        {
            "sleep_onset": pd.to_datetime(["2026-01-01 23:30:00"]),
            "wake_time": pd.to_datetime(["2026-01-02 00:30:00"]),
            "day_start_timestamp": pd.to_datetime(["2025-12-31 12:00:00"]),
            "day_end_timestamp": pd.to_datetime(["2026-01-02 12:00:00"]),
            "tso_duration_min": [60.0],
            "TST": [200.0],
            "WASO": [-5.0],
            "sleep_efficiency": [140.0],
            "sleep_latency": [-1.0],
            "coverage_fraction": [0.1],
        }
    )
    sleep.attach_night_qc(result, epoch_span=(
        pd.Timestamp("2026-01-01 00:00:00"), pd.Timestamp("2026-01-02 00:00:00")
    ))
    written = set(result["night_qc_flags"].iloc[0].split(","))
    assert written <= set(sleep.NIGHT_QC_FLAGS)
    assert len(written) >= 7
    assert len(set(sleep.NIGHT_QC_FLAGS)) == len(sleep.NIGHT_QC_FLAGS)
