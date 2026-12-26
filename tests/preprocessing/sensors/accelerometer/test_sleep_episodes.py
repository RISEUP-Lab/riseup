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
            ("2026-01-01 22:00:00", "awake_in_spt"),  # before the first asleep: latency
            ("2026-01-01 23:00:00", "asleep"),
            ("2026-01-01 23:30:00", "awake_in_spt"),
            ("2026-01-02 00:00:00", "asleep"),
            ("2026-01-02 05:00:00", "wake"),  # unmatched-minute artifact, still in window
        ]
    )
    result = sleep.aggregate_sleep_episodes(epochs, _nightly())
    assert len(result) == 1
    assert result["TST_epoch"].iloc[0] == pytest.approx(2 * 60 / 60.0)  # 2 asleep epochs
    assert result["WASO_epoch"].iloc[0] == pytest.approx(1 * 60 / 60.0)  # 1 awake between them


def _minute_night(stages, *, start="2026-01-01 22:00:00", epoch_length_s=60):
    """One night of consecutive epochs from ``start``, its sleep period exactly covering them."""
    timestamps = pd.date_range(start, periods=len(stages), freq=f"{epoch_length_s}s")
    epochs = _epochs(list(zip(timestamps, stages)), epoch_length_s=epoch_length_s)
    end = timestamps[-1] + pd.Timedelta(epoch_length_s, unit="s")
    return epochs, _nightly(tso_start=str(timestamps[0]), tso_end=str(end))


def test_waso_epoch_counts_only_the_wake_between_the_first_and_last_epoch_asleep():
    # Three minutes awake before the first minute asleep (the sleep latency), two awake after the
    # last (the final awakening), and, between them, two awake and one not worn. WASO is the wake
    # between the first and the last minute asleep: 2 minutes, not the 7 awake in the whole period.
    # The not-worn epoch has no stage and counts as neither.
    stages = [
        "awake_in_spt", "awake_in_spt", "awake_in_spt",
        "asleep", "awake_in_spt", None, "awake_in_spt", "asleep",
        "awake_in_spt", "awake_in_spt",
    ]
    epochs, nightly = _minute_night(stages)
    result = sleep.aggregate_sleep_episodes(epochs, nightly)
    assert result["WASO_epoch"].iloc[0] == pytest.approx(2.0)
    assert result["TST_epoch"].iloc[0] == pytest.approx(2.0)
    assert result["sleep_latency_epoch"].iloc[0] == pytest.approx(3.0)


def test_waso_epoch_is_counted_in_minutes_at_any_epoch_length():
    stages = ["awake_in_spt", "asleep", "awake_in_spt", "awake_in_spt", "asleep", "awake_in_spt"]
    epochs, nightly = _minute_night(stages, epoch_length_s=30)
    result = sleep.aggregate_sleep_episodes(epochs, nightly)
    assert result["WASO_epoch"].iloc[0] == pytest.approx(2 * 30 / 60.0)


def test_waso_epoch_matches_skdh_wake_after_sleep_onset_on_a_worn_night():
    # skdh's own endpoint, the one `WASO` is read from, on the same minutes: on a fully worn night of
    # minute epochs the two agree, whatever the pattern of sleep and wake.
    from skdh.sleep.endpoints import WakeAfterSleepOnset

    rng = np.random.default_rng(7)
    for _ in range(20):
        asleep = rng.random(120) < 0.7
        asleep[:5] = False  # some latency
        stages = np.where(asleep, "asleep", "awake_in_spt").tolist()
        epochs, nightly = _minute_night(stages)
        result = sleep.aggregate_sleep_episodes(epochs, nightly)
        assert result["WASO_epoch"].iloc[0] == pytest.approx(WakeAfterSleepOnset().predict(asleep))


def test_waso_epoch_missing_when_no_epoch_is_asleep():
    # Wake after sleep onset is undefined without a sleep onset: missing, as skdh's endpoint and
    # sleep_latency_epoch are, never the whole awake period and never a zero.
    epochs, nightly = _minute_night(["awake_in_spt"] * 4 + [None] * 2)
    result = sleep.aggregate_sleep_episodes(epochs, nightly)
    assert np.isnan(result["WASO_epoch"].iloc[0])
    assert result["TST_epoch"].iloc[0] == pytest.approx(0.0)
    assert np.isnan(result["sleep_latency_epoch"].iloc[0])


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


def _recording(start, end, *, asleep=("2026-01-01 22:00", "2026-01-02 06:00"), session_id="ses-001",
               off=None, epoch_length_s=60):
    """Epochs from ``start`` up to ``end``, asleep between the two times of ``asleep``, not worn between those of
    ``off``."""
    times = pd.date_range(start, end, freq=f"{epoch_length_s}s", inclusive="left")
    stage = np.where((times >= pd.Timestamp(asleep[0])) & (times < pd.Timestamp(asleep[1])), "asleep", "wake")
    epochs = _epochs(list(zip(times, stage)), session_id=session_id, epoch_length_s=epoch_length_s)
    worn = np.ones(len(times), dtype=bool)
    if off is not None:
        worn = ~((times >= pd.Timestamp(off[0])) & (times < pd.Timestamp(off[1])))
    epochs["wear_flag"] = pd.array(worn, dtype="boolean")
    return epochs


def _night_in(day_start, day_end, *, opens="2026-01-01 12:00", session_id="ses-001", **kwargs):
    """The night of 1 January as ``detect_sleep`` gives it: its day window as recorded, and when that opens."""
    nightly = _plausible_night(**kwargs)
    nightly["session_id"] = pd.array([session_id], dtype="string")
    nightly["day_start_timestamp"] = [f"{pd.Timestamp(day_start):%Y-%m-%d %H:%M:%S.%f}"]
    nightly["day_end_timestamp"] = [f"{pd.Timestamp(day_end):%Y-%m-%d %H:%M:%S.%f}"]
    if opens is not None:
        nightly["day_window_start"] = [pd.Timestamp(opens)]
    return nightly


# --- too few valid hours in the night's noon-to-noon day: GGIR's includenightcrit --------------------


def test_a_recording_that_stops_after_waking_keeps_its_last_night():
    # Awake at 06:00, the device handed back at 08:00: 20 valid hours, and the sleep is whole. The check this
    # replaced failed the night because the recording stopped before noon.
    epochs = _recording("2026-01-01 08:00", "2026-01-02 08:00")
    night = _night_in("2026-01-01 12:00", "2026-01-02 07:59:59.96")
    result = sleep.aggregate_sleep_episodes(epochs, night)
    assert _qc_flags(result) == set()
    assert result["night_qc_pass"].iloc[0]


@pytest.mark.parametrize(
    "start, end, flagged",
    [
        ("2026-01-01 20:00", "2026-01-02 13:00", False),  # 16 hours to noon: exactly the bound passes
        ("2026-01-01 20:01", "2026-01-02 13:00", True),   # a minute less does not
        ("2026-01-01 08:00", "2026-01-02 07:00", False),  # 19 hours, cut short at the end
        ("2026-01-01 14:59", "2026-01-02 06:59", False),  # 16 hours, cut short at both ends
        ("2026-01-01 15:00", "2026-01-02 06:59", True),
    ],
)
def test_the_first_and_the_last_night_are_judged_by_the_same_sixteen_hours(start, end, flagged):
    epochs = _recording(start, end)
    noon, next_noon = pd.Timestamp("2026-01-01 12:00"), pd.Timestamp("2026-01-02 12:00")
    last_sample = pd.Timestamp(end) - pd.Timedelta(40, "ms")
    night = _night_in(max(pd.Timestamp(start), noon), min(last_sample, next_noon))
    flags = _qc_flags(sleep.aggregate_sleep_episodes(epochs, night))
    assert flags == ({"TOO_FEW_VALID_HOURS"} if flagged else set())


def test_time_not_worn_is_not_valid_wherever_in_the_day_it_falls():
    night = _night_in("2026-01-01 12:00", "2026-01-02 12:00")
    whole = ("2026-01-01 08:00", "2026-01-02 14:00")
    eight_off = _recording(*whole, off=("2026-01-01 12:00", "2026-01-01 20:00"))
    nine_off = _recording(*whole, off=("2026-01-01 12:00", "2026-01-01 21:00"))
    # Off before the day opens: not this night's day.
    before = _recording(*whole, off=("2026-01-01 08:00", "2026-01-01 12:00"))
    assert _qc_flags(sleep.aggregate_sleep_episodes(eight_off, night)) == set()
    assert _qc_flags(sleep.aggregate_sleep_episodes(nine_off, night)) == {"TOO_FEW_VALID_HOURS"}
    assert _qc_flags(sleep.aggregate_sleep_episodes(before, night)) == set()


def test_wear_that_is_not_known_is_not_valid():
    epochs = _recording("2026-01-01 08:00", "2026-01-02 14:00")
    epochs.loc[epochs["timestamp"].between("2026-01-01 12:00", "2026-01-01 21:00"), "wear_flag"] = pd.NA
    night = _night_in("2026-01-01 12:00", "2026-01-02 12:00")
    assert _qc_flags(sleep.aggregate_sleep_episodes(epochs, night)) == {"TOO_FEW_VALID_HOURS"}


def test_epochs_without_wear_are_refused_where_the_valid_hours_need_it():
    epochs = _recording("2026-01-01 08:00", "2026-01-02 14:00").drop(columns="wear_flag")
    night = _night_in("2026-01-01 12:00", "2026-01-02 12:00")
    with pytest.raises(ValueError, match="epochs has no column 'wear_flag'.*valid hours.*min_night_valid_hours=0"):
        sleep.aggregate_sleep_episodes(epochs, night)
    # With the check switched off nothing reads the column, and the other checks still run.
    whole = sleep.aggregate_sleep_episodes(epochs, night, min_night_valid_hours=0)
    assert _qc_flags(whole) == set()
    late = _night_in("2026-01-01 12:00", "2026-01-02 12:00", tso_end="2026-01-01 23:00", total_sleep_time=50.0,
                     wake_after_sleep_onset=0.0)
    assert _qc_flags(sleep.aggregate_sleep_episodes(epochs, late, min_night_valid_hours=0)) == {"TSO_TOO_SHORT"}


def test_the_bound_on_valid_hours_is_the_callers_and_zero_switches_it_off():
    epochs = _recording("2026-01-01 20:01", "2026-01-02 13:00")
    night = _night_in("2026-01-01 20:01", "2026-01-02 12:00")
    assert _qc_flags(sleep.aggregate_sleep_episodes(epochs, night, min_night_valid_hours=15)) == set()
    assert _qc_flags(sleep.aggregate_sleep_episodes(epochs, night, min_night_valid_hours=0)) == set()
    assert _qc_flags(sleep.aggregate_sleep_episodes(epochs, night)) == {"TOO_FEW_VALID_HOURS"}


def test_a_later_deployment_adds_no_valid_hours_and_a_back_to_back_one_does():
    # ses-001 is handed back at 07:00 with 14 valid hours in the night's day; ses-002 records 09:00 to 14:00.
    first = _recording("2026-01-01 17:00", "2026-01-02 07:00")
    night = _night_in("2026-01-01 17:00", "2026-01-02 06:59:59.96")
    later = _recording("2026-01-02 09:00", "2026-01-02 14:00", session_id="ses-002")
    apart = pd.concat([first, later], ignore_index=True)
    assert _qc_flags(sleep.aggregate_sleep_episodes(apart, night)) == {"TOO_FEW_VALID_HOURS"}
    # Back to back, the two are one recording: 19 hours to noon.
    straight_on = _recording("2026-01-02 07:00", "2026-01-02 14:00", session_id="ses-002")
    together = pd.concat([first, straight_on], ignore_index=True)
    assert _qc_flags(sleep.aggregate_sleep_episodes(together, night)) == set()


def test_a_back_to_back_deployment_before_the_nights_own_counts_too():
    # The night is found in ses-002, which starts at 21:00; ses-001 ran up to then from 14:00. Only the time the
    # day window opens at (noon) says that ses-001's hours are this night's.
    first = _recording("2026-01-01 14:00", "2026-01-01 21:00", session_id="ses-001")
    second = _recording("2026-01-01 21:00", "2026-01-02 11:00", session_id="ses-002")
    epochs = pd.concat([first, second], ignore_index=True)
    night = _night_in("2026-01-01 21:00", "2026-01-02 10:59:59.96", session_id="ses-002")
    assert _qc_flags(sleep.aggregate_sleep_episodes(epochs, night)) == set()
    without = night.drop(columns="day_window_start")
    assert _qc_flags(sleep.aggregate_sleep_episodes(epochs, without)) == {"TOO_FEW_VALID_HOURS"}


@pytest.mark.parametrize(
    "start, day_start, end, day_end",
    [
        ("2026-01-01 20:00", "2026-01-01 20:00:40.5", "2026-01-02 13:00", "2026-01-02 12:00:00.02"),
        ("2026-01-01 20:00", "2026-01-01 20:00:40.5", "2026-01-02 13:00", "2026-01-02 11:59:59.98"),
        ("2026-01-01 08:00", "2026-01-01 11:59:59.98", "2026-01-02 04:00", "2026-01-02 03:59:20.5"),
        ("2026-01-01 08:00", "2026-01-01 12:00:00.02", "2026-01-02 04:00", "2026-01-02 03:59:20.5"),
    ],
)
def test_nights_given_without_the_time_their_day_opens_at_are_judged_the_same(start, day_start, end, day_end):
    # Sixteen hours either way: an edge epoch recorded in part counts whole, and the sample nearest noon, just
    # before it or just after, moves no epoch from one day to the next.
    epochs = _recording(start, end, asleep=("2026-01-01 22:00", "2026-01-02 02:00"))
    night = _night_in(day_start, day_end, tso_end="2026-01-02 02:00", total_sleep_time=200.0, wake_after_sleep_onset=0.0)
    for nightly in (night, night.drop(columns="day_window_start")):
        assert _qc_flags(sleep.aggregate_sleep_episodes(epochs, nightly)) == set()
        assert _qc_flags(sleep.aggregate_sleep_episodes(epochs, nightly, min_night_valid_hours=16.01)) == {
            "TOO_FEW_VALID_HOURS"}


def test_the_valid_hours_are_the_same_at_an_hourly_epoch():
    epochs = _recording("2026-01-01 20:00", "2026-01-02 13:00", epoch_length_s=3600)
    night = _night_in("2026-01-01 20:00", "2026-01-02 12:00")
    assert _qc_flags(sleep.aggregate_sleep_episodes(epochs, night)) == set()
    epochs = _recording("2026-01-01 21:00", "2026-01-02 13:00", epoch_length_s=3600)
    night = _night_in("2026-01-01 21:00", "2026-01-02 12:00")
    assert _qc_flags(sleep.aggregate_sleep_episodes(epochs, night)) == {"TOO_FEW_VALID_HOURS"}


# --- sleep that runs up to the start or the end of the recording --------------------------------------


@pytest.mark.parametrize(
    "gap_s, flagged",
    [(0, True), (149.95, True), (154.95, True), (155, False), (600, False)],
)
def test_sleep_under_way_as_the_recording_stops_is_flagged(gap_s, flagged):
    # 149.95 to 154.95 s is the nearest the method can place the end of a period to the last sample.
    last_sample = pd.Timestamp("2026-01-02 06:00:20")
    epochs = _recording("2026-01-01 08:00", "2026-01-02 06:01")
    night = _night_in("2026-01-01 12:00", last_sample, tso_end=last_sample - pd.Timedelta(gap_s, "s"))
    flags = _qc_flags(sleep.aggregate_sleep_episodes(epochs, night))
    assert flags == ({"SLEEP_AT_RECORDING_EDGE"} if flagged else set())


@pytest.mark.parametrize("gap_s, flagged", [(0, True), (150, True), (155, False), (600, False)])
def test_sleep_under_way_as_the_recording_starts_is_flagged_alike(gap_s, flagged):
    first_sample = pd.Timestamp("2026-01-01 19:30:40.123456789")
    epochs = _recording("2026-01-01 19:30", "2026-01-02 14:00")
    night = _night_in(first_sample, "2026-01-02 12:00", tso_start=first_sample + pd.Timedelta(gap_s, "s"))
    flags = _qc_flags(sleep.aggregate_sleep_episodes(epochs, night))
    assert flags == ({"SLEEP_AT_RECORDING_EDGE"} if flagged else set())


def test_the_edge_is_the_first_sample_and_not_the_first_epochs_start():
    # At hourly epochs the first epoch starts 40 minutes before the first sample.
    first_sample = pd.Timestamp("2026-01-01 19:40")
    epochs = _recording("2026-01-01 19:00", "2026-01-02 14:00", epoch_length_s=3600)
    night = _night_in(first_sample, "2026-01-02 12:00", tso_start=first_sample + pd.Timedelta(150, "s"))
    assert _qc_flags(sleep.aggregate_sleep_episodes(epochs, night)) == {"SLEEP_AT_RECORDING_EDGE"}


def test_sleep_at_a_day_windows_edge_inside_the_recording_is_not_at_the_recordings():
    # The window opens at noon, and the recording two hours before it.
    epochs = _recording("2026-01-01 10:00", "2026-01-02 14:00")
    night = _night_in("2026-01-01 12:00", "2026-01-02 12:00", tso_start="2026-01-01 12:02:30",
                      tso_end="2026-01-01 20:00", total_sleep_time=400.0)
    assert _qc_flags(sleep.aggregate_sleep_episodes(epochs, night)) == set()


def _night_at_a_deployment_edge(second_session_start):
    """ses-001 stops at 06:00 with the person asleep; a later ses-002 starts at ``second_session_start``."""
    first = _recording("2026-01-01 08:00", "2026-01-02 06:00", session_id="ses-001")
    second = _recording(second_session_start, pd.Timestamp(second_session_start) + pd.Timedelta(10, "h"),
                        session_id="ses-002")
    night = _night_in("2026-01-01 12:00", "2026-01-02 05:59:59.96", tso_end="2026-01-02 05:57:30")
    return pd.concat([first, second], ignore_index=True), night


def test_a_night_cut_off_by_its_deployments_end_is_flagged_despite_a_later_one():
    # Measured against the participant's whole recording, a deployment weeks later made this night look complete.
    epochs, night = _night_at_a_deployment_edge("2026-02-01 10:00")
    assert _qc_flags(sleep.aggregate_sleep_episodes(epochs, night)) == {"SLEEP_AT_RECORDING_EDGE"}


def test_a_night_whose_deployment_runs_straight_into_the_next_is_at_no_edge():
    # Back-to-back sessions are one recording, which goes on.
    epochs, night = _night_at_a_deployment_edge("2026-01-02 06:00")
    assert _qc_flags(sleep.aggregate_sleep_episodes(epochs, night)) == set()


def test_missing_day_window_columns_skip_both_checks():
    # A night at both edges of a recording of eight hours, given without its day window: nothing to judge it by.
    # The epochs need no wear_flag then either.
    epochs = _recording("2026-01-01 22:00", "2026-01-02 06:00").drop(columns="wear_flag")
    result = sleep.aggregate_sleep_episodes(epochs, _plausible_night())
    assert _qc_flags(result) == set()


def test_no_check_writes_the_retired_code():
    assert "TRUNCATED_DAY_WINDOW" not in sleep.NIGHT_QC_FLAGS
    assert sleep.RETIRED_NIGHT_QC_FLAGS == ("TRUNCATED_DAY_WINDOW",)


# --- the night ends at waking ----------------------------------------------------------------------


def test_an_epoch_that_starts_exactly_at_wake_time_is_not_in_the_night():
    epochs = _recording("2026-01-01 08:00", "2026-01-02 14:00", asleep=("2026-01-01 22:00", "2026-01-02 06:01"))
    exact = sleep.aggregate_sleep_episodes(epochs, _plausible_night(tso_end="2026-01-02 06:00:00"))
    # One nanosecond past the minute, as the times used to be stored, took the next minute in.
    late = sleep.aggregate_sleep_episodes(epochs, _plausible_night(tso_end="2026-01-02 06:00:00.000000001"))
    assert exact["TST_epoch"].iloc[0] == 480.0
    assert late["TST_epoch"].iloc[0] == 481.0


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
            "night_valid_hours": [3.0],
            "tso_duration_min": [60.0],
            "TST": [200.0],
            "WASO": [-5.0],
            "sleep_efficiency": [140.0],
            "sleep_latency": [-1.0],
            "coverage_fraction": [0.1],
        }
    )
    sleep.attach_night_qc(result, epoch_span=(
        pd.Timestamp("2026-01-01 00:00:00"), pd.Timestamp("2026-01-02 00:30:00")
    ))
    written = set(result["night_qc_flags"].iloc[0].split(","))
    # Every code but the one that contradicts another raised here (a period cannot be both too short and too long).
    assert written == set(sleep.NIGHT_QC_FLAGS) - {"TSO_TOO_LONG"}
    assert len(set(sleep.NIGHT_QC_FLAGS)) == len(sleep.NIGHT_QC_FLAGS)


# --- the settings and the epoch length, refused before any work ------------------------------------


@pytest.mark.parametrize(
    "settings, error, match",
    [
        ({"min_tso_duration_min": -1.0}, ValueError, "min_tso_duration_min must be 0 or more"),
        ({"min_tso_duration_min": float("inf")}, ValueError, "min_tso_duration_min must be a finite number"),
        ({"max_tso_duration_min": 120.0}, ValueError, "max_tso_duration_min must be at least"),
        ({"max_tso_duration_min": float("nan")}, ValueError, "max_tso_duration_min must be"),
        ({"min_night_coverage_fraction": 1.2}, ValueError, "min_night_coverage_fraction must be a share from 0 to 1"),
        ({"min_night_coverage_fraction": None}, TypeError, "min_night_coverage_fraction must be a share"),
        ({"min_night_valid_hours": -1}, ValueError, "min_night_valid_hours must be 0 or more"),
        ({"min_night_valid_hours": 25}, ValueError, "min_night_valid_hours must be 24 or less"),
        ({"min_night_valid_hours": "16"}, TypeError, "min_night_valid_hours must be a number"),
    ],
)
def test_check_settings_refuses_by_name(settings, error, match):
    with pytest.raises(error, match=match):
        sleep.check_settings(**settings)


def test_check_settings_allows_no_upper_bound_and_the_edges():
    sleep.check_settings(min_tso_duration_min=0.0, max_tso_duration_min=float("inf"),
                         min_night_coverage_fraction=1.0)
    sleep.check_settings(min_tso_duration_min=180.0, max_tso_duration_min=180.0,
                         min_night_coverage_fraction=0.0)


def test_check_settings_takes_the_step_s_own_names_and_defaults():
    import inspect

    step = inspect.signature(sleep.aggregate_sleep_episodes).parameters
    for name, parameter in inspect.signature(sleep.check_settings).parameters.items():
        assert parameter.kind is parameter.KEYWORD_ONLY
        assert step[name].default == parameter.default


def test_bounds_out_of_order_are_refused_before_the_nights_are_read():
    with pytest.raises(ValueError, match="max_tso_duration_min must be at least"):
        sleep.aggregate_sleep_episodes(None, None, min_tso_duration_min=600.0, max_tso_duration_min=500.0)


def test_an_epoch_length_that_does_not_divide_a_day_is_refused():
    """Epochs start at midnight and the epoch holding onset is found counting from 1970: one grid
    only where the length divides a day, so 7 s (which does not) is refused, not miscounted."""
    epochs = _epochs([("2026-01-01 22:00:00", "asleep"), ("2026-01-01 22:00:07", "asleep")], epoch_length_s=7)
    with pytest.raises(ValueError, match="must divide 86400"):
        sleep.aggregate_sleep_episodes(epochs, _nightly())
