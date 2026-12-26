"""Tests for riseup.preprocessing.timebase.

Pure calendar arithmetic against the system IANA database -- no disk I/O and
no data fixtures. Dates are chosen to hit the awkward cases deliberately:
both European transition directions, a southern-hemisphere zone, a zone that
transitions *at* local midnight (the case that breaks naive implementations),
and a zone with no DST at all.
"""

import math
import re
from zoneinfo import ZoneInfoNotFoundError

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing import timebase


# --- day_length_hours --------------------------------------------------------


@pytest.mark.parametrize(
    ("date", "timezone", "expected"),
    [
        # Europe/London, 2026: BST starts 29 March, ends 25 October.
        ("2026-03-28", "Europe/London", 24.0),
        ("2026-03-29", "Europe/London", 23.0),  # spring forward
        ("2026-03-30", "Europe/London", 24.0),
        ("2026-10-25", "Europe/London", 25.0),  # fall back
        ("2026-07-01", "Europe/London", 24.0),
        # US zones transition on different dates from Europe -- a cohort
        # spanning both (AoU) has transition days in four distinct places.
        ("2026-03-08", "America/New_York", 23.0),
        ("2026-11-01", "America/New_York", 25.0),
        # Southern hemisphere: the directions are reversed in the calendar.
        ("2026-10-04", "Australia/Sydney", 23.0),
        # No DST at all -- every day is 24 h, so no window is ever excluded.
        ("2026-03-29", "Asia/Tokyo", 24.0),
        ("2026-11-01", "America/Phoenix", 24.0),
    ],
)
def test_day_length_hours(date, timezone, expected):
    assert timebase.day_length_hours(date, timezone) == expected


def test_day_length_hours_handles_a_zone_that_transitions_at_midnight():
    # America/Santiago shifts at local midnight, so the naive "look up the
    # offset at 00:00" probe lands on a nonexistent/ambiguous local time.
    # zoneinfo resolves it deterministically instead of raising, so the
    # midnight-to-midnight difference is still the day's true length.
    assert timebase.day_length_hours("2026-09-06", "America/Santiago") == 23.0
    assert timebase.day_length_hours("2026-09-05", "America/Santiago") == 24.0


def test_day_length_hours_ignores_any_time_of_day_component():
    assert timebase.day_length_hours(pd.Timestamp("2026-03-29 17:42:11"), "Europe/London") == 23.0


def test_day_length_hours_rejects_unknown_timezone():
    with pytest.raises(ZoneInfoNotFoundError):
        timebase.day_length_hours("2026-07-08", "Europe/Atlantis")


# --- build_day_calendar ------------------------------------------------------


def test_build_day_calendar_flags_only_the_transition_day():
    dates = pd.date_range("2026-03-26", periods=7, freq="D")

    calendar = timebase.build_day_calendar(dates, "Europe/London")

    assert list(calendar.columns) == timebase.DAY_CALENDAR_COLUMNS
    assert len(calendar) == 7
    flagged = calendar.loc[calendar["is_dst_transition_day"], "date"]
    assert list(flagged) == [pd.Timestamp("2026-03-29")]
    assert calendar.loc[calendar["date"] == pd.Timestamp("2026-03-29"), "day_length_hours"].iloc[0] == 23.0


def test_build_day_calendar_with_no_timezone_reports_not_checked():
    # None must be distinguishable from "checked and clean": nothing is
    # flagged, but the day length is NaN rather than a confident 24.
    dates = pd.date_range("2026-03-26", periods=5, freq="D")

    calendar = timebase.build_day_calendar(dates, None)

    assert not calendar["is_dst_transition_day"].any()
    assert calendar["day_length_hours"].isna().all()


def test_build_day_calendar_preserves_input_order_and_normalises_to_ns():
    # Order matters because sweep_windows slices this frame positionally
    # against the same `dates` index rather than joining on the date column.
    # The [ns] cast is deliberate and matches schema.py's convention -- pandas
    # can hand back [us] from date_range, the same mismatch staging.py and
    # sleep_episodes.py already normalise for their merge keys.
    dates = pd.date_range("2026-07-01", periods=3, freq="D")

    calendar = timebase.build_day_calendar(dates, "Europe/London")

    assert list(calendar["date"]) == list(dates)
    assert calendar["date"].dtype == np.dtype("datetime64[ns]")
    assert calendar["is_dst_transition_day"].dtype == np.dtype("bool")


def test_build_day_calendar_empty_input():
    calendar = timebase.build_day_calendar(pd.DatetimeIndex([]), "Europe/London")
    assert len(calendar) == 0
    assert list(calendar.columns) == timebase.DAY_CALENDAR_COLUMNS


# --- validate_timezone -------------------------------------------------------


def test_validate_timezone_passes_through_known_zone_and_none():
    assert timebase.validate_timezone("Europe/London") == "Europe/London"
    assert timebase.validate_timezone(None) is None


def test_validate_timezone_error_names_the_offending_value_and_its_source():
    with pytest.raises(ZoneInfoNotFoundError, match="RecordingTimezone"):
        timebase.validate_timezone("BST")  # an abbreviation, not an IANA name


# --- the two axis helpers, defined once in ``timebase`` ------------------------


def test_infer_sampling_rate_is_the_median_interval_and_ignores_a_gap():
    stamps = pd.date_range("2026-01-01", periods=10, freq="250ms").append(
        pd.date_range("2026-01-01 00:01:00", periods=10, freq="250ms")
    )
    assert timebase.infer_sampling_rate(stamps.to_numpy()) == pytest.approx(4.0)


def test_infer_sampling_rate_refuses_too_few_or_non_increasing_samples():
    with pytest.raises(ValueError, match="cannot infer a sampling rate from 1"):
        timebase.infer_sampling_rate(pd.to_datetime(["2026-01-01"]).to_numpy(), label="x")
    same = pd.to_datetime(["2026-01-01", "2026-01-01"]).to_numpy()
    with pytest.raises(ValueError, match="not increasing"):
        timebase.infer_sampling_rate(same)


def test_to_unix_seconds_is_the_int64_nanosecond_axis_over_1e9():
    stamps = (
        pd.Timestamp("2026-01-01") + pd.to_timedelta([0, 500], unit="ms")
    ).to_numpy(dtype="datetime64[ns]")
    seconds = timebase.to_unix_seconds(stamps)
    assert seconds[1] - seconds[0] == pytest.approx(0.5)
    np.testing.assert_array_equal(seconds, stamps.astype("int64") / 1e9)


# --- find_breaks -------------------------------------------------------------
#
# A pipeline that indexes by sample position treats its input as one
# uninterrupted series. That holds for an axis built from a single
# (start, n, rate) triple -- every E4 and ICL session -- and fails for one
# concatenated from many blocks, as the EmbracePlus adapter builds.


def _axis(n, *, step_ms=250, gap_at=None, gap_s=0.0):
    """A uniform 4 Hz axis, optionally with one hole after sample ``gap_at``."""
    offsets = np.arange(n) * step_ms
    if gap_at is not None:
        offsets[gap_at + 1 :] += int(gap_s * 1000)
    return (
        pd.Timestamp("2026-01-01") + pd.to_timedelta(offsets, unit="ms")
    ).to_numpy(dtype="datetime64[ns]")


def test_a_uniform_axis_has_no_breaks():
    breaks = timebase.find_breaks(_axis(400), fs=4.0)
    assert breaks["index"].size == 0
    assert breaks["gap_s"].size == 0
    # The default tolerance is stated even when nothing tripped it, so a QC
    # record can name the number it applied.
    assert breaks["max_gap_s"] == pytest.approx(1.5 / 4.0)


def test_a_hole_is_reported_at_the_sample_before_it_with_its_duration():
    breaks = timebase.find_breaks(_axis(400, gap_at=199, gap_s=1800.0), fs=4.0)
    np.testing.assert_array_equal(breaks["index"], [199])
    # The interval spans the hole plus the sample step that would have followed.
    assert breaks["gap_s"][0] == pytest.approx(1800.25)


def test_several_holes_are_all_reported_in_order():
    axis = _axis(600, gap_at=199, gap_s=600.0)
    axis[400:] += np.timedelta64(1200, "s")
    breaks = timebase.find_breaks(axis, fs=4.0)
    np.testing.assert_array_equal(breaks["index"], [199, 399])
    np.testing.assert_allclose(breaks["gap_s"], [600.25, 1200.25])


def test_an_explicit_max_gap_s_bridges_a_shorter_hole():
    axis = _axis(400, gap_at=199, gap_s=30.0)
    assert timebase.find_breaks(axis, fs=4.0)["index"].size == 1
    bridged = timebase.find_breaks(axis, fs=4.0, max_gap_s=60.0)
    assert bridged["index"].size == 0
    assert bridged["max_gap_s"] == 60.0


def test_jitter_below_the_tolerance_is_not_a_break():
    # A recorded axis wanders; 1.5 sampling intervals separates "the next
    # sample, late" from "no next sample".
    axis = _axis(400, gap_at=199, gap_s=0.1)  # 350 ms against a 250 ms step
    assert timebase.find_breaks(axis, fs=4.0)["index"].size == 0


def test_fewer_than_two_samples_has_no_interval_and_so_no_break():
    for n in (0, 1):
        breaks = timebase.find_breaks(_axis(n), fs=4.0)
        assert breaks["index"].size == 0
        assert breaks["max_gap_s"] == pytest.approx(1.5 / 4.0)


@pytest.mark.parametrize("fs", [0, -1, float("nan"), float("inf")])
def test_a_rate_that_is_not_positive_and_finite_is_refused(fs):
    with pytest.raises(ValueError, match="fs must be positive"):
        timebase.find_breaks(_axis(10), fs=fs)


@pytest.mark.parametrize("max_gap_s", [0.0, -1.0, float("nan")])
def test_a_non_positive_max_gap_s_is_refused(max_gap_s):
    with pytest.raises(ValueError, match="max_gap_s must be positive"):
        timebase.find_breaks(_axis(10), fs=4.0, max_gap_s=max_gap_s)


def test_a_tolerance_below_one_sampling_interval_is_refused():
    # At 4 Hz consecutive samples are 0.25 s apart: a tolerance of 0.2 s made
    # every one of the 399 intervals a break, so nothing was continuous.
    with pytest.raises(ValueError, match=r"at least 0\.248757 s at 4 Hz, got 0\.2: .* one sampling interval, "
                                         r"1/fs = 0\.25 s"):
        timebase.find_breaks(_axis(400), fs=4.0, max_gap_s=0.2)


def _block(n, *, fs):
    """One block of ``n`` samples placed on its own measured rate ``fs``, as the EmbracePlus adapter places each."""
    offsets_ns = np.round(np.arange(n) * (1e9 / fs)).astype("int64")
    return (np.datetime64("2026-01-01T00:00:00", "ns") + offsets_ns.astype("timedelta64[ns]"))


def test_a_tolerance_of_one_declared_interval_holds_a_block_whose_clock_runs_slow():
    # A block at a nominal 1 Hz and measured at 0.9951 Hz, a little slower than
    # the slowest block measured on EmbracePlus recordings: its samples lie
    # 1.0049 s apart, within a 1 s tolerance and its margin, so a tolerance of
    # one nominal interval cuts nowhere inside the block.
    breaks = timebase.find_breaks(_block(1800, fs=0.9951), fs=0.9951, max_gap_s=1.0)
    assert breaks["index"].size == 0
    # The record states the tolerance as given; the margin is the rule's.
    assert breaks["max_gap_s"] == 1.0
    timebase.check_max_gap_s(1.0, fs=0.99999)


def test_a_gap_past_the_tolerance_and_its_margin_is_a_break():
    axis = _axis(400, step_ms=1000, gap_at=199, gap_s=0.006)  # one interval of 1.006 s
    breaks = timebase.find_breaks(axis, fs=1.0, max_gap_s=1.0)
    np.testing.assert_array_equal(breaks["index"], [199])
    within = _axis(400, step_ms=1000, gap_at=199, gap_s=0.004)  # 1.004 s, within 1 s and its 0.5 %
    assert timebase.find_breaks(within, fs=1.0, max_gap_s=1.0)["index"].size == 0


def test_a_tolerance_short_of_one_interval_by_more_than_the_margin_is_refused():
    with pytest.raises(ValueError, match=r"at least 0\.995025 s at 1 Hz, got 0\.99: with the 0\.5 % added"):
        timebase.check_max_gap_s(0.99, fs=1.0)
    assert timebase.shortest_max_gap_s(1.0) == pytest.approx(1.0 / (1.0 + timebase.GAP_TOLERANCE_MARGIN))
    # The shortest value the refusal names, as it prints it, is accepted.
    timebase.check_max_gap_s(0.995025, fs=1.0)


def test_a_declared_rate_holds_a_tolerance_to_the_plain_interval():
    # A command checks the rates the device records skin conductance at before
    # any recording is read. 0.999 s passes at a measured 1 Hz (with
    # its margin it reaches 1 s), but a block 0.45 % slow inside a session whose
    # median rate is 1 Hz, well within the margin, is then cut at every
    # interval: the tolerance has spent the margin meant for the clock. One
    # second holds the same block.
    slow = _block(600, fs=0.9955)
    assert timebase.find_breaks(slow, fs=1.0, max_gap_s=0.999)["index"].size == 599
    assert timebase.find_breaks(slow, fs=1.0, max_gap_s=1.0)["index"].size == 0
    timebase.check_max_gap_s(0.999, fs=1.0)
    with pytest.raises(ValueError, match=r"at least one sampling interval, 1/fs = 1 s at 1 Hz, "
                                         r"got 0\.999"):
        timebase.check_max_gap_s(0.999, fs=1.0, declared=True)
    timebase.check_max_gap_s(1.0, fs=1.0, declared=True)


@pytest.mark.parametrize("declared", [False, True])
@pytest.mark.parametrize("fs", [1.0, 2.0, 3.0, 4.0, 0.99999, 64.0])
def test_the_shortest_value_a_refusal_names_is_accepted(fs, declared):
    # The value is rounded up where it is printed, so a user typing it back is
    # never refused: at 4 Hz the shortest is 0.24875621... s, printed 0.248757.
    with pytest.raises(ValueError) as refused:
        timebase.check_max_gap_s(1e-6, fs=fs, declared=declared)
    named = float(re.search(r"(?:at least|1/fs =) ([0-9.]+) s at", str(refused.value)).group(1))
    timebase.check_max_gap_s(named, fs=fs, declared=declared)


def test_any_tolerance_accepted_at_a_measured_rate_cuts_no_interval_of_a_uniform_axis():
    # One expression for the margin, in the axis's unit: whatever rate is
    # worked out from a uniform axis of whole nanoseconds, its shortest
    # accepted tolerance is accepted and cuts none of its intervals, and a
    # hair less is refused.
    rng = np.random.default_rng(0)
    for step_ns in rng.integers(1_000_000, 10_000_000_000, size=2000):
        axis = np.datetime64("2026-01-01T00:00:00", "ns") + (np.arange(50) * int(step_ns)).astype("timedelta64[ns]")
        fs = timebase.infer_sampling_rate(axis)
        shortest = timebase.shortest_max_gap_s(fs)
        timebase.check_max_gap_s(shortest, fs=fs)
        for tolerance in (shortest, shortest * 1.001, 1.0 / fs):
            assert timebase.find_breaks(axis, fs=fs, max_gap_s=tolerance)["index"].size == 0, (step_ns, tolerance)
        with pytest.raises(ValueError):
            timebase.check_max_gap_s(math.nextafter(shortest, 0.0), fs=fs)


def test_the_default_tolerance_takes_no_margin():
    # 1.5 intervals at the measured rate is the default's rule, unchanged by
    # the margin a given tolerance takes: at 4 Hz an interval of 0.376 s,
    # 1 ms past 0.375 s, is a break, as it was before the margin existed.
    axis = _axis(400, gap_at=199, gap_s=0.126)
    breaks = timebase.find_breaks(axis, fs=4.0)
    np.testing.assert_array_equal(breaks["index"], [199])
    assert breaks["max_gap_s"] == pytest.approx(0.375)


def test_a_tolerance_of_exactly_one_sampling_interval_is_accepted():
    breaks = timebase.find_breaks(_axis(400), fs=4.0, max_gap_s=0.25)
    assert breaks["index"].size == 0
    assert breaks["max_gap_s"] == 0.25


def test_the_default_tolerance_passes_the_check_at_any_rate():
    # 1.5 sampling intervals is above one at every rate, so no caller that
    # leaves the tolerance to the default can be refused by the rule.
    for fs in (0.5, 1.0, 4.0, 32.0, 64.0, 100.0):
        assert timebase.find_breaks(_axis(10), fs=fs)["max_gap_s"] == pytest.approx(1.5 / fs)


def test_check_max_gap_s_without_a_rate_checks_only_the_sign():
    timebase.check_max_gap_s(None)
    timebase.check_max_gap_s(0.001)
    timebase.check_max_gap_s(None, fs=4.0)
    with pytest.raises(ValueError, match="max_gap_s must be positive"):
        timebase.check_max_gap_s(0.0)
    with pytest.raises(ValueError, match="one sampling interval"):
        timebase.check_max_gap_s(0.001, fs=4.0)


# --- session_spans: where a participant's recording starts and stops --------


def _session_epochs(*sessions, epoch_length_s=60):
    """(session_id, first, last) triples -> an epoch frame, one row per epoch."""
    frames = [
        pd.DataFrame(
            {
                "session_id": pd.array([sid] * len(stamps), dtype="string"),
                "timestamp": stamps,
            }
        )
        for sid, first, last in sessions
        for stamps in [pd.date_range(first, last, freq=f"{epoch_length_s}s")]
    ]
    return pd.concat(frames, ignore_index=True)


def test_one_session_spans_its_own_first_and_last_epoch():
    spans = timebase.session_spans(
        _session_epochs(("ses-001", "2026-01-01 10:00", "2026-01-03 09:59")), 60
    )
    assert spans.to_dict("records") == [
        {
            "session_id": "ses-001",
            "span_first": pd.Timestamp("2026-01-01 10:00"),
            "span_last": pd.Timestamp("2026-01-03 09:59"),
        }
    ]
    assert list(spans.columns) == timebase.SESSION_SPAN_COLUMNS


def test_a_session_less_table_is_one_span():
    # <NA> is one unnamed session -- and no column at all reads the same way.
    epochs = _session_epochs((pd.NA, "2026-01-01 10:00", "2026-01-01 11:00"))
    for frame in (epochs, epochs.drop(columns=["session_id"])):
        spans = timebase.session_spans(frame, 60)
        assert len(spans) == 1
        assert spans["session_id"].isna().all()
        assert spans["span_last"].iloc[0] == pd.Timestamp("2026-01-01 11:00")


def test_separated_sessions_keep_their_own_edges():
    # The gap between two deployments is not recorded time: each session's
    # edges are its own, not the participant's first and last epoch.
    spans = timebase.session_spans(
        _session_epochs(
            ("ses-002", "2026-02-01 09:00", "2026-02-02 08:00"),
            ("ses-001", "2026-01-01 10:00", "2026-01-02 10:29"),
        ),
        60,
    )
    assert spans["session_id"].tolist() == ["ses-001", "ses-002"]  # sorted by time
    assert spans["span_last"].tolist() == [
        pd.Timestamp("2026-01-02 10:29"),
        pd.Timestamp("2026-02-02 08:00"),
    ]


def test_abutting_sessions_are_one_continuous_recording():
    # A device swapped mid-day: the next session starts one epoch after the
    # last one's final epoch, so there is no edge between them.
    spans = timebase.session_spans(
        _session_epochs(
            ("ses-001", "2026-01-01 10:00", "2026-01-02 13:59"),
            ("ses-002", "2026-01-02 14:00", "2026-01-03 09:00"),
        ),
        60,
    )
    assert spans["span_first"].nunique() == 1
    assert spans["span_last"].nunique() == 1
    assert spans["span_last"].iloc[0] == pd.Timestamp("2026-01-03 09:00")


def test_a_gap_longer_than_one_epoch_is_an_edge():
    spans = timebase.session_spans(
        _session_epochs(
            ("ses-001", "2026-01-01 10:00", "2026-01-02 13:59"),
            ("ses-002", "2026-01-02 14:05", "2026-01-03 09:00"),
        ),
        60,
    )
    assert spans["span_last"].tolist() == [
        pd.Timestamp("2026-01-02 13:59"),
        pd.Timestamp("2026-01-03 09:00"),
    ]


def test_an_empty_table_has_no_spans():
    spans = timebase.session_spans(_session_epochs(("s", "2026-01-01", "2026-01-01")).iloc[0:0], 60)
    assert spans.empty
    assert list(spans.columns) == timebase.SESSION_SPAN_COLUMNS


# --- overlapping spans ------------------------------------------------------


def _spans(rows):
    return pd.DataFrame(rows, columns=["who", "start", "end"],
                        index=[f"s{i}" for i in range(len(rows))]).astype({"start": "datetime64[ns]",
                                                                         "end": "datetime64[ns]"})


def test_spans_that_overlap_by_any_amount_are_paired_and_spans_that_touch_are_not():
    t = pd.Timestamp("2026-03-01")
    h = pd.Timedelta(hours=1)
    spans = _spans([
        ("a", t, t + 5 * h),            # s0
        ("a", t + 5 * h, t + 9 * h),    # s1 touches s0
        ("a", t + 8 * h, t + 10 * h),   # s2 starts inside s1
        ("b", t, t + 48 * h),           # s3
        ("b", t + 2 * h, t + 3 * h),    # s4 inside s3
        ("b", t + 40 * h, t + 50 * h),  # s5 inside s3, which ends after s4
        ("c", t, t + h),                # s6 another person, at the same time
    ])
    found = timebase.overlapping_spans(spans, group="who", start="start", end="end")
    assert found.values.tolist() == [["a", "s1", "s2"], ["b", "s3", "s4"], ["b", "s3", "s5"]]


def test_no_overlap_and_a_missing_time_give_no_pair():
    t = pd.Timestamp("2026-03-01")
    spans = _spans([("a", t, t + pd.Timedelta(hours=1)), ("a", pd.NaT, pd.NaT),
                    ("a", t + pd.Timedelta(hours=2), pd.NaT)])
    found = timebase.overlapping_spans(spans, group="who", start="start", end="end")
    assert found.empty and list(found.columns) == ["who", *timebase.OVERLAP_COLUMNS]


# --- check_naive_times ---------------------------------------------------------


@pytest.mark.parametrize(
    "times",
    [
        pd.Series(pd.date_range("2025-02-03", periods=3, freq="min")),
        pd.date_range("2025-02-03", periods=3, freq="min"),
        pd.date_range("2025-02-03", periods=3, freq="min").to_numpy(),
        list(pd.date_range("2025-02-03", periods=3, freq="min")),
        np.array([None, pd.Timestamp("2025-02-03")], dtype=object),
        np.array([], dtype=object),
        np.arange(3.0),
        ["2025-02-03T08:00:00", None],
        pd.Series(["2025-02-03 08:00"], dtype="string"),
        ["not a time"],
        pd.Series(pd.date_range("2025-02-03", periods=2, freq="min")).astype("timestamp[ns][pyarrow]"),
    ],
)
def test_check_naive_times_accepts_times_without_a_zone(times):
    timebase.check_naive_times(times, name="time")


@pytest.mark.parametrize(
    "times",
    [
        pd.Series(pd.date_range("2025-02-03", periods=3, freq="min", tz="Europe/London")),
        pd.date_range("2025-02-03", periods=3, freq="min", tz="UTC"),
        list(pd.date_range("2025-02-03", periods=3, freq="min", tz="Europe/Rome")),
        np.array([pd.NaT, pd.Timestamp("2025-02-03", tz="UTC")], dtype=object),
        pd.Series(pd.date_range("2025-02-03", periods=2, freq="min", tz="UTC")).astype(
            "timestamp[ns, tz=UTC][pyarrow]"
        ),
        [None, "2025-02-03T08:00:00+01:00"],
        pd.Series(["2025-02-03T08:00:00Z"], dtype="string"),
    ],
)
def test_check_naive_times_refuses_a_zone_and_names_it(times):
    with pytest.raises(ValueError, match=r"the 'timestamp' column: the times carry a time zone \(.+\)"):
        timebase.check_naive_times(times, name="the 'timestamp' column")
