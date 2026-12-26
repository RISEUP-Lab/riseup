"""Local-clock calendar facts: DST transitions, real day lengths. Generic across datasets.

The rest of this package is deliberately **naive local time** (``schema.py``'s
``timestamp`` convention): a wrist device records the wall clock its wearer
lives by, and circadian phase is a statement about that wall clock, not about
UTC. That convention is right, but it is not self-describing -- a naive
timestamp cannot tell you that a particular local calendar day was 23 or 25
hours long.

This module supplies exactly that missing fact, and nothing else. Given a
recording's IANA timezone name (``RecordingTimezone`` in the source's own
metadata, surfaced by its adapter) it reports, per local calendar date, the day's
true length in hours and whether a DST transition occurred inside it.
Consumers (currently ``windowing/classical.py``) decide what to do with that;
this module decides nothing.

Why this exists as its own module rather than inside ``windowing/classical.py``
--------------------------------------------------------------------------
It is a property of the *time axis*, not of the window sweep -- the same
facts are needed by any future consumer that buckets by local day
(``sensors/accelerometer/sleep_episodes.py``'s nights, for one). Keeping it
here means the calendar logic is written and tested once.

**AoU cannot use it, and that is by construction**. Its cohort spans several US timezones and every participant's
follow-up crosses at least one transition a year, so the facts would matter --
but the CDR records no per-participant zone, and the one-zone-per-recording
assumption below has nothing to be given. ``windowing/classical.py`` runs
with ``timezone=None`` on AoU and says so in its QC table.

Single-timezone assumption
--------------------------
**One timezone per recording.** A participant who flies between zones
mid-recording is not modelled: the whole recording is interpreted against the
one zone its cast declares. This is a real limitation, stated here and
surfaced in ``sensors_extraction.extract_epochs``'s provenance rather than left
implicit. Detecting a mid-recording zone change from accelerometry alone is
not something this package attempts.

How a transition is detected
----------------------------
By comparing the UTC offset at local midnight against the UTC offset at the
*next* local midnight. The difference between those two instants is the local
calendar day's real length; when it is not 24 hours, a transition happened
inside that day.

This is deliberately not "look up the transition instant", because the
quantity actually wanted downstream is the day's length, and because probing
midnight sidesteps the nonexistent/ambiguous-local-time trap that catches
naive implementations: during a spring-forward gap a local time simply does
not exist, and during a fall-back overlap it exists twice. ``zoneinfo``
resolves both deterministically (``fold=0`` semantics) rather than raising,
so the midnight probe returns a usable offset even in the handful of zones
that transition *at* midnight -- verified against ``America/Santiago``, which
does exactly that, and which this module correctly reports as a 23-hour day.

Backend
-------
``zoneinfo`` from the standard library (PEP 615), which reads the system IANA
database -- no third-party timezone dependency, and no bundled copy of the
tz data to go stale. ``ZoneInfoNotFoundError`` is surfaced rather than
swallowed: an unrecognised zone name is a cast defect, not a reason to
silently skip the check.

The time-axis helpers at the end of the module (``to_unix_seconds``,
``infer_sampling_rate``, ``align_to_grid``) are its other half: axis arithmetic
shared by the raw-sensor adapters and pipelines, kept beside the calendar facts
because both are properties of the time axis rather than of any one stage.
"""

import math
from datetime import datetime, timedelta
from decimal import ROUND_CEILING, Decimal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
import pandas as pd

from riseup.preprocessing import rawsignal

#: Length, in hours, of a local calendar day with no DST transition in it.
STANDARD_DAY_HOURS = 24.0

#: Nanoseconds in a second -- the integer every reconstructed axis is built from.
NS_PER_S: int = 1_000_000_000

DAY_CALENDAR_COLUMNS: list[str] = ["date", "day_length_hours", "is_dst_transition_day"]
DAY_CALENDAR_DTYPES: dict[str, str] = {
    "date": "datetime64[ns]",
    "day_length_hours": "float64",
    "is_dst_transition_day": "bool",
}

__all__ = [
    "STANDARD_DAY_HOURS",
    "DAY_CALENDAR_COLUMNS",
    "DAY_CALENDAR_DTYPES",
    "day_length_hours",
    "build_day_calendar",
    "validate_timezone",
    "NS_PER_S",
    "to_unix_seconds",
    "check_naive_times",
    "infer_sampling_rate",
    "check_max_gap_s",
    "GAP_TOLERANCE_MARGIN",
    "shortest_max_gap_s",
    "find_breaks",
    "SESSION_SPAN_COLUMNS",
    "session_spans",
    "align_to_grid",
]


def to_unix_seconds(time) -> np.ndarray:
    """A naive-local ``datetime64[ns]`` axis as float seconds, for ``skdh``.

    ``skdh`` wants ``time`` as unix seconds; this package's raw signal table is
    naive local (``rawsignal.TIME_COLUMN``). The conversion is
    ``int64 nanoseconds / 1e9`` -- exact enough for every ``skdh`` stage, which
    only ever uses the *spacing* of the axis, never its absolute value. One
    definition, which ``calibration.py``, ``nonwear.py`` and ``sleep_window.py``
    all call: a conversion that decides what ``skdh`` sees must not be able to
    drift between the stages that call it.

    Parameters
    ----------
    time : array-like of datetime64
        Naive local timestamps.

    Returns
    -------
    numpy.ndarray
        ``(N,)`` float64 seconds since the epoch.
    """
    return np.asarray(time, dtype="datetime64[ns]").astype("int64") / 1e9


def check_naive_times(times, *, name: str) -> None:
    """Refuse times that carry a time zone, before any work is done with them.

    The canonical tables, and the raw signal a pipeline reads, hold local clock
    times without a zone, and a calendar day is read from them. A zone-aware
    time would be converted to UTC or compared on another clock without a word,
    moving samples and epochs to another day, so it is refused instead. The one
    definition of the rule: every function that takes times and cannot use a
    zone calls it first.

    Parameters
    ----------
    times : pandas.Series, pandas.DatetimeIndex, numpy.ndarray or list
        The times to check. A ``datetime64`` array or column has no zone by
        construction; a zone-aware pandas column or index (NumPy-backed or
        Arrow-backed), an array or list of zone-aware ``Timestamp`` objects,
        or text with a UTC offset (``"2025-02-03T08:00:00+01:00"``), has one.
        Only the first value that is not missing is read from an array of
        objects or of text. Values that are not times pass.
    name : str
        What the times are, as the message should name them, such as
        ``"time"`` or ``"the 'timestamp' column"``.

    Raises
    ------
    ValueError
        If the times carry a time zone. The message names it and says how to
        drop it.
    """
    dtype = getattr(times, "dtype", None)
    zone = None
    if isinstance(dtype, pd.DatetimeTZDtype):
        zone = dtype.tz
    elif isinstance(dtype, pd.ArrowDtype):
        zone = getattr(dtype.pyarrow_dtype, "tz", None)
    elif dtype is None or dtype == object or isinstance(dtype, pd.StringDtype):
        values = np.asarray(times, dtype=object).ravel()
        first = next((value for value in values if value is not None and not pd.isna(value)), None)
        if isinstance(first, str):
            try:
                first = pd.Timestamp(first)
            except (ValueError, TypeError):
                return
        zone = getattr(first, "tzinfo", None)
    if zone is not None:
        raise ValueError(
            f"{name}: the times carry a time zone ({zone}), and RISE UP reads local clock times "
            "without one. Convert them to the local time of the recording and drop the zone first, "
            "for example with .dt.tz_convert(<zone>).dt.tz_localize(None) on a pandas column"
        )


def infer_sampling_rate(time, *, label: str = "") -> float:
    """Sampling rate in Hz from the median interval of a time axis.

    Exact for a reconstructed axis (E4's is built from an integer nanosecond
    step) and robust to a recorded one: the median rather than the mean, so a
    single gap does not drag the estimate. One definition here rather than the
    two the EDA and BVP pipelines each carried.

    Parameters
    ----------
    time : array-like of datetime64
        Naive local timestamps, at least two of them.
    label : str, optional
        Names the recording in the error message.

    Returns
    -------
    float
        Hz.

    Raises
    ------
    ValueError
        With fewer than two samples, or if the axis does not increase.
    """
    stamps = np.asarray(time, dtype="datetime64[ns]").astype("int64")
    if stamps.size < 2:
        raise ValueError(
            f"{label}: cannot infer a sampling rate from {stamps.size} sample(s); "
            "pass fs= explicitly"
        )
    step_ns = float(np.median(np.diff(stamps)))
    if step_ns <= 0:
        raise ValueError(f"{label}: timestamps are not increasing; cannot infer a rate")
    return 1e9 / step_ns


#: Multiple of the sampling interval a gap must exceed before
#: :func:`find_breaks` calls it a break. A reconstructed axis is exact, and a
#: recorded one wanders by a few per cent, so 1.5 separates "the next sample"
#: from "no next sample" without ever splitting on jitter.
BREAK_TOLERANCE_INTERVALS: float = 1.5

#: How far past a gap tolerance given in seconds (``max_gap_s``) an interval may
#: run and still count as continuous, as a share of the tolerance: a gap is a
#: break only beyond ``max_gap_s * (1 + GAP_TOLERANCE_MARGIN)``
#: (:func:`find_breaks`). A device's clock runs a little slow or fast, so the
#: samples of a block at a nominal 1 Hz (the rate the device was set to record
#: at) may lie a little more than 1 s apart: the EmbracePlus adapter places each
#: block on its own measured rate (``datasets/eplus/adapt``), and the slowest
#: block measured on EmbracePlus recordings ran 0.485 % slow, its intervals
#: 0.488 % longer than nominal. Without a margin, a tolerance of one nominal
#: interval (1 s at 1 Hz) would be refused for a session measured a hair under
#: its nominal rate, or cut such a block at every interval. 0.005 is the
#: smallest round value above that measured drift. The margin is for the drift
#: alone: at a rate the device records at, as a command checks it before any
#: recording is read, a tolerance must reach the plain interval
#: (:func:`check_max_gap_s` with ``declared=True``), so that none of the margin
#: is spent on a tolerance set below it. The default tolerance,
#: :data:`BREAK_TOLERANCE_INTERVALS` intervals at the measured rate, needs none
#: and takes none, so a build at the default is unchanged by it.
GAP_TOLERANCE_MARGIN: float = 0.005


def _applied_ns(max_gap_s: float) -> float:
    """A given tolerance as :func:`find_breaks` applies it, in nanoseconds, the unit of the time axis.

    The one expression of the margin (:data:`GAP_TOLERANCE_MARGIN`): what
    :func:`find_breaks` compares each interval with, and what
    :func:`shortest_max_gap_s`, and so :func:`check_max_gap_s`, holds against
    the interval between two samples.
    """
    return float(max_gap_s) * (1.0 + GAP_TOLERANCE_MARGIN) * NS_PER_S


def _interval_ns(fs: float) -> int:
    """The longest interval between consecutive samples of an axis placed on ``fs`` Hz, in whole nanoseconds.

    The axis holds whole nanoseconds, so a stream placed on ``fs`` lies
    ``NS_PER_S / fs`` apart rounded to the nanosecond, at most that rounded
    up. The quotient is first rounded to a thousandth of a nanosecond, so the
    noise of floating point division cannot push an axis whose interval is a
    whole number of nanoseconds up by one.
    """
    return math.ceil(round(NS_PER_S / float(fs), 3))


def shortest_max_gap_s(fs: float) -> float:
    """The shortest gap tolerance :func:`check_max_gap_s` accepts at a rate ``fs`` measured from the samples, in seconds.

    One sampling interval, ``1 / fs``, divided by ``1 + GAP_TOLERANCE_MARGIN``:
    the tolerance with its margin added (:data:`GAP_TOLERANCE_MARGIN`), as
    :func:`find_breaks` applies it, still reaches the interval between two
    consecutive samples, so a stream at ``fs`` is cut at none of them. Worked
    out in nanoseconds, the unit :func:`find_breaks` compares in, and raised by
    the last bit floating point may have taken off, so that the value returned
    is itself accepted.

    Examples
    --------
    >>> round(shortest_max_gap_s(1.0), 6), round(shortest_max_gap_s(4.0), 6)
    (0.995025, 0.248756)
    """
    interval_ns = _interval_ns(fs)
    shortest = interval_ns / ((1.0 + GAP_TOLERANCE_MARGIN) * NS_PER_S)
    while _applied_ns(shortest) < interval_ns:
        shortest = math.nextafter(shortest, math.inf)
    return shortest


def _rounded_up(value: float) -> str:
    """``value`` at six significant digits, rounded up, so a refusal never names a value it would refuse."""
    exact = Decimal(value)
    shown = exact.quantize(Decimal(1).scaleb(exact.adjusted() - 5), rounding=ROUND_CEILING)
    return format(shown.normalize(), "f")


def check_max_gap_s(max_gap_s: float | None, *, fs: float | None = None, declared: bool = False) -> None:
    """Refuse a gap tolerance that :func:`find_breaks` cannot apply.

    The one definition of the rule, which :func:`find_breaks` calls first and a
    step taking the tolerance as a setting calls before its work, with ``fs``
    once the sampling rate is known. Consecutive samples lie one sampling
    interval, ``1 / fs``, apart; a tolerance that, as :func:`find_breaks`
    applies it, falls short of that would make every interval a break, so
    nothing would be continuous and a pipeline cutting at the breaks would have
    nothing left to process.

    Two rates, two floors. At a rate measured from the samples (the default),
    the tolerance is held with its margin (:data:`GAP_TOLERANCE_MARGIN`), as
    :func:`find_breaks` applies it: at least :func:`shortest_max_gap_s`, so a
    tolerance of one nominal interval passes at a rate measured a little below
    the nominal one (1 s at 0.99999 Hz, say). At a rate the device records at
    (``declared=True``: a command checking every rate the device's adapter lists
    before any recording is read), it must reach the plain interval, ``1 / fs``:
    the margin is for the drift of a clock running slow, and a tolerance set
    below that interval would spend it, so a block a little slow, still within
    the margin, would be cut at every interval.

    Parameters
    ----------
    max_gap_s : float or None
        The tolerance in seconds. ``None``, :func:`find_breaks`' default of
        :data:`BREAK_TOLERANCE_INTERVALS` sampling intervals, passes.
    fs : float, optional
        The sampling rate in Hz, positive. Without it only the sign of
        ``max_gap_s`` is checked.
    declared : bool, default False
        Whether ``fs`` is a rate the device records at, as its adapter lists
        it, rather than one measured from the samples' times.

    Raises
    ------
    ValueError
        If ``max_gap_s`` is not positive (``NaN`` included); if ``fs`` is given
        and ``max_gap_s`` is below :func:`shortest_max_gap_s` of it, or, with
        ``declared``, below ``1 / fs``. The value the message names as the
        shortest is rounded up, so it is accepted.

    Examples
    --------
    >>> check_max_gap_s(1.0, fs=0.99999)
    >>> check_max_gap_s(0.99, fs=1.0)
    Traceback (most recent call last):
    ...
    ValueError: max_gap_s must be at least 0.995025 s at 1 Hz, got 0.99: with the 0.5 % added for a device's clock running slow, a shorter tolerance is less than one sampling interval, 1/fs = 1 s, and makes every interval between two samples a hole
    >>> check_max_gap_s(0.999, fs=1.0, declared=True)
    Traceback (most recent call last):
    ...
    ValueError: max_gap_s must be at least one sampling interval, 1/fs = 1 s at 1 Hz, got 0.999: a shorter tolerance makes every interval between two samples a hole, at that rate or a little below it
    """
    if max_gap_s is None:
        return
    if not max_gap_s > 0:
        raise ValueError(f"max_gap_s must be positive when given, got {max_gap_s!r}")
    if fs is None:
        return
    if declared:
        if max_gap_s < 1.0 / fs:
            raise ValueError(
                f"max_gap_s must be at least one sampling interval, 1/fs = "
                f"{_rounded_up(1.0 / fs)} s at {fs:g} Hz, got {max_gap_s!r}: a shorter tolerance makes every interval "
                "between two samples a hole, at that rate or a little below it"
            )
    elif max_gap_s < shortest_max_gap_s(fs):
        raise ValueError(
            f"max_gap_s must be at least {_rounded_up(shortest_max_gap_s(fs))} s at {fs:g} Hz, got {max_gap_s!r}: "
            f"with the {GAP_TOLERANCE_MARGIN * 100:g} % added for a device's clock running slow, a shorter tolerance "
            f"is less than one sampling interval, 1/fs = {1.0 / fs:g} s, and makes every interval between two samples "
            "a hole"
        )


def find_breaks(time, *, fs: float, max_gap_s: float | None = None) -> dict:
    """Where a time axis stops being continuous.

    A pipeline that indexes by sample position treats its input as one
    uninterrupted series. That is true of an axis built from a single
    ``(start, n, rate)`` triple -- the E4's, and every Axivity session's -- and
    false of one concatenated from many blocks, as the EmbracePlus adapter
    builds (``datasets/eplus/adapt._stream_blocks``), where a hole of up to
    ``materialize``'s ``gap_hours`` can sit inside one deployment. Filtering
    across such a hole manufactures a step response out of nothing recorded,
    so the consumer needs to be told where the holes are.

    One definition here rather than one per pipeline, beside
    :func:`infer_sampling_rate` and :func:`align_to_grid`: this is a property
    of the time axis, and ``sensors/eda/`` and ``sensors/bvp/`` both report it.

    Parameters
    ----------
    time : array-like of datetime64
        Naive local timestamps, one per sample, non-decreasing.
    fs : float
        Sampling rate in Hz. Sets the default tolerance and must be positive.
    max_gap_s : float, optional
        Longest interval still counted as continuous, in seconds, applied with
        :data:`GAP_TOLERANCE_MARGIN` to spare: a break is a gap longer than
        ``max_gap_s * (1 + GAP_TOLERANCE_MARGIN)``, so a tolerance of one
        nominal interval holds a block whose clock runs a little slow. ``None``
        (the default) means :data:`BREAK_TOLERANCE_INTERVALS` sampling
        intervals, with no margin -- any genuine discontinuity. A larger value
        bridges short holes. At least :func:`shortest_max_gap_s` of ``fs``
        (:func:`check_max_gap_s`, ``fs`` taken as measured).

    Returns
    -------
    dict
        ``index``
            ``int`` array of sample positions **after** which the axis is
            discontinuous: a break between ``time[i]`` and ``time[i + 1]`` is
            reported as ``i``.
        ``gap_s``
            ``float`` array, each break's duration in seconds, aligned to
            ``index``.
        ``max_gap_s``
            The tolerance as given, or resolved from ``fs`` when the caller
            passed ``None`` -- so a quality record states the setting it was made
            with. A given one is applied with :data:`GAP_TOLERANCE_MARGIN`,
            a constant of the rule, which the value leaves out.

    Raises
    ------
    ValueError
        If ``fs`` is not positive and finite; if ``max_gap_s`` is given and
        not positive, or below :func:`shortest_max_gap_s` of ``fs``, where
        every interval between two samples would be a break.

    Notes
    -----
    Fewer than two samples has no interval in it, so it reports no break
    rather than raising: a stream one deployment barely carried is ordinary,
    and the caller's own coverage rules decide what to do with it.
    """
    if not (fs > 0 and np.isfinite(fs)):
        raise ValueError(f"fs must be positive and finite, got {fs!r}")
    check_max_gap_s(max_gap_s, fs=fs)

    tolerance_s = BREAK_TOLERANCE_INTERVALS / float(fs) if max_gap_s is None else float(max_gap_s)
    stamps = np.asarray(time, dtype="datetime64[ns]").astype("int64")
    if stamps.size < 2:
        return {
            "index": np.zeros(0, dtype=int),
            "gap_s": np.zeros(0, dtype=float),
            "max_gap_s": tolerance_s,
        }
    gaps_ns = np.diff(stamps)
    gaps_s = gaps_ns / NS_PER_S
    if max_gap_s is None:
        # The default, already 1.5 intervals at the measured rate, takes no margin, so a build at the default is
        # unchanged by it.
        index = np.flatnonzero(gaps_s > tolerance_s)
    else:
        # A given tolerance takes the margin (_applied_ns, the expression check_max_gap_s holds it to), compared in
        # the axis's own unit.
        index = np.flatnonzero(gaps_ns > _applied_ns(tolerance_s))
    return {
        "index": index.astype(int),
        "gap_s": gaps_s[index].astype(float),
        "max_gap_s": tolerance_s,
    }


#: :func:`session_spans`' columns.
SESSION_SPAN_COLUMNS: list[str] = [rawsignal.SESSION_COLUMN, "span_first", "span_last"]


def session_spans(epochs: pd.DataFrame, epoch_length_s: int) -> pd.DataFrame:
    """Per session, the extent of the continuous recording it belongs to.

    The one definition of **where a participant's epoch recording starts and
    stops**, for the rules that treat an edge of the recording specially: the
    ``daily`` table drops a partial day at an edge
    (``tables/daily.session_edge_days``), and a night's valid hours are counted
    within the edges, its sleep flagged when it runs up to one
    (``TOO_FEW_VALID_HOURS`` and ``SLEEP_AT_RECORDING_EDGE``,
    ``sensors/accelerometer/sleep_episodes``).

    An edge is where a **session** stops, not only where the participant's
    whole recording does. A deployment weeks before the next one ends
    mid-day exactly as the last one does, and measuring against the
    participant's first and last epoch let the gap between two deployments
    read as recorded time. Sessions that **abut** -- the next starts within
    one epoch of the previous one's last epoch -- are one continuous recording,
    so a device swapped mid-day leaves no edge.

    Sessions, not gaps in ``timestamp``, decide it. Within a session the
    accelerometer pipeline gap-fills its epochs, so a hole there is not an
    edge; a vendor path's epoch table is sparse by design (an unreported
    hour has no row) and carries no ``session_id``, so it is one span, which
    is exactly the whole-recording reading it has always had.

    Parameters
    ----------
    epochs : pd.DataFrame
        One participant's epoch table: ``timestamp``, and ``session_id`` when
        the dataset has sessions. ``<NA>`` (or no column) is one unnamed
        session -- the reading ``sensors_extraction`` and
        ``windowing/segments.find_coverage_blocks`` give it.
    epoch_length_s : int
        The table's epoch length. Sets the abutment tolerance.

    Returns
    -------
    pd.DataFrame
        :data:`SESSION_SPAN_COLUMNS`, one row per session, sorted by
        ``span_first``: the first and last **epoch timestamp** of the run of
        abutting sessions the session belongs to. Empty for an empty table.
    """
    session = rawsignal.SESSION_COLUMN
    ids = (
        epochs[session].astype("string")
        if session in epochs.columns
        else pd.Series(pd.NA, index=epochs.index, dtype="string")
    )
    frame = pd.DataFrame(
        {session: ids, "timestamp": pd.to_datetime(epochs["timestamp"]).astype("datetime64[ns]")}
    )
    empty = pd.DataFrame(
        {
            session: pd.Series(dtype="string"),
            "span_first": pd.Series(dtype="datetime64[ns]"),
            "span_last": pd.Series(dtype="datetime64[ns]"),
        }
    )
    if frame.empty:
        return empty

    # `factorize`, not `groupby(dropna=False)`: on an all-<NA> nullable string
    # column the latter raises inside pandas, and <NA> must be ONE group here --
    # the same reason `sensors_extraction.extract_epochs` groups this way.
    codes, labels = pd.factorize(frame[session], use_na_sentinel=False)
    grouped = frame["timestamp"].groupby(codes)
    per_session = (
        pd.DataFrame(
            {
                session: pd.array(list(labels), dtype="string"),
                "first": grouped.min().to_numpy(),
                "last": grouped.max().to_numpy(),
            }
        )
        .sort_values("first", kind="stable")
        .reset_index(drop=True)
    )
    tolerance = pd.Timedelta(int(epoch_length_s), "s")
    # A new run starts wherever this session begins more than one epoch after
    # everything before it has ended -- the running maximum, so a short
    # session nested inside a long one cannot close the run early.
    run_last = per_session["last"].cummax().shift(1)
    starts_run = run_last.isna() | (per_session["first"] > run_last + tolerance)
    run = starts_run.cumsum()
    per_session["span_first"] = per_session.groupby(run)["first"].transform("min")
    per_session["span_last"] = per_session.groupby(run)["last"].transform("max")
    per_session[session] = per_session[session].astype("string")
    return per_session[SESSION_SPAN_COLUMNS].reset_index(drop=True)


#: :func:`overlapping_spans`' columns besides the group's.
OVERLAP_COLUMNS: list[str] = ["earlier", "later"]


def overlapping_spans(spans: pd.DataFrame, *, group: str, start: str, end: str) -> pd.DataFrame:
    """The spans of one group that overlap in time, by any amount, in pairs. **Pure.**

    Two spans overlap when one starts before the other ends; spans that only
    touch (one ends as the next begins) do not. A span missing either time is
    left out. The rule of the EmbracePlus pathway's recordings
    (``datasets/eplus/sessions.overlapping_sessions``), stated here without its
    frame, for any adapter's sessions.

    Parameters
    ----------
    spans : pandas.DataFrame
        One row per span: ``group`` (the participant, say), and its ``start``
        and ``end`` times, comparable within a group.
    group, start, end : str
        The columns.

    Returns
    -------
    pandas.DataFrame
        ``group`` and :data:`OVERLAP_COLUMNS`, one row per span that starts
        before an earlier-starting span of its group has ended: ``later`` its
        index label in ``spans``, ``earlier`` the label of the span it starts
        inside (of those started before it, the one ending last). Ordered by
        group and start; empty when nothing overlaps.
    """
    ordered = spans.dropna(subset=[start, end]).sort_values([group, start, end], kind="stable")
    pairs = []
    for key, members in ordered.groupby(group, sort=False):
        latest = None  # (label, end) of the span ending last so far
        for label, began, ended in zip(members.index, members[start], members[end]):
            if latest is not None and began < latest[1]:
                pairs.append((key, latest[0], label))
            if latest is None or ended > latest[1]:
                latest = (label, ended)
    return pd.DataFrame(pairs, columns=[group, *OVERLAP_COLUMNS])


def day_length_hours(date, timezone: str) -> float:
    """True length, in hours, of one local calendar day in ``timezone``.

    Parameters
    ----------
    date : datetime-like
        A local calendar date. Any time-of-day component is ignored -- only
        the date matters.
    timezone : str
        IANA timezone name, e.g. ``"Europe/London"`` (the recording's
        declared ``RecordingTimezone``).

    Returns
    -------
    float
        ``24.0`` on an ordinary day; ``23.0``/``25.0`` on the usual
        one-hour spring-forward/fall-back days; other values for the zones
        that use a non-hourly shift (e.g. ``Australia/Lord_Howe``'s
        half-hour transition gives ``23.5``).

    Raises
    ------
    zoneinfo.ZoneInfoNotFoundError
        If ``timezone`` is not in the system IANA database. Deliberately not
        caught -- an unknown zone name means the source metadata is wrong, and silently
        treating every day as 24 hours would hide that.

    Examples
    --------
    >>> day_length_hours("2026-03-29", "Europe/London")
    23.0
    >>> day_length_hours("2026-07-08", "Europe/London")
    24.0
    """
    tz = ZoneInfo(timezone)
    stamp = pd.Timestamp(date)

    start = datetime(stamp.year, stamp.month, stamp.day, tzinfo=tz)
    next_date = stamp.normalize() + pd.Timedelta(1, "D")
    end = datetime(next_date.year, next_date.month, next_date.day, tzinfo=tz)

    # Both endpoints carry a real UTC offset, so subtracting them measures
    # elapsed physical time between two local midnights -- which is the day's
    # length whether or not a transition sat between them.
    elapsed: timedelta = end.astimezone(ZoneInfo("UTC")) - start.astimezone(ZoneInfo("UTC"))
    return elapsed.total_seconds() / 3600.0


def build_day_calendar(dates, timezone: str | None) -> pd.DataFrame:
    """Per-date day length and DST-transition flag for a run of local dates.

    Parameters
    ----------
    dates : pandas.DatetimeIndex or array-like of datetime64
        Local calendar dates, normally ``tables.daily.complete_day_range``'s
        ``dates`` -- one entry per complete calendar day in the recording.
    timezone : str or None
        IANA timezone name for the recording (single-timezone assumption --
        see this module's docstring). ``None`` means the recording declares
        no timezone, in which case the check cannot be run: every day is
        reported as ``day_length_hours=NaN``, ``is_dst_transition_day=False``.
        That is "not checked", not "checked and clean" -- the caller is
        responsible for reporting the distinction, and
        ``windowing.classical.sweep_windows`` does so via the window QC table's
        own nullable ``timezone`` column.

    Returns
    -------
    pd.DataFrame
        One row per input date, in input order, with columns
        ``date``/``day_length_hours``/``is_dst_transition_day``
        (:data:`DAY_CALENDAR_COLUMNS`). Empty (0 rows, correctly typed) for
        an empty ``dates``.

    Raises
    ------
    zoneinfo.ZoneInfoNotFoundError
        Propagated from :func:`day_length_hours` for an unrecognised
        ``timezone``.
    """
    index = pd.DatetimeIndex(dates)

    if len(index) == 0:
        return pd.DataFrame(columns=DAY_CALENDAR_COLUMNS).astype(DAY_CALENDAR_DTYPES)

    if timezone is None:
        frame = pd.DataFrame(
            {
                "date": index,
                "day_length_hours": float("nan"),
                "is_dst_transition_day": False,
            }
        )
        return frame.astype(DAY_CALENDAR_DTYPES)

    lengths = [day_length_hours(d, timezone) for d in index]
    frame = pd.DataFrame(
        {
            "date": index,
            "day_length_hours": lengths,
            "is_dst_transition_day": [length != STANDARD_DAY_HOURS for length in lengths],
        }
    )
    return frame.astype(DAY_CALENDAR_DTYPES)


def validate_timezone(timezone: str | None) -> str | None:
    """Return ``timezone`` unchanged if the IANA database knows it.

    A cheap fail-fast for callers that receive a timezone long before they
    use it (``sensors_extraction.extract_epochs`` reads it off the adapter's metadata;
    only ``windowing.classical.sweep_windows``, potentially a separate run away,
    actually needs it). Raising at read time points at the recording; raising
    at sweep time points at nothing in particular.

    Parameters
    ----------
    timezone : str or None
        IANA timezone name, or ``None`` (passed through unchanged).

    Returns
    -------
    str or None
        The input, unchanged.

    Raises
    ------
    zoneinfo.ZoneInfoNotFoundError
        If ``timezone`` is a string the system IANA database doesn't know.
    """
    if timezone is None:
        return None
    try:
        ZoneInfo(timezone)
    except ZoneInfoNotFoundError as exc:
        raise ZoneInfoNotFoundError(
            f"RecordingTimezone {timezone!r} is not an IANA timezone name known to this "
            "system -- check the recording's own metadata (on the Axivity pathway, the "
            "session's meta.json in sourcedata/). Expected e.g. 'Europe/London', 'America/New_York'."
        ) from exc
    return timezone


def align_to_grid(source_time, values, target_time) -> tuple[np.ndarray, dict]:
    """Place a slower stream onto another stream's axis by nearest-sample hold.

    **A hold, never an interpolation.** Linear interpolation would manufacture
    readings the device never took; a hold only ever repeats one it did. Skin
    temperature is slowly varying, so a hold is also the physically reasonable
    reconstruction: E4's 4 Hz onto 32 Hz holds each real sample across at most
    8 ticks, EmbracePlus's 1 Hz onto 64 Hz across at most 64.

    Targets outside the source's span are **clamped** to its first or last
    value rather than left null. Nulls would be worse than useless here: they
    propagate into calibration's temperature term, and ``qc.flag_out_of_range``
    scores a NaN as *in* range, so a half-missing channel would read as
    perfectly clean -- the "absence looks like data" failure. The clamp is
    bounded and counted instead, so it is visible.

    One definition here rather than one per Empatica adapter: it began in
    ``datasets/e4/adapt.py``, which re-exports it, and the EmbracePlus adapter
    holds its temperature onto the accelerometer axis by the same rule.

    Parameters
    ----------
    source_time : numpy.ndarray
        The slower stream's own ``datetime64[ns]`` axis.
    values : numpy.ndarray
        Its samples, same length.
    target_time : numpy.ndarray
        The axis to land on, ``datetime64[ns]``.

    Returns
    -------
    tuple of (numpy.ndarray, dict)
        The resampled values, and a provenance dict recording ``method``,
        ``n_source``, ``n_target``, ``native_hz``, ``target_hz``,
        ``n_clamped_head``, ``n_clamped_tail`` and ``max_hold_s`` (the longest
        gap between consecutive source samples, so a stream that dropped out
        mid-session shows up rather than being smoothly held across).

    Raises
    ------
    ValueError
        If the source stream is empty -- there is nothing to hold.
    """
    source_ns = np.asarray(source_time, dtype="datetime64[ns]").astype("int64")
    target_ns = np.asarray(target_time, dtype="datetime64[ns]").astype("int64")
    values = np.asarray(values)

    if source_ns.size == 0:
        raise ValueError("cannot align an empty source stream onto a grid")

    if source_ns.size == 1:
        chosen = np.zeros(target_ns.size, dtype="int64")
    else:
        right = np.searchsorted(source_ns, target_ns, side="left")
        right = np.clip(right, 1, source_ns.size - 1)
        left = right - 1
        # Ties (exactly between two samples) go to the earlier one, which is
        # the "hold" reading rather than a look-ahead.
        take_left = (target_ns - source_ns[left]) <= (source_ns[right] - target_ns)
        chosen = np.where(take_left, left, right)

    n_head = int((target_ns < source_ns[0]).sum())
    n_tail = int((target_ns > source_ns[-1]).sum())

    def _rate(axis: np.ndarray) -> float | None:
        if axis.size < 2:
            return None
        span_s = (axis[-1] - axis[0]) / NS_PER_S
        return float((axis.size - 1) / span_s) if span_s else None

    provenance = {
        "method": "nearest_hold",
        "n_source": int(source_ns.size),
        "n_target": int(target_ns.size),
        "native_hz": _rate(source_ns),
        "target_hz": _rate(target_ns),
        "n_clamped_head": n_head,
        "n_clamped_tail": n_tail,
        "max_hold_s": (
            float(np.max(np.diff(source_ns)) / NS_PER_S) if source_ns.size > 1 else None
        ),
    }
    return values[chosen], provenance
