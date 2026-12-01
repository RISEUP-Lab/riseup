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

from datetime import datetime, timedelta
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
    "infer_sampling_rate",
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
        Longest interval still counted as continuous, in seconds. ``None``
        (the default) means :data:`BREAK_TOLERANCE_INTERVALS` sampling
        intervals -- any genuine discontinuity. A larger value bridges short
        holes.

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
            The tolerance actually applied, resolved from ``fs`` when the
            caller passed ``None`` -- so a QC record can state it.

    Raises
    ------
    ValueError
        If ``fs`` is not positive, or ``max_gap_s`` is given and not positive.

    Notes
    -----
    Fewer than two samples has no interval in it, so it reports no break
    rather than raising: a stream one deployment barely carried is ordinary,
    and the caller's own coverage rules decide what to do with it.
    """
    if not fs > 0:
        raise ValueError(f"fs must be positive, got {fs!r}")
    if max_gap_s is not None and not max_gap_s > 0:
        raise ValueError(f"max_gap_s must be positive when given, got {max_gap_s!r}")

    tolerance_s = BREAK_TOLERANCE_INTERVALS / float(fs) if max_gap_s is None else float(max_gap_s)
    stamps = np.asarray(time, dtype="datetime64[ns]").astype("int64")
    if stamps.size < 2:
        return {
            "index": np.zeros(0, dtype=int),
            "gap_s": np.zeros(0, dtype=float),
            "max_gap_s": tolerance_s,
        }
    gaps_s = np.diff(stamps) / NS_PER_S
    index = np.flatnonzero(gaps_s > tolerance_s)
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
    (``tables/daily.session_edge_days``), and a night whose detection window
    runs past an edge is flagged ``TRUNCATED_DAY_WINDOW``
    (``sensors/accelerometer/sleep_episodes``).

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
