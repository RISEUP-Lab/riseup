"""One participant's nights, from ``intervals``: a sleep diary and the per-night measures.

**A night is a row of ``intervals``**, and a night with no detected sleep
window has no row (canonical contract). So the diary distinguishes four
things a reader must not confuse:

- a **night with a sleep window**, drawn from ``sleep_onset`` to ``wake_time``
  and coloured by ``night_qc_pass``;
- a **recorded night with no sleep window** -- a day with epochs whose next
  day also has epochs, and no ``intervals`` row -- said in words;
- a **recorded day whose night was not recorded** -- a day with epochs, no
  ``intervals`` row, and no epochs the next day: the recording stops before
  the next morning, so there was no night to find a sleep window in. Said in
  different words, because "no sleep detected" would be a claim about a night
  nobody measured;
- **days not recorded**, laid out by the actigram's gap rule
  (:func:`riseup.viz.views.actigram.gap_row`, the one definition): "no device
  issued" between sessions on an episodic root, "no data" otherwise.

**The diary has a row for every recorded day, as the actigram has**, so a hole
in the recording is the same days, and the same number of them, on both.
Counted between night rows instead, the last recorded day of a session --
handed back in the morning, so no night follows it -- would fall into the
hole, and an absence would read one day longer here than on the actigram.

A night whose onset and wake the source did not report (a Fitbit log with no
times) keeps its row, says so, and still contributes its measures.

**The diary's clock runs noon to noon**, anchored on ``night_date``: the
accelerometer path's sleep windows all fall inside it, by construction of the
detector's day window. A vendor night can end after the next noon, so the axis
extends to the latest wake rather than clipping a night.

**Flag wording takes its numbers from the participant's quality record**
(``sleep_nights.bounds``), never from code: the bounds a night was checked
against are recorded once per recording, and a record that carries none (the
AoU record) gets wording with no number rather than a guessed one. A code this
module does not know is shown as it is.

**What is charted and what is only tabled**:

- ``sleep_latency`` is in the table only, on every root. It is zero on almost
  every Fitbit night and not usable as a measure there, and a
  trend one click away would read those zeros as "falls asleep instantly". A
  rule keyed on the cohort's name would break the stranger-root principle, so
  the rule is the same everywhere.
- The values recomputed from the epoch sleep stages (``TST_epoch`` and its
  siblings) are a second, independent source that sees non-wear inside the
  window. They are always in the table, and on the chart behind a switch.
"""

from __future__ import annotations

import dataclasses
import math
import typing as t

import numpy as np
import pandas as pd

from riseup.preprocessing import schema
from riseup.preprocessing.sensors.accelerometer import sleep_episodes
from riseup.preprocessing.windowing import segments
from riseup.viz.views import actigram as actigram_view
from riseup.viz.views import recording as recording_view

# --------------------------------------------------------------------------
# Flags, in words
# --------------------------------------------------------------------------

_Bounds = t.Mapping[str, t.Any]


def _hours(minutes: t.Any) -> str:
    return f"{float(minutes) / 60:g} h"


def _range(bounds: _Bounds, key: str, unit: str) -> str | None:
    value = bounds.get(key)
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return f"{value[0]:g}–{value[1]:g} {unit}"
    return None


#: Each night QC code in words, given the recording's recorded bounds (which
#: may be empty). Checked against ``sleep_episodes.NIGHT_QC_FLAGS``, the retired
#: codes older tables hold (``sleep_episodes.RETIRED_NIGHT_QC_FLAGS``) and the
#: canonical ``schema.MULTI_LOG_FLAG`` by a test, so a new code cannot reach a
#: reader unexplained.
FLAG_WORDS: dict[str, t.Callable[[_Bounds], str]] = {
    sleep_episodes.FLAG_EFFICIENCY_OUT_OF_RANGE: lambda b: (
        f"sleep efficiency outside {r}" if (r := _range(b, "sleep_efficiency_bounds", "%"))
        else "sleep efficiency outside the possible range"
    ),
    sleep_episodes.FLAG_TST_EXCEEDS_TSO: lambda b: "more sleep than the length of the sleep window",
    sleep_episodes.FLAG_TST_WASO_EXCEEDS_TSO: lambda b: (
        "sleep plus time awake longer than the sleep window"
    ),
    sleep_episodes.FLAG_NEGATIVE_WASO: lambda b: "negative time awake",
    sleep_episodes.FLAG_NEGATIVE_LATENCY: lambda b: "negative time to fall asleep",
    sleep_episodes.FLAG_TSO_TOO_SHORT: lambda b: (
        f"sleep window under {_hours(b['min_tso_duration_min'])}"
        if b.get("min_tso_duration_min") is not None
        else "sleep window shorter than the minimum"
    ),
    sleep_episodes.FLAG_TSO_TOO_LONG: lambda b: (
        f"sleep window over {_hours(b['max_tso_duration_min'])}"
        if b.get("max_tso_duration_min") is not None
        else "sleep window longer than the maximum"
    ),
    sleep_episodes.FLAG_LOW_COVERAGE: lambda b: (
        f"device worn for under {float(b['min_night_coverage_fraction']) * 100:g} % of the "
        "sleep window"
        if b.get("min_night_coverage_fraction") is not None
        else "device worn for too little of the sleep window"
    ),
    sleep_episodes.FLAG_TOO_FEW_VALID_HOURS: lambda b: (
        f"under {float(b['min_night_valid_hours']):g} valid hours in the night's noon-to-noon day"
        if b.get("min_night_valid_hours") is not None
        else "too few valid hours in the night's noon-to-noon day"
    ),
    sleep_episodes.FLAG_SLEEP_AT_RECORDING_EDGE: lambda b: (
        "sleep runs up to the start or the end of the recording"
    ),
    # Written by earlier versions only; tables built by them still hold it.
    sleep_episodes.FLAG_TRUNCATED_DAY_WINDOW: lambda b: "cut off at the edge of the recording",
    schema.MULTI_LOG_FLAG: lambda b: "the device logged this night twice; the longer log is kept",
}


def flag_words(code: str, bounds: _Bounds | None = None) -> str:
    """One night QC code in words; an unknown code as it is."""
    words = FLAG_WORDS.get(code)
    return words(bounds or {}) if words else code


def flags_in_words(flags: t.Any, bounds: _Bounds | None = None) -> str:
    """A ``night_qc_flags`` value in words, ``"passed"`` when nothing fired."""
    codes = [c for c in str("" if pd.isna(flags) else flags).split(",") if c]
    if not codes:
        return "passed"
    return "; ".join(flag_words(c, bounds) for c in codes)


# --------------------------------------------------------------------------
# Measures
# --------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Measure:
    """A per-night measure the chart may draw.

    ``column`` is the detector's (or vendor's) value; ``epoch_column`` the same
    quantity recomputed from the epoch sleep stages, where one exists.
    ``scale`` converts the stored unit to the one on the axis.
    """

    key: str
    column: str
    label: str
    epoch_column: str | None = None
    scale: float = 1.0


MEASURE_TST = "tst"
MEASURE_WASO = "waso"
MEASURE_EFFICIENCY = "efficiency"
MEASURE_PRV = "prv"

#: The measures, in the order they are offered and stacked.
MEASURES: tuple[Measure, ...] = (
    Measure(MEASURE_TST, "TST", "Total sleep time (h)", "TST_epoch", 1 / 60),
    Measure(MEASURE_WASO, "WASO", "Awake after falling asleep (min)", "WASO_epoch"),
    Measure(MEASURE_EFFICIENCY, "sleep_efficiency", "Sleep efficiency (%)", "sleep_efficiency_epoch"),
    Measure(MEASURE_PRV, "prv_rmssd_mean", "Pulse-rate variability during sleep (RMSSD, ms)"),
)
_MEASURE = {m.key: m for m in MEASURES}

#: Columns shown in the table only, never charted, on every root. See the
#: module docstring.
TABLE_ONLY: tuple[str, ...] = ("sleep_latency", "sleep_latency_epoch")

#: The table's columns in words, in order. Every ``intervals`` schema column
#: except the identifier; a test holds that. Columns a source adds beyond the
#: schema follow under their own names.
TABLE_COLUMNS: dict[str, str] = {
    "night_date": "Night of",
    "session_id": "Session",
    "sleep_onset": "Fell asleep",
    "wake_time": "Woke",
    "TST": "Total sleep (h:mm)",
    "WASO": "Awake after falling asleep (min)",
    "sleep_efficiency": "Sleep efficiency (%)",
    "sleep_latency": "Time to fall asleep (min, see note)",
    "midpoint": "Middle of the sleep window",
    "night_qc_pass": "Passed the night checks",
    "night_qc_flags": "Checks",
    "prv_rmssd_mean": "PRV: RMSSD (ms)",
    "prv_rmssd_sd": "PRV: RMSSD spread across the night's windows (ms)",
    "prv_sdnn_mean": "PRV: SDNN (ms)",
    "prv_sdnn_sd": "PRV: SDNN spread across the night's windows (ms)",
    "prv_n_windows_valid": "PRV: windows passing the pulse check",
    "prv_n_windows_total": "PRV: windows in the night",
    "prv_window_length_s": "PRV: window length (s)",
    "coverage_fraction": "Share of the window with sleep stages",
    "TST_epoch": "From the stages: total sleep (h:mm)",
    "WASO_epoch": "From the stages: awake after falling asleep (min)",
    "sleep_efficiency_epoch": "From the stages: sleep efficiency (%)",
    "sleep_latency_epoch": "From the stages: time to fall asleep (min)",
    "source": "Detected by",
}

#: Under the table: what the one caveated column means.
LATENCY_NOTE: str = (
    "Time to fall asleep is shown here but not charted. Some devices report it as zero on "
    "almost every night, so it is not a reliable measure on its own."
)

# --------------------------------------------------------------------------
# The view model
# --------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class NightRow:
    """A night with an ``intervals`` row.

    ``onset``/``wake`` are ``None`` where the source reported no times;
    ``passed`` is ``None`` where the row carries no verdict.
    """

    date: pd.Timestamp
    onset: pd.Timestamp | None
    wake: pd.Timestamp | None
    passed: bool | None
    words: str
    label_state: str | None


@dataclasses.dataclass(frozen=True)
class NoSleepRow:
    """A recorded night with no sleep window detected."""

    date: pd.Timestamp
    label_state: str | None


@dataclasses.dataclass(frozen=True)
class EndedRow:
    """A recorded day whose night was not: the recording stops before the next morning."""

    date: pd.Timestamp
    label_state: str | None


#: Said on an :class:`EndedRow`, by the diary and anything else that lists it.
ENDED_WORDS: str = "recording stops before the next morning"


@dataclasses.dataclass(frozen=True)
class MeasureSeries:
    """One measure over the nights, ready to plot."""

    key: str
    label: str
    dates: pd.DatetimeIndex
    values: np.ndarray
    passed: np.ndarray  # bool per night; a night with no verdict counts as passed
    epoch_values: np.ndarray | None


@dataclasses.dataclass(frozen=True)
class Summary:
    """The counts and typical night above the chart."""

    n_nights: int
    n_passed: int
    n_flagged: int
    n_no_sleep: int
    median_tst_min: float | None
    median_waso_min: float | None
    flag_counts: dict[str, int]


@dataclasses.dataclass(frozen=True)
class Sleep:
    """What the Sleep view shows, for one participant.

    Attributes
    ----------
    rows : list
        Top to bottom: :class:`NightRow`, :class:`NoSleepRow` and
        ``actigram.GapRow``.
    axis_hours : (float, float)
        The diary's clock, in hours after noon of ``night_date``.
    measures : tuple of str
        Keys of :data:`MEASURES` with at least one value for this person.
    has_epoch_values : bool
        Whether any recomputed-from-stages value exists for them.
    devices : tuple of str
        The devices that detected the nights, in words
        (``recording.device_words``): ``("E4",)``, not ``mystudy_E4``.
    acronym : str or None
        The root's ``Acronym``, which the night table reads each night's
        device with.
    """

    participant_id: str
    rows: list
    axis_hours: tuple[float, float]
    devices: tuple[str, ...]
    acronym: str | None
    summary: Summary
    measures: tuple[str, ...]
    has_epoch_values: bool
    prv_note: str | None
    label_states: tuple[str, ...]
    bounds: dict
    nights: pd.DataFrame

    @property
    def has_times(self) -> bool:
        return any(isinstance(r, NightRow) and r.onset is not None for r in self.rows)


def _label_on(rec: recording_view.Recording, day: pd.Timestamp) -> str | None:
    labels = rec.labels
    hit = labels[(labels["start"] <= day) & (labels["end"] >= day)]
    return None if hit.empty else str(hit["state"].iloc[0])


def sleep_view(rec: recording_view.Recording, *, bounds: _Bounds | None) -> Sleep:
    """The Sleep view of one recording.

    Parameters
    ----------
    rec : Recording
    bounds : mapping or None
        The night-check bounds from the participant's quality record
        (:func:`riseup.viz.views.qc_record.night_bounds`). Required keyword:
        ``None`` where the record carries none, so wording carries no number.
    """
    bounds = dict(bounds or {})
    nights = rec.intervals.copy()
    if len(nights):
        nights["night_date"] = pd.to_datetime(nights["night_date"]).dt.normalize()
        nights = nights.sort_values("night_date", kind="stable").reset_index(drop=True)
    by_date = {d: row for d, (_, row) in zip(nights.get("night_date", []), nights.iterrows())}

    days = segments.recorded_days_from_epochs(rec.epochs)
    day_dates = pd.to_datetime(days["date"]).dt.normalize()
    recorded = set(day_dates)
    day_sessions = (
        days["session_id"].astype("string").fillna("")
        if "session_id" in days.columns else pd.Series("", index=days.index)
    )
    # A day recorded in two sessions takes the first: only a change of session
    # across a gap matters here.
    sessions = dict(zip(day_dates[::-1], day_sessions[::-1]))
    no_sleep = {
        d for d in recorded
        if d + pd.Timedelta(1, "D") in recorded and d not in by_date
    }
    # Every recorded day has a row, as on the actigram, so the gaps between
    # rows are the actigram's gaps.
    dates = sorted(set(by_date) | recorded)

    def session_of(day: pd.Timestamp) -> str:
        if day in by_date and "session_id" in nights.columns:
            value = by_date[day]["session_id"]
            if not pd.isna(value):
                return str(value)
        return sessions.get(day, "")

    rows: list = []
    previous: pd.Timestamp | None = None
    for day in dates:
        if previous is not None:
            missing = (day - previous).days - 1
            if missing > 0:
                rows.append(actigram_view.gap_row(
                    previous + pd.Timedelta(1, "D"), missing,
                    regime=rec.deployment_regime,
                    crosses_sessions=session_of(previous) != session_of(day),
                ))
        if day in by_date:
            row = by_date[day]
            onset, wake = row.get("sleep_onset"), row.get("wake_time")
            timed = not (pd.isna(onset) or pd.isna(wake))
            passed = row.get("night_qc_pass")
            rows.append(NightRow(
                date=day,
                onset=pd.Timestamp(onset) if timed else None,
                wake=pd.Timestamp(wake) if timed else None,
                passed=None if pd.isna(passed) else bool(passed),
                words=flags_in_words(row.get("night_qc_flags"), bounds),
                label_state=_label_on(rec, day),
            ))
        elif day in no_sleep:
            rows.append(NoSleepRow(date=day, label_state=_label_on(rec, day)))
        else:
            rows.append(EndedRow(date=day, label_state=_label_on(rec, day)))
        previous = day

    start_h, end_h = 0.0, 24.0
    if len(nights) and {"sleep_onset", "wake_time"} <= set(nights.columns):
        noon = nights["night_date"] + pd.Timedelta(12, "h")
        hour = pd.Timedelta(1, "h")
        onsets = ((nights["sleep_onset"] - noon) / hour).dropna()
        wakes = ((nights["wake_time"] - noon) / hour).dropna()
        if len(onsets):
            start_h = min(start_h, float(math.floor(onsets.min())))
        if len(wakes):
            end_h = max(end_h, float(math.ceil(wakes.max())))

    measures = tuple(
        m.key for m in MEASURES
        if m.column in nights.columns and bool(nights[m.column].notna().any())
    )
    has_epoch = any(
        _MEASURE[k].epoch_column in nights.columns
        and bool(nights[_MEASURE[k].epoch_column].notna().any())
        for k in measures if _MEASURE[k].epoch_column
    )
    sources = nights["source"].dropna().unique() if len(nights) else ()
    return Sleep(
        participant_id=rec.participant_id,
        rows=rows,
        axis_hours=(start_h, end_h),
        devices=recording_view.device_words((str(s) for s in sources), rec.acronym),
        acronym=rec.acronym,
        summary=_summary(nights, len(no_sleep)),
        measures=measures,
        has_epoch_values=has_epoch,
        prv_note=_prv_note(nights),
        label_states=rec.label_states,
        bounds=bounds,
        nights=nights,
    )


def _passed(nights: pd.DataFrame) -> pd.Series:
    """Per night: passed the checks. A night with no verdict is not counted as flagged."""
    if "night_qc_pass" not in nights.columns:
        return pd.Series(True, index=nights.index)
    return nights["night_qc_pass"].astype("boolean").fillna(True).astype(bool)


def _summary(nights: pd.DataFrame, n_no_sleep: int) -> Summary:
    passed = _passed(nights)
    good = nights[passed]

    def median(column: str) -> float | None:
        if column not in good.columns:
            return None
        values = good[column].dropna()
        return float(values.median()) if len(values) else None

    counts: dict[str, int] = {}
    for flags in nights.get("night_qc_flags", pd.Series(dtype="string")).fillna(""):
        for code in (c for c in str(flags).split(",") if c):
            counts[code] = counts.get(code, 0) + 1
    return Summary(
        n_nights=int(len(nights)),
        n_passed=int(passed.sum()),
        n_flagged=int((~passed).sum()),
        n_no_sleep=int(n_no_sleep),
        median_tst_min=median("TST"),
        median_waso_min=median("WASO"),
        flag_counts=counts,
    )


def _prv_note(nights: pd.DataFrame) -> str | None:
    """Why pulse-rate variability is missing on some nights, from the row's own counts."""
    needed = {"prv_rmssd_mean", "prv_n_windows_valid", "prv_n_windows_total"}
    if not len(nights) or not needed <= set(nights.columns):
        return None
    tiled = nights[nights["prv_n_windows_total"].notna()]
    if tiled.empty:
        return None
    measured = tiled["prv_rmssd_mean"].notna()
    missing = tiled[~measured]
    if missing.empty:
        return None
    lengths = sorted({int(v) for v in tiled["prv_window_length_s"].dropna()}) if (
        "prv_window_length_s" in tiled.columns) else []
    each = (
        f" ({lengths[0] // 60} min each)" if len(lengths) == 1 and lengths[0] % 60 == 0 else ""
    )
    valid = int(missing["prv_n_windows_valid"].fillna(0).sum())
    total = int(missing["prv_n_windows_total"].fillna(0).sum())
    n, m = len(tiled), int(measured.sum())
    others = "night" if len(missing) == 1 else "nights"
    if valid == 0:
        why = f"none of the {total:,} windows{each} had a clean enough pulse signal"
    else:
        why = (f"only {valid:,} of {total:,} windows{each} had a clean enough pulse signal, "
               "too few for a value")
    if m == 0:
        return f"Pulse-rate variability could not be measured on any night: {why}."
    return (f"Pulse-rate variability was measured on {m} of {n} nights. On the other "
            f"{others}, {why}.")


def measure_series(view: Sleep, key: str) -> MeasureSeries:
    """One of ``view.measures`` over the nights."""
    if key not in view.measures:
        raise ValueError(f"{view.participant_id} has no values for {key}.")
    m = _MEASURE[key]
    nights = view.nights
    epoch = None
    if m.epoch_column and m.epoch_column in nights.columns and nights[m.epoch_column].notna().any():
        epoch = nights[m.epoch_column].astype("float64").to_numpy() * m.scale
    label = m.label
    if key == MEASURE_PRV and "prv_window_length_s" in nights.columns:
        lengths = sorted({int(v) for v in nights["prv_window_length_s"].dropna()})
        if len(lengths) == 1 and lengths[0] % 60 == 0:
            label = f"Pulse-rate variability during sleep (RMSSD, ms, {lengths[0] // 60}-min windows)"
    return MeasureSeries(
        key=key,
        label=label,
        dates=pd.DatetimeIndex(nights["night_date"]),
        values=nights[m.column].astype("float64").to_numpy() * m.scale,
        passed=_passed(nights).to_numpy(),
        epoch_values=epoch,
    )


def default_measures(view: Sleep) -> tuple[str, ...]:
    """Every measure this person has: there are at most four."""
    return view.measures


def _hmm(minutes: t.Any) -> str | None:
    if minutes is None or pd.isna(minutes):
        return None
    total = int(round(float(minutes)))
    return f"{total // 60}:{total % 60:02d}"


def duration_words(minutes: float | None) -> str | None:
    """``427`` -> ``"7 h 7 min"``."""
    if minutes is None:
        return None
    total = int(round(minutes))
    return f"{total // 60} h {total % 60} min" if total >= 60 else f"{total} min"


def night_table(view: Sleep) -> pd.DataFrame:
    """Every night, in words. All-empty columns are left out; extra columns follow as named."""
    nights = view.nights
    if nights.empty:
        return pd.DataFrame(columns=["Night of"])
    out = pd.DataFrame(index=nights.index)
    for column, words in TABLE_COLUMNS.items():
        if column not in nights.columns or not nights[column].notna().any():
            continue
        values = nights[column]
        if column == "night_date":
            values = values.dt.strftime("%a %d %b %Y")
        elif column in ("sleep_onset", "wake_time", "midpoint"):
            values = pd.to_datetime(values).dt.strftime("%d %b %H:%M").where(values.notna(), None)
        elif column in ("TST", "TST_epoch"):
            values = values.map(_hmm)
        elif column == "night_qc_flags":
            values = values.map(lambda f: flags_in_words(f, view.bounds))
        elif column == "night_qc_pass":
            values = values.map(lambda v: None if pd.isna(v) else ("yes" if v else "no"))
        elif column == "source":
            values = values.map(lambda v: None if pd.isna(v)
                                else recording_view.device_words([str(v)], view.acronym)[0])
        elif column == "session_id" and (values.astype("string").fillna("") == "").all():
            continue
        out[words] = values.to_numpy()
    known = set(TABLE_COLUMNS) | {schema.PARTICIPANT_ID_COLUMN}
    for column in nights.columns:
        if column not in known and nights[column].notna().any():
            out[column] = nights[column].to_numpy()
    return out.reset_index(drop=True)


def bounds_words(bounds: _Bounds | None) -> list[str]:
    """The night-check limits used for this recording, one sentence each."""
    b = dict(bounds or {})
    out = []
    if b.get("min_tso_duration_min") is not None:
        out.append(f"A sleep window shorter than {_hours(b['min_tso_duration_min'])} is flagged.")
    if b.get("max_tso_duration_min") is not None:
        out.append(f"A sleep window longer than {_hours(b['max_tso_duration_min'])} is flagged.")
    if b.get("min_night_coverage_fraction") is not None:
        out.append(
            f"A night where the device was worn for under "
            f"{float(b['min_night_coverage_fraction']) * 100:g} % of the sleep window is flagged."
        )
    if b.get("min_night_valid_hours") is not None:
        out.append(
            f"A night whose noon-to-noon day holds under {float(b['min_night_valid_hours']):g} valid hours "
            "(recorded, with the device worn) is flagged."
        )
        # Not a bound with a number, so said wherever the one above was applied: the two run together.
        out.append("A night whose sleep runs up to the start or the end of the recording is flagged.")
    if (r := _range(b, "sleep_efficiency_bounds", "%")) is not None:
        out.append(f"A sleep efficiency outside {r} is flagged.")
    return out


__all__ = [
    "FLAG_WORDS",
    "LATENCY_NOTE",
    "MEASURES",
    "MEASURE_EFFICIENCY",
    "MEASURE_PRV",
    "MEASURE_TST",
    "MEASURE_WASO",
    "Measure",
    "MeasureSeries",
    "ENDED_WORDS",
    "EndedRow",
    "NightRow",
    "NoSleepRow",
    "Sleep",
    "Summary",
    "TABLE_COLUMNS",
    "TABLE_ONLY",
    "bounds_words",
    "default_measures",
    "duration_words",
    "flag_words",
    "flags_in_words",
    "measure_series",
    "night_table",
    "sleep_view",
]
