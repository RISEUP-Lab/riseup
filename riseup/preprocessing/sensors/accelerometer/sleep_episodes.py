"""Aggregate to the shared sleep_episodes schema, from any source.

For the research-grade path: aggregates ``staging.py``'s epoch-level
sleep/wake labels into one row per person per night. For the vendor
path, a vendor adapter reformats the already-derived vendor sleep
tables (plausibility-QC'd, never re-derived) and calls :func:`attach_night_qc`.
Both converge on the one shared ``sleep_episodes`` schema in ``schema.py``.

**The `intervals` table's layout**:
**the interval type goes in the filename, not in a column** -- one logical
table, one file per type, ``wearables/intervals/sleep_episode.parquet`` beside
a future ``wearables/intervals/scr.parquet``, exactly as an epoch table puts
its resolution in the filename. *Do not build the column form.* That keeps
the schema narrow, one gate per type so the sleep-episode key stays
``(participant_id, night_date)``, and no rename of ``sleep_onset``/``wake_time``.
Split on interval **type**, never on sensor modality. A second type waits for
a consumer.

Two rules a vendor path needs: duration
bounds must apply to **main-sleep records only**, or every nap trips
``TSO_TOO_SHORT``; and ``night_date`` attribution needs a stated rule per
adapter so a nap and a main sleep cannot collide on one key.

The rules this table is built under:

- ``sleep_onset``/``wake_time`` are the night's detected TSO window
  (``nightly``'s ``tso_start``/``tso_end``), the way GGIR/HDCZA treat the
  algorithm-detected window as the sleep period itself. ``midpoint`` is
  ``onset + (offset - onset) / 2``.
- **``TST``/``WASO``/``sleep_latency`` are skdh's own endpoints**, read off
  ``nightly`` with no recomputation. Note skdh's ``WASO``
  stops counting at the night's *last* asleep minute, so it runs up to
  5 min/night below the epoch-based ``WASO_epoch`` beside it.
- **``sleep_efficiency`` is skdh's ``percent time asleep``**, not
  ``TST / tso_duration_min``: the latter mixes an integer-minute numerator
  with a fractional denominator and can exceed 100 % on a real night.
  It is efficiency *within the detected SPT window* -- GGIR's
  ``sleepefficiency.metric = 1`` -- **not** clinical sleep efficiency over
  time in bed, and HDCZA's window is the longest low-movement bout by
  construction, so it sits near its ceiling. Do not compare it against
  published clinical SE ranges.
- **Per-night plausibility QC** (``night_qc_pass``/``night_qc_flags``) is
  modelled on GGIR's ``cleaningcode``: flags only, nothing clamped, no row
  dropped. skdh has no per-night validity flag, so this is built, not
  wrapped. Every bound is an explicit keyword argument, reported once per
  run by the caller rather than per row.
- **The ``*_epoch`` columns are a parallel diagnostic** from ``staging.py``'s
  wear-flag-aware ``sleep_stage``, kept because they see non-wear inside a
  TSO window that skdh's endpoints cannot.
- ``coverage_fraction``: the share of the TSO window's epochs with a non-null
  ``sleep_stage`` -- how much of it was worn. ``NaN`` on the vendor path.
- **Nights with no detected TSO are omitted entirely**: no row, consistent
  with "no label, no row" elsewhere.
"""

import numpy as np
import pandas as pd

from riseup.preprocessing import schema, timebase
from riseup.preprocessing.qc import flag_out_of_range
from riseup.preprocessing.schema import SLEEP_EPISODE_COLUMNS, SLEEP_EPISODE_DTYPES
from riseup.preprocessing.sensors.accelerometer.staging import in_sleep_window

#: The PRV channels this module carries through rather than computes. Derived
#: from the schema, not restated, so a column added there cannot be silently
#: dropped by the ``SLEEP_EPISODE_COLUMNS`` projection at the end of
#: :func:`aggregate_sleep_episodes`.
PRV_COLUMNS: tuple[str, ...] = tuple(
    c for c in SLEEP_EPISODE_COLUMNS if c.startswith("prv_")
)

# --- per-night plausibility QC bounds (see this module's docstring) ---------

# A main sleep period shorter/longer than this is implausible. Bounds are
# pyActigraphy's own `filter_ts_duration(duration_min='3H', duration_max='12H')`
# defaults for a sleep bout. skdh's `Sleep(min_rest_period=...)` looks like the
# right lever but is dead code in skdh 0.17.15 (assigned in `__init__`, never
# read anywhere in the package), so this filter has to live here.
DEFAULT_MIN_TSO_DURATION_MIN = 180.0
DEFAULT_MAX_TSO_DURATION_MIN = 720.0
# Minimum fraction of the TSO window that must carry a non-null sleep_stage
# (i.e. was worn). This project's own proposal, not a cited external standard.
DEFAULT_MIN_NIGHT_COVERAGE_FRACTION = 0.75
# Sleep efficiency is a percentage; anything outside is arithmetically
# impossible and indicates a numerator/denominator basis mismatch.
SLEEP_EFFICIENCY_BOUNDS = (0.0, 100.0)

# --- the night QC flag codes -------------------------------------------------
#
# The vocabulary of ``night_qc_flags`` that :func:`attach_night_qc` writes, one
# constant per code so a consumer (the dashboard's plain-words wording) can be
# checked against it rather than restating it. The vendor path adds one more,
# ``schema.MULTI_LOG_FLAG``, deliberately outside this set.
FLAG_EFFICIENCY_OUT_OF_RANGE = "EFFICIENCY_OUT_OF_RANGE"
FLAG_TST_EXCEEDS_TSO = "TST_EXCEEDS_TSO"
FLAG_TST_WASO_EXCEEDS_TSO = "TST_WASO_EXCEEDS_TSO"
FLAG_NEGATIVE_WASO = "NEGATIVE_WASO"
FLAG_NEGATIVE_LATENCY = "NEGATIVE_LATENCY"
FLAG_TSO_TOO_SHORT = "TSO_TOO_SHORT"
FLAG_TSO_TOO_LONG = "TSO_TOO_LONG"
FLAG_LOW_COVERAGE = "LOW_COVERAGE"
FLAG_TRUNCATED_DAY_WINDOW = "TRUNCATED_DAY_WINDOW"
NIGHT_QC_FLAGS: tuple[str, ...] = (
    FLAG_EFFICIENCY_OUT_OF_RANGE,
    FLAG_TST_EXCEEDS_TSO,
    FLAG_TST_WASO_EXCEEDS_TSO,
    FLAG_NEGATIVE_WASO,
    FLAG_NEGATIVE_LATENCY,
    FLAG_TSO_TOO_SHORT,
    FLAG_TSO_TOO_LONG,
    FLAG_LOW_COVERAGE,
    FLAG_TRUNCATED_DAY_WINDOW,
)

# Slack, in minutes, for comparing skdh's integer-minute endpoints against the
# fractional `tso_duration_min`. skdh counts endpoints over
# `predictions[floor(tso_start / 60fs) : floor(tso_stop / 60fs)]`, whose length
# can exceed the exact fractional duration by strictly less than one minute
# (two independent floors). One minute is therefore the exact bound on that
# gap -- between skdh's endpoints and the duration -- not a tuned fudge factor:
# a discrepancy at or beyond it is a genuine basis error, and below it is
# arithmetic. It bounds nothing about the epoch-based `TST_epoch`/`WASO_epoch`,
# which count the epochs whose span overlaps the window (staging.in_sleep_window):
# the epoch holding sleep onset, as skdh's slice does, and also the epoch
# holding `wake_time`, labelled from the minute skdh's floored end leaves out.
# So, on 60 s epochs over a fully worn night, `TST_epoch` is skdh's TST plus
# that one minute when it is asleep (a session's first day window, whose
# minutes are offset from the clock, can differ by a minute either way), and
# nothing compares them with this tolerance.
_QUANTIZATION_TOLERANCE_MIN = 1.0


def aggregate_sleep_episodes(
    epochs: pd.DataFrame,
    nightly: pd.DataFrame,
    *,
    min_tso_duration_min: float = DEFAULT_MIN_TSO_DURATION_MIN,
    max_tso_duration_min: float = DEFAULT_MAX_TSO_DURATION_MIN,
    min_night_coverage_fraction: float = DEFAULT_MIN_NIGHT_COVERAGE_FRACTION,
) -> pd.DataFrame:
    """Aggregate epoch-level ``sleep_stage`` into one row per night.

    Parameters
    ----------
    epochs : pd.DataFrame
        A single subject's canonical epoch-level table, post-``staging.py``
        (``sleep_stage`` populated; ``tso_detected`` is not read, and left
        the epoch table entirely) -- single ``participant_id``,
        single ``epoch_length_s``.
    nightly : pd.DataFrame
        ``sleep_window.detect_sleep()``'s ``"nightly"`` output for the same
        subject's raw signal -- must include ``night_date``, ``tso_start``,
        ``tso_end``, ``tso_duration_min``, and (for the canonical
        ``TST``/``WASO``/``sleep_latency`` columns) skdh's own snake-cased
        endpoint columns ``total_sleep_time``, ``wake_after_sleep_onset``,
        ``sleep_onset_latency`` -- left ``NaN`` if any of those three are
        absent from ``nightly``. ``percent_time_asleep`` (skdh's
        ``PercentTimeAsleep``) supplies ``sleep_efficiency``, likewise
        ``NaN`` if absent.
    min_tso_duration_min, max_tso_duration_min : float, optional
        Plausible bounds, in minutes, for a main sleep period; a night
        outside them is flagged ``TSO_TOO_SHORT``/``TSO_TOO_LONG``.
        Defaults 180/720 -- pyActigraphy's own ``filter_ts_duration``
        sleep-bout defaults. Flagged, never dropped.
    min_night_coverage_fraction : float, optional
        Minimum ``coverage_fraction`` before a night is flagged
        ``LOW_COVERAGE``. Default 0.75.

    Returns
    -------
    pd.DataFrame
        One row per night with a detected TSO, columns/dtypes per
        ``schema.py``'s ``SLEEP_EPISODE_COLUMNS``/``SLEEP_EPISODE_DTYPES``.
        Nights with no detected TSO (``nightly``'s ``tso_start`` null) are
        absent from the output -- see this module's docstring. A detected
        TSO window with zero corresponding epochs (e.g. the epoch table
        doesn't cover that stretch of the recording -- unlikely in
        practice, since both are built from the same continuous signal) is
        likewise silently absent, not a padded/NaN row.

    Raises
    ------
    ValueError
        If ``epochs`` spans more than one ``participant_id`` or more than one
        ``epoch_length_s``.
    """
    if epochs["participant_id"].nunique() > 1:
        raise ValueError(
            "aggregate_sleep_episodes operates on a single subject's epochs at a time"
        )
    if epochs["epoch_length_s"].nunique() > 1:
        raise ValueError("aggregate_sleep_episodes requires a single epoch_length_s per call")

    empty = pd.DataFrame(columns=SLEEP_EPISODE_COLUMNS).astype(SLEEP_EPISODE_DTYPES)

    nightly = nightly.copy()
    # normalize to [ns] -- pd.to_datetime can infer [us] depending on input
    # precision, and merge_asof requires matching dtypes on both join keys
    # (same issue staging.py works around for the same reason).
    nightly["tso_start"] = pd.to_datetime(nightly["tso_start"]).astype("datetime64[ns]")
    nightly["tso_end"] = pd.to_datetime(nightly["tso_end"]).astype("datetime64[ns]")
    nightly = (
        nightly.dropna(subset=["tso_start", "tso_end"])
        .sort_values("tso_start")
        .reset_index(drop=True)
    )

    if epochs.empty or nightly.empty:
        return empty

    participant_id = epochs["participant_id"].iloc[0]
    source = epochs["source"].iloc[0]
    epoch_length_s = int(epochs["epoch_length_s"].iloc[0])

    epochs_sorted = epochs.sort_values("timestamp").reset_index(drop=True)

    # Matched by the epoch's END, to the last night starting before it ends, so
    # the epoch holding sleep onset (it starts before onset) finds its own night
    # rather than the previous one; in_sleep_window then keeps the epochs whose
    # span overlaps that night's window. The length is given with a unit, not as
    # `seconds=`: pandas 2.3's keyword form builds a NumPy timedelta with no unit,
    # which NumPy 2.5 deprecates.
    epoch_spans = epochs_sorted[["timestamp", "sleep_stage"]].assign(
        epoch_end=epochs_sorted["timestamp"] + pd.Timedelta(epoch_length_s, unit="s")
    )
    matched = pd.merge_asof(
        epoch_spans,
        nightly[["night_date", "tso_start", "tso_end"]],
        left_on="epoch_end",
        right_on="tso_start",
        direction="backward",
        allow_exact_matches=False,
    )
    within_window = in_sleep_window(
        matched["timestamp"], matched["tso_start"], matched["tso_end"],
        epoch_length_s=epoch_length_s,
    )
    matched = matched.loc[within_window].copy()

    if matched.empty:
        return empty

    sleep_stage = matched["sleep_stage"]
    matched["is_non_null"] = sleep_stage.notna()
    matched["is_asleep"] = sleep_stage.eq("asleep").fillna(False)
    matched["is_awake_in_spt"] = sleep_stage.eq("awake_in_spt").fillna(False)
    matched["asleep_timestamp"] = matched["timestamp"].where(matched["is_asleep"])

    summary = (
        matched.groupby("night_date", sort=True)
        .agg(
            total_epochs=("timestamp", "size"),
            non_null_epochs=("is_non_null", "sum"),
            asleep_epochs=("is_asleep", "sum"),
            awake_in_spt_epochs=("is_awake_in_spt", "sum"),
            first_asleep=("asleep_timestamp", "min"),
        )
        .reset_index()
    )

    # `validate="m:1"`: `nightly` is the concatenation of every session's HDCZA
    # output, and two deployments of one participant sharing a `night_date`
    # would fan this merge out and fail the intervals gate later with a
    # message about uniqueness rather than about the cause. Refused here, where
    # the key is named.
    result = summary.merge(nightly, on="night_date", how="left", validate="m:1")

    # epoch-based aggregation -- diagnostic only (`*_epoch` columns), from
    # staging.py's wear-flag-aware sleep_stage. Wear-flag-null-aware: a
    # non-worn epoch inside the TSO window drops out of the count rather
    # than being treated as sleep or wake.
    result["TST_epoch"] = result["asleep_epochs"] * epoch_length_s / 60.0
    result["WASO_epoch"] = result["awake_in_spt_epochs"] * epoch_length_s / 60.0
    result["coverage_fraction"] = result["non_null_epochs"] / result["total_epochs"]
    # From the start of the epoch holding sleep onset, the first epoch in the
    # window, as skdh counts its latency from the minute holding onset: so it
    # is never negative when that epoch is asleep.
    result["sleep_latency_epoch"] = (
        result["first_asleep"] - result["tso_start"].dt.floor(f"{epoch_length_s}s")
    ).dt.total_seconds() / 60.0
    # Denominator is this night's own epoch count, not tso_duration_min:
    # numerator and denominator then share one basis (the epoch grid), so the
    # ratio is bounded by construction, and a non-worn epoch inside the TSO
    # window correctly counts against it -- which is this column's whole
    # purpose, being the only signal that sees non-wear skdh's endpoints
    # cannot.
    total_window_min = result["total_epochs"] * epoch_length_s / 60.0
    result["sleep_efficiency_epoch"] = result["TST_epoch"] / total_window_min * 100.0

    result["sleep_onset"] = result["tso_start"]
    result["wake_time"] = result["tso_end"]
    result["midpoint"] = result["tso_start"] + (result["tso_end"] - result["tso_start"]) / 2

    # canonical: skdh's own per-night endpoints, no recomputation -- see
    # this module's docstring for why these were promoted over the
    # epoch-based alternative.
    result["TST"] = result["total_sleep_time"] if "total_sleep_time" in result else np.nan
    result["WASO"] = (
        result["wake_after_sleep_onset"] if "wake_after_sleep_onset" in result else np.nan
    )
    result["sleep_latency"] = (
        result["sleep_onset_latency"] if "sleep_onset_latency" in result else np.nan
    )
    # skdh's own PercentTimeAsleep, not TST / tso_duration_min -- see this
    # module's docstring for why the latter can exceed 100%.
    result["sleep_efficiency"] = (
        result["percent_time_asleep"] if "percent_time_asleep" in result else np.nan
    )

    # Nocturnal PRV, carried through from `nightly` when a BVP stream supplied
    # it (sensors/bvp/prv.py, via sensors_extraction._process_session) and null
    # otherwise -- the same "present if the source computed it" idiom the four
    # skdh endpoints above use. A cohort with no PPG never has these columns on
    # `nightly`, and null is then the truthful answer rather than a zero that
    # would read as "no variability".
    for column in PRV_COLUMNS:
        result[column] = result[column] if column in result else np.nan

    result["participant_id"] = participant_id
    # Taken from `nightly`, which sensors_extraction._process_session stamps
    # per deployment, rather than reduced from the epochs: a night IS produced
    # by exactly one HDCZA run over one session, so the honest value is already
    # to hand and no agree-or-<NA> reduction is needed. A `nightly` that never
    # went through that path (a vendor source) simply has no column, and <NA>
    # is then the truthful answer.
    if schema.SESSION_COLUMN not in result.columns:
        result[schema.SESSION_COLUMN] = pd.NA
    result["source"] = source

    # Each night against the recording IT belongs to -- its session, merged with
    # any session abutting it (timebase.session_spans) -- never the
    # participant's first and last epoch. Measured against the whole
    # recording, a deployment's last night stopped being "truncated" the moment
    # a later deployment existed, and a night cut off by the device coming off
    # passed QC as a real one. A night whose session is not among the epochs'
    # (no session column on `nightly`) keeps the whole-recording span.
    spans = timebase.session_spans(epochs_sorted, epoch_length_s).set_index(
        schema.SESSION_COLUMN
    )
    night_session = result[schema.SESSION_COLUMN].astype("string")
    whole_first = epochs_sorted["timestamp"].min()
    whole_last = epochs_sorted["timestamp"].max()
    span_first = _lookup_span(night_session, spans["span_first"], whole_first)
    span_last = _lookup_span(night_session, spans["span_last"], whole_last)

    attach_night_qc(
        result,
        epoch_span=(span_first, span_last),
        min_tso_duration_min=min_tso_duration_min,
        max_tso_duration_min=max_tso_duration_min,
        min_night_coverage_fraction=min_night_coverage_fraction,
    )

    return result[SLEEP_EPISODE_COLUMNS].astype(SLEEP_EPISODE_DTYPES)


def _lookup_span(
    night_session: pd.Series, by_session: pd.Series, fallback: pd.Timestamp
) -> pd.Series:
    """Each night's span bound by its session id, ``fallback`` where none matches.

    ``<NA>`` is looked up as the one unnamed session, the reading
    ``timebase.session_spans`` gives it.
    """
    na_value = by_session[by_session.index.isna()]
    named = by_session[by_session.index.notna()]
    values = night_session.map(named)
    if len(na_value):
        values = values.where(night_session.notna(), na_value.iloc[0])
    return values.fillna(fallback).astype("datetime64[ns]")


def attach_night_qc(
    result: pd.DataFrame,
    *,
    epoch_span: tuple[pd.Timestamp, pd.Timestamp] | tuple[pd.Series, pd.Series],
    min_tso_duration_min: float = DEFAULT_MIN_TSO_DURATION_MIN,
    max_tso_duration_min: float = DEFAULT_MAX_TSO_DURATION_MIN,
    min_night_coverage_fraction: float = DEFAULT_MIN_NIGHT_COVERAGE_FRACTION,
) -> None:
    """Add ``night_qc_pass``/``night_qc_flags`` to ``result``, in place.

    **Public** because the checks are source-neutral -- they read
    interval-table columns rather than anything ``skdh`` produced -- so a vendor
    path calls this same function rather than growing a second copy of the
    rules.

    **It lives here**, beside its first caller. The schema mapping is not a
    separable function but inline statements in :func:`aggregate_sleep_episodes`,
    interleaved with aggregation that requires ``skdh``'s frame, so there is no
    module to move it to; one source-neutral function beside its first caller
    is cheaper than a module that exists to hold it.

    Modelled on GGIR's per-night ``cleaningcode``: every check that fires
    contributes a named code, and a consumer decides what to exclude. Two
    kinds of check are mixed deliberately:

    - *arithmetic impossibilities* (``EFFICIENCY_OUT_OF_RANGE``,
      ``TST_EXCEEDS_TSO``, ``TST_WASO_EXCEEDS_TSO``, ``NEGATIVE_*``), which
      indicate a basis mismatch or an upstream bug rather than an unusual
      night. These should never fire; if one does, that is a defect report.
      Both TSO comparisons carry ``_QUANTIZATION_TOLERANCE_MIN`` of slack,
      since skdh's integer-minute endpoints and its fractional
      ``tso_duration_min`` are the very pair of different bases that
      produced the >100% sleep efficiency this module now avoids; without
      the tolerance these checks would re-report that same arithmetic as a
      defect on every short night.
    - *implausible-but-possible nights* (``TSO_TOO_SHORT``/``TSO_TOO_LONG``,
      ``LOW_COVERAGE``, ``TRUNCATED_DAY_WINDOW``), which are real data
      quality signals about the recording, not about the code.

    Nothing is clamped and no row is dropped. ``NaN`` inputs never flag:
    ``qc.flag_out_of_range`` treats a missing value as un-checkable rather
    than out of range, so an absent skdh endpoint stays simply absent.

    Parameters
    ----------
    result : pd.DataFrame
        The assembled interval/sleep-episode frame, **mutated in place**. Must
        carry ``TST``, ``WASO``, ``sleep_efficiency``, ``sleep_latency``,
        ``coverage_fraction``, ``sleep_onset`` and ``wake_time``.
        ``tso_duration_min`` is used when present -- it is an ``skdh``
        intermediate, not a ``SLEEP_EPISODE_COLUMNS`` member -- and derived
        from ``wake_time - sleep_onset`` when absent, which is what lets a
        source with no such intermediate call this function unchanged.
        ``day_start_timestamp``/``day_end_timestamp`` are optional; without
        them the ``TRUNCATED_DAY_WINDOW`` check simply does not run.
    epoch_span : tuple of pd.Timestamp, or tuple of pd.Series
        ``(first, last)`` epoch timestamp of the recording these nights came
        from -- the reference for ``TRUNCATED_DAY_WINDOW``. Either one pair of
        scalars for every night, or two Series aligned to ``result``'s index
        giving each night its own recording: :func:`aggregate_sleep_episodes`
        passes the latter, so a night is measured against its session's edges
        (``timebase.session_spans``) and not the participant's.
    min_tso_duration_min, max_tso_duration_min, min_night_coverage_fraction : float, optional
        Plausibility bounds. Defaults are the module-level ``DEFAULT_*``
        constants; a caller recording them per run should read them from there
        rather than restating the literals.

    Returns
    -------
    None
        ``result`` gains ``night_qc_flags`` (comma-joined codes, ``""`` when
        nothing fired) and ``night_qc_pass``.

    Notes
    -----
    The duration bounds apply to **main sleep only**. On vendor sleep logs
    ``DEFAULT_MIN_TSO_DURATION_MIN = 180`` would flag every nap, so a vendor
    path passes its main sleeps only.
    """
    flags: list[list[str]] = [[] for _ in range(len(result))]

    def _mark(mask, code: str) -> None:
        for i in np.flatnonzero(np.asarray(mask, dtype=bool)):
            flags[i].append(code)

    tso = _tso_duration_min(result)
    tst = result["TST"].to_numpy(dtype=float)
    waso = result["WASO"].to_numpy(dtype=float)

    _mark(
        flag_out_of_range(result["sleep_efficiency"].to_numpy(dtype=float), *SLEEP_EFFICIENCY_BOUNDS),
        FLAG_EFFICIENCY_OUT_OF_RANGE,
    )
    with np.errstate(invalid="ignore"):
        _mark(tst > tso + _QUANTIZATION_TOLERANCE_MIN, FLAG_TST_EXCEEDS_TSO)
        _mark((tst + waso) > tso + _QUANTIZATION_TOLERANCE_MIN, FLAG_TST_WASO_EXCEEDS_TSO)
        _mark(waso < 0, FLAG_NEGATIVE_WASO)
        _mark(result["sleep_latency"].to_numpy(dtype=float) < 0, FLAG_NEGATIVE_LATENCY)
        _mark(tso < min_tso_duration_min, FLAG_TSO_TOO_SHORT)
        _mark(tso > max_tso_duration_min, FLAG_TSO_TOO_LONG)
        _mark(
            result["coverage_fraction"].to_numpy(dtype=float) < min_night_coverage_fraction,
            FLAG_LOW_COVERAGE,
        )

    # A night whose skdh day window runs past either end of the recording had
    # only part of its 24h to detect a sleep period in, so a short or missing
    # TSO there is a truncation artefact rather than a detection failure --
    # the two are otherwise indistinguishable downstream.
    epoch_start, epoch_end = epoch_span
    day_start = _optional_datetime(result, "day_start_timestamp")
    day_end = _optional_datetime(result, "day_end_timestamp")
    if day_start is not None and day_end is not None:
        _mark((day_start < epoch_start) | (day_end > epoch_end), FLAG_TRUNCATED_DAY_WINDOW)

    result["night_qc_flags"] = [",".join(codes) for codes in flags]
    result["night_qc_pass"] = [not codes for codes in flags]


def _tso_duration_min(frame: pd.DataFrame) -> np.ndarray:
    """Sleep-window duration in minutes, measured or derived.

    ``tso_duration_min`` rides in from ``skdh``'s ``nightly`` frame on the
    accelerometer path and is dropped before the table is returned -- it is not
    a ``SLEEP_EPISODE_COLUMNS`` member. A source that has no such intermediate
    still has the interval itself, so the duration is derived from
    ``wake_time - sleep_onset``. Preferring the supplied value keeps the
    accelerometer path byte-identical: skdh's own duration is what its
    endpoints were computed against, and re-deriving it would reintroduce
    exactly the basis mismatch this module documents.
    """
    if "tso_duration_min" in frame.columns:
        return frame["tso_duration_min"].to_numpy(dtype=float)
    span = pd.to_datetime(frame["wake_time"]) - pd.to_datetime(frame["sleep_onset"])
    return (span.dt.total_seconds() / 60.0).to_numpy(dtype=float)


def _optional_datetime(frame: pd.DataFrame, column: str) -> pd.Series | None:
    """``frame[column]`` as datetimes, or ``None`` if the column is absent.

    ``nightly``'s skdh-derived day-window columns are present on every real
    ``sleep_window.detect_sleep`` output but are not part of any schema this
    package owns, so they are treated as optional rather than required.
    """
    if column not in frame.columns:
        return None
    return pd.to_datetime(frame[column])
