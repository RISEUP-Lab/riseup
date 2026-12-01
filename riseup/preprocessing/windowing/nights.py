"""A window's nights, summarised: the ``intervals`` table as inputs to a model.

The canonical ``intervals`` table holds one row per night (a sleep episode, and
the night's pulse-rate variability where the device records a pulse waveform),
keyed by ``(participant_id, night_date)``. ``night_date`` is the evening the
night began, so a night dated 2 March ends on the morning of 3 March. A model
scores **windows** of whole days (a task's units, ``[window_start,
window_end)``, midnight to midnight), and :func:`summarise` gives each window
its nights' summary: per named column, the **mean**, the **SD** and the count
**n** of the usable nights in it. Example: a week whose total sleep times are
420, 390, (none), 445, 400, 380 and 410 minutes gives a mean of 407.5, an SD of
23.18 and n = 6.

This module materialises nothing and does no I/O, like ``segments.py`` and
``dense.py``: it is called when a table model's inputs are assembled
(``models.data.tabular``'s ``nights:<set>`` source) and by a measuring
script, so the night rules have one definition. The rules:

- **Which nights a window holds.** A night belongs to a window when it is the
  window's participant's, its ``night_date`` lies in ``[window_start,
  window_end)``, and its ``session_id`` is the window's wherever the window has
  one (a window never spans two sessions, so on episodic data a night of the
  next deployment, begun on the window's last evening, stays out; a window
  with ``<NA>`` takes any session's nights, as on All of Us, where no row
  carries one). The last night of a window may end a few hours after the
  window does (D-c).
- **A night failing ``night_qc_pass`` is missing for every column**, as a
  circadian family is blanked where its window fails ``qc_pass``. A fixed rule,
  not a setting.
- **A column's usable nights** are the nights that belong and carry a value
  for it; ``n`` counts them, always given (0 when there are none). ``mean`` and
  ``sd`` are computed only from at least ``min_nights`` usable nights, and
  ``sd`` (the sample SD, ``ddof=1``, as the feature store's descriptive ``sd``)
  needs two, so one value never reads as no spread. Otherwise they are missing.
  ``min_nights`` is required: it decides what a stored value means.
- **A clock time** (:data:`CLOCK` columns: ``sleep_onset``, ``wake_time``,
  ``midpoint``) is first read as **clock hours**, hours since the noon of the
  night's own date (:func:`clock_hours`): 23:30 on the night dated 2 March is
  11.5, 00:30 on the night dated 3 March (falling on the 4th) is 12.5, and
  their mean is 12.0, midnight. The night's date fixes the day, so no wrap at
  midnight is needed and the mean and SD are the linear ones; a day sleeper's
  onset may exceed 24. Timestamps are naive local wall-clock time, so a night
  crossing a DST change is an hour off (an open question).

Which columns may be named is a closed list, :data:`NIGHT_COLUMNS`, each with
its kind, because the list says what a name means and how it is summarised,
which an arbitrary column cannot (a code would be averaged). Adding a name is
a change to the list; widening a name's meaning is not allowed.
"""

from __future__ import annotations

import typing as t

import numpy as np
import pandas as pd

__all__ = [
    "CLOCK",
    "NIGHT_COLUMNS",
    "NIGHT_STATISTICS",
    "QUANTITY",
    "READ_COLUMNS",
    "WINDOW_COLUMNS",
    "check_request",
    "clock_hours",
    "summarise",
]

#: A column summarised as it is (minutes, a percentage, milliseconds).
QUANTITY: str = "quantity"
#: A timestamp, summarised as clock hours since the noon of the night's date (:func:`clock_hours`).
CLOCK: str = "clock"

#: The ``intervals`` columns a night summary may name, each with its kind. Not
#: nameable: the key, ``session_id``, ``source``, the QC columns, the four
#: ``*_epoch`` diagnostics, ``prv_window_length_s`` (a setting), the PRV window
#: counts, and ``prv_rmssd_sd``/``prv_sdnn_sd`` (a within-night spread, whose SD
#: over a window would be a spread of spreads).
NIGHT_COLUMNS: dict[str, str] = {
    "TST": QUANTITY,
    "WASO": QUANTITY,
    "sleep_efficiency": QUANTITY,
    "sleep_latency": QUANTITY,
    "prv_rmssd_mean": QUANTITY,
    "prv_sdnn_mean": QUANTITY,
    "sleep_onset": CLOCK,
    "wake_time": CLOCK,
    "midpoint": CLOCK,
}

#: The statistics a summary may name: the mean, the sample SD and the count of usable nights.
NIGHT_STATISTICS: tuple[str, ...] = ("mean", "sd", "n")

#: The intervals columns :func:`summarise` reads besides the named ones.
READ_COLUMNS: tuple[str, ...] = ("participant_id", "session_id", "night_date", "night_qc_pass")

#: The windows' columns :func:`summarise` reads; the first, third and fourth are their key.
WINDOW_COLUMNS: tuple[str, ...] = ("participant_id", "session_id", "window_start", "window_end")

_WINDOW_KEY = ["participant_id", "window_start", "window_end"]
_DAY = np.timedelta64(1, "D")


def clock_hours(night_date: pd.Series, times: pd.Series) -> pd.Series:
    """Clock times as hours since the noon of each night's own date (module docstring).

    Parameters
    ----------
    night_date : pandas.Series
        Each night's date (the evening it began).
    times : pandas.Series
        A clock column of the same nights (``sleep_onset``, ``wake_time``,
        ``midpoint``), naive local time.

    Returns
    -------
    pandas.Series
        float64, ``times`` minus noon of ``night_date``'s day, in hours; a
        missing time gives NaN. Index as ``times``.
    """
    night = pd.to_datetime(night_date).to_numpy("datetime64[ns]")
    noon = night.astype("datetime64[D]").astype("datetime64[ns]") + np.timedelta64(12, "h")
    delta = pd.to_datetime(times).to_numpy("datetime64[ns]") - noon
    return pd.Series(delta / np.timedelta64(1, "h"), index=times.index, dtype="float64")


def _names(values: t.Any, known: t.Sequence[str], what: str) -> list[str]:
    """A non-empty list of distinct names from ``known``, or the refusal naming what is wrong."""
    if isinstance(values, str) or not isinstance(values, t.Sequence):
        raise ValueError(f"the {what}s are a list of names, got {values!r}")
    values = list(values)
    if not values:
        raise ValueError(f"name at least one {what}; the nameable ones are {list(known)}")
    unknown = [v for v in values if v not in known]
    if unknown:
        raise ValueError(f"unknown {what}(s) {unknown}; the nameable ones are {list(known)}")
    repeated = sorted({v for v in values if values.count(v) > 1})
    if repeated:
        raise ValueError(f"{what}(s) {repeated} named twice")
    return values


def check_request(columns: t.Any, statistics: t.Any, min_nights: t.Any) -> tuple[list[str], list[str], int]:
    """A summary's request checked: the one definition, which :func:`summarise` and an experiment's night sets
    (``models.experiment.NightSet``) both apply. **Pure.**

    Returns
    -------
    (columns, statistics, min_nights)
        As given, the lists as lists.

    Raises
    ------
    ValueError
        A column outside :data:`NIGHT_COLUMNS`, a statistic outside
        :data:`NIGHT_STATISTICS`, an empty or repeated list, or ``min_nights``
        that is not a whole number of at least 1 (``True`` refused).
    """
    columns = _names(columns, tuple(NIGHT_COLUMNS), "night column")
    statistics = _names(statistics, NIGHT_STATISTICS, "statistic")
    if isinstance(min_nights, (bool, np.bool_)) or not isinstance(min_nights, (int, np.integer)) or min_nights < 1:
        raise ValueError(f"min_nights is a whole number of nights, at least 1, got {min_nights!r}")
    return columns, statistics, int(min_nights)


def _require(frame: pd.DataFrame, columns: t.Iterable[str], what: str) -> None:
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"the {what} lack column(s) {missing}")


def summarise(intervals: pd.DataFrame, windows: pd.DataFrame, *, columns: t.Sequence[str],
              statistics: t.Sequence[str], min_nights: int) -> pd.DataFrame:
    """Each window's nights, summarised per column (module docstring). **Pure.**

    Parameters
    ----------
    intervals : pandas.DataFrame
        Nights: :data:`READ_COLUMNS` and the named ``columns``, unique on
        ``(participant_id, night_date)`` (the canonical key). Other columns are
        ignored.
    windows : pandas.DataFrame
        :data:`WINDOW_COLUMNS`, unique on ``(participant_id, window_start,
        window_end)``; ``session_id`` may be ``<NA>`` (the window takes any
        session's nights).
    columns : sequence of str
        Names from :data:`NIGHT_COLUMNS`, distinct, in the output's order.
    statistics : sequence of str
        Names from :data:`NIGHT_STATISTICS`, distinct, in the output's order.
    min_nights : int
        The fewest usable nights a column's ``mean`` and ``sd`` are computed
        from (``sd`` needs two as well); at least 1, no default.

    Returns
    -------
    pandas.DataFrame
        One row per window, in ``windows``' order (index reset):
        ``participant_id``, ``window_start``, ``window_end``, then for each
        column (in order) and statistic (in order) a float64 column
        ``<column>__<statistic>``. Memory is bounded by the windows' days and
        the nights (each window is expanded into its days, joined to the nights
        by participant and date), never windows times nights.

    Raises
    ------
    ValueError
        A column or statistic outside the lists, an empty or repeated list,
        ``min_nights`` that is not a whole number of at least 1, windows
        repeating a key, nights repeating ``(participant_id, night_date)``, or
        an input lacking a column it needs.
    """
    columns, statistics, min_nights = check_request(columns, statistics, min_nights)
    _require(windows, WINDOW_COLUMNS, "windows")
    _require(intervals, [*READ_COLUMNS, *columns], "intervals")
    if windows.duplicated(_WINDOW_KEY).any():
        raise ValueError("the windows repeat a (participant_id, window_start, window_end)")
    if intervals.duplicated(["participant_id", "night_date"]).any():
        raise ValueError("the intervals repeat a (participant_id, night_date): one night per participant and date")

    win = windows[list(WINDOW_COLUMNS)].reset_index(drop=True)
    n_windows = len(win)
    out = win[_WINDOW_KEY].copy()
    start = pd.to_datetime(win["window_start"]).to_numpy("datetime64[ns]")
    end = pd.to_datetime(win["window_end"]).to_numpy("datetime64[ns]")

    # Each window expanded into the calendar days it touches; a night joins the day it is dated.
    first_day = start.astype("datetime64[D]")
    n_days = np.maximum(((end - first_day.astype("datetime64[ns]")) + (_DAY - np.timedelta64(1, "ns")))
                        // _DAY, 0).astype("int64")
    row = np.repeat(np.arange(n_windows, dtype="int64"), n_days)
    offset = np.arange(int(n_days.sum()), dtype="int64") - np.repeat(np.cumsum(n_days) - n_days, n_days)
    people, codes = np.unique(win["participant_id"].astype("string").fillna("").to_numpy(dtype=str),
                              return_inverse=True)
    days = pd.DataFrame({"_w": row, "_p": codes[row],
                         "_d": first_day.astype("int64")[row] + offset})

    nights = intervals[[*READ_COLUMNS, *columns]].reset_index(drop=True)
    nights = nights.loc[nights["night_qc_pass"].astype("boolean").fillna(False).to_numpy(dtype=bool)]
    night_date = pd.to_datetime(nights["night_date"])
    values = {}
    for column in columns:
        if NIGHT_COLUMNS[column] == CLOCK:
            values[column] = clock_hours(night_date, nights[column]).to_numpy("float64")
        else:
            # Cast, never coerced: a value that is no number raises rather than reading as a missing night.
            values[column] = nights[column].astype("float64").to_numpy()
    pid = nights["participant_id"].astype("string").fillna("").to_numpy(dtype=str)
    position = np.searchsorted(people, pid)
    known = (position < len(people)) & (people[np.minimum(position, len(people) - 1)] == pid) if len(people) else \
        np.zeros(len(pid), dtype=bool)
    table = pd.DataFrame({"_p": np.where(known, position, -1),
                          "_d": night_date.to_numpy("datetime64[ns]").astype("datetime64[D]").astype("int64"),
                          "_night": night_date.to_numpy("datetime64[ns]"),
                          "_s": nights["session_id"].astype("string").to_numpy(dtype=object),
                          **{f"_v{i}": values[c] for i, c in enumerate(columns)}}).loc[known]
    joined = days.merge(table, on=["_p", "_d"], how="inner", validate="many_to_one")

    # The rule exactly: night_date in [window_start, window_end), and the window's session wherever it has one.
    w = joined["_w"].to_numpy()
    inside = (joined["_night"].to_numpy("datetime64[ns]") >= start[w]) & (
        joined["_night"].to_numpy("datetime64[ns]") < end[w])
    window_session = pd.Series(win["session_id"].astype("string").to_numpy(dtype=object)[w], dtype="string")
    night_session = pd.Series(joined["_s"].to_numpy(dtype=object), dtype="string")
    any_session = window_session.isna().to_numpy(dtype=bool)
    same = (window_session == night_session).fillna(False).to_numpy(dtype=bool)
    joined = joined.loc[inside & (any_session | same)]

    for i, column in enumerate(columns):
        value = joined[f"_v{i}"]
        usable = value.notna().to_numpy(dtype=bool)
        grouped = value[usable].groupby(joined["_w"].to_numpy()[usable])
        n = grouped.count().reindex(range(n_windows), fill_value=0).to_numpy(dtype="float64")
        mean = grouped.mean().reindex(range(n_windows)).to_numpy(dtype="float64")
        sd = grouped.std(ddof=1).reindex(range(n_windows)).to_numpy(dtype="float64")
        enough = n >= min_nights
        given = {"n": n, "mean": np.where(enough, mean, np.nan), "sd": np.where(enough & (n >= 2), sd, np.nan)}
        for statistic in statistics:
            out[f"{column}__{statistic}"] = given[statistic].astype("float64")
    return out.reset_index(drop=True)
