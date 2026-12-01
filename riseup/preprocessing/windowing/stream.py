"""The streamed day: one person's record cut into windows that close at a fixed hour, for an online detector.

An online detector (the ``state`` task's) receives a
person's days one at a time. Each **window** is one day that starts at the **start hour** ``h``
and is **dated by its last day**: the window dated D runs from ``h`` on
D − 1 to ``h`` on D, so it closes on the day its alarm can fire. Noon, the field's common
default (GGIR's night is "noon-noon"), keeps the night whole: a sleep lies inside one window.

What a window holds, built here from the canonical tables of one participant, pure and
materialising nothing:

- the **hourly profile**: the 24 hourly values of ``steps``, ``hr_avg`` and ``wear_flag`` from
  the 3600 s ``epochs`` table, hour ``k`` being ``[start + k h, start + (k + 1) h)``. An hour with
  no epoch row is missing: no value, no wear (``wear_flag`` ``<NA>``);
- the **main sleep** (:func:`main_sleep`): the ``intervals`` row whose ``wake_time`` falls in the
  window. A sleep goes to the window its wake time falls in, never to its ``night_date``'s day: a
  sleep lying in the afternoon of its wake date would otherwise land in a window that had already
  closed, a look-ahead. A night failing ``night_qc_pass``, or with no wake time (a
  multi-log night has none), gives no sleep row. Two main sleeps waking in one window: the
  longer ``TST`` wins, nulls last, as the All of Us adapter resolves a night logged twice; then
  the earlier wake;
- ``worn_hours``, the hours with ``wear_flag`` True, and whether the window is **scored**: at
  least ``min_worn_hours`` worn hours, the valid-day rule applied to the window: a **noon valid
  day**. A window that is not scored is still a window: the detector counts it as a day with nothing
  to judge. The scored windows are also the valid days a detector's burn-in counts
  (``models.novelty.scorer``), the days the labels' detector states count, never ``daily``'s calendar
  valid days. Both come from :func:`noon_valid_days`, the one reduction of hourly wear to valid days,
  which also serves many participants at once (a cohort's valid days, read one store shard at a time).

Every window from the one holding the person's first epoch to the one holding their last is
returned, those with no epoch at all included, so a gap is a run of unscored windows rather than a
missing row (absence must not look like data).

The start hour, ``min_worn_hours`` and the resolution are required, with no default:
each decides what a window is. Times are naive local wall clock, as on the canonical tables,
so a window crossing a daylight-saving change is an hour long or short in real time (All of Us
windows are not DST-affected by construction). The canonical tables stay on
calendar days: this module is a consumer that takes its own start hour.

The features of a window are ``features/day.py``'s.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from riseup.preprocessing import schema

__all__ = [
    "HOURS",
    "STREAM_EPOCH_COLUMNS",
    "STREAM_EPOCH_LENGTH_S",
    "STREAM_INTERVAL_COLUMNS",
    "SLEEP_COLUMNS",
    "StreamDays",
    "VALID_DAY_COLUMNS",
    "VALID_DAY_EPOCH_COLUMNS",
    "check_day_start_hour",
    "main_sleep",
    "noon_valid_days",
    "stream_windows",
    "window_date",
]

#: Hours in a window.
HOURS: int = 24

#: The resolution a streamed day is built from: the hourly profile. The one built.
STREAM_EPOCH_LENGTH_S: int = 3600

#: What a stream reads of ``epochs`` and ``intervals``: the columns a window is made of. Its valid days, which a
#: detector's burn-in counts, are its own scored windows, so it reads nothing of ``daily``.
STREAM_EPOCH_COLUMNS: tuple[str, ...] = ("participant_id", "timestamp", "steps", "hr_avg", "wear_flag")
STREAM_INTERVAL_COLUMNS: tuple[str, ...] = ("participant_id", "night_date", "sleep_onset", "wake_time", "TST", "WASO",
                                            "night_qc_pass")

#: A window's main sleep (:func:`main_sleep`): onset and wake as hours since the window's start
#: (linear: a sleep begun before the start has a negative onset), and the two durations.
SLEEP_COLUMNS: tuple[str, ...] = ("onset_h", "wake_h", "TST", "WASO")

#: What :func:`noon_valid_days` reads of the hourly ``epochs``.
VALID_DAY_EPOCH_COLUMNS: tuple[str, ...] = ("participant_id", "timestamp", "wear_flag")
#: Columns of :func:`noon_valid_days`' result, in order.
VALID_DAY_COLUMNS: tuple[str, ...] = ("participant_id", "date", "worn_hours", "is_valid")

_HOUR = pd.Timedelta(1, "h")
_DAY = pd.Timedelta(1, "D")


@dataclasses.dataclass(frozen=True)
class StreamDays:
    """One participant's windows (module docstring). Arrays are row-aligned, one row per window.

    Attributes
    ----------
    participant_id : str
    day_start_hour : int
        The hour a window starts at.
    dates : pandas.DatetimeIndex
        Each window's date D at midnight, consecutive.
    steps, hr : numpy.ndarray
        ``(n, 24)`` float64, the hourly values, NaN where missing.
    wear : numpy.ndarray
        ``(n, 24)`` float64: 1.0 for ``wear_flag`` True, 0.0 for False, NaN where undetermined
        (``<NA>``, or no epoch).
    sleep : pandas.DataFrame
        :data:`SLEEP_COLUMNS`, one row per window, NaN where the window has no main sleep.
    worn_hours : numpy.ndarray
        ``(n,)`` int, the hours with ``wear_flag`` True.
    scored : numpy.ndarray
        ``(n,)`` bool: at least ``min_worn_hours`` worn hours.
    """

    participant_id: str
    day_start_hour: int
    dates: pd.DatetimeIndex
    steps: np.ndarray
    hr: np.ndarray
    wear: np.ndarray
    sleep: pd.DataFrame
    worn_hours: np.ndarray
    scored: np.ndarray

    def __len__(self) -> int:
        return len(self.dates)

    def starts(self) -> pd.DatetimeIndex:
        """Each window's start: ``day_start_hour`` on the day before its date."""
        return self.dates - _DAY + pd.Timedelta(self.day_start_hour, "h")


def check_day_start_hour(day_start_hour: int) -> int:
    """``day_start_hour`` as an ``int``, refused unless it is a whole hour from 0 to 23.

    The one check of a day start hour, which every consumer that starts its day away from midnight
    calls: this stream, and the deep-learning path (``segments.window_extent``, ``models.data.reader``).
    """
    if isinstance(day_start_hour, bool) or not isinstance(day_start_hour, (int, np.integer)) \
            or not 0 <= int(day_start_hour) < HOURS:
        raise ValueError(f"day_start_hour is a whole hour, 0 to 23, got {day_start_hour!r}")
    return int(day_start_hour)


def window_date(timestamps: pd.Series | pd.DatetimeIndex, *, day_start_hour: int) -> pd.DatetimeIndex:
    """The date of the window each instant falls in: the window dated D holds ``[D − 1 + h, D + h)``.

    An instant at exactly ``h`` on day D opens the window dated D + 1.
    """
    hour = check_day_start_hour(day_start_hour)
    stamps = pd.DatetimeIndex(timestamps)
    return (stamps - pd.Timedelta(hour, "h")).normalize() + _DAY


def _check_min_worn_hours(min_worn_hours: int) -> int:
    """``min_worn_hours`` as an ``int``, refused unless it is a whole number of hours from 1 to :data:`HOURS`."""
    if isinstance(min_worn_hours, bool) or not isinstance(min_worn_hours, (int, np.integer)) \
            or not 1 <= int(min_worn_hours) <= HOURS:
        raise ValueError(f"min_worn_hours is a whole number of hours, 1 to {HOURS}, got {min_worn_hours!r}")
    return int(min_worn_hours)


def noon_valid_days(epochs: pd.DataFrame, *, day_start_hour: int, min_worn_hours: int) -> pd.DataFrame:
    """Each participant's days, dated by :func:`window_date`, with their worn hours and whether each is valid.

    The one reduction of hourly wear to valid days: :func:`stream_windows` takes its ``worn_hours`` and
    ``scored`` from it, and a cohort's valid days are built from it one store shard at a time. An hour is worn
    when its ``wear_flag`` is True; ``False`` and ``<NA>`` (the source could not tell) are not worn. A day is
    valid with at least ``min_worn_hours`` worn hours.

    Parameters
    ----------
    epochs : pandas.DataFrame
        Hourly ``epochs`` rows of any number of participants: :data:`VALID_DAY_EPOCH_COLUMNS` at least,
        timestamps on the hour (naive local wall clock, as on the canonical tables), one row per participant and
        hour. A table that carries ``epoch_length_s`` must hold :data:`STREAM_EPOCH_LENGTH_S` throughout: the
        function counts hours, so it reads the hourly profile only.
    day_start_hour : int
        The hour a day starts (0-23). Required: it decides which day an hour belongs to.
    min_worn_hours : int
        A day is valid with at least this many worn hours (1-24). Required.

    Returns
    -------
    pandas.DataFrame
        :data:`VALID_DAY_COLUMNS`, one row per participant and day that holds at least one epoch row, sorted:
        ``participant_id`` (string), ``date`` (the day's date at midnight), ``worn_hours`` (int64) and
        ``is_valid`` (bool). A day with no epoch row has no row (absence is not a day without wear); a day
        whose rows are all unworn has ``worn_hours`` 0.

    Raises
    ------
    ValueError
        A missing column, a missing participant or timestamp, a timestamp off the hour, another resolution,
        two rows of one participant and hour, or an hour or count out of range.

    Examples
    --------
    A night-shift worker wears her tracker from noon on 4 May to 06:00 on 5 May, and again from 18:00 on 5 May
    to noon on 6 May. Noon to noon (``day_start_hour=12``), the days dated 5 and 6 May hold 18 worn hours each
    and are valid at 16; midnight to midnight, no calendar day reaches 16.
    """
    hour = check_day_start_hour(day_start_hour)
    need = _check_min_worn_hours(min_worn_hours)
    missing = [c for c in VALID_DAY_EPOCH_COLUMNS if c not in epochs.columns]
    if missing:
        raise ValueError(f"noon_valid_days reads {list(VALID_DAY_EPOCH_COLUMNS)} of epochs; missing {missing}")
    if "epoch_length_s" in epochs.columns:
        lengths = sorted({int(v) for v in pd.unique(epochs["epoch_length_s"].dropna())})
        if lengths and lengths != [STREAM_EPOCH_LENGTH_S]:
            raise ValueError(f"noon_valid_days counts hours of the {STREAM_EPOCH_LENGTH_S} s epochs; "
                             f"got epoch_length_s {lengths}")
    if epochs.empty:
        return pd.DataFrame({"participant_id": pd.array([], dtype="string"),
                             "date": pd.DatetimeIndex([], dtype="datetime64[ns]"),
                             "worn_hours": np.array([], dtype="int64"), "is_valid": np.array([], dtype=bool)})
    pid = schema.PARTICIPANT_ID_COLUMN
    if epochs[pid].isna().any():
        raise ValueError(f"{int(epochs[pid].isna().sum())} epochs rows have no {pid}")
    stamps = pd.DatetimeIndex(epochs["timestamp"])
    if stamps.hasnans:
        raise ValueError(f"{int(stamps.isna().sum())} epochs rows have no timestamp")
    if (stamps != stamps.floor("h")).any():
        raise ValueError("noon_valid_days reads hourly epochs on the hour; some timestamps are not")
    codes, people = pd.factorize(epochs[pid].astype("string"), sort=True)
    hour_of = stamps.to_numpy(dtype="datetime64[ns]").astype("datetime64[h]").astype("int64")
    keys = pd.DataFrame({"code": codes, "hour": hour_of})
    if keys.duplicated().any():
        raise ValueError(f"{int(keys.duplicated().sum())} epochs rows repeat a participant's hour: one row per "
                         "participant and hour")
    day = window_date(stamps, day_start_hour=hour).to_numpy(dtype="datetime64[ns]").astype("datetime64[D]")
    worn = epochs["wear_flag"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    counts = (pd.DataFrame({"code": codes, "day": day.astype("int64"), "worn": worn})
              .groupby(["code", "day"], sort=True)["worn"].sum())
    code_of = counts.index.get_level_values("code").to_numpy()
    worn_hours = counts.to_numpy(dtype="int64")
    return pd.DataFrame({
        "participant_id": pd.array(np.asarray(people, dtype=object)[code_of], dtype="string"),
        "date": pd.to_datetime(counts.index.get_level_values("day").to_numpy(), unit="D").astype("datetime64[ns]"),
        "worn_hours": worn_hours,
        "is_valid": worn_hours >= need,
    })


def main_sleep(intervals: pd.DataFrame, dates: pd.DatetimeIndex, *, day_start_hour: int) -> pd.DataFrame:
    """Each window's main sleep (module docstring): the night whose wake time falls in it, by :data:`SLEEP_COLUMNS`.

    Parameters
    ----------
    intervals : pandas.DataFrame
        One participant's ``intervals`` rows, :data:`STREAM_INTERVAL_COLUMNS` at least.
    dates : pandas.DatetimeIndex
        The windows' dates, consecutive.
    day_start_hour : int

    Returns
    -------
    pandas.DataFrame
        One row per window of ``dates``, in order; NaN where none.
    """
    out = pd.DataFrame(np.nan, index=range(len(dates)), columns=list(SLEEP_COLUMNS), dtype="float64")
    if intervals.empty or not len(dates):
        return out
    usable = intervals.loc[intervals["night_qc_pass"].astype("boolean").fillna(False).to_numpy(dtype=bool)
                           & intervals["wake_time"].notna().to_numpy(dtype=bool)]
    if usable.empty:
        return out
    wake = pd.DatetimeIndex(usable["wake_time"])
    usable = usable.assign(_date=window_date(wake, day_start_hour=day_start_hour),
                           _tst=pd.to_numeric(usable["TST"], errors="coerce"))
    first = dates[0]
    usable = usable.assign(_row=((usable["_date"] - first) / _DAY).astype("int64"))
    usable = usable.loc[(usable["_row"] >= 0) & (usable["_row"] < len(dates))]
    # The longer TST wins (nulls last), then the earlier wake: one main sleep per window.
    usable = usable.sort_values(["_row", "_tst", "wake_time"], ascending=[True, False, True], na_position="last",
                                kind="stable").drop_duplicates("_row", keep="first")
    if usable.empty:
        return out
    starts = pd.DatetimeIndex(usable["_date"]) - _DAY + pd.Timedelta(check_day_start_hour(day_start_hour), "h")
    rows = usable["_row"].to_numpy()
    onset = pd.DatetimeIndex(usable["sleep_onset"])
    woke = pd.DatetimeIndex(usable["wake_time"])
    out.loc[rows, "onset_h"] = ((onset - starts) / _HOUR).to_numpy(dtype="float64", na_value=np.nan)
    out.loc[rows, "wake_h"] = ((woke - starts) / _HOUR).to_numpy(dtype="float64", na_value=np.nan)
    out.loc[rows, "TST"] = pd.to_numeric(usable["TST"], errors="coerce").to_numpy(dtype="float64")
    out.loc[rows, "WASO"] = pd.to_numeric(usable["WASO"], errors="coerce").to_numpy(dtype="float64")
    return out


def stream_windows(epochs: pd.DataFrame, intervals: pd.DataFrame | None, *, day_start_hour: int,
                   min_worn_hours: int, epoch_length_s: int) -> StreamDays:
    """One participant's windows (module docstring): the hourly profile, the main sleep, the scored rule.

    Parameters
    ----------
    epochs : pandas.DataFrame
        One participant's ``epochs`` rows at ``epoch_length_s``, :data:`STREAM_EPOCH_COLUMNS` at
        least, timestamps on the hour.
    intervals : pandas.DataFrame or None
        The same participant's ``intervals`` rows (:data:`STREAM_INTERVAL_COLUMNS`); ``None`` or
        empty for none.
    day_start_hour : int
        The hour a window starts (0-23). Required.
    min_worn_hours : int
        A window is scored with at least this many hours of ``wear_flag`` True (1-24). Required.
    epoch_length_s : int
        The epochs' resolution: :data:`STREAM_EPOCH_LENGTH_S` is the one built.

    Raises
    ------
    ValueError
        Another resolution, a timestamp off the hour, an hour or count out of range, rows of two
        participants.
    """
    hour = check_day_start_hour(day_start_hour)
    if epoch_length_s != STREAM_EPOCH_LENGTH_S:
        raise ValueError(f"a streamed day is built from the hourly profile ({STREAM_EPOCH_LENGTH_S} s epochs); "
                         f"got epoch_length_s {epoch_length_s}")
    _check_min_worn_hours(min_worn_hours)
    pid = schema.PARTICIPANT_ID_COLUMN
    people = epochs[pid].dropna().astype(str).unique()
    if len(people) != 1:
        raise ValueError(f"stream_windows builds one participant's windows; got rows of {len(people)}")
    stamps = pd.DatetimeIndex(epochs["timestamp"])
    if (stamps != stamps.floor("h")).any():
        raise ValueError("a streamed day reads hourly epochs on the hour; some timestamps are not")
    dates_of = window_date(stamps, day_start_hour=hour)
    first, last = dates_of.min(), dates_of.max()
    dates = pd.date_range(first, last, freq="D")
    n = len(dates)
    row = ((dates_of - first) / _DAY).to_numpy(dtype="int64")
    starts = dates_of - _DAY + pd.Timedelta(hour, "h")
    col = ((stamps - starts) / _HOUR).to_numpy(dtype="int64")
    steps = np.full((n, HOURS), np.nan)
    hr = np.full((n, HOURS), np.nan)
    wear = np.full((n, HOURS), np.nan)
    steps[row, col] = pd.to_numeric(epochs["steps"], errors="coerce").to_numpy(dtype="float64", na_value=np.nan)
    hr[row, col] = pd.to_numeric(epochs["hr_avg"], errors="coerce").to_numpy(dtype="float64", na_value=np.nan)
    flag = epochs["wear_flag"].astype("boolean")
    wear[row, col] = np.where(flag.isna().to_numpy(), np.nan, flag.fillna(False).to_numpy(dtype=bool).astype(float))
    # The worn hours and the scored rule are the one reduction's; a window with no epoch row has neither.
    valid = noon_valid_days(epochs, day_start_hour=hour, min_worn_hours=min_worn_hours).set_index("date")
    worn = valid["worn_hours"].reindex(dates, fill_value=0).to_numpy(dtype="int64")
    scored = valid["is_valid"].reindex(dates, fill_value=False).to_numpy(dtype=bool)
    sleep = main_sleep(intervals if intervals is not None else pd.DataFrame(columns=STREAM_INTERVAL_COLUMNS),
                       dates, day_start_hour=hour)
    return StreamDays(participant_id=str(people[0]), day_start_hour=hour, dates=dates, steps=steps, hr=hr,
                      wear=wear, sleep=sleep, worn_hours=worn, scored=scored)
