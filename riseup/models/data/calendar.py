"""The calendar a day's reconstruction is conditioned on, and the night of a day: both from its start alone.

The day tokeniser's reconstruction head is told the calendar, and its encoder is not, so the token need not
spend capacity on what the calendar already says. Everything here
is computed from a window's start (``window_start_ns``, naive local time, in every reader batch): nothing is
read, and torch is not imported.

**What v1 carries, and what it leaves out.** :data:`DAY_COVARIATES` holds the day of week, a weekend flag for
each calendar date the day covers, and the seasonal phase. Workday flags would also need public
holidays, and those need where a participant lives, which no contract file holds; a day length needs a
latitude, and a DST flag a timezone; a device model is ``source``, which is a description of a cohort, not
a covariate. Each would be one more entry of :data:`COVARIATE_FUNCTIONS`.
"""

from __future__ import annotations

import typing as t

import numpy as np
import pandas as pd

from riseup.models import schema

#: The clock hours of a day's **night** block: 22:00 to 08:00, ten hours. Read for the coverage
#: vector and the training mask's forced-night block.
NIGHT_CLOCK_HOURS: frozenset[int] = frozenset((*range(22, 24), *range(0, 8)))

#: Nanoseconds in an hour, for a window start's clock hour.
_NS_PER_HOUR: int = 3_600 * 1_000_000_000


def _first_and_last_dates(window_start_ns: t.Sequence[int] | np.ndarray) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """The calendar date a one-day window starts on, and the one it ends on (its last instant's)."""
    start = pd.DatetimeIndex(np.asarray(window_start_ns, dtype="datetime64[ns]"))
    last = start + pd.Timedelta(1, "D") - pd.Timedelta(1, "ns")
    return start.normalize(), last.normalize()


def _dow(dates: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    angle = 2 * np.pi * dates.dayofweek.to_numpy() / 7
    return np.cos(angle), np.sin(angle)


def _season(dates: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    # The seasonal phase turns once a mean year: the contract's one definition of its days.
    angle = 2 * np.pi * dates.dayofyear.to_numpy() / schema.PERSON_YEAR_DAYS
    return np.cos(angle), np.sin(angle)


#: Each covariate, by name, from ``(first_date, last_date)``: the date the day starts on and the date it ends
#: on (``D - 1`` and ``D`` for a noon day dated D; both D's own date for a midnight one). The day of week and
#: the season are the date the day ends on; the weekend flags are one per date, because "Friday night into
#: Saturday" and "Sunday night into Monday" are different nights.
COVARIATE_FUNCTIONS: dict[str, t.Callable[[pd.DatetimeIndex, pd.DatetimeIndex], np.ndarray]] = {
    "dow_cos": lambda first, last: _dow(last)[0],
    "dow_sin": lambda first, last: _dow(last)[1],
    "weekend_first": lambda first, last: (first.dayofweek.to_numpy() >= 5).astype(np.float64),
    "weekend_last": lambda first, last: (last.dayofweek.to_numpy() >= 5).astype(np.float64),
    "season_cos": lambda first, last: _season(last)[0],
    "season_sin": lambda first, last: _season(last)[1],
}

#: The covariates a day carries, in order: the reconstruction head's covariate vector.
DAY_COVARIATES: tuple[str, ...] = tuple(COVARIATE_FUNCTIONS)


def day_covariates(window_start_ns: t.Sequence[int] | np.ndarray) -> np.ndarray:
    """``(n, len(DAY_COVARIATES))`` float32: each one-day window's calendar, from its start."""
    first, last = _first_and_last_dates(window_start_ns)
    columns = [COVARIATE_FUNCTIONS[name](first, last) for name in DAY_COVARIATES]
    return np.stack(columns, axis=1).astype(np.float32) if len(first) else np.zeros((0, len(DAY_COVARIATES)), np.float32)


def clock_hours(window_start_ns: t.Sequence[int] | np.ndarray, *, epochs_per_day: int) -> np.ndarray:
    """``(n, epochs_per_day)`` int: the clock hour each hourly slot of a one-day window starts at.

    Raises
    ------
    ValueError
        A grid other than hourly, or a window that does not start on the hour.
    """
    if epochs_per_day != 24:
        raise ValueError(f"the day calendar is hourly (24 slots a day), got {epochs_per_day} slots")
    start = np.asarray(window_start_ns, dtype=np.int64)
    if (start % _NS_PER_HOUR).any():
        raise ValueError("a window that does not start on the hour has no clock-hour slots")
    first_hour = (start // _NS_PER_HOUR) % 24
    return (first_hour[:, None] + np.arange(epochs_per_day)[None, :]) % 24


def night_mask(window_start_ns: t.Sequence[int] | np.ndarray, *, epochs_per_day: int) -> np.ndarray:
    """``(n, epochs_per_day)`` bool: the slots of each window in the night block (:data:`NIGHT_CLOCK_HOURS`)."""
    hours = clock_hours(window_start_ns, epochs_per_day=epochs_per_day)
    return np.isin(hours, sorted(NIGHT_CLOCK_HOURS))


__all__ = [
    "COVARIATE_FUNCTIONS",
    "DAY_COVARIATES",
    "NIGHT_CLOCK_HOURS",
    "clock_hours",
    "day_covariates",
    "night_mask",
]
