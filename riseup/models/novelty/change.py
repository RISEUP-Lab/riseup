"""The change in the gap: how far a person's recent days sit from their usual, against how far people's usually do.

A slow illness may move a person's days a little for weeks, while no single day stands out. This module compares two
averages of one person's days instead of judging one day at a time::

    change = recent average / usual average - 1        (or their difference)
    score  = change / the normal size of such a change

**Words.** A **valid day** is one with enough worn hours (``windowing.stream.StreamDays.scored``) and a value of the
feature read. The **recent** days are the valid days among the last few, today included; the **usual** ones, the valid
days of a longer stretch that ended some time ago, so that a change in progress has not entered it
(:class:`Spans`). Neither reaches back past the day the detector last **learned afresh**
(:func:`learned_since`): a silence keeps what was learned, a record of the condition does not
(``models.novelty.scorer``, the restarts). The **normal size** of a change is how widely it varies over windows in
which nothing is known to happen, among people with about as long a usual (:class:`NormalSize`), since a short usual
is itself uncertain. It is measured by the median absolute deviation, so a few people who start from almost nothing, and
whose steps grow tenfold, do not set it.

**Online.** The change on day D reads days dated up to D and nothing later. Every function here gives a value for each
day at once, from running sums, so changing a day after D changes nothing on D or before.

**Two averages.** :func:`change` compares means, as a share of the usual (``relative``, for steps) or as a plain
difference (heart rate, sleep). :func:`rank_change` compares places: each recent day's mid-rank among the usual days,
averaged, less one half. It is the Mann-Whitney statistic of the two sets of days, so a few extreme days cannot move
it, and it is the same on any increasing scale.

**A planted fall** (:func:`fall`, :func:`plant`). To learn which settings find a decline, a known one is put into days
on which nothing happened: a share of each day's steps taken away, by the days left to a pretended record. The planted
days are returned as a new array and are the caller's to discard; nothing here is written anywhere.

Pure: arrays in, arrays out.
"""

from __future__ import annotations

import dataclasses
import typing as t

import numpy as np

from riseup.models.novelty import scorer

__all__ = [
    "FALL_SHAPES",
    "Gap",
    "NormalSize",
    "SD_PER_MAD",
    "SLOW_FALL",
    "Spans",
    "USUAL_BANDS",
    "change",
    "fall",
    "gap",
    "learned_since",
    "normal_size",
    "plant",
    "rank_change",
    "recent_average",
    "usual_band",
]

#: The bands of the usual's length, by their first number of valid days: 56 to 119, 120 to 239, and 240 or more.
USUAL_BANDS: tuple[int, ...] = (56, 120, 240)

#: The standard deviation of a normal curve over its median absolute deviation, as the population comparator scales it.
SD_PER_MAD: float = 1.4826

#: The slow fall, as ``(days from the record, share of steps taken away)``, linear between: nothing a year before, 2 %
#: at four months, 6 % at the record. Zhang et al. 2026 (doi:10.2196/93164) report, for people later diagnosed with
#: depression, about 2 % at four months before the diagnosis and 5.7 % at it, against a year before.
SLOW_FALL: tuple[tuple[int, float], ...] = ((-365, 0.0), (-120, 0.02), (0, 0.06))
#: The size the other shapes hold: the slow fall's at the record.
_FULL: float = SLOW_FALL[-1][1]
#: How long the plateau (and the steady fall) and the late fall last, in days before the record.
_PLATEAU_DAYS: int = 90
_LATE_DAYS: int = 28
#: The shapes of :func:`fall`. The uneven fall is the slow one made larger and given to some windows only
#: (:data:`UNEVEN_TIMES`, one in :data:`UNEVEN_ONE_IN`), which is the caller's to apply.
FALL_SHAPES: tuple[str, ...] = ("slow", "plateau", "late", "uneven", "steady")
UNEVEN_TIMES: float = 4.0
UNEVEN_ONE_IN: int = 4


@dataclasses.dataclass(frozen=True)
class Spans:
    """Which days are recent and which are usual, on any day D.

    Attributes
    ----------
    recent_days : int
        The recent days are dated D - ``recent_days`` + 1 to D.
    usual_ends : int
        The usual's last day is D - ``usual_ends``: at least ``recent_days``, so no day is in both.
    usual_days : int or None
        The usual's length, both ends in: it is dated D - ``usual_ends`` - ``usual_days`` + 1 to D - ``usual_ends``.
        ``None``: from the day the detector last learned afresh.
    min_recent, min_usual : int
        The fewest valid days each needs. With fewer there is no change on D.
    """

    recent_days: int
    usual_ends: int
    usual_days: int | None
    min_recent: int
    min_usual: int

    def __post_init__(self) -> None:
        for name in ("recent_days", "usual_ends", "usual_days", "min_recent", "min_usual"):
            value = getattr(self, name)
            if value is None and name == "usual_days":
                continue
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f"{name} is a whole number of days, at least 1, got {value!r}")
        if self.usual_ends < self.recent_days:
            raise ValueError(f"the usual ends {self.usual_ends} days ago, inside the {self.recent_days} recent days")
        if self.min_recent > self.recent_days:
            raise ValueError(f"{self.min_recent} valid days cannot be found among {self.recent_days}")
        if self.usual_days is not None and self.min_usual > self.usual_days:
            raise ValueError(f"{self.min_usual} valid days cannot be found among {self.usual_days}")


@dataclasses.dataclass(frozen=True)
class Gap:
    """A person's recent and usual days on each day D (:func:`gap`), one entry per day.

    Attributes
    ----------
    recent, usual : numpy.ndarray
        ``(n_days,)`` float64: the two averages, NaN with no day to average.
    n_recent, n_usual : numpy.ndarray
        ``(n_days,)`` int64: the valid days in each.
    enough : numpy.ndarray
        ``(n_days,)`` bool: both hold the fewest days :class:`Spans` asks for.
    """

    recent: np.ndarray
    usual: np.ndarray
    n_recent: np.ndarray
    n_usual: np.ndarray
    enough: np.ndarray


def learned_since(states: scorer.WindowStates) -> np.ndarray:
    """``(n_days,)`` int64: for each day, the first day of what the detector has learned, as a position among the days
    (``scorer.window_states`` over a person's consecutive days): the latest restart with nothing kept, on that day or
    before it, and 0 before the first.

    Examples
    --------
    Worn every day from day 0, no wear on days 50 to 69, and a record on day 200 whose dormancy ends on day 255: 0 up
    to day 255, the silence of days 50 to 69 included, and 256 from day 256 on.
    """
    restart = np.asarray(states.restart)
    at = np.where(restart == scorer.RESTART_AFRESH, np.arange(len(restart), dtype="int64"), 0)
    return np.maximum.accumulate(at) if len(at) else at


def _recent_bounds(n: int, since: np.ndarray, recent_days: int) -> tuple[np.ndarray, np.ndarray]:
    """Each day's recent days as a half-open range of positions, ``(r_lo, r_hi)``."""
    day = np.arange(n, dtype="int64")
    since = np.asarray(since, dtype="int64")
    if since.shape != (n,) or (since < 0).any() or (since > day).any():
        raise ValueError("since holds one position per day, none after its own day")
    return np.maximum(day + 1 - int(recent_days), since), day + 1


def _bounds(n: int, since: np.ndarray, spans: Spans) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Each day's recent and usual days as half-open ranges of positions, ``(r_lo, r_hi, u_lo, u_hi)``."""
    r_lo, r_hi = _recent_bounds(n, since, spans.recent_days)
    day, since = r_hi - 1, np.asarray(since, dtype="int64")
    u_hi = np.maximum(day - int(spans.usual_ends) + 1, 0)
    u_lo = since if spans.usual_days is None else np.maximum(u_hi - int(spans.usual_days), since)
    return r_lo, r_hi, np.minimum(u_lo, u_hi), u_hi


def gap(values: np.ndarray, valid: np.ndarray, since: np.ndarray, spans: Spans) -> Gap:
    """A person's two averages on each day (module docstring).

    Parameters
    ----------
    values : numpy.ndarray
        ``(n_days,)`` float64: one feature on the person's consecutive days, NaN where it has no value.
    valid : numpy.ndarray
        ``(n_days,)`` bool: the valid days. A valid day without a value is not counted.
    since : numpy.ndarray
        ``(n_days,)`` int64: the first day each day may look back to (:func:`learned_since`).
    spans : Spans
    """
    values = np.asarray(values, dtype="float64")
    if values.ndim != 1 or np.shape(valid) != values.shape:
        raise ValueError("values and valid hold one entry per day")
    use = np.asarray(valid, dtype=bool) & np.isfinite(values)
    count = np.concatenate([[0], np.cumsum(use)])
    total = np.concatenate([[0.0], np.cumsum(np.where(use, values, 0.0))])
    r_lo, r_hi, u_lo, u_hi = _bounds(len(values), since, spans)
    n_recent, n_usual = count[r_hi] - count[r_lo], count[u_hi] - count[u_lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        recent = np.where(n_recent > 0, (total[r_hi] - total[r_lo]) / n_recent, np.nan)
        usual = np.where(n_usual > 0, (total[u_hi] - total[u_lo]) / n_usual, np.nan)
    return Gap(recent=recent, usual=usual, n_recent=n_recent, n_usual=n_usual,
               enough=(n_recent >= int(spans.min_recent)) & (n_usual >= int(spans.min_usual)))


def recent_average(values: np.ndarray, valid: np.ndarray, since: np.ndarray, *, recent_days: int,
                   min_recent: int) -> np.ndarray:
    """``(n_days,)`` float64: the average over each day's recent days alone, NaN with fewer than ``min_recent`` valid
    ones. For a value that needs no usual, such as a day's place among other people
    (``models.novelty.population_reference``). ``values``, ``valid`` and ``since`` are :func:`gap`'s, and the recent
    days are those of :class:`Spans`."""
    values = np.asarray(values, dtype="float64")
    if values.ndim != 1 or np.shape(valid) != values.shape:
        raise ValueError("values and valid hold one entry per day")
    use = np.asarray(valid, dtype=bool) & np.isfinite(values)
    count = np.concatenate([[0], np.cumsum(use)])
    total = np.concatenate([[0.0], np.cumsum(np.where(use, values, 0.0))])
    lo, hi = _recent_bounds(len(values), since, recent_days)
    n = count[hi] - count[lo]
    return np.where(n >= int(min_recent), (total[hi] - total[lo]) / np.maximum(n, 1), np.nan)


def change(found: Gap, *, relative: bool) -> np.ndarray:
    """``(n_days,)`` float64: the recent average against the usual one, NaN on a day without enough of either.

    ``relative``: as a share of the usual, ``recent / usual - 1`` (NaN where the usual is not above 0); otherwise
    ``recent - usual``, in the feature's units.

    Examples
    --------
    6,650 steps a day over the recent days and 7,000 over the usual ones: -0.05, a fall of 5 %.
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        out = found.recent / found.usual - 1.0 if relative else found.recent - found.usual
        keep = found.enough & (found.usual > 0) if relative else found.enough
    return np.where(keep, out, np.nan)


def rank_change(values: np.ndarray, valid: np.ndarray, since: np.ndarray, spans: Spans,
                at: np.ndarray | None = None) -> np.ndarray:
    """The recent days' mean place among the usual ones, less one half (module docstring): 0 when they sit in the
    middle, -0.5 when every recent day is below every usual one.

    A recent day's place is ``P(usual < day) + P(usual = day) / 2``. The parameters are :func:`gap`'s, and ``at`` the
    positions of the days wanted (every day when ``None``). Every recent day is compared with every usual one once, and
    each day's answer is the sum over its own rectangle of that table, so many days cost little more than one.

    Returns
    -------
    numpy.ndarray
        ``(len(at),)`` float64, NaN on a day without enough of either.
    """
    values = np.asarray(values, dtype="float64")
    use = np.asarray(valid, dtype=bool) & np.isfinite(values)
    at = np.arange(len(values), dtype="int64") if at is None else np.asarray(at, dtype="int64")
    held = np.flatnonzero(use)
    x = values[held]
    lo_r, hi_r, lo_u, hi_u = (np.searchsorted(held, edge[at]) for edge in _bounds(len(values), since, spans))
    out = np.full(len(at), np.nan)
    keep = (hi_r - lo_r >= int(spans.min_recent)) & (hi_u - lo_u >= int(spans.min_usual))
    if not keep.any():
        return out
    lo_r, hi_r, lo_u, hi_u = (edge[keep] for edge in (lo_r, hi_r, lo_u, hi_u))
    top, left = lo_r.min(), lo_u.min()
    recent, usual = x[top:hi_r.max(), None], x[None, left:hi_u.max()]
    # Twice each place, in whole numbers: 2 above a usual day, 1 level with it, 0 below.
    twice = np.zeros((recent.shape[0] + 1, usual.shape[1] + 1), dtype="int32")
    twice[1:, 1:] = np.add(recent > usual, recent >= usual, dtype="int8")
    twice = twice.cumsum(axis=0, dtype="int32").cumsum(axis=1, dtype="int32")
    lo_r, hi_r, lo_u, hi_u = lo_r - top, hi_r - top, lo_u - left, hi_u - left
    total = twice[hi_r, hi_u] - twice[lo_r, hi_u] - twice[hi_r, lo_u] + twice[lo_r, lo_u]
    out[keep] = total / (2.0 * (hi_r - lo_r) * (hi_u - lo_u)) - 0.5
    return out


# --- the normal size ------------------------------------------------------------------------------------------------

def usual_band(n_usual: np.ndarray, bands: t.Sequence[int] = USUAL_BANDS) -> np.ndarray:
    """``int64``: each usual's band, its place in ``bands`` (the first number of valid days of each); -1 below the
    first."""
    return np.searchsorted(np.asarray(bands, dtype="int64"), np.asarray(n_usual), side="right") - 1


@dataclasses.dataclass(frozen=True)
class NormalSize:
    """How large a change is when nothing happens (:func:`normal_size`).

    Attributes
    ----------
    bands : tuple of int
        The usual's bands (:func:`usual_band`).
    size : numpy.ndarray
        ``(len(bands),)`` float64: :data:`SD_PER_MAD` times the changes' median absolute deviation from their median in
        each band (their standard deviation, were they normal), NaN with fewer than two.
    n_windows, n_people : numpy.ndarray
        ``(len(bands),)`` int64: the windows and the people behind each.
    """

    bands: tuple[int, ...]
    size: np.ndarray
    n_windows: np.ndarray
    n_people: np.ndarray

    def of(self, n_usual: np.ndarray) -> np.ndarray:
        """The normal size for each usual's length, NaN below the first band."""
        band = usual_band(n_usual, self.bands)
        return np.where(band >= 0, self.size[np.maximum(band, 0)], np.nan)

    def score(self, changes: np.ndarray, n_usual: np.ndarray) -> np.ndarray:
        """Each change in normal sizes."""
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.asarray(changes, dtype="float64") / self.of(n_usual)


def normal_size(changes: np.ndarray, n_usual: np.ndarray, people: np.ndarray, *,
                bands: t.Sequence[int] = USUAL_BANDS) -> NormalSize:
    """The normal size of a change, from one change per window in which nothing is known to happen.

    Parameters
    ----------
    changes : numpy.ndarray
        ``(n_windows,)`` float64; a window without a change (NaN) is left out.
    n_usual : numpy.ndarray
        ``(n_windows,)`` int: the valid days in each window's usual.
    people : numpy.ndarray
        ``(n_windows,)``: whose window each is, for the count of people.
    bands : sequence of int
        The first number of valid days of each band, increasing.
    """
    bands = tuple(int(b) for b in bands)
    if not bands or list(bands) != sorted(set(bands)):
        raise ValueError(f"bands are increasing numbers of valid days, got {bands!r}")
    changes, people = np.asarray(changes, dtype="float64"), np.asarray(people)
    band = np.where(np.isfinite(changes), usual_band(n_usual, bands), -1)
    size = np.full(len(bands), np.nan)
    n_windows, n_people = np.zeros(len(bands), dtype="int64"), np.zeros(len(bands), dtype="int64")
    for k in range(len(bands)):
        mine = band == k
        n_windows[k], n_people[k] = int(mine.sum()), len(np.unique(people[mine]))
        if n_windows[k] > 1:
            size[k] = SD_PER_MAD * float(np.median(np.abs(changes[mine] - np.median(changes[mine]))))
    return NormalSize(bands=bands, size=size, n_windows=n_windows, n_people=n_people)


# --- the planted fall -----------------------------------------------------------------------------------------------

def fall(shape: str, days_before: np.ndarray, *, size: float) -> np.ndarray:
    """The share of a day's steps a planted fall takes away, by the days left to the pretended record.

    ======== ==================================================================================
    slow     :data:`SLOW_FALL`: from nothing a year before, to 2 % at four months, to 6 % at the record
    plateau  6 % through the last 90 days
    late     6 % through the last 28 days
    uneven   the slow fall, four times as large (the caller gives it to one window in four)
    steady   a little more each day over the last 90 days, from nothing to 6 % at the record
    ======== ==================================================================================

    Parameters
    ----------
    shape : str
        One of :data:`FALL_SHAPES`.
    days_before : numpy.ndarray
        Days from each day to the record: 1 is the day before it. Nothing falls on the record's day or after it
        (0 and below), nor before the shape begins.
    size : float
        How many times the published size: 1 is the table above, 0.5 half of it. The share never exceeds 1.
    """
    if shape not in FALL_SHAPES:
        raise ValueError(f"a fall's shape is one of {FALL_SHAPES}, got {shape!r}")
    if not float(size) >= 0.0:
        raise ValueError(f"a fall's size is at least 0, got {size!r}")
    before = np.asarray(days_before, dtype="float64")
    if shape in ("slow", "uneven"):
        knots, shares = zip(*SLOW_FALL)
        share = np.interp(-before, knots, shares) * (UNEVEN_TIMES if shape == "uneven" else 1.0)
    elif shape == "steady":
        share = np.interp(-before, (-_PLATEAU_DAYS, 0), (0.0, _FULL))
    else:
        share = np.where(before <= (_PLATEAU_DAYS if shape == "plateau" else _LATE_DAYS), _FULL, 0.0)
    return np.where(before >= 1, np.minimum(share * float(size), 1.0), 0.0)


def plant(values: np.ndarray, record: int, shape: str, *, size: float) -> np.ndarray:
    """A new array: ``values`` (one person's consecutive days) with a :func:`fall` before the day at position
    ``record``, which may lie one past the last day. A day without a value stays without one."""
    values = np.asarray(values, dtype="float64")
    return values * (1.0 - fall(shape, int(record) - np.arange(len(values), dtype="int64"), size=size))
