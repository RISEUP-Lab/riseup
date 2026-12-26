"""The within-person reference: a case's hot days against their own cold days, at the same length of learning.

A detector judges a day against the person's own past, and it starts learning again after every record of the
condition. How often it alarms therefore depends on how long it has been learning: with 50 past days the most unusual
day possible ranks at 99.0 %, with 500 at 99.9 %, so a threshold between the two is out of reach of a detector that
has just started. A case's hot days tend to come late in a stretch of learning, before the record that ends it, and
many of their cold days early in one. Comparing the two as they stand can give a ratio above 1 for a person to whom
nothing happened. The reference therefore compares a hot day only with cold days **of the same person and of the same
band of days learned** (:data:`LEARNED_BANDS`), pooled as a Mantel-Haenszel ratio
(``metrics.episodes.mantel_haenszel_ratio``) whose strata are person and band. A hot day whose band holds no cold day of
the person enters neither sum.

**Days learned** (:func:`days_learned`): the person's valid days (``alarms.DaySeries.valid``), those of a dormancy
apart, dated before the day and since the detector last learned afresh: since the start of the record, or since the end
of the dormancy after a record of the condition, whether or not that dormancy held a valid day
(``models.novelty.scorer.window_states``, the restarts it calls afresh). A silence starts a new burn-in and keeps what
was learned, so it does not reset the count. It reads the valid days and the record dates alone, so it is the same for
every detector, whatever reference window it remembers.

Every hot and every cold day counts, with a score or without, as in the other measures: a day without a score is not in
alarm, in the band it falls in.

**The same comparison for other days of a control's life** (:func:`window_days`, :func:`window_counts`): a study may
name windows of the matched controls' days (``outcomes.control_windows``: the weeks before an exam, say) and ask
whether the detector alarms more on them. Their cold days then stand in place of the hot days, against the person's
other cold days of the same band, or against those of them outside a second kind of window.

Pure: arrays in, arrays out.
"""

from __future__ import annotations

import dataclasses
import math
import typing as t

import numpy as np
import pandas as pd

from riseup.analysis.metrics import episodes
from riseup.preprocessing import schema

if t.TYPE_CHECKING:
    from riseup.analysis.novelty.alarms import DaySeries
    from riseup.analysis.novelty.layout import Layout

__all__ = [
    "LEARNED_BANDS",
    "LEARNED_LABELS",
    "Counts",
    "WindowDays",
    "band_of",
    "case_counts",
    "cold_by_band",
    "control_counts",
    "days_learned",
    "scored_by_band",
    "window_counts",
    "window_days",
    "windows_held",
]

#: The bands of days learned, by their first day: under 90, 90 to 179, 180 to 364, 365 to 729, and 730 or more. Chosen
#: on simulated people to whom nothing happens, never on a detector's results: narrow where a rank gains resolution
#: fastest, so that learning longer does not pass for a warning, and wide enough that most hot days have a cold day in
#: their band.
LEARNED_BANDS: tuple[int, ...] = (0, 90, 180, 365, 730)
#: The bands' names, as a row's ``stratum`` writes them after ``days_learned=``.
LEARNED_LABELS: tuple[str, ...] = tuple(
    f"{lo}+" if i + 1 == len(LEARNED_BANDS) else f"{lo}-{LEARNED_BANDS[i + 1] - 1}"
    for i, lo in enumerate(LEARNED_BANDS))

_PID = schema.PARTICIPANT_ID_COLUMN
#: A (person's row, day) as one number, in the order of the rows and then of the days: ``row * _ROW + column``.
_ROW = np.int64(1) << np.int64(32)


def days_learned(series: DaySeries, records: pd.DataFrame | None) -> np.ndarray:
    """``(P, T + 1)`` integers: the days the detector has learned from when each day opens (module docstring), the last
    column for every day past the grid.

    Parameters
    ----------
    series : alarms.DaySeries
        The people's valid and dormant days. A person without a valid day has learned from none.
    records : pandas.DataFrame or None
        The record dates the detectors were run with (``participant_id``, ``label_start``: the task's ``anchors``
        events). Each opens a dormancy, so learning starts again from it. ``None`` for none: only the dormant days the
        series marks then reset the count, and a dormancy without a valid day would go unseen.

    Examples
    --------
    Valid every day, with a record on day 100 and a dormancy to day 156: 0 on day 0, 99 on day 99, 0 on days 100 to 157,
    1 on day 158. Had the days 20 to 49 no valid day, a silence: 20 on days 20 to 50, 21 on day 51.
    """
    n_people, n_days = series.restart.shape
    whole = np.int16 if n_days < np.iinfo("int16").max else np.int32
    before = np.zeros((n_people, n_days + 1), dtype=whole)
    if series.valid is None:
        return before
    dormant = np.zeros_like(series.valid) if series.dormant is None else series.dormant
    np.cumsum(series.valid & ~dormant, axis=1, dtype=whole, out=before[:, 1:])
    reset = np.zeros((n_people, n_days + 1), dtype=bool)
    reset[:, :n_days] = dormant
    if records is not None and len(records):
        row = series.people.get_indexer(records[_PID].astype(str))
        day = pd.DatetimeIndex(records["label_start"]).values.astype("datetime64[D]").astype("int64")
        row, day = row[row >= 0], day[row >= 0]
        col = day - series.first_day[row]
        on = (col >= 0) & (col <= n_days)
        reset[row[on], col[on]] = True
    # What had been counted by the latest reset (the counts never fall, so the largest is the latest).
    return before - np.maximum.accumulate(np.where(reset, before, 0), axis=1)


def band_of(learned: np.ndarray) -> np.ndarray:
    """Each count of days learned's band, its place in :data:`LEARNED_BANDS` (int8)."""
    band = np.zeros(np.shape(learned), dtype="int8")
    for first in LEARNED_BANDS[1:]:                         # a byte a day at a time, over a whole layout's days
        band += np.asarray(learned) >= first
    return band


def _bands(layout: Layout) -> np.ndarray:
    if layout.learned_band is None:
        raise ValueError("this layout holds no band of days learned (Layout.learned_band): build it with "
                         "analysis.novelty.layout.build")
    return layout.learned_band


def _placed(layout: Layout, rows: np.ndarray, days: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each (person's row, day number)'s column and band, and whether the column is on the grid."""
    col = days - layout.series.first_day[rows]
    n_days = layout.series.n_days
    band = _bands(layout)[rows, np.clip(col, 0, n_days)]
    return col, band, (col >= 0) & (col < n_days)


def _tally(n_people: int, rows: np.ndarray, band: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """``(P, bands)`` float64: how many days (or their weights) each person holds in each band."""
    k = len(LEARNED_BANDS)
    return np.bincount(rows * k + band, weights=weights, minlength=n_people * k).reshape(n_people, k).astype("float64")


def _on_grid(layout: Layout, days: np.ndarray) -> np.ndarray:
    """``(P, bands)`` float64: each person's days marked in ``days`` (``(P, T)`` bool), by band."""
    band = _bands(layout)[:, :-1]
    return np.stack([(days & (band == k)).sum(axis=1) for k in range(len(LEARNED_BANDS))], axis=1).astype("float64")


def cold_by_band(layout: Layout) -> np.ndarray:
    """``(P, bands)`` float64: every cold day of each person (``Layout.cold_days``), by band. A cold day past the grid
    is in the band reached at its end; one before the person's first window, where nothing has been learned, in the
    first."""
    out = _on_grid(layout, layout.cold)
    if layout.cold_beyond is not None and len(layout.cold_beyond):
        rows, first, last = layout.cold_beyond.T
        out += _tally(layout.n_people, rows, _bands(layout)[rows, -1], (last - first + 1).astype("float64"))
    out[:, 0] += layout.cold_days - out.sum(axis=1)
    return out


def scored_by_band(layout: Layout, scored: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The cases' scored hot days and scored cold days, by band (``(P, bands)`` float64 each): :class:`Counts`' ``hot``
    and ``cold`` over the days ``scored`` marks (``(P, T)`` bool) alone, a day off the grid never scored. An alarm fires
    only on a scored day, so the days in alarm are :func:`case_counts`'."""
    cold = _on_grid(layout, layout.cold & scored & layout.has_start[:, None])
    if layout.hot is None:                                                          # no scored start: no hot day
        return np.zeros_like(cold), cold
    rows = layout.starts["row"].to_numpy(dtype="int64")[layout.hot.item()]
    col, band, on = _placed(layout, rows, layout.hot.days)
    on[on] = scored[rows[on], col[on]]
    return _tally(layout.n_people, rows[on], band[on]), cold


@dataclasses.dataclass(frozen=True)
class Counts:
    """The reference's counts, ``(P, bands)`` float64 each: ``hot`` days and those of them in alarm (``hot_alarm``),
    ``cold`` days and those of them in alarm (``cold_alarm``); 0 for a person the reference is not read on."""

    hot_alarm: np.ndarray
    hot: np.ndarray
    cold_alarm: np.ndarray
    cold: np.ndarray

    @property
    def compared(self) -> np.ndarray:
        """``(P,)`` bool: the people with a hot and a cold day in one band, those the ratio is read on."""
        return ((self.hot > 0) & (self.cold > 0)).any(axis=1)

    @property
    def hot_share(self) -> float:
        """The share of the hot days whose band holds a cold day of the person: those that enter the ratio."""
        total = float(self.hot.sum())
        return float(self.hot[self.cold > 0].sum()) / total if total else math.nan

    def ratio(self) -> float:
        """The reference (``metrics.episodes.mantel_haenszel_ratio`` over person and band).

        Raises
        ------
        ValueError
            No band of a person holds a hot day and a cold day in alarm.
        """
        return episodes.mantel_haenszel_ratio(*(v.ravel() for v in (self.hot_alarm, self.hot, self.cold_alarm,
                                                                    self.cold)))

    def draws(self, weights: np.ndarray) -> np.ndarray:
        """``(B,)``: the ratio under each draw's people weights (``(B, P)``), NaN where a draw has no denominator."""
        total = np.where(self.hot + self.cold > 0, self.hot + self.cold, 1.0)
        above = weights @ (self.hot_alarm * self.cold / total).sum(axis=1)
        below = weights @ (self.cold_alarm * self.hot / total).sum(axis=1)
        return np.where(below > 0, above / np.where(below > 0, below, 1.0), np.nan)


def case_counts(layout: Layout, alarm: np.ndarray, *, cold: np.ndarray | None = None) -> Counts:
    """The cases' counts: each start's hot days against the case's cold days.

    Parameters
    ----------
    layout : Layout
    alarm : numpy.ndarray
        ``(P, T)`` bool: the days in alarm.
    cold : numpy.ndarray, optional
        :func:`cold_by_band` of the layout, where the caller holds it; counted here when ``None``.
    """
    rows = layout.starts["row"].to_numpy(dtype="int64")[layout.hot.item()]
    cases = layout.has_start[:, None]
    return _counts(layout, alarm, rows, layout.hot.days, (cold_by_band(layout) if cold is None else cold) * cases,
                   alarm & layout.cold & cases)


def control_counts(layout: Layout, alarm: np.ndarray, *, cold: np.ndarray | None = None) -> Counts:
    """The matched controls' counts: the days of each control's pseudo-episodes, each day once, against their other cold
    days. Nothing is known to happen to a control on those days, so their ratio should lie near 1: a check of the
    reference, in no conclusion. The people the false alarms are counted on (``Layout.controls``) alone.

    The parameters are :func:`case_counts`'.
    """
    pairs = layout.pairs
    read = np.zeros(layout.n_people, dtype=bool)
    rows = days = np.zeros(0, dtype="int64")
    if pairs is not None and len(pairs):
        read[pairs.control] = True
        read &= layout.controls
        counts = layout.hot.counts[pairs.start]
        at = np.repeat(layout.hot.indptr[pairs.start], counts) + (
            np.arange(int(counts.sum()), dtype="int64") - np.repeat(np.cumsum(counts) - counts, counts))
        both = np.unique(np.column_stack([np.repeat(pairs.control, counts), layout.hot.days[at]]), axis=0)
        rows, days = both[read[both[:, 0]]].T
    every = (cold_by_band(layout) if cold is None else cold) * read[:, None]
    found = _counts(layout, alarm, rows, days, every, alarm & layout.cold & read[:, None])
    # A pseudo-episode's days are the control's cold days (layout.PAIR_REFUSALS): they leave the days compared with.
    return dataclasses.replace(found, cold=found.cold - found.hot, cold_alarm=found.cold_alarm - found.hot_alarm)


def _counts(layout: Layout, alarm: np.ndarray, rows: np.ndarray, days: np.ndarray, cold: np.ndarray,
            cold_alarm: np.ndarray) -> Counts:
    col, band, on = _placed(layout, rows, days)
    n = layout.n_people
    return Counts(hot_alarm=_tally(n, rows[on], band[on], alarm[rows[on], col[on]].astype("float64")),
                  hot=_tally(n, rows, band), cold_alarm=_on_grid(layout, cold_alarm), cold=cold)


@dataclasses.dataclass(frozen=True)
class WindowDays:
    """The days a reading of the controls' windows compares (:func:`window_days`), one entry per day, no day twice.

    Attributes
    ----------
    rows, cols : numpy.ndarray
        ``(N,)`` int64: the person's row and the day's column on their grid, negative or past its end for a day off it.
    band : numpy.ndarray
        ``(N,)``: the day's band of days learned.
    inside : numpy.ndarray
        ``(N,)`` bool: a day of the windows. The others are the days compared with.
    windows : numpy.ndarray
        ``(P,)`` int64: how many of each person's windows are behind the ratio, those holding a day whose band holds a
        day compared with.
    """

    rows: np.ndarray
    cols: np.ndarray
    band: np.ndarray
    inside: np.ndarray
    windows: np.ndarray


def _cold_dates(layout: Layout) -> tuple[np.ndarray, np.ndarray]:
    """``(row, column)`` of every cold day of the people the false alarms are counted on, each once: those on the grid,
    and those before and past it by their dates."""
    if layout.cold_before is None or layout.cold_beyond is None:
        raise ValueError("this layout does not date the cold days off its grid (Layout.cold_before, "
                         "Layout.cold_beyond): build it with analysis.novelty.layout.build")
    rows, cols = np.nonzero(layout.cold & layout.controls[:, None])
    spans = np.concatenate([layout.cold_before, layout.cold_beyond])
    row, first, last = spans[layout.controls[spans[:, 0]]].T
    length = last - first + 1
    step = np.arange(int(length.sum()), dtype="int64") - np.repeat(np.cumsum(length) - length, length)
    return (np.concatenate([rows.astype("int64"), np.repeat(row, length)]),
            np.concatenate([cols.astype("int64"), np.repeat(first, length) + step]))


def _ends(layout: Layout, windows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The windows of the layout's people: each one's row, first and last day (as ``row * _ROW + column``)."""
    row = layout.people.get_indexer(windows[_PID].astype(str)).astype("int64")
    held = row >= 0
    row = row[held]
    base = row * _ROW - layout.series.first_day[row]
    first, last = (pd.DatetimeIndex(windows[c]).values.astype("datetime64[D]").astype("int64")[held] + base
                   for c in ("window_start", "window_end"))
    return row, first, last


def _inside(day: np.ndarray, first: np.ndarray, last: np.ndarray) -> np.ndarray:
    """Whether each day lies in a window: more windows have opened by it than have ended before it."""
    return np.searchsorted(np.sort(first), day, side="right") > np.searchsorted(np.sort(last), day, side="left")


def _holding(n_people: int, row: np.ndarray, first: np.ndarray, last: np.ndarray, day: np.ndarray) -> np.ndarray:
    """``(P,)`` int64: how many of each person's windows hold one of the days."""
    day = np.sort(day)
    holds = np.searchsorted(day, last, side="right") > np.searchsorted(day, first, side="left")
    return np.bincount(row[holds], minlength=n_people)


def windows_held(layout: Layout, windows: pd.DataFrame) -> np.ndarray:
    """``(P,)`` int64: how many of each person's windows (``participant_id``, ``window_start``, ``window_end``) hold a
    cold day of theirs from their first stored window on, the days ``measures.around_events`` counts inside a window; 0
    for a person the false alarms are not counted on (``Layout.controls``)."""
    rows, cols = _cold_dates(layout)
    on = cols >= 0
    return _holding(layout.n_people, *_ends(layout, windows), rows[on] * _ROW + cols[on])


def window_days(layout: Layout, windows: pd.DataFrame, *, left_out: pd.DataFrame | None = None) -> WindowDays:
    """The days a reading of the controls' windows compares: the cold days inside the windows, and the same people's
    cold days outside them.

    The people are those the false alarms are counted on (``Layout.controls``). A day of a window that is not cold is
    not read, on either side. A cold day off the grid is dated like any other, in the band :func:`cold_by_band` counts
    it in: before the person's first stored window, the first band; past their last, the band reached there.

    Parameters
    ----------
    layout : Layout
    windows : pandas.DataFrame
        ``participant_id``, ``window_start``, ``window_end`` (both days included), of any people. A day inside two
        windows is read once.
    left_out : pandas.DataFrame, optional
        Windows whose days are not compared with. They take nothing from the days inside ``windows``, which they may
        overlap: the windows before an exam lie among the days near one.

    Examples
    --------
    Cold on days 1 to 100, with a window over days 41 to 50 and days 31 to 51 and 81 to 90 left out: the 10 days of the
    window are compared with 90 others, and once the days left out are taken away, with days 1 to 30, 52 to 80 and 91 to
    100, 69 days.
    """
    rows, cols = _cold_dates(layout)
    day = rows * _ROW + cols
    row, first, last = _ends(layout, windows)
    inside = _inside(day, first, last)
    keep = np.ones(len(day), dtype=bool)
    if left_out is not None:
        keep = inside | ~_inside(day, *_ends(layout, left_out)[1:])
    rows, cols, day, inside = rows[keep], cols[keep], day[keep], inside[keep]
    band = _bands(layout)[rows, np.clip(cols, 0, layout.series.n_days)]
    compared = inside & (_tally(layout.n_people, rows[~inside], band[~inside])[rows, band] > 0)
    return WindowDays(rows=rows, cols=cols, band=band, inside=inside,
                      windows=_holding(layout.n_people, row, first, last, day[compared]))


def window_counts(layout: Layout, alarm: np.ndarray, days: WindowDays) -> Counts:
    """The controls' counts with the windows' days in place of the hot days (:func:`window_days`): a detector the windows
    do not set off gives a ratio near 1. In no conclusion.

    Parameters
    ----------
    layout : Layout
    alarm : numpy.ndarray
        ``(P, T)`` bool: the days in alarm. No alarm lies off the grid.
    days : WindowDays
    """
    on = (days.cols >= 0) & (days.cols < layout.series.n_days)
    lit = np.zeros(len(days.rows), dtype=bool)
    lit[on] = alarm[days.rows[on], days.cols[on]]

    def tally(keep: np.ndarray) -> np.ndarray:
        return _tally(layout.n_people, days.rows[keep], days.band[keep])

    return Counts(hot_alarm=tally(days.inside & lit), hot=tally(days.inside), cold_alarm=tally(~days.inside & lit),
                  cold=tally(~days.inside))
