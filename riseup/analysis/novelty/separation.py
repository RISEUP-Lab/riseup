"""The separation: how often a start's strongest score is stronger than that of a window in which nothing happened.

The measures of ``analysis.novelty.measures`` ask whether an alarm was raised, at a budget of false alarms. A detector
whose scores rise a little before a start, but seldom up to its threshold, then looks like one whose scores do not
move. The separation compares the scores themselves. Each scored start is given its **strongest score**, the highest
over its hot days, whether or not it raised an alarm, and so is a window to compare it with. The **separation** is the
probability that the score of a start taken at random is higher than that of a window taken at random, a tie counting as
one half: 0.5 when the detector cannot tell them apart, 1 when it always can. It is the area under the receiver
operating characteristic curve over windows, never over days.

It is read against two kinds of window:

- **the pseudo-episodes** (:func:`against_pseudo_episodes`): the start's hot days on its matched control's record
  (``Layout.pairs``), which cancel the calendar and not what sets the cases apart from other people at all times;
- **the case's own ordinary windows** (:func:`against_own_windows`), which cancel the person and not the calendar: as
  long as the hot window, every day cold, sharing no day, their last day in the same band of days learned
  (``analysis.novelty.within_person.LEARNED_BANDS``) as the hot window's. Up to :data:`OWN_WINDOWS` are drawn at random
  for each start, and they share its one weight.

**The score** is the policy's statistic run with no alarm (``analysis.novelty.alarms.free_statistic``): what the
threshold is set on, without the silence after an alarm. So a separation reads no threshold and belongs to no budget.

**The same days on both sides.** The highest of many scores is higher than the highest of few by luck alone. So a start
and its window are read only on the days, counted back from their ends, on which both have a score, and which are hot
for the start. A start's strongest score is therefore read again for each of its windows.

**Who is left out.** A start without a window, or none of whose windows shares a scored day with it, enters no
comparison, and is counted by reason (:attr:`Compared.left_out`).

**Resampling.** Each start weighs 1, shared equally among its windows, on both sides. A draw that gives a start's case a
weight gives it to the start and to its windows (:meth:`Compared.draws`), so the intervals come from the case draws of
every other measure.

It concludes nothing and chooses nothing. Pure: arrays in, arrays out.
"""

from __future__ import annotations

import dataclasses
import math
import typing as t

import numpy as np
import pandas as pd

from riseup.analysis import bootstrap

if t.TYPE_CHECKING:
    from riseup.analysis.novelty.layout import Layout

__all__ = [
    "NO_CONTROL",
    "NO_OWN_WINDOW",
    "NO_SHARED_DAY",
    "OWN_DRAWS",
    "OWN_WINDOWS",
    "Compared",
    "against_own_windows",
    "against_pseudo_episodes",
    "ordinary_windows",
]

#: The most ordinary windows read for one start.
OWN_WINDOWS: int = 5
#: The seed stream of the ordinary windows: ``(seed, OWN_DRAWS, the case, the record's date)``.
OWN_DRAWS: str = "novelty-own-windows"
#: Why a start is left out: it holds no matched control; its case has no ordinary window in the band; or no window of
#: its has a score on a day on which the start has one.
NO_CONTROL: str = "no_control"
NO_OWN_WINDOW: str = "no_own_window"
NO_SHARED_DAY: str = "no_shared_scored_day"
#: Draws weighted at a time, so that memory holds a few hundred rows of weights and not every draw's.
_BLOCK_DRAWS: int = 200


@dataclasses.dataclass(frozen=True)
class Compared:
    """The windows compared, one entry for each start and window of its.

    Attributes
    ----------
    start : numpy.ndarray
        ``(K,)`` int64: the start, a row of ``Layout.starts``.
    score, reference : numpy.ndarray
        ``(K,)`` float64: the strongest score of the start and of the window, over the days on which both have one.
    weight : numpy.ndarray
        ``(K,)`` float64: 1 over the number of the start's windows, so each start weighs 1 on both sides.
    left_out : dict
        The starts that enter no comparison, ``{reason: (n,) int64}``, rows of ``Layout.starts``.
    """

    start: np.ndarray
    score: np.ndarray
    reference: np.ndarray
    weight: np.ndarray
    left_out: dict[str, np.ndarray]

    @property
    def starts(self) -> np.ndarray:
        """The starts compared, each once, ascending."""
        return np.unique(self.start)

    def value(self) -> float:
        """The separation (module docstring), 0 to 1; NaN with nothing to compare.

        Examples
        --------
        Starts of 0.9 and 0.6 against windows of 0.6 and 0.3: of the four comparisons the start is stronger in three
        and level in one, so the separation is 3.5 / 4 = 0.875.
        """
        return float(self._read(self.weight[None, :])[0]) if len(self.start) else math.nan

    def draws(self, start_weights: np.ndarray) -> np.ndarray:
        """``(B,)``: the separation under each draw's weights of the starts (``(B, S)``), NaN where a draw holds none of
        the starts compared."""
        blocks = [self._read(start_weights[b:b + _BLOCK_DRAWS][:, self.start] * self.weight)
                  for b in range(0, len(start_weights), _BLOCK_DRAWS)] if len(self.start) else []
        return np.concatenate(blocks) if blocks else np.full(len(start_weights), np.nan)

    def _read(self, weights: np.ndarray) -> np.ndarray:
        """The separation under each row of ``weights`` (``(B, K)``), an entry's weight on both sides."""
        order = np.argsort(self.reference, kind="stable")
        ranked = self.reference[order]
        up_to = np.zeros((len(weights), len(order) + 1))               # the windows' weight below each place
        np.cumsum(weights[:, order], axis=1, out=up_to[:, 1:])
        below = up_to[:, np.searchsorted(ranked, self.score, side="left")]
        level = up_to[:, np.searchsorted(ranked, self.score, side="right")]
        total = up_to[:, -1]
        won = (weights * (below + level) / 2.0).sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(total > 0, won / np.where(total > 0, total, 1.0) ** 2, np.nan)


def ordinary_windows(cold: np.ndarray, length: int, rng: np.random.Generator) -> np.ndarray:
    """The last day of each ordinary window, as a column: ``length`` cold days in a row, no day in two windows.

    Each run of cold days holds as many windows as fit, end to end from a random day among the days left over. From its
    first day, every person's first window would end after the same length of learning.

    Parameters
    ----------
    cold : numpy.ndarray
        ``(T,)`` bool: a person's cold days.
    length : int
        The windows' length, at least 1.
    rng : numpy.random.Generator
    """
    edges = np.flatnonzero(np.diff(np.r_[False, cold, False].astype("int8")))
    ends = [lo + int(rng.integers((hi - lo) % length + 1)) + length * np.arange(1, (hi - lo) // length + 1) - 1
            for lo, hi in zip(edges[::2], edges[1::2]) if hi - lo >= length]
    return np.concatenate(ends).astype("int64") if ends else np.zeros(0, dtype="int64")


def _back(statistic: np.ndarray, rows: np.ndarray, last: np.ndarray, width: int) -> np.ndarray:
    """``(N, width)``: the scores of the windows ending on the columns ``last`` of the people ``rows``, the last day
    first; NaN on a day off the grid."""
    cols = last[:, None] - np.arange(width)[None, :]
    on = (cols >= 0) & (cols < statistic.shape[1])
    out = np.full(cols.shape, np.nan)
    out[on] = statistic[np.broadcast_to(rows[:, None], cols.shape)[on], cols[on]]
    return out


def _hot_scores(layout: Layout, statistic: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each start's scores on its hot days, by days back from the end of its hot window (``(S, width)``, the last day
    first; NaN on a day not hot or not scored); its person's row; and the column of the window's last day."""
    starts = layout.starts
    row = starts["row"].to_numpy(dtype="int64")
    last = starts["anchor_col"].to_numpy(dtype="int64") - 1
    width = int(starts["hot_pre"].max()) if len(starts) else 0
    item = layout.hot.item()
    back = last[item] + layout.series.first_day[row[item]] - layout.hot.days
    hot = np.zeros((len(starts), width), dtype=bool)
    hot[item, back] = True
    return np.where(hot, _back(statistic, row, last, width), np.nan), row, last


def _strongest(own: np.ndarray, other: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The highest score of each row of ``own`` and ``other`` (``(N, width)`` each) over the days on which both have
    one, and whether there is such a day."""
    both = ~np.isnan(own) & ~np.isnan(other)
    held = both.any(axis=1)
    return (np.where(both, own, -np.inf).max(axis=1, initial=-np.inf),
            np.where(both, other, -np.inf).max(axis=1, initial=-np.inf), held)


def _compared(start: np.ndarray, score: np.ndarray, reference: np.ndarray, reason: np.ndarray,
              reasons: tuple[str, ...]) -> Compared:
    """The comparisons, each start's weight shared among its own; ``reason`` is each start's place in ``reasons``, -1
    for a start compared."""
    windows = np.bincount(start, minlength=len(reason))
    return Compared(start=start, score=score, reference=reference, weight=1.0 / windows[start],
                    left_out={name: np.flatnonzero(reason == k) for k, name in enumerate(reasons)})


def against_pseudo_episodes(layout: Layout, statistic: np.ndarray) -> Compared:
    """Each start against its pseudo-episode, the same dates on its matched control's record; a start with several
    controls against each, sharing its weight.

    Parameters
    ----------
    layout : Layout
        With its starts' hot days; one without pairs placed compares no start.
    statistic : numpy.ndarray
        ``(P, T)``: the score of each day (``alarms.free_statistic``), NaN on a day without one.
    """
    own, row, last = _hot_scores(layout, statistic)
    none = np.zeros(0, dtype="int64")
    start, control = (none, none) if layout.pairs is None else (layout.pairs.start, layout.pairs.control)
    first = layout.series.first_day
    ends = last[start] + first[row[start]] - first[control]
    score, reference, held = _strongest(own[start], _back(statistic, control, ends, own.shape[1]))
    reason = np.zeros(len(own), dtype="int64")
    reason[start] = 1
    reason[start[held]] = -1
    return _compared(start[held], score[held], reference[held], reason, (NO_CONTROL, NO_SHARED_DAY))


def against_own_windows(layout: Layout, statistic: np.ndarray, *, seed: int) -> Compared:
    """Each start against up to :data:`OWN_WINDOWS` ordinary windows of its own case (module docstring).

    The windows lie on the person's stored days. Their draw follows from the seed, the case and the record's date alone,
    so every detector read on the same labels is given the same windows in the same order. The first that share a scored
    day with the start are read.

    Parameters
    ----------
    layout : Layout
        With its starts' hot days and each day's band of days learned (``Layout.learned_band``).
    statistic : numpy.ndarray
        As :func:`against_pseudo_episodes`'.
    seed : int
        The experiment's bootstrap seed.
    """
    if layout.learned_band is None:
        raise ValueError("this layout holds no band of days learned (Layout.learned_band): build it with "
                         "analysis.novelty.layout.build")
    own, row, last = _hot_scores(layout, statistic)
    people = np.asarray(layout.people.astype(str))
    record = pd.DatetimeIndex(layout.starts["anchor"]).strftime("%Y-%m-%d")
    length = layout.starts["hot_pre"].to_numpy(dtype="int64")
    start, score, reference = [], [], []
    reason = np.full(len(row), -1, dtype="int64")
    for i, r in enumerate(row):
        rng = bootstrap.draw_seed(seed, OWN_DRAWS, people[r], record[i])
        band = layout.learned_band[r]
        ends = ordinary_windows(layout.cold[r], int(length[i]), rng) if length[i] > 0 else np.zeros(0, dtype="int64")
        ends = rng.permutation(ends[band[ends] == band[np.clip(last[i], 0, len(band) - 1)]])
        mine, its, held = _strongest(np.broadcast_to(own[i], (len(ends), own.shape[1])),
                                     _back(statistic, np.full(len(ends), r), ends, own.shape[1]))
        read = np.flatnonzero(held)[:OWN_WINDOWS]
        if not read.size:
            reason[i] = int(len(ends) > 0)
        start.append(np.full(read.size, i, dtype="int64"))
        score.append(mine[read])
        reference.append(its[read])
    joined = [np.concatenate(part) if part else np.zeros(0) for part in (start, score, reference)]
    return _compared(joined[0].astype("int64"), joined[1], joined[2], reason, (NO_OWN_WINDOW, NO_SHARED_DAY))
