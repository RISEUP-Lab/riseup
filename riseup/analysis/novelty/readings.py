"""The readings of a chosen detector on a set of people.

Once the selection data have chosen a configuration and calibrated its threshold
(:mod:`.calibrate`), the detector -- a :class:`Detector`: the configuration, the threshold, the
quiet period -- is read on every scored subset: its alarms are fixed, and each reading counts
something about them. **Readings never choose**: nothing here is read back by a choice.

:func:`read` gives one subset's readings, rows of :data:`READING_COLUMNS`, each with a percentile interval
over people-resampling draws (``analysis.bootstrap.stratified_cluster_weights``, the strata: holds a scored
start or not), where the reading is a ratio of per-person sums. A reading whose own people (the start holders for a
reading on the starts, the controls for one on its cold days) hold no stratum of two or more has NaN bounds, since no draw
can differ from them (``analysis.bootstrap.can_vary``):

- **on the starts**, for the task's own starts (reading ``primary``) and every
  reading's (its own hit stretches at the primary threshold): ``sensitivity`` (at lead 0, and at leads
  of at least 1, 7, 14 and 28 days), each against its two chance floors -- ``chance_analytic``
  (``metrics.episodes.chance_analytic``, *p* the share of scored, non-frozen windows that alarmed, *L* each
  start's scored, non-frozen windows in its stretch at that lead: the windows an alarm could fall on; read only
  where every stretch at that lead is at most *R* calendar days, ``metrics.episodes.analytic_floor_applies``, and
  otherwise NaN with a ``note`` naming floor (b)) and
  ``chance_time_shift`` with its p-value ``chance_time_shift_p`` (each person's alarms over their scored,
  non-frozen windows shifted circularly as a series, :data:`SURROGATE_DRAWS` seeded draws, read by
  ``analysis.permutation.permutation_p_value``); ``lead_time_median``;
  ``unwinnable_share`` (no scored window in the stretch) and ``sensitivity_winnable`` among the rest;
  ``burn_in_share`` (of the winnable, the stretch begins before the burn-in ends: by the stretch's first day
  the detector had scored no window since its latest burn-in, or had no record yet); ``shortened_starts``
  and ``emptied_starts`` (a record inside the stretch); and ``chance_rate_matched``, floor (a) at the
  start holders' pooled alarm rate on their own scored, non-frozen cold windows, at every lead, with
  ``holder_cold_alarm_ratio``, that rate over the controls' (a reading of how far the holders' rate moves floor (a),
  not a better floor: floor (b) is already matched to each person's own alarms; :data:`RATE_MATCHED_NOTE`); and
  ``chance_position_matched``, floor (a) with each window's own rate: each start's chance the sum, over its stretch's
  scored, non-frozen windows, of the alarm rate on the subset's scored, non-frozen cold windows at the same number of
  days since the latest burn-in ended (:data:`POSITION_BANDS`), capped at 1 (:data:`POSITION_NOTE`): the floor that
  holds where a detector alarms more or less often at some points of its run;
- **on the matched pseudo-episodes** (reading :data:`PSEUDO`), where the
  caller passes them (``pseudo``: each calendar-matched control's copy of a case's hot window, moved onto days cold
  for them, ``analysis.novelty.profiles.pseudo_starts``): the same rows as a start set, at the primary threshold, its
  time-shift surrogate drawn on a seed stream of its own so no other set's draws move. Nothing happens on these
  stretches, so their ``sensitivity`` is an empirical chance level matched to the starts in calendar time and record
  position: read against the floors, it says whether the floors hold on this root (:data:`PSEUDO_NOTE`);
- **by anchor year**: the primary starts' ``sensitivity`` at lead 0 and both floors per calendar year
  of their anchors, ``stratum`` ``anchor_year=<YYYY>`` (:data:`ANCHOR_YEAR`), every year present;
- **on the cold days**: ``false_alarm_rate`` per population (``controls``, the calibration's, and ``cases``;
  ``everyone``; with and without a scored start, overall and in the controls), ``false_alarm_people_share``,
  ``cold_days_scored_share`` and ``false_alarm_rate_scored`` (per scored cold person-year: the silence
  readings), the rate by time since the burn-in ended, and, where the caller gives the task's
  ``reset_after_days``, the controls' ``false_alarm_rate`` by the days since the latest bridged gap ended
  (``stratum`` ``days_since_gap=<band>``, :data:`SINCE_GAP`, :func:`_gap_bands`):
  what bridging a gap instead of restarting costs in false alarms;
- **at the lenient budget and every secondary budget** (``calibrate.Downstream.secondary``, each row's ``budget`` its
  value, ``calibrate.budget_names`` its name): the sensitivity, both floors at lead 0 (floor (b) shifting that
  budget's alarms by the subset's same draws) and the rate at the threshold the selection data calibrated to that
  budget, the configuration fixed (a budget above 365.25 / *R* noted unreachable by construction,
  ``metrics.episodes.budget_note``; one no candidate keeps, :data:`UNREACHED_NOTE`);
- **the diagnostics** (readings only, ``stratum`` the bin): *z*'s
  null distribution and lag-1 to lag-7 autocorrelation on the controls' cold days and the top tenth's share of the
  false alarms (:func:`_null_rows`), the controls' false-alarm rate by month (:func:`_month_rows`), and the primary
  hits' lead-time histogram against a random alarm's (:func:`_timing_rows`);
- **the gate**: the share of scored windows withheld from the reference, and the longest runs of them.

**A detector with no burn-in** (the population comparator, writes ``burn_in`` 0 on
every processed window): for a person whose rows hold no burn-in window, the days since the latest burn-in ended
count from the person's first processed window, the first column of their grid (:func:`_since_burn_in`), and so does
the search for a bridged gap; the rows that read them carry :data:`NO_BURN_IN_NOTE`.

Beside them: :func:`aligned` (the mean daily score on the days around the anchor, against cold days),
:func:`posthoc` (each
feature's and domain's own readings, a feature or domain *firing* when its unusualness reaches
:data:`FIRE_LEVEL`) and :func:`score_contrast` (a round's scores on the hit stretches against the same
people's cold days, no choice involved).
"""

from __future__ import annotations

import dataclasses
import math
import typing as t

import numpy as np
import pandas as pd

from riseup.analysis import bootstrap, permutation
from riseup.analysis.metrics import episodes
from riseup.analysis.novelty import alarms, calibrate
from riseup.analysis.novelty.calibrate import Configuration, Downstream, Selection, threshold_at
from riseup.analysis.novelty.layout import Layout
from riseup.models import schema as models_schema

__all__ = [
    "ALIGNED_DAYS",
    "ANCHOR_YEAR",
    "BRIDGED_GAP_DAYS",
    "FIRE_LEVEL",
    "HOLDER_RATIO_NOTE",
    "LEADS",
    "NO_HOLDER_RATE_NOTE",
    "GAP_NOTE",
    "NO_BURN_IN_NOTE",
    "NO_RATE_NOTE",
    "NO_START_NOTE",
    "POPULATIONS",
    "POSTHOC_COLUMNS",
    "POSITION_BANDS",
    "POSITION_NOTE",
    "PRIMARY",
    "PSEUDO",
    "PSEUDO_NOTE",
    "RATE_MATCHED_NOTE",
    "READING_COLUMNS",
    "SINCE_BURN_IN",
    "SINCE_GAP",
    "SINCE_GAP_STRATUM",
    "SURROGATE_DRAWS",
    "UNREACHED_NOTE",
    "Detector",
    "aligned",
    "curve",
    "detector",
    "posthoc",
    "read",
    "score_contrast",
]

#: A feature or domain *fires* on a window when its unusualness reaches this, fixed a priori.
FIRE_LEVEL: float = 0.95
#: The time-shift surrogate's draws (floor (b)).
SURROGATE_DRAWS: int = 200
#: The leads a secondary sensitivity asks of a hit, in days.
LEADS: tuple[int, ...] = (1, 7, 14, 28)
#: The days either side of the anchor the aligned table spans.
ALIGNED_DAYS: int = 90
#: The bands of days since a burn-in ended that the false alarms are counted in: [0, 90), …, [365, ∞).
SINCE_BURN_IN: tuple[int, ...] = (0, 90, 180, 365)
#: The bands of days since the latest burn-in ended in which ``chance_position_matched`` reads the alarm rate: [0, 30),
#: [30, 60), [60, 90), [90, 180), [180, 365) and [365, ∞). Fixed a priori; finest at the start of a run, where a
#: detector just out of its burn-in alarms least (its accumulated statistic starts at 0).
POSITION_BANDS: tuple[int, ...] = (0, 30, 60, 90, 180, 365)
#: A *bridged gap* is a run of at least this many calendar days with no
#: processed window after which the next window is neither a restart nor frozen. Under a task whose
#: ``reset_after_days`` is at most this, every such run restarts the detector, so none is bridged; under a longer
#: one, every run from this many days up to it is. Fixed here, not read from the task.
BRIDGED_GAP_DAYS: int = 28
#: The bands of days since the latest bridged gap ended: [0, 30), [30, 90), [90, 365) and [365, ∞), then
#: ``none`` (no bridged gap since the latest restart, or a day before the person's first processed window).
SINCE_GAP: tuple[int, ...] = (0, 30, 90, 365)
#: The ``stratum`` key of those rows: ``days_since_gap=0-30``, ``30-90``, ``90-365``, ``365-plus``, ``none``.
SINCE_GAP_STRATUM: str = "days_since_gap"
#: People a block at a time in :func:`_gap_bands` (memory, not the result: a few int32 grids of a block).
GAP_BLOCK: int = 500
#: The lags, in calendar days, at which *z*'s autocorrelation on the controls' cold days is read.
Z_LAGS: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7)
#: The quantiles of *z* on the controls' cold days read (a calibrated *z* is standard normal there).
Z_QUANTILES: tuple[float, ...] = (0.05, 0.5, 0.95)
#: The share of the controls' people, most false alarms first, whose share of the false alarms is read.
TOP_SHARE: float = 0.1
#: How many bins of equal width the lead-time histogram has over the longest stretch (8: for example a week each
#: over a 56-day stretch).
LEAD_BINS: int = 8
#: The people whose cold days the month rows date a block at a time (memory, not the result).
MONTH_BLOCK: int = 2_000
#: The reading name of the task's own starts.
PRIMARY: str = "primary"
#: The reading name of the calendar-matched pseudo-episodes: a start set on which nothing happens.
PSEUDO: str = "pseudo_episodes"
#: How the pseudo-episodes' ``sensitivity`` is read (its rows' ``note``).
PSEUDO_NOTE: str = ("the chosen detector at its threshold on the calendar-matched controls' pseudo-episodes (each a "
                    "case's hot window moved onto days cold for its control): nothing happens there, so this is an "
                    "empirical chance level matched in calendar time and record position, chosen on nothing; near "
                    "chance_analytic and chance_time_shift, the floors hold on this root")
#: The false-alarm populations: ``controls`` is the calibration's (the primary count), ``cases`` the secondary one; the
#: others are development diagnostics.
POPULATIONS: tuple[str, ...] = ("controls", "cases", "everyone", "without_start", "controls_with_start",
                                "controls_without_start")

#: One reading: the subset it is read on, the start set (``primary`` or a ``readings`` entry's labelling), the
#: population, the budget the threshold was calibrated to, the lead a hit must have, the stratum of the start set
#: it is read on (null for the whole set; ``anchor_year=<YYYY>`` for one calendar year of the anchors), the metric,
#: its value, its percentile interval (NaN where none is drawn), the count it is over (starts, or people) and a
#: note saying why a value is missing where the reason is not plain from the row (null otherwise). The contract
#: with the record and the runner: a headline reads the rows with ``stratum`` null.
READING_COLUMNS: list[str] = ["task_set", "reading", "population", "budget", "lead_days", "stratum", "metric",
                              "value", "ci_low", "ci_high", "n", "note"]
#: The note of a reading over no scored start.
NO_START_NOTE: str = "no scored start in this set"
#: The note of a secondary budget the selection data's calibration reaches with no candidate (``calibrate.threshold_at``).
UNREACHED_NOTE: str = calibrate.UNREACHED_NOTE
#: The note of an analytic floor with no alarm rate to read (no scored, non-frozen window).
NO_RATE_NOTE: str = "no scored, non-frozen window to take an alarm rate over"
#: The note of a rate-matched reading with no rate to read (the start holders have no scored, non-frozen cold window).
NO_HOLDER_RATE_NOTE: str = "no scored, non-frozen cold window among the start holders to take their alarm rate over"
#: How ``chance_rate_matched`` is read.
RATE_MATCHED_NOTE: str = ("floor (a) at the start holders' pooled alarm rate on their scored, non-frozen cold windows, "
                          "which include their post-episode days after a reset: a reading of how much the holders' "
                          "rate moves floor (a), not a better floor; floor (b), chance_time_shift, is already the "
                          "per-person rate-matched comparator")
#: How ``chance_position_matched`` is read.
POSITION_NOTE: str = ("floor (a) with each window's own rate: per start, the sum over its stretch's scored, non-frozen "
                      "windows of the alarm rate on the subset's scored, non-frozen cold windows in the same band of days "
                      "since the latest burn-in ended, capped at 1; above chance_analytic and chance_time_shift where the "
                      "stretches sit where the detector alarms more often than its average, so those floors sit low")
#: How the rows by days since a bridged gap are read.
GAP_NOTE: str = ("per cold person-year of the controls' cold days (every cold day, scored or not, as the headline rate "
                 "counts them), by the days since the latest bridged gap ended: a run of at least 28 days with no "
                 "processed window after which the next window was neither a restart nor frozen, counted only since "
                 "the latest restart; none: no such gap since it, or a day before the first processed window; the "
                 "bands' false alarms and cold days add up to the headline rate's")
#: What a row reading the time since a burn-in says where some person's rows hold no burn-in window (module docstring).
NO_BURN_IN_NOTE: str = ("a person whose rows hold no burn-in window (a detector with none, such as the population "
                        "comparator) is read from their first processed window: their days since the latest burn-in "
                        "ended, and their bridged gaps, count from it")
#: How ``holder_cold_alarm_ratio`` is read.
HOLDER_RATIO_NOTE: str = ("the start holders' pooled alarm rate on their scored, non-frozen cold windows (post-episode "
                          "days included) over the controls' on the same kind of window")
#: The null rows' note where the controls has no scored, non-frozen cold day with a *z*.
NO_NULL_Z_NOTE: str = "no scored, non-frozen cold day of the controls with a z"
#: The null rows' note of an autocorrelation with fewer than two pairs of days, or none that vary.
NO_PAIRS_NOTE: str = "fewer than two pairs of the controls' scored cold days this far apart, or none that vary"
#: The null rows' note where the controls raised no false alarm.
NO_FALSE_ALARM_NOTE: str = "no false alarm in the controls"
#: The month rows' note: their denominators are the cold days on each person's grid.
ON_GRID_NOTE: str = ("per cold person-year of the controls' cold days on the grid that month (from each person's first "
                     "stored window on); the headline rate also counts the cold days before it")
#: The timing rows' note where no start is hit.
NO_HIT_NOTE: str = "no hit to place"
#: The ``stratum`` of a reading over one calendar year of the anchors: ``anchor_year=<YYYY>``.
ANCHOR_YEAR: str = "anchor_year"
#: One post-hoc reading: a feature's or a domain's.
POSTHOC_COLUMNS: list[str] = ["task_set", "kind", "name", "metric", "value", "ci_low", "ci_high", "n"]

_NAN = float("nan")


@dataclasses.dataclass(frozen=True)
class Detector:
    """A chosen detector (module docstring): its configuration, its threshold at the strict budget and *R*, and what
    the selection data calibrated: the candidate grid and every other budget's threshold, read off the same
    calibration with the configuration fixed (``secondary``: ``{budget: its threshold}``, ``None`` unreachable; the
    lenient budget first where it differs from the strict, then the experiment's secondary budgets in its order,
    ``calibrate.Downstream.secondary``). Keyed by value: the budgets' values differ (``calibrate.parse_grid``)."""

    configuration: Configuration
    threshold: float
    quiet_period: int
    budget: float
    grid: np.ndarray
    secondary: dict[float, float | None]

    def thresholds(self) -> dict[float, float | None]:
        """Each budget's threshold, the strict first, then the lenient and the secondary budgets: what every measure
        is read at."""
        return {float(self.budget): float(self.threshold),
                **{float(b): t for b, t in self.secondary.items() if float(b) != float(self.budget)}}

    def record(self) -> dict[str, t.Any]:
        """The decision rule a kept round records, without the population and subsets the caller adds."""
        return {"rule": "alarm_policy", "policy": self.configuration.policy.record(),
                "top_m": int(self.configuration.m), "threshold": float(self.threshold),
                "quiet_period_days": int(self.quiet_period), "budget": float(self.budget)}


def detector(selection: Selection, downstream: Downstream) -> Detector:
    """The detector a selection chose, with every other budget's threshold read off the same calibration: the
    lenient budget's, then each secondary budget's (``calibrate.threshold_at``, the configuration fixed; ``None``
    where no candidate keeps the budget). A secondary budget changes nothing the selection chose."""
    chosen = selection.chosen
    secondary = {}
    for budget in downstream.budgets.values():
        if float(budget) == float(downstream.budget) or float(budget) in secondary:
            continue
        k = threshold_at(chosen, budget)
        secondary[float(budget)] = None if k is None else float(chosen.grid[k])
    return Detector(configuration=chosen.configuration, threshold=float(chosen.threshold),
                    quiet_period=downstream.quiet_period, budget=downstream.budget, grid=chosen.grid,
                    secondary=secondary)


# --- the arithmetic on one layout -------------------------------------------------------------------------------


def _alarms(layout: Layout, det: Detector, threshold: float) -> np.ndarray:
    return alarms.alarm_days(layout.series, det.configuration.policy, det.configuration.m, threshold,
                             quiet_period=det.quiet_period)


def _flag(layout: Layout, name: str) -> np.ndarray:
    grid = layout.flags.get(name)
    return np.zeros(layout.series.restart.shape, dtype=bool) if grid is None else grid == 1.0


def _scored(layout: Layout, det: Detector) -> np.ndarray:
    """``(P, T)``: the windows the detector's statistic has a value on and that are not frozen."""
    return ~np.isnan(layout.series.values[det.configuration.policy.statistic(det.configuration.m)]) & \
        ~_flag(layout, "frozen")


def _prefix(mask: np.ndarray) -> np.ndarray:
    out = np.zeros((mask.shape[0], mask.shape[1] + 1), dtype="int64")
    np.cumsum(mask, axis=1, out=out[:, 1:])
    return out


def _count(prefix: np.ndarray, rows: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """The marked days in each ``[lo, hi]`` (both in, clipped to the grid; 0 for an empty window)."""
    n_days = prefix.shape[1] - 1
    a = np.clip(lo, 0, n_days)
    b = np.clip(hi + 1, 0, n_days)
    return np.where(b > a, prefix[rows, np.maximum(b, a)] - prefix[rows, a], 0)


def _next(mask: np.ndarray) -> np.ndarray:
    """``(P, T + 1)``: the first marked column at or after each column (``T`` for none)."""
    n_days = mask.shape[1]
    cols = np.where(mask, np.arange(n_days)[None, :], n_days)
    out = np.full((mask.shape[0], n_days + 1), n_days, dtype="int64")
    out[:, :n_days] = np.minimum.accumulate(cols[:, ::-1], axis=1)[:, ::-1]
    return out


def _first_in(nxt: np.ndarray, rows: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """The first marked column in each ``[lo, hi]``; −1 for none."""
    n_days = nxt.shape[1] - 1
    a = np.clip(lo, 0, n_days)
    first = nxt[rows, a]
    return np.where((hi >= lo) & (first <= np.minimum(hi, n_days - 1)) & (hi >= 0), first, -1)


@dataclasses.dataclass(frozen=True)
class _StartCounts:
    """Per start: the hit's first column (−1 none), whether winnable, whether the stretch begins
    before the burn-in ends, the hits at each lead, the stretch's calendar days and its scored, non-frozen windows
    at each lead."""

    rows: np.ndarray
    first: np.ndarray
    winnable: np.ndarray
    early: np.ndarray
    lead_hit: dict[int, np.ndarray]
    lead_days: dict[int, np.ndarray]
    lead_scored: dict[int, np.ndarray]
    shortened: np.ndarray


def _start_counts(layout: Layout, alarm: np.ndarray, scored: np.ndarray) -> _StartCounts:
    s = layout.starts
    rows = s["row"].to_numpy(dtype="int64")
    lo, hi = s["lo"].to_numpy(dtype="int64"), s["hi"].to_numpy(dtype="int64")
    anchor = s["anchor_col"].to_numpy(dtype="int64")
    nxt = _next(alarm)
    first = _first_in(nxt, rows, lo, hi)
    scored_prefix = _prefix(scored)
    winnable = _count(scored_prefix, rows, lo, hi) > 0
    # Ready on a day: a scored window at or before it with no scorer reset after that window.
    n_days = alarm.shape[1]
    cols = np.arange(n_days)[None, :]
    last_scored = np.maximum.accumulate(np.where(scored, cols, -1), axis=1)
    last_reset = np.maximum.accumulate(np.where(layout.series.restart, cols, -1), axis=1)
    ready = last_scored > last_reset
    at = np.clip(lo, 0, n_days - 1)
    early = winnable & ~np.where((lo >= 0) & (lo < n_days), ready[rows, at], False)
    lead_hit, lead_days, lead_scored = {}, {}, {}
    for lead in (0, *LEADS):
        top = np.minimum(hi, anchor - lead)
        lead_hit[lead] = _first_in(nxt, rows, lo, top) >= 0
        lead_days[lead] = np.maximum(top - lo + 1, 0)
        lead_scored[lead] = _count(scored_prefix, rows, lo, top)
    return _StartCounts(rows=rows, first=first, winnable=winnable, early=early, lead_hit=lead_hit,
                        lead_days=lead_days, lead_scored=lead_scored, shortened=s["shortened"].to_numpy(dtype=bool))


@dataclasses.dataclass
class _Draws:
    """People-resampling weights over one layout's people, ``(B, P)``, the interval level, and each person's id and
    stratum (holds a start or not), to tell whether a reading's draws can vary."""

    weights: np.ndarray
    alpha: float
    people: np.ndarray
    strata: np.ndarray

    def varies(self, read: np.ndarray) -> bool:
        """Whether a draw can differ on the people ``read`` (a mask over the people, or their positions, repeats
        allowed): ``bootstrap.can_vary`` over them and their strata."""
        read = np.asarray(read)
        at = np.flatnonzero(read) if read.dtype == bool else read.astype("int64")
        return bootstrap.can_vary(self.people[at], self.strata[at])

    def interval(self, fn: t.Callable[[np.ndarray], float], read: np.ndarray | None = None) -> tuple[float, float]:
        """The percentile interval of ``fn`` over the draws; NaN with no draw, or where none can differ on the people
        the reading reads: ``read``, or the ``read`` attribute the reading's builder sets (:func:`_reads`)."""
        read = getattr(fn, "read", None) if read is None else read
        if read is None:
            raise TypeError("an interval names the people its reading reads (read=, or the reading's read attribute)")
        if self.weights.shape[0] == 0 or not self.varies(read):
            return _NAN, _NAN
        values = []
        for w in self.weights:
            try:
                values.append(fn(w))
            except (ValueError, ZeroDivisionError):
                values.append(_NAN)
        return bootstrap.percentile_interval(np.asarray(values), self.alpha)


def _people_draws(layout: Layout, strata: np.ndarray, bootstrap_n: int, rng: np.random.Generator,
                  alpha: float) -> _Draws:
    """``bootstrap_n`` draws over the layout's people within ``strata`` (none where there is nobody)."""
    people = np.asarray(layout.people.astype(str))
    strata = np.asarray(strata).astype("int64")
    weights = (bootstrap.stratified_cluster_weights(people, strata, int(bootstrap_n), rng)
               if bootstrap_n > 0 and len(people) else np.zeros((0, len(people))))
    return _Draws(weights=weights, alpha=float(alpha), people=people, strata=strata)


def _reads(fn, read: np.ndarray):
    """``fn`` with the people it reads attached (``read``, a mask or positions), for :meth:`_Draws.interval`."""
    fn.read = read
    return fn


def _value(fn: t.Callable[[np.ndarray | None], float]) -> float:
    try:
        return float(fn(None))
    except ValueError:
        return _NAN


class _Rows:
    def __init__(self, subset: str):
        self.subset = subset
        self.rows: list[dict[str, t.Any]] = []

    def add(self, metric: str, value: float, ci: tuple[float, float] = (_NAN, _NAN), *, n: int,
            reading: str = PRIMARY, population: str | None = None, budget: float | None = None,
            lead: int | None = None, stratum: str | None = None, note: str | None = None) -> None:
        self.rows.append({"task_set": self.subset, "reading": reading, "population": population,
                          "budget": _NAN if budget is None else float(budget), "lead_days": lead, "stratum": stratum,
                          "metric": metric, "value": float(value), "ci_low": float(ci[0]), "ci_high": float(ci[1]),
                          "n": int(n), "note": note})

    def frame(self) -> pd.DataFrame:
        out = pd.DataFrame(self.rows, columns=READING_COLUMNS)
        out["lead_days"] = out["lead_days"].astype("Int64")
        for c in ("task_set", "reading", "population", "stratum", "metric", "note"):
            out[c] = out[c].astype("string")
        return out


def _floor(chances: np.ndarray, days: np.ndarray, rate: float, quiet_period: int) -> tuple[float, str | None]:
    """An analytic floor (``metrics.episodes.chance_analytic``) at ``rate`` over the starts' chances, or NaN with the
    note saying why: a stretch longer than *R* (``metrics.episodes.analytic_floor_note``), or no rate."""
    note = episodes.analytic_floor_note(days, quiet_period)
    if note is not None:
        return _NAN, note
    if not math.isfinite(rate):
        return _NAN, NO_RATE_NOTE
    return episodes.chance_analytic(chances, rate), None


def _share(flags: np.ndarray, rows: np.ndarray):
    """A weighted share over items held by people ``rows``: ``fn(weights or None)`` for :class:`_Draws`."""
    def fn(w):
        return episodes.sensitivity(None, flags, sample_weight=None if w is None else w[rows])
    return _reads(fn, rows)


def _rate(alarm_counts: np.ndarray, days: np.ndarray, keep: np.ndarray):
    def fn(w):
        weights = keep.astype("float64") if w is None else w * keep
        return episodes.false_alarm_rate(days, alarm_counts, sample_weight=weights)
    return _reads(fn, keep & (np.asarray(days) > 0))


def _lead(leads: np.ndarray, rows: np.ndarray):
    def fn(w):
        return episodes.lead_time_median(None, leads, sample_weight=None if w is None else w[rows])
    return _reads(fn, rows)


def _starts_rows(out: _Rows, draws: _Draws, counts: _StartCounts, *, reading: str, p_daily: float,
                 holder_rate: tuple[float, float, int], quiet_period: int,
                 shifted: dict[int, np.ndarray] | None, anchor: np.ndarray, position: dict[int, np.ndarray],
                 sensitivity_note: str | None = None, position_note: str = POSITION_NOTE) -> None:
    """One start set's rows (module docstring, "on the starts"); ``position`` each lead's per-start expected alarms at
    the windows' own rates (:func:`_position_counts` times :func:`_band_rates`); ``sensitivity_note`` on its
    ``sensitivity`` rows (the pseudo-episodes' :data:`PSEUDO_NOTE`); ``position_note`` on the
    ``chance_position_matched`` rows that have a value (:data:`POSITION_NOTE`, with :data:`NO_BURN_IN_NOTE` where it
    applies)."""
    n = len(counts.rows)
    if n == 0:
        out.add("sensitivity", _NAN, n=0, reading=reading, lead=0, note=NO_START_NOTE)
        return
    p_holders, ratio, n_holders = holder_rate
    for lead in (0, *LEADS):
        hit = counts.lead_hit[lead].astype("float64")
        fn = _share(hit, counts.rows)
        value = _value(fn)
        out.add("sensitivity", value, draws.interval(fn), n=n, reading=reading, lead=lead, note=sensitivity_note)
        floor, note = _floor(counts.lead_scored[lead], counts.lead_days[lead], p_daily, quiet_period)
        out.add("chance_analytic", floor, n=n, reading=reading, lead=lead, note=note)
        matched, note = _floor(counts.lead_scored[lead], counts.lead_days[lead], p_holders, quiet_period)
        if not math.isfinite(p_holders) and note == NO_RATE_NOTE:
            note = NO_HOLDER_RATE_NOTE
        out.add("chance_rate_matched", matched, n=n, reading=reading, lead=lead,
                note=RATE_MATCHED_NOTE if note is None else note)
        # Each window's own rate summed (the window's expected alarms), so floor (a)'s form at a rate of 1.
        rate = 1.0 if np.isfinite(position[lead]).all() else _NAN
        placed, why = _floor(position[lead], counts.lead_days[lead], rate, quiet_period)
        out.add("chance_position_matched", placed, n=n, reading=reading, lead=lead,
                note=position_note if why is None else why)
        if shifted is not None:
            _time_shift_rows(out, value, _draw_means(shifted[lead]), n=n, reading=reading, lead=lead)
    hits = counts.first >= 0
    leads = (anchor - counts.first)[hits].astype("float64")
    fn = _lead(leads, counts.rows[hits])
    out.add("lead_time_median", _value(fn), draws.interval(fn), n=int(hits.sum()), reading=reading)
    fn = _share((~counts.winnable).astype("float64"), counts.rows)
    out.add("unwinnable_share", _value(fn), draws.interval(fn), n=n, reading=reading)
    win = counts.winnable
    fn = _share(counts.lead_hit[0][win].astype("float64"), counts.rows[win])
    out.add("sensitivity_winnable", _value(fn), draws.interval(fn), n=int(win.sum()), reading=reading)
    fn = _share(counts.early[win].astype("float64"), counts.rows[win])
    out.add("burn_in_share", _value(fn), draws.interval(fn), n=int(win.sum()), reading=reading)
    out.add("shortened_starts", float(counts.shortened.sum()), n=n, reading=reading)
    out.add("emptied_starts", float((counts.lead_days[0] == 0).sum()), n=n, reading=reading)
    out.add("holder_cold_alarm_ratio", ratio[0], ratio[1:], n=n_holders, reading=reading,
            note=HOLDER_RATIO_NOTE if math.isfinite(ratio[0]) else NO_HOLDER_RATE_NOTE)


def _shifts(scored: np.ndarray, holders: t.Sequence[int], *, seed: int, subset: str
            ) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Floor (b)'s draws: per start holder (in ``holders``' order), their scored, non-frozen columns and the
    :data:`SURROGATE_DRAWS` circular shifts of their alarm series along them (seeded by the subset). Drawn once and
    applied to every alarm series read on the subset (the experiment's budget, each secondary budget), so the
    surrogates of one subset share their draws."""
    rng = bootstrap.draw_seed(seed, "novelty-time-shift", subset)
    out = {}
    for row in holders:
        cols = np.flatnonzero(scored[row])
        n = cols.size
        out[int(row)] = (cols, rng.integers(1, n, SURROGATE_DRAWS) if n > 1
                         else np.zeros(SURROGATE_DRAWS, dtype="int64"))
    return out


def _surrogate(alarm: np.ndarray, shifts: dict[int, tuple[np.ndarray, np.ndarray]],
               start_sets: dict[str, _StartCounts], starts: dict[str, pd.DataFrame]
               ) -> dict[str, dict[int, np.ndarray]]:
    """Floor (b): each holder's alarms over their scored, non-frozen windows, shifted circularly as a series by
    :func:`_shifts`' draws, and every start set's hits at every lead under each draw: ``(draws, starts)`` bool per set
    and lead (a draw's sensitivity is its row's mean; a stratum's, the mean over its columns)."""
    hits = {name: {lead: np.zeros((SURROGATE_DRAWS, len(c.rows)), dtype=bool) for lead in (0, *LEADS)}
            for name, c in start_sets.items()}
    by_person = {name: pd.Series(np.arange(len(c.rows))).groupby(c.rows).indices for name, c in start_sets.items()}
    for row, (cols, shift) in shifts.items():
        if not any(row in by_person[name] for name in start_sets):
            continue
        n = cols.size
        flags = alarm[row, cols]
        if n == 0 or not flags.any():
            continue
        moved = flags[(np.arange(n)[None, :] - shift[:, None]) % n]
        prefix = np.zeros((SURROGATE_DRAWS, n + 1), dtype="int64")
        np.cumsum(moved, axis=1, out=prefix[:, 1:])
        for name in start_sets:
            idx = by_person[name].get(row)
            if idx is None:
                continue
            frame = starts[name]
            lo = frame["lo"].to_numpy(dtype="int64")[idx]
            hi = frame["hi"].to_numpy(dtype="int64")[idx]
            anchor = frame["anchor_col"].to_numpy(dtype="int64")[idx]
            for lead in (0, *LEADS):
                top = np.minimum(hi, anchor - lead)
                a = np.searchsorted(cols, lo, side="left")
                b = np.searchsorted(cols, top, side="right")
                inside = np.where(b > a, prefix[:, b] - prefix[:, a], 0) > 0
                hits[name][lead][:, idx] = inside
    return hits


def _draw_means(hits: np.ndarray) -> np.ndarray:
    """Each surrogate draw's sensitivity over the starts of ``hits`` (``(draws, starts)``); NaN draws with no start."""
    return hits.mean(axis=1) if hits.shape[1] else np.full(hits.shape[0], _NAN)


def _time_shift_rows(out: _Rows, value: float, surrogate: np.ndarray, *, n: int, note: str | None = None,
                     **where) -> None:
    """``chance_time_shift`` (the draws' mean sensitivity) and, where the observed one is a number,
    ``chance_time_shift_p`` (``analysis.permutation.permutation_p_value``)."""
    out.add("chance_time_shift", float(np.mean(surrogate)), n=n, note=note, **where)
    if math.isfinite(value):
        out.add("chance_time_shift_p", permutation.permutation_p_value(value, surrogate)["p_value"],
                n=len(surrogate), note=note, **where)


def _dated(alarm: np.ndarray, cold: np.ndarray) -> np.ndarray:
    """``(P, T)`` bool: each false alarm on its date, its run's first cold day (``metrics.episodes.alarm_runs``), so a
    stratum of days counts the false alarms dated in it."""
    runs = episodes.alarm_runs(alarm, cold)
    out = np.zeros(alarm.shape, dtype=bool)
    out[runs.rows, runs.cols] = True
    return out


def _cold_alarms(alarm: np.ndarray, scored: np.ndarray, cold: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per person: alarms on their scored, non-frozen cold windows, and how many such windows they have."""
    windows = scored & cold
    return (alarm & windows).sum(axis=1), windows.sum(axis=1)


def _position_band(since: np.ndarray) -> np.ndarray:
    """``(P, T)`` int8: each window's band of :data:`POSITION_BANDS` by its days since the latest burn-in ended
    (:func:`_since_burn_in`), −1 for a window in no band (before any burn-in ended)."""
    return (np.searchsorted(np.asarray(POSITION_BANDS), since, side="right") - 1).astype("int8")


def _band_sums(alarm: np.ndarray, scored: np.ndarray, cold: np.ndarray, band: np.ndarray
               ) -> tuple[np.ndarray, np.ndarray]:
    """``(P, len(POSITION_BANDS))`` each: per person, their scored, non-frozen cold windows in each band
    (:func:`_position_band`), and the alarms on them. Summed over any set of people they give that set's band rates
    (:func:`_band_rates`)."""
    every = scored & cold
    n_bands = len(POSITION_BANDS)
    windows = np.zeros((every.shape[0], n_bands), dtype="int64")
    alarms_ = np.zeros((every.shape[0], n_bands), dtype="int64")
    for b in range(n_bands):
        mine = every & (band == b)
        windows[:, b] = mine.sum(axis=1)
        alarms_[:, b] = (mine & alarm).sum(axis=1)
    return windows, alarms_


def _band_rates(windows: np.ndarray, alarms_: np.ndarray, total_windows: float, total_alarms: float) -> np.ndarray:
    """``chance_position_matched``'s rule for a set of people's rates: the alarm rate over their scored, non-frozen
    cold windows in each band of :data:`POSITION_BANDS` (``windows``, ``alarms_``: per band, summed over the people),
    with one more entry last, the rate over all of them (in a band or not: ``total_windows``, ``total_alarms``), which
    a band with no such window takes, and a window in no band."""
    pooled = float(total_alarms) / float(total_windows) if total_windows else _NAN
    windows = np.asarray(windows, dtype="float64")
    alarms_ = np.asarray(alarms_, dtype="float64")
    return np.append(np.where(windows > 0, alarms_ / np.where(windows > 0, windows, 1.0), pooled), pooled)


def _position_rates(alarm: np.ndarray, scored: np.ndarray, cold: np.ndarray, since: np.ndarray
                    ) -> tuple[np.ndarray, np.ndarray]:
    """``chance_position_matched``'s rates over every person of the grids: each window's band (:func:`_position_band`)
    and the rates of :func:`_band_rates` over the scored, non-frozen cold windows."""
    band = _position_band(since)
    windows, alarms_ = _band_sums(alarm, scored, cold, band)
    every = scored & cold
    return band, _band_rates(windows.sum(axis=0), alarms_.sum(axis=0), int(every.sum()), int((alarm & every).sum()))


def _position_counts(rows: np.ndarray, windows: t.Sequence[tuple[np.ndarray, np.ndarray]], scored: np.ndarray,
                     band: np.ndarray) -> list[np.ndarray]:
    """Per window ``(lo, hi)`` of ``windows`` (grid columns, both in, one each a start of ``rows``), each start's
    windows marked in ``scored`` there by band (:func:`_position_band`): ``(S, len(POSITION_BANDS) + 1)``, the last
    column the windows in no band. A start's ``chance_position_matched`` chance is its counts times the rates
    (:func:`_band_rates`): the sum of each window's own rate."""
    n_bands = len(POSITION_BANDS)
    out = [np.zeros((len(rows), n_bands + 1), dtype="int64") for _ in windows]
    if not len(rows):
        return out
    holders, local = np.unique(rows, return_inverse=True)
    mine_band, mine_scored = band[holders], scored[holders]
    for b in range(n_bands + 1):
        prefix = _prefix(mine_scored & (mine_band == (b if b < n_bands else -1)))
        for counts, (lo, hi) in zip(out, windows):
            counts[:, b] = _count(prefix, local, lo, hi)
    return out


def _pooled_rate(alarms_: np.ndarray, windows: np.ndarray, keep: np.ndarray):
    """The pooled rate ``Σ w·alarms / Σ w·windows`` over the people ``keep`` marks: ``fn(weights or None)``."""
    def fn(w):
        weights = keep.astype("float64") if w is None else w * keep
        total = float(weights @ windows)
        if total <= 0:
            raise ValueError("no scored, non-frozen cold window")
        return float(weights @ alarms_) / total
    return _reads(fn, keep & (np.asarray(windows) > 0))


def _year_rows(out: _Rows, draws: _Draws, counts: _StartCounts, starts: pd.DataFrame, *, p_daily: float,
               quiet_period: int, shifted: dict[int, np.ndarray] | None) -> None:
    """The primary start set read by calendar year of its anchors: per year present, the sensitivity
    at lead 0 with its interval, floor (a) over that year's starts at the subset's rate, and floor (b) with its
    p-value from the same draws' hits on that year's starts; ``stratum`` ``anchor_year=<YYYY>``."""
    if not len(counts.rows):
        return
    years = pd.DatetimeIndex(starts["anchor"]).year.to_numpy()
    hit = counts.lead_hit[0]
    for year in np.unique(years):
        mine = years == year
        stratum = f"{ANCHOR_YEAR}={int(year)}"
        n = int(mine.sum())
        fn = _share(hit[mine].astype("float64"), counts.rows[mine])
        value = _value(fn)
        out.add("sensitivity", value, draws.interval(fn), n=n, lead=0, stratum=stratum)
        floor, note = _floor(counts.lead_scored[0][mine], counts.lead_days[0][mine], p_daily, quiet_period)
        out.add("chance_analytic", floor, n=n, lead=0, stratum=stratum, note=note)
        if shifted is not None:
            _time_shift_rows(out, value, _draw_means(shifted[0][:, mine]), n=n, lead=0, stratum=stratum)


def _null_rows(out: _Rows, layout: Layout, det: Detector, alarm: np.ndarray) -> None:
    """The null behaviour of *z* (the detector's ``z.m<M>``) on the controls' scored, non-frozen cold days: its mean,
    SD and :data:`Z_QUANTILES` (``stratum`` ``q=<q>``), its autocorrelation at each of :data:`Z_LAGS` (``lag=<k>``:
    the Pearson correlation of *z* on day *t* and day *t* + *k* over every pair of such days of one person, pooled
    over people, so a person whose *z* sits high throughout raises it at every lag), and the share of the controls'
    false alarms raised by its :data:`TOP_SHARE` of people with the most (``false_alarm_top_decile_share``). Nothing
    when the layout holds no *z*."""
    z = layout.series.values.get(f"z.m{det.configuration.m}")
    core = layout.controls & (layout.cold_days > 0)
    if z is not None:
        mask = ~np.isnan(z) & layout.cold & core[:, None] & ~_flag(layout, "frozen")
        values = z[mask]
        if values.size == 0:
            out.add("z_null_mean", _NAN, n=0, population="controls", note=NO_NULL_Z_NOTE)
        else:
            out.add("z_null_mean", float(values.mean()), n=values.size, population="controls")
            out.add("z_null_sd", float(values.std()), n=values.size, population="controls")
            for q in Z_QUANTILES:
                out.add("z_null_quantile", float(np.quantile(values, q)), n=values.size, population="controls",
                        stratum=f"q={q:g}")
            for lag in Z_LAGS:
                pair = mask[:, :-lag] & mask[:, lag:] if lag < mask.shape[1] else np.zeros((len(mask), 0), bool)
                x, y = z[:, :-lag][pair], z[:, lag:][pair]
                r = float(np.corrcoef(x, y)[0, 1]) if x.size > 1 and x.std() > 0 and y.std() > 0 else _NAN
                out.add("z_null_autocorrelation", r, n=int(pair.sum()), population="controls", stratum=f"lag={lag}",
                        note=None if math.isfinite(r) else NO_PAIRS_NOTE)
    counts = np.sort(episodes.alarm_runs(alarm, layout.cold).counted[core])[::-1]
    total = int(counts.sum())
    top = max(1, math.ceil(TOP_SHARE * counts.size)) if counts.size else 0
    out.add("false_alarm_top_decile_share", float(counts[:top].sum()) / total if total else _NAN, n=int(counts.size),
            population="controls", note=None if total else NO_FALSE_ALARM_NOTE)


def _month_rows(out: _Rows, draws: _Draws, layout: Layout, alarm: np.ndarray) -> None:
    """The month rows: the controls' false-alarm rate by month, per cold person-year of the controls' cold days on the
    grid that month (``stratum`` ``month=<YYYY-MM>``), and by month of the year pooled over the years
    (``calendar_month=<MM>``), each with its people-resampling interval and the people with such a day (``n``). A
    cold day before a person's grid begins (their first stored window) has no column here, so these denominators are
    the grid's (:data:`ON_GRID_NOTE`); the headline rate counts every cold day."""
    core = layout.controls & (layout.cold_days > 0)
    n_people, n_days = layout.cold.shape
    dated = _dated(alarm, layout.cold)
    if not core.any() or n_days == 0:
        return
    # Month codes (months since January 1970) cover the grid's dates densely: a person's columns are their days
    # from their first stored window on. Counted a block of people at a time, so memory holds one block's cells.
    first = layout.series.first_day

    def month_code(day_numbers: np.ndarray) -> np.ndarray:
        return np.asarray(day_numbers, dtype="int64").astype("datetime64[D]").astype("datetime64[M]").astype("int64")

    low = int(month_code(first[core].min()))
    width = int(month_code(first[core].max() + n_days - 1)) - low + 1
    days = np.zeros((n_people, width))
    false = np.zeros((n_people, width))
    for lo in range(0, n_people, MONTH_BLOCK):
        block = slice(lo, min(lo + MONTH_BLOCK, n_people))
        rows, cols = np.nonzero(layout.cold[block] & core[block, None])
        if rows.size == 0:
            continue
        which = month_code(first[block][rows] + cols) - low
        flat = rows * width + which
        size = (block.stop - block.start) * width
        days[block] = np.bincount(flat, minlength=size).reshape(-1, width)
        false[block] = np.bincount(flat, weights=dated[block][rows, cols].astype("float64"),
                                   minlength=size).reshape(-1, width)
    codes = low + np.arange(width)
    by_year = (days, false, [f"month={np.datetime64(int(c), 'M')}" for c in codes])
    of_year = np.zeros((width, 12))
    of_year[np.arange(width), codes % 12] = 1.0
    by_month = (days @ of_year, false @ of_year, [f"calendar_month={m:02d}" for m in range(1, 13)])
    for days_k, false_k, names in (by_year, by_month):
        keep = days_k.sum(axis=0) > 0
        days_k, false_k = days_k[:, keep], false_k[:, keep]
        names = [name for name, k in zip(names, keep) if k]
        value = false_k.sum(axis=0) / (days_k.sum(axis=0) / episodes.PERSON_YEAR_DAYS)
        if draws.weights.shape[0]:
            drawn_years = (draws.weights @ days_k) / episodes.PERSON_YEAR_DAYS
            drawn = np.where(drawn_years > 0, (draws.weights @ false_k) / np.where(drawn_years > 0, drawn_years, 1.0),
                             np.nan)
            intervals = [bootstrap.percentile_interval(drawn[:, k], draws.alpha) if draws.varies(days_k[:, k] > 0)
                         else (_NAN, _NAN) for k in range(len(names))]
        else:
            intervals = [(_NAN, _NAN)] * len(names)
        people = (days_k > 0).sum(axis=0)
        for k, name in enumerate(names):
            out.add("false_alarm_rate", float(value[k]), intervals[k], n=int(people[k]), population="controls",
                    stratum=name, note=ON_GRID_NOTE)


def _timing_rows(out: _Rows, draws: _Draws, alarm: np.ndarray, scored: np.ndarray, present: np.ndarray,
                 counts: _StartCounts, starts: pd.DataFrame, *, quiet_period: int) -> None:
    """The timing of the primary starts' hits.

    - ``lead_time_share`` per lead bin (``stratum`` ``lead=<a>-<b>``, days, both in; :data:`LEAD_BINS` bins of equal
      width over the longest stretch): the share of the hits whose lead falls in it, with its interval, against
      ``lead_time_share_chance``: the share of the starts' scored, non-frozen stretch windows at those leads, pooled,
      which is where a random alarm's hits fall (each start hit with chance *p* · *L*, then on any of its windows
      alike, floor (a)'s model).

    The late window is retired (the detector is dormant from the record, so no alarm can follow it).
    """
    n = len(counts.rows)
    if n == 0:
        return
    rows = counts.rows
    lo, hi = starts["lo"].to_numpy(dtype="int64"), starts["hi"].to_numpy(dtype="int64")
    anchor = starts["anchor_col"].to_numpy(dtype="int64")
    hits = counts.first >= 0
    leads = anchor - counts.first
    longest = int(counts.lead_days[0].max())
    if longest > 0:
        width = max(1, math.ceil(longest / LEAD_BINS))
        scored_prefix = _prefix(scored)
        total = int(counts.lead_scored[0].sum())
        for a in range(1, longest + 1, width):
            b = a + width - 1
            stratum = f"lead={a}-{b}"
            inside = hits & (leads >= a) & (leads <= b)
            fn = _share(inside[hits].astype("float64"), rows[hits])
            out.add("lead_time_share", _value(fn), draws.interval(fn), n=int(hits.sum()), stratum=stratum,
                    note=None if hits.any() else NO_HIT_NOTE)
            windows = _count(scored_prefix, rows, np.maximum(lo, anchor - b), np.minimum(hi, anchor - a)).sum()
            out.add("lead_time_share_chance", float(windows) / total if total else _NAN, n=total, stratum=stratum,
                    note=None if total else NO_RATE_NOTE)


def _no_burn_in(layout: Layout) -> np.ndarray:
    """``(P,)`` bool: the person has a window on the grid (a score or a flag) and no burn-in window (module
    docstring)."""
    restart = layout.series.restart
    seen = np.zeros(restart.shape[0], dtype=bool)
    for grid in (*layout.series.values.values(), *layout.flags.values()):
        seen |= ~np.isnan(grid).all(axis=1) if grid.shape[1] else False
    return seen & ~restart.any(axis=1)


def _since_burn_in(layout: Layout) -> np.ndarray:
    """``(P, T)``: the days since the person's latest burn-in ended (−1 before any burn-in). For a person whose rows
    hold no burn-in window (module docstring) the days since their first processed window: the grid's first column is
    it, since every processed window has a ``burn_in`` row (``models.novelty.scorer``), read with the scores."""
    restart = layout.series.restart
    n_days = restart.shape[1]
    cols = np.arange(n_days)[None, :]
    last = np.maximum.accumulate(np.where(restart, cols, -1), axis=1)
    since = np.where(last >= 0, cols - last - 1, -1)
    none = ~restart.any(axis=1)
    if none.any():
        since[none] = np.broadcast_to(cols, (int(none.sum()), n_days))
    return since


def _gap_names() -> list[str]:
    """The bridged-gap bands' names, in :func:`_gap_bands`' column order: ``0-30``, ``30-90``, ``90-365``, ``365-plus``,
    ``none``."""
    edges = list(SINCE_GAP)
    return [f"{lo}-{hi}" for lo, hi in zip(edges, edges[1:])] + [f"{edges[-1]}-plus", "none"]


def _gap_bands(layout: Layout, alarm: np.ndarray, *, reset_after_days: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Per person, their cold days and the alarms on them by the days since the latest bridged gap ended,
    ``(P, len(SINCE_GAP) + 1)`` each, columns in :func:`_gap_names`' order (the last ``none``); ``None`` where the
    layout holds no ``frozen`` flag, which marks the processed windows.

    **The processed windows** are the windows with a ``frozen`` row (the scorer writes ``joined``, ``frozen`` and
    ``burn_in`` on every one, ``models.novelty.scorer``), so nothing new is stored. Along them:

    - a window **restarts** the detector where it is the person's first, or it is a burn-in window, not frozen, whose
      previous processed window is not in burn-in, is frozen, or lies ``reset_after_days`` or more calendar days
      before it with no processed window between (the scorer's resets: ``models.novelty.scorer``);
    - a window **ends a bridged gap** where at least :data:`BRIDGED_GAP_DAYS` calendar days with no processed window
      precede it and it is neither a restart nor frozen;
    - a day's band is its days since the latest bridged gap ended on or before it (that window's day), among
      :data:`SINCE_GAP`; ``none`` where no such gap has ended since the latest restart on or before the day, or no
      window precedes it. A person with no burn-in window (:data:`NO_BURN_IN_NOTE`) restarts only at their first.

    **The days** are every cold day, on the grid or not (the headline rate's denominator): the cold days past the
    grid's last column (``Layout.cold_beyond``) take the band their distance from the latest bridged gap gives, and
    the rest off the grid (before the first window, or of a layout that does not say) are ``none``, so each person's
    row adds up to their ``cold_days``. The alarms are those on cold days, all on the grid, so the bands' alarms add
    up to the headline rate's false alarms.
    """
    frozen_grid = layout.flags.get("frozen")
    if frozen_grid is None:
        return None
    restart = layout.series.restart
    n_people, n_days = restart.shape
    dated = _dated(alarm, layout.cold)
    n_bands = len(SINCE_GAP)
    edges = np.asarray(SINCE_GAP, dtype="int64")
    cold_n = np.zeros((n_people, n_bands + 1), dtype="int64")
    false_n = np.zeros((n_people, n_bands + 1), dtype="int64")
    end_at = np.full(n_people, -1, dtype="int64")      # the latest bridged gap's end at the grid's last column
    cols = np.arange(n_days, dtype="int32")[None, :]
    for start in range(0, n_people, GAP_BLOCK):
        block = slice(start, min(start + GAP_BLOCK, n_people))
        processed = ~np.isnan(frozen_grid[block])
        frozen = processed & (frozen_grid[block] == 1.0)
        burn = processed & restart[block]
        last = np.maximum.accumulate(np.where(processed, cols, -1).astype("int32"), axis=1)
        prev = np.empty_like(last)
        prev[:, 0] = -1
        prev[:, 1:] = last[:, :-1]
        del last
        has_prev = prev >= 0
        at = np.maximum(prev, 0)
        r = np.arange(processed.shape[0])[:, None]
        gap = cols - prev - 1
        del prev
        prev_burn = has_prev & burn[r, at]
        prev_frozen = has_prev & frozen[r, at]
        del at
        restarts = processed & (~has_prev | (burn & ~frozen & (~prev_burn | prev_frozen | (gap >= reset_after_days))))
        ends = processed & has_prev & (gap >= BRIDGED_GAP_DAYS) & ~restarts & ~frozen
        del gap, prev_burn, prev_frozen, has_prev, burn
        end = np.maximum.accumulate(np.where(ends, cols, -1).astype("int32"), axis=1)
        latest_restart = np.maximum.accumulate(np.where(restarts, cols, -1).astype("int32"), axis=1)
        valid = (end >= 0) & (end > latest_restart)
        del ends, restarts, latest_restart
        index = np.where(valid, np.searchsorted(edges, cols - end, side="right") - 1, n_bands).astype("int64")
        if n_days:
            end_at[block] = np.where(valid[:, -1], end[:, -1], -1)
        del end, valid
        cold = layout.cold[block]
        rows_b = np.arange(processed.shape[0])[:, None] * (n_bands + 1)
        size = processed.shape[0] * (n_bands + 1)
        flat = (rows_b + index)[cold]
        cold_n[block] = np.bincount(flat, minlength=size).reshape(-1, n_bands + 1)
        flat = (rows_b + index)[cold & dated[block]]
        false_n[block] = np.bincount(flat, minlength=size).reshape(-1, n_bands + 1)
        del index, cold, processed, frozen
    beyond = layout.cold_beyond
    if beyond is not None and len(beyond):
        row, lo, hi = beyond[:, 0], beyond[:, 1], beyond[:, 2]
        end = end_at[row]
        here = end >= 0
        uppers = (*SINCE_GAP[1:], None)
        for k, (a, b) in enumerate(zip(SINCE_GAP, uppers)):
            first = np.maximum(lo, end + a)
            final = hi if b is None else np.minimum(hi, end + b - 1)
            days = np.where(here, np.maximum(final - first + 1, 0), 0)
            np.add.at(cold_n[:, k], row, days)
    cold_n[:, n_bands] = layout.cold_days - cold_n[:, :n_bands].sum(axis=1)
    return cold_n, false_n


def _withheld_runs(withheld: np.ndarray, eligible: np.ndarray) -> np.ndarray:
    """Each person's longest run of consecutive withheld windows among the eligible ones (an ineligible day is
    skipped, a joined one ends the run)."""
    out = np.zeros(withheld.shape[0], dtype="int64")
    for row in range(withheld.shape[0]):
        flags = withheld[row, eligible[row]]
        if not flags.any():
            continue
        edges = np.diff(np.concatenate([[0], flags.astype("int8"), [0]]))
        out[row] = int((np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)).max())
    return out


def read(layout: Layout, det: Detector, *, subset: str, bootstrap_n: int, seed: int, alpha: float,
         readings: t.Mapping[str, pd.DataFrame] | None = None, pseudo: pd.DataFrame | None = None,
         surrogate: bool = True, reset_after_days: int | None = None) -> pd.DataFrame:
    """One subset's readings (module docstring), rows of :data:`READING_COLUMNS`.

    Parameters
    ----------
    layout : Layout
        The subset's people, with the ``frozen`` and ``joined`` flags laid out.
    det : Detector
    subset : str
        The subset's name, written on every row and drawn into every seed.
    bootstrap_n, seed, alpha : int, int, float
        The people-resampling draws, their seed and the intervals' level.
    readings : mapping, optional
        A reading's name -> its starts placed on this layout (``Layout.with_starts(...).starts``).
    pseudo : pandas.DataFrame, optional
        The matched pseudo-episodes placed on this layout (``Layout.with_starts(profiles.pseudo_starts(...),
        None).starts``), read as the start set :data:`PSEUDO` (module docstring). Their surrogate shifts are drawn on
        the seed stream ``<subset>/pseudo_episodes``, so every other row is what a reading without them gives.
    surrogate : bool
        Run the time-shift surrogate (floor (b)).
    reset_after_days : int, optional
        The task's ``unit.reset_after_days``, which tells a restart after a gap from a bridged one: given, and the
        layout holding the ``frozen`` flag, the controls' false-alarm rate is read by the days since the latest bridged
        gap ended (:func:`_gap_bands`); not given, those rows are not read.
    """
    out = _Rows(subset)
    readings = dict(readings or {})
    rng = bootstrap.draw_seed(seed, "novelty-readings", subset)
    draws = _people_draws(layout, layout.has_start, bootstrap_n, rng, alpha)

    alarm = _alarms(layout, det, det.threshold)
    scored = _scored(layout, det)
    p_daily = float(alarm[scored].sum()) / float(scored.sum()) if scored.any() else _NAN
    start_sets = {PRIMARY: _start_counts(layout, alarm, scored)}
    frames = {PRIMARY: layout.starts}
    for name, starts in readings.items():
        placed = dataclasses.replace(layout, starts=starts)
        start_sets[name] = _start_counts(placed, alarm, scored)
        frames[name] = starts
    holders = sorted({int(r) for c in start_sets.values() for r in c.rows})
    shifts = _shifts(scored, holders, seed=seed, subset=subset) if surrogate else None
    shifted = (_surrogate(alarm, shifts, start_sets, frames) if surrogate
               else {name: None for name in start_sets})
    if pseudo is not None:
        # The matched pseudo-episodes: a start set of their own, their surrogate on a seed stream of its own, so
        # the other sets' draws are what they are without them.
        placed = dataclasses.replace(layout, starts=pseudo)
        start_sets[PSEUDO] = _start_counts(placed, alarm, scored)
        frames[PSEUDO] = pseudo
        if surrogate:
            pseudo_holders = sorted({int(r) for r in start_sets[PSEUDO].rows})
            pseudo_shifts = _shifts(scored, pseudo_holders, seed=seed, subset=f"{subset}/{PSEUDO}")
            shifted[PSEUDO] = _surrogate(alarm, pseudo_shifts, {PSEUDO: start_sets[PSEUDO]},
                                         {PSEUDO: pseudo})[PSEUDO]
        else:
            shifted[PSEUDO] = None
    # The start holders' alarm rate over their own scored, non-frozen cold windows, pooled, and its ratio
    # to the controls' over the same kind of window.
    cold_alarms, cold_windows = _cold_alarms(alarm, scored, layout.cold)
    core_fn = _pooled_rate(cold_alarms, cold_windows, layout.controls & (layout.cold_days > 0))
    since = _since_burn_in(layout)
    band, position_rates = _position_rates(alarm, scored, layout.cold, since)
    no_burn_in = bool(_no_burn_in(layout).any())
    position_note = f"{POSITION_NOTE}; {NO_BURN_IN_NOTE}" if no_burn_in else POSITION_NOTE
    leads = (0, *LEADS)
    for name, counts in start_sets.items():
        mine = np.zeros(layout.n_people, dtype=bool)
        mine[counts.rows] = True
        holder_fn = _pooled_rate(cold_alarms, cold_windows, mine)

        def ratio(w, holder_fn=holder_fn):
            core_rate = core_fn(w)
            if core_rate <= 0:
                raise ValueError("no alarm on the controls' scored, non-frozen cold windows")
            return holder_fn(w) / core_rate

        holder_rate = (_value(holder_fn), (_value(ratio), *draws.interval(ratio, holder_fn.read | core_fn.read)),
                       int((mine & (cold_windows > 0)).sum()))
        lo = frames[name]["lo"].to_numpy(dtype="int64")
        hi = frames[name]["hi"].to_numpy(dtype="int64")
        anchor = frames[name]["anchor_col"].to_numpy(dtype="int64")
        by_band = _position_counts(counts.rows, [(lo, np.minimum(hi, anchor - lead)) for lead in leads], scored, band)
        _starts_rows(out, draws, counts, reading=name, p_daily=p_daily, holder_rate=holder_rate,
                     quiet_period=det.quiet_period, shifted=shifted[name], anchor=anchor,
                     position={lead: c @ position_rates for lead, c in zip(leads, by_band)},
                     sensitivity_note=PSEUDO_NOTE if name == PSEUDO else None, position_note=position_note)
    _year_rows(out, draws, start_sets[PRIMARY], frames[PRIMARY], p_daily=p_daily, quiet_period=det.quiet_period,
               shifted=shifted[PRIMARY])

    # The cold days.
    false_alarms = episodes.alarm_runs(alarm, layout.cold).counted   # runs (the one definition)
    scored_cold = (scored & layout.cold).sum(axis=1)
    has = layout.has_start
    masks = {"controls": layout.controls, "everyone": np.ones(layout.n_people, dtype=bool), "cases": has,
             "without_start": ~has, "controls_with_start": layout.controls & has,
             "controls_without_start": layout.controls & ~has}
    for population in POPULATIONS:
        keep = masks[population] & (layout.cold_days > 0)
        fn = _rate(false_alarms, layout.cold_days, keep)
        out.add("false_alarm_rate", _value(fn), draws.interval(fn), n=int(keep.sum()), population=population,
                budget=det.budget)
    core = layout.controls & (layout.cold_days > 0)
    rows = np.flatnonzero(core)
    fn = _share((false_alarms[core] > 0).astype("float64"), rows)
    out.add("false_alarm_people_share", _value(fn), draws.interval(fn), n=int(core.sum()), population="controls")

    def scored_share(w):
        weights = core.astype("float64") if w is None else w * core
        total = float((weights * layout.cold_days).sum())
        if total <= 0:
            raise ValueError("no cold day")
        return float((weights * scored_cold).sum()) / total

    out.add("cold_days_scored_share", _value(scored_share), draws.interval(scored_share, core), n=int(core.sum()),
            population="controls")
    fn = _rate(false_alarms, scored_cold, core)
    out.add("false_alarm_rate_scored", _value(fn), draws.interval(fn), n=int(core.sum()), population="controls")
    for lo, hi in zip(SINCE_BURN_IN, (*SINCE_BURN_IN[1:], None)):
        band = layout.cold & (since >= lo) & (since < (hi if hi is not None else np.iinfo("int64").max))
        fn = _rate(episodes.alarm_runs(alarm, band).counted, band.sum(axis=1), core)
        name = f"false_alarm_rate_since_burn_in_{lo}_{hi if hi is not None else 'plus'}"
        out.add(name, _value(fn), draws.interval(fn), n=int(core.sum()), population="controls",
                note=NO_BURN_IN_NOTE if no_burn_in else None)
    del since, band
    # The controls' false alarms by the days since the latest bridged gap ended.
    gaps = None if reset_after_days is None else _gap_bands(layout, alarm, reset_after_days=int(reset_after_days))
    if gaps is not None:
        cold_by, false_by = gaps
        note = f"{GAP_NOTE}; {NO_BURN_IN_NOTE}" if no_burn_in else GAP_NOTE
        for k, name in enumerate(_gap_names()):
            fn = _rate(false_by[:, k], cold_by[:, k], core)
            out.add("false_alarm_rate", _value(fn), draws.interval(fn), n=int((core & (cold_by[:, k] > 0)).sum()),
                    population="controls", stratum=f"{SINCE_GAP_STRATUM}={name}", note=note)

    # Every other budget: the lenient, then the secondary budgets; the strict one is the primary rows above.
    for budget, threshold in det.secondary.items():
        if budget == det.budget:
            continue
        if threshold is None:
            out.add("sensitivity", _NAN, n=len(layout.starts), budget=budget, lead=0, note=UNREACHED_NOTE)
            continue
        note = episodes.budget_note(budget, det.quiet_period)
        alarm_b = alarm if threshold == det.threshold else _alarms(layout, det, threshold)
        counts = _start_counts(layout, alarm_b, scored)
        fn = _share(counts.lead_hit[0].astype("float64"), counts.rows)
        value = _value(fn)
        n_starts = len(counts.rows)
        out.add("sensitivity", value, draws.interval(fn), n=n_starts, budget=budget, lead=0, note=note)
        if n_starts:
            # Both floors at this budget's own alarms: floor (a) at their rate, floor (b) shifting them
            # by the subset's draws.
            p_b = float(alarm_b[scored].sum()) / float(scored.sum()) if scored.any() else _NAN
            floor, why = _floor(counts.lead_scored[0], counts.lead_days[0], p_b, det.quiet_period)
            out.add("chance_analytic", floor, n=n_starts, budget=budget, lead=0, note=why or note)
            if shifts is not None:
                hits = _surrogate(alarm_b, shifts, {PRIMARY: counts}, {PRIMARY: frames[PRIMARY]})[PRIMARY][0]
                _time_shift_rows(out, value, _draw_means(hits), n=n_starts, budget=budget, lead=0, note=note)
        fn = _rate(episodes.alarm_runs(alarm_b, layout.cold).counted, layout.cold_days, core)
        out.add("false_alarm_rate", _value(fn), draws.interval(fn), n=int(core.sum()), population="controls",
                budget=budget, note=note)

    # The diagnostics (z's null behaviour, the calendar months, the hits' timing): readings only, each a metric of its
    # own, ``stratum`` its bin.
    _null_rows(out, layout, det, alarm)
    _month_rows(out, draws, layout, alarm)
    present = ~np.isnan(layout.series.values[det.configuration.policy.statistic(det.configuration.m)])
    _timing_rows(out, draws, alarm, scored, present, start_sets[PRIMARY], frames[PRIMARY],
                 quiet_period=det.quiet_period)

    # The gate.
    joined = layout.flags.get("joined")
    if joined is not None:
        eligible = ~np.isnan(joined) & ~layout.series.restart & ~_flag(layout, "frozen")
        withheld = eligible & (joined == 0.0)
        n_withheld, n_eligible = withheld.sum(axis=1), eligible.sum(axis=1)
        everyone = np.ones(layout.n_people, dtype=bool)

        def withheld_share(w):
            weights = everyone.astype("float64") if w is None else w
            total = float((weights * n_eligible).sum())
            if total <= 0:
                raise ValueError("no scored window")
            return float((weights * n_withheld).sum()) / total

        out.add("withheld_share", _value(withheld_share), draws.interval(withheld_share, n_eligible > 0),
                n=int((n_eligible > 0).sum()), population="everyone")
        runs_ = _withheld_runs(withheld, eligible)[n_eligible > 0]
        for metric, value in (("longest_withheld_run_max", runs_.max() if runs_.size else _NAN),
                              ("longest_withheld_run_median", np.median(runs_) if runs_.size else _NAN),
                              ("longest_withheld_run_p90", np.quantile(runs_, 0.9) if runs_.size else _NAN)):
            out.add(metric, float(value), n=int(runs_.size), population="everyone")
    return out.frame()


def aligned(layout: Layout, det: Detector, *, subset: str, bootstrap_n: int, seed: int,
            alpha: float) -> pd.DataFrame:
    """The mean daily score (*M* of the detector) on each day from −:data:`ALIGNED_DAYS` to +:data:`ALIGNED_DAYS`
    around the anchor of the scored starts, and on the same subset's cold days (``offset_days`` null), each with
    its people-resampling interval. Columns ``task_set``, ``offset_days``, ``mean_score``, ``ci_low``,
    ``ci_high``, ``n`` (the starts, or people, with a score there)."""
    values = layout.series.values[f"daily.m{det.configuration.m}"]
    present = ~np.isnan(values)
    filled = np.where(present, values, 0.0)
    starts = layout.starts
    rows = starts["row"].to_numpy(dtype="int64")
    anchor = starts["anchor_col"].to_numpy(dtype="int64")
    rng = bootstrap.draw_seed(seed, "novelty-aligned", subset)
    draws = _people_draws(layout, layout.has_start, bootstrap_n, rng, alpha)
    n_days = values.shape[1]
    records = []
    for offset in range(-ALIGNED_DAYS, ALIGNED_DAYS + 1):
        col = anchor + offset
        ok = (col >= 0) & (col < n_days)
        here = np.zeros(len(rows), dtype=bool)
        v = np.zeros(len(rows))
        here[ok] = present[rows[ok], col[ok]]
        v[ok] = filled[rows[ok], col[ok]]
        records.append(_mean_row(subset, offset, v, here, rows, draws))
    cold = layout.cold & present
    records.append(_mean_row(subset, None, (filled * cold).sum(axis=1), None, np.arange(layout.n_people), draws,
                             counts=cold.sum(axis=1)))
    out = pd.DataFrame(records, columns=["task_set", "offset_days", "mean_score", "ci_low", "ci_high", "n"])
    out["offset_days"] = out["offset_days"].astype("Int64")
    out["task_set"] = out["task_set"].astype("string")
    return out


def _mean_row(subset, offset, sums, here, rows, draws: _Draws, *, counts=None):
    """One :func:`aligned` row: the pooled mean of ``sums`` over ``counts`` (``rows`` each item's person), with its
    interval where a draw can differ on the people with a count."""
    counts = here.astype("float64") if counts is None else counts.astype("float64")
    sums = np.where(counts > 0, sums, 0.0)
    total = counts.sum()
    mean = float(sums.sum() / total) if total > 0 else _NAN
    if draws.weights.shape[0] and total > 0 and draws.varies(rows[counts > 0]):
        w = draws.weights[:, rows]
        den = w @ counts
        drawn = np.where(den > 0, (w @ sums) / np.where(den > 0, den, 1.0), np.nan)
        low, high = bootstrap.percentile_interval(drawn, draws.alpha)
    else:
        low, high = _NAN, _NAN
    n = int((counts > 0).sum())
    return {"task_set": subset, "offset_days": offset, "mean_score": mean, "ci_low": low, "ci_high": high, "n": n}


def curve(layout: Layout, det: Detector, *, subset: str) -> pd.DataFrame:
    """A development diagnostic: every candidate threshold of the selection data's grid swept on this subset,
    columns ``task_set``, ``candidate``, ``threshold``, ``false_alarm_rate`` (the controls' false alarms, runs, per
    cold person-year), ``sensitivity`` (on the contiguous stretches), ``chance_analytic``. The record's curve is
    ``analysis.novelty.measures.curve`` (the hit rate, the chance reference and the improvement from the
    pairs).

    Read on any subset (the selection data, ``task_select``, ``task_evaluate`` once unsealed). ``chance_analytic`` is
    floor (a) at each candidate's own alarm rate (its alarms over the subset's scored, non-frozen windows, as
    :func:`read`'s ``p``), over the primary starts' scored, non-frozen windows at lead 0: at the detector's own
    threshold it is :func:`read`'s ``chance_analytic`` at lead 0. NaN at every candidate where floor (a) does not
    apply (a stretch longer than *R*: :func:`read`'s row at lead 0 carries the note), or with no start or no
    scored window.

    The alarms on frozen windows (scored, but no chance for floor (a)) are counted by a second run over only the
    people with a frozen, scored window: the policies step each person on their own, so it is exact.
    """
    configuration = det.configuration
    grid = det.grid
    core = layout.controls & (layout.cold_days > 0)
    years = float(layout.cold_days[core].sum()) / episodes.PERSON_YEAR_DAYS
    starts = layout.starts
    rows = starts["row"].to_numpy(dtype="int64")
    lo, hi = starts["lo"].to_numpy(dtype="int64"), starts["hi"].to_numpy(dtype="int64")
    windows = list(zip(rows.tolist(), lo.tolist(), hi.tolist()))
    run = alarms.run_policy(layout.series, configuration.policy, configuration.m, grid, quiet_period=det.quiet_period,
                            count_mask=layout.cold & core[:, None], windows=windows)
    counted = run.counted.sum(axis=0)
    hits = (run.first >= 0).sum(axis=0)
    chance = np.full(grid.size, np.nan)
    scored = _scored(layout, det)
    n_scored = int(scored.sum())
    if len(starts) and n_scored and grid.size:
        # A start's stretch at lead 0 (the hit stretch itself, ``_start_counts``' lead 0).
        top = np.minimum(hi, starts["anchor_col"].to_numpy(dtype="int64"))
        chances = _count(_prefix(scored), rows, lo, top)
        if episodes.analytic_floor_applies(np.maximum(top - lo + 1, 0), det.quiet_period):
            stat = layout.series.values[configuration.policy.statistic(configuration.m)]
            frozen = _flag(layout, "frozen") & ~np.isnan(stat)
            on_frozen = np.zeros(grid.size, dtype="int64")
            if frozen.any():
                keep = frozen.any(axis=1)
                some = layout.take(keep)
                on_frozen = alarms.run_policy(some.series, configuration.policy, configuration.m, grid,
                                              quiet_period=det.quiet_period,
                                              count_mask=frozen[keep]).counted.sum(axis=0)
            rates = (run.n_alarms.sum(axis=0) - on_frozen) / n_scored
            chance = np.array([episodes.chance_analytic(chances, rate) for rate in rates])
    out = pd.DataFrame({"candidate": np.arange(grid.size), "threshold": grid,
                        "false_alarm_rate": counted / years if years > 0 else np.full(grid.size, np.nan),
                        "sensitivity": hits / len(starts) if len(starts) else np.full(grid.size, np.nan),
                        "chance_analytic": chance})
    out.insert(0, "task_set", pd.array([subset] * len(out), dtype="string"))
    return out


def score_contrast(layout: Layout, *, m: int, subset: str, bootstrap_n: int, seed: int,
                   alpha: float) -> dict[str, t.Any]:
    """A round's daily scores on its starts' hit-stretch days against the same people's cold days, no choice involved:
    the pooled mean of ``daily.m<m>`` over every hit-stretch day with a score,
    less its mean over the start-holders' cold days, with a people-resampling interval over the start-holders."""
    values = layout.series.values[f"daily.m{m}"]
    present = ~np.isnan(values)
    filled = np.where(present, values, 0.0)
    holders = layout.has_start
    hot = np.zeros(values.shape, dtype=bool)
    for row, lo, hi in zip(layout.starts["row"].astype(int), layout.starts["lo"].astype(int),
                           layout.starts["hi"].astype(int)):
        if hi >= lo:
            hot[row, max(lo, 0):max(min(hi + 1, values.shape[1]), 0)] = True
    hot &= present
    cold = layout.cold & present & holders[:, None]
    h_sum, h_n = (filled * hot).sum(axis=1), hot.sum(axis=1)
    c_sum, c_n = (filled * cold).sum(axis=1), cold.sum(axis=1)

    def diff(w):
        weights = holders.astype("float64") if w is None else w * holders
        hn, cn = float(weights @ h_n), float(weights @ c_n)
        if hn <= 0 or cn <= 0:
            raise ValueError("no scored day")
        return float(weights @ h_sum) / hn - float(weights @ c_sum) / cn

    rng = bootstrap.draw_seed(seed, "novelty-score-contrast", subset)
    draws = _people_draws(layout, holders, bootstrap_n, rng, alpha)
    hot_mean = float(h_sum.sum() / h_n.sum()) if h_n.sum() else _NAN
    cold_mean = float(c_sum.sum() / c_n.sum()) if c_n.sum() else _NAN
    low, high = draws.interval(diff, holders & ((h_n > 0) | (c_n > 0)))
    return {"task_set": subset, "output": f"daily.m{m}", "hot_mean": hot_mean, "cold_mean": cold_mean,
            "difference": _value(diff), "ci_low": low, "ci_high": high, "n_starts": int(len(layout.starts)),
            "n_people": int(holders.sum()), "n_hot_days": int(h_n.sum()), "n_cold_days": int(c_n.sum())}


@dataclasses.dataclass
class _Firing:
    """One feature's or domain's firing, summarised per scored start and per person (:func:`posthoc`): the first
    firing column in the hit stretch (−1 none), the stretch's firing and scored windows, and each person's scored
    cold days it is quiet on and scored cold days in all."""

    first: np.ndarray
    n_fire: np.ndarray
    n_present: np.ndarray
    quiet: np.ndarray
    total: np.ndarray

    @classmethod
    def empty(cls, n_starts: int, n_people: int) -> "_Firing":
        return cls(first=np.full(n_starts, -1, dtype="int64"), n_fire=np.zeros(n_starts, dtype="int64"),
                   n_present=np.zeros(n_starts, dtype="int64"), quiet=np.zeros(n_people, dtype="int64"),
                   total=np.zeros(n_people, dtype="int64"))


def _firings(frames: t.Iterable[pd.DataFrame], layout: Layout, direction: t.Mapping[str, str]
             ) -> dict[str, dict[str, _Firing]]:
    """Every feature's and domain's :class:`_Firing`, laid out a block of people at a time.

    Each frame holds whole people (all of a person's rows): it is laid out on its own people's rows of the
    layout's grid, at the grid's full width, so each summary is what the whole grid gives, and memory holds one
    frame's people at a time. A name met in a later frame starts from no firing for everyone before it, as the
    whole grid would give them. A person in two frames is refused.
    """
    pid = "participant_id"
    starts = layout.starts
    s_rows = starts["row"].to_numpy(dtype="int64")
    lo, hi = starts["lo"].to_numpy(dtype="int64"), starts["hi"].to_numpy(dtype="int64")
    n_people, n_days = layout.series.restart.shape
    seen = np.zeros(n_people, dtype=bool)
    out: dict[str, dict[str, _Firing]] = {"feature": {}, "domain": {}}
    for feature_rows in frames:
        rows_frame = feature_rows.loc[feature_rows["output"].astype(str).str.match(r"^(feature|domain)\.[^.]+$")]
        codes = layout.people.get_indexer(rows_frame[pid].astype(str))
        days = pd.DatetimeIndex(rows_frame["date"]).values.astype("datetime64[D]").astype("int64")
        ok = codes >= 0
        cols = np.where(ok, days - layout.series.first_day[np.maximum(codes, 0)], -1)
        ok &= (cols >= 0) & (cols < n_days)
        output = rows_frame["output"].astype(str).to_numpy()
        names = {kind: sorted({o.split(".", 1)[1] for o in set(output) if o.startswith(kind + ".")})
                 for kind in ("feature", "domain")}
        for kind, kind_names in names.items():
            for name in kind_names:
                out[kind].setdefault(name, _Firing.empty(len(s_rows), n_people))
        block = np.unique(codes[ok])
        if block.size == 0:
            continue
        if seen[block].any():
            raise ValueError("a person's feature rows are in two frames: each frame holds whole people")
        seen[block] = True
        local = np.searchsorted(block, codes)
        mine = np.isin(s_rows, block)
        b_rows = np.searchsorted(block, s_rows[mine])
        b_lo, b_hi = lo[mine], hi[mine]
        cold = layout.cold[block]
        value = rows_frame["value"].to_numpy(dtype="float64")
        for kind, kind_names in names.items():
            for name in kind_names:
                here = ok & (output == f"{kind}.{name}")
                grid = np.full((block.size, n_days), np.nan)
                grid[local[here], cols[here]] = value[here]
                present = ~np.isnan(grid)
                if kind == "feature":
                    level = models_schema.unusualness(grid, models_schema.direction_kinds([name], direction)[0])[1]
                else:
                    level = grid
                fires = present & (level >= FIRE_LEVEL)
                firing = out[kind][name]
                firing.first[mine] = _first_in(_next(fires), b_rows, b_lo, b_hi)
                firing.n_fire[mine] = _count(_prefix(fires), b_rows, b_lo, b_hi)
                firing.n_present[mine] = _count(_prefix(present), b_rows, b_lo, b_hi)
                cold_present = cold & present
                firing.quiet[block] = (cold_present & ~fires).sum(axis=1)
                firing.total[block] = cold_present.sum(axis=1)
    return out


def posthoc(feature_rows: pd.DataFrame | t.Iterable[pd.DataFrame], layout: Layout, *, direction: t.Mapping[str, str],
            subset: str, bootstrap_n: int, seed: int, alpha: float) -> pd.DataFrame:
    """Each feature's and domain's own readings, rows of :data:`POSTHOC_COLUMNS`.

    A feature *fires* on a window when its unusualness (``models.schema.unusualness`` of its stored *q*, in the
    experiment's ``direction``) reaches :data:`FIRE_LEVEL`; a domain when its stored directional re-ranked score
    does. Per feature or domain: ``sensitivity`` (the share of scored starts it fires on in the hit stretch),
    ``alarm_intensity`` (over the starts with a scored window in the stretch, the mean share of those windows it
    fires on), ``specificity`` (the share of the controls' scored cold days it does not fire on), ``lead_time_median``
    (anchor less its first firing in the stretch, over the starts it fires on) and ``first_to_fire_rate`` (over
    the starts any feature, or any domain, fires on, the share where it fires first; a tie counts for each).

    Parameters
    ----------
    feature_rows : pandas.DataFrame or iterable of pandas.DataFrame
        The round's ``feature_scores`` rows of the subset's people, ``feature.<name>`` and ``domain.<name>``: one
        frame, or frames each holding whole people (a round's parts a few at a time,
        ``models.io.runs.iter_round_scores``), laid out one at a time (:func:`_firings`), so memory holds one
        frame's people; the readings are the same either way.
    """
    frames = [feature_rows] if isinstance(feature_rows, pd.DataFrame) else feature_rows
    firings = _firings(frames, layout, direction)
    starts = layout.starts
    s_rows = starts["row"].to_numpy(dtype="int64")
    anchor = starts["anchor_col"].to_numpy(dtype="int64")
    core = layout.controls & (layout.cold_days > 0)
    n_people = layout.series.restart.shape[0]
    rng = bootstrap.draw_seed(seed, "novelty-posthoc", subset)
    draws = _people_draws(layout, layout.has_start, bootstrap_n if n_people else 0, rng, alpha)
    records: list[dict[str, t.Any]] = []
    for kind in ("feature", "domain"):
        firsts: dict[str, np.ndarray] = {}
        for name in sorted(firings[kind]):
            firing = firings[kind][name]
            first, n_fire, n_present = firing.first, firing.n_fire, firing.n_present
            firsts[name] = first
            n = len(s_rows)
            add = _posthoc_adder(records, subset, kind, name)
            fn = _share((first >= 0).astype("float64"), s_rows)
            add("sensitivity", _value(fn), draws.interval(fn), n)
            has = n_present > 0
            fn = _share(np.where(has, n_fire / np.maximum(n_present, 1), 0.0)[has], s_rows[has])
            add("alarm_intensity", _value(fn), draws.interval(fn), int(has.sum()))
            quiet = firing.quiet.astype("float64")
            total = firing.total.astype("float64")

            def specificity(w, quiet=quiet, total=total):
                weights = core.astype("float64") if w is None else w * core
                den = float(weights @ total)
                if den <= 0:
                    raise ValueError("no scored cold day")
                return float(weights @ quiet) / den

            add("specificity", _value(specificity), draws.interval(specificity, core & (total > 0)),
                int(core.sum()))
            fired = first >= 0
            fn = _lead((anchor - first)[fired].astype("float64"), s_rows[fired])
            add("lead_time_median", _value(fn), draws.interval(fn), int(fired.sum()))
        if firsts:
            stack = np.vstack([np.where(f >= 0, f, np.iinfo("int64").max) for f in firsts.values()])
            earliest = stack.min(axis=0)
            any_fire = earliest < np.iinfo("int64").max
            for name, row_first in zip(firsts, stack):
                fn = _share((row_first == earliest)[any_fire].astype("float64"), s_rows[any_fire])
                _posthoc_adder(records, subset, kind, name)("first_to_fire_rate", _value(fn), draws.interval(fn),
                                                            int(any_fire.sum()))
    out = pd.DataFrame(records, columns=POSTHOC_COLUMNS)
    for c in ("task_set", "kind", "name", "metric"):
        out[c] = out[c].astype("string")
    return out


def _posthoc_adder(records, subset, kind, name):
    def add(metric, value, ci, n):
        records.append({"task_set": subset, "kind": kind, "name": name, "metric": metric, "value": float(value),
                        "ci_low": float(ci[0]), "ci_high": float(ci[1]), "n": int(n)})
    return add

