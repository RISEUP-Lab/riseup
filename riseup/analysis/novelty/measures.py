"""The measures of a chosen detector on a set read.

Once the development set has chosen a detector and set its thresholds to the two budgets
(``analysis.novelty.calibrate``), its alarms on a set read are fixed, and this module counts its measures,
**at each budget** (rows' ``budget``: the strict, then the lenient, then each secondary budget the experiment names,
``calibrate.Downstream.secondary``, read at the same configuration; each row carries the budget's value, and
``calibrate.budget_names`` its name). A secondary budget's rows are the same measures: they choose nothing, and no
conclusion rests on them:

- **on the starts and their pairs** (``Layout.hot``, ``Layout.pairs``): ``hit_rate`` over every scored start and
  ``hit_rate_paired`` over the starts holding a control, ``chance_reference``, ``improvement_over_chance`` (the
  primary measure, the mean of ``hit − chance`` over the paired starts) with ``beats_chance`` (1 when the interval of
  the improvement lies above zero; evidence only on ``task_evaluate``, since on the selection data the improvement
  is the largest of the configurations searched), ``unpaired_starts`` (kept without a control), ``chance_random`` (the
  random-alarm check at the controls' rate, with the detector's quiet period, ``metrics.episodes.chance_random``:
  ``λ d / 365.25`` for a start of *d* hot days within the quiet period *R*, the renewal share beyond it, a start
  whose hot days fall in more than one run given the share of *d* consecutive days and counted in the note
  (:data:`SPLIT_HOT_DAYS_NOTE`); NaN with :data:`QUIET_PERIOD_RATE_NOTE` at a rate of ``365.25 / R`` or more a
  person-year) and ``chance_random_poisson`` beside it (the form
  without a quiet period), ``within_person_ratio`` (the Mantel-Haenszel ratio of each case's hot days in alarm to their
  cold days in alarm on which the detector had learned for about as long, ``analysis.novelty.within_person``; its ``n``
  the cases with such days) with ``above_1``, and ``within_person_hot_days_share``, the share of the hot days that have
  such a cold day and so enter it. ``beats_chance`` and ``above_1`` say where an interval lies, for every detector at
  every budget, and conclude nothing;
- **the conclusion**, ``warns``: 1 where the detector beats both references, ``beats_chance`` and ``above_1`` both 1,
  from the same case draws, else 0. A study draws one, so the row is written only for its **main detector** (``main``),
  on the task's own starts and at the strict budget; every other detector, budget and labelling is given with its
  intervals and no such row. The matched control cancels the calendar but not what sets the people who fall ill apart at
  all times; the case's own cold days cancel the person but not the calendar; so a detector warns only where it beats
  both. It concludes and never chooses: detectors are compared on the improvement over chance, settings chosen on it
  and on the within-person reference's point estimate on the development set (``analysis.novelty.calibrate``), and
  ``warns`` is a finding only on ``task_evaluate``, as ``beats_chance`` is;
- **two checks of the within-person reference**, in no conclusion: ``within_person_ratio_controls`` (``population``
  ``controls``), the same ratio on the matched controls, their pseudo-episodes' days against their other cold days,
  which should lie near 1 since nothing is known to happen on them (``within_person.control_counts``); and the
  controls' ``false_alarms_per_person_year`` in each band of days learned (``stratum`` ``days_learned=<band>``,
  ``within_person.LEARNED_LABELS``: each false alarm in the band of its first cold day, over that band's cold days),
  which shows whether the detector alarms more the longer it has learned;
- **the separation**, a secondary measure without a threshold, in no conclusion and no choice
  (``analysis.novelty.separation``): the probability that the strongest score of a start's hot days is higher than that
  of a window in which nothing happened, 0.5 when the detector cannot tell them apart. ``separation`` reads the starts
  against their pseudo-episodes, ``separation_own_windows`` against ordinary windows of their own cases; each one's
  ``n`` is the starts compared, and ``separation_left_out`` and ``separation_own_windows_left_out`` count the others by
  reason (``stratum`` ``reason=<reason>``, ``n`` their cases). No budget: they read the scores, not the alarms;
- **on the cold days**: ``false_alarms_per_person_year`` and ``time_in_warning`` of the ``controls`` (the primary
  count, each control once) and the false alarms of the ``cases`` (the secondary one), false alarms counted as runs
  (``metrics.episodes.alarm_runs``); the controls serving more than one start (``controls_serving_several`` and the
  starts they serve), and how far they join the cases: the number of ``linked_groups`` the case draws resample, and
  the most cases and the most scored starts one of them holds (``largest_linked_group_cases``,
  ``largest_linked_group_starts``; ``population`` ``cases``); the pairs the placement left out, by reason
  (``pairs_refused``, ``stratum`` ``reason=<reason>``, ``layout.PAIR_REFUSALS``: a control outside the layout, a
  control not cold on every day of the pseudo-episode), whose starts stay in the hit rate without that control.
  Each of these rows' ``n`` is the people its count is of
  (a row whose value is a count of people has those people as its ``n``): the controls counted; every case; that
  group's cases; the cases of the group with the most starts; the cases whose starts lost a pair. ``starts_served_by_several`` keeps every pair as its
  ``n``, the base it counts starts over; the **spread** among controls with at least a
  person-year of cold days (its deciles, ``false_alarms_per_person_year`` with ``stratum`` ``decile=<q>``, and
  ``share_without_false_alarm``; where no control has a person-year of cold days the ten rows are written
  with no value and :data:`NO_STEADY_CONTROL_NOTE`);
- **lead time**: ``improvement_within`` the last *d* days before the record (``lead_days`` *d*, from 1 to the
  longest window), and for each day *k* before the record ``share_in_alarm_starts`` and ``share_in_alarm_pseudo``
  (``lead_days`` *k*): among the starts holding a placed control for which that day is hot, the share in alarm on
  it, and the same on their pseudo-episodes (descriptive, no interval);
- **burden** where the caller gives the study population's cold person-years *C* and scored starts *S*:
  ``burden`` = *F C / (h S)*, false alarms raised for each start detected, and ``burden_beyond_chance`` =
  *F C / ((h − c) S)*, those raised for each start detected beyond chance, *h* and the chance reference *c* both over
  the paired starts, so *h − c* is the improvement. It has no value where the improvement is not above zero
  (:data:`NO_GAIN_NOTE`), and an interval only where the improvement's own lies above zero
  (:data:`NO_GAIN_INTERVAL_NOTE`). A draw with no gain over chance counts there as an unlimited number, at the top of the
  interval, since leaving it out would lower the upper end (:data:`UNLIMITED_NOTE` counts such draws);
- **the scored days** (``stratum`` :data:`SCORED_DAYS`, second readings of missing wear): the controls'
  ``false_alarms_per_person_year`` over their scored cold days, and ``within_person_ratio`` comparing scored hot days
  with scored cold days in the same bands of days learned. A day is scored where the chosen detector has a score on it,
  the only days it can alarm on, so the alarms counted are the main rows' and only the days they are set against change;
- **the valid-days pairs** (``stratum`` :data:`VALID_DAYS_PAIRS`, the sensitivity analysis of missing wear): the hit
  rate, the chance reference and the improvement over the pairs whose case and control each hold **noon valid days**
  on at least ⌈d/2⌉ of the case's *d* hot days, and ``pairs_dropped``; beside them ``case_side_starts``, the scored
  starts passing on the case side alone. The valid days are the round's ``burn_in`` rows
  (``alarms.DaySeries.valid``: every eligible window, the same for every detector of one task, whatever it scores),
  never the chosen detector's scored days, so the pairs kept do not move with the detector. Under a task of one worn
  hour the ``burn_in`` rows mark the days with a worn hour, so those are its valid days;
- beside the headline, two development diagnostics: ``cold_days_scored_share`` (the controls' cold days with a score)
  and ``hot_days_scored_share`` (the starts' hot days with a score).

On the evaluation set the thresholds, set on the development set, may not keep their budgets. :func:`budgets_kept` says
so: ``budget_not_kept``, 1 where the whole interval of the controls' false alarms per person-year lies above the budget,
and there the hit rate and the chance reference **at** the budget, read off the set's own curve (:func:`curve`).

Two more readings give a chosen detector apart by group, the groups set by the caller
(``analysis.novelty.groups``), and conclude nothing: :func:`by_start_group`, the hit rate, the chance reference and
the improvement by the cases' characteristics, at the strict budget (``stratum`` ``start_group=<grouping>:<group>``);
and :func:`by_control_group`, the chance reference and the controls' false alarms by the controls' care before the
start, at every budget (``stratum`` ``control_group=<characteristic>:<group>``). Their intervals come from the same
draws as :func:`read`'s, so a group holding everyone gives :func:`read`'s rows.

Two readings ask whether the detector alarms more in some windows of time, and conclude nothing: :func:`around_events`,
the controls' false alarms around other recorded events (``reading`` :data:`OTHER_EVENTS`); and
:func:`by_control_windows`, their alarms in the windows a study names in their lives (``reading``
:data:`CONTROL_WINDOWS`), by their false alarms or by the within-person ratio with those days in place of the hot days.

**Uncertainty**: 95% percentile intervals from people-resampling
draws, no strata, two families seeded apart. A **case draw** resamples the cases (people holding a scored start of the
set read) by **linked group** (``Layout.linked_groups``: the cases joined through a shared control, directly or
through other cases, a case linked to no other a group of its own), each group with all its cases' scored starts and
the pseudo-episodes matched to them, so one control's alarms never count twice as independent evidence of chance: the
hit rate, the chance reference, the improvement, the within-person ratio, the separations, the lead-time curve and the
burden's hit rate. The false alarms are resampled person by person, the people on whose cold days they are counted: a **control
draw** resamples the controls with a cold day, each once, for their own false alarms, time in warning, spread and
within-person ratio; the
cases' false alarms resample the cases one by one, on the case draws' seed (with no control shared, the case draws
are these same draws). Both families are seeded by the set read alone, so every rung read on the same set draws the
same people: the per-draw improvements (:class:`Measures` ``draws``) are paired across rungs, and :func:`compare`
takes their differences. A case-side row whose cases form fewer than two linked groups has no interval, since no draw
can differ from them, and says so in its ``note`` (:data:`FEW_GROUPS_NOTE`): ``beats_chance``, ``above_1`` and
``warns`` then read 0 for want of an interval, and ``warns`` keeps in its note why either reference has none. A draw in
which a ratio has no value (no cold day in alarm, no start hit, no false alarm outside the events'
windows) is left out of the ratio's interval, and the row's note counts such draws (:data:`LEFT_OUT_NOTE`; no such note
where every draw has a value): the within-person ratios, the burden and the rate ratios around other events. So is a
draw holding none of the starts a separation compares.

Readings never choose: nothing here is read back by a choice. Pure: arrays in, frames out.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import typing as t

import numpy as np
import pandas as pd

from riseup.analysis import bootstrap
from riseup.analysis.metrics import episodes
from riseup.analysis.novelty import alarms, calibrate, separation, within_person
from riseup.analysis.novelty import groups as group_rules
from riseup.analysis.novelty.calibrate import chance_of
from riseup.analysis.novelty.layout import PAIR_REFUSALS, Layout
from riseup.preprocessing.outcomes import control_windows

__all__ = [
    "CASE_DRAWS",
    "COMPARISON_COLUMNS",
    "CONTROL_DRAWS",
    "CONTROL_GROUP",
    "CONTROL_WINDOWS",
    "CURVE_AT_BUDGET",
    "UNREACHED_ON_CURVE_NOTE",
    "FEW_CONTROLS_NOTE",
    "FEW_GROUPS_NOTE",
    "LEFT_OUT_NOTE",
    "MEASURE_COLUMNS",
    "NO_COLD_DAY_IN_BAND_NOTE",
    "NO_CONTROL_IN_GROUP_NOTE",
    "NO_GAIN_INTERVAL_NOTE",
    "NO_GAIN_NOTE",
    "NO_PAIR_IN_GROUP_NOTE",
    "NO_PAIR_NOTE",
    "NO_SHARED_DAY_NOTE",
    "NO_START_IN_GROUP_NOTE",
    "NO_STEADY_CONTROL_NOTE",
    "PRIMARY",
    "NO_VALID_DAYS_NOTE",
    "NO_WINDOW_NOTE",
    "NO_WINDOW_RATIO_NOTE",
    "QUIET_PERIOD_RATE_NOTE",
    "SCORED_DAYS",
    "SPLIT_HOT_DAYS_NOTE",
    "START_GROUP",
    "UNLIMITED_NOTE",
    "VALID_DAYS_PAIRS",
    "Measures",
    "CURVE_COLUMNS",
    "EVENT_BASELINE_DAYS",
    "OTHER_EVENTS",
    "around_events",
    "budgets_kept",
    "by_control_group",
    "by_control_windows",
    "by_start_group",
    "compare",
    "curve",
    "lies_above",
    "read",
]

#: The seed stream of the case draws (module docstring): ``(seed, CASE_DRAWS, set read)``.
CASE_DRAWS: str = "novelty-case-draws"
#: The seed stream of the control draws, apart from the case draws.
CONTROL_DRAWS: str = "novelty-control-draws"
#: The reading name of the task's own labelling.
PRIMARY: str = "primary"
#: The rows' columns: the same as ``analysis.novelty.readings.READING_COLUMNS``, so one reader reads both tables.
MEASURE_COLUMNS: list[str] = ["task_set", "reading", "population", "budget", "lead_days", "stratum", "metric",
                              "value", "ci_low", "ci_high", "n", "note"]
#: :func:`compare`'s rows: one per named pair of rungs, set read, reading and budget.
COMPARISON_COLUMNS: list[str] = ["task_set", "reading", "budget", "first", "second", "metric", "value", "ci_low",
                                 "ci_high", "n"]
#: :func:`curve`'s columns (before ``rung``). A curve without ``chance_random_poisson`` was written before the
#: random-alarm check took its quiet-period form, so its record is refused for that first
#: (``analysis.novelty.diagnostics.check_chance_random_form``), and the column has no entry in
#: ``diagnostics.ADDED_COLUMNS``: such a curve never reads back with it NaN.
CURVE_COLUMNS: list[str] = ["task_set", "candidate", "threshold", "false_alarms_per_person_year", "hit_rate",
                            "chance_reference", "improvement_over_chance", "chance_random", "chance_random_poisson"]
#: The reading name of the alarms around other events.
OTHER_EVENTS: str = "other_events"
#: The reading name of the alarms in the controls' windows (:func:`by_control_windows`).
CONTROL_WINDOWS: str = "control_windows"
#: The days either side of an event's window over which the share in alarm is read, as a baseline.
EVENT_BASELINE_DAYS: int = 28
#: The note of a measure over the pairs where no start holds a control.
NO_PAIR_NOTE: str = "no scored start holds a matched control in this set: no chance reference"
#: The note of a separation with no value because no start has a window with a scored day in common.
NO_SHARED_DAY_NOTE: str = "no scored start shares a scored day with a window to compare it with"
#: The note of a case-side row with no interval because its cases form one linked group or none: every case draw is
#: then the sample itself (``analysis.bootstrap.can_vary``), so ``beats_chance`` and ``above_1`` read 0 for want of an
#: interval, not because one lies at or below its line.
FEW_GROUPS_NOTE: str = ("no interval: the cases read here form fewer than two linked groups, so no case draw can "
                        "differ from them")
#: What a ratio's row says of the draws in which it has no value, left out of its interval: ``{n}`` of ``{of}``.
LEFT_OUT_NOTE: str = "{n} of {of} bootstrap samples have no value and are left out of the interval"
#: The note of a ``burden_beyond_chance`` row with no value.
NO_GAIN_NOTE: str = ("the improvement over chance is not above zero: no start is hit beyond chance, so there is no "
                     "number of false alarms for each")
#: The note of a ``burden_beyond_chance`` row with a value and no interval.
NO_GAIN_INTERVAL_NOTE: str = "no interval: the improvement over chance's own interval does not lie above zero"
#: What a ``burden_beyond_chance`` row says of the draws with no gain over chance, unlimited in its interval.
UNLIMITED_NOTE: str = ("{n} of {of} bootstrap samples hit no start beyond chance and count as an unlimited number of "
                       "false alarms in the interval")
#: The ``stratum`` of the second readings over the scored days alone (module docstring).
SCORED_DAYS: str = "scored_days"
#: The ``stratum`` of the hit rate and the chance reference read off a set's curve at a budget its threshold did not
#: keep (:func:`budgets_kept`).
CURVE_AT_BUDGET: str = "curve_at_budget"
#: What those rows say where no candidate of the set's own curve keeps the budget (:func:`budgets_kept`).
UNREACHED_ON_CURVE_NOTE: str = "no candidate threshold keeps this budget with every higher candidate on this set's curve"
#: The ``stratum`` of the valid-days pairs analysis: the pairs whose case and control each hold noon valid
#: days on at least half the case's hot days (⌈d/2⌉ of *d*), the valid days the round's ``burn_in`` rows cover.
VALID_DAYS_PAIRS: str = "valid_days_pairs"
#: The note of the valid-days rows of a layout whose rows carry no ``burn_in`` (``alarms.DaySeries.valid`` ``None``, a
#: layout built by hand): which days were valid cannot be told, so no pair is kept or dropped.
NO_VALID_DAYS_NOTE: str = "the rows carry no burn_in: which days were noon valid days cannot be told"
#: The note of a ``chance_random`` row with no number: the rate it is read at (the ``false_alarms_per_person_year`` row
#: of the controls at the same budget) is ``365.25 / R`` or more a person-year, which random alarms *R* days apart
#: cannot reach (``metrics.episodes.QuietPeriodRateError``).
QUIET_PERIOD_RATE_NOTE: str = ("the controls' false alarms per person-year are at least 365.25 / R: random alarms at "
                               "least R days apart cannot come that often, so the random-alarm check has no share")
#: The note of a ``chance_random`` row over starts some of whose hot days fall in more than one run
#: (``layout.HotDays.one_run``), ``{n}`` their number: such a start is given the share of its *d* hot days as *d*
#: consecutive days, which in every case computed overstates its chance level, so a
#: detector's margin over the check is understated there. No note where every start's hot days are one run.
SPLIT_HOT_DAYS_NOTE: str = ("starts whose hot days fall in more than one run, each given the share of its d hot days as "
                            "consecutive days: {n}")
#: The note of the spread's rows (the deciles and ``share_without_false_alarm``) where no control has a person-year
#: of cold days: there is no control to read a rate of their own on.
NO_STEADY_CONTROL_NOTE: str = ("no control in this set has at least a person-year of cold days: the spread of the "
                               "controls' false alarms is not read")
#: The note of a band of days learned (``within_person.LEARNED_BANDS``) in which no control has a cold day.
NO_COLD_DAY_IN_BAND_NOTE: str = "no control in this set has a cold day in this band of days learned"
#: The ``stratum`` key of :func:`by_start_group`'s rows: ``start_group=<grouping>:<group>``, and
#: ``start_group=<grouping>`` for the row over a whole grouping.
START_GROUP: str = "start_group"
#: The ``stratum`` key of :func:`by_control_group`'s rows, as :data:`START_GROUP`'s.
CONTROL_GROUP: str = "control_group"
#: The note of a group's rows where no scored start, none holding a control, or no control is in it.
NO_START_IN_GROUP_NOTE: str = "no scored start of this set is in this group"
NO_PAIR_IN_GROUP_NOTE: str = "no scored start in this group holds a matched control in this set: no chance reference"
NO_CONTROL_IN_GROUP_NOTE: str = "no control of this set with a cold day is in this group"
#: The deciles of the controls' false alarms per person-year (the spread).
DECILES: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
#: The notes of :func:`by_control_windows`' rows: a kind none of whose windows is read; a ratio that has no value though
#: there are windows; a ratio without an interval, since one control's draws cannot differ.
NO_WINDOW_NOTE: str = "no control of this set with a cold day has a window of this kind that holds one"
NO_WINDOW_RATIO_NOTE: str = ("no ratio: no control has, in one band of days learned, a cold day in a window and a cold day "
                             "in alarm outside them")
FEW_CONTROLS_NOTE: str = "no interval: fewer than two controls are compared, so no draw can differ from them"
_NAN = float("nan")


@dataclasses.dataclass(frozen=True)
class Measures:
    """What :func:`read` gives: the rows (:data:`MEASURE_COLUMNS`), and per budget the improvement over chance under
    each case draw (``draws``, ``{budget: (B,)}``), with the hash of the cases and their linked groups they were drawn
    over (``cases``), so two rungs' draws are compared only when they resample the same groups (:func:`compare`)."""

    rows: pd.DataFrame
    draws: dict[float, np.ndarray]
    cases: str


def _ids_hash(ids: t.Sequence[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()[:16]


def _draws(clusters: np.ndarray, keep: np.ndarray, n: int, seed: int, *parts: object) -> np.ndarray:
    """``(n, P)`` weights: the people ``keep`` marks resampled by their ``clusters`` (a person's id, each person once;
    or a linked group, its people together), the others 0."""
    weights = np.zeros((int(n), len(clusters)))
    at = np.flatnonzero(keep)
    if n > 0 and at.size:
        weights[:, at] = bootstrap.cluster_weights(clusters[at], int(n), bootstrap.draw_seed(seed, *parts))
    return weights


def _interval(values: np.ndarray, alpha: float, can_vary: bool) -> tuple[float, float]:
    if values.size == 0 or not can_vary:
        return _NAN, _NAN
    return bootstrap.percentile_interval(values, alpha)


def _interval_with_unlimited(values: np.ndarray, alpha: float, can_vary: bool) -> tuple[float, float]:
    """:func:`_interval` over draws of which some are ``inf``: they keep their place at the top instead of being left
    out (a NaN draw still is), and an end that falls among them is ``inf``, an interval without an upper bound."""
    kept = np.sort(values[~np.isnan(values)])
    if kept.size == 0 or not can_vary:
        return _NAN, _NAN

    def at(share: float) -> float:
        place = share * (kept.size - 1)
        below, above = float(kept[math.floor(place)]), float(kept[math.ceil(place)])
        return below if below == above else below + (place - math.floor(place)) * (above - below)

    return at(alpha / 2.0), at(1.0 - alpha / 2.0)


def lies_above(interval: tuple[float, float], bound: float) -> bool:
    """Whether an interval lies strictly above ``bound``: its lower end is a number greater than ``bound``. An
    interval that touches the bound does not, and a row without an interval (NaN ends) never does. The one rule of
    ``beats_chance`` (above 0) and ``above_1`` (above 1)."""
    low = float(interval[0])
    return bool(math.isfinite(low) and low > bound)


def _notes(*notes: str | None) -> str | None:
    """The notes given, joined by ``"; "`` (the readings' convention); ``None`` with none."""
    kept = [n for n in notes if n]
    return "; ".join(kept) if kept else None


def _few(groups_vary: bool) -> str | None:
    """:data:`FEW_GROUPS_NOTE` where the case draws over these groups cannot vary, else ``None``."""
    return None if groups_vary else FEW_GROUPS_NOTE


def _left_out(draws: np.ndarray, can_vary: bool) -> str | None:
    """:data:`LEFT_OUT_NOTE` where an interval is taken over ``draws`` and some of them have no value, else ``None``."""
    lost = int((~np.isfinite(draws)).sum()) if can_vary else 0
    return LEFT_OUT_NOTE.format(n=lost, of=int(draws.size)) if lost else None


class _Rows:
    def __init__(self, subset: str, reading: str):
        self.subset, self.reading = subset, reading
        self.rows: list[dict[str, t.Any]] = []

    def add(self, metric: str, value: float, ci: tuple[float, float] = (_NAN, _NAN), *, n: int,
            population: str | None = None, budget: float | None = None, lead: int | None = None,
            stratum: str | None = None, note: str | None = None) -> None:
        self.rows.append({"task_set": self.subset, "reading": self.reading, "population": population,
                          "budget": _NAN if budget is None else float(budget), "lead_days": lead, "stratum": stratum,
                          "metric": metric, "value": float(value), "ci_low": float(ci[0]), "ci_high": float(ci[1]),
                          "n": int(n), "note": note})

    def frame(self) -> pd.DataFrame:
        out = pd.DataFrame(self.rows, columns=MEASURE_COLUMNS)
        out["lead_days"] = out["lead_days"].astype("Int64")
        for c in ("task_set", "reading", "population", "stratum", "metric", "note"):
            out[c] = out[c].astype("string")
        return out


def _weighted(weights: np.ndarray, values: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """``(B,)``: the weighted mean of ``values`` over the items ``keep`` marks under each draw (NaN for an empty one)."""
    w = weights[:, keep]
    total = w.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 0, (w @ values[keep]) / np.where(total > 0, total, 1.0), np.nan)


def _rate(weights: np.ndarray, counts: np.ndarray, days: np.ndarray, scale: float = episodes.PERSON_YEAR_DAYS):
    """``(B,)``: ``Σ w·counts / (Σ w·days / scale)`` under each draw (NaN for an empty one)."""
    den = weights @ days
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (weights @ counts) / np.where(den > 0, den, 1.0) * scale, np.nan)


def _leads(layout: Layout, alarm: np.ndarray, rows: np.ndarray, items: np.ndarray, width: int
           ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For the starts ``items`` placed on ``rows``: the nearest lead (days before the record) of a hot day in alarm
    (``(n,)``, ``width + 1`` for none), and per lead 1..``width`` how many of the items have that day hot and how many
    are in alarm on it (``(width,)`` each). A hot day off the row's grid is hot and not in alarm."""
    hot = layout.hot
    record = (layout.starts["anchor_col"].to_numpy(dtype="int64") + layout.series.first_day[
        layout.starts["row"].to_numpy(dtype="int64")])[items]
    counts = hot.counts[items]
    position = np.repeat(np.arange(len(items), dtype="int64"), counts)
    offset = np.arange(int(counts.sum()), dtype="int64") - np.repeat(np.cumsum(counts) - counts, counts)
    day = hot.days[np.repeat(hot.indptr[items], counts) + offset]
    lead = np.repeat(record, counts) - day
    row = np.repeat(rows, counts)
    col = day - layout.series.first_day[row]
    on = (col >= 0) & (col < alarm.shape[1])
    flag = np.zeros(len(day), dtype=bool)
    flag[on] = alarm[row[on], col[on]]
    nearest = np.full(len(items), width + 1, dtype="int64")
    np.minimum.at(nearest, position[flag], lead[flag])
    inside = (lead >= 1) & (lead <= width)
    n_hot = np.bincount(lead[inside] - 1, minlength=width)[:width]
    n_alarm = np.bincount(lead[inside & flag] - 1, minlength=width)[:width]
    return nearest, n_hot, n_alarm


def read(layout: Layout, det, *, subset: str, bootstrap_n: int, seed: int, alpha: float, reading: str = PRIMARY,
         population: tuple[float, int] | None = None, main: bool = False) -> Measures:
    """One set's measures (module docstring), at each budget of the detector (``readings.Detector.thresholds``: the
    strict, the lenient and every secondary budget; a budget no candidate threshold keeps has one
    ``improvement_over_chance`` row, NaN with ``calibrate.UNREACHED_NOTE``).

    Parameters
    ----------
    layout : Layout
        The set's people, their starts with their hot days and pairs placed (``Layout.with_pairs``); a layout without
        pairs gives no chance reference (its rows say so).
    det : readings.Detector
        The chosen detector: its configuration, *R*, and each budget's threshold.
    subset : str
        The set's name, on every row and in every seed.
    bootstrap_n, seed, alpha : int, int, float
        The draws of each family, their seed and the intervals' level.
    reading : str
        The labelling read (``primary``, or a ``readings`` entry's name).
    population : (float, int), optional
        The study population's cold person-years *C* and scored starts *S*, for the burden; not read when ``None``.
    main : bool
        Whether ``det`` is the study's main detector, whose ``warns`` row, at the strict budget alone, is its one
        conclusion. Refused with another labelling's ``reading``: the conclusion is drawn on the task's own starts.

    Raises
    ------
    ValueError
        ``main`` with a ``reading`` other than the task's own.
    """
    if main and reading != PRIMARY:
        raise ValueError(f"the conclusion is drawn on the task's own starts, not on the reading {reading!r}")
    out = _Rows(subset, reading)
    people = np.asarray(layout.people.astype(str))
    cases = layout.has_start
    groups = layout.linked_groups()
    controls = layout.controls & (layout.cold_days > 0)
    # The case draws resample the linked groups, each case carrying its group's weight; the cases' own false alarms are
    # resampled case by case, as every false-alarm draw resamples the people whose cold days it counts, on the same
    # seed stream (with no control shared the two are the same draws). Clusters are ordered by id (the groups by their
    # first case's), so two rungs' case draws over one set are the same.
    case_w = _draws(groups, cases, bootstrap_n, seed, CASE_DRAWS, subset, reading)
    case_person_w = _draws(people, cases, bootstrap_n, seed, CASE_DRAWS, subset, reading)
    control_w = _draws(people, controls, bootstrap_n, seed, CONTROL_DRAWS, subset, reading)
    groups_vary = bootstrap.can_vary(groups[cases])
    case_people_vary = bootstrap.can_vary(people[cases])
    controls_vary = bootstrap.can_vary(people[controls])
    starts = layout.starts
    n_starts = len(starts)
    start_row = starts["row"].to_numpy(dtype="int64")
    pairs = layout.pairs
    n_hot = layout.hot.counts if layout.hot is not None else np.zeros(n_starts, dtype="int64")
    split = int((~layout.hot.one_run()).sum()) if layout.hot is not None else 0
    width = _longest_lead(layout)
    # The development diagnostics beside the headline: the share of cold and hot days with a score.
    statistic = layout.series.values[det.configuration.policy.statistic(det.configuration.m)]
    scored = ~np.isnan(statistic)
    cold_scored = (scored & layout.cold).sum(axis=1)
    total_cold = float(layout.cold_days[controls].sum())
    cold_in_band = within_person.cold_by_band(layout)
    scored_in_band = within_person.scored_by_band(layout, scored)
    out.add("cold_days_scored_share", float(cold_scored[controls].sum()) / total_cold if total_cold else _NAN,
            n=int(controls.sum()), population="controls")
    if n_starts:
        pos, row, col = layout.hot_cells(np.arange(n_starts), start_row)
        out.add("hot_days_scored_share", float(scored[row, col].sum()) / float(n_hot.sum()) if n_hot.sum() else _NAN,
                n=n_starts)
    if pairs is not None and len(pairs):
        # A count of people has those people as its n (the rule of the linked groups' rows below): the controls
        # counted, not every paired control.
        per_control = np.bincount(pairs.control, minlength=layout.n_people)
        several = per_control >= 2
        out.add("controls_serving_several", float(several.sum()), n=int(several.sum()), population="controls")
        out.add("starts_served_by_several", float(np.isin(pairs.control, np.flatnonzero(several)).sum()),
                n=int(len(pairs)), population="controls")
    if n_starts:
        # How far the shared controls join the cases: the groups the case draws resample, and the most cases and the
        # most scored starts one group holds (each a maximum over the groups, perhaps of two different groups). Each
        # row's n is the people its count is of, as the cascade's counts stand beside the people behind them: every
        # case for the number of groups; the largest group's own cases; the cases of the group with the most starts
        # (the first such group, by number, on a tie).
        cases_in = np.bincount(groups[cases])
        starts_in = np.bincount(groups[start_row], minlength=cases_in.size)
        most_starts = int(np.argmax(starts_in))
        out.add("linked_groups", float(np.unique(groups[cases]).size), n=int(cases.sum()), population="cases")
        out.add("largest_linked_group_cases", float(cases_in.max()), n=int(cases_in.max()), population="cases")
        out.add("largest_linked_group_starts", float(starts_in[most_starts]), n=int(cases_in[most_starts]),
                population="cases")
    if pairs is not None:
        # The pairs left out when they were placed, by reason, n the cases whose starts lost them:
        # without it a start whose control is not cold on its hot days reads as one never matched.
        for reason in PAIR_REFUSALS:
            mine = pairs.refused_start[pairs.refused_reason == reason]
            out.add("pairs_refused", float(mine.size), n=int(np.unique(start_row[mine]).size), population="cases",
                    stratum=f"reason={reason}")
    valid = layout.series.valid
    case_kept = None
    if n_starts:
        # The case side of the valid-days pairs, the same at every budget: noon valid days on at least ⌈d/2⌉ of d.
        need = np.ceil(n_hot / 2.0)
        if valid is None:
            out.add("case_side_starts", _NAN, n=n_starts, stratum=VALID_DAYS_PAIRS, note=NO_VALID_DAYS_NOTE)
        else:
            s_pos, s_row, s_col = layout.hot_cells(np.arange(n_starts), start_row)
            case_valid = np.bincount(s_pos, weights=valid[s_row, s_col].astype("float64"), minlength=n_starts)
            case_kept = case_valid >= need
            out.add("case_side_starts", float(case_kept.sum()), n=n_starts, stratum=VALID_DAYS_PAIRS)
    if n_starts:
        _separations(out, layout, det, case_w[:, start_row], groups, seed=seed, alpha=alpha)
    draws_of: dict[float, np.ndarray] = {}
    for budget, threshold in det.thresholds().items():
        if threshold is None:
            out.add("improvement_over_chance", _NAN, n=n_starts, budget=budget,
                    note=calibrate.UNREACHED_NOTE)
            continue
        alarm = alarms.alarm_days(layout.series, det.configuration.policy, det.configuration.m, threshold,
                                  quiet_period=det.quiet_period)
        runs = episodes.alarm_runs(alarm, layout.cold)
        # The controls' false alarms, time in warning and spread (control draws).
        in_warning = (alarm & layout.cold).sum(axis=1).astype("float64")
        days = layout.cold_days.astype("float64")
        false = runs.counted.astype("float64")
        rate = episodes.false_alarm_rate(days[controls], false[controls]) if total_cold else _NAN
        drawn = _rate(control_w, false * controls, days * controls)
        out.add("false_alarms_per_person_year", rate, _interval(drawn, alpha, controls_vary), n=int(controls.sum()),
                population="controls", budget=budget)
        # The same false alarms over the scored cold days alone: an alarm fires only on a scored day.
        watched = controls & (cold_scored > 0)
        value = episodes.false_alarm_rate(cold_scored[watched], false[watched]) if watched.any() else _NAN
        drawn = _rate(control_w, false * watched, cold_scored * watched)
        out.add("false_alarms_per_person_year", value,
                _interval(drawn, alpha, controls_vary and bootstrap.can_vary(people[watched])), n=int(watched.sum()),
                population="controls", budget=budget, stratum=SCORED_DAYS)
        warn = episodes.time_in_warning(days[controls], in_warning[controls]) if total_cold else _NAN
        drawn = _rate(control_w, in_warning * controls, days * controls, scale=1.0)
        out.add("time_in_warning", warn, _interval(drawn, alpha, controls_vary), n=int(controls.sum()),
                population="controls", budget=budget)
        steady = controls & (layout.cold_days >= episodes.PERSON_YEAR_DAYS)
        if steady.any():
            each = false[steady] / (days[steady] / episodes.PERSON_YEAR_DAYS)
            for q in DECILES:
                out.add("false_alarms_per_person_year", float(np.quantile(each, q)), n=int(steady.sum()),
                        population="controls", budget=budget, stratum=f"decile={q:g}")
            out.add("share_without_false_alarm", float((each == 0).mean()), n=int(steady.sum()),
                    population="controls", budget=budget)
        else:
            # No control to read the spread on: the rows are written empty and say why.
            for q in DECILES:
                out.add("false_alarms_per_person_year", _NAN, n=0, population="controls", budget=budget,
                        stratum=f"decile={q:g}", note=NO_STEADY_CONTROL_NOTE)
            out.add("share_without_false_alarm", _NAN, n=0, population="controls", budget=budget,
                    note=NO_STEADY_CONTROL_NOTE)
        # The controls' false alarms by days learned, each in the band of its first cold day.
        in_band = np.bincount(runs.rows * len(within_person.LEARNED_BANDS) + layout.learned_band[runs.rows, runs.cols],
                              minlength=cold_in_band.size).reshape(cold_in_band.shape).astype("float64")
        for k, label in enumerate(within_person.LEARNED_LABELS):
            held = controls & (cold_in_band[:, k] > 0)
            value = episodes.false_alarm_rate(cold_in_band[held, k], in_band[held, k]) if held.any() else _NAN
            drawn = _rate(control_w, in_band[:, k] * held, cold_in_band[:, k] * held)
            out.add("false_alarms_per_person_year", value,
                    _interval(drawn, alpha, controls_vary and bootstrap.can_vary(people[held])), n=int(held.sum()),
                    population="controls", budget=budget, stratum=f"days_learned={label}",
                    note=None if held.any() else NO_COLD_DAY_IN_BAND_NOTE)
        # The cases' false alarms (the case draws' seed, each case on their own: a false-alarm draw is per person).
        cold_cases = cases & (layout.cold_days > 0)
        value = episodes.false_alarm_rate(days[cold_cases], false[cold_cases]) if cold_cases.any() else _NAN
        drawn = _rate(case_person_w, false * cold_cases, days * cold_cases)
        out.add("false_alarms_per_person_year", value, _interval(drawn, alpha, case_people_vary),
                n=int(cold_cases.sum()), population="cases", budget=budget)
        if not n_starts:
            out.add("hit_rate", _NAN, n=0, budget=budget, note="no scored start in this set")
            continue
        # The starts and their pairs (case draws: a start and its pseudo-episodes carry its case's group's weight).
        hits = layout.in_alarm_on_hot(alarm)
        pair_hit = _pair_hits(layout, alarm)
        chance = chance_of(layout, pair_hit)
        paired = ~np.isnan(chance)
        start_w = case_w[:, start_row]
        h = hits.astype("float64")
        # What the conclusion reads of the first reference: whether it is beaten, and why it has no interval if not.
        beats, beats_note = False, NO_PAIR_NOTE
        improvement, gain_draw, paired_vary = _NAN, np.zeros(0), False
        out.add("hit_rate", float(h.mean()), _interval(_weighted(start_w, h, np.ones(n_starts, bool)), alpha,
                                                       groups_vary), n=n_starts, budget=budget, note=_few(groups_vary))
        out.add("unpaired_starts", float((~paired).sum()), n=n_starts, budget=budget)
        if math.isfinite(rate):
            # The random-alarm check at the detector's quiet period, the Poisson form beside; at a rate of 365.25 / R or
            # more it has no share, and the row says so.
            check, note = _chance_random(n_hot, rate, det.quiet_period)
            if note is None and split:
                note = SPLIT_HOT_DAYS_NOTE.format(n=split)
            out.add("chance_random", check, n=n_starts, budget=budget, note=note)
            out.add("chance_random_poisson", episodes.chance_random_poisson(n_hot, np.full(n_starts, rate)),
                    n=n_starts, budget=budget)
        if paired.any():
            diff = np.where(paired, h - np.nan_to_num(chance), 0.0)
            improvement = episodes.improvement_over_chance(chance, h)
            gain_draw = _weighted(start_w, diff, paired)
            draws_of[float(budget)] = gain_draw
            # Every row over the paired starts asks whether their own groups can vary, not all the cases'.
            paired_vary = bootstrap.can_vary(groups[start_row[paired]])
            ci = _interval(gain_draw, alpha, paired_vary)
            out.add("hit_rate_paired", float(h[paired].mean()),
                    _interval(_weighted(start_w, h, paired), alpha, paired_vary), n=int(paired.sum()), budget=budget,
                    note=_few(paired_vary))
            out.add("chance_reference", float(chance[paired].mean()),
                    _interval(_weighted(start_w, np.nan_to_num(chance), paired), alpha, paired_vary),
                    n=int(paired.sum()), budget=budget, note=_few(paired_vary))
            out.add("improvement_over_chance", improvement, ci, n=int(paired.sum()), budget=budget,
                    note=_few(paired_vary))
            beats, beats_note = lies_above(ci, 0.0), _few(paired_vary)
            out.add("beats_chance", float(beats), n=int(paired.sum()), budget=budget, note=beats_note)
        else:
            out.add("improvement_over_chance", _NAN, n=0, budget=budget, note=NO_PAIR_NOTE)
        # The valid-days pairs: both sides of a pair hold noon valid days on at least half the case's
        # hot days, the round's burn_in rows (the same for every detector), not the days this detector scored.
        if pairs is not None and len(pairs) and case_kept is None:
            out.add("pairs_dropped", _NAN, n=int(len(pairs)), budget=budget, stratum=VALID_DAYS_PAIRS,
                    note=NO_VALID_DAYS_NOTE)
        elif pairs is not None and len(pairs):
            q_pos, q_row, q_col = layout.hot_cells(pairs.start, pairs.control)
            control_valid = np.bincount(q_pos, weights=valid[q_row, q_col].astype("float64"), minlength=len(pairs))
            kept = case_kept[pairs.start] & (control_valid >= need[pairs.start])
            count = np.bincount(pairs.start, weights=kept.astype("float64"), minlength=n_starts)
            total = np.bincount(pairs.start, weights=(pair_hit & kept).astype("float64"), minlength=n_starts)
            held = count > 0
            out.add("pairs_dropped", float((~kept).sum()), n=int(len(pairs)), budget=budget, stratum=VALID_DAYS_PAIRS)
            if held.any():
                chance_k = np.where(held, total / np.where(held, count, 1.0), 0.0)
                diff = np.where(held, h - chance_k, 0.0)
                vary = bootstrap.can_vary(groups[start_row[held]])
                out.add("hit_rate", float(h[held].mean()), _interval(_weighted(start_w, h, held), alpha, vary),
                        n=int(held.sum()), budget=budget, stratum=VALID_DAYS_PAIRS, note=_few(vary))
                out.add("chance_reference", float(chance_k[held].mean()),
                        _interval(_weighted(start_w, chance_k, held), alpha, vary), n=int(held.sum()), budget=budget,
                        stratum=VALID_DAYS_PAIRS, note=_few(vary))
                out.add("improvement_over_chance", float(diff[held].mean()),
                        _interval(_weighted(start_w, diff, held), alpha, vary), n=int(held.sum()), budget=budget,
                        stratum=VALID_DAYS_PAIRS, note=_few(vary))
        # The within-person reference by days learned (case draws).
        found = within_person.case_counts(layout, alarm, cold=cold_in_band)
        ratio, note = _ratio(found)
        drawn = found.draws(case_w)
        ci = _interval(drawn, alpha, groups_vary)
        n_compared = int(found.compared.sum())
        out.add("within_person_ratio", ratio, ci, n=n_compared, budget=budget,
                note=_notes(note, _few(groups_vary), _left_out(drawn, groups_vary)))
        out.add("within_person_hot_days_share", found.hot_share, n=int(cases.sum()), budget=budget)
        above = lies_above(ci, 1.0)
        out.add("above_1", float(above), n=n_compared, budget=budget, note=_few(groups_vary))
        # The same alarms set against the scored days alone.
        watched_days = dataclasses.replace(found, hot=scored_in_band[0], cold=scored_in_band[1])
        value, why_not = _ratio(watched_days)
        drawn = watched_days.draws(case_w)
        out.add("within_person_ratio", value, _interval(drawn, alpha, groups_vary), n=int(watched_days.compared.sum()),
                budget=budget, stratum=SCORED_DAYS,
                note=_notes(why_not, _few(groups_vary), _left_out(drawn, groups_vary)))
        # The same ratio on the matched controls (control draws): a check, in no conclusion.
        if pairs is not None and len(pairs):
            check = within_person.control_counts(layout, alarm, cold=cold_in_band)
            value, why_not = _ratio(check)
            drawn, check_vary = check.draws(control_w), bootstrap.can_vary(people[check.compared])
            out.add("within_person_ratio_controls", value, _interval(drawn, alpha, check_vary),
                    n=int(check.compared.sum()), population="controls", budget=budget,
                    note=_notes(why_not, _left_out(drawn, check_vary)))
        if main and float(budget) == float(det.budget):
            # The conclusion (module docstring), the main detector's at the strict budget: both references beaten, over
            # the paired starts the improvement is taken on; a reference without an interval says why, once.
            why = (beats_note,) if math.isfinite(float(ci[0])) else (beats_note, note, _few(groups_vary))
            out.add("warns", float(beats and above), n=int(paired.sum()), budget=budget,
                    note=_notes(*dict.fromkeys(why)))
        # Lead time: the improvement within the last d days, and the per-day shares.
        if width and paired.any():
            nearest, _, _ = _leads(layout, alarm, start_row, np.arange(n_starts), width)
            # The per-day shares are over the starts holding a placed control, as the pseudo-episodes' are.
            held = np.flatnonzero(paired)
            _, s_hot, s_alarm = _leads(layout, alarm, start_row[held], held, width)
            p_nearest, p_hot, p_alarm = _leads(layout, alarm, pairs.control, pairs.start, width)
            d = np.arange(1, width + 1)
            hit_d = (nearest[:, None] <= d[None, :]).astype("float64")                    # (S, D)
            pair_d = (p_nearest[:, None] <= d[None, :]).astype("float64")                 # (Q, D)
            count = np.bincount(pairs.start, minlength=n_starts).astype("float64")
            chance_d = np.zeros((n_starts, width))
            np.add.at(chance_d, pairs.start, pair_d)
            chance_d = chance_d / np.where(count > 0, count, 1.0)[:, None]
            diff_d = hit_d - chance_d                                                     # (S, D)
            value_d = diff_d[paired].mean(axis=0)
            w = start_w[:, paired]
            den = w.sum(axis=1, keepdims=True)
            with np.errstate(invalid="ignore", divide="ignore"):
                drawn_d = np.where(den > 0, (w @ diff_d[paired]) / np.where(den > 0, den, 1.0), np.nan)
            for k in range(width):
                out.add("improvement_within", float(value_d[k]),
                        _interval(drawn_d[:, k], alpha, paired_vary), n=int(paired.sum()), budget=budget,
                        lead=int(k + 1), note=_few(paired_vary))
                out.add("share_in_alarm_starts", float(s_alarm[k]) / s_hot[k] if s_hot[k] else _NAN,
                        n=int(s_hot[k]), budget=budget, lead=int(k + 1))
                out.add("share_in_alarm_pseudo", float(p_alarm[k]) / p_hot[k] if p_hot[k] else _NAN,
                        n=int(p_hot[k]), budget=budget, lead=int(k + 1))
        # The burden: F C / (h S), with C and S the study population's; and beyond chance, F C / ((h - c) S).
        if population is not None:
            years, n_population = population
            h_all = float(h.mean())
            value = rate * years / (h_all * n_population) if h_all > 0 and n_population > 0 else _NAN
            f_draw = _rate(control_w, false * controls, days * controls)
            h_draw = _weighted(start_w, h, np.ones(n_starts, bool))
            with np.errstate(invalid="ignore", divide="ignore"):
                drawn = np.where(h_draw > 0, f_draw * years / (h_draw * n_population), np.nan)
            undefined = None if math.isfinite(value) else "no start hit: the burden is undefined"
            vary = groups_vary and controls_vary
            out.add("burden", value, _interval(drawn, alpha, vary), n=n_starts, budget=budget,
                    note=_notes(undefined, _few(groups_vary), _left_out(drawn, vary)))
            if improvement > 0 and n_population > 0:
                value = rate * years / (improvement * n_population)
                # A draw with no gain over chance is the worst case, not a missing one: no number of false alarms buys
                # a start beyond chance in it.
                with np.errstate(invalid="ignore", divide="ignore"):
                    drawn = np.where(gain_draw > 0, f_draw * years / (gain_draw * n_population), np.inf)
                drawn = np.where(np.isfinite(gain_draw) & np.isfinite(f_draw), drawn, np.nan)
                vary = beats and controls_vary
                unlimited = int(np.isposinf(drawn).sum()) if vary else 0
                out.add("burden_beyond_chance", value, _interval_with_unlimited(drawn, alpha, vary),
                        n=int(paired.sum()), budget=budget,
                        note=_notes(_few(paired_vary) or (None if beats else NO_GAIN_INTERVAL_NOTE),
                                    UNLIMITED_NOTE.format(n=unlimited, of=int(drawn.size)) if unlimited else None,
                                    # A sample without a paired start has no gain to read: left out, and counted.
                                    _left_out(np.where(np.isposinf(drawn), 0.0, drawn), vary)))
            else:
                out.add("burden_beyond_chance", _NAN, n=int(paired.sum()), budget=budget,
                        note=NO_GAIN_NOTE if paired.any() else NO_PAIR_NOTE)
    return Measures(rows=out.frame(), draws=draws_of,
                    cases=_ids_hash([f"{p}\t{g}" for p, g in zip(people[cases], groups[cases])]))


def _separations(out: _Rows, layout: Layout, det, start_w: np.ndarray, groups: np.ndarray, *, seed: int,
                 alpha: float) -> None:
    """The two separations of the detector's scores (module docstring), their intervals from the case draws' weights of
    the starts (``start_w``), and the starts each leaves out."""
    policy, m = det.configuration.policy, det.configuration.m
    statistic = alarms.free_statistic(layout.series, policy, m)
    row = layout.starts["row"].to_numpy(dtype="int64")
    paired = layout.pairs is not None and len(layout.pairs) > 0
    for metric, found, empty in (
            ("separation", separation.against_pseudo_episodes(layout, statistic),
             NO_SHARED_DAY_NOTE if paired else NO_PAIR_NOTE),
            ("separation_own_windows", separation.against_own_windows(layout, statistic, seed=seed),
             NO_SHARED_DAY_NOTE)):
        n = int(found.starts.size)
        if n:
            drawn, vary = found.draws(start_w), bootstrap.can_vary(groups[row[found.starts]])
            out.add(metric, found.value(), _interval(drawn, alpha, vary), n=n,
                    note=_notes(_few(vary), _left_out(drawn, vary)))
        else:
            out.add(metric, _NAN, n=0, note=empty)
        for reason, left in found.left_out.items():
            out.add(f"{metric}_left_out", float(left.size), n=int(np.unique(row[left]).size), population="cases",
                    stratum=f"reason={reason}")


def _chance_random(n_hot: np.ndarray, rate: float, quiet_period: int) -> tuple[float, str | None]:
    """The random-alarm check of starts with ``n_hot`` hot days at ``rate`` and the detector's quiet period
    (``metrics.episodes.chance_random``), and ``None``; or NaN and :data:`QUIET_PERIOD_RATE_NOTE` where the check
    refuses the rate (``episodes.QuietPeriodRateError``, ``365.25 / R`` or more a person-year). Any other refusal
    propagates: it is a fault, not a reading."""
    try:
        return episodes.chance_random(n_hot, np.full(len(n_hot), rate), quiet_period=int(quiet_period)), None
    except episodes.QuietPeriodRateError:
        return _NAN, QUIET_PERIOD_RATE_NOTE


def _longest_lead(layout: Layout) -> int:
    """The most days before its record of any start's hot day: the lead-time curves' range (for example 90 under a
    90-day hot window); 0 with no hot day."""
    hot = layout.hot
    if hot is None or not len(hot.days):
        return 0
    starts = layout.starts
    record = starts["anchor_col"].to_numpy(dtype="int64") + layout.series.first_day[starts["row"].to_numpy(dtype="int64")]
    return int((np.repeat(record, hot.counts) - hot.days).max())


def _ratio(counts: within_person.Counts) -> tuple[float, str | None]:
    """A within-person ratio and its note: NaN with the reason where it has no value."""
    try:
        return counts.ratio(), None
    except ValueError as error:
        return _NAN, str(error)


def curve(layout: Layout, det, *, subset: str) -> pd.DataFrame:
    """The curve: every candidate threshold of the development set's grid swept on this set,
    the controls' false alarms per person-year (runs) against the hit rate, the chance reference, the improvement over
    chance and the random-alarm check, with the quiet period and without (:data:`CURVE_COLUMNS`). A candidate at
    which the controls' rate is ``365.25 / R`` or more a person-year has ``chance_random`` NaN, and the curve carries
    no note saying why (it has no note column); :func:`read`'s row at the detector's own thresholds carries
    :data:`QUIET_PERIOD_RATE_NOTE`. It chooses nothing: read on the evaluation set once unsealed, and on the
    development set, where it is harmless. One pass of the policy over the grid; at the
    detector's own thresholds its rows are :func:`read`'s."""
    configuration = det.configuration
    grid = np.asarray(det.grid, dtype="float64")
    controls = layout.controls & (layout.cold_days > 0)
    years = float(layout.cold_days[controls].sum()) / episodes.PERSON_YEAR_DAYS
    starts = layout.start_windows()
    pseudo = layout.pair_windows()
    people = controls | layout.has_start
    if layout.pairs is not None:
        people[layout.pairs.control] = True
    n_starts = len(starts)
    rates = np.full(grid.size, np.nan)
    hit_rate = np.full(grid.size, np.nan)
    chance = np.full(grid.size, np.nan)
    improvement = np.full(grid.size, np.nan)
    random = np.full(grid.size, np.nan)
    poisson = np.full(grid.size, np.nan)
    if grid.size:
        run = alarms.run_policy(layout.series, configuration.policy, configuration.m, grid,
                                quiet_period=det.quiet_period, count_mask=layout.cold & controls[:, None],
                                windows=[*starts, *pseudo], people=people, totals=True)
        if years > 0:
            rates = run.counted[0] / years
        hit = run.first >= 0
        n_hot = layout.hot.counts if layout.hot is not None else np.zeros(n_starts, dtype="int64")
        for k in range(grid.size):
            if not n_starts:
                break
            hits = hit[:n_starts, k].astype("float64")
            per_start = chance_of(layout, hit[n_starts:, k])
            hit_rate[k] = hits.mean()
            if (~np.isnan(per_start)).any():
                chance[k] = float(np.nanmean(per_start))
                improvement[k] = episodes.improvement_over_chance(per_start, hits)
            if math.isfinite(rates[k]):
                random[k] = _chance_random(n_hot, rates[k], det.quiet_period)[0]
                poisson[k] = episodes.chance_random_poisson(n_hot, np.full(n_starts, rates[k]))
    out = pd.DataFrame({"candidate": np.arange(grid.size), "threshold": grid, "false_alarms_per_person_year": rates,
                        "hit_rate": hit_rate, "chance_reference": chance, "improvement_over_chance": improvement,
                        "chance_random": random, "chance_random_poisson": poisson})
    out.insert(0, "task_set", pd.array([subset] * len(out), dtype="string"))
    return out


def budgets_kept(rows: pd.DataFrame, curve_rows: pd.DataFrame, det) -> pd.DataFrame:
    """Whether each budget was kept on a set its threshold was not set on (rows of :data:`MEASURE_COLUMNS`).

    Per budget with a threshold, ``budget_not_kept`` (``population`` ``controls``): 1 where the whole interval of the
    controls' false alarms per person-year lies above the budget (:func:`lies_above`), else 0; a rate without an
    interval is never said not to keep its budget. Where it is 1, two more rows give the ``hit_rate`` and the
    ``chance_reference`` **at** the budget (``stratum`` :data:`CURVE_AT_BUDGET`, no interval), read off the set's own
    curve at the lowest candidate threshold from which every higher one keeps within the budget on this set, the rule
    the thresholds are set by (``calibrate.threshold_at``), and their note names that threshold and its rate; with no
    such candidate they have no value (:data:`UNREACHED_ON_CURVE_NOTE`). They describe; no threshold is changed by them.

    Parameters
    ----------
    rows : pandas.DataFrame
        The set's measures, :func:`read`'s ``rows`` for ``det``.
    curve_rows : pandas.DataFrame
        The same set's :func:`curve` for ``det``.
    det : readings.Detector

    Examples
    --------
    A budget of 4 and a rate of 5.1 (4.4 to 5.9): not kept. At 4.6 (3.9 to 5.4) the data do not say that it was not.
    """
    whole = rows.loc[(rows["stratum"].isna() & rows["lead_days"].isna()).to_numpy(dtype=bool)]
    out = _Rows(str(rows["task_set"].iloc[0]), str(rows["reading"].iloc[0]))
    rates = curve_rows["false_alarms_per_person_year"].to_numpy(dtype="float64")

    def row(metric: str, budget: float, population: str | None = None) -> pd.Series | None:
        mine = whole.loc[((whole["metric"] == metric) & (whole["budget"] == budget)).to_numpy(dtype=bool)]
        if population is not None:
            mine = mine.loc[(mine["population"] == population).fillna(False).to_numpy(dtype=bool)]
        return None if mine.empty else mine.iloc[0]

    for budget, threshold in det.thresholds().items():
        rate = None if threshold is None else row("false_alarms_per_person_year", budget, "controls")
        if rate is None:
            continue
        over = lies_above((rate["ci_low"], rate["ci_high"]), float(budget))
        out.add("budget_not_kept", float(over), n=int(rate["n"]), population="controls", budget=budget)
        if not over:
            continue
        index = calibrate.lowest_kept(rates <= float(budget))
        at = None if index is None else curve_rows.iloc[index]
        note = UNREACHED_ON_CURVE_NOTE if at is None else (
            f"off this set's curve at the threshold {float(at['threshold']):g}, where the controls' false alarms are "
            f"{float(at['false_alarms_per_person_year']):.3g} a person-year")
        for metric in ("hit_rate", "chance_reference"):
            base = row(metric, budget)
            if base is not None:
                out.add(metric, _NAN if at is None else float(at[metric]), n=int(base["n"]), budget=budget,
                        stratum=CURVE_AT_BUDGET, note=note)
    return out.frame()


def by_start_group(layout: Layout, det, groups: pd.DataFrame, *, subset: str, bootstrap_n: int, seed: int,
                   alpha: float) -> pd.DataFrame:
    """The detector's hit rate, chance reference and improvement over chance at the strict budget, by group of start
    (rows of :data:`MEASURE_COLUMNS`). They describe whether it works alike for everyone, and conclude nothing.

    A start is placed by its case's characteristics and its matched control goes with it, whatever the control's own
    (``analysis.novelty.groups.of_starts``). Per grouping and group (``stratum`` ``start_group=<grouping>:<group>``):

    - ``hit_rate`` over the group's starts, ``chance_reference`` and ``improvement_over_chance`` over those holding a
      control, as :func:`read` defines each, ``n`` the starts, with intervals from :func:`read`'s own case draws. A
      draw holding no start of the group is left out of its interval and counted in the note;
    - ``cases_in_group``, the people the group's starts are of (``population`` ``cases``, ``budget`` null), so a
      reader sees how many people a group's figures rest on;

    and per grouping ``starts_in_no_group`` (``stratum`` ``start_group=<grouping>``, ``budget`` null): the starts whose
    case is in none of its groups, ``n`` their cases.

    Parameters
    ----------
    layout : Layout
        The set read, its pairs placed.
    det : readings.Detector
    groups : pandas.DataFrame
        One row per start of ``layout.starts``, in its order, and one categorical column per grouping, missing where
        the start is in no group (``analysis.novelty.groups.of_starts``).
    subset, bootstrap_n, seed, alpha
        As :func:`read`'s: the same values give the same draws.

    Raises
    ------
    ValueError
        ``groups`` of another number of starts.

    Examples
    --------
    Of four starts, two of women (one hit, neither control in alarm) and two of men (both hit, one control in alarm):
    the women's improvement is 0.5 − 0 = 0.5, the men's 1 − 0.5 = 0.5.
    """
    if len(groups) != len(layout.starts):
        raise ValueError(f"{len(groups)} rows of groups for {len(layout.starts)} starts: one row per start, in order")
    out = _Rows(subset, PRIMARY)
    linked = layout.linked_groups()
    row = layout.starts["row"].to_numpy(dtype="int64")
    start_w = _draws(linked, layout.has_start, bootstrap_n, seed, CASE_DRAWS, subset, PRIMARY)[:, row]
    alarm = alarms.alarm_days(layout.series, det.configuration.policy, det.configuration.m, det.threshold,
                              quiet_period=det.quiet_period)
    hit = layout.in_alarm_on_hot(alarm).astype("float64")
    chance = chance_of(layout, _pair_hits(layout, alarm))
    paired = ~np.isnan(chance)
    chance = np.nan_to_num(chance)
    for grouping in groups.columns:
        placed = groups[grouping]
        code = placed.cat.codes.to_numpy()
        whole = f"{START_GROUP}={grouping}"
        for k, name in enumerate(placed.cat.categories):
            stratum = f"{whole}:{name}"
            inside = code == k
            n_cases = int(np.unique(row[inside]).size)
            out.add("cases_in_group", float(n_cases), n=n_cases, population="cases", stratum=stratum)
            for metric, values, keep in (("hit_rate", hit, inside), ("chance_reference", chance, inside & paired),
                                         ("improvement_over_chance", hit - chance, inside & paired)):
                if not keep.any():
                    out.add(metric, _NAN, n=0, budget=det.budget, stratum=stratum,
                            note=NO_PAIR_IN_GROUP_NOTE if inside.any() else NO_START_IN_GROUP_NOTE)
                    continue
                value, ci, note = _group_mean(start_w, values, keep, linked[row], alpha)
                out.add(metric, value, ci, n=int(keep.sum()), budget=det.budget, stratum=stratum, note=note)
        out.add("starts_in_no_group", float((code < 0).sum()), n=int(np.unique(row[code < 0]).size),
                population="cases", stratum=whole)
    return out.frame()


def by_control_group(layout: Layout, det, care: pd.DataFrame, rules: t.Mapping[str, str], *, subset: str,
                     bootstrap_n: int, seed: int, alpha: float) -> pd.DataFrame:
    """The chance reference and the controls' false alarms per person-year at each budget, by the controls' care before
    the start (rows of :data:`MEASURE_COLUMNS`).

    Cases have more care on record than their controls before anything is recorded. If the controls with more care
    alarm more than the others, the controls as a group understate the chance level of people like the cases; if the
    groups alarm alike, the difference does no harm. Per characteristic and group (``stratum``
    ``control_group=<characteristic>:<group>``; a third's rows note its cut points):

    - ``chance_reference`` over the starts holding a control whose pseudo-episode is in the group, ``n`` those starts,
      with an interval from :func:`read`'s case draws;
    - ``false_alarms_per_person_year`` (``population`` ``controls``) over all the cold days of the group's controls,
      each control once and by their earliest pseudo-episode, ``n`` those controls, with an interval from
      :func:`read`'s control draws;
    - ``pseudo_episode_controls`` (``population`` ``controls``, ``budget`` null), the distinct controls whose
      pseudo-episodes the group's chance reference reads;

    and per characteristic ``controls_in_no_group`` (``stratum`` ``control_group=<characteristic>``, ``budget`` null):
    the controls with a cold day and no pseudo-episode placed on this set, whose false alarms are in no group. A draw
    with nobody of a group is left out of its interval and counted in the note.

    Parameters
    ----------
    layout : Layout
        The set read, its pairs placed.
    det : readings.Detector
    care : pandas.DataFrame
        The table of care, one row per matched set and control: ``set_id``, ``participant_id`` and the characteristics'
        columns, each measured over the baseline period of that set's start (``analysis.novelty.groups``).
    rules : mapping
        ``{column: "yes_no" or "thirds"}`` (``analysis.novelty.groups.CARE_RULES``); thirds are cut on this set's
        pseudo-episodes.
    subset, bootstrap_n, seed, alpha
        As :func:`read`'s: the same values give the same draws.

    Raises
    ------
    ValueError
        No pair placed, or a table of care that ``analysis.novelty.groups.of_pairs`` refuses.
    """
    placed = group_rules.of_pairs(layout, care, rules)
    out = _Rows(subset, PRIMARY)
    people = np.asarray(layout.people.astype(str))
    linked = layout.linked_groups()
    pairs, n_starts = layout.pairs, len(layout.starts)
    row = layout.starts["row"].to_numpy(dtype="int64")
    controls = layout.controls & (layout.cold_days > 0)
    days = layout.cold_days.astype("float64")
    start_w = _draws(linked, layout.has_start, bootstrap_n, seed, CASE_DRAWS, subset, PRIMARY)[:, row]
    control_w = _draws(people, controls, bootstrap_n, seed, CONTROL_DRAWS, subset, PRIMARY)
    read_at = []
    for budget, threshold in det.thresholds().items():
        if threshold is None:
            out.add("chance_reference", _NAN, n=0, budget=budget, stratum=CONTROL_GROUP, note=calibrate.UNREACHED_NOTE)
            continue
        alarm = alarms.alarm_days(layout.series, det.configuration.policy, det.configuration.m, threshold,
                                  quiet_period=det.quiet_period)
        read_at.append((budget, _pair_hits(layout, alarm).astype("float64"),
                        episodes.alarm_runs(alarm, layout.cold).counted.astype("float64")))
    for column in rules:
        whole = f"{CONTROL_GROUP}={column}"
        of_pair, of_person = placed.pairs[column], placed.people[column]
        pair_code, person_code = of_pair.cat.codes.to_numpy(), of_person.cat.codes.to_numpy()
        for k, name in enumerate(of_pair.cat.categories):
            stratum, cut = f"{whole}:{name}", (placed.says.get(column) or {}).get(name)
            cut = None if cut is None else f"{column} {cut}"
            inside, held = pair_code == k, controls & (person_code == k)
            n_held = int(np.unique(pairs.control[inside]).size)
            out.add("pseudo_episode_controls", float(n_held), n=n_held, population="controls", stratum=stratum,
                    note=cut)
            count = np.bincount(pairs.start[inside], minlength=n_starts).astype("float64")
            keep = count > 0
            for budget, pair_hit, false in read_at:
                if keep.any():
                    total = np.bincount(pairs.start[inside], weights=pair_hit[inside], minlength=n_starts)
                    value, ci, note = _group_mean(start_w, total / np.where(keep, count, 1.0), keep, linked[row], alpha)
                    out.add("chance_reference", value, ci, n=int(keep.sum()), budget=budget, stratum=stratum,
                            note=_notes(cut, note))
                else:
                    out.add("chance_reference", _NAN, n=0, budget=budget, stratum=stratum,
                            note=_notes(cut, NO_PAIR_IN_GROUP_NOTE))
                if held.any():
                    drawn = _rate(control_w, false * held, days * held)
                    vary = bootstrap.can_vary(people[held])
                    out.add("false_alarms_per_person_year", episodes.false_alarm_rate(days[held], false[held]),
                            _interval(drawn, alpha, vary), n=int(held.sum()), population="controls", budget=budget,
                            stratum=stratum, note=_notes(cut, _left_out(drawn, vary)))
                else:
                    out.add("false_alarms_per_person_year", _NAN, n=0, population="controls", budget=budget,
                            stratum=stratum, note=_notes(cut, NO_CONTROL_IN_GROUP_NOTE))
        outside = int((controls & (person_code < 0)).sum())
        out.add("controls_in_no_group", float(outside), n=outside, population="controls", stratum=whole)
    return out.frame()


def _pair_hits(layout: Layout, alarm: np.ndarray) -> np.ndarray:
    """``(Q,)`` bool: each pair's control in alarm on a day of its pseudo-episode; empty with no pair placed."""
    pairs = layout.pairs
    if pairs is None or not len(pairs):
        return np.zeros(0, dtype=bool)
    return layout.in_alarm_on_hot(alarm, rows=pairs.control, items=pairs.start)


def _group_mean(start_w: np.ndarray, values: np.ndarray, keep: np.ndarray, linked: np.ndarray, alpha: float
                ) -> tuple[float, tuple[float, float], str | None]:
    """The mean of ``values`` over the starts ``keep`` marks, its interval over the starts' draw weights and its note;
    ``linked`` is each start's case's linked group."""
    vary = bootstrap.can_vary(linked[keep])
    drawn = _weighted(start_w, values, keep)
    return float(values[keep].mean()), _interval(drawn, alpha, vary), _notes(_few(vary), _left_out(drawn, vary))


def _cold_past_grid(layout: Layout, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Whether each cell (a person's row, a column past the grid's last) is a cold day of theirs
    (``Layout.cold_beyond``)."""
    spans = layout.cold_beyond
    if spans is None or not len(spans):
        return np.zeros(len(rows), dtype=bool)
    scale = np.int64(1) << np.int64(32)
    spans = spans[np.argsort(spans[:, 0] * scale + spans[:, 1], kind="stable")]
    at = np.searchsorted(spans[:, 0] * scale + spans[:, 1], rows * scale + cols, side="right") - 1
    held = spans[np.maximum(at, 0)]
    return (at >= 0) & (held[:, 0] == rows) & (held[:, 2] >= cols)


def _cold_in_windows_past_grid(layout: Layout, rows: np.ndarray, first: np.ndarray, last: np.ndarray) -> np.ndarray:
    """``(P,)`` float64: each person's cold days past the grid inside one of the windows (``rows``, ``first``,
    ``last``: grid columns, both in), a day inside two windows counted once."""
    first = np.maximum(first, layout.cold.shape[1])
    length = np.maximum(last - first + 1, 0)
    step = np.arange(int(length.sum()), dtype="int64") - np.repeat(np.cumsum(length) - length, length)
    cells = np.unique(np.column_stack([np.repeat(rows, length), np.repeat(first, length) + step]), axis=0)
    cold = _cold_past_grid(layout, cells[:, 0], cells[:, 1])
    return np.bincount(cells[cold, 0], minlength=layout.cold.shape[0]).astype("float64")


def around_events(layout: Layout, det, events: pd.DataFrame, *, subset: str, bootstrap_n: int, seed: int,
                  alpha: float) -> pd.DataFrame:
    """The alarms around other recorded events, on the controls' cold days, at each budget, per kind of event
    (rows' ``stratum`` ``kind=<kind>``):

    - ``false_alarms_per_person_year`` inside the kind's windows and outside them (``population`` ``controls``,
      ``stratum`` ``kind=<kind>;inside`` and ``;outside``), a false alarm placed by its date, its run's first cold day
      (``metrics.episodes.alarm_runs``); a day inside two windows of one kind counts once;
    - ``rate_ratio`` (inside over outside) with its control-draw interval, and ``false_alarms_in_excess``, those inside
      beyond what the rate outside gives over the same person-time;
    - ``share_in_alarm`` per day from the event (``stratum`` ``kind=<kind>;offset=<k>``, day 0 the event's first day,
      from the window's first day less :data:`EVENT_BASELINE_DAYS` to its last plus as many): among the controls with
      that day cold, the share in alarm on it, every event counted at each of its offsets.

    ``events``: the other-events table's rows (``outcomes.other_events``), of any people; only the controls' are read.
    A cold day after a person's last stored window holds no alarm, and is placed like any other. One before their first
    stored window holds none either, and counts outside: the outside denominator is every cold day of the controls not
    counted inside.
    """
    out = _Rows(subset, OTHER_EVENTS)
    people = np.asarray(layout.people.astype(str))
    controls = layout.controls & (layout.cold_days > 0)
    control_w = _draws(people, controls, bootstrap_n, seed, CONTROL_DRAWS, subset, OTHER_EVENTS)
    vary = bootstrap.can_vary(people[controls])
    n_people, n_days = layout.cold.shape
    first_day = layout.series.first_day
    row = layout.people.get_indexer(events["participant_id"].astype(str))
    keep = row >= 0
    keep[keep] = controls[row[keep]]
    events = events.loc[keep].reset_index(drop=True)
    row = row[keep]
    to_day = lambda c: pd.DatetimeIndex(events[c]).values.astype("datetime64[D]").astype("int64")
    w_lo, w_hi, e_lo = to_day("window_start") - first_day[row], to_day("window_end") - first_day[row], \
        to_day("event_start") - first_day[row]
    days = layout.cold_days.astype("float64")
    for budget, threshold in det.thresholds().items():
        if threshold is None:
            continue
        alarm = alarms.alarm_days(layout.series, det.configuration.policy, det.configuration.m, threshold,
                                  quiet_period=det.quiet_period)
        runs = episodes.alarm_runs(alarm, layout.cold)
        dated = np.zeros(alarm.shape, dtype=bool)
        dated[runs.rows, runs.cols] = True
        false = runs.counted.astype("float64")
        for kind in sorted(set(events["kind"].astype(str))):
            mine = (events["kind"].astype(str) == kind).to_numpy()
            inside = np.zeros((n_people, n_days + 1), dtype="int64")
            lo = np.clip(w_lo[mine], 0, n_days)
            hi = np.clip(w_hi[mine] + 1, 0, n_days)
            ok = hi > lo
            np.add.at(inside, (row[mine][ok], lo[ok]), 1)
            np.add.at(inside, (row[mine][ok], hi[ok]), -1)
            inside = (np.cumsum(inside, axis=1)[:, :n_days] > 0) & layout.cold & controls[:, None]
            d_in = inside.sum(axis=1) + _cold_in_windows_past_grid(layout, row[mine], w_lo[mine], w_hi[mine])
            f_in = (dated & inside).sum(axis=1).astype("float64")
            d_out, f_out = (days - d_in) * controls, (false - f_in) * controls
            rate_in = _rate(np.ones((1, n_people)), f_in, d_in)[0]
            rate_out = _rate(np.ones((1, n_people)), f_out, d_out)[0]
            drawn_in, drawn_out = _rate(control_w, f_in, d_in), _rate(control_w, f_out, d_out)
            with np.errstate(invalid="ignore", divide="ignore"):
                ratio = rate_in / rate_out if rate_out > 0 else _NAN
                drawn_ratio = np.where(drawn_out > 0, drawn_in / np.where(drawn_out > 0, drawn_out, 1.0), np.nan)
            n = int((d_in > 0).sum())
            stratum = f"kind={kind}"
            out.add("false_alarms_per_person_year", rate_in, _interval(drawn_in, alpha, vary), n=n,
                    population="controls", budget=budget, stratum=f"{stratum};inside")
            out.add("false_alarms_per_person_year", rate_out, _interval(drawn_out, alpha, vary),
                    n=int(controls.sum()), population="controls", budget=budget, stratum=f"{stratum};outside")
            out.add("rate_ratio", ratio, _interval(drawn_ratio, alpha, vary), n=n, population="controls",
                    budget=budget, stratum=stratum, note=_left_out(drawn_ratio, vary))
            excess = float(f_in.sum() - (rate_out * d_in.sum() / episodes.PERSON_YEAR_DAYS if math.isfinite(rate_out)
                                         else _NAN))
            out.add("false_alarms_in_excess", excess, n=n, population="controls", budget=budget, stratum=stratum)
            k_lo = int((w_lo[mine] - e_lo[mine]).min()) - EVENT_BASELINE_DAYS
            k_hi = int((w_hi[mine] - e_lo[mine]).max()) + EVENT_BASELINE_DAYS
            offsets = np.arange(k_lo, k_hi + 1)
            cols = e_lo[mine][:, None] + offsets[None, :]
            rows_k = np.broadcast_to(row[mine][:, None], cols.shape)
            on = (cols >= 0) & (cols < n_days)
            cold = np.zeros(cols.shape, dtype=bool)
            cold[on] = layout.cold[rows_k[on], cols[on]]
            past = cols >= n_days
            cold[past] = _cold_past_grid(layout, rows_k[past], cols[past])
            hit = np.zeros(cols.shape, dtype=bool)
            hit[on] = alarm[rows_k[on], cols[on]]
            den, num = cold.sum(axis=0), (cold & hit).sum(axis=0)
            for k, a, b in zip(offsets, num, den):
                out.add("share_in_alarm", float(a) / b if b else _NAN, n=int(b), population="controls",
                        budget=budget, stratum=f"{stratum};offset={int(k)}")
    return out.frame()


def by_control_windows(layout: Layout, det, rows: pd.DataFrame,
                       windows: t.Mapping[str, control_windows.ControlWindows], *, subset: str, bootstrap_n: int,
                       seed: int, alpha: float) -> pd.DataFrame:
    """The detector's alarms in the windows a study names in the matched controls' lives, at each budget (rows of
    :data:`MEASURE_COLUMNS`, ``reading`` :data:`CONTROL_WINDOWS`, ``population`` ``controls``). In no conclusion.

    Nothing the detector watches for is known to happen to a control, so whatever sets it off more in such a window
    says how else an alarm can come about. Per name of ``windows``, by its rule:

    - ``false_alarms``: :func:`around_events`' rows, the window taken for the event's and its first day for the
      event's (``stratum`` ``kind=<name>;inside``, ``;outside``, ``;offset=<k>`` and ``kind=<name>``);
    - ``within_person``: the within-person ratio with the windows' cold days in place of the hot days
      (``within_person.window_days``), ``within_person_ratio`` with ``above_1``, against all the same people's other
      cold days (``stratum`` ``kind=<name>``) and, where the name leaves windows out, against those of them outside
      these (``kind=<name>;without=<left_out>``). ``n`` is the controls compared, those with a day of each side in one
      band of days learned, and the interval comes from the control draws of :func:`read`, so windows over the
      pseudo-episodes give :func:`read`'s ``within_person_ratio_controls``;
    - either way ``windows``, the number read (``budget`` null, ``n`` the controls they are of): for the false alarms
      those holding a cold day that counts as inside, and for a ratio, under each of its strata, those with a day that is
      compared.

    A name with no window here has its ``windows`` row, 0, and a ratio's rows without a value, each saying why.

    Parameters
    ----------
    layout : Layout
    det : readings.Detector
    rows : pandas.DataFrame
        The windows (``outcomes.control_windows.ControlWindowsTable.of``): those of the names read and those they leave
        out. Of any people; only the controls' are read.
    windows : mapping
        ``{name: ControlWindows}``, the names read, each of rule ``false_alarms`` or ``within_person``.
    subset, bootstrap_n, seed, alpha
        As :func:`read`'s: the same values give the same draws.
    """
    out = _Rows(subset, CONTROL_WINDOWS)
    people = np.asarray(layout.people.astype(str))
    controls = layout.controls & (layout.cold_days > 0)
    control_w = _draws(people, controls, bootstrap_n, seed, CONTROL_DRAWS, subset, PRIMARY)
    kind = rows["name"].astype(str)
    of = {name: rows.loc[(kind == name).to_numpy(dtype=bool)].reset_index(drop=True) for name in set(kind)}
    none = rows.iloc[:0]

    def counted(held: np.ndarray, stratum: str, note: str = NO_WINDOW_NOTE) -> None:
        out.add("windows", float(held.sum()), n=int((held > 0).sum()), population="controls", stratum=stratum,
                note=None if held.any() else note)

    def why_none(days: within_person.WindowDays) -> str:
        return NO_WINDOW_RATIO_NOTE if days.inside.any() else NO_WINDOW_NOTE

    compared: list[tuple[str, within_person.WindowDays]] = []
    around: list[pd.DataFrame] = []
    for name, declared in windows.items():
        mine, stratum = of.get(name, none), f"kind={name}"
        if declared.rule == control_windows.FALSE_ALARMS:
            counted(within_person.windows_held(layout, mine), stratum)
            around.append(mine)
            continue
        compared.append((stratum, within_person.window_days(layout, mine)))
        if declared.left_out is not None:
            compared.append((f"{stratum};without={declared.left_out}",
                             within_person.window_days(layout, mine, left_out=of.get(declared.left_out, none))))
    for stratum, days in compared:
        counted(days.windows, stratum, why_none(days))
    for budget, threshold in det.thresholds().items() if compared else ():
        alarm = None if threshold is None else alarms.alarm_days(
            layout.series, det.configuration.policy, det.configuration.m, threshold, quiet_period=det.quiet_period)
        for stratum, days in compared:
            where = {"population": "controls", "budget": budget, "stratum": stratum}
            if alarm is None:
                out.add("within_person_ratio", _NAN, n=0, note=calibrate.UNREACHED_NOTE, **where)
                continue
            found = within_person.window_counts(layout, alarm, days)
            value, why_not = _ratio(found)
            why_not = None if why_not is None else why_none(days)
            drawn, vary = found.draws(control_w), bootstrap.can_vary(people[found.compared])
            ci, n = _interval(drawn, alpha, vary), int(found.compared.sum())
            few = None if vary or why_not else FEW_CONTROLS_NOTE
            out.add("within_person_ratio", value, ci, n=n, note=_notes(why_not, few, _left_out(drawn, vary)), **where)
            out.add("above_1", float(lies_above(ci, 1.0)), n=n, note=_notes(why_not, few), **where)
    table = out.frame()
    events = pd.concat(around, ignore_index=True) if around else none
    if len(events):
        events = events.rename(columns={"name": "kind"}).assign(event_start=events["window_start"])
        found = around_events(layout, det, events, subset=subset, bootstrap_n=bootstrap_n, seed=seed, alpha=alpha)
        if len(found):
            table = pd.concat([table, found.assign(reading=pd.array([CONTROL_WINDOWS] * len(found), dtype="string"))],
                              ignore_index=True)
    return table


def compare(measures: t.Mapping[str, Measures], pairs: t.Sequence[tuple[str, str]], *, subset: str,
            reading: str = PRIMARY, alpha: float) -> pd.DataFrame:
    """Comparing detectors: for each named pair of rungs read on one set, the difference of their
    improvements over chance at each budget, with its percentile interval over the same case draws. Intervals, not
    tests: no p-value.

    Parameters
    ----------
    measures : mapping
        A rung's name -> its :class:`Measures` on the set.
    pairs : sequence of (str, str)
        The rungs compared, ``first − second``; a pair naming a rung not in ``measures`` is skipped.

    Raises
    ------
    ValueError
        Two rungs whose draws resample different case lists (they would not be paired).
    """
    rows = []
    for first, second in pairs:
        if first not in measures or second not in measures:
            continue
        a, b = measures[first], measures[second]
        if a.cases != b.cases:
            raise ValueError(f"rungs {first!r} and {second!r} were read on different cases of {subset!r}: their case "
                             "draws are not paired")
        for budget in sorted(set(a.draws) & set(b.draws)):
            mine = a.rows.loc[(a.rows["metric"] == "improvement_over_chance") & (a.rows["budget"] == budget)]
            theirs = b.rows.loc[(b.rows["metric"] == "improvement_over_chance") & (b.rows["budget"] == budget)]
            value = float(mine["value"].iloc[0]) - float(theirs["value"].iloc[0])
            low, high = bootstrap.percentile_interval(a.draws[budget] - b.draws[budget], alpha)
            rows.append({"task_set": subset, "reading": reading, "budget": float(budget), "first": first,
                         "second": second, "metric": "improvement_over_chance_difference", "value": value,
                         "ci_low": low, "ci_high": high, "n": int(mine["n"].iloc[0])})
    out = pd.DataFrame(rows, columns=COMPARISON_COLUMNS)
    for c in ("task_set", "reading", "first", "second", "metric"):
        out[c] = out[c].astype("string")
    return out
