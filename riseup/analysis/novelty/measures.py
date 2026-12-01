"""The measures of a chosen detector on a set read.

Once the development set has chosen a detector and set its thresholds to the two budgets
(``analysis.novelty.calibrate``), its alarms on a set read are fixed, and this module counts its measures,
**at each budget** (rows' ``budget``: the strict, then the lenient):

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
  cold days in alarm) with ``above_1``;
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
  ``share_without_false_alarm``);
- **lead time**: ``improvement_within`` the last *d* days before the record (``lead_days`` *d*, from 1 to the
  longest window), and for each day *k* before the record ``share_in_alarm_starts`` and ``share_in_alarm_pseudo``
  (``lead_days`` *k*): among the starts for which that day is hot, the share in alarm on it, and the same on their
  pseudo-episodes (descriptive, no interval);
- **burden** where the caller gives the study population's cold person-years *C* and scored starts *S*:
  ``burden`` = *F C / (h S)*, false alarms raised for each start detected;
- **the valid-days pairs** (``stratum`` :data:`VALID_DAYS_PAIRS`, the sensitivity analysis of missing wear): the hit
  rate, the chance reference and the improvement over the pairs whose case and control each hold **noon valid days**
  on at least ⌈d/2⌉ of the case's *d* hot days, and ``pairs_dropped``; beside them ``case_side_starts``, the scored
  starts passing on the case side alone. The valid days are the round's ``burn_in`` rows
  (``alarms.DaySeries.valid``: every eligible window, the same for every detector of one task, whatever it scores),
  never the chosen detector's scored days, so the pairs kept do not move with the detector. Under a task of one worn
  hour the ``burn_in`` rows mark the days with a worn hour, so those are its valid days;
- beside the headline, two development diagnostics: ``cold_days_scored_share`` (the controls' cold days with a score)
  and ``hot_days_scored_share`` (the starts' hot days with a score).

**Uncertainty**: 95% percentile intervals from people-resampling
draws, no strata, two families seeded apart. A **case draw** resamples the cases (people holding a scored start of the
set read) by **linked group** (``Layout.linked_groups``: the cases joined through a shared control, directly or
through other cases, a case linked to no other a group of its own), each group with all its cases' scored starts and
the pseudo-episodes matched to them, so one control's alarms never count twice as independent evidence of chance: the
hit rate, the chance reference, the improvement, the within-person ratio, the lead-time curve and the burden's hit
rate. The false alarms are resampled person by person, the people on whose cold days they are counted: a **control
draw** resamples the controls with a cold day, each once, for their own false alarms, time in warning and spread; the
cases' false alarms resample the cases one by one, on the case draws' seed (with no control shared, the case draws
are these same draws). Both families are seeded by the set read alone, so every rung read on the same set draws the
same people: the per-draw improvements (:class:`Measures` ``draws``) are paired across rungs, and :func:`compare`
takes their differences. A case-side row whose cases form fewer than two linked groups has no interval, since no draw
can differ from them, and says so in its ``note`` (:data:`FEW_GROUPS_NOTE`): ``beats_chance`` and ``above_1`` then
read 0 for want of an interval.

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
from riseup.analysis.novelty import alarms, calibrate
from riseup.analysis.novelty.calibrate import chance_of
from riseup.analysis.novelty.layout import PAIR_REFUSALS, Layout

__all__ = [
    "CASE_DRAWS",
    "COMPARISON_COLUMNS",
    "CONTROL_DRAWS",
    "FEW_GROUPS_NOTE",
    "MEASURE_COLUMNS",
    "NO_PAIR_NOTE",
    "PRIMARY",
    "NO_VALID_DAYS_NOTE",
    "QUIET_PERIOD_RATE_NOTE",
    "SPLIT_HOT_DAYS_NOTE",
    "VALID_DAYS_PAIRS",
    "Measures",
    "CURVE_COLUMNS",
    "EVENT_BASELINE_DAYS",
    "OTHER_EVENTS",
    "around_events",
    "compare",
    "curve",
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
#: The days either side of an event's window over which the share in alarm is read, as a baseline.
EVENT_BASELINE_DAYS: int = 28
#: The note of a measure over the pairs where no start holds a control.
NO_PAIR_NOTE: str = "no scored start holds a matched control in this set: no chance reference"
#: The note of a case-side row with no interval because its cases form one linked group or none: every case draw is
#: then the sample itself (``analysis.bootstrap.can_vary``), so ``beats_chance`` and ``above_1`` read 0 for want of an
#: interval, not because one lies at or below its line.
FEW_GROUPS_NOTE: str = ("no interval: the cases read here form fewer than two linked groups, so no case draw can "
                        "differ from them")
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
#: The deciles of the controls' false alarms per person-year (the spread).
DECILES: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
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


def _notes(*notes: str | None) -> str | None:
    """The notes given, joined by ``"; "`` (the readings' convention); ``None`` with none."""
    kept = [n for n in notes if n]
    return "; ".join(kept) if kept else None


def _few(groups_vary: bool) -> str | None:
    """:data:`FEW_GROUPS_NOTE` where the case draws over these groups cannot vary, else ``None``."""
    return None if groups_vary else FEW_GROUPS_NOTE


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
         population: tuple[float, int] | None = None) -> Measures:
    """One set's measures (module docstring), at each budget of the detector (``readings.Detector.thresholds``).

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
    """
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
    draws_of: dict[float, np.ndarray] = {}
    for budget, threshold in det.thresholds().items():
        if threshold is None:
            out.add("improvement_over_chance", _NAN, n=n_starts, budget=budget,
                    note=calibrate.UNREACHED_NOTE)
            continue
        alarm = alarms.alarm_days(layout.series, det.configuration.policy, det.configuration.m, threshold,
                                  refractory=det.refractory)
        runs = episodes.alarm_runs(alarm, layout.cold)
        # The controls' false alarms, time in warning and spread (control draws).
        in_warning = (alarm & layout.cold).sum(axis=1).astype("float64")
        days = layout.cold_days.astype("float64")
        false = runs.counted.astype("float64")
        rate = episodes.false_alarm_rate(days[controls], false[controls]) if total_cold else _NAN
        drawn = _rate(control_w, false * controls, days * controls)
        out.add("false_alarms_per_person_year", rate, _interval(drawn, alpha, controls_vary), n=int(controls.sum()),
                population="controls", budget=budget)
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
        pair_hit = (layout.in_alarm_on_hot(alarm, rows=pairs.control, items=pairs.start)
                    if pairs is not None and len(pairs) else np.zeros(0, dtype=bool))
        chance = chance_of(layout, pair_hit)
        paired = ~np.isnan(chance)
        start_w = case_w[:, start_row]
        h = hits.astype("float64")
        out.add("hit_rate", float(h.mean()), _interval(_weighted(start_w, h, np.ones(n_starts, bool)), alpha,
                                                       groups_vary), n=n_starts, budget=budget, note=_few(groups_vary))
        out.add("unpaired_starts", float((~paired).sum()), n=n_starts, budget=budget)
        if math.isfinite(rate):
            # The random-alarm check at the detector's quiet period, the Poisson form beside; at a rate of 365.25 / R or
            # more it has no share, and the row says so.
            check, note = _chance_random(n_hot, rate, det.refractory)
            if note is None and split:
                note = SPLIT_HOT_DAYS_NOTE.format(n=split)
            out.add("chance_random", check, n=n_starts, budget=budget, note=note)
            out.add("chance_random_poisson", episodes.chance_random_poisson(n_hot, np.full(n_starts, rate)),
                    n=n_starts, budget=budget)
        if paired.any():
            diff = np.where(paired, h - np.nan_to_num(chance), 0.0)
            improvement = episodes.improvement_over_chance(chance, h)
            drawn = _weighted(start_w, diff, paired)
            draws_of[float(budget)] = drawn
            paired_vary = bootstrap.can_vary(groups[start_row[paired]])
            ci = _interval(drawn, alpha, paired_vary)
            out.add("hit_rate_paired", float(h[paired].mean()),
                    _interval(_weighted(start_w, h, paired), alpha, groups_vary), n=int(paired.sum()), budget=budget,
                    note=_few(groups_vary))
            out.add("chance_reference", float(chance[paired].mean()),
                    _interval(_weighted(start_w, np.nan_to_num(chance), paired), alpha, groups_vary),
                    n=int(paired.sum()), budget=budget, note=_few(groups_vary))
            out.add("improvement_over_chance", improvement, ci, n=int(paired.sum()), budget=budget,
                    note=_few(paired_vary))
            out.add("beats_chance", float(math.isfinite(ci[0]) and ci[0] > 0), n=int(paired.sum()), budget=budget,
                    note=_few(paired_vary))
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
        # The within-person reference (case draws): per case, hot and cold days in alarm.
        a = np.bincount(start_row, weights=np.bincount(*_hot_in_alarm(layout, alarm), minlength=n_starts),
                        minlength=layout.n_people)
        n1 = np.bincount(start_row, weights=n_hot.astype("float64"), minlength=layout.n_people)
        b, n0 = in_warning, days
        keep = cases & (n0 > 0)
        try:
            ratio = episodes.mantel_haenszel_ratio(a[keep], n1[keep], b[keep], n0[keep])
            note = None
        except ValueError as error:
            ratio, note = _NAN, str(error)
        values = []
        for w in case_w:
            try:
                values.append(episodes.mantel_haenszel_ratio(a[keep], n1[keep], b[keep], n0[keep],
                                                             sample_weight=w[keep]))
            except ValueError:
                values.append(_NAN)
        ci = _interval(np.asarray(values), alpha, groups_vary)
        out.add("within_person_ratio", ratio, ci, n=int(keep.sum()), budget=budget,
                note=_notes(note, _few(groups_vary)))
        out.add("above_1", float(math.isfinite(ci[0]) and ci[0] > 1), n=int(keep.sum()), budget=budget,
                note=_few(groups_vary))
        # Lead time: the improvement within the last d days, and the per-day shares.
        if width and paired.any():
            nearest, s_hot, s_alarm = _leads(layout, alarm, start_row, np.arange(n_starts), width)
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
                        _interval(drawn_d[:, k], alpha, groups_vary), n=int(paired.sum()), budget=budget,
                        lead=int(k + 1), note=_few(groups_vary))
                out.add("share_in_alarm_starts", float(s_alarm[k]) / s_hot[k] if s_hot[k] else _NAN,
                        n=int(s_hot[k]), budget=budget, lead=int(k + 1))
                out.add("share_in_alarm_pseudo", float(p_alarm[k]) / p_hot[k] if p_hot[k] else _NAN,
                        n=int(p_hot[k]), budget=budget, lead=int(k + 1))
        # The burden: F C / (h S), with C and S the study population's.
        if population is not None:
            years, n_population = population
            h_all = float(h.mean())
            value = rate * years / (h_all * n_population) if h_all > 0 and n_population > 0 else _NAN
            f_draw = _rate(control_w, false * controls, days * controls)
            h_draw = _weighted(start_w, h, np.ones(n_starts, bool))
            with np.errstate(invalid="ignore", divide="ignore"):
                drawn = np.where(h_draw > 0, f_draw * years / (h_draw * n_population), np.nan)
            undefined = None if math.isfinite(value) else "no start hit: the burden is undefined"
            out.add("burden", value, _interval(drawn, alpha, groups_vary and controls_vary), n=n_starts,
                    budget=budget, note=_notes(undefined, _few(groups_vary)))
    return Measures(rows=out.frame(), draws=draws_of,
                    cases=_ids_hash([f"{p}\t{g}" for p, g in zip(people[cases], groups[cases])]))


def _chance_random(n_hot: np.ndarray, rate: float, refractory: int) -> tuple[float, str | None]:
    """The random-alarm check of starts with ``n_hot`` hot days at ``rate`` and the detector's quiet period
    (``metrics.episodes.chance_random``), and ``None``; or NaN and :data:`QUIET_PERIOD_RATE_NOTE` where the check
    refuses the rate (``episodes.QuietPeriodRateError``, ``365.25 / R`` or more a person-year). Any other refusal
    propagates: it is a fault, not a reading."""
    try:
        return episodes.chance_random(n_hot, np.full(len(n_hot), rate), quiet_period=int(refractory)), None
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


def _hot_in_alarm(layout: Layout, alarm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(start position, weight)`` for :func:`numpy.bincount`: each start's on-grid hot days in alarm."""
    n = len(layout.starts)
    pos, row, col = layout.hot_cells(np.arange(n), layout.starts["row"].to_numpy(dtype="int64"))
    return pos, alarm[row, col].astype("float64")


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
        run = alarms.run_policy(layout.series, configuration.policy, configuration.m, grid, refractory=det.refractory,
                                count_mask=layout.cold & controls[:, None], windows=[*starts, *pseudo], people=people,
                                totals=True)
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
                random[k] = _chance_random(n_hot, rates[k], det.refractory)[0]
                poisson[k] = episodes.chance_random_poisson(n_hot, np.full(n_starts, rates[k]))
    out = pd.DataFrame({"candidate": np.arange(grid.size), "threshold": grid, "false_alarms_per_person_year": rates,
                        "hit_rate": hit_rate, "chance_reference": chance, "improvement_over_chance": improvement,
                        "chance_random": random, "chance_random_poisson": poisson})
    out.insert(0, "task_set", pd.array([subset] * len(out), dtype="string"))
    return out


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
    The days counted are the cold days on each person's grid (a cold day before their first stored window holds no
    alarm and no score); the outside denominator is every other cold day of the controls.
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
                                  refractory=det.refractory)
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
            d_in = inside.sum(axis=1).astype("float64")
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
                    budget=budget, stratum=stratum)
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
            hit = np.zeros(cols.shape, dtype=bool)
            hit[on] = alarm[rows_k[on], cols[on]]
            den, num = cold.sum(axis=0), (cold & hit).sum(axis=0)
            for k, a, b in zip(offsets, num, den):
                out.add("share_in_alarm", float(a) / b if b else _NAN, n=int(b), population="controls",
                        budget=budget, stratum=f"{stratum};offset={int(k)}")
    return out.frame()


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
