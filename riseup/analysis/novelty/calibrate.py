"""Calibration to the false-alarm budgets, and a stream round's selection score.

A stream round stores each person's daily scores once; everything after it is read off them. The
**downstream grid** (:class:`Downstream`; an experiment spec's **alarm grid**, one a rung names) is what a
rung's rounds are read through: an ordered list of **configurations** (:class:`Configuration`, an *M* with
an alarm policy), written as **blocks**, each every *M* of its ``top_m`` with every policy of its
``alarm_policies`` (:func:`parse_grid`), at the condition's two
false-alarm **budgets** (false alarms per person-year: a **strict** one and a **lenient** one) and the
experiment's **quiet period** *R* (the code's ``refractory``: the spec's
``quiet_period_days``, part of the detector and never the labelling's hot window). A per-domain accumulator
(``alarms.DOMAIN_POLICIES``) runs at *M* = 1 only, its own ``r`` saying how many domains it combines, so a block
holding one beside another *M* is refused, never narrowed. Setting the threshold to a budget and choosing the other settings are the
evaluation's (the same procedure for every detector, reading only the evaluation's counts on the
development set); what a threshold is compared with is the alarm policy's. For each configuration, on
the selection data:

1. **The candidates** (:func:`candidates`): 1,000 quantiles of the policy's statistic, run with no alarm,
   over every selection person's scored days, ties collapsed. Fixed in advance and recorded by its rule.
2. **The thresholds** (:func:`calibrate`, :func:`threshold_at`): at each budget, the smallest candidate from
   which every candidate up to the largest keeps the **false alarms per person-year on the controls' cold
   days** within the budget, the strict one's and the lenient one's alike. A false alarm is a run of alarm
   days holding a cold day (``metrics.episodes.alarm_runs``); every cold day of each control (the task's
   ``representative`` people, each once) is in the denominator. Restarts and the quiet period make the rate
   not fall steadily as the threshold rises, so every candidate is run, and a candidate whose rate dips
   within the budget between larger ones above it is not taken.
   A configuration with no such candidate at the strict budget is **unreachable**: recorded, and out of the
   choice.
3. **The pairs' counts** at those thresholds (:class:`PairCounts`): the hit rate over every scored start, and
   over the starts holding a matched control the chance reference and the **improvement over chance**, the
   mean of ``hit − chance`` (``metrics.episodes.improvement_over_chance``).

**The trial's score** (:func:`select`) is the best configuration's improvement
over chance at the strict budget less ``rate / (2 · budget · n_paired)``: the rate is at most the budget there,
so the term is below half of one pair's share and never reorders two improvements; it breaks a tie in favour
of fewer false alarms. Exact ties left are drawn with the experiment's seed and flagged. Only the threshold
then changes between budgets: the lenient budget's is read off the same calibration with the configuration
fixed. A round none of whose configurations is reachable has no score (:class:`Unreachable`). Pure: the
layouts come from :mod:`.layout`, their pairs placed (``Layout.with_pairs``).
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import math
import typing as t

import numpy as np

from riseup.analysis import bootstrap
from riseup.analysis.metrics import episodes
from riseup.analysis.novelty import alarms
from riseup.analysis.novelty.layout import Layout
from riseup.models import schema as models_schema

__all__ = [
    "BLOCK_FIELDS",
    "BUDGET_NAMES",
    "CALIBRATION_THREADS",
    "CANDIDATES",
    "NO_PAIRS",
    "POPULATION",
    "THRESHOLD_RULE",
    "Calibration",
    "Configuration",
    "Downstream",
    "PairCounts",
    "Selection",
    "UNREACHED_NOTE",
    "Unreachable",
    "calibrate",
    "candidates",
    "parse_downstream",
    "chance_of",
    "pair_counts",
    "parse_grid",
    "select",
    "threshold_at",
]

#: The candidate thresholds: this many quantiles of the statistic over the selection people's scored days.
CANDIDATES: int = 1000
#: How a threshold is set to a budget (:func:`threshold_at`), as the scoring configuration records it: the smallest
#: candidate from which every larger one keeps within the budget. In what a round's selection score hashes
#: (``Downstream.record``), so an entry calibrated by another rule is never read back as this one's.
THRESHOLD_RULE: str = "smallest_with_every_larger_within_budget"
#: Whose cold days the false alarms are calibrated on: the controls, the task's representative people (the split's
#: ``<condition>_control``), each once.
POPULATION: str = "controls"
#: The two budgets of an experiment, as its ``budget`` field names them: the configuration is chosen at the first.
BUDGET_NAMES: tuple[str, ...] = ("strict", "lenient")
#: What a reading says at a budget no candidate threshold keeps (:func:`threshold_at`): the one wording, read by the
#: readings and the measures alike.
UNREACHED_NOTE: str = ("no candidate threshold keeps this budget with every higher candidate on the selection data's "
                       "calibration")
#: Why the selection data cannot choose: no scored start holds a matched control, so no improvement over chance.
NO_PAIRS: str = ("the selection data hold no scored start with a matched control (splits/<split>_matching.parquet, "
                 "read through analysis.novelty.layout.Layout.with_pairs): the improvement over chance, the selection "
                 "target, needs the development set's pairs")
#: Threads :func:`select` calibrates a round's configurations in, sharing one layout: each configuration's
#: calibration is pure and mostly whole-array numpy work, which runs outside the interpreter lock, so they overlap
#: (measured on the synthetic root: 4 threads 2.3x, more no faster). Each holds its candidates' values (one number
#: a scored day, ``alarms.free_values``, never a people x days grid), its stepping's blocks and its counts summed over
#: the people (``run_policy``'s ``totals``), the layout's rows run in place (``people``): a fraction of a gigabyte on a
#: cohort's selection data, a little more for a domain policy. The
#: order of the results is the configurations' whatever the threads.
CALIBRATION_THREADS: int = 4


class Unreachable(ValueError):
    """No configuration of the downstream grid reaches the false-alarm budget on the selection data."""


@dataclasses.dataclass(frozen=True)
class Configuration:
    """One downstream setting: the daily score's *M* and an alarm policy at its fixed settings."""

    m: int
    policy: alarms.AlarmPolicy

    def label(self) -> str:
        """``M1:cusum(0.5)``: what a record and the console call it."""
        return f"M{self.m}:{self.policy.label()}"

    def record(self) -> dict[str, t.Any]:
        return {"top_m": int(self.m), "alarm_policy": self.policy.record()}


@dataclasses.dataclass(frozen=True)
class Downstream:
    """A rung's downstream grid (module docstring): its configurations in order (``pairs``), at two budgets and one
    *R*. ``budget`` is the strict budget (the choice's), ``lenient`` the lenient one, at least as large; ``refractory``
    the quiet period *R*, the experiment's ``quiet_period_days`` (``models.novelty.experiment.plan``). Built by
    :func:`parse_grid` (or :func:`parse_downstream`, one block)."""

    budget: float
    pairs: tuple[Configuration, ...]
    refractory: int
    lenient: float | None = None

    @property
    def top_m(self) -> tuple[int, ...]:
        """The *M* values the grid holds, each once, in order of first appearance."""
        return tuple(dict.fromkeys(int(c.m) for c in self.pairs))

    @property
    def policies(self) -> tuple[alarms.AlarmPolicy, ...]:
        """The policies the grid holds, each once, in order of first appearance."""
        return tuple(dict.fromkeys(c.policy for c in self.pairs))

    @property
    def budgets(self) -> dict[str, float]:
        """``{"strict": ..., "lenient": ...}`` (the lenient the strict where none was given)."""
        return {"strict": float(self.budget), "lenient": float(self.budget if self.lenient is None else self.lenient)}

    def configurations(self) -> list[Configuration]:
        """The grid's configurations, in order (:func:`parse_grid`: its blocks in order, each *M* outer)."""
        return list(self.pairs)

    def record(self) -> dict[str, t.Any]:
        """What the scoring configuration hashes and the record states: the configurations in order, the
        grid's content, never its name nor its blocks as written, so two rungs whose grids hold the same pairs in the
        same order share a round's ``metrics.json`` entry."""
        return {"budget": self.budgets, "configurations": [c.record() for c in self.pairs],
                "refractory_days": int(self.refractory), "population": POPULATION,
                "candidates": {"rule": "quantiles", "n": CANDIDATES}, "threshold_rule": THRESHOLD_RULE}


#: What a block of an alarm grid holds (:func:`parse_grid`): every *M* of ``top_m`` with every policy of
#: ``alarm_policies``.
BLOCK_FIELDS: tuple[str, ...] = ("top_m", "alarm_policies")


def _budget(budget: t.Any) -> tuple[float, float]:
    if (not isinstance(budget, t.Mapping) or set(budget) != set(BUDGET_NAMES)
            or any(isinstance(budget[k], bool) or not isinstance(budget[k], (int, float))
                   or not math.isfinite(budget[k]) or budget[k] <= 0 for k in BUDGET_NAMES)):
        raise ValueError(f"budget is {{\"strict\": <a positive number>, \"lenient\": <a positive number>}}, false "
                         f"alarms per person-year, got {budget!r}")
    if budget["lenient"] < budget["strict"]:
        raise ValueError(f"the lenient budget is at least the strict one, got {budget!r}")
    return float(budget["strict"]), float(budget["lenient"])


def _block(top_m: t.Any, alarm_policies: t.Any, *, where: str, allowed_m: t.Collection[int]) -> list[Configuration]:
    """One block's configurations (:func:`parse_grid`), its form checked; ``where`` (``alarm_grids.<name>[<i>]``, or
    empty) names it in every message."""
    at = f"{where}: " if where else ""
    if (not isinstance(top_m, (list, tuple)) or not top_m or len(set(top_m)) != len(top_m)
            or any(isinstance(m, bool) or not isinstance(m, int) or m not in allowed_m for m in top_m)):
        raise ValueError(f"{at}top_m is a non-empty list of distinct values among {sorted(allowed_m)}, got "
                         f"{top_m!r}")
    if not isinstance(alarm_policies, (list, tuple)) or not alarm_policies:
        raise ValueError(f"{at}alarm_policies is a non-empty list of policies, got {alarm_policies!r}")
    policies = []
    for j, value in enumerate(alarm_policies):
        try:
            policies.append(alarms.parse_policy(value))
        except ValueError as error:
            raise ValueError(f"{where}{'.' if where else ''}alarm_policies[{j}]: {error}") from None
    if len(set(policies)) != len(policies):
        raise ValueError(f"{at}alarm_policies repeats a policy: {[p.label() for p in policies]}")
    domain = [p.label() for p in policies if p.per_domain]
    if domain and list(top_m) != [1]:
        raise ValueError(f"{at}a per-domain policy runs at M = 1 only (its r says how many domains it sums), and "
                         f"this block's top_m is {list(top_m)}: give {domain} a block whose top_m is [1]")
    return [Configuration(m=int(m), policy=p) for m in top_m for p in policies]


def _grid(budget: t.Any, blocks: t.Sequence[t.Mapping[str, t.Any]], *, refractory: int, where: str,
          allowed_m: t.Collection[int]) -> Downstream:
    strict, lenient = _budget(budget)
    pairs: list[Configuration] = []
    for i, block in enumerate(blocks):
        here = f"{where}[{i}]" if where else ""
        at = f"{here}: " if here else ""
        if not isinstance(block, t.Mapping) or set(block) != set(BLOCK_FIELDS):
            raise ValueError(f"{at}a block is exactly {{\"top_m\": [<M>, ...], \"alarm_policies\": [<policy>, "
                             f"...]}} (every M with every policy), got {block!r}")
        for configuration in _block(block["top_m"], block["alarm_policies"], where=here, allowed_m=allowed_m):
            if configuration in pairs:
                raise ValueError(f"{at}the grid repeats {configuration.label()}: each configuration once")
            pairs.append(configuration)
    if int(refractory) < 1:
        raise ValueError(f"the quiet period (refractory) is at least one day, got {refractory}")
    return Downstream(budget=strict, pairs=tuple(pairs), refractory=int(refractory), lenient=lenient)


def parse_grid(name: str, budget: t.Any, grid: t.Any, *, refractory: int) -> Downstream:
    """An experiment's alarm grid ``alarm_grids[name]`` (a list of blocks ``{"top_m": [...], "alarm_policies":
    [...]}``) at its ``budget`` and quiet period, checked: the one parser of a grid (module docstring).

    The configurations are the blocks' in order, each block every *M* of its ``top_m`` (outer) with every policy of
    its ``alarm_policies``. The values of *M* are ``models.schema.TOP_M``, the one definition. ``budget`` is
    ``{"strict": <false alarms per person-year>, "lenient": <at least the strict>}``: the condition's two budgets
    (for example 1 and 2). Every message names where it is,
    ``alarm_grids.<name>[<block>]``.

    Raises
    ------
    ValueError
        A grid that is not a non-empty list of blocks; a block off its form (exactly its two keys; ``top_m`` a non-empty
        list of distinct values of ``TOP_M``; ``alarm_policies`` a non-empty list of policies, each of
        ``alarms.parse_policy``'s form, none repeated); a per-domain policy in a block whose ``top_m`` is not ``[1]``;
        a configuration repeated across blocks; a budget off its form; a quiet period below one day.
    """
    where = f"alarm_grids.{name}"
    if not isinstance(grid, (list, tuple)) or not grid:
        raise ValueError(f"{where}: an alarm grid is a non-empty list of blocks {{\"top_m\": [...], "
                         f"\"alarm_policies\": [...]}}, got {grid!r}")
    return _grid(budget, grid, refractory=refractory, where=where, allowed_m=models_schema.TOP_M)


def parse_downstream(budget: t.Any, top_m: t.Any, alarm_policies: t.Any, *, refractory: int,
                     allowed_m: t.Collection[int] = models_schema.TOP_M) -> Downstream:
    """A grid of one block, every *M* of ``top_m`` with every policy of ``alarm_policies``, checked by
    :func:`parse_grid`'s rules (``top_m`` against ``allowed_m``, ``models.schema.TOP_M`` unless narrowed), its messages
    without a grid's name.

    Raises
    ------
    ValueError
        As :func:`parse_grid`: a per-domain policy beside an *M* other than 1 included, refused rather than paired with
        *M* = 1 alone.
    """
    return _grid(budget, [{"top_m": top_m, "alarm_policies": alarm_policies}], refractory=refractory, where="",
                 allowed_m=allowed_m)


def candidates(layout: Layout, configuration: Configuration) -> np.ndarray:
    """The candidate thresholds (module docstring, step 1): ascending, ties collapsed; empty with no scored day.

    Drawn from the statistic's values alone (``alarms.free_values``), partitioned in place: no people x days grid is
    held, and a quantile reads the values' multiset, so the candidates are the grid's."""
    values = alarms.free_values(layout.series, configuration.policy, configuration.m)
    if values.size == 0:
        return np.empty(0)
    return np.unique(np.quantile(values, np.linspace(0.0, 1.0, CANDIDATES), overwrite_input=True))


@dataclasses.dataclass(frozen=True)
class PairCounts:
    """The starts' and pairs' counts at one threshold (module docstring, step 3): ``hits`` each start's hit (``(S,)``
    bool), ``chance`` each start's chance, the mean of its controls' chance hits (``(S,)`` float, NaN for a start kept
    without a control)."""

    hits: np.ndarray
    chance: np.ndarray

    @property
    def n_starts(self) -> int:
        return int(len(self.hits))

    @property
    def paired(self) -> np.ndarray:
        return ~np.isnan(self.chance)

    @property
    def n_paired(self) -> int:
        return int(self.paired.sum())

    @property
    def hit_rate(self) -> float:
        return float(self.hits.mean()) if self.n_starts else float("nan")

    @property
    def hit_rate_paired(self) -> float:
        return float(self.hits[self.paired].mean()) if self.n_paired else float("nan")

    @property
    def chance_reference(self) -> float:
        return float(self.chance[self.paired].mean()) if self.n_paired else float("nan")

    @property
    def improvement(self) -> float:
        """``metrics.episodes.improvement_over_chance``; NaN with no pair."""
        if not self.n_paired:
            return float("nan")
        return episodes.improvement_over_chance(self.chance, self.hits.astype("float64"))

    def record(self) -> dict[str, t.Any]:
        return {"n_starts": self.n_starts, "n_paired": self.n_paired, "n_hits": int(self.hits.sum()),
                "hit_rate": self.hit_rate, "hit_rate_paired": self.hit_rate_paired,
                "chance_reference": self.chance_reference, "improvement_over_chance": self.improvement}


def chance_of(layout: Layout, pair_hit: np.ndarray) -> np.ndarray:
    """``(S,)``: each start's chance, the mean of its pairs' chance hits (``pair_hit``, ``(Q,)``); NaN without a pair."""
    n = len(layout.starts)
    pairs = layout.pairs
    if pairs is None or not len(pairs):
        return np.full(n, np.nan)
    count = np.bincount(pairs.start, minlength=n).astype("float64")
    total = np.bincount(pairs.start, weights=np.asarray(pair_hit, dtype="float64"), minlength=n)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / np.where(count > 0, count, 1.0), np.nan)


def pair_counts(layout: Layout, configuration: Configuration, thresholds: np.ndarray, *,
                refractory: int) -> list[PairCounts]:
    """The layout's starts and pairs run at ``thresholds`` (one :class:`PairCounts` each): one pass of the policy over
    the cases and the pairs' controls, each start's hot days and each pseudo-episode a window (``Layout.start_windows``,
    ``Layout.pair_windows``)."""
    thresholds = np.atleast_1d(np.asarray(thresholds, dtype="float64"))
    starts = layout.start_windows()
    pseudo = layout.pair_windows()
    people = layout.has_start.copy()
    if layout.pairs is not None:
        people[layout.pairs.control] = True
    run = alarms.run_policy(layout.series, configuration.policy, configuration.m, thresholds, refractory=refractory,
                            windows=[*starts, *pseudo], people=people, totals=True)
    hit = run.first >= 0
    return [PairCounts(hits=hit[:len(starts), k], chance=chance_of(layout, hit[len(starts):, k]))
            for k in range(len(thresholds))]


@dataclasses.dataclass(frozen=True)
class Calibration:
    """One configuration calibrated on the selection data (module docstring).

    ``grid`` and ``counted`` (the false alarms on the controls' cold days at every candidate) are kept so the lenient
    budget reads its threshold off the same run (:func:`threshold_at`); the record holds neither. ``at`` holds the
    pairs' counts at the strict threshold (``at[0]``) and at the lenient one (``at[1]``).
    """

    configuration: Configuration
    budget: float
    grid: np.ndarray
    counted: np.ndarray
    cold_years: float
    index: int | None
    n_starts: int
    at: tuple[PairCounts, ...] = ()
    lenient: float | None = None
    lenient_index: int | None = None

    @property
    def reachable(self) -> bool:
        return self.index is not None

    @property
    def threshold(self) -> float | None:
        return None if self.index is None else float(self.grid[self.index])

    @property
    def lenient_threshold(self) -> float | None:
        return None if self.lenient_index is None else float(self.grid[self.lenient_index])

    @property
    def false_alarms(self) -> int | None:
        return None if self.index is None else int(self.counted[self.index])

    @property
    def rate(self) -> float | None:
        return None if self.index is None else self.false_alarms / self.cold_years

    @property
    def counts(self) -> PairCounts | None:
        """The pairs' counts at the strict threshold."""
        return self.at[0] if self.at else None

    @property
    def n_hits(self) -> int | None:
        return None if not self.at else int(self.at[0].hits.sum())

    @property
    def hit_rate(self) -> float | None:
        return None if not self.at else self.at[0].hit_rate

    @property
    def improvement(self) -> float | None:
        return None if not self.at else self.at[0].improvement

    @property
    def score(self) -> float:
        """The choice's one number (module docstring): the improvement over chance at the strict budget less
        ``rate / (2 · budget · n_paired)``; NaN when unreachable."""
        if not self.reachable or not self.at or not self.at[0].n_paired:
            return float("nan")
        return float(self.at[0].improvement - self.rate / (2.0 * self.budget * self.at[0].n_paired))

    def record(self) -> dict[str, t.Any]:
        out = {**self.configuration.record(), "label": self.configuration.label(), "reachable": self.reachable,
               "n_candidates": int(self.grid.size), "cold_person_years": float(self.cold_years),
               "n_starts": int(self.n_starts)}
        if self.reachable:
            out.update(threshold=self.threshold, candidate=int(self.index), false_alarms=self.false_alarms,
                       false_alarms_per_person_year=self.rate, **self.at[0].record(), score=self.score)
            if self.lenient is not None:
                lenient = {"budget": float(self.lenient), "threshold": self.lenient_threshold,
                           "candidate": None if self.lenient_index is None else int(self.lenient_index)}
                if self.lenient_index is not None:
                    lenient.update(false_alarms=int(self.counted[self.lenient_index]),
                                   false_alarms_per_person_year=float(self.counted[self.lenient_index]
                                                                      / self.cold_years),
                                   **self.at[1].record())
                out["lenient"] = lenient
        return out


def threshold_at(calibration: Calibration, budget: float) -> int | None:
    """The threshold of a calibrated configuration at ``budget`` (module docstring, step 2): the index of the smallest
    candidate such that it **and every larger candidate** keep the false alarms per person-year within ``budget``;
    ``None`` for none (the largest candidate itself above the budget).

    The rate need not fall steadily as the threshold rises (restarts and the quiet period), so the smallest candidate
    within the budget can sit in a dip between larger candidates above it; the rule takes the lowest threshold from
    which every higher one also keeps within the budget, so raising
    the threshold from the one chosen never breaks the budget. One pass over the grid: a suffix check, the
    candidates within the budget running unbroken to the largest. The strict and the lenient budget read it alike.

    Examples
    --------
    False alarms ``[9, 4, 1, 3, 1, 0]`` over one cold person-year, budget 2: candidate 2 dips within it, candidate 3
    does not, so the threshold is candidate 4 (the smallest within the budget would be 2).
    """
    within = np.asarray(calibration.counted) <= float(budget) * calibration.cold_years
    tail = int(np.logical_and.accumulate(within[::-1]).sum())   # the candidates within it, unbroken to the largest
    return int(within.size - tail) if tail else None


def calibrate(layout: Layout, configuration: Configuration, downstream: Downstream) -> Calibration:
    """One configuration's thresholds and pairs' counts on the selection data (module docstring, steps 1-3).

    Parameters
    ----------
    layout : Layout
        The selection data: every selection person, their cold days, their scored starts and the starts' pairs.
    configuration : Configuration
    downstream : Downstream

    Raises
    ------
    ValueError
        No control with a cold day (nothing to calibrate on), no scored start, or no start with a matched control
        (:data:`NO_PAIRS`).
    """
    grid = candidates(layout, configuration)
    calibrating = layout.controls & (layout.cold_days > 0)  # the only people the rate counts, run on the layout's rows
    cold_years = float(layout.cold_days[calibrating].sum()) / episodes.PERSON_YEAR_DAYS
    if cold_years <= 0:
        raise ValueError("the selection data hold no control's cold day: there is nothing to calibrate on")
    n_starts = len(layout.starts)
    if n_starts == 0:
        raise ValueError("the selection data hold no scored start")
    if layout.pairs is None or not len(layout.pairs):
        raise ValueError(NO_PAIRS)
    counted = np.zeros(grid.size, dtype="int64")
    if grid.size:
        run = alarms.run_policy(layout.series, configuration.policy, configuration.m, grid,
                                refractory=downstream.refractory, count_mask=layout.cold, people=calibrating,
                                totals=True)
        counted = run.counted[0]
    calibration = Calibration(configuration=configuration, budget=downstream.budget, grid=grid, counted=counted,
                              cold_years=cold_years, index=None, n_starts=n_starts, lenient=downstream.lenient)
    index = threshold_at(calibration, downstream.budget)
    if index is None:
        return calibration
    lenient = index if downstream.lenient is None else threshold_at(calibration, downstream.lenient)
    at = pair_counts(layout, configuration, grid[[index, lenient]], refractory=downstream.refractory)
    return dataclasses.replace(calibration, index=index, lenient_index=lenient, at=tuple(at))


@dataclasses.dataclass(frozen=True)
class Selection:
    """A stream round's selection score (module docstring): every configuration calibrated, the best chosen."""

    calibrations: tuple[Calibration, ...]
    chosen: Calibration
    tie_drawn: bool

    @property
    def score(self) -> float:
        return self.chosen.score

    def record(self) -> dict[str, t.Any]:
        """What the round's ``metrics.json`` entry records beside its score."""
        return {"downstream": self.chosen.record(), "tie_drawn": bool(self.tie_drawn),
                "configurations": [c.record() for c in self.calibrations],
                "unreachable": [c.configuration.label() for c in self.calibrations if not c.reachable]}


def select(layout: Layout, downstream: Downstream, *, seed: int) -> Selection:
    """Every configuration of ``downstream`` calibrated on the selection data, and the best.

    Raises
    ------
    Unreachable
        No configuration reaches the budget: the round has no selection score.
    """
    configurations = list(downstream.configurations())
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(CALIBRATION_THREADS, len(configurations)))) as pool:
        calibrations = tuple(pool.map(lambda c: calibrate(layout, c, downstream), configurations))
    reachable = [c for c in calibrations if c.reachable]
    if not reachable:
        raise Unreachable(f"no downstream configuration reaches {downstream.budget:g} false alarm(s) per person-year "
                          f"on the selection data's controls' cold days: "
                          f"{[c.configuration.label() for c in calibrations]}")
    best = max(c.score for c in reachable)
    tied = [c for c in reachable if c.score == best]
    if len(tied) == 1:
        return Selection(calibrations=calibrations, chosen=tied[0], tie_drawn=False)
    rng = bootstrap.draw_seed(seed, "novelty-downstream", tuple(c.configuration.label() for c in tied))
    return Selection(calibrations=calibrations, chosen=tied[int(rng.integers(len(tied)))], tie_drawn=True)
