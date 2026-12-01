"""A novelty experiment's choosing and recording: ``analysis.novelty`` lent to ``models``, then the readings.

``models`` imports nothing of ``analysis``, so the selection score of a stream round is lent to it as an
object, :class:`NoveltyScoring`, one an alarm grid (a rung names its grid, ``alarm_grid``; :func:`scorings` lends
each rung its grid's): its scoring configuration (``config``: the target, the level, the tracked
metrics and the hash of the grid), a round's ``metrics.json`` entry (``entry``: every
configuration of the grid calibrated on the selection data's stored scores,
``analysis.novelty.calibrate.select``), and the decision rule a kept detector decides by
(``decision_rule``).

:func:`score_and_record` then makes the overall choice across the rungs on those selection scores
(``analysis.leaderboard.overall_choice``, through :func:`overall_choice`) and the same choice within each
detector (:func:`detector_choices`; a detector is the rungs that differ only in their forecaster,
``models.novelty.experiment.detectors``), reads every rung's chosen detector on every scored subset
(``analysis.novelty.readings``: the readings, the aligned table, the curve on ``task_evaluate``, the
per-feature and per-domain readings, and the score contrast of every round), and writes the record
under ``analysis/<analysis_id>/`` with leaderboard (b) (each rung's headline metrics) and (a) (its trials).
Readings never choose: nothing here is read back by a choice.

**``task_evaluate`` is sealed**: the record reads nothing on it -- no reading, table,
leaderboard row, score contrast or printout -- until a run or a ``--rescore`` passes ``--unseal-evaluate``
(:func:`evaluate_seal`), so the models are developed and compared on the selection data and ``task_evaluate``
is looked at once, at the end. Its people are still scored by every stream round (a round scores every
``pretrain_held_out`` person, and its id is its fit): the seal is on what is read, so unsealing re-fits nothing and
moves no id. A record once unsealed stays so, and every record on the same task node names the experiments whose
``task_evaluate`` was unsealed (``unsealed_on_task``): a choice made after one of them is not blind to it.
"""

from __future__ import annotations

import dataclasses
import typing as t

import numpy as np
import pandas as pd

from riseup.models.novelty.experiment import ACROSS_DETECTORS
from riseup.preprocessing.outcomes import splits as split_rules

__all__ = [
    "NoveltyScoring",
    "ACROSS_DETECTORS",
    "CHANCE_NOTE",
    "NO_DETECTOR_CHOICE",
    "TIE_TAKEN_NOTE",
    "PSEUDO_STATEMENT",
    "POSTHOC_PARTS",
    "RETIRED_METRICS",
    "SCORED",
    "SEALED_SUBSET",
    "SEAL_NOTE",
    "UNDEFINED_NOTE",
    "RECORD_BASE_BYTES",
    "RECORD_MAIN_BYTES",
    "RECORD_STEP_NOTE",
    "DOMAIN_STEP_BYTES",
    "DOMAIN_WORKSPACE_ARRAYS",
    "REMOTE_RECORD_PROCESSES",
    "check_scoring",
    "detector_choices",
    "detector_marks",
    "detector_of",
    "detector_pairs",
    "evaluate_seal",
    "overall_choice",
    "calibration_peak_bytes",
    "domain_stepping_bytes",
    "record_peak_bytes",
    "record_processes",
    "score_and_record",
    "scorings",
    "selection_scores",
    "subsets_read",
]

#: What the record says in place of the supervised statements about chance floors and controls.
CHANCE_NOTE: str = ("chance is each scored start's matched control, watched on the dates of the case's hot days (its "
                    "pseudo-episode): the improvement over chance, the hit rate less the chance reference pair by pair, "
                    "is the primary measure (novelty_measures); no rung is a chance floor and no permutation control "
                    "is run")

#: The scored subset a record reads nothing on until the experiment is unsealed (module docstring).
SEALED_SUBSET: str = split_rules.TASK_SET_SHORT_NAMES["evaluate"]

#: What a sealed record says of it.
SEAL_NOTE: str = ("task_evaluate is sealed: nothing is read on it, so no reading, table, leaderboard row or printout "
                  "shows it, until a run or a --rescore (which fits nothing) passes --unseal-evaluate; once unsealed, "
                  "the record stays so")

#: What the record says of the pairs (the chance reference, ``analysis.novelty.layout.Pairs``).
PSEUDO_STATEMENT: str = ("the pseudo-episodes are the chance reference: each scored start's matched controls "
                         "(splits/<split>_matching.parquet, one row per member per start) are watched on the dates of the "
                         "case's hot days, with no shift, one pseudo-episode per pair; a chance hit is an alarm there by "
                         "the rule of a hit, a start's chance the mean over its controls, and the improvement over chance "
                         "the mean of hit - chance over the starts holding a control (novelty_measures). A pair whose "
                         "control is not cold on every date is left out and counted")

#: What the record says of a detector none of whose rungs competes (``choose_among`` leaves every one out).
NO_DETECTOR_CHOICE: str = ("no rung of this detector competes (choose_among leaves every one out): it has no choice, "
                           "and it enters no comparison")

#: What a detector's choice says when a tie among its rungs is settled by the overall choice (:func:`detector_choices`).
TIE_TAKEN_NOTE: str = ("a tie among this detector's rungs on the selection data, settled by the overall choice: the rung "
                       "it chose over every detector is this detector's and among its tied rungs, so the detector's "
                       "choice and the overall choice name one rung")

#: The tie stream of the replication's picks across rungs (``diagnostics.pick``'s ``what``): the overall row's and
#: each detector's, so a record with one detector writes the same pick in both rows.
REPLICATION_PICKS: str = "novelty-replication-overall"

#: What the record says of a headline metric with no value on a subset.
UNDEFINED_NOTE: str = ("a headline metric undefined on a subset (a median lead time with no hit) is in "
                       "novelty_readings with no value, and left out of results")

#: What the record says of ``novelty.record_step``: each rung's part of the record step, measured in its process.
RECORD_STEP_NOTE: str = ("each rung's part of the record step, measured inside the process that recorded it: its wall "
                         "time, and the process's peak resident memory so far (runs.peak_rss_bytes), which a process "
                         "that recorded another rung before also counts; the record step's memory is about the sum of "
                         "its processes' peaks")

#: The headline metric each reading row of leaderboard (b) carries, by ``analysis.novelty.readings`` metric name.
#: The parts of a round's ``feature_scores`` the post-hoc readings lay out at a time (``readings.posthoc``): a
#: part is one canonical shard's people, so memory holds this many shards' feature rows, whatever the cohort (at
#: cohort scale, millions of rows of the features and domains).
POSTHOC_PARTS: int = 16
#: The headline: the measures (``analysis.novelty.measures`` rows, by metric name), each at both budgets, in
#: leaderboard (b) under the same name (the false alarms the controls', the primary count).
SCORED: tuple[str, ...] = ("improvement_over_chance", "hit_rate", "hit_rate_paired", "chance_reference",
                           "chance_random", "chance_random_poisson", "false_alarms_per_person_year", "time_in_warning",
                           "within_person_ratio")
#: The metric names retired, and what replaced them: a spec naming one is refused with the new name.
RETIRED_METRICS: dict[str, str] = {"sensitivity_at_budget": "improvement_over_chance (or hit_rate)",
                                   "late_detection_share": "nothing (no alarm can follow a record: the detector is "
                                                           "dormant from it)",
                                   "false_alarm_rate": "false_alarms_per_person_year"}


def check_scoring(spec) -> None:
    """A novelty experiment's metrics and alarm grids, refused before anything is fitted.

    Every reported metric and the target are novelty metrics; every alarm grid the spec declares
    (``ExperimentSpec.declared_alarm_grids``, before a ``--rungs`` subset) has its form
    (``analysis.novelty.calibrate.parse_grid``: its blocks, their policies, a per-domain policy at *M* = 1 only, no
    configuration twice), and a per-domain accumulator sums no more domains than each rung naming its grid has
    (``analysis.novelty.alarms.check_domains``).

    Raises
    ------
    ValueError
    """
    from riseup.analysis.metrics import get_metric
    from riseup.analysis.novelty import alarms, calibrate
    from riseup.models.experiment import QUIET_PERIOD_FIELD

    for name in [spec.selection["metric"], *spec.metrics["report"]]:
        if name in RETIRED_METRICS:
            raise ValueError(f"metric {name!r} is retired from the novelty metrics: name "
                             f"{RETIRED_METRICS[name]}")
        get_metric(name, spec.task.kind)
    # Every grid the spec as written declares, those a --rungs subset leaves out included, so a spec is valid or not
    # whatever the subset keeps.
    declared = getattr(spec, "declared_alarm_grids", None)
    declared = spec.novelty["alarm_grids"] if declared is None else declared
    grids = {name: calibrate.parse_grid(name, spec.novelty["budget"], grid, refractory=spec.novelty[QUIET_PERIOD_FIELD])
             for name, grid in declared.items()}
    for rung in spec.rungs:
        for policy in grids[rung.alarm_grid].policies:
            try:
                alarms.check_domains(policy, len(rung.domains))
            except ValueError as error:
                raise ValueError(f"rung {rung.name!r} (alarm grid {rung.alarm_grid!r}): {error}") from None


def subsets_read(plan, *, sealed: bool = False) -> list[tuple[str, tuple[str, ...]]]:
    """The scored subsets a novelty experiment is read on, each with the task sets it holds: the selection data
    (``task_fit+task_select`` for a per-person detector), ``task_select`` (the set every approach can be scored
    on) and, unless ``sealed``, ``task_evaluate`` (:func:`evaluate_seal`)."""
    selection, select = tuple(plan.novelty.selection_subsets), split_rules.TASK_SET_SHORT_NAMES["select"]
    out = [(plan.novelty.selection_label, selection)]
    if selection != (select,):
        out.append((select, (select,)))
    if not sealed:
        out.append((SEALED_SUBSET, (SEALED_SUBSET,)))
    return out


def evaluate_seal(plan, analysis_id: str, record: t.Mapping[str, t.Any]) -> dict[str, t.Any]:
    """The record's ``task_evaluate`` seal (module docstring), its ``novelty.evaluate`` entry.

    ``{"sealed": True, "says": SEAL_NOTE}`` until a run passes ``--unseal-evaluate``
    (``NoveltyPlan.unseal_evaluate``), which stamps ``unsealed_at`` (UTC, to the second). A record already written
    under ``analysis_id`` and unsealed stays so, its first stamp kept, whatever a later run passes.
    ``unsealed_on_task``: the other recorded experiments on ``record``'s task node whose ``task_evaluate`` is
    unsealed, each ``{"analysis_id", "unsealed_at"}``, in id order (empty when none).
    """
    import datetime

    from riseup.analysis import leaderboard
    from riseup.analysis.io import results as results_store

    root, fs = plan.root, plan.filesystem
    node = leaderboard.record_task_node(record)
    previous, others = None, []
    for other in results_store.list_experiments(root, filesystem=fs):
        written = results_store.read_record(root, other, filesystem=fs)
        state = (written.get("novelty") or {}).get("evaluate") or {}
        if other == analysis_id:
            previous = state
        elif state.get("sealed") is False and node is not None and leaderboard.record_task_node(written) == node:
            others.append({"analysis_id": other, "unsealed_at": state.get("unsealed_at")})
    if previous is not None and previous.get("sealed") is False:
        state = {"sealed": False, "unsealed_at": previous.get("unsealed_at")}
    elif plan.novelty.unseal_evaluate:
        state = {"sealed": False,
                 "unsealed_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
    else:
        state = {"sealed": True, "says": SEAL_NOTE}
    return {**state, "unsealed_on_task": others}


class NoveltyScoring:
    """The lent scorer of the stream rounds of the rungs naming one alarm grid (module docstring).

    ``grid`` is the grid's **name** (one of the spec's ``alarm_grids``), parsed here by the one parser
    (``analysis.novelty.calibrate.parse_grid``): the record step's processes rebuild their rung's scorer from the plan
    they are handed and the rung's ``alarm_grid`` (:func:`_record_rung`), so both sides read the same recorded field
    the same way, and a name cannot name a grid the spec does not hold. ``matched`` (the selection data's pairs and
    their entry, :func:`_matched`) is read here when not given; :func:`scorings` reads it once for every grid.
    ``reads_domains``: the grid holds a per-domain accumulator (``analysis.novelty.alarms.DOMAIN_POLICIES``), so each
    round's layout also reads its ``domain.<d>`` outputs (:meth:`outputs`)."""

    def __init__(self, plan, grid: str, *, matched: tuple[t.Any, t.Any] | None = None) -> None:
        from riseup.analysis.novelty import calibrate

        spec = plan.spec
        self.plan = plan
        self.grid = str(grid)
        self.metric = str(spec.selection["metric"])
        self.downstream = calibrate.parse_grid(self.grid, spec.novelty["budget"], spec.novelty["alarm_grids"][self.grid],
                                               refractory=plan.novelty.refractory)
        self.reads_domains = any(p.per_domain for p in self.downstream.policies)
        self.subsets = tuple(plan.novelty.selection_subsets)
        units = plan.task_units.units
        chosen = units["task_set"].astype("string").isin(list(self.subsets)).fillna(False).to_numpy(dtype=bool)
        self.units = units.loc[chosen].reset_index(drop=True)
        self.known = plan.task_units.state.events["anchors"]
        # The development set's pairs (the selection target's chance reference), read once.
        self.matched, self.matched_entry = _matched(plan, list(self.subsets)) if matched is None else matched

    def downstream_record(self) -> dict[str, t.Any]:
        """What the scoring configuration's ``downstream`` hashes: the grid, the population, *R*, the subsets."""
        return {**self.downstream.record(), "selection_subsets": list(self.subsets)}

    def config(self) -> dict[str, t.Any]:
        from riseup.models import schema
        from riseup.models.io import runs

        return runs.metrics_scoring(target=self.metric, level=schema.EPISODE, tracked=self.plan.spec.metrics["report"],
                                    threshold=None, downstream=self.downstream_record())

    def outputs(self, run_id: str) -> tuple[str, ...]:
        """The scores a round's layout lays out for the downstream grid (``analysis.novelty.layout.outputs_for``): the
        daily scores, and with a domain policy the round's ``domain.<d>`` outputs, its domains as its learner records
        them (``layout.round_domains``, read only then)."""
        from riseup.analysis.novelty import layout

        domains = (layout.round_domains(self.plan.root, run_id, filesystem=self.plan.filesystem)
                   if self.reads_domains else ())
        return layout.outputs_for(self.downstream, domains)

    def layout(self, run_id: str, rows: pd.DataFrame | None = None):
        """The selection data's layout over a complete stream round (``analysis.novelty.layout.read_layout``), or
        over its rows already read (``layout.read_rows``, at least :meth:`outputs` and ``burn_in``; ``layout.from_rows``)."""
        from riseup.analysis.novelty import layout

        outputs = self.outputs(run_id)
        if rows is not None:
            lay = layout.from_rows(rows, self.units, self.known, outputs=outputs)
        else:
            lay = layout.read_layout(self.plan.root, run_id, self.units, self.known, outputs=outputs,
                                     filesystem=self.plan.filesystem)
        return lay if self.matched is None else lay.with_pairs(self.matched, self.units)

    def entry(self, run_id: str) -> dict[str, t.Any]:
        """A stream round's ``metrics.json`` entry (``runs.write_metrics``'s payload): its score in one number and
        every configuration calibrated (``downstream``); ``failed`` when none reaches the budget."""
        from riseup.analysis.novelty import calibrate
        from riseup.models import schema

        lay = self.layout(run_id)
        controls = int((lay.controls & (lay.cold_days > 0)).sum())
        payload: dict[str, t.Any] = {
            "scoring": self.config(), "part": "+".join(self.subsets), "level": schema.EPISODE,
            "n": {"scoring_keys": int(len(lay.starts)),
                  "per_class": {schema.STATE_HOT: int(len(lay.starts)), schema.STATE_COLD: controls}},
            "threshold": None}
        if lay.pairs is None or not len(lay.pairs):
            why = self.matched_entry.get("why") if isinstance(self.matched_entry, dict) else None
            return {**payload, "target": {"name": self.metric, "value": None}, "metrics": {}, "status": "failed",
                    "reason": calibrate.NO_PAIRS + (f" ({why})" if why else "")}
        try:
            selection = calibrate.select(lay, self.downstream, seed=int(self.plan.spec.seed))
        except calibrate.Unreachable as error:
            return {**payload, "target": {"name": self.metric, "value": None}, "metrics": {}, "status": "failed",
                    "reason": str(error)}
        chosen = selection.chosen
        return {**payload, "target": {"name": self.metric, "value": float(chosen.score)},
                "metrics": {"false_alarms_per_person_year": float(chosen.rate), "hit_rate": float(chosen.hit_rate),
                            "improvement_over_chance": float(chosen.improvement)},
                "status": "ok", "reason": None, "downstream": selection.record()}

    def decision_rule(self, entry: t.Mapping[str, t.Any]) -> dict[str, t.Any]:
        """The kept detector's rule (``models.kept.ALARM_RULE``) from its round's entry."""
        from riseup.analysis.novelty.calibrate import POPULATION
        from riseup.models import kept

        chosen = entry["downstream"]["downstream"]
        return {"rule": kept.ALARM_RULE, "policy": dict(chosen["alarm_policy"]), "top_m": int(chosen["top_m"]),
                "threshold": float(chosen["threshold"]), "refractory_days": int(self.downstream.refractory),
                "budget": float(self.downstream.budget), "calibrated_on": list(self.subsets), "population": POPULATION}
        # ``budget`` is the strict budget, at which the threshold above was set (the lenient one's is read off the
        # same calibration by the record, ``readings.Detector``).


def scorings(plan) -> dict[str, NoveltyScoring]:
    """Each rung's scorer, by rung name: one :class:`NoveltyScoring` an alarm grid, shared by the rungs naming it,
    the selection data's pairs read once for them all."""
    matched = _matched(plan, list(plan.novelty.selection_subsets))
    by_grid: dict[str, NoveltyScoring] = {}
    for rung in plan.spec.rungs:
        if rung.alarm_grid not in by_grid:
            by_grid[rung.alarm_grid] = NoveltyScoring(plan, rung.alarm_grid, matched=matched)
    return {rung.name: by_grid[rung.alarm_grid] for rung in plan.spec.rungs}


def selection_scores(plan, outcome, lent: t.Mapping[str, NoveltyScoring] | None = None) -> list[dict[str, t.Any]]:
    """Each rung's selection score (``analysis.leaderboard.selection_scores``' rows), read under **its own** scorer's
    configuration (its alarm grid's, ``lent`` by rung name; :func:`scorings` when ``None``), in the record's rung
    order: what the overall choice and the choice within each detector read."""
    from riseup.analysis import leaderboard

    lent = scorings(plan) if lent is None else lent
    out: list[dict[str, t.Any]] = []
    for rung_name, entries in outcome.record["runs"].items():
        out += leaderboard.selection_scores({rung_name: entries}, root=plan.root, scoring=lent[rung_name].config(),
                                            inner_cv=False, filesystem=plan.filesystem)
    return out


def overall_choice(plan, outcome, *, rungs: t.Mapping[str, t.Mapping[str, t.Any]] | None = None,
                   scorings: t.Mapping[str, NoveltyScoring] | None = None,
                   scores: t.Sequence[t.Mapping[str, t.Any]] | None = None) -> dict[str, t.Any]:
    """A novelty experiment's overall choice among ``rungs`` (``pipeline.choice_rungs`` of the spec when ``None``):
    ``analysis.leaderboard.overall_choice`` on each stream round's selection score through its rung's alarm grid
    (:func:`selection_scores`), the greater the better, a tie drawn with the
    experiment's seed by ``models.search.choose``. The one rule of ``experiments.pipeline.overall_choice`` for a
    novelty experiment and of :func:`detector_choices`. ``scores`` is read here when not given, through ``scorings``
    (built when not given); the target is the spec's ``selection.metric``, so a caller passing ``scores`` needs no
    scorer."""
    from riseup.analysis import leaderboard
    from riseup.experiments import pipeline
    from riseup.models import search

    spec = plan.spec
    if scores is None:
        scores = selection_scores(plan, outcome, scorings)
    target = {"name": str(spec.selection["metric"]), "level": spec.selection["level"], "greater_is_better": True}
    return leaderboard.overall_choice(scores, rungs=pipeline.choice_rungs(spec) if rungs is None else rungs,
                                      target=target, protocol=spec.protocol, seed=int(spec.seed), draw=search.choose,
                                      selection_data=plan.novelty.selection_label)


def detector_choices(plan, outcome, *, scorings: t.Mapping[str, NoveltyScoring] | None = None,
                     scores: t.Sequence[t.Mapping[str, t.Any]] | None = None,
                     overall: t.Mapping[str, t.Any] | None = None) -> dict[str, dict[str, t.Any]]:
    """The choice within each of the experiment's detectors (``models.novelty.experiment.detectors``: the
    forecaster is chosen within each detector), the record's
    ``novelty.detector_choices``.

    Each detector's entry is its ``Detector.record()`` (its kind, switch, domains, rungs and alarm grid) with
    ``choice``, the
    overall choice (:func:`overall_choice`) among its own rungs, ``competes`` as ``pipeline.choice_rungs`` sets it
    (``choose_among`` applied), so ``choice`` has the schema of the record's ``overall_choice``, and ``says``. A
    detector none of whose rungs competes has ``choice`` ``None`` and says so (:data:`NO_DETECTOR_CHOICE`). The
    record's ``overall_choice`` stays the choice over every competing rung; these choices read the same selection
    scores and nothing else.

    **A tie.** A detector's tie is drawn with the experiment's seed among its own tied rungs, and the overall choice's
    among every tied rung, so the two draws may part. Where the overall choice's rung (``overall``, the record's, or
    :func:`overall_choice` over every competing rung when ``None``) is this detector's and among its tied best rungs,
    the detector takes it (its ``chosen`` and its round's, saying :data:`TIE_TAKEN_NOTE`), so the detector's choice
    (leaderboard (b)'s marks, the comparisons' pairs) and the overall choice (what the readers of the record show
    first) name one rung; otherwise its own draw stands.
    """
    from riseup.experiments import pipeline
    from riseup.models.novelty import experiment as novelty_experiment

    if scores is None:
        scores = selection_scores(plan, outcome, scorings)
    rungs = pipeline.choice_rungs(plan.spec)
    if overall is None:
        overall = overall_choice(plan, outcome, scores=scores)
    taken = overall["chosen"]
    out: dict[str, dict[str, t.Any]] = {}
    for name, detector in novelty_experiment.detectors(plan.spec).items():
        mine = {base: rungs[base] for base in detector.rungs}
        if not any(info["competes"] for info in mine.values()):
            out[name] = {**detector.record(), "choice": None, "says": [NO_DETECTOR_CHOICE]}
            continue
        choice = overall_choice(plan, outcome, rungs=mine, scores=scores)
        choice["says"] = [CHANCE_NOTE]
        drawn = choice["chosen"]
        if taken is not None and taken != drawn and taken in mine and taken in choice["tied"]:
            choice["chosen"] = taken
            choice["per_round"] = [dict(r, chosen=taken) if r["chosen"] == drawn and taken in r["tied"] else r
                                   for r in choice["per_round"]]
            choice["says"].append(TIE_TAKEN_NOTE)
        out[name] = {**detector.record(), "choice": choice, "says": []}
    return out


def detector_marks(choices: t.Mapping[str, t.Mapping[str, t.Any]], rungs: t.Mapping[str, t.Mapping[str, t.Any]], *,
                   protocol: str) -> dict[str, tuple[str, str]]:
    """Each rung's ``(role, choice)`` in leaderboard (b) (``analysis.leaderboard.marks``), read **within its
    detector** (:func:`detector_choices`): the detector's chosen rung ``chosen``, its other competing rungs
    ``not_chosen``, a detector with no competing rung ``not_competing`` throughout. ``rungs`` is
    ``pipeline.choice_rungs``' mapping."""
    from riseup.analysis import leaderboard

    out: dict[str, tuple[str, str]] = {}
    for entry in choices.values():
        mine = {base: rungs[base] for base in entry["rungs"]}
        if entry["choice"] is None:
            out.update({base: (str(info["role"]), "not_competing") for base, info in mine.items()})
        else:
            out.update(leaderboard.marks(entry["choice"], mine, protocol=protocol))
    return out


def detector_pairs(choices: t.Mapping[str, t.Mapping[str, t.Any]]) -> list[tuple[str, str]]:
    """The rungs the comparisons pair (``analysis.novelty.measures.compare``):
    each detector's chosen rung (:func:`detector_choices`), every pair once, ``first`` the earlier detector's in the
    spec's order. A detector that chose nothing enters no pair, and two forecasters of one detector are never
    paired, so no reading chooses among them."""
    names = [entry["choice"]["chosen"] for entry in choices.values()
             if entry["choice"] is not None and entry["choice"]["chosen"] is not None]
    return [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]


def detector_of(scoring: NoveltyScoring, run_id: str, entry: t.Mapping[str, t.Any], rows: pd.DataFrame | None = None):
    """The chosen detector of a stream round (``analysis.novelty.readings.Detector``): its configuration recalibrated
    on the selection data, so the grid and the secondary budgets' thresholds are read off the same run; from the
    round's ``scores`` rows when they are already read (:func:`_round_rows`)."""
    from riseup.analysis.novelty import alarms, calibrate, readings

    chosen = entry["downstream"]["downstream"]
    configuration = calibrate.Configuration(m=int(chosen["top_m"]), policy=alarms.parse_policy(chosen["alarm_policy"]))
    calibration = calibrate.calibrate(scoring.layout(run_id, rows), configuration, scoring.downstream)
    if calibration.threshold != float(chosen["threshold"]):
        raise ValueError(f"round {run_id}: its configuration {configuration.label()} recalibrates to "
                         f"{calibration.threshold}, and its metrics.json says {chosen['threshold']}")
    selection = calibrate.Selection(calibrations=(calibration,), chosen=calibration, tie_drawn=False)
    return readings.detector(selection, scoring.downstream)


def _reading_name(entry: t.Mapping[str, t.Any], task) -> str:
    """A ``readings`` entry's name, its rows' ``reading``: the labelling, and the hot states of a selection after it."""
    return entry["labelling"] + ("" if entry.get("classes") is None
                                 else ":" + ",".join(entry["classes"][task.positive_class]))


def _reading_inputs(plan) -> dict[str, tuple[pd.DataFrame, pd.DataFrame | None]]:
    """Each ``readings`` entry's starts and known events (``tasks.support.reading_starts``), by its name."""
    from riseup.models.tasks import support

    out = {}
    for entry in plan.spec.novelty.get("readings") or []:
        out[_reading_name(entry, plan.spec.task)] = support.reading_starts(
            plan.root, plan.task_units, entry["labelling"], classes=entry.get("classes"), filesystem=plan.filesystem)
    return out


def _reading_cold(plan) -> dict[str, pd.DataFrame]:
    """The cold units of each ``readings`` entry with a label file of its own (a labelling other than the task's,
    such as another hot window's), by its name: the task's units
    built under that file (``tasks.support.build_task`` on the task spec with its labelling, and that labelling's
    place in ``cold_in``, replaced by the reading's, the reading's classes where it names them), their cold rows.
    Its pairs' controls are checked cold, and its false alarms counted, on these days (:func:`_record_rung`), so a
    control in that file's population and not in the task's keeps its pair. A selection of the task's own file has
    none: its cold days are the task's.

    Raises
    ------
    ValueError
        A reading whose file cannot be built as the task's units are (``tasks.support.NotSupported``), named.
    """
    import warnings

    from riseup.models import schema as models_schema
    from riseup.models.tasks import support

    task = plan.spec.task
    out = {}
    for entry in plan.spec.novelty.get("readings") or []:
        labelling = entry["labelling"]
        if labelling == task.labelling:
            continue
        classes = task.classes if entry.get("classes") is None else tuple(
            (name, tuple(sorted(entry["classes"][name]))) for name, _ in task.classes)
        cold_in = tuple(labelling if n == task.labelling else n for n in (task.cold_in or (task.labelling,)))
        reading_task = dataclasses.replace(task, labelling=labelling, classes=classes, cold_in=cold_in)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")      # a declared hot state the file lacks: its starts say so already
                units = support.build_task(plan.root, reading_task, filesystem=plan.filesystem).units
        except support.NotSupported as error:
            raise ValueError(f"reading {labelling!r}: its own cold days cannot be built from its label file: "
                             f"{error}") from error
        cold = units.loc[(units["kind"].astype(str) == models_schema.STATE_COLD).to_numpy(dtype=bool)]
        out[_reading_name(entry, task)] = cold.reset_index(drop=True)
    return out


def _reading_layout(rows: pd.DataFrame, subsets: t.Sequence[str], starts: pd.DataFrame, known: pd.DataFrame | None,
                    cold: pd.DataFrame, *, outputs: t.Sequence[str]):
    """A reading's own layout on ``subsets`` (:func:`_reading_cold`): its file's cold units and its starts in
    them, laid over a round's rows already read (:func:`_round_rows`), the people those units and starts name; its
    controls the people its units mark representative. Returns the layout and the cold units it was laid from, the
    units its pairs are placed against (``Layout.with_pairs``). No flags: the measures read none."""
    from riseup.analysis.novelty import layout

    def inside(frame: pd.DataFrame) -> np.ndarray:
        return frame["task_set"].astype("string").isin(list(subsets)).fillna(False).to_numpy(dtype=bool)

    cold = cold.loc[inside(cold)].reset_index(drop=True)
    starts = starts.loc[inside(starts)].reset_index(drop=True)
    people = sorted(set(cold["participant_id"].astype(str)) | set(starts["participant_id"].astype(str)))
    lay = layout.from_rows(rows, cold, known, outputs=outputs, people=people)
    return lay.with_starts(starts, known), cold


def _matched(plan, wanted: t.Sequence[str], *, labelling: str | None = None, starts: pd.DataFrame | None = None):
    """The matched sets of a labelling (the task's when ``None``) matched to its starts in the subsets ``wanted``
    (``analysis.novelty.profiles.match_episodes``: a set whose case or a control lies outside them is left out, so a
    sealed ``task_evaluate``'s sets are never read), and the record's entry saying what was read. ``None`` with the
    reason in the entry where the split has no matched sets, the sets cannot be read, or none is of these starts: the
    pairs are then not placed (no chance reference), and nothing else changes.

    ``starts``: the labelling's hot units (``participant_id``, ``start``, ``end``, ``anchor``, ``label_state``,
    ``task_set``); the task's own when ``None``.
    """
    from riseup.analysis.novelty import profiles
    from riseup.models import schema as models_schema
    from riseup.preprocessing.outcomes import split_files

    spec = plan.spec
    labelling = spec.task.labelling if labelling is None else labelling
    wanted = sorted(set(wanted))
    entry: dict[str, t.Any] = {"labelling": labelling, "says": PSEUDO_STATEMENT, "subsets": wanted}
    try:
        frozen = split_files.read_frozen_split(plan.root, spec.task.split, filesystem=plan.filesystem)
        sets = split_files.read_matched_sets(frozen, plan.root, filesystem=plan.filesystem)
    except (FileNotFoundError, ValueError) as error:
        return None, {**entry, "read": False, "why": str(error)}
    if starts is None:
        units = plan.task_units.units
        hot = (units["kind"].astype(str) == models_schema.STATE_HOT).to_numpy(dtype=bool)
        starts = units.loc[hot, ["participant_id", "start", "end", "anchor", "label_state", "task_set"]]
    inside = starts["task_set"].astype("string").isin(wanted).fillna(False).to_numpy(dtype=bool)
    starts = starts.loc[inside].reset_index(drop=True)
    people = plan.task_units.state.people_frame
    by_id = people.set_index(people["participant_id"].astype(str))
    hot_pre, hot_post = (int(v) for v in plan.task_units.state.hot_window)
    if labelling != spec.task.labelling and "hot_pre" in starts.columns and len(starts):
        hot_pre, hot_post = int(starts["hot_pre"].iloc[0]), int(starts["hot_post"].iloc[0])
    try:
        matched = profiles.match_episodes(starts, sets, labelling=labelling, subsets=by_id["task_set"],
                                          selection=wanted, hot_pre=hot_pre, hot_post=hot_post)
    except ValueError as error:
        return None, {**entry, "read": False, "why": str(error)}
    counts = {row["statistic"]: int(row["value"]) for _, row in profiles.summary(matched).iterrows()}
    refused = {str(r["reason"]): int(r["n_sets"]) for _, r in matched.refused.iterrows()}
    if not (matched.members["rank"] > 0).any():
        return None, {**entry, "read": False, "counts": counts, "refused": refused,
                      "why": f"no matched set of {labelling!r} with a control in the subsets read"}
    return matched, {**entry, "read": True, "counts": counts, "refused": refused,
                     "matching_hash": (frozen.record or {}).get(split_files.MATCHING_RECORD_KEY)}


def _population(plan) -> tuple[float, int] | None:
    """The study population's cold person-years *C* and scored starts *S* for the burden:
    over every person of the task's label file (the pool included), its cold states' days over 365.25 and its starts,
    a person's hot spans within one hot window of the first counted as one start (a start's runs of hot days lie in
    ``[s − H, s − 1]``, and two starts are further apart). ``None`` where the label file cannot be read."""
    from riseup.models import schema as models_schema
    from riseup.preprocessing.outcomes import labels

    spec = plan.spec
    try:
        read = labels.read_labelling(plan.root, spec.task.labelling, filesystem=plan.filesystem)
    except (FileNotFoundError, ValueError):
        return None
    rows = read.rows
    state = rows["label_state"].astype(str)
    classes = dict(spec.task.classes)
    cold = rows.loc[state.isin(set(classes[spec.task.cold_class])).to_numpy(dtype=bool)]
    days = float(((cold["label_end"] - cold["label_start"]).dt.days + 1).sum())
    hot = rows.loc[state.isin(set(classes[spec.task.positive_class])).to_numpy(dtype=bool)]
    hot = hot.assign(_pid=hot["participant_id"].astype(str)).sort_values(["_pid", "label_start"], kind="stable")
    hot_pre = int(plan.task_units.state.hot_window[0])
    starts, current, first = 0, None, None
    for pid, begin in zip(hot["_pid"], hot["label_start"]):
        if pid != current or (begin - first).days >= hot_pre:
            starts, current, first = starts + 1, pid, begin
    return days / models_schema.PERSON_YEAR_DAYS, starts


def _reading_pairs(plan, readings_in, wanted: t.Sequence[str]) -> dict[str, tuple[t.Any, bool, dict]]:
    """Each ``readings`` entry's pairs: ``(matched, own, entry)``, ``matched`` its labelling's matched sets matched
    to its starts where the split holds sets of that labelling (``own`` true: their controls are the reading's),
    else the task's labelling's sets (a selection of the primary's starts: ``own`` false, the controls
    the primary's), ``None`` where neither pairs a start."""
    out = {}
    for name, (starts, _) in readings_in.items():
        labelling = name.split(":")[0]
        matched, entry = _matched(plan, wanted, labelling=labelling, starts=starts)
        own = matched is not None
        if matched is None:
            matched, entry = _matched(plan, wanted, starts=starts)
        out[name] = (matched, own, entry)
    return out


def _other_events(plan) -> tuple[pd.DataFrame | None, dict[str, t.Any]]:
    """The task labelling's other-events table (``outcomes.other_events``, ``<labelling>__other_events``) for the
    alarms around other events, and the record's entry; ``None`` with the reason where it is not on the root.

    The entry names the version read (``version``, ``outcomes.other_events.other_events_version``) and the settings'
    fingerprint its catalogue entry records (``outcomes.other_events.SETTINGS_KEY``; ``None`` where it records none).
    A split is drawn from no such table, so a split's record need not hold either, and the table may be rewritten
    after a freeze (a kind of event gaining its source, a setting changed): this record keeps the version and the
    settings its readings rest on."""
    from riseup.preprocessing.outcomes import labels, other_events

    name = f"{plan.spec.task.labelling}{labels.OTHER_EVENTS_SUFFIX}"
    try:
        table = other_events.read_other_events(plan.root, name, windows=None, filesystem=plan.filesystem)
    except (FileNotFoundError, ValueError) as error:
        return None, {"name": name, "read": False, "why": str(error)}
    return table.rows, {"name": name, "read": True, "version": table.version,
                        other_events.SETTINGS_KEY: table.settings}


def _reading_settings(plan, names: t.Iterable[str]) -> dict[str, str]:
    """The settings' fingerprint (``outcomes.other_events.SETTINGS_KEY``) each reading's labelling's catalogue entry
    records, by reading name, for the readings whose entry records one (the event-free labelling's, built from the
    other-events tables): carried into the record's ``reading_pairs``, never compared."""
    from riseup.preprocessing.outcomes import labels, other_events

    files = (labels.read_catalogue(plan.root, filesystem=plan.filesystem) or {}).get("files") or {}
    out = {}
    for name in names:
        settings = (files.get(f"{name.split(':')[0]}.parquet") or {}).get(other_events.SETTINGS_KEY)
        if settings is not None:
            out[name] = settings
    return out


def _people_read(plan, subsets_in: list[tuple[str, tuple[str, ...]]], readings_in,
                 reading_cold: t.Mapping[str, pd.DataFrame] | None = None) -> list[str]:
    """Every person the record reads on some subset of ``subsets_in``: the subsets' units' people (the pairs' controls
    among them: a control is in their case's set), their readings' start holders and the people of the readings' own
    cold units (:func:`_reading_cold`), sorted. A sealed ``task_evaluate`` is in no subset read, so none of its
    people is read at all."""
    wanted = sorted({s for _, subsets in subsets_in for s in subsets})
    units = plan.task_units.units
    keep = units["task_set"].astype("string").isin(wanted).fillna(False).to_numpy(dtype=bool)
    people = set(units.loc[keep, "participant_id"].astype(str))
    for frame in [*(s for s, _ in readings_in.values()), *(reading_cold or {}).values()]:
        mine = frame["task_set"].astype("string").isin(wanted).fillna(False).to_numpy(dtype=bool)
        people |= set(frame.loc[mine, "participant_id"].astype(str))
    return sorted(people)


def _round_rows(plan, round_id: str, people: t.Sequence[str], outputs: t.Sequence[str]) -> pd.DataFrame:
    """A complete stream round's rows the record's layouts read -- ``outputs`` (``NoveltyScoring.outputs``: the daily
    scores, and with a per-domain accumulator the round's ``domain.<d>`` scores), the flags and ``burn_in`` -- for
    ``people`` only (:func:`_people_read`: the subsets read), read once (``analysis.novelty.layout.read_rows``): each
    subset's layout is built from them (``layout.from_rows``)."""
    from riseup.analysis.novelty import layout

    return layout.read_rows(plan.root, round_id, outputs=[*outputs, *layout.FLAG_OUTPUTS, "burn_in"],
                            people=list(people), filesystem=plan.filesystem)


def _subset_layout(plan, run_id: str, subsets: tuple[str, ...], readings_in, *, flags: bool, rows: pd.DataFrame,
                   outputs: t.Sequence[str], matched=None):
    """The layout of the people of ``subsets`` (their units and their readings' start holders) over a round's rows
    already read (:func:`_round_rows`), laying out ``outputs`` (``NoveltyScoring.outputs``) and, with ``flags``, the
    ``frozen`` and ``joined`` flags, its starts' pairs placed where ``matched`` (:func:`_matched`) is given; and each
    reading's starts placed on it."""
    from riseup.analysis.novelty import layout

    units = plan.task_units.units
    chosen = units["task_set"].astype("string").isin(list(subsets)).fillna(False).to_numpy(dtype=bool)
    mine = units.loc[chosen].reset_index(drop=True)
    people = set(mine["participant_id"].astype(str))
    starts_of = {}
    for name, (starts, known) in readings_in.items():
        keep = starts["task_set"].astype("string").isin(list(subsets)).fillna(False).to_numpy(dtype=bool)
        starts_of[name] = (starts.loc[keep].reset_index(drop=True), known)
        people |= set(starts_of[name][0]["participant_id"].astype(str))
    lay = layout.from_rows(rows, mine, plan.task_units.state.events["anchors"], outputs=outputs,
                           flags=layout.FLAG_OUTPUTS if flags else (), people=sorted(people))
    if matched is not None:
        lay = lay.with_pairs(matched, mine)
    placed = {name: lay.with_starts(starts, known) for name, (starts, known) in starts_of.items()}
    return lay, placed


def _paired(lay, reading_pairs, name: str, units: pd.DataFrame):
    """A reading's layout with its pairs placed (:func:`_reading_pairs`) against ``units``' cold spans, and, where the
    sets are its own, its controls the pairs' controls; as given where it has no pairs."""
    matched, own, _ = (reading_pairs or {}).get(name, (None, False, None))
    if matched is None:
        return lay
    lay = lay.with_pairs(matched, units)
    if own:
        mask = np.zeros(lay.n_people, dtype=bool)
        mask[lay.pairs.control] = True
        lay = dataclasses.replace(lay, controls=mask)
    return lay


def _headline(table: pd.DataFrame) -> pd.DataFrame:
    """The headline's rows of the measures (:data:`SCORED`), each over the whole set (``stratum`` null) and at a
    budget: the controls' false alarms (the primary count), and the starts' and pairs' measures."""
    metric = table["metric"].astype(str)
    whole = table["stratum"].isna() & table["budget"].notna() & table["lead_days"].isna()
    population = table["population"].astype("string")
    alarms_ = metric.isin(["false_alarms_per_person_year", "time_in_warning"]) & (population == "controls").fillna(False)
    starts = metric.isin([m for m in SCORED if m not in ("false_alarms_per_person_year", "time_in_warning")])
    return table.loc[(whole & (alarms_ | starts)).to_numpy(dtype=bool)]


def _results_rows(table: pd.DataFrame, *, rung: str, mark: tuple[str, str], lay, n_cold_people: int,
                  budget: float) -> list[dict]:
    """Leaderboard (b)'s rows of one rung on one subset (:func:`_headline`), each reading its own ``analysis``: the
    strict budget's under ``stratum`` ``all``, the lenient's under ``budget=<b>``. Counts: the subset's people, its
    cases and its controls with a cold day."""
    rows = []
    holders = int(lay.has_start.sum())
    for _, row in _headline(table).iterrows():
        if pd.isna(row["value"]):
            continue  # undefined on the subset (no pair: no chance reference): in novelty_measures, left out of (b)
        stratum = "all" if float(row["budget"]) == float(budget) else f"budget={float(row['budget']):g}"
        rows.append({"analysis_id": "pending", "rung": rung, "role": mark[0], "choice": mark[1], "fold": "0",
                     "task_set": str(row["task_set"]), "stratum": stratum, "analysis": str(row["reading"]),
                     "metric": str(row["metric"]), "value": float(row["value"]), "ci_low": float(row["ci_low"]),
                     "ci_high": float(row["ci_high"]), "n_participants": int(lay.n_people),
                     "n_positive": holders, "n_negative": int(n_cold_people)})
    return rows


def _collected(frames: t.Iterable[pd.DataFrame]) -> t.Iterator[pd.DataFrame]:
    """Each frame of ``frames``, a full garbage collection before the next is read: a frame a pandas reference cycle
    holds is let go at once, not at the interpreter's next full collection, so memory holds a block or two of a
    round's ``feature_scores``, never every block read (measured: 2 GiB held after four blocks without it)."""
    import gc

    for frame in frames:
        yield frame
        frame = None
        gc.collect()


def _round_setting(plan, round_id: str) -> dict[str, t.Any]:
    """A stream round's resolved scorer setting: its manifest's model (the key, the window, the gate, ...)."""
    from riseup.models.io import runs

    manifest = runs.read_manifest(runs.run_dir(plan.root, round_id), filesystem=plan.filesystem) or {}
    return dict((manifest.get("spec") or {}).get("model") or {})


def _record_rung(plan, rung_name: str, entry: t.Mapping[str, t.Any], mark: tuple[str, str], readings_in,
                 subsets_in: list[tuple[str, tuple[str, ...]]], matched_in=None,
                 population: tuple[float, int] | None = None, reading_pairs=None,
                 events_in: pd.DataFrame | None = None,
                 reading_cold: t.Mapping[str, pd.DataFrame] | None = None) -> dict[str, t.Any]:
    """One rung's part of the record (:func:`score_and_record`): its chosen detector, its readings, aligned table,
    curve and post-hoc readings on every subset of ``subsets_in`` (:func:`subsets_read`, the seal applied), its rows
    of leaderboard (b), and for each of its stream rounds the score contrast and the diagnostics
    (``analysis.novelty.diagnostics``: the contrasts, aligned outputs and calendar of every daily score on every
    round and of every feature and domain score on the rounds sharing the chosen round's gate, one a window; every
    round's own detector read; the null maximum's draws; the replication's choice on ``task_fit``). Reads only that
    rung's rounds, so the rungs are recorded in parallel processes.

    Memory holds one round's ``scores`` rows (of the people read only, :func:`_people_read`), one subset's layout
    (one host's for the diagnostics; a reading with a label file of its own, :func:`_reading_cold`, is read on a
    layout of its own, built after the subset's is let go) and one block of ``feature_scores`` parts at a time; the
    replication's ``task_fit`` calibration runs after the host is let go.
    """
    import json
    import time

    from riseup.analysis.io import results as results_store
    from riseup.analysis.novelty import diagnostics, layout, measures, readings
    from riseup.models.io import runs
    from riseup.models.novelty import experiment as novelty_experiment
    from riseup.models.novelty import scorer

    started = time.perf_counter()
    spec = plan.spec
    rung = next(r for r in spec.rungs if r.name == rung_name)
    scoring = NoveltyScoring(plan, rung.alarm_grid)  # rebuilt in this process from the plan and the rung's grid
    boot = {"bootstrap_n": int(spec.bootstrap["n"]), "seed": int(spec.bootstrap["seed"]), "alpha": 0.05}
    tables: dict[str, list[pd.DataFrame]] = {name: [] for name in results_store.NOVELTY_TABLES}
    contrasts_of: dict[str, list[dict[str, t.Any]]] = {}
    diagnosed: dict[str, dict[str, list[dict[str, t.Any]]]] = {}
    null_observed: dict[str, np.ndarray] = {}
    null_draws: dict[str, np.ndarray] = {}
    candidates: list[dict[str, t.Any]] = []
    results_rows: list[dict] = []
    measured: dict[str, t.Any] = {}
    run_id = entry["run_id"]
    people = _people_read(plan, subsets_in, readings_in, reading_cold)  # a sealed task_evaluate's are never read
    metrics = runs.read_metrics(runs.run_dir(plan.root, run_id), scoring=scoring.config(), filesystem=plan.filesystem)
    outputs_of = {run_id: scoring.outputs(run_id)}  # with a per-domain accumulator, the round's domain scores too
    rows = _round_rows(plan, run_id, people, outputs_of[run_id])  # read once: its detector, readings, contrasts
    det = detector_of(scoring, run_id, metrics, rows)
    detector = {"round": run_id, **det.record(),
                "budgets": {f"{k:g}": v for k, v in det.thresholds().items()}}
    # The rung's own features (``stream_inputs``: a variant rung's extra features included), every feature's and
    # domain's score, never an ensemble member's.
    features = list(novelty_experiment.stream_inputs(rung, spec)[0]["features"])
    sides = novelty_experiment.rung_direction(rung, spec)
    wanted = [scorer.feature_output(f) for f in features] + [scorer.domain_output(d) for d, _ in rung.domains]
    directions = {scorer.feature_output(f): sides.get(f, diagnostics.TWO_SIDED) for f in features}
    shape = {}
    for label, subsets in subsets_in:
        lay, placed = _subset_layout(plan, run_id, subsets, readings_in, flags=True, rows=rows,
                                     outputs=outputs_of[run_id], matched=matched_in)
        shape.setdefault(label, {"people": int(lay.n_people), "days": int(lay.series.n_days), "rows": len(rows)})
        found = measures.read(lay, det, subset=label, population=population, **boot)
        tables["measures"].append(found.rows.assign(rung=rung_name))
        measured[label] = found
        # Each sensitivity labelling re-read at the chosen detector's two thresholds: its starts, its
        # pairs, and its controls where it has sets of its own, the primary's otherwise. A selection of
        # the task's own file is read here, on the task's cold days; a labelling with a file of its own below, on its.
        units_here = plan.task_units.units
        units_here = units_here.loc[units_here["task_set"].astype("string").isin(list(subsets)).fillna(False)
                                    .to_numpy(dtype=bool)]
        for name, reading_lay in placed.items():
            if name in (reading_cold or {}):
                continue
            tables["measures"].append(measures.read(_paired(reading_lay, reading_pairs, name, units_here), det,
                                                    subset=label, reading=name, **boot).rows.assign(rung=rung_name))
        if events_in is not None:
            tables["measures"].append(measures.around_events(lay, det, events_in, subset=label, **boot)
                                      .assign(rung=rung_name))
        # The development diagnostics: out of the headline and leaderboard (b).
        table = readings.read(lay, det, subset=label, readings={n: p.starts for n, p in placed.items()},
                              reset_after_days=int(spec.task.unit.reset_after_days), **boot)
        tables["readings"].append(table.assign(rung=rung_name))
        tables["aligned"].append(readings.aligned(lay, det, subset=label, **boot).assign(rung=rung_name))
        tables["curve"].append(measures.curve(lay, det, subset=label).assign(rung=rung_name))
        # Narrowed as each part is read, and laid out a few parts' people at a time.
        feature_rows = _collected(runs.iter_round_scores(plan.root, run_id, "feature_scores", outputs=wanted,
                                                         participants=list(lay.people), parts_per_frame=POSTHOC_PARTS,
                                                         filesystem=plan.filesystem))
        tables["posthoc"].append(readings.posthoc(feature_rows, lay, direction=sides, subset=label,
                                                  **boot).assign(rung=rung_name))
        n_cold = int((lay.controls & (lay.cold_days > 0)).sum())
        results_rows += _results_rows(found.rows, rung=rung_name, mark=mark, lay=lay, n_cold_people=n_cold,
                                      budget=det.budget)
        del lay, placed, table, feature_rows  # one subset's layout at a time
        # Each labelling with a label file of its own, on its own layout (its file's cold days: the pairs' controls
        # checked cold on them, the false alarms counted on them), one at a time once the subset's is let go.
        for name, cold in (reading_cold or {}).items():
            starts, known = readings_in[name]
            own_lay, own_cold = _reading_layout(rows, subsets, starts, known, cold, outputs=outputs_of[run_id])
            tables["measures"].append(measures.read(_paired(own_lay, reading_pairs, name, own_cold), det,
                                                    subset=label, reading=name, **boot).rows.assign(rung=rung_name))
            del own_lay, own_cold
    # Every round, the chosen one first so its rows are let go before another round is read; recorded in the
    # rung's round order.
    stream = list(entry["rounds"].get("stream") or [])
    chosen_gate = _round_setting(plan, run_id).get("gate")
    host_list = diagnostics.hosts(subsets_in)
    selection = plan.novelty.selection_label
    fit, select = split_rules.TASK_SET_SHORT_NAMES["fit"], split_rules.TASK_SET_SHORT_NAMES["select"]
    replicate = tuple(plan.novelty.selection_subsets) == (fit, select)
    for round_id in sorted(stream, key=lambda r: r != run_id):
        outputs = outputs_of[round_id] if round_id == run_id else scoring.outputs(round_id)
        round_rows = rows if round_id == run_id else _round_rows(plan, round_id, people, outputs)  # read once
        rows = None
        round_metrics = metrics if round_id == run_id else runs.read_metrics(
            runs.run_dir(plan.root, round_id), scoring=scoring.config(), filesystem=plan.filesystem)
        setting = _round_setting(plan, round_id)
        hosts = {h: _subset_layout(plan, round_id, held, {}, flags=True, rows=round_rows, outputs=outputs)[0]
                 for h, held in host_list}
        contrasts_of[round_id] = []
        for label, subsets in subsets_in:
            host = next(h for h, held in host_list if set(subsets) <= set(held))
            lay = hosts[host] if host == label else hosts[host].take(
                pd.Series(hosts[host].subset, dtype=object).isin(list(subsets)).to_numpy(dtype=bool))
            for m in scoring.downstream.top_m:
                contrasts_of[round_id].append({"rung": rung_name, "round": round_id,
                                               **readings.score_contrast(lay, m=int(m), subset=label, **boot)})
            del lay
        # The diagnostics: feature and domain scores on the rounds sharing the chosen round's gate (one a window).
        downstream = (round_metrics or {}).get("downstream") or {}
        grid = [diagnostics.RoundConfiguration.from_record(c) for c in downstream.get("configurations") or []]
        picked = downstream.get("downstream")
        chosen = diagnostics.RoundConfiguration.from_record(picked) if picked else None
        frames = None
        if setting.get("gate") == chosen_gate:
            frames = _collected(runs.iter_round_scores(
                plan.root, round_id, "feature_scores", outputs=wanted,
                participants=sorted({p for lay in hosts.values() for p in lay.people}), parts_per_frame=POSTHOC_PARTS,
                filesystem=plan.filesystem))
        found = diagnostics.read_round(
            hosts, subsets_in, round_id=round_id, setting=json.dumps(setting, sort_keys=True),
            daily_outputs=layout.DAILY_OUTPUTS, feature_frames=frames, feature_outputs=wanted, directions=directions,
            configurations=grid, chosen=chosen, selection_label=selection, refractory=int(scoring.downstream.refractory),
            bootstrap_n=boot["bootstrap_n"], seed=boot["seed"], alpha=boot["alpha"])
        diagnosed[round_id] = found["rows"]
        null_observed[round_id], null_draws[round_id] = found["observed"], found["draws"]
        del frames, found
        if replicate:
            # The host let go before the calibration: only task_fit's grids (no flags) and task_select's are held.
            host = hosts.pop(selection)
            hosts.clear()
            subset = pd.Series(host.subset, dtype=object)
            held = {"fit": dataclasses.replace(host.take(subset.eq(fit).to_numpy(dtype=bool)), flags={}),
                    "select": host.take(subset.eq(select).to_numpy(dtype=bool))}
            del host, subset
            candidate = _replicate(plan, scoring, round_id, held, select=select, boot=boot)
            if candidate is not None:
                candidates.append(candidate)
        del hosts, round_rows
    contrasts = [c for round_id in stream for c in contrasts_of[round_id]]
    for name in ("contrasts", "aligned_outputs", "calendar", "rounds", "alarm_profile"):
        tables[name].append(diagnostics.frame(name, [r for round_id in stream for r in diagnosed[round_id][name]])
                            .assign(rung=rung_name))
    observed = np.concatenate([null_observed[r] for r in stream]) if stream else np.zeros(0)
    draws = (np.concatenate([null_draws[r] for r in stream], axis=1) if stream
             else np.zeros((readings.SURROGATE_DRAWS, 0)))
    pick = diagnostics.pick(candidates, seed=int(spec.seed), what="novelty-replication") if replicate else None
    cost = {"seconds": time.perf_counter() - started, "peak_rss_bytes": runs.peak_rss_bytes(), "layouts": shape}
    return {"detector": detector, "tables": tables, "contrasts": contrasts, "results_rows": results_rows,
            "measures": measured, "cost": cost, "null_max": {"observed": observed, "draws": draws},
            "replication": {"replicated": replicate, "pick": pick}}


def _replicate(plan, scoring: NoveltyScoring, round_id: str, held: dict[str, t.Any], *, select: str,
               boot: t.Mapping[str, t.Any]) -> dict[str, t.Any] | None:
    """The replication for one round (``analysis.novelty.diagnostics``): every configuration calibrated on
    ``task_fit`` alone (``calibrate.select`` on its people, as the real choice calibrates the selection data), and
    the configuration it chooses read on ``task_select`` at that threshold; ``None`` when none reaches the budget on
    ``task_fit``. ``held`` holds the two layouts (``fit``, its flags dropped, and ``select``) and is emptied, so
    ``task_fit``'s grids go as soon as it is calibrated."""
    from riseup.analysis.novelty import calibrate, diagnostics

    fit_layout, select_layout = held.pop("fit"), held.pop("select")
    try:
        chosen = calibrate.select(fit_layout, scoring.downstream, seed=int(plan.spec.seed)).chosen
    except (calibrate.Unreachable, ValueError):
        return None
    finally:
        del fit_layout
    part = diagnostics.Part(label=select, people=np.arange(select_layout.n_people),
                            starts=np.arange(len(select_layout.starts)))
    al = diagnostics.alarms_on(select_layout, chosen.configuration, float(chosen.threshold),
                               refractory=int(scoring.downstream.refractory),
                               band=diagnostics.position_bands(select_layout))
    weights = diagnostics.part_weights(select_layout, part, int(boot["bootstrap_n"]), seed=int(boot["seed"]),
                                       what="novelty-replication")
    read = diagnostics.read_alarms(select_layout, al, part, refractory=int(scoring.downstream.refractory),
                                   fractions=diagnostics.shift_fractions(select_layout, part, seed=int(boot["seed"])),
                                   weights=weights, alpha=float(boot["alpha"]))
    return diagnostics.replication_candidate(round_id, chosen, read)


def _with_rung(frame: pd.DataFrame, rows: t.Sequence[t.Mapping[str, t.Any]]) -> pd.DataFrame:
    """A diagnostics table's frame with its rows' ``rung`` column appended (``results.novelty_columns``)."""
    return frame.assign(rung=[str(r["rung"]) for r in rows])


#: The record step's memory, per rung process (:func:`record_peak_bytes`), measured (the real layout, readings and
#: diagnostics functions) on fabricated score rows at two sizes, with ``alarms.day_series`` on integer codes and
#: ``calibrate.select``'s threads sharing the grids: each phase linear in rows and grid cells (a layout's people × its
#: longest record, in days) within a few per cent at those sizes; an extrapolation beyond them. A pool worker with its
#: imports: about 0.85 GiB.
RECORD_BASE_BYTES: int = int(0.85 * 2**30)
#: A ``scores`` row held (the round's rows, read once), and the transient of building a layout from it.
RECORD_ROW_HELD_BYTES: int = 19
RECORD_ROW_BUILD_BYTES: int = 31
#: A grid cell: a layout with its flags held, the transient of building it, and of ``readings.read`` over it.
RECORD_CELL_HELD_BYTES: int = 51
RECORD_CELL_BUILD_BYTES: int = 48
RECORD_CELL_READ_BYTES: int = 50
#: A ``feature_scores`` row of one post-hoc block (:data:`POSTHOC_PARTS` parts' people, the rung's features and domains):
#: two blocks' rows and their working arrays are held at the peak (the previous block is still the consumer's while the
#: next is read), mostly as strings.
RECORD_BLOCK_ROW_BYTES: int = 150
#: The replication's ``task_fit`` calibration (``calibrate.select``): its four threads' stepping state (bounded by
#: ``alarms.MAX_CELLS``), and per ``task_fit`` cell the layout without flags (34) plus the calibration's arrays (6).
RECORD_REPLICATION_BYTES: int = int(0.35 * 2**30)
RECORD_FIT_CELL_BYTES: int = 40
#: A per-domain policy's stepping (``analysis.novelty.alarms._steps``), beyond a base policy's, in each calibration
#: thread running one: per person of its block (``alarms.block_people``) and candidate threshold, one float64 state
#: array a domain and ``r + 3`` of workspace (:data:`DOMAIN_WORKSPACE_ARRAYS`), and per person and day of the block one
#: float64 ``Φ⁻¹`` copy a domain (``alarms._block``). Measured with ``tracemalloc`` on one ``alarms.run_policy`` of
#: 1,000 people at 1,000 thresholds over four domains: ``domain_cusum`` at *r* 2 held 67, 85 and 122 MiB more than
#: ``cusum(0.5)`` at 600, 1,200 and 2,400 days, against 87, 105 and 142 MiB from these terms, the per-day slope
#: exactly the copies' (four domains × 8 bytes a person), the state about 20 MiB a thread above (the base stepping's
#: own temporaries, not subtracted), so an upper bound; the whole ``calibrate.select`` over twelve per-domain
#: configurations, on about a thousand fabricated selection people over a 2,400-day calendar, held 0.34 GiB more than over
#: twelve base ones, against 0.55 GiB from :func:`domain_stepping_bytes`.
DOMAIN_STEP_BYTES: int = 8
#: A per-domain policy's workspace arrays a thread beside its per-domain states (``alarms._steps``' ``scratch``):
#: ``r + 3``, at the largest ``r`` (``alarms.DOMAIN_R``).
DOMAIN_WORKSPACE_ARRAYS: int = 3


def domain_stepping_bytes(*, people: int, days: int, domains: int) -> int:
    """The per-domain stepping's memory beyond a base policy's, over :data:`~calibrate.CALIBRATION_THREADS` threads
    running a per-domain configuration at once (a grid's per-domain configurations sit together, so its threads all
    run them together): each thread's block of people (``alarms.block_people``, at most ``people``) times the
    candidate thresholds and the state and workspace arrays, and times ``days`` and ``domains`` for the ``Φ⁻¹``
    copies (:data:`DOMAIN_STEP_BYTES`). 0 with no domain. An upper bound (:data:`DOMAIN_STEP_BYTES`)."""
    from riseup.analysis.novelty import alarms, calibrate

    if int(domains) <= 0:
        return 0
    block = min(int(people), alarms.block_people(calibrate.CANDIDATES, int(domains)))
    arrays = int(domains) + max(alarms.DOMAIN_R) + DOMAIN_WORKSPACE_ARRAYS
    per_thread = block * DOMAIN_STEP_BYTES * (calibrate.CANDIDATES * arrays + int(days) * int(domains))
    return calibrate.CALIBRATION_THREADS * per_thread


def record_peak_bytes(*, rows: int, people: int, days: int, fit_people: int, select_people: int,
                      block_rows: int, extra_outputs: int = 0) -> dict[str, t.Any]:
    """The record step's estimated peak memory in one rung process, by phase (:data:`RECORD_BASE_BYTES` and the
    constants beside it), for the largest layout it builds: ``people`` (the selection data's) over ``days`` (the
    longest record, which sets every layout's width), ``rows`` the rows read for the people read (the ``scores``
    rows, and a per-domain accumulator's domain scores), ``fit_people`` and ``select_people`` the replication's two
    layouts' people (``fit_people`` 0: no replication), ``block_rows`` the ``feature_scores`` rows of one post-hoc
    block, and ``extra_outputs`` the grids a layout holds beside the daily scores and flags (a per-domain
    accumulator's domains: 8 bytes a cell each, in every layout; and, in the replication's calibration of the grid,
    their stepping, :func:`domain_stepping_bytes` over the ``task_fit`` people).

    Returns
    -------
    dict
        ``phases`` (name -> bytes: the layout's build, the readings, the post-hoc blocks, the replication), ``peak``
        (their largest) and ``cells``. The diagnostics' own pass over a round (one feature block, one
        configuration's alarms at a time) holds less than the readings and the post-hoc blocks and is not a phase
        of its own.
    """
    cells = int(people) * int(days)
    grid = 8 * int(extra_outputs)                               # a domain grid's bytes a cell
    held = RECORD_BASE_BYTES + int(rows) * RECORD_ROW_HELD_BYTES
    layout_cell = RECORD_CELL_HELD_BYTES + grid
    phases = {"layout build": held + int(rows) * RECORD_ROW_BUILD_BYTES + cells * (RECORD_CELL_BUILD_BYTES + grid),
              "readings": held + cells * (layout_cell + RECORD_CELL_READ_BYTES),
              "post-hoc blocks": held + cells * layout_cell + int(block_rows) * RECORD_BLOCK_ROW_BYTES,
              "replication": (held + (RECORD_REPLICATION_BYTES
                                      + int(fit_people) * int(days) * (RECORD_FIT_CELL_BYTES + grid)
                                      + int(select_people) * int(days) * layout_cell
                                      + domain_stepping_bytes(people=fit_people, days=days, domains=extra_outputs)
                                      if fit_people else 0))}
    return {"phases": phases, "peak": max(phases.values()), "cells": cells}


#: The main process beside the rung processes: its plan (the task's units, the readings' starts) and the parts it
#: gathers; 0.5–1.2 GiB measured on the synthetic roots, allowed more for a large cohort's units.
RECORD_MAIN_BYTES: int = int(1.5 * 2**30)


def calibration_peak_bytes(*, rows: int, people: int, days: int, extra_outputs: int = 0) -> dict[str, t.Any]:
    """The fit step's main process at its peak while it calibrates one round (``models.novelty.experiment.
    _score_grid_ahead`` runs ``NoveltyScoring.entry`` in a background thread while the ``--workers`` processes score
    the next round), by phase: ``rows`` the round's rows read for the selection data's ``people`` (its ``scores``, and
    with a per-domain grid its domain scores), ``days`` the longest record (every layout's width), ``extra_outputs``
    the domain grids a per-domain grid lays out beside the daily scores (8 bytes a cell each) and steps through
    (:func:`domain_stepping_bytes`: every calibration thread on a per-domain configuration at once).

    From the record step's measured constants (:data:`RECORD_BASE_BYTES` and those beside it): the main process holds
    its plan (:data:`RECORD_MAIN_BYTES`); the layout's build is :func:`record_peak_bytes`' (rows held and built, a cell
    built); the calibration is ``calibrate.select`` on a layout without flags, the computation the replication's phase
    measures (its threads' stepping state, :data:`RECORD_REPLICATION_BYTES`, and :data:`RECORD_FIT_CELL_BYTES` a cell),
    beside the rows still held, and with a per-domain grid that stepping's own (:func:`domain_stepping_bytes`), which
    the replication's constant, measured on the base policies, does not hold. An extrapolation beyond the sizes
    measured, as the record step's is.

    Returns
    -------
    dict
        ``phases`` (``layout build``, ``calibration``), ``peak`` (their larger) and ``cells``.
    """
    cells = int(people) * int(days)
    grid = 8 * int(extra_outputs)
    held = RECORD_MAIN_BYTES + int(rows) * RECORD_ROW_HELD_BYTES
    phases = {"layout build": held + int(rows) * RECORD_ROW_BUILD_BYTES + cells * (RECORD_CELL_BUILD_BYTES + grid),
              "calibration": (held + RECORD_REPLICATION_BYTES + cells * (RECORD_FIT_CELL_BYTES + grid)
                              + domain_stepping_bytes(people=people, days=days, domains=extra_outputs))}
    return {"phases": phases, "peak": max(phases.values()), "cells": cells}
#: The record step's processes on a remote root without ``--record-workers`` (:func:`record_processes`): at cohort
#: scale (:func:`record_peak_bytes`) a rung process peaks at several GiB, rising with the record's width in days, so
#: two beside the main process (:data:`RECORD_MAIN_BYTES`) fit under 0.9 of a cloud app's memory cap; a per-domain
#: accumulator's (four more grids a layout) peaks higher, and two fit only up to a narrower width. The dry run prints
#: the estimate against the container's cap where it can read it.
REMOTE_RECORD_PROCESSES: int = 2


def record_processes(plan, n_rungs: int) -> int:
    """The processes the record step records the rungs in (one rung to a process): ``--record-workers``
    (``NoveltyPlan.record_workers``) where given, else :data:`REMOTE_RECORD_PROCESSES` on a remote root (each process
    holds about one selection-data layout, :func:`record_peak_bytes`, and a cloud workspace's memory may be capped)
    and ``min(--workers, rungs)`` on a local one (without ``--workers``, its default:
    ``models.novelty.rounds.default_workers``); never more than the rungs."""
    from riseup.models.novelty import rounds as stream_rounds
    from riseup.preprocessing.io import paths

    asked = plan.novelty.record_workers
    if asked is None:
        workers = plan.novelty.workers if plan.novelty.workers is not None else stream_rounds.default_workers()
        asked = REMOTE_RECORD_PROCESSES if paths.is_remote(plan.root) else int(workers)
    return max(1, min(int(asked), int(n_rungs)))


def score_and_record(plan, outcome, *, overwrite: bool = False) -> dict[str, t.Any]:
    """The overall choice, the readings and the record of a novelty experiment (module docstring).

    The overall choice is made over every competing rung (the record's ``overall_choice``, as for any experiment)
    and within each detector (:func:`detector_choices`, the record's ``novelty.detector_choices``), on the same
    selection scores; leaderboard (b)'s marks are each rung's place in its detector's choice
    (:func:`detector_marks`). Each rung is recorded by :func:`_record_rung`, the rungs in :func:`record_processes`
    processes at once (``--record-workers``), their parts gathered in rung order, so the record is the one a single
    process writes. ``task_evaluate`` is read only when :func:`evaluate_seal` says it is unsealed. The diagnostics'
    rows across the rungs, ``replication`` and ``null_max``'s ``detector`` and ``overall`` rows, are assembled here
    from each rung's part (``analysis.novelty.diagnostics.pick``, ``null_max_rows``): a detector's over its competing
    rungs, the overall one over every competing rung. The comparisons (``novelty_comparisons``) pair the detectors'
    chosen rungs only, so no reading chooses among the forecasters of one detector.

    Raises
    ------
    ValueError
        A round that cannot be read (``analysis`` refused it).
    """
    import concurrent.futures

    from riseup.analysis import leaderboard
    from riseup.analysis.io import results as results_store
    from riseup.analysis.novelty import diagnostics, measures, readings
    from riseup.experiments import pipeline
    from riseup.models import kept, schema
    from riseup.models.novelty import experiment as novelty_experiment
    from riseup.preprocessing.outcomes import other_events

    spec = plan.spec
    rungs = pipeline.choice_rungs(spec)
    scores = selection_scores(plan, outcome, scorings(plan))
    choice = overall_choice(plan, outcome, scores=scores)
    # The supervised statements about floors and permutation controls do not apply: this task's chance floors
    # are each sensitivity's own, and its control is the time-shift surrogate.
    choice["says"] = [CHANCE_NOTE]
    choices = detector_choices(plan, outcome, scores=scores, overall=choice)
    marks = detector_marks(choices, rungs, protocol=spec.protocol)
    readings_in = _reading_inputs(plan)
    reading_cold = _reading_cold(plan)
    record = dict(outcome.record)
    analysis_id = results_store.compute_experiment_id(record)  # what was asked of which data: the seal is in none of it
    seal = evaluate_seal(plan, analysis_id, record)
    subsets_in = subsets_read(plan, sealed=seal["sealed"])
    wanted = [s for _, subsets in subsets_in for s in subsets]
    matched_in, pairs_entry = _matched(plan, wanted)  # the subsets read
    reading_pairs = _reading_pairs(plan, readings_in, wanted)
    population = _population(plan)
    events_in, events_entry = _other_events(plan)
    reading_settings = _reading_settings(plan, reading_pairs)
    jobs = [(rung_name, entries[0], marks[next(r for r in spec.rungs if r.name == rung_name).base])
            for rung_name, entries in outcome.record["runs"].items()]
    n_processes = record_processes(plan, len(jobs))
    if n_processes == 1:
        parts = [_record_rung(plan, name, entry, mark, readings_in, subsets_in, matched_in, population, reading_pairs,
                              events_in, reading_cold)
                 for name, entry, mark in jobs]
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_processes) as pool:
            parts = list(pool.map(_record_rung, *zip(*[(plan, name, entry, mark, readings_in, subsets_in, matched_in,
                                                          population, reading_pairs, events_in, reading_cold)
                                                         for name, entry, mark in jobs])))
    tables: dict[str, list[pd.DataFrame]] = {name: [] for name in results_store.NOVELTY_TABLES}
    contrasts: list[dict[str, t.Any]] = []
    detectors: dict[str, dict[str, t.Any]] = {}
    results_rows: list[dict] = []
    record_step: dict[str, dict[str, t.Any]] = {}
    for (rung_name, _, _), part in zip(jobs, parts):
        detectors[rung_name] = part["detector"]
        for name, frames in part["tables"].items():
            tables[name] += frames
        contrasts += part["contrasts"]
        results_rows += part["results_rows"]
        record_step[rung_name] = part["cost"]
    # The diagnostics across the rungs: the replication's picks and the null maximum's rows, within each detector
    # (over its competing rungs) and overall (over every rung the overall choice is made among).
    competing = [name for name, _, _ in jobs if rungs[next(r for r in spec.rungs if r.name == name).base]["competes"]]
    within = {name: [r for r in entry["rungs"] if r in competing] for name, entry in choices.items()}
    if any(part["replication"]["replicated"] for part in parts):
        picks = {name: part["replication"]["pick"] for (name, _, _), part in zip(jobs, parts)}

        def best(names: t.Sequence[str]):
            return diagnostics.pick([picks[n] for n in names if picks[n] is not None], seed=int(spec.seed),
                                    what=REPLICATION_PICKS)

        rows_ = [{**diagnostics.replication_row("rung", picks[name]), "rung": name} for name, _, _ in jobs]
        rows_ += [{**diagnostics.replication_row("detector", best(among)), "rung": name}
                  for name, among in within.items() if among]
        rows_.append({**diagnostics.replication_row("overall", best(competing)), "rung": "overall"})
        tables["replication"].append(_with_rung(diagnostics.frame("replication", rows_), rows_))
    null_rows = diagnostics.null_max_rows({name: part["null_max"]["observed"] for (name, _, _), part in zip(jobs, parts)},
                                          {name: part["null_max"]["draws"] for (name, _, _), part in zip(jobs, parts)},
                                          rungs=competing, detectors=within)
    tables["null_max"].append(_with_rung(diagnostics.frame("null_max", null_rows), null_rows))
    # Comparing detectors: each pair of the detectors' chosen rungs, in the
    # detectors' order, by the difference of their improvements over the same case draws. Only the chosen rungs, so
    # no reading of task_evaluate, once unsealed, picks among the forecasters of one detector.
    named = detector_pairs(choices)
    for label, _ in subsets_in:
        found = {name: part["measures"][label] for (name, _, _), part in zip(jobs, parts) if label in part["measures"]}
        compared = measures.compare(found, named, subset=label, alpha=0.05)
        if len(compared):
            tables["comparisons"].append(compared.assign(rung="comparison"))
    results = pd.DataFrame(results_rows, columns=schema.EXPERIMENT_RESULT_COLUMNS).astype(
        schema.EXPERIMENT_RESULT_DTYPES)
    paired = pd.DataFrame(columns=schema.paired_columns("classes")).astype(schema.paired_dtypes("classes"))
    trials = leaderboard.trials_table(pipeline._search_records(plan, outcome), filesystem=plan.filesystem)
    record["ties"] = leaderboard.ties(trials)
    record["overall_choice"] = choice
    record["balance"] = {"none": "no balance report: a novelty experiment reads starts and cold days, not units"}
    record["notes"] = [UNDEFINED_NOTE]
    # Outside the identity: each rung's chosen detector, and what the readings are read on.
    record["novelty"] = {**record.get("novelty", {}), "detectors": detectors,
                         "detector_choices": choices, "detector_rule": novelty_experiment.DETECTOR_RULE,
                         "subsets": [label for label, _ in subsets_in], "evaluate": seal,
                         "readings": list(readings_in), "pairs": pairs_entry,
                         "reading_pairs": {name: {**entry, "own": own,
                                                  "cold_days": "reading" if name in reading_cold else "task",
                                                  **({other_events.SETTINGS_KEY: reading_settings[name]}
                                                     if name in reading_settings else {})}
                                           for name, (_, own, entry) in reading_pairs.items()},
                         "other_events": events_entry,
                         "population": None if population is None else
                         {"cold_person_years": population[0], "scored_starts": population[1]},
                         "fire_level": readings.FIRE_LEVEL,
                         "surrogate_draws": readings.SURROGATE_DRAWS, "score_contrast": contrasts,
                         "record_step": {"says": RECORD_STEP_NOTE, "processes": n_processes,
                                         "rungs": record_step},
                         "diagnostics": diagnostics.record_entry()}
    novelty_tables = {name: pd.concat(frames, ignore_index=True) for name, frames in tables.items() if frames}
    where = results_store.write_experiment(plan.root, analysis_id, record, results, paired, trials=trials,
                                           overwrite=overwrite, filesystem=plan.filesystem,
                                           novelty=novelty_tables)
    kept.record_experiment(plan, outcome, analysis_id)
    return {"analysis_id": analysis_id, "written_to": str(where), "results": results, "paired": paired,
            "balance": None, "trials": trials, "ties": record["ties"], "control_readings": [], "control_flags": [],
            "permutation_p_values": [], "overall_choice": choice, "detector_choices": choices,
            "novelty": novelty_tables,
            "score_contrast": contrasts, "evaluate": seal}
