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
moves no id. A record once unsealed stays so, and every record names the other experiments **on the same split** whose
``task_evaluate`` was unsealed (``unsealed_on_split``, :func:`unsealed_on_split`: the experiments whose task reads the
split of the same id, whatever their labelling, since every task on a split scores the same people): a choice made
after one of them is not blind to it.

**No new choice once the split is unsealed.** From the first unsealing on a split, an experiment that would make a
new choice on it is refused before anything is fitted (:func:`check_choice`, :class:`ChoiceAfterUnseal`): one with no
record under its id (:func:`planned_id`, known from the plan), or one whose rounds would be fitted and searched again.
An experiment recorded before can still be rescored and unsealed, since a rescore fits nothing and replays its
recorded choice: the final experiments of several conditions are unsealed one after the other. ``--choose-after-unseal``
(``NoveltyPlan.choose_after_unseal``) lifts the refusal, and the record then says so (``novelty.evaluate``'s
``chosen_after_unseal``: when, and the experiments unsealed at the time).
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
    "CHOICE_WORDS",
    "NONE_ABOVE_1_NOTE",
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
    "CHOSEN_AFTER_UNSEAL_NOTE",
    "ChoiceAfterUnseal",
    "ChoiceCheck",
    "check_choice",
    "control_groups",
    "control_windows",
    "choice_of",
    "planned_id",
    "check_scoring",
    "detector_choices",
    "detector_marks",
    "detector_of",
    "detector_pairs",
    "evaluate_seal",
    "unsealed_on_split",
    "overall_choice",
    "calibration_peak_bytes",
    "domain_stepping_bytes",
    "record_peak_bytes",
    "record_processes",
    "score_and_record",
    "scorings",
    "selection_scores",
    "start_groups",
    "subsets_read",
    "DEVELOPMENT_NOTE",
    "NO_CONTROLS",
    "PAIRS_CONTROLS",
    "TASK_CONTROLS",
    "STORE_NOTE",
    "TRIAL_SCORE_NOTE",
    "development_label",
    "development_subset",
    "name_scores",
    "store_entry",
]

#: What the record says in place of the supervised statements about chance floors and controls.
CHANCE_NOTE: str = ("chance is each scored start's matched control, watched on the dates of the case's hot days (its "
                    "pseudo-episode): the improvement over chance, the hit rate less the chance reference pair by pair, "
                    "is the primary measure (novelty_measures); no rung is a chance floor and no permutation control "
                    "is run")

#: Whose cold days a reading's false alarms are counted on (the record's ``reading_pairs.<name>.controls``,
#: :func:`_reading_pairs`): the controls matched to its own starts; none; the task's representative controls.
PAIRS_CONTROLS: str = "the controls matched to the reading's own starts"
NO_CONTROLS: str = "none: no start of the reading holds a pair, so it has no control"
TASK_CONTROLS: str = "the task's representative controls: the split holds no matched sets"

#: What the record says where the selection data are one task set's people (:func:`development_label`).
DEVELOPMENT_NOTE: str = ("the selection data's other task set(s) hold nobody with a span in this split, so the "
                         "selection data are this one set's people: they are read once, under its name")
#: What the record says of the canonical store the rounds read (:func:`store_entry`).
STORE_NOTE: str = ("the canonical store's build record, as the store states it: wear_rule is the rule its build "
                   "marked an hour worn by, a name the dataset's adapter defines")
#: What the record says of a choice's two numbers (:func:`name_scores`).
TRIAL_SCORE_NOTE: str = ("score is the measure the target names, on the selection data; trial_score is what the choice "
                         "compared, the round's selection score: that measure at the strict budget less a tie-break "
                         "term smaller than one pair's share (analysis.novelty.calibrate), which favours fewer false "
                         "alarms and never reorders two values of the measure, and less 3 where the within-person "
                         "reference is not above 1 on the selection data, so that no such setting is chosen while "
                         "another is to be had; the runs' trials and chosen hold that same number under score")

#: The rule a setting is chosen by (``analysis.novelty.calibrate.CHOICE_RULE``), in a reader's words: what a page says
#: beside a table of trials in which the chosen one's improvement need not be the largest.
CHOICE_WORDS: str = ("The choice takes the largest improvement over chance among the settings that also raised more "
                     "alarms before a record than on the same people's ordinary days (a within-person ratio above 1), "
                     "or among all of them if none did, so a setting with a larger improvement may have been passed "
                     "over.")

#: What a choice says when the setting it took has a within-person reference not above 1 on the selection data: every
#: setting it was made among has (``analysis.novelty.calibrate.CHOICE_RULE``), so it fell back on the improvement alone.
NONE_ABOVE_1_NOTE: str = ("no setting had a within-person reference above 1 on the selection data, so the choice was "
                          "made among all of them on the improvement over chance alone: the chosen detector may mark "
                          "who falls ill rather than when")

#: The scored subset a record reads nothing on until the experiment is unsealed (module docstring).
SEALED_SUBSET: str = split_rules.TASK_SET_SHORT_NAMES["evaluate"]

#: What a sealed record says of it.
SEAL_NOTE: str = ("task_evaluate is sealed: nothing is read on it, so no reading, table, leaderboard row or printout "
                  "shows it, until a run or a --rescore (which fits nothing) passes --unseal-evaluate; once unsealed, "
                  "the record stays so")

#: What the record says of the groups the main detector's results are described in (:func:`start_groups`).
START_GROUPS_NOTE: str = ("the main detector's hit rate, chance reference and improvement over chance at the strict "
                          "budget, read on task_evaluate alone, by the case's own characteristics (novelty_measures, "
                          "stratum start_group=<grouping>:<group>): a description, and no conclusion")

#: What the record says of the care the main detector's controls are read apart by (:func:`control_groups`).
CONTROL_GROUPS_NOTE: str = ("the main detector's chance reference and its controls' false alarms per person-year at each "
                            "budget, read on task_evaluate alone, by the controls' care before the start they are "
                            "matched to (novelty_measures, stratum control_group=<characteristic>:<group>): a check of "
                            "the comparison with chance, and no conclusion")

#: What the record says of the windows of the controls' lives the main detector's alarms are read in
#: (:func:`control_windows`).
CONTROL_WINDOWS_NOTE: str = ("the main detector's alarms in windows of its controls' lives, at each budget, on every set "
                             "of people read (novelty_measures, reading control_windows, stratum kind=<name>): their "
                             "false alarms inside and outside the windows, or the within-person ratio with the windows' "
                             "days in place of the hot days, as each name's rule says; a check of what else sets the "
                             "detector off, and no conclusion")

#: What a record says when its choice was made after ``task_evaluate`` was unsealed on its split (:func:`check_choice`).
CHOSEN_AFTER_UNSEAL_NOTE: str = ("this experiment's choice was made after task_evaluate was unsealed on its split "
                                 "(--choose-after-unseal): it is not blind to task_evaluate, read by the experiments "
                                 "named here")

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
#: The headline: the measures (``analysis.novelty.measures`` rows, by metric name), each at every budget (the strict,
#: the lenient and each secondary one), in leaderboard (b) under the same name (the false alarms the controls', the
#: primary count).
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
    configuration twice), a per-domain accumulator sums no more domains than each rung naming its grid has
    (``analysis.novelty.alarms.check_domains``), and the grid of a rung that reads many days together
    (``models.novelty.experiment.reads_many_days``) holds only what its rounds can be read through: *M* = 1 and the
    policies that read the daily score alone (``models.novelty.recent_change.POLICIES``).

    Raises
    ------
    ValueError
    """
    from riseup.analysis.metrics import get_metric
    from riseup.analysis.novelty import alarms, calibrate
    from riseup.models.experiment import QUIET_PERIOD_FIELD
    from riseup.models.novelty import experiment as novelty_experiment
    from riseup.models.novelty import recent_change

    for name in [spec.selection["metric"], *spec.metrics["report"]]:
        if name in RETIRED_METRICS:
            raise ValueError(f"metric {name!r} is retired from the novelty metrics: name "
                             f"{RETIRED_METRICS[name]}")
        get_metric(name, spec.task.kind)
    # Every grid the spec as written declares, those a --rungs subset leaves out included, so a spec is valid or not
    # whatever the subset keeps.
    declared = getattr(spec, "declared_alarm_grids", None)
    declared = spec.novelty["alarm_grids"] if declared is None else declared
    grids = {name: calibrate.parse_grid(name, spec.novelty["budget"], grid,
                                        quiet_period=spec.novelty[QUIET_PERIOD_FIELD])
             for name, grid in declared.items()}
    for rung in spec.rungs:
        for policy in grids[rung.alarm_grid].policies:
            try:
                alarms.check_domains(policy, len(rung.domains))
            except ValueError as error:
                raise ValueError(f"rung {rung.name!r} (alarm grid {rung.alarm_grid!r}): {error}") from None
        if not novelty_experiment.reads_many_days(rung):
            continue
        unread = [c.label() for c in grids[rung.alarm_grid].configurations()
                  if c.m != 1 or c.policy.policy not in recent_change.POLICIES]
        if unread:
            raise ValueError(f"rung {rung.name!r} (alarm grid {rung.alarm_grid!r}): a round of many days taken "
                             f"together writes one score a day, never ranked again, so its grid holds M 1 and the policies "
                             f"{list(recent_change.POLICIES)} only, got {unread}")


def development_label(plan) -> str:
    """The name the record reads the selection data under: the selection data's task sets joined
    (``NoveltyPlan.selection_label``: ``task_fit+task_select`` for a per-person detector); where only some of them
    hold a person with a span in the split (a split with nobody in ``task_fit``), the name of those that do, so the
    same people are never read twice under two names (:data:`DEVELOPMENT_NOTE`)."""
    novelty = plan.novelty
    counts = novelty.counts
    people = dict(zip(counts["task_set"].astype("string"), counts["n_people"])) if len(counts) else {}
    held = [s for s in novelty.selection_subsets if int(people.get(s, 0) or 0) > 0]
    return "+".join(held) if held else novelty.selection_label


def development_subset(novelty_record: t.Mapping[str, t.Any], selection: t.Sequence[str]) -> str:
    """The name a record reads its selection data under, for a reader of the record: the one it states
    (``novelty.development.subset``), else, for a record written before it stated one, ``selection`` joined
    (``models.novelty.experiment.selection_subsets`` of its spec)."""
    stated = (novelty_record.get("development") or {}).get("subset")
    return str(stated) if stated else "+".join(selection)


def store_entry(plan) -> dict[str, t.Any]:
    """What the record says of the canonical store the rounds read (the record's ``novelty.store``): its build
    record's ``build_id``, ``complete``, ``runner``, ``settings`` and ``fingerprint`` as the store states them
    (``io.canonical.read_build_record``), and ``wear_rule``, the rule its build marked an hour worn by (the
    settings' ``wear_rule``; ``None`` for a build that records none). Every field is ``None`` for a store with no
    build record. Outside the identity: the build's id is in it already (``canonical_build_id``)."""
    from riseup.preprocessing.io import canonical

    build = canonical.read_build_record(plan.root, filesystem=plan.filesystem) or {}
    settings = build.get("settings")
    return {"says": STORE_NOTE, "build_id": build.get("build_id"), "complete": build.get("complete"),
            "runner": build.get("runner"),
            "wear_rule": settings.get("wear_rule") if isinstance(settings, dict) else None,
            "settings": settings, "fingerprint": build.get("fingerprint")}


def subsets_read(plan, *, sealed: bool = False) -> list[tuple[str, tuple[str, ...]]]:
    """The scored subsets a novelty experiment is read on, each with the task sets it holds: the selection data
    (``task_fit+task_select`` for a per-person detector, under :func:`development_label`), ``task_select`` (the
    set every approach can be scored on) unless the selection data are that set's people already, and, unless
    ``sealed``, ``task_evaluate`` (:func:`evaluate_seal`)."""
    selection, select = tuple(plan.novelty.selection_subsets), split_rules.TASK_SET_SHORT_NAMES["select"]
    label = development_label(plan)
    out = [(label, selection)]
    if label != select:
        out.append((select, (select,)))
    if not sealed:
        out.append((SEALED_SUBSET, (SEALED_SUBSET,)))
    return out


def unsealed_on_split(root, split_id: str | None, *, filesystem=None) -> list[dict[str, t.Any]]:
    """The recorded experiments on a split whose ``task_evaluate`` is unsealed (module docstring).

    Every experiment recorded on ``root`` whose record names the split ``split_id`` (its ``split_id``:
    ``outcomes.splits.frozen_split_id`` of the split its task reads, so the task's labelling and task node play no
    part) and whose ``novelty.evaluate`` says ``sealed`` false, each ``{"analysis_id", "unsealed_at"}``, in id order.
    Empty with no ``split_id``: a record that names no split is on none.
    """
    from riseup.analysis.io import results as results_store

    if split_id is None:
        return []
    out = []
    for analysis_id in results_store.list_experiments(root, filesystem=filesystem):
        written = results_store.read_record(root, analysis_id, filesystem=filesystem)
        state = (written.get("novelty") or {}).get("evaluate") or {}
        if state.get("sealed") is False and written.get("split_id") == split_id:
            out.append({"analysis_id": analysis_id, "unsealed_at": state.get("unsealed_at")})
    return out


class ChoiceAfterUnseal(ValueError):
    """A new choice on a split whose ``task_evaluate`` has been unsealed, refused (:func:`check_choice`)."""


@dataclasses.dataclass(frozen=True)
class ChoiceCheck:
    """What :func:`check_choice` found.

    Attributes
    ----------
    analysis_id : str
        The experiment's id (:func:`planned_id`).
    recorded : bool
        A record is written under that id.
    unsealed : tuple of dict
        Every experiment of the split whose ``task_evaluate`` is unsealed (:func:`unsealed_on_split`, this one
        included when it is).
    new_choice : bool
        The run makes a new choice: no record under its id, or its rounds refitted (``overwrite``).
    fits_nothing : bool
        The run must fit nothing, as a rescore: the split is unsealed, the experiment is recorded, and neither
        ``overwrite`` nor ``--choose-after-unseal`` asks for a new choice. A round that is not complete is then
        refused, never fitted.
    """

    analysis_id: str
    recorded: bool
    unsealed: tuple[dict[str, t.Any], ...]
    new_choice: bool
    fits_nothing: bool


def planned_id(plan) -> str:
    """A novelty experiment's id from its plan, before anything is fitted: ``analysis.io.results.
    compute_experiment_id`` of the fields its record will hold (``models.novelty.experiment.identity_fields``)."""
    from riseup.analysis.io import results as results_store
    from riseup.models.novelty import experiment as novelty_experiment

    return results_store.compute_experiment_id({**novelty_experiment.identity_fields(plan), "runs": {}})


def check_choice(plan, *, overwrite: bool = False, rescore: bool = False) -> ChoiceCheck:
    """Refuse a run that would make a new choice on a split whose ``task_evaluate`` has been unsealed (module
    docstring). Reads the experiment records only; fits and writes nothing, so a dry run asks it too.

    With no experiment of the split unsealed, nothing is refused. Otherwise:

    - an experiment with **no record** under its id (:func:`planned_id`) would choose now: refused;
    - a recorded experiment run with ``overwrite`` would refit its rounds and search again: refused;
    - a recorded experiment run with ``rescore`` fits nothing and replays its recorded choice: let through, with or
      without ``--unseal-evaluate``;
    - a recorded experiment run with neither is let through to fit nothing (``fits_nothing``): a round that is not
      complete is refused where it would be fitted, and the run ends as any recorded experiment's does.

    ``--choose-after-unseal`` (``plan.novelty.choose_after_unseal``) lifts every refusal; the record then states the
    choice was made after the unsealing (:func:`evaluate_seal`).

    Raises
    ------
    ChoiceAfterUnseal
    """
    from riseup.analysis.io import results as results_store

    analysis_id = planned_id(plan)
    recorded = results_store.experiment_exists(plan.root, analysis_id, filesystem=plan.filesystem)
    unsealed = tuple(unsealed_on_split(plan.root, plan.split_id, filesystem=plan.filesystem))
    new_choice = not recorded or bool(overwrite)
    allowed = bool(plan.novelty.choose_after_unseal)
    if unsealed and new_choice and not allowed:
        named = ", ".join(f"{u['analysis_id']} (unsealed at {u['unsealed_at']})" for u in unsealed)
        why = (f"experiment {analysis_id} is recorded, and --overwrite would refit its rounds and search again"
               if recorded else f"experiment {analysis_id} has no record yet, so it would choose now")
        raise ChoiceAfterUnseal(
            f"task_evaluate has been unsealed on this experiment's split by {named}, and {why}: a choice made after "
            "an unsealing is not blind to task_evaluate. An experiment recorded before can still be rescored and "
            "unsealed (--rescore, which fits nothing). To make the new choice anyway pass --choose-after-unseal: "
            "the record will say so, naming the experiments unsealed")
    return ChoiceCheck(analysis_id=analysis_id, recorded=recorded, unsealed=unsealed, new_choice=new_choice,
                       fits_nothing=bool(unsealed) and recorded and not overwrite and not allowed and not rescore)


def choice_of(novelty_record: t.Mapping[str, t.Any], overall: t.Mapping[str, t.Any] | None) -> dict[str, t.Any]:
    """What an experiment chose, from its record's ``novelty`` field and its ``overall_choice``: the overall choice's
    rung, each detector's chosen rung, and each rung's chosen settings (its round, which names its scorer setting,
    its alarm policy and *M*) with its thresholds at every budget. Two runs of one experiment that reach the same
    :func:`choice_of` made the same choice, whatever they searched or calibrated again; as JSON reads it back, so a
    recorded choice and one just made compare equal."""
    import json

    detectors = novelty_record.get("detectors") or {}
    choices = novelty_record.get("detector_choices") or {}
    made = {"overall": (overall or {}).get("chosen"),
            "detectors": {name: None if entry.get("choice") is None else entry["choice"].get("chosen")
                          for name, entry in choices.items()},
            "settings": {rung: {key: entry.get(key) for key in ("round", "policy", "top_m", "threshold", "budgets")}
                         for rung, entry in detectors.items()}}
    return json.loads(json.dumps(made, sort_keys=True))


def evaluate_seal(plan, analysis_id: str, record: t.Mapping[str, t.Any], *,
                  new_choice: bool = False) -> dict[str, t.Any]:
    """The record's ``task_evaluate`` seal (module docstring), its ``novelty.evaluate`` entry.

    ``{"sealed": True, "says": SEAL_NOTE}`` until a run passes ``--unseal-evaluate``
    (``NoveltyPlan.unseal_evaluate``), which stamps ``unsealed_at`` (UTC, to the second). A record already written
    under ``analysis_id`` and unsealed stays so, its first stamp kept, whatever a later run passes.
    ``unsealed_on_split``: the other recorded experiments on ``record``'s split whose ``task_evaluate`` is
    unsealed (:func:`unsealed_on_split`, this experiment left out), in id order (empty when none).

    ``chosen_after_unseal``: ``None`` for a choice made while no experiment of the split was unsealed. With
    ``new_choice`` (this run chose: no record before it, its rounds fitted again, or the choice it reached is not the
    recorded one, :func:`choice_of`, as when a rescore searches or calibrates again) and an experiment of the split
    already unsealed, ``{"at": <UTC>, "unsealed": [...], "says": CHOSEN_AFTER_UNSEAL_NOTE}``, ``unsealed`` every
    experiment unsealed at the time (this one included when it was). A rescore, which chooses nothing, keeps what the
    record said.

    Raises
    ------
    ChoiceAfterUnseal
        A new choice after an unsealing without ``--choose-after-unseal`` (:func:`check_choice` refuses it before
        anything is fitted; this is the same rule where the record is written).
    """
    import datetime

    from riseup.analysis.io import results as results_store

    root, fs = plan.root, plan.filesystem
    now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    unsealed = unsealed_on_split(root, record.get("split_id"), filesystem=fs)
    previous = None
    if results_store.experiment_exists(root, analysis_id, filesystem=fs):
        previous = (results_store.read_record(root, analysis_id, filesystem=fs).get("novelty") or {}).get("evaluate")
    if previous is not None and previous.get("sealed") is False:
        state = {"sealed": False, "unsealed_at": previous.get("unsealed_at")}
    elif plan.novelty.unseal_evaluate:
        state = {"sealed": False, "unsealed_at": now}
    else:
        state = {"sealed": True, "says": SEAL_NOTE}
    if new_choice and unsealed:
        if not plan.novelty.choose_after_unseal:
            raise ChoiceAfterUnseal(
                f"experiment {analysis_id} made a new choice after task_evaluate was unsealed on its split by "
                f"{', '.join(u['analysis_id'] for u in unsealed)}: nothing recorded. Pass --choose-after-unseal to "
                "record it, saying so")
        after = {"at": now, "unsealed": unsealed, "says": CHOSEN_AFTER_UNSEAL_NOTE}
    else:
        after = None if new_choice or previous is None else previous.get("chosen_after_unseal")
    return {**state, "unsealed_on_split": [other for other in unsealed if other["analysis_id"] != analysis_id],
            "chosen_after_unseal": after}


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
                                               quiet_period=plan.novelty.quiet_period)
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
                            "improvement_over_chance": float(chosen.improvement),
                            "within_person_ratio": (float(chosen.within_person_ratio)
                                                    if np.isfinite(chosen.within_person_ratio) else None)},
                "status": "ok", "reason": None, "downstream": selection.record()}

    def decision_rule(self, entry: t.Mapping[str, t.Any]) -> dict[str, t.Any]:
        """The kept detector's rule (``models.kept.ALARM_RULE``) from its round's entry."""
        from riseup.analysis.novelty.calibrate import POPULATION
        from riseup.models import kept

        chosen = entry["downstream"]["downstream"]
        return {"rule": kept.ALARM_RULE, "policy": dict(chosen["alarm_policy"]), "top_m": int(chosen["top_m"]),
                "threshold": float(chosen["threshold"]), "quiet_period_days": int(self.downstream.quiet_period),
                "budget": float(self.downstream.budget), "calibrated_on": list(self.subsets), "population": POPULATION}
        # ``budget`` is the strict budget, at which the threshold above was set (the lenient one's and each secondary
        # one's are read off the same calibration by the record, ``readings.Detector``).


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

    from riseup.models.io import runs

    lent = scorings(plan) if lent is None else lent
    target = str(plan.spec.selection["metric"])
    out: list[dict[str, t.Any]] = []
    for rung_name, entries in outcome.record["runs"].items():
        config = lent[rung_name].config()
        rows = leaderboard.selection_scores({rung_name: entries}, root=plan.root, scoring=config, inner_cv=False,
                                            filesystem=plan.filesystem)
        select = {int(e["outer"]): list((e.get("rounds") or {}).get("select") or []) for e in entries
                  if str(e.get("outer")) != runs.FINAL}
        for row in rows:
            # The measure the target names, as the round's entry holds it beside its selection score.
            row["measure"] = None
            rounds = select.get(int(row["outer_round"])) or []
            if row["status"] == "ok" and rounds:
                entry = runs.read_metrics(runs.run_dir(plan.root, rounds[0]), scoring=config,
                                          filesystem=plan.filesystem) or {}
                value = (entry.get("metrics") or {}).get(target)
                row["measure"] = None if value is None else float(value)
        out += rows
    return out


def name_scores(choice: dict[str, t.Any], scores: t.Sequence[t.Mapping[str, t.Any]],
                rungs: t.Mapping[str, t.Mapping[str, t.Any]]) -> dict[str, t.Any]:
    """A choice (``analysis.leaderboard.overall_choice``'s) with each number under its own name
    (:data:`TRIAL_SCORE_NOTE`): every ``score`` (the choice's, each round's, each rung's rounds') and each rung's
    ``mean`` become the measure the target names (:func:`selection_scores`' ``measure``, a replicated rung's the mean
    over its seeds), and what the choice compared is kept beside it as ``trial_score`` (``trial_mean`` for a rung's
    mean). The choice itself (``chosen``, ``tied``, ``among``) is as it was made. A number whose round holds no such
    measure stays the trial's score under both names. In place, and returned."""
    measure = {(str(row["rung"]), int(row["outer_round"])): row.get("measure") for row in scores}

    def of(base: str, outer_round: int, fallback):
        values = [measure.get((name, int(outer_round))) for name in rungs[base]["seeds"]]
        return fallback if not values or any(v is None for v in values) else float(np.mean(values))

    for base, detail in choice["rungs"].items():
        for entry in detail["rounds"]:
            entry["trial_score"] = entry["score"]
            if entry["score"] is not None:
                entry["score"] = of(base, entry["outer_round"], entry["score"])
        detail["trial_mean"] = detail["mean"]
        if detail["mean"] is not None:
            detail["mean"] = float(np.mean([entry["score"] for entry in detail["rounds"]]))
    for entry in choice["per_round"]:
        entry["trial_score"] = entry["score"]
        if entry["chosen"] is not None:
            entry["score"] = of(entry["chosen"], entry["outer_round"], entry["score"])
    choice["trial_score"] = choice["score"]
    if choice["chosen"] is not None:
        choice["score"] = choice["rungs"][choice["chosen"]]["mean"]
    choice["score_says"] = TRIAL_SCORE_NOTE
    return choice


def _what_a_choice_says(choice: t.Mapping[str, t.Any]) -> list[str]:
    """What every novelty choice says of itself: :data:`CHANCE_NOTE`, and :data:`NONE_ABOVE_1_NOTE` where the score it
    compared is one the rule marks (``analysis.novelty.calibrate.unmarked``): the largest score is marked only when
    every one is."""
    from riseup.analysis.novelty import calibrate

    score = choice.get("trial_score")
    fell_back = score is not None and calibrate.unmarked(score)[1]
    return [CHANCE_NOTE, *([NONE_ABOVE_1_NOTE] if fell_back else [])]


def shown_trials(trials: pd.DataFrame | None) -> pd.DataFrame | None:
    """Leaderboard (a) of a novelty experiment as it is recorded: each trial's target the improvement over chance less
    its tie-break term, without what the choice takes off a setting whose within-person reference is not above 1
    (``analysis.novelty.calibrate.unmarked``), which no table should show as an improvement. The reference has rows of
    its own (``within_person_ratio``), so why a trial with a larger improvement was passed over can be read beside it."""
    from riseup.analysis.novelty import calibrate

    if trials is None:
        return None
    out = trials.copy()
    target = (out["is_target"] & out["value"].notna()).to_numpy(dtype=bool)
    out.loc[target, "value"] = [calibrate.unmarked(v)[0] for v in out.loc[target, "value"]]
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
    rungs = pipeline.choice_rungs(spec) if rungs is None else rungs
    choice = leaderboard.overall_choice(scores, rungs=rungs, target=target, protocol=spec.protocol,
                                        seed=int(spec.seed), draw=search.choose,
                                        selection_data=development_label(plan))
    return name_scores(choice, scores, rungs)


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
        choice["says"] = _what_a_choice_says(choice)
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


def main_detector(spec, choices: t.Mapping[str, t.Mapping[str, t.Any]]) -> dict[str, t.Any] | None:
    """The record's ``novelty.main_detector``: the detector the spec names (``models.experiment.MAIN_DETECTOR_FIELD``)
    and the rung chosen within it (:func:`detector_choices`; ``None`` where none of its rungs competes), the one rung
    whose measures hold a ``warns`` row; ``None`` where the spec names none, and then the record draws no conclusion."""
    from riseup.models.experiment import MAIN_DETECTOR_FIELD

    name = spec.novelty.get(MAIN_DETECTOR_FIELD)
    if name is None:
        return None
    choice = choices[name]["choice"]
    return {"detector": name, "rung": None if choice is None else choice["chosen"]}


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
                    cold: pd.DataFrame, *, outputs: t.Sequence[str], records: pd.DataFrame):
    """A reading's own layout on ``subsets`` (:func:`_reading_cold`): its file's cold units and its starts in
    them, laid over a round's rows already read (:func:`_round_rows`), the people those units and starts name; its
    controls the people its units mark representative. Returns the layout and the cold units it was laid from, the
    units its pairs are placed against (``Layout.with_pairs``). ``records`` are the record dates the round was scored
    with, the task's own whatever the reading's (``layout.build``). No flags: the measures read none."""
    from riseup.analysis.novelty import layout

    def inside(frame: pd.DataFrame) -> np.ndarray:
        return frame["task_set"].astype("string").isin(list(subsets)).fillna(False).to_numpy(dtype=bool)

    cold = cold.loc[inside(cold)].reset_index(drop=True)
    starts = starts.loc[inside(starts)].reset_index(drop=True)
    people = sorted(set(cold["participant_id"].astype(str)) | set(starts["participant_id"].astype(str)))
    lay = layout.from_rows(rows, cold, known, outputs=outputs, people=people, records=records)
    return lay.with_starts(starts, known), cold


def _matched(plan, wanted: t.Sequence[str], *, labelling: str | None = None, starts: pd.DataFrame | None = None):
    """The matched sets of a labelling (the task's when ``None``) matched to its starts in the subsets ``wanted``
    (``analysis.novelty.profiles.match_episodes``: a set whose case or a control lies outside them is left out, so a
    sealed ``task_evaluate``'s sets are never read), and the record's entry saying what was read. ``None`` with the
    reason in the entry where the split has no frozen matched sets, or none is of these starts: the pairs are then not
    placed (no chance reference), and nothing else changes. Frozen sets that changed since raise
    (``split_files.read_matched_sets``).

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
    except (FileNotFoundError, split_files.MatchedSetsNotFrozen) as error:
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
    to its starts where the split holds sets of that labelling (``own`` true), else the task's labelling's sets (a
    selection of the primary's starts: ``own`` false), ``None`` where neither pairs a start.

    **A reading's controls are those matched to its own starts** (:func:`_paired`), whichever sets they come from: a
    start the reading leaves out takes its control with it, out of the false alarms, the time in warning, the spread
    and the random-alarm check too. The entry says which controls those are (``controls``): :data:`PAIRS_CONTROLS`;
    :data:`NO_CONTROLS` where the split holds matched sets and none pairs a start of the reading, which then has no
    control; :data:`TASK_CONTROLS` where the split holds no matched sets at all, so there is no pair to follow and
    the reading keeps the task's representative controls."""
    from riseup.preprocessing.outcomes import split_files

    try:
        frozen = split_files.read_frozen_split(plan.root, plan.spec.task.split, filesystem=plan.filesystem)
        split_files.read_matched_sets(frozen, plan.root, filesystem=plan.filesystem)
        unpaired = NO_CONTROLS
    except (FileNotFoundError, split_files.MatchedSetsNotFrozen):
        unpaired = TASK_CONTROLS
    out = {}
    for name, (starts, _) in readings_in.items():
        labelling = name.split(":")[0]
        matched, entry = _matched(plan, wanted, labelling=labelling, starts=starts)
        own = matched is not None
        if matched is None:
            matched, entry = _matched(plan, wanted, starts=starts)
        out[name] = (matched, own, {**entry, "controls": PAIRS_CONTROLS if matched is not None else unpaired})
    return out


def _other_events(plan) -> tuple[pd.DataFrame | None, dict[str, t.Any]]:
    """The task labelling's other-events table (``outcomes.other_events``, ``<labelling>__other_events``) for the
    alarms around other events, and the record's entry; ``None`` with the reason where it is not on the root.

    The entry names the version read (``version``, ``outcomes.other_events.other_events_version``), the kinds of event
    the table was written with (``kinds``, a kind with no event included, so a table built before a kind had its source
    says so) and the settings' fingerprint its catalogue entry records (``outcomes.other_events.SETTINGS_KEY``;
    ``None`` where it records none).
    A split is drawn from no such table, so a split's record need not hold either, and the table may be rewritten
    after a freeze (a kind of event gaining its source, a setting changed): this record keeps the version and the
    settings its readings rest on."""
    from riseup.preprocessing.outcomes import labels, other_events

    name = f"{plan.spec.task.labelling}{labels.OTHER_EVENTS_SUFFIX}"
    try:
        table = other_events.read_other_events(plan.root, name, windows=None, filesystem=plan.filesystem)
    except (FileNotFoundError, ValueError) as error:
        return None, {"name": name, "read": False, "why": str(error)}
    return table.rows, {"name": name, "read": True, "version": table.version, "kinds": sorted(table.windows),
                        other_events.SETTINGS_KEY: table.settings}


def start_groups(plan) -> tuple[dict[str, dict], pd.DataFrame, dict[str, t.Any]] | None:
    """What the main detector's results are described by group with: the experiment's groupings
    (``models.experiment.START_GROUPS_FIELD``), the participants columns they name, one row per person of the task's
    units, and the record's entry; ``None`` where the experiment names none.

    The columns are characteristics of people, not results: reading them opens nothing of ``task_evaluate``. They are
    read and checked before anything is fitted (``experiments.pipeline.run_rounds``) and again for the record, sealed
    or not, so a column missing or misread is refused, and a value nobody holds is named, before the groups are used.
    The entry holds the field, the participants file's fingerprint over the columns
    (``models.novelty.peers.covariates_fingerprint``) and the values nobody holds (``unheld``).

    Raises
    ------
    ValueError
        A column the participants file lacks, one on which a person holds two values, an ``ages`` column that is not a
        number, or values of another kind than their column's.
    """
    from riseup.analysis.novelty import groups
    from riseup.models.experiment import START_GROUPS_FIELD
    from riseup.models.novelty import peers

    fields = plan.spec.novelty.get(START_GROUPS_FIELD)
    if fields is None:
        return None
    wanted = list(dict.fromkeys(field["column"] for field in fields.values()))
    ages = sorted({field["column"] for field in fields.values() if "ages" in field})
    people = sorted(set(plan.task_units.units["participant_id"].astype(str)))
    try:
        columns = peers.covariates(plan.root, people, wanted, numeric=ages, filesystem=plan.filesystem)
    except ValueError as error:
        raise ValueError(f"{START_GROUPS_FIELD}: {error}") from error
    groups.check_columns(fields, columns)
    return fields, columns, {
        "says": START_GROUPS_NOTE, "groupings": fields, "unheld": groups.unheld_values(fields, columns),
        "participants_fingerprint": peers.covariates_fingerprint(plan.root, wanted, filesystem=plan.filesystem)}


def control_groups(plan) -> tuple[dict[str, str], pd.DataFrame, dict[str, t.Any]] | None:
    """What the main detector's controls are read apart by: the experiment's characteristics and rules
    (``models.experiment.CONTROL_GROUPS_FIELD``), the split's table of its controls' care for the task's labelling, one
    row per matched set and control (``outcomes.control_care``), and the record's entry; ``None`` where the experiment
    names none.

    As :func:`start_groups`: the table holds characteristics of people, not results, so reading it opens nothing of
    ``task_evaluate``, and it is read and checked before anything is fitted and again for the record, sealed or not.
    The entry holds the rules, what each characteristic is, and the table's version with what the study recorded of
    how it was built.

    Raises
    ------
    ValueError
        The split has no table of its controls' care, or no frozen matched sets; the table was written for another
        split, or its gate refuses it; it holds no characteristic of that name for the task's labelling, or one of
        another kind than its rule reads.
    """
    from riseup.models.experiment import CONTROL_GROUPS_FIELD
    from riseup.preprocessing.outcomes import control_care, split_files

    rules = plan.spec.novelty.get(CONTROL_GROUPS_FIELD)
    if rules is None:
        return None
    labelling = plan.spec.task.labelling
    try:
        frozen = split_files.read_frozen_split(plan.root, plan.spec.task.split, filesystem=plan.filesystem)
        care = control_care.read_control_care(plan.root, frozen, filesystem=plan.filesystem)
        table = care.of(labelling, rules)
    except (FileNotFoundError, ValueError) as error:
        raise ValueError(f"{CONTROL_GROUPS_FIELD}: {error}") from error
    return rules, table, {
        "says": CONTROL_GROUPS_NOTE, "labelling": labelling, "version": care.version,
        "matching_hash": care.matching_hash, "source": care.source,
        "characteristics": {name: {"rule": rule, "kind": care.characteristics[name].kind,
                                   "description": care.characteristics[name].description}
                            for name, rule in rules.items()}}


def control_windows(plan) -> tuple[dict[str, t.Any], pd.DataFrame, dict[str, t.Any]] | None:
    """The windows of the controls' lives the main detector's alarms are read in
    (``models.experiment.CONTROL_WINDOWS_FIELD``): what the split's table declares of each name the experiment gives
    (``outcomes.control_windows.ControlWindows``), the windows of the task's labelling's controls, those a name leaves
    out among them, and the record's entry; ``None`` where the experiment names none.

    As :func:`control_groups`: the table holds dates in people's lives, not results, so reading it opens nothing of
    ``task_evaluate``, and it is read and checked before anything is fitted and again for the record, sealed or not.
    The entry holds what each name declares, with the windows it leaves out, the table's version, the split's
    fingerprints it was written for, and what the study recorded of how it was built.

    Raises
    ------
    ValueError
        The split has no table of its controls' windows, or no frozen matched sets; the table was written for another
        split, or its gate refuses it; it holds no windows of that name for the task's labelling, or only ones that
        other windows' comparisons leave out.
    """
    from riseup.models.experiment import CONTROL_WINDOWS_FIELD
    from riseup.preprocessing.outcomes import control_windows as windows_table
    from riseup.preprocessing.outcomes import split_files

    names = plan.spec.novelty.get(CONTROL_WINDOWS_FIELD)
    if names is None:
        return None
    labelling = plan.spec.task.labelling
    try:
        frozen = split_files.read_frozen_split(plan.root, plan.spec.task.split, filesystem=plan.filesystem)
        table = windows_table.read_control_windows(plan.root, frozen, filesystem=plan.filesystem)
        rows = table.of(labelling, names)
    except (FileNotFoundError, ValueError) as error:
        raise ValueError(f"{CONTROL_WINDOWS_FIELD}: {error}") from error
    declared = {name: table.windows[name] for name in names}
    left_out = sorted({d.left_out for d in declared.values() if d.left_out is not None})
    return declared, rows, {
        "says": CONTROL_WINDOWS_NOTE, "labelling": labelling, "version": table.version, "split": table.split,
        "assignment_hash": table.assignment_hash, "matching_hash": table.matching_hash, "source": table.source,
        "windows": {name: d.to_dict() for name, d in declared.items()},
        "left_out": {name: table.windows[name].to_dict() for name in left_out}}


def _reading_settings(plan, names: t.Iterable[str]) -> dict[str, str]:
    """The settings' fingerprint (``outcomes.other_events.SETTINGS_KEY``) each reading's labelling's catalogue entry
    records, by reading name, for the readings whose entry records one (the event-free labelling's, built from the
    other-events tables): carried into the record's ``reading_pairs``, never compared."""
    from riseup.preprocessing.outcomes import labels, other_events

    catalogue = labels.read_catalogue(plan.root, filesystem=plan.filesystem)
    out = {}
    for name in names:
        settings = (labels.catalogue_entry(catalogue, name.split(":")[0]) or {}).get(other_events.SETTINGS_KEY)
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
    """A reading's layout with its pairs placed (:func:`_reading_pairs`) against ``units``' cold spans and its
    controls those matched to its starts, so a start the reading leaves out takes its control with it. A control
    that is not cold throughout its start's hot days loses the pair and stays a control: its other cold days still
    count in the false alarms, as they do in the task's own reading. A reading none of whose starts holds a pair has
    no control where the split holds matched sets (:data:`NO_CONTROLS`), and is as given where it holds none
    (:data:`TASK_CONTROLS`)."""
    matched, _, entry = (reading_pairs or {}).get(name, (None, False, None))
    if matched is None:
        if (entry or {}).get("controls") == NO_CONTROLS:
            return dataclasses.replace(lay, controls=np.zeros(lay.n_people, dtype=bool))
        return lay
    lay = lay.with_pairs(matched, units)
    mask = np.zeros(lay.n_people, dtype=bool)
    mask[lay.pairs.control] = True
    refused = lay.pairs.refused_control
    mask[refused[refused >= 0]] = True
    return dataclasses.replace(lay, controls=mask)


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
    strict budget's under ``stratum`` ``all``, the lenient's and each secondary budget's under ``budget=<b>`` (its
    value; the record's detector entry names it, ``budget_names``). Counts: the subset's people, its cases and its
    controls with a cold day."""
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
                 reading_cold: t.Mapping[str, pd.DataFrame] | None = None, main: bool = False,
                 groups_in: tuple[dict[str, dict], pd.DataFrame] | None = None,
                 care_in: tuple[dict[str, str], pd.DataFrame] | None = None,
                 windows_in: tuple[dict[str, t.Any], pd.DataFrame] | None = None) -> dict[str, t.Any]:
    """One rung's part of the record (:func:`score_and_record`): its chosen detector, its readings, aligned table,
    curve and post-hoc readings on every subset of ``subsets_in`` (:func:`subsets_read`, the seal applied), its rows
    of leaderboard (b), and for each of its stream rounds the score contrast and the diagnostics
    (``analysis.novelty.diagnostics``: the contrasts, aligned outputs and calendar of every daily score on every
    round and of every feature and domain score on the rounds sharing the chosen round's gate, one a window; every
    round's own detector read; the null maximum's draws; the replication's choice on ``task_fit``). Reads only that
    rung's rounds, so the rungs are recorded in parallel processes. ``main``: this is the main detector's chosen rung
    (:func:`main_detector`), whose measures hold the conclusion and, on ``task_evaluate``, are described by group where
    ``groups_in`` gives the groupings and the people's columns (:func:`start_groups`), with its controls read apart by
    their care where ``care_in`` gives the rules and the table (:func:`control_groups`); on every subset read, its
    alarms are read in the controls' windows where ``windows_in`` gives them (:func:`control_windows`).

    Memory holds one round's ``scores`` rows (of the people read only, :func:`_people_read`), one subset's layout
    (one host's for the diagnostics; a reading with a label file of its own, :func:`_reading_cold`, is read on a
    layout of its own, built after the subset's is let go) and one block of ``feature_scores`` parts at a time; the
    replication's ``task_fit`` calibration runs after the host is let go.
    """
    import json
    import time

    from riseup.analysis import experiment as analysis_experiment
    from riseup.analysis.io import results as results_store
    from riseup.analysis.novelty import calibrate, diagnostics, groups, layout, measures, readings
    from riseup.models.io import runs
    from riseup.models.novelty import experiment as novelty_experiment
    from riseup.models.novelty import scorer

    started = time.perf_counter()
    spec = plan.spec
    rung = next(r for r in spec.rungs if r.name == rung_name)
    scoring = NoveltyScoring(plan, rung.alarm_grid)  # rebuilt in this process from the plan and the rung's grid
    boot = {"bootstrap_n": int(spec.bootstrap["n"]), "seed": int(spec.bootstrap["seed"]),
            "alpha": analysis_experiment.ALPHA}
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
    if scoring.downstream.secondary:
        # Each budget's name beside its threshold, so the rows of a secondary budget, which carry its value, are read
        # by name; only where the experiment names a secondary budget, so a record without one keeps its form.
        names = calibrate.budget_names(spec.novelty["budget"])
        detector["budget_names"] = {f"{k:g}": name for k, name in names.items()}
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
        found = measures.read(lay, det, subset=label, population=population, main=main, **boot)
        tables["measures"].append(found.rows.assign(rung=rung_name))
        measured[label] = found
        # Each sensitivity labelling re-read at the chosen detector's two thresholds: its starts, its
        # pairs, and its controls the controls of those pairs (a start it leaves out takes its control with it,
        # whichever sets pair it). A selection of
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
        if main and windows_in is not None:
            tables["measures"].append(measures.by_control_windows(lay, det, windows_in[1], windows_in[0], subset=label,
                                                                  **boot).assign(rung=rung_name))
        # The development diagnostics: out of the headline and leaderboard (b).
        table = readings.read(lay, det, subset=label, readings={n: p.starts for n, p in placed.items()},
                              reset_after_days=int(spec.task.unit.reset_after_days), **boot)
        tables["readings"].append(table.assign(rung=rung_name))
        tables["aligned"].append(readings.aligned(lay, det, subset=label, **boot).assign(rung=rung_name))
        curve = measures.curve(lay, det, subset=label)
        tables["curve"].append(curve.assign(rung=rung_name))
        if label == SEALED_SUBSET:
            # The thresholds were set on the development set: whether each budget was kept on this one.
            tables["measures"].append(measures.budgets_kept(found.rows, curve, det).assign(rung=rung_name))
            if main and groups_in is not None:
                placed_in = groups.of_starts(lay.starts, groups_in[1], groups_in[0])
                tables["measures"].append(measures.by_start_group(lay, det, placed_in, subset=label, **boot)
                                          .assign(rung=rung_name))
            if main and care_in is not None and lay.pairs is not None and len(lay.pairs):   # none placed: no chance
                tables["measures"].append(measures.by_control_group(lay, det, care_in[1], care_in[0], subset=label,
                                                                    **boot).assign(rung=rung_name))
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
            own_lay, own_cold = _reading_layout(rows, subsets, starts, known, cold, outputs=outputs_of[run_id],
                                                records=plan.task_units.state.events["anchors"])
            tables["measures"].append(measures.read(_paired(own_lay, reading_pairs, name, own_cold), det,
                                                    subset=label, reading=name, **boot).rows.assign(rung=rung_name))
            del own_lay, own_cold
    # Every round, the chosen one first so its rows are let go before another round is read; recorded in the
    # rung's round order.
    stream = list(entry["rounds"].get("stream") or [])
    chosen_gate = _round_setting(plan, run_id).get("gate")
    host_list = diagnostics.hosts(subsets_in)
    selection = development_label(plan)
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
            configurations=grid, chosen=chosen, selection_label=selection,
            quiet_period=int(scoring.downstream.quiet_period), bootstrap_n=boot["bootstrap_n"], seed=boot["seed"],
            alpha=boot["alpha"])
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
                               quiet_period=int(scoring.downstream.quiet_period),
                               band=diagnostics.position_bands(select_layout))
    weights = diagnostics.part_weights(select_layout, part, int(boot["bootstrap_n"]), seed=int(boot["seed"]),
                                       what="novelty-replication")
    read = diagnostics.read_alarms(select_layout, al, part, quiet_period=int(scoring.downstream.quiet_period),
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

    from riseup.analysis import experiment as analysis_experiment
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
    choice["says"] = _what_a_choice_says(choice)
    choices = detector_choices(plan, outcome, scores=scores, overall=choice)
    marks = detector_marks(choices, rungs, protocol=spec.protocol)
    readings_in = _reading_inputs(plan)
    reading_cold = _reading_cold(plan)
    record = dict(outcome.record)
    analysis_id = results_store.compute_experiment_id(record)  # what was asked of which data: the seal is in none of it
    # This run chose anew when no record held its choice, or when a round was fitted (and so searched) again; and,
    # below, when the choice it reaches is not the recorded one (a rescore that searched or calibrated again).
    recorded = None
    if results_store.experiment_exists(plan.root, analysis_id, filesystem=plan.filesystem):
        previous = results_store.read_record(plan.root, analysis_id, filesystem=plan.filesystem)
        recorded = choice_of(previous.get("novelty") or {}, previous.get("overall_choice"))
    new_choice = recorded is None or "fitted" in set(outcome.jobs["state"].astype(str))
    seal = evaluate_seal(plan, analysis_id, record, new_choice=new_choice)
    subsets_in = subsets_read(plan, sealed=seal["sealed"])
    development = development_label(plan)
    wanted = [s for _, subsets in subsets_in for s in subsets]
    matched_in, pairs_entry = _matched(plan, wanted)  # the subsets read
    reading_pairs = _reading_pairs(plan, readings_in, wanted)
    population = _population(plan)
    events_in, events_entry = _other_events(plan)
    described = start_groups(plan)
    groups_in = None if described is None else described[:2]
    by_care = control_groups(plan)
    care_in = None if by_care is None else by_care[:2]
    in_windows = control_windows(plan)
    windows_in = None if in_windows is None else in_windows[:2]
    reading_settings = _reading_settings(plan, reading_pairs)
    jobs = [(rung_name, entries[0], marks[next(r for r in spec.rungs if r.name == rung_name).base])
            for rung_name, entries in outcome.record["runs"].items()]
    main = main_detector(spec, choices)
    is_main = [main is not None and next(r for r in spec.rungs if r.name == name).base == main["rung"]
               for name, _, _ in jobs]
    n_processes = record_processes(plan, len(jobs))
    if n_processes == 1:
        parts = [_record_rung(plan, name, entry, mark, readings_in, subsets_in, matched_in, population, reading_pairs,
                              events_in, reading_cold, concludes, groups_in, care_in, windows_in)
                 for (name, entry, mark), concludes in zip(jobs, is_main)]
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_processes) as pool:
            parts = list(pool.map(_record_rung, *zip(*[(plan, name, entry, mark, readings_in, subsets_in, matched_in,
                                                          population, reading_pairs, events_in, reading_cold,
                                                          concludes, groups_in, care_in, windows_in)
                                                         for (name, entry, mark), concludes in zip(jobs, is_main)])))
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
    if not new_choice and choice_of({"detectors": detectors, "detector_choices": choices}, choice) != recorded:
        # Nothing was fitted, yet the choice is not the recorded one (the search or the calibration ran again, under
        # another rule or without its stored entries): a new choice, refused after an unsealing unless allowed.
        seal = evaluate_seal(plan, analysis_id, record, new_choice=True)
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
        compared = measures.compare(found, named, subset=label, alpha=analysis_experiment.ALPHA)
        if len(compared):
            tables["comparisons"].append(compared.assign(rung="comparison"))
    results = pd.DataFrame(results_rows, columns=schema.EXPERIMENT_RESULT_COLUMNS).astype(
        schema.EXPERIMENT_RESULT_DTYPES)
    paired = pd.DataFrame(columns=schema.paired_columns("classes")).astype(schema.paired_dtypes("classes"))
    trials = shown_trials(leaderboard.trials_table(pipeline._search_records(plan, outcome),
                                                   filesystem=plan.filesystem))
    record["ties"] = leaderboard.ties(trials)
    record["overall_choice"] = choice
    record["balance"] = {"none": "no balance report: a novelty experiment reads starts and cold days, not units"}
    record["notes"] = [UNDEFINED_NOTE]
    # Outside the identity: each rung's chosen detector, and what the readings are read on.
    record["novelty"] = {**record.get("novelty", {}), "detectors": detectors,
                         "detector_choices": choices, "detector_rule": novelty_experiment.DETECTOR_RULE,
                         "main_detector": main,
                         **({} if described is None else {"start_groups": described[2]}),
                         **({} if by_care is None else {"control_groups": by_care[2]}),
                         **({} if in_windows is None else {"control_windows": in_windows[2]}),
                         "subsets": [label for label, _ in subsets_in], "evaluate": seal,
                         "development": {"subset": development,
                                         "task_sets": list(plan.novelty.selection_subsets),
                                         "says": None if development == plan.novelty.selection_label
                                         else DEVELOPMENT_NOTE},
                         "store": store_entry(plan),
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
    # Stamped here, so the tables returned hold the id the files written hold.
    stamped = results_store.stamp_experiment_id({"results": results, "paired": paired, "trials": trials}, analysis_id)
    results, paired, trials = stamped["results"], stamped["paired"], stamped["trials"]
    where = results_store.write_experiment(plan.root, analysis_id, record, results, paired, trials=trials,
                                           overwrite=overwrite, filesystem=plan.filesystem,
                                           novelty=novelty_tables)
    kept.record_experiment(plan, outcome, analysis_id)
    return {"analysis_id": analysis_id, "written_to": str(where), "results": results, "paired": paired,
            "balance": None, "trials": trials, "ties": record["ties"], "control_readings": [], "control_flags": [],
            "permutation_p_values": [], "overall_choice": choice, "detector_choices": choices,
            "novelty": novelty_tables, "main_detector": main,
            "score_contrast": contrasts, "evaluate": seal, "store": record["novelty"]["store"],
            "development": record["novelty"]["development"]}
