"""Load, plan, fit and score one experiment: ``models`` for the fits, ``analysis`` for the claims.

The package docstring says why this sits above both. What happens, in order:

1. :func:`load` -- ``models.experiment.load_experiment`` reads and checks the
   spec, then :func:`check_scoring` refuses, before anything is fitted, what
   ``analysis`` would refuse after.
2. :func:`prepare` -- ``models.experiment.plan_experiment``: the units, the
   rounds and their run ids, every read priced. Fits nothing. Then
   :func:`check_before_fitting` refuses what this computer cannot do: a path
   too long for it, a network's device it lacks, a network's arrays above
   the memory limit; and a ``CalibratedClassifierCV`` rung whose folds cannot
   divide the people of a fit it may make.
3. :func:`run_rounds` -- ``models.experiment.run_experiment`` fits every round
   of every (rung, outer round) not yet complete, into the run tree under
   ``runs/`` (``models.io.runs``). ``models`` imports nothing from
   ``analysis``, so four of ``analysis``'s functions are lent to it as
   callables: :func:`_selection_scorer` (``selection_scorer(names) -> (fn,
   directions)``: the target and every tracked metric on a round's selection
   data, what ``metrics.json`` holds, a search ranks by and an array model
   stops early on), :func:`_round_threshold` (a round's threshold under
   ``train_prevalence`` or ``tuned``), :func:`_row_reducer` (each round's
   scored rows reduced to one per scoring key as soon as they are built) and
   :func:`_cluster_mapper` (a clustering task's positive cluster among a
   round's selection keys, where the task has a positive class).
   The run's options (``models.experiment.ExperimentOptions``) and the trial
   contexts' factory (:func:`recording_factory`: each round fitted records its
   history, TensorBoard events and, with ``--wandb``, its W&B run) travel
   with it.
4. :func:`record` -- :func:`score_and_record` makes the overall choice across
   the rungs on the selection data (:func:`overall_choice`), hands the scored
   rows to ``analysis.experiment.evaluate`` with leaderboard (b)'s marks and
   writes the record under ``analysis/<analysis_id>/``, then calls
   ``models.kept.record_experiment`` with its ``analysis_id``; an experiment
   already recorded is refused (:class:`AlreadyRecorded`) unless it is
   overwritten or rescored, the scoring models its rounds kept
   (``--keep-scoring-models``) claimed under its id first
   (``models.kept.record_scoring``).

:func:`run` is the four in one call, with :func:`check_before_fitting`. Nothing here prints: the runner
(``riseup.run.experiment``) prints the plan and maps each exception to its exit
code.

What it writes
--------------
Fit rounds in the run tree under ``runs/`` (``models.fit``) and the record
under ``analysis/`` (``analysis.io.results``), which points at the rounds it
read. Both are individual-level: nothing here leaves the governed
environment except through an explicit export step.
"""

from __future__ import annotations

import dataclasses
import pathlib
import typing as t

from riseup.preprocessing.outcomes import splits as split_rules

__all__ = [
    "APPLY_NO_POLICY",
    "AlreadyRecorded",
    "CONTROL_METRICS",
    "CONTROL_READING",
    "ExperimentRun",
    "NO_BALANCE_REPORT",
    "NO_BALANCE_REPORT_VALUE",
    "NOTHING_CHOSEN",
    "NothingChosen",
    "NotScored",
    "RescoreRefused",
    "SELECTION_DATA",
    "SpecRefused",
    "UNDECIDED_VOTE",
    "UNSCORED_APPLY",
    "apply_marks",
    "check_rescore",
    "check_before_fitting",
    "check_scoring",
    "choice_rungs",
    "experiment_id",
    "grouping_frame",
    "grouping_states",
    "load",
    "network_memory",
    "nothing_chosen",
    "overall_choice",
    "prepare",
    "read_controls",
    "record",
    "reference_rungs",
    "recording_factory",
    "run",
    "run_rounds",
    "rung_role",
    "score_and_record",
    "without_a_model",
]

def _search_records(plan, outcome) -> dict[str, list]:
    """Each rung's search records (paths), from the record's ``runs`` entries, in the record's order."""
    from riseup.models.io import runs

    out: dict[str, list] = {}
    for rung, entries in outcome.record["runs"].items():
        found = [runs.search_path(plan.root, e["search"]) for e in entries if e.get("search")]
        if found:
            out[rung] = found
    return out


#: :func:`record`'s result for an ``apply`` experiment with no scored rows (a root without labels, or kept models
#: that may be scored over nobody there): nothing scored, nothing
#: recorded (its ``ties``, the controls' empty readings, flags and p-values, and ``applications`` are added
#: per call).
UNSCORED_APPLY: dict[str, t.Any] = {"analysis_id": None, "written_to": None, "results": None, "paired": None,
                                    "balance": None, "trials": None}


#: What the record says in place of a balance report for a task with no positive class.
NO_BALANCE_REPORT: str = "no balance report: it needs a positive class"

#: What a clustering task with no labelling's record says in place of a balance report.
NO_BALANCE_REPORT_UNLABELLED: str = ("no balance report: it compares a positive class with the rest, and a clustering "
                                     "task with no labelling has no class")

#: What the record says in place of a balance report for a value task: the report
#: compares the calendar inputs of a case class with the rest, and a number has no class.
NO_BALANCE_REPORT_VALUE: str = ("no balance report: it compares a positive class with the rest, and a value task "
                                "has no class")


#: Why an aggregation that needs a threshold (``majority_vote``) is refused without a ``fixed`` threshold policy:
#: a vote compares each unit's score with a cut-off the experiment states, and a cut-off set from the data
#: (``train_prevalence``, ``tuned``) is not offered for a vote.
UNDECIDED_VOTE: str = (
    "aggregation {method!r} compares each unit's score with a cut-off, and takes that cut-off only as a fixed "
    "value the experiment states: give metrics.threshold_policy as {{\"policy\": \"fixed\", \"value\": <cut-off>}} "
    "(a cut-off set from the data, train_prevalence or tuned, is not offered for a vote), or use "
    "'mean_probability', the headline aggregation, in level_aggregation.units")

#: Why a metric reading a probability is refused under a vote: a key's score is then the share of its units at or
#: above the cut-off, a score and not a probability forecast, so it is read as a model giving scores alone is
#: (``analysis.metrics.registry.Metric.needs_probability``: the calibration family).
_VOTE_READS_NO_PROBABILITY: str = (
    "aggregation {method!r} scores each {level} by the share of its units at or above the cut-off, which is not a "
    "probability, and metric(s) {metrics} read a probability (the Brier score, the log loss and the other "
    "calibration metrics are defined on probabilities): drop them from {where}, or use 'mean_probability' in "
    "level_aggregation.units. The ranking metrics (auroc, auprc) and the metrics at the cut-off stay")

#: Why no threshold policy applies under ``apply``, so a metric computed at a threshold is refused there
#: (``analysis.experiment.check_metrics``' reason): an applied model decides by the rule kept with it.
APPLY_NO_POLICY: str = (
    "protocol 'apply' takes no threshold policy, since each kept model decides by the decision rule kept with "
    "it, which its application records; report metrics that read the scores (auroc, brier, ...)")


class SpecRefused(ValueError):
    """An experiment spec that cannot run as written, or whose scoring ``analysis`` would refuse."""


class RescoreRefused(ValueError):
    """Rescoring asked for while some round of the experiment is not complete, or together with ``overwrite``: a
    rescore never fits."""


class NotScored(ValueError):
    """``analysis`` refused the scored rows; the fit runs are written and will be reused."""


#: :class:`NothingChosen`'s message: ``where`` (``"the one round"``, ``"round 1"``), the selection ``data`` in
#: the record's words (:data:`SELECTION_DATA`), and each competing model's ``reasons`` (``<rung>: <reason>``,
#: joined by ``"; "``).
NOTHING_CHOSEN: str = ("in {where}, no model could be scored on the selection data ({data}), so nothing can be chosen "
                       "there and the experiment stops: {reasons}. Every round fitted is kept, and running the same "
                       "command again reuses it")


class NothingChosen(NotScored):
    """A round in which no competing model could be scored on the selection data: nothing can be chosen there.

    Raised after every round is fitted, once the overall choice is read and before anything is scored, so no
    record is written and the fitted rounds are kept for a rerun. Each model failing alone in a round is not
    chosen there and the experiment goes on (``models.fit.NotChosen``); all of them failing in one round stops it,
    as scikit-learn's search raises when every candidate's fit failed.
    """


class AlreadyRecorded(Exception):
    """The experiment is already recorded: rescoring or overwriting redoes it.

    Attributes
    ----------
    analysis_id : str
    outcome : models.experiment.ExperimentOutcome
        What the rounds produced (every fit run is complete), for a caller that
        reports it.
    """

    def __init__(self, analysis_id: str, outcome: t.Any, where: str) -> None:
        super().__init__(f"experiment {analysis_id} is already recorded under {where}")
        self.analysis_id = analysis_id
        self.outcome = outcome


@dataclasses.dataclass
class ExperimentRun:
    """What :func:`run` did.

    Attributes
    ----------
    plan : models.experiment.ExperimentPlan
    outcome : models.experiment.ExperimentOutcome
    scored : dict
        :func:`score_and_record`'s result: ``analysis_id``, ``written_to``,
        ``results`` (leaderboard (b), marked), ``paired``, ``balance``,
        ``trials`` (leaderboard (a), or ``None``), ``ties``,
        ``control_readings``, ``control_flags``, ``permutation_p_values``
        (:func:`read_controls`) and ``overall_choice`` (``None`` under
        ``apply``).
    """

    plan: t.Any
    outcome: t.Any
    scored: dict[str, t.Any]


# --- what analysis lends models ------------------------------------------------------


def _row_reducer(method: str, level: str, target_kind: str = "classes", threshold: float | None = None) -> t.Callable:
    """Each round's scored rows to one row per scoring key (per set membership), as soon as they are built.

    ``analysis.aggregate.aggregate`` over ``aggregate.aggregation_key(level)``:
    one row per (rung, reading, fold, set) and person at ``participant``, per
    person and session at ``session``, per person and occasion at
    ``occasion``. The result is put back on the scored-rows contract: the
    scoring key kept, the unit dates null (a reduced row), ``session_id`` null
    when the level reduces past it, ``occasion_id`` kept at ``session`` (a
    session lies in at most one occasion) and null at ``participant``, and
    ``label_state`` re-attached as the group's first in sorted order. That last
    is safe because ``tasks.units.build_units`` refuses a scoring-key group
    whose states a report group splits, so every state a group holds puts
    it in the same report-group strata. ``evaluate``'s own aggregation of the
    result is then the identity. This keeps the long unit-level table from ever
    being held for a whole experiment.

    A group (per ``output``) with rows but no scorable one -- a unit the rung
    did not predict -- is carried as one row with a missing ``value`` rather
    than dropped, so ``evaluate`` counts its people in the ``n_unscored`` rows
    exactly as it does on unreduced rows (``analysis.aggregate.unscored``).
    Where every group is scored the result is what ``aggregate`` alone gives.

    A ``value`` task's rows (``target_kind``) carry ``target_value`` in place
    of ``label_state`` and ``target``: it is one number per scoring key (the
    units' rule), re-attached as the group's first, and the result is on the
    value form of the contract (``models.schema.scored_row_columns``). A
    clustering task with no labelling (``none``) carries no target to re-attach.

    ``threshold`` is the cut-off an aggregation deciding at one takes
    (``majority_vote``: each row's value is then the share of its rows at or
    above it). The runner lends no reducer under a vote (:func:`run_rounds`),
    since ``evaluate`` takes the vote itself; a reader rebuilding a vote
    experiment's per-key scores passes the experiment's fixed cut-off
    (``experiments.readers.scored_rows``).
    """
    import pandas as pd

    from riseup.analysis import aggregate as aggregation
    from riseup.models import schema

    key = list(aggregation.aggregation_key(level))
    classes = target_kind == "classes"
    # At session level a session's occasion is one value (a session is in at most one
    # occasion of the label file), so the reduced row keeps it; a coarser level drops it.
    # A clustering task with no labelling (target kind ``none``) carries no target column at all.
    kept = ((["label_state"] if classes else ["target_value"] if target_kind == "value" else [])
            + (["occasion_id"] if level == "session" else []))
    columns, dtypes = schema.scored_row_columns(target_kind), schema.scored_row_dtypes(target_kind)

    def reduce(rows):
        people = aggregation.aggregate(rows, method=method, level=level, threshold=threshold)
        lost = _unscored_groups(rows, people, key)
        if len(lost):
            people = pd.concat([people, lost], ignore_index=True)
        if kept:
            ordered = rows.sort_values("label_state") if classes else rows
            states = ordered.groupby(key, dropna=False, observed=True, sort=False)[kept].first().reset_index()
            people = people.drop(columns=[c for c in kept if c in people.columns]).merge(states, on=key, how="left")
        for column in ("session_id", "occasion_id", "window_start", "window_end"):
            if column not in people.columns:
                people[column] = pd.NA
        return people[columns].astype(dtypes)

    return reduce


def _unscored_groups(rows, scored, key: list[str]):
    """The (scoring key, ``output``) groups of *rows* that *scored* lacks, one row each, ``value`` missing.

    Each carries its group's :data:`analysis.aggregate.CARRIED_COLUMNS` (its
    first row's; they are one fact per group, as ``aggregate`` checks on the
    scored ones). Empty when every group is scored.
    """
    import numpy as np

    from riseup.analysis import aggregate as aggregation

    keys = [*key, "output"]
    carried = [c for c in aggregation.CARRIED_COLUMNS if c in rows.columns and c not in key]
    groups = rows.groupby(keys, dropna=False, observed=True, sort=True)[carried].first().reset_index()
    seen = scored[keys].assign(_scored=True)
    groups = groups.merge(seen, on=keys, how="left")
    lost = groups.loc[groups["_scored"].isna(), [*keys, *carried]].reset_index(drop=True)
    return lost.assign(value=np.nan, n_rows=0)


def _selection_scorer(task_kind: str, task_level: str, *, level: str, positive_class: str | None,
                      aggregation: str = "mean_probability") -> t.Callable:
    """The lent scorer: ``selection_scorer(names) -> (fn, directions)``, ``analysis.selection.scores`` bound.

    ``fn(rows, *, threshold=None) -> {name: value}`` scores one part's rows
    (one rung's unmatched scored rows) by every metric of ``names`` at the
    experiment's selection ``level``, the task's level and kind, positive
    class and unit aggregation bound here -- so what a model is chosen on and
    what it is judged on are one computation (``analysis.selection``). A
    threshold metric is scored only at the ``threshold`` the fit passes (it
    knows its fit people under ``train_prevalence``; ``fixed`` gives its
    value): without one it is left out of the result, never scored per trial.
    ``directions`` maps each name to ``"max"`` or ``"min"``,
    from the metric registry, never from the user. How the task's level
    reaches a fit (``models.fit``) without entering ``RunSpec``, whose fields
    are hashed.

    Raises
    ------
    ValueError
        ``selection_scorer`` given a name no metric of the task's kind has
        (naming it).
    """
    import functools

    from riseup.analysis import selection
    from riseup.analysis.metrics import get_metric
    from riseup.experiments import gate

    scores = functools.partial(selection.scores, level=level, task_level=task_level, task_kind=task_kind,
                               positive_class=positive_class, aggregation=aggregation)

    def selection_scorer(names: t.Sequence[str]):
        names = list(dict.fromkeys(names))
        metrics = {}
        for name in names:
            try:
                metrics[name] = get_metric(name, task_kind)
            except (KeyError, ValueError) as error:
                raise ValueError(f"metric {name!r} cannot score a {task_kind} task's selection data: "
                                 f"{gate.message(error)}") from error

        def fn(rows, *, threshold: float | None = None) -> dict[str, float]:
            # One pass over the rows for every metric: each value is what selection.score gives it alone.
            # Left out, as a threshold metric without a threshold is: a metric read against another rung's
            # predictions (Metric.reference_model, skill), which a round's selection data do not hold;
            # and a model-reported one (a clustering's label-free criteria), which the fitted model computes on the
            # features and the round merges in (models.fit).
            asked = [name for name, metric in metrics.items()
                     if (threshold is not None or not metric.needs_threshold)
                     and metric.reference_model is None and not metric.model_reported]
            values = scores(rows, metrics=asked, threshold=threshold) if asked else {}
            return {name: float(values[name]) for name in asked}

        directions = {name: "max" if metric.greater_is_better else "min" for name, metric in metrics.items()}
        return fn, directions

    return selection_scorer


def _cluster_mapper(spec) -> t.Callable | None:
    """``(rows) -> j``: the cluster with the largest share of the positive class among a round's selection keys
    (``analysis.clustering.positive_cluster``), lent to ``models`` for a clustering
    task with a positive class; ``None`` otherwise."""
    if not spec.task.clustering or spec.task.positive_class is None:
        return None
    from riseup.analysis import clustering

    def mapper(rows):
        unmatched = rows.loc[(rows["analysis"] == "unmatched").to_numpy(dtype=bool)]
        return clustering.positive_cluster(clustering.key_table(unmatched, level=spec.task.level),
                                           positive_class=spec.task.positive_class)

    return mapper


def grouping_states(plan, *, byte_budget: int | None = None, force_full_read: bool = False):
    """Each grouping's per-unit states over the task's units: name -> frame.

    The task's own labelling first (where it has one), then every name the
    experiment's ``groupings`` lists, each read from the root
    (``preprocessing.outcomes.labels.read_labelling``) and placed on the units
    by ``models.tasks.units.unit_states``; each frame holds the scoring key's
    columns of the task's level and ``state``. What :func:`score_and_record`
    hands ``analysis.clustering`` (``overlap``).
    """
    from riseup.models.tasks import units as task_units

    task = plan.spec.task
    units = plan.task_units.units
    if plan.task_units.occasions is not None:
        units = task_units.with_occasions(units, plan.task_units.occasions)
    names = ([task.labelling] if task.labelled else []) + [g for g in plan.spec.groupings if g != task.labelling]
    return {name: grouping_frame(plan.root, name, units, level=task.level, filesystem=plan.filesystem,
                                 byte_budget=byte_budget, force_full_read=force_full_read)
            for name in names}


def grouping_frame(root, name: str, units, *, level: str, filesystem=None, byte_budget: int | None = None,
                   force_full_read: bool = False):
    """One label file placed on a task's units as a grouping: the scoring key's columns of ``level`` and
    ``state``, one row per unit (``<NA>`` where the unit carries no state). The one definition, read by
    :func:`grouping_states` for an experiment's groupings and by ``riseup.experiments.readers`` and
    ``riseup.experiments.cluster_comparisons`` for any label file a reader picks after the fact. Its ``attrs``
    carry the file's categories in the order its rows first hold them (``analysis.clustering.CATEGORY_ORDER_ATTR``,
    ``outcomes.labels.Labelling.category_order``): the default reference of the case-control readings
    (``analysis.clustering.default_reference``).

    Raises
    ------
    FileNotFoundError
        No label file of that name.
    ValueError
        A value label file (a number per key): a grouping is a partition into states.
    """
    from riseup.analysis import clustering
    from riseup.models import schema
    from riseup.models.tasks import units as task_units
    from riseup.preprocessing.outcomes import labels

    labelling = labels.read_labelling(root, name, filesystem=filesystem, byte_budget=byte_budget,
                                      force_full_read=force_full_read)
    if labelling.kind != "state":
        raise ValueError(f"grouping {name!r} is a value label file (a number per key): a grouping is a partition "
                         "into states, so a value is banded into states first: name a state label file")
    frame = units[schema.scoring_key(level)].copy()
    frame["state"] = task_units.unit_states(units, labelling.rows, mode=labelling.mode).to_numpy()
    frame.attrs[clustering.CATEGORY_ORDER_ATTR] = labelling.category_order
    return frame


def _clustering_record(plan, outcome, sides, states) -> dict[str, t.Any]:
    """A clustering experiment's readings beside its results.

    Per rung, scored side and fold: the enrichment of each cluster in each of
    the task's classes (only where the task names a representative sample,
    as ``analysis.clustering.overlap`` reads it: under case-control a share
    moves with the sampling fractions), Cramér's V between cluster and person (where a person
    holds several keys) and between cluster and "any value imputed", and one
    overlap table per grouping (``analysis.clustering.overlap``, no interval:
    the results table holds the intervals). Plus ``validated: false`` for a
    task with no labelling, the descriptive mark, and
    ``agreement_level``: whose row AMI and ARI read, once per person whatever
    the task's level (``analysis.clustering.AGREEMENT_LEVEL``).
    Exact counts, individual-level aggregates, recorded with the
    experiment.
    """
    from riseup.analysis import clustering
    from riseup.models import schema

    spec = plan.spec
    task = spec.task
    imputed = (outcome.clustering or {}).get("imputed") or {}
    key = schema.scoring_key(task.level)
    representative = clustering.representative_flag(task.representative)
    # A permutation control permutes the task's classes alone, so its groupings would read its fit again.
    controls = {r.name for r in spec.rungs if r.permute_targets is not None}
    readings, overlaps = [], []
    for rows, _, _, subset in sides:
        for rung in dict.fromkeys(rows["rung"].astype(str)):
            for fold in sorted(set(rows.loc[rows["rung"] == rung, "fold"].astype(int))):
                part = rows.loc[(rows["rung"] == rung).to_numpy() & (rows["fold"].astype(int) == fold).to_numpy()]
                table = clustering.key_table(part, level=task.level)
                scored = table.loc[table[schema.ASSIGNMENT_OUTPUT].notna()]
                assigned = scored[schema.ASSIGNMENT_OUTPUT].astype("int64").to_numpy()
                entry = {"rung": rung, "task_set": subset, "fold": int(fold), "n_keys": int(len(scored)),
                         "n_clusters_used": int(len(set(assigned.tolist())))}
                if task.labelled and representative is not None and len(scored):
                    # A share moves with the sampling fractions: none under case-control, as overlap reads none.
                    entry["enrichment"] = clustering.enrichment(assigned, scored["target"].astype(str).to_numpy())
                if task.level != "participant":
                    entry["cramers_v_person"] = clustering.cramers_v(assigned,
                                                                     scored[schema.CV_GROUP_KEY].astype(str))
                flags = imputed.get(rung)
                if flags is not None and len(scored):
                    joined = scored[key].astype("string").merge(flags.astype({c: "string" for c in key}), on=key,
                                                                how="left")
                    entry["cramers_v_imputed"] = clustering.cramers_v(
                        assigned, joined["any_imputed"].fillna(False).astype(bool).to_numpy())
                readings.append(entry)
                for name, frame in ({} if rung in controls else states).items():
                    reading = clustering.overlap(part, frame, level=task.level, representative=representative)
                    overlaps.append({"grouping": name, "rung": rung, "task_set": subset, "fold": int(fold),
                                     **reading.record()})
    out: dict[str, t.Any] = {"readings": readings, "groupings": overlaps,
                             "agreement_level": clustering.AGREEMENT_LEVEL}
    if not task.labelled:
        out["validated"] = False
    if spec.protocol == "descriptive":
        out["descriptive"] = clustering.DESCRIPTIVE_MARK
    return out


def _round_threshold(spec) -> t.Callable | None:
    """``(fit_units, tune_rows) -> threshold`` for the ``train_prevalence`` and ``tuned`` policies.

    ``train_prevalence``: the positive class's share of the round's fit folds'
    scoring keys (people at ``participant``, sessions at ``session``);
    ``tuned``: the cut-off maximising the policy's objective on the tuning
    fold's scores at the task's level. Both through ``analysis.thresholds``,
    so each rule has one definition.
    """
    from riseup.analysis import thresholds
    from riseup.models import schema

    policy = thresholds.parse_policy(spec.metrics.get("threshold_policy"))
    if policy is None or policy.policy == "fixed":
        return None
    positive = spec.task.positive_class
    level = spec.task.level
    columns = schema.scoring_key(level) + ["target"]

    def threshold(fit_units, tune_rows):
        if policy.policy == "train_prevalence":
            return thresholds.train_prevalence_threshold(fit_units[columns], positive_class=positive, level=level)
        return thresholds.tune_threshold(tune_rows, positive_class=positive, objective=policy.objective,
                                         aggregation=spec.unit_aggregation, level=level)

    return threshold


# --- what analysis would refuse, refused first ----------------------------------------


def check_scoring(spec) -> None:
    """Refuse, before anything is fitted, what ``analysis`` would refuse after: an unknown or
    inapplicable metric, a malformed threshold policy, an unknown aggregator, a
    prevalence-dependent metric on a task with no representative sample.

    An aggregation that needs a threshold (``majority_vote``) takes it only
    from a ``fixed`` threshold policy, the cut-off the experiment states; with
    any other policy, or none, it is refused here, before planning and in
    ``--dry-run`` (:data:`UNDECIDED_VOTE`). Under ``apply`` no threshold
    policy applies, so a vote is refused there with :data:`APPLY_NO_POLICY`.
    ``descriptive``, which states none either, is declared by a clustering
    task alone, whose kind a vote does not apply to
    (``analysis.aggregate.get_aggregator`` refuses it first).
    Under a vote a key's score is the share of its units at or above the
    cut-off, a score and not a probability, so a metric reading a probability
    (``Metric.needs_probability``, the calibration family: the Brier score,
    the log loss) is refused, as on a model giving scores alone: every
    reported one, and the selection metric unless it reads units
    (``selection.level`` ``unit``, where no vote is taken).

    A prevalence-dependent metric (AUPRC, the Brier score, ...) is reported on a
    representative sample only, so it is refused when the task spec names none
    (``representative`` absent); the column form and ``"all"`` both name one.
    The same holds for a ``tuned`` threshold's objective
    (``analysis.thresholds.prevalence_dependent``: accuracy, F1):
    unlike the selection metric, which judges every model on the same mix of
    groups, the cut-off it chooses is kept with the model, and would be set for
    the mix the study recruited.

    A permutation control is read on its draws' control
    metric, :data:`CONTROL_METRICS` of the task's kind (AUROC for a binary
    task; :func:`read_controls`), so a spec with one must report that metric,
    or the control would be silently unread; the reading
    uses no interval, so it needs no bootstrap. A matched task whose every rung
    is a control is refused, since controls have no matched reading.

    The rules on the metrics' names and on the threshold policy are analysis's,
    asked of ``analysis.experiment.check_metrics`` (its one definition), so they
    are refused here and in ``--dry-run`` rather than after the rounds are
    fitted: no metric, or one named twice; ``accuracy`` without
    ``balanced_accuracy``; a metric computed at a threshold with no
    ``threshold_policy``. Under ``apply`` no threshold policy applies (each kept
    model decides by the rule kept with it, :data:`APPLY_NO_POLICY`), so a
    metric computed at a threshold is refused there with that reason. A
    clustering's and a novelty experiment's metrics are checked by their own
    rules beside the first two, which every spec keeps
    (``analysis.experiment.check_asked``).

    ``selection.level`` is one of ``analysis.selection.LEVELS`` (a person,
    its synonym participant, or a unit), the levels a round's selection score
    reads at; a novelty experiment's (an episode) and a clustering's (a
    person) are checked by their own rules when the spec is read.

    Raises
    ------
    ValueError
        With ``analysis``'s own message.
    """
    from riseup.analysis import aggregate as aggregation
    from riseup.analysis import experiment as analysis_experiment
    from riseup.analysis import selection as analysis_selection
    from riseup.analysis import thresholds
    from riseup.analysis.metrics import get_metric
    from riseup.experiments import gate

    try:
        # Every spec: at least one metric reported, none named twice (a clustering's and a novelty experiment's too).
        analysis_experiment.check_asked(spec.metrics["report"])
    except (KeyError, ValueError) as error:
        raise ValueError(gate.message(error)) from error
    if getattr(spec, "novelty", None) is not None:
        # A novelty experiment: its own metrics and downstream grid (riseup.experiments.novelty); no aggregator.
        from riseup.experiments import novelty

        try:
            novelty.check_scoring(spec)
        except (KeyError, ValueError) as error:
            raise ValueError(gate.message(error)) from error
        return
    try:
        if spec.task.clustering:
            _check_clustering_scoring(spec)
        chosen_numbers = spec.task.representative is None
        for name in spec.metrics["report"]:
            metric = get_metric(name, spec.task.kind)
            if metric.prevalence_dependent and chosen_numbers:
                raise ValueError(
                    f"metric {name!r} depends on the share of positives, so it is reported on a representative "
                    "sample only, and the task spec names none. Name one: 'representative': {\"column\": <split "
                    "column>, \"values\": [...]} for a subsample, or \"all\" when everyone scored is one; or drop "
                    "the metric")
        if spec.selection is not None:
            level = spec.selection.get("level")
            if level not in analysis_selection.LEVELS:
                # The level a round's selection score reads at (analysis.selection.score refuses any other there).
                raise ValueError(f"selection.level must be one of {list(analysis_selection.LEVELS)}, got {level!r}")
        if spec.selection is not None and spec.selection.get("metric"):
            get_metric(spec.selection["metric"], spec.task.kind)
        _check_references(spec)
        controls = [r.name for r in spec.rungs if r.permute_targets is not None]
        if controls:
            needed = CONTROL_METRICS[spec.task.kind]
            if needed not in spec.metrics["report"]:
                raise ValueError(
                    f"rung(s) {sorted({r.base for r in spec.rungs if r.permute_targets})} are permutation controls, "
                    f"read on the {needed!r} of their draws: report {needed!r}, or the control would go unread")
            if spec.task.matched and len(controls) == len(spec.rungs):
                raise ValueError("every rung is a permutation control, and a control has no matched reading: run "
                                 "a reference rung beside it, or drop 'matched' from the task")
        policy = thresholds.parse_policy(spec.metrics.get("threshold_policy"))
        if policy is not None and policy.objective is not None and chosen_numbers \
                and thresholds.prevalence_dependent(policy.objective):
            raise ValueError(
                f"a tuned threshold's objective {policy.objective!r} depends on the share of positives, so it is "
                "chosen on a representative sample only, and the task spec names none: unlike the selection metric, "
                "which judges every model on the same mix of groups, the cut-off it chooses is kept with the model, "
                "set for this sample's mix. Name one ('representative': {\"column\": <split column>, \"values\": "
                f"[...]}} or \"all\"), or choose {thresholds.YOUDEN!r} or balanced_accuracy, which do not depend on it")
        aggregator = aggregation.get_aggregator(spec.unit_aggregation, spec.task.kind)
        if aggregator.needs_threshold:
            _check_vote(spec, policy)
        if not spec.task.clustering:  # a clustering's metrics are read by its own evaluator (above)
            analysis_experiment.check_metrics(
                spec.metrics["report"], spec.task.kind, threshold_policy=spec.metrics.get("threshold_policy"),
                aggregation=spec.unit_aggregation,
                no_policy_because=APPLY_NO_POLICY if spec.protocol == "apply" else None)
    except (KeyError, ValueError) as error:
        raise ValueError(gate.message(error)) from error


def _check_vote(spec, policy) -> None:
    """A vote's refusals (:func:`check_scoring`): its cut-off stated as a ``fixed`` policy, and no metric reading a
    probability. Under ``apply`` no policy is stated (the spec's loader refuses one), and
    ``analysis.experiment.check_metrics`` refuses the vote there."""
    from riseup.analysis import selection as analysis_selection
    from riseup.analysis.metrics import get_metric

    if spec.protocol == "apply":
        return
    if policy is None or policy.policy != "fixed":
        raise ValueError(UNDECIDED_VOTE.format(method=spec.unit_aggregation))
    named = list(spec.metrics["report"])
    selection = spec.selection or {}
    voted_selection = (selection.get("metric") and selection.get("level") is not None
                       and analysis_selection.canonical_level(str(selection["level"])) != "unit")
    if voted_selection:
        named.append(selection["metric"])
    refused = [n for n in dict.fromkeys(named) if get_metric(n, spec.task.kind).needs_probability]
    if refused:
        places = (("metrics.report", any(n in refused for n in spec.metrics["report"])),
                  ("selection.metric", bool(voted_selection) and selection["metric"] in refused))
        where = " and ".join(place for place, holds in places if holds)
        raise ValueError(_VOTE_READS_NO_PROBABILITY.format(
            method=spec.unit_aggregation, level=spec.task.level, metrics=refused, where=where))


def _check_clustering_scoring(spec) -> None:
    """What a clustering experiment's metrics must be, refused before anything is fitted.

    With **no labelling**, every metric -- the selection target, every
    reported one, a rung's own -- reads no label: a label-free criterion
    (``Metric.model_reported``), the silhouette by convention as the target;
    a label-based one is refused. ``cluster_auroc`` needs the task's positive
    class. A rung's own selection names a selectable label-free criterion.

    Raises
    ------
    ValueError
        Naming the metric and why.
    """
    from riseup.analysis.metrics import get_metric

    task = spec.task
    named = list(spec.metrics["report"]) + ([spec.selection["metric"]] if spec.selection else [])
    if not task.labelled:
        labelled = [n for n in dict.fromkeys(named) if not get_metric(n, task.kind).model_reported]
        if labelled:
            raise ValueError(f"metric(s) {labelled} read the task's classes, and the task has no labelling "
                             "(labelling null): a clustering with no labels is chosen and read by a label-free "
                             "criterion (the silhouette by convention), and every result is unvalidated")
    if "cluster_auroc" in named and task.positive_class is None:
        raise ValueError("cluster_auroc reads the score of the positive class's cluster, and the task names no "
                         "positive_class (it has two classes and a positive one, or none)")
    for rung in spec.rungs:
        if rung.selection is not None:
            metric = get_metric(rung.selection["metric"], task.kind)
            if not (metric.model_reported and metric.selectable):
                raise ValueError(f"rung {rung.base!r}: its own selection names a selectable label-free criterion; "
                                 f"{rung.selection['metric']!r} is not one")


def _check_references(spec) -> None:
    """A reported metric read against a reference rung (``Metric.reference_model``) has exactly one such rung.

    ``skill`` is 1 − MSE / MSE of the ``dummy_mean`` rung on the same people:
    an experiment reporting it must hold one rung of that model (a
    replicate's seeds count as one rung), else it is refused here, before
    anything is fitted; two would leave which one is meant undecided. A
    permutation control of that model is no reference.

    Raises
    ------
    ValueError
        Naming the metric, the model and the rungs found.
    """
    from riseup.analysis.metrics import get_metric

    for name in spec.metrics["report"]:
        model = get_metric(name, spec.task.kind).reference_model
        if model is None:
            continue
        found = sorted({r.base for r in spec.rungs if r.model == model and r.permute_targets is None})
        if len(found) != 1:
            raise ValueError(
                f"metric {name!r} is read against the {model!r} rung's predictions on the same people, and the "
                f"experiment holds {len(found)} such rung(s){' ' + str(found) if found else ''}: give it exactly "
                f"one rung of model {model!r}, or drop {name!r} from metrics.report")


def reference_rungs(spec) -> dict[str, str]:
    """Model key -> the rung name its reference rows carry, for each reported metric's ``reference_model``.

    The first listed seed of the one rung of that model (``_check_references``
    holds there is exactly one); what ``analysis.experiment.evaluate`` reads a
    reference metric against. Empty when no reported metric names
    a reference.
    """
    from riseup.analysis.metrics import get_metric

    out: dict[str, str] = {}
    for name in spec.metrics["report"]:
        model = get_metric(name, spec.task.kind).reference_model
        if model is not None and model not in out:
            names = [r.name for r in spec.rungs if r.model == model and r.permute_targets is None]
            if names:
                out[model] = names[0]
    return out


def check_rescore(plan) -> None:
    """Refuse a rescore when a round a job's spec determines is known not to be complete: a rescore never fits.

    The plan names every round an unsearched job's spec determines (its
    select, inner and refit rounds) and the job's state is its least complete
    one's; a searched job's rounds are resolved as its search runs
    (``experiment.UNRESOLVED``), so the rest of the check is :func:`run_rounds`'s,
    which with ``rescore`` refuses the first round it would have to fit
    (``fit.FitRequired``).

    Raises
    ------
    RescoreRefused
        Naming how many jobs are known not to be complete.
    """
    from riseup.models import experiment as ex

    # A round resolved as the run goes (UNRESOLVED: a searched rung's rounds, every nested_cv final round, chosen
    # once its outer rounds are fitted) is run_rounds' to check.
    missing = plan.jobs.loc[~plan.jobs["state"].isin(["complete", ex.UNRESOLVED])]
    if len(missing):
        raise RescoreRefused(
            f"--rescore rescores complete rounds only, and {len(missing)} of {len(plan.jobs)} (rung, round) jobs "
            "are not complete. Run without --rescore to fit them.")


# --- the hand-over to analysis ---------------------------------------------------------


def experiment_id(outcome_or_record) -> str:
    """The experiment's ``analysis_id``: ``analysis.io.results.compute_experiment_id`` of its record."""
    from riseup.analysis.io import results as results_store

    record = getattr(outcome_or_record, "record", outcome_or_record)
    return results_store.compute_experiment_id(record)


def rung_role(model: str, *, permuted: bool = False) -> str:
    """What a rung is in leaderboard (b) (``models.schema.RESULT_ROLES``): the one rule.

    ``control`` for a permutation control (``permuted``), ``reference`` for a
    model reading no input (``models.registry.NO_INPUT_MODELS``: a chance
    floor), ``learner`` otherwise.
    """
    from riseup.models import registry

    return "control" if permuted else "reference" if model in registry.NO_INPUT_MODELS else "learner"


def choice_rungs(spec) -> dict[str, dict[str, t.Any]]:
    """Each spec rung's base name -> what the overall choice needs of it (``analysis.leaderboard.overall_choice``).

    ``role``: :func:`rung_role`; ``model``; ``competes``: every rung but the
    controls, narrowed by the spec's ``choose_among``; ``seeds``: the
    names its rows carry, the first listed first. In the spec's order.
    """
    among = None if spec.choose_among is None else set(spec.choose_among)
    out: dict[str, dict[str, t.Any]] = {}
    for rung in spec.rungs:
        role = rung_role(rung.model, permuted=rung.permute_targets is not None)
        info = out.setdefault(rung.base, {"role": role, "model": rung.model, "seeds": [],
                                          "competes": role != "control" and (among is None or rung.base in among)})
        info["seeds"].append(rung.name)
    return out


#: What a protocol's rounds are chosen on, in the record's words.
SELECTION_DATA: dict[tuple[str, str | None], str] = {
    ("single_split", None): split_rules.TASK_SELECT,
    ("nested_cv", "holdout"): "each outer round's select part",
    ("nested_cv", "cv"): "each outer round's inner rounds (the chosen setting's mean over them)",
    # A novelty experiment: its plan's selection subsets, task_fit+task_select for per-person detectors.
    ("single_split", "novelty"): "the plan's selection subsets: task_fit+task_select for a per-person detector",
}


def overall_choice(plan, outcome) -> dict[str, t.Any] | None:
    """The overall choice across learners: ``analysis.leaderboard.overall_choice`` on the rounds' scores.

    Each rung's selection score in each outer round is read from the run tree
    (``analysis.leaderboard.selection_scores``: the select round's
    ``metrics.json`` entry for this experiment's scoring configuration, or
    under ``inner: "cv"`` the job's search record), the direction from the
    metric registry, and a tie is drawn with the experiment's seed by
    ``models.search.choose``, the rule a search's trials are drawn by.
    ``None`` under ``apply``, which chooses nothing.
    """
    from riseup.analysis import leaderboard
    from riseup.analysis.metrics import get_metric
    from riseup.models import search
    from riseup.models.io import runs

    spec = plan.spec
    if spec.protocol == "apply" or not spec.selection:
        return None
    if getattr(spec, "novelty", None) is not None:
        # A novelty experiment chooses on its stream rounds' scores, each through its rung's alarm grid, by the
        # one rule its choice within each detector also follows (``experiments.novelty.overall_choice``, which builds
        # the scorers).
        from riseup.experiments import novelty

        return novelty.overall_choice(plan, outcome)
    scoring = runs.metrics_scoring(target=spec.selection["metric"], level=spec.selection["level"],
                                   tracked=spec.metrics["report"], threshold=spec.metrics.get("threshold_policy"),
                                   aggregation=spec.unit_aggregation)
    inner_cv = spec.protocol == "nested_cv" and spec.inner == "cv"
    scores = leaderboard.selection_scores(outcome.record["runs"], root=plan.root, scoring=scoring, inner_cv=inner_cv,
                                          filesystem=plan.filesystem)
    target = {"name": spec.selection["metric"], "level": spec.selection["level"],
              "greater_is_better": bool(get_metric(spec.selection["metric"], spec.task.kind).greater_is_better)}
    words = SELECTION_DATA[(spec.protocol, spec.inner if spec.protocol == "nested_cv" else None)]
    return leaderboard.overall_choice(scores, rungs=choice_rungs(spec), target=target, protocol=spec.protocol,
                                      seed=int(spec.seed), draw=search.choose, selection_data=words,
                                      inner=spec.inner if spec.protocol == "nested_cv" else None)


def described_rungs(spec, runs_record: t.Mapping[str, t.Sequence[t.Mapping[str, t.Any]]]) -> dict[str, dict]:
    """Under ``descriptive``, each rung's learner, model, role and setting, from its one round (the record's
    ``runs``): what the task view lists for an experiment that chooses nothing (``analysis.leaderboard``)."""
    from riseup.models.io import runs

    out = {}
    for rung in spec.rungs:
        entries = runs_record.get(rung.name) or []
        run_id = entries[0].get("run_id") if entries else None
        names = runs.split_round_id(run_id) if isinstance(run_id, str) else {}
        out[rung.name] = {"learner": names.get("learner"), "model": rung.model,
                          "role": rung_role(rung.model, permuted=rung.permute_targets is not None),
                          "setting": (names.get("setting") or "").removeprefix("setting-") or None,
                          "round": run_id}
    return out


def descriptive_marks(spec) -> dict[str, tuple[str, str]]:
    """Under ``descriptive``, each rung's ``(role, choice)`` in leaderboard (b): its role, and ``no_choice``
    (the rungs are listed without a choice). Keyed by base name, as ``analysis.leaderboard.marks`` is, so a
    rung's seeds and their summary (``<base>@seed<k>``, ``<base>@seeds``) take its mark."""
    return {base: (info["role"], "no_choice") for base, info in choice_rungs(spec).items()}


def apply_marks(plan) -> dict[str, tuple[str, str]]:
    """Under ``apply``, each rung's ``(role, choice)`` in leaderboard (b).

    Nothing is chosen, so every rung is ``no_choice``; its role is its kept
    model's (:func:`rung_role` of the model its ``kept.json`` names): a kept
    chance floor applied elsewhere is still a ``reference``. A control is
    never kept, so no applied rung is one.
    """
    return {str(name): (rung_role(planned.kept.record["learner"]["model"]), "no_choice")
            for name, planned in plan.applications.items()}


def nothing_chosen(choice: t.Mapping[str, t.Any] | None, *, protocol: str) -> str | None:
    """:data:`NOTHING_CHOSEN` filled in for the rounds of ``choice`` that chose nothing, or ``None`` when every round
    chose a rung.

    ``choice`` is :func:`overall_choice`'s; ``None`` (``apply``, an experiment with no selection) and a choice among
    no competing rung choose nothing to refuse. Under ``nested_cv`` a choice with no rung chosen **overall** (no rung
    scored in every round) is not refused when every round chose: the procedure's row still scores each round.
    """
    if choice is None or not choice.get("among"):
        return None
    rounds = [(i, r) for i, r in enumerate(choice.get("per_round") or []) if r.get("chosen") is None]
    if not rounds:
        return None
    if protocol == "single_split":
        where = "the one round"
    else:
        said = [str(r["outer_round"]) for _, r in rounds]
        where = f"round {said[0]}" if len(said) == 1 else f"rounds {', '.join(said[:-1])} and {said[-1]}"
    reasons = []
    for i, entry in rounds:
        for base in choice["among"]:
            got = choice["rungs"][base]["rounds"][i]
            prefix = f"{base}" if len(rounds) == 1 else f"{base} in round {entry['outer_round']}"
            reasons.append(f"{prefix}: {got.get('reason') or 'no selection score'}")
    return NOTHING_CHOSEN.format(where=where, data=choice.get("selection_data"), reasons="; ".join(reasons))


def without_a_model(runs_record: t.Mapping[str, t.Sequence[t.Mapping[str, t.Any]]],
                    rungs: t.Mapping[str, t.Mapping[str, t.Any]]) -> dict[str, list[int]]:
    """The rungs left out of leaderboard (b) because one of their jobs chose no model, each with its rounds.

    A rung with no model in some outer round has predictions on some parts only, and a mean over fewer parts than
    every other rung's is not theirs to compare with (``analysis.experiment.evaluate`` refuses one): its rows are left
    out of (b) in every part, its failure and reason in the record's ``runs`` entries (``state`` ``failed``,
    ``failed_at`` ``selection``). Which rungs, by ``models.experiment.rungs_without_a_model``, the one rule: a
    replicated rung goes whole, as its kept model does. ``runs_record`` is the record's ``runs``; ``rungs``
    :func:`choice_rungs`'s.

    Returns
    -------
    dict
        Each rung name left out (every seed of its base) -> the outer rounds in which its base has no model.
    """
    from riseup.models import experiment as ex
    from riseup.models.io import runs

    failed: dict[str, list] = {}
    for name, entries in runs_record.items():
        for entry in entries or []:
            if entry.get("state") == "failed" and str(entry.get("outer")) != runs.FINAL:
                failed.setdefault(str(name), []).append(entry.get("outer"))
    return ex.rungs_without_a_model(failed, {base: info["seeds"] for base, info in rungs.items()})


def score_and_record(plan, outcome, *, overwrite: bool = False, progress: bool = True) -> dict[str, t.Any]:
    """Hand the scored rows to ``riseup.analysis`` and write the experiment record. The one call site.

    ``analysis.experiment.evaluate`` turns the rows and the thresholds into the
    results table -- leaderboard (b), each rung at its chosen setting -- and the
    paired differences between rungs, with the report groups not applicable to
    a rung reading covariates (``plan.not_applicable``) written as such.
    Under ``single_split`` it scores each side on its own: ``task_select``
    (``outcome.selection``, the chosen models before their refit) and
    ``task_evaluate`` (the refit models), each row carrying its
    ``task_set``, so both sit in one record; under ``nested_cv`` the rows
    are the evaluate parts only. ``analysis.balance.balance``
    describes the calendar inputs of every reading (``outcome.calendar``, from
    ``models.experiment.calendar_table``; per side under ``single_split``) -- the
    unmatched one always, the matched ones when the task reads sets -- for a
    task with a positive class, and a multiclass task's record says
    :data:`NO_BALANCE_REPORT` instead. ``analysis.leaderboard.trials_table``
    gathers leaderboard (a), every rung's trials with the chosen one marked, from
    the record's ``runs`` entries, and the record lists the ties (``ties``). A
    permutation control (a rung with ``permute_targets``)
    has its matched readings written not applicable, and sits in leaderboard (b)
    beside the reference rungs as a **control** (``record["controls"]``, never
    chosen). :func:`read_controls` reads each control on the mean of its draws
    (``record["control_readings"]``), flags one whose mean is off chance, on
    either side (``record["control_flags"]``: seen, never refused), and records
    the permutation p-value of each rung the control copies
    (``record["permutation_p_values"]``).
    Before any of it, :func:`overall_choice` picks one rung across the ladder
    on the selection data -- a round in which no competing rung
    could be scored stops the experiment there (:class:`NothingChosen`),
    and a rung with no model in some round is left out of (b)
    (:func:`without_a_model`) --, recorded as ``overall_choice``
    (outside the identity); (b) marks every rung by it (its ``role`` and
    ``choice``, ``analysis.leaderboard.marks``) and, under ``nested_cv``, gains
    the procedure's row (``analysis.leaderboard.overall_rows``: each part
    scored by the rung its own round chose; unpaired).
    ``analysis.io.results.write_experiment`` writes the tables and the record
    under ``analysis/<analysis_id>/``, the id ``compute_experiment_id(record)``;
    then ``models.kept.record_experiment(plan, outcome, analysis_id)`` records
    the kept models' pointers. Leaderboard (a) is
    ``analysis.leaderboard.trials_table`` over the search records the record's
    ``runs`` entries name (``search``).
    """
    import pandas as pd

    from riseup.analysis import balance as balance_mod
    from riseup.analysis import experiment as evaluation
    from riseup.analysis import leaderboard
    from riseup.analysis.io import results as results_store
    from riseup.analysis.metrics import get_metric
    from riseup.models import experiment as ex
    from riseup.models import kept

    spec = plan.spec
    single = next((r.subsets for r in plan.rounds if r.subsets is not None), None)
    # The overall choice across learners, on the selection data, and (b)'s marks from it.
    choice = overall_choice(plan, outcome)
    stop = nothing_chosen(choice, protocol=spec.protocol)
    if stop is not None:  # every competing rung failed in some round
        raise NothingChosen(stop)
    rungs = choice_rungs(spec)
    # A rung with no model in some round leaves (b) whole; its failure is in the record's runs entries.
    left_out = without_a_model(outcome.record["runs"], rungs) if spec.protocol != "descriptive" else {}
    controls = [r.name for r in spec.rungs if r.permute_targets is not None and r.name not in left_out]
    closed_readings = ({name: list(spec.matched_readings) for name in controls}
                       if controls and plan.matched_units is not None else None)
    if spec.protocol == "descriptive":  # nothing is chosen: every rung listed, unchosen
        marks = descriptive_marks(spec)
    elif rungs:
        marks = leaderboard.marks(choice, rungs, protocol=spec.protocol)
    else:  # apply: kept models score the units, nothing is chosen; each rung's role is its kept model's
        marks = apply_marks(plan)
    not_applicable = dict(plan.not_applicable_strata)
    evaluate_rows, evaluate_thresholds, unpaired = outcome.rows, outcome.thresholds, list(controls)
    if spec.protocol == "nested_cv" and choice is not None:
        # The procedure's row, each part scored by the rung its own round chose.
        procedure = leaderboard.overall_rows(outcome.rows, outcome.thresholds, choice, rungs)
        if procedure is None:
            choice["says"].append(f"(b) holds no {leaderboard.OVERALL_RUNG} row: a round chose nothing, so the "
                                  "procedure scored no prediction on its part")
            marks.pop(leaderboard.OVERALL_RUNG, None)
        else:
            evaluate_rows = pd.concat([outcome.rows, procedure[0]], ignore_index=True)
            if outcome.thresholds is not None:
                evaluate_thresholds = pd.concat([outcome.thresholds, procedure[1]], ignore_index=True)
            unpaired.append(leaderboard.OVERALL_RUNG)
            picked = {rungs[r["chosen"]]["seeds"][0] for r in choice["per_round"]}
            strata = sorted({s for name in picked for s in not_applicable.get(name, [])})
            if strata:  # a stratum not applicable to any round's pick is not applicable to the procedure
                not_applicable[leaderboard.OVERALL_RUNG] = strata
    scored_subset = (single["evaluate"] if single is not None
                     else ex.DESCRIPTIVE_SUBSET if spec.protocol == "descriptive" else None)

    def in_b(table):
        """``table`` without the rows of the rungs left out of (b); the procedure's are its own."""
        if table is None or not left_out:
            return table
        return table.loc[~table["rung"].astype(str).isin(list(left_out)).to_numpy(dtype=bool)].reset_index(drop=True)

    not_applicable = {r: g for r, g in not_applicable.items() if r not in left_out}
    sides = [(in_b(evaluate_rows), in_b(evaluate_thresholds), outcome.calendar, scored_subset)]
    if outcome.selection is not None:
        selection = outcome.selection
        sides.insert(0, (in_b(selection.rows), in_b(selection.thresholds), selection.calendar, selection.subset))
    results, paired, balances = [], [], {}
    notes: list[str] = []
    undefined_draws: list[dict] = []
    states = grouping_states(plan) if spec.task.clustering else {}
    info = outcome.clustering or {}
    for rows, thresholds, calendar, subset in sides:
        side_unpaired = [r for r in unpaired if (rows["rung"] == r).any()]
        clustering_kw = {}
        if spec.task.clustering:
            # The cluster each round identified on its selection data, its models' own criteria, the groupings.
            clustering_kw = {"clustering": {
                "positive_clusters": (info.get("positive_clusters") or {}).get(subset, {}),
                "reported": (info.get("reported") or {}).get(subset, {}),
                "groupings": states}}
        side_results, side_paired = evaluation.evaluate(
            rows,
            task_kind=spec.task.kind,
            target_kind=spec.task.target_kind,
            level=spec.task.level,
            representative=spec.task.representative,
            positive_class=spec.task.positive_class,
            metrics=spec.metrics["report"],
            threshold_policy=spec.metrics.get("threshold_policy"),
            thresholds=thresholds,
            matched=plan.matched_units is not None,
            report_groups=dict(spec.task.report_groups),
            bootstrap_n=int(spec.bootstrap["n"]),
            seed=int(spec.bootstrap["seed"]),
            aggregation=spec.unit_aggregation,
            not_applicable={r: g for r, g in not_applicable.items() if (rows["rung"] == r).any()},
            task_set=subset,
            not_applicable_readings=closed_readings,
            unpaired=side_unpaired,
            marks=marks,
            progress=progress,
            **({"reference_rungs": reference_rungs(spec)} if spec.task.target_kind == "value" else {}),
            **clustering_kw,
        )
        # A value task's evaluator says what its spread-dependent metrics describe (analysis.experiment.
        # _evaluate_values), and either evaluator how many bootstrap draws a metric was undefined on (precision with
        # nobody decided positive, R² on a constant target).
        notes += [n for n in side_results.attrs.get("notes", []) if n not in notes]
        undefined_draws += [{**d, "task_set": subset} for d in side_results.attrs.get("undefined_draws", [])]
        results.append(side_results)
        paired.append(side_paired)
        if calendar is not None:
            balances[subset] = balance_mod.balance(
                calendar, positive_class=spec.task.positive_class, level=spec.task.level,
                representative=spec.task.representative, report_groups=dict(spec.task.report_groups),
                task_set=subset)
    results = pd.concat(results, ignore_index=True)
    paired = pd.concat(paired, ignore_index=True)
    record, balance = dict(outcome.record), None
    # Outside the record's identity fields: describing the units does not change the question.
    if balances:
        balance = pd.concat(list(balances.values()), ignore_index=True)
        left_out = {subset: table.attrs["sets_left_out"] for subset, table in balances.items()}
        record["balance"] = {"inputs": [c for c in outcome.calendar.columns if c not in balance_mod.ID_COLUMNS],
                             "smd_min_n": balance_mod.SMD_MIN_N,
                             # Per scored subset under single_split; as before over parts.
                             "sets_left_out": left_out[None] if None in left_out else left_out}
    else:
        record["balance"] = {"none": NO_BALANCE_REPORT if spec.task.target_kind == "classes"
                             else NO_BALANCE_REPORT_UNLABELLED if spec.task.target_kind == "none"
                             else NO_BALANCE_REPORT_VALUE}
    if spec.task.clustering:
        # Outside the record's identity fields: what the clusters say beside the results.
        record.setdefault("clustering", {}).update(_clustering_record(plan, outcome, sides, states))
        record["groupings"] = list(states)
    if notes:
        # Outside the record's identity fields, and only when there is something to say (a value task).
        record["notes"] = notes
    if undefined_draws:
        # Outside the identity: the bootstrap draws dropped from an interval because a metric was undefined on
        # them, per cell.
        record["undefined_draws"] = undefined_draws
    trials = leaderboard.trials_table(_search_records(plan, outcome), filesystem=plan.filesystem)
    record["ties"] = leaderboard.ties(trials)
    control_metric = CONTROL_METRICS[spec.task.kind]
    control_entry = get_metric(control_metric, spec.task.kind)
    # A prevalence-dependent control metric (a clustering's AMI) is read where its results are: the representative
    # sample, when the task names it by a column.
    column_form = spec.task.representative is not None and spec.task.representative != "all"
    read = {name: entry for name, entry in (record.get("controls") or {}).items()
            if not set(entry["rungs"]) & set(left_out)}  # a control left out of (b) is not read
    readings, p_values = read_controls(results, read, metric=control_metric,
                                       chance=control_entry.chance,
                                       stratum="representative" if control_entry.prevalence_dependent and column_form
                                       else "all")
    flags = [reading for reading in readings if reading["flagged"]]
    if controls:
        # Outside the record's identity fields: a control off chance is seen, never refused.
        record["control_readings"] = readings
        record["control_flags"] = flags
        record["permutation_p_values"] = p_values
    if choice is not None:
        # Outside the record's identity fields: made from the rounds' selection scores, never from task_evaluate.
        record["overall_choice"] = choice
    if spec.protocol == "descriptive":
        # Outside the record's identity fields: the rungs, listed without a choice.
        record["described"] = described_rungs(spec, record["runs"])
    analysis_id = results_store.compute_experiment_id(record)
    # Stamped here, so the tables returned hold the id the files written hold.
    stamped = results_store.stamp_experiment_id({"results": results, "paired": paired, "balance": balance,
                                                 "trials": trials}, analysis_id)
    results, paired, balance, trials = (stamped[name] for name in ("results", "paired", "balance", "trials"))
    where = results_store.write_experiment(plan.root, analysis_id, record, results, paired, balance=balance,
                                           trials=trials, overwrite=overwrite, filesystem=plan.filesystem)
    # The kept models' pointers need the experiment's id, computed only here.
    kept.record_experiment(plan, outcome, analysis_id)
    return {"analysis_id": analysis_id, "written_to": str(where), "results": results, "paired": paired,
            "balance": balance, "trials": trials, "ties": record["ties"], "control_readings": readings,
            "control_flags": flags, "permutation_p_values": p_values, "overall_choice": choice}


#: The metric a permutation control is read on, per task kind: the headline AUROC; for a
#: regression task Harrell's concordance, whose chance is AUROC's 0.5; for a
#: clustering task the adjusted mutual information, whose chance is 0. Each control is
#: read against its metric's own chance (``Metric.chance``, ``riseup.analysis.permutation.read_draws``).
CONTROL_METRICS: dict[str, str] = {"binary": "auroc", "multiclass": "auroc_ovr_macro", "regression": "concordance",
                                   "clustering": "ami"}

#: The reading a permutation control is read on, and its originals' p-values: the unmatched one, the only
#: reading a control has (permuting breaks the case and control roles). On a matched task the
#: p-value therefore speaks to the original's unmatched AUROC, not its matched headline.
CONTROL_READING: str = "unmatched"


def read_controls(results, controls: t.Mapping[str, t.Mapping[str, t.Any]], *,
                  metric: str = CONTROL_METRICS["binary"],
                  chance: float | None = None,
                  stratum: str = "all") -> tuple[list[dict[str, t.Any]], list[dict[str, t.Any]]]:
    """Every permutation control read on the mean of its draws, and the permutation p-values of its originals.

    Read from leaderboard (b): each draw's (each control rung's, one per seed)
    ``metric`` (:data:`CONTROL_METRICS` of the task's kind) on the
    :data:`CONTROL_READING` (unmatched) reading, ``all`` stratum, mean over
    folds, the original's on the same cell; each scored subset on its own
    under ``single_split``. ``controls`` is the record's ``controls``: control
    -> ``rungs`` (its draws) and ``originals`` (the rungs it copies,
    ``models.experiment.control_originals``). The rule and its arithmetic are
    ``riseup.analysis.permutation``'s: the draws' mean against the metric's
    own chance (``chance``, its ``Metric.chance``: 0.5 for AUROC and
    concordance, 0 for AMI; ``permutation.CHANCE`` when ``None``), two-sided
    on the draws' own spread at 5 % over the experiment's readings (each of its
    *m* tested readings at 5 % / *m*, ``permutation.read_family``: every
    control on every scored subset, so one control under ``single_split`` is
    read twice at 2.5 %), fewer than 20 draws marked weak, one draw not read;
    each original's p-value (k + 1) / (B + 1). A reading flagged is
    recorded and printed, never refused, and a control is never chosen.
    Empty without a control.

    ``stratum`` is where the control metric is read: ``all``, except for a
    prevalence-dependent one (a clustering's AMI) on a task whose
    representative sample is a column, read on ``representative`` as every
    result of it is. A scored subset on which the metric is
    undefined for every draw (``analysis.experiment.undefined_metric``: a
    representative sample holding one class) is recorded as not read
    (``mark`` ``analysis.permutation.NOT_READ``, a ``reason``), never refused.

    Returns
    -------
    (readings, p_values) : tuple of list of dict
        One reading per (control, scored subset): ``control``,
        ``task_set`` (``None`` over outer folds), ``analysis`` (the
        reading, :data:`CONTROL_READING`), ``metric`` and
        ``analysis.permutation.read_draws``'s fields. One p-value per
        (control, scored subset, original): ``rung`` (the original),
        ``task_set``, ``control``, ``analysis``, ``metric``, ``value`` (the original's)
        and ``analysis.permutation.permutation_p_value``'s fields; an original
        with no finite value there gets none.

    Raises
    ------
    ValueError
        A draw with no such cell, or one without a finite value: it would go
        unread (:func:`check_scoring` refuses the spec that would cause it).
    """
    import math

    import pandas as pd

    from riseup.analysis import permutation

    if not controls:
        return [], []
    from riseup.analysis import experiment as analysis_experiment

    where = ((results["analysis"] == CONTROL_READING).to_numpy(dtype=bool)
             & (results["stratum"] == stratum).to_numpy(dtype=bool)
             & (results["fold"] == "all").to_numpy(dtype=bool))
    cell = results.loc[(results["metric"] == metric).to_numpy(dtype=bool) & where]
    undefined = results.loc[(results["metric"] == analysis_experiment.undefined_metric(metric)).to_numpy(dtype=bool)
                            & where]
    subset_of = [None if pd.isna(v) else str(v) for v in cell["task_set"]]
    undefined_of = [None if pd.isna(v) else str(v) for v in undefined["task_set"]]
    subsets = list(dict.fromkeys(subset_of)) or ([] if undefined_of else [None])
    not_read: list[dict[str, t.Any]] = []
    for subset in dict.fromkeys(undefined_of):
        if subset in subsets:
            continue
        held = {str(r) for r, s_ in zip(undefined["rung"], undefined_of) if s_ == subset}
        for name, entry in controls.items():
            if set(entry["rungs"]) <= held:
                # Undefined for every draw on this subset (its representative sample holds one class): not read.
                not_read.append({"control": name, "task_set": subset, "analysis": CONTROL_READING,
                                 "metric": metric, "stratum": stratum, "n_draws": len(entry["rungs"]),
                                 "mean": None, "flagged": False, "side": None, "mark": permutation.NOT_READ,
                                 "reason": f"{metric} is undefined on this subset's {stratum} sample (one class)"})
    keys: list[dict[str, t.Any]] = []
    draws_of: list[list[float]] = []
    p_values: list[dict[str, t.Any]] = []
    for subset in subsets:
        here = {str(rung): float(value) for rung, value, s in zip(cell["rung"], cell["value"], subset_of)
                if s == subset}
        for name, entry in controls.items():
            draws = list(entry["rungs"])
            unread = [r for r in draws if r not in here or not math.isfinite(here[r])]
            if unread:
                raise ValueError(f"permutation control(s) {unread} have no {metric!r} to read")
            values = [here[r] for r in draws]
            keys.append({"control": name, "task_set": subset, "analysis": CONTROL_READING, "metric": metric})
            draws_of.append(values)
            for original in entry.get("originals", []):
                if original in here and math.isfinite(here[original]):
                    p_values.append({"rung": original, "task_set": subset, "control": name,
                                     "analysis": CONTROL_READING, "metric": metric, "value": here[original],
                                     **permutation.permutation_p_value(here[original], values)})
    # Read together: the experiment's readings share one family level,
    # against the control metric's chance (Metric.chance: 0.5 for AUROC and concordance, 0 for AMI).
    family = permutation.read_family(draws_of, chance=permutation.CHANCE if chance is None else float(chance))
    readings = [{**key, **({"stratum": stratum} if stratum != "all" else {}), **reading}
                for key, reading in zip(keys, family)]
    return readings + not_read, p_values


# --- the four steps --------------------------------------------------------------------


def load(
    experiment: str | pathlib.Path | t.Mapping[str, t.Any],
    *,
    overrides: t.Sequence[str] = (),
    only_rungs: t.Sequence[str] | None = None,
):
    """Read an experiment spec and check it, without reading any data or fitting anything.

    An *experiment spec* is a JSON file that says what one experiment does:
    the question it asks (its ``task``: the label file, the split, the unit
    of analysis and the groups), the protocol that decides who trains,
    chooses and is scored, the models that compete (the spec's ``rungs``,
    each a learner with its settings and inputs; among them, often, a
    *trivial baseline*, a model that reads no input at all, and a
    *permutation control*, a model trained again with the labels shuffled
    among the people), how one model is chosen (``selection``), the
    metrics reported, and the bootstrap draws behind their intervals.
    Every required field changes what a result means, so none has a
    default.

    Use this function to find a mistake in a spec quickly, before an
    experiment reads any data: a required field missing, a field or a
    value it does not know, a learner it does not have, a setting outside
    what the learner accepts, a trivial baseline given inputs, a metric
    that does not fit the task. It checks the spec on its own and reads no
    dataset folder, so it does not check that the label file, the split
    or the feature sets the spec names exist: :func:`run` does, when it
    plans the experiment, and so does ``python -m riseup.run.experiment``
    with ``--dry-run``. :func:`run` calls this function first.

    Parameters
    ----------
    experiment : str, pathlib.Path or mapping
        The spec: the path of its JSON file, or its content already read
        into a dictionary. Where its ``task`` is the path of a separate
        task file rather than written out in the spec, a relative path is
        looked for in the working directory first, then in the folder of
        the spec file.
    overrides : sequence of str, default ()
        Changes to the spec, each ``"<field>=<value>"``, with nested
        fields joined by dots: ``"inner=cv"``,
        ``"rungs.logreg_steps.params.C=0.5"``. A value that reads as JSON
        (a number, ``true``, a list such as ``["auroc","brier"]``) is
        taken as that, anything else as text, and a field that does not
        exist is created. They are applied before the spec is checked, and
        the spec they give is the one recorded, so they change the
        experiment's id: the same change written into the file gives the
        same experiment. ``python -m riseup.run.experiment`` takes them as
        ``--set``.
    only_rungs : sequence of str, optional
        Keep only these models, named as the spec writes them: a model the
        spec runs with several seeds is named once, and keeps all its
        seeds. The spec recorded holds only these, so it is another
        experiment, with its own id. A ``choose_among`` in the spec keeps
        only the models named here, and is refused when it keeps none. By
        default, every model. ``python -m riseup.run.experiment`` takes
        them as ``--rungs``.

    Returns
    -------
    ExperimentSpec
        The spec, checked. The attributes a user reads:

        - ``raw`` (dict): the spec as an experiment records it, which its
          id is computed from: the overrides applied, only the models kept,
          the task written out in full under ``task_spec``, and the
          defaults of ``refit`` and ``sequence_max_gap_days`` written in.
          The ``description`` is not in it, so editing a description, or
          moving the file, leaves the experiment the same.
        - ``task``: the question, with ``labelling`` (the label file),
          ``split``, ``level`` (``"participant"``, ``"session"`` or
          ``"occasion"``), and, for groups, ``class_names`` and
          ``positive_class``.
        - ``protocol`` (str): ``"single_split"``, ``"nested_cv"``,
          ``"descriptive"`` or ``"apply"``.
        - ``inner`` (str or None): how each round of a nested
          cross-validation chooses, ``"holdout"`` or ``"cv"``; ``None``
          under the other protocols.
        - ``refit`` (bool or None): whether the chosen setting is trained
          again on the training and model-selection sets together before
          it is kept; ``None`` where nothing is chosen.
        - ``rungs`` (tuple): the models, one entry per seed, each with
          ``name`` (``"<model>@seed<k>"`` for a model run with several
          seeds), ``base`` (the name as the spec writes it), ``model`` (the
          learner), ``params``, ``search``, ``sources`` (the tables it
          reads, such as a feature set; a neural network reads the signals
          named in ``channels``), ``seed`` and ``permute_targets``
          (``"persons"`` for a permutation control, otherwise ``None``).
        - ``selection`` (dict or None): the metric the choice is made on
          and the level it is read at.
        - ``metrics`` (dict): the metrics reported (``report``) and the
          cut-off policy (``threshold_policy``).
        - ``bootstrap`` (dict): ``n``, the number of draws behind every
          interval, and their ``seed``.
        - ``seed`` (int): the seed of every model that names none, and
          of the draw that breaks a tie in the overall choice.
        - ``source`` (dict): the ``task`` as written in the file (a path,
          or the task itself), the ``description``, and ``task_preset``,
          the kind of task; kept beside the record, outside its id.
        - ``path`` (str or None): the spec file, as an absolute path;
          ``None`` for a spec given as a dictionary.

        The other attributes are internal, read when the experiment is
        planned.

    Raises
    ------
    FileNotFoundError
        If ``experiment`` is a path and no file is there.
    riseup.experiments.SpecRefused
        If the spec cannot run as written. The message names the field and
        what is wrong with it. Among the causes: a file that is not valid
        JSON; a required field missing (``task``, ``protocol``,
        ``weighting``, ``level_aggregation``, ``rungs``, ``metrics``,
        ``bootstrap`` and ``seed``), or a field it does not know; a task
        file that does not exist, or a task that fails its own checks; a
        value outside a field's choices, such as a protocol it does not
        have; a learner it does not have for the task, a setting outside
        what the learner accepts, an input written in a form it does not
        know, or a trivial baseline given inputs; a metric it does not have
        for the task, or ``accuracy`` reported without ``balanced_accuracy``
        beside it; an override that is not ``"<field>=<value>"``; or
        ``only_rungs`` naming a model the spec does not hold. It is a
        subclass of ``ValueError``.

    See Also
    --------
    - ``riseup.experiments.run``: plan, fit and score the experiment a
      spec describes, and write its record.
    - ``riseup.experiments.read_experiment``: read a recorded experiment
      back, with the spec it ran.

    Examples
    --------
    The examples read two of the example specs the documentation's pages
    on experiments show, ``group-nested.json`` and
    ``group-single-split.json``: save them in the folder you run the
    examples from. ``load`` reads no dataset folder, so no demo dataset is
    needed. The first spec runs four models under nested cross-validation:

    >>> from riseup import experiments
    >>> spec = experiments.load("group-nested.json")
    >>> spec.protocol, spec.inner, spec.refit
    ('nested_cv', 'holdout', True)
    >>> [(rung.name, rung.model) for rung in spec.rungs]
    [('baseline', 'dummy_prior'), ('logreg_steps', 'logreg'), ('logreg_steps_hr', 'logreg'), ('hgb_steps', 'hgb')]
    >>> spec.task.labelling, spec.task.split, spec.task.class_names, spec.task.positive_class
    ('group', 'by_group_5folds', ('case', 'control'), 'case')
    >>> spec.metrics["report"], spec.bootstrap
    (['auroc', 'brier'], {'n': 1000, 'seed': 0})

    The second runs a permutation control with 20 seeds, each its own
    model; ``only_rungs`` keeps two models, which makes another, smaller
    experiment:

    >>> len(experiments.load("group-single-split.json").rungs)
    22
    >>> small = experiments.load("group-single-split.json", only_rungs=["baseline", "logreg_steps"])
    >>> [rung.name for rung in small.rungs]
    ['baseline', 'logreg_steps']

    An override changes one field before the spec is checked, and a
    mistake is refused with its reason:

    >>> experiments.load("group-nested.json", overrides=["inner=cv"]).inner
    'cv'
    >>> experiments.load("group-nested.json", overrides=['metrics.report=["accuracy"]'])
    Traceback (most recent call last):
        ...
    riseup…SpecRefused: accuracy is never reported without balanced_accuracy beside it; name both
    """
    from riseup.experiments import gate
    from riseup.models import experiment as ex

    try:
        spec = ex.load_experiment(experiment, overrides=overrides, only_rungs=only_rungs)
    except ex.ExperimentError as error:
        raise SpecRefused(str(error)) from error
    try:
        check_scoring(spec)
        gate.check_selection(spec)
    except ValueError as error:
        raise SpecRefused(str(error)) from error
    return spec


def recording_factory(plan, options=None):
    """The trial contexts' factory an experiment's rounds record through.

    Every round fitted records its history, TensorBoard events and, with
    ``options.wandb``, its W&B run (``models.train.logging.recording``). W&B's
    mode is ``wandb_sink.mode_for_root(plan.root)``'s, the one decision
    (offline on a ``gs://`` root), and the floor its sink applies is
    ``wandb_sink.floor_for_root(plan.root)``'s: nothing over
    ``schema.DISCLOSURE_FLOOR`` participants or fewer, on any root.
    """
    from riseup.models.train.logging import recording, wandb_sink

    target = None
    if options is not None and options.wandb:
        target = recording.WandbTarget(
            project=options.wandb_project, entity=options.wandb_entity,
            mode=wandb_sink.mode_for_root(plan.root),
            floor=wandb_sink.floor_for_root(plan.root, filesystem=plan.filesystem),
        )
    return recording.recording_factory(wandb=target, filesystem=plan.filesystem)


def prepare(root, spec, *, filesystem=None, byte_budget: int | None = None, force_full_read: bool = False,
            options=None, recorded: bool = False):
    """The plan: ``models.experiment.plan_experiment``. Reads what it prices, fits nothing.

    ``options`` (``models.experiment.ExperimentOptions``) reach the planner,
    which checks them before anything is fitted (``--weights-budget-gib``
    refuses there, above the kept weights' estimate). ``recorded`` plans a
    recorded experiment to be read, not launched (``plan_experiment``).

    Raises
    ------
    models.experiment.BudgetRefused
        The reads over the byte budget.
    models.tasks.support.NotSupported
        The task cannot run on this root.
    ValueError
        A rung that cannot run as written (``ExperimentError``), or a priced
        read refused inside the task's build.
    """
    from riseup.models import experiment as ex

    return ex.plan_experiment(root, spec, filesystem=filesystem, byte_budget=byte_budget,
                              force_full_read=force_full_read, options=options, recorded=recorded)


def check_before_fitting(plan, *, device: str = "auto", memory_limit_bytes: int | None = None,
                         overwrite: bool = False, rescore: bool = False, byte_budget: int | None = None,
                         force_full_read: bool = False, progress: bool = True) -> None:
    """The refusals a plan meets once the machine and the run's settings are known, asked before anything is fitted.

    :func:`run` asks them once it has planned, and so does ``python -m riseup.run.experiment`` (``--dry-run``
    included), so each comes before the first round, never after the models listed before it are trained and saved:

    - a path the rounds would write that is longer than this computer allows (``experiments.places.long_path_refusal``
      at ``paths.path_length_limit()``: a Windows with long paths off), the one check the command makes;
    - a ``device`` this computer does not have, where a network would run on it (``models.experiment.check_device``);
    - a ``CalibratedClassifierCV`` rung whose folds, grouped by person, cannot divide the people of a fit it may make
      (``models.experiment.check_calibration_folds``: the fit's own rule, over the rows each fit would read);
    - a network's arrays above ``memory_limit_bytes``, priced for its largest round as that round will price them
      (:func:`network_memory`).

    ``overwrite`` and ``rescore`` as the run will be given them, for the device and the folds: a rescore fits nothing,
    and a round complete on the root is fitted again only with ``overwrite``, so neither is asked about one. Every
    network's arrays are priced whatever its rounds' state, since its turn assembles them before it reads a round's
    state, a rescore's included. Reads no epoch; at the sequence level the coverage blocks, priced against
    ``byte_budget``. ``progress`` shows the folds' check's bar, which a ``CalibratedClassifierCV`` rung alone has.

    Raises
    ------
    ValueError
        A path too long, saying by how much and what to shorten; a ``CalibratedClassifierCV`` rung's folds that cannot
        divide a fit's people, naming the rung and the fit (``models.experiment.ExperimentError``); the coverage read
        over the byte budget (``io.budget.OverBudget``).
    RuntimeError
        The device, naming the rungs that would run on it.
    models.data.arrays.MemoryLimitExceeded
        A network's arrays above the limit, naming the rung (a ``MemoryError``, worded as a refusal).
    """
    from riseup.experiments import places
    from riseup.models import experiment as ex
    from riseup.preprocessing.io import paths

    refusal = places.long_path_refusal(plan, limit=paths.path_length_limit())
    if refusal is not None:
        raise ValueError(refusal)
    ex.check_device(plan, device, overwrite=overwrite, rescore=rescore)
    ex.check_calibration_folds(plan, overwrite=overwrite, rescore=rescore, progress=progress)
    network_memory(plan, memory_limit_bytes=memory_limit_bytes, byte_budget=byte_budget,
                   force_full_read=force_full_read)


def network_memory(plan, *, memory_limit_bytes: int | None = None, byte_budget: int | None = None,
                   force_full_read: bool = False) -> dict[str, int]:
    """Each network's arrays priced at planning against the memory limit, refused above it before anything is fitted.

    A network's round holds its arrays in memory (``models.data.arrays.assemble``), and its rounds are fitted
    after the models listed before it, so a limit met there would come after those were fitted and saved. Priced
    here instead, for every array rung (``Rung.input_kind`` ``"array"``) whatever its rounds' state: its turn
    assembles its arrays before it reads a round's state, a rescore's and a complete round's included. Each is
    priced exactly as its largest round will be
    priced when it is reached: ``models.data.arrays.price_units`` (the layout and ``price_memory`` that ``assemble``
    uses, one definition) over the units of every part its rounds read
    (``models.experiment.array_round_units``), at its level, with its channels. No epoch is read; at the sequence
    level the coverage blocks the sequences are drawn from are, priced against the byte budget. The price is of
    the arrays alone, the quantity the limit bounds, as at fitting. An ``apply`` experiment's kept networks are
    applied, not fitted, and are not priced here.

    Parameters
    ----------
    plan : models.experiment.ExperimentPlan
    memory_limit_bytes : int, optional
        The limit the rounds will be held to; ``None`` is ``models.data.memory.MEMORY_LIMIT_BYTES``.
    byte_budget, force_full_read
        For the coverage read at the sequence level.

    Returns
    -------
    dict
        Rung -> the bytes its largest round's arrays will hold; empty without an array rung.

    Raises
    ------
    models.data.arrays.MemoryLimitExceeded
        A rung's arrays above the limit, naming the rung (a ``MemoryError``, worded as a refusal).
    """
    from riseup.models import experiment as ex

    networks = ([] if plan.spec.protocol == "apply" or plan.spec.novelty is not None
                else [rung.name for rung in plan.spec.rungs if rung.input_kind == "array"])
    if not networks:
        return {}
    # Imported only where a network is fitted, which loads torch anyway: an experiment without one never loads it.
    from riseup.models.data import arrays

    by_name = {rung.name: rung for rung in plan.spec.rungs}
    out: dict[str, int] = {}
    priced: dict[tuple, int] = {}
    for name in networks:
        rung = by_name[name]
        # The layout depends on the channels' count, not their names: rungs reading as many channels at the same
        # level over the same rounds hold arrays of the same size, priced once.
        key = (len(rung.channels), rung.level,
               tuple(sorted(int(i) for i in plan.jobs.loc[plan.jobs["rung"] == name, "round"])))
        if key not in priced:
            units = ex.array_round_units(plan, name)
            try:
                priced[key], _, _ = arrays.price_units(
                    units, plan.root, channels=list(rung.channels), epoch_length_s=plan.spec.task.unit.epoch_length_s,
                    level=rung.level,
                    sequence_max_gap_days=plan.spec.sequence_max_gap_days if rung.level == "sequence" else None,
                    filesystem=plan.filesystem, byte_budget=byte_budget, force_full_read=force_full_read,
                    memory_limit_bytes=memory_limit_bytes, warn_near=False)
            except arrays.MemoryLimitExceeded as error:
                raise arrays.MemoryLimitExceeded(
                    f"rung {name!r}, priced at planning for its largest round ({len(units):,} units): {error}",
                    n_bytes=error.n_bytes, limit=error.limit, statement=error.statement) from error
        out[name] = priced[key]
    return out


def run_rounds(
    plan,
    *,
    device: str = "auto",
    overwrite: bool = False,
    command: str | None = None,
    byte_budget: int | None = None,
    force_full_read: bool = False,
    progress: bool = True,
    rescore: bool = False,
    options=None,
):
    """Fit every round not yet complete, with ``analysis``'s functions lent to ``models``.

    ``models.experiment.run_experiment`` with :func:`_row_reducer`,
    :func:`_selection_scorer` and :func:`_round_threshold` (module docstring),
    the run's ``options`` (``models.experiment.ExperimentOptions``; the
    defaults when ``None``) and :func:`recording_factory`'s trial contexts, so
    every round fitted records its history and TensorBoard events, and its W&B
    run with ``options.wandb``; ``options.memory_limit_gib`` is the array
    rungs' memory ceiling, as it is Ward's at planning. With ``rescore``
    nothing is fitted: a round that is not complete is refused.

    Raises
    ------
    ValueError, NotImplementedError, MemoryError
        As ``run_experiment`` raises them: a round that cannot be fitted.
    RescoreRefused
        ``rescore`` met a round that is not complete.
    experiments.novelty.ChoiceAfterUnseal
        A novelty experiment that would make a new choice on a split whose
        ``task_evaluate`` has been unsealed (``experiments.novelty.check_choice``).
    """
    from riseup.models import experiment as ex
    from riseup.models import fit

    spec = plan.spec
    options = ex.ExperimentOptions() if options is None else options
    if getattr(spec, "novelty", None) is not None:
        # A novelty experiment's stream rounds are scored by analysis.novelty, lent as one object a rung's alarm grid.
        from riseup.experiments import novelty

        # No new choice once task_evaluate is unsealed on the split: refused here, before anything is fitted, and a
        # recorded experiment then fits nothing, as a rescore.
        choice = novelty.check_choice(plan, overwrite=overwrite, rescore=rescore)
        novelty.start_groups(plan)       # a participants column the groups cannot be read from: refused before a fit
        novelty.control_groups(plan)     # and so is a table of the controls' care that is missing or misread
        novelty.control_windows(plan)    # or one of their windows
        try:
            return ex.run_experiment(plan, overwrite=overwrite, command=command, progress=progress,
                                     rescore=rescore or choice.fits_nothing,
                                     options=options, novelty_scorings=novelty.scorings(plan))
        except fit.FitRequired as error:
            if rescore:
                raise RescoreRefused(f"--rescore rescores complete rounds only: {error}") from error
            raise novelty.ChoiceAfterUnseal(
                f"experiment {choice.analysis_id} is recorded and task_evaluate has been unsealed on its split, so "
                f"its rounds are read and never fitted again: {str(error).split('; run without')[0]}. Pass --choose-after-unseal to fit them and "
                "choose anew; the record will say so") from error
    from riseup.analysis import aggregate as aggregation

    scorer = None
    if spec.selection is not None:
        scorer = _selection_scorer(spec.task.kind, spec.task.level, level=spec.selection["level"],
                                   positive_class=spec.task.positive_class, aggregation=spec.unit_aggregation)
    # A vote is taken on unit rows at each round's cut, and analysis.experiment.evaluate takes it: reduced first, the
    # rows would be voted on twice. Its rows stay unit-level (run_experiment's reduce_rows=None).
    reduce_rows = (None if aggregation.get_aggregator(spec.unit_aggregation).needs_threshold
                   else _row_reducer(spec.unit_aggregation, spec.task.level, spec.task.target_kind))
    try:
        return ex.run_experiment(
            plan, device=device, overwrite=overwrite, command=command, byte_budget=byte_budget,
            force_full_read=force_full_read, progress=progress,
            reduce_rows=reduce_rows,
            selection_scorer=scorer,
            round_threshold=_round_threshold(spec),
            rescore=rescore,
            context_factory=recording_factory(plan, options),
            options=options,
            cluster_mapper=_cluster_mapper(spec),
        )
    except fit.FitRequired as error:
        raise RescoreRefused(f"--rescore rescores complete rounds only: {error}") from error


def record(plan, outcome, *, overwrite: bool = False, rescore: bool = False,
           progress: bool = True) -> dict[str, t.Any]:
    """Score the rounds' rows and write the record (:func:`score_and_record`), refusing to redo one silently.

    ``progress`` shows the scoring step's bar (``analysis.experiment.evaluate``'s), as :func:`run_rounds`'
    ``progress`` shows the rounds'; a novelty experiment's scoring shows none.

    An ``apply`` experiment on a root without labels has no scored rows, and
    neither has one whose every kept model may be scored over nobody there
    (``models.apply.whom_scored``: on the cohort it was kept on, a model whose
    experiment held nobody out for evaluation, ``nested_cv``'s final round):
    its kept models wrote their predictions (each application under
    ``runs/apply-<h16>/``) and there is nothing to score, so no record is
    written and ``models.kept.record_experiment`` is not called. The result
    then holds ``analysis_id`` ``None`` and the applications
    (:data:`UNSCORED_APPLY`'s fields; the runner says so, with each rung's
    reason from the outcome's ``scored_on``). Where the root holds labels, the
    same experiment id may already hold a record with results (written before
    its models were scored over nobody): it is refused as any recorded
    experiment is, and ``overwrite`` or ``rescore`` removes that record
    (``analysis.io.results.remove_experiment``; the result's ``removed`` names
    it), so none contradicts the run.

    An experiment already recorded is refused; the scoring models its rounds
    kept (``outcome.scoring_models``, with ``--keep-scoring-models``) are
    claimed under its id first (``models.kept.record_scoring``), so running a
    recorded experiment again with the option keeps them.

    Raises
    ------
    AlreadyRecorded
        The experiment is recorded, and neither ``overwrite`` nor ``rescore`` asks to redo it.
    NotScored
        ``analysis`` refused the rows; the fit runs stay written.
    NothingChosen
        A round in which no competing model could be scored on the selection data; the fit runs stay written.
    """
    from riseup.analysis.io import results as results_store

    if plan.spec.protocol == "apply" and outcome.rows.empty:
        # Predictions only: nothing to score, so no record and no kept-model pointer.
        unscored = {**UNSCORED_APPLY, "ties": [], "control_readings": [], "control_flags": [],
                    "permutation_p_values": [], "applications": list(outcome.record.get("applications", []))}
        if any(entry["labelled"] for entry in (outcome.record.get("scored_on") or {}).values()):
            # Labels, and nobody any rung may be scored over: an earlier record under this id holds other results.
            analysis_id = experiment_id(outcome)
            if results_store.experiment_exists(plan.root, analysis_id, filesystem=plan.filesystem):
                if not (overwrite or rescore):
                    raise AlreadyRecorded(analysis_id, outcome, f"{plan.root}/analysis/")
                results_store.remove_experiment(plan.root, analysis_id, filesystem=plan.filesystem)
                unscored["removed"] = analysis_id
        return unscored
    analysis_id = experiment_id(outcome)
    if (results_store.experiment_exists(plan.root, analysis_id, filesystem=plan.filesystem)
            and not (overwrite or rescore)):
        from riseup.models import kept

        # --keep-scoring-models on a recorded experiment: the rounds walked again saved their models; their
        # scoring records name the experiment, as recording would have.
        kept.record_scoring(plan, outcome, analysis_id)
        raise AlreadyRecorded(analysis_id, outcome, f"{plan.root}/analysis/")
    try:
        if getattr(plan.spec, "novelty", None) is not None:
            from riseup.experiments import novelty

            return novelty.score_and_record(plan, outcome, overwrite=overwrite or rescore)
        return score_and_record(plan, outcome, overwrite=overwrite or rescore, progress=progress)
    except NotScored:  # NothingChosen: said as it is
        raise
    except ValueError as error:
        raise NotScored(str(error)) from error


def run(
    root,
    experiment: str | pathlib.Path | t.Mapping[str, t.Any],
    *,
    overrides: t.Sequence[str] = (),
    only_rungs: t.Sequence[str] | None = None,
    filesystem=None,
    byte_budget: int | None = None,
    force_full_read: bool = False,
    device: str = "auto",
    overwrite: bool = False,
    rescore: bool = False,
    command: str | None = None,
    progress: bool = True,
    options=None,
) -> ExperimentRun:
    """Run one experiment: plan it, train every model in every round, score them and write the record.

    An *experiment* asks one question of a dataset folder (a label file and
    a split, read through the spec's ``task``) and answers it with one or
    more models. Its *protocol* decides who trains, chooses and is scored:
    under a single split (``single_split``) or nested cross-validation
    (``nested_cv``), the models are chosen between on data they were not
    trained on and scored on people they never saw; a ``descriptive``
    experiment trains and reads its models on the same people and chooses
    nothing; an ``apply`` experiment trains nothing, and applies models
    other experiments kept. ``run`` does it in four steps:

    1. It reads and checks the spec (:func:`load`).
    2. It plans the experiment on the folder, before anything is trained: it
       builds the *units* (the windows of the people in the split, each with
       its label where the task reads one), lays out the *rounds* the
       protocol asks for (one train, choose and score pass each), checks
       that every label file, split and feature set the spec names is there,
       and prices every read against the byte budget. It then checks what
       depends on this computer: that the paths the results would be saved
       under are not too long for it, and, where a model is a neural
       network, that the ``device`` is there and the network's arrays fit
       in ``options.memory_limit_gib``.
    3. It trains each model in each round and saves it, with its
       predictions, under ``runs/`` in the folder, and keeps one trained
       copy of each model, its *kept model*, which
       ``riseup.experiments.apply`` applies to a dataset folder (a
       permutation control keeps none). A round saved complete already is
       read back instead of trained again, so an experiment that stopped
       part-way resumes where it stopped when it is run again.
    4. It scores the predictions on the sets the protocol says, chooses one
       model on the model-selection data where the protocol chooses, and
       writes the *experiment record*, the folder ``analysis/ex-<id>/``.

    The id, ``ex-`` and 16 characters, is computed from the spec as
    recorded (``raw``, under :func:`load`'s Returns), the units, the
    folder's ``Acronym`` in ``dataset_description.json``, the build of its
    canonical tables and the inputs as found. It does not depend on the
    folder's path, so the same experiment run on a copy of the folder has
    the same id. An experiment already recorded is refused unless
    ``rescore`` or ``overwrite`` asks for it to be redone.

    Parameters
    ----------
    root : str or pathlib.Path
        The dataset folder. A cloud location such as
        ``"gs://bucket/study"`` is read and written when ``filesystem`` is
        given.
    experiment : str, pathlib.Path or mapping
        The spec, as :func:`load` takes it: the path of its JSON file, or
        its content in a dictionary.
    overrides : sequence of str, default ()
        Changes to the spec, each ``"<field>=<value>"``, as :func:`load`
        takes them. They change the experiment's id.
    only_rungs : sequence of str, optional
        Run only these models, as :func:`load` takes them. By default,
        every model of the spec. The spec recorded holds only these, so
        it is another experiment, with its own id.
    filesystem : pyarrow.fs.FileSystem, optional
        The filesystem holding ``root``, for a folder in cloud storage. By
        default, the local disk.
    byte_budget : int, optional
        The most the experiment may read, in bytes. Every read is priced
        when the experiment is planned, and the total is refused above the
        budget, as is a read that cannot be priced. By default, 3 GiB.
    force_full_read : bool, default False
        Read past the byte budget.
    device : {"auto", "cpu", "mps", "cuda"}, default "auto"
        Where a model that is a neural network trains and predicts:
        ``"auto"`` takes an NVIDIA GPU (CUDA) where there is one, else an
        Apple GPU (MPS), else the CPU. A GPU this computer does not have is
        refused when the experiment is planned, before anything is trained.
        Models trained on tables of features ignore it, so an experiment of
        those alone is never refused for it.
    overwrite : bool, default False
        Train every round again, including those saved complete, and write
        the record again.
    rescore : bool, default False
        Write the record again from the rounds saved, training nothing:
        every round must be saved complete. Refused together with
        ``overwrite``.
    command : str, optional
        The command line that started the run, saved in the record of
        each round trained. ``python -m riseup.run.experiment`` gives its
        own; by default, none.
    progress : bool, default True
        Show progress bars: one over the rounds, and one while the scores
        are computed. ``False`` shows neither.
    options : riseup.experiments.ExperimentOptions, optional
        How the experiment runs, beside what it computes: none of these
        changes a score or enters the experiment's id. Build it with
        ``riseup.experiments.ExperimentOptions(<field>=<value>, ...)``; a
        value of the wrong kind is refused there, with ``ValueError``. By default, nothing is
        asked for; each field's default is below. Its fields, each the
        option of ``python -m riseup.run.experiment`` with the same name:

        - ``search_hours`` (float): hours, counted from the start of the
          rounds, after which a search tries no more settings and pauses.
          The experiment then stops without a record, and running it again
          continues the search. By default, no limit.
        - ``weights_budget_gib`` (float): refuse the experiment when it is
          planned if the models it keeps are estimated to take more than
          this many GiB. By default, no limit.
        - ``memory_limit_gib`` (float): the most memory, in GiB, a model
          may be estimated to take. A Ward clustering estimated above it is
          refused when the experiment is planned; a neural network whose
          arrays are estimated above it is refused when its rounds come,
          before its own arrays are read, and the models trained before it
          stay saved. By default, 4.
        - ``wandb`` (bool), with ``wandb_project`` (str, required with it)
          and ``wandb_entity`` (str): send each round's scores to your own
          Weights & Biases account, online for a folder on this computer and
          offline for one in cloud storage. Only numbers are sent: a
          statistic of the data only where it is computed over more people
          than the higher of 20 and the ``DisclosureFloor`` the folder's
          ``dataset_description.json`` declares, and the computer's own
          measures such as its GPU use; never a model's weights, the
          console, the code or the git state. By default, off.
        - ``keep_scoring_models`` (bool): keep, beside each kept model, the
          model each round scored its held-out people with. It changes no
          training, choice or score, and is refused for a ``descriptive``
          or ``apply`` experiment, which holds nobody out. By default, off.
        - ``workers`` (int), ``record_workers`` (int), ``unseal_evaluate``
          (bool) and ``choose_after_unseal`` (bool): for an experiment of
          the kind still under development, whose options are on the
          command's card; refused for every other.

    Returns
    -------
    ExperimentRun
        What the run did, in three attributes:

        - ``plan``: the experiment as planned, before anything was
          trained, with ``spec`` (as :func:`load` returns it), ``jobs`` (a
          table with one row per model and round: ``rung``, the model;
          ``outer``, the round, ``0`` under a single split, and under
          nested cross-validation the fold it scores or ``"final"`` for the
          model kept at the end; and ``state``, what was saved for it then,
          such as ``"absent"`` or ``"complete"``),
          and ``priced`` (each read and its size in bytes).
        - ``outcome``: what the rounds produced, with ``jobs`` (the same
          rows, ``state`` now ``"fitted"``, ``"skipped"`` for a round read
          back, or ``"failed"`` where the model has no trained model in
          that round), ``rows`` (the scored rows: each model's score for
          each person it scored on the evaluation data, or each session or
          occasion at those levels, beside the label; under a single split
          the evaluation set's, under nested cross-validation each round's
          evaluation fold's), ``selection`` (under a single split, the same
          for the model-selection set; ``None`` under nested
          cross-validation) and ``record`` (the record as the rounds left
          it, before scoring; ``riseup.experiments.read_experiment`` reads
          the record as written).
        - ``scored`` (dict): what was scored and written. Its entries:
          ``analysis_id``, the experiment's id; ``written_to``, the
          experiment record's folder; ``results``, the scores, one row per
          model, set, fold and metric, with ``value``, its interval
          (``ci_low``, ``ci_high``) and the counts of people scored (under
          nested cross-validation each model's row over all folds is read
          on the rounds' evaluation folds, so ``task_set`` is empty, and a
          row ``overall_choice@rounds`` scores the whole procedure, each
          round's choice scored on that round's evaluation fold);
          ``paired``, the difference between each pair of models' scores
          (``rung_b`` minus ``rung_a``), with its interval; ``balance``,
          how far apart the groups sit on the calendar of their windows
          (``month_sin``, ``month_cos``, ``year`` and
          ``days_since_first_day``), set by set, or ``None`` for a question
          with no positive group; ``trials``, each setting a search tried with
          its score, or ``None`` where no model searches; ``ties``, the
          settings tied at the best score; ``control_readings``,
          ``control_flags`` and ``permutation_p_values``, each permutation
          control's draws read against chance, those flagged, and each
          model's permutation p-value from its control's draws (empty
          lists without a control); and ``overall_choice``, the model
          chosen (``chosen``), its score (``score``), the models tied with
          it (``tied``) and the data it was chosen on (``selection_data``),
          or ``None`` for an experiment that chooses nothing
          (``descriptive`` or ``apply``). Every table returned holds the
          experiment's id in ``analysis_id``, as the files written do;
          ``riseup.experiments.read_experiment`` reads them back.

        An ``apply`` experiment whose kept models may be scored over
        nobody in the folder, or which finds no labels there, writes the
        models' predictions and no record: its ``scored`` then has
        ``analysis_id`` ``None`` and lists the applications written under
        ``applications``.

    Raises
    ------
    FileNotFoundError
        If ``experiment`` is a path and no file is there.
    riseup.experiments.SpecRefused
        If the spec cannot run as written (:func:`load`'s Raises). Nothing
        has been read.
    ValueError
        When the experiment is planned, before anything is trained: if
        ``root`` is a cloud location and no ``filesystem`` is given; if the
        folder's ``dataset_description.json`` declares no ``Acronym``, or
        a blank one (the message a folder that does not exist gives too); if a label
        file, a split or a feature set the spec names is not in the
        folder, the message naming the file it looked for (for a feature
        set, also the sets the folder holds); if the task cannot be
        built on this folder, such as a split with no folds under nested
        cross-validation or a fold holding none of one group; if the reads
        are over the byte budget, or a read cannot be priced, unless
        ``force_full_read``; if an ``options`` field does not apply to this
        experiment, or the models kept are estimated above
        ``weights_budget_gib``, or a Ward clustering above
        ``memory_limit_gib``; if a path the results would be saved under is
        longer than this computer allows (a Windows with long paths off: the
        message says by how much, and what to shorten); if a
        ``CalibratedClassifierCV`` model's folds, grouped by person, cannot
        divide the people of a fit it may make, the message naming the model
        and the fit (one reading an embedding set, or whose search draws its
        ``cv`` or its ``estimator``, is refused at that fit instead). When the
        rounds start: if an embedding set a model reads has not been computed yet,
        the message naming the command that computes it. While the rounds
        run, for an experiment of the kind still under development: if a
        model's search ends with no setting that could be scored, or it
        would choose again on a split whose evaluation set an experiment
        has read with ``unseal_evaluate``, without ``choose_after_unseal``. (In every other experiment, a search with
        no setting that could be scored leaves its model out of that round,
        and the experiment goes on without it there.)
    riseup.experiments.RescoreRefused
        With ``rescore``, if a round is not saved complete, or, before
        anything is read, if ``overwrite`` is given too: a rescore trains
        nothing. It is a subclass of ``ValueError``.
    riseup.experiments.NothingChosen
        If in some round no competing model could be scored on the
        model-selection data, so nothing can be chosen there: the message
        gives each model's reason. Raised once every round is trained and
        before anything is scored, so no record is written and the rounds
        stay saved for the next run. It is a subclass of
        ``riseup.experiments.NotScored``.
    riseup.experiments.NotScored
        If the scoring refused the scored rows; the message says why. No
        record is written, and the rounds stay saved. It is a subclass of
        ``ValueError``.
    riseup.experiments.AlreadyRecorded
        If the experiment is recorded in the folder already and neither
        ``rescore`` nor ``overwrite`` is given; its ``analysis_id`` names
        it. Raised after the rounds, which are all saved complete and only
        read back, so it comes quickly; with a ``CalibratedClassifierCV``
        model, only after its folds are checked again, over every fit of a
        searched model or of a ``nested_cv`` final round, which takes about
        0.65 s per 10,000 people and 0.5 s per million rows of each such
        fit. It is not a ``ValueError``.
    riseup.experiments.SearchPaused
        If ``options.search_hours`` ran out during a search: nothing
        failed and nothing is recorded, and running the same experiment
        again continues the search. It is not a ``ValueError``.
    MemoryError
        If the computer ran out of memory while a search was trying a
        setting: the search pauses there, keeping the settings tried
        before it, and running the experiment again, with more memory
        free, continues it. Or, when the experiment is planned and before
        anything is trained, if a neural network's arrays are estimated
        above ``options.memory_limit_gib``, priced for its largest round
        (``riseup.models.data.arrays.MemoryLimitExceeded``, the message
        naming the model).
    RuntimeError
        If another process is writing the same round (its message names
        the process and when it started), or, when the experiment is
        planned and before anything is trained, if ``device`` names a GPU
        this computer does not have and a model would train or apply a
        neural network on it.

    See Also
    --------
    - ``riseup.experiments.load``: check a spec without reading any data.
    - ``riseup.experiments.read_experiment``: read a recorded experiment
      back.
    - ``riseup.experiments.headline``: an experiment's main result in a
      few rows.
    - ``riseup.experiments.apply``: apply a kept model to a dataset
      folder.

    Notes
    -----
    On macOS, in a notebook that will train or apply a neural network,
    call ``riseup.models.openmp.load_torch_first()`` before importing
    ``riseup.experiments``. Importing ``riseup.experiments`` loads
    scikit-digital-health, and on macOS PyTorch loaded after it crashes
    when it runs on several CPU threads, so RISE UP then limits PyTorch to
    one thread for the rest of the session, with a warning, and a network
    trains slowly. The function loads PyTorch first, at full speed.

    For a long experiment, use the command ``python -m riseup.run.experiment
    --data-root <folder> --experiment <spec>``, which runs the same four
    steps in a process of its own: it loads PyTorch first only where a model
    needs it, prints the plan before anything is trained, can be left
    running in a terminal, and ends with an exit code that says what
    happened. An experiment stopped on either route resumes from either.

    Examples
    --------
    The example runs an experiment in a copy of the models demo,
    ``riseup-demo-models``: 60 invented people, half of them cases and half
    controls, wearing a wristband that counts steps and, for all but two of
    them, records the heart rate, with a label file of their groups, a
    split and feature sets. Make it first, in a terminal:

    ```bash
    python -m riseup.run.demo --data-root riseup-demo-models --kind longitudinal --participants 60
    python -m riseup.run.labels --data-root riseup-demo-models --labelling group --column group --mode session
    python -m riseup.run.split --data-root riseup-demo-models --name by_group_5folds --n-folds 5 --stratify-labelling group
    python -m riseup.run.windowing --data-root riseup-demo-models --signal-column steps,hr_avg --max-gap-days 1 --descriptive-gate observed --hourly-wear-rule steps=flag_or_signal,hr_avg=flag --max-signal-value none --cosinor-transform steps=log1p,hr_avg=raw
    ```

    The spec is ``group-single-split.json``, one of the example specs the
    documentation's pages on experiments show, saved in the folder you run
    the example from. The copy, ``my-run``, leaves out the demo's finished
    experiments (``analysis/``) and trained models (``runs/``), so that the
    models are trained here: in a plain copy, the rounds the demo's own
    experiment trained would be read back instead, and the spec run in full
    would be found recorded already, since the id does not depend on the
    path. Delete ``my-run`` before you run the example again. ``only_rungs``
    keeps two of the spec's models, the trivial baseline and a logistic
    regression on step features, so the example takes a few seconds:

    >>> import shutil
    >>> from riseup import experiments
    >>> folder = shutil.copytree("riseup-demo-models", "my-run", ignore=shutil.ignore_patterns("analysis", "runs"))
    >>> done = experiments.run(folder, "group-single-split.json", only_rungs=["baseline", "logreg_steps"], progress=False)
    >>> done.outcome.jobs[["rung", "outer", "state"]]
               rung  outer   state
    0      baseline      0  fitted
    1  logreg_steps      0  fitted
    >>> done.scored["overall_choice"]["chosen"], done.scored["overall_choice"]["selection_data"]
    ('logreg_steps', 'task_select')
    >>> done.scored["written_to"]
    'my-run/analysis/ex-…'

    Each model's AUROC, on the model-selection set (``task_select``) the
    choice was made on and on the evaluation set (``task_evaluate``), 12
    people each:

    >>> results = done.scored["results"]
    >>> auroc = results[(results["metric"] == "auroc") & (results["fold"] == "all")]
    >>> auroc[["rung", "choice", "task_set", "value", "n_participants"]].round(2).reset_index(drop=True)
               rung      choice       task_set  value  n_participants
    0      baseline  not_chosen    task_select   0.50              12
    1  logreg_steps      chosen    task_select   0.61              12
    2      baseline  not_chosen  task_evaluate   0.50              12
    3  logreg_steps      chosen  task_evaluate   0.64              12

    Run again, the experiment is refused as recorded already:

    >>> experiments.run(folder, "group-single-split.json", only_rungs=["baseline", "logreg_steps"], progress=False)
    Traceback (most recent call last):
        ...
    riseup…AlreadyRecorded: experiment ex-… is already recorded under my-run/analysis/

    With ``rescore=True`` the record is written again from the rounds
    saved, and nothing is trained:

    >>> again = experiments.run(folder, "group-single-split.json", only_rungs=["baseline", "logreg_steps"],
    ...                         rescore=True, progress=False)
    >>> again.outcome.jobs["state"].tolist()
    ['skipped', 'skipped']
    """
    if rescore and overwrite:
        # Refused before anything is read, as the command refuses the pair when it reads its options.
        raise RescoreRefused("rescore=True and overwrite=True ask for opposite things: a rescore rewrites the record "
                             "from the rounds already trained and trains nothing, an overwrite trains them again; "
                             "pass one of them")
    spec = load(experiment, overrides=overrides, only_rungs=only_rungs)
    plan = prepare(root, spec, filesystem=filesystem, byte_budget=byte_budget, force_full_read=force_full_read,
                   options=options)
    # The path, the device, a calibrated rung's folds and the networks' memory, refused here as the command refuses
    # them, before any round.
    check_before_fitting(plan, device=device, memory_limit_bytes=None if options is None else options.memory_limit_bytes,
                         overwrite=overwrite, rescore=rescore, byte_budget=byte_budget,
                         force_full_read=force_full_read, progress=progress)
    if rescore:
        check_rescore(plan)
    outcome = run_rounds(plan, device=device, overwrite=overwrite, command=command, byte_budget=byte_budget,
                         force_full_read=force_full_read, progress=progress, rescore=rescore, options=options)
    return ExperimentRun(plan=plan, outcome=outcome, scored=record(plan, outcome, overwrite=overwrite,
                                                                     rescore=rescore, progress=progress))
