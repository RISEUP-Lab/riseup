"""Applying a kept model: its predictions on another root's units, and scored rows where that root has labels.

A **kept model**
(``models.kept``: a round's weights with its record of purpose, ``kept.json``)
scores the units of a **target root** -- another cohort, the same cohort under
another split, a root with no labels -- with nothing fitted on it:

1. **The model is found** from its kept reference (``kept.resolve``:
   ``<analysis_id>/<rung>`` on the root holding it, or its round's directory).
   🛑 A model kept on a ``gs://`` root is refused for any other root before any
   bucket is touched (weights leave governed storage only where the data's
   terms allow).
2. **The units are built from the kept task's unit definition** over the target
   root's coverage table, **without a label file and without a split**:
   every one-unit window of every participant (``tasks.units.unit_grid``). When
   the target holds the task's label file, the units its labels decide get
   their targets too (``tasks.units.build_units``), for the scored rows; the
   model never sees them.
3. **What would make the model's numbers mean something else is refused**,
   naming it: another unit or level (under the ``apply`` protocol, whose
   task spec must agree with the kept one's), other inputs -- a feature store
   absent, swept on another grid, or with another value of any of its
   ``CONFIG_KEYS``, or giving other columns than the model was fitted on, in
   another order -- and, when scoring, a class of the kept task the target's
   labels lack. Another cohort, another split, no labels: allowed.
4. **The model decides as it was evaluated**: a network's inputs are
   standardised with the statistics kept with it (never refitted on the
   target), and the application records the decision rule (threshold,
   aggregation, level) it decides by.
5. **The application is a run of its own**, ``<target>/runs/apply-<h16>/``
   (``schema.VERBS``' ``apply``: beside the training tree, never in it),
   written through ``models.io.runs`` under its own run marker: its
   ``manifest.json`` (the kept model as ``source``, the decision rule, the
   counts), ``predictions.parquet`` (``models.schema.PREDICTION_COLUMNS``, the
   rows carrying the application's own id) and, with labels,
   ``scored_rows.parquet`` (``models.schema.SCORED_ROW_COLUMNS``). Its id hashes
   the kept model (``kept_id``) and its decision rule, the target's cohort,
   canonical build and label file, the task's unit, level and classes, with
   labels the rule that makes them targets, and the inputs as found (for a
   ``demographics[...]`` source, the target's participants content over its
   columns too, ``tabular.demographics_version``) and, on another cohort, how
   the target's people were recruited: one kept model applied to one root is
   one application, whichever form named it, and a complete one is not redone.
6. **How the target's people were recruited**. The
   scores that depend on the mix of groups (``prevalence_dependent`` in
   ``analysis.metrics.registry``) are read only where the people were drawn
   from the population, the task's ``representative``. On the cohort the model
   was kept on, its study's answer is the target's too, and none is asked. On
   another cohort the kept study's answer describes the wrong people, so the
   application takes its own (:data:`REPRESENTATIVE_ANSWERS`, the two answers
   Study design ⑥ offers): it replaces the kept task's for the scored rows,
   enters the id and the manifest (``recruitment``), and is required where the
   target holds labels the application is scored on
   (:attr:`ApplicationPlan.needs_recruitment`).

**Scored at the kept cut-off** (external validation's
standard, TRIPOD): an application's scores that need a cut-off between two
groups are computed at the one its model was kept with (``kept.json``'s
``decision_rule["threshold"]``, its ``value``), never chosen again on the
target (:func:`kept_cutoff`). The application writes no metric; they are read
from its scored rows by ``riseup.experiments.readers.application_frames``.

``python -m riseup.run.apply`` is the command; the ``apply`` protocol of
``riseup.run.experiment`` calls the same :func:`plan` and :func:`run`, and hands
the scored rows to ``riseup.analysis``.
"""

from __future__ import annotations

import dataclasses
import time
import typing as t

import numpy as np
import pandas as pd

from riseup.models import kept as kept_mod
from riseup.models import registry, schema
from riseup.models.io import runs
from riseup.models.tasks import spec as task_spec
from riseup.preprocessing import schema as pre_schema
from riseup.preprocessing.io import budget, paths, run_marker

__all__ = [
    "Application",
    "ApplicationPlan",
    "ApplicationUnits",
    "REPRESENTATIVE_ANSWERS",
    "RecruitmentError",
    "SAME_COHORT",
    "apply",
    "application_units",
    "array_inputs",
    "check_inputs",
    "check_task",
    "input_prices",
    "kept_cutoff",
    "kept_task",
    "plan",
    "recruitment_needed_message",
    "run",
    "same_cohort",
    "table_inputs",
    "units_prices",
]

_PID = pre_schema.PARTICIPANT_ID_COLUMN
_KEY = list(schema.UNIT_KEY)
#: Fields of ``kept.json``'s ``task`` that are not the task spec's own (``TaskSpec.to_dict``).
_TASK_EXTRAS: tuple[str, ...] = ("states", "kind")


def kept_task(kept: kept_mod.KeptModel):
    """The kept model's task spec (``tasks.spec.TaskSpec``), rebuilt from its ``kept.json``'s ``task``, its classes in
    the order the kept round was fitted in.

    ``kept.json`` maps each class to its states and is written with sorted keys, so the order it gives is
    alphabetical; a model's outputs follow the class indices its round was fitted with, which the round's manifest
    records (``class_names``, a list, written by every fit). The order is read from there, so an applied model labels
    its columns as they were fitted.

    Raises
    ------
    kept.KeptRefused
        A task of three classes or more whose round's manifest records no class order, or another set of classes
        than its ``kept.json``: which column is which class cannot be told. (A binary task's one output is its
        positive class's in either order.)
    """
    from riseup.models.tasks import spec as task_spec

    body = {k: v for k, v in dict(kept.record["task"]).items() if k not in _TASK_EXTRAS}
    task = task_spec.load(body)
    if task.target_kind != "classes" or task.clustering:
        # A value task has no class; a clustering model's outputs are its clusters, never its task's classes.
        return task
    order = (runs.read_manifest(kept.directory, filesystem=kept.filesystem) or {}).get("class_names")
    if not order or sorted(order) != sorted(task.class_names):
        if len(task.classes) > 2:
            raise kept_mod.KeptRefused(
                f"the kept round {kept.round_id} records no class order its model's outputs follow (its manifest's "
                f"class_names: {order!r}; its kept.json's classes: {sorted(task.class_names)}), so which column is "
                "which class cannot be told. Keep it again (fit the round again)")
        return task
    rank = {name: i for i, name in enumerate(order)}
    return dataclasses.replace(task, classes=tuple(sorted(task.classes, key=lambda pair: rank[pair[0]])))


def check_task(task, kept_task_) -> None:
    """Refuse a task spec whose units, level, target kind or classes are not the kept model's, naming
    what differs: a number is never read as a class's probability.

    A **value** task's labelling is compared too: there the label file's name is the only thing saying the
    number is on the same scale (an HDRS total, not a YMRS one). A classification task's is not, so a kept
    classifier applies to another cohort whose label file has another name and the same classes (``apply`` runs on
    any dataset)."""
    differs = []
    if task.target_kind != kept_task_.target_kind:
        differs.append(f"target kind {task.target_kind!r} (the model's: {kept_task_.target_kind!r})")
    if task.target_kind == "value" and task.labelling != kept_task_.labelling:
        differs.append(f"labelling {task.labelling!r} (the model's: {kept_task_.labelling!r}; a value's scale is "
                       "named by its labelling)")
    if task.unit != kept_task_.unit:
        differs.append(f"unit {_unit_text(task.unit)} (the model's: {_unit_text(kept_task_.unit)})")
    if task.level != kept_task_.level:
        differs.append(f"level {task.level!r} (the model's: {kept_task_.level!r})")
    if tuple(task.class_names) != tuple(kept_task_.class_names) or task.positive_class != kept_task_.positive_class:
        differs.append(f"classes {list(task.class_names)} with positive class {task.positive_class!r} (the model's, "
                       f"in the order it was fitted in: {list(kept_task_.class_names)}, {kept_task_.positive_class!r})")
    if differs:
        raise kept_mod.KeptRefused(
            "the task spec asks for " + "; ".join(differs) + ": a model scores the units, at the level and for the "
            "classes it was kept for, and another would read its numbers as something else")


def _unit_text(unit) -> str:
    return (f"{unit.length} day(s) every {unit.step_size} at {unit.epoch_length_s} s, gap budget "
            f"{unit.max_gap_days} (length, step_size, epoch_length_s, max_gap_days)")


# --- the units, without a label file or a split -----------------------------------------------


@dataclasses.dataclass(frozen=True)
class ApplicationUnits:
    """A target root's units for a task, and its labelled ones when it holds the task's label file.

    Attributes
    ----------
    units : pandas.DataFrame
        Every unit of the task's grid over the root's coverage table, the
        observation columns (``tasks.units.OBSERVATION_COLUMNS``; ``outer_fold``
        null): what the model predicts.
    labelled : pandas.DataFrame or None
        The units the root's labels decide, with their targets
        (``tasks.units.units_columns`` of the task's target kind, and
        ``occasion_id`` where the label file groups sessions into occasions);
        ``None`` on a root without a label file of the task's name and kind
        (``models.schema.LABEL_KIND_OF_TARGET``).
    labelling : preprocessing.outcomes.labels.Labelling or None
    occasions : pandas.DataFrame or None
    priced : dict
        What the reads cost, in bytes.
    """

    units: pd.DataFrame
    labelled: pd.DataFrame | None
    labelling: t.Any
    occasions: pd.DataFrame | None
    priced: dict


def _split_frame(task, root, *, filesystem, byte_budget) -> pd.DataFrame | None:
    """The task's split, read only when its representative subsample is a split column; ``None`` otherwise."""
    from riseup.models.tasks import spec as task_spec

    if task.representative is None or task.representative == task_spec.REPRESENTATIVE_ALL:
        return None
    from riseup.preprocessing.outcomes import split_files

    try:
        frozen = split_files.read_frozen_split(root, task.split, filesystem=filesystem, byte_budget=byte_budget,
                                               allow_unfrozen=True)
    except FileNotFoundError as error:
        raise kept_mod.KeptRefused(
            f"the task's representative subsample is a column of split {task.split!r} ({task.representative.column}), "
            f"and this root holds no such split: {error}") from error
    return frozen.frame


def units_prices(root, task, *, filesystem=None) -> dict[str, int | None]:
    """What :func:`application_units` reads, priced from listings and footers before anything is read: the coverage
    table at the task's unit resolution. The label file and a split are priced by their own reads."""
    return {"coverage": budget.table_bytes(root, table="coverage", filesystem=filesystem,
                                           epoch_length_s=task.unit.epoch_length_s)}


def application_units(root, task, *, filesystem=None, byte_budget: int | None = None,
                      force_full_read: bool = False) -> ApplicationUnits:
    """The task's units on ``root``, built without a label file or a split, and its labelled ones (module docstring).

    A task reading matched sets is applied to the unmatched units: matched
    sets are a split's way of scoring, and an application reads no split for
    its units. The representative flag is read only for the labelled units
    (from the task's split when it names a column of one): the predictions
    carry none.

    Raises
    ------
    tasks.support.NotSupported
        No coverage table at the unit's resolution.
    kept.KeptRefused
        A label file in another mode, a units table refused
        (``tasks.units.UnitsRefused``), or a representative subsample named by
        a split column on a labelled root without that split.
    """
    from riseup.models.tasks import support
    from riseup.models.tasks import units as task_units
    from riseup.preprocessing.io import canonical
    from riseup.preprocessing.outcomes import labels

    task = dataclasses.replace(task, matched=False)
    priced = units_prices(root, task, filesystem=filesystem)
    coverage = support.read_coverage(root, task.unit.epoch_length_s, filesystem=filesystem, byte_budget=byte_budget,
                                     force_full_read=force_full_read)
    regime = canonical.dataset_deployment_regime(root, filesystem=filesystem)
    # The observation grid of every person of the root: the one grid function, no split; its units built
    # without a label file by the one label-free unit build (tasks.units.unlabelled_units).
    grid = task_units.observation_grid(coverage, task.unit, participant_ids=None, deployment_regime=regime)
    units = task_units.unlabelled_units(grid)
    if not task.labelled:
        # A task with no labelling (a clustering task) has no label file to score against.
        return ApplicationUnits(units=units, labelled=None, labelling=None, occasions=None, priced=priced)
    try:
        labelling = labels.read_labelling(root, task.labelling, filesystem=filesystem, byte_budget=byte_budget,
                                          force_full_read=force_full_read)
    except FileNotFoundError:
        return ApplicationUnits(units=units, labelled=None, labelling=None, occasions=None, priced=priced)
    if labelling.mode != task.labelling_mode:
        raise kept_mod.KeptRefused(f"the label file {task.labelling!r} is in {labelling.mode} mode, and the task reads "
                                   f"{task.labelling_mode} mode")
    from riseup.models import schema as models_schema

    wanted = models_schema.LABEL_KIND_OF_TARGET[task.target_kind]
    if labelling.kind != wanted:
        # A file of another kind holds no labels of the task's kind: predictions only, unvalidated.
        return ApplicationUnits(units=units, labelled=None, labelling=None, occasions=None, priced=priced)
    frame = _split_frame(task, root, filesystem=filesystem, byte_budget=byte_budget)
    everyone = pd.Index(sorted(units[_PID].astype(str).unique()))
    folds = pd.Series(pd.array([pd.NA] * len(everyone), dtype="Int64"), index=everyone)
    split_frame = frame if frame is not None else pd.DataFrame({_PID: pd.array(list(everyone), dtype="string")})
    try:
        labelled = task_units.build_units(task, coverage=coverage, label_rows=labelling.rows, task_folds=folds,
                                          split_frame=split_frame, deployment_regime=regime)
    except task_units.UnitsRefused as error:
        raise kept_mod.KeptRefused(f"the target root's labels: {error}") from error
    occasions = task_units.occasion_map(labelling.rows)
    labelled = task_units.with_occasions(labelled, occasions) if occasions is not None else labelled
    return ApplicationUnits(units=units, labelled=labelled.reset_index(drop=True), labelling=labelling,
                            occasions=occasions, priced=priced)


# --- the plan ---------------------------------------------------------------------------------


#: Said when a kept model is applied to the cohort it was kept on (its ``kept.json``'s ``provenance.cohort`` is the
#: target root's ``Acronym``): printed by ``riseup.run.apply`` and an ``apply`` experiment's plan, and recorded in the
#: application's manifest (``same_cohort``). Provisional: nothing is refused and nothing else changes; whether to warn
#: louder or refuse is left open.
SAME_COHORT: str = ("this model was kept on the target root's own cohort, so the target may hold people it was chosen "
                    "and fitted on: its scores there are no estimate of its performance")


def same_cohort(record: t.Mapping[str, t.Any], cohort: str) -> str | None:
    """:data:`SAME_COHORT` when the kept record's cohort (``provenance.cohort``) is ``cohort``, else ``None``."""
    return SAME_COHORT if str((record.get("provenance") or {}).get("cohort")) == str(cohort) else None


#: How the people of the root a model kept on another cohort is applied to were recruited
#: (module docstring, item 6): ``riseup.run.apply --representative``'s answers, each mapped to the task's
#: ``representative`` it gives (``tasks.spec``'s forms). They are Study design ⑥'s first two answers
#: (``viz.views.split_use.recruitment_options``, keyed alike): ``"none"``, a number chosen for each group, as in a
#: case-control study, names nobody as drawn from the population; ``"all"`` names everyone. A marked part (⑥'s third)
#: is a column of a split, and an application reads no split.
REPRESENTATIVE_ANSWERS: dict[str, t.Any] = {"none": None, "all": task_spec.REPRESENTATIVE_ALL}


class RecruitmentError(ValueError):
    """How the target's people were recruited is asked where it is not (the model's own cohort, or an ``apply``
    experiment, whose task states its own), or not answered where the scores depend on it."""


def recruitment_needed_message(plan_: "ApplicationPlan") -> str:
    """What :attr:`ApplicationPlan.needs_recruitment` refuses with: the cohorts, why the answer matters, the answers."""
    kept_cohort = (plan_.kept.record.get("provenance") or {}).get("cohort")
    answers = " or ".join(f"{k!r}" for k in REPRESENTATIVE_ANSWERS)
    return (f"the model was kept on cohort {kept_cohort!r} and this root is cohort {plan_.spec.cohort!r}, whose labels "
            "score it: say how the people here were recruited (representative: "
            f"{answers}; --representative on the command line). 'none': a number chosen for each group, as in a "
            "case-control study, so the scores that depend on the mix of groups are not reported (they change with "
            "the share of each group even when the model does not); 'all': drawn from the population the question is "
            "about, so they are. The kept study's answer describes its own people, not these")


def kept_cutoff(rule: t.Mapping[str, t.Any] | None) -> dict[str, t.Any] | None:
    """The cut-off a kept model decides by, as the threshold policy its application is scored at: ``{"policy":
    "fixed", "value": <the kept value>}``; ``None`` where the rule keeps none.

    The one reading of a kept rule's cut-off for scoring (module docstring): the number fixed when the model was kept
    (``models.experiment._decision_threshold``: ``{"policy", "value"}`` and a tuned one's ``objective``), whatever
    policy chose it, so nothing is chosen again on the root the model is applied to. A rule written as a bare number
    is read as that number.

    Raises
    ------
    ValueError
        A threshold that is neither null, a finite number, nor a mapping holding one as ``value``.
    """
    held = (rule or {}).get("threshold")
    if held is None:
        return None
    value = held.get("value") if isinstance(held, t.Mapping) else held
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        raise ValueError(f"the kept decision rule's threshold is not a cut-off it can be scored at: {held!r}")
    return {"policy": "fixed", "value": float(value)}


@dataclasses.dataclass(frozen=True)
class ApplicationPlan:
    """One application, decided before anything is written (:func:`plan`).

    Attributes
    ----------
    root, filesystem
        The target root.
    kept : kept.KeptModel
    task : tasks.spec.TaskSpec
        The units' task: the kept one, or the ``apply`` experiment's (checked equal in unit, level and classes).
    units : ApplicationUnits
    spec : runs.RunSpec
        The application's identity (``verb`` ``apply``).
    run_id : str
        ``apply-<h16>``.
    directory : Path or str
    state : str
        ``runs.run_state`` of its directory at planning.
    priced : dict
        What each read costs, in bytes (``None`` when unpriced).
    same_cohort : str or None
        :data:`SAME_COHORT` when the model was kept on the target's own cohort (:func:`same_cohort`).
    domain : dict
        ``{"kept", "target", "warnings", "notices"}``: the domain the model was
        developed in (``kept.json``'s ``provenance.domain``, ``None`` for an
        older record), the target's over the application's participants
        (``data/domain.read_domain``) and what differs
        (``data/domain.compare_domains``): printed, written into the manifest,
        outside every id.
    recruitment : str or None
        How the target's people were recruited, a key of
        :data:`REPRESENTATIVE_ANSWERS`, as given for a model kept on another
        cohort: in the id and the manifest (``recruitment``), the task's
        ``representative`` its answer. ``None`` where none was given.
    """

    root: t.Any
    filesystem: t.Any
    kept: kept_mod.KeptModel
    task: t.Any
    units: ApplicationUnits
    spec: runs.RunSpec
    run_id: str
    directory: t.Any
    state: str
    priced: dict
    same_cohort: str | None = None
    domain: dict = dataclasses.field(default_factory=dict)
    recruitment: str | None = None

    @property
    def labelled(self) -> bool:
        return self.units.labelled is not None

    @property
    def needs_recruitment(self) -> bool:
        """Whether how the target's people were recruited must be given before this application is written (module
        docstring, item 6): the model was kept on another cohort, the target holds labels its scores are read
        against, the model is no clustering (its application is compared with a label, never scored), and no
        answer was given. ``riseup.run.apply`` and :func:`apply` refuse it then (:class:`RecruitmentError`)."""
        return (self.same_cohort is None and self.labelled and self.recruitment is None
                and not _is_clustering(self.kept.record))

    @property
    def validated(self) -> bool:
        """Whether anything validates the application's outputs: the kept model was validated
        (its ``kept.json`` says no ``validated: false``) and the target root holds labels of the task's kind.
        Otherwise its outputs are **unvalidated pseudo-labels**, and its manifest (``validated: false``, the
        key written only then, as in ``kept.json``) and the console say so."""
        return self.labelled and self.kept.record.get("validated", True) is not False


def check_inputs(root, record: t.Mapping[str, t.Any], task, *, filesystem) -> dict[str, t.Any]:
    """The kept model's inputs as the target root holds them, or the refusal naming what differs.

    A feature set must be the target root's current one (``tabular.check_store``:
    its grid, and swept from the root's build) and swept with the same settings
    as the one the model read: every one of ``features.CONFIG_KEYS``, compared by
    ``features.config_differences``. Also refused: a channel or a night column the target root declares unusable
    (``canonical.dataset_unusable_columns``), and a night set on a root with no
    complete intervals table. The returned dict, all of it but ``columns``,
    enters the application's id; ``night_sets`` only when the model reads one.
    """
    from riseup.models.data import tabular
    from riseup.preprocessing.io import canonical, features

    inputs = record["inputs"]
    try:
        unusable = canonical.dataset_unusable_columns(root, filesystem=filesystem)
    except ValueError as error:
        raise kept_mod.KeptRefused(str(error)) from error
    if inputs.get("kind") == "array":
        if int(inputs["epoch_length_s"]) != int(task.unit.epoch_length_s):
            raise kept_mod.KeptRefused(f"the kept model reads epochs at {inputs['epoch_length_s']} s and the task's "
                                       f"units are at {task.unit.epoch_length_s} s")
        declared = [c for c in inputs["channels"] if c in unusable.get("epochs", {})]
        if declared:
            raise kept_mod.KeptRefused(f"the kept model reads channel {declared[0]!r}, and " + canonical.unusable_message(
                root, "epochs", declared[0], unusable["epochs"][declared[0]]))
        # The shape: every channel the network was fitted on must be a column of the target's epochs, and hold
        # a value somewhere: a conformant table has every declared channel's column, so a channel the target's
        # device does not record is a column null in every row, which would be fed as masks everywhere.
        held = canonical.epoch_table_columns(root, int(inputs["epoch_length_s"]), filesystem=filesystem)
        if held is None:
            raise kept_mod.KeptRefused(f"the kept network reads epochs at {inputs['epoch_length_s']} s, and the "
                                       "target root holds no epoch table at that resolution")
        absent = [c for c in inputs["channels"] if c not in held]
        if absent:
            raise kept_mod.KeptRefused(f"the kept network reads channel(s) {absent}, which the target root's epoch "
                                       f"table at {inputs['epoch_length_s']} s does not hold: it cannot be fed")
        empty = canonical.epoch_columns_without_values(root, int(inputs["epoch_length_s"]), inputs["channels"],
                                                       filesystem=filesystem)
        if empty:
            raise kept_mod.KeptRefused(f"the kept network reads channel(s) {empty}, which the target root's epoch "
                                       f"table at {inputs['epoch_length_s']} s holds no value of in any row (its "
                                       "device does not record them): they would be fed as masks everywhere")
        return {"channels": list(inputs["channels"]), "epoch_length_s": int(inputs["epoch_length_s"])}
    night_sets = dict(inputs.get("night_sets") or {})
    if night_sets:
        try:
            tabular.check_intervals(root, filesystem=filesystem)
        except ValueError as error:
            raise kept_mod.KeptRefused(f"the kept model reads night set(s) {sorted(night_sets)}: {error}") from error
        for name, body in night_sets.items():
            declared = [c for c in body["columns"] if c in unusable.get("intervals", {})]
            if declared:
                raise kept_mod.KeptRefused(f"the kept model's night set {name!r} reads {declared[0]!r}, and "
                                           + canonical.unusable_message(root, "intervals", declared[0],
                                                                        unusable["intervals"][declared[0]]))
    found: dict[str, t.Any] = {}
    for text in inputs["sources"]:
        source = tabular.parse_source(text)
        if source.kind == "embeddings":
            raise kept_mod.KeptRefused(f"source {text!r} reads an embedding run of the root the model was kept on; "
                                       "it cannot be read on another root")
        if source.kind == "covariates" and (inputs.get("covariate_sets") or {}).get(source.name, {}).get("permute"):
            raise kept_mod.KeptRefused(f"source {text!r} is a null reference (each person reads another's record): it "
                                       "is no model to apply")
        if source.kind not in ("features", "window_qc"):
            continue
        try:
            config = tabular.check_store(root, source.name, task.unit, filesystem=filesystem)
        except ValueError as error:
            raise kept_mod.KeptRefused(f"the kept model reads feature store {source.name!r}, and the target root's "
                                       f"is not the same: {error}") from error
        kept_config = (inputs.get("stores") or {}).get(source.name) or {}
        # Every setting, one the kept record lacks read as None (features.config_differences): a model kept from a
        # feature set swept before a setting existed is refused until kept again.
        differs = features.config_differences(config, kept_config)
        if differs:
            detail = "; ".join(f"{k}: {held!r} here, {kept_!r} for the model" for k, (held, kept_) in differs.items())
            raise kept_mod.KeptRefused(
                f"the feature store {source.name!r} on the target root was swept with other settings than the one the "
                f"kept model read ({detail}): its values mean something else, so the model is not applied to them")
        found[source.name] = {k: config.get(k) for k in features.CONFIG_KEYS if k in config}
    out = {"sources": list(inputs["sources"]), "stores": found, "columns": list(inputs.get("columns") or [])}
    if night_sets:
        # Only when read, so an application of a model reading none keeps its id.
        out["night_sets"] = night_sets
    return out


def _participants_versions(root, sources: t.Sequence[str], *, filesystem) -> dict[str, str]:
    """The target root's content version of each ``demographics[...]`` source the kept model reads.

    Source text -> ``tabular.demographics_version`` over the target's
    participants file and its dictionary; empty when the model reads no such
    source, which reads nothing.

    Raises
    ------
    kept.KeptRefused
        No participants file on the target, one that cannot be read, or one
        without a column a source names.
    """
    from riseup.models.data import tabular
    from riseup.preprocessing.tables import participants as participants_table

    texts = [text for text in sources if tabular.parse_source(text).kind == "demographics"]
    if not texts:
        return {}
    try:
        people = participants_table.read_participants(root, filesystem=filesystem)
        dictionary = participants_table.read_dictionary(root, filesystem=filesystem)
    except (FileNotFoundError, ValueError) as error:
        raise kept_mod.KeptRefused(f"the kept model reads {texts}, from the target root's participants file: "
                                   f"{error}") from error
    out = {}
    for text in texts:
        try:
            out[text] = tabular.demographics_version(people, tabular.parse_source(text), dictionary)
        except ValueError as error:
            raise kept_mod.KeptRefused(f"source {text!r} on the target root: {error}") from error
    return out


def input_prices(target_root, record: t.Mapping[str, t.Any], *, epoch_length_s: int,
                 filesystem=None) -> dict[str, int | None]:
    """What a kept model reads on the target root beside the units, priced from listings and footers before anything
    is read: a network's epochs, a table model's sources, and the daily table's device models where the model reads
    wearables (its domain, ``data.domain.read_domain``).

    Parameters
    ----------
    target_root : Path or str
    record : mapping
        The model's ``kept.json``.
    epoch_length_s : int
        The task's unit resolution, at which a table model's sources are read.
    filesystem : pyarrow.fs.FileSystem, optional
    """
    from riseup.models.data import domain as domain_mod

    inputs = record["inputs"]
    priced: dict[str, int | None] = {}
    if inputs.get("kind") == "array":
        priced["epochs"] = budget.table_bytes(target_root, table="epochs", filesystem=filesystem,
                                              epoch_length_s=int(inputs["epoch_length_s"]))
    elif inputs["sources"]:
        from riseup.models.data import tabular

        priced.update(tabular.price_sources(target_root, [tabular.parse_source(s) for s in inputs["sources"]],
                                            filesystem=filesystem, epoch_length_s=epoch_length_s))
    daily = domain_mod.daily_source_bytes(target_root, filesystem=filesystem) if domain_mod.reads_wearables(
        inputs) else None
    if daily is not None:
        priced["daily"] = daily
    return priced


def plan(
    target_root: paths.StorePath,
    kept: t.Any,
    *,
    kept_root: t.Any = None,
    task: t.Any = None,
    units: ApplicationUnits | None = None,
    representative: str | None = None,
    filesystem=None,
    byte_budget: int | None = None,
    force_full_read: bool = False,
) -> ApplicationPlan:
    """Find the kept model, build the target's units, check every input, price the reads, name the run. Writes nothing.

    On another cohort than the model was kept on, the kept task's answer to how
    the people were recruited is set aside (module docstring, item 6): the
    units are built with ``representative``'s (none read from a split), or with
    none while it is not given, and :attr:`ApplicationPlan.needs_recruitment`
    says whether the application may be written without it. A planned
    application is never refused for it here: an explanation on another root
    reads its units and scores nothing it depends on.

    Parameters
    ----------
    target_root : Path or str
        The root the model is applied to.
    kept : str or kept.KeptModel
        A kept reference (``<analysis_id>/<rung>`` or a round's directory), or a model found already.
    kept_root : Path or str, optional
        Where ``<analysis_id>/<rung>`` is resolved; the target root when ``None``.
    task : tasks.spec.TaskSpec, optional
        The units' task (the ``apply`` protocol's); refused unless its unit,
        level and classes are the kept model's. The kept task when ``None``.
    units : ApplicationUnits, optional
        The task's units on the target, built already (an experiment applying several models).
    representative : str, optional
        How the target's people were recruited, a key of
        :data:`REPRESENTATIVE_ANSWERS`, for a model kept on another cohort;
        ``None``: not given.
    filesystem, byte_budget, force_full_read
        As for every priced read.

    Raises
    ------
    kept.KeptRefused
        What differs (module docstring), naming it.
    tasks.support.NotSupported
        No coverage table at the unit's resolution.
    RecruitmentError
        ``representative`` given on the model's own cohort (its study's
        answer holds there), with an ``apply`` experiment's task (which states
        its own), or not one of :data:`REPRESENTATIVE_ANSWERS`.
    ValueError
        The reads over the byte budget.
    """
    from riseup.preprocessing.io import canonical

    if representative is not None and representative not in REPRESENTATIVE_ANSWERS:
        raise RecruitmentError(f"representative is one of {list(REPRESENTATIVE_ANSWERS)}, got {representative!r}")
    if representative is not None and task is not None:
        raise RecruitmentError("an apply experiment's task states how its people were recruited (its "
                               "'representative'): the application takes no answer of its own")
    found = kept if isinstance(kept, kept_mod.KeptModel) else kept_mod.resolve(
        kept, kept_root=kept_root, target_root=target_root, filesystem=filesystem)
    record = found.record
    if str(record["learner"]["model"]) in registry.FIT_ONLY_MODELS:
        raise kept_mod.KeptRefused(f"the kept model {record['learner']['model']!r} assigns only the keys it was fitted "
                                   "on: it cannot score another root")
    model_task = kept_task(found)
    try:
        cohort = runs.require_cohort(target_root, filesystem=filesystem)
    except runs.NoCohort as error:
        raise kept_mod.KeptRefused(str(error)) from error
    own_cohort = same_cohort(record, cohort)
    if own_cohort is not None and representative is not None:
        raise RecruitmentError(
            f"the model was kept on this root's own cohort ({cohort!r}), so its study's answer to how the people were "
            f"recruited holds here ({model_task.to_dict()['representative']!r}): give no representative")
    if task is None:
        task = model_task
        if own_cohort is None:
            # Another cohort: the kept study's answer describes its own people (the module docstring's item 6). The
            # target's, or none while it is not given, so no split of the kept study's is looked for here.
            task = dataclasses.replace(task, representative=REPRESENTATIVE_ANSWERS.get(representative))
    else:
        check_task(task, model_task)
    inputs = check_inputs(target_root, record, task, filesystem=filesystem)
    # Every read priced before the first: the units' and the model's inputs.
    priced = {**(units_prices(target_root, task, filesystem=filesystem) if units is None else units.priced),
              **input_prices(target_root, record, epoch_length_s=task.unit.epoch_length_s, filesystem=filesystem)}
    total = None if any(v is None for v in priced.values()) else int(sum(priced.values()))
    message = budget.refusal(total, force=force_full_read, budget=byte_budget,
                             hint="apply to fewer participants, or raise the budget", root=target_root)
    if message is not None:
        raise ValueError(message)
    if units is None:
        units = application_units(target_root, task, filesystem=filesystem, byte_budget=byte_budget,
                                  force_full_read=force_full_read)
    if units.labelled is not None and task.target_kind == "classes":
        missing = [c for c in task.class_names if not (units.labelled["target"].astype(str) == c).any()]
        if missing:
            raise kept_mod.KeptRefused(
                f"the target root's labels give no unit of class(es) {missing} of the kept task "
                f"{list(task.class_names)}: its scored rows could not be read as the model's were. "
                "Apply it to predict only, on a root without the label file, or label every class")
    from riseup.models.data import domain as domain_mod

    wearable = domain_mod.reads_wearables(record["inputs"])
    versions = _participants_versions(target_root, inputs.get("sources") or (), filesystem=filesystem)
    if versions:
        # The target's participants content, hashed only when a demographics source reads it, so no
        # other application's id moves. Read after the budget check, which prices the file.
        inputs["participants_versions"] = versions
    data = {"unit": dataclasses.asdict(task.unit), "level": task.level, "classes": [list(c) for c in task.classes],
            "positive_class": task.positive_class, "inputs": {k: v for k, v in inputs.items() if k != "columns"}}
    if task.target_kind != "classes":
        # Only off the classes default, so no classification application's id moves.
        data["target_kind"] = task.target_kind
    if units.labelled is not None:
        # The scored rows depend on how labels become targets: hashed only when there are labels to read.
        data["labels"] = {"labelling": task.labelling, "target_rule": task.target_rule,
                          "representative": task.to_dict()["representative"],
                          "mixed_participants": task.mixed_participants}
    if representative is not None:
        # How the target's people were recruited, as given (the module docstring's item 6): only then, so no other
        # application's id moves.
        data["recruitment"] = representative
    spec = runs.RunSpec(
        verb="apply", model={"key": str(record["learner"]["model"])}, cohort=cohort,
        canonical_build_id=canonical.complete_build_id(target_root, filesystem=filesystem),
        labelling_id=None if units.labelling is None else units.labelling.labelling_id,
        # The weights' checksum where the kept record holds one: other weights make another application, while an
        # older kept model keeps its applications' ids.
        source={"kept_id": found.kept_id, "decision_rule": dict(record["decision_rule"]),
                **({"weights_sha256": dict(found.weights_sha256)} if found.weights_sha256 else {})}, data=data)
    run_id = runs.compute_run_id(spec)
    directory = runs.run_dir(target_root, run_id)
    # The domain the model was developed in against the target's: said, never refused, in no id.
    kept_domain = (record.get("provenance") or {}).get("domain")
    target_domain = domain_mod.read_domain(target_root, units.units[_PID].astype(str), reads_wearables=wearable,
                                           filesystem=filesystem)
    compared = domain_mod.compare_domains(kept_domain, target_domain)
    return ApplicationPlan(root=target_root, filesystem=filesystem, kept=found, task=task, units=units, spec=spec,
                           run_id=run_id, directory=directory,
                           state=runs.run_state(directory, filesystem=filesystem), priced=priced,
                           same_cohort=own_cohort,
                           domain={"kept": kept_domain, "target": target_domain, **compared},
                           recruitment=representative)


# --- running ------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Application:
    """What :func:`run` did: an application in ``<target>/runs/apply-<h16>/``.

    Attributes
    ----------
    run_id : str
    directory : str
    state : str
        ``"applied"`` (this call wrote it) or ``"skipped"`` (complete already).
    predictions : pandas.DataFrame
        ``models.schema.PREDICTION_COLUMNS``.
    scored_rows : pandas.DataFrame or None
        ``models.schema.SCORED_ROW_COLUMNS``, rung ``<kept_id>``; ``None`` without labels.
    manifest : dict
    plan : ApplicationPlan
    """

    run_id: str
    directory: str
    state: str
    predictions: pd.DataFrame
    scored_rows: pd.DataFrame | None
    manifest: dict
    plan: ApplicationPlan


def _is_clustering(record: t.Mapping[str, t.Any]) -> bool:
    """Whether a kept model is a clustering model: its decision rule is the nearest cluster (``kept.CLUSTER_RULE``)."""
    return (record.get("decision_rule") or {}).get("rule") == kept_mod.CLUSTER_RULE


def _scored_rows(plan_: ApplicationPlan, predictions: pd.DataFrame, *, output_kind: str, outputs: list[str]):
    from riseup.models import experiment

    record = plan_.kept.record
    if _is_clustering(record):
        # One prediction per scoring key, keyed by its span: its units' rows carry it.
        rows, _ = experiment.scored_rows_for_round(
            predictions, rung=plan_.kept.kept_id, output_kind=output_kind, outputs=outputs,
            unmatched_units=plan_.units.labelled, matched_units=None, level="key", fold=0,
            target_kind=plan_.task.target_kind, task_level=plan_.task.level, task_kind=plan_.task.kind)
        return rows
    level = "sequence" if (record["inputs"].get("level") == "sequence") else "unit"
    rows, _ = experiment.scored_rows_for_round(
        predictions, rung=plan_.kept.kept_id, output_kind=output_kind, outputs=outputs,
        unmatched_units=plan_.units.labelled, matched_units=None, level=level,
        block_aggregation=record["decision_rule"].get("block_aggregation") or "mean", fold=0,
        target_kind=plan_.task.target_kind)
    return rows


def table_inputs(record_inputs: t.Mapping[str, t.Any], units: pd.DataFrame, root, *, unit, filesystem=None,
                 byte_budget: int | None = None, force_full_read: bool = False):
    """A kept table model's inputs over ``units``, assembled as it read them and checked: its columns, in its order.

    The one assembly of a kept table model's inputs, for an application (:func:`run`) and an explanation
    (``models.explanations``): ``tabular.assemble`` over the record's sources, covariate sets and night sets.

    Parameters
    ----------
    record_inputs : mapping
        ``kept.json``'s ``inputs`` of a table model.
    units : pandas.DataFrame
        The units, their observation columns.
    root, unit, filesystem, byte_budget, force_full_read
        As ``tabular.assemble``.

    Returns
    -------
    data.tabular.TableInputs

    Raises
    ------
    kept.KeptRefused
        The inputs give other columns than the model was fitted on, or in another order.
    """
    from riseup.models.data import tabular

    # A covariate set as kept (``CovariateSet.record``: ``inputs`` a list of [name, max_age_days]), as assemble reads it.
    sets = {name: {covariate: limit for covariate, limit in body["inputs"]}
            for name, body in (record_inputs.get("covariate_sets") or {}).items()}
    # A night set as kept is exactly what assemble takes (NightSet.record): passed as it is.
    inputs = tabular.assemble(units, list(record_inputs["sources"]), root, unit=unit,
                              filesystem=filesystem, byte_budget=byte_budget, force_full_read=force_full_read,
                              covariate_sets=sets or None, night_sets=record_inputs.get("night_sets") or None)
    wanted = list(record_inputs.get("columns") or [])
    if list(inputs.columns) != wanted:
        missing = [c for c in wanted if c not in inputs.columns]
        extra = [c for c in inputs.columns if c not in wanted]
        raise kept_mod.KeptRefused(
            "the target root's inputs give other columns than the kept model was fitted on"
            + (f"; missing {missing}" if missing else "") + (f"; not read by it {extra}" if extra else "")
            + ("" if missing or extra else "; in another order"))
    return inputs


def _predict_table(plan_: ApplicationPlan, model, *, byte_budget, force_full_read):
    """A kept table model's probabilities on the target's units: the inputs assembled as it read them, checked."""
    units = plan_.units.units
    inputs = table_inputs(plan_.kept.record["inputs"], units, plan_.root, unit=plan_.task.unit,
                          filesystem=plan_.filesystem, byte_budget=byte_budget, force_full_read=force_full_read)
    scorable = inputs.scorable(units)
    if _is_clustering(plan_.kept.record):
        # Pooled per scoring key as the model was fitted (its kept rule's pooling), then assigned by the kept
        # pipeline, whose imputer and scaler were fitted on its own fit keys. No cluster is identified here.
        from riseup.models.data import tabular

        rule = plan_.kept.record["decision_rule"]
        scored = units.loc[scorable].reset_index(drop=True)
        pooled = tabular.pool(inputs.take(scored), scored, level=plan_.task.level, pool=rule["pool"])
        keys = pooled.keys[_KEY].reset_index(drop=True)
        return keys, np.asarray(model.predict(pooled.X, keys=keys), dtype="float64")
    keys = units.loc[scorable, _KEY].reset_index(drop=True)
    proba = np.asarray(model.predict(inputs.take(units.loc[scorable]), keys=keys), dtype="float64")
    return keys, proba


def array_inputs(record: t.Mapping[str, t.Any], units: pd.DataFrame, root, *, round_id: str, filesystem=None,
                 byte_budget: int | None = None, force_full_read: bool = False):
    """A kept network's inputs over ``units``: the arrays it reads, standardised with the statistics kept with it
    (never refitted on the root it is applied to).

    The one assembly of a kept network's inputs, for an application (:func:`run`) and an explanation
    (``models.explanations``).

    Parameters
    ----------
    record : mapping
        The network's ``kept.json``.
    units : pandas.DataFrame
        The units, their observation columns.
    root, filesystem, byte_budget, force_full_read
        As ``data.arrays.assemble``.
    round_id : str
        The kept round, named in the refusal.

    Returns
    -------
    data.arrays.ArrayInputs
        Standardised.

    Raises
    ------
    kept.KeptRefused
        The record holds no input statistics.
    """
    from riseup.models.data import arrays, normalise

    inputs = record["inputs"]
    statistics = (record.get("normalisation") or {}).get("statistics")
    if statistics is None:
        raise kept_mod.KeptRefused(f"the kept network {round_id} records no input statistics: it cannot "
                                   "decide as it was evaluated")
    level = inputs.get("level") or "unit"
    hydrated = arrays.assemble(
        units, root, channels=list(inputs["channels"]), epoch_length_s=int(inputs["epoch_length_s"]),
        level=level, sequence_max_gap_days=inputs.get("sequence_max_gap_days") if level == "sequence" else None,
        filesystem=filesystem, byte_budget=byte_budget, force_full_read=force_full_read, progress=False)
    transform = normalise.ChannelTransform.from_state_dict(statistics)
    return arrays.standardise(hydrated, transform, fitted_on=(record.get("normalisation") or {}).get("fitted_on"))


def _predict_array(plan_: ApplicationPlan, model, *, device, byte_budget, force_full_read):
    """A kept network's predictions: the target's arrays, standardised with the kept statistics, scored by
    ``fit.array_outputs`` as its entry declares (a classifier's probabilities, a regressor's numbers)."""
    from riseup.models import fit

    record = plan_.kept.record
    standard = array_inputs(record, plan_.units.units, plan_.root, round_id=plan_.kept.round_id,
                            filesystem=plan_.filesystem, byte_budget=byte_budget, force_full_read=force_full_read)
    output_kind = registry.MODELS.get(str(record["learner"]["model"])).spec.output_kind
    proba = fit.array_outputs(model, standard, output_kind=output_kind)
    return standard.index[_KEY].reset_index(drop=True), proba


def run(
    plan_: ApplicationPlan,
    *,
    overwrite: bool = False,
    device: str = "auto",
    command: str | None = None,
    byte_budget: int | None = None,
    force_full_read: bool = False,
) -> Application:
    """Write the application :func:`plan` named, or read it back when it is complete.

    The kept model is loaded first (``kept.load_model``: its files held to the
    checksum recorded when it was kept, and a ``skops`` file read only with its
    explicit trusted types) and its inputs assembled and
    checked, so a refusal leaves nothing written; then, under the
    application's run marker, its manifest, ``predictions.parquet`` and, with
    labels, ``scored_rows.parquet``.

    Raises
    ------
    kept.KeptRefused
        The inputs on the target give other columns; a class the target's labels lack (when scoring).
    artifacts.UntrustedModel
        A kept file asking to trust a type outside the trusted list.
    artifacts.WeightsMismatch
        The kept model's files are not those it was kept with.
    run_marker.RunInProgress
        Another process is writing this application (exit 4).
    """
    from riseup.models import fit

    root, filesystem = plan_.root, plan_.filesystem
    state = runs.run_state(plan_.directory, filesystem=filesystem)
    record = plan_.kept.record
    task = plan_.task
    if state == "complete" and not overwrite:
        manifest = runs.read_manifest(plan_.directory, filesystem=filesystem) or {}
        runs.warn_version_drift(manifest, reused="a complete application")
        predictions = runs.read_predictions(root, plan_.run_id, filesystem=filesystem)
        scored = (runs.read_scored_rows(root, plan_.run_id, level=task.level, filesystem=filesystem,
                                        target_kind=task.target_kind, task_kind=task.kind)
                  if plan_.units.labelled is not None else None)
        return Application(run_id=plan_.run_id, directory=str(plan_.directory), state="skipped",
                           predictions=predictions, scored_rows=scored, manifest=manifest, plan=plan_)
    is_array = record["inputs"].get("kind") == "array"
    if is_array:
        from riseup.models.train import device as devices

        model = kept_mod.load_model(plan_.kept, device=str(devices.resolve_device(device)))
        keys, proba = _predict_array(plan_, model, device=device, byte_budget=byte_budget,
                                     force_full_read=force_full_read)
        output_kind = registry.MODELS.get(str(record["learner"]["model"])).spec.output_kind
        if output_kind is None:
            raise kept_mod.KeptRefused(f"the kept network {record['learner']['model']!r} declares no output kind")
    else:
        model = kept_mod.load_model(plan_.kept)
        keys, proba = _predict_table(plan_, model, byte_budget=byte_budget, force_full_read=force_full_read)
        output_kind = model.output_kind
    class_names, positive = list(task.class_names), task.positive_class
    if _is_clustering(record):
        # Named from its clusters, never from the task's classes.
        class_names, positive = [], None
        outputs = model.outputs()
    else:
        outputs = fit.output_names(class_names, positive)
    if not np.isfinite(proba).all():
        raise ValueError(f"the kept model predicted {int((~np.isfinite(proba)).sum())} value(s) that are not finite")
    predictions = fit._predictions_frame(plan_.run_id, keys, proba, outputs, class_names, positive)
    scored = None
    if plan_.units.labelled is not None:
        scored = _scored_rows(plan_, predictions, output_kind=output_kind, outputs=outputs)
        schema.assert_scored_rows(scored, level=task.level, target_kind=task.target_kind, task_kind=task.kind)
    if state == "complete":
        paths.remove_tree(plan_.directory, filesystem)
    paths.mkdir(plan_.directory, filesystem)
    with run_marker.hold(plan_.directory, command=command or "apply", filesystem=filesystem):
        manifest = runs.start_manifest(
            spec=plan_.spec, command=command, data_root=str(root),
            source={"kept": plan_.kept.reference, "kept_id": plan_.kept.kept_id, "round": plan_.kept.round_id,
                    "root": str(plan_.kept.root), "rung": plan_.kept.rung},
            decision_rule=dict(record["decision_rule"]), task=task.to_dict(), model_format=record["format"],
            output_kind=output_kind, outputs=outputs, labelled=plan_.units.labelled is not None,
            # Written only as false, as kept.json writes it (kept.OPTIONAL_KEPT_FIELDS): one rule for both records.
            **({} if plan_.validated else {"validated": False}),
            canonical_build_id=plan_.spec.canonical_build_id,
            same_cohort=plan_.same_cohort, domain=dict(plan_.domain),
            # As given, for a model kept on another cohort (the module docstring's item 6): read back as the task's
            # representative by readers.application_frames; absent where none was given.
            **({} if plan_.recruitment is None else {"recruitment": plan_.recruitment}))
        runs.write_manifest(plan_.directory, manifest, filesystem=filesystem)
        started = time.perf_counter()
        status, exit_code = "failed", 1
        try:
            runs.write_predictions(root, plan_.run_id, predictions, filesystem=filesystem)
            if scored is not None:
                runs.write_scored_rows(root, plan_.run_id, scored, level=task.level, filesystem=filesystem,
                                       target_kind=task.target_kind, task_kind=task.kind)
            status, exit_code = "complete", 0
        except SystemExit as stop:
            status = "stopped"
            exit_code = stop.code if isinstance(stop.code, int) else 1
            raise
        finally:
            manifest = runs.finish_manifest(
                manifest, status=status, exit_code=exit_code, seconds=time.perf_counter() - started,
                n_units=int(len(plan_.units.units)), n_predicted_units=int(len(keys)),
                n_participants=int(plan_.units.units[_PID].nunique()), n_rows=int(len(predictions)),
                n_scored_rows=None if scored is None else int(len(scored)))
            runs.write_manifest(plan_.directory, manifest, filesystem=filesystem)
    return Application(run_id=plan_.run_id, directory=str(plan_.directory), state="applied", predictions=predictions,
                       scored_rows=scored, manifest=manifest, plan=plan_)


def apply(
    target_root: paths.StorePath,
    kept: t.Any,
    *,
    kept_root: t.Any = None,
    representative: str | None = None,
    filesystem=None,
    overwrite: bool = False,
    device: str = "auto",
    command: str | None = None,
    byte_budget: int | None = None,
    force_full_read: bool = False,
) -> Application:
    """Apply a kept model to a root: :func:`plan`, then :func:`run` (module docstring), refused while
    :attr:`ApplicationPlan.needs_recruitment`.

    Parameters
    ----------
    target_root : Path or str
        The root whose units it scores (local, or ``gs://`` with ``filesystem``).
    kept : str or Path
        A kept reference: ``"<analysis_id>/<rung>"``, resolved on ``kept_root``
        (the target root by default), or a path to a round directory holding
        ``kept.json``.
    kept_root : Path or str, optional
    representative : str, optional
        How the target's people were recruited (:data:`REPRESENTATIVE_ANSWERS`' keys), for a model kept on another
        cohort: required where the target's labels score it.
    filesystem : pyarrow.fs.FileSystem, optional
        The target's, for a ``gs://`` target root.
    overwrite : bool
        Write a complete application again rather than read it back.
    device : str
        Where a kept network predicts.
    command : str, optional
        Recorded in the manifest and the run marker.
    byte_budget, force_full_read
        As for every priced read.

    Returns
    -------
    Application
        ``.directory`` is ``<target>/runs/apply-<h16>/``.

    Raises
    ------
    kept.KeptRefused, artifacts.UntrustedModel, tasks.support.NotSupported, ValueError
        As :func:`plan` and :func:`run` raise them: what differs, named; nothing written.
    RecruitmentError
        As :func:`plan` raises it, or no ``representative`` where the application needs one.
    """
    planned = plan(target_root, kept, kept_root=kept_root, representative=representative, filesystem=filesystem,
                   byte_budget=byte_budget, force_full_read=force_full_read)
    if planned.needs_recruitment:
        raise RecruitmentError(recruitment_needed_message(planned))
    return run(planned, overwrite=overwrite, device=device, command=command, byte_budget=byte_budget,
               force_full_read=force_full_read)
