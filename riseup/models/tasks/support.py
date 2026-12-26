"""Which tasks a dataset root supports, and the units of one task spec on it.

This is the task layer's one module that touches a root. It reads what a task
needs -- the coverage table, the label file, the frozen split and its outer
folds, the matched sets when asked for -- checks each against the spec, and
answers, per task: **supported**, or **not, and the one thing that would let
it**. The answer comes from the data a root holds, never
from its name.

Two levels, a root's and a spec's:

- :func:`check_root`, with no spec: each label file and the presets it could
  serve, for the dashboard to show later. It reads no catalogue entry's
  ``task`` key: a label file's fit to a task is decided by
  the data when a spec is built (``units.build_units`` refuses a person in two
  classes at ``level`` ``participant``).
- :func:`check_analyses`, with no spec: the same answer per analysis
  (``analyses.ANALYSES``), each label file offered to the analyses that read
  its kind (a state file to classification and clustering, a value file to
  regression), from :func:`check_root`'s reading, so its reasons are
  :func:`check_root`'s words; where what is missing is one thing a page can
  make (a label file of the kind, a usable split), it is also named as data
  (:data:`ANALYSIS_NEEDS`), so a page never tells the cases apart by a
  reason's words.
- :func:`units_per_length`, with no spec either: how many units the root's
  coverage table holds at each unit length, the question to ask before writing
  one (it reads the coverage table, priced; ``check_tables --unit-lengths``).
- :func:`build_task`, for a spec on a root: whether this question can run, and
  if so its units table (``units.build_units``). :func:`check_spec` is the same
  answer as a :class:`SupportReport` instead of an exception.

What ``trait_supervised`` needs (:data:`TASK_REQUIREMENTS`, from its preset):

- a complete coverage table at the unit's resolution (a store whose tables were
  written without one is told how to derive it, ``canonical.derive_coverage_command``);
- a label file in the spec's ``labelling_mode`` holding every state the spec
  names (a ``session``-mode file also needs a store that records sessions,
  and at ``level`` ``occasion`` an ``occasion_id`` column grouping its
  sessions);
- a frozen split whose outer folds (parts) and task sets, where it has
  them, are frozen too (a split drawn from fractions alone has subsets and no
  parts);
- under ``nested_cv``, every class present in every part, since a per-part
  AUROC needs both classes (no minimum count):
  ``_check_folds``, which
  ``models.experiment`` calls at planning;
- with ``matched``, frozen matched sets for the labelling and its case states.

Every read is priced first and refused above the byte budget, as every
cohort-scale read in the package is. Counts in a message
are exact.
"""

from __future__ import annotations

import dataclasses
import typing as t

import pandas as pd
from tqdm.auto import tqdm

from riseup.models import schema as models_schema
from riseup.models.tasks import analyses, presets
from riseup.models.tasks import spec as task_spec
from riseup.models.tasks import units as task_units
from riseup.preprocessing import labeling, schema
from riseup.preprocessing.io import budget, canonical, paths
from riseup.preprocessing.outcomes import labels, split_files
from riseup.preprocessing.outcomes import splits as split_rules
from riseup.preprocessing.windowing import stream

__all__ = [
    "ANALYSIS_NEEDS",
    "ANALYSIS_SUPPORT_COLUMNS",
    "NEEDS_LABELS",
    "NEEDS_SPLIT",
    "NotSupported",
    "StateInputs",
    "SupportReport",
    "TASK_REQUIREMENTS",
    "TaskUnits",
    "build_task",
    "check_analyses",
    "check_root",
    "check_spec",
    "coverage_resolutions",
    "day_start_hour",
    "hot_window",
    "read_coverage",
    "units_per_length",
    "UNITS_PER_LENGTH_COLUMNS",
]

#: What each preset needs of a root, as data (``presets.Preset.requirements``):
#: shown by :func:`check_root`, and what :func:`build_task` checks for the built ones.
TASK_REQUIREMENTS: dict[str, tuple[str, ...]] = {name: p.requirements for name, p in presets.PRESETS.items()}

def _derive_command(root) -> str:
    """The command that derives a missing coverage table, for this root (one spelling, in ``canonical``)."""
    return canonical.derive_coverage_command(root)


class NotSupported(ValueError):
    """The task cannot run on this root; the message names what would let it."""


@dataclasses.dataclass(frozen=True)
class TaskUnits:
    """A task spec's units on one root, and what they were built from.

    Attributes
    ----------
    spec : TaskSpec
    units : pandas.DataFrame
        ``units.units_columns(spec.target_kind)``, with ``task_set`` after
        ``outer_fold`` when the split carries task sets. In memory only (module
        docstring of ``units``).
    units_hash : str
        ``units.units_hash(units, target_kind=spec.target_kind)``: what an
        experiment records.
    counts : pandas.DataFrame
        ``units.class_counts(units, level=spec.level, occasions=occasions)``:
        units and participants (and sessions at ``level`` ``session``,
        occasions at ``occasion``) per fold and class; for a ``value`` task
        ``units.value_counts``, per fold.
    labelling_id : str or None
        Of the label file as read (``labels.labelling_id``); ``None`` for a
        task with no labelling (a clustering task).
    label_source_version : str or None
    assignment_hash, fold_assignment_hash : str or None
        The split's two fingerprints; ``None`` for a task with no split (the
        descriptive mode's ``split: null``).
    matching_hash : str or None
        The matched sets' fingerprint, when the spec reads them.
    n_folds : int
        *K*, the split's parts, read from ``task_fold``, never given; 0 for a
        split without parts (drawn from fractions alone), whose units'
        ``outer_fold`` is null throughout.
    label_spans_off_record : int or None
        Label rows of ``pretrain_held_out`` participants that decide no unit because they
        miss the recording: a span touching no day of it, or (session mode) a
        row naming a session the coverage table does not hold. Information,
        not a refusal: a large number may mean a label file and a store that
        do not belong together, a mistyped date, or a visit code where a
        canonical session belongs. ``None`` where nothing was counted: a task
        with no label file (clustering), the state task, which cuts no span to
        the recordings and reads no coverage table, and an ``apply``
        experiment, whose units are not cut by a split.
        Required, so a new builder states its count rather than inheriting a 0.
    occasions : pandas.DataFrame or None
        The label file's session -> occasion map (``units.occasion_map``:
        ``participant_id``, ``session_id``, ``occasion_id``) when the file
        carries ``occasion_id``, at any level; ``None`` otherwise. Beside the
        units, never in them, and **not in** :meth:`record`, whose keys are
        frozen (an experiment's identity holds them): the occasion moves no
        ``units_hash``.
    subset_assignment_hash : str or None
        The split's task sets' fingerprint, when it carries them (the units
        then carry ``task_set``); in :meth:`record` only then, so a task on
        a split without subsets keeps its record.
    several_states : pandas.DataFrame or None
        The people whose target varies across their scored units
        (``units.people_in_several_states``: ``participant_id``, ``n_keys``,
        ``held``), kept with a warning; ``None`` when
        nobody does. Derived from the units, so **not in** :meth:`record`,
        whose keys are frozen: the experiment record lists them outside its
        identity (``models.experiment``, ``several_states``).
    split_record : dict or None
        The split's freeze record as read, for what a planning refusal needs of
        it (which labelling the parts were stratified on); **not in**
        :meth:`record`, whose keys are frozen.
    first_day_rows : pandas.DataFrame or None
        The coverage rows of each ``pretrain_held_out`` participant's first recorded day
        (:func:`first_day_rows`), from the coverage table the units were built
        from: all the calendar inputs read of that table
        (``models.data.tabular.first_days``), kept so a run computes them
        without reading the table again.
        One row per participant and
        session recorded that day; **not in** :meth:`record`.
    """

    spec: task_spec.TaskSpec
    units: pd.DataFrame
    units_hash: str
    counts: pd.DataFrame
    labelling_id: str | None
    label_source_version: str | None
    assignment_hash: str | None
    fold_assignment_hash: str | None
    matching_hash: str | None
    n_folds: int
    label_spans_off_record: int | None
    occasions: pd.DataFrame | None = None
    subset_assignment_hash: str | None = None
    several_states: pd.DataFrame | None = dataclasses.field(default=None, compare=False, repr=False)
    split_record: dict | None = dataclasses.field(default=None, compare=False, repr=False)
    first_day_rows: pd.DataFrame | None = dataclasses.field(default=None, compare=False, repr=False)
    state: "StateInputs | None" = dataclasses.field(default=None, compare=False, repr=False)

    def record(self) -> dict[str, t.Any]:
        """What an experiment record keeps of the units: identities and hashes, no participant."""
        out = {
            "task_spec": self.spec.to_dict(),
            "task_spec_hash": self.spec.spec_hash(),
            "task_kind": self.spec.kind,
            "classes": list(self.spec.class_names),
            "units_hash": self.units_hash,
            "labelling_id": self.labelling_id,
            "label_source_version": self.label_source_version,
            "assignment_hash": self.assignment_hash,
            "fold_assignment_hash": self.fold_assignment_hash,
            "matching_hash": self.matching_hash,
            "n_folds": self.n_folds,
            "label_spans_off_record": self.label_spans_off_record,
            # Counts per fold and class: individual-level aggregates, kept with the
            # experiment, exact; a floor applies only at an export step.
            "counts": self.counts.astype(object).to_dict(orient="records"),
        }
        if self.subset_assignment_hash is not None:
            # Only when the split carries subsets, so every other task keeps its record (and its id).
            out["subset_assignment_hash"] = self.subset_assignment_hash
        if self.spec.target_kind != "classes":
            # Only off the classes default, so no classification record (and analysis_id) moves.
            out["target_kind"] = self.spec.target_kind
        if self.state is not None:
            # The state task: the versions its units and its rounds depend on.
            out.update(self.state.record())
            return out
        if not presets.get(self.spec.task).fit_reads_labels:
            # A task whose fit reads no labels: its fits are identified by the observation
            # columns only (fit.task_content), recorded only for such a task.
            out["observation_hash"] = task_units.observation_hash(self.units)
        return out


@dataclasses.dataclass(frozen=True)
class StateInputs:
    """What a state task read beside its units.

    Attributes
    ----------
    events : dict
        ``{"anchors": rows, "resumes": rows}``: the events labellings' rows of the ``pretrain_held_out`` people, read in
        their roles (``outcomes.labels.read_events``).
    events_versions : dict
        Each events labelling's ``label_source_version``: what a stream round's identity holds.
    cold_in_versions : dict
        Each ``cold_in`` labelling's ``label_source_version``: what the units' hash folds in.
    hot_window : tuple of int
        ``(hot_pre, hot_post)``, from the task labelling's catalogue entry.
    absent_hot_states : tuple of str
        Hot states the task lists that the file does not hold, admitted because the entry's selections declare them.
    people : tuple of str
        The split's ``pretrain_held_out`` people, sorted: whom a stream round scores, units or none. Not in
        :meth:`record`; a round's identity holds their fingerprint.
    people_frame : pandas.DataFrame or None
        Each of them with their part, task set and whether they are representative
        (``units.state_people``): what a reading's starts are marked with (:func:`reading_starts`).
    """

    events: dict[str, pd.DataFrame]
    events_versions: dict[str, str]
    cold_in_versions: dict[str, str]
    hot_window: tuple[int, int]
    absent_hot_states: tuple[str, ...] = ()
    people: tuple[str, ...] = ()
    people_frame: pd.DataFrame | None = None

    def record(self) -> dict[str, t.Any]:
        """The state task's part of :meth:`TaskUnits.record`: versions and the hot window, no participant."""
        return {"events_versions": dict(self.events_versions), "cold_in_versions": dict(self.cold_in_versions),
                "hot_window": list(self.hot_window), "absent_hot_states": list(self.absent_hot_states)}


@dataclasses.dataclass
class SharedReads:
    """What one :func:`build_task` read and placed, for the next build of the same task on the same root.

    A matched task is built twice when an experiment is planned -- its unmatched
    units, then its matched ones (``models.experiment.plan_experiment``) -- and
    both builds read the same split, label file and coverage table and place
    the same unit grid. Passed to both, the first build fills this holder and
    the second takes what it holds, so the coverage table is read, priced and
    placed once per plan.
    Taking empties the holder: the coverage table is held from the end of the
    first build to the end of the second, no longer -- rather than each build
    reading its own. The second build is handed exactly what it would have read,
    and a copy of the grid, so no units table can differ.

    What is held is keyed by what it depends on: the root, its filesystem, the
    budget, and the task spec with ``matched`` set aside. A build of any other
    task finds nothing to take and reads its own.
    """

    _key: tuple | None = None
    _reads: dict[str, t.Any] | None = None

    def put(self, key: tuple, **reads: t.Any) -> None:
        """Hold ``reads`` for the build whose key is ``key``."""
        self._key, self._reads = key, dict(reads)

    def take(self, key: tuple) -> dict[str, t.Any] | None:
        """What is held for ``key``, emptying the holder; ``None`` when nothing is held for that key."""
        if self._reads is None or self._key != key:
            return None
        reads, self._key, self._reads = self._reads, None, None
        return reads


def _shared_key(root, spec: task_spec.TaskSpec, *, filesystem, byte_budget, force_full_read) -> tuple:
    """What a build's reads and grid depend on: the root, its filesystem, the budget, the spec but ``matched``."""
    return (str(root), id(filesystem), byte_budget, bool(force_full_read), dataclasses.replace(spec, matched=False))


@dataclasses.dataclass(frozen=True)
class SupportReport:
    """Whether a spec can run on a root, and if not, why.

    Attributes
    ----------
    supported : bool
    reason : str or None
        ``None`` when supported; otherwise the one thing that would let it run.
    task_units : TaskUnits or None
        The units, when supported.
    """

    supported: bool
    reason: str | None
    task_units: TaskUnits | None = None


def coverage_resolutions(root: paths.StorePath, *, filesystem=None) -> dict[int, str]:
    """Each epoch resolution of the store and its coverage table's state.

    Returns
    -------
    dict
        ``epoch_length_s -> canonical_table_state`` of its coverage table
        (``absent``, ``partial``, ``complete`` or ``stale``).
    """
    return {
        e: canonical.canonical_table_state(root, "coverage", epoch_length_s=e, filesystem=filesystem)
        for e in canonical.available_epoch_lengths(root, filesystem=filesystem)
    }


def read_coverage(
    root: paths.StorePath,
    epoch_length_s: int,
    *,
    participant_ids: t.Sequence[str] | None = None,
    filesystem=None,
    byte_budget: int | None = None,
    force_full_read: bool = False,
) -> pd.DataFrame:
    """The coverage table at one resolution, refused unless complete, priced first.

    A partial table is refused rather than read: a participant whose shard is
    not derived yet would come back with no rows, which reads as "no recorded
    days" -- absence looking like data.

    Raises
    ------
    NotSupported
        No epochs at that resolution (naming those that exist); a coverage table
        absent (derive it from the epochs), partial or stale.
    ValueError
        Over the byte budget.
    """
    _check_coverage(root, epoch_length_s, filesystem=filesystem, byte_budget=byte_budget,
                    force_full_read=force_full_read,
                    hint="the coverage table is read whole once per experiment; raise the budget for it")
    tables = canonical.read_canonical_tables(
        root, tables=["coverage"], epoch_length_s=epoch_length_s,
        participant_ids=None if participant_ids is None else list(participant_ids),
        require_complete=True, filesystem=filesystem, progress=True,
    )
    return tables["coverage"]


def _check_coverage(
    root: paths.StorePath,
    epoch_length_s: int,
    *,
    filesystem,
    byte_budget: int | None,
    force_full_read: bool,
    hint: str,
) -> None:
    """Refuse a coverage table that is not complete, and a read of it above the byte budget.

    The one check before any read of a coverage table (:func:`read_coverage`,
    :func:`units_per_length`); the price is the whole table's, ``hint`` the
    refusal's advice. Raises as :func:`read_coverage`.
    """
    states = coverage_resolutions(root, filesystem=filesystem)
    if epoch_length_s not in states:
        held = sorted(states)
        raise NotSupported(
            f"the store holds no epochs at {epoch_length_s} s"
            + (f"; it holds {held} s. Set unit.epoch_length_s to one of them" if held else
               "; it holds no epochs table at all")
        )
    state = states[epoch_length_s]
    if state != canonical.STATE_COMPLETE:
        # Coverage is derived from the epochs, so it can only be finished once they are whole.
        unfinished = canonical.unfinished_epochs(root, epoch_length_s=epoch_length_s, filesystem=filesystem)
        if unfinished is not None:
            raise NotSupported(unfinished)
    if state == canonical.STATE_ABSENT:
        raise NotSupported(
            f"the store has no coverage table at {epoch_length_s} s: derive it from its epochs with "
            f"`{_derive_command(root)}`"
        )
    if state != canonical.STATE_COMPLETE:
        raise NotSupported(
            f"the coverage table at {epoch_length_s} s is {state}: finish `{_derive_command(root)}` "
            "(it resumes at the shard it stopped at) before building units"
        )
    estimated = budget.table_bytes(root, table="coverage", filesystem=filesystem, epoch_length_s=epoch_length_s)
    message = budget.refusal(estimated, force=force_full_read, budget=byte_budget, hint=hint, root=root)
    if message is not None:
        raise budget.OverBudget(message)


def _read_labelling(root, spec, *, filesystem, byte_budget, force_full_read) -> labels.Labelling:
    try:
        labelling = labels.read_labelling(
            root, spec.labelling, filesystem=filesystem, byte_budget=byte_budget, force_full_read=force_full_read)
    except FileNotFoundError as error:
        raise NotSupported(f"no label file {spec.labelling!r}: {error}") from error
    if labelling.mode != spec.labelling_mode:
        raise NotSupported(
            f"the label file {spec.labelling!r} is in {labelling.mode} mode, and the spec reads labelling_mode "
            f"{spec.labelling_mode!r}: set \"labelling_mode\": \"{labelling.mode}\" in the spec, or name a "
            f"{spec.labelling_mode}-mode file")
    if spec.level == "occasion" and not labeling.carries_occasions(labelling.rows):
        raise NotSupported(
            f"level 'occasion' scores each occasion (a study's grouping of sessions, a visit) once, and the label "
            f"file {spec.labelling!r} names no occasion: write it with an {schema.OCCASION_COLUMN!r} column "
            f"({list(labeling.LABEL_FILE_OCCASION_COLUMNS)}), or score at level 'session'")
    # A class is made from a state file, a number from a value file: the kind is read from the
    # file's columns (labeling.label_file_kind, Labelling.kind), never assumed.
    wanted = models_schema.LABEL_KIND_OF_TARGET[spec.target_kind]
    held = labelling.kind
    if held != wanted:
        raise NotSupported(
            f"the label file {spec.labelling!r} is a {held} file, and the spec's target_kind {spec.target_kind!r} "
            f"reads a {wanted} file: name a {wanted} file"
            + (" (python -m riseup.run.labels --data-root <root> --kind value writes one from a numeric participants column)"
               if wanted == "value" else ""))
    if spec.target_kind != "classes":
        return labelling
    present = set(labelling.kept_states)
    missing = sorted(set(spec.states) - present)
    if missing:
        raise NotSupported(
            f"the label file {spec.labelling!r} holds no state(s) {missing}; it holds {sorted(present)}")
    return labelling


def _read_split(root, spec, *, filesystem, byte_budget, force_full_read) -> split_files.FrozenSplit:
    try:
        frozen = split_files.read_frozen_split(
            root, spec.split, filesystem=filesystem, byte_budget=byte_budget, force_full_read=force_full_read,
            allow_unfrozen=True)
    except FileNotFoundError as error:
        raise NotSupported(f"no frozen split {spec.split!r}: {error}") from error
    if frozen.record is None:
        raise NotSupported(
            f"split {spec.split!r} is not frozen (no {split_files.SPLITS_DIRNAME}/"
            f"{split_files.frozen_record_file(spec.split)}): freeze it (riseup.run.split), so the "
            "people a result is scored on cannot change under it")
    # A split without parts (task_fold) is accepted: one drawn from fractions alone has task sets
    # only, which single_split reads; nested_cv refuses it at planning (models.experiment).
    if frozen.fold_assignment_hash is not None and not frozen.folds_frozen:
        raise NotSupported(
            f"split {spec.split!r} has outer folds its freeze record does not fingerprint; re-freeze it so the "
            "folds cannot change under a result")
    if frozen.subset_assignment_hash is not None and not frozen.subsets_frozen:
        raise NotSupported(
            f"split {spec.split!r} has task sets ({split_files.SPLITS_DIRNAME}/{spec.split}.parquet's "
            f"{task_units.TASK_SET_COLUMN} column) its freeze record does not fingerprint. Freeze them as they are "
            "(split_files.freeze_split with the file as it stands), so they cannot change under a result; or make "
            "subsets from the folds instead (`python -m riseup.run.split --data-root <root> --name <split> --add-subsets`, which "
            "replaces these only with --overwrite)")
    # "all" names no split column: everyone scored is representative.
    column_form = spec.representative is not None and spec.representative != task_spec.REPRESENTATIVE_ALL
    if column_form and spec.representative.column not in frozen.frame.columns:
        raise NotSupported(
            f"split {spec.split!r} has no column {spec.representative.column!r} for the representative subsample")
    if column_form:
        held = set(frozen.frame[spec.representative.column].dropna().tolist())
        absent = [v for v in spec.representative.values if v not in held]
        if absent:
            raise NotSupported(
                f"split {spec.split!r}'s column {spec.representative.column!r} holds none of {absent}")
    return frozen


def _check_label_version(frozen: split_files.FrozenSplit, labelling: labels.Labelling, name: str) -> None:
    """Refuse a task one of whose label files was rewritten after its split was frozen on it.

    A split's freeze record may name the version of each labelling its cases and controls were drawn from
    (``split_files.LABEL_VERSIONS_KEY``); a label file of the task's, read at another version, would score other
    starts against those roles, or put the detectors' records on other days (``split_files.check_label_versions``). A
    record that names no version, or not this labelling, passes. A refusal only: it enters no identity.

    Raises
    ------
    NotSupported
    """
    try:
        split_files.check_label_versions(frozen, {name: labelling.label_source_version})
    except ValueError as error:
        raise NotSupported(str(error)) from error


def frozen_split_names(root: paths.StorePath, *, filesystem=None) -> list[str]:
    """The frozen splits a root holds, by name, sorted: each split ``split_files.list_splits`` lists with a freeze record.

    A split is frozen when a freeze record is in force for it
    (``split_files.record_file_in_force``: its own, or the legacy
    ``_FROZEN.json`` naming it); the records are opened, no split file is.
    What a task with ``split: null`` is refused on
    (pre-training's people are never read where a split exists).
    """
    return [name for name in split_files.list_splits(root, filesystem=filesystem)
            if split_files.record_file_in_force(root, name, filesystem=filesystem) is not None]


def _stratified_on(record: t.Mapping[str, t.Any] | None) -> str | None:
    """The labelling a split's freeze record says its folds were stratified on, or ``None``.

    ``riseup.run.split --stratify-labelling`` records it as
    ``provenance.stratified_on.labelling``; a split frozen otherwise has none.
    """
    provenance = (record or {}).get("provenance") or {}
    stratified = provenance.get("stratified_on") if isinstance(provenance, t.Mapping) else None
    return stratified.get("labelling") if isinstance(stratified, t.Mapping) else None


def _check_classes_present(units: pd.DataFrame, spec: task_spec.TaskSpec) -> None:
    """Every class of the task has a unit somewhere, whatever the protocol: the label file's spans are long
    enough for a unit of each."""
    empty = [c for c in spec.class_names if not (units["target"] == c).any()]
    if not empty:
        return
    raise NotSupported(
        f"{empty} have no units at all: the label file holds no span of their states long enough for a "
        "unit; try a shorter unit.length (`python -m riseup.run.check_tables --data-root <root> --unit-lengths ...` says how "
        "many units each holds)")


def _several_states(units: pd.DataFrame, spec: task_spec.TaskSpec,
                    occasions: pd.DataFrame | None) -> pd.DataFrame | None:
    """:attr:`TaskUnits.several_states` of a built task: ``None`` when nobody's target varies."""
    if spec.target_kind not in ("classes", "value") or units.empty:
        return None
    keyed = task_units.with_occasions(units, occasions) if spec.level == "occasion" else units
    people = task_units.people_in_several_states(keyed, level=spec.level, target_kind=spec.target_kind)
    return people if len(people) else None


def _check_folds(units: pd.DataFrame, spec: task_spec.TaskSpec, n_folds: int, *,
                 stratified_labelling: str | None = None) -> None:
    """Every class of the task has a unit in every part, else refused naming the class and the parts.

    The protocol's check, not the split's: a cross-validated protocol selects
    on one part and scores another in every round, so a class absent from a
    part leaves a round nothing to choose or score it on. The splitter balances
    on a labelling's states and cannot know a task's classes (it warns where a
    state has fewer holders than parts), so ``models.experiment`` asks this at
    planning under ``nested_cv``; the hint names the remedy.
    """
    present = units.groupby("outer_fold", observed=True)["target"].unique()
    gaps = []
    for fold in range(n_folds):
        held = set(present.get(fold, []))
        lacking = [c for c in spec.class_names if c not in held]
        if lacking:
            gaps.append(f"part {fold} has no unit of {lacking}")
    if gaps:
        empty = [c for c in spec.class_names if not (units["target"] == c).any()]
        if empty:
            # No unit anywhere: the labels hold no span of these states long
            # enough for a unit at this length (units_per_length says which fit).
            hint = (f". {empty} have no units at all: the label file holds no span of their states "
                    "long enough for a unit; try a shorter unit.length "
                    "(`python -m riseup.run.check_tables --data-root <root> --unit-lengths ...` says how many units each holds)")
        elif stratified_labelling == spec.labelling:
            # Already stratified on this labelling: a class held by fewer people
            # than folds cannot reach every fold, however the folds are drawn.
            hint = (f". Every class has units, but not in every part, and split {spec.split!r} is already "
                    f"stratified on {spec.labelling!r}, so a class is held by too few people to reach all "
                    f"{n_folds} parts: freeze a split with fewer parts (`python -m riseup.run.split --n-folds ...`), "
                    "or merge the class into another in the spec's classes")
        else:
            # Every class has units, the folds did not deal them evenly: a split
            # stratified on this labelling deals each class across the folds.
            hint = (". Every class has units, but not in every part: freeze a split stratified on this "
                    "labelling (`python -m riseup.run.split --stratify-labelling ...`)")
        raise NotSupported(
            "every class must have units in every part (outer fold), since a per-part AUROC needs each class: "
            + "; ".join(gaps) + hint)


def build_task(
    root: paths.StorePath,
    spec: task_spec.TaskSpec,
    *,
    filesystem=None,
    byte_budget: int | None = None,
    force_full_read: bool = False,
    shared: SharedReads | None = None,
    recorded: bool = False,
) -> TaskUnits:
    """Read what ``spec`` needs from ``root``, check it, and build its units.

    Parameters
    ----------
    root : Path or str
        The dataset root, local or ``gs://`` (with ``filesystem``).
    spec : TaskSpec
        ``spec.load`` output.
    filesystem, byte_budget, force_full_read
        As for every priced read.
    shared : SharedReads, optional
        Passed to the two builds of one task (its unmatched and matched units):
        the first fills it with the split, the label file, the coverage table and
        the unit grid it read and placed, the second takes them instead of
        reading and placing them again (:class:`SharedReads`).
    recorded : bool
        The task of a recorded experiment, rebuilt to be read: the launch rules
        that keep a new task off a root (a split-less task on a root holding a
        frozen split) do not apply to it (:func:`_build_unlabelled_or_unsplit`).

    Returns
    -------
    TaskUnits

    Raises
    ------
    NotSupported
        What would let the task run (module docstring).
    """
    if spec.novelty:
        # The state task: spans on the label timeline, not windows on coverage.
        return _build_state(root, spec, filesystem=filesystem, byte_budget=byte_budget,
                            force_full_read=force_full_read)
    if not spec.labelled or spec.split is None:
        # A clustering task with no labelling or no split (the descriptive mode): its own build.
        return _build_unlabelled_or_unsplit(root, spec, filesystem=filesystem, byte_budget=byte_budget,
                                            force_full_read=force_full_read, recorded=recorded)
    key = None if shared is None else _shared_key(root, spec, filesystem=filesystem, byte_budget=byte_budget,
                                                  force_full_read=force_full_read)
    held = None if shared is None else shared.take(key)
    frozen = held["frozen"] if held else _read_split(root, spec, filesystem=filesystem, byte_budget=byte_budget,
                                                     force_full_read=force_full_read)
    has_parts = frozen.fold_assignment_hash is not None
    if has_parts:
        task_folds = frozen.task_folds
        n_folds = int(task_folds.max()) + 1 if len(task_folds) else 0
    else:
        # No parts: every pretrain_held_out participant with a null part, so the units' outer_fold is null throughout.
        held_out_ids = frozen.frame.loc[split_rules.in_set(frozen.frame, split_rules.PRETRAIN_HELD_OUT),
                                    "participant_id"]
        task_folds = pd.Series(pd.array([pd.NA] * len(held_out_ids), dtype="Int64"), index=pd.Index(held_out_ids))
        n_folds = 0
    task_sets = frozen.task_sets if frozen.subset_assignment_hash is not None else None
    labelling = held["labelling"] if held else _read_labelling(
        root, spec, filesystem=filesystem, byte_budget=byte_budget, force_full_read=force_full_read)
    _check_label_version(frozen, labelling, spec.labelling)
    matched_sets = None
    matching_hash = None
    sets_labelling = None
    if spec.matched:
        try:
            matched_sets = split_files.read_matched_sets(
                frozen, root, filesystem=filesystem, byte_budget=byte_budget, force_full_read=force_full_read,
                allow_unfrozen=True)
        except FileNotFoundError as error:
            raise NotSupported(f"{error}; drop 'matched' to run the unmatched analysis") from error
        if not frozen.matching_frozen:
            raise NotSupported(
                f"split {spec.split!r}'s matched sets are not fingerprinted in its freeze record: re-freeze them "
                "with the split, or drop 'matched' to run the unmatched analysis")
        matching_hash = frozen.record.get(split_files.MATCHING_RECORD_KEY)
        # A variant label file (a variant of a primary labelling) has no sets of
        # its own: it reads its primary file's, restricted to its own cases.
        sets_labelling = (labelling.entry or {}).get("variant_of") or spec.labelling
    if held:
        coverage, regime, grid, first_rows = held["coverage"], held["regime"], held["grid"], held["first_rows"]
    else:
        coverage = read_coverage(
            root, spec.unit.epoch_length_s, participant_ids=list(task_folds.index.astype(str)),
            filesystem=filesystem, byte_budget=byte_budget, force_full_read=force_full_read)
        regime = canonical.dataset_deployment_regime(root, filesystem=filesystem)
        grid, first_rows = None, first_day_rows(coverage)

    try:
        if grid is None:
            # The pretrain_held_out people's observation grid (units.observation_grid), placed here rather than in
            # build_units so a second build of this task can be handed it (SharedReads).
            grid = task_units.observation_grid(
                coverage, spec.unit, participant_ids=pd.Index(task_folds.index.astype(str)), deployment_regime=regime)
            if shared is not None:
                shared.put(key, frozen=frozen, labelling=labelling, coverage=coverage, regime=regime,
                           grid=grid.copy(), first_rows=first_rows)
        units = task_units.build_units(
            spec,
            coverage=coverage,
            grid=grid,
            label_rows=labelling.rows,
            task_folds=task_folds,
            split_frame=frozen.frame,
            deployment_regime=regime,
            matched_sets=matched_sets,
            sets_labelling=sets_labelling,
            task_sets=task_sets,
        )
    except task_units.UnitsRefused as error:
        raise NotSupported(str(error)) from error
    if spec.target_kind == "classes":
        # Every class has units; whether it has them in every part is the protocol's question
        # (nested_cv's, asked at planning by models.experiment, which calls _check_folds).
        _check_classes_present(units, spec)
    elif units.empty:
        # A value task needs units to fit and score; whether every role holds some is the protocol's.
        raise NotSupported(
            f"the value label file {spec.labelling!r} gives no unit: none of its labelled sessions of people "
            "held out from pre-training holds a unit of this length (python -m riseup.run.check_tables "
            "--unit-lengths ... says how many units each length places)")
    held_out_rows = labelling.rows.loc[
        labelling.rows["participant_id"].astype(str).isin(task_folds.index.astype(str)).to_numpy(dtype=bool)]
    if labelling.mode == "session":
        off_record = int((~labeling.matched_session_labels(held_out_rows, coverage)).sum())
    else:
        _, off_record = task_units.clip_labels_to_recordings(held_out_rows, coverage)
    occasions = task_units.occasion_map(labelling.rows)
    task_units.assert_units(units, matched=spec.matched, level=spec.level, task_folds=task_folds,
                            occasions=occasions, task_sets=task_sets, target_kind=spec.target_kind,
                            untargeted=presets.get(spec.task).keep_untargeted)
    counts = (task_units.class_counts(units, level=spec.level, occasions=occasions) if spec.target_kind == "classes"
              else task_units.value_counts(units, level=spec.level, occasions=occasions))
    return TaskUnits(
        spec=spec,
        units=units,
        units_hash=task_units.units_hash(units, target_kind=spec.target_kind),
        counts=counts,
        labelling_id=labelling.labelling_id,
        label_source_version=labelling.label_source_version,
        assignment_hash=frozen.assignment_hash,
        fold_assignment_hash=frozen.fold_assignment_hash,
        matching_hash=matching_hash,
        n_folds=n_folds,
        label_spans_off_record=off_record,
        occasions=occasions,
        subset_assignment_hash=frozen.subset_assignment_hash,
        several_states=_several_states(units, spec, occasions),
        split_record=frozen.record,
        first_day_rows=first_rows,
    )


def hot_window(entry: t.Mapping[str, t.Any] | None, name: str) -> tuple[int, int]:
    """A state labelling's hot window ``(hot_pre, hot_post)``: its catalogue entry's ``parameters.hot.default``.

    A task reading whole windows takes each hot span's anchor as ``label_start + hot_pre``; a task reading hot
    runs (``spec.hot_runs``) reads ``[H, 0]`` and takes the anchor from its ``anchors`` file (``units.state_runs``).

    Raises
    ------
    NotSupported
        An entry without it: the state task reads each hot span's anchor as ``label_start + hot_pre``.
    """
    value = (((entry or {}).get("parameters") or {}).get("hot") or {}).get("default")
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or not all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in value)):
        raise NotSupported(
            f"the label file {name!r}'s catalogue entry gives no parameters.hot.default [hot_pre, hot_post]: the state "
            "task reads each hot span's anchor as its label_start + hot_pre, so the entry must say both")
    return int(value[0]), int(value[1])


def _hot_window_problem(entry: t.Mapping[str, t.Any] | None, name: str) -> str | None:
    """Why the state task cannot read a labelling's hot window from its catalogue entry, or ``None``."""
    try:
        hot_window(entry, name)
    except NotSupported as error:
        return str(error)
    return None


def day_start_hour(entry: t.Mapping[str, t.Any] | None, name: str) -> int:
    """The hour a label file's days start at: its catalogue entry's ``parameters.day_start_hour``.

    A state task's days start at its ``unit.day_start_hour`` and are dated by the day they end
    (``preprocessing.windowing.stream.window_date``), and a label file's dates mean the same days only when its days
    start at the same hour. So the entry must say which: with no hour, a date might be the calendar day or the noon
    day ending on it, a day apart, and no default can tell. A whole hour from 0 to 23
    (``preprocessing.windowing.stream.check_day_start_hour``, the one check of a day start hour).

    Raises
    ------
    NotSupported
        An entry with no ``parameters.day_start_hour``, or one that is not a whole hour from 0 to 23 (24, ``true``,
        ``"12"``).
    """
    parameters = (entry or {}).get("parameters")
    if not isinstance(parameters, t.Mapping) or "day_start_hour" not in parameters:
        raise NotSupported(
            f"the label file {name!r}'s catalogue entry gives no parameters.day_start_hour: the state task reads its "
            "dates as days starting at that hour, dated by the day they end, so the entry must say which hour "
            "(without it a date could be one day or the next)")
    try:
        return stream.check_day_start_hour(parameters["day_start_hour"])
    except ValueError as error:
        raise NotSupported(f"the label file {name!r}'s catalogue entry gives parameters.day_start_hour "
                           f"{parameters['day_start_hour']!r}, and a day start hour is a whole hour, 0 to 23") from error


def _day_start_hour_problem(entry: t.Mapping[str, t.Any] | None, name: str) -> str | None:
    """Why a label file's catalogue entry gives the state task no day start hour, or ``None``."""
    try:
        day_start_hour(entry, name)
    except NotSupported as error:
        return str(error)
    return None


def _check_day_start_hour(entry: t.Mapping[str, t.Any] | None, name: str, spec: task_spec.TaskSpec, *,
                          role: str) -> None:
    """Refuse a file the state task reads in ``role`` unless its days start at the task's ``unit.day_start_hour``.

    Raises
    ------
    NotSupported
        :func:`day_start_hour`'s refusals, and an hour other than the task's, naming the file and both hours.
    """
    hour = day_start_hour(entry, name)
    task_hour = int(spec.unit.day_start_hour)
    if hour != task_hour:
        raise NotSupported(
            f"the label file {name!r} ({role}) dates days that start at hour {hour} (its catalogue entry's "
            f"parameters.day_start_hour), and the task's days start at hour {task_hour} (unit.day_start_hour): its "
            "dates would be read as other days. Name a label file written for the task's days, or set "
            f"unit.day_start_hour to {hour}")


#: The detector rules a labelling's catalogue entry may record under ``parameters``, and the task field each must equal.
DETECTOR_RULE_FIELDS: tuple[tuple[str, str], ...] = (("burn_in_valid_days", "min_history_days"),
                                                     ("silence_days", "unit.reset_after_days"))


def _check_detector_rules(entry: t.Mapping[str, t.Any] | None, name: str, spec: task_spec.TaskSpec) -> None:
    """Refuse the task's labelling when its day labels were made under other detector rules than the task's.

    The day labels follow a detector's states: its burn-in (``parameters.burn_in_valid_days``) and the day without
    data, in a row, on which it goes dormant (``parameters.silence_days``). The task steps its detectors by
    ``min_history_days`` and ``unit.reset_after_days``; where they differ, a run would score labels made for another
    detector. Compared only where the entry records the value: an entry that records neither is read as before.

    Raises
    ------
    NotSupported
        A recorded value other than the task's, naming the file, both fields and both values.
    """
    parameters = (entry or {}).get("parameters")
    if not isinstance(parameters, t.Mapping):
        return
    of_task = {"min_history_days": spec.min_history_days, "unit.reset_after_days": spec.unit.reset_after_days}
    for recorded, field in DETECTOR_RULE_FIELDS:
        value, mine = parameters.get(recorded), of_task[field]
        if value is None or mine is None or isinstance(value, bool) or not isinstance(value, int):
            continue
        if int(value) != int(mine):
            raise NotSupported(
                f"the label file {name!r} was made with {recorded} {value} (its catalogue entry's "
                f"parameters.{recorded}), and the task's {field} is {mine}: the day labels follow a detector under "
                f"other rules than the one the task runs. Set the task's {field} to {value}, or name a label file "
                "made under the task's rules")


def _read_state_labelling(root, spec: task_spec.TaskSpec, *, filesystem, byte_budget,
                          force_full_read) -> tuple[labels.Labelling, tuple[str, ...]]:
    """The state task's labelling, every state, and the hot states it lists that the file lacks.

    A listed hot state the file does not hold is admitted, with a warning, when the catalogue entry's
    selections declare it (a small or synthetic root may hold no start of a declared kind); any other
    state the file lacks is refused, as a typo would be.
    """
    import warnings

    try:
        labelling = labels.read_labelling(root, spec.labelling, filesystem=filesystem, byte_budget=byte_budget,
                                          force_full_read=force_full_read)
    except FileNotFoundError as error:
        raise NotSupported(f"no label file {spec.labelling!r}: {error}") from error
    if labelling.mode != "span" or labelling.kind != "state":
        raise NotSupported(f"the label file {spec.labelling!r} is a {labelling.mode}-mode {labelling.kind} file, and "
                           "the state task reads a span-mode state file")
    held = set(labelling.kept_states)
    hot = dict(spec.classes)[spec.positive_class]
    declared = {state for sel in ((labelling.entry or {}).get("selections") or {}).values()
                for state in sel.get("states", [])}
    missing = sorted(set(spec.states) - held)
    absent = tuple(m for m in missing if m in hot and m in declared)
    refused = sorted(set(missing) - set(absent))
    if refused:
        raise NotSupported(f"the label file {spec.labelling!r} holds no state(s) {refused}; it holds {sorted(held)}")
    if absent:
        warnings.warn(f"the label file {spec.labelling!r} holds no {list(absent)}, which its catalogue entry's "
                      "selections declare: they give no start here", UserWarning, stacklevel=3)
    return labelling, absent


def _build_state(root, spec: task_spec.TaskSpec, *, filesystem, byte_budget, force_full_read) -> TaskUnits:
    """:func:`build_task` for the state task.

    Reads the split (frozen, task sets fingerprinted), the task labelling (every state; a declared but absent
    hot state warned), its hot window from its catalogue entry, every other ``cold_in`` labelling (each holding a
    cold state of the task's), the two events labellings in their roles, and checks the coverage table at 3600 s is
    complete (the streamed day reads ``epochs``; read nothing of it here). Every label file read must date days that
    start at the task's ``unit.day_start_hour`` (:func:`day_start_hour`; refused otherwise, and refused when its
    entry records no hour). Builds ``units.state_units`` for the ``pretrain_held_out`` people; under
    ``spec.hot_runs`` each hot span is a run, anchored on the ``anchors`` rows (``units.state_runs``).
    """
    frozen = _read_split(root, spec, filesystem=filesystem, byte_budget=byte_budget, force_full_read=force_full_read)
    has_parts = frozen.fold_assignment_hash is not None
    held_out_ids = frozen.frame.loc[split_rules.in_set(frozen.frame, split_rules.PRETRAIN_HELD_OUT),
                                "participant_id"].astype(str)
    if has_parts:
        task_folds = frozen.task_folds
        n_folds = int(task_folds.max()) + 1 if len(task_folds) else 0
    else:
        task_folds = pd.Series(pd.array([pd.NA] * len(held_out_ids), dtype="Int64"), index=pd.Index(held_out_ids))
        n_folds = 0
    task_sets = frozen.task_sets if frozen.subset_assignment_hash is not None else None
    labelling, absent = _read_state_labelling(root, spec, filesystem=filesystem, byte_budget=byte_budget,
                                              force_full_read=force_full_read)
    _check_label_version(frozen, labelling, spec.labelling)
    _check_day_start_hour(labelling.entry, spec.labelling, spec, role="the task's labelling")
    _check_detector_rules(labelling.entry, spec.labelling, spec)
    window = hot_window(labelling.entry, spec.labelling)
    cold_states = set(dict(spec.classes)[spec.cold_class])
    cold_rows, cold_versions = {}, {spec.labelling: labelling.label_source_version}
    for name in spec.cold_in:
        if name == spec.labelling:
            continue
        try:
            other = labels.read_labelling(root, name, filesystem=filesystem, byte_budget=byte_budget,
                                          force_full_read=force_full_read)
        except FileNotFoundError as error:
            raise NotSupported(f"cold_in names {name!r}, and there is no such label file: {error}") from error
        if other.mode != "span" or other.kind != "state":
            raise NotSupported(f"cold_in names {name!r}, a {other.mode}-mode {other.kind} file: a cold_in labelling "
                               "is a span-mode state file")
        if not cold_states & set(other.kept_states):
            raise NotSupported(f"cold_in names {name!r}, which holds none of the task's cold states "
                               f"{sorted(cold_states)}: a day is cold for the participant when it is cold in every one")
        _check_label_version(frozen, other, name)
        _check_day_start_hour(other.entry, name, spec, role="cold_in")
        cold_rows[name] = other.rows
        cold_versions[name] = other.label_source_version
    events, versions = {}, {}
    for role in labels.EVENTS_ROLES:
        name = getattr(spec, role)
        try:
            read = labels.read_events(root, name, role=role, filesystem=filesystem, byte_budget=byte_budget,
                                      force_full_read=force_full_read)
        except FileNotFoundError as error:
            raise NotSupported(f"{role} names {name!r}, and there is no such label file: {error}") from error
        except ValueError as error:
            raise NotSupported(str(error)) from error
        _check_label_version(frozen, read, name)
        _check_day_start_hour(read.entry, name, spec, role=role)
        rows = read.rows
        events[role] = rows.loc[rows["participant_id"].astype(str).isin(set(held_out_ids))].reset_index(drop=True)
        versions[role] = read.label_source_version
    _check_coverage(root, spec.unit.epoch_length_s, filesystem=filesystem, byte_budget=None, force_full_read=True,
                    hint="")
    try:
        units = task_units.state_units(spec, task_rows=labelling.rows, cold_rows=cold_rows, hot_pre=window[0],
                                       hot_post=window[1], task_folds=task_folds, task_sets=task_sets,
                                       split_frame=frozen.frame,
                                       anchors=events["anchors"] if spec.hot_runs else None)
    except task_units.UnitsRefused as error:
        raise NotSupported(str(error)) from error
    task_units.assert_state_units(units, hot_runs=spec.hot_runs)
    if not (units["kind"] == task_units.HOT).any():
        raise NotSupported(f"the label file {spec.labelling!r} gives no scored start among the people the split holds "
                           "out from pre-training: "
                           f"none of its spans of {list(dict(spec.classes)[spec.positive_class])}")
    people_frame = task_units.state_people(spec, task_folds=task_folds, task_sets=task_sets,
                                           split_frame=frozen.frame)
    state = StateInputs(events=events, events_versions=versions, cold_in_versions=cold_versions,
                        hot_window=window, absent_hot_states=absent, people=tuple(sorted(set(held_out_ids))),
                        people_frame=people_frame)
    return TaskUnits(
        spec=spec,
        units=units,
        units_hash=task_units.state_units_hash(units, versions=cold_versions),
        counts=task_units.state_counts(units),
        labelling_id=labelling.labelling_id,
        label_source_version=labelling.label_source_version,
        assignment_hash=frozen.assignment_hash,
        fold_assignment_hash=frozen.fold_assignment_hash,
        matching_hash=None,
        n_folds=n_folds,
        label_spans_off_record=None,
        subset_assignment_hash=frozen.subset_assignment_hash,
        split_record=frozen.record,
        state=state,
    )


def family_anchors(listing: pd.DataFrame, family: t.Any) -> list[str]:
    """The ``anchors`` events files of ``family`` in a root's label listing (``labels.list_labellings``), by name.

    The files :func:`reading_starts` takes a reading's known events from, and so the files a run with that reading
    declares it reads (``models.experiment.dataset_reads``). None for a missing family.
    """
    if family is None or (not isinstance(family, str) and pd.isna(family)):
        return []
    anchors = listing.loc[(listing[labels.EVENTS_ROLE_KEY].astype("string") == "anchors").fillna(False)
                          & (listing["family"].astype("string") == str(family)).fillna(False)]
    return [str(n) for n in anchors["name"]]


def reading_starts(root, task: TaskUnits, labelling: str, *, classes: t.Mapping[str, t.Sequence[str]] | None = None,
                   filesystem=None, byte_budget: int | None = None,
                   force_full_read: bool = False) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """A reading's starts: the hot spans of another state labelling among the
    task's ``pretrain_held_out`` people, with its own hot window, marked as the task marks its people, and the
    ``known`` events of that labelling's family (the ``anchors`` events file whose catalogue entry names the
    same family).

    Each row keeps its span's ``start`` and ``end``: a whole window for a task reading whole windows, one run for
    a task reading hot runs (``spec.hot_runs``), whose runs are anchored on the family's ``anchors`` file as the
    task's are (``units.state_runs``): the task's own ``anchors`` file when it is of that family, else the
    family's one. A start's hot days are then the union over its rows (``participant_id``, ``start_key``) of
    ``[start, min(end, anchor - 1)]``.

    Parameters
    ----------
    labelling : str
        A span-mode state labelling.
    classes : mapping, optional
        The reading's classes (its ``hot`` states); the task's when ``None``.

    Returns
    -------
    (starts, known) : tuple
        ``starts``: ``participant_id``, ``start_key``, ``anchor``, ``start``, ``end``, ``hot_pre``, ``hot_post``,
        ``task_set``, ``representative``; ``known``: ``participant_id``, ``label_start``, or ``None`` when the
        family has no ``anchors`` file.

    Raises
    ------
    NotSupported
        No such labelling, one that is not a span-mode state file, or a catalogue entry without its hot window; a
        labelling, or the family's ``anchors`` file read for it, whose days do not start at the task's
        ``unit.day_start_hour`` or whose entry records no hour (:func:`day_start_hour`); under hot runs, a family
        with no ``anchors`` file or several (none of them the task's), and a run ``units.state_runs`` refuses.
    """
    if task.state is None or task.state.people_frame is None:
        raise ValueError("a reading's starts are a state task's")
    try:
        read = labels.read_labelling(root, labelling, filesystem=filesystem, byte_budget=byte_budget,
                                     force_full_read=force_full_read)
    except FileNotFoundError as error:
        raise NotSupported(f"reading {labelling!r}: no such label file ({error})") from error
    if read.mode != "span" or read.kind != "state":
        raise NotSupported(f"reading {labelling!r} is a {read.mode}-mode {read.kind} file; a reading's starts come "
                           "from a span-mode state file")
    _check_day_start_hour(read.entry, labelling, task.spec, role="a reading")
    hot_pre, hot_post = hot_window(read.entry, labelling)
    hot_states = list((classes or dict(task.spec.classes))[task.spec.positive_class])
    people = task.state.people_frame
    rows = read.rows.loc[read.rows[schema.PARTICIPANT_ID_COLUMN].astype(str).isin(
        set(people[schema.PARTICIPANT_ID_COLUMN].astype(str)))]
    runs = task.spec.hot_runs
    if not runs:
        try:
            starts = task_units.state_starts(rows, hot_states, hot_pre=hot_pre, hot_post=hot_post)
        except task_units.UnitsRefused as error:
            raise NotSupported(f"reading {labelling!r}: {error}") from error
    family = (read.entry or {}).get("family")
    known = None
    if family is not None:
        names = family_anchors(labels.list_labellings(root, filesystem=filesystem), family)
        if runs and len(names) > 1:
            # Runs are anchored on these events, so which file is read must be unambiguous: the task's own, when
            # it is of this family, else the family's only one.
            if task.spec.anchors not in names:
                raise NotSupported(f"reading {labelling!r} reads hot runs, and its family {family!r} has "
                                   f"{len(names)} anchors files {sorted(names)}, none of them the task's "
                                   f"{task.spec.anchors!r}: a run's anchor must come from one")
            names = [task.spec.anchors]
        if names:
            events = labels.read_events(root, names[0], role="anchors", filesystem=filesystem,
                                        byte_budget=byte_budget, force_full_read=force_full_read)
            _check_day_start_hour(events.entry, names[0], task.spec, role=f"the anchors of reading {labelling!r}")
            known = events.rows[[schema.PARTICIPANT_ID_COLUMN, "label_start"]]
    if runs:
        if known is None:
            raise NotSupported(f"reading {labelling!r} reads hot runs, and its catalogue entry names no family with "
                               "an anchors file: a run's anchor is the first event of the family's anchors file "
                               "after it")
        try:
            starts = task_units.state_runs(rows, hot_states, hot_pre=hot_pre, hot_post=hot_post, anchors=known)
        except task_units.UnitsRefused as error:
            raise NotSupported(f"reading {labelling!r}: {error}") from error
    starts = starts.merge(people[[schema.PARTICIPANT_ID_COLUMN, task_units.TASK_SET_COLUMN, "representative"]],
                          on=schema.PARTICIPANT_ID_COLUMN, how="left")
    columns = [schema.PARTICIPANT_ID_COLUMN, "start_key", "anchor", "start", "end", "hot_pre", "hot_post",
               task_units.TASK_SET_COLUMN, "representative"]
    return starts[columns].reset_index(drop=True), known


def _build_unlabelled_or_unsplit(root, spec: task_spec.TaskSpec, *, filesystem, byte_budget,
                                 force_full_read, recorded: bool = False) -> TaskUnits:
    """:func:`build_task` for a clustering task with no labelling, no split, or neither.

    With a split, its ``pretrain_held_out`` people are the units' people and their parts
    and task sets ride on the units, as for every task. **Without one**
    (``split: null``, which ``models.experiment`` allows under ``descriptive``
    only) every person with coverage is kept, and the task is refused on a
    root holding any frozen split (:func:`frozen_split_names`), so wherever
    a split exists, pre-training's people are never read. With a
    labelling, the units are the labelling's (``units.build_units``); without
    one, every unit of the grid (``units.unlabelled_units``).

    The refusal is a launch rule: ``recorded`` (a recorded experiment rebuilt to be read,
    ``experiments.readers``) skips it, so an experiment made before a split was frozen
    stays readable; the record's units hash still says whether the units are the ones it
    was scored on.
    """
    frozen = None
    if spec.split is None:
        held = [] if recorded else frozen_split_names(root, filesystem=filesystem)
        if held:
            raise NotSupported(
                f"the task names no split (split: null, the descriptive mode with no split), and this root holds "
                f"frozen split(s) {held}: name one (\"split\": \"{held[0]}\"), so the people it holds out from "
                "pre-training are the ones clustered and pre-training's never are")
    else:
        frozen = _read_split(root, spec, filesystem=filesystem, byte_budget=byte_budget,
                             force_full_read=force_full_read)
    task_sets = None
    if frozen is None:
        coverage = read_coverage(root, spec.unit.epoch_length_s, filesystem=filesystem, byte_budget=byte_budget,
                                 force_full_read=force_full_read)
        everyone = pd.Index(sorted(coverage[schema.PARTICIPANT_ID_COLUMN].astype(str).unique()))
        task_folds = pd.Series(pd.array([pd.NA] * len(everyone), dtype="Int64"), index=everyone)
        n_folds = 0
        split_frame = pd.DataFrame({schema.PARTICIPANT_ID_COLUMN: pd.array(list(everyone), dtype="string")})
    else:
        if frozen.fold_assignment_hash is not None:
            task_folds = frozen.task_folds
            n_folds = int(task_folds.max()) + 1 if len(task_folds) else 0
        else:
            held_out_ids = frozen.frame.loc[split_rules.in_set(frozen.frame, split_rules.PRETRAIN_HELD_OUT),
                                        "participant_id"]
            task_folds = pd.Series(pd.array([pd.NA] * len(held_out_ids), dtype="Int64"), index=pd.Index(held_out_ids))
            n_folds = 0
        task_sets = frozen.task_sets if frozen.subset_assignment_hash is not None else None
        split_frame = frozen.frame
        coverage = read_coverage(root, spec.unit.epoch_length_s, participant_ids=list(task_folds.index.astype(str)),
                                 filesystem=filesystem, byte_budget=byte_budget, force_full_read=force_full_read)
    labelling = None
    if spec.labelled:
        labelling = _read_labelling(root, spec, filesystem=filesystem, byte_budget=byte_budget,
                                    force_full_read=force_full_read)
        if frozen is not None:
            _check_label_version(frozen, labelling, spec.labelling)
    regime = canonical.dataset_deployment_regime(root, filesystem=filesystem)
    first_rows = first_day_rows(coverage)
    try:
        grid = task_units.observation_grid(coverage, spec.unit, participant_ids=pd.Index(task_folds.index.astype(str)),
                                           deployment_regime=regime)
        units = task_units.build_units(
            spec, coverage=coverage, grid=grid, label_rows=None if labelling is None else labelling.rows,
            task_folds=task_folds, split_frame=split_frame, deployment_regime=regime, task_sets=task_sets)
    except task_units.UnitsRefused as error:
        raise NotSupported(str(error)) from error
    occasions = None
    off_record: int | None = None  # a task with no label file counts nothing
    if labelling is not None:
        _check_classes_present(units, spec)
        held_out_rows = labelling.rows.loc[
            labelling.rows["participant_id"].astype(str).isin(task_folds.index.astype(str)).to_numpy(dtype=bool)]
        if labelling.mode == "session":
            off_record = int((~labeling.matched_session_labels(held_out_rows, coverage)).sum())
        else:
            _, off_record = task_units.clip_labels_to_recordings(held_out_rows, coverage)
        occasions = task_units.occasion_map(labelling.rows)
    elif units.empty:
        raise NotSupported("the coverage table places no unit of this length for the task's people (python -m "
                           "riseup.run.check_tables --unit-lengths ... says how many units each length places)")
    task_units.assert_units(units, matched=False, level=spec.level, task_folds=task_folds, occasions=occasions,
                            task_sets=task_sets, target_kind=spec.target_kind)
    counts = (task_units.class_counts(units, level=spec.level, occasions=occasions) if spec.target_kind == "classes"
              else task_units.value_counts(units, level=spec.level, occasions=occasions))
    return TaskUnits(
        spec=spec,
        units=units,
        units_hash=task_units.units_hash(units, target_kind=spec.target_kind),
        counts=counts,
        labelling_id=None if labelling is None else labelling.labelling_id,
        label_source_version=None if labelling is None else labelling.label_source_version,
        assignment_hash=None if frozen is None else frozen.assignment_hash,
        fold_assignment_hash=None if frozen is None else frozen.fold_assignment_hash,
        matching_hash=None,
        n_folds=n_folds,
        label_spans_off_record=off_record,
        occasions=occasions,
        subset_assignment_hash=None if frozen is None else frozen.subset_assignment_hash,
        several_states=_several_states(units, spec, occasions),
        split_record=None if frozen is None else frozen.record,
        first_day_rows=first_rows,
    )


def first_day_coverage(
    task: TaskUnits,
    root: paths.StorePath,
    *,
    participant_ids: t.Sequence[str],
    filesystem=None,
    byte_budget: int | None = None,
    force_full_read: bool = False,
) -> pd.DataFrame:
    """Coverage rows of ``participant_ids`` from which ``models.data.tabular.first_days`` gives each first day.

    The rows ``task`` kept of each ``pretrain_held_out`` participant's first recorded day
    (:attr:`TaskUnits.first_day_rows`), so an experiment's calendar inputs --
    the calendar source and the balance report -- read the coverage table no
    second and third time after planning; for a task built without them, one
    priced read of the table (:func:`read_coverage`) for those participants.
    Either way ``first_days`` is the same: a participant's earliest date is
    the same over their first day's rows as over all of theirs.
    """
    if task.first_day_rows is None:
        return read_coverage(root, task.spec.unit.epoch_length_s, participant_ids=list(participant_ids),
                             filesystem=filesystem, byte_budget=byte_budget, force_full_read=force_full_read)
    rows = task.first_day_rows
    wanted = pd.Index(pd.Index(list(participant_ids)).astype(str))
    return rows.loc[rows[schema.PARTICIPANT_ID_COLUMN].astype(str).isin(wanted).to_numpy(dtype=bool)].reset_index(
        drop=True)


def first_day_rows(coverage: pd.DataFrame) -> pd.DataFrame:
    """The rows of a coverage table on each participant's first recorded day.

    Each participant's earliest ``date`` is the same over these rows as over
    the whole table (and a participant whose dates are all missing keeps every
    row, so stays a participant with no first day), so
    ``models.data.tabular.first_days`` gives the same answer from either: what
    the calendar inputs read of the table, a row or two per participant.
    """
    people = coverage[schema.PARTICIPANT_ID_COLUMN].astype(str)
    first = coverage.groupby(people, observed=True)["date"].transform("min")
    keep = (coverage["date"] == first).to_numpy(dtype=bool) | first.isna().to_numpy(dtype=bool)
    return coverage.loc[keep].reset_index(drop=True)


def check_spec(root: paths.StorePath, spec: task_spec.TaskSpec, **kwargs: t.Any) -> SupportReport:
    """:func:`build_task` as an answer rather than an exception.

    Takes :func:`build_task`'s keyword arguments. A refusal for a reason other
    than support (over the byte budget, a malformed file) still raises.
    """
    try:
        built = build_task(root, spec, **kwargs)
    except NotSupported as error:
        return SupportReport(supported=False, reason=str(error))
    return SupportReport(supported=True, reason=None, task_units=built)


@dataclasses.dataclass(frozen=True)
class _RootReads:
    """What :func:`check_root` and :func:`check_analyses` read of a root, once: listings, the catalogue, the splits.

    ``reason`` is the one every task on the root shares, or ``None``: no
    complete coverage table, else no usable frozen split (one with frozen outer
    folds or task sets).
    """

    listing: pd.DataFrame
    catalogue: dict
    reason: str | None


#: Why a root offers no task for want of a split (:func:`_read_root`).
_NO_USABLE_SPLIT: str = "no frozen split with frozen outer folds or task sets under splits/"


def _read_root(root: paths.StorePath, *, filesystem) -> _RootReads:
    """Listings, the label catalogue and each split's freeze record and split file: no label or coverage row."""
    coverage = coverage_resolutions(root, filesystem=filesystem)
    complete = sorted(e for e, s in coverage.items() if s == canonical.STATE_COMPLETE)
    if complete:
        coverage_reason = None
    elif not coverage:
        coverage_reason = "the store holds no epochs table"
    elif all(s == canonical.STATE_ABSENT for s in coverage.values()):
        coverage_reason = f"the store has no coverage table: derive it with `{_derive_command(root)}`"
    else:
        coverage_reason = f"no coverage table is complete yet: finish `{_derive_command(root)}`"

    usable = []
    for stem in split_files.list_splits(root, filesystem=filesystem):
        try:
            frozen = split_files.read_frozen_split(root, stem, filesystem=filesystem)
        except (FileNotFoundError, ValueError):
            continue
        # Frozen parts serve nested_cv and frozen task sets single_split (a split drawn from fractions
        # alone has subsets and no parts); the protocol is the experiment's, so either one serves here.
        if frozen.folds_frozen or frozen.subsets_frozen:
            usable.append(stem)

    reason = coverage_reason if coverage_reason is not None else (None if usable else _NO_USABLE_SPLIT)
    return _RootReads(listing=labels.list_labellings(root, filesystem=filesystem),
                      catalogue=labels.read_catalogue(root, filesystem=filesystem) or {}, reason=reason)


def _entry(reads: _RootReads, name: str) -> dict:
    """A label file's catalogue entry, ``{}`` where the catalogue has none; ``ValueError`` where it is no entry
    (``labels.catalogue_entry``)."""
    return labels.catalogue_entry(reads.catalogue, name) or {}


def _label_file_report(reads: _RootReads) -> pd.DataFrame:
    """:func:`check_root`'s rows, from what :func:`_read_root` read."""
    listing = reads.listing
    names = listing["name"].tolist() if not listing.empty else [pd.NA]
    rows = []
    for name in names:
        # A catalogue entry may list the file's states; without one the file is
        # not read here, and the state count is checked when a spec is built.
        entry, unreadable = {}, None
        if not pd.isna(name):
            try:
                entry = _entry(reads, name)
                labels.selections_of(entry)
            except ValueError as error:  # this file's row says why; the others are answered as ever
                entry, unreadable = {}, f"its catalogue entry cannot be read as it stands: {error}"
        states = entry.get("states")
        controls = entry.get("control_states")
        no_case = states is not None and controls is not None and not (set(states) - set(controls))
        events_role = entry.get(labels.EVENTS_ROLE_KEY)
        for task, preset in presets.PRESETS.items():
            novelty = preset.pinned.get("question") == task_spec.NOVELTY_QUESTION
            if not preset.built:
                reason = f"the {task} task is not built yet"
            elif pd.isna(name):
                reason = "the root has no label file under labels/"
            elif unreadable is not None:
                reason = unreadable
            elif events_role is not None:
                # An events labelling is read beside a task's labelling, in its role, never as it.
                reason = (f"an events labelling (its catalogue entry's {labels.EVENTS_ROLE_KEY} is {events_role!r}): a "
                          f"task reads it in that role (\"{events_role}\": \"{name}\"), never as its labelling")
            elif reads.reason is not None:
                reason = reads.reason  # no complete coverage table, or no usable frozen split
            elif no_case:
                reason = "its catalogue entry lists control states only: the file holds no case span"
            elif states is not None and len(list(states)) < 2:
                reason = f"the label file holds {len(list(states))} state(s); a supervised task needs two classes"
            elif novelty and _hot_window_problem(entry, name) is not None:
                # The state task reads each hot span's anchor through the entry's hot window.
                reason = _hot_window_problem(entry, name)
            elif novelty and _day_start_hour_problem(entry, name) is not None:
                # And its dates as days starting at the hour the entry records; a spec's hour is compared at build.
                reason = _day_start_hour_problem(entry, name)
            else:
                reason = None
            rows.append({"labelling": name, "task": task, "supported": reason is None, "reason": reason})
    out = pd.DataFrame(rows, columns=["labelling", "task", "supported", "reason"])
    return out.astype({"labelling": "string", "task": "string", "supported": "bool", "reason": "string"})


def check_root(root: paths.StorePath, *, filesystem=None) -> pd.DataFrame:
    """Each label file of a root and the presets it could serve, with no spec.

    Reads listings, the label catalogue and each split (its freeze record, and the
    split file to recompute its fingerprints) -- no label row and no coverage row --
    so it is cheap on any root. A catalogue entry's
    ``task`` key is carried, never read: whether a label file suits a
    participant-level task is the data's answer when a spec is built. For the
    state task, an entry giving no hot window (:func:`hot_window`) or no day
    start hour (:func:`day_start_hour`) is reported with the reason; whether the
    hour is a spec's ``unit.day_start_hour`` is checked when the spec is built.

    Returns
    -------
    pandas.DataFrame
        One row per (label file, preset): ``labelling``, ``task``,
        ``supported`` (bool) and ``reason`` (what would let it, or ``<NA>``).
        A root with no label file gives one row per preset with
        ``labelling`` ``<NA>``.
    """
    return _label_file_report(_read_root(root, filesystem=filesystem))


#: The columns of :func:`check_analyses`, in order, with their dtypes.
ANALYSIS_SUPPORT_COLUMNS: dict[str, str] = {
    "analysis": "string", "labelling": "string", "supported": "bool", "validated": "bool", "reason": "string",
    "needs": "string",
}

#: What an unsupported row of :func:`check_analyses` waits for (its ``needs``), where that is one thing a page can
#: make: a label file of the kind the analysis reads as its target, by label kind (``labeling.LABEL_KINDS``:
#: ``"state_labels"``, ``"value_labels"``), or a usable frozen split (:data:`NEEDS_SPLIT`). ``<NA>`` on a supported row
#: and on one waiting for anything else (a coverage table, a label file that cannot be read), whose ``reason`` says
#: what.
NEEDS_LABELS: dict[str, str] = {kind: f"{kind}_labels" for kind in labeling.LABEL_KINDS}
NEEDS_SPLIT: str = "split"
ANALYSIS_NEEDS: tuple[str, ...] = (*NEEDS_LABELS.values(), NEEDS_SPLIT)

#: Why an analysis has no row of its target kind on a root holding label files, none of that kind: what would let
#: it, by target kind (the label kind each reads is ``models.schema.LABEL_KIND_OF_TARGET``'s).
_NO_FILE_OF_KIND: dict[str, str] = {
    "classes": ("no label file under labels/ holds classes (a label_state per row): python -m riseup.run.labels "
                "writes one from a participants column of codes or words"),
    "value": ("no label file under labels/ holds values (a label_value per session): python -m riseup.run.labels "
              "--kind value writes one from a numeric participants column"),
}


def _label_kind(root: paths.StorePath, name: str, entry: t.Mapping[str, t.Any], *, filesystem) -> str:
    """A label file's kind (``labeling.LABEL_KINDS``), with no label row read.

    From its catalogue entry where the entry settles it: an entry listing
    ``states`` is a state file's, since a value file's entry may name no state
    (``labels.write_catalogue`` and ``labels.read_labelling`` refuse one).
    Otherwise from the file's columns, by the one definition
    (``labeling.label_file_kind``), read from the parquet footer: no row group
    is opened.

    Raises
    ------
    ValueError
        The footer cannot be read, the columns make no kind or both, or the entry is not an object of keys and
        values.
    """
    if not isinstance(entry, t.Mapping):
        raise ValueError(f"its {labels.CATALOGUE_FILENAME} entry is not an object of keys and values")
    if entry.get("states") is not None:
        return "state"
    import pyarrow.parquet as pq

    path = paths.join(root, labels.LABELS_DIRNAME, f"{name}.parquet")
    try:
        columns = pq.read_schema(paths.fs_path(path, filesystem), filesystem=filesystem).names
    except OSError as error:  # pyarrow's ArrowInvalid is a ValueError; a missing or unreadable file an OSError
        raise ValueError(str(error)) from error
    return labeling.label_file_kind(pd.DataFrame(columns=list(columns)))


def check_analyses(root: paths.StorePath, *, filesystem=None) -> pd.DataFrame:
    """Each analysis (``analyses.ANALYSES``) on a root: supported or not, on which label file, and validated or not.

    The answer per analysis the dashboard runs comes from :func:`check_root`'s
    reading of the root, so its reasons stay the one wording: the analysis's
    preset (``analyses.preset_for``) and, for each target kind it accepts, the
    label files of that kind (``models.schema.LABEL_KIND_OF_TARGET``), each
    file's kind from its catalogue entry or its columns (:func:`_label_kind`).
    So classification is offered on a state file, regression on a value file,
    and clustering on a state file, plus one row with no label file (target
    kind ``none``), supported where the store and a split allow and never
    validated. An analysis with no file of its kind gets one row with
    ``labelling`` ``<NA>``, saying what would make one. A ``command_line``,
    ``planned`` or ``library`` analysis gets one row, unsupported, its reason
    its status's (``analyses.STATUS_REASONS``), and reads nothing: the report
    covers every analysis the library declares, and a page leaves out the
    ``library`` ones it never lists. ``needs`` names what an
    unsupported row waits for where it is a label file of the analysis's kind
    or a usable frozen split (:data:`ANALYSIS_NEEDS`), so a page can say it in
    its own words without reading the reason's.

    As cheap as :func:`check_root`: listings, the catalogue, each split's
    freeze record and split file, and the footer of a label file whose
    catalogue entry does not list its states; no label row and no coverage
    row. A label file whose kind cannot be read is reported under every
    analysis that reads one, with the reason.

    Returns
    -------
    pandas.DataFrame
        :data:`ANALYSIS_SUPPORT_COLUMNS`, in the order of
        ``analyses.ANALYSES`` and then of the label files' names (clustering's
        unlabelled row first): ``analysis``; ``labelling`` (``<NA>`` where no
        label file applies); ``supported``; ``validated`` (the row's label
        file is of a kind the analysis reads as its target, so it validates
        the result: ``False`` on every row with no label file); ``reason``
        (the one thing that would let it, or why it is not on the page;
        ``<NA>`` when supported); ``needs`` (:data:`ANALYSIS_NEEDS`, or
        ``<NA>``: see above).
    """
    rows: list[dict[str, t.Any]] = []
    built = [a for a in analyses.ANALYSES.values() if a.status == "dashboard"]
    reads = _read_root(root, filesystem=filesystem) if built else None
    report = _label_file_report(reads) if reads is not None else None
    kinds: dict[str, str | None] = {}
    problems: dict[str, str] = {}
    if reads is not None and not reads.listing.empty:
        for name in reads.listing["name"]:
            try:
                kinds[name] = _label_kind(root, name, _entry(reads, name), filesystem=filesystem)
            except ValueError as error:
                kinds[name], problems[name] = None, f"{labels.LABELS_DIRNAME}/{name}.parquet: {error}"

    def row(analysis, labelling, supported, validated, reason, needs=pd.NA) -> None:
        rows.append({"analysis": analysis.key, "labelling": labelling, "supported": bool(supported),
                     "validated": bool(validated), "reason": reason, "needs": needs})

    def split_needed(reason) -> t.Any:
        # The root's own reason for want of a split (``_read_root``), the one constant; a row's reason is it only
        # when nothing about the label file came first.
        return NEEDS_SPLIT if not pd.isna(reason) and reason == _NO_USABLE_SPLIT else pd.NA

    for analysis in analyses.ANALYSES.values():
        if analysis.status != "dashboard":
            row(analysis, pd.NA, False, False, analyses.STATUS_REASONS[analysis.status])
            continue
        task = analyses.preset_for(analysis).name
        answers = report.loc[report["task"] == task].set_index("labelling")
        if task_spec.NO_TARGET in analysis.target_kinds:
            row(analysis, pd.NA, reads.reason is None, False, reads.reason, split_needed(reads.reason))
        labelled = [k for k in analysis.target_kinds if k != task_spec.NO_TARGET]
        wanted = {models_schema.LABEL_KIND_OF_TARGET[k] for k in labelled}
        offered = 0
        for name, kind in kinds.items() if wanted else ():
            if name in problems:
                row(analysis, name, False, False, problems[name])
            elif kind in wanted:
                answer = answers.loc[name]
                row(analysis, name, answer["supported"], True, answer["reason"], split_needed(answer["reason"]))
                offered += 1
        if labelled and not offered and task_spec.NO_TARGET not in analysis.target_kinds:
            if not kinds:  # no label file at all: check_root's own words
                reason = answers["reason"].iloc[0]
            else:
                reason = "; ".join(_NO_FILE_OF_KIND[k] for k in labelled)
            needs = NEEDS_LABELS[models_schema.LABEL_KIND_OF_TARGET[labelled[0]]] if len(labelled) == 1 else pd.NA
            row(analysis, pd.NA, False, False, reason, needs)
    out = pd.DataFrame(rows, columns=list(ANALYSIS_SUPPORT_COLUMNS))
    return out.astype(ANALYSIS_SUPPORT_COLUMNS)


#: The columns of :func:`units_per_length`.
UNITS_PER_LENGTH_COLUMNS: tuple[str, ...] = (
    "epoch_length_s", "length", "step_size", "n_units", "n_participants", "n_sessions", "circadian_applicable",
)


def units_per_length(
    root: paths.StorePath,
    lengths: t.Sequence[int],
    *,
    epoch_length_s: int,
    max_gap_days: int,
    step_size: int | None = None,
    filesystem=None,
    byte_budget: int | None = None,
    force_full_read: bool = False,
) -> pd.DataFrame:
    """How many units a root holds at each unit length *L*, from its coverage table alone.

    The question to ask before writing a task spec: units lie on a
    coverage block's **complete calendar days** (``units.unit_grid``), so a
    deployment of about two days that starts mid-morning holds one unit of one
    day and none of two, and a 7-day unit fits no session shorter than 7
    complete days. The clip depends on the resolution: a day counts as complete
    from its own epochs, so the same sessions can place slightly more units at
    3600 s than at 60 s. Reads the coverage table once (priced), no label and no
    epoch; :func:`check_root`, which reads no coverage row, stays free.

    **Counted shard by shard**, so memory holds one shard's people at a time
    (``canonical.cohort_participants`` lists them; a single-file table is one
    shard). The sums are exact: the store's index puts each person in one shard,
    and every unit, person and session lies within one person's coverage rows.

    Parameters
    ----------
    root : Path or str
    lengths : sequence of int
        The unit lengths *L* to try, in whole days.
    epoch_length_s : int
        The resolution whose coverage table places the grid.
    max_gap_days : int
        The gap budget. Required: it decides which units exist.
    step_size : int, optional
        Days between unit starts. ``None`` uses *L* (non-overlapping units), so
        ``n_units`` counts disjoint units.
    filesystem, byte_budget, force_full_read
        As for every priced read.

    Returns
    -------
    pandas.DataFrame
        :data:`UNITS_PER_LENGTH_COLUMNS`, one row per *L*: the units placed, the
        people and sessions holding at least one (``n_sessions`` counts only
        rows with a recorded session), and whether the circadian feature
        families can apply at that length (*L* at least
        ``classical.DEFAULT_MIN_VALID_DAYS_PER_WINDOW``). Counts are exact.

    Raises
    ------
    NotSupported
        As :func:`read_coverage`.
    ValueError
        A length or step below 1, or over the byte budget.
    """
    from riseup.preprocessing.windowing import classical

    if any(int(length) < 1 for length in lengths) or (step_size is not None and int(step_size) < 1):
        raise ValueError(f"unit lengths and the step are whole days >= 1, got {list(lengths)} and {step_size}")
    _check_coverage(root, epoch_length_s, filesystem=filesystem, byte_budget=byte_budget,
                    force_full_read=force_full_read,
                    hint="the unit count reads every shard of the coverage table; raise the budget for it")
    regime = canonical.dataset_deployment_regime(root, filesystem=filesystem)
    unit_specs = [
        task_spec.UnitSpec(epoch_length_s=int(epoch_length_s), length=int(length),
                           step_size=int(length) if step_size is None else int(step_size),
                           max_gap_days=int(max_gap_days), anchor=task_spec.UNIT_ANCHORS[0])  # the one built
        for length in lengths
    ]
    counts = [{"n_units": 0, "n_participants": 0, "n_sessions": 0} for _ in unit_specs]
    cohort = canonical.cohort_participants(root, "coverage", epoch_length_s=epoch_length_s, filesystem=filesystem)
    shards = cohort.groupby("shard_idx", sort=True)[schema.PARTICIPANT_ID_COLUMN]
    for _, members in tqdm(shards, total=shards.ngroups, desc="Counting units, shard by shard", leave=False):
        coverage = canonical.read_canonical_tables(
            root, tables=["coverage"], epoch_length_s=epoch_length_s, participant_ids=list(members),
            require_complete=True, filesystem=filesystem, progress=False,
        )["coverage"]
        for unit, total in zip(unit_specs, counts):
            grid = task_units.unit_grid(coverage, unit, deployment_regime=regime)
            sessions = grid.dropna(subset=[schema.SESSION_COLUMN])
            total["n_units"] += int(len(grid))
            total["n_participants"] += int(grid[schema.PARTICIPANT_ID_COLUMN].nunique())
            total["n_sessions"] += int(
                sessions[[schema.PARTICIPANT_ID_COLUMN, schema.SESSION_COLUMN]].drop_duplicates().shape[0])
    rows = [
        {"epoch_length_s": int(epoch_length_s), "length": unit.length, "step_size": unit.step_size, **total,
         "circadian_applicable": unit.length >= classical.DEFAULT_MIN_VALID_DAYS_PER_WINDOW}
        for unit, total in zip(unit_specs, counts)
    ]
    return pd.DataFrame(rows, columns=list(UNITS_PER_LENGTH_COLUMNS))
