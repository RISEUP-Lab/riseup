"""What a recorded experiment's evidence holds, read back for a reader: its scored rows, its clusters, its kept
models' records and their explanations.

The Results tab draws, per
rung, a ROC curve and a calibration plot (or predicted against observed values) from the
rows ``analysis`` scored, a clustering's clusters and their overlap with any label file,
and each rung's kept model's record of purpose and explanations. None of the rows is in
the experiment record under ``analysis/<analysis_id>/``, which holds aggregates only
(``analysis.io.results``: it is the one candidate for leaving a governed platform); the
scored rows are individual-level and are not written anywhere. So they are **rebuilt**
here, from what the run tree already holds, by the pipeline's own functions:

- the spec as it ran (the record's ``spec``) is loaded and planned again
  (:func:`riseup.experiments.load`, :func:`riseup.experiments.prepare`), and the plan's
  units must be the units the record was scored on (``units_hash``) -- a root changed
  since (a label file rewritten, a split re-frozen) is refused, never drawn;
- each rung's scoring rounds (``record["runs"]``: the refit under ``single_split``,
  each outer round's under ``nested_cv``, the one round of a ``descriptive``
  experiment; the final round scores nothing) give their ``predictions.parquet``,
  joined to the units they predicted by ``models.experiment.scored_rows_for_round``
  (a clustering rung's at its key level, as the pipeline joins them) and reduced to
  the task's scoring level by the aggregation the experiment used
  (``pipeline._row_reducer``), the unmatched reading only.

Nothing is written, nothing is fitted, and no torch is run: a rung's predictions are
read as they were saved. A permutation control's rows are not rebuilt (its targets were
permuted per draw); its reading is in the record.

**A clustering** (:func:`clusters`) is read on the same side: the people the models never
saw (``task_evaluate``, or each held-out part), or everyone under ``descriptive``. Its
assignments are read against any state label file on the root by :func:`overlap_with`
(``analysis.clustering.grouping_readings``, refitting
nothing), its models' own label-free criteria from the record (:func:`clustering_criteria`).

**Cluster comparisons** (``analysis/cc-<h16>/``, written by ``riseup.run.compare_clusters``): a finished
clustering's clusters read against a label file chosen afterwards, under that file's own answer to how its people
were chosen (``riseup.experiments.cluster_comparisons``). :func:`cluster_comparisons` lists those of one
clustering, each with whether its label file has changed since.

**Explanations** are flat runs ``runs/explain-<h16>/``:
:func:`explanations` lists them from their manifests (which kept model, what is
explained and on whom, in sample or not, a rung's own or its permutation control's),
:func:`explanation` reads one back, gated (its three tables, its score, its checks and
the round that read each person), and :func:`explain_methods` says which methods apply
to a kept model (``models.explain.explanations.methods_for``). A run written under another
contract than ``models.explain.explanations.CONTRACT`` (none, an earlier or a later one) is
listed as made by another version, and its tables are never read
(:class:`EarlierExplanation`); one on the present contract passes its manifest's gate
(``models.explain.tables.assert_manifest``) before anything of it is read.

**Kept models and their applications**:
:func:`kept_models` lists every kept model on the root as ``riseup.run.apply --kept``
names it (``<analysis_id>/<rung>``), :func:`applications` every application
(``runs/apply-<h16>/``), and :func:`application_frames` reads one back;
:func:`read_application`, public as ``riseup.experiments.read_application``, adds its
scores as the Results tab states them (``experiments.results.application_scores``);
:func:`score_written_application` states them for an application still in memory, which is
what ``riseup.run.apply`` prints, nothing read back. An
application writes predictions and, with labels, scored rows, but no metrics, so its
metrics are computed here by ``analysis``'s own evaluation, over the people the
rule allows: on the cohort the model was kept on,
only the people its experiment held out for evaluation (a ``single_split`` model's
``task_evaluate``; nobody for ``nested_cv``'s final round, whose performance is
estimated by the experiment's own outer rounds); on another cohort, everyone labelled,
named an external check.
"""

from __future__ import annotations

import dataclasses
import io
import typing as t

import pandas as pd

from riseup.models import apply as apply_mod
from riseup.preprocessing.io import paths

__all__ = [
    "ABOUT_COLUMNS",
    "APPLICATION_COLUMNS",
    "CRITERIA_COLUMNS",
    "Clusters",
    "EarlierExplanation",
    "EXTERNAL_CHECK",
    "HELD_OUT",
    "KEPT_MODEL_COLUMNS",
    "LABEL_FILE_STATES",
    "Explanation",
    "ExplanationRun",
    "FAILED_TRIAL_COLUMNS",
    "RecordMoved",
    "application_frames",
    "applications",
    "attributions_written",
    "cluster_comparisons",
    "clustering_criteria",
    "clusters",
    "explain_methods",
    "explain_subsets",
    "explanation",
    "explanations",
    "failed_trials",
    "grouping_order",
    "in_sample_mark",
    "is_clustering",
    "is_novelty",
    "kept_models",
    "kept_records",
    "overlap_with",
    "read_application",
    "ApplicationScores",
    "score_written_application",
    "scored_rows",
    "scoring_round_ids",
    "spec_of_record",
]


class RecordMoved(ValueError):
    """The root no longer holds what an experiment was scored on, so its rows cannot be rebuilt."""


#: The task fields whose ``null`` is a statement, kept when a spec is read back from its record: a clustering
#: task with no labelling, or with no split.
_NULLABLE_TASK_FIELDS: tuple[str, ...] = ("labelling", "split")


def spec_of_record(record: t.Mapping[str, t.Any]) -> dict[str, t.Any]:
    """The experiment spec as it ran, from its record, in the form ``load_experiment`` reads (the task inline).

    The record holds the task's content (``task_spec``, ``TaskSpec.to_dict``)
    and, beside it, the preset it named and, for a covariates rung, the task's
    declarations (``task_declarations``), which ``to_dict`` leaves out; they are
    put back so the spec loads as it ran. A rung's search is recorded
    normalised, a form a search file may not take, so it is written back
    (``models.search.as_written``). What the spec said outside every identity
    and the record keeps beside it (``spec_source``: a clustering's
    ``groupings``, the ``description``) is put back too, so a spec opened from
    its record (the Models tab's "Start a new experiment from this one") reads
    the groupings it read. **Pure.**
    """
    from riseup.models import search

    raw = {k: v for k, v in dict(record["spec"]).items() if k not in ("task_spec", "task_declarations")}
    source = record.get("spec_source") or {}
    # What the spec said outside every identity, recorded beside it: a clustering's groupings, the description.
    if source.get("groupings"):
        raw["groupings"] = list(source["groupings"])
    if source.get("description") and "description" not in raw:
        raw = {"description": source["description"], **raw}
    raw["rungs"] = {name: ({**rung, "search": search.as_written(rung["search"])}
                           if isinstance((rung.get("search") or {}).get("space"), list) else rung)
                    for name, rung in dict(raw.get("rungs") or {}).items()}
    if raw.get("selection", ...) is None:
        # A descriptive experiment chooses nothing: its record holds selection null, a field its loader refuses.
        raw.pop("selection")
    task = {k: v for k, v in dict(record["spec"]["task_spec"]).items()
            if v is not None or k in _NULLABLE_TASK_FIELDS}
    task["task"] = (record.get("spec_source") or {}).get("task_preset")
    if task.get("target_kind") == "value":
        for field in ("classes", "report_groups", "matched"):
            task.pop(field, None)
    declarations = record["spec"].get("task_declarations")
    if declarations:
        if declarations.get("defined_by") is not None:
            task["defined_by"] = list(declarations["defined_by"])
        groups = task.get("report_groups") or {}
        for name, defined_by in (declarations.get("report_groups") or {}).items():
            if name in groups and defined_by is not None:
                groups[name] = {"states": list(groups[name]), "defined_by": list(defined_by)}
    raw["task"] = task
    return raw


@dataclasses.dataclass(frozen=True)
class _Rebuilt:
    """A recorded experiment planned again on the root: its record, spec, plan, and units (occasions joined)."""

    record: dict
    spec: t.Any
    plan: t.Any
    units: pd.DataFrame


def _rebuild(root: paths.StorePath, analysis_id: str, *, filesystem=None, byte_budget: int | None = None,
             force_full_read: bool = False) -> _Rebuilt:
    """The record read, its spec loaded and planned again, its units checked against the record's (module docstring)."""
    from riseup import experiments
    from riseup.analysis.io import results
    from riseup.experiments import specs
    from riseup.models.tasks import units as task_units

    from riseup.models.tabular import models as table_models

    record = results.read_record(root, analysis_id, filesystem=filesystem)
    raw = spec_of_record(record)
    specs._load_torch_if_needed(raw)
    with table_models.as_recorded():  # read as it was recorded: a refusal listed since strands no record's rows
        spec = experiments.load(raw)
        plan = experiments.prepare(root, spec, filesystem=filesystem, byte_budget=byte_budget,
                                   force_full_read=force_full_read, recorded=True)
    if plan.task_units.units_hash != record["units"].get("units_hash"):
        raise RecordMoved(
            f"experiment {analysis_id} was scored on other units than this root now gives (its label file, split or "
            "tables changed since): its rows cannot be rebuilt. Run it again to score it on the root as it is")
    units = plan.task_units.units.reset_index(drop=True)
    if plan.task_units.occasions is not None:
        units = task_units.with_occasions(units, plan.task_units.occasions)
    return _Rebuilt(record=record, spec=spec, plan=plan, units=units)


def _scores(entry: t.Mapping[str, t.Any]) -> bool:
    """Whether a ``record["runs"]`` entry is a scoring round read here: complete or fitted, and not the final
    round (which scores nothing)."""
    from riseup.models import experiment as ex

    return str(entry.get("outer")) != ex.FINAL_ROUND and entry.get("state") in ("complete", "fitted")


def scoring_round_ids(record: t.Mapping[str, t.Any]) -> list[str]:
    """The rounds whose predictions :func:`clusters` and :func:`scored_rows` read by default: every rung's scoring
    rounds (the refit under ``single_split``, each outer round under ``nested_cv``, the descriptive round), a
    permutation control's left out. **Pure**; what a caller prices before the read."""
    controls = _controls(record)
    return [str(entry["run_id"]) for rung, entries in (record.get("runs") or {}).items()
            if str(rung).split("@", 1)[0] not in controls for entry in entries or [] if _scores(entry)]


def _held_out_rows(rebuilt: _Rebuilt, rungs: t.Sequence[str] | None, *, filesystem=None) -> pd.DataFrame:
    """The scored rows of each rung's scoring rounds on their held-out side, reduced (module docstring)."""
    from riseup.experiments import pipeline
    from riseup.models import experiment as ex
    from riseup.models import schema
    from riseup.models.io import runs
    from riseup.models.tasks import units as task_units

    record, spec, units = rebuilt.record, rebuilt.spec, rebuilt.units
    root = rebuilt.plan.root
    if spec.protocol == "apply":
        return _applied_rows(rebuilt, rungs, filesystem=filesystem)
    by_name = {rung.name: rung for rung in spec.rungs}
    wanted = [name for name, rung in by_name.items() if rung.permute_targets is None] if rungs is None else list(rungs)
    reduce = pipeline._row_reducer(spec.unit_aggregation, spec.task.level, spec.task.target_kind,
                                   threshold=_vote_cut(spec))
    parts = []
    for name in wanted:
        rung = by_name[name]
        for entry in record["runs"].get(name) or []:
            if not _scores(entry):
                continue
            run_id = entry["run_id"]
            subsets = entry.get("subsets")
            describes = bool((entry.get("rounds") or {}).get("describe"))
            if describes:  # descriptive: one round fitted on and assigning every unit
                mask, fold, subset = pd.Series(True, index=units.index).to_numpy(), {"fold": 0}, ex.DESCRIPTIVE_SUBSET
            elif subsets:
                mask = (units[task_units.TASK_SET_COLUMN] == subsets["evaluate"]).to_numpy(dtype=bool)
                fold, subset = {"fold": 0}, subsets["evaluate"]
            else:
                mask = (units["outer_fold"] == entry["evaluate_part"]).to_numpy(dtype=bool)
                fold, subset = {}, pd.NA
            manifest = runs.read_manifest(runs.run_dir(root, run_id), filesystem=filesystem) or {}
            predictions = runs.read_predictions(root, run_id, filesystem=filesystem)
            rows, _ = ex.scored_rows_for_round(
                predictions, rung=name, output_kind=ex._output_kind(manifest), outputs=manifest.get("outputs"),
                unmatched_units=units.loc[mask], matched_units=None, level=rung.level,
                block_aggregation=spec.block_aggregation, target_kind=spec.task.target_kind,
                task_level=spec.task.level, task_kind=spec.task.kind, **fold)
            reduced = reduce(rows)
            reduced["task_set"] = pd.array([subset] * len(reduced), dtype="string")
            parts.append(reduced)
    columns = [*schema.scored_row_columns(spec.task.target_kind), "task_set"]
    if not parts:
        return pd.DataFrame(columns=columns)
    return pd.concat(parts, ignore_index=True)[columns]


def _vote_cut(spec) -> float | None:
    """The cut-off a vote experiment's windows are compared with: its fixed threshold policy's value (the only
    policy ``experiments.pipeline.check_scoring`` lets a vote take); ``None`` under any other aggregation, and for a
    novelty experiment, which has none."""
    from riseup.analysis import aggregate, thresholds

    if spec.unit_aggregation is None or not aggregate.get_aggregator(spec.unit_aggregation).needs_threshold:
        return None
    return thresholds.parse_policy(spec.metrics.get("threshold_policy")).value


def _applied_rows(rebuilt: _Rebuilt, rungs: t.Sequence[str] | None, *, filesystem=None) -> pd.DataFrame:
    """An ``apply`` experiment's scored rows: each rung's application's, over the people the rung is scored on
    (:func:`_whom`, the rule the experiment handed its rows on by), reduced as the experiment reduced them. A rung
    scored over nobody has none. No part and no task set: an application reads no split."""
    from riseup.experiments import pipeline
    from riseup.models import schema
    from riseup.models.io import runs

    record, spec, root = rebuilt.record, rebuilt.spec, rebuilt.plan.root
    kind = spec.task.target_kind
    reduce = pipeline._row_reducer(spec.unit_aggregation, spec.task.level, kind)
    parts = []
    for name in (list(record["runs"]) if rungs is None else list(rungs)):
        for entry in record["runs"].get(name) or []:
            run_id = entry["run_id"]
            manifest = runs.read_manifest(runs.run_dir(root, run_id), filesystem=filesystem) or {}
            whom = _whom(root, manifest, _labelled_ids(root, run_id, manifest, filesystem=filesystem),
                         filesystem=filesystem)
            if whom.scoring is None:
                continue
            rows = runs.read_scored_rows(root, run_id, level=spec.task.level, filesystem=filesystem,
                                         target_kind=kind, task_kind=spec.task.kind)
            if whom.people is not None:
                rows = rows.loc[rows["participant_id"].astype(str).isin(whom.people).to_numpy(dtype=bool)]
            reduced = reduce(rows.reset_index(drop=True).assign(rung=name).astype(schema.scored_row_dtypes(kind)))
            reduced["task_set"] = pd.array([pd.NA] * len(reduced), dtype="string")
            parts.append(reduced)
    columns = [*schema.scored_row_columns(kind), "task_set"]
    if not parts:
        return pd.DataFrame(columns=columns)
    return pd.concat(parts, ignore_index=True)[columns]


def scored_rows(
    root: paths.StorePath,
    analysis_id: str,
    *,
    rungs: t.Sequence[str] | None = None,
    filesystem=None,
    byte_budget: int | None = None,
    force_full_read: bool = False,
) -> pd.DataFrame:
    """A recorded experiment's scored rows on its held-out people, rebuilt from its rounds (module docstring).

    Parameters
    ----------
    root : Path or str
        The dataset root the experiment was recorded on.
    analysis_id : str
        The experiment (``ex-<16 hex>``).
    rungs : sequence of str, optional
        The rungs (as the record names them, ``<rung>@seed<k>`` for a seed);
        every rung but a permutation control's by default.
    filesystem, byte_budget, force_full_read
        As for every priced read; planning reads the units' sources again
        (``force_full_read`` lifts the budget there, as for an experiment).

    Returns
    -------
    pandas.DataFrame
        ``models.schema.scored_row_columns`` of the task's target kind, one row
        per scoring key and output (the reduced form ``analysis`` scored; under
        a majority vote, the share of the key's windows at or above the
        experiment's cut-off), the unmatched reading, with ``task_set``: the subset scored under
        ``single_split`` (``task_evaluate``), ``descriptive`` under
        ``descriptive`` (everyone, fitted and read on the same people), null
        under ``nested_cv``, whose rows are each outer round's evaluate part,
        pooled.

    Raises
    ------
    FileNotFoundError
        No such record.
    RecordMoved
        The root's units are no longer those the record was scored on.
    ValueError
        The spec or the plan refused (the loader's or the planner's message).
    """
    rebuilt = _rebuild(root, analysis_id, filesystem=filesystem, byte_budget=byte_budget,
                       force_full_read=force_full_read)
    return _held_out_rows(rebuilt, rungs, filesystem=filesystem)


def kept_records(root: paths.StorePath, analysis_id: str, *, filesystem=None) -> dict[str, dict]:
    """Each rung's kept model's record of purpose (``kept.json``, ``models.kept``), by rung, as the record names them.

    Its ``decision_rule`` is the experiment ``analysis_id``'s own (the
    record's kept entry, else ``models.kept.decision_rule``): a round kept by
    two experiments under two rules gives each its own. A rung whose kept
    round holds no record (it kept nothing: a control, a final round that
    failed) is left out.
    """
    from riseup.analysis.io import results
    from riseup.models import kept
    from riseup.models.io import runs

    record = results.read_record(root, analysis_id, filesystem=filesystem)
    out = {}
    for rung, entry in (record.get("kept") or {}).items():
        directory = runs.run_dir(root, entry["round"])
        held = kept.read_kept(directory, filesystem=filesystem)
        if held is not None:
            # A round kept by several experiments holds the first one's rule at its top and the others' beside it:
            # the rule shown is this experiment's own, as its record keeps it (else kept.json's entry for it).
            own = entry.get("decision_rule")
            rule = dict(own) if own is not None else kept.decision_rule(held, analysis_id)
            out[rung] = {**held, "decision_rule": rule}
    return out


# --- a clustering, read on its held-out side ------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Clusters:
    """A recorded clustering experiment's assignments on its held-out side, and what a grouping is read with.

    Attributes
    ----------
    analysis_id : str
    rows : pandas.DataFrame
        The scored rows of every rung but a permutation control (each key's
        ``assignment`` and ``cluster_<j>`` scores), as :func:`scored_rows`
        returns them.
    units : pandas.DataFrame
        The experiment's units, as it was planned: what a label file is placed
        on (``participant_id``, ``session_id``, ``window_start``,
        ``window_end``, and ``occasion_id`` where the task reads occasions).
    level : str
        The task's level: whose assignment one key is.
    representative : object
        The task's ``representative`` field as its spec holds it.
    target_kind : str
        ``classes`` (a labelled clustering) or ``none``.
    labelling : str or None
        The task's own labelling (``None``: clustered without one).
    groupings : tuple of str
        What the record read its clusters against: the task's labelling first,
        then the groupings its spec names.
    protocol : str
    scored_on : str or None
        The held-out side: ``task_evaluate``, ``descriptive``, or ``None``
        (each held-out part under ``nested_cv``).
    bootstrap_n, seed : int
        The experiment's people-resampling draws and their seed.
    validated : bool
        ``False`` where the task has no labelling: nothing checks its clusters
        (the record's ``clustering.validated``).
    descriptive : str or None
        The record's descriptive mark, or ``None``.
    """

    analysis_id: str
    rows: pd.DataFrame
    units: pd.DataFrame
    level: str
    representative: t.Any
    target_kind: str
    labelling: str | None
    groupings: tuple[str, ...]
    protocol: str
    scored_on: str | None
    bootstrap_n: int
    seed: int
    validated: bool
    descriptive: str | None


#: The units' columns :class:`Clusters` keeps: what ``models.tasks.units.unit_states`` reads, and every scoring key.
_UNIT_COLUMNS: tuple[str, ...] = ("participant_id", "session_id", "occasion_id", "window_start", "window_end")


def is_clustering(record: t.Mapping[str, t.Any]) -> bool:
    """Whether an experiment record is a clustering one: its task kind (the record's ``units``) is
    ``models.schema.CLUSTERING``. **Pure.**"""
    from riseup.models import schema

    return (record.get("units") or {}).get("task_kind") == schema.CLUSTERING


def is_novelty(record: t.Mapping[str, t.Any]) -> bool:
    """Whether an experiment record is an online novelty detection one: its task kind (the record's ``units``) is
    ``models.schema.NOVELTY``, so its ``overall_choice`` is one rung across detectors, shown labelled
    (``models.novelty.experiment.ACROSS_DETECTORS``). **Pure.**"""
    from riseup.models import schema

    return (record.get("units") or {}).get("task_kind") == schema.NOVELTY


def clusters(root: paths.StorePath, analysis_id: str, *, filesystem=None, byte_budget: int | None = None,
             force_full_read: bool = False) -> Clusters:
    """A recorded clustering experiment's assignments on its held-out side (module docstring), rebuilt.

    Planning it again prices the units' sources against ``byte_budget``;
    ``force_full_read`` lifts that, as for an experiment.

    Raises
    ------
    FileNotFoundError
        No such record.
    ValueError
        The experiment is not a clustering one, or its spec or plan refused.
    RecordMoved
        The root's units are no longer those the record was scored on.
    """
    from riseup.analysis.io import results

    record = results.read_record(root, analysis_id, filesystem=filesystem)
    if not is_clustering(record):
        raise ValueError(f"experiment {analysis_id} is not a clustering one (its task kind is "
                         f"{(record.get('units') or {}).get('task_kind')!r})")
    rebuilt = _rebuild(root, analysis_id, filesystem=filesystem, byte_budget=byte_budget,
                       force_full_read=force_full_read)
    rows = _held_out_rows(rebuilt, None, filesystem=filesystem)
    spec, task = rebuilt.spec, rebuilt.spec.task
    sides = rows["task_set"].dropna().unique().tolist()
    info = record.get("clustering") or {}
    units = rebuilt.units[[c for c in _UNIT_COLUMNS if c in rebuilt.units.columns]].copy()
    return Clusters(
        analysis_id=analysis_id, rows=rows, units=units, level=task.level, representative=task.representative,
        target_kind=task.target_kind, labelling=task.labelling if task.labelled else None,
        groupings=tuple(record.get("groupings") or ()), protocol=spec.protocol,
        scored_on=str(sides[0]) if sides else None, bootstrap_n=int(spec.bootstrap["n"]),
        seed=int(spec.bootstrap["seed"]), validated=info.get("validated", True) is not False,
        descriptive=info.get("descriptive"))


def overlap_with(
    root: paths.StorePath,
    found: Clusters,
    labelling: str,
    *,
    bootstrap_n: int | None = None,
    filesystem=None,
    byte_budget: int | None = None,
):
    """Every rung's clusters (``found``) read against one state label file on the root, refitting nothing.

    The label file is placed on the experiment's units as a grouping
    (``pipeline.grouping_frame``), and ``analysis.clustering.grouping_readings``
    reads it against each rung's assignments, with the experiment's
    people-resampling interval (``bootstrap_n`` draws by default, its seed): a
    grouping the record named (its labelling, or one of its ``groupings``)
    reads exactly as its results table holds it, under the task's own answer
    to how its people were chosen.

    A label file the record does not name says nothing of how *its* people
    were chosen, so it is read with no representative
    sample: no AMI or ARI, the contingency table, the mix and the case-control
    readings as ``analysis.clustering.overlap`` gives them, each reading's
    note ``analysis.clustering.UNNAMED_GROUPING``. Its AMI and ARI come from a
    cluster comparison (:func:`cluster_comparisons`), which asks.

    Returns
    -------
    riseup.analysis.clustering.GroupingReading

    Raises
    ------
    FileNotFoundError
        No label file of that name.
    ValueError
        A value label file: a grouping is a partition into states.
    """
    from riseup.analysis import clustering
    from riseup.experiments import pipeline

    states = pipeline.grouping_frame(root, labelling, found.units, level=found.level, filesystem=filesystem,
                                     byte_budget=byte_budget)
    rows = found.rows.drop(columns=["task_set"])
    named = labelling in found.groupings or labelling == found.labelling
    reading = clustering.grouping_readings(
        rows, states, labelling=labelling, level=found.level,
        representative=found.representative if named else None, target_kind=found.target_kind,
        bootstrap_n=found.bootstrap_n if bootstrap_n is None else int(bootstrap_n), seed=found.seed)
    if named:
        return reading
    return dataclasses.replace(reading, overlaps={
        key: dataclasses.replace(found_overlap, note=clustering.UNNAMED_GROUPING)
        for key, found_overlap in reading.overlaps.items()})


#: What a cluster comparison's label file is now, beside the version it was compared at (:func:`cluster_comparisons`):
#: the same (``current``), rewritten since (``changed``: its version today differs), or gone (``missing``).
LABEL_FILE_STATES: tuple[str, ...] = ("current", "changed", "missing")


def _label_file(root: paths.StorePath, name: str, version: str, *, filesystem=None) -> str:
    """A compared label file's state today (:data:`LABEL_FILE_STATES`): its catalogue entry's
    ``label_source_version`` where the root has a catalogue (no entry: ``missing``), else the file's own as read."""
    from riseup.preprocessing.outcomes import labels

    catalogue = labels.read_catalogue(root, filesystem=filesystem)
    if catalogue is not None:
        entry = labels.catalogue_entry(catalogue, name)
        today = None if entry is None else entry.get("label_source_version")
    else:
        try:
            today = labels.read_labelling(root, name, filesystem=filesystem).label_source_version
        except FileNotFoundError:
            today = None
    if today is None:
        return "missing"
    return "current" if today == version else "changed"


def cluster_comparisons(root: paths.StorePath, analysis_id: str, *, filesystem=None) -> list[dict]:
    """Every cluster comparison of one clustering experiment, newest first.

    Each is its record as written (``analysis.io.results.read_cluster_comparison``, gated: the keys of
    ``CLUSTER_COMPARISON_FIELDS``) with two keys added: ``label_file``, one of :data:`LABEL_FILE_STATES` (the
    compared label file's ``label_source_version`` today, in the root's catalogue, or read from the file where the
    root has none), and ``stale``, ``True`` where it is not ``current``: the label file has changed since, or is
    gone. Newest first by ``created``, ties by id. A comparison whose experiment record is gone (an orphan) is never
    listed; nothing chooses by any of them. An empty list where there are none.

    A record that cannot be read (its JSON broken, or off its contract) is left out with a warning naming it, so the
    others still list: where it still names this clustering, or names none that can be read.
    """
    import warnings

    from riseup.analysis.io import results

    if not results.experiment_exists(root, analysis_id, filesystem=filesystem):
        return []
    found = []
    for comparison_id in results.list_cluster_comparisons(root, filesystem=filesystem):
        try:
            record = results.read_cluster_comparison(root, comparison_id, filesystem=filesystem)
        except (ValueError, OSError) as error:  # a broken JSON file and a record off its gate are ValueErrors
            if results.cluster_comparison_names(root, comparison_id, filesystem=filesystem) in (None, analysis_id):
                warnings.warn(f"cluster comparison {comparison_id} cannot be read and is left out of the list: "
                              f"{error}", stacklevel=2)
            continue
        if record["analysis_id"] != analysis_id:
            continue
        state = _label_file(root, record["labelling"], record["label_source_version"], filesystem=filesystem)
        found.append({**record, "label_file": state, "stale": state != "current"})
    found.sort(key=lambda r: r["comparison_id"])
    return sorted(found, key=lambda r: r["created"], reverse=True)


#: :func:`clustering_criteria`' columns: one row per rung, scored side, fold and criterion.
CRITERIA_COLUMNS: list[str] = ["rung", "task_set", "fold", "criterion", "value"]

#: :func:`failed_trials`' columns: the rung and its round as the trials table names them (``outer_round`` a string,
#: ``"final"`` the final round), the trial, and why it could not be scored or fitted, the search record's own words.
FAILED_TRIAL_COLUMNS: list[str] = ["rung", "outer_round", "trial", "reason"]


def failed_trials(root: paths.StorePath, record: t.Mapping[str, t.Any], *, filesystem=None) -> pd.DataFrame:
    """Every trial of an experiment's searches that failed, with its reason: each round's search record (the
    record's ``runs`` entries name it, ``search``), its visits whose ``status`` is ``"failed"``.

    The trials table (``analysis.leaderboard.trials_table``) keeps a failed trial's rows without a value or a reason;
    the Results tab says why beside them. A search record the root no longer holds gives none.

    Returns
    -------
    pandas.DataFrame
        :data:`FAILED_TRIAL_COLUMNS`.
    """
    from riseup.models.io import runs

    rows = []
    for rung, entries in (record.get("runs") or {}).items():
        for entry in entries or []:
            if not entry.get("search"):
                continue
            try:
                search = runs.read_search(runs.search_path(root, entry["search"]), filesystem=filesystem)
            except FileNotFoundError:
                continue
            for visit in search.get("visits") or []:
                if visit.get("status") == "failed":
                    rows.append({"rung": str(rung), "outer_round": str(search.get("outer_round", entry.get("outer"))),
                                 "trial": int(visit["trial"]), "reason": str(visit.get("reason") or "")})
    return pd.DataFrame(rows, columns=FAILED_TRIAL_COLUMNS).astype(
        {"rung": "string", "outer_round": "string", "trial": "int64", "reason": "string"})


def _controls(record: t.Mapping[str, t.Any]) -> set[str]:
    """The rungs of a record that are permutation controls (a rung with ``permute_targets``)."""
    rungs = (record.get("spec") or {}).get("rungs") or {}
    return {name for name, body in rungs.items() if isinstance(body, dict) and body.get("permute_targets")}


def clustering_criteria(record: t.Mapping[str, t.Any]) -> pd.DataFrame:
    """A clustering experiment's label-free criteria, each its fitted model's own, from the record. **Pure.**

    The silhouette, the Davies-Bouldin and Calinski-Harabasz indices and, for
    a mixture, the mean log-likelihood: what each scoring round's model
    reported on the keys it scored (the record's ``clustering.rounds``),
    never recomputed. A floor reads no column and
    reports none; a permutation control is left out (its fit is the same
    label-blind fit as its rung's).

    Returns
    -------
    pandas.DataFrame
        :data:`CRITERIA_COLUMNS`.
    """
    controls = _controls(record)
    rows = []
    for entry in (record.get("clustering") or {}).get("rounds") or []:
        rung = str(entry.get("rung"))
        if rung.split("@", 1)[0] in controls:
            continue
        for criterion, value in sorted((entry.get("reported") or {}).items()):
            if value is None:
                continue
            rows.append({"rung": rung, "task_set": entry.get("task_set"), "fold": int(entry.get("fold") or 0),
                         "criterion": str(criterion), "value": float(value)})
    return pd.DataFrame(rows, columns=CRITERIA_COLUMNS).astype(
        {"rung": "string", "task_set": "string", "fold": "int64", "criterion": "string", "value": "float64"})


def grouping_order(record: t.Mapping[str, t.Any], available: t.Sequence[str]) -> list[str]:
    """The label files a clustering is offered against, in order: the record's own groupings first. **Pure.**

    The task's labelling and the groupings its spec names (the record's
    ``groupings``) come first, in that order, those still on the root; then
    every other label file of ``available``, sorted. Nothing is preferred by
    its name.
    """
    named = [g for g in (record.get("groupings") or []) if g in available]
    return [*named, *sorted(g for g in available if g not in named)]


# --- explanations of a kept model -----------------------------------------------------------------------

def explain_subsets() -> tuple[str, ...]:
    """The people an explanation may be asked on (``riseup.run.explain --subset``), in the order a page offers
    them: ``models.explain.explanations.SUBSETS``, the gate's own list."""
    from riseup.models.explain import explanations as explanations_mod

    return explanations_mod.SUBSETS


def in_sample_mark() -> str:
    """The mark every in-sample explanation and its figures carry (``models.explain.explanations.IN_SAMPLE``)."""
    from riseup.models.explain import explanations as explanations_mod

    return explanations_mod.IN_SAMPLE


class EarlierExplanation(FileNotFoundError):
    """An explanation run written by another version of RISE UP (no ``contract`` in its manifest, or a contract other
    than ``models.explain.explanations.CONTRACT``): listed, never read, since its tables are not on the present contract.
    Explaining the model again writes a new one."""


def _present_contract() -> int:
    """The contract this version reads and writes (``models.explain.explanations.CONTRACT``)."""
    from riseup.models.explain import explanations as explanations_mod

    return explanations_mod.CONTRACT


def _on_present_contract(manifest: t.Mapping[str, t.Any]) -> bool:
    """Whether a manifest was written under the present contract: its ``contract`` is this version's, as a whole
    number. Anything else (none, an earlier or a later one) is another version's."""
    contract = manifest.get("contract")
    return isinstance(contract, int) and not isinstance(contract, bool) and contract == _present_contract()


@dataclasses.dataclass(frozen=True)
class ExplanationRun:
    """One explanation run on the root, from its manifest (``runs/explain-<h16>/manifest.json``).

    Attributes
    ----------
    run_id : str
        ``explain-<16 hex>``, also its figures' folder (``figures/explain/<run id>/``).
    status : str or None
        ``complete``, ``running``, ``stopped`` or ``failed`` (``models.io.runs.STATUSES``).
    kept, kept_id, rung, model : str or None
        The kept model explained: its reference, id, rung and model.
    subset : str or None
        On whom (``evaluate``, ``select``, ``fit``, ``all``).
    in_sample : bool
        Whether the people explained were fitted; ``mark`` is then the run's own words.
    in_sample_reason, mark : str or None
    methods : tuple of str
    n_people, n_units : int or None
    created_utc : str or None
    inputs_of : str or None
        A floor's: the kept model whose inputs it was explained against.
    explanandum : str or None
        What is explained (``models.explain.explanations.EXPLANANDA``): the models the experiment scored, each round's chosen
        model, a kept model held out, in sample, or on another root.
    control : str or None
        The permutation control explained (``<control rung>@seed<k>``), or ``None`` for the rung's own model.
    reproduced : bool or None
        Whether the models read gave the predictions their rounds scored; ``None`` where nothing was scored.
    contract : int or None
        The contract the run was written under; ``None`` where its manifest names none. A run under any contract but
        ``models.explain.explanations.CONTRACT`` is another version's: listed, never read (:attr:`earlier`), and its other
        reader-facing fields (``explanandum``, ``control``, ``reproduced``, ``sample``, ``pieces``) are left empty
        rather than read off a contract this version does not know.
    sample : dict or None
        The people local attributions read: ``{"max_people": int, "n_people": {part or "all": int}}``.
    settings : dict
        The methods' settings, as the run's identity holds them: what a control's explanation must share to be read
        beside the model's.
    pieces : tuple of dict
        The models read, one per round: ``round``, ``part``, ``n_units``, ``n_people``, and how each was checked.
    """

    run_id: str
    status: str | None
    kept: str | None
    kept_id: str | None
    rung: str | None
    model: str | None
    subset: str | None
    in_sample: bool
    in_sample_reason: str | None
    mark: str | None
    methods: tuple[str, ...]
    n_people: int | None
    n_units: int | None
    created_utc: str | None
    inputs_of: str | None
    explanandum: str | None = None
    control: str | None = None
    reproduced: bool | None = None
    contract: int | None = None
    sample: dict | None = None
    settings: dict = dataclasses.field(default_factory=dict)
    pieces: tuple[dict, ...] = ()

    @property
    def earlier(self) -> bool:
        """Whether another version of RISE UP wrote it, under any contract but the present one (none, an earlier or
        a later one): listed, never read (:class:`EarlierExplanation`)."""
        return self.contract != _present_contract()


def _explanation_run(run_id: str, manifest: t.Mapping[str, t.Any]) -> ExplanationRun:
    """One run as a listing names it. A run on the present contract passes the manifest's gate first
    (``models.explain.tables.assert_manifest``); another version's is listed by what every version writes (its
    kept model, status, people and units), its contract-bound fields left empty.

    Raises
    ------
    models.schema.SchemaError
        A manifest on the present contract off its gate.
    """
    from riseup.models.explain import tables

    source = manifest.get("source") or {}
    in_sample = bool(manifest.get("in_sample"))
    data = (manifest.get("spec") or {}).get("data") or {}

    def count(name: str) -> int | None:
        value = manifest.get(name)
        return None if value is None else int(value)

    contract = manifest.get("contract")
    contract = contract if isinstance(contract, int) and not isinstance(contract, bool) else None
    current = _on_present_contract(manifest)
    if current:
        tables.assert_manifest(manifest)
    return ExplanationRun(
        run_id=run_id, status=manifest.get("status"), kept=source.get("kept"), kept_id=source.get("kept_id"),
        rung=source.get("rung"), model=manifest.get("model"), subset=manifest.get("subset"), in_sample=in_sample,
        in_sample_reason=manifest.get("in_sample_reason"), mark=in_sample_mark() if in_sample else None,
        methods=tuple(manifest.get("methods") or ()), n_people=count("n_participants"), n_units=count("n_units"),
        created_utc=manifest.get("created_utc"), inputs_of=source.get("inputs_of"),
        explanandum=manifest["explanandum"] if current else None, control=manifest["control"] if current else None,
        reproduced=manifest["reproduced"] if current else None, contract=contract,
        sample=manifest["sample"] if current else None, settings=dict(data.get("settings") or {}),
        pieces=tuple(dict(p) for p in manifest["pieces"]) if current else ())


def explanations(root: paths.StorePath, *, kept_id: str | None = None, control: bool | None = None,
                 filesystem=None) -> list[ExplanationRun]:
    """The explanation runs on the root, newest first.

    Reads the listing of ``runs/`` and each ``explain-*`` run's manifest; a
    directory without a manifest is left out. Every status is listed (a
    running or failed one too), and a run made by another version
    (:attr:`ExplanationRun.earlier`), so a page can say what is there. A
    manifest on the present contract that fails its gate
    (``models.explain.tables.assert_manifest``) is left out with a warning
    naming it and why, so the others still list.

    A manifest still ``running`` whose process is gone (its marker stale, or
    none: the process was killed, ran out of memory or its machine stopped;
    ``models.io.runs.run_state`` says ``resumable``) is listed ``failed``:
    nothing is writing it, and explaining it again with the same choices
    continues it. Its manifest is left as it is. A marker written on another
    machine cannot be checked from here, and its run stays ``running``.

    Parameters
    ----------
    kept_id : str, optional
        Those of one kept model alone.
    control : bool, optional
        ``False``: the rung's own model's explanations; ``True``: its permutation control's (``--control``);
        ``None``: both.
    """
    import warnings

    from riseup.models import schema as models_schema
    from riseup.models.io import runs

    found = []
    for run_id in runs.list_runs(root, filesystem=filesystem):
        if not run_id.startswith("explain-"):
            continue
        directory = runs.run_dir(root, run_id)
        manifest = runs.read_manifest(directory, filesystem=filesystem)
        if manifest is None:
            continue
        status = _listed_status(manifest, directory, filesystem=filesystem)
        if status != manifest.get("status"):
            manifest = {**manifest, "status": status}
        try:
            run = _explanation_run(run_id, manifest)
        except models_schema.SchemaError as error:
            warnings.warn(f"explanation {run_id} cannot be read and is left out of the list: {error}", stacklevel=2)
            continue
        if kept_id is not None and run.kept_id != kept_id:
            continue
        if control is not None and bool(run.control) != control:
            continue
        found.append(run)
    return sorted(found, key=lambda r: (r.created_utc or "", r.run_id), reverse=True)


def _listed_status(manifest: t.Mapping[str, t.Any], directory: paths.StorePath, *, filesystem) -> str | None:
    """An explanation run's status as it is listed and read: its manifest's, but ``failed`` for one still ``running``
    whose process is gone (``models.io.runs.run_state`` says ``resumable``): nothing is writing it. The one rule
    :func:`explanations` lists a run by and :func:`explanation` refuses one by."""
    from riseup.models.io import runs

    status = manifest.get("status")
    if status == "running" and runs.run_state(directory, filesystem=filesystem) == "resumable":
        return "failed"
    return status


@dataclasses.dataclass(frozen=True)
class Explanation:
    """One complete explanation read back: its run, its tables (gated), its score on those people and its checks.

    Its local attributions are not held: they can run to millions of rows (about 0.5 GB a million, read whole).
    It holds which rows they are (:attr:`attribution_index`), and reads the rows a figure draws when asked
    (:meth:`attribution_rows`), or the whole table (:attr:`attributions`), from the root it was read from.

    Attributes
    ----------
    run : ExplanationRun
    importance : pandas.DataFrame
        ``importance.parquet`` (``models.explain.tables``): a pooled row (``round`` ``"all"``) and, when pooled over
        rounds, each round's row.
    attribution_index : pandas.DataFrame
        Which rows ``attributions.parquet`` holds (``models.io.runs.attribution_index``'s ``items``): each distinct
        ``method``, ``axis``, ``output``, ``input`` and ``participant_id``. What says which views apply, the outputs
        and the people (``riseup.viz.views.explain.sections``, ``outputs``, ``people``) without reading a row.
    effects : pandas.DataFrame
        ``effects.parquet``, on ``tables.EFFECT_COLUMNS``: feature effects (ALE curves, ICE lines); empty where none
        was computed.
    metrics : dict or None
        ``metrics.json``: the model's score on the people explained, for context, with each round's under ``rounds``
        when pooled; ``None`` without labels.
    notes : tuple of str
        What the run noted of itself (a masked slot, a floor with nothing to permute).
    scoring : dict or None
        How permutation importance was scored (metric, level, draws, where they came from, ``greater_is_better``).
    checks : dict
        The manifest's checks: the largest additivity, completeness and reproduction errors, the permutation
        baseline, SHAP's expected values, and each round's under ``rounds``.
    pieces : tuple of dict
        The manifest's pieces: each round's ``round``, ``part``, units, people, ``reproduction_max_error``,
        ``model_fitted_again`` and ``weights_sha256``.
    effects_record : dict or None
        The manifest's ``effects``: the rule that picked the inputs (``inputs_rule``) and, per input, the units
        missing it and the rounds that drew no curve; ``None`` where no effect was computed.
    people_rounds : dict
        Which round read each person (``participant_id`` -> the part as a string), from the split's parts, for a
        pooled explanation; empty for a single piece, where the split cannot be read, or where its parts do not
        give the rounds the run recorded (a split redrawn under the same name).
    root, filesystem
        Where it was read from, so its attributions are read there when asked; neither compared nor shown.
    written : float or None
        When its ``attributions.parquet`` was written (:func:`attributions_written`), taken before the index was
        read: the version of the file the index describes, which a reader keeping slices keys them on.
    """

    run: ExplanationRun
    importance: pd.DataFrame
    attribution_index: pd.DataFrame
    metrics: dict | None
    notes: tuple[str, ...]
    scoring: dict | None
    effects: pd.DataFrame = dataclasses.field(default_factory=pd.DataFrame)
    checks: dict = dataclasses.field(default_factory=dict)
    pieces: tuple[dict, ...] = ()
    effects_record: dict | None = None
    people_rounds: dict = dataclasses.field(default_factory=dict)
    root: paths.StorePath | None = dataclasses.field(default=None, repr=False, compare=False)
    filesystem: t.Any = dataclasses.field(default=None, repr=False, compare=False)
    written: float | None = dataclasses.field(default=None, repr=False, compare=False)

    def attribution_rows(self, *, columns: t.Sequence[str] | None = None,
                         **equal: str | t.Sequence[str] | None) -> pd.DataFrame:
        """The rows of ``attributions.parquet`` whose columns hold the values given (any of them, for a list; any
        value, where ``None``), and of them only ``columns`` (every column where ``None``): what one figure draws,
        read from the root now and not kept (``models.io.runs.read_attribution_slice``, gated, in the file's order),
        as a figure selects them from the whole table. ``equal`` names columns of
        ``models.explain.tables.ATTRIBUTION_COLUMNS``: ``method="integrated_gradients", axis="hour"``."""
        from riseup.models.io import runs

        return runs.read_attribution_slice(self._root(), self.run.run_id, filesystem=self.filesystem,
                                           columns=columns, **equal)

    @property
    def attributions(self) -> pd.DataFrame:
        """The whole of ``attributions.parquet``, read from the root each time it is asked for and never kept
        (``models.io.runs.read_attributions``, gated): for a reader that needs every row; a figure reads its own
        (:meth:`attribution_rows`)."""
        from riseup.models.io import runs

        return runs.read_attributions(self._root(), self.run.run_id, filesystem=self.filesystem)

    def _root(self) -> paths.StorePath:
        if self.root is None:
            raise ValueError(f"explanation {self.run.run_id} was not read from a root (readers.explanation), so its "
                             "attributions cannot be read")
        return self.root


def _people_rounds(root, manifest: t.Mapping[str, t.Any], *, filesystem, importance: pd.DataFrame | None = None,
                   attributed: t.Any | None = None, effects: pd.DataFrame | None = None) -> dict[str, str]:
    """Which round read each person of a pooled explanation: each person's outer part (the split's ``task_fold``),
    for the parts the pieces name, as ``str(int(part))``. Empty for a single piece, or where the split cannot be read
    (then nothing is coloured by round).

    The split is read as it is now, not as the run read it, so the mapping is checked against what the run
    recorded (:func:`_rounds_recorded`) and is empty where they disagree: a split redrawn under the same name
    colours and pools nobody by the wrong round.
    """
    import warnings

    from riseup.preprocessing.outcomes import split_files

    parts = {int(p["part"]) for p in manifest.get("pieces") or () if p.get("part") is not None}
    split = (manifest.get("task") or {}).get("split")
    if len(parts) < 2 or not split:
        return {}
    try:
        frame = split_files.read_frozen_split(root, str(split), filesystem=filesystem, allow_unfrozen=True).frame
    except (FileNotFoundError, ValueError, OSError):
        return {}
    if "task_fold" not in frame.columns:
        return {}
    folds = pd.to_numeric(frame["task_fold"], errors="coerce")
    keep = folds.isin(list(parts)).to_numpy(dtype=bool)
    mapping = {str(pid): str(int(fold)) for pid, fold in zip(frame.loc[keep, "participant_id"], folds[keep])}
    disagreement = _rounds_recorded(mapping, importance=importance, attributed=attributed, effects=effects)
    if disagreement is not None:
        warnings.warn(f"explanation {manifest.get('run_id')}: split {split!r} does not give the rounds the run "
                      f"recorded ({disagreement}); nobody is coloured or pooled by round", stacklevel=3)
        return {}
    return mapping


def _rounds_recorded(mapping: t.Mapping[str, str], *, importance: pd.DataFrame | None,
                     attributed: t.Any | None, effects: pd.DataFrame | None) -> str | None:
    """Where the split's rounds disagree with what a pooled run recorded, in words; ``None`` where they agree.

    Every person with local attributions must be in a round the run explained, and each round's attributed
    people and units must be as many as its ``mean_abs`` importance rows count (``n_people``, ``n_units``), so a
    person moved to another part, or two people swapped across parts with different numbers of units, shows; and
    every c-ICE line's round (``effects.parquet``) must be its person's. A run with neither attributions nor c-ICE
    lines has no person to colour or pool, and agrees. ``attributed`` is the attributions' index
    (``models.io.runs.attribution_index``): their people and their units, never their rows.
    """
    from riseup.models.explain import tables

    if attributed is not None and len(attributed.items):
        unmapped = sorted(set(attributed.items["participant_id"].astype(str)) - set(mapping))
        if unmapped:
            return f"{len(unmapped)} attributed person(s) in no round it explained, e.g. {unmapped[0]!r}"
        # A unit's rows carry its window; a person's map (axis person_day_hour) carries none and is no unit.
        units = attributed.units
        pids = units["participant_id"].astype(str)
        rounds = pids.map(mapping)
        seen = pd.DataFrame({"round": rounds.to_numpy(), "participant_id": pids.to_numpy()})
        people = seen.groupby("round")["participant_id"].nunique()
        n_units = seen.groupby("round").size()
        if importance is not None and not importance.empty:
            counted = importance.loc[(importance["statistic"] == "mean_abs")
                                     & (importance["round"] != tables.ROUND_ALL), ["round", "n_people", "n_units"]]
            for label, rows in counted.groupby(counted["round"].astype(str)):
                if (set(rows["n_people"].astype(int)) != {int(people.get(label, 0))}
                        or set(rows["n_units"].astype(int)) != {int(n_units.get(label, 0))}):
                    return (f"round {label} explained {sorted(set(rows['n_people'].astype(int)))} attributed "
                            f"people over {sorted(set(rows['n_units'].astype(int)))} units; the split gives it "
                            f"{int(people.get(label, 0))} over {int(n_units.get(label, 0))}")
    if effects is not None and not effects.empty and "participant_id" in effects.columns:
        lines = effects.loc[effects["participant_id"].notna(), ["round", "participant_id"]].drop_duplicates()
        given = lines["participant_id"].astype(str).map(mapping)
        wrong = int((given.to_numpy(dtype=object) != lines["round"].astype(str).to_numpy(dtype=object)).sum())
        if wrong:
            return f"{wrong} c-ICE line(s) recorded under another round than the split gives their person"
    return None


def explanation(root: paths.StorePath, run_id: str, *, filesystem=None) -> Explanation:
    """One explanation run read back, gated by ``models.explain.tables``: its manifest's reader-facing fields
    (``assert_manifest``), then its importance and effects tables, and which rows its attributions hold
    (``models.io.runs.attribution_index``), never the rows themselves: those are read, each slice through the
    table's gate, when a figure asks for them (:meth:`Explanation.attribution_rows`).

    Raises
    ------
    EarlierExplanation
        The run was written by another version of RISE UP (no contract, or another than
        ``models.explain.explanations.CONTRACT``): its tables are not read.
    FileNotFoundError
        No such run, or it is not complete (its tables are written last).
    models.schema.SchemaError
        Its manifest, on the present contract, off its gate; a table off its own.
    """
    from riseup.models.io import runs

    directory = runs.run_dir(root, run_id)
    manifest = runs.read_manifest(directory, filesystem=filesystem)
    if manifest is None:
        raise FileNotFoundError(f"no explanation {run_id!r} under {paths.join(root, runs.RUNS_DIRNAME)}")
    if not _on_present_contract(manifest):
        written = manifest.get("contract")
        raise EarlierExplanation(
            f"explanation {run_id} was made by another version of RISE UP ("
            + ("no contract" if written is None else f"contract {written!r}")
            + f"; this version reads contract {_present_contract()}): its tables are not read; explain the model "
              "again")
    status = _listed_status(manifest, directory, filesystem=filesystem)
    if status != "complete":
        raise FileNotFoundError(f"explanation {run_id} is {status!r}, not complete: it has nothing to read"
                                + (" yet" if status == "running" else ""))
    run = _explanation_run(run_id, manifest)  # the manifest's gate, before any table is read
    importance = runs.read_importance(root, run_id, filesystem=filesystem)
    when_written = attributions_written(root, run_id, filesystem=filesystem)  # before the index it dates
    attributed = runs.attribution_index(root, run_id, filesystem=filesystem)
    effects = runs.read_effects(root, run_id, filesystem=filesystem)
    return Explanation(
        run=run, importance=importance, attribution_index=attributed.items, effects=effects,
        metrics=runs.read_explain_metrics(root, run_id, filesystem=filesystem),
        notes=tuple(manifest.get("notes") or ()), scoring=manifest.get("scoring"),
        checks=dict(manifest.get("checks") or {}), pieces=tuple(dict(p) for p in manifest.get("pieces") or ()),
        effects_record=manifest.get("effects"),
        people_rounds=_people_rounds(root, manifest, filesystem=filesystem, importance=importance,
                                     attributed=attributed, effects=effects),
        root=root, filesystem=filesystem, written=when_written)


def attributions_written(root: paths.StorePath, run_id: str, *, filesystem=None) -> float | None:
    """When an explanation run's ``attributions.parquet`` was last written, in seconds since 1970 (UTC), from its
    directory entry (``paths.modified``); ``None`` where it has none.

    It changes whenever the file is written again (``--overwrite``), so a reader that keeps what it read of an
    explanation keyed on it (the dashboard's cache: the index, each figure's slice) reads it all again rather than
    pairing a new index with rows of the old file.
    """
    from riseup.models.io import runs

    try:
        return paths.modified(paths.join(runs.run_dir(root, run_id), runs.ATTRIBUTIONS_NAME), filesystem)
    except FileNotFoundError:
        return None


def explain_methods(kept: t.Mapping[str, t.Any]) -> tuple[str, ...]:
    """The methods that apply to a kept model, from its ``kept.json`` (``models.explain.explanations.methods_for``)."""
    from riseup.models.explain import explanations as explanations_mod

    return explanations_mod.methods_for(str(kept["learner"]["model"]), kept.get("inputs") or {})


# --- kept models and their applications --------------------------------------------------------------------------

#: :func:`kept_models`' columns: one row per kept round; ``reference`` is what ``riseup.run.apply --kept`` takes;
#: ``cohort`` the cohort it was kept on and ``same_cohort`` whether that is the cohort it would be applied to.
KEPT_MODEL_COLUMNS: list[str] = ["analysis_id", "rung", "model", "task_kind", "labelling", "level", "kept_at",
                                 "reference", "kept_id", "cohort", "same_cohort"]


def kept_models(root: paths.StorePath, *, filesystem=None, target_root: paths.StorePath | None = None,
                target_filesystem=None) -> pd.DataFrame:
    """Every kept model on the root: one row per rung an experiment kept, newest first.

    Read from each experiment record's ``kept`` (``analysis.io.results``), each
    entry resolved as ``riseup.run.apply --kept`` resolves it
    (``models.kept.resolve``: the experiment's pointer, the round's
    ``kept.json`` gated, its weights present); an entry that does not resolve
    (weights removed, a pointer superseded) is left out, since nothing could
    apply it. ``kept_at`` is the kept round's ``finished_utc``.

    ``same_cohort`` says whether a model was kept on the cohort of
    ``target_root`` (``root`` itself when ``None``), the one rule
    ``riseup.run.apply`` decides it by (``models.apply.same_cohort``): where it
    was not, the application asks how the target's people were recruited.
    Null where the target names no cohort, which the runner refuses.

    Parameters
    ----------
    root : Path or str
        Where the models are kept.
    filesystem : pyarrow.fs.FileSystem, optional
    target_root : Path or str, optional
        The root they would be applied to; ``root`` when ``None``.
    target_filesystem : pyarrow.fs.FileSystem, optional
        ``target_root``'s.

    Returns
    -------
    pandas.DataFrame
        :data:`KEPT_MODEL_COLUMNS`, every column ``string`` (``labelling``
        null for a clustering without one) but ``same_cohort``, ``boolean``.
    """
    from riseup.analysis.io import results
    from riseup.models import apply as apply_mod
    from riseup.models import kept
    from riseup.models.io import runs

    if target_root is None:
        target_root, target_filesystem = root, filesystem
    try:
        target_cohort = runs.require_cohort(target_root, filesystem=target_filesystem)
    except runs.NoCohort:
        target_cohort = None
    rows = []
    for analysis_id in results.list_experiments(root, filesystem=filesystem):
        record = results.read_record(root, analysis_id, filesystem=filesystem)
        for rung in sorted(record.get("kept") or {}):
            reference = f"{analysis_id}/{rung}"
            try:
                found = kept.resolve(reference, kept_root=root, target_root=root, filesystem=filesystem)
            except kept.KeptRefused:
                continue
            task = found.record.get("task") or {}
            manifest = runs.read_manifest(found.directory, filesystem=filesystem) or {}
            rows.append({"analysis_id": analysis_id, "rung": rung, "model": found.record["learner"]["model"],
                         "task_kind": task.get("kind"), "labelling": task.get("labelling"),
                         "level": task.get("level"), "kept_at": manifest.get("finished_utc"),
                         "reference": reference, "kept_id": found.kept_id,
                         "cohort": (found.record.get("provenance") or {}).get("cohort"),
                         "same_cohort": (None if target_cohort is None
                                         else apply_mod.same_cohort(found.record, target_cohort) is not None)})
    dtypes = {c: "string" for c in KEPT_MODEL_COLUMNS}
    dtypes["same_cohort"] = "boolean"
    frame = pd.DataFrame(rows, columns=KEPT_MODEL_COLUMNS).astype(dtypes)
    return frame.sort_values(["kept_at", "analysis_id", "rung"], ascending=[False, True, True],
                             na_position="last").reset_index(drop=True)


#: :func:`applications`' columns: one row per ``runs/apply-<h16>/``. ``scored``: whether
#: :func:`application_frames` scores it; ``same_cohort``: whether the
#: model was kept on this root's cohort (``models.apply.SAME_COHORT``).
APPLICATION_COLUMNS: list[str] = ["application_id", "reference", "kept_root", "n_units", "scored", "finished_at",
                                  "model", "same_cohort", "status"]

#: How an application's scores are read: on the cohort the model was kept on,
#: over the people its experiment held out for evaluation only (:func:`_scored_on`); on another cohort, over everyone
#: labelled, an external check. The names, the rule and its result are ``models.apply``'s, shared with the ``apply``
#: protocol.
HELD_OUT: str = apply_mod.HELD_OUT
EXTERNAL_CHECK: str = apply_mod.EXTERNAL_CHECK
_Whom = apply_mod.Whom


def _kept_of(manifest: t.Mapping[str, t.Any], *, filesystem) -> dict | None:
    """The kept record an application applied (its manifest's ``source``: the round on the root it was kept on),
    gated (``models.kept.read_kept``); ``None`` where it cannot be read here."""
    from riseup.models import kept
    from riseup.models.io import runs

    source = manifest.get("source") or {}
    if not source.get("root") or not source.get("round"):
        return None
    # A model kept on a bucket is applied on that bucket only (models.kept), so its filesystem is the root's.
    kept_fs = filesystem if paths.is_remote(source["root"]) else None
    try:
        return kept.read_kept(runs.run_dir(source["root"], source["round"]), filesystem=kept_fs)
    except (OSError, ValueError):
        return None


def _scored_on(root, record: t.Mapping[str, t.Any], *, filesystem) -> tuple[frozenset[str] | None, str | None]:
    """Whom an application on the cohort the model was kept on is scored over, or ``None`` and why nobody is:
    ``models.apply.scored_on``, the one definition (a ``single_split`` model's ``task_evaluate``; nobody for
    ``nested_cv``'s final round, a ``descriptive`` model, or a record that does not say)."""
    return apply_mod.scored_on(root, record, filesystem=filesystem)


def _whom(root, manifest: t.Mapping[str, t.Any], labelled_ids: t.Collection[str], *, filesystem) -> _Whom:
    """Who an application's scores are read over (``models.apply.whom_scored``, from its manifest): on the
    cohort the model was kept on, the labelled people :func:`_scored_on` names; on another, everyone labelled."""
    labelled, own = bool(manifest.get("labelled")), bool(manifest.get("same_cohort"))
    # The kept record is read only where the rule needs it: on the model's own cohort, with labels.
    record = _kept_of(manifest, filesystem=filesystem) if labelled and own else None
    return apply_mod.whom_scored(root, record, labelled_ids, labelled=labelled, same_cohort=own,
                                 filesystem=filesystem)


def _labelled_ids(root, run_id: str, manifest: t.Mapping[str, t.Any], *, filesystem) -> list[str]:
    """The people an application's scored rows hold (one column read); none without labels."""
    from riseup.models.io import runs

    if not manifest.get("labelled"):
        return []
    path = paths.join(runs.run_dir(root, run_id), runs.SCORED_ROWS_NAME)
    if not paths.exists(path, filesystem):
        return []
    held = pd.read_parquet(io.BytesIO(paths.read_bytes(path, filesystem)), columns=["participant_id"])
    return sorted(set(held["participant_id"].astype(str)))


def applications(root: paths.StorePath, *, filesystem=None) -> pd.DataFrame:
    """Every application on the root (``runs/apply-<h16>/``, ``riseup.run.apply``), newest first.

    Read from each application's manifest; ``scored`` says whether
    :func:`application_frames` scores it: labels of the kept task's kind on
    this root, and people it may be scored over (on the cohort
    the model was kept on, only those its experiment held out for evaluation,
    :func:`_scored_on`). An
    application without a manifest is left out.

    Returns
    -------
    pandas.DataFrame
        :data:`APPLICATION_COLUMNS`: ``n_units`` ``Int64``, ``scored`` and
        ``same_cohort`` ``bool``, the rest ``string``.
    """
    from riseup.models.io import runs

    rows = []
    for run_id in runs.list_runs(root, filesystem=filesystem):
        if not run_id.startswith("apply-"):
            continue
        manifest = runs.read_manifest(runs.run_dir(root, run_id), filesystem=filesystem)
        if manifest is None:
            continue
        source = manifest.get("source") or {}
        whom = _whom(root, manifest, _labelled_ids(root, run_id, manifest, filesystem=filesystem),
                     filesystem=filesystem)
        rows.append({"application_id": run_id, "reference": source.get("kept"), "kept_root": source.get("root"),
                     "n_units": manifest.get("n_units"), "scored": whom.scoring is not None,
                     "finished_at": manifest.get("finished_utc"),
                     "model": ((manifest.get("spec") or {}).get("model") or {}).get("key"),
                     "same_cohort": bool(manifest.get("same_cohort")), "status": manifest.get("status")})
    dtypes = {c: "string" for c in APPLICATION_COLUMNS}
    dtypes.update({"n_units": "Int64", "scored": "bool", "same_cohort": "bool"})
    frame = pd.DataFrame(rows, columns=APPLICATION_COLUMNS).astype(dtypes)
    return frame.sort_values(["finished_at", "application_id"], ascending=[False, True],
                             na_position="last").reset_index(drop=True)


#: :func:`application_frames`' ``about`` table: one row saying what was scored, over whom, and why nobody; the kept
#: task's kind and positive class; the cut-off the scores needing one were read at (``cutoff``, null where none was),
#: and the policy that set it when the model was kept, with a tuned one's objective (null where the kept rule does not
#: say); and how the people here were recruited as the application records it for a model kept on another cohort
#: (``recruitment``: a key of ``models.apply.REPRESENTATIVE_ANSWERS``, null where none is recorded).
ABOUT_COLUMNS: list[str] = ["application_id", "reference", "kept_root", "model", "same_cohort", "scoring",
                            "n_people_scored", "reason", "task_kind", "positive_class", "cutoff", "cutoff_policy",
                            "cutoff_objective", "recruitment"]


def application_frames(root: paths.StorePath, application_id: str, *, filesystem=None,
                       bootstrap_n: int = 1000, written=None) -> dict[str, pd.DataFrame]:
    """One application read back: its predictions and, where it is scored, its scored rows and metrics.

    An application writes no metrics (``riseup.run.apply``); they are
    computed here from its scored rows by ``analysis``'s own evaluation
    (``analysis.experiment.evaluate``: each metric with its people-resampling
    interval), over the people it may be scored over:
    on the cohort the model was kept on, only
    the labelled people its experiment held out for evaluation
    (:func:`_scored_on`: a ``single_split`` model's ``task_evaluate``, refitted
    or not; nobody for ``nested_cv``'s final round); on another cohort,
    everyone labelled, an external check. The
    metrics are every one the kept task's kind admits that reads the scores
    (``compose.reported_metrics``), aggregated by the kept model's
    decision rule, and, where the model was kept with a cut-off between two
    groups, every one computed at a cut-off, **at that cut-off**, never chosen
    again here (``models.apply.kept_cutoff``; external
    validation's standard, TRIPOD). The cut-off is the application's decision
    rule's (its manifest's, the rule of the experiment its reference names).
    Those depending on the mix of groups are read only where the people
    scored were drawn from the population (the task's ``representative``): on
    the cohort the model was kept on, its study's answer; on another, the
    answer the application records (``recruitment``, ``riseup.run.apply
    --representative``); where an application on another cohort records none,
    unknown, so none of them is read (``about.recruitment`` null). A
    clustering model's application is not scored here (its clusters are read
    against a grouping, not scored as classes). A metric read against a
    reference model's predictions (``skill`` against ``dummy_mean``) is
    reported only where the kept model is that reference
    (``compose.reported_metrics``), and is then read against the
    application's own rows, as an experiment reads its reference rung against
    itself: an application holds one model's predictions.

    Parameters
    ----------
    root : Path or str
        The root the application was written on.
    application_id : str
        ``apply-<16 hex>``.
    filesystem : pyarrow.fs.FileSystem, optional
    bootstrap_n : int
        The people-resampling draws of each interval (seed 0).
    written : models.apply.Application, optional
        The application as ``models.apply.run`` returned it, still in memory:
        its manifest, predictions and scored rows are taken from it, not read
        back (:func:`score_written_application`). The kept record and the
        split are read as without it.

    Returns
    -------
    dict of pandas.DataFrame
        ``about`` (:data:`ABOUT_COLUMNS`, one row: ``same_cohort`` the
        application's flag, ``scoring`` :data:`HELD_OUT`,
        :data:`EXTERNAL_CHECK` or null, ``reason`` why nobody is scored);
        ``predictions`` (``models.schema.PREDICTION_COLUMNS``); and, when
        scored, ``scored_rows`` (those people's) and ``metrics``
        (``analysis.experiment.evaluate``'s results table).

    Raises
    ------
    FileNotFoundError
        No such application, or it is not complete.
    ValueError
        A kept decision rule whose threshold is no cut-off (``models.apply.kept_cutoff``); ``written`` another
        application than ``application_id``; the evaluation's refusal of the scored rows
        (``analysis.experiment.evaluate``, ``models.schema.SchemaError``).
    """
    from riseup.analysis import experiment as evaluation
    from riseup.experiments import compose
    from riseup.models import apply as apply_mod
    from riseup.models import schema as models_schema
    from riseup.models.io import runs
    from riseup.models.tasks import spec as task_spec

    if written is not None and written.run_id != application_id:
        raise ValueError(f"the application held in memory is {written.run_id}, not {application_id}")
    directory = runs.run_dir(root, application_id)
    manifest = written.manifest if written is not None else runs.read_manifest(directory, filesystem=filesystem)
    if manifest is None:
        raise FileNotFoundError(f"no application {application_id!r} under {paths.join(root, runs.RUNS_DIRNAME)}")
    if manifest.get("status") != "complete":
        raise FileNotFoundError(f"application {application_id} is {manifest.get('status')!r}, not complete: it has "
                                "nothing to read yet")
    source = manifest.get("source") or {}
    if written is not None:
        predictions = written.predictions
        labelled = written.scored_rows if manifest.get("labelled") else None
        labelled_ids = [] if labelled is None else sorted(set(labelled["participant_id"].astype(str)))
    else:
        predictions = runs.read_predictions(root, application_id, filesystem=filesystem)
        labelled_ids = _labelled_ids(root, application_id, manifest, filesystem=filesystem)
    whom = _whom(root, manifest, labelled_ids, filesystem=filesystem)
    record = _kept_of(manifest, filesystem=filesystem) if whom.scoring is not None else None
    task = as_spec = None
    if record is not None:
        # kept.json's task is the spec with its states and kind beside it (models.apply.kept_task reads it so).
        as_spec = {k: v for k, v in dict(record["task"]).items() if k not in ("states", "kind")}
        task = task_spec.load(as_spec)
        if task.clustering:
            whom = _Whom(None, frozenset(), "a clustering model's application is compared with a label, not "
                                            "scored here")
    elif whom.scoring is not None:
        whom = _Whom(None, frozenset(), "the kept model's record of purpose cannot be read here, so its task is not "
                                        "known and nothing is scored")
    out: dict[str, pd.DataFrame] = {"predictions": predictions}
    n_scored = 0
    rule = dict(manifest.get("decision_rule") or {})
    held = rule.get("threshold") if isinstance(rule.get("threshold"), t.Mapping) else {}
    # The kept cut-off, where a decision between two groups is made at one: a multiclass decision is the most
    # probable class, and a value or a cluster has none.
    cutoff = apply_mod.kept_cutoff(rule) if task is not None and task.kind == models_schema.BINARY else None
    recruitment = manifest.get("recruitment")
    if recruitment is not None and recruitment not in apply_mod.REPRESENTATIVE_ANSWERS:
        raise ValueError(f"application {application_id} records how its people were recruited as {recruitment!r}, "
                         f"not one of {list(apply_mod.REPRESENTATIVE_ANSWERS)}")
    if whom.scoring is not None:
        rows = (written.scored_rows if written is not None else
                runs.read_scored_rows(root, application_id, level=task.level, filesystem=filesystem,
                                      target_kind=task.target_kind, task_kind=task.kind))
        if whom.people is not None:
            rows = rows.loc[rows["participant_id"].astype(str).isin(whom.people).to_numpy(dtype=bool)]
        rows = rows.reset_index(drop=True)
        n_scored = int(rows["participant_id"].nunique())
        # Who the scores describe: on the kept cohort, its study's answer; on another, the application's own, or
        # none where it records none (unknown: no score depending on the mix of groups is read).
        if manifest.get("same_cohort"):
            representative, as_written = task.representative, as_spec.get("representative")
        else:
            # The two answers' representatives are written as they are held ("all", None).
            representative = as_written = apply_mod.REPRESENTATIVE_ANSWERS.get(recruitment)
        model = str(record["learner"]["model"])
        metrics = compose.reported_metrics({**as_spec, "representative": as_written},
                                           {"kept": {"model": model,
                                                     "params": (record.get("setting") or {}).get("params")}},
                                           threshold_policy=cutoff)
        aggregation = rule.get("aggregation") or "mean_probability"
        from riseup.analysis import aggregate
        from riseup.analysis.metrics import get_metric
        if aggregate.get_aggregator(aggregation).needs_threshold:
            # A vote's share is not a probability: what reads one is left out, as an experiment under a vote
            # refuses it (experiments.pipeline._check_vote, by the same property).
            metrics = [m for m in metrics if not get_metric(m, task.kind).needs_probability]
        # A reference metric is reported only where the kept model is the reference (compose.reported_metrics):
        # it is read against the application's own rung, the reference rung reading itself.
        rungs = [str(r) for r in rows["rung"].unique()]
        references = ({"reference_rungs": {model: rungs[0]}} if task.target_kind == "value" and len(rungs) == 1
                      else {})
        results, _ = evaluation.evaluate(
            rows, task_kind=task.kind, target_kind=task.target_kind, level=task.level,
            representative=representative, positive_class=task.positive_class, metrics=metrics,
            threshold_policy=cutoff, matched=False, report_groups=None, bootstrap_n=int(bootstrap_n), seed=0,
            aggregation=aggregation, progress=False, **references)
        out["scored_rows"] = rows
        out["metrics"] = results
    about = {"application_id": application_id, "reference": source.get("kept"), "kept_root": source.get("root"),
             "model": ((manifest.get("spec") or {}).get("model") or {}).get("key"),
             "same_cohort": bool(manifest.get("same_cohort")), "scoring": whom.scoring,
             "n_people_scored": n_scored if whom.scoring is not None else None, "reason": whom.reason,
             "task_kind": None if task is None else task.kind,
             "positive_class": None if task is None else task.positive_class,
             "cutoff": None if cutoff is None else cutoff["value"],
             "cutoff_policy": held.get("policy") if cutoff is not None else None,
             "cutoff_objective": held.get("objective") if cutoff is not None else None,
             "recruitment": recruitment}
    dtypes = {c: "string" for c in ABOUT_COLUMNS}
    dtypes.update({"same_cohort": "bool", "n_people_scored": "Int64", "cutoff": "Float64"})
    return {"about": pd.DataFrame([about], columns=ABOUT_COLUMNS).astype(dtypes), **out}


class ApplicationScores(t.NamedTuple):
    """One application read back with its scores (:func:`read_application`)."""

    scores: pd.DataFrame
    about: dict
    metrics: pd.DataFrame | None
    scored_rows: pd.DataFrame | None
    predictions: pd.DataFrame


def _plain(value: t.Any) -> t.Any:
    """A cell of the ``about`` row as plain Python: ``None`` for a missing value, a number or a flag unboxed."""
    if value is None or value is pd.NA or (isinstance(value, float) and value != value):
        return None
    return value.item() if hasattr(value, "item") else value


def read_application(root: paths.StorePath, application_id: str, *, filesystem=None,
                     bootstrap_n: int = 1000) -> ApplicationScores:
    """Read an applied model's scores, and whom they were computed over.

    Applying a kept model to a dataset folder (``riseup.experiments.apply``,
    or ``python -m riseup.run.apply``) writes its predictions and, where the
    folder holds the model's label file, each labelled window's prediction
    beside its label, but no score. This function computes the scores from
    those rows, as an experiment computes its results, each with its
    interval, over the people the application may be scored on:

    - on the model's *own cohort* (a folder whose ``dataset_description.json``
      declares the ``Acronym`` the model was kept on), only the people its
      experiment held out for evaluation: for a model kept by a single
      split, its evaluation set; for the model a nested cross-validation or
      a descriptive experiment kept, nobody, since everyone helped train or
      choose it;
    - on another cohort, everyone labelled: a check of the model on people
      from elsewhere;
    - on a folder without the model's label file, nobody.

    Where the model was kept with a cut-off between two groups, every score
    that needs one is computed at that cut-off, never chosen again on the
    folder it was applied to. The scores that depend on how common each
    group is, such as precision and the Brier score, are read only where the
    people were drawn from the population the question is about: on the
    model's own cohort, as its experiment said; on another, as the
    application's ``representative`` says. The application is read as it
    was written; nothing is written.

    Parameters
    ----------
    root : str or pathlib.Path
        The dataset folder the model was applied to. A cloud location such
        as ``"gs://bucket/study"`` is read when ``filesystem`` is given.
    application_id : str
        The application's id, ``"apply-"`` and 16 characters: the name of
        its folder under ``runs/``, and the ``run_id`` of what
        ``riseup.experiments.apply`` returns.
    filesystem : pyarrow.fs.FileSystem, optional
        The filesystem holding ``root``, for a folder in cloud storage. By
        default, the local disk.
    bootstrap_n : int, default 1000
        How many times the people scored are drawn again, with replacement,
        for each interval, with the seed 0. 0 computes no interval.

    Returns
    -------
    ApplicationScores
        The application, with these attributes:

        - ``scores`` (pandas.DataFrame): one row per score, with
          ``metric`` (``string``: its name, such as ``"auroc"``),
          ``on_everyone`` (``bool``: ``True`` where it is computed on
          everyone scored, ``False`` on the people drawn from the
          population only), ``greater_is_better`` (``boolean``, pandas'
          type that can be missing: missing where the metric has no
          better direction), ``value``, ``ci_low`` and ``ci_high``
          (``float64``; the interval is the middle 95 % of the scores on
          the people drawn again, missing where there is no interval) and
          ``n_participants`` (``int64``: the people it is computed on).
          Where nobody is scored it has no row, and the same columns of
          the same types.
        - ``about`` (dict): whom the scores are computed over and why:
          ``scoring`` is ``"held_out"`` (the people the model's experiment
          held out, on its own cohort), ``"external_check"`` (everyone
          labelled, on another cohort) or ``None`` (nobody), with
          ``reason`` saying why nobody; ``n_people_scored``;
          ``same_cohort``; ``reference``, ``kept_root`` and ``model``, the
          kept model applied; ``task_kind`` and ``positive_class``;
          ``cutoff``, ``cutoff_policy`` and ``cutoff_objective``, the
          kept cut-off and what set it, where one was kept;
          ``recruitment``, the application's ``representative``.
        - ``metrics`` (pandas.DataFrame or None): every row the scores are
          read from, in the form of an experiment's results table, folds,
          counts and strata included; ``None`` where nobody is scored.
        - ``scored_rows`` (pandas.DataFrame or None): the labelled rows of
          the people scored, each prediction beside its label; ``None``
          where nobody is scored.
        - ``predictions`` (pandas.DataFrame): every prediction the
          application wrote, for everyone in the folder.

    Raises
    ------
    FileNotFoundError
        If the folder holds no application of that id, or one still being
        written or stopped before it finished.
    ValueError
        If ``root`` is a cloud location and no ``filesystem`` is given; if
        the application records a cut-off that is not a number, or a
        ``representative`` other than ``"none"`` or ``"all"``; if its scored
        rows cannot be scored, with the reason (an experiment's evaluation
        refuses them the same way).

    See Also
    --------
    - ``riseup.experiments.apply``: apply a kept model, and get its
      application's id.
    - ``riseup.experiments.read_experiment``: read the experiment that kept
      the model, with its own scores on the evaluation set.

    Examples
    --------
    The example reads the application the models demo,
    ``riseup-demo-models``, holds: its single-split experiment's logistic
    regression applied to the demo itself, the model's own cohort, by these
    commands, with the experiment's id in place of ``<experiment id>``:

    ```bash
    python -m riseup.run.experiment --data-root riseup-demo-models --experiment group-single-split.json
    python -m riseup.run.apply --data-root riseup-demo-models --kept <experiment id>/logreg_steps
    ```

    The command prints where it wrote the application,
    ``riseup-demo-models/runs/apply-<16 characters>``; the folder's name is
    its id:

    >>> from pathlib import Path
    >>> from riseup import experiments
    >>> application_id = next(Path("riseup-demo-models", "runs").glob("apply-*")).name
    >>> applied = experiments.read_application("riseup-demo-models", application_id)

    The demo is the model's own cohort, so it is scored only on the 12
    people its experiment held out for evaluation:

    >>> applied.about["scoring"], applied.about["n_people_scored"]
    ('held_out', 12)
    >>> columns = ["metric", "value", "ci_low", "ci_high", "n_participants"]
    >>> print(applied.scores[columns].round(2).to_string(index=False))
      metric  value  ci_low  ci_high  n_participants
       auprc   0.69    0.49     0.95              12
       auroc   0.64    0.28     0.94              12
       brier   0.22    0.16     0.28              12
    log_loss   0.63    0.50     0.76              12

    Its AUROC is the one the experiment recorded for this model on its
    evaluation set: on its own cohort a kept model adds no new evidence, and
    on 12 people its interval is wide.
    """
    paths.location(root, filesystem)
    return _scores_of(application_frames(root, application_id, filesystem=filesystem, bootstrap_n=bootstrap_n))


def score_written_application(root: paths.StorePath, application, *, filesystem=None,
                              bootstrap_n: int = 1000) -> ApplicationScores:
    """An application this process has just written, scored from the frames it still holds.

    :func:`read_application`'s rule and result, with the application's
    manifest, predictions and scored rows taken from ``application`` (what
    ``models.apply.run`` returns) instead of read back from ``root``: what
    ``riseup.run.apply`` prints. Reading them back would read a second time,
    unpriced by the byte budget, what the run has just written and holds in
    memory; the kept record and the split, a few small files, are read as
    :func:`read_application` reads them.

    Raises
    ------
    FileNotFoundError
        ``application`` did not complete (its manifest's status).
    ValueError
        As :func:`read_application`.
    """
    paths.location(root, filesystem)
    return _scores_of(application_frames(root, application.run_id, filesystem=filesystem, bootstrap_n=bootstrap_n,
                                         written=application))


def _scores_of(frames: dict[str, pd.DataFrame]) -> ApplicationScores:
    """:func:`application_frames`' frames with the scores stated as the Results tab states them."""
    from riseup.experiments import results

    about = {k: _plain(v) for k, v in frames["about"].iloc[0].items()}
    metrics = frames.get("metrics")
    return ApplicationScores(scores=results.application_scores(metrics), about=about, metrics=metrics,
                             scored_rows=frames.get("scored_rows"), predictions=frames["predictions"])
