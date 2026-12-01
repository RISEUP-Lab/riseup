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
:func:`explanations` lists them from their manifests (which kept model, on whom, in
sample or not), :func:`explanation` reads one back, gated, and :func:`explain_methods`
says which methods apply to a kept model (``models.explanations.methods_for``).

**Kept models and their applications**:
:func:`kept_models` lists every kept model on the root as ``riseup.run.apply --kept``
names it (``<analysis_id>/<rung>``), :func:`applications` every application
(``runs/apply-<h16>/``), and :func:`application_frames` reads one back. An
application writes predictions and, with labels, scored rows, but no metrics, so its
metrics are computed here by ``analysis``'s own evaluation, over the people the
rule allows: on the cohort the model was kept on,
only the people its experiment held out for evaluation (a ``single_split`` model's
``task_evaluate``; nobody for ``nested_cv``'s final round, whose expected performance
is the experiment's own outer rounds); on another cohort, everyone labelled, named an
external check.
"""

from __future__ import annotations

import dataclasses
import io
import typing as t

import pandas as pd

from riseup.preprocessing.io import paths

__all__ = [
    "ABOUT_COLUMNS",
    "APPLICATION_COLUMNS",
    "CRITERIA_COLUMNS",
    "Clusters",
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

    record = results.read_record(root, analysis_id, filesystem=filesystem)
    raw = spec_of_record(record)
    specs._load_torch_if_needed(raw)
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
    by_name = {rung.name: rung for rung in spec.rungs}
    wanted = [name for name, rung in by_name.items() if rung.permute_targets is None] if rungs is None else list(rungs)
    reduce = pipeline._row_reducer(spec.unit_aggregation, spec.task.level, spec.task.target_kind)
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
        per scoring key and output (the reduced form ``analysis`` scored), the
        unmatched reading, with ``task_set``: the subset scored under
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

    A rung whose kept round holds no record (it kept nothing: a control, a
    final round that failed) is left out.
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
            out[rung] = held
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
        entry = catalogue["files"].get(f"{name}.parquet")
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
    them: ``models.explanations.SUBSETS``, the gate's own list."""
    from riseup.models import explanations as explanations_mod

    return explanations_mod.SUBSETS


def in_sample_mark() -> str:
    """The mark every in-sample explanation and its figures carry (``models.explanations.IN_SAMPLE``)."""
    from riseup.models import explanations as explanations_mod

    return explanations_mod.IN_SAMPLE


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


def _explanation_run(run_id: str, manifest: t.Mapping[str, t.Any]) -> ExplanationRun:
    source = manifest.get("source") or {}
    in_sample = bool(manifest.get("in_sample"))

    def count(name: str) -> int | None:
        value = manifest.get(name)
        return None if value is None else int(value)

    return ExplanationRun(
        run_id=run_id, status=manifest.get("status"), kept=source.get("kept"), kept_id=source.get("kept_id"),
        rung=source.get("rung"), model=manifest.get("model"), subset=manifest.get("subset"), in_sample=in_sample,
        in_sample_reason=manifest.get("in_sample_reason"), mark=in_sample_mark() if in_sample else None,
        methods=tuple(manifest.get("methods") or ()), n_people=count("n_participants"), n_units=count("n_units"),
        created_utc=manifest.get("created_utc"), inputs_of=source.get("inputs_of"))


def explanations(root: paths.StorePath, *, kept_id: str | None = None, filesystem=None) -> list[ExplanationRun]:
    """The explanation runs on the root, newest first; with ``kept_id``, those of that kept model alone.

    Reads the listing of ``runs/`` and each ``explain-*`` run's manifest; a
    directory without a manifest is left out. Every status is listed (a
    running or failed one too), so a page can say what is there.
    """
    from riseup.models.io import runs

    found = []
    for run_id in runs.list_runs(root, filesystem=filesystem):
        if not run_id.startswith("explain-"):
            continue
        manifest = runs.read_manifest(runs.run_dir(root, run_id), filesystem=filesystem)
        if manifest is None:
            continue
        run = _explanation_run(run_id, manifest)
        if kept_id is None or run.kept_id == kept_id:
            found.append(run)
    return sorted(found, key=lambda r: (r.created_utc or "", r.run_id), reverse=True)


@dataclasses.dataclass(frozen=True)
class Explanation:
    """One complete explanation read back: its run, its two tables (gated) and its score on those people.

    Attributes
    ----------
    run : ExplanationRun
    importance : pandas.DataFrame
        ``importance.parquet`` (``models.explain.tables``).
    attributions : pandas.DataFrame
        ``attributions.parquet``.
    metrics : dict or None
        ``metrics.json``: the model's score on the people explained, for context; ``None`` without labels.
    notes : tuple of str
        What the run noted of itself (a masked slot, a floor with nothing to permute).
    scoring : dict or None
        How permutation importance was scored (metric, level, draws, where they came from).
    """

    run: ExplanationRun
    importance: pd.DataFrame
    attributions: pd.DataFrame
    metrics: dict | None
    notes: tuple[str, ...]
    scoring: dict | None


def explanation(root: paths.StorePath, run_id: str, *, filesystem=None) -> Explanation:
    """One explanation run read back (gated by ``models.explain.tables``).

    Raises
    ------
    FileNotFoundError
        No such run, or it is not complete (its tables are written last).
    """
    from riseup.models.io import runs

    manifest = runs.read_manifest(runs.run_dir(root, run_id), filesystem=filesystem)
    if manifest is None:
        raise FileNotFoundError(f"no explanation {run_id!r} under {paths.join(root, runs.RUNS_DIRNAME)}")
    if manifest.get("status") != "complete":
        raise FileNotFoundError(f"explanation {run_id} is {manifest.get('status')!r}, not complete: it has nothing "
                                "to read yet")
    return Explanation(
        run=_explanation_run(run_id, manifest),
        importance=runs.read_importance(root, run_id, filesystem=filesystem),
        attributions=runs.read_attributions(root, run_id, filesystem=filesystem),
        metrics=runs.read_explain_metrics(root, run_id, filesystem=filesystem),
        notes=tuple(manifest.get("notes") or ()), scoring=manifest.get("scoring"))


def explain_methods(kept: t.Mapping[str, t.Any]) -> tuple[str, ...]:
    """The methods that apply to a kept model, from its ``kept.json`` (``models.explanations.methods_for``)."""
    from riseup.models import explanations as explanations_mod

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
#: labelled, an external check.
HELD_OUT: str = "held_out"
EXTERNAL_CHECK: str = "external_check"


@dataclasses.dataclass(frozen=True)
class _Whom:
    """Who an application's scores are read over (:func:`_whom`): ``scoring`` (:data:`HELD_OUT`,
    :data:`EXTERNAL_CHECK`, or ``None``: nobody), the people (``None``: everyone labelled), and why nobody."""

    scoring: str | None
    people: frozenset[str] | None
    reason: str | None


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
    """Whom an application on the cohort the model was kept on is scored over, or ``None`` and why nobody is.

    The one definition: **the people the experiment held out for its
    evaluation**, never fitted on and never chosen on, and nobody else. From the kept record's provenance
    (``models.experiment._kept_record``: the protocol, the kept round's role and the split it was kept under), the
    split read on this root and checked to be that split (its ``split_id``, the membership it was frozen with):

    - ``single_split``, refitted or not (the refit, or the chosen select round): the split's ``task_evaluate``;
    - ``nested_cv``'s final round: nobody. It was fitted on every part of ``pretrain_held_out``, and its expected
      performance is the experiment's own outer rounds (each part scored by a model that never saw it);
    - ``descriptive``, or a record that does not say: nobody.

    So ``pretrain_fit`` and ``pretrain_select``, people outside the split, ``task_fit`` and ``task_select`` are never
    scored here.
    """
    from riseup.preprocessing.outcomes import split_files
    from riseup.preprocessing.outcomes import splits as split_rules

    provenance = record.get("provenance") or {}
    protocol, role = provenance.get("protocol"), provenance.get("role")
    split = (provenance.get("split") or {}).get("name")
    if protocol == "nested_cv":
        return None, ("the kept model is nested_cv's final round, fitted on every part of the experiment's "
                      "people: its expected performance is the experiment's own outer rounds, each part scored by a "
                      "model that never saw it, so nobody here is scored")
    if protocol == "descriptive":
        return None, "the kept model was fitted and read on the same people (descriptive): nobody here is scored"
    if protocol != "single_split" or role not in ("refit", "select") or split is None:
        return None, (f"the kept model's record (protocol {protocol!r}, round {role!r}) does not say which people its "
                      "experiment held out for evaluation, so nobody is scored")
    try:
        frozen = split_files.read_frozen_split(root, split, filesystem=filesystem)
    except (FileNotFoundError, ValueError) as error:
        return None, f"the split the model was kept under, {split!r}, cannot be read here ({error}), so nobody is scored"
    if split_rules.frozen_split_id(name=split, assignment_hash=frozen.assignment_hash) != \
            (provenance.get("split") or {}).get("split_id"):
        return None, (f"split {split!r} on this root is not the one the model was kept under (its membership differs), "
                      "so the people its experiment held out cannot be told here and nobody is scored")
    subsets = frozen.task_sets
    evaluate = split_rules.TASK_SET_SHORT_NAMES["evaluate"]
    return frozenset(subsets.index[(subsets.astype(str) == evaluate).to_numpy(dtype=bool)].astype(str)), None


def _whom(root, manifest: t.Mapping[str, t.Any], labelled_ids: t.Collection[str], *, filesystem) -> _Whom:
    """Who an application's scores are read over: on the
    cohort the model was kept on, the labelled people :func:`_scored_on` names; on another, everyone labelled."""
    if not manifest.get("labelled"):
        return _Whom(None, frozenset(), "this root holds no labels of the kept task's kind: predictions only")
    if not manifest.get("same_cohort"):
        return _Whom(EXTERNAL_CHECK, None, None)
    record = _kept_of(manifest, filesystem=filesystem)
    if record is None:
        return _Whom(None, frozenset(), "the kept model's record of purpose cannot be read here, so the people its "
                                        "experiment held out cannot be told and nobody is scored")
    held_out, reason = _scored_on(root, record, filesystem=filesystem)
    if held_out is None:
        return _Whom(None, frozenset(), reason)
    labelled = frozenset(str(p) for p in labelled_ids) & held_out
    if not labelled:
        return _Whom(None, frozenset(), "none of the people the kept model's experiment held out for evaluation is "
                                        "labelled here, so there is no score")
    return _Whom(HELD_OUT, labelled, None)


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
                       bootstrap_n: int = 1000) -> dict[str, pd.DataFrame]:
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
    against a grouping, not scored as classes).

    Parameters
    ----------
    root : Path or str
        The root the application was written on.
    application_id : str
        ``apply-<16 hex>``.
    filesystem : pyarrow.fs.FileSystem, optional
    bootstrap_n : int
        The people-resampling draws of each interval (seed 0).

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
        A kept decision rule whose threshold is no cut-off (``models.apply.kept_cutoff``).
    """
    from riseup.analysis import experiment as evaluation
    from riseup.experiments import compose
    from riseup.models import apply as apply_mod
    from riseup.models import schema as models_schema
    from riseup.models.io import runs
    from riseup.models.tasks import spec as task_spec

    directory = runs.run_dir(root, application_id)
    manifest = runs.read_manifest(directory, filesystem=filesystem)
    if manifest is None:
        raise FileNotFoundError(f"no application {application_id!r} under {paths.join(root, runs.RUNS_DIRNAME)}")
    if manifest.get("status") != "complete":
        raise FileNotFoundError(f"application {application_id} is {manifest.get('status')!r}, not complete: it has "
                                "nothing to read yet")
    source = manifest.get("source") or {}
    predictions = runs.read_predictions(root, application_id, filesystem=filesystem)
    whom = _whom(root, manifest, _labelled_ids(root, application_id, manifest, filesystem=filesystem),
                 filesystem=filesystem)
    record = _kept_of(manifest, filesystem=filesystem) if whom.scoring is not None else None
    task = written = None
    if record is not None:
        # kept.json's task is the spec with its states and kind beside it (models.apply.kept_task reads it so).
        written = {k: v for k, v in dict(record["task"]).items() if k not in ("states", "kind")}
        task = task_spec.load(written)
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
        rows = runs.read_scored_rows(root, application_id, level=task.level, filesystem=filesystem,
                                     target_kind=task.target_kind, task_kind=task.kind)
        if whom.people is not None:
            rows = rows.loc[rows["participant_id"].astype(str).isin(whom.people).to_numpy(dtype=bool)]
        rows = rows.reset_index(drop=True)
        n_scored = int(rows["participant_id"].nunique())
        # Who the scores describe: on the kept cohort, its study's answer; on another, the application's own, or
        # none where it records none (unknown: no score depending on the mix of groups is read).
        if manifest.get("same_cohort"):
            representative, as_written = task.representative, written.get("representative")
        else:
            # The two answers' representatives are written as they are held ("all", None).
            representative = as_written = apply_mod.REPRESENTATIVE_ANSWERS.get(recruitment)
        metrics = compose.reported_metrics({**written, "representative": as_written},
                                           {"kept": {"model": record["learner"]["model"],
                                                     "params": (record.get("setting") or {}).get("params")}},
                                           threshold_policy=cutoff)
        results, _ = evaluation.evaluate(
            rows, task_kind=task.kind, target_kind=task.target_kind, level=task.level,
            representative=representative, positive_class=task.positive_class, metrics=metrics,
            threshold_policy=cutoff, matched=False, report_groups=None, bootstrap_n=int(bootstrap_n), seed=0,
            aggregation=rule.get("aggregation") or "mean_probability", progress=False)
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
