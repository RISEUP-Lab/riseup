"""Compare a recorded clustering with a label file chosen afterwards, and keep the result.

A **cluster comparison** reads a finished clustering experiment's clusters
against any label file of categories on the root, refitting nothing, and
records what it read as its own record, ``analysis/cc-<16 hex>/record.json``
(``analysis.io.results``). It exists because a clustering of everyone is
exploratory: its task names no label file and so never says how anyone was
chosen, and someone should
be able to read its clusters against a label made later without clustering
again.

What it reads, top down:

1. **The clustering's assignments** the record scored
   (``riseup.experiments.readers.clusters``): the refit's on ``task_evaluate``
   (``single_split``), each outer round's on its own evaluate part
   (``nested_cv``), or everyone's, in sample (``descriptive``). Never the
   select rounds, where the choice was made, nor ``nested_cv``'s final round.
   Every rung is read, the floor included; a permutation control is not. The
   root must still give the units the record was scored on
   (``readers.RecordMoved``).
2. **The label file**, through its gate (``outcomes.labels.read_labelling``:
   the catalogue's seal, the mode, the kind), placed on the clustering's units
   (``pipeline.grouping_frame``). Session and span modes are read; a value
   file, and the clustering's own labelling, are refused.
3. **Who is read**: the file's people assigned on that side, in one category
   and one cluster (``analysis.clustering.overlap``), counted on the way
   (:attr:`ClusterComparisonPlan.funnel`; each reading's own counts beside).
   A file none of whose people on that side holds a category is refused, with
   the counts.
4. **How the file's people were chosen** (⑥), asked of this file, whatever the
   task said of its own (the task's answer is about the people holding *its*
   labelling, not anyone else's): ``case-control`` (by category:
   no AMI or ARI, each category's distribution over the clusters and the odds
   ratios against a reference category, ``analysis.clustering.case_control``),
   ``population`` (AMI and ARI on everyone read) or ``column`` (AMI and ARI on
   the people a column of the clustering's split marks;
   ``models.tasks.units.representative_flags``).

**It chooses nothing.** Nothing that chooses reads a comparison
(``analysis.io.results.list_experiments`` lists ``ex-`` records only), no model
is marked best, and the record does not restate the experiment's own choice.
Nothing is written in the experiment's ``analysis/ex-…/`` or in ``runs/``.

:func:`plan_cluster_comparison` makes every check and reads what the
comparison reads, writing nothing; :func:`compare_clusters` reads the agreement
and writes the record. The command line is ``riseup.run.compare_clusters``;
:func:`sampling_arguments` gives its sampling flags for an answer, and
:func:`parse_sampling` reads them back.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import typing as t

import pandas as pd

from riseup.preprocessing.io import paths

__all__ = [
    "ClusterComparisonPlan",
    "ComparisonRefused",
    "add_sampling_arguments",
    "compare_clusters",
    "parse_sampling",
    "parse_sampling_arguments",
    "plan_cluster_comparison",
    "sampling_arguments",
]


class ComparisonRefused(ValueError):
    """A cluster comparison that cannot be made on this root, as asked; the message says why and what would do."""


# --- the sampling answer on the command line --------------------------------------------------------------------


def add_sampling_arguments(parser: argparse.ArgumentParser | argparse._ArgumentGroup) -> None:
    """Add ``--sampling``, ``--sampling-column`` and the repeatable ``--sampling-value``: the one declaration of the
    sampling flags, read by :func:`parse_sampling`."""
    from riseup.analysis import clustering

    parser.add_argument("--sampling", required=True, choices=list(clustering.SAMPLINGS),
                        help="How the label file's people were chosen: by category (case-control: no AMI or ARI; "
                             "each category's distribution over the clusters and its odds ratios), drawn from the "
                             "population (AMI and ARI on everyone read), or those a column of the clustering's split "
                             "marks (AMI and ARI on them).")
    parser.add_argument("--sampling-column", default=None, metavar="COLUMN",
                        help="With --sampling column: the column of the clustering's split file that marks them.")
    parser.add_argument("--sampling-value", action="append", default=None, metavar="VALUE",
                        help="With --sampling column: a value of that column marking a person; repeat it for each "
                             "value. Read as the column's type.")


def parse_sampling(sampling: str, column: str | None = None,
                   values: t.Sequence[str] | None = None) -> None | str | dict[str, t.Any]:
    """The sampling answer the flags give, as the task spec's ``representative`` holds one. **Pure.**

    ``case-control`` -> ``None``, ``population`` -> ``"all"``
    (``analysis.experiment.REPRESENTATIVE_ALL``), ``column`` ->
    ``{"column": column, "values": [...]}``, the values as text (in the order
    given, repeats dropped): :func:`plan_cluster_comparison` reads them as the
    split column's type.

    Raises
    ------
    ValueError
        An unknown name, a column form without its column or a value, or a
        column or value given to another form: bad arguments.
    """
    from riseup.analysis import clustering
    from riseup.analysis import experiment as base

    if sampling not in clustering.SAMPLINGS:
        raise ValueError(f"--sampling is one of {list(clustering.SAMPLINGS)}, got {sampling!r}")
    if sampling != clustering.SAMPLING_COLUMN:
        if column is not None or values:
            raise ValueError(f"--sampling-column and --sampling-value go with --sampling "
                             f"{clustering.SAMPLING_COLUMN}, not {sampling}")
        return None if sampling == clustering.SAMPLING_CASE_CONTROL else base.REPRESENTATIVE_ALL
    if not column or not values or any(v is None or str(v) == "" for v in values):
        raise ValueError(f"--sampling {clustering.SAMPLING_COLUMN} needs --sampling-column and at least one non-empty "
                         "--sampling-value")
    return {"column": str(column), "values": list(dict.fromkeys(str(v) for v in values))}


def sampling_arguments(representative: t.Any) -> list[str]:
    """The command line's sampling flags for an answer: the inverse of :func:`parse_sampling_arguments`. **Pure.**

    ``representative`` is ``None``, ``"all"``, a mapping ``{"column",
    "values"}`` or a ``models.tasks.spec.Representative``; each value is
    written as text (``str``), one ``--sampling-value`` each, and read back as
    the split column's type.
    """
    from riseup.analysis import clustering

    name = clustering.sampling_of(representative)
    if name != clustering.SAMPLING_COLUMN:
        return ["--sampling", name]
    if isinstance(representative, t.Mapping):
        column, values = representative["column"], representative["values"]
    else:
        column, values = representative.column, representative.values
    out = ["--sampling", name, "--sampling-column", str(column)]
    for value in values:
        out += ["--sampling-value", str(value)]
    return out


def parse_sampling_arguments(arguments: t.Sequence[str]) -> None | str | dict[str, t.Any]:
    """The answer :func:`sampling_arguments` wrote, read back through the flags' one declaration
    (:func:`add_sampling_arguments`, :func:`parse_sampling`)."""
    parser = argparse.ArgumentParser(add_help=False)
    add_sampling_arguments(parser)
    args = parser.parse_args(list(arguments))
    return parse_sampling(args.sampling, args.sampling_column, args.sampling_value)


def _value_of(text: str, column: pd.Series) -> t.Any:
    """``text`` read as the split column's value it names, its type native (bool, int, float or str), or ``None``
    where the column holds no such value."""
    from pandas.api import types

    held = [v for v in pd.unique(column.dropna())]
    if types.is_bool_dtype(column):
        wanted = {"true": True, "false": False}.get(text.strip().lower())
        found = [v for v in held if wanted is not None and bool(v) is wanted]
    elif types.is_numeric_dtype(column):
        try:
            number = float(text)
        except ValueError:
            return None
        found = [v for v in held if float(v) == number]
    else:
        found = [v for v in held if str(v) == text]
    if not found:
        return None
    value = found[0]
    return value.item() if hasattr(value, "item") else value


def _resolve_sampling(answer: t.Any, *, split: str | None, root, filesystem,
                      byte_budget) -> tuple[t.Any, pd.DataFrame | None]:
    """The answer with its column form's values read as the split column's type, and the split file it read
    (``None`` for the other answers, which read none).

    The split file is held to ``byte_budget`` whatever ``--force-full-read`` says, as every read of a split is
    (``split_files.read_frozen_split``: one row per person, so a file over the budget is not a split file), the
    planner's own read of the same split among them; force lifts the budget on the sources the clustering is
    planned from (``readers.clusters``)."""
    from riseup.models import schema
    from riseup.preprocessing.outcomes import split_files

    if answer is None or isinstance(answer, str):
        return answer, None
    if split is None:
        raise ComparisonRefused("--sampling column reads a column of the clustering's split, and this clustering was "
                                "run with no split (split: null): answer case-control or population")
    frame = split_files.read_frozen_split(root, split, filesystem=filesystem, byte_budget=byte_budget).frame
    column = answer["column"]
    if column == schema.CV_GROUP_KEY or column not in frame.columns:
        held = sorted(c for c in frame.columns if c != schema.CV_GROUP_KEY)
        raise ComparisonRefused(f"split {split!r} has no column {column!r} that marks people: its columns are {held}")
    values = []
    for text in answer["values"]:
        value = _value_of(text, frame[column])
        if value is None:
            shown = sorted({str(v) for v in pd.unique(frame[column].dropna())})
            more = f" and {len(shown) - 10:,} more" if len(shown) > 10 else ""
            raise ComparisonRefused(f"no one in split {split!r} holds {text!r} in column {column!r}; it holds "
                                    f"{shown[:10]}{more}")
        values.append(value)
    values = sorted(set(values), key=lambda v: (type(v).__name__, str(v)))
    return {"column": column, "values": values}, frame


# --- the plan ------------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class ClusterComparisonPlan:
    """A cluster comparison checked and its inputs read: what :func:`compare_clusters` writes from.

    Attributes
    ----------
    root, filesystem
        The dataset root and its filesystem.
    comparison_id : str
        ``cc-<16 hex>`` (``analysis.io.results.compute_cluster_comparison_id``).
    state : str
        ``complete`` where a record of that id is on the root, else ``absent``.
    directory : str or Path
        Where its record goes, ``analysis/<comparison_id>/``.
    record : dict
        The clustering experiment's record.
    clusters : riseup.experiments.readers.Clusters
        Its assignments on the side read, rebuilt.
    labelling : riseup.preprocessing.outcomes.labels.Labelling
        The label file as its gate read it.
    states : pandas.DataFrame
        The label file placed on the clustering's units (``pipeline.grouping_frame``).
    sampling : str
        The answer's name (``analysis.clustering.SAMPLINGS``).
    representative : None, str or dict
        The answer, its column form's values as the split column's type.
    reference_category : str or None
        Under case-control, the category the odds ratios read every other against; else ``None``.
    funnel : dict
        ``{"in_file", "clustered", "on_side"}``: people (``analysis.clustering.comparison_funnel``).
    rows : pandas.DataFrame
        The assignments of the file's people on the side read, every rung but a
        permutation control's, each key's ``representative`` flag the answer's.
    models : dict
        Each rung's model, by the rung's name in the spec.
    left_out : tuple of str
        The rungs not read: the permutation controls.
    bootstrap : dict
        The experiment's people-resampling interval: ``n``, ``seed``, ``alpha``.
    bytes_to_read : int
        What the comparison reads beyond planning the experiment again (which
        prices its own reads): the label file and each scoring round's
        predictions, priced against the byte budget before they are read.
    """

    root: t.Any
    filesystem: t.Any
    comparison_id: str
    state: str
    directory: t.Any
    record: dict
    clusters: t.Any
    labelling: t.Any
    states: pd.DataFrame
    sampling: str
    representative: t.Any
    reference_category: str | None
    funnel: dict[str, int]
    rows: pd.DataFrame
    models: dict[str, str | None]
    left_out: tuple[str, ...]
    bootstrap: dict[str, t.Any]
    bytes_to_read: int


def _evaluate_alpha() -> float:
    """The central interval every experiment's results were read at: ``analysis.experiment.evaluate``'s ``alpha``,
    which the experiment pipeline leaves at its default (so the comparison reads at the experiment's own)."""
    import inspect

    from riseup.analysis import experiment as evaluation

    return float(inspect.signature(evaluation.evaluate).parameters["alpha"].default)


def _price(root, record: t.Mapping[str, t.Any], labelling: str, *, filesystem, byte_budget: int | None,
           force_full_read: bool) -> int:
    """The label file's and the scoring rounds' predictions' bytes, refused over the byte budget (exit 2)."""
    from riseup.experiments import readers
    from riseup.models.io import runs
    from riseup.preprocessing.io import budget
    from riseup.preprocessing.outcomes import labels

    label_path = paths.join(root, labels.LABELS_DIRNAME, f"{labelling}.parquet")
    if not paths.exists(label_path, filesystem):
        raise ComparisonRefused(f"no label file {labelling!r} on this root (labels/{labelling}.parquet)")
    total = paths.size(label_path, filesystem)
    for run_id in readers.scoring_round_ids(record):
        where = paths.join(runs.run_dir(root, run_id), runs.PREDICTIONS_NAME)
        if paths.exists(where, filesystem):
            total += paths.size(where, filesystem)
    message = budget.refusal(total, force=force_full_read, budget=byte_budget, root=root,
                             hint="compare a smaller clustering, or raise the budget for this comparison")
    if message:
        raise budget.OverBudget(message)
    return int(total)


def plan_cluster_comparison(
    root: paths.StorePath,
    analysis_id: str,
    labelling: str,
    *,
    sampling: str,
    sampling_column: str | None = None,
    sampling_values: t.Sequence[str] | None = None,
    reference_category: str | None = None,
    filesystem=None,
    byte_budget: int | None = None,
    force_full_read: bool = False,
) -> ClusterComparisonPlan:
    """Every check of a cluster comparison, and the reads it makes; writes nothing (module docstring).

    Parameters
    ----------
    root : Path or str
        The dataset root the clustering was recorded on.
    analysis_id : str
        The clustering experiment (``ex-<16 hex>``).
    labelling : str
        The label file to compare with (``labels/<labelling>.parquet``).
    sampling, sampling_column, sampling_values
        How the file's people were chosen (:func:`parse_sampling`).
    reference_category : str, optional
        Under case-control, the category the odds ratios read every other
        against; by default the first category in the file's order that someone
        read holds (``analysis.clustering.default_reference``).
    filesystem, byte_budget, force_full_read
        As for every priced read.

    Raises
    ------
    ValueError
        Bad arguments: an id off its pattern, the sampling flags
        (:func:`parse_sampling`), a reference category outside case-control.
    budget.OverBudget
        The reads over the byte budget.
    ComparisonRefused
        No such experiment, or not a clustering one; the clustering's own
        labelling; no such label file, a value file, or one its catalogue does
        not seal; the root no longer giving the units the record was scored on
        (``readers.RecordMoved``) or the experiment no longer planning; a
        column form on a clustering with no split, a column the split lacks, a
        value no one holds; a reference category not in the file; no person of
        the file on the side read holding a category.
    """
    from riseup.analysis import clustering
    from riseup.analysis.io import results
    from riseup.experiments import pipeline, readers
    from riseup.models.tasks import support
    from riseup.models.tasks import units as task_units
    from riseup.preprocessing import schema as preprocessing_schema
    from riseup.preprocessing.io import budget
    from riseup.preprocessing.outcomes import labels

    if not results.EXPERIMENT_ID_PATTERN.fullmatch(str(analysis_id)):
        raise ValueError(f"--experiment-id names an experiment record, ex-<16 hex>; got {analysis_id!r}")
    answer = parse_sampling(sampling, sampling_column, sampling_values)
    if reference_category is not None and answer is not None:
        raise ValueError("--reference-category goes with --sampling case-control: the odds ratios it anchors are read "
                         "only there")
    try:
        record = results.read_record(root, analysis_id, filesystem=filesystem)
    except FileNotFoundError as error:
        raise ComparisonRefused(f"no experiment {analysis_id} on this root ({error})") from error
    if not readers.is_clustering(record):
        raise ComparisonRefused(f"experiment {analysis_id} is not a clustering: only a clustering's clusters are "
                                "compared with a label file")
    task_spec = (record.get("spec") or {}).get("task_spec") or {}
    if task_spec.get("labelling") == labelling:
        raise ComparisonRefused(f"{labelling!r} is the clustering's own labelling: its agreement with it is in the "
                                "experiment's own results, read under the task's own sampling answer")
    bytes_to_read = _price(root, record, labelling, filesystem=filesystem, byte_budget=byte_budget,
                           force_full_read=force_full_read)
    try:
        read = labels.read_labelling(root, labelling, filesystem=filesystem, byte_budget=byte_budget,
                                     force_full_read=force_full_read)
    except budget.OverBudget:
        raise
    except FileNotFoundError as error:
        raise ComparisonRefused(f"no label file {labelling!r} on this root ({error})") from error
    except ValueError as error:
        raise ComparisonRefused(f"label file {labelling!r} cannot be read: {error}") from error
    if read.kind != "state":
        raise ComparisonRefused(f"label file {labelling!r} holds a number per session, not categories: clusters are "
                                "compared with categories, so cut it into ranges first (python -m riseup.run.labels "
                                "... --bands), and compare with that file")
    try:
        found = readers.clusters(root, analysis_id, filesystem=filesystem, byte_budget=byte_budget,
                                 force_full_read=force_full_read)
    except budget.OverBudget:
        raise
    except readers.RecordMoved as error:
        raise ComparisonRefused(str(error)) from error
    except (ValueError, support.NotSupported) as error:
        raise ComparisonRefused(f"experiment {analysis_id} cannot be read again on this root: {error}") from error
    representative, split_frame = _resolve_sampling(answer, split=task_spec.get("split"), root=root,
                                                    filesystem=filesystem, byte_budget=byte_budget)
    states = pipeline.grouping_frame(root, labelling, found.units, level=found.level, filesystem=filesystem,
                                     byte_budget=byte_budget, force_full_read=force_full_read)
    holding = read.rows.loc[read.rows[preprocessing_schema.LABEL_STATE_COLUMN].notna().to_numpy(dtype=bool)]
    file_people = sorted(set(holding[preprocessing_schema.PARTICIPANT_ID_COLUMN].astype(str)))
    rows = found.rows.drop(columns=["task_set"])
    funnel, held = clustering.comparison_funnel(rows, states, file_people, level=found.level)
    in_category = held.loc[~held.isin([clustering.MIXED, clustering.UNLABELLED]).to_numpy(dtype=bool)]
    if in_category.empty:
        n_mixed = int((held == clustering.MIXED).sum())
        raise ComparisonRefused(
            f"no person of label file {labelling!r} on the side the clustering was read on holds a category: of its "
            f"{funnel['in_file']:,} people, {funnel['on_side']:,} were assigned there "
            f"({funnel['clustered']:,} people in all), {n_mixed:,} of them in two categories and "
            f"{len(held) - n_mixed:,} with a clustered unit the file gives no category: there is nothing to "
            "compare")
    if answer is None:
        if reference_category is not None and reference_category not in read.kept_states:
            raise ComparisonRefused(f"reference category {reference_category!r} is not one of label file "
                                    f"{labelling!r}'s: {list(read.kept_states)}")
        if reference_category is None:
            reference_category = clustering.default_reference(
                in_category.tolist(), states.attrs.get(clustering.CATEGORY_ORDER_ATTR))
    on_side = sorted(held.index)
    rows = rows.loc[rows[preprocessing_schema.PARTICIPANT_ID_COLUMN].astype(str).isin(on_side).to_numpy(dtype=bool)]
    flags = task_units.representative_flags(on_side, representative, split_frame)
    rows = rows.assign(representative=rows[preprocessing_schema.PARTICIPANT_ID_COLUMN].astype(str).map(flags)
                       .fillna(False).astype(bool).to_numpy()).reset_index(drop=True)
    comparison_id = results.compute_cluster_comparison_id(
        analysis_id=analysis_id, labelling=labelling, label_source_version=read.label_source_version,
        representative=representative, reference_category=reference_category)
    spec = record.get("spec") or {}
    rungs = spec.get("rungs") or {}
    return ClusterComparisonPlan(
        root=root, filesystem=filesystem, comparison_id=comparison_id,
        state="complete" if results.cluster_comparison_exists(root, comparison_id, filesystem=filesystem)
        else "absent",
        directory=results.analysis_dir(root, comparison_id), record=record, clusters=found, labelling=read,
        states=states, sampling=clustering.sampling_of(representative), representative=representative,
        reference_category=reference_category, funnel=funnel, rows=rows,
        models={str(name): (body or {}).get("model") for name, body in rungs.items()},
        left_out=tuple(sorted(readers._controls(record))),
        bootstrap={"n": int(found.bootstrap_n), "seed": int(found.seed),
                   "alpha": float((spec.get("bootstrap") or {}).get("alpha", _evaluate_alpha()))},
        bytes_to_read=bytes_to_read)


# --- the comparison -----------------------------------------------------------------------------------------


def compare_clusters(plan: ClusterComparisonPlan, *, overwrite: bool = False,
                     created: str | None = None) -> tuple[dict[str, t.Any], t.Any]:
    """Read every rung's clusters against the label file under the plan's sampling answer, and write the record.

    Each rung and fold: ``analysis.clustering.overlap`` (through
    ``grouping_readings``, with the experiment's people-resampling interval);
    laid out by ``analysis.clustering.comparison_record``; written by
    ``analysis.io.results.write_cluster_comparison``, the one writer of
    ``analysis/``. Nothing else is written.

    Parameters
    ----------
    plan : ClusterComparisonPlan
    overwrite : bool
        Write a comparison already recorded again (its record removed first).
    created : str, optional
        The record's ``created`` (ISO 8601, UTC); now when ``None``.

    Returns
    -------
    (record, directory) : tuple

    Raises
    ------
    analysis.io.results.ClusterComparisonExists
        A comparison already recorded, without ``overwrite`` (one written
        since the plan was made, too).
    """
    from riseup.analysis import clustering
    from riseup.analysis.io import results
    from riseup.models.io import runs

    found = plan.clusters
    reading = clustering.grouping_readings(
        plan.rows, plan.states, labelling=plan.labelling.name, level=found.level, representative=plan.representative,
        target_kind=found.target_kind, bootstrap_n=plan.bootstrap["n"], seed=plan.bootstrap["seed"],
        alpha=plan.bootstrap["alpha"], reference_category=plan.reference_category)
    laid = clustering.comparison_record(reading, models=plan.models, left_out=plan.left_out)
    record = plan.record
    source = record.get("spec_source") or {}
    task_spec = (record.get("spec") or {}).get("task_spec") or {}
    out = {
        "comparison_id": plan.comparison_id,
        "kind": results.CLUSTER_COMPARISON_KIND,
        "created": created or datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="microseconds"),
        "analysis_id": found.analysis_id,
        "task": source.get("task_preset") or task_spec.get("question"),
        "experiment": source.get("description"),
        "protocol": found.protocol,
        "units_hash": (record.get("units") or {}).get("units_hash"),
        "labelling": plan.labelling.name,
        "label_source_version": plan.labelling.label_source_version,
        "labelling_mode": plan.labelling.mode,
        "sampling": plan.sampling,
        "representative": plan.representative,
        "reference_category": plan.reference_category,
        "side": results.CLUSTER_COMPARISON_SIDES[found.protocol],
        "funnel": dict(plan.funnel),
        **laid,
        "bootstrap": dict(plan.bootstrap),
        "software": {"code_version": runs.code_version(), "packages": runs.package_versions()},
    }
    directory = results.write_cluster_comparison(plan.root, out, overwrite=overwrite, filesystem=plan.filesystem)
    return out, directory
