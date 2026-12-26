"""THE results store: ``<root>/analysis/<analysis_id>/``.

Two kinds of directory live here. An **analysis** of runs
(``evaluate.evaluate_run``; id ``an-…``) holds ``manifest.json`` and
``results.parquet``. An **experiment record** (``experiment.evaluate`` via the
experiment runner; id ``ex-…``) holds ``record.json`` -- the experiment spec as
run, the units record, the run id of every (rung, round) -- beside
``results.parquet`` (``models.schema.experiment_result_columns`` of the task's
target kind) and ``paired.parquet`` (``paired_columns``) and, for a task with a
positive class, ``balance.parquet`` (``BALANCE_COLUMNS``: the calendar inputs, case minus
controls, in every reading), and, when a rung has a search record,
``trials.parquet`` (``EXPERIMENT_TRIALS_COLUMNS``): leaderboard (a), every
trial of every rung's searches with its scores on the selection data, the
chosen marked (``analysis.leaderboard.trials_table``). ``results.parquet`` is leaderboard
(b): every rung at its chosen setting, under ``single_split`` on both scored
subsets (its ``task_set`` column). ``record.json`` is written last, so its
presence says the record is complete.

A third kind, a **cluster comparison** (id ``cc-…``,
``riseup.experiments.cluster_comparisons``), holds one file, ``record.json``:
a finished clustering experiment's clusters read against a label file chosen
afterwards, under that file's own answer to how its people were chosen. Its
keys are :data:`CLUSTER_COMPARISON_FIELDS`, checked by
:func:`assert_cluster_comparison` on every write and read. **Nothing that
chooses reads one**: :func:`list_experiments`, which every leaderboard and
overall choice lists records by, matches ``ex-`` ids only.

One writer per directory, as ``io/canonical`` and ``io/features`` are for their
stores. Mirrors ``models/io/runs.py`` deliberately: an ``analysis_id`` is a
content hash of what was analysed, for the same reason a ``run_id`` is -- two
analyses of the same runs under the same labelling are the same analysis, and
nothing but a hash can say so.

🛑 **This is the only thing in the system that is a candidate for leaving the
Workbench**. ``runs/`` is individual-level; a results table is aggregate.
That does not make it exportable -- an export step holds every stratum to the
floor the dataset declares (``DisclosureFloor``, ``canonical.dataset_disclosure_floor``),
which is why ``n_participants`` is a required column and not an optional one.
"""

from __future__ import annotations

import io as _io
import json
import re
import typing as t

import pandas as pd

from riseup.models import schema
from riseup.models.io import runs
from riseup.preprocessing.io import paths

__all__ = [
    "ANALYSIS_DIR",
    "BALANCE",
    "CLUSTER_COMPARISON_FIELDS",
    "CLUSTER_COMPARISON_FUNNEL",
    "CLUSTER_COMPARISON_ID_PATTERN",
    "CLUSTER_COMPARISON_KIND",
    "CLUSTER_COMPARISON_SIDES",
    "ClusterComparisonExists",
    "EXPERIMENT_ID_PATTERN",
    "Experiment",
    "IDENTITY_FIELDS",
    "OPTIONAL_IDENTITY_FIELDS",
    "MANIFEST",
    "NOVELTY_TABLES",
    "PAIRED",
    "RECORD",
    "REQUIRED_RECORD_FIELDS",
    "RESULTS",
    "TRIALS",
    "compute_analysis_id",
    "compute_experiment_id",
    "analysis_dir",
    "assert_cluster_comparison",
    "cluster_comparison_exists",
    "cluster_comparison_names",
    "compute_cluster_comparison_id",
    "experiment_exists",
    "list_cluster_comparisons",
    "list_experiments",
    "novelty_columns",
    "read_cluster_comparison",
    "read_experiment",
    "read_novelty_table",
    "read_record",
    "read_results",
    "record_target_kind",
    "remove_experiment",
    "stamp_experiment_id",
    "write_cluster_comparison",
    "write_experiment",
    "write_results",
]

ANALYSIS_DIR: str = paths.ANALYSIS_DIRNAME
MANIFEST: str = "manifest.json"
RESULTS: str = "results.parquet"
RECORD: str = "record.json"
PAIRED: str = "paired.parquet"
BALANCE: str = "balance.parquet"
TRIALS: str = "trials.parquet"
#: A novelty experiment's own tables beside leaderboard (b): each one's
#: name -> its file, ``novelty_<name>.parquet``; their columns are ``analysis.novelty.readings``' with ``rung``.
#: The readings' four, then the diagnostics' seven (``analysis.novelty.diagnostics``;
#: ``alarm_profile``, appended).
NOVELTY_TABLES: tuple[str, ...] = ("measures", "comparisons", "readings", "aligned", "curve", "posthoc", "contrasts",
                                   "aligned_outputs", "calendar", "rounds", "replication", "null_max", "alarm_profile")

#: An experiment id: ``ex-`` and 16 hex characters.
EXPERIMENT_ID_PATTERN: re.Pattern[str] = re.compile(r"^ex-[0-9a-f]{16}$")

#: What an experiment record must hold before it is written. ``spec`` is the
#: experiment spec as run (overrides applied); ``units`` is
#: ``tasks.support.TaskUnits.record()`` (task spec and its hash, labelling,
#: the split's fingerprints, the units hash, the counts); ``cohort`` names the
#: dataset (``dataset_description.json``'s ``Acronym``); ``runs`` maps each
#: rung to its rounds' run ids. ``compare`` reads the first three.
REQUIRED_RECORD_FIELDS: tuple[str, ...] = ("spec", "units", "cohort", "runs")

#: The fields an experiment id is a hash of: **what was asked, of which data**.
#: Everything else in a record (the run ids, timings, the command) describes how
#: it was answered; the run ids follow from these, and a re-scoring of the same
#: predictions is the same experiment.
IDENTITY_FIELDS: tuple[str, ...] = ("spec", "units", "cohort")

#: Fields the id also hashes **when the record holds them and they are not null**.
#: ``units`` is the record of the *unmatched* units (every fit reads them), so the
#: matched sets -- the matched task spec's hash, the sets' fingerprint, the
#: matched units' hash -- live in ``matched_units``. A task that reads matched
#: sets is a different question from one that does not, and another set of
#: matched sets is other data. ``canonical_build_id`` is the build of the
#: canonical tables the experiment read when that build recorded itself as
#: finished, ``unfinished_build_id`` the build it read when it never did (held
#: only then), both as ``models.io.runs.read_build`` reads them (a novelty
#: experiment reads a finished build only, ``canonical.complete_build_id``), and
#: ``inputs`` what each rung read, by rung (each feature set's ``config.json``,
#: the covariates' and the participants file's content versions, a network's
#: channels; for an ``apply`` experiment, each application's kept model,
#: decision rule and inputs): the same spec over a rebuilt root, or over a
#: feature set swept again with other settings, is another experiment. A
#: record without them (an unknown build; one written before they were
#: hashed) keeps the id it had (``docs/developer/models/developer-guide/identity.md``).
OPTIONAL_IDENTITY_FIELDS: tuple[str, ...] = ("matched_units", "canonical_build_id", "unfinished_build_id", "inputs")


def compute_analysis_id(
    *, run_ids: t.Sequence[str], labelling_id: str | None, metrics: t.Sequence[str]
) -> str:
    """The deterministic id for one analysis.

    Run ids are sorted before hashing: comparing runs A and B is the same
    analysis as comparing B and A, and an id that said otherwise would produce
    two directories holding one result. The hash is the run store's one rule,
    ``models.io.runs.h16``.
    """
    return "an-" + runs.h16({
        "run_ids": sorted(str(r) for r in run_ids),
        "labelling_id": labelling_id,
        "metrics": sorted(str(m) for m in metrics),
    })


def analysis_dir(root: paths.StorePath, analysis_id: str) -> paths.StorePath:
    """The directory one analysis writes, without creating it."""
    if not schema.ID_PATTERN.fullmatch(analysis_id):
        raise ValueError(f"{analysis_id!r} must match {schema.ID_PATTERN.pattern}")
    return paths.join(root, ANALYSIS_DIR, analysis_id)


def write_results(
    root: paths.StorePath,
    analysis_id: str,
    df: pd.DataFrame,
    *,
    manifest: dict | None = None,
    filesystem: "t.Any | None" = None,
) -> paths.StorePath:
    """Write ``results.parquet`` and its manifest, validating the table first.

    The gate runs before any bytes are written, the order every store in this
    repository uses.
    """
    schema.assert_results(df)
    directory = analysis_dir(root, analysis_id)

    body = {"analysis_id": analysis_id, **(manifest or {})}
    paths.write_bytes(
        paths.join(directory, MANIFEST),
        json.dumps(body, indent=2, sort_keys=True).encode("utf-8"),
        filesystem,
    )

    import io as _io

    buffer = _io.BytesIO()
    df.to_parquet(buffer, index=False)
    paths.write_bytes(paths.join(directory, RESULTS), buffer.getvalue(), filesystem)
    return directory


def read_results(
    root: paths.StorePath,
    analysis_id: str,
    *,
    validate: bool = True,
    filesystem: "t.Any | None" = None,
) -> pd.DataFrame:
    """Read one analysis's results back."""
    import io as _io

    path = paths.join(analysis_dir(root, analysis_id), RESULTS)
    if not paths.exists(path, filesystem):
        raise FileNotFoundError(f"no results for analysis {analysis_id!r} at {path}")
    df = pd.read_parquet(_io.BytesIO(paths.read_bytes(path, filesystem)))
    if validate:
        schema.assert_results(df)
    return df


# --- experiment records -----------------------------------------------------------


class Experiment(t.NamedTuple):
    """One experiment as read back: its record, results table, paired differences, balance report and trials.

    ``balance`` is ``None`` for an experiment without one (a task with no
    positive class, whose record's ``balance`` says why, or a record written
    before the report existed); ``trials``
    (leaderboard (a)) for one in which no rung chose among trials.
    """

    record: dict
    results: pd.DataFrame
    paired: pd.DataFrame
    balance: pd.DataFrame | None = None
    trials: pd.DataFrame | None = None

    @property
    def analysis_id(self) -> str:
        return str(self.record["analysis_id"])


def compute_experiment_id(record: t.Mapping[str, t.Any]) -> str:
    """``"ex-"`` + 16 hex characters: a content hash of the record's :data:`IDENTITY_FIELDS`.

    Two experiments asking the same question of the same units are one
    experiment, whichever runs produced their predictions; a changed metric,
    bootstrap setting, protocol or rung (all in ``spec``) is another, and so is
    a task that reads matched sets, or other matched sets, another build of the
    canonical tables or other inputs (:data:`OPTIONAL_IDENTITY_FIELDS`, hashed
    when present and not null). The hash is the run store's one rule,
    ``models.io.runs.h16``.

    Raises
    ------
    ValueError
        A record missing one of :data:`REQUIRED_RECORD_FIELDS`.
    """
    _check_record(record)
    fields = {k: record[k] for k in IDENTITY_FIELDS}
    fields.update({k: record[k] for k in OPTIONAL_IDENTITY_FIELDS if record.get(k) is not None})
    return "ex-" + runs.h16(fields)


def _check_record(record: t.Mapping[str, t.Any]) -> None:
    missing = [k for k in REQUIRED_RECORD_FIELDS if k not in record]
    if missing:
        raise ValueError(
            f"an experiment record needs {list(REQUIRED_RECORD_FIELDS)}; missing {missing}")


def record_target_kind(record: t.Mapping[str, t.Any]) -> str:
    """The target kind of an experiment record's task: its ``units`` record's ``target_kind``.

    ``tasks.support.TaskUnits.record`` writes it only off the ``classes``
    default, so a classification record keeps its
    ``analysis_id``: absent means ``"classes"``. The kind decides which
    columns the results and paired tables carry
    (``models.schema.experiment_result_columns``), so the store reads it from
    the record and checks the tables against it, never the reverse: a table's
    columns are no evidence of its kind.

    Raises
    ------
    ValueError
        A record without its ``units``, or one naming a kind not built.
    """
    units = record.get("units")
    if not isinstance(units, t.Mapping):
        raise ValueError("an experiment record needs its units record, which names the task's target kind")
    kind = str(units.get("target_kind", "classes"))
    schema.result_count_columns(kind)  # refuses a kind not built
    return kind


def experiment_exists(root: paths.StorePath, analysis_id: str, *, filesystem: "t.Any | None" = None) -> bool:
    """Whether a complete record (its ``record.json``) is on disk."""
    return paths.exists(paths.join(analysis_dir(root, analysis_id), RECORD), filesystem)


def remove_experiment(root: paths.StorePath, analysis_id: str, *, filesystem: "t.Any | None" = None) -> bool:
    """Remove one experiment's record and tables, ``analysis/<analysis_id>/``; whether there was a record.

    For an experiment redone that now has nothing to record (an ``apply``
    experiment whose kept models may be scored over nobody): the record of an
    earlier run under the same id would contradict it. Nothing is removed
    where no record is on disk.
    """
    if not experiment_exists(root, analysis_id, filesystem=filesystem):
        return False
    paths.remove_tree(analysis_dir(root, analysis_id), filesystem)
    return True


def _parquet_bytes(df: pd.DataFrame) -> bytes:
    buffer = _io.BytesIO()
    df.to_parquet(buffer, index=False)
    return buffer.getvalue()


def stamp_experiment_id(tables: t.Mapping[str, pd.DataFrame | None],
                        analysis_id: str) -> dict[str, pd.DataFrame | None]:
    """Each of an experiment's tables with every row's ``analysis_id`` set to the experiment's id.

    The scoring leaves the id ``"pending"`` (``analysis.experiment.PENDING_ANALYSIS_ID``: ``experiment.evaluate``
    and ``analysis.balance.balance`` run before the record, which the id hashes, is complete). The one stamp, for
    the tables :func:`write_experiment` writes and for those an experiment's run returns, so both hold the id the
    files are named by. A table given as ``None`` stays ``None``.

    Raises
    ------
    SchemaError
        A table carrying another experiment's id.
    """
    from riseup.analysis.experiment import PENDING_ANALYSIS_ID  # its one definition, beside the evaluate that writes it

    stamped: dict[str, pd.DataFrame | None] = {}
    for table, frame in tables.items():
        if frame is None:
            stamped[table] = None
            continue
        ids = set(frame["analysis_id"].unique()) - {PENDING_ANALYSIS_ID, analysis_id}
        if ids:
            raise schema.SchemaError(f"{table} carries another experiment's id: {sorted(ids)}")
        stamped[table] = frame.assign(analysis_id=analysis_id).astype({"analysis_id": "string"})
    return stamped


def write_experiment(
    root: paths.StorePath,
    analysis_id: str,
    record: t.Mapping[str, t.Any],
    results: pd.DataFrame,
    paired: pd.DataFrame,
    *,
    balance: pd.DataFrame | None = None,
    trials: pd.DataFrame | None = None,
    overwrite: bool = False,
    filesystem: "t.Any | None" = None,
    novelty: t.Mapping[str, pd.DataFrame] | None = None,
) -> paths.StorePath:
    """Write one experiment record: ``results.parquet``, ``paired.parquet``, ``balance.parquet``, ``trials.parquet``,
    a novelty experiment's tables (``novelty``: :data:`NOVELTY_TABLES`, each ``novelty_<name>.parquet``, its
    columns checked against :func:`novelty_columns`), then ``record.json``.

    ``analysis_id`` must be :func:`compute_experiment_id` of ``record``, so the
    directory name says what is inside. Every table is stamped with it
    (:func:`stamp_experiment_id`) and gated before any byte is written: the results and paired tables with the
    task's target kind (:func:`record_target_kind`), so a value task's carry no
    class counts. ``balance`` (``BALANCE_COLUMNS``) is
    written when given; an overwrite without one removes a stale one. ``trials``
    (``EXPERIMENT_TRIALS_COLUMNS``, leaderboard (a)) the same. The record is written last: a directory without one is an
    interrupted write, and :func:`experiment_exists` says no.

    Raises
    ------
    ValueError
        A record missing a required field, an id that is not the record's, an
        existing record without ``overwrite``, or a target kind not built.
    SchemaError
        A table off its contract (its kind's included), carrying another
        experiment's id, a balance table beside a task without classes, or a
        results row marked ``unmarked``: an experiment's leaderboard (b) is
        marked by its overall choice.
    """
    expected = compute_experiment_id(record)
    if analysis_id != expected:
        raise ValueError(
            f"analysis_id {analysis_id!r} is not this record's ({expected!r}); an experiment's "
            "directory is named by what it holds")
    kind = record_target_kind(record)
    if balance is not None and kind != "classes":
        raise schema.SchemaError(
            f"balance: a {kind!r} task has no balance report (it compares a positive class with the rest), so its "
            "record holds no balance table")
    if experiment_exists(root, analysis_id, filesystem=filesystem) and not overwrite:
        raise ValueError(
            f"experiment {analysis_id!r} is already recorded; pass overwrite=True to replace it")
    stamped = stamp_experiment_id({"results": results, "paired": paired, "balance": balance, "trials": trials},
                                  analysis_id)
    results, paired, balance, trials = (stamped[name] for name in ("results", "paired", "balance", "trials"))
    schema.assert_experiment_results(results, target_kind=kind)
    from riseup.analysis.experiment import UNMARKED  # its one definition, beside the evaluate that writes it

    unmarked = sorted(set(results.loc[(results["role"] == UNMARKED) | (results["choice"] == UNMARKED), "rung"]))
    if unmarked:
        raise schema.SchemaError(
            f"results: rung(s) {unmarked} are {UNMARKED!r}; an experiment record's leaderboard (b) is marked by its "
            "overall choice (analysis.experiment.evaluate with marks), and unmarked rows come from scoring outside "
            "an experiment")
    schema.assert_paired(paired, target_kind=kind)
    if balance is not None:
        schema.assert_balance(balance)
    if trials is not None:
        schema.assert_experiment_trials(trials)

    novelty = dict(novelty or {})
    unknown = sorted(set(novelty) - set(NOVELTY_TABLES))
    if unknown:
        raise schema.SchemaError(f"novelty table(s) {unknown}: a novelty record's tables are {list(NOVELTY_TABLES)}")
    for name, frame in novelty.items():
        if list(frame.columns) != novelty_columns(name):
            raise schema.SchemaError(f"novelty_{name}: columns must be exactly {novelty_columns(name)}, got "
                                     f"{list(frame.columns)}")

    directory = analysis_dir(root, analysis_id)
    for name in NOVELTY_TABLES:
        where = paths.join(directory, f"novelty_{name}.parquet")
        if name in novelty:
            paths.write_bytes(where, _parquet_bytes(novelty[name]), filesystem)
        else:
            paths.remove_file(where, filesystem)  # an overwrite must not leave a stale table
    paths.write_bytes(paths.join(directory, RESULTS), _parquet_bytes(results), filesystem)
    paths.write_bytes(paths.join(directory, PAIRED), _parquet_bytes(paired), filesystem)
    for name, frame in ((BALANCE, balance), (TRIALS, trials)):
        where = paths.join(directory, name)
        if frame is not None:
            paths.write_bytes(where, _parquet_bytes(frame), filesystem)
        else:
            paths.remove_file(where, filesystem)  # an overwrite must not leave a stale table
    body = {"analysis_id": analysis_id, **dict(record)}
    paths.write_bytes(
        paths.join(directory, RECORD),
        json.dumps(body, indent=2, sort_keys=True, default=str).encode("utf-8"),
        filesystem,
    )
    return directory


def novelty_columns(name: str) -> list[str]:
    """A novelty table's columns (:data:`NOVELTY_TABLES`): ``analysis.novelty.readings``' or
    ``analysis.novelty.diagnostics``' (``TABLE_COLUMNS``), and ``rung``."""
    from riseup.analysis.novelty import diagnostics, measures, readings

    columns = {"measures": measures.MEASURE_COLUMNS, "comparisons": measures.COMPARISON_COLUMNS,
               "readings": readings.READING_COLUMNS,
               "aligned": ["task_set", "offset_days", "mean_score", "ci_low", "ci_high", "n"],
               "curve": measures.CURVE_COLUMNS,
               "posthoc": readings.POSTHOC_COLUMNS}
    columns.update(diagnostics.TABLE_COLUMNS)
    if name not in columns:
        raise ValueError(f"a novelty table is one of {list(NOVELTY_TABLES)}, got {name!r}")
    return [*columns[name], "rung"]


def read_novelty_table(root: paths.StorePath, analysis_id: str, name: str, *,
                       filesystem: "t.Any | None" = None) -> pd.DataFrame | None:
    """A novelty experiment's table ``name`` (:data:`NOVELTY_TABLES`), or ``None`` when the record holds none (a record
    written before the table existed, ``alarm_profile`` among them).

    A table written before some of its columns existed (``analysis.novelty.diagnostics.ADDED_COLUMNS``: its columns
    are :func:`novelty_columns` less some of those, in order) is returned with every column, the missing ones NaN, so
    a reader never mistakes an old record for a new one's numbers; a ``--rescore`` rewrites it whole. Any other column
    list is refused, and so is a table holding the random-alarm check (``diagnostics.CHANCE_RANDOM_TABLES``) or the
    within-person reference (``diagnostics.WITHIN_PERSON_TABLES``) of a record whose own is not today's form
    (``diagnostics.check_chance_random_form``, ``diagnostics.check_within_person_form``)."""
    from riseup.analysis.novelty import diagnostics

    where = paths.join(analysis_dir(root, analysis_id), f"novelty_{name}.parquet")
    if not paths.exists(where, filesystem):
        return None
    checks = [check for check, tables in ((diagnostics.check_chance_random_form, diagnostics.CHANCE_RANDOM_TABLES),
                                          (diagnostics.check_within_person_form, diagnostics.WITHIN_PERSON_TABLES))
              if name in tables]
    if checks:
        _check_forms(read_record(root, analysis_id, filesystem=filesystem), f"novelty_{name}", checks)
    frame = pd.read_parquet(_io.BytesIO(paths.read_bytes(where, filesystem)))
    columns = novelty_columns(name)
    got = list(frame.columns)
    if got == columns:
        return frame
    added = diagnostics.ADDED_COLUMNS.get(name, ())
    lacking = [c for c in columns if c not in got]
    if added and lacking and set(lacking) <= set(added) and got == [c for c in columns if c in got]:
        return frame.reindex(columns=columns)
    before = f", or those less some of {list(added)} (a table written before them)" if added else ""
    raise schema.SchemaError(f"novelty_{name}: columns must be exactly {columns}{before}")


def _check_forms(record: t.Mapping[str, t.Any], table: str, checks: t.Sequence[t.Callable[..., None]]) -> None:
    """``analysis.novelty.diagnostics``' checks of the form a record's measures were written in (``checks``), a refusal
    a :class:`SchemaError` (a table off its contract): the one rule, read where a table holding those measures is
    read."""
    try:
        for check in checks:
            check(record, table)
    except ValueError as error:
        raise schema.SchemaError(str(error)) from error


def read_experiment(
    root: paths.StorePath,
    analysis_id: str,
    *,
    validate: bool = True,
    filesystem: "t.Any | None" = None,
) -> Experiment:
    """Read one experiment record: what was asked, what was chosen, and the tables of scores.

    An *experiment* answers one question of a study (a label file, read on
    the people of a split) by training and scoring several models on the
    same windows, and usually choosing one of them. Run with
    ``python -m riseup.run.experiment`` or ``riseup.experiments.run``, it
    writes its *experiment record* into the dataset folder, under
    ``analysis/<analysis_id>/``: ``record.json``, which says what was asked
    and what was chosen, beside the tables of what was found. This
    function reads the four tables every experiment can write: the
    *results table* gives every model's scores with their intervals; the
    *paired differences* give each pair of models' difference in score; the
    *balance table* says how far apart the cases and controls sit on inputs
    other than the wearable data; the *trials table* lists every setting a
    search tried. Some kinds of experiment add tables of their own, which
    it does not read.

    Use it to work with an experiment's numbers in Python. To find the
    experiment, rather than type its id,
    ``riseup.experiments.recorded_task_nodes`` lists the questions
    experiments were run on and ``riseup.experiments.experiments_view`` the
    experiments of one question, with their protocol and what each chose
    (Examples); ``riseup.experiments.headline`` picks from the results table
    the rows a reader is shown first.

    Every read is checked, and a table that fails is refused, never
    repaired. The record says which kind of label the task reads
    (categories, numbers, or none, for a clustering with no label file):
    the results table and the paired differences must carry that kind's
    people counts, and each table every one of its columns. A table that
    lacks a column, such as one written by an
    earlier release of RISE UP, is refused with the advice to rescore the
    experiment: ``python -m riseup.run.experiment`` with ``--rescore``
    rewrites the record from the experiment's finished rounds and never
    trains a model again. ``validate`` adds the full checks of each table.

    Parameters
    ----------
    root : str or pathlib.Path
        The dataset folder: the one holding ``analysis/``. A cloud location
        such as ``"gs://bucket/study"`` needs ``filesystem``; without it, it
        is refused.
    analysis_id : str
        The experiment's id, ``"ex-"`` followed by 16 hexadecimal digits:
        the name of its folder under ``analysis/``, as
        ``riseup.experiments.list_experiments`` and
        ``riseup.experiments.experiments_view`` give it.
    validate : bool, default True
        Check each table in full once read: exactly its columns, in order,
        with their types; no missing value where one is required; no two
        rows for the same cell; no interval whose lower bound is above its
        upper; no negative count; only the values each column allows (the
        ``role`` and ``choice`` of the results table, below, one of each per
        model). With ``False``, each table is only cast to its column types
        after the checks every read makes (all those under Raises but the
        one marked "with ``validate``").
    filesystem : pyarrow.fs.FileSystem, optional
        The filesystem holding ``root``, for a folder in cloud storage. By
        default, the local disk.

    Returns
    -------
    Experiment
        A named tuple with these attributes:

        - ``record``: ``record.json``, as a dict (below);
        - ``results``: the results table, a pandas DataFrame (below);
        - ``paired``: the paired differences, a pandas DataFrame (below),
          empty for a clustering, whose models' clusters are not compared
          with each other;
        - ``balance``: the balance table, a pandas DataFrame (below), or
          ``None`` for a task without a positive group (a file of numbers,
          more than two groups, a clustering with no label file), whose
          record's ``balance`` says why;
        - ``trials``: the trials table, a pandas DataFrame (below), or
          ``None`` when no model of the experiment searched among settings;
        - ``analysis_id``: the experiment's id, read from the record.

        The record holds these keys, among others that record how the
        experiment ran, for RISE UP's own readers:

        - ``analysis_id``: the experiment's id;
        - ``spec``: the experiment spec as run, in the form its id is
          computed from: its task under ``task_spec``, and each value the
          spec left to RISE UP written out (such as ``refit``);
        - ``spec_source``: the spec as given: its ``description``, its
          ``task`` as written, and that task's name (``task_preset``);
        - ``units``: what the task read: its label file's fingerprint
          (``label_source_version``) and that of the categories kept
          (``labelling_id``), the split's fingerprints, the number of folds
          (``n_folds``), and the people and windows of each fold and group
          (``counts``);
        - ``cohort``: the ``Acronym`` of the folder's
          ``dataset_description.json``; ``canonical_build_id``: the build
          of the canonical tables read, or ``None`` where the folder records
          no finished build of them; ``unfinished_build_id``, present only
          when the build read never recorded itself as finished (the build
          stopped after writing its tables): that build's id; ``inputs``:
          what each model read,
          such as each feature set's settings, from its ``config.json``;
        - ``runs``: for each model, one entry per round: under nested
          cross-validation, the folds it was trained on (``fit_parts``),
          chose on (``select_part``) and was scored on (``evaluate_part``),
          which are empty otherwise (under a single split ``subsets`` names
          the sets instead); then the settings it tried and the one
          chosen, its rounds' folders under ``runs/`` (``run_id``,
          ``rounds``), and whether it finished (``state``);
        - ``overall_choice``, in an experiment that chooses: the model
          chosen (``chosen``), among which (``among``), on which metric
          (``target``) and data (``selection_data``), with its score there
          (``score``), the models tied with it (``tied``), each round's own
          choice (``per_round``) and every model's scores (``rungs``);
          ``final_round``, under nested cross-validation, says what the
          kept model is; ``described``, in a descriptive experiment, lists
          the models, of which none is chosen;
        - ``kept``: where each model's kept copy is, with the rule it
          decides by;
        - ``controls``, ``control_readings``, ``control_flags`` and
          ``permutation_p_values``, when a model has a permutation control:
          which models are controls, and which model each copies; then, on
          each set scored, a reading of each control and the permutation
          p-value of each model a control copies. Both read one metric,
          named in each entry's ``metric``: the AUROC for a task of two
          groups, its macro average of one group against the rest for more
          than two, the concordance (Harrell's C) for a file of numbers, all
          three with chance at 0.5, and the AMI for a clustering, with
          chance at 0. They read it on the unmatched reading, as the mean
          over the folds, in the ``all`` stratum (for the AMI, in
          ``representative`` where the task names a representative sample
          by a column of the split). A control's reading is a two-sided t
          test of its draws' mean against chance, at 5 % divided among the
          readings (one per control and set scored), ``flagged`` when the
          mean is off chance on either side; ``control_flags`` lists the
          readings flagged. A p-value entry gives ``value`` (the
          copied model's own score on the metric), ``n_draws`` (B),
          ``n_reaching`` (b, the draws scoring at least as high),
          ``p_value`` ((b + 1) / (B + 1)) and ``p_floor`` (1 / (B + 1), the
          smallest p-value B draws can give);
        - ``balance``: the inputs the balance table describes, or, under
          ``none``, why there is no balance table;
        - ``clustering`` and ``groupings``, for a clustering: how each
          model's clusters were read in each round, and the label files the
          experiment reads its clusters against;
        - ``ties``: each round in which a search's best settings tied;
        - ``code_version`` and ``packages``: the RISE UP commit and the
          versions of the packages that computed the numbers.

        The results table has one row per model, fold, set, stratum,
        reading and metric, with these columns (a task of numbers, or a
        clustering with no label file, has no ``n_positive`` and no
        ``n_negative``):

        - ``analysis_id``: the experiment's id;
        - ``rung``: the model, by the name the spec's ``rungs`` gives it.
          A model run with several seeds has a row per seed,
          ``<name>@seed<k>``, and their mean, ``<name>@seeds``; a
          permutation control's draws are its seeds. Under nested
          cross-validation, ``overall_choice@rounds`` is the procedure's
          row: each round's evaluation fold scored by the model that round
          chose;
        - ``role``: ``learner`` (a model that reads inputs), ``reference``
          (a trivial baseline, which reads no input), ``control`` (a
          permutation control) or ``overall_choice`` (the procedure's
          row);
        - ``choice``: ``chosen`` (the experiment's choice: under a single
          split the chosen model's rows, under nested cross-validation the
          procedure's; in a kind of experiment that chooses within each
          group of models, each group's choice, none of them an overall
          choice), ``chosen_on_its_evaluation_parts`` (under nested
          cross-validation, the model with the best mean score over the
          rounds' model-selection data, on its own rows: it was chosen on
          folds that are also its evaluation folds, so its score there
          flatters it), ``not_chosen``, ``not_competing`` (a permutation
          control, or a model the spec's ``choose_among`` leaves out) or
          ``no_choice`` (nothing was chosen: a descriptive experiment, or
          one in which no competing model could be scored on the
          model-selection data);
        - ``fold``: the fold scored, as text: ``"0"`` to one less than the
          number of folds under nested cross-validation, each scored by the
          round that held it out; ``"0"`` under a single split and in a
          descriptive experiment, which have one round; ``"all"`` for the
          folds together: the mean of their values, or the total of a
          count;
        - ``task_set``: the set scored. Under a single split,
          ``task_select``, the model-selection set, scored by the chosen
          setting before it was refitted (every choice was made on it, so
          the chosen model's score there flatters it), or
          ``task_evaluate``, the evaluation set, scored by the model
          refitted on the training and model-selection sets (or as chosen,
          where the spec's ``refit`` is false). In a descriptive
          experiment, which trains and scores the same people,
          ``descriptive``; for a model fitted to each person alone, which
          chooses on the training and model-selection sets together,
          ``task_fit+task_select``; under nested cross-validation, empty;
        - ``stratum``: the people described: ``all``, everyone scored;
          ``representative``, the representative sample, where the task
          names one by a column of the split; one per report group of the
          task; and, for a clustering, ``grouping:<name>`` for each label
          file the experiment reads its clusters against;
        - ``analysis``: the reading: ``unmatched``, everyone scored (in a
          task of two groups, every case against every control of the
          fold), and, for a task that reads matched sets, ``matched`` (the
          members of each set, each scored once per set over that set's
          dates) and ``matched_common`` (each set trimmed to the dates
          every member covers, when the spec asks for it);
        - ``metric``: a metric the spec reports, or a count:
          ``n_unscored`` (people with windows but no score),
          ``n_sets_dropped`` (matched sets left out because their case, or
          every control, has no score), ``n_folds_one_class`` (in a stratum
          other than ``all``, the folds in which the people scored hold one
          group only, so the stratum's metrics are not reported for the
          model), ``<metric>:n_folds_undefined`` (the folds in which the
          metric cannot be computed, such as R² on values that do not
          vary, so its values are not reported), ``<metric>:seed_sd`` (on
          a ``@seeds`` row, the standard deviation over the seeds) and
          ``not_applicable`` (a stratum the model may not be compared on,
          because it reads covariates made of the records the stratum's
          controls were chosen on, as the record's ``not_applicable`` says;
          or, for a permutation control, a matched reading, one row in the
          ``all`` stratum). The matched readings add
          ``matched_concordance``: within each set, the share of case and
          control pairs in which the case scores higher, ties counting one
          half, averaged over the fold's sets;
        - ``value``: the metric's value on the fold's people; on a ``"all"``
          row, the mean of the folds' values, each computed on its own
          fold and never on the folds pooled. On a count row, the count;
          empty on a ``not_applicable`` row;
        - ``ci_low`` and ``ci_high``: the bounds of the interval, the range
          the score would plausibly take with other people like these.
          RISE UP draws the people of each fold again (for
          ``matched_concordance``, its matched sets), with replacement, as
          many times as the spec's ``bootstrap`` says (its ``n``), scores
          each draw with the trained models as they are, and keeps the
          middle 95 % (on a ``"all"`` row, of the draws' means over the
          folds). So the interval leaves out how the score would move with
          another training run, and under nested cross-validation, where
          each fold also trained the other rounds' models, it is narrower
          than it should be, most of all near chance. ``value`` need not
          lie inside it. Empty on a count row, a ``not_applicable`` row and
          a ``@seeds`` row; for a clustering's criteria that read no label
          (the silhouette, say), which are the fitted model's own values;
          where no draw can differ from the people scored; and when the
          spec's ``bootstrap`` asks for no draws;
        - ``n_participants``: the distinct people the row describes,
          summed over the folds on a ``"all"`` row (each person is in one
          fold); on a count row, the people the count concerns; on a
          ``@seeds`` row, as each count, the smallest over the seeds;
        - ``n_positive`` and ``n_negative``: of those people, the ones in
          the group the number describes (the task's ``positive_class``;
          for a metric averaged over several groups, the smallest of them),
          and the rest. A person with windows in both groups counts in
          both.

        The paired differences compare every two models once, except
        permutation controls and the procedure's row, which are compared
        with nothing (in a clustering, no two models are compared). A model
        run with several seeds is compared seed by seed (``<name>@seed<k>``,
        with every other model and with its other seeds), and its
        ``@seeds`` mean with nothing. Their
        columns are the results table's, with ``rung_a`` and ``rung_b``,
        the two models, in place of ``rung``, ``role`` and ``choice``.
        ``value`` is ``rung_b``'s value minus ``rung_a``'s, computed on the
        people both score, and the interval draws the same people for both
        in every draw, so that what the two have in common cancels;
        otherwise it is the results table's kind of interval, with the same
        caveats. The people counts are of the people both score. Two kinds
        of row are counts, at fold ``"all"`` with no interval:
        ``n_folds_one_class``, the folds in which the people both score
        hold one group, so the pair's differences are not reported in that
        stratum, and ``<metric>:n_folds_undefined``.

        The balance table says how far apart the cases and controls sit on
        inputs a model could tell them apart by without the wearable data:
        the calendar inputs (``month_sin``, ``month_cos``, ``year``,
        ``days_since_first_day``) and each covariate a model reads, as
        ``covariate__<name>``. It is measured on the windows each reading
        scores, one row per reading, fold, set, stratum and input:

        - ``analysis_id``, ``analysis``, ``fold``, ``task_set`` and
          ``stratum``: as in the results table. On a ``"all"`` row each
          value is the mean of the folds' values, empty where a fold has
          none, and the counts are summed;
        - ``input``: the input described;
        - ``mean_difference``, ``sd_difference`` and
          ``mean_abs_difference``: in a matched reading, over the fold's
          sets, the mean, standard deviation and mean absolute value of each
          set's difference: its case's value minus the mean of its
          controls' values, a person's value being the input's mean over
          their windows in the set. Empty in the unmatched reading;
        - ``smd``: the standardised mean difference between the cases' and
          the controls' values, (mean of the cases − mean of the controls) /
          √((variance of the cases + variance of the controls) / 2), with
          one value per person in the unmatched reading and per member of a
          set in a matched one. Empty where a side has fewer than two
          values, or neither side varies;
        - ``n_sets``: in a matched reading, the sets; empty otherwise;
        - ``n_participants``, ``n_positive`` and ``n_negative``: the people,
          the cases and the controls.

        The trials table lists every setting each model's search tried,
        one row per model, round, trial, inner round and metric:

        - ``analysis_id`` and ``rung``: the experiment and the model;
        - ``outer_round``: the round, as text, or ``"final"`` for nested
          cross-validation's final round, fitted on every fold to give the
          kept model;
        - ``trial`` and ``setting``: the trial's number, and its setting's
          code, the name of its ``setting-<code>`` folder under ``runs/``;
        - ``inner_round``: empty on a trial's own rows; under the spec's
          ``inner: "cv"``, ``0``, ``1``, … on the rows giving the chosen-on
          metric in each inner round;
        - ``status``: ``"ok"``, or ``"failed"`` for a trial that could not
          be scored;
        - ``metric`` and ``value``: a metric on the data the round chooses
          on (under ``inner: "cv"``, the mean over the inner rounds); no
          value for a failed trial;
        - ``is_target``: whether the metric is the one the experiment
          chooses on;
        - ``chosen``: true on the rows of the trial chosen; ``tied``: true
          on the rows of trials tied at the best score, where two or more
          tie (one of them is drawn, with the model's seed);
        - ``chosen_iteration``: the number of iterations early stopping
          kept, where it kept one; ``seconds``: the trial's fitting time.

    Raises
    ------
    FileNotFoundError
        If ``analysis/<analysis_id>/record.json`` does not exist: no such
        experiment, one still being written or interrupted while writing
        (``record.json`` is written last).
    ValueError
        If ``root`` is a cloud location and no ``filesystem`` is given; if
        ``analysis_id`` is not an experiment's id, ``ex-`` followed by
        16 hexadecimal digits (a cluster comparison's id, ``cc-…``, is
        named as one, with the function that reads it); if the folder's
        ``record.json`` is not valid JSON, or is not an experiment's; or if
        the record names a kind of label RISE UP does not build.
    riseup.preprocessing.SchemaError
        If a table fails a check: it carries another kind's people counts
        than its record's, lacks a column (rescore the experiment), or is a
        balance table beside a task of numbers or a clustering with no label
        file; with
        ``validate``, any of its checks. For some kinds of experiment, also a
        results table holding a check whose method has changed, when the
        record does not say the table holds the current method's figures
        (rescore the experiment). It is a subclass of ``ValueError``.

    See Also
    --------
    - ``riseup.experiments.list_experiments``: the experiment records a
      folder holds.
    - ``riseup.experiments.recorded_task_nodes`` and
      ``riseup.experiments.experiments_view``: find an experiment by its
      question and protocol.
    - ``riseup.experiments.headline``: each model's score with its interval,
      the rows a reader is shown first.
    - ``riseup.experiments.read_cluster_comparison``: a clustering's
      clusters read against a label file afterwards.

    Notes
    -----
    The tables hold no row per person: every row describes a group of
    people and carries its counts, exact, whatever their size. The record
    can name people: where some people hold more than one group (or, in a
    file of numbers, more than one value), its ``several_states`` lists
    each of them by ``participant_id``.

    The tables hold one kind of interval, the one described under
    ``ci_low`` and ``ci_high``. Under nested cross-validation the
    dashboard's Results tab also shows a corrected interval across the
    rounds, which it computes when it draws the experiment: that interval
    is stored in none of these tables.

    Examples
    --------
    The examples use the models demo, a demo dataset of 60 invented people
    with label files, a split, feature sets and finished experiments. Make
    it first, in a terminal, from a folder holding the example experiment
    specs ``group-nested.json`` and ``group-single-split.json`` of the user
    guide:

    ```bash
    python -m riseup.run.demo --data-root riseup-demo-models --kind longitudinal --participants 60
    python -m riseup.run.labels --data-root riseup-demo-models --labelling group --column group --mode session
    python -m riseup.run.split --data-root riseup-demo-models --name by_group_5folds --n-folds 5 --stratify-labelling group
    python -m riseup.run.windowing --data-root riseup-demo-models --signal-column steps,hr_avg --max-gap-days 1 --descriptive-gate observed --hourly-wear-rule steps=flag_or_signal,hr_avg=flag --max-signal-value none --cosinor-transform steps=log1p,hr_avg=raw
    python -m riseup.run.experiment --data-root riseup-demo-models --experiment group-nested.json
    python -m riseup.run.experiment --data-root riseup-demo-models --experiment group-single-split.json
    ```

    Both experiments ask whether a participant is a case or a control in
    the label file ``group``. An experiment's id changes with every new
    build of the demo, so find the one run under nested cross-validation
    by its question's folder under ``runs/`` (``task_node``) and its
    protocol:

    >>> from riseup import experiments
    >>> nodes = experiments.recorded_task_nodes("riseup-demo-models")
    >>> node = nodes.loc[nodes["labelling"] == "group", "task_node"].iloc[0]
    >>> view = experiments.experiments_view("riseup-demo-models", node)
    >>> analysis_id = view.loc[view["protocol"] == "nested_cv", "analysis_id"].iloc[0]
    >>> experiment = experiments.read_experiment("riseup-demo-models", analysis_id)
    >>> experiment.record["spec"]["protocol"], experiment.record["overall_choice"]["chosen"]
    ('nested_cv', 'hgb_steps')

    Each model's AUROC over the five folds. Gradient boosting
    (``hgb_steps``) has the best mean over the rounds' model-selection
    folds, so it is the experiment's choice; its own row was chosen on
    folds it is also scored on, and the procedure's row is the estimate
    of what choosing this way gives:

    >>> results = experiment.results
    >>> auroc = results.loc[(results["metric"] == "auroc") & (results["fold"] == "all")]
    >>> auroc[["rung", "choice", "value"]].round(2).reset_index(drop=True)
                        rung                          choice  value
    0               baseline                      not_chosen   0.50
    1           logreg_steps                      not_chosen   0.65
    2        logreg_steps_hr                      not_chosen   0.64
    3              hgb_steps  chosen_on_its_evaluation_parts   0.62
    4  overall_choice@rounds                          chosen   0.63
    >>> sorted(results["fold"].unique())
    ['0', '1', '2', '3', '4', 'all']

    The paired differences in AUROC over the five folds, each the second
    model's minus the first's:

    >>> paired = experiment.paired
    >>> pairs = paired.loc[(paired["metric"] == "auroc") & (paired["fold"] == "all")]
    >>> pairs[["rung_a", "rung_b", "value"]].round(2).reset_index(drop=True)
                rung_a           rung_b  value
    0         baseline     logreg_steps   0.15
    1         baseline  logreg_steps_hr   0.14
    2         baseline        hgb_steps   0.12
    3     logreg_steps  logreg_steps_hr  -0.01
    4     logreg_steps        hgb_steps  -0.03
    5  logreg_steps_hr        hgb_steps  -0.03

    The balance table describes the calendar inputs, and no model searched
    among settings, so there is no trials table:

    >>> sorted(experiment.balance["input"].unique())
    ['days_since_first_day', 'month_cos', 'month_sin', 'year']
    >>> experiment.trials is None
    True

    The single-split experiment has a permutation control of logistic
    regression on step counts, with 20 draws; its record gives the model's
    permutation p-value on each set scored:

    >>> single = view.loc[view["protocol"] == "single_split", "analysis_id"].iloc[0]
    >>> record = experiments.read_experiment("riseup-demo-models", single).record
    >>> [(p["rung"], p["task_set"], p["n_draws"], round(p["p_value"], 2)) for p in record["permutation_p_values"]]
    [('logreg_steps', 'task_select', 20, 0.33), ('logreg_steps', 'task_evaluate', 20, 0.38)]
    """
    paths.location(root, filesystem)
    if CLUSTER_COMPARISON_ID_PATTERN.fullmatch(str(analysis_id)):
        raise ValueError(f"{analysis_id!r} is a cluster comparison's id, not an experiment's: read it with "
                         "riseup.experiments.read_cluster_comparison")
    if not EXPERIMENT_ID_PATTERN.fullmatch(str(analysis_id)):
        raise ValueError(f"{analysis_id!r} is not an experiment's id, which is 'ex-' followed by 16 hexadecimal digits "
                         "(riseup.experiments.list_experiments lists a folder's experiments)")
    directory = analysis_dir(root, analysis_id)
    record_path = paths.join(directory, RECORD)
    if not paths.exists(record_path, filesystem):
        raise FileNotFoundError(f"no complete experiment record {analysis_id!r} at {directory}")
    record = json.loads(paths.read_bytes(record_path, filesystem).decode("utf-8"))
    kind = record_target_kind(record)
    if (record.get("units") or {}).get("task_kind") == schema.NOVELTY:
        # A novelty record's leaderboard (b) holds the random-alarm check under chance_random: an old record's is the
        # Poisson figure, so it is read only from a record of today's form, as the measures and the curve are. The
        # within-person reference beside it likewise.
        from riseup.analysis.novelty import diagnostics

        _check_forms(record, f"{RESULTS} of experiment {analysis_id}",
                     [diagnostics.check_chance_random_form, diagnostics.check_within_person_form])

    def read(name: str, dtypes: dict, *, counted: bool = False) -> pd.DataFrame | None:
        where = paths.join(directory, name)
        if not paths.exists(where, filesystem):
            return None
        frame = pd.read_parquet(_io.BytesIO(paths.read_bytes(where, filesystem)))
        if counted:
            schema.assert_count_columns(frame, target_kind=kind, table=f"{name} of experiment {analysis_id} "
                                        f"(its record's target kind: {kind!r})")
        missing = [c for c in dtypes if c not in frame.columns]
        if missing:
            raise schema.SchemaError(
                f"{name} of experiment {analysis_id} lacks {missing}: it was written before those columns existed. "
                "Rescore it (python -m riseup.run.experiment ... --rescore) to rewrite it from its fit runs")
        return frame.astype(dtypes)

    results = read(RESULTS, schema.experiment_result_dtypes(kind), counted=True)
    paired = read(PAIRED, schema.paired_dtypes(kind), counted=True)
    balance = read(BALANCE, schema.BALANCE_DTYPES)
    if balance is not None and kind != "classes":
        raise schema.SchemaError(
            f"{BALANCE} of experiment {analysis_id}: its record's task is a {kind!r} task, which has no balance "
            "report (it compares a positive class with the rest); the table belongs to no such record")
    trials = read(TRIALS, schema.EXPERIMENT_TRIALS_DTYPES)
    if validate:
        schema.assert_experiment_results(results, target_kind=kind)
        schema.assert_paired(paired, target_kind=kind)
        if balance is not None:
            schema.assert_balance(balance)
        if trials is not None:
            schema.assert_experiment_trials(trials)
    return Experiment(record, results, paired, balance, trials)


def list_experiments(root: paths.StorePath, *, filesystem: "t.Any | None" = None) -> list[str]:
    """List the experiments recorded in a dataset folder.

    An *experiment* answers one question of a study (a label file, read on
    the people of a split) by training and scoring several models on the
    same windows, and usually choosing one of them. It writes what it
    found as an *experiment record*: a folder
    ``analysis/ex-<16 hexadecimal digits>/`` in the dataset folder,
    holding ``record.json`` and the tables of scores. The folder's name
    is the experiment's id, a code computed from what was asked of which
    data: the experiment spec as run, the people and windows its task
    read, the dataset's ``Acronym`` (from ``dataset_description.json``),
    the build of the canonical tables, where the folder records a finished
    build, and what each model read. The same spec run again on the same
    folder has the same id; run after the canonical tables were built
    again, with that build recorded, it has another.

    Use this function to see which experiments a folder holds, before
    reading one with ``riseup.experiments.read_experiment``. To find a
    particular experiment, ``riseup.experiments.recorded_task_nodes`` lists
    the questions experiments were run on, and
    ``riseup.experiments.experiments_view`` the experiments of one
    question, with their protocol and what each chose (Examples).

    Every experiment record is listed, whatever its task and protocol. The
    function reads the list of folders under ``analysis/`` and checks that
    each holds ``record.json``, which an experiment writes last: a folder
    without it belongs to an experiment still writing or interrupted while
    writing, and is not listed. It opens no record, so it checks nothing
    inside one. Other folders under ``analysis/`` are not listed: cluster
    comparisons (``riseup.experiments.list_cluster_comparisons`` lists
    them) and any folder whose name is not an experiment's id.

    Parameters
    ----------
    root : str or pathlib.Path
        The dataset folder: the one holding ``analysis/``. A cloud location
        such as ``"gs://bucket/study"`` needs ``filesystem``; without it, it
        is refused.
    filesystem : pyarrow.fs.FileSystem, optional
        The filesystem holding ``root``, for a folder in cloud storage. By
        default, the local disk.

    Returns
    -------
    list of str
        The ids, each ``"ex-"`` followed by 16 hexadecimal digits, in
        alphabetical order. An id is a code, so the order says nothing about
        when the experiments ran or what they asked. Empty when the folder
        has no ``analysis/`` or no experiment record in it.

    Raises
    ------
    ValueError
        If ``root`` is a cloud location and no ``filesystem`` is given.
    OSError
        If ``analysis/`` exists but cannot be listed, such as a folder you
        have no permission to read.

    See Also
    --------
    - ``riseup.experiments.read_experiment``: read one experiment record,
      with its tables.
    - ``riseup.experiments.recorded_task_nodes`` and
      ``riseup.experiments.experiments_view``: the experiments of each
      question, with their protocol and choice.
    - ``riseup.experiments.list_cluster_comparisons``: the cluster
      comparisons a folder holds.

    Notes
    -----
    The function does not check that ``root`` is a dataset folder: a folder
    that does not exist, or a file, gives an empty list, not an error.

    Examples
    --------
    The examples use the models demo, a demo dataset of 60 invented people
    with label files, a split, feature sets and four finished experiments.
    Make it first, in a terminal, from a folder holding the example
    experiment specs ``group-nested.json``, ``group-single-split.json``,
    ``lifestyle-clusters.json`` and ``symptom-regression.json`` of the user
    guide:

    ```bash
    python -m riseup.run.demo --data-root riseup-demo-models --kind longitudinal --participants 60
    python -m riseup.run.labels --data-root riseup-demo-models --labelling group --column group --mode session
    python -m riseup.run.labels --data-root riseup-demo-models --labelling symptom_score --column symptom_score --mode session --kind value
    python -m riseup.run.split --data-root riseup-demo-models --name by_group_5folds --n-folds 5 --stratify-labelling group
    python -m riseup.run.windowing --data-root riseup-demo-models --signal-column steps,hr_avg --max-gap-days 1 --descriptive-gate observed --hourly-wear-rule steps=flag_or_signal,hr_avg=flag --max-signal-value none --cosinor-transform steps=log1p,hr_avg=raw
    python -m riseup.run.experiment --data-root riseup-demo-models --experiment group-nested.json
    python -m riseup.run.experiment --data-root riseup-demo-models --experiment group-single-split.json
    python -m riseup.run.experiment --data-root riseup-demo-models --experiment lifestyle-clusters.json
    python -m riseup.run.experiment --data-root riseup-demo-models --experiment symptom-regression.json
    ```

    Each experiment wrote one record:

    >>> from riseup import experiments
    >>> ids = experiments.list_experiments("riseup-demo-models")
    >>> len(ids)
    4
    >>> all(analysis_id.startswith("ex-") for analysis_id in ids)
    True

    The ids change with every new build of the demo, so find an experiment
    by its question instead. Two experiments read the label file
    ``group``, one reads ``symptom_score``, and the clustering reads none:

    >>> nodes = experiments.recorded_task_nodes("riseup-demo-models")
    >>> nodes[["labelling", "split", "n_experiments"]]
           labelling            split  n_experiments
    0           <NA>  by_group_5folds              1
    1          group  by_group_5folds              2
    2  symptom_score  by_group_5folds              1

    Then pick one of the question's experiments by its protocol:

    >>> node = nodes.loc[nodes["labelling"] == "group", "task_node"].iloc[0]
    >>> view = experiments.experiments_view("riseup-demo-models", node)
    >>> analysis_id = view.loc[view["protocol"] == "nested_cv", "analysis_id"].iloc[0]
    >>> analysis_id in ids
    True

    A folder with no experiment gives an empty list:

    >>> experiments.list_experiments("riseup-demo-episodic")
    []
    """
    paths.location(root, filesystem)
    where = paths.join(root, ANALYSIS_DIR)
    if not paths.exists(where, filesystem):
        return []
    found = [name for name, is_file in paths.list_dir(where, filesystem)
             if not is_file and EXPERIMENT_ID_PATTERN.fullmatch(name)]
    return sorted(name for name in found if experiment_exists(root, name, filesystem=filesystem))


def read_record(root: paths.StorePath, analysis_id: str, *, filesystem: "t.Any | None" = None) -> dict:
    """One experiment's ``record.json``, without its tables: what a view across experiments reads.

    Raises
    ------
    FileNotFoundError
        No complete record.
    """
    path = paths.join(analysis_dir(root, analysis_id), RECORD)
    if not paths.exists(path, filesystem):
        raise FileNotFoundError(f"no complete experiment record {analysis_id!r} at {path}")
    return json.loads(paths.read_bytes(path, filesystem).decode("utf-8"))


# --- cluster comparisons --------------------------------------------------------------------------------------

#: A cluster comparison's id: ``cc-`` and 16 hex characters.
CLUSTER_COMPARISON_ID_PATTERN: re.Pattern[str] = re.compile(r"^cc-[0-9a-f]{16}$")

#: A cluster comparison record's ``kind``.
CLUSTER_COMPARISON_KIND: str = "cluster_comparison"

#: The keys every cluster comparison record holds, each present (``None`` where it does not apply): its contract
#: (``riseup.experiments.cluster_comparisons`` writes it, ``readers.cluster_comparisons`` reads it). ``comparison_id``, ``kind``,
#: ``created`` (ISO 8601, UTC); the clustering compared (``analysis_id``, ``task``, ``experiment``, ``protocol``,
#: ``units_hash``); the label file (``labelling``, ``label_source_version``, ``labelling_mode``); the sampling answer
#: (``sampling``, one of ``analysis.clustering.SAMPLINGS``, and ``representative``: ``None``, ``"all"`` or
#: ``{"column", "values"}``), and under case-control ``reference_category``; the side read (``side``); the
#: record-level ``funnel`` (:data:`CLUSTER_COMPARISON_FUNNEL`); ``readings``, ``scores`` and ``notes``
#: (``analysis.clustering.comparison_record``); the experiment's ``bootstrap`` (``n``, ``seed``, ``alpha``); and
#: ``software``.
CLUSTER_COMPARISON_FIELDS: tuple[str, ...] = (
    "comparison_id", "kind", "created", "analysis_id", "task", "experiment", "protocol", "units_hash", "labelling",
    "label_source_version", "labelling_mode", "sampling", "representative", "reference_category", "side", "funnel",
    "readings", "scores", "notes", "bootstrap", "software")

#: A cluster comparison's record-level funnel, in people: ``in_file`` (holding a category in at least one row or
#: span of the label file), ``clustered`` (assigned by some rung on the side read) and ``on_side`` (both).
CLUSTER_COMPARISON_FUNNEL: tuple[str, ...] = ("in_file", "clustered", "on_side")

#: A comparison's ``side`` by the clustering's protocol: ``task_evaluate`` (``single_split``), every outer round's
#: evaluate part (``nested_cv``), or everyone, in sample (``descriptive``): the assignments the record scored.
CLUSTER_COMPARISON_SIDES: dict[str, str] = {"single_split": "evaluate", "nested_cv": "outer_rounds",
                                            "descriptive": "in_sample"}


class ClusterComparisonExists(ValueError):
    """A cluster comparison already recorded, written again without ``overwrite``."""


def _canonical_representative(representative: t.Any) -> t.Any:
    """A sampling answer in the one form its id hashes: the column form's values sorted (as ``tasks.spec`` sorts a
    task's), so the order they were given in never moves the id."""
    if representative is None or isinstance(representative, str):
        return representative
    values = sorted(set(representative["values"]), key=lambda v: (type(v).__name__, str(v)))
    return {"column": str(representative["column"]), "values": values}


def compute_cluster_comparison_id(*, analysis_id: str, labelling: str, label_source_version: str,
                                  representative: t.Any, reference_category: str | None) -> str:
    """``"cc-"`` + 16 hex characters: a content hash of what a cluster comparison asked, of which data.

    The clustering (its ``analysis_id``), the label file (its name and
    ``label_source_version``: a rewritten file is another comparison) and the
    sampling answer in its parsed, canonical form (its name, the column, the
    values sorted; never the command's text), and, under case-control, the
    reference category its odds ratios are read against. The hash is the run
    store's one rule, ``models.io.runs.h16``.
    """
    from riseup.analysis import clustering

    return "cc-" + runs.h16({
        "analysis_id": str(analysis_id), "labelling": str(labelling), "label_source_version": str(label_source_version),
        "sampling": clustering.sampling_of(representative), "representative": _canonical_representative(representative),
        "reference_category": reference_category})


def assert_cluster_comparison(record: t.Mapping[str, t.Any]) -> None:
    """The cluster comparison record's gate: every key, its kind, its ids, its id its own hash.

    Raises
    ------
    SchemaError
        A key missing, another ``kind``, an id off its pattern, an id that is
        not the hash of what the record says it compared, a sampling name off
        :data:`analysis.clustering.SAMPLINGS` or disagreeing with its
        ``representative``, a funnel off :data:`CLUSTER_COMPARISON_FUNNEL`, a
        side off its protocol's, or ``readings``, ``scores``, ``notes`` or
        ``bootstrap`` off their form.
    """
    from riseup.analysis import clustering

    missing = [k for k in CLUSTER_COMPARISON_FIELDS if k not in record]
    if missing:
        raise schema.SchemaError(f"a cluster comparison record holds {list(CLUSTER_COMPARISON_FIELDS)}; missing "
                                 f"{missing}")
    if record["kind"] != CLUSTER_COMPARISON_KIND:
        raise schema.SchemaError(f"a cluster comparison record's kind is {CLUSTER_COMPARISON_KIND!r}, got "
                                 f"{record['kind']!r}")
    comparison_id = str(record["comparison_id"])
    if not CLUSTER_COMPARISON_ID_PATTERN.fullmatch(comparison_id):
        raise schema.SchemaError(f"comparison_id {comparison_id!r} must match {CLUSTER_COMPARISON_ID_PATTERN.pattern}")
    if not EXPERIMENT_ID_PATTERN.fullmatch(str(record["analysis_id"])):
        raise schema.SchemaError(f"a cluster comparison compares an experiment's clusters: analysis_id "
                                 f"{record['analysis_id']!r} must match {EXPERIMENT_ID_PATTERN.pattern}")
    representative = record["representative"]
    if not (representative is None or representative == "all" or (
            isinstance(representative, t.Mapping) and set(representative) == {"column", "values"}
            and isinstance(representative["values"], list) and representative["values"])):
        raise schema.SchemaError(f"representative must be None, 'all' or {{'column', 'values'}} with values, got "
                                 f"{representative!r}")
    if record["sampling"] != clustering.sampling_of(representative):
        raise schema.SchemaError(f"sampling {record['sampling']!r} is not its representative's "
                                 f"({clustering.sampling_of(representative)!r}); the names are "
                                 f"{list(clustering.SAMPLINGS)}")
    if (record["reference_category"] is None) != (representative is not None):
        raise schema.SchemaError("reference_category is named under case-control (representative None) only, and "
                                 "always there")
    expected = compute_cluster_comparison_id(
        analysis_id=record["analysis_id"], labelling=record["labelling"],
        label_source_version=record["label_source_version"], representative=representative,
        reference_category=record["reference_category"])
    if comparison_id != expected:
        raise schema.SchemaError(f"comparison_id {comparison_id!r} is not the hash of what the record compared "
                                 f"({expected!r}): a comparison's directory is named by what it holds")
    funnel = record["funnel"]
    if not isinstance(funnel, t.Mapping) or set(funnel) != set(CLUSTER_COMPARISON_FUNNEL) or not all(
            isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in funnel.values()):
        raise schema.SchemaError(f"funnel must hold exactly {list(CLUSTER_COMPARISON_FUNNEL)}, counts of people, got "
                                 f"{funnel!r}")
    if CLUSTER_COMPARISON_SIDES.get(record["protocol"]) != record["side"]:
        raise schema.SchemaError(f"side {record['side']!r} is not protocol {record['protocol']!r}'s "
                                 f"({CLUSTER_COMPARISON_SIDES.get(record['protocol'])!r})")
    readings = record["readings"]
    if not isinstance(readings, list) or not all(
            isinstance(r, t.Mapping) and set(r) == {"rung", "model", "fold", "overlap"} and isinstance(r["fold"], int)
            and isinstance(r["overlap"], t.Mapping) for r in readings):
        raise schema.SchemaError("readings must be a list of {'rung', 'model', 'fold' (int), 'overlap'}")
    scores = record["scores"]
    if not isinstance(scores, list) or not all(
            isinstance(r, t.Mapping) and set(r) == set(clustering.GROUPING_SCORE_COLUMNS) for r in scores):
        raise schema.SchemaError(f"scores must be a list of rows with exactly {clustering.GROUPING_SCORE_COLUMNS}")
    if not isinstance(record["notes"], list) or not all(isinstance(n, str) for n in record["notes"]):
        raise schema.SchemaError("notes must be a list of text")
    bootstrap = record["bootstrap"]
    if not isinstance(bootstrap, t.Mapping) or set(bootstrap) != {"n", "seed", "alpha"}:
        raise schema.SchemaError(f"bootstrap must hold exactly n, seed and alpha, got {bootstrap!r}")


def cluster_comparison_exists(root: paths.StorePath, comparison_id: str, *,
                              filesystem: "t.Any | None" = None) -> bool:
    """Whether a cluster comparison's ``record.json`` is on disk."""
    return paths.exists(paths.join(analysis_dir(root, comparison_id), RECORD), filesystem)


def write_cluster_comparison(root: paths.StorePath, record: t.Mapping[str, t.Any], *, overwrite: bool = False,
                             filesystem: "t.Any | None" = None) -> paths.StorePath:
    """Write one cluster comparison: ``analysis/<comparison_id>/record.json``, its one file, gated first.

    With ``overwrite`` the record on disk is removed before the new one is
    written, so an interrupted overwrite leaves no record rather than the old
    one. Of two launches racing on one id, the one that comes to write second
    finds the record and raises :class:`ClusterComparisonExists` (the command
    exits 3); only two writing at the same instant both write it, the same
    record, since one id holds the same question of the same data.

    Raises
    ------
    SchemaError
        The record off its contract (:func:`assert_cluster_comparison`).
    ClusterComparisonExists
        A comparison already recorded, without ``overwrite`` (a ``ValueError``).
    """
    assert_cluster_comparison(record)
    comparison_id = str(record["comparison_id"])
    directory = analysis_dir(root, comparison_id)
    where = paths.join(directory, RECORD)
    if paths.exists(where, filesystem):
        if not overwrite:
            raise ClusterComparisonExists(f"cluster comparison {comparison_id!r} is already recorded; pass "
                                          "overwrite=True to replace it")
        paths.remove_file(where, filesystem)
    paths.write_bytes(where, json.dumps(dict(record), indent=2, sort_keys=True, allow_nan=False).encode("utf-8"),
                      filesystem)
    return directory


def read_cluster_comparison(root: paths.StorePath, comparison_id: str, *,
                            filesystem: "t.Any | None" = None) -> dict:
    """Read one cluster comparison: a clustering's clusters against a label file chosen afterwards.

    A clustering experiment groups people, or their sessions, into
    *clusters* without being trained on any label, so on its own it
    cannot say whether the clusters match what a study later learns about
    its people. A *cluster comparison* reads the clusters the experiment
    recorded against a label file of categories chosen afterwards (a
    lifestyle, a diagnosis), training nothing: ``python -m riseup.run.compare_clusters`` makes it and writes
    it as ``analysis/cc-<16 hexadecimal digits>/record.json`` in the
    dataset folder. The command prints the folder it wrote, not the
    scores: this function reads them. A comparison chooses nothing, and
    nothing that chooses a model reads one.

    What a comparison reads depends on how the label file's people were
    chosen, which the command asks (``--sampling``). People drawn from the
    population (``population``), or those a column of the clustering's
    split marks (``column``), give the agreement between the clusters and
    the categories as two scores: the *adjusted mutual information* (AMI)
    and the *adjusted Rand index* (ARI), each 1 when the clusters are the
    categories and around 0 when they agree no more than chance would
    make them. People chosen by category (``case-control``) give neither,
    since both move with how many of each category were chosen; the
    comparison gives instead each category's spread over the clusters and
    each cluster's odds ratios against a reference category.

    A clustering puts each of its *keys* in a cluster: a person, a session
    or an occasion, by the level its task scores. Agreement is read once
    per person, whatever that level: a person is in the cluster most of
    their keys fall in, and holds a category when every window scored for
    them carries it. A person is *split* when two or more clusters tie for
    the most of their keys; a person not split is *mixed* when their
    windows carry two categories, and *unlabelled* when one of their
    windows carries none. All three are counted, and none is read.

    The record is checked every time it is read, and refused, never
    repaired, if a key is missing or off its form.

    Parameters
    ----------
    root : str or pathlib.Path
        The dataset folder: the one holding ``analysis/``. A cloud location
        such as ``"gs://bucket/study"`` needs ``filesystem``; without it, it
        is refused.
    comparison_id : str
        The comparison's id, ``"cc-"`` followed by 16 hexadecimal digits, as
        ``riseup.experiments.list_cluster_comparisons`` gives it.
    filesystem : pyarrow.fs.FileSystem, optional
        The filesystem holding ``root``, for a folder in cloud storage. By
        default, the local disk.

    Returns
    -------
    dict
        The record, with these keys:

        - ``comparison_id``: the comparison's id; ``kind``:
          ``"cluster_comparison"``; ``created``: when it was written, in
          ISO 8601, in UTC;
        - ``analysis_id``, ``task``, ``experiment``, ``protocol`` and
          ``units_hash``: the clustering compared: its experiment's id, the
          name of its task (the task's own ``task`` field), its spec's
          ``description`` (or ``None``), its protocol, and the fingerprint
          of the windows it scored;
        - ``labelling``, ``label_source_version`` and ``labelling_mode``: the
          label file read, its fingerprint as read, and its mode
          (``"session"`` or ``"span"``);
        - ``sampling`` and ``representative``: how the file's people were
          chosen: ``"population"`` (``representative`` ``"all"``),
          ``"column"`` (``representative`` ``{"column": ..., "values":
          [...]}``, the split's column and the values that mark the people
          read) or ``"case-control"`` (``representative`` ``None``);
          ``reference_category``: under case-control, the category the odds
          ratios compare every other with, and ``None`` otherwise;
        - ``side``: whose clusters were read: ``"evaluate"`` (a single
          split: the evaluation set's), ``"outer_rounds"`` (nested
          cross-validation: each round's evaluation fold) or
          ``"in_sample"`` (a descriptive experiment: everyone's, trained
          and read on the same people);
        - ``funnel``: counts of people: ``in_file``, holding a category in
          at least one row of the file; ``clustered``, put in a cluster by
          some model on the side read; ``on_side``, both;
        - ``scores``: the AMI and ARI, as a list of rows, one per model,
          fold and score, each with ``rung`` (the model, as the
          experiment's spec names it), ``fold`` (as text, and ``"all"`` for
          the mean over the folds), ``metric`` (``"ami"`` or ``"ari"``),
          ``value``, ``ci_low`` and ``ci_high`` (the interval: the people
          read drawn again, with replacement, as the experiment draws them
          for its results table, with its number of draws and seed;
          ``None`` where none was drawn) and ``n_participants`` (the people
          read). Empty under case-control;
        - ``readings``: one per model read and fold (a permutation control
          has none), each with ``rung``, ``model`` (its learner), ``fold``
          (a number) and ``overlap`` (below);
        - ``notes``: text on each model not read: a permutation control,
          whose clusters would be its model's again;
        - ``bootstrap``: the experiment's ``n`` (draws), ``seed`` and
          ``alpha`` (the interval is the middle 1 − ``alpha`` of the
          draws);
        - ``software``: the RISE UP commit (``code_version``) and the
          versions of the packages that computed the numbers
          (``packages``).

        Each reading's ``overlap`` is a dict, its counts exact and in
        people unless said otherwise:

        - ``contingency``: the people of each cluster and category, as a
          list of ``{"cluster", "state", "n"}``, the categories ``mixed``
          and ``unlabelled`` included, and the people split across clusters
          as the cluster ``"split across clusters"``;
        - ``n_people``, ``n_split``, ``n_mixed`` and ``n_unlabelled``: every
          person put in a cluster, those split, and, of those not split,
          those mixed and those unlabelled;
          ``n_keys``: the scored keys put in a cluster (people, sessions or
          occasions, at the clustering's level);
        - ``n_read`` and ``n_participants``: the people read, in one
          category and one cluster (and, under ``column``, marked by the
          column); ``class_mix`` and ``participants_by_state``: the people
          read in each category; ``n_representative``: the people the
          sampling answer marks (everyone under ``population``, nobody
          under case-control);
        - ``ami`` and ``ari``: the scores over the people read, ``None``
          where they are not read (case-control, or fewer than two
          categories among the people read: ``note`` says which); and
          ``ami_interval`` and ``ari_interval``, ``[low, high]``, where an
          interval was drawn;
        - ``enrichment``: a list of ``{"cluster", "class", "n",
          "n_cluster", "share", "odds_ratio"}``, one per cluster and
          category (``class``): the people of the category in the cluster
          (``n``), the cluster's people (``n_cluster``), the category's
          share of the cluster (``share``) and the odds ratio of the
          category in the cluster against the other clusters
          (``odds_ratio``, ``None`` where it is undefined or infinite, a
          count of zero making it so). Empty under case-control;
        - ``column_shares``, under case-control only: a list of
          ``{"cluster", "category", "n", "n_category", "share"}``, one per
          cluster and category: the category's people in the cluster, the
          category's people read, and the first over the second;
        - ``odds_ratios``, under case-control only: a list of ``{"cluster",
          "category", "reference", "a", "b", "c", "d", "odds_ratio",
          "ci_low", "ci_high"}``, one per cluster and category but the
          reference: the odds ratio (a d) / (b c), with ``a`` the category's
          people in the cluster, ``b`` those in the other clusters, ``c``
          the reference category's people in the cluster and ``d`` those in
          the other clusters, and its interval, Woolf's: the normal
          approximation on the log odds ratio, covering 1 − ``alpha`` (the
          record's ``bootstrap``), as
          ``scipy.stats.contingency.odds_ratio`` computes it with
          ``kind="sample"``. The odds ratio and both bounds are ``None``
          when any of the four counts is 0;
        - ``read_per``: whose row the scores read, ``"participant"``;
          ``note``: why a score is not read, or ``None``.

    Raises
    ------
    ValueError
        If ``root`` is a cloud location and no ``filesystem`` is given; if
        ``comparison_id`` is not ``"cc-"`` followed by 16 hexadecimal
        digits (an experiment's id, say), or the record is not valid JSON.
    FileNotFoundError
        If ``analysis/<comparison_id>/record.json`` does not exist.
    riseup.preprocessing.SchemaError
        If the record fails its checks: a key missing, another ``kind``, a
        ``comparison_id`` or ``analysis_id`` off its pattern, an id that is
        not the code of what the record says it compared, a
        ``representative`` off its form, a ``sampling`` that disagrees with
        its ``representative``, a ``reference_category`` given other than
        under case-control, or missing there, a ``side`` that is not its
        protocol's, or a ``funnel``, ``readings``, ``scores``, ``notes`` or
        ``bootstrap`` off its form. It is a subclass of ``ValueError``.

    See Also
    --------
    - ``riseup.experiments.list_cluster_comparisons``: the comparisons a
      folder holds, or those of one clustering.
    - ``riseup.experiments.read_experiment``: read the clustering
      experiment itself, with its results table.

    Examples
    --------
    The examples use the models demo, a demo dataset of 60 invented people
    with label files, a split, feature sets and finished experiments, one
    of them a clustering of the step counts into two clusters, beside
    random clusters as a check, read against the label file ``lifestyle``.
    Make it first, in a terminal, from a folder holding the example
    experiment spec ``lifestyle-clusters.json`` of the user guide:

    ```bash
    python -m riseup.run.demo --data-root riseup-demo-models --kind longitudinal --participants 60
    python -m riseup.run.labels --data-root riseup-demo-models --labelling group --column group --mode session
    python -m riseup.run.labels --data-root riseup-demo-models --labelling lifestyle --column lifestyle --mode session
    python -m riseup.run.split --data-root riseup-demo-models --name by_group_5folds --n-folds 5 --stratify-labelling group
    python -m riseup.run.windowing --data-root riseup-demo-models --signal-column steps,hr_avg --max-gap-days 1 --descriptive-gate observed --hourly-wear-rule steps=flag_or_signal,hr_avg=flag --max-signal-value none --cosinor-transform steps=log1p,hr_avg=raw
    python -m riseup.run.experiment --data-root riseup-demo-models --experiment lifestyle-clusters.json
    python -m riseup.run.compare_clusters --data-root riseup-demo-models --experiment-id <experiment id> --labelling lifestyle --sampling population
    ```

    where ``<experiment id>`` is the id the clustering's experiment command
    printed, on its line ``analysis``. Ids change with every new build of
    the demo, so find the clustering by its question, which reads no label
    file, and its protocol, then its one comparison:

    >>> from riseup import experiments
    >>> nodes = experiments.recorded_task_nodes("riseup-demo-models")
    >>> node = nodes.loc[nodes["labelling"].isna(), "task_node"].iloc[0]
    >>> view = experiments.experiments_view("riseup-demo-models", node)
    >>> clustering = view.loc[view["protocol"] == "descriptive", "analysis_id"].iloc[0]
    >>> [comparison_id] = experiments.list_cluster_comparisons("riseup-demo-models", analysis_id=clustering)
    >>> record = experiments.read_cluster_comparison("riseup-demo-models", comparison_id)
    >>> record["labelling"], record["sampling"], record["side"]
    ('lifestyle', 'population', 'in_sample')
    >>> record["funnel"]
    {'clustered': 60, 'in_file': 60, 'on_side': 60}

    The scores over the one fold of a descriptive experiment. The k-means
    clusters agree with the lifestyles, and the random clusters score
    around 0, a check that the scores behave:

    >>> import pandas as pd
    >>> scores = pd.DataFrame(record["scores"])
    >>> overall = scores.loc[scores["fold"] == "all"].sort_values(["rung", "metric"])
    >>> overall[["rung", "metric", "value", "n_participants"]].round(2).reset_index(drop=True)
               rung metric  value  n_participants
    0  kmeans_steps    ami   0.66              60
    1  kmeans_steps    ari   0.69              60
    2        random    ami   0.01              60
    3        random    ari   0.01              60

    All 60 people are read. The
    k-means clusters against the categories, in people:

    >>> kmeans = next(r["overlap"] for r in record["readings"] if r["rung"] == "kmeans_steps")
    >>> table = pd.DataFrame(kmeans["contingency"])
    >>> table.pivot(index="cluster", columns="state", values="n").fillna(0).astype(int)
    state    less_active  more_active
    cluster
    0                  0           25
    1                 30            5
    """
    paths.location(root, filesystem)
    if not CLUSTER_COMPARISON_ID_PATTERN.fullmatch(str(comparison_id)):
        raise ValueError(f"{comparison_id!r} is no cluster comparison id ({CLUSTER_COMPARISON_ID_PATTERN.pattern})")
    path = paths.join(analysis_dir(root, comparison_id), RECORD)
    if not paths.exists(path, filesystem):
        raise FileNotFoundError(f"no cluster comparison {comparison_id!r} at {path}")
    record = json.loads(paths.read_bytes(path, filesystem).decode("utf-8"))
    assert_cluster_comparison(record)
    return record


def cluster_comparison_names(root: paths.StorePath, comparison_id: str, *,
                             filesystem: "t.Any | None" = None) -> str | None:
    """The ``analysis_id`` a cluster comparison's record names, read ungated; ``None`` where its JSON cannot be read
    or names none."""
    try:
        record = json.loads(paths.read_bytes(paths.join(analysis_dir(root, comparison_id), RECORD),
                                             filesystem).decode("utf-8"))
    except (ValueError, OSError):  # a broken file names no clustering
        return None
    named = record.get("analysis_id") if isinstance(record, dict) else None
    return named if isinstance(named, str) else None


def list_cluster_comparisons(root: paths.StorePath, *, analysis_id: str | None = None,
                             filesystem: "t.Any | None" = None) -> list[str]:
    """List the cluster comparisons recorded in a dataset folder.

    A clustering experiment groups people, or their sessions, into
    *clusters* without being trained on any label. A *cluster comparison*
    reads the clusters such an experiment recorded against a label file
    chosen afterwards, and trains nothing:
    ``python -m riseup.run.compare_clusters`` makes one, and writes it as
    one file, ``analysis/cc-<16 hexadecimal digits>/record.json`` in the
    dataset folder. The folder's name is the comparison's id, a code
    computed from what was compared: the clustering experiment, the label
    file and its fingerprint, how the file's people were chosen and, for
    people chosen by category, the reference category. The same
    comparison asked again has the same id.

    Use this function to find the comparisons a folder holds, or those of
    one clustering experiment (``analysis_id``), before reading one with
    ``riseup.experiments.read_cluster_comparison``.

    Every folder ``analysis/cc-<16 hexadecimal digits>/`` holding
    ``record.json`` is listed. Without ``analysis_id`` the function opens no
    record, so it checks nothing inside one. With it, each record is opened,
    without being checked, to read the experiment it names. Experiment
    records are not listed here (``riseup.experiments.list_experiments``
    lists them), and nothing that chooses a model reads a comparison.

    Parameters
    ----------
    root : str or pathlib.Path
        The dataset folder: the one holding ``analysis/``. A cloud location
        such as ``"gs://bucket/study"`` needs ``filesystem``; without it, it
        is refused.
    analysis_id : str, optional
        A clustering experiment's id, as
        ``riseup.experiments.list_experiments`` gives it: only the
        comparisons of its clusters are listed. A record that is not valid
        JSON names no experiment, so it is never listed under one. By
        default, every comparison is listed.
    filesystem : pyarrow.fs.FileSystem, optional
        The filesystem holding ``root``, for a folder in cloud storage. By
        default, the local disk.

    Returns
    -------
    list of str
        The ids, each ``"cc-"`` followed by 16 hexadecimal digits, in
        alphabetical order. An id is a code, so the order says nothing about
        when the comparisons were made. Empty when the folder has no
        ``analysis/`` or no comparison in it, and when ``analysis_id`` names
        an experiment with no comparison, or no experiment at all.

    Raises
    ------
    ValueError
        If ``root`` is a cloud location and no ``filesystem`` is given.
    OSError
        If ``analysis/`` exists but cannot be listed, such as a folder you
        have no permission to read.

    See Also
    --------
    - ``riseup.experiments.read_cluster_comparison``: read one comparison,
      with its scores.
    - ``riseup.experiments.list_experiments``: the experiment records a
      folder holds.

    Notes
    -----
    The function does not check that ``root`` is a dataset folder: a folder
    that does not exist, or a file, gives an empty list, not an error.

    Examples
    --------
    The examples use the models demo, a demo dataset of 60 invented people
    with label files, a split, feature sets and finished experiments, one
    of them a clustering of the step counts into two clusters, read against
    the label file ``lifestyle``. Make it first, in a terminal, from a
    folder holding the example experiment spec ``lifestyle-clusters.json``
    of the user guide:

    ```bash
    python -m riseup.run.demo --data-root riseup-demo-models --kind longitudinal --participants 60
    python -m riseup.run.labels --data-root riseup-demo-models --labelling group --column group --mode session
    python -m riseup.run.labels --data-root riseup-demo-models --labelling lifestyle --column lifestyle --mode session
    python -m riseup.run.split --data-root riseup-demo-models --name by_group_5folds --n-folds 5 --stratify-labelling group
    python -m riseup.run.windowing --data-root riseup-demo-models --signal-column steps,hr_avg --max-gap-days 1 --descriptive-gate observed --hourly-wear-rule steps=flag_or_signal,hr_avg=flag --max-signal-value none --cosinor-transform steps=log1p,hr_avg=raw
    python -m riseup.run.experiment --data-root riseup-demo-models --experiment lifestyle-clusters.json
    python -m riseup.run.compare_clusters --data-root riseup-demo-models --experiment-id <experiment id> --labelling lifestyle --sampling population
    ```

    where ``<experiment id>`` is the id the clustering's experiment command
    printed, on its line ``analysis``. Ids change with every new build of
    the demo, so find the clustering by its question, which reads no label
    file, and its protocol, then list its comparisons:

    >>> from riseup import experiments
    >>> nodes = experiments.recorded_task_nodes("riseup-demo-models")
    >>> node = nodes.loc[nodes["labelling"].isna(), "task_node"].iloc[0]
    >>> view = experiments.experiments_view("riseup-demo-models", node)
    >>> clustering = view.loc[view["protocol"] == "descriptive", "analysis_id"].iloc[0]
    >>> comparisons = experiments.list_cluster_comparisons("riseup-demo-models", analysis_id=clustering)
    >>> len(comparisons), comparisons[0].startswith("cc-")
    (1, True)

    Every comparison in the folder is of this clustering:

    >>> experiments.list_cluster_comparisons("riseup-demo-models") == comparisons
    True
    """
    paths.location(root, filesystem)
    where = paths.join(root, ANALYSIS_DIR)
    if not paths.exists(where, filesystem):
        return []
    found = sorted(name for name, is_file in paths.list_dir(where, filesystem)
                   if not is_file and CLUSTER_COMPARISON_ID_PATTERN.fullmatch(name)
                   and cluster_comparison_exists(root, name, filesystem=filesystem))
    if analysis_id is None:
        return found
    return [name for name in found
            if cluster_comparison_names(root, name, filesystem=filesystem) == analysis_id]
