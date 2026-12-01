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
#: canonical tables the experiment read (``canonical.complete_build_id``), and
#: ``inputs`` what each rung read, by rung (each feature set's ``config.json``,
#: the covariates' and the participants file's content versions, a network's
#: channels; for an ``apply`` experiment, each application's kept model,
#: decision rule and inputs): the same spec over a rebuilt root, or over a
#: feature set swept again with other settings, is another experiment. A
#: record without them (an unknown build; one written before they were
#: hashed) keeps the id it had (``docs/models/developer-guide/identity.md``).
OPTIONAL_IDENTITY_FIELDS: tuple[str, ...] = ("matched_units", "canonical_build_id", "inputs")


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


def _parquet_bytes(df: pd.DataFrame) -> bytes:
    buffer = _io.BytesIO()
    df.to_parquet(buffer, index=False)
    return buffer.getvalue()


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
    directory name says what is inside. Every table is stamped with it (they
    leave ``experiment.evaluate`` and ``analysis.balance.balance`` as ``"pending"``)
    and gated before any byte is written: the results and paired tables with the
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
    optional = {"balance": balance, "trials": trials}
    tables = {"results": results, "paired": paired, **{k: v for k, v in optional.items() if v is not None}}
    stamped = {}
    for table, frame in tables.items():
        ids = set(frame["analysis_id"].unique()) - {"pending", analysis_id}
        if ids:
            raise schema.SchemaError(f"{table} carries another experiment's id: {sorted(ids)}")
        stamped[table] = frame.assign(analysis_id=analysis_id).astype({"analysis_id": "string"})
    results, paired = stamped["results"], stamped["paired"]
    balance, trials = stamped.get("balance"), stamped.get("trials")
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
    list is refused, and so is a table holding the random-alarm check (``diagnostics.CHANCE_RANDOM_TABLES``) of a
    record whose check is not today's form (``diagnostics.check_chance_random_form``)."""
    from riseup.analysis.novelty import diagnostics

    where = paths.join(analysis_dir(root, analysis_id), f"novelty_{name}.parquet")
    if not paths.exists(where, filesystem):
        return None
    if name in diagnostics.CHANCE_RANDOM_TABLES:
        _check_chance_random_form(read_record(root, analysis_id, filesystem=filesystem), f"novelty_{name}")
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


def _check_chance_random_form(record: t.Mapping[str, t.Any], table: str) -> None:
    """``analysis.novelty.diagnostics.check_chance_random_form``, its refusal a :class:`SchemaError` (a table off its
    contract): the one rule, read where a table holding the random-alarm check is read."""
    from riseup.analysis.novelty import diagnostics

    try:
        diagnostics.check_chance_random_form(record, table)
    except ValueError as error:
        raise schema.SchemaError(str(error)) from error


def read_experiment(
    root: paths.StorePath,
    analysis_id: str,
    *,
    validate: bool = True,
    filesystem: "t.Any | None" = None,
) -> Experiment:
    """Read one experiment record back, its tables gated by default.

    The task's target kind is read from the record (:func:`record_target_kind`),
    and the results and paired tables are cast and gated with that kind's
    columns (``models.schema.experiment_result_columns``, ``paired_columns``).
    Whether a table carries exactly the kind's counts is checked before any
    cast, ``validate`` or not (``models.schema.assert_count_columns``): a value
    record's table carrying ``n_positive`` and a classes record's lacking it
    are refused with the reason, never read as the other kind's.

    Raises
    ------
    FileNotFoundError
        No complete record (no ``record.json``).
    SchemaError
        A table off its contract, among them one written before the
        ``task_set`` column existed (``--rescore`` rewrites it), one whose
        counts are not its record's target kind's, a balance table beside a
        task without classes, and a novelty record's results (leaderboard (b),
        which holds the random-alarm check, ``chance_random``) when the record
        does not say the check is today's form
        (``analysis.novelty.diagnostics.check_chance_random_form``; ``--rescore``
        rewrites it).
    ValueError
        A record naming a target kind not built.
    """
    directory = analysis_dir(root, analysis_id)
    record_path = paths.join(directory, RECORD)
    if not paths.exists(record_path, filesystem):
        raise FileNotFoundError(f"no complete experiment record {analysis_id!r} at {directory}")
    record = json.loads(paths.read_bytes(record_path, filesystem).decode("utf-8"))
    kind = record_target_kind(record)
    if (record.get("units") or {}).get("task_kind") == schema.NOVELTY:
        # A novelty record's leaderboard (b) holds the random-alarm check under chance_random: an old record's is the
        # Poisson figure, so it is read only from a record of today's form, as the measures and the curve are.
        _check_chance_random_form(record, f"{RESULTS} of experiment {analysis_id}")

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
    """The ids of the complete experiment records under ``<root>/analysis/`` (those holding ``record.json``), sorted.

    Lists directories and checks one file each; reads nothing else.
    """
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
    one. Two writes of one id hold the same question of the same data, so two
    launches racing write the same record, the later one standing.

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
    """One cluster comparison's record, gated (:func:`assert_cluster_comparison`).

    Raises
    ------
    ValueError
        An id off :data:`CLUSTER_COMPARISON_ID_PATTERN`.
    FileNotFoundError
        No such comparison.
    SchemaError
        A record off its contract.
    """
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
    """The ids of the cluster comparisons under ``<root>/analysis/`` holding ``record.json``, sorted.

    With ``analysis_id``, those comparing that experiment's clusters only (each
    record read, ungated, for its ``analysis_id``: :func:`cluster_comparison_names`;
    a record whose JSON cannot be read names none, so it is not listed there).
    """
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
