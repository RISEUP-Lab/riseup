"""The canonical table store -- read and write ``<root>/wearables/``.

This is where the canonical tables (``schema.py``)
actually live on disk, and it is **the primary on-disk layout** (the
dataset-root contract). It is the only on-disk layout this package reads or writes.

Layout, for one dataset root, in its **single-file** form (an Axivity study, say)::

    <root>/
    ├── dataset_description.json     # declares TabularFileFormat
    ├── participants.parquet         # SUPPLIED, not written here -- see below
    ├── sourcedata/                  # the dataset's own native files
    ├── wearables/
    │   ├── epochs/
    │   │   ├── epoch_60s.parquet
    │   │   └── epoch_3600s.parquet
    │   ├── coverage/                # DERIVED here from epochs, one per resolution
    │   │   ├── coverage_60s.parquet
    │   │   └── coverage_3600s.parquet
    │   ├── daily.parquet
    │   ├── intervals.parquet
    │   └── qc/                      # per-recording QC -- see qc_dir() below
    │       └── sub-001_qc_summary.json
    └── features/                    # DERIVED, one set per window configuration

and in its **sharded** form, which is what every batched writer produces (AoU,
E4 mid-run; ``plan_shards`` / ``write_canonical_shard`` below) -- each table
becomes a directory of participant batches plus an index and a completion
marker, at the same path the single file would have had::

    wearables/
    ├── epochs/
    │   └── epoch_3600s/
    │       ├── shard_00000.parquet
    │       ├── shard_00001.parquet …
    │       ├── index.parquet        # participant_id -> shard_idx
    │       └── _COMPLETE            # written last; the checkpoint
    ├── coverage/
    │   └── coverage_3600s/          # shard n holds the coverage of epochs shard n
    ├── daily/
    │   ├── shard_00000.parquet … index.parquet, _COMPLETE
    ├── intervals/
    │   ├── shard_00000.parquet … index.parquet, _COMPLETE
    └── qc/

``read_canonical_tables`` reads either form through one call; nothing else in
the package needs to know which it is looking at.

**The coverage table is never supplied.** It is a function of ``epochs``
(``tables/coverage.py``), so every writer here builds it from the epochs it
writes, at the same resolution, into the same layout and shard
(:data:`DERIVED_TABLES`), and refuses one passed in. A store whose tables were
written without it is given one by :func:`derive_coverage`
(:func:`derive_coverage_command`).

**Resolution lives in the filename.** ``epoch_60s`` / ``epoch_3600s``, never one
file with a mixed ``epoch_length_s``. This makes "never
mix resolutions inside one epochs table" a *structural* property rather than a
runtime assertion: two resolutions cannot physically land in the same file. The
resolution is read off the frame's own ``epoch_length_s`` column, which
``assert_canonical_epochs`` has already proven single-valued -- it is never
passed separately and never inferred from spacing.

**``wearables/qc/`` is inside the store but is not a canonical table.** Per-
recording QC -- raw-signal plausibility, resampling provenance, calibration
status, the per-night QC bounds -- has no row-oriented home: it describes a
*recording*, not a row. It ships with the tables because it is only meaningful
alongside them, and this module owns its path (:func:`qc_dir`, :func:`qc_path`)
so the layout cannot drift between scripts. But its **content is deliberately
not a contract**: an accelerometer run reports saturation fractions and a
calibration status that a vendor run has no equivalent of, so its shape is
dataset-specific by design. Accordingly ``"qc"`` is absent from
:data:`CANONICAL_TABLES`, has no gate, and neither
:func:`write_canonical_tables` nor :func:`read_canonical_tables` knows about
it -- callers write and read the JSON themselves, at the path these helpers
give them.

**``features/`` sits outside ``wearables/``**, at the dataset root. Windowed
features and their QC table are *analysis products* -- many per dataset, one
set per window configuration -- while everything under ``wearables/`` is the
one representation of the data. Separating them by directory is what makes
that lifetime difference visible: ``wearables/`` is rebuilt only when
preprocessing changes, ``features/`` whenever an analysis chooses different
windows. This module does not write ``features/``; its sibling ``io/features.py``,
the derived feature store, does.

**This module is the one writer of ``wearables/``**, and one of the package's
few sanctioned writers (with ``io/features.py``, the QC record and the outcome
writers). The rule they replace -- "no data written
to disk inside the package" -- was aimed at writes happening as a *side effect*
of computation, which is still forbidden. An explicit, opt-in store function is
the exception, and centralising each store's writes in its own module is what
stops the layout drifting between one script and the next.

**Everything written is validated first.** ``write_canonical_tables`` runs the
matching ``assert_canonical_*`` gate on every table before any bytes are
written, so a non-conformant frame cannot enter the store. Passing
``validate=False`` is available for the rare case of round-tripping a frame
already known to conform, and is not the recommended path.

**A cohort too large to hold at once is written in batches**.
``write_canonical_tables`` takes every row of a table in one frame, which a
cohort-scale store cannot satisfy -- its epoch table far exceeds memory in
pandas, against a container's memory cap. So a
batch may be written as a *shard*::

    plan = plan_shards(cohort, persons_per_shard=1000)      # decided ONCE
    for idx in sorted(pending_canonical_shards(root, "epochs", shard_index=plan)):
        write_canonical_shard(adapt(fetch(...)), root, shard_idx=idx, shard_index=plan)
    finalize_canonical_table(root, "epochs", shard_index=plan, epoch_length_s=3600)

The layout is **the same layout** ``write_canonical_tables(persons_per_shard=…)``
produces -- both writers take their assignment from :func:`plan_shards` -- so a
batched store and a whole-cohort store are interchangeable, and
:func:`_read_sharded` needs to know nothing about which wrote it.

Three layers stop a half-written store passing as whole: the index is written
**first** and says what should exist; ``_COMPLETE`` is written **last** and only
when everything does, and a rebuild under ``overwrite`` removes the previous
build's before its first write; and ``read_canonical_tables(require_complete=True)``
refuses an unmarked shard directory. The discipline is
the All of Us cache's, adopted rather than reinvented.

Serialization follows the root's declared ``TabularFileFormat``
(the dataset-root contract). **Parquet round-trips exactly; ``csv``/``tsv`` do
not** -- see :func:`read_canonical_tables` for the one documented lossy case.
The demo datasets (``riseup.demo``) declare parquet.

**A root is a local path or a bucket URI**.
``root`` is ``Path | str``, and every I/O function takes an optional
``filesystem`` (a ``pyarrow.fs.FileSystem``)::

    canonical.write_canonical_tables(tables, Path("data/my_study"))      # local
    fs, _ = pyarrow.fs.FileSystem.from_uri(root)                         # workbench
    canonical.write_canonical_tables(tables, root, filesystem=fs)

``filesystem=None`` is the local path this module has always run, unchanged --
its parquet still goes through ``DataFrame.to_parquet``, and the bytes are
identical to what the store held before. A filesystem routes the same calls
through ``pyarrow.parquet``. pyarrow is a core dependency and ships
``GcsFileSystem``, so nothing here needs ``gcsfs`` or ``gsutil``.

Two rules fall out, both enforced rather than documented. A ``gs://`` root
passed with **no** filesystem **raises** -- ``pathlib.Path`` would collapse it
to the relative local path ``gs:/bucket/key``, and a silent local write of individual-level data is the worst
possible failure. And ``csv``/``tsv`` are **refused** on a remote root, at
format-resolution time rather than at the first write.

The path helpers (:func:`wearables_dir`, :func:`qc_path`, :func:`features_dir`,
:func:`canonical_path`) take no filesystem: they are pure path math and return
the same kind of thing they were given, so a URI keeps its scheme and stays
loggable. The scheme is stripped only at the filesystem boundary.

Governance: on a governed cohort such as All of Us this store holds
individual-level rows and may exist only inside the platform's governed
storage, never on a local machine. Because ``root`` is always a parameter,
identical code targets either location.
"""

import datetime as dt
import json
import uuid
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import pandas as pd
import pyarrow as pa
import pyarrow.fs
import pyarrow.parquet as pq
from tqdm.auto import tqdm

from riseup.preprocessing import schema
from riseup.preprocessing.build_settings import BuildSettings, BuildSettingsMismatch
# The local-path/bucket-URI algebra, shared with the All of Us pathway so there
# is one answer to "where does the scheme get stripped" rather than one per
# store.
from riseup.preprocessing.io import paths
from riseup.preprocessing.io import processes
from riseup.preprocessing.io import run_marker
from riseup.preprocessing.io.paths import StorePath

#: Re-exported so callers and the docs keep one name for "a store root".
StorePath = paths.StorePath

#: The canonical tables this store holds, in dependency-free order.
#:
#: ``participants`` is deliberately absent. It is the fourth canonical table
#: (``schema.py``), but it is **supplied by the dataset owner rather than
#: produced by this package**, so this store neither writes nor reads it:
#: ``tables/participants.py`` owns that file end to end. Keeping the name out
#: of this tuple is what makes passing a participants frame to
#: :func:`write_canonical_tables` an error rather than a silent write.
CANONICAL_TABLES: tuple[str, ...] = ("epochs", "coverage", "intervals", "daily")

#: The tables stored once per epoch resolution, each in its own subdirectory
#: with the resolution in the filename (``epochs/epoch_60s``,
#: ``coverage/coverage_60s``). The one definition of "this table takes an
#: ``epoch_length_s``"; nothing else may test a table's name for it.
PER_RESOLUTION_TABLES: tuple[str, ...] = ("epochs", "coverage")

#: Filename prefix per per-resolution table: ``<prefix>_<E>s``.
_RESOLUTION_PREFIX: dict[str, str] = {"epochs": "epoch", "coverage": "coverage"}

#: Tables this store derives from another and never accepts from a caller ->
#: the table each is derived from. ``coverage`` is a function of ``epochs``
#: (``tables/coverage.build_coverage_table``), so letting a caller supply it
#: would let the two disagree; every writer here builds it from the epochs it
#: writes instead, at the same resolution and into the same shard.
DERIVED_TABLES: dict[str, str] = {"coverage": "epochs"}

#: The tables a caller computes and hands to a writer: every canonical table but
#: the derived ones.
COMPUTED_TABLES: tuple[str, ...] = tuple(t for t in CANONICAL_TABLES if t not in DERIVED_TABLES)

#: Canonical tables a store holds **only when its pathway needs them**, beside
#: :data:`CANONICAL_TABLES`, which every build writes. ``sessions`` maps each of
#: the store's sessions to the participants row describing it
#: (``schema.SESSIONS_COLUMNS``): a pathway whose sessions are cut
#: from the data (deployments) writes it, one whose participants file names its
#: sessions does not. Written by the same writers, in the store's layout and as
#: part of its build, so :func:`canonical_table_state` applies; never read by
#: default (:func:`read_canonical_tables` reads it when named), and absent is
#: legitimate.
OPTIONAL_TABLES: tuple[str, ...] = ("sessions",)

#: Every table this store may hold: :data:`CANONICAL_TABLES` then :data:`OPTIONAL_TABLES`.
STORE_TABLES: tuple[str, ...] = CANONICAL_TABLES + OPTIONAL_TABLES

#: The runner that writes a coverage table a store lacks, derived from its stored
#: epochs (``riseup.run.coverage``): for a store whose tables were written outside
#: RISE UP's writers, or a run that stopped between an epochs shard and its coverage.
COVERAGE_RUNNER: str = "coverage"


def derive_coverage_argv(root: StorePath) -> list[str]:
    """The arguments of :data:`COVERAGE_RUNNER` that derive every coverage table ``root`` lacks.

    What :func:`derive_coverage_command` shows and the dashboard's button runs,
    so the button runs exactly what the messages tell a user to type.
    """
    return ["--data-root", str(root), "--apply"]


def derive_coverage_command(root: StorePath) -> str:
    """The command that derives every coverage table ``root`` lacks, as a user types it on this machine.

    Started by this interpreter and quoted for this machine's shell
    (``processes.runner_command``), the root included, which may hold a space.
    Every message that names the step calls this one function.
    """
    return processes.runner_command(COVERAGE_RUNNER, derive_coverage_argv(root))

#: Table name -> the conformance gate that must pass before it is written.
_GATES = {
    "epochs": schema.assert_canonical_epochs,
    "coverage": schema.assert_canonical_coverage,
    "intervals": schema.assert_canonical_intervals,
    "daily": schema.assert_canonical_daily,
    "sessions": schema.assert_canonical_sessions,
}

#: Table name -> the declared dtypes, reapplied on read. Necessary because
#: ``csv``/``tsv`` carry no type information at all, and harmless for parquet.
_DTYPES = {
    "epochs": schema.EPOCH_DTYPES,
    "coverage": schema.COVERAGE_DTYPES,
    "intervals": schema.SLEEP_EPISODE_DTYPES,
    "daily": schema.DAILY_DTYPES,
    "sessions": schema.SESSIONS_DTYPES,
}

#: Columns to parse as datetimes when reading ``csv``/``tsv``, which have no
#: type information of their own. Parquet needs none of this.
_DATETIME_COLUMNS = {
    "epochs": ["timestamp"],
    "coverage": ["date", "first_epoch", "last_epoch_end"],
    "intervals": ["night_date", "sleep_onset", "wake_time", "midpoint"],
    "daily": ["date"],
    "sessions": ["participants_timestamp"],
}

#: The columns of ``epochs`` the coverage table is built from. Reading only
#: these is what keeps deriving it from a stored table cheap.
_COVERAGE_SOURCE_COLUMNS: list[str] = [schema.PARTICIPANT_ID_COLUMN, schema.SESSION_COLUMN, "timestamp"]

#: String columns whose empty value is meaningful. ``csv``/``tsv`` cannot
#: distinguish ``""`` from a missing value, so these are restored on read --
#: see :func:`read_canonical_tables`.
_EMPTY_STRING_COLUMNS = {"intervals": ["night_qc_flags"]}

#: Re-exported from ``io/paths``, where the one definition lives.
SUPPORTED_FORMATS: tuple[str, ...] = paths.SUPPORTED_FORMATS

#: Separator per text format. Public: the
#: derived feature store serialises through this module's primitives rather than
#: keeping a second copy, and a friend relationship on private names was the
#: wrong way to say so.
SEPARATORS = {"csv": ",", "tsv": "\t"}

#: The store's directory name under a dataset root. Re-exported from
#: ``io/paths``, where the one definition lives.
WEARABLES_DIRNAME: str = paths.WEARABLES_DIRNAME

#: Per-recording QC lives inside the store, but is not a canonical table --
#: see the module docstring for why the distinction is load-bearing.
QC_DIRNAME: str = "qc"

#: Filename pattern for one recording's QC summary. ``participant_id``-keyed, like
#: every canonical table.
QC_SUMMARY_STEM: str = "{participant_id}_qc_summary.json"

#: Derived windowed features sit *outside* ``wearables/``: they are analysis
#: products, one set per window configuration, not the representation of the
#: data.
FEATURES_DIRNAME: str = "features"

#: Shard filename pattern and the index that maps a person to their shard --
#: mirroring the layout the All of Us vendor cache uses at scale. The
#: one definition, on which the All of Us vendor cache builds its shard names.
SHARD_STEM = "shard_{idx:05d}"
SHARD_INDEX_STEM = "index"

#: The index is read through the same primitive as a table, so it needs an entry
#: in the date vocabulary -- it has no date column, and on a ``csv``/``tsv`` root
#: :func:`read_shard_index` used to be handed ``"epochs"``, which asked
#: ``read_csv`` to parse a ``timestamp`` the index does not carry and raised.
#: Keyed in explicitly rather than defaulted, so :func:`_read_frame` still fails
#: loudly on a name it does not know instead of silently reading dates as text.
#:
#: There is one index reader, :func:`_read_index_frame`, and it is not
#: parameterised by table; this entry is what it looks up, so a sharded
#: ``csv``/``tsv`` store can be written past its first batch and read back.
_DATETIME_COLUMNS[SHARD_INDEX_STEM] = []

#: Written into a shard directory once every shard its index names is present.
#:
#: Deliberately the same spelling as the All of Us vendor cache's marker --
#: this store adopted that checkpoint discipline wholesale -- but **not**
#: imported from it: ``io/`` must not depend on a cohort adapter. (The
#: dependency runs the other way where one exists: a vendor cache may import
#: :data:`SHARD_STEM`.)
#:
#: Its content is JSON rather than a zero-byte sentinel, because a bare
#: existence marker cannot say *what* it completed. It carries no participant
#: identifiers and no participant counts, so nothing in it is disclosive.
COMPLETE_MARKER: str = "_COMPLETE"

#: Bumped when the shard layout changes shape. Recorded in the marker so a
#: store written by an older layout is recognisable rather than mysterious.
SHARD_LAYOUT_VERSION: int = 1

#: The four states one canonical table can be in on disk, as
#: :func:`canonical_table_state` reports them.
#:
#: ``stale`` is the one that reads as success: the table is present and
#: readable, but what a read returns is the *previous* build. Anything
#: deciding whether a store is usable needs four states, not two -- which is
#: why this vocabulary is here rather than in each caller.
STATE_ABSENT: str = "absent"
STATE_PARTIAL: str = "partial"
STATE_COMPLETE: str = "complete"
STATE_STALE: str = "stale"

#: Every value :func:`canonical_table_state` can return.
CANONICAL_TABLE_STATES: tuple[str, ...] = (
    STATE_ABSENT,
    STATE_PARTIAL,
    STATE_COMPLETE,
    STATE_STALE,
)


def shard_idx_of_name(name: str, fmt: str) -> int | None:
    """The shard index a filename encodes, or ``None`` if it is not a shard file.

    The one definition of how :data:`SHARD_STEM` reads back. It exists because
    the same three lines were written twice and the two copies disagreed:
    :func:`_present_shards` guarded the ``int()`` with ``try/except`` and
    :func:`_read_sharded` did not, so a directory holding ``shard_notes.parquet``
    listed cleanly and then crashed the read. Both call this now, and so do
    :func:`_table_files` and
    ``io/features.py``, which needs the identical question answered about its own
    shard directories.

    Non-shard names are ``None`` rather than an exception: a shard directory
    legitimately holds an ``index`` file, a ``_COMPLETE`` marker and -- after a
    killed run -- a dot-prefixed temp file from
    :func:`write_frame_atomic`. Filtering those out is the caller's normal path,
    not an error.

    Parameters
    ----------
    name : str
        A **basename**, as ``paths.list_dir`` yields. A full path would match the
        prefix test only by accident.
    fmt : str
        The store's tabular format, e.g. ``"parquet"``.

    Returns
    -------
    int or None

    Examples
    --------
    >>> shard_idx_of_name("shard_00007.parquet", "parquet")
    7
    >>> shard_idx_of_name("index.parquet", "parquet") is None
    True
    >>> shard_idx_of_name("shard_notes.parquet", "parquet") is None
    True
    >>> shard_idx_of_name("shard_00007.csv", "parquet") is None
    True
    """
    suffix = f".{fmt}"
    if not (name.startswith("shard_") and name.endswith(suffix)):
        return None
    try:
        return int(name[: -len(suffix)].split("_")[-1])
    except ValueError:
        return None


#: The one file a dataset root uses to describe itself. Read by
#: :func:`dataset_tabular_format` (how the store serializes) and
#: :func:`dataset_acronym` (the study half of every row's ``source``).
DESCRIPTION_NAME: str = "dataset_description.json"


def dataset_acronym(
    root: StorePath, *, filesystem: "pyarrow.fs.FileSystem | None" = None
) -> str | None:
    """Read a dataset root's declared ``Acronym``.

    The study half of every canonical row's ``source``
    (``provenance.compose_source``). It lives here, beside
    :func:`dataset_tabular_format`, because both read the same file and this
    module is where contact with the outside world is allowed -- an adapter's
    pure ``adapt()`` half cannot go to disk for it, so its ``fetch()`` half
    reads it once and rides it on every session dict.

    Promoted out of ``datasets/axivity/fetch.py`` when the E4 adapter
    needed the identical read. A per-adapter copy is how the meaning of
    ``dataset_description.json`` drifts between cohorts, which is the same
    argument that put the store itself in one module.

    Parameters
    ----------
    root : Path or str
        Dataset root, e.g. ``data/my_study``.
    filesystem : pyarrow.fs.FileSystem, optional
        ``None`` (default) reads a local path.

    Returns
    -------
    str or None
        The declared acronym, or ``None`` when the file is absent or declares
        none. **Never invented.** ``compose_source`` turns that ``None`` into a
        ``None`` source, and ``extract_epochs`` raises on it -- provenance
        nobody can follow back must surface as an error rather than as a
        plausible-looking placeholder.
    """
    description_path = paths.join(paths.location(root, filesystem), DESCRIPTION_NAME)
    if not paths.exists(description_path, filesystem):
        return None
    acronym = json.loads(paths.read_text(description_path, filesystem)).get("Acronym")
    return None if acronym is None else str(acronym)


def dataset_disclosure_floor(
    root: StorePath, *, filesystem: "pyarrow.fs.FileSystem | None" = None
) -> int | None:
    """Read a dataset root's declared ``DisclosureFloor``.

    The largest group a summary statistic about the dataset may **not**
    describe, as ``schema.DISCLOSURE_FLOOR`` is the largest count withheld:
    a count from 1 to it is not reported, and a statistic is reported only
    over more people. Declared by the dataset's owner (AoU declares 20: no
    participant count of 1 to 20 is disseminated).
    It is the dataset's fact, not the package's, and it applies only at an
    export step: RISE UP prints, shows and stores every
    count exactly. Its readers are the W&B sink
    (``models.train.logging.wandb_sink.floor_for_root``, which never goes below
    ``schema.DISCLOSURE_FLOOR``) and the export-step hook on the results gates
    (``models.schema.assert_results``' ``floor``).

    Parameters
    ----------
    root : Path or str
        Dataset root.
    filesystem : pyarrow.fs.FileSystem, optional
        ``None`` (default) reads a local path.

    Returns
    -------
    int or None
        The declared floor, or ``None`` when the file is absent or declares none.

    Raises
    ------
    ValueError
        If the root declares anything but a positive integer (``true``, ``0``,
        ``"20"`` and ``20.5`` included). Refused rather than read as undeclared:
        a typo reading back as "no floor" would export counts the owner meant
        to withhold.
    """
    description_path = paths.join(paths.location(root, filesystem), DESCRIPTION_NAME)
    if not paths.exists(description_path, filesystem):
        return None
    description = json.loads(paths.read_text(description_path, filesystem))
    if "DisclosureFloor" not in description or description["DisclosureFloor"] is None:
        return None
    declared = description["DisclosureFloor"]
    if isinstance(declared, bool) or not isinstance(declared, int) or declared < 1:
        raise ValueError(
            f"{description_path}: DisclosureFloor must be a positive integer, got "
            f"{declared!r}. It is refused rather than read as undeclared, because a "
            "value nobody recognises would export counts its owner meant to withhold."
        )
    return declared


#: What a dataset root may declare as its ``DeploymentRegime``.
#:
#: **The distinction is what a GAP MEANS**, and it is a property of the study
#: protocol rather than of the device:
#:
#: ``"continuous"``
#:     The participant keeps the device for the whole follow-up -- a consumer
#:     wearable such as All of Us's Fitbit data. A hole in the record is a fact
#:     *about the person*: a charging day, a forgotten week, or a withdrawal that
#:     may itself be the clinical signal. How much of that to bridge is a real
#:     scientific judgement, which is what ``max_gap_days`` decides.
#:
#: ``"episodic"``
#:     The device is issued for a bounded wear period and returned -- an E4
#:     worn for the two days its battery lasts, or a research accelerometer
#:     worn for a week, as in many population surveys. Between deployments the device
#:     is in a drawer at the study centre, so the hole is a fact about the *study
#:     calendar* and carries no information about the participant at all.
#:     Bridging it is meaningless at any width, and a window spanning two
#:     deployments is not a longer observation -- it is two observations with a
#:     study calendar imputed between them.
#:
#: Many studies are episodic, so it is not an E4 special case. See ``windowing/segments.py``, which is the consumer.
DEPLOYMENT_REGIMES: tuple[str, ...] = ("continuous", "episodic")


def dataset_deployment_regime(
    root: StorePath, *, filesystem: "pyarrow.fs.FileSystem | None" = None
) -> str | None:
    """Read a dataset root's declared ``DeploymentRegime``.

    Parameters
    ----------
    root : Path or str
        Dataset root, e.g. ``data/my_study``.
    filesystem : pyarrow.fs.FileSystem, optional

    Returns
    -------
    str or None
        One of :data:`DEPLOYMENT_REGIMES`, or ``None`` when the root does not
        declare one.

    Raises
    ------
    ValueError
        If the root declares a value that is not a known regime.

    Notes
    -----
    **Absent is a legitimate state; wrong is not**, and the two are treated
    differently on purpose.

    A missing file or missing key returns ``None`` -- this follows
    :func:`dataset_acronym`'s posture rather than
    :func:`dataset_tabular_format`'s raise, for two reasons. A root written
    before this field existed must keep working, and the field only ever *closes
    doors*: it makes an incoherent call refusable, it never changes what a
    conformant call produces. So "undeclared" costs a caller nothing except the
    guard.

    An unrecognised value raises, because a typo'd ``"episodal"`` reading back as
    ``None`` would silently restore exactly the permissiveness the declaration
    was written to remove -- absence made to look like data.

    A root is declared from what its recordings show (an EmbracePlus root's
    segment index measures its deployments and the gaps between them), never
    from a datasheet's battery life, which would be inventing a fact about a
    cohort: a root whose protocol has not been observed is better left
    undeclared.
    """
    description_path = paths.join(paths.location(root, filesystem), DESCRIPTION_NAME)
    if not paths.exists(description_path, filesystem):
        return None
    declared = json.loads(paths.read_text(description_path, filesystem)).get(
        "DeploymentRegime"
    )
    if declared is None:
        return None
    if declared not in DEPLOYMENT_REGIMES:
        raise ValueError(
            f"{description_path}: DeploymentRegime must be one of "
            f"{DEPLOYMENT_REGIMES}, got {declared!r}. It is refused rather than "
            "read as undeclared, because a value nobody recognises would quietly "
            "restore the permissiveness the declaration exists to remove."
        )
    return declared


#: The field of ``dataset_description.json`` in which a root declares columns unusable, each with why.
UNUSABLE_COLUMNS_KEY: str = "UnusableColumns"

#: The canonical tables whose columns a root may declare unusable.
UNUSABLE_COLUMN_TABLES: tuple[str, ...] = ("epochs", "intervals", "daily")


def dataset_unusable_columns(
    root: StorePath, *, filesystem: "pyarrow.fs.FileSystem | None" = None
) -> dict[str, dict[str, str]]:
    """Read the columns a dataset root declares unusable: ``{table: {column: reason}}``.

    A column may be present in a canonical table and carry no signal on one
    dataset: All of Us's ``intervals.sleep_latency`` is Fitbit's
    ``minute_to_fall_asleep``, zero on almost every night. The adapter keeps it
    (a canonical value is the source's), and the root says so in
    ``dataset_description.json``::

        "UnusableColumns": {"intervals": {"sleep_latency": "<why, in a sentence>"}}

    A consumer that names a column -- a night set, an array rung's channels, a
    feature store's signal -- refuses one declared here, quoting the reason
    (:func:`unusable_message`). The declaration is the dataset owner's, so no
    dataset's name is written into the package.

    Parameters
    ----------
    root : Path or str
        Dataset root.
    filesystem : pyarrow.fs.FileSystem, optional
        ``None`` (default) reads a local path.

    Returns
    -------
    dict
        ``{}`` when the file or the field is absent.

    Raises
    ------
    ValueError
        A value that is not an object of objects of non-empty strings, or one
        naming a table outside :data:`UNUSABLE_COLUMN_TABLES`. Refused rather
        than read as undeclared, as :func:`dataset_deployment_regime` refuses: a
        typo reading back as "nothing unusable" would let the column through.
    """
    description_path = paths.join(paths.location(root, filesystem), DESCRIPTION_NAME)
    if not paths.exists(description_path, filesystem):
        return {}
    declared = json.loads(paths.read_text(description_path, filesystem)).get(UNUSABLE_COLUMNS_KEY)
    if declared is None:
        return {}
    shape = (f'{description_path}: {UNUSABLE_COLUMNS_KEY} must be an object of tables, each an object of columns '
             'and the reason each is unusable, e.g. {"intervals": {"sleep_latency": "<why>"}}')
    if not isinstance(declared, dict):
        raise ValueError(f"{shape}; got {declared!r}")
    out: dict[str, dict[str, str]] = {}
    for table, columns in declared.items():
        if table not in UNUSABLE_COLUMN_TABLES:
            raise ValueError(f"{shape}; {table!r} is not one of the tables {list(UNUSABLE_COLUMN_TABLES)}")
        if not isinstance(columns, dict):
            raise ValueError(f"{shape}; {table!r} holds {columns!r}")
        for column, reason in columns.items():
            if not isinstance(column, str) or not column or not isinstance(reason, str) or not reason.strip():
                raise ValueError(f"{shape}; {table}.{column} must give its reason as a non-empty sentence, got "
                                 f"{reason!r}")
        out[str(table)] = {str(c): str(r) for c, r in columns.items()}
    return out


def unusable_message(root: StorePath, table: str, column: str, reason: str) -> str:
    """The one wording of a refusal of a column the root declares unusable (:func:`dataset_unusable_columns`)."""
    return f"{root}'s dataset_description.json declares {table}.{column} unusable: {reason}"


def dataset_tabular_format(
    root: StorePath, *, filesystem: "pyarrow.fs.FileSystem | None" = None
) -> str:
    """Read a dataset root's declared ``TabularFileFormat``.

    Parameters
    ----------
    root : Path
        Dataset root, e.g. ``data/my_study``.

    Returns
    -------
    str
        One of :data:`SUPPORTED_FORMATS`.

    Raises
    ------
    ValueError
        If ``dataset_description.json`` is missing or declares a format this
        module cannot handle. Never silently defaults -- a store whose
        serialization is guessed is a store that can be read back wrong.
    """
    description_path = paths.join(paths.location(root, filesystem), DESCRIPTION_NAME)
    if not paths.exists(description_path, filesystem):
        raise ValueError(
            f"missing {description_path} -- a dataset root must declare "
            "TabularFileFormat in its dataset_description.json before it can be "
            "written to, or pass tabular_format= explicitly"
        )
    declared = json.loads(paths.read_text(description_path, filesystem)).get("TabularFileFormat")
    if declared not in SUPPORTED_FORMATS:
        raise ValueError(
            f"{description_path}: TabularFileFormat must be one of "
            f"{SUPPORTED_FORMATS}, got {declared!r}"
        )
    return declared


def resolve_format(
    root: StorePath,
    tabular_format: str | None,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
) -> str:
    if tabular_format is None:
        fmt = dataset_tabular_format(root, filesystem=filesystem)
    elif tabular_format not in SUPPORTED_FORMATS:
        raise ValueError(
            f"tabular_format must be one of {SUPPORTED_FORMATS}, got {tabular_format!r}"
        )
    else:
        fmt = tabular_format
    # Refuse csv/tsv on a remote root here, at resolution time, rather than at
    # the first write: a misdeclared bucket then fails on the first call instead
    # of after forty batches. `to_csv` wants a text handle and
    # `open_output_stream` yields a binary one; wrapping that is real code for a
    # path no bucket-backed root needs, since csv/tsv do not round-trip anyway
    # (see `read_canonical_tables`).
    if filesystem is not None and fmt != "parquet":
        raise ValueError(
            f"TabularFileFormat {fmt!r} is not supported on a remote filesystem "
            f"({filesystem.type_name}); only parquet is. csv/tsv also do not "
            "round-trip exactly -- declare parquet for a bucket-backed root."
        )
    return fmt


def _epoch_length_of(epochs: pd.DataFrame, epoch_length_s: int | None) -> int:
    """Derive the single ``epoch_length_s`` a frame carries.

    Read off the frame rather than accepted as a parameter, because
    ``assert_canonical_epochs`` has already proven it single-valued -- so the
    filename and the data cannot disagree.
    """
    if epoch_length_s is not None:
        return int(epoch_length_s)
    if epochs.empty:
        raise ValueError(
            "cannot derive epoch_length_s from an empty epochs frame -- pass "
            "epoch_length_s= explicitly so the file is named correctly"
        )
    return int(epochs["epoch_length_s"].iloc[0])


def table_stem(table: str, *, epoch_length_s: int | None = None) -> str:
    """Filename stem for a canonical table, resolution included where it has one.

    Parameters
    ----------
    table : str
        One of :data:`STORE_TABLES`.
    epoch_length_s : int, optional
        Required for the :data:`PER_RESOLUTION_TABLES`, ignored otherwise.

    Returns
    -------
    str
        e.g. ``"epoch_60s"``, ``"coverage_60s"``, ``"daily"``, ``"intervals"``.
    """
    if table not in STORE_TABLES:
        raise ValueError(f"table must be one of {STORE_TABLES}, got {table!r}")
    if table not in PER_RESOLUTION_TABLES:
        return table
    if epoch_length_s is None:
        raise ValueError(f"epoch_length_s is required for the {table!r} table")
    return f"{_RESOLUTION_PREFIX[table]}_{int(epoch_length_s)}s"


def epoch_length_of_name(stem: str, table: str) -> int | None:
    """The resolution a per-resolution table's stem encodes, or ``None`` if it encodes none.

    The inverse of :func:`table_stem`, read through the same
    :data:`_RESOLUTION_PREFIX`, so the listing cannot drift from the writer
    (the failure :func:`shard_idx_of_name` records for the shard names).

    Parameters
    ----------
    stem : str
        A file or directory name with its format extension removed.
    table : str
        One of :data:`PER_RESOLUTION_TABLES`.

    Returns
    -------
    int or None

    Examples
    --------
    >>> epoch_length_of_name("epoch_60s", "epochs")
    60
    >>> epoch_length_of_name("coverage_60s", "epochs") is None
    True
    """
    prefix = f"{_RESOLUTION_PREFIX[table]}_"
    if not (stem.startswith(prefix) and stem.endswith("s")):
        return None
    try:
        return int(stem[len(prefix):-1])
    except ValueError:
        return None


def wearables_dir(root: StorePath) -> StorePath:
    """The store's own directory, ``<root>/wearables``.

    Every path this module builds hangs off this one, so a dataset root is the
    only thing a caller ever has to know.

    Takes no ``filesystem``: this is pure path math, and it returns the same
    kind of thing it was given -- a ``Path`` for a local root, a URI ``str`` for
    a remote one.
    """
    return paths.join(paths.as_location(root), WEARABLES_DIRNAME)


def table_dir(root: StorePath, table: str) -> StorePath:
    """Directory a canonical table lives in.

    Every table this store owns sits under ``wearables/``, with each of the
    :data:`PER_RESOLUTION_TABLES` in its own subdirectory because there is one
    file per resolution. The supplied ``participants`` file sits at the dataset
    root instead and is not this store's to place -- see
    ``tables/participants.py``.
    """
    if table in PER_RESOLUTION_TABLES:
        return paths.join(wearables_dir(root), table)
    return wearables_dir(root)


def qc_dir(root: Path) -> Path:
    """Directory the per-recording QC summaries live in, ``<root>/wearables/qc``.

    Path construction only -- nothing is created, read, or validated. QC ships
    *inside* the store because it is only interpretable alongside the tables it
    describes, but it is **not** a canonical table: its content is
    dataset-specific (see the module docstring), so it has no schema, no gate,
    and no entry in :data:`CANONICAL_TABLES`.

    Parameters
    ----------
    root : Path
        Dataset root -- never hardcoded.

    Returns
    -------
    Path
    """
    return paths.join(wearables_dir(root), QC_DIRNAME)


def qc_path(root: Path, participant_id: str) -> Path:
    """Path of one recording's QC summary JSON.

    Keyed by ``participant_id``, like every canonical table -- not by the study's own
    subject id. A file sitting inside the store keyed differently from the rows
    beside it is a join waiting to go wrong; the human-readable subject id is
    carried *inside* the JSON instead, where it costs nothing.

    Parameters
    ----------
    root : Path
        Dataset root.
    participant_id : str
        The participant this recording belongs to. This is a
        string (``"sub-001"``, ``"ABC_012"``), so it is **validated against**
        ``schema.ID_PATTERN`` here rather than trusted: this function is the
        one place a participant identifier becomes a path segment, and an id
        containing ``/`` would otherwise write outside ``wearables/qc/``
        without complaint. The canonical gates enforce the same pattern on the
        tables, so a conformant store can never trip this.

    Returns
    -------
    Path
        ``<root>/wearables/qc/<participant_id>_qc_summary.json``.

    Raises
    ------
    ValueError
        If ``participant_id`` is not a legal identifier.
    """
    identifier = str(participant_id)
    if not schema.ID_PATTERN.fullmatch(identifier):
        raise ValueError(
            f"participant_id must match {schema.ID_PATTERN.pattern} to be used as a "
            "path segment; refusing to build a QC path from the value given "
            "(deliberately not echoed -- it is an individual-level identifier)"
        )
    return paths.join(qc_dir(root), QC_SUMMARY_STEM.format(participant_id=identifier))


def discard_qc_summaries(
    root: StorePath, filesystem: "pyarrow.fs.FileSystem | None" = None
) -> int:
    """Remove every per-recording QC record under ``wearables/qc/``. Returns the count.

    What an ``overwrite`` rebuild calls before it writes: a QC record is written
    per participant as each batch lands, so without this a participant the
    rebuild refuses or no longer includes keeps the *previous* build's record
    beside tables that no longer describe them -- absence looking like data.

    Only files named by :data:`QC_SUMMARY_STEM` are removed. Anything else in
    the directory -- the runners' reconciliation JSONs, say -- is not a
    per-recording record and is left alone. Idempotent; an absent directory
    counts as zero.

    Parameters
    ----------
    root : Path or str
        Dataset root, or a bucket URI.
    filesystem : pyarrow.fs.FileSystem, optional
        ``None`` for a local root.

    Returns
    -------
    int
        How many records were removed.
    """
    records = _qc_records(root, filesystem)
    for path in records:
        paths.remove_file(path, filesystem)
    return len(records)


def qc_records(root: StorePath, *, filesystem: "pyarrow.fs.FileSystem | None" = None) -> list[StorePath]:
    """The per-recording QC records the store holds (files named by :data:`QC_SUMMARY_STEM` under
    ``wearables/qc/``), from a listing; no record is opened. Empty when there are none."""
    return _qc_records(root, filesystem)


def _qc_records(root: StorePath, filesystem: "pyarrow.fs.FileSystem | None") -> list[StorePath]:
    """The per-recording QC records under ``wearables/qc/``, from a listing: files named by
    :data:`QC_SUMMARY_STEM`, nothing else in the directory. Empty when it is absent."""
    directory = qc_dir(paths.location(root, filesystem))
    if not paths.is_dir(directory, filesystem):
        return []
    suffix = QC_SUMMARY_STEM.format(participant_id="")
    return [
        paths.join(directory, name)
        for name, is_file in paths.list_dir(directory, filesystem)
        if is_file and name.endswith(suffix) and name != suffix
    ]


def table_resolutions(epoch_lengths, tables: tuple[str, ...] = STORE_TABLES):
    """Every ``(table, epoch_length_s)`` of ``tables`` at ``epoch_lengths``.

    A table in :data:`PER_RESOLUTION_TABLES` once per resolution, any other
    once with ``None``: the one enumeration of what a run at these resolutions
    may hold, for the runners and :func:`discard_for_rebuild` alike.

    Parameters
    ----------
    epoch_lengths : iterable of int
        The run's epoch resolutions, in seconds.
    tables : tuple of str, optional
        Default every table the store may hold (:data:`STORE_TABLES`).

    Yields
    ------
    tuple
        ``(table, epoch_length_s)``, ``epoch_length_s`` ``None`` for a table
        with no resolution.
    """
    lengths = list(epoch_lengths)
    for table in tables:
        for length in lengths if table in PER_RESOLUTION_TABLES else [None]:
            yield table, length


class RebuildDiscard(NamedTuple):
    """What :func:`discard_for_rebuild` removes: counts only, no identifier."""

    #: Shard files (``shard_XXXXX``) across the shard directories.
    shard_files: int
    #: Shard directories, one per table and resolution present.
    tables: int
    #: Per-recording QC records.
    qc_records: int
    #: Single-file tables (a coalesced build's form), one per table and resolution present.
    single_files: int


def _rebuild_resolutions(
    root: StorePath, epoch_lengths, fmt: str, filesystem: "pyarrow.fs.FileSystem | None"
) -> list[int]:
    """The resolutions a rebuild clears: the run's, and every one a per-resolution table is present at.

    Every one present, not only the run's: a rebuild at fewer resolutions
    (``--aggregate-to off`` over a store built with ``--aggregate-to 3600``)
    that crashes must not leave the previous build's ``epoch_3600s`` reading as
    complete.
    """
    present = {
        length for table in PER_RESOLUTION_TABLES for length in _resolutions_present(root, table, fmt, filesystem)
    }
    return sorted({int(length) for length in epoch_lengths} | present)


def measure_rebuild_discard(
    root: StorePath,
    epoch_lengths,
    *,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
) -> RebuildDiscard:
    """What :func:`discard_for_rebuild` would remove, from listings only.

    At ``epoch_lengths`` and every other resolution present, as it removes.

    For a runner to say how much of the previous build it is about to remove
    before it does: on a cohort store that is every table, in whichever form it
    has.
    """
    root = paths.location(root, filesystem)
    fmt = resolve_format(root, None, filesystem)
    shard_files = tables = single_files = 0
    for table, length in table_resolutions(_rebuild_resolutions(root, epoch_lengths, fmt, filesystem)):
        directory = canonical_shard_dir(root, table, tabular_format=fmt, epoch_length_s=length, filesystem=filesystem)
        if paths.is_dir(directory, filesystem):
            tables += 1
            shard_files += len(_present_shards(directory, root, fmt, filesystem))
        single = canonical_path(root, table, tabular_format=fmt, epoch_length_s=length, filesystem=filesystem)
        single_files += int(paths.exists(single, filesystem))
    return RebuildDiscard(shard_files, tables, len(_qc_records(root, filesystem)), single_files)


def discard_for_rebuild(
    root: StorePath,
    epoch_lengths,
    *,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
) -> RebuildDiscard:
    """Remove what a previous build left, before an ``overwrite`` rebuild writes.

    Every table of the store in **both forms** -- its shard directory, with
    its index, marker and any orphan, and its single file -- at the run's
    resolutions and at every other resolution present
    (:func:`table_resolutions` over :data:`STORE_TABLES`, the optional tables
    included whether or not the run writes them), and every per-recording QC
    record (:func:`discard_qc_summaries`). The one discard of an ``overwrite``
    rebuild: ``io/batch_run.run_batches`` calls it before its first batch.

    The shards, because the store's writer cannot tell a kept shard from a
    rewritten one: a shard the rebuild has not reached yet would be counted as
    done by :func:`pending_canonical_shards`, and a killed rebuild resumed
    without ``overwrite`` would finish over shards of two builds. The single
    files, because a rebuild that crashes before marking a table would
    otherwise leave the previous build's file alone, which reads as
    ``complete`` (:func:`canonical_table_state`) without the QC records removed
    beside it -- the previous build passing as the current one. After this, a
    stopped rebuild reads as ``absent`` or ``partial`` until it finishes, and
    resumes without ``overwrite`` at the batch it stopped on.

    Parameters
    ----------
    root : Path or str
        Dataset root, or a bucket URI (with ``filesystem``).
    epoch_lengths : iterable of int
        The resolutions the rebuild writes, in seconds; every other resolution
        present is removed too.
    filesystem : pyarrow.fs.FileSystem, optional
        ``None`` for a local root.

    Returns
    -------
    RebuildDiscard
        What was removed (:func:`measure_rebuild_discard`, taken first).
    """
    root = paths.location(root, filesystem)
    fmt = resolve_format(root, None, filesystem)
    removed = measure_rebuild_discard(root, epoch_lengths, filesystem=filesystem)
    # Table by table, epochs first (STORE_TABLES' order): a run killed part-way
    # through has no epochs single file left, so a plain re-run resumes the
    # rebuild rather than being refused as already complete.
    for table, length in table_resolutions(_rebuild_resolutions(root, epoch_lengths, fmt, filesystem)):
        paths.remove_tree(
            canonical_shard_dir(root, table, tabular_format=fmt, epoch_length_s=length, filesystem=filesystem),
            filesystem,
        )
        single = canonical_path(root, table, tabular_format=fmt, epoch_length_s=length, filesystem=filesystem)
        if paths.exists(single, filesystem):
            paths.remove_file(single, filesystem)
    discard_qc_summaries(root, filesystem=filesystem)
    return removed


def discard_other_resolutions(
    root: StorePath,
    epoch_lengths,
    *,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
) -> list[tuple[str, int]]:
    """Remove every per-resolution table at a resolution a build did not write.

    For a build's end, before :func:`finish_build`: the store holds what this
    build wrote. A rebuild at fewer resolutions (``--aggregate-to off`` over a
    store built with ``--aggregate-to 3600``) would otherwise leave the previous
    build's ``epoch_3600s`` and ``coverage_3600s`` reading as complete under the
    new build record. Both forms go, the single file and the shard directory.
    An ``overwrite`` rebuild has already removed them (:func:`discard_for_rebuild`);
    this is for a build begun without it over a store holding another
    resolution (one built at 30 s, rebuilt at 60 s), so every build ends
    holding only its own resolutions.

    Parameters
    ----------
    root : Path or str
        Dataset root, or a bucket URI (with ``filesystem``).
    epoch_lengths : iterable of int
        The resolutions the build wrote, in seconds.
    filesystem : pyarrow.fs.FileSystem, optional
        ``None`` for a local root.

    Returns
    -------
    list of (str, int)
        ``(table, epoch_length_s)`` of every table removed.
    """
    root = paths.location(root, filesystem)
    fmt = resolve_format(root, None, filesystem)
    keep = {int(length) for length in epoch_lengths}
    removed = []
    for table in PER_RESOLUTION_TABLES:
        for length in _resolutions_present(root, table, fmt, filesystem):
            if length in keep:
                continue
            single = canonical_path(root, table, tabular_format=fmt, epoch_length_s=length, filesystem=filesystem)
            if paths.exists(single, filesystem):
                paths.remove_file(single, filesystem)
            paths.remove_tree(
                canonical_shard_dir(root, table, tabular_format=fmt, epoch_length_s=length, filesystem=filesystem),
                filesystem,
            )
            removed.append((table, length))
    return removed


def features_dir(root: Path) -> Path:
    """Directory the derived windowed-feature tables live in, ``<root>/features``.

    Outside ``wearables/`` deliberately: these are analysis products, many per
    dataset, one set per window configuration -- not the single representation
    of the data. This module does not write them; the path lives here so it
    cannot drift between scripts, the same reason every other path does.

    Parameters
    ----------
    root : Path
        Dataset root.

    Returns
    -------
    Path
    """
    return paths.join(paths.as_location(root), FEATURES_DIRNAME)


def canonical_path(
    root: StorePath,
    table: str,
    *,
    tabular_format: str | None = None,
    epoch_length_s: int | None = None,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
) -> StorePath:
    """Path of a canonical table's **single-file** representation.

    The sharded representation replaces this file with a directory of the same
    stem; :func:`read_canonical_tables` accepts either.

    Parameters
    ----------
    root : Path
        Dataset root -- never hardcoded.
    table : str
        One of :data:`STORE_TABLES`.
    tabular_format : str, optional
        Defaults to the root's declared ``TabularFileFormat``.
    epoch_length_s : int, optional
        Required for ``"epochs"``.

    Returns
    -------
    Path
    """
    fmt = resolve_format(root, tabular_format, filesystem)
    stem = table_stem(table, epoch_length_s=epoch_length_s)
    return paths.join(table_dir(root, table), f"{stem}.{fmt}")


def canonical_shard_dir(
    root: StorePath,
    table: str,
    *,
    tabular_format: str | None = None,
    epoch_length_s: int | None = None,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
) -> StorePath:
    """Directory of a canonical table's **sharded** representation.

    The counterpart of :func:`canonical_path`: same stem, a directory instead
    of a file. :func:`read_canonical_tables` accepts either representation, so
    a caller normally needs neither -- this exists for the batched writers,
    which address a shard directory directly.

    Parameters
    ----------
    root : Path or str
        Dataset root, or a bucket URI.
    table : str
        One of :data:`STORE_TABLES`.
    tabular_format : str, optional
        Defaults to the root's declared ``TabularFileFormat``.
    epoch_length_s : int, optional
        Required for ``"epochs"``.
    filesystem : pyarrow.fs.FileSystem, optional

    Returns
    -------
    Path or str
        e.g. ``<root>/wearables/epochs/epoch_3600s``.
    """
    resolve_format(root, tabular_format, filesystem)
    stem = table_stem(table, epoch_length_s=epoch_length_s)
    return paths.join(table_dir(root, table), stem)


def _write_frame(
    frame: pd.DataFrame,
    path: StorePath,
    fmt: str,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
) -> None:
    """Serialize one frame.

    The ``filesystem is None`` branch is the line this module has always run,
    kept verbatim. ``DataFrame.to_parquet`` dispatches to ``pq.write_table``
    for the pyarrow engine, so the two branches produce byte-identical output
    (verified on a written store: the same bytes either way) -- but keeping
    the local branch on pandas means the existing store's bytes come from an
    *unchanged line of source*, not from an equivalence we would have to keep
    re-proving. A test pins the two against each other so they cannot drift.
    """
    paths.mkdir(paths.parent(path), filesystem)
    if fmt == "parquet":
        # zstd rather than pyarrow's default snappy: measured ~30% smaller on
        # this column mix at no practical read cost.
        if filesystem is None:
            frame.to_parquet(path, compression="zstd", index=False)
        else:
            pq.write_table(
                pa.Table.from_pandas(frame, preserve_index=False),
                str(paths.fs_path(path, filesystem)),
                compression="zstd",
                filesystem=filesystem,
            )
    else:
        # resolve_format has already refused csv/tsv on a remote filesystem.
        frame.to_csv(path, sep=SEPARATORS[fmt], index=False, lineterminator="\n")


def write_frame_atomic(
    frame: pd.DataFrame,
    path: StorePath,
    fmt: str,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
) -> None:
    """:func:`_write_frame`, but the destination never exists half-written.

    **Why this is not paranoia.** :func:`_present_shards` treats a shard
    filename's *existence* as proof that the shard is finished -- no size
    check, no footer read -- and :func:`finalize_canonical_table` then marks
    the table complete on that basis. So a process killed midway through
    ``to_parquet`` leaves a truncated file that the resume logic counts as
    done and the completion marker blesses, and the damage only surfaces at
    read time. Writing to a sibling temp name and renaming closes that,
    because a rename within one directory is atomic.

    Only the local branch needs it: on an object store an object becomes
    visible whole or not at all, which is the same reasoning
    :func:`backfill_declared_columns` records. The bytes are identical either
    way -- this changes *where* they are written first, not how.

    The temp name is dot-prefixed so that a leftover from a killed run is
    ignored by :func:`_present_shards` and :func:`_read_sharded`, both of
    which match on a ``shard_`` prefix.
    """
    if filesystem is not None:
        _write_frame(frame, path, fmt, filesystem)
        return
    target = Path(path)
    tmp = target.parent / f".{target.name}.tmp"
    try:
        _write_frame(frame, tmp, fmt, None)
        paths.replace_into_place(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def _read_frame(
    path: StorePath,
    fmt: str,
    table: str,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
    columns: list[str] | None = None,
    participant_ids: list[str] | None = None,
) -> pd.DataFrame:
    """Deserialize one stored file; ``columns`` reads only those (``None``: all).

    ``participant_ids`` keeps only those participants' rows of a parquet file **as it is read**, before anything
    becomes a pandas frame, so a read of a few of a shard's participants never holds the whole shard (a stream
    round, say, reads only the people held out from pre-training among them). Rows keep the file's
    order. A file the filter does not apply to (ids stored as numbers in a store someone brought) is read whole;
    the caller filters again (:func:`_keep_participants`) either way, and a text file is always read whole.
    """
    if fmt == "parquet":
        filters = None if participant_ids is None else [("participant_id", "in", list(participant_ids))]
        try:
            return _read_parquet(path, filesystem, columns, filters)
        except (pa.ArrowInvalid, pa.ArrowNotImplementedError, pa.ArrowTypeError):
            if filters is None:
                raise
            return _read_parquet(path, filesystem, columns, None)
    return pd.read_csv(
        path,
        sep=SEPARATORS[fmt],
        usecols=columns,
        parse_dates=[
            c for c in _DATETIME_COLUMNS[table] if columns is None or c in columns
        ],
    )


def _read_parquet(path: StorePath, filesystem, columns: list[str] | None, filters) -> pd.DataFrame:
    if filesystem is None:
        return pd.read_parquet(path, columns=columns, filters=filters)
    return pq.read_table(
        str(paths.fs_path(path, filesystem)), columns=columns, filesystem=filesystem, filters=filters
    ).to_pandas()


def _read_index_frame(
    path: StorePath,
    fmt: str,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
) -> pd.DataFrame:
    """Read a shard index, normalised the one way every caller wants it.

    **The index is not a canonical table and must never be read as one.** It
    carries ``participant_id`` and ``shard_idx`` and nothing else, so handing
    :func:`_read_frame` a *table* name asks ``read_csv`` to parse a
    ``timestamp``/``date``/``night_date`` the index does not have, and raises.
    That is exactly the failure :data:`_DATETIME_COLUMNS`'s
    ``SHARD_INDEX_STEM`` entry was added for -- but the fix then
    reached only one of the four places that read an index, so a sharded
    ``csv``/``tsv`` store could not be written past its first batch and could
    not be read back at all. Four call sites meant four chances to pass the
    wrong name; there is one now, and it is not parameterised by table.

    The ``astype``/``sort``/``reset_index`` was duplicated verbatim in
    :func:`_sync_shard_index` and :func:`read_shard_index`, and open-coded a
    third time as an ``int(...)`` in :func:`_read_sharded`. Same reasoning as
    :func:`plan_shards`: two derivations of one rule are two chances to
    disagree.
    """
    return (
        _read_frame(path, fmt, SHARD_INDEX_STEM, filesystem)
        .astype({"participant_id": schema.ID_DTYPE, "shard_idx": "int64"})
        .sort_values("participant_id", kind="stable")
        .reset_index(drop=True)
    )


def _normalise(frame: pd.DataFrame, table: str) -> pd.DataFrame:
    """Restore declared dtypes and meaningful empty strings after a read."""
    for column in _EMPTY_STRING_COLUMNS.get(table, []):
        if column in frame.columns:
            # csv/tsv cannot distinguish "" from missing; the canonical value
            # for "no flags fired" is the empty string, not a null.
            frame[column] = frame[column].fillna("")
    declared = {c: t for c, t in _DTYPES[table].items() if c in frame.columns}
    return frame.astype(declared)


def _check_supplied(tables: dict[str, pd.DataFrame]) -> None:
    """Refuse a table name this store does not know, or one it derives itself."""
    unknown = set(tables) - set(STORE_TABLES)
    if unknown:
        raise ValueError(
            f"unknown canonical table(s) {sorted(unknown)}; expected a subset of "
            f"{STORE_TABLES}"
        )
    derived = sorted(set(tables) & set(DERIVED_TABLES))
    if derived:
        sources = sorted({DERIVED_TABLES[name] for name in derived})
        raise ValueError(
            f"{derived} is derived by this store from {sources} and is never supplied: "
            f"pass the {sources} it comes from, and the store builds it at the same "
            "resolution, so the two cannot disagree"
        )


def _coverage_of(epochs: pd.DataFrame, epoch_length_s: int) -> pd.DataFrame:
    """The coverage table of an epochs frame. Imported here, used by every writer."""
    from riseup.preprocessing.tables import coverage as coverage_table

    return coverage_table.build_coverage_table(epochs, epoch_length_s)


def _read_epoch_keys(
    path: StorePath, fmt: str, filesystem: "pyarrow.fs.FileSystem | None" = None
) -> pd.DataFrame:
    """The columns of a stored epochs file the coverage table is built from, and no others."""
    if fmt == "parquet":
        if filesystem is None:
            frame = pd.read_parquet(path, columns=_COVERAGE_SOURCE_COLUMNS)
        else:
            frame = pq.read_table(
                str(paths.fs_path(path, filesystem)),
                columns=_COVERAGE_SOURCE_COLUMNS,
                filesystem=filesystem,
            ).to_pandas()
    else:
        frame = pd.read_csv(
            path, sep=SEPARATORS[fmt], usecols=_COVERAGE_SOURCE_COLUMNS, parse_dates=["timestamp"]
        )
    return frame.astype(
        {schema.PARTICIPANT_ID_COLUMN: schema.ID_DTYPE, schema.SESSION_COLUMN: schema.ID_DTYPE}
    )


def _derive_coverage_file(
    epochs_path: StorePath,
    coverage_path: StorePath,
    fmt: str,
    epoch_length_s: int,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
) -> int:
    """Build one coverage file from one stored epochs file, gated, written atomically.

    The unit both a writer resuming over an old store and :func:`derive_coverage`
    use: a single file gives a single file, shard *n* gives shard *n*. Returns the
    rows written.
    """
    table = _coverage_of(_read_epoch_keys(epochs_path, fmt, filesystem), epoch_length_s)
    _GATES["coverage"](table)
    write_frame_atomic(table, coverage_path, fmt, filesystem)
    return len(table)


@dataclass(frozen=True)
class CoverageTask:
    """One coverage file to derive, and the epochs file it is derived from.

    Attributes
    ----------
    epochs_path, coverage_path : Path or str
        In the same form as the root they came from.
    shard_idx : int or None
        The shard number, or ``None`` for a single-file table.
    """

    epochs_path: StorePath
    coverage_path: StorePath
    shard_idx: int | None


def plan_coverage(
    root: StorePath,
    *,
    epoch_length_s: int,
    tabular_format: str | None = None,
    overwrite: bool = False,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
    shards: list[int] | None = None,
) -> list[CoverageTask]:
    """Which coverage files a store lacks at one resolution, from listings alone.

    **It follows the epochs being built.** Where an epochs shard directory exists
    -- a batched run, finished, interrupted, or mid-rebuild beside the previous
    single file -- shard *n* of coverage comes from shard *n* of epochs, among
    the shards the epochs index names. Otherwise a single epochs file gives a
    single coverage file. Opens no file but the shard index.

    Parameters
    ----------
    root : Path or str
    epoch_length_s : int
        Which resolution. Required: a store may hold several.
    tabular_format : str, optional
    overwrite : bool, optional
        Plan every file, not only the missing ones.
    filesystem : pyarrow.fs.FileSystem, optional
    shards : list of int, optional
        Restrict to these shard numbers. Ignored for a single-file table.

    Returns
    -------
    list of CoverageTask
        Empty when nothing is missing.

    Raises
    ------
    FileNotFoundError
        If the store holds no epochs at this resolution.
    """
    root = paths.location(root, filesystem)
    fmt = resolve_format(root, tabular_format, filesystem)
    length = int(epoch_length_s)
    epochs_dir = canonical_shard_dir(root, "epochs", tabular_format=fmt, epoch_length_s=length, filesystem=filesystem)
    if not paths.is_dir(epochs_dir, filesystem):
        single = canonical_path(root, "epochs", tabular_format=fmt, epoch_length_s=length, filesystem=filesystem)
        if not paths.exists(single, filesystem):
            raise FileNotFoundError(f"the store at {root} holds no epochs at {length} s to derive coverage from")
        target = canonical_path(root, "coverage", tabular_format=fmt, epoch_length_s=length, filesystem=filesystem)
        return [CoverageTask(single, target, None)] if overwrite or not paths.exists(target, filesystem) else []

    coverage_dir = canonical_shard_dir(root, "coverage", tabular_format=fmt, epoch_length_s=length, filesystem=filesystem)
    names = sorted(
        (name, idx) for name, _ in paths.list_dir(epochs_dir, filesystem)
        if (idx := shard_idx_of_name(name, fmt)) is not None
    )
    index_path = paths.join(epochs_dir, f"{SHARD_INDEX_STEM}.{fmt}")
    if paths.exists(index_path, filesystem):
        known = set(_read_index_frame(index_path, fmt, filesystem)["shard_idx"])
        names = [(name, idx) for name, idx in names if idx in known]
    if shards is not None:
        selected = {int(i) for i in shards}
        names = [(name, idx) for name, idx in names if idx in selected]
    present = _present_shards(coverage_dir, root, fmt, filesystem) if not overwrite else set()
    return [
        CoverageTask(paths.join(epochs_dir, name), paths.join(coverage_dir, name), idx)
        for name, idx in names
        if idx not in present
    ]


def coverage_source_bytes(
    tasks: list[CoverageTask],
    *,
    tabular_format: str,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
) -> int:
    """Bytes deriving these coverage files reads: the epoch keys only.

    Parquet: the three key columns' compressed size, from each file's footer, so
    the figure is exact and the pricing opens no column chunk. Text formats
    cannot read a column without the file, so there it is the file's size.
    """
    return column_bytes(
        [task.epochs_path for task in tasks],
        _COVERAGE_SOURCE_COLUMNS,
        tabular_format=tabular_format,
        filesystem=filesystem,
    )


def column_bytes(
    files: list[StorePath],
    columns: list[str],
    *,
    tabular_format: str,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
) -> int:
    """Bytes a read of only ``columns`` from these stored files moves.

    The one definition of what a column-projected read costs, used to price
    the coverage derivation and the windowing sweep before either reads a row.
    Parquet: the named columns' compressed size, summed from each file's
    footer, so the figure is exact and no column chunk is opened. Text formats
    cannot read a column without reading the file, so there it is each file's
    size.
    """
    wanted = set(columns)
    total = 0
    for path in files:
        if tabular_format != "parquet":
            total += paths.size(path, filesystem)
            continue
        metadata = pq.ParquetFile(paths.fs_path(path, filesystem), filesystem=filesystem).metadata
        for group in range(metadata.num_row_groups):
            row_group = metadata.row_group(group)
            for column in range(row_group.num_columns):
                chunk = row_group.column(column)
                if chunk.path_in_schema in wanted:
                    total += chunk.total_compressed_size
    return total


def table_files(
    root: StorePath,
    table: str,
    *,
    shards: "list[int] | set[int] | None" = None,
    tabular_format: str | None = None,
    epoch_length_s: int | None = None,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
) -> list[StorePath]:
    """The stored files a read of ``table`` opens, from listings and the shard index only.

    What a caller hands :func:`column_bytes` to price a read before making it.
    A sharded table gives the files of the shards in ``shards`` among those its
    index names (every one when ``None``); a single-file table gives its one
    file whatever ``shards`` says, since a single file is read whole -- the
    same precedence :func:`read_canonical_tables` applies.

    Raises
    ------
    FileNotFoundError
        If the table exists in neither layout.
    """
    root = paths.location(root, filesystem)
    fmt = resolve_format(root, tabular_format, filesystem)
    entries = _table_files(root, table, fmt, epoch_length_s, filesystem)
    if shards is None:
        return [path for path, _, _ in entries]
    wanted = {int(i) for i in shards}
    return [path for path, _, idx in entries if idx is None or idx in wanted]


def epoch_table_columns(
    root: StorePath,
    epoch_length_s: int,
    *,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
) -> list[str] | None:
    """The epoch table's column names at one resolution, from its first file only.

    What a consumer naming channels checks them against before pricing or
    reading anything (an array model's channels). Parquet: the schema in the
    footer of the table's first file (the single file, or the first shard the
    index names), read with ``pyarrow.parquet.read_schema`` through
    ``filesystem``, so it is remote-safe and opens no row group. A text format
    (local only): its header line.

    Returns
    -------
    list of str or None
        ``None`` when the table is absent at that resolution.
    """
    try:
        files = table_files(root, "epochs", epoch_length_s=epoch_length_s, filesystem=filesystem)
    except FileNotFoundError:
        return None
    if not files:
        return None
    fmt = resolve_format(paths.location(root, filesystem), None, filesystem)
    if fmt == "parquet":
        return list(pq.read_schema(paths.fs_path(files[0], filesystem), filesystem=filesystem).names)
    return list(pd.read_csv(paths.fs_path(files[0], filesystem), sep=SEPARATORS[fmt], nrows=0).columns)


def epoch_columns_without_values(
    root: StorePath,
    epoch_length_s: int,
    columns: "list[str] | tuple[str, ...]",
    *,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
) -> list[str]:
    """The named epoch-table columns that hold no value in any row, from parquet footers only.

    A conformant epoch table has a column for every declared channel, so a
    channel the device does not record is a column null in every row (``enmo``
    on All of Us). A consumer feeding a model channels checks them here before
    pricing or reading anything: such a channel would be fed as masks
    everywhere, absence looking like data. :func:`columns_without_values` on
    the epoch table at this resolution, reading footers only: a row group
    without statistics for a column says nothing, and the column is not
    returned; a text table (local only) has no footer and is not checked.

    Returns
    -------
    list of str
        In ``columns``' order; empty when none is null throughout, or when the
        table is absent at that resolution or is a text table.
    """
    return columns_without_values(root, "epochs", columns, epoch_length_s=epoch_length_s, filesystem=filesystem)


def columns_without_values(
    root: StorePath,
    table: str,
    columns: "list[str] | tuple[str, ...]",
    *,
    epoch_length_s: int | None = None,
    read_unrecorded: bool = False,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
) -> list[str]:
    """The named columns of a canonical table that hold no value in any row.

    A conformant table carries every column its schema declares, so what a
    device or pathway does not produce is a column null in every row (the
    ``prv_*`` columns of ``intervals`` on an accelerometer-only root). Whether
    a column holds a value is a measured fact of the root, asked here before a
    consumer offers or reads it.

    Parquet: each file's row-group statistics (``null_count`` against the row
    group's rows) are read through ``filesystem``, so it is remote-safe and
    opens no column chunk -- one footer per file, a shard directory's every
    shard; the reading stops after the first file by whose end every column
    named is known to hold a value. A column is returned only when every row
    group of every file is known to hold no value of it; a column a file does
    not carry holds no value there.

    Where the footers cannot tell (a row group written without statistics for
    the column; a text table, which has no footer), ``read_unrecorded`` decides:
    false, the column is not returned (nothing is said of it); true **on a
    local root**, the column itself is read from that file and its values
    counted. On a remote root nothing is ever read beyond footers, whatever
    ``read_unrecorded`` says, and a column the footers cannot tell of is not
    returned.

    Parameters
    ----------
    root : Path or str
    table : str
        A canonical table's name (``"intervals"``, ``"epochs"``, ...).
    columns : sequence of str
        The columns asked about.
    epoch_length_s : int, optional
        The resolution, for a table that has one.
    read_unrecorded : bool
        Read a column's values where no footer tells (local roots only).
    filesystem : pyarrow.fs.FileSystem, optional

    Returns
    -------
    list of str
        In ``columns``' order; empty when none is without values, when the
        table is absent, or when nothing can be told.
    """
    try:
        files = table_files(root, table, epoch_length_s=epoch_length_s, filesystem=filesystem)
    except FileNotFoundError:
        return []
    if not files:
        return []
    fmt = resolve_format(paths.location(root, filesystem), None, filesystem)
    may_read = read_unrecorded and filesystem is None and not paths.is_remote(root)
    if fmt != "parquet" and not may_read:
        return []
    empty = dict.fromkeys(columns, True)
    for path in files:
        if fmt != "parquet":
            header = list(pd.read_csv(path, sep=SEPARATORS[fmt], nrows=0).columns)
            asked = [c for c in empty if empty[c] and c in header]
            if asked:
                frame = pd.read_csv(path, sep=SEPARATORS[fmt], usecols=asked, dtype="string")
                for column in asked:
                    if frame[column].notna().any():
                        empty[column] = False
        else:
            metadata = pq.ParquetFile(paths.fs_path(path, filesystem), filesystem=filesystem).metadata
            untold: set[str] = set()
            for group in range(metadata.num_row_groups):
                row_group = metadata.row_group(group)
                for position in range(row_group.num_columns):
                    chunk = row_group.column(position)
                    name = chunk.path_in_schema
                    if not empty.get(name) or name in untold:
                        continue
                    stats = chunk.statistics
                    if stats is None or not stats.has_null_count:
                        untold.add(name)
                    elif stats.null_count < row_group.num_rows:
                        empty[name] = False
            if untold and may_read:
                frame = pd.read_parquet(path, columns=sorted(untold))
                for column in untold:
                    if frame[column].notna().any():
                        empty[column] = False
            else:
                for column in untold:
                    empty[column] = False
        if not any(empty.values()):
            return []
    return [column for column, null in empty.items() if null]


def coverage_matches(
    task: CoverageTask,
    *,
    epoch_length_s: int,
    tabular_format: str,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
) -> bool:
    """Whether a stored coverage file is exactly the coverage of its epochs file.

    Read-only: rebuilds from the epoch keys (priced like a derivation, by
    :func:`coverage_source_bytes`) and compares with what is stored.
    """
    rebuilt = _coverage_of(_read_epoch_keys(task.epochs_path, tabular_format, filesystem), int(epoch_length_s))
    stored = _normalise(_read_frame(task.coverage_path, tabular_format, "coverage", filesystem), "coverage")
    return stored.reset_index(drop=True).equals(rebuilt)


def derive_coverage(
    root: StorePath,
    *,
    epoch_length_s: int,
    tabular_format: str | None = None,
    overwrite: bool = False,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
    shards: list[int] | None = None,
    progress: bool = True,
) -> list[StorePath]:
    """Write the coverage table of a stored epochs table, in the layout the epochs have.

    For a store whose tables were written without it (a store someone brought,
    written outside RISE UP's writers) and for a writer that keeps an epochs
    file already on disk. Executes :func:`plan_coverage`: reads
    only ``participant_id``, ``session_id`` and ``timestamp`` of each epochs file
    (priced by :func:`coverage_source_bytes`), gates each coverage file and
    writes it atomically. A sharded table gets the epochs index first, as every
    batched writer here writes it, and its completion marker only when the
    epochs directory is marked and every shard the index names is present.
    With ``overwrite`` the coverage directory's marker is removed first
    (:func:`_sync_shard_index`), so a derivation killed before its marker
    reads ``partial``. A ``shards`` chunk under ``overwrite`` that finishes is
    re-marked by its own finalize, since the other shards are present: between
    chunks the table reads complete over files of two derivations, which agree
    while the epochs and the derivation are unchanged.

    Parameters
    ----------
    root, epoch_length_s, tabular_format, overwrite, filesystem, shards
        As :func:`plan_coverage`.
    progress : bool, optional

    Returns
    -------
    list
        The coverage files written by this call.
    """
    root = paths.location(root, filesystem)
    fmt = resolve_format(root, tabular_format, filesystem)
    length = int(epoch_length_s)
    tasks = plan_coverage(
        root, epoch_length_s=length, tabular_format=fmt, overwrite=overwrite, filesystem=filesystem, shards=shards
    )
    epochs_dir = canonical_shard_dir(root, "epochs", tabular_format=fmt, epoch_length_s=length, filesystem=filesystem)
    index_path = paths.join(epochs_dir, f"{SHARD_INDEX_STEM}.{fmt}")
    index = None
    if paths.is_dir(epochs_dir, filesystem) and paths.exists(index_path, filesystem):
        index = _read_index_frame(index_path, fmt, filesystem)
        coverage_dir = canonical_shard_dir(root, "coverage", tabular_format=fmt, epoch_length_s=length, filesystem=filesystem)
        paths.mkdir(coverage_dir, filesystem)
        _sync_shard_index(coverage_dir, index, fmt, filesystem, overwrite=overwrite)

    written: list[StorePath] = []
    for task in tqdm(tasks, desc=f"Deriving coverage at {length} s", leave=False, disable=not progress):
        _derive_coverage_file(task.epochs_path, task.coverage_path, fmt, length, filesystem)
        written.append(task.coverage_path)

    if index is not None and paths.exists(complete_marker_path(epochs_dir), filesystem) and not pending_canonical_shards(
        root, "coverage", shard_index=index, tabular_format=fmt, epoch_length_s=length, filesystem=filesystem
    ):
        finalize_canonical_table(
            root, "coverage", shard_index=index, tabular_format=fmt, epoch_length_s=length, filesystem=filesystem
        )
    return written


def write_canonical_tables(
    tables: dict[str, pd.DataFrame],
    root: StorePath,
    *,
    tabular_format: str | None = None,
    persons_per_shard: int | None = None,
    epoch_length_s: int | None = None,
    validate: bool = True,
    overwrite: bool = False,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
) -> dict[str, StorePath]:
    """Write canonical tables into the store at ``root``.

    Every table is validated against its conformance gate **before any bytes
    are written**, so a partially-written store cannot contain a
    non-conformant table.

    Parameters
    ----------
    tables : dict
        Table name -> frame. Keys must be a subset of
        :data:`STORE_TABLES` other than the :data:`DERIVED_TABLES`; a caller
        with only epochs passes only ``{"epochs": df}``. **The coverage table is
        written with every epochs frame**, built from it here
        (:data:`DERIVED_TABLES`): rewritten whenever the epochs are, and derived
        from the stored epochs when those are kept and it is absent.
    root : Path
        Dataset root -- never hardcoded.
    tabular_format : str, optional
        Defaults to the root's declared ``TabularFileFormat``.
    persons_per_shard : int, optional
        ``None`` (default) writes one file per table. An integer writes a
        directory of ``shard_XXXXX`` files, at most this many participants
        each, plus an ``index`` mapping ``participant_id`` to ``shard_idx`` -- the
        layout the All of Us vendor cache uses at scale. Use it when
        a cohort is too large for one file per table.
    epoch_length_s : int, optional
        Only needed to name the epochs file when the epochs frame is empty;
        otherwise read off the frame.
    validate : bool, optional
        Run the conformance gates first. Default True, and leaving it True is
        the recommended path.
    overwrite : bool, optional
        Default False: a table that already exists, **in either form** (a
        single file or a shard directory), is left untouched, so a write
        without ``overwrite`` never lands beside a table's other form, nor
        removes it. A ``complete`` table's path is returned (the form it has);
        a ``partial`` or ``stale`` one (:func:`canonical_table_state`) is
        refused, since its path would name an unfinished table as if it were
        written. With ``overwrite`` the table is replaced and its other form
        removed: a single-file write first removes the table's shard directory
        (:func:`_write_single_file`), a sharded write first removes its own
        directory (:func:`_write_sharded`) and its marker the single file
        (:func:`_mark_table_complete`).

    Returns
    -------
    dict
        Table name -> the path written (the file, or the directory when
        sharded), or the path of the complete table kept.

    Raises
    ------
    ValueError
        For an unknown table name, or an empty epochs frame with no
        ``epoch_length_s``.
    schema.SchemaError
        If a table fails its conformance gate.
    FileExistsError
        Without ``overwrite``, if a table this call would keep is ``partial``
        or ``stale``. Checked for every table before any bytes are written.
    """
    root = paths.location(root, filesystem)
    fmt = resolve_format(root, tabular_format, filesystem)

    _check_supplied(tables)
    if persons_per_shard is not None and persons_per_shard < 1:
        raise ValueError(f"persons_per_shard must be >= 1, got {persons_per_shard}")

    # Validate everything up front: a store half-written with a bad table is
    # worse than one not written at all. The caller's tables first, so a bad
    # epochs frame is refused by its own gate before coverage is derived from it.
    if validate:
        for name, frame in tables.items():
            _GATES[name](frame)
    length = _epoch_length_of(tables["epochs"], epoch_length_s) if "epochs" in tables else None
    frames = dict(tables)
    if "epochs" in tables:
        frames["coverage"] = _coverage_of(tables["epochs"], length)
        if validate:
            _GATES["coverage"](frames["coverage"])

    order = [t for t in STORE_TABLES if t in frames]
    lengths = {name: length if name in PER_RESOLUTION_TABLES else None for name in order}
    states = {
        name: canonical_table_state(root, name, tabular_format=fmt, epoch_length_s=lengths[name], filesystem=filesystem)
        for name in order
    }
    # A table present in either form is kept without `overwrite`, whichever form this call writes. Coverage
    # follows its epochs: rewritten whenever they are, so the two cannot disagree, and kept when they are --
    # unless it is missing, when it is derived from the epochs on disk rather than from this frame, which
    # was not written.
    writes_epochs = "epochs" in frames and (overwrite or states["epochs"] == STATE_ABSENT)
    kept = [
        name for name in order
        if states[name] != STATE_ABSENT and not (overwrite or (name == "coverage" and writes_epochs))
    ]
    # A kept table's path is returned as if written, so it must name a finished table. Refused here, before
    # any bytes, like the gates above.
    unfinished = {name: states[name] for name in kept if states[name] != STATE_COMPLETE}
    if unfinished:
        found = ", ".join(f"{name} is {state}" for name, state in unfinished.items())
        raise FileExistsError(
            f"Not written: {found} in {wearables_dir(root)}. A partial table is a shard directory with no "
            f"{COMPLETE_MARKER} marker (a build stopped part way); a stale one is the previous build's single "
            "file beside such a directory. A write without overwrite keeps an existing table and returns its "
            "path only when that table is complete. Pass overwrite=True to replace it, or finish the build "
            "that is writing it first."
        )

    written: dict[str, StorePath] = {}
    for name in order:
        single = canonical_path(root, name, tabular_format=fmt, epoch_length_s=lengths[name], filesystem=filesystem)
        sharded = canonical_shard_dir(root, name, tabular_format=fmt, epoch_length_s=lengths[name],
                                      filesystem=filesystem)
        if name in kept:
            written[name] = single if paths.exists(single, filesystem) else sharded
            continue
        written[name] = single if persons_per_shard is None else sharded
        if name == "coverage" and not writes_epochs:
            derive_coverage(root, epoch_length_s=length, tabular_format=fmt, filesystem=filesystem, progress=False)
            continue
        if persons_per_shard is None:
            _write_single_file(frames[name], single, sharded, fmt, filesystem)
        else:
            _write_sharded(frames[name], sharded, single, fmt, persons_per_shard, filesystem)

    return written


def plan_shards(participant_ids, *, persons_per_shard: int) -> pd.DataFrame:
    """Assign participants to shards: the store's one sharding rule.

    Pure. Both writers go through this -- :func:`write_canonical_tables`, which
    has the whole cohort in one frame, and :func:`write_canonical_shard`, which
    never sees more than one batch. Two derivations of "where does a shard end"
    would be two chances to disagree, which is the reasoning
    the All of Us vendor cache already applies to its own shards.

    Parameters
    ----------
    participant_ids : iterable of str
        The cohort. Deduplicated and sorted here, so a caller may pass them in
        any order and duplicates are harmless.
    persons_per_shard : int
        Maximum participants per shard. Keyword-only and undefaulted: it
        decides the whole on-disk layout, and a silent change would orphan
        every shard already written.

    Returns
    -------
    pandas.DataFrame
        ``participant_id`` (``string``) -> ``shard_idx`` (``int64``), ascending.
        Empty input yields an empty frame with those columns and dtypes.

    Notes
    -----
    Sorting is **lexicographic**, now that identifiers are strings
    (``"sub-10" < "sub-9"``). That is fine -- assignment only needs to be
    *stable*, and writer and reader agree because both go through the index
    this produces -- but it is not numeric order, so do not read a shard number
    as a rank.

    Participants are never split across shards, which is what lets a
    cohort-subset read open only the shards that actually hold it.

    Examples
    --------
    >>> plan_shards(["sub-002", "sub-001", "sub-003"], persons_per_shard=2)
      participant_id  shard_idx
    0        sub-001          0
    1        sub-002          0
    2        sub-003          1
    """
    if persons_per_shard < 1:
        raise ValueError(f"persons_per_shard must be >= 1, got {persons_per_shard}")
    persons = sorted({str(person) for person in participant_ids})
    return pd.DataFrame(
        {
            "participant_id": pd.array(persons, dtype=schema.ID_DTYPE),
            "shard_idx": pd.array(
                [i // persons_per_shard for i in range(len(persons))], dtype="int64"
            ),
        }
    )


def _shard_members(shard_index: pd.DataFrame, shard_idx: int) -> list[str]:
    """The participants one shard holds, per the plan."""
    members = shard_index.loc[
        shard_index["shard_idx"].astype("int64") == int(shard_idx), "participant_id"
    ]
    return sorted(str(person) for person in members)


def _write_single_file(
    frame: pd.DataFrame,
    single: StorePath,
    sharded: StorePath,
    fmt: str,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
) -> None:
    """Write one table as its single file, first removing the table's shard directory.

    The mirror of :func:`_mark_table_complete`, reached only when the table is
    absent or replaced (``overwrite``): a single file written beside a shard
    directory of its table would hold other rows than the directory, while the
    store reads that pair as the one :func:`coalesce_canonical_table` leaves,
    holding the same rows. The directory goes first, so a crash between the two
    leaves the table absent, or the previous build's single file alone, never
    two forms that disagree. The file is written through
    :func:`write_frame_atomic`, so a crash during the write leaves no truncated
    file that reads as complete.
    """
    if paths.is_dir(sharded, filesystem):
        paths.remove_tree(sharded, filesystem)
    write_frame_atomic(frame, single, fmt, filesystem)


def _write_sharded(
    frame: pd.DataFrame,
    directory: StorePath,
    single: StorePath,
    fmt: str,
    persons_per_shard: int,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
) -> None:
    """Write one table as ``shard_XXXXX`` files plus a ``participant_id`` index.

    The whole-cohort writer. :func:`write_canonical_shard` produces the *same*
    layout one batch at a time; the two are interchangeable by construction
    because both take their assignment from :func:`plan_shards`.

    Reached only when the table is absent or replaced (``overwrite``), so a
    shard directory already there is a previous build's, and it is removed
    first, with its marker and any shard a superseded plan left. A crash
    before the new marker therefore leaves no marked directory (the table
    reads ``partial`` or ``absent``, or ``stale`` beside the previous build's
    single file), never a directory still marked complete over shards of two
    builds.
    """
    if paths.is_dir(directory, filesystem):
        paths.remove_tree(directory, filesystem)
    paths.mkdir(directory, filesystem)
    index = plan_shards(
        frame["participant_id"].unique() if not frame.empty else [],
        persons_per_shard=persons_per_shard,
    )
    shard_indices = sorted(int(i) for i in index["shard_idx"].unique())

    for shard_idx in tqdm(
        shard_indices, desc=f"Writing {paths.basename(directory)} shards", leave=False
    ):
        members = _shard_members(index, shard_idx)
        shard = frame[frame["participant_id"].isin(members)]
        _write_frame(
            shard,
            paths.join(directory, f"{SHARD_STEM.format(idx=shard_idx)}.{fmt}"),
            fmt,
            filesystem,
        )

    if not shard_indices:
        # An empty table still gets a shard, so a reader finds the schema
        # rather than an empty directory it cannot distinguish from a
        # never-written one.
        _write_frame(
            frame, paths.join(directory, f"{SHARD_STEM.format(idx=0)}.{fmt}"), fmt, filesystem
        )

    _write_frame(index, paths.join(directory, f"{SHARD_INDEX_STEM}.{fmt}"), fmt, filesystem)
    # A whole-cohort write is complete by construction. Writing the marker here
    # too is what lets a reader ask `require_complete=True` of any sharded
    # store without first having to know which writer made it.
    _mark_table_complete(directory, single, fmt, n_shards=max(len(shard_indices), 1), filesystem=filesystem)


def _mark_table_complete(
    directory: StorePath,
    single: StorePath,
    fmt: str,
    *,
    n_shards: int,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
) -> StorePath:
    """Mark a canonical table's shard directory complete, first removing the single file it supersedes.

    The one way a canonical table's directory is marked: by
    :func:`finalize_canonical_table` and by the whole-cohort sharded writer,
    each passing the table's single file (:func:`canonical_path`). It is reached
    only in a rebuild of the table (the batch loop's, or ``overwrite``: a write
    without it leaves an existing table alone, in either form), so a single file
    of the same table that is already there is a previous build's (the
    runners' ``overwrite`` removes it before their first batch,
    :func:`discard_for_rebuild`; shards written over it otherwise leave it
    readable, as ``stale``, until now), and it is
    removed **before** the marker is written: a crash between the two leaves an
    unmarked directory alone, which reads as ``partial`` and is refused, never
    the previous build read as complete. With its mirror,
    :func:`_write_single_file` (a single-file write first removes the table's
    shard directory), the store's writers leave a single file beside a marked
    directory only as :func:`coalesce_canonical_table` writes it, holding the
    same rows (:func:`canonical_table_state`).
    """
    if paths.exists(single, filesystem):
        paths.remove_file(single, filesystem)
    return write_complete_marker(directory, fmt, n_shards=n_shards, filesystem=filesystem)


def complete_marker_path(directory: StorePath) -> StorePath:
    """Where the completion marker for a shard directory lives.

    Public because ``io/features.py`` marks its own store and must not spell
    the join itself -- the one-definition rule ``io/`` exists to enforce.
    """
    return paths.join(directory, COMPLETE_MARKER)


#: The build record's file name, at the top of ``wearables/``.
BUILD_RECORD: str = "_BUILD.json"


def build_record_path(root: StorePath) -> StorePath:
    """Where the canonical store's build record lives: ``wearables/_BUILD.json``."""
    return paths.join(wearables_dir(root), BUILD_RECORD)


def read_build_record(
    root: StorePath, *, filesystem: "pyarrow.fs.FileSystem | None" = None
) -> dict | None:
    """Which build of the canonical tables this store holds, or ``None``.

    ``{"build_id", "started_utc", "finished_utc", "complete", "command"}``, and
    for a build that recorded them, what it was made with:
    ``{"runner", "settings", "unhashed", "software", "commit", "fingerprint"}``
    (``build_settings.BuildSettings.record``). ``None`` for a store built before
    build records existed: its build is **unknown**, which is not the same as
    out of date, and nothing may treat it as either.
    """
    path = build_record_path(root)
    if not paths.exists(path, filesystem):
        return None
    try:
        return json.loads(paths.read_text(path, filesystem))
    except (ValueError, OSError):
        return None


def complete_build_id(
    root: StorePath, *, filesystem: "pyarrow.fs.FileSystem | None" = None
) -> str | None:
    """The id of the store's build when that build is complete, else ``None`` (unknown).

    The one reading of the build record for what is derived from the tables
    (a feature set, normalisation statistics, a run) to record as the build it
    read. An unfinished build is unknown, as is a store with no record
    (:func:`read_build_record`).
    """
    return _finished_build_id(read_build_record(root, filesystem=filesystem))


def _finished_build_id(record: dict | None) -> str | None:
    """The record's build id when it says the build finished, else ``None``: the rule :func:`complete_build_id`
    and :func:`last_build` both read."""
    return record.get("build_id") if record and record.get("complete") else None


#: What :func:`last_build` finds. No record: the build is unknown, never out of date.
BUILD_UNRECORDED: str = "unrecorded"
#: The record says the build finished.
BUILD_FINISHED: str = "finished"
#: The build has not finished, and a run is writing the dataset now.
BUILD_RUNNING: str = "running"
#: The build has not finished, and no run is writing the dataset: it stopped.
BUILD_STOPPED: str = "stopped"


@dataclass(frozen=True)
class LastBuild:
    """Whether the store's last recorded build finished, as :func:`last_build` reads it.

    Attributes
    ----------
    state : str
        :data:`BUILD_UNRECORDED`, :data:`BUILD_FINISHED`, :data:`BUILD_RUNNING`
        or :data:`BUILD_STOPPED`.
    record : dict or None
        The build record (:func:`read_build_record`); ``None`` when there is none.
    marker : dict or None
        The dataset's run marker (``io/run_marker``) when ``state`` is
        :data:`BUILD_RUNNING`, else ``None``.
    marker_state : str or None
        That marker's ``run_marker.marker_state``: live, or unverifiable (on
        another machine).
    """

    state: str
    record: dict | None = None
    marker: dict | None = None
    marker_state: str | None = None

    @property
    def unfinished(self) -> bool:
        """Whether a build was recorded and has not finished, running or stopped."""
        return self.state in (BUILD_RUNNING, BUILD_STOPPED)

    @property
    def started_utc(self) -> str | None:
        """When the last recorded build started (ISO 8601, UTC), where the record says."""
        return (self.record or {}).get("started_utc")


def last_build(
    root: StorePath, *, filesystem: "pyarrow.fs.FileSystem | None" = None
) -> LastBuild:
    """Did the store's last recorded build finish? The one reading of the build record beside the run marker.

    The table states (:func:`canonical_table_state`) say whether each table is
    finished, not whether the build that wrote it did: a build that stops before
    marking its tables can leave an earlier build's tables reading as complete
    (a build begun without ``overwrite`` at another resolution, or a store from
    a version of RISE UP whose ``overwrite`` kept them). The record says.

    - **No record** (built before records existed, or brought):
      :data:`BUILD_UNRECORDED`, unknown and never out of date.
    - **A finished record** (:func:`complete_build_id` is its id):
      :data:`BUILD_FINISHED`.
    - **An unfinished record** and a run writing the dataset now (a marker whose
      process is alive, or one written on another machine, which cannot be
      checked from here; ``io/run_marker``): :data:`BUILD_RUNNING`. The run may
      be the build itself or another run the marker names.
    - **An unfinished record** and no such run (no marker, or one whose process
      is dead): :data:`BUILD_STOPPED`. The tables may be from an earlier build.

    ``riseup.run.check_tables`` reports it, and the dashboard's Dataset and
    Preprocess tabs say it.
    """
    record = read_build_record(root, filesystem=filesystem)
    if record is None:
        return LastBuild(BUILD_UNRECORDED)
    if _finished_build_id(record) is not None:
        return LastBuild(BUILD_FINISHED, record)
    marker = run_marker.read_marker(root, filesystem)
    state = None if marker is None else run_marker.marker_state(marker)
    if state is not None and state != run_marker.STALE:
        return LastBuild(BUILD_RUNNING, record, marker, state)
    return LastBuild(BUILD_STOPPED, record)


def is_other_build(recorded: str | None, current: str | None) -> bool:
    """Whether something recorded as read from build ``recorded`` was read from another build than ``current``.

    True only when both are known and differ. ``None`` (or empty) on either
    side is *unknown*, never *out of date* (:func:`read_build_record`): a
    feature set, statistics or a run made before build records existed, or a
    store without one, is accepted. A known difference is refused by every
    reader that checks it (``tabular.check_store``, ``normalise.load_or_fit``,
    the sweep's resume, an embeddings source), because a rebuild can change the
    values derived from the tables (a wear rule, an adapter fix).
    """
    return bool(recorded) and bool(current) and recorded != current


def start_build(
    root: StorePath,
    *,
    command: str,
    overwrite: bool,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
    settings: BuildSettings | None = None,
) -> str:
    """Open a build of the canonical tables, or resume the one in progress.

    A **resume** (no ``overwrite``, and a record left unfinished by an
    interrupted run) keeps that build's id: the tables it finishes are the
    same build. Anything else -- ``overwrite``, no record, or a finished one --
    starts a new build with a new id, written *before* anything is deleted, so
    a half-rebuilt store never carries the previous build's id.

    ``settings`` (``build_settings.BuildSettings``) is what the build is made
    with: a new build records it, and a resume is refused when its fingerprint
    differs from the one the build was started with, since finishing it would
    mix two builds in one store. A build that recorded no fingerprint resumes:
    unknown is never a mismatch.

    Why an id and not a content hash: hashing the tables means reading all of
    them, which on a cohort-scale bucket is exactly the byte volume the
    platform's egress alert counts. The id costs one small file.

    Returns
    -------
    str
        The build id, for a feature store computed in the same run to record.

    Raises
    ------
    BuildSettingsMismatch
        A resume whose settings or software differ from the build's.
    """
    existing = read_build_record(root, filesystem=filesystem)
    if existing and not overwrite and not existing.get("complete") and existing.get("build_id"):
        if settings is not None and existing.get("fingerprint") not in (None, settings.fingerprint):
            raise BuildSettingsMismatch(
                "this store's unfinished build was started with different settings, so resuming it would "
                "mix two builds in one store:\n  - " + "\n  - ".join(settings.differences(existing))
                + "\nResume with the settings it was started with, or rebuild with --overwrite.")
        return str(existing["build_id"])
    record = {
        "build_id": uuid.uuid4().hex,
        "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "finished_utc": None,
        "complete": False,
        "command": command,
        **(settings.record() if settings is not None else {}),
    }
    paths.write_text(build_record_path(root), json.dumps(record, indent=2) + "\n", filesystem)
    return record["build_id"]


def finish_build(
    root: StorePath, build_id: str, *, filesystem: "pyarrow.fs.FileSystem | None" = None
) -> None:
    """Mark the build complete, once every table of the store is finalized."""
    record = read_build_record(root, filesystem=filesystem) or {"build_id": build_id}
    record.update(
        build_id=build_id,
        complete=True,
        finished_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    )
    paths.write_text(build_record_path(root), json.dumps(record, indent=2) + "\n", filesystem)


def write_complete_marker(
    directory: StorePath,
    fmt: str,
    *,
    n_shards: int,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
) -> StorePath:
    """Stamp a shard directory as complete.

    Carries no participant identifiers and no participant counts -- only the
    shape of the layout -- so nothing in it is disclosive.

    Public for the same reason as :func:`complete_marker_path`: the derived
    feature store stamps itself with **this** writer rather than a second one:
    a zero-byte ``""`` would borrow the constant and drop the lesson recorded
    on :data:`COMPLETE_MARKER` -- a bare existence marker cannot say *what* it
    completed.
    """
    path = complete_marker_path(directory)
    payload = {
        "layout_version": SHARD_LAYOUT_VERSION,
        "n_shards": int(n_shards),
        "tabular_format": fmt,
        "written_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }
    paths.write_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n", filesystem)
    return path


# --- batched writing --------------------------------------------------------
#
# A cohort-scale store cannot be written in one call: its epoch table far
# exceeds memory in pandas, against a container's memory cap.
# `write_canonical_tables` takes every row of a table in one frame, so it is
# the wrong shape for that, and so is accumulating every participant's frames to
# concatenate at the end.
#
# The design is `materialize/`'s, adopted rather than reinvented: the index is
# the persisted authority for what SHOULD exist, `pending` is expected minus
# present, and a `_COMPLETE` marker written last is the checkpoint. A batch is
# a shard. The layout produced is exactly what `write_canonical_tables(
# persons_per_shard=...)` produces, which is what keeps `_read_sharded`
# unchanged and makes the two writers interchangeable.


def write_canonical_shard(
    tables: dict[str, pd.DataFrame],
    root: StorePath,
    *,
    shard_idx: int,
    shard_index: pd.DataFrame,
    tabular_format: str | None = None,
    epoch_length_s: int | None = None,
    validate: bool = True,
    overwrite: bool = False,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
    sync_cache: set | None = None,
) -> dict[str, StorePath]:
    """Write one batch's rows as shard ``shard_idx`` of each table.

    The batched counterpart of :func:`write_canonical_tables`. A run holds one
    batch in memory, writes it, and drops it; the store grows shard by shard.

    Parameters
    ----------
    tables : dict
        Table name -> this batch's frame. Keys must be a subset of
        :data:`STORE_TABLES` other than the :data:`DERIVED_TABLES`: the
        coverage shard is built here from the epochs shard, as
        :func:`write_canonical_tables` builds it. A table may legitimately be **empty** for a
        batch -- nobody in it logged sleep, say -- and still gets a shard file,
        so a reader finds the schema rather than a hole.
    root : Path or str
        Dataset root, or a bucket URI (with ``filesystem``).
    shard_idx : int
        Which shard this batch is. Must appear in ``shard_index``.
    shard_index : pandas.DataFrame
        The **whole** plan from :func:`plan_shards`, not just this shard's
        share. Written out on the first call and compared on every later one,
        so a plan that moved under a half-built store is caught rather than
        silently mixed in.
    tabular_format, epoch_length_s, validate, overwrite, filesystem
        As :func:`write_canonical_tables`. ``epoch_length_s`` matters more here:
        a batch whose epochs frame is empty cannot name its own file, so pass
        it explicitly when driving a run.
    sync_cache : set, optional
        A caller-owned set the driver keeps for the whole run. An index file
        whose path is in it has already been written or compared **in this
        process**, so :func:`_sync_shard_index` skips the read. ``None``
        (default) compares on every call, which is the behaviour every store
        was written under. On the cohort run the compare cost 3 tables x every
        batch in GCS reads of a cohort-sized index; with one set per run it costs at most three.

    Returns
    -------
    dict
        Table name -> the shard file written (or the existing one, when it was
        already there and ``overwrite`` is False).

    Raises
    ------
    ValueError
        For an unknown table name; if ``shard_idx`` is not in the plan; if a
        frame carries a participant the plan assigns to a different shard; or
        if a stored index disagrees with ``shard_index``.
    schema.SchemaError
        If a table fails its conformance gate.

    Notes
    -----
    **Per-batch gating is complete, not a relaxation.** Every check in
    ``schema.py``'s gates is per-row or per-participant-group, with two
    exceptions, both handled structurally rather than by hoping:

    - the global ``(participant_id, timestamp)`` uniqueness key -- enforced
      instead by the subset check below, since a participant lives in exactly
      one shard and so cannot contribute rows from two batches;
    - "exactly one ``epoch_length_s`` per table" -- a batch at another
      resolution is named into a *different directory* by
      :func:`table_stem`, so two resolutions cannot land in one shard set.
      That is the same structural argument the module docstring makes about
      resolution living in the filename.

    **Resumption is the OVERWRITE guard, per shard.** ``overwrite=False``
    leaving an existing target untouched *is* the checkpoint: pair this with
    :func:`pending_canonical_shards` and a run that died at batch 40 of 100
    resumes at 40 rather than restarting.

    **``overwrite=True`` is a rebuild.** Each table's :data:`COMPLETE_MARKER`
    is removed before its first shard is written (:func:`_sync_shard_index`),
    so the table reads ``partial`` until :func:`finalize_canonical_table`
    marks it again. This writer alone cannot tell a kept shard from a
    rewritten one (:func:`pending_canonical_shards` counts what is present),
    so the runners discard the previous build's shards first
    (:func:`discard_for_rebuild`), and a plain re-run of a stopped rebuild
    resumes it at the batch it stopped on.
    """
    root = paths.location(root, filesystem)
    fmt = resolve_format(root, tabular_format, filesystem)

    _check_supplied(tables)
    if validate:
        for name, frame in tables.items():
            _GATES[name](frame)
    length = _epoch_length_of(tables["epochs"], epoch_length_s) if "epochs" in tables else None
    tables = dict(tables)
    if "epochs" in tables:
        tables["coverage"] = _coverage_of(tables["epochs"], length)
        if validate:
            _GATES["coverage"](tables["coverage"])

    shard_idx = int(shard_idx)
    known_shards = {int(i) for i in shard_index["shard_idx"]}
    if shard_idx not in known_shards:
        raise ValueError(
            f"shard_idx={shard_idx} is not in the supplied plan, which covers "
            f"{len(known_shards)} shard(s). The plan and the batch loop must come "
            "from the same plan_shards() call."
        )
    members = set(_shard_members(shard_index, shard_idx))

    # Everything was validated above, before any bytes, exactly as the
    # whole-cohort writer does -- a store half-written with a bad table is worse
    # than one not written at all.

    # The subset check is what makes per-batch gating sound, so it runs whether
    # or not `validate` was asked for. One-directional deliberately: a
    # participant contributing no interval rows to this batch is ordinary
    # (absence is data), a participant belonging to another shard is not.
    for name, frame in tables.items():
        if frame.empty:
            continue
        stray = {str(p) for p in frame["participant_id"].unique()} - members
        if stray:
            raise ValueError(
                f"{name}: {len(stray)} participant(s) in this batch are assigned to a "
                f"different shard than {shard_idx} by the plan (identifiers not echoed "
                "-- they are individual-level). The batch loop and plan_shards() "
                "disagree about who belongs where."
            )

    written: dict[str, StorePath] = {}
    epochs_target: StorePath | None = None
    wrote_epochs = False
    for name in [t for t in STORE_TABLES if t in tables]:
        frame = tables[name]
        table_length = length if name in PER_RESOLUTION_TABLES else None
        directory = canonical_shard_dir(
            root, name, tabular_format=fmt, epoch_length_s=table_length, filesystem=filesystem
        )
        paths.mkdir(directory, filesystem)
        _sync_shard_index(
            directory, shard_index, fmt, filesystem, overwrite=overwrite, cache=sync_cache
        )

        target = paths.join(directory, f"{SHARD_STEM.format(idx=shard_idx)}.{fmt}")
        written[name] = target
        if name == "epochs":
            epochs_target = target
        # Coverage follows its epochs shard (see write_canonical_tables): rewritten
        # with it, and derived from the stored shard when that is kept and the
        # coverage shard is missing -- a store begun before the table existed.
        replace = overwrite or (name == "coverage" and wrote_epochs)
        if paths.exists(target, filesystem) and not replace:
            continue
        if name == "coverage" and not wrote_epochs:
            _derive_coverage_file(epochs_target, target, fmt, length, filesystem)
            continue
        # Atomic: a shard that exists must be a shard that is finished, because
        # that is the only thing the resume logic checks. See write_frame_atomic.
        write_frame_atomic(frame, target, fmt, filesystem)
        wrote_epochs = wrote_epochs or name == "epochs"

    return written


def _sync_shard_index(
    directory: StorePath,
    shard_index: pd.DataFrame,
    fmt: str,
    filesystem: "pyarrow.fs.FileSystem | None",
    *,
    overwrite: bool = False,
    cache: set | None = None,
) -> None:
    """Write the plan on first use; on every later call, insist it still matches.

    ``cache``, when given, holds the index paths this process has already
    written or compared, and a path in it is not read again -- see
    :func:`write_canonical_shard`. Added to only after the write or the
    successful compare, never before, so a refused plan is refused every time.

    The index is written **first**, before any shard, and enumerates what
    *should* exist independently of what does. That ordering is what stops a
    half-finished store from looking whole: a run that dies at batch 40 leaves
    an index naming 100 shards and 40 files, which is visibly incomplete, rather
    than an index naming 40 and nothing to say otherwise.

    ``overwrite=True`` replaces the stored plan instead of comparing against
    it, because that is the one situation where the plan is *meant* to change:
    a smoke run over 200 participants, then the cohort. Refusing there sent the
    operator in a circle -- the message said "rebuild it with overwrite", which
    is exactly what they had asked for. The orphaned shards a shrinking plan
    leaves behind are handled on the read side, by
    :func:`_read_sharded` opening only the shards the index names.

    ``overwrite=True`` is also the store's sign that a rebuild has begun, so it
    first removes the directory's :data:`COMPLETE_MARKER`, which belongs to the
    build that wrote it, whether or not the plan changed: a rebuild killed
    part way then reads ``partial`` (refused), never ``complete`` over shards
    of two builds, and :func:`finalize_canonical_table` marks it again once
    every shard is present. A write without ``overwrite`` (a resume) leaves the
    marker as it is.
    """
    path = paths.join(directory, f"{SHARD_INDEX_STEM}.{fmt}")
    key = str(path)
    if cache is not None and key in cache:
        return
    marker = complete_marker_path(directory)
    if overwrite and paths.exists(marker, filesystem):
        paths.remove_file(marker, filesystem)
    expected = shard_index.astype(
        {"participant_id": schema.ID_DTYPE, "shard_idx": "int64"}
    ).sort_values("participant_id", kind="stable").reset_index(drop=True)

    if not paths.exists(path, filesystem):
        _write_frame(expected, path, fmt, filesystem)
        if cache is not None:
            cache.add(key)
        return

    stored = _read_index_frame(path, fmt, filesystem)
    if stored.equals(expected):
        if cache is not None:
            cache.add(key)
        return
    # Compared before rewriting rather than rewriting unconditionally, so an
    # `overwrite` run over an unchanged plan does not rewrite a cohort-sized
    # index once per batch per table.
    if overwrite:
        _write_frame(expected, path, fmt, filesystem)
        if cache is not None:
            cache.add(key)
        return
    raise ValueError(
        f"{path} disagrees with the supplied plan: the store holds "
        f"{len(stored)} assignment(s) and the plan has {len(expected)}. A shard "
        "plan cannot change under a partly-written store -- pass the plan the "
        "store was started with, or re-run with overwrite to replace it (which "
        "rebuilds every shard). (Identifiers deliberately not echoed.)"
    )


def read_shard_index(
    root: StorePath,
    table: str,
    *,
    tabular_format: str | None = None,
    epoch_length_s: int | None = None,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
) -> pd.DataFrame | None:
    """The cohort a sharded table holds, read from its index alone.

    The participant list without the participants: one small file, no shard
    opened, no epoch row read. That is what a cohort-scale runner needs to
    plan its own batches, and reading ``daily`` to get the same list would
    cost hundreds of MiB at cohort scale to answer a question the index answers in kilobytes --
    the ``io/tree.py`` discipline applied to a cohort listing.

    Parameters
    ----------
    root : Path or str
        Dataset root, or a bucket URI (with ``filesystem``).
    table : str
        One of :data:`STORE_TABLES`.
    tabular_format : str, optional
        Defaults to the root's declared ``TabularFileFormat``.
    epoch_length_s : int, optional
        Required for ``"epochs"`` when the store holds more than one
        resolution -- the index lives inside the resolution's own directory.
    filesystem : pyarrow.fs.FileSystem, optional

    Returns
    -------
    pandas.DataFrame or None
        ``participant_id`` -> ``shard_idx``, as :func:`plan_shards` wrote it.
        ``None`` when the table is stored as a **single file**, which carries
        no index -- a caller wanting the cohort there must read the table, and
        can afford to, since a single-file table is by definition one that fit
        in one file.
    """
    root = paths.location(root, filesystem)
    fmt = resolve_format(root, tabular_format, filesystem)
    directory = canonical_shard_dir(
        root, table, tabular_format=fmt, epoch_length_s=epoch_length_s, filesystem=filesystem
    )
    path = paths.join(directory, f"{SHARD_INDEX_STEM}.{fmt}")
    if not paths.exists(path, filesystem):
        return None
    return _read_index_frame(path, fmt, filesystem)


def cohort_participants(
    root: StorePath,
    table: str = "epochs",
    *,
    tabular_format: str | None = None,
    epoch_length_s: int | None = None,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
) -> pd.DataFrame:
    """``participant_id -> shard_idx`` for a table, whichever layout it has.

    The participant list without the participants. A **sharded** table answers
    from its index and opens no shard at all -- at cohort scale, kilobytes against the
    gigabytes the epoch table holds. A **single-file** table has
    no index, so the one file *is* opened, but for its ``participant_id`` column
    only: one column of eighteen, never the table. Such a store comes back as one
    shard numbered ``0``, which is what every batched consumer expects.

    This is the one definition of "who is in this store". It began as
    ``models/.../reader.cohort_shards`` while
    ``riseup.run.windowing`` still materialised the whole table to answer the
    same question, printing its byte statement *after* the read.
    Both call this now.

    Parameters
    ----------
    root : Path or str
        Dataset root, or a bucket URI (with ``filesystem``).
    table : str, optional
        One of :data:`STORE_TABLES`. Default ``"epochs"``.
    tabular_format : str, optional
        Defaults to the root's declared ``TabularFileFormat``.
    epoch_length_s : int, optional
        Required for ``"epochs"`` when the store holds more than one resolution.
    filesystem : pyarrow.fs.FileSystem, optional

    Returns
    -------
    pandas.DataFrame
        Columns ``participant_id`` (``string``) and ``shard_idx`` (``int64``),
        ascending by ``participant_id``.

    Raises
    ------
    FileNotFoundError
        If the table exists in neither layout.
    """
    root = paths.location(root, filesystem)
    fmt = resolve_format(root, tabular_format, filesystem)
    index = read_shard_index(
        root, table, tabular_format=fmt, epoch_length_s=epoch_length_s, filesystem=filesystem
    )
    if index is not None:
        return index

    path = canonical_path(
        root, table, tabular_format=fmt, epoch_length_s=epoch_length_s, filesystem=filesystem
    )
    if not paths.exists(path, filesystem):
        directory = canonical_shard_dir(
            root, table, tabular_format=fmt, epoch_length_s=epoch_length_s, filesystem=filesystem
        )
        raise FileNotFoundError(
            f"{table}: neither {path} nor {directory}/ exists in the store"
        )

    if fmt == "parquet":
        column = pq.read_table(
            str(paths.fs_path(path, filesystem)),
            columns=[schema.PARTICIPANT_ID_COLUMN],
            filesystem=filesystem,
        ).column(schema.PARTICIPANT_ID_COLUMN)
        values = column.to_pylist()
    else:
        # A text store is by definition small enough to be one file; still,
        # read the one column rather than the table.
        values = pd.read_csv(
            path, sep=SEPARATORS[fmt], usecols=[schema.PARTICIPANT_ID_COLUMN]
        )[schema.PARTICIPANT_ID_COLUMN].tolist()
    people = sorted({str(p) for p in values if p is not None and not pd.isna(p)})
    return pd.DataFrame(
        {
            "participant_id": pd.array(people, dtype=schema.ID_DTYPE),
            "shard_idx": pd.array([0] * len(people), dtype="int64"),
        }
    )


def pending_canonical_shards(
    root: StorePath,
    table: str,
    *,
    shard_index: pd.DataFrame,
    tabular_format: str | None = None,
    epoch_length_s: int | None = None,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
) -> set[int]:
    """Shard indices the plan names but the store does not yet hold.

    Expected minus present -- the same shape as
    ``materialize/_shards.pending_shards``, and the reason a killed run can be
    resumed rather than restarted.

    Parameters
    ----------
    root : Path or str
    table : str
        One of :data:`STORE_TABLES`. Ask **per table**: a run can die
        between writing shard 5 of ``epochs`` and shard 5 of ``intervals``, so
        a driver writing several tables should take the union across them.
    shard_index : pandas.DataFrame
        The plan, from :func:`plan_shards`.
    tabular_format, epoch_length_s, filesystem
        As elsewhere.

    Returns
    -------
    set of int
        Empty when the table is fully written.
    """
    directory = canonical_shard_dir(
        root,
        table,
        tabular_format=tabular_format,
        epoch_length_s=epoch_length_s,
        filesystem=filesystem,
    )
    expected = {int(i) for i in shard_index["shard_idx"]}
    return expected - _present_shards(directory, root, tabular_format, filesystem)


def _present_shards(
    directory: StorePath,
    root: StorePath,
    tabular_format: str | None,
    filesystem: "pyarrow.fs.FileSystem | None",
) -> set[int]:
    """Shard indices actually present in a shard directory."""
    fmt = resolve_format(root, tabular_format, filesystem)
    if not paths.is_dir(directory, filesystem):
        return set()
    present: set[int] = set()
    for name, _ in paths.list_dir(directory, filesystem):
        shard_idx = shard_idx_of_name(name, fmt)
        if shard_idx is not None:
            present.add(shard_idx)
    return present


def finalize_canonical_table(
    root: StorePath,
    table: str,
    *,
    shard_index: pd.DataFrame,
    tabular_format: str | None = None,
    epoch_length_s: int | None = None,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
) -> StorePath:
    """Mark a batched table complete, or refuse and say what is missing.

    Written **last**, and only when every shard the index names is present.
    Together with the index being written first, that is what makes an
    interrupted run diagnosable rather than merely wrong.

    **The table's single file goes first.** The runners' ``overwrite`` rebuild
    has removed it already (:func:`discard_for_rebuild`); shards written over a
    table that still has one leave it readable (``stale``) while they are
    written, and it is removed just before the marker is written, so a run
    killed between the marker and :func:`coalesce_canonical_table` leaves the
    new build reading as complete, never the previous one
    (:func:`canonical_table_state`).

    Parameters
    ----------
    root : Path or str
    table : str
        One of :data:`STORE_TABLES`.
    shard_index : pandas.DataFrame
        The plan, from :func:`plan_shards`.
    tabular_format, epoch_length_s, filesystem
        As elsewhere.

    Returns
    -------
    Path or str
        The marker written.

    Raises
    ------
    FileNotFoundError
        If any shard is missing. The message names the missing **indices**, never
        the participants in them -- an identifier is individual-level, a shard
        number is not (the same rule ``materialize/_verify.py`` follows).
    """
    fmt = resolve_format(root, tabular_format, filesystem)
    directory = canonical_shard_dir(
        root, table, tabular_format=fmt, epoch_length_s=epoch_length_s, filesystem=filesystem
    )
    missing = pending_canonical_shards(
        root,
        table,
        shard_index=shard_index,
        tabular_format=fmt,
        epoch_length_s=epoch_length_s,
        filesystem=filesystem,
    )
    if missing:
        raise FileNotFoundError(
            f"{table}: cannot finalize -- {len(missing)} shard(s) named by the plan are "
            f"absent from {directory}: {sorted(missing)}. Re-run those batches; the "
            "store is deliberately left unmarked so it cannot pass as complete."
        )
    n_shards = len({int(i) for i in shard_index["shard_idx"]})
    single = canonical_path(root, table, tabular_format=fmt, epoch_length_s=epoch_length_s, filesystem=filesystem)
    return _mark_table_complete(directory, single, fmt, n_shards=n_shards, filesystem=filesystem)


def is_canonical_table_complete(
    root: StorePath,
    table: str,
    *,
    tabular_format: str | None = None,
    epoch_length_s: int | None = None,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
) -> bool:
    """Whether a sharded table carries its completion marker.

    ``False`` for a single-file table, which has no shards to complete, and for
    a sharded store written before markers existed -- which is why
    :func:`read_canonical_tables` only consults this when asked.
    """
    directory = canonical_shard_dir(
        root,
        table,
        tabular_format=tabular_format,
        epoch_length_s=epoch_length_s,
        filesystem=filesystem,
    )
    return paths.exists(complete_marker_path(directory), filesystem)


def canonical_table_state(
    root: StorePath,
    table: str,
    *,
    tabular_format: str | None = None,
    epoch_length_s: int | None = None,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
) -> str:
    """Which of the four states one canonical table is in on disk.

    The one definition of "is this table usable", from **listings only** --
    no table is opened. :func:`read_canonical_tables` consults this to decide
    what to warn about and what to refuse, and anything that asks a store
    whether it is ready should ask here rather than re-derive the predicate:
    the distinction between the two *both-forms* states is subtle and getting
    it wrong means silently serving superseded data.

    The four states:

    ``absent``
        Neither representation exists.
    ``partial``
        A shard directory with **no** :data:`COMPLETE_MARKER`: a run still
        writing or stopped, a rebuild under ``overwrite`` among them (it
        removes the previous build's marker before its first write). A read of
        it could return a subset of the cohort that looks exactly like a
        smaller cohort. **A store written before markers existed is indistinguishable
        from an interrupted one** and reports ``partial`` too -- this reports
        the evidence on disk, not the history of the run that wrote it.
    ``complete``
        A single file, or a marked shard directory. Also a single file beside
        a *marked* directory: marking a directory first removes any single
        file of the table (:func:`finalize_canonical_table`), and a single-file
        write first removes the table's directory (``write_canonical_tables``),
        so under the store's writers that pair can only be
        :func:`coalesce_canonical_table` having written the file and died
        before removing the shards, and the two hold the same rows.
    ``stale``
        A single file beside an **unmarked** shard directory: shards being
        written, or left part-way, over a table that still has its single
        file. The runners' ``overwrite`` removes every single file before its
        first batch (:func:`discard_for_rebuild`), so under them this is a build
        begun without ``overwrite`` over a finished store (at another
        resolution: :func:`discard_other_resolutions`), shards written directly
        (:func:`write_canonical_shard`, the whole-cohort sharded writer), or a
        rebuild begun by an earlier version. The table reads fine and what
        comes back is the **previous** build, so this is the state that reads
        as success and the reason four states are needed rather than three.
        None of the four says whether the **build** finished: the build record
        does (:func:`read_build_record`).

    Parameters
    ----------
    root : Path or str
        Dataset root, or a bucket URI (with ``filesystem``).
    table : str
        One of :data:`STORE_TABLES`.
    tabular_format : str, optional
        Defaults to the root's declared ``TabularFileFormat``.
    epoch_length_s : int, optional
        Required for ``"epochs"``, whose two representations sit one level
        deeper, per resolution (``epochs/epoch_60s`` beside
        ``epochs/epoch_60s.parquet``). A resolution is therefore a state of
        its own: one may be stale while another is complete.
    filesystem : pyarrow.fs.FileSystem, optional

    Returns
    -------
    str
        One of :data:`CANONICAL_TABLE_STATES`.
    """
    single = canonical_path(
        root,
        table,
        tabular_format=tabular_format,
        epoch_length_s=epoch_length_s,
        filesystem=filesystem,
    )
    sharded = canonical_shard_dir(
        root,
        table,
        tabular_format=tabular_format,
        epoch_length_s=epoch_length_s,
        filesystem=filesystem,
    )

    sharded_present = paths.is_dir(sharded, filesystem)
    marked = sharded_present and paths.exists(
        complete_marker_path(sharded), filesystem
    )

    if paths.exists(single, filesystem):
        return STATE_STALE if (sharded_present and not marked) else STATE_COMPLETE
    if sharded_present:
        return STATE_COMPLETE if marked else STATE_PARTIAL
    return STATE_ABSENT


def coalesce_canonical_table(
    root: StorePath,
    table: str,
    *,
    shard_index: pd.DataFrame,
    tabular_format: str | None = None,
    epoch_length_s: int | None = None,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
    progress: bool = True,
) -> StorePath:
    """Fold a finished shard directory back into the single-file representation.

    The inverse of the batched writers, and the reason a mid-sized cohort can
    have **both** a resumable run and the one-file-per-table layout the
    dataset-root contract specifies. Sharding is what makes a killed run
    resumable; it is not something a small store should have to live with
    afterwards. AoU keeps its shards because its store cannot be held in one
    frame; E4 does not have that problem.

    **Row order is preserved, not re-derived.** Shards are read in index order
    and concatenated, and within a shard rows sit in the order the batch
    produced them. Since :func:`plan_shards` assigns participants to shards by
    sorted order, a store written batch-by-batch from a sorted participant list
    comes back in exactly the order a whole-cohort write would have produced --
    which is what lets the coalesced file be *byte-identical* to one written by
    :func:`write_canonical_tables`, and there is a test that pins it. Nothing
    here sorts: a sort would be a silent reordering, and byte equality is a
    stronger claim than "the same rows in some order".

    **The gate runs on the whole table**, which is the first time the cohort is
    checked as one frame. Do not oversell that: :func:`write_canonical_shard`
    routes every participant to exactly one shard and refuses strays, so a
    cross-shard duplicate is already unreachable *through the sanctioned
    writer*, and the per-shard gates together imply the cohort-wide result. It
    is worth doing anyway because it is nearly free and because it is the last
    check before a directory of files becomes one published table -- it catches
    a shard that arrived by any other route.

    **Ordering is chosen so no failure loses data.** The single file is written
    *before* the shard directory is removed, so a crash between the two leaves
    both -- and :func:`read_canonical_tables` prefers the single file, so the
    store reads correctly either way. Re-running then finds the file already
    there and simply finishes the removal, which is why this is idempotent.

    Parameters
    ----------
    root : Path or str
        Dataset root, or a bucket URI.
    table : str
        One of :data:`STORE_TABLES`.
    shard_index : pandas.DataFrame
        The plan, from :func:`plan_shards`. Used to establish that every shard
        is present -- the same authority :func:`finalize_canonical_table` uses.
    tabular_format, epoch_length_s, filesystem
        As elsewhere.
    progress : bool, optional
        Show a bar while reading the shards. Default ``True``.

    Returns
    -------
    Path or str
        The single file now holding the table.

    Raises
    ------
    FileNotFoundError
        If any shard the plan names is missing. Coalescing a partial store
        would silently publish a subset of the cohort as though it were
        complete -- the exact failure the completion marker exists to prevent
        -- so it is refused, naming the missing **indices** and never the
        participants in them.
    """
    fmt = resolve_format(root, tabular_format, filesystem)
    directory = canonical_shard_dir(
        root, table, tabular_format=fmt, epoch_length_s=epoch_length_s, filesystem=filesystem
    )
    target = canonical_path(
        root, table, tabular_format=fmt, epoch_length_s=epoch_length_s, filesystem=filesystem
    )

    if not paths.is_dir(directory, filesystem):
        if paths.exists(target, filesystem):
            # Already coalesced -- or killed after the write and before the
            # removal, and the removal has since happened. Either way the
            # post-condition holds.
            return target
        raise FileNotFoundError(
            f"{table}: neither a shard directory at {directory} nor a single file at "
            f"{target}; there is nothing to coalesce."
        )

    missing = pending_canonical_shards(
        root,
        table,
        shard_index=shard_index,
        tabular_format=fmt,
        epoch_length_s=epoch_length_s,
        filesystem=filesystem,
    )
    if missing:
        raise FileNotFoundError(
            f"{table}: cannot coalesce -- {len(missing)} shard(s) named by the plan are "
            f"absent from {directory}: {sorted(missing)}. Coalescing now would publish a "
            "subset of the cohort as a complete table. Re-run those batches first."
        )

    frame = _normalise(
        _read_sharded(directory, fmt, table, None, filesystem, progress=progress), table
    )
    _GATES[table](frame)

    # Write first, remove second. See the docstring: the window between them is
    # safe, the other order is not.
    write_frame_atomic(frame, target, fmt, filesystem)
    paths.remove_tree(directory, filesystem)
    return target


# --- backfilling a column added to the schema after a store was written -----
#
# A canonical column added to `schema.py` leaves every store written before it
# one column short. Rebuilding is the honest fix and is what a small store gets,
# but a cohort-scale store cannot afford it: a rebuild from the vendor cache
# takes hours, against a store that already holds every
# value the new columns would take. This is the migration that closes that gap
# by rewriting only the store.
#
# It is deliberately narrow, and the narrowness is the safety argument:
#
#   * only a column DECLARED in `schema.py` and ABSENT from the file is added,
#     so it can neither invent a name nor overwrite a value;
#   * only a NULLABLE declared dtype may be added -- see BACKFILLABLE_DTYPES --
#     because a null is the truthful value for "this modality did not cover
#     this row" and is NOT the truthful value for a missing `source`. A store
#     missing a required-populated column is corrupt, and filling it would be
#     exactly the "absence looks like data" failure the schema exists to
#     prevent;
#   * the frame is written by `_write_frame`, the same writer a rebuild uses,
#     in declared column order, so a patched shard and a rebuilt one are the
#     same bytes rather than merely equivalent;
#   * the gate runs on the patched frame BEFORE anything is written. A shard is
#     a complete unit for every gate check -- a participant lives in exactly one
#     shard, so the `(participant_id, timestamp)` key cannot be violated across
#     shards -- which is the same reasoning a store verifier validates on.


@dataclass(frozen=True)
class ColumnGap:
    """One store file, and the declared columns it is missing.

    Attributes
    ----------
    table : str
        One of :data:`STORE_TABLES`.
    path : Path or str
        The file, in the same form as the root it was derived from.
    name : str
        Its basename, e.g. ``shard_00042.parquet``.
    shard_idx : int or None
        The shard number, or ``None`` for a single-file table.
    missing : tuple of str
        Declared columns absent from the file, in declared order.
    n_rows : int
        Rows the file holds, from its footer.
    n_bytes : int
        Its size on disk, from the directory entry.
    """

    table: str
    path: StorePath
    name: str
    shard_idx: int | None
    missing: tuple[str, ...]
    n_rows: int
    n_bytes: int


#: Declared dtypes whose missing column may be backfilled with nulls.
#:
#: Every one of these has a null representation pandas round-trips through
#: parquet (``NaN``, ``<NA>``, ``NaT``). ``int64`` and ``bool`` -- the two
#: non-nullable declared dtypes, carried by ``epoch_length_s`` and
#: ``night_qc_pass`` -- are deliberately absent: there is no value that means
#: "not recorded" in either, so a file missing one of them is a corrupt store
#: to be rebuilt, not a schema gap to be filled.
BACKFILLABLE_DTYPES: frozenset[str] = frozenset(
    {"float64", "Int64", "boolean", "string", "datetime64[ns]"}
)

#: Columns a gate requires *populated*, whatever their dtype permits. Never
#: backfilled, for the same reason: their absence is corruption, and a column
#: of nulls here would fail the gate anyway -- better to say so before writing
#: than after.
NEVER_BACKFILLED: frozenset[str] = frozenset(
    {schema.PARTICIPANT_ID_COLUMN, "source"}
)


def _table_files(
    root: StorePath,
    table: str,
    fmt: str,
    epoch_length_s: int | None,
    filesystem: "pyarrow.fs.FileSystem | None",
) -> list[tuple[StorePath, str, int | None]]:
    """Every data file of one table, as ``(path, basename, shard_idx)``.

    The shard listing is filtered by the **index**, not the directory, for the
    reason :func:`_read_sharded` gives: a directory can hold orphans from a
    superseded, larger plan, and those are not part of the table. Patching them
    would spend bytes on rows nothing reads.
    """
    stem = table_stem(table, epoch_length_s=epoch_length_s)
    directory = table_dir(root, table)
    single = paths.join(directory, f"{stem}.{fmt}")
    if paths.exists(single, filesystem):
        return [(single, f"{stem}.{fmt}", None)]

    sharded = paths.join(directory, stem)
    if not paths.is_dir(sharded, filesystem):
        raise FileNotFoundError(
            f"{table}: neither {single} nor {sharded}/ exists in the store"
        )

    # `shard_idx_of_name`, not an inline parse: a stray `shard_notes.parquet`
    # is skipped here as the two readers skip it, rather than raising
    # `ValueError` out of an `int()`.
    entries = sorted(
        (name, shard_idx)
        for name, _ in paths.list_dir(sharded, filesystem)
        if (shard_idx := shard_idx_of_name(name, fmt)) is not None
    )
    index_path = paths.join(sharded, f"{SHARD_INDEX_STEM}.{fmt}")
    if paths.exists(index_path, filesystem):
        known = set(_read_index_frame(index_path, fmt, filesystem)["shard_idx"])
        entries = [(name, shard_idx) for name, shard_idx in entries if shard_idx in known]
    return [(paths.join(sharded, name), name, shard_idx) for name, shard_idx in entries]


def plan_column_backfill(
    root: StorePath,
    table: str,
    *,
    epoch_length_s: int | None = None,
    tabular_format: str | None = None,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
    shards: list[int] | None = None,
) -> list[ColumnGap]:
    """Which files of a table are missing which declared columns.

    **Reads parquet footers only** -- a schema and a row count, never a column
    chunk -- so planning a cohort store of hundreds of shards costs kilobytes rather than
    the gigabytes the store holds. That is what lets a caller state the byte
    volume of the rewrite *before* committing to it,
    and it is the same footer-only discipline ``materialize/_verify.py``
    verifies the vendor cache with.

    Parameters
    ----------
    root : Path or str
        Dataset root, or a bucket URI.
    table : str
        One of :data:`STORE_TABLES`.
    epoch_length_s : int, optional
        Required for ``"epochs"``.
    tabular_format : str, optional
        Defaults to the root's declared ``TabularFileFormat``.
    filesystem : pyarrow.fs.FileSystem, optional
    shards : list of int, optional
        Restrict to these shard numbers. For running a cohort-scale migration
        in bounded chunks rather than one long read.

    Returns
    -------
    list of ColumnGap
        One entry per file that is missing at least one declared column, in
        filename order. A file already carrying every declared column produces
        **no entry** -- which is what makes the migration idempotent, and what
        makes a re-run of a finished one cost only the footers.

    Raises
    ------
    NotImplementedError
        On a ``csv``/``tsv`` root. Those stores are small enough to rebuild,
        and a text rewrite has round-tripping hazards of its own
        (see :func:`read_canonical_tables`) that a migration should not inherit.
    SchemaError
        If a file is missing a column that must never be backfilled -- a
        non-nullable dtype, or one a gate requires populated. That is a corrupt
        store, and the message says so rather than papering over it.
    """
    root = paths.location(root, filesystem)
    fmt = resolve_format(root, tabular_format, filesystem)
    if fmt != "parquet":
        raise NotImplementedError(
            f"plan_column_backfill: {fmt!r} stores are not migrated in place. "
            "csv/tsv cannot round-trip a canonical table exactly (see "
            "read_canonical_tables), and every store that declares one is small "
            "enough to rebuild. Rebuild it."
        )

    declared = _DTYPES[table]
    selected = None if shards is None else {int(i) for i in shards}
    gaps: list[ColumnGap] = []
    for path, name, shard_idx in _table_files(root, table, fmt, epoch_length_s, filesystem):
        if selected is not None and shard_idx not in selected:
            continue
        handle = pq.ParquetFile(paths.fs_path(path, filesystem), filesystem=filesystem)
        present = set(handle.schema_arrow.names)
        missing = [c for c in declared if c not in present]
        if not missing:
            continue

        refused = {
            c: declared[c]
            for c in missing
            if c in NEVER_BACKFILLED or declared[c] not in BACKFILLABLE_DTYPES
        }
        if refused:
            detail = ", ".join(f"{c} ({t})" for c, t in sorted(refused.items()))
            raise schema.SchemaError(
                f"{table}: {name} is missing column(s) that may not be backfilled with "
                f"nulls -- {detail}. A null there would assert something the source "
                "never said, which is the failure the gates exist to catch. This file "
                "is corrupt or was written by an incompatible layout; rebuild it."
            )

        gaps.append(
            ColumnGap(
                table=table,
                path=path,
                name=name,
                shard_idx=shard_idx,
                missing=tuple(missing),
                n_rows=int(handle.metadata.num_rows),
                n_bytes=paths.size(path, filesystem),
            )
        )
    return gaps


def backfill_declared_columns(
    root: StorePath,
    gap: ColumnGap,
    *,
    tabular_format: str | None = None,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
    validate: bool = True,
) -> int:
    """Rewrite one store file with its missing declared columns added as nulls.

    Reads the file, reindexes it to declared column order (any column the
    dataset added beyond the schema keeps its place, after the declared ones),
    restores declared dtypes, runs the table's gate, and writes it back through
    :func:`_write_frame` -- the same writer a rebuild uses, so the result is the
    bytes a rebuild would have produced rather than something merely equivalent.

    Parameters
    ----------
    root : Path or str
        Dataset root, or a bucket URI. Used only to resolve the format.
    gap : ColumnGap
        From :func:`plan_column_backfill`. Its ``missing`` is re-derived from
        the frame actually read, so a stale plan cannot cause a wrong write.
    tabular_format : str, optional
    filesystem : pyarrow.fs.FileSystem, optional
    validate : bool, optional
        Run the table's conformance gate on the patched frame before writing.
        Default True, and leaving it on is strongly preferred: this function
        mutates a store in place, and the gate is the only thing standing
        between a bad read and a bad store.

    Returns
    -------
    int
        Rows written.

    Notes
    -----
    **The write is atomic on both backends, by two different mechanisms.**
    Locally the frame goes to a sibling temporary file and is moved into place
    with :meth:`pathlib.Path.replace`, so an interrupted run leaves the original
    shard untouched. On an object store there is no temporary file at all: a
    bucket object appears whole or not at all, and a reader sees either the old
    object or the new one -- adding a temporary would only spend a second copy
    of the bytes to buy what the backend already guarantees.
    """
    fmt = resolve_format(paths.location(root, filesystem), tabular_format, filesystem)
    frame = _read_frame(gap.path, fmt, gap.table, filesystem)

    declared = _DTYPES[gap.table]
    missing = [c for c in declared if c not in frame.columns]
    if not missing:
        return len(frame)  # already patched -- another process, or a stale plan

    for column in missing:
        # An empty Series of the declared dtype, which fills with that dtype's
        # OWN null -- NaN for float64, NaT for datetime64, <NA> for the
        # nullable extension dtypes. Filling with a literal `pd.NA` instead
        # raises on the numpy-backed dtypes, and filling with `nan` would put a
        # float sentinel into a string column.
        frame[column] = pd.Series(index=frame.index, dtype=declared[column])
    extra = [c for c in frame.columns if c not in declared]
    frame = _normalise(frame[list(declared) + extra], gap.table)

    if validate:
        _GATES[gap.table](frame)

    if filesystem is None:
        temporary = Path(gap.path).with_name(f".{gap.name}.backfill-tmp")
        _write_frame(frame, temporary, fmt, None)
        temporary.replace(Path(gap.path))
    else:
        _write_frame(frame, gap.path, fmt, filesystem)
    return len(frame)


def read_canonical_tables(
    root: StorePath,
    *,
    tables: list[str] | None = None,
    tabular_format: str | None = None,
    epoch_length_s: int | None = None,
    participant_ids: list[str] | None = None,
    validate: bool = False,
    require_complete: bool = False,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
    progress: bool = True,
    columns: list[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """Read canonical tables back out of the store at ``root``.

    Accepts either representation transparently: a table written as a single
    file and one written as a shard directory read back identically.

    Parameters
    ----------
    root : Path
        Dataset root.
    tables : list of str, optional
        Which tables to read. Default: every one of :data:`CANONICAL_TABLES`
        present in the store; an optional table (:data:`OPTIONAL_TABLES`) is
        read only when named.
    tabular_format : str, optional
        Defaults to the root's declared ``TabularFileFormat``.
    epoch_length_s : int, optional
        Which epoch resolution to read, for every one of the
        :data:`PER_RESOLUTION_TABLES`. Required when the store holds more than
        one; if it holds exactly one, that one is used. A store whose tables
        were written without a coverage table has none, and a default read
        skips it; :func:`derive_coverage` writes it.
    participant_ids : list of str, optional
        Restrict to these participants. For a sharded table only the shards
        actually holding them are opened, which is the point of sharding, and
        each shard is filtered to them before the shards are joined, so memory
        holds their rows only. A single parquet file is filtered to them as it
        is read (:func:`_read_frame`), so a batch of a coalesced store never
        becomes a frame of the whole cohort. The rows, their order and the
        dtypes are the same as filtering the whole table after the read, which
        is still done.
    validate : bool, optional
        Run the conformance gates on what was read. Default False -- the store
        was validated on write, so this is for verifying a store written
        elsewhere.
    require_complete : bool, optional
        Insist that a **sharded** table carries its ``_COMPLETE`` marker, i.e.
        that every shard its index names is present. Default False, so stores
        written before markers existed still read. Set it True when a partial
        read would be silently wrong -- reading a cohort for training, say,
        where 40 of 100 shards would look exactly like a smaller cohort.
        It also refuses the one state in which a **single file** is not the
        current build: a single file beside an *unmarked* shard directory
        (``stale``, :func:`canonical_table_state`), which is shards written over
        a finished table without ``overwrite`` and not yet finalized -- a build
        begun over a finished store, shards written directly
        (:func:`write_canonical_shard`), or a rebuild begun by an earlier
        version of RISE UP. The runners' ``overwrite`` removes every single file
        before its first batch (:func:`discard_for_rebuild`), so it never leaves
        this state. Without ``require_complete`` that read still returns the single
        file, with a ``RuntimeWarning`` naming the pending directory. A single
        file beside a *marked* directory is the other both-forms state --
        ``coalesce_canonical_table`` wrote the file and died before removing
        the directory -- and the two hold the same rows, so it is neither
        warned about nor refused.
    progress : bool, optional
        Draw a progress bar per sharded table. Default True. Set it False when
        this call is *inside* another progress bar: a caller that hands one
        shard at a time gets a single-item bar per table, whose carriage
        returns overwrite the outer bar in a terminal and whose widget is
        recorded into a saved notebook.
    columns : list of str, optional
        Read only these columns of every requested table (``participant_id``
        is always added, since the participant filter needs it). Parquet then
        moves only those column chunks, which is what a cohort-scale consumer
        needing a few of ``epochs``' eighteen columns is priced on
        (:func:`column_bytes`). A column the table does not declare raises. The
        result is a projection, so ``validate=True`` is refused with it: the
        gates check whole tables. Default ``None``: every column.

    Returns
    -------
    dict
        Table name -> frame, with declared dtypes restored.

    Notes
    -----
    **Parquet round-trips exactly.** ``csv``/``tsv`` cannot represent the
    difference between an empty string and a missing value, so string columns
    whose empty value is meaningful -- ``intervals.night_qc_flags``, where
    ``""`` means "no QC flag fired" -- are restored to ``""`` on read. Any
    *other* string column that legitimately held ``""`` would come back as
    null under ``csv``/``tsv``. This is why parquet is the format to declare.
    """
    root = paths.location(root, filesystem)
    fmt = resolve_format(root, tabular_format, filesystem)
    wanted = list(CANONICAL_TABLES) if tables is None else list(tables)

    unknown = set(wanted) - set(STORE_TABLES)
    if unknown:
        raise ValueError(
            f"unknown canonical table(s) {sorted(unknown)}; expected a subset of "
            f"{STORE_TABLES}"
        )
    if columns is not None:
        if validate:
            raise ValueError("validate=True checks whole tables; it cannot be combined with columns=")
        columns = list(dict.fromkeys([schema.PARTICIPANT_ID_COLUMN, *columns]))
        for name in wanted:
            undeclared = [c for c in columns if c not in _DTYPES[name]]
            if undeclared:
                raise ValueError(f"{name} declares no column(s) {undeclared}")

    out: dict[str, pd.DataFrame] = {}
    for name in wanted:
        length = (
            _resolve_epoch_length(root, fmt, epoch_length_s, filesystem)
            if name in PER_RESOLUTION_TABLES
            else None
        )
        if name in PER_RESOLUTION_TABLES and length is None:
            continue  # no epochs in this store, so no table at any resolution
        stem = table_stem(name, epoch_length_s=length)
        directory = table_dir(root, name)
        single = paths.join(directory, f"{stem}.{fmt}")
        sharded = paths.join(directory, stem)

        # The classification lives in canonical_table_state, not here: the
        # difference between the two both-forms states is what a second copy of
        # this predicate would get wrong, and a reader silently returning the
        # previous build is the failure it guards against.
        state = canonical_table_state(
            root,
            name,
            tabular_format=fmt,
            epoch_length_s=length,
            filesystem=filesystem,
        )

        if paths.exists(single, filesystem):
            if state == STATE_STALE:
                # Both forms, and the directory is unmarked: an overwrite
                # rebuild is in progress or died. The single file is the
                # PREVIOUS build. (A marked directory beside a single file is
                # the other both-forms state -- coalesce_canonical_table wrote
                # the file and died before removing the directory -- and the
                # two hold the same rows, so it passes in silence.)
                message = (
                    f"{name}: {single} sits beside the unmarked shard directory "
                    f"{sharded}/, so a rebuild is in progress or was interrupted "
                    "and the single file is the previous build. Finish or resume "
                    "the rebuild (it coalesces into a new single file), or remove "
                    "the directory to keep the previous build."
                )
                if require_complete:
                    raise FileNotFoundError(message)
                warnings.warn(message, RuntimeWarning, stacklevel=2)
            frame = _read_frame(
                single, fmt, name, filesystem, columns=columns, participant_ids=participant_ids
            )
        elif paths.is_dir(sharded, filesystem):
            if require_complete and state == STATE_PARTIAL:
                raise FileNotFoundError(
                    f"{name}: {sharded} has no {COMPLETE_MARKER} marker, so it may be "
                    "a partly-written store; a read of it could silently return a "
                    "subset of the cohort. Finish the run "
                    "(finalize_canonical_table), or pass require_complete=False to "
                    "read it as-is."
                )
            frame = _read_sharded(
                sharded, fmt, name, participant_ids, filesystem, progress=progress,
                columns=columns,
            )
        else:
            if tables is not None:
                raise FileNotFoundError(
                    f"{name}: neither {single} nor {sharded}/ exists in the store"
                )
            continue

        frame = _normalise(frame, name)
        if participant_ids is not None:
            frame = frame[frame["participant_id"].isin(participant_ids)].reset_index(drop=True)
        if validate:
            _GATES[name](frame)
        out[name] = frame

    return out


def _resolve_epoch_length(
    root: StorePath,
    fmt: str,
    epoch_length_s: int | None,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
) -> int | None:
    """Pick which epoch resolution to read, erroring if the choice is ambiguous."""
    if epoch_length_s is not None:
        return int(epoch_length_s)
    available = available_epoch_lengths(root, tabular_format=fmt, filesystem=filesystem)
    if not available:
        return None
    if len(available) > 1:
        raise ValueError(
            f"the store at {root} holds epoch resolutions {available}; pass "
            "epoch_length_s= to choose one (they are deliberately separate "
            "tables)"
        )
    return available[0]


def available_epoch_lengths(
    root: StorePath,
    *,
    tabular_format: str | None = None,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
) -> list[int]:
    """Epoch resolutions present in the store, ascending.

    Parameters
    ----------
    root : Path
        Dataset root.
    tabular_format : str, optional
        Defaults to the root's declared ``TabularFileFormat``.

    Returns
    -------
    list of int
        e.g. ``[60, 3600]``. Empty if the store holds no epoch table.
    """
    fmt = resolve_format(root, tabular_format, filesystem)
    return _resolutions_present(root, "epochs", fmt, filesystem)


def _resolutions_present(
    root: StorePath, table: str, fmt: str, filesystem: "pyarrow.fs.FileSystem | None",
) -> list[int]:
    """Resolutions at which ``table`` is present in either form, ascending, from a listing."""
    directory = table_dir(root, table)
    if not paths.is_dir(directory, filesystem):
        return []
    lengths = set()
    for name, is_file in paths.list_dir(directory, filesystem):
        if is_file and not name.endswith(f".{fmt}"):
            continue
        stem = name[: -len(f".{fmt}")] if name.endswith(f".{fmt}") else name
        length = epoch_length_of_name(stem, table)
        if length is not None:
            lengths.add(length)
    return sorted(lengths)


def _read_sharded(
    directory: StorePath,
    fmt: str,
    table: str,
    participant_ids: list[str] | None,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
    progress: bool = True,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """Read a shard directory, opening only the shards the index names.

    **The index is the authority on what belongs to the table, not the
    listing.** A directory can hold shards from a superseded, larger plan --
    rebuild a 100-shard store from a 200-participant smoke run and shards 1..99
    are still sitting there -- and globbing would silently fold those orphans
    back in, returning a cohort nobody asked for. Filtering by the index is
    also what makes a ``participant_ids`` read open only the shards that
    actually hold them, which is the point of sharding.

    A directory with no index at all is read by listing, since that is a store
    written before indices existed and there is nothing better to go on.
    """
    index_path = paths.join(directory, f"{SHARD_INDEX_STEM}.{fmt}")
    # Sorted by basename, not by full path: a FileSelector returns paths in the
    # filesystem's own form, and sorting those would order by prefix first.
    shard_names = sorted(
        name
        for name, _ in paths.list_dir(directory, filesystem)
        if shard_idx_of_name(name, fmt) is not None
    )

    if paths.exists(index_path, filesystem):
        index = _read_index_frame(index_path, fmt, filesystem)
        if participant_ids is not None:
            index = index[index["participant_id"].isin(participant_ids)]
        needed = set(index["shard_idx"])
        shard_names = [
            name for name in shard_names if shard_idx_of_name(name, fmt) in needed
        ]
    shard_paths = [paths.join(directory, name) for name in shard_names]

    if not shard_paths:
        # Nothing to read: return an empty frame with the declared columns so
        # the caller gets a conformant shape rather than a bare DataFrame.
        return pd.DataFrame(columns=list(_DTYPES[table]) if columns is None else columns)

    frames = [
        _keep_participants(
            _read_frame(p, fmt, table, filesystem, columns=columns, participant_ids=participant_ids),
            participant_ids,
        )
        for p in tqdm(
            shard_paths, desc=f"Reading {table} shards", leave=False, disable=not progress
        )
    ]
    return pd.concat(frames, ignore_index=True)


def _keep_participants(frame: pd.DataFrame, participant_ids: list[str] | None) -> pd.DataFrame:
    """The rows of one shard that belong to ``participant_ids``; every row for ``None``.

    Applied to each shard before the shards are joined, so a read of a few
    participants holds only their rows: a shard holding one of them holds its
    other participants too, and joining whole shards first holds the whole
    table at once. The ids are cast to :data:`schema.ID_DTYPE` first, as
    :func:`_normalise` casts them, so a text store whose ids parse as numbers
    still matches. :func:`read_canonical_tables` filters again after
    normalising, which also covers the single-file layout.
    """
    if participant_ids is None:
        return frame
    return frame[frame["participant_id"].astype(schema.ID_DTYPE).isin(participant_ids)]
