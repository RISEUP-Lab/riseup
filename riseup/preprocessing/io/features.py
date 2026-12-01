"""The derived windowed-feature store -- ``<root>/features/``.

``io/canonical.py``'s sibling, and the same bargain: a package module is
allowed to touch disk here so that **the layout cannot drift between
scripts**. Four runners write swept features (``riseup.run.axivity``,
``riseup.run.e4``, ``riseup.run.eplus``, ``riseup.run.windowing``), and each
writes them through this module.

Canonical or derived -- the line this module sits on
----------------------------------------------------
``wearables/`` holds *the* representation of a dataset: one truth, nothing in
it depending on an analysis choice. ``features/`` holds **analysis products**:
many per dataset, one set per window configuration, each row self-describing
via the parameters recorded on it. They have different
lifetimes -- ``wearables/`` is rebuilt when preprocessing changes,
``features/`` whenever an analysis chooses different windows -- which is why
``features/`` sits *outside* ``wearables/`` and why the two stores are two
modules rather than one with a flag.

The consequence for this module is that there is **no gate here**. The four
conformance gates in ``schema.py`` are for canonical tables; a derived table
gets a *check* (declared columns present, declared dtypes, the two tables
agreeing 1:1 on their shared key) and no more. A check that refused a
plausible analysis product would be this module inventing science.

The layout
----------
::

    <root>/features/
    └── E3600_L7_S1_steps/               one directory per window configuration
        ├── config.json                  what this store was built under
        ├── index.<fmt>                  participant_id -> shard_idx
        ├── windowed_features/
        │   ├── shard_00000.<fmt>
        │   └── shard_00001.<fmt>
        ├── window_qc/
        │   ├── shard_00000.<fmt>
        │   └── shard_00001.<fmt>
        └── _COMPLETE                    only once every planned shard is present

**The configuration is in the path, and that is deliberate.** Before this
module the runners wrote ``features/<subject_id>/<subject_id>_features.csv``
-- no window length anywhere in the name -- so a second run at another
``length`` silently overwrote the first. A store you cannot tell apart from a
different store is worse than no store.

**What is in the slug and what is not.** :func:`config_slug` covers
``epoch_length_s``, ``length``, ``step_size`` and ``signal_column``: the four
that say *what the store is of* -- and, when a sweep covered only one set of a
frozen split, **who**: ``E3600_L7_S7_steps__my_split-pretrain_held_out`` (:func:`population_slug`),
so a store over ``pretrain_held_out`` and a later whole-cohort store sit side by side. The
population's identity (the split's ``assignment_hash``) is recorded in
``config.json`` as ``population``, outside :data:`CONFIG_KEYS` like
``canonical_build_id``, and checked by the runner on a resume. The QC thresholds change values *within* a
row, are recorded on every row already, and so are held in ``config.json`` and
**compared** on every write -- a run whose thresholds disagree with the store's
is refused rather than blended into it. That keeps cache invalidation a filter: within one store every row was
produced under one configuration, and selecting across configurations means
selecting across directories.

**``epoch_length_s`` is the fourth slug axis.** It belongs with ``signal_column``
rather than with the thresholds because it decides what the values in a row
*are*: swept over the same Axivity recording at ``L5_S1_enmo``, a 60 s and a
3600 s store hold the same windows with a markedly larger ``sd`` and ``cv`` at 60 s,
because averaging into hours smooths away within-hour variance -- and via
``tables.daily.complete_day_range`` it can change *which* windows exist at a
recording's boundary. ``mean`` is the one column it leaves alone, ENMO being a
per-sample mean that aggregates losslessly.

It is now in the slug **and** in :data:`CONFIG_KEYS`. The slug is what makes
the two stores co-exist rather than compete; the comparison is what refuses a
sidecar written before the key existed. Compare ``deployment_regime``, which
each of those runners records in ``config.json`` and which is deliberately in
neither: it describes the dataset, not the analysis.

Shards are the final form -- there is no coalesce step
-------------------------------------------------------
``io/canonical.py`` folds its shards back into one file at the end.
This module deliberately does **not**, and the reason is arithmetic: at cohort
scale a ``length=7, step_size=1`` sweep is tens of millions of feature rows over
~30 columns, which is several GB in one pandas frame, more than a single
operation should hold in memory. Coalescing would mean holding the whole cohort's analysis
product in memory to write a file no reader needs -- ``pyarrow.dataset`` and
``pandas.read_parquet`` both read a directory of parquet parts natively.

:func:`finalize_feature_store` therefore writes a marker, not a file: it says
*every planned shard is present*, which is the only thing a coalesce was ever
proving.

Why this module reaches into ``canonical.py``'s serialization
--------------------------------------------------------------
``write_frame_atomic``, ``resolve_format`` and ``SEPARATORS`` are used from
``io/canonical.py`` rather than reimplemented. That is deliberate: a second
copy of "how a frame becomes bytes" is a second chance for the two stores to
disagree about compression, index handling or atomicity, and this module
exists to stop layouts drifting. What is *not* borrowed is the column
vocabulary -- ``_read_one`` below is local, because canonical's reader looks
its date columns up by canonical table name and a feature table is not one.

Resumption is the OVERWRITE guard
---------------------------------
``overwrite=False`` leaving an existing shard untouched *is* the checkpoint.
Pair :func:`pending_feature_shards` with a batched loop and a run killed at
batch 40 of 100 resumes at 40. That is the same contract
``io/canonical.write_canonical_shard`` offers, for the same reason.
"""

from __future__ import annotations

import json
import re
import typing as t
import warnings

import pandas as pd

from riseup.preprocessing import schema
from riseup.preprocessing.io import canonical, paths
from riseup.preprocessing.io.paths import StorePath
from riseup.preprocessing.windowing.features.circadian import CIRCADIAN_DEFINITIONS

#: The two tables a sweep produces, and the directory each lives in. Named
#: rather than derived from ``schema.py`` so that the on-disk vocabulary is
#: stated in one place and a schema rename cannot silently move a directory.
FEATURE_TABLES: tuple[str, ...] = ("windowed_features", "window_qc")

_COLUMNS: dict[str, list[str]] = {
    "windowed_features": schema.WINDOWED_FEATURE_COLUMNS,
    "window_qc": schema.WINDOW_QC_COLUMNS,
}
_DTYPES: dict[str, dict[str, str]] = {
    "windowed_features": schema.WINDOWED_FEATURE_DTYPES,
    "window_qc": schema.WINDOW_QC_DTYPES,
}
_DATETIME_COLUMNS: tuple[str, ...] = ("window_start", "window_end")

#: The key both tables share, 1:1. ``session_id`` is deliberately outside it,
#: exactly as in the canonical tables -- an analysis window is a slice of time
#: and may straddle two deployments.
FEATURE_KEY: tuple[str, ...] = ("participant_id", "window_start", "window_end")

#: Sidecar naming the configuration a store was built under. Not a table: it
#: has one row conceptually and is read by humans and by the write guard.
CONFIG_NAME: str = "config.json"

#: Keys of ``config.json`` that are compared on every write. A run disagreeing
#: on any of them is refused, because the rows it would add were produced
#: under different rules and nothing in the path would say so.
CONFIG_KEYS: tuple[str, ...] = (
    "length",
    "step_size",
    "signal_column",
    "min_wear_fraction_per_hour",
    "min_valid_hours_per_day",
    "min_valid_days_per_window",
    "min_populated_profile_bins",
    "cosinor_transform",
    # These decide which windows EXIST, by bounding them to
    # coverage blocks. They belong here rather than in WINDOW_QC_COLUMNS
    # because bounding removes a row rather than producing a NaN, and a
    # removed row has nowhere to record anything.
    "max_gap_days",
    "respect_sessions",
    # These decide the VALUES on a row rather than which rows
    # exist -- what mean/sd/cv are a statistic of, which hours count as
    # observed, and which readings are treated as failed measurements. They
    # belong here for the same reason the QC thresholds do: two stores built
    # under different answers are not comparable, and blending them silently is
    # exactly what `_sync_config` exists to refuse.
    #
    # Contrast `deployment_regime`, which the feature runners record but is
    # deliberately NOT here: it describes the dataset, not the analysis.
    "descriptive_gate",
    "hourly_wear_rule",
    "max_signal_value",
    # The fourth axis. It is in the SLUG *and* compared here, which is not
    # redundant. The slug is what lets a 60 s store and a 3600 s store of the
    # same (length, step_size, signal_column) co-exist instead of competing --
    # an Axivity or E4 build writes both `epoch_60s` and `epoch_3600s` tables
    # carrying `enmo`, so that is a real pair of stores, not a hypothetical one. The
    # comparison is what stops a sidecar written before this key existed from
    # being blended into: `stored.get("epoch_length_s")` is None, which equals
    # no resolution anyone could pass.
    "epoch_length_s",
    # The version of the circadian FORMULAS, not a threshold.
    # It is set by `store_config` from the code, never passed: two stores whose
    # cosinor or IS were computed by different definitions differ in what a
    # column means exactly as two stores under different thresholds do, and a
    # resume across a definition change would otherwise blend them silently.
    "circadian_definitions",
)

#: Legal slug characters. The slug becomes a directory name, so it is held to
#: the same discipline ``schema.ID_PATTERN`` holds identifiers to and for the
#: same reason: it is a path segment.
SLUG_PATTERN = re.compile(r"[A-Za-z0-9._-]+")


#: Separates a configuration from the population it was swept over, in a slug:
#: ``E3600_L7_S7_steps__my_split-pretrain_held_out``. Two underscores, because one already
#: separates the configuration's own parts.
POPULATION_SEPARATOR: str = "__"


def population_slug(split: str, part: str) -> str:
    """The population part of a slug: one set of one frozen split, ``"my_split-pretrain_held_out"``.

    Parameters
    ----------
    split : str
        The frozen split's name, the stem of ``splits/<split>.parquet``.
    part : str
        One of its pre-training sets (``splits.PRETRAIN_SETS``: ``pretrain_fit``, ``pretrain_select``,
        ``pretrain_held_out``).

    Raises
    ------
    ValueError
        If either is empty, carries a character a path segment may not, or
        would make the slug ambiguous to read back (the separator, or a ``-``
        in the set's name).
    """
    for value, what in ((split, "split"), (part, "set")):
        if not value or not SLUG_PATTERN.fullmatch(value) or POPULATION_SEPARATOR in value:
            raise ValueError(f"{what} name {value!r} cannot name a feature store's population")
    if "-" in part:
        raise ValueError(f"set name {part!r} cannot carry '-': it separates the split from the set")
    return f"{split}-{part}"


def config_slug(
    *,
    epoch_length_s: int,
    length: int,
    step_size: int,
    signal_column: str,
    population: str | None = None,
) -> str:
    """Directory name for one window configuration, over one population.

    Parameters
    ----------
    epoch_length_s : int
        Resolution of the epoch table that was swept. Leads the slug because
        it is the coarsest fact about the store -- and because the canonical
        store already puts resolution first, in the filename
        (``epoch_3600s.parquet``).
    length, step_size : int
        Window length and stride, in whole calendar days.
    signal_column : str
        The epoch column that was swept.
    population : str, optional
        Who was swept, from :func:`population_slug`, when it is not everyone
        the store holds. In the path for the reason the window settings are: a
        store swept over ``pretrain_held_out`` and a later whole-cohort store of the same
        configuration must sit side by side, never blend into one directory.
        ``None`` (default): the whole store, and the slug is unchanged.

    Returns
    -------
    str
        ``"E3600_L7_S1_steps"`` for ``epoch_length_s=3600, length=7,
        step_size=1, signal_column="steps"``; with
        ``population="my_split-pretrain_held_out"``, ``"E3600_L7_S1_steps__my_split-pretrain_held_out"``.

    Raises
    ------
    ValueError
        If any of the three integers is below 1, or if the resulting slug
        would not be a legal path segment -- which in practice means
        ``signal_column`` carries a separator.

    Examples
    --------
    >>> config_slug(epoch_length_s=3600, length=7, step_size=1, signal_column="steps")
    'E3600_L7_S1_steps'
    >>> config_slug(epoch_length_s=60, length=1, step_size=1, signal_column="enmo")
    'E60_L1_S1_enmo'
    >>> config_slug(epoch_length_s=3600, length=7, step_size=7, signal_column="steps",
    ...             population=population_slug("my_split", "pretrain_held_out"))
    'E3600_L7_S7_steps__my_split-pretrain_held_out'
    """
    if length < 1 or step_size < 1:
        raise ValueError(
            f"length and step_size must be >= 1, got {length!r} and {step_size!r}"
        )
    if epoch_length_s < 1:
        raise ValueError(f"epoch_length_s must be >= 1, got {epoch_length_s!r}")
    if POPULATION_SEPARATOR in signal_column:
        raise ValueError(
            f"signal_column {signal_column!r} carries {POPULATION_SEPARATOR!r}, which "
            "separates a slug's configuration from its population"
        )
    slug = f"E{int(epoch_length_s)}_L{int(length)}_S{int(step_size)}_{signal_column}"
    if population is not None:
        slug = f"{slug}{POPULATION_SEPARATOR}{population}"
    if not SLUG_PATTERN.fullmatch(slug):
        raise ValueError(
            f"signal_column {signal_column!r} does not yield a legal directory "
            f"name (slug would be {slug!r}); allowed characters are "
            f"{SLUG_PATTERN.pattern}"
        )
    return slug


def config_dir(root: StorePath, slug: str) -> StorePath:
    """``<root>/features/<slug>`` -- everything one configuration owns."""
    if not SLUG_PATTERN.fullmatch(slug):
        raise ValueError(f"{slug!r} is not a legal configuration slug")
    return paths.join(canonical.features_dir(root), slug)


def feature_table_dir(root: StorePath, slug: str, table: str) -> StorePath:
    """Directory holding one table's shards."""
    _check_table_name(table)
    return paths.join(config_dir(root, slug), table)


def shard_path(
    root: StorePath, slug: str, table: str, shard_idx: int, *, tabular_format: str
) -> StorePath:
    """Path of one shard file."""
    stem = canonical.SHARD_STEM.format(idx=int(shard_idx))
    return paths.join(feature_table_dir(root, slug, table), f"{stem}.{tabular_format}")


def _check_table_name(table: str) -> None:
    if table not in FEATURE_TABLES:
        raise ValueError(f"unknown feature table {table!r}; expected one of {FEATURE_TABLES}")


def check_feature_table(frame: pd.DataFrame, table: str) -> None:
    """Structural check on one derived table -- columns and dtypes as declared.

    A *check*, not a gate: see the module docstring. It refuses a frame that
    could not be read back correctly, and has no opinion on the values.

    Parameters
    ----------
    frame : pandas.DataFrame
        The table to check.
    table : str
        One of :data:`FEATURE_TABLES`.

    Raises
    ------
    ValueError
        For an unknown table name.
    schema.SchemaError
        If a declared column is missing or carries an unexpected dtype.
    """
    _check_table_name(table)
    columns, dtypes = _COLUMNS[table], _DTYPES[table]

    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise schema.SchemaError(
            f"{table}: missing required column(s) {missing}. Required: {columns}"
        )
    wrong = {
        c: (dtypes[c], str(frame[c].dtype))
        for c in dtypes
        if c in frame.columns and str(frame[c].dtype) != dtypes[c]
    }
    if wrong:
        detail = ", ".join(f"{c}: expected {e!r}, got {g!r}" for c, (e, g) in wrong.items())
        raise schema.SchemaError(f"{table}: wrong dtype(s) -- {detail}")


def check_tables_agree(tables: dict[str, pd.DataFrame]) -> None:
    """Assert the two tables are the 1:1 pair ``sweep_windows`` promises.

    ``classical.sweep_windows`` returns one feature row and one QC row per window,
    linked by :data:`FEATURE_KEY`. That link is the whole reason a NaN in the
    feature table is always explainable -- so a store that broke it would be a
    store in which some NaN has no explanation. Checked at write time, where
    both frames are in hand.

    Raises
    ------
    schema.SchemaError
        If the two tables have different lengths, or their keys differ.
    """
    if set(tables) != set(FEATURE_TABLES):
        return
    features, qc = tables["windowed_features"], tables["window_qc"]
    if len(features) != len(qc):
        raise schema.SchemaError(
            f"windowed_features has {len(features)} rows and window_qc has {len(qc)}; "
            "sweep_windows emits exactly one of each per window"
        )
    if features.empty:
        return
    key = list(FEATURE_KEY)
    left = features[key].sort_values(key).reset_index(drop=True)
    right = qc[key].sort_values(key).reset_index(drop=True)
    if not left.equals(right):
        raise schema.SchemaError(
            "windowed_features and window_qc do not share the same "
            f"{key} rows -- the 1:1 link a QC table exists to provide is broken"
        )


# --- the configuration sidecar ------------------------------------------------


def config_path(root: StorePath, slug: str) -> StorePath:
    """Path of the configuration sidecar."""
    return paths.join(config_dir(root, slug), CONFIG_NAME)


def read_config(
    root: StorePath, slug: str, *, filesystem=None
) -> dict | None:
    """The configuration a store was built under, or ``None`` if not written yet."""
    path = config_path(root, slug)
    if not paths.exists(path, filesystem):
        return None
    return json.loads(paths.read_text(path, filesystem))


def config_differences(
    held: t.Mapping[str, t.Any], wanted: t.Mapping[str, t.Any]
) -> dict[str, tuple[t.Any, t.Any]]:
    """The :data:`CONFIG_KEYS` on which two feature-store configurations differ: ``{key: (held, wanted)}``.

    The one comparison of two feature sets' settings: a sweep resuming over a
    stored ``config.json`` (:func:`_sync_config`), and a kept model's feature
    set against the one on the root it is applied to (``models.apply.check_inputs``).
    Every key is compared, one absent from either side read as ``None``: a
    configuration written before a key was added differs from one holding it.
    """
    return {k: (held.get(k), wanted.get(k)) for k in CONFIG_KEYS if held.get(k) != wanted.get(k)}


def _sync_config(
    root: StorePath,
    slug: str,
    config: dict,
    *,
    overwrite: bool = False,
    filesystem=None,
    cache: set | None = None,
) -> None:
    """Write the sidecar on the first call; compare it on every later one.

    ``cache`` holds the sidecar paths this process has already written or
    compared; a path in it is not read again. Added to
    only after success, so a refused configuration is refused every time.

    The guard the slug cannot provide. Two runs differing only in
    ``min_valid_hours_per_day`` produce the same slug and would otherwise
    interleave shards computed under different rules -- with every row saying
    so individually, and nothing saying so about the store.

    ``overwrite=True`` **replaces** the stored configuration instead of
    comparing against it, because that is the one situation where it is *meant*
    to change: a rebuild is precisely a run under new rules. Refusing there
    sent the operator in a circle -- the message said "rebuild with overwrite",
    which is exactly what they had asked for. The same fix
    ``canonical._sync_shard_index`` already records making, for the same
    reason. Since ``overwrite`` also rewrites every shard, no row survives
    under the old rules.
    """
    missing = [k for k in CONFIG_KEYS if k not in config]
    if missing:
        raise ValueError(f"config is missing required key(s) {missing}")
    key = str(config_path(root, slug))
    if cache is not None and key in cache:
        return
    stored = read_config(root, slug, filesystem=filesystem)
    if stored is None or overwrite:
        paths.mkdir(config_dir(root, slug), filesystem)
        paths.write_text(
            config_path(root, slug), json.dumps(config, indent=2, default=str), filesystem
        )
        if cache is not None:
            cache.add(key)
        return
    disagree = config_differences(stored, config)
    if not disagree and cache is not None:
        cache.add(key)
    if disagree:
        detail = ", ".join(f"{k}: stored {s!r}, requested {r!r}" for k, (s, r) in disagree.items())
        raise ValueError(
            f"the feature store at {config_dir(root, slug)} was built under a different "
            f"configuration -- {detail}. Every row records its own thresholds, but the "
            "store as a whole would then mix rules with nothing in the path to say so. "
            "Use a different signal/length/step (a different slug), or rebuild with "
            "overwrite=True."
        )


# --- writing ------------------------------------------------------------------


def write_feature_shard(
    tables: dict[str, pd.DataFrame],
    root: StorePath,
    *,
    slug: str,
    shard_idx: int,
    shard_index: pd.DataFrame,
    config: dict,
    tabular_format: str | None = None,
    overwrite: bool = False,
    filesystem=None,
    sync_cache: set | None = None,
) -> dict[str, StorePath]:
    """Write one batch's rows as shard ``shard_idx`` of each feature table.

    Parameters
    ----------
    tables : dict
        Table name -> this batch's frame. Keys must be a subset of
        :data:`FEATURE_TABLES`. A table may legitimately be **empty** for a
        batch -- every participant in it too short to yield a window, say --
        and still gets a shard file, so a reader finds the schema rather than
        a hole, and so the shard counts as done on a resume.
    root : Path or str
        Dataset root, or a bucket URI (with ``filesystem``).
    slug : str
        Configuration slug, from :func:`config_slug`.
    shard_idx : int
        Which shard this batch is. Must appear in ``shard_index``.
    shard_index : pandas.DataFrame
        The **whole** plan from ``io/canonical.plan_shards``, not just this
        shard's share -- written out on the first call and compared on every
        later one, so a plan that moved under a half-built store is caught.
    config : dict
        The sweep configuration, carrying at least :data:`CONFIG_KEYS`.
        Written once and compared thereafter.
    tabular_format : str, optional
        Defaults to the root's declared ``TabularFileFormat``.
    overwrite : bool, optional
        ``False`` (default) leaves an existing shard untouched and returns its
        path -- which is what makes a run resumable. ``True`` rewrites the
        shard **and** replaces the stored ``config.json`` and shard index: a
        rebuild is precisely a run under new rules, and refusing it there
        would leave no way to change a configuration except deleting the
        directory by hand.
    filesystem : pyarrow.fs.FileSystem, optional
        Required for a ``gs://`` root.
    sync_cache : set, optional
        A caller-owned set kept for the whole run; ``config.json`` and the
        shard index are read and compared once per process rather than once
        per batch (``io/canonical.write_canonical_shard`` has the same
        keyword). ``None`` compares on every call.

    Returns
    -------
    dict
        Table name -> the shard file written (or the existing one).

    Raises
    ------
    ValueError
        For an unknown table name, a ``shard_idx`` absent from the plan, a
        frame carrying a participant the plan assigns elsewhere, a stored
        index or config that disagrees, or a slug that is not a legal path
        segment.
    schema.SchemaError
        If a table fails :func:`check_feature_table` or the 1:1 link check.
    """
    root = paths.location(root, filesystem)
    fmt = canonical.resolve_format(root, tabular_format, filesystem)

    unknown = set(tables) - set(FEATURE_TABLES)
    if unknown:
        raise ValueError(
            f"unknown feature table(s) {sorted(unknown)}; expected {FEATURE_TABLES}"
        )
    for name, frame in tables.items():
        check_feature_table(frame, name)
    check_tables_agree(tables)

    planned = set(shard_index["shard_idx"].astype("int64"))
    if int(shard_idx) not in planned:
        raise ValueError(
            f"shard_idx {shard_idx} is not in the plan (it names shards "
            f"{min(planned, default=None)}..{max(planned, default=None)})"
        )
    members = set(
        shard_index.loc[
            shard_index["shard_idx"].astype("int64") == int(shard_idx), "participant_id"
        ].astype("string")
    )
    for name, frame in tables.items():
        if frame.empty:
            continue
        stray = set(frame["participant_id"].astype("string")) - members
        if stray:
            # The count, never the ids: this message lands in logs, and
            # identifiers are individual-level data.
            raise ValueError(
                f"{name}: {len(stray)} participant(s) in this batch are assigned to a "
                f"different shard than {shard_idx} by the plan"
            )

    _sync_config(
        root, slug, config, overwrite=overwrite, filesystem=filesystem, cache=sync_cache
    )
    _sync_shard_index(
        root, slug, shard_index, fmt=fmt, overwrite=overwrite, filesystem=filesystem,
        cache=sync_cache,
    )

    written: dict[str, StorePath] = {}
    for name, frame in tables.items():
        path = shard_path(root, slug, name, shard_idx, tabular_format=fmt)
        if paths.exists(path, filesystem) and not overwrite:
            written[name] = path
            continue
        paths.mkdir(feature_table_dir(root, slug, name), filesystem)
        canonical.write_frame_atomic(
            frame[_COLUMNS[name]], path, fmt, filesystem
        )
        written[name] = path
    return written


def _index_path(root: StorePath, slug: str, fmt: str) -> StorePath:
    return paths.join(config_dir(root, slug), f"{canonical.SHARD_INDEX_STEM}.{fmt}")


def _sync_shard_index(
    root: StorePath,
    slug: str,
    shard_index: pd.DataFrame,
    *,
    fmt: str,
    overwrite: bool = False,
    filesystem=None,
    cache: set | None = None,
) -> None:
    """Write the plan on the first call; compare it on every later one.

    ``overwrite=True`` replaces it, for the reason :func:`_sync_config`
    records: a rebuild is allowed to change the cohort it covers. ``cache``
    as for :func:`_sync_config`.
    """
    path = _index_path(root, slug, fmt)
    key = str(path)
    if cache is not None and key in cache:
        return
    if overwrite or not paths.exists(path, filesystem):
        paths.mkdir(config_dir(root, slug), filesystem)
        canonical.write_frame_atomic(shard_index, path, fmt, filesystem)
        if cache is not None:
            cache.add(key)
        return
    stored = _read_one(path, fmt, filesystem)
    left = stored[["participant_id", "shard_idx"]].astype(
        {"participant_id": "string", "shard_idx": "int64"}
    ).sort_values("participant_id").reset_index(drop=True)
    right = shard_index[["participant_id", "shard_idx"]].astype(
        {"participant_id": "string", "shard_idx": "int64"}
    ).sort_values("participant_id").reset_index(drop=True)
    if not left.equals(right):
        raise ValueError(
            f"the shard plan stored at {path} disagrees with the one passed in. A plan "
            "that moves under a half-built store would put a participant's rows in two "
            "shards, or none. Rebuild with overwrite=True, or pass the same cohort."
        )
    if cache is not None:
        cache.add(key)


def read_shard_index(
    root: StorePath, slug: str, *, tabular_format: str | None = None, filesystem=None
) -> pd.DataFrame | None:
    """The plan a feature store was written against, or ``None`` before its first shard.

    ``participant_id`` -> ``shard_idx``, as :func:`write_feature_shard` stored
    it. With :func:`pending_feature_shards` it is how far a sweep has got,
    read off the store itself.
    """
    root = paths.location(root, filesystem)
    fmt = canonical.resolve_format(root, tabular_format, filesystem)
    path = _index_path(root, slug, fmt)
    if not paths.exists(path, filesystem):
        return None
    return _read_one(path, fmt, filesystem)


def pending_feature_shards(
    root: StorePath,
    slug: str,
    shard_index: pd.DataFrame,
    *,
    tabular_format: str | None = None,
    filesystem=None,
) -> set[int]:
    """Shards the plan names that are not yet fully written.

    A shard counts as done only when **both** tables have a file for it: the
    two are written in sequence, so a run killed between them leaves one
    behind, and treating that shard as finished would lose the other half
    permanently.

    Returns
    -------
    set of int
        Shard indices still to write. Empty when the store is complete.
    """
    root = paths.location(root, filesystem)
    fmt = canonical.resolve_format(root, tabular_format, filesystem)
    planned = set(int(i) for i in shard_index["shard_idx"].astype("int64").unique())
    pending: set[int] = set()
    for shard_idx in planned:
        for table in FEATURE_TABLES:
            if not paths.exists(
                shard_path(root, slug, table, shard_idx, tabular_format=fmt), filesystem
            ):
                pending.add(shard_idx)
                break
    return pending


def unplanned_feature_shards(
    root: StorePath,
    slug: str,
    shard_index: pd.DataFrame,
    *,
    tabular_format: str | None = None,
    filesystem=None,
) -> set[int]:
    """Shards present on disk that the plan does **not** name.

    The mirror of :func:`pending_feature_shards`, and the condition that one
    cannot see: ``pending`` asks whether everything expected is here,
    this asks whether anything unexpected is.

    They arise together. ``overwrite=True`` replaces the stored plan (see
    :func:`_sync_shard_index`), so a rebuild over a **smaller** cohort leaves the
    wider run's shards behind -- and those rows were computed under the previous
    ``config.json``, which the same call also replaced. Nothing in the path says
    so, which is exactly the mixing :func:`_sync_config` exists to prevent.

    Public rather than private because the state is a fact about the store that a
    caller may want to inspect, report or clear without re-deriving how a shard
    filename reads.

    Parameters
    ----------
    root : Path or str
    slug : str
        Configuration slug, from :func:`config_slug`.
    shard_index : pandas.DataFrame
        The plan, from ``io/canonical.plan_shards``.
    tabular_format : str, optional
    filesystem : pyarrow.fs.FileSystem, optional

    Returns
    -------
    set of int
        Shard indices found in either table's directory and absent from the
        plan. Empty for a clean store.
    """
    root = paths.location(root, filesystem)
    fmt = canonical.resolve_format(root, tabular_format, filesystem)
    planned = set(int(i) for i in shard_index["shard_idx"].astype("int64").unique())

    present: set[int] = set()
    for table in FEATURE_TABLES:
        directory = feature_table_dir(root, slug, table)
        if not paths.is_dir(directory, filesystem):
            continue
        for name, is_file in paths.list_dir(directory, filesystem):
            if not is_file:
                continue
            shard_idx = canonical.shard_idx_of_name(name, fmt)
            if shard_idx is not None:
                present.add(shard_idx)
    return present - planned


def finalize_feature_store(
    root: StorePath,
    slug: str,
    shard_index: pd.DataFrame,
    *,
    tabular_format: str | None = None,
    filesystem=None,
) -> bool:
    """Mark the store complete, if every planned shard is present and no other is.

    Writes :data:`io.canonical.COMPLETE_MARKER` and nothing else -- there is
    no coalesce step here; see the module docstring for why. The marker is
    stamped by :func:`io.canonical.write_complete_marker`, so it carries the
    same JSON payload a canonical shard directory does (``layout_version``,
    ``n_shards``, ``tabular_format``, ``written_utc``) rather than a
    zero-byte sentinel -- an existence marker that cannot say *what* it
    completed. Shard *counts* are not disclosive; no participant
    identifier or count enters the file.

    Returns ``False``, writing nothing, in **two** cases, and they differ in
    kind:

    - **Shards are missing** (:func:`pending_feature_shards`) -- a partial run
      cannot bless itself. This is *come back later*: finish the batches and call
      again, which is what makes a killed run resumable.
    - **Shards are present that the plan does not name**
      (:func:`unplanned_feature_shards`) -- this is *a human must decide*. No
      retry clears it, and the rows are not merely surplus: ``overwrite=True``
      replaced ``config.json`` too, so they were computed under different rules.
      A warning names the shard indices, because returning a bare ``False`` here
      is indistinguishable from the resumable case and the runners print it as
      one line.

    Shard **indices** are named in that warning and participants never are: a
    shard number is not individual-level data, which is the same line
    ``canonical.finalize_canonical_table`` draws.

    Returns
    -------
    bool
        Whether the store was blessed.
    """
    root = paths.location(root, filesystem)
    pending = pending_feature_shards(
        root, slug, shard_index, tabular_format=tabular_format, filesystem=filesystem
    )
    unplanned = unplanned_feature_shards(
        root, slug, shard_index, tabular_format=tabular_format, filesystem=filesystem
    )
    if unplanned:
        # Warned about even when shards are also missing: the two are
        # independent problems and the caller fixes them differently.
        warnings.warn(
            f"{config_dir(root, slug)} holds {len(unplanned)} shard(s) the plan "
            f"does not name: {sorted(unplanned)}. The store is left unblessed. "
            "These are usually left by a rebuild over a smaller cohort, which "
            "also replaced config.json -- so their rows were computed under a "
            "different configuration and reading the store would mix rules. "
            "Remove them, or rebuild the wider cohort.",
            UserWarning,
            stacklevel=2,
        )
    if pending or unplanned:
        return False
    canonical.write_complete_marker(
        config_dir(root, slug),
        canonical.resolve_format(root, tabular_format, filesystem),
        n_shards=len({int(i) for i in shard_index["shard_idx"]}),
        filesystem=filesystem,
    )
    return True


def is_feature_store_complete(root: StorePath, slug: str, *, filesystem=None) -> bool:
    """Whether this store is blessed **and still earns it**.

    The marker alone is not the answer, and trusting it was a real hole. A store
    that finished cleanly carries ``_COMPLETE``; a later rebuild over a smaller
    cohort then replaces the plan and leaves the wider run's shards behind, and
    :func:`finalize_feature_store` correctly declines to write a *new* marker --
    but the old one is still sitting there asserting completeness. The store then
    reads as complete while holding rows from two configurations, and
    ``riseup.run.windowing`` uses this very function as its overwrite guard,
    so the next run would refuse to touch it.

    So completeness is **derived, not cached**: the marker must be present *and*
    no shard may be on disk that the store's own index does not name. Nothing is
    deleted to achieve that -- a stale marker is simply no longer believed, which
    is cheaper than a deletion and cannot half-fail.

    The store's **stored** index is the plan consulted, so this needs no
    ``shard_index`` argument and stays a listing-only question: one small read
    plus one ``list_dir`` per table, never a shard.

    Returns
    -------
    bool
        ``False`` for an unmarked store, and for a marked one holding shards its
        index does not name.
    """
    root = paths.location(root, filesystem)
    if not paths.exists(
        canonical.complete_marker_path(config_dir(root, slug)), filesystem
    ):
        return False

    fmt = canonical.resolve_format(root, None, filesystem)
    index_path = _index_path(root, slug, fmt)
    if not paths.exists(index_path, filesystem):
        # No plan to check against. A store this module wrote always has one, so
        # this is a hand-assembled store and the marker is all there is to go on.
        return True
    stored = _read_one(index_path, fmt, filesystem)
    return not unplanned_feature_shards(
        root, slug, stored, tabular_format=fmt, filesystem=filesystem
    )


# --- reading ------------------------------------------------------------------


def read_feature_tables(
    root: StorePath,
    slug: str,
    *,
    tables: list[str] | None = None,
    participant_ids: list[str] | None = None,
    tabular_format: str | None = None,
    filesystem=None,
) -> dict[str, pd.DataFrame]:
    """Read a configuration's feature tables back.

    Parameters
    ----------
    root : Path or str
        Dataset root.
    slug : str
        Configuration slug, from :func:`config_slug`.
    tables : list of str, optional
        Which tables to read. Defaults to both.
    participant_ids : list of str, optional
        Only these participants. With an index, only the shards it names for
        them are opened -- one shard for one person, which is what makes a
        per-participant view of a cohort-scale store cheap. Without one, every
        listed shard is read and filtered, the pre-index posture below.
    tabular_format : str, optional
        Defaults to the root's declared ``TabularFileFormat``.
    filesystem : pyarrow.fs.FileSystem, optional

    Returns
    -------
    dict
        Table name -> frame, with declared dtypes restored.

    Raises
    ------
    FileNotFoundError
        If the configuration directory holds no shard for a requested table.

    Notes
    -----
    **The index is the authority on what belongs to the store, not the
    listing.** A configuration directory can hold shards from a superseded,
    wider plan -- rebuild a three-shard store over one shard's worth of
    participants and shards 1 and 2 are still sitting there -- and globbing would
    fold those orphans back in, returning a cohort nobody asked for. Worse than
    in ``io/canonical.py``, where the same rule is recorded: ``overwrite=True``
    replaces ``config.json`` as well, so an orphan's rows were computed under
    *different thresholds* and nothing in the path says so.

    A directory with no index at all is read by listing, which is the posture
    ``canonical._read_sharded`` takes for a store written before indices existed.
    Here it is a backstop rather than a path: :func:`write_feature_shard` writes
    the index before any shard, so every store this module produced has one.

    Reads **every shard the index names**. At cohort scale that is still a large
    read and this function does not pretend otherwise -- use
    ``io/tree.store_sizes`` to price it first, or open the
    directory with ``pyarrow.dataset`` and push a filter down.
    """
    root = paths.location(root, filesystem)
    fmt = canonical.resolve_format(root, tabular_format, filesystem)
    wanted = list(tables) if tables is not None else list(FEATURE_TABLES)

    # One index per CONFIGURATION, not one per table -- the structural difference
    # from `io/canonical.py`, whose index sits inside each table's own directory.
    # Read once and reused across both tables, since both are sharded by it.
    index_path = _index_path(root, slug, fmt)
    needed: set[int] | None = None
    if paths.exists(index_path, filesystem):
        index = _read_one(index_path, fmt, filesystem)
        if participant_ids is not None:
            wanted_ids = {str(p) for p in participant_ids}
            index = index[index["participant_id"].astype(str).isin(wanted_ids)]
        needed = set(index["shard_idx"].astype("int64"))

    out: dict[str, pd.DataFrame] = {}
    for table in wanted:
        _check_table_name(table)
        directory = feature_table_dir(root, slug, table)
        if not paths.is_dir(directory, filesystem):
            raise FileNotFoundError(f"no {table} shards at {directory}")
        present = sorted(
            (shard_idx, name)
            for name, is_file in paths.list_dir(directory, filesystem)
            if is_file
            and (shard_idx := canonical.shard_idx_of_name(name, fmt)) is not None
        )
        if not present:
            raise FileNotFoundError(f"no {table} shards at {directory}")
        names = [
            name for shard_idx, name in present if needed is None or shard_idx in needed
        ]
        if not names:
            # The directory holds shards and the plan names none of them. That is
            # a store to inspect, not a file that is missing -- so an empty,
            # correctly typed frame rather than a FileNotFoundError that would
            # read as "nothing was ever written here".
            out[table] = pd.DataFrame(columns=_COLUMNS[table]).astype(_DTYPES[table])
            continue
        frames = [
            _read_one(paths.join(directory, name), fmt, filesystem) for name in names
        ]
        frame = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
        if participant_ids is not None:
            keep = frame["participant_id"].astype(str).isin({str(p) for p in participant_ids})
            frame = frame[keep].reset_index(drop=True)
        out[table] = _normalise(frame, table)
    return out


def _read_one(path: StorePath, fmt: str, filesystem=None) -> pd.DataFrame:
    """Deserialize one shard.

    Not ``canonical._read_frame``: that one looks its date columns up by
    *canonical* table name, and a feature table is not one of those. The
    serialization primitive is shared (below); the column vocabulary is not.
    """
    if fmt == "parquet":
        if filesystem is None:
            return pd.read_parquet(path)
        import pyarrow.parquet as pq

        return pq.read_table(
            str(paths.fs_path(path, filesystem)), filesystem=filesystem
        ).to_pandas()
    return pd.read_csv(path, sep=canonical.SEPARATORS[fmt])


def _normalise(frame: pd.DataFrame, table: str) -> pd.DataFrame:
    """Restore declared dtypes and meaningful empty strings after a read."""
    if "qc_fail_reasons" in frame.columns:
        # csv/tsv cannot distinguish "" from missing, and the canonical value
        # for "no criterion fired" is the empty string, not a null -- the same
        # rule io/canonical.py applies to `night_qc_flags`.
        frame["qc_fail_reasons"] = frame["qc_fail_reasons"].fillna("")
    for column in _DATETIME_COLUMNS:
        if column in frame.columns:
            frame[column] = pd.to_datetime(frame[column])
    declared = {c: t for c, t in _DTYPES[table].items() if c in frame.columns}
    return frame.astype(declared)


def store_config(
    *,
    epoch_length_s: int,
    length: int,
    step_size: int,
    signal_column: str,
    min_wear_fraction_per_hour: float,
    min_valid_hours_per_day: int,
    min_valid_days_per_window: int,
    min_populated_profile_bins: int,
    cosinor_transform: str,
    max_gap_days: int,
    descriptive_gate: str,
    hourly_wear_rule: str,
    max_signal_value: float | None,
    respect_sessions: bool = True,
    **extra,
) -> dict:
    """Build the ``config.json`` payload from a sweep's parameters.

    Keyword-only and exhaustive over :data:`CONFIG_KEYS` on purpose: a caller
    that forgets a threshold gets a ``TypeError`` here rather than a store
    whose sidecar quietly omits the one parameter that changed. ``extra`` is
    recorded but never compared -- somewhere to put a timezone or a git sha.

    ``circadian_definitions`` is not a parameter: it is the version of the
    formulas this code computes (``windowing/features/circadian.CIRCADIAN_DEFINITIONS``),
    written last so nothing in ``extra`` can claim another.
    """
    return {
        "epoch_length_s": int(epoch_length_s),
        "length": int(length),
        "step_size": int(step_size),
        "signal_column": str(signal_column),
        "min_wear_fraction_per_hour": float(min_wear_fraction_per_hour),
        "min_valid_hours_per_day": int(min_valid_hours_per_day),
        "min_valid_days_per_window": int(min_valid_days_per_window),
        "min_populated_profile_bins": int(min_populated_profile_bins),
        "cosinor_transform": str(cosinor_transform),
        "max_gap_days": int(max_gap_days),
        "respect_sessions": bool(respect_sessions),
        "descriptive_gate": str(descriptive_gate),
        "hourly_wear_rule": str(hourly_wear_rule),
        # Kept as None rather than coerced: "no bound" and "a bound of 0.0" are
        # different statements, and JSON round-trips null exactly.
        "max_signal_value": (
            None if max_signal_value is None else float(max_signal_value)
        ),
        **extra,
        "circadian_definitions": CIRCADIAN_DEFINITIONS,
    }
