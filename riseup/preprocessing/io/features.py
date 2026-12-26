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

A shard is known by its number alone, and ``index.<fmt>`` says whose rows a
number holds. So a resume keeps the batches the store was started with: one
whose plan differs (another batch size, people added or removed) is refused by
:func:`pending_feature_shards`, with what differs, before anything is computed.
Counted by number alone, a batch of another plan would pass as written for
people it does not hold, and the store would be marked complete without them.
"""

from __future__ import annotations

import json
import re
import typing as t
import warnings

import pandas as pd

from riseup import __version__
from riseup.preprocessing import schema
from riseup.preprocessing.build_settings import shown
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
#: The columns either table declares as text, read as text from a csv or tsv file (:func:`_read_one`).
_TEXT_COLUMNS: dict[str, str] = {
    column: dtype for dtypes in _DTYPES.values() for column, dtype in dtypes.items() if dtype == "string"
}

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
            f"{table}: missing required column(s) {schema.listed(missing)}. Required: {schema.listed(columns)}"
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
            f"{schema.named_key(key)} rows -- the 1:1 link a QC table exists to provide is broken"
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


#: The key naming the build of the canonical tables something was made from while that build's record was open (a
#: build that never recorded itself as finished). Written only then, beside a null ``canonical_build_id``, so a record
#: made on a finished build, or on tables with no build record, holds what it held before the key existed. Held by:
#:
#: - a feature set's ``config.json`` (the sweep, ``riseup.run.windowing``), outside :data:`CONFIG_KEYS` and dropped
#:   before a learner's id hashes the configuration (:data:`UNHASHED_CONFIG_KEYS`);
#: - normalisation statistics' records (``models.data.normalise``);
#: - a run's spec, an embedding run's and an application's included (``models.io.runs.RunSpec``'s field of this name,
#:   hashed at the task level);
#: - an experiment's record (``models.experiment``), hashed into the experiment's id, and a kept model's provenance.
#:
#: All but the sweep read the build through ``models.io.runs.read_build``; the sweep reads ``canonical.last_build``. A
#: feature set, statistics and a run's spec are read back through :func:`build_read`.
UNFINISHED_BUILD_KEY: str = "unfinished_build_id"

#: The key naming the version of RISE UP that computed a feature set (:func:`store_config`): the one that started it,
#: which a resume under another version leaves as it is.
VERSION_KEY: str = "riseup_version"

#: The keys of ``config.json`` no id hashes: ``models.data.tabular.check_store`` drops them from what a learner's id is
#: made of. Neither changes a value the set holds, so a set that records one is the same input as a set that does not.
#: Whether the circadian formulas changed between two versions is ``circadian_definitions``' to say, which is hashed.
UNHASHED_CONFIG_KEYS: tuple[str, ...] = (UNFINISHED_BUILD_KEY, VERSION_KEY)


def build_read(config: t.Mapping[str, t.Any]) -> str | None:
    """The build of the canonical tables a record says it read, finished or not; ``None`` when it recorded neither.

    ``config`` is a feature set's ``config.json``, the record of normalisation
    statistics or a run's spec (:data:`UNFINISHED_BUILD_KEY`). What to compare with
    another build (``canonical.is_other_build``: unknown is never out of date).
    """
    return config.get("canonical_build_id") or config.get(UNFINISHED_BUILD_KEY)


def config_differences(
    held: t.Mapping[str, t.Any], wanted: t.Mapping[str, t.Any]
) -> dict[str, tuple[t.Any, t.Any]]:
    """The :data:`CONFIG_KEYS` on which two feature-store configurations differ: ``{key: (held, wanted)}``.

    The one comparison of two feature sets' settings: a sweep resuming over a
    stored ``config.json`` (:func:`resume_differences`, which adds two keys of
    its own), and a kept model's feature set against the one on the root it is
    applied to (``models.apply.check_inputs``). Every key is compared, one
    absent from either side read as ``None``: a configuration written before a
    key was added differs from one holding it.
    """
    return {k: (held.get(k), wanted.get(k)) for k in CONFIG_KEYS if held.get(k) != wanted.get(k)}


#: The keys a run that adds to a feature set compares beside :data:`CONFIG_KEYS` (:func:`resume_differences`): the
#: recordings' time zone, without which the change of the clocks is not checked, and the dataset's deployment regime.
#: Not in :data:`CONFIG_KEYS`, whose values an application's id hashes (``models.apply``), so a key added there would
#: move every one.
RESUME_KEYS: tuple[str, ...] = ("timezone", "deployment_regime")


def resume_differences(
    stored: t.Mapping[str, t.Any], wanted: t.Mapping[str, t.Any]
) -> dict[str, tuple[t.Any, t.Any]]:
    """The settings on which a run differs from the feature set it would add to: ``{key: (stored, wanted)}``.

    Empty where the run may resume the set. Any difference refuses it, since
    one set would then hold windows computed under two rules, and nothing in
    its folder's name would say so. Asked by the write (:func:`_sync_config`),
    by ``riseup.run.windowing`` and ``io.batch_run.run_batches`` before they
    read an epoch, and by the dashboard (``viz.views.preprocess.feature_target``).

    Over :data:`CONFIG_KEYS` it is :func:`config_differences`, where a key the
    stored configuration lacks is a difference. Over :data:`RESUME_KEYS` only a
    key both hold is compared, so a set written before they were recorded still
    resumes. ``None`` is a value there like any other: a set whose time zone is
    ``None`` was not checked for a change of the clocks, and differs from a run
    that would check it.
    """
    differences = config_differences(stored, wanted)
    for key in RESUME_KEYS:
        if key in stored and key in wanted and stored[key] != wanted[key]:
            differences[key] = (stored[key], wanted[key])
    return differences


#: How a refusal names a setting that is no option of the command, or whose option says the opposite of the setting
#: (:func:`other_settings_words`); any other is named by the caller, or by its key in ``config.json``.
SETTING_WORDS: dict[str, str] = {
    "respect_sessions": "windows kept inside sessions",
    "circadian_definitions": "how this version of RISE UP computes the circadian features",
    "timezone": "the recordings' time zone",
    "deployment_regime": "DeploymentRegime in dataset_description.json",
}


def other_settings_words(
    folder: StorePath, differences: t.Mapping[str, tuple[t.Any, t.Any]], *, names: t.Mapping[str, str] | None = None
) -> str:
    """Why a run may not add to the feature set in ``folder``: a sentence, then a line for each of ``differences``.

    ``--max-gap-days: started with 1, now 0``, as a resumed build of the
    canonical tables words its own (``build_settings.BuildSettings.differences``).
    ``names`` gives a key's name as the caller's user typed it; a key it lacks
    is named by :data:`SETTING_WORDS`, or as ``config.json`` names it. The way
    out is the caller's to add.
    """
    names = names or {}
    lines = [f"{names.get(key) or SETTING_WORDS.get(key, key)}: started with {shown(started)}, now {shown(now)}"
             for key, (started, now) in differences.items()]
    return (f"the feature set {folder} was computed with other settings, and one feature set never holds windows "
            "computed under two:\n  - " + "\n  - ".join(lines))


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

    What is compared is :func:`resume_differences`. A runner asks it before it
    reads an epoch, so this refusal is met only by a caller that did not, or
    where another run changed the set in between.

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
        raise ValueError(f"config is missing required key(s) {schema.listed(missing)}")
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
    differences = resume_differences(stored, config)
    if differences:
        raise ValueError(other_settings_words(config_dir(root, slug), differences)
                         + "\nWrite it with the settings it was started with, or compute it again with overwrite=True.")
    if cache is not None:
        cache.add(key)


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
    records: a rebuild is allowed to change the cohort it covers. Otherwise a
    plan that differs is refused (:func:`_refuse_other_batches`). ``cache`` as
    for :func:`_sync_config`.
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
    _refuse_other_batches(root, slug, shard_index, fmt=fmt, filesystem=filesystem)
    if cache is not None:
        cache.add(key)


def _stored_plan(root: StorePath, slug: str, fmt: str, filesystem) -> pd.DataFrame | None:
    """The plan in the store's index, its identifiers text (``007`` in a csv is a name, not a number); ``None``
    where the store has no index."""
    path = _index_path(root, slug, fmt)
    return canonical._read_index_frame(path, fmt, filesystem) if paths.exists(path, filesystem) else None


def _refuse_other_batches(root: StorePath, slug: str, shard_index: pd.DataFrame, *, fmt: str, filesystem) -> None:
    """Refuse a plan whose batches are not those the store was started with (``canonical.plan_differences``).

    Counts, never the ids: the message lands in logs, and identifiers are individual-level data. A store with no
    index has nothing to compare: :func:`write_feature_shard` writes the index before the first shard.
    """
    stored = _stored_plan(root, slug, fmt, filesystem)
    lines = [] if stored is None else canonical.plan_differences(stored, shard_index, names=False)
    if lines:
        raise ValueError(
            f"{config_dir(root, slug)} was started with other batches than this run plans:\n  - "
            + "\n  - ".join(lines)
            + "\nA saved batch is known by its number alone. It would count as done for people it does not hold, and "
            "the feature set could be marked complete without them.\n"
            "Run again with the batch size and the participants it was started with, or compute the feature set again "
            "with --overwrite (overwrite=True in Python).")


def read_shard_index(
    root: StorePath, slug: str, *, tabular_format: str | None = None, filesystem=None
) -> pd.DataFrame | None:
    """The plan a feature store was written against, or ``None`` before its first shard.

    ``participant_id`` -> ``shard_idx``, as :func:`write_feature_shard` stored
    it. With :func:`pending_feature_shards` it is how far a sweep has got,
    read off the store itself.
    """
    root = paths.location(root, filesystem)
    return _stored_plan(root, slug, canonical.resolve_format(root, tabular_format, filesystem), filesystem)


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

    A shard is asked for by its number, so the plan must be the one the store
    was started with, which its index holds: any other is refused. A store
    with no shard yet has nothing to compare, and every shard is pending.

    Returns
    -------
    set of int
        Shard indices still to write. Empty when the store is complete.

    Raises
    ------
    ValueError
        If the store was started with other batches: another batch size, or
        other participants. The message says what differs, in counts.
    """
    root = paths.location(root, filesystem)
    fmt = canonical.resolve_format(root, tabular_format, filesystem)
    _refuse_other_batches(root, slug, shard_index, fmt=fmt, filesystem=filesystem)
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

    return set().union(*_shards_on_disk(root, slug, fmt, filesystem).values()) - planned


def _shards_on_disk(root: StorePath, slug: str, fmt: str, filesystem) -> dict[str, set[int]]:
    """The shard indices in each table's directory, from one listing per table."""
    held: dict[str, set[int]] = {}
    for table in FEATURE_TABLES:
        directory = feature_table_dir(root, slug, table)
        entries = paths.list_dir(directory, filesystem) if paths.is_dir(directory, filesystem) else []
        held[table] = {shard_idx for name, is_file in entries
                       if is_file and (shard_idx := canonical.shard_idx_of_name(name, fmt)) is not None}
    return held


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

    Raises
    ------
    ValueError
        If the plan is not the one the store was started with
        (:func:`pending_feature_shards`).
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


def is_feature_store_complete(
    root: StorePath, slug: str, *, tabular_format: str | None = None, filesystem=None
) -> bool:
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
    the shards on disk must be those the store's own index names, in both
    tables: none besides, and none missing. A marker over missing shards was
    written against another plan than the index, so people the index names are
    in no table. Nothing is deleted to achieve that -- a stale marker is simply
    no longer believed, which is cheaper than a deletion and cannot half-fail.

    The store's **stored** index is the plan consulted, so this needs no
    ``shard_index`` argument and stays a listing-only question: one small read
    plus one ``list_dir`` per table, never a shard. The index and the shards
    are looked for in ``tabular_format``, the root's declared format when it is
    not given: a caller reading a set in a format it names asks about that one.

    Returns
    -------
    bool
        ``False`` for an unmarked store, and for a marked one holding shards its
        index does not name, or lacking one it does.
    """
    root = paths.location(root, filesystem)
    if not paths.exists(
        canonical.complete_marker_path(config_dir(root, slug)), filesystem
    ):
        return False

    fmt = canonical.resolve_format(root, tabular_format, filesystem)
    stored = _stored_plan(root, slug, fmt, filesystem)
    if stored is None:
        # No plan to check against. A store this module wrote always has one, so
        # this is a hand-assembled store and the marker is all there is to go on.
        return True
    planned = {int(i) for i in stored["shard_idx"]}
    return all(held == planned for held in _shards_on_disk(root, slug, fmt, filesystem).values())


# --- reading ------------------------------------------------------------------


def list_feature_sets(root: StorePath, *, filesystem=None) -> list[str]:
    """List the feature sets of a dataset folder, by name.

    A *feature set* is the folder under a dataset folder's ``features/`` that
    holds one signal's features over windows of one length and step (a
    *window* is a span of whole calendar days of one person's recording, and
    a *feature* is one number summarising the signal over it). The command
    ``python -m riseup.run.windowing`` writes one for each signal and
    setting, and a raw-sensor command given ``--with-features`` writes one
    too. Use this function to see the names you can pass, as ``slug``, to
    ``riseup.preprocessing.read_feature_tables``.

    A name says what the set holds: ``E3600_L7_S1_steps`` holds the features
    of the column ``steps``, computed from epochs of 3600 seconds (an *epoch*
    is the fixed slice of time that one row of the ``epochs`` table
    summarises, here an hour) over windows of 7 days, a new one starting
    every 1 day.

    It reads the folder's listing and opens no file. Every folder directly in
    ``features/`` is listed, a feature set still being written, or left
    unfinished, included: ``read_feature_tables`` warns when it reads one.

    Parameters
    ----------
    root : str or pathlib.Path
        The dataset folder: the one holding ``features/``. A cloud location
        such as ``"gs://bucket/study"`` is accepted when ``filesystem`` is
        given.
    filesystem : pyarrow.fs.FileSystem, optional
        The filesystem holding ``root``, for a folder in cloud storage. By
        default, the local disk.

    Returns
    -------
    list of str
        The names of the feature sets, sorted, such as
        ``["E3600_L7_S1_steps"]``. Empty when the folder has no
        ``features/``, or nothing in it, and when the folder itself does not
        exist (see Notes).

    Raises
    ------
    ValueError
        If ``root`` is a cloud location and no ``filesystem`` is given.
    NotADirectoryError
        If ``features`` in the folder is a file rather than a folder.

    See Also
    --------
    - ``riseup.preprocessing.read_feature_tables``: read one of the feature
      sets.
    - ``riseup.preprocessing.extract_classical_features``: compute one
      participant's features in memory, without writing a feature set.
    - ``riseup.preprocessing.list_splits``: list the splits of the same
      folder.

    Notes
    -----
    A dataset folder that does not exist gives an empty list rather than an
    error, as a folder with no feature set does: check the folder's name when
    you expected feature sets and get none.

    Examples
    --------
    The examples use the study demo, a dataset of 20 invented people
    wearing a wristband that counts steps and, for all but two of them,
    records the heart rate, and the feature sets the windowing command
    computed from it. Make both first, in a terminal:

    ```bash
    python -m riseup.run.demo --data-root riseup-demo-study --kind longitudinal --participants 20
    python -m riseup.run.windowing --data-root riseup-demo-study --signal-column steps,hr_avg --max-gap-days 1 --descriptive-gate observed --hourly-wear-rule steps=flag_or_signal,hr_avg=flag --max-signal-value none --cosinor-transform steps=log1p,hr_avg=raw
    ```

    >>> from riseup.preprocessing import list_feature_sets
    >>> list_feature_sets("riseup-demo-study")
    ['E3600_L7_S1_hr_avg', 'E3600_L7_S1_steps']

    A dataset folder with no feature set gives an empty list:

    >>> list_feature_sets("riseup-demo-longitudinal")
    []
    """
    root = paths.location(root, filesystem)
    directory = canonical.features_dir(root)
    if not paths.exists(directory, filesystem):
        return []
    return sorted(name for name, is_file in paths.list_dir(directory, filesystem) if not is_file)


def read_feature_tables(
    root: StorePath,
    slug: str,
    *,
    tables: list[str] | None = None,
    participant_ids: list[str] | None = None,
    tabular_format: str | None = None,
    filesystem=None,
) -> dict[str, pd.DataFrame]:
    """Read a feature set of a dataset folder into pandas DataFrames.

    A *feature set* is the folder under a dataset folder's ``features/`` that
    holds one signal's features over windows of one length and step (a
    *window* is a span of whole calendar days of one person's recording, and
    a *feature* is one number summarising the signal over it). It holds two
    tables, each with one row per window: the windowed features and the
    window quality checks, as the command ``python -m riseup.run.windowing``
    wrote them, or a raw-sensor command given ``--with-features``. This
    function reads both, or one, with their column types, for every
    participant or for a few.
    ``riseup.preprocessing.extract_classical_features`` computes the same
    rows for one participant without writing them.

    A feature set is named by its folder, and the name says what it holds:
    ``E3600_L7_S1_steps`` holds the features of the column ``steps``,
    computed from epochs of 3600 seconds (an *epoch* is the fixed slice of
    time that one row of the ``epochs`` table summarises, here an hour) over
    windows of 7 days, a new one starting every 1 day. A feature set computed
    for one set of a split only (a *split* assigns each participant a role in
    an analysis; the command's ``--split`` and ``--split-set``) adds the
    split's name and the set's after two underscores, as in
    ``E3600_L7_S7_steps__my_split-pretrain_held_out``: the people the split
    ``my_split`` holds out from pre-training. The
    settings a feature set was made with are in the ``config.json`` in its
    folder. ``riseup.preprocessing.list_feature_sets`` lists the feature sets
    a dataset folder holds.

    Parameters
    ----------
    root : str or pathlib.Path
        The dataset folder: the one holding ``dataset_description.json`` and
        ``features/``. A cloud location such as ``"gs://bucket/study"`` is
        accepted when ``filesystem`` is given.
    slug : str
        The feature set: its folder's name under ``features/``, such as
        ``"E3600_L7_S1_steps"``. A name holding anything but letters,
        digits, ``.``, ``_`` and ``-`` is refused.
    tables : list of str, optional
        The tables to read, from ``"windowed_features"`` (the windowed
        features) and ``"window_qc"`` (the window quality checks). By
        default, both.
    participant_ids : list of str, optional
        Read only these participants' windows, given as a list of their
        identifiers, such as ``["demo-005"]`` for one participant. In a
        feature set a RISE UP command wrote, only the files holding them are
        opened, so one person's windows are quick to read from a large study.
        A participant the feature set does not hold gives no rows and no
        error. By default, every participant.
    tabular_format : str, optional
        The file format of the tables: ``"parquet"``, ``"csv"`` or
        ``"tsv"``. By default, the ``TabularFileFormat`` that the folder's
        ``dataset_description.json`` declares.
    filesystem : pyarrow.fs.FileSystem, optional
        The filesystem holding ``root``, for a folder in cloud storage. By
        default, the local disk. Only parquet tables can be read from a
        remote filesystem.

    Returns
    -------
    dict of str to pandas.DataFrame
        One entry per table read, keyed by its name: ``"windowed_features"``,
        the windowed features (25 columns, among them the circadian and
        descriptive measures), and ``"window_qc"``, the window quality checks
        (the thresholds applied, what was measured and the verdict,
        ``qc_pass``, 23 columns). A window is named in both by
        ``participant_id``, ``window_start`` and ``window_end``, so the two
        join row for row. Every column of the two tables is described on the
        page *Circadian and descriptive features*. Each frame has the column
        types RISE UP declares for its table: ``window_start`` and
        ``window_end`` as ``datetime64[ns]``, identifiers as pandas strings.
        A table holding none of the participants asked for comes back empty,
        with its columns.

    Raises
    ------
    ValueError
        If ``slug`` is not a name a feature set's folder can have; if
        ``tables`` names a table other than the two; if ``root`` is a cloud
        location and no ``filesystem`` is given; if the folder's
        ``dataset_description.json`` is missing or declares no supported
        ``TabularFileFormat`` and ``tabular_format`` is not given, or
        ``tabular_format`` is not a supported format; or if the format is CSV
        or TSV on a remote ``filesystem``.
    TypeError
        If ``participant_ids`` or ``tables`` is one name given as text, such
        as ``"demo-005"``, rather than a list of them. The message shows the
        list to pass.
    FileNotFoundError
        If the feature set holds no file of a table asked for, as when no
        feature set of that name exists.

    Warns
    -----
    RuntimeWarning
        If the feature set is not finished: the command that writes it is
        still running, or stopped part-way. The participants written so far
        are returned.

    See Also
    --------
    - ``riseup.preprocessing.list_feature_sets``: list the feature sets of a
      dataset folder.
    - ``riseup.preprocessing.extract_classical_features``: compute the same
      tables for one participant, in memory.
    - ``riseup.preprocessing.read_canonical_tables``: read the canonical
      tables the features were computed from.
    - ``riseup.preprocessing.read_frozen_split``: read a split, to choose
      whose windows to use.

    Notes
    -----
    A feature set is finished once every batch of participants has been
    written, and its folder then holds the marker ``_COMPLETE``. One read
    before that comes with a warning; run the same command again, without
    ``--overwrite``, to finish it.

    Every file holding a requested participant is read into memory; for a
    large study, ``participant_ids`` and ``tables`` keep the read small.

    Parquet is the format to declare: it keeps every value exactly. A CSV or
    TSV file holds only text, so its columns are read as their declared
    types. Identifiers stay text, so ``"007"`` comes back as ``"007"``.

    Examples
    --------
    The examples use the study demo, a dataset of 20 invented people
    wearing a wristband that counts steps and, for all but two of them,
    records the heart rate, and the feature sets the windowing command
    computed from it. Make both first, in a terminal:

    ```bash
    python -m riseup.run.demo --data-root riseup-demo-study --kind longitudinal --participants 20
    python -m riseup.run.windowing --data-root riseup-demo-study --signal-column steps,hr_avg --max-gap-days 1 --descriptive-gate observed --hourly-wear-rule steps=flag_or_signal,hr_avg=flag --max-signal-value none --cosinor-transform steps=log1p,hr_avg=raw
    ```

    The command wrote one feature set for each signal, named after the
    signal and the windows:

    >>> from riseup.preprocessing import list_feature_sets
    >>> list_feature_sets("riseup-demo-study")
    ['E3600_L7_S1_hr_avg', 'E3600_L7_S1_steps']

    The settings a feature set was made with, from its ``config.json``:

    >>> import json
    >>> from pathlib import Path
    >>> config = json.loads(Path("riseup-demo-study", "features", "E3600_L7_S1_steps", "config.json").read_text())
    >>> {name: config[name] for name in ("signal_column", "length", "step_size", "max_gap_days", "cosinor_transform")}
    {'signal_column': 'steps', 'length': 7, 'step_size': 1, 'max_gap_days': 1, 'cosinor_transform': 'log1p'}

    Both tables of the step counts' feature set, one row per window:

    >>> from riseup.preprocessing import read_feature_tables
    >>> tables = read_feature_tables("riseup-demo-study", "E3600_L7_S1_steps")
    >>> {name: frame.shape for name, frame in tables.items()}
    {'windowed_features': (2420, 25), 'window_qc': (2420, 23)}

    One participant's heart-rate windows, each beside the verdict of its
    quality checks:

    >>> heart = read_feature_tables("riseup-demo-study", "E3600_L7_S1_hr_avg", participant_ids=["demo-005"])
    >>> key = ["participant_id", "window_start", "window_end"]
    >>> windows = heart["windowed_features"].merge(heart["window_qc"][key + ["qc_pass"]], on=key)
    >>> windows[["window_start", "mean", "cosinor_series_acrophase_h", "IS", "qc_pass"]].head(3).round(2)
      window_start   mean  cosinor_series_acrophase_h    IS  qc_pass
    0   2025-01-14  60.95                       16.51  0.82     True
    1   2025-01-15  60.74                       16.74  0.87     True
    2   2025-01-16  60.95                       16.60  0.84     True
    >>> len(windows), int(windows["qc_pass"].sum())
    (132, 125)
    """
    # The index, not the listing, is the authority on what belongs to the store:
    # a configuration directory can hold shards from a superseded, wider plan
    # (rebuild a three-shard store over one shard's worth of participants and
    # shards 1 and 2 are still there), and since overwrite=True also replaces
    # config.json, an orphan's rows may come from other thresholds. A directory
    # with no index is read by listing, as canonical._read_sharded reads a store
    # written before indices existed; write_feature_shard writes the index before
    # any shard, so every store this module produced has one. At cohort scale the
    # read is large: io/tree.store_sizes prices it, or open the directory with
    # pyarrow.dataset and push a filter down.
    canonical.refuse_text_for_list(participant_ids, "participant_ids", of="participant ids")
    canonical.refuse_text_for_list(tables, "tables", of="table names")
    root = paths.location(root, filesystem)
    fmt = canonical.resolve_format(root, tabular_format, filesystem)
    wanted = list(tables) if tables is not None else list(FEATURE_TABLES)

    # One index per CONFIGURATION, not one per table -- the structural difference
    # from `io/canonical.py`, whose index sits inside each table's own directory.
    # Read once and reused across both tables, since both are sharded by it.
    index = _stored_plan(root, slug, fmt, filesystem)
    needed: set[int] | None = None
    if index is not None:
        if participant_ids is not None:
            wanted_ids = {str(p) for p in participant_ids}
            index = index[index["participant_id"].astype(str).isin(wanted_ids)]
        needed = set(index["shard_idx"].astype("int64"))

    shards: dict[str, list[StorePath]] = {}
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
        shards[table] = [
            paths.join(directory, name) for shard_idx, name in present if needed is None or shard_idx in needed
        ]

    # Said before the shards are read, which can take long, and only of a set that has something to read.
    if shards and not is_feature_store_complete(root, slug, tabular_format=fmt, filesystem=filesystem):
        warnings.warn(
            f"the feature set {slug!r} is not finished, so this read may lack participants: the run that computes it "
            "is still going, or it stopped before the end. Run the same command again, without --overwrite, to finish "
            "it.",
            RuntimeWarning, stacklevel=2,
        )

    out: dict[str, pd.DataFrame] = {}
    for table, table_shards in shards.items():
        if not table_shards:
            # The directory holds shards and the plan names none of them. That is
            # a store to inspect, not a file that is missing -- so an empty,
            # correctly typed frame rather than a FileNotFoundError that would
            # read as "nothing was ever written here".
            out[table] = pd.DataFrame(columns=_COLUMNS[table]).astype(_DTYPES[table])
            continue
        frames = [_read_one(path, fmt, filesystem) for path in table_shards]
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

    A csv or tsv file holds no types, and pandas would read a column whose every
    value is written in digits as numbers: ``007`` would come back as ``7``, and a
    session ``01`` beside a missing one as ``1.0``. So every column declared as
    text (:data:`_TEXT_COLUMNS`) is read as text, whatever the file holds.
    """
    if fmt == "parquet":
        if filesystem is None:
            return pd.read_parquet(path)
        import pyarrow.parquet as pq

        return pq.read_table(
            str(paths.fs_path(path, filesystem)), filesystem=filesystem
        ).to_pandas()
    return pd.read_csv(path, sep=canonical.SEPARATORS[fmt], dtype=_TEXT_COLUMNS)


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
    recorded, and of it only :data:`RESUME_KEYS` are compared, by a run that
    would add to the set (:func:`resume_differences`).

    ``circadian_definitions`` is not a parameter: it is the version of the
    formulas this code computes (``windowing/features/circadian.CIRCADIAN_DEFINITIONS``).
    Nor is ``riseup_version`` (:data:`VERSION_KEY`): the version of RISE UP
    computing the set, recorded and never compared or hashed. Both are written
    last so nothing in ``extra`` can claim another.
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
        VERSION_KEY: __version__,
    }
