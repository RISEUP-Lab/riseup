"""Compute features from a dataset folder's epochs, in windows of whole days.

Slides a window along each participant's recorded days and summarises one
signal in each window: its average level, its daily rhythm, and quality checks
that say whether the window holds enough data. The results are a feature set,
a folder under features/ named for the epoch length, the window and the
signal, such as E3600_L7_S1_steps.

Six settings have no default, because each changes what the features mean and
the right value depends on the study: --signal-column, --max-gap-days,
--descriptive-gate, --hourly-wear-rule, --max-signal-value and
--cosinor-transform. A stopped run resumes when the same command is run again,
without --overwrite.

examples:
  # The plan for hourly steps, in windows of 7 days; computes nothing.
  python -m riseup.run.windowing --data-root my-study --signal-column steps --max-gap-days 1 --descriptive-gate observed --hourly-wear-rule flag_or_signal --max-signal-value none --cosinor-transform log1p --dry-run

  # Steps and pulse rate, each into its own feature set.
  python -m riseup.run.windowing --data-root my-study --signal-column steps,hr_avg --max-gap-days 1 --descriptive-gate observed --hourly-wear-rule steps=flag_or_signal,hr_avg=flag --max-signal-value none --cosinor-transform steps=log1p,hr_avg=raw
"""

# For developers (the docstring above is the command's --help description, shown as written):
#
# Sweep a dataset folder's canonical tables into the derived windowed-feature tables.
#
# The cross-cohort runner for the classical path: canonical ``epochs`` in,
# ``features/<config>/`` out. It is the counterpart of ``riseup.run.axivity`` and
# ``riseup.run.e4``, which *produce* the tables and can sweep them as an afterthought
# (``--with-features``); this one starts from tables that already exist and so
# runs against any of them -- tables an adapter built, tables a user brought, or a
# dataset folder in a bucket -- without knowing anything about the device that made them.
#
# Why it is batched
# -----------------
# Holding a whole cohort in memory is impossible at a large cohort's scale, so
# this works the way the raw-sensor runners do (``io/batch_run.py``):
# participants are processed ``--batch-size`` at a time, each batch is read,
# swept, written as a shard and **dropped** before the next begins, and a killed
# run resumes at the batch it died on rather than restarting. At cohort scale that
# distinction is the difference between losing minutes and losing a day.
#
# Only the shards holding a batch's participants are opened
# (``read_canonical_tables(participant_ids=...)``), so **aligning
# ``--batch-size`` with the tables' own ``persons_per_shard`` makes each batch
# one shard read**. A mismatched batch size still works; it just reads some
# shards more than once.
#
# A resumed run keeps the batches its feature set was started with. A batch
# already written is recognised by its number, so a run whose plan puts other
# people in a batch (another ``--batch-size``, other participants) is refused,
# with what differs, before anything is read
# (``io/features.pending_feature_shards``).
#
# The cohort is enumerated from the tables' **shard index** -- one small file,
# no epoch row read -- or, for tables saved as one file, from that file's
# ``participant_id`` column alone. Reading ``daily`` for the same list would cost
# hundreds of MiB on a large cohort to answer a question the index answers in
# kilobytes.
#
# What it does not do
# -------------------
# It does not build the canonical tables, and it does not decide what a window
# means. It computes features over a window; it does not take window
# boundaries from a label file.
#
# Several configurations, one read
# --------------------------------
# ``signal_column``, ``length`` and ``step_size`` are part of a feature set's identity
# (``features/E3600_L7_S1_steps`` beside ``features/E3600_L7_S1_hr_avg``), so each
# configuration is its own directory, with its own ``config.json``, shard index,
# resumption and ``_COMPLETE`` marker. A run may still write several: the
# signal and window flags take comma lists, every signal is swept at every
# window (``steps,hr_avg`` at ``1,7`` is four feature sets), and the three settings
# that depend on the signal (``--cosinor-transform``, ``--hourly-wear-rule``,
# ``--max-signal-value``) take one value for all or one per signal
# (``steps=log1p,hr_avg=raw``). Each shard is read **once**, for the columns
# every configuration still due on it needs, and swept under each in turn, so
# four feature sets cost about one read rather than four. ``epoch_length_s`` is part
# of the identity too: sweeping the same dataset folder at 60 s and at 3600 s gives
# ``features/E60_...`` beside ``features/E3600_...`` -- but that is two runs,
# because it chooses which table is read.
#
# One set of a frozen split
# -------------------------
# ``--split my_split --split-set pretrain_held_out`` sweeps only that set's participants
# (``riseup.preprocessing.outcomes.split_files.read_frozen_split``, which checks
# the file against its freeze record; the runner reads the split, and the
# windowing modules are handed its participants, never the split). The population is in each feature set's path,
# ``features/E3600_L7_S7_steps__my_split-pretrain_held_out/``, so a later whole-cohort feature set sits
# beside it, and its identity (the split's ``assignment_hash``) in
# ``config.json``, checked on a resume. Such a run plans **one batch per shard of
# the canonical tables** that holds a member, numbered as that shard: a shard is
# read whole (for the needed columns) and filtered after, and ``pretrain_held_out`` is spread
# over many shards, so the read is priced by the shards it touches --
# exactly, from the parquet footers (``canonical.column_bytes``) -- never by the
# set's share of the cohort.
#
# An unfinished build
# -------------------
# A sweep reads the epochs table as the last build left it, so a build that
# stopped with that table **half-rebuilt** (``canonical.epochs_await_build``) is
# refused before any row is read, the dry run included: exit 1, saying to finish
# the build first. One still **running** exits 4, as a run in progress. A whole
# table is swept although its build never recorded itself as finished (a build
# may leave its record open after writing every table), that build recorded as
# unfinished (``features.UNFINISHED_BUILD_KEY``), and so are tables with no build
# record, their build unknown. The build is read again once the sweep holds the
# dataset's run marker, and that reading is the one recorded.
#
# Resuming a part-written feature set that recorded **another** build is
# refused, finished or not: recompute it with ``--overwrite``. One whose build is
# unknown is resumed, since it cannot be told apart from the current one.
#
# An ``--epoch-length-s`` the folder holds no epochs table at
# (``canonical.available_epoch_lengths``) is a bad option: exit 2, in one line
# naming the lengths it does hold, before the settings are printed. Where the
# last build is unfinished that build may still write the length, so the
# unfinished build's refusal above answers it instead. A ``--signal-column``
# that is not a column of the epochs table is refused alike (the command reads
# the canonical tables alone), and so is one that holds no numbers (``source``,
# ``timestamp``, ``wear_flag``), by the sweep's own settings check
# (``classical.check_sweep_settings``).
#
# Other settings than the feature set's
# -------------------------------------
# Two runs that differ only in a setting the name does not hold (the gap, the
# gate, a quality threshold, the time zone, ...) name the same feature set. One
# set never holds windows computed under two settings, so a run whose settings
# differ from those an existing set records in ``config.json``, complete or not, is refused
# with a line for each that differs (exit 1), before anything is priced or read,
# the dry run included (``io/features.resume_differences``). ``--overwrite``
# computes the set again.
#
# The OVERWRITE guard
# -------------------
# A **complete** feature set with the same settings is refused unless
# ``--overwrite`` is passed, checked before anything is read. When every feature set the
# command names is complete there is nothing to do, and the run exits 3
# (``_entry.EXIT_ALREADY_COMPLETE``, as every runner); when only some are, it is
# refused (exit 1), since one command writes every feature set it names or none: drop
# the complete ones from it. A *partial* one is
# resumed, which is the point of the shards.

from __future__ import annotations

import argparse
import dataclasses
import math
import pathlib
import sys
import warnings
from zoneinfo import ZoneInfoNotFoundError

import pandas as pd
from tqdm.auto import tqdm

from riseup.preprocessing.io import run_marker
from riseup.run import _entry
from riseup.preprocessing import extract_classical_features, schema  # noqa: E402
from riseup.preprocessing.io import budget, canonical, features, paths, workbench  # noqa: E402
from riseup.preprocessing.tables import epochs as epoch_table  # noqa: E402
from riseup.preprocessing.windowing.features.circadian.cosinor import TRANSFORMS  # noqa: E402
from riseup.preprocessing.windowing.classical import (  # noqa: E402
    COUNT_LIKE_SIGNALS,
    DEFAULT_MIN_POPULATED_PROFILE_BINS,
    DEFAULT_MIN_VALID_DAYS_PER_WINDOW,
    DEFAULT_MIN_VALID_HOURS_PER_DAY,
    DEFAULT_MIN_WEAR_FRACTION_PER_HOUR,
    DESCRIPTIVE_GATES,
    HOURLY_WEAR_RULES,
    check_sweep_settings,
)

# The root resolver and the cohort listing both live in the package:
# `workbench.resolve_data_root` is the one Workbench-aware resolver, and
# `canonical.cohort_participants` the one definition of who a store holds --
# it opens no shard on a sharded store and
# one column on a single-file one, which is what lets the byte statement below
# come BEFORE any read.
resolve = workbench.resolve_data_root

#: The epoch columns a sweep reads besides its signal columns: the key, the
#: provenance ``sweep_windows`` carries onto every row (``session_id``,
#: ``epoch_length_s``, ``source``) and ``wear_flag``. Nothing else is read, so a
#: shard read moves these and the swept signals only (``canonical.column_bytes``
#: prices exactly that). A test sweeps a store with and without the projection
#: and requires identical tables, so a sweep that starts reading another column
#: fails there rather than silently computing on a missing one.
SWEEP_EPOCH_COLUMNS: tuple[str, ...] = (
    "participant_id", "session_id", "timestamp", "epoch_length_s", "source", "wear_flag",
)

#: Separates the items of a list-valued flag (``--signal-column steps,hr_avg``).
LIST_SEPARATOR: str = ","

#: Separates a signal from its value in a per-signal flag (``steps=log1p``).
SIGNAL_VALUE_SEPARATOR: str = "="

#: ``--batch-size`` when the run sweeps the whole store and none is given.
DEFAULT_BATCH_SIZE: int = 25


#: The recorded settings no option of this command sets: a feature set that differs in one can only be computed again.
NO_OPTION_SETS: frozenset[str] = frozenset({"circadian_definitions", "deployment_regime"})


def setting_names() -> dict[str, str]:
    """The option that sets each key of a feature set's ``config.json``, as a refusal names it to whoever typed the
    command (``features.other_settings_words``). A key no option sets is absent, and that function words it."""
    options = _entry.option_names(build_parser())
    names = {key: options[key] for key in (*features.CONFIG_KEYS, *features.RESUME_KEYS) if key in options}
    names |= {"length": options["window_length"], "step_size": options["window_step_size"]}
    names["respect_sessions"] = f"windows kept inside sessions ({options['no_respect_sessions']} turns it off)"
    return names


@dataclasses.dataclass(frozen=True)
class Configuration:
    """One feature store a run writes: what is swept, over which windows, under which rules.

    The run's shared settings (gap budget, descriptive gate, QC thresholds) are
    not here: one command applies them to every configuration it writes.
    """

    signal_column: str
    length: int
    step_size: int
    cosinor_transform: str
    hourly_wear_rule: str
    max_signal_value: float | None
    slug: str

    def own_settings(self) -> dict:
        """The settings that differ between this run's configurations."""
        return {
            "cosinor_transform": self.cosinor_transform,
            "hourly_wear_rule": self.hourly_wear_rule,
            "max_signal_value": self.max_signal_value,
        }


def _split_list(text: str, flag: str) -> list[str]:
    items = [item.strip() for item in str(text).split(LIST_SEPARATOR)]
    if not items or any(not item for item in items):
        raise ValueError(f"{flag} {text!r}: an empty item in the list")
    return items


def _day_list(text: str) -> int | list[int]:
    """``--window-length``/``--window-step-size``: whole days, one or a comma list.

    One value parses to an ``int``, as the flag did before it took lists, so a
    caller that reads ``args.window_length`` of a one-store command (the
    dashboard) is unchanged; several parse to a list.
    """
    try:
        values = [int(item) for item in _split_list(text, "days")]
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected whole days, one or a comma-separated list, got {text!r}"
        ) from None
    if any(v < 1 for v in values):
        raise argparse.ArgumentTypeError(f"days must be >= 1, got {text!r}")
    return values[0] if len(values) == 1 else values


def _as_list(value) -> list:
    return list(value) if isinstance(value, (list, tuple)) else [value]


def per_signal(text: str, signals: list[str], flag: str, parse) -> dict[str, object]:
    """One value per swept signal, from a flag's text.

    ``"log1p"`` gives every signal that value; ``"steps=log1p,hr_avg=raw"``
    names each signal's own, and must name every swept signal exactly once and
    no other. ``parse`` turns one value's text into the value, raising
    ``ValueError`` (or ``argparse.ArgumentTypeError``) on a bad one.

    Raises
    ------
    ValueError
        A signal named twice, a swept signal not named, a signal named that is
        not swept, a mix of the two forms, or a value ``parse`` refuses.
    """
    items = _split_list(text, flag)
    named = [item for item in items if SIGNAL_VALUE_SEPARATOR in item]
    try:
        if not named:
            if len(items) != 1:
                raise ValueError(
                    f"{flag} {text!r}: several values need their signals named "
                    f"(e.g. {signals[0]}{SIGNAL_VALUE_SEPARATOR}<value>)"
                )
            value = parse(items[0])
            return {signal: value for signal in signals}
        if len(named) != len(items):
            raise ValueError(f"{flag} {text!r}: name the signal of every value, or of none")
        out: dict[str, object] = {}
        for item in items:
            signal, _, raw = item.partition(SIGNAL_VALUE_SEPARATOR)
            signal = signal.strip()
            if signal in out:
                raise ValueError(f"{flag} {text!r}: {signal!r} is named twice")
            out[signal] = parse(raw.strip())
    except argparse.ArgumentTypeError as error:
        raise ValueError(f"{flag}: {error}") from None
    unknown = sorted(set(out) - set(signals))
    if unknown:
        raise ValueError(f"{flag} {text!r} names {unknown}, which this run does not sweep "
                         f"(--signal-column {LIST_SEPARATOR.join(signals)})")
    missing = [s for s in signals if s not in out]
    if missing:
        raise ValueError(f"{flag} {text!r} gives no value for {missing}")
    return out


def _choice(allowed, flag: str):
    def parse(value: str) -> str:
        if value not in allowed:
            raise ValueError(f"{flag}: {value!r} is not one of {list(allowed)}")
        return value

    return parse


def configurations(args: argparse.Namespace, *, population: str | None = None) -> list[Configuration]:
    """The feature stores ``args`` asks for: every signal at every window, each with its own settings.

    Each is refused here, before anything is read, by the same function
    ``sweep_windows`` would refuse it with for every participant
    (``classical.check_sweep_settings``: a window length or step out of range, a
    negative gap budget, QC thresholds out of range, an unknown timezone, a
    non-aggregable signal, ``flag_or_signal`` on a continuous one, a cosinor
    transform the column's unit does not admit), so a dry run never says "would
    write" for a store whose every participant would fail.

    Raises
    ------
    ValueError
        For any refusal; the message is the one to print.
    """
    signals = _split_list(args.signal_column, "--signal-column")
    if len(set(signals)) != len(signals):
        raise ValueError(f"--signal-column {args.signal_column!r} names a signal twice")
    # The command reads the canonical tables alone, and every epochs table holds every canonical column, so a name
    # outside them (a misspelling) is no column of the folder's: refused before anything is read or printed.
    for signal in signals:
        if signal not in schema.EPOCH_COLUMNS:
            raise ValueError(f"--signal-column {signal}: not a column of the epochs table, whose columns are "
                             f"{', '.join(schema.EPOCH_COLUMNS)}")
    lengths = _as_list(args.window_length)
    steps = _as_list(args.window_step_size)
    if len(steps) == 1:
        steps = steps * len(lengths)
    if len(steps) != len(lengths):
        raise ValueError(
            f"--window-step-size gives {len(steps)} steps for {len(lengths)} window lengths: give "
            "one step for every length (paired in order), or a single step for all of them"
        )
    windows = list(zip(lengths, steps))
    if len(set(windows)) != len(windows):
        raise ValueError("the same window length and step is asked for twice")

    transforms = per_signal(args.cosinor_transform, signals, "--cosinor-transform",
                            _choice(TRANSFORMS, "--cosinor-transform"))
    rules = per_signal(args.hourly_wear_rule, signals, "--hourly-wear-rule",
                       _choice(HOURLY_WEAR_RULES, "--hourly-wear-rule"))
    ceilings = (
        per_signal(args.max_signal_value, signals, "--max-signal-value", _max_signal_value)
        if isinstance(args.max_signal_value, str)
        else {signal: args.max_signal_value for signal in signals}
    )

    for signal in signals:
        for length, step in windows:
            try:
                check_sweep_settings(
                    length=int(length), step_size=int(step), signal_column=signal,
                    max_gap_days=args.max_gap_days, descriptive_gate=args.descriptive_gate,
                    hourly_wear_rule=rules[signal], max_signal_value=ceilings[signal],
                    min_valid_days_per_window=args.min_valid_days_per_window,
                    min_populated_profile_bins=args.min_populated_profile_bins,
                    timezone=args.timezone, cosinor_transform=transforms[signal],
                )
            except (ValueError, ZoneInfoNotFoundError) as error:
                # An unknown --timezone is a KeyError, whose str() would quote its message.
                what = error.args[0] if isinstance(error, ZoneInfoNotFoundError) and error.args else str(error)
                raise ValueError(f"--signal-column {signal} at --window-length {length} --window-step-size "
                                 f"{step}: {what}") from error

    return [
        Configuration(
            signal_column=signal,
            length=int(length),
            step_size=int(step),
            cosinor_transform=transforms[signal],
            hourly_wear_rule=rules[signal],
            max_signal_value=ceilings[signal],
            slug=features.config_slug(
                epoch_length_s=args.epoch_length_s, length=int(length), step_size=int(step),
                signal_column=signal, population=population,
            ),
        )
        for signal in signals
        for length, step in windows
    ]


def feature_slugs(args: argparse.Namespace) -> list[str]:
    """The ``features/<slug>/`` directories a command writes, in order, without reading anything.

    For a caller holding a parsed command line (the dashboard, following a
    run's progress), so it names the stores the runner itself would name --
    the population included -- rather than rebuilding a slug from some flags.

    Raises
    ------
    ValueError
        If the command would be refused at its arguments.
    """
    population = None
    if args.split is not None and args.split_set is not None:
        population = features.population_slug(args.split, args.split_set)
    return [c.slug for c in configurations(args, population=population)]


def cohort(root, *, epoch_length_s: int, filesystem=None) -> list[str]:
    """Every participant the epochs table holds, ascending. Reads no epoch row."""
    index = canonical.cohort_participants(
        root, "epochs", epoch_length_s=epoch_length_s, filesystem=filesystem
    )
    return sorted(str(p) for p in index["participant_id"])


def read_batch(
    root,
    participant_ids: list[str],
    *,
    epoch_length_s: int,
    signal_columns: list[str],
    filesystem=None,
) -> pd.DataFrame:
    """One batch's epoch rows, in :data:`SWEEP_EPOCH_COLUMNS` and the swept signals only.

    Only the shards holding a batch's participants are opened, and each (or a
    single-file store's one file) is filtered to the batch as it is read, for
    those columns only -- which is why a population run plans one batch per
    shard and prices the shards it touches.
    """
    columns = list(dict.fromkeys([*SWEEP_EPOCH_COLUMNS, *signal_columns]))
    return canonical.read_canonical_tables(
        root,
        tables=["epochs"],
        epoch_length_s=epoch_length_s,
        participant_ids=participant_ids,
        filesystem=filesystem,
        progress=False,
        columns=columns,
    )["epochs"]


def sweep_batch(
    epochs: pd.DataFrame,
    configs: list[Configuration],
    *,
    timezone: str | None,
    thresholds: dict,
) -> dict[str, tuple[dict[str, pd.DataFrame], list[str]]]:
    """Sweep every participant of one batch under every configuration given.

    Returns
    -------
    dict
        ``slug -> ({table: frame}, failures)``. A participant whose sweep raised
        is **named in that configuration's ``failures`` and skipped**, never
        silently dropped: at cohort scale one bad recording must not cost the
        run, but a quietly missing participant is indistinguishable from one
        who had no windows.
    """
    frames: dict[str, tuple[list, list, list]] = {c.slug: ([], [], []) for c in configs}
    # Nested under the batch bar, so it never outlives its batch
    # (every per-person loop carries tqdm).
    for participant_id, group in tqdm(
        epochs.groupby("participant_id", sort=True), desc="participants", leave=False
    ):
        group = group.reset_index(drop=True)
        for config in configs:
            feature_frames, qc_frames, failures = frames[config.slug]
            try:
                result = extract_classical_features(
                    group,
                    signal_column=config.signal_column,
                    length=config.length,
                    step_size=config.step_size,
                    nightly=None,  # intervals are canonical and already built
                    timezone=timezone,
                    **thresholds,
                    **config.own_settings(),
                )
            except Exception as error:  # noqa: BLE001 -- reported, never swallowed
                failures.append(f"{participant_id}: {type(error).__name__}: {error}")
                continue
            feature_frames.append(result["features"])
            qc_frames.append(result["qc"])

    return {
        slug: (
            {
                "windowed_features": _concat(feature_frames, schema.WINDOWED_FEATURE_COLUMNS,
                                             schema.WINDOWED_FEATURE_DTYPES),
                "window_qc": _concat(qc_frames, schema.WINDOW_QC_COLUMNS, schema.WINDOW_QC_DTYPES),
            },
            failures,
        )
        for slug, (feature_frames, qc_frames, failures) in frames.items()
    }


def _concat(frames: list[pd.DataFrame], columns: list[str], dtypes: dict) -> pd.DataFrame:
    """One batch's frames, or the declared empty table when there are none.

    A batch whose every participant was too short to yield a window still has
    to be written: a shard the plan names but that has no file leaves the
    store pending for ever and ``finalize_feature_store`` never blesses it.
    The same reasoning ``run_e4.batch_frame`` records. A batch in which a
    participant's sweep *raised* never reaches this: ``run`` writes no shard
    for it, so the store stays pending.
    """
    if not frames:
        return pd.DataFrame(columns=columns).astype(dtypes)
    return pd.concat(frames, ignore_index=True).astype(dtypes)


def population_plan(index: pd.DataFrame, members: list[str]) -> pd.DataFrame:
    """The plan of a population run: its members, each in **the store's own shard**.

    One batch per canonical shard that holds a member, numbered as that shard,
    so every shard is read once whatever the population's share of it. Planned
    by ``plan_shards`` instead, a set spread over every shard (as
    ``pretrain_held_out`` usually is) would read each shard once per batch it fell into.
    """
    wanted = set(members)
    plan = index.loc[index["participant_id"].astype(str).isin(wanted),
                     ["participant_id", "shard_idx"]]
    return plan.astype({"participant_id": schema.ID_DTYPE, "shard_idx": "int64"}).sort_values(
        "participant_id").reset_index(drop=True)


def _unfinished_build_refusal(
    last: canonical.LastBuild, root: paths.StorePath, epoch_length_s: int, filesystem=None,
) -> tuple[int, str]:
    """The exit code and words refusing a sweep that has to wait for the tables' last build
    (``canonical.epochs_await_build``): 1 for one that stopped, with the step that finishes it; a run in progress
    (``_entry.EXIT_RUN_IN_PROGRESS``) for one still running, as the run marker would refuse the sweep anyway.
    """
    record = last.record or {}
    started = (f"started {last.started_utc or 'at an unrecorded time'}: "
               f"`{record.get('command') or '?'}`")
    if last.state == canonical.BUILD_RUNNING:
        running = run_marker.RunInProgress(last.marker or {}, last.marker_state, run_marker.marker_path(root))
        return _entry.EXIT_RUN_IN_PROGRESS, (
            f"the last build of the canonical tables ({started}) has not finished, and a run is writing this "
            f"dataset now: sweep once it ends.\n       {running}")
    finish = "finish the build first, by running it again without --overwrite: it continues where it stopped."
    state = canonical.canonical_table_state(root, "epochs", epoch_length_s=epoch_length_s, filesystem=filesystem)
    if state != canonical.STATE_ABSENT:
        left = (f"and left the {epoch_length_s} s epochs table unfinished: a sweep would read part of the cohort, or "
                "an earlier build's tables.")
    else:
        others = canonical.available_epoch_lengths(root, filesystem=filesystem)
        left = f"and no {epoch_length_s} s epochs table is there to sweep"
        if others:
            left += f" (only an unfinished one at {', '.join(f'{e} s' for e in others)})"
            finish += (f" If that build writes no {epoch_length_s} s epochs, sweep at a resolution it does write.")
        left += "."
    return 1, f"the last build of the canonical tables ({started}) did not finish, {left}\n       {finish}"


def _rebuilt_while_planning(planned: canonical.LastBuild, now: canonical.LastBuild) -> str:
    """The words refusing a sweep whose tables another run rebuilt between its planning and its run marker."""
    return (f"the canonical tables were rebuilt while this sweep was being planned (build "
            f"{planned.build_id or 'unknown'}, now {now.build_id or 'unknown'}), so it was planned for tables that are "
            "no longer there. Nothing was written: run the same command again.")


def _error(message: str, code: int = 2) -> int:
    print(f"error: {message}", file=sys.stderr)
    return code


def run(args: argparse.Namespace) -> int:
    """Drive the whole run. Returns a process exit code."""
    if args.batch_size is not None and args.batch_size < 1:
        print(f"--batch-size must be >= 1, got {args.batch_size}", file=sys.stderr)
        return 2
    if (args.split is None) != (args.split_set is None):
        return _error("--split and --split-set go together: a population is one set of one split")
    by_population = args.split is not None
    if by_population and args.batch_size is not None:
        return _error(
            "--batch-size is refused with --split: a population run plans one batch per shard of\n"
            "       the canonical tables, so that each shard is read once however its members are spread."
        )
    if args.shards is not None and args.overwrite:
        return _error(
            "--overwrite is refused with --shards: a rebuild deletes the whole feature set first, so it\n"
            "       would delete the shards the other chunks wrote. Rebuild with one --overwrite\n"
            "       run, or delete the feature set and sweep it again in chunks."
        )
    population = None
    if by_population:
        try:
            population = features.population_slug(args.split, args.split_set)
        except ValueError as error:
            return _error(str(error))
    # The same refusals `sweep_windows` makes, made here so they cost a second
    # rather than surfacing from inside the first batch.
    try:
        configs = configurations(args, population=population)
    except ValueError as error:
        return _error(str(error))

    root, filesystem = resolve(args.data_root)
    missing = _entry.refuse_missing_folder(root, filesystem)
    if missing is not None:
        return missing
    # A folder with no dataset_description.json, or one declaring no format the tables can be read in, is refused
    # before the settings are printed, in the words and with the exit code riseup.run.split gives it.
    try:
        canonical.dataset_tabular_format(root, filesystem=filesystem)
    except ValueError as error:
        print(f"REFUSED: {error}", file=sys.stderr)
        return 2
    # The tables' last build, before any read: over a half-rebuilt epochs table a sweep would read only the
    # participants rebuilt so far, or an earlier build's (refused below, after the settings, in its own words).
    last = canonical.last_build(root, filesystem=filesystem)
    awaits_build = canonical.epochs_await_build(root, last, epoch_length_s=args.epoch_length_s, filesystem=filesystem)
    # An epoch length the folder holds no epochs table for is a bad option, refused in one line before the settings
    # are printed; where a build is unfinished, that build may still write it, and its refusal below says so.
    if not awaits_build:
        held = canonical.available_epoch_lengths(root, filesystem=filesystem)
        if args.epoch_length_s not in held:
            return _error(_entry.option_refusal(
                "--epoch-length-s", f"the dataset folder {root} holds no epochs table at {args.epoch_length_s} s; "
                + (f"its epochs tables are at {', '.join(f'{n} s' for n in held)}" if held
                   else "it holds no epochs table"),
                name="epoch_length_s", value=args.epoch_length_s), _entry.EXIT_BAD_OPTIONS)
    respect_sessions = not args.no_respect_sessions
    regime = canonical.dataset_deployment_regime(root, filesystem=filesystem)

    def counted(n: int) -> str:
        return f"{n:,}"

    print(f"dataset folder   : {root}")
    for i, config in enumerate(configs):
        print(f"{'configuration' if i == 0 else '':<17}: {config.slug}")
    print(f"max_gap_days     : {args.max_gap_days}"
          f"   (respect_sessions={respect_sessions})")
    print(f"deployment regime: {regime or 'undeclared'}")

    # Refused here rather than deep in the segmentation layer, for the same
    # reason the OVERWRITE guard below sits where it does: an incoherent run
    # must fail in a second, not after an hour of sweeping. `find_coverage_blocks`
    # refuses it too -- this is the friendly half of the same guard.
    if regime == "episodic" and not respect_sessions:
        print(
            f"\nerror: {root} declares DeploymentRegime 'episodic', so "
            "--no-respect-sessions\n"
            "       is incoherent: it asks for a window spanning two deployments, and\n"
            "       between them the device was at the study centre rather than on the\n"
            "       participant. That hole is a fact about the study calendar, not about\n"
            "       the person, so no --max-gap-days makes bridging it meaningful.\n"
            "       Drop the flag, or correct DeploymentRegime in "
            "dataset_description.json.",
            file=sys.stderr,
        )
        return 2

    # Refused here, the tables' last build read above: a dry run is refused alike, since what it
    # would price is not what the finished build will hold.
    if awaits_build:
        code, message = _unfinished_build_refusal(last, root, args.epoch_length_s, filesystem)
        print(f"\nerror: {message}", file=sys.stderr)
        return code

    thresholds = {
        "max_gap_days": args.max_gap_days,
        "respect_sessions": respect_sessions,
        # Rides in `thresholds` because it is spread into BOTH
        # `extract_classical_features` (where it guards the segmentation) and
        # `store_config` (where it is provenance). It is deliberately NOT in
        # `features.CONFIG_KEYS`, which an application's id hashes; a resume
        # compares it all the same (`features.RESUME_KEYS`).
        "deployment_regime": regime,
        "descriptive_gate": args.descriptive_gate,
        "min_wear_fraction_per_hour": args.min_wear_fraction_per_hour,
        "min_valid_hours_per_day": args.min_valid_hours_per_day,
        "min_valid_days_per_window": args.min_valid_days_per_window,
        "min_populated_profile_bins": args.min_populated_profile_bins,
    }

    def wanted_config(config: Configuration, **extra) -> dict:
        """One feature set's ``config.json`` as this run would write it; ``extra`` is its provenance."""
        return features.store_config(
            epoch_length_s=args.epoch_length_s,
            length=config.length,
            step_size=config.step_size,
            signal_column=config.signal_column,
            timezone=args.timezone,
            **extra,
            **thresholds,
            **config.own_settings(),
        )

    # Settings other than a stored feature set's, before the guard below and before anything is priced or read, a dry
    # run included: a complete set is then never called complete to someone who asked for another, and an unfinished
    # one is refused here rather than at the first batch's write (features._sync_config, which compares again).
    if not args.overwrite:
        refusals, resettable = [], True
        for config in configs:
            stored = features.read_config(root, config.slug, filesystem=filesystem)
            differences = {} if stored is None else features.resume_differences(stored, wanted_config(config))
            if differences:
                refusals.append(features.other_settings_words(
                    features.config_dir(root, config.slug), differences, names=setting_names()))
                resettable &= not set(differences) & NO_OPTION_SETS
        if refusals:
            return _error("\n".join(refusals) + "\nNothing was computed. "
                          + ("Give the command the settings the feature set was started with, or pass --overwrite "
                             "to compute it again with these." if resettable else
                             "No option sets every one of these: pass --overwrite to compute it again."), 1)

    # The OVERWRITE guard, before any read: a run that would be refused must
    # not first spend an hour computing what it cannot write. A dry run is
    # exempt -- it writes nothing, so there is nothing to refuse: it prices the
    # run, and its report says whether each store is complete. Any complete
    # store among several refuses the run: one command either writes every
    # store it names or none of them. Every named store complete is nothing to
    # do (exit 3, as every runner); only some complete is a refusal (1), since
    # the command still names stores to write.
    complete = {c.slug: features.is_feature_store_complete(root, c.slug, filesystem=filesystem)
                for c in configs}
    done = [slug for slug, is_done in complete.items() if is_done]
    if done and not args.overwrite and not args.dry_run:
        print(
            "\nerror: "
            + "\n       ".join(f"{features.config_dir(root, slug)} is already complete." for slug in done)
            + "\n       Pass --overwrite to rebuild, or drop the configuration from the command.",
            file=sys.stderr,
        )
        return _entry.EXIT_ALREADY_COMPLETE if len(done) == len(configs) else 1

    index = canonical.cohort_participants(
        root, "epochs", epoch_length_s=args.epoch_length_s, filesystem=filesystem
    )
    everyone = sorted(str(p) for p in index["participant_id"])
    split_record = None
    if by_population:
        # Read here, by the runner: the windowing modules are handed the participants and
        # never read a split.
        from riseup.preprocessing.outcomes import split_files

        try:
            frozen = split_files.read_frozen_split(root, args.split, filesystem=filesystem,
                                                   byte_budget=budget.budget_from_args(args),
                                                   force_full_read=args.force_full_read)
            parts = split_files.parts_for_store(frozen, everyone)
        except (FileNotFoundError, ValueError) as error:
            return _error(str(error))
        if args.split_set not in parts:
            return _error(f"split {args.split!r} has no set {args.split_set!r}; "
                          f"it holds {sorted(parts)}")
        members = parts[args.split_set]
        people = members[: args.limit] if args.limit else members
        plan = population_plan(index, people)
        split_record = {
            "split": args.split,
            "set": args.split_set,
            "assignment_hash": frozen.assignment_hash,
            "fold_assignment_hash": frozen.fold_assignment_hash,
        }
        print(f"population       : {args.split_set} of split {args.split} "
              f"(assignment {frozen.assignment_hash})")
    else:
        people = everyone[: args.limit] if args.limit else everyone
        plan = canonical.plan_shards(
            people, persons_per_shard=args.batch_size or DEFAULT_BATCH_SIZE
        )
    if not people:
        print("no participants to sweep", file=sys.stderr)
        return 1
    # Which build of the canonical tables this sweep reads. Recorded on the
    # feature store (never compared as a threshold: CONFIG_KEYS is about the
    # analysis), and checked on a resume: shards computed from two different
    # builds of the tables must not be blended into one store. A store or a
    # record from before build records existed is "unknown", never a mismatch.
    # The id itself is filled in under the run marker, from the reading made there.
    # The population is the same kind of fact and is checked the same way: a
    # split re-frozen under the same name may hold other people.
    store_configs: dict[str, dict] = {}
    for config in configs:
        extra = {} if split_record is None else {"population": split_record}
        store_configs[config.slug] = wanted_config(config, canonical_build_id=None, **extra)
        stored = None if args.overwrite else features.read_config(root, config.slug, filesystem=filesystem)
        stored_build = features.build_read(stored or {})
        # Against the last build's own id, finished or not: a build that never recorded itself
        # as finished has no complete id, which would let any earlier build's set resume.
        if canonical.is_other_build(stored_build, last.build_id):
            print(
                f"\nerror: {features.config_dir(root, config.slug)} was computed from an earlier build of "
                f"the canonical tables ({stored_build}), and another build has been started since "
                f"({last.build_id}). Resuming would mix windows from both builds.\n"
                "Pass --overwrite to this command to recompute this feature set from the current tables: it "
                "replaces the features only.",
                file=sys.stderr,
            )
            return 1
        stored_population = (stored or {}).get("population")
        if stored_population and split_record and (
            stored_population.get("assignment_hash") != split_record["assignment_hash"]
        ):
            print(
                f"\nerror: {features.config_dir(root, config.slug)} was swept over split "
                f"{args.split!r} as it was frozen then (assignment "
                f"{stored_population.get('assignment_hash')}), and the split now holds assignment "
                f"{split_record['assignment_hash']}. Resuming would mix two populations.\n"
                "Pass --overwrite to recompute this feature set over the current split.",
                file=sys.stderr,
            )
            return 1

    n_batches = int(plan["shard_idx"].nunique())
    planned = set(int(i) for i in plan["shard_idx"].unique())
    # What each feature set still needs. One started with other batches (another
    # batch size, other participants) is refused here, before anything is priced
    # or read. A complete one gets this far only on a dry run, and needs nothing.
    pending: dict[str, set[int]] = {}
    for config in configs:
        if args.overwrite:
            pending[config.slug] = set(planned)
        elif complete[config.slug]:
            pending[config.slug] = set()
        else:
            try:
                pending[config.slug] = features.pending_feature_shards(root, config.slug, plan, filesystem=filesystem)
            except ValueError as error:
                return _error(str(error), 1)
    to_sweep = set().union(*pending.values())
    # `--shards` restricts what THIS run sweeps, never what the store is: the plan
    # stays whole, so `finalize_feature_store` blesses a store only once every
    # planned shard exists, whichever run wrote it. A cohort-scale sweep then runs
    # in chunks that each stay under the byte budget, with a result identical to
    # one run (bounded bytes per run, stated up front).
    chunk = budget.parse_shards(args.shards)
    if chunk is not None:
        unknown = sorted(set(chunk) - planned)
        if unknown:
            return _error(f"--shards names shard(s) the plan does not hold: {unknown[:10]}"
                          + (" ..." if len(unknown) > 10 else "")
                          + f"; it holds {min(planned)}-{max(planned)}")
        to_sweep &= set(chunk)
        print(f"shards           : {len(to_sweep):,} pending of the {len(chunk):,} named by "
              f"--shards {args.shards}; the feature set is complete once every planned shard is written")

    # State the byte volume before moving any of it. One read
    # of each shard serves every configuration, so the volume is the union of
    # what each still needs, not their sum.
    if by_population:
        # Priced by the SHARDS IT TOUCHES, not by the population's share of the
        # cohort: a shard is read whole for these columns and filtered after,
        # and a set spread over every shard reads nearly every shard.
        # Exact, from the parquet footers.
        signals = sorted({c.signal_column for c in configs})
        try:
            files = canonical.table_files(
                root, "epochs", shards=to_sweep, epoch_length_s=args.epoch_length_s,
                filesystem=filesystem,
            )
            to_read = canonical.column_bytes(
                files, [*SWEEP_EPOCH_COLUMNS, *signals],
                tabular_format=canonical.resolve_format(root, None, filesystem),
                filesystem=filesystem,
            ) if to_sweep else 0
        except (FileNotFoundError, OSError):
            to_read = None
        n_shards_total = int(index["shard_idx"].nunique())
        print(f"participants     : {counted(len(people))} of "
              f"{counted(len(everyone))} in the tables")
        print(f"batches          : {n_batches:,}, one per shard holding the population "
              f"({len(to_sweep):,} to sweep, of {n_shards_total:,} shards in the tables)")
        print(
            "epochs to read   : "
            + ("could not be priced (no readable footers)" if to_read is None
               else f"~{budget.human(to_read)} ({len(to_sweep):,} shard(s), read once, "
                    f"{len(SWEEP_EPOCH_COLUMNS) + len(signals)} columns)")
        )
    else:
        # The share is of the WHOLE COHORT, not of the planned batches. Those are
        # the same number only on a full run: `n_batches` is derived from `people`,
        # which `--limit` has already truncated, so a batches-based ratio is 1.0 on
        # every fresh config and a `--limit 300` smoke run that really reads one
        # shard would price itself at the whole table -- training an operator to
        # reach for --force-full-read, which is exactly the habit the budget exists
        # to prevent. Every column is priced, an upper bound on the projected read.
        epochs_bytes = budget.table_bytes(
            root, table="epochs", filesystem=filesystem, epoch_length_s=args.epoch_length_s)
        pending_people = int(plan["shard_idx"].isin(to_sweep).sum())
        share = pending_people / max(len(everyone), 1)
        to_read = None if epochs_bytes is None else int(epochs_bytes * share)
        print(f"participants     : {counted(len(people))} of {counted(len(everyone))} in the tables")
        print(f"batches          : {n_batches:,} of {args.batch_size or DEFAULT_BATCH_SIZE} "
              f"({len(to_sweep):,} pending)")
        print(
            "epochs to read   : "
            + (
                "could not be priced (no wearables/epochs listing)"
                if to_read is None
                else f"~{budget.human(to_read)} on disk "
                f"({budget.human(epochs_bytes)} whole table, {share:.1%} of it)"
            )
        )
    refused = budget.refusal(
        to_read,
        force=args.force_full_read,
        budget=budget.budget_from_args(args),
        hint=_chunk_hint(to_sweep, planned, to_read, budget.budget_from_args(args), overwrite=args.overwrite),
        root=root,
    )
    if refused:
        print(f"\n{refused}", file=sys.stderr)
        return 2

    if args.dry_run:
        print("\n--dry-run: nothing read, nothing written.")
        for config in configs:
            print(f"would write      : {features.config_dir(root, config.slug)}"
                  + ("  (complete; a real run is refused without --overwrite)"
                     if complete[config.slug] else ""))
        return 0

    # From here the run changes the store, so it holds the dataset's run marker:
    # a second run on this dataset is refused until this one ends, and so is
    # this one while a model run reads a feature set it writes (io/run_marker;
    # exit code 4).
    with run_marker.hold(root, command=_entry.command_line('windowing'), filesystem=filesystem,
                         writes=run_marker.parts(features=[config.slug for config in configs])):
        # The tables' build again, now that no other run can be writing them: one may
        # have run since the first reading, and what is recorded is what is read here.
        now = canonical.last_build(root, marker_held=True, filesystem=filesystem)
        if canonical.epochs_await_build(root, now, epoch_length_s=args.epoch_length_s, filesystem=filesystem):
            code, message = _unfinished_build_refusal(now, root, args.epoch_length_s, filesystem)
            print(f"\nerror: {message}", file=sys.stderr)
            return code
        if now.build_id != last.build_id:
            return _error(_rebuilt_while_planning(last, now), 1)
        for store_config in store_configs.values():
            store_config["canonical_build_id"] = now.build_id if now.state == canonical.BUILD_FINISHED else None
            if now.unfinished and now.build_id:
                store_config[features.UNFINISHED_BUILD_KEY] = now.build_id

        if args.overwrite:
            # A rebuild is a run under new rules, so nothing written under the old
            # ones may survive it -- in particular a shard from a batch that FAILS
            # below, which writes nothing and would otherwise leave the previous
            # run's shard in place for a later resume to count as done. A killed
            # --overwrite run then resumes without the flag, like any other
            # partial store.
            for config in configs:
                paths.remove_tree(features.config_dir(root, config.slug), filesystem)

        n_windows = {c.slug: 0 for c in configs}
        n_pass = {c.slug: 0 for c in configs}
        failures: dict[str, list[str]] = {c.slug: [] for c in configs}
        # One per run: config.json and the shard index are compared once, not once
        # per batch (io/features.write_feature_shard).
        sync_cache: set[str] = set()
        signals_of = {c.slug: c.signal_column for c in configs}
        if not to_sweep:
            print("\nnothing to do: every batch is already written.")
        bar = configs[0].slug if len(configs) == 1 else f"{len(configs)} configurations"
        for shard_idx in tqdm(sorted(to_sweep), desc=f"Sweeping {bar} (batches)"):
            members = sorted(
                str(p)
                for p in plan.loc[plan["shard_idx"] == shard_idx, "participant_id"]
            )
            due = [c for c in configs if shard_idx in pending[c.slug]]
            # ONE read per shard, for every configuration still due on it.
            epochs = read_batch(
                root, members, epoch_length_s=args.epoch_length_s,
                signal_columns=sorted({signals_of[c.slug] for c in due}),
                filesystem=filesystem,
            )
            with warnings.catch_warnings():
                # `length < min_valid_days_per_window` warns once per participant;
                # at cohort scale that is noise on top of a progress bar, and the
                # reason is on every row anyway (CIRCADIAN_NOT_APPLICABLE).
                warnings.simplefilter("ignore", UserWarning)
                swept = sweep_batch(epochs, due, timezone=args.timezone, thresholds=thresholds)
            del epochs
            for config in due:
                tables, batch_failures = swept[config.slug]
                if batch_failures:
                    # A shard is every one of its participants or nothing: written
                    # without the ones that raised, it would be blessed complete with
                    # people silently missing -- and a batch whose EVERY member raised
                    # would be an empty shard indistinguishable from "all too short".
                    # Left unwritten, the plan still names it, `pending_feature_shards`
                    # reports it on the next run, and `finalize_feature_store` refuses
                    # to bless.
                    failures[config.slug].extend(batch_failures)
                    continue
                n_windows[config.slug] += len(tables["windowed_features"])
                n_pass[config.slug] += int(tables["window_qc"]["qc_pass"].sum())
                features.write_feature_shard(
                    tables,
                    root,
                    slug=config.slug,
                    shard_idx=shard_idx,
                    shard_index=plan,
                    config=store_configs[config.slug],
                    overwrite=args.overwrite,
                    filesystem=filesystem,
                    sync_cache=sync_cache,
                )

        # Never blessed over a failure, even if every planned shard happened to
        # exist from before: the failed batches' shards were not written above.
        blessed = {
            c.slug: (
                features.finalize_feature_store(root, c.slug, plan, filesystem=filesystem)
                if not failures[c.slug]
                else False
            )
            for c in configs
        }
        slugs = [c.slug for c in configs]
        _entry.report(
            feature_set=LIST_SEPARATOR.join(slugs),
            feature_sets=slugs,
            n_windows=int(sum(n_windows.values())),
            n_windows_passing_qc=int(sum(n_pass.values())),
            n_participants=len(people),
            n_batches=n_batches,
            failed=[{"participant": line, "feature_set": slug}
                    for slug, lines in failures.items() for line in lines],
            complete=bool(all(blessed.values())),
        )
        n_failed = 0
        for config in configs:
            slug = config.slug
            print(f"\nwrote            : {features.config_dir(root, slug)}")
            print(f"windows          : {n_windows[slug]:,} ({n_pass[slug]:,} passing QC)")
            print(
                f"complete         : {blessed[slug]}"
                + (
                    f"  ({len(failures[slug])} participant(s) failed; their batches were not "
                    "written and the feature set is left pending)"
                    if failures[slug]
                    else ""
                )
            )
            if failures[slug]:
                n_failed += len(failures[slug])
                print(f"\n{len(failures[slug])} participant(s) failed and were skipped "
                      f"in {slug}:", file=sys.stderr)
                for line in failures[slug][:20]:
                    print(f"  {line}", file=sys.stderr)
                if len(failures[slug]) > 20:
                    print(f"  ... and {len(failures[slug]) - 20} more", file=sys.stderr)
            elif n_windows[slug] and not n_pass[slug]:
                # Not an error -- at `length < min_valid_days_per_window` it is the
                # expected outcome -- but silence here reads as success.
                print(
                    "note: no window passed QC. At this length the circadian family may be "
                    "not applicable;\n      window_qc.qc_fail_reasons says which criterion fired.",
                )
        return 1 if n_failed else 0


def _shards_text(shards: list[int], planned: set[int]) -> str:
    """``shards``, in order, as ``--shards`` takes them: ``0-3``, or ``0-1,4``.

    A range runs on over a batch that is already written, which the command leaves out, and never over a number the
    plan does not hold, which it refuses.
    """
    spans = [[shards[0], shards[0]]]
    for shard in shards[1:]:
        if all(between in planned for between in range(spans[-1][1] + 1, shard)):
            spans[-1][1] = shard
        else:
            spans.append([shard, shard])
    return LIST_SEPARATOR.join(str(first) if first == last else f"{first}-{last}" for first, last in spans)


def _chunk_hint(
    to_sweep: set[int], planned: set[int], to_read: int | None, byte_budget: int | None, *, overwrite: bool
) -> str:
    """The smaller read to suggest when a run is over budget: the same work in parts, as commands this one accepts.

    A part is a run of the pending shards sized so its share of the priced read
    fits the budget (shards are near-equal in size). Empty, for no suggestion,
    where there is no such command: the read could not be priced, one shard
    alone is over the budget, or the run has ``--overwrite``, which is refused
    with ``--shards``. ``--limit`` is not suggested in its place: it answers
    another question, and leaves a feature set of those participants alone.
    """
    if overwrite or not to_sweep or not to_read or not byte_budget:
        return ""
    shards = sorted(to_sweep)
    per_part = int(len(shards) * byte_budget * 0.9 // to_read)
    if per_part < 1:
        return ""
    parts = [_shards_text(shards[i:i + per_part], planned) for i in range(0, len(shards), per_part)]
    if len(parts) < 2:
        return ""
    listed = ", then ".join(parts[:4]) + (", ..." if len(parts) > 4 else "")
    return (f"python -m riseup.run.windowing ... --shards {parts[0]}\n"
            f"           (the same command in {len(parts)} parts, --shards {listed})")


def _ceilings(text: str) -> float | None | str:
    """``--max-signal-value``: one ceiling, parsed now, or a per-signal list, kept as text.

    A single value parses as :func:`_max_signal_value` does, so a one-store
    command reads back as it always has; ``steps=15000,hr_avg=none`` is
    resolved against the swept signals by :func:`configurations`.
    """
    if SIGNAL_VALUE_SEPARATOR in text or LIST_SEPARATOR in text:
        return text
    return _max_signal_value(text)


def _max_signal_value(value: str) -> float | None:
    """``--max-signal-value``: a finite number, or the literal ``none``.

    ``none`` is spelled out rather than offered as a default, so "this cohort has
    no known artefact" is a statement an operator makes rather than one they
    fall into.
    """
    if value.strip().lower() == "none":
        return None
    try:
        parsed = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"--max-signal-value must be a number or 'none', got {value!r}"
        ) from None
    if not math.isfinite(parsed):
        raise argparse.ArgumentTypeError(
            f"--max-signal-value must be finite or 'none', got {value!r}"
        )
    return parsed


def build_parser() -> argparse.ArgumentParser:
    # Why this script requires what the cohort runners pin inline. `riseup.run.axivity`
    # and `riseup.run.e4` hardcode `descriptive_gate`/`hourly_wear_rule`/
    # `max_signal_value` rather than exposing them, and that is not an oversight
    # or a laxer reading of the "required, no default" rule:
    # THEY KNOW THEIR COHORT AND THIS SCRIPT DOES NOT. On an accelerometer-only
    # root the answers are forced by the device -- `wear_flag` is never <NA>, so
    # "worn" and "observed" agree on every epoch; "flag" is the only hourly rule
    # that means anything without a vendor signal channel; and `enmo` carries no
    # artefact tail of the kind a tracker's hourly `steps` can. Offering a choice
    # there would invite one that cannot change a value. This script runs on any
    # store, so it can assume none of that and must ask.
    #
    # The store is safe either way: `io/features.py` compares the settings of
    # every run that adds to a feature set (`resume_differences`) and refuses one
    # that disagrees, so the two routes cannot blend into one directory.
    parser = argparse.ArgumentParser(
        description=_entry.help_description(__doc__, "windowing"), formatter_class=_entry.CommandHelpFormatter
    )
    parser.add_argument(
        "--data-root", required=True, type=_entry.dataset_root,
        help="The dataset folder: a local path or a gs:// address.",
    )
    # The epoch length, the window's length and its step have defaults, unlike the required flags below, because each
    # NAMES ITS OWN FEATURE SET: it is in the path (E3600_L7_S1_steps), so a defaulted one writes a correctly labelled
    # directory, while a defaulted descriptive_gate would change values inside a row that looks the same.
    # --signal-column is in the path too but stays required, because guessing which column to sweep can pick a
    # different modality, not merely a different window: it would put one cohort's features in another's directory.
    # The epoch length's default is a consumer device's hourly export.
    parser.add_argument(
        "--epoch-length-s", type=int, default=3600, metavar="S",
        help="Which epochs table to read, by its epoch length in seconds. It is part of the feature set's name.",
    )
    parser.add_argument(
        "--signal-column", required=True, metavar="COLUMN",
        help="The epochs column to summarise, such as steps, hr_avg or enmo, or a comma list of several "
             "(steps,hr_avg), each written to its own feature set.",
    )
    parser.add_argument("--window-length", type=_day_list, default=7, metavar="DAYS",
                        help="The window's length in whole days, from 1 to 28, or a comma list (7,28), one feature "
                             "set for each.")
    parser.add_argument("--window-step-size", type=_day_list, default=1, metavar="DAYS",
                        help="How many days apart windows start, from 1 to the window's length: one step for every "
                             "length, or a comma list paired with --window-length in order.")
    # Required, no default: which gap a window may bridge is a scientific choice of the cohort's. A Fitbit user who
    # skips a charging day wants 1; an episodic study's months-long holes between deployments want 0.
    parser.add_argument(
        "--max-gap-days", type=int, required=True, metavar="DAYS",
        help="The longest run of missing days a window may bridge: a window that would span a wider gap is not "
             "made. Choose it from the gaps between your participants' recorded days: 1 lets a skipped charging "
             "day pass, and 0 suits separate sessions months apart.",
    )
    # 'worn' is wear_flag.fillna(False), under which a participant whose tracker has no heart-rate sensor contributes
    # rows of NaN; 'observed' is value presence AND not positively non-worn, so that they contribute an honest 24-hour
    # mean while a measured non-wear epoch is still excluded.
    parser.add_argument(
        "--descriptive-gate", required=True, choices=list(DESCRIPTIVE_GATES),
        help="Which epochs enter the mean, the standard deviation and the coefficient of variation. worn: only "
             "epochs known to be worn. observed: every epoch holding a value that is not known to be non-wear, "
             "so a participant whose device never says when it is worn still gets values. The circadian features "
             "do not change.",
    )
    # 'flag_or_signal' counts more determined hours from a step-counting tracker, EXCEPT for a participant with no
    # determined wear_flag at all, where it would reconstruct the waking day and discard the night. It is ONLY
    # MEANINGFUL FOR A COUNT-LIKE SIGNAL: '>0' reads as 'the wrist moved', which is true of steps and false of enmo
    # (non-zero on a desk), so on a raw-accelerometer channel it would flip measured non-wear to worn. It does not
    # touch the canonical daily table, which is pinned to 'flag'.
    parser.add_argument(
        "--hourly-wear-rule", required=True,
        metavar="{" + ",".join(HOURLY_WEAR_RULES) + "}",
        help="How an hour's wear is judged for the circadian features. flag: the wear flag as given. "
             "flag_or_signal: an epoch with a positive reading counts as worn too, except for a participant whose "
             f"wear is never known; allowed only on {', '.join(COUNT_LIKE_SIGNALS)}. One rule for every signal, or "
             "one for each (steps=flag_or_signal,hr_avg=flag).",
    )
    # One hour with an impossible count moves a 168-hour mean many-fold across 7 windows, and qc_pass cannot flag it,
    # because qc_pass measures coverage and never values.
    parser.add_argument(
        "--max-signal-value", required=True, metavar="VALUE", type=_ceilings,
        help="A ceiling above which a value is set to missing as a failed measurement, or none for no ceiling. For "
             "hourly steps, a number above what anyone can walk in an hour: one such hour can multiply a week's "
             "mean, and the quality checks look at coverage, not at values. For enmo, none. One for every signal, "
             "or one for each (steps=20000,hr_avg=none).",
    )
    parser.add_argument(
        "--no-respect-sessions", action="store_true",
        help="Let a window run from one session into the next. Off by default: two sessions back to back are "
             "still two sessions.",
    )
    parser.add_argument(
        "--timezone", default=None, metavar="ZONE",
        help="The recordings' time zone, such as Europe/London. With it, a window holding a change of the clocks to "
             "or from daylight saving time fails the quality checks and keeps its values. Without it the check is "
             "not run, which does not mean that no window holds one.",
    )
    parser.add_argument(
        "--batch-size", type=int, default=None, metavar="N",
        help="How many participants each batch holds, and so each part of the feature set "
             f"(default: {DEFAULT_BATCH_SIZE}). Fastest when it equals the number of participants in each file of "
             "the epochs table. A run that continues a feature set must keep the value it was started with. "
             "Refused with --split, which makes one batch for each file of the epochs table.",
    )
    parser.add_argument(
        "--split", default=None, metavar="NAME",
        help="With --split-set, compute only one set of the frozen split splits/NAME.parquet. The split and the "
             "set are in the feature set's name, so it sits beside one of the whole dataset.",
    )
    parser.add_argument(
        "--split-set", default=None, metavar="SET",
        help="Which set of --split to compute: pretrain_fit, pretrain_select or pretrain_held_out (the people held "
             "out from pre-training, whom the analyses use).",
    )
    parser.add_argument("--limit", type=int, default=None, metavar="N",
                        help="Compute only the first N participants, to try the command out. The feature set is "
                             "then complete with those participants alone: try it on a copy of the folder.")
    parser.add_argument("--shards", default=None, type=budget.shards_argument, metavar="RANGE",
                        help="Compute only these batches, by number: 0-79, or 0-9,20. A large dataset can so be "
                             "computed in parts, each within the read limit; the feature set is complete once every "
                             "batch is written, by whichever run. Refused with --overwrite, which would delete the "
                             "other parts.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Delete the feature sets the command names and compute them again. Without it, an "
                             "unfinished set is resumed and a complete one is refused (exit 3 when every set named "
                             "is complete, 1 when only some are).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the plan and how much it would read, and stop.")
    budget.add_budget_arguments(parser)

    qc = parser.add_argument_group("the circadian features and their quality checks")
    qc.add_argument("--min-wear-fraction-per-hour", type=float, metavar="F",
                    default=DEFAULT_MIN_WEAR_FRACTION_PER_HOUR,
                    help="The share of an hour's epochs whose wear is known that must be worn for the hour to "
                         "count towards the circadian features. From 0 to 1.")
    qc.add_argument("--min-valid-hours-per-day", type=_entry.min_valid_hours_per_day, metavar="H",
                    default=DEFAULT_MIN_VALID_HOURS_PER_DAY,
                    help="Hours of wear time a day needs to count towards a window's valid days. A "
                         "whole number from 1 to 24: at 0 a day with no wear would count as valid.")
    qc.add_argument("--min-valid-days-per-window", type=int, metavar="D",
                    default=DEFAULT_MIN_VALID_DAYS_PER_WINDOW,
                    help="The valid days a window needs for its circadian features: 5 or more.")
    qc.add_argument("--min-populated-profile-bins", type=int, metavar="N",
                    default=DEFAULT_MIN_POPULATED_PROFILE_BINS,
                    help="How many of the 24 hours of the window's average day must hold a value: from 1 to 24.")
    # The transform is a unit assumption and this command reads any device's tables: 'log_mg_plus_1' is GGIR's rule
    # for enmo in g. On synthetic hourly step counts the ENMO rule moved the acrophase by over an hour in a fifth of
    # windows against raw, so the choice is not cosmetic.
    qc.add_argument(
        "--cosinor-transform", required=True, metavar="{" + ",".join(TRANSFORMS) + "}",
        help="The transform applied to the signal before the cosinor fit, and only there. log_mg_plus_1: the "
             "logarithm of enmo in milligravities plus 1, as GGIR does; allowed only on enmo. log1p: the logarithm "
             "of the value plus 1; allowed only on steps. raw: none, on any column. One for every signal, or one "
             "for each (steps=log1p,hr_avg=raw).",
    )
    return parser


def get_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse ``argv`` into the runner's arguments.

    A ``--min-wear-fraction-per-hour`` outside 0 to 1 is refused here, as bad arguments (exit 2), by the sweep's own
    rule (``tables.epochs.check_min_valid_fraction``) and as the raw-sensor builds refuse theirs.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        epoch_table.check_min_valid_fraction(args.min_wear_fraction_per_hour, name="min_wear_fraction_per_hour")
    except ValueError as error:
        parser.error(_entry.option_refusal("--min-wear-fraction-per-hour", error, name="min_wear_fraction_per_hour",
                                           value=args.min_wear_fraction_per_hour))
    return args


def main(argv: list[str] | None = None) -> int:
    """Console entry point: parse ``argv`` and run. Returns the exit code.

    A stop (SIGTERM) unwinds cleanly, and a dataset another run is writing is
    refused with exit code 4 (``riseup.run._entry``).
    """
    return _entry.run_main('windowing', run, get_args, argv)


if __name__ == "__main__":
    raise SystemExit(main())
