"""Sweep a canonical store into the derived windowed-feature tables.

The cross-cohort runner for the classical path: canonical ``epochs`` in,
``features/<config>/`` out. It is the counterpart of ``riseup.run.axivity`` and
``riseup.run.e4``, which *produce* a store and can sweep it as an afterthought
(``--with-features``); this one starts from a store that already exists and so
runs against any of them -- one a pathway built, tables a user brought, or a
store in a bucket -- without knowing anything about the device that made it.

Examples
--------
::

    # hourly step counts, and minute-level movement (ENMO):
    python -m riseup.run.windowing --data-root <root> \
        --epoch-length-s 3600 --signal-column steps --cosinor-transform log1p
    python -m riseup.run.windowing --data-root <root> \
        --epoch-length-s 60 --signal-column enmo --cosinor-transform log_mg_plus_1
    python -m riseup.run.windowing --data-root <root> --window-length 1 \
        --signal-column steps --cosinor-transform log1p
    python -m riseup.run.windowing --data-root <root> --dry-run   # plan only

    # Two stores, only the people held out from pre-training, one read of each shard:
    python -m riseup.run.windowing --data-root <root> --split my_split \
        --split-set pretrain_held_out --signal-column steps,hr_avg \
        --window-length 7 --window-step-size 7 \
        --cosinor-transform steps=log1p,hr_avg=raw \
        --hourly-wear-rule steps=flag_or_signal,hr_avg=flag \
        --max-signal-value steps=none,hr_avg=none \
        --max-gap-days 1 --descriptive-gate observed

(each also needs the four undefaulted value flags -- --max-gap-days,
--descriptive-gate, --hourly-wear-rule, --max-signal-value)

Why it is batched
-----------------
Holding a whole cohort in memory is impossible at a large cohort's scale, so
this works the way the raw-sensor runners do (``io/batch_run.py``):
participants are processed ``--batch-size`` at a time, each batch is read,
swept, written as a shard and **dropped** before the next begins, and a killed
run resumes at the batch it died on rather than restarting. At cohort scale that
distinction is the difference between losing minutes and losing a day.

Only the shards holding a batch's participants are opened
(``read_canonical_tables(participant_ids=...)``), so **aligning
``--batch-size`` with the store's own ``persons_per_shard`` makes each batch
one shard read**. A mismatched batch size still works; it just reads some
shards more than once.

The cohort is enumerated from the store's **shard index** -- one small file,
no epoch row read. Reading ``daily`` for the same list would cost hundreds of
MiB on a large cohort to answer a question the index answers in kilobytes.

What it does not do
-------------------
It does not build a canonical store, and it does not decide what a window
means. It computes features over a window; it does not take window
boundaries from a label file.

Several configurations, one read
--------------------------------
``signal_column``, ``length`` and ``step_size`` are part of a store's identity
(``features/E3600_L7_S1_steps`` beside ``features/E3600_L7_S1_hr_avg``), so each
configuration is its own directory, with its own ``config.json``, shard index,
resumption and ``_COMPLETE`` marker. A run may still write several: the
signal and window flags take comma lists, every signal is swept at every
window (``steps,hr_avg`` at ``1,7`` is four stores), and the three settings
that depend on the signal (``--cosinor-transform``, ``--hourly-wear-rule``,
``--max-signal-value``) take one value for all or one per signal
(``steps=log1p,hr_avg=raw``). Each shard is read **once**, for the columns
every configuration still due on it needs, and swept under each in turn, so
four stores cost about one read rather than four. ``epoch_length_s`` is part
of the identity too: sweeping the same root at 60 s and at 3600 s gives
``features/E60_...`` beside ``features/E3600_...`` -- but that is two runs,
because it chooses which table is read.

One set of a frozen split
-------------------------
``--split my_split --split-set pretrain_held_out`` sweeps only that set's participants
(``riseup.preprocessing.outcomes.split_files.read_frozen_split``, which checks
the file against its freeze record; the runner reads the split, and the
windowing modules are handed its participants, never the split). The population is in each store's path,
``features/E3600_L7_S7_steps__my_split-pretrain_held_out/``, so a later whole-cohort store sits
beside it, and its identity (the split's ``assignment_hash``) in
``config.json``, checked on a resume. Such a run plans **one batch per shard of
the canonical store** that holds a member, numbered as that shard: a shard is
read whole (for the needed columns) and filtered after, and ``pretrain_held_out`` is spread
over many shards, so the read is priced by the shards it touches --
exactly, from the parquet footers (``canonical.column_bytes``) -- never by the
set's share of the cohort.

The OVERWRITE guard
-------------------
A **complete** feature store for the same configuration is refused unless
``--overwrite`` is passed, checked before anything is read. A *partial* one is
resumed, which is the point of the shards. Two runs that differ only in a QC
threshold share a configuration slug and are refused by the store itself --
``io/features.py`` compares ``config.json`` on every write.
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import pathlib
import sys
import warnings

import pandas as pd
from tqdm.auto import tqdm

from riseup.preprocessing.io import run_marker
from riseup.run import _entry
from riseup.preprocessing import extract_classical_features, schema  # noqa: E402
from riseup.preprocessing.io import budget, canonical, features, paths, workbench  # noqa: E402
from riseup.preprocessing.windowing.features.circadian.cosinor import (  # noqa: E402
    TRANSFORMS,
    check_transform_applies,
)
from riseup.preprocessing.windowing.classical import (  # noqa: E402
    COUNT_LIKE_SIGNALS,
    DEFAULT_MIN_POPULATED_PROFILE_BINS,
    DEFAULT_MIN_VALID_DAYS_PER_WINDOW,
    DEFAULT_MIN_VALID_HOURS_PER_DAY,
    DEFAULT_MIN_WEAR_FRACTION_PER_HOUR,
    DESCRIPTIVE_GATES,
    HOURLY_WEAR_RULES,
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

    Each is refused here, before anything is read, on the same grounds
    ``sweep_windows`` would refuse it for every participant: a non-aggregable
    signal, ``flag_or_signal`` on a continuous one, a cosinor transform the
    column's unit does not admit.

    Raises
    ------
    ValueError
        For any refusal; the message is the one to print.
    """
    signals = _split_list(args.signal_column, "--signal-column")
    if len(set(signals)) != len(signals):
        raise ValueError(f"--signal-column {args.signal_column!r} names a signal twice")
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
        if signal in schema.NON_AGGREGABLE_SIGNALS:
            raise ValueError(
                f"--signal-column {signal!r} is refused: a window's mean, sd\n"
                "       and cv would aggregate it, and it is a deviation about each epoch's own\n"
                "       mean, so the result is a different, smaller quantity under the same name\n"
                "       (schema.NON_AGGREGABLE_SIGNALS). Sweep 'enmo' instead."
            )
        if rules[signal] == "flag_or_signal" and signal not in COUNT_LIKE_SIGNALS:
            raise ValueError(
                f"--hourly-wear-rule flag_or_signal is refused on --signal-column {signal!r}.\n"
                "       The rule reads `signal > 0` as 'the wrist moved', which holds for a\n"
                "       count and not for a continuous channel, so here it would flip every\n"
                f"       measured non-wear hour to worn. Permitted: {list(COUNT_LIKE_SIGNALS)}\n"
                "       (windowing/classical.COUNT_LIKE_SIGNALS). Use --hourly-wear-rule flag."
            )
        # The transform/column refusal `sweep_windows` makes: at the argument,
        # before a dry run can say "would write" for a pair every participant
        # would refuse.
        check_transform_applies(transforms[signal], signal)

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


def _error(message: str, code: int = 2) -> int:
    print(f"error: {message}", file=sys.stderr)
    return code


def run(args: argparse.Namespace) -> int:
    """Drive the whole run. Returns a process exit code."""
    if args.batch_size is not None and args.batch_size < 1:
        print(f"--batch-size must be >= 1, got {args.batch_size}", file=sys.stderr)
        return 2
    refused = _entry.retired_flag_refusal(args)
    if refused is not None:
        print(refused, file=sys.stderr)
        return 2
    if (args.split is None) != (args.split_set is None):
        return _error("--split and --split-set go together: a population is one set of one split")
    by_population = args.split is not None
    if by_population and args.batch_size is not None:
        return _error(
            "--batch-size is refused with --split: a population run plans one batch per shard of\n"
            "       the store, so that each shard is read once however its members are spread."
        )
    if args.shards is not None and args.overwrite:
        return _error(
            "--overwrite is refused with --shards: a rebuild deletes the whole store first, so it\n"
            "       would delete the shards the other chunks wrote. Rebuild with one --overwrite\n"
            "       run, or delete the store and sweep it again in chunks."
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
    respect_sessions = not args.no_respect_sessions
    regime = canonical.dataset_deployment_regime(root, filesystem=filesystem)

    def counted(n: int) -> str:
        return f"{n:,}"

    print(f"store root       : {root}")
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

    # The OVERWRITE guard, before any read: a run that would be refused must
    # not first spend an hour computing what it cannot write. A dry run is
    # exempt -- it writes nothing, so there is nothing to refuse: it prices the
    # run, and its report says whether each store is complete. Any complete
    # store among several refuses the run: one command either writes every
    # store it names or none of them.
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
        return 1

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
            frozen = split_files.read_frozen_split(root, args.split, filesystem=filesystem)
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
    n_batches = int(plan["shard_idx"].nunique())
    planned = set(int(i) for i in plan["shard_idx"].unique())
    pending = {
        c.slug: (
            set(planned)
            if args.overwrite
            else features.pending_feature_shards(root, c.slug, plan, filesystem=filesystem)
        )
        for c in configs
    }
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
              f"--shards {args.shards}; the store is complete once every planned shard is written")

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
              f"{counted(len(everyone))} in the store")
        print(f"batches          : {n_batches:,}, one per shard holding the population "
              f"({len(to_sweep):,} to sweep, of {n_shards_total:,} shards in the store)")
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
        print(f"participants     : {counted(len(people))} of {counted(len(everyone))} in the store")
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
        hint=_chunk_hint(to_sweep, to_read, budget.budget_from_args(args)),
        root=root,
    )
    if refused:
        print(f"\n{refused}", file=sys.stderr)
        return 2

    thresholds = {
        "max_gap_days": args.max_gap_days,
        "respect_sessions": respect_sessions,
        # Rides in `thresholds` because it is spread into BOTH
        # `extract_classical_features` (where it guards the segmentation) and
        # `store_config` (where it is provenance). It is deliberately NOT in
        # `features.CONFIG_KEYS`, so it is recorded on the store and never
        # compared: it describes the dataset, not the analysis, and must not
        # partition the store the way `max_gap_days` does.
        "deployment_regime": regime,
        "descriptive_gate": args.descriptive_gate,
        "min_wear_fraction_per_hour": args.min_wear_fraction_per_hour,
        "min_valid_hours_per_day": args.min_valid_hours_per_day,
        "min_valid_days_per_window": args.min_valid_days_per_window,
        "min_populated_profile_bins": args.min_populated_profile_bins,
    }
    # Which build of the canonical tables this sweep reads. Recorded on the
    # feature store (never compared as a threshold: CONFIG_KEYS is about the
    # analysis), and checked on a resume: shards computed from two different
    # builds of the tables must not be blended into one store. A store or a
    # record from before build records existed is "unknown", never a mismatch.
    # The population is the same kind of fact and is checked the same way: a
    # split re-frozen under the same name may hold other people.
    build_id = canonical.complete_build_id(root, filesystem=filesystem)
    store_configs: dict[str, dict] = {}
    for config in configs:
        extra = {} if split_record is None else {"population": split_record}
        store_configs[config.slug] = features.store_config(
            epoch_length_s=args.epoch_length_s,
            length=config.length,
            step_size=config.step_size,
            signal_column=config.signal_column,
            timezone=args.timezone,
            canonical_build_id=build_id,
            **thresholds,
            **config.own_settings(),
            **extra,
        )
        stored = None if args.overwrite else features.read_config(root, config.slug, filesystem=filesystem)
        stored_build = (stored or {}).get("canonical_build_id")
        if canonical.is_other_build(stored_build, build_id):
            print(
                f"\nerror: {features.config_dir(root, config.slug)} was computed from an earlier build of "
                f"the canonical tables ({stored_build}), and the tables have since been rebuilt "
                f"({build_id}). Resuming would mix windows from both builds.\n"
                "Pass --overwrite to recompute this feature store from the current tables.",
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
                "Pass --overwrite to recompute this feature store over the current split.",
                file=sys.stderr,
            )
            return 1

    if args.dry_run:
        print("\n--dry-run: nothing read, nothing written.")
        for config in configs:
            print(f"would write      : {features.config_dir(root, config.slug)}"
                  + ("  (complete; a real run is refused without --overwrite)"
                     if complete[config.slug] else ""))
        return 0

    # From here the run changes the store, so it holds the dataset's run marker:
    # a second run on this dataset is refused until this one ends
    # (io/run_marker; exit code 4).
    with run_marker.hold(root, command=_entry.command_line('windowing'), filesystem=filesystem):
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
                f"store complete   : {blessed[slug]}"
                + (
                    f"  ({len(failures[slug])} participant(s) failed; their batches were not "
                    "written and the store is left pending)"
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


def _chunk_hint(to_sweep: set[int], to_read: int | None, byte_budget: int | None) -> str:
    """The smaller read to suggest when a run is over budget: the same sweep in chunks.

    A chunk is a contiguous run of the pending shards sized so its share of the
    priced read fits the budget (shards are near-equal in size). Only a smoke
    run (``--limit``) is suggested when nothing better can be said.
    """
    smoke = "uv run python -m riseup.run.windowing ... --limit 300"
    if not to_sweep or not to_read or not byte_budget:
        return smoke
    shards = sorted(to_sweep)
    per_chunk = max(1, int(len(shards) * byte_budget * 0.9 // to_read))
    chunks = [shards[i:i + per_chunk] for i in range(0, len(shards), per_chunk)]
    spans = ", ".join(f"{c[0]}-{c[-1]}" for c in chunks[:4]) + (", ..." if len(chunks) > 4 else "")
    return (f"uv run python -m riseup.run.windowing ... --shards {chunks[0][0]}-{chunks[0][-1]}"
            f"   (the same sweep in {len(chunks)} chunks: {spans})")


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
    # The store is safe either way: `io/features.py` compares CONFIG_KEYS on
    # every write and refuses a run that disagrees, so the two routes cannot
    # blend into one directory.
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--data-root", required=True, type=_entry.dataset_root,
        help="Local dataset root or gs:// URI.",
    )
    parser.add_argument(
        "--epoch-length-s", type=int, default=3600,
        help="Epoch resolution to sweep. Default 3600 (an hourly vendor export's resolution). "
             "Defaulted for the same reason as --window-length: it is in the path "
             "slug (E3600_L7_S1_steps), so a defaulted resolution writes a "
             "correctly labelled directory rather than a mislabelled one.",
    )
    parser.add_argument(
        "--signal-column", required=True,
        help="Epoch column to sweep, e.g. 'steps', 'hr_avg', 'enmo', or a comma list "
             "('steps,hr_avg'): every signal is swept at every window, each into its own "
             "store, from one read of each shard. Required and "
             "undefaulted: it is part of the store's identity, and guessing it would "
             "put one cohort's features in another's directory.",
    )
    parser.add_argument("--window-length", type=_day_list, default=7, metavar="DAYS",
                        help="Window length in whole days. Default 7. 1 is legal. "
                             "Defaulted, unlike the four required flags below, because "
                             "it NAMES ITS OWN STORE: it is in the path slug "
                             "(E3600_L7_S1_steps), so a defaulted length writes a "
                             "correctly labelled directory, while a defaulted "
                             "descriptive_gate would change values inside a row that "
                             "looks the same. --signal-column is in the slug too but "
                             "stays required, because guessing which column to sweep "
                             "can pick a different modality, not merely a different "
                             "window. A comma list ('1,7,14') writes one store per "
                             "length.")
    parser.add_argument("--window-step-size", type=_day_list, default=1, metavar="DAYS",
                        help="Window stride in whole days. Default 1. Defaulted for "
                             "the same reason as --window-length: it is in the slug. "
                             "One step for every length, or a comma list paired with "
                             "--window-length in order ('1,7,14' with '1,7,14').")
    parser.add_argument(
        "--max-gap-days", type=int, required=True,
        help="REQUIRED, no default. The longest run of missing days a window may "
             "bridge; a window that would span a wider hole is not emitted at all. "
             "Cohort-specific and scientific -- a Fitbit user who skips a charging "
             "day wants 1, an episodic study's months-long holes between deployments "
             "want 0 -- so it is required. Choose it "
             "from the gaps between the cohort's recorded days.",
    )
    parser.add_argument(
        "--descriptive-gate", required=True, choices=list(DESCRIPTIVE_GATES),
        help="REQUIRED, no default. Which epochs enter mean/sd/cv. 'worn' uses "
             "wear_flag.fillna(False), under which "
             "participants whose tracker has no HR sensor "
             "contribute rows of NaN. 'observed' uses value presence AND "
             "not-positively-non-worn, so they contribute an honest 24-hour mean "
             "while a measured non-wear epoch is still excluded. Circadian features "
             "are unaffected either way.",
    )
    parser.add_argument(
        "--hourly-wear-rule", required=True,
        metavar="{" + ",".join(HOURLY_WEAR_RULES) + "}",
        help="REQUIRED, no default. One rule for every signal, or one per signal "
             "('steps=flag_or_signal,hr_avg=flag'). How an hour's wear is derived on the circadian "
             "route. 'flag' uses wear_flag as given. 'flag_or_signal' also counts an "
             "hour with a positive signal reading (more determined hours from a "
             "step-counting tracker), EXCEPT for a participant with no determined "
             "wear_flag at all, where it would reconstruct the waking day and "
             "discard the night. ONLY MEANINGFUL FOR A COUNT-LIKE SIGNAL: '>0' reads "
             "as 'the wrist moved', which is true of steps and false of enmo (non-zero "
             "on a desk), so on a raw-accelerometer channel it would flip measured "
             f"non-wear to worn -- REFUSED unless --signal-column is one of "
             f"{list(COUNT_LIKE_SIGNALS)}. Does not touch the canonical daily "
             "table, which is pinned to 'flag'.",
    )
    parser.add_argument(
        "--max-signal-value", required=True, metavar="VALUE", type=_ceilings,
        help="REQUIRED, no default. One for every signal, or one per signal "
             "('steps=20000,hr_avg=none'). Ceiling above which a --signal-column value is "
             "nulled as a FAILED measurement, or the literal 'none' for no bound. "
             "For hourly steps choose a ceiling above what anyone can walk in an "
             "hour; for an accelerometer's enmo use none. One such hour "
             "moves a 168-hour mean many-fold across 7 windows and qc_pass cannot "
             "flag it, because qc_pass measures coverage and never values.",
    )
    parser.add_argument(
        "--no-respect-sessions", action="store_true",
        help="Let a coverage block span a session boundary. Off by default: two "
             "abutting deployments are still two deployments.",
    )
    parser.add_argument(
        "--timezone", default=None,
        help="IANA zone of the recordings, e.g. 'Europe/London'. Enables the DST "
             "criterion. Default None means the check is NOT RUN, which is not the "
             "same as a window known clean.",
    )
    parser.add_argument(
        "--batch-size", type=int, default=None,
        help="Participants per batch, and per shard. Align with the store's own "
             f"persons_per_shard to make each batch one shard read. Default {DEFAULT_BATCH_SIZE}. "
             "Refused with --split, which plans one batch per shard of the store.",
    )
    parser.add_argument(
        "--split", default=None, metavar="NAME",
        help="Sweep one set of the frozen split splits/NAME.parquet (e.g. my_split), with "
             "--split-set. The population is in each store's path "
             "(features/E3600_L7_S7_steps__my_split-pretrain_held_out/), so a whole-cohort store sits "
             "beside it. The read is priced by the shards the set touches.",
    )
    parser.add_argument(
        "--split-set", default=None, metavar="SET",
        help="Which pre-training set of --split to sweep: pretrain_fit, pretrain_select or pretrain_held_out "
             "(the people held out from pre-training, whom the analyses use).",
    )
    parser.add_argument("--limit", type=int, default=None,
                        help="Sweep only the first N participants (a smoke run).")
    parser.add_argument("--shards", default=None, type=budget.shards_argument,
                        help="Sweep only these shards of the plan, e.g. '0-79' or '0-9,20': a "
                             "cohort-scale sweep in chunks, each under the byte budget. The store "
                             "is complete once every planned shard is written, by whichever run. "
                             "Refused with --overwrite, which would delete the other chunks.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Rebuild a complete store. Without it, a complete store is "
                             "refused and a partial one is resumed.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Plan and price the run; read and write nothing.")
    budget.add_budget_arguments(parser)
    _entry.add_retired_flags(parser, "--allow-small-cohort")

    qc = parser.add_argument_group("QC thresholds (see windowing/classical.py)")
    qc.add_argument("--min-wear-fraction-per-hour", type=float,
                    default=DEFAULT_MIN_WEAR_FRACTION_PER_HOUR)
    qc.add_argument("--min-valid-hours-per-day", type=int,
                    default=DEFAULT_MIN_VALID_HOURS_PER_DAY)
    qc.add_argument("--min-valid-days-per-window", type=int,
                    default=DEFAULT_MIN_VALID_DAYS_PER_WINDOW,
                    help="Values below 5 are rejected by sweep_windows.")
    qc.add_argument("--min-populated-profile-bins", type=int,
                    default=DEFAULT_MIN_POPULATED_PROFILE_BINS)
    qc.add_argument(
        "--cosinor-transform", required=True, metavar="{" + ",".join(TRANSFORMS) + "}",
        help="REQUIRED, no default. One transform for "
             "every signal, or one per signal ('steps=log1p,hr_avg=raw'). The cosinor input "
             "transform is a unit assumption and this runner is cross-cohort: "
             "'log_mg_plus_1' is GGIR's rule for enmo in g and is refused on any other "
             "column; a count such as steps takes 'log1p' (log(x+1), no unit conversion) "
             "or 'raw'. On synthetic hourly step counts the ENMO rule moved the acrophase by over "
             "an hour in a fifth of windows against raw, so the choice is not cosmetic.",
    )
    return parser


def get_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse ``argv`` into the runner's arguments."""
    return build_parser().parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Console entry point: parse ``argv`` and run. Returns the exit code.

    A stop (SIGTERM) unwinds cleanly, and a dataset another run is writing is
    refused with exit code 4 (``riseup.run._entry``).
    """
    return _entry.run_main('windowing', run, get_args, argv)


if __name__ == "__main__":
    raise SystemExit(main())
