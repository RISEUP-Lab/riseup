"""Add the coverage table to canonical tables that were written without it.

The coverage table says which days hold data, and later steps read it. RISE
UP's own commands write it with the epochs, so most folders never need this
command. Two do: one of tables saved by other software, and one whose last
build stopped before the table was complete.

Without --apply it prints what it would read and write, and stops. With it,
it checks the epochs against the rules of the canonical tables, works out the
coverage from them and writes it beside them. Nothing else changes, and a
stopped run is finished by the same command.

examples:
  # What it would do; writes nothing.
  python -m riseup.run.coverage --data-root my-study

  # Write the table.
  python -m riseup.run.coverage --data-root my-study --apply

  # Compare the stored table with one worked out again, on a sample.
  python -m riseup.run.coverage --data-root my-study --verify 5
"""

# For developers (the docstring above is the command's --help description, shown as written):
#
# Add the coverage table to a dataset folder whose canonical tables were written without it.
#
# The coverage table says which days hold data: one row per participant and day
# with data, with the day's first and last epoch. It is derived from the
# ``epochs`` table, and RISE UP's own commands write it with the epochs, so a
# dataset folder they built needs nothing. Two folders do:
#
# - **canonical tables written by other software** (a study's own tables,
#   checked with ``riseup.run.check_tables``), which supply ``epochs`` and never
#   ``coverage``;
# - **a dataset folder whose coverage table is not complete beside its
#   epochs**, as a build stopped at the wrong moment can leave it: a command
#   that meets one names this command.
#
# It reads three columns of the epochs (``participant_id``, ``session_id``,
# ``timestamp``) and writes the coverage table beside them, saved as the epochs
# are: one file for one file, shard *n* for shard *n*. Nothing else is
# recomputed.
#
# What it reads, stated first
# ---------------------------
# Without ``--apply`` it prints the plan, and how many bytes deriving will read
# (from the parquet files' footers), and writes nothing. Above the byte budget
# (``--byte-budget-gib``) ``--apply`` and ``--verify`` are refused;
# ``--force-full-read`` lifts it, or derive in parts with ``--shards``: each part
# resumes where the last stopped, and a run stopped after its last shard is
# finished by the next, which marks the table complete and reads nothing.
#
# What it refuses
# ---------------
# Before anything is read: a folder that does not exist, a folder with no
# ``dataset_description.json`` (it is not a dataset folder), an epochs table with
# no ``participant_id``, ``session_id`` or ``timestamp`` column, and an
# ``--epoch-length-s`` the folder holds no epochs at. With ``--apply``, the
# epochs are first held to the rules of the canonical tables on those three
# columns: every row names a participant, no ``timestamp`` is missing, no row is
# repeated, and every ``timestamp`` starts an epoch on the clock. A file that
# breaks one is refused with the reason, and no coverage is written for it or
# for the files after it. Each refusal is one line: ``error: no such dataset
# folder: <folder>`` for a folder that does not exist, and a line that starts
# ``REFUSED:`` for the others.
#
# It holds the dataset folder's run marker while it writes, so it never runs
# beside a build, and prints counts and shard numbers, never an identifier.
#
# A rebuild under way is refused
# ------------------------------
# An epochs table is part-way through a rebuild when a single file sits beside an
# unfinished shard directory: a rebuild that is under way, or stopped. A read
# returns the single file, the previous build, while deriving would follow the
# shards, the unfinished one, so the coverage written would describe epochs
# nobody reads. Every mode refuses it, the plan included, before reading
# anything: finish the rebuild (RISE UP's commands write coverage as they go), or
# remove the shard directory to keep the previous build.
#
# Exit codes: 0 done, or nothing to do; 1 refused (the folder is not a dataset
# folder, its epochs lack a key column, break a rule or are part-way through a
# rebuild) or a verified file differs; 2 bad arguments, a folder that does not
# exist, an ``--epoch-length-s`` the folder holds no epochs at, or a read over
# the byte budget; 4 another run is writing this folder, or a model run is
# reading its tables; 6 out of memory; 130
# interrupted with Ctrl-C; 143 stopped. After 130 or 143, run it again.

# For the developer. A study's own tables reach `canonical.derive_coverage` with `check_epochs=True`, so the epoch
# keys pass `schema.assert_epoch_keys` before a coverage file is built from them; a RISE UP writer resuming its own
# build derives without it (`canonical.plan_coverage`), from epochs that passed the gate when they were written.
# Every refusal here is checked with `paths.exists(..., filesystem)` and listings, so it holds on a gs:// root.

from __future__ import annotations

import argparse
import os
import sys
import time

# The store's own bars are hidden (a single-item bar per file would overwrite
# the one that matters); the per-shard bar below asks for itself explicitly.
# Only when run as a command: tqdm reads this once, when first imported, and an
# app that imports this module for its parser would otherwise pass it on to
# every run it launches afterwards.
if __name__ == "__main__":
    os.environ.setdefault("TQDM_DISABLE", "1")

from riseup.preprocessing import schema  # noqa: E402
from riseup.preprocessing.io import budget, canonical, paths, run_marker, workbench  # noqa: E402
from riseup.run import _entry  # noqa: E402

#: Default for ``--verify``'s spread sample when no number is given.
VERIFY_SHARDS: int = 5

#: The cheaper read a refusal suggests.
CHUNK_HINT: str = "python -m riseup.run.coverage --data-root <folder> --apply --shards 0-79   (then 80-159, ...)"

#: The epochs columns the coverage table is built from.
KEY_COLUMNS: tuple[str, ...] = (schema.PARTICIPANT_ID_COLUMN, schema.SESSION_COLUMN, "timestamp")

#: Exit codes of a refusal: the folder or its tables (1), the arguments (2, the code every runner gives them).
REFUSED_FOLDER: int = 1
REFUSED_ARGUMENTS: int = _entry.EXIT_BAD_OPTIONS


parse_shards = budget.parse_shards


def stale_refusal(
    root: paths.StorePath, lengths: list[int], filesystem: "pyarrow.fs.FileSystem | None" = None
) -> str | None:
    """Why deriving is refused because an epochs table is mid-rebuild, or ``None``.

    From listings only (``canonical.canonical_table_state``); nothing is read.

    Parameters
    ----------
    root : Path or str
        The store root, as ``workbench.resolve_data_root`` returned it.
    lengths : list of int
        The resolutions about to be derived.
    filesystem : pyarrow.fs.FileSystem, optional

    Returns
    -------
    str or None
        The refusal for ``stderr``, naming each stale resolution and its shard
        directory; ``None`` when every one may be derived.
    """
    stale = [
        length for length in lengths
        if canonical.canonical_table_state(root, "epochs", epoch_length_s=length, filesystem=filesystem)
        == canonical.STATE_STALE
    ]
    if not stale:
        return None
    directories = ", ".join(
        str(canonical.canonical_shard_dir(root, "epochs", epoch_length_s=length, filesystem=filesystem))
        for length in stale
    )
    return (
        f"REFUSED: the epochs table at {', '.join(f'{x} s' for x in stale)} is part-way through a "
        "rebuild: a single file sits beside the unfinished shard directory "
        f"{directories}. A read returns the single file (the previous build), while coverage "
        "derived now would follow the shards (the unfinished one), so the two would disagree. "
        "Finish the rebuild (RISE UP's commands write coverage as they go), or remove the shard "
        "directory to keep the previous build; then run this again."
    )


def _refuse(message: str, code: int, *, after_progress: bool = False) -> int:
    """Print one refusal line on ``stderr`` and return its exit code.

    ``after_progress``: a progress bar was on ``stderr``, and its last ``\\r`` leaves no line break, so one is
    printed first: the refusal starts its own line, where the dashboard looks for it.
    """
    print(("\n" if after_progress else "") + f"REFUSED: {message}", file=sys.stderr)
    return code


def folder_refusal(root: paths.StorePath, filesystem=None) -> str | None:
    """Why ``root`` is not a dataset folder this command can read, or ``None``; from listings only.

    The folder must exist and hold a ``dataset_description.json`` declaring
    the tables' format (``TabularFileFormat``).
    """
    if not paths.exists(root, filesystem):
        return f"there is no folder {root}: check --data-root."
    if not paths.exists(paths.join(root, "dataset_description.json"), filesystem):
        return (f"{root} has no dataset_description.json, so it is not a dataset folder: a dataset folder "
                "declares the format of its tables (TabularFileFormat) in that file.")
    return _entry.description_refusal(root, filesystem)


def key_column_refusal(root: paths.StorePath, lengths: list[int], filesystem=None) -> str | None:
    """Why an epochs table cannot give its coverage because a key column is absent, or ``None``.

    From the first file's header or parquet footer only (``canonical.epoch_table_columns``).
    """
    for length in lengths:
        columns = canonical.epoch_table_columns(root, length, filesystem=filesystem)
        if columns is None:  # no file yet (a sharded table whose index names no shard): nothing to derive from
            continue
        absent = [column for column in KEY_COLUMNS if column not in columns]
        if absent:
            return (f"the epochs table at {length} s has no {', '.join(absent)} column: the coverage table is "
                    f"built from {', '.join(KEY_COLUMNS)}, so each must be a column of the epochs. Check the "
                    "tables with python -m riseup.run.check_tables.")
    return None


def _verify(root, filesystem, lengths, n_shards: int, args) -> int:
    """Rebuild a sample from the epoch keys and compare with what is stored, priced first."""
    fmt = canonical.resolve_format(root, None, filesystem)
    samples = {}
    total = 0
    for length in lengths:
        tasks = canonical.plan_coverage(root, epoch_length_s=length, overwrite=True, filesystem=filesystem)
        stored = [t for t in tasks if paths.exists(t.coverage_path, filesystem)]
        picks = budget.select_shards(list(range(len(stored))), min(n_shards, len(stored))) if stored else []
        samples[length] = [stored[i] for i in picks]
        total += canonical.coverage_source_bytes(samples[length], tabular_format=fmt, filesystem=filesystem)
    refused = budget.refusal(total, force=args.force_full_read, budget=budget.budget_from_args(args),
                             hint="python -m riseup.run.coverage --data-root <folder> --verify 2", root=root)
    if refused:
        print(refused, file=sys.stderr)
        return 2
    failures = 0
    for length, sample in samples.items():
        if not sample:
            print(f"  {length:>5} s : no coverage stored to verify")
            failures += 1
            continue
        print(f"  {length:>5} s : verifying {len(sample)} file(s), reading about "
              f"{budget.human(canonical.coverage_source_bytes(sample, tabular_format=fmt, filesystem=filesystem))}")
        for task in sample:
            label = "single file" if task.shard_idx is None else f"shard {task.shard_idx}"
            try:
                matches = canonical.coverage_matches(task, epoch_length_s=length, tabular_format=fmt,
                                                     filesystem=filesystem)
            except (ValueError, TypeError) as error:  # epochs that break a rule, or a text file that cannot be read
                print(f"           {label}: cannot be checked: {error}")
                failures += 1
                continue
            if matches:
                print(f"           {label}: matches")
            else:
                print(f"           {label}: DIFFERS from the coverage of its epochs")
                failures += 1
    return 1 if failures else 0


def run(args: argparse.Namespace) -> int:
    root, filesystem = workbench.resolve_data_root(args.data_root)
    # A local folder that does not exist is a usage error, answered as every command answers it; a gs:// folder is
    # answered by folder_refusal, from its listing.
    missing = _entry.refuse_missing_folder(root, filesystem)
    if missing is not None:
        return missing
    refused = folder_refusal(root, filesystem)
    if refused:
        return _refuse(refused, REFUSED_FOLDER)
    held = canonical.available_epoch_lengths(root, filesystem=filesystem)
    if args.epoch_length_s is not None and args.epoch_length_s not in held:
        holds = (f"it holds them at {', '.join(f'{x} s' for x in held)}. Leave --epoch-length-s out to derive "
                 "every epoch length it holds." if held else "it holds no epochs table.")
        return _refuse(f"the dataset folder holds no epochs at {args.epoch_length_s} s; {holds}", REFUSED_ARGUMENTS)
    lengths = [args.epoch_length_s] if args.epoch_length_s is not None else held
    print(f"dataset folder : {root}")
    print(f"epoch lengths  : {', '.join(f'{x} s' for x in lengths) or 'none'}")
    if not lengths:
        print("\nnothing to do: the dataset folder holds no epochs.")
        return 0
    refused = stale_refusal(root, lengths, filesystem)
    if refused:
        print(refused, file=sys.stderr)
        return 1
    refused = key_column_refusal(root, lengths, filesystem)
    if refused:
        return _refuse(refused, REFUSED_FOLDER)
    if args.verify is not None:
        return _verify(root, filesystem, lengths, args.verify, args)

    fmt = canonical.resolve_format(root, None, filesystem)
    shards = parse_shards(args.shards)
    plans = {
        length: canonical.plan_coverage(
            root, epoch_length_s=length, overwrite=args.overwrite, filesystem=filesystem, shards=shards
        )
        for length in lengths
    }
    total = 0
    print(f"\n{'=' * 70}\n  PLAN (from listings and parquet footers)\n{'=' * 70}")
    for length, tasks in plans.items():
        n_bytes = canonical.coverage_source_bytes(tasks, tabular_format=fmt, filesystem=filesystem)
        total += n_bytes
        kind = "file(s)" if not tasks else "single file" if tasks[0].shard_idx is None else "shard(s)"
        print(f"  {length:>5} s : {len(tasks):>4} {kind} to derive, reading {budget.human(n_bytes)} of epoch keys")
    # Every shard derived but no completion marker: a run killed between its last
    # shard and the marker. Nothing is left to read, but the marker must still be
    # written, or the table reads partial for good. derive_coverage marks it only
    # beside a marked epochs table, so beside unfinished epochs (a build stopped
    # after its last batch) the build that finishes the epochs marks it instead.
    unmarked = [
        length for length in lengths
        if not canonical.plan_coverage(root, epoch_length_s=length, filesystem=filesystem)
        and canonical.canonical_table_state(root, "coverage", epoch_length_s=length, filesystem=filesystem)
        == canonical.STATE_PARTIAL
    ]
    waiting = [
        length for length in unmarked
        if not canonical.is_canonical_table_complete(root, "epochs", epoch_length_s=length, filesystem=filesystem)
    ]
    unmarked = [length for length in unmarked if length not in waiting]
    for length in waiting:
        print(f"  {length:>5} s : every coverage shard is present; the table is marked complete once the "
              "epochs table is finished (run the command that builds the dataset folder again)")
    if not any(plans.values()) and not unmarked:
        print("\nnothing to do: every epochs file already has its coverage.")
        return 0
    for length in unmarked:
        print(f"  {length:>5} s : every coverage shard is present but the table is not marked complete; "
              "--apply marks it, reading nothing")
    if not args.apply:
        print("\n  DRY RUN -- nothing read but footers, nothing written. Re-run with --apply.")
        return 0

    refused = budget.refusal(total, force=args.force_full_read, budget=budget.budget_from_args(args),
                             hint=CHUNK_HINT, root=root)
    if refused:
        print(refused, file=sys.stderr)
        return 2

    with run_marker.hold(root, command=_entry.command_line("coverage"), filesystem=filesystem,
                         writes=run_marker.parts(tables=True)):
        for length in lengths:
            started = time.monotonic()
            # One bar tick per shard: shards done, rate and time left. The epoch keys are held to the epochs gate's
            # rules first: these may be epochs that never passed it.
            try:
                written = canonical.derive_coverage(
                    root, epoch_length_s=length, overwrite=args.overwrite, filesystem=filesystem,
                    shards=shards, progress=True, check_epochs=True,
                )
            except schema.SchemaError as error:
                return _refuse(
                    f"the epochs table at {length} s breaks a rule of the canonical tables, so no coverage was "
                    f"written for the file that breaks it or the files after it: {str(error).rstrip('.')}. Check "
                    "the tables with "
                    "python -m riseup.run.check_tables.", REFUSED_FOLDER, after_progress=True)
            state = canonical.canonical_table_state(root, "coverage", epoch_length_s=length, filesystem=filesystem)
            minutes = (time.monotonic() - started) / 60
            print(f"  {length:>5} s : wrote {len(written)} file(s) in {minutes:.1f} min; coverage is now {state}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """The runner's command line, one definition: the dashboard composes from it too."""
    parser = argparse.ArgumentParser(description=_entry.help_description(__doc__, "coverage"),
                                     formatter_class=_entry.CommandHelpFormatter)
    parser.add_argument("--data-root", required=True, type=_entry.dataset_root,
                        help="The dataset folder: a local path or a gs:// address.")
    parser.add_argument("--epoch-length-s", type=_entry.positive_int("seconds"), default=None,
                        help="Work on the tables of this epoch length only, in seconds, a whole number above 0 "
                             "(default: every epoch length the folder holds).")
    parser.add_argument("--shards", default=None, type=budget.shards_argument, metavar="RANGE",
                        help="Work on these shards only, by number: 0-79, or 0-9,20. A shard is one of the files a "
                             "large table is saved in.")
    parser.add_argument("--apply", action="store_true",
                        help="Write the table. Without it the command prints its plan, with how much it would read, "
                             "and stops.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Also write the coverage again where it is already there.")
    parser.add_argument("--verify", type=int, nargs="?", const=VERIFY_SHARDS, default=None, metavar="N",
                        help="Compare the stored coverage with one worked out again from the epochs, on N shards "
                             f"spread across the table, {VERIFY_SHARDS} when N is not given. Writes nothing.")
    budget.add_budget_arguments(parser)
    return parser


def get_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse ``argv`` into the runner's arguments."""
    return build_parser().parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Console entry point: parse ``argv`` and run. Returns the exit code."""
    return _entry.run_main("coverage", run, get_args, argv)


if __name__ == "__main__":
    raise SystemExit(main())
