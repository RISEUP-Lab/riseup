"""Derive the coverage table of a store whose tables were written without it.

The coverage table (``tables/coverage.py``) is derived from ``epochs``: one row
per day a participant has data, with its first and last epoch. Every RISE UP
writer builds it with the epochs it writes, so a store built by a RISE UP runner
needs nothing. Two stores do:

- **a store someone brought**: canonical tables written outside RISE UP's
  writers (the "bring your own tables" route, ``riseup.run.check_tables``),
  which supplies the three computed tables and never the derived one;
- **a run stopped between an epochs shard and its coverage**, on a store too
  large to re-derive unannounced (a runner that stops there names this command).

It reads only the epoch keys (``participant_id``, ``session_id``,
``timestamp``) and writes the coverage table beside them in the store's layout:
a single file for a single file, shard *n* for shard *n*. Nothing is
recomputed from a vendor cache or a raw recording.

Usage::

    python -m riseup.run.coverage --data-root data/MINE                  # plan only
    python -m riseup.run.coverage --data-root data/MINE --apply
    python -m riseup.run.coverage --data-root gs://BUCKET --apply --shards 0-79   # a bucket, in chunks
    python -m riseup.run.coverage --data-root data/MINE --verify 5       # check a sample

The byte volume, stated before anything is read
-------------------------------------------------
Bounded memory is not bounded bytes, and the bytes are what a platform that
monitors data transfer counts. The plan reads parquet **footers** only and states
exactly what deriving will read: the three key columns' compressed size, a
large share of ``epochs``. Above the byte budget
(3 GiB unless ``--byte-budget-gib`` says otherwise) ``--apply`` and ``--verify``
are refused; ``--force-full-read`` lifts it, or run in chunks with ``--shards``:
per shard, idempotent and resumable, so each run does what the previous ones
did not reach, and a run killed after its last shard is finished by the next,
which writes the completion marker and reads nothing.

Holds the dataset's run marker while it writes, so it never runs beside a
build. Prints counts and shard numbers only; no identifier.

A stale epochs table is refused
-------------------------------
An epochs table is *stale* (``canonical.canonical_table_state``) when a single
file sits beside an unmarked shard directory: a rebuild that is under way or
died. A read returns the single file, the previous build, while deriving would
follow the shards, the unfinished one, so the coverage written would describe
epochs nobody reads. Every mode refuses it, the plan included, before reading
anything: finish the rebuild (a RISE UP runner writes coverage as it goes), or
remove the shard directory to keep the previous build. The library does not
refuse it: a runner resuming its own rebuild derives coverage from the epochs
it is building (``canonical.plan_coverage``), which is right for that runner.

Exit codes: 0 done (or nothing to do), 1 a verified file differs or a stale
epochs table (refused, as every runner's stale refusal, ``run._entry``), 2 bad
arguments or a refused read, 4 another run is writing this store.
"""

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

from riseup.preprocessing.io import budget, canonical, paths, run_marker, workbench  # noqa: E402
from riseup.run import _entry  # noqa: E402

#: Default for ``--verify``'s spread sample when no number is given.
VERIFY_SHARDS: int = 5

#: The cheaper read a refusal suggests.
CHUNK_HINT: str = "python -m riseup.run.coverage --data-root <root> --apply --shards 0-79   (then 80-159, ...)"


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
        "Finish the rebuild (a RISE UP runner writes coverage as it goes), or remove the shard "
        "directory to keep the previous build; then run this again."
    )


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
                             hint="python -m riseup.run.coverage --data-root <root> --verify 2", root=root)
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
            if canonical.coverage_matches(task, epoch_length_s=length, tabular_format=fmt, filesystem=filesystem):
                print(f"           {label}: matches")
            else:
                print(f"           {label}: DIFFERS from the coverage of its epochs")
                failures += 1
    return 1 if failures else 0


def run(args: argparse.Namespace) -> int:
    root, filesystem = workbench.resolve_data_root(args.data_root)
    lengths = [args.epoch_length_s] if args.epoch_length_s else canonical.available_epoch_lengths(
        root, filesystem=filesystem
    )
    print(f"store root  : {root}")
    print(f"resolutions : {', '.join(f'{x} s' for x in lengths) or 'none'}")
    if not lengths:
        print("\nnothing to do: the store holds no epochs.")
        return 0
    refused = stale_refusal(root, lengths, filesystem)
    if refused:
        print(refused, file=sys.stderr)
        return 1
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
              "epochs table is finished (re-run the command that builds the store)")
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

    with run_marker.hold(root, command=_entry.command_line("coverage"), filesystem=filesystem):
        for length in lengths:
            started = time.monotonic()
            # One bar tick per shard: shards done, rate and time left.
            written = canonical.derive_coverage(
                root, epoch_length_s=length, overwrite=args.overwrite, filesystem=filesystem,
                shards=shards, progress=True,
            )
            state = canonical.canonical_table_state(root, "coverage", epoch_length_s=length, filesystem=filesystem)
            minutes = (time.monotonic() - started) / 60
            print(f"  {length:>5} s : wrote {len(written)} file(s) in {minutes:.1f} min; coverage is now {state}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """The runner's command line, one definition: the dashboard composes from it too."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", required=True, type=_entry.dataset_root,
                        help="Store root, local or gs://.")
    parser.add_argument("--epoch-length-s", type=int, default=None,
                        help="One resolution. Default: every resolution the store holds.")
    parser.add_argument("--shards", default=None, type=budget.shards_argument,
                        help="Restrict to these shards, e.g. '0-79' or '0-9,20'.")
    parser.add_argument("--apply", action="store_true",
                        help="Write. Without it the plan and its byte volume are printed and nothing is "
                             "read but footers (the OVERWRITE guard).")
    parser.add_argument("--overwrite", action="store_true",
                        help="Rewrite coverage files already present.")
    parser.add_argument("--verify", type=int, nargs="?", const=VERIFY_SHARDS, default=None, metavar="N",
                        help=f"Read-only: rebuild a spread sample of N shards (default {VERIFY_SHARDS}) "
                             "from the epochs and compare with the stored coverage.")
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
