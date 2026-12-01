#!/usr/bin/env python
"""Materialize the EmbracePlus root: date-major Avro -> the segment index.

The driver for ``datasets/eplus/materialize``, the step that makes the recordings
cheap to read. It runs **once per project**, takes minutes (~4 on 8 cores), and is
resumable: a code's part exists only once that code was decoded to completion, so
a killed run picks up at the code it died on.

    inventory     one listing of sourcedata/, no file opened -> the byte volume
        |
    scan          decode every pending code's Avro files in a process pool,
        |         one part per code under cache/segments/parts/
    cut           deployments from the data's own contiguity   (--gap-hours)
        |
    join          participants.parquet onto the deployments     (--join-tolerance-days)
        |
    manifest      cache/_MANIFEST, written last from what was actually written

The two value parameters are **required and have no default**, because each
decides what a row *is*: the cut threshold decides how many deployments exist
and the join tolerance decides whose they are. Both are recorded in the
manifest, and an index built with other values reads as STALE and is refused
rather than reused -- rebuild it deliberately with ``--overwrite``. So does an
index built from another listing of the root (a file count that differs) or
against another participants file (its bytes' hash differs).

The byte volume is stated before the decode and is **not** refused: the scan
reads the whole root by design, and this is a local root, not cloud storage.

Usage:

    python -m riseup.run.eplus_materialize --data-root <root> --gap-hours <hours> --join-tolerance-days <days> --dry-run
    python -m riseup.run.eplus_materialize --data-root <root> --gap-hours <hours> --join-tolerance-days <days> --workers 8
    python -m riseup.run.eplus_materialize --data-root <root> --gap-hours <hours> --join-tolerance-days <days> --status
    python -m riseup.run.eplus_materialize --data-root <root> --gap-hours <hours> --join-tolerance-days <days> --overwrite

Exit codes: 0 success, 1 the root or its participants file is unusable, or
the index is STALE and was refused (rerun with --overwrite), 2 bad arguments.
"""

import argparse
import sys
from pathlib import Path

from riseup.preprocessing.io import run_marker
from riseup.run import _entry
from riseup.preprocessing import schema
from riseup.preprocessing.datasets import get_root_check
from riseup.preprocessing.datasets.eplus import materialize
from riseup.preprocessing.io import budget


def print_inventory(inv: materialize.Inventory) -> None:
    """The byte statement, before anything is read."""
    print(
        f"  raw-data files   : {len(inv.files):,} Avro, {budget.human(inv.n_bytes)} on disk, "
        f"{len(inv.codes)} codes\n"
        f"  not indexed      : {inv.n_ignored:,} vendor biomarker/metadata files; "
        f"{len(inv.stray)} stray file(s) under raw_data/; "
        f"{len(inv.biomarker_only_dirs)} biomarker-only directories"
    )
    for path in inv.stray[:5]:
        print(f"      stray: {path}")


def print_summary(summary: dict) -> None:
    report = summary["report"]
    print(
        f"\n  {summary['n_segments']:,} segment rows over {summary['n_files']:,} files "
        f"({summary['n_codes_scanned']} of {summary['n_codes']} codes decoded this run)\n"
        f"  {summary['n_deployments']:,} deployments at gap_hours={report['gap_hours']}, "
        f"joined at {report['join_tolerance_days']} days:"
    )
    for state, row in report["deployments"].items():
        print(
            f"    {state:<17} {row['n_deployments']:>5} deployments  "
            f"{budget.human(row['n_bytes']):>10}  {row['hours']:>9.1f} h  "
            f"{row['n_ge_24h']:>4} of >=24 h"
        )
    print(
        f"  study file       : {report['n_visit_rows']} visit rows, "
        f"{report['n_visit_rows_matched']} matched, {report['n_visit_rows_unmatched']} unmatched "
        f"({report['n_visit_rows_without_folder']} with no folder on disk, "
        f"{report['n_visit_rows_without_serial']} with no usable serial, "
        f"{report['n_visit_rows_without_date']} with no usable date); "
        f"{report['n_participants_with_deployment']} of {report['n_participants']} participants "
        f"have a matched deployment\n"
        f"  codes on disk    : {report['n_codes_on_disk']}, of which "
        f"{len(report['codes_absent_from_participants'])} absent from the study file\n"
        f"  header checks    : {report['n_code_mismatches']} file(s) whose enrollment code differs "
        f"from the directory, {report['n_serial_mismatches']} whose recorded serial differs"
    )


def run(args: argparse.Namespace) -> int:
    """Entry point. Returns a process exit code."""
    root = Path(args.data_root)
    if not root.is_dir():
        print(f"error: no such data root: {root}", file=sys.stderr)
        return 2
    if args.gap_hours <= 0 or args.join_tolerance_days < 0:
        print("error: --gap-hours must be positive and --join-tolerance-days non-negative", file=sys.stderr)
        return 2

    print(f"data root : {root}\ngap_hours : {args.gap_hours}\njoin      : {args.join_tolerance_days} days")

    # The input gate before the decode: a root the join cannot use costs
    # seconds to refuse here and tens of minutes to discover after the scan.
    # The index itself is what this script builds, so its state is only a warning.
    compliance = get_root_check("eplus")(root)
    print(compliance.format())
    if not compliance.ok and not args.status:
        return 1

    try:
        inv = materialize.inventory(root)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print_inventory(inv)

    # Every parameter the manifest records is compared: the cut, the join, the
    # file count and the participants file's bytes. The gate passing is what
    # makes the participants file hashable; a --status query over a failing
    # root compares the rest.
    status, reason = materialize.status(
        root,
        gap_hours=args.gap_hours,
        join_tolerance_days=args.join_tolerance_days,
        inv=inv,
        check_participants=compliance.ok,
    )
    print(f"  index            : {status.value} -- {reason}")

    if args.status:
        manifest = materialize.read_manifest(root)
        if manifest is not None:
            print(
                f"  manifest         : {manifest.get('n_files'):,} files, "
                f"{manifest.get('n_segments'):,} segments, {manifest.get('n_deployments'):,} "
                f"deployments, built {manifest.get('built_at')} at git {manifest.get('git_sha')}"
                f"{' (dirty)' if manifest.get('git_dirty') else ''}"
            )
        return 0

    if args.dry_run:
        # Before the OVERWRITE guard: a dry run answers "what would happen" and
        # must never be stopped by the state it is asking about.
        print("  --dry-run: nothing decoded, nothing written.")
        return 0

    # From here the run changes the store, so it holds the dataset's run marker:
    # a second run on this dataset is refused until this one ends
    # (io/run_marker; exit code 4).
    with run_marker.hold(root, command=_entry.command_line('eplus_materialize'), filesystem=None):
        # The OVERWRITE guard, checked before any work starts.
        if args.overwrite:
            if materialize.clear(root):
                print("  --overwrite: cleared cache/")
        elif status is materialize.Status.CURRENT:
            print("  Nothing to do. Pass --overwrite to rebuild.")
            return 0
        elif status is materialize.Status.STALE:
            print(
                f"\n{'!' * 60}\n  REFUSING TO BUILD over a stale index\n\n  {reason}\n\n"
                "  A stale index already holds every part, so building over it does\n"
                "  nothing. Clear it deliberately, which is what actually rebuilds:\n"
                "      --overwrite\n"
                f"{'!' * 60}\n"
            )
            return 1

        try:
            summary = materialize.materialize(
                root,
                gap_hours=args.gap_hours,
                join_tolerance_days=args.join_tolerance_days,
                workers=args.workers,
                inv=inv,
            )
        except (FileNotFoundError, schema.SchemaError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1

        print_summary(summary)
        print(f"  Wrote {root / materialize.CACHE_DIR}/")
        return 0

def build_parser() -> argparse.ArgumentParser:
    """The runner's command line, one definition: the dashboard composes from it too."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--data-root", required=True, type=_entry.dataset_root,
        help="The dataset's folder (required): sourcedata/ holds the EmbracePlus Avro files."
    )
    parser.add_argument(
        "--gap-hours",
        type=float,
        required=True,
        help="A gap wider than this between consecutive files of one device starts a "
        "new deployment. Required: a cohort decision with no neutral value; recorded "
        "in the manifest.",
    )
    parser.add_argument(
        "--join-tolerance-days",
        type=float,
        required=True,
        help="A visit row further than this from a deployment's span is not attached to "
        "it. Required; recorded in the manifest.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Decode processes. Default: every CPU. 1 decodes inline.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete cache/ and rebuild. Without it a current index is left alone and a "
        "stale one stops the run.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List the root, state the byte volume and the index status, decode nothing.",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Report the index status and manifest, then stop.",
    )
    return parser


def get_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    return build_parser().parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Console entry point: parse ``argv`` and run. Returns the exit code.

    A stop (SIGTERM) unwinds cleanly, and a dataset another run is writing is
    refused with exit code 4 (``riseup.run._entry``).
    """
    return _entry.run_main('eplus_materialize', run, get_args, argv)


if __name__ == "__main__":
    raise SystemExit(main())
