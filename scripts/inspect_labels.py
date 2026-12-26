"""Report what a dataset root's supplied label table contains. Reads no signal.

The cheap question, answered cheaply: *which labelling mode does this cohort
declare, what states does it use, and what will the timeline cost to build?*
Inspecting a label vocabulary should not require opening an epoch table, and
this script never does -- it reads ``participants.{tsv,csv,parquet}`` and
nothing else.

That is why it is a script of its own rather than a flag on
``run_windowing.py``: the sweep imports the whole windowing stack and is priced
in gigabytes, and a question this small must not be answered by a tool that
expensive. ``io/tree.py`` exists for the same reason on
the store side.

It writes nothing. ``labeling.label_vocabulary_report`` returns a dict and no
module in ``riseup/`` persists it; ``--json`` prints it
for a caller that wants to redirect it somewhere.

Examples
--------
::

    uv run python scripts/inspect_labels.py --data-root data/my_study
    uv run python scripts/inspect_labels.py --data-root data/my_study --json > labels.json

Disclosure
----------
Every count is exact, as :func:`labeling.label_vocabulary_report` returns it: a
count seen in the environment the data lives in is not an export. No
participant identifier is ever printed.

Exit codes
----------
``0`` the root's label table was read and reported (mode ``none`` included --
an unlabelled cohort is legitimate, not an error). ``1`` the file is missing,
malformed, or its label columns are incoherent.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

# Import through the package so a checkout without an editable install still
# runs, matching every other script in this directory.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from riseup.preprocessing import labeling, schema  # noqa: E402
from riseup.preprocessing.io import paths  # noqa: E402
from riseup.preprocessing.tables import participants as participants_table  # noqa: E402
from riseup.run import _entry  # noqa: E402

#: Refuse a timeline longer than this unless told otherwise. Twenty years is
#: already generous for a wearable cohort; a mistyped century is the usual
#: reason to exceed it, and the array is dense so it is expensive as well as
#: wrong.
DEFAULT_MAX_TIMELINE_DAYS: int = 7_300


def report(args: argparse.Namespace) -> int:
    # `--data-root` is required here, so the generic resolver is enough: a
    # gs:// root comes back beside its filesystem, a local one beside None.
    root, filesystem = paths.resolve(args.data_root)

    # Under --json, stdout must carry the JSON document and nothing else, so
    # `--json > labels.json` produces a parseable file. Everything human goes to
    # stderr, where it is still visible on a terminal.
    def say(*parts):
        print(*parts, file=sys.stderr if args.json else sys.stdout)

    issues = participants_table.validate_participants_file(
        root, filesystem=filesystem
    )
    if issues:
        say(f"participants table at {root} does not conform:")
        for issue in issues:
            say(f"  - {issue}")
        return 1

    frame = participants_table.read_participants(root, filesystem=filesystem)
    try:
        mode = labeling.detect_label_mode(frame)
    except schema.SchemaError as exc:
        say(f"label columns are incoherent:\n  - {exc}")
        return 1

    say(f"root        : {root}")
    say(f"rows        : {len(frame):,}")
    say(f"label mode  : {mode}")

    if mode == "none":
        # Not an error. An unlabelled cohort is exactly what a self-supervised
        # run consumes, and saying so plainly is the point of the check.
        say(
            "\nThis cohort supplied no labels. That is legitimate: the "
            "preprocessing output is\nidentical either way, and a "
            "self-supervised run needs none. Skip the label join."
        )
        return 0

    if mode == "session":
        say(
            "\nSession mode labels a whole deployment, so building the timeline "
            "needs coverage\nblocks for the dates and reports no transitions "
            "(nothing says when the state\nchanged between two deployments). "
            "Not built here -- that would need the epoch table."
        )
        return 0

    say(f"allocation  : {labeling.describe_label_allocation(frame)}")

    timeline = labeling.build_label_timeline(
        frame, max_timeline_days=args.max_timeline_days
    )
    summary = labeling.label_vocabulary_report(timeline)

    if args.json:
        # The one deliberate `print`: the JSON document is the stdout payload.
        print(json.dumps(summary, indent=2, default=str))
        return 0

    say(f"source      : {summary['label_source_version']}")
    say(f"participants: {summary['n_participants']:,}")
    say(f"day slots   : {summary['n_day_slots']:,}")
    say(
        f"unlabelled  : {summary['unlabelled_days']:,} days "
        f"({summary['unlabelled_fraction']:.1%})"
    )
    say(f"transitions : {summary['n_transitions']:,}")

    say("\nvocabulary (code -> state, participants, days):")
    for state, code in summary["vocabulary"].items():
        counts = summary["per_state"][state]
        say(
            f"  {code:>3}  {state:<24} "
            f"{counts['n_participants']!s:>8} participants  "
            f"{counts['n_days']!s:>10} days"
        )

    if summary["near_duplicate_states"]:
        # Loud, because this one is silently wrong rather than noisily broken:
        # two spellings become two states and every n_states_in_window is off.
        say("\n!! near-duplicate state names -- these are counted separately:")
        for warning in summary["near_duplicate_states"]:
            say(f"     {warning}")

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--data-root",
        required=True,
        type=_entry.dataset_root,
        help="Dataset root holding participants.{tsv,csv,parquet}, e.g. data/my_study.",
    )
    parser.add_argument(
        "--max-timeline-days",
        type=int,
        default=DEFAULT_MAX_TIMELINE_DAYS,
        help=f"Refuse a participant timeline longer than this. Default "
             f"{DEFAULT_MAX_TIMELINE_DAYS:,} (~20 years).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the report as JSON instead of a table.",
    )
    return parser


def main(argv=None) -> int:
    return report(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
