"""Compare a finished clustering with a label file chosen afterwards.

A clustering of everyone reads no label file when it runs. This command reads
the clusters it recorded beside any label file of categories in the dataset
folder, trains nothing, and keeps the comparison as a record of its own under
analysis/. The clustering's own record does not change.

--sampling says how the label file's people were chosen, which decides what
the comparison can read:

  case-control  by their category: how each category spreads over the
                clusters, and odds ratios against a reference category
  population    drawn from the population: AMI and ARI, two scores of
                agreement, over everyone read
  column        only the people a column of the clustering's split marks were
                drawn from the population: AMI and ARI over them

No score is printed: read them on the dashboard's Results tab, or in Python
with riseup.experiments.read_cluster_comparison. The same comparison asked
again exits 3, and --overwrite writes it again.
"""

# For developers (the docstring above is the command's --help description, shown as written):
#
# Compare a recorded clustering with a label file chosen afterwards, and keep the result.
#
#     python -m riseup.run.compare_clusters --data-root <root> --experiment-id ex-<16 hex> \
#         --labelling <name> --sampling {case-control,population,column} \
#         [--sampling-column COL --sampling-value V [--sampling-value V ...]] [--reference-category CAT]
#
# A clustering of everyone reads no label file when it runs, so it never says how
# anyone was chosen. This reads its clusters, as its record scored them, against
# any label file of categories on the root, refitting nothing
# (``riseup.experiments.cluster_comparisons``), and asks how **that file's**
# people were chosen (``--sampling``):
#
# - ``case-control``: by category. AMI and ARI depend on the mix of categories, so
#   they are not read; each category's distribution over the clusters and each
#   cluster's odds ratio against a reference category (``--reference-category``,
#   by default the first in the file's order) are, with their intervals;
# - ``population``: drawn from the population; AMI and ARI are read on everyone
#   read, with their people-resampling intervals;
# - ``column``: the people a column of the clustering's split marks
#   (``--sampling-column``, one ``--sampling-value`` per value, read as the
#   column's type); AMI and ARI are read on them.
#
# The comparison is its own record, ``<data-root>/analysis/cc-<16 hex>/record.json``
# (``analysis.io.results``): it names the clustering, the label file and its
# version, the answer, and holds every model's reading. It chooses nothing, and
# nothing in the experiment's own record or under ``runs/`` changes. The same
# comparison asked again exits 3 (``--overwrite`` writes it again); a label file
# rewritten since is another comparison. Of two launches of one comparison at
# once, the one that comes to write second finds the record written and exits 3
# too; only two writing at the same instant both write it, the same record of the
# same question.
#
# Exit codes: 0 written (or a dry run, a recorded comparison's included), 1
# refused (one line on stderr starting ``REFUSED: ``), 2 bad arguments or over
# the byte budget, 3 already recorded (``--overwrite`` writes it again), 143
# stopped.
#
# What it writes
# --------------
# One record under ``<data-root>/analysis/``: exact counts of people, aggregates
# over individual-level data, never exported as they are (the researcher floors
# them at export, as every ``analysis/`` record).

from __future__ import annotations

import argparse
import sys

from riseup.models import openmp


def _traceback(args: argparse.Namespace) -> None:
    if getattr(args, "debug", False):
        import traceback

        traceback.print_exc()


def _print_plan(planned) -> None:
    from riseup.preprocessing.io import budget

    found, funnel = planned.clusters, planned.funnel
    side = found.scored_on or "each outer round's evaluate part"
    print(f"root             : {planned.root}")
    print(f"clustering       : {found.analysis_id} ({found.protocol}; read on {side})")
    print(f"label file       : {planned.labelling.name} ({planned.labelling.mode} mode, "
          f"{planned.labelling.label_source_version})")
    sampling = planned.sampling
    if planned.reference_category is not None:
        sampling += f"; odds ratios against {planned.reference_category!r}"
    elif isinstance(planned.representative, dict):
        sampling += f"; {planned.representative['column']} in {planned.representative['values']}"
    print(f"sampling         : {sampling}")
    print(f"people           : {funnel['in_file']:,} in the file, {funnel['clustered']:,} assigned on the side read, "
          f"{funnel['on_side']:,} of the file's among them")
    if planned.left_out:
        print(f"not compared     : {', '.join(planned.left_out)} (permutation controls)")
    print(f"comparison       : {planned.comparison_id} ({planned.state}) under {planned.directory}")
    print(f"read             : ~{budget.human(planned.bytes_to_read)} (the label file and the rounds' predictions)")


def _report(planned, **extra) -> None:
    """The outcome record (``run._entry.report``): the id, its state, the funnel and the bytes read; ``extra``
    adds to or replaces them (``written_to``, and ``state`` once written)."""
    from riseup.run import _entry

    _entry.report(**{"comparison_id": planned.comparison_id, "state": planned.state, "funnel": dict(planned.funnel),
                     "bytes_to_read": int(planned.bytes_to_read), **extra})


def run(args: argparse.Namespace) -> int:
    from riseup.analysis.io import results
    from riseup.experiments import cluster_comparisons
    from riseup.preprocessing.io import budget, workbench
    from riseup.run import _entry

    try:
        root, filesystem = workbench.resolve_data_root(args.data_root)
    except Exception as error:  # noqa: BLE001 -- the message is the product
        _traceback(args)
        print(f"could not resolve the dataset folder: {error}", file=sys.stderr)
        return 2
    missing = _entry.refuse_missing_folder(root, filesystem)
    if missing is not None:
        return missing
    try:
        planned = cluster_comparisons.plan_cluster_comparison(
            root, args.experiment_id, args.labelling, sampling=args.sampling, sampling_column=args.sampling_column,
            sampling_values=args.sampling_value, reference_category=args.reference_category, filesystem=filesystem,
            byte_budget=budget.budget_from_args(args), force_full_read=args.force_full_read)
    except cluster_comparisons.ComparisonRefused as error:
        _traceback(args)
        print(f"\nREFUSED: {error}", file=sys.stderr)
        return 1
    except ValueError as error:  # bad arguments, and the reads over the byte budget (budget.OverBudget)
        _traceback(args)
        print(f"\n{error}", file=sys.stderr)
        return 2
    _print_plan(planned)
    if args.dry_run:
        print("\n--dry-run: nothing compared, nothing written.")
        _report(planned)
        return 0
    if planned.state == "complete" and not args.overwrite:
        print(f"\ncluster comparison {planned.comparison_id} is already recorded under {planned.directory}. Refusing "
              "rather than silently redoing it; --overwrite writes it again.", file=sys.stderr)
        _report(planned)
        return _entry.EXIT_ALREADY_COMPLETE
    try:
        record, directory = cluster_comparisons.compare_clusters(planned, overwrite=args.overwrite)
    except results.ClusterComparisonExists:  # written by another launch since the plan was made
        print(f"\ncluster comparison {planned.comparison_id} was recorded under {planned.directory} while this one "
              "ran; --overwrite writes it again.", file=sys.stderr)
        _report(planned, state="complete")
        return _entry.EXIT_ALREADY_COMPLETE
    except ValueError as error:
        _traceback(args)
        print(f"\nREFUSED: {error}", file=sys.stderr)
        return 1
    read = {r["fold"] for r in record["readings"]}
    print(f"\nreadings         : {len(record['readings']):,} (every model, {len(read):,} fold(s))")
    print(f"written to       : {directory}")
    _report(planned, state="complete", written_to=str(directory))
    return 0


#: What ``--help`` ends with: usage examples, printed line for line (``_entry.ExamplesHelpFormatter``).
HELP_EXAMPLES: str = """examples:
  # What would be compared, who would be read, what it would cost; writes nothing.
  python -m riseup.run.compare_clusters --data-root my-study --experiment-id ex-0123456789abcdef --labelling diagnosis --sampling case-control --dry-run

  # The same comparison, recorded.
  python -m riseup.run.compare_clusters --data-root my-study --experiment-id ex-0123456789abcdef --labelling diagnosis --sampling case-control"""


def build_parser() -> argparse.ArgumentParser:
    from riseup.experiments import cluster_comparisons
    from riseup.preprocessing.io import budget
    from riseup.run import _entry

    parser = argparse.ArgumentParser(description=_entry.help_description(__doc__, "compare_clusters"),
                                     epilog=HELP_EXAMPLES,
                                     formatter_class=_entry.ExamplesHelpFormatter)
    store = parser.add_argument_group("the dataset folder")
    store.add_argument("--data-root", required=True, type=_entry.dataset_root,
                       help="The dataset folder the clustering was recorded on, which holds the label file: a local "
                            "path or a gs:// address.")
    what = parser.add_argument_group("what is compared")
    what.add_argument("--experiment-id", required=True, metavar="ex-<16 hex>",
                      help="The clustering experiment, by the id its record bears.")
    what.add_argument("--labelling", required=True, metavar="NAME",
                      help="The label file of categories to compare its clusters with, labels/NAME.parquet; not the "
                           "clustering's own label file.")
    sampled = parser.add_argument_group("how the label file's people were chosen")
    cluster_comparisons.add_sampling_arguments(sampled)
    sampled.add_argument("--reference-category", default=None, metavar="CATEGORY",
                         help="With --sampling case-control: the category every other is compared with in the odds "
                              "ratios (default: the first in the file's order that someone read holds).")
    operations = parser.add_argument_group("running")
    operations.add_argument("--overwrite", action="store_true",
                            help="Write a comparison already recorded again instead of refusing (exit 3).")
    operations.add_argument("--dry-run", action="store_true",
                            help="Check everything, count the people and say how much would be read; write nothing.")
    operations.add_argument("--debug", action="store_true", help="Print the traceback of an error beside its message.")
    budget.add_budget_arguments(operations)
    return parser


def get_args(argv: list[str] | None = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    # Planning a clustering again may load a network's torch: torch loads before riseup.preprocessing (skdh) on macOS.
    openmp.load_torch_first()
    from riseup.run import _entry

    return _entry.run_main("compare_clusters", run, get_args, argv)


if __name__ == "__main__":
    raise SystemExit(main())
