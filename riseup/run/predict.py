"""Apply a pre-trained run's artifact to one split, and write its predictions.

    python -m riseup.run.predict --data-root data/my_study --run pretrain-<hash> --split pretrain_held_out

The third verb. It reads the named run's artifact --
weights, input spec, fitted normalisation -- and one split of the same
cohort, runs the run's own objective step over every window with no
gradient, and writes ``runs/predict-<hash>/predictions.parquet``: one row per
window and named output (``models/schema.py``), which ``riseup.analysis``
scores. The predict run's spec is the source run's plus the split and the
checkpoint, so applying one artifact to two splits is two runs, and applying
it twice to one split is refused as already done (exit 3; ``--overwrite-run``
discards it).

``--split`` is required: it changes every number in the table, and a
value-deciding parameter has no default. ``--checkpoint`` is the one agreed
exception: it defaults to ``artifact``, what the run shipped -- its
best-validation weights when it validated -- because predicting from a run
means using what it produced. ``--checkpoint last`` applies the weights the run
ended on instead. Either way the choice is in the predict run's id.

Examples
--------

    # What would be read and written, reading nothing.
    python -m riseup.run.predict --data-root data/my_study --run pretrain-0123456789abcdef \\
        --split pretrain_held_out --dry-run

    # The weights the run ended on, rather than the ones it shipped.
    python -m riseup.run.predict --data-root data/my_study --run pretrain-0123456789abcdef \\
        --split pretrain_held_out --checkpoint last

Why it counts bytes
-------------------

Reading a split reads every shard holding one of its participants, whole.
The runner states that volume before the first read and
refuses above the budget without ``--force-full-read``.

What it does not do
-------------------

It computes no scientific metric and joins no label: a predictions table
carrying its own truth would freeze one labelling into an artifact that
``analysis`` is supposed to re-score under several. It
writes into the data root, where everything is individual-level.
"""

from __future__ import annotations

import argparse
import sys

# isort: off
from riseup.models import openmp

openmp.load_torch_first()  # before riseup.preprocessing, which loads skdh
# isort: on

from riseup.preprocessing.io import budget, run_marker, workbench
from riseup.run import _entry

resolve = workbench.resolve_data_root
human = budget.human


def run(args: argparse.Namespace) -> int:
    try:
        root, filesystem = resolve(args.data_root)
    except Exception as error:  # noqa: BLE001 -- the message is the product
        print(f"could not resolve the dataset folder: {error}", file=sys.stderr)
        return 2
    missing = _entry.refuse_missing_folder(root, filesystem)
    if missing is not None:
        return missing

    from riseup.models import predict as verb
    from riseup.models import pretrain as pretrain_verb
    from riseup.models.io import runs
    from riseup.preprocessing.outcomes import splits
    from riseup.preprocessing.io import paths

    base, base_filesystem = (root, filesystem) if not args.output_dir else paths.resolve(args.output_dir)

    try:
        planned = verb.plan(
            root, args.run, split=args.split, checkpoint=args.checkpoint, output_dir=args.output_dir
        )
    except (FileNotFoundError, ValueError) as error:
        print(f"bad configuration: {error}", file=sys.stderr)
        return 2
    except verb.SourceNotComplete as error:
        print(f"\nREFUSED: {error}", file=sys.stderr)
        return 1

    directory = runs.run_dir(base, planned.run_id)
    state = runs.run_state(directory, filesystem=base_filesystem)

    def counted(n: int) -> str:
        return f"{n:,}"

    train_config = planned.source_manifest["train_config"]
    print(f"dataset folder   : {root}")
    print(f"reading          : {'local root' if filesystem is None else 'remote store'}")
    print(
        f"source run       : {args.run} -- {train_config['model']} {train_config['model_params']} "
        f"under {train_config['objective']}, {args.checkpoint} weights"
    )
    print(
        f"split            : {args.split}, {counted(len(planned.planned.parts[args.split]))} "
        f"participants of {counted(len(planned.planned.shard_index))}"
        + ("  (the people held out from pre-training)" if args.split == splits.PRETRAIN_HELD_OUT else "")
    )
    print(
        f"run              : {planned.run_id}  ({state}"
        + {
            "absent": ")",
            "complete": "; --overwrite-run discards it)",
            "resumable": "; redone from the start)",
            "running": "; held by a live process)",
        }[state]
    )
    if state == "complete" and not args.overwrite_run and not args.dry_run:
        print(
            f"\nrun {planned.run_id} is already complete at {directory}.\nRefusing rather than "
            "silently redoing it. Pass --overwrite-run to discard it.",
            file=sys.stderr,
        )
        return _entry.EXIT_ALREADY_COMPLETE

    to_read = budget.estimate_read_bytes(
        root,
        n_selected=planned.n_shards_read,
        n_total=planned.planned.n_shards,
        table="epochs",
        filesystem=filesystem,
    )
    print(
        f"epochs read      : {'unpriced' if to_read is None else '~' + human(to_read)} -- "
        f"{planned.n_shards_read} shard read(s), once."
    )
    refused = budget.refusal(
        to_read,
        force=args.force_full_read,
        budget=budget.budget_from_args(args),
        hint="python -m riseup.run.predict ... --force-full-read",
        root=root,
    )
    if refused:
        print(f"\n{refused}", file=sys.stderr)
        return 2

    if args.dry_run:
        print(f"\n--dry-run: nothing read, nothing written. The run would go to {directory}.")
        return 0

    try:
        # Registered as reading the dataset for the whole run (io/run_marker): exit 4 while a run writes what it
        # reads, and no such run starts meanwhile.
        with run_marker.reading(root, command=_entry.command_line("predict"), run_directory=directory,
                                reads=pretrain_verb.dataset_reads(planned.planned), filesystem=filesystem):
            manifest = verb.predict(
                planned,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                device=args.device,
                output_dir=args.output_dir,
                overwrite_run=args.overwrite_run,
                command=_entry.command_line("predict"),
                byte_budget=budget.budget_in_force(args),
            )
    except pretrain_verb.RunComplete as error:
        print(f"\n{error}", file=sys.stderr)
        return _entry.EXIT_ALREADY_COMPLETE
    except (ValueError, FileNotFoundError) as error:
        print(f"\nREFUSED: {error}", file=sys.stderr)
        return 1

    print(
        f"\nrun              : {manifest['run_id']}  ({manifest['status']})"
        f"\nwritten to       : {manifest['run_dir']}"
        f"\nwindows          : {manifest['n_windows'] - manifest['n_windows_unscored']:,} scored"
        + (
            f" of {manifest['n_windows']:,}; {manifest['n_windows_unscored']:,} with nothing scored "
            "and no row"
            if manifest["n_windows_unscored"]
            else ""
        )
        + f"\noutputs          : {manifest['outputs']} ({manifest['output_kind']})"
    )
    _entry.report(
        run_id=manifest["run_id"], run_dir=manifest["run_dir"], n_rows=manifest["n_rows"],
        status=manifest["status"],
    )
    return 0


#: What ``--help`` ends with: usage examples, printed line for line (``_entry.ExamplesHelpFormatter``).
HELP_EXAMPLES: str = """examples:
  # What would be read and written; reads nothing.
  python -m riseup.run.predict --data-root data/my_study --run pretrain-0123456789abcdef \\
      --split pretrain_held_out --dry-run

  # The run's predictions on the people held out from pre-training.
  python -m riseup.run.predict --data-root data/my_study --run pretrain-0123456789abcdef \\
      --split pretrain_held_out"""


def build_parser() -> argparse.ArgumentParser:
    from riseup.models import predict as verb
    from riseup.models.train import config as train_config

    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        epilog=HELP_EXAMPLES,
        formatter_class=_entry.ExamplesHelpFormatter,
    )
    store = parser.add_argument_group("store")
    store.add_argument(
        "--data-root", required=True, type=_entry.dataset_root,
        help="The dataset folder: a local path or a gs:// URI.",
    )
    store.add_argument(
        "--output-dir", default=None,
        help="Where runs/ is: a path or a gs:// URI. Default: the dataset root.",
    )

    source = parser.add_argument_group("source")
    source.add_argument("--run", required=True, metavar="RUN_ID", help="The pre-trained run to apply.")
    source.add_argument(
        "--split", required=True, choices=verb.PRETRAIN_SETS,
        help="Which participants to score: the split's pre-training set (pretrain_fit), its pre-training selection "
        "set (pretrain_select) or the people held out from pre-training (pretrain_held_out). Required: it changes "
        "every number.",
    )
    source.add_argument(
        "--checkpoint", default="artifact", choices=verb.CHECKPOINTS,
        help="artifact (default): what the run shipped, its best-validation weights when it "
        "validated. last: the weights it ended on.",
    )

    loader = parser.add_argument_group("loader")
    loader.add_argument("--batch-size", type=int, default=64)
    loader.add_argument("--num-workers", type=int, default=0)
    loader.add_argument("--device", choices=list(train_config.DEVICES), default="auto")

    run_group = parser.add_argument_group("run")
    run_group.add_argument(
        "--overwrite-run", action="store_true",
        help="Discard a complete prediction run of this specification and redo it.",
    )
    run_group.add_argument("--dry-run", action="store_true", help="Plan and price the read; read nothing.")
    budget.add_budget_arguments(run_group)
    return parser


def get_args(argv: list[str] | None = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    return _entry.run_main("predict", run, get_args, argv)


if __name__ == "__main__":
    raise SystemExit(main())
