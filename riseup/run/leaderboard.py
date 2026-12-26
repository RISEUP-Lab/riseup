"""Print what every experiment on one question found.

A question is one task asked of one split's people. Its folder under runs/,
the task folder, gathers every experiment that asks it: give that folder's
name to --task. Two tables are printed, read from the records under analysis/:

  the task view    each model's best score on the model-selection set across
                   those experiments, with the setting and the experiment it
                   came from, and how many settings the model tried in all
  the experiments  each experiment, with the choice it made

A best score picked from many settings looks better than it is, which is why
the settings are counted. Scores under two protocols, or on two targets, are
not comparable. Nothing is written in the dataset folder; --out also saves the
two tables in a folder of yours.
"""

# For developers (the docstring above is the command's --help description, shown as written):
#
# Print a task node's leaderboards: every learner's winner across the experiments recorded on it.
#
#     python -m riseup.run.leaderboard --data-root data/my_study --task task-mood-0123456789abcdef
#     python -m riseup.run.leaderboard --data-root data/my_study --task task-mood-0123456789abcdef --out views/
#
# A **task node** is a directory under the root's ``runs/``
# (``task-<labelling>-<16 hex>``): one task's data on one split's people, the
# first level of the run tree (``models.io.runs``). Every experiment that asks
# that task of that split fits its rounds below it, so the node gathers them.
# This runner prints two views of it, read from the experiment records under
# ``analysis/`` and the node's directory listings:
#
# - **the task view** (``analysis.leaderboard.task_view``): one row per learner
#   (a registered model and its inputs), per protocol and target -- its best
#   selection score across the experiments, the setting and experiment it came
#   from, and how many distinct settings the learner has tried on the node in
#   total, each of which adds to the optimism of the best. Scores
#   of two protocols or two targets are never compared;
# - **the experiments** (``analysis.leaderboard.experiments_view``): each
#   experiment recorded on the node with its overall choice. A novelty
#   experiment's is one rung across detectors, while each detector is read on
#   its own choice, and is printed with that label
#   (``models.novelty.experiment.ACROSS_DETECTORS``), here and on its learner's
#   row of the task view.
#
# It displays: each experiment's own winner stays its kept model.
#
# ``--out DIR`` also writes the two views as tables, ``task_view.parquet`` and
# ``experiments.parquet``, creating the directory; an existing file is refused
# unless ``--overwrite``. Neither the printout nor the tables carry a disclosure
# floor: every number is exact, and whether one may leave a governed
# environment is the researcher's judgement at export.
#
# Read-only on the dataset root: it writes nothing there and holds no run
# marker. Exit codes: 0 done, 1 no such task node, 2 bad arguments or root, 3 a
# view file exists under ``--out`` (``--overwrite`` replaces it).

from __future__ import annotations

import argparse
import pathlib
import sys

from riseup.run import _entry

#: The files ``--out`` writes, one per view.
VIEW_FILES: dict[str, str] = {"task_view": "task_view.parquet", "experiments": "experiments.parquet"}


def _number(value) -> str:
    return "-" if value is None or value != value else f"{value:.3f}"


def _across_detectors(experiments) -> dict[str, str]:
    """The label after each novelty experiment's overall choice, by id (the experiments view's ``task_kind``): one
    rung across detectors, while each detector is read on its own choice
    (``models.novelty.experiment.ACROSS_DETECTORS``). Any other experiment's choice is its own, unlabelled."""
    from riseup.models import schema
    from riseup.models.novelty.experiment import ACROSS_DETECTORS

    return {str(row.analysis_id): f" ({ACROSS_DETECTORS})" for row in experiments.itertuples(index=False)
            if isinstance(row.task_kind, str) and row.task_kind == schema.NOVELTY}


def _print_views(task, experiments, task_node: str) -> None:
    across = _across_detectors(experiments)
    print(f"task node        : {task_node}")
    print(f"experiments      : {len(experiments)} recorded on it")
    for row in experiments.itertuples(index=False):
        inner = f" (inner {row.inner})" if isinstance(row.inner, str) else ""
        if not isinstance(row.target, str):  # a descriptive experiment: nothing chosen
            print(f"  {row.analysis_id}  {row.protocol}: {row.selection_data} ({row.n_rungs} rungs)")
            continue
        chosen = row.chosen if isinstance(row.chosen, str) else "none"
        label = across.get(str(row.analysis_id), "") if isinstance(row.chosen, str) else ""
        print(f"  {row.analysis_id}  {row.protocol}{inner}, {row.target} at {row.level}: overall choice "
              f"{chosen}{label} {_number(row.score)} on {row.selection_data} ({row.n_rungs} rungs)")
    print("task view        : each learner's best selection score across them, per protocol and target")
    for (protocol, inner, target, level), group in task.groupby(["protocol", "inner", "target", "level"],
                                                               sort=False, dropna=False):
        inner_text = f", inner {inner}" if isinstance(inner, str) else ""
        if not isinstance(target, str):  # descriptive: listed, no score, nothing chosen
            print(f"  {protocol} (nothing chosen, nothing held out):")
            for row in group.itertuples(index=False):
                print(f"    {row.learner}  {row.role:<9}  setting {row.setting}  in {row.analysis_id} (rung {row.rung})")
            continue
        print(f"  {protocol}{inner_text}, {target} at {level}:")
        controls = False
        for row in group.itertuples(index=False):
            if row.role == "control" and not controls:
                print("    permutation controls, shown and never ranked among the learners:")
                controls = True
            setting = row.setting if isinstance(row.setting, str) else "-"
            if protocol == "nested_cv":  # the score is the rounds' own picks' mean; the setting the kept one's
                setting += f" (its own {target} {_number(row.setting_score)})"
            print(f"    {row.learner}  {row.role:<9}  {target} {_number(row.score)}  setting {setting}  "
                  f"settings tried {row.n_settings}  in {row.analysis_id} (rung {row.rung}"
                  + (f", its overall choice{across.get(str(row.analysis_id), '')}" if row.chosen_overall else "")
                  + f"; {row.n_experiments} experiment(s))")


def run(args: argparse.Namespace) -> int:
    from riseup.analysis import leaderboard
    from riseup.preprocessing.io import paths, workbench

    try:
        root, filesystem = workbench.resolve_data_root(args.data_root)
    except Exception as error:  # noqa: BLE001 -- the message is the product
        print(f"could not resolve the dataset folder: {error}", file=sys.stderr)
        return 2
    missing = _entry.refuse_missing_folder(root, filesystem)
    if missing is not None:
        return missing
    out = None
    if args.out is not None:
        if isinstance(paths.as_location(args.out), str):  # a URI, not a local path
            print(f"--out names a local directory; got {args.out!r}", file=sys.stderr)
            return 2
        out = pathlib.Path(args.out)
        present = [name for name in VIEW_FILES.values() if (out / name).exists()]
        if present and not args.overwrite:
            print(f"{out} already holds {present}; --overwrite replaces them", file=sys.stderr)
            return _entry.EXIT_ALREADY_COMPLETE
    try:
        task = leaderboard.task_view(root, args.task, filesystem=filesystem)
        experiments = leaderboard.experiments_view(root, args.task, filesystem=filesystem)
    except ValueError as error:
        print(f"bad argument: {error}", file=sys.stderr)
        return 2
    except FileNotFoundError as error:
        print(f"REFUSED: {error}", file=sys.stderr)
        return 1
    _print_views(task, experiments, args.task)
    written = []
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        for name, table in (("task_view", task), ("experiments", experiments)):
            target = out / VIEW_FILES[name]
            table.to_parquet(target, index=False)
            written.append(str(target))
        print(f"written          : {', '.join(written)}")
    _entry.report(task_node=args.task, n_experiments=int(len(experiments)), n_learner_rows=int(len(task)),
                  written=written)
    return 0


#: What ``--help`` ends with: usage examples, printed line for line (``_entry.ExamplesHelpFormatter``).
HELP_EXAMPLES: str = """examples:
  # Print the two tables.
  python -m riseup.run.leaderboard --data-root my-study --task task-mood-0123456789abcdef

  # Save them too, in the folder views/.
  python -m riseup.run.leaderboard --data-root my-study --task task-mood-0123456789abcdef --out views/"""


def build_parser() -> argparse.ArgumentParser:
    """The runner's command line, one definition."""
    parser = argparse.ArgumentParser(description=_entry.help_description(__doc__, "leaderboard"), epilog=HELP_EXAMPLES,
                                     formatter_class=_entry.ExamplesHelpFormatter)
    parser.add_argument("--data-root", required=True, type=_entry.dataset_root,
                        help="The dataset folder: a local path or a gs:// address.")
    parser.add_argument("--task", required=True, metavar="NODE",
                        help="The task folder's name under runs/: task-<label file>-<16 hex>; for a clustering, "
                             "task-<label file>.clustering-<16 hex>, or task-clustering-<16 hex> if it reads no "
                             "label file.")
    parser.add_argument("--out", default=None, metavar="DIR",
                        help="Also write the two tables into this local folder, created if absent: task_view.parquet "
                             "and experiments.parquet.")
    parser.add_argument("--overwrite", action="store_true", help="Replace the files already under --out.")
    return parser


def get_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse ``argv`` into the runner's arguments."""
    args = build_parser().parse_args(argv)
    if args.overwrite and args.out is None:
        build_parser().error("--overwrite replaces the files --out writes: give --out with it")
    return args


def main(argv: list[str] | None = None) -> int:
    """Console entry point: parse ``argv`` and run. Returns the exit code."""
    return _entry.run_main("leaderboard", run, get_args, argv)


if __name__ == "__main__":
    raise SystemExit(main())
