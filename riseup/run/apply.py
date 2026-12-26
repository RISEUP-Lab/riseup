"""Apply a kept model to a dataset folder.

Writes the model's prediction for each window of the folder, under runs/, and,
where the folder holds the question's label file, prints the model's scores
over the people it may be scored on, each with its interval.

A kept model is the trained copy of a model that an experiment keeps. Name it
by the experiment's id and the model's name in its spec, or by the path of its
folder, the one that holds kept.json. For a model kept on another cohort,
--representative says how the people of this folder were recruited.

The windows are built from the folder's own coverage table, with no label file
and no split. A folder on which the model's numbers would mean something else
is refused, with the reason: one without the features the model reads, for
example. Start with --dry-run: it makes the same checks and writes nothing.
"""

# For developers (the docstring above is the command's --help description, shown as written):
#
# Apply a kept model to a dataset folder: its predictions on the folder's units, its scores where it has labels.
#
#     python -m riseup.run.apply --data-root <target root> --kept <reference> [--kept-root <root>]
#         [--representative {none,all}]
#
# A **kept model** is a round of the run tree holding a fitted model's weights and
# its record of purpose (``kept.json``; ``models/kept.py``): every experiment keeps
# each rung's deployable model (``single_split``'s refit, ``nested_cv``'s final
# round). ``--kept`` names one, as ``<analysis_id>/<rung>`` -- the experiment's id and
# the rung as its spec names it -- resolved on ``--kept-root`` (``--data-root`` when
# not given), or as the path of its round directory.
#
# The units are built from the kept task's unit definition over the target root's
# coverage table, **without a label file and without a split**; where the root
# holds the task's label file, the scored rows are written too. What would make
# the model's numbers mean something else is refused, naming it: another unit or
# level, a feature store absent or swept with other settings, other columns, a
# class the root's labels lack. A model kept on a ``gs://`` root is refused for
# any other root, before any bucket is touched. A kept ``skops`` file asking to
# trust a type outside RISE UP's list is refused, and nothing in it is built.
# ``models/apply.py`` says what, and why.
#
# The application is ``<data-root>/runs/apply-<h16>/`` -- ``manifest.json`` (the
# kept model, the decision rule it decides by, the counts), ``predictions.parquet``
# and, with labels, ``scored_rows.parquet`` -- written under its own run marker.
# One kept model applied to one root is one application, whichever form named it.
#
# When the application is written, its scores are printed, each with its interval, computed from the scored rows the
# run holds, nothing read back (``riseup.experiments.readers.score_written_application``, the rule
# ``riseup.experiments.read_application`` states them under; where the rows cannot be scored, the reason is printed and
# the command still exits 0, the application being complete), those needing a cut-off at the one the model was kept with, never chosen
# again here: on the model's own cohort over the people its experiment held out for evaluation only, on another cohort
# over everyone labelled, and over nobody without labels, the reason printed instead. Those depending on the mix of groups
# are read only where the people were drawn from the population: on the model's own cohort its study said whether they
# were; on another, ``--representative`` says it for this root's people (``none``: a number chosen for each group, as
# in a case-control study; ``all``: drawn from the population the question is about). It is required there where the
# root holds labels the model is scored against, recorded in the application and its id, and refused on the model's own
# cohort.
#
# Exit codes: 0 done, 1 refused (the reference, the inputs, the classes, a gs://
# root, an untrusted file, a model of online novelty detection), 2 bad arguments (``--representative`` missing where it
# is required, or given where it is not) or over the byte budget, 3 the
# application is already complete (``--overwrite`` writes it again), 4 another
# run is writing what it reads in the dataset folder, or another process is
# writing the application, 143 stopped.
#
# What it writes
# --------------
# One application under ``<data-root>/runs/``: individual-level predictions,
# never exported.

from __future__ import annotations

import argparse
import sys

from riseup.models import openmp


def _traceback(args: argparse.Namespace) -> None:
    if getattr(args, "debug", False):
        import traceback

        traceback.print_exc()


def _print_plan(planned) -> None:
    from riseup.models import kept as kept_mod
    from riseup.preprocessing.io import budget

    record = planned.kept.record
    units = planned.units
    task = planned.task
    print(f"dataset folder   : {planned.root}")
    print(f"kept model       : {planned.kept.reference}")
    print(f"  round          : {planned.kept.round_id} (on {planned.kept.root})")
    print(f"  model          : {record['learner']['model']} ({record['format']}), kept by a "
          f"{record['provenance'].get('protocol')} experiment on cohort {record['provenance'].get('cohort')!r}")
    rule = record["decision_rule"]
    if rule.get("rule") == "nearest_cluster":
        # A clustering model: its pooling and clusters; its positive cluster was identified
        # on the kept round's selection data, never on this root.
        identified = (f"positive cluster {rule['positive_cluster']} (identified on {rule['positive_cluster_from']})"
                      if rule.get("positive_cluster") is not None else "no positive cluster")
        print(f"  decides by     : the nearest of {rule['n_clusters']} clusters, the units pooled by "
              f"{rule['pool']!r} per {rule['level']}; {identified}")
    else:
        print(f"  decides by     : {_cutoff_text(rule)}, aggregation {rule['aggregation']!r} at level "
              f"{rule['level']!r}")
    print(f"units            : {len(units.units):,} units of "
          f"{int(units.units['participant_id'].nunique()):,} participants "
          f"(L={task.unit.length} step {task.unit.step_size} at {task.unit.epoch_length_s} s; no label file or split "
          "read for them)")
    if units.labelled is None:
        print(f"labels           : no label file {task.labelling!r} of the task's kind in this dataset folder: "
              "predictions only")
    elif task.target_kind != "classes":
        n = int(units.labelled["participant_id"].nunique())
        print(f"labels           : scored rows too, values of {n:,} participants")
    else:
        held = units.labelled.drop_duplicates(["participant_id", "target"])["target"].astype(str).value_counts()
        print("labels           : scored rows too, " + ", ".join(
            f"{int(held.get(c, 0)):,} {c}" for c in task.class_names) + " participants")
    if units.labelled is not None and rule.get("rule") != kept_mod.CLUSTER_RULE:
        # How the people here were recruited, which decides the scores depending on the mix of groups (item 6 of
        # models/apply.py): the kept study's answer on its own cohort, this folder's as given on another.
        if planned.same_cohort:
            print(f"recruitment      : the kept study's answer, representative "
                  f"{task.to_dict()['representative']!r} (this is its own cohort)")
        elif planned.recruitment is not None:
            print(f"recruitment      : --representative {planned.recruitment} (given for this dataset folder's "
                  "people)")
    if not planned.validated:
        # Without labels of the task's kind, an application's outputs are unvalidated pseudo-labels.
        print("validated        : false -- nothing here validates these outputs: they are unvalidated predictions "
              "(pseudo-labels), not results")
    if planned.same_cohort:
        print(f"note             : {planned.same_cohort}")
    # The domain the model was developed in against the target's: said, never refused.
    for warning in planned.domain.get("warnings", []):
        print(f"WARNING          : {warning}")
    for notice in planned.domain.get("notices", []):
        print(f"note             : {notice}")
    print(f"application      : {planned.directory} ({planned.state})")
    for name, n_bytes in planned.priced.items():
        print(f"  read {name:<40}: {'unpriced' if n_bytes is None else '~' + budget.human(n_bytes)}")


#: The policy a kept cut-off was set by, in the plan's words (``models.experiment._decision_threshold``); ``{level}`` is
#: the task's level, whose units a training share counts (``analysis.thresholds.train_prevalence_threshold``).
_CUTOFF_SOURCES: dict[str, str] = {
    "fixed": "fixed by its experiment",
    "train_prevalence": "the positive share among the {level}s it was fitted on",
    "tuned": "tuned on its selection data",
}


def _cutoff_text(rule) -> str:
    """The kept cut-off the application's scores are read at (``models.apply.kept_cutoff``), with where it came from
    where the rule says."""
    threshold = rule.get("threshold")
    if threshold is None:
        return "no cut-off (none was kept: no score needing one is read)"
    value = threshold.get("value") if isinstance(threshold, dict) else threshold
    source = _CUTOFF_SOURCES.get(threshold.get("policy")) if isinstance(threshold, dict) else None
    if source is not None:
        source = source.format(level=rule.get("level"))
    if source is not None and threshold.get("objective"):
        source = f"{source}, for {threshold['objective']!r}"
    return f"cut-off {float(value):.4g}" + (f" ({source})" if source else "") + ", never chosen again here"


def run(args: argparse.Namespace) -> int:
    from riseup.models import apply as apply_mod
    from riseup.models import kept as kept_mod
    from riseup.models.io import artifacts
    from riseup.models.tasks import support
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
    byte_budget = budget.budget_from_args(args)
    try:
        planned = apply_mod.plan(root, args.kept, kept_root=args.kept_root, representative=args.representative,
                                 filesystem=filesystem, byte_budget=byte_budget, force_full_read=args.force_full_read)
    except (kept_mod.KeptRefused, support.NotSupported) as error:
        _traceback(args)
        print(f"\nREFUSED: {error}", file=sys.stderr)
        return 1
    except apply_mod.RecruitmentError as error:  # --representative where the kept study's answer holds
        _traceback(args)
        print(f"\nREFUSED: {error}", file=sys.stderr)
        return 2
    except budget.OverBudget as error:  # the reads over the byte budget, or a read that cannot be priced
        _traceback(args)
        print(f"\n{error}", file=sys.stderr)
        return 2
    except ValueError as error:  # an argument that names nothing usable, such as a gs:// root with no filesystem
        _traceback(args)
        print(f"\n{error}", file=sys.stderr)
        return 2
    _print_plan(planned)
    if planned.needs_recruitment:
        print(f"\nREFUSED: {apply_mod.recruitment_needed_message(planned)}", file=sys.stderr)
        return 2
    try:
        # A kept network's device, refused before anything is read for it, the dry run included.
        apply_mod.check_device(planned, args.device, overwrite=args.overwrite)
    except RuntimeError as error:
        _traceback(args)
        print(f"\nREFUSED: {error}", file=sys.stderr)
        return 1
    if args.dry_run:
        print("\n--dry-run: nothing applied, nothing written.")
        # Whether a label file of the task's kind can validate the predictions, recorded so a reader can say so.
        _entry.report(run_id=planned.run_id, state=planned.state, validated=bool(planned.validated))
        return 0
    if planned.state == "complete" and not args.overwrite:
        print(f"\napplication {planned.run_id} is already complete under {planned.directory}. Refusing rather than "
              "silently redoing it; --overwrite writes it again.", file=sys.stderr)
        _entry.report(run_id=planned.run_id, state="complete")
        return _entry.EXIT_ALREADY_COMPLETE
    from riseup.models import experiment as experiment_mod
    from riseup.preprocessing.io import run_marker

    try:
        # Registered as reading the dataset for the whole run (io/run_marker): exit 4 while a run writes what it
        # reads (the tables, the task's label files and split, the kept model's feature sets), and no such run starts.
        reads = experiment_mod.dataset_reads(
            planned.task, features=(planned.kept.record.get("inputs") or {}).get("stores") or ())
        with run_marker.reading(root, command=_entry.command_line("apply"), run_directory=planned.directory,
                                reads=reads, filesystem=filesystem):
            application = apply_mod.run(planned, overwrite=args.overwrite, device=args.device,
                                        command=_entry.command_line("apply"), byte_budget=byte_budget,
                                        force_full_read=args.force_full_read)
    except budget.OverBudget as error:  # a read of the inputs over the byte budget
        _traceback(args)
        print(f"\n{error}", file=sys.stderr)
        return 2
    except (kept_mod.KeptRefused, artifacts.UntrustedModel, ValueError) as error:
        _traceback(args)
        print(f"\nREFUSED: {error}", file=sys.stderr)
        return 1
    n_scored = None if application.scored_rows is None else len(application.scored_rows)
    print(f"\npredictions      : {len(application.predictions):,} rows"
          + ("" if n_scored is None else f"; scored rows: {n_scored:,}"))
    print(f"written to       : {application.directory}")
    if not planned.validated:
        print("validated        : false (recorded in the application's manifest)")
    from riseup.experiments import readers

    # The scores, by the rule any reader states them under (riseup.experiments.read_application), from the frames
    # this run holds: nothing is read back. The application is complete whatever the scoring says, so a refusal of
    # its rows is printed with its reason and the command still succeeds, as an experiment records a rung it could
    # not score.
    try:
        scored = readers.score_written_application(root, application, filesystem=filesystem)
    except (ValueError, OSError) as error:
        _traceback(args)
        scored = None
        print(f"scores           : could not be computed: {error}")
    else:
        for line in _score_lines(scored):
            print(line)
    about = {} if scored is None else scored.about
    _entry.report(run_id=application.run_id, written_to=application.directory, n_predictions=len(application.predictions),
                  n_scored_rows=n_scored, scoring=about.get("scoring"), n_people_scored=about.get("n_people_scored"),
                  **({} if planned.validated else {"validated": False}))
    return 0


def _number(value) -> str:
    return "-" if value is None or value != value else f"{value:.3f}"


#: Whom an application's scores are computed over, by the reader's ``scoring`` (``riseup.experiments.read_application``).
_SCORED_OVER: dict[str, str] = {
    "held_out": "the {n:,} people its experiment held out for evaluation (this is the model's own cohort)",
    "external_check": "the {n:,} people labelled here, a check of the model on people from elsewhere",
}


def _score_lines(scored) -> list[str]:
    """The application's scores, each with its interval and the people it is computed on; or why nobody is scored."""
    about = scored.about
    if about["scoring"] is None:
        return [f"scores           : none: {about['reason']}"]
    lines = [f"scores           : over {_SCORED_OVER[about['scoring']].format(n=about['n_people_scored'] or 0)}"]
    for row in scored.scores.itertuples(index=False):
        interval = "" if row.ci_low != row.ci_low else f" [{_number(row.ci_low)}, {_number(row.ci_high)}]"
        where = "" if row.on_everyone else ", the people drawn from the population"
        lines.append(f"  {row.metric:<15}: {_number(row.value)}{interval} on {int(row.n_participants):,} people{where}")
    return lines


#: What ``--help`` ends with: usage examples, printed line for line (``_entry.ExamplesHelpFormatter``).
HELP_EXAMPLES: str = """examples:
  # What it would read and write; writes nothing.
  python -m riseup.run.apply --data-root my-study --kept ex-0123456789abcdef/logreg_steps --dry-run

  # A model kept on one study, applied to another whose people were drawn from the population.
  python -m riseup.run.apply --data-root other-study --kept ex-0123456789abcdef/logreg_steps --kept-root my-study --representative all"""


def build_parser() -> argparse.ArgumentParser:
    from riseup.models import apply as apply_mod
    from riseup.models.train import config as train_config
    from riseup.preprocessing.io import budget
    from riseup.run import _entry

    parser = argparse.ArgumentParser(description=_entry.help_description(__doc__, "apply"), epilog=HELP_EXAMPLES,
                                     formatter_class=_entry.ExamplesHelpFormatter)
    store = parser.add_argument_group("the dataset folder")
    store.add_argument("--data-root", required=True, type=_entry.dataset_root,
                       help="The dataset folder the model is applied to: a local path or a gs:// address.")
    model = parser.add_argument_group("the kept model")
    model.add_argument("--kept", required=True, metavar="REFERENCE",
                       help="The kept model: <experiment id>/<model>, the model as the experiment's spec names it, or "
                            "the path of the kept model's folder, the one holding kept.json.")
    model.add_argument("--kept-root", default=None, type=_entry.dataset_root, metavar="ROOT",
                       help="The dataset folder where an <experiment id>/<model> reference is found; --data-root when "
                            "not given. A model kept in cloud storage is applied to that folder only.")
    model.add_argument("--representative", choices=list(apply_mod.REPRESENTATIVE_ANSWERS), default=None,
                       help="For a model kept on another cohort: how the people of --data-root were recruited. "
                            "none: a number chosen for each group, as in a case-control study, so the scores that "
                            "change with the share of each group are not reported. all: drawn from the population the "
                            "question is about. Required where the folder holds the question's label file; refused on "
                            "the model's own cohort, where its study's answer holds.")
    operations = parser.add_argument_group("running")
    operations.add_argument("--device", choices=list(train_config.DEVICES), default="auto",
                            help="Where a kept network predicts; a table model runs on the CPU.")
    operations.add_argument("--overwrite", action="store_true",
                            help="Write a complete application again instead of refusing (exit 3).")
    operations.add_argument("--dry-run", action="store_true",
                            help="Find the model, build the windows, check the inputs and say how much would be read; "
                                 "write nothing.")
    operations.add_argument("--debug", action="store_true", help="Print the traceback of an error beside its message.")
    budget.add_budget_arguments(operations)
    return parser


def get_args(argv: list[str] | None = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    # A kept model may be a network: torch loads before riseup.preprocessing (skdh) on macOS (models/openmp.py).
    openmp.load_torch_first()
    from riseup.run import _entry

    return _entry.run_main("apply", run, get_args, argv)


if __name__ == "__main__":
    raise SystemExit(main())
