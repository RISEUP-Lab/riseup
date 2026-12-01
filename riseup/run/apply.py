"""Apply a kept model to a dataset root: its predictions on the root's units, and scored rows where it has labels.

    python -m riseup.run.apply --data-root <target root> --kept <reference> [--kept-root <root>]
        [--representative {none,all}]

A **kept model** is a round of the run tree holding a fitted model's weights and
its record of purpose (``kept.json``; ``models/kept.py``): every experiment keeps
each rung's deployable model (``single_split``'s refit, ``nested_cv``'s final
round). ``--kept`` names one, as ``<analysis_id>/<rung>`` -- the experiment's id and
the rung as its spec names it -- resolved on ``--kept-root`` (``--data-root`` when
not given), or as the path of its round directory.

The units are built from the kept task's unit definition over the target root's
coverage table, **without a label file and without a split**; where the root
holds the task's label file, the scored rows are written too. What would make
the model's numbers mean something else is refused, naming it: another unit or
level, a feature store absent or swept with other settings, other columns, a
class the root's labels lack. A model kept on a ``gs://`` root is refused for
any other root, before any bucket is touched. A kept ``skops`` file asking to
trust a type outside RISE UP's list is refused, and nothing in it is built.
``models/apply.py`` says what, and why.

The application is ``<data-root>/runs/apply-<h16>/`` -- ``manifest.json`` (the
kept model, the decision rule it decides by, the counts), ``predictions.parquet``
and, with labels, ``scored_rows.parquet`` -- written under its own run marker.
One kept model applied to one root is one application, whichever form named it.

Its scores are read back from the scored rows (``riseup.experiments.readers.application_frames``), those
needing a cut-off at the one the model was kept with, never chosen again here. Those depending on the mix of groups
are read only where the people were drawn from the population: on the model's own cohort its study said whether they
were; on another, ``--representative`` says it for this root's people (``none``: a number chosen for each group, as
in a case-control study; ``all``: drawn from the population the question is about). It is required there where the
root holds labels the model is scored against, recorded in the application and its id, and refused on the model's own
cohort.

Examples
--------

    # A model one experiment kept, applied to another cohort's root, whose people were drawn from the population.
    python -m riseup.run.apply --data-root ../cohort_b --kept ex-0123456789abcdef/classical \\
        --kept-root data/my_study --representative all

    # What it would read and write; writes nothing.
    python -m riseup.run.apply --data-root ../cohort_b --kept <round directory> --dry-run

Exit codes: 0 done, 1 refused (the reference, the inputs, the classes, a gs://
root, an untrusted file), 2 bad arguments (``--representative`` missing where it
is required, or given where it is not) or over the byte budget, 3 the
application is already complete (``--overwrite`` writes it again), 4 another
process is writing it, 143 stopped.

What it writes
--------------
One application under ``<data-root>/runs/``: individual-level predictions,
never exported.
"""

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
    print(f"target root      : {planned.root}")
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
        print(f"labels           : no label file {task.labelling!r} of the task's kind on this root: predictions "
              "only")
    elif task.target_kind != "classes":
        n = int(units.labelled["participant_id"].nunique())
        print(f"labels           : scored rows too, values of {n:,} participants")
    else:
        held = units.labelled.drop_duplicates(["participant_id", "target"])["target"].astype(str).value_counts()
        print("labels           : scored rows too, " + ", ".join(
            f"{int(held.get(c, 0)):,} {c}" for c in task.class_names) + " participants")
    if units.labelled is not None and rule.get("rule") != kept_mod.CLUSTER_RULE:
        # How the people here were recruited, which decides the scores depending on the mix of groups (item 6 of
        # models/apply.py): the kept study's answer on its own cohort, this root's as given on another.
        if planned.same_cohort:
            print(f"recruitment      : the kept study's answer, representative "
                  f"{task.to_dict()['representative']!r} (this is its own cohort)")
        elif planned.recruitment is not None:
            print(f"recruitment      : --representative {planned.recruitment} (given for this root's people)")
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
        print(f"could not resolve a store root: {error}", file=sys.stderr)
        return 2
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
    except ValueError as error:  # the reads over the byte budget
        _traceback(args)
        print(f"\n{error}", file=sys.stderr)
        return 2
    _print_plan(planned)
    if planned.needs_recruitment:
        print(f"\nREFUSED: {apply_mod.recruitment_needed_message(planned)}", file=sys.stderr)
        return 2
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
    try:
        application = apply_mod.run(planned, overwrite=args.overwrite, device=args.device,
                                    command=_entry.command_line("apply"), byte_budget=byte_budget,
                                    force_full_read=args.force_full_read)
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
    _entry.report(run_id=application.run_id, written_to=application.directory, n_predictions=len(application.predictions),
                  n_scored_rows=n_scored, **({} if planned.validated else {"validated": False}))
    return 0


#: What ``--help`` ends with: usage examples, printed line for line (``_entry.ExamplesHelpFormatter``).
HELP_EXAMPLES: str = """examples:
  # What it would read and write; writes nothing.
  python -m riseup.run.apply --data-root data/my_study --kept ex-0123456789abcdef/classical --dry-run

  # A model kept on one study, applied to another whose people were drawn from the population.
  python -m riseup.run.apply --data-root data/other_study --kept ex-0123456789abcdef/classical \\
      --kept-root data/my_study --representative all"""


def build_parser() -> argparse.ArgumentParser:
    from riseup.models import apply as apply_mod
    from riseup.models.train import config as train_config
    from riseup.preprocessing.io import budget
    from riseup.run import _entry

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], epilog=HELP_EXAMPLES,
                                     formatter_class=_entry.ExamplesHelpFormatter)
    store = parser.add_argument_group("store")
    store.add_argument("--data-root", required=True, type=_entry.dataset_root, help="The root the kept model is applied to: a local path or a "
                                                          "gs:// URI.")
    model = parser.add_argument_group("the kept model")
    model.add_argument("--kept", required=True, metavar="REFERENCE",
                       help="<analysis_id>/<rung> (the experiment's id, the rung as its spec names it), or the path of "
                            "the kept model's round directory (holding kept.json).")
    model.add_argument("--kept-root", default=None, type=_entry.dataset_root, metavar="ROOT",
                       help="Where an <analysis_id>/<rung> reference is resolved; --data-root when not given. A model "
                            "kept on a gs:// root is applied on that root only.")
    model.add_argument("--representative", choices=list(apply_mod.REPRESENTATIVE_ANSWERS), default=None,
                       help="For a model kept on another cohort: how the people of --data-root were recruited. "
                            "'none': a number chosen for each group, as in a case-control study (the scores "
                            "depending on the mix of groups are not reported: they change with the share of each "
                            "group even when the model does not); 'all': drawn from the population the question is "
                            "about. Required where "
                            "--data-root holds labels the model is scored against; refused on the model's own cohort, "
                            "where its study's answer holds.")
    operations = parser.add_argument_group("run")
    operations.add_argument("--device", choices=list(train_config.DEVICES), default="auto",
                            help="Where a kept network predicts; a table model runs on the CPU.")
    operations.add_argument("--overwrite", action="store_true",
                            help="Write a complete application again instead of refusing (exit 3).")
    operations.add_argument("--dry-run", action="store_true",
                            help="Find the model, build the units, check the inputs and price the reads; write nothing.")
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
