"""Explain a kept model: what it relies on, over everyone and for each unit, on a chosen set of people.

    python -m riseup.run.explain --data-root <root> --kept <reference> [--subset evaluate]

A **kept model** is a rung's deployable model, kept by the experiment that fitted
it (``models/kept.py``). ``--kept`` names one as ``riseup.run.apply`` does:
``<analysis_id>/<rung>`` (the experiment's id and the rung as its spec names it),
resolved on ``--kept-root`` (``--data-root`` when not given), or the path of its
round directory. ``models/explanations.py`` says what is explained, on whom, and
why.

On whom: by default the kept round's **evaluation people** -- ``task_evaluate``
for a ``single_split`` model; for a ``nested_cv`` model (its final round, fitted
on every part) each outer round's own evaluate part where the experiment kept the
outer rounds' weights (``keep_weights``), else every part, **in sample**.
``--subset select|fit|all`` explains other people, in sample. An explanation
chooses nothing, so reading ``task_evaluate`` leaves the rule that only
``task_select`` chooses as it is; it writes nothing into the experiment's
records.

The methods (``--methods``, every one that applies by default): ``permutation``
for every model, ``shap`` for a tree model, ``linear`` for a linear one,
``integrated_gradients`` for a network on the arrays. Permutation importance is
scored by the experiment's selection metric at its selection level, with the
people-resampling interval of its bootstrap (``riseup.analysis.importance``);
when the reference names no experiment (a round's directory), or one that chose
nothing (``descriptive``), by the task kind's default (AUROC, MAE) at the
participant level. ``shap`` and
``integrated_gradients`` need the extra ``riseup[explain]``.

The explanation is ``<data-root>/runs/explain-<h16>/`` -- ``manifest.json``,
``importance.parquet``, ``attributions.parquet``, ``metrics.json`` -- written under
its own run marker, and its figures are saved into
``<data-root>/figures/explain/<run id>/`` (``riseup.viz.figures``; ``--no-figures``
saves none), each with a sidecar naming the model, the rung, the run and, when
the people were fitted, the in-sample mark.

Examples
--------

    # What would be explained, on how many people and units, at what cost; writes nothing.
    python -m riseup.run.explain --data-root data/my_study --kept ex-0123456789abcdef/classical --dry-run

    # A floor, shown to lose nothing on the classical rung's inputs.
    python -m riseup.run.explain --data-root data/my_study --kept ex-0123456789abcdef/dummy \\
        --inputs-of ex-0123456789abcdef/classical

Exit codes: 0 done, 1 refused (the reference, a method, the people, a missing
extra), 2 bad arguments or over the byte budget, 3 the explanation is already
complete (``--overwrite`` writes it again), 4 another process is writing it, 143
stopped.

What it writes
--------------
One explanation under ``<data-root>/runs/`` and its figures under
``<data-root>/figures/explain/``: individual-level data (local attributions, a
person's map), never exported.
"""

from __future__ import annotations

import argparse
import sys

from riseup.models import openmp

#: The default number of people-resampling draws when the kept reference names no experiment whose bootstrap
#: says how many: the experiments' own usual count.
DEFAULT_N_DRAWS: int = 1000


def _traceback(args: argparse.Namespace) -> None:
    if getattr(args, "debug", False):
        import traceback

        traceback.print_exc()


def _experiment_of(found, *, filesystem):
    """The record of the experiment a kept reference names (``<analysis_id>/<rung>``), or ``None``."""
    from riseup.analysis.io import results

    if found.rung is None:
        return None
    analysis_id = str(found.reference).split("/", 1)[0]
    try:
        return results.read_record(found.root, analysis_id, filesystem=found.filesystem)
    except FileNotFoundError:
        return None


def _rung_name(found) -> str:
    return str(found.rung).split("@", 1)[0]


def _recorded_rung(found, record) -> str:
    """The kept rung's name in its experiment's ``runs``: a replicate rung's is ``<rung>@seed<k>`` (the one its
    ``kept`` entry names), while a reference and the kept pointer name the rung as its spec does."""
    entry = ((record or {}).get("kept") or {}).get(_rung_name(found)) or {}
    return str(entry.get("rung") or _rung_name(found))


def scoring_for(found, record, task, *, n_draws: int | None, seed: int):
    """The scoring of permutation importance: the experiment's selection and bootstrap, or the defaults.

    An experiment that chooses nothing (``descriptive``) records no ``selection``, and the task kind's
    default (``analysis.importance.DEFAULT_METRICS``) then scores it; a task kind with no default (a
    clustering) gets none, and ``models.explanations.plan`` gives the reason it cannot be explained.

    Returns
    -------
    models.explanations.Scoring or None
    """
    from riseup.analysis import importance
    from riseup.analysis.metrics import registry as metrics
    from riseup.models import explanations

    aggregation = found.record["decision_rule"].get("aggregation") or "mean_probability"
    selection = None if record is None else record["spec"].get("selection")
    if selection is not None:
        spec = record["spec"]
        metric, level = selection["metric"], selection["level"]
        output_kind = "regression" if task.kind == "regression" else None
        resolved = metrics.get_metric(metric, task.kind, output_kind=output_kind)
        if not resolved.needs_threshold and resolved.reference_model is None:
            draws = int(n_draws if n_draws is not None else spec["bootstrap"]["n"])
            return explanations.Scoring(
                metric=metric, level=level, aggregation=spec["level_aggregation"]["units"], n_draws=draws,
                seed=int(spec["bootstrap"]["seed"]), source=f"experiment {record['analysis_id']}")
    if task.kind not in importance.DEFAULT_METRICS:
        return None
    return explanations.Scoring(metric=importance.default_metric(task.kind), level="participant",
                                aggregation=aggregation, n_draws=int(n_draws or DEFAULT_N_DRAWS), seed=int(seed),
                                source="default")


def outer_rounds_for(record, rung: str) -> dict[int, str] | None:
    """A ``nested_cv`` experiment's outer rounds for one rung: part -> the select round of the setting the outer
    round chose (``inner: "holdout"``); ``None`` for any other experiment."""
    if record is None or record["spec"].get("protocol") != "nested_cv" or record["spec"].get("inner") != "holdout":
        return None
    out: dict[int, str] = {}
    for entry in record["runs"].get(rung) or []:
        if not isinstance(entry.get("outer"), int):
            continue  # the final round
        chosen = (entry.get("chosen") or {}).get("trial")
        rounds = [t["round"] for t in entry.get("trials") or [] if t.get("trial") == chosen and t.get("round")]
        if entry.get("evaluate_part") is None or len(rounds) != 1:
            return None
        out[int(entry["evaluate_part"])] = str(rounds[0])
    return out or None


def plan_reference(root, reference: str, *, kept_root=None, subset: str = "evaluate", methods=None,
                   n_repeats: int | None = None, seed: int = 0, n_draws: int | None = None, n_steps: int | None = None,
                   inputs_of: str | None = None, filesystem=None, byte_budget: int | None = None,
                   force_full_read: bool = False):
    """The explanation a kept reference asks for: the model found, its experiment's scoring and outer rounds read
    (:func:`scoring_for`, :func:`outer_rounds_for`), ``models.explanations.plan``. Writes nothing.

    Returns
    -------
    models.explanations.ExplainPlan
    """
    from riseup.models import apply as apply_mod
    from riseup.models import explanations
    from riseup.models import kept as kept_mod
    from riseup.models.explain import permutation

    found = kept_mod.resolve(reference, kept_root=kept_root, target_root=root, filesystem=filesystem)
    task = apply_mod.kept_task(found)
    record = _experiment_of(found, filesystem=filesystem)
    scoring = scoring_for(found, record, task, n_draws=n_draws, seed=seed)
    outer = outer_rounds_for(record, _recorded_rung(found, record)) if found.rung is not None else None
    return explanations.plan(
        root, found, subset=subset, methods=methods,
        n_repeats=permutation.MIN_REPEATS if n_repeats is None else n_repeats, seed=seed,
        n_steps=explanations.DEFAULT_N_STEPS if n_steps is None else n_steps, scoring=scoring, outer_rounds=outer,
        inputs_of=inputs_of, kept_root=kept_root, filesystem=filesystem, byte_budget=byte_budget,
        force_full_read=force_full_read)


def lent_scorer(planned):
    """The score ``riseup.analysis`` lends the explanation (``analysis.importance.ImportanceScorer``), or ``None``
    when its units carry no labels."""
    from riseup.analysis import importance

    if not planned.labelled or planned.scoring is None:
        return None
    s, task = planned.scoring, planned.task
    return importance.ImportanceScorer(task_kind=task.kind, task_level=task.level, metric=s.metric, level=s.level,
                                       positive_class=task.positive_class, aggregation=s.aggregation,
                                       n_draws=s.n_draws, seed=s.seed)


def _print_plan(planned) -> None:
    from riseup.preprocessing.io import budget

    record = planned.kept.record
    estimate = planned.estimate()
    print(f"root             : {planned.root}")
    print(f"kept model       : {planned.kept.reference}")
    print(f"  round          : {planned.kept.round_id} (on {planned.kept.root})")
    print(f"  model          : {record['learner']['model']} ({record['format']}), kept by a "
          f"{record['provenance'].get('protocol')} experiment")
    if planned.inputs_of is not None:
        print(f"  inputs of      : {planned.inputs_of.reference} (a floor reads none of its own)")
    print(f"people           : {planned.n_people:,} people, "
          f"{planned.n_units:,} units (subset {planned.subset!r}"
          + (f"; {len(planned.pieces)} outer rounds' models, each on its own evaluate part" if len(planned.pieces) > 1
             else "") + ")")
    print(f"in sample        : {planned.in_sample_reason if planned.in_sample else 'no'}")
    print(f"methods          : {', '.join(planned.methods) or 'none'}")
    if planned.scoring is not None and "permutation" in planned.methods:
        s = planned.scoring
        print(f"  permutation    : {planned.n_repeats} repeats, seed {planned.seed}; scored by {s.metric} at the "
              f"{s.level} level, {s.n_draws} people-resampling draws (seed {s.seed}; {s.source})")
        print(f"  cost           : ~{estimate['n_predictions']:,} predictions of every unit, "
              f"~{estimate['n_metric_evaluations']:,} metric evaluations")
    if "integrated_gradients" in planned.methods:
        print(f"  gradients      : {planned.n_steps} steps from the standardised zero (the training mean)")
    print(f"attribution rows : ~{estimate['n_attribution_rows']:,}")
    for note in planned.notes:
        print(f"note             : {note}")
    for warning in planned.domain.get("warnings", []):
        print(f"WARNING          : {warning}")
    print(f"explanation      : {planned.directory} ({planned.state})")
    for name, n_bytes in planned.priced.items():
        print(f"  read {name:<40}: {'unpriced' if n_bytes is None else '~' + budget.human(n_bytes)}")


def plan_record(planned) -> dict:
    """What a dry run adds to its outcome record (``run._entry.report``) beside its id and counts, for a page that
    shows the plan in words (the dashboard's Results tab): the model, on whom and whether in sample, the scoring, the
    estimated cost, and the plan's notes and domain warnings. Exact; never printed (the printout is
    :func:`_print_plan`'s)."""
    s = planned.scoring
    return {
        "kept": planned.kept.reference, "model": planned.model_key, "subset": planned.subset,
        "in_sample": bool(planned.in_sample), "in_sample_reason": planned.in_sample_reason if planned.in_sample else None,
        "n_outer_rounds": len(planned.pieces) if len(planned.pieces) > 1 else 0,
        "scoring": None if s is None or "permutation" not in planned.methods else {
            "metric": s.metric, "level": s.level, "n_draws": int(s.n_draws), "source": s.source,
            "n_repeats": int(planned.n_repeats)},
        "estimate": {k: int(v) for k, v in planned.estimate().items()},
        "notes": list(planned.notes), "warnings": list(planned.domain.get("warnings", [])),
    }


def save_figures(explanation, *, overwrite: bool) -> list[str]:
    """Draw the explanation's figures (``riseup.viz.render.explain``) and save them under
    ``<root>/figures/explain/<run id>/`` (``riseup.viz.figures``); return what was saved."""
    from riseup.models import explanations
    from riseup.viz import figures
    from riseup.viz.render import explain as render

    planned = explanation.plan
    mark = explanations.IN_SAMPLE if planned.in_sample else None
    drawn = render.explanation_figures(explanation.importance, explanation.attributions, mark=mark)
    saved = []
    for name, (figure, about) in drawn.items():
        provenance = {
            "figure": f"riseup.viz.render.explain.{about['renderer']}",
            "model": planned.model_key, "rung": planned.kept.rung, "kept": planned.kept.reference,
            "kept_id": planned.kept.kept_id, "subset": planned.subset, "in_sample": bool(planned.in_sample),
            "in_sample_mark": mark, **about["settings"],
        }
        figures.save_figure(figure, planned.root, tab=figures.TAB_EXPLAIN, run_id=explanation.run_id, name=name,
                            provenance=provenance, overwrite=overwrite, filesystem=planned.filesystem)
        saved.append(name)
    return saved


def run(args: argparse.Namespace) -> int:
    from riseup.models import explain as explain_pkg
    from riseup.models import explanations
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
    methods = None if args.methods is None else [m.strip() for m in args.methods.split(",") if m.strip()]
    try:
        planned = plan_reference(
            root, args.kept, kept_root=args.kept_root, subset=args.subset, methods=methods,
            n_repeats=args.n_repeats, seed=args.seed, n_draws=args.n_draws, n_steps=args.n_steps,
            inputs_of=args.inputs_of, filesystem=filesystem, byte_budget=byte_budget,
            force_full_read=args.force_full_read)
    except (kept_mod.KeptRefused, explain_pkg.ExplainRefused, support.NotSupported) as error:
        _traceback(args)
        print(f"\nREFUSED: {error}", file=sys.stderr)
        return 1
    except ValueError as error:  # the reads over the byte budget, a setting out of range
        _traceback(args)
        print(f"\n{error}", file=sys.stderr)
        return 2
    _print_plan(planned)
    if args.dry_run:
        print("\n--dry-run: nothing explained, nothing written.")
        _entry.report(run_id=planned.run_id, state=planned.state, n_people=planned.n_people,
                      n_units=planned.n_units, methods=list(planned.methods), **plan_record(planned))
        return 0
    if planned.state == "complete" and not args.overwrite:
        print(f"\nexplanation {planned.run_id} is already complete under {planned.directory}. Refusing rather than "
              "silently redoing it; --overwrite writes it again.", file=sys.stderr)
        _entry.report(run_id=planned.run_id, state="complete")
        return _entry.EXIT_ALREADY_COMPLETE
    try:
        explanation = explanations.run(planned, scorer=lent_scorer(planned), overwrite=args.overwrite, device=args.device,
                                       command=_entry.command_line("explain"), byte_budget=byte_budget,
                                       force_full_read=args.force_full_read)
    except (kept_mod.KeptRefused, explain_pkg.ExplainRefused, artifacts.UntrustedModel, ValueError) as error:
        _traceback(args)
        print(f"\nREFUSED: {error}", file=sys.stderr)
        return 1
    print(f"\nimportance       : {len(explanation.importance):,} rows; attributions: "
          f"{len(explanation.attributions):,} rows")
    if explanation.metrics:
        m = explanation.metrics
        interval = "" if m["ci_low"] is None else f" [{m['ci_low']:.3f}, {m['ci_high']:.3f}]"
        print(f"score            : {m['metric']} {m['value']:.3f}{interval} on these people (for context)")
    print(f"written to       : {explanation.directory}")
    saved = [] if args.no_figures else save_figures(explanation, overwrite=args.overwrite)
    if saved:
        print(f"figures          : {len(saved)} under figures/explain/{explanation.run_id}/")
    _entry.report(run_id=explanation.run_id, written_to=explanation.directory, in_sample=bool(planned.in_sample),
                  n_importance_rows=len(explanation.importance), n_attribution_rows=len(explanation.attributions),
                  figures=saved)
    return 0


#: What ``--help`` ends with: usage examples, printed line for line (``_entry.ExamplesHelpFormatter``).
HELP_EXAMPLES: str = """examples:
  # What would be explained, on how many people and units, at what cost; writes nothing.
  python -m riseup.run.explain --data-root data/my_study --kept ex-0123456789abcdef/classical --dry-run

  # The same model, explained on its evaluation people.
  python -m riseup.run.explain --data-root data/my_study --kept ex-0123456789abcdef/classical"""


def build_parser() -> argparse.ArgumentParser:
    from riseup.models import explanations
    from riseup.models.explain import permutation, tables
    from riseup.models.train import config as train_config
    from riseup.preprocessing.io import budget
    from riseup.run import _entry

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], epilog=HELP_EXAMPLES,
                                     formatter_class=_entry.ExamplesHelpFormatter)
    store = parser.add_argument_group("store")
    store.add_argument("--data-root", required=True, type=_entry.dataset_root,
                       help="The root whose people are explained: the one the model was kept on, or another (as "
                            "riseup.run.apply reads it). A local path or a gs:// URI.")
    model = parser.add_argument_group("the kept model")
    model.add_argument("--kept", required=True, metavar="REFERENCE",
                       help="<analysis_id>/<rung> (the experiment's id, the rung as its spec names it), or the path of "
                            "the kept model's round directory (holding kept.json).")
    model.add_argument("--kept-root", default=None, type=_entry.dataset_root, metavar="ROOT",
                       help="Where an <analysis_id>/<rung> reference is resolved; --data-root when not given.")
    model.add_argument("--inputs-of", default=None, metavar="REFERENCE",
                       help="A floor only (it reads no input): the kept model whose inputs it is explained against, "
                            "to show that it loses nothing on them.")
    who = parser.add_argument_group("on whom, and how")
    who.add_argument("--subset", choices=list(explanations.SUBSETS), default="evaluate",
                     help="The kept round's evaluation people (default), its selection or fit people, or all of "
                          "them; anything but evaluate is marked in sample.")
    who.add_argument("--methods", default=None, metavar="M,M",
                     help=f"A comma list of {list(tables.METHODS)}; every one that applies to the model when not "
                          "given.")
    who.add_argument("--n-repeats", type=int, default=permutation.MIN_REPEATS,
                     help=f"Permutation importance's shuffles per input (at least {permutation.MIN_REPEATS}).")
    who.add_argument("--seed", type=int, default=0, help="Permutation importance's seed.")
    who.add_argument("--n-draws", type=int, default=None,
                     help="People-resampling draws of permutation importance's interval; the experiment's bootstrap "
                          f"n when the reference names one, else {DEFAULT_N_DRAWS}.")
    who.add_argument("--n-steps", type=int, default=explanations.DEFAULT_N_STEPS,
                     help="Integrated gradients' points along the path (its completeness error falls as it grows).")
    operations = parser.add_argument_group("run")
    operations.add_argument("--device", choices=list(train_config.DEVICES), default="auto",
                            help="Where a kept network computes; a table model runs on the CPU.")
    operations.add_argument("--no-figures", action="store_true",
                            help="Save no figure (they go under <data-root>/figures/explain/<run id>/ otherwise).")
    operations.add_argument("--overwrite", action="store_true",
                            help="Write a complete explanation (and its figures) again instead of refusing (exit 3).")
    operations.add_argument("--dry-run", action="store_true",
                            help="Find the model, decide on whom and how, price the reads; write nothing.")
    operations.add_argument("--debug", action="store_true", help="Print the traceback of an error beside its message.")
    budget.add_budget_arguments(operations)
    return parser


def get_args(argv: list[str] | None = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    # A kept model may be a network: torch loads before riseup.preprocessing (skdh) on macOS (models/openmp.py).
    openmp.load_torch_first()
    from riseup.run import _entry

    return _entry.run_main("explain", run, get_args, argv)


if __name__ == "__main__":
    raise SystemExit(main())
