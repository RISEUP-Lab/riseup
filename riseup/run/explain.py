"""Explain a kept model: what it relies on, over everyone and for each unit, on a chosen set of people.

    python -m riseup.run.explain --data-root <root> --kept <reference> [--subset evaluate]

A **kept model** is a rung's deployable model, kept by the experiment that fitted
it (``models/kept.py``). ``--kept`` names one as ``riseup.run.apply`` does:
``<analysis_id>/<rung>`` (the experiment's id and the rung as its spec names it),
resolved on ``--kept-root`` (``--data-root`` when not given), or the path of its
round directory. ``models/explain/explanations.py`` says what is explained, on whom, and
why.

On whom: by default the people the model held out -- ``task_evaluate`` for a
``single_split`` model; for a ``nested_cv`` model (its final round, fitted on
every part) the models the experiment scored, each on the part its round held
out, where the experiment kept them (``riseup.run.experiment
--keep-scoring-models``), else each outer round's chosen select model on its
part where those kept their weights (``keep_weights``), else every part, **in
sample**. Several rounds' readings are pooled as the experiment pools its
scores: each round's own, and their mean. ``--subset select|fit|all`` explains
other people, in sample. ``--control`` explains the rung's permutation control
in its place, the same way, scored on the shuffled labels it was fitted on (one
draw of chance, drawn again as the experiment drew it). An explanation chooses
nothing, so reading ``task_evaluate`` leaves the rule that only
``task_select`` chooses as it is; it writes nothing into the experiment's
records.

The methods (``--methods``, every one that applies by default): ``permutation``
for every model; ``ale`` (accumulated local effects, with their spread and
centred ICE lines) for every table model but the floors; ``shap`` for a tree
model, ``linear`` for a linear one; ``integrated_gradients`` for a network on
the arrays, and ``occlusion`` for one reading a unit at a time. Permutation
importance is scored by the experiment's selection metric at its selection
level, with the people-resampling interval of its bootstrap
(``riseup.analysis.importance``); when the reference names no experiment (a
round's directory), or one that chose nothing (``descriptive``), by the task
kind's default (AUROC, MAE) at the participant level. The local attributions
and occlusion read a seeded sample of at most ``--max-people`` people per
round. ALE reads the inputs ``--effect-inputs`` names, or else those with the
largest pooled permutation losses. ``shap``, ``integrated_gradients`` and
``occlusion`` need the extra ``riseup[explain]``.

The explanation is ``<data-root>/runs/explain-<h16>/`` -- ``manifest.json``,
``importance.parquet``, ``attributions.parquet``, ``effects.parquet``,
``metrics.json`` -- written under
its own run marker, taken before the first round is explained; each round's
rows are kept in the run as it completes, so the same command, run again
without ``--overwrite`` after a stop, a crash or the computer running out of
memory, continues at the first round not finished (``--overwrite`` starts
afresh). Its figures are saved into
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

    # The rung's permutation control, explained the same way: its chance level, its attributions' pattern.
    python -m riseup.run.explain --data-root data/my_study --kept ex-0123456789abcdef/classical --control

Exit codes: 0 done, 1 refused (the reference, a method, the people, a missing
extra, a network's arrays over ``--memory-limit-gib``, permutation importance of a
model deciding by a vote), 2 bad arguments or over
the byte budget (at planning, or a round's read at run time), 3 the explanation is already
complete (``--overwrite`` writes it again), 4 another run is writing what it reads in the dataset
folder, or another process is writing the explanation, 6 the
computer ran out of memory, 130 or 143 stopped (the same command continues it).

What it writes
--------------
One explanation under ``<data-root>/runs/`` and its figures under
``<data-root>/figures/explain/``: individual-level data (local attributions, a
person's map), never exported.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
import typing as t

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
    clustering) gets none. A clustering model is refused by ``models.explain.explanations.plan``, with the reason,
    whatever scoring this returns.

    Returns
    -------
    models.explain.explanations.Scoring or None
    """
    from riseup.analysis import importance
    from riseup.analysis.metrics import registry as metrics
    from riseup.models.explain import explanations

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


def _part(value) -> int | None:
    """An outer entry's ``evaluate_part`` (recorded as a float) as a part, or ``None`` where it names none."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return int(value)


def scoring_rounds_for(record, rung: str) -> dict[int, str] | None:
    """A ``nested_cv`` experiment's scoring rounds for one rung: part -> the outer round's refit, the model the
    experiment scored on that part (``entry["rounds"]["refit"]``), under ``inner`` ``"holdout"`` and ``"cv"``
    alike; ``None`` for any other experiment, or where an outer round names no refit."""
    if record is None or record["spec"].get("protocol") != "nested_cv":
        return None
    out: dict[int, str] = {}
    for entry in record["runs"].get(rung) or []:
        if not isinstance(entry.get("outer"), int):
            continue  # the final round
        refit, part = (entry.get("rounds") or {}).get("refit"), _part(entry.get("evaluate_part"))
        if refit is None or part is None:
            return None
        out[part] = str(refit)
    return out or None


def control_of(record, rung: str) -> str | None:
    """The permutation control of a rung at its first draw (``<control>@seed<k>``): the twin whose ``originals``
    name the rung, in the record's ``controls``; ``None`` where it has none. The rung is matched by the name its spec
    gives it, so a rung with several seeds, whose originals are its replicates (``<rung>@seed<k>``), finds its
    control under either name."""
    base = str(rung).split("@", 1)[0]
    for body in ((record or {}).get("controls") or {}).values():
        originals = {str(name).split("@", 1)[0] for name in body.get("originals") or []}
        if base in originals and body.get("rungs"):
            return str(body["rungs"][0])
    return None


def control_rounds_for(record, twin: str):
    """A control's scoring rounds: part -> round under ``nested_cv`` (:func:`scoring_rounds_for`); under
    ``single_split`` its one scoring round, its refit (or its chosen select round where it did not refit);
    ``None`` where the record names none (a job that failed records neither)."""
    if record["spec"].get("protocol") == "nested_cv":
        return scoring_rounds_for(record, twin)
    entries = [e for e in record["runs"].get(twin) or [] if e.get("rounds") is not None or e.get("run_id")]
    if len(entries) != 1:
        return None
    entry = entries[0]
    scored = (entry.get("rounds") or {}).get("refit") or entry.get("run_id")
    return None if not scored else str(scored)


def _held(found, rounds) -> bool:
    from riseup.models import kept as kept_mod

    named = list(rounds.values()) if isinstance(rounds, dict) else [rounds]
    return all(kept_mod.holds_model(found.root, r, filesystem=found.filesystem) for r in named)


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
                   inputs_of: str | None = None, control: bool = False, max_people: int | None = None,
                   effect_inputs=None, filesystem=None, byte_budget: int | None = None,
                   force_full_read: bool = False, memory_limit_bytes: int | None = None):
    """The explanation a kept reference asks for: the model found, its experiment's scoring, scoring rounds and
    chosen select rounds read (:func:`scoring_for`, :func:`scoring_rounds_for`, :func:`outer_rounds_for`), its
    permutation control's (:func:`control_of`), ``models.explain.explanations.plan``. Writes nothing.

    ``control``: explain the rung's permutation control at its first draw in the rung's place. ``max_people``: the
    most people per round the local attributions read (``models.explain.explanations.DEFAULT_MAX_PEOPLE`` when ``None``).
    ``effect_inputs``: the inputs whose ALE is read (chosen by their pooled permutation losses when ``None``).
    ``memory_limit_bytes``: a network's arrays' ceiling for one round, every round priced against it at planning
    (``models.data.memory.MEMORY_LIMIT_BYTES`` when ``None``).

    Returns
    -------
    models.explain.explanations.ExplainPlan

    Raises
    ------
    models.explain.ExplainRefused
        ``control`` where the reference names no experiment, the rung has no permutation control, the record's
        inputs for the control differ from the rung's, or the control's scoring models were not kept; permutation
        importance of a model whose units are scored by a vote (``majority_vote``), not built yet
        (:data:`VOTE_IMPORTANCE_NOT_BUILT`).
    models.data.arrays.MemoryLimitExceeded
        A round's arrays on a network's inputs above ``memory_limit_bytes`` (``models.explain.explanations.plan``).
    """
    from riseup.models import apply as apply_mod
    from riseup.models.explain import explanations
    from riseup.models import kept as kept_mod
    from riseup.models.explain import ExplainRefused, permutation

    found = kept_mod.resolve(reference, kept_root=kept_root, target_root=root, filesystem=filesystem)
    task = apply_mod.kept_task(found)
    record = _experiment_of(found, filesystem=filesystem)
    scoring = scoring_for(found, record, task, n_draws=n_draws, seed=seed)
    rung = _recorded_rung(found, record) if found.rung is not None else None
    outer = outer_rounds_for(record, rung) if rung is not None else None
    scoring_rounds = scoring_rounds_for(record, rung) if rung is not None else None
    twin = control_of(record, _rung_name(found)) if found.rung is not None else None
    twin_rounds = None if twin is None else control_rounds_for(record, twin)
    control_kept = None if twin is None else bool(twin_rounds) and _held(found, twin_rounds)
    if control:
        if twin is None:
            raise ExplainRefused(f"{reference!r} has no permutation control to explain: "
                                 + ("the reference names no experiment" if record is None else
                                    f"no control of the experiment names rung {_rung_name(found)!r} among its "
                                    "originals"))
        if (record.get("inputs") or {}).get(twin) != (record.get("inputs") or {}).get(rung):
            raise ExplainRefused(f"the record's inputs for control {twin!r} differ from rung {rung!r}'s: the control "
                                 "cannot be explained on the rung's inputs")
        if not twin_rounds:
            raise ExplainRefused(f"control {twin!r} has no scored round in the experiment's record (its fit failed or "
                                 "was not chosen): there is no model of it to explain")
        if not control_kept:
            raise ExplainRefused(f"control {twin!r} kept no model of what the experiment scored: run the experiment "
                                 "again with --keep-scoring-models to keep them")
    planned = explanations.plan(
        root, found, subset=subset, methods=methods,
        n_repeats=permutation.MIN_REPEATS if n_repeats is None else n_repeats, seed=seed,
        n_steps=explanations.DEFAULT_N_STEPS if n_steps is None else n_steps, scoring=scoring, outer_rounds=outer,
        scoring_rounds=scoring_rounds, control=twin if control else None,
        control_rounds=twin_rounds if control else None, control_kept=control_kept,
        max_people=explanations.DEFAULT_MAX_PEOPLE if max_people is None else max_people,
        effect_inputs=effect_inputs, inputs_of=inputs_of, kept_root=kept_root, filesystem=filesystem,
        byte_budget=byte_budget, force_full_read=force_full_read, memory_limit_bytes=memory_limit_bytes)
    _refuse_vote_importance(planned)
    return planned


#: Why permutation importance of a model deciding by a vote is refused (:func:`plan_reference`). ``{others}`` names the
#: other methods this model takes, which read no aggregation.
VOTE_IMPORTANCE_NOT_BUILT: str = (
    "explaining a model that decides by a vote of its windows ({aggregation!r}) is not built yet for permutation "
    "importance: each shuffle's score would need the vote's cut-off. The other methods read no vote: ask for them by "
    "name (--methods {others}){effects}")


def _refuse_vote_importance(planned) -> None:
    """Refuse an explanation whose permutation importance would score a kept model's units by a vote: its scorer
    (``analysis.importance.ImportanceScorer``) aggregates without the cut-off. The local attributions and ALE read no
    aggregation, so they are offered by name. Scored at the unit level, where each row is scored as it is and no vote
    is taken, it is planned."""
    from riseup.analysis import aggregate, selection
    from riseup.models.explain import ExplainRefused

    scoring = planned.scoring
    if "permutation" not in planned.methods or scoring is None:
        return
    if not aggregate.get_aggregator(scoring.aggregation).needs_threshold:
        return
    if selection.canonical_level(str(scoring.level)) == "unit":
        return
    others = [m for m in planned.methods if m != "permutation"]
    effects = (" (ALE then needs its inputs named, --effect-inputs, as permutation importance chooses them)"
               if "ale" in others else "")
    raise ExplainRefused(VOTE_IMPORTANCE_NOT_BUILT.format(
        aggregation=scoring.aggregation, others=",".join(others) or "<another method>", effects=effects))


def lent_score_for(planned):
    """The scorer factory ``riseup.analysis`` lends the explanation: ``score_for(stream)`` returns an
    ``analysis.importance.ImportanceScorer`` whose people draws are the stream's (an outer part; ``None`` for a
    single piece). ``None`` when the units carry no labels, or nothing scores them."""
    from riseup.analysis import importance

    if not planned.labelled or planned.scoring is None:
        return None
    s, task = planned.scoring, planned.task

    def score_for(stream: int | None):
        return importance.ImportanceScorer(task_kind=task.kind, task_level=task.level, metric=s.metric,
                                           level=s.level, positive_class=task.positive_class,
                                           aggregation=s.aggregation, n_draws=s.n_draws, seed=s.seed, stream=stream)

    return score_for


def scoring_seconds(planned, *, score_for=None, clock: t.Callable[[], float] = time.perf_counter) -> float | None:
    """The estimated seconds of permutation importance's scoring, before it runs.

    One call of the lent scorer (``score_for``, :func:`lent_score_for`'s by default) is timed on the largest
    piece's units with made-up scores (``models.explain.explanations.timing_rows``): its cost is the call's, the
    aggregation to the scoring level and the metric over everyone and under each draw. Permutation importance
    calls the scorer once per prediction (``ExplainPlan.estimate``'s ``n_predictions``, per piece), so the
    estimate is the timed call times those calls, each piece's scaled by its units against the largest's. The
    first call of a scorer also draws its people weights, so the estimate errs high. Each piece's score for
    ``metrics.json`` is left out.

    Returns
    -------
    float or None
        ``None`` without permutation importance or without labels (nothing is scored).
    """
    from riseup.models.explain import explanations

    found = explanations.timing_rows(planned)
    if found is None:
        return None
    score_for = score_for if score_for is not None else lent_score_for(planned)
    if score_for is None:
        return None
    largest, rows = found
    scorer = score_for(largest.part if planned.pooled else None)
    start = clock()
    scorer(rows)
    seconds = clock() - start
    calls = planned.estimate()["n_predictions"]
    units = sum(len(p.units) for p in planned.pieces)
    return float(seconds * calls * units / max(len(largest.units), 1))


def lent_pool():
    """The mean over rounds ``riseup.analysis`` lends a pooled explanation: ``analysis.bootstrap.mean_of_rounds``,
    the experiments' own rule."""
    from riseup.analysis import bootstrap

    return bootstrap.mean_of_rounds


def score_across_parts(manifest, metrics) -> tuple[float, float] | None:
    """The explanation's pooled score's interval across the parts, where the Explain tab shows one
    (``riseup.viz.views.explain.shows_across_rounds``: the models the experiment scored, over several pieces):
    ``riseup.experiments.results.score_corrected_interval`` of the rounds' scores ``metrics.json`` holds, at the level
    of its people interval (``record_level``). Computed on read, never written; ``None`` where it does not apply or
    an end is not finite."""
    from riseup.experiments import results as experiment_results
    from riseup.viz.views import explain as view

    if not view.shows_across_rounds(manifest.get("pieces") or (), explanandum=manifest.get("explanandum")):
        return None
    low, high = experiment_results.score_corrected_interval(metrics,
                                                            alpha=experiment_results.record_level(manifest))
    return (low, high) if math.isfinite(low) and math.isfinite(high) else None


#: The explananda in the printout's words.
_EXPLANANDUM_WORDS: dict[str, str] = {
    "scoring_rounds": "the models the experiment scored, each on the part its round held out",
    "select_rounds": "each outer round's chosen select model (not the model it scored), on the part its round held "
                     "out",
    "held_out": "the kept model, on the people it was evaluated on",
    "in_sample": "the kept model, on people it was fitted on",
    "another_root": "the kept model, on another root's people",
}


def _print_plan(planned, *, metric_seconds: float | None = None) -> None:
    from riseup.models.explain import explanations, tables
    from riseup.preprocessing.io import budget
    from riseup.viz.views import build_estimate

    record = planned.kept.record
    estimate = planned.estimate()
    print(f"explained        : {planned.explanandum} ({_EXPLANANDUM_WORDS[planned.explanandum]})")
    print(f"root             : {planned.root}")
    print(f"kept model       : {planned.kept.reference}")
    print(f"  round          : {planned.kept.round_id} (on {planned.kept.root})")
    print(f"  model          : {record['learner']['model']} ({record['format']}), kept by a "
          f"{record['provenance'].get('protocol')} experiment")
    if planned.inputs_of is not None:
        print(f"  inputs of      : {planned.inputs_of.reference} (a floor reads none of its own)")
    if planned.control is not None:
        print(f"control          : {planned.control}, explained in the rung's place and scored on the shuffled "
              "labels it was fitted on")
    elif planned.control_kept is not None:
        print(f"control kept     : {'yes' if planned.control_kept else 'no'} (the rung's permutation control"
              + ("; --control explains it)" if planned.control_kept else
                 ": run the experiment with --keep-scoring-models to explain it)"))
    print(f"people           : {planned.n_people:,} people, "
          f"{planned.n_units:,} units (subset {planned.subset!r}"
          + (f"; {len(planned.pieces)} outer rounds' models, each on its own part" if planned.pooled
             else "") + ")")
    for piece in planned.pieces if planned.pooled else ():
        print(f"  round {piece.part:<9}: {piece.round_id} ({piece.units['participant_id'].nunique():,} people, "
              f"{len(piece.units):,} units" + ("; its model fitted again" if piece.model_fitted_again else "") + ")")
    print(f"in sample        : {planned.in_sample_reason if planned.in_sample else 'no'}")
    print(f"methods          : {', '.join(planned.methods) or 'none'}")
    if planned.scoring is not None and "permutation" in planned.methods:
        s = planned.scoring
        print(f"  permutation    : {planned.n_repeats} repeats, seed {planned.seed}; scored by {s.metric} at the "
              f"{s.level} level, {s.n_draws} people-resampling draws (seed {s.seed}; {s.source})")
        print(f"  cost           : ~{estimate['n_predictions']:,} predictions of every unit, each scored over "
              f"everyone and under each of the {s.n_draws:,} draws: ~{estimate['n_metric_evaluations']:,} metric "
              "evaluations")
        if metric_seconds is not None:
            print(f"  scoring time   : {build_estimate.duration_words(metric_seconds)} (~{metric_seconds:,.0f} s; "
                  "one score call timed on the largest round's units, times the calls)")
    if "integrated_gradients" in planned.methods:
        print(f"  gradients      : {planned.n_steps} steps from the standardised zero (the training mean)")
    if "occlusion" in planned.methods:
        print(f"  occlusion      : each channel, hour of the day and day of the window marked missing in turn; "
              f"~{estimate['n_occlusion_forwards']:,} unit forward passes")
    if "ale" in planned.methods:
        ale, rule = planned.ale, planned.ale["inputs_rule"]
        inputs = (", ".join(rule["named"]) if rule.get("named") else
                  f"up to {rule['n']} by their pooled permutation loss, at most {rule['per_group']} per group")
        print(f"  ALE            : {inputs}; at most {ale['n_bins']} bins of {ale['min_bin_units']}+ units, c-ICE "
              f"lines of at most {ale['ice_people']} people per round; ~{estimate['n_ale_predictions']:,} unit "
              "predictions")
    if set(explanations.SAMPLED_METHODS) & set(planned.methods):
        print(f"sample           : local attributions read at most {planned.max_people:,} people per round "
              f"({estimate['n_sampled_people']:,} people, {estimate['n_sampled_units']:,} units)")
    if planned.arrays is not None:
        arrays = planned.arrays
        largest = "" if arrays["round"] == tables.ROUND_ALL else f" (round {arrays['round']}'s, the largest)"
        print(f"arrays           : ~{budget.human(arrays['n_bytes'])}, the arrays alone, for one round's units"
              f"{largest}, held one round at a time; limit {budget.human(arrays['limit'])} (--memory-limit-gib)")
        if arrays.get("standardise_bytes"):
            print(f"                   on top: up to ~{budget.human(arrays['standardise_bytes'])} while they are "
                  "standardised (in place, a chunk of one channel at a time worked in float64)")
    rows = estimate["n_attribution_rows"]
    memory = rows / 1e6 * explanations.ATTRIBUTION_GB_PER_MILLION_ROWS
    print(f"attribution rows : ~{rows:,} (ceiling {planned.max_attribution_rows:,})"
          + (f"; memory ~{memory:.1f} GB to write them and as much again to read them back (about "
             f"{explanations.ATTRIBUTION_GB_PER_MILLION_ROWS:g} GB per million rows each way)" if rows else ""))
    for note in planned.notes:
        print(f"note             : {note}")
    for warning in planned.domain.get("warnings", []):
        print(f"WARNING          : {warning}")
    print(f"explanation      : {planned.directory} ({planned.state})")
    reads = planned.reads_per_piece()
    again = ("" if reads == 1 else
             f", read up to {reads} times per round (ALE reads each round's inputs again)")
    for name, n_bytes in planned.priced.items():
        print(f"  read {name:<40}: {'unpriced' if n_bytes is None else '~' + budget.human(n_bytes)}{again}")


#: What a dry run's record names of each piece: the manifest's, without what is known once the model is read.
_PLANNED_PIECE_FIELDS = ("round", "part", "n_units", "n_people")


def plan_record(planned, *, metric_seconds: float | None | t.Any = ...) -> dict:
    """What a dry run adds to its outcome record (``run._entry.report``) beside its id and counts, for a page that
    shows the plan in words (the dashboard): the model, on whom (the explanandum, the pieces, the people sample) and
    whether in sample, the control explained or whether the rung's control kept its scoring models, the scoring,
    the estimated cost, and the plan's notes and domain warnings. Exact; never printed (the printout is
    :func:`_print_plan`'s).

    The estimate holds ``ExplainPlan.estimate``'s counts (on a network's inputs ``n_array_bytes``, the largest
    round's arrays) and ``metric_seconds``, the estimated seconds of permutation importance's scoring
    (:func:`scoring_seconds`), ``None`` without permutation importance or without labels. ``metric_seconds`` is timed
    here unless the caller passes the one it timed. ``arrays`` is ``ExplainPlan.arrays`` (the largest round's arrays,
    the round and the ceiling), ``None`` on a table's inputs.
    """
    s = planned.scoring
    if metric_seconds is ...:
        metric_seconds = scoring_seconds(planned)
    return {
        "kept": planned.kept.reference, "model": planned.model_key, "subset": planned.subset,
        "in_sample": bool(planned.in_sample), "in_sample_reason": planned.in_sample_reason if planned.in_sample else None,
        "n_outer_rounds": len(planned.pieces) if planned.pooled else 0,
        "explanandum": planned.explanandum, "control": planned.control, "control_kept": planned.control_kept,
        "pieces": [{k: piece[k] for k in _PLANNED_PIECE_FIELDS} for piece in planned.pieces_record()],
        "sample": planned.sample_record(),
        "scoring": None if s is None or "permutation" not in planned.methods else {
            "metric": s.metric, "level": s.level, "n_draws": int(s.n_draws), "source": s.source,
            "n_repeats": int(planned.n_repeats)},
        "estimate": {**{k: int(v) for k, v in planned.estimate().items()},
                     "metric_seconds": None if metric_seconds is None else float(metric_seconds)},
        "notes": list(planned.notes), "warnings": list(planned.domain.get("warnings", [])),
        "arrays": None if planned.arrays is None else dict(planned.arrays),
    }


def save_figures(explanation, *, overwrite: bool) -> list[str]:
    """Draw the explanation's figures (``riseup.viz.render.explain``) and save them under
    ``<root>/figures/explain/<run id>/`` (``riseup.viz.figures``); return what was saved."""
    from riseup.models.explain import explanations
    from riseup.viz import figures
    from riseup.viz.render import explain as render

    planned = explanation.plan
    mark = explanations.IN_SAMPLE if planned.in_sample else None
    drawn = render.explanation_figures(explanation.importance, explanation.attributions, mark=mark,
                                       effects=explanation.effects)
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
    from riseup.models.explain import explanations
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
    methods = None if args.methods is None else [m.strip() for m in args.methods.split(",") if m.strip()]
    effect_inputs = None if args.effect_inputs is None else args.effect_inputs.split(",")
    memory_limit_bytes = None if args.memory_limit_gib is None else int(args.memory_limit_gib * 1024**3)
    try:
        planned = plan_reference(
            root, args.kept, kept_root=args.kept_root, subset=args.subset, methods=methods,
            n_repeats=args.n_repeats, seed=args.seed, n_draws=args.n_draws, n_steps=args.n_steps,
            inputs_of=args.inputs_of, control=args.control, max_people=args.max_people,
            effect_inputs=effect_inputs, filesystem=filesystem, byte_budget=byte_budget,
            force_full_read=args.force_full_read, memory_limit_bytes=memory_limit_bytes)
    except (kept_mod.KeptRefused, explain_pkg.ExplainRefused, support.NotSupported) as error:
        _traceback(args)
        print(f"\nREFUSED: {error}", file=sys.stderr)
        return 1
    except ValueError as error:  # the reads over the byte budget, a setting out of range
        _traceback(args)
        print(f"\n{error}", file=sys.stderr)
        return 2
    metric_seconds = scoring_seconds(planned)
    _print_plan(planned, metric_seconds=metric_seconds)
    if args.dry_run:
        print("\n--dry-run: nothing explained, nothing written.")
        _entry.report(run_id=planned.run_id, state=planned.state, n_people=planned.n_people,
                      n_units=planned.n_units, methods=list(planned.methods),
                      **plan_record(planned, metric_seconds=metric_seconds))
        return 0
    if planned.state == "complete" and not args.overwrite:
        explanations.sweep_pieces(planned)  # what a process that died after finishing it left behind
        print(f"\nexplanation {planned.run_id} is already complete under {planned.directory}. Refusing rather than "
              "silently redoing it; --overwrite writes it again.", file=sys.stderr)
        _entry.report(run_id=planned.run_id, state="complete")
        return _entry.EXIT_ALREADY_COMPLETE
    from riseup.models import experiment as experiment_mod
    from riseup.preprocessing.io import run_marker

    try:
        # Registered as reading the dataset for the whole run (io/run_marker): exit 4 while a run writes what it
        # reads (the tables, the task's label files and split, the feature sets its units are assembled from).
        reads = experiment_mod.dataset_reads(planned.task, features=planned.inputs_record.get("stores") or ())
        with run_marker.reading(root, command=_entry.command_line("explain"), run_directory=planned.directory,
                                reads=reads, filesystem=filesystem):
            explanation = explanations.run(planned, score_for=lent_score_for(planned), pool=lent_pool(),
                                           overwrite=args.overwrite, device=args.device,
                                           command=_entry.command_line("explain"), byte_budget=byte_budget,
                                           force_full_read=args.force_full_read,
                                           memory_limit_bytes=memory_limit_bytes)
    except budget.OverBudget as error:  # a piece's read over the byte budget: exit 2, as at planning
        _traceback(args)
        print(f"\n{error}", file=sys.stderr)
        return 2
    except (kept_mod.KeptRefused, explain_pkg.ExplainRefused, artifacts.UntrustedModel, ValueError) as error:
        _traceback(args)
        print(f"\nREFUSED: {error}", file=sys.stderr)
        return 1
    # The attributions are counted from the manifest: read only where figures are drawn from them.
    n_attribution_rows = int(explanation.manifest["n_attribution_rows"])
    print(f"\nimportance       : {len(explanation.importance):,} rows; attributions: "
          f"{n_attribution_rows:,} rows; effects: {len(explanation.effects):,} rows")
    if explanation.metrics:
        m = explanation.metrics
        interval = "" if m["ci_low"] is None else f" [{m['ci_low']:.3f}, {m['ci_high']:.3f}]"
        pooled = " (the mean over rounds)" if m.get("rounds") else ""
        print(f"score            : {m['metric']} {m['value']:.3f}{interval} on these people{pooled}, for context")
        across = score_across_parts(explanation.manifest, m)
        if interval and across is not None:
            print(f"across the parts : [{across[0]:.3f}, {across[1]:.3f}] (Nadeau and Bengio's corrected interval of "
                  "the rounds' scores, which also counts another training run)")
    reproduced = explanation.manifest.get("reproduced")
    if reproduced is not None:
        error = (explanation.manifest.get("checks") or {}).get("reproduction_max_error")
        print(f"reproduced       : {'yes' if reproduced else 'NO'} (largest difference from the predictions the "
              f"rounds recorded: {error:.2g})")
    print(f"written to       : {explanation.directory}")
    saved = [] if args.no_figures else save_figures(explanation, overwrite=args.overwrite)
    if saved:
        print(f"figures          : {len(saved)} under figures/explain/{explanation.run_id}/")
    _entry.report(run_id=explanation.run_id, written_to=explanation.directory, in_sample=bool(planned.in_sample),
                  n_importance_rows=len(explanation.importance), n_attribution_rows=n_attribution_rows,
                  n_effect_rows=len(explanation.effects), figures=saved)
    return 0


#: What ``--help`` ends with: usage examples, printed line for line (``_entry.ExamplesHelpFormatter``).
HELP_EXAMPLES: str = """examples:
  # What would be explained, on how many people and units, at what cost; writes nothing.
  python -m riseup.run.explain --data-root data/my_study --kept ex-0123456789abcdef/classical --dry-run

  # The same model, explained on the people it was evaluated on.
  python -m riseup.run.explain --data-root data/my_study --kept ex-0123456789abcdef/classical

  # Its permutation control, explained the same way (its scoring models kept by --keep-scoring-models).
  python -m riseup.run.explain --data-root data/my_study --kept ex-0123456789abcdef/classical --control"""


def build_parser() -> argparse.ArgumentParser:
    from riseup.models.explain import explanations
    from riseup.models.explain import effects, permutation, tables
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
                     help="evaluate: the people the model held out (for a nested_cv model, the models the experiment "
                          "scored, each on the part its round held out, where the experiment kept them); select, fit "
                          "or all: those people instead, marked in sample.")
    who.add_argument("--methods", default=None, metavar="M,M",
                     help=f"A comma list of {list(tables.METHODS)}; every one that applies to the model when not "
                          "given. ale brings its spread and centred ICE lines with it.")
    who.add_argument("--effect-inputs", default=None, metavar="NAME[,NAME...]",
                     help="The inputs (the model's columns) whose ALE is read; when not given, those with the largest "
                          f"pooled permutation losses, up to {effects.DEFAULT_EFFECT_INPUTS} and at most "
                          f"{effects.DEFAULT_EFFECT_PER_GROUP} per input group, which needs permutation in the same "
                          "run.")
    who.add_argument("--n-repeats", type=int, default=permutation.MIN_REPEATS,
                     help=f"Permutation importance's shuffles per input (at least {permutation.MIN_REPEATS}).")
    who.add_argument("--seed", type=int, default=0,
                     help="Permutation importance's seed, and the people samples' (the local attributions', "
                          "occlusion's and the ICE lines').")
    who.add_argument("--n-draws", type=int, default=None,
                     help="People-resampling draws of permutation importance's interval; the experiment's bootstrap "
                          f"n when the reference names one, else {DEFAULT_N_DRAWS}.")
    who.add_argument("--n-steps", type=int, default=explanations.DEFAULT_N_STEPS,
                     help="Integrated gradients' points along the path (its completeness error falls as it grows).")
    who.add_argument("--max-people", type=int, default=explanations.DEFAULT_MAX_PEOPLE, metavar="N",
                     help="The most people per round whose units the local attributions (SHAP, linear, integrated "
                          "gradients) and occlusion read, drawn with --seed; permutation importance and ALE read "
                          "everyone.")
    model.add_argument("--control", action="store_true",
                       help="Explain the rung's permutation control (its first draw) in its place, the same way, "
                            "scored on the shuffled labels it was fitted on: its baseline and permutation losses are "
                            "one draw of chance, its attributions a pattern the model's should differ from. Needs the "
                            "control's scoring models kept (riseup.run.experiment --keep-scoring-models).")
    operations = parser.add_argument_group("run")
    operations.add_argument("--device", choices=list(train_config.DEVICES), default="auto",
                            help="Where a kept network computes; a table model runs on the CPU.")
    operations.add_argument("--no-figures", action="store_true",
                            help="Save no figure (they go under <data-root>/figures/explain/<run id>/ otherwise).")
    operations.add_argument("--overwrite", action="store_true",
                            help="Write a complete explanation (and its figures) again instead of refusing (exit "
                                 "3), or one stopped part-way from its first round instead of continuing it.")
    operations.add_argument("--dry-run", action="store_true",
                            help="Find the model, decide on whom and how, price the reads; write nothing.")
    operations.add_argument("--debug", action="store_true", help="Print the traceback of an error beside its message.")
    operations.add_argument(
        "--memory-limit-gib", type=_positive_gib, default=None, metavar="GIB",
        help="A kept network's memory ceiling for one round's hydrated arrays (default 4 GiB, "
             "models.data.memory.MEMORY_LIMIT_BYTES); every round is priced against it at planning, the dry run "
             "says the largest, and a round above it is refused before anything is explained. A property of the "
             "machine, in no identity.")
    budget.add_budget_arguments(operations)
    return parser


def _positive_gib(text: str) -> float:
    """A positive number of GiB (``--memory-limit-gib``), parsed as ``riseup.run.experiment``'s."""
    try:
        value = float(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"not a number of GiB: {text!r}") from error
    if not value > 0:
        raise argparse.ArgumentTypeError(f"the memory limit must be positive, got {text!r}")
    return value


def get_args(argv: list[str] | None = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    # A kept model may be a network: torch loads before riseup.preprocessing (skdh) on macOS (models/openmp.py).
    openmp.load_torch_first()
    from riseup.run import _entry

    return _entry.run_main("explain", run, get_args, argv)


if __name__ == "__main__":
    raise SystemExit(main())
