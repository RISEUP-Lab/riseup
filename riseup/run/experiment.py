"""Run an experiment: every rung of an experiment spec, fitted round by round, then scored.

    python -m riseup.run.experiment --data-root data/my_study \\
        --experiment specs/experiments/my_experiment.json

An **experiment spec** (``models/experiment.py``) names a task spec, a protocol
(``single_split``, ``nested_cv`` with ``inner`` ``holdout`` or ``cv``, ``descriptive``
(a clustering task's), or ``apply``;
``models.experiment.PROTOCOLS``), the **rungs** -- each a model and the inputs it reads --
and how the result is scored. The experiment builds the task's units once, fits
each (rung, round) as rounds of the **run tree** under ``runs/`` --
``task-<labelling>-<hash>/learner-<model>-<hash>/setting-<hash>/round-<role>-<hash>/``,
one directory per fit (``models/io/runs.py``), skipping any already complete,
so a crashed experiment resumes at the round it died on and two experiments
reaching one fit share it -- joins the predictions to the units as the
**scored rows**, and hands them to
``riseup.analysis`` (``analysis.experiment.evaluate``), which writes the
results and the experiment record under ``analysis/<analysis_id>/``.

That is the library's work (``riseup.experiments``, which the dashboard and a
notebook call too); this runner parses the command line, prints the plan and
the outcome, and maps each refusal to its exit code.

Flags for operations, the spec for the science: the command line says how the run executes; what changes a result's
meaning is in the spec, which is recorded and hashed. ``--set`` and ``--rungs``
edit the spec as it runs, and the edit is recorded with it.

Examples
--------

    # What would run, what each read costs, which rounds are already done. Fits nothing.
    python -m riseup.run.experiment --data-root data/my_study \\
        --experiment specs/experiments/my_experiment.json --dry-run

    # Two rungs only, the classical one on XGBoost instead.
    python -m riseup.run.experiment --data-root data/my_study \\
        --experiment specs/experiments/my_experiment.json \\
        --rungs dummy,classical --set rungs.classical.model=xgboost --set rungs.classical.params={}

``--rescore`` rewrites an existing record from its complete rounds -- the
results, the paired differences, the balance report and the trials -- without refitting
anything, and refuses when any round it needs is not complete
(``--overwrite`` refits and rescores, ``--rescore`` only rescores).

Options that bound or watch a run, carried to the library as one
``models.experiment.ExperimentOptions`` (in no identity): ``--search-hours H``
(a search pauses after H hours, resumably), ``--weights-budget-gib G`` (refuse
at planning when the kept weights would exceed G GiB), ``--wandb`` with
``--wandb-project`` (required) and ``--wandb-entity`` (track each round in the
user's own W&B account). Each is parsed and checked here. ``--search-hours``
pauses every search of the run once H hours have passed since fitting began: the
runner exits 5 (``EXIT_PAUSED``) and the same command continues the search.
``--weights-budget-gib`` refuses at planning, ``--dry-run`` included, when the
weights the experiment keeps are estimated above it (the plan prints the
estimate). ``--wandb`` tracks each round fitted: online on a local root, offline
on a ``gs://`` one, where W&B's files stay in each round's ``wandb/`` and nothing
is sent. A novelty experiment leaves ``task_evaluate`` sealed -- read on nothing
its record and this printout show -- until ``--unseal-evaluate``
(``experiments.novelty.evaluate_seal``); with ``--rescore`` it fits nothing.

Exit codes: 0 done (an ``apply`` experiment on a root without labels included:
predictions only), 1 refused (the task cannot run on this root, a rung cannot
run as written, the kept weights over ``--weights-budget-gib``, an array rung's
arrays over ``--memory-limit-gib``, ``analysis``
refused the rows, ``--rescore`` with a run missing, a result's path over a
Windows path limit: below) or a search whose every
trial failed, 2 bad arguments, a bad spec or a read over the byte budget
(``io.budget.OverBudget``, whichever read meets it: the plan's, the task's or
a fit's), 3 the
experiment is already recorded (``--rescore`` or ``--overwrite`` redoes it), 4
another process is fitting one of the rounds, 5 a search paused by
``--search-hours`` (``EXIT_PAUSED``), 6 the computer ran out of memory
(``_entry.EXIT_OUT_OF_MEMORY``; a search paused at the trial it hit, which the
same command continues), 143 stopped.

**A path too long for Windows is refused before anything is written.** On a
Windows with long paths off (``paths.path_length_limit``), a file whose path
is longer than 259 characters cannot be saved, and a round's path holds the
dataset folder's path, the label file's name and each model's. After
planning, which writes nothing, and before the plan is printed (``--dry-run``
included), the runner measures the longest path the plan's rounds write,
exactly (``models.io.runs.longest_round_path`` over
``models.experiment.round_shapes``: the roles and files its protocol and its
models write), and refuses, exit 1, when it is over the limit, saying in plain words by how much and what to shorten: the dataset
folder first, then the label file's or a model's name, or turning long paths
on (``experiments.places.long_path_refusal``). Exit 1 and not 2: the
arguments are well formed; it is this root on this machine that cannot hold
the results, as for a task the root cannot run.

What it writes
--------------
Fit rounds in the run tree under ``runs/`` and, through ``riseup.analysis``, the record under
``analysis/``. Both are individual-level: nothing here leaves the governed
environment except through an explicit export step.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

from riseup.models import openmp

# riseup.preprocessing is imported inside the functions, after _load_torch_if_needed:
# on macOS torch must load before skdh (models/openmp.py), and XGBoost must not
# share a process with a torch that has run threaded work, so torch is loaded
# only for an experiment that may run a model on it (models.registry.needs_torch).


#: A search paused by ``--search-hours``: nothing failed, nothing is recorded, and the same
#: command continues it. Beside ``_entry``'s codes (3 already complete, 4 a live run marker, 143 stopped).
EXIT_PAUSED: int = 5


def _load_torch_if_needed(experiment: str) -> None:
    """Load torch first when the spec file at ``experiment`` may run a model on torch
    (``models.registry.needs_torch``); leave it unloaded otherwise.

    A file that cannot be read or parsed is reported later, by
    ``load_experiment``.
    """
    from riseup.models import registry

    try:
        raw = json.loads(pathlib.Path(experiment).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if registry.needs_torch(raw):
        openmp.load_torch_first()


def _arrays_refusal() -> tuple[type[BaseException], ...]:
    """The arrays' memory ceiling refusal (``models.data.arrays.MemoryLimitExceeded``), where this run imported them.

    Looked up, never imported: importing ``arrays`` imports ``models.data.reader``, which loads torch, and a
    table-only experiment leaves torch unloaded (:func:`_load_torch_if_needed`), so importing it here loaded torch
    after ``skdh`` on every run, with ``models.openmp``'s one-thread warning. Only ``arrays`` raises the refusal, so a
    run that never imported it has none to catch.
    """
    arrays = sys.modules.get("riseup.models.data.arrays")
    return () if arrays is None else (arrays.MemoryLimitExceeded,)


def human(n_bytes):
    from riseup.preprocessing.io import budget

    return budget.human(n_bytes)


def _duration(hours: float) -> str:
    """A dry run's time in words: minutes under an hour, so a small root's rounds do not all read 0.00 h."""
    return f"{hours * 60:.1f} min" if hours < 1 else f"{hours:.2f} h"


def _print_plan(plan, args) -> None:
    from riseup.analysis import leaderboard
    from riseup.models import experiment as ex

    def counted(n: int) -> str:
        return f"{n:,}"

    spec = plan.spec
    task = plan.task_units
    if spec.protocol == "apply":
        _print_apply_plan(plan, args)
        return
    if getattr(spec, "novelty", None) is not None:
        _print_novelty_plan(plan, args)
        return
    print(f"store root       : {plan.root}")
    print(f"experiment       : {args.experiment}" + (f"  (--set {', '.join(args.set)})" if args.set else ""))
    value_task = spec.task.target_kind == "value"
    if spec.task.target_kind == "none":
        # A clustering with no labelling: units from the coverage table alone.
        print(f"task             : no labelling (a clustering; every result unvalidated) -> {task.spec.kind}, "
              f"unit L={spec.task.unit.length} step {spec.task.unit.step_size}")
        print(f"  units          : {counted(len(task.units))} units, "
              f"{counted(int(task.units['participant_id'].nunique()))} participants")
    elif value_task:
        print(f"task             : {spec.task.labelling} (a value per {spec.task.level}) -> {task.spec.kind}, "
              f"unit L={spec.task.unit.length} step {spec.task.unit.step_size}")
        print(f"  units          : {counted(int(task.counts['n_units'].sum()))} units, "
              f"{counted(int(task.counts['n_participants'].sum()))} participants")
        _print_constant_parts(plan, counted)
    else:
        print(f"task             : {spec.task.labelling} {dict(spec.task.classes)} -> "
              f"{task.spec.kind}, unit L={spec.task.unit.length} step {spec.task.unit.step_size}")
        by_class = task.counts.groupby("target", observed=True)[["n_units", "n_participants"]].sum()
        for target, row in by_class.iterrows():
            print(f"  {target:<14} : {counted(int(row['n_units']))} units, {counted(int(row['n_participants']))} "
                  "participants")
    if task.several_states is not None:
        _print_several_states(task, spec, counted)
    readings = [f"{r} (primary)" if i == 0 else r for i, r in enumerate(spec.matched_readings)]
    print("analyses         : " + ", ".join(["unmatched", *readings]))
    if spec.protocol == "single_split":
        from riseup.models.tasks import units as task_units

        parts = plan.rounds[0].subsets
        print(f"protocol         : single_split, 1 round: fit on {parts['fit']}, choose on {parts['select']}, "
              + (f"refit on both, score {parts['evaluate']}" if spec.refit else
                 f"score {parts['evaluate']} with the model chosen (refit false)"))
        if spec.task.target_kind != "classes":  # a value task, or a clustering with no labelling: people only
            people = task.units[["participant_id", task_units.TASK_SET_COLUMN]].drop_duplicates()
            for name in parts.values():
                n = int((people[task_units.TASK_SET_COLUMN] == name).sum())
                print(f"  {name:<14} : {counted(n)} participants")
        else:
            people = task.units[["participant_id", task_units.TASK_SET_COLUMN, "target"]].drop_duplicates()
            for name in parts.values():
                mine = people.loc[(people[task_units.TASK_SET_COLUMN] == name).to_numpy(dtype=bool), "target"]
                held = mine.value_counts()
                print(f"  {name:<14} : " + ", ".join(f"{counted(int(held.get(c, 0)))} {c}"
                                                     for c in spec.task.class_names) + " participants")
    elif spec.protocol == "descriptive":
        everyone = (f"the people split {spec.task.split!r} holds out from pre-training" if spec.task.split is not None
                    else "every person with coverage (no split)")
        print(f"protocol         : descriptive, 1 round per rung: fitted on and assigning {everyone}; nothing "
              f"chosen, nothing held out: every result reads \"{ex.DESCRIPTIVE_MARK}\"")
    else:
        k_parts = task.n_folds
        each = ("each fitted on K - 2 parts, chosen on the next part, refitted on both, scoring the held-out part"
                if spec.inner == "holdout" else
                "each chosen by an inner cross-validation over its K - 1 parts, refitted on them, scoring the "
                "held-out part")
        chosen = ("by the inner scheme over every part" if spec.inner == "cv" else
                  "the setting with the best mean over the outer rounds")
        print(f"protocol         : nested_cv (inner {spec.inner}), {k_parts} outer rounds over K = {k_parts} parts "
              f"(read from the split), {each}; then the final round, {chosen}, fitted on every part: the kept model "
              "(it has no untouched data of its own, its expected performance is the rounds' pooled "
              "result, each round's own choice pooled: the rung's own row in leaderboard (b), and for the overall "
              f"choice the procedure row {leaderboard.OVERALL_RUNG})")
    print(f"weighting        : {spec.weighting}")
    jobs = plan.jobs
    preview = {}
    if spec.task.clustering and getattr(args, "dry_run", False):
        # What each clustering rung will pool: read now, fitted on nothing.
        from riseup.preprocessing.io import budget

        preview = ex.clustering_preview(
            plan, byte_budget=budget.budget_from_args(args), force_full_read=args.force_full_read,
            memory_limit_bytes=None if args.memory_limit_gib is None else int(args.memory_limit_gib * 1024**3))
    for rung in spec.rungs:
        inputs = ", ".join(rung.sources or rung.channels) or "no input"
        permuted = ("each person takes another person's values, within their part" if value_task
                    else "each person's class permuted within their part; unmatched reading only")
        print(f"  rung {rung.name:<18}: {rung.model} ({rung.input_kind}, {rung.level}) on {inputs}"
              + (f"  [control: {permuted}]" if rung.permute_targets else ""))
        mine = jobs.loc[jobs["rung"] == rung.name]
        n_fits = int(mine["n_fits"].sum())
        n_inner = max((len(i) for i in mine["inner"] if i), default=0)
        how = [f"{rung.search['method']} search, {int(mine['n_trials'].max())} trials per round"
               if rung.search is not None else "no search"]
        if n_inner:
            how.append(f"each over up to {n_inner} inner rounds, then a refit")
        elif spec.protocol == "nested_cv" or spec.refit:
            how.append("scored on the select part, then a refit on the fit and select parts")
        outer = mine.loc[mine["outer"] != ex.FINAL_ROUND]
        final = mine.loc[mine["outer"] == ex.FINAL_ROUND]
        rounds_text = f"{len(outer)} round{'s' if len(outer) != 1 else ''}"
        if len(final):
            rounds_text += f" + the final round ({int(final['n_fits'].sum())} of them)"
        print(f"    {'':<18}  {', '.join(how)}: {n_fits:,} models trained over {rounds_text}")
        kept = plan.weights.get(rung.name) or {"sets": 0, "bytes": 0, "bytes_each": 0}
        keeping = {"chosen": "the deployable model", "all": "the deployable model and every setting's select "
                   "weights", "top_k": f"the deployable model and the {rung.top_k} best settings' select weights"}
        print(f"    {'':<18}  weights kept: ~{human(kept['bytes'])} ({kept['sets']} set(s) of ~{human(kept['bytes_each'])}"
              f" each: {keeping[rung.keep_weights] if kept['sets'] else 'nothing'}; an upper estimate)")
        if rung.search is not None:
            for line in _selection_counts(plan, outer):
                print(f"    {'':<18}  {line}")
        if rung.name == next(r.name for r in spec.rungs if r.base == rung.base):  # once per rung, not per seed
            for line in _pooling_lines(preview.get(rung.name)):
                print(f"    {'':<18}  {line}")
    for name, body in spec.covariate_sets.items():
        exempt = f"; exempt {list(body.exempt)} ({body.reason})" if body.exempt else ""
        version = plan.covariates_source_versions.get(name)
        print(f"  covariates {name:<12}: {len(body.names)} covariate(s), table version {version}{exempt}")
    for name, body in spec.night_sets.items():
        reached = ", ".join(f"{column} {counted(n)}" for column, n in (plan.night_counts.get(name) or {}).items())
        print(f"  nights {name:<16}: {', '.join(body.columns)} by {', '.join(body.statistics)}, min_nights "
              f"{body.min_nights}; units holding min_nights usable nights: {reached}")
    for name, entry in getattr(plan, "embeddings", {}).items():
        body = spec.embedding_sets[name]
        print(f"  embeddings {name:<12}: {entry['embedder']} {dict(body.params)} on "
              + ", ".join(f"{c} ({t})" for c, t in body.transforms)
              + (f"; run {entry['run_id']} ({entry['state']}, {entry['n_parts_done']}/{entry['n_parts']} parts), "
                 if entry["run_id"] is not None else
                 # A set fitted on people: one run per job, each its statistics fitted on that job's fit people.
                 f"; {entry['n_runs']} runs, one per job, {entry['n_runs_complete']} complete "
                 f"({entry['n_parts_done']}/{entry['n_parts']} parts), ")
              + f"{counted(entry['n_windows'])} windows, ~{human(entry['estimated_bytes'])}")
        if entry["n_not_embeddable"]:
            print(f"    {'':<18}  {counted(entry['n_not_embeddable'])} window(s) given no vector (a channel never "
                  "recorded): the rungs reading this set do not score them")
    pending = [name for name, entry in getattr(plan, "embeddings", {}).items() if entry["state"] != "complete"]
    if pending:
        print(f"  not computed yet: {', '.join(pending)}; fitting is refused until they are: "
              f"{ex.embed_command(plan, pending)}")
    for entry in plan.not_applicable:
        print(f"  not applicable   : rung {entry['rung']}, stratum {entry['stratum']} -- {entry['reason']} "
              f"({', '.join(entry['covariates'])} from {', '.join(entry['families'][:4])}"
              f"{', ...' if len(entry['families']) > 4 else ''})")
    states = jobs["state"].value_counts().to_dict()
    print(f"{ex.PROGRESS_LABEL:<17}: {len(jobs)}, one model in one round each, the final round included (what the "
          "progress bar counts) -- " + ", ".join(f"{n} {s}" for s, n in sorted(states.items()))
          + " (each one's least complete round among those its spec determines -- its select, inner and refit "
          f"rounds in the run tree; {ex.UNRESOLVED}: a searched one's rounds are drawn as it runs, so only its "
          "first round is read)")
    print(f"models trained   : {int(jobs['n_fits'].sum()):,} in total (a model round may train its model several "
          "times: a search's trials, inner rounds and refit counted; each trial's seconds are recorded in the "
          "experiment record's trials)")
    budget_text = ("" if getattr(args, "weights_budget_gib", None) is None
                   else f", within --weights-budget-gib {args.weights_budget_gib:g}")
    print(f"weights kept     : ~{human(plan.weights_bytes)} in total (an upper estimate from each rung's "
          f"settings){budget_text}")
    for name, n_bytes in plan.priced.items():
        print(f"  read {name:<40}: {'unpriced' if n_bytes is None else '~' + human(n_bytes)}")


def _print_novelty_plan(plan, args) -> None:
    """A novelty experiment's plan: its people, starts and cold person-years per
    subset, what chooses, each rung's stream rounds, and what one round reads; with ``--dry-run``, the estimates
    (``models.novelty.experiment.estimate``: person-days, rows, bytes, hours, from a measured sample)."""
    from riseup.models.novelty import experiment as novelty_experiment
    from riseup.preprocessing.io import budget

    def counted(n: int) -> str:
        return f"{n:,}"
    spec, novelty = plan.spec, plan.novelty
    print(f"store root       : {plan.root}")
    print(f"experiment       : {args.experiment}" + (f"  (--set {', '.join(args.set)})" if args.set else ""))
    print(f"task             : {spec.task.labelling} {dict(spec.task.classes)} -> {spec.task.kind} (online novelty "
          f"detection), anchors {spec.task.anchors}, resumes {spec.task.resumes}, hot window "
          f"{plan.task_units.state.hot_window[0]} days; quiet period {novelty.refractory} days after an alarm "
          "(quiet_period_days, the same under every labelling read)")
    print(f"people           : {counted(len(novelty.people))} held out from pre-training, each scored on their own "
          "past by every stream round")
    for row in novelty.counts.itertuples():
        print(f"  {str(row.task_set):<14} : {counted(int(row.n_people))} people with a span, "
              f"{counted(int(row.n_starts))} scored starts ({counted(int(row.n_start_holders))} people), "
              f"{row.control_cold_years:,.1f} controls' cold person-years")
    print(f"protocol         : single_split; chosen on {novelty.selection_label} (every rung fits nothing across "
          "people), read on every scored subset; budgets "
          f"{spec.novelty['budget']['strict']:g} (strict, the choice's) and {spec.novelty['budget']['lenient']:g} "
          "(lenient) false alarm(s) a controls' cold person-year")
    print("task_evaluate    : " + ("unsealed by --unseal-evaluate: the record reads it" if novelty.unseal_evaluate
                                   else "sealed: scored by every round, read on nothing the record or the printout "
                                        "shows, until --unseal-evaluate (a recorded experiment unsealed stays so)"))
    print("alarm grids      : each rung's rounds read through its grid's configurations, each threshold calibrated "
          "on the selection data (no round re-run)")
    for grid_name, blocks in spec.novelty["alarm_grids"].items():
        named = [r.name for r in spec.rungs if r.alarm_grid == grid_name]
        parts = "; ".join(f"M{', M'.join(str(m) for m in b['top_m'])} x {len(b['alarm_policies'])} "
                          f"polic{'y' if len(b['alarm_policies']) == 1 else 'ies'}" for b in blocks)
        n = sum(len(b["top_m"]) * len(b["alarm_policies"]) for b in blocks)
        print(f"  grid {grid_name:<18}: {n} configuration(s) ({parts}); rung(s) {', '.join(named)}")
    for rung in spec.rungs:
        mine = plan.jobs.loc[plan.jobs["rung"] == rung.name]
        how = (f"{rung.search['method']} search, {int(mine['n_trials'].max())} trials" if rung.search is not None
               else "no search, 1 trial")
        print(f"  rung {rung.name:<18}: {rung.model} (stream) on domains {', '.join(d for d, _ in rung.domains)}; "
              f"{how}: one stream round each")
    per_round = novelty.per_round_bytes
    print(f"stream rounds    : {novelty.n_rounds} in total, each reading its inputs once")
    for name, n_bytes in plan.priced.items():
        print(f"  read {name:<40}: {'unpriced' if n_bytes is None else '~' + human(n_bytes)}")
    if per_round is not None:
        print(f"  read in total{'':<33}: ~{human(per_round * novelty.n_rounds)} over every round")
    if getattr(args, "dry_run", False):
        found = novelty_experiment.estimate(plan, filesystem=plan.filesystem, byte_budget=budget.budget_from_args(args),
                                            force_full_read=args.force_full_read, workers=getattr(args, "workers", None))
        print(f"person-days      : {found['person_days']:,} to score in each round (the daily rows of the people held "
              "out from pre-training); "
              f"measured on {found.get('sample_people', 0)} people spread over the record lengths, scored in each of "
              f"{found.get('workers', 1)} process(es) at once (the machine as busy as a round keeps it), in memory, "
              "written nowhere; the time is a round's over those processes kept busy")
        for name, est in found["rungs"].items():
            if est.get("note"):
                # A population comparator rung: its table's read is priced above, its scoring not timed.
                read = est.get("reference_read_bytes")
                print(f"  rung {name:<18}: {est['note']}; its table {est['reference']} "
                      + ("is held on the root" if read is None else f"reads ~{human(read)} of the peers once"))
                continue
            cost = ", ".join(f"{w} ~{s * 1e6:,.0f} µs" for w, s in est["seconds_per_window"].items())
            each = ", ".join(f"{w} ~{_duration(h)}" for w, h in est["hours_per_round"].items())
            print(f"  rung {name:<18}: a window {cost}; a round {each}; {est['rows_per_round']['scores']:,} score "
                  f"rows (~{human(est['bytes_per_round']['scores'])}) and {est['rows_per_round']['feature_scores']:,} "
                  f"feature-score rows (~{human(est['bytes_per_round']['feature_scores'])}) a round; "
                  f"{est['rounds']} round(s) ~{_duration(est['hours'])}")
        _print_record_step(plan, found)


def _print_record_step(plan, found: dict) -> None:
    """The record step's estimated memory (``experiments.novelty.record_peak_bytes``): a process's peak for the largest
    layout it builds -- the selection data's people over the longest record in ``daily``, which sets every layout's
    width -- and the processes ``--record-workers`` gives it. Parametric in the longest record: a root whose
    records are shorter than its longest pays less than this says. Compared with a container's cap where there is
    one, else with this computer's memory, warned about where close to it (``io.processes.memory_warning``), never
    refused."""
    from riseup.experiments import novelty as record_step
    from riseup.models.novelty import experiment as novelty_experiment
    from riseup.models.novelty import rounds as stream_rounds
    from riseup.preprocessing.outcomes import splits as split_rules

    novelty, spec = plan.novelty, plan.spec
    counts = novelty.counts.set_index(novelty.counts["task_set"].astype(str))
    read = list(novelty.selection_subsets) + ([] if not novelty.unseal_evaluate
                                              else [split_rules.TASK_SET_SHORT_NAMES["evaluate"]])

    def people_in(subsets) -> int:
        return int(sum(int(counts.loc[s, "n_people"]) for s in subsets if s in counts.index))

    # A round's rows read: its scores, and with a per-domain accumulator in the rung's grid its domain scores from
    # feature_scores; and a post-hoc block's rows, its features and domains. Each a share of the feature-score rows,
    # whose outputs are every feature, each ensemble member's, and the domains.
    lent = record_step.scorings(plan)
    n_held_out = max(people_in(counts.index), 1)
    selection = people_in(novelty.selection_subsets)
    fit, select = split_rules.TASK_SET_SHORT_NAMES["fit"], split_rules.TASK_SET_SHORT_NAMES["select"]
    replicated = tuple(novelty.selection_subsets) == (fit, select)
    selection_ids = set(plan.task_units.units.loc[plan.task_units.units["task_set"].astype("string").isin(
        list(novelty.selection_subsets)).fillna(False).to_numpy(dtype=bool), "participant_id"].astype(str))
    parts = [len(b) for b in stream_rounds.batches(plan.root, selection_ids, epoch_length_s=spec.task.unit.epoch_length_s,
                                                   filesystem=plan.filesystem)]
    block = max((sum(parts[i:i + record_step.POSTHOC_PARTS]) for i in range(0, len(parts), record_step.POSTHOC_PARTS)),
                default=0)
    days = int(found.get("longest_record_days") or 0)
    est = calibrating_peak = None
    for rung in spec.rungs:
        found_rung = found["rungs"].get(rung.name)
        if found_rung is None or "rows_per_round" not in found_rung:
            continue
        reads_domains = lent[rung.name].reads_domains
        n_features = len(novelty_experiment.stream_inputs(rung, spec)[0]["features"])
        n_domains = len(rung.domains)
        outputs = n_features * (1 + len(rung.params.get("members") or [])) + n_domains
        feature_rows = found_rung["rows_per_round"]["feature_scores"] / n_held_out   # a pretrain_held_out person's, a round
        rows = found_rung["rows_per_round"]["scores"] + (feature_rows * n_held_out * n_domains / outputs
                                                         if reads_domains else 0)
        mine = record_step.record_peak_bytes(
            rows=int(rows * people_in(read) / n_held_out), people=selection, days=days,
            fit_people=people_in([fit]) if replicated else 0, select_people=people_in([select]) if replicated else 0,
            block_rows=int(feature_rows * block * (n_features + n_domains) / outputs),
            extra_outputs=n_domains if reads_domains else 0)
        est = mine if est is None or mine["peak"] > est["peak"] else est
        # The fit step's calibration of one of this rung's rounds, in the main process, over the selection data.
        calibrating = record_step.calibration_peak_bytes(
            rows=int(rows * selection / n_held_out), people=selection, days=days,
            extra_outputs=n_domains if reads_domains else 0)
        if calibrating_peak is None or calibrating["peak"] > calibrating_peak[1]["peak"]:
            calibrating_peak = (rung.name, calibrating, n_domains if reads_domains else 0)
    if calibrating_peak is not None:
        _print_fit_step(plan, calibrating_peak, selection=selection, days=days)
    if est is None:
        return
    n = record_step.record_processes(plan, len(spec.rungs))
    phase = max(est["phases"], key=est["phases"].get)
    print(f"record step      : ~{human(est['peak'])} a process at its peak ({phase}; the selection data's "
          f"{selection:,} people x {days:,} days, the longest record in daily, which sets every layout's width), "
          f"{n} process(es) at once (--record-workers; default {record_step.REMOTE_RECORD_PROCESSES} on a remote root, "
          f"min(--workers, rungs) on a local one): ~{human(est['peak'] * n + record_step.RECORD_MAIN_BYTES)} with the "
          "main process beside them; "
          "from constants measured at a few thousand people (experiments.novelty.record_peak_bytes), and an upper "
          "bound where most records are shorter than the longest")
    from riseup.preprocessing.io import processes

    total = est["peak"] * n + record_step.RECORD_MAIN_BYTES
    cap = processes.container_memory_bytes()
    if cap is not None:
        fits = total <= processes.MEMORY_SHARE * cap
        print(f"  against the cap: ~{human(total)} of the container's {human(cap)} (/sys/fs/cgroup/memory.max): "
              + ("fits, with a tenth to spare" if fits else
                 f"over 0.9 of it: pass --record-workers {max(1, n - 1)}" if n > 1 else "over 0.9 of it even alone"))
    else:
        # No container: the computer's own memory, which a laptop may have less of than the estimate (a warning, never
        # a refusal: the estimate is an upper bound where most records are shorter than the longest).
        close = processes.memory_warning(total, what="the record step")
        if close is not None:
            fewer = f"; --record-workers {max(1, n - 1)} holds less" if n > 1 else ""
            print(f"  WARNING: {close}{fewer}", file=sys.stderr)


def _print_fit_step(plan, fit: tuple[str, dict, int], *, selection: int, days: int) -> None:
    """The fit step's estimated memory: the main process calibrating one round on the selection data
    (``experiments.novelty.calibration_peak_bytes``, the largest over the rungs, since it calibrates one round at a
    time) while ``--workers`` processes score the next (``models.novelty.rounds.PROCESS_BYTES`` each). Compared with a
    container's cap where there is one: whether the sum keeps a tenth free, and if not the most workers that would,
    from this estimate; else with this computer's memory (``io.processes.memory_warning``). Never refused."""
    from riseup.models.novelty import rounds as stream_rounds
    from riseup.preprocessing.io import processes

    name, est, n_domains = fit
    workers = plan.novelty.workers if plan.novelty.workers is not None else stream_rounds.default_workers()
    phase = max(est["phases"], key=est["phases"].get)
    total = est["peak"] + int(workers) * stream_rounds.PROCESS_BYTES
    grids = f", with {n_domains} domain grid(s) laid out" if n_domains else ""
    print(f"fit step         : the main process calibrates each round on the selection data while the workers score "
          f"the next: ~{human(est['peak'])} at its peak (rung {name}'s grid{grids}; {phase}; {selection:,} people x "
          f"{days:,} days), beside {workers} worker(s) (--workers) at ~{human(stream_rounds.PROCESS_BYTES)} each: "
          f"~{human(total)}; from the record step's measured constants (experiments.novelty.calibration_peak_bytes)")
    cap = processes.container_memory_bytes()
    if cap is not None:
        share = processes.MEMORY_SHARE * cap
        if total <= share:
            print(f"  against the cap: ~{human(total)} of the container's {human(cap)} (/sys/fs/cgroup/memory.max): fits, "
                  "with a tenth to spare")
        else:
            most = int((share - est["peak"]) // stream_rounds.PROCESS_BYTES)
            print(f"  against the cap: ~{human(total)} of the container's {human(cap)}: over 0.9 of it; "
                  + (f"at most --workers {most} keeps a tenth free beside the calibration" if most >= 1 else
                     "the calibration alone leaves no room for a worker"))
    else:
        close = processes.memory_warning(total, what="the fit step")
        if close is not None:
            print(f"  WARNING: {close}", file=sys.stderr)


def _print_several_states(task, spec, counted) -> None:
    """The warning about people in several states, with a capped sample of ids.

    The full list goes into the experiment record (``several_states``); a console
    prints summaries and capped samples only.
    """
    import textwrap

    from riseup.models.tasks import units as task_units

    people = task.several_states
    text = task_units.several_states_warning(
        people, n_people=int(task.units["participant_id"].nunique()), labelling=spec.task.labelling,
        target_kind=spec.task.target_kind, level=spec.task.level, count=counted,
        listed="in the experiment's record (record.json, several_states)")
    print("warning          : " + textwrap.fill(text.split("\n\n")[0], width=100,
                                                 subsequent_indent=" " * 19))
    for paragraph in text.split("\n\n")[1:]:
        print(textwrap.fill(paragraph, width=100, initial_indent=" " * 19, subsequent_indent=" " * 19))
    shown = people.head(task_units.SEVERAL_STATES_SHOWN)
    words = [f"{row.participant_id} ({task_units.held_words(row.held, spec.task.target_kind)})"
             for row in shown.itertuples(index=False)]
    print(f"  first {len(shown)}       : " + "; ".join(words))


def _print_constant_parts(plan, counted) -> None:
    """A value task's parts (or task sets) whose values do not vary: counted and printed, never refused."""
    from riseup.models.tasks import units as task_units

    task = plan.task_units
    by = task_units.TASK_SET_COLUMN if plan.spec.protocol == "single_split" else "outer_fold"
    units = task_units.with_occasions(task.units, task.occasions) if task.occasions is not None else task.units
    flat = task_units.constant_value_parts(units, level=plan.spec.task.level, by=by, occasions=task.occasions)
    what = "task set(s)" if by == task_units.TASK_SET_COLUMN else "part(s)"
    print(f"  constant values: {counted(len(flat))} {what} whose values do not vary"
          + (f" ({', '.join(str(p) for p in flat)}): R² is undefined there, counted in the results" if flat else ""))


def _print_apply_plan(plan, args) -> None:
    """The plan of an ``apply`` experiment: each rung's kept model, its application, what the root's labels give."""

    spec = plan.spec
    task = plan.task_units
    print(f"store root       : {plan.root}")
    print(f"experiment       : {args.experiment}" + (f"  (--set {', '.join(args.set)})" if args.set else ""))
    print(f"task             : {spec.task.labelling} {dict(spec.task.classes)} -> {spec.task.kind}, unit "
          f"L={spec.task.unit.length} step {spec.task.unit.step_size} (the units built without a label file or a "
          "split)")
    labelled = any(planned.labelled for planned in plan.applications.values())
    if labelled:
        by_class = task.counts.groupby("target", observed=True)[["n_units", "n_participants"]].sum()
        for target, row in by_class.iterrows():
            print(f"  {target:<14} : {int(row['n_units']):,} units, "
                  f"{int(row['n_participants']):,} participants")
    else:
        print(f"  no label file  : {spec.task.labelling!r} is not on this root: predictions only, nothing scored")
        print("  validated      : false -- nothing here validates the predictions: unvalidated pseudo-labels")
    print("protocol         : apply, each rung's kept model scoring every unit; nothing fitted")
    for name, planned in plan.applications.items():
        record = planned.kept.record
        rule = record["decision_rule"]["threshold"]
        print(f"  rung {name:<18}: {planned.kept.reference} -> {record['learner']['model']} ({record['format']}), "
              f"kept round {planned.kept.round_id}")
        print(f"    {'':<18}  application {planned.run_id} ({planned.state}); decides by threshold "
              f"{'none' if rule is None else rule}")
        if planned.same_cohort:
            print(f"    {'':<18}  note: {planned.same_cohort}")
        for warning in planned.domain.get("warnings", []):
            print(f"    {'':<18}  WARNING: {warning}")
        for notice in planned.domain.get("notices", []):
            print(f"    {'':<18}  note: {notice}")
    for name, n_bytes in plan.priced.items():
        print(f"  read {name:<40}: {'unpriced' if n_bytes is None else '~' + human(n_bytes)}")


def _pooling_lines(entry: dict | None) -> list[str]:
    """A clustering rung's ``--dry-run`` lines: per subset its keys and units per
    key, the share of keys imputed per column (its pooled SDs apart), and Ward's memory against the limit. Exact
    counts (every count RISE UP prints is)."""
    if not entry:
        return []
    lines = []
    for subset, report in entry["subsets"].items():
        units = report["units_per_key"]
        shares = report["imputed_share"]
        sds = {c: v for c, v in shares.items() if c.endswith("__pooled_sd")}
        means = {c: v for c, v in shares.items() if c not in sds}
        text = (f"{subset}: {report['n_keys']} keys, units per key median {units['median']:g} "
                f"({units['min']}-{units['max']})" if report["n_keys"] else f"{subset}: no key")
        if means:
            # Columns grouped by their share, so a family imputed together reads as one line (every column named).
            groups: dict[float, list[str]] = {}
            for column, share in means.items():
                groups.setdefault(round(100 * (share or 0.0), 1), []).append(column)
            text += f"; keys imputed (any column {100 * report['any_imputed_share']:.1f}%): " + "; ".join(
                f"{share:.1f}% on {', '.join(columns)}" for share, columns in sorted(groups.items()))
        if sds:
            worst = max(sds.values())
            text += (f"; pooled SDs imputed on up to {100 * worst:.1f}% of keys (fewer than 3 units with a value; "
                     "no refusal threshold)")
        lines.append(text)
    memory = entry.get("memory")
    if memory:
        lines.append(f"memory: at least {human(memory['bytes'])} for {memory['n_keys']:,} keys (Ward's condensed "
                     f"distances, n(n-1)/2 float64s) against the limit {human(memory['limit_bytes'])} "
                     "(--memory-limit-gib)")
    return lines


def _selection_counts(plan, jobs) -> list[str]:
    """Per outer round of a searched rung, its trials against the people per class the target is computed on,
    exact (every count RISE UP prints is), so a reader sees how many settings are ranked on how few people before
    running the search. No refusal, however few.

    The selection data: ``task_select`` under ``single_split``; the select part
    of each outer round under ``nested_cv`` with ``inner: "holdout"``; each
    inner round's select part under ``inner: "cv"`` (the target is their mean).
    People are counted in every class they hold a unit of.
    """
    from riseup.models.tasks import units as task_units

    units = plan.task_units.units
    classes = list(plan.spec.task.class_names)
    if classes:
        people = units[["participant_id", "target"]].astype({"target": str}).drop_duplicates()
    else:  # a value task: the people, with no class to split them by
        people = units[["participant_id"]].drop_duplicates()

    def counts(mask) -> str:
        if not classes:
            return f"{int(mask.to_numpy(dtype=bool).sum())}"
        held = people.loc[mask.to_numpy(dtype=bool), "target"].value_counts()
        return ", ".join(f"{int(held.get(c, 0))} {c}" for c in classes)

    lines = []
    for _, job in jobs.iterrows():
        rnd = plan.rounds[int(job["round"])]
        trials = int(job["n_trials"])
        if rnd.subsets is not None:
            subset = units.drop_duplicates("participant_id").set_index("participant_id")[task_units.TASK_SET_COLUMN]
            mask = people["participant_id"].map(subset) == rnd.subsets["select"]
            lines.append(f"{trials} trials ranked on {rnd.subsets['select']}: {counts(mask)} participants")
        elif rnd.inner is not None:
            parts = units.drop_duplicates("participant_id").set_index("participant_id")["outer_fold"]
            by_part = "; ".join(
                f"part {j}: {counts(people['participant_id'].map(parts) == j)}" for _, j in rnd.inner)
            lines.append(f"round o{rnd.outer}: {trials} trials ranked on the mean over the inner select parts -- "
                         f"{by_part} participants")
        else:
            parts = units.drop_duplicates("participant_id").set_index("participant_id")["outer_fold"]
            mask = people["participant_id"].map(parts) == rnd.select_part
            lines.append(f"round o{rnd.outer}: {trials} trials ranked on part {rnd.select_part}: {counts(mask)} "
                         "participants")
    return lines


def _print_not_held_out(root, filesystem, split: str, byte_budget) -> None:
    """How many of the split's participants sit outside ``pretrain_held_out``: only ``pretrain_held_out``
    participants are scored.

    Information for whoever plans a run, recorded in no identity. A split
    drawn with ``--pretrain-held-out-fraction 1`` puts nobody outside it.
    """
    from riseup.preprocessing.outcomes import split_files, splits

    frozen = split_files.read_frozen_split(root, split, filesystem=filesystem, byte_budget=byte_budget,
                                           allow_unfrozen=True)
    outside = int((~splits.in_set(frozen.frame, splits.PRETRAIN_HELD_OUT)).sum())
    print(f"not held out     : {outside:,} of split {split!r}'s {len(frozen.frame):,} participants are not held out "
          "from pre-training: they are in no outer fold and are not scored (only the people held out from "
          "pre-training are)")


def run(args: argparse.Namespace) -> int:
    _load_torch_if_needed(args.experiment)
    from riseup.run import _entry
    from riseup.preprocessing.io import budget, paths, workbench

    try:
        root, filesystem = workbench.resolve_data_root(args.data_root)
    except Exception as error:  # noqa: BLE001 -- the message is the product
        _traceback(args)
        print(f"could not resolve a store root: {error}", file=sys.stderr)
        return 2

    from riseup import experiments
    from riseup.models.tasks import support

    only = None if args.rungs is None else [r.strip() for r in args.rungs.split(",") if r.strip()]
    try:
        spec = experiments.load(args.experiment, overrides=args.set, only_rungs=only)
    except FileNotFoundError as error:
        _traceback(args)
        print(f"bad configuration: {error}", file=sys.stderr)
        return 2
    except experiments.SpecRefused as error:
        _traceback(args)
        print(f"bad experiment spec: {error}", file=sys.stderr)
        return 2

    byte_budget = budget.budget_from_args(args)
    options = _options(args)
    try:
        plan = experiments.prepare(root, spec, filesystem=filesystem, byte_budget=byte_budget,
                                   force_full_read=args.force_full_read, options=options)
    except budget.OverBudget as error:  # the plan's own pricing (experiment.BudgetRefused) or a read of the task's
        _traceback(args)
        print(f"\n{error}", file=sys.stderr)
        return 2
    except support.NotSupported as error:
        _traceback(args)
        print(f"\nREFUSED: the task cannot run on this root: {error}", file=sys.stderr)
        return 1
    except (ValueError, NotImplementedError) as error:  # an ExperimentError (the weights budget among them)
        _traceback(args)
        print(f"\nREFUSED: {error}", file=sys.stderr)
        return 1
    from riseup.experiments import places

    refusal = places.long_path_refusal(plan, limit=paths.path_length_limit())
    if refusal is not None:
        print(f"\nREFUSED: {refusal}", file=sys.stderr)
        return 1
    _print_plan(plan, args)

    if args.rescore:
        try:
            experiments.check_rescore(plan)
        except experiments.RescoreRefused as error:
            print(f"\nREFUSED: {error}", file=sys.stderr)
            return 1

    if args.dry_run:
        if spec.protocol != "apply" and spec.task.split is not None:  # apply, and split null, read no split
            _print_not_held_out(root, filesystem, spec.task.split, byte_budget)
        print("\n--dry-run: nothing fitted, nothing written. Each (rung, round) above would be fitted as rounds of "
              f"the run tree under {root}/runs/ (task-*/learner-*/setting-*/round-*/).")
        _entry.report(n_fit_runs=len(plan.jobs), states=plan.jobs["state"].value_counts().to_dict())
        if spec.protocol != "apply":
            # The plan as plain data, exact, for the dashboard (riseup.experiments.compose.plan_summary).
            from riseup.experiments import compose

            _entry.report(plan=compose.plan_summary(plan))
        return 0

    from riseup.models import search

    try:
        outcome = experiments.run_rounds(
            plan, device=args.device, overwrite=args.overwrite, command=_entry.command_line("experiment"),
            byte_budget=byte_budget, force_full_read=args.force_full_read,
            memory_limit_bytes=None if args.memory_limit_gib is None else int(args.memory_limit_gib * 1024**3),
            rescore=args.rescore, options=options,
        )
    except search.SearchOutOfMemory as paused:
        # The machine's, never the setting's (models.search): the search is paused at the trial, nothing recorded for
        # it, and the same command continues it. Said and recorded as every run out of memory is (_entry).
        print(f"\nOUT OF MEMORY: {paused}. Nothing scored, no experiment recorded.", file=sys.stderr)
        _entry.report(**{_entry.OUT_OF_MEMORY_KEY: True}, paused=str(paused.path), n_trials_finished=paused.n_visits)
        return _entry.EXIT_OUT_OF_MEMORY
    except search.SearchPaused as paused:
        # Not an error: the record says "paused", nothing is scored or recorded, and the same
        # command continues the search where it stopped, trial for trial.
        print(f"\nPAUSED: --search-hours {args.search_hours:g} is up: {paused}. Nothing scored, no experiment "
              "recorded; the finished trials are kept in the search record and the rounds of the run tree.",
              file=sys.stderr)
        _entry.report(paused=str(paused.path), n_trials_finished=paused.n_visits)
        return EXIT_PAUSED
    except search.SearchFailed as failed:
        # Not a refusal of the spec: a run whose every trial of a search failed, each with its reason in the
        # search record; nothing can be chosen, so nothing is scored or recorded.
        _traceback(args)
        print(f"\nFAILED: {failed}\nThe finished trials are kept in the search record and the rounds of the run "
              "tree; nothing scored, no experiment recorded.", file=sys.stderr)
        return 1
    except budget.OverBudget as error:  # a fit's read (its feature stores, its epochs)
        _traceback(args)
        print(f"\n{error}", file=sys.stderr)
        return 2
    except (ValueError, NotImplementedError, *_arrays_refusal()) as error:
        # The arrays' ceiling (--memory-limit-gib) is a refusal; the computer itself running out of memory is not:
        # that MemoryError reaches _entry.run_main, which says so plainly, as every runner does.
        _traceback(args)
        print(f"\nREFUSED: {error}", file=sys.stderr)
        return 1
    states = outcome.jobs["state"].value_counts().to_dict()
    print(f"\njobs             : " + ", ".join(f"{n} {s}" for s, n in sorted(states.items())))
    print(f"scored rows      : {len(outcome.rows):,}")
    for line in _no_model_lines(outcome.record.get("runs") or {}):
        print(line)
    _entry.report(n_fit_runs=len(outcome.jobs), states=states, n_scored_rows=int(len(outcome.rows)))

    try:
        scored = experiments.record(plan, outcome, overwrite=args.overwrite, rescore=args.rescore)
    except experiments.AlreadyRecorded as error:
        print(f"\nexperiment {error.analysis_id} is already recorded under {root}/analysis/. Refusing rather than "
              "silently redoing it; --rescore rewrites its record from the fit runs, --overwrite refits them "
              "too.", file=sys.stderr)
        return _entry.EXIT_ALREADY_COMPLETE
    except experiments.NothingChosen as error:
        # A round in which no model could be scored on the selection data; nothing is recorded.
        _traceback(args)
        print(f"\nFAILED: {error}", file=sys.stderr)
        return 1
    except experiments.NotScored as error:
        _traceback(args)
        print(f"\nNOT SCORED: {error}\nThe rounds are written and will be reused.", file=sys.stderr)
        return 1
    if scored["analysis_id"] is None:
        # An apply experiment on a root without labels: its predictions are written, nothing is scored.
        applications = list(scored.get("applications") or [])
        print(f"no labels on this root: predictions only, in {applications}; nothing scored, no experiment recorded "
              "(validated: false, in each application's manifest)")
        _entry.report(applications=applications)
        return 0
    print(f"analysis         : {scored['analysis_id']}\nwritten to       : {scored['written_to']}")
    if options.wandb:
        print(f"W&B              : {_wandb_line(root, options)}")
    for reading in scored.get("control_readings") or []:
        _print_control(reading)  # flagged or not, never refused
    for entry in scored.get("permutation_p_values") or []:
        _print_p_value(entry)
    for tie in scored.get("ties") or []:
        # Flagged: which trials tied at the best score, and which one the rung's seed drew.
        print(f"tie              : rung {tie['rung']}, round {tie['round']}: trials {tie['trials']} tie at "
              f"{tie['score']:.6g}; trial {tie['drawn']} drawn with the rung's seed")
    _print_choice(scored, spec)
    if getattr(spec, "novelty", None) is not None:
        _print_novelty_results(scored)
    choice = scored.get("overall_choice") or {}
    _entry.report(analysis_id=scored["analysis_id"], written_to=scored["written_to"],
                  ties=len(scored.get("ties") or []), control_flags=len(scored.get("control_flags") or []),
                  overall_choice=choice.get("chosen"))
    return 0


def _number(value) -> str:
    return "-" if value is None or value != value else f"{value:.3f}"


def _no_model_lines(runs_record: dict) -> list[str]:
    """One line per job that chose no model: the record's ``runs`` entries ``failed`` at ``selection``, and a
    final round that kept no model, each with its reason. The experiment goes on without them."""
    out = []
    for rung, entries in runs_record.items():
        for entry in entries or []:
            if entry.get("state") != "failed":
                continue
            where = ("final round" if entry.get("failed_at") is None else f"round {entry.get('outer')}")
            out.append(f"no model         : rung {rung}, {where}: {entry.get('reason')}")
    return out


def _metric_word(metric: str | None) -> str:
    """How a control's metric is named in a line: AUROC for a classification task's (``auroc``,
    ``auroc_ovr_macro``), its own name otherwise (a regression task's ``concordance``)."""
    return "AUROC" if metric is None or str(metric).startswith("auroc") else str(metric)


def _print_control(reading: dict) -> None:
    """A permutation control's reading on the mean of its draws (``analysis.permutation.read_draws``), in words.

    Its level is the reading's own and the rule it comes from, 5 % over the
    experiment's tested readings (``analysis.permutation.level_words``):
    ``(two-sided, 2.5 %: 5 % over the experiment's 2 readings)``.
    """
    from riseup.analysis import permutation

    if reading.get("mean") is None:  # undefined on this subset for every draw: recorded, not read
        where = f" on {reading['task_set']}" if reading.get("task_set") else ""
        print(f"control          : {reading['control']}{where}: not read -- {reading.get('reason')}")
        return

    side = f" on {reading['task_set']}" if reading.get("task_set") else ""
    name = f"{reading['control']}{side}"
    word = _metric_word(reading.get("metric"))
    if reading["n_draws"] == 1:
        print(f"control          : {name}: {reading['analysis']} {word} {reading['mean']:.3f} from one draw, "
              f"{reading['mark']}")
        return
    spread = "the draws do not vary" if reading["t"] is None else f"t = {reading['t']:.2f}"
    summary = (f"{name}: mean {reading['analysis']} {word} {reading['mean']:.3f} over {reading['n_draws']} draws "
               f"(sd {reading['sd']:.3f}), "
               f"{spread} against ±{reading['t_critical']:.3f} (two-sided, {permutation.level_words(reading)})")
    mark = f"; {reading['mark']}" if reading.get("mark") else ""
    if not reading["flagged"]:
        print(f"control          : {summary}: not flagged{mark}")
        return
    why = ("a person may sit on both sides of the fit/score boundary, or the units' targets may have reached the "
           "inputs" if reading["side"] == permutation.ABOVE else
           "something may have turned the classes around, such as a flipped label" if word == "AUROC" else
           "something may have turned the targets around, such as a reversed scale")
    print(f"CONTROL {reading['side'].upper()} CHANCE: {summary}{mark}. Real labels carry nothing here, so {why}: "
          "investigate before reading the other rungs")


def _print_p_value(entry: dict) -> None:
    """An original rung's permutation p-value from its control's draws (``analysis.permutation``), in words."""
    from riseup.analysis import permutation

    side = f" on {entry['task_set']}" if entry.get("task_set") else ""
    floor = ("" if entry["n_draws"] >= permutation.REPORT_MIN_DRAWS else
             f" (with {entry['n_draws']} draws p cannot fall below {entry['p_floor']:.3f}; a p-value to report "
             f"comes from at least {permutation.REPORT_MIN_DRAWS} draws)")
    print(f"permutation p    : rung {entry['rung']}{side}: {entry['analysis']} {_metric_word(entry.get('metric'))} "
          f"{entry['value']:.3f}, reached by "
          f"{entry['n_reaching']} of {entry['n_draws']} draws of {entry['control']}: p = {entry['p_value']:.3f}{floor}")


def _print_novelty_results(scored: dict) -> None:
    """A novelty experiment's headline on each subset, per rung and budget (``experiments.novelty``; the
    measures are in ``novelty_measures``, the development diagnostics in ``novelty_readings``): the improvement over
    chance with its interval, whether it beats chance, the hit rate, the chance reference and the controls' false
    alarms per person-year, each over the whole start set of the task's own labelling.
    """
    import pandas as pd

    from riseup.analysis.novelty import measures
    from riseup.preprocessing.outcomes.splits import TASK_EVALUATE

    seal = scored.get("evaluate") or {}
    if seal.get("sealed"):
        print("task_evaluate    : sealed, read on nothing above; --rescore --unseal-evaluate reads it, fitting nothing")
    elif seal:
        print(f"task_evaluate    : unsealed at {seal.get('unsealed_at')}")
    for other in seal.get("unsealed_on_task") or []:
        print(f"NOTE             : {other['analysis_id']}, on this experiment's task node, had task_evaluate unsealed "
              f"at {other['unsealed_at']}: a choice made after it is not blind to task_evaluate")
    table = (scored.get("novelty") or {}).get("measures")
    if table is None or not len(table):
        return
    whole = table.loc[((table["reading"] == measures.PRIMARY) & table["stratum"].isna()
                       & table["lead_days"].isna() & table["budget"].notna()).to_numpy(dtype=bool)]
    print("measures         : improvement over chance [interval] (beats chance, read on the evaluation set only), hit rate, "
          "chance reference; false alarms a controls' cold person-year, at each budget")
    for (rung, subset, budget), rows in whole.groupby(["rung", "task_set", "budget"], sort=False):
        def value(metric, population=None):
            pick = rows.loc[(rows["metric"] == metric).to_numpy(dtype=bool)]
            if population is not None:
                pick = pick.loc[(pick["population"] == population).fillna(False).to_numpy(dtype=bool)]
            return None if pick.empty else pick.iloc[0]
        gain, beats = value("improvement_over_chance"), value("beats_chance")
        hit, chance = value("hit_rate"), value("chance_reference")
        rate = value("false_alarms_per_person_year", "controls")
        if gain is None:
            continue
        # Only the evaluation set tests a choice; on the data that made it, an interval above zero is the in-sample
        # maximum of the configurations searched, not evidence: it sits above zero even with no effect.
        above = beats is not None and not pd.isna(beats["value"]) and bool(beats["value"])
        flag = "" if not above else (" beats chance" if subset == TASK_EVALUATE else " above zero in-sample (chosen here)")
        # A missing interval says why (measures.FEW_GROUPS_NOTE), so it never reads as "does not beat chance".
        if isinstance(gain.get("note"), str) and gain["note"]:
            flag = f"{flag} ({gain['note']})"
        print(f"  {rung:<14} {subset:<20} at {float(budget):g}: {_number(gain['value'])} [{_number(gain['ci_low'])}, "
              f"{_number(gain['ci_high'])}]{flag}; hit {_number(None if hit is None else hit['value'])}, chance "
              f"{_number(None if chance is None else chance['value'])}; false alarms "
              f"{_number(None if rate is None else rate['value'])}")


def _print_choice(scored: dict, spec) -> None:
    """The overall choice and leaderboard (b), marked: what the record holds, in words.

    A novelty experiment's overall choice is labelled (``models.novelty.experiment.ACROSS_DETECTORS``): one rung over
    every detector, while each detector is read on its own choice, so no one reports it as the headline;
    leaderboard (b) marks each detector's own choice. Metric values only, no count: nothing here is floored, and
    nothing needs to be.
    """
    choice = scored.get("overall_choice")
    if choice:
        target = choice["target"]
        across = ""
        if getattr(spec, "novelty", None) is not None:
            from riseup.models.novelty.experiment import ACROSS_DETECTORS

            across = f" ({ACROSS_DETECTORS})"
        if choice["chosen"] is not None:
            print(f"overall choice   : {choice['chosen']}{across}, {target['name']} {_number(choice['score'])} on "
                  f"{choice['selection_data']}"
                  + (" (the mean over the outer rounds)" if spec.protocol == "nested_cv" else ""))
        print(f"  competing      : {', '.join(choice['among']) or 'none'}"
              + ("" if spec.choose_among is None else " (choose_among)"))
        if spec.protocol == "nested_cv":
            for entry in choice["per_round"]:
                print(f"  round {entry['outer_round']:<9}: {entry['chosen'] or 'nothing'} chosen, {target['name']} "
                      f"{_number(entry['score'])}")
        for line in choice["says"]:
            print(f"  {line}")
    results = scored.get("results")
    if results is None or not len(results):
        return
    from riseup.analysis import leaderboard
    from riseup.models import schema

    metric = spec.selection["metric"] if spec.selection and spec.selection["metric"] in spec.metrics["report"] \
        else spec.metrics["report"][0]
    # A prevalence-dependent metric is reported on the representative sample only, unless everyone is one.
    stratum, head = leaderboard.headline(results, metric=metric)
    if stratum is None:
        return
    present = set(results["task_set"].dropna())
    subsets = [s for s in schema.SCORED_SETS if s in present] or [None]
    if subsets != [None]:
        where = " / ".join(subsets)
    elif spec.protocol == "apply":  # no parts: each kept model scores every labelled unit once
        where = "every labelled unit, scored once by each rung's kept model (nothing fitted, no parts)"
    else:
        where = "the mean over the evaluate parts"
    print(f"leaderboard (b)  : {metric}, unmatched, {'everyone' if stratum == 'all' else 'the representative sample'}, "
          + where)
    width = max(22, *(len(str(r)) for r in head["rung"].unique()))
    for rung, rows in head.groupby("rung", sort=False):
        values = [rows.loc[(rows["task_set"] == s).fillna(False).to_numpy(dtype=bool) if s is not None
                           else rows["task_set"].isna().to_numpy(dtype=bool), "value"] for s in subsets]
        text = " / ".join(_number(float(v.iloc[0])) if len(v) else "-" for v in values)
        print(f"  {rung:<{width}} {rows['role'].iloc[0]:<15} {rows['choice'].iloc[0]:<31} {text}")


def _wandb_line(root, options) -> str:
    """Where the rounds' W&B runs went: online to the project, or offline on disk (``wandb_sink.mode_for_root``)."""
    from riseup.models.train.logging import wandb_sink

    if wandb_sink.mode_for_root(root) == "online":
        return (f"each round that recorded a history is a run in project {options.wandb_project} "
                "(group: its task node; job type: its learner)")
    return ("offline on a bucket root, nothing sent: each round that recorded a history keeps W&B's files in its "
            "wandb/ folder")


def _traceback(args: argparse.Namespace) -> None:
    """With ``--debug``, the traceback of the error being reported."""
    if getattr(args, "debug", False):
        import traceback

        traceback.print_exc()


def _positive_gib(text: str) -> float:
    try:
        value = float(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"not a number of GiB: {text!r}") from error
    if not value > 0:
        raise argparse.ArgumentTypeError(f"the memory limit must be positive, got {text!r}")
    return value


def _positive(unit: str):
    """An argparse type: a finite number above 0, in ``unit``."""
    import math

    def parse(text: str) -> float:
        try:
            value = float(text)
        except ValueError as error:
            raise argparse.ArgumentTypeError(f"not a number of {unit}: {text!r}") from error
        if not (math.isfinite(value) and value > 0):
            raise argparse.ArgumentTypeError(f"a positive number of {unit}, got {text!r}")
        return value

    return parse


def _positive_int(unit: str):
    """An argparse type: a whole number above 0, of ``unit``."""

    def parse(text: str) -> int:
        try:
            value = int(text)
        except ValueError as error:
            raise argparse.ArgumentTypeError(f"not a whole number of {unit}: {text!r}") from error
        if value < 1:
            raise argparse.ArgumentTypeError(f"a positive whole number of {unit}, got {text!r}")
        return value

    return parse


def _options(args: argparse.Namespace):
    """The run's options (``models.experiment.ExperimentOptions``), from the flags ``get_args`` checked."""
    from riseup.models import experiment as ex

    return ex.ExperimentOptions(search_hours=args.search_hours, weights_budget_gib=args.weights_budget_gib,
                                memory_limit_gib=args.memory_limit_gib,
                                wandb=bool(args.wandb), wandb_project=args.wandb_project,
                                wandb_entity=args.wandb_entity, workers=args.workers,
                                unseal_evaluate=bool(args.unseal_evaluate), record_workers=args.record_workers)


#: What ``--help`` ends with: usage examples, printed line for line (``_entry.ExamplesHelpFormatter``).
HELP_EXAMPLES: str = """examples:
  # What would run, what each read costs, which rounds are already done; fits nothing.
  python -m riseup.run.experiment --data-root data/my_study \\
      --experiment specs/experiments/my_experiment.json --dry-run

  # The experiment, run and scored.
  python -m riseup.run.experiment --data-root data/my_study \\
      --experiment specs/experiments/my_experiment.json"""


def build_parser() -> argparse.ArgumentParser:
    from riseup.models.train import config as train_config
    from riseup.preprocessing.io import budget
    from riseup.run import _entry

    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        epilog=HELP_EXAMPLES,
        formatter_class=_entry.ExamplesHelpFormatter,
    )
    store = parser.add_argument_group("store")
    store.add_argument(
        "--data-root", required=True, type=_entry.dataset_root,
        help="Dataset root: a local path or a gs:// URI.",
    )
    science = parser.add_argument_group("the experiment")
    science.add_argument("--experiment", required=True, metavar="SPEC.json",
                         help="The experiment spec (models/experiment.py).")
    science.add_argument("--rungs", default=None, metavar="A,B",
                         help="Run only these rungs (names as the spec writes them). Recorded with the spec.")
    science.add_argument("--set", action="append", default=[], metavar="PATH=VALUE",
                         help="Override one spec field, e.g. rungs.classical.model=xgboost; repeatable. "
                              "Recorded with the spec, so it changes the analysis id.")
    operations = parser.add_argument_group("run")
    operations.add_argument("--device", choices=list(train_config.DEVICES), default="auto",
                            help="For array rungs; table rungs run on the CPU.")
    redo = operations.add_mutually_exclusive_group()
    redo.add_argument("--overwrite", action="store_true",
                      help="Refit rounds that are already complete instead of skipping them.")
    redo.add_argument("--rescore", action="store_true",
                      help="Rewrite the experiment record (results, paired differences, balance report, trials) from "
                           "complete fit runs; refuses if any round's run is not complete, and never refits.")
    operations.add_argument("--dry-run", action="store_true",
                            help="Build the units, list the rounds and price every read; fit nothing.")
    operations.add_argument("--debug", action="store_true",
                            help="Print the traceback of an error beside its message.")
    operations.add_argument(
        "--memory-limit-gib", type=_positive_gib, default=None, metavar="GIB",
        help="The array rungs' memory ceiling for their hydrated arrays, and Ward's at planning (its condensed "
             "distances, n(n-1)/2 float64s for n keys) (default 4 GiB, "
             "models.data.memory.MEMORY_LIMIT_BYTES). A property of the machine: recorded in the "
             "experiment record, in no identity. At 60 s epochs a unit holds 60 times an hourly one's slots.")
    operations.add_argument(
        "--workers", type=_positive_int("workers"), default=None, metavar="N",
        help="A novelty experiment's stream rounds: the processes they score in, one canonical shard's people to a "
             "process at a time, so N also bounds the memory a round holds (default: the cores this machine lets "
             "the run use, and no more than its memory holds at about 1.5 GiB a process). A property of the "
             "machine, in no identity; refused for an experiment with no stream round.")
    operations.add_argument(
        "--record-workers", type=_positive_int("record workers"), default=None, metavar="N",
        help="A novelty experiment's record step: the processes it records the rungs in, one rung to a process, each "
             "holding about one selection-data layout (the dry run prints the estimate), independently of --workers "
             "(default: 2 on a remote root, where a cloud notebook's memory is capped; min(--workers, rungs) on "
             "a local one). A property of the machine, in no identity; refused for an experiment with no stream "
             "round.")
    operations.add_argument(
        "--unseal-evaluate", action="store_true",
        help="A novelty experiment: read task_evaluate, which its record and printout leave sealed otherwise. "
             "With --rescore it fits nothing (readings never choose); once unsealed, a record stays so. Refused "
             "for an experiment that is not a novelty experiment.")
    operations.add_argument(
        "--search-hours", type=_positive("hours"), default=None, metavar="H",
        help="Pause a search after H hours of wall-clock time, resumably: the finished trials are kept, nothing "
             "is scored or recorded, the run exits 5, and the same command continues it.")
    operations.add_argument(
        "--weights-budget-gib", type=_positive("GiB"), default=None, metavar="G",
        help="Refuse at planning, --dry-run included, when the weights the experiment keeps (each rung's deployable "
             "model, and what its keep_weights asks for) are estimated above G GiB; the plan prints "
             "the estimate.")
    tracking = parser.add_argument_group("tracking")
    tracking.add_argument("--wandb", action="store_true",
                          help=f"Track each round in W&B {_entry.WANDB_LOGIN}: finite scalars only, "
                               "offline on a gs:// root (W&B's files kept in each round's wandb/, nothing sent).")
    tracking.add_argument("--wandb-project", default=None, metavar="PROJECT",
                          help="The W&B project the rounds are tracked in; required with --wandb.")
    tracking.add_argument("--wandb-entity", default=None, metavar="ENTITY",
                          help="The W&B entity (a team or user name) the project belongs to; with --wandb.")
    budget.add_budget_arguments(operations)
    return parser


def get_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.wandb and not args.wandb_project:
        parser.error("--wandb-project is required with --wandb: the W&B project the rounds are tracked in")
    if not args.wandb and (args.wandb_project is not None or args.wandb_entity is not None):
        parser.error("--wandb-project and --wandb-entity say where --wandb tracks the rounds: give --wandb with "
                     "them, or drop them")
    return args


def _experiment_argument(words: list[str]) -> str | None:
    for i, word in enumerate(words):
        if word == "--experiment" and i + 1 < len(words):
            return words[i + 1]
        if word.startswith("--experiment="):
            return word.split("=", 1)[1]
    return None


def main(argv: list[str] | None = None) -> int:
    # Before anything imports riseup.preprocessing (skdh): torch first, and only if needed.
    words = sys.argv[1:] if argv is None else list(argv)
    experiment = _experiment_argument(words)
    if experiment is not None:
        _load_torch_if_needed(experiment)
    from riseup.run import _entry

    return _entry.run_main("experiment", run, get_args, argv)


if __name__ == "__main__":
    raise SystemExit(main())
