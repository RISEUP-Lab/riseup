"""Run an experiment: train the models its spec compares, and score them.

Reads the experiment spec, a JSON file that says which question is asked,
which models are compared and how they are scored. Trains every model in every
round the spec's protocol asks for, scores them, makes the choices the spec
asks for, and saves the experiment record under analysis/ and the rounds under
runs/.

The spec says what is done, and the options say where and how the run behaves.
Two options change the spec for this run, --set and --rungs, and the change is
recorded with it.

Start with --dry-run: it checks the spec against the folder and prints what
would be trained and read. A stopped run resumes when the same command is run
again, without --overwrite: the rounds already trained are kept. An experiment
already recorded exits 3; --rescore scores it again and trains nothing.
"""

# For developers (the docstring above is the command's --help description, shown as written):
#
# Run an experiment: every rung of an experiment spec, fitted round by round, then scored.
#
#     python -m riseup.run.experiment --data-root data/my_study \
#         --experiment specs/experiments/my_experiment.json
#
# An **experiment spec** (``models/experiment.py``) names a task spec, a protocol
# (``single_split``, ``nested_cv`` with ``inner`` ``holdout`` or ``cv``, ``descriptive``
# (a clustering task's), or ``apply``;
# ``models.experiment.PROTOCOLS``), the **rungs** -- each a model and the inputs it reads --
# and how the result is scored. The experiment builds the task's units once, fits
# each (rung, round) as rounds of the **run tree** under ``runs/`` --
# ``task-<labelling>-<hash>/learner-<model>-<hash>/setting-<hash>/round-<role>-<hash>/``,
# one directory per fit (``models/io/runs.py``), skipping any already complete,
# so a crashed experiment resumes at the round it died on and two experiments
# reaching one fit share it -- joins the predictions to the units as the
# **scored rows**, and hands them to
# ``riseup.analysis`` (``analysis.experiment.evaluate``), which writes the
# results and the experiment record under ``analysis/<analysis_id>/``.
#
# That is the library's work (``riseup.experiments``, which the dashboard and a
# notebook call too); this runner parses the command line, prints the plan and
# the outcome, and maps each refusal to its exit code.
#
# Flags for operations, the spec for the science: the command line says how the run executes; what changes a result's
# meaning is in the spec, which is recorded and hashed. ``--set`` and ``--rungs``
# edit the spec as it runs, and the edit is recorded with it.
#
# ``--rescore`` rewrites an existing record from its complete rounds -- the
# results, the paired differences, the balance report and the trials -- without refitting
# anything, and refuses when any round it needs is not complete
# (``--overwrite`` refits and rescores, ``--rescore`` only rescores).
#
# Options that bound or watch a run, carried to the library as one
# ``riseup.experiments.ExperimentOptions`` (in no identity): ``--search-hours H``
# (a search pauses after H hours, resumably), ``--weights-budget-gib G`` (refuse
# at planning when the kept weights would exceed G GiB), ``--keep-scoring-models``
# (keep each scoring model's weights too, for explaining), ``--wandb`` with
# ``--wandb-project`` (required) and ``--wandb-entity`` (track each round in the
# user's own W&B account). Each is parsed and checked here. ``--search-hours``
# pauses every search of the run once H hours have passed since fitting began: the
# runner exits 5 (``EXIT_PAUSED``) and the same command continues the search.
# ``--weights-budget-gib`` refuses at planning, ``--dry-run`` included, when the
# weights the experiment keeps are estimated above it (the plan prints the
# estimate). ``--keep-scoring-models`` keeps, beside each rung's deployable model,
# the model of each round whose predictions the experiment scores on people held
# out from it, so that it can be explained on them (``riseup.run.explain``):
# under ``nested_cv`` each outer round's refit; under ``single_split`` a
# permutation control's refit, or its chosen select round when ``refit`` is false
# (an ordinary rung's scoring model is its deployable model, kept already). Only
# the first seed listed of a rung keeps them, as only it keeps a deployable model
# (a control's first draw); a clustering rung and a novelty experiment's
# per-person detectors keep nothing more, and the option is refused under
# ``descriptive`` and ``apply``, which hold no one out. Each kept round has its
# ``model/`` and no ``kept.json`` (``models.kept``: a scoring model is not a
# deployable model), and is claimed by a scoring record under its learner
# (``kept/scoring-<h16>.json``), so no pool's cut releases it. The weights
# estimate, and so ``--weights-budget-gib``, count them; the option is in no
# identity, so the experiment's id is the same with and without it. On an
# experiment already recorded the dry run says how many rounds the run fits
# again to save their models (one model trained each: same rows, same seed),
# and the run walks every round, saves them, and exits 3 as any recorded
# experiment does. ``--wandb`` tracks each round fitted: online on a local root, offline
# on a ``gs://`` one, where W&B's files stay in each round's ``wandb/`` and nothing
# is sent. A novelty experiment leaves ``task_evaluate`` sealed -- read on nothing
# its record and this printout show -- until ``--unseal-evaluate``
# (``experiments.novelty.evaluate_seal``); with ``--rescore`` it fits nothing. Once
# any experiment on a split is unsealed, a novelty experiment that would make a new
# choice on that split (no record yet under its id, or ``--overwrite``) is refused
# before anything is fitted, ``--dry-run`` included, unless ``--choose-after-unseal``
# is passed, and its record then says so (``experiments.novelty.check_choice``); an
# experiment recorded before can still be rescored and unsealed.
#
# Exit codes: 0 done (an ``apply`` experiment on a root without labels, or whose
# kept models may be scored over nobody there, included: predictions only), 1
# refused (the task cannot run on this root, a rung cannot
# run as written, the kept weights over ``--weights-budget-gib``, an array rung's
# arrays over ``--memory-limit-gib`` or a ``--device`` this machine lacks where a
# network would run on it, both refused at planning, ``analysis``
# refused the rows, ``--rescore`` with a run missing, a novelty experiment's new
# choice after ``task_evaluate`` was unsealed on its split, a ``runs/`` or
# ``analysis/`` folder this account cannot write, refused before the first round,
# a result's path over a Windows path limit: below) or a search whose every
# trial failed, 2 bad arguments, a bad spec or a read over the byte budget
# (``io.budget.OverBudget``, whichever read meets it: the plan's or the task's;
# every read a fit makes is priced in the plan, each within its total, so a
# fit's never meets a budget the plan passed under), 3 the
# experiment is already recorded (``--rescore`` or ``--overwrite`` redoes it), 4
# another run is writing what it reads in the dataset folder, or another process
# is fitting one of the rounds, 5 a search paused by
# ``--search-hours`` (``EXIT_PAUSED``), 6 the computer ran out of memory
# (``_entry.EXIT_OUT_OF_MEMORY``; a search paused at the trial it hit, which the
# same command continues), 143 stopped.
#
# **A path too long for Windows is refused before anything is written.** On a
# Windows with long paths off (``paths.path_length_limit``), a file whose path
# is longer than 259 characters cannot be saved, and a round's path holds the
# dataset folder's path, the label file's name and each model's. After
# planning, which writes nothing, and before the plan is printed (``--dry-run``
# included), the runner asks ``experiments.pipeline.check_before_fitting``, as
# ``experiments.run`` does, which refuses this, a ``--device`` this machine
# lacks where a network would run on it, a ``CalibratedClassifierCV`` model
# whose folds, grouped by person, cannot divide the people of a fit it may
# make (exit 1, with the reason that fit would give), and a network's arrays
# over ``--memory-limit-gib`` (priced for its largest round, as the round prices
# them). For the path it measures the longest path the plan's rounds write,
# exactly (``models.io.runs.longest_round_path`` over
# ``models.experiment.round_shapes``: the roles and files its protocol and its
# models write), and refuses, exit 1, when it is over the limit, saying in plain words by how much and what to shorten: the dataset
# folder first, then the label file's or a model's name, or turning long paths
# on (``experiments.places.long_path_refusal``). Exit 1 and not 2: the
# arguments are well formed; it is this root on this machine that cannot hold
# the results, as for a task the root cannot run.
#
# What it writes
# --------------
# Fit rounds in the run tree under ``runs/`` and, through ``riseup.analysis``, the record under
# ``analysis/``. Both are individual-level: nothing here leaves the governed
# environment except through an explicit export step.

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
    from riseup.models.foundation import base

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
    print(f"dataset folder   : {plan.root}")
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
              "(it has no untouched data of its own, its performance is estimated by the rounds' pooled "
              "result, each round's own choice pooled: the rung's own row in leaderboard (b), and for the overall "
              f"choice the procedure row {leaderboard.OVERALL_RUNG})")
    print(f"weighting        : {spec.weighting}")
    jobs = plan.jobs
    keep_scoring = bool(getattr(args, "keep_scoring_models", False))
    scoring = ex.scoring_jobs(spec, jobs, keep_scoring_models=keep_scoring)
    preview = {}
    if spec.task.clustering and getattr(args, "dry_run", False):
        # What each clustering rung will pool: read now, fitted on nothing.
        from riseup.preprocessing.io import budget

        preview = ex.clustering_preview(
            plan, byte_budget=budget.budget_from_args(args), force_full_read=args.force_full_read,
            memory_limit_bytes=_options(args).memory_limit_bytes)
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
        n_scoring = int(scoring.loc[mine.index].sum())
        what = [keeping[rung.keep_weights]] if kept["sets"] - n_scoring else []
        if n_scoring:
            what.append(f"{n_scoring} scoring model(s), one per round scored on people held out "
                        "(--keep-scoring-models)")
        print(f"    {'':<18}  weights kept: ~{human(kept['bytes'])} ({kept['sets']} set(s) of ~{human(kept['bytes_each'])}"
              f" each: {' and '.join(what) or 'nothing'}; an upper estimate)")
        if keep_scoring and rung.level == "key":
            print(f"    {'':<18}  --keep-scoring-models: a clustering rung keeps nothing more")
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
            print(f"    {'':<18}  {counted(entry['n_not_embeddable'])} window(s) given no vector "
                  f"({base.NOT_EMBEDDABLE_WORDS}): the rungs reading this set do not score them")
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
          "first round is read, and a final round's setting is chosen as the run goes)")
    print(f"models trained   : {int(jobs['n_fits'].sum()):,} in total (a model round may train its model several "
          "times: a search's trials, inner rounds and refit counted; each trial's seconds are recorded in the "
          "experiment record's trials)")
    budget_text = ("" if getattr(args, "weights_budget_gib", None) is None
                   else f", within --weights-budget-gib {args.weights_budget_gib:g}")
    print(f"weights kept     : ~{human(plan.weights_bytes)} in total (an upper estimate from each rung's "
          f"settings){budget_text}")
    if keep_scoring:
        _print_scoring_models(plan, args, int(scoring.sum()))
    for name, n_bytes in plan.priced.items():
        print(f"  read {name:<40}: {'unpriced' if n_bytes is None else '~' + human(n_bytes)}")


def _print_scoring_models(plan, args, n_kept: int) -> None:
    """``--keep-scoring-models``: how many scoring models the run keeps, and, for an experiment already recorded,
    how many rounds it fits again to save theirs (``models.experiment.scoring_rounds_to_fit``)."""
    from riseup.analysis.io import results as results_store
    from riseup.models import experiment as ex

    print(f"scoring models   : {n_kept:,} kept (--keep-scoring-models: the model of each round scored on people held "
          "out from it, the first seed listed of each rung; its model/ and no kept.json, claimed by a scoring "
          "record under its learner, kept/scoring-*.json)")
    if getattr(args, "rescore", False):
        print("  --rescore fits nothing: a round without its model stays without it")
        return
    if getattr(args, "overwrite", False):  # every round fitted again, its scoring model kept as it is
        return
    analysis_id = results_store.compute_experiment_id({**ex.identity_fields(plan), "runs": {}})
    if not results_store.experiment_exists(plan.root, analysis_id, filesystem=plan.filesystem):
        return
    record = results_store.read_record(plan.root, analysis_id, filesystem=plan.filesystem)
    again = ex.scoring_rounds_to_fit(plan, record.get("runs") or {})
    print(f"already recorded : {analysis_id}; the run walks its rounds, fits {len(again):,} round(s) again to save "
          f"their models ({len(again):,} model(s) trained: same rows, same seed; the others hold theirs), and "
          "exits 3 (already recorded)")


def _print_novelty_plan(plan, args) -> None:
    """A novelty experiment's plan: its people, starts and cold person-years per
    subset, what chooses, each rung's stream rounds, and what one round reads; with ``--dry-run``, the estimates
    (``models.novelty.experiment.estimate``: person-days, rows, bytes, hours, from a measured sample)."""
    from riseup.analysis.novelty import calibrate
    from riseup.experiments import novelty as novelty_records
    from riseup.models.novelty import experiment as novelty_experiment
    from riseup.preprocessing.io import budget

    def counted(n: int) -> str:
        return f"{n:,}"
    spec, novelty = plan.spec, plan.novelty
    print(f"dataset folder   : {plan.root}")
    print(f"experiment       : {args.experiment}" + (f"  (--set {', '.join(args.set)})" if args.set else ""))
    print(f"task             : {spec.task.labelling} {dict(spec.task.classes)} -> {spec.task.kind} (online novelty "
          f"detection), anchors {spec.task.anchors}, resumes {spec.task.resumes}, hot window "
          f"{plan.task_units.state.hot_window[0]} days; quiet period {novelty.quiet_period} days after an alarm "
          "(quiet_period_days, the same under every labelling read)")
    print(f"people           : {counted(len(novelty.people))} held out from pre-training, each scored on their own "
          "past by every stream round")
    for row in novelty.counts.itertuples():
        print(f"  {str(row.task_set):<14} : {counted(int(row.n_people))} people with a span, "
              f"{counted(int(row.n_starts))} scored starts ({counted(int(row.n_start_holders))} people), "
              f"{row.control_cold_years:,.1f} controls' cold person-years")
    budgets = spec.novelty["budget"]
    secondary = budgets.get(calibrate.SECONDARY) or {}
    print(f"protocol         : single_split; chosen on {novelty_records.development_label(plan)} (every rung fits "
          "nothing across "
          "people), read on every scored subset; budgets "
          f"{budgets['strict']:g} (strict, the choice's) and {budgets['lenient']:g} "
          "(lenient) false alarm(s) a controls' cold person-year"
          + ("" if not secondary else "; secondary budgets "
             + ", ".join(f"{name} {float(value):g}" for name, value in secondary.items())
             + " (read at the settings chosen at the strict budget, choosing nothing)"))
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
    if getattr(args, "keep_scoring_models", False):
        print("scoring models   : none kept (--keep-scoring-models): a per-person detector fits nothing across "
              "people, so its rounds keep nothing more")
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


def _print_choice_check(choice, args) -> None:
    """What the plan says once ``task_evaluate`` is unsealed on the experiment's split
    (``experiments.novelty.check_choice``): who unsealed it, and what this run may still do. Nothing while the split
    is sealed."""
    if not choice.unsealed:
        return
    named = ", ".join(f"{u['analysis_id']} (at {u['unsealed_at']})" for u in choice.unsealed)
    print(f"split unsealed   : task_evaluate has been unsealed on this split by {named}")
    if choice.new_choice:
        print(f"NOTE             : --choose-after-unseal: experiment {choice.analysis_id} makes a new choice after "
              "that unsealing, not blind to task_evaluate; its record will say so")
    elif choice.fits_nothing:
        print(f"                   experiment {choice.analysis_id} was recorded before this run: its rounds are read, "
              "never fitted again (a round not complete is refused; --choose-after-unseal lifts that)")
    else:
        print(f"                   experiment {choice.analysis_id} is recorded: "
              + ("--rescore fits nothing and replays its recorded choice" if args.rescore
                 else "--choose-after-unseal lets this run fit and choose again"))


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
    print(f"dataset folder   : {plan.root}")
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
    print("protocol         : apply, each rung's kept model predicting every unit; nothing fitted")
    from riseup.models import experiment as ex

    scoring = ex.apply_scoring(plan)
    for name, planned in plan.applications.items():
        record = planned.kept.record
        rule = record["decision_rule"]["threshold"]
        print(f"  rung {name:<18}: {planned.kept.reference} -> {record['learner']['model']} ({record['format']}), "
              f"kept round {planned.kept.round_id}")
        print(f"    {'':<18}  application {planned.run_id} ({planned.state}); decides by threshold "
              f"{'none' if rule is None else rule}")
        if planned.same_cohort:
            print(f"    {'':<18}  note: {planned.same_cohort}")
        if planned.labelled:
            print(f"    {'':<18}  scored on: {_scored_on_words(scoring[str(name)])}")
        for warning in planned.domain.get("warnings", []):
            print(f"    {'':<18}  WARNING: {warning}")
        for notice in planned.domain.get("notices", []):
            print(f"    {'':<18}  note: {notice}")
    for name, n_bytes in plan.priced.items():
        print(f"  read {name:<40}: {'unpriced' if n_bytes is None else '~' + human(n_bytes)}")


def _scored_on_words(entry: dict) -> str:
    """Who one rung of an ``apply`` experiment is scored over, in words: an entry of
    ``models.experiment.apply_scoring`` (the plan's) or of the record's ``scored_on`` (the run's)."""
    from riseup.models import apply as apply_mod

    if entry["scoring"] is None:
        return f"nobody: {entry['reason']}"
    people = f"{int(entry['n_people_scored']):,} labelled people"
    if entry["scoring"] == apply_mod.HELD_OUT:
        return (f"{people}, those the kept model's experiment held out for evaluation (task_evaluate): the model was "
                "kept on this root's cohort, and nobody it was fitted or chosen on is scored")
    return f"{people}, everyone labelled: the model was kept on another cohort (an external check)"


def _scored_on_lines(scored_on: dict) -> list[str]:
    """One line per rung of an ``apply`` experiment on a root with labels: whom it was scored over, or why nobody."""
    return [f"scored on        : rung {rung}: {_scored_on_words(entry)}" for rung, entry in scored_on.items()
            if entry["labelled"]]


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


def _print_not_held_out(root, filesystem, split: str, byte_budget, force_full_read: bool) -> None:
    """How many of the split's participants sit outside ``pretrain_held_out``: only ``pretrain_held_out``
    participants are scored.

    Information for whoever plans a run, recorded in no identity. A split
    drawn with ``--pretrain-held-out-fraction 1`` puts nobody outside it.
    """
    from riseup.preprocessing.outcomes import split_files, splits

    frozen = split_files.read_frozen_split(root, split, filesystem=filesystem, byte_budget=byte_budget,
                                           force_full_read=force_full_read, allow_unfrozen=True)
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
        print(f"could not resolve the dataset folder: {error}", file=sys.stderr)
        return 2
    missing = _entry.refuse_missing_folder(root, filesystem)
    if missing is not None:
        return missing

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
    from riseup.experiments import pipeline

    try:
        # The results' paths against this machine's limit, the device and a network's arrays against the memory limit:
        # refused here, before the plan is printed and before anything is written, as experiments.run refuses them.
        pipeline.check_before_fitting(
            plan, device=args.device,
            memory_limit_bytes=_options(args).memory_limit_bytes,
            overwrite=args.overwrite, rescore=args.rescore, byte_budget=byte_budget,
            force_full_read=args.force_full_read)
    except budget.OverBudget as error:  # the coverage blocks a sequence model's arrays are drawn from
        _traceback(args)
        print(f"\n{error}", file=sys.stderr)
        return 2
    except (ValueError, RuntimeError, *_arrays_refusal()) as error:
        _traceback(args)
        print(f"\nREFUSED: {error}", file=sys.stderr)
        return 1
    _print_plan(plan, args)

    if args.rescore:
        try:
            experiments.check_rescore(plan)
        except experiments.RescoreRefused as error:
            print(f"\nREFUSED: {error}", file=sys.stderr)
            return 1

    if getattr(spec, "novelty", None) is not None:
        # No new choice once task_evaluate is unsealed on the split: refused before anything is fitted, a dry run
        # included (experiments.novelty.check_choice; run_rounds asks it again where the rounds are fitted).
        from riseup.experiments import novelty as novelty_record

        try:
            choice = novelty_record.check_choice(plan, overwrite=args.overwrite, rescore=args.rescore)
        except novelty_record.ChoiceAfterUnseal as error:
            print(f"\nREFUSED: {error}", file=sys.stderr)
            return 1
        _print_choice_check(choice, args)
        try:
            described, by_care = novelty_record.start_groups(plan), novelty_record.control_groups(plan)
            in_windows = novelty_record.control_windows(plan)
        except ValueError as error:
            print(f"\nREFUSED: {error}", file=sys.stderr)
            return 1
        if described is not None:
            print(f"described by group: {', '.join(described[0])} (the main detector's results on task_evaluate, once "
                  "unsealed; no conclusion)")
            for grouping, values in described[2]["unheld"].items():
                print(f"NOTE             : nobody of this task holds {values} in the participants column "
                      f"{described[0][grouping]['column']!r}, named by the grouping {grouping!r}")
        if by_care is not None:
            print(f"controls by care : {', '.join(f'{name} ({rule})' for name, rule in by_care[0].items())} (the main "
                  "detector's chance reference and its controls' false alarms on task_evaluate, once unsealed; no "
                  "conclusion)")
        if in_windows is not None:
            print(f"control windows  : {', '.join(f'{name} ({d.rule})' for name, d in in_windows[0].items())} (the main "
                  "detector's alarms in these windows of its controls' lives, on every set of people read; no "
                  "conclusion)")

    if args.dry_run:
        if spec.protocol != "apply" and spec.task.split is not None:  # apply, and split null, read no split
            _print_not_held_out(root, filesystem, spec.task.split, byte_budget, args.force_full_read)
        print("\n--dry-run: nothing fitted, nothing written. Each (rung, round) above would be fitted as rounds of "
              f"the run tree under {root}/runs/ (task-*/learner-*/setting-*/round-*/).")
        _entry.report(n_fit_runs=len(plan.jobs), states=plan.jobs["state"].value_counts().to_dict())
        if spec.protocol != "apply":
            # The plan as plain data, exact, for the dashboard (riseup.experiments.compose.plan_summary).
            from riseup.experiments import compose

            _entry.report(plan=compose.plan_summary(plan))
        return 0

    recorded = _recorded_with_nothing_to_fit(args, plan, options)
    if recorded is not None:
        # Every round is there and the experiment is recorded: the answer needs nothing of the dataset, so it is given
        # before any registration, and a run writing the dataset does not turn it into exit 4. Its rounds are walked
        # for their versions as a run reusing them walks them: their manifests are under runs/, not the dataset.
        # Nothing is scored again, so the run says how many rounds it found and no scored rows; the lines above are on
        # stdout and the refusal on stderr: flushed first, they keep their order in a pipe too.
        _warn_reused_rounds(plan)
        states = plan.jobs["state"].value_counts().to_dict()
        print(f"\njobs             : " + ", ".join(f"{n} {s}" for s, n in sorted(states.items())))
        _entry.report(n_fit_runs=len(plan.jobs), states=states)
        sys.stdout.flush()
        print(f"\n{_already_recorded(recorded, root)}", file=sys.stderr)
        return _entry.EXIT_ALREADY_COMPLETE

    from riseup.analysis.io import results as results_store
    from riseup.models import experiment as ex
    from riseup.preprocessing.io import run_marker

    # Registered as reading the dataset from its first fit to its record, a rescore's included (io/run_marker): a run
    # that would write what it reads (models.experiment.dataset_reads: the tables, every label file its task and its
    # record read, its split, feature sets and embedding runs) is refused meanwhile, and this one is refused while
    # one writes it (exit 4). The rounds go under runs/ and the record under analysis/: where either cannot be
    # written, it is refused in one line before the first round (exit 1), not after the last.
    with run_marker.reading(root, command=_entry.command_line("experiment"),
                            run_directory=paths.join(root, paths.RUNS_DIRNAME),
                            also_writes_to=[paths.join(root, results_store.ANALYSIS_DIR)],
                            reads=ex.dataset_reads(plan=plan), filesystem=filesystem):
        return _fit_and_record(args, root, spec, plan, options, byte_budget)


def _planned_id(plan) -> str | None:
    """The id ``plan``'s experiment will be recorded under, known before anything is fitted
    (``models.experiment.identity_fields``; a novelty experiment's ``experiments.novelty.planned_id``); ``None`` for
    an ``apply`` experiment, whose id its applications decide."""
    from riseup.analysis.io import results as results_store
    from riseup.models import experiment as ex

    if plan.spec.protocol == "apply":
        return None
    if getattr(plan.spec, "novelty", None) is not None:
        from riseup.experiments import novelty as novelty_record

        return novelty_record.planned_id(plan)
    return results_store.compute_experiment_id({**ex.identity_fields(plan), "runs": {}})


def _recorded_with_nothing_to_fit(args: argparse.Namespace, plan, options) -> str | None:
    """The experiment's id where running ``plan`` can only answer that it is already recorded (exit 3); else ``None``.

    That is a plan whose every round is complete, whose experiment is recorded under its planned id
    (:func:`_planned_id`), run with none of ``--overwrite``, ``--rescore`` and ``--keep-scoring-models``: the answer
    reads the run tree alone. Anything else may read the dataset (a fit, a rescore's scoring, a record's label files
    and split, a novelty experiment's readings) and so registers first. A searched job and a nested
    cross-validation's final round are resolved as the run goes (``experiment.UNRESOLVED``): not complete here.
    """
    from riseup.analysis.io import results as results_store

    if args.overwrite or args.rescore or options.keep_scoring_models:
        return None
    if plan.applications or any(state != "complete" for state in plan.jobs["state"]):
        return None
    analysis_id = _planned_id(plan)
    if analysis_id is None or not results_store.experiment_exists(plan.root, analysis_id, filesystem=plan.filesystem):
        return None
    return analysis_id


def _warn_reused_rounds(plan) -> None:
    """Warn, as reusing them warns (``models.io.runs.warn_version_drift``, ``models.fit``), of each complete round of
    ``plan``'s jobs made under other code or packages: the select rounds and the refit each job names
    (``ExperimentPlan.jobs``' ``rounds``), their manifests read under ``runs/``, nothing of the dataset."""
    from riseup.models.io import runs

    for known in plan.jobs["rounds"]:
        if not isinstance(known, dict):
            continue
        for run_id in [*(known.get("select") or ()), known.get("refit")]:
            if run_id:
                manifest = runs.read_manifest(runs.run_dir(plan.root, run_id), filesystem=plan.filesystem) or {}
                runs.warn_version_drift(manifest, reused="a complete fit round")


def _already_recorded(analysis_id: str, root) -> str:
    """What the run says of an experiment already recorded (exit 3)."""
    return (f"experiment {analysis_id} is already recorded under {root}/analysis/. Refusing rather than silently "
            "redoing it; --rescore rewrites its record from the fit runs, --overwrite refits them too.")


def _fit_and_record(args: argparse.Namespace, root, spec, plan, options, byte_budget: int | None) -> int:
    """Fit the planned rounds, score them and record the experiment, printing each outcome; the exit code."""
    from riseup import experiments
    from riseup.models import search
    from riseup.preprocessing.io import budget
    from riseup.run import _entry

    try:
        outcome = experiments.run_rounds(
            plan, device=args.device, overwrite=args.overwrite, command=_entry.command_line("experiment"),
            byte_budget=byte_budget, force_full_read=args.force_full_read,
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
    scored_on = outcome.record.get("scored_on") or {}  # an apply experiment's: whom each rung was scored over
    for line in _scored_on_lines(scored_on):
        print(line)
    _entry.report(n_fit_runs=len(outcome.jobs), states=states, n_scored_rows=int(len(outcome.rows)))

    from riseup.experiments.novelty import ChoiceAfterUnseal as choice_refused

    try:
        scored = experiments.record(plan, outcome, overwrite=args.overwrite, rescore=args.rescore)
    except experiments.AlreadyRecorded as error:
        if options.keep_scoring_models:
            kept_now = sum(len(ids) for ids in (getattr(error.outcome, "scoring_models", None) or {}).values())
            print(f"\nscoring models   : {kept_now:,} now kept (--keep-scoring-models), each round's model saved "
                  "(fitted again where the round held none: same rows, same seed), claimed under the experiment's "
                  "id; nothing else rewritten.")
            _entry.report(scoring_models_kept=kept_now)
        # The lines above are on stdout, the refusal on stderr: flushed first, they keep their order in a pipe too.
        sys.stdout.flush()
        print(f"\n{_already_recorded(error.analysis_id, root)}", file=sys.stderr)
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
    except choice_refused as error:
        # A run that fitted nothing and still chose otherwise than its record (it searched or calibrated again),
        # once task_evaluate is unsealed on the split: nothing is recorded (experiments.novelty.score_and_record).
        _traceback(args)
        print(f"\nREFUSED: {error}", file=sys.stderr)
        return 1
    if scored["analysis_id"] is None:
        # An apply experiment with nobody to score: its predictions are written, nothing is scored.
        applications = list(scored.get("applications") or [])
        if scored.get("removed"):
            print(f"removed          : the record of {scored['removed']}, written when its models were scored over "
                  "other people; nobody is scored now, so it has no record")
        if any(entry["labelled"] for entry in scored_on.values()):
            # Labels, and no rung that may be scored over anyone: each rung's reason is in its line above.
            print(f"nobody on this root may be scored by any rung's kept model (scored on, above): predictions only, "
                  f"in {applications}; nothing scored, no experiment recorded")
        else:
            print(f"no labels on this root: predictions only, in {applications}; nothing scored, no experiment "
                  "recorded (validated: false, in each application's manifest)")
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
    _print_choice(scored, spec, scored_on=scored_on)
    if getattr(spec, "novelty", None) is not None:
        _print_novelty_results(scored, budget=spec.novelty["budget"])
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


def _print_novelty_results(scored: dict, budget: dict | None = None) -> None:
    """A novelty experiment's headline on each subset, per rung and budget (``experiments.novelty``; the
    measures are in ``novelty_measures``, the development diagnostics in ``novelty_readings``): the improvement over
    chance and the within-person reference, each with its interval and whether it lies above its line, the hit rate,
    the chance reference and the controls' false alarms per person-year with their interval, each over the whole start
    set of the task's own labelling; and the experiment's one conclusion.

    ``budget`` is the experiment's ``budget`` field: given, each secondary budget (``analysis.novelty.calibrate``'s
    ``SECONDARY``) is printed after the condition's own two, marked secondary and named, since it chose nothing.

    **The conclusion** is the main detector's (the spec's ``main_detector``), at the strict budget, on the evaluation
    set: it warns only when it beats both references, the interval of the improvement over chance above 0
    (``beats_chance``) and that of the within-person reference above 1 (``above_1``), both from the same case draws.
    The record's ``warns`` row holds it (``analysis.novelty.measures``; no other detector or budget has the row), and
    the summary prints it rather than combining the two rows again: "warns" or "does not warn". Every other line gives
    its intervals and concludes nothing, and an experiment naming no main detector says so and draws no conclusion. On
    the data that made the choice each interval is marked in-sample, and nothing is concluded.

    On the evaluation set, a budget whose false alarms' whole interval lies above it was not kept
    (``budget_not_kept``): the line says so, with the hit rate and the chance reference at the budget, off the curve.
    Last, there, the main detector's results by the groups the experiment names (:func:`_print_start_groups`) and its
    controls' by their care (:func:`_print_control_groups`); and on every set read, its alarms in the windows of its
    controls' lives the experiment names (:func:`_print_control_windows`).
    """
    import pandas as pd

    from riseup.analysis.novelty import calibrate, measures
    from riseup.preprocessing.outcomes.splits import TASK_EVALUATE

    secondary = {float(value): name for name, value in ((budget or {}).get(calibrate.SECONDARY) or {}).items()}
    seal = scored.get("evaluate") or {}
    if seal.get("sealed"):
        print("task_evaluate    : sealed, read on nothing above; --rescore --unseal-evaluate reads it, fitting nothing")
    elif seal:
        print(f"task_evaluate    : unsealed at {seal.get('unsealed_at')}")
    for other in seal.get("unsealed_on_split") or []:
        print(f"NOTE             : {other['analysis_id']}, on this experiment's split, had task_evaluate unsealed "
              f"at {other['unsealed_at']}: a choice made after it is not blind to task_evaluate")
    after = seal.get("chosen_after_unseal")
    if after:
        print(f"NOTE             : this experiment's choice was made at {after['at']}, after task_evaluate was "
              f"unsealed on its split by {', '.join(u['analysis_id'] for u in after['unsealed'])} "
              "(--choose-after-unseal): it is not blind to task_evaluate, and its record says so")
    store = scored.get("store") or {}
    if store:
        print(f"store            : worn-hour rule {store.get('wear_rule') or 'not recorded'} (the canonical store's "
              f"build {store.get('build_id') or 'unrecorded'}, by its build record)")
    development = scored.get("development") or {}
    if development.get("says"):
        print(f"development set  : {development['subset']}: {development['says']}")
    table = (scored.get("novelty") or {}).get("measures")
    if table is None or not len(table):
        return
    whole = table.loc[((table["reading"] == measures.PRIMARY) & table["stratum"].isna()
                       & table["lead_days"].isna() & table["budget"].notna()).to_numpy(dtype=bool)]
    main = scored.get("main_detector")
    if main is None:
        print("main detector    : none among the rungs run (the experiment's main_detector field names none, or --rungs "
              "left some of its rungs out): both references are given with their intervals, and no conclusion is drawn")
    else:
        chosen = "none of its rungs competes, so no conclusion is drawn" if main["rung"] is None else (
            f"rung {main['rung']}; it warns where the improvement over chance lies above 0 and the within-person "
            "reference above 1, at the strict budget on the evaluation set, and no other line is a conclusion")
        print(f"main detector    : {main['detector']}: {chosen}")
    print("measures         : improvement over chance [interval]; within-person reference [interval]; hit rate, "
          "chance reference; false alarms a controls' cold person-year [interval], at each budget"
          + ("" if not secondary else ", the secondary budgets after the condition's own (read at the settings "
                                      "chosen at the strict budget: they choose nothing)"))
    groups = list(whole.groupby(["rung", "task_set", "budget"], sort=False))
    # Within each rung and subset, the condition's own budgets first, then the secondary ones, each in its order.
    first = {key[:2]: i for i, (key, _) in reversed(list(enumerate(groups)))}
    groups.sort(key=lambda item: (first[item[0][:2]], float(item[0][2]) in secondary))
    for (rung, subset, budget), rows in groups:
        def value(metric, population=None):
            pick = rows.loc[(rows["metric"] == metric).to_numpy(dtype=bool)]
            if population is not None:
                pick = pick.loc[(pick["population"] == population).fillna(False).to_numpy(dtype=bool)]
            return None if pick.empty else pick.iloc[0]

        def holds(row) -> bool:
            return row is not None and not pd.isna(row["value"]) and bool(row["value"])

        def said(row, mark: str) -> str:
            # A missing interval says why (measures.FEW_GROUPS_NOTE), so it never reads as a line not cleared.
            note = row.get("note")
            return f"{mark} ({note})" if isinstance(note, str) and note else mark

        gain, beats = value("improvement_over_chance"), value("beats_chance")
        ratio, above_1, verdict = value("within_person_ratio"), value("above_1"), value("warns")
        hit, chance = value("hit_rate"), value("chance_reference")
        rate, not_kept = value("false_alarms_per_person_year", "controls"), value("budget_not_kept")
        if gain is None:
            continue
        # Only the evaluation set tests a choice. On the data that made it, an interval above its line is no evidence:
        # the improvement there is the in-sample maximum of the configurations searched, above zero even with no
        # effect, and the within-person reference is read on the same people.
        evaluated = subset == TASK_EVALUATE
        flag = said(gain, "" if not holds(beats) else
                    " above 0" if evaluated else " above zero in-sample (chosen here)")
        reference = "" if ratio is None else (
            f"; within-person {_number(ratio['value'])} [{_number(ratio['ci_low'])}, {_number(ratio['ci_high'])}]"
            + said(ratio, "" if not holds(above_1) else " above 1" if evaluated else " above 1 in-sample"))
        warns = "" if not evaluated or verdict is None else (
            "; warns (beats both references)" if holds(verdict) else "; does not warn (does not beat both references)")
        over = ""
        if holds(not_kept):
            at_budget = {row["metric"]: row["value"] for _, row in table.loc[(
                (table["rung"] == rung) & (table["task_set"] == subset) & (table["budget"] == budget)
                & (table["stratum"] == measures.CURVE_AT_BUDGET)).fillna(False).to_numpy(dtype=bool)].iterrows()}
            over = (f"; the budget was not kept: at {float(budget):g}, off the curve, hit "
                    f"{_number(at_budget.get('hit_rate'))}, chance {_number(at_budget.get('chance_reference'))}")
        named = secondary.get(float(budget))
        at = f"at {float(budget):g}" + ("" if named is None else f" (secondary: {named})")
        print(f"  {rung:<14} {subset:<20} {at}: {_number(gain['value'])} [{_number(gain['ci_low'])}, "
              f"{_number(gain['ci_high'])}]{flag}{reference}{warns}; hit "
              f"{_number(None if hit is None else hit['value'])}, chance "
              f"{_number(None if chance is None else chance['value'])}; false alarms "
              + ("-" if rate is None else f"{_number(rate['value'])} [{_number(rate['ci_low'])}, "
                                            f"{_number(rate['ci_high'])}]") + over)
    _print_start_groups(table, main)
    _print_control_groups(table, main)
    _print_control_windows(table, main)


def _print_start_groups(table, main: dict | None) -> None:
    """The main detector's results by group of start on the evaluation set (``analysis.novelty.measures``'s
    ``start_group`` rows; nothing where the record has none): per group its starts and the people they are of, the hit
    rate, the chance reference and the improvement over chance, each with its interval. A description: nothing is said
    of where an interval lies."""
    from riseup.analysis.novelty import measures

    prefix = f"{measures.START_GROUP}="
    mine = table.loc[table["stratum"].astype("string").str.startswith(prefix).fillna(False).to_numpy(dtype=bool)]
    if main is None or mine.empty:
        return
    print(f"by group         : rung {main['rung']} at the strict budget on the evaluation set, a start placed by its "
          "case (a description, no conclusion): hit rate, chance reference, improvement over chance [interval]")
    for stratum, rows in mine.groupby("stratum", sort=False):
        of = {row["metric"]: row for _, row in rows.iterrows()}
        name = str(stratum)[len(prefix):]
        if "hit_rate" not in of:
            left = of["starts_in_no_group"]
            if left["value"]:
                print(f"  {name:<28} {int(left['value'])} starts are in none of its groups")
            continue

        def said(metric: str) -> str:
            row = of[metric]
            return f"{_number(row['value'])} [{_number(row['ci_low'])}, {_number(row['ci_high'])}]"

        print(f"  {name:<28} {int(of['hit_rate']['n'])} starts of {int(of['cases_in_group']['value'])} people: hit "
              f"{said('hit_rate')}, chance {said('chance_reference')}, improvement {said('improvement_over_chance')}")


def _print_control_groups(table, main: dict | None) -> None:
    """The main detector's controls by their care on the evaluation set (``analysis.novelty.measures``'s
    ``control_group`` rows; nothing where the record has none): per group and budget the chance reference and the false
    alarms per person-year, each with its interval. No conclusion is drawn from them."""
    from riseup.analysis.novelty import measures

    prefix = f"{measures.CONTROL_GROUP}="
    mine = table.loc[table["stratum"].astype("string").str.startswith(prefix).fillna(False).to_numpy(dtype=bool)]
    if main is None or mine.empty:
        return
    print(f"controls by care : rung {main['rung']} on the evaluation set, by the controls' care before the start they are "
          "matched to (no conclusion): chance reference; false alarms a person-year [interval], at each budget")
    for stratum, rows in mine.groupby("stratum", sort=False):
        name = str(stratum)[len(prefix):]
        whole = rows.loc[rows["budget"].isna().to_numpy(dtype=bool)].set_index("metric")
        if "controls_in_no_group" in whole.index:
            left = whole.loc["controls_in_no_group", "value"]
            if left:
                print(f"  {name:<28} {int(left)} controls have no pseudo-episode here, and are in none of its groups")
            continue
        people = whole.loc["pseudo_episode_controls"]
        cut = people["note"] if isinstance(people["note"], str) else None
        print(f"  {name:<28} pseudo-episodes of {int(people['value'])} controls" + ("" if cut is None else f" ({cut})"))
        for budget, at in rows.loc[rows["budget"].notna().to_numpy(dtype=bool)].groupby("budget", sort=False):
            of = {row["metric"]: row for _, row in at.iterrows()}

            def said(metric: str) -> str:
                row = of[metric]
                return f"{_number(row['value'])} [{_number(row['ci_low'])}, {_number(row['ci_high'])}]"

            print(f"    at {float(budget):g}: chance {said('chance_reference')}; false alarms "
                  f"{said('false_alarms_per_person_year')}")


def _print_control_windows(table, main: dict | None) -> None:
    """The main detector's alarms in the windows of its controls' lives (``analysis.novelty.measures``'s
    ``control_windows`` rows; nothing where the record has none), on each set of people read: per name the windows and
    the controls they are of, then at each budget the ratio of the false alarms' rates inside and outside them, or the
    within-person ratio, each with its interval. No conclusion is drawn from them."""
    from riseup.analysis.novelty import measures

    mine = table.loc[(table["reading"] == measures.CONTROL_WINDOWS).fillna(False).to_numpy(dtype=bool)]
    if main is None or mine.empty:
        return
    print(f"control windows  : rung {main['rung']}, the controls' alarms in the windows named (no conclusion): the rate of "
          "false alarms inside over outside, or the within-person ratio with the windows' days in place of the hot days "
          "[interval], at each budget")
    for (subset, stratum), rows in mine.groupby(["task_set", "stratum"], sort=False):
        read = rows.loc[(rows["metric"] == "windows").to_numpy(dtype=bool)]
        if read.empty:      # the parts of a false-alarm reading: inside, outside, by offset
            continue
        name, _, without = str(stratum)[len("kind="):].partition(";without=")
        said = f"  {subset:<20} {name}" + (f", without {without}" if without else "")
        windows = read.iloc[0]
        print(f"{said}: {int(windows['value'])} windows of {int(windows['n'])} controls")
        for _, row in rows.loc[rows["metric"].isin(["rate_ratio", "within_person_ratio"]).to_numpy(dtype=bool)].iterrows():
            note = f" ({row['note']})" if isinstance(row["note"], str) and row["note"] else ""
            print(f"    at {float(row['budget']):g}: {_number(row['value'])} [{_number(row['ci_low'])}, "
                  f"{_number(row['ci_high'])}]{note}")


def _print_choice(scored: dict, spec, *, scored_on: dict | None = None) -> None:
    """The overall choice and leaderboard (b), marked: what the record holds, in words.

    ``scored_on`` is an ``apply`` experiment record's: where a rung's model was kept on this root's cohort, (b) is
    over the people its experiment held out for evaluation, and its heading says so.

    A novelty experiment's overall choice is labelled (``models.novelty.experiment.ACROSS_DETECTORS``): one rung over
    every detector, while each detector is read on its own choice, so no one reports it as the headline;
    leaderboard (b) marks each detector's own choice. Metric values only, no count: nothing here is floored, and
    nothing needs to be.
    """
    from riseup.models import apply as apply_mod

    held_out = any(entry["scoring"] == apply_mod.HELD_OUT for entry in (scored_on or {}).values())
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
        if choice["chosen"] is not None and choice.get("trial_score") is not None:
            # A novelty choice: the measure above, and beside it what the choice compared (its own name).
            print(f"  trial score    : {_number(choice['trial_score'])} (what the choice compared: the measure less "
                  "its tie-break term, which favours fewer false alarms, and less 3 where the within-person "
                  "reference is not above 1)")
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
    elif spec.protocol == "apply" and held_out:
        # no parts: a model kept on this root's cohort scores the people its experiment held out for evaluation
        where = ("the labelled units of the people each rung is scored on (above), scored once by each rung's kept "
                 "model (nothing fitted, no parts)")
    elif spec.protocol == "apply":  # no parts: each kept model scores every labelled unit once
        where = "every labelled unit, scored once by each rung's kept model (nothing fitted, no parts)"
    else:
        where = "the mean over the evaluate parts"
    print(f"leaderboard (b)  : {metric}, unmatched, {'everyone' if stratum == 'all' else 'the representative sample'}, "
          + where + ("; each score [its 95 % interval]" if head["ci_low"].notna().any() else ""))
    width = max(22, *(len(str(r)) for r in head["rung"].unique()))
    for rung, rows in head.groupby("rung", sort=False):
        found = [rows.loc[(rows["task_set"] == s).fillna(False).to_numpy(dtype=bool) if s is not None
                          else rows["task_set"].isna().to_numpy(dtype=bool)] for s in subsets]
        text = " / ".join(_scored(found_rows.iloc[0]) if len(found_rows) else "-" for found_rows in found)
        print(f"  {rung:<{width}} {rows['role'].iloc[0]:<15} {rows['choice'].iloc[0]:<31} {text}")


def _scored(row) -> str:
    """A headline row's score with its interval (``ci_low`` to ``ci_high``), the interval left out where the results
    hold none (no bootstrap draw, a mean over seeds)."""
    import pandas as pd

    low, high = row["ci_low"], row["ci_high"]
    interval = "" if pd.isna(low) or pd.isna(high) else f" [{_number(float(low))}, {_number(float(high))}]"
    return _number(float(row["value"])) + interval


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
                                unseal_evaluate=bool(args.unseal_evaluate), record_workers=args.record_workers,
                                choose_after_unseal=bool(args.choose_after_unseal),
                                keep_scoring_models=bool(getattr(args, "keep_scoring_models", False)))


#: What ``--help`` ends with: usage examples, printed line for line (``_entry.ExamplesHelpFormatter``).
HELP_EXAMPLES: str = """examples:
  # What would be trained and read, and which rounds are done already; trains nothing.
  python -m riseup.run.experiment --data-root my-study --experiment my-experiment.json --dry-run

  # The experiment, run and scored.
  python -m riseup.run.experiment --data-root my-study --experiment my-experiment.json"""


def build_parser() -> argparse.ArgumentParser:
    from riseup.models.train import config as train_config
    from riseup.preprocessing.io import budget
    from riseup.run import _entry

    parser = argparse.ArgumentParser(
        description=_entry.help_description(__doc__, "experiment"),
        epilog=HELP_EXAMPLES,
        formatter_class=_entry.ExamplesHelpFormatter,
    )
    store = parser.add_argument_group("the dataset folder")
    store.add_argument(
        "--data-root", required=True, type=_entry.dataset_root,
        help="The dataset folder: a local path or a gs:// address.",
    )
    science = parser.add_argument_group("the experiment")
    science.add_argument("--experiment", required=True, metavar="SPEC.json",
                         help="The experiment spec, a JSON file.")
    science.add_argument("--rungs", default=None, metavar="A,B",
                         help="Run only these models, by their names in the spec's rungs. Recorded with the spec, so "
                              "it makes another experiment.")
    science.add_argument("--set", action="append", default=[], metavar="PATH=VALUE",
                         help="Change one field of the spec for this run, such as seed=1 or "
                              "rungs.logreg_steps.model=xgboost; give it again for more. Recorded with the spec, so "
                              "it makes another experiment.")
    operations = parser.add_argument_group("running")
    operations.add_argument("--device", choices=list(train_config.DEVICES), default="auto",
                            help="Where networks are trained: cpu, mps (an Apple GPU), cuda (an NVIDIA GPU), or auto, "
                                 "the best this computer has. Every other model trains on the CPU.")
    redo = operations.add_mutually_exclusive_group()
    redo.add_argument("--overwrite", action="store_true",
                      help="Train again every round the experiment needs, complete ones included, and rewrite its "
                           "record.")
    redo.add_argument("--rescore", action="store_true",
                      help="Score the complete rounds again and rewrite the experiment's record; train nothing. "
                           "Refused when a round the experiment needs is not complete.")
    operations.add_argument("--dry-run", action="store_true",
                            help="Plan the experiment, check it against the folder and say how much it would read; "
                                 "train nothing and write nothing.")
    operations.add_argument("--debug", action="store_true",
                            help="Print the traceback of an error beside its message.")
    # The ceiling is models.data.memory.MEMORY_LIMIT_BYTES. It holds for the array rungs' hydrated arrays, and at
    # planning for Ward's condensed distances (n(n-1)/2 float64s for n keys). A property of the machine: recorded in
    # the experiment record, in no identity.
    operations.add_argument(
        "--memory-limit-gib", type=_positive_gib, default=None, metavar="GIB",
        help="The most memory a network's data, or Ward clustering's distances, may take (default: 4). A larger need "
             "is refused before any model is trained. Epochs of a minute need 60 times what hourly ones do.")
    operations.add_argument(
        "--search-hours", type=_positive("hours"), default=None, metavar="H",
        help="Pause a search after this many hours: the trials finished are kept, nothing is scored or recorded, the "
             "command exits 5, and the same command continues the search.")
    operations.add_argument(
        "--weights-budget-gib", type=_positive("GiB"), default=None, metavar="G",
        help="Refuse the run, --dry-run included, when the trained models it keeps are estimated at more than this "
             "many GiB; the plan prints the estimate.")
    operations.add_argument(
        "--keep-scoring-models", action="store_true",
        help="Keep, beside the model the experiment keeps of each, the ones each round scored its held-out people "
             "with, for the first seed only. Counted by --weights-budget-gib. On an experiment already recorded, "
             "the run saves them, training a round again where it kept no model, and exits 3. Refused under "
             "descriptive and apply.")
    # The four options of an experiment on a stream of days. The workers of its rounds take one canonical shard's
    # people to a process at a time, so N also bounds the memory a round holds; the record workers one rung to a
    # process, each holding about one selection-data layout, and fewer on a remote root, where a cloud notebook's
    # memory is capped. Both are properties of the machine, in no identity. ``task_evaluate`` stays sealed in the
    # record and the printout until --unseal-evaluate: with --rescore it fits nothing (readings never choose), and
    # once unsealed a record stays so. A new choice on a split on which an experiment is unsealed is refused before
    # anything is fitted, --dry-run included (exit 1), for an experiment with no record yet or one refitted with
    # --overwrite; one recorded before can still be rescored and unsealed. With --choose-after-unseal the record says
    # that the choice was made after the unsealing, naming the experiments unsealed.
    novelty = parser.add_argument_group(
        "online novelty detection (under development)", "Refused for every other experiment.")
    novelty.add_argument(
        "--workers", type=_positive_int("workers"), default=None, metavar="N",
        help="How many processes a round is scored in, each needing about 1.5 GiB of memory (default: what this "
             "computer's cores and memory allow).")
    novelty.add_argument(
        "--record-workers", type=_positive_int("record workers"), default=None, metavar="N",
        help="How many processes the record is written in, one model to a process; the dry run prints the memory "
             "each needs (default: 2 on a gs:// folder, otherwise the smaller of --workers and the number of "
             "models).")
    novelty.add_argument(
        "--unseal-evaluate", action="store_true",
        help="Read the evaluation set, which the record and the printout leave out otherwise. A record that has "
             "read it stays so.")
    novelty.add_argument(
        "--choose-after-unseal", action="store_true",
        help="Allow a new choice on a split whose evaluation set an experiment has already read, which is refused "
             "otherwise. The record then says so.")
    tracking = parser.add_argument_group("tracking in Weights & Biases (W&B)")
    tracking.add_argument("--wandb", action="store_true",
                          help=f"Track each round in W&B {_entry.WANDB_LOGIN}: numbers only, never a model's weights. "
                               "On a gs:// folder nothing is sent: W&B's files stay beside each round, in wandb/.")
    tracking.add_argument("--wandb-project", default=None, metavar="PROJECT",
                          help="The W&B project the rounds go to; required with --wandb.")
    tracking.add_argument("--wandb-entity", default=None, metavar="ENTITY",
                          help="The W&B team or user the project belongs to; your W&B default when not given.")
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
