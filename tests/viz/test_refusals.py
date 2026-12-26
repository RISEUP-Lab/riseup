"""Refusals in plain words (``riseup.viz.views.refusals``): each entry pinned to the message the library really raises.

A refusal is said by its words, so a library message reworded would silently fall back to *unknown*. Here every
entry of ``refusals.CATALOGUE`` is met by making the library raise its real message, from the smallest input that
triggers it: a planned experiment on the invented episodic root (``tests/models/_episodic.py``, nights included),
the loaders' check of composed specs (``riseup.experiments.specs.check_specs``), the settings gate
(``riseup.experiments.compose.read_search``), a runner's dry run, or a direct call of the raising function. A
rewording then fails :func:`test_each_entry_says_the_real_message` instead.

Pinned besides: a malformed ``UnusableColumns`` met through a model is the dataset's, not
the model's; the refusal found inside a runner's output; unknown text said honestly; ``plain`` never raising; and
no internal word (rung, floor, gate, spec, shard, inner, holdout, ...) in what happened or what to try.
"""

from __future__ import annotations

import dataclasses
import json
import math
import pathlib
import random
import re
import tempfile
import typing as t

import pandas as pd
import pytest

from riseup.viz.views import refusals
from tests._requires import symlink_or_skip

pytest.importorskip("sklearn")

#: Words of the code that never reach the reader's "what happened" or "what to try" (the dashboard's vocabulary:
#: model, never rung; trivial baseline, never floor; and no field or flag of a spec).
INTERNAL_WORDS = re.compile(
    r"\b(?:rungs?|floors?|gates?|specs?|shards?|inner|holdout|units?|tasks?|stores?|keys?|arrays?|nested_cv"
    r"|single_split|min_nights|qc_pass)\b|--\w", re.IGNORECASE)

#: The reason the episodic root's description gives a column it declares unusable.
REASON = "this fixture's device reports the column with no meaning"

SLEEP = {"columns": ["TST", "WASO", "sleep_onset"], "statistics": ["mean", "sd", "n"], "min_nights": 4}
HGB = {"max_iter": 10, "early_stopping": False}
RUNGS = {"dummy": {"model": "dummy_random", "sources": []},
         "sleep": {"model": "hgb", "params": HGB, "sources": ["nights:sleep"]}}
ONE_DAY = {"unit": {"epoch_length_s": 3600, "length": 1, "step_size": 1, "max_gap_days": 1}}
FEATURE_SET = "E3600_L7_S7_steps"


@dataclasses.dataclass(frozen=True)
class Context:
    """What the producers raise their messages on: the episodic root with nights, the same without, a work folder."""

    root: pathlib.Path
    bare: pathlib.Path
    work: pathlib.Path


def build_context(base: pathlib.Path) -> Context:
    """The roots every producer reads (about ten seconds)."""
    from tests.models import _episodic

    (base / "work").mkdir(parents=True, exist_ok=True)
    return Context(root=_episodic.write_episodic_root(base / "root", nights=True),
                   bare=_episodic.write_episodic_root(base / "bare"), work=base / "work")


@pytest.fixture(scope="module")
def ctx(tmp_path_factory) -> Context:
    return build_context(tmp_path_factory.mktemp("refusals"))


# --- how the producers make the library refuse ------------------------------------------------------------------------


def _work(ctx: Context, name: str) -> pathlib.Path:
    """A new folder of its own under the work folder, so a producer may run twice on the module's roots."""
    return pathlib.Path(tempfile.mkdtemp(prefix=f"{name}-", dir=ctx.work))


def _spec_path(ctx: Context, name: str, *, night_sets=None, task=None, rungs=RUNGS) -> pathlib.Path:
    from tests.models import _episodic

    fields = {} if night_sets is None else {"night_sets": night_sets}
    return _episodic.experiment_spec(_work(ctx, name), rungs=rungs, task={**_episodic.TASK, **(task or {})},
                                     **fields)


def _planned(root: pathlib.Path, path: pathlib.Path) -> str:
    """The planner's refusal of the spec at ``path`` on ``root`` (``models.experiment.plan_experiment``)."""
    from riseup.models import experiment as ex

    with pytest.raises(ex.ExperimentError) as refused:
        ex.plan_experiment(root, ex.load_experiment(path))
    return str(refused.value)


def _dry_run(root: pathlib.Path, path: pathlib.Path, capsys) -> str:
    """What ``python -m riseup.run.experiment --dry-run`` prints when it refuses: its output, then its errors."""
    from riseup.run import experiment as runner

    capsys.readouterr()
    assert runner.main(["--data-root", str(root), "--experiment", str(path), "--dry-run"]) == 1
    printed = capsys.readouterr()
    return printed.out + printed.err


def _linked(ctx: Context, name: str, description: dict) -> pathlib.Path:
    """The episodic root, every entry linked but its ``dataset_description.json``, which gains ``description``."""
    directory = _work(ctx, name) / "root"
    directory.mkdir()
    for entry in ctx.root.iterdir():
        if entry.name not in ("dataset_description.json", "runs", "analysis"):
            symlink_or_skip(directory / entry.name, entry)
    body = json.loads((ctx.root / "dataset_description.json").read_text(encoding="utf-8"))
    (directory / "dataset_description.json").write_text(json.dumps({**body, **description}), encoding="utf-8",
                                                        newline="\n")
    return directory


def _with_feature_config(root: pathlib.Path, config: dict) -> None:
    """A feature set's configuration on ``root``, which a model's read of it opens first (``tabular.check_store``)."""
    from riseup.preprocessing.io import features

    path = pathlib.Path(features.config_path(root, FEATURE_SET))
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(config), encoding="utf-8", newline="\n")


def _checked(task: dict, experiment: dict) -> str:
    """The loaders' refusal of composed specs (``specs.check_specs``), as the Models tab receives it."""
    from riseup.experiments import specs

    with pytest.raises(specs.SpecsRefused) as refused:
        specs.check_specs(task, experiment)
    return str(refused.value)


def _settings(model: str, text: str, **context) -> str:
    """The settings gate's refusal of a model's YAML (``compose.read_search``), as the add form receives it."""
    from riseup.experiments import compose

    search, _, refusal = compose.read_search(model, text, **context)
    assert search is None and refusal is not None
    return refusal


def _classification(rungs: dict, *, inner: str = "holdout", **fields) -> tuple[dict, dict]:
    from riseup.experiments import compose
    from tests.models.tasks._frames import PRIMARY

    return dict(PRIMARY), compose.experiment_dict(target_kind="classes", protocol="nested_cv", inner=inner, seed=0,
                                                  metric="auroc", rungs=rungs, **fields)


def _mlp(**params) -> dict:
    from riseup.experiments import compose

    return compose.rung_body("mlp", channels=["steps"], params={"max_epochs": 1, **params})


def _scored(ctx: Context, monkeypatch, name: str, reported: dict) -> str:
    """A round's failed scoring reason (``fit._Scoring.round_entry``) with a scorer giving no value of its own."""
    import pandas as pd

    from riseup.models import fit, schema

    monkeypatch.setattr(fit.runs, "write_metrics", lambda directory, payload, filesystem=None: payload)
    scoring = fit._Scoring(scorer=lambda names: ((lambda rows, threshold=None: {}), {n: "max" for n in names}),
                           target={"metric": "silhouette", "level": "person"}, tracked=(), threshold_policy=None,
                           round_threshold=None, class_names=(), positive_class=None, task_level=None)
    keys = pd.DataFrame({"participant_id": ["a", "b"]})
    entry = scoring.round_entry(_work(ctx, name), f"{schema.VERBS[1]}-{'0' * 16}", index=keys, proba=None,
                                fit_units=keys, part=0, output_kind="cluster", rows=keys.assign(cluster=0),
                                reported=reported)
    assert entry["status"] == "failed"
    return entry["reason"]


def _diverged() -> str:
    """A trial whose target came out as no number: its reason (``search._run_trial``)."""
    from riseup.models import search

    target = search.Target(name="auroc", greater_is_better=True, source="metric")
    trial = search._run_trial(lambda setting, context: {"auroc": math.nan}, 0, {}, target, "a" * 16, context=None)
    assert trial["status"] == "failed"
    return trial["reason"]


def _search_failed(ctx: Context, objective) -> str:
    from riseup.models import search

    target = search.Target(name="auroc", greater_is_better=True, source="metric")
    record = search.SearchRecord(_work(ctx, "search") / "searches" / f"search-{'b' * 16}.json", fresh=True)
    with pytest.raises(search.SearchFailed) as failed:
        search.run_search(None, objective, target=target, seed=0, record=record)
    return str(failed.value)


# --- the producers: each entry's real messages ------------------------------------------------------------------------


def _description_malformed(ctx, monkeypatch, capsys) -> list[str]:
    from riseup.preprocessing.io import canonical

    bad = {"UnusableColumns": ["sleep_latency"]}
    plain_root = _work(ctx, "described")
    (plain_root / "dataset_description.json").write_text(json.dumps(bad), encoding="utf-8", newline="\n")
    with pytest.raises(ValueError) as direct:
        canonical.dataset_unusable_columns(plain_root)
    nights = _linked(ctx, "malformed-nights", bad)
    features = _linked(ctx, "malformed-features", bad)
    _with_feature_config(features, {"signal_column": "steps"})
    forest = {"forest": {"model": "hgb", "params": HGB, "sources": [f"features:{FEATURE_SET}[descriptive]"]}}
    return [str(direct.value),
            _planned(nights, _spec_path(ctx, "malformed-nights", night_sets={"sleep": SLEEP})),
            # A malformed description met while a model's feature set is opened, so the planner names the model.
            _planned(features, _spec_path(ctx, "malformed-features", rungs=forest)),
            _dry_run(nights, _spec_path(ctx, "malformed-dry", night_sets={"sleep": SLEEP}), capsys)]


def _declared_unusable(ctx, monkeypatch, capsys) -> list[str]:
    from riseup.models.data import tabular
    from riseup.models.tasks import spec as task_spec
    from tests.models import _episodic

    night = _linked(ctx, "declared-night", {"UnusableColumns": {"intervals": {"WASO": REASON}}})
    signal = _linked(ctx, "declared-signal", {"UnusableColumns": {"epochs": {"steps": REASON}}})
    _with_feature_config(signal, {"signal_column": "steps"})
    with pytest.raises(ValueError) as store:
        tabular.check_store(signal, FEATURE_SET, task_spec.load(_episodic.TASK).unit)
    return [_planned(night, _spec_path(ctx, "declared-night", night_sets={"sleep": SLEEP})), str(store.value)]


def _night_sd_one_day(ctx, monkeypatch, capsys) -> list[str]:
    path = _spec_path(ctx, "sd", night_sets={"sleep": SLEEP}, task=ONE_DAY)
    return [_planned(ctx.root, path), _dry_run(ctx.root, path, capsys)]


def _night_min_above(ctx, monkeypatch, capsys) -> list[str]:
    return [_planned(ctx.root, _spec_path(ctx, "min", night_sets={"sleep": {**SLEEP, "min_nights": 8}}))]


def _night_column_unavailable(ctx, monkeypatch, capsys) -> list[str]:
    return [_planned(ctx.root, _spec_path(ctx, "unavailable",
                                          night_sets={"sleep": {**SLEEP, "columns": ["TST", "midpoint"]}}))]


def _night_no_value(ctx, monkeypatch, capsys) -> list[str]:
    few = {"columns": ["prv_rmssd_mean"], "statistics": ["mean", "n"], "min_nights": 7}
    return [_planned(ctx.root, _spec_path(ctx, "no-value", night_sets={"sleep": few}))]


def _features_overlap(ctx, monkeypatch, capsys) -> list[str]:
    """Two models' sources of one feature set sharing columns: whole families (which the page composes away,
    ``compose.disjoint_inputs``, so the message is made on the experiment as a hand would write it), and a column
    named beside its family (which nothing composes away)."""
    task, experiment = _classification({})
    families = {"a": {"model": "logreg", "sources": [f"features:{FEATURE_SET}[descriptive]"]},
                "b": {"model": "hgb", "sources": [f"features:{FEATURE_SET}[descriptive,cosinor]"]}}
    named = {"a": {"model": "logreg", "sources": [f"features:{FEATURE_SET}[IS]"]},
             "b": {"model": "hgb", "sources": [f"features:{FEATURE_SET}[nonparametric]"]}}
    assert _classification(named)[1]["rungs"] == named  # left as written: the library's to refuse
    return [_checked(task, {**experiment, "rungs": families}), _checked(*_classification(named))]


def _nights_overlap(ctx, monkeypatch, capsys) -> list[str]:
    """One summary of a night measure asked from two numbers of nights, through the page's own composing."""
    sets = {"a_nights": {"columns": ["TST"], "statistics": ["mean"], "min_nights": 2},
            "b_nights": {"columns": ["sleep_onset", "TST"], "statistics": ["sd", "mean"], "min_nights": 3}}
    rungs = {"a": {"model": "logreg", "sources": ["nights:a_nights"]},
             "b": {"model": "hgb", "sources": ["nights:b_nights"]}}
    return [_checked(*_classification(rungs, night_sets=sets))]


def _nights_table_incomplete(ctx, monkeypatch, capsys) -> list[str]:
    return [_planned(ctx.bare, _spec_path(ctx, "bare", night_sets={"sleep": SLEEP}))]


def _circadian_empty(ctx, monkeypatch, capsys) -> list[str]:
    from riseup.models.data import tabular

    source = "features:E3600_L1_S1_steps[circadian]"
    return [tabular.circadian_not_applicable_message(source, ["circadian"], length=1, minimum=2),
            tabular.circadian_not_applicable_message(source, ["circadian"])]


def _target_undefined(ctx, monkeypatch, capsys) -> list[str]:
    return [_scored(ctx, monkeypatch, "undefined", {"silhouette": None})]


def _target_not_finite(ctx, monkeypatch, capsys) -> list[str]:
    return [_scored(ctx, monkeypatch, "not-finite", {}), _diverged(),
            _search_failed(ctx, lambda setting, context: {"auroc": math.nan})]


def _no_trial_succeeded(ctx, monkeypatch, capsys) -> list[str]:
    from riseup.models import search

    def fails(setting, context):
        raise search.TrialFailed("the trial's fit raised")

    return [_search_failed(ctx, fails)]


def _array_inner_cv(ctx, monkeypatch, capsys) -> list[str]:
    from tests.models.tasks._frames import PRIMARY

    return [_checked(*_classification({"mlp": _mlp()}, inner="cv")),
            _settings("mlp", "params:\n  max_epochs: 1\n", task=dict(PRIMARY), protocol="nested_cv", inner="cv",
                      channels=["steps"])]


def _array_bayes_nested(ctx, monkeypatch, capsys) -> list[str]:
    from riseup.experiments import compose

    bayes = compose.rung_body("mlp", channels=["steps"], params={"max_epochs": 1}, search={
        "method": "bayes", "seed": 0, "n_trials": 2,
        "parameters": {"lr": {"distribution": "log_uniform_values", "min": 1e-4, "max": 1e-2}}})
    return [_checked(*_classification({"mlp": bayes}))]


def _schedule_follows_score(ctx, monkeypatch, capsys) -> list[str]:
    return [_checked(*_classification({"mlp": _mlp(scheduler="plateau")}))]


def _own_score_inner_cv(ctx, monkeypatch, capsys) -> list[str]:
    from riseup.experiments import compose

    task = compose.clustering_task_dict(labelling=None, labelling_mode=None, level="participant",
                                        unit={"epoch_length_s": 3600, "length": 7, "step_size": 7, "max_gap_days": 1},
                                        split="study_v1")
    kmeans = compose.clustering_rung_body("kmeans", sources=[f"features:{FEATURE_SET}[descriptive]"],
                                          values={"n_clusters": [2, 3]}, chosen_by="silhouette")
    experiment = compose.clustering_experiment_dict(protocol="nested_cv", inner="cv", seed=0, metric="silhouette",
                                                    rungs={"kmeans": kmeans}, labelled=False, n_classes=0)
    return [_checked(task, experiment)]


def _tuned_cutoff_next_fold(ctx, monkeypatch, capsys) -> list[str]:
    from riseup.experiments import compose

    hgb = compose.rung_body("hgb", sources=["calendar"], params={"max_iter": 10})
    return [_checked(*_classification({"hgb": hgb}, threshold_policy={"policy": "tuned", "objective": "youden"}))]


def _settings_not_yaml(ctx, monkeypatch, capsys) -> list[str]:
    return [_settings("hgb", "params: [", task=None)]


def _settings_not_mapping(ctx, monkeypatch, capsys) -> list[str]:
    return [_settings("hgb", "- 1\n- 2\n", task=None)]


def _parameter_unknown(ctx, monkeypatch, capsys) -> list[str]:
    from tests.models.tasks._frames import PRIMARY

    context = dict(task=dict(PRIMARY), protocol="single_split", sources=["calendar"])
    return [_settings("hgb", "params:\n  depth: 3\n", **context),
            _settings("hgb", "search:\n  method: grid\n  seed: 0\n  parameters:\n    depth:\n      values: [1, 2]\n",
                      **context)]


def _parameter_outside(ctx, monkeypatch, capsys) -> list[str]:
    from tests.models.tasks._frames import PRIMARY

    return [_settings("hgb", "params:\n  max_iter: -5\n", task=dict(PRIMARY), protocol="single_split",
                      sources=["calendar"])]


def _out_of_memory(ctx, monkeypatch, capsys) -> list[str]:
    from riseup.models import search
    from riseup.run import _entry

    def runs_out(setting, context):
        raise MemoryError

    target = search.Target(name="auroc", greater_is_better=True, source="metric")
    record = search.SearchRecord(_work(ctx, "memory") / "searches" / f"search-{'c' * 16}.json", fresh=True)
    with pytest.raises(search.SearchOutOfMemory) as paused:
        search.run_search(None, runs_out, target=target, seed=0, record=record)
    return [_entry.out_of_memory_words(), str(paused.value)]


def _read_too_large(ctx, monkeypatch, capsys) -> list[str]:
    from riseup.preprocessing.io import budget

    hint = "run fewer models"
    return [budget.refusal(5 * 1024**3, force=False, hint=hint, budget=3 * 1024**3, root=ctx.root),
            budget.refusal(None, force=False, hint=hint, root=ctx.root),
            # What a reader writes, priced by the same budget (riseup.run.embed's tables).
            budget.refusal(5 * 1024**3, force=False, hint=hint, budget=3 * 1024**3, root=ctx.root, writes=True),
            budget.refusal(None, force=False, hint=hint, root=ctx.root, writes=True)]


def _path_too_long(ctx, monkeypatch, capsys) -> list[str]:
    """The long-path refusal, from a real plan and a limit one character under what its rounds need (as
    ``tests/run/test_long_path_refusal.py``): the launcher's own question (``places.long_path_refusal``), the dry
    run's output, and the form Models ⑤ hands the box (the dry run's errors, stripped: ``REFUSED: …``)."""
    from riseup import experiments
    from riseup.experiments import places
    from riseup.models import experiment as ex
    from riseup.models.io import runs
    from riseup.preprocessing.io import paths
    from riseup.run import experiment as runner

    path = _spec_path(ctx, "long-path", rungs={"dummy": RUNGS["dummy"]})
    plan = experiments.prepare(ctx.root, experiments.load(str(path)))
    needed = len(runs.longest_round_path(ctx.root, labelling=plan.spec.task.labelling,
                                         question=plan.spec.task.question, rounds=ex.round_shapes(plan)))
    asked = places.long_path_refusal(plan, limit=needed - 1)
    assert asked is not None
    monkeypatch.setattr(paths, "path_length_limit", lambda: needed - 1)
    capsys.readouterr()
    assert runner.main(["--data-root", str(ctx.root), "--experiment", str(path), "--dry-run"]) == 1
    printed = capsys.readouterr()
    assert printed.err.strip() == f"REFUSED: {asked}"
    return [asked, printed.out + printed.err, printed.err.strip()]


def _set_lacks_group(ctx, monkeypatch, capsys) -> list[str]:
    """Hold-out's refusal of a split one of whose three sets holds no person of a group
    (``models.experiment._check_single_split``): a split frozen beside the root's own, every person of one group
    moved out of ``task_select``."""
    from riseup.models.tasks import support
    from riseup.preprocessing.outcomes import split_files, splits
    from tests.models import _episodic

    name = "nogroup_v1"
    task = support.build_task(ctx.root, support.task_spec.load(dict(_episodic.TASK)))
    moved = task.spec.class_names[0]
    units = task.units
    held = set(units.loc[units["target"] == moved, "participant_id"].astype(str))
    if name not in split_files.list_splits(ctx.root):
        frame = split_files.read_frozen_split(ctx.root, _episodic.SPLIT).frame.copy()
        part = frame[splits.TASK_FOLD_COLUMN].map(
            lambda f: None if pd.isna(f) else {0: "task_evaluate", 1: "task_select"}.get(int(f), "task_fit"))
        part[(part == "task_select") & frame["participant_id"].astype(str).isin(held)] = "task_fit"
        frame[splits.TASK_SET_COLUMN] = pd.array(part, dtype="string")
        split_files.freeze_split(ctx.root, name, frame, provenance={})
    path = _episodic.experiment_spec(_work(ctx, "set-lacks"), rungs={"dummy": RUNGS["dummy"]},
                                     protocol="single_split", task={**_episodic.TASK, "split": name})
    planned = _planned(ctx.root, path)
    assert f"task_select holds no unit of ['{moved}']" in planned
    return [planned, f"REFUSED: {planned}"]


def _loaded(path: pathlib.Path) -> str:
    """The loaders' refusal of the experiment spec at ``path`` (``experiments.load``, which every runner calls)."""
    from riseup import experiments

    with pytest.raises(experiments.SpecRefused) as refused:
        experiments.load(path)
    return str(refused.value)


def _clustering_spec(ctx: Context, name: str, rungs: dict, *, metric: str = "silhouette") -> pathlib.Path:
    """A Hold-out clustering experiment on the kept-models fixture's task (``tests.experiments._unscorable``)."""
    from tests.experiments import _unscorable

    path = _unscorable.spec(_work(ctx, name), protocol="single_split", rungs=rungs)
    body = json.loads(path.read_text(encoding="utf-8"))
    body["selection"]["metric"] = metric
    path.write_text(json.dumps(body), encoding="utf-8", newline="\n")
    return path


def _kmeans(**fields) -> dict:
    from tests.models import _kept_root

    return {"model": "kmeans", "sources": [_kept_root.FEATURES], "params": {"n_clusters": 2}, **fields}


_GRID = {"method": "grid", "seed": 0, "parameters": {"n_clusters": {"values": [2, 3]}}}


def _output_kind(ctx, monkeypatch, capsys) -> list[str]:
    """The three roles of ``gate.OUTPUT_KIND_REFUSAL``: a tracked metric and the target as the loaders raise them
    (a support-vector classifier gives scores, and the Brier score reads probabilities); a model's own selection
    metric as ``gate.check_selection`` words it (``gate._output_refusal``; no model registered today reaches it,
    since the criteria a model may choose by are checked before, so the library's own function fills it in)."""
    from riseup.experiments import gate
    from tests.models import _kept_root

    svc = {"svc": {"model": "sklearn", "params": {"estimator": "sklearn.svm.SVC"}, "sources": [_kept_root.FEATURES]}}
    tracked = _loaded(_kept_root.spec(_work(ctx, "tracked"), rungs=svc, metrics=("auroc", "brier")))
    chosen_by_brier = _kept_root.spec(_work(ctx, "target"), rungs=svc, metrics=("auroc",))
    body = json.loads(chosen_by_brier.read_text(encoding="utf-8"))
    body["selection"]["metric"] = "brier"
    chosen_by_brier.write_text(json.dumps(body), encoding="utf-8", newline="\n")
    target = _loaded(chosen_by_brier)

    class Rung:
        base, model = "ward", "ward"

    own = gate._output_refusal(Rung, "cluster_auroc", role="its own selection metric", family="discrimination",
                               output_kind="assignment")
    assert "a tracked metric 'brier'" in tracked and "the target 'brier'" in target
    return [tracked, target, own, f"bad experiment spec: {target}"]


def _unreported_search_target(ctx, monkeypatch, capsys) -> list[str]:
    """k-means searched by the experiment's target, the mean log-likelihood, which only a Gaussian mixture gives."""
    from tests.models import _kept_root

    searched = _kmeans(params={}, search=_GRID)
    mixture = {"model": "gaussian_mixture", "sources": [_kept_root.FEATURES], "params": {"n_clusters": 2}}
    return [_loaded(_clustering_spec(ctx, "searched", {"km": searched, "gmm": mixture}, metric="log_likelihood"))]


def _no_competing_scored(ctx, monkeypatch, capsys) -> list[str]:
    floor = {"model": "dummy_cluster", "params": {"n_clusters": 2}}
    return [_loaded(_clustering_spec(ctx, "one", {"km": _kmeans()}, metric="log_likelihood")),
            _loaded(_clustering_spec(ctx, "two", {"floor": floor, "km": _kmeans()}, metric="log_likelihood"))]


def _nothing_chosen(ctx, monkeypatch, capsys) -> list[str]:
    """``pipeline.nothing_chosen`` on a choice whose rounds chose nothing: one round under Hold-out, one and two
    under nested cross-validation, each model's reason the library's own; and as the runner prints it
    (``riseup.run.experiment``: ``FAILED: <message>`` after its plan)."""
    from riseup.experiments import pipeline
    from riseup.models import fit

    reason = fit.TARGET_UNDEFINED_ON_KEYS.format(target="silhouette")

    def choice(rounds: list[int], protocol: str, inner: str | None) -> dict:
        failed = [{"status": "failed", "reason": reason} for _ in rounds]
        return {"among": ["kmeans", "gmm"], "selection_data": pipeline.SELECTION_DATA[(protocol, inner)],
                "per_round": [{"outer_round": r, "chosen": None} for r in rounds],
                "rungs": {"kmeans": {"rounds": failed}, "gmm": {"rounds": failed}}}

    one = pipeline.nothing_chosen(choice([0], "single_split", None), protocol="single_split")
    nested = pipeline.nothing_chosen(choice([1], "nested_cv", "holdout"), protocol="nested_cv")
    several = pipeline.nothing_chosen(choice([0, 1, 2], "nested_cv", "cv"), protocol="nested_cv")
    assert one and nested and several
    return [one, nested, several, f"protocol         : nested_cv\n\nFAILED: {nested}\n"]


#: Each catalogue entry, with the producer making the library raise its real messages.
PRODUCERS: dict[str, t.Callable[..., list[str]]] = {
    "description_malformed": _description_malformed,
    "declared_unusable": _declared_unusable,
    "night_sd_one_day": _night_sd_one_day,
    "night_min_above": _night_min_above,
    "features_overlap": _features_overlap,
    "nights_overlap": _nights_overlap,
    "night_column_unavailable": _night_column_unavailable,
    "night_no_value": _night_no_value,
    "nights_table_incomplete": _nights_table_incomplete,
    "circadian_empty": _circadian_empty,
    "nothing_chosen": _nothing_chosen,
    "output_kind": _output_kind,
    "unreported_search_target": _unreported_search_target,
    "no_competing_scored": _no_competing_scored,
    "target_undefined": _target_undefined,
    "target_not_finite": _target_not_finite,
    "no_trial_succeeded": _no_trial_succeeded,
    "array_inner_cv": _array_inner_cv,
    "array_bayes_nested": _array_bayes_nested,
    "schedule_follows_score": _schedule_follows_score,
    "own_score_inner_cv": _own_score_inner_cv,
    "tuned_cutoff_next_fold": _tuned_cutoff_next_fold,
    "settings_not_yaml": _settings_not_yaml,
    "settings_not_mapping": _settings_not_mapping,
    "parameter_unknown": _parameter_unknown,
    "parameter_outside": _parameter_outside,
    "out_of_memory": _out_of_memory,
    "read_too_large": _read_too_large,
    "path_too_long": _path_too_long,
    "set_lacks_group": _set_lacks_group,
}

ENTRIES = {entry.name: entry for entry in refusals.CATALOGUE}


def _internal_words(said: refusals.Plain) -> list[str]:
    return INTERNAL_WORDS.findall(f"{said.what}\n{said.try_}")


# --- every entry, on the library's real messages -----------------------------------------------------------------------


def test_every_entry_is_pinned_to_a_real_message():
    assert set(PRODUCERS) == set(ENTRIES)
    assert all(entry.part in refusals.PARTS for entry in refusals.CATALOGUE)


@pytest.mark.parametrize("name", list(PRODUCERS))
def test_each_entry_says_the_real_message(ctx, monkeypatch, capsys, name):
    texts = PRODUCERS[name](ctx, monkeypatch, capsys)
    assert texts
    for text in texts:
        assert refusals.which(text) == name, text
        said = refusals.plain(text)
        assert said.part == ENTRIES[name].part
        assert said.where and said.what and said.try_, said
        assert said.details == text  # verbatim, never cut
        assert not _internal_words(said), (_internal_words(said), said)


# --- what the words say -----------------------------------------------------------------------------------------------


def test_a_write_over_the_budget_is_said_as_a_write(ctx, monkeypatch, capsys):
    """A reader's table over the budget is said as what the reading would write, never as a read of the dataset."""
    read, _, write, unpriced_write = _read_too_large(ctx, monkeypatch, capsys)
    said = refusals.plain(write)
    assert "would write about 5.00 GiB" in said.what and "read about" not in said.what
    assert said.where == "how much reading the windows with this model writes"
    assert "would read about 5.00 GiB of the dataset" in refusals.plain(read).what
    # a write that could not be priced is said as a write too, never as a table missing from a read
    unpriced = refusals.plain(unpriced_write)
    assert unpriced.where == said.where and "would write" in unpriced.what and "would read" not in unpriced.what
    # ... on a bucket, or on a root of unknown kind, where the refusal speaks of the VM, as on a local folder
    from riseup.preprocessing.io import budget

    for root in ("gs://bucket/study", None):
        governed = budget.refusal(None, writes=True, root=root, force=False, hint="rerun with fewer measures")
        assert governed.startswith("error: this run could not be priced through the VM: how much it would write")
        said_there = refusals.plain(governed)
        assert said_there.where == said.where and "would write" in said_there.what, root
    assert "would read" in refusals.plain(budget.refusal(None, root="gs://bucket/study", force=False, hint="h")).what


def test_a_malformed_description_met_through_a_model_is_the_dataset_s(ctx, monkeypatch, capsys):
    """A malformed description met through a model: the planner names the model, and the page the dataset."""
    texts = _description_malformed(ctx, monkeypatch, capsys)
    through_a_model = texts[2]
    assert through_a_model.startswith("rung 'forest': ") and "UnusableColumns must be" in through_a_model
    for model in (None, "forest"):
        said = refusals.plain(through_a_model, model=model)
        assert said.part == "dataset" and "forest" not in said.where and "forest" not in said.what
        assert said.where == "the dataset's description file (dataset_description.json)"
        assert "not your study or your models" in said.what and "whoever prepared the dataset" in said.try_


def test_the_refusal_is_found_after_the_plan_and_the_warnings(ctx, capsys):
    printed = _dry_run(ctx.root, _spec_path(ctx, "found", night_sets={"sleep": SLEEP}, task=ONE_DAY), capsys)
    assert "REFUSED: " in printed
    said = refusals.plain("plan line\nWarning: something said first\n" + printed)
    assert refusals.which(printed) == "night_sd_one_day" and said.details.endswith(printed)
    assert said.where == "the nights of sleep a model reads (named 'sleep')"
    assert refusals.plain(printed, model="forest").where == "the model 'forest'"


def test_the_numbers_of_a_night_set_are_said(ctx, monkeypatch, capsys):
    said = refusals.plain(_night_min_above(ctx, monkeypatch, capsys)[0])
    assert "at least 8 nights" in said.what and "7 days long" in said.what and "at most 7 nights" in said.what
    assert "to 7 or fewer" in said.try_
    no_value = refusals.plain(_night_no_value(ctx, monkeypatch, capsys)[0])
    assert "7 usable nights" in no_value.what and "(prv_rmssd_mean)" in no_value.what


def test_a_model_named_by_the_message_or_by_the_caller(ctx, monkeypatch, capsys):
    cv = _array_inner_cv(ctx, monkeypatch, capsys)[0]
    assert refusals.plain(cv).where == "the deep-learning model 'mlp'"
    assert refusals.plain(cv, model="my_net").where == "the deep-learning model 'my_net'"
    assert "“On the next fold, as its model-selection set”" in refusals.plain(cv).try_
    outside = _parameter_outside(ctx, monkeypatch, capsys)[0]
    assert refusals.plain(outside).where == "the hyperparameters of the model 'hgb'"
    assert "'max_iter' was given -5" in refusals.plain(outside).what


def test_a_score_a_model_cannot_give(ctx, monkeypatch, capsys):
    none, diverged, every = _target_not_finite(ctx, monkeypatch, capsys)
    said = refusals.plain(none, model="dummy_cluster")
    assert said.where == "the model 'dummy_cluster'" and "by the silhouette" in said.what
    assert "gave no value" in said.what and "Models ③" in said.try_
    assert "diverged" in refusals.plain(diverged).what
    assert "every combination of hyperparameters tried (1 combination)" in refusals.plain(every).what
    one_cluster = refusals.plain(_target_undefined(ctx, monkeypatch, capsys)[0], model="gmm")
    assert "one single cluster" in one_cluster.what and "another number of clusters" in one_cluster.try_


def test_a_score_that_scores_no_model_and_a_round_that_chose_nothing_are_the_experiment_s(ctx, monkeypatch, capsys):
    """Two refusals, a score no model gives and a round in which no model could be scored, are about the choice of
    the score, whichever model met them; a search with nothing to rank by, and a score a model's output cannot take,
    are that model's."""
    for text in _no_competing_scored(ctx, monkeypatch, capsys):
        said = refusals.plain(text, model="km")
        assert said.part == "settings" and "km" not in said.where and "Models ③" in said.where
        assert "the mean log-likelihood" in said.what and "Models ③" in said.try_ and "Models ②" in said.try_
    one, nested, several, printed = _nothing_chosen(ctx, monkeypatch, capsys)
    assert refusals.plain(one).what.startswith("No model could be scored on the model-selection set, so")
    assert refusals.plain(nested).what.startswith("In round 1, no model could be scored on the data")
    assert refusals.plain(several).what.startswith("In rounds 0, 1 and 2, no model")
    assert refusals.plain(printed).part == "settings" and refusals.plain(printed).details == printed
    searched = refusals.plain(_unreported_search_target(ctx, monkeypatch, capsys)[0])
    assert searched.part == "model" and searched.where == "the hyperparameters of the model 'km'"
    assert "by the mean log-likelihood" in searched.what and "one value for each hyperparameter" in searched.try_
    tracked, target, own, _ = _output_kind(ctx, monkeypatch, capsys)
    assert refusals.plain(tracked).where == "the model 'svc'" and "reports" in refusals.plain(tracked).what
    assert "not a probability" in refusals.plain(tracked).what and "Models ③" not in refusals.plain(tracked).try_
    assert "the score chosen to pick the best model" in refusals.plain(target).what
    assert "Models ③" in refusals.plain(target).try_
    assert "choose its own hyperparameters" in refusals.plain(own).what
    assert "no measure of how well" in refusals.plain(own).what


def test_a_choice_on_models_and_the_computer_stay_where_they_are(ctx, monkeypatch, capsys):
    tuned = refusals.plain(_tuned_cutoff_next_fold(ctx, monkeypatch, capsys)[0], model="hgb")
    assert tuned.part == "settings" and tuned.where == "the cut-off between the two groups (Models ③)"
    memory = refusals.plain(_out_of_memory(ctx, monkeypatch, capsys)[0], model="hgb")
    assert memory.part == "computer" and "hgb" not in memory.where


def test_a_path_over_the_windows_limit_is_the_computer_s_and_says_the_notice_s_own_advice(ctx, monkeypatch, capsys):
    """The part is known (never "unknown"), the details are the text verbatim, and what to try is the notice's
    own, the shorter dataset folder first; a notice with several characters to save and no name to shorten too."""
    from riseup.viz.views import dataset as dataset_view

    for text in _path_too_long(ctx, monkeypatch, capsys):
        said = refusals.plain(text, model="hgb")
        assert said.part == "computer" and said.part != "unknown" and "hgb" not in said.where
        assert said.details == text
        assert "nothing was written" in said.what and "Windows on this computer limits" in said.what
        assert said.try_.startswith("Move the dataset to a folder with a shorter path, such as `C:\\data\\"
                                    f"{ctx.root.name}`")
        assert "the path has to be 1 character shorter" in said.try_
        assert "a label file or a model with a shorter name saves characters too" in said.try_
        assert said.try_.endswith("Or ask whoever manages this computer to turn on long paths in Windows.")
    bare = dataset_view.run_path_notice(ctx.root, "x" * 300, 259, labelling=None, model_keys=[])
    said = refusals.plain(f"REFUSED: {bare}")
    assert said.part == "computer" and "41 characters shorter" in said.try_ and "label file" not in said.try_


def test_a_set_is_said_in_the_page_s_words_and_the_details_keep_its_identifier(ctx, monkeypatch, capsys):
    """A library message names sets by their identifiers; what happened and what to try say them in the glossary's
    words (``split_use.sets_in_words``, the one definition), and the details stay verbatim."""
    from riseup.preprocessing.outcomes import splits
    from riseup.viz.views import split_use

    identifiers = (*splits.TASK_SETS, *splits.PRETRAIN_SETS)
    for text in _set_lacks_group(ctx, monkeypatch, capsys):
        assert "task_select" in text and "task_fit" in text and "task_evaluate" in text
        said = refusals.plain(text)
        assert said.part == "study" and said.details == text
        assert "the model-selection set holds nobody of the group" in said.what
        assert "in the training set for the models to learn from" in said.what
        assert "in the evaluation set to score it" in said.what
        for words in (said.where, said.what, said.try_):
            assert not any(name in words for name in identifiers), words
    # Any entry's words: a reason the dataset's description gives, quoting sets, is said in the same words.
    quoted = ("night set 'sleep' names 'WASO', and /d's dataset_description.json declares intervals.WASO unusable: "
              "task_fit+task_select and pretrain_fit hold none of it")
    said = refusals.plain(quoted)
    assert said.part == "model" and said.details == quoted
    assert split_use.sets_in_words("saying: task_fit+task_select and pretrain_fit")[len("saying: "):] in said.what
    assert "“the training set and the model-selection set and the pre-training set hold none of it”" in said.what
    assert not any(name in said.what for name in identifiers)
    # Unknown text reaches the reader in the details only, as it was written.
    unknown = refusals.plain("something about task_select nobody catalogued")
    assert unknown.part == "unknown" and unknown.what == refusals.UNKNOWN_WHAT and unknown.try_ == refusals.UNKNOWN_TRY
    assert unknown.details == "something about task_select nobody catalogued"


# --- unknown text, and never raising -----------------------------------------------------------------------------------


def test_unknown_text_is_said_honestly():
    said = refusals.plain("something RISE UP has never said before")
    assert said == refusals.Plain(part="unknown", where="", what=refusals.UNKNOWN_WHAT, try_=refusals.UNKNOWN_TRY,
                                  details="something RISE UP has never said before")
    assert refusals.which(said.details) is None
    assert refusals.plain("REFUSED: a refusal of a kind not known", model="kmeans").where == "the model 'kmeans'"
    assert "**Where:**" not in refusals.message(said) and refusals.UNKNOWN_WHAT in refusals.message(said)


def test_a_traceback_is_read_at_its_last_line():
    text = ("Traceback (most recent call last):\n  File \"x.py\", line 1, in <module>\n"
            "riseup.experiments.specs.SpecsRefused: the settings are not valid YAML: while parsing")
    assert refusals.which(text) == "settings_not_yaml"


def test_plain_never_raises_on_arbitrary_text():
    rng = random.Random(0)
    pieces = ["REFUSED: ", "FAILED:", "rung(s) [", "rung '", "'", "]", "(", ")", "\n", "night set '",
              "min_nights=", " day(s) ", "the target '", "is not finite (", "UnusableColumns", "\\", "{", "é", "\x00"]
    for _ in range(500):
        text = "".join(rng.choice(pieces) if rng.random() < 0.6 else chr(rng.randint(1, 0x2FFF))
                       for _ in range(rng.randint(0, 60)))
        said = refusals.plain(text, model=rng.choice([None, "m"]))
        assert said.part in refusals.PARTS and said.details == text
        refusals.which(text)
        refusals.message(said)
    for odd in (None, 3, b"bytes", object()):
        assert refusals.plain(odd).part in refusals.PARTS  # type: ignore[arg-type]


# --- drawn on the page (riseup.dashboard.refusal) ---------------------------------------------------------------------


def test_show_draws_where_what_and_try_then_the_details_verbatim():
    """``refusal.show`` draws what ``plain`` says and nothing else: the box, then the original text in an expander."""
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    def draw():
        from riseup.dashboard import refusal

        refusal.show("REFUSED: rung 'kmeans': /data/dataset_description.json: UnusableColumns must be an object of "
                     "tables; got ['sleep_latency']", model="kmeans")
        refusal.show("something RISE UP has never said before", warning=True)

    app = AppTest.from_function(draw, default_timeout=60).run()
    assert not app.exception
    known = ("REFUSED: rung 'kmeans': /data/dataset_description.json: UnusableColumns must be an object of tables; "
             "got ['sleep_latency']")
    unknown = "something RISE UP has never said before"
    assert [e.value for e in app.error] == [refusals.message(refusals.plain(known, model="kmeans"))]
    assert [w.value for w in app.warning] == [refusals.message(refusals.plain(unknown))]
    assert [x.label for x in app.expander] == [refusals.DETAILS_LABEL] * 2
    assert [c.value for c in app.code] == [known, unknown]


def test_two_models_reading_the_same_inputs_are_said_between_the_models(ctx, monkeypatch, capsys):
    """Neither refusal is one model's own: the page finds no model refused alone, and shows it on Models ②."""
    said = refusals.plain(_features_overlap(ctx, monkeypatch, capsys)[0])
    assert said.where == f"what two models read from the feature set '{FEATURE_SET}' (Models ②)"
    assert f"“features:{FEATURE_SET}[descriptive]”" in said.what and "whole families" in said.try_
    nights = refusals.plain(_nights_overlap(ctx, monkeypatch, capsys)[0])
    assert "the mean of Total sleep (TST)" in nights.what and "“from at least (nights)”" in nights.try_
