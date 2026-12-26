"""The rest of the search gate, at load and in ``--dry-run``, each refusal with its reason.

The gate's domain part (names, values, range ends, kinds, log scales, fixed ``params``,
switches) is pinned in ``test_domains.py``; what this file pins is the rest, and that
every refusal reaches ``--dry-run`` with its reason, writing nothing:

- **a model not declared for the task kind** (``ModelSpec.task_kinds``): every registered
  supervised model serves both kinds today, so the test narrows ``logreg``'s declaration
  to ``multiclass`` and asks a binary task of it;
- **a target or a tracked metric that does not apply** to the task kind
  (``auroc_ovr_macro`` on a binary task) **or to the model's output**: a probability
  metric (``brier``, ``log_loss``) on a model whose output is an uncalibrated score (the
  generic ``sklearn`` rung on ``LinearSVC``, which has ``decision_function`` only);
- **a threshold or argmax metric as the target**: ``recall`` and ``f1`` on a binary
  task, ``accuracy`` and ``balanced_accuracy`` on a multiclass one -- the target reads
  scores, never decisions; such a metric may still be tracked;
- **a ``goal`` contradicting the registry**: ``selection.goal`` is ``"maximize"`` or
  ``"minimize"``, optional, and must agree with the metric's direction; a spec without it
  records none (a new field enters an id only when set);
- **the generic ``sklearn`` rung's values checked by scikit-learn's own validation**,
  at planning at the latest: a fixed ``estimator_params`` value, every listed value and
  both ends of every range (``SVC``'s ``C: -1``, a ``kernel`` scikit-learn does not know);
- **what the gate admits**: a search on an array rung and a ``stop`` block are loaded,
  not refused as not built.

Where each check runs (``load_experiment``, ``experiments.check_scoring`` or planning) is
the builder's: the library-level tests accept a refusal from ``experiments.load`` or
``experiments.prepare`` (:func:`_refusal`), the runner tests one from ``--dry-run`` (exit 2
for a bad spec, 1 for a refusal at planning). The reason is asserted as the names it must
give (the metric, the parameter, the model and the kind), never the wording.
"""

from __future__ import annotations

import copy
import dataclasses
import pathlib
import re

import pytest

from riseup import experiments
from riseup.models import registry
from riseup.run import experiment as runner
from tests.models.search import _root

pytest.importorskip("sklearn")

HGB_RUNG = {"model": "hgb", "params": _root.HGB, "sources": ["calendar"]}
LINEAR_SVC = {"model": "sklearn", "params": {"estimator": "sklearn.svm.LinearSVC"}, "sources": ["calendar"]}
SVC = {"model": "sklearn", "params": {"estimator": "sklearn.svm.SVC", "estimator_params": {"probability": True}},
       "sources": ["calendar"]}
MULTICLASS_TASK = {**{k: v for k, v in _root.TASK.items() if k != "positive_class"},
                   "classes": {"unwell": ["unwell"], "well": ["well"], "remitted": ["remitted"]}}
FIXED = {"policy": "fixed", "value": 0.5}


def _raw(*, rungs=None, selection=None, report=("auroc", "brier"), policy=None, task=None) -> dict:
    return {
        "task": copy.deepcopy(_root.TASK if task is None else task), "protocol": "single_split",
        "weighting": "per_person", "level_aggregation": {"units": "mean_probability", "blocks": "mean"},
        "rungs": copy.deepcopy(rungs or {"boost": HGB_RUNG}),
        "selection": dict(selection or _root.SELECTION),
        "metrics": {"report": list(report), "threshold_policy": policy},
        "bootstrap": {"n": 10, "seed": 0}, "seed": 0,
    }


def _apply(*, report=("auroc",)) -> dict:
    """An ``apply`` spec: its rung a kept model's reference, no selection and no threshold policy (the loader
    refuses one under ``apply``); the reference is resolved at planning, after the checks pinned here."""
    raw = {k: v for k, v in _raw(report=report).items() if k != "selection"}
    return {**raw, "protocol": "apply", "rungs": {"boost": {"kept": "ex-0123456789abcdef/boost"}}}


def _svc_search(parameters: dict, **extra) -> dict:
    return {**copy.deepcopy(SVC), "search": {"method": "grid", "seed": 0, "parameters": parameters, **extra}}


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    return _root.write_root(tmp_path_factory.mktemp("gate") / "root")


@pytest.fixture
def logreg_multiclass_only(monkeypatch):
    """``logreg`` declared for multiclass tasks only (``ModelSpec.task_kinds``), for this test."""
    real = registry.MODELS.get

    def get(key):
        entry = real(key)
        if key == "logreg":
            return dataclasses.replace(entry, spec=dataclasses.replace(entry.spec, task_kinds=("multiclass",)))
        return entry

    monkeypatch.setattr(registry.MODELS, "get", get)


#: Refusals with no root needed: (id, the spec, a pattern per name the reason must give).
REFUSED = [
    ("target-on-another-task-kind", _raw(selection={**_root.SELECTION, "metric": "auroc_ovr_macro"}),
     [r"auroc_ovr_macro"]),
    ("tracked-on-another-task-kind", _raw(report=("auroc", "auroc_ovr_macro")), [r"auroc_ovr_macro"]),
    ("probability-target-on-scores", _raw(rungs={"svm": LINEAR_SVC}, report=("auroc",),
                                          selection={**_root.SELECTION, "metric": "log_loss"}),
     [r"log_loss", r"probabilit|score"]),
    ("probability-tracked-on-scores", _raw(rungs={"svm": LINEAR_SVC}, report=("auroc", "brier")),
     [r"brier", r"probabilit|score"]),
    ("threshold-target-recall", _raw(selection={**_root.SELECTION, "metric": "recall"},
                                     report=("auroc", "recall"), policy=FIXED), [r"recall", r"threshold"]),
    ("threshold-target-f1", _raw(selection={**_root.SELECTION, "metric": "f1"}, report=("auroc", "f1"),
                                 policy=FIXED), [r"\bf1\b", r"threshold"]),
    ("goal-against-a-rising-metric", _raw(selection={**_root.SELECTION, "goal": "minimize"}),
     [r"goal", r"auroc", r"maximi[sz]e"]),
    ("goal-against-a-falling-metric", _raw(selection={**_root.SELECTION, "metric": "brier", "goal": "maximize"}),
     [r"goal", r"brier", r"minimi[sz]e"]),
    ("goal-unknown", _raw(selection={**_root.SELECTION, "goal": "upwards"}), [r"goal", r"upwards"]),
    # What analysis would refuse after the rounds are fitted, refused before (its one definition of each rule).
    ("threshold-metric-without-a-policy", _raw(report=("auroc", "recall")), [r"recall", r"threshold_policy"]),
    ("accuracy-without-balanced-accuracy", _raw(report=("auroc", "accuracy"), policy=FIXED),
     [r"\baccuracy\b", r"balanced_accuracy"]),
    ("a-metric-named-twice", _raw(report=("auroc", "brier", "auroc")), [r"auroc", r"twice"]),
    ("threshold-metric-under-apply", _apply(report=("auroc", "recall")),
     [r"recall", r"\bapply\b", r"threshold polic"]),
]

#: Refusals of scikit-learn's own validation: (id, the rung, a pattern per name the reason must give).
SKLEARN_REFUSED = [
    ("fixed-value", {**SVC, "params": {**SVC["params"], "estimator_params": {"probability": True, "C": -1.0}}},
     [r"\bC\b"]),
    ("a-listed-value", _svc_search({"estimator_params.C": {"values": [-1.0, 1.0]}}), [r"\bC\b"]),
    ("a-range-end", {**_svc_search({}), "search": {
        "method": "random", "seed": 0, "n_trials": 3,
        "parameters": {"estimator_params.C": {"distribution": "uniform", "min": -1.0, "max": 1.0}}}}, [r"\bC\b"]),
    ("a-choice-it-does-not-know", _svc_search({"estimator_params.kernel": {"values": ["linear", "banana"]}}),
     [r"kernel", r"banana"]),
    ("inside-an-alternative", _svc_search({"estimator_params.C": {"values": [0.1, 1.0]}}, one_of=[
        {"estimator_params.kernel": {"value": "linear"}},
        {"estimator_params.kernel": {"value": "rbf"}, "estimator_params.gamma": {"values": [-0.5, 0.1]}}]),
     [r"gamma"]),
    # A choice inside the estimator's own fit; only task_select chooses.
    ("cross-validation-inside", {"model": "sklearn", "params": {"estimator": "sklearn.linear_model.LogisticRegressionCV"},
                                 "sources": ["calendar"]}, [r"LogisticRegressionCV", r"task_select"]),
    ("early-stopping-on", {"model": "sklearn", "sources": ["calendar"], "params": {
        "estimator": "sklearn.ensemble.HistGradientBoostingClassifier", "estimator_params": {"early_stopping": "auto"}}},
     [r"early_stopping='auto'", r"task_select"]),
    ("n-iter-no-change-alone", {"model": "sklearn", "sources": ["calendar"], "params": {
        "estimator": "sklearn.ensemble.GradientBoostingClassifier", "estimator_params": {"n_iter_no_change": 5}}},
     [r"n_iter_no_change=5", r"task_select"]),
]


def _refusal(root, raw: dict, tmp_path: pathlib.Path) -> str:
    """The reason the spec is refused at load or at planning (the library's two steps before any fit)."""
    path = tmp_path / "spec.json"
    import json

    path.write_text(json.dumps(raw), encoding="utf-8", newline="\n")
    try:
        spec = experiments.load(path)
    except experiments.SpecRefused as error:
        return str(error)
    try:
        experiments.prepare(root, spec)
    except ValueError as error:
        return str(error)
    pytest.fail("the spec was neither refused at load nor at planning")


def _assert_names(message: str, patterns) -> None:
    for pattern in patterns:
        assert re.search(pattern, message, re.IGNORECASE), (pattern, message)


def _main(argv) -> int:
    try:
        return runner.main([str(a) for a in argv])
    except SystemExit as stop:
        return stop.code if isinstance(stop.code, int) else 1


# --- at load ------------------------------------------------------------------------------------


@pytest.mark.parametrize("case, raw, patterns", REFUSED, ids=[c[0] for c in REFUSED])
def test_a_spec_the_gate_refuses_is_refused_at_load_with_the_reason(case, raw, patterns):
    with pytest.raises(experiments.SpecRefused) as refused:
        experiments.load(copy.deepcopy(raw))
    _assert_names(str(refused.value), patterns)


@pytest.mark.parametrize("raw", [_raw(selection={**_root.SELECTION, "metric": "auroc_ovr_macro"}),
                                 _raw(report=("auroc", "auroc_ovr_macro"))], ids=["target", "tracked"])
def test_the_refusal_keeps_the_metric_registrys_message_whole(raw):
    """The refusal carries the registry's message whole, opening quote and all, never clipped to
    ``auroc_ovr_macro' does not apply...``."""
    from riseup.analysis.metrics import get_metric
    from riseup.experiments import gate

    with pytest.raises(ValueError) as registry:
        get_metric("auroc_ovr_macro", "binary")
    whole = str(registry.value)
    assert whole.startswith("'auroc_ovr_macro' does not apply to a binary task"), whole
    with pytest.raises(experiments.SpecRefused) as refused:
        experiments.load(copy.deepcopy(raw))
    assert whole in str(refused.value), str(refused.value)
    assert gate.message(KeyError(whole)) == whole and gate.message(ValueError(whole)) == whole


def test_a_model_not_declared_for_the_task_kind_is_refused_at_load(logreg_multiclass_only):
    raw = _raw(rungs={"linear": {"model": "logreg", "sources": ["calendar"]}})
    with pytest.raises(experiments.SpecRefused) as refused:
        experiments.load(raw)
    _assert_names(str(refused.value), [r"logreg", r"binary"])


@pytest.mark.parametrize("metric", ["accuracy", "balanced_accuracy"])
def test_an_argmax_metric_is_refused_as_the_target_of_a_multiclass_task(metric):
    """A multiclass target reads scores (``auroc_ovr_macro``, ``log_loss``), never the most probable class.
    The report names both argmax metrics, as accuracy is never reported without balanced accuracy."""
    report = ("auroc_ovr_macro", "accuracy", "balanced_accuracy")
    raw = _raw(task=MULTICLASS_TASK, selection={**_root.SELECTION, "metric": metric}, report=report)
    with pytest.raises(experiments.SpecRefused) as refused:
        experiments.load(raw)
    _assert_names(str(refused.value), [rf"\b{metric}\b", r"target|select"])
    for target in ("auroc_ovr_macro", "log_loss"):
        experiments.load(_raw(task=MULTICLASS_TASK, selection={**_root.SELECTION, "metric": target}, report=report))


@pytest.mark.parametrize("selection, report, policy", [
    ({**_root.SELECTION, "goal": "maximize"}, ("auroc",), None),
    ({**_root.SELECTION, "metric": "brier", "goal": "minimize"}, ("auroc", "brier"), None),
    ({**_root.SELECTION, "metric": "log_loss"}, ("auroc", "log_loss"), None),
    (_root.SELECTION, ("auroc", "recall", "f1"), FIXED),
], ids=["goal-agreeing-rising", "goal-agreeing-falling", "a-probability-target-on-probabilities",
        "threshold-metrics-tracked"])
def test_what_the_gate_lets_through(selection, report, policy):
    spec = experiments.load(_raw(selection=selection, report=report, policy=policy))
    assert spec.selection["metric"] == selection["metric"]
    if "goal" in selection:
        assert spec.selection.get("goal", spec.raw["selection"].get("goal")) == selection["goal"]


def test_a_spec_without_a_goal_records_none():
    """``goal`` enters the spec's identity only when written."""
    spec = experiments.load(_raw())
    assert "goal" not in spec.raw["selection"]


def test_a_score_model_may_be_ranked_by_a_score_metric():
    experiments.load(_raw(rungs={"svm": LINEAR_SVC}, report=("auroc",)))


def test_an_array_rung_may_search_and_a_search_may_stop():
    """A search on an array rung and a ``stop`` block are loaded, not refused as not built."""
    pytest.importorskip("torch")
    array = {"model": "mlp", "params": _root.MLP, "channels": ["steps", "hr_avg"],
             "search": {"method": "random", "seed": 0, "n_trials": 2,
                        "parameters": {"lr": {"distribution": "log_uniform_values", "min": 0.001, "max": 0.03}}}}
    stopping = {**HGB_RUNG, "search": {"method": "random", "seed": 0, "n_trials": 4,
                                       "stop": {"target": 0.9, "patience": 2, "min_delta": 0.0},
                                       "parameters": {"learning_rate": {"distribution": "log_uniform_values",
                                                                        "min": 0.01, "max": 0.3}}}}
    spec = experiments.load(_raw(rungs={"array": array, "stopping": stopping}))
    searches = {rung.base: rung.search for rung in spec.rungs}
    assert searches["array"]["method"] == "random"
    assert searches["stopping"]["stop"] == {"target": 0.9, "patience": 2, "min_delta": 0.0}


# --- scikit-learn's own validation -------------------------------------------------------------------


@pytest.mark.parametrize("case, rung, patterns", SKLEARN_REFUSED, ids=[c[0] for c in SKLEARN_REFUSED])
def test_the_generic_rungs_values_are_checked_by_scikit_learns_own_validation_before_any_fit(
        root, tmp_path, case, rung, patterns):
    message = _refusal(root, _raw(rungs={"svm": rung}, report=("auroc",)), tmp_path)
    _assert_names(message, patterns)
    assert not (pathlib.Path(root) / "runs").exists()


def test_a_valid_svc_search_with_alternatives_plans(root, tmp_path):
    rung = _svc_search({}, one_of=[
        {"estimator_params.kernel": {"value": "linear"}},
        {"estimator_params.kernel": {"value": "rbf"}, "estimator_params.gamma": {"values": [0.01, 0.1]}}])
    rung["search"]["parameters"] = {"estimator_params.C": {"values": [0.1, 1.0]}}
    import json

    path = tmp_path / "svc.json"
    path.write_text(json.dumps(_raw(rungs={"svm": rung}, report=("auroc",))), encoding="utf-8", newline="\n")
    plan = experiments.prepare(root, experiments.load(path))
    assert int(plan.jobs["n_trials"].max()) == 2 + 4


# --- in --dry-run ---------------------------------------------------------------------------------


def _dry_run(root, tmp_path, raw, capsys) -> tuple[int, str]:
    import json

    path = tmp_path / "dry.json"
    path.write_text(json.dumps(raw), encoding="utf-8", newline="\n")
    code = _main(["--data-root", root, "--experiment", path, "--dry-run"])
    out = capsys.readouterr()
    return code, out.out + out.err


DRY_RUN = [(case, raw, patterns) for case, raw, patterns in REFUSED] + [
    (f"sklearn-{case}", _raw(rungs={"svm": rung}, report=("auroc",)), patterns)
    for case, rung, patterns in SKLEARN_REFUSED] + [
    # The domain part's refusals, reaching the dry run with their reasons.
    ("a-name-the-model-does-not-take", _raw(rungs={"boost": {**HGB_RUNG, "search": {
        "method": "grid", "seed": 0, "parameters": {"depth": {"values": [2, 3]}}}}}), [r"depth"]),
    ("a-range-end-outside-the-domain", _raw(rungs={"boost": {**HGB_RUNG, "search": {
        "method": "random", "seed": 0, "n_trials": 3,
        "parameters": {"learning_rate": {"distribution": "uniform", "min": -0.1, "max": 0.3}}}}}), [r"learning_rate"]),
    ("a-target-without-n_trials", _raw(rungs={"boost": {**HGB_RUNG, "search": {
        "method": "grid", "seed": 0, "stop": {"target": 0.9},
        "parameters": {"max_leaf_nodes": {"values": [3, 7]}}}}}), [r"n_trials"]),
    ("w-and-b-run_cap", _raw(rungs={"boost": {**HGB_RUNG, "search": {
        "method": "random", "seed": 0, "run_cap": 3,
        "parameters": {"max_leaf_nodes": {"values": [3, 7]}}}}}), [r"run_cap", r"n_trials"]),
]


@pytest.mark.parametrize("case, raw, patterns", DRY_RUN, ids=[c[0] for c in DRY_RUN])
def test_every_refusal_reaches_the_dry_run_with_its_reason_and_writes_nothing(root, tmp_path, capsys, case, raw,
                                                                              patterns):
    code, message = _dry_run(root, tmp_path, copy.deepcopy(raw), capsys)
    assert code in (1, 2), (code, message[-2000:])
    _assert_names(message, patterns)
    assert not (pathlib.Path(root) / "runs").exists() and not (pathlib.Path(root) / "analysis").exists()


def test_a_model_not_declared_for_the_task_kind_is_refused_in_the_dry_run(root, tmp_path, capsys,
                                                                         logreg_multiclass_only):
    raw = _raw(rungs={"linear": {"model": "logreg", "sources": ["calendar"]}})
    code, message = _dry_run(root, tmp_path, raw, capsys)
    assert code in (1, 2), message[-2000:]
    _assert_names(message, [r"logreg", r"binary"])


def test_a_generic_rung_is_built_with_no_choice_left_inside_its_fit():
    """``early_stopping`` set off where the estimator takes it and it is not given; the regressor rung too."""
    from riseup.models.tabular import models as table_models

    hgb = table_models.sklearn_estimator(estimator="sklearn.ensemble.HistGradientBoostingClassifier")
    assert hgb.params["estimator_params"] == {"early_stopping": False}
    # Where early_stopping exists, n_iter_no_change watches the training loss: the optimiser's convergence test, which
    # compares no candidates, so it is allowed (by default too); the internal validation split is what is refused.
    sgd = table_models.sklearn_estimator(estimator="sklearn.linear_model.SGDClassifier",
                                         estimator_params={"loss": "log_loss", "n_iter_no_change": 3})
    assert sgd.params["estimator_params"] == {"loss": "log_loss", "n_iter_no_change": 3, "early_stopping": False}
    assert table_models.sklearn_estimator(estimator="sklearn.svm.SVC").params["estimator_params"] == {}
    with pytest.raises(ValueError, match="RidgeCV chooses a setting by its own cross-validation"):
        table_models.sklearn_regressor_estimator(estimator="sklearn.linear_model.RidgeCV")
    assert table_models.sklearn_estimator(estimator="sklearn.linear_model.SGDClassifier").params[
        "estimator_params"] == {"early_stopping": False}
    # A criterion computed on the fit data chooses too: LassoLarsIC's alpha by AIC or BIC is refused, with what to name
    with pytest.raises(ValueError, match=r"LassoLarsIC chooses its penalty \(alpha\) by AIC or BIC computed on the "
                                         r"data it is fitted on, and only task_select chooses: name "
                                         r"sklearn.linear_model.LassoLars, with a search over alpha"):
        table_models.sklearn_regressor_estimator(estimator="sklearn.linear_model.LassoLarsIC")
    # ... and so does the marginal likelihood (empirical Bayes): two classes with no off switch, ...
    for name in ("BayesianRidge", "ARDRegression"):
        with pytest.raises(ValueError, match=rf"{name} chooses .* by maximising the marginal likelihood of the data it "
                                             r"is fitted on, and only task_select chooses: name "
                                             r"sklearn.linear_model.Ridge, with a search over alpha"):
            table_models.sklearn_regressor_estimator(estimator=f"sklearn.linear_model.{name}")
    # ... and the Gaussian process regressor's kernel optimiser, unless optimizer=None keeps the default kernel fixed.
    estimator = "sklearn.gaussian_process.GaussianProcessRegressor"
    for refused in ({}, {"optimizer": "fmin_l_bfgs_b"}):
        with pytest.raises(ValueError, match=r"chooses its default kernel's hyperparameters .* give optimizer=None"):
            table_models.sklearn_regressor_estimator(estimator=estimator, estimator_params=refused)
    assert table_models.sklearn_regressor_estimator(estimator=estimator, estimator_params={"optimizer": None}).params[
        "estimator_params"] == {"optimizer": None}
    # ... and the classifier's, only when it is given a kernel (a spec file cannot give one; a mapping can).
    from sklearn.gaussian_process.kernels import RBF

    estimator = "sklearn.gaussian_process.GaussianProcessClassifier"
    with pytest.raises(ValueError, match=r"chooses the hyperparameters of the kernel it is given .* optimizer=None"):
        table_models.sklearn_estimator(estimator=estimator, estimator_params={"kernel": RBF()})
    assert table_models.sklearn_estimator(estimator=estimator, estimator_params={"kernel": RBF(), "optimizer": None})
    assert set(table_models.CHOICES_ON_FIT_DATA) == {"LassoLarsIC", "BayesianRidge", "ARDRegression",
                                                     "GaussianProcessRegressor", "GaussianProcessClassifier"}


def test_the_gaussian_process_classifier_has_nothing_to_choose_and_the_regressor_has():
    """Why the classifier is refused only when given a kernel: its default kernel's hyperparameters are fixed, so its
    optimiser moves nothing; the regressor's default kernel has two free ones. A scikit-learn that frees the
    classifier's would fail here, and the classifier would be refused with its defaults."""
    import numpy as np
    from sklearn.gaussian_process import GaussianProcessClassifier, GaussianProcessRegressor

    from riseup.models.tabular import models as table_models

    X = np.random.default_rng(0).normal(size=(30, 3))
    assert GaussianProcessClassifier().fit(X, (X[:, 0] > 0).astype(int)).kernel_.n_dims == 0
    assert GaussianProcessRegressor().fit(X, X[:, 0]).kernel_.n_dims == 2
    assert table_models.sklearn_estimator(estimator="sklearn.gaussian_process.GaussianProcessClassifier")
    with pytest.raises(ValueError, match="early_stopping=True"):
        table_models.sklearn_regressor_estimator(estimator="sklearn.neural_network.MLPRegressor",
                                                 estimator_params={"early_stopping": True})
