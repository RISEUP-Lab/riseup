"""Whether a metric scores a model on its selection data, and the two refusals at planning built on it.

``models.registry.selection_unscored`` is the one definition (``experiments.gate.selection_unscored`` looks up the
metric's facts for it); two reasons a metric scores no model:

- ``output_kind``: a configuration mismatch (a probability metric on a model giving uncalibrated scores), refused at
  planning (``gate.OUTPUT_KIND_REFUSAL``);
- ``not_reported``: a model-reported criterion the model does not report (the silhouette, which the floor never
  reports): **not** refused; the model is fitted and scored, and does not compete. Held here to what every
  clustering model's fit actually reports (``ClusterModel.report_selection``).

And a selection metric that scores none of the competing models is refused at planning
(``gate.NO_COMPETING_SCORED``): every round would choose nothing.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import pytest

from riseup import experiments
from riseup.experiments import gate
from riseup.models import registry, schema
from riseup.models.tabular import models as table_models
from tests.experiments import _unscorable as u
from tests.models import _kept_root as kr

_CLUSTERING = [k for k in registry.rung_keys(schema.CLUSTERING) if k not in registry.FIT_ONLY_MODELS]


@pytest.mark.parametrize("model", _CLUSTERING)
def test_a_criterion_is_reported_exactly_where_the_fitted_model_reports_it(model):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(np.vstack([rng.normal(0, 1, (20, 3)), rng.normal(4, 1, (20, 3))]), columns=["a", "b", "c"])
    fitted = registry.MODELS.build(model, n_clusters=2)
    fitted.fit(X, seed=0, round_key="round")  # the floor draws by its round
    reported = fitted.report_selection(X)
    for criterion in table_models.LABEL_FREE_CRITERIA:
        why = gate.selection_unscored(model, criterion, task_kind=schema.CLUSTERING)
        assert (why is None) == (reported.get(criterion) is not None), (model, criterion, reported)
        assert why in (None, registry.UNSCORED_NOT_REPORTED)


def test_the_two_reasons():
    def why(model, metric, kind=schema.CLUSTERING, output=None):
        return gate.selection_unscored(model, metric, task_kind=kind, output_kind=output)

    assert why("kmeans", "silhouette") is None and why("dummy_cluster", "ami") is None
    assert why("dummy_cluster", "silhouette") == registry.UNSCORED_NOT_REPORTED
    assert why("kmeans", "log_likelihood") == registry.UNSCORED_NOT_REPORTED
    assert why("gaussian_mixture", "log_likelihood") is None
    assert why("kmeans", "cluster_auroc") is None
    assert why("ward", "cluster_auroc") == registry.UNSCORED_OUTPUT_KIND  # Ward assigns only
    assert why("logreg", "auroc", "binary", "probability") is None
    assert why("dummy_prior", "auroc", "binary", "probability") is None
    assert why("sklearn", "brier", "binary", "score") == registry.UNSCORED_OUTPUT_KIND
    assert why("sklearn", "auroc", "binary", "score") is None
    with pytest.raises(ValueError, match="output kind"):
        why("logreg", "auroc", "binary")


def _clustering_spec(directory: pathlib.Path, rungs: dict, metric: str = "silhouette") -> pathlib.Path:
    path = u.spec(directory, protocol="single_split", rungs=rungs)
    body = json.loads(path.read_text(encoding="utf-8"))
    body["selection"]["metric"] = metric
    path.write_text(json.dumps(body), encoding="utf-8", newline="\n")
    return path


def test_a_floor_unscored_by_the_selection_metric_is_not_refused_beside_a_model_it_scores(tmp_path):
    rungs = {k: v for k, v in u.RUNGS.items() if k != "gmm"}
    experiments.load(_clustering_spec(tmp_path, rungs))


def test_a_selection_metric_scoring_no_competing_model_is_refused_at_planning(tmp_path):
    rungs = {"floor": u.RUNGS["floor"], "km": {**u.RUNGS["kmeans"], "params": {"n_clusters": 2}}}
    rungs["km"].pop("search")
    with pytest.raises(experiments.SpecRefused) as refused:
        experiments.load(_clustering_spec(tmp_path, {"floor": u.RUNGS["floor"]}))
    assert str(refused.value) == gate.NO_COMPETING_SCORED.format(
        metric="silhouette", reasons="'floor' ('dummy_cluster') reports no 'silhouette'")
    # log_likelihood is the Gaussian mixture's alone: a choice among k-means and the floor by it scores neither.
    with pytest.raises(experiments.SpecRefused) as refused:
        experiments.load(_clustering_spec(tmp_path, rungs, metric="log_likelihood"))
    assert str(refused.value) == gate.NO_COMPETING_SCORED.format(
        metric="log_likelihood",
        reasons="'floor' ('dummy_cluster') reports no 'log_likelihood'; 'km' ('kmeans') reports no 'log_likelihood'")


def test_a_metric_the_model_output_cannot_take_is_refused_at_planning_in_words(tmp_path):
    rungs = {"svc": {"model": "sklearn", "params": {"estimator": "sklearn.svm.SVC"}, "sources": [kr.FEATURES]}}
    task = {**kr.TASK}
    path = kr.spec(tmp_path, rungs=rungs, task=task, metrics=("auroc", "brier"))
    with pytest.raises(experiments.SpecRefused) as refused:
        experiments.load(path)
    assert str(refused.value) == gate.OUTPUT_KIND_REFUSAL.format(
        rung="svc", model="sklearn", output="score", role="a tracked metric", metric="brier", family="calibration",
        admitted=sorted(schema.metrics_apply_to("score")))


def test_a_rung_searched_by_a_criterion_its_model_never_reports_is_refused_at_planning(tmp_path):
    """Its settings could never be told apart, so it could never have a model: a configuration, refused; with one
    fixed setting the same model is fitted and scored, and only does not compete (not refused)."""
    search = {"method": "grid", "seed": 0, "parameters": {"n_clusters": {"values": [2, 3]}}}
    # log_likelihood is the Gaussian mixture's alone: k-means searched by it could never rank its settings.
    searched = {"model": "kmeans", "sources": [kr.FEATURES], "params": {}, "search": search}
    mixture = {"model": "gaussian_mixture", "sources": [kr.FEATURES], "params": {"n_clusters": 2}}
    with pytest.raises(experiments.SpecRefused) as refused:
        experiments.load(_clustering_spec(tmp_path / "target", {"km": searched, "gmm": mixture},
                                          metric="log_likelihood"))
    assert str(refused.value) == gate.UNREPORTED_SEARCH_TARGET.format(rung="km", model="kmeans",
                                                                      metric="log_likelihood")
    # One fixed setting: fitted, scored, not competing.
    fixed = {"km": {"model": "kmeans", "sources": [kr.FEATURES], "params": {"n_clusters": 2}}, "gmm": mixture}
    experiments.load(_clustering_spec(tmp_path / "fixed", fixed, metric="log_likelihood"))


def test_a_chance_floor_is_never_searched_and_its_one_setting_is_fitted(tmp_path):
    """A floor reads no input, so its settings differ only in their random draw: a search would keep the luckiest
    draw on the selection data, and is refused when the spec is read, whatever the criterion; with one setting it
    loads, and is fitted and scored beside the models it is the floor of."""
    search = {"method": "grid", "seed": 0, "parameters": {"n_clusters": {"values": [2, 3]}}}
    kmeans = {"model": "kmeans", "sources": [kr.FEATURES], "params": {"n_clusters": 2}}
    for own in (None, {"metric": "silhouette"}):
        floor = {"model": "dummy_cluster", "params": {}, "search": search, **({"selection": own} if own else {})}
        with pytest.raises(experiments.SpecRefused, match="'dummy_cluster' is a chance floor") as refused:
            experiments.load(_clustering_spec(tmp_path / f"floor-{own is None}", {"floor": floor, "km": kmeans},
                                              metric="ami"))
        assert registry.search_refusal("dummy_cluster") in str(refused.value)
    fixed = {"floor": {"model": "dummy_cluster", "params": {"n_clusters": 2}, "selection": {"metric": "silhouette"}},
             "km": kmeans}
    experiments.load(_clustering_spec(tmp_path / "fixed", fixed, metric="ami"))
