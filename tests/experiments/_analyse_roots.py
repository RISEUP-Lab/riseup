"""Roots with finished experiments for the Results tab's two later panes.

Both are the kept-models fixture root (``tests/models/_kept_root``: 36 invented people in three
parts, a third ``unwell`` and walking less, a steps feature store), with:

- :func:`clustering_root`: a second label file ``sex`` (each person's sex over their spans, as
  ``riseup.run.labels`` places it) and four clustering experiments over the task's labelling
  ``mood``: ``single_split`` reading ``groupings: ["sex"]``, ``nested_cv`` (inner holdout),
  ``descriptive`` (a floor, k-means and Ward), and one with **no labelling** (``validated: false``)
  reading ``mood`` as a grouping;
- :func:`supervised_root`: a ``single_split`` experiment with a tree, a linear model and the floor,
  each keeping its model, for explanations;
- :func:`nested_supervised_root`: a ``nested_cv`` experiment (inner holdout) with the floor and two
  linear models, one keeping only its kept model (the default, as a spec the dashboard writes) and one
  keeping every round's trained models too (``keep_weights: "all"``), for explanations under nested
  cross-validation;
- :func:`applied_root`: the supervised root's kept models applied to it again by an ``apply``
  experiment: ``own``, the ``single_split`` experiment's tree (scored on that experiment's
  evaluation set only), and ``final``, a ``nested_cv`` experiment's kept logistic regression
  (scored on nobody: it was fitted on everyone);
- :func:`readout_root`: heart rate never recorded for the people of :data:`NO_HR`, and a
  ``single_split`` experiment with the floor, a logistic regression on the steps features and a
  **readout** of the weight-free fake embedder (``tests/models/foundation/_fake``, registered by the
  caller) over steps and heart rate, with its permutation control of two draws, its embedding set
  computed first: the fake gives the windows of :data:`NO_HR` no vector, so the readout scores none
  of them.

And one root of another shape, for what must hold on every cohort:

- :func:`aou_root`: the synthetic All of Us root (``tests/dashboard/model_root``: no recording
  sessions, ten weeks of hourly records a person, some people with no heart-rate sensor), a label
  file cut from its score in two bands, a split, and a ``single_split`` classification with the
  floor and a logistic regression, each keeping its model; ``readout=True`` adds the fake
  embedder's readout over steps and heart rate, which gives the people with no sensor no score.

Everything is invented; nothing names a real grouping.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib

import pandas as pd

from tests._requires import require_aou
from tests.models import _kept_root as kr
from tests.models.foundation import _fake

#: The embedding set a readout root's readout reads: the weight-free fake embedder (``tests.models.foundation._fake``,
#: registered by the caller), steps and heart rate as recorded.
READOUT_SET = {"embedder": _fake.KEY, "params": {"pooling": "summary"}, "channels": ["steps", "hr_avg"],
               "transforms": {"steps": "raw", "hr_avg": "raw"}}
#: :func:`readout_root`'s people whose heart rate is never recorded, so the fake gives their windows no vector: two on
#: task_evaluate, one on task_select, one on task_fit (``kr.part_of``, ``kr.SUBSET_OF_PART``).
NO_HR = ("kp000", "kp001", "kp002", "kp004")

#: The clustering task over ``mood`` (``trait_unsupervised``): the supervised fixture task without its target rule.
CLUSTER_TASK = {**{k: v for k, v in kr.TASK.items() if k != "target_rule"}, "task": "trait_unsupervised"}
#: A clustering task with no labelling: read by its label-free criteria and its groupings only.
UNLABELLED_TASK = {"task": "trait_unsupervised", "labelling": None, "split": kr.SPLIT, "unit": dict(kr.TASK["unit"])}

KMEANS = {"model": "kmeans", "sources": [kr.FEATURES], "params": {"n_clusters": 2}}
GMM = {"model": "gaussian_mixture", "sources": [kr.FEATURES], "params": {"n_clusters": 2, "covariance_type": "diag"}}
DUMMY = {"model": "dummy_cluster", "params": {"n_clusters": 2}}
WARD = {"model": "ward", "sources": [kr.FEATURES], "params": {"n_clusters": 2}}

#: The supervised rungs whose kept models are explained: a tree, a linear model, the floor.
SUPERVISED = {
    "hgb": {"model": "hgb", "params": kr.HGB, "sources": [kr.FEATURES]},
    "logreg": {"model": "logreg", "sources": [kr.FEATURES]},
    "prior": {"model": "dummy_prior", "sources": []},
}


def _clustering_spec(directory: pathlib.Path, name: str, rungs: dict, *, task: dict = CLUSTER_TASK,
                     protocol: str = "single_split", metrics=("ami", "ari", "silhouette"),
                     selection: dict | None = None, **fields) -> pathlib.Path:
    directory.mkdir(parents=True, exist_ok=True)
    body = {"task": dict(task), "protocol": protocol, "weighting": "none",
            "level_aggregation": {"units": "key_value", "blocks": "mean"}, "rungs": rungs,
            "metrics": {"report": list(metrics), "threshold_policy": None},
            "bootstrap": {"n": 20, "seed": 0}, "seed": 0, **fields}
    if protocol != "descriptive":
        body["selection"] = selection or {"metric": "ami", "level": "participant"}
    path = directory / f"{name}.json"
    path.write_text(json.dumps(body), encoding="utf-8", newline="\n")
    return path


def write_sex_labels(root: pathlib.Path, name: str = "sex") -> None:
    """A second state label file: each person's sex over the spans their ``mood`` rows cover."""
    rows = pd.read_parquet(root / "labels" / f"{kr.LABELLING}.parquet")
    sex = pd.read_parquet(root / "participants.parquet").set_index("participant_id")["sex"]
    rows["label_state"] = pd.array([sex.loc[p] for p in rows["participant_id"]], dtype="string")
    rows.to_parquet(root / "labels" / f"{name}.parquet", index=False)


def write_value_labels(root: pathlib.Path, name: str) -> None:
    """A session-mode **value** label file: each person's age on each of their recording sessions (a number, so
    no grouping until it is cut into bands)."""
    coverage = pd.read_parquet(next((root / "wearables").rglob("coverage_*.parquet")))
    sessions = coverage[["participant_id", "session_id"]].drop_duplicates().reset_index(drop=True)
    age = pd.read_parquet(root / "participants.parquet").set_index("participant_id")["age"]
    sessions["label_value"] = [float(age.loc[p]) for p in sessions["participant_id"]]
    sessions.astype({"participant_id": "string", "session_id": "string", "label_value": "float64"}).to_parquet(
        root / "labels" / f"{name}.parquet", index=False)


@dataclasses.dataclass(frozen=True)
class ClusteringRoot:
    root: pathlib.Path
    single: str
    nested: str
    descriptive: str
    unlabelled: str


def clustering_root(base: pathlib.Path) -> ClusteringRoot:
    """The clustering root (module docstring); about half a minute."""
    from riseup import experiments

    root = kr.write_root(base / "root")
    kr.build_features(root)
    write_sex_labels(root)
    specs = base / "specs"

    def run(path: pathlib.Path) -> str:
        return experiments.run(root, path, progress=False).scored["analysis_id"]

    single = run(_clustering_spec(specs, "single", {"kmeans": KMEANS, "gmm": GMM}, groupings=["sex"]))
    nested = run(_clustering_spec(specs, "nested", {"kmeans": KMEANS}, protocol="nested_cv", inner="holdout"))
    descriptive = run(_clustering_spec(specs, "describe", {"dummy": DUMMY, "kmeans2": KMEANS, "ward": WARD},
                                       protocol="descriptive", groupings=["sex"]))
    unlabelled = run(_clustering_spec(specs, "unlabelled", {"kmeans": KMEANS}, task=UNLABELLED_TASK,
                                      metrics=("silhouette", "davies_bouldin"),
                                      selection={"metric": "silhouette", "level": "participant"},
                                      groupings=[kr.LABELLING]))
    return ClusteringRoot(root, single, nested, descriptive, unlabelled)


def supervised_root(base: pathlib.Path) -> tuple[pathlib.Path, str]:
    """The supervised root (module docstring) and its experiment's id; a few seconds."""
    from riseup import experiments

    root = kr.write_root(base / "root")
    kr.build_features(root)
    path = kr.spec(base / "specs", rungs=SUPERVISED, name="supervised.json")
    return root, experiments.run(root, path, progress=False).scored["analysis_id"]


#: :func:`nested_supervised_root`'s models: the floor, a logistic regression keeping its kept model only, and one
#: keeping every round's trained models too.
NESTED_SUPERVISED = {
    "logreg": {"model": "logreg", "sources": [kr.FEATURES]},
    "logreg_kept": {"model": "logreg", "params": {"C": 0.5}, "sources": [kr.FEATURES], "keep_weights": "all"},
    "prior": {"model": "dummy_prior", "sources": []},
}


def nested_supervised_root(base: pathlib.Path) -> tuple[pathlib.Path, str]:
    """The nested supervised root (module docstring) and its experiment's id; some seconds."""
    from riseup import experiments

    root = kr.write_root(base / "root")
    kr.build_features(root)
    path = kr.spec(base / "specs", "nested_cv", "holdout", rungs=NESTED_SUPERVISED, name="nested.json")
    return root, experiments.run(root, path, progress=False).scored["analysis_id"]


def applied_root(base: pathlib.Path) -> tuple[pathlib.Path, str]:
    """The applied root (module docstring) and its ``apply`` experiment's id; some seconds."""
    from riseup import experiments

    root, single_id = supervised_root(base)
    nested = kr.spec(base / "specs", "nested_cv", "holdout", rungs={"logreg_n": SUPERVISED["logreg"]},
                     name="nested_kept.json")
    nested_id = experiments.run(root, nested, progress=False).scored["analysis_id"]
    path = kr.apply_spec(base / "specs", kept={"own": f"{single_id}/hgb", "final": f"{nested_id}/logreg_n"})
    return root, experiments.run(root, path, progress=False).scored["analysis_id"]


def _compute_sets(root: pathlib.Path, path: pathlib.Path) -> None:
    """Compute every embedding set of the experiment at ``path`` (``riseup.run.embed``'s resolution and cache)."""
    from riseup.models import experiment as ex
    from riseup.models.foundation import cache

    for runs_of_set in ex.embedding_plans(root, ex.load_experiment(path)).values():
        for planned in runs_of_set.values():  # one run, or one per job for a set fitted on people
            assert cache.compute(planned, batch_size=16, progress=False)["status"] == "complete"


def readout_root(base: pathlib.Path) -> tuple[pathlib.Path, str]:
    """The readout root (module docstring) and its experiment's id; a few seconds. The fake embedder must be
    registered (``tests.models.foundation._fake.register``) while it is built and read."""
    import pytest

    from riseup import experiments
    from riseup.experiments import compose
    from tests.models import _episodic

    drawn = _episodic._epochs

    def without_heart_rate(pid, sessions, rng):
        frame = drawn(pid, sessions, rng)
        return frame.assign(hr_avg=float("nan")) if pid in NO_HR else frame

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_episodic, "_epochs", without_heart_rate)
        root = kr.write_root(base / "root")
    kr.build_features(root)
    rungs = {"prior": {"model": "dummy_prior", "sources": []},
             "steps_logreg": {"model": "logreg", "params": {"C": 1.0}, "sources": [kr.FEATURES]},
             "probe": compose.readout_body("classes", "fake"),
             "probe_permuted": compose.control_body(compose.readout_body("classes", "fake"), n_draws=2)}
    path = kr.spec(base / "specs", rungs=rungs, name="readout.json", embedding_sets={"fake": dict(READOUT_SET)})
    _compute_sets(root, path)
    return root, experiments.run(root, path, progress=False).scored["analysis_id"]


#: :func:`aou_root`'s split, and its classification: the score's two bands, per person, on week-long hourly windows.
AOU_SPLIT = "c3_v1"
AOU_TASK = {
    "task": "trait_supervised", "labelling": "punkte_bands", "level": "participant",
    "classes": {"low": ["niedrig"], "high": ["hoch"]}, "positive_class": "high",
    "target_rule": "whole_unit_in_one_state",
    "unit": {"epoch_length_s": 3600, "length": 7, "step_size": 7, "max_gap_days": 1},
    "split": AOU_SPLIT, "representative": "all",
}


def aou_root(base: pathlib.Path, *, readout: bool = False) -> tuple[pathlib.Path, str]:
    """The synthetic All of Us root (module docstring) and its experiment's id; about a minute. With ``readout``, the
    fake embedder must be registered while it is built and read, as for :func:`readout_root`. Skips where the All
    of Us pathway is not installed."""
    require_aou()
    from riseup import experiments
    from riseup.experiments import compose
    from riseup.run import labels as labels_runner
    from riseup.run import split as split_runner
    from riseup.viz.views import model as model_view
    from tests.dashboard.model_root import FEATURE_SET, build_model_root
    from tests.models import _episodic

    root = build_model_root(base)
    assert labels_runner.main(model_view.labels_argv(root, labelling="punkte_bands", column="punkte", mode="span",
                                                     bands="niedrig=:10,hoch=20:")) == 0
    assert split_runner.main(model_view.split_argv(root, name=AOU_SPLIT, n_folds=3,
                                                   stratify_labelling="punkte_bands")) == 0
    rungs = {"prior": {"model": "dummy_prior", "sources": []},
             "logreg": {"model": "logreg", "sources": [f"features:{FEATURE_SET}[descriptive]"]}}
    fields = {}
    if readout:
        rungs["probe"] = compose.readout_body("classes", "fake")
        fields["embedding_sets"] = {"fake": dict(READOUT_SET)}
    (base / "specs").mkdir()
    path = _episodic.experiment_spec(base / "specs", rungs=rungs, protocol="single_split", task=AOU_TASK,
                                     metrics=("auroc", "brier"), name="punkte.json", **fields)
    if readout:
        _compute_sets(root, path)
    return root, experiments.run(root, path, progress=False).scored["analysis_id"]
