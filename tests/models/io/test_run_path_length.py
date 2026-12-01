"""How long the paths an experiment writes are: ``runs.longest_round_path`` over ``experiment.round_shapes``.

On a Windows with long paths off a file whose path is over 259 characters cannot be saved, and a round's path holds
the label file's name and the model's key, which the user chooses. The experiment runner refuses on this length
before it writes anything (``tests/run/test_long_path_refusal.py``), so it must be exact: never shorter than a path
the experiment writes (a run would die half-way), and no longer (an ordinary root would be refused for nothing).

The measured tests run real experiments on the kept-models fixture root and walk every round they wrote: each round
is one the plan's shapes list, each file fits the room its shape gives it, and the deepest file written is exactly
the length computed, once the process id in a temporary or event file's name is counted at its widest.
"""

from __future__ import annotations

import os
import pathlib
import re
import shutil

import pytest

from riseup.models import experiment as ex
from riseup.models import registry
from riseup.models.io import artifacts, runs
from riseup.preprocessing.io import paths
from tests.models import _kept_root as kr

RISEUP = pathlib.Path(registry.__file__).resolve().parents[1]
S = runs.RoundShape


def _nested(model: str, n_outer: int, *, curve: bool = False, first: str = "select") -> list[runs.RoundShape]:
    """``nested_cv``'s rounds of one model: its first fits and refits per outer round, and its final round."""
    kept = artifacts.kept_format(model)
    return ([S(model, first, k, kept, curve) for k in range(n_outer)]
            + [S(model, "refit", k, kept, curve) for k in range(n_outer)]
            + [S(model, "final", runs.FINAL, kept, curve)])


def _below(root, **kwargs) -> int:
    return len(runs.longest_round_path(root, **kwargs)) - len(str(root))


# --- the computation --------------------------------------------------------------------------------------------------


def test_a_nested_cv_study_and_a_clustering_of_its_label_file(tmp_path):
    """A label file with a 15-character name (``symptom_ratings``; ``dummy_prior`` and ``logreg``, nested
    cross-validation) and a clustering of the same label file, whose task label adds ``.clustering``."""
    holdout = _nested("dummy_prior", 2) + _nested("logreg", 2)
    assert _below(tmp_path, labelling="symptom_ratings", question="prediction", rounds=holdout) == 190
    inner_cv = _nested("dummy_prior", 5, first="inner") + _nested("logreg", 5, first="inner")
    assert _below(tmp_path, labelling="symptom_ratings", question="prediction", rounds=inner_cv) == 189
    describe = [S("kmeans", "describe", None, "skops", False)]
    assert _below(tmp_path, labelling="symptom_ratings", question=runs.CLUSTERING_LABEL, rounds=describe) == 188


def test_each_name_the_user_chooses_lengthens_the_path_by_its_own_length(tmp_path):
    def length(labelling, model, n_outer=1):
        return _below(tmp_path, labelling=labelling, question="prediction", rounds=_nested(model, n_outer))

    base = length("a", "logreg")
    assert length("a" * 31, "logreg") == base + 30
    assert length("a", "random_forest_regressor") == base + len("random_forest_regressor") - len("logreg")
    assert length("a", "logreg", n_outer=12) == base + 1  # o11
    # A name's characters outside [A-Za-z0-9._-] become one "_" each run of them, as the tree's label does.
    assert length("a b", "logreg") == base + 2


def test_only_what_a_round_writes_is_counted(tmp_path):
    """TensorBoard's event file for a model that reports a curve only; selection predictions for the roles that
    hold them; a stream round's score parts and no predictions."""
    def length(*shapes):
        return _below(tmp_path, labelling="mood", question="prediction", rounds=shapes)

    select = paths.longest_temporary_name(runs.SELECT_PREDICTIONS_NAME)
    plain = length(S("hgb", "select", 0, "skops", False))
    curve = length(S("hgb", "select", 0, "skops", True))
    event = runs.event_file_name(seconds=10**10 - 1, pid=10**paths.PID_DIGITS_MAX - 1, token="f" * 8)
    assert curve - plain == len(runs.TENSORBOARD_DIRNAME) + 1 + len(event) - len(select) == 18
    describe = length(S("hgb", "describe", None, "skops", False))
    assert describe == plain - len("o0-select") + len("describe") - len(select) + len(
        paths.longest_temporary_name(runs.PREDICTIONS_NAME))
    stream = length(S("median_forecaster", "stream", 0, "none", False))
    part = len("feature_scores") + 1 + len(paths.longest_temporary_name("part-00000.parquet"))
    assert stream == plain - len("select") + len("stream") - len("hgb") + len("median_forecaster") - len(select) + part


def test_no_round_is_refused():
    with pytest.raises(ValueError, match="rounds it writes"):
        runs.longest_round_path("root", labelling="a", question=None, rounds=[])


def test_the_event_file_name_is_tensorboards_pattern_with_the_neutral_host():
    name = runs.event_file_name(seconds=1_763_500_000, pid=23804, token="9f2c41ab")
    assert name == "events.out.tfevents.1763500000.riseup.23804.9f2c41ab"


# --- the declarations it reads ----------------------------------------------------------------------------------------


def test_every_model_that_reports_a_curve_declares_it():
    """A fit reports a curve in three places: a boosting table model after its fit (``tabular.models``), a supervised
    network each epoch (``supervised.base``) and pre-training (``train.engine``, a flat run). The table models'
    list is read from the declaration, and every network declares it."""
    reporters = sorted(path.relative_to(RISEUP).as_posix() for path in (RISEUP / "models").rglob("*.py")
                       if "context.report(" in path.read_text(encoding="utf-8"))
    assert reporters == ["models/supervised/base.py", "models/tabular/models.py", "models/train/engine.py"]
    from riseup.models.tabular import models as table_models

    declared = {key for key in registry.MODELS.keys()
                if (spec := registry.MODELS.get(key).spec) is not None and spec.reports_curve}
    networks = {key for key in registry.MODELS.keys()
                if registry.MODELS.get(key).builder.startswith("riseup.models.supervised.models:")}
    assert networks and set(table_models.BOOSTING) | networks == declared
    assert set(table_models.BOOSTING) == {"hgb", "hgb_regressor", "xgboost", "xgboost_regressor"}


def test_a_boosting_model_reports_a_curve_only_with_early_stopping():
    pytest.importorskip("sklearn")
    from riseup.models.tabular import models as table_models

    assert registry.MODELS.build("hgb", early_stopping=True).reports_curve
    assert not registry.MODELS.build("hgb").reports_curve
    assert not registry.MODELS.build("logreg").reports_curve
    assert table_models.curve_switch("hgb") == "early_stopping"
    assert table_models.curve_switch("logreg") is None


def test_the_kept_format_of_a_key_is_the_one_its_model_is_saved_in():
    """``artifacts.kept_format`` (from the key) against ``artifacts.model_format`` (from the built model), for every
    table model; a network keeps safetensors and a per-person detector nothing."""
    pytest.importorskip("sklearn")
    extra = {"sklearn": {"estimator": "sklearn.linear_model.LogisticRegression"},
             "sklearn_regressor": {"estimator": "sklearn.linear_model.Ridge"},
             **{key: {"n_clusters": 2} for key in registry.MODELS.keys()
                if "n_clusters" in registry.MODELS.get(key).params}}
    checked = 0
    for key in registry.MODELS.keys():
        spec = registry.MODELS.get(key).spec
        if spec is None or not spec.task_kinds:
            continue
        if spec.input_kind == "table":
            model = registry.MODELS.build(key, **extra.get(key, {}))
            assert artifacts.kept_format(key) == artifacts.model_format(model), key
            checked += 1
        elif spec.input_kind == "stream":
            assert artifacts.kept_format(key) == artifacts.WEIGHTLESS, key
        else:
            assert artifacts.kept_format(key) == "safetensors", key
    assert checked > 10


# --- measured on real rounds ------------------------------------------------------------------------------------------

ROUND = re.compile(rf"round-(?:o(?P<outer>\d+)-)?(?P<role>{'|'.join(runs.ROLES)})-[0-9a-f]{{16}}")
LEARNER = re.compile(r"learner-(?P<model>.+)-[0-9a-f]{16}")
PRIOR = {"model": "dummy_prior", "sources": []}
LINEAR = {"model": "logreg", "sources": [kr.FEATURES]}
STOPPING = {"model": "hgb", "params": kr.HGB_STOPPING, "sources": [kr.FEATURES]}
FIXED = {"model": "hgb", "params": kr.HGB, "sources": [kr.FEATURES]}
CLUSTERING_TASK = {**{k: v for k, v in kr.TASK.items() if k != "target_rule"}, "task": "trait_unsupervised"}


@pytest.fixture(scope="module")
def base_root(tmp_path_factory) -> pathlib.Path:
    pytest.importorskip("sklearn")
    root = kr.write_root(tmp_path_factory.mktemp("path_length") / "root")
    kr.build_features(root)
    return root


def _measured(base_root: pathlib.Path, where: pathlib.Path, protocol: str, inner: str | None = None, *,
              rungs: dict, **fields) -> tuple[int, int]:
    """Run the experiment on a copy of the root; return the length computed and the deepest file written, both
    below the root, with a temporary name counted at its widest and an event file's process id too."""
    import json
    import warnings

    from riseup import experiments

    root = shutil.copytree(base_root, where / "root")
    path = kr.spec(where / "specs", protocol, inner, rungs=rungs, **fields)
    if protocol == "descriptive":  # it chooses nothing, so its spec names no selection
        body = json.loads(path.read_text(encoding="utf-8"))
        body.pop("selection")
        path.write_text(json.dumps(body), encoding="utf-8", newline="\n")
    spec = experiments.load(str(path))
    plan = experiments.prepare(root, spec)
    shapes = ex.round_shapes(plan)
    longest = runs.longest_round_path(root, labelling=spec.task.labelling, question=spec.task.question, rounds=shapes)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        experiments.run(root, str(path), progress=False, device="cpu")
    pid_slack = paths.PID_DIGITS_MAX - len(str(os.getpid()))
    deepest = 0
    rounds = sorted(p for p in (root / "runs").glob("task-*/learner-*/setting-*/round-*") if p.is_dir())
    assert rounds
    for round_dir in rounds:
        name = ROUND.fullmatch(round_dir.name)
        model = LEARNER.fullmatch(round_dir.parent.parent.name)["model"]
        outer = None if name["outer"] is None else int(name["outer"])
        own = [s for s in shapes if s.model == model and s.role == name["role"]
               and (None if s.outer in (None, runs.FINAL) else int(s.outer)) == outer]
        assert own, f"{round_dir.relative_to(root)}: a round the plan's shapes do not list"
        room = max(len(str(paths.join(round_dir, *parts))) for s in own
                   for parts in runs.round_files(s.role, kept_format=s.kept_format, curve=s.curve))
        for file in (f for f in round_dir.rglob("*") if f.is_file()):
            written = len(str(file)) + (pid_slack if file.parent.name == runs.TENSORBOARD_DIRNAME
                                        else paths.TEMPORARY_NAME_EXTRA)
            assert written <= room, f"{file.relative_to(root)} is longer than its round's room"
            deepest = max(deepest, written)
    return len(longest) - len(str(root)), deepest - len(str(root))


def test_nested_cross_validation_with_a_curve_is_exact(base_root, tmp_path):
    computed, written = _measured(base_root, tmp_path, "nested_cv", "holdout",
                                  rungs={"prior": PRIOR, "linear": LINEAR, "stopping": STOPPING, "fixed": FIXED})
    assert computed == written


def test_nested_cross_validation_with_inner_cv_is_exact(base_root, tmp_path):
    computed, written = _measured(base_root, tmp_path, "nested_cv", "cv", rungs={"prior": PRIOR, "linear": LINEAR})
    assert computed == written


def test_a_single_split_with_its_refit_is_exact(base_root, tmp_path):
    computed, written = _measured(base_root, tmp_path, "single_split", rungs={"prior": PRIOR, "fixed": FIXED},
                                  refit=True)
    assert computed == written


def test_a_descriptive_clustering_is_exact(base_root, tmp_path):
    computed, written = _measured(base_root, tmp_path, "descriptive",
                                  rungs={"kmeans": {"model": "kmeans", "sources": [kr.FEATURES],
                                                    "params": {"n_clusters": 2}}},
                                  task=CLUSTERING_TASK, weighting="none",
                                  level_aggregation={"units": "key_value", "blocks": "mean"},
                                  metrics=("ami", "silhouette"))
    assert computed == written
