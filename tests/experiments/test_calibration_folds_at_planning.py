"""A ``CalibratedClassifierCV`` rung whose folds cannot divide a fit's people is refused when the experiment is planned.

Its folds are grouped by person (``tabular.models.grouped_calibration_folds``), and a fit refuses rows they cannot
divide. Met there, the refusal came after the rungs listed before it were trained and saved. The same function is now
run when the experiment is planned (``models.experiment.check_calibration_folds``, asked by
``experiments.pipeline.check_before_fitting``), over the rows of every fit the rung may make. The root has 36 people,
a third of them ``unwell``, dealt over three parts: a part holds 4 ``unwell`` people, so 5 folds of one part leave a
fold without one, and 2 to 4 folds divide every fit. On the episodic root (``tests.models._episodic``) a person holds
rows of two classes. A rung reading an embedding set, or whose search draws its ``cv`` or its estimator, is left to
its fit.
"""

from __future__ import annotations

import collections
import pathlib
import re

import numpy as np
import pytest

from riseup import experiments
from riseup.experiments import pipeline
from riseup.models import experiment as ex
from riseup.models.tabular import models as table_models
from tests.models import _episodic
from tests.models import _kept_root as kr
from tests.models.foundation import _fake

CALIBRATED = "sklearn.calibration.CalibratedClassifierCV"
HGB = {"model": "hgb", "params": kr.HGB, "sources": [kr.FEATURES]}
SELECTION = {"metric": "brier", "level": "person"}
PROTOCOLS = [("single_split", None), ("nested_cv", "holdout"), ("nested_cv", "cv")]
REFUSED = (r"rung 'cal' cannot be fitted on .+: CalibratedClassifierCV's folds are grouped by person, and fold \d's "
           r"held-out part holds no person of class index")


def _calibrated(cv: int, **fields) -> dict:
    return {"model": "sklearn", "params": {"estimator": CALIBRATED, "estimator_params": {"cv": cv}},
            "sources": [kr.FEATURES], **fields}


def _root(directory: pathlib.Path) -> pathlib.Path:
    root = kr.write_root(directory / "root")
    kr.build_features(root)
    return root


def _nothing_written(root: pathlib.Path) -> bool:
    return not kr.tree(root) and not kr.analysis_ids(root)


@pytest.mark.parametrize("protocol, inner", PROTOCOLS)
def test_a_calibrated_rung_whose_folds_cannot_divide_a_fit_is_refused_before_any_rung_trains(
        tmp_path, capsys, protocol, inner):
    """``hgb`` is listed first: refused only at its own first fit, the calibrated rung would come after ``hgb``'s rounds
    were written, under ``nested_cv`` after every outer round of ``hgb``. Each case on its own root."""
    root = _root(tmp_path)
    path = kr.spec(tmp_path, protocol, inner, rungs={"hgb": HGB, "cal": _calibrated(5)}, selection=SELECTION)
    with pytest.raises(ValueError, match="CalibratedClassifierCV's folds are grouped by person") as refused:
        experiments.run(root, path, progress=False)
    assert _nothing_written(root), "a rung was trained before the calibrated rung's folds were refused"
    assert isinstance(refused.value, ex.ExperimentError) and re.search(REFUSED, str(refused.value))
    for dry_run in (("--dry-run",), ()):
        assert kr.run_experiment(root, path, *dry_run) == 1
        assert "REFUSED: rung 'cal' cannot be fitted on" in capsys.readouterr().err
    assert _nothing_written(root)


def _people_and_classes(y, groups, n_splits) -> tuple:
    """What a set of fit rows is to the folds: their count, and how many rows of each class each person has."""
    counts = collections.Counter(zip(np.asarray(groups).tolist(), np.asarray(y).tolist()))
    return int(n_splits), tuple(sorted(counts.items()))


@pytest.mark.parametrize("protocol, inner, fields, bayes", [
    ("single_split", None, {}, False),
    ("single_split", None, {"refit": False}, False),
    ("nested_cv", "holdout", {}, False),
    ("nested_cv", "holdout", {}, True),
    ("nested_cv", "cv", {}, False),
])
def test_the_plan_checks_the_rows_of_every_fit_and_no_others(tmp_path_factory, monkeypatch, protocol, inner, fields,
                                                             bayes):
    """The sets of rows the plan divides are the sets the fits divide: the trials, the refit and ``nested_cv``'s final
    round, a searched rung's and a permutation control's (its drawn classes), so the plan refuses what a fit would."""
    search = ({"method": "bayes", "seed": 0, "n_trials": 2, "parameters": {"estimator_params.method": {
        "values": ["sigmoid", "isotonic"]}}} if bayes else
        {"method": "grid", "seed": 0, "parameters": {"estimator_params.method": {"values": ["sigmoid", "isotonic"]}}})
    if bayes:
        pytest.importorskip("optuna")
    rungs = {"cal": _calibrated(2), "cal_search": _calibrated(3, search=search)}
    if not bayes:  # the Bayesian search's final round alone, kept short
        rungs["cal_control"] = _calibrated(2, permute_targets="persons", seeds=[1, 2])
    root = _root(tmp_path_factory.mktemp(f"rows-{protocol}-{inner}"))
    path = kr.spec(root.parent / "specs", protocol, inner, rungs=rungs, selection=SELECTION, **fields)
    real = table_models.grouped_calibration_folds
    seen: dict[str, set] = {"plan": set(), "fit": set()}
    phase = ["plan"]

    def recording(y, groups, n_splits):
        seen[phase[0]].add(_people_and_classes(y, groups, n_splits))
        return real(y, groups, n_splits)

    _plan_and_fit_rows_are_equal(root, path, monkeypatch)


def _plan_and_fit_rows_are_equal(root: pathlib.Path, path: pathlib.Path, monkeypatch) -> None:
    """Record what ``grouped_calibration_folds`` is asked to divide when ``path`` is planned, then when it is run, and
    hold the two equal."""
    real = table_models.grouped_calibration_folds
    seen: dict[str, set] = {"plan": set(), "fit": set()}
    phase = ["plan"]

    def recording(y, groups, n_splits):
        seen[phase[0]].add(_people_and_classes(y, groups, n_splits))
        return real(y, groups, n_splits)

    monkeypatch.setattr(table_models, "grouped_calibration_folds", recording)
    ex.check_calibration_folds(experiments.prepare(root, experiments.load(path)), progress=False)
    phase[0] = "fit"
    # The run's own check would record its rows as the fits'.
    monkeypatch.setattr(ex, "check_calibration_folds", lambda *args, **kwargs: None)
    experiments.run(root, path, progress=False)
    assert seen["fit"] and seen["plan"] == seen["fit"]


@pytest.mark.parametrize("task, inner, metric", [
    (_episodic.TASK, "holdout", "auroc"),
    (_episodic.MULTICLASS_TASK, "cv", "auroc_ovr_macro"),
])
def test_where_a_person_holds_rows_of_several_classes_the_plan_checks_the_rows_each_fit_divides(
        tmp_path, monkeypatch, task, inner, metric):
    """A session-level task: most people hold a session of each of two states, so a person's rows are of two
    classes, and the folds weigh each person's count of each; a permutation control moves whole people's targets."""
    root = _episodic.write_episodic_root(tmp_path / "root")
    calibrated = {"model": "sklearn", "params": {"estimator": CALIBRATED, "estimator_params": {"cv": 2}},
                  "sources": ["calendar"]}
    rungs = {"cal": calibrated, "cal_control": {**calibrated, "permute_targets": "persons", "seeds": [1]}}
    path = _episodic.experiment_spec(tmp_path, rungs=rungs, inner=inner, task=task, metrics=(metric,),
                                     selection={"metric": metric, "level": "participant"})
    units = experiments.prepare(root, experiments.load(path)).task_units.units
    assert (units.groupby("participant_id", observed=True)["target"].nunique() > 1).any()
    _plan_and_fit_rows_are_equal(root, path, monkeypatch)


def test_a_round_complete_on_the_root_is_checked_only_when_it_will_be_fitted_again(tmp_path_factory, monkeypatch):
    """A complete round is read back, not fitted, without ``--overwrite``, and a rescore fits nothing: neither is checked.
    The rounds here are fitted with folds of rows, as a round was before its folds were grouped by person."""
    from sklearn.model_selection import StratifiedKFold

    root = _root(tmp_path_factory.mktemp("complete"))
    path = kr.spec(root.parent / "specs", rungs={"cal": _calibrated(5)}, selection=SELECTION)
    with monkeypatch.context() as patch:
        patch.setattr(table_models, "grouped_calibration_folds",
                      lambda y, groups, n_splits: list(StratifiedKFold(n_splits).split(np.zeros((len(y), 1)), y)))
        experiments.run(root, path, progress=False)
    plan = experiments.prepare(root, experiments.load(path))
    assert set(plan.jobs["state"]) == {"complete"}
    ex.check_calibration_folds(plan)
    ex.check_calibration_folds(plan, rescore=True)
    with pytest.raises(ex.ExperimentError, match=REFUSED):
        ex.check_calibration_folds(plan, overwrite=True)
    with pytest.raises(ex.ExperimentError, match=REFUSED):
        pipeline.check_before_fitting(plan, overwrite=True, progress=False)


def _searched(parameters: dict, params: dict) -> dict:
    return {"model": "sklearn", "params": params, "sources": [kr.FEATURES],
            "search": {"method": "grid", "seed": 0, "parameters": parameters}}


def test_a_rung_whose_search_draws_its_folds_is_left_to_its_fit(tmp_path):
    """Which ``cv`` a search's trials meet is drawn as it runs: the plan checks nothing, and the fit refuses the folds
    it cannot divide (5 or more folds of one part)."""
    root = _root(tmp_path)
    rung = _searched({"estimator_params.cv": {"values": [5, 6]}},
                     {"estimator": CALIBRATED, "estimator_params": {"method": "sigmoid"}})
    path = kr.spec(tmp_path, rungs={"cal": rung}, selection=SELECTION)
    plan = experiments.prepare(root, experiments.load(path))
    assert ex._calibration_folds_of(plan, plan.spec.rungs[0]) is None
    pipeline.check_before_fitting(plan, progress=False)
    with pytest.raises(ValueError, match="CalibratedClassifierCV's folds are grouped by person"):
        experiments.run(root, path, progress=False)


def test_a_rung_reading_an_embedding_set_is_left_to_its_fit(tmp_path, monkeypatch):
    """A unit without the set's row is left out of the fit, and the plan reads no row of the set: the plan checks
    nothing, even with 5 folds of one part, which the same rung reading the feature store is refused at."""
    _fake.register(monkeypatch)
    root = _root(tmp_path)
    embedding_set = {"embedder": _fake.KEY, "params": {"pooling": "summary"}, "channels": ["steps"],
                     "transforms": {"steps": "raw"}}
    path = kr.spec(tmp_path, rungs={"cal": _calibrated(5, sources=["embeddings:fake"]),
                                    "cal_features": _calibrated(5)},
                   selection=SELECTION, embedding_sets={"fake": embedding_set})
    plan = experiments.prepare(root, experiments.load(path))
    by_name = {rung.name: rung for rung in plan.spec.rungs}
    assert ex._calibration_folds_of(plan, by_name["cal"]) is None
    assert ex._calibration_folds_of(plan, by_name["cal_features"]) == 5
    with pytest.raises(ex.ExperimentError, match="rung 'cal_features' cannot be fitted on"):
        ex.check_calibration_folds(plan, progress=False)
