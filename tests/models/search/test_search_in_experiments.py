"""On a root: table rungs searched through the search service, inside experiments.

What it pins, on an invented root (``_root``):

- **where a search is recorded**: one ``searches/search-<h16>.json`` per search and
  outer round, inside the learner's directory, holding the rung's normalised search, the
  target (the experiment's ``selection.metric`` and its direction from the registry), the
  outer round (0 under ``single_split``, *k* under ``nested_cv``), one visit per trial, how
  the search ended and the choice; each trial's setting has its own ``setting-<h16>``
  directory beside it, and the chosen one is refitted once;
- **every trial records the experiment's ``metrics.report``**: each visit's
  ``scalars`` hold the target and every tracked metric on the selection data; a threshold
  metric only under a ``fixed`` or ``train_prevalence`` threshold, never per trial under
  ``tuned`` (where only the chosen setting may carry one, once its cut-off is chosen);
- **the rounds**: under ``nested_cv`` with ``inner: "holdout"`` one search per
  outer round, ``grid`` and ``random`` trying the same candidates in every round (seeded by
  the search's ``seed`` only); under ``inner: "cv"`` each visit's ``inner_scores`` are its
  *K* − 1 inner rounds' targets, whose mean is its ``score``;
- **ties**: two settings fitting the same model tie, and the record lists both;
- **stopping**: a ``stop`` block ends an experiment's search
  (``stopped_by`` ``"patience"`` or ``"target"``);
- **failures**: a setting whose predictions are not finite (a
  divergence) is recorded ``failed`` with its reason and the search continues to a choice
  and a record; any other error (a bug) stops the experiment, leaves the finished trials
  recorded, and records no experiment;
- **out of memory**: a fit that runs out of memory is never a failed
  trial: the runner exits ``_entry.EXIT_OUT_OF_MEMORY`` saying so, its outcome records
  ``out_of_memory``, the search is paused with nothing recorded for that trial and no
  experiment recorded, and the same command continues it to the record of an experiment
  that never ran out;
- **resume**: a ``bayes`` search killed mid-way (an error raised inside
  the objective the experiment hands the service, at trial 11 of 12, on the first run only)
  and rerun fits only the trials it had not finished and ends exactly as the same search
  run uninterrupted on a twin root: the same record, trial for trial, and the same refit
  predictions;
- **pausing**: ``--search-hours`` pauses the search resumably
  (``stopped_by: "paused"``, no experiment recorded), and a rerun without it continues to
  the result an uninterrupted search gives;
- **a generic ``sklearn`` rung with ``one_of``** (an SVC, at toy size) searches through the
  same service.

The kill and the counts of trials fitted are seen by wrapping ``models.search.run_search``
(the one service every consumer calls) and the objective it is handed. Conventions
these tests assume: a failed trial's ``reason`` is any non-empty text; a ``tied`` list holds the chosen trial; under
``--search-hours`` the pause may fall before the first trial or after any; a paused
experiment's exit code is not pinned. A twin root is the same root written twice from the
same seed; records are compared without each visit's ``seconds``.
"""

from __future__ import annotations

import inspect
import json
import math
import pathlib
import re

import numpy as np
import pandas as pd
import pytest

from riseup import experiments
from riseup.models import search
from riseup.models.tabular import models as table_models
from riseup.run import _entry
from riseup.run import experiment as runner
from tests.models.search import _root

pytest.importorskip("sklearn")

GRID4 = {"method": "grid", "seed": 0, "parameters": {"learning_rate": {"values": [0.05, 0.1, 0.3, 0.5]}}}
GRID3 = {"method": "grid", "seed": 0, "parameters": {"learning_rate": {"values": [0.05, 0.1, 0.3]}}}
RANGES = {"learning_rate": {"distribution": "log_uniform_values", "min": 0.01, "max": 0.5},
          "max_leaf_nodes": {"distribution": "int_uniform", "min": 3, "max": 31}}
RANDOM3 = {"method": "random", "seed": 2, "n_trials": 3, "parameters": RANGES}
#: Past Optuna's ten random start-up trials, so its last suggestions depend on the scores told.
BAYES12 = {"method": "bayes", "seed": 0, "n_trials": 12, "parameters": RANGES}
PLAIN = ("auroc", "brier")
THRESHOLD_METRICS = ("recall", "specificity")
POLICIES = {
    "none": None,
    "fixed": {"policy": "fixed", "value": 0.5},
    "train_prevalence": {"policy": "train_prevalence"},
    "tuned": {"policy": "tuned", "objective": "youden"},
}


def _rung(block: dict, **params) -> dict:
    return {"model": "hgb", "params": {**_root.HGB, **params}, "sources": ["calendar"], "search": block}


def _main(argv) -> int:
    try:
        return runner.main([str(a) for a in argv])
    except SystemExit as stop:
        return stop.code if isinstance(stop.code, int) else 1


def _wrap_service(monkeypatch, *, calls: list, kill_at: int | None = None) -> None:
    """Wrap ``models.search.run_search`` so every objective it is handed counts its calls (and maybe dies)."""
    real = search.run_search
    signature = inspect.signature(real)

    def wrapper(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        objective = bound.arguments["objective"]

        def counted(setting, context):
            if kill_at is not None and len(calls) == kill_at:
                raise RuntimeError("killed mid-way: a bug, not a failed trial")
            calls.append(dict(setting))
            return objective(setting, context)

        bound.arguments["objective"] = counted
        return real(*bound.args, **bound.kwargs)

    monkeypatch.setattr(search, "run_search", wrapper)


def _only_record(root, model: str = "hgb") -> dict:
    records = _root.search_records(root, model)
    assert len(records) == 1, [r.get("outer_round") for r in records]
    return records[0]


def _learner(root, model: str = "hgb") -> pathlib.Path:
    learners = [p for p in (pathlib.Path(root) / "runs").glob("task-*/learner-*") if model in p.name]
    assert len(learners) == 1, learners
    return learners[0]


# --- where a search is recorded, and what -------------------------------------------------------------


@pytest.fixture(scope="module")
def single(tmp_path_factory):
    """One single_split experiment with a grid search of four settings on hgb, run to its record."""
    directory = tmp_path_factory.mktemp("single")
    root = _root.write_root(directory / "root")
    path = _root.spec(directory, "single_split", rungs={"tuned": _rung(GRID4)})
    done = experiments.run(root, path, progress=False)
    return root, path, done


def test_a_searched_rung_records_its_search_inside_its_learner(single):
    root, path, _ = single
    (record_path,) = _root.record_paths(root, "hgb")
    assert record_path.parent.name == "searches" and record_path.parents[1].name.startswith("learner-")
    assert _root.H16.fullmatch(record_path.stem.removeprefix("search-")), record_path.name
    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert record["search"] == experiments.load(path).rungs[0].search
    assert record["target"]["name"] == "auroc" and record["target"]["greater_is_better"] is True
    assert record["outer_round"] == 0
    assert record["stopped_by"] == "grid" and record["n_failed"] == 0


def test_every_trial_is_a_visit_with_the_target_and_the_tracked_metrics(single):
    root, _, _ = single
    record = _only_record(root)
    visits = record["visits"]
    assert [v["trial"] for v in visits] == [0, 1, 2, 3]
    for visit in visits:
        assert visit["status"] == "ok" and visit["reason"] is None
        assert _root.H16.fullmatch(visit["setting"])
        assert set(PLAIN) <= set(visit["scalars"]), visit["scalars"]
        assert visit["score"] == pytest.approx(visit["scalars"]["auroc"])
        assert 0.0 <= visit["scalars"]["auroc"] <= 1.0 and 0.0 <= visit["scalars"]["brier"] <= 1.0
        assert visit["inner_scores"] is None
        assert visit["seconds"] >= 0
    assert len({v["setting"] for v in visits}) == 4
    chosen = record["chosen"]
    best = max(v["score"] for v in visits)
    assert visits[chosen["trial"]]["score"] == best == chosen["score"]
    assert chosen["setting"] == visits[chosen["trial"]]["setting"]
    assert chosen["trial"] in {int(t) for t in chosen["tied"]} or not chosen["tied"]


def test_each_setting_tried_has_its_directory_and_the_chosen_one_is_refitted_once(single):
    root, _, _ = single
    learner = _learner(root)
    settings = sorted(learner.glob("setting-*"))
    assert len(settings) == 4, [s.name for s in settings]
    refits = sorted(learner.glob("setting-*/round-*refit-*"))
    assert len(refits) == 1, refits
    assert _root.analysis_records(root), "the experiment is recorded"


@pytest.mark.parametrize("policy", list(POLICIES))
def test_every_trial_records_the_reports_metrics_threshold_ones_only_under_a_fixed_or_prevalence_threshold(
        tmp_path, policy):
    """Each policy on its own root: the report list and the threshold are in no search's identity."""
    root = _root.write_root(tmp_path / "root")
    report = PLAIN if policy == "none" else PLAIN + THRESHOLD_METRICS
    path = _root.spec(tmp_path, "single_split", rungs={"tuned": _rung(GRID4)}, metrics=report,
                      threshold_policy=POLICIES[policy])
    experiments.run(root, path, progress=False)
    record = _only_record(root)
    per_trial = policy in ("fixed", "train_prevalence")
    for visit in record["visits"]:
        assert set(PLAIN) <= set(visit["scalars"]), (policy, visit["scalars"])
        held = set(THRESHOLD_METRICS) & set(visit["scalars"])
        if per_trial:
            assert held == set(THRESHOLD_METRICS), (policy, visit["scalars"])
            assert all(0.0 <= visit["scalars"][m] <= 1.0 for m in THRESHOLD_METRICS)
        elif visit["trial"] != record["chosen"]["trial"]:
            assert not held, (policy, visit["trial"], visit["scalars"])


# --- the rounds -------------------------------------------------------------------------------------


def test_under_inner_holdout_each_outer_round_searches_the_same_candidates(tmp_path):
    """One search per outer round; ``random`` draws its candidates from the search's seed alone, so every
    round tries the same settings, in the same order, each scored on its own select part."""
    root = _root.write_root(tmp_path / "root")
    path = _root.spec(tmp_path, "nested_cv", "holdout", rungs={"tuned": _rung(RANDOM3)})
    experiments.run(root, path, progress=False)
    records = [r for r in _root.search_records(root, "hgb") if not isinstance(r["outer_round"], str)]
    assert sorted(r["outer_round"] for r in records) == [0, 1, 2]
    sequences = {tuple(v["setting"] for v in r["visits"]) for r in records}
    assert len(sequences) == 1 and len(next(iter(sequences))) == 3
    for record in records:
        assert record["stopped_by"] == "n_trials" and record["search"] == records[0]["search"]
        assert all(v["status"] == "ok" and v["inner_scores"] is None for v in record["visits"])


def test_under_inner_cv_each_visit_holds_its_inner_rounds_scores(tmp_path):
    root = _root.write_root(tmp_path / "root")
    path = _root.spec(tmp_path, "nested_cv", "cv", rungs={"tuned": _rung(GRID3)})
    experiments.run(root, path, progress=False)
    records = [r for r in _root.search_records(root, "hgb") if not isinstance(r["outer_round"], str)]
    assert sorted(r["outer_round"] for r in records) == [0, 1, 2]
    for record in records:
        assert len(record["visits"]) == 3
        for visit in record["visits"]:
            inner = visit["inner_scores"]
            assert isinstance(inner, list) and len(inner) == _root.N_PARTS - 1, inner
            assert visit["score"] == pytest.approx(float(np.mean(inner)))


# --- ties, stopping ------------------------------------------------------------------------------------


def test_two_settings_fitting_one_model_tie_and_both_are_recorded(tmp_path):
    """``max_depth`` 100 cannot bind a tree of at most 31 leaves: the two settings fit one model, and tie."""
    root = _root.write_root(tmp_path / "root")
    block = {"method": "grid", "seed": 0, "parameters": {"max_depth": {"values": [None, 100]}}}
    path = _root.spec(tmp_path, "single_split", rungs={"tuned": _rung(block)})
    experiments.run(root, path, progress=False)
    record = _only_record(root)
    first, second = record["visits"]
    assert first["score"] == second["score"]
    assert {int(t) for t in record["chosen"]["tied"]} == {0, 1}
    assert record["chosen"]["trial"] in (0, 1)


def test_a_stop_block_ends_an_experiments_search(tmp_path):
    """No improvement can exceed 1 on AUROC, so ``patience: 1`` ends after the second trial; every AUROC
    reaches 0, so ``target: 0`` ends after the first. Two searches of one learner, two records."""
    root = _root.write_root(tmp_path / "root")
    patient = {**RANDOM3, "seed": 5, "n_trials": 6, "stop": {"patience": 1, "min_delta": 1.0}}
    aimed = {**RANDOM3, "seed": 6, "n_trials": 6, "stop": {"target": 0.0}}
    path = _root.spec(tmp_path, "single_split", rungs={"patient": _rung(patient), "aimed": _rung(aimed)})
    experiments.run(root, path, progress=False)
    records = {("patience" if "patience" in r["search"]["stop"] else "target"): r
               for r in _root.search_records(root, "hgb")}
    assert set(records) == {"patience", "target"}
    assert records["patience"]["stopped_by"] == "patience" and len(records["patience"]["visits"]) == 2
    assert records["target"]["stopped_by"] == "target" and len(records["target"]["visits"]) == 1


# --- failures ------------------------------------------------------------------------------------------


def _is_marked(model) -> bool:
    return model.key == "hgb" and model.params.get("learning_rate") == 0.1


def test_a_diverging_setting_is_recorded_failed_and_the_search_continues(tmp_path, monkeypatch):
    """The setting at ``learning_rate`` 0.1 (trial 1) predicts nothing finite: a divergence."""
    real = table_models.TableModel.predict_proba

    def diverging(self, X, *, keys=None):
        out = real(self, X, keys=keys)
        return np.full_like(np.asarray(out, dtype="float64"), np.nan) if _is_marked(self) else out

    monkeypatch.setattr(table_models.TableModel, "predict_proba", diverging)
    root = _root.write_root(tmp_path / "root")
    path = _root.spec(tmp_path, "single_split", rungs={"tuned": _rung(GRID4)})
    experiments.run(root, path, progress=False)
    record = _only_record(root)
    statuses = [v["status"] for v in record["visits"]]
    assert statuses == ["ok", "failed", "ok", "ok"]
    failed = record["visits"][1]
    assert isinstance(failed["reason"], str) and failed["reason"] and failed["score"] is None
    assert record["n_failed"] == 1 and record["chosen"]["trial"] != 1
    assert _root.analysis_records(root), "the search continued to a choice and the experiment is recorded"


def test_a_setting_out_of_memory_pauses_the_search_and_the_same_command_continues_it(tmp_path, monkeypatch):
    """The computer runs out of memory fitting trial 1, once. The search is paused, nothing recorded for that
    trial, nothing scored; the same command then ends as the experiment that never ran out: the same choice."""
    rungs = {"tuned": _rung(GRID4)}
    twin = _root.write_root(tmp_path / "twin")
    assert _main(["--data-root", twin, "--experiment",
                  _root.spec(tmp_path, "single_split", rungs=rungs, name="twin.json")]) == 0
    uninterrupted = _only_record(twin)

    real = table_models.TableModel.fit
    hungry_calls: list = []

    def hungry(self, *args, **kwargs):
        if _is_marked(self) and not hungry_calls:
            hungry_calls.append(1)
            raise MemoryError("Unable to allocate 6.00 GiB for an array")
        return real(self, *args, **kwargs)

    root = _root.write_root(tmp_path / "root")
    path = _root.spec(tmp_path, "single_split", rungs=rungs)
    outcome = tmp_path / "outcome.json"
    monkeypatch.setenv(_entry.RESULT_ENV, str(outcome))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(table_models.TableModel, "fit", hungry)
        assert _main(["--data-root", root, "--experiment", path]) == _entry.EXIT_OUT_OF_MEMORY
    assert hungry_calls == [1]
    said = json.loads(outcome.read_text(encoding="utf-8"))
    assert said["out_of_memory"] is True and said["exit_code"] == _entry.EXIT_OUT_OF_MEMORY
    assert said["n_trials_finished"] == 1
    paused = _only_record(root)
    assert [(v["trial"], v["status"]) for v in paused["visits"]] == [(0, "ok")], "nothing recorded for trial 1"
    assert paused["stopped_by"] == "paused" and paused["chosen"] is None and paused["n_failed"] == 0
    assert not _root.analysis_records(root), "a search paused by memory records no experiment"

    calls: list = []
    with pytest.MonkeyPatch.context() as patch:
        _wrap_service(patch, calls=calls)
        assert _main(["--data-root", root, "--experiment", path]) == 0
    assert len(calls) == 3, "the rerun tries trial 1 again, then the rest"
    resumed = _only_record(root)
    assert _root.comparable(resumed) == _root.comparable(uninterrupted)
    assert resumed["chosen"] == uninterrupted["chosen"]
    pd.testing.assert_frame_equal(_root.refit_predictions(root, "hgb"), _root.refit_predictions(twin, "hgb"))
    assert _root.analysis_records(root)


def test_a_bug_stops_the_experiment_leaving_the_finished_trials_recorded(tmp_path, monkeypatch):
    real = table_models.TableModel.fit

    def buggy(self, *args, **kwargs):
        if _is_marked(self):
            raise RuntimeError("a bug in the fit, not a failed trial")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(table_models.TableModel, "fit", buggy)
    root = _root.write_root(tmp_path / "root")
    path = _root.spec(tmp_path, "single_split", rungs={"tuned": _rung(GRID4)})
    with pytest.raises(Exception) as stopped:
        experiments.run(root, path, progress=False)
    assert "a bug in the fit" in str(stopped.value) or isinstance(stopped.value, RuntimeError)
    record = _only_record(root)
    assert [(v["trial"], v["status"]) for v in record["visits"]] == [(0, "ok")]
    assert record["stopped_by"] is None and record["chosen"] is None
    assert not _root.analysis_records(root), "an experiment stopped by a bug is not recorded"


# --- resume ----------------------------------------------------------------------------------------


def test_a_bayesian_search_killed_mid_way_and_rerun_equals_the_uninterrupted_one(tmp_path, monkeypatch):
    pytest.importorskip("optuna")
    rungs = {"tuned": _rung(BAYES12)}
    twin = _root.write_root(tmp_path / "twin")
    experiments.run(twin, _root.spec(tmp_path, "single_split", rungs=rungs, name="twin.json"), progress=False)
    uninterrupted = _only_record(twin)
    assert len(uninterrupted["visits"]) == 12

    root = _root.write_root(tmp_path / "root")
    path = _root.spec(tmp_path, "single_split", rungs=rungs)
    with pytest.MonkeyPatch.context() as patch:
        _wrap_service(patch, calls=[], kill_at=11)
        with pytest.raises(Exception):
            experiments.run(root, path, progress=False)
    killed = _only_record(root)
    assert len(killed["visits"]) == 11 and killed["stopped_by"] is None
    assert not _root.analysis_records(root)

    calls: list = []
    with pytest.MonkeyPatch.context() as patch:
        _wrap_service(patch, calls=calls)
        experiments.run(root, path, progress=False)
    assert len(calls) == 1, "the rerun fits only the trial it had not finished"
    assert _root.comparable(_only_record(root)) == _root.comparable(uninterrupted)
    pd.testing.assert_frame_equal(_root.refit_predictions(root, "hgb"), _root.refit_predictions(twin, "hgb"))


# --- pausing ----------------------------------------------------------------------------------------


def test_search_hours_pauses_the_search_and_a_rerun_continues_it_to_the_uninterrupted_result(tmp_path,
                                                                                         monkeypatch):
    rungs = {"tuned": _rung(GRID4)}
    twin = _root.write_root(tmp_path / "twin")
    assert _main(["--data-root", twin, "--experiment",
                  _root.spec(tmp_path, "single_split", rungs=rungs, name="twin.json")]) == 0
    uninterrupted = _only_record(twin)

    root = _root.write_root(tmp_path / "root")
    path = _root.spec(tmp_path, "single_split", rungs=rungs)
    _main(["--data-root", root, "--experiment", path, "--search-hours", "1e-9"])
    paused = _only_record(root)
    assert paused["stopped_by"] == "paused", paused["stopped_by"]
    assert len(paused["visits"]) < 4
    assert not _root.analysis_records(root), "a paused search records no experiment"

    calls: list = []
    with pytest.MonkeyPatch.context() as patch:
        _wrap_service(patch, calls=calls)
        assert _main(["--data-root", root, "--experiment", path]) == 0
    assert len(calls) == 4 - len(paused["visits"]), "the rerun continues where the pause left it"
    resumed = _only_record(root)
    assert resumed["stopped_by"] == "grid"
    assert _root.comparable(resumed) == _root.comparable(uninterrupted)
    pd.testing.assert_frame_equal(_root.refit_predictions(root, "hgb"), _root.refit_predictions(twin, "hgb"))
    assert _root.analysis_records(root)


# --- the generic rung with alternatives, at toy size ------------------------------------------------------


def test_an_svc_searched_over_alternative_kernels_runs_through_the_service(tmp_path):
    root = _root.write_root(tmp_path / "root")
    block = {"method": "random", "seed": 0, "n_trials": 3,
             "parameters": {"estimator_params.C": {"distribution": "log_uniform_values", "min": 0.01, "max": 10.0}},
             "one_of": [{"estimator_params.kernel": {"value": "linear"}},
                        {"estimator_params.kernel": {"value": "rbf"},
                         "estimator_params.gamma": {"distribution": "log_uniform_values", "min": 0.001, "max": 1.0}}]}
    rung = {"model": "sklearn", "sources": ["calendar"], "search": block,
            "params": {"estimator": "sklearn.svm.SVC", "estimator_params": {"probability": True}, "scale": True}}
    path = _root.spec(tmp_path, "single_split", rungs={"svc": rung}, metrics=("auroc",))
    experiments.run(root, path, progress=False)
    record = _only_record(root, "sklearn")
    assert len(record["visits"]) == 3 and all(v["status"] == "ok" for v in record["visits"])
    assert all(math.isfinite(v["score"]) for v in record["visits"])
    assert record["stopped_by"] == "n_trials" and _root.analysis_records(root)
