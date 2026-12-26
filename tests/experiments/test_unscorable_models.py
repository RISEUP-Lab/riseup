"""A model that cannot be scored on its selection data.

In a round where a model (a rung) cannot be scored on the model-selection data, it cannot be chosen there; the
round chooses among the models that could be, on the selection data only; the failure and its reason are recorded,
and every other model's results are recorded as usual. Every competing model failing in one round stops the
experiment, with the round and each model's reason. This is scikit-learn's search under ``error_score=nan``: a
failed candidate gets no score and ranks last, and the search raises only when every fit failed.

On the kept-models fixture root (``tests.experiments._unscorable``, which writes the records the Results tab reads):

- **In some rounds** (``some_rounds``): the Gaussian mixture unscorable in round 1 has no model there (its runs entry
  ``failed`` at ``selection``, with its reason and its failed trials), round 1 chooses k-means, the mixture keeps no
  model (its final round skipped) and is left out of leaderboard (b); k-means' rows are those of an experiment
  without the mixture; under ``inner: "cv"`` too.
- **In every round** (``every_round``): no setting of the mixture is ever scored; k-means is chosen.
- **No model in every round** (``no_overall``): every round chooses, no model is scored in every round:
  nothing is chosen overall, and (b) keeps the procedure's row.
- **Every model failing in a round** stops the run (exit 1, ``FAILED:``), records nothing and keeps every round;
  the same command again fits nothing and stops the same way.
- **The floor** (the trivial baseline under a silhouette choice) is fitted and scored
  under every protocol and never competes; under ``inner: "cv"`` it does not stop the run.
- **A fit that fails** (more clusters than keys) is a model with no model in its round, searched or not.
- **A classification rung** whose every setting diverges on ``task_select`` is left out the same way, and so is a
  network (a classifier or a regressor) stopping early on a selection metric it cannot be scored by on its tuning
  fold.
- Rerunning and rescoring an experiment with a failed model move no id and refit nothing.
"""

from __future__ import annotations

import pathlib
import shutil

import numpy as np
import pandas as pd
import pytest

from riseup.analysis import leaderboard
from riseup.models import fit
from riseup.models.io import runs
from tests.experiments import _unscorable as u
from tests.models import _kept_root as kr


@pytest.fixture(scope="module")
def base(tmp_path_factory) -> pathlib.Path:
    return u.base_root(tmp_path_factory.mktemp("unscorable") / "root")


@pytest.fixture(scope="module")
def cases(base, tmp_path_factory) -> dict[str, tuple[pathlib.Path, str]]:
    """Every case of :data:`_unscorable.CASES`, written once for the module."""
    return {case: u.write_case(tmp_path_factory.mktemp(case), case, base=base) for case in u.CASES}


def _copy(base: pathlib.Path, where: pathlib.Path) -> pathlib.Path:
    shutil.copytree(base, where)
    return where


def _record(root: pathlib.Path, analysis_id: str) -> dict:
    return kr.record(root, analysis_id)


def _results(root: pathlib.Path, analysis_id: str) -> pd.DataFrame:
    return pd.read_parquet(root / "analysis" / analysis_id / "results.parquet")


def _entries(record: dict, rung: str) -> dict:
    return {str(e["outer"]): e for e in record["runs"][rung]}


def _manifests(root: pathlib.Path) -> dict[str, int]:
    return {str(p.relative_to(root)): p.stat().st_mtime_ns for p in (root / "runs").rglob("manifest.json")}


# --- one model unscorable in some rounds --------------------------------------------------------------------------


def test_a_model_unscorable_in_one_round_has_no_model_there_and_the_round_chooses_among_the_others(cases):
    root, analysis_id = cases["some_rounds"]
    record = _record(root, analysis_id)
    gmm = _entries(record, "gmm")
    failed = gmm["1"]
    assert failed["state"] == "failed" and failed["failed_at"] == "selection"
    assert failed["run_id"] is None and failed["chosen"] is None and failed["search"]
    assert failed["reason"].startswith(fit.NOT_CHOSEN.split("{")[0] + "'gaussian_mixture'")
    assert fit.TARGET_UNDEFINED_ON_KEYS.format(target="silhouette") in failed["reason"]
    assert len(failed["trials"]) == 2 and all(t["score"] is None for t in failed["trials"])
    assert all(t["round"] for t in failed["trials"])
    # Its search record holds both failed trials, which leaderboard (a) reads.
    search = runs.read_search(runs.search_path(root, failed["search"]))
    assert search["chosen"] is None and search["n_failed"] == 2
    assert all(v["status"] == "failed" and v["score"] is None for v in search["visits"])
    for k in ("0", "2"):
        assert gmm[k]["state"] == "complete" and "failed_at" not in gmm[k]
    # The final round: no setting was chosen in every outer round, so it keeps no model.
    assert gmm["final"]["state"] == "failed" and "failed_at" not in gmm["final"]
    assert gmm["final"]["reason"] == fit.FINAL_NOT_CHOSEN.format(rounds="1")
    assert record["final_round"]["failed"]["gmm"] == gmm["final"]["reason"]
    assert "gmm" not in record["kept"] and "kmeans" in record["kept"]
    choice = record["overall_choice"]
    assert [r["chosen"] for r in choice["per_round"]][1] == "kmeans"
    assert choice["rungs"]["gmm"]["rounds"][1]["status"] == "failed"
    assert choice["rungs"]["gmm"]["rounds"][1]["reason"] == failed["reason"]
    assert choice["rungs"]["gmm"]["mean"] is None and choice["chosen"] == "kmeans"
    assert any(s.startswith("rung gmm has no selection score in round 1 (") for s in choice["says"])


def test_a_model_without_a_model_in_some_round_is_left_out_of_the_results_and_the_others_are_as_usual(base, cases,
                                                                                                    tmp_path):
    root, analysis_id = cases["some_rounds"]
    results = _results(root, analysis_id)
    assert "gmm" not in set(results["rung"])
    assert {"kmeans", "floor", leaderboard.OVERALL_RUNG} <= set(results["rung"])
    # Every other model's results are as an experiment without the mixture gives them.
    alone = _copy(base, tmp_path / "alone")
    rungs = {k: v for k, v in u.RUNGS.items() if k != "gmm"}
    assert u.run(alone, u.spec(alone / "specs", rungs=rungs), u.CASES["some_rounds"]) == 0
    (other,) = kr.analysis_ids(alone)
    columns = ["rung", "fold", "stratum", "analysis", "metric", "value", "ci_low", "ci_high", "n_participants"]
    for rung in ("kmeans", "floor"):
        mine = results.loc[results["rung"] == rung, columns].reset_index(drop=True)
        theirs = _results(alone, other).loc[lambda r: r["rung"] == rung, columns].reset_index(drop=True)
        pd.testing.assert_frame_equal(mine, theirs)


def test_under_inner_cv_a_model_failing_in_an_inner_round_has_no_model_in_its_outer_rounds(base, tmp_path):
    root = _copy(base, tmp_path / "root")
    # Part 2 is a select part of the inner rounds of outer rounds 0 and 1.
    assert u.run(root, u.spec(root / "specs", inner="cv"), {"gaussian_mixture": {2}}) == 0
    (analysis_id,) = kr.analysis_ids(root)
    gmm = _entries(_record(root, analysis_id), "gmm")
    assert {k for k, e in gmm.items() if e.get("failed_at") == "selection"} == {"0", "1"}
    assert gmm["2"]["state"] == "complete" and gmm["final"]["state"] == "failed"
    assert gmm["final"]["reason"] == fit.FINAL_NOT_CHOSEN.format(rounds="0 and 1")
    assert "gmm" not in set(_results(root, analysis_id)["rung"])


# --- every round, and no overall choice -------------------------------------------------------------------------


def test_a_model_never_scored_has_no_model_anywhere_and_keeps_none(cases):
    root, analysis_id = cases["every_round"]
    record = _record(root, analysis_id)
    gmm = _entries(record, "gmm")
    assert all(gmm[k]["failed_at"] == "selection" for k in ("0", "1", "2"))
    assert gmm["final"]["reason"] == fit.FINAL_NOT_CHOSEN.format(rounds="0, 1 and 2")
    assert record["overall_choice"]["chosen"] == "kmeans"
    assert all(r["chosen"] == "kmeans" for r in record["overall_choice"]["per_round"])
    assert "gmm" not in set(_results(root, analysis_id)["rung"]) and "gmm" not in record["kept"]


def test_no_model_scored_in_every_round_chooses_nothing_overall_and_keeps_the_procedure_row(cases):
    root, analysis_id = cases["no_overall"]
    record = _record(root, analysis_id)
    choice = record["overall_choice"]
    assert choice["chosen"] is None and choice["score"] is None
    assert [r["chosen"] for r in choice["per_round"]][:2] == ["gmm", "kmeans"]
    assert all(r["chosen"] is not None for r in choice["per_round"])
    assert any(s.startswith("nothing was chosen overall: no competing rung was scored on the selection data in every "
                            "round") for s in choice["says"])
    results = _results(root, analysis_id)
    marks = results[["rung", "role", "choice"]].drop_duplicates().set_index("rung")
    assert set(marks.index) == {"floor", leaderboard.OVERALL_RUNG}
    assert tuple(marks.loc[leaderboard.OVERALL_RUNG]) == ("overall_choice", "chosen")
    assert tuple(marks.loc["floor"]) == ("reference", "no_choice")


# --- every model failing in a round ------------------------------------------------------------------------------


def test_every_model_failing_in_a_round_stops_the_run_with_each_reason_and_keeps_the_rounds(base, tmp_path, capsys):
    root = _copy(base, tmp_path / "root")
    spec_path = u.spec(root / "specs")
    assert u.run(root, spec_path, u.NOTHING_CHOSEN_FAILURES) == 1
    said = capsys.readouterr().err
    assert "FAILED: in round 1, no model could be scored on the selection data" in said
    assert "kmeans: no setting of model 'kmeans'" in said and "gmm: no setting of model 'gaussian_mixture'" in said
    assert "floor: the target 'silhouette' is not finite (None)" in said
    assert not kr.analysis_ids(root)
    before = _manifests(root)
    assert before
    # The same command again fits nothing and stops the same way.
    assert u.run(root, spec_path, u.NOTHING_CHOSEN_FAILURES) == 1
    assert "FAILED: in round 1" in capsys.readouterr().err
    assert _manifests(root) == before


# --- the floor, under every protocol ----------------------------------------------------------------------------


@pytest.mark.parametrize(("protocol", "inner"), [("single_split", None), ("nested_cv", "holdout"),
                                                 ("nested_cv", "cv")])
def test_the_floor_under_a_silhouette_choice_is_scored_and_never_competes(base, tmp_path, protocol, inner):
    root = _copy(base, tmp_path / "root")
    rungs = {k: v for k, v in u.RUNGS.items() if k != "gmm"}
    assert u.run(root, u.spec(root / "specs", protocol=protocol, inner=inner, rungs=rungs), {}) == 0
    (analysis_id,) = kr.analysis_ids(root)
    record = _record(root, analysis_id)
    assert all(e["state"] == "complete" for e in record["runs"]["floor"])
    choice = record["overall_choice"]
    assert choice["chosen"] == "kmeans"
    assert all(r["status"] == "failed" for r in choice["rungs"]["floor"]["rounds"])
    results = _results(root, analysis_id)
    assert "floor" in set(results["rung"])
    assert "silhouette" not in set(results.loc[results["rung"] == "floor", "metric"])


# --- a fit that fails -----------------------------------------------------------------------------------------------


def test_a_fit_that_fails_leaves_its_rung_without_a_model_searched_or_not(base, tmp_path):
    root = _copy(base, tmp_path / "root")
    too_many = {"n_clusters": 13}  # task_fit holds 12 people
    rungs = {
        "kmeans": {"model": "kmeans", "sources": [kr.FEATURES], "params": {"n_clusters": 2}},
        "fixed": {"model": "kmeans", "sources": [kr.FEATURES], "params": dict(too_many)},
        "searched": {"model": "gaussian_mixture", "sources": [kr.FEATURES], "params": {"covariance_type": "diag"},
                     "search": {"method": "grid", "seed": 0, "parameters": {"n_clusters": {"values": [13, 14]}}}},
    }
    assert u.run(root, u.spec(root / "specs", protocol="single_split", rungs=rungs), {}) == 0
    (analysis_id,) = kr.analysis_ids(root)
    record = _record(root, analysis_id)
    fixed, searched = record["runs"]["fixed"][0], record["runs"]["searched"][0]
    assert fixed["reason"] == fit.NOT_FITTED.format(key="kmeans", reason=fit.TOO_FEW_KEYS.format(n=12, k=13))
    assert fixed["search"] is None and len(fixed["trials"]) == 1
    assert searched["reason"].startswith("no setting of model 'gaussian_mixture'")
    assert fit.TOO_FEW_KEYS.format(n=12, k=14) in searched["reason"]
    assert record["overall_choice"]["chosen"] == "kmeans"
    assert set(_results(root, analysis_id)["rung"]) == {"kmeans"}


# --- a classification rung ------------------------------------------------------------------------------------------


def test_a_classification_rung_whose_every_setting_diverges_is_left_out(tmp_path, monkeypatch):
    from riseup.models.tabular import models

    root = kr.write_root(tmp_path / "root")
    kr.build_features(root)
    select_people = u.part_people({1})  # task_select
    original = models.TableModel.predict

    def predict(self, X, *, keys=None):
        out = original(self, X, keys=keys)
        if self.key == "logreg" and keys is not None and set(keys["participant_id"].astype(str)) <= select_people:
            return np.full_like(out, np.inf)
        return out

    monkeypatch.setattr(models.TableModel, "predict", predict)
    rungs = {"logreg": {"model": "logreg", "sources": [kr.FEATURES],
                        "search": {"method": "grid", "seed": 0, "parameters": {"C": {"values": [0.1, 1.0]}}}},
             "hgb": {"model": "hgb", "params": kr.HGB, "sources": [kr.FEATURES]},
             "prior": {"model": "dummy_prior", "sources": []}}
    assert kr.run_experiment(root, kr.spec(tmp_path / "specs", rungs=rungs)) == 0
    (analysis_id,) = kr.analysis_ids(root)
    record = _record(root, analysis_id)
    (entry,) = record["runs"]["logreg"]
    assert entry["failed_at"] == "selection"
    assert "model 'logreg' diverged: " in entry["reason"]
    assert "of its predictions on its selection data are not finite" in entry["reason"]
    assert record["overall_choice"]["chosen"] in ("hgb", "prior")
    results = _results(root, analysis_id)
    assert "logreg" not in set(results["rung"]) and {"hgb", "prior"} <= set(results["rung"])
    # Only the selection data choose: task_evaluate's targets permuted, nothing about the failure or the choice moves.
    flipped = _copy(root, tmp_path / "flipped")
    shutil.rmtree(flipped / "analysis")
    path = flipped / "labels" / f"{kr.LABELLING}.parquet"
    rows = pd.read_parquet(path)
    evaluated = sorted(u.part_people({0}))  # task_evaluate
    state = rows.groupby("participant_id")["label_state"].first()
    moved = dict(zip(evaluated, state.loc[list(np.random.default_rng(3).permutation(evaluated))].tolist()))
    rows["label_state"] = [moved.get(p, s) for p, s in zip(rows["participant_id"], rows["label_state"])]
    rows.to_parquet(path, index=False)
    assert kr.run_experiment(flipped, kr.spec(tmp_path / "specs_flipped", rungs=rungs)) == 0
    (other,) = kr.analysis_ids(flipped)
    again = _record(flipped, other)
    assert again["runs"]["logreg"][0]["reason"] == entry["reason"]
    assert again["overall_choice"]["per_round"] == record["overall_choice"]["per_round"]


def test_a_network_stopping_early_on_a_metric_it_cannot_be_scored_by_is_left_out(tmp_path, monkeypatch):
    """A network whose every prediction is NaN cannot be scored on its tuning fold by the selection metric: its fit
    fails as a trial, so it has no model in the round, with the reason, and the round chooses among the others."""
    pytest.importorskip("torch")
    from riseup.models.supervised import base as supervised

    root = kr.write_root(tmp_path / "root")
    kr.build_features(root)
    monkeypatch.setattr(supervised.SupervisedArrayModel, "_scores",
                        lambda self, outputs: np.full((outputs.shape[0], 2), np.nan))
    rungs = {"mlp": {"model": "mlp", "params": kr.MLP, "channels": ["steps"]},
             "prior": {"model": "dummy_prior", "sources": []}}
    assert kr.run_experiment(root, kr.spec(tmp_path / "specs", rungs=rungs)) == 0
    (analysis_id,) = kr.analysis_ids(root)
    record = _record(root, analysis_id)
    (entry,) = record["runs"]["mlp"]
    assert entry["state"] == "failed" and entry["failed_at"] == "selection"
    assert fit.NOT_SCORED_ON_SELECTION.format(reason="") in entry["reason"]
    assert record["overall_choice"]["chosen"] == "prior"
    assert "mlp" not in set(_results(root, analysis_id)["rung"])


def test_a_network_regressor_it_cannot_score_is_left_out_too(tmp_path, monkeypatch):
    """A value task: a network regressor whose every prediction is NaN cannot be scored on its tuning fold by MAE
    (no rows to score), in its per-epoch report or by its chooser: it has no model in the round, with the reason,
    and the floor is chosen."""
    pytest.importorskip("torch")
    from riseup.models.supervised import base as supervised
    from tests.experiments import _analyse_roots as ar

    root = kr.write_root(tmp_path / "root")
    ar.write_value_labels(root, "age")
    monkeypatch.setattr(supervised.SupervisedArrayRegressor, "_scores",
                        lambda self, outputs: np.full(outputs.shape[0], np.nan))
    task = {"task": "trait_supervised", "target_kind": "value", "labelling": "age", "labelling_mode": "session",
            "level": "session", "unit": dict(kr.TASK["unit"]), "split": kr.SPLIT, "representative": "all"}
    rungs = {"network": {"model": "mlp_regressor", "params": kr.MLP, "channels": ["steps"]},
             "floor": {"model": "dummy_mean", "sources": []}}
    path = kr.spec(tmp_path / "specs", rungs=rungs, task=task, metrics=("mae", "calibration_slope"),
                   selection={"metric": "mae", "level": "participant"},
                   level_aggregation={"units": "mean_value", "blocks": "mean"})
    assert kr.run_experiment(root, path) == 0
    (analysis_id,) = kr.analysis_ids(root)
    record = _record(root, analysis_id)
    (entry,) = record["runs"]["network"]
    assert entry["state"] == "failed" and entry["failed_at"] == "selection"
    assert fit.NOT_SCORED_ON_SELECTION.format(reason="no rows to score") in entry["reason"]
    assert record["overall_choice"]["chosen"] == "floor"


# --- a replicated rung ---------------------------------------------------------------------------------------------


def _kept_pointer_rungs(root: pathlib.Path, analysis_id: str) -> set[str]:
    """Every rung the experiment's kept-model pointers name (``learner-*/kept/<analysis_id>.json``)."""
    import json

    return {rung for path in (root / "runs").rglob(f"kept/{analysis_id}.json")
            for rung in json.loads(path.read_text(encoding="utf-8"))["rungs"]}


@pytest.mark.parametrize("protocol", ["single_split", "nested_cv"])
@pytest.mark.parametrize("seed", [0, 1])
def test_a_replicated_rung_with_a_seed_without_a_model_goes_whole_whichever_seed(base, tmp_path, monkeypatch,
                                                                                protocol, seed):
    """Any seed failing leaves the whole rung out of (b) and without a kept model, as an unreplicated rung."""
    from riseup.models.tabular import models

    root = _copy(base, tmp_path / "root")
    failing = u.part_people({1} if protocol == "single_split" else {2})  # task_select; round 1's select part
    original = models.ClusterModel.report_selection

    def report_selection(self, X, *, keys=None):
        out = original(self, X, keys=keys)
        if self.key == "kmeans" and self._seed == seed and keys is not None and len(keys) \
                and set(keys["participant_id"].astype(str)) <= failing:
            out = {**out, "silhouette": None}
        return out

    monkeypatch.setattr(models.ClusterModel, "report_selection", report_selection)
    rungs = {"km": {**u.RUNGS["kmeans"], "seeds": [0, 1]},
             "gmm": {"model": "gaussian_mixture", "sources": [kr.FEATURES],
                     "params": {"covariance_type": "diag", "n_clusters": 2}}}
    assert kr.run_experiment(root, u.spec(root / "specs", protocol=protocol, rungs=rungs)) == 0
    (analysis_id,) = kr.analysis_ids(root)
    record = _record(root, analysis_id)
    failed_round = "0" if protocol == "single_split" else "1"
    assert _entries(record, f"km@seed{seed}")[failed_round]["failed_at"] == "selection"
    assert not {"km@seed0", "km@seed1"} & set(_results(root, analysis_id)["rung"])
    assert "km" not in record["kept"] and "km" not in _kept_pointer_rungs(root, analysis_id)
    assert "gmm" in record["kept"] and record["overall_choice"]["chosen"] == "gmm"
    if protocol == "nested_cv":  # neither seed's final round is fitted, whichever failed
        for name in ("km@seed0", "km@seed1"):
            final = _entries(record, name)["final"]
            assert final["state"] == "failed" and final["reason"] == fit.FINAL_NOT_CHOSEN.format(rounds="1")


# --- a failed fit is settled -----------------------------------------------------------------------------------------


@pytest.mark.parametrize(("protocol", "inner"), [("single_split", None), ("nested_cv", "holdout"),
                                                 ("nested_cv", "cv")])
def test_a_fit_that_failed_is_settled_a_rerun_and_a_rescore_fit_nothing(base, tmp_path, protocol, inner):
    """A fit failed as a trial is recorded in its round, never fitted again: the same words under every protocol."""
    from riseup import experiments

    root = _copy(base, tmp_path / "root")
    rungs = {"kmeans": {"model": "kmeans", "sources": [kr.FEATURES], "params": {"n_clusters": 2}},
             "fixed": {"model": "kmeans", "sources": [kr.FEATURES], "params": {"n_clusters": 13}}}
    spec_path = u.spec(root / "specs", protocol=protocol, inner=inner, rungs=rungs)
    assert u.run(root, spec_path, {}) == 0
    (analysis_id,) = kr.analysis_ids(root)
    record = _record(root, analysis_id)
    failed = [e for e in record["runs"]["fixed"] if e.get("failed_at") == "selection"]
    assert failed and {e["reason"] for e in failed} == {
        fit.NOT_FITTED.format(key="kmeans", reason=fit.TOO_FEW_KEYS.format(n=12, k=13))}
    plan = experiments.prepare(root, experiments.load(spec_path))
    experiments.check_rescore(plan)  # every job of the fixed rung counts as settled
    before = _manifests(root)
    assert u.run(root, spec_path, {}) == 3  # already recorded, and nothing fitted on the way
    assert _manifests(root) == before
    assert u.run(root, spec_path, {}, "--rescore") == 0
    assert _manifests(root) == before and kr.analysis_ids(root) == {analysis_id}
    again = _record(root, analysis_id)
    assert again["runs"] == record["runs"] and again["overall_choice"] == record["overall_choice"]


# --- an array rung ----------------------------------------------------------------------------------------------------


def test_an_array_rung_whose_every_trial_diverges_names_its_failed_rounds(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from riseup.experiments import places
    from tests.models.search import _root

    def diverged(model, inputs, *, output_kind):
        return np.full((len(inputs.index), 1), np.inf)

    monkeypatch.setattr(fit, "array_outputs", diverged)
    root = _root.write_root(tmp_path / "root")
    search = {"method": "grid", "seed": 0, "parameters": {"hidden_dim": {"values": [8, 16]}}}
    rungs = {"network": {"model": "mlp", "params": _root.MLP, "channels": ["steps"], "search": search},
             "prior": {"model": "dummy_prior", "sources": []}}
    assert kr.run_experiment(root, _root.spec(tmp_path, "single_split", rungs=rungs)) == 0
    (analysis_id,) = kr.analysis_ids(root)
    record = _record(root, analysis_id)
    (entry,) = record["runs"]["network"]
    assert entry["failed_at"] == "selection" and "diverged" in entry["reason"]
    assert len(entry["trials"]) == 2 and all(t["round"] for t in entry["trials"])
    assert len(entry["rounds"]["select"]) == 2
    assert set(entry["rounds"]["select"]) <= set(places.training_ids(record)["network"])


# --- reruns ---------------------------------------------------------------------------------------------------------


def test_rerunning_and_rescoring_an_experiment_with_a_failed_model_moves_no_id_and_fits_nothing(base, tmp_path):
    root = _copy(base, tmp_path / "root")
    spec_path = u.spec(root / "specs")
    failures = u.CASES["some_rounds"]
    assert u.run(root, spec_path, failures) == 0
    (analysis_id,) = kr.analysis_ids(root)
    before, record = _manifests(root), _record(root, analysis_id)
    assert u.run(root, spec_path, failures) == 3  # already recorded
    assert u.run(root, spec_path, failures, "--rescore") == 0
    assert kr.analysis_ids(root) == {analysis_id}
    assert _manifests(root) == before
    again = _record(root, analysis_id)
    assert again["runs"] == record["runs"] and again["overall_choice"] == record["overall_choice"]


# --- the pure rules -----------------------------------------------------------------------------------------------


def test_a_replicated_rung_with_one_seed_without_a_model_leaves_the_results_whole():
    from riseup.experiments import pipeline

    rungs = {"b": {"role": "learner", "model": "hgb", "competes": True, "seeds": ["b@seed0", "b@seed1"]},
             "a": {"role": "learner", "model": "logreg", "competes": True, "seeds": ["a"]}}
    runs_record = {"b@seed0": [{"outer": 0, "state": "complete"}, {"outer": 1, "state": "complete"}],
                   "b@seed1": [{"outer": 0, "state": "complete"}, {"outer": 1, "state": "failed"}],
                   "a": [{"outer": 0, "state": "complete"}, {"outer": "final", "state": "failed"}]}
    # A final round that kept no model leaves the rung's outer rounds, and its rows, as they are.
    assert pipeline.without_a_model(runs_record, rungs) == {"b@seed0": [1], "b@seed1": [1]}


def test_a_round_that_chose_nothing_is_said_with_each_competing_model_and_its_reason():
    from riseup.experiments import pipeline

    def rounds(*statuses):
        return [{"outer_round": k, "status": s, "reason": None if s == "ok" else f"why {k}"}
                for k, s in enumerate(statuses)]

    choice = {"among": ["a", "floor"], "selection_data": "task_select",
              "per_round": [{"outer_round": 0, "chosen": None}],
              "rungs": {"a": {"rounds": rounds("failed")}, "floor": {"rounds": rounds("failed")}}}
    assert pipeline.nothing_chosen(choice, protocol="single_split") == pipeline.NOTHING_CHOSEN.format(
        where="the one round", data="task_select", reasons="a: why 0; floor: why 0")
    nested = {**choice, "per_round": [{"outer_round": 0, "chosen": "a"}, {"outer_round": 1, "chosen": None}],
              "rungs": {"a": {"rounds": rounds("ok", "failed")}, "floor": {"rounds": rounds("failed", "failed")}}}
    assert "in round 1, no model" in pipeline.nothing_chosen(nested, protocol="nested_cv")
    assert pipeline.nothing_chosen({**nested, "per_round": [{"outer_round": 0, "chosen": "a"}]},
                                   protocol="nested_cv") is None
    assert pipeline.nothing_chosen(None, protocol="apply") is None
