"""Five edge cases of a search inside an experiment, on the invented root of ``_root``.

- **no scorer**: a table job handed a ``search`` but no lent scorer is refused before any round is fitted,
  as the array job refuses it, never fitted at its base setting as if nothing had been asked;
- **no refit**: a searched rung with ``refit: false`` (table and array): the chosen trial's select round
  gets ``predictions.parquet`` and the evaluate part in ``parts.scored``; no other trial's round does;
- **a kill mid-trial** -- the visit unrecorded and the round's ``_RUNNING.json`` stale beside a
  ``running`` manifest -- is resumed: the round is fitted again, the visit recorded, and the search
  ends as the uninterrupted twin's, trial for trial;
- **a failing inner round**: a trial that fails in an inner round under ``inner: "cv"`` keeps the rounds
  it reached in its visit (``rounds``, ``inner_scores`` with ``None`` where it did not score) and in the
  trials table;
- **an output switch**: ``estimator_params.probability`` searched on an SVC is refused as a switch of the
  estimator's output kind.
"""

from __future__ import annotations

import inspect
import json
import pathlib
import socket

import numpy as np
import pandas as pd
import pytest

from riseup import experiments
from riseup.models import search
from riseup.models.io import runs
from riseup.models.tabular import models as table_models
from riseup.preprocessing.io import run_marker
from tests.models.search import _root
from tests.models.search.test_search_in_experiments import GRID3, GRID4, _rung, _wrap_service

pytest.importorskip("sklearn")


def _only_record(root, model="hgb") -> dict:
    (record,) = _root.search_records(root, model)
    return record


def _rounds_of(root, record) -> dict[int, list[pathlib.Path]]:
    return {v["trial"]: [pathlib.Path(root) / "runs" / r for r in v.get("rounds") or []] for v in record["visits"]}


# --- a search with no scorer --------------------------------------------------------------------------


def test_a_table_job_with_a_search_and_no_scorer_is_refused_before_any_round(tmp_path):
    from tests.models import test_nested as nested

    units, inputs = nested._units_and_inputs()
    checked = search.check_search(GRID4, model="hgb", params=_root.HGB)
    import riseup.models.fit as fit_verb
    from riseup.models import experiment as ex
    from riseup.models.tasks import units as task_units

    rnd = ex.rounds_for("single_split", 5)[0]
    part = nested._single_split_part(units)
    fit_mask, tune_mask, predict_mask = (part == rnd.subsets[k] for k in ("fit", "select", "evaluate"))
    base = fit_verb.plan_fit(model="hgb", params=_root.HGB, task_record=nested.RECORD, weighting="per_person",
                             level="unit", inputs=[{"source": "fake"}], selection=None, seed=0, split_id="s" * 16,
                             cohort="aou", labelling_id="L", canonical_build_id=None)
    with pytest.raises(ValueError, match="selection metric"):
        fit_verb.fit(tmp_path, spec=base, outer=0,
                     parts={"fit": ["task_fit"], "select": ["task_select"], "evaluate": ["task_evaluate"]},
                     inputs=inputs, units_fit=units.loc[fit_mask], units_tune=units.loc[tune_mask],
                     units_predict=units.loc[predict_mask, task_units.OBSERVATION_COLUMNS], class_names=nested.CLASSES,
                     positive_class="case", search=checked, refit=True, target=None, selection_scorer=None)
    assert not (tmp_path / "runs").exists(), "nothing was fitted"


# --- a search with no refit ---------------------------------------------------------------------------


def _assert_only_the_chosen_round_scores_the_evaluate_part(root, model):
    record = _only_record(root, model)
    rounds = _rounds_of(root, record)
    chosen = record["chosen"]["trial"]
    for trial, directories in rounds.items():
        (directory,) = directories
        manifest = json.loads((directory / runs.MANIFEST_NAME).read_text(encoding="utf-8"))
        has_predictions = (directory / runs.PREDICTIONS_NAME).exists()
        if trial == chosen:
            assert has_predictions and manifest["parts"]["scored"] == ["task_evaluate"], (trial, manifest["parts"])
        else:
            assert not has_predictions and manifest["parts"]["scored"] == [], (trial, manifest["parts"])
    learner = next(p for p in (pathlib.Path(root) / "runs").glob("task-*/learner-*") if model in p.name)
    assert not list(learner.glob("setting-*/round-*refit-*")), "no refit round under refit false"
    assert _root.analysis_records(root)


def test_a_searched_table_rung_with_refit_false_scores_the_evaluate_part_from_the_chosen_round_only(tmp_path):
    root = _root.write_root(tmp_path / "root")
    path = _root.spec(tmp_path, "single_split", rungs={"tuned": _rung(GRID4)}, refit=False)
    experiments.run(root, path, progress=False)
    _assert_only_the_chosen_round_scores_the_evaluate_part(root, "hgb")


def test_a_searched_array_rung_with_refit_false_scores_the_evaluate_part_from_the_chosen_round_only(tmp_path):
    pytest.importorskip("torch")
    from tests.models.search.test_array_search import RUNG

    root = _root.write_root(tmp_path / "root")
    path = _root.spec(tmp_path, "single_split", rungs={"network": RUNG}, refit=False)
    experiments.run(root, path, device="cpu", progress=False)
    _assert_only_the_chosen_round_scores_the_evaluate_part(root, "mlp")


# --- a kill mid-trial ---------------------------------------------------------------------------------


def test_a_kill_mid_trial_leaves_a_stale_marker_and_a_running_manifest_and_the_rerun_resumes_it(tmp_path):
    """Trial 2 of 4 died between its round's start and its visit: the round holds a ``running`` manifest and a
    marker of a dead process, the record two visits. The rerun refits that round, records the visit, runs trial
    3, and ends as the uninterrupted twin."""
    rungs = {"tuned": _rung(GRID4)}
    twin = _root.write_root(tmp_path / "twin")
    experiments.run(twin, _root.spec(tmp_path, "single_split", rungs=rungs, name="twin.json"), progress=False)
    uninterrupted = _only_record(twin)
    twin_rounds = _rounds_of(twin, uninterrupted)

    root = _root.write_root(tmp_path / "root")
    path = _root.spec(tmp_path, "single_split", rungs=rungs)
    with pytest.MonkeyPatch.context() as patch:
        _wrap_service(patch, calls=[], kill_at=2)
        with pytest.raises(RuntimeError, match="killed"):
            experiments.run(root, path, progress=False)
    assert len(_only_record(root)["visits"]) == 2
    # The round trial 2 died in: the same directory as the twin's (the roots are written alike), its manifest
    # ``running`` and its marker left by a process that is gone.
    (twin_round,) = twin_rounds[2]
    directory = pathlib.Path(root) / twin_round.relative_to(pathlib.Path(twin))
    directory.mkdir(parents=True)
    manifest = json.loads((twin_round / runs.MANIFEST_NAME).read_text(encoding="utf-8"))
    manifest.update(status="running", exit_code=None)
    runs.write_manifest(directory, manifest)
    dead = {"host": socket.gethostname(), "pid": 2**22 - 1, "command": "fit", "started_utc": "2026-10-16T00:00:00Z"}
    pathlib.Path(run_marker.marker_path(directory)).write_text(json.dumps(dead), encoding="utf-8", newline="\n")
    assert run_marker.marker_state(run_marker.read_marker(directory, None)) == run_marker.STALE
    assert runs.run_state(directory) == "resumable"

    calls: list = []
    with pytest.MonkeyPatch.context() as patch:
        _wrap_service(patch, calls=calls)
        experiments.run(root, path, progress=False)
    assert len(calls) == 2, "trials 2 and 3 are run; 0 and 1 are skipped"
    resumed = _only_record(root)
    assert _root.comparable(resumed) == _root.comparable(uninterrupted)
    assert json.loads((directory / runs.MANIFEST_NAME).read_text(encoding="utf-8"))["status"] == "complete"
    assert run_marker.read_marker(directory, None) is None
    pd.testing.assert_frame_equal(_root.refit_predictions(root, "hgb"), _root.refit_predictions(twin, "hgb"))


# --- a trial failing in an inner round ----------------------------------------------------------------


def test_a_trial_failing_in_an_inner_round_keeps_the_rounds_it_reached(tmp_path, monkeypatch):
    real = table_models.TableModel.predict_proba

    def diverging(self, X, *, keys=None):
        out = real(self, X, keys=keys)
        if self.key == "hgb" and self.params.get("learning_rate") == 0.1:
            return np.full_like(np.asarray(out, dtype="float64"), np.nan)
        return out

    monkeypatch.setattr(table_models.TableModel, "predict_proba", diverging)
    root = _root.write_root(tmp_path / "root")
    path = _root.spec(tmp_path, "nested_cv", "cv", rungs={"tuned": _rung(GRID3)})
    done = experiments.run(root, path, progress=False)
    records = [r for r in _root.search_records(root, "hgb") if not isinstance(r["outer_round"], str)]
    assert len(records) == _root.N_PARTS
    for record in records:
        failed = record["visits"][1]
        assert failed["status"] == "failed" and "not finite" in failed["reason"]
        assert failed["rounds"], "the round the trial failed in is listed"
        assert len(failed["inner_scores"]) == len(failed["rounds"]) and failed["inner_scores"][-1] is None
        for run_id in failed["rounds"]:
            assert json.loads((pathlib.Path(root) / "runs" / run_id / runs.MANIFEST_NAME).read_text(encoding="utf-8"))["status"] == "failed"
        ok = [v for v in record["visits"] if v["status"] == "ok"]
        assert all(len(v["rounds"]) == _root.N_PARTS - 1 and None not in v["inner_scores"] for v in ok)
    entries = done.outcome.record["runs"]["tuned"]
    for entry in entries[:_root.N_PARTS]:
        trials = pd.DataFrame(entry["trials"])
        assert 1 in set(trials["trial"]), "the failed trial has its rows in the trials table"
        assert trials.loc[trials["trial"] == 1, "score"].isna().all()


# --- an output switch ---------------------------------------------------------------------------------


def test_a_searched_output_switch_on_the_generic_rung_is_refused():
    from tests.models.search.test_gate import SVC, _raw

    rung = {**SVC, "params": {"estimator": "sklearn.svm.SVC"}, "search": {
        "method": "grid", "seed": 0, "parameters": {"estimator_params.probability": {"values": [True, False]}}}}
    with pytest.raises(experiments.SpecRefused, match=r"probability.*switches"):
        experiments.load(_raw(rungs={"svm": rung}, report=("auroc", "brier")))
