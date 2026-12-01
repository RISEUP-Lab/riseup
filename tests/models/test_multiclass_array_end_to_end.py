"""A three-class experiment with an array model, end to end.

The array models' multiclass output was unit-tested only; the three-class end-to-end tests used table
models. Here, on the invented episodic root (``tests/models/_episodic.py``, its ``MULTICLASS_TASK``:
``unwell``, ``well``, ``remitted`` by session), ``dummy_random`` and ``mlp`` (``max_epochs: 1``,
``batch_size: 16``, ``--device cpu``, as ``tests/models/test_session_level.py``'s array tests run; the
``mlp`` searched over two widths, so leaderboard (a) has trials) run through the experiment runner under
``nested_cv`` (``inner: "holdout"``) and ``single_split``:

- results per class (``auroc_ovr:<class>``) beside the macro AUROC, for both rungs;
- predictions with one output per class, in ``class_names`` order, summing to one per unit;
- leaderboards (a) (``trials.parquet``) and (b) (``results.parquet``'s ``role`` and ``choice``);
- the kept model applied (``riseup.run.apply``), its predictions and scored rows per class.

:func:`test_an_applied_kept_multiclass_model_labels_its_classes_as_fitted` holds a finding of the
build, fixed: ``kept.json`` is written with sorted keys, so its classes read back alphabetically, while
the model's columns follow the class order its round was fitted with; ``apply.kept_task`` now takes the
order from the kept round's manifest (``class_names``). ``MULTICLASS_TASK`` lists its classes out of
alphabetical order, so the test fails without it.

The root is invented: no real participant, id or date.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from riseup.models.tasks import spec as task_spec
from tests.models import _episodic

pytest.importorskip("sklearn")
pytest.importorskip("torch")

ARRAY = {"max_epochs": 1, "batch_size": 16}
CLASSES = task_spec.load(_episodic.MULTICLASS_TASK).class_names
METRICS = ("auroc_ovr_macro", *(f"auroc_ovr:{name}" for name in CLASSES))


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    """The episodic root, its frozen split given task sets from whole parts for single_split."""
    from riseup.run import split

    root = _episodic.write_episodic_root(tmp_path_factory.mktemp("multiclass") / "root")
    assert split.main(["--data-root", str(root), "--name", _episodic.SPLIT,
                       "--add-subsets", "fit=2,select=1,evaluate=0"]) == 0
    return root


def _rungs() -> dict:
    return {
        "dummy": {"model": "dummy_random", "seeds": [0], "sources": []},
        "mlp": {"model": "mlp", "params": ARRAY, "channels": ["steps", "hr_avg"],
                "search": {"method": "grid", "seed": 0, "parameters": {"hidden_dim": {"values": [8, 16]}}}},
    }


@pytest.mark.parametrize("protocol", ["nested_cv", "single_split"])
def test_a_three_class_experiment_with_an_array_model_runs_end_to_end(root, tmp_path, protocol):
    from riseup.models.io import runs
    from riseup.run import apply as apply_runner
    from riseup.run import experiment as runner

    assert CLASSES == ("unwell", "well", "remitted")
    path = _episodic.experiment_spec(tmp_path, rungs=_rungs(), protocol=protocol, task=_episodic.MULTICLASS_TASK,
                                     metrics=METRICS, selection={"metric": "auroc_ovr_macro", "level": "participant"},
                                     name=f"multiclass__{protocol}.json")
    analysis = root / "analysis"
    before = set(analysis.glob("*")) if analysis.exists() else set()
    assert runner.main(["--data-root", str(root), "--experiment", str(path), "--device", "cpu", "--dry-run"]) == 0
    assert (set(analysis.glob("*")) if analysis.exists() else set()) == before
    assert runner.main(["--data-root", str(root), "--experiment", str(path), "--device", "cpu"]) == 0
    (record_dir,) = set(analysis.glob("*")) - before
    record = json.loads((record_dir / "record.json").read_text(encoding="utf-8"))
    assert record["units"]["task_kind"] == "multiclass" and record["units"]["classes"] == list(CLASSES)

    # Results per class, beside the macro AUROC, for the floor and the network.
    results = pd.read_parquet(record_dir / "results.parquet")
    headline = results[(results["stratum"] == "all") & (results["fold"] == "all")
                       & (results["analysis"] == "unmatched")]
    if protocol == "single_split":
        headline = headline[headline["task_set"] == "task_evaluate"]
    for rung in ("dummy@seed0", "mlp"):
        mine = headline[headline["rung"] == rung]
        assert set(METRICS) <= set(mine["metric"]), (rung, sorted(mine["metric"]))
        assert mine.loc[mine["metric"].isin(METRICS), "value"].between(0, 1).all(), rung

    # Leaderboard (b): every rung marked; the network a learner, the floor a reference; one overall choice.
    marks = results.drop_duplicates("rung").set_index("rung")
    assert marks.loc["mlp", "role"] == "learner" and marks.loc["dummy@seed0", "role"] == "reference"
    assert "chosen" in set(results["choice"])
    assert record["overall_choice"]["chosen"] in {"mlp", "dummy"}
    # Leaderboard (a): the network's searched trials, both widths scored on the selection data per outer round,
    # by the target, one chosen in each.
    trials = pd.read_parquet(record_dir / "trials.parquet")
    target = trials[(trials["rung"] == "mlp") & trials["is_target"]]
    assert set(target["metric"]) == {"auroc_ovr_macro"} and target["value"].notna().all()
    assert target.groupby("outer_round")["setting"].nunique().eq(2).all()
    assert target.groupby("outer_round")["chosen"].any().all()

    # Predictions: one output per class, in class_names order, a distribution over the classes per unit.
    scoring = [job["run_id"] for job in record["runs"]["mlp"] if str(job["outer"]) != "final"]
    assert scoring
    for run_id in scoring:
        manifest = runs.read_manifest(runs.run_dir(root, run_id))
        assert manifest["outputs"] == list(CLASSES) and manifest["output_kind"] == "probability"
        predictions = runs.read_predictions(root, run_id)
        assert list(pd.unique(predictions["output"])) == list(CLASSES)
        per_unit = predictions.groupby(["participant_id", "window_start", "window_end"])["value"]
        assert per_unit.size().eq(len(CLASSES)).all()
        np.testing.assert_allclose(per_unit.sum().to_numpy(), 1.0, rtol=1e-6)

    # The kept model applied to its root: every unit scored per class, scored rows beside.
    kept = record["kept"]["mlp"]
    kept_json = json.loads((root / "runs" / kept["round"] / "kept.json").read_text(encoding="utf-8"))
    assert kept_json["task"]["kind"] == "multiclass" and kept_json["inputs"]["kind"] == "array"
    applied_before = set((root / "runs").glob("apply-*"))
    assert apply_runner.main(["--data-root", str(root), "--kept", f"{record_dir.name}/mlp", "--device", "cpu"]) == 0
    (applied,) = set((root / "runs").glob("apply-*")) - applied_before
    manifest = json.loads((applied / "manifest.json").read_text(encoding="utf-8"))
    # As a set: the order is the kept record's (module docstring, the pinned finding).
    assert set(manifest["outputs"]) == set(CLASSES) and manifest["output_kind"] == "probability"
    assert manifest["labelled"] is True and "validated" not in manifest
    predictions = pd.read_parquet(applied / "predictions.parquet")
    per_unit = predictions.groupby(["participant_id", "window_start", "window_end"])["value"]
    assert per_unit.size().eq(len(CLASSES)).all()
    np.testing.assert_allclose(per_unit.sum().to_numpy(), 1.0, rtol=1e-6)
    scored = pd.read_parquet(applied / "scored_rows.parquet")
    assert set(scored["output"]) == set(CLASSES) and set(scored["target"].dropna()) <= set(CLASSES)


def test_an_applied_kept_multiclass_model_labels_its_classes_as_fitted(root, tmp_path):
    """The same kept model on the same units gives the same number under the same class, applied or not."""
    from riseup.models.io import runs
    from riseup.run import apply as apply_runner
    from riseup.run import experiment as runner

    rungs = {"mlp": {"model": "mlp", "params": ARRAY, "channels": ["steps", "hr_avg"]}}
    path = _episodic.experiment_spec(tmp_path, rungs=rungs, protocol="single_split", task=_episodic.MULTICLASS_TASK,
                                     metrics=("auroc_ovr_macro",),
                                     selection={"metric": "auroc_ovr_macro", "level": "participant"},
                                     bootstrap={"n": 5, "seed": 7}, name="multiclass__order.json")
    analysis = root / "analysis"
    before = set(analysis.glob("*")) if analysis.exists() else set()
    assert runner.main(["--data-root", str(root), "--experiment", str(path), "--device", "cpu"]) == 0
    (record_dir,) = set(analysis.glob("*")) - before
    record = json.loads((record_dir / "record.json").read_text(encoding="utf-8"))
    refit = record["runs"]["mlp"][0]["run_id"]
    applied_before = set((root / "runs").glob("apply-*"))
    assert apply_runner.main(["--data-root", str(root), "--kept", f"{record_dir.name}/mlp", "--device", "cpu"]) == 0
    (applied,) = set((root / "runs").glob("apply-*")) - applied_before
    key = ["participant_id", "window_start", "window_end", "output"]
    joined = runs.read_predictions(root, refit)[key + ["value"]].merge(
        pd.read_parquet(applied / "predictions.parquet")[key + ["value"]], on=key, suffixes=("_fitted", "_applied"))
    assert len(joined) and set(joined["output"]) == set(CLASSES)
    np.testing.assert_allclose(joined["value_applied"], joined["value_fitted"], rtol=1e-6, atol=1e-7)
