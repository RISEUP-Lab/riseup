"""Only the selection data choose, and the random floor's draw.

Three checks, each on a root written by ``test_protocols_on_a_root.write_root``:

1. **The evaluate-perturbation test.** Every protocol is run twice on two copies of one
   root, the second time with the targets of the people it scores flipped: ``task_evaluate``
   under ``single_split``, part 0 under ``nested_cv`` (outer round 0 scores it, and the
   other rounds fit or choose on it, so only round 0 is held). The flip is made in the
   planned units, after their hash, so every id is the same in both runs and the files
   compare by path. Nothing a choice is made from or records may move: the search records,
   each job's ``chosen`` (the refit's iteration count included), every select and inner
   round's ``metrics.json``, the ``top_k`` weights records, the thresholds chosen on
   selection data (``tuned``: ``task_select``'s scored rows without a refit, the pooled
   inner out-of-fold predictions under inner cv), and the overall choice (round 0's pick
   under ``nested_cv``).
2. **``hgb``'s early stopping reads ``task_select`` and nothing else**: under
   ``single_split`` each trial's ``X_val`` is exactly ``task_select``'s rows, in the units
   table's order, and the refit is handed no ``X_val`` and runs with early stopping off
   for the iteration count chosen.
3. **``dummy_random`` scores a unit once, whatever scores it**: the score of a
   unit is the same in every round and part that scores it (as a select part, then as an
   evaluate part), units at the same row position of two parts are scored independently,
   and each score is ``tabular.models.unit_uniforms`` of the seed and the unit's key.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import pytest

from riseup import experiments
from riseup.experiments import pipeline
from riseup.models import experiment as ex
from riseup.models.data import tabular
from riseup.models.io import runs
from riseup.models.tabular import models as table_models
from riseup.models.tasks import units as task_units
from tests.models import test_protocols_on_a_root as protocols

pytest.importorskip("sklearn")

#: Two candidates: enough for a choice to be made, cheap enough for four protocols run twice.
GRID = {"method": "grid", "seed": 0, "parameters": {"learning_rate": {"values": [0.05, 0.3]}}}
#: Early stopping on the selection data, so a trial chooses an iteration count and the refit runs for it.
STOPPING = {"max_iter": 40, "early_stopping": True, "min_samples_leaf": 5}
RUNGS = {
    "prior": {"model": "dummy_prior", "sources": []},
    "dummy": {"model": "dummy_random", "seeds": [0, 1], "sources": []},
    "grid": {"model": "hgb", "params": STOPPING, "sources": ["calendar"], "search": GRID,
             "keep_weights": "top_k", "top_k": 1},
    "fixed": {"model": "hgb", "params": protocols.HGB, "sources": ["calendar"]},
}
TUNED = {"policy": "tuned", "objective": "youden"}
#: (protocol, inner, threshold policy): with and without a refit under single_split; a tuned threshold under
#: inner cv (inner holdout refuses one).
VARIANTS = [("single_split", None, None), ("single_split", None, TUNED), ("nested_cv", "holdout", None),
            ("nested_cv", "cv", TUNED)]
#: Wall times, which no choice reads.
_TIMES = ("seconds",)


def _without_times(value):
    if isinstance(value, dict):
        return {k: _without_times(v) for k, v in value.items() if k not in _TIMES}
    if isinstance(value, list):
        return [_without_times(v) for v in value]
    return value


def _run(directory: pathlib.Path, protocol: str, inner: str | None, threshold, *, flip: bool):
    """The experiment on a fresh copy of the root; with ``flip``, the scored people's targets flipped after planning."""
    root = protocols.write_root(directory / "root", n_parts=3)
    path = protocols._spec(directory, protocol, inner, rungs=RUNGS, threshold_policy=threshold)
    plan = ex.plan_experiment(root, ex.load_experiment(path))
    units = plan.task_units.units
    scored = (units[task_units.TASK_SET_COLUMN] == "task_evaluate" if protocol == "single_split"
              else units["outer_fold"] == 0).to_numpy(dtype=bool)
    if flip:
        swap = {"unwell": "well", "well": "unwell"}
        for column in ("target", "label_state"):
            units.loc[scored, column] = units.loc[scored, column].astype(str).map(swap).to_numpy()
    outcome = experiments.run_rounds(plan, progress=False)
    return plan, outcome


def _round_zero(record_runs: dict) -> dict:
    """Each rung's job for outer round 0, as the record holds it, wall times left out."""
    return {rung: _without_times([e for e in entries if e["outer"] == 0]) for rung, entries in record_runs.items()}


def _choices(plan, outcome) -> dict:
    """Everything a choice is made from or records, for outer round 0 (every round under single_split)."""
    root = pathlib.Path(plan.root)
    jobs = _round_zero(outcome.record["runs"])
    searches, metrics = {}, {}
    for entries in jobs.values():
        for entry in entries:
            if entry["search"]:
                searches[entry["search"]] = _without_times(json.loads((root / "runs" / entry["search"]).read_text(encoding="utf-8")))
            for trial in entry["trials"]:
                path = runs.run_dir(root, trial["round"]) / runs.METRICS_NAME
                metrics[trial["round"]] = json.loads(path.read_text(encoding="utf-8"))
    kept = {}
    for path in sorted((root / "runs").glob("task-*/learner-*/kept/weights-*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        scope = json.dumps(record["scope"])
        if "round-o0-" in scope or any(s in scope for s in searches):
            kept[str(path.relative_to(root))] = record
    thresholds = [r for r in outcome.record["thresholds"]
                  if plan.spec.protocol == "single_split" or r.get("fold") == 0]
    choice = pipeline.overall_choice(plan, outcome)
    overall = choice if plan.spec.protocol == "single_split" else [r for r in choice["per_round"] if r["outer_round"] == 0]
    return {"jobs": jobs, "searches": searches, "metrics": metrics, "kept": kept, "thresholds": thresholds,
            "overall": overall}


@pytest.mark.parametrize("protocol, inner, threshold", VARIANTS, ids=lambda v: str(v))
def test_flipping_the_scored_peoples_targets_moves_no_choice(tmp_path, protocol, inner, threshold):
    plan, first = _run(tmp_path / "a", protocol, inner, threshold, flip=False)
    flipped_plan, second = _run(tmp_path / "b", protocol, inner, threshold, flip=True)
    a, b = _choices(plan, first), _choices(flipped_plan, second)
    # The fixture can tell: the flip reached the scored rows, and something was chosen and recorded.
    assert not first.rows["target"].equals(second.rows["target"])
    assert a["searches"] and a["metrics"] and a["overall"]
    assert all(e["chosen"].get("inner_iterations") for e in a["jobs"]["grid"])
    if threshold is None:
        assert a["kept"], "the top_k weights record was not found"
        if protocol == "single_split":
            assert a["jobs"]["grid"][0]["chosen"]["refit_iterations"] >= 1
    else:
        assert a["thresholds"], "no threshold was chosen on selection data"
    for part in a:
        assert a[part] == b[part], part


def test_early_stopping_reads_test_select_and_the_refit_stops_nowhere(tmp_path, monkeypatch):
    from sklearn.ensemble import HistGradientBoostingClassifier

    calls = []
    real = HistGradientBoostingClassifier.fit

    def spy(self, X, y, sample_weight=None, **kwargs):
        calls.append({"n_rows": len(X), "X_val": kwargs.get("X_val"), "early_stopping": self.early_stopping,
                      "max_iter": self.max_iter})
        out = real(self, X, y, sample_weight=sample_weight, **kwargs)
        calls[-1]["n_iter"] = int(self.n_iter_)
        return out

    monkeypatch.setattr(HistGradientBoostingClassifier, "fit", spy)
    rungs = {"grid": {"model": "hgb", "params": STOPPING, "sources": ["calendar"], "search": GRID}}
    root = protocols.write_root(tmp_path / "root", n_parts=3)
    plan = ex.plan_experiment(root, ex.load_experiment(protocols._spec(tmp_path, "single_split", rungs=rungs)))
    outcome = experiments.run_rounds(plan, progress=False)
    units = plan.task_units.units
    subset = units[task_units.TASK_SET_COLUMN].astype(str)
    inputs = tabular.assemble(units[list(task_units.OBSERVATION_COLUMNS)], ["calendar"], root,
                              unit=plan.spec.task.unit)
    select = inputs.take(units.loc[(subset == "task_select").to_numpy()])
    *trials, refit = calls
    assert len(trials) == len(GRID["parameters"]["learning_rate"]["values"])
    for call in trials:
        assert call["n_rows"] == int((subset == "task_fit").sum()) and call["early_stopping"] is True
        pd.testing.assert_frame_equal(call["X_val"].reset_index(drop=True), select.reset_index(drop=True))
    chosen = outcome.record["runs"]["grid"][0]["chosen"]
    assert refit["X_val"] is None and refit["early_stopping"] is False
    assert refit["n_rows"] == int(subset.isin(["task_fit", "task_select"]).sum())
    assert refit["max_iter"] == refit["n_iter"] == chosen["refit_iterations"] == chosen["inner_iterations"][0]


def test_the_random_floor_scores_each_unit_once_whatever_scores_it(tmp_path):
    rungs = {"dummy": {"model": "dummy_random", "seeds": [0, 1], "sources": []}}
    root = protocols.write_root(tmp_path / "root", n_parts=3)
    plan = ex.plan_experiment(root, ex.load_experiment(protocols._spec(tmp_path, "nested_cv", "holdout", rungs=rungs)))
    outcome = experiments.run_rounds(plan, progress=False)
    key = protocols.KEY
    for seed in (0, 1):
        tables = []
        for entry in outcome.record["runs"][f"dummy@seed{seed}"]:
            if entry["outer"] == runs.FINAL:
                continue
            select = runs.read_select_predictions(root, entry["rounds"]["select"][0]).assign(side="select")
            scored = runs.read_predictions(root, entry["run_id"]).assign(side="evaluate")
            tables += [select.assign(outer=entry["outer"]), scored.assign(outer=entry["outer"])]
        both = pd.concat(tables, ignore_index=True)
        # Each part is scored twice (selected on in one round, evaluated in another): one score per unit.
        assert (both.groupby(key)["side"].nunique() == 2).all()
        assert (both.groupby(key)["value"].nunique() == 1).all()
        # Each score is the unit's own draw: the seed and the unit's key, nothing else.
        once = both.drop_duplicates(key).reset_index(drop=True)
        drawn = table_models.unit_uniforms(once[key], seed=seed, class_index=1)
        assert np.array_equal(once["value"].to_numpy(dtype="float64"), drawn)
        # Two parts scored in the same row order share no prefix of one sequence.
        evaluated = both[both["side"] == "evaluate"].sort_values(["outer", *key])
        by_part = [g["value"].to_numpy() for _, g in evaluated.groupby("outer")]
        n = min(len(v) for v in by_part)
        assert not np.array_equal(by_part[0][:n], by_part[1][:n])
    a = outcome.record["runs"]["dummy@seed0"][0]["run_id"]
    b = outcome.record["runs"]["dummy@seed1"][0]["run_id"]
    assert not runs.read_predictions(root, a)["value"].equals(runs.read_predictions(root, b)["value"])
