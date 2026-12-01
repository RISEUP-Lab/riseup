"""Which way a demographics rung's AUROC points, through the experiment runner, on invented roots.

Pins two facts:

- **no sign or class flip**: when the positive class is planted older, the ``demographics`` rung's
  AUROC is clearly above one half, under folds dealt by class and under the unstratified hash rule;
- **a below-chance AUROC can be the data, not the code**: when every positive person has a negative
  partner of the same age and sex (a matched recruitment), age and sex say nothing about the class,
  yet a model that memorises per-person values scores each held-out person by their partner left in
  the fitting folds, of the other class, and its AUROC falls far below one half, stratified or not.

Every person holds one class for both their sessions (as on the real per-visit task); the root is
``tests/models/_episodic.py``'s, with invented ids and dates.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing.outcomes import splits
from riseup.run import experiment as runner
from tests.models import _episodic
from tests.preprocessing.outcomes.test_split_files import write_split

pytest.importorskip("sklearn")

N_PEOPLE = 40
N_FOLDS = 5
TASK = {**_episodic.TASK, "classes": {"unwell": ["unwell"], "well": ["well"]}}
RUNGS = {"demographics": {"model": "hgb", "params": {"max_iter": 100, "early_stopping": False},
                          "sources": ["demographics[age=age,sex=sex]"]}}


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    """Odd-numbered people unwell in both sessions, even-numbered well in both."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_episodic, "_states", lambda i: ("unwell", "unwell") if i % 2 else ("well", "well"))
        return _episodic.write_episodic_root(tmp_path_factory.mktemp("direction") / "root",
                                             n_people=N_PEOPLE, n_folds=N_FOLDS)


def _auroc(root, tmp_path, design: str, stratified: bool) -> float:
    ids = [f"ep{i:03d}" for i in range(N_PEOPLE)]
    unwell = np.array([i % 2 == 1 for i in range(N_PEOPLE)])
    rng = np.random.default_rng(3)
    if design == "planted":
        age = rng.integers(20, 50, N_PEOPLE).astype(float) + np.where(unwell, 20.0, 0.0)
        sex = rng.choice(["F", "M"], N_PEOPLE)
    else:  # matched: person 2k+1 (unwell) shares age and sex with person 2k (well)
        age = np.repeat(rng.integers(20, 70, N_PEOPLE // 2), 2).astype(float)
        sex = np.repeat(rng.choice(["F", "M"], N_PEOPLE // 2), 2)
    pd.DataFrame({"participant_id": pd.array(ids, dtype="string"), "age": age,
                  "sex": pd.array(sex, dtype="string")}).to_parquet(root / "participants.parquet", index=False)
    strata = {i: str(u) for i, u in zip(ids, unwell)} if stratified else None
    folds = splits.outer_folds(ids, n_folds=N_FOLDS, seed=11, strata=strata,
                               rule="hash" if strata is None else "dealt")
    for path in (root / "splits").glob("*"):
        path.unlink()
    write_split(root, pd.DataFrame({
        "participant_id": pd.array(ids, dtype="string"),
        "status": pd.array(["included"] * N_PEOPLE, dtype="string"),
        "pretrain_set": pd.array(["pretrain_held_out"] * N_PEOPLE, dtype="string"),
        "task_fold": pd.array([int(folds[i]) for i in ids], dtype="Int64"),
        "n_valid_days": pd.array([2 * _episodic.SESSION_DAYS] * N_PEOPLE, dtype="Int64"),
    }), name=_episodic.SPLIT)
    spec = _episodic.experiment_spec(tmp_path, rungs=RUNGS, task=TASK, name=f"{design}-{stratified}.json")
    assert runner.main(["--data-root", str(root), "--experiment", str(spec), "--overwrite"]) == 0
    results = pd.concat(pd.read_parquet(p) for p in (root / "analysis").glob("*/results.parquet"))
    for path in (root / "analysis").glob("*"):  # one analysis per call
        for f in path.iterdir():
            f.unlink()
        path.rmdir()
    pick = ((results["metric"] == "auroc") & (results["fold"] == "all") & (results["stratum"] == "all")
            & (results["analysis"] == "unmatched") & (results["rung"] == "demographics"))
    return float(results.loc[pick, "value"].item())


@pytest.mark.parametrize("stratified", [True, False], ids=["dealt-by-class", "hash"])
def test_a_planted_age_effect_scores_above_chance(template, tmp_path, stratified):
    assert _auroc(template, tmp_path, "planted", stratified) > 0.75


@pytest.mark.parametrize("stratified", [True, False], ids=["dealt-by-class", "hash"])
def test_matched_partners_drive_a_signal_free_rung_below_chance(template, tmp_path, stratified):
    assert _auroc(template, tmp_path, "matched", stratified) < 0.3
