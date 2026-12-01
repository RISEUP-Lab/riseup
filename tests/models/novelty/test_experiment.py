"""``models.novelty.experiment``: a state task's single-split check, the
plan's counts per task set, and the task sets' names read from the outcome contract."""

from __future__ import annotations

import ast
import types
from pathlib import Path

import pandas as pd
import pytest

from riseup.models import schema
from riseup.models.experiment import ExperimentError
from riseup.models.novelty import experiment as novelty_experiment
from riseup.models.tasks import spec, units
from riseup.preprocessing.outcomes import splits
from tests.models.tasks.test_state_task import STATE


def _rows(spans):
    return pd.DataFrame({"participant_id": pd.array([s[0] for s in spans], dtype="string"),
                         "label_start": pd.to_datetime([s[1] for s in spans]),
                         "label_end": pd.to_datetime([s[2] for s in spans]),
                         "label_state": pd.array([s[3] for s in spans], dtype="string")})


def _task(task_sets):
    """A state task on two people, p1 holding a start: its units over a split with or without task sets."""
    task_rows = _rows([("p1", "2022-01-01", "2022-03-31", "cold"), ("p1", "2022-04-01", "2022-05-06", "hot_onset"),
                       ("p2", "2022-01-01", "2022-12-31", "cold")])
    folds = pd.Series([0, 1], index=["p1", "p2"], dtype="Int64")
    frame = pd.DataFrame({"participant_id": ["p1", "p2"], "subsample": ["random", "random"]})
    got = units.state_units(spec.load(STATE), task_rows=task_rows, cold_rows={}, hot_pre=30, hot_post=5,
                            task_folds=folds, task_sets=task_sets, split_frame=frame)
    units.assert_state_units(got)
    return types.SimpleNamespace(units=got, spec=types.SimpleNamespace(split="v1"))


def test_a_split_without_task_sets_is_refused_for_that_reason_naming_the_remedy():
    task = _task(None)
    # The column is always there: a split without subsets leaves every unit's subset null.
    assert units.TASK_SET_COLUMN in task.units.columns and task.units[units.TASK_SET_COLUMN].isna().all()
    with pytest.raises(ExperimentError, match=r"has no task sets.*--add-subsets"):
        novelty_experiment.check_single_split(task, ("task_fit", "task_select"))


def test_a_split_with_task_sets_is_checked_for_its_starts_and_cold_days():
    task = _task(pd.Series(["task_select", "task_evaluate"], index=["p1", "p2"], dtype="string"))
    with pytest.raises(ExperimentError) as caught:
        novelty_experiment.check_single_split(task, ("task_fit", "task_select"))
    assert "no scored start in task_evaluate" in str(caught.value)
    assert "no task sets" not in str(caught.value)


def test_the_plans_cold_years_are_the_core_cold_days_over_the_person_year_the_contract_defines():
    task = _task(pd.Series(["task_select", "task_evaluate"], index=["p1", "p2"], dtype="string"))
    got = novelty_experiment.counts(task.units).set_index("task_set")
    cold = task.units.loc[task.units["kind"] == schema.STATE_COLD]
    days = ((cold["end"] - cold["start"]).dt.days + 1).groupby(cold[units.TASK_SET_COLUMN].astype(str)).sum()
    assert days["task_evaluate"] == 365
    for subset, n_days in days.items():
        assert got.loc[subset, "control_cold_years"] == n_days / schema.PERSON_YEAR_DAYS


def test_the_novelty_path_reads_the_task_sets_names_from_the_outcome_contract():
    riseup_root = Path(novelty_experiment.__file__).resolve().parents[2]
    found = []
    for path in (riseup_root / "models" / "novelty" / "experiment.py", riseup_root / "experiments" / "novelty.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        docstrings = {id(node.value) for node in ast.walk(tree) if isinstance(node, ast.Expr)}
        found += [f"{path.name}:{node.lineno} {node.value!r}" for node in ast.walk(tree)
                  if isinstance(node, ast.Constant) and id(node) not in docstrings and node.value in splits.TASK_SETS]
    assert not found, f"task set names spelled instead of read from splits.TASK_SETS: {found}"
