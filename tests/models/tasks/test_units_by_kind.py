"""The units seam per target kind: one observation grid,
the target joined per kind, the windows without a target kept where the preset says so, and a value task's
permutation.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from riseup.models import experiment as ex
from riseup.models.tasks import spec, units
from riseup.preprocessing import schema
from tests.models.tasks._frames import folds, hourly_coverage, split_frame

UNIT = {"epoch_length_s": 3600, "length": 7, "step_size": 7, "max_gap_days": 1}
VALUE = {"task": "trait_supervised", "target_kind": "value", "labelling": "score", "labelling_mode": "session",
         "level": "session", "unit": UNIT, "split": "s1"}


def _two_sessions():
    """p1 recorded in two sessions; p2 and p3 in one each; one session (p3's) has no value."""
    first = hourly_coverage({"p1": [("2026-01-05", "2026-02-02")], "p2": [("2026-01-05", "2026-02-02")],
                             "p3": [("2026-01-05", "2026-02-02")]})
    second = hourly_coverage({"p1": [("2026-03-02", "2026-03-30")]}).assign(session_id="ses-2")
    coverage = pd.concat([first, second], ignore_index=True).astype(first.dtypes.to_dict())
    rows = pd.DataFrame({"participant_id": pd.array(["p1", "p1", "p2"], dtype=schema.ID_DTYPE),
                         "session_id": pd.array(["ses-1", "ses-2", "ses-1"], dtype=schema.ID_DTYPE),
                         "label_value": np.array([12.0, 3.0, 20.0])})
    return coverage, rows, {"p1": 0, "p2": 1, "p3": 1}


def _build(task, coverage, rows, assignment):
    return units.build_units(task, coverage=coverage, label_rows=rows, task_folds=folds(assignment),
                             split_frame=split_frame(assignment), deployment_regime="episodic")


def test_a_value_spec_reads_as_a_regression_task_and_refuses_class_fields():
    task = spec.load(VALUE)
    assert (task.target_kind, task.kind, task.target_rule, task.class_names) == ("value", "regression",
                                                                                 "value_of_unit", ())
    assert task.to_dict()["target_kind"] == "value"
    # The resolved form loads again (a kept task), and is the same question.
    assert spec.load({**task.to_dict(), "task": "trait_supervised"}).spec_hash() == task.spec_hash()
    for field, value in (("classes", {"a": ["a"], "b": ["b"]}), ("positive_class", "a"),
                         ("report_groups", {"g": ["a"]}), ("matched", True)):
        with pytest.raises(spec.TaskSpecError, match="about classes"):
            spec.load({**VALUE, field: value})
    with pytest.raises(spec.TaskSpecError, match="makes classes targets"):
        spec.load({**VALUE, "target_rule": "whole_unit_in_one_state"})
    with pytest.raises(spec.TaskSpecError, match="session-mode"):
        spec.load({**VALUE, "labelling_mode": "span"})
    with pytest.raises(spec.TaskSpecError, match="level 'participant'"):
        spec.load({**VALUE, "level": "participant"})
    with pytest.raises(spec.TaskSpecError, match="reserved, not built"):
        spec.load({**VALUE, "target_kind": "order"})
    # A classes spec's hash is as it was: target_kind is written only off the default.
    classes = {k: v for k, v in VALUE.items() if k != "target_kind"}
    classes.update(classes={"a": ["x"], "b": ["y"]}, positive_class="a", target_rule="whole_unit_in_one_state")
    assert "target_kind" not in spec.load(classes).to_dict()


def test_every_unit_of_a_labelled_session_takes_its_value():
    coverage, rows, assignment = _two_sessions()
    got = _build(spec.load(VALUE), coverage, rows, assignment)
    assert list(got.columns) == units.units_columns("value")
    units.assert_units(got, matched=False, level="session", task_folds=folds(assignment), target_kind="value")
    held = got.groupby(["participant_id", "session_id"], observed=True)["target_value"].agg(["min", "max", "size"])
    assert held.loc[("p1", "ses-1"), "min"] == held.loc[("p1", "ses-1"), "max"] == 12.0
    assert held.loc[("p1", "ses-2"), "min"] == 3.0 and held.loc[("p2", "ses-1"), "min"] == 20.0
    assert "p3" not in set(got["participant_id"])  # a session with no value gives no unit
    counts = units.value_counts(got, level="session")
    assert "target" not in counts.columns and int(counts["n_units"].sum()) == len(got)
    assert units.constant_value_parts(got, level="session", by="outer_fold") == [1]  # part 1 holds p2's one value


def test_a_preset_keeping_untargeted_windows_keeps_them_with_null_targets():
    """Whether a window without a target stays a unit is the preset's setting (the state preset keeps)."""
    coverage, rows, assignment = _two_sessions()
    kept = dataclasses.replace(spec.load(VALUE), task="state")
    got = _build(kept, coverage, rows, assignment)
    assert "p3" in set(got["participant_id"]) and got.loc[got["participant_id"] == "p3", "target_value"].isna().all()
    units.assert_units(got, matched=False, level="session", target_kind="value", untargeted=True)
    with pytest.raises(schema.SchemaError, match="nulls"):
        units.assert_units(got, matched=False, level="session", target_kind="value")


def test_the_observation_grid_is_the_one_grid():
    coverage, _, assignment = _two_sessions()
    unit = spec.load(VALUE).unit
    everyone = units.observation_grid(coverage, unit, participant_ids=None, deployment_regime="episodic")
    some = units.observation_grid(coverage, unit, participant_ids=["p1"], deployment_regime="episodic")
    pd.testing.assert_frame_equal(units.unit_grid(coverage, unit, deployment_regime="episodic"), everyone)
    assert set(some["participant_id"]) == {"p1"} and len(some) < len(everyone)


def test_a_value_tasks_permutation_moves_whole_people_within_their_part():
    """A value task's control moves whole people (``permute_targets``), not each session's
    value on its own. p1 varies and is alone in its part: it keeps its own values."""
    coverage, rows, assignment = _two_sessions()
    got = _build(spec.load(VALUE), coverage, rows, assignment)
    drawn = ex.permute_targets(got, seed=0, within="outer_fold", target_kind="value", level="session")
    key = ["participant_id", "session_id"]
    for frame in (got, drawn):  # one value per session, every unit of it
        assert (frame.groupby(key, observed=True)["target_value"].nunique() == 1).all()
    for part, mine in got.groupby("outer_fold"):  # each part keeps its values
        before = sorted(mine.drop_duplicates(key)["target_value"])
        after = sorted(drawn.loc[drawn["outer_fold"] == part].drop_duplicates(key)["target_value"])
        assert before == after
    assert list(drawn.drop(columns="target_value").columns) == list(got.drop(columns="target_value").columns)
    with pytest.raises(ValueError, match="level"):
        ex.permute_targets(got, seed=0, within="outer_fold", target_kind="value")
