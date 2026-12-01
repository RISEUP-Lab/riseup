"""The state task: its spec and its span units.

The spec's own fields are required and refused elsewhere; its units are spans: a scored start's hot span with
its anchor, and the runs of days cold in every ``cold_in`` labelling.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from riseup.models import schema as models_schema
from riseup.models.tasks import spec, units
from riseup.preprocessing import schema


#: A state task with invented settings.
STATE = {
    "task": "state", "labelling": "my_state",
    "classes": {"hot": ["hot_onset", "hot_return"], "cold": ["cold"]}, "positive_class": "hot",
    "cold_in": ["my_state", "other_state", "third_state"],
    "anchors": "my_state__anchors", "resumes": "my_state__resumes", "min_history_days": 30,
    "unit": {"epoch_length_s": 3600, "length": 1, "step_size": 1, "max_gap_days": 0, "anchor": "calendar",
             "day_start_hour": 6, "min_worn_hours": 10, "reset_after_days": 14},
    "split": "my_split", "representative": {"column": "subsample", "values": ["random"]},
}


def _with(**changes):
    raw = json.loads(json.dumps(STATE))
    for key, value in changes.items():
        if value is None:
            raw.pop(key, None)
        else:
            raw[key] = value
    return raw


def test_the_state_spec_loads_with_its_axes_pinned_and_hashes_its_own_fields():
    task = spec.load(STATE)
    assert task.novelty and task.kind == models_schema.NOVELTY and task.level == "episode"
    assert task.cold_class == "cold" and task.target_rule == "state_of_day"
    assert task.cold_in == ("my_state", "other_state", "third_state")   # a set, sorted
    record = task.to_dict()
    assert record["question"] == "novelty" and record["min_history_days"] == 30
    assert record["unit"]["day_start_hour"] == 6 and record["unit"]["reset_after_days"] == 14
    # No other task's unit dict gains the state task's fields.
    trait = spec.load({"task": "trait_supervised", "labelling": "d", "classes": {"a": ["a"], "b": ["b"]},
                       "positive_class": "a", "unit": {"epoch_length_s": 3600, "length": 7, "step_size": 7,
                                                       "max_gap_days": 1}, "split": "s"})
    assert set(trait.to_dict()["unit"]) == {"epoch_length_s", "length", "step_size", "max_gap_days", "anchor"}
    assert spec.load(_with(cold_in=list(reversed(STATE["cold_in"])))).spec_hash() == task.spec_hash()


@pytest.mark.parametrize("changes, message", [
    ({"anchors": None}, "missing required"),
    ({"resumes": None}, "missing required"),
    ({"min_history_days": None}, "missing required"),
    ({"min_history_days": 29}, "even"),
    ({"cold_in": ["other_state"]}, "not the task's own labelling"),
    ({"cold_in": []}, "non-empty"),
    ({"anchors": "my_state__resumes"}, "one file"),
    ({"classes": {"hot": ["hot_onset"], "cold": ["cold"], "x": ["y"]}}, "two"),
    ({"positive_class": "warm"}, "not one of the classes"),
    ({"unit": {**STATE["unit"], "epoch_length_s": 60}}, "hourly profile"),
    ({"unit": {**STATE["unit"], "length": 7}}, "pins it to 1"),
    ({"unit": {**STATE["unit"], "max_gap_days": 1}}, "pins it to 0"),
    ({"unit": {k: v for k, v in STATE["unit"].items() if k != "min_worn_hours"}}, "unit lacks"),
    ({"unit": {**STATE["unit"], "day_start_hour": 24}}, "0 to 23"),
    ({"unit": {**STATE["unit"], "context_days": 28}}, "reserved"),
    ({"level": "participant"}, "pins it to 'episode'"),
    ({"matched": True}, "refused for the state task"),
    ({"report_groups": {"g": ["cold"]}}, "refused for the state task"),
    ({"outputs": ["a"]}, "reserved"),
])
def test_a_state_spec_wrong_on_its_own_is_refused(changes, message):
    with pytest.raises(spec.TaskSpecError, match=message):
        spec.load(_with(**changes))


def _rows(spans):
    return pd.DataFrame({"participant_id": pd.array([s[0] for s in spans], dtype="string"),
                         "label_start": pd.to_datetime([s[1] for s in spans]),
                         "label_end": pd.to_datetime([s[2] for s in spans]),
                         "label_state": pd.array([s[3] for s in spans], dtype="string")})


def test_the_units_are_the_starts_and_the_runs_of_days_cold_in_every_file():
    task_rows = _rows([("p1", "2022-01-01", "2022-03-31", "cold"), ("p1", "2022-04-01", "2022-05-06", "hot_onset"),
                       ("p2", "2022-01-01", "2022-12-31", "cold")])
    other = _rows([("p1", "2022-02-01", "2022-02-28", "cold"), ("p1", "2022-03-10", "2022-04-20", "cold"),
                   ("p2", "2022-05-01", "2022-05-31", "hot"), ("p2", "2022-01-01", "2022-04-30", "cold")])
    folds = pd.Series([0, 1], index=["p1", "p2"], dtype="Int64")
    subsets = pd.Series(["task_fit", "task_evaluate"], index=["p1", "p2"], dtype="string")
    frame = pd.DataFrame({"participant_id": ["p1", "p2"], "subsample": ["random", "other"]})
    got = units.state_units(spec.load(STATE), task_rows=task_rows, cold_rows={"other_state": other}, hot_pre=30,
                            hot_post=5, task_folds=folds, task_sets=subsets, split_frame=frame)
    units.assert_state_units(got)
    hot = got.loc[got["kind"] == units.HOT].iloc[0]
    assert hot["anchor"] == pd.Timestamp("2022-05-01") and hot[models_schema.START_KEY] == "2022-05-01"
    cold = got.loc[got["kind"] == units.COLD, ["participant_id", "start", "end"]].astype(str).values.tolist()
    # p1: cold in both from 1 Feb to 28 Feb and 10 Mar to 31 Mar; p2: 1 Jan to 30 Apr (its May is hot elsewhere).
    assert cold == [["p1", "2022-02-01", "2022-02-28"], ["p1", "2022-03-10", "2022-03-31"],
                    ["p2", "2022-01-01", "2022-04-30"]]
    assert got.groupby("participant_id")["representative"].first().to_dict() == {"p1": True, "p2": False}
    counts = units.state_counts(got).set_index("task_set")
    assert counts.loc["task_fit", "n_starts"] == 1 and counts.loc["task_evaluate", "n_cold_days"] == 120


def test_a_hot_span_off_its_window_is_refused():
    rows = _rows([("p1", "2022-04-01", "2022-06-01", "hot_onset")])
    with pytest.raises(units.UnitsRefused, match="hot_pre"):
        units.state_starts(rows, ["hot_onset"], hot_pre=30, hot_post=5)


def test_the_gate_refuses_a_cold_span_with_an_anchor():
    task_rows = _rows([("p1", "2022-01-01", "2022-01-31", "cold")])
    folds = pd.Series([0], index=["p1"], dtype="Int64")
    got = units.state_units(spec.load(STATE), task_rows=task_rows, cold_rows={}, hot_pre=30, hot_post=5,
                            task_folds=folds, task_sets=None, split_frame=pd.DataFrame(
                                {"participant_id": ["p1"], "subsample": ["random"]}))
    got.loc[0, "anchor"] = pd.Timestamp("2022-01-15")
    with pytest.raises(schema.SchemaError, match="no cold one"):
        units.assert_state_units(got)
