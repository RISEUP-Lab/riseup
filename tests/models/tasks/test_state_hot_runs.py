"""The state task reading hot runs (``"hot_runs": true``): a scored start's hot days as runs, each anchored on the
first event of the task's ``anchors`` file after it.

A start's window is ``[s - H, s - 1]`` and its hot days the window's ready days, so one run for a short window and
possibly two for a long one, with a silence between. The record day ``s`` (the anchor) is not hot. A task
without ``hot_runs`` reads whole windows exactly as before (``test_state_task.py``).
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from riseup.models import schema as models_schema
from riseup.models.tasks import spec, units
from riseup.preprocessing import schema

#: A state task reading hot runs, with invented settings.
STATE = {
    "task": "state", "labelling": "my_state",
    "classes": {"hot": ["hot_onset", "hot_return"], "cold": ["cold"]}, "positive_class": "hot",
    "cold_in": ["my_state"], "anchors": "my_state__anchors", "resumes": "my_state__resumes",
    "min_history_days": 56, "hot_runs": True,
    "unit": {"epoch_length_s": 3600, "length": 1, "step_size": 1, "max_gap_days": 0, "anchor": "calendar",
             "day_start_hour": 12, "min_worn_hours": 10, "reset_after_days": 28},
    "split": "my_split", "representative": {"column": "subsample", "values": ["random"]},
}

#: The record day of every start below: 1 June 2023. A 90-day window is 3 March to 31 May 2023, a 180-day one
#: 3 December 2022 to 31 May 2023.
S = "2023-06-01"


def _with(**changes):
    raw = json.loads(json.dumps(STATE))
    for key, value in changes.items():
        if value is None:
            raw.pop(key, None)
        else:
            raw[key] = value
    return raw


def _rows(spans):
    return pd.DataFrame({"participant_id": pd.array([s[0] for s in spans], dtype="string"),
                         "label_start": pd.to_datetime([s[1] for s in spans]),
                         "label_end": pd.to_datetime([s[2] for s in spans]),
                         "label_state": pd.array([s[3] for s in spans], dtype="string")})


def _events(days, state="known"):
    return _rows([(pid, day, day, state) for pid, day in days])


def _units(task_rows, anchors, *, hot_pre, hot_post=0, people=("p1",)):
    folds = pd.Series([1] * len(people), index=list(people), dtype="Int64")
    subsets = pd.Series(["task_select"] * len(people), index=list(people), dtype="string")
    frame = pd.DataFrame({"participant_id": list(people), "subsample": ["random"] * len(people)})
    return units.state_units(spec.load(STATE), task_rows=task_rows, cold_rows={}, hot_pre=hot_pre,
                             hot_post=hot_post, task_folds=folds, task_sets=subsets, split_frame=frame,
                             anchors=anchors)


def _hot_days(got: pd.DataFrame) -> dict[tuple[str, str], int]:
    """A start's hot days, read as the union over its hot rows of ``[start, min(end, anchor - 1)]``."""
    hot = got.loc[got["kind"] == units.HOT]
    out: dict[tuple[str, str], set] = {}
    for _, row in hot.iterrows():
        last = min(row["end"], row["anchor"] - pd.Timedelta(1, "D"))
        out.setdefault((row["participant_id"], row[models_schema.START_KEY]), set()).update(
            pd.date_range(row["start"], last, freq="D"))
    return {key: len(days) for key, days in out.items()}


# --- the spec --------------------------------------------------------------------------------------------------------


def test_hot_runs_is_recorded_only_when_true_so_no_whole_window_task_moves_its_hash():
    runs = spec.load(STATE)
    windows = spec.load(_with(hot_runs=None))
    assert runs.hot_runs and not windows.hot_runs
    assert runs.to_dict()["hot_runs"] is True and "hot_runs" not in windows.to_dict()
    assert spec.load(_with(hot_runs=False)).spec_hash() == windows.spec_hash() != runs.spec_hash()


@pytest.mark.parametrize("value", ["yes", 1, None])
def test_hot_runs_is_true_or_false(value):
    raw = _with()
    raw["hot_runs"] = value
    with pytest.raises(spec.TaskSpecError, match="hot_runs must be true or false"):
        spec.load(raw)


def test_hot_runs_belongs_to_the_state_task():
    trait = {"task": "trait_supervised", "labelling": "d", "classes": {"a": ["a"], "b": ["b"]}, "positive_class": "a",
             "unit": {"epoch_length_s": 3600, "length": 7, "step_size": 7, "max_gap_days": 1}, "split": "s",
             "hot_runs": True}
    with pytest.raises(spec.TaskSpecError, match="belong to the state task"):
        spec.load(trait)


# --- the units -------------------------------------------------------------------------------------------------------


def test_a_90_day_window_with_a_run_of_45_days_is_one_start_anchored_on_the_record_day():
    task_rows = _rows([("p1", "2022-06-01", "2022-11-30", "cold"), ("p1", "2023-04-17", "2023-05-31", "hot_onset")])
    got = _units(task_rows, _events([("p1", S)]), hot_pre=90)
    units.assert_state_units(got, hot_runs=True)
    hot = got.loc[got["kind"] == units.HOT]
    assert len(hot) == 1
    row = hot.iloc[0]
    assert (row["start"], row["end"]) == (pd.Timestamp("2023-04-17"), pd.Timestamp("2023-05-31"))
    assert row["anchor"] == pd.Timestamp(S) and row[models_schema.START_KEY] == S
    assert (row["hot_pre"], row["hot_post"]) == (90, 0)
    assert _hot_days(got) == {("p1", S): 45}
    assert units.state_counts(got).set_index("task_set").loc["task_select", "n_starts"] == 1


def test_a_180_day_window_with_two_runs_and_a_silence_between_is_one_start():
    # 3 Dec 2022 to 31 Jan 2023 (60 days), February silent, 3 Mar to 31 May 2023 (90 days).
    task_rows = _rows([("p1", "2022-06-01", "2022-11-30", "cold"), ("p1", "2022-12-03", "2023-01-31", "hot_onset"),
                       ("p1", "2023-03-03", "2023-05-31", "hot_onset")])
    got = _units(task_rows, _events([("p1", S)]), hot_pre=180)
    units.assert_state_units(got, hot_runs=True)
    hot = got.loc[got["kind"] == units.HOT]
    assert hot[["start", "end"]].astype(str).values.tolist() == [["2022-12-03", "2023-01-31"],
                                                                 ["2023-03-03", "2023-05-31"]]
    assert set(hot[models_schema.START_KEY]) == {S} and set(hot["anchor"]) == {pd.Timestamp(S)}
    assert _hot_days(got) == {("p1", S): 150}
    counts = units.state_counts(got).set_index("task_set")
    assert counts.loc["task_select", "n_starts"] == 1   # one start, however many runs
    # The whole-window reading refuses these rows: the wrong reading never passes.
    with pytest.raises(schema.SchemaError, match="start \\+ hot_pre"):
        units.assert_state_units(got)


def test_a_start_after_the_record_ends_is_anchored_on_a_known_with_no_over():
    # The record ends 28 May 2023 and the start is 1 June: its hot days end with the record, and the anchors file
    # holds a known on 1 June with no resumes event beside it.
    task_rows = _rows([("p1", "2022-06-01", "2022-11-30", "cold"), ("p1", "2023-03-03", "2023-05-28", "hot_return")])
    got = _units(task_rows, _events([("p1", "2022-01-10"), ("p1", S)]), hot_pre=90)
    units.assert_state_units(got, hot_runs=True)
    row = got.loc[got["kind"] == units.HOT].iloc[0]
    assert row["anchor"] == pd.Timestamp(S) and row["label_state"] == "hot_return"
    assert _hot_days(got) == {("p1", S): 87}


def test_each_run_takes_the_first_event_after_it_and_people_are_kept_apart():
    task_rows = _rows([("p1", "2023-04-17", "2023-05-31", "hot_onset"), ("p2", "2023-01-01", "2023-01-20", "hot_onset")])
    anchors = _events([("p1", "2023-09-01"), ("p1", S), ("p2", S), ("p2", "2023-01-25")])
    got = _units(task_rows, anchors, hot_pre=90, people=("p1", "p2"))
    hot = got.loc[got["kind"] == units.HOT].set_index("participant_id")
    assert hot.loc["p1", "anchor"] == pd.Timestamp(S) and hot.loc["p2", "anchor"] == pd.Timestamp("2023-01-25")


def test_a_run_touching_the_record_day_is_refused():
    task_rows = _rows([("p1", "2023-04-17", S, "hot_onset")])
    with pytest.raises(units.UnitsRefused, match=r"1 hot run\(s\) hold a day of the anchors file \(p1 2023-04-17"):
        _units(task_rows, _events([("p1", S)]), hot_pre=90)


def test_a_run_with_no_event_after_it_is_refused():
    task_rows = _rows([("p1", "2023-04-17", "2023-05-31", "hot_onset")])
    with pytest.raises(units.UnitsRefused, match=r"1 hot run\(s\) have no event of the anchors file after them"):
        _units(task_rows, _events([("p1", "2023-01-01")]), hot_pre=90)
    with pytest.raises(units.UnitsRefused, match="no event of the anchors file"):
        _units(task_rows, _events([]), hot_pre=90)


def test_a_run_starting_before_its_window_is_refused():
    task_rows = _rows([("p1", "2023-02-01", "2023-05-31", "hot_onset")])
    with pytest.raises(units.UnitsRefused, match=r"start before their anchor − 90 days \(p1 2023-02-01\.\.2023-05-31"):
        _units(task_rows, _events([("p1", S)]), hot_pre=90)


def test_the_runs_of_one_start_carry_one_hot_state():
    task_rows = _rows([("p1", "2022-12-03", "2023-01-31", "hot_onset"), ("p1", "2023-03-03", "2023-05-31", "hot_return")])
    with pytest.raises(units.UnitsRefused, match="another hot state"):
        _units(task_rows, _events([("p1", S)]), hot_pre=180)


def test_a_hot_window_with_days_after_the_anchor_is_refused():
    task_rows = _rows([("p1", "2023-04-17", "2023-05-31", "hot_onset")])
    with pytest.raises(units.UnitsRefused, match=r"\[H, 0\].*\[90, 7\]"):
        _units(task_rows, _events([("p1", S)]), hot_pre=90, hot_post=7)


def test_anchors_are_passed_exactly_when_the_task_reads_runs():
    task_rows = _rows([("p1", "2023-04-17", "2023-05-31", "hot_onset")])
    with pytest.raises(ValueError, match="pass anchors="):
        _units(task_rows, None, hot_pre=90)
    folds = pd.Series([1], index=["p1"], dtype="Int64")
    with pytest.raises(ValueError, match="read only by a task reading hot runs"):
        units.state_units(spec.load(_with(hot_runs=None)), task_rows=task_rows, cold_rows={}, hot_pre=90, hot_post=0,
                          task_folds=folds, task_sets=None, split_frame=pd.DataFrame({"participant_id": ["p1"], "subsample": ["random"]}),
                          anchors=_events([("p1", S)]))


# --- the gate --------------------------------------------------------------------------------------------------------


def _built():
    task_rows = _rows([("p1", "2022-06-01", "2022-11-30", "cold"), ("p1", "2022-12-03", "2023-01-31", "hot_onset"),
                       ("p1", "2023-03-03", "2023-05-31", "hot_onset")])
    return _units(task_rows, _events([("p1", S)]), hot_pre=180)


def _hot_row(got, n=0):
    return got.index[got["kind"] == units.HOT][n]


def test_the_gate_refuses_a_run_holding_its_anchor_day():
    got = _built()
    got.loc[_hot_row(got, 1), "end"] = pd.Timestamp(S)
    with pytest.raises(schema.SchemaError, match="anchor day is not hot"):
        units.assert_state_units(got, hot_runs=True)


def test_the_gate_refuses_a_run_before_its_window():
    got = _built()
    got.loc[_hot_row(got, 0), "start"] = pd.Timestamp("2022-12-01")
    with pytest.raises(schema.SchemaError, match=r"\[anchor - hot_pre, anchor - 1\]"):
        units.assert_state_units(got, hot_runs=True)


def test_the_gate_refuses_runs_of_one_start_disagreeing():
    got = _built()
    got.loc[_hot_row(got, 0), "label_state"] = "hot_return"
    with pytest.raises(schema.SchemaError, match="share its anchor"):
        units.assert_state_units(got, hot_runs=True)
    got = _built()
    got.loc[_hot_row(got, 0), models_schema.START_KEY] = "2023-05-31"
    with pytest.raises(schema.SchemaError, match="start_key is its anchor's date"):
        units.assert_state_units(got, hot_runs=True)


def test_the_gate_refuses_a_run_with_days_after_the_anchor():
    got = _built()
    got["hot_post"] = got["hot_post"].where(got["kind"] != units.HOT, 7).astype("Int64")
    with pytest.raises(schema.SchemaError, match="hot_post is 0"):
        units.assert_state_units(got, hot_runs=True)


def test_the_runs_reading_refuses_whole_windows():
    # A whole window ends hot_post days after its anchor, so the runs reading refuses it.
    task_rows = _rows([("p1", "2023-03-03", "2023-06-01", "hot_onset")])
    folds = pd.Series([1], index=["p1"], dtype="Int64")
    got = units.state_units(spec.load(_with(hot_runs=None)), task_rows=task_rows, cold_rows={}, hot_pre=90,
                            hot_post=0, task_folds=folds, task_sets=None,
                            split_frame=pd.DataFrame({"participant_id": ["p1"], "subsample": ["random"]}))
    units.assert_state_units(got)
    with pytest.raises(schema.SchemaError, match="anchor day is not hot"):
        units.assert_state_units(got, hot_runs=True)
