"""The state task reads a label file only when its days start at the task's hour (``tasks.support.day_start_hour``).

A state task's days start at ``unit.day_start_hour`` and are dated by the day they end; a label file's catalogue
entry says at which hour its days start (``parameters.day_start_hour``). The two must agree for every file the task
reads: its labelling, each ``cold_in`` labelling, the ``anchors`` and ``resumes`` events, and each reading with the
``anchors`` file of its family. A file at another hour, with no hour, or with a value that is not a whole hour
from 0 to 23 is refused, naming the file. ``check_root`` reports a file with no hour, with no spec to compare.

The root is invented: two people (``p1`` a case, ``c1`` cold throughout), the task's file ``my_state`` with its
events, a second ``cold_in`` file ``my_other``, and a reading ``their_state`` of another family with its own
``anchors`` file.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from riseup.models.tasks import spec, support
from riseup.preprocessing.io import canonical
from riseup.preprocessing.outcomes import labels, split_files
from riseup.preprocessing.outcomes import splits as split_rules

#: The task's hour; every file below records it unless a test says otherwise.
HOUR = 6
#: An entry with no hour at all.
ABSENT = object()

STATE = {
    "task": "state", "labelling": "my_state",
    "classes": {"hot": ["hot_onset"], "cold": ["cold"]}, "positive_class": "hot",
    "cold_in": ["my_state", "my_other"], "anchors": "my_state__anchors", "resumes": "my_state__resumes",
    "min_history_days": 30,
    "unit": {"epoch_length_s": 3600, "length": 1, "step_size": 1, "max_gap_days": 0, "anchor": "calendar",
             "day_start_hour": HOUR, "min_worn_hours": 10, "reset_after_days": 14},
    "split": "my_split", "representative": {"column": "subsample", "values": ["random"]},
}

#: Every file the task, and its reading of ``their_state``, reads: (name, the role a refusal names it in).
READ = [("my_state", "the task's labelling"), ("my_other", "cold_in"), ("my_state__anchors", "anchors"),
        ("my_state__resumes", "resumes"), ("their_state", "a reading"),
        ("their_state__anchors", "the anchors of reading 'their_state'")]


def _spans(spans) -> pd.DataFrame:
    return pd.DataFrame({"participant_id": pd.array([s[0] for s in spans], dtype="string"),
                         "label_start": pd.to_datetime([s[1] for s in spans]),
                         "label_end": pd.to_datetime([s[2] for s in spans]),
                         "label_state": pd.array([s[3] for s in spans], dtype="string")})


def _parameters(hour, **more) -> dict:
    return {**more, **({} if hour is ABSENT else {"day_start_hour": hour})}


def _files(hours: dict[str, object]) -> list[tuple[str, pd.DataFrame, dict, bool]]:
    """Every label file: (name, rows, entry, one-day spans), each file's hour ``HOUR`` unless ``hours`` says."""
    hour = lambda name: hours.get(name, HOUR)  # noqa: E731
    # p1: hot from 1 April to 6 May 2022 around a record on 1 May (hot window [30, 5]); cold before.
    state_rows = _spans([("p1", "2022-01-01", "2022-03-31", "cold"), ("p1", "2022-04-01", "2022-05-06", "hot_onset"),
                         ("c1", "2022-01-01", "2022-12-31", "cold")])
    hot_entry = lambda family, name: {  # noqa: E731
        "family": family, "task": "state", "parameters": _parameters(hour(name), hot={"default": [30, 5]}),
        "selections": {"primary": {"states": ["hot_onset"]}}, "control_states": ["cold"]}
    events_entry = lambda family, role, name: {  # noqa: E731
        "family": family, "task": "state", labels.EVENTS_ROLE_KEY: role, "parameters": _parameters(hour(name))}
    known = _spans([("p1", "2022-05-01", "2022-05-01", "known")])
    return [
        ("my_state", state_rows, hot_entry("mine", "my_state"), False),
        ("my_other", _spans([("p1", "2022-01-01", "2022-12-31", "cold"), ("c1", "2022-01-01", "2022-12-31", "cold")]),
         {"family": "other", "task": "state", "parameters": _parameters(hour("my_other")),
          "control_states": ["cold"]}, False),
        ("my_state__anchors", known, events_entry("mine", "anchors", "my_state__anchors"), True),
        ("my_state__resumes", _spans([("p1", "2022-07-01", "2022-07-01", "over")]),
         events_entry("mine", "resumes", "my_state__resumes"), True),
        ("their_state", state_rows, hot_entry("theirs", "their_state"), False),
        ("their_state__anchors", known, events_entry("theirs", "anchors", "their_state__anchors"), True),
    ]


def _root(tmp_path: Path, **hours) -> Path:
    """The root, its files at ``HOUR`` but those ``hours`` names (``ABSENT`` for an entry with no hour)."""
    root = tmp_path / "root"
    root.mkdir(parents=True)
    (root / "dataset_description.json").write_text(
        json.dumps({"TabularFileFormat": "parquet", "DeploymentRegime": "continuous"}), encoding="utf-8",
        newline="\n")
    for table, stem in (("epochs", "epoch_3600s"), ("coverage", "coverage_3600s")):
        directory = root / "wearables" / table
        directory.mkdir(parents=True)
        pd.DataFrame({"participant_id": ["p1"]}).to_parquet(directory / f"{stem}.parquet")
    assert canonical.canonical_table_state(root, "coverage", epoch_length_s=3600) == canonical.STATE_COMPLETE
    for name, rows, entry, one_day in _files(hours):
        labels.write_label_file(root, name, rows, mode="span", entry=entry, one_day_spans=one_day)
    frame = pd.DataFrame({"participant_id": pd.array(["p1", "c1"], dtype="string"),
                          "pretrain_set": pd.array(["pretrain_held_out"] * 2, dtype="string"),
                          "task_set": pd.array(["task_select", "task_evaluate"], dtype="string"),
                          "task_fold": pd.array([1, 0], dtype="Int64"),
                          "subsample": pd.array(["other", "random"], dtype="string")})
    split_files.freeze_split(root, "my_split", frame, provenance={"drawn_by": "by hand"},
                             task_sets=split_rules.TWO_TASK_SETS)
    return root


def _task(**unit) -> spec.TaskSpec:
    return spec.load({**STATE, "unit": {**STATE["unit"], **unit}})


def _read(root: Path, task: spec.TaskSpec):
    """Build the task and read ``their_state`` as a reading of it: every file of :data:`READ`."""
    built = support.build_task(root, task)
    return built, support.reading_starts(root, built, "their_state")


def test_every_file_at_the_tasks_hour_builds_and_reads(tmp_path):
    built, (starts, known) = _read(_root(tmp_path), _task())
    assert built.record()["hot_window"] == [30, 5]
    assert set(built.record()["cold_in_versions"]) == {"my_state", "my_other"}
    assert starts["participant_id"].astype(str).tolist() == ["p1"] and known is not None


def test_another_hour_is_refused_for_the_task_too(tmp_path):
    """Files at noon, a task at 6: every label would be read a day off for some hours of the day."""
    root = _root(tmp_path, **{name: 12 for name, _ in READ})
    with pytest.raises(support.NotSupported, match=r"'my_state' \(the task's labelling\).*hour 12.*hour 6"):
        _read(root, _task())
    _read(root, _task(day_start_hour=12))  # the same files, read by a task at their hour


@pytest.mark.parametrize("name, role", READ)
def test_a_file_at_another_hour_is_refused_naming_it_its_role_and_both_hours(tmp_path, name, role):
    root = _root(tmp_path, **{name: 0})
    with pytest.raises(support.NotSupported, match=rf"'{name}' \({role}\) dates days that start at hour 0 .*"
                                                   rf"the task's days start at hour {HOUR}"):
        _read(root, _task())


@pytest.mark.parametrize("name, role", READ)
def test_a_file_with_no_hour_is_refused(tmp_path, name, role):
    """No default, since a default would move every label of a file at another hour by a day."""
    root = _root(tmp_path, **{name: ABSENT})
    with pytest.raises(support.NotSupported, match=rf"'{name}''s catalogue entry gives no parameters.day_start_hour"):
        _read(root, _task())


@pytest.mark.parametrize("name, role", READ)
@pytest.mark.parametrize("value", [24, True, "12", -1, 6.0])
def test_a_file_whose_hour_is_not_a_whole_hour_is_refused(tmp_path, name, role, value):
    root = _root(tmp_path, **{name: value})
    with pytest.raises(support.NotSupported, match=rf"'{name}''s catalogue entry gives parameters.day_start_hour "
                                                   rf"{value!r}, and a day start hour is a whole hour, 0 to 23"):
        _read(root, _task())


def test_the_reader_alone():
    assert support.day_start_hour({"parameters": {"day_start_hour": 0}}, "f") == 0
    assert support.day_start_hour({"parameters": {"day_start_hour": 23}}, "f") == 23
    for entry in (None, {}, {"parameters": None}, {"parameters": []}, {"parameters": {"hot": {"default": [1, 0]}}}):
        with pytest.raises(support.NotSupported, match="no parameters.day_start_hour"):
            support.day_start_hour(entry, "f")


def test_check_root_reports_a_state_file_with_no_hour_or_a_bad_one(tmp_path):
    root = _root(tmp_path, my_state=ABSENT, their_state=24)
    row = support.check_root(root).set_index(["labelling", "task"])
    assert not row.loc[("my_state", "state"), "supported"]
    assert "parameters.day_start_hour" in row.loc[("my_state", "state"), "reason"]
    assert not row.loc[("their_state", "state"), "supported"]
    assert "whole hour" in row.loc[("their_state", "state"), "reason"]
    # With no spec, an hour is compared with nothing: a file at any whole hour is offered.
    other = _root(tmp_path / "other", my_state=0)
    assert support.check_root(other).set_index(["labelling", "task"]).loc[("my_state", "state"), "supported"]
