"""Small in-memory frames for the task-layer tests: coverage, label rows, folds, a split, matched sets."""

from __future__ import annotations

import pandas as pd

from riseup.preprocessing import schema
from riseup.preprocessing.tables import coverage as coverage_table

HOURLY = 3600

PRIMARY = {
    "task": "trait_supervised",
    "labelling": "depressive_trait",
    "classes": {"case": ["present"], "control": ["control_b", "control_a"]},
    "positive_class": "case",
    "target_rule": "whole_unit_in_one_state",
    "unit": {"epoch_length_s": HOURLY, "length": 7, "step_size": 7, "max_gap_days": 1},
    "split": "study_v1",
}


def hourly_coverage(recordings: dict[str, list[tuple[str, str]]]) -> pd.DataFrame:
    """Coverage rows of hourly epochs recorded over ``[start, end)`` ranges, per participant."""
    frames = []
    for pid, ranges in recordings.items():
        for start, end in ranges:
            ts = pd.date_range(start, end, freq="h", inclusive="left")
            frames.append(pd.DataFrame({"participant_id": pid, "session_id": "ses-1", "timestamp": ts}))
    epochs = pd.concat(frames, ignore_index=True)
    epochs["participant_id"] = epochs["participant_id"].astype(schema.ID_DTYPE)
    epochs["session_id"] = epochs["session_id"].astype(schema.ID_DTYPE)
    return coverage_table.build_coverage_table(epochs, HOURLY)


def label_rows(spans: list[tuple[str, str, str, str]]) -> pd.DataFrame:
    """Span-mode label rows from ``(participant_id, first_day, last_day, state)``, both days included."""
    frame = pd.DataFrame(spans, columns=["participant_id", "label_start", "label_end", "label_state"])
    return frame.astype({"participant_id": schema.ID_DTYPE, "label_start": "datetime64[ns]",
                         "label_end": "datetime64[ns]", "label_state": "string"})


def folds(assignment: dict[str, int]) -> pd.Series:
    """``task_fold`` per participant, as ``FrozenSplit.task_folds`` returns it."""
    index = pd.Index(list(assignment), dtype=schema.ID_DTYPE, name="participant_id")
    return pd.Series(list(assignment.values()), index=index, name="task_fold", dtype="Int64")


def split_frame(assignment: dict[str, int], **columns: dict[str, object]) -> pd.DataFrame:
    frame = pd.DataFrame({"participant_id": pd.array(list(assignment), dtype=schema.ID_DTYPE),
                          "pretrain_set": "pretrain_held_out", "task_fold": list(assignment.values())})
    for name, values in columns.items():
        frame[name] = frame["participant_id"].map(values)
    return frame


def matched_sets(members: list[tuple[int, str, str, str, int, str, str]],
                 labelling: str = "depressive_trait") -> pd.DataFrame:
    """Matched-set rows from ``(set_id, role, case_state, participant_id, rank, first_day, last_day)``."""
    frame = pd.DataFrame(members, columns=["set_id", "role", "case_state", "participant_id", "rank",
                                           "window_start", "window_end"])
    frame["task"] = "trait"
    frame["labelling"] = labelling
    return frame.astype({"participant_id": schema.ID_DTYPE, "window_start": "datetime64[ns]",
                         "window_end": "datetime64[ns]", "set_id": "int64", "rank": "int64"})
