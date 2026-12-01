"""``tasks.targets``: a rule turns label facts into a class, or excludes the unit."""

from __future__ import annotations

import pandas as pd
import pytest

from riseup.models.tasks import targets

CLASSES = {"present": "case", "control_b": "control"}


def _facts(rows):
    frame = pd.DataFrame(rows, columns=["n_states_in_window", "dominant_state", "dominant_state_fraction"])
    return frame.astype({"n_states_in_window": "Int64", "dominant_state": "category",
                         "dominant_state_fraction": "Float64"})


def test_whole_unit_in_one_state_keeps_only_units_wholly_in_one_classed_state():
    facts = _facts([
        (1, "present", 1.0),        # every day present -> case
        (1, "control_b", 1.0),   # every day a counted control state -> control
        (1, "present", 6 / 7),      # one unlabelled day
        (2, "present", 5 / 7),      # straddles two states
        (1, "control", 1.0),         # a state in no class: excluded, never a negative
        (0, None, None),             # nothing labelled
    ])
    got = targets.apply_rule("whole_unit_in_one_state", facts, CLASSES)
    assert str(got.dtype) == "string"
    assert got.tolist()[:2] == ["case", "control"]
    assert got.iloc[2:].isna().all()


def test_an_unknown_rule_is_refused_naming_the_known_ones():
    with pytest.raises(KeyError, match="whole_unit_in_one_state"):
        targets.apply_rule("majority", _facts([]), CLASSES)


@pytest.mark.parametrize(("n", "kind"), [(2, "binary"), (3, "multiclass"), (5, "multiclass")])
def test_the_task_kind_is_counted_in_classes(n, kind):
    assert targets.task_kind(n) == kind


def test_one_class_is_no_task():
    with pytest.raises(ValueError, match="at least two classes"):
        targets.task_kind(1)
