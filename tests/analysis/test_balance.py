"""The balance report on hand-built units with known answers (``riseup.analysis.balance``)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from riseup.analysis import balance as balance_mod
from riseup.models import schema
from tests.analysis._rows import COLUMN_FORM

#: The task these units are of: scored per participant, a representative subsample named by a column.
TASK = dict(level="participant", representative=COLUMN_FORM)


def _units(rows, analysis="matched"):
    """Units from ``(fold, set_id, participant_id, role, target, x, representative)``; label state = target."""
    frame = pd.DataFrame(rows, columns=["fold", "set_id", "participant_id", "role", "target", "x", "representative"])
    frame.insert(0, "analysis", analysis)
    frame["label_state"] = frame["target"]
    frame["session_id"] = pd.NA
    return frame.astype({"analysis": "string", "fold": "Int64", "set_id": "Int64", "role": "string",
                         "participant_id": "string", "session_id": "string", "target": "string",
                         "label_state": "string",
                         "representative": "boolean", "x": "float64"})


MATCHED = [
    # fold 0, set 1: case A (15), controls B (5) and C (2) -> 15 - 3.5 = 11.5
    (0, 1, "A", "case", "case", 10.0, True), (0, 1, "A", "case", "case", 20.0, True),
    (0, 1, "B", "control", "control", 5.0, True),
    (0, 1, "C", "control", "control", 1.0, True), (0, 1, "C", "control", "control", 3.0, True),
    # fold 0, set 2: case D (0), control B reused over other units (4) -> -4
    (0, 2, "D", "case", "case", 0.0, False), (0, 2, "B", "control", "control", 4.0, False),
    # fold 0, set 3: a case with no control -> left out, counted
    (0, 3, "E", "case", "case", 99.0, False),
    # fold 1, set 4: case F (2), control G (1) -> 1
    (1, 4, "F", "case", "case", 2.0, False), (1, 4, "G", "control", "control", 1.0, False),
]


def _row(table, fold, stratum="all", analysis="matched"):
    hit = table[(table["fold"] == fold) & (table["stratum"] == stratum) & (table["analysis"] == analysis)
                & (table["input"] == "x")]
    assert len(hit) == 1
    return hit.iloc[0]


def test_matched_differences_smd_and_counts_by_hand():
    table = balance_mod.balance(_units(MATCHED), positive_class="case", **TASK)
    schema.assert_balance(table)
    zero = _row(table, "0")
    assert zero["mean_difference"] == pytest.approx((11.5 - 4.0) / 2)
    assert zero["sd_difference"] == pytest.approx(np.std([11.5, -4.0], ddof=1))
    assert zero["mean_abs_difference"] == pytest.approx((11.5 + 4.0) / 2)
    cases, controls = np.array([15.0, 0.0]), np.array([5.0, 2.0, 4.0])
    pooled = np.sqrt((cases.var(ddof=1) + controls.var(ddof=1)) / 2)
    assert zero["smd"] == pytest.approx((cases.mean() - controls.mean()) / pooled)
    # A reused control is one person with two member values; the set with no control is left out.
    assert (zero["n_sets"], zero["n_participants"], zero["n_positive"], zero["n_negative"]) == (2, 4, 2, 2)
    assert table.attrs["sets_left_out"] == {"matched": {"0": 1, "1": 0, "all": 1}}
    one = _row(table, "1")
    assert one["mean_difference"] == pytest.approx(1.0) and np.isnan(one["sd_difference"])
    assert np.isnan(one["smd"])  # one value per group: no variance (SMD_MIN_N = 2)
    overall = _row(table, "all")
    assert overall["mean_difference"] == pytest.approx((3.75 + 1.0) / 2)
    assert np.isnan(overall["smd"])  # the mean over folds needs every fold
    assert (overall["n_sets"], overall["n_participants"]) == (3, 6)


def test_the_strata_are_the_results_tables_representative_and_report_groups():
    units = _units(MATCHED)
    table = balance_mod.balance(units, positive_class="case", **TASK)
    rep = _row(table, "0", stratum="representative")
    assert rep["mean_difference"] == pytest.approx(11.5) and rep["n_sets"] == 1 and rep["n_participants"] == 3
    # A report group of one control state keeps every case and only those controls (analysis._strata).
    relabel = units.assign(label_state=units["label_state"].where(units["participant_id"] != "C", "control_a"))
    grouped = balance_mod.balance(relabel, positive_class="case", **TASK, report_groups={"group_a": ["control_a"]})
    tier = _row(grouped, "0", stratum="group_a")
    assert tier["mean_difference"] == pytest.approx(15.0 - 2.0) and tier["n_sets"] == 1


def test_the_unmatched_reading_has_only_the_smd_one_value_per_person():
    units = _units([
        (0, pd.NA, "A", pd.NA, "case", 10.0, False), (0, pd.NA, "A", pd.NA, "case", 20.0, False),
        (0, pd.NA, "B", pd.NA, "case", 5.0, False),
        (0, pd.NA, "C", pd.NA, "control", 1.0, False), (0, pd.NA, "D", pd.NA, "control", 3.0, False),
    ], analysis="unmatched")
    table = balance_mod.balance(units, positive_class="case", **TASK)
    zero = _row(table, "0", analysis="unmatched")
    cases, controls = np.array([15.0, 5.0]), np.array([1.0, 3.0])
    pooled = np.sqrt((cases.var(ddof=1) + controls.var(ddof=1)) / 2)
    assert zero["smd"] == pytest.approx((cases.mean() - controls.mean()) / pooled)
    assert pd.isna(zero["n_sets"]) and np.isnan(zero["mean_difference"])
    assert (zero["n_participants"], zero["n_positive"], zero["n_negative"]) == (4, 2, 2)
    assert table.attrs["sets_left_out"] == {}


def test_a_matched_row_without_its_set_and_a_frame_without_inputs_are_refused():
    units = _units(MATCHED)
    with pytest.raises(ValueError, match="no set or role"):
        balance_mod.balance(units.assign(set_id=pd.array([pd.NA] * len(units), dtype="Int64")),
                            positive_class="case", **TASK)
    with pytest.raises(ValueError, match="no input column"):
        balance_mod.balance(units.drop(columns="x"), positive_class="case", **TASK)


def test_the_gate_refuses_a_row_without_its_counts_and_holds_the_floor_on_sets():
    table = balance_mod.balance(_units(MATCHED), positive_class="case", **TASK)
    with pytest.raises(schema.SchemaError, match="n_participants"):
        schema.assert_balance(table.assign(n_participants=pd.array([pd.NA] * len(table), dtype="Int64")))
    with pytest.raises(schema.SchemaError, match="n_sets"):
        schema.assert_balance(table.assign(n_sets=pd.array([pd.NA] * len(table), dtype="Int64")))
    with pytest.raises(schema.SchemaError, match="20 participants or sets or fewer"):
        schema.assert_balance(table, floor=schema.DISCLOSURE_FLOOR)
    # The floor is the largest count withheld: a row whose smallest count is the floor is refused,
    # one more passes.
    floor = schema.DISCLOSURE_FLOOR
    counts = ["n_participants", "n_positive", "n_negative", "n_sets"]
    at = table.assign(**{c: pd.array([floor] * len(table), dtype=table[c].dtype) for c in counts})
    at = at.assign(n_participants=at["n_positive"] + at["n_negative"])
    schema.assert_balance(at)
    with pytest.raises(schema.SchemaError, match=f"{len(table)} row.*20 participants or sets or fewer"):
        schema.assert_balance(at, floor=floor)
    above = at.assign(**{c: at[c] + 1 for c in counts})
    schema.assert_balance(above.assign(n_participants=above["n_positive"] + above["n_negative"]), floor=floor)
