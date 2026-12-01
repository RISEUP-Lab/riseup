"""The regression aggregator ``mean_value`` and the carried ``target_value``.

A regression task's rows carry ``target_value`` where a classification task's
carry ``label_state`` and ``target`` (``models.schema.scored_row_columns``), and
a regression prediction's ``output`` is ``models.schema.REGRESSION_OUTPUT``. A
scoring key's prediction is the mean of its units' (``mean_value``), and its
number travels with it; a classification frame aggregates exactly as before.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from riseup.analysis import aggregate
from riseup.models import schema
from tests.analysis._rows import scored_rows


def _value_rows(records: list[dict]) -> pd.DataFrame:
    """Scored rows of a value task, defaults filled for the unmatched reading, reduced (no unit dates)."""
    defaults = {
        "rung": "model", "analysis": "unmatched", "set_id": pd.NA, "role": pd.NA, "representative": False,
        "output": schema.REGRESSION_OUTPUT, "output_kind": "regression",
    }
    frame = pd.DataFrame([{**defaults, **r} for r in records], columns=schema.scored_row_columns("value"))
    return frame.astype(schema.scored_row_dtypes("value"))


def _visits():
    return _value_rows([
        {"fold": 0, "participant_id": "a", "session_id": "v1", "target_value": 14.0, "value": 10.0},
        {"fold": 0, "participant_id": "a", "session_id": "v1", "target_value": 14.0, "value": 16.0},
        {"fold": 0, "participant_id": "a", "session_id": "v1", "target_value": 14.0, "value": np.nan},
        {"fold": 0, "participant_id": "a", "session_id": "v2", "target_value": 3.0, "value": 5.0},
        {"fold": 0, "participant_id": "b", "session_id": "v1", "target_value": 22.0, "value": 20.0},
    ])


def test_mean_value_applies_to_a_regression_task_only():
    assert aggregate.get_aggregator("mean_value", schema.REGRESSION).name == "mean_value"
    assert not aggregate.get_aggregator("mean_value").needs_threshold
    for kind in (schema.BINARY, schema.MULTICLASS):
        with pytest.raises(schema.SchemaError, match="applies to"):
            aggregate.get_aggregator("mean_value", kind)
    with pytest.raises(schema.SchemaError, match="applies to"):
        aggregate.get_aggregator("mean_probability", schema.REGRESSION)


def test_a_visit_s_prediction_is_the_mean_of_its_units_and_carries_its_value():
    visits = aggregate.aggregate(_visits(), level="session", method="mean_value").set_index(
        ["participant_id", "session_id"])
    assert visits.loc[("a", "v1"), "value"] == pytest.approx(13.0) and visits.loc[("a", "v1"), "n_rows"] == 2
    assert visits.loc[("a", "v1"), "target_value"] == 14.0
    assert visits.loc[("a", "v2"), "value"] == 5.0 and visits.loc[("a", "v2"), "target_value"] == 3.0
    assert (visits["output"] == schema.REGRESSION_OUTPUT).all()
    assert "target" not in visits.columns and "target_value" in visits.columns


def test_a_value_that_varies_within_a_scoring_key_is_refused():
    with pytest.raises(schema.SchemaError, match=r"\['target_value'\] vary within"):
        aggregate.aggregate(_visits(), level="participant", method="mean_value")


def test_a_classification_frame_aggregates_exactly_as_before():
    rows = scored_rows([
        {"fold": 0, "participant_id": "a", "target": "case", "value": 0.9},
        {"fold": 0, "participant_id": "a", "target": "case", "value": 0.5},
        {"fold": 0, "participant_id": "b", "target": "control", "value": 0.2},
    ])
    people = aggregate.aggregate(rows, level="participant")
    assert list(people.columns) == ["rung", "analysis", "fold", "set_id", "participant_id", "output", "target",
                                    "representative", "role", "output_kind", "value", "n_rows"]
    assert people["value"].tolist() == pytest.approx([0.7, 0.2])
    assert people["target"].tolist() == ["case", "control"]


def test_a_value_frame_s_unscored_keys_carry_their_value():
    rows = pd.concat([_visits(), _value_rows([
        {"fold": 0, "participant_id": "c", "session_id": "v1", "target_value": 9.0, "value": np.nan}])],
        ignore_index=True)
    lost = aggregate.unscored(rows, level="session")
    assert lost["participant_id"].tolist() == ["c"] and lost["target_value"].tolist() == [9.0]
