"""Made-up scored rows with known answers, for the layer 2 tests.

Nothing here reads a root or fits a model: every frame is built from numbers
whose right metric is known by construction or by hand.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from riseup.models import schema
from riseup.models.tasks import spec as task_spec

POSITIVE = "case"

#: A representative subsample named by a split column.
COLUMN_FORM = task_spec.Representative(column="subsample", values=("random",))

#: What every evaluation of these rows is told of its task: the classes kind, scored per
#: participant, with a representative subsample named by a column.
SCORING = dict(target_kind="classes", level="participant", representative=COLUMN_FORM)


def scored_rows(records: list[dict]) -> pd.DataFrame:
    """Scored rows from dicts, defaults filled for the unmatched binary reading.

    No unit key unless a record gives one: rows already reduced, as the runner hands them over.
    """
    defaults = {
        "rung": "model", "analysis": "unmatched", "set_id": pd.NA, "role": pd.NA,
        "representative": False, "output": POSITIVE, "output_kind": "probability",
    }
    filled = []
    for r in records:
        row = {**defaults, **r}
        row.setdefault("label_state", "present" if row["target"] == POSITIVE else "control_b")
        filled.append(row)
    frame = pd.DataFrame(filled, columns=schema.SCORED_ROW_COLUMNS)
    return frame.astype(schema.SCORED_ROW_DTYPES)


def people(n_per_class: int, folds: int, *, score, rung: str = "model", units: int = 3,
           rng: np.random.Generator | None = None, representative=False) -> pd.DataFrame:
    """``n_per_class`` cases and controls per fold, ``units`` rows each; ``score(is_case, rng) -> float``."""
    rng = rng or np.random.default_rng(0)
    records = []
    for fold in range(folds):
        for cls in (POSITIVE, "control"):
            for i in range(n_per_class):
                pid = f"p{fold}-{cls}-{i}"
                for _ in range(units):
                    records.append({"rung": rung, "fold": fold, "participant_id": pid, "target": cls,
                                    "value": float(score(cls == POSITIVE, rng)),
                                    "representative": representative})
    return scored_rows(records)


def value_people(predictions: dict, *, folds: int = 2, n: int = 6) -> pd.DataFrame:
    """Value-task scored rows, one per person (``level`` participant): person ``i``'s value is ``i``, each rung's
    prediction ``predictions[rung](i)`` (``NaN``: the rung could not score the person)."""
    records = []
    for fold in range(folds):
        for i in range(n):
            for rung, predict in predictions.items():
                records.append({"rung": rung, "analysis": "unmatched", "fold": fold, "participant_id": f"p{fold}-{i}",
                                "session_id": pd.NA, "occasion_id": pd.NA, "window_start": pd.NaT,
                                "window_end": pd.NaT, "set_id": pd.NA, "role": pd.NA, "representative": True,
                                "target_value": float(i), "output": schema.REGRESSION_OUTPUT,
                                "output_kind": "regression", "value": float(predict(i))})
    return pd.DataFrame(records, columns=schema.scored_row_columns("value")).astype(schema.scored_row_dtypes("value"))
