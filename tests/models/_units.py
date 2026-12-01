"""A small in-memory units table and its input table, for the fit and experiment tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from riseup.models.data import tabular
from riseup.models.tasks import units as task_units


def units_table(n_people: int = 40, n_folds: int = 5, seed: int = 0, weeks=(2, 9),
                classes=("case", "control")) -> pd.DataFrame:
    """Unmatched units: each person a class, a fold and a run of weekly units of their own length."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_people):
        pid = f"p{i:03d}"
        target = classes[i % len(classes)]
        fold = (i // len(classes)) % n_folds
        start = pd.Timestamp("2022-01-03") + pd.Timedelta(int(rng.integers(0, 60)), "D")
        for w in range(int(rng.integers(*weeks))):
            ws = start + pd.Timedelta(7 * w, "D")
            rows.append({"participant_id": pid, "window_start": ws, "window_end": ws + pd.Timedelta(7, "D"),
                         "outer_fold": fold, "label_state": f"{target}_state", "target": target,
                         "representative": i % 3 == 0, "set_id": pd.NA, "role": pd.NA})
    return pd.DataFrame(rows, columns=task_units.UNITS_COLUMNS).astype(task_units.UNITS_DTYPES)


def inputs_for(units: pd.DataFrame, *, positive: str = "case", seed: int = 0) -> tabular.TableInputs:
    """A table with one informative column and one noise column per unit."""
    rng = np.random.default_rng(seed)
    frame = units[tabular.UNIT_KEY].reset_index(drop=True).copy()
    frame["signal"] = (units["target"].to_numpy() == positive).astype(float) + rng.normal(0, 0.4, len(units))
    frame["noise"] = rng.normal(size=len(units))
    return tabular.TableInputs(frame=frame, columns=["signal", "noise"], absent={}, provenance=[],
                               source_columns={"fake": ["signal", "noise"]})
