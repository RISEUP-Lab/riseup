"""A small synthetic All of Us root ready for the Models and Results tabs: tables, a feature set, a participants file.

Built from the project's own generator (``datasets.aou.synthetic`` through
the All of Us tests' local-root builder) and runners:
``riseup.run.aou`` writes the canonical tables, ``riseup.run.windowing`` one
feature set. The participants file is written here, as a dataset's owner
supplies one: a made-up numeric score (a label file is cut from it in bands, by
the tests, never here) and the reserved span columns a span-mode label file is
placed by, each person's span covering the whole record. Nothing here labels,
splits or fits: that is what the tests drive the tabs to do. Where the All of Us
pathway is not installed (the public package), the test that asks for the root
skips.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd

from riseup.preprocessing.io import canonical
from tests._requires import require_aou

#: The feature set the tests' experiment reads: hourly steps, 7-day windows every 7 days, gaps of a day bridged.
FEATURE_SET = "E3600_L7_S7_steps"


def build_model_root(base: pathlib.Path, *, n_persons: int = 120, n_days: int = 70) -> pathlib.Path:
    """Write the root under ``base`` and return it (about half a minute), or skip where All of Us is not installed."""
    require_aou()
    from riseup.run import aou as aou_runner
    from riseup.run import windowing as windowing_runner
    from tests.preprocessing.datasets.aou.conftest import build_local_root

    root = build_local_root(base, n_persons=n_persons, n_days=n_days, persons_per_shard=40)
    assert aou_runner.main(["--data-root", str(root), "--local", "--wear-rule", "hr_coverage"]) == 0
    assert windowing_runner.main([
        "--data-root", str(root), "--epoch-length-s", "3600", "--signal-column", "steps", "--window-length", "7",
        "--window-step-size", "7", "--max-gap-days", "1", "--descriptive-gate", "observed",
        "--hourly-wear-rule", "flag_or_signal", "--max-signal-value", "15000", "--cosinor-transform", "log1p"]) == 0
    ids = canonical.cohort_participants(root, epoch_length_s=3600)["participant_id"].astype(str).tolist()
    rng = np.random.default_rng(0)
    people = pd.DataFrame({
        "participant_id": pd.array(sorted(ids), dtype="string"),
        "punkte": rng.integers(0, 30, size=len(ids)).astype("float64"),
        "geschlecht": pd.array(rng.choice(["w", "m"], size=len(ids)), dtype="string"),
        "label_start": pd.Timestamp("2000-01-01"),
        "label_end": pd.Timestamp("2030-12-31"),
        "label_state": pd.array(["recorded"] * len(ids), dtype="string"),
    }).astype({"label_start": "datetime64[ns]", "label_end": "datetime64[ns]"})
    people.to_parquet(root / "participants.parquet", index=False)
    (root / "participants.json").write_text(json.dumps({
        "punkte": {"Description": "a made-up score", "Format": "number"},
        "geschlecht": {"Description": "a made-up category", "Levels": {"w": "one", "m": "other"}},
    }), encoding="utf-8", newline="\n")
    return root
