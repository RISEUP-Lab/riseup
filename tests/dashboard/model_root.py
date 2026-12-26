"""Small synthetic roots ready for the Models and Results tabs: tables, a feature set, a participants file of spans.

Each holds an hourly store, the feature set :data:`FEATURE_SET`, and a participants file written here, as a
dataset's owner supplies one (:func:`write_span_participants`): one row per person and no recording session, a
made-up numeric score (a label file is cut from it in bands, by the tests, never here), a made-up category, and the
reserved span columns a span-mode label file is placed by, each person's span covering the whole record. So every
label describes a period of dates. Nothing here labels, splits or fits: that is what the tests drive the tabs to do.

- :func:`build_span_root`: the store written by the demo generator (``riseup.demo.longitudinal``), its own
  participants file replaced. Needs nothing the public package leaves out.
- :func:`build_model_root`: the store written by the All of Us pathway from its own generator
  (``datasets.aou.synthetic``, through the All of Us tests' local-root builder) and ``riseup.run.aou``. Where the
  pathway is not installed (the public package), the test that asks for the root skips.

``riseup.run.windowing`` writes the feature set on both.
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

#: ``riseup.run.windowing``'s arguments for :data:`FEATURE_SET`.
WINDOWING_ARGS: tuple[str, ...] = (
    "--epoch-length-s", "3600", "--signal-column", "steps", "--window-length", "7", "--window-step-size", "7",
    "--max-gap-days", "1", "--descriptive-gate", "observed", "--hourly-wear-rule", "flag_or_signal",
    "--max-signal-value", "15000", "--cosinor-transform", "log1p",
)


def write_span_participants(root: pathlib.Path) -> None:
    """Write the participants file of spans (``participants.parquet``) and its dictionary for everyone in ``root``'s
    hourly store, removing any participants file there in another format first."""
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
    for suffix in ("tsv", "csv"):
        (root / f"participants.{suffix}").unlink(missing_ok=True)
    people.to_parquet(root / "participants.parquet", index=False)
    (root / "participants.json").write_text(json.dumps({
        "punkte": {"Description": "a made-up score", "Format": "number"},
        "geschlecht": {"Description": "a made-up category", "Levels": {"w": "one", "m": "other"}},
    }), encoding="utf-8", newline="\n")


def build_span_root(base: pathlib.Path, *, n_persons: int = 120, n_days: int = 56) -> pathlib.Path:
    """Write the demo generator's root under ``base`` with the participants file of spans and the feature set, and
    return it (seconds).

    The demo's own participants file, a row per visit naming its recording session, is replaced by
    :func:`write_span_participants`, so no label can describe a recording session. ``n_persons`` is a multiple of
    four and ``n_days`` of 28, at least 56 (the generator's sizes).
    """
    from riseup.demo import longitudinal, write
    from riseup.run import windowing as windowing_runner

    root = base / "span"
    write.write_root(root, longitudinal.build(0, n_participants=n_persons, n_days=n_days, progress=False),
                     command="pytest")
    write_span_participants(root)
    assert windowing_runner.main(["--data-root", str(root), *WINDOWING_ARGS]) == 0
    return root


def build_model_root(base: pathlib.Path, *, n_persons: int = 120, n_days: int = 70) -> pathlib.Path:
    """Write the All of Us root under ``base`` and return it (about half a minute), or skip where All of Us is not
    installed."""
    require_aou()
    from riseup.run import aou as aou_runner
    from riseup.run import windowing as windowing_runner
    from tests.preprocessing.datasets.aou.conftest import build_local_root

    root = build_local_root(base, n_persons=n_persons, n_days=n_days, persons_per_shard=40)
    assert aou_runner.main(["--data-root", str(root), "--local", "--wear-rule", "hr_coverage"]) == 0
    assert windowing_runner.main(["--data-root", str(root), *WINDOWING_ARGS]) == 0
    write_span_participants(root)
    return root
