"""``scripts/compare_canonical_stores.py`` on two small synthetic stores."""

from __future__ import annotations

import json
import runpy
from pathlib import Path

import pandas as pd
import pytest

from riseup.preprocessing.io import canonical
from riseup.preprocessing.tables import daily as daily_table
from tests.preprocessing.tables.test_daily import _epochs

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "compare_canonical_stores.py"


def _store(root: Path, epochs: pd.DataFrame) -> Path:
    root.mkdir(parents=True)
    (root / "dataset_description.json").write_text(json.dumps({"TabularFileFormat": "parquet"}),
                                                   encoding="utf-8", newline="\n")
    daily = pd.concat(
        [daily_table.build_daily_table(g, signal_column="enmo") for _, g in epochs.groupby("participant_id")],
        ignore_index=True,
    )
    canonical.write_canonical_tables({"epochs": epochs, "daily": daily}, root)
    return root


@pytest.fixture
def stores(tmp_path):
    before = pd.concat([_epochs(2, participant_id="sub-001"), _epochs(2, participant_id="sub-002")],
                       ignore_index=True)
    after = before.copy()
    first = after.index[after["participant_id"] == "sub-001"]
    after.loc[first[:30], "enmo"] = after.loc[first[:30], "enmo"] + 0.005
    after.loc[first[100:110], "wear_flag"] = False
    after = after.drop(after.index[after["participant_id"] == "sub-002"][-60:]).reset_index(drop=True)
    # The before side is a snapshot: its wearables/ without the root's description file.
    snapshot = _store(tmp_path / "before", before)
    (snapshot / "dataset_description.json").unlink()
    return snapshot, _store(tmp_path / "after", after)


def _listing(root: Path) -> dict[str, float]:
    return {str(p.relative_to(root)): p.stat().st_mtime_ns for p in root.rglob("*")}


def test_the_report_counts_what_moved_and_writes_nothing(stores, capsys):
    before, after = stores
    listings = _listing(before), _listing(after)
    main = runpy.run_path(str(SCRIPT))["main"]
    assert main(["--before", str(before), "--after", str(after)]) == 0
    assert (_listing(before), _listing(after)) == listings  # read-only
    out = capsys.readouterr().out

    epochs = out.split("## epochs (60 s)")[1].split("## ")[0]
    assert "5760 before, 5700 after; 60 only before, 0 only after, 5700 in both" in epochs
    assert "40 of them with a changed value" in epochs
    assert "| `enmo` | 30 of 5700 |" in epochs
    enmo_row = next(line for line in epochs.splitlines() if line.startswith("| `enmo`"))
    assert "| 0.005 |" in enmo_row  # mean and median change
    wear_row = next(line for line in epochs.splitlines() if line.startswith("| `wear_flag`"))
    assert wear_row.endswith("| 10 | 0 |")  # ten went from worn to not worn

    daily = out.split("## daily")[1].split("## ")[0]
    # sub-002's second day lost its last hour: a partial last day has no row.
    assert "4 before, 3 after; 1 only before" in daily
    assert "| `wear_minutes` | 1 of 3 |" in daily

    # Aggregates only: no participant id reaches the report.
    assert "sub-001" not in out and "sub-002" not in out


def test_two_identical_stores_show_no_change(stores, capsys):
    _before, after = stores
    main = runpy.run_path(str(SCRIPT))["main"]
    assert main(["--before", str(after), "--after", str(after), "--tables", "daily"]) == 0
    out = capsys.readouterr().out
    assert "no value changed in the rows both hold" in out and "## epochs" not in out


def test_a_directory_without_a_store_is_refused(tmp_path, stores, capsys):
    _before, after = stores
    main = runpy.run_path(str(SCRIPT))["main"]
    assert main(["--before", str(tmp_path / "nothing"), "--after", str(after)]) == 1
    assert "holds no wearables/ store" in capsys.readouterr().err
