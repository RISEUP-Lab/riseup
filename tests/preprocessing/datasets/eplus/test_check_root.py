"""The EmbracePlus pathway's input gate, on fixture roots. The gate decodes no Avro."""

import pandas as pd
import pytest

from riseup.preprocessing.datasets.compliance import FAIL
from riseup.preprocessing.datasets.compliance import PASS
from riseup.preprocessing.datasets.compliance import WARN
from riseup.preprocessing.datasets.eplus import compliance
from riseup.preprocessing.datasets.eplus import materialize

from . import _fixtures as fx

pytest.importorskip("fastavro", reason="writing the fixture's Avro needs the riseup[eplus] extra")


def _by_status(report, status):
    return {c.name: c for c in report.checks if c.status == status}


def test_a_good_root_passes_and_says_the_index_is_missing(tmp_path):
    report = compliance.check_root(fx.write_root(tmp_path / "EP"))
    assert report.ok, report.format()
    assert "segment index" in _by_status(report, WARN)


def test_an_unlisted_code_and_a_row_without_a_serial_are_warnings(tmp_path):
    root = fx.write_root(
        tmp_path / "EP",
        deployments=[
            {"code": "ZZZ_101", "start_utc": "2024-01-23 10:00:00", "n_files": 2, "seed": 1},
            {"code": "ZZZ_190", "start_utc": "2024-01-23 10:00:00", "n_files": 1, "seed": 2},
        ],
        participants=[
            {"participant_id": "P1", "session_id": "ZZZ_101", "timestamp": "2024-01-23 11:00"},
            {"participant_id": "P2", "session_id": "ZZZ_101", "timestamp": "2024-03-01 11:00", "device_sn": ""},
        ],
    )
    report = compliance.check_root(root)
    warned = _by_status(report, WARN)
    assert report.ok
    assert warned["not listed"].items == ("ZZZ_190",)
    assert warned["device serials"].items == ("P2/ZZZ_101",)


def test_a_missing_required_column_fails_naming_it(tmp_path):
    root = fx.write_root(tmp_path / "EP")
    frame = pd.read_parquet(root / "participants.parquet").drop(columns=["device_sn"])
    frame.to_parquet(root / "participants.parquet", index=False)
    assert _by_status(compliance.check_root(root), FAIL)["participants columns"].items == ("device_sn",)


def test_a_root_with_no_recordings_fails(tmp_path):
    root = fx.write_root(tmp_path / "EP", deployments=[])
    assert "recordings" in _by_status(compliance.check_root(root), FAIL)


def _index_check(root):
    (check,) = [c for c in compliance.check_root(root).checks if c.name == "segment index"]
    return check


def _built_root(tmp_path):
    root = fx.write_root(tmp_path / "EP")
    materialize.materialize(root, gap_hours=6, join_tolerance_days=7, workers=1, progress=False)
    assert _index_check(root).status == PASS
    return root


def test_an_index_over_a_grown_root_is_reported_stale(tmp_path):
    root = _built_root(tmp_path)
    fx.write_deployment(root, code="ZZZ_101", start_utc="2024-02-01 08:00:00", n_files=1, seed=99)
    check = _index_check(root)
    assert check.status == WARN and "root that has changed" in check.detail


def test_an_index_over_a_recast_participants_file_is_reported_stale(tmp_path):
    root = _built_root(tmp_path)
    fx.write_participants(
        root,
        [
            {"participant_id": "0000-ZZZ_002", "session_id": "ZZZ_101", "timestamp": "2024-01-23 11:00"},
            {"participant_id": "0000-ZZZ_002", "session_id": "ZZZ_101", "timestamp": "2024-01-25 09:30"},
        ],
    )
    check = _index_check(root)
    assert check.status == WARN and "different participants file" in check.detail
