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


def test_a_visit_with_no_timestamp_fails_the_participants_file_rather_than_being_warned_of(tmp_path):
    """The participants file's gate requires a date on every row, so the check fails there and the visit is never
    met as a warning (the folder check's warning for it was unreachable, and is gone)."""
    root = fx.write_root(tmp_path / "EP")
    frame = pd.read_parquet(root / "participants.parquet")
    frame.loc[frame.index[0], "timestamp"] = pd.NaT
    frame.to_parquet(root / "participants.parquet", index=False)
    report = compliance.check_root(root)
    assert not report.ok
    failed = _by_status(report, FAIL)["participants file"]
    assert "'timestamp' is missing on 1 row(s)" in " ".join(failed.items)
    assert not any("timestamp" in c.name for c in report.checks if c.status == WARN)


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
    assert check.status == WARN and "folder that has changed" in check.detail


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


def _two_bands_root(tmp_path, second_sn, *, second_code="ZZZ_101"):
    return fx.write_root(
        tmp_path / "EP",
        deployments=[
            {"code": "ZZZ_101", "start_utc": "2024-01-23 10:00:00", "n_files": 1, "seed": 1},
            {"code": second_code, "start_utc": "2024-03-01 10:00:00", "n_files": 1, "seed": 2,
             "device_sn": second_sn},
        ],
        participants=[
            {"participant_id": "P1", "session_id": "ZZZ_101", "timestamp": "2024-01-23 11:00"},
            {"participant_id": "P2", "session_id": "ZZZ_101", "timestamp": "2024-03-01 11:00"},
        ],
    )


def test_two_bands_under_one_code_ending_alike_are_warned_of_naming_the_participants_and_the_code(tmp_path):
    """The join tells a code's bands apart by the serial's last three characters: the participants listed under a
    code whose bands share them are refused when the tables are built, and the others built, so the check warns."""
    report = compliance.check_root(_two_bands_root(tmp_path, "Y00001"))
    assert report.ok and not _by_status(report, FAIL), report.format()
    warned = _by_status(report, WARN)
    assert warned["serial numbers"].items == (
        "participants P1, P2, session_id ZZZ_101: bands X00001 and Y00001 both end in 001",)
    detail = warned["serial numbers"].detail
    assert "the same 3 characters" in detail
    assert "Each participant listed under such a code is refused when the tables are built" in detail
    assert "remove that code's rows from the participants file (its recordings are then left out)" in detail


def test_two_bands_under_one_code_that_differ_in_the_last_characters_pass(tmp_path):
    report = compliance.check_root(_two_bands_root(tmp_path, "X00002"))
    assert report.ok and "serial numbers" not in {c.name for c in report.checks}


def test_bands_ending_alike_under_two_codes_or_an_unlisted_code_pass(tmp_path):
    """Only a code the participants file lists is processed, and the join keys on the code too."""
    report = compliance.check_root(_two_bands_root(tmp_path, "Y00001", second_code="ZZZ_190"))
    assert "serial numbers" not in {c.name for c in report.failures}


def test_the_index_hint_names_the_two_settings_and_a_stale_index_its_own(tmp_path):
    root = fx.write_root(tmp_path / "EP")
    detail = _index_check(root).detail
    assert "--gap-hours <hours> --join-tolerance-days <days>" in detail and "--overwrite" not in detail
    materialize.materialize(root, gap_hours=6, join_tolerance_days=7, workers=1, progress=False)
    fx.write_deployment(root, code="ZZZ_101", start_utc="2024-02-01 08:00:00", n_files=1, seed=99)
    detail = _index_check(root).detail
    assert "Build it again with" in detail and "--gap-hours 6 --join-tolerance-days 7 --overwrite" in detail
