"""``materialize()`` end to end on a fixture root, and its runner script."""

import json
import importlib
import runpy
from pathlib import Path

import pandas as pd
import pytest

from riseup.preprocessing.datasets.eplus import materialize
from riseup.preprocessing.datasets.eplus.materialize._constants import STREAMS

from . import _fixtures as fx

pytest.importorskip("fastavro", reason="writing the fixture's Avro needs the riseup[eplus] extra")

SCRIPT = Path(__file__).resolve().parents[4] / "scripts" / "eplus" / "run_eplus_materialize.py"
runner = vars(importlib.import_module("riseup.run.eplus_materialize"))


def _run(argv: list[str]) -> int:
    return runner["run"](runner["get_args"](argv))


def _root(tmp_path) -> Path:
    return fx.write_root(tmp_path / "EP")


# --- the verb ----------------------------------------------------------------


def test_materialize_builds_the_index_end_to_end(tmp_path):
    root = _root(tmp_path)
    summary = materialize.materialize(root, gap_hours=6, join_tolerance_days=7, workers=1)

    assert summary["n_files"] == 5 and summary["n_codes_scanned"] == 1
    assert summary["n_segments"] == 5 * len(STREAMS) and summary["n_deployments"] == 2

    segments = materialize.read_segments(root)
    deployments = materialize.read_deployments(root)
    assert len(segments) == 40 and segments["deployment_id"].notna().all()
    assert list(deployments["reconciliation"]) == ["matched", "matched"]
    assert list(deployments["participant_id"]) == ["0000-ZZZ_001"] * 2
    assert list(deployments["visit_date"]) == [pd.Timestamp("2024-01-23"), pd.Timestamp("2024-01-25")]
    assert "visit_event" not in deployments.columns
    assert list(deployments["n_files"]) == [3, 2]
    assert deployments["deployment_id"].str.match(r"^ZZZ_101-001-\d{8}T\d{4}$").all()

    report = materialize.read_reconciliation(root)
    assert report["n_files"] == 5 and report["n_visit_rows_matched"] == 2
    assert report["deployments"]["matched"]["n_deployments"] == 2

    assert materialize.status(root, gap_hours=6, join_tolerance_days=7, check_participants=True)[0] is materialize.Status.CURRENT
    assert not (root / materialize.SEGMENT_PARTS_DIR).parent.exists()  # parts are the resume unit, not a copy
    manifest = materialize.read_manifest(root)
    assert manifest["columns"]["segments"] == materialize.SEGMENT_COLUMNS
    assert manifest["n_segments"] == 40 and manifest["gap_hours"] == 6.0


def test_the_participants_file_is_validated_before_any_decode(tmp_path, monkeypatch):
    root = _root(tmp_path)
    bad = pd.read_parquet(root / "participants.parquet")
    bad.loc[0, "participant_id"] = "has space"
    bad.to_parquet(root / "participants.parquet", index=False)

    def refuse(*a, **k):
        raise AssertionError("must not decode before the participants file is validated")

    monkeypatch.setattr(materialize, "_scan_job", refuse)
    with pytest.raises(Exception, match="participants"):
        materialize.materialize(root, gap_hours=6, join_tolerance_days=7, workers=1)


def test_an_existing_part_is_not_rescanned_and_a_stale_one_is(tmp_path, monkeypatch):
    root = _root(tmp_path)
    inv = materialize.inventory(root)
    (root / materialize.SEGMENT_PARTS_DIR).mkdir(parents=True)
    materialize.scan_code(root, "ZZZ_101", inv.files, materialize.part_path(root, "ZZZ_101"))

    calls: list[str] = []
    real = materialize._scan_job

    def counting(args):
        calls.append(args[1])
        return real(args)

    monkeypatch.setattr(materialize, "_scan_job", counting)
    materialize.materialize(root, gap_hours=6, join_tolerance_days=7, workers=1)
    assert calls == []  # resumed: the part covered every file

    # A part that no longer matches the root is rescanned, not trusted.
    fx.write_deployment(root, code="ZZZ_101", start_utc="2024-02-01 08:00:00", n_files=1, seed=99)
    materialize.clear(root)
    (root / materialize.SEGMENT_PARTS_DIR).mkdir(parents=True)
    materialize.scan_code(root, "ZZZ_101", inv.files, materialize.part_path(root, "ZZZ_101"))  # the OLD file list
    materialize.materialize(root, gap_hours=6, join_tolerance_days=7, workers=1)
    assert calls == ["ZZZ_101"]
    assert materialize.read_manifest(root)["n_files"] == 6


def test_the_process_pool_path_matches_the_inline_path(tmp_path):
    root = _root(tmp_path)
    materialize.materialize(root, gap_hours=6, join_tolerance_days=7, workers=1)
    inline = materialize.read_segments(root)
    materialize.clear(root)
    materialize.materialize(root, gap_hours=6, join_tolerance_days=7, workers=2)
    pd.testing.assert_frame_equal(materialize.read_segments(root), inline)


def test_a_root_without_a_participants_file_is_refused(tmp_path):
    root = _root(tmp_path)
    (root / "participants.parquet").unlink()
    with pytest.raises(FileNotFoundError):
        materialize.materialize(root, gap_hours=6, join_tolerance_days=7, workers=1)


# --- the runner --------------------------------------------------------------


def test_dry_run_states_the_volume_and_decodes_nothing(tmp_path, monkeypatch, capsys):
    root = _root(tmp_path)
    import fastavro

    def refuse(*a, **k):
        raise AssertionError("--dry-run must not decode")

    monkeypatch.setattr(fastavro, "reader", refuse)
    assert _run(["--data-root", str(root), "--gap-hours", "6", "--join-tolerance-days", "7", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "5 Avro" in out and "1 codes" in out and "not built" in out
    assert not (root / "cache").exists()


def test_the_runner_builds_then_refuses_a_stale_index_until_overwrite(tmp_path, capsys):
    root = _root(tmp_path)
    base = ["--data-root", str(root), "--gap-hours", "6", "--join-tolerance-days", "7", "--workers", "1"]
    assert _run(base) == 0
    assert "2 deployments" in capsys.readouterr().out
    assert _run(base) == 0
    assert "Nothing to do" in capsys.readouterr().out
    stale = ["--data-root", str(root), "--gap-hours", "24", "--join-tolerance-days", "7", "--workers", "1"]
    assert _run(stale) == 1  # refused, never "already complete" (_entry.EXIT_ALREADY_COMPLETE)
    assert "REFUSING TO BUILD" in capsys.readouterr().out
    assert _run(stale + ["--overwrite"]) == 0
    assert materialize.read_manifest(root)["gap_hours"] == 24.0


def test_a_root_that_changed_after_the_build_is_refused_as_stale(tmp_path, capsys):
    root = _root(tmp_path)
    base = ["--data-root", str(root), "--gap-hours", "6", "--join-tolerance-days", "7", "--workers", "1"]
    assert _run(base) == 0
    fx.write_deployment(root, code="ZZZ_101", start_utc="2024-02-01 08:00:00", n_files=1, seed=99)
    assert materialize.status(root, inv=materialize.inventory(root))[0] is materialize.Status.STALE
    assert _run(base) == 1
    assert "root that has changed" in capsys.readouterr().out
    assert _run(base + ["--overwrite"]) == 0
    assert materialize.read_manifest(root)["n_files"] == 6


def test_a_recast_participants_file_is_refused_as_stale(tmp_path, capsys):
    root = _root(tmp_path)
    base = ["--data-root", str(root), "--gap-hours", "6", "--join-tolerance-days", "7", "--workers", "1"]
    assert _run(base) == 0
    capsys.readouterr()
    # The same visits, now another participant's: the index's join was built on the old file.
    fx.write_participants(
        root,
        [
            {"participant_id": "0000-ZZZ_002", "session_id": "ZZZ_101", "timestamp": "2024-01-23 11:00"},
            {"participant_id": "0000-ZZZ_002", "session_id": "ZZZ_101", "timestamp": "2024-01-25 09:30"},
        ],
    )
    assert _run(base) == 1  # refused, not "already complete" (_entry.EXIT_ALREADY_COMPLETE)
    out = capsys.readouterr().out
    assert "REFUSING TO BUILD" in out and "different participants file" in out
    assert "Nothing to do" not in out
    assert _run(base + ["--overwrite"]) == 0
    assert set(materialize.read_deployments(root)["participant_id"].dropna()) == {"0000-ZZZ_002"}


def test_status_reports_the_manifest_and_stops(tmp_path, capsys):
    root = _root(tmp_path)
    base = ["--data-root", str(root), "--gap-hours", "6", "--join-tolerance-days", "7", "--workers", "1"]
    assert _run(base + ["--status"]) == 0
    assert "not built" in capsys.readouterr().out
    assert _run(base) == 0
    assert _run(base + ["--status"]) == 0
    assert "40 segments" in capsys.readouterr().out


def test_bad_arguments_and_a_missing_root_are_usage_errors(tmp_path):
    root = _root(tmp_path)
    assert _run(["--data-root", str(tmp_path / "nope"), "--gap-hours", "6", "--join-tolerance-days", "7"]) == 2
    assert _run(["--data-root", str(root), "--gap-hours", "0", "--join-tolerance-days", "7"]) == 2
    with pytest.raises(SystemExit):
        runner["get_args"](["--data-root", str(root)])  # the two value flags are required


def test_a_broken_participants_file_exits_one(tmp_path, capsys):
    root = _root(tmp_path)
    (root / "participants.parquet").unlink()
    assert _run(["--data-root", str(root), "--gap-hours", "6", "--join-tolerance-days", "7", "--workers", "1"]) == 1
    # Refused by the input gate, which names the missing file, before any decode.
    captured = capsys.readouterr()
    assert "participants" in captured.out + captured.err
    assert "FAIL" in captured.out
    assert not json.loads((root / "dataset_description.json").read_text(encoding="utf-8")).get("nonsense")
