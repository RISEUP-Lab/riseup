"""``materialize()`` end to end on a fixture root, and its runner script."""

import concurrent.futures
import json
import importlib
import runpy
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from riseup.preprocessing.datasets.eplus import materialize
from riseup.preprocessing.datasets.eplus.materialize._constants import STREAMS
from riseup.run import CommandError, _entry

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
    fx.write_deployment(root, code="ZZZ_102", start_utc="2024-01-23 10:00:00", n_files=1, seed=5)  # one code is inline
    materialize.materialize(root, gap_hours=6, join_tolerance_days=7, workers=1)
    inline = materialize.read_segments(root)
    materialize.clear(root)
    materialize.materialize(root, gap_hours=6, join_tolerance_days=7, workers=2)
    pd.testing.assert_frame_equal(materialize.read_segments(root), inline)


def test_the_decode_workers_leave_ctrl_c_to_the_main_process_which_ends_them_at_once(tmp_path, monkeypatch):
    """Workers ignore SIGINT (one line from the main process, no traceback per worker); a stop waits for no code."""
    import signal

    root = _root(tmp_path)
    fx.write_deployment(root, code="ZZZ_102", start_utc="2024-01-23 10:00:00", n_files=1, seed=5)  # two codes: a pool
    seen = {}

    class Pool:
        def __init__(self, *, max_workers, initializer):
            seen["initializer"] = initializer
            self._processes = {}

        def map(self, *args, **kwargs):
            raise KeyboardInterrupt

        def shutdown(self, *, wait, cancel_futures=False):
            seen["shutdown"] = (wait, cancel_futures)

    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", Pool)
    with pytest.raises(KeyboardInterrupt):
        materialize.materialize(root, gap_hours=6, join_tolerance_days=7, workers=2)
    assert seen["shutdown"] == (False, True)  # the queued codes are cancelled, never waited for
    kept = signal.getsignal(signal.SIGINT)
    try:
        seen["initializer"]()
        assert signal.getsignal(signal.SIGINT) is signal.SIG_IGN
    finally:
        signal.signal(signal.SIGINT, kept)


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
    assert "5 Avro" in out and "1 code\n" in out and "not built" in out
    assert not (root / "cache").exists()


def test_the_runner_builds_then_refuses_a_stale_index_until_overwrite(tmp_path, capsys):
    root = _root(tmp_path)
    base = ["--data-root", str(root), "--gap-hours", "6", "--join-tolerance-days", "7", "--workers", "1"]
    assert _run(base) == 0
    assert "2 sessions with --gap-hours 6" in capsys.readouterr().out
    assert _run(base) == _entry.EXIT_ALREADY_COMPLETE  # a current index: nothing to do, as every builder says it
    assert "Nothing to do" in capsys.readouterr().out
    stale = ["--data-root", str(root), "--gap-hours", "24", "--join-tolerance-days", "7", "--workers", "1"]
    assert _run(stale) == 1  # refused, never "already complete" (_entry.EXIT_ALREADY_COMPLETE)
    said = capsys.readouterr()
    # One line, as every refusal, and the folder check does not call the index current beside it.
    refusal = [line for line in said.err.splitlines() if line.startswith("REFUSED:")]
    assert len(refusal) == 1 and "the segment index is stale (built with --gap-hours 6, asked for --gap-hours 24:" in refusal[0]
    assert "--overwrite" in refusal[0] and "!!!" not in said.out + said.err
    assert "current" not in next(line for line in said.out.splitlines() if "segment index:" in line)
    assert _run(stale + ["--overwrite"]) == 0
    assert materialize.read_manifest(root)["gap_hours"] == 24.0


def test_the_summary_says_one_session_and_two_sessions(tmp_path, capsys):
    """Every count word is inflected (``viz.words.plural``), and the per-state rows stay in columns."""
    root = fx.write_root(tmp_path / "EP", participants=[
        {"participant_id": "0000-ZZZ_001", "session_id": "ZZZ_101", "timestamp": "2024-01-23 11:00"}])
    assert _run(["--data-root", str(root), "--gap-hours", "6", "--join-tolerance-days", "0", "--workers", "1"]) == 0
    out = capsys.readouterr().out
    assert "  40 segment rows over 5 files (1 of 1 code decoded this run)\n" in out
    assert "  2 sessions with --gap-hours 6 and --join-tolerance-days 0:\n" in out
    rows = {line.split()[0]: line for line in out.splitlines() if line.startswith("    ") and " of >=24 h" in line}
    assert rows["matched"].startswith("    matched               1 session         0.1 MiB")
    assert rows["extra_deployment"].startswith("    extra_deployment      1 session         0.1 MiB")
    assert rows["ambiguous"].startswith("    ambiguous             0 sessions        0.0 MiB")
    assert len({len(line) for line in rows.values()}) == 1
    assert "  participants file: 1 visit row, 1 matched, " in out and " sessions " not in rows["matched"]
    assert _run(["--data-root", str(root), "--status"]) == 0
    assert "  manifest         : 5 files, 40 segments, 2 sessions, built " in capsys.readouterr().out


def test_a_root_that_changed_after_the_build_is_refused_as_stale(tmp_path, capsys):
    root = _root(tmp_path)
    base = ["--data-root", str(root), "--gap-hours", "6", "--join-tolerance-days", "7", "--workers", "1"]
    assert _run(base) == 0
    fx.write_deployment(root, code="ZZZ_101", start_utc="2024-02-01 08:00:00", n_files=1, seed=99)
    assert materialize.status(root, inv=materialize.inventory(root))[0] is materialize.Status.STALE
    assert _run(base) == 1
    assert "folder that has changed" in capsys.readouterr().out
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
    said = capsys.readouterr()
    assert "REFUSED: the segment index is stale" in said.err and "different participants file" in said.err
    assert "Nothing to do" not in said.out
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
    # A dry run reports and changes nothing, whatever the index's state.
    assert _run(base + ["--dry-run"]) == 0


def test_status_needs_neither_value_flag_and_compares_with_those_given(tmp_path, capsys):
    """--status builds nothing, so it needs neither --gap-hours nor --join-tolerance-days; the others still do."""
    root = _root(tmp_path)
    assert _run(["--data-root", str(root), "--gap-hours", "6", "--join-tolerance-days", "7", "--workers", "1"]) == 0
    capsys.readouterr()
    assert _run(["--data-root", str(root), "--status"]) == 0
    out = capsys.readouterr().out
    assert "--gap-hours           : not given" in out and "index            : current" in out
    assert "40 segments" in out
    assert _run(["--data-root", str(root), "--status", "--gap-hours", "3"]) == 0
    assert "index            : stale" in capsys.readouterr().out
    for missing in (["--gap-hours", "6"], ["--join-tolerance-days", "7"]):
        with pytest.raises(SystemExit) as raised:
            runner["get_args"](["--data-root", str(root), *missing])
        assert raised.value.code == 2
    outcome = runner["build"](root, status=True)
    assert outcome["exit_code"] == 0


def test_bad_arguments_and_a_missing_root_are_usage_errors(tmp_path):
    root = _root(tmp_path)
    assert _run(["--data-root", str(tmp_path / "nope"), "--gap-hours", "6", "--join-tolerance-days", "7"]) == 2
    assert _run(["--data-root", str(root), "--gap-hours", "0", "--join-tolerance-days", "7"]) == 2
    with pytest.raises(SystemExit):
        runner["get_args"](["--data-root", str(root)])  # the two value flags are required


@pytest.mark.parametrize("value", ["0", "-2"])
def test_workers_that_are_not_above_0_are_refused_as_bad_arguments(tmp_path, capsys, value):
    """0 once read as "not given" (a process per core) and a negative number as 1; both are refused now, as the
    store builds refuse them, from the command and from Python, before the folder is read."""
    root = _root(tmp_path)
    with pytest.raises(SystemExit) as raised:
        runner["get_args"](["--data-root", str(root), "--gap-hours", "6", "--join-tolerance-days", "7",
                            f"--workers={value}"])
    assert raised.value.code == 2
    assert f"argument --workers: must be a whole number of workers, 1 or more, not {value}" in capsys.readouterr().err
    with pytest.raises(CommandError) as refused:
        runner["build"](root, gap_hours=6, join_tolerance_days=7, workers=int(value))
    assert refused.value.exit_code == 2
    assert not (root / materialize.CACHE_DIR).exists()


def test_a_broken_participants_file_exits_one(tmp_path, capsys):
    root = _root(tmp_path)
    (root / "participants.parquet").unlink()
    assert _run(["--data-root", str(root), "--gap-hours", "6", "--join-tolerance-days", "7", "--workers", "1"]) == 1
    # Refused by the input gate, which names the missing file, before any decode.
    captured = capsys.readouterr()
    assert "participants" in captured.out + captured.err
    assert "FAIL" in captured.out
    assert not json.loads((root / "dataset_description.json").read_text(encoding="utf-8")).get("nonsense")


# --- the command's refusals and its Python form -----------------------------------------------------------------


def test_a_current_index_is_already_complete_and_overwrite_builds_it_again(tmp_path, capsys):
    """Exit 3 (``_entry.EXIT_ALREADY_COMPLETE``, compared by name) when nothing was asked to change; 0 once built."""
    root = _root(tmp_path)
    base = ["--data-root", str(root), "--gap-hours", "6", "--join-tolerance-days", "7", "--workers", "1"]
    assert _run(base) == 0
    built = materialize.read_manifest(root)["built_at"]
    capsys.readouterr()
    assert _run(base) == _entry.EXIT_ALREADY_COMPLETE
    assert "the index is current. Pass --overwrite" in capsys.readouterr().out
    assert materialize.read_manifest(root)["built_at"] == built
    assert _run(base + ["--overwrite"]) == 0


@pytest.mark.parametrize("mode", [[], ["--dry-run"], ["--overwrite"]])
def test_without_fastavro_a_run_that_would_read_a_file_is_refused_before_anything_is_cleared(mode, tmp_path,
                                                                                                monkeypatch, capsys):
    """Bad arguments (exit 2), naming the extra, before the folder is checked; an index already built survives."""
    root = _root(tmp_path)
    materialize.materialize(root, gap_hours=6, join_tolerance_days=7, workers=1, progress=False)
    monkeypatch.setitem(sys.modules, "fastavro", None)  # as if the extra were not installed
    argv = ["--data-root", str(root), "--gap-hours", "6", "--join-tolerance-days", "7", *mode]
    with pytest.raises(SystemExit) as stopped:
        runner["get_args"](argv)
    assert stopped.value.code == 2
    err = capsys.readouterr().err
    assert "needs fastavro" in err and 'riseup[eplus]' in err
    assert materialize.status(root, gap_hours=6, join_tolerance_days=7)[0] is materialize.Status.CURRENT
    # From Python the same refusal is a CommandError with exit code 2, and nothing ran.
    with pytest.raises(CommandError) as raised:
        runner["build"](root, gap_hours=6, join_tolerance_days=7, overwrite=True)
    assert raised.value.exit_code == 2 and "needs fastavro" in str(raised.value)
    assert (root / materialize.MANIFEST_PATH).is_file()


def test_status_needs_no_fastavro(tmp_path, monkeypatch):
    root = _root(tmp_path)
    monkeypatch.setitem(sys.modules, "fastavro", None)
    assert _run(["--data-root", str(root), "--gap-hours", "6", "--join-tolerance-days", "7", "--status"]) == 0


def test_a_decode_worker_that_dies_is_said_as_running_out_of_memory(tmp_path, monkeypatch, capsys):
    """A broken pool ends the run with exit 6 and the plain sentence, as a store build's does, never a traceback."""
    root = _root(tmp_path)

    def dies(*args, **kwargs):
        raise concurrent.futures.process.BrokenProcessPool("a child process terminated abruptly")

    monkeypatch.setattr(materialize, "materialize", dies)
    argv = ["--data-root", str(root), "--gap-hours", "6", "--join-tolerance-days", "7", "--workers", "2"]
    assert runner["main"](argv) == _entry.EXIT_OUT_OF_MEMORY
    assert "ran out of memory" in capsys.readouterr().err


def test_a_plain_call_from_a_script_runs_on_one_process(tmp_path):
    """``build`` from a script, outside ``if __name__ == "__main__":``, runs: one process unless asked for more."""
    root = _root(tmp_path)
    script = tmp_path / "index.py"
    script.write_text(
        "from riseup.run import eplus_materialize\n"
        f"outcome = eplus_materialize.build({str(root)!r}, gap_hours=6, join_tolerance_days=7, dry_run=True)\n"
        "print('EXIT', outcome['exit_code'], outcome['command'])\n",
        encoding="utf-8", newline="\n")
    done = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, encoding="utf-8",
                          timeout=300)
    said = done.stdout + done.stderr
    assert done.returncode == 0, said
    assert "EXIT 0" in done.stdout and "--workers 1" in done.stdout, said
