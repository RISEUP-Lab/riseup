"""A build's refusals, kept across its runs: in the build record and in the E4 command's reconciliation file.

``riseup.run.e4`` runs in this process on the package's own demo recordings (``riseup.demo.sessions``, movement only,
four participants in two batches of two), with ``process_subject`` replaced so that one participant is refused and
another fails or runs out of memory, as a recording can. The refusal is in the first batch, written in the first run
and never met again, so only the build record can carry it to the end of the build. ``--reconcile-only`` after a
build that has not finished writes the file as that build would now, at the build's own settings, and is refused while
another run writes the folder.
"""

from __future__ import annotations

import json
import shutil

import pytest

from riseup.preprocessing.io import canonical
from riseup.preprocessing.provenance import ParticipantRefused
from riseup.run import _entry
from riseup.run import demo
from riseup.run import e4

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning", "ignore::UserWarning")

#: Why the demo's first participant is refused here.
REASON: str = "every session was set aside"

REFUSAL: list[dict] = [{"participant_id": "sub-demo-001", "reason": REASON}]

#: The command's own, which the stand-in calls for everyone else.
_PROCESS_SUBJECT = e4.process_subject


@pytest.fixture(scope="module")
def demo_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("demo") / "riseup-demo-sessions"
    assert demo.main(["--data-root", str(root), "--kind", "sessions", "--participants", "4"]) == 0
    return root


def _patched(monkeypatch, *, fails_with: type[BaseException] | None):
    """``process_subject`` refusing sub-demo-001 and, given ``fails_with``, raising it for sub-demo-003."""
    def process_subject(data_root, subject_id, **settings):
        if subject_id == "sub-demo-001":
            raise ParticipantRefused(REASON)
        if subject_id == "sub-demo-003" and fails_with is not None:
            raise fails_with("this recording cannot be processed")
        return _PROCESS_SUBJECT(data_root, subject_id, **settings)

    monkeypatch.setattr(e4, "process_subject", process_subject)


def _e4(root, *extra) -> int:
    return e4.main(["--data-root", str(root), "--sensors", "accelerometer", "--aggregate-to", "off",
                    "--batch-size", "2", *extra])


def _reconciliation(root) -> dict:
    return json.loads(e4.reconciliation_path(root).read_text(encoding="utf-8"))


def test_a_refusal_and_a_failure_then_a_resume_end_with_the_refusal_in_the_record_and_the_file(
        demo_root, tmp_path, monkeypatch):
    root = shutil.copytree(demo_root, tmp_path / "riseup-demo-sessions")
    _patched(monkeypatch, fails_with=RuntimeError)
    assert _e4(root) == 1  # sub-demo-003 failed: its batch is pending
    assert canonical.read_build_record(root)["participants_refused"] == REFUSAL
    assert _reconciliation(root)["participants_refused"] == REFUSAL
    _patched(monkeypatch, fails_with=None)
    assert _e4(root) == 0  # the resume writes the second batch only; sub-demo-001 is not met again
    record = canonical.read_build_record(root)
    assert record["complete"] is True and record["participants_refused"] == REFUSAL
    assert _reconciliation(root)["participants_refused"] == REFUSAL


def test_reconcile_only_after_a_build_that_stopped_writes_the_file_at_the_builds_settings(
        demo_root, tmp_path, monkeypatch, capsys):
    root = shutil.copytree(demo_root, tmp_path / "riseup-demo-sessions")
    _patched(monkeypatch, fails_with=MemoryError)
    assert _e4(root) == _entry.EXIT_OUT_OF_MEMORY  # the run ends there, before it writes the file
    assert not e4.reconciliation_path(root).exists()
    capsys.readouterr()
    assert e4.main(["--data-root", str(root), "--reconcile-only", "--min-session-hours", "0"]) == 0
    out = capsys.readouterr().out
    assert f"wrote {e4.reconciliation_path(root)}" in out and "--min-session-hours 6" in out
    assert "At the build's --min-session-hours (6 h):" in out
    assert "has not finished, and a run that is stopped or runs out of memory writes no file" in out
    written = _reconciliation(root)
    assert written["min_session_hours"] == 6.0 and written["participants_refused"] == REFUSAL
    # The build is still unfinished: a second call makes the file again, from the record as it is now.
    assert e4.main(["--data-root", str(root), "--reconcile-only"]) == 0
    assert "was made again from their build record" in capsys.readouterr().out
    assert _reconciliation(root) == written
    # The resume finishes the build and writes its file; that file is then left as it is.
    _patched(monkeypatch, fails_with=None)
    assert _e4(root) == 0
    before = e4.reconciliation_path(root).read_bytes()
    capsys.readouterr()
    assert e4.main(["--data-root", str(root), "--reconcile-only"]) == 0
    assert "was left as it is" in capsys.readouterr().out
    assert e4.reconciliation_path(root).read_bytes() == before


def _stopping(monkeypatch, *, refuse: set[str], runs_out: str):
    """``process_subject`` refusing ``refuse`` and running out of memory at ``runs_out``."""
    def process_subject(data_root, subject_id, **settings):
        if subject_id in refuse:
            raise ParticipantRefused(REASON)
        if subject_id == runs_out:
            raise MemoryError("no memory left")
        return _PROCESS_SUBJECT(data_root, subject_id, **settings)

    monkeypatch.setattr(e4, "process_subject", process_subject)


def test_reconcile_only_remakes_the_file_of_an_unfinished_build_whose_resume_refused_another(
        demo_root, tmp_path, monkeypatch, capsys):
    """One participant per batch: the first run refuses sub-demo-001 and stops at sub-demo-003; --reconcile-only
    writes the file; the resume refuses sub-demo-003 and stops at sub-demo-004. The file must follow the record."""
    root = shutil.copytree(demo_root, tmp_path / "riseup-demo-sessions")
    one = ("--batch-size", "1")
    _stopping(monkeypatch, refuse={"sub-demo-001"}, runs_out="sub-demo-003")
    assert _e4(root, *one) == _entry.EXIT_OUT_OF_MEMORY
    assert e4.main(["--data-root", str(root), "--reconcile-only"]) == 0
    assert [r["participant_id"] for r in _reconciliation(root)["participants_refused"]] == ["sub-demo-001"]
    _stopping(monkeypatch, refuse={"sub-demo-001", "sub-demo-003"}, runs_out="sub-demo-004")
    assert _e4(root, *one) == _entry.EXIT_OUT_OF_MEMORY
    both = [{"participant_id": p, "reason": REASON} for p in ("sub-demo-001", "sub-demo-003")]
    assert canonical.read_build_record(root)["participants_refused"] == both
    capsys.readouterr()
    assert e4.main(["--data-root", str(root), "--reconcile-only"]) == 0
    assert "was made again from their build record" in capsys.readouterr().out
    assert _reconciliation(root)["participants_refused"] == both


def test_reconcile_only_after_an_overwrite_that_stopped_writes_the_new_builds_file_not_the_old_ones(
        demo_root, tmp_path, monkeypatch, capsys):
    root = shutil.copytree(demo_root, tmp_path / "riseup-demo-sessions")
    _patched(monkeypatch, fails_with=None)
    assert _e4(root) == 0  # finished at 6 h, sub-demo-001 refused: its file says so
    _stopping(monkeypatch, refuse=set(), runs_out="sub-demo-003")
    assert _e4(root, "--overwrite", "--min-session-hours", "1") == _entry.EXIT_OUT_OF_MEMORY
    assert _reconciliation(root)["min_session_hours"] == 6.0  # the previous build's file, still there
    capsys.readouterr()
    assert e4.main(["--data-root", str(root), "--reconcile-only"]) == 0
    assert "was made again from their build record, at the build's own --min-session-hours 1" in (
        capsys.readouterr().out)
    written = _reconciliation(root)
    assert written["min_session_hours"] == 1.0 and written["participants_refused"] == []


def test_reconcile_only_writes_nothing_while_another_run_writes_the_folder(demo_root, tmp_path, monkeypatch, capsys):
    from riseup.preprocessing.io import run_marker

    root = shutil.copytree(demo_root, tmp_path / "riseup-demo-sessions")
    _patched(monkeypatch, fails_with=MemoryError)
    assert _e4(root) == _entry.EXIT_OUT_OF_MEMORY  # an unfinished build, no file
    capsys.readouterr()
    with run_marker.hold(root, command="a build"):
        assert e4.main(["--data-root", str(root), "--reconcile-only"]) == _entry.EXIT_RUN_IN_PROGRESS
    assert "Another run is writing this dataset" in capsys.readouterr().err
    assert not e4.reconciliation_path(root).exists()


def test_reconcile_only_writes_no_file_for_tables_whose_build_is_not_recorded(demo_root, tmp_path, monkeypatch,
                                                                             capsys):
    root = shutil.copytree(demo_root, tmp_path / "riseup-demo-sessions")
    _patched(monkeypatch, fails_with=None)
    assert _e4(root) == 0
    e4.reconciliation_path(root).unlink()
    canonical.build_record_path(root).unlink()  # tables from before build records existed
    capsys.readouterr()
    assert e4.main(["--data-root", str(root), "--reconcile-only"]) == 0
    assert "was not written" in capsys.readouterr().out
    assert not e4.reconciliation_path(root).exists()


@pytest.mark.parametrize("runner", ["e4", "eplus"])
def test_a_reconciliation_file_write_that_dies_part_way_leaves_the_previous_file_whole(tmp_path, monkeypatch, runner):
    """Renamed into place: a file torn by a kill or a full disk would be kept as the build's count."""
    import importlib
    import pathlib

    module = importlib.import_module(f"riseup.run.{runner}")
    path = module.write_reconciliation(tmp_path, {"min_session_hours": 6.0, "participants_refused": []})
    before = path.read_bytes()
    assert before == (json.dumps(json.loads(before), indent=2) + "\n").encode("utf-8")

    def half_then_full_disk(self, data, *args, **kwargs):
        with open(self, "wb") as handle:
            handle.write(data[: len(data) // 2] if isinstance(data, bytes) else data[: len(data) // 2].encode())
        raise OSError("No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(pathlib.Path, "write_bytes", half_then_full_disk)
        patch.setattr(pathlib.Path, "write_text", half_then_full_disk)
        with pytest.raises(OSError, match="No space left"):
            module.write_reconciliation(tmp_path, {"min_session_hours": 1.0, "participants_refused": REFUSAL})
    assert path.read_bytes() == before
