"""The demo runner (``riseup.run.demo``): every exit code, through ``main``."""

from __future__ import annotations

import dataclasses
import json
import os
import pathlib
import shutil
import socket
import subprocess
import sys

import pytest

import riseup.demo
from riseup.demo import longitudinal, write
from riseup.preprocessing.io import processes, run_marker
from riseup.run import _entry
from riseup.run import demo as runner
from tests._requires import symlink_or_skip

SMALL = ["--kind", "longitudinal", "--participants", "8"]
MAX = riseup.demo.MAX_PARTICIPANTS


def _main(root, *argv: str) -> int:
    return runner.main(["--data-root", str(root), *argv])


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    root = tmp_path_factory.mktemp("demo") / "riseup-demo-longitudinal"
    assert _main(root, *SMALL) == 0
    return root


@pytest.fixture
def copy(made, tmp_path):
    target = tmp_path / "copy"
    shutil.copytree(made, target)
    return target


def _marker(root, pid: int) -> None:
    (root / run_marker.MARKER).write_text(json.dumps({"host": socket.gethostname(), "pid": pid, "command": "x",
                                                      "started_utc": "2026-11-19T10:00:00Z"}),
                                          encoding="utf-8", newline="\n")


def _dead_pid() -> int:
    process = subprocess.Popen([sys.executable, "-c", "pass"])
    process.wait()
    return process.pid


@pytest.fixture
def no_build(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the builder ran")

    monkeypatch.setattr(longitudinal, "build", refuse)


# --- 0 ----------------------------------------------------------------------------------------------------------


def test_a_demo_is_written(made):
    description = json.loads((made / "dataset_description.json").read_text(encoding="utf-8"))
    assert description["RISEUPDemo"] == {"kind": "longitudinal", "seed": 0, "participants": 8}
    assert not (made / run_marker.MARKER).exists()


def test_the_run_says_what_it_made_and_what_next(tmp_path, capsys):
    root = tmp_path / "root"
    assert _main(root, *SMALL, "--seed", "2") == 0
    out = capsys.readouterr().out
    assert "wrote" in out and "riseup-dashboard" in out
    assert processes.runner_command("check_tables", ["--data-root", str(root)]) in out
    for case in longitudinal.QUALITY_CASES:
        assert case.replace("_", " ") in out
    # The estimate's sessions are the sessions written: one a visit, the early dropouts' missed ones left out.
    sessions = longitudinal.estimate(8)["sessions"]
    assert out.count(f"{sessions} sessions in the participants file") == 2
    assert not (root / write.UNFINISHED).exists()


def test_a_dry_run_makes_nothing_and_builds_nothing(tmp_path, capsys, no_build):
    root = tmp_path / "absent"
    assert _main(root, *SMALL, "--dry-run") == 0
    assert not root.exists()
    out = capsys.readouterr().out
    assert "DRY RUN" in out and "8" in out and "about" in out


# --- 1, 3, 4 ----------------------------------------------------------------------------------------------------


def test_the_same_demo_again_is_complete(made, capsys, no_build):
    assert _main(made, *SMALL) == _entry.EXIT_ALREADY_COMPLETE
    assert _main(made, *SMALL, "--dry-run") == _entry.EXIT_ALREADY_COMPLETE
    assert "already complete" in capsys.readouterr().out


@pytest.mark.parametrize("change", [["--seed", "1"], ["--participants", "12"]])
def test_a_different_demo_is_refused(made, capsys, no_build, change):
    argv = [*SMALL, *change] if change[0] == "--seed" else ["--kind", "longitudinal", *change]
    assert _main(made, *argv) == 1
    assert _main(made, *argv, "--dry-run") == 1
    assert "different demo" in capsys.readouterr().err


def test_an_interrupted_demo_is_refused(copy, capsys, no_build):
    (copy / "dataset_description.json").unlink()
    assert _main(copy, *SMALL) == 1
    assert "interrupted" in capsys.readouterr().err


def test_an_interrupted_sessions_demo_is_refused_as_one(tmp_path, capsys, monkeypatch):
    """A root of recordings has no build record and its marker is released on the way out: the writer's
    unfinished file is what says it was interrupted."""
    files = [("sourcedata/sub-demo-001/ses-01/wearable/acc.csv", b"1738612800.000000\n32.000000\n1,2,3\n")]

    def stopped():
        yield from files
        raise KeyboardInterrupt

    demo = longitudinal.build(0, n_participants=8, n_days=56, progress=False)
    recordings = dataclasses.replace(demo, kind="sessions", canonical=None, sourcedata=stopped, summary={})
    root = tmp_path / "riseup-demo-sessions"
    with pytest.raises(KeyboardInterrupt):
        write.write_root(root, recordings, command="test")
    assert sorted(p.name for p in root.iterdir()) == sorted(["sourcedata", write.UNFINISHED])
    assert not (root / run_marker.MARKER).exists()
    monkeypatch.setattr(riseup.demo.builder("sessions"), "build",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("the builder ran")))
    assert _main(root, "--kind", "sessions", "--participants", "4") == 1
    assert "interrupted" in capsys.readouterr().err


def test_a_finished_description_beside_the_unfinished_file_is_still_interrupted(copy, capsys, no_build):
    (copy / write.UNFINISHED).write_text("", encoding="utf-8", newline="\n")
    assert _main(copy, *SMALL) == 1  # not "already complete": the run stopped before its last step
    assert "interrupted" in capsys.readouterr().err


def test_a_stale_marker_is_an_interrupted_demo(copy, capsys, no_build):
    _marker(copy, _dead_pid())
    assert _main(copy, *SMALL) == 1  # even with its description: the run stopped before it let go
    assert "interrupted" in capsys.readouterr().err


def test_other_files_are_refused(tmp_path, capsys, no_build):
    (tmp_path / "mine.csv").write_text("a\n", encoding="utf-8", newline="\n")
    assert _main(tmp_path, *SMALL) == 1
    assert _main(tmp_path, *SMALL, "--dry-run") == 1
    err = capsys.readouterr().err
    assert "not empty" in err and "empty folder only" in err
    assert sorted(p.name for p in tmp_path.iterdir()) == ["mine.csv"]


def test_a_link_to_nothing_is_refused_plainly(tmp_path, capsys, no_build):
    link = tmp_path / "link"
    symlink_or_skip(link, tmp_path / "nowhere")
    assert _main(link, *SMALL) == 1
    assert "does not exist" in capsys.readouterr().err
    assert not (tmp_path / "nowhere").exists()


def test_a_file_is_refused(tmp_path, capsys, no_build):
    (tmp_path / "file").write_text("a\n", encoding="utf-8", newline="\n")
    assert _main(tmp_path / "file", *SMALL) == 1
    assert "is a file" in capsys.readouterr().err


def test_a_live_marker_is_a_run_in_progress(copy, no_build):
    _marker(copy, os.getpid())
    assert _main(copy, *SMALL) == _entry.EXIT_RUN_IN_PROGRESS
    assert _main(copy, *SMALL, "--dry-run") == _entry.EXIT_RUN_IN_PROGRESS


def _building_then(monkeypatch, act):
    """Make the builder do ``act(root)`` after building, as another process might while this one builds."""
    build = longitudinal.build

    def racing(*args, **kwargs):
        made = build(*args, **kwargs)
        act()
        return made

    monkeypatch.setattr(longitudinal, "build", racing)


def test_a_run_that_starts_writing_the_folder_meanwhile_is_a_run_in_progress(tmp_path, monkeypatch, capsys):
    root = tmp_path / "root"

    def another_run():
        root.mkdir()
        _marker(root, os.getpid())

    _building_then(monkeypatch, another_run)
    assert _main(root, *SMALL) == _entry.EXIT_RUN_IN_PROGRESS
    assert "Another run is writing" in capsys.readouterr().err


def test_a_file_put_in_the_folder_meanwhile_is_refused_plainly(tmp_path, monkeypatch, capsys):
    root = tmp_path / "root"

    def someone():
        root.mkdir()
        (root / "mine.txt").write_text("mine", encoding="utf-8", newline="\n")

    _building_then(monkeypatch, someone)
    assert _main(root, *SMALL) == 1
    assert "while the demo was being made" in capsys.readouterr().err
    assert sorted(p.name for p in root.iterdir()) == ["mine.txt"]


# --- the disk's room ----------------------------------------------------------------------------------------------


def test_a_demo_that_does_not_fit_on_the_disk_is_refused(tmp_path, monkeypatch, capsys, no_build):
    monkeypatch.setattr(runner, "free_bytes", lambda root: 10 * 1024**2)
    root = tmp_path / "root"
    assert _main(root, *SMALL) == 1
    assert _main(root, *SMALL, "--dry-run") == 1
    err = capsys.readouterr().err
    assert "free" in err and "--participants" in err
    assert not root.exists()


def test_the_room_needed_is_the_estimate_with_headroom_and_a_reserve(tmp_path):
    need = int(2 * 1024**3 * runner.DISK_HEADROOM) + runner.DISK_RESERVE_BYTES
    assert runner.room_refusal(tmp_path, 2 * 1024**3, free=need) is None
    assert "free" in runner.room_refusal(tmp_path, 2 * 1024**3, free=need - 1)
    assert runner.free_bytes(tmp_path / "not" / "yet") > 0  # read on the nearest folder that exists


def test_the_tilde_is_the_home_folder():
    args = runner.get_args(["--data-root", "~/riseup-demo-longitudinal", "--kind", "longitudinal"])
    assert args.data_root == pathlib.Path.home() / "riseup-demo-longitudinal"


# --- 2, 6 ---------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("argv", [
    ["--data-root", "gs://bucket/demo", "--kind", "longitudinal"],
    ["--data-root", "", "--kind", "longitudinal"],
    ["--data-root", "x", "--kind", "longitudinal", "--participants", "6"],
    ["--data-root", "x", "--kind", "longitudinal", "--participants", "0"],
    ["--data-root", "x", "--kind", "longitudinal", "--participants", "-4"],
    ["--data-root", "x", "--kind", "nope"],
    ["--data-root", "x"],
    ["--kind", "longitudinal"],
    ["--data-root", "x", "--kind", "longitudinal", "--overwrite"],
    ["--data-root", "x", "--kind", "longitudinal", "--seed", "-1"],
    ["--data-root", "x", "--kind", "longitudinal", "--seed", "-1", "--dry-run"],
    ["--data-root", "x", "--kind", "longitudinal", "--participants", str(MAX["longitudinal"] + 4)],
    ["--data-root", "x", "--kind", "sessions", "--participants", str(MAX["sessions"] + 4)],
    ["--data-root", "x", "--kind", "episodic", "--participants", str(MAX["episodic"] + 4)],
])
def test_bad_arguments_exit_2(argv, no_build, capsys):
    with pytest.raises(SystemExit) as stopped:
        runner.main(argv)
    assert stopped.value.code == 2
    assert not os.path.exists("x")


def test_a_bucket_is_refused_naming_it(capsys):
    with pytest.raises(SystemExit):
        runner.main(["--data-root", "gs://bucket/demo", "--kind", "longitudinal"])
    assert "bucket" in capsys.readouterr().err


def test_help(capsys):
    with pytest.raises(SystemExit) as stopped:
        runner.main(["--help"])
    assert stopped.value.code == 0
    out = capsys.readouterr().out
    assert "--kind" in out and "--dry-run" in out and "empty folder" in out
    for kind, ceiling in riseup.demo.MAX_PARTICIPANTS.items():
        assert f"{ceiling} {kind}" in " ".join(out.split())
    # The room to spare, as the help words the two constants.
    assert (runner.DISK_HEADROOM, runner.DISK_RESERVE_BYTES) == (1.25, 1024**3)
    assert "a quarter more than its estimated size, and 1 GiB left free" in " ".join(out.split())


def test_out_of_memory_exits_6(tmp_path, monkeypatch, capsys):
    def out_of_memory(*args, **kwargs):
        raise MemoryError

    monkeypatch.setattr(longitudinal, "build", out_of_memory)
    assert _main(tmp_path / "root", *SMALL) == _entry.EXIT_OUT_OF_MEMORY
    assert "OUT OF MEMORY" in capsys.readouterr().err


def test_an_episodic_demo_is_written_says_its_visits_and_is_then_complete(tmp_path, capsys):
    root = tmp_path / "riseup-demo-episodic"
    assert _main(root, "--kind", "episodic", "--participants", "8") == 0
    out = capsys.readouterr().out
    description = json.loads((root / "dataset_description.json").read_text(encoding="utf-8"))
    assert description["RISEUPDemo"] == {"kind": "episodic", "seed": 0, "participants": 8}
    assert description["DeploymentRegime"] == "episodic"
    assert (root / "wearables" / "epochs" / "epoch_60s.parquet").is_file()
    assert (root / "wearables" / "epochs" / "epoch_3600s.parquet").is_file()
    assert "have an episode at a visit" in out and "missed visit" in out
    # The command is shown quoted for this platform's shell (PowerShell quotes a comma list), as the runner prints it.
    signal_column = processes.join_for_shell(["--signal-column", "enmo,hr_avg,eda_scl_mean"])
    assert "riseup.run.windowing" in out and signal_column in out
    assert "30 sessions in the participants file" in out
    assert _main(root, "--kind", "episodic", "--participants", "8") == _entry.EXIT_ALREADY_COMPLETE


def test_the_kinds_are_the_packages():
    import riseup.demo

    kind = next(a for a in runner.build_parser()._actions if "--kind" in a.option_strings)
    assert tuple(kind.choices) == riseup.demo.KINDS


def test_durations_are_said_as_estimates():
    words = riseup.demo.duration_words
    assert [words(3), words(22.4), words(88), words(768), words(4 * 3600)] == [
        "about 5 s", "about 20 s", "about 90 s", "about 13 min", "about 4.0 h"]
