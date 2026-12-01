"""``riseup.dashboard.jobs``: launch detached, find again, stop, read the log.

A stand-in runner (a module on ``PYTHONPATH``, run through ``_entry.run_main``
like every real one) prints, then waits; the real runners are exercised by
the Preprocess tab's end-to-end test.
"""

from __future__ import annotations

import json
import os
import sys
import textwrap
import time

import pytest

from riseup.dashboard import jobs
from riseup.preprocessing.io import processes
from riseup.run import _entry

FAKE = textwrap.dedent("""
    import sys, time
    from riseup.run import _entry

    def run(args):
        print("first line", flush=True)
        print("progress 50%\\rprogress 100%", flush=True)
        _entry.report(n_written=3, refused=[{"participant_id": "p1", "reason": "dst"}])
        time.sleep(float(sys.argv[1]) if len(sys.argv) > 1 else 0)
        return 0

    if __name__ == "__main__":
        sys.exit(_entry.run_main("fake", run, lambda argv: None, []))
""")


@pytest.fixture
def fake(tmp_path, monkeypatch):
    (tmp_path / "fake_runner.py").write_text(FAKE, encoding="utf-8", newline="\n")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(tmp_path), *sys.path]))
    monkeypatch.setenv(jobs.HOME_ENV, str(tmp_path / "home"))
    return tmp_path


def _launch(root, seconds: float) -> jobs.RunRecord:
    return jobs.launch("axivity", [str(seconds)], root=str(root), command="python -m fake",
                       module="fake_runner")


def _wait(record, until, timeout=30.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if until(record):
            return
        time.sleep(0.1)
    raise AssertionError(f"timed out; log: {jobs.tail(record)}")


def test_a_run_is_recorded_outside_the_dataset_and_found_again(fake):
    record = _launch(fake / "data", 0)
    assert record.folder.parent == jobs.runs_dir()
    assert str(fake / "home") in str(record.folder)
    _wait(record, lambda r: jobs.state(r) == jobs.FINISHED)
    [found] = jobs.runs_for(str(fake / "data"))
    assert found.run_id == record.run_id and found.argv == ("0",)
    assert jobs.runs_for(str(fake / "elsewhere")) == []


def test_the_outcome_carries_what_the_runner_reported(fake):
    record = _launch(fake / "data", 0)
    _wait(record, lambda r: jobs.state(r) == jobs.FINISHED)
    outcome = jobs.outcome(record)
    assert outcome["exit_code"] == 0 and outcome["n_written"] == 3
    assert outcome["refused"][0]["participant_id"] == "p1"


def test_the_log_keeps_only_the_last_state_of_a_redrawn_line(fake):
    record = _launch(fake / "data", 0)
    _wait(record, lambda r: jobs.state(r) == jobs.FINISHED)
    assert jobs.tail(record) == ["first line", "progress 100%"]


def test_stop_ends_the_run_cleanly_and_it_says_so(fake):
    record = _launch(fake / "data", 60)
    _wait(record, lambda r: "first line" in jobs.tail(r))
    assert jobs.state(record) == jobs.RUNNING
    assert jobs.stop(record)
    _wait(record, lambda r: jobs.state(r) == jobs.FINISHED)
    assert jobs.outcome(record)["exit_code"] == _entry.EXIT_STOPPED
    assert not jobs.stop(record)  # nothing left to stop


def test_a_run_that_vanished_without_an_outcome_is_told_apart(fake):
    record = _launch(fake / "data", 60)
    _wait(record, lambda r: "first line" in jobs.tail(r))
    import signal

    # Killed outright: SIGKILL; on Windows, where os.kill is TerminateProcess whatever the signal, SIGTERM.
    os.kill(record.pid, getattr(signal, "SIGKILL", signal.SIGTERM))
    _wait(record, lambda r: jobs.state(r) != jobs.RUNNING)
    assert jobs.state(record) == jobs.VANISHED and jobs.outcome(record) is None


def test_a_launched_run_records_when_its_process_started(fake):
    record = _launch(fake / "data", 60)
    assert record.process_started is not None
    _wait(record, lambda r: "first line" in jobs.tail(r))
    [found] = jobs.runs_for(str(fake / "data"))
    assert found.process_started == record.process_started  # read back from the record
    assert jobs.state(found) == jobs.RUNNING
    assert jobs.stop(found)
    _wait(found, lambda r: jobs.state(r) == jobs.FINISHED)


def _record_of(root, pid: int, process_started: str | None) -> jobs.RunRecord:
    """A record a run killed before it wrote its outcome leaves behind."""
    folder = jobs.runs_dir() / "20200101T000000-abc123"
    folder.mkdir(parents=True)
    fields = {"run_id": folder.name, "runner": "axivity", "root": str(root), "argv": [],
              "command": "python -m riseup.run.axivity", "pid": pid, "started_utc": "2020-01-01T00:00:00+00:00",
              "done_at_start": 0, "folder": str(folder)}
    if process_started is not None:
        fields["process_started"] = process_started
    (folder / jobs.RECORD_NAME).write_text(json.dumps(fields), encoding="utf-8", newline="\n")
    [record] = jobs.runs_for(str(root))
    return record


def test_a_record_whose_pid_now_belongs_to_another_process_is_not_running(fake):
    """After a restart its process id is handed to an unrelated process: never RUNNING, never signalled."""
    unrelated = os.getppid()  # alive, and not a process this app launched
    record = _record_of(fake / "data", unrelated, "Wed Jan  1 00:00:00 2020")
    assert jobs.state(record) == jobs.VANISHED
    assert not jobs.stop(record)  # Stop sends nothing to it
    assert processes.alive(unrelated)  # still alive, sent nothing


def test_a_record_that_cannot_show_its_process_is_never_running(fake):
    """A record without a start time (an older one) cannot show which process it launched."""
    record = _record_of(fake / "data", os.getppid(), None)
    assert record.process_started is None
    assert jobs.state(record) == jobs.VANISHED and not jobs.stop(record)


def test_an_unreadable_record_is_skipped(fake):
    (jobs.runs_dir() / "broken").mkdir(parents=True)
    (jobs.runs_dir() / "broken" / jobs.RECORD_NAME).write_text("{not json", encoding="utf-8", newline="\n")
    assert jobs.runs_for(str(fake / "data")) == []


def test_run_now_waits_and_hands_back_what_the_runner_said_without_a_record(fake):
    done = jobs.run_now("axivity", ["0"], timeout=60, module="fake_runner")
    assert done.exit_code == 0 and "first line" in done.output
    assert done.outcome["n_written"] == 3 and done.outcome["exit_code"] == 0
    assert jobs.runs_for(str(fake / "data")) == [] and not jobs.runs_dir().exists()


def test_run_now_reports_a_step_that_does_not_finish_in_time(fake):
    done = jobs.run_now("axivity", ["30"], timeout=2, module="fake_runner")
    assert done.exit_code is None and done.outcome is None


def test_wait_returns_once_a_short_run_has_ended(fake):
    record = _launch(fake / "data", 0)
    assert jobs.wait(record, timeout=30) == jobs.FINISHED
    assert jobs.outcome(record)["exit_code"] == 0


#: A stand-in that prints the allocator setting it was started with. Not through ``_entry.run_main``, which on a
#: Mac sets the variable for its own workers: this is the launcher's half alone.
ENV_PROBE = 'import os\nprint("MallocLargeCache=" + str(os.environ.get("MallocLargeCache")), flush=True)\n'


@pytest.mark.parametrize("platform, users, expected", [
    ("darwin", None, "0"),    # macOS: the launched run returns the memory it frees
    pytest.param("darwin", "1", "1",  # a value the user set is theirs
                 marks=pytest.mark.skipif(os.name == "nt", reason="Windows folds environment names to upper case, "
                                          "so a faked macOS cannot see the name as a Mac keeps it")),
    ("linux", None, "None"),  # elsewhere nothing is added
])
def test_a_run_launched_on_macos_returns_freed_memory_unless_the_user_said_otherwise(fake, monkeypatch, platform,
                                                                                    users, expected):
    (fake / "env_probe.py").write_text(ENV_PROBE, encoding="utf-8", newline="\n")
    monkeypatch.setattr(sys, "platform", platform)
    if users is None:
        monkeypatch.delenv(processes.MALLOC_LARGE_CACHE_ENV, raising=False)
    else:
        monkeypatch.setenv(processes.MALLOC_LARGE_CACHE_ENV, users)
    record = jobs.launch("axivity", [], root=str(fake / "data"), command="python -m env_probe", module="env_probe")
    _wait(record, lambda r: jobs.tail(r))
    assert jobs.tail(record) == [f"MallocLargeCache={expected}"]
    jobs.wait(record, timeout=30)
    done = jobs.run_now("axivity", [], timeout=60, module="env_probe")
    assert done.output.split() == [f"MallocLargeCache={expected}"]


def test_a_log_written_on_windows_reads_line_by_line(fake):
    """A runner's output on Windows ends each line with ``\\r\\n``; the ``\\r`` is no progress-bar redraw."""
    folder = jobs.runs_dir() / "20200101T000000-crlf00"
    folder.mkdir(parents=True)
    record = jobs.RunRecord(run_id=folder.name, runner="axivity", root="x", argv=(), command="x", pid=0,
                            started_utc="2020-01-01T00:00:00+00:00", done_at_start=0, folder=folder)
    record.log_path.write_bytes(b"first line\r\nprogress 50%\rprogress 100%\r\nlast\r\n")
    assert jobs.tail(record) == ["first line", "progress 100%", "last"]


def test_redraws_keeps_every_state_of_a_bar_for_reading_its_count(tmp_path):
    """``redraws=True`` keeps each redraw as a line, so a warning printed after a bar's redraw on the same line cannot
    hide the bar's latest state; by default the redraws are dropped, as the output box shows them."""
    record = jobs.RunRecord(run_id="r", runner="demo", root="x", argv=(), command="x", pid=0,
                            started_utc="2026-01-01T00:00:00+00:00", done_at_start=0, folder=tmp_path)
    record.log_path.write_bytes(b"bar 1/3\rbar 2/3\rWarning: slow\nbar 3/3\r\n")
    assert jobs.tail(record) == ["Warning: slow", "bar 3/3"]
    assert jobs.tail(record, redraws=True) == ["bar 1/3", "bar 2/3", "Warning: slow", "bar 3/3"]
