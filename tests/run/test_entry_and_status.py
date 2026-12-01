"""The shared runner entry (refusal, clean stop) and ``riseup.run.status``."""

from __future__ import annotations

import json
import os
import pathlib
import signal
import socket
import subprocess
import sys
import textwrap
import time

import pytest

from riseup.preprocessing.io import paths, processes, run_marker
from riseup.run import _entry, status
from tests._requires import needs_aou


def _ask_to_stop(proc: subprocess.Popen, stop_file: pathlib.Path) -> None:
    """The dashboard's Stop: SIGTERM, and on Windows, which has no SIGTERM to send, the stop file."""
    if processes.STOP_BY_FILE:
        stop_file.touch()
    else:
        proc.send_signal(signal.SIGTERM)


def _live_marker(root: pathlib.Path) -> None:
    (root / run_marker.MARKER).write_text(json.dumps({
        "host": socket.gethostname(), "pid": os.getpid(), "command": "python -m riseup.run.aou",
        "started_utc": "2026-09-18T10:00:00Z"}), encoding="utf-8", newline="\n")


@needs_aou
def test_a_runner_refuses_a_busy_dataset_with_exit_code_four(tmp_path, capsys):
    from tests.preprocessing.datasets.aou.conftest import build_local_root
    import riseup.run.aou as aou

    root = build_local_root(tmp_path / "aou", n_persons=4, n_days=5)
    _live_marker(root)
    code = aou.main(["--local", "--data-root", str(root), "--wear-rule", "hr_coverage", "--no-qc"])
    assert code == _entry.EXIT_RUN_IN_PROGRESS
    assert "REFUSING TO START" in capsys.readouterr().err
    assert not (root / "wearables").exists()


def test_no_runner_spells_a_shared_exit_code_as_a_literal():
    """A runner returns ``_entry``'s constants, so a launcher reading them reads every runner alike."""
    import ast

    shared = {_entry.EXIT_ALREADY_COMPLETE, _entry.EXIT_RUN_IN_PROGRESS, _entry.EXIT_STOPPED, _entry.EXIT_OUT_OF_MEMORY}
    literal = []
    for path in sorted(pathlib.Path(_entry.__file__).parent.glob("*.py")):
        if path.name == "_entry.py":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (isinstance(node, ast.Return) and isinstance(node.value, ast.Constant)
                    and type(node.value.value) is int and node.value.value in shared):
                literal.append(f"run/{path.name}:{node.lineno} returns {node.value.value}")
    assert literal == []


@needs_aou
def test_a_dry_run_is_not_refused_and_writes_no_marker(tmp_path):
    from tests.preprocessing.datasets.aou.conftest import build_local_root
    import riseup.run.aou as aou

    root = build_local_root(tmp_path / "aou", n_persons=4, n_days=5)
    code = aou.main(["--local", "--data-root", str(root), "--wear-rule", "hr_coverage", "--dry-run"])
    assert code == 0 and run_marker.read_marker(root) is None


def test_sigterm_unwinds_and_removes_the_marker(tmp_path):
    """The dashboard's Stop: a clean exit (143) and no marker left behind."""
    script = textwrap.dedent(f"""
        import sys, time
        from riseup.preprocessing.io import run_marker
        from riseup.run import _entry
        def run(args):
            with run_marker.hold({str(tmp_path)!r}, command="test"):
                print("holding", flush=True)
                time.sleep(60)
            return 0
        sys.exit(_entry.run_main("test", run, lambda argv: None, []))
    """)
    stop_file = tmp_path / "stop"
    proc = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True,
                            env={**os.environ, processes.STOP_FILE_ENV: str(stop_file)}, encoding="utf-8")
    assert proc.stdout.readline().strip() == "holding"
    assert (tmp_path / run_marker.MARKER).exists()
    _ask_to_stop(proc, stop_file)
    assert proc.wait(timeout=30) == _entry.EXIT_STOPPED
    assert not (tmp_path / run_marker.MARKER).exists()


def test_the_command_line_is_recorded_as_a_user_would_type_it():
    _entry.run_main("axivity", lambda args: 0, lambda argv: None, ["--data-root", "my data"])
    assert _entry.command_line("axivity") == "python -m riseup.run.axivity --data-root 'my data'"


def test_the_outcome_is_written_where_the_launcher_asked(tmp_path, monkeypatch):
    target = tmp_path / "outcome.json"
    monkeypatch.setenv(_entry.RESULT_ENV, str(target))

    def run(args):
        _entry.report(refused=[{"participant_id": "sub-1", "reason": "dst"}])
        return 0

    assert _entry.run_main("axivity", run, lambda argv: None, ["--data-root", "x"]) == 0
    record = json.loads(target.read_text(encoding="utf-8"))
    assert record["exit_code"] == 0 and record["runner"] == "axivity"
    assert record["refused"] == [{"participant_id": "sub-1", "reason": "dst"}]
    assert record["command"] == "python -m riseup.run.axivity --data-root x"


def test_the_outcome_appears_whole_or_not_at_all(tmp_path, monkeypatch):
    """A launcher reads the run as finished once the file exists (``jobs.state``), so the outcome is
    renamed into place written, never written in place, where it could be read half-written."""
    target = tmp_path / "outcome.json"
    monkeypatch.setenv(_entry.RESULT_ENV, str(target))
    seen = []
    rename = paths.replace_into_place

    def watched(tmp, final):
        seen.append((final.exists(), json.loads(tmp.read_text(encoding="utf-8"))["exit_code"]))
        rename(tmp, final)

    monkeypatch.setattr(paths, "replace_into_place", watched)
    assert _entry.run_main("axivity", lambda args: 0, lambda argv: None, []) == 0
    assert seen == [(False, 0)], "renamed once, finished, onto no file"
    assert [p.name for p in tmp_path.iterdir()] == ["outcome.json"]


def test_no_outcome_file_unless_asked_and_one_run_does_not_leak_into_the_next(tmp_path, monkeypatch):
    monkeypatch.delenv(_entry.RESULT_ENV, raising=False)
    _entry.run_main("axivity", lambda a: _entry.report(n_written=5) or 0, lambda argv: None, [])
    assert not list(tmp_path.iterdir())
    target = tmp_path / "outcome.json"
    monkeypatch.setenv(_entry.RESULT_ENV, str(target))
    _entry.run_main("axivity", lambda a: 1, lambda argv: None, [])
    record = json.loads(target.read_text(encoding="utf-8"))
    assert record["exit_code"] == 1 and "n_written" not in record


def test_on_macos_a_runs_worker_processes_return_freed_memory_and_the_callers_environment_is_put_back(monkeypatch):
    """macOS's allocator reads ``MallocLargeCache`` when a process starts, so a runner cannot change its own; it sets
    the variable in its environment, which every worker process it starts inherits, and puts it back on its way out,
    so a runner called in-process leaves the caller's environment as it was. A value the user set is theirs."""
    name = processes.MALLOC_LARGE_CACHE_ENV
    monkeypatch.delenv(_entry.RESULT_ENV, raising=False)
    monkeypatch.delenv(name, raising=False)
    seen = []

    def run(args):
        seen.append(os.environ.get(name))
        return 0

    monkeypatch.setattr(sys, "platform", "darwin")
    assert _entry.run_main("axivity", run, lambda argv: None, []) == 0
    assert seen == ["0"] and name not in os.environ
    monkeypatch.setenv(name, "1")
    _entry.run_main("axivity", run, lambda argv: None, [])
    assert seen[-1] == "1" and os.environ[name] == "1"
    monkeypatch.delenv(name)
    monkeypatch.setattr(sys, "platform", "linux")
    _entry.run_main("axivity", run, lambda argv: None, [])
    assert seen[-1] is None and name not in os.environ


def test_a_stopped_run_records_its_exit_code(tmp_path):
    target = tmp_path / "outcome.json"
    script = textwrap.dedent("""
        import sys, time
        from riseup.run import _entry
        def run(args):
            print("running", flush=True)
            time.sleep(60)
            return 0
        sys.exit(_entry.run_main("test", run, lambda argv: None, []))
    """)
    proc = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True,
                            env={**os.environ, _entry.RESULT_ENV: str(target),
                                 processes.STOP_FILE_ENV: str(tmp_path / "stop")}, encoding="utf-8")
    assert proc.stdout.readline().strip() == "running"
    _ask_to_stop(proc, tmp_path / "stop")
    assert proc.wait(timeout=30) == _entry.EXIT_STOPPED
    assert json.loads(target.read_text(encoding="utf-8"))["exit_code"] == _entry.EXIT_STOPPED


def test_a_warning_is_printed_as_one_plain_line(tmp_path):
    """A stand-in runner whose library code warns, as ``models.tasks.support`` does of the sessions a label file left
    out: its output, as the dashboard's log shows it (``dashboard.jobs.tail``), is ``Warning: <message>`` on one line,
    with no path, line number, category or line of code; and a runner called in-process leaves the caller's
    ``warnings.formatwarning`` as it found it."""
    import types
    import warnings

    from riseup.dashboard import jobs

    message = ("2 of the 40 sessions of the label file are left out: they hold no window of the study (sub-1, "
               "sub-2)")
    library = tmp_path / "standin_support.py"
    library.write_text(textwrap.dedent(f"""
        import warnings
        def build_units():
            warnings.warn({message!r}, UserWarning, stacklevel=2)
    """), encoding="utf-8", newline="\n")
    script = textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {str(tmp_path)!r})
        import standin_support
        from riseup.run import _entry
        def run(args):
            units = standin_support.build_units(
            )
            print("planned", flush=True)
            return 0
        sys.exit(_entry.run_main("test", run, lambda argv: None, []))
    """)
    log = tmp_path / "run.log"
    env = {k: v for k, v in os.environ.items() if k != "PYTHONWARNINGS"}
    with open(log, "wb") as out:
        done = subprocess.run([sys.executable, "-c", script], stdout=out, stderr=subprocess.STDOUT,
                              env={**env, "PYTHONUNBUFFERED": "1"}, timeout=120, check=False)
    assert done.returncode == 0, log.read_text(encoding="utf-8")
    shown = jobs.tail(types.SimpleNamespace(log_path=log))
    assert shown == [f"Warning: {message}", "planned"], shown
    assert not any(word in "\n".join(shown) for word in ("UserWarning", "standin_support", ".py:", "build_units("))

    before = warnings.formatwarning
    assert _entry.run_main("test", lambda args: 0, lambda argv: None, []) == 0
    assert warnings.formatwarning is before
    assert _entry.plain_warning(UserWarning("left out"), UserWarning, "x.py", 3, "warn(") == (
        f"{_entry.WARNING_LEAD}left out\n")


def test_the_dashboards_own_warnings_are_one_plain_line_in_its_terminal():
    """The app builds units in its own process (through its cache), and ``models.tasks.support`` warns there of the
    sessions a label file left out: the terminal ``riseup-dashboard`` was started from showed Python's two lines, the
    path and the line of code. Started by ``dashboard.cli``, the app prints each as the runners do, one plain line;
    the server itself is a stand-in that warns as the app's cache would. ``cli.run`` puts the caller's
    ``warnings.formatwarning`` back when the app stops. Its own address line comes first on stdout."""
    pytest.importorskip("streamlit")
    from riseup.dashboard import cli

    message = ("2 of the 40 sessions of the label file are left out: they hold no window of the study (sub-1, "
               "sub-2)")
    script = textwrap.dedent(f"""
        import warnings
        from streamlit.web import bootstrap
        from riseup.dashboard import cli

        def serve(script, is_hello, args, flag_options):
            warnings.warn({message!r}, UserWarning, stacklevel=2)
            print("served", flush=True)

        bootstrap.load_config_options = lambda **kwargs: None
        bootstrap.run = serve
        before = warnings.formatwarning
        assert cli.main(["--headless"]) == 0
        assert warnings.formatwarning is before
    """)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONWARNINGS"}
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, encoding="utf-8",
                          env={**env, "PYTHONUNBUFFERED": "1"}, timeout=120, check=False)
    assert done.returncode == 0, done.stderr
    assert done.stderr == f"{_entry.WARNING_LEAD}{message}\n", done.stderr
    address, served = done.stdout.splitlines()
    assert address == cli.address_line(int(address.rsplit(":", 1)[1])), done.stdout
    assert served == "served"


# --- status ------------------------------------------------------------------------


def test_status_reports_a_marker(tmp_path):
    _live_marker(tmp_path)
    found = status.running_on(tmp_path)
    assert found.busy and found.runs[0].source == "marker"


@pytest.mark.skipif(sys.platform == "win32", reason="the process scan reads `ps`, which Windows lacks; there it says it could not look, and the run marker answers")
def test_status_finds_a_runner_process_with_no_marker(tmp_path):
    """A run started before markers existed is still seen, by its command line."""
    dataset = tmp_path / "EP"
    dataset.mkdir()
    fake = tmp_path / "scripts" / "eplus" / "run_eplus.py"
    fake.parent.mkdir(parents=True)
    fake.write_text("import time\ntime.sleep(60)\n", encoding="utf-8", newline="\n")
    proc = subprocess.Popen([sys.executable, str(fake), "--data-root", str(dataset)])
    try:
        deadline = time.time() + 10
        found = status.running_on(dataset)
        while not found.busy and time.time() < deadline:
            time.sleep(0.2)
            found = status.running_on(dataset)
        assert found.scanned_processes
        assert [r.pid for r in found.runs] == [proc.pid]
        assert not status.running_on(tmp_path / "elsewhere").busy
    finally:
        proc.kill()
        proc.wait()


def test_a_stale_marker_does_not_block_a_launch(tmp_path):
    (tmp_path / run_marker.MARKER).write_text(json.dumps({
        "host": socket.gethostname(), "pid": 999_999_9, "command": "x"}), encoding="utf-8", newline="\n")
    found = status.running_on(tmp_path)
    assert found.runs and not found.busy
