"""``io/processes``: alive, started when, launched detached, asked to stop -- on POSIX and on Windows."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap

import pytest

from riseup.preprocessing.io import processes, run_marker
from riseup.run import _entry


def test_this_process_is_alive_and_a_finished_one_is_not():
    assert processes.alive(os.getpid())
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    assert not processes.alive(child.pid)


@pytest.mark.parametrize("pid", [0, -1])
def test_an_id_naming_no_single_process_is_never_alive(pid):
    """0 and -1 name a process group, or every process, to ``kill`` and ``waitpid``."""
    assert not processes.alive(pid)
    assert not processes.reap(pid)


def test_a_start_time_tells_a_process_from_another():
    mine = processes.started(os.getpid())
    assert mine is not None and processes.started(os.getpid()) == mine
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        theirs = processes.started(child.pid)
        assert theirs is not None and theirs != mine
    finally:
        child.kill()
        child.wait()


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no zombies, and nothing to reap")
def test_an_exited_child_is_reaped_and_then_reads_as_gone():
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    while not processes.reap(child.pid):
        pass
    assert not processes.alive(child.pid)


HOLDER = textwrap.dedent("""
    import signal, sys, time
    from riseup.preprocessing.io import processes, run_marker
    from riseup.run import _entry
    signal.signal(signal.SIGTERM, _entry._stop)
    processes.listen_for_stop(sys.argv[2], every=0.1)
    with run_marker.hold(sys.argv[1], command="test"):
        print("holding", flush=True)
        time.sleep(60)
""")


def test_a_stop_file_runs_the_sigterm_handler_and_the_marker_goes(tmp_path):
    """Windows' Stop (no SIGTERM to send), checked on every OS: a clean exit, 143, no marker left."""
    stop_file = tmp_path / "stop"
    proc = subprocess.Popen([sys.executable, "-c", HOLDER, str(tmp_path), str(stop_file)],
                            stdout=subprocess.PIPE, text=True, encoding="utf-8")
    assert proc.stdout.readline().strip() == "holding"
    assert (tmp_path / run_marker.MARKER).exists()
    stop_file.touch()
    assert proc.wait(timeout=30) == _entry.EXIT_STOPPED
    assert not (tmp_path / run_marker.MARKER).exists()


def test_ctrl_c_still_interrupts_a_run_that_listens_for_a_stop_file(tmp_path):
    """A Ctrl-C reaches the handler the listener replaced: Python's own, which raises ``KeyboardInterrupt``.

    The child is given Python's own handler first. A process started with SIGINT ignored (a shell's ``&`` job,
    ``nohup``) passes it on, Python keeps it at start, and the listener rightly honours it, so a test started that
    way would otherwise see no interrupt. Where SIGINT is not ignored, Python installs this very handler at start.
    """
    script = textwrap.dedent("""
        import signal, sys
        signal.signal(signal.SIGINT, signal.default_int_handler)
        from riseup.preprocessing.io import processes
        processes.listen_for_stop(sys.argv[1])
        try:
            signal.raise_signal(signal.SIGINT)
        except KeyboardInterrupt:
            print("keyboard interrupt")
    """)
    done = subprocess.run([sys.executable, "-c", script, str(tmp_path / "never")],
                          capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert done.stdout.strip() == "keyboard interrupt"


def test_a_stop_file_reaches_the_handler_installed_when_it_appears(tmp_path):
    """The training engine swaps in its own SIGTERM handler (stop at the next step): the request finds it."""
    script = textwrap.dedent("""
        import signal, sys, time
        from riseup.preprocessing.io import processes
        processes.listen_for_stop(sys.argv[1], every=0.1)
        asked = []
        signal.signal(signal.SIGTERM, lambda signum, frame: asked.append(signum))
        print("ready", flush=True)
        deadline = time.monotonic() + 30
        while not asked and time.monotonic() < deadline:
            time.sleep(0.05)
        print("stop asked" if asked else "never asked", flush=True)
    """)
    stop_file = tmp_path / "stop"
    proc = subprocess.Popen([sys.executable, "-c", script, str(stop_file)], stdout=subprocess.PIPE, text=True, encoding="utf-8")
    assert proc.stdout.readline().strip() == "ready"
    stop_file.touch()
    assert proc.stdout.readline().strip() == "stop asked"
    assert proc.wait(timeout=30) == 0


def test_listening_twice_to_one_file_starts_one_watcher(tmp_path, monkeypatch):
    monkeypatch.setattr(processes, "_listening", {})
    import signal

    previous = signal.getsignal(signal.SIGINT)
    try:
        first = processes.listen_for_stop(tmp_path / "stop", every=60)
        assert processes.listen_for_stop(tmp_path / "stop", every=60) is first
        assert processes.listen_for_stop(None) is None
    finally:
        signal.signal(signal.SIGINT, previous)


@pytest.mark.skipif(sys.platform != "win32", reason="a console of its own is Windows' half of a session of its own")
def test_a_launched_process_has_a_console_of_its_own():
    """Closing the dashboard's console ends every process attached to it; a launched run is not one of them."""
    probe = textwrap.dedent("""
        import ctypes, json
        from ctypes import wintypes
        ids = (wintypes.DWORD * 64)()
        n = ctypes.WinDLL("kernel32").GetConsoleProcessList(ids, 64)
        print(json.dumps(list(ids[:n])))
    """)
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=60,
                         **processes.launch_options(), encoding="utf-8").stdout
    assert os.getpid() not in json.loads(out)


def test_launch_options_give_a_session_or_a_console_of_its_own():
    options = processes.launch_options()
    if sys.platform == "win32":
        assert options == {"creationflags": subprocess.CREATE_NO_WINDOW}
    else:
        assert options == {"start_new_session": True}


GIB = 1024 ** 3


def _machine(monkeypatch, *, cores=16, memory=64 * GIB, cores_limit=None, memory_limit=None) -> None:
    monkeypatch.setattr(os, "process_cpu_count", lambda: cores)
    monkeypatch.setattr(processes, "machine_memory_bytes", lambda: memory)
    monkeypatch.setattr(processes, "container_cores", lambda: cores_limit)
    monkeypatch.setattr(processes, "container_memory_bytes", lambda: memory_limit)


def test_the_default_pool_size_fits_a_windows_process_pool(monkeypatch):
    _machine(monkeypatch, cores=128)
    expected = processes.WINDOWS_MAX_POOL_WORKERS if sys.platform == "win32" else 128
    assert processes.default_workers() == expected
    _machine(monkeypatch, cores=None)
    assert processes.default_workers() == 1


def test_the_default_pool_size_is_the_cores_this_process_may_use(monkeypatch):
    """The cores the process may run on (its affinity), and a container's quota below them: one answer, which the
    dashboard's description of the computer reads too."""
    _machine(monkeypatch, cores=16, cores_limit=4)
    assert processes.cpu_allowance() == (4, True) and processes.default_workers() == 4
    _machine(monkeypatch, cores=16, cores_limit=32)
    assert processes.cpu_allowance() == (16, False) and processes.default_workers() == 16
    monkeypatch.setattr(os, "cpu_count", lambda: 64)  # the machine's: not what this process may use
    assert processes.default_workers() == 16


def test_a_measured_allowance_a_worker_caps_the_pool_by_the_memory_it_may_use(monkeypatch):
    """A tenth kept free: 0.9 x memory over the allowance, never below one; the cores still cap it."""
    _machine(monkeypatch, cores=32, memory=16 * GIB)
    assert processes.default_workers(per_worker_bytes=3 * GIB // 2) == 9         # 0.9 x 16 / 1.5 = 9.6
    assert processes.default_workers() == 32, "no allowance measured: the cores alone"
    _machine(monkeypatch, cores=32, memory=64 * GIB, memory_limit=26 * GIB)       # a Workbench app's cap
    assert processes.memory_allowance() == (26 * GIB, True)
    assert processes.default_workers(per_worker_bytes=3 * GIB // 2) == 15
    _machine(monkeypatch, cores=4, memory=64 * GIB)
    assert processes.default_workers(per_worker_bytes=3 * GIB // 2) == 4
    _machine(monkeypatch, cores=8, memory=1 * GIB)
    assert processes.default_workers(per_worker_bytes=3 * GIB // 2) == 1
    _machine(monkeypatch, cores=8, memory=None)
    assert processes.default_workers(per_worker_bytes=3 * GIB // 2) == 8, "memory unread: the cores alone"
    with pytest.raises(ValueError, match="per_worker_bytes"):
        processes.default_workers(per_worker_bytes=0)


def test_a_stream_round_sizes_its_pool_by_its_measured_process(monkeypatch):
    from riseup.models.novelty import rounds

    _machine(monkeypatch, cores=32, memory=16 * GIB)
    assert rounds.PROCESS_BYTES == 3 * GIB // 2
    assert rounds.default_workers() == processes.default_workers(per_worker_bytes=rounds.PROCESS_BYTES) == 9


def test_a_memory_warning_is_said_only_when_close_to_what_the_process_may_use(monkeypatch):
    _machine(monkeypatch, memory=16 * GIB)
    assert processes.memory_warning(14 * GIB, what="the record step") is None
    said = processes.memory_warning(15 * GIB, what="the record step")
    assert said.startswith("the record step would hold about 15.00 GiB") and "this computer has 16.00 GiB" in said
    _machine(monkeypatch, memory=64 * GIB, memory_limit=8 * GIB)
    assert "container may use 8.00 GiB" in processes.memory_warning(10 * GIB, what="these arrays")
    _machine(monkeypatch, memory=None)
    assert processes.memory_warning(10 ** 15, what="these arrays") is None


def test_the_peak_memory_is_this_processs_and_grows_with_it():
    before = processes.peak_rss_bytes()
    held = bytearray(64 * 1024 ** 2)
    after = processes.peak_rss_bytes()
    assert before > 0 and after >= before
    del held
    from riseup.models.io import runs
    from riseup.models.train import device

    assert runs.peak_rss_bytes is processes.peak_rss_bytes, "one definition, below models, re-exported"
    assert device.peak_rss_bytes() > 0


# --- macOS's allocator: a process about to start returns the memory it frees --------


def test_on_macos_a_process_about_to_start_is_told_to_return_freed_memory(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    env = {"PATH": "/usr/bin"}
    assert processes.return_freed_memory(env) is True
    assert env == {"PATH": "/usr/bin", "MallocLargeCache": "0"}, "the name libmalloc reads, exactly"
    assert processes.MALLOC_LARGE_CACHE_ENV == "MallocLargeCache"


@pytest.mark.parametrize("value", ["1", "0", ""])
def test_a_value_the_user_set_is_never_overridden(monkeypatch, value):
    monkeypatch.setattr(sys, "platform", "darwin")
    env = {"MallocLargeCache": value}
    assert processes.return_freed_memory(env) is False
    assert env == {"MallocLargeCache": value}


@pytest.mark.parametrize("platform", ["win32", "linux"])
def test_on_windows_and_linux_nothing_is_set(monkeypatch, platform):
    monkeypatch.setattr(sys, "platform", platform)
    env = {"PATH": "x"}
    assert processes.return_freed_memory(env) is False
    assert env == {"PATH": "x"}


# --- a command shown for copying ----------------------------------------------------

#: Words a shown command carries: a Windows path, one with a space and a quote, a flag with a
#: value, a placeholder, an empty value, and characters PowerShell reads as syntax.
SHOWN_WORDS = ["C:\\dev\\aou\\data\\AoU", "C:\\My data\\it's.csv", "--theme.font=sans serif",
               "/data/labels/<name>.parquet", "", "a,b", "@x", "$HOME", "x;y", "#1", "~/x", "1e-3"]


def test_on_posix_a_shown_command_is_quoted_as_shlex_quotes_it(monkeypatch):
    import shlex

    monkeypatch.setattr(processes.os, "name", "posix")
    assert [processes.quote_for_shell(w) for w in SHOWN_WORDS] == [shlex.quote(w) for w in SHOWN_WORDS]
    assert processes.join_for_shell(["python", *SHOWN_WORDS]) == shlex.join(["python", *SHOWN_WORDS])


def test_on_windows_a_shown_command_is_quoted_for_powershell(monkeypatch):
    monkeypatch.setattr(processes.os, "name", "nt")
    quote = processes.quote_for_shell
    assert quote("C:\\dev\\aou\\data\\AoU") == "C:\\dev\\aou\\data\\AoU"  # a plain path stays bare
    assert quote("riseup.run.coverage") == "riseup.run.coverage"
    assert quote("--data-root") == "--data-root"
    assert quote("C:\\My data\\it's.csv") == "'C:\\My data\\it''s.csv'"  # a quote is doubled
    assert quote("") == "''"
    for word in ["a,b", "@x", "$HOME", "x;y", "#1", "~/x", "(x)", "{x}", "a`b", 'a"b']:
        assert quote(word) == f"'{word}'"
    # A quoted program needs PowerShell's call operator to run.
    assert processes.join_for_shell(["C:\\Program Files\\Python\\python.exe", "-m", "x"]) == (
        "& 'C:\\Program Files\\Python\\python.exe' -m x"
    )
    assert processes.join_for_shell(["python", "-m", "x"]) == "python -m x"


@pytest.mark.skipif(sys.platform != "win32", reason="PowerShell is Windows' shell for shown commands")
@pytest.mark.parametrize("shell", ["powershell.exe", "pwsh.exe"])
def test_powershell_reads_a_shown_command_back_word_for_word(shell):
    """Windows PowerShell 5.1 (every Windows) and PowerShell 7, where installed, give the program
    exactly the words quoted. An empty word is left out: PowerShell 5.1 drops it."""
    import shutil

    if shutil.which(shell) is None:
        pytest.skip(f"{shell} is not installed")
    words = [w for w in SHOWN_WORDS if w]
    script = "import json, sys; print(json.dumps(sys.argv[1:]))"
    command = processes.join_for_shell([sys.executable, "-c", script, *words])
    done = subprocess.run([shell, "-NoProfile", "-NonInteractive", "-Command", command],
                          capture_output=True, text=True, encoding="utf-8", timeout=120, check=True)
    assert json.loads(done.stdout) == words


# --- the interpreter a shown command starts with ------------------------------------


def _interpreters(tmp_path):
    """Two folders each holding a ``python`` that is one file (hard links, which Windows makes without
    privileges): two environments over one base Python, as ``uv tool install`` and a ``python`` on PATH are."""
    name = "python.exe" if sys.platform == "win32" else "python"
    base = tmp_path / "base" / name
    base.parent.mkdir()
    base.write_bytes(b"")
    tool, other = tmp_path / "tool" / name, tmp_path / "other" / name
    for link in (tool, other):
        link.parent.mkdir()
        os.link(base, link)
    return tool, other


def test_a_shown_command_says_python_where_path_finds_this_interpreter(tmp_path, monkeypatch):
    tool, _ = _interpreters(tmp_path)
    monkeypatch.setattr(processes.sys, "executable", str(tool))
    monkeypatch.setattr(processes.shutil, "which", lambda name: str(tool))
    assert processes.python_word() == "python"
    assert processes.runner_command("e4", ["--data-root", "x"]) == "python -m riseup.run.e4 --data-root x"


def test_a_shown_command_names_this_interpreter_where_path_finds_another(tmp_path, monkeypatch):
    """After ``uv tool install`` the ``python`` on PATH is not the tool's, even when both link to one base Python:
    a command starting with it fails with ``No module named riseup``. So the shown command names this one."""
    tool, other = _interpreters(tmp_path)
    monkeypatch.setattr(processes.sys, "executable", str(tool))
    for found in (str(other), None):  # another environment's python, or none on PATH at all
        monkeypatch.setattr(processes.shutil, "which", lambda name, found=found: found)
        assert processes.python_word() == str(tool)
        assert processes.runner_command("e4", []) == processes.join_for_shell([str(tool), "-m", "riseup.run.e4"])


def test_an_interpreter_path_with_a_space_is_quoted_for_this_machines_shell(monkeypatch):
    spaced = "C:\\Program Files\\riseup\\python.exe" if sys.platform == "win32" else "/opt/my tools/riseup/bin/python"
    monkeypatch.setattr(processes, "python_word", lambda: spaced)
    command = processes.runner_command("coverage", ["--apply"])
    if sys.platform == "win32":
        assert command == f"& '{spaced}' -m riseup.run.coverage --apply"
    else:
        import shlex

        assert shlex.split(command) == [spaced, "-m", "riseup.run.coverage", "--apply"]
