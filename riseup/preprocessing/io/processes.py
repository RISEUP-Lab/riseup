"""This machine's processes: is one alive, when did it start, how to launch one detached and ask it to stop,
how a command shown for copying names this interpreter and is quoted for this machine's shell, what this machine
and its container let a process use, and how much memory this process has used.

The dashboard's job records (``riseup.dashboard.jobs``) and the dataset's run
marker (:mod:`riseup.preprocessing.io.run_marker`) ask the same questions of a
process id, and the answers are calls that differ by operating system. They
live here, once, below both (``preprocessing`` imports nothing above it).

**POSIX** (macOS, Linux): signal 0 says whether a process exists, ``/proc`` or
``ps`` when it started, and SIGTERM asks it to stop -- every runner turns
SIGTERM into a clean exit (``riseup.run._entry``), so the marker is removed and
the store stays resumable.

**Windows** has none of these: signal 0 is ``CTRL_C_EVENT`` there, there is no
``/proc`` or ``ps``, and ``os.kill`` with SIGTERM is ``TerminateProcess``,
which runs no handler and leaves the marker behind. So on Windows the first two
answers come from ``psutil``, and a stop request is a **file** the run watches
(:func:`listen_for_stop`, started by ``_entry.run_main``): when it appears, the
run's own SIGTERM handler runs in its main thread, exactly as SIGTERM would run
it on POSIX. A file rather than a console event (``CTRL_BREAK_EVENT``), because
a console event reaches only a process sharing the sender's console, and a run
launched to outlive the dashboard's console (:func:`launch_options`) shares none.

**What a process may use** is asked once, here: the cores (:func:`cpu_allowance`: the cores this process may run
on, ``os.process_cpu_count``, capped by a container's quota) and the memory (:func:`memory_allowance`: the
computer's, capped by a container's limit), each with whether a container's limit is why. The dashboard's
description of the computer (``riseup.dashboard.machine``), a pool's default size (:func:`default_workers`) and
a runner's memory warning (:func:`memory_warning`) read the same answers. :func:`peak_rss_bytes` is the one
measure of this process's peak memory, which every run's outcome and every fit round's manifest record.
:func:`return_freed_memory` gives a process about to start on macOS the allocator setting that returns the memory it
frees, which macOS's default keeps.
"""

from __future__ import annotations

import math
import os
import pathlib
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import typing as t

#: Whether a stop request on this machine is a file the run watches (Windows) rather than SIGTERM.
STOP_BY_FILE: bool = os.name == "nt"

#: The environment variable naming the file whose appearance asks a run to stop (Windows; see the module).
STOP_FILE_ENV: str = "RISEUP_STOP_FILE"

#: The most worker processes ``concurrent.futures.ProcessPoolExecutor`` accepts on Windows, which waits on
#: them with ``WaitForMultipleObjects`` (64 handles, three its own); more raises ``ValueError``.
WINDOWS_MAX_POOL_WORKERS: int = 61

#: Where a container's limits are read (cgroup v2, the Workbench app's; absent on macOS and Windows).
_CGROUP: pathlib.Path = pathlib.Path("/sys/fs/cgroup")


def alive(pid: int) -> bool:
    """Whether a process with id ``pid`` exists on this machine.

    A process another user owns exists (whether it is the one the caller means
    is the caller's question: :func:`started`). An id of 0 or below names no
    single process and is never alive. On POSIX an exited child of this process
    that has not been collected (a zombie) still exists: see :func:`reap`.
    """
    if pid <= 0:
        return False
    if os.name == "nt":
        import psutil

        return psutil.pid_exists(pid)
    try:
        os.kill(pid, 0)
    except PermissionError:
        return True  # alive, owned by someone else
    except OSError:
        return False
    return True


def reap(pid: int) -> bool:
    """Collect ``pid`` if it is a child of this process that has exited; whether it was.

    On POSIX an exited child lingers as a zombie, and still answers to
    :func:`alive`, until its parent collects it. Windows has no zombies, and
    nothing to collect: ``False``.
    """
    if os.name == "nt" or pid <= 0:
        return False
    try:
        reaped, _ = os.waitpid(pid, os.WNOHANG)
    except OSError:  # ChildProcessError: not this process's child, so not ours to collect
        return False
    return reaped == pid


def started(pid: int) -> str | None:
    """When process ``pid`` started, as this machine says; ``None`` when it cannot say.

    Opaque text, only ever compared with itself, so that a later process given
    the same id is not mistaken for this one: on Linux the start in clock ticks
    since boot, with the boot's id (``/proc``); on Windows the creation time
    ``psutil`` reads; elsewhere ``ps``'s start time, to the second
    (``ps -o lstart=``, in the C locale so the text does not change with the user's).
    """
    if os.name == "nt":
        import psutil

        try:
            return f"created {psutil.Process(int(pid)).create_time()!r}"
        except (psutil.Error, ValueError):
            return None
    try:
        stat = pathlib.Path(f"/proc/{int(pid)}/stat").read_text(encoding="utf-8")
        boot = pathlib.Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip()
    except OSError:
        pass
    else:
        fields = stat.rpartition(")")[2].split()  # after the command name, which may hold spaces
        if len(fields) > 19:
            return f"boot {boot} tick {fields[19]}"  # field 22 of proc(5), the start time
    try:
        done = subprocess.run(  # noqa: S603,S607 -- a fixed command and a number
            ["ps", "-o", "lstart=", "-p", str(int(pid))],
            capture_output=True, text=True, encoding="utf-8", timeout=10, env={**os.environ, "LC_ALL": "C"},
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    text = done.stdout.strip()
    return text if done.returncode == 0 and text else None


def launch_options() -> dict[str, t.Any]:
    """``subprocess.Popen`` keyword arguments for a process that outlives this one's terminal.

    POSIX: a session of its own (``start_new_session``), so the terminal's
    hang-up and Ctrl-C do not reach it. Windows: a console of its own, without
    a window (``CREATE_NO_WINDOW``), so closing this console does not end it,
    and the worker processes it starts open no windows either.
    """
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NO_WINDOW}
    return {"start_new_session": True}


def request_stop(pid: int, stop_file: str | os.PathLike[str]) -> bool:
    """Ask process ``pid`` to stop as SIGTERM would; whether the request was made.

    POSIX: SIGTERM, to that process alone (its workers are its own to shut
    down). Windows: ``stop_file`` is created, which the run watches
    (:func:`listen_for_stop`, through :data:`STOP_FILE_ENV`). The caller checks
    first that ``pid`` is the process it means.
    """
    if STOP_BY_FILE:
        pathlib.Path(stop_file).touch()
        return True
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return False
    return True


def listen_for_stop(stop_file: str | os.PathLike[str] | None, *, every: float = 0.5) -> threading.Thread | None:
    """When ``stop_file`` appears, run this process's SIGTERM handler in its main thread.

    For Windows, where nothing can send SIGTERM (see the module); ``riseup.run._entry``
    calls it there, after installing its handler. It works on any OS, so a test
    on POSIX exercises it too. Called from the main thread (it installs a signal
    handler). Returns the watching thread, a daemon, or ``None`` when no file is named.

    How the request reaches the main thread: the watcher raises SIGINT, the one
    signal that wakes a main thread blocked in ``time.sleep`` or a lock wait on
    Windows (measured on Windows 11: a SIGTERM raised from a thread waited out a
    20-second sleep; a SIGINT ended it within the second), and the SIGINT
    handler installed here, finding a stop requested,
    calls whatever SIGTERM handler is installed at that moment -- ``_entry``'s,
    which exits with 143, or the training engine's, which stops at the next step.
    A SIGINT with no stop requested (Ctrl-C) goes to the handler it replaced.
    """
    if not stop_file:
        return None
    path = os.fspath(stop_file)
    if path in _listening:  # once per file: a second watcher would raise a second stop mid-unwind
        return _listening[path]
    requested = threading.Event()
    previous = signal.getsignal(signal.SIGINT)

    def on_sigint(signum: int, frame: t.Any) -> t.Any:
        if requested.is_set():
            handler = signal.getsignal(signal.SIGTERM)
            if callable(handler):
                return handler(signal.SIGTERM, frame)
            raise SystemExit(128 + signal.SIGTERM)
        if previous is signal.SIG_IGN:
            return None
        if callable(previous):
            return previous(signum, frame)
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, on_sigint)

    def watch() -> None:
        while not os.path.exists(path):
            time.sleep(every)
        requested.set()
        if hasattr(signal, "pthread_kill"):  # POSIX: to the main thread, so its wait is interrupted
            signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)
        else:  # Windows: the C runtime's raise(), whose SIGINT sets the event a blocked main thread waits on
            signal.raise_signal(signal.SIGINT)

    thread = threading.Thread(target=watch, name="riseup-stop-request", daemon=True)
    thread.start()
    _listening[path] = thread
    return thread


#: The stop files this process already watches (:func:`listen_for_stop`).
_listening: dict[str, threading.Thread] = {}


#: A character that keeps a word of a shown command from being typed bare into PowerShell: anything but
#: letters, digits, ``_`` and ``%+=:./\-``. A space, a quote, ``,`` (an array), ``@`` (splatting), ``$``,
#: ``;``, ``#``, ``~`` or a bracket each mean the word is quoted.
_POWERSHELL_UNSAFE = re.compile(r"[^\w%+=:./\\-]", re.ASCII)


def quote_for_shell(word: str) -> str:
    """One word of a command shown for copying, quoted for the shell a user types it into.

    POSIX: ``shlex.quote``, for ``sh``, ``bash`` and ``zsh``. Windows:
    PowerShell, the shell the install page uses: a word of safe characters
    stays bare, any other becomes a PowerShell literal string, single-quoted
    with each ``'`` doubled. ``shlex.quote`` would write a quote as ``'"'"'``,
    which PowerShell does not read. ``cmd.exe``, which reads single quotes as
    part of the word, is not supported.
    """
    if os.name != "nt":
        return shlex.quote(word)
    if word and not _POWERSHELL_UNSAFE.search(word):
        return word
    return "'" + word.replace("'", "''") + "'"


def join_for_shell(words: t.Sequence[str]) -> str:
    """A command shown for copying, each word quoted by :func:`quote_for_shell`.

    POSIX: ``shlex.join``. On Windows, a program whose name had to be quoted
    is preceded by ``&``, PowerShell's call operator, without which a quoted
    name is a string rather than a command.
    """
    if os.name != "nt":
        return shlex.join(words)
    quoted = [quote_for_shell(word) for word in words]
    if quoted and quoted[0] != words[0]:
        quoted.insert(0, "&")
    return " ".join(quoted)


def python_word() -> str:
    """The word a command shown for copying starts with to run this Python: ``python``, or its path.

    ``python`` where the ``python`` this machine's ``PATH`` finds is this
    interpreter: the same file **in the same folder**, since the folder is what
    makes an interpreter a virtual environment's, the one ``riseup`` is
    installed in (two environments' ``python`` may link to one base Python).
    Otherwise this interpreter's own path, unquoted (:func:`join_for_shell`
    quotes it). After ``uv tool install`` the ``python`` on ``PATH``, where
    there is one, is not the tool's own, and a command starting with it fails
    with ``No module named riseup``. The jobs the dashboard launches run this
    interpreter itself (``riseup.dashboard.jobs``).
    """
    executable = sys.executable
    found = shutil.which("python")
    if not executable or (found and _same_interpreter(found, executable)):
        return "python"
    return executable


def _same_interpreter(a: str, b: str) -> bool:
    """Whether two interpreter paths are one file in one folder (one environment's)."""
    same_folder = (os.path.normcase(os.path.dirname(os.path.abspath(a)))
                   == os.path.normcase(os.path.dirname(os.path.abspath(b))))
    try:
        return same_folder and os.path.samefile(a, b)
    except OSError:
        return False


def runner_command(runner: str, argv: t.Sequence[str]) -> str:
    """``python -m riseup.run.<runner> argv`` as a user types it on this machine.

    The interpreter named by :func:`python_word`, every word quoted for this
    machine's shell (:func:`join_for_shell`). What every command shown for
    copying is spelled with: the dashboard's (``viz.views.preprocess``,
    ``viz.views.model``) and those a runner prints with a path in it.
    """
    return join_for_shell([python_word(), "-m", f"riseup.run.{runner}", *argv])


#: The share of the memory a process may use that a run plans to fill: a tenth is kept free, for the interpreter,
#: the operating system and what an estimate misses (the rule a Workbench app's cap is sized by).
MEMORY_SHARE: float = 0.9


class MemoryCeiling(MemoryError):
    """A planned refusal: an estimate above a memory ceiling the run was given, raised before anything is allocated.

    A ``MemoryError``, so a caller catching those catches it; but not the computer running out, and said as a
    refusal, in its own words (``riseup.run._entry``, exit 1). ``models.data.arrays.MemoryLimitExceeded`` is one.
    """


def _within(own: int | None, limit: int | None) -> tuple[int | None, bool]:
    """What may be used, and whether ``limit`` is why."""
    if limit is not None and (own is None or limit < own):
        return limit, True
    return own, False


def cpu_allowance() -> tuple[int | None, bool]:
    """The processor cores this process may use, and whether a container's limit is why.

    The cores the operating system lets this process run on (``os.process_cpu_count``: its affinity, where the
    platform has one), capped by a container's quota (:func:`container_cores`). ``None`` where neither can be read.
    """
    return _within(os.process_cpu_count(), container_cores())


def machine_memory_bytes() -> int | None:
    """The computer's memory, whatever a container allows; ``None`` where it cannot be read.

    POSIX: the physical pages times their size (``os.sysconf``). Windows, which has no ``sysconf``: ``psutil``.
    """
    if os.name == "nt":
        import psutil

        return int(psutil.virtual_memory().total)
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return None


def memory_allowance() -> tuple[int | None, bool]:
    """The memory this process may use, and whether a container's limit is why.

    The computer's (:func:`machine_memory_bytes`), capped by a container's limit (:func:`container_memory_bytes`,
    the Workbench app's ``memory.max``). ``None`` where neither can be read.
    """
    return _within(machine_memory_bytes(), container_memory_bytes())


def memory_free_bytes() -> int | None:
    """The memory free for a new process now: what the computer could give without taking it from programs already
    running, capped by the room left under a container's limit; ``None`` where it cannot be read.

    ``psutil``'s *available* memory, on every OS (a dependency of RISE UP's everywhere); where an environment lacks
    it, Linux's ``MemAvailable`` (``/proc/meminfo``). A container's room is ``memory.max`` less ``memory.current``. A moment's reading, which
    other programs change: a caller says it is one, and asks again rather than keeping it.
    """
    free: int | None = None
    try:
        import psutil
    except ImportError:
        try:
            with open("/proc/meminfo", encoding="utf-8") as meminfo:
                for line in meminfo:
                    if line.startswith("MemAvailable:"):
                        free = int(line.split()[1]) * 1024
                        break
        except (OSError, ValueError, IndexError):
            free = None
    else:
        free = int(psutil.virtual_memory().available)
    cap = container_memory_bytes()
    if cap is not None:
        try:
            used = int((_CGROUP / "memory.current").read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            used = None
        if used is not None:
            free = max(0, cap - used) if free is None else min(free, max(0, cap - used))
    return free


def default_workers(per_worker_bytes: int | None = None) -> int:
    """How many worker processes a pool starts when not told: the cores this process may use, and no more than the
    memory holds.

    The cores are :func:`cpu_allowance`'s (a container's quota applied). With ``per_worker_bytes``, the memory one
    worker was measured to hold, the count is also capped at :data:`MEMORY_SHARE` of :func:`memory_allowance` over
    it, never below one; a caller with no measured figure passes none, and its pool is capped by the cores alone.
    At most :data:`WINDOWS_MAX_POOL_WORKERS` on Windows, where a process pool refuses more. A number given
    explicitly (``--workers``) is the caller's and is not changed. The count decides how fast a pool works, never
    what it writes: every caller numbers its parts by their place, not by the order they finish in.
    """
    cores, _ = cpu_allowance()
    n = cores or 1
    if per_worker_bytes is not None:
        if per_worker_bytes <= 0:
            raise ValueError(f"per_worker_bytes must be positive, got {per_worker_bytes}")
        memory, _ = memory_allowance()
        if memory is not None:
            n = min(n, max(1, int(MEMORY_SHARE * memory // per_worker_bytes)))
    return min(n, WINDOWS_MAX_POOL_WORKERS) if os.name == "nt" else n


def memory_warning(n_bytes: int, *, what: str) -> str | None:
    """A plain warning when ``what`` would hold more than :data:`MEMORY_SHARE` of the memory this process may use;
    ``None`` when it fits, or when the memory cannot be read.

    A warning, never a refusal: an estimate is not a measurement, and the reader decides. ``what`` names the thing
    estimated, as a sentence's subject ("the record step").
    """
    from riseup.preprocessing.io import budget

    memory, limited = memory_allowance()
    if memory is None or n_bytes <= MEMORY_SHARE * memory:
        return None
    where = "this computer's container may use" if limited else "this computer has"
    return (f"{what} would hold about {budget.human(n_bytes)} in memory, and {where} {budget.human(memory)}: "
            "close other programs before it runs, or run it on a computer with more memory")


def peak_rss_bytes() -> int | None:
    """Peak resident memory of this process so far: the one measure every run records.

    ``ru_maxrss`` is bytes on macOS and kilobytes on Linux. A process-wide high water mark, of this process alone
    (a pool's worker processes are not counted): a round records the value at its end, which bounds its own peak.
    Windows has no ``resource`` module (it is imported here, not at module level, so this module loads there): its
    measure is the peak working set, through ``psutil``. ``None`` on any other platform without ``resource``: no
    number rather than a wrong one.
    """
    try:
        import resource
    except ImportError:
        if sys.platform == "win32":
            import psutil

            return int(psutil.Process().memory_info().peak_wset)
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


#: The environment variable with which macOS's allocator returns a freed large block to the system at once
#: (:func:`return_freed_memory`); libmalloc reads it when a process starts.
MALLOC_LARGE_CACHE_ENV: str = "MallocLargeCache"


def return_freed_memory(env: t.MutableMapping[str, str]) -> bool:
    """Set ``env`` so that a process started with it on macOS returns the memory it frees; whether it was set.

    By default macOS's allocator keeps a freed large block for reuse, so a process's resident memory, and its peak,
    count memory it has already let go: by default a build of long Axivity recordings can hold twice as much
    resident memory at its peak as with ``MallocLargeCache=0``, or more; the tables are identical, and the build is
    somewhat slower when the memory is returned. With the variable a Mac uses the memory the stated figures describe,
    as Windows and Linux do.

    The allocator reads the variable once, when a process starts, so it can be given only to a process about to
    start: the runs the dashboard launches (``riseup.dashboard.jobs``), and the worker processes a runner starts
    (``riseup.run._entry.run_main`` sets it in the runner's own environment, which they inherit). A run started from a
    terminal keeps the default for its own process unless the command is prefixed with ``MallocLargeCache=0``.

    Only on macOS: elsewhere ``env`` is left as it is. A value ``env`` already holds, the user's own, is never
    overridden. The variable is undocumented (``man malloc`` does not name it): on a macOS that ignores it, nothing
    changes.
    """
    if sys.platform != "darwin" or MALLOC_LARGE_CACHE_ENV in env:
        return False
    env[MALLOC_LARGE_CACHE_ENV] = "0"
    return True


def container_memory_bytes(path: pathlib.Path = _CGROUP / "memory.max") -> int | None:
    """The container's memory cap (``memory.max``, the Workbench app's cap), or ``None`` where there is none to
    read (another platform, or ``max``)."""
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return int(text) if text.isdigit() else None


def container_cores(path: pathlib.Path = _CGROUP / "cpu.max") -> int | None:
    """The processor cores the container may use (``cpu.max``'s quota over its period, rounded up as a pool sizing
    itself would), or ``None`` where there is no limit to read (another platform, or ``max``)."""
    try:
        quota, period = path.read_text(encoding="utf-8").split()
        return max(1, math.ceil(int(quota) / int(period)))
    except (OSError, ValueError, ZeroDivisionError):  # no file, or `max`: no limit
        return None


__all__ = [
    "MALLOC_LARGE_CACHE_ENV",
    "MEMORY_SHARE",
    "MemoryCeiling",
    "STOP_BY_FILE",
    "STOP_FILE_ENV",
    "WINDOWS_MAX_POOL_WORKERS",
    "alive",
    "container_cores",
    "container_memory_bytes",
    "cpu_allowance",
    "default_workers",
    "join_for_shell",
    "launch_options",
    "listen_for_stop",
    "machine_memory_bytes",
    "memory_free_bytes",
    "memory_allowance",
    "memory_warning",
    "peak_rss_bytes",
    "python_word",
    "quote_for_shell",
    "reap",
    "request_stop",
    "return_freed_memory",
    "runner_command",
    "started",
]
