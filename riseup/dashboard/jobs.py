"""Launch a preprocessing run detached, find it again, stop it, read its log.

**A long job never runs inside the app**.
Streamlit re-runs its script on every click and a session ends when the
browser tab closes; a build can take hours. So a run is started as its own
process in its own session (on Windows, its own console) -- it outlives the
page and the console the app was started from, and the page can be closed
and reopened -- and the app keeps only a small record of what it started.

**The record lives on this machine, never in the dataset**
(``~/.riseup/runs/<id>/``, or under ``$RISEUP_HOME``): the command, the
process id, when it started, how many batches were already written, the log,
and the outcome file the runner writes on exit (``riseup.run._entry``,
``RISEUP_RESULT_JSON``). A dataset may be a bucket, which cannot be appended
to, and the records are about what this machine ran, not about the data.

**What the record does not do** is decide whether a dataset is busy. The
dataset's own run marker, and ``riseup.run.status``, answer that for runs
started anywhere; the runner's own refusal is the lock. The record is what
lets the app offer Stop and a resume *with the same settings* for runs it
started itself.

**A run is its process id and that process's start time.** A process id is
handed out again once its process is gone (after a restart, or in a container
started afresh), so the id alone cannot tell the run from a later, unrelated
process given the same number. The start time is recorded at launch
(``io/processes.started``), and a run reads as running only while a process
with that id *and* that start time exists; a record that cannot show which
process it launched is never read as running, so **Stop** never signals a
process this app cannot show it started.

**A short step that writes nothing** -- a runner's ``--dry-run``, which reads
and checks in seconds -- is run and waited for (:func:`run_now`), not
launched: there is nothing to come back to, so it keeps no record, and what
it says (its output, its refusal in its own words, its outcome record) is
handed straight back to the page.
"""

from __future__ import annotations

import dataclasses
import datetime as _dt
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time
import typing as t
import uuid

from riseup.preprocessing.io import processes
from riseup.run import _entry

#: Overrides where the app keeps its records (default ``~/.riseup``).
HOME_ENV: str = "RISEUP_HOME"

RECORD_NAME = "run.json"
LOG_NAME = "output.log"
OUTCOME_NAME = "outcome.json"
#: The file whose appearance asks a run to stop, on Windows (``io/processes.request_stop``).
STOP_NAME = "stop"

#: States of a launched run.
RUNNING = "running"
FINISHED = "finished"
#: The process is gone and wrote no outcome: killed from outside, or the machine restarted
#: (its process id may since belong to another process).
VANISHED = "vanished"


def runs_dir() -> pathlib.Path:
    """Where run records are kept."""
    home = os.environ.get(HOME_ENV)
    base = pathlib.Path(home) if home else pathlib.Path.home() / ".riseup"
    return base / "runs"


@dataclasses.dataclass(frozen=True)
class RunRecord:
    """A run this app launched.

    Attributes
    ----------
    run_id : str
    runner : str
        ``"e4"``, ``"eplus_materialize"``, ...
    root : str
        The dataset, as the app opened it.
    argv : tuple of str
        The runner's arguments, exactly as passed.
    command : str
        The command as a user would type it.
    pid : int
    started_utc : str
    done_at_start : int
        Batches already written when it started; a resumed run's pace is
        measured from here.
    folder : pathlib.Path
    process_started : str or None
        When the launched process started, as ``io/processes.started`` read
        it at launch: what tells this run's process from a later one given the
        same ``pid``. ``None`` when the machine could not say, or in a record
        written before it was kept; such a run is never read as running.
    """

    run_id: str
    runner: str
    root: str
    argv: tuple[str, ...]
    command: str
    pid: int
    started_utc: str
    done_at_start: int
    folder: pathlib.Path
    process_started: str | None = None

    @property
    def started(self) -> _dt.datetime:
        return _dt.datetime.fromisoformat(self.started_utc)

    @property
    def log_path(self) -> pathlib.Path:
        return self.folder / LOG_NAME

    @property
    def outcome_path(self) -> pathlib.Path:
        return self.folder / OUTCOME_NAME

    @property
    def overwrote(self) -> bool:
        return "--overwrite" in self.argv


def _now() -> _dt.datetime:
    return _dt.datetime.now(_dt.timezone.utc)


def launch(
    runner: str,
    argv: t.Sequence[str],
    *,
    root: str,
    command: str,
    done_at_start: int = 0,
    module: str | None = None,
) -> RunRecord:
    """Start ``python -m riseup.run.<runner> argv`` detached, and record it.

    The run uses this app's own interpreter, so it runs exactly the RISE UP
    the page is showing. It gets its own session, on Windows its own console
    (``io/processes.launch_options``), so closing the page, the app or the
    console it was started from does not stop it. On macOS it is started with
    the allocator setting that returns the memory it frees
    (``io/processes.return_freed_memory``), unless the user set one. ``module``
    replaces ``riseup.run.<runner>``; tests launch a stand-in runner with it.
    """
    run_id = f"{_now():%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:6]}"
    folder = runs_dir() / run_id
    folder.mkdir(parents=True, exist_ok=False)
    env = {**os.environ, _entry.RESULT_ENV: str(folder / OUTCOME_NAME),
           processes.STOP_FILE_ENV: str(folder / STOP_NAME), "PYTHONUNBUFFERED": "1"}
    processes.return_freed_memory(env)  # macOS: the run returns the memory it frees
    with open(folder / LOG_NAME, "wb") as log:
        process = subprocess.Popen(  # noqa: S603 -- a fixed module and parser-checked arguments
            [sys.executable, "-m", module or f"riseup.run.{runner}", *argv],
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=env,
            **processes.launch_options(),
        )
    record = RunRecord(
        run_id=run_id,
        runner=runner,
        root=str(root),
        argv=tuple(argv),
        command=command,
        pid=process.pid,
        started_utc=_now().isoformat(timespec="seconds"),
        done_at_start=int(done_at_start),
        folder=folder,
        process_started=processes.started(process.pid),
    )
    fields = dataclasses.asdict(record)
    fields["folder"] = str(folder)
    (folder / RECORD_NAME).write_text(json.dumps(fields, indent=2), encoding="utf-8", newline="\n")
    return record


def _read(folder: pathlib.Path) -> RunRecord | None:
    try:
        fields = json.loads((folder / RECORD_NAME).read_text(encoding="utf-8"))
        fields["argv"] = tuple(fields["argv"])
        fields["folder"] = folder
        return RunRecord(**fields)
    except (OSError, ValueError, TypeError, KeyError):
        return None


def runs_for(root: str, *, limit: int | None = None) -> list[RunRecord]:
    """Runs this app launched on ``root``, newest first."""
    base = runs_dir()
    if not base.is_dir():
        return []
    records = [r for r in (_read(f) for f in base.iterdir() if f.is_dir()) if r is not None]
    mine = sorted((r for r in records if r.root == str(root)), key=lambda r: r.started_utc,
                  reverse=True)
    return mine[:limit] if limit is not None else mine


def outcome(record: RunRecord) -> dict | None:
    """What the runner recorded on its way out, or ``None`` while it runs."""
    try:
        return json.loads(record.outcome_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _alive(pid: int) -> bool:
    # Collect it first if it is this app's own child that has exited, or a
    # finished run would linger as a zombie and still read as alive (POSIX).
    return not processes.reap(pid) and processes.alive(pid)


def _is_running(record: RunRecord) -> bool:
    """Whether the process this app launched for ``record`` is still running.

    The process id must be alive *and* its process must have started when the
    launched one did (:attr:`RunRecord.process_started`): a later process
    given the same id is not the run. A record without a start time cannot
    show which process it launched, and is never read as running.
    """
    if record.process_started is None or not _alive(record.pid):
        return False
    return processes.started(record.pid) == record.process_started


def state(record: RunRecord) -> str:
    """:data:`RUNNING`, :data:`FINISHED` (it wrote an outcome) or :data:`VANISHED`."""
    if record.outcome_path.exists():
        return FINISHED
    return RUNNING if _is_running(record) else VANISHED


def stop(record: RunRecord) -> bool:
    """Ask the run to stop, as Ctrl-C would. Returns whether it was still running.

    SIGTERM, which every runner turns into a clean exit (``_entry``): the
    marker is removed, and a batch is written whole or not at all, so the
    store stays resumable. On Windows, which has no SIGTERM to send, a file in
    the run's record folder that the runner watches and turns into the same
    exit (``io/processes.request_stop``). Sent to the runner alone, not its
    process group: worker processes are the runner's to shut down. Sent only
    to the process this app launched (:func:`state`), never to a later one
    given its id.
    """
    if state(record) != RUNNING:
        return False
    return processes.request_stop(record.pid, record.folder / STOP_NAME)


def tail(record: RunRecord, n: int = 30, *, redraws: bool = False) -> list[str]:
    """The last ``n`` lines of the run's output.

    A progress bar redraws itself with carriage returns, so each ``\\r``
    starts a line too; the bar's intermediate states are not worth showing.
    ``\\r\\n`` is one line end: a runner's output on Windows ends its lines so.

    ``redraws=True`` keeps every redraw as a line of its own, for reading how
    far a bar has come (``viz.views.run_progress``): a line printed after a
    bar's redraw on the same line (a warning) would otherwise hide the bar's
    latest state.
    """
    try:
        with open(record.log_path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - 64_000))
            text = handle.read().decode("utf-8", errors="replace").replace("\r\n", "\n")
    except OSError:
        return []
    lines = [part for line in text.split("\n") for part in (line.split("\r") if redraws else line.split("\r")[-1:])]
    return [line for line in lines if line.strip()][-n:]


@dataclasses.dataclass(frozen=True)
class Finished:
    """A short step run to the end (:func:`run_now`).

    Attributes
    ----------
    exit_code : int or None
        The runner's exit code; ``None`` when it did not finish within the time given.
    output, errors : str
        What it printed, and what it printed as a refusal or an error (its own words).
    outcome : dict or None
        Its outcome record (``riseup.run._entry``), or ``None`` if it wrote none.
    """

    exit_code: int | None
    output: str
    errors: str
    outcome: dict | None


def run_now(
    runner: str,
    argv: t.Sequence[str],
    *,
    timeout: float,
    module: str | None = None,
) -> Finished:
    """Run ``python -m riseup.run.<runner> argv`` and wait for it: a ``--dry-run``, never a long job.

    Its own process and this app's interpreter, as :func:`launch`, so it runs
    the RISE UP the page shows and nothing it imports (torch, a fit's
    threads) shares the app's process. The outcome record goes to a temporary
    folder and is read back; nothing is recorded under :func:`runs_dir`.
    ``module`` replaces ``riseup.run.<runner>`` (tests).
    """
    with tempfile.TemporaryDirectory() as folder:
        target = pathlib.Path(folder) / OUTCOME_NAME
        env = {**os.environ, _entry.RESULT_ENV: str(target), "PYTHONUNBUFFERED": "1"}
        processes.return_freed_memory(env)  # macOS: the step returns the memory it frees
        try:
            done = subprocess.run(  # noqa: S603 -- a fixed module and parser-checked arguments
                [sys.executable, "-m", module or f"riseup.run.{runner}", *argv],
                capture_output=True, text=True, encoding="utf-8", timeout=timeout, env=env, stdin=subprocess.DEVNULL,
            )
        except subprocess.TimeoutExpired as expired:
            def text(value: t.Any) -> str:
                return value.decode("utf-8", "replace") if isinstance(value, bytes) else (value or "")

            return Finished(exit_code=None, output=text(expired.stdout), errors=text(expired.stderr), outcome=None)
        try:
            recorded = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            recorded = None
    return Finished(exit_code=done.returncode, output=done.stdout, errors=done.stderr, outcome=recorded)


def wait(record: RunRecord, *, timeout: float, every: float = 0.25) -> str:
    """Wait up to ``timeout`` seconds for a launched run to end; its :func:`state` then.

    For a step known to take seconds (writing a label file, freezing a split),
    so the page can show its outcome rather than a progress bar. It waits for
    the process to be gone, not only for its outcome: the outcome is written
    on the way out, and until the process has exited the dataset's process
    scan (``riseup.run.status``) still counts it as writing.
    """
    deadline = time.monotonic() + timeout
    while _is_running(record) and time.monotonic() < deadline:
        time.sleep(every)
    return state(record)


def last_ended(root: str) -> float | None:
    """When a run this app launched on ``root`` last wrote its outcome (seconds since the epoch), if one has."""
    ended = []
    for record in runs_for(root):
        try:
            ended.append(record.outcome_path.stat().st_mtime)
        except OSError:
            continue  # still running, or gone without an outcome
    return max(ended, default=None)


def latest_for(root: str, runner: str | None = None) -> RunRecord | None:
    """The most recent run this app launched on ``root`` (with ``runner``, if given)."""
    for record in runs_for(root):
        if runner is None or record.runner == runner:
            return record
    return None


__all__ = [
    "FINISHED",
    "Finished",
    "HOME_ENV",
    "RUNNING",
    "RunRecord",
    "VANISHED",
    "last_ended",
    "latest_for",
    "launch",
    "outcome",
    "run_now",
    "runs_dir",
    "runs_for",
    "state",
    "stop",
    "tail",
    "wait",
]
