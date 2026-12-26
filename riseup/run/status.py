"""Is a RISE UP run writing or reading this dataset right now? From its marker, its readers, then the processes.

The dashboard asks this before it offers to launch anything. Three sources, in
order of how much they can be trusted:

1. **The dataset's run marker** (``io/run_marker``), written by every runner
   while it works. Authoritative for any run started since markers existed,
   from the dashboard or a terminal alike.
2. **The model runs registered as reading the dataset** (``run_marker.reading``),
   on this machine or another: a run that would write the dataset refuses while
   one is registered.
3. **A scan of this machine's processes**, for a run the marker cannot vouch
   for: one started before markers existed, or by an older copy of RISE UP.
   A process counts when its command line runs a RISE UP runner --
   ``python -m riseup.run.<name>`` or ``scripts/**/run_*.py`` -- with a
   ``--data-root`` that resolves to this dataset. POSIX only (``ps``); where
   ``ps`` is unavailable the scan reports nothing and says it could not look.

Both are **evidence, not locks**: the runner's own refusal is the lock. This
module only tells a person what is going on before they press a button.
"""

from __future__ import annotations

import dataclasses
import os
import re
import shlex
import shutil
import subprocess
import typing as t
from pathlib import Path

from riseup.preprocessing import datasets
from riseup.preprocessing.io import paths
from riseup.preprocessing.io import run_marker

if t.TYPE_CHECKING:  # pragma: no cover
    import pyarrow.fs

#: A command line that runs a RISE UP runner.
_RUNNER = re.compile(r"(?:-m\s+riseup\.run\.(\w+))|(?:scripts/(?:\w+/)?run_(\w+)\.py)")

#: Where a runner reads its dataset from when ``--data-root`` is not given: only
#: ``riseup.run.aou`` has a default, and only where All of Us's package is installed (the public
#: package ships without it); every other runner requires the flag.
_DEFAULT_ROOTS: dict[str, str] = {"aou": "data/AoU"} if datasets.pathway_available("aou") else {}


@dataclasses.dataclass(frozen=True)
class Run:
    """A run found writing or reading a dataset.

    Attributes
    ----------
    source : {"marker", "reader", "process"}
        Which evidence found it.
    state : str
        For a marker or a reader, ``run_marker.LIVE`` / ``STALE`` /
        ``UNVERIFIABLE``; for a process, ``LIVE``.
    pid : int or None
    host : str or None
    command : str
    started_utc : str or None
    """

    source: str
    state: str
    pid: int | None
    host: str | None
    command: str
    started_utc: str | None

    @property
    def blocks_launch(self) -> bool:
        """Whether this run must stop a new one starting (a stale marker does not)."""
        return self.state != run_marker.STALE


@dataclasses.dataclass(frozen=True)
class Status:
    """Everything known about runs on one dataset."""

    runs: tuple[Run, ...]
    scanned_processes: bool

    @property
    def busy(self) -> bool:
        return any(r.blocks_launch for r in self.runs)


def _resolves_to(candidate: str, root: Path, cwd: Path) -> bool:
    try:
        path = Path(candidate)
        path = path if path.is_absolute() else cwd / path
        return path.resolve() == root.resolve()
    except OSError:
        return False


def _data_root_of(words: list[str]) -> str | None:
    for i, word in enumerate(words):
        if word == "--data-root" and i + 1 < len(words):
            return words[i + 1]
        if word.startswith("--data-root="):
            return word.split("=", 1)[1]
    return None


def _process_cwd(pid: int) -> Path | None:
    """A process's working directory, where the platform says (Linux)."""
    try:
        return Path(os.readlink(f"/proc/{pid}/cwd"))
    except OSError:
        return None


def scan_processes(root: paths.StorePath) -> tuple[list[Run], bool]:
    """Runner processes on this machine whose dataset is ``root``.

    Returns the runs found and whether the scan could look at all. A bucket
    root is compared as text; a local root by resolved path, relative paths
    taken from the process's own working directory where the platform says
    and from this one otherwise.
    """
    if shutil.which("ps") is None:
        return [], False
    try:
        out = subprocess.run(["ps", "-eo", "pid=,args="], capture_output=True, text=True, encoding="utf-8",
                             timeout=10, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return [], False
    remote = "://" in str(root)  # a bucket URI: compared as text
    runs: list[Run] = []
    for line in out.splitlines():
        match = _RUNNER.search(line)
        if match is None:
            continue
        pid_text, _, args = line.strip().partition(" ")
        if not pid_text.isdigit() or int(pid_text) == os.getpid():
            continue
        name = match.group(1) or match.group(2)
        try:
            words = shlex.split(args)
        except ValueError:
            words = args.split()
        given = _data_root_of(words) or _DEFAULT_ROOTS.get(name)
        if given is None:
            continue
        if remote:
            hit = given.rstrip("/") == str(root).rstrip("/")
        else:
            cwd = _process_cwd(int(pid_text)) or Path.cwd()
            hit = _resolves_to(given, Path(root), cwd)
        if hit:
            runs.append(Run("process", run_marker.LIVE, int(pid_text), None, args.strip(), None))
    return runs, True


def running_on(
    root: paths.StorePath, *, filesystem: "pyarrow.fs.FileSystem | None" = None
) -> Status:
    """What is running on the dataset at ``root``: its marker, its registered readers, then this machine's processes.

    A process already named by the marker or a reader's registration is not reported twice.
    """
    runs: list[Run] = []
    marker = run_marker.read_marker(root, filesystem)
    if marker is not None:
        runs.append(Run("marker", run_marker.marker_state(marker), marker.get("pid"),
                        marker.get("host"), str(marker.get("command", "")),
                        marker.get("started_utc")))
    for _, record in run_marker.read_readers(root, filesystem):
        runs.append(Run("reader", run_marker.marker_state(record), record.get("pid"), record.get("host"),
                        str(record.get("command", "")), record.get("started_utc")))
    scanned, looked = scan_processes(root)
    named = {r.pid for r in runs if r.source in ("marker", "reader")}
    runs += [r for r in scanned if r.pid not in named]
    return Status(runs=tuple(runs), scanned_processes=looked)


__all__ = ["Run", "Status", "running_on", "scan_processes"]
