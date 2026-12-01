"""A marker saying a run is writing this store, so a second one does not start.

Two runs writing one store at once interleave their shards and finalize each
other's half-built tables, and nothing downstream could tell. So every runner
**holds** a marker while it works -- ``_RUNNING.json`` at the **dataset root** --
and refuses to start while a live one is there. The marker is written by the
runner itself, so it covers a run started from a terminal as well as one the
dashboard launched.

**One marker per dataset, not per store.** The stores of one root depend on
each other: an EmbracePlus tables run reads the segment index an index rebuild
is replacing (and ``--overwrite`` deletes ``cache/`` whole, which would delete a
marker kept inside it), and a feature sweep reads the canonical tables a
rebuild is replacing. So one RISE UP run writes a dataset at a time. The cost is
that two feature sweeps of one dataset run one after the other.

**Live, stale, or unverifiable.** A marker names the machine and the process
that wrote it. On the same machine, whether that process is still alive is a
fact (:func:`marker_state`): a dead process left a *stale* marker behind -- a
crash, a ``kill -9``, a machine that went down -- and the next run replaces it.
A marker written on *another* machine cannot be checked from here, so it is
*unverifiable*: the runner refuses, as it would for a live one, and says how
old the marker is. Clearing it is a deliberate act (:func:`clear_marker`),
never an automatic one.

**Where it is written.** After a runner has checked its arguments, answered a
dry run and refused an already-finished store, and **before** it deletes or
writes anything: a run that stops early leaves no marker, and a run that
deletes leaves one for as long as the store is in flux.

**On a bucket the check and the write are not atomic.** A local store creates
the marker with ``O_EXCL``, so two runs racing for it cannot both win; object
storage has no such primitive through ``pyarrow.fs``, so there the window
between checking and writing stays open. It is milliseconds against runs of
hours, and the marker is a guard against a mistake, not a lock against an
adversary.

Nothing reads a store's top level generically, so the marker is never mistaken
for data: the readers address tables by exact path or by the ``shard_*`` and
``epoch_*s`` name patterns, and ``features/`` is listed for directories only.
"""

from __future__ import annotations

import contextlib
import datetime as _dt
import json
import os
import socket
import typing as t
from pathlib import Path

from riseup.preprocessing.io import paths, processes

if t.TYPE_CHECKING:  # pragma: no cover
    import pyarrow.fs

#: The marker's file name, at the dataset root.
MARKER: str = "_RUNNING.json"

#: What :func:`marker_state` returns.
LIVE: str = "live"
STALE: str = "stale"
UNVERIFIABLE: str = "unverifiable"

#: The exit code of a run stopped by SIGTERM (128 + 15, the shell's convention),
#: which unwinds through :func:`hold` and so removes the marker. Defined at this
#: layer, below both, because the runners (``riseup.run._entry``) and the
#: training engine (``riseup.models.train.engine``) each raise it.
EXIT_STOPPED: int = 143


class RunInProgress(RuntimeError):
    """A live or unverifiable marker is present, so this run must not start."""

    def __init__(self, marker: dict, state: str, path: paths.StorePath):
        self.marker, self.state, self.path = marker, state, path
        started = marker.get("started_utc", "an unknown time")
        where = (
            f"process {marker.get('pid')} on this machine"
            if state == LIVE
            else f"process {marker.get('pid')} on {marker.get('host')!r}, which cannot be checked from here"
        )
        super().__init__(
            f"Another run is writing this dataset: {where}, started {started}, running "
            f"`{marker.get('command', '?')}`. Wait for it to finish"
            + ("." if state == LIVE else f", or clear {path} if you know it has stopped.")
        )


def marker_path(store_dir: paths.StorePath) -> paths.StorePath:
    """Where the marker of the dataset at ``store_dir`` lives."""
    return paths.join(store_dir, MARKER)


def read_marker(
    store_dir: paths.StorePath, filesystem: "pyarrow.fs.FileSystem | None" = None
) -> dict | None:
    """The marker in ``store_dir``, or ``None``. An unreadable marker reads as an empty one."""
    path = marker_path(store_dir)
    if not paths.exists(path, filesystem):
        return None
    try:
        return json.loads(paths.read_text(path, filesystem))
    except (ValueError, OSError):
        return {}


def marker_state(marker: dict) -> str:
    """:data:`LIVE`, :data:`STALE` or :data:`UNVERIFIABLE`.

    Same machine: the writer's process is alive (live) or not (stale). Another
    machine, or a marker too damaged to name one: unverifiable.
    """
    host, pid = marker.get("host"), marker.get("pid")
    if host != socket.gethostname() or not isinstance(pid, int):
        return UNVERIFIABLE
    return LIVE if processes.alive(pid) else STALE


def age(marker: dict, *, now: _dt.datetime | None = None) -> _dt.timedelta | None:
    """How long ago the marker was written, when it says."""
    try:
        started = _dt.datetime.strptime(marker["started_utc"], "%Y-%m-%dT%H:%M:%SZ")
    except (KeyError, TypeError, ValueError):
        return None
    now = now or _dt.datetime.now(_dt.timezone.utc).replace(tzinfo=None)
    return now - started


def clear_marker(
    store_dir: paths.StorePath, filesystem: "pyarrow.fs.FileSystem | None" = None
) -> None:
    """Remove a marker deliberately -- for one left by a run on another machine."""
    path = marker_path(store_dir)
    if paths.exists(path, filesystem):
        paths.remove_file(path, filesystem)


def _body(command: str, build_id: str | None) -> str:
    return json.dumps(
        {
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "command": command,
            "started_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "build_id": build_id,
        },
        indent=2,
    )


def _create(path: paths.StorePath, text: str, filesystem) -> None:
    if filesystem is None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        return
    paths.write_text(path, text, filesystem)


@contextlib.contextmanager
def hold(
    store_dir: paths.StorePath,
    *,
    command: str,
    build_id: str | None = None,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
) -> t.Iterator[paths.StorePath]:
    """Hold the marker for the duration of a run.

    Raises
    ------
    RunInProgress
        A live marker, or one written on another machine, is present.
    """
    path = marker_path(store_dir)
    existing = read_marker(store_dir, filesystem)
    if existing is not None:
        state = marker_state(existing)
        if state != STALE:
            raise RunInProgress(existing, state, path)
        paths.remove_file(path, filesystem)
    try:
        _create(path, _body(command, build_id), filesystem)
    except FileExistsError:  # another run won the race for a local store
        raise RunInProgress(read_marker(store_dir, filesystem) or {}, LIVE, path) from None
    try:
        yield path
    finally:
        with contextlib.suppress(OSError):
            mine = read_marker(store_dir, filesystem) or {}
            if mine.get("pid") == os.getpid() and mine.get("host") == socket.gethostname():
                paths.remove_file(path, filesystem)


__all__ = [
    "EXIT_STOPPED",
    "LIVE",
    "MARKER",
    "RunInProgress",
    "STALE",
    "UNVERIFIABLE",
    "age",
    "clear_marker",
    "hold",
    "marker_path",
    "marker_state",
    "read_marker",
]
