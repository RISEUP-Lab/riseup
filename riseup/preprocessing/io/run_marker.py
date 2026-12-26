"""A marker saying a run is writing this store, so a second one does not start; and the model runs reading it.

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

**Readers register, writers refuse where they overlap.** A model run (an
experiment, a pre-training, a prediction, an application, an explanation, an
embedding) reads the dataset for hours: its canonical tables, and the label
files, splits and feature sets it names. A run that rewrites one of them under
it -- a rebuild with ``--overwrite``, ``coverage --apply``, a feature sweep of
the same configuration, the same label file written again -- would leave it
reading half of one version and half of another. So a model run **registers**
itself for its whole run (:func:`reading`): one small file per process in
``_READING/`` at the dataset root, named by machine, process and a random token,
created exclusively and removed when the run ends, saying the command, the
directory the run writes to, and what it reads (:func:`parts`). A run taking the
marker says what it writes (``hold(writes=...)``; the whole dataset unless it
says less), and the marker records it. **A run is refused only where what it
would write overlaps what a live or unverifiable run reads** (:func:`overlap`,
the one definition): a writer refuses while such a reader is registered
(:class:`TablesBeingRead`, the runners' exit 4) and removes the registrations
dead processes left behind; a reader refuses while such a marker is held
(:class:`RunInProgress`, exit 4). So a feature sweep of a second configuration,
or a new label file, runs beside an experiment reading the first. Readers do not
exclude each other: two experiments may read one dataset at once. A
registration has the marker's three states (:func:`marker_state`), read from
the same fields, and one left on another machine is cleared deliberately
(:func:`clear_reader`), as the marker is.

**Each side writes its file first, then looks for the other's.** A writer
looks at the readers, creates the marker, and looks again; a reader creates its
file and then reads the marker. Of a writer and a reader starting at the same
moment, at least one sees the other and refuses, so they never both run; and a
writer refused by a reader already registered never holds the marker, so it
refuses no model run starting meanwhile.

**A folder this account cannot write is read unregistered.** A model run
on a dataset folder it may read but not write (a folder shared read-only)
cannot leave its file in ``_READING/``. Where its results go to folders it
can write, it runs all the same, with a warning (:class:`NotRegistered`):
whoever cannot write a folder is not the one rebuilding it, and refusing would
block every reader of a shared folder. It still refuses while a run writing
what it reads holds the marker, which needs no write to see.

**The folders a model run writes to are checked before it starts.** A run
names the folders its results go to: its run directory, and any other
(an experiment's record goes under ``analysis/``). Where one of them cannot
be written, on any dataset folder, the run could not finish: it would stop
with a Python error when it came to write there, an experiment's record
after every round was trained. So it is refused in one line before it reads
anything (:class:`CannotRegister`), on a folder it can write before it
registers. Each folder is judged by its nearest existing folder, which the
refusal names; a folder made inside it by another account (a round's
folder under ``runs/``) is not seen until the run writes there.

**Where it is written.** After a runner has checked its arguments, answered a
dry run and refused an already-finished store, and **before** it deletes or
writes anything: a run that stops early leaves no marker, and a run that
deletes leaves one for as long as the store is in flux. A model run registers
after its plan and its dry run, before it reads the data the plan names. A run
that reads and prints before it writes (``riseup.run.labels``,
``riseup.run.split``) asks for the verdict first, in a dry run too
(:func:`refuse_if_held`), and takes the marker when it comes to write.

**On a bucket the check and the write are not atomic.** A local store creates
the marker exclusively, so two runs racing for it cannot both win, and whole:
the text is written beside it and hard-linked into place, a link being refused
where the file exists (:func:`_create`, which falls back to ``O_EXCL`` where a
file system makes no hard links). A run killed between writing a registration's
text and linking it leaves that hidden text behind; ``_READING/`` is tidied of
it once its process is seen dead on this machine (:func:`_remove_empty_folder`),
never while it lives. Object storage has no such primitive through
``pyarrow.fs``, so there the window between checking and writing stays open. It is milliseconds against runs of
hours, and the marker is a guard against a mistake, not a lock against an
adversary. A registration on a bucket is written as the marker is, without
``O_EXCL``: its random token makes its name its own. Its folder is a prefix
there, gone with its last file.

Nothing reads a store's top level generically, so neither is ever mistaken for
data: the readers address tables by exact path or by the ``shard_*`` and
``epoch_*s`` name patterns, and ``features/`` is listed for directories only.
"""

from __future__ import annotations

import contextlib
import datetime as _dt
import json
import os
import re
import secrets
import socket
import typing as t
import warnings
from pathlib import Path

from riseup.preprocessing.io import paths, processes

if t.TYPE_CHECKING:  # pragma: no cover
    import pyarrow.fs

#: The marker's file name, at the dataset root.
MARKER: str = "_RUNNING.json"

#: The folder, at the dataset root, holding one file per model run reading the dataset (:func:`reading`).
READING: str = "_READING"

#: What a machine's name keeps in a registration's file name: the rest of its characters become ``_``.
_NAME_UNSAFE = re.compile(r"[^A-Za-z0-9._-]")

#: What ``os.access`` is asked with so that it judges by the process's effective user and group, those a write
#: meets (they differ from the real ones in a set-user-id process): ``effective_ids``, where this system takes it
#: (``os.supports_effective_ids``; not on Windows).
_EFFECTIVE_IDS: dict[str, bool] = {"effective_ids": True} if os.access in os.supports_effective_ids else {}

#: The largest process id a system gives, a signed 32-bit number: ``os.kill`` raises ``OverflowError`` on a larger
#: one, so a temporary file naming one is not judged (:func:`_left_by_a_dead_process`).
_PID_MAX: int = 2**31 - 1

#: The parts of a dataset a run reads or writes (:func:`parts`): the canonical tables, and by name the label files
#: (a labelling's name), the splits, the feature sets (a configuration's folder under ``features/``) and the
#: embedding runs (a run's id).
TABLES: str = "tables"
LABELS: str = "labels"
SPLITS: str = "splits"
FEATURES: str = "features"
EMBEDDINGS: str = "embeddings"
_NAMED: tuple[tuple[str, str], ...] = ((LABELS, "label file"), (SPLITS, "split"), (FEATURES, "feature set"),
                                       (EMBEDDINGS, "embedding run"))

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
    """A live or unverifiable marker is present, so this run must not start.

    ``overlapping``, for a model run refused by a marker that says what its run writes, names what the two share
    (:func:`overlap`).
    """

    def __init__(self, marker: dict, state: str, path: paths.StorePath, overlapping: t.Sequence[str] = ()):
        self.marker, self.state, self.path = marker, state, path
        started = marker.get("started_utc", "an unknown time")
        where = (
            f"process {marker.get('pid')} on this machine"
            if state == LIVE
            else f"process {marker.get('pid')} on {marker.get('host')!r}, which cannot be checked from here"
        )
        what = f" ({_listed(overlapping)}, which this run reads)" if overlapping else ""
        super().__init__(
            f"Another run is writing this dataset{what}: {where}, started {started}, running "
            f"`{marker.get('command', '?')}`. Wait for it to finish"
            + ("." if state == LIVE else f", or clear {path} if you know it has stopped.")
        )


class CannotRegister(RuntimeError):
    """A model run cannot register as reading the dataset (:func:`reading`), or cannot write its results, so it does
    not start.

    One of three: a folder the run writes its results to cannot be written (a
    ``runs/`` or ``analysis/`` another account made, or, on a dataset folder
    this account cannot write, one not made yet), so the run could not
    finish; the registration failed although the dataset folder can be
    written (a ``_READING/`` folder another account made, a full disk, or a
    folder whose rights cannot be seen without writing: on Windows, or in a
    bucket), where a run read unregistered could have the folder rebuilt under
    it; or its registration's folder was removed under it at every try, as
    other runs ended. A folder this account cannot write, where the results go
    to folders it can, is not this error but a warning
    (:class:`NotRegistered`). Not an ``OSError``, so no runner's own handling
    of a file it cannot read or write takes it for one: every runner refuses
    it in one line (``riseup.run._entry.run_main``).
    """


class NotRegistered(UserWarning):
    """A model run reads a dataset folder it cannot write, so it runs without registering as reading it (:func:`reading`).

    Warned, not refused: whoever cannot write a folder is not the one rebuilding it, and a refusal would block every
    reader of a folder shared read-only. A run that can write the folder is then not refused for rewriting what this
    one reads; the warning says so. Only a dataset folder this account is seen not to write is read so: where the
    registration fails although the folder can be written, the run is refused (:class:`CannotRegister`).
    """


class TablesBeingRead(RunInProgress):
    """A model run is reading what a run would write (:func:`reading`, :func:`overlap`), so that run must not start.

    A :class:`RunInProgress`, so every runner refuses it as it refuses a held
    marker: exit 4. ``readers`` holds each live or unverifiable registration
    whose reads overlap the run's writes, as ``(record, state, path,
    overlapping)``; ``marker``, ``state`` and ``path`` are the first one's.
    """

    def __init__(self, readers: list[tuple[dict, str, paths.StorePath, list[str]]]):
        self.readers = list(readers)
        self.marker, self.state, self.path, _ = self.readers[0]
        RuntimeError.__init__(self, _reading_words(self.readers))


def _listed(items: t.Sequence[t.Any], conjunction: str = "and") -> str:
    """``a``, ``a and b``, ``a, b and c`` (``or`` for ``conjunction="or"``)."""
    items = [str(item) for item in items]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + f" {conjunction} " + items[-1]


def clear_reader_command(path: paths.StorePath) -> str:
    """The command that clears the registration at ``path`` (:func:`clear_reader`), as a refusal gives it."""
    folder = paths.parent(path)
    return ('python -c "from riseup.preprocessing.io import run_marker; '
            f'run_marker.clear_reader({str(paths.parent(folder))!r}, {paths.basename(path)!r})"')


def _reader_words(record: dict, state: str, path: paths.StorePath) -> str:
    """One registered reader, in words: who, since when, what it runs and where it writes."""
    if not isinstance(record.get("pid"), int):
        return f"a run whose registration cannot be read ({path})"
    where = (f"process {record['pid']} on this machine" if state == LIVE
             else f"process {record['pid']} on {record.get('host')!r}, which cannot be checked from here")
    writes = f", which writes to {record['run_directory']}" if record.get("run_directory") else ""
    return (f"{where}, started {record.get('started_utc', 'at an unknown time')}, running "
            f"`{record.get('command', '?')}`{writes}")


def _reading_words(readers: list[tuple[dict, str, paths.StorePath, list[str]]]) -> str:
    """Why a run does not start: every reader of what it would write, what they share, and what to do."""
    if len(readers) == 1:
        record, state, path, overlapping = readers[0]
        found = (f"A model run is reading {_listed(overlapping)}, which this run would write, so it may not start "
                 f"now: {_reader_words(record, state, path)}. Wait for it to finish")
        if state == LIVE:
            return found + "."
        return f"{found}, or, if you know it has stopped, clear its registration: {clear_reader_command(path)}"
    lines = [f"{_reader_words(record, state, path)}; it reads {_listed(overlapping)}"
             + ("" if state == LIVE else f"; if you know it has stopped, clear it: {clear_reader_command(path)}")
             for record, state, path, overlapping in readers]
    return (f"{len(readers)} model runs are reading what this run would write, so it may not start now:\n  - "
            + "\n  - ".join(lines) + "\nWait for them to finish.")


def marker_path(store_dir: paths.StorePath) -> paths.StorePath:
    """Where the marker of the dataset at ``store_dir`` lives."""
    return paths.join(store_dir, MARKER)


def reading_path(store_dir: paths.StorePath) -> paths.StorePath:
    """Where the model runs reading the dataset at ``store_dir`` register (:data:`READING`)."""
    return paths.join(store_dir, READING)


def _names(names: t.Iterable[str | None] | None) -> list[str] | None:
    return None if names is None else sorted({str(name) for name in names if name})


def parts(
    *,
    tables: bool = False,
    labels: t.Iterable[str | None] | None = (),
    splits: t.Iterable[str | None] | None = (),
    features: t.Iterable[str | None] | None = (),
    embeddings: t.Iterable[str | None] | None = (),
) -> dict[str, t.Any]:
    """What a run reads or writes of a dataset, as its registration and the marker record it (:func:`overlap`).

    Parameters
    ----------
    tables : bool
        Whether it reads, or writes, the canonical tables.
    labels, splits, features, embeddings : iterable of str, or None
        The label files (labellings), splits, feature sets (configurations) and embedding runs (run ids) it reads
        or writes, by name; ``None`` for every one of the kind, where a run cannot name them. A missing name
        (``None``) is dropped.

    Returns
    -------
    dict
        Plain data, as written into the registration or the marker.
    """
    return {TABLES: bool(tables), LABELS: _names(labels), SPLITS: _names(splits), FEATURES: _names(features),
            EMBEDDINGS: _names(embeddings)}


def _declared(record: t.Any) -> dict[str, t.Any]:
    """A record's parts; the whole dataset where it says nothing, and every one of a kind it does not name."""
    if not isinstance(record, t.Mapping):
        return {TABLES: True, **{kind: None for kind, _ in _NAMED}}
    named = {kind: record.get(kind) if isinstance(record.get(kind), list) else None for kind, _ in _NAMED}
    return {TABLES: record.get(TABLES) is not False, **named}


def overlap(writes: t.Mapping[str, t.Any] | None, reads: t.Mapping[str, t.Any] | None) -> list[str]:
    """What a run writing ``writes`` would change of what a run reading ``reads`` reads, in words; empty when nothing.

    The one definition of a conflict between a run that writes a dataset and a model run reading it. Each side is
    :func:`parts`'s record; ``None``, or a record that does not say, is the whole dataset, and a kind not named
    (``None``) is every one of it. The canonical tables overlap when both name them; a label file, split, feature
    set or embedding run when both name it, or one side names every one of its kind. Names are compared casefolded,
    since on a disk that ignores case ``Diagnosis`` and ``diagnosis`` are one file; the words keep the writer's
    spelling.
    """
    written, read = _declared(writes), _declared(reads)
    found = ["the canonical tables"] if written[TABLES] and read[TABLES] else []
    for kind, word in _NAMED:
        mine, theirs = written[kind], read[kind]
        if mine is None and theirs is None:
            found.append(f"the {word}s")
            continue
        if mine is None or theirs is None:
            shared = theirs if mine is None else mine
        else:
            folded = {str(name).casefold() for name in theirs}
            shared = [name for name in mine if str(name).casefold() in folded]
        found.extend(f"{word} {name!r}" for name in shared)
    return found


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
    """Remove a marker deliberately -- for one left by a run on another machine.

    A ``gs://`` root given without a filesystem is addressed by its own, as :func:`clear_reader`'s.
    """
    if filesystem is None and paths.is_remote(store_dir):
        store_dir, filesystem = paths.resolve(store_dir)
    path = marker_path(store_dir)
    if paths.exists(path, filesystem):
        paths.remove_file(path, filesystem)


def clear_reader(
    store_dir: paths.StorePath, name: str, filesystem: "pyarrow.fs.FileSystem | None" = None
) -> paths.StorePath:
    """Remove one model run's registration deliberately -- for one left by a run that stopped on another machine.

    A run killed outright on this machine leaves its registration too, and the next run that takes the marker
    removes it (its process is gone); one written on another machine, a Workbench app since deleted say, cannot be
    checked from here and refuses every run that would write what it read until it is cleared. A refusal names
    the registration and gives this call (:func:`clear_reader_command`).

    Parameters
    ----------
    store_dir : StorePath
        The dataset root, local or ``gs://``; a ``gs://`` root given without a filesystem is addressed by its own.
    name : str
        The registration's file name in ``_READING/``, as the refusal gives it.
    filesystem : pyarrow.fs.FileSystem, optional

    Returns
    -------
    StorePath
        The path removed.

    Raises
    ------
    FileNotFoundError
        No registration of that name.
    ValueError
        It belongs to a run still alive on this machine: stop that run instead.
    """
    if filesystem is None and paths.is_remote(store_dir):
        store_dir, filesystem = paths.resolve(store_dir)
    path = paths.join(reading_path(store_dir), paths.basename(str(name)))
    if not paths.exists(path, filesystem):
        raise FileNotFoundError(f"no model run is registered as {path}")
    try:
        record = json.loads(paths.read_text(path, filesystem))
    except (ValueError, OSError):
        record = {}
    if isinstance(record, dict) and marker_state(record) == LIVE:
        raise ValueError(f"{path} belongs to process {record.get('pid')}, still running on this machine: stop that "
                         "run rather than clearing its registration")
    paths.remove_file(path, filesystem)
    _remove_empty_folder(store_dir, filesystem)
    return path


def read_readers(
    store_dir: paths.StorePath, filesystem: "pyarrow.fs.FileSystem | None" = None
) -> list[tuple[paths.StorePath, dict]]:
    """Every model run registered as reading the dataset at ``store_dir``, as ``(path, record)``, by path.

    A registration that cannot be read reads as an empty record, so as
    unverifiable (:func:`marker_state`); one removed while it is listed, by
    a run that has just ended, is left out.
    """
    folder = reading_path(store_dir)
    try:
        if not paths.is_dir(folder, filesystem):
            return []
        names = [name for name, is_file in paths.list_dir(folder, filesystem)
                 if is_file and name.endswith(".json") and not name.startswith(".")]
    except FileNotFoundError:  # the last reader removed the folder meanwhile
        return []
    found = []
    for name in sorted(names):
        path = paths.join(folder, name)
        try:
            record = json.loads(paths.read_text(path, filesystem))
        except FileNotFoundError:
            continue
        except (ValueError, OSError):
            record = {}
        found.append((path, record if isinstance(record, dict) else {}))
    return found


def _host_label() -> str:
    """This machine's name as a registration's file name carries it: each character :data:`_NAME_UNSAFE` matches
    becomes ``_``."""
    return _NAME_UNSAFE.sub("_", socket.gethostname()) or "host"


def _left_by_a_dead_process(name: str) -> bool:
    """Whether ``name``, a file in ``_READING/``, is a registration's temporary file whose process has died here.

    A registration is written to a temporary sibling and then linked into place (:func:`_create`); a run killed
    between the two (``SIGKILL`` runs no ``finally``) leaves the temporary file behind. It is one of this machine's
    when its name is :func:`paths.temporary_name`'s for a registration named by this machine (:func:`_host_label`)
    and by the same process: only then is whether that process lives a fact (``processes.alive``). One whose
    process lives (a writer between writing and linking it, or a process that took a dead one's id: kept until it
    too ends), or written on another machine, is never judged stale; nor is one naming a process id no system gives
    (above :data:`_PID_MAX`), which ``os.kill`` cannot even be asked about: kept, as not this machine's to judge.
    """
    found = paths.parse_temporary_name(name)
    if found is None:
        return False
    registration, pid = found
    if pid > _PID_MAX or re.fullmatch(rf"{re.escape(_host_label())}-{pid}-[0-9a-f]+\.json", registration) is None:
        return False
    try:
        return not processes.alive(pid)
    except (OverflowError, ValueError):  # an id this system cannot ask about: not judged
        return False


def _remove_empty_folder(store_dir: paths.StorePath, filesystem) -> None:
    """Remove the registrations' folder once it holds none, on a local root (a bucket has no empty folder).

    The temporary files of registrations whose process died here before linking them (:func:`_left_by_a_dead_process`)
    are removed first: hidden, they would keep the folder for good. Any other file keeps it, among them a temporary
    file a live process may still link. A bucket holds no temporary file: its registration is one write.
    """
    if filesystem is not None:
        return
    folder = Path(reading_path(store_dir))
    try:
        names = [entry.name for entry in folder.iterdir()]
    except OSError:  # gone already, or cannot be listed
        names = []
    for name in names:
        if _left_by_a_dead_process(name):
            with contextlib.suppress(OSError):  # removed meanwhile by another run tidying
                (folder / name).unlink()
    with contextlib.suppress(OSError):  # another reader's file keeps it, or it is gone already
        folder.rmdir()


def _refuse_readers(store_dir: paths.StorePath, writes: t.Mapping[str, t.Any] | None, filesystem, *,
                    tidy: bool) -> None:
    """Raise :class:`TablesBeingRead` while a live or unverifiable reader reads what ``writes`` names (:func:`overlap`).

    ``tidy`` removes the stale registrations on the way (:func:`hold`); without it nothing is deleted
    (:func:`refuse_if_held`), and they are passed over all the same.
    """
    readers = []
    stale = False
    for path, record in read_readers(store_dir, filesystem):
        state = marker_state(record)
        if state == STALE:  # its process has died: what it read is no longer being read
            if tidy:
                with contextlib.suppress(OSError):
                    paths.remove_file(path, filesystem)
                stale = True
            continue
        overlapping = overlap(writes, record.get("reads"))
        if overlapping:
            readers.append((record, state, path, overlapping))
    if stale:
        _remove_empty_folder(store_dir, filesystem)
    if readers:
        raise TablesBeingRead(readers)


def _refuse_marker(store_dir: paths.StorePath, filesystem) -> bool:
    """Raise :class:`RunInProgress` while a live or unverifiable marker is held; else, whether a stale one is there."""
    existing = read_marker(store_dir, filesystem)
    if existing is None:
        return False
    state = marker_state(existing)
    if state != STALE:
        raise RunInProgress(existing, state, marker_path(store_dir))
    return True


def refuse_if_held(
    store_dir: paths.StorePath,
    *,
    writes: t.Mapping[str, t.Any] | None = None,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
) -> None:
    """Refuse, before anything is read, a run that :func:`hold` would refuse now. **Writes and deletes nothing.**

    For a run whose reading and printing come before it takes the marker, and
    for its dry run, which never takes it: the verdict comes first, and is the
    one :func:`hold` would give. A stale marker or registration does not
    refuse; it is left for the run that takes the marker to remove. The run
    still takes the marker before it writes, since another may start meanwhile.

    Parameters
    ----------
    store_dir : StorePath
    writes : dict, optional
        What the run would write (:func:`parts`), as :func:`hold` is given it;
        the whole dataset when not given.
    filesystem : pyarrow.fs.FileSystem, optional

    Raises
    ------
    RunInProgress
        A live marker, or one written on another machine, is present.
    TablesBeingRead
        A model run reading what the run would write is registered, alive or
        on another machine (a :class:`RunInProgress`).
    """
    _refuse_marker(store_dir, filesystem)
    _refuse_readers(store_dir, writes, filesystem, tidy=False)


def _body(command: str, build_id: str | None, writes: t.Mapping[str, t.Any] | None = None) -> str:
    return json.dumps(
        {
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "command": command,
            "started_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "build_id": build_id,
            **({"writes": dict(writes)} if writes is not None else {}),
        },
        indent=2,
    )


def _create(path: paths.StorePath, text: str, filesystem) -> None:
    """Create ``path`` holding ``text``, exclusively, and whole from its first instant.

    On a local disk the text is written to a dot-prefixed sibling first
    (``paths.temporary_name``), which is then hard-linked to ``path``: a link
    is refused where ``path`` exists (``FileExistsError``), so creating the
    file stays the lock it is, and a run killed at any moment leaves either no
    file or a whole one, never an empty or torn one that would read as
    unverifiable until cleared by hand. Where the file system makes no hard
    links (some network and FAT-formatted drives), the file is created with
    ``O_CREAT | O_EXCL`` and written after, as exclusive but with that short
    window. An object store publishes an object whole, so a bucket's is one
    write.

    Raises
    ------
    FileExistsError
        ``path`` exists (a local disk only).
    OSError
        The folder cannot be written.
    """
    if filesystem is not None:
        paths.write_text(path, text, filesystem)
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / paths.temporary_name(target.name)
    try:
        tmp.write_text(text, encoding="utf-8", newline="\n")
        try:
            os.link(tmp, target)
            return
        except FileExistsError:
            raise
        except OSError:
            # Linked although the call reported an error (a reply lost on a network drive): the file is ours, whole.
            with contextlib.suppress(OSError):
                if os.path.samefile(tmp, target):
                    return
            # Otherwise no hard links on this file system: created exclusively, then written.
    finally:
        tmp.unlink(missing_ok=True)
    fd = os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


@contextlib.contextmanager
def hold(
    store_dir: paths.StorePath,
    *,
    command: str,
    build_id: str | None = None,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
    writes: t.Mapping[str, t.Any] | None = None,
) -> t.Iterator[paths.StorePath]:
    """Hold the marker for the duration of a run.

    The store's registered readers are looked at (:func:`read_readers`) before
    the marker is written and again after: a live or unverifiable one reading
    what ``writes`` names (:func:`overlap`) refuses the run, so a run refused
    by a reader already there never holds the marker; one registering in
    between is found the second time, and the marker is removed again. A
    stale registration is removed. A reader registering at the same moment
    sees this marker or is seen (:func:`reading`).

    Parameters
    ----------
    store_dir : StorePath
    command : str
        The command being run: what a refused run names.
    build_id : str, optional
    filesystem : pyarrow.fs.FileSystem, optional
    writes : dict, optional
        What the run writes (:func:`parts`), recorded in the marker; the whole
        dataset when not given.

    Raises
    ------
    RunInProgress
        A live marker, or one written on another machine, is present.
    TablesBeingRead
        A model run reading what the run would write is registered, alive or
        on another machine (a :class:`RunInProgress`).
    """
    path = marker_path(store_dir)
    if _refuse_marker(store_dir, filesystem):
        paths.remove_file(path, filesystem)  # stale: its process has died
    _refuse_readers(store_dir, writes, filesystem, tidy=True)
    try:
        _create(path, _body(command, build_id, writes), filesystem)
    except FileExistsError:  # another run won the race for a local store
        raise RunInProgress(read_marker(store_dir, filesystem) or {}, LIVE, path) from None
    try:
        _refuse_readers(store_dir, writes, filesystem, tidy=True)  # a reader that registered while the marker was written
        yield path
    finally:
        with contextlib.suppress(OSError):
            mine = read_marker(store_dir, filesystem) or {}
            if mine.get("pid") == os.getpid() and mine.get("host") == socket.gethostname():
                paths.remove_file(path, filesystem)


def _reader_body(command: str, run_directory: paths.StorePath | None, reads: t.Mapping[str, t.Any] | None) -> str:
    return json.dumps(
        {
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "command": command,
            "run_directory": None if run_directory is None else str(run_directory),
            "started_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "reads": None if reads is None else dict(reads),
        },
        indent=2,
    )


class _FolderNotWritable(Exception):
    """The registration's folder cannot be written (:func:`_register`): :func:`reading` decides what follows."""

    def __init__(self, folder: paths.StorePath, error: OSError):
        super().__init__(str(error))
        self.folder, self.reason = folder, error.strerror or str(error)


def _register(store_dir: paths.StorePath, text: str, filesystem) -> paths.StorePath:
    """Create this process's registration, exclusively, under a name no other process can be given.

    Raises :class:`_FolderNotWritable` where the folder cannot be written.
    """
    host = _host_label()
    folder = reading_path(store_dir)
    for _ in range(3):
        path = paths.join(folder, f"{host}-{os.getpid()}-{secrets.token_hex(4)}.json")
        try:
            _create(path, text, filesystem)
            return path
        except (FileExistsError, FileNotFoundError):  # the token drawn twice, or the folder removed meanwhile
            continue
        except OSError as error:  # a folder this process cannot write
            raise _FolderNotWritable(folder, error) from None
    raise CannotRegister(f"this run could not register as reading the dataset in {folder}")


def _blocking_folder(directory: paths.StorePath | None, filesystem) -> Path | None:
    """What keeps a run from writing ``directory``: the nearest folder of it that exists, where this account cannot
    write it; ``None`` where it can, writing nothing to find out.

    ``None`` too where it cannot be told without writing: no directory named, or one in a bucket, whose rights only a
    write would show. The rights are the process's effective ones where the system can say
    (:data:`_EFFECTIVE_IDS`), as a write would meet them.
    """
    if directory is None or filesystem is not None or paths.is_remote(directory):
        return None
    here = Path(directory).absolute()
    while not here.exists() and here != here.parent:
        here = here.parent
    return None if here.is_dir() and os.access(here, os.W_OK | os.X_OK, **_EFFECTIVE_IDS) else here


def _can_write(directory: paths.StorePath | None, filesystem) -> bool:
    """Whether a run could write ``directory`` (:func:`_blocking_folder`), writing nothing."""
    return _blocking_folder(directory, filesystem) is None


def _unwritable(folders: t.Sequence[paths.StorePath], filesystem) -> list[Path]:
    """The folders that keep a run from writing ``folders`` (:func:`_blocking_folder`), each once, in their order:
    what a refusal names, since a folder asked for (``runs/apply-<id>``) may not exist yet."""
    found = (_blocking_folder(folder, filesystem) for folder in folders)
    return list(dict.fromkeys(folder for folder in found if folder is not None))


def _results_refusal(cannot: t.Sequence[Path]) -> CannotRegister:
    """The refusal of a run on a dataset folder it can write, where ``cannot`` (:func:`_unwritable`) keeps it from
    writing its results: most likely folders another account made. Without it the run would stop with a Python error
    when it came to write there, an experiment's record only after every round was trained."""
    return CannotRegister(
        f"this run cannot write its results: {_listed(cannot)} cannot be written by this account, so it would stop "
        "with an error when it came to write there. Let this account write there (another account may have made the "
        "folder), or, where the command takes one, give it a folder it can write for its results.")


def _unregistered(store_dir: paths.StorePath, unwritable: _FolderNotWritable,
                  cannot: t.Sequence[Path], filesystem) -> None:
    """Warn that the run reads the dataset unregistered, or refuse it.

    Only a dataset folder this account is seen not to write (:func:`_can_write`)
    is read unregistered: whoever cannot write it is not the one rebuilding it.
    Where the registration failed although the folder can be written (a
    ``_READING/`` folder another account made, a full disk), or where whether it
    can be written is not seen without writing (Windows, a bucket), a run read
    unregistered could have it rebuilt underneath, so it is refused, as it was
    before a read-only folder was read at all. A run kept from writing its
    results (``cannot``: :func:`_unwritable` of its run directory and every
    other folder it names) would stop at its first write there with a Python
    error, so it is refused too, in one line, before it reads anything; one
    whose results go elsewhere (or to folders of the dataset it may write)
    runs, with a :class:`NotRegistered` warning.
    """
    if _can_write(store_dir, filesystem):
        raise CannotRegister(
            f"this run cannot register as reading the dataset: {unwritable.folder} cannot be written "
            f"({unwritable.reason}), yet the dataset folder can be, or this computer cannot tell, so a command could "
            "rebuild it while this run read it unregistered. Let this account write that folder (another account may "
            "have made it), or free space on the disk, and run it again.")
    if cannot:
        raise CannotRegister(
            f"this run cannot register as reading the dataset: {unwritable.folder} cannot be written "
            f"({unwritable.reason}), and nor can {_listed(cannot, 'or')}, where it writes its results. Run it with "
            "write access to the dataset folder, or, where the command takes one, give it a folder it can write for "
            "its results.")
    warnings.warn(
        f"this run is not registered as reading the dataset: {unwritable.folder} cannot be written "
        f"({unwritable.reason}). It runs, but a run that rewrites what it reads (the tables, a label file, a split "
        "or a feature set) is not refused meanwhile: whoever can write the dataset folder should not rebuild it "
        "until this run has finished.", NotRegistered, stacklevel=4)


@contextlib.contextmanager
def reading(
    store_dir: paths.StorePath,
    *,
    command: str,
    run_directory: paths.StorePath | None = None,
    also_writes_to: t.Iterable[paths.StorePath] = (),
    reads: t.Mapping[str, t.Any] | None = None,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
) -> t.Iterator[paths.StorePath]:
    """Register this process as reading the dataset at ``store_dir`` for the duration of a model run.

    The registration is written first, then the dataset's marker is read: a
    live or unverifiable one whose run writes what this one reads
    (:func:`overlap`) refuses the run, and the registration is removed again;
    a stale one is left for the next run that takes the marker. While it is
    held, every run taking the marker to write what it reads refuses
    (:func:`hold`). Other readers are not looked at: model runs read a dataset
    side by side. A folder this account is seen not to write (``os.access``) is
    read unregistered, with a :class:`NotRegistered` warning, and the marker is
    still read. Every folder the results go to (``run_directory`` and
    ``also_writes_to``) is checked the same way, writing nothing, on any
    dataset folder: where one cannot be written the run could not finish, and
    it is refused (:class:`CannotRegister`), naming the nearest existing folder
    that keeps it out; on a dataset folder it can write, before it registers.
    A registration that fails although the folder can be written, or where its
    rights cannot be seen without writing (on Windows, whose ``os.access`` does
    not read a folder's rights, and in a bucket), is refused too; such a
    results folder counts as writable.

    Parameters
    ----------
    store_dir : StorePath
        The dataset root the run reads.
    command : str
        The command being run, as the user typed it: what a refused writer names.
    run_directory : StorePath, optional
        Where the run writes, which a refused writer names too, and which the
        run must be able to write.
    also_writes_to : iterable of StorePath, optional
        Every other folder the run writes its results to (an experiment's
        record goes under ``analysis/``), each given by its writer's own
        definition; the run must be able to write each.
    reads : dict, optional
        What the run reads (:func:`parts`); the whole dataset when not given.
    filesystem : pyarrow.fs.FileSystem, optional
        ``None`` for a local root.

    Yields
    ------
    StorePath or None
        The registration's path, removed when the block ends, however it ends;
        ``None`` where the folder cannot be written and nothing was registered.

    Warns
    -----
    NotRegistered
        The dataset folder cannot be written, so the run reads it unregistered.

    Raises
    ------
    RunInProgress
        A run writing what this one reads holds the dataset's marker, alive or
        on another machine.
    CannotRegister
        A folder the results go to cannot be written; the registration failed
        although the dataset folder can be written, or on a folder whose rights
        cannot be seen; or the registration's folder was removed under it at
        every try.
    """
    cannot = _unwritable([folder for folder in (run_directory, *also_writes_to) if folder is not None], filesystem)
    if cannot and _can_write(store_dir, filesystem):  # refused before it registers: nothing written, nothing to undo
        raise _results_refusal(cannot)
    try:
        path: paths.StorePath | None = _register(store_dir, _reader_body(command, run_directory, reads), filesystem)
    except _FolderNotWritable as unwritable:  # read unregistered, or refused where its results cannot be written
        _unregistered(store_dir, unwritable, cannot, filesystem)
        path = None
    try:
        if path is not None and cannot:  # registered in a _READING/ it may write, on a folder seen as read-only
            raise _results_refusal(cannot)
        held = read_marker(store_dir, filesystem)
        if held is not None:
            state = marker_state(held)
            overlapping = overlap(held.get("writes"), reads)
            if state != STALE and overlapping:
                # A marker that says what its run writes names what the two share; one that does not, the dataset.
                raise RunInProgress(held, state, marker_path(store_dir),
                                    overlapping if isinstance(held.get("writes"), t.Mapping) else ())
        yield path
    finally:
        if path is not None:
            with contextlib.suppress(OSError):
                paths.remove_file(path, filesystem)
            _remove_empty_folder(store_dir, filesystem)


__all__ = [
    "CannotRegister",
    "EMBEDDINGS",
    "EXIT_STOPPED",
    "FEATURES",
    "LABELS",
    "LIVE",
    "MARKER",
    "NotRegistered",
    "READING",
    "RunInProgress",
    "SPLITS",
    "STALE",
    "TABLES",
    "TablesBeingRead",
    "UNVERIFIABLE",
    "age",
    "clear_marker",
    "clear_reader",
    "clear_reader_command",
    "hold",
    "marker_path",
    "marker_state",
    "overlap",
    "parts",
    "read_marker",
    "read_readers",
    "reading",
    "reading_path",
    "refuse_if_held",
]
