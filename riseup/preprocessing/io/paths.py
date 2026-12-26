"""Path algebra for a root that may be local or a bucket.

Every store in this package takes a ``root``, and that root
may be a local :class:`pathlib.Path` **or** a ``gs://…`` URI addressed through a
``pyarrow.fs.FileSystem``. Every store needs exactly the same handling of
that -- :mod:`riseup.preprocessing.io.canonical`, which owns the canonical
tables, and a pathway's vendor cache, which may sit in a different bucket.
This module exists so there is **one** answer to
"how do you join a path, and where does the scheme get stripped", rather than
one per store.

The rule the whole module encodes:

    A root is a ``Path`` (local) or a URI ``str`` (remote), and every path
    derived from one is the same kind of thing it came from.

That is what lets the callers' path helpers stay pure -- no filesystem
argument, no credential acquisition -- and what keeps a URI printable
end to end: :func:`join` never mangles ``gs://`` the way ``Path`` does. The
scheme is stripped as late as possible, in :func:`fs_path`, at the moment a
path is handed to a filesystem. pyarrow does not do this for you:
``GcsFileSystem.normalize_path("gs://b/k")`` returns the string unchanged, so a
scheme left on becomes a literal key.

Every function here has a ``filesystem is None`` branch that is plain
``pathlib``/local behaviour, so a caller that never passes a filesystem behaves
exactly as it did before this module existed.

pyarrow is a **core** dependency and ships ``GcsFileSystem``, so nothing here
needs ``gcsfs`` or ``gsutil``.
"""

import os
import posixpath
import re
import secrets
import shutil
import time
from pathlib import Path

import pyarrow.fs

#: How long :func:`replace_into_place` waits before each retry on Windows: 0.88 s in all.
WINDOWS_REPLACE_WAITS_S = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5)

#: A store root, and every path derived from one: a :class:`pathlib.Path` for a
#: local root, a ``gs://…`` URI ``str`` for a remote one. The two are never
#: mixed within a call -- a derived path is always the same kind as the root it
#: came from, which is what lets the path helpers below stay pure.
StorePath = Path | str

#: Matches a URI scheme, e.g. ``gs://``. Used only to tell a URI from a local
#: path and to strip the scheme at the filesystem boundary.
_URI_SCHEME: re.Pattern[str] = re.compile(r"^[A-Za-z][A-Za-z0-9+.\-]*://")

#: ``pyarrow.fs`` ``type_name``s whose "directories" are implicit key prefixes.
#: Calling ``create_dir`` on these is not merely redundant, it is wrong: for a
#: bucket-level path pyarrow would try to create the *bucket*, and otherwise it
#: writes a trailing-slash placeholder object that then surfaces in listings as
#: a phantom entry. Every other filesystem -- local included -- has real
#: directories that ``pq.write_table`` will NOT create for us.
_IMPLICIT_PREFIX_FILESYSTEMS: frozenset[str] = frozenset({"gcs", "s3", "abfs"})

#: The directory every canonical table sits under, below a dataset root. Defined
#: here, the leaf of ``io/``, so ``io/canonical`` and ``io/budget`` share one
#: spelling without ``budget`` depending on the store module.
WEARABLES_DIRNAME: str = "wearables"

#: The folders the layers above preprocessing write at a dataset root
#: (the dataset-root contract): the model runs, the model store, the input
#: statistics, the experiment records and the specs the dashboard composes.
#: Each owner defines what goes inside its folder (``models/io/runs``,
#: ``models/io/artifacts``, ``models/data/normalise``, ``analysis/io/results``,
#: ``experiments/specs``) and aliases its folder's name from here. The names
#: are here, the leaf of the package, so ``riseup.viz``, which may not import
#: those packages, can tell a root's entries apart
#: (``viz.views.dataset.KNOWN_ROOT_ENTRIES``).
RUNS_DIRNAME: str = "runs"
MODELS_DIRNAME: str = "models"
NORMALISATION_DIRNAME: str = "normalisation"
ANALYSIS_DIRNAME: str = "analysis"
SPECS_DIRNAME: str = "specs"

#: The tabular file formats a store, and a supplied participants file, may use.
#: A file's suffix is its format's name.
SUPPORTED_FORMATS: tuple[str, ...] = ("parquet", "csv", "tsv")

#: The prefix of a Google Cloud Storage URI, the scheme :func:`is_gcs` asks about.
GCS_PREFIX: str = "gs://"


def as_location(root: StorePath) -> StorePath:
    """Classify a root: a ``Path`` if it is a local path, a ``str`` if a URI.

    Pure and total -- it never raises, because the path helpers built on it
    (:func:`wearables_dir` and friends) are pure path math and must stay
    callable without credentials or a filesystem. Whether a URI is *usable* is
    :func:`location`'s question, asked at the I/O boundary.
    """
    text = str(root)
    return text if _URI_SCHEME.match(text) else Path(root)


#: How many characters a path may have on Windows while long paths are off: ``MAX_PATH`` (260) less
#: the null that ends it.
WINDOWS_MAX_PATH: int = 259


def path_length_limit() -> int | None:
    """How many characters a local path may have on this machine; ``None`` when no short limit applies.

    Windows limits a path to :data:`WINDOWS_MAX_PATH` characters unless long
    paths are on: a machine setting, which Python honours, and which
    ``RtlAreLongPathsEnabled`` reports for this process. A Windows without that
    call predates long paths. macOS and Linux allow thousands of characters:
    ``None``.
    """
    if os.name != "nt":
        return None
    import ctypes

    try:
        enabled = bool(ctypes.windll.ntdll.RtlAreLongPathsEnabled())
    except (AttributeError, OSError):
        enabled = False
    return None if enabled else WINDOWS_MAX_PATH


def typed_path(text: str) -> str:
    """The path a person typed or pasted, as text: surrounding spaces dropped and, on Windows, one pair of
    surrounding double quotes.

    Windows Explorer's *Copy as path* puts a path in double quotes, which no
    Windows file name can hold, so there they are never part of the path. On
    POSIX a double quote may be part of a name and is kept.
    """
    text = text.strip()
    if os.name == "nt" and len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1].strip()
    return text


def is_remote(root: StorePath) -> bool:
    """Whether ``root`` is a URI (a bucket) rather than a path on this machine.

    The one answer, by the scheme rule :func:`as_location` classifies with, so
    ``gs://``, ``s3://`` and ``abfs://`` roots are all remote. Pure: it asks
    nothing of a filesystem. Whether a root is *governed* storage is another
    question, :func:`is_gcs`'s.
    """
    return isinstance(as_location(root), str)


def is_gcs(root: StorePath) -> bool:
    """Whether ``root`` is a ``gs://`` URI, the scheme the governance rules key on.

    Governed storage is a ``gs://`` root, and no other scheme: the egress
    wording of ``budget.refusal`` applies on it. A remote root of another
    scheme is :func:`is_remote` and not this.
    """
    return str(root).startswith(GCS_PREFIX)


def location(root: StorePath, filesystem: "pyarrow.fs.FileSystem | None" = None) -> StorePath:
    """:func:`as_location`, but reject a URI that nothing can address.

    Raises
    ------
    ValueError
        If ``root`` is a URI but no ``filesystem`` was given. ``Path()`` would
        otherwise silently collapse ``gs://bucket/k`` to the *relative local*
        path ``gs:/bucket/k`` -- which this function makes loud.
    """
    location = as_location(root)
    if filesystem is None and isinstance(location, str):
        raise ValueError(
            f"{location!r} is a URI but no filesystem= was given; pathlib.Path would "
            "collapse it to a relative local path. Pass "
            "filesystem=pyarrow.fs.FileSystem.from_uri(root)[0]."
        )
    return location


def resolve(root: StorePath) -> tuple[StorePath, "pyarrow.fs.FileSystem | None"]:
    """A store root *and* the filesystem that can address it.

    :func:`location` answers "is this root usable given a filesystem"; this
    answers the question one step earlier -- "what filesystem does this root
    need" -- which is what every entry point taking a ``--data-root`` has to
    decide before it can call anything else in this package.

    It is deliberately **generic**: it knows about URI schemes and nothing
    about the Verily Workbench. A caller that wants "the AoU canonical bucket
    when no root was given" resolves that itself (``workbench.resolve_bucket``)
    and passes the answer in, so this stays usable from an Axivity or E4 entry
    point that has no ``riseup[aou]`` extra installed.

    Parameters
    ----------
    root : Path or str
        A local path, or a URI such as ``gs://bucket/prefix``.

    Returns
    -------
    tuple
        ``(root, filesystem)``. A local root comes back as a
        :class:`~pathlib.Path` with ``None`` -- byte-for-byte the behaviour of
        a caller that never heard of buckets. A URI comes back unchanged, as a
        ``str``, beside the ``pyarrow.fs.FileSystem`` that addresses it, so it
        stays printable and loggable with its scheme intact.
    """
    location = as_location(root)
    if isinstance(location, Path):
        return location, None
    filesystem, _ = pyarrow.fs.FileSystem.from_uri(str(location))
    return location, filesystem


def join(base: StorePath, *parts: str) -> StorePath:
    """Join path segments, preserving whether the base is a ``Path`` or a URI."""
    if isinstance(base, Path):
        return base.joinpath(*parts)
    return "/".join([str(base).rstrip("/"), *(part.strip("/") for part in parts)])


def basename(path: StorePath) -> str:
    """Final component of a path, for either representation."""
    return path.name if isinstance(path, Path) else posixpath.basename(str(path).rstrip("/"))


def parent(path: StorePath) -> StorePath:
    """Containing directory of a path, for either representation."""
    if isinstance(path, Path):
        return path.parent
    return str(path).rstrip("/").rsplit("/", 1)[0]


def fs_path(path: StorePath, filesystem: "pyarrow.fs.FileSystem | None") -> StorePath:
    """The form the filesystem itself addresses -- scheme stripped."""
    if filesystem is None:
        return path
    return _URI_SCHEME.sub("", str(path))


def creates_directories(filesystem: "pyarrow.fs.FileSystem") -> bool:
    """Whether this filesystem has real directories that must be created."""
    return filesystem.type_name not in _IMPLICIT_PREFIX_FILESYSTEMS


def mkdir(directory: StorePath, filesystem: "pyarrow.fs.FileSystem | None") -> None:
    """Ensure a directory exists, where the filesystem has such a concept.

    Three-way, not two: ``pq.write_table`` into a missing parent **fails** on
    ``LocalFileSystem``, so "a filesystem was given" is not the same question as
    "directories are implicit".
    """
    if filesystem is None:
        Path(directory).mkdir(parents=True, exist_ok=True)
    elif creates_directories(filesystem):
        filesystem.create_dir(str(fs_path(directory, filesystem)), recursive=True)


def remove_tree(directory: StorePath, filesystem: "pyarrow.fs.FileSystem | None") -> None:
    """Delete a directory and everything under it. Missing is not an error.

    The counterpart to :func:`mkdir`, and one of the two deletions this module
    does (:func:`remove_file` is the other). It exists for
    ``canonical.coalesce_canonical_table``, which removes a shard directory once
    the single file it was folded into is safely on disk, and for
    ``canonical.discard_for_rebuild``, which removes a previous build's shard
    directories before a rebuild -- so the contract is deliberately narrow:
    **recursive, and idempotent**.

    Unlike :func:`mkdir` this does not branch on
    :func:`creates_directories`. An object store has no directory to remove,
    but it does have keys under the prefix, and ``delete_dir`` is pyarrow's
    spelling for "remove everything under here" on both kinds of backend.

    Parameters
    ----------
    directory : StorePath
        Directory (local) or key prefix (remote) to remove.
    filesystem : pyarrow.fs.FileSystem, optional
        ``None`` for a local root.
    """
    if filesystem is None:
        shutil.rmtree(directory, ignore_errors=True)
        return
    try:
        filesystem.delete_dir(str(fs_path(directory, filesystem)))
    except (FileNotFoundError, OSError):
        # Already gone, or a prefix that was never a real directory. Both are
        # the post-condition this function promises, so neither is an error.
        pass


def remove_file(path: StorePath, filesystem: "pyarrow.fs.FileSystem | None") -> None:
    """Delete one file. Missing is not an error.

    The single-file sibling of :func:`remove_tree`, with the same idempotent
    contract. It exists for ``canonical.discard_qc_summaries``, which removes
    the previous build's per-participant quality records before an ``overwrite``
    rebuild writes its own, and is deliberately not recursive: a caller that
    hands it a directory gets the backend's own error rather than a silent
    recursive delete.

    Parameters
    ----------
    path : StorePath
        File (local) or object key (remote) to remove.
    filesystem : pyarrow.fs.FileSystem, optional
        ``None`` for a local root.
    """
    if filesystem is None:
        Path(path).unlink(missing_ok=True)
        return
    try:
        filesystem.delete_file(str(fs_path(path, filesystem)))
    except FileNotFoundError:
        pass


def exists(path: StorePath, filesystem: "pyarrow.fs.FileSystem | None") -> bool:
    """Whether a file exists, or a prefix has anything under it.

    The prefix half matters on an object store, where a "directory" is not an
    object.
    """
    if filesystem is None:
        return Path(path).exists()
    target = str(fs_path(path, filesystem))
    if filesystem.get_file_info(target).type != pyarrow.fs.FileType.NotFound:
        return True
    selector = pyarrow.fs.FileSelector(target, allow_not_found=True, recursive=False)
    return bool(filesystem.get_file_info(selector))


def is_dir(path: StorePath, filesystem: "pyarrow.fs.FileSystem | None") -> bool:
    """Whether a path is a directory, or a non-empty prefix."""
    if filesystem is None:
        return Path(path).is_dir()
    target = str(fs_path(path, filesystem))
    if filesystem.get_file_info(target).type == pyarrow.fs.FileType.Directory:
        return True
    selector = pyarrow.fs.FileSelector(target, allow_not_found=True, recursive=False)
    return bool(filesystem.get_file_info(selector))


def list_dir(
    directory: StorePath, filesystem: "pyarrow.fs.FileSystem | None"
) -> list[tuple[str, bool]]:
    """List a directory as ``(basename, is_file)`` pairs.

    Basenames, not full paths: a ``FileSelector`` returns paths in the
    filesystem's own form (leading ``/`` on some backends), so callers that
    parsed ``entry.name`` keep working only if the extraction happens here.
    """
    if filesystem is None:
        return [(entry.name, entry.is_file()) for entry in Path(directory).iterdir()]
    base = str(fs_path(directory, filesystem)).rstrip("/")
    if creates_directories(filesystem):
        selector = pyarrow.fs.FileSelector(base, allow_not_found=True, recursive=False)
        return [
            (posixpath.basename(info.path.rstrip("/")), info.type == pyarrow.fs.FileType.File)
            for info in filesystem.get_file_info(selector)
        ]
    # An object store lists objects, never the folders their keys imply: on GCS a
    # non-recursive listing returns only the files directly under a prefix, so
    # every sub-folder (``epochs/epoch_3600s/``, ``features/<config>/``) went
    # missing (pyarrow 25, measured on a public bucket). The
    # immediate children are derived from the full listing instead: a key
    # directly under the prefix is a file, the first segment of a deeper key a
    # folder. Still a listing; no object is opened.
    selector = pyarrow.fs.FileSelector(base, allow_not_found=True, recursive=True)
    prefix = base.lstrip("/") + "/"
    children: dict[str, bool] = {}
    for info in filesystem.get_file_info(selector):
        key = info.path.lstrip("/").rstrip("/")
        if not key.startswith(prefix):
            continue
        relative = key[len(prefix):]
        name, _, deeper = relative.partition("/")
        if not name:
            continue
        is_file = not deeper and info.type == pyarrow.fs.FileType.File
        children[name] = children.get(name, True) and is_file
    return sorted(children.items())


def list_tree(
    directory: StorePath, filesystem: "pyarrow.fs.FileSystem | None"
) -> list[tuple[str, int]]:
    """Every **file** beneath a directory, as ``(relative path, size in bytes)``.

    The recursive counterpart of :func:`list_dir`, and like it a *listing*: it
    reads directory entries and file sizes, never a byte of content. That is
    what lets a caller measure a cohort-scale store before deciding whether to
    read it.

    Paths are relative to ``directory`` and always ``/``-separated, on both
    backends, so a caller can split them into components without knowing which
    it is talking to.

    Parameters
    ----------
    directory : Path or str
        Directory, or a bucket prefix.
    filesystem : pyarrow.fs.FileSystem, optional

    Returns
    -------
    list of (str, int)
        Sorted by path. Empty for a directory that does not exist -- an absent
        prefix is a normal state for a stage that has not run, not an error,
        which is the posture :func:`list_dir` already takes.

    Notes
    -----
    A local directory link is **followed** (``recurse_symlinks=True``), as
    ``canonical.canonical_table_state`` follows it: a root that shares a store
    with another by a link (a second study of the same recordings) must price
    the store it reads, not an empty folder. A link that loops back on itself is
    not guarded against; a store has no reason to hold one.

    On an object store this is **one** recursive ``FileSelector`` rather than a
    listing per prefix: a store with tens of thousands of small objects (a
    cohort's ``wearables/qc/`` holds one JSON per participant) would otherwise cost a
    request per directory level.
    """
    if filesystem is None:
        base = Path(directory)
        if not base.is_dir():
            return []
        return sorted(
            (entry.relative_to(base).as_posix(), entry.stat().st_size)
            for entry in base.rglob("*", recurse_symlinks=True)
            if entry.is_file()
        )

    base = str(fs_path(directory, filesystem))
    if os.sep != "/":
        # pyarrow names a Windows file C:/x/y: read the root the same way, or no entry starts with it.
        base = base.replace(os.sep, "/")
    base = base.rstrip("/")
    selector = pyarrow.fs.FileSelector(base, allow_not_found=True, recursive=True)
    prefix = base.lstrip("/")
    entries: list[tuple[str, int]] = []
    for info in filesystem.get_file_info(selector):
        if info.type != pyarrow.fs.FileType.File:
            continue
        path = info.path.lstrip("/")
        relative = path[len(prefix):].lstrip("/") if path.startswith(prefix) else path
        entries.append((relative, int(info.size or 0)))
    return sorted(entries)


def size(path: StorePath, filesystem: "pyarrow.fs.FileSystem | None") -> int:
    """Size of one file in bytes, read from its directory entry.

    The point is that it never opens the file. A store migration has to be able
    to say *before it starts* how many bytes it will pull through the machine, and asking the listing costs nothing on either
    backend -- ``stat`` locally, the ``FileInfo`` a bucket returns anyway.
    """
    if filesystem is None:
        return Path(path).stat().st_size
    return int(filesystem.get_file_info(str(fs_path(path, filesystem))).size)


def modified(path: StorePath, filesystem: "pyarrow.fs.FileSystem | None") -> float | None:
    """When one file was last written, in seconds since 1970 (UTC), from its directory entry; ``None`` if unknown."""
    if filesystem is None:
        return Path(path).stat().st_mtime
    written = filesystem.get_file_info(str(fs_path(path, filesystem))).mtime_ns
    return None if written is None else written / 1e9


def read_text(path: StorePath, filesystem: "pyarrow.fs.FileSystem | None") -> str:
    """Read a small text file (``dataset_description.json``, a shard marker)."""
    if filesystem is None:
        return Path(path).read_text(encoding="utf-8")
    with filesystem.open_input_stream(str(fs_path(path, filesystem))) as handle:
        return handle.readall().decode()


def read_bytes(path: StorePath, filesystem: "pyarrow.fs.FileSystem | None") -> bytes:
    """Read a whole file as bytes (a file to fingerprint)."""
    if filesystem is None:
        return Path(path).read_bytes()
    with filesystem.open_input_stream(str(fs_path(path, filesystem))) as handle:
        return handle.readall()


def replace_into_place(tmp: Path, target: Path) -> None:
    """Rename ``tmp`` onto ``target``, replacing it: the last step of every atomic local write.

    Windows refuses a rename onto a file that is open (a reader such as the dashboard,
    holding it for a moment) or that another writer is replacing at that instant, with
    ``PermissionError`` (WinError 5), where POSIX renames regardless. So on Windows a
    refused rename is retried after each wait in :data:`WINDOWS_REPLACE_WAITS_S`, and the
    last attempt's error is raised; on POSIX it is one rename.
    """
    if os.name == "nt":
        for wait in WINDOWS_REPLACE_WAITS_S:
            try:
                tmp.replace(target)
                return
            except PermissionError:
                time.sleep(wait)
    tmp.replace(target)


#: How many random characters a temporary file's name carries (:func:`temporary_name`). With the process id
#: beside them, two writers of one path never share a temporary file (32 random bits between two writes of one
#: path in one process); and few, because a Windows with long paths off limits the whole path, the temporary
#: name's included, to :data:`WINDOWS_MAX_PATH` characters.
TEMPORARY_TOKEN_CHARS: int = 8

#: The most digits a process id has: a 32-bit number, as on Windows.
PID_DIGITS_MAX: int = 10


def _temporary_name(name: str, pid: str, token: str) -> str:
    """The one form of a temporary name: ``.<name>.<process id>.<token>.tmp``."""
    return f".{name}.{pid}.{token}.tmp"


def longest_temporary_name(name: str) -> str:
    """The longest name :func:`temporary_name` can give ``name``: a process id of :data:`PID_DIGITS_MAX` digits.

    What a check of a path's length counts for a file written through
    :func:`write_bytes` (``riseup.models.io.runs.longest_round_path``).
    """
    return _temporary_name(name, "9" * PID_DIGITS_MAX, "f" * TEMPORARY_TOKEN_CHARS)


#: The most characters :func:`temporary_name` adds to the name it is written for: the leading ``.``, then
#: ``.<process id>.<token>.tmp``. What a path-length budget below a dataset root counts on top of a file's own
#: path (``riseup.viz.views.dataset.ROOM_BELOW_ROOT``).
TEMPORARY_NAME_EXTRA: int = len(longest_temporary_name(""))


def temporary_name(name: str) -> str:
    """The name a file called ``name`` is written under before :func:`write_bytes` renames it into place.

    ``.<name>.<process id>.<token>.tmp``, the token :data:`TEMPORARY_TOKEN_CHARS`
    random hexadecimal characters: dot-prefixed, so a leftover from a killed
    run is hidden and matches no reader's pattern, and at most
    :data:`TEMPORARY_NAME_EXTRA` characters longer than ``name``.

    Examples
    --------
    ``temporary_name("select_predictions.parquet")`` ->
    ``".select_predictions.parquet.23804.9f2c41ab.tmp"``
    """
    return _temporary_name(name, str(os.getpid()), secrets.token_hex(TEMPORARY_TOKEN_CHARS // 2))


#: :func:`_temporary_name`'s form, read back (:func:`parse_temporary_name`).
_TEMPORARY_NAME = re.compile(
    rf"\.(?P<name>.+)\.(?P<pid>[0-9]{{1,{PID_DIGITS_MAX}}})\.(?P<token>[0-9a-f]{{{TEMPORARY_TOKEN_CHARS}}})\.tmp")


def parse_temporary_name(name: str) -> tuple[str, int] | None:
    """The file a temporary file called ``name`` was written for, and the process that wrote it; ``None`` where
    ``name`` is not a temporary name (:func:`temporary_name`).

    What a clean-up reads to tell a temporary file a killed process left behind (its process gone) from one a live
    writer may still rename or link into place.

    Examples
    --------
    ``parse_temporary_name(".select_predictions.parquet.23804.9f2c41ab.tmp")`` ->
    ``("select_predictions.parquet", 23804)``
    """
    found = _TEMPORARY_NAME.fullmatch(name)
    return None if found is None else (found["name"], int(found["pid"]))


def write_bytes(
    path: StorePath, data: bytes, filesystem: "pyarrow.fs.FileSystem | None"
) -> None:
    """Write bytes, creating the parent where the filesystem needs one.

    On a local disk the bytes go to a dot-prefixed sibling first and are
    renamed into place, so the destination never exists half-written; the
    sibling's name (:func:`temporary_name`) carries the process id and a short
    random token, so two writers of one path never share a temporary file
    (each rename lands whole, the last one wins; on Windows through
    :func:`replace_into_place`'s retry). An object store publishes an object
    whole or not at all, so it needs no such step.
    """
    mkdir(parent(path), filesystem)
    if filesystem is None:
        target = Path(path)
        tmp = target.parent / temporary_name(target.name)
        try:
            tmp.write_bytes(data)
            replace_into_place(tmp, target)
        finally:
            tmp.unlink(missing_ok=True)
        return
    with filesystem.open_output_stream(str(fs_path(path, filesystem))) as handle:
        handle.write(data)


def write_text(
    path: StorePath, text: str, filesystem: "pyarrow.fs.FileSystem | None"
) -> None:
    """Write a small text file whole (a shard folder's completion marker, a quality summary, a feature set's settings).

    The text encoded as UTF-8, its newlines as given, through :func:`write_bytes`:
    on a local disk renamed into place, so a run killed while writing it, or a
    disk filling up, leaves the file as it was before, never empty or torn.
    """
    write_bytes(path, text.encode("utf-8"), filesystem)
