"""Empatica E4: locate and read ``sourcedata/`` -- **all the I/O lives here**.

The counterpart to the pure ``adapt.py``. Everything needing a filesystem is
quarantined in this module, which is what makes the entire scientific content
of the adapter unit-testable with no data present.

Two layouts, detected per root
------------------------------

The files are the same in both -- one headerless CSV per stream, Empatica's
own format -- and only where they sit and how a recording is named differ.
:func:`detect_layout` decides once per root: **generic** when ``sourcedata/``
holds at least one ``sub-*`` folder, **vendor** otherwise.

The **generic layout** is the dataset-root contract's, the one a data
release lays out (file names in either case)::

    <root>/
    |-- dataset_description.json
    |-- participants.csv              one row per recording: participant_id,
    |                                 session_id (= the two folder names), timezone
    `-- sourcedata/
        |-- sub-001/
        |   |-- ses-01/wearable/{acc,bvp,eda,temp,hr,ibi,tags}.csv
        |   `-- ses-02/wearable/...
        |-- sub-002/ses-01/wearable/...    session ids repeat across participants
        `-- other/...                      not a sub-* folder: reported, not processed

A recording is named by the pair (``participant_id``, ``session_id``), the
folder names, and matched to the participants row holding the same pair. The
session level is required: every E4 recording is a session, and the
participants file names it.

The **vendor layout** is what the device exports: one flat directory per
session, keyed by a 7-digit export code that is unique on its own, with no
subject level and no modality folder::

    <root>/
    |-- dataset_description.json      Acronym "my_study_e4"
    |-- participants.parquet          SUPPLIED -- the session -> participant map,
    |                                 one row per session: participant_id,
    |                                 session_id (= the folder name), timezone
    `-- sourcedata/
        |-- 1234567/                  <- session id. Flat.
        |   |-- ACC.csv BVP.csv EDA.csv TEMP.csv HR.csv IBI.csv tags.csv info.txt
        |-- 1234567.zip               a session may be present zipped AND extracted
        `--... one folder per session

It is read as exported, never cast into the generic layout: an adapter may know
its device's native shape, and what must not drift is the *output*. The
directory name is an export code and carries no identity, so the participant
comes from the study's own participants file, which this module reads and
attaches to every session dict -- the session dict is the whole of
``adapt()``'s input, so anything not on it is something the pure half would
have to go to disk for.

In both layouts the **internal key is the pair**: :func:`read_session_index`
keys the participants file by it, and a recording is printed as its
:func:`recording_label` -- the session id in the vendor layout, as reports
always named it there, and ``participant_id/session_id`` in the generic one.
Stream file names match whatever their case (``ACC.csv``, ``acc.csv``); the
uppercase names of :data:`KNOWN_STREAMS` stay the streams' identities.

The participants file is the list of what to process
-----------------------------------------------------

A recording folder with no row is not processed; a row with no folder is data
that never arrived. Both directions are reported by :func:`session_report`
rather than quietly dropped, and a recording with no row is never assigned a
synthetic ``participant_id``. **Exclusion is expressed by leaving a recording
out of the file**: the package knows no exclusion column, so a study's own
reasons for excluding a recording are applied by whatever builds its
participants file, and
a folder left out reads here as "not listed", never as an error.
"""

import dataclasses
import zipfile
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from riseup.preprocessing import timebase
from riseup.preprocessing.datasets import layout
from riseup.preprocessing.io import canonical
from riseup.preprocessing.tables import participants as participants_table

#: Recordings live under this, in either layout. Re-exported from
#: ``datasets/layout.py``.
SOURCEDATA_DIR: str = layout.SOURCEDATA_DIR

#: Re-exported so the filename has one definition for every root.
DESCRIPTION_NAME: str = canonical.DESCRIPTION_NAME

#: ``sourcedata/sub-XX/ses-YY/wearable/<stream>.csv`` (the dataset-root
#: contract), the layout a release lays out. :func:`detect_layout`.
LAYOUT_GENERIC: str = "generic"

#: ``sourcedata/<export code>/<STREAM>.csv``, Empatica's own export.
LAYOUT_VENDOR: str = "vendor"

#: The two layouts, in the order :func:`detect_layout` tries them.
LAYOUTS: tuple[str, ...] = (LAYOUT_GENERIC, LAYOUT_VENDOR)

#: Every stream file's extension, matched whatever its case like the name.
STREAM_SUFFIX: str = ".csv"

#: The streams this pass reads. ``ACC`` drives the accelerometer pipeline;
#: ``TEMP`` supplies the optional temperature channel that pipeline consumes
#: for calibration's temperature term, its plausibility bound and ``temp_avg``,
#: *and* the temperature Kleckner's rule 3 judges EDA validity by. ``EDA`` and
#: ``BVP`` drive ``sensors/eda/`` and ``sensors/bvp/``.
#:
#: ``HR``/``IBI`` remain unread: both are vendor-derived with no pipeline at
#: all, and ``IBI`` in particular is irregularly sampled and belongs in
#: ``intervals``, never in ``epochs``.
#:
#: Reading a stream costs a CSV parse per session, so ``extract_epochs`` reads
#: only the streams of the sensors it was asked for (:data:`STREAMS_BY_SENSOR`),
#: and a session without the file of a sensor left out is processed as if the
#: file were there; a caller can name others through ``fetch_kwargs``.
DEFAULT_STREAMS: tuple[str, ...] = ("ACC", "TEMP", "EDA", "BVP")

#: The streams each sensor pipeline reads: ``TEMP`` with the accelerometer,
#: for ``temp_avg``, and with skin conductance, for Kleckner's rule 3.
#: ``sensors_extraction.extract_epochs`` passes the union for the sensors
#: asked for as ``streams=``, so the file of a sensor that was not asked for is
#: never opened.
STREAMS_BY_SENSOR: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "accelerometer": ("ACC", "TEMP"),
    "eda": ("EDA", "TEMP"),
    "bvp": ("BVP",),
})

#: The streams a session may lack: every stream a run reads but ``ACC``, whose
#: samples are the session. :func:`read_stream` returns ``None`` for a missing
#: ``TEMP.csv``, ``EDA.csv`` or ``BVP.csv``, and the session is then processed
#: without that signal (``temp_avg``, the ``eda_*`` columns, or ``hr_avg``,
#: ``bvp_quality_mean`` and ``prv_*`` empty for it), as when the file holds no
#: sample; a missing ``ACC.csv`` fails the read.
OPTIONAL_STREAMS: tuple[str, ...] = ("TEMP", "EDA", "BVP")

#: Every stream this cohort ships, for callers that want to name one explicitly.
#: The uppercase names are the streams' identities; a file is matched to one
#: whatever the case of its own name (:func:`stream_files`).
KNOWN_STREAMS: tuple[str, ...] = ("ACC", "BVP", "EDA", "TEMP", "HR", "IBI")

#: The participants columns the E4 pathway cannot work without, in both
#: layouts: the CSVs carry UTC timestamps with no offset, so the local clock
#: comes from here, and the pair names the recording -- in the vendor layout
#: the folder is an export code carrying no identity, so the person comes from
#: here too. Every other column is the owner's and passes through untouched.
REQUIRED_COLUMNS: tuple[str, ...] = ("participant_id", "session_id", "timezone")

#: Read when present, as provenance: no E4 file records a device serial.
OPTIONAL_COLUMNS: tuple[str, ...] = ("device_sn",)

#: Columns :func:`read_session_index` takes from the supplied participants file.
INDEX_COLUMNS: tuple[str, ...] = REQUIRED_COLUMNS + OPTIONAL_COLUMNS

#: Columns that describe the **deployment**. Two participants-file rows for one
#: recording -- one ``session_id`` in the vendor layout, one (``participant_id``,
#: ``session_id``) pair in the generic one -- are collapsed when they agree on
#: those of these that are not part of the key, because then they describe the
#: same recording filed twice (one session filed against two visits); they
#: raise when they do not. So in the vendor layout one export code filed under
#: two participants is refused.
DEPLOYMENT_COLUMNS: tuple[str, ...] = ("participant_id", "timezone", "device_sn")

#: Read-buffer for the newline counts (:func:`measure_duration_hours`,
#: :func:`skip_lines`).
_COUNT_CHUNK_BYTES: int = 1 << 20


def sourcedata_dir(data_root) -> Path:
    """``<data_root>/sourcedata``, raising if it is not there."""
    path = Path(data_root) / SOURCEDATA_DIR
    if not path.is_dir():
        raise FileNotFoundError(f"no {SOURCEDATA_DIR}/ under {data_root}")
    return path


def _folders(directory: Path) -> list[Path]:
    """The visible sub-folders of one folder, sorted by name."""
    return sorted(p for p in directory.iterdir() if p.is_dir() and not p.name.startswith("."))


def detect_layout(data_root) -> str:
    """Which layout this root's ``sourcedata/`` is in.

    :data:`LAYOUT_GENERIC` when ``sourcedata/`` holds at least one ``sub-*``
    folder, :data:`LAYOUT_VENDOR` otherwise -- a vendor export has no subject
    level, and its folders are numeric export codes.

    Raises
    ------
    FileNotFoundError
        If the root has no ``sourcedata/``.
    """
    subjects = (p for p in _folders(sourcedata_dir(data_root))
                if p.name.startswith(layout.SUBJECT_PREFIX))
    return LAYOUT_GENERIC if any(True for _ in subjects) else LAYOUT_VENDOR


def _check_layout(name: str) -> str:
    if name not in LAYOUTS:
        raise ValueError(f"unknown E4 layout {name!r}; known: {LAYOUTS}")
    return name


def recording_label(participant_id, session_id, *, layout_name: str) -> str:
    """How one recording is named in a report, and how the session index keys it.

    The session id in the vendor layout, where an export code is unique on its
    own and reports have always named it; ``participant_id/session_id`` in the
    generic one, where session ids repeat across participants. Both ids are
    path-safe (``schema.ID_PATTERN`` holds no ``/``), so the label is the pair.
    """
    if _check_layout(layout_name) == LAYOUT_VENDOR:
        return str(session_id)
    return f"{participant_id}/{session_id}"


def recording_dir(data_root, participant_id, session_id, *, layout_name: str) -> Path:
    """The folder holding one recording's stream files.

    ``sourcedata/<session_id>/`` in the vendor layout,
    ``sourcedata/<participant_id>/<session_id>/wearable/`` in the generic one.
    """
    source = Path(data_root) / SOURCEDATA_DIR
    if _check_layout(layout_name) == LAYOUT_VENDOR:
        return source / str(session_id)
    return source / str(participant_id) / str(session_id) / layout.MODALITY_DIR


def stream_files(directory) -> dict[str, tuple[str, ...]]:
    """Which files in one folder hold which stream, names matched whatever their case.

    ``ACC.csv``, ``acc.csv`` and ``Acc.csv`` all hold ``ACC``. A stream with
    more than one file here -- two names differing only by case, possible on a
    case-sensitive file system -- is ambiguous, and :func:`find_stream_file`
    refuses it; this only lists.

    Returns
    -------
    dict
        ``{stream: (file name, ...)}`` for each of :data:`KNOWN_STREAMS` found,
        names sorted. Files that hold no known stream (``tags.csv``,
        ``info.txt``) do not appear.
    """
    found: dict[str, list[str]] = {}
    for path in sorted(Path(directory).iterdir()):
        stem, suffix = path.stem, path.suffix
        if path.is_file() and suffix.lower() == STREAM_SUFFIX and stem.upper() in KNOWN_STREAMS:
            found.setdefault(stem.upper(), []).append(path.name)
    return {stream: tuple(names) for stream, names in found.items()}


def find_stream_file(directory, stream: str) -> Path:
    """The one file in ``directory`` holding ``stream``, its name matched whatever its case.

    Raises
    ------
    FileNotFoundError
        If no file holds it.
    ValueError
        If two files do, differing only by case: picking one would be choosing
        a recording.
    """
    names = stream_files(directory).get(stream.upper(), ())
    if not names:
        raise FileNotFoundError(
            f"{Path(directory)}: no {stream}{STREAM_SUFFIX} (its name in any case) in this session"
        )
    if len(names) > 1:
        raise ValueError(
            f"{Path(directory)}: {', '.join(names)} differ only by case, so which one holds "
            f"{stream} is ambiguous. Keep one."
        )
    return Path(directory) / names[0]


#: The words :func:`files_without_samples` gives each kind of stream file that holds no samples.
NO_BYTES: str = "empty"
HEADER_ONLY: str = "a header and no samples"


def files_without_samples(directory) -> dict[str, str]:
    """Which files in one folder, of the streams a run reads, hold no samples, and of which kind.

    Only the streams of :data:`DEFAULT_STREAMS` are looked at: ``HR.csv`` and
    ``IBI.csv`` are not read by a run.

    A stream file states its start and its rate in its first two rows and holds
    a sample in each row after them (:func:`read_stream`). One with no third row
    holds none: an empty file, of no bytes at all (:data:`NO_BYTES`), or one with
    a header alone (:data:`HEADER_ONLY`, also a file whose header is cut short).
    Reads at most three lines of each file and parses none.

    Returns
    -------
    dict
        ``{file name: kind}``, names as on disk and sorted; empty when every
        stream file holds a sample.
    """
    found: dict[str, str] = {}
    for stream, names in stream_files(directory).items():
        if stream not in DEFAULT_STREAMS:
            continue
        for name in names:
            path = Path(directory) / name
            if path.stat().st_size == 0:
                found[name] = NO_BYTES
                continue
            with path.open("rb") as handle:
                rows = [handle.readline() for _ in range(3)]
            if not rows[2].strip():
                found[name] = HEADER_ONLY
    return dict(sorted(found.items()))


@dataclasses.dataclass(frozen=True)
class SourcedataScan:
    """What ``sourcedata/`` holds, from listings alone (:func:`scan_sourcedata`).

    Attributes
    ----------
    layout : str
        :data:`LAYOUT_GENERIC` or :data:`LAYOUT_VENDOR`.
    recordings : dict
        ``{label: folder}`` -- every recording folder, keyed by its
        :func:`recording_label`, holding that recording's stream files.
    no_session_level : tuple of str
        Generic layout: ``sub-*`` folders holding a ``wearable/`` folder, or
        stream files, directly -- a recording with no session level.
    no_modality_dir : tuple of str
        Generic layout: ``sub-*/ses-*`` folders with no ``wearable/`` inside.
    no_sessions : tuple of str
        Generic layout: ``sub-*`` folders holding no session at all.
    mixed : tuple of str
        Generic layout: top-level folders that are not ``sub-*`` but hold
        stream files directly -- the vendor layout beside the generic one.
    not_participants : tuple of str
        Generic layout: the other top-level folders that are not ``sub-*``.
        Not participants, so not processed; not an error.
    """

    layout: str
    recordings: dict
    no_session_level: tuple[str, ...] = ()
    no_modality_dir: tuple[str, ...] = ()
    no_sessions: tuple[str, ...] = ()
    mixed: tuple[str, ...] = ()
    not_participants: tuple[str, ...] = ()

    @property
    def problems(self) -> tuple[str, ...]:
        """Every malformed folder, each with what is wrong -- empty on a well-formed root."""
        modality = layout.MODALITY_DIR
        return (
            tuple(f"{f}: a recording with no session level (needs {f}/ses-*/{modality}/)"
                  for f in self.no_session_level)
            + tuple(f"{f}: a session folder with no {modality}/ inside"
                    for f in self.no_modality_dir)
            + tuple(f"{f}: a participant folder holding no session" for f in self.no_sessions)
            + tuple(f"{f}: stream files beside sub-* folders (two layouts in one root)"
                    for f in self.mixed)
        )


def scan_sourcedata(data_root) -> SourcedataScan:
    """List every recording under ``sourcedata/``, and every folder that is malformed.

    Never raises for a malformed folder: ``compliance.check_root`` reports them
    all at once from this, and :func:`list_recordings` refuses a root holding
    any. Opens no file.

    Raises
    ------
    FileNotFoundError
        If the root has no ``sourcedata/``.
    """
    source = sourcedata_dir(data_root)
    layout_name = detect_layout(data_root)
    if layout_name == LAYOUT_VENDOR:
        # Hidden entries (.DS_Store) and the sibling .zip archives are not
        # directories and so do not appear.
        return SourcedataScan(LAYOUT_VENDOR, {p.name: p for p in _folders(source)})

    recordings: dict[str, Path] = {}
    no_session_level, no_modality_dir, no_sessions, mixed, others = [], [], [], [], []
    for top in _folders(source):
        if not top.name.startswith(layout.SUBJECT_PREFIX):
            (mixed if stream_files(top) else others).append(top.name)
            continue
        sessions = [p for p in _folders(top) if p.name.startswith(layout.SESSION_PREFIX)]
        if (top / layout.MODALITY_DIR).is_dir() or stream_files(top):
            no_session_level.append(top.name)
        elif not sessions:
            no_sessions.append(top.name)
        for session in sessions:
            label = recording_label(top.name, session.name, layout_name=LAYOUT_GENERIC)
            if (session / layout.MODALITY_DIR).is_dir():
                recordings[label] = session / layout.MODALITY_DIR
            else:
                no_modality_dir.append(label)
    return SourcedataScan(
        LAYOUT_GENERIC,
        recordings,
        no_session_level=tuple(no_session_level),
        no_modality_dir=tuple(no_modality_dir),
        no_sessions=tuple(no_sessions),
        mixed=tuple(mixed),
        not_participants=tuple(others),
    )


def list_recordings(data_root) -> dict[str, Path]:
    """Every recording folder under ``sourcedata/``, by its :func:`recording_label`.

    Raises
    ------
    FileNotFoundError
        If the root has no ``sourcedata/``.
    ValueError
        If any folder is malformed (:attr:`SourcedataScan.problems`), naming
        every one: a session folder with no ``wearable/`` is a malformed
        dataset, not an empty one.
    """
    scan = scan_sourcedata(data_root)
    if scan.problems:
        raise ValueError(
            f"{sourcedata_dir(data_root)} is malformed for the E4 pathway: "
            + "; ".join(scan.problems)
        )
    return scan.recordings


def list_session_dirs(data_root) -> list[str]:
    """Every recording under ``sourcedata/``, by its :func:`recording_label`, sorted.

    Labels only, not paths -- they are the join key against the session
    index. In the vendor layout a label is the folder's own name.
    """
    return sorted(list_recordings(data_root))


def ensure_extracted(data_root, *, overwrite: bool = False, progress: bool = True) -> dict:
    """Extract ``<session>.zip`` wherever ``<session>/`` is absent (the vendor layout).

    A no-op on a root whose archives all have a
    sibling directory -- but a fresh transfer arrives as zips alone, and
    discovering that at the first ``FileNotFoundError`` mid-run is worse than
    checking once.

    Parameters
    ----------
    data_root : str or Path
        Dataset root.
    overwrite : bool, optional
        Re-extract even where the directory exists. Default ``False``, the
        OVERWRITE-guard convention: an expensive
        step is never re-run by accident.
    progress : bool, optional
        Show a progress bar. Default ``True``.

    Returns
    -------
    dict
        ``{"n_archives", "n_extracted", "extracted": [session ids]}``.

    Raises
    ------
    ValueError
        On a generic-layout root, which is read as laid out: an archive beside
        ``sub-*`` folders would extract into a folder that is no participant.
    """
    if detect_layout(data_root) != LAYOUT_VENDOR:
        raise ValueError(
            f"{data_root} is in the generic layout (sourcedata/sub-*/ses-*/wearable/), read "
            "as laid out; extracting session archives is for Empatica's export layout only."
        )
    source = sourcedata_dir(data_root)
    archives = sorted(source.glob("*.zip"))
    extracted: list[str] = []
    for archive in tqdm(
        archives, desc="Extracting E4 sessions", disable=not progress, leave=False
    ):
        target = archive.with_suffix("")
        if target.is_dir() and not overwrite:
            continue
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(target)
        extracted.append(target.name)
    return {
        "n_archives": len(archives),
        "n_extracted": len(extracted),
        "extracted": extracted,
    }


def read_session_index(data_root, *, layout_name: str | None = None) -> pd.DataFrame:
    """The recording -> participant map, from the supplied ``participants`` file.

    Read through ``tables/participants.read_participants``, so the supplied file
    reaches this adapter the same way it reaches the gate that validates it --
    one reader, one set of dtype restorations, and a format the owner chose.
    Parquet is the safe one for a vendor-layout root: its 7-digit session codes
    come back as ``int64`` from a CSV, and the canonical identifier is a string.

    ``timebase.validate_timezone`` is called **here**, in the I/O half, so a
    bad IANA zone points at the recording that declares it rather than at a
    window sweep that may not run for another hour.

    Parameters
    ----------
    data_root : str or Path
        Dataset root.
    layout_name : str, optional
        :data:`LAYOUT_GENERIC` or :data:`LAYOUT_VENDOR`; detected from the root
        (:func:`detect_layout`) when omitted. It decides which rows describe
        one recording: one ``session_id`` in the vendor layout, one
        (``participant_id``, ``session_id``) pair in the generic one.

    Returns
    -------
    pd.DataFrame
        One row per recording, indexed by its :func:`recording_label` (named
        ``recording``), holding the present :data:`INDEX_COLUMNS` --
        ``participant_id`` and ``session_id`` as strings, ``timezone``
        validated.

    Raises
    ------
    FileNotFoundError
        If the root declares no participants file.
    ValueError
        If it lacks a :data:`REQUIRED_COLUMNS` entry, if a ``timezone`` cell is
        empty, or if two rows for one recording disagree about the deployment.
    """
    layout_name = _check_layout(layout_name or detect_layout(data_root))
    frame = participants_table.read_participants(data_root)
    missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(
            f"{participants_table.find_participants_file(data_root)}: the E4 pathway needs "
            f"{', '.join(missing)}. The CSVs carry UTC timestamps with no zone, so the zone comes from "
            "the participants file, and its participant_id and session_id name each "
            "recording (an Empatica export code carries no participant identity)."
        )

    present = [c for c in INDEX_COLUMNS if c in frame.columns]
    index = frame[present].copy()
    index["session_id"] = index["session_id"].astype("string")
    index["participant_id"] = index["participant_id"].astype("string")
    index.index = pd.Index(
        [recording_label(p, s, layout_name=layout_name)
         for p, s in zip(index["participant_id"], index["session_id"])],
        name="recording",
    )

    # Collapse rows describing the same deployment; refuse rows that disagree.
    # `dropna=False` so a recording whose deployment columns are all null still
    # forms one group rather than vanishing.
    checkable = [c for c in DEPLOYMENT_COLUMNS if c in index.columns]
    if layout_name == LAYOUT_GENERIC:
        checkable = [c for c in checkable if c != "participant_id"]
    named = (
        "session id(s)" if layout_name == LAYOUT_VENDOR
        else "recording(s) (participant_id/session_id)"
    )
    if checkable:
        n_distinct = index.groupby(level=0, dropna=False)[checkable].nunique(dropna=False)
        conflicting = n_distinct.index[(n_distinct > 1).any(axis=1)].tolist()
        if conflicting:
            raise ValueError(
                f"{len(conflicting)} {named} appear more than once in the "
                f"participants file with DISAGREEING deployment details ({', '.join(checkable)}): "
                f"{', '.join(map(str, sorted(conflicting)[:5]))}. One recording described two ways is a data "
                "error, not something this adapter may pick between."
            )
    index = index[~index.index.duplicated(keep="last")]

    empty = index.index[index["timezone"].isna()].tolist()
    if empty:
        raise ValueError(
            f"{len(empty)} {named} have no timezone in the participants file: "
            f"{', '.join(map(str, sorted(empty)[:5]))}. Every E4 recording needs an IANA zone, e.g. 'Europe/London'."
        )
    index["timezone"] = [timebase.validate_timezone(str(z)) for z in index["timezone"]]

    return index.sort_index()


def measure_duration_hours(session_dir, stream: str = "ACC") -> float:
    """Recording duration of one session, measured from the stream itself.

    **Not taken from a duration the study recorded by hand**, which records
    the intended deployment, not what the device wrote, and may disagree with
    the recording.
    A duration gate built on it would drop and keep the wrong sessions.

    Counts newlines in a buffered read rather than parsing the file: the
    sample count and the header's own rate are all a duration needs, and
    ``ACC.csv`` runs to tens of MB.

    Parameters
    ----------
    session_dir : str or Path
        One recording's folder (:func:`recording_dir`).
    stream : str, optional
        Which stream to measure. Default ``"ACC"`` -- the stream the
        accelerometer pipeline actually consumes. Its file is matched whatever
        its case (:func:`find_stream_file`).

    Returns
    -------
    float
        Hours. ``0.0`` for a file with a header and no samples, and for an
        empty file (0 bytes), which states no rate either.
    """
    path = find_stream_file(session_dir, stream)
    with path.open("rb") as handle:
        handle.readline()  # row 0: t0, UNIX seconds UTC
        rate_row = handle.readline()  # row 1: fs, Hz
        n_lines = 0
        n_bytes = 0
        trailing_newline = True
        while chunk := handle.read(_COUNT_CHUNK_BYTES):
            n_lines += chunk.count(b"\n")
            n_bytes += len(chunk)
            trailing_newline = chunk.endswith(b"\n")
        # A body not ending in a newline still holds one final sample. Guarded
        # on having read anything at all, so a header-only file with no final
        # newline reports 0 samples rather than inventing one.
        if n_bytes and not trailing_newline:
            n_lines += 1
    if n_lines == 0:
        # No samples, so no duration, whether or not the file states its rate.
        return 0.0
    fs = float(rate_row.decode("utf-8").split(",")[0])
    return n_lines / fs / 3600.0


def reconcile(
    recordings: dict,
    index: pd.DataFrame,
    *,
    min_session_hours: float = 0.0,
    progress: bool = True,
) -> dict:
    """Recording folders against the session index, both directions, plus the duration gate.

    The two directions mean different things and are never netted: a folder the
    file does not list is not processed (the file is the list of what to
    process, and a study that excluded a recording leaves it out), and a row
    with no folder is data that never arrived. Every list names recordings by
    their :func:`recording_label`.

    Parameters
    ----------
    recordings : dict
        ``{label: folder}``, as :func:`list_recordings` returns.
    index : pandas.DataFrame
        As :func:`read_session_index` returns, for the same layout.
    min_session_hours : float, optional
        Recordings shorter than this are reported under ``too_short``. ``0.0``
        (default) skips the measurement entirely, which is the expensive part.
    progress : bool, optional
        Show a progress bar over the duration measurements. Default ``True``.

    Returns
    -------
    dict
        ``n_session_dirs``, ``n_index_rows``, the disjoint label lists
        ``matched``, ``sourcedata_only`` (not listed, not processed) and
        ``index_only``; ``too_short`` (drawn from ``matched``); ``usable``,
        ``n_participants_usable`` and ``min_session_hours``.
    """
    on_disk, in_index = set(recordings), set(index.index)
    matched = sorted(on_disk & in_index)

    too_short: list[str] = []
    if min_session_hours > 0:
        for label in tqdm(
            matched, desc="Measuring E4 sessions", disable=not progress, leave=False
        ):
            if measure_duration_hours(recordings[label]) < min_session_hours:
                too_short.append(label)

    usable = [s for s in matched if s not in set(too_short)]
    return {
        "n_session_dirs": len(recordings),
        "n_index_rows": len(index),
        "matched": matched,
        "sourcedata_only": sorted(on_disk - in_index),
        "index_only": sorted(in_index - on_disk),
        "too_short": sorted(too_short),
        "usable": usable,
        "n_participants_usable": int(index.loc[usable, "participant_id"].nunique())
        if usable
        else 0,
        "min_session_hours": float(min_session_hours),
    }


def session_report(
    data_root, *, min_session_hours: float = 0.0, progress: bool = True
) -> dict:
    """``sourcedata/`` against the participants file, both directions, plus the duration gate.

    :func:`list_recordings`, :func:`read_session_index` and :func:`reconcile`
    over them, in the root's own layout.

    Parameters
    ----------
    data_root : str or Path
        Dataset root.
    min_session_hours : float, optional
        Recordings shorter than this are reported under ``too_short``. ``0.0``
        (default) skips the measurement entirely, which is the expensive part.
    progress : bool, optional
        Show a progress bar over the duration measurements. Default ``True``.

    Returns
    -------
    dict
        :func:`reconcile`'s report, plus ``layout`` (:func:`detect_layout`).

    Raises
    ------
    ValueError
        If a ``sourcedata/`` folder is malformed (:func:`list_recordings`), or
        the participants file cannot index the recordings
        (:func:`read_session_index`).
    """
    layout_name = detect_layout(data_root)
    recordings = list_recordings(data_root)
    index = read_session_index(data_root, layout_name=layout_name)
    report = reconcile(
        recordings, index, min_session_hours=min_session_hours, progress=progress
    )
    return {"layout": layout_name, **report}


def list_subjects(
    data_root, *, min_session_hours: float = 0.0, progress: bool = True
) -> list[str]:
    """Participant labels with at least one usable recording.

    Returns **participant** labels, not session codes, so ``subject_id`` and
    ``participant_id`` are the same string for E4 and
    ``sensors_extraction._read_subject`` needs no special-casing -- the same
    property the Axivity pathway gets for free from its ``sub-XX`` folders.

    Parameters
    ----------
    data_root : str or Path
        Dataset root.
    min_session_hours : float, optional
        Exclude recordings shorter than this. Default ``0.0`` (no gate).
    progress : bool, optional
        Show a progress bar. Default ``True``.

    Returns
    -------
    list of str
        Sorted, unique participant labels, e.g. ``["0000-ZZZ_000", "ABC_012"]``.

    Notes
    -----
    This measures every recording's duration, which is cheap once (seconds for
    a whole cohort) and ruinous once per participant. When processing the whole cohort,
    compute :func:`usable_sessions` and :func:`read_session_index` **once** and
    hand both to ``fetch_subject(sessions=..., index=...)`` --
    ``riseup.run.e4`` does exactly that.
    """
    report = session_report(data_root, min_session_hours=min_session_hours, progress=progress)
    if not report["usable"]:
        return []
    index = read_session_index(data_root, layout_name=report["layout"])
    return sorted(set(index.loc[report["usable"], "participant_id"].dropna().astype(str)))


def usable_sessions(
    data_root, *, min_session_hours: float = 0.0, progress: bool = True
) -> list[str]:
    """The recordings that pass every gate, by :func:`recording_label`, as a flat list.

    A thin wrapper over :func:`session_report`, split out because it is the
    thing a caller processing the whole cohort wants to compute **once** and
    pass to every :func:`fetch_subject` call -- see that function's
    ``sessions=`` parameter.
    """
    report = session_report(data_root, min_session_hours=min_session_hours, progress=progress)
    return sorted(report["usable"])


def sessions_for(
    data_root,
    participant_id: str,
    *,
    sessions: list[str] | None = None,
    index: pd.DataFrame | None = None,
    **kwargs,
) -> list[str]:
    """The recordings belonging to one participant, by :func:`recording_label`, sorted.

    The order is presentational only: ``adapt.adapt_subject`` sorts the samples
    by time whatever order the sessions arrive in.

    Parameters
    ----------
    sessions : list of str, optional
        A pre-computed usable-recording list, as :func:`usable_sessions`
        returns. Given one, this does **no** reconciliation and measures
        nothing.
    index : pandas.DataFrame, optional
        A pre-read session index, as :func:`read_session_index` returns.
    **kwargs
        :func:`usable_sessions`' gates, used only when ``sessions`` is absent.
    """
    if sessions is None:
        sessions = usable_sessions(data_root, **kwargs)
    if index is None:
        index = read_session_index(data_root)
    mine = index.loc[[s for s in sessions if s in index.index]]
    mine = mine[mine["participant_id"].astype(str) == str(participant_id)]
    return sorted(mine.index)


def skip_lines(handle, n_lines: int) -> None:
    """Advance a binary handle past its next ``n_lines`` newlines, in bounded memory.

    Reads :data:`_COUNT_CHUNK_BYTES` at a time and seeks back to just after the
    ``n_lines``-th newline, so the cost is one pass over the bytes skipped and
    the memory one chunk, whatever ``n_lines`` is. A file holding fewer newlines
    leaves the handle at its end, which ``read_csv`` then reads as no data.

    Parameters
    ----------
    handle : binary file object
        Open for reading, seekable, positioned where the count starts.
    n_lines : int
        How many newlines to pass. ``0`` leaves the handle where it is.
    """
    remaining = int(n_lines)
    while remaining > 0:
        chunk = handle.read(_COUNT_CHUNK_BYTES)
        if not chunk:
            return
        newlines = np.flatnonzero(np.frombuffer(chunk, dtype=np.uint8) == ord("\n"))
        if len(newlines) < remaining:
            remaining -= len(newlines)
            continue
        # Back to just after the newline that ends the last skipped row.
        handle.seek(int(newlines[remaining - 1]) + 1 - len(chunk), 1)
        return


def read_stream(
    session_dir, stream: str, *, start: float | None = None, duration: float | None = None
) -> dict | None:
    """Read one E4 CSV, whole or over a window.

    Every E4 CSV has the same three-part shape: row 0 is the session start as a
    UNIX timestamp in **UTC**, row 1 is the sampling rate in Hz, and rows 2+ are
    the samples -- one column for a scalar stream, three (x, y, z) for ``ACC``.
    There is no header token and no time column.

    ``t0`` and ``fs`` are taken from **this file's own** first two rows, never
    from a sibling stream's. That is load-bearing: ``HR.csv`` consistently
    starts at ``t0 + 10 s`` (a firmware warm-up), and the streams' *ends*
    diverge by tens of seconds within one session, so nothing may assume a shared
    clock or a shared length.

    ``IBI.csv`` is deliberately unsupported here -- it has a real header token,
    no rate row, and is irregularly sampled, so it needs its own reader and
    belongs in ``intervals`` rather than on any grid.

    Parameters
    ----------
    session_dir : str or Path
        One recording's folder (:func:`recording_dir`).
    stream : str
        One of :data:`KNOWN_STREAMS`, excluding ``IBI``. Its file is matched
        whatever its case (:func:`find_stream_file`).
    start : float, optional
        UNIX seconds to start at. The rate is fixed and stated in the file, so
        the first row of the window is arithmetic and the rows before it are
        skipped without being parsed (:func:`skip_lines`, in memory that does
        not grow with the offset). They are still scanned -- a CSV's rows
        have no fixed width to seek by -- so the saving shrinks with the
        offset: one hour of ``ACC`` reads much faster than the whole file
        early in a session, and no faster near its end. Clamped to the file's
        own start.
    duration : float, optional
        Seconds to read from ``start``; to the end of the file when omitted.
        Counted from ``start`` as asked, not from the clamped start: a window
        beginning before the file's first sample ends where it was asked to
        end, and one that ends before it -- or starts past the file's last
        sample -- holds no samples.

    Returns
    -------
    dict or None
        ``{"t0_unix": float, "fs": float, "values": np.ndarray, "n_samples":
        int}``, where ``t0_unix`` is **the first sample returned**, not the
        session start, so a windowed read carries its own time origin.
        ``values`` is 1-D for a scalar stream, ``(n, 3)`` for ``ACC``.
        ``None`` for a stream of :data:`OPTIONAL_STREAMS` whose file is not in
        this session directory: the session has no temperature, skin
        conductance or pulse wave. A file holding
        no samples (a header and nothing after it, or no bytes at all) reads as
        a stream with ``n_samples`` 0, which ``adapt.adapt_session`` processes
        as a session without that signal; a file too short to state its start
        and rate (an empty one) gives ``None`` for ``t0_unix`` and ``fs``.

    Raises
    ------
    ValueError
        For ``IBI``, or an unknown stream name.
    FileNotFoundError
        If the file of a stream other than those of :data:`OPTIONAL_STREAMS`
        is not in this session directory.
    ValueError
        Also if two files there hold the stream, their names differing only by
        case (:func:`find_stream_file`).
    """
    if stream == "IBI":
        raise ValueError(
            "IBI.csv is irregularly sampled and has no sample-rate row; it belongs "
            "in the interval table, not on an epoch grid, and "
            "needs its own reader"
        )
    if stream not in KNOWN_STREAMS:
        raise ValueError(f"unknown E4 stream {stream!r}; known: {KNOWN_STREAMS}")

    try:
        path = find_stream_file(session_dir, stream)
    except FileNotFoundError:
        # A session without its temperature, skin conductance or pulse file is
        # a session without that signal, processed as one (`adapt_session` warns
        # and records it); the accelerometer's file is required.
        if stream in OPTIONAL_STREAMS:
            return None
        raise

    if start is None and duration is None:
        try:
            record = pd.read_csv(path, header=None).to_numpy()
        except pd.errors.EmptyDataError:
            # An empty file (0 bytes): no start, no rate and no samples.
            return _no_samples(stream)
        if len(record) < 2:
            return _no_samples(stream)
        if record.ndim == 1:
            t0, fs, values = record[0], record[1], record[2:]
        else:
            t0, fs = record[0, 0], record[1, 0]
            values = record[2:, 0] if record.shape[1] == 1 else record[2:]
        return {
            "t0_unix": float(t0),
            "fs": float(fs),
            "values": np.asarray(values),
            "n_samples": int(len(values)),
        }

    try:
        header = pd.read_csv(path, header=None, nrows=2).to_numpy()
    except pd.errors.EmptyDataError:
        return _no_samples(stream)
    if len(header) < 2:
        return _no_samples(stream)
    t0 = float(header[0, 0] if header.ndim > 1 else header[0])
    fs = float(header[1, 0] if header.ndim > 1 else header[1])
    # The window is [start, start + duration) on this file's own clock, and
    # both edges are clamped to the file: a window that begins before the first
    # sample keeps its END, so it comes back shorter rather than shifted later.
    first = 0 if start is None else int((float(start) - t0) * fs)
    offset = max(0, first)
    n_rows = None
    if duration is not None:
        n_rows = max(0, first + int(round(float(duration) * fs)) - offset)
    empty = np.empty((0, 3)) if stream == "ACC" else np.empty(0)
    if n_rows == 0:
        return {"t0_unix": t0 + offset / fs, "fs": fs, "values": empty, "n_samples": 0}
    with path.open("rb") as handle:
        # The rows before the window are skipped by counting newlines on the
        # handle, never by `read_csv(skiprows=n)`: pandas turns an integer
        # `skiprows` into a set of every skipped row number, about 100 bytes a
        # row, so a window a month into a 32 Hz file would cost over 10 GB.
        skip_lines(handle, 2 + offset)
        try:
            window = pd.read_csv(handle, header=None, nrows=n_rows).to_numpy()
        except pd.errors.EmptyDataError:
            # The window starts past this stream's last sample. The streams of
            # one session end tens of seconds apart, so this is ordinary near a
            # session's end and is an empty window, not an unreadable file.
            return {"t0_unix": t0 + offset / fs, "fs": fs, "values": empty, "n_samples": 0}
    # float64, as the whole read is: there the two float header rows make the
    # parse float, and an integer stream (ACC) must not change dtype with the
    # way it was read.
    window = window.astype("float64")
    values = window if window.ndim > 1 and window.shape[1] > 1 else window.reshape(-1)
    return {
        # The window's own first sample: `adapt` rebuilds the time axis from
        # this and `fs`, so it must not be the session's start.
        "t0_unix": t0 + offset / fs,
        "fs": fs,
        "values": np.asarray(values),
        "n_samples": int(len(values)),
    }


def _no_samples(stream: str) -> dict:
    """What :func:`read_stream` returns for a file too short to state its start and rate."""
    values = np.empty((0, 3)) if stream == "ACC" else np.empty(0)
    return {"t0_unix": None, "fs": None, "values": values, "n_samples": 0}


def fetch_session(
    session_dir,
    meta: dict,
    *,
    streams: tuple[str, ...] = DEFAULT_STREAMS,
    dataset_acronym: str | None = None,
    start: float | None = None,
    duration: float | None = None,
) -> dict:
    """Read one session's streams plus the study metadata describing it.

    Parameters
    ----------
    session_dir : str or Path
        One recording's folder (:func:`recording_dir`).
    meta : dict
        That recording's row from :func:`read_session_index`, as a dict. Must
        carry ``session_id``, ``participant_id`` and ``timezone``: the CSVs
        contain none of them, and ``info.txt`` describes the files' format,
        so it carries nothing either. The session id is taken from
        here, **never from the folder's name**, which is ``wearable`` in the
        generic layout.
    streams : tuple of str, optional
        Which streams to read. Default :data:`DEFAULT_STREAMS`.
    dataset_acronym : str, optional
        Rides on the result so ``adapt()`` never goes to disk for it.
    start, duration : float, optional
        A window, in UNIX seconds and seconds (:func:`read_stream`). Each
        stream is cut by its **own** clock, which is what the streams'
        diverging starts and ends require.

    Returns
    -------
    dict
        ``{"streams": {name: read_stream(...)}, "meta": dict, "session_id":
        str, "participant_id": str, "dataset_acronym": str | None}`` -- the
        shape ``adapt.adapt_session`` consumes. A stream asked for whose file
        is missing and optional (:data:`OPTIONAL_STREAMS`) is ``None``: asked
        for and absent, which is different from not asked for.

    Raises
    ------
    ValueError
        If ``meta`` names no ``session_id``.
    """
    session_dir = Path(session_dir)
    if meta.get("session_id") is None or pd.isna(meta.get("session_id")):
        raise ValueError(
            f"{session_dir}: the session's row names no session_id; it is read from the "
            "session index (read_session_index), never from the folder's name"
        )
    return {
        "streams": {
            name: read_stream(session_dir, name, start=start, duration=duration)
            for name in streams
        },
        "meta": dict(meta),
        "session_id": str(meta["session_id"]),
        "participant_id": meta.get("participant_id"),
        "dataset_acronym": dataset_acronym,
    }


def fetch_subject(
    data_root,
    subject_id: str,
    *,
    streams: tuple[str, ...] = DEFAULT_STREAMS,
    min_session_hours: float = 0.0,
    sessions: list[str] | None = None,
    index: pd.DataFrame | None = None,
    progress: bool = True,
) -> list[dict]:
    """Read every usable session of one participant.

    The signature ``sensors_extraction._read_subject`` calls, so ``subject_id``
    is positional and everything else is defaulted.

    Parameters
    ----------
    data_root : str or Path
        Dataset root.
    subject_id : str
        A **participant** label, as :func:`list_subjects` returns -- for E4
        this is also the ``participant_id``.
    streams : tuple of str, optional
        Which streams to read. Default :data:`DEFAULT_STREAMS`.
    min_session_hours : optional
        The duration gate; see :func:`list_subjects`. Ignored when ``sessions``
        is supplied -- the caller has already applied them.
    sessions : list of str, optional
        A pre-computed usable-recording list (:func:`usable_sessions`, by
        :func:`recording_label`), and ``index`` a pre-read session index.
        **Pass both when processing more than one participant.** Without them
        every call re-reads the participants file and re-measures every
        session -- seconds each, which is minutes of pure overhead across the
        cohort. The defaults keep a single-participant call correct on its own.
    progress : bool, optional
        Show a progress bar over sessions. Default ``True``.

    Returns
    -------
    list of dict
        One entry per session, as :func:`fetch_session` returns, each carrying
        the root's ``dataset_acronym`` and the participant label -- ready to
        hand to ``adapt.adapt_subject``. Both are properties of the root or the
        study file rather than of a session, but they ride on each session dict
        because that dict is the whole of ``adapt()``'s input.

    Raises
    ------
    ValueError
        If the participant has no usable session.
    """
    layout_name = detect_layout(data_root)
    if index is None:
        index = read_session_index(data_root, layout_name=layout_name)
    labels = sessions_for(
        data_root,
        subject_id,
        sessions=sessions,
        index=index,
        min_session_hours=min_session_hours,
        progress=False,
    )
    if not labels:
        raise ValueError(
            f"{subject_id}: no usable session (min_session_hours={min_session_hours})"
        )

    acronym = canonical.dataset_acronym(data_root)
    fetched = []
    for label in tqdm(labels, desc=f"Reading {subject_id}", disable=not progress, leave=False):
        meta = index.loc[label].to_dict()
        fetched.append(
            fetch_session(
                recording_dir(
                    data_root, meta["participant_id"], meta["session_id"], layout_name=layout_name
                ),
                meta,
                streams=streams,
                dataset_acronym=acronym,
            )
        )
    return fetched
