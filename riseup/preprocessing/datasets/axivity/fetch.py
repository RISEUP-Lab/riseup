"""Axivity fetch: locate and read a root's raw ``.cwa`` files. **All the I/O lives here.**

The plumbing half of the Axivity adapter. It answers one question -- *"get the
bytes into memory"* -- and holds every filesystem touch the adapter makes, so
that ``adapt.py`` can stay a pure function of its arguments.

The pathway has no ``materialize()`` step: the ``.cwa`` files are already on
disk and cheap to re-read, so there is nothing to build a cache from. That verb
exists for datasets whose source of truth is expensive to read repeatedly, such
as a database queried over the network.

Layout read from (the dataset-root contract)::

    <root>/sourcedata/sub-XX/wearable/            # flat: one session
        meta.json                                 # required, see read_sidecar
        sub-XX.cwa
    <root>/sourcedata/sub-XX/ses-YYY/wearable/    # nested: several sessions
        meta.json
        sub-XX_ses-YYY.cwa

The session level sits **above** the modality folder, so a future subject
carrying a second modality gets ``ses-YYY/<modality>/`` for each without the
session id being repeated per modality. A subject uses one layout or the
other, never both.

Reading itself is delegated to
``sensors/accelerometer/readers.read_raw_signal``, which owns every
raw-accelerometer format and the reasoning behind each backend choice. Nothing
about ``.cwa`` parsing lives here.
"""

import json
from pathlib import Path

from tqdm.auto import tqdm

from riseup.preprocessing import timebase
from riseup.preprocessing.datasets import layout
from riseup.preprocessing.io import canonical
from riseup.preprocessing.sensors.accelerometer import readers

#: Extension of an Axivity device's raw files.
RAW_SUFFIX: str = ".cwa"

#: Per-session metadata file inside ``sourcedata/``. **Required**: see
#: :func:`read_sidecar`.
SIDECAR_NAME: str = "meta.json"

#: The one sidecar key a session cannot be processed without. The device writes
#: naive local time and never says which zone it was in, so without this the
#: DST checks downstream cannot run and the recording's clock is uninterpretable
#: to anyone who did not make it.
REQUIRED_SIDECAR_KEYS: tuple[str, ...] = ("RecordingTimezone",)

#: The dataset-level description file at the root, whose ``Acronym`` becomes
#: the study half of every row's ``source``. Read in ``fetch`` rather than in
#: ``adapt.py`` because reading a file is I/O, and ``adapt()`` is pure. Re-exported from ``io/canonical.py``, which owns
#: this filename for every root.
DESCRIPTION_NAME: str = canonical.DESCRIPTION_NAME

#: The modality folder holding a session's raw device files. One level down
#: from the subject in the flat layout, one level down from the session in the
#: nested one. Re-exported from ``datasets/layout.py``, which names the generic
#: layout's folders for every pathway that reads it.
MODALITY_DIR: str = layout.MODALITY_DIR


def list_subjects(data_root) -> list[str]:
    """List subject ids under a dataset root's ``sourcedata/``.

    Parameters
    ----------
    data_root : str or Path
        Dataset root, e.g. ``data/my_study`` -- never hardcoded.

    Returns
    -------
    list of str
        e.g. ``["sub-001", "sub-002"]``, sorted.

    Raises
    ------
    FileNotFoundError
        If ``sourcedata/`` does not exist.
    """
    sourcedata = Path(data_root) / layout.SOURCEDATA_DIR
    if not sourcedata.is_dir():
        raise FileNotFoundError(f"no sourcedata/ directory under {data_root}")
    return sorted(
        p.name for p in sourcedata.iterdir()
        if p.is_dir() and p.name.startswith(layout.SUBJECT_PREFIX)
    )


def find_sessions(data_root, subject_id: str) -> list[dict]:
    """Locate one subject's sessions.

    The layout is ``sourcedata/sub-XX/[ses-YY/]wearable/``, and only that. A
    subject with a single session omits the ``ses-*`` level entirely
    (``sourcedata/sub-XX/wearable/``, yielding ``session_id=None``); a subject
    with several has one ``sourcedata/sub-XX/ses-YYY/wearable/`` per session.
    One form or the other, never both.

    Session identity does not stop here: it is carried onto every canonical row
    as ``session_id``, though never as part of a uniqueness
    key. ``adapt.adapt_subject`` concatenates every session into one
    time-ordered raw signal table, and the canonical tables are timestamp-native,
    so a subject recorded across several sessions contributes to one
    ``epochs``/``daily``/``intervals`` table with the gaps between sessions
    simply visible as gaps in time.

    Parameters
    ----------
    data_root : str or Path
        Dataset root.
    subject_id : str
        e.g. ``"sub-001"``.

    Returns
    -------
    list of dict
        ``{"session_id": str | None, "raw_path": Path, "sidecar_path": Path}``,
        sorted by session id. ``session_id`` is ``None`` for the flat
        single-session layout.

    Raises
    ------
    FileNotFoundError
        If the subject has no ``wearable/`` directory, or if a ``ses-*``
        directory has none. Raised rather than skipped: a session folder with
        no modality folder is a malformed dataset, not an empty one.
    ValueError
        If a session does not contain exactly one ``.cwa`` file -- ambiguity
        here would mean silently picking one recording over another -- or if
        the subject holds both layouts, whose flat recording would otherwise
        never be read.
    """
    subject_dir = Path(data_root) / layout.SOURCEDATA_DIR / subject_id
    session_dirs = sorted(
        p for p in subject_dir.glob(f"{layout.SESSION_PREFIX}*") if p.is_dir()
    )

    if session_dirs and (subject_dir / MODALITY_DIR).is_dir():
        raise ValueError(
            f"{subject_id} holds both layouts, {MODALITY_DIR}/ beside "
            f"{layout.SESSION_PREFIX}* folders, under {data_root}: one form or the other"
        )
    if session_dirs:
        pairs = [(p.name, p / MODALITY_DIR) for p in session_dirs]
    else:
        pairs = [(None, subject_dir / MODALITY_DIR)]

    for session_id, modality_dir in pairs:
        if not modality_dir.is_dir():
            where = subject_id if session_id is None else f"{subject_id}/{session_id}"
            raise FileNotFoundError(
                f"no {MODALITY_DIR}/ directory for {where} under {data_root}"
            )

    sessions = []
    for session_id, session_dir in pairs:
        raw_files = sorted(session_dir.glob(f"*{RAW_SUFFIX}"))
        if len(raw_files) != 1:
            raise ValueError(
                f"expected exactly one {RAW_SUFFIX} file in {session_dir}, "
                f"found {len(raw_files)}"
            )
        sessions.append(
            {
                "session_id": session_id,
                "raw_path": raw_files[0],
                "sidecar_path": session_dir / SIDECAR_NAME,
            }
        )
    return sessions


#: The study acronym declared in the root's ``dataset_description.json`` -- the
#: ``"icl"`` of ``"icl_AX6"`` (an example acronym), read once per subject and handed to the pure
#: ``adapt.compose_source``.
#:
#: The definition moved to ``io/canonical.py``, when the E4
#: adapter needed the identical read. Two adapters each parsing
#: ``dataset_description.json`` their own way is how the file's meaning drifts
#: between cohorts -- the same argument that put the canonical store in one
#: module. ``None`` when the file is absent or declares no ``Acronym``, never
#: an invented value; see the definition for why.
read_dataset_acronym = canonical.dataset_acronym


def read_sidecar(sidecar_path) -> dict:
    """Read one session's ``meta.json``, refusing one that is missing or incomplete.

    The sidecar is part of the Axivity pathway's input contract. A missing one used to read as ``{}``, which silently
    cost the recording its timezone (no DST checks), its ``accelRange`` (no
    axis-range QC check) and its device model (``source`` degraded to the
    acronym alone) -- absence looking like data. ``accelRange`` and
    ``ManufacturersModelName`` stay recommended rather than required.

    Parameters
    ----------
    sidecar_path : str or Path
        The session's ``meta.json``.

    Returns
    -------
    dict
        The parsed sidecar.

    Raises
    ------
    FileNotFoundError
        If the file is absent.
    ValueError
        If it is not a JSON object, lacks a :data:`REQUIRED_SIDECAR_KEYS` entry,
        or names a timezone the IANA database does not know.
    """
    sidecar_path = Path(sidecar_path)
    if not sidecar_path.is_file():
        raise FileNotFoundError(
            f"no {SIDECAR_NAME} at {sidecar_path}: every session needs one, declaring at "
            f"least {list(REQUIRED_SIDECAR_KEYS)}"
        )
    try:
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{sidecar_path} is not valid JSON: {exc}") from exc
    if not isinstance(sidecar, dict):
        raise ValueError(f"{sidecar_path} must hold a JSON object")
    missing = [k for k in REQUIRED_SIDECAR_KEYS if not sidecar.get(k)]
    if missing:
        raise ValueError(f"{sidecar_path} lacks {missing}, which every session must declare")
    try:
        timebase.validate_timezone(sidecar["RecordingTimezone"])
    except Exception as exc:  # ZoneInfoNotFoundError, or a non-string value
        raise ValueError(
            f"{sidecar_path}: RecordingTimezone {sidecar['RecordingTimezone']!r} is not an "
            "IANA timezone name, e.g. 'Europe/London'"
        ) from exc
    return sidecar


def fetch_session(raw_path, sidecar_path, *, session_id: str | None = None) -> dict:
    """Read one session's device file and its ``meta.json``.

    Parameters
    ----------
    raw_path : str or Path
        The session's ``.cwa`` file.
    sidecar_path : str or Path
        The session's ``meta.json``, read through :func:`read_sidecar`, which
        refuses a missing or incomplete one.
    session_id : str, optional
        Carried through to the result.

    Returns
    -------
    dict
        ``{"data": pd.DataFrame, "info": dict, "sidecar": dict,
        "session_id": str | None}`` -- the shape ``adapt.adapt_session``
        consumes and ``synthetic.make_session`` imitates.

    Notes
    -----
    **There is no windowed read here, and the format is why.** The E4 and
    EmbracePlus readers can serve one hour without reading the rest -- rows are
    arithmetic in a CSV, and EmbracePlus's segment index says which Avro files
    hold a window. The ``.cwa`` reader reads the whole device file: one of
    hundreds of MB takes seconds and several GB of memory at peak.

    So a caller wanting a window reads the session, slices, and releases it --
    one recording in memory at a time.
    Decoding ``.cwa`` blocks directly would give a real windowed read and
    is recorded as the answer if recordings grow past what a laptop can hold.
    """
    raw_path, sidecar_path = Path(raw_path), Path(sidecar_path)
    # The sidecar first: it is a few bytes, and refusing a session should not
    # cost a multi-gigabyte read.
    sidecar = read_sidecar(sidecar_path)
    result = readers.read_raw_signal(raw_path, file_format=RAW_SUFFIX)
    return {
        "data": result["data"],
        "info": result["info"],
        "sidecar": sidecar,
        "session_id": session_id,
    }


def fetch_subject(data_root, subject_id: str, *, progress: bool = True) -> list[dict]:
    """Read every session of one subject.

    Parameters
    ----------
    data_root : str or Path
        Dataset root.
    subject_id : str
        e.g. ``"sub-001"``.
    progress : bool, optional
        Show a progress bar over sessions. Default True.

    Returns
    -------
    list of dict
        One entry per session, as :func:`fetch_session` returns, each carrying
        the root's ``dataset_acronym`` as well -- ready to hand to
        ``adapt.adapt_subject``. The acronym is a property of the root rather
        than of a session, but it rides on each session dict because that dict
        is the whole of ``adapt()``'s input: anything not on it is something
        the pure half would have to go to disk for.
    """
    sessions = find_sessions(data_root, subject_id)
    acronym = read_dataset_acronym(data_root)
    fetched = []
    for s in tqdm(
        sessions, desc=f"Reading {subject_id}", disable=not progress, leave=False
    ):
        session = fetch_session(
            s["raw_path"], s["sidecar_path"], session_id=s["session_id"]
        )
        session["dataset_acronym"] = acronym
        fetched.append(session)
    return fetched
