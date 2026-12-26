"""EmbracePlus ``materialize()`` -- the date-major Avro root to a segment index.

The first of the four verbs: *"make the source of truth cheaply readable"*. It
runs **once per project**, takes minutes, and exists because the
question every later step asks -- which files cover this participant's
deployment, at what rates, with what UTC offset -- costs a decode of the
whole root to answer from the files and kilobytes to answer from the
index.

What it writes, under ``<root>/cache/``::

    segments/parts/<code>.parquet   one part per Empatica code (the resume unit;
                                    removed once coalesced)
    segments.parquet                one row per (file, stream): SEGMENT_COLUMNS
    deployments.parquet             one row per deployment: DEPLOYMENT_COLUMNS
    reconciliation.json             the study file against the data, both ways
    _MANIFEST                       measured columns, counts, parameters, provenance

Stages
------
1. **Inventory** (:func:`._scan.inventory`) -- one listing of ``sourcedata/``,
   no file opened. States the byte volume before anything is read.
2. **Scan** (:func:`._scan.scan_code`) -- decode each pending code's files in a
   process pool and write its part. A part exists only for a code decoded to
   completion, so a killed run resumes at the code it died on. A part whose
   file list no longer matches the inventory is rescanned, not trusted.
3. **Cut** (:func:`._deployments.cut_deployments`) -- deployments from the
   data's own contiguity, at the caller's ``gap_hours``.
4. **Join** (:func:`._reconcile.reconcile`) -- the participants file onto the
   deployments, at the caller's ``join_tolerance_days``; the report is written
   beside the tables.
5. **Manifest** (:mod:`._manifest`) -- written last, from the parquet footers
   of what was actually written. Its presence is what "built" means.

The values themselves are **not** copied. ``start + rate + n`` is already the
compact form of a regularly sampled block; a per-sample timestamped table was
measured at several times the Avro. A values-only store remains an option if repeat
reads ever justify it, and would sit beside this index rather than replace it.

Two parameters have no default and are recorded in the manifest, because each
decides what a row *is*: ``gap_hours`` decides how many deployments exist and
``join_tolerance_days`` decides whose they are. Both are cohort decisions.

Examples
--------
>>> from riseup.preprocessing.datasets.eplus import materialize
>>> summary = materialize.materialize(          # doctest: +SKIP
...     "data/my_study", gap_hours=6, join_tolerance_days=7, workers=8
... )
>>> deployments = materialize.read_deployments("data/my_study")   # doctest: +SKIP
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import importlib.util
import json
import os
import signal

import pandas as pd
from tqdm.auto import tqdm

from riseup.preprocessing import schema
from riseup.preprocessing.datasets.layout import SOURCEDATA_DIR
from riseup.preprocessing.io import canonical
from riseup.preprocessing.io import paths, processes
from riseup.preprocessing.tables import participants as participants_table

from . import _manifest
from ._constants import AMBIGUOUS
from ._constants import CACHE_DIR
from ._constants import DEPLOYMENT_COLUMNS
from ._constants import DEPLOYMENT_DTYPES
from ._constants import DEPLOYMENTS_PATH
from ._constants import EVENT_STREAMS
from ._constants import EXTRA_DEPLOYMENT
from ._constants import MANIFEST_PATH
from ._constants import MATCHED
from ._constants import RECONCILIATION_PATH
from ._constants import RECONCILIATION_STATES
from ._constants import REGULAR_STREAMS
from ._constants import SEGMENT_COLUMNS
from ._constants import SEGMENT_DTYPES
from ._constants import SEGMENT_PARTS_DIR
from ._constants import SEGMENTS_PATH
from ._constants import STREAMS
from ._constants import UNKNOWN_CODE
from ._deployments import cut_deployments
from ._deployments import deployment_id
from ._deployments import file_spans
from ._manifest import LAYOUT_VERSION
from ._manifest import MANIFEST_VERSION
from ._manifest import Status
from ._manifest import classify
from ._manifest import index_command
from ._manifest import read_manifest
from ._manifest import index_rebuilt
from ._manifest import rebuilt_since
from ._reconcile import normalise_serial_suffix
from ._reconcile import reconcile
from ._scan import FILE_COLUMNS
from ._scan import Inventory
from ._scan import _scan_job
from ._scan import inventory
from ._scan import read_file_segments
from ._scan import scan_code
from ._scan import scan_files

__all__ = [
    "AMBIGUOUS",
    "CACHE_DIR",
    "DEPLOYMENT_COLUMNS",
    "DEPLOYMENT_DTYPES",
    "DEPLOYMENTS_PATH",
    "EVENT_STREAMS",
    "EXTRA_DEPLOYMENT",
    "FILE_COLUMNS",
    "Inventory",
    "LAYOUT_VERSION",
    "MANIFEST_PATH",
    "MANIFEST_VERSION",
    "MATCHED",
    "READER_MODULE",
    "RECONCILIATION_PATH",
    "RECONCILIATION_STATES",
    "REGULAR_STREAMS",
    "SEGMENT_COLUMNS",
    "SEGMENT_DTYPES",
    "SEGMENT_PARTS_DIR",
    "SEGMENTS_PATH",
    "SOURCEDATA_DIR",
    "STREAMS",
    "Status",
    "UNKNOWN_CODE",
    "classify",
    "clear",
    "cut_deployments",
    "deployment_id",
    "file_spans",
    "index_command",
    "inventory",
    "materialize",
    "normalise_serial_suffix",
    "participants_sha256",
    "part_path",
    "pending_codes",
    "read_deployments",
    "read_file_segments",
    "read_manifest",
    "read_reconciliation",
    "read_segments",
    "index_rebuilt",
    "rebuilt_since",
    "reader_missing",
    "reconcile",
    "scan_code",
    "scan_files",
    "status",
]


#: The library that decodes an EmbracePlus Avro file, installed by the ``eplus``
#: extra (``riseup[eplus]``) and imported only inside the two functions that open
#: a file (``_scan.read_file_segments`` and ``fetch.read_file``), so importing the
#: adapter costs nothing without it.
READER_MODULE: str = "fastavro"


def reader_missing() -> str | None:
    """Why the EmbracePlus files cannot be read in this Python, or ``None`` when they can.

    The two EmbracePlus commands ask this before anything is read, cleared or
    written, and refuse a run that would open a file as bad arguments (exit 2),
    as a missing NeuroKit2 is refused: without the library, the index would be
    left part-built and every participant would fail.

    Returns
    -------
    str or None
        The sentence a command prints, naming the extra to install; ``None``
        when :data:`READER_MODULE` is installed.
    """
    if importlib.util.find_spec(READER_MODULE) is not None:
        return None
    return (f"reading the EmbracePlus files needs {READER_MODULE}, which is not installed: install the eplus "
            'extra (pip install "riseup[eplus]")')


# --- addressing --------------------------------------------------------------


def part_path(root: paths.StorePath, code: str) -> paths.StorePath:
    """Where one code's part lives: ``cache/segments/parts/<code>.parquet``."""
    if not schema.ID_PATTERN.match(code):
        raise ValueError(f"code {code!r} is not path-safe ({schema.ID_PATTERN.pattern})")
    return paths.join(root, SEGMENT_PARTS_DIR, f"{code}.parquet")


def participants_sha256(root: paths.StorePath, *, filesystem=None) -> str:
    """Hex digest of the supplied participants file's bytes.

    Recorded on the manifest so an index built against an earlier cast of the
    study file reads as stale.
    """
    location = participants_table.find_participants_file(root, filesystem=filesystem)
    if filesystem is None:
        data = open(location, "rb").read()
    else:
        with filesystem.open_input_stream(str(paths.fs_path(location, filesystem))) as handle:
            data = handle.readall()
    return hashlib.sha256(data).hexdigest()


def status(
    root: paths.StorePath,
    *,
    gap_hours: float | None = None,
    join_tolerance_days: float | None = None,
    check_participants: bool = False,
    inv: Inventory | None = None,
    filesystem=None,
) -> tuple[Status, str]:
    """Classify the index under ``root``; see :func:`._manifest.classify`.

    ``check_participants=True`` also compares the manifest's participants hash
    with the file now on the root; ``inv`` (a listing already taken) also
    compares the manifest's file count with the root's, so an index built
    before the root changed reads as stale.
    """
    digest = participants_sha256(root, filesystem=filesystem) if check_participants else None
    return classify(
        root,
        gap_hours=gap_hours,
        join_tolerance_days=join_tolerance_days,
        participants_sha256=digest,
        n_files=None if inv is None else len(inv.files),
        filesystem=filesystem,
    )


def clear(root: paths.StorePath) -> bool:
    """Delete ``<root>/cache/`` entirely. Returns whether anything was there.

    The cache holds nothing but what :func:`materialize` writes, so clearing
    it is the deliberate act that precedes a rebuild. Local roots only.
    """
    cache = paths.join(root, CACHE_DIR)
    if not paths.is_dir(cache, None):
        return False
    paths.remove_tree(cache, None)
    return True


# --- readers -----------------------------------------------------------------


def read_segments(root: paths.StorePath, *, filesystem=None) -> pd.DataFrame:
    """The segment index, typed per ``SEGMENT_DTYPES``."""
    frame = pd.read_parquet(paths.fs_path(paths.join(root, SEGMENTS_PATH), filesystem), filesystem=filesystem)
    return frame.astype(SEGMENT_DTYPES)


def read_deployments(root: paths.StorePath, *, filesystem=None) -> pd.DataFrame:
    """The deployment table, typed per ``DEPLOYMENT_DTYPES``."""
    frame = pd.read_parquet(
        paths.fs_path(paths.join(root, DEPLOYMENTS_PATH), filesystem), filesystem=filesystem
    )
    return frame.astype(DEPLOYMENT_DTYPES)


def read_reconciliation(root: paths.StorePath, *, filesystem=None) -> dict:
    """The reconciliation report written beside the tables."""
    return json.loads(paths.read_text(paths.join(root, RECONCILIATION_PATH), filesystem))


# --- resumption --------------------------------------------------------------


def _part_covers(part: paths.StorePath, files: pd.DataFrame) -> bool:
    """Whether an existing part lists exactly the inventory's files for its code."""
    try:
        listed = pd.read_parquet(part, columns=["path"])["path"]
    except (OSError, ValueError):
        return False
    return set(listed.astype(str)) == set(files["path"].astype(str))


def pending_codes(root: paths.StorePath, inv: Inventory) -> list[str]:
    """Codes with no part, or whose part no longer matches the inventory.

    A stale part -- the root gained or lost files for that code since it was
    written -- is deleted here so the scan rewrites it, because a part is
    trusted on existence alone everywhere else.
    """
    pending: list[str] = []
    for code, files in inv.files.groupby("code", sort=True):
        part = part_path(root, str(code))
        if paths.exists(part, None):
            if _part_covers(part, files):
                continue
            os.remove(part)
        pending.append(str(code))
    return pending


# --- the verb ----------------------------------------------------------------


def _measured_columns(path: paths.StorePath) -> list[str]:
    import pyarrow.parquet as pq

    return list(pq.read_schema(path).names)


def _ignore_interrupt() -> None:
    """A decode worker's initializer: Ctrl-C is the main process's to act on, as in a store build.

    The main process ends the workers (``batch_run._end_pool``) and says one
    line; a worker that took the interrupt too would print a traceback of
    its own.
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def materialize(
    root: paths.StorePath,
    *,
    gap_hours: float,
    join_tolerance_days: float,
    workers: int | None = None,
    progress: bool = True,
    inv: Inventory | None = None,
) -> dict:
    """Build the segment index for a local EmbracePlus root. Resumable.

    Parameters
    ----------
    root : Path or str
        Dataset root holding ``sourcedata/`` and a supplied participants file.
    gap_hours : float
        Deployment cut threshold. Required: see :mod:`._deployments`.
    join_tolerance_days : float
        Visit-join tolerance. Required: see :mod:`._reconcile`.
    workers : int, optional
        Process-pool size for the decode. ``None`` uses ``io/processes.default_workers()``;
        ``1`` decodes inline (useful under a debugger).
    progress : bool, optional
        Show a progress bar over codes. Default ``True``.
    inv : Inventory, optional
        A listing already taken (a runner takes one to print the byte volume
        first); ``None`` lists now.

    Returns
    -------
    dict
        ``n_files``, ``n_bytes``, ``n_codes``, ``n_codes_scanned``,
        ``n_segments``, ``n_deployments``, ``report`` (the reconciliation
        dict) and ``manifest``.

    Raises
    ------
    FileNotFoundError
        No ``sourcedata/`` or no participants file.
    schema.SchemaError
        The participants file does not conform. Checked **before** the decode,
        so a bad study file costs seconds rather than the whole scan.

    Notes
    -----
    Local roots only: the workers open files by path. The readers above take a
    ``filesystem`` so an index copied to a bucket can still be read.
    """
    if inv is None:
        inv = inventory(root)

    # The study file is validated first: it is the cheapest input and the one
    # most likely to be wrong, and the join at the end depends on it.
    participants = participants_table.read_participants(root)
    participants_table.assert_participants(participants)
    digest = participants_sha256(root)

    paths.mkdir(paths.join(root, SEGMENT_PARTS_DIR), None)
    pending = pending_codes(root, inv)
    jobs = [
        (root, code, inv.files[inv.files["code"] == code].reset_index(drop=True), part_path(root, code))
        for code in pending
    ]
    n_workers = workers or processes.default_workers()
    bar = tqdm(total=len(jobs), desc="Scanning EmbracePlus codes", disable=not progress, leave=False)
    if n_workers <= 1 or len(jobs) <= 1:
        for job in jobs:
            _scan_job(job)
            bar.update(1)
    else:
        # The store builds' own ending: on a stop or an error the workers are ended at once, not waited for (the
        # pool would otherwise decode every code still queued before Ctrl-C could end the run).
        from riseup.preprocessing.io.batch_run import _end_pool

        pool = concurrent.futures.ProcessPoolExecutor(max_workers=n_workers, initializer=_ignore_interrupt)
        finished = False
        try:
            for _ in pool.map(_scan_job, jobs, chunksize=1):
                bar.update(1)
            finished = True
        finally:
            _end_pool(pool, finished=finished)
    bar.close()

    parts = [part_path(root, code) for code in inv.codes]
    if parts:
        segments = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    else:
        segments = pd.DataFrame({c: pd.Series(dtype=t) for c, t in SEGMENT_DTYPES.items()})
    segments = segments.astype(SEGMENT_DTYPES)
    order = {s: i for i, s in enumerate(STREAMS)}
    segments = (
        segments.assign(_o=segments["stream"].map(order))
        .sort_values(["path", "_o"], kind="stable")
        .drop(columns="_o")
        .reset_index(drop=True)
    )

    segments, deployments = cut_deployments(segments, gap_hours=gap_hours)
    deployments, report = reconcile(deployments, participants, tolerance_days=join_tolerance_days)
    report = {
        "gap_hours": float(gap_hours),
        **report,
        "n_files": int(len(inv.files)),
        "n_bytes": inv.n_bytes,
        "n_stray_files": len(inv.stray),
        "stray_files": inv.stray,
        "n_biomarker_only_dirs": len(inv.biomarker_only_dirs),
        "biomarker_only_dirs": inv.biomarker_only_dirs,
        "n_ignored_files": inv.n_ignored,
        "n_code_mismatches": int(
            (segments["enrollment_code"].fillna("") != segments["code"]).sum() // max(len(STREAMS), 1)
        ),
        "n_serial_mismatches": int(
            (segments["recorded_device_sn"].fillna("") != segments["device_sn"]).sum()
            // max(len(STREAMS), 1)
        ),
    }

    segments_path = paths.join(root, SEGMENTS_PATH)
    deployments_path = paths.join(root, DEPLOYMENTS_PATH)
    canonical.write_frame_atomic(segments[SEGMENT_COLUMNS], segments_path, "parquet")
    canonical.write_frame_atomic(deployments[DEPLOYMENT_COLUMNS], deployments_path, "parquet")
    paths.write_text(
        paths.join(root, RECONCILIATION_PATH), json.dumps(report, indent=2, sort_keys=True), None
    )
    manifest = _manifest.build_manifest(
        columns={
            "segments": _measured_columns(segments_path),
            "deployments": _measured_columns(deployments_path),
        },
        n_files=len(inv.files),
        n_segments=len(segments),
        n_deployments=len(deployments),
        gap_hours=gap_hours,
        join_tolerance_days=join_tolerance_days,
        participants_sha256=digest,
    )
    _manifest.write_manifest(root, manifest)
    # Parts are the resume mechanism, not a second copy of the index. Removed
    # only after the manifest is on disk, so a kill before it resumes cleanly.
    # `segments/` holds nothing but the parts, so it goes with them.
    paths.remove_tree(paths.parent(paths.join(root, SEGMENT_PARTS_DIR)), None)

    return {
        "n_files": int(len(inv.files)),
        "n_bytes": inv.n_bytes,
        "n_codes": len(inv.codes),
        "n_codes_scanned": len(pending),
        "n_segments": int(len(segments)),
        "n_deployments": int(len(deployments)),
        "report": report,
        "manifest": manifest,
    }
