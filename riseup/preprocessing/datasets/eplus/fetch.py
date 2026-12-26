"""Empatica EmbracePlus: pick a deployment's files from the index and decode them.

**All the I/O lives here** -- the counterpart to the pure ``adapt.py``.
Everything needing a filesystem is quarantined in this module, which is what
makes the entire scientific content of the adapter unit-testable with no data
present.

The index, never the listing
----------------------------
``fetch()`` reads ``cache/deployments.parquet`` and ``cache/segments.parquet``
(``materialize``'s output) and nothing else to decide *what* to read: the
cohort is every deployment whose ``reconciliation`` is ``matched``, the rest
are indexed and never adapted, and a deployment's file list is its rows of the
segment index. The root's date-major tree is never walked here. What is
decoded is the Avro itself, one file at a time, with ``fastavro`` imported
inside the function (the ``riseup[eplus]`` extra).

Identity comes from the index
-----------------------------
The canonical ``session_id`` is the **deployment id** the index cut from the
data's own contiguity (``ZZZ_000-000-20240101T0900``), and ``participant_id``
is the one the index joined onto that deployment from the study file. The
study's own ``session_id`` column is the visit code, which is not a deployment
and not a person; ``cache/deployments.parquet`` is the bridge between the two,
and the visit rides on every deployment dict as provenance. A deployment the
index could not attribute is never given a synthetic participant.

Two gates, both read off the index, neither decoding anything
-------------------------------------------------------------
``min_session_hours`` drops deployments shorter than the index's own measured
``duration_h`` -- the same reason the E4 runner gates on measured duration:
below the sleep detector's minimum day a deployment yields no night and the
staging step rejects its epochs. And ``min_block_s`` rides on every deployment
dict for ``adapt()`` to apply per block; it is **required with no default**
because it decides which samples exist.

A participant the participants file lists under a code whose two bands'
serial numbers end alike is refused (``ParticipantRefused``) before anything is
decoded: the index tells a code's bands apart by that suffix only, so which of
the code's sessions are theirs cannot be told (``sessions.serial_clashes``).
"""

from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from riseup.preprocessing.io import canonical
from riseup.preprocessing.provenance import ParticipantRefused
from riseup.preprocessing.tables import participants as participants_table

from . import materialize
from . import sessions
from .materialize._avro import imu_count_range as _imu_count_range
from .materialize._avro import imu_scale as _imu_scale
from .materialize._avro import version_string as _version_string
from .materialize._constants import IMU_STREAMS as _IMU_STREAMS

#: The streams this pass decodes. Everything the accelerometer, EDA and BVP
#: pipelines consume, plus temperature for the accelerometer pipeline's
#: calibration term, ``temp_avg`` and Kleckner's rule 3. ``steps`` is parked
#: (vendor-derived, double-counted at block boundaries), ``systolicPeaks`` has
#: no consumer yet, ``gyroscope`` is never populated and ``tags`` is empty --
#: any of them can still be named explicitly, since decoding is cheap and a
#: reader validating the time axis wants the peaks.
DEFAULT_STREAMS: tuple[str, ...] = ("accelerometer", "temperature", "eda", "bvp")

#: The streams each sensor pipeline decodes: temperature with the
#: accelerometer, for ``temp_avg``, and with skin conductance, for Kleckner's
#: rule 3. ``sensors_extraction.extract_epochs`` passes the union for the
#: sensors asked for as ``streams=``, so a run asking for fewer sensors
#: decodes fewer streams.
STREAMS_BY_SENSOR: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "accelerometer": ("accelerometer", "temperature"),
    "eda": ("eda", "temperature"),
    "bvp": ("bvp",),
})

#: Every stream an EmbracePlus Avro file carries.
KNOWN_STREAMS: tuple[str, ...] = materialize.STREAMS

#: The reconciliation state a deployment must carry to be adapted.
ADAPTABLE_STATE: str = materialize.MATCHED

#: Name of the deployment-reconciliation record ``riseup.run.eplus`` writes into
#: the store's QC directory: which deployments were adapted or refused, and the
#: ``min_block_s`` the run consumed blocks with. Defined with the pathway so a
#: reader of the store (the dashboard's Raw signal view) need not import a runner.
RECONCILIATION_NAME: str = "eplus_deployment_reconciliation.json"


# --- the index ---------------------------------------------------------------


def read_index(data_root) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The deployment table and the segment index, or a message saying to build them.

    Returns
    -------
    tuple of (pd.DataFrame, pd.DataFrame)
        ``(deployments, segments)`` as ``materialize.read_deployments`` and
        ``materialize.read_segments`` return them.

    Raises
    ------
    FileNotFoundError
        If the index has not been built under ``<data_root>/cache/``.
    """
    root = Path(data_root)
    manifest = root / materialize.MANIFEST_PATH
    if not manifest.is_file():
        raise FileNotFoundError(
            f"no segment index under {root / materialize.CACHE_DIR}: the EmbracePlus recordings are read through "
            f"the index, never the folder's listing. Build it first with {materialize.index_command()}"
        )
    return materialize.read_deployments(root), materialize.read_segments(root)


def usable_deployments(
    data_root, *, min_session_hours: float = 0.0, deployments: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Matched deployments at least ``min_session_hours`` long, in start order.

    Parameters
    ----------
    data_root : str or Path
        Dataset root.
    min_session_hours : float, optional
        Deployments whose index-measured ``duration_h`` is below this are
        excluded. ``0.0`` (default) keeps every matched deployment, including
        the one-file blips a device switched on briefly produces.
    deployments : pd.DataFrame, optional
        A pre-read deployment table; ``None`` reads it.

    Returns
    -------
    pd.DataFrame
        The kept rows of the deployment table, sorted by
        ``(participant_id, start_utc)``.
    """
    if deployments is None:
        deployments, _ = read_index(data_root)
    kept = deployments[deployments["reconciliation"] == ADAPTABLE_STATE]
    kept = kept[kept["duration_h"] >= float(min_session_hours)]
    return kept.sort_values(["participant_id", "start_utc"], kind="stable").reset_index(drop=True)


def deployment_report(
    data_root, *, min_session_hours: float = 0.0, deployments: pd.DataFrame | None = None
) -> dict:
    """What the index holds and what this run will adapt, both directions kept apart.

    Every state's count, bytes and hours are reported rather than netted into
    one "skipped" figure: an unmatched deployment is data that arrived without
    identity, a too-short one is data the pipeline cannot use, and they call
    for different fixes.

    Returns
    -------
    dict
        ``n_deployments``, ``per_state`` (``state -> {n_deployments, n_bytes,
        hours}``), ``too_short`` (matched deployment ids under the gate),
        ``usable`` (deployment ids), ``n_participants_usable``,
        ``participants_usable``, ``min_session_hours``.
    """
    if deployments is None:
        deployments, _ = read_index(data_root)
    per_state = {}
    for state in materialize.RECONCILIATION_STATES:
        sub = deployments[deployments["reconciliation"] == state]
        per_state[state] = {
            "n_deployments": int(len(sub)),
            "n_bytes": int(sub["n_bytes"].sum()),
            "hours": float(round(sub["duration_h"].sum(), 1)),
        }
    matched = deployments[deployments["reconciliation"] == ADAPTABLE_STATE]
    usable = usable_deployments(data_root, min_session_hours=min_session_hours, deployments=deployments)
    too_short = sorted(set(matched["deployment_id"]) - set(usable["deployment_id"]))
    participants = sorted(usable["participant_id"].dropna().astype(str).unique())
    return {
        "n_deployments": int(len(deployments)),
        "per_state": per_state,
        "too_short": too_short,
        "usable": sorted(usable["deployment_id"].astype(str)),
        "n_participants_usable": len(participants),
        "participants_usable": participants,
        "min_session_hours": float(min_session_hours),
    }


def list_subjects(
    data_root, *, min_session_hours: float = 0.0, deployments: pd.DataFrame | None = None
) -> list[str]:
    """Participant labels with at least one usable deployment, sorted.

    Returns **participant** labels, not codes or deployment ids, so
    ``subject_id`` and ``participant_id`` are the same string here as they are
    on the Axivity and E4 pathways, and ``sensors_extraction._read_subject`` needs no special
    case.
    """
    kept = usable_deployments(data_root, min_session_hours=min_session_hours, deployments=deployments)
    return sorted(kept["participant_id"].dropna().astype(str).unique())


def deployments_for(
    data_root,
    participant_id: str,
    *,
    min_session_hours: float = 0.0,
    deployments: pd.DataFrame | None = None,
) -> list[str]:
    """One participant's usable deployment ids, in start order."""
    kept = usable_deployments(data_root, min_session_hours=min_session_hours, deployments=deployments)
    mine = kept[kept["participant_id"].astype(str) == str(participant_id)]
    return [str(d) for d in mine["deployment_id"]]


def deployment_files(segments: pd.DataFrame, deployment_id: str) -> pd.DataFrame:
    """One row per file of a deployment, in recording order.

    Parameters
    ----------
    segments : pd.DataFrame
        The segment index (``materialize.read_segments``).
    deployment_id : str

    Returns
    -------
    pd.DataFrame
        ``path``, ``file_start_unix_s``, ``timezone_offset_s``, ``n_bytes``,
        ``device_sn``, ``code`` -- sorted by ``file_start_unix_s`` then
        ``path``.

    Raises
    ------
    ValueError
        If the index holds no row for the deployment.
    """
    rows = segments[segments["deployment_id"] == deployment_id]
    if rows.empty:
        raise ValueError(f"session {deployment_id!r} has no rows in the segment index")
    files = rows.drop_duplicates("path")[
        ["path", "file_start_unix_s", "timezone_offset_s", "n_bytes", "device_sn", "code"]
    ]
    return files.sort_values(["file_start_unix_s", "path"], kind="stable").reset_index(drop=True)


# --- decoding ----------------------------------------------------------------


def read_file(path, *, streams: tuple[str, ...] = DEFAULT_STREAMS) -> dict:
    """Decode one Avro file's header and the requested streams' blocks.

    Parameters
    ----------
    path : str or Path
        The file.
    streams : tuple of str, optional
        Which of :data:`KNOWN_STREAMS` to return. Default
        :data:`DEFAULT_STREAMS`.

    Returns
    -------
    dict
        ``timezone_offset_s``, ``device_sn``, ``device_model``, ``fw_version``,
        ``enrollment_code``, ``imu_params`` (the accelerometer's, or ``None``)
        and ``streams``: for a regular stream ``{"timestamp_start_us",
        "sampling_frequency_hz", "n_samples", "values", "scale_per_count",
        "count_range"}`` (``values`` is ``(n, 3)`` int counts for the
        accelerometer, ``(n,)`` otherwise; ``scale_per_count`` and
        ``count_range``, ``[digitalMin, digitalMax]``, are set on the IMU
        streams only); for an
        event stream ``{"events_us", "n_samples"}``, absolute microseconds.

    Raises
    ------
    ValueError
        On an unknown stream name, or a file holding other than one record.
    """
    unknown = [s for s in streams if s not in KNOWN_STREAMS]
    if unknown:
        raise ValueError(f"unknown EmbracePlus stream(s) {unknown}; known: {KNOWN_STREAMS}")
    import fastavro  # lazy: riseup[eplus] extra

    with open(path, "rb") as handle:
        records = list(fastavro.reader(handle))
    if len(records) != 1:
        raise ValueError(f"{path}: expected exactly one Avro record, found {len(records)}")
    record = records[0]
    raw = record.get("rawData") or {}
    out_streams: dict[str, dict] = {}
    imu_params = None
    for stream in streams:
        block = raw.get(stream) or {}
        if stream in materialize.REGULAR_STREAMS:
            if stream in _IMU_STREAMS:
                values = np.column_stack(
                    [np.asarray(block.get(axis, []), dtype="int64") for axis in ("x", "y", "z")]
                ) if block.get("x") else np.zeros((0, 3), dtype="int64")
                imu = block.get("imuParams") or {}
                scale = _imu_scale(imu)
                count_range = _imu_count_range(imu)
                if stream == "accelerometer":
                    imu_params = dict(imu) if imu else None
            else:
                values = np.asarray(block.get("values", []), dtype="float64")
                scale = None
                count_range = None
            start = block.get("timestampStart")
            rate = block.get("samplingFrequency")
            out_streams[stream] = {
                "timestamp_start_us": None if start is None else int(start),
                "sampling_frequency_hz": None if rate is None else float(rate),
                "n_samples": int(len(values)),
                "values": values,
                "scale_per_count": scale,
                "count_range": count_range,
            }
        else:
            field, divisor = materialize.EVENT_STREAMS[stream]
            events = np.asarray(block.get(field) or [], dtype="int64") // divisor
            out_streams[stream] = {"events_us": events, "n_samples": int(events.size)}
    return {
        "timezone_offset_s": int(record.get("timezone", 0)),
        "device_sn": record.get("deviceSn"),
        "device_model": record.get("deviceModel"),
        "fw_version": _version_string(record.get("fwVersion")),
        "enrollment_code": (record.get("enrollment") or {}).get("participantID"),
        "imu_params": imu_params,
        "streams": out_streams,
    }


def fetch_deployment(
    data_root,
    deployment: dict,
    *,
    segments: pd.DataFrame,
    min_block_s: float,
    streams: tuple[str, ...] = DEFAULT_STREAMS,
    dataset_acronym: str | None = None,
) -> dict:
    """Decode every file of one deployment, in recording order.

    Parameters
    ----------
    data_root : str or Path
        Dataset root; the index's paths are relative to it.
    deployment : dict
        One row of the deployment table, as a dict.
    segments : pd.DataFrame
        The segment index.
    min_block_s : float
        The block length floor ``adapt()`` applies. Stamped on the dict.
    streams : tuple of str, optional
        Which streams to decode.
    dataset_acronym : str, optional
        Rides on the result so ``adapt()`` never goes to disk for it.

    Returns
    -------
    dict
        ``{"deployment": dict, "files": [dict, ...], "session_id": str,
        "participant_id": str, "dataset_acronym": str | None, "min_block_s":
        float}`` -- the shape ``adapt.adapt_session`` consumes. Each ``files``
        entry is :func:`read_file`'s dict plus ``path``.
    """
    root = Path(data_root)
    deployment_id = str(deployment["deployment_id"])
    files = []
    for row in deployment_files(segments, deployment_id).to_dict("records"):
        decoded = read_file(root / str(row["path"]), streams=streams)
        decoded["path"] = str(row["path"])
        files.append(decoded)
    participant = deployment.get("participant_id")
    return {
        "deployment": dict(deployment),
        "files": files,
        "session_id": deployment_id,
        "participant_id": None if pd.isna(participant) else str(participant),
        "dataset_acronym": dataset_acronym,
        "min_block_s": float(min_block_s),
    }


def files_covering(
    segments: pd.DataFrame,
    deployment_id: str,
    *,
    start_us: int,
    end_us: int,
    clock: str,
    streams: tuple[str, ...] = DEFAULT_STREAMS,
) -> pd.DataFrame:
    """The deployment's files holding samples in ``[start_us, end_us]``, in recording order.

    The segment index carries every file's first and last sample time per
    stream, so a window is answered from the index and only the files it names
    are decoded: on a long deployment of hundreds of files, one hour of
    accelerometer is a few files and a few MiB.

    Parameters
    ----------
    segments : pd.DataFrame
        The segment index (``materialize.read_segments``).
    deployment_id : str
    start_us, end_us : int
        The window, in microseconds since the epoch (the index's own unit).
    clock : {"utc", "local"}
        The clock the window is on. The index is UTC; ``adapt`` places every
        file on the device's local clock by **that file's own**
        ``timezone_offset_s``, and a deployment can see more than one (one
        spanning a daylight-saving change does). So a local window is matched
        against each file's extent shifted by its own offset -- no single
        offset converts a deployment. Required: the two differ by hours and a
        wrong guess selects the wrong files without failing.
    streams : tuple of str, optional
        Only files carrying one of these streams are returned.

    Returns
    -------
    pd.DataFrame
        As :func:`deployment_files`, restricted to the window.
    """
    if clock not in ("utc", "local"):
        raise ValueError(f"clock must be 'utc' or 'local', got {clock!r}")
    rows = segments[
        (segments["deployment_id"] == deployment_id)
        & segments["stream"].isin(list(streams))
        & segments["first_us"].notna()
        & segments["last_us"].notna()
    ]
    shift_us = rows["timezone_offset_s"].astype("int64") * 1_000_000 if clock == "local" else 0
    rows = rows[
        (rows["last_us"] + shift_us >= start_us) & (rows["first_us"] + shift_us <= end_us)
    ]
    files = rows.drop_duplicates("path")[
        ["path", "file_start_unix_s", "timezone_offset_s", "n_bytes", "device_sn", "code"]
    ]
    return files.sort_values(["file_start_unix_s", "path"], kind="stable").reset_index(drop=True)


def fetch_window(
    data_root,
    deployment: dict,
    *,
    segments: pd.DataFrame,
    start_us: int,
    end_us: int,
    clock: str,
    min_block_s: float,
    streams: tuple[str, ...] = DEFAULT_STREAMS,
    dataset_acronym: str | None = None,
) -> dict:
    """Decode only the files of one deployment covering a window.

    :func:`fetch_deployment`'s shape, so ``adapt.adapt_session`` consumes it
    unchanged -- and a raw view of an hour decodes three files rather than
    several hundred. The blocks outside the window stay in the files: what
    ``adapt`` receives is the whole of every file that overlaps it.

    Parameters
    ----------
    data_root : str or Path
    deployment : dict
        One row of the deployment table, as a dict.
    segments : pd.DataFrame
        The segment index.
    start_us, end_us : int
        The window, in microseconds since the epoch.
    clock : {"utc", "local"}
        The clock the window is on (:func:`files_covering`).
    min_block_s : float
        As :func:`fetch_deployment`.
    streams, dataset_acronym
        As :func:`fetch_deployment`.
    """
    root = Path(data_root)
    deployment_id = str(deployment["deployment_id"])
    files = []
    covering = files_covering(segments, deployment_id, start_us=start_us, end_us=end_us,
                              clock=clock, streams=streams)
    for row in covering.to_dict("records"):
        decoded = read_file(root / str(row["path"]), streams=streams)
        decoded["path"] = str(row["path"])
        files.append(decoded)
    participant = deployment.get("participant_id")
    return {
        "deployment": dict(deployment),
        "files": files,
        "session_id": deployment_id,
        "participant_id": None if pd.isna(participant) else str(participant),
        "dataset_acronym": dataset_acronym,
        "min_block_s": float(min_block_s),
    }


def fetch_subject(
    data_root,
    subject_id: str,
    *,
    min_block_s: float,
    streams: tuple[str, ...] = DEFAULT_STREAMS,
    min_session_hours: float = 0.0,
    deployments: pd.DataFrame | None = None,
    segments: pd.DataFrame | None = None,
    participants: pd.DataFrame | None = None,
    progress: bool = True,
) -> list[dict]:
    """Decode every usable deployment of one participant.

    The signature ``sensors_extraction._read_subject`` calls, so ``subject_id``
    is positional and everything else is keyword.

    Parameters
    ----------
    data_root : str or Path
        Dataset root.
    subject_id : str
        A **participant** label, as :func:`list_subjects` returns.
    min_block_s : float
        Block length floor, forwarded on every deployment dict for ``adapt()``.
        Required: it decides which samples exist and has no neutral value
        (a minute is far longer than any shutdown flush block).
    streams : tuple of str, optional
        Which streams to decode. Default :data:`DEFAULT_STREAMS`.
    min_session_hours : float, optional
        See :func:`usable_deployments`.
    deployments, segments : pd.DataFrame, optional
        The index tables, pre-read. **Pass both when processing more than one
        participant** -- the segment index is large, and re-reading it per
        participant is pure overhead.
    participants : pd.DataFrame, optional
        The participants file, pre-read (``tables/participants.read_participants``);
        ``None`` reads it. Its codes say which bands' serial numbers are
        compared (``sessions.serial_clashes``).
    progress : bool, optional
        Show a progress bar over deployments. Default ``True``.

    Returns
    -------
    list of dict
        One entry per deployment, as :func:`fetch_deployment` returns.

    Raises
    ------
    riseup.preprocessing.provenance.ParticipantRefused
        If the participants file lists the participant under a code whose
        bands' serial numbers end alike (``sessions.refusals_for_serial_clashes``),
        so that which of the code's sessions are theirs cannot be told; or if
        two of their usable deployments overlap in time
        (``sessions.refusals_for_overlaps``: one device per person at a time,
        the message naming the two). Before anything is decoded.
    ValueError
        If the participant has no usable deployment, before anything is
        decoded.
    """
    if deployments is None or segments is None:
        read_deployments, read_segments = read_index(data_root)
        deployments = read_deployments if deployments is None else deployments
        segments = read_segments if segments is None else segments
    # Whose each band's sessions are cannot be told under a code whose bands' serials end alike: a participant listed
    # under one is refused whole, which a build records and leaves out, before anything is decoded.
    if participants is None:
        participants = participants_table.read_participants(data_root)
    refused = sessions.refusals_for_serial_clashes(participants, deployments)
    if str(subject_id) in refused:
        raise ParticipantRefused(refused[str(subject_id)])
    kept = usable_deployments(data_root, min_session_hours=min_session_hours, deployments=deployments)
    mine = kept[kept["participant_id"].astype(str) == str(subject_id)]
    if mine.empty:
        raise ValueError(
            f"{subject_id}: no usable session (min_session_hours={min_session_hours}); "
            "only sessions the index reconciled as 'matched' are adapted"
        )
    # One device per person at a time, before anything is decoded: two recordings of one person that overlap refuse
    # that participant, which a build records and leaves out.
    overlapping = sessions.refusals_for_overlaps(
        deployments, mine[["participant_id", "deployment_id"]].rename(columns={"deployment_id": "session_id"}))
    if str(subject_id) in overlapping:
        raise ParticipantRefused(overlapping[str(subject_id)])
    acronym = canonical.dataset_acronym(data_root)
    fetched = []
    for row in tqdm(
        mine.to_dict("records"), desc=f"Reading {subject_id}", disable=not progress, leave=False
    ):
        fetched.append(
            fetch_deployment(
                data_root,
                row,
                segments=segments,
                min_block_s=min_block_s,
                streams=streams,
                dataset_acronym=acronym,
            )
        )
    return fetched


__all__ = [
    "ADAPTABLE_STATE",
    "DEFAULT_STREAMS",
    "KNOWN_STREAMS",
    "STREAMS_BY_SENSOR",
    "deployment_files",
    "deployment_report",
    "deployments_for",
    "fetch_deployment",
    "fetch_subject",
    "list_subjects",
    "read_file",
    "read_index",
    "usable_deployments",
]
