"""In-test fixture generator for the EmbracePlus adapter.

The package makes a ``synthetic.py`` mandatory per adapter, and EmbracePlus is
the second stated exception after E4, for the same reason: it is developed
against real recordings, so a package module would exist only to be imported by tests. The
properties the rule protects are kept here -- the index is tested with
``data/EP/`` unreachable, and every fixture is seeded and reproducible.

**The generator writes files the way the device writes them**: real Avro,
under the vendor's own writer schema (:data:`AVRO_SCHEMA`, copied from a real
file's ``avro.schema`` metadata with the ``doc`` strings dropped), laid out
date-major exactly as ``sourcedata/1/1/participant_data/<date>/<code>-<sn>/
raw_data/v6/1-1-<code>_<unix>.avro``. A fixture that passes here is a fixture
the real decoder would accept; a generator emitting the *parsed* shape would
exercise a path the real data never takes.

Writing Avro needs ``fastavro`` (the ``riseup[eplus]`` extra); tests that write
files ``pytest.importorskip`` it.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_ACRONYM = "study_eplus"
DEFAULT_DEVICE_SN = "X00001"
DEFAULT_TZ_OFFSET_S = 3600
#: Seconds of signal per file. Real files hold ~1800 s; a minute keeps the
#: fixture fast while every rate still yields a multi-sample block.
DEFAULT_BLOCK_S = 60

_VERSION = {"type": "record", "name": "Version", "fields": [
    {"name": "major", "type": "int"}, {"name": "minor", "type": "int"}, {"name": "patch", "type": "int"}]}
_IMU = {"type": "record", "name": "InertialMeasurement", "fields": [
    {"name": "timestampStart", "type": "long"},
    {"name": "samplingFrequency", "type": "float"},
    {"name": "imuParams", "type": {"type": "record", "name": "ImuParams", "fields": [
        {"name": "physicalMin", "type": "int"}, {"name": "physicalMax", "type": "int"},
        {"name": "digitalMin", "type": "int"}, {"name": "digitalMax", "type": "int"}]}},
    {"name": "x", "type": {"type": "array", "items": "int"}},
    {"name": "y", "type": {"type": "array", "items": "int"}},
    {"name": "z", "type": {"type": "array", "items": "int"}}]}


def _sampled(name: str, item: str) -> dict:
    return {"type": "record", "name": name, "fields": [
        {"name": "timestampStart", "type": "long"},
        {"name": "samplingFrequency", "type": "float"},
        {"name": "values", "type": {"type": "array", "items": item}}]}


#: The vendor's ``empatica.format.avro.Session`` writer schema, v6.3, docs removed.
AVRO_SCHEMA: dict = {
    "type": "record", "name": "empatica.format.avro.Session", "version": "6.3", "fields": [
        {"name": "schemaVersion", "type": _VERSION},
        {"name": "fwVersion", "type": "empatica.format.avro.Version"},
        {"name": "hwVersion", "type": "empatica.format.avro.Version"},
        {"name": "algoVersion", "type": "empatica.format.avro.Version"},
        {"name": "timezone", "type": "int", "default": 0},
        {"name": "enrollment", "type": {"type": "record", "name": "Enrollment", "fields": [
            {"name": "participantID", "type": "string"}, {"name": "siteID", "type": "string"},
            {"name": "studyID", "type": "string"}, {"name": "organizationID", "type": "string"}]}},
        {"name": "deviceSn", "type": "string", "default": ""},
        {"name": "deviceModel", "type": {"type": "enum", "name": "DeviceModel", "symbols": ["EMBRACEPLUS"],
                                          "default": "EMBRACEPLUS"}},
        {"name": "rawData", "type": {"type": "record", "name": "RawData", "fields": [
            {"name": "accelerometer", "type": _IMU},
            {"name": "gyroscope", "type": "empatica.format.avro.InertialMeasurement"},
            {"name": "eda", "type": _sampled("Eda", "float")},
            {"name": "temperature", "type": _sampled("Temperature", "float")},
            {"name": "tags", "type": {"type": "record", "name": "Tags", "fields": [
                {"name": "tagsTimeMicros", "type": {"type": "array", "items": "long"}}]}},
            {"name": "bvp", "type": _sampled("Bvp", "float")},
            {"name": "systolicPeaks", "type": {"type": "record", "name": "SystolicPeaks", "fields": [
                {"name": "peaksTimeNanos", "type": {"type": "array", "items": "long"}}]}},
            {"name": "steps", "type": _sampled("Steps", "int"), "default": {}}]}}]}


def _eda_values(rng, n: int, rate: float) -> list[float]:
    t = np.arange(max(n, 1)) / max(rate, 1e-9)
    base = 0.8 + 0.3 * np.sin(2 * np.pi * t / 20.0)
    return np.round(np.clip(base + rng.normal(0, 0.005, max(n, 1)), 0.06, 59.0), 6)[:n].tolist()


def _bvp_values(rng, n: int, rate: float, heart_rate: float = 70.0) -> list[float]:
    t = np.arange(max(n, 1)) / max(rate, 1e-9)
    wave = np.sin(2 * np.pi * (heart_rate / 60.0) * t)
    return np.round(50.0 * wave + rng.normal(0, 0.5, max(n, 1)), 4)[:n].tolist()


def make_record(
    *,
    code: str,
    device_sn: str = DEFAULT_DEVICE_SN,
    t0_us: int,
    block_s: float = DEFAULT_BLOCK_S,
    tz_offset_s: int = DEFAULT_TZ_OFFSET_S,
    acc_hz: float = 63.99998,
    eda_hz: float = 3.99999,
    temp_hz: float = 0.99999,
    bvp_hz: float = 64.0,
    steps_hz: float = 0.2,
    n_peaks: int = 5,
    n_tags: int = 0,
    stream_offsets_us: dict[str, int] | None = None,
    empty_streams: tuple[str, ...] = (),
    n_override: dict[str, int] | None = None,
    seed: int = 0,
) -> dict:
    """One ``Session`` record in exactly the shape the device writes.

    Each regular stream gets its own ``timestampStart`` (``t0_us`` plus the
    per-stream offset, default a few hundred ms apart as the device writes them),
    its own rate and ``round(block_s * rate)`` samples. ``empty_streams``
    names streams written with zero samples, the way ``gyroscope`` always is;
    ``n_override`` fixes a stream's sample count regardless of ``block_s`` and
    its rate -- the device's shutdown flush block is a few seconds of samples
    at a rate of 0 Hz, and that is how a fixture reproduces it.
    """
    rng = np.random.default_rng(seed)
    offsets = {"accelerometer": 0, "eda": -376_000, "temperature": 497_000, "bvp": 93_000, "steps": 5_093_000}
    offsets.update(stream_offsets_us or {})
    n_override = n_override or {}

    def n_of(rate: float, stream: str) -> int:
        if stream in n_override:
            return int(n_override[stream])
        return 0 if stream in empty_streams else int(round(block_s * rate))

    n_acc = n_of(acc_hz, "accelerometer")
    acc = {
        "timestampStart": t0_us + offsets["accelerometer"],
        "samplingFrequency": acc_hz,
        "imuParams": {"physicalMin": -16, "physicalMax": 16, "digitalMin": -32768, "digitalMax": 32768},
        "x": rng.integers(-300, 300, n_acc).tolist(),
        "y": rng.integers(-300, 300, n_acc).tolist(),
        "z": (2048 + rng.integers(-30, 30, n_acc)).tolist(),
    }
    gyro = {
        "timestampStart": 0,
        "samplingFrequency": 0.0,
        "imuParams": {"physicalMin": 0, "physicalMax": 0, "digitalMin": 0, "digitalMax": 0},
        "x": [], "y": [], "z": [],
    }
    n_peaks = 0 if "systolicPeaks" in empty_streams else n_peaks
    peaks = sorted((t0_us + int(v)) * 1000 for v in rng.integers(0, int(block_s * 1e6), n_peaks))
    tags = sorted(t0_us + int(v) for v in rng.integers(0, int(block_s * 1e6), n_tags))
    return {
        "schemaVersion": {"major": 6, "minor": 3, "patch": 4},
        "fwVersion": {"major": 4, "minor": 24, "patch": 3},
        "hwVersion": {"major": 6, "minor": 0, "patch": 2},
        "algoVersion": {"major": 9, "minor": 0, "patch": 2},
        "timezone": tz_offset_s,
        "enrollment": {"participantID": code, "siteID": "1", "studyID": "1", "organizationID": "142"},
        "deviceSn": device_sn,
        "deviceModel": "EMBRACEPLUS",
        "rawData": {
            "accelerometer": acc,
            "gyroscope": gyro,
            # Slow drift with a few responses, inside Kleckner's range and under
            # the slew rule, so a fixture deployment is VALID EDA by default (a
            # test wanting invalid signal makes it so explicitly); a 70 bpm
            # pulse wave so beat detection finds beats -- both as the E4
            # fixture does, and for the same reason.
            "eda": {"timestampStart": t0_us + offsets["eda"], "samplingFrequency": eda_hz,
                    "values": _eda_values(rng, n_of(eda_hz, "eda"), eda_hz)},
            "temperature": {"timestampStart": t0_us + offsets["temperature"], "samplingFrequency": temp_hz,
                            "values": rng.uniform(30.0, 35.0, n_of(temp_hz, "temperature")).tolist()},
            "tags": {"tagsTimeMicros": tags},
            "bvp": {"timestampStart": t0_us + offsets["bvp"], "samplingFrequency": bvp_hz,
                    "values": _bvp_values(rng, n_of(bvp_hz, "bvp"), bvp_hz)},
            "systolicPeaks": {"peaksTimeNanos": peaks},
            "steps": {"timestampStart": t0_us + offsets["steps"], "samplingFrequency": steps_hz,
                      "values": rng.integers(0, 12, n_of(steps_hz, "steps")).tolist()},
        },
    }


def write_avro_file(path: Path, record: dict) -> Path:
    """Write one record as a deflate-compressed Avro file under :data:`AVRO_SCHEMA`."""
    import fastavro  # riseup[eplus] extra; tests importorskip it

    schema = fastavro.parse_schema(json.loads(json.dumps(AVRO_SCHEMA)))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handle:
        fastavro.writer(handle, schema, [record], codec="deflate")
    return path


def file_path(root: Path, *, code: str, device_sn: str, t0_us: int) -> Path:
    """Where the device's app would put this file under ``root``."""
    start = dt.datetime.fromtimestamp(t0_us // 1_000_000, tz=dt.timezone.utc)
    return (
        root / "sourcedata" / "1" / "1" / "participant_data" / start.strftime("%Y-%m-%d")
        / f"{code}-{device_sn}" / "raw_data" / "v6" / f"1-1-{code}_{t0_us // 1_000_000}.avro"
    )


def write_deployment(
    root: Path,
    *,
    code: str,
    device_sn: str = DEFAULT_DEVICE_SN,
    start_utc: str,
    n_files: int,
    block_s: float = DEFAULT_BLOCK_S,
    tz_offset_s: int = DEFAULT_TZ_OFFSET_S,
    seed: int = 0,
    **record_kwargs,
) -> list[Path]:
    """Write ``n_files`` back-to-back blocks from one device starting at ``start_utc``.

    Consecutive files tile exactly (the next file starts where this one's
    accelerometer block ends), so a deployment of ``n_files`` spans
    ``n_files * block_s`` seconds with no internal gap.
    """
    t0 = int(pd.Timestamp(start_utc, tz="UTC").timestamp() * 1_000_000)
    written: list[Path] = []
    for i in range(n_files):
        t_i = t0 + int(i * block_s * 1_000_000)
        record = make_record(
            code=code, device_sn=device_sn, t0_us=t_i, block_s=block_s,
            tz_offset_s=tz_offset_s, seed=seed + i, **record_kwargs,
        )
        written.append(write_avro_file(file_path(root, code=code, device_sn=device_sn, t0_us=t_i), record))
    return written


def write_participants(root: Path, rows: list[dict]) -> Path:
    """``participants.parquet`` with string ids and the visit columns the join reads.

    Each row: ``participant_id``, ``session_id`` (the code), ``device_sn``
    (suffix or full serial, as the study writes it), ``timestamp`` (anything
    ``pd.Timestamp`` reads; the visit's datetime) -- the four columns the
    pathway requires -- plus one clinical column the adapter never reads. Rows
    are sorted by participant and timestamp, as the gate requires.
    """
    frame = pd.DataFrame(
        [
            {
                "participant_id": r["participant_id"],
                "timestamp": pd.Timestamp(r["timestamp"]),
                "device_sn": r.get("device_sn", DEFAULT_DEVICE_SN[-3:]),
                "session_id": r["session_id"],
                "clinical_score": 3,
            }
            for r in rows
        ]
    )
    for column in ("participant_id", "session_id"):
        frame[column] = frame[column].astype("string")
    frame["timestamp"] = frame["timestamp"].astype("datetime64[ns]")
    frame = frame.sort_values(["participant_id", "timestamp"], kind="stable").reset_index(drop=True)
    target = root / "participants.parquet"
    frame.to_parquet(target, index=False)
    return target


def write_root(
    root: Path,
    *,
    deployments: list[dict] | None = None,
    participants: list[dict] | None = None,
    acronym: str = DEFAULT_ACRONYM,
    regime: str | None = "episodic",
) -> Path:
    """A complete EmbracePlus-format root: description, participants, date-major Avro.

    ``deployments`` entries are :func:`write_deployment` keyword sets;
    ``participants`` entries are :func:`write_participants` rows. Defaults
    give two deployments of one code on one device a day apart, matched by
    one visit row each.
    """
    root.mkdir(parents=True, exist_ok=True)
    description = {"Name": "EmbracePlus fixture", "Acronym": acronym, "RISEUPVersion": "0.1.0",
                   "License": "CC-BY-4.0", "TabularFileFormat": "parquet"}
    if regime is not None:
        description["DeploymentRegime"] = regime
    (root / "dataset_description.json").write_text(json.dumps(description, indent=2), encoding="utf-8", newline="\n")

    if deployments is None:
        deployments = [
            {"code": "ZZZ_101", "start_utc": "2024-01-23 10:00:00", "n_files": 3, "seed": 1},
            {"code": "ZZZ_101", "start_utc": "2024-01-25 09:00:00", "n_files": 2, "seed": 11},
        ]
    if participants is None:
        participants = [
            {"participant_id": "0000-ZZZ_001", "session_id": "ZZZ_101", "timestamp": "2024-01-23 11:00"},
            {"participant_id": "0000-ZZZ_001", "session_id": "ZZZ_101", "timestamp": "2024-01-25 09:30"},
        ]
    (root / "sourcedata" / "1" / "1" / "participant_data").mkdir(parents=True, exist_ok=True)
    for spec in deployments:
        write_deployment(root, **spec)
    write_participants(root, participants)
    return root


# --- the fetched shape, in memory -------------------------------------------
#
# ``adapt()`` is tested with no file at all, on dicts in exactly the shape
# ``fetch.fetch_deployment`` returns. They are derived from the SAME records
# :func:`make_record` writes to Avro, through a converter that mirrors
# ``fetch.read_file`` field for field, so an in-memory fixture cannot drift from
# what the decoder would have produced from the same file.

DEFAULT_DEPLOYMENT_ID = "ZZZ_101-001-20240123T1000"
DEFAULT_PARTICIPANT_ID = "0000-ZZZ_001"
DEFAULT_START_UTC = "2024-01-23 10:00:00"
DEFAULT_MIN_BLOCK_S = 60.0

_FETCHED_STREAMS = ("accelerometer", "temperature", "eda", "bvp")


def record_to_file(record: dict, *, path: str, streams: tuple[str, ...] = _FETCHED_STREAMS) -> dict:
    """One ``fetch.read_file`` dict from a ``make_record`` record."""
    raw = record["rawData"]
    out: dict[str, dict] = {}
    imu_params = None
    for stream in streams:
        block = raw[stream]
        if stream in ("accelerometer", "gyroscope"):
            values = (
                np.column_stack([np.asarray(block[a], dtype="int64") for a in ("x", "y", "z")])
                if block["x"] else np.zeros((0, 3), dtype="int64")
            )
            imu = block["imuParams"]
            scale = imu["physicalMax"] / imu["digitalMax"] if imu["digitalMax"] else None
            count_range = [int(imu["digitalMin"]), int(imu["digitalMax"])]
            if stream == "accelerometer":
                imu_params = dict(imu)
        elif stream in ("tags", "systolicPeaks"):
            field, divisor = (("tagsTimeMicros", 1) if stream == "tags" else ("peaksTimeNanos", 1000))
            events = np.asarray(block[field], dtype="int64") // divisor
            out[stream] = {"events_us": events, "n_samples": int(events.size)}
            continue
        else:
            values = np.asarray(block["values"], dtype="float64")
            scale = None
            count_range = None
        out[stream] = {
            "timestamp_start_us": int(block["timestampStart"]),
            "sampling_frequency_hz": float(block["samplingFrequency"]),
            "n_samples": int(len(values)),
            "values": values,
            "scale_per_count": scale,
            "count_range": count_range,
        }
    return {
        "path": path,
        "timezone_offset_s": int(record["timezone"]),
        "device_sn": record["deviceSn"],
        "device_model": record["deviceModel"],
        "fw_version": "4.24.3",
        "enrollment_code": record["enrollment"]["participantID"],
        "imu_params": imu_params,
        "streams": out,
    }


def make_session_dict(
    *,
    deployment_id: str = DEFAULT_DEPLOYMENT_ID,
    participant_id: str | None = DEFAULT_PARTICIPANT_ID,
    code: str = "ZZZ_101",
    device_sn: str = DEFAULT_DEVICE_SN,
    start_utc: str = DEFAULT_START_UTC,
    n_files: int = 2,
    block_s: float = DEFAULT_BLOCK_S,
    tz_offsets_s: list[int] | None = None,
    file_gap_s: float = 0.0,
    min_block_s: float | None = DEFAULT_MIN_BLOCK_S,
    dataset_acronym: str | None = DEFAULT_ACRONYM,
    reconciliation: str = "matched",
    streams: tuple[str, ...] = _FETCHED_STREAMS,
    file_kwargs: list[dict] | None = None,
    seed: int = 0,
) -> dict:
    """One deployment in exactly the shape ``fetch.fetch_deployment`` returns.

    ``n_files`` back-to-back blocks of ``block_s`` seconds (``file_gap_s``
    shifts each file's start past the previous block's end: negative for an
    overlap, positive for a hole). ``tz_offsets_s`` gives each file its own UTC
    offset (default 3600 on every file); ``file_kwargs`` gives each file extra
    :func:`make_record` keywords (``n_override``, rates, ``empty_streams``).
    ``min_block_s=None`` leaves the key off the dict.
    """
    t0 = int(pd.Timestamp(start_utc, tz="UTC").timestamp() * 1_000_000)
    offsets = tz_offsets_s or [DEFAULT_TZ_OFFSET_S] * n_files
    extras = file_kwargs or [{}] * n_files
    files = []
    for i in range(n_files):
        t_i = t0 + int(i * (block_s + file_gap_s) * 1_000_000)
        record = make_record(
            code=code, device_sn=device_sn, t0_us=t_i, block_s=block_s,
            tz_offset_s=offsets[i], seed=seed + i, **extras[i],
        )
        path = str(file_path(Path("."), code=code, device_sn=device_sn, t0_us=t_i))
        files.append(record_to_file(record, path=path, streams=streams))
    session = {
        "deployment": {
            "deployment_id": deployment_id,
            "code": code,
            "device_sn": device_sn,
            "device_sn_suffix": device_sn[-3:],
            "participant_id": participant_id if participant_id is not None else pd.NA,
            "reconciliation": reconciliation,
        },
        "files": files,
        "session_id": deployment_id,
        "participant_id": participant_id,
        "dataset_acronym": dataset_acronym,
    }
    if min_block_s is not None:
        session["min_block_s"] = float(min_block_s)
    return session
