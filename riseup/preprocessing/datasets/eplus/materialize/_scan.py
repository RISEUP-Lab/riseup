"""The I/O half of the index: list the root, decode one file, write one part.

Two costs, kept apart on purpose:

- :func:`inventory` is a **listing**. It walks ``sourcedata/`` once through
  ``io/tree.file_sizes`` (which opens no file) and parses every path against the
  vendor layout. It answers "what is here and how many bytes" from directory
  entries alone, which is what lets a runner state the byte volume before
  decoding anything.
- :func:`read_file_segments` is a **decode**. It opens one Avro file with
  ``fastavro`` -- imported inside the function, because ``fastavro`` is the
  ``riseup[eplus]`` extra -- and reduces its one record to eight index rows,
  one per stream. Decoding costs tens of milliseconds a file, so a whole root
  is the slow part; :func:`scan_code` is the unit of work a process pool runs, one
  Empatica code at a time, and writes that code's rows as one part.

Nothing here reshapes a value. ``timestampStart`` and ``samplingFrequency``
are recorded as the device wrote them; the IMU scale is recorded rather than
applied. The scientific reading of any of it is ``adapt()``'s.
"""

from __future__ import annotations

import dataclasses

import pandas as pd

from riseup.preprocessing.datasets.layout import SOURCEDATA_DIR
from riseup.preprocessing.io import canonical
from riseup.preprocessing.io import paths
from riseup.preprocessing.io import tree

from ._avro import imu_scale
from ._avro import version_string
from ._constants import EVENT_STREAMS
from ._constants import FILENAME_PATTERN
from ._constants import IMU_STREAMS
from ._constants import REGULAR_STREAMS
from ._constants import SEGMENT_DTYPES
from ._constants import SOURCE_PATH_PATTERN
from ._constants import STREAMS

#: The listing-derived columns, before any file is opened. A prefix of
#: ``SEGMENT_COLUMNS`` so the decode only ever adds.
FILE_DTYPES: dict[str, str] = {
    "path": "string",
    "n_bytes": "int64",
    "site": "string",
    "study": "string",
    "date_dir": "string",
    "code": "string",
    "device_sn": "string",
    "file_start_unix_s": "int64",
}
FILE_COLUMNS: list[str] = list(FILE_DTYPES)

#: Path fragments that mark the vendor's other outputs. Files under these are
#: expected and ignored; they are neither raw signal nor an error.
_IGNORED_FRAGMENTS: tuple[str, ...] = ("/digital_biomarkers/", "/metadata/")


@dataclasses.dataclass(frozen=True)
class Inventory:
    """What one listing of ``sourcedata/`` found.

    Attributes
    ----------
    files : pd.DataFrame
        One row per raw-data Avro file (``FILE_COLUMNS``), sorted by path.
    stray : list of str
        Paths under a ``raw_data/`` directory that are not well-formed Avro
        files. Reported, never indexed.
    n_ignored : int
        Files under the vendor's other outputs (``digital_biomarkers/``,
        ``metadata/``), which this index does not read.
    biomarker_only_dirs : list of str
        ``<date>/<code>-<serial>`` directories holding vendor biomarkers and no
        raw signal at all. They contribute no deployment.
    """

    files: pd.DataFrame
    stray: list[str]
    n_ignored: int
    biomarker_only_dirs: list[str]

    @property
    def n_bytes(self) -> int:
        return int(self.files["n_bytes"].sum()) if len(self.files) else 0

    @property
    def codes(self) -> list[str]:
        return sorted(self.files["code"].unique()) if len(self.files) else []


def inventory(root: paths.StorePath, *, filesystem=None) -> Inventory:
    """List every raw-data Avro file under ``<root>/sourcedata`` without opening one.

    Parameters
    ----------
    root : Path or str
        Dataset root.
    filesystem : pyarrow.fs.FileSystem, optional
        For a bucket root; ``None`` is the local filesystem.

    Returns
    -------
    Inventory

    Raises
    ------
    FileNotFoundError
        If the root has no ``sourcedata/`` (an empty one is legitimate and
        returns an empty inventory).
    """
    source = paths.join(root, SOURCEDATA_DIR)
    if not paths.is_dir(source, filesystem):
        raise FileNotFoundError(f"no {SOURCEDATA_DIR}/ under {root}")
    listing = tree.file_sizes(source, filesystem=filesystem)

    rows: list[dict] = []
    stray: list[str] = []
    n_ignored = 0
    raw_dirs: set[str] = set()
    biomarker_dirs: set[str] = set()
    for relative, n_bytes in zip(listing["path"], listing["n_bytes"]):
        relative = str(relative)
        if any(fragment in f"/{relative}" for fragment in _IGNORED_FRAGMENTS):
            n_ignored += 1
            if "/digital_biomarkers/" in f"/{relative}":
                parts = relative.split("/")
                if len(parts) >= 5 and parts[2] == "participant_data":
                    biomarker_dirs.add(f"{parts[3]}/{parts[4]}")
            continue
        match = SOURCE_PATH_PATTERN.match(relative)
        if match is None:
            if "/raw_data/" in f"/{relative}":
                stray.append(f"{SOURCEDATA_DIR}/{relative}")
            else:
                n_ignored += 1
            continue
        name = FILENAME_PATTERN.match(match["filename"])
        if name is None or name["code"] != match["code"]:
            stray.append(f"{SOURCEDATA_DIR}/{relative}")
            continue
        raw_dirs.add(f"{match['date_dir']}/{match['code']}-{match['device_sn']}")
        rows.append(
            {
                "path": f"{SOURCEDATA_DIR}/{relative}",
                "n_bytes": int(n_bytes),
                "site": match["site"],
                "study": match["study"],
                "date_dir": match["date_dir"],
                "code": match["code"],
                "device_sn": match["device_sn"],
                "file_start_unix_s": int(name["unix_s"]),
            }
        )

    files = pd.DataFrame(rows, columns=FILE_COLUMNS).astype(FILE_DTYPES)
    files = files.sort_values("path", kind="stable").reset_index(drop=True)
    return Inventory(
        files=files,
        stray=sorted(stray),
        n_ignored=n_ignored,
        biomarker_only_dirs=sorted(biomarker_dirs - raw_dirs),
    )


def read_file_segments(
    path: paths.StorePath, *, filesystem=None, file_row: dict | None = None
) -> list[dict]:
    """Decode one Avro file into its eight segment rows.

    Parameters
    ----------
    path : Path or str
        The file to read.
    filesystem : pyarrow.fs.FileSystem, optional
    file_row : dict, optional
        The listing-derived columns (``FILE_COLUMNS``) for this file. When
        given they are copied onto every row so the rows are complete
        ``SEGMENT_COLUMNS`` records bar ``deployment_id``.

    Returns
    -------
    list of dict
        One dict per stream in :data:`STREAMS` order.

    Raises
    ------
    ValueError
        If the file holds anything other than exactly one record: the vendor
        writes one ``Session`` record per file and this index assumes it.
    """
    import fastavro  # lazy: riseup[eplus] extra

    if filesystem is None:
        with open(path, "rb") as handle:
            records = list(fastavro.reader(handle))
    else:
        with filesystem.open_input_stream(str(paths.fs_path(path, filesystem))) as handle:
            records = list(fastavro.reader(handle))
    if len(records) != 1:
        raise ValueError(f"{path}: expected exactly one Avro record, found {len(records)}")
    record = records[0]

    header = {
        "timezone_offset_s": int(record.get("timezone", 0)),
        "enrollment_code": (record.get("enrollment") or {}).get("participantID"),
        "recorded_device_sn": record.get("deviceSn"),
        "device_model": record.get("deviceModel"),
        "schema_version": version_string(record.get("schemaVersion")),
        "fw_version": version_string(record.get("fwVersion")),
        "hw_version": version_string(record.get("hwVersion")),
        "algo_version": version_string(record.get("algoVersion")),
    }
    raw = record.get("rawData") or {}
    rows: list[dict] = []
    for stream in STREAMS:
        block = raw.get(stream) or {}
        row = dict(file_row or {})
        row.update(header)
        row["stream"] = stream
        row["scale_per_count"] = None
        if stream in REGULAR_STREAMS:
            n = len(block.get("values", block.get("x", [])))
            start = block.get("timestampStart")
            fs = block.get("samplingFrequency")
            row["timestamp_start_us"] = None if start is None else int(start)
            row["sampling_frequency_hz"] = None if fs is None else float(fs)
            row["n_samples"] = int(n)
            if n > 0 and start is not None and fs:
                row["first_us"] = int(start)
                row["last_us"] = int(start) + int(round((n - 1) * 1_000_000 / float(fs)))
            else:
                row["first_us"] = None
                row["last_us"] = None
            if stream in IMU_STREAMS:
                row["scale_per_count"] = imu_scale(block.get("imuParams"))
        else:
            field, divisor = EVENT_STREAMS[stream]
            events = block.get(field) or []
            row["timestamp_start_us"] = None
            row["sampling_frequency_hz"] = None
            row["n_samples"] = int(len(events))
            row["first_us"] = int(min(events)) // divisor if events else None
            row["last_us"] = int(max(events)) // divisor if events else None
        rows.append(row)
    return rows


def scan_files(root: paths.StorePath, files: pd.DataFrame, *, filesystem=None) -> pd.DataFrame:
    """Decode a set of files into segment rows (``deployment_id`` left ``<NA>``).

    Parameters
    ----------
    root : Path or str
        Dataset root; ``files["path"]`` is relative to it.
    files : pd.DataFrame
        Rows of ``FILE_COLUMNS``, typically one code's.
    filesystem : pyarrow.fs.FileSystem, optional

    Returns
    -------
    pd.DataFrame
        ``SEGMENT_COLUMNS``, typed per ``SEGMENT_DTYPES``, in ``files`` order
        then stream order.
    """
    rows: list[dict] = []
    for file_row in files.to_dict("records"):
        rows.extend(
            read_file_segments(
                paths.join(root, str(file_row["path"])), filesystem=filesystem, file_row=file_row
            )
        )
    frame = pd.DataFrame(rows, columns=list(SEGMENT_DTYPES))
    frame["deployment_id"] = pd.array([pd.NA] * len(frame), dtype="string")
    return frame.astype(SEGMENT_DTYPES)


def scan_code(root: paths.StorePath, code: str, files: pd.DataFrame, part_path: paths.StorePath) -> int:
    """Decode every file of one code and write the rows as one parquet part.

    The unit of work for the process pool and the unit of resumption: a part
    exists when, and only when, its code was decoded to completion, because
    ``write_frame_atomic`` renames the finished file into place.

    Parameters
    ----------
    root : Path or str
    code : str
        Empatica code; ``files`` must all carry it.
    files : pd.DataFrame
        That code's ``FILE_COLUMNS`` rows.
    part_path : Path or str
        Where the part goes.

    Returns
    -------
    int
        Rows written.
    """
    if (files["code"] != code).any():
        raise ValueError(f"scan_code({code!r}) was handed files of another code")
    frame = scan_files(root, files)
    canonical.write_frame_atomic(frame, part_path, "parquet")
    return len(frame)


def _scan_job(args: tuple) -> tuple[str, int]:
    """Picklable wrapper for :func:`scan_code`: ``(root, code, files, part_path)``."""
    root, code, files, part_path = args
    return code, scan_code(root, code, files, part_path)


__all__ = [
    "FILE_COLUMNS",
    "FILE_DTYPES",
    "Inventory",
    "inventory",
    "read_file_segments",
    "scan_code",
    "scan_files",
]
