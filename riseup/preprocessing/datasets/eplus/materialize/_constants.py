"""Layout, column contracts and vocabularies for the EmbracePlus segment index.

Everything the other modules agree on is declared here once: where the index
lives under a dataset root, which columns each table carries and with what
dtype, which Avro streams exist and which of them are event lists rather than
regularly sampled signals, and the reconciliation vocabulary. Where the
recordings live, ``sourcedata/``, is every pathway's and is named once, in
``datasets/layout.SOURCEDATA_DIR``.

No paths are absolute and no root is named: every function takes the dataset
root as a parameter and joins these relative paths onto it.
"""

import re

#: The index and its manifest, relative to the dataset root. ``cache/`` holds what
#: a pathway's ``materialize`` step writes and its ``fetch()`` reads, distinct from
#: ``wearables/`` (canonical tables) and ``features/`` (derived).
CACHE_DIR: str = "cache"
SEGMENT_PARTS_DIR: str = f"{CACHE_DIR}/segments/parts"
SEGMENTS_PATH: str = f"{CACHE_DIR}/segments.parquet"
DEPLOYMENTS_PATH: str = f"{CACHE_DIR}/deployments.parquet"
RECONCILIATION_PATH: str = f"{CACHE_DIR}/reconciliation.json"
MANIFEST_PATH: str = f"{CACHE_DIR}/_MANIFEST"

#: A raw-data Avro file's path relative to ``sourcedata/``. The vendor layout is
#: ``<site>/<study>/participant_data/<date>/<code>-<serial>/raw_data/<schema>/``.
#: ``code`` may itself contain ``-``; the serial is everything after the last one.
SOURCE_PATH_PATTERN: re.Pattern[str] = re.compile(
    r"^(?P<site>[^/]+)/(?P<study>[^/]+)/participant_data/"
    r"(?P<date_dir>\d{4}-\d{2}-\d{2})/"
    r"(?P<code>[^/]+)-(?P<device_sn>[^/\-]+)/"
    r"raw_data/(?P<schema_dir>v\d+)/(?P<filename>[^/]+\.avro)$"
)

#: The filename: ``<site>-<study>-<code>_<unix start>.avro``. The code inside
#: the filename must equal the directory's; the scan checks it.
FILENAME_PATTERN: re.Pattern[str] = re.compile(
    r"^(?P<site>\d+)-(?P<study>\d+)-(?P<code>.+)_(?P<unix_s>\d{10})\.avro$"
)

#: The eight streams in ``rawData``, in the order the vendor schema declares
#: them. Every file yields exactly one row per stream, so absence is recorded as
#: ``n_samples == 0`` rather than as a missing row.
STREAMS: tuple[str, ...] = (
    "accelerometer",
    "gyroscope",
    "eda",
    "temperature",
    "tags",
    "bvp",
    "systolicPeaks",
    "steps",
)

#: Streams carrying ``timestampStart`` + ``samplingFrequency`` + an array.
REGULAR_STREAMS: tuple[str, ...] = (
    "accelerometer",
    "gyroscope",
    "eda",
    "temperature",
    "bvp",
    "steps",
)

#: Streams carrying a list of absolute event timestamps, and the field and the
#: unit each list is in. Their ``first_us``/``last_us`` come from the events.
EVENT_STREAMS: dict[str, tuple[str, int]] = {
    "tags": ("tagsTimeMicros", 1),  # already microseconds
    "systolicPeaks": ("peaksTimeNanos", 1_000),  # nanoseconds -> microseconds
}

#: The two IMU streams, whose ADC counts convert to physical units through
#: ``imuParams``; the index records the scale so nothing downstream re-derives it.
IMU_STREAMS: tuple[str, ...] = ("accelerometer", "gyroscope")

#: One row per ``(file, stream)``. Dtypes are the pandas ones the parquet
#: round-trips exactly. Nullable integers where a stream legitimately has no
#: value (an event stream has no ``timestampStart``; an empty one has no
#: first/last event).
SEGMENT_DTYPES: dict[str, str] = {
    "path": "string",  # relative to the dataset root, "/"-separated
    "n_bytes": "int64",
    "site": "string",
    "study": "string",
    "date_dir": "string",
    "code": "string",  # the Empatica participant code, from the directory name
    "device_sn": "string",  # from the directory name
    "file_start_unix_s": "int64",  # from the filename
    "stream": "string",
    "timestamp_start_us": "Int64",
    "sampling_frequency_hz": "float64",
    "n_samples": "int64",
    "first_us": "Int64",
    "last_us": "Int64",
    "timezone_offset_s": "int64",
    "enrollment_code": "string",  # avro enrollment.participantID
    "recorded_device_sn": "string",  # avro deviceSn
    "device_model": "string",
    "schema_version": "string",
    "fw_version": "string",
    "hw_version": "string",
    "algo_version": "string",
    "scale_per_count": "float64",  # IMU streams only: physicalMax / digitalMax
    "deployment_id": "string",
}
SEGMENT_COLUMNS: list[str] = list(SEGMENT_DTYPES)

#: One row per deployment: a maximal run of files from one ``(code, device_sn)``
#: with no gap wider than the cut threshold. The study file is joined onto it.
DEPLOYMENT_DTYPES: dict[str, str] = {
    "deployment_id": "string",
    "code": "string",
    "device_sn": "string",
    "device_sn_suffix": "string",
    "start_utc": "datetime64[us, UTC]",
    "end_utc": "datetime64[us, UTC]",
    "duration_h": "float64",
    "gap_before_h": "float64",  # NaN on the first deployment of a (code, sn)
    "n_files": "int64",
    "n_bytes": "int64",
    "timezone_offsets_s": "string",  # sorted, unique, ";"-joined
    "n_timezone_offsets": "int64",
    "participant_id": "string",  # <NA> unless matched
    "visit_date": "datetime64[ns]",  # NaT unless matched
    "visit_offset_days": "float64",  # 0 inside the span; signed distance otherwise
    "reconciliation": "string",
}
DEPLOYMENT_COLUMNS: list[str] = list(DEPLOYMENT_DTYPES)

#: The four answers to "whose recording is this?". They are disjoint and every
#: deployment gets exactly one. A code the study file does not name is
#: ``unknown_code`` whatever it is called: a bench device and an unlisted
#: participant are both "not listed, not processed", and the report names every
#: such code so a reader can tell them apart. No naming convention is read into
#: a code: one study's bench-device prefix is another study's participant code.
MATCHED: str = "matched"
EXTRA_DEPLOYMENT: str = "extra_deployment"  # code is in the study file, no row near it
UNKNOWN_CODE: str = "unknown_code"  # code absent from the study file
AMBIGUOUS: str = "ambiguous"  # two rows equally near, naming different people
RECONCILIATION_STATES: tuple[str, ...] = (
    MATCHED,
    EXTRA_DEPLOYMENT,
    UNKNOWN_CODE,
    AMBIGUOUS,
)

#: Length of the serial suffix the study file records (``XYZ`` for
#: ``ABC0000XYZ``). Unique across every serial on the root, which is what makes
#: it a usable join key.
SERIAL_SUFFIX_LENGTH: int = 3
