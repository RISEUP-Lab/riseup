"""Cut deployments from the segment index -- the data side of "session = deployment".

PURE: frames in, frames out, no I/O. Imports nothing but numpy and pandas.

A *deployment* is a maximal run of consecutive files from one ``(code,
device_sn)`` in which no two neighbours are separated by more than
``gap_hours``. It is what the canonical ``session_id`` will name, and it is cut
from the recordings themselves rather than read off the study file, because a
study's code may be a visit label: one code can cover several wear periods
months apart, and the same code can be issued to two different people. A
calibration fit or a sleep-period search handed "one code" would be handed two
devices or two months, and would report success.

The threshold has no default. It is a cohort decision -- the gaps between files
need not show a natural cut-off -- and it is recorded in the
manifest so two indexes cut differently cannot be mistaken for one another.
"""

import numpy as np
import pandas as pd

from ._constants import DEPLOYMENT_DTYPES
from ._constants import REGULAR_STREAMS
from ._constants import SERIAL_SUFFIX_LENGTH

#: Microseconds per hour, for the gap arithmetic.
_US_PER_H: int = 3_600 * 1_000_000


def file_spans(segments: pd.DataFrame) -> pd.DataFrame:
    """Collapse the per-stream rows to one row per file with its recorded span.

    Parameters
    ----------
    segments : pd.DataFrame
        Segment rows (``SEGMENT_COLUMNS``), any order, any subset of files.

    Returns
    -------
    pd.DataFrame
        One row per ``path``: ``path``, ``code``, ``device_sn``, ``n_bytes``,
        ``file_start_unix_s``, ``timezone_offset_s``, ``first_us``, ``last_us``.
        Sorted by ``(code, device_sn, first_us, path)``.

    Notes
    -----
    The span is taken over the **regular** streams only, because an event
    stream's timestamps are not evidence the device was recording: on a device
    lying on a desk ``systolicPeaks`` still reports a "pulse". A file with no
    regular samples at all keeps its filename timestamp as both ends, so it is
    still placed rather than dropped -- an empty file is a fact about the
    deployment, not a reason to hide it.
    """
    regular = segments[segments["stream"].isin(REGULAR_STREAMS) & (segments["n_samples"] > 0)]
    span = regular.groupby("path", sort=False).agg(first_us=("first_us", "min"), last_us=("last_us", "max"))

    per_file = (
        segments.drop_duplicates("path")
        .set_index("path")[["code", "device_sn", "n_bytes", "file_start_unix_s", "timezone_offset_s"]]
        .join(span, how="left")
    )
    fallback = (per_file["file_start_unix_s"] * 1_000_000).astype("Int64")
    per_file["first_us"] = per_file["first_us"].astype("Int64").fillna(fallback)
    per_file["last_us"] = per_file["last_us"].astype("Int64").fillna(fallback)
    return (
        per_file.reset_index()
        .sort_values(["code", "device_sn", "first_us", "path"], kind="stable")
        .reset_index(drop=True)
    )


def serial_suffix(device_sn: str) -> str:
    """The trailing :data:`SERIAL_SUFFIX_LENGTH` characters of a serial number."""
    return str(device_sn)[-SERIAL_SUFFIX_LENGTH:]


def deployment_id(code: str, device_sn: str, start_us: int) -> str:
    """Name a deployment: ``<code>-<serial suffix>-<UTC start to the minute>``.

    ``ZZZ_000-000-20240101T0900``: human-readable, sorts chronologically within a
    code, and path-safe under the canonical identifier charset
    (``[A-Za-z0-9._-]``) because every canonical id becomes a filename. Minute
    resolution is what keeps two same-day deployments of one device distinct;
    :func:`cut_deployments` still asserts uniqueness rather than assuming it.

    Parameters
    ----------
    code : str
        Empatica participant code.
    device_sn : str
        Full device serial; only its suffix is used.
    start_us : int
        Deployment start, microseconds since the Unix epoch, UTC.
    """
    stamp = pd.Timestamp(int(start_us), unit="us", tz="UTC").strftime("%Y%m%dT%H%M")
    return f"{code}-{serial_suffix(device_sn)}-{stamp}"


def cut_deployments(
    segments: pd.DataFrame, *, gap_hours: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assign every segment row a ``deployment_id`` and tabulate the deployments.

    Parameters
    ----------
    segments : pd.DataFrame
        Segment rows (``SEGMENT_COLUMNS``); the ``deployment_id`` column is
        overwritten.
    gap_hours : float
        A gap between one file's last recorded sample and the next file's first
        that is **wider** than this starts a new deployment. Required: it is a
        cohort decision and there is no neutral value.

    Returns
    -------
    tuple of (pd.DataFrame, pd.DataFrame)
        The segments with ``deployment_id`` filled, and the deployment table
        (``DEPLOYMENT_COLUMNS``) with the study-file columns still empty --
        :func:`._reconcile.reconcile` fills those.

    Raises
    ------
    ValueError
        If ``gap_hours`` is not positive, or two deployments would share an id.
    """
    if not gap_hours > 0:
        raise ValueError(f"gap_hours must be positive, got {gap_hours!r}")

    spans = file_spans(segments)
    if spans.empty:
        empty = pd.DataFrame({c: pd.Series(dtype=t) for c, t in DEPLOYMENT_DTYPES.items()})
        out = segments.copy()
        out["deployment_id"] = pd.Series(dtype="string")
        return out, empty

    gap_us = int(round(gap_hours * _US_PER_H))
    device = spans[["code", "device_sn"]].astype(str).agg("|".join, axis=1)
    new_device = device.ne(device.shift())
    prev_last = spans["last_us"].shift()
    gap = (spans["first_us"] - prev_last).astype("Float64")
    starts = new_device | (gap > gap_us).fillna(True)
    spans["_deployment"] = starts.cumsum()

    grouped = spans.groupby("_deployment", sort=True)
    table = grouped.agg(
        code=("code", "first"),
        device_sn=("device_sn", "first"),
        start_us=("first_us", "min"),
        end_us=("last_us", "max"),
        n_files=("path", "size"),
        n_bytes=("n_bytes", "sum"),
    )
    # The gap to the previous deployment OF THE SAME DEVICE; NaN on the first.
    same_device = (table["code"] == table["code"].shift()) & (
        table["device_sn"] == table["device_sn"].shift()
    )
    table["gap_before_us"] = (
        (table["start_us"] - table["end_us"].shift()).astype("Float64").where(same_device)
    )
    offsets = grouped["timezone_offset_s"].agg(
        lambda s: ";".join(str(v) for v in sorted(set(int(x) for x in s)))
    )
    n_offsets = grouped["timezone_offset_s"].nunique()
    # Positional from here on: every column below must be a plain array or a
    # Series on the same RangeIndex, or pandas aligns them on the group key.
    table = table.reset_index(drop=True)
    offsets = offsets.reset_index(drop=True)
    n_offsets = n_offsets.reset_index(drop=True)

    ids = [
        deployment_id(row.code, row.device_sn, row.start_us) for row in table.itertuples()
    ]
    duplicated = pd.Index(ids).duplicated(keep=False)
    if duplicated.any():
        clashing = sorted(set(pd.Index(ids)[duplicated]))
        raise ValueError(
            f"{len(clashing)} session names collide at minute resolution: "
            f"{', '.join(clashing[:5])} -- two sessions of one device began within the "
            "same minute, which the name format cannot express"
        )

    deployments = pd.DataFrame(
        {
            "deployment_id": ids,
            "code": table["code"].to_numpy(),
            "device_sn": table["device_sn"].to_numpy(),
            "device_sn_suffix": [serial_suffix(s) for s in table["device_sn"]],
            "start_utc": pd.to_datetime(table["start_us"].astype("int64"), unit="us", utc=True),
            "end_utc": pd.to_datetime(table["end_us"].astype("int64"), unit="us", utc=True),
            "duration_h": (table["end_us"] - table["start_us"]).astype("float64") / _US_PER_H,
            "gap_before_h": table["gap_before_us"].astype("float64") / _US_PER_H,
            "n_files": table["n_files"].to_numpy(),
            "n_bytes": table["n_bytes"].to_numpy(),
            "timezone_offsets_s": offsets.to_numpy(),
            "n_timezone_offsets": n_offsets.to_numpy(),
            "participant_id": pd.array([pd.NA] * len(table), dtype="string"),
            "visit_date": pd.Series([pd.NaT] * len(table), dtype="datetime64[ns]"),
            "visit_offset_days": np.full(len(table), np.nan),
            "reconciliation": pd.array([pd.NA] * len(table), dtype="string"),
        }
    ).astype(DEPLOYMENT_DTYPES)

    path_to_id = pd.Series(
        pd.Index(ids)[spans["_deployment"].to_numpy() - 1], index=spans["path"].to_numpy()
    )
    out = segments.copy()
    out["deployment_id"] = out["path"].map(path_to_id).astype("string")
    if out["deployment_id"].isna().any():
        # Unreachable if `segments` was the frame `file_spans` saw; kept as a
        # guard because a silent <NA> here would drop files from every
        # per-deployment read downstream.
        raise AssertionError("a segment row received no deployment_id")
    return out, deployments.reset_index(drop=True)


__all__ = [
    "cut_deployments",
    "deployment_id",
    "file_spans",
    "serial_suffix",
]
