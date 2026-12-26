"""Join the study file onto the deployments -- the other half of "session = deployment".

PURE: frames in, frames out, no I/O. Imports nothing but numpy and pandas.

The supplied ``participants`` file has one row per **visit**: a participant id,
the Empatica code handed out (its ``session_id``), the device's serial
(``device_sn``, the full serial or its suffix) and the visit's datetime
(``timestamp``) -- :data:`VISIT_COLUMNS`, the four columns the EmbracePlus
pathway requires. None of that names a deployment, and the code alone cannot
(one code spans many deployments, and a code may be handed to two people).
What does work is the triple ``(code, serial suffix, date)``: a serial suffix
tells a study's devices apart, and a visit date falls near a deployment of that
code on that device.

So each deployment looks for visit rows with its code and its serial suffix,
measures how far each row's date sits from the deployment's span, and takes the
nearest one within a tolerance. Both sides are local calendar days: the visit's
``timestamp`` is the clinic's local datetime, and the span is read on the
device's own clock (UTC plus each file's offset), the clock ``adapt`` puts every
EmbracePlus timestamp on. The rules that keep this honest:

- **A tie between different people is ``ambiguous``, never a guess.** Two rows
  equally near naming two participants is exactly the study-file defect that
  needs a human; code that picks one hides it.
- **Rows are not consumed.** One visit row may legitimately account for several
  deployments (a participant who took the device off overnight), and one
  deployment may sit near two rows of the same person (a visit logged twice).
- **A serial or a timestamp the row does not carry cannot be checked**, so a row
  with no usable suffix or a null timestamp matches nothing and is reported,
  rather than matched on code alone.
- **Nothing is netted.** Deployments without a row and rows without a deployment
  are both reported, with their bytes and hours, because a root may hold
  recordings the study file does not account for.
"""

import numpy as np
import pandas as pd

from ._constants import AMBIGUOUS
from ._constants import EXTRA_DEPLOYMENT
from ._constants import MATCHED
from ._constants import RECONCILIATION_STATES
from ._constants import SERIAL_SUFFIX_LENGTH
from ._constants import UNKNOWN_CODE

#: The participants columns the join reads, and so the ones the EmbracePlus
#: pathway requires. Everything else there is the study's and none of
#: preprocessing's business.
VISIT_COLUMNS: tuple[str, ...] = (
    "participant_id",
    "session_id",
    "device_sn",
    "timestamp",
)


def normalise_serial_suffix(value) -> str | None:
    """The last :data:`SERIAL_SUFFIX_LENGTH` characters of a serial cell, or ``None``.

    A study file's ``device_sn`` may hold the three-character suffix or the
    full ten-character serial, possibly wrapped in stray quotes or spaces.
    Trimming and taking the suffix restores a value the cell already carries -- a formatting repair, not a guess. A cell shorter
    than the suffix (blank, or a stray token) yields ``None``: nothing can be
    checked against it.

    >>> normalise_serial_suffix('ABC0000XYZ'), normalise_serial_suffix('" 0UV"')
    ('XYZ', '0UV')
    >>> normalise_serial_suffix(''), normalise_serial_suffix(None)
    (None, None)
    """
    if value is None or (isinstance(value, float) and np.isnan(value)) or value is pd.NA:
        return None
    text = str(value).strip().strip("\"'").strip()
    if len(text) < SERIAL_SUFFIX_LENGTH:
        return None
    return text[-SERIAL_SUFFIX_LENGTH:]


def _visit_table(participants: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in VISIT_COLUMNS if c not in participants.columns]
    if missing:
        raise ValueError(f"participants file lacks the visit columns {', '.join(missing)}")
    visits = participants.loc[:, list(VISIT_COLUMNS)].copy()
    visits["participant_id"] = visits["participant_id"].astype("string")
    visits["code"] = visits["session_id"].astype("string")
    visits["suffix"] = visits["device_sn"].map(normalise_serial_suffix).astype("string")
    # The supplied file's `timestamp` is the visit's datetime; the join works in
    # calendar days, so the day.
    stamps = pd.to_datetime(visits["timestamp"], errors="coerce")
    visits["visit_date"] = stamps.dt.normalize()
    visits["row"] = np.arange(len(visits))
    return visits


def _local_span_days(
    start_utc: pd.Timestamp, end_utc: pd.Timestamp, timezone_offsets_s: str
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """A deployment's first and last calendar day on the device's own clock.

    The deployment row carries its files' UTC offsets as a set
    (``timezone_offsets_s``, ``";"``-joined), so the start is shifted by the
    smallest and the end by the largest. That is exact wherever the offset only
    rises, which is every deployment ``adapt`` accepts; one whose offset falls
    (refused there) is widened, never narrowed, by at most the spread of its
    offsets at each end.
    """
    offsets = [int(v) for v in str(timezone_offsets_s).split(";")]
    start = start_utc.tz_convert("UTC").tz_localize(None) + np.timedelta64(min(offsets), "s")
    end = end_utc.tz_convert("UTC").tz_localize(None) + np.timedelta64(max(offsets), "s")
    return start.normalize(), end.normalize()


def _offset_days(visit_date: pd.Timestamp, start_day: pd.Timestamp, end_day: pd.Timestamp) -> float:
    """Signed days from a visit date to a deployment's local calendar span; 0 inside it."""
    if start_day <= visit_date <= end_day:
        return 0.0
    if visit_date < start_day:
        return -float((start_day - visit_date).days)
    return float((visit_date - end_day).days)


def reconcile(
    deployments: pd.DataFrame,
    participants: pd.DataFrame,
    *,
    tolerance_days: float,
) -> tuple[pd.DataFrame, dict]:
    """Attach a participant to every deployment that has one, and report the rest.

    Parameters
    ----------
    deployments : pd.DataFrame
        From :func:`._deployments.cut_deployments`; the five study-file columns
        are overwritten.
    participants : pd.DataFrame
        The supplied participants table, already read and validated.
    tolerance_days : float
        A visit row further than this from the deployment's local calendar span (in
        either direction) does not count. Required: a cohort decision.

    Returns
    -------
    tuple of (pd.DataFrame, dict)
        The deployments with ``participant_id``, ``visit_date``, ``visit_offset_days`` and ``reconciliation`` filled,
        and the report: both directions, counts per state, and the rows the
        join could not use. JSON-serialisable.

    Raises
    ------
    ValueError
        On a negative tolerance or a missing visit column.
    """
    if tolerance_days < 0:
        raise ValueError(f"tolerance_days must be non-negative, got {tolerance_days!r}")

    visits = _visit_table(participants)
    usable = visits[visits["suffix"].notna() & visits["visit_date"].notna()]
    by_key = {key: grp for key, grp in usable.groupby(["code", "suffix"], sort=False)}
    known_codes = set(visits["code"].dropna())

    out = deployments.copy()
    participant = pd.array([pd.NA] * len(out), dtype="string")
    vdate = np.full(len(out), np.datetime64("NaT", "ns"))
    voffset = np.full(len(out), np.nan)
    state = pd.array([pd.NA] * len(out), dtype="string")
    matched_rows: set[int] = set()

    for i, dep in enumerate(out.itertuples(index=False)):
        code = str(dep.code)
        candidates = by_key.get((code, str(dep.device_sn_suffix)))
        if candidates is not None and len(candidates):
            start_day, end_day = _local_span_days(
                dep.start_utc, dep.end_utc, dep.timezone_offsets_s
            )
            offsets = candidates["visit_date"].map(
                lambda d: _offset_days(d, start_day, end_day)
            )
            near = candidates.assign(offset=offsets)[offsets.abs() <= tolerance_days]
        else:
            near = None

        if near is not None and len(near):
            best = near[near["offset"].abs() == near["offset"].abs().min()]
            people = set(best["participant_id"])
            if len(people) > 1:
                state[i] = AMBIGUOUS
                continue
            first = best.sort_values(["visit_date", "row"]).iloc[0]
            participant[i] = first["participant_id"]
            vdate[i] = np.datetime64(first["visit_date"], "ns")
            voffset[i] = float(first["offset"])
            state[i] = MATCHED
            matched_rows.update(int(r) for r in best["row"])
        elif code in known_codes:
            state[i] = EXTRA_DEPLOYMENT
        else:
            state[i] = UNKNOWN_CODE

    out["participant_id"] = participant
    out["visit_date"] = pd.Series(vdate, index=out.index, dtype="datetime64[ns]")
    out["visit_offset_days"] = voffset
    out["reconciliation"] = state

    report = _report(out, visits, matched_rows, tolerance_days)
    return out, report


def _report(
    deployments: pd.DataFrame, visits: pd.DataFrame, matched_rows: set[int], tolerance_days: float
) -> dict:
    codes_on_disk = set(deployments["code"].dropna())
    per_state = {}
    for name in RECONCILIATION_STATES:
        sub = deployments[deployments["reconciliation"] == name]
        per_state[name] = {
            "n_deployments": int(len(sub)),
            "n_bytes": int(sub["n_bytes"].sum()),
            "hours": float(round(sub["duration_h"].sum(), 1)),
            "n_ge_24h": int((sub["duration_h"] >= 24).sum()),
        }

    matched = deployments[deployments["reconciliation"] == MATCHED]
    rows_matched = visits["row"].isin(matched_rows)
    rows_no_folder = ~visits["code"].isin(codes_on_disk)
    rows_no_serial = visits["suffix"].isna()
    rows_no_date = visits["visit_date"].isna()
    unmatched = visits[~rows_matched]
    absent_codes = sorted(codes_on_disk - set(visits["code"].dropna()))

    def _rows(frame: pd.DataFrame) -> list[dict]:
        return [
            {
                "participant_id": None if pd.isna(r.participant_id) else str(r.participant_id),
                "code": None if pd.isna(r.code) else str(r.code),
                "timestamp": None if pd.isna(r.timestamp) else pd.Timestamp(r.timestamp).isoformat(),
                "device_sn": None if pd.isna(r.device_sn) else str(r.device_sn),
            }
            for r in frame.itertuples(index=False)
        ]

    return {
        "join_tolerance_days": float(tolerance_days),
        "deployments": per_state,
        "n_deployments": int(len(deployments)),
        "n_codes_on_disk": len(codes_on_disk),
        "n_codes_in_participants": int(visits["code"].nunique()),
        "codes_absent_from_participants": absent_codes,
        "n_visit_rows": int(len(visits)),
        "n_visit_rows_matched": int(rows_matched.sum()),
        "n_visit_rows_unmatched": int((~rows_matched).sum()),
        "n_visit_rows_without_folder": int(rows_no_folder.sum()),
        "n_visit_rows_without_serial": int(rows_no_serial.sum()),
        "n_visit_rows_without_date": int(rows_no_date.sum()),
        "n_participants": int(visits["participant_id"].nunique()),
        "n_participants_with_deployment": int(matched["participant_id"].nunique()),
        "participants_without_deployment": sorted(
            set(visits["participant_id"].dropna()) - set(matched["participant_id"].dropna())
        ),
        "visit_rows_unmatched": _rows(unmatched),
        "visit_rows_without_serial": _rows(visits[rows_no_serial]),
        "visit_rows_without_date": _rows(visits[rows_no_date]),
        "ambiguous_deployments": sorted(
            deployments.loc[deployments["reconciliation"] == AMBIGUOUS, "deployment_id"]
        ),
    }


__all__ = [
    "VISIT_COLUMNS",
    "normalise_serial_suffix",
    "reconcile",
]
