"""EmbracePlus pathway: is this root what the adapter needs? One listing, no decode.

What an EmbracePlus root must hold::

    <root>/sourcedata/<site>/<study>/participant_data/<date>/<code>-<serial>/raw_data/v*/*.avro
    <root>/participants.{parquet,csv,tsv}     one row per visit:
        participant_id, session_id (= the Empatica code), device_sn, timestamp

That tree is Empatica's own export layout, read as-is. An Empatica code names
neither a deployment nor, always, a person, so the participants file is
required: ``materialize()`` joins each deployment to the nearest visit with the
same code and serial. A code the file does not list is not processed, and is
reported as a warning. Nothing here decodes an Avro file: the check is one
listing plus the participants file. See ``datasets/compliance.py`` for the
report and its three statuses.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from riseup.preprocessing.datasets.compliance import FAIL
from riseup.preprocessing.datasets.compliance import PASS
from riseup.preprocessing.datasets.compliance import WARN
from riseup.preprocessing.datasets.compliance import Check
from riseup.preprocessing.datasets.compliance import ComplianceReport
from riseup.preprocessing.datasets.compliance import check_participants_file

from . import materialize
from .materialize._reconcile import VISIT_COLUMNS
from .materialize._reconcile import normalise_serial_suffix

#: The pathway's name in a report.
PATHWAY: str = "Empatica EmbracePlus"


def check_root(root) -> ComplianceReport:
    """Check an EmbracePlus root against the pathway's input contract.

    Parameters
    ----------
    root : str or Path
        Dataset root, e.g. ``data/my_study``.

    Returns
    -------
    ComplianceReport
        Every problem found, each naming the file, code or participants row.
    """
    root = Path(root)
    checks: list[Check] = []

    try:
        inv = materialize.inventory(root)
    except FileNotFoundError as exc:
        return ComplianceReport(PATHWAY, str(root), (Check("sourcedata/", FAIL, str(exc)),))

    if len(inv.files):
        checks.append(
            Check(
                "recordings",
                PASS,
                f"{len(inv.files)} Avro file(s) across {len(inv.codes)} code(s), "
                f"{inv.n_bytes / 2**30:.1f} GiB.",
            )
        )
    else:
        checks.append(
            Check(
                "recordings",
                FAIL,
                "no Avro file on Empatica's export layout: expected "
                "sourcedata/<site>/<study>/participant_data/<date>/<code>-<serial>/raw_data/v*/.",
            )
        )
    if inv.stray:
        checks.append(
            Check(
                "stray files",
                WARN,
                "under raw_data/ but not well-formed Avro recordings, so not read:",
                tuple(inv.stray),
            )
        )

    participant_checks, frame = check_participants_file(
        root, required_columns=VISIT_COLUMNS, file_required=True
    )
    checks.extend(participant_checks)

    if frame is not None:
        checks.extend(_visit_checks(frame, set(inv.codes)))

    # What riseup.run.eplus asks before it processes: the file count against
    # this listing, and the participants file's bytes once it has read.
    status, reason = materialize.status(root, inv=inv, check_participants=frame is not None)
    if status is materialize.Status.CURRENT:
        checks.append(Check("segment index", PASS, "built and current."))
    else:
        checks.append(
            Check(
                "segment index",
                WARN,
                f"{status.name.lower()}: {reason}. Build it with "
                "python -m riseup.run.eplus_materialize --data-root <root> before processing.",
            )
        )
    return ComplianceReport(PATHWAY, str(root), tuple(checks))


def _visit_checks(frame: pd.DataFrame, codes_on_disk: set[str]) -> list[Check]:
    """What the join will be able to use, row by row. Pure."""
    checks: list[Check] = []
    label = frame["participant_id"].astype(str) + "/" + frame["session_id"].astype(str)

    no_serial = frame["device_sn"].map(normalise_serial_suffix).isna()
    if no_serial.any():
        checks.append(
            Check(
                "device serials",
                WARN,
                "visit rows with no usable device_sn match no deployment:",
                tuple(label[no_serial]),
            )
        )
    no_time = pd.to_datetime(frame["timestamp"], errors="coerce").isna()
    if no_time.any():
        checks.append(
            Check(
                "visit timestamps",
                WARN,
                "visit rows with no timestamp match no deployment:",
                tuple(label[no_time]),
            )
        )

    listed = set(frame["session_id"].dropna().astype(str))
    if codes_on_disk and not (codes_on_disk & listed):
        checks.append(
            Check(
                "codes to process",
                FAIL,
                "no code on disk is listed in the participants file: its session_id "
                "must be the Empatica code (the <code> in <code>-<serial>).",
            )
        )
    else:
        unlisted = tuple(sorted(codes_on_disk - listed))
        if unlisted:
            checks.append(
                Check(
                    "not listed",
                    WARN,
                    "codes on disk the participants file does not list, so not processed:",
                    unlisted,
                )
            )
        checks.append(
            Check(
                "codes to process",
                PASS,
                f"{len(codes_on_disk & listed)} code(s) on disk are listed in the participants file.",
            )
        )
    return checks


__all__ = ["PATHWAY", "check_root"]
