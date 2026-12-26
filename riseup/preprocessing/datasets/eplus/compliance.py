"""EmbracePlus pathway: is this root what the adapter needs? One listing, no decode.

What an EmbracePlus root must hold::

    <root>/sourcedata/<site>/<study>/participant_data/<date>/<code>-<serial>/raw_data/v*/*.avro
    <root>/participants.{parquet,csv,tsv}     one row per visit:
        participant_id, session_id (= the Empatica code), device_sn, timestamp

That tree is Empatica's own export layout, read as-is. An Empatica code names
neither a deployment nor, always, a person, so the participants file is
required: ``materialize()`` joins each deployment to the nearest visit with the
same code and serial suffix. A code the file does not list is not processed,
and is reported as a warning. Two bands recorded under one listed code whose
serial numbers end in the same suffix are warned of, because the join cannot
tell them apart (:func:`_serial_checks`): the participants listed under that
code are refused when the tables are built. Nothing here decodes an Avro file:
the check is one listing plus the participants file. See
``datasets/compliance.py`` for the report and its three statuses.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from riseup.preprocessing.datasets.compliance import FAIL
from riseup.preprocessing.datasets.compliance import PASS
from riseup.preprocessing.datasets.compliance import WARN
from riseup.preprocessing.datasets.compliance import Check
from riseup.preprocessing.datasets.compliance import ComplianceReport
from riseup.preprocessing.datasets.compliance import check_dataset_description
from riseup.preprocessing.datasets.compliance import check_participants_file

from . import materialize
from . import sessions
from .materialize._constants import SERIAL_SUFFIX_LENGTH
from .materialize._reconcile import VISIT_COLUMNS
from .materialize._reconcile import normalise_serial_suffix

#: The pathway's name in a report.
PATHWAY: str = "Empatica EmbracePlus"


def check_root(
    root, *, source: str | None = None, source_needed: bool = True
) -> ComplianceReport:
    """Check an EmbracePlus root against the pathway's input contract.

    Parameters
    ----------
    root : str or Path
        Dataset root, e.g. ``data/my_study``.
    source : str, optional
        The ``source`` the command was given for every row (its ``--source``).
        Given, the folder's ``dataset_description.json`` need not declare an
        ``Acronym`` (``datasets.compliance.check_dataset_description``).
    source_needed : bool, optional
        ``False`` for a command that writes no rows, for which a missing
        ``Acronym`` is a warning rather than a failure.

    Returns
    -------
    ComplianceReport
        Every problem found, each naming the file, code or participants row.
    """
    root = Path(root)
    checks: list[Check] = check_dataset_description(
        root, source=source, source_needed=source_needed
    )

    try:
        inv = materialize.inventory(root)
    except FileNotFoundError as exc:
        return ComplianceReport(PATHWAY, str(root), (*checks, Check("sourcedata/", FAIL, str(exc))))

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
        checks.extend(_serial_checks(frame, inv.files))

    # What riseup.run.eplus asks before it processes: the file count against
    # this listing, and the participants file's bytes once it has read.
    status, reason = materialize.status(root, inv=inv, check_participants=frame is not None)
    if status is materialize.Status.CURRENT:
        checks.append(Check("segment index", PASS, "built, from the recordings and the participants file now in the folder."))
    else:
        # The command to run, with the two settings it requires: a stale index's own, to build it again as it was.
        stale = status is materialize.Status.STALE
        command = materialize.index_command(materialize.read_manifest(root) if stale else None, overwrite=stale)
        checks.append(
            Check(
                "segment index",
                WARN,
                f"{status.name.lower()}: {reason}. Build it{' again' if stale else ''} with {command} "
                "before processing.",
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
                "visit rows with no usable device_sn match no session:",
                tuple(label[no_serial]),
            )
        )
    # A row with no timestamp never reaches here: the participants file's gate requires a date on every row
    # (``schema.assert_canonical_participants``), so the folder check has already failed.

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


def _serial_checks(frame: pd.DataFrame, files: pd.DataFrame) -> list[Check]:
    """Two bands recorded under one listed code whose serial numbers end alike. Pure.

    The rule is ``sessions.serial_clashes``: the index tells a code's bands
    apart by the last ``SERIAL_SUFFIX_LENGTH`` characters of their serials
    only, so two that share them cannot be told apart. The bands are read from
    the folders on disk (``<code>-<serial>``), which carry the whole serial; a
    code the participants file does not list is not processed, so it is not
    checked. ``riseup.run.eplus`` refuses each participant listed under such a
    code before any of their signal is read, and builds the others, so this is
    a warning, naming the participants, the code and the bands, and how to
    build them.

    Parameters
    ----------
    frame : pandas.DataFrame
        The participants file, with its ``participant_id`` and ``session_id``.
    files : pandas.DataFrame
        The listing's files (``materialize.Inventory.files``): ``code`` and
        ``device_sn``.

    Returns
    -------
    list of Check
        One ``serial numbers`` warning, or none.
    """
    items = []
    for clash in sessions.serial_clashes(frame, files):
        people = clash["participants"]
        who = ("participant " if len(people) == 1 else "participants ") + ", ".join(people)
        items.append(f"{who}, session_id {clash['code']}: {sessions.bands_named(clash)}")
    if not items:
        return []
    return [
        Check(
            "serial numbers",
            WARN,
            f"two bands recorded under one code end in the same {SERIAL_SUFFIX_LENGTH} characters of their serial "
            f"number. {sessions.CANNOT_TELL}. Each participant listed under such a code is refused when the tables "
            f"are built, before any of their recordings is read, and the others are built. To build them, "
            f"{sessions.SERIAL_REMEDY}:",
            tuple(items),
        )
    ]


__all__ = ["PATHWAY", "check_root"]
