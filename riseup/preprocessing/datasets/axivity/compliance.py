"""Axivity pathway: is this root what the adapter needs? Listings and sidecars only.

What an Axivity root must hold::

    <root>/sourcedata/sub-XX/[ses-YY/]wearable/
        <one>.cwa
        meta.json          with at least RecordingTimezone (an IANA zone)

The folder names are the identity, so a participants file is optional: without
one, processing runs and only grouping and labels are lost. Nothing here opens
a ``.cwa``; the check costs one listing per subject and one small JSON read per
session. See ``datasets/compliance.py`` for the report and its three statuses.
"""

from __future__ import annotations

from pathlib import Path

from riseup.preprocessing.datasets.compliance import FAIL
from riseup.preprocessing.datasets.compliance import PASS
from riseup.preprocessing.datasets.compliance import Check
from riseup.preprocessing.datasets.compliance import ComplianceReport
from riseup.preprocessing.datasets.compliance import check_participants_file

from . import fetch

#: The pathway's name in a report.
PATHWAY: str = "Axivity"


def check_root(root) -> ComplianceReport:
    """Check an Axivity root against the pathway's input contract.

    Parameters
    ----------
    root : str or Path
        Dataset root, e.g. ``data/my_study``.

    Returns
    -------
    ComplianceReport
        Every problem found, each naming the subject, session or file.
    """
    root = Path(root)
    checks: list[Check] = []

    try:
        subjects = fetch.list_subjects(root)
    except FileNotFoundError as exc:
        return ComplianceReport(PATHWAY, str(root), (Check("sourcedata/", FAIL, str(exc)),))
    if not subjects:
        checks.append(
            Check("subjects", FAIL, "no sub-* folder under sourcedata/: nothing to process.")
        )
        return ComplianceReport(PATHWAY, str(root), tuple(checks))
    checks.append(Check("subjects", PASS, f"{len(subjects)} sub-* folder(s)."))

    layout_problems: list[str] = []
    sidecar_problems: list[str] = []
    n_sessions = 0
    for subject in subjects:
        try:
            sessions = fetch.find_sessions(root, subject)
        except (FileNotFoundError, ValueError) as exc:
            layout_problems.append(str(exc))
            continue
        for session in sessions:
            n_sessions += 1
            try:
                fetch.read_sidecar(session["sidecar_path"])
            except (FileNotFoundError, ValueError) as exc:
                sidecar_problems.append(str(exc))

    if layout_problems:
        checks.append(
            Check(
                "session layout",
                FAIL,
                f"each session needs sub-XX/[ses-YY/]{fetch.MODALITY_DIR}/ holding exactly one "
                f"{fetch.RAW_SUFFIX} file.",
                tuple(layout_problems),
            )
        )
    else:
        checks.append(
            Check("session layout", PASS, f"{n_sessions} session(s), one {fetch.RAW_SUFFIX} each.")
        )

    if sidecar_problems:
        checks.append(
            Check(
                f"{fetch.SIDECAR_NAME} sidecars",
                FAIL,
                f"each session needs a {fetch.SIDECAR_NAME} declaring "
                f"{list(fetch.REQUIRED_SIDECAR_KEYS)}.",
                tuple(sidecar_problems),
            )
        )
    elif n_sessions:
        checks.append(
            Check(
                f"{fetch.SIDECAR_NAME} sidecars",
                PASS,
                f"every session declares {list(fetch.REQUIRED_SIDECAR_KEYS)}.",
            )
        )

    participant_checks, _ = check_participants_file(
        root, required_columns=(), file_required=False
    )
    checks.extend(participant_checks)
    return ComplianceReport(PATHWAY, str(root), tuple(checks))


__all__ = ["PATHWAY", "check_root"]
