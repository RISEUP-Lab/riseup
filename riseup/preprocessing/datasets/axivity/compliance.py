"""Axivity pathway: is this root what the adapter needs? Listings and sidecars only.

What an Axivity root must hold::

    <root>/sourcedata/sub-XX/[ses-YY/]wearable/
        <one>.cwa          (the extension in any case)
        meta.json          with at least RecordingTimezone (an IANA zone)

and no two sessions of a participant should overlap in time: a participant
whose sessions do is warned of here, and refused when the tables are built
while the others are built.

The folder names are the identity, so a participants file is optional: without
one, processing runs and only grouping and labels are lost. The check costs one
listing per subject and one small JSON read per session; of a participant with
several sessions, it also reads each ``.cwa``'s header and its first and last
data blocks (``cwa_reader.read_span``, through ``fetch.session_spans``), never
the samples. See ``datasets/compliance.py`` for the report and its three
statuses.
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

from . import fetch

#: The pathway's name in a report.
PATHWAY: str = "Axivity"


def check_root(
    root, *, source: str | None = None, source_needed: bool = True
) -> ComplianceReport:
    """Check an Axivity root against the pathway's input contract.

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
        Every problem found, each naming the subject, session or file.
    """
    root = Path(root)
    checks: list[Check] = check_dataset_description(
        root, source=source, source_needed=source_needed
    )

    try:
        subjects = fetch.list_subjects(root)
    except FileNotFoundError as exc:
        return ComplianceReport(PATHWAY, str(root), (*checks, Check("sourcedata/", FAIL, str(exc))))
    if not subjects:
        checks.append(
            Check("subjects", FAIL, "no sub-* folder under sourcedata/: nothing to process.")
        )
        return ComplianceReport(PATHWAY, str(root), tuple(checks))
    checks.append(Check("subjects", PASS, f"{len(subjects)} sub-* folder(s)."))

    layout_problems: list[str] = []
    sidecar_problems: list[str] = []
    n_sessions = 0
    found: dict[str, list[dict]] = {}
    for subject in subjects:
        try:
            sessions = fetch.find_sessions(root, subject)
        except (FileNotFoundError, ValueError) as exc:
            layout_problems.append(str(exc))
            continue
        found[subject] = sessions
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
                f"{', '.join(fetch.REQUIRED_SIDECAR_KEYS)}.",
                tuple(sidecar_problems),
            )
        )
    elif n_sessions:
        checks.append(
            Check(
                f"{fetch.SIDECAR_NAME} sidecars",
                PASS,
                f"every session declares {', '.join(fetch.REQUIRED_SIDECAR_KEYS)}.",
            )
        )

    overlap = check_sessions_in_time(found)
    if overlap is not None:
        checks.append(overlap)

    participant_checks, _ = check_participants_file(
        root, required_columns=(), file_required=False
    )
    checks.extend(participant_checks)
    return ComplianceReport(PATHWAY, str(root), tuple(checks))


#: How a study keeps one of two overlapping sessions, in the check's words (``fetch.KEEP_ONE``, the refusal's too).
KEEP_ONE: str = fetch.KEEP_ONE


def check_sessions_in_time(sessions_by_subject: dict[str, list[dict]]) -> Check | None:
    """Whether any participant's sessions overlap in time, from each file's first and last blocks.

    Each session's span is its ``.cwa``'s own, by the device's clock
    (``fetch.session_spans``), widened to whole minutes, and two of a
    participant's clash when they overlap or meet inside one minute
    (``fetch.sessions_sharing_a_minute``, the rule the build refuses a
    participant by). Such a participant is refused when the tables are built,
    before any of its signal is read, and every other participant is built,
    so the check warns rather than fails, naming each pair.

    Only the participants with several sessions are read. A file the reader
    cannot place (not a CWA file, or one with no readable block) is not
    compared: the build reports it.

    Parameters
    ----------
    sessions_by_subject : dict
        Each participant's sessions, as ``fetch.find_sessions`` gives them.

    Returns
    -------
    Check or None
        ``None`` when no participant has several sessions; else a ``pass``,
        or a ``warn`` naming each pair with its times.
    """
    several = {subject: sessions for subject, sessions in sessions_by_subject.items() if len(sessions) > 1}
    if not several:
        return None
    read = [fetch.session_spans(subject, sessions) for subject, sessions in several.items()]
    unplaced = sum(n for _, n in read)
    placed = [spans for spans, _ in read if len(spans)]
    clashes = fetch.sessions_sharing_a_minute(pd.concat(placed, ignore_index=True)) if placed else []
    if not clashes:
        detail = f"{len(several)} participant(s) with several sessions; no two of a participant's overlap."
        if unplaced:
            detail += (f" {unplaced} session file(s) could not be read for their times and were not "
                       "compared; the build reports them.")
        return Check("sessions in time", PASS, detail)
    return Check("sessions in time", WARN,
                 "a participant's sessions must not overlap in time, nor meet inside one minute, whose "
                 "epoch they would both fill. Each participant named is refused when the tables are built, "
                 f"before any of its recordings is read, and the others are built. {KEEP_ONE}",
                 tuple(f"{subject}: {words}" for subject, words in clashes))


__all__ = ["KEEP_ONE", "PATHWAY", "check_root", "check_sessions_in_time"]
