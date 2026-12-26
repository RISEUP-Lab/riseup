"""E4 pathway: is this root what the adapter needs? Listings and the participants file only.

What an E4 root must hold, in either of the two layouts ``fetch.detect_layout``
tells apart (a root holding a ``sub-*`` folder is in the generic one)::

    generic   <root>/sourcedata/sub-XX/ses-YY/wearable/acc.csv   (+ temp, eda, bvp)
    vendor    <root>/sourcedata/<export code>/ACC.csv            (+ TEMP, EDA, BVP)

    <root>/participants.{parquet,csv,tsv}     one row per recording:
        participant_id, session_id, timezone (IANA)

Stream file names match whatever their case. The CSVs carry UTC timestamps with
no zone, so the participants file is required in both layouts, and it names
each recording: by the pair of folder names in the generic layout, by the export
code (which carries no identity) in the vendor one. A recording it does not list
is not processed -- that is how a study excludes one -- and is reported as a
warning, not a failure; so is a top-level folder of the generic layout that is
not a ``sub-*`` folder. A malformed folder of the generic layout fails, named
(a malformed dataset, not an empty one), and so do
two layouts mixed in one root. The E4 zone stays in the participants file in
both layouts: the ``meta.json`` sidecar of the dataset-root contract is the
Axivity pathway's. Nothing here parses a CSV: of each stream file it reads at most
the first three lines, to list those that hold no samples
(``fetch.files_without_samples``). See ``datasets/compliance.py`` for the report and
its three statuses.
"""

from __future__ import annotations

from pathlib import Path
from zoneinfo import ZoneInfoNotFoundError

from riseup.preprocessing.datasets import layout
from riseup.preprocessing.datasets.compliance import FAIL
from riseup.preprocessing.datasets.compliance import PASS
from riseup.preprocessing.datasets.compliance import WARN
from riseup.preprocessing.datasets.compliance import Check
from riseup.preprocessing.datasets.compliance import ComplianceReport
from riseup.preprocessing.datasets.compliance import check_dataset_description
from riseup.preprocessing.datasets.compliance import check_participants_file

from . import fetch

#: The pathway's name in a report.
PATHWAY: str = "Empatica E4"

#: The one stream a session cannot be processed without: it drives the
#: accelerometer pipeline, which owns the epoch grid.
REQUIRED_STREAM: str = "ACC"

#: The temperature's stream, whose missing file has a check of its own
#: (``temperature``): it is read with the accelerometer.
TEMPERATURE_STREAM: str = "TEMP"

#: The streams of the sensors a run may leave out (``fetch.STREAMS_BY_SENSOR``),
#: whose missing files the ``optional streams`` check lists: skin conductance's
#: and the pulse's.
SENSOR_STREAMS: tuple[str, ...] = tuple(
    s for s in fetch.OPTIONAL_STREAMS if s != TEMPERATURE_STREAM
)


def _lacking_files(owners: dict[str, str], files: dict) -> tuple[str, ...]:
    """Each participant and sensor stream whose file is missing from their session folders: in every one, or in some.

    ``owners`` maps each session folder the participants file lists, among those holding ``ACC.csv``, to its
    participant (``fetch.read_session_index``). One line a participant and stream, ``<participant>: no EDA.csv in
    every session folder (2 of 2)`` or ``<participant>: no EDA.csv in some session folders (1 of 2: ses-02)``. A
    folder the file does not list is not processed, so it is not counted; one shorter than
    ``--min-session-hours`` is, since telling it apart means reading its signal.
    """
    by_owner: dict[str, list[str]] = {}
    for folder, owner in sorted(owners.items()):
        by_owner.setdefault(owner, []).append(folder)
    lines = []
    for owner, folders in sorted(by_owner.items()):
        for stream in SENSOR_STREAMS:
            without = [d for d in folders if stream not in files[d]]
            if not without:
                continue
            if len(without) == len(folders):
                lines.append(f"{owner}: no {stream}.csv in every session folder ({len(without)} of {len(folders)})")
            else:
                named = ", ".join(d.removeprefix(f"{owner}/") for d in without)
                lines.append(f"{owner}: no {stream}.csv in some session folders "
                             f"({len(without)} of {len(folders)}: {named})")
    return tuple(lines)


def check_root(
    root, *, source: str | None = None, source_needed: bool = True
) -> ComplianceReport:
    """Check an E4 root against the pathway's input contract.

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
        Every problem found, each naming the session folder or participants row.
    """
    root = Path(root)
    checks: list[Check] = check_dataset_description(
        root, source=source, source_needed=source_needed
    )

    try:
        scan = fetch.scan_sourcedata(root)
    except FileNotFoundError as exc:
        return ComplianceReport(PATHWAY, str(root), (*checks, Check("sourcedata/", FAIL, str(exc))))
    sourcedata = fetch.sourcedata_dir(root)
    generic = scan.layout == fetch.LAYOUT_GENERIC

    if generic:
        checks.extend(_layout_checks(scan))
    else:
        zips_alone = sorted(
            p.stem for p in sourcedata.glob("*.zip") if not p.with_suffix("").is_dir()
        )
        if zips_alone:
            checks.append(
                Check(
                    "session archives",
                    WARN,
                    "zipped but not extracted, so not processed until extracted "
                    "(datasets.e4.fetch.ensure_extracted):",
                    tuple(zips_alone),
                )
            )
    dirs = sorted(scan.recordings)
    if not dirs:
        checks.append(Check("session folders", FAIL, "no session folder under sourcedata/."))
        return ComplianceReport(PATHWAY, str(root), tuple(checks))

    files = {d: fetch.stream_files(scan.recordings[d]) for d in dirs}
    ambiguous = tuple(
        f"{d}: {', '.join(names)}"
        for d in dirs
        for names in files[d].values()
        if len(names) > 1
    )
    no_acc = tuple(d for d in dirs if REQUIRED_STREAM not in files[d])
    # A session without its temperature, skin conductance or pulse file is
    # processed without that signal (fetch.OPTIONAL_STREAMS); a run reads only
    # the files of the sensors it was asked for, so one left out is not read.
    no_temperature = tuple(d for d in dirs if d not in no_acc and TEMPERATURE_STREAM not in files[d])
    if ambiguous:
        checks.append(
            Check(
                "stream file names",
                FAIL,
                "two files in one folder name the same stream, differing only by case, so "
                "which one holds it is ambiguous; keep one:",
                ambiguous,
            )
        )
    if no_acc:
        checks.append(
            Check(
                "session streams",
                FAIL,
                f"every session folder needs {REQUIRED_STREAM}.csv; these have none:",
                no_acc,
            )
        )
    elif generic:
        checks.append(
            Check(
                "session streams",
                PASS,
                f"{len(dirs)} session folder(s) (sub-*/ses-*/{layout.MODALITY_DIR}/), each "
                f"with {REQUIRED_STREAM}.csv (its name in any case).",
            )
        )
    else:
        checks.append(
            Check("session streams", PASS, f"{len(dirs)} folder(s), each with {REQUIRED_STREAM}.csv.")
        )
    if no_temperature:
        checks.append(
            Check(
                "temperature",
                WARN,
                "no TEMP.csv in these sessions, so each is processed without temperature "
                "(its temp_avg empty, and the skin-contact rule of skin conductance not "
                "run), or set aside with --wear-method detach:",
                no_temperature,
            )
        )
    # A stream file with no sample is read as a stream without samples: the session is processed without that
    # signal, as without the file, except the accelerometer's, which leaves the session nothing to process.
    no_samples = tuple(
        f"{d}: {name} ({kind})" for d in dirs for name, kind in fetch.files_without_samples(scan.recordings[d]).items()
    )
    if no_samples:
        checks.append(
            Check(
                "stream files without samples",
                WARN,
                "these files hold no samples (they are empty, or hold a header alone). A session whose "
                "ACC.csv holds none is set aside as shorter than --min-session-hours, and fails its participant "
                "if that is 0; one whose TEMP.csv holds none is processed without temperature, or set aside "
                "with --wear-method detach; one whose EDA.csv or BVP.csv holds none is processed without that "
                "signal:",
                no_samples,
            )
        )
    participant_checks, frame = check_participants_file(
        root, required_columns=fetch.REQUIRED_COLUMNS, file_required=True
    )
    checks.extend(participant_checks)
    if frame is None:
        return ComplianceReport(PATHWAY, str(root), tuple(checks))

    try:
        index = fetch.read_session_index(root, layout_name=scan.layout)
    except (ValueError, ZoneInfoNotFoundError) as exc:
        # An empty or unknown timezone, or one recording filed twice with
        # different details: read_session_index names which.
        checks.append(Check("session index", FAIL, str(exc)))
        return ComplianceReport(PATHWAY, str(root), tuple(checks))
    report = fetch.reconcile(scan.recordings, index, progress=False)
    checks.append(Check("timezones", PASS, "every session declares a known IANA zone."))

    # Over the session folders the participants file lists, each the participant's it names: a folder it does not
    # list is not processed. The check reads no signal, so a session shorter than --min-session-hours is counted.
    lacking = _lacking_files(
        {d: str(index.loc[d, "participant_id"]) for d in report["matched"] if d not in no_acc}, files)
    if lacking:
        checks.append(
            Check(
                "optional streams",
                WARN,
                "missing from the session folders the participants file lists: in every one of a participant's, "
                "or in some, as each line says. A session without one is processed without that signal, its "
                "columns empty, and the build record lists the participant; the check reads no signal, so a "
                "session too short to process (--min-session-hours) is counted too. --sensors can leave out the "
                "signal's sensor, whose file is then not read (eda for EDA.csv, bvp for BVP.csv; --sensors "
                "accelerometer leaves out both):",
                lacking,
            )
        )

    if report["matched"]:
        checks.append(
            Check(
                "sessions to process",
                PASS,
                f"{len(report['matched'])} session folder(s) listed in the participants file.",
            )
        )
    else:
        checks.append(
            Check(
                "sessions to process",
                FAIL,
                "no session folder is listed in the participants file: "
                + (
                    "a row's participant_id and session_id must be the folder names "
                    "(sourcedata/<participant_id>/<session_id>/)."
                    if generic
                    else "its session_id must be the folder name."
                ),
            )
        )
    if report["sourcedata_only"]:
        checks.append(
            Check(
                "not listed",
                WARN,
                "session folders the participants file does not list, so not processed:",
                tuple(report["sourcedata_only"]),
            )
        )
    if report["index_only"]:
        checks.append(
            Check(
                "no folder",
                WARN,
                "participants rows whose session folder is not on disk:",
                tuple(report["index_only"]),
            )
        )
    return ComplianceReport(PATHWAY, str(root), tuple(checks))


def _layout_checks(scan) -> list[Check]:
    """The generic layout's folder checks: each malformed folder failed, named."""
    modality = layout.MODALITY_DIR
    checks: list[Check] = []
    if scan.no_session_level:
        checks.append(
            Check(
                "no session level",
                FAIL,
                f"an E4 recording is a session, so it sits in sub-XX/ses-YY/{modality}/; these "
                f"participant folders hold a {modality}/ folder or stream files directly:",
                scan.no_session_level,
            )
        )
    if scan.no_modality_dir:
        checks.append(
            Check(
                f"sessions without {modality}/",
                FAIL,
                f"each session folder holds its files in a {modality}/ folder; these have none:",
                scan.no_modality_dir,
            )
        )
    if scan.no_sessions:
        checks.append(
            Check(
                "participants without sessions",
                FAIL,
                "these participant folders hold no ses-* folder:",
                scan.no_sessions,
            )
        )
    if scan.mixed:
        checks.append(
            Check(
                "two layouts",
                FAIL,
                "these folders hold stream files directly, beside sub-* participant folders; "
                f"one root uses one layout (sub-XX/ses-YY/{modality}/ here):",
                scan.mixed,
            )
        )
    if scan.not_participants:
        checks.append(
            Check(
                "not participant folders",
                WARN,
                "not sub-* folders, so not participants: not processed:",
                scan.not_participants,
            )
        )
    return checks


__all__ = ["PATHWAY", "REQUIRED_STREAM", "check_root"]
