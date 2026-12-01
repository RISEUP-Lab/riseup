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
Axivity pathway's. Nothing here parses a CSV. See ``datasets/compliance.py`` for
the report and its three statuses.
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
from riseup.preprocessing.datasets.compliance import check_participants_file

from . import fetch

#: The pathway's name in a report.
PATHWAY: str = "Empatica E4"

#: The one stream a session cannot be processed without: it drives the
#: accelerometer pipeline, which owns the epoch grid.
REQUIRED_STREAM: str = "ACC"


def check_root(root) -> ComplianceReport:
    """Check an E4 root against the pathway's input contract.

    Parameters
    ----------
    root : str or Path
        Dataset root, e.g. ``data/my_study``.

    Returns
    -------
    ComplianceReport
        Every problem found, each naming the session folder or participants row.
    """
    root = Path(root)
    checks: list[Check] = []

    try:
        scan = fetch.scan_sourcedata(root)
    except FileNotFoundError as exc:
        return ComplianceReport(PATHWAY, str(root), (Check("sourcedata/", FAIL, str(exc)),))
    source = fetch.sourcedata_dir(root)
    generic = scan.layout == fetch.LAYOUT_GENERIC

    if generic:
        checks.extend(_layout_checks(scan))
    else:
        zips_alone = sorted(
            p.stem for p in source.glob("*.zip") if not p.with_suffix("").is_dir()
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
    optional = [s for s in fetch.DEFAULT_STREAMS if s != REQUIRED_STREAM]
    partial = tuple(
        f"{d}: no {', '.join(f'{s}.csv' for s in missing)}"
        for d in dirs
        if d not in no_acc
        and (missing := [s for s in optional if s not in files[d]])
    )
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
    if partial:
        checks.append(
            Check(
                "optional streams",
                WARN,
                "missing in some sessions, so those pipelines cannot run there "
                "(run with --sensors accelerometer to process the rest):",
                partial,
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
