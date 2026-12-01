"""The input gate -- one report shape for every pathway's ``check_root``.

The canonical tables have conformance gates on the way **out** (``schema.py``).
This is the gate on the way **in**: before a device pathway reads a byte of
signal, its ``check_root(root)`` answers *"is this root what the pathway
needs?"* from listings, file headers and the participants file alone, and says
exactly what is wrong where it is not.

Each raw-sensor adapter owns its own ``check_root`` in
``datasets/<name>/compliance.py``, because what a root must contain is a fact
about that device's format. What they share is defined here, once: the report
type, and the participants-file check every pathway runs. A vendor pathway
such as All of Us's checks its vendor cache rather than recordings, and stays
**outside** the ``get_root_check`` registry, which pairs a device format with a
sensor pipeline: a vendor source is a named data source, and its cache may live
in a different bucket from the root.

**It reports; it does not raise.** A check that stopped at the first problem
would hide every other one, and a researcher fixing their root one error per run
is the failure this exists to prevent. Two callers read the same report: the
batch runners, which print it and refuse to start on a failure, and the
dashboard, which shows it.

Three statuses, because "wrong" and "worth knowing" are different claims:

- ``fail`` -- the pathway cannot run as the root stands;
- ``warn`` -- it can, and something will not be processed or is worth a look
  (a folder the participants file does not list is not processed, which is
  how a study excludes a session and is not an error);
- ``pass``.
"""

from __future__ import annotations

import dataclasses

from riseup.preprocessing.io import paths
from riseup.preprocessing.tables import participants as participants_table

PASS: str = "pass"
WARN: str = "warn"
FAIL: str = "fail"
STATUSES: tuple[str, ...] = (PASS, WARN, FAIL)

#: How many named items :meth:`ComplianceReport.format` prints per check before
#: summarising the rest. Display only: the report itself keeps every item.
MAX_ITEMS_SHOWN: int = 10


@dataclasses.dataclass(frozen=True)
class Check:
    """One question asked of a root, and its answer.

    Parameters
    ----------
    name : str
        What was checked, in words a researcher reads.
    status : str
        One of :data:`STATUSES`.
    detail : str
        The answer, and for a ``fail`` or ``warn`` what to do about it.
    items : tuple of str, optional
        The offending files, folders, sessions or ids, named.
    """

    name: str
    status: str
    detail: str
    items: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"status {self.status!r} is not one of {STATUSES}")


@dataclasses.dataclass(frozen=True)
class ComplianceReport:
    """Everything a pathway's ``check_root`` found about one root.

    Parameters
    ----------
    pathway : str
        The pathway checked against, e.g. ``"e4"``.
    root : str
        The root, as given.
    checks : tuple of Check
        In the order they were asked.
    """

    pathway: str
    root: str
    checks: tuple[Check, ...]

    @property
    def ok(self) -> bool:
        """``True`` when nothing failed: the pathway can run on this root."""
        return not self.failures

    @property
    def failures(self) -> tuple[Check, ...]:
        return tuple(c for c in self.checks if c.status == FAIL)

    @property
    def warnings(self) -> tuple[Check, ...]:
        return tuple(c for c in self.checks if c.status == WARN)

    def format(self) -> str:
        """The report as a block of lines, for a runner to print."""
        marks = {PASS: "ok  ", WARN: "WARN", FAIL: "FAIL"}
        verdict = "passes" if self.ok else f"FAILS ({len(self.failures)} problem(s))"
        lines = [f"Checking {self.root} against the {self.pathway} pathway: {verdict}"]
        for check in self.checks:
            lines.append(f"  [{marks[check.status]}] {check.name}: {check.detail}")
            for item in check.items[:MAX_ITEMS_SHOWN]:
                lines.append(f"           - {item}")
            if len(check.items) > MAX_ITEMS_SHOWN:
                lines.append(f"           ... and {len(check.items) - MAX_ITEMS_SHOWN} more")
        return "\n".join(lines)


def check_participants_file(
    root: paths.StorePath,
    *,
    required_columns: tuple[str, ...],
    file_required: bool,
    filesystem=None,
):
    """The participants-file checks every pathway runs, and the frame if it read.

    Parameters
    ----------
    root : Path or str
        Dataset root.
    required_columns : tuple of str
        The columns this pathway cannot work without. Everything else in the
        file is the owner's and is not checked here.
    file_required : bool
        Whether the pathway needs the file at all. Where the folders already
        say whose each recording is (Axivity's ``sub-*``), a missing file is a
        ``pass`` that says what is lost -- grouping and labels -- and nothing
        more.
    filesystem : pyarrow.fs.FileSystem, optional
        For a bucket root.

    Returns
    -------
    tuple of (list of Check, pandas.DataFrame or None)
        The checks, and the table when it was read and conforms (``None``
        otherwise), so a pathway can go on to check its values without a
        second read.
    """
    name = "participants file"
    try:
        frame = participants_table.read_participants(root, filesystem=filesystem)
    except FileNotFoundError as exc:
        if file_required:
            return [Check(name, FAIL, f"{exc} This pathway needs it: {list(required_columns)}.")], None
        return [
            Check(
                name,
                PASS,
                "none supplied. Processing does not need one; grouping and labels do.",
            )
        ], None
    except ValueError as exc:
        return [Check(name, FAIL, str(exc))], None

    checks: list[Check] = []
    problems = participants_table.check_participants(frame)
    if problems:
        checks.append(
            Check(name, FAIL, "does not conform to the participants contract.", tuple(problems))
        )
        frame = None
    else:
        checks.append(Check(name, PASS, f"{len(frame)} row(s), conformant."))

    if frame is not None:
        missing = tuple(c for c in required_columns if c not in frame.columns)
        if missing:
            checks.append(
                Check(
                    "participants columns",
                    FAIL,
                    f"this pathway needs {list(required_columns)}; missing:",
                    missing,
                )
            )
            frame = None
        elif required_columns:
            checks.append(
                Check("participants columns", PASS, f"has {list(required_columns)}.")
            )
    return checks, frame


__all__ = [
    "FAIL",
    "MAX_ITEMS_SHOWN",
    "PASS",
    "STATUSES",
    "WARN",
    "Check",
    "ComplianceReport",
    "check_participants_file",
]
