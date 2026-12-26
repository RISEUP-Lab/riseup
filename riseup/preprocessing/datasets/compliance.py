"""The input gate -- one report shape for every pathway's ``check_root``.

The canonical tables have conformance gates on the way **out** (``schema.py``).
This is the gate on the way **in**: before a device pathway reads a byte of
signal, its ``check_root(root)`` answers *"is this root what the pathway
needs?"* from listings, file headers and the participants file alone, and says
exactly what is wrong where it is not.

Each raw-sensor adapter owns its own ``check_root`` in
``datasets/<name>/compliance.py``, because what a root must contain is a fact
about that device's format. What they share is defined here, once: the report
type, the check of ``dataset_description.json``
(:func:`check_dataset_description`) and the participants-file check every
pathway runs. A vendor pathway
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
import json
from pathlib import Path

from riseup.preprocessing import provenance
from riseup.preprocessing.io import canonical
from riseup.preprocessing.io import paths
from riseup.preprocessing.tables import participants as participants_table

PASS: str = "pass"
WARN: str = "warn"
FAIL: str = "fail"
STATUSES: tuple[str, ...] = (PASS, WARN, FAIL)

#: How many named items :meth:`ComplianceReport.format` prints per check before
#: summarising the rest. Display only: the report itself keeps every item.
MAX_ITEMS_SHOWN: int = 10

#: The field of ``dataset_description.json`` that names the study: the study
#: half of every row's ``source`` (``provenance.compose_source``) and the cohort
#: every run records (``models.io.runs.require_cohort``).
ACRONYM_FIELD: str = "Acronym"

#: The field that says how the tables are stored, without which none is written
#: (``canonical.dataset_tabular_format``).
FORMAT_FIELD: str = "TabularFileFormat"

#: The fields :func:`check_dataset_description` requires: the format always, and
#: the ``Acronym`` unless the command is given the rows' ``source`` itself. The
#: dashboard's Dataset tab lists them as needed.
REQUIRED_DESCRIPTION_FIELDS: tuple[str, ...] = (ACRONYM_FIELD, FORMAT_FIELD)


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
        The name of what the root is checked against, e.g. ``"Empatica E4"``.
    root : str
        The root, as given.
    checks : tuple of Check
        In the order they were asked.
    adapter : bool, optional
        ``True`` (default) when ``pathway`` names an adapter, so the report's
        first line reads "Checking <root> against the Empatica E4 adapter";
        ``False`` for a report that checks the tables a folder already holds
        (``riseup.run.check_tables``, with ``pathway`` ``"canonical tables"``),
        whose first line reads "Checking the canonical tables of <root>".
    """

    pathway: str
    root: str
    checks: tuple[Check, ...]
    adapter: bool = True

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
        if self.adapter:
            lines = [f"Checking {self.root} against the {self.pathway} adapter: {verdict}"]
        else:
            lines = [f"Checking the {self.pathway} of {self.root}: {verdict}"]
        for check in self.checks:
            lines.append(f"  [{marks[check.status]}] {check.name}: {check.detail}")
            for item in check.items[:MAX_ITEMS_SHOWN]:
                lines.append(f"           - {item}")
            if len(check.items) > MAX_ITEMS_SHOWN:
                lines.append(f"           ... and {len(check.items) - MAX_ITEMS_SHOWN} more")
        return "\n".join(lines)


def check_dataset_description(
    root: str | Path, *, source: str | None = None, source_needed: bool = True
) -> list[Check]:
    """Check the dataset folder's ``dataset_description.json``, every problem at once.

    A device command needs two facts only the study can state, and would
    otherwise find out late that it lacks them: the format the tables are
    written in (``TabularFileFormat``), without which nothing is written, and
    the study's short name (``Acronym``), the first half of every row's
    ``source``, without which every participant fails after their signal has
    been read. A ``DeploymentRegime`` nobody recognises would be refused only
    by the first step that reads it. Every adapter's ``check_root`` runs this
    check first, so each of these is reported before any signal is read.

    Each rule is the reader's own, called here rather than restated:
    ``canonical.dataset_tabular_format`` for the format (one of
    ``canonical.SUPPORTED_FORMATS``), ``canonical.dataset_deployment_regime``
    for the regime (absent passes; a value that is not one of
    ``canonical.DEPLOYMENT_REGIMES`` fails), and ``provenance.compose_source``
    for the short name (a source can be composed from it).

    Parameters
    ----------
    root : str or Path
        The dataset folder, on a local disk.
    source : str, optional
        The ``source`` the command was given for every row (its
        ``--source``). Given, a missing or empty ``Acronym`` is not a problem,
        since no row needs it; ``None`` (default) or blank, it is a failure.
    source_needed : bool, optional
        ``True`` (default) for a command that writes rows, which needs a
        source. ``False`` for one that writes none (``riseup.run.eplus_materialize``,
        which indexes the recordings and has no ``--source``): a missing or
        empty ``Acronym`` is then a ``warn``, since the command that builds the
        tables will need one, or its ``--source``.

    Returns
    -------
    list of Check
        One ``pass`` naming what the file declares; or, for a file that is
        missing, unreadable or not one JSON object, one ``fail``; or one
        ``fail`` for each field that is missing or wrong, each naming the
        field and what to write (a ``warn`` for the ``Acronym`` where
        ``source_needed`` is ``False``). All are named
        ``dataset_description.json``, but for a ``root`` that does not exist
        or is not a folder: then one ``fail`` named ``dataset folder``, which
        says so, since there is no description to ask for.
    """
    name = canonical.DESCRIPTION_NAME
    path = Path(root) / name
    if not Path(root).exists():
        return [Check("dataset folder", FAIL, "does not exist. Check the path: give the dataset folder, the one "
                                              f"that holds {name} and sourcedata/.")]
    if not Path(root).is_dir():
        return [Check("dataset folder", FAIL, "is a file, not a folder. Give the dataset folder, the one that "
                                              f"holds {name} and sourcedata/.")]
    # A blank source is no source: the build refuses it as it refuses a missing one.
    source_given = source is not None and bool(source.strip())
    acronym_required = source_needed and not source_given
    example_fields = {FORMAT_FIELD: canonical.SUPPORTED_FORMATS[0]}
    if acronym_required:
        example_fields = {ACRONYM_FIELD: "mystudy", **example_fields}
    example = json.dumps(example_fields)

    if not path.is_file():
        needed = (
            "the study's short name and the format of the tables"
            if acronym_required
            else "the format of the tables"
        )
        return [
            Check(
                name,
                FAIL,
                f"not found in the dataset folder. Write one there declaring at least "
                f"{example}: {needed}.",
            )
        ]
    try:
        declared = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        return [Check(name, FAIL, f"could not be read: {exc}.")]
    except ValueError as exc:  # json.JSONDecodeError and UnicodeDecodeError both
        return [
            Check(
                name,
                FAIL,
                f"is not valid JSON ({exc}). Correct it: the file holds one object of "
                f"named fields, such as {example}.",
            )
        ]
    if not isinstance(declared, dict):
        return [
            Check(name, FAIL, f"does not hold one object of named fields, such as {example}.")
        ]

    problems: list[str] = []

    first, *others = canonical.SUPPORTED_FORMATS
    formats = f"{_shown(first)} (or {', '.join(_shown(f) for f in others)})"
    try:
        canonical.dataset_tabular_format(root)
    except ValueError:
        if declared.get(FORMAT_FIELD) is None:
            problems.append(
                "declares no TabularFileFormat, the format the tables are written in. "
                f"Add \"TabularFileFormat\": {formats}."
            )
        else:
            problems.append(
                f"TabularFileFormat is {_shown(declared[FORMAT_FIELD])}, not a format "
                f"the tables can be written in. Write {formats}."
            )

    acronym = canonical.dataset_acronym(root)
    # The build's own rule: a row's source is composed from the Acronym
    # (provenance.compose_source), and none can be composed from a blank one.
    no_acronym = provenance.compose_source(acronym, None) is None
    what = "declares no Acronym" if acronym is None else "has an empty Acronym"
    acronym_words = f"{what}: the study's short name, which begins the source column of every row."
    if no_acronym and acronym_required:
        problems.append(
            f"{acronym_words} Add one, such as \"Acronym\": \"mystudy\", or give the "
            "command the rows' source (--source)."
        )
    warnings: list[Check] = []
    if no_acronym and not source_needed:
        warnings.append(
            Check(
                name,
                WARN,
                f"{acronym_words} This command does not need one; the command that builds "
                "the tables will, or its --source. Add one, such as \"Acronym\": \"mystudy\".",
            )
        )

    try:
        canonical.dataset_deployment_regime(root)
    except ValueError:
        regimes = " or ".join(_shown(r) for r in canonical.DEPLOYMENT_REGIMES)
        problems.append(
            f"DeploymentRegime is {_shown(declared['DeploymentRegime'])}, not one RISE UP "
            f"knows. Write {regimes}, or leave the field out."
        )

    if problems:
        return [Check(name, FAIL, problem) for problem in problems] + warnings
    if warnings:
        return warnings

    shown = [
        f"{field} {_shown(declared[field])}"
        for field in (ACRONYM_FIELD, FORMAT_FIELD, "DeploymentRegime")
        if declared.get(field) is not None and not (field == ACRONYM_FIELD and no_acronym)
    ]
    detail = "declares " + (
        ", ".join(shown[:-1]) + " and " + shown[-1] if len(shown) > 1 else shown[0]
    )
    if no_acronym:
        detail += f"; no Acronym, so every row's source is the one given, {_shown(source)}"
    return [Check(name, PASS, detail + ".")]


def _shown(value) -> str:
    """A declared value as the file writes it: ``"parquet"``, ``42``, ``null``."""
    return json.dumps(value, ensure_ascii=False)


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

    Notes
    -----
    The file is checked as ``tables/participants.validate_participants_file``
    checks it (``read_and_check_participants``, the one sequence), so a date
    that a csv or tsv holds in another form, such as ``23/01/2024 11:00``, is
    reported with its rows and the way to write it, not as a column of the
    wrong type.
    """
    name = "participants file"
    try:
        frame, problems = participants_table.read_and_check_participants(root, filesystem=filesystem)
    except FileNotFoundError as exc:
        if file_required:
            return [Check(name, FAIL, f"{exc} This adapter needs it, with the column(s) {', '.join(required_columns)}.")], None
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
    if problems:
        checks.append(
            Check(name, FAIL, "breaks the rules of a participants file:", tuple(problems))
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
                    f"this adapter needs {', '.join(required_columns)}; missing:",
                    missing,
                )
            )
            frame = None
        elif required_columns:
            checks.append(
                Check("participants columns", PASS, f"has {', '.join(required_columns)}.")
            )
    return checks, frame


__all__ = [
    "ACRONYM_FIELD",
    "FAIL",
    "FORMAT_FIELD",
    "MAX_ITEMS_SHOWN",
    "PASS",
    "REQUIRED_DESCRIPTION_FIELDS",
    "STATUSES",
    "WARN",
    "Check",
    "ComplianceReport",
    "check_dataset_description",
    "check_participants_file",
]
