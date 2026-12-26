"""The table of the controls' windows: dated spans of the matched controls' lives that an analysis reads apart.

Nothing is known to have happened to a matched control, so a detector's alarms on them say how often it alarms without a
cause. Some stretches of a control's life may still set it off: the weeks after they changed job, the weeks before an
exam. This table holds such stretches, each **window** under the name of its kind, so that an evaluation can ask whether
the detector alarms more inside them.

It is ``splits/<split>_control_windows.parquet`` (``split_files.windows_file``), beside the matched sets whose controls
it describes, one row per window:

==================  ====================================================================================
``participant_id``  the control, text
``name``            the kind of window, one of those the table declares
``window_start``    the window's first day, a date at midnight
``window_end``      its last day, a date at midnight; both days are in the window
==================  ====================================================================================

**What the file declares** (:class:`ControlWindows`): for each name, the rule its windows are read by, what they are,
and the labellings whose matched controls they are of. The rules (:data:`RULES`):

- ``false_alarms``: the false alarms inside the windows are compared with those outside them;
- ``within_person``: the alarms on the windows' days are compared with those on the same person's other days, as the
  days before a case's record are with the case's other days. Two windows of one person and one such name do not
  overlap, so no day is read twice;
- ``left_out``: read by no comparison of their own. A ``within_person`` name may name them (``left_out``), and is then
  read a second time, against the person's other days outside them.

For example, ``before_exam`` (``within_person``) holds the 30 days before each exam that no other exam came shortly
before, and ``near_exam`` (``left_out``) the days from 30 before every exam to the exam's own. Person B sat exams on 10
and 20 June 2024, so the table holds ``("B", "before_exam", 11 May, 9 June)``, ``("B", "near_exam", 11 May, 10 June)``
and ``("B", "near_exam", 21 May, 20 June)``. The 30 days before the first exam are compared with all of Person B's other
days, and then with those not shortly before an exam.

The gate (:func:`assert_control_windows`) holds the rows to what the file declares. A declared name may have no row:
nobody had such a window. How a window is found, and how long it is, is the study's, said in the name's description.

**It belongs to one split**, as the table of the controls' care does (``outcomes.control_care``): the file records the
split's name, the fingerprint of who is in which set (``assignment_hash``) and that of the matched sets
(``matching_hash``), with its own rows' fingerprint (:func:`control_windows_version`). :func:`read_control_windows`
refuses a table written for another split or other matched sets, and one whose rows changed after they were written. It
is no part of the freeze: the split's record does not name it, so writing one moves no fingerprint of the split.

:func:`write_control_windows` is its one writer. Reading it reads no result of a model: it holds dates in people's
lives, as the label files do.
"""

from __future__ import annotations

import dataclasses
import hashlib
import typing as t

import pandas as pd

from riseup.preprocessing import schema
from riseup.preprocessing.io import paths
from riseup.preprocessing.outcomes import _split_tables, split_files

__all__ = [
    "FALSE_ALARMS",
    "LEFT_OUT",
    "RECORD_METADATA_KEY",
    "RULES",
    "WINDOW_COLUMNS",
    "WITHIN_PERSON",
    "ControlWindows",
    "ControlWindowsTable",
    "assert_control_windows",
    "control_windows_version",
    "read_control_windows",
    "write_control_windows",
]

#: The table's columns, in order.
WINDOW_COLUMNS: tuple[str, ...] = ("participant_id", "name", "window_start", "window_end")
_DATES: tuple[str, ...] = WINDOW_COLUMNS[2:]

#: The rule of windows whose false alarms are compared with those outside them.
FALSE_ALARMS: str = "false_alarms"
#: The rule of windows whose days are compared with the same person's other days.
WITHIN_PERSON: str = "within_person"
#: The rule of windows a ``within_person`` name leaves out of the days its second comparison is made with.
LEFT_OUT: str = "left_out"
#: The rules a name's windows may be read by (module docstring).
RULES: tuple[str, ...] = (FALSE_ALARMS, WITHIN_PERSON, LEFT_OUT)

#: The parquet metadata key under which the writer records what the table declares and the split it was written for.
RECORD_METADATA_KEY: bytes = b"riseup.control_windows"


@dataclasses.dataclass(frozen=True)
class ControlWindows:
    """One kind of window, as the table declares it.

    Attributes
    ----------
    rule : str
        How the windows are read, one of :data:`RULES`.
    description : str
        What they are, in words: the records they are found from, their first and last day.
    labellings : tuple of str
        The labellings whose matched controls they are of.
    left_out : str or None
        For a ``within_person`` name, the ``left_out`` name whose windows its second comparison leaves out; ``None``
        for a name compared once, and for any other rule.
    """

    rule: str
    description: str
    labellings: tuple[str, ...]
    left_out: str | None = None

    def __post_init__(self) -> None:
        if self.rule not in RULES:
            raise ValueError(f"the rule windows are read by is one of {list(RULES)}, got {self.rule!r}")
        names = _split_tables.checked_labellings(self.description, self.labellings, "a kind of window")
        if self.left_out is not None:
            if self.rule != WITHIN_PERSON:
                raise ValueError(f"only {WITHIN_PERSON!r} windows are read a second time without the windows left_out "
                                 f"names; these are read by {self.rule!r}, got left_out={self.left_out!r}")
            if not isinstance(self.left_out, str) or not schema.ID_PATTERN.fullmatch(self.left_out):
                raise ValueError(f"left_out names one kind of window of the table, got {self.left_out!r}")
        object.__setattr__(self, "labellings", names)

    def to_dict(self) -> dict[str, t.Any]:
        return {"rule": self.rule, "description": self.description, "labellings": sorted(self.labellings),
                "left_out": self.left_out}


@dataclasses.dataclass(frozen=True)
class ControlWindowsTable:
    """The table as read through its gate.

    Attributes
    ----------
    rows : pandas.DataFrame
        :data:`WINDOW_COLUMNS`, sorted.
    windows : dict
        ``{name: ControlWindows}``, as the file declares them.
    version : str
        :func:`control_windows_version` of the rows.
    split, assignment_hash, matching_hash : str
        The split it was written for, and its fingerprints.
    source : dict
        What the study recorded of how it built the table (:func:`write_control_windows`'s ``source``), carried and
        never interpreted.
    controls : dict
        ``{labelling: MultiIndex of (set_id, participant_id)}``: the controls of the matched sets of each labelling a
        name covers.
    """

    rows: pd.DataFrame
    windows: dict[str, ControlWindows]
    version: str
    split: str
    assignment_hash: str
    matching_hash: str
    source: dict[str, t.Any]
    controls: dict[str, pd.MultiIndex]

    def of(self, labelling: str, names: t.Iterable[str]) -> pd.DataFrame:
        """The windows a reading of one labelling's controls needs: those of ``names``, and those they leave out.

        Parameters
        ----------
        labelling : str
            The labelling whose matched controls are read.
        names : iterable of str
            The names read, each of rule ``false_alarms`` or ``within_person``.

        Returns
        -------
        pandas.DataFrame
            :data:`WINDOW_COLUMNS`, sorted: the rows of ``names`` and of each one's ``left_out``, of the labelling's
            controls.

        Raises
        ------
        ValueError
            No name; one the table does not hold, or not for this labelling; one of rule ``left_out``, which another
            name uses and which has no reading of its own.
        """
        names = list(names)
        if not names:
            raise ValueError("no kind of window is named")
        wanted = []
        for name in names:
            held = self.windows.get(name)
            if held is None or labelling not in held.labellings:
                known = sorted(n for n, w in self.windows.items() if labelling in w.labellings and w.rule != LEFT_OUT)
                raise ValueError(f"the table of split {self.split!r} holds no {name!r} windows of the controls of "
                                 f"{labelling!r}: it holds {known}")
            if held.rule == LEFT_OUT:
                used = sorted(n for n, w in self.windows.items() if w.left_out == name)
                raise ValueError(f"{name!r} is of rule {LEFT_OUT!r}: its windows are left out of what {used} "
                                 "are compared with, and are not read by themselves")
            wanted += [name] if held.left_out is None else [name, held.left_out]
        people = set(self.controls[labelling].get_level_values("participant_id"))
        mine = self.rows["name"].isin(wanted) & self.rows["participant_id"].isin(people)
        return self.rows.loc[mine.to_numpy(dtype=bool)].reset_index(drop=True)


def _check_declared(windows: t.Mapping[str, ControlWindows], where: str) -> None:
    """What a table declares, taken together: the names, and that each ``left_out`` names windows that can be left
    out."""
    bad = [n for n in windows if not isinstance(n, str) or not schema.ID_PATTERN.fullmatch(n)]
    if not windows or bad:
        raise ValueError(f"{where}: it declares at least one kind of window, each named with "
                         f"{schema.ID_PATTERN.pattern}; got {bad or 'none'}")
    for name, declared in windows.items():
        if declared.left_out is None:
            continue
        other = windows.get(declared.left_out)
        if other is None or other.rule != LEFT_OUT:
            raise ValueError(f"{where}: {name!r} leaves out {declared.left_out!r}, which the table "
                             + ("does not declare" if other is None else f"declares of rule {other.rule!r}")
                             + f": left_out names windows of rule {LEFT_OUT!r}")
        lacking = sorted(set(declared.labellings) - set(other.labellings))
        if lacking:
            raise ValueError(f"{where}: {name!r} leaves out {declared.left_out!r}, which does not cover the controls of "
                             f"{lacking}: their second comparison would leave out nothing")


def assert_control_windows(frame: pd.DataFrame, *, windows: t.Mapping[str, ControlWindows],
                           matched_sets: pd.DataFrame, where: str = "the table of the controls' windows") -> None:
    """Assert that a frame holds windows of the matched controls, each of a kind the table declares.

    Parameters
    ----------
    frame : pandas.DataFrame
        :data:`WINDOW_COLUMNS`, in order.
    windows : mapping
        ``{name: ControlWindows}``: what the table declares.
    matched_sets : pandas.DataFrame
        The split's matched sets (``split_files.read_matched_sets``).
    where : str
        Used in every message.

    Raises
    ------
    ValueError
        Other columns; no kind of window declared, or one whose name is not an identifier; a ``left_out`` that names
        no windows of rule ``left_out``, or windows that do not cover the same labellings; a labelling no matched set
        is of; a missing value; an identifier that is not one; a row of a name not declared; a date that is not a date
        at midnight without a time zone; a window that ends before it starts; a row twice; a window of anyone but a
        control of a matched set of its name's labellings; two windows of one person and one ``within_person`` name
        that overlap.
    """
    if tuple(frame.columns) != WINDOW_COLUMNS:
        raise ValueError(f"{where}: the columns are {list(frame.columns)}, and the table holds exactly "
                         f"{list(WINDOW_COLUMNS)}")
    _check_declared(windows, where)
    held = _split_tables.controls(matched_sets, (x for w in windows.values() for x in w.labellings), where)
    if frame.empty:
        return
    nulls = [c for c in WINDOW_COLUMNS if frame[c].isna().any()]
    if nulls:
        raise ValueError(f"{where}: missing values in {nulls}: every window has its person, its name and its two dates")
    pid = frame["participant_id"].astype("string")
    if not pid.str.fullmatch(schema.ID_PATTERN.pattern).all():
        raise ValueError(f"{where}: a participant_id is not an identifier ({schema.ID_PATTERN.pattern})")
    name = frame["name"].astype(str)
    unknown = sorted(set(name) - set(windows))
    if unknown:
        raise ValueError(f"{where}: rows of {unknown}, which the table does not declare ({sorted(windows)})")
    for column in _DATES:
        if not pd.api.types.is_datetime64_dtype(frame[column]):
            raise ValueError(f"{where}: {column} is {frame[column].dtype}, and the table's dates are datetimes without "
                             "a time zone")
        if (frame[column] != frame[column].dt.normalize()).any():
            raise ValueError(f"{where}: {column} holds a time of day; the table's dates are days, at midnight")
    backwards = int((frame["window_end"] < frame["window_start"]).sum())
    if backwards:
        raise ValueError(f"{where}: {backwards} windows end before they start")
    twice = int(frame.duplicated().sum())
    if twice:
        raise ValueError(f"{where}: {twice} rows appear twice: one row per window")
    for kind, declared in sorted(windows.items()):
        mine = (name == kind).to_numpy(dtype=bool)
        people = {p for labelling in declared.labellings for p in held[labelling].get_level_values("participant_id")}
        others = int((~pid[mine].isin(people)).sum())
        if others:
            raise ValueError(f"{where}: {others} of the {int(mine.sum())} {kind!r} windows are of nobody among the "
                             f"controls of the matched sets of {sorted(declared.labellings)}")
        if declared.rule != WITHIN_PERSON:
            continue
        own = pd.DataFrame({"pid": pid[mine], "start": frame.loc[mine, "window_start"],
                            "end": frame.loc[mine, "window_end"]}).sort_values(["pid", "start"], kind="stable")
        # In order of their first day, windows none of which meets the next are all apart.
        before = own.shift()
        overlap = int(((own["pid"] == before["pid"]).fillna(False) & (own["start"] <= before["end"])).sum())
        if overlap:
            raise ValueError(f"{where}: {overlap} {kind!r} windows overlap another of the same person: a day would be "
                             "read twice")


def _typed(frame: pd.DataFrame) -> pd.DataFrame:
    """The columns in their stored types and the rows sorted, where they can be: the gate says what cannot."""
    out = frame.reset_index(drop=True).copy()
    for column in ("participant_id", "name"):
        if column in out:
            out[column] = out[column].astype("string")
    for column in _DATES:
        if column in out and (out.empty or pd.api.types.is_datetime64_dtype(out[column])):
            out[column] = out[column].astype("datetime64[ns]")
    if set(WINDOW_COLUMNS) <= set(out.columns) and all(pd.api.types.is_datetime64_dtype(out[c]) for c in _DATES):
        out = out.sort_values(["name", "participant_id", *_DATES], kind="stable").reset_index(drop=True)
    return out


def control_windows_version(frame: pd.DataFrame) -> str:
    """``"sha256:<16 hex>"`` of the rows, sorted, their dates as ``YYYY-MM-DD``, so a reordering or another way of
    storing a date keeps it and an edit changes it."""
    f = pd.DataFrame({c: frame[c].astype("string") for c in ("participant_id", "name")})
    for column in _DATES:
        f[column] = pd.to_datetime(frame[column]).dt.strftime("%Y-%m-%d").astype("string")
    text = f.sort_values(["name", "participant_id", *_DATES], kind="stable").to_csv(index=False, lineterminator="\n")
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _where(name: str) -> str:
    return f"{split_files.SPLITS_DIRNAME}/{split_files.windows_file(name)}"


def write_control_windows(root: paths.StorePath, frozen: split_files.FrozenSplit, frame: pd.DataFrame, *,
                          windows: t.Mapping[str, ControlWindows], source: t.Mapping[str, t.Any] | None = None,
                          filesystem=None, overwrite: bool = False, dry_run: bool = False) -> str:
    """Write a frozen split's table of its controls' windows, checked against its matched sets. The one writer.

    Writing the same table again (the same rows, declarations and split) writes nothing.

    Parameters
    ----------
    root : Path or str
        The dataset root, local or ``gs://`` (with ``filesystem``).
    frozen : split_files.FrozenSplit
        The split, read from the same root (``split_files.read_frozen_split``), frozen with its matched sets.
    frame : pandas.DataFrame
        The rows (:data:`WINDOW_COLUMNS`), in any order; gated before a byte is written
        (:func:`assert_control_windows`). May be empty, where nobody had a window of the kinds declared.
    windows : mapping
        ``{name: ControlWindows}``, recorded in the file.
    source : mapping, optional
        What the study records of how it built the table (its settings' fingerprints, the tables it read): carried in
        the file, never interpreted.
    filesystem : pyarrow.fs.FileSystem, optional
    overwrite : bool
        Replace a table that differs.
    dry_run : bool
        Check, and write nothing.

    Returns
    -------
    str
        :func:`control_windows_version` of the rows.

    Raises
    ------
    FileNotFoundError, split_files.MatchedSetsNotFrozen, ValueError
        The split's matched sets are missing, not frozen or changed (``split_files.read_matched_sets``); rows the gate
        refuses; a ``source`` that is not JSON; a cloud ``root`` without ``filesystem``.
    FileExistsError
        A table that differs exists and ``overwrite`` is not set.
    """
    root = paths.location(root, filesystem)
    where = _where(frozen.name)
    source = _split_tables.plain_source(source, where)
    sets = split_files.read_matched_sets(frozen, root, filesystem=filesystem)
    rows = _typed(frame)
    assert_control_windows(rows, windows=windows, matched_sets=sets, where=where)
    record = {"version": control_windows_version(rows), "source": source,
              "windows": {name: windows[name].to_dict() for name in sorted(windows)}}
    return _split_tables.write(root, frozen, rows, file=split_files.windows_file(frozen.name), key=RECORD_METADATA_KEY,
                               record=record, filesystem=filesystem, overwrite=overwrite, dry_run=dry_run,
                               held_version=lambda: read_control_windows(root, frozen, filesystem=filesystem).version)


def read_control_windows(root: paths.StorePath, frozen: split_files.FrozenSplit, *, filesystem=None,
                         byte_budget: int | None = None, force_full_read: bool = False) -> ControlWindowsTable:
    """Read a frozen split's table of its controls' windows through its gate, against the split it was written for.

    Parameters
    ----------
    root : Path or str
        The dataset root, local or ``gs://`` (with ``filesystem``).
    frozen : split_files.FrozenSplit
        The split, read from the same root (``split_files.read_frozen_split``).
    filesystem, byte_budget, force_full_read
        As ``split_files.read_matched_sets``.

    Raises
    ------
    FileNotFoundError
        The split has no such table, or no matched sets.
    ValueError
        The matched sets not frozen, or changed; over the byte budget (``io.budget.OverBudget``); a file this module
        did not write; a table written for another split, other sets or other matched sets; rows the gate refuses, or
        that changed after they were written; a cloud ``root`` without ``filesystem``.
    """
    root = paths.location(root, filesystem)
    where = _where(frozen.name)
    stored, record, sets = _split_tables.read(
        root, frozen, file=split_files.windows_file(frozen.name), key=RECORD_METADATA_KEY,
        what="table of its controls' windows", writer="outcomes.control_windows.write_control_windows",
        filesystem=filesystem, byte_budget=byte_budget, force_full_read=force_full_read)
    windows = {name: ControlWindows(w["rule"], w["description"], tuple(w["labellings"]), w["left_out"])
               for name, w in record["windows"].items()}
    rows = _typed(stored)
    assert_control_windows(rows, windows=windows, matched_sets=sets, where=where)
    version = control_windows_version(rows)
    _split_tables.check_version(version, record, where)
    held = _split_tables.controls(sets, (x for w in windows.values() for x in w.labellings), where)
    return ControlWindowsTable(rows=rows, windows=windows, version=version, source=dict(record["source"]),
                               controls=held, **_split_tables.split_codes(frozen))
