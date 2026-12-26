"""The table of the controls' care: what is known of each matched control's care before the start they are matched to.

A split's matched sets (``splits/<split>_matching.parquet``) compare each case with controls of the same age, sex and so
on, but cases may have more care on record than their controls before anything is recorded: more visits, more
medication. An analysis that asks whether the difference matters reads the controls apart by their care, and this table
is where it finds it. Each **characteristic** (``visit_days``, the days with a visit, say) is measured over one period
before the set's start, the same for the whole table; which period, and from which records, is the study's, said in the
characteristic's description. A control matched to two starts has a row for each, since the period before each is its
own.

It is ``splits/<split>_control_care.parquet`` (``split_files.care_file``), beside the matched sets it describes, long,
one row per matched set, control and characteristic:

==================  ====================================================================================
``set_id``          the matched set (``int64``), as the matched sets number it
``participant_id``  the control, text
``name``            the characteristic, one of those the table declares
``value``           ``float64``, finite: 1 or 0 for a ``yes_no`` characteristic, the number for a ``number``
==================  ====================================================================================

For example, Person B is the control of set 1, whose start is in March 2023, and of set 2, whose start is in June 2024;
with 2 visit days in the year before the first and 9 in the year before the second, the table holds
``(1, "B", "visit_days", 2.0)`` and ``(2, "B", "visit_days", 9.0)``.

**What the file declares** (:class:`Characteristic`): each characteristic's kind, what it is, and the labellings whose
matched sets it covers, since one condition's sets may need a characteristic another's do not. The gate
(:func:`assert_control_care`) holds the rows to it: a characteristic has exactly one value for every control of every
matched set of its labellings, and for no other. A control whose care is not known is refused, never read as one
without it.

**It belongs to one split.** The file records the split's name, the fingerprint of who is in which set
(``assignment_hash``) and that of the matched sets (``matching_hash``), with its own rows' fingerprint
(:func:`control_care_version`). :func:`read_control_care` refuses a table written for another split or other matched
sets, and one whose rows changed after they were written. It is no part of the freeze: the split's record does not name
it, so writing one moves no fingerprint of the split.

:func:`write_control_care` is its one writer. Reading it reads no result of a model: it holds characteristics of
people, as the participants file does.
"""

from __future__ import annotations

import dataclasses
import hashlib
import typing as t

import numpy as np
import pandas as pd

from riseup.preprocessing import schema
from riseup.preprocessing.io import paths
from riseup.preprocessing.outcomes import _split_tables, split_files

__all__ = [
    "CARE_COLUMNS",
    "KINDS",
    "NUMBER",
    "RECORD_METADATA_KEY",
    "RULES",
    "YES_NO",
    "Characteristic",
    "ControlCare",
    "assert_control_care",
    "control_care_version",
    "read_control_care",
    "write_control_care",
]

#: The table's columns, in order.
CARE_COLUMNS: tuple[str, ...] = ("set_id", "participant_id", "name", "value")
_KEY: list[str] = _split_tables.MEMBER_KEY

#: A characteristic that is true or false of a control, stored as 1 and 0.
YES_NO: str = "yes_no"
#: A characteristic that is a number.
NUMBER: str = "number"
#: The kinds a characteristic may have.
KINDS: tuple[str, ...] = (YES_NO, NUMBER)

#: How a reading may split the controls by a characteristic, and the kind each rule reads: ``yes_no``, those with it
#: and those without; ``thirds``, by thirds of its value (``analysis.novelty.groups`` makes the groups).
RULES: dict[str, str] = {"yes_no": YES_NO, "thirds": NUMBER}

#: The parquet metadata key under which the writer records what the table declares and the split it was written for.
RECORD_METADATA_KEY: bytes = b"riseup.control_care"


@dataclasses.dataclass(frozen=True)
class Characteristic:
    """One characteristic of the controls' care, as the table declares it.

    Attributes
    ----------
    kind : str
        :data:`YES_NO` or :data:`NUMBER`.
    description : str
        What it is: the records it is read from and the period it is measured over, in words.
    labellings : tuple of str
        The labellings whose matched sets it covers: every control of each has a value.
    """

    kind: str
    description: str
    labellings: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"a characteristic's kind is one of {list(KINDS)}, got {self.kind!r}")
        names = _split_tables.checked_labellings(self.description, self.labellings, "a characteristic")
        object.__setattr__(self, "labellings", names)

    def to_dict(self) -> dict[str, t.Any]:
        return {"kind": self.kind, "description": self.description, "labellings": sorted(self.labellings)}


@dataclasses.dataclass(frozen=True)
class ControlCare:
    """The table as read through its gate.

    Attributes
    ----------
    rows : pandas.DataFrame
        :data:`CARE_COLUMNS`, sorted.
    characteristics : dict
        ``{name: Characteristic}``, as the file declares them.
    version : str
        :func:`control_care_version` of the rows.
    split, assignment_hash, matching_hash : str
        The split it was written for, and its fingerprints.
    source : dict
        What the study recorded of how it built the table (:func:`write_control_care`'s ``source``), carried and never
        interpreted.
    controls : dict
        ``{labelling: MultiIndex of (set_id, participant_id)}``: the controls of the matched sets of each labelling a
        characteristic covers.
    """

    rows: pd.DataFrame
    characteristics: dict[str, Characteristic]
    version: str
    split: str
    assignment_hash: str
    matching_hash: str
    source: dict[str, t.Any]
    controls: dict[str, pd.MultiIndex]

    def of(self, labelling: str, rules: t.Mapping[str, str]) -> pd.DataFrame:
        """The characteristics a reading splits one labelling's controls by, one row per matched set and control.

        Parameters
        ----------
        labelling : str
            The labelling whose matched sets are read.
        rules : mapping
            ``{characteristic: rule}``, each rule one of :data:`RULES`.

        Returns
        -------
        pandas.DataFrame
            ``set_id``, ``participant_id`` and one column per characteristic, in the order ``rules`` names them:
            ``bool`` for a ``yes_no`` characteristic, ``float64`` for a number.

        Raises
        ------
        ValueError
            No characteristic named; one the table does not hold, or not for this labelling; a rule that does not
            exist, or that reads another kind.
        """
        if not rules:
            raise ValueError("no characteristic is named")
        out = None
        for name, rule in rules.items():
            held = self.characteristics.get(name)
            if held is None or labelling not in held.labellings:
                known = sorted(n for n, c in self.characteristics.items() if labelling in c.labellings)
                raise ValueError(f"the table of split {self.split!r} holds no {name!r} for the controls of "
                                 f"{labelling!r}: it holds {known}")
            if RULES.get(rule) != held.kind:
                raise ValueError(f"{name!r} is of kind {held.kind!r}, and the rule {rule!r} does not read it: "
                                 f"each rule reads one kind ({RULES})")
            mine = self.rows.loc[(self.rows["name"] == name).to_numpy(dtype=bool)]
            values = pd.Series(mine["value"].to_numpy(dtype="float64"), index=pd.MultiIndex.from_frame(mine[_KEY]))
            values = values.reindex(self.controls[labelling])
            if out is None:
                out = values.index.to_frame(index=False)
            out[name] = values.to_numpy() == 1.0 if held.kind == YES_NO else values.to_numpy()
        return out


def assert_control_care(frame: pd.DataFrame, *, characteristics: t.Mapping[str, Characteristic],
                        matched_sets: pd.DataFrame, where: str = "the table of the controls' care") -> None:
    """Assert that a frame gives every control of the matched sets one value of each characteristic, and nobody else.

    Parameters
    ----------
    frame : pandas.DataFrame
        :data:`CARE_COLUMNS`, in order.
    characteristics : mapping
        ``{name: Characteristic}``: what the table declares.
    matched_sets : pandas.DataFrame
        The split's matched sets (``split_files.read_matched_sets``).
    where : str
        Used in every message.

    Raises
    ------
    ValueError
        Other columns; a missing value; a ``set_id`` that is no whole number or an identifier that is not one; no
        characteristic declared, one whose name is not an identifier, or a row of one not declared; a labelling no
        matched set is of; a value that is not finite, or not 1 or 0 for a ``yes_no``; two rows of one control, set
        and characteristic; a control of the characteristic's matched sets without a row, or a row of anyone else.
    """
    if tuple(frame.columns) != CARE_COLUMNS:
        raise ValueError(f"{where}: the columns are {list(frame.columns)}, and the table holds exactly "
                         f"{list(CARE_COLUMNS)}")
    bad = [n for n in characteristics if not isinstance(n, str) or not schema.ID_PATTERN.fullmatch(n)]
    if not characteristics or bad:
        raise ValueError(f"{where}: it declares at least one characteristic, each named with "
                         f"{schema.ID_PATTERN.pattern}; got {bad or 'none'}")
    nulls = [c for c in CARE_COLUMNS if frame[c].isna().any()]
    if nulls:
        raise ValueError(f"{where}: missing values in {nulls}: a control whose care is not known is not one without it")
    if not pd.api.types.is_integer_dtype(frame["set_id"]):
        raise ValueError(f"{where}: set_id is {frame['set_id'].dtype}, and a matched set's number is whole")
    pid = frame["participant_id"].astype("string")
    if not pid.str.fullmatch(schema.ID_PATTERN.pattern).all():
        raise ValueError(f"{where}: a participant_id is not an identifier ({schema.ID_PATTERN.pattern})")
    name = frame["name"].astype(str)
    unknown = sorted(set(name) - set(characteristics))
    if unknown:
        raise ValueError(f"{where}: rows of {unknown}, which the table does not declare ({sorted(characteristics)})")
    if not pd.api.types.is_numeric_dtype(frame["value"]) or pd.api.types.is_bool_dtype(frame["value"]):
        raise ValueError(f"{where}: value is {frame['value'].dtype}, and every value is a number (1 or 0 for a yes_no)")
    value = frame["value"].to_numpy(dtype="float64")
    if not np.isfinite(value).all():
        raise ValueError(f"{where}: {int((~np.isfinite(value)).sum())} values are not finite")
    held = _split_tables.controls(matched_sets, (x for c in characteristics.values() for x in c.labellings), where)
    key = pd.MultiIndex.from_arrays([frame["set_id"].to_numpy(dtype="int64"), pid.to_numpy(dtype=object)], names=_KEY)
    for characteristic, declared in sorted(characteristics.items()):
        mine = (name == characteristic).to_numpy(dtype=bool)
        if declared.kind == YES_NO and not np.isin(value[mine], (0.0, 1.0)).all():
            raise ValueError(f"{where}: {characteristic!r} is a yes_no, and holds a value that is neither 1 nor 0")
        rows = key[mine]
        if rows.has_duplicates:
            raise ValueError(f"{where}: {int(rows.duplicated().sum())} rows of {characteristic!r} repeat a matched set "
                             "and control: each has one value")
        wanted = held[declared.labellings[0]]
        for labelling in declared.labellings[1:]:
            wanted = wanted.append(held[labelling])
        lacking, extra = int((~wanted.isin(rows)).sum()), int((~rows.isin(wanted)).sum())
        if lacking or extra:
            raise ValueError(f"{where}: {characteristic!r} covers the controls of the matched sets of "
                             f"{sorted(declared.labellings)}: {lacking} of the {len(wanted)} have no value, and {extra} "
                             "rows are of nobody among them")


def _typed(frame: pd.DataFrame) -> pd.DataFrame:
    """The columns in their stored types and the rows sorted, where they can be: the gate says what cannot."""
    out = frame.reset_index(drop=True).copy()
    for column, dtype in (("participant_id", "string"), ("name", "string"), ("value", "float64")):
        if column in out and not (column == "value" and (pd.api.types.is_bool_dtype(out[column])
                                                         or not pd.api.types.is_numeric_dtype(out[column])
                                                         or out[column].isna().any())):
            out[column] = out[column].astype(dtype)
    if set(CARE_COLUMNS) <= set(out.columns):
        out = out.sort_values(["name", "set_id", "participant_id"], kind="stable").reset_index(drop=True)
    return out


def control_care_version(frame: pd.DataFrame) -> str:
    """``"sha256:<16 hex>"`` of the rows, sorted, so a reordering keeps it and an edit changes it."""
    f = frame[list(CARE_COLUMNS)].astype({"participant_id": "string", "name": "string", "value": "float64"})
    f = f.sort_values(["name", "set_id", "participant_id"], kind="stable")
    text = f.to_csv(index=False, lineterminator="\n")
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _where(name: str) -> str:
    return f"{split_files.SPLITS_DIRNAME}/{split_files.care_file(name)}"


def write_control_care(root: paths.StorePath, frozen: split_files.FrozenSplit, frame: pd.DataFrame, *,
                       characteristics: t.Mapping[str, Characteristic], source: t.Mapping[str, t.Any] | None = None,
                       filesystem=None, overwrite: bool = False, dry_run: bool = False) -> str:
    """Write a frozen split's table of its controls' care, checked against its matched sets. The one writer.

    Writing the same table again (the same rows, characteristics and split) writes nothing.

    Parameters
    ----------
    root : Path or str
        The dataset root, local or ``gs://`` (with ``filesystem``).
    frozen : split_files.FrozenSplit
        The split, read from the same root (``split_files.read_frozen_split``), frozen with its matched sets.
    frame : pandas.DataFrame
        The rows (:data:`CARE_COLUMNS`), in any order; gated before a byte is written (:func:`assert_control_care`).
    characteristics : mapping
        ``{name: Characteristic}``, recorded in the file.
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
        :func:`control_care_version` of the rows.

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
    assert_control_care(rows, characteristics=characteristics, matched_sets=sets, where=where)
    record = {"version": control_care_version(rows), "source": source,
              "characteristics": {name: characteristics[name].to_dict() for name in sorted(characteristics)}}
    return _split_tables.write(root, frozen, rows, file=split_files.care_file(frozen.name), key=RECORD_METADATA_KEY,
                               record=record, filesystem=filesystem, overwrite=overwrite, dry_run=dry_run,
                               held_version=lambda: read_control_care(root, frozen, filesystem=filesystem).version)


def read_control_care(root: paths.StorePath, frozen: split_files.FrozenSplit, *, filesystem=None,
                      byte_budget: int | None = None, force_full_read: bool = False) -> ControlCare:
    """Read a frozen split's table of its controls' care through its gate, against the split it was written for.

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
        root, frozen, file=split_files.care_file(frozen.name), key=RECORD_METADATA_KEY,
        what="table of its controls' care", writer="outcomes.control_care.write_control_care", filesystem=filesystem,
        byte_budget=byte_budget, force_full_read=force_full_read)
    characteristics = {name: Characteristic(c["kind"], c["description"], tuple(c["labellings"]))
                       for name, c in record["characteristics"].items()}
    rows = _typed(stored)
    assert_control_care(rows, characteristics=characteristics, matched_sets=sets, where=where)
    version = control_care_version(rows)
    _split_tables.check_version(version, record, where)
    held = _split_tables.controls(sets, (x for c in characteristics.values() for x in c.labellings), where)
    return ControlCare(rows=rows, characteristics=characteristics, version=version, source=dict(record["source"]),
                       controls=held, **_split_tables.split_codes(frozen))
