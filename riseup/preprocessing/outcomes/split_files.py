"""Freeze and read a participant split: ``<root>/splits/<name>.parquet`` and its freeze record.

A study may draw its split once, with its own rules, and **freeze** it: the
file is never rewritten, and a different split is a new name (``my_split_v1``,
then ``my_split_v2``). Reading it rather than drawing one is the ``"frozen"``
strategy of ``outcomes/splits.py``, which holds the pure half; this module is
the I/O.

The file
--------
One row per participant, key ``participant_id``. ``pretrain_set``
(``splits.PRETRAIN_SET_COLUMN``) is ``pretrain_fit``, ``pretrain_select``,
``pretrain_held_out`` or null (in no set: a study's excluded participants). Who
is in which set (``splits.parts_from_frame``) is the split's identity.

``task_fold`` (``splits.TASK_FOLD_COLUMN``) is **recognised, and optional**: the outer
fold of each ``pretrain_held_out`` participant, for the downstream tasks'
cross-validation among the people held out from pre-training. Where present it
is checked: whole numbers, set on every ``pretrain_held_out`` row and on no
other, numbered from 0 with no fold empty. Who is in which fold has its own
fingerprint (``splits.fold_assignment_hash``).

``task_set`` (``splits.TASK_SET_COLUMN``) is **recognised, and optional**
too: each ``pretrain_held_out`` participant's part in the holdout, one of
``splits.TASK_SETS`` (``task_fit``, ``task_select``, ``task_evaluate``). Where
present it is checked: set on every ``pretrain_held_out`` row and on no other,
every value among the three, no task set empty; and, where the split has matched
sets, every matched set inside one task set. Who is in which task set has its
own fingerprint (``splits.subset_assignment_hash``). A split may **declare** a
two-set holdout in its freeze record (:data:`TASK_SETS_RECORD_KEY`,
``splits.TWO_TASK_SETS``): a development set (``task_select``) and an evaluation
set (``task_evaluate``), and nobody in ``task_fit``, for a study that fits
nothing across the people it scores. The gate accepts an empty ``task_fit``
only under the declaration, refuses a ``task_fit`` value under it, and holds
``task_fold`` to mirror the two sets (``splits.TWO_TASK_SET_FOLDS``: 1 the
development set, 0 the evaluation set), so matched sets read the same way.

Any other column rides along unchecked: a study's own columns (a status, an
availability count) are kept as written.

The freeze record
-----------------
``<name>.frozen.json`` (:func:`frozen_record_file`) records the freeze:
``split`` (the name), ``file``, ``assignment_hash`` (``splits.assignment_hash``
of the sets), ``fold_assignment_hash`` (or null), ``provenance`` (how it was
drawn) and ``frozen`` (when, UTC). :func:`freeze_split` writes it, and is the
one writer of a split. A split frozen before records were
named per split keeps its **legacy** record, ``_FROZEN.json``
(:data:`FROZEN_RECORD_FILENAME`), which names one split.
:func:`read_frozen_split` reads ``<name>.frozen.json`` first, then a
legacy record naming this split; it recomputes the hash and refuses a file
that disagrees, and refuses a split nobody froze unless asked.
A record may also hold :data:`FOLD_RECORD_KEY`; the folds are then checked the
same way. A record frozen before folds were fingerprinted holds none: it still
reads, and :attr:`FrozenSplit.folds_frozen` says so, so a consumer that needs
frozen folds (a downstream evaluation) can refuse it while pre-training, which
never reads the folds, is not affected. The task sets are the same:
:data:`SUBSET_RECORD_KEY` fingerprints them, :data:`SUBSETS_RECORD_KEY` says
where they came from (``{"from": "folds", "mapping": ...}``,
``{"from": "fractions", "fractions": ...}`` for task sets drawn person by person
from fractions of ``pretrain_held_out``, or ``{"from": "supplied"}``), and
:attr:`FrozenSplit.subsets_frozen` says whether the record holds them. A split
drawn from fractions alone has task sets and no outer folds.

**Adding task sets to a frozen split** moves no set, no fold and no matched
set, so :func:`freeze_split` allows it without ``overwrite``, legacy record
included: the record in force is carried forward whole with the two subset keys
added, and the previous one is kept beside it.
**Changing** task sets once frozen is refused on a split with
matched sets or a legacy record, and needs ``overwrite`` elsewhere: a
``task_evaluate`` changed after results exist would let a choice depend on it.

Matched sets
------------
``<name>_matching.parquet`` beside the split holds its matched sets
(``splits.MATCHED_SET_COLUMNS``): each case of a labelling and the
``pretrain_held_out`` controls it is compared with, and the dates each contributes. The record
fingerprints them under :data:`MATCHING_RECORD_KEY`
(``splits.matched_sets_hash``). :func:`read_matched_sets` checks the file
against that fingerprint and against the split itself: every member in
``pretrain_held_out``, every set inside one outer fold (and one task set), one case per
set (:func:`check_matched_sets`, the one definition). The optional column
``splits.MATCH_RULE_COLUMN`` says which rule drew a set's controls (the primary
rule, or a fallback), the same on every row of a set; it is kept and
fingerprinted where present. :func:`freeze_split` writes sets a study supplies,
after the same checks.

What the split was drawn from
-----------------------------
A study may record in its provenance the ``label_source_version`` of every
labelling it read the split's roles from (:data:`LABEL_VERSIONS_KEY`, a mapping
of labelling to version). :func:`check_label_versions` is the check a reader of
those labellings makes: a recorded labelling read at another version is
refused, since the split's roles were drawn on the one recorded.

Label files are named by labelling, not by split, so two splits drawn on
labellings of one name cannot share a root: the second study's writer would
replace the first's files under it. :func:`frozen_label_versions` reads what
every frozen split on a root was drawn on, from the records alone, and
:func:`refuse_named_labels` is the check a writer makes before its first write:
a labelling another split was frozen on is refused by name, whatever its
version, until that split's files are moved off the root.

Who froze a split
-----------------
A record this package writes carries :data:`FROZEN_BY_KEY` (:data:`FROZEN_BY`;
records written before :func:`freeze_split` reached this module carry a value
of :data:`FROZEN_BY_EARLIER`, and are the package's too). A split it did not
freeze -- the legacy ``_FROZEN.json``, or a record frozen with matched sets
before the marker existed (by a study's own scripts) -- is never overwritten
(:func:`frozen_by_package`).

Which participants a run reads
------------------------------
:func:`parts_for_store` turns a frozen split into the sets of one canonical
store. A store participant the file does not list is **refused**: the split
and the store then come from different builds, and quietly leaving someone out
of every set would read as a smaller cohort. A file participant the store does
not hold is simply not read. ``minimums`` filter on numeric columns of the
file (``{"my_column": 10}``): a participant below one, or with no value,
leaves their set and joins no other, so a filter never moves anyone between
sets.
"""

from __future__ import annotations

import dataclasses
import json
import typing as t

import pandas as pd

from riseup.preprocessing.outcomes import splits
from riseup.preprocessing import schema
from riseup.preprocessing.io import budget, paths

__all__ = [
    "FOLD_RECORD_KEY",
    "LABEL_VERSIONS_KEY",
    "MATCHING_RECORD_KEY",
    "TASK_SETS_RECORD_KEY",
    "FROZEN_RECORD_FILENAME",
    "FROZEN_RECORD_SUFFIX",
    "SPLITS_DIRNAME",
    "list_splits",
    "SUBSETS_FROM_FOLDS",
    "SUBSETS_FROM_FRACTIONS",
    "SUBSETS_RECORD_KEY",
    "SUBSETS_SUPPLIED",
    "SUBSET_RECORD_KEY",
    "FROZEN_BY",
    "FROZEN_BY_EARLIER",
    "FROZEN_BY_KEY",
    "FrozenSplit",
    "add_subsets",
    "check_label_versions",
    "check_matched_sets",
    "freeze_split",
    "frozen_by_package",
    "frozen_label_versions",
    "frozen_record_file",
    "matching_file",
    "parts_for_store",
    "read_frozen_split",
    "read_matched_sets",
    "record_file_in_force",
    "refuse_named_labels",
    "refuse_old_names",
    "subsets_from_frozen_folds",
]

#: Directory under a dataset root holding split files.
SPLITS_DIRNAME: str = "splits"

#: The legacy freeze record, inside :data:`SPLITS_DIRNAME`: one record naming one split.
#: Never written by a new freeze (a split frozen now gets its own
#: record); rewritten only when :func:`freeze_split` adds task sets to the split it
#: names, the previous record kept beside it as ``_FROZEN.<stamp>.json``.
FROZEN_RECORD_FILENAME: str = "_FROZEN.json"

#: The suffix of a split's own freeze record: ``splits/<name>.frozen.json``.
FROZEN_RECORD_SUFFIX: str = ".frozen.json"

#: The freeze record's key for the outer folds' fingerprint (``splits.fold_assignment_hash``).
FOLD_RECORD_KEY: str = "fold_assignment_hash"

#: The freeze record's key for the matched sets' fingerprint (``splits.matched_sets_hash``).
MATCHING_RECORD_KEY: str = "matching_hash"

#: The freeze record's key for the task sets' fingerprint (``splits.subset_assignment_hash``).
SUBSET_RECORD_KEY: str = "subset_assignment_hash"

#: The freeze record's key declaring the split's task sets (``splits.check_task_set_declaration``): absent, all
#: three must hold someone; ``["task_select", "task_evaluate"]``, a two-set holdout with ``task_fit`` empty.
TASK_SETS_RECORD_KEY: str = "task_sets"

#: The key of a freeze record's ``provenance`` holding ``{labelling: label_source_version}``: the labellings the
#: split's roles were read from, at the versions read (:func:`check_label_versions`).
LABEL_VERSIONS_KEY: str = "label_versions"

#: The freeze record's key saying where the task sets came from: ``{"from": SUBSETS_FROM_FOLDS,
#: "mapping": {subset: [fold, ...]}}``, ``{"from": SUBSETS_FROM_FRACTIONS, "fractions": {subset:
#: fraction}}`` or ``{"from": SUBSETS_SUPPLIED}``, with when they were frozen.
SUBSETS_RECORD_KEY: str = "subsets"

#: The task sets were made from the split's outer folds (``splits.subsets_from_folds``).
SUBSETS_FROM_FOLDS: str = "folds"

#: The task sets were drawn person by person from fractions of ``pretrain_held_out`` (``splits.draw_subsets``).
SUBSETS_FROM_FRACTIONS: str = "fractions"

#: The task sets came with the split file, as its owner wrote them.
SUBSETS_SUPPLIED: str = "supplied"

#: The freeze record's key saying who froze the split, and its value for this package: the
#: function that writes the record, named by its path.
FROZEN_BY_KEY: str = "frozen_by"
FROZEN_BY: str = "riseup.preprocessing.outcomes.split_files.freeze_split"

#: Earlier values of :data:`FROZEN_BY`, written by this package before :func:`freeze_split` moved
#: here from ``riseup.models.data.split_files``: a record carrying one is still the package's own.
#: Records are never rewritten to the current value, so an entry is never removed.
FROZEN_BY_EARLIER: tuple[str, ...] = ("riseup.models.data.split_files.freeze_split",)


def frozen_by_package(record: t.Mapping[str, t.Any], record_name: str) -> bool:
    """Whether a freeze record was written by this package, so it may be overwritten (``overwrite``).

    The legacy ``_FROZEN.json`` never was. A record carrying :data:`FROZEN_BY_KEY`
    says who wrote it: this package, when the value is :data:`FROZEN_BY` or one
    of :data:`FROZEN_BY_EARLIER`. One written before the marker existed was this
    package's unless it fingerprints matched sets, which the package did not
    write then (a study's own scripts froze such splits).
    """
    if record_name == FROZEN_RECORD_FILENAME:
        return False
    if FROZEN_BY_KEY in record:
        return record[FROZEN_BY_KEY] in (FROZEN_BY, *FROZEN_BY_EARLIER)
    return MATCHING_RECORD_KEY not in record


def list_splits(root: paths.StorePath, *, filesystem=None) -> list[str]:
    """The splits under ``splits/``, by name: each ``<name>.parquet`` that is not another's matched sets. Sorted.

    Reads the listing only, never a file; whether each is frozen and readable
    is :func:`read_frozen_split`'s question.
    """
    directory = paths.join(root, SPLITS_DIRNAME)
    if not paths.exists(directory, filesystem):
        return []
    files = {entry for entry, is_file in paths.list_dir(directory, filesystem) if is_file}
    return sorted(
        entry[: -len(".parquet")] for entry in files
        if entry.endswith(".parquet") and not any(
            entry == matching_file(other[: -len(".parquet")]) for other in files)
    )


def frozen_record_file(name: str) -> str:
    """The file name of split ``name``'s own freeze record, inside :data:`SPLITS_DIRNAME`."""
    return f"{name}{FROZEN_RECORD_SUFFIX}"


def matching_file(name: str) -> str:
    """The file name of split ``name``'s matched sets, inside :data:`SPLITS_DIRNAME`."""
    return f"{name}_matching.parquet"


@dataclasses.dataclass(frozen=True)
class FrozenSplit:
    """A split file as read and checked.

    Attributes
    ----------
    name : str
        The file's stem, e.g. ``"my_split"``.
    frame : pandas.DataFrame
        The file, one row per participant.
    parts : dict
        ``splits.parts_from_frame(frame)``.
    assignment_hash : str
        ``splits.assignment_hash(parts)``; equal to the record's when frozen.
    record : dict or None
        The freeze record (``<name>.frozen.json``, or the legacy
        ``_FROZEN.json``); ``None`` for a split read with ``allow_unfrozen``.
    record_file : str or None
        That record's file name inside ``splits/``, so a refusal names the
        record in force; ``None`` when ``record`` is.
    fold_assignment_hash : str or None
        ``splits.fold_assignment_hash`` of the file's outer folds; ``None``
        when the file has no ``task_fold`` column. Equal to the record's when
        the record holds one (:attr:`folds_frozen`).
    subset_assignment_hash : str or None
        ``splits.subset_assignment_hash`` of the file's task sets; ``None``
        when the file has no ``task_set`` column. Equal to the record's when
        the record holds one (:attr:`subsets_frozen`).
    """

    name: str
    frame: pd.DataFrame
    parts: dict[str, list[str]]
    assignment_hash: str
    record: dict | None
    fold_assignment_hash: str | None = None
    subset_assignment_hash: str | None = None
    record_file: str | None = None

    @property
    def folds_frozen(self) -> bool:
        """Whether the freeze record fingerprints the outer folds, so they cannot have changed since.

        ``False`` for an unfrozen split, a file with no folds, and a record
        frozen before folds were fingerprinted.
        """
        return self.record is not None and self.record.get(FOLD_RECORD_KEY) is not None

    @property
    def matching_frozen(self) -> bool:
        """Whether the freeze record fingerprints matched sets (:func:`read_matched_sets`)."""
        return self.record is not None and self.record.get(MATCHING_RECORD_KEY) is not None

    @property
    def subsets_frozen(self) -> bool:
        """Whether the freeze record fingerprints the task sets, so they cannot have changed since.

        ``False`` for an unfrozen split, a file with no task sets, and a record
        frozen before its task sets were added.
        """
        return self.record is not None and self.record.get(SUBSET_RECORD_KEY) is not None

    @property
    def declared_task_sets(self) -> tuple[str, ...]:
        """The task sets the freeze record declares (:data:`TASK_SETS_RECORD_KEY`): all three unless it declares a
        two-set holdout (``splits.TWO_TASK_SETS``). All three for a split read with no record."""
        return _declared(self.record)

    @property
    def task_sets(self) -> pd.Series:
        """``task_set`` per held-out participant, indexed by ``participant_id``.

        Raises
        ------
        KeyError
            When the file has no ``task_set`` column.
        """
        if splits.TASK_SET_COLUMN not in self.frame.columns:
            raise KeyError(f"splits/{self.name}.parquet has no {splits.TASK_SET_COLUMN} column")
        held_out = self.frame.loc[splits.in_set(self.frame, splits.PRETRAIN_HELD_OUT)]
        return held_out.set_index("participant_id")[splits.TASK_SET_COLUMN]

    @property
    def task_folds(self) -> pd.Series:
        """``task_fold`` per held-out participant, indexed by ``participant_id``.

        Raises
        ------
        KeyError
            When the file has no ``task_fold`` column.
        """
        if splits.TASK_FOLD_COLUMN not in self.frame.columns:
            raise KeyError(f"splits/{self.name}.parquet has no {splits.TASK_FOLD_COLUMN} column")
        held_out = self.frame.loc[splits.in_set(self.frame, splits.PRETRAIN_HELD_OUT)]
        return held_out.set_index("participant_id")[splits.TASK_FOLD_COLUMN]


def _read_parquet(path: paths.StorePath, filesystem) -> pd.DataFrame:
    if filesystem is None:
        return pd.read_parquet(path)
    import pyarrow.parquet as pq

    return pq.read_table(str(paths.fs_path(path, filesystem)), filesystem=filesystem).to_pandas()


def check_split_frame(frame: pd.DataFrame, *, where: str, task_sets: t.Iterable[str] | None = None) -> pd.DataFrame:
    """A split's frame as a reader checks it, refused naming ``where`` (the file it came from).

    The one gate of a split's rows: ``participant_id`` unique, path-safe and
    never missing; ``pretrain_set`` among :data:`splits.PRETRAIN_SETS` or missing;
    ``task_fold`` and ``task_set``, when present, numbering and naming every
    ``pretrain_held_out`` participant's part and nobody else's, each declared task
    set holding someone (``task_sets``: the freeze record's declaration,
    ``splits.check_task_set_declaration``; ``None``, all three). Under a two-set
    declaration ``task_set`` is required, and ``task_fold``, when present, mirrors it
    (``splits.TWO_TASK_SET_FOLDS``). A value of
    ``pretrain_set`` that is a token
    another tool writes for missing (``NA``, ``None``) is refused with the rule
    of a tsv or csv (``tables/participants.MISSING_RULE``). Returns the frame
    with its columns typed (``string``, ``Int64``).

    Raises
    ------
    ValueError
        The first problem, naming ``where``.
    """
    from riseup.preprocessing.tables import participants as participants_table

    refuse_old_names(frame, where)
    part = splits.PRETRAIN_SET_COLUMN
    missing = [c for c in ("participant_id", part) if c not in frame.columns]
    if missing:
        raise ValueError(f"{where} lacks the column(s) {missing}")
    for column in ("participant_id", part):
        if frame[column].dtype == object:
            frame[column] = frame[column].astype(schema.ID_DTYPE)
    ids = frame["participant_id"]
    if str(ids.dtype) != schema.ID_DTYPE or ids.isna().any():
        raise ValueError(f"{where}: participant_id must be a non-null string")
    if not ids.str.fullmatch(schema.ID_PATTERN.pattern).all():
        raise ValueError(f"{where}: a participant_id does not match {schema.ID_PATTERN.pattern}")
    if ids.duplicated().any():
        raise ValueError(f"{where}: {int(ids.duplicated().sum())} participant_id(s) appear twice")
    unknown = sorted(set(frame[part].dropna()) - set(splits.PRETRAIN_SETS))
    if unknown:
        rows = int(frame[part].isin(unknown).fillna(False).sum())
        tokens = set(unknown) & participants_table.MISSING_LOOKALIKES
        raise ValueError(f"{where}: {part} values {unknown} on {rows} row(s) are not among "
                         f"{list(splits.PRETRAIN_SETS)} or missing"
                         + (f" ({participants_table.MISSING_RULE}: write n/a, or leave the cell empty, for "
                            "a participant in no set)" if tokens else ""))
    declared = splits.check_task_set_declaration(task_sets)
    if splits.TASK_FOLD_COLUMN in frame.columns:
        frame[splits.TASK_FOLD_COLUMN] = _check_folds(frame, where)
    if splits.TASK_SET_COLUMN in frame.columns:
        frame[splits.TASK_SET_COLUMN] = _check_subsets(frame, where, declared)
    elif declared != splits.TASK_SETS:
        raise ValueError(f"{where} declares the task sets {list(declared)} and has no {splits.TASK_SET_COLUMN} column")
    if declared == splits.TWO_TASK_SETS and splits.TASK_FOLD_COLUMN in frame.columns:
        _check_two_set_folds(frame, where)
    return frame


def _declared(record: t.Mapping[str, t.Any] | None) -> tuple[str, ...]:
    """The task sets a freeze record declares; all three without a record or a declaration."""
    return splits.check_task_set_declaration(None if record is None else record.get(TASK_SETS_RECORD_KEY))


def _check_two_set_folds(frame: pd.DataFrame, where: str) -> None:
    """Refuse a two-set holdout whose ``task_fold`` does not mirror its ``task_set`` (``splits.TWO_TASK_SET_FOLDS``)."""
    held = splits.in_set(frame, splits.PRETRAIN_HELD_OUT)
    expected = frame.loc[held, splits.TASK_SET_COLUMN].astype(str).map(splits.TWO_TASK_SET_FOLDS)
    folds = frame.loc[held, splits.TASK_FOLD_COLUMN].astype("int64")
    wrong = int((folds.to_numpy() != expected.to_numpy(dtype="int64")).sum())
    if wrong:
        raise ValueError(f"{where}: a two-set holdout's {splits.TASK_FOLD_COLUMN} mirrors its "
                         f"{splits.TASK_SET_COLUMN} ({splits.TWO_TASK_SET_FOLDS}), and {wrong:,} participant(s) "
                         "disagree")


def refuse_old_names(frame: pd.DataFrame, where: str) -> None:
    """Refuse a split's frame that uses names RISE UP does not read, printing the names it reads in their place
    (``splits.OLD_SPLIT_NAMES``), the columns and the values listed apart.

    Such a column counts where the column RISE UP reads in its place is absent (``split`` beside ``pretrain_set`` is a
    study's own column, and rides along); such a value counts in RISE UP's columns. The gate refuses and never
    repairs.
    """
    names = splits.OLD_SPLIT_NAMES
    columns = (splits.PRETRAIN_SET_COLUMN, splits.TASK_SET_COLUMN, splits.TASK_FOLD_COLUMN)
    found = [name for name, new in names.items()
             if name in frame.columns and new not in frame.columns and new in columns]
    for column in (splits.PRETRAIN_SET_COLUMN, splits.TASK_SET_COLUMN):
        if column in frame.columns:
            held = set(frame[column].dropna().astype(str))
            found += sorted(name for name in held if name in names and names[name] not in columns)
    if found:
        def pairs(of_columns: bool) -> str:
            return ", ".join(f"{name} -> {new}" for name, new in names.items() if (new in columns) == of_columns)

        raise ValueError(f"{where} uses names RISE UP does not read: {found}. Columns: {pairs(True)}. "
                         f"Values: {pairs(False)}. Rename them in the file; nothing is renamed on reading.")


def _check_frame(frame: pd.DataFrame, name: str, task_sets: t.Iterable[str] | None = None) -> pd.DataFrame:
    """:func:`check_split_frame` of split ``name``'s own file, ``splits/<name>.parquet``."""
    return check_split_frame(frame, where=f"{SPLITS_DIRNAME}/{name}.parquet", task_sets=task_sets)


def _check_subsets(frame: pd.DataFrame, where: str, declared: tuple[str, ...] = splits.TASK_SETS) -> pd.Series:
    """``task_set`` as a string column, refused unless it names every held-out participant's part and nobody else's.

    Every value among the declared task sets (``declared``, all three by default), and every one of them holding
    someone: a holdout fits on one, chooses on another and scores the third; a declared two-set holdout chooses on
    one and scores the other, fitting nothing across the people it scores.
    """
    column = splits.TASK_SET_COLUMN
    subsets = frame[column].astype(schema.ID_DTYPE)
    present = subsets.notna().to_numpy(dtype=bool)
    in_held_out = splits.in_set(frame, splits.PRETRAIN_HELD_OUT)
    if (in_held_out & ~present).any():
        raise ValueError(f"{where}: {int((in_held_out & ~present).sum()):,} participant(s) in "
                         f"{splits.PRETRAIN_HELD_OUT} have no {column}; everyone held out from pre-training plays a "
                         "part in the holdout")
    if (~in_held_out & present).any():
        raise ValueError(f"{where}: {column} is set on {int((~in_held_out & present).sum()):,} "
                         f"participant(s) outside {splits.PRETRAIN_HELD_OUT}; the task sets cut the people held out "
                         "from pre-training and nothing else")
    unknown = sorted(set(subsets.dropna()) - set(declared))
    if unknown:
        raise ValueError(f"{where}: {column} values {unknown} are not among {list(declared)}"
                         + (" (the split declares a two-set holdout)" if declared == splits.TWO_TASK_SETS else ""))
    empty = [name for name in declared if not (subsets == name).any()]
    if empty:
        if declared == splits.TWO_TASK_SETS:
            raise ValueError(f"{where}: {column} holds nobody in {empty}; a two-set holdout chooses on task_select "
                             "and scores task_evaluate, so each needs people")
        raise ValueError(f"{where}: {column} holds nobody in {empty}; a holdout fits on task_fit, chooses on "
                         "task_select and scores task_evaluate, so each needs people (a split that fits nothing "
                         f"across the people it scores declares {list(splits.TWO_TASK_SETS)} in its freeze record, "
                         f"under {TASK_SETS_RECORD_KEY!r})")
    return subsets


def _check_folds(frame: pd.DataFrame, where: str) -> pd.Series:
    """``task_fold`` as ``Int64``, refused unless it numbers every held-out participant's fold and nobody else's.

    A float column of whole numbers is accepted: parquet written without
    pandas' metadata stores a nullable integer as a float, and the values are
    the same.
    """
    column = splits.TASK_FOLD_COLUMN
    folds = frame[column]
    present = folds.notna().to_numpy(dtype=bool)
    if present.any():
        values = folds[present]
        if not pd.api.types.is_numeric_dtype(values) or pd.api.types.is_bool_dtype(values):
            raise ValueError(f"{where}: {column} must hold whole numbers, not {folds.dtype}")
        if not (values.astype("float64") % 1 == 0).all():
            raise ValueError(f"{where}: {column} holds a value that is not a whole number")
        folds = pd.array(folds.astype("float64"), dtype="Int64")
    else:
        folds = pd.array([pd.NA] * len(folds), dtype="Int64")
    in_held_out = splits.in_set(frame, splits.PRETRAIN_HELD_OUT)
    if (in_held_out & ~present).any():
        raise ValueError(f"{where}: {int((in_held_out & ~present).sum()):,} participant(s) in "
                         f"{splits.PRETRAIN_HELD_OUT} have no {column}; everyone held out from pre-training needs an "
                         "outer fold")
    if (~in_held_out & present).any():
        raise ValueError(f"{where}: {column} is set on {int((~in_held_out & present).sum()):,} "
                         f"participant(s) outside {splits.PRETRAIN_HELD_OUT}; outer folds cut the people held out "
                         "from pre-training and nothing else")
    numbered = sorted({int(v) for v in folds[in_held_out]})
    if numbered and (numbered[0] < 0 or numbered != list(range(numbered[-1] + 1))):
        raise ValueError(f"{where}: {column} must number folds 0..K-1 with none empty; it holds {numbered}")
    return pd.Series(folds, index=frame.index, name=column)


def read_frozen_split(
    root: paths.StorePath,
    name: str,
    *,
    filesystem=None,
    allow_unfrozen: bool = False,
    byte_budget: int | None = None,
) -> FrozenSplit:
    """Read ``splits/<name>.parquet`` and check it against its freeze record.

    The record in force is the split's own ``<name>.frozen.json``, else the
    legacy ``_FROZEN.json`` when it names this split.

    Parameters
    ----------
    root : Path or str
        The dataset root, local or ``gs://`` (with ``filesystem``).
    name : str
        The split's name, the file's stem.
    allow_unfrozen : bool
        Read a split with no freeze record. Off by default: a run on an
        unfrozen split is a run on a split that may still change.
    byte_budget : int, optional
        ``io/budget.BYTE_BUDGET_WARN`` when ``None``.

    Returns
    -------
    FrozenSplit

    Raises
    ------
    FileNotFoundError
        No such file.
    ValueError
        A malformed file; no freeze record (without ``allow_unfrozen``); a
        record naming another split or file, or another assignment; over the
        byte budget.
    """
    if not schema.ID_PATTERN.fullmatch(name):
        raise ValueError(f"{name!r} is not a split name: it becomes a file name ({schema.ID_PATTERN.pattern})")
    directory = paths.join(root, SPLITS_DIRNAME)
    path = paths.join(directory, f"{name}.parquet")
    if not paths.exists(path, filesystem):
        raise FileNotFoundError(f"no split {name!r}: {SPLITS_DIRNAME}/{name}.parquet does not exist")
    # Priced before it is read, like every read of governed data. A split file is
    # one row per participant, so a file over the budget is not a split file.
    limit = budget.BYTE_BUDGET_WARN if byte_budget is None else byte_budget
    size = paths.size(path, filesystem)
    if size > limit:
        raise budget.OverBudget(f"{SPLITS_DIRNAME}/{name}.parquet is {budget.human(size)}, above the byte budget "
                         f"of {budget.human(limit)}")
    # The record first: it declares the task sets the file's rows are checked against.
    record, record_name = _read_record(root, name, filesystem)
    try:
        declared = _declared(record)
    except ValueError as error:
        raise ValueError(f"{SPLITS_DIRNAME}/{record_name}: {error}") from None
    frame = _check_frame(_read_parquet(path, filesystem), name, declared)
    parts = splits.parts_from_frame(frame)
    computed = splits.assignment_hash(parts)
    fold_hash = (splits.fold_assignment_hash(splits.folds_from_frame(frame))
                 if splits.TASK_FOLD_COLUMN in frame.columns else None)
    subset_hash = _subset_hash(frame)

    if record is None:
        if not allow_unfrozen:
            raise ValueError(
                f"split {name!r} is not frozen: neither {SPLITS_DIRNAME}/{frozen_record_file(name)} nor "
                f"{SPLITS_DIRNAME}/{FROZEN_RECORD_FILENAME} records it. A run on an unfrozen split is a run on a "
                "split that may still change; freeze it (split_files.freeze_split, or riseup.run.split), or pass "
                "allow_unfrozen=True to read it anyway."
            )
    else:
        if paths.basename(str(record.get("file", ""))) != f"{name}.parquet":
            raise ValueError(f"{record_name} names the file {record.get('file')!r}, not {name}.parquet")
        if record.get("assignment_hash") != computed:
            raise ValueError(
                f"{SPLITS_DIRNAME}/{name}.parquet holds assignment {computed}, and {record_name} "
                f"froze {record.get('assignment_hash')}: the file changed after it was frozen"
            )
        frozen_folds = record.get(FOLD_RECORD_KEY)
        if frozen_folds is not None and fold_hash != frozen_folds:
            held = f"folds {fold_hash}" if fold_hash else f"no {splits.TASK_FOLD_COLUMN} column"
            raise ValueError(
                f"{SPLITS_DIRNAME}/{name}.parquet holds {held}, and {record_name} froze folds "
                f"{frozen_folds}: the outer folds changed after they were frozen"
            )
        frozen_subsets = record.get(SUBSET_RECORD_KEY)
        if frozen_subsets is not None and subset_hash != frozen_subsets:
            held = f"task sets {subset_hash}" if subset_hash else f"no {splits.TASK_SET_COLUMN} column"
            raise ValueError(
                f"{SPLITS_DIRNAME}/{name}.parquet holds {held}, and {record_name} froze task sets "
                f"{frozen_subsets}: the task sets changed after they were frozen"
            )
    return FrozenSplit(name=name, frame=frame, parts=parts, assignment_hash=computed, record=record,
                       fold_assignment_hash=fold_hash, subset_assignment_hash=subset_hash,
                       record_file=None if record is None else record_name)


def _subset_hash(frame: pd.DataFrame) -> str | None:
    """``splits.subset_assignment_hash`` of a checked frame's task sets; ``None`` without the column."""
    if splits.TASK_SET_COLUMN not in frame.columns:
        return None
    return splits.subset_assignment_hash(splits.subsets_from_frame(frame))


def _check_sets_inside(members: pd.DataFrame, part: pd.Series, *, what: str, where: str) -> None:
    """Refuse a matched set whose members sit in two parts of the split (two outer folds, two task sets).

    ``members`` holds ``set_id`` and ``participant_id``; ``part`` maps a
    held-out participant to their fold or task set.
    """
    held = members["participant_id"].astype(str).map(part)
    if held.isna().any():
        raise ValueError(f"{where}: {int(held.isna().sum()):,} member(s) are not in {splits.PRETRAIN_HELD_OUT}: a "
                         "matched set's members are held out from pre-training")
    if (held.groupby(members["set_id"].to_numpy()).nunique() > 1).any():
        raise ValueError(f"{where}: a set's members sit in different {what}")


def _read_record(root, name: str, filesystem) -> tuple[dict | None, str]:
    """Split ``name``'s freeze record and its file name: its own record first, then a legacy one naming it."""
    directory = paths.join(root, SPLITS_DIRNAME)
    own = paths.join(directory, frozen_record_file(name))
    if paths.exists(own, filesystem):
        return json.loads(paths.read_text(own, filesystem)), frozen_record_file(name)
    legacy = paths.join(directory, FROZEN_RECORD_FILENAME)
    if paths.exists(legacy, filesystem):
        record = json.loads(paths.read_text(legacy, filesystem))
        # A legacy record of another split leaves this one unfrozen.
        if record.get("split") == name:
            return record, FROZEN_RECORD_FILENAME
    return None, frozen_record_file(name)


def freeze_split(
    root: paths.StorePath,
    name: str,
    frame: pd.DataFrame,
    *,
    provenance: t.Mapping[str, t.Any],
    filesystem=None,
    overwrite: bool = False,
    subsets_from: t.Mapping[str, t.Any] | None = None,
    matched_sets: pd.DataFrame | None = None,
    dry_run: bool = False,
    report: dict | None = None,
    task_sets: t.Iterable[str] | None = None,
) -> dict:
    """Write a split and freeze it: ``splits/<name>.parquet`` and ``splits/<name>.frozen.json``.

    The one writer of a split. The frame is checked as a
    reader checks it (``participant_id`` unique and path-safe, ``pretrain_set``
    among :data:`splits.PRETRAIN_SETS` or null, ``task_fold`` numbering every
    ``pretrain_held_out`` participant's fold from 0 with none empty, ``task_set``
    naming every ``pretrain_held_out`` participant's part with none empty), and its fingerprints are
    computed (``splits.assignment_hash``; ``splits.fold_assignment_hash`` when
    it has ``task_fold``; ``splits.subset_assignment_hash`` when it has
    ``task_set``). The record is ``{"split", "file", "assignment_hash",
    "fold_assignment_hash" (or null), "provenance", "frozen", "frozen_by"}``,
    ``frozen`` an ISO-8601 UTC time and ``frozen_by`` :data:`FROZEN_BY`, and,
    when the frame has task sets, :data:`SUBSET_RECORD_KEY` and
    :data:`SUBSETS_RECORD_KEY` (where they came from, and when they were
    frozen). **Matched sets a study supplies** (``matched_sets``)
    are checked as a reader checks them (:func:`check_matched_sets`:
    members in ``pretrain_held_out``, each set inside one fold and one task set, one case per
    set), written as ``<name>_matching.parquet`` and fingerprinted under
    :data:`MATCHING_RECORD_KEY`.

    **A frozen name is never given another assignment silently.** Under a name
    already frozen (its own record, or a legacy ``_FROZEN.json`` naming it):
    the same sets, folds and task sets return the existing record and write
    nothing; other sets or folds are refused unless ``overwrite``, which keeps
    the previous record as ``splits/<name>.frozen.<stamp>.json`` before
    writing. A split file with no record is not frozen, but replacing it with
    another assignment is refused too unless ``overwrite``.

    **Adding task sets** to a split frozen without them -- the same sets and
    folds, the frame now carrying ``task_set`` -- moves nothing frozen, so it
    needs no ``overwrite``: the
    record in force is carried forward whole, its own ``provenance`` and
    ``frozen`` included (``provenance`` given here is not used), with the two
    subset keys added; it is rewritten under the same file name (the legacy
    ``_FROZEN.json`` stays the legacy file), the previous one kept beside it as
    ``<name>.frozen.<stamp>.json`` (``_FROZEN.<stamp>.json`` for a legacy
    record). Where the split has matched sets, every set must lie inside one
    task set. **Changing** frozen task sets (other ones, or none) is a change like
    any other: refused on a split this package did not freeze, and needing
    ``overwrite`` elsewhere.

    **A split this package did not freeze is never overwritten**, ``overwrite``
    included (:func:`frozen_by_package`): the legacy ``_FROZEN.json``, or a
    record frozen with matched sets before the package marked its own. Adding
    task sets is the one change such a split takes. **Task sets, once frozen, never change on a
    split with matched sets**, whoever froze it, ``overwrite``
    included and whatever else changes (the assignment, the folds, the sets):
    a freeze that would change or remove them is refused, and the changed split
    is frozen under a new name. Overwriting a split of this package's that had
    matched sets (and no frozen task sets) with one that has none keeps the old
    sets beside it (``<name>_matching.<stamp>.parquet``), so no reader holds
    them to the new split.

    A stratified split (``splits.draw_folds`` with ``strata``) is not stable
    when the cohort grows: drawing it again on a grown cohort moves people
    between folds, so it is a new name, or an ``overwrite`` that someone means.

    Parameters
    ----------
    root : Path or str
        The dataset root, local or ``gs://`` (with ``filesystem``).
    name : str
        The split's name, the file's stem (``[A-Za-z0-9._-]``).
    frame : pandas.DataFrame
        One row per participant: ``participant_id``, ``pretrain_set``, optionally
        ``task_fold`` and ``task_set``, and any other columns (written,
        never hashed).
    provenance : mapping
        How the split was drawn, JSON-serialisable; ``riseup.run.split`` writes
        ``strategy``, ``seed``, ``pretrain_held_out_fraction``, ``pretrain_select_fraction``, ``n_folds``
        and ``fold_rule`` (null for a split with no outer folds),
        ``stratified_on``, ``balanced_on``, the task sets' source (``subsets``, a
        mapping from folds; ``fractions``, when drawn from fractions) and
        ``defaults``.
    filesystem : pyarrow.fs.FileSystem, optional
    overwrite : bool
        Replace a different frozen assignment, keeping the previous record;
        never one the package did not freeze.
    subsets_from : mapping, optional
        Where the frame's task sets came from, recorded under
        :data:`SUBSETS_RECORD_KEY`: ``{"from": SUBSETS_FROM_FOLDS, "mapping":
        {...}}`` (``riseup.run.split --add-subsets``, or a draw's default
        mapping) or ``{"from": SUBSETS_FROM_FRACTIONS, "fractions": {...}}``
        (``riseup.run.split --fractions``). ``None`` records ``{"from":
        SUBSETS_SUPPLIED}``. Ignored for a frame without task sets.
    matched_sets : pandas.DataFrame, optional
        Matched sets a study supplies with the split
        (``splits.MATCHED_SET_COLUMNS``); the frame must carry outer folds.
    dry_run : bool
        Make every check and write nothing: the record that would be in force
        is returned, and what would be refused is refused, so a dry run
        refuses what the real one would.
    report : dict, optional
        Filled with ``written``: whether anything was written (``False`` for a
        split frozen identically already, or a dry run), and ``unchanged``:
        whether the split is frozen identically already, so a run writes nothing
        (a dry run included). How a caller says "nothing written" without
        restating this function's comparison.
    task_sets : iterable of str, optional
        The task sets the split declares (``splits.check_task_set_declaration``):
        ``None``, all three, each holding someone; ``splits.TWO_TASK_SETS``, a
        two-set holdout (``task_fit`` empty, ``task_fold`` mirroring the two sets),
        recorded under :data:`TASK_SETS_RECORD_KEY`. The frame is checked under it.

    Returns
    -------
    dict
        The freeze record in force: the one written (or, with ``dry_run``, that
        would be), or the existing one.

    Raises
    ------
    ValueError
        A bad name; a malformed frame; a provenance that is not JSON; a matched
        set across task sets; a different assignment, folds or task sets under
        a frozen name, or under an existing file, without ``overwrite``; or
        under a name this package did not freeze (a legacy record, or one with
        ``matching_hash``), with it; other task sets, or none, under a name
        frozen with matched sets and task sets, with it.
    """
    import datetime as dt
    import io as _io

    if not schema.ID_PATTERN.fullmatch(name):
        raise ValueError(f"{name!r} is not a split name: it becomes a file name ({schema.ID_PATTERN.pattern})")
    try:
        provenance_json = json.loads(json.dumps(dict(provenance)))
        subsets_json = json.loads(json.dumps(dict(subsets_from or {"from": SUBSETS_SUPPLIED})))
    except (TypeError, ValueError) as error:
        raise ValueError(f"provenance and subsets_from must be JSON-serialisable: {error}") from None
    declared = splits.check_task_set_declaration(task_sets)
    declaration = {} if declared == splits.TASK_SETS else {TASK_SETS_RECORD_KEY: list(declared)}
    frame = _check_frame(frame.reset_index(drop=True).copy(), name, declared)
    computed = splits.assignment_hash(splits.parts_from_frame(frame))
    fold_hash = (splits.fold_assignment_hash(splits.folds_from_frame(frame))
                 if splits.TASK_FOLD_COLUMN in frame.columns else None)
    subset_hash = _subset_hash(frame)

    directory = paths.join(root, SPLITS_DIRNAME)
    path = paths.join(directory, f"{name}.parquet")
    matching_path = paths.join(directory, matching_file(name))
    matching_hash = None
    if matched_sets is not None:
        if splits.TASK_FOLD_COLUMN not in frame.columns:
            raise ValueError(f"matched sets are kept whole within outer folds, and splits/{name}.parquet has none "
                             f"({splits.TASK_FOLD_COLUMN})")
        held_out = frame.loc[splits.in_set(frame, splits.PRETRAIN_HELD_OUT)].set_index("participant_id")
        matched_sets = check_matched_sets(
            matched_sets, task_folds=held_out[splits.TASK_FOLD_COLUMN],
            task_sets=held_out[splits.TASK_SET_COLUMN] if subset_hash is not None else None,
            where=f"the matched sets supplied for {name!r}")
        matching_hash = splits.matched_sets_hash(matched_sets)
    if report is not None:
        report["written"] = False
        report["unchanged"] = False
    now = dt.datetime.now(dt.timezone.utc)
    previous, previous_name = _read_record(root, name, filesystem)
    carried = None  # the record in force, carried forward with task sets added
    if previous is not None:
        same_sets = (previous.get("assignment_hash") == computed and previous.get(FOLD_RECORD_KEY) == fold_hash
                     and (matched_sets is None or previous.get(MATCHING_RECORD_KEY) == matching_hash))
        held_subsets = previous.get(SUBSET_RECORD_KEY)
        if same_sets and held_subsets == subset_hash:
            if report is not None:
                report["unchanged"] = True
            if not paths.exists(path, filesystem) and not dry_run:
                # The record survives a deleted file: restore the file it seals, nothing else.
                buffer = _io.BytesIO()
                frame.to_parquet(buffer, index=False)
                paths.write_bytes(path, buffer.getvalue(), filesystem)
                if report is not None:
                    report["written"] = True
            return previous
        if same_sets and held_subsets is None:
            # Adding task sets moves no set, no fold and no matched set.
            carried = {**previous, SUBSET_RECORD_KEY: subset_hash, **declaration,
                       SUBSETS_RECORD_KEY: {**subsets_json, "frozen": now.isoformat(timespec="seconds")}}
        else:
            what = ("other task sets" if same_sets
                    else "another assignment, other outer folds or other matched sets")
            if not frozen_by_package(previous, previous_name):
                cause = ("its record is the legacy " + FROZEN_RECORD_FILENAME
                         if previous_name == FROZEN_RECORD_FILENAME
                         else f"its record carries {MATCHING_RECORD_KEY!r} (frozen matched sets) and no "
                              f"{FROZEN_BY_KEY!r}")
                raise ValueError(
                    f"split {name!r} is frozen ({SPLITS_DIRNAME}/{previous_name}) with {what}, and it was not "
                    f"frozen by this package: {cause}. The package never overwrites a split it did not "
                    "freeze, overwrite=True included (adding task sets to it is allowed; changing them is "
                    "not). Freeze this one under a new name."
                )
            if previous.get(MATCHING_RECORD_KEY) is not None and held_subsets is not None \
                    and held_subsets != subset_hash:
                raise ValueError(
                    f"split {name!r} is frozen ({SPLITS_DIRNAME}/{previous_name}) with matched sets and task sets, "
                    f"and this freeze would {'remove' if subset_hash is None else 'change'} its task sets: a "
                    "split's task sets, once frozen beside matched sets, never change, overwrite included and "
                    "whatever else changes, so that no choice comes to depend on task_evaluate. "
                    "Freeze the changed split under a new name.")
            if not overwrite:
                raise ValueError(
                    f"split {name!r} is frozen ({SPLITS_DIRNAME}/{previous_name}) with {what}. A frozen split is "
                    "never redrawn under its name: freeze this one under a new name, or pass overwrite=True to "
                    "replace it (the previous record is kept beside it)."
                )
    elif paths.exists(path, filesystem) and not overwrite:
        existing = _check_frame(_read_parquet(path, filesystem), name, declared)
        held = splits.assignment_hash(splits.parts_from_frame(existing))
        held_folds = (splits.fold_assignment_hash(splits.folds_from_frame(existing))
                      if splits.TASK_FOLD_COLUMN in existing.columns else None)
        if (held, held_folds, _subset_hash(existing)) != (computed, fold_hash, subset_hash):
            raise ValueError(
                f"{SPLITS_DIRNAME}/{name}.parquet exists, unfrozen, with another assignment, other outer folds or "
                "other task sets: freeze this one under a new name, or pass overwrite=True to replace it."
            )

    if carried is not None:
        # The sets stay with the split: the task sets added must not cut one (only sets that stay are held to
        # them; a new freeze sets old ones aside, below).
        if matched_sets is None and subset_hash is not None:
            _check_sets_inside_subsets(root, name, frame, filesystem)
        record, record_name = carried, previous_name
    else:
        record = {
            "split": name,
            "file": f"{SPLITS_DIRNAME}/{name}.parquet",
            "assignment_hash": computed,
            FOLD_RECORD_KEY: fold_hash,
            "provenance": provenance_json,
            "frozen": now.isoformat(timespec="seconds"),
            FROZEN_BY_KEY: FROZEN_BY,
        }
        if matching_hash is not None:
            record[MATCHING_RECORD_KEY] = matching_hash
        if subset_hash is not None:
            record[SUBSET_RECORD_KEY] = subset_hash
            record[SUBSETS_RECORD_KEY] = {**subsets_json, "frozen": record["frozen"]}
            record.update(declaration)
        record_name = frozen_record_file(name)
    if dry_run:
        return record
    stamp = now.strftime("%Y%m%dT%H%M%S%fZ")
    if previous is not None:
        kept = (f"_FROZEN.{stamp}.json" if carried is not None and previous_name == FROZEN_RECORD_FILENAME
                else f"{name}.frozen.{stamp}.json")
        paths.write_bytes(paths.join(directory, kept), json.dumps(previous, indent=2).encode(), filesystem)
    if carried is None and matched_sets is None and paths.exists(matching_path, filesystem):
        # A new freeze without sets: the old ones are kept beside it, never held to this split.
        paths.write_bytes(paths.join(directory, f"{name}_matching.{stamp}.parquet"),
                          paths.read_bytes(matching_path, filesystem), filesystem)
        paths.remove_file(matching_path, filesystem)
    if matched_sets is not None:
        buffer = _io.BytesIO()
        matched_sets.to_parquet(buffer, index=False)
        paths.write_bytes(matching_path, buffer.getvalue(), filesystem)
    buffer = _io.BytesIO()
    frame.to_parquet(buffer, index=False)
    paths.write_bytes(path, buffer.getvalue(), filesystem)
    paths.write_bytes(paths.join(directory, record_name), json.dumps(record, indent=2).encode(), filesystem)
    if report is not None:
        report["written"] = True
    return record


def subsets_from_frozen_folds(
    frozen: FrozenSplit, mapping: t.Mapping[str, t.Iterable[int]] | None = None, *, replace: bool = False,
) -> tuple[pd.DataFrame, dict[str, list[int]]]:
    """A frozen split's file with ``task_set`` made from its outer folds, and the mapping used.

    Whole folds only (``splits.subsets_from_folds``).
    ``mapping`` ``None`` is ``splits.default_subset_mapping`` of
    the split's *K*: fold 0 evaluates, fold 1 selects, the rest fit. Writes
    nothing: :func:`add_subsets` freezes the result.

    A split file already carrying other task sets that its record does not
    fingerprint (a study's own, not frozen yet) is never replaced silently:
    refused unless ``replace``. Frozen task sets are :func:`freeze_split`'s to
    compare.

    Raises
    ------
    ValueError
        A split read unfrozen; one with no outer folds, or folds its record
        does not fingerprint (task sets made from folds that could still change
        would not be frozen either); a mapping that does not name every fold
        once; unfrozen task sets of the file's own that these would replace,
        without ``replace``.
    """
    if frozen.record is None:
        raise ValueError(f"split {frozen.name!r} is not frozen; task sets are made from a frozen split's folds")
    if splits.TASK_FOLD_COLUMN not in frozen.frame.columns:
        raise ValueError(f"split {frozen.name!r} has no outer folds ({splits.TASK_FOLD_COLUMN}): task sets are made "
                         "from whole folds, so a split without them has none to make them from")
    if not frozen.folds_frozen:
        raise ValueError(f"split {frozen.name!r} has outer folds its freeze record does not fingerprint; re-freeze "
                         "it before making task sets from them")
    folds = frozen.task_folds
    n_folds = int(folds.max()) + 1 if len(folds) else 0
    used = (splits.default_subset_mapping(n_folds) if mapping is None
            else splits.check_subset_mapping(mapping, n_folds))
    by_id = splits.subsets_from_folds(folds, used)
    by_id.index = by_id.index.astype(str)
    frame = frozen.frame.copy()
    frame[splits.TASK_SET_COLUMN] = frame["participant_id"].astype(str).map(by_id).astype(schema.ID_DTYPE)
    held = frozen.subset_assignment_hash
    if (held is not None and not frozen.subsets_frozen and not replace
            and _subset_hash(frame) != held):
        raise ValueError(
            f"{SPLITS_DIRNAME}/{frozen.name}.parquet already carries task sets its freeze record does not "
            "fingerprint (a study's own, perhaps), and these made from the folds differ: they are not replaced "
            "silently. Freeze them as they are (split_files.freeze_split with the file as it stands), or ask for "
            "them to be replaced (overwrite=True; riseup.run.split --data-root <root> --add-subsets --overwrite)")
    return frame, used


def add_subsets(
    root: paths.StorePath,
    name: str,
    mapping: t.Mapping[str, t.Iterable[int]] | None = None,
    *,
    filesystem=None,
    byte_budget: int | None = None,
    overwrite: bool = False,
    dry_run: bool = False,
) -> dict:
    """Make a frozen split's task sets from its outer folds and freeze them: the one call that does both.

    :func:`subsets_from_frozen_folds`, then :func:`freeze_split` with
    ``subsets_from={"from": "folds", "mapping": ...}`` and the split's own
    provenance: the sets, folds and matched sets stay as they are, so adding
    the task sets needs no ``overwrite``, and the same task sets again
    write nothing. ``overwrite`` replaces other task sets: frozen ones on a split
    this package froze, or unfrozen ones the file carries. ``dry_run`` makes
    every check and writes nothing. ``riseup.run.split --add-subsets`` is its
    command line.

    Returns
    -------
    dict
        The freeze record in force.

    Raises
    ------
    ValueError
        What :func:`subsets_from_frozen_folds` or :func:`freeze_split` refuses.
    """
    frozen = read_frozen_split(root, name, filesystem=filesystem, byte_budget=byte_budget)
    frame, used = subsets_from_frozen_folds(frozen, mapping, replace=overwrite)
    return freeze_split(root, name, frame, provenance=frozen.record.get("provenance") or {}, filesystem=filesystem,
                        overwrite=overwrite, subsets_from={"from": SUBSETS_FROM_FOLDS, "mapping": used},
                        dry_run=dry_run)


def record_file_in_force(root: paths.StorePath, name: str, *, filesystem=None) -> str | None:
    """The file name of split ``name``'s freeze record in force (its own, or the legacy one naming it), or ``None``."""
    record, record_name = _read_record(root, name, filesystem)
    return None if record is None else record_name


def _check_sets_inside_subsets(root, name: str, frame: pd.DataFrame, filesystem) -> None:
    """Refuse task sets that cut a matched set of the split, when it has a matched-sets file.

    Read priced, like every read (:func:`read_matched_sets` checks the rest of
    the file when a run reads it).
    """
    path = paths.join(root, SPLITS_DIRNAME, matching_file(name))
    if not paths.exists(path, filesystem):
        return
    where = f"{SPLITS_DIRNAME}/{matching_file(name)}"
    size = paths.size(path, filesystem)
    if size > budget.BYTE_BUDGET_WARN:
        raise ValueError(f"{where} is {budget.human(size)}, above the byte budget of "
                         f"{budget.human(budget.BYTE_BUDGET_WARN)}")
    members = _read_parquet(path, filesystem)[["set_id", "participant_id"]]
    held_out = frame.loc[splits.in_set(frame, splits.PRETRAIN_HELD_OUT)]
    _check_sets_inside(members, held_out.set_index(held_out["participant_id"].astype(str))[splits.TASK_SET_COLUMN],
                       what="task sets", where=where)


def parts_for_store(
    frozen: FrozenSplit,
    store_ids: t.Iterable[str],
    *,
    minimums: t.Iterable[t.Sequence] = (),
) -> dict[str, list[str]]:
    """The sets of one store's participants, under a frozen split and optional minimums.

    Parameters
    ----------
    frozen : FrozenSplit
    store_ids : iterable of str
        The participants the canonical store holds.
    minimums : iterable of (column, value)
        Keep a participant only where each numeric ``column`` of the file is at
        least ``value``; a null value fails.

    Returns
    -------
    dict
        ``{set: [participant_id]}``, sorted, only store participants.

    Raises
    ------
    ValueError
        A store participant the file does not list (counted, never named); a
        minimum on a column the file lacks, or that is not numeric.
    """
    store = set(map(str, store_ids))
    frame = frozen.frame
    unlisted = store - set(frame["participant_id"])
    if unlisted:
        raise ValueError(
            f"{len(unlisted):,} participant(s) of the store are not in "
            f"splits/{frozen.name}.parquet: the store and the split come from different builds. "
            "The participants are deliberately not named."
        )
    keep = pd.Series(True, index=frame.index)
    for column, value in minimums:
        if column not in frame.columns:
            raise ValueError(f"splits/{frozen.name}.parquet has no column {column!r} to filter on")
        if not pd.api.types.is_numeric_dtype(frame[column]):
            raise ValueError(f"splits/{frozen.name}.parquet column {column!r} is not numeric")
        keep &= (frame[column] >= float(value)).fillna(False).astype(bool)
    kept = splits.parts_from_frame(frame.loc[keep])
    return {name: [i for i in ids if i in store] for name, ids in kept.items()}


def _by_id(series: pd.Series) -> pd.Series:
    """A per-participant series indexed by the ids as plain strings, for a lookup from any string dtype."""
    out = series.copy()
    out.index = out.index.astype(str)
    return out


def read_matched_sets(
    frozen: FrozenSplit,
    root: paths.StorePath,
    *,
    filesystem=None,
    allow_unfrozen: bool = False,
    byte_budget: int | None = None,
) -> pd.DataFrame:
    """Read the matched sets of a frozen split, checked against the split and its record.

    Parameters
    ----------
    frozen : FrozenSplit
        :func:`read_frozen_split` of the same root and name.
    root : Path or str
        The dataset root, local or ``gs://`` (with ``filesystem``).
    allow_unfrozen : bool
        Read sets the record does not fingerprint (or a split read unfrozen).
        Off by default: sets nobody froze may still change.
    byte_budget : int, optional
        ``io/budget.BYTE_BUDGET_WARN`` when ``None``.

    Returns
    -------
    pandas.DataFrame
        ``splits.MATCHED_SET_COLUMNS``: ``participant_id`` a string, ``set_id``
        and ``rank`` ``int64``, the windows dates at midnight.

    Raises
    ------
    FileNotFoundError
        No matched-sets file.
    ValueError
        Missing or malformed columns; a member outside ``pretrain_held_out``; a set across
        outer folds or task sets, or without exactly one case; a window ending before it
        starts; a fingerprint other than the record's, or none (without
        ``allow_unfrozen``); over the byte budget.
    """
    directory = paths.join(root, SPLITS_DIRNAME)
    where = f"{SPLITS_DIRNAME}/{matching_file(frozen.name)}"
    path = paths.join(directory, matching_file(frozen.name))
    if not paths.exists(path, filesystem):
        raise FileNotFoundError(f"split {frozen.name!r} has no matched sets: {where} does not exist")
    limit = budget.BYTE_BUDGET_WARN if byte_budget is None else byte_budget
    size = paths.size(path, filesystem)
    if size > limit:
        raise ValueError(f"{where} is {budget.human(size)}, above the byte budget of {budget.human(limit)}")
    frame = check_matched_sets(
        _read_parquet(path, filesystem), task_folds=frozen.task_folds,
        task_sets=frozen.task_sets if splits.TASK_SET_COLUMN in frozen.frame.columns else None, where=where)
    computed = splits.matched_sets_hash(frame)
    recorded = None if frozen.record is None else frozen.record.get(MATCHING_RECORD_KEY)
    if recorded is None:
        if not allow_unfrozen:
            held = (f"{frozen.record_file} records no {MATCHING_RECORD_KEY}" if frozen.record is not None
                    else f"split {frozen.name!r} was read with no freeze record")
            raise ValueError(f"{where} is not frozen: {held}; pass allow_unfrozen=True to read it anyway")
    elif computed != recorded:
        raise ValueError(f"{where} holds matched sets {computed}, and {frozen.record_file} froze {recorded}: "
                         "the file changed after it was frozen")
    return frame


def check_matched_sets(
    frame: pd.DataFrame,
    *,
    task_folds: pd.Series,
    task_sets: pd.Series | None = None,
    where: str,
) -> pd.DataFrame:
    """A matched-sets frame checked against its split: the one definition of the checks.

    The columns (``splits.MATCHED_SET_COLUMNS``) and their types; every member
    in ``pretrain_held_out``; every set inside one outer fold, and inside one task set
    when the split has them; exactly one case per set (rank 0) and distinct
    ranks; windows that do not end before they start. The optional
    ``splits.MATCH_RULE_COLUMN``, where present, is kept: a whole number among
    ``splits.MATCH_RULES`` on every row, the same on every row of a set. Read by
    :func:`read_matched_sets` and by :func:`freeze_split` for sets a study
    supplies.

    Parameters
    ----------
    frame : pandas.DataFrame
        The matched sets as read or supplied.
    task_folds, task_sets : pandas.Series
        Per held-out participant (indexed by ``participant_id``): the split's outer
        folds, and its task sets when it has them.
    where : str
        How a message names the file.

    Returns
    -------
    pandas.DataFrame
        The sets, typed: ``participant_id`` a string, ``set_id`` and ``rank``
        ``int64``, the windows datetimes, ``match_rule`` (where present) ``int8``.

    Raises
    ------
    ValueError
        Any check failing.
    """
    missing = [c for c in splits.MATCHED_SET_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"{where} lacks the column(s) {missing}")
    rule = splits.MATCH_RULE_COLUMN
    frame = frame[[*splits.MATCHED_SET_COLUMNS, *([rule] if rule in frame.columns else [])]].copy()
    frame["participant_id"] = frame["participant_id"].astype(schema.ID_DTYPE)
    if frame["participant_id"].isna().any() or not frame["participant_id"].str.fullmatch(schema.ID_PATTERN.pattern).all():
        raise ValueError(f"{where}: participant_id must be a non-null string matching {schema.ID_PATTERN.pattern}")
    for column in ("set_id", "rank"):
        if not pd.api.types.is_integer_dtype(frame[column]) or frame[column].isna().any():
            raise ValueError(f"{where}: {column} must hold whole numbers")
        frame[column] = frame[column].astype("int64")
    for column in ("window_start", "window_end"):
        frame[column] = pd.to_datetime(frame[column])
    if frame[["window_start", "window_end"]].isna().any().any() or (frame["window_end"] < frame["window_start"]).any():
        raise ValueError(f"{where}: every member needs a window that does not end before it starts")
    unknown = sorted(set(frame["role"].astype(str)) - set(splits.MATCHED_SET_ROLES))
    if unknown:
        raise ValueError(f"{where}: role values {unknown} are not among {list(splits.MATCHED_SET_ROLES)}")
    is_case = (frame["role"] == "case").to_numpy()
    if (frame.loc[is_case, "rank"] != 0).any() or (frame.loc[~is_case, "rank"] < 1).any():
        raise ValueError(f"{where}: a case has rank 0 and its controls 1, 2, ...")
    cases_per_set = frame.loc[is_case].groupby("set_id").size().reindex(frame["set_id"].unique(), fill_value=0)
    if (cases_per_set != 1).any() or frame.duplicated(["set_id", "rank"]).any():
        raise ValueError(f"{where}: every set needs exactly one case and distinct ranks")
    if rule in frame.columns:
        values = frame[rule]
        if (not pd.api.types.is_numeric_dtype(values) or pd.api.types.is_bool_dtype(values) or values.isna().any()
                or not (values.astype("float64") % 1 == 0).all()):
            raise ValueError(f"{where}: {rule} must hold a whole number on every row")
        unknown = sorted(set(values.astype("int64")) - set(splits.MATCH_RULES))
        if unknown:
            raise ValueError(f"{where}: {rule} values {unknown} are not among {list(splits.MATCH_RULES)}")
        frame[rule] = values.astype("int8")
        if (frame.groupby("set_id")[rule].nunique() > 1).any():
            raise ValueError(f"{where}: a set's rows hold different {rule} values; one rule draws a set")
    _check_sets_inside(frame, _by_id(task_folds), what="outer folds", where=where)
    if task_sets is not None:
        _check_sets_inside(frame, _by_id(task_sets), what="task sets", where=where)
    return frame


def check_label_versions(frozen: FrozenSplit, versions: t.Mapping[str, str]) -> None:
    """Refuse labellings read at a version other than the one the split's roles were drawn on.

    A split's provenance may hold :data:`LABEL_VERSIONS_KEY`, ``{labelling: label_source_version}``: the
    labellings its roles (and matched sets) were read from. A reader of any of them passes the versions it read
    (``versions``, by labelling); a labelling the record names and ``versions`` gives at another version is refused,
    since the split's cases and controls came from the version recorded. A labelling the record does not name, and a
    split whose record names none, pass: the record says what the split was drawn from, nothing more.

    Raises
    ------
    ValueError
        A recorded labelling read at another version, naming each.
    """
    record = frozen.record or {}
    recorded = (record.get("provenance") or {}).get(LABEL_VERSIONS_KEY) or {}
    moved = sorted(name for name, version in versions.items()
                   if name in recorded and str(recorded[name]) != str(version))
    if moved:
        detail = ", ".join(f"{name} (read {versions[name]}, frozen {recorded[name]})" for name in moved)
        raise ValueError(f"split {frozen.name!r} was drawn on other versions of {detail}: its cases and controls "
                         "come from the versions recorded in its freeze record. A labelling changed after the "
                         "freeze needs a new split (a new name), drawn on it.")


def frozen_label_versions(root: paths.StorePath, *, filesystem=None) -> dict[str, dict[str, str]]:
    """What every frozen split on a root was drawn on: ``{split: {labelling: label_source_version}}``.

    One entry per split under ``splits/`` whose record in force (:func:`record_file_in_force`) holds
    :data:`LABEL_VERSIONS_KEY` in its provenance. The splits are every ``<name>.parquet``
    (:func:`list_splits`), every ``<name>.frozen.json`` left without its file (a record still says what its split
    was drawn on), and the split the legacy record names. Reads the records only, never a split file.

    Parameters
    ----------
    root : Path or str
        The dataset root, local or ``gs://`` (with ``filesystem``).
    filesystem : pyarrow.fs.FileSystem, optional

    Returns
    -------
    dict
        Sorted by split; a split whose record names no labelling is left out.
    """
    directory = paths.join(root, SPLITS_DIRNAME)
    if not paths.exists(directory, filesystem):
        return {}
    files = [entry for entry, is_file in paths.list_dir(directory, filesystem) if is_file]
    names = set(list_splits(root, filesystem=filesystem))
    stems = (entry[: -len(FROZEN_RECORD_SUFFIX)] for entry in files if entry.endswith(FROZEN_RECORD_SUFFIX))
    names |= {stem for stem in stems if schema.ID_PATTERN.fullmatch(stem)}
    if FROZEN_RECORD_FILENAME in files:
        legacy = json.loads(paths.read_text(paths.join(directory, FROZEN_RECORD_FILENAME), filesystem)).get("split")
        if isinstance(legacy, str) and schema.ID_PATTERN.fullmatch(legacy):
            names.add(legacy)
    out: dict[str, dict[str, str]] = {}
    for name in sorted(names):
        record, _ = _read_record(root, name, filesystem)
        recorded = ((record or {}).get("provenance") or {}).get(LABEL_VERSIONS_KEY) or {}
        if recorded:
            out[name] = {str(labelling): str(version) for labelling, version in sorted(recorded.items())}
    return out


def refuse_named_labels(frozen: t.Mapping[str, t.Mapping[str, str]], names: t.Iterable[str], *,
                        own_split: str) -> None:
    """Refuse to write labellings another frozen split was drawn on, by name, whatever the version.

    A writer passes every labelling it would write this run (``names``) and the split it writes for (``own_split``,
    whose own files are :func:`check_label_versions`' question). A labelling another split's record names is refused
    even at that split's version: the file would then belong to two splits, and a later change for one would move
    the other's. That split's files are moved off the root first.

    Parameters
    ----------
    frozen : mapping
        :func:`frozen_label_versions` of the root.
    names : iterable of str
        The labellings (file stems) this run writes.
    own_split : str
        The split this run writes for, never refused.

    Raises
    ------
    ValueError
        A split other than ``own_split`` recording any of ``names``, naming the split and the labellings.
    """
    wanted = {str(n) for n in names}
    clashes = {split: sorted(wanted & set(recorded)) for split, recorded in sorted(frozen.items())
               if split != own_split and wanted & set(recorded)}
    if clashes:
        raise ValueError("; ".join(
            f"split {split} was frozen on {labellings}, which this run writes: move that split's files out of the "
            f"root's labels/ and splits/ (for example under cohort/archive/{split}/) first"
            for split, labellings in clashes.items()))
