"""Freeze and read a participant split: ``<root>/splits/<name>.parquet`` and its freeze record.

A study may draw its split once, with its own rules, and **freeze** it: a
frozen split is not given other people in its sets or folds without
``overwrite`` (which keeps the previous record), and a different split is a
new name (``my_split_v1``, then ``my_split_v2``). Reading it rather than
drawing one is the ``"frozen"`` strategy of ``outcomes/splits.py``, which
holds the pure half; this module is the I/O.

The file
--------
One row per participant, key ``participant_id``. ``pretrain_set``
(``splits.PRETRAIN_SET_COLUMN``) is ``pretrain_fit``, ``pretrain_select``,
``pretrain_held_out`` or null (in no set: a study's excluded participants). Who
is in which set (``splits.parts_from_frame``) is the split's identity. The column
is **optional**: a file without it holds everyone it lists out of pre-training,
as a study that pre-trains nothing means, and :func:`check_split_frame` reads it
as the column filled with ``pretrain_held_out``, identity included; a split
:func:`freeze_split` writes always has the column.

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

A study that bands people by a participants column to draw its split (the region a
control must share with a case, say) may record in its provenance the cut points it
banded them at, under ``<column>_cut_points`` (:data:`CUT_POINTS_SUFFIX`).
:func:`recorded_cut_points` reads them, so that an analysis can band people as the
split did, in place of cutting bands of its own.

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
import math
import re
import typing as t

import pandas as pd

from riseup.preprocessing.outcomes import splits
from riseup.preprocessing import schema
from riseup.preprocessing.io import budget, paths

__all__ = [
    "CUT_POINTS_SUFFIX",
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
    "MatchedSetsNotFrozen",
    "add_subsets",
    "care_file",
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
    "recorded_cut_points",
    "refuse_named_labels",
    "refuse_old_names",
    "subsets_from_frozen_folds",
    "windows_file",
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

#: The ending of a key of a freeze record's ``provenance`` holding the cut points a study banded a participants column
#: at, ``<column>_cut_points``: numbers, ascending (:func:`recorded_cut_points`).
CUT_POINTS_SUFFIX: str = "_cut_points"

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


class MatchedSetsNotFrozen(ValueError):
    """Matched sets no freeze record fingerprints: a reader may go on without them, as where a split has none. Sets
    that are frozen and no longer match their fingerprint raise a plain ``ValueError`` instead, and stop it."""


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
    """List the splits of a dataset folder, by name.

    A *split*, ``splits/<name>.parquet`` in the dataset folder, says which
    participants an analysis uses for what: who a model is fitted on, who is
    used to choose between models, and who it is finally evaluated on. A
    folder may hold several, each under its own name. Use this function to
    see the names you can pass to ``riseup.preprocessing.read_frozen_split``,
    which refuses a name holding a character other than letters, digits,
    ``.``, ``_`` and ``-``, such as a space, though it is listed here.

    It reads the folder's listing and opens no file. Every Parquet file
    directly in ``splits/`` is listed by its name without ``.parquet``,
    except three that RISE UP keeps beside the split ``<name>``: its *matched
    sets* (for each case, the people it is compared with), in
    ``<name>_matching.parquet``, what is known of those people's care, in
    ``<name>_control_care.parquet``, and dated stretches of those people's
    lives that an analysis reads apart, in
    ``<name>_control_windows.parquet``. Earlier matched sets of the split are
    left out too: RISE UP moves them aside, as
    ``<name>_matching.<time>.parquet``, when the split is replaced by one
    frozen without them. Each is left out only while ``<name>.parquet`` is
    there. Whether a listed split is frozen, and whether it passes its
    checks, is for ``read_frozen_split`` to say. Since no file is opened, any
    other Parquet file in ``splits/`` is listed too, and
    ``read_frozen_split`` refuses one that is not a split.

    Parameters
    ----------
    root : str or pathlib.Path
        The dataset folder: the one holding ``splits/``. A cloud location
        such as ``"gs://bucket/study"`` is accepted when ``filesystem`` is
        given.
    filesystem : pyarrow.fs.FileSystem, optional
        The filesystem holding ``root``, for a folder in cloud storage. By
        default, the local disk.

    Returns
    -------
    list of str
        The names of the splits, sorted, such as ``["by_group_5folds"]``.
        Empty when the folder has no ``splits/``, or no split in it, and
        when the folder itself does not exist (see Notes).

    Raises
    ------
    ValueError
        If ``root`` is a cloud location and no ``filesystem`` is given.
    NotADirectoryError
        If ``splits`` in the folder is a file rather than a folder.

    See Also
    --------
    - ``riseup.preprocessing.read_frozen_split``: read one of the splits,
      checked against its freeze record.
    - ``riseup.preprocessing.freeze_split``: write a split of your own and
      freeze it.
    - ``riseup.preprocessing.list_labellings``: list the label files of the
      same folder.

    Notes
    -----
    A dataset folder that does not exist gives an empty list rather than an
    error, as a folder with no split does: check the folder's name when you
    expected splits and get none.

    Examples
    --------
    The examples use the demo dataset ``riseup-demo-study``, 20 invented
    people with label files and a split. Its split was drawn by the last of
    these commands, run in a terminal:

    ```bash
    python -m riseup.run.demo --data-root riseup-demo-study --kind longitudinal --participants 20
    python -m riseup.run.labels --data-root riseup-demo-study --labelling group --column group --mode session
    python -m riseup.run.split --data-root riseup-demo-study --name by_group_5folds --n-folds 5 --stratify-labelling group
    ```

    >>> from riseup.preprocessing import list_splits
    >>> list_splits("riseup-demo-study")
    ['by_group_5folds']

    A dataset folder with no split gives an empty list:

    >>> list_splits("riseup-demo-longitudinal")
    []
    """
    root = paths.location(root, filesystem)
    directory = paths.join(root, SPLITS_DIRNAME)
    if not paths.exists(directory, filesystem):
        return []
    files = {entry for entry, is_file in paths.list_dir(directory, filesystem) if is_file}
    return sorted(
        entry[: -len(".parquet")] for entry in files
        if entry.endswith(".parquet") and _replaced_matching_of(entry) not in files and not any(
            entry in _beside(other[: -len(".parquet")]) for other in files)
    )


def frozen_record_file(name: str) -> str:
    """The file name of split ``name``'s own freeze record, inside :data:`SPLITS_DIRNAME`."""
    return f"{name}{FROZEN_RECORD_SUFFIX}"


def matching_file(name: str) -> str:
    """The file name of split ``name``'s matched sets, inside :data:`SPLITS_DIRNAME`."""
    return f"{name}_matching.parquet"


#: The time in the name of a file :func:`freeze_split` keeps beside a split it replaces (UTC, to the microsecond),
#: and that form as a pattern (:func:`_replaced_matching_of`).
_STAMP_FORMAT: str = "%Y%m%dT%H%M%S%fZ"
_REPLACED_MATCHING = re.compile(r"(?P<name>.+)_matching\.\d{8}T\d{12}Z\.parquet")


def _replaced_matching_of(entry: str) -> str | None:
    """The split file whose earlier matched sets ``entry`` holds, moved aside by :func:`freeze_split`; ``None`` for
    any other file."""
    found = _REPLACED_MATCHING.fullmatch(entry)
    return None if found is None else f"{found['name']}.parquet"


def care_file(name: str) -> str:
    """The file name of the table of split ``name``'s controls' care (``outcomes.control_care``), inside
    :data:`SPLITS_DIRNAME`."""
    return f"{name}_control_care.parquet"


def windows_file(name: str) -> str:
    """The file name of the table of split ``name``'s controls' windows (``outcomes.control_windows``), inside
    :data:`SPLITS_DIRNAME`."""
    return f"{name}_control_windows.parquet"


def _beside(name: str) -> tuple[str, ...]:
    """The files a split ``name`` may have beside it that are no split of their own."""
    return matching_file(name), care_file(name), windows_file(name)


@dataclasses.dataclass(frozen=True)
class FrozenSplit:
    """A split file as read and checked.

    Attributes
    ----------
    name : str
        The file's stem, e.g. ``"my_split"``.
    frame : pandas.DataFrame
        The file, one row per participant, as :func:`check_split_frame` returns it (``pretrain_set`` added,
        ``pretrain_held_out`` on every row, where the file has none).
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
    never missing; ``pretrain_set`` among :data:`splits.PRETRAIN_SETS` or missing.
    A frame without ``pretrain_set`` holds everyone it lists out of pre-training,
    which is what a study that pre-trains nothing means: the column is added after
    ``participant_id``, ``pretrain_held_out`` on every row, so every reader reads it
    as it reads the column filled so, and the split's identity
    (``splits.assignment_hash``) is that frame's. A frame that has the column is
    read as it is. ``task_fold`` and ``task_set``, when present, numbering and naming every
    ``pretrain_held_out`` participant's part and nobody else's, each declared task
    set holding someone (``task_sets``: the freeze record's declaration,
    ``splits.check_task_set_declaration``; ``None``, all three). Under a two-set
    declaration ``task_set`` is required, and ``task_fold``, when present, mirrors it
    (``splits.TWO_TASK_SET_FOLDS``). A value of
    ``pretrain_set`` that is a token
    another tool writes for missing (``NA``, ``None``) is refused with the rule
    of a tsv or csv (``tables/participants.MISSING_RULE``). Returns the frame
    with its columns typed (``string``, ``Int64``), ``pretrain_set`` added where it
    was absent; the frame given is changed in place.

    Raises
    ------
    ValueError
        The first problem, naming ``where``.
    """
    from riseup.preprocessing.tables import participants as participants_table

    # First, so that a column in another tool's names (``split`` for ``pretrain_set``) is refused, not read as absent.
    refuse_old_names(frame, where)
    part = splits.PRETRAIN_SET_COLUMN
    if "participant_id" not in frame.columns:
        raise ValueError(f"{where} lacks the column(s) ['participant_id']")
    if part not in frame.columns:
        # Absent means everyone held out, so a column that is the name written otherwise (its case, a stray space, a
        # hyphen) must not pass as absent: it is refused, as another tool's name is.
        near = [c for c in frame.columns if isinstance(c, str) and c != part
                and c.strip().casefold().replace("-", "_").replace(" ", "_") == part]
        if near:
            raise ValueError(f"{where} has no column {part!r} but has {near[0]!r}, read as it only when named exactly "
                             f"{part!r}. Rename it in the file; nothing is renamed on reading.")
        frame.insert(frame.columns.get_loc("participant_id") + 1, part,
                     pd.array([splits.PRETRAIN_HELD_OUT] * len(frame), dtype=schema.ID_DTYPE))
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


def _price(path: paths.StorePath, where: str, *, filesystem, byte_budget: int | None, force_full_read: bool) -> None:
    """Refuse the file at ``path`` over the byte budget before it is read, like every read of governed data, unless
    ``force_full_read`` lifts the budget, as it does on every priced read.

    ``byte_budget`` ``None`` is ``io.budget.BYTE_BUDGET_WARN``, read at call time. A split or matched-sets file holds
    a row or a few per participant, so it is far below any budget a run is given: the price is a guard, not a limit.

    Raises
    ------
    io.budget.OverBudget
        Above the budget, naming the file as ``where``.
    """
    if force_full_read:
        return
    limit = budget.BYTE_BUDGET_WARN if byte_budget is None else byte_budget
    size = paths.size(path, filesystem)
    if size > limit:
        raise budget.OverBudget(f"{where} is {budget.human(size)}, above the byte budget of {budget.human(limit)}")


def read_frozen_split(
    root: paths.StorePath,
    name: str,
    *,
    filesystem=None,
    allow_unfrozen: bool = False,
    byte_budget: int | None = None,
    force_full_read: bool = False,
) -> FrozenSplit:
    """Read a split of a dataset folder, checked against its freeze record.

    A *split*, ``splits/<name>.parquet`` in the dataset folder, says which
    participants an analysis uses for what, with one row per participant.
    Its ``pretrain_set`` column holds each participant's set for
    pre-training. A study that pre-trains a model on its own recordings
    records who the model is pre-trained on (``pretrain_fit``, and
    ``pretrain_select``, used to choose between models during pre-training)
    and who is held out from pre-training (``pretrain_held_out``), so that
    the analysis that follows is studied only on people the model has never
    seen. A split that ``python -m riseup.run.split`` draws with its default
    settings pre-trains nothing and puts everyone in ``pretrain_held_out``.
    An empty value leaves a participant out of every set, as for someone the
    study excludes. The column is optional: a file without it is read as if
    it held ``pretrain_held_out`` on every row, which is what a study that
    pre-trains nothing means, and is the same split as that file, with the
    same fingerprint.

    Two optional columns divide the people held out from pre-training for an
    analysis. ``task_set`` puts each of them in the *training set*
    (``task_fit``), on which a model is fitted, the *model-selection set*
    (``task_select``), on which its settings are chosen, or the *evaluation
    set* (``task_evaluate``), on which it is scored: the training, validation
    and test sets of machine learning. ``task_fold`` deals them into *folds*,
    groups numbered from 0, for an analysis repeated with each fold in turn
    set aside (cross-validation).

    When RISE UP writes a split, it *freezes* it
    (``riseup.preprocessing.freeze_split``): it writes, beside the file, a
    *freeze record* holding *fingerprints*, short codes computed from who is
    in which set, which change if anyone moves. This function reads the
    file and its record, checks every row, and computes the fingerprints
    again. The one of who is in which pre-training set is always compared
    with the record's; those of who is in which fold and which of the three
    sets are compared where the record holds them, as it does when the file
    had those columns when it was frozen. A file whose fingerprint differs
    is refused. Nothing else is compared: a study's own columns may change, and a ``task_fold`` or
    ``task_set`` added after the freeze is read without a fingerprint (see
    ``folds_frozen`` and ``subsets_frozen`` below). So a frozen split that
    passes holds, in every set its record fingerprints, the people it held
    when it was frozen, and an analysis that reads it can say exactly which
    people it used. Use it to look at a split, or to bring one to an
    analysis of your own; RISE UP's experiments read their split through
    it.

    The record is ``splits/<name>.frozen.json``. Where the folder has none,
    ``splits/_FROZEN.json`` is read in its place if it names this split: a
    form of the record that holds a single split.

    A file is refused, not repaired: no value in it is changed. A column's
    type is restored only where no value changes: ``participant_id`` and
    ``task_set`` come back as pandas strings, as does ``pretrain_set`` where
    the file stored it as text, and ``task_fold`` as nullable whole numbers
    (``Int64``), even from a file that stored them as decimals such as
    ``3.0``. A file without ``pretrain_set`` comes back with it, after
    ``participant_id``, holding ``pretrain_held_out`` on every row.

    Parameters
    ----------
    root : str or pathlib.Path
        The dataset folder: the one holding ``splits/``. A cloud location
        such as ``"gs://bucket/study"`` is accepted when ``filesystem`` is
        given.
    name : str
        The split's name: its file's name without ``.parquet``, as
        ``riseup.preprocessing.list_splits`` lists it. Only letters, digits,
        ``.``, ``_`` and ``-``.
    filesystem : pyarrow.fs.FileSystem, optional
        The filesystem holding ``root``, for a folder in cloud storage. By
        default, the local disk.
    allow_unfrozen : bool, default False
        Read a split that has no freeze record. By default such a split is
        refused: nothing records which people it held, so it could change
        between two analyses without either of them knowing. A split that
        has a record is checked against it either way.
    byte_budget : int, optional
        The largest split file, in bytes, that is read: a larger one is
        refused before it is opened. By default 3 GiB, RISE UP's budget for
        one read. A split file, with one row per participant, is normally
        far smaller.
    force_full_read : bool, default False
        Read the file whatever its size, as the commands'
        ``--force-full-read`` does.

    Returns
    -------
    FrozenSplit
        The split as read and checked, with these attributes:

        - ``name`` (str): the split's name.
        - ``frame`` (pandas.DataFrame): the file, one row per participant,
          in the file's order, with the types above, and ``pretrain_set``
          added where the file has none. Any other column the study wrote,
          such as a status, is kept as stored, unchecked.
        - ``parts`` (dict of str to list of str): for each of the three
          pre-training sets, the identifiers of its participants, sorted. A
          participant with an empty ``pretrain_set`` is in none. All three
          keys are present, and a set with nobody in it is an empty list.
        - ``assignment_hash`` (str): the fingerprint of who is in which
          pre-training set, 16 hexadecimal characters. It is computed from
          ``parts`` alone, so no other column moves it, and it equals the
          record's.
        - ``fold_assignment_hash`` (str or None): the fingerprint of who is
          in which fold; ``None`` when the file has no ``task_fold``.
        - ``subset_assignment_hash`` (str or None): the fingerprint of who
          is in which of the training, model-selection and evaluation sets;
          ``None`` when the file has no ``task_set``.
        - ``record`` (dict or None): the freeze record as stored, whose
          entries ``freeze_split`` describes under Returns; ``None`` for a
          split read with ``allow_unfrozen=True`` that has no record.
        - ``record_file`` (str or None): the record's file name in
          ``splits/``, such as ``"by_group_5folds.frozen.json"``; ``None``
          when ``record`` is.
        - ``folds_frozen`` (bool): whether the record holds the folds'
          fingerprint, so that the folds cannot have changed since the
          freeze. ``False`` without a record, and for a record that holds
          none, as for a split frozen without ``task_fold``.
        - ``subsets_frozen`` (bool): the same, for the training,
          model-selection and evaluation sets.
        - ``matching_frozen`` (bool): whether the record holds the
          fingerprint of the split's matched sets: for each case of a label
          file, the people it is compared with, kept beside the split as
          ``splits/<name>_matching.parquet``.
        - ``declared_task_sets`` (tuple of str): the sets the people held
          out from pre-training are divided among, as the record declares
          them. ``("task_fit", "task_select", "task_evaluate")``, unless the
          record declares ``("task_select", "task_evaluate")``: a
          model-selection set and an evaluation set, with nobody in the
          training set, for a method that fits nothing across people, such
          as one that learns each person from their own recordings. A split
          read with no record declares all three.
        - ``task_sets`` (pandas.Series): each held-out participant's set,
          indexed by ``participant_id``. Asking for it raises ``KeyError``
          when the file has no ``task_set``.
        - ``task_folds`` (pandas.Series): each held-out participant's fold,
          indexed by ``participant_id``. Asking for it raises ``KeyError``
          when the file has no ``task_fold``.

    Raises
    ------
    FileNotFoundError
        If the folder holds no ``splits/<name>.parquet``.
    ValueError
        If ``root`` is a cloud location and no ``filesystem`` is given; if
        ``name`` holds a character other than those above; if the file
        is larger than ``byte_budget`` and ``force_full_read`` is ``False``,
        as ``OverBudget``, a subclass of ``ValueError``; if the record is not
        valid JSON, or declares sets other than the two forms above; if the
        file fails one of the checks listed under Notes; if the file has no
        freeze record and ``allow_unfrozen`` is ``False``; if the record
        names another file; or if a fingerprint differs from the record's,
        because who is in which pre-training set, fold or one of the three
        sets changed after the split was frozen.

    See Also
    --------
    - ``riseup.preprocessing.list_splits``: the names of the splits a
      dataset folder holds.
    - ``riseup.preprocessing.freeze_split``: write a split of your own and
      freeze it.
    - ``riseup.preprocessing.read_labelling``: read a label file, such as
      the one a split was balanced on.

    Notes
    -----
    The file's rows are checked in this order, and the first check that
    fails is raised:

    1. No column or value is named as other software names it where RISE
       UP reads a name of its own: a column ``split`` in place of
       ``pretrain_set``, a test-set column in place of ``task_set`` or
       ``task_fold``, or a value such as train, val or test in
       ``pretrain_set`` or ``task_set``. The message lists each such name
       beside the one to use; nothing is renamed.
    2. The file has ``participant_id``. A file without ``pretrain_set``
       is read from here on as if every row held ``pretrain_held_out``,
       unless it has the name written otherwise (``Pretrain_set``,
       ``pretrain-set``, a stray space), which is refused.
    3. ``participant_id`` is text, filled on every row, never repeated, and
       holds only letters, digits, ``.``, ``_`` and ``-``.
    4. ``pretrain_set`` holds ``pretrain_fit``, ``pretrain_select``,
       ``pretrain_held_out`` or nothing.
    5. ``task_fold``, where the file has it, holds whole numbers, filled on
       every ``pretrain_held_out`` row and on no other, numbering the folds
       from 0 with none empty.
    6. ``task_set``, where the file has it, is filled on every
       ``pretrain_held_out`` row and on no other, with the declared sets
       only, and each declared set holds someone. Under the declaration
       ``("task_select", "task_evaluate")`` the file must have ``task_set``,
       and its ``task_fold``, where it has one, must be 1 for the
       model-selection set and 0 for the evaluation set.

    Examples
    --------
    The examples use the demo dataset ``riseup-demo-study``, 20 invented
    people with label files and a split. Its split was drawn by the last of
    these commands, run in a terminal:

    ```bash
    python -m riseup.run.demo --data-root riseup-demo-study --kind longitudinal --participants 20
    python -m riseup.run.labels --data-root riseup-demo-study --labelling group --column group --mode session
    python -m riseup.run.split --data-root riseup-demo-study --name by_group_5folds --n-folds 5 --stratify-labelling group
    ```

    >>> from riseup.preprocessing import read_frozen_split
    >>> split = read_frozen_split("riseup-demo-study", "by_group_5folds")
    >>> split.frame.head(3)
      participant_id       pretrain_set  task_fold       task_set
    0       demo-001  pretrain_held_out          3       task_fit
    1       demo-002  pretrain_held_out          3       task_fit
    2       demo-003  pretrain_held_out          1    task_select

    The demo pre-trains no model, so everyone is held out from
    pre-training:

    >>> {name: len(people) for name, people in split.parts.items()}
    {'pretrain_fit': 0, 'pretrain_select': 0, 'pretrain_held_out': 20}

    The command dealt them into five folds of four, then made fold 0 the
    evaluation set, fold 1 the model-selection set and the others the
    training set, as the record says:

    >>> split.task_folds.value_counts().sort_index().tolist()
    [4, 4, 4, 4, 4]
    >>> split.record["subsets"]["mapping"]
    {'task_fit': [2, 3, 4], 'task_select': [1], 'task_evaluate': [0]}
    >>> split.task_sets.value_counts()
    task_set
    task_fit         12
    task_select       4
    task_evaluate     4
    Name: count, dtype: Int64

    The record holds the fingerprints the file was checked against:

    >>> split.record_file, split.folds_frozen, split.subsets_frozen
    ('by_group_5folds.frozen.json', True, True)
    >>> split.declared_task_sets
    ('task_fit', 'task_select', 'task_evaluate')
    >>> split.assignment_hash == split.record["assignment_hash"]
    True

    A file changed after it was frozen is refused. The next example copies
    the demo's ``splits/`` into the folder ``my-read_frozen_split`` where you
    run it, and moves one person to another fold. Delete the folder before
    you run it again: ``shutil.copytree`` refuses a folder that exists.

    >>> import shutil
    >>> import pandas as pd
    >>> folder = shutil.copytree("riseup-demo-study/splits", "my-read_frozen_split/splits")
    >>> moved = pd.read_parquet(f"{folder}/by_group_5folds.parquet")
    >>> moved.loc[0, "task_fold"] = 0
    >>> moved.to_parquet(f"{folder}/by_group_5folds.parquet", index=False)
    >>> read_frozen_split("my-read_frozen_split", "by_group_5folds")
    Traceback (most recent call last):
        ...
    ValueError: splits/by_group_5folds.parquet holds folds …, and by_group_5folds.frozen.json froze folds …: the outer folds changed after they were frozen
    """
    root = paths.location(root, filesystem)
    if not schema.ID_PATTERN.fullmatch(name):
        raise ValueError(f"{name!r} is not a split name: it becomes a file name ({schema.ID_PATTERN.pattern})")
    directory = paths.join(root, SPLITS_DIRNAME)
    path = paths.join(directory, f"{name}.parquet")
    if not paths.exists(path, filesystem):
        raise FileNotFoundError(f"no split {name!r}: {SPLITS_DIRNAME}/{name}.parquet does not exist")
    _price(path, f"{SPLITS_DIRNAME}/{name}.parquet", filesystem=filesystem, byte_budget=byte_budget,
           force_full_read=force_full_read)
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
    """Write a split into a dataset folder and freeze it.

    A *split*, ``splits/<name>.parquet`` in the dataset folder, says which
    participants an analysis uses for what: ``riseup.preprocessing.read_frozen_split``
    describes its columns. *Freezing* it writes, beside the file, a freeze
    record holding *fingerprints*, short codes computed from who is in which
    set, which change if anyone moves. A split whose people move afterwards
    is then refused when it is read, so an analysis can say exactly which
    people it used. Use this function to save and freeze a split
    you drew yourself, in Python. ``python -m riseup.run.split``, which draws
    a split or reads one from a file, saves it through this function too.

    The function checks the frame as ``read_frozen_split`` checks a file (its
    Notes list the checks), writes it as ``splits/<name>.parquet`` without
    its index, as checked (with ``pretrain_set`` where the frame has none,
    below), and writes the freeze record ``splits/<name>.frozen.json``,
    holding the fingerprints, the ``provenance`` you give, which says how the
    split was drawn, and the time. The frame you pass is not changed.

    A name already frozen is not given another split silently:

    - the same people in each set and fold, and the same matched sets where
      they are given: the existing record is returned, so the ``provenance``
      given is not recorded, and nothing is written, unless the split's file
      had been deleted, when it is written again from the frame;
    - the same people in each pre-training set and fold, with ``task_set``
      added to a split frozen without it: the sets are added without
      ``overwrite``, since nobody moves. The record is carried forward, its own
      ``provenance`` and time included, with the new sets' fingerprint added,
      and the previous record is kept beside it as
      ``<name>.frozen.<stamp>.json``, ``<stamp>`` the time in UTC
      (``_FROZEN.<stamp>.json`` for a split recorded in
      ``splits/_FROZEN.json``);
    - anything else: refused, unless ``overwrite=True``, which replaces the
      split and keeps the previous record beside the new one, as above.

    A file under the name with no record is not frozen, but it too is
    replaced by another split only with ``overwrite=True``; with the same
    people in each set and fold it is frozen, the file written again from
    the frame.

    Two changes are refused even with ``overwrite=True``. A split whose
    record RISE UP did not write is not replaced: one recorded in
    ``splits/_FROZEN.json``, one whose record's ``frozen_by`` names other
    software, or one whose record has no ``frozen_by`` and holds the
    fingerprint of matched sets. Adding ``task_set`` is the one change such
    a split takes. And on a split whose record holds the fingerprints of
    both its matched sets and its training, model-selection and evaluation
    sets, a freeze that would change or remove those three sets is refused,
    so that no choice comes to depend on the evaluation set. Freeze the
    changed split under a new name.

    When a split that had matched sets is replaced by one frozen without
    them, the old sets are moved aside, as
    ``<name>_matching.<stamp>.parquet``, so that nothing reads them as the
    new split's.

    Parameters
    ----------
    root : str or pathlib.Path
        The dataset folder to write into; ``splits/`` is made in it when it
        does not exist. A cloud location such as ``"gs://bucket/study"`` is
        accepted when ``filesystem`` is given.
    name : str
        The split's name, which becomes its file name: only letters, digits,
        ``.``, ``_`` and ``-``. A split drawn anew is best frozen under a new
        name (``my_split_v2`` after ``my_split_v1``), so that an analysis
        already run on the old one still names the people it used.
    frame : pandas.DataFrame
        One row per participant, with these columns:

        - ``participant_id``: the participant's identifier, as text.
        - ``pretrain_set``, optional: ``pretrain_fit`` for the people a
          model is pre-trained on, ``pretrain_select`` for those used to
          choose between models during pre-training, ``pretrain_held_out``
          for those held out from pre-training, or empty for someone in no
          set. A study that pre-trains no model gives everyone
          ``"pretrain_held_out"``, or leaves the column out, which means the
          same: the split is written with the column, ``pretrain_held_out``
          on every row, and has the same fingerprint either way. The folds
          and the three sets below are cut from those people only.
        - ``task_fold``, optional: each held-out participant's fold, a whole
          number counted from 0, with no fold empty; empty on every other
          row.
        - ``task_set``, optional: each held-out participant's set,
          ``task_fit``, ``task_select`` or ``task_evaluate``; empty on every
          other row.

        Any other column is written as it is, and enters no fingerprint.
    provenance : mapping
        How the split was drawn. Required: it has no default. The function
        checks only that it is a mapping that can be written as JSON: text,
        numbers, ``True``, ``False``, ``None``, and lists and mappings of
        them. Python's ``int`` and ``float`` pass, and so does NumPy's
        ``float64``, which is a Python ``float``; NumPy's whole numbers, ``float32`` and
        ``bool_``, and pandas timestamps, are refused (convert them with
        ``int()``, ``float()``, ``bool()`` or ``str()``). It saves the mapping
        in the record as JSON gives it back (a tuple becomes a list) and reads
        nothing in it. Record what someone would need to draw the split
        again. For a split drawn in Python, as in the example:
        ``"strategy": "supplied"``, since RISE UP did not draw it;
        ``source``, how it was drawn, in words; and the ``seed``, the number
        of folds (``n_folds``) and what it was balanced on (``balanced_on``,
        a list of ``{"labelling": <label file>}`` or
        ``{"column": <participants column>}`` in the order balanced). Notes
        say which entries RISE UP reads later.
    filesystem : pyarrow.fs.FileSystem, optional
        The filesystem holding ``root``, for a folder in cloud storage. By
        default, the local disk.
    overwrite : bool, default False
        Replace a split frozen under ``name`` with a different one, or a file
        under ``name`` that has no record. A previous record is kept beside
        the new one as ``splits/<name>.frozen.<stamp>.json``. The two changes
        refused even so are described above.
    subsets_from : mapping, optional
        Where the frame's ``task_set`` came from, saved in the record under
        ``subsets`` with the time it was frozen:
        ``{"from": "folds", "mapping": {...}}`` for sets made of whole folds,
        the mapping naming each set's folds, such as
        ``{"task_fit": [2, 3, 4], "task_select": [1], "task_evaluate": [0]}``;
        or ``{"from": "fractions", "fractions": {...}}`` for sets drawn
        person by person in given shares. By default ``{"from": "supplied"}``,
        sets the study wrote itself. Like ``provenance``, it must be a mapping
        that can be written as JSON. It is not used when the frame has no
        ``task_set``.
    matched_sets : pandas.DataFrame, optional
        Matched sets to freeze with the split: for each case of a label file,
        the people held out from pre-training it is compared with, and the
        days each contributes, so that every analysis that reads them
        compares the same people over the same days. One row per member of a
        set, with the columns ``set_id`` (a whole number naming the set);
        ``task``, ``labelling`` and ``case_state`` (the kind of analysis, the
        label file and the case's category the set is for; the supervised
        analysis that reads matched sets takes only those whose ``task`` is
        ``"trait"``); ``role`` (``"case"`` or
        ``"control"``); ``participant_id``; ``rank`` (0 for the case, 1, 2,
        … for its controls); ``window_start`` and ``window_end`` (the first
        and last day the member contributes); and, optionally,
        ``match_rule`` (0 for the study's own matching rule, 1 to 3 for the
        fallbacks it tried in turn, the same on every row of a set). The
        frame must have ``task_fold``. Every member must be in
        ``pretrain_held_out`` and have days that do not end before they
        start; each set must have exactly one case, distinct ranks, and lie
        inside one fold, and inside one of the three sets where the frame has
        ``task_set``. ``task``, ``labelling`` and ``case_state`` are not
        checked here: an analysis that finds no set matching its own refuses
        to run. The sets are written as ``splits/<name>_matching.parquet``
        and their fingerprint is saved in the record.
    dry_run : bool, default False
        Make every check and write nothing: the record that would be in force
        is returned, and whatever a real call would refuse is refused.
    report : dict, optional
        A dictionary to fill with two entries: ``written``, whether anything
        was written, and ``unchanged``, whether the split was already frozen
        exactly so. An unchanged split writes nothing, unless its file had
        been deleted: the file is then written again from the frame.
    task_sets : list of str, optional
        The sets the people held out from pre-training are divided among. By
        default, ``None``, all three, each of which must hold someone when
        the frame has ``task_set``. ``["task_select", "task_evaluate"]``, in
        either order, declares a model-selection set and an evaluation set
        with nobody in the training set, for a method that fits nothing
        across people, such as one that learns each person from their own
        recordings. The frame must then have ``task_set``, with no
        ``task_fit``, and its ``task_fold``, where it has one, must be 1 for
        the model-selection set and 0 for the evaluation set. The
        declaration is saved in the record under ``task_sets``, and
        ``read_frozen_split`` checks the file against it. The three sets
        listed in any order are the same as the default, and nothing is
        saved. Any other value is refused.

    Returns
    -------
    dict
        The freeze record in force: the one written (with ``dry_run``, the
        one that would be), or the existing one when nothing changed. Its
        entries:

        - ``split``: the name.
        - ``file``: ``"splits/<name>.parquet"``.
        - ``assignment_hash``: the fingerprint of who is in which
          pre-training set, 16 hexadecimal characters.
        - ``fold_assignment_hash``: the fingerprint of who is in which fold,
          or ``None`` when the frame has no ``task_fold``.
        - ``provenance``: as given.
        - ``frozen``: the time of the freeze, in UTC, to the second, in ISO
          8601.
        - ``frozen_by``: the function that wrote the record, by its full
          name, which is how RISE UP tells its own records from others'.
        - ``subset_assignment_hash`` and ``subsets``, when the frame has
          ``task_set``: the fingerprint of who is in which of the three sets,
          and ``subsets_from`` with the time it was frozen.
        - ``matching_hash``, with matched sets: their fingerprint.
        - ``task_sets``, with the declaration
          ``["task_select", "task_evaluate"]``.

        A record to which ``task_set`` was added keeps its first
        ``provenance`` and ``frozen``.

    Raises
    ------
    TypeError
        If ``provenance`` is not given.
    ValueError
        If ``root`` is a cloud location and no ``filesystem`` is given; if
        ``name`` holds a character other than those above; if
        ``provenance`` or ``subsets_from`` is not a mapping that can be
        written as JSON; if ``task_sets`` is neither of the two declarations;
        if the frame fails a check that ``read_frozen_split`` makes; if
        ``matched_sets`` is given and the frame has no ``task_fold``, or a
        set fails its checks; if the name is frozen with other pre-training
        sets, folds, training, model-selection and evaluation sets or matched
        sets, or holds a file with no record and other sets, and
        ``overwrite`` is ``False``; if a file under the name has no record
        and fails a check that ``read_frozen_split`` makes, while
        ``overwrite`` is ``False``, with that file's error; if the split's
        record was not written by RISE UP and the freeze would change
        anything but add ``task_set``, whatever ``overwrite`` says; if the
        freeze would change or remove the three sets of a split frozen with
        them and with matched sets, whatever ``overwrite`` says; or if
        ``task_set`` added to a frozen split would put the members of one of
        its matched sets in two different sets, or the split's matched-sets
        file is larger than 3 GiB, RISE UP's budget for one read.

    See Also
    --------
    - ``riseup.preprocessing.read_frozen_split``: read a split back,
      checked against its freeze record.
    - ``riseup.preprocessing.list_splits``: the names of the splits a
      dataset folder holds.
    - ``riseup.preprocessing.read_participants``: read the participants
      file, such as the groups a split is balanced on.

    Notes
    -----
    RISE UP reads these entries of the record later, where they are
    present:

    - the dashboard's Study design tab, in its table of splits, describes
      how each was made from ``provenance``: one whose ``strategy`` is
      ``"supplied"`` as supplied by the study, with its ``source`` (or "a
      file" without one); one whose ``strategy`` is ``"hash"``, which is how
      RISE UP draws, as drawn by RISE UP; an empty one as saved before RISE
      UP recorded how; and any other as drawn by the study, with its
      ``strategy`` in quotes. A drawn one is shown with what it records of
      ``n_folds``, ``fractions``, ``subsets``, ``balanced_on`` and ``seed``;
    - under a Hold-out or a Nested cross-validation design, the same tab
      says what the split is balanced on, from ``balanced_on``; under a
      Hold-out design it also says which folds became which set, from a
      ``subsets_from`` of ``"folds"`` whose mapping names folds for all
      three sets;
    - ``label_versions`` in ``provenance``, a mapping from a label file's
      name to the ``label_source_version`` the split was drawn from, makes
      an experiment refuse a task that reads that label file at another
      version;
    - ``stratified_on`` in ``provenance``, ``{"labelling": <label file>}``,
      which ``python -m riseup.run.split`` writes for a split balanced on a
      label file, changes the advice an experiment gives when it refuses a
      split because one of its folds holds none of one of the analysis's
      groups.

    Examples
    --------
    The example draws a split by hand, in a copy of the demo dataset
    ``riseup-demo-study``: 20 invented people, half of them cases and half
    controls. Make the demo first, in a terminal:

    ```bash
    python -m riseup.run.demo --data-root riseup-demo-study --kind longitudinal --participants 20
    ```

    The copy, ``my-freeze_split``, is made where you run the example. Delete
    it before you run the example again: ``shutil.copytree`` refuses a folder
    that exists. Each participant's group is in the participants file, which
    has a row for each recording session of each participant:

    >>> import shutil
    >>> import pandas as pd
    >>> from riseup.preprocessing import freeze_split, read_frozen_split, read_participants
    >>> folder = shutil.copytree("riseup-demo-study", "my-freeze_split")
    >>> people = read_participants(folder).drop_duplicates("participant_id")
    >>> people["group"].value_counts().sort_index()
    group
    case       10
    control    10
    Name: count, dtype: int64

    The split shuffles the people with a seed and deals each group in turn
    into five folds, so that every fold holds two cases and two controls.
    Fold 0 becomes the evaluation set, fold 1 the model-selection set and
    the others the training set. The demo pre-trains no model, so everyone
    is held out from pre-training:

    >>> people = people.sample(frac=1, random_state=7)
    >>> split = pd.DataFrame({
    ...     "participant_id": people["participant_id"],
    ...     "pretrain_set": "pretrain_held_out",
    ...     "task_fold": people.groupby("group").cumcount() % 5,
    ... })
    >>> split["task_set"] = split["task_fold"].map({0: "task_evaluate", 1: "task_select"}).fillna("task_fit")
    >>> pd.crosstab(people["group"], split["task_fold"])
    task_fold  0  1  2  3  4
    group
    case       2  2  2  2  2
    control    2  2  2  2  2

    The provenance says how the split was drawn, so that it can be drawn
    again, and ``subsets_from`` which folds became which set:

    >>> how = {
    ...     "strategy": "supplied",
    ...     "source": "a seeded shuffle in pandas, each group dealt to the folds in turn",
    ...     "seed": 7,
    ...     "n_folds": 5,
    ...     "balanced_on": [{"column": "group"}],
    ... }
    >>> made = {"from": "folds", "mapping": {"task_fit": [2, 3, 4], "task_select": [1], "task_evaluate": [0]}}
    >>> record = freeze_split(folder, "by_hand", split, provenance=how, subsets_from=made)
    >>> list(record)
    ['split', 'file', 'assignment_hash', 'fold_assignment_hash', 'provenance', 'frozen', 'frozen_by', 'subset_assignment_hash', 'subsets']
    >>> record["file"], record["frozen"], record["frozen_by"]
    ('splits/by_hand.parquet', '…+00:00', 'riseup…freeze_split')

    It reads back, checked against its record:

    >>> read_frozen_split(folder, "by_hand").subsets_frozen
    True

    The same split again writes nothing, and a split with other folds is
    refused under the same name:

    >>> report = {}
    >>> again = freeze_split(folder, "by_hand", split, provenance=how, subsets_from=made, report=report)
    >>> report
    {'written': False, 'unchanged': True}
    >>> other = split.assign(task_fold=(split["task_fold"] + 1) % 5)
    >>> freeze_split(folder, "by_hand", other, provenance=how, subsets_from=made)
    Traceback (most recent call last):
        ...
    ValueError: split 'by_hand' is frozen (splits/by_hand.frozen.json) with another assignment, other outer folds or other matched sets. …
    """
    import datetime as dt
    import io as _io

    root = paths.location(root, filesystem)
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
                         else f"its record says it was frozen by {previous[FROZEN_BY_KEY]!r}"
                         if FROZEN_BY_KEY in previous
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
    stamp = now.strftime(_STAMP_FORMAT)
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
            "them to be replaced (overwrite=True)")
    return frame, used


def add_subsets(
    root: paths.StorePath,
    name: str,
    mapping: t.Mapping[str, t.Iterable[int]] | None = None,
    *,
    filesystem=None,
    byte_budget: int | None = None,
    force_full_read: bool = False,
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
        What :func:`read_frozen_split`, :func:`subsets_from_frozen_folds` or :func:`freeze_split` refuses.
    """
    frozen = read_frozen_split(root, name, filesystem=filesystem, byte_budget=byte_budget,
                               force_full_read=force_full_read)
    frame, used = subsets_from_frozen_folds(frozen, mapping, replace=overwrite)
    return freeze_split(root, name, frame, provenance=frozen.record.get("provenance") or {}, filesystem=filesystem,
                        overwrite=overwrite, subsets_from={"from": SUBSETS_FROM_FOLDS, "mapping": used},
                        dry_run=dry_run)


def record_file_in_force(root: paths.StorePath, name: str, *, filesystem=None) -> str | None:
    """The file name of split ``name``'s freeze record in force (its own, or the legacy one naming it), or ``None``.

    A cloud ``root`` without ``filesystem`` raises ``ValueError``.
    """
    root = paths.location(root, filesystem)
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
    force_full_read: bool = False,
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
    force_full_read : bool
        Read the file whatever its size (``--force-full-read``).

    Returns
    -------
    pandas.DataFrame
        ``splits.MATCHED_SET_COLUMNS``: ``participant_id`` a string, ``set_id``
        and ``rank`` ``int64``, the windows dates at midnight.

    Raises
    ------
    FileNotFoundError
        No matched-sets file.
    MatchedSetsNotFrozen
        The record holds no fingerprint of them (without ``allow_unfrozen``).
    ValueError
        Missing or malformed columns; a member outside ``pretrain_held_out``; a set across
        outer folds or task sets, or without exactly one case; a window ending before it
        starts; a fingerprint other than the record's; over the byte budget
        (``io.budget.OverBudget``), unless ``force_full_read``; a cloud
        ``root`` without ``filesystem``.
    """
    root = paths.location(root, filesystem)
    directory = paths.join(root, SPLITS_DIRNAME)
    where = f"{SPLITS_DIRNAME}/{matching_file(frozen.name)}"
    path = paths.join(directory, matching_file(frozen.name))
    if not paths.exists(path, filesystem):
        raise FileNotFoundError(f"split {frozen.name!r} has no matched sets: {where} does not exist")
    _price(path, where, filesystem=filesystem, byte_budget=byte_budget, force_full_read=force_full_read)
    frame = check_matched_sets(
        _read_parquet(path, filesystem), task_folds=frozen.task_folds,
        task_sets=frozen.task_sets if splits.TASK_SET_COLUMN in frozen.frame.columns else None, where=where)
    computed = splits.matched_sets_hash(frame)
    recorded = None if frozen.record is None else frozen.record.get(MATCHING_RECORD_KEY)
    if recorded is None:
        if not allow_unfrozen:
            held = (f"{frozen.record_file} records no {MATCHING_RECORD_KEY}" if frozen.record is not None
                    else f"split {frozen.name!r} was read with no freeze record")
            raise MatchedSetsNotFrozen(f"{where} is not frozen: {held}; pass allow_unfrozen=True to read it anyway")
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


def recorded_cut_points(frozen: FrozenSplit, column: str, *, groups: int) -> tuple[float, ...]:
    """The cut points a split's freeze record holds for a participants column: the bands its study drew it with.

    Read from the record's provenance under ``<column>_cut_points`` (:data:`CUT_POINTS_SUFFIX`). A value's band
    among them is ``tables.bands.band_of``'s. A record without them, or with others than ``groups`` bands need, is
    refused: nothing is cut in their place.

    Parameters
    ----------
    frozen : FrozenSplit
        The split, as :func:`read_frozen_split` returns it.
    column : str
        The participants column the study banded.
    groups : int
        The number of bands the reader asks for, at least 2: one more than the cut points.

    Returns
    -------
    tuple of float
        ``groups − 1`` cut points, ascending. Equal ones are possible: they leave a band empty.

    Raises
    ------
    ValueError
        The split has no freeze record; its provenance holds no cut points of ``column``; they are not ascending
        finite numbers; or they are not ``groups − 1``.
    """
    key = f"{column}{CUT_POINTS_SUFFIX}"
    if frozen.record is None:
        raise ValueError(f"split {frozen.name!r} has no freeze record, so nothing records the cut points of "
                         f"{column!r} it was drawn with ({key})")
    provenance = frozen.record.get("provenance") or {}
    if key not in provenance:
        raise ValueError(f"the freeze record of split {frozen.name!r} ({SPLITS_DIRNAME}/{frozen.record_file}) holds "
                         f"no {key} in its provenance: it does not say where {column!r} was cut into bands")
    held = provenance[key]
    numbers = isinstance(held, (list, tuple)) and all(
        isinstance(c, (int, float)) and not isinstance(c, bool) and math.isfinite(c) for c in held)
    if not numbers or any(b < a for a, b in zip(held, held[1:])):
        raise ValueError(f"the freeze record of split {frozen.name!r} holds {key} {held!r}, not a list of ascending "
                         "finite numbers")
    if len(held) != int(groups) - 1:
        raise ValueError(f"the freeze record of split {frozen.name!r} holds {len(held)} cut point(s) of {column!r} "
                         f"({key}), which make {len(held) + 1} band(s), not the {groups} asked for")
    return tuple(float(c) for c in held)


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

    Raises
    ------
    ValueError
        A cloud ``root`` without ``filesystem``.
    """
    root = paths.location(root, filesystem)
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
            f"root's labels/ and splits/ (for example under novelty/archive/{split}/) first"
            for split, labellings in clashes.items()))
