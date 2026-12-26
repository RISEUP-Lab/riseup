"""The covariates table: discovery, the gate, and the read rule of a **supplied** table.

A covariate is a dated fact about a person from outside the wearable record: a
weight reading, the first record of a condition, a day with a care contact. The
table is long, one row per fact::

    participant_id   date         name           value
    sub-001          2019-03-02   weight         70.0
    sub-001          2020-11-17   event_a        1.0
    sub-001          2021-01-08   contact_day    1.0

It sits at the dataset root beside ``participants`` as ``covariates.{parquet,
csv,tsv}`` (exactly one), with a dictionary ``covariates.json`` saying what each
``name`` is::

    {"weight": {"kind": "measurement", "unit": "kg", "derived_from": [],
                "description": "Body weight; implausible readings dropped"}}

Like ``participants``, it is **supplied by the dataset owner and never written by
the package**; this module finds it, gates it and reads values out of it.

Three kinds, and how each is read
---------------------------------
``kind`` decides what a row means and how :func:`as_of` reads it, always
**strictly before** the reference date (a unit's first day, so a record dated on
that day is not seen):

- a **measurement** is a number read on a date. Read as the last value no older
  than ``max_age_days``; when there is none, NaN, and a companion column
  ``<name>__missing`` is 1;
- an **event** is a row saying "first recorded on this date", value 1. Read as
  1 when any row is dated before, else 0. It means "recorded before", never "has
  the condition". It takes no age limit: the table holds first records only, so
  "recorded in the last *X* days" cannot be computed from it;
- a **count** row is one occurrence on a date, value 1. Read as the number of
  rows in the last ``max_age_days`` days, which is required.

``max_age_days`` changes what a value means, so it has no default:
a caller states it per name in ``inputs``, ``None`` included.

``derived_from`` and the leakage rule
-------------------------------------
Each dictionary entry lists, in ``derived_from``, whose records the covariate
overlaps (a condition's name, say). A task declares, in its
``defined_by``, whose records decide who is a case or a control. A covariate
whose ``derived_from`` meets ``defined_by`` would carry the label into the
prediction, so :func:`check_set` refuses it. The package never interprets the
words; it only intersects them. A set may exempt names, with a reason, only if
it holds nothing else (a set of care-use covariates, say).

What is checked
---------------
Structure, never meaning: the columns and their types, identifiers, dates at
midnight, finite values, the key, every name in the dictionary, the dictionary's
own shape, and value 1 on event and count rows. A date written as text is read
only in ISO 8601 (``2025-02-18`` or ``20250218``); one in another form is named by
its rows. Cleaning (bounds, units) is the
writer's, stated in ``description``; the reader trusts the values, as it trusts
``participants``. Messages carry counts and names, never a participant id.
"""

from __future__ import annotations

import hashlib
import json
import numbers
import typing as t
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from riseup.preprocessing import schema
from riseup.preprocessing.io import budget, paths
from riseup.preprocessing.io.paths import StorePath
from riseup.preprocessing.tables import participants as participants_table

#: Basename of the supplied table, without an extension: ``covariates.{parquet,csv,tsv}``.
COVARIATES_STEM: str = "covariates"

#: The dictionary beside the table. Never read as data.
DICTIONARY_FILENAME: str = "covariates.json"

#: The three kinds a dictionary entry may declare.
KINDS: tuple[str, ...] = ("measurement", "event", "count")

#: Suffix of a measurement's missingness column in :func:`as_of`'s output.
MISSING_SUFFIX: str = "__missing"

#: The keys of a dictionary entry, exactly these.
DICTIONARY_KEYS: tuple[str, ...] = ("kind", "unit", "derived_from", "description")

#: The table's key.
KEY: list[str] = ["participant_id", "date", "name"]

_TABLE = "covariates"
_MEASUREMENT, _EVENT, _COUNT = KINDS


class CovariateSetError(ValueError):
    """A covariate set or its read limits refused by :func:`check_set` or :func:`check_inputs`."""


# --- discovery and reading --------------------------------------------------


def find_covariates_file(root: StorePath, *, filesystem=None) -> StorePath | None:
    """Locate the root's covariates table, or ``None`` when it supplies none.

    Parameters
    ----------
    root : Path or str
        Dataset root, or a bucket URI (with ``filesystem``).
    filesystem : pyarrow.fs.FileSystem, optional
        Required for a ``gs://`` root.

    Returns
    -------
    Path or str or None
        The one ``covariates.{tsv,csv,parquet}``; ``None`` when there is none.
        A root may legitimately supply no covariates.

    Raises
    ------
    ValueError
        If several formats are present (the study's choice, not the package's),
        or a ``gs://`` root comes without a filesystem.
    """
    try:
        return participants_table.find_participants_file(
            root, filesystem=filesystem, stem=COVARIATES_STEM
        )
    except FileNotFoundError:
        return None


def _dictionary_path(root: StorePath, filesystem) -> StorePath:
    return paths.join(paths.location(root, filesystem), DICTIONARY_FILENAME)


def covariates_bytes(root: StorePath, *, filesystem=None) -> int | None:
    """Bytes a :func:`read_covariates` moves: the table file plus the dictionary.

    From the file system's metadata only; nothing is opened. ``None`` when either
    file is absent, so :func:`io.budget.refusal` refuses rather than prices the
    read as free.

    Parameters
    ----------
    root : Path or str
        Dataset root, or a bucket URI (with ``filesystem``).
    filesystem : pyarrow.fs.FileSystem, optional
        Required for a ``gs://`` root.

    Returns
    -------
    int or None
    """
    table = find_covariates_file(root, filesystem=filesystem)
    dictionary = _dictionary_path(root, filesystem)
    if table is None or not paths.exists(dictionary, filesystem):
        return None
    return int(paths.size(table, filesystem)) + int(paths.size(dictionary, filesystem))


def read_covariates(
    root: StorePath,
    *,
    filesystem=None,
    names: Sequence[str] | None = None,
    byte_budget: int | None = None,
    force_full_read: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Read the covariates table of a dataset folder, with its dictionary.

    A *covariate* is a dated fact about a participant from outside the
    wearable recording: a weight measured on a day, the first record of a
    condition, a day with a contact with a clinic. A study supplies its
    covariates, as it supplies its participants file, and RISE UP only reads
    them. They sit in the dataset folder as one table,
    ``covariates.tsv``, ``covariates.csv`` or ``covariates.parquet``, with one
    row per fact and four columns: ``participant_id``, ``date``, ``name``
    (which covariate) and ``value``. Beside it, the dictionary
    ``covariates.json`` says what each name is.

    Use this function to look at a study's covariates. It returns the table
    and the dictionary as they are, and checks neither:
    ``riseup.preprocessing.check_covariates`` says what is wrong with them.
    It restores the types that the file did not keep, by the rules
    ``riseup.preprocessing.read_labelling`` reads a label file with, and
    changes nothing else: no column is
    renamed, dropped or added, and no value is repaired, so a mistake in the
    file is still there to be seen.

    Parameters
    ----------
    root : str or pathlib.Path
        The dataset folder: the one holding the covariates table. A cloud
        location such as ``"gs://bucket/study"`` is accepted when
        ``filesystem`` is given.
    filesystem : pyarrow.fs.FileSystem, optional
        The filesystem holding ``root``, for a folder in cloud storage. By
        default, the local disk. All three file formats can be read from
        cloud storage.
    names : list of str, optional
        Read only the rows of these covariates, such as ``["weight"]``. A
        Parquet file is filtered as it is read, and a CSV or TSV file is read
        whole and then filtered. The dictionary is returned whole either way.
        By default, every row.
    byte_budget : int, optional
        The most bytes the table and the dictionary together may hold: a
        larger read is refused before either file is opened, unless
        ``force_full_read`` is set. The whole files are measured, even when
        ``names`` asks for some rows only. By default, 3 GiB.
    force_full_read : bool, default False
        Read the files whatever their size.

    Returns
    -------
    table : pandas.DataFrame
        One row per row of the file, with the file's columns in the file's
        order. ``participant_id`` and ``name`` come back as pandas strings
        where they hold text, ``date`` as ``datetime64[ns]`` where every
        value is a date (Notes), and ``value`` as ``float64`` where it holds
        numbers, whole ones included. A column that holds anything else, and
        any other column, has the type that pandas gave it on reading, which
        for a Parquet file is the type stored in the file.
    dictionary : dict
        ``covariates.json`` as parsed: each covariate's name mapped to an
        entry with four keys. ``kind`` says what a row of it means: a
        ``"measurement"`` is a number read on a date, such as a weight; an
        ``"event"`` is the first record of something, on its date, with the
        value 1; a ``"count"`` is one occurrence on a date, with the value 1.
        ``unit`` is the measurement's unit, or ``None``. ``derived_from``
        lists the records the covariate was made from, so that an analysis
        can refuse a covariate made from the records that decide who is in
        each of its groups. ``description`` says in words what the covariate
        is, and how it was cleaned.

    Raises
    ------
    FileNotFoundError
        If the folder holds no covariates table, or does not exist; if it
        holds the table without ``covariates.json``.
    ValueError
        If the folder holds more than one covariates table; if the files
        hold more than ``byte_budget`` bytes; if ``covariates.json`` is not
        a JSON object; if the table cannot be read as a table (a CSV or TSV
        file that is not saved as UTF-8 text, or is empty); if ``names`` is
        a single name given as text rather than a list; if ``root`` is a
        cloud location and no ``filesystem`` is given.

    See Also
    --------
    - ``riseup.preprocessing.check_covariates``: check the table and the
      dictionary, and say what is wrong with them.
    - ``riseup.preprocessing.read_participants``: read the participants
      file, whose ``participant_id`` the covariates share.

    Notes
    -----
    A CSV or TSV file is read as the participants file is. Only an empty
    cell and ``n/a`` are read as missing: any other text, ``NA`` and
    ``None`` included, is read as it is written. ``participant_id`` is read
    as text, so that ``001`` keeps its zeros. The file must be saved as
    UTF-8. A Parquet file keeps its own types and its own missing values.

    Dates written as text, in any of the three formats, are taken as dates
    only when every value is a full calendar date in ISO 8601 without a time
    zone: ``2025-02-18``, or ``20250218``, ISO 8601's form without hyphens. A
    column holding any other value, such as ``03/04/2025``, ``2025`` or a
    date with a time zone, is left as the text it was read as, whichever row
    holds it, and ``check_covariates`` names the rows that hold one. A
    Parquet file may also store its dates as calendar dates or as times
    without a time zone, whatever their precision; times with a time zone
    and numbers are never read as dates. A date with a time of day, such as
    ``2025-02-18 09:30``, is read, and ``check_covariates`` reports it, since
    a covariate's date is a calendar day.

    Numbers in ``value`` are read as ``float64`` where nothing is lost, so
    the ``1`` of a table of events may be written ``1`` or ``1.0``. Text and
    true-or-false values are left as they are, and ``check_covariates``
    refuses their type.

    Examples
    --------
    The demo datasets hold no covariates, so the examples write a small
    invented table and its dictionary into the folder
    ``my-read_covariates``. A folder holding only these two files is enough
    for this function. Delete the folder before you run the examples again:
    ``folder.mkdir()`` refuses a folder that exists.

    >>> import json
    >>> from pathlib import Path
    >>> import pandas as pd
    >>> from riseup.preprocessing import read_covariates
    >>> folder = Path("my-read_covariates")
    >>> folder.mkdir()
    >>> pd.DataFrame({
    ...     "participant_id": ["sub-001", "sub-001", "sub-001", "sub-002"],
    ...     "date": ["2025-01-10", "2025-02-14", "2025-03-02", "2025-01-20"],
    ...     "name": ["weight", "condition_a", "weight", "clinic_contact"],
    ...     "value": [70.5, 1.0, 71.0, 1.0],
    ... }).to_csv(folder / "covariates.csv", index=False)
    >>> dictionary = {
    ...     "weight": {"kind": "measurement", "unit": "kg", "derived_from": [],
    ...                "description": "Body weight, measured at the clinic"},
    ...     "condition_a": {"kind": "event", "unit": None, "derived_from": ["condition_a"],
    ...                     "description": "First record of condition A"},
    ...     "clinic_contact": {"kind": "count", "unit": None, "derived_from": [],
    ...                        "description": "A day with a contact with the clinic"},
    ... }
    >>> with open(folder / "covariates.json", "w", encoding="utf-8") as file:
    ...     json.dump(dictionary, file, indent=2)

    The CSV file holds only text, and the dates came back as dates:

    >>> table, dictionary = read_covariates(folder)
    >>> table
      participant_id       date            name  value
    0        sub-001 2025-01-10          weight   70.5
    1        sub-001 2025-02-14     condition_a    1.0
    2        sub-001 2025-03-02          weight   71.0
    3        sub-002 2025-01-20  clinic_contact    1.0
    >>> str(table["participant_id"].dtype), str(table["date"].dtype)
    ('string', 'datetime64[ns]')
    >>> dictionary["condition_a"]["kind"]
    'event'

    Read one covariate's rows only:

    >>> read_covariates(folder, names=["weight"])[0]
      participant_id       date    name  value
    0        sub-001 2025-01-10  weight   70.5
    1        sub-001 2025-03-02  weight   71.0

    A dataset folder with no covariates table is told so:

    >>> read_covariates("riseup-demo-study")
    Traceback (most recent call last):
    ...
    FileNotFoundError: no covariates.{parquet,csv,tsv} at riseup-demo-study. …
    """
    path = find_covariates_file(root, filesystem=filesystem)
    location = paths.location(root, filesystem)
    if path is None:
        raise FileNotFoundError(
            f"no {COVARIATES_STEM}.{{{','.join(paths.SUPPORTED_FORMATS)}}} at {location}. "
            "The covariates table is supplied by the dataset owner; preprocessing does not "
            "produce it."
        )
    dictionary_path = _dictionary_path(root, filesystem)
    if not paths.exists(dictionary_path, filesystem):
        raise FileNotFoundError(
            f"{paths.basename(path)} at {location} has no {DICTIONARY_FILENAME}: a covariate "
            "without its kind and derived_from cannot be read."
        )
    message = budget.refusal(
        covariates_bytes(root, filesystem=filesystem), force=force_full_read, budget=byte_budget,
        hint="the covariates table is read whole; raise the budget for this one file",
        force_flag="force_full_read=True", budget_flag="byte_budget", root=root,
    )
    if message:
        raise budget.OverBudget(message)

    fmt = paths.basename(path).rsplit(".", 1)[-1].lower()
    wanted = None if names is None else _strings(names, "names")
    if fmt == "parquet" and wanted is not None:
        import pyarrow.parquet as pq

        source = path if filesystem is None else str(paths.fs_path(path, filesystem))
        frame = pq.read_table(source, filesystem=filesystem,
                              filters=[("name", "in", wanted)] if wanted else None).to_pandas()
        if not wanted:
            frame = frame.iloc[0:0]
    else:
        # The participants reader's own deserialiser: one definition of how a
        # supplied table is read in each format, local or remote. A tsv or csv
        # date is read as text, so that it is read from what is written rather
        # than from the number pandas would make of `20250218`.
        frame = participants_table._read_file(path, fmt, filesystem, text_columns=("date",))
        if wanted is not None and "name" in frame.columns:
            frame = frame.loc[frame["name"].isin(wanted).to_numpy(dtype=bool)].reset_index(drop=True)
    if "date" in frame.columns and str(frame["date"].dtype) != schema.COVARIATES_DTYPES["date"]:
        # The label reader's rule, in every format: a date type (`date32`, `timestamp[us]`), or text where every one
        # is a full calendar date in ISO 8601 with no time zone; anything else is left as it was read, and
        # `check_covariates` names its rows.
        dates = participants_table.dates_as_written(frame["date"])
        if dates is not None:
            frame["date"] = dates.astype(schema.COVARIATES_DTYPES["date"])
    if "value" in frame.columns:
        frame["value"] = participants_table.numbers_as_float64(frame["value"])
    for column, dtype in schema.COVARIATES_DTYPES.items():
        if dtype == schema.ID_DTYPE and column in frame.columns and frame[column].dtype == object:
            frame[column] = frame[column].astype(dtype)

    dictionary = json.loads(paths.read_text(dictionary_path, filesystem))
    if not isinstance(dictionary, dict):
        raise ValueError(f"{DICTIONARY_FILENAME} must be a JSON object {{name: entry}}, "
                         f"got {type(dictionary).__name__}")
    return frame, dictionary


# --- the gate ---------------------------------------------------------------


def _check_dictionary(dictionary: t.Any) -> list[str]:
    if not isinstance(dictionary, Mapping):
        return [f"{DICTIONARY_FILENAME}: must be a mapping {{name: entry}}, "
                f"got {type(dictionary).__name__}"]
    issues: list[str] = []
    for name, entry in dictionary.items():
        where = f"{DICTIONARY_FILENAME}[{name!r}]"
        if not isinstance(name, str) or not name:
            issues.append(f"{DICTIONARY_FILENAME}: a name must be a non-empty string, got {name!r}")
            continue
        if name.endswith(MISSING_SUFFIX):
            issues.append(f"{where}: a name may not end in {MISSING_SUFFIX!r}, which marks a "
                          "measurement's missingness column")
        if not isinstance(entry, Mapping):
            issues.append(f"{where}: must be a mapping with keys {schema.listed(DICTIONARY_KEYS)}")
            continue
        if set(entry) != set(DICTIONARY_KEYS):
            issues.append(f"{where}: keys must be exactly {schema.listed(DICTIONARY_KEYS)}, "
                          f"got {schema.listed(sorted(entry))}")
            continue
        if entry["kind"] not in KINDS:
            issues.append(f"{where}: kind must be one of {schema.listed(KINDS)}, got {entry['kind']!r}")
        if entry["unit"] is not None and not isinstance(entry["unit"], str):
            issues.append(f"{where}: unit must be a string or null")
        derived = entry["derived_from"]
        if not isinstance(derived, list) or not all(isinstance(d, str) and d for d in derived):
            issues.append(f"{where}: derived_from must be a list of non-empty strings "
                          "(possibly empty)")
        if not isinstance(entry["description"], str) or not entry["description"].strip():
            issues.append(f"{where}: description must be a non-empty string")
    return issues


def _token_values(table: pd.DataFrame) -> list[str]:
    """``value`` read as text because a tsv or csv wrote a token another tool uses for missing (``NA``), or ``[]``.

    A tsv or csv is read by the participants file's rule
    (``tables/participants.read_text_table``: only ``n/a`` and an empty cell
    are missing), so the token, its rows and people and the rule are named
    before the dtype refusal they cause. Counts are exact; no value but the
    token is named.
    """
    values = table["value"]
    if values.dtype != object:
        return []
    text = values.astype("string")
    token = text.isin(participants_table.MISSING_LOOKALIKES).fillna(False).to_numpy(dtype=bool)
    if not token.any():
        return []
    people = int(table.loc[token, "participant_id"].nunique())
    return [f"{_TABLE}: 'value' holds {schema.listed(sorted(set(text[token].astype(str))), quote=True)} on "
            f"{int(token.sum())} row(s) of "
            f"{people} participant(s): {participants_table.MISSING_RULE}. A covariate's value is a finite number, "
            "so a fact with no value has no row: delete those rows"]


def _unread_dates(table: pd.DataFrame) -> str | None:
    """``date`` left as read because a value in it is not a date (:func:`read_covariates`), with its rows, or ``None``.

    A date is read by the participants file's rule (``tables/participants.dates_as_written``): a date type, or text
    that is a full calendar date in ISO 8601 without a time zone, never a number. The rows are the table's as given,
    the first being row 1: the file's rows of values when :func:`read_covariates` read every name, but not when it
    read some (``names=``), and the table does not say which. The advice is true of every format, since
    :func:`read_covariates` reads dates by one rule in all three.
    """
    if pd.api.types.is_datetime64_dtype(table["date"].dtype):
        return None
    words = participants_table.unread_dates_named(table["date"], "date")
    if words is None:
        return None
    return (f"{_TABLE}: {words}, counting the table's first row as row 1 (the file's first row of values, when every "
            "name was read). Write each date in full, as 2025-02-18 or 20250218 with no time of day; a parquet file "
            "may store it as a date or a timestamp instead. A number is never read as a date, nor a date with a "
            "time zone")


def check_covariates(table: pd.DataFrame, dictionary: Mapping) -> list[str]:
    """Check a covariates table and its dictionary, and say what is wrong with them.

    A *covariate* is a dated fact about a participant from outside the
    wearable recording, such as a weight measured on a day; a study supplies
    its covariates as a table, ``covariates.{tsv,csv,parquet}``, and a
    dictionary, ``covariates.json``, which
    ``riseup.preprocessing.read_covariates`` reads. Use this function on what
    it returns, before an analysis reads the covariates, to learn whether
    RISE UP can use them and, if not, what to change. A problem is returned
    as a message that you can print, not raised as an error, and an empty
    list means that the table and the dictionary pass. An experiment that
    reads covariates refuses any of these problems in what it reads (the
    rows of the covariates it uses, and the whole dictionary), and
    ``python -m riseup.run.check_tables`` reports them.

    The checks:

    - the dictionary maps each covariate's name to an entry with exactly
      four keys: ``kind``, one of ``"measurement"``, ``"event"`` and
      ``"count"``; ``unit``, text or ``None``; ``derived_from``, a list of
      names, which may be empty; and ``description``, text that is not
      empty. A name may not end in ``__missing``, which RISE UP keeps for a
      column it adds when it reads a measurement;
    - the table has the columns ``participant_id``, ``date``, ``name`` and
      ``value``;
    - ``value`` holds no text that some other program writes for a missing
      value, such as ``NA`` or ``None``: in a CSV or TSV file a missing
      value is an empty cell or ``n/a``, and a fact with no value has no
      row;
    - ``date`` holds dates: a value that ``read_covariates`` could not read
      as a date is named with its row;
    - each column has its type: ``participant_id`` and ``name`` pandas
      strings, ``date`` ``datetime64[ns]``, and ``value`` ``float64``;
    - ``participant_id`` is filled on every row and holds only letters,
      digits, ``.``, ``_`` and ``-``, ``name`` is filled on every row, and
      no two rows have the same participant, date and name;
    - ``date`` is filled on every row, with no time of day;
    - ``value`` is a finite number on every row;
    - every name in the table is in the dictionary;
    - a row of an event or of a count has the value 1.

    When a column is missing, or has the wrong type, the checks after it
    cannot run, and only the problems found so far are returned: correct the
    table and call again. So too, while a date cannot be read, the checks
    that need it (no time of day, and the participant, date and name
    together) wait until it can.

    Parameters
    ----------
    table : pandas.DataFrame
        The covariates table, as ``read_covariates`` returns it. A table
        built in Python must carry the types above itself, since this
        function converts nothing.
    dictionary : dict
        The dictionary, as ``read_covariates`` returns it: each covariate's
        name mapped to its entry.

    Returns
    -------
    list of str
        Empty when the table and the dictionary pass every check; otherwise
        one message per problem. A message about rows counts them, and
        never names a participant. Only one about dates also shows rows:
        the first five, each with its value, counting the table's first row
        as row 1, which is the file's first row of values when
        ``read_covariates`` read every name.

    Raises
    ------
    AttributeError
        If ``table`` is not a pandas DataFrame. The problems of a table and
        its dictionary are returned in the list, not raised.

    See Also
    --------
    - ``riseup.preprocessing.read_covariates``: read the table and the
      dictionary from a dataset folder.
    - ``riseup.preprocessing.validate_participants_file``: the same kind of
      check for the participants file.

    Notes
    -----
    The checks are of form, not of meaning: no value is held to a range or
    a unit. Cleaning the values (dropping a weight that no one could weigh,
    say) is the study's, and the dictionary's ``description`` is where a
    study says how it was done.

    Examples
    --------
    The demo datasets hold no covariates, so the examples write a small
    invented table and its dictionary into the folder
    ``my-check_covariates``. Delete the folder before you run the examples
    again: ``folder.mkdir()`` refuses a folder that exists.

    >>> import json
    >>> from pathlib import Path
    >>> import pandas as pd
    >>> from riseup.preprocessing import check_covariates, read_covariates
    >>> folder = Path("my-check_covariates")
    >>> folder.mkdir()
    >>> dictionary = {
    ...     "weight": {"kind": "measurement", "unit": "kg", "derived_from": [],
    ...                "description": "Body weight, measured at the clinic"},
    ...     "condition_a": {"kind": "event", "unit": None, "derived_from": ["condition_a"],
    ...                     "description": "First record of condition A"},
    ... }
    >>> with open(folder / "covariates.json", "w", encoding="utf-8") as file:
    ...     json.dump(dictionary, file, indent=2)
    >>> rows = pd.DataFrame({
    ...     "participant_id": ["sub-001", "sub-001", "sub-002"],
    ...     "date": ["2025-01-10", "2025-02-14", "2025-01-20"],
    ...     "name": ["weight", "condition_a", "weight"],
    ...     "value": [70.5, 1.0, 82.0],
    ... })
    >>> rows.to_csv(folder / "covariates.csv", index=False)

    The table and its dictionary pass:

    >>> table, dictionary = read_covariates(folder)
    >>> check_covariates(table, dictionary)
    []

    A date written with slashes, which could be the 3rd of February or the
    2nd of March, is not read as a date, and its row is named; and an event
    is recorded with the value 2, where an event's row has the value 1:

    >>> rows.loc[1, "date"] = "03/02/2025"
    >>> rows.loc[1, "value"] = 2.0
    >>> rows.to_csv(folder / "covariates.csv", index=False)
    >>> for problem in check_covariates(*read_covariates(folder)):
    ...     print(problem)
    covariates: 'date' holds a value that is not a calendar date in ISO 8601 without a time zone on 1 row(s): row 2 ('03/02/2025'), counting the table's first row as row 1 …
    covariates: an event or count row has value 1.0; 1 row(s) of condition_a do not
    """
    # Pure: it reads no file and changes neither argument.
    issues = _check_dictionary(dictionary)
    missing = [c for c in schema.COVARIATES_COLUMNS if c not in table.columns]
    if missing:
        return issues + [f"{_TABLE}: missing required column(s) {schema.listed(missing)}. Required: "
                         f"{schema.listed(schema.COVARIATES_COLUMNS)}."]
    issues += _token_values(table)
    unread = _unread_dates(table)
    dtypes = schema.COVARIATES_DTYPES
    if unread:
        # Named by its rows rather than by its type; the other columns' types are still checked.
        issues.append(unread)
        dtypes = {column: dtype for column, dtype in dtypes.items() if column != "date"}
    try:
        schema._assert_columns_and_dtypes(table, schema.COVARIATES_COLUMNS, dtypes, _TABLE)
    except schema.SchemaError as exc:
        # Every later check assumes the declared types.
        return issues + [str(exc)]

    checks = [
        lambda: schema._assert_identifier(table, "participant_id", _TABLE, required=True),
        lambda: schema._assert_populated(table, "name", _TABLE),
    ]
    if not unread:  # the key holds the date, which is judged once it is read as one
        checks.append(lambda: schema._assert_unique_key(table, KEY, _TABLE))
    for check in checks:
        try:
            check()
        except schema.SchemaError as exc:
            issues.append(str(exc))

    dates = table["date"]
    if dates.isna().any():
        issues.append(f"{_TABLE}: 'date' must be populated, found {int(dates.isna().sum())} null(s)")
    if not unread:  # a time of day is read only from dates
        off_midnight = dates.notna() & (dates != dates.dt.normalize())
        if off_midnight.any():
            issues.append(f"{_TABLE}: 'date' must be at midnight (a calendar date), "
                          f"{int(off_midnight.sum())} row(s) carry a time of day")

    values = table["value"].to_numpy(dtype="float64", na_value=np.nan)
    not_finite = ~np.isfinite(values)
    if not_finite.any():
        issues.append(f"{_TABLE}: 'value' must be finite, {int(not_finite.sum())} row(s) are "
                      "null or infinite")

    names = table["name"].dropna()
    if isinstance(dictionary, Mapping):
        unknown = sorted(set(names.unique()) - set(dictionary))
        if unknown:
            shown = unknown[:10]
            issues.append(f"{_TABLE}: {len(unknown)} name(s) not in {DICTIONARY_FILENAME}: "
                          f"{schema.listed(shown)}{' ...' if len(unknown) > len(shown) else ''}")
        one_valued = [n for n, e in dictionary.items()
                      if isinstance(e, Mapping) and e.get("kind") in (_EVENT, _COUNT)]
        rows = table["name"].isin(one_valued).fillna(False).to_numpy(dtype=bool)
        not_one = rows & np.isfinite(values) & (values != 1.0)
        if not_one.any():
            bad = sorted(table.loc[not_one, "name"].unique())
            issues.append(f"{_TABLE}: an event or count row has value 1.0; "
                          f"{int(not_one.sum())} row(s) of {schema.listed(bad)} do not")
    return issues


def assert_covariates(table: pd.DataFrame, dictionary: Mapping) -> None:
    """Raise if a covariates table or its dictionary does not conform.

    Raises
    ------
    schema.SchemaError
        With every problem :func:`check_covariates` found.
    """
    issues = check_covariates(table, dictionary)
    if issues:
        raise schema.SchemaError(
            "covariates table does not conform:\n  - " + "\n  - ".join(issues)
        )


# --- sets: the read limits and the leakage rule -----------------------------


def _strings(value: t.Any, what: str) -> list[str]:
    # A bare string would be read character by character as a set of names.
    if isinstance(value, str) or not isinstance(value, Sequence | set | frozenset):
        raise CovariateSetError(f"{what} must be a list of strings, got {value!r}")
    if not all(isinstance(v, str) for v in value):
        raise CovariateSetError(f"{what} must be a list of strings, got {list(value)!r}")
    return list(value)


def _is_whole(limit: t.Any) -> bool:
    return isinstance(limit, numbers.Integral) and not isinstance(limit, bool | np.bool_) and limit >= 1


def check_inputs(dictionary: Mapping, inputs: Mapping[str, int | None]) -> None:
    """Refuse read limits that do not fit the names' kinds.

    Parameters
    ----------
    dictionary : Mapping
        The root's covariates dictionary.
    inputs : Mapping
        ``{name: max_age_days}``. A measurement takes a whole number of days
        (at least 1) or ``None``, which states "any age" explicitly; an event
        takes ``None`` only; a count takes a whole number only.

    Raises
    ------
    CovariateSetError
        Naming every problem: an empty ``inputs``; a name not in the dictionary;
        an event with a limit; a count without one; a limit that is not a whole
        number of at least 1 (booleans refused).
    """
    if not isinstance(inputs, Mapping):
        raise CovariateSetError(f"inputs must be a mapping {{name: max_age_days}}, got {inputs!r}")
    if not inputs:
        raise CovariateSetError("inputs names no covariate")
    problems: list[str] = []
    for name, limit in inputs.items():
        entry = dictionary.get(name) if isinstance(name, str) else None
        if entry is None:
            problems.append(f"{name!r} is not in {DICTIONARY_FILENAME}")
            continue
        kind = entry["kind"]
        if kind == _EVENT and limit is not None:
            problems.append(f"{name!r} is an event: its max_age_days must be null (the table holds "
                            f"first records only, so 'recorded in the last X days' cannot be read), "
                            f"got {limit!r}")
        elif kind == _COUNT and limit is None:
            problems.append(f"{name!r} is a count: it needs max_age_days, the window it counts over")
        elif limit is not None and not _is_whole(limit):
            problems.append(f"{name!r}: max_age_days must be a whole number of at least 1 or null, "
                            f"got {limit!r}")
    if problems:
        raise CovariateSetError("covariate inputs refused:\n  - " + "\n  - ".join(problems))


def set_conflicts(
    dictionary: Mapping, names: Sequence[str], defined_by: Sequence[str]
) -> dict[str, list[str]]:
    """Which of ``names`` were derived from records that ``defined_by`` names. **Pure.**

    Parameters
    ----------
    dictionary : Mapping
        The root's covariates dictionary.
    names : sequence of str
        Covariate names.
    defined_by : sequence of str
        What decides membership of the classes (a task's, or a report group's
        combined with its task's).

    Returns
    -------
    dict
        ``{name: sorted(derived_from ∩ defined_by)}`` for each name whose
        intersection is non-empty, in ``names``' order. Exemptions are not
        considered: the caller decides what a conflict means.

    Raises
    ------
    CovariateSetError
        When a name is not in the dictionary, or an argument is a bare string.
        Never on a conflict.
    """
    names = _strings(names, "names")
    families = set(_strings(defined_by, "defined_by"))
    unknown = [n for n in names if n not in dictionary]
    if unknown:
        raise CovariateSetError(f"not in {DICTIONARY_FILENAME}: {schema.listed(unknown)}")
    out: dict[str, list[str]] = {}
    for name in names:
        shared = sorted(set(dictionary[name]["derived_from"]) & families)
        if shared:
            out[name] = shared
    return out


def check_set(
    dictionary: Mapping,
    names: Sequence[str],
    defined_by: Sequence[str],
    *,
    exempt: Sequence[str] = (),
) -> None:
    """Refuse a covariate set that would read the records deciding the classes.

    Parameters
    ----------
    dictionary : Mapping
        The root's covariates dictionary.
    names : sequence of str
        The set's covariates.
    defined_by : sequence of str
        What decides membership of the task's classes.
    exempt : sequence of str, optional
        Names the set reads *despite* a conflict, under a reason the caller
        records. A set declaring any exemption may hold only exempt names, so an
        exemption cannot ride inside a larger set.

    Raises
    ------
    CovariateSetError
        Naming every problem: a name not in the dictionary; an exempt name not in
        ``names``; a non-exempt name in a set that declares an exemption; each
        covariate whose ``derived_from`` meets ``defined_by``, with the families.
    """
    names = _strings(names, "names")
    exempt = _strings(exempt, "exempt")
    _strings(defined_by, "defined_by")
    problems: list[str] = []
    unknown = [n for n in names if n not in dictionary]
    if unknown:
        problems.append(f"not in {DICTIONARY_FILENAME}: {schema.listed(unknown)}")
    stray = [n for n in exempt if n not in names]
    if stray:
        problems.append(f"exempt names the set does not read: {schema.listed(stray)}")
    if exempt:
        riders = [n for n in names if n not in exempt]
        if riders:
            problems.append(f"a set declaring an exemption holds only exempt names; "
                            f"not exempt: {schema.listed(riders)}")
    known = [n for n in names if n in dictionary]
    for name, families in set_conflicts(dictionary, known, defined_by).items():
        if name not in exempt:
            problems.append(f"{name!r} is derived from {schema.listed(families)}, which decide who is a case or a "
                            "control here: reading it would carry the label into the prediction")
    if problems:
        raise CovariateSetError("covariate set refused:\n  - " + "\n  - ".join(problems))


# --- the read rule ----------------------------------------------------------


def _day_numbers(dates: pd.Series) -> np.ndarray:
    return dates.to_numpy(dtype="datetime64[ns]").astype("datetime64[D]").astype(np.int64)


def as_of(
    table: pd.DataFrame,
    dictionary: Mapping,
    at: pd.DataFrame,
    *,
    inputs: Mapping[str, int | None],
) -> pd.DataFrame:
    """Read covariates for each row of ``at``, strictly before its date.

    Parameters
    ----------
    table : pandas.DataFrame
        A gated covariates table.
    dictionary : Mapping
        Its dictionary.
    at : pandas.DataFrame
        ``participant_id`` (string) and ``date`` (``datetime64[ns]``, midnight):
        the reference dates, typically each unit's first day. Any number of rows;
        repeats allowed.
    inputs : Mapping
        ``{name: max_age_days}``, checked by :func:`check_inputs` first.

    Returns
    -------
    pandas.DataFrame
        Indexed like ``at``. One column per name in ``inputs``' order, each
        measurement followed by ``<name>__missing``; every column ``float64``.

        - measurement: the last value with ``date - max_age_days <= d < date``
          (``None``: any ``d < date``); NaN when there is none, and missing 1.0;
        - event: 1.0 when any row has ``d < date``, else 0.0;
        - count: the number of rows with ``date - max_age_days <= d < date``.

        A person with no rows reads NaN (missing 1.0), 0.0 and 0.0.

    Raises
    ------
    CovariateSetError
        From :func:`check_inputs`.
    ValueError
        When ``at`` lacks its columns, holds a null, or a date off midnight.

    Notes
    -----
    Vectorised: each person and day is a single integer key, and every bound is
    one ``numpy.searchsorted`` over the name's sorted keys, so the cost is
    ``O((n_rows + n_at) log n_rows)`` per name, never a Python loop per row.
    """
    check_inputs(dictionary, inputs)
    for column in ("participant_id", "date"):
        if column not in at.columns:
            raise ValueError(f"at needs columns participant_id and date, missing {column!r}")
    if at["participant_id"].isna().any() or at["date"].isna().any():
        raise ValueError("at holds a null participant_id or date")
    at_dates = pd.to_datetime(at["date"])
    if (at_dates != at_dates.dt.normalize()).any():
        raise ValueError("at.date must be at midnight: covariates are read by calendar day")

    at_ids = at["participant_id"].astype("string").to_numpy(dtype=object)
    wanted = list(inputs)
    rows = table.loc[table["name"].isin(wanted).fillna(False).to_numpy(dtype=bool),
                     ["participant_id", "date", "name", "value"]]
    people = pd.Index(pd.unique(np.concatenate(
        [at_ids, rows["participant_id"].astype("string").to_numpy(dtype=object)])))

    at_day = _day_numbers(at_dates)
    row_day = _day_numbers(rows["date"])
    # Offset every day so the smallest is 1 (a lower bound clamps at 0), and
    # pack (person, day) into one integer that sorts as the pair does.
    floor = min(at_day.min(initial=0), row_day.min(initial=0)) - 1
    span = int(max(at_day.max(initial=0), row_day.max(initial=0)) - floor + 1)
    at_person = people.get_indexer(at_ids).astype(np.int64)
    at_base = at_person * span
    at_off = at_day - floor
    row_key = (people.get_indexer(rows["participant_id"].astype("string").to_numpy(dtype=object))
               .astype(np.int64) * span + (row_day - floor))

    out: dict[str, np.ndarray] = {}
    names = rows["name"].to_numpy(dtype=object)
    for name in wanted:
        kind = dictionary[name]["kind"]
        limit = inputs[name]
        mine = names == name
        keys = row_key[mine]
        order = np.argsort(keys, kind="stable")
        keys = keys[order]
        values = rows["value"].to_numpy(dtype="float64")[mine][order]

        hi = np.searchsorted(keys, at_base + at_off, side="left")       # rows with d < date
        start = np.searchsorted(keys, at_base, side="left")             # the person's first row
        if limit is None:
            lo = start
        else:
            lo = np.searchsorted(keys, at_base + np.maximum(at_off - int(limit), 0), side="left")

        if kind == _EVENT:
            out[name] = (hi > start).astype("float64")
        elif kind == _COUNT:
            out[name] = (hi - lo).astype("float64")
        else:
            present = hi > lo
            last = np.where(present, hi - 1, 0)
            value = values[last] if len(values) else np.zeros(len(hi))
            out[name] = np.where(present, value, np.nan).astype("float64")
            out[f"{name}{MISSING_SUFFIX}"] = (~present).astype("float64")
    return pd.DataFrame(out, index=at.index, columns=list(out), dtype="float64")


# --- provenance -------------------------------------------------------------


def source_version(table: pd.DataFrame, dictionary: Mapping, names: Sequence[str]) -> str:
    """A content hash of the rows and dictionary entries of ``names``: 16 hex characters.

    Independent of row order and of ``names``' order; any change to a row of
    those names, or to their dictionary entries, changes it. Rows of other names
    do not. Recorded with a run (``covariates_source_version``) so that a run on
    a changed table is a different run, as ``labeling.label_source_version`` is
    for labels.

    Parameters
    ----------
    table : pandas.DataFrame
        A gated covariates table.
    dictionary : Mapping
        Its dictionary.
    names : sequence of str
        The names a set reads.

    Returns
    -------
    str
        16 lower-case hex characters.

    Raises
    ------
    CovariateSetError
        When a name is not in the dictionary.
    """
    chosen = sorted(set(_strings(names, "names")))
    unknown = [n for n in chosen if n not in dictionary]
    if unknown:
        raise CovariateSetError(f"not in {DICTIONARY_FILENAME}: {schema.listed(unknown)}")
    rows = table.loc[table["name"].isin(chosen).fillna(False).to_numpy(dtype=bool),
                     ["name", "participant_id", "date", "value"]]
    rows = rows.sort_values(["name", "participant_id", "date"], kind="stable")
    digest = hashlib.sha256()
    digest.update(json.dumps({n: dictionary[n] for n in chosen}, sort_keys=True).encode("utf-8"))
    # Explicit encodings, so the hash does not move with a library's text format.
    for column in ("name", "participant_id"):
        digest.update("\x1f".join(rows[column].astype("string").tolist()).encode("utf-8"))
        digest.update(b"\x1e")
    digest.update(rows["date"].to_numpy(dtype="datetime64[ns]").astype("<i8").tobytes())
    digest.update(rows["value"].to_numpy(dtype="float64").astype("<f8").tobytes())
    return digest.hexdigest()[:16]
