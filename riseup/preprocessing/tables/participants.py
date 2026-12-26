"""Canonical participants table: discovery and validation of a **supplied** file.

``(participant_id, timestamp)`` -- long, not wide. One row per state change, so a
participant whose status changes has several rows and a participant with only
fixed demographics has exactly one.

Why this module validates rather than builds
--------------------------------------------
The other three canonical tables are *produced* here: an adapter and a pipeline
turn a device's bytes into epochs, intervals and days. The participants table is
not. Clinical and demographic status is **input** to RISE UP -- the dataset
owner supplies it, and ``labeling.py`` joins *from* it onto the produced tables.
Preprocessing has no privileged knowledge to add.

The package does not build one: the only column preprocessing could contribute
beyond a verbatim copy of the study's own file would be each subject's
*recording start* as ``timestamp``, which asserts that a person's demographics
became true when their accelerometer switched on. How many rows a subject has
is the study's decision, not this package's.

What is checked, and what is deliberately not
---------------------------------------------
Structure only -- the columns that make the table joinable, and the key that
makes a row addressable. Nothing about what a clinical value *means*: fixing a
diagnostic vocabulary here would be exactly the cohort-definition change
that requires explicit sign-off. A study's own
columns ride alongside the core untouched.

``participant_id`` is the one required column, and it is the same name and the
same ``string`` type the three produced tables use -- so a study's own
identifier IS the canonical one and there is nothing to map. It was
``person_id``/``int64``; the mapping helper that bridged the
two (``datasets/axivity/adapt.person_id_from_subject``) went away with it.

``session_id`` and ``timestamp`` are both **optional**, and each one present
extends the uniqueness key (``schema.participants_key``). ``timestamp`` has to
be optional: a cohort carrying only fixed demographics has no honest value for
it, and the retired producer used to fill it with each subject's recording
start -- asserting that a person's demographics became true when their
accelerometer switched on. A file of ``participant_id`` + ``session_id``, no
timestamp, is exactly that shape.

The reporting idiom
-------------------
Every ``check_*``/``validate_*`` function returns a ``list[str]`` of
human-readable problems, empty when conformant, and :func:`assert_participants`
is the thin raising wrapper on top. A caller that wants to warn can print the
list; a caller that wants a hard gate raises. This mirrors the interface the
package's previous on-disk validator used before it was retired with the
interchange layout.

:func:`check_participants` is **pure** -- it touches nothing outside its
argument, so the whole meaning of conformance is unit-testable with no data
access, the same discipline the ``fetch``/``adapt`` split enforces on adapters. Everything that reads a file lives in
:func:`find_participants_file` and :func:`read_participants`.

TODO -- cross-table checks, deliberately not implemented here
-------------------------------------------------------------
Two further checks are worth having and are **not** part of file validation,
because they need the canonical store to already exist:

- every ``participant_id`` in ``epochs`` has at least one participants row, and
  vice versa (a perfect-overlap check, or a reported asymmetry);
- every participants ``timestamp`` falls inside that person's recording
  coverage, so a status change cannot be stamped outside the data that would
  evidence it.

They belong in a separate ``check_against_store(data_root)`` entry point that
reads the store via ``io/canonical.py``. Adding them is a follow-up, not a
gap in this module's stated scope.

The column dictionary, ``participants.json``
--------------------------------------------
Beside the file a study may supply BIDS's column dictionary: per column a
``Description``, ``LongName``, ``Levels`` (each value the column may hold,
mapped to what it means), ``Units``, ``Format``, ``Minimum`` and ``Maximum``
(:data:`READ_KEYS`); ``TermURL``, ``Delimiter`` and ``HED`` are carried and never
read (:data:`CARRIED_KEYS`). It is a **column contract and a display**, never
the source of a value: the value in the file is the value (a study may keep
codes, ``"2"``, or write words, ``"episode"``), and ``Levels``
describes and checks it.

A column's **kind** is read by BIDS's rules (:func:`column_kind`): ``Levels``
makes it categorical, a numeric, boolean or date ``Format`` makes it that,
``Units`` alone makes it numeric, and otherwise the file's own type decides.
Categorical values are compared with the ``Levels`` keys as text, a
whole-number float as its integer (a missing value turns a study's integer
codes into floats, so ``2.0`` reads as ``"2"``); a fractional value, and a
number that is not finite, are refused.

**A tsv or csv is text**, so two rules say how it is read
(:func:`read_participants`). Only ``n/a`` and an empty cell are missing
(:data:`MISSING_TOKENS`, BIDS's rule): every other token, ``NA`` and ``None``
included, is text, so a state such as ``None`` ("no diagnosis") is a state, and
a value another tool writes for missing is reported with the rule
(:data:`MISSING_RULE`), never read as missing in silence. And a column with
``Levels`` is read as its text, so a zero-padded code ``01`` stays ``01``; a
value that is not a key and writes a decimal number (``2.0``) is read as that
number, by the rule above; and the words true and false match a key of that
word whatever their case (``True`` matches ``"true"``, taking the key's
spelling), as a parquet boolean does. Nothing else is matched loosely.

**One definition of the check, two presentations.** :func:`column_problems` is
the check of one column (its values against its entry); :func:`check_dictionary`
reports every column's and the dictionary's own (an entry naming no column, a
malformed entry), which ``riseup.run.check_tables`` prints; and
:func:`participant_column`, which every consumer reading a column calls, refuses
when its column's check fails. It also measures whether a column is
**per-person** (the same value on every one of a person's rows, a missing value
included), for a consumer that needs one value per person, such as
a split balanced on it: a demographic filled on one visit only is reported, never
filled in. Without a dictionary every column is read by its file type.
"""

import dataclasses
import hashlib
import json
import numbers
import os
import re
import typing as t
import warnings

import numpy as np
import pandas as pd

from riseup.preprocessing import schema
from riseup.preprocessing.io import canonical, paths
from riseup.preprocessing.io.paths import StorePath

#: Basename every dataset root declares its participants table under, without
#: an extension. The file sits at the dataset root beside
#: ``dataset_description.json``, not under ``wearables/`` -- it describes the
#: people, not their wearable data.
PARTICIPANTS_STEM: str = "participants"

#: Extensions accepted for the participants file: the store's own
#: ``io/paths.SUPPORTED_FORMATS``.
#:
#: ``.json`` is excluded on purpose and is never treated as data: a dataset
#: root's ``participants.json`` is the column *dictionary* that documents the
#: table, and reading it as the table would silently substitute metadata for
#: content. It is read as a column contract instead (:func:`read_dictionary`).
SUPPORTED_FORMATS: tuple[str, ...] = paths.SUPPORTED_FORMATS

#: The column dictionary's file name, beside the participants file.
DICTIONARY_FILENAME: str = f"{PARTICIPANTS_STEM}.json"

#: The keys of a dictionary entry the package reads.
READ_KEYS: tuple[str, ...] = ("Description", "LongName", "Levels", "Units", "Format", "Minimum", "Maximum")

#: BIDS keys carried as the study wrote them and never read.
CARRIED_KEYS: tuple[str, ...] = ("TermURL", "Delimiter", "HED")

#: A column's kinds, as :func:`column_kind` reads them.
CATEGORICAL: str = "categorical"
NUMERIC: str = "numeric"
BOOLEAN: str = "boolean"
DATETIME: str = "datetime"
TEXT: str = "text"
COLUMN_KINDS: tuple[str, ...] = (CATEGORICAL, NUMERIC, BOOLEAN, DATETIME, TEXT)

#: BIDS ``Format`` values and the kind each gives a column without ``Levels``.
#: Every other BIDS format names a kind of text (an identifier, a URI, a time).
FORMAT_KINDS: dict[str, str] = {
    "number": NUMERIC,
    "integer": NUMERIC,
    "boolean": BOOLEAN,
    "date": DATETIME,
    "datetime": DATETIME,
    **{name: TEXT for name in ("string", "label", "index", "time", "uri", "bids_uri", "dataset_relative",
                               "file_relative", "participant_relative", "stimuli_relative", "rrid",
                               "hed_version", "unit")},
}

#: The read keys that are text (:data:`READ_KEYS` is these, ``Levels``,
#: ``Format``, ``Minimum`` and ``Maximum``).
_TEXT_KEYS: tuple[str, ...] = ("Description", "LongName", "Units")

#: How many distinct offending values a problem message lists before it counts the rest.
_LISTED_VALUES: int = 10

#: How many rows a report of dates that are not read (:func:`validate_participants_file`) names before it counts
#: the rest.
_NAMED_ROWS: int = 5

#: The tokens that mean a missing value in a tsv or csv: ``n/a`` and an empty cell (BIDS's rule).
#: Every other token is text, ``NA``, ``None`` and ``null`` included. The one definition: the participants
#: reader, the covariates reader (through :func:`_read_file`) and a supplied split's reader
#: (``riseup.run.split``) all read a tsv or csv by it.
MISSING_TOKENS: tuple[str, ...] = ("", "n/a")

#: The rule a report states when a value is a token some other tool writes for a missing value.
MISSING_RULE: str = ("in a tsv or csv a missing value is written n/a or left empty (in parquet it is a null), and "
                     "any other token, NA or None included, is text")

#: The tokens other readers take for a missing value and this package reads as text (pandas' defaults, less
#: :data:`MISSING_TOKENS`): a value among them that its column's entry refuses is reported with
#: :data:`MISSING_RULE`, so a file exported with ``NA`` for missing is one find-and-replace away.
MISSING_LOOKALIKES: frozenset[str] = frozenset({
    "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND", "1.#QNAN", "<NA>", "N/A", "NA",
    "NULL", "NaN", "None", "nan", "null"})

#: Text that writes a decimal number (``2.0``, ``-1.5``, ``1e3``), read by :func:`_categorical_text`'s rule for a number
#: when it is not a ``Levels`` key as written: in a tsv or csv, ``2.0`` is the code ``"2"``, as a parquet
#: file's float ``2.0`` is. An integer as written (``01``, ``2``) is text and keeps its spelling.
_DECIMAL_TEXT: re.Pattern = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|[+-]?\d+[eE][+-]?\d+")

#: The two words a categorical value matches a ``Levels`` key by whatever their case (:func:`_categorical_text`),
#: so a tsv or csv's ``True`` or ``FALSE`` and a parquet boolean read one dictionary alike. No other word is.
_TRUTH_WORDS: tuple[str, ...] = ("true", "false")

#: Optional column that, when present, extends the uniqueness key.
#:
#: Re-exported from ``schema.py`` rather than redeclared, so the name has one
#: definition. The produced tables carry ``session_id`` too,
#: which is what makes a block of canonical rows traceable back to the
#: ``participants`` row describing that deployment. It remains **descriptive
#: provenance rather than a uniqueness key** on those tables -- see
#: :data:`schema.SESSION_COLUMN` for why letting it into the key would defeat
#: the overlapping-deployment check.
SESSION_COLUMN: str = schema.SESSION_COLUMN

#: The optional column recording when a row's state became true.
#:
#: Named here so this module has a word for it; the *restoration* of its type is
#: not keyed off this constant but derived from the schema, along with every
#: other declared datetime column -- see :data:`_DATETIME_COLUMNS`.
TIMESTAMP_COLUMN: str = "timestamp"

#: Columns whose declared type a supplied file may not be able to carry, derived
#: from ``schema.PARTICIPANT_DTYPES`` rather than listed here.
#:
#: **Derived, because a hand-maintained list is what broke this.** The reader used
#: to name ``timestamp`` and the two identifiers literally, so when
#: ``label_start``/``label_end``/``label_state`` joined ``PARTICIPANT_DTYPES`` they were restored by nobody: a ``csv`` of label spans failed the
#: gate on three dtypes, and a ``parquet`` written from ordinary ``object``
#: columns failed on ``label_state``. Every supplied labelled file was therefore
#: unreadable, and the one fixture that passed did so only because
#: the All of Us fixture generator sets the extension dtypes by hand. Deriving both
#: lists from the schema is what makes the reader and the gate unable to disagree
#: about which columns exist.
#:
#: .. warning::
#:    :data:`_STRING_COLUMNS` is about **dtype restoration only, never identity**.
#:    ``label_state`` borrows ``ID_DTYPE`` for its type and is emphatically not an
#:    identifier -- ``schema.py`` records that ``_assert_identifier`` must never be
#:    pointed at it, since ``ID_PATTERN`` would reject the perfectly good state
#:    name ``"major depressive episode"`` for containing spaces. The gate still
#:    names its identifier columns explicitly; this list must not be used there.
_DATETIME_COLUMNS: tuple[str, ...] = tuple(
    column
    for column, dtype in schema.PARTICIPANT_DTYPES.items()
    if dtype.startswith("datetime64")
)

_STRING_COLUMNS: tuple[str, ...] = tuple(
    column
    for column, dtype in schema.PARTICIPANT_DTYPES.items()
    if dtype == schema.ID_DTYPE
)

#: The identifiers a supplied tsv or csv is read with as text, whatever pandas
#: would guess (:func:`_read_file`). An identifier is a string by contract and a
#: text file cannot say so, so ``9001234`` or a zero-padded ``001`` is read as
#: written, quoted or not, rather than parsed into a number the gate refuses. A
#: parquet file carries its own types, so a number stored there is still refused.
_IDENTIFIER_COLUMNS: tuple[str, ...] = (schema.PARTICIPANT_ID_COLUMN, schema.SESSION_COLUMN)


def find_participants_file(
    data_root: StorePath, *, filesystem=None, stem: str = PARTICIPANTS_STEM
) -> StorePath:
    """Locate the dataset root's participants file, or another supplied table.

    The one definition of how a **supplied** table is found at a root: exactly
    one of ``<stem>.{tsv,csv,parquet}``, never ``<stem>.json`` (the dictionary).
    ``tables/covariates.find_covariates_file`` calls it with
    ``stem="covariates"``.

    Parameters
    ----------
    data_root : Path or str
        Dataset root, e.g. ``data/my_study``, or a bucket URI (with ``filesystem``).
    filesystem : pyarrow.fs.FileSystem, optional
        Required for a ``gs://`` root. Without it ``pathlib`` would collapse the
        URI to a relative local path and this would report a *missing file* --
        which sends a reader hunting for something sitting exactly where they
        put it. ``paths.location`` refuses instead, naming the fix.
    stem : str, optional
        The supplied table's basename without an extension.
        :data:`PARTICIPANTS_STEM` by default.

    Returns
    -------
    Path or str
        The one ``<stem>.{tsv,csv,parquet}`` at the root.

    Raises
    ------
    FileNotFoundError
        If no supported file exists. The message names any ``<stem>.*`` that
        *is* present, so a root holding ``participants.xlsx`` is told why that
        does not count rather than being told nothing is there. A local root
        that does not exist is told so, in words.
    ValueError
        If several supported files exist. Picking one silently would make an
        arbitrary choice look like the study's -- the "absence must not look
        like data" rule this package applies elsewhere.
    """
    root = paths.location(data_root, filesystem)
    found = [
        path
        for fmt in SUPPORTED_FORMATS
        if paths.exists(
            path := paths.join(root, f"{stem}.{fmt}"), filesystem
        )
    ]

    if len(found) > 1:
        raise ValueError(
            f"{root} declares several {stem} files: "
            f"{', '.join(sorted(paths.basename(p) for p in found))}. Exactly one is "
            "expected -- choosing between them is the study's decision, not "
            "this package's."
        )
    if not found:
        # A listing, not a glob: `paths.list_dir` is the one form that works on
        # both backends, and this diagnostic is the reason a root holding
        # `participants.xlsx` is told why that does not count.
        try:
            listing = paths.list_dir(root, filesystem)
        except FileNotFoundError:
            # A local folder that does not exist (a remote listing finds nothing instead), in words, not an errno.
            raise FileNotFoundError(f"no such dataset folder: {root}") from None
        others = sorted(
            name
            for name, is_file in listing
            if is_file
            and name.startswith(f"{stem}.")
            and name.rsplit(".", 1)[-1].lower() != "json"
        )
        detail = (
            f" (found {', '.join(others)}, in none of the formats read: {', '.join(SUPPORTED_FORMATS)})"
            if others
            else ""
        )
        raise FileNotFoundError(
            f"no {stem}.{{{','.join(SUPPORTED_FORMATS)}}} at {root}"
            f"{detail}. The {stem} table is supplied by the dataset "
            "owner; preprocessing does not produce it."
        )
    return found[0]


#: Why a supplied tsv or csv that is not UTF-8 text is refused, and how to save it as UTF-8, in a reader's words
#: (:func:`read_text_table`). Excel's plain "CSV (Comma delimited)" is the common cause: it writes an accented
#: letter in Windows' own encoding (cp1252). Its "CSV UTF-8" writes a byte-order mark first, which is read.
NOT_UTF8_WORDS: str = (
    "is not saved as UTF-8 text, which is how RISE UP reads a csv or tsv file: it holds a character written in "
    "another encoding, as Excel's plain \"CSV (Comma delimited)\" writes an accented letter. Save it again as "
    "UTF-8: in Excel, Save As and choose \"CSV UTF-8 (Comma delimited)\"; in another program, choose UTF-8 as "
    "the encoding.")


def read_text_table(source: t.Any, fmt: str, *, text_columns: t.Iterable[str] = ()) -> pd.DataFrame:
    """Read a supplied tsv or csv: only :data:`MISSING_TOKENS` are missing, ``text_columns`` read as text.

    The one definition of how a supplied text table is read, for the
    participants file, the covariates table (both through :func:`_read_file`),
    a supplied split (``riseup.run.split``) and a supplied label file
    (``outcomes.labels.read_label_table``). ``n/a`` and an empty cell are
    missing; every other token, ``NA`` and ``None`` included, is read as
    written. ``text_columns`` (names the file need not hold) are read as text
    rather than by pandas' guess of their type.

    The text is UTF-8, as the contract says. A file in another encoding is
    refused, never re-read in a guessed one, with :data:`NOT_UTF8_WORDS`
    rather than the codec's message, which a reader cannot act on.

    Parameters
    ----------
    source : path or file-like
        What ``pandas.read_csv`` reads.
    fmt : str
        ``"tsv"`` or ``"csv"``.
    text_columns : iterable of str
        Columns read as text.

    Raises
    ------
    ValueError
        The file is not UTF-8 text.
    """
    dtype = {column: str for column in text_columns}
    try:
        return pd.read_csv(source, sep=canonical.SEPARATORS[fmt], keep_default_na=False,
                           na_values=list(MISSING_TOKENS), dtype=dtype or None)
    except UnicodeDecodeError as error:
        name = source if isinstance(source, (str, os.PathLike)) else getattr(source, "name", None)
        named = os.path.basename(os.fspath(name)) if isinstance(name, (str, os.PathLike)) else "the file"
        raise ValueError(f"{named} {NOT_UTF8_WORDS}") from error


def _read_file(path: StorePath, fmt: str, filesystem=None, *, text_columns: t.Iterable[str] = ()) -> pd.DataFrame:
    """Deserialize the supplied participants file, local or remote.

    **All three formats are supported remotely, and that is deliberately unlike
    the canonical store.** ``io/canonical.resolve_format`` refuses ``csv``/
    ``tsv`` on a bucket because *writing* one needs a text handle while
    ``open_output_stream`` yields a binary one -- real code for a path no
    dataset takes. Reading has no such problem, and this file is the one the
    dataset **owner** supplies: it is explicitly exempt from the root's declared
    ``TabularFileFormat``, so refusing their csv
    because the store prefers parquet would be this package overruling them.
    Do not "align" this with the store.

    A tsv or csv is read by :func:`read_text_table`, with ``text_columns`` and
    the identifiers (:data:`_IDENTIFIER_COLUMNS`) as text.
    """
    text_columns = (*_IDENTIFIER_COLUMNS, *text_columns)
    if filesystem is None:
        if fmt == "parquet":
            return pd.read_parquet(path)
        return read_text_table(path, fmt, text_columns=text_columns)
    if fmt == "parquet":
        import pyarrow.parquet as pq

        return pq.read_table(
            str(paths.fs_path(path, filesystem)), filesystem=filesystem
        ).to_pandas()
    with filesystem.open_input_stream(
        str(paths.fs_path(path, filesystem))
    ) as handle:
        return read_text_table(handle, fmt, text_columns=text_columns)


def has_levels(entry: t.Any) -> bool:
    """Whether a dictionary entry gives its column ``Levels`` (which makes it categorical)."""
    return isinstance(entry, dict) and bool(entry.get("Levels"))


def _levelled_columns(data_root: StorePath, filesystem) -> tuple[str, ...]:
    """The columns the root's dictionary gives ``Levels``; none without a readable dictionary.

    A dictionary that cannot be read is reported where it is read as a column
    contract (:func:`read_dictionary`'s callers), so here the file is then read
    by its own types.
    """
    try:
        dictionary = read_dictionary(data_root, filesystem=filesystem)
    except ValueError:
        return ()
    return tuple(str(column) for column, entry in (dictionary or {}).items() if has_levels(entry))


def _date_columns(data_root: StorePath, filesystem) -> tuple[str, ...]:
    """The columns the root's dictionary gives ``Format`` ``date``; none without a readable dictionary.

    A tsv or csv is read with them as text, so that each value is read by the rule of the three date columns
    (:func:`_as_written_dates`, in :func:`column_problems` and :func:`_typed`) from what is written, rather than from
    the number pandas would make of ``2025`` or ``20250218``. ``datetime`` is left to pandas' reading here, and
    checked and typed by :func:`_as_full_dates`.
    """
    try:
        dictionary = read_dictionary(data_root, filesystem=filesystem)
    except ValueError:
        return ()
    return tuple(str(column) for column, entry in (dictionary or {}).items()
                 if isinstance(entry, dict) and entry.get("Format") == "date")


def read_participants(root: StorePath, *, filesystem=None) -> pd.DataFrame:
    """Read the participants file of a dataset folder into a pandas DataFrame.

    The participants file is the study's own list of its participants:
    ``participants.tsv``, ``participants.csv`` or ``participants.parquet``,
    beside ``dataset_description.json`` in the dataset folder. It has a
    ``participant_id`` column and whatever else the study knows about its
    people, such as a group or an age. It has one row per participant, or
    several where the study describes each recording session or each change
    of a participant's state. For a study of your own, you supply this file
    and RISE UP only reads it, because only the study knows who its
    participants are.

    Use this function to look at a study's participants, or to bring what is
    known about them to the canonical tables, which carry the same
    ``participant_id``. It returns the file's rows and columns as they are:
    none is renamed, dropped or added, and no value is repaired, so a mistake
    in the file is still there to be seen. One thing is interpreted, the
    dates of a CSV or TSV file, which are read as dates only when they are
    written in ISO 8601: see Notes. The function does not check the file;
    ``riseup.preprocessing.validate_participants_file`` does.

    Parameters
    ----------
    root : str or pathlib.Path
        The dataset folder: the one holding the participants file. A cloud
        location such as ``"gs://bucket/study"`` is accepted when
        ``filesystem`` is given.
    filesystem : pyarrow.fs.FileSystem, optional
        The filesystem holding ``root``, for a folder in cloud storage.
        By default, the local disk. All three file formats can be read from
        cloud storage.

    Returns
    -------
    pandas.DataFrame
        One row per row of the file, with the file's columns in the file's
        order. Six columns have a meaning to RISE UP: ``participant_id``;
        ``session_id``, the recording session that a row describes;
        ``timestamp``, the time from which a row holds; and ``label_state``
        with ``label_start`` and ``label_end``, a state and the first and last
        day on which it holds. Their types are restored where the file format
        could not keep them: ``participant_id``, ``session_id`` and
        ``label_state`` come back as pandas strings where they hold text, and
        ``timestamp``, ``label_start`` and ``label_end``, read from a CSV or
        TSV file, as ``datetime64[ns]``. Every other column has the type that
        pandas gave it on reading, which for a Parquet file is the type
        stored in the file. A column that cannot take its type as a whole is
        left as it was read: a ``timestamp`` column that holds a word, or a
        date in another form, stays text, and a ``label_state`` written as
        numbers, or identifiers that a Parquet file stores as numbers, stay
        numbers. Of the columns other than these six, one that
        ``participants.json`` gives ``Levels`` or the ``Format`` ``date`` comes
        back from a CSV or TSV file as the text it holds. Notes say how the
        dates of a CSV or TSV file are read.

    Raises
    ------
    FileNotFoundError
        If the folder holds none of the three files, or does not exist. A
        file with another extension, such as ``participants.xlsx``, does not
        count, and the message names it.
    NotADirectoryError
        If ``root`` is a file. Give the folder that holds the
        participants file, not the file itself.
    ValueError
        If the folder holds more than one of the three files; if the file
        cannot be read as a table (a CSV or TSV file that is not saved as
        UTF-8 text, is empty, or has a row with more cells than its first row
        of values, or a Parquet file that is damaged); if ``root`` is a
        cloud location and no ``filesystem`` is given.

    See Also
    --------
    - ``riseup.preprocessing.validate_participants_file``: check the same
      file, and say what is wrong with it.
    - ``riseup.preprocessing.read_canonical_tables``: read the canonical
      tables, whose rows carry the same ``participant_id``.

    Notes
    -----
    A CSV or TSV file is text, and four rules decide how it is read. Only an
    empty cell and ``n/a`` are read as missing: any other text, ``NA``,
    ``None`` and ``null`` included, is read as it is written, so that a state
    named ``None`` stays a state. ``participant_id`` and ``session_id`` are
    read as text, so that ``001`` keeps its zeros. A column for which the
    folder's ``participants.json`` lists ``Levels`` is read as text too, so
    that a code ``01`` stays ``01``, and so is any other column for which it
    gives the ``Format`` ``date``, so that a date is read from what is written
    rather than from the number ``20250218`` would become. (``participants.json`` is
    the optional file in which a study says what each column means,
    ``Levels`` are the values that a column may take, and ``Format`` the kind
    of value it holds.) And the three date columns,
    ``timestamp``, ``label_start`` and ``label_end``, are read as dates. The
    file must be saved as UTF-8.

    Write the dates of a CSV or TSV file in full, in ISO 8601: a date as
    ``YYYY-MM-DD``, such as ``2025-02-18``, and a date with a time of day as
    ``YYYY-MM-DD HH:MM`` or ``YYYY-MM-DD HH:MM:SS``, or with ``T`` in place
    of the space, such as ``2025-02-18T09:30``, with no time zone. The
    seconds may have a decimal fraction, as in ``09:30:15.250``. A column
    may mix dates and dates with a time of day. ISO 8601's form without
    hyphens is read too, for a date alone: ``20250218`` is the 18th of
    February 2025. A column is read as dates only when every value in it is
    in one of these forms. A column holding anything else is left as text,
    whichever row holds it: a word; a year alone, or a year and a month,
    such as ``2025`` or ``2025-02``, which would otherwise have to be read
    as a day it does not name; a date in another form, such as
    ``2025/02/18`` or ``03/04/2025``; or a time with a time zone, such as
    ``2025-02-18T09:30:00+01:00``. ``validate_participants_file`` then names
    the rows that hold one.

    A column of the study's own that ``participants.json`` gives the
    ``Format`` ``date`` is held to the same forms, without a time of day, and
    this function returns it as the text it holds. A step that uses the
    column refuses a value in another form, naming its row, and
    ``python -m riseup.run.check_tables`` reports it. A column given the
    ``Format`` ``datetime`` is read by pandas' own ISO 8601 reader instead,
    which reads more forms of a date, such as ``2025/02/18``,
    ``20250218T0930`` or a time with a time zone, and the time of day is
    optional there; but a date that names no day, a year alone or a year and
    a month, is refused there too, naming its row, rather than read as its
    first day.

    A Parquet file keeps its own types and its own missing values, so these
    rules do not apply to it, except that a ``date`` column it stores as text
    is held to the same forms.

    Examples
    --------
    The examples use a demo dataset of four invented people. Make it first,
    in a terminal:

    ```bash
    python -m riseup.run.demo --data-root riseup-demo-episodic --kind episodic --participants 4
    ```

    Its participants file is a TSV file with one row per study visit:

    >>> from riseup.preprocessing import read_participants
    >>> participants = read_participants("riseup-demo-episodic")
    >>> participants.shape
    (14, 10)
    >>> participants[["participant_id", "session_id", "timestamp", "group", "symptom_score"]].head(3)
      participant_id session_id  timestamp    group  symptom_score
    0   sub-demo-001     ses-01 2025-02-18  control              0
    1   sub-demo-001     ses-02 2025-03-18  control              0
    2   sub-demo-001     ses-03 2025-04-15  control              0

    The identifier came back as a pandas string and the visit's date as a
    date, though a TSV file holds only text:

    >>> str(participants["participant_id"].dtype), str(participants["timestamp"].dtype)
    ('string', 'datetime64[ns]')

    A participant has several rows here, so count people on one row each:

    >>> participants.drop_duplicates("participant_id")["group"].value_counts().sort_index()
    group
    case       2
    control    2
    Name: count, dtype: int64
    """
    return _read(root, filesystem)[0]


def _read(data_root: StorePath, filesystem) -> tuple[pd.DataFrame, str]:
    """:func:`read_participants`' frame, and the file's format (``"tsv"``, ``"csv"`` or ``"parquet"``)."""
    # The I/O half of this module. Nothing is renamed, dropped or re-valued, so a change in the supplied file
    # surfaces in `check_participants` rather than being quietly absorbed by the reader. The single exception
    # is restoring a type the *format* could not carry, which is two things and no more: for csv/tsv, which
    # hold no type information at all, every declared datetime column is parsed back (`_DATETIME_COLUMNS`),
    # and only where every value is a full calendar date in ISO 8601, with or without a time of day and with no
    # time zone (`_ISO_DATE_TEXT`, read by `_as_written_dates`, the one definition), else left as the text it was
    # read as, for `validate_participants_file` to name by row; and for every format, a declared string
    # column that came back as `object` is restored to `string` (`_STRING_COLUMNS`). Both lists are derived
    # from `schema.PARTICIPANT_DTYPES` rather than written out here, so a column added to the schema is
    # restored without an edit to this function (see `_DATETIME_COLUMNS` for the defect that rule exists to
    # prevent).
    #
    # Restoring a type is not coercing a value, and the difference is the whole point: a `participant_id` a
    # parquet file stores as a number, a `label_state` written as an integer code, or an unparseable
    # `label_start` is reported by `check_participants` instead of being silently repaired into passing. A
    # `label_start` carrying a time component is likewise restored and then refused by the gate's midnight
    # check, which is the error the reader exists to let through rather than mask.
    #
    # `filesystem` is what lets `labeling.py` run against a bucket; `labeling` itself needs none, because
    # every one of its entry points takes the frame this returns.
    path = find_participants_file(data_root, filesystem=filesystem)
    fmt = paths.basename(path).rsplit(".", 1)[-1].lower()
    # The date columns are read as text, so that a date is read from what is written rather than from the
    # number pandas would make of `20250218`.
    text_columns = () if fmt == "parquet" else (*_levelled_columns(data_root, filesystem), *_DATETIME_COLUMNS,
                                                *_date_columns(data_root, filesystem))
    frame = _read_file(path, fmt, filesystem, text_columns=text_columns)

    if fmt != "parquet":
        for column in _DATETIME_COLUMNS:
            if column not in frame.columns:
                continue
            dates = dates_as_written(frame[column])
            # A column holding a value in another form (a time zone, a year alone, a date with slashes, a word)
            # stays text: the dtype check refuses it, and `validate_participants_file` names its rows.
            if dates is None:
                continue
            # The *declared* dtype: text formats round-trip to microsecond resolution, and restoring a type
            # means restoring the one the schema names.
            frame[column] = dates.astype(schema.PARTICIPANT_DTYPES[column])

    for column in _STRING_COLUMNS:
        # `object` is what *every* format hands back for a text column --
        # pd.read_csv always, and pd.read_parquet for a pyarrow string. It is
        # the same "restore a type the format could not carry" exception the
        # timestamp gets, and it is lossless: the values are already str.
        #
        # A NUMERIC value is deliberately left alone, so the gate reports it.
        # This reader must not repair a malformed file into passing, and casting
        # a float64 `1.0` to the string `"1.0"` would not restore an identifier,
        # it would invent one. The same holds for an integer-coded `label_state`:
        # a state vocabulary is free text the owner chose, and silently
        # stringifying `2` would manufacture one they did not write.
        if column in frame.columns and frame[column].dtype == object:
            frame[column] = frame[column].astype(schema.ID_DTYPE)
    return frame, fmt


def dates_as_written(values: pd.Series) -> pd.Series | None:
    """A supplied table's date column read as dates, or ``None`` when a value in it is not a date this reads.

    The one rule for a date column whose type a supplied file could not carry, or carried as text: the three
    date columns of a tsv or csv participants file (:func:`_read`), the span dates of a label file
    (``outcomes/labels``) and the ``date`` of a covariates table (``tables/covariates.read_covariates``). Text is read only where every value is a full calendar date in
    ISO 8601, with or without a time of day, and with no time zone (:data:`_ISO_DATE_TEXT`, read by
    :func:`_as_written_dates`). A number is never read as a date: it does not say the form a date was written in,
    and ``pandas.to_datetime`` reads the integer ``20250218`` as nanoseconds after 1970.

    Parameters
    ----------
    values : pandas.Series
        The column as read: text, numbers, dates (``datetime64``; the ``datetime.date`` values a ``date32``
        column is read as; pyarrow's own date or timestamp types, ``date32[day][pyarrow]``), or a mix.

    Returns
    -------
    pandas.Series or None
        The column as dates: unchanged when it holds ``datetime64`` values already, pyarrow's dates as
        ``datetime64[ns]``, and a column with no value as dates with none. ``None`` when a value present is a
        number, text in another form, or a date with a time zone: the caller leaves the column as it was read,
        for a check to name its rows (:func:`unread_dates_named`).
    """
    if isinstance(values.dtype, pd.DatetimeTZDtype):
        return None
    if pd.api.types.is_datetime64_dtype(values.dtype):
        return values
    if isinstance(values.dtype, pd.ArrowDtype) and values.dtype.kind == "M":
        # A date or a timestamp held in pyarrow's own types, as pandas reads a parquet file a frame of them was
        # saved to, or with `dtype_backend="pyarrow"` (polars too): a date, unless it carries a time zone.
        if getattr(values.dtype.pyarrow_dtype, "tz", None) is not None:
            return None
        try:
            return pd.to_datetime(values).astype("datetime64[ns]")
        except (ValueError, TypeError):  # beyond the nanosecond range
            return None
    present = values.notna().to_numpy(dtype=bool)
    if pd.api.types.is_numeric_dtype(values.dtype) or pd.api.types.is_bool_dtype(values.dtype):
        return None if present.any() else pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns]")
    if any(isinstance(value, (numbers.Number, np.bool_)) for value in values[present]):
        return None
    dates = _as_written_dates(values)
    if not pd.api.types.is_datetime64_dtype(dates.dtype) or (present & dates.isna().to_numpy(dtype=bool)).any():
        return None
    return dates


def numbers_as_float64(values: pd.Series) -> pd.Series:
    """A supplied table's number column as ``float64``, where it is an integer or a narrower float and nothing is lost;
    else as it is.

    The one rule for a number whose declared type a supplied file did not keep: a value label file's ``label_value``
    (``outcomes/labels``) and a covariate's ``value`` (``tables/covariates.read_covariates``), whole numbers in
    either. A nullable integer's ``<NA>`` becomes ``NaN``, which the gate refuses as a row with no value. An integer
    beyond 2**53 has no ``float64`` of its own, so a column holding one is left for the gate to refuse, as are text
    and truth values.
    """
    dtype = values.dtype
    if str(dtype) == "float64" or pd.api.types.is_bool_dtype(dtype) or not pd.api.types.is_numeric_dtype(dtype):
        return values
    if pd.api.types.is_integer_dtype(dtype):
        magnitude = values[values.notna()].abs()
        if len(magnitude) and float(magnitude.max()) > 2.0 ** 53:
            return values
    return values.astype("float64")


def unread_dates_named(values: pd.Series, column: str) -> str | None:
    """The rows of a date column that :func:`dates_as_written` does not read, in words, or ``None``.

    ``'label_start' holds a value that is not a calendar date in ISO 8601 without a time zone on 2 row(s): row 2
    ('03/04/2025'), row 4 ('2025')``: the first five rows at fault, each with its value, and the rest counted
    (:func:`_rows_named`), the column's first row as row 1. Each distinct value is read alone: read together, one
    time zone makes the column one of time zones, and two make it unreadable. The caller says how the rows are
    counted (:data:`FIRST_ROW_WORDS`) and what to write instead.

    Parameters
    ----------
    values : pandas.Series
        The column as a reader left it (:func:`dates_as_written` returned ``None``).
    column : str
        Its name, quoted in the words.

    Returns
    -------
    str or None
        The words, or ``None`` when every value present is a date :func:`dates_as_written` reads.
    """
    values = values.reset_index(drop=True)
    present = values.notna().to_numpy(dtype=bool)
    read: dict[t.Any, bool] = {}

    def is_date(value: t.Any) -> bool:
        try:
            return read[value]
        except KeyError:
            read[value] = answer = dates_as_written(pd.Series([value], dtype=object)) is not None
            return answer
        except TypeError:  # a value that cannot be a key (a list a parquet file holds) is read on its own
            return dates_as_written(pd.Series([value], dtype=object)) is not None

    bad = np.fromiter((bool(p) and not is_date(v) for v, p in zip(values.astype(object), present, strict=True)),
                      dtype=bool, count=len(values))
    if not bad.any():
        return None
    return f"{column!r} {_NOT_A_DATE_WORDS} on {int(bad.sum()):,} row(s): {_rows_named(values, bad)}"


def _unread_dates(frame: pd.DataFrame) -> str | None:
    """The date columns of a csv or tsv that :func:`_read` left as text, each with its first rows at fault.

    A row is at fault when its value is present and is not a full calendar date in ISO 8601, with or without a
    time of day, and with no time zone (:func:`unread_dates_named`). Rows are counted from the first row of values,
    as in every message about the file (:data:`FIRST_ROW_WORDS`). ``None`` when every date column was read as dates.
    """
    parts = []
    faulty = []
    for column in _DATETIME_COLUMNS:
        if column not in frame.columns or pd.api.types.is_datetime64_any_dtype(frame[column].dtype):
            continue
        words = unread_dates_named(frame[column], column)
        if words is None:
            continue
        faulty.append(column)
        parts.append(words)
    if not parts:
        return None
    # Only `timestamp` may carry a time of day: the gate refuses one in a label date, so it is not offered there.
    if TIMESTAMP_COLUMN not in faulty:
        advice = "with no time of day"
    else:
        advice = ("or" + (", in 'timestamp' only," if len(faulty) > 1 else "")
                  + " with a time of day as 2025-02-18 09:30 or 2025-02-18T09:30:00, with no time zone")
    return (f"participants: {'; '.join(parts)}, {FIRST_ROW_WORDS}. Write each date in full, as 2025-02-18 or "
            f"20250218, {advice}.")


#: How a date column is told that a value is not a date it reads (:data:`_ISO_DATE_TEXT`): the three date columns
#: (:func:`_unread_dates`) and a column ``participants.json`` gives ``Format`` ``date`` (:func:`column_problems`).
_NOT_A_DATE_WORDS: str = "holds a value that is not a calendar date in ISO 8601 without a time zone"

#: How a column ``participants.json`` gives ``Format`` ``datetime`` is told that a value is not one it reads
#: (:func:`_as_full_dates`): a word, or a date that names no day (:data:`_PARTIAL_DATE_TEXT`).
_NOT_A_FULL_DATE_WORDS: str = "holds a value that is not a full calendar date, with or without a time of day"

#: What :func:`column_problems` says of the rows of a ``date`` or ``datetime`` column it does not read: the words,
#: then what to write instead. One refusal for both formats, its rows named alike (:func:`_rows_named`,
#: :data:`FIRST_ROW_WORDS`).
_UNREAD_DATE_WORDS: dict[str, tuple[str, str]] = {
    "date": (_NOT_A_DATE_WORDS, "Write each date in full, as 2025-02-18 or 20250218"),
    "datetime": (_NOT_A_FULL_DATE_WORDS,
                 "Write each date in full, as 2025-02-18, with its time of day where it has one, as "
                 "2025-02-18T09:30: a year alone, or a year and a month, is not read as its first day (a column of "
                 "years is a number: give it Format 'integer')"),
}

#: How a message about a supplied table counts the rows it names: the first row of values is row 1, whatever the
#: file's format. A message about the participants file names rows in two places, the three date columns
#: (:func:`_unread_dates`) and a column ``participants.json`` gives ``Format`` ``date`` or ``datetime``
#: (:func:`column_problems`), and both count them this way. The second is reached through a frame alone (:func:`participant_column`, called
#: by every consumer of a column, with frames a caller may have built itself), which does not say whether its file
#: had a header line, as a tsv or csv does and a parquet file does not; so a row cannot be numbered as an editor
#: shows the file, and the one count true of every format is the frame's. A label file's span dates
#: (``labeling.assert_label_file``) are counted the same way.
FIRST_ROW_WORDS: str = "counting the first row of values as row 1"


def _rows_named(values: pd.Series, mask: np.ndarray) -> str:
    """``mask``'s first :data:`_NAMED_ROWS` rows, each with its value, the frame's first row as row 1, and the rest
    counted: ``row 2 ('03/04/2025'), and 2 more``.

    Every message that uses it says how its rows are counted: :data:`FIRST_ROW_WORDS`, or the covariates table's
    own words.
    """
    values = values.reset_index(drop=True)
    rows = np.flatnonzero(np.asarray(mask, dtype=bool))
    named = ", ".join(f"row {int(i) + 1} ({str(values.iloc[int(i)])!r})" for i in rows[:_NAMED_ROWS])
    more = len(rows) - _NAMED_ROWS
    return named + (f", and {more:,} more" if more > 0 else "")


def check_participants(df: pd.DataFrame) -> list[str]:
    """Check a candidate participants table's structure. **Pure.**

    Parameters
    ----------
    df : pd.DataFrame
        Candidate table, as :func:`read_participants` returns it.

    Returns
    -------
    list of str
        Human-readable problems; empty when the table conforms.

    Notes
    -----
    The core-column and key checks delegate to
    ``schema.assert_canonical_participants``, whose raise is translated into an
    issue string. Conformance therefore has one definition and two
    presentations -- a list for callers that want to report, an exception for
    callers that want to stop.

    ``session_id`` and ``timestamp``, when present, **extend** the uniqueness
    key rather than replacing part of it -- ``schema.participants_key`` builds
    it. Checking ``(participant_id, session_id)`` and ``(participant_id,
    timestamp)`` as two separate keys would reject a legitimate table: a
    participant with two time-stamped rows inside one session fails the first
    while satisfying what the table actually means.
    """
    issues: list[str] = []

    missing_core = [c for c in schema.PARTICIPANT_COLUMNS if c not in df.columns]
    if missing_core:
        # Without the key columns every later check is vacuous, so report the
        # one problem that explains the rest rather than a cascade.
        # Written for whoever has to fix the file, which on a dashboard is a
        # researcher rather than a developer: it names the column and says what
        # the column is for, not what it is for *us*.
        return [
            f"participants: missing required column(s) {', '.join(missing_core)}. RISE UP "
            f"needs {', '.join(schema.PARTICIPANT_COLUMNS)} to know which recordings "
            "belong to which person."
        ]

    try:
        schema.assert_canonical_participants(df)
    except schema.SchemaError as exc:
        issues.append(str(exc))

    # The duplicate-key check used to be repeated here, on top of the gate's
    # own. It is not any more: schema.participants_key is what the gate uses,
    # so one definition of the key now serves both, and the example row it
    # used to print carried an individual-level identifier into a message that
    # gets pasted around.
    return issues


def assert_participants(df: pd.DataFrame) -> None:
    """Raise if a candidate participants table does not conform.

    Parameters
    ----------
    df : pd.DataFrame
        Candidate table.

    Raises
    ------
    schema.SchemaError
        With every issue :func:`check_participants` found, joined.
    """
    issues = check_participants(df)
    if issues:
        raise schema.SchemaError(
            "participants table does not conform:\n  - " + "\n  - ".join(issues)
        )


def validate_participants_file(root: StorePath, *, filesystem=None) -> list[str]:
    """Check the participants file of a dataset folder, and say what is wrong with it.

    Use it before running anything on a study's folder, to learn whether RISE
    UP can use its participants file and, if not, what to change. The
    participants file is the study's own list of its participants
    (``participants.tsv``, ``participants.csv`` or ``participants.parquet``,
    in the dataset folder). The function finds it, reads it as
    ``riseup.preprocessing.read_participants`` does, and checks its form. A
    problem with the file is returned as a message that you can print, not
    raised as an error, and an empty list means that the file passes.

    Only ``participant_id`` is required. Five more columns have a meaning to
    RISE UP and are checked when the file has them: ``session_id``, the
    recording session that a row describes; ``timestamp``, the time from
    which a row holds; and three that label a participant's state.
    ``label_state`` names the state (``episode``, say), and ``label_start``
    and ``label_end`` give the first and last day on which it holds, both
    included; without the two dates, ``label_state`` labels the whole session
    that ``session_id`` names.

    The checks run in this order, and the function stops at the first one
    that fails:

    1. The folder holds exactly one participants file, and it can be read as
       a table: a CSV or TSV file must be saved as UTF-8 text.
    2. The file has a ``participant_id`` column.
    3. Each of the six columns has its type: ``participant_id``,
       ``session_id`` and ``label_state`` hold text, and ``timestamp``,
       ``label_start`` and ``label_end`` hold dates. In a CSV or TSV file,
       a date not written in ISO 8601 fails here, and the message names
       the rows that hold one: see Notes.
    4. ``participant_id`` is filled on every row, and it and ``session_id``
       hold only letters, digits, ``.``, ``_`` and ``-``, because identifiers
       end up in file names.
    5. The label columns come as a set: the two dates come together and with
       ``label_state``, and ``label_state`` without the dates comes with
       ``session_id``.
    6. ``timestamp`` is filled on every row. A missing value is reported as
       missing, with the number of rows that lack one.
    7. No two rows have the same key, which is ``participant_id`` together
       with whichever of ``session_id``, ``timestamp``, ``label_start`` and
       ``label_end`` the file has.
    8. Where the file has the two dates, a row fills ``label_state`` and both
       dates or none of the three; a date has no time of day; no range of
       days ends before it begins; and no two ranges of one participant
       overlap.
    9. ``timestamp`` never goes back from one of a participant's rows to the
       next.

    Parameters
    ----------
    root : str or pathlib.Path
        The dataset folder: the one holding the participants file. A cloud
        location such as ``"gs://bucket/study"`` is accepted when
        ``filesystem`` is given.
    filesystem : pyarrow.fs.FileSystem, optional
        The filesystem holding ``root``, for a folder in cloud storage.
        By default, the local disk.

    Returns
    -------
    list of str
        Empty when the file passes every check. Otherwise it holds one
        message, about the first check that failed. The later checks have
        not run, so correct the file and call again. A message counts the
        rows at fault. Only one about dates also shows them: the first
        five, by their row, counting the first row of values as row 1.
        Every problem that the function knows is returned in the list, not
        raised: a ``root`` that does not exist, or that is a file rather
        than a folder, a missing or unreadable participants file, and a cloud
        location given without a ``filesystem`` among them.

    Raises
    ------
    PermissionError
        If the folder or the file cannot be read for want of permission: an
        error of the system, raised as the system gives it.
    TypeError
        If ``root`` is not a path, such as ``None``.

    See Also
    --------
    - ``riseup.preprocessing.read_participants``: read the same file into a
      DataFrame.

    Notes
    -----
    The function does not check the study's own columns, such as a group or
    an age, nor ``participants.json``, the optional file in which a study
    says what each column means. It reads that file for one thing only, as
    ``riseup.preprocessing.read_participants`` does: which columns of a CSV
    or TSV file to read as text, those it gives ``Levels`` or the ``Format``
    ``date``. The command
    ``python -m riseup.run.check_tables --data-root <folder>`` checks the
    whole dataset folder, both files included. A problem with the
    participants file is a warning there, not a failure: the command still
    ends with ``passes`` when the canonical tables conform.

    The dates of a CSV or TSV file are read as
    ``riseup.preprocessing.read_participants`` reads them, and its Notes say
    how: full calendar dates in ISO 8601 only, such as ``2025-02-18`` or
    ``2025-02-18 09:30:00``. A value in another form, such as
    ``03/04/2025`` or ``2025``, is never read as a date that it might not
    be. It fails check 3 with its row named, and so does a time with a time
    zone, which RISE UP does not read. A column of the study's own that
    ``participants.json`` gives the ``Format`` ``date`` is held to the same
    forms, without a time of day, but not by this function:
    ``python -m riseup.run.check_tables`` reports a value in another form
    with its row, and a step that uses the column refuses it.

    In a Parquet file, the three date columns must be stored to the
    nanosecond, which is pandas' ``datetime64[ns]``, and the three text
    columns as text: a file that stores its dates to the microsecond, or its
    identifiers as numbers, fails check 3.

    Examples
    --------
    The examples use a demo dataset of four invented people. Make it first,
    in a terminal:

    ```bash
    python -m riseup.run.demo --data-root riseup-demo-episodic --kind episodic --participants 4
    ```

    Its participants file passes:

    >>> from riseup.preprocessing import validate_participants_file
    >>> validate_participants_file("riseup-demo-episodic")
    []

    The file itself, given in place of its folder, is told so, without an
    error:

    >>> validate_participants_file("riseup-demo-episodic/participants.tsv")
    ['riseup-demo-episodic/participants.tsv is not a folder: give the dataset folder …']

    So is a folder that does not exist:

    >>> validate_participants_file("no-such-folder")
    ['no such dataset folder: no-such-folder']

    The next three examples make the folder ``my-validate_participants_file``
    where you run them. Delete it before you run them again:
    ``folder.mkdir()`` refuses a folder that exists.

    A folder with no participants file is told so, without an error:

    >>> from pathlib import Path
    >>> folder = Path("my-validate_participants_file")
    >>> folder.mkdir()
    >>> validate_participants_file(folder)
    ['no participants.{parquet,csv,tsv} at my-validate_participants_file. …']

    A date written with slashes is not read as a date, and its row is named,
    counting the first row of values as row 1:

    >>> import pandas as pd
    >>> rows = pd.DataFrame({"participant_id": ["sub-001", "sub-001"],
    ...                      "timestamp": ["2025-02-18", "03/04/2025"]})
    >>> rows.to_csv(folder / "participants.csv", index=False)
    >>> validate_participants_file(folder)
    ["participants: 'timestamp' holds a value that is not a calendar date in ISO 8601 … row 2 ('03/04/2025'), …"]

    A file that lists one participant twice, with nothing to tell the two
    rows apart, fails check 7:

    >>> rows = pd.DataFrame({"participant_id": ["sub-001", "sub-001"], "age": [34, 35]})
    >>> rows.to_csv(folder / "participants.csv", index=False)
    >>> validate_participants_file(folder)
    ["participants: key participant_id must be unique, found 1 duplicate row(s). …"]
    """
    # The entry point a script or notebook calls. Discovery failures are reported as issues rather than
    # raised; a caller wanting an exception can use `read_participants` and `assert_participants` directly.
    try:
        return read_and_check_participants(root, filesystem=filesystem)[1]
    except NotADirectoryError:
        # A file given as the folder (or a path through one): listing it fails, and the reason is the folder.
        return [f"{root} is not a folder: give the dataset folder that holds the participants file, "
                "not a file"]
    except (FileNotFoundError, ValueError) as exc:
        return [str(exc)]


def read_and_check_participants(data_root: StorePath, *, filesystem=None) -> tuple[pd.DataFrame, list[str]]:
    """Read a root's participants file and check it: the frame, and the problems :func:`validate_participants_file`
    reports of it (``[]`` when it conforms).

    The one sequence of the file's checks, for a caller that goes on to use the frame, such as a device's folder
    check (``datasets/compliance.check_participants_file``): after the ``participant_id`` column, a date that a csv
    or tsv holds in another form is named by its rows (:func:`_unread_dates`), and only then are the types and the
    key checked (:func:`check_participants`). A parquet file has no row report: it stores its dates as dates.

    Raises
    ------
    FileNotFoundError, NotADirectoryError, ValueError
        As :func:`read_participants` does: the file cannot be found or read.
    """
    frame, fmt = _read(data_root, filesystem)
    # Part of check 3, after check 2: a date a csv or tsv holds in another form is named by its rows.
    if fmt != "parquet" and schema.PARTICIPANT_ID_COLUMN in frame.columns:
        unread = _unread_dates(frame)
        if unread:
            return frame, [unread]
    return frame, check_participants(frame)


# --- the column dictionary, participants.json ---------------------------------


class ParticipantColumnError(ValueError):
    """A participants column a consumer cannot read: the message says why, and how to fix it."""


@dataclasses.dataclass(frozen=True)
class ParticipantColumn:
    """One participants column as a consumer reads it: checked, typed, described.

    Attributes
    ----------
    name : str
        The column.
    kind : str
        One of :data:`COLUMN_KINDS` (:func:`column_kind`).
    values : pandas.Series
        The column's values, typed by its kind: text (``string``) for a
        categorical or text column, a categorical value written as its
        ``Levels`` key (``2.0`` as ``"2"``); ``float64`` for a numeric one;
        ``boolean``; ``datetime64``. Aligned to the frame's rows, or, read
        ``per_person``, one value per participant, indexed by ``participant_id``.
    levels : dict or None
        ``Levels``, each value mapped to its description, when the entry has them.
    description, long_name, units : str or None
        The entry's ``Description``, ``LongName`` and ``Units``.
    per_person : bool
        Whether :attr:`values` is one value per participant.
    """

    name: str
    kind: str
    values: pd.Series
    levels: dict[str, str] | None = None
    description: str | None = None
    long_name: str | None = None
    units: str | None = None
    per_person: bool = False

    def describe(self, value: t.Any) -> str | None:
        """What a value means, from ``Levels``: ``None`` without ``Levels`` or for a value they do not hold."""
        if self.levels is None or value is None or (not isinstance(value, str) and pd.isna(value)):
            return None
        return self.levels.get(str(value))


def read_dictionary(data_root: StorePath, *, filesystem=None) -> dict | None:
    """The root's ``participants.json`` as a dict, or ``None`` when the root supplies none.

    Parameters
    ----------
    data_root : Path or str
        Dataset root, or a bucket URI (with ``filesystem``).
    filesystem : pyarrow.fs.FileSystem, optional
        Required for a ``gs://`` root.

    Raises
    ------
    ValueError
        A file that is not valid JSON, or not an object mapping columns to entries.
    """
    path = paths.join(paths.location(data_root, filesystem), DICTIONARY_FILENAME)
    if not paths.exists(path, filesystem):
        return None
    try:
        dictionary = json.loads(paths.read_text(path, filesystem))
    except json.JSONDecodeError as error:
        raise ValueError(f"{DICTIONARY_FILENAME} is not valid JSON: {error}") from None
    if not isinstance(dictionary, dict):
        raise ValueError(f"{DICTIONARY_FILENAME} must be a JSON object mapping each column to its entry, got "
                         f"{type(dictionary).__name__}")
    return dictionary


def columns_fingerprint(participants: pd.DataFrame, columns: t.Sequence[str], extra: t.Mapping[str, t.Any]) -> str:
    """A content hash of some participants columns over every row: ``"sha256:<16 hex>"``. **Pure.**

    The one hash of a supplied participants file's content, for whatever is
    built from some of its columns: a label file built from columns
    (``outcomes.labels.participants_fingerprint``) and a ``demographics[...]``
    source (``models.data.tabular.demographics_version``). Each value is read
    as text, a missing one as a marker no value spells, and the rows are
    sorted on every column, so the hash is independent of the file's row order
    and of every column not named. ``extra`` is what else decides how the
    values are read (entries of ``participants.json``, as the caller chooses
    them), hashed as sorted-key JSON after the rows.

    Parameters
    ----------
    participants : pandas.DataFrame
        The participants file as read (:func:`read_participants`).
    columns : sequence of str
        The columns hashed, in this order.
    extra : mapping
        JSON-serialisable; part of the hash.

    Raises
    ------
    ValueError
        A column the file does not have (the first one).
    """
    columns = list(columns)
    missing = [c for c in columns if c not in participants.columns]
    if missing:
        raise ValueError(f"the participants file has no column {missing[0]!r}")
    frame = participants[columns].astype("string").fillna("\x00missing")
    frame = frame.sort_values(columns, kind="stable")
    payload = frame.to_csv(index=False, lineterminator="\n") + json.dumps(extra, sort_keys=True)
    return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def level_description(value: t.Any) -> str | None:
    """A ``Levels`` value's description: BIDS writes a string, or an object with a ``Description``."""
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and isinstance(value.get("Description"), str):
        return value["Description"]
    return None


def entry_problems(column: str, entry: t.Any) -> list[str]:
    """The shape of one dictionary entry, on its own: what makes it unreadable. **Pure.**

    An entry is an object; ``Levels`` maps each value to a description (a
    string, or an object with a ``Description``); ``Format`` is a BIDS format
    (:data:`FORMAT_KINDS`); ``Minimum`` and ``Maximum`` are numbers, the first
    no larger than the second; ``Description``, ``LongName`` and ``Units`` are
    text. A key whose value is null is absent, here and in
    :func:`column_problems`. Any other key is carried and not checked.
    """
    where = f"{DICTIONARY_FILENAME}[{column!r}]"
    if not isinstance(entry, dict):
        return [f"{where} must be an object (Description, Levels, Units, ...), got {type(entry).__name__}"]
    problems: list[str] = []
    levels = entry.get("Levels")
    if levels is not None:
        if not isinstance(levels, dict) or not levels:
            problems.append(f"{where}.Levels must map each value the column holds to what it means")
        else:
            bad = sorted(str(k) for k, v in levels.items() if level_description(v) is None)
            if bad:
                problems.append(f"{where}.Levels gives no description (a text, or an object with a Description) "
                                f"for {_listed(bad)}")
    fmt = entry.get("Format")
    if fmt is not None and fmt not in FORMAT_KINDS:
        problems.append(f"{where}.Format {fmt!r} is not a BIDS format; known: {schema.listed(sorted(FORMAT_KINDS))}")
    bounds = {}
    for key in ("Minimum", "Maximum"):
        value = entry.get(key)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            problems.append(f"{where}.{key} must be a number, got {value!r}")
        else:
            bounds[key] = float(value)
    if len(bounds) == 2 and bounds["Minimum"] > bounds["Maximum"]:
        problems.append(f"{where}: Minimum {bounds['Minimum']:g} is above Maximum {bounds['Maximum']:g}")
    for key in _TEXT_KEYS:
        if entry.get(key) is not None and not isinstance(entry[key], str):
            problems.append(f"{where}.{key} must be text, got {entry[key]!r}")
    return problems


def column_kind(frame: pd.DataFrame, column: str, entry: t.Mapping[str, t.Any] | None) -> str:
    """A column's kind (:data:`COLUMN_KINDS`) by BIDS's rules. **Pure.**

    ``Levels`` makes it categorical; a ``Format`` its kind
    (:data:`FORMAT_KINDS`); ``Units`` alone, numeric; with no entry, or an
    entry saying none of these, the file's own type: boolean, numeric,
    datetime, else text.
    """
    if has_levels(entry):
        return CATEGORICAL
    entry = entry if isinstance(entry, dict) else {}
    if entry.get("Format") in FORMAT_KINDS:
        return FORMAT_KINDS[entry["Format"]]
    if entry.get("Units") is not None:
        return NUMERIC
    dtype = frame[column].dtype
    if pd.api.types.is_bool_dtype(dtype):
        return BOOLEAN
    if pd.api.types.is_numeric_dtype(dtype):
        return NUMERIC
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return DATETIME
    return TEXT


def _categorical_text(
    values: pd.Series, keys: t.Collection[str] | None = None,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Categorical values as text, and which are fractional numbers and which numbers are not finite.

    Both of the last are refused. A whole number is written as
    its integer (``2.0`` and ``2`` as ``"2"``), a boolean as JSON writes it
    (``"true"``, ``"false"``), text as it is; a missing value stays missing.
    With ``keys`` (the column's ``Levels``), text that is a key as written is
    that key; text that is not one of them and writes a decimal number
    (:data:`_DECIMAL_TEXT`: a tsv or csv's ``2.0``) is read as that number, so
    it is ``"2"`` where a parquet file's float would be; and the words true and
    false match the one key of that word whatever its case
    (:data:`_TRUTH_WORDS`: a csv's ``True`` matches ``"true"``, a parquet
    boolean matches ``"True"``), taking the key's spelling. Nothing else is
    matched loosely, and a word two keys could take is matched to neither.
    """
    present = values.notna().to_numpy(dtype=bool)
    nothing = pd.Series(False, index=values.index)
    listed = None if keys is None else {str(k) for k in keys}
    truth = {} if listed is None else {
        word: spelled[0] for word in _TRUTH_WORDS
        if len(spelled := [k for k in sorted(listed) if k.lower() == word]) == 1}

    def keyed(text: str) -> str:
        return text if listed is None or text in listed else truth.get(text.lower(), text)

    if pd.api.types.is_bool_dtype(values.dtype):
        lowered = values.astype("string").str.lower()
        return (pd.Series([pd.NA if pd.isna(v) else keyed(v) for v in lowered], index=values.index, dtype="string"),
                nothing, nothing.copy())
    if pd.api.types.is_numeric_dtype(values.dtype):
        numbers = values.astype("float64").to_numpy()
        finite = np.isfinite(numbers)
        nonfinite = present & ~finite
        whole = np.where(finite, numbers, 0.0)
        fractional = present & finite & (np.floor(whole) != whole)
        text = [pd.NA if not keep else (repr(float(v)) if (frac or bad) else str(int(v)))
                for v, keep, frac, bad in zip(numbers, present, fractional, nonfinite)]
        return (pd.Series(text, index=values.index, dtype="string"),
                pd.Series(fractional, index=values.index, dtype=bool),
                pd.Series(nonfinite, index=values.index, dtype=bool))
    def number(value: float, written: str) -> tuple[t.Any, bool, bool]:
        if not np.isfinite(value):
            return written, False, True
        return (str(int(value)), False, False) if float(value).is_integer() else (written, True, False)

    def one(value: t.Any) -> tuple[t.Any, bool, bool]:
        if value is None or (not isinstance(value, str) and pd.isna(value)):
            return pd.NA, False, False
        if isinstance(value, (bool, np.bool_)):
            return keyed(str(bool(value)).lower()), False, False
        if isinstance(value, (int, np.integer)):
            return str(int(value)), False, False
        if isinstance(value, (float, np.floating)):
            return number(float(value), repr(float(value)))
        text = str(value)
        if listed is not None and text not in listed and _DECIMAL_TEXT.fullmatch(text):
            return number(float(text), text)
        return keyed(text), False, False

    triples = [one(v) for v in values]
    return (pd.Series([p[0] for p in triples], index=values.index, dtype="string"),
            pd.Series([p[1] for p in triples], index=values.index, dtype=bool),
            pd.Series([p[2] for p in triples], index=values.index, dtype=bool))


#: Boolean values a column read as ``boolean`` may hold, as text, lower case.
_BOOLEAN_TEXT: dict[str, bool] = {"true": True, "false": False, "1": True, "0": False}


def _as_boolean(values: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Values as ``boolean``, and which cannot be read as one."""
    if pd.api.types.is_bool_dtype(values.dtype):
        return values.astype("boolean"), pd.Series(False, index=values.index)
    text = _categorical_text(values)[0]
    lowered = text.str.lower()
    out = lowered.map(_BOOLEAN_TEXT).astype("boolean")
    bad = (text.notna() & out.isna()).fillna(False).astype(bool)
    return out, bad


def _counted(frame: pd.DataFrame, mask: pd.Series | np.ndarray) -> str:
    """``"<rows> row(s) of <people> participant(s)"``, both exact."""
    mask = np.asarray(mask, dtype=bool)
    n_people = int(frame.loc[mask, schema.PARTICIPANT_ID_COLUMN].nunique())
    return f"{int(mask.sum()):,} row(s) of {n_people:,} participant(s)"


def _named(values: pd.Series, mask: pd.Series | np.ndarray) -> str:
    """The offending values of ``mask``'s rows, named (:func:`_listed`): the first few, the rest counted."""
    mask = np.asarray(mask, dtype=bool)
    return _listed(values[mask].astype("string"))


def _listed(values: t.Iterable[t.Any], *, quote: bool = True) -> str:
    """Distinct values, sorted as text, the first :data:`_LISTED_VALUES` named and the rest counted.

    Named separated by commas (``schema.listed``): each quoted, as values a file holds (a ``Levels`` key, a
    value, a token such as ``NA``), or bare with ``quote=False``, as names (columns).
    """
    distinct = sorted({str(v) for v in values})
    shown = distinct[:_LISTED_VALUES]
    more = len(distinct) - len(shown)
    return schema.listed(shown, quote=quote) + (f" and {more} more" if more else "")


def _lookalikes(
    frame: pd.DataFrame, text: pd.Series, mask: np.ndarray, *, where: str, kind_words: str, fix: str,
) -> tuple[list[str], np.ndarray]:
    """Split ``mask``'s offending rows: those holding a :data:`MISSING_LOOKALIKES` token get one problem naming
    the tokens, their rows and :data:`MISSING_RULE`; the rest are returned for the caller's own message.

    The tokens come from a fixed list, so they are named as they are; the counts are exact.
    """
    mask = np.asarray(mask, dtype=bool)
    token = mask & text.astype("string").isin(MISSING_LOOKALIKES).fillna(False).to_numpy(dtype=bool)
    if not token.any():
        return [], mask
    tokens = _listed(text[token].astype(str))
    return ([f"{where} {kind_words} {tokens} on {_counted(frame, token)}: {MISSING_RULE}. {fix}"],
            mask & ~token)


def column_problems(
    frame: pd.DataFrame,
    column: str,
    *,
    dictionary: t.Mapping[str, t.Any] | None,
) -> list[str]:
    """Why one participants column fails its dictionary entry, or ``[]``. **Pure.**

    The one definition of a column's check: the entry's shape
    (:func:`entry_problems`), then its values by the column's kind
    (:func:`column_kind`) -- a categorical value outside ``Levels`` (as text, a
    whole-number float as its integer) or fractional; a numeric value that is
    not a number, not whole under ``Format`` ``integer``, or outside
    ``Minimum``/``Maximum``; a ``Minimum``/``Maximum`` on a column that is not
    numeric; a boolean or date value that cannot be read as one, a date that
    names no day (``2025``, ``2025-02``) under ``Format`` ``date`` or ``datetime``
    among them, each named with its row; a time of day under ``Format``
    ``date``; a date column read as numeric. A column the dictionary does not describe is read by its
    file type and has no problem. The first few offending values are named, and
    the counts, of rows and participants, are exact.

    Parameters
    ----------
    frame : pandas.DataFrame
        The participants table, as :func:`read_participants` returns it.
    column : str
        The column to check.
    dictionary : mapping or None
        :func:`read_dictionary`'s output; ``None`` when the root has none.
    """
    if column not in frame.columns:
        return [f"the participants file has no column {column!r}"]
    entry = (dictionary or {}).get(column)
    if entry is None:
        return []
    shape = entry_problems(column, entry)
    if shape:
        return shape
    kind = column_kind(frame, column, entry)
    values = frame[column]
    present = values.notna().to_numpy(dtype=bool)
    where = f"participants column {column!r}"
    problems: list[str] = []
    bounded = [key for key in ("Minimum", "Maximum") if entry.get(key) is not None]
    if bounded and kind != NUMERIC:
        problems.append(f"{where} has {' and '.join(bounded)}, and is read as {kind}, not numeric: give it "
                        "Units or Format 'number'/'integer' (and no Levels), or drop the bound")
    if kind == CATEGORICAL:
        keys = {str(k) for k in entry["Levels"]}
        text, fractional, nonfinite = _categorical_text(values, keys)
        frac = fractional.to_numpy(dtype=bool)
        bad = nonfinite.to_numpy(dtype=bool)
        if bad.any():
            problems.append(f"{where} has Levels and holds number(s) that are not finite "
                            f"{_named(text, bad)} on {_counted(frame, bad)}: a categorical "
                            "value is a code or a word")
        if frac.any():
            problems.append(f"{where} has Levels and holds fractional value(s) {_named(text, frac)} "
                            f"on {_counted(frame, frac)}: a categorical value is a code or a word")
        outside = present & ~frac & ~bad & ~text.isin(keys).fillna(False).to_numpy(dtype=bool)
        token, outside = _lookalikes(frame, text, outside, where=where, kind_words="holds",
                                     fix="Its Levels do not list it: list it there if it is a state, or write n/a "
                                         "where the value is missing")
        problems += token
        if outside.any():
            problems.append(f"{where} holds value(s) {_named(text, outside)} that its Levels do not "
                            f"list, on {_counted(frame, outside)}; Levels list {_listed(keys)}")
    elif kind == NUMERIC and pd.api.types.is_datetime64_any_dtype(values.dtype):
        problems.append(f"{where} holds dates and its entry reads it as numeric (Units or a numeric Format): "
                        "give it Format 'date' or 'datetime', or drop Units")
    elif kind == NUMERIC:
        if pd.api.types.is_bool_dtype(values.dtype):
            numbers = values.astype("float64")
        else:
            numbers = pd.to_numeric(values, errors="coerce").astype("float64")
        unreadable = present & numbers.isna().to_numpy(dtype=bool)
        token, unreadable = _lookalikes(frame, values, unreadable, where=where, kind_words="is numeric and holds",
                                        fix="Write n/a where the value is missing")
        problems += token
        if unreadable.any():
            problems.append(f"{where} is numeric and holds value(s) that are not numbers, "
                            f"{_named(values, unreadable)}, on {_counted(frame, unreadable)}")
        infinite = numbers.notna().to_numpy(dtype=bool) & ~np.isfinite(numbers.fillna(0).to_numpy())
        if infinite.any():
            problems.append(f"{where} is numeric and holds number(s) that are not finite, "
                            f"{_named(numbers.astype('string'), infinite)}, on "
                            f"{_counted(frame, infinite)}: a measured value is a finite number")
        finite = numbers.notna().to_numpy(dtype=bool) & ~infinite
        if entry.get("Format") == "integer":
            whole = np.floor(numbers.fillna(0).to_numpy()) == numbers.fillna(0).to_numpy()
            fractional = finite & ~whole
            if fractional.any():
                problems.append(f"{where} has Format 'integer' and holds fractional value(s) on "
                                f"{_counted(frame, fractional)}")
        for key in bounded:
            bound = float(entry[key])
            outside = numbers < bound if key == "Minimum" else numbers > bound
            out = finite & outside.fillna(False).to_numpy(dtype=bool)
            if out.any():
                problems.append(f"{where} holds value(s) beyond its {key} {bound:g} on "
                                f"{_counted(frame, out)}")
    else:
        if kind == BOOLEAN:
            _, bad = _as_boolean(values)
            token, bad = _lookalikes(frame, values, bad.to_numpy(), where=where, kind_words="has Format 'boolean' "
                                     "and holds", fix="Write n/a where the value is missing")
            problems += token
            if bad.any():
                problems.append(f"{where} has Format 'boolean' and holds value(s) "
                                f"{_named(values, bad)} that are not true/false/1/0, on "
                                f"{_counted(frame, bad)}")
        elif kind == DATETIME:
            fmt = entry.get("Format")
            dates = None
            if pd.api.types.is_datetime64_any_dtype(values.dtype):
                dates = values
            elif pd.api.types.is_numeric_dtype(values.dtype) or pd.api.types.is_bool_dtype(values.dtype):
                # A number is not a date: read as one, an integer would be nanoseconds after 1970.
                problems.append(f"{where} has Format {fmt!r} and holds numbers, not dates: write each as ISO 8601 "
                                "text (2024-01-31, or 2024-01-31T09:30:00), or store a date type")
            else:
                # A `date` is read by the rule of the three date columns (`_as_written_dates`), so `2025` or
                # `2025/02/18` is refused, not read as a day it may not be; a `datetime` by pandas' ISO 8601 reader,
                # less a date that names no day (`_as_full_dates`): `2025` is refused there too, `2025/02/18` read.
                dates = _format_dates(values, fmt)
                unreadable = present & dates.isna().to_numpy(dtype=bool)
                token, unreadable = _lookalikes(frame, values, unreadable, where=where,
                                                kind_words=f"has Format {fmt!r} and holds",
                                                fix="Write n/a where the date is missing")
                problems += token
                if unreadable.any():
                    words, advice = _UNREAD_DATE_WORDS[fmt]
                    problems.append(f"{where} has Format {fmt!r} and {words} on {int(unreadable.sum()):,} row(s): "
                                    f"{_rows_named(values, unreadable)}, {FIRST_ROW_WORDS}. {advice}")
            if fmt == "date" and dates is not None:
                # A date holds no time of day; one that does disagrees with its dictionary, which is reported,
                # never repaired by dropping the time.
                timed = (dates.notna() & (dates != dates.dt.normalize())).fillna(False).to_numpy(dtype=bool)
                if timed.any():
                    problems.append(f"{where} has Format 'date' and holds value(s) with a time of day, on "
                                    f"{_counted(frame, timed)}: give it Format 'datetime' if the times are "
                                    "part of the data, or remove them")
    return problems


#: The one definition of a date written as text in a date column of a tsv or csv participants file (``timestamp``,
#: ``label_start``, ``label_end``): a full calendar date in ISO 8601, in the extended form (``2025-02-18``) or, on
#: its own, the basic one (``20250218``); the extended form optionally followed by ``T`` or a space and a time of
#: day, ``hh:mm`` or ``hh:mm:ss`` with an optional decimal fraction of the second (``2025-02-18 09:30``,
#: ``2025-02-18T09:30:15.250``); no time zone. Matched whole, by :func:`_as_written_dates`.
#:
#: pandas' own ISO 8601 reader takes more, and takes it without a word: a year alone or a year and month as their
#: first day (``2025`` as 1 January, which turns an annual wave into a series of New Year's Days), ``/`` and ``.``
#: as separators, unpadded parts, an hour alone, and a time in the basic form. A value in one of those forms is
#: left unread, so the check names its row instead. ISO 8601 does not mix its basic and extended forms in one
#: value, so a time follows only the extended date (``20250218T09:30`` and ``20250218T093000`` are not read).
#: The canonical text tables have a rule of their own (``io/canonical._TEXT_TIME``), which leaves out the basic
#: date: a table RISE UP writes never holds one. A column that ``participants.json`` gives ``Format`` ``date`` is
#: read by it too (:func:`column_problems`, :func:`_typed`); one given ``datetime`` by :func:`_as_full_dates`,
#: pandas' ISO 8601 reader less a date that names no day (:data:`_PARTIAL_DATE_TEXT`, which this pattern never
#: matches). So are a label file's span dates and a covariates table's ``date``, when text
#: (:func:`dates_as_written`).
_ISO_DATE_TEXT: re.Pattern = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}(?:[T ][0-9]{2}:[0-9]{2}(?::[0-9]{2}(?:\.[0-9]+)?)?)?|[0-9]{8}")


def _as_written_dates(values: pd.Series) -> pd.Series:
    """A date column of a tsv or csv read as dates: a text value :data:`_ISO_DATE_TEXT` does not match whole is
    missing, and the rest is read by :func:`_as_dates`.

    The reading of a supplied table's date columns, for :func:`dates_as_written` (the three date columns of a
    participants file, a label file's span dates, a covariates table's ``date``), and of a column
    ``participants.json`` gives ``Format`` ``date`` (:func:`column_problems`, :func:`_typed`). A value that is not
    text (a date a parquet file types) is left to :func:`_as_dates`.
    """
    if pd.api.types.is_datetime64_any_dtype(values.dtype):
        return values
    written = np.fromiter((not isinstance(value, str) or _ISO_DATE_TEXT.fullmatch(value) is not None
                           for value in values.astype(object)), dtype=bool, count=len(values))
    return _as_dates(values.where(written))


#: The one definition of a date that names no day: a year alone, or a year and a month (``2025``, ``2025-02``,
#: ``2025/2``, ``2025.02``, ``2025 02``, ``2025\02``: every separator the reader takes), which pandas' ISO 8601
#: reader takes as its first day. Matched whole, by
#: :func:`_as_full_dates`, so a column ``participants.json`` gives ``Format`` ``datetime`` refuses it, its rows named,
#: while its time of day stays optional. :data:`_ISO_DATE_TEXT`, the stricter rule of a ``date`` column and of the
#: three date columns, never matches one, so all of them refuse it: a half-written date never becomes a day the
#: study did not record.
_PARTIAL_DATE_TEXT: re.Pattern = re.compile(r"\s*[0-9]{4}(?:[-/. \\][0-9]{1,2})?")


def _as_full_dates(values: pd.Series) -> pd.Series:
    """A ``datetime`` column read as dates: a text value that names no day (:data:`_PARTIAL_DATE_TEXT`) is missing,
    and the rest is read by :func:`_as_dates`, so a time of day is optional and any form pandas' ISO 8601 reader
    takes of a full date is read (``2025-02-18T09:30``, ``20250218T093000``, ``2025/02/18``, a time zone)."""
    if pd.api.types.is_datetime64_any_dtype(values.dtype):
        return values
    full = np.fromiter((not isinstance(value, str) or _PARTIAL_DATE_TEXT.fullmatch(value) is None
                        for value in values.astype(object)), dtype=bool, count=len(values))
    return _as_dates(values.where(full))


def _format_dates(values: pd.Series, fmt: t.Any) -> pd.Series:
    """A column ``participants.json`` gives ``Format`` ``date`` or ``datetime``, read as dates by its format's rule:
    :func:`_as_written_dates` for ``date``, :func:`_as_full_dates` for ``datetime``. The one reading of both, for
    the check (:func:`column_problems`) and the typed values (:func:`_typed`)."""
    return _as_written_dates(values) if fmt == "date" else _as_full_dates(values)


def _as_dates(values: pd.Series) -> pd.Series:
    """Text read as ISO 8601 dates (``2024-01-31``, ``2024-01-31T09:30:00``), a value that is not one missing.

    ``format="ISO8601"``, so a column mixing a date and a date with a time of
    day is read whole, not by the format pandas guesses from its first value.
    Values that cannot be read together (mixed time zones, on a pandas that
    refuses them) are all unreadable.
    """
    if pd.api.types.is_datetime64_any_dtype(values.dtype):
        return values
    try:
        with warnings.catch_warnings():
            # pandas warns that it will refuse mixed time zones, which are unreadable here already.
            warnings.simplefilter("ignore", FutureWarning)
            dates = pd.to_datetime(values, errors="coerce", format="ISO8601")
    except (ValueError, TypeError):
        dates = None
    if dates is None or not pd.api.types.is_datetime64_any_dtype(dates.dtype):
        # Values pandas read one by one (mixed time zones) are not read together.
        return pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns]")
    return dates


def check_dictionary(
    frame: pd.DataFrame,
    dictionary: t.Mapping[str, t.Any] | None,
) -> list[str]:
    """Every problem of a root's column dictionary against its participants file, or ``[]``. **Pure.**

    An entry naming no column of the file, then each described column's
    :func:`column_problems`. What ``riseup.run.check_tables`` reports; a
    consumer reading one column refuses on that column's problems alone
    (:func:`participant_column`). ``None`` (no dictionary) has none.
    """
    if not dictionary:
        return []
    problems: list[str] = []
    stray = sorted(str(k) for k in dictionary if k not in frame.columns)
    if stray:
        problems.append(f"{DICTIONARY_FILENAME} describes {len(stray)} column(s) the participants file does not "
                        f"have: {_listed(stray, quote=False)}")
    for column in [c for c in dictionary if c in frame.columns]:
        problems += column_problems(frame, column, dictionary=dictionary)
    return problems


def undescribed_token_problems(
    frame: pd.DataFrame, dictionary: t.Mapping[str, t.Any] | None,
) -> list[str]:
    """Tokens another tool writes for missing in a column the dictionary does not describe, or ``[]``. **Pure.**

    For a frame read from a **tsv or csv** (the caller's to know; a parquet file
    keeps its types). A column with no entry is read by its file type, so one
    ``NA`` among numbers makes it text and nothing checks it: such a column --
    every value a number but some :data:`MISSING_LOOKALIKES` -- is reported,
    naming the tokens, their rows and people, and :data:`MISSING_RULE`. A
    warning, not a refusal: the column reads as text until the tokens become
    ``n/a`` or an entry describes it. The schema's own columns are left to the
    gate.
    """
    if schema.PARTICIPANT_ID_COLUMN not in frame.columns:
        return []
    described = set(dictionary or {})
    problems: list[str] = []
    for column in frame.columns:
        if column in described or column in schema.PARTICIPANT_DTYPES or frame[column].dtype != object:
            continue
        text = frame[column].astype("string")
        present = text.notna().to_numpy(dtype=bool)
        token = present & text.isin(MISSING_LOOKALIKES).fillna(False).to_numpy(dtype=bool)
        rest = present & ~token
        if not token.any() or not rest.any():
            continue
        if pd.to_numeric(text[rest], errors="coerce").isna().any():
            continue  # a value that is no number: the column is text, as the file wrote it
        found, _ = _lookalikes(frame, text, token, where=f"participants column {column!r}",
                               kind_words="has no entry in participants.json, every other value is a number, "
                                          "and it holds",
                               fix="It is read as text: write n/a where the value is missing, or describe the "
                                   "column with Units or a numeric Format to have it checked")
        problems += found
    return problems


def validate_text_file_tokens(data_root: StorePath, *, filesystem=None) -> list[str]:
    """Find a root's participants file and, for a tsv or csv, :func:`undescribed_token_problems`; ``[]`` otherwise.

    A file or dictionary that cannot be read is reported where it is read
    (:func:`validate_participants_file`, :func:`validate_participants_dictionary`),
    so here it gives nothing.
    """
    try:
        path = find_participants_file(data_root, filesystem=filesystem)
        if paths.basename(path).rsplit(".", 1)[-1].lower() == "parquet":
            return []
        frame = read_participants(data_root, filesystem=filesystem)
        dictionary = read_dictionary(data_root, filesystem=filesystem)
    except (FileNotFoundError, ValueError):
        return []
    return undescribed_token_problems(frame, dictionary)


def validate_participants_dictionary(
    data_root: StorePath, *, filesystem=None
) -> list[str] | None:
    """Find and check a root's ``participants.json``: ``None`` when it supplies none, else its problems.

    Reads the participants file and the dictionary; a file that cannot be read,
    or has no ``participant_id`` to count a column's rows by, is reported as the
    one problem, as :func:`validate_participants_file` does.
    """
    try:
        dictionary = read_dictionary(data_root, filesystem=filesystem)
    except ValueError as exc:
        return [str(exc)]
    if dictionary is None:
        return None
    try:
        frame = read_participants(data_root, filesystem=filesystem)
    except (FileNotFoundError, ValueError) as exc:
        return [f"{DICTIONARY_FILENAME} cannot be checked: {exc}"]
    if schema.PARTICIPANT_ID_COLUMN not in frame.columns:
        return [f"{DICTIONARY_FILENAME} cannot be checked: the participants file has no "
                f"{schema.PARTICIPANT_ID_COLUMN!r} column"]
    return check_dictionary(frame, dictionary)


def _typed(values: pd.Series, kind: str, entry: t.Mapping[str, t.Any]) -> pd.Series:
    """A checked column's values typed by its kind (:class:`ParticipantColumn`)."""
    if kind == CATEGORICAL:
        return _categorical_text(values, {str(k) for k in entry["Levels"]})[0]
    if kind == NUMERIC:
        if pd.api.types.is_bool_dtype(values.dtype):
            return values.astype("float64")
        return pd.to_numeric(values, errors="coerce").astype("float64")
    if kind == BOOLEAN:
        return _as_boolean(values)[0]
    if kind == DATETIME:
        return _format_dates(values, entry.get("Format"))
    return values.astype("string")


def _per_person(frame: pd.DataFrame, values: pd.Series, column: str) -> pd.Series:
    """One value per participant, or refuse: a missing value counts as a value."""
    pid = schema.PARTICIPANT_ID_COLUMN
    people = frame[pid].astype("string")
    marker = values.astype(object).where(values.notna(), "\x00missing")
    distinct = marker.groupby(people.to_numpy(), sort=True).nunique()
    several = distinct[distinct > 1]
    if len(several):
        n_missing = int(sum(
            1 for person in several.index
            if (marker[(people == person).to_numpy(dtype=bool)] == "\x00missing").any()))
        raise ParticipantColumnError(
            f"participants column {column!r} is not per-person: "
            f"{len(several):,} participant(s) hold more than one value on their "
            f"rows (for {n_missing:,} of them, a missing value beside a value). "
            "A per-person fact holds the same value on every row of a person, a missing value included: fill it "
            "on every row in the participants file, or use a column that is per-person (for example a year of "
            "birth, not an age at the visit)")
    first = values.groupby(people.to_numpy(), sort=True).first()
    has_value = values.notna().groupby(people.to_numpy(), sort=True).any()
    out = first.where(has_value.reindex(first.index).to_numpy(dtype=bool))
    out.index = pd.Index(out.index.astype(str), name=pid, dtype="string")
    return out.astype(values.dtype)


def participant_column(
    frame: pd.DataFrame,
    column: str,
    *,
    dictionary: t.Mapping[str, t.Any] | None,
    per_person: bool = False,
) -> ParticipantColumn:
    """Read one participants column as a consumer reads it: checked, typed and described.

    The one column function: it refuses when the column fails
    its dictionary entry (:func:`column_problems`), types its values by its kind
    (:func:`column_kind`), carries the entry's descriptions, and, with
    ``per_person``, returns one value per participant, refusing a column on
    which some person holds two values (a missing value counts as one).

    Parameters
    ----------
    frame : pandas.DataFrame
        The participants table, as :func:`read_participants` returns it.
    column : str
        The column to read.
    dictionary : mapping or None
        :func:`read_dictionary`'s output; ``None`` reads the column by its file type.
    per_person : bool
        Return one value per participant (indexed by ``participant_id``).

    Returns
    -------
    ParticipantColumn

    Raises
    ------
    ParticipantColumnError
        No such column; a column failing its entry; with ``per_person``, a
        column some person holds two values of.
    """
    problems = column_problems(frame, column, dictionary=dictionary)
    if problems:
        raise ParticipantColumnError(
            f"participants column {column!r} cannot be read: " + "; ".join(problems)
            + ("" if column not in frame.columns else
               f". Fix the file or its {DICTIONARY_FILENAME} entry (python -m riseup.run.check_tables --data-root "
               "<root> lists every problem)"))
    entry = (dictionary or {}).get(column) or {}
    kind = column_kind(frame, column, entry)
    values = _typed(frame[column], kind, entry)
    if per_person:
        values = _per_person(frame, values, column)
    levels = entry.get("Levels")
    return ParticipantColumn(
        name=column,
        kind=kind,
        values=values,
        levels=None if not levels else {str(k): level_description(v) for k, v in levels.items()},
        description=entry.get("Description"),
        long_name=entry.get("LongName"),
        units=entry.get("Units"),
        per_person=per_person,
    )
