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
import os
import re
import typing as t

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
        does not count rather than being told nothing is there.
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
            f"{sorted(paths.basename(p) for p in found)}. Exactly one is "
            "expected -- choosing between them is the study's decision, not "
            "this package's."
        )
    if not found:
        # A listing, not a glob: `paths.list_dir` is the one form that works on
        # both backends, and this diagnostic is the reason a root holding
        # `participants.xlsx` is told why that does not count.
        others = sorted(
            name
            for name, is_file in paths.list_dir(root, filesystem)
            if is_file
            and name.startswith(f"{stem}.")
            and name.rsplit(".", 1)[-1].lower() != "json"
        )
        detail = (
            f" (found {others}, which is not one of {list(SUPPORTED_FORMATS)})"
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


def read_participants(data_root: StorePath, *, filesystem=None) -> pd.DataFrame:
    """Read the dataset root's participants file.

    The I/O half of this module. Nothing is renamed, dropped or re-valued, so
    a change in the supplied file surfaces in :func:`check_participants`
    rather than being quietly absorbed by the reader.

    The single exception is restoring a type the *format* could not carry, which
    is two things and no more. For ``csv``/``tsv``, which hold no type
    information at all, every declared datetime column is parsed back
    (:data:`_DATETIME_COLUMNS`) -- exactly as ``io/canonical.py`` does on read,
    for the same reason. And for every format, a declared string column that came
    back as ``object`` is restored to ``string`` (:data:`_STRING_COLUMNS`), since
    ``object`` is what ``pd.read_csv`` always hands back for text and what
    ``pd.read_parquet`` hands back for a pyarrow string.

    **A tsv or csv is read as its text where text decides** (:func:`read_text_table`):
    only ``n/a`` and an empty cell are missing (:data:`MISSING_TOKENS`), so
    ``NA``, ``None`` or ``null`` is a value, checked like any other; the
    identifiers are read as text (:data:`_IDENTIFIER_COLUMNS`), so a numeric id
    is the id as written; and a column the root's ``participants.json`` gives
    ``Levels`` is read as text, so its values are compared with the keys as
    they are written (a zero-padded ``01`` stays ``01``; :func:`column_problems`).

    Both lists are **derived from** ``schema.PARTICIPANT_DTYPES`` rather than
    written out here, so a column added to the schema is restored without an edit
    to this function -- see :data:`_DATETIME_COLUMNS` for the defect that rule
    exists to prevent.

    Restoring a type is not coercing a value, and the difference is the whole
    point. Everything else is left as read, so a ``participant_id`` a parquet
    file stores as a number, a ``label_state`` written as an integer code, or an unparseable
    ``label_start`` is reported by :func:`check_participants` instead of being
    silently repaired into passing. A ``label_start`` carrying a time component
    is likewise restored and then **refused** by the gate's midnight check, which
    is the error the reader exists to let through rather than mask.

    Parameters
    ----------
    data_root : Path or str
        Dataset root, e.g. ``data/my_study``, or a bucket URI (with ``filesystem``).
    filesystem : pyarrow.fs.FileSystem, optional
        Required for a ``gs://`` root -- see :func:`find_participants_file`.
        This is what lets ``labeling.py`` run against a Workbench bucket;
        ``labeling`` itself needs no filesystem, because every one of its entry
        points takes the frame this returns.

    Returns
    -------
    pd.DataFrame
        The file as read, with declared datetimes parsed for the text formats and
        declared string columns restored from ``object``.

    Raises
    ------
    FileNotFoundError
        If the root declares no participants file.
    ValueError
        If it declares several.
    """
    path = find_participants_file(data_root, filesystem=filesystem)
    fmt = paths.basename(path).rsplit(".", 1)[-1].lower()
    text_columns = () if fmt == "parquet" else _levelled_columns(data_root, filesystem)
    frame = _read_file(path, fmt, filesystem, text_columns=text_columns)

    if fmt != "parquet":
        for column in _DATETIME_COLUMNS:
            if column not in frame.columns:
                continue
            try:
                # The *declared* dtype, not whatever pd.to_datetime infers: text
                # formats round-trip to microsecond resolution, and restoring a
                # type means restoring the one the schema names.
                frame[column] = pd.to_datetime(frame[column]).astype(
                    schema.PARTICIPANT_DTYPES[column]
                )
            except (ValueError, TypeError):
                # Unparseable: leave it as read so the dtype check reports it
                # rather than this reader raising out of a validation call.
                continue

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
    return frame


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
            f"participants: missing required column(s) {missing_core}. RISE UP "
            f"needs {schema.PARTICIPANT_COLUMNS} to know which recordings "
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


def validate_participants_file(data_root: StorePath, *, filesystem=None) -> list[str]:
    """Find, read and check a dataset root's participants file.

    The entry point a script or notebook calls. Discovery failures are
    reported as issues rather than raised, so one call reports every reason a
    root's participants table is unusable -- a caller wanting an exception can
    use :func:`read_participants` and :func:`assert_participants` directly.

    Parameters
    ----------
    data_root : Path or str
        Dataset root, e.g. ``data/my_study``, or a bucket URI (with ``filesystem``).
    filesystem : pyarrow.fs.FileSystem, optional
        Required for a ``gs://`` root.

    Returns
    -------
    list of str
        Human-readable problems; empty when the root declares exactly one
        conformant participants file.
    """
    try:
        df = read_participants(data_root, filesystem=filesystem)
    except (FileNotFoundError, ValueError) as exc:
        return [str(exc)]
    return check_participants(df)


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
                                f"for {bad[:_LISTED_VALUES]}")
    fmt = entry.get("Format")
    if fmt is not None and fmt not in FORMAT_KINDS:
        problems.append(f"{where}.Format {fmt!r} is not a BIDS format; known: {sorted(FORMAT_KINDS)}")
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


def _listed(values: t.Iterable[t.Any]) -> str:
    """Distinct values, sorted as text, the first :data:`_LISTED_VALUES` named and the rest counted."""
    distinct = sorted({str(v) for v in values})
    shown = distinct[:_LISTED_VALUES]
    more = len(distinct) - len(shown)
    return f"{shown}" + (f" and {more} more" if more else "")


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
    numeric; a boolean or date value that cannot be read as one; a time of day
    under ``Format`` ``date``; a date column read as numeric. A column the dictionary does not describe is read by its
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
                dates = _as_dates(values)
                unreadable = present & dates.isna().to_numpy(dtype=bool)
                token, unreadable = _lookalikes(frame, values, unreadable, where=where,
                                                kind_words=f"has Format {fmt!r} and holds",
                                                fix="Write n/a where the date is missing")
                problems += token
                if unreadable.any():
                    problems.append(f"{where} has Format {fmt!r} and holds value(s) that are not dates in ISO 8601 "
                                    f"(2024-01-31, or 2024-01-31T09:30:00), on {_counted(frame, unreadable)}")
            if fmt == "date" and dates is not None:
                # A date holds no time of day; one that does disagrees with its dictionary, which is reported,
                # never repaired by dropping the time.
                timed = (dates.notna() & (dates != dates.dt.normalize())).fillna(False).to_numpy(dtype=bool)
                if timed.any():
                    problems.append(f"{where} has Format 'date' and holds value(s) with a time of day, on "
                                    f"{_counted(frame, timed)}: give it Format 'datetime' if the times are "
                                    "part of the data, or remove them")
    return problems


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
        return pd.to_datetime(values, errors="coerce", format="ISO8601")
    except (ValueError, TypeError):
        return pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns]")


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
                        f"have: {_listed(stray)}")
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
        return _as_dates(values)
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
