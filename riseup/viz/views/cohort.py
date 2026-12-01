"""The participants file, described by measurement: what each column is.

The supplied participants file has no schema beyond ``participant_id``. One
study's holds three columns, another's hundreds, in any language, and a
stranger's will be different again. So nothing here is written against a
known column: every judgement -- is this column a category, a date, free text,
can it group people -- is made from the values.

**Words come from the dataset's own dictionary where it has one.**
``participants.json`` may say what a column is and what its codes mean
(``smoker``: "Current smoker", ``"1"``: "Yes");
:func:`dictionary_words` turns it into what a page writes, and a column with no
entry is written as the file writes it. The words never decide anything: a
column's class and who a filter keeps are measured from the values either way.

**Four functions, all pure** (a frame in, a frame or a small record out):

:func:`reduce_participants`
    One row per person. The file is *long* (one row per visit or session), and
    a person's rows either agree, disagree, or say nothing; the three are kept
    apart.
:func:`profile_participants`
    One row per column: its class, how many people have a value, whether it
    can group the cohort, ranked most useful first.
:func:`describe_column`
    Statistics for one column the user picked, over people.
:func:`participants_head`
    The first rows of the file as supplied, with free-text columns withheld
    unless asked for.

**Counted over people, not rows.** A column filled at the baseline visit only
is a fraction filled over a long file's rows and fully filled over its
participants, and "how many
of my participants have this" is the question a researcher asks. Row counts
are reported beside, as information.

**Free text is withheld by default, and detected by measurement.** A text
column is free text when *any* of its values has at least
``ProfileSettings.free_text_min_words`` words -- any, not a typical one. A
medication column, say, can be mostly drug names yet carry the odd paragraph,
with most of its values repeated: a rule about long, mostly-unique values
would show it. Withholding a harmless column costs
a click; showing a paragraph of someone's clinical history is a disclosure.
Detection reads the file's rows before any reduction, so a paragraph that
differs between two visits still counts. 🛑 **Never a list of column names**:
that protects only the files whose names it lists, and nothing on the one in
front of the user.

**The thresholds are recorded, not buried.** They decide how a column is
*displayed*, never what a stored value means, so defaults are permitted
-- and every profile carries the :class:`ProfileSettings` it
was made with, so a page can say what "categorical" meant.

Counts are exact. A disclosure floor, where a dataset declares one, applies at
an export step, never here.
"""

from __future__ import annotations

import dataclasses
import re
import typing as t

import numpy as np
import pandas as pd

from riseup.preprocessing import schema
from riseup.preprocessing.tables import participants as participants_table
from riseup.preprocessing.tables import reduce

# --------------------------------------------------------------------------
# Settings and vocabulary
# --------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class ProfileSettings:
    """The display thresholds a profile was made with.

    Attributes
    ----------
    max_categorical_levels : int
        A whole-number or text column with at most this many distinct values
        is categorical. 12 sits between the two kinds of whole-number column a
        clinical instrument exports: its coded answers, which run to about a
        dozen levels, and its scale scores, which run past it.
    free_text_min_words : int
        A text column is free text when any value has at least this many
        whitespace-separated words. At 4 it catches a clinician's note and no
        serial number, device code or short label, which run to at most 3
        words.
    """

    max_categorical_levels: int = 12
    free_text_min_words: int = 4

    def __post_init__(self) -> None:
        if self.max_categorical_levels < 3:
            raise ValueError(
                "max_categorical_levels must be at least 3: two levels are 'binary', "
                f"got {self.max_categorical_levels}."
            )
        if self.free_text_min_words < 2:
            raise ValueError(
                "free_text_min_words must be at least 2, or every word counts as prose; "
                f"got {self.free_text_min_words}."
            )


#: Column classes, in the order they are tested -- the first that matches
#: wins -- which is also the order they are ranked in the picker, with the
#: groupable classes moved to the front (see :data:`RANK_ORDER`).
EMPTY: str = "empty"
FREE_TEXT: str = "free_text"
DATE: str = "date"
CONSTANT: str = "constant"
IDENTIFIER: str = "identifier"
BINARY: str = "binary"
CATEGORICAL: str = "categorical"
CONTINUOUS: str = "continuous"
MANY_LEVEL_TEXT: str = "many_level_text"

#: Every class, most useful first. Free text is last: it is withheld.
RANK_ORDER: tuple[str, ...] = (
    BINARY,
    CATEGORICAL,
    CONTINUOUS,
    DATE,
    MANY_LEVEL_TEXT,
    IDENTIFIER,
    CONSTANT,
    EMPTY,
    FREE_TEXT,
)

#: Each class in plain words, for a reader who does not code. One definition,
#: so every page names a class the same way. The categorical label is written
#: for the default threshold; a page using other settings says so beside it.
CLASS_LABELS: dict[str, str] = {
    BINARY: "Two values",
    CATEGORICAL: "A few values (12 or fewer)",
    CONTINUOUS: "Measurement",
    DATE: "Date",
    MANY_LEVEL_TEXT: "Text, many values",
    IDENTIFIER: "Different for everyone",
    CONSTANT: "Same for everyone",
    EMPTY: "Empty",
    FREE_TEXT: "Free text (hidden)",
}

#: Classes whose values are levels a cohort can be split by.
GROUPABLE_CLASSES: frozenset[str] = frozenset({BINARY, CATEGORICAL})

#: Classes whose **values** a description never returns: prose, per-person
#: identifiers, and text with too many levels to summarise as counts.
WITHHELD_CLASSES: frozenset[str] = frozenset({FREE_TEXT, IDENTIFIER, MANY_LEVEL_TEXT})

#: Columns that differ from row to row by design and are therefore left out of
#: the reduction and the profile: the identity, the columns that extend the
#: file's key (a session, a timestamp), and the label spans, which are events
#: over time rather than properties of a person. Reduced, every one would read
#: "disagree" for every multi-row participant. Reported as left out, never
#: silently dropped.
STRUCTURAL_COLUMNS: tuple[str, ...] = (
    schema.PARTICIPANT_ID_COLUMN,
    schema.SESSION_COLUMN,
    "timestamp",
    *schema.LABEL_SPAN_COLUMNS,
    schema.LABEL_STATE_COLUMN,
)

#: A date written as text must look like ISO 8601 before it is parsed. A
#: general parser reads the code ``"12"`` as the 12th of this month.
_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}([ T]\d{2}:\d{2}(:\d{2}(\.\d+)?)?)?$")


# --------------------------------------------------------------------------
# One row per person
# --------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Reduced:
    """The participants file at one row per person.

    Attributes
    ----------
    values : pandas.DataFrame
        Indexed by ``participant_id``, one column per non-structural column,
        dtypes kept (a number stays a number). A cell holds the value every
        one of that person's rows agreed on, and ``<NA>`` otherwise.
    status : pandas.DataFrame
        Same shape. Each cell is ``reduce.AGREED``, ``reduce.DISAGREED`` (the
        person's rows carry different values) or ``reduce.ABSENT`` (no row
        carries one). The three are kept apart because "the visits disagree"
        and "nobody filled it in" call for different things from a reader.
    left_out : tuple of str
        The structural columns present in the file and not reduced.
    n_rows : int
        Rows in the file as supplied.
    """

    values: pd.DataFrame
    status: pd.DataFrame
    left_out: tuple[str, ...]
    n_rows: int

    @property
    def n_participants(self) -> int:
        return int(len(self.values))


def _typed(frame: pd.DataFrame, columns: t.Sequence[str]) -> pd.DataFrame:
    """The columns with types that carry ``<NA>``: one rule for what counts as missing.

    Typed extension dtypes carry <NA> without turning ints into floats or
    booleans into objects. Floats stay floats: whether a number is whole is a
    question about its values, asked in the profile.
    """
    body = frame[list(columns)].convert_dtypes(convert_integer=False)
    # `convert_integer=False` also leaves numpy integer columns alone, and a
    # numpy integer cannot hold <NA>: move them to the nullable type.
    return body.astype({c: "Int64" for c in body.columns if body[c].dtype.kind in "iu"})


def reduce_participants(frame: pd.DataFrame) -> Reduced:
    """Reduce a supplied participants file to one row per person.

    The same agree / disagree / absent rule as
    ``tables.reduce.single_or_absent``, applied to every column at once and
    keeping each column's type -- ``single_or_none_by_group`` returns strings,
    which would turn ``age`` into text.

    Parameters
    ----------
    frame : pandas.DataFrame
        A participants file as ``tables.participants.read_participants``
        returns it. Must carry ``participant_id``.

    Returns
    -------
    Reduced
    """
    if schema.PARTICIPANT_ID_COLUMN not in frame.columns:
        raise ValueError(
            f"The participants file has no '{schema.PARTICIPANT_ID_COLUMN}' column, "
            "so its rows cannot be matched to people."
        )
    left_out = tuple(
        c for c in STRUCTURAL_COLUMNS
        if c in frame.columns and c != schema.PARTICIPANT_ID_COLUMN
    )
    data_columns = [c for c in frame.columns if c not in STRUCTURAL_COLUMNS]
    body = _typed(frame, data_columns)
    ids = frame[schema.PARTICIPANT_ID_COLUMN].astype(schema.ID_DTYPE)
    grouped = body.groupby(ids.rename(schema.PARTICIPANT_ID_COLUMN), sort=True, dropna=True)

    distinct = grouped.nunique(dropna=True)
    status = pd.DataFrame(
        np.select(
            [distinct.to_numpy() == 1, distinct.to_numpy() == 0],
            [reduce.AGREED, reduce.ABSENT],
            default=reduce.DISAGREED,
        ),
        index=distinct.index,
        columns=distinct.columns,
    )
    first = grouped.first()
    values = first.where(status == reduce.AGREED)
    # `where` can fall back to object for extension dtypes; put them back.
    values = values.astype(body.dtypes.to_dict())
    return Reduced(values=values, status=status, left_out=left_out, n_rows=int(len(frame)))


# --------------------------------------------------------------------------
# The profile
# --------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Profile:
    """One row per column of the participants file, ranked most useful first.

    Attributes
    ----------
    columns : pandas.DataFrame
        One row per profiled column, in rank order, with:

        - ``column`` -- the name.
        - ``column_class`` -- one of :data:`RANK_ORDER`.
        - ``groupable`` -- can split the cohort: a binary or categorical
          column whose values put at least two people in one group.
        - ``n_filled`` -- people with an agreed value.
        - ``n_disagree`` -- people whose rows carry different values.
        - ``n_missing`` -- people with no value on any row.
        - ``coverage`` -- ``n_filled / n_participants``.
        - ``n_distinct`` -- distinct values across every row of the file.
        - ``n_rows_filled`` -- rows with a value, as information.
        - ``dtype`` -- the column's type, as text.
    left_out : tuple of str
        Structural columns not profiled (:data:`STRUCTURAL_COLUMNS`).
    n_participants, n_rows : int
    settings : ProfileSettings
        The thresholds this profile was made with.
    """

    columns: pd.DataFrame
    left_out: tuple[str, ...]
    n_participants: int
    n_rows: int
    settings: ProfileSettings

    @property
    def groupable(self) -> tuple[str, ...]:
        """Columns that can split the cohort, in rank order."""
        return tuple(self.columns.loc[self.columns["groupable"], "column"])

    @property
    def free_text(self) -> tuple[str, ...]:
        """Columns withheld as free text, in file order."""
        rows = self.columns[self.columns["column_class"] == FREE_TEXT]
        return tuple(rows.sort_values("file_order")["column"])

    def class_of(self, column: str) -> str:
        """The class of one profiled column."""
        match = self.columns.loc[self.columns["column"] == column, "column_class"]
        if match.empty:
            raise KeyError(
                f"'{column}' is not a profiled column"
                + (" (it is a structural column)" if column in self.left_out else "")
                + "."
            )
        return str(match.iloc[0])


def _is_text(series: pd.Series) -> bool:
    return (
        pd.api.types.is_string_dtype(series.dtype)
        or pd.api.types.is_object_dtype(series.dtype)
        or isinstance(series.dtype, pd.CategoricalDtype)
    ) and not pd.api.types.is_bool_dtype(series.dtype)


def _is_numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series.dtype) and not pd.api.types.is_bool_dtype(
        series.dtype
    )


def _max_words(present: pd.Series) -> int:
    if present.empty:
        return 0
    return int(present.astype(str).str.split().str.len().max())


def _is_iso_date_text(present: pd.Series) -> bool:
    """Whether every value is written as an ISO 8601 date.

    Decided by the **shape** of every value, not by whether each one parses.
    This module repairs nothing: a mistyped year is the owner's to correct at
    source. What it must not do is hide the typo by quietly reclassifying the
    whole column as text -- so the column stays a date, and
    :func:`describe_column` counts the values that do not parse as
    ``n_unreadable``, which tells the owner there is something to fix.
    """
    return bool(present.astype(str).str.fullmatch(_ISO_DATE).all())


def _all_whole(present: pd.Series) -> bool:
    values = pd.to_numeric(present, errors="coerce").astype("float64")
    return bool(np.all(np.mod(values, 1) == 0))


def classify(series: pd.Series, settings: ProfileSettings = ProfileSettings()) -> str:
    """The class of one column, from every row of the file.

    Tests run in a fixed order and the first match wins: empty, free text,
    date, constant, identifier, binary, categorical, then continuous (numbers)
    or many-level text. Free text is tested before anything else so that no
    later rule can reclassify prose as something displayable.

    Numbers: a column with any non-whole value is continuous whatever its
    number of distinct values (a measurement); a whole-number column with at
    most ``max_categorical_levels`` values is categorical (a code). On a very
    small cohort a whole-number age may therefore read as categorical, which
    is an honest description of three people.
    """
    present = series.dropna()
    if present.empty:
        return EMPTY
    text = _is_text(series)
    if text and _max_words(present) >= settings.free_text_min_words:
        return FREE_TEXT
    if pd.api.types.is_datetime64_any_dtype(series.dtype) or (
        text and _is_iso_date_text(present)
    ):
        return DATE
    n_distinct = int(present.nunique())
    if n_distinct == 1:
        return CONSTANT
    if text and n_distinct == len(present):
        return IDENTIFIER
    if n_distinct == 2:
        return BINARY
    if _is_numeric(series):
        if not _all_whole(present):
            return CONTINUOUS
        return CATEGORICAL if n_distinct <= settings.max_categorical_levels else CONTINUOUS
    if n_distinct <= settings.max_categorical_levels:
        return CATEGORICAL
    return MANY_LEVEL_TEXT


def profile_participants(
    frame: pd.DataFrame, settings: ProfileSettings = ProfileSettings()
) -> Profile:
    """Profile every non-structural column of a participants file.

    The class is decided from every row of the file (what kind of data the
    column holds); the counts are over people (who has a value). A column is
    **groupable** when it is binary or categorical *and* its agreed values put
    at least two people in the same group -- a column with a different value
    for every person partitions nobody, whatever its class.

    Parameters
    ----------
    frame : pandas.DataFrame
        A participants file as supplied.
    settings : ProfileSettings, optional

    Returns
    -------
    Profile
    """
    reduced = reduce_participants(frame)
    n = reduced.n_participants
    rows = []
    for order, column in enumerate(reduced.values.columns):
        raw = frame[column]
        column_class = classify(raw, settings)
        status = reduced.status[column]
        agreed = reduced.values[column].dropna()
        n_filled = int((status == reduce.AGREED).sum())
        groupable = (
            column_class in GROUPABLE_CLASSES
            and agreed.nunique() >= 2
            and agreed.nunique() < n_filled
        )
        rows.append(
            {
                "column": str(column),
                "column_class": column_class,
                "groupable": bool(groupable),
                "n_filled": n_filled,
                "n_disagree": int((status == reduce.DISAGREED).sum()),
                "n_missing": int((status == reduce.ABSENT).sum()),
                "coverage": n_filled / n if n else 0.0,
                "n_distinct": int(raw.nunique(dropna=True)),
                "n_rows_filled": int(raw.notna().sum()),
                "dtype": str(raw.dtype),
                "file_order": order,
            }
        )
    columns = pd.DataFrame(
        rows,
        columns=[
            "column", "column_class", "groupable", "n_filled", "n_disagree",
            "n_missing", "coverage", "n_distinct", "n_rows_filled", "dtype",
            "file_order",
        ],
    )
    if not columns.empty:
        rank = {c: i for i, c in enumerate(RANK_ORDER)}
        columns = (
            columns.assign(
                _group_first=~columns["groupable"],
                _rank=columns["column_class"].map(rank),
            )
            .sort_values(
                ["_group_first", "_rank", "coverage", "file_order"],
                ascending=[True, True, False, True],
                kind="stable",
            )
            .drop(columns=["_group_first", "_rank"])
            .reset_index(drop=True)
        )
    return Profile(
        columns=columns,
        left_out=reduced.left_out,
        n_participants=n,
        n_rows=reduced.n_rows,
        settings=settings,
    )


# --------------------------------------------------------------------------
# One column, described
# --------------------------------------------------------------------------


#: What a column description counts: each person once, or each visit (each row
#: of the participants file). The words are the ones a figure's axis shows.
COUNT_PEOPLE: str = "people"
COUNT_VISITS: str = "visits"
COUNT_CHOICES: tuple[str, ...] = (COUNT_PEOPLE, COUNT_VISITS)


@dataclasses.dataclass(frozen=True)
class ColumnDescription:
    """Statistics for one column, over people.

    Every count is exact. Which fields are filled depends on the class:

    - **continuous** -- ``statistics`` (``mean``, ``sd``, ``min``, ``q1``,
      ``median``, ``q3``, ``max``) and ``values`` for a histogram. ``sd`` is
      ``None`` below two values: not defined, never 0.
    - **binary / categorical** -- ``levels``: ``level``, ``count``,
      ``percent`` (of all participants), most frequent first.
    - **date** -- ``earliest``, ``latest`` and ``values``.
    - **free text, identifier, many-level text** -- counts only;
      ``values_withheld`` is ``True`` and no value is returned.
    - **empty, constant** -- counts, and for a constant its one value in
      ``levels``.

    ``n_participants == n_filled + n_disagree + n_missing`` always holds.
    Counted over visits (``unit`` is :data:`COUNT_VISITS`), each count is of
    rows rather than people: ``n_participants`` is the rows that name a
    participant, and ``n_disagree`` is 0, since a row holds one value.
    For a date written as text, ``n_unreadable`` counts filled values of the
    right shape that are not a real date (a mistyped year); they are in
    ``n_filled`` and not in ``earliest``/``latest``/``values``.
    """

    column: str
    column_class: str
    n_participants: int
    n_filled: int
    n_disagree: int
    n_missing: int
    n_distinct: int
    statistics: dict[str, float | None] | None = None
    levels: pd.DataFrame | None = None
    earliest: pd.Timestamp | None = None
    latest: pd.Timestamp | None = None
    values: pd.Series | None = None
    values_withheld: bool = False
    n_unreadable: int = 0
    unit: str = COUNT_PEOPLE


def _level_counts(agreed: pd.Series, n: int) -> pd.DataFrame:
    counts = agreed.value_counts(dropna=True, sort=False)
    levels = pd.DataFrame({"level": counts.index.to_list(), "count": counts.to_numpy()})
    levels["count"] = levels["count"].astype("int64")
    levels["percent"] = 100.0 * levels["count"] / n if n else 0.0
    # Most frequent first; ties in a stable order that does not depend on the
    # order rows happen to sit in the file.
    levels["_key"] = levels["level"].astype(str)
    return (
        levels.sort_values(["count", "_key"], ascending=[False, True], kind="stable")
        .drop(columns="_key")
        .reset_index(drop=True)
    )


def describe_column(
    frame: pd.DataFrame,
    column: str,
    settings: ProfileSettings = ProfileSettings(),
    *,
    count: str = COUNT_PEOPLE,
) -> ColumnDescription:
    """Describe one column of a participants file, over people or over visits.

    Parameters
    ----------
    frame : pandas.DataFrame
        A participants file as supplied.
    column : str
        A non-structural column of it.
    settings : ProfileSettings, optional
        Must be the settings the column was profiled with, so its class here
        is the class the picker showed.
    count : str, optional
        :data:`COUNT_PEOPLE` (each person once, by the value their rows agree
        on) or :data:`COUNT_VISITS` (each row once). Over visits a person seen
        three times counts three times, which is the distribution to read for
        a column that changes between visits. The column's class is the same
        either way: it is a property of the column, not of the count.

    Returns
    -------
    ColumnDescription
        Values are never returned for a withheld class; the only way to see a
        free-text column's contents is :func:`participants_head` with
        ``include_free_text=True``.
    """
    if column in STRUCTURAL_COLUMNS:
        raise KeyError(
            f"'{column}' is a structural column (identity, session, time or label), "
            "not a property of a person, so it is not described here."
        )
    if column not in frame.columns:
        raise KeyError(f"The participants file has no column '{column}'.")
    if count not in COUNT_CHOICES:
        raise ValueError(f"count must be one of {COUNT_CHOICES}, got {count!r}")

    column_class = classify(frame[column], settings)
    if count == COUNT_VISITS:
        # The rows that name a participant, as the per-person count reads
        # them, with the same rule for what is missing.
        named = frame[frame[schema.PARTICIPANT_ID_COLUMN].notna()]
        values = _typed(named, [column])[column]
        agreed = values.dropna()
        n = int(len(values))
        n_filled, n_disagree = int(len(agreed)), 0
    else:
        reduced = reduce_participants(frame)
        status = reduced.status[column]
        agreed = reduced.values[column].dropna()
        n = reduced.n_participants
        n_filled = int((status == reduce.AGREED).sum())
        n_disagree = int((status == reduce.DISAGREED).sum())
    base = dict(
        column=column,
        column_class=column_class,
        n_participants=n,
        n_filled=n_filled,
        n_disagree=n_disagree,
        n_missing=n - n_filled - n_disagree,
        n_distinct=int(agreed.nunique()),
        unit=count,
    )

    if column_class in WITHHELD_CLASSES:
        return ColumnDescription(**base, values_withheld=True)
    if column_class in (BINARY, CATEGORICAL, CONSTANT):
        return ColumnDescription(**base, levels=_level_counts(agreed, n))
    if column_class == CONTINUOUS:
        numbers = pd.to_numeric(agreed, errors="coerce").astype("float64")
        stats: dict[str, float | None] = {
            "mean": float(numbers.mean()),
            "sd": float(numbers.std(ddof=1)) if len(numbers) >= 2 else None,
            "min": float(numbers.min()),
            "q1": float(numbers.quantile(0.25)),
            "median": float(numbers.median()),
            "q3": float(numbers.quantile(0.75)),
            "max": float(numbers.max()),
        }
        return ColumnDescription(**base, statistics=stats, values=numbers.rename(column))
    if column_class == DATE:
        dates = (
            agreed
            if pd.api.types.is_datetime64_any_dtype(agreed.dtype)
            else pd.to_datetime(agreed.astype(str), format="ISO8601", errors="coerce")
        )
        n_unreadable = int(dates.isna().sum())
        dates = dates.dropna()
        return ColumnDescription(
            **base,
            n_unreadable=n_unreadable,
            earliest=dates.min() if len(dates) else None,
            latest=dates.max() if len(dates) else None,
            values=dates.rename(column),
        )
    return ColumnDescription(**base)  # EMPTY


# --------------------------------------------------------------------------
# The head of the file
# --------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Head:
    """The first rows of the file as supplied.

    Attributes
    ----------
    rows : pandas.DataFrame
        The first ``n`` rows, every column except the withheld ones.
    withheld : tuple of str
        Free-text columns left out of ``rows``, in file order. Empty when the
        caller opted in. Always shown to the reader: hidden, and said to be
        hidden.
    """

    rows: pd.DataFrame
    withheld: tuple[str, ...]


def participants_head(
    frame: pd.DataFrame,
    n: int,
    settings: ProfileSettings = ProfileSettings(),
    *,
    include_free_text: bool = False,
) -> Head:
    """The first ``n`` rows of the participants file, rows not reduced.

    This answers "what is in my file", so it is the file as supplied -- one
    row per visit where there are visits -- rather than the reduced table.

    Parameters
    ----------
    frame : pandas.DataFrame
    n : int
        How many rows. No default: how much to show is the caller's choice.
    settings : ProfileSettings, optional
    include_free_text : bool, default False
        Opt in to the free-text columns. Withholding them is the default
        because a reader skimming a table does not expect a paragraph of
        someone's history in a cell.
    """
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}.")
    withheld = () if include_free_text else free_text_columns(frame, settings)
    return Head(rows=frame.drop(columns=list(withheld)).head(n), withheld=withheld)


def free_text_columns(frame: pd.DataFrame, settings: ProfileSettings = ProfileSettings()) -> tuple[str, ...]:
    """The columns withheld as free text (:func:`classify`), in file order. **Pure.**

    The one rule for what a table of the file leaves out unless asked: the
    preview (:func:`participants_head`) and the Cohort tab's download
    (``viz.views.cohort_export``) withhold the same columns.
    """
    return tuple(
        str(c)
        for c in frame.columns
        if c not in STRUCTURAL_COLUMNS and classify(frame[c], settings) == FREE_TEXT
    )


# --------------------------------------------------------------------------
# The column dictionary, in words (participants.json)
# --------------------------------------------------------------------------

#: The longest column title a picker shows, in characters; a longer one is cut
#: at a word and ends in an ellipsis. The full description is shown once the
#: column is chosen.
TITLE_MAX_CHARS: int = 80

#: Words a ``Levels`` key matches whatever their case, as the participants
#: file's reader matches them (``tables/participants``).
_TRUTH_WORDS: frozenset[str] = frozenset({"true", "false"})


def level_words(value: t.Any) -> str:
    """A value as text, as a reader would write it: ``1.0`` -> ``"1"``, a date without its midnight."""
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return ""
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    if isinstance(value, pd.Timestamp) and value == value.normalize():
        return f"{value:%Y-%m-%d}"
    return str(value)


@dataclasses.dataclass(frozen=True)
class ColumnWords:
    """What the dataset's dictionary (``participants.json``) says about one column.

    A column with no entry has words that say nothing: its name stands alone,
    and its values are written as the file writes them.

    Attributes
    ----------
    column : str
    title : str or None
        A short name: the entry's ``LongName``, else the first sentence of its
        ``Description``, cut to :data:`TITLE_MAX_CHARS`.
    description : str or None
        The whole ``Description``, when it says more than ``title``.
    units : str or None
    levels : tuple of (str, str)
        Each ``Levels`` key and what it means, in the dictionary's order.
    """

    column: str
    title: str | None = None
    description: str | None = None
    units: str | None = None
    levels: tuple[tuple[str, str], ...] = ()

    @property
    def label(self) -> str:
        """The column's name, and its title where the dictionary gives one."""
        return self.column if not self.title else f"{self.column}: {self.title}"

    def _level(self, value: t.Any) -> int | None:
        """The position of ``value``'s ``Levels`` key, or ``None`` when ``Levels`` does not list it."""
        written = level_words(value)
        keys = [key for key, _ in self.levels]
        if written in keys:
            return keys.index(written)
        # true and false match whatever their case, and a word two keys could take matches neither.
        loose = [i for i, key in enumerate(keys)
                 if written.lower() in _TRUTH_WORDS and key.lower() == written.lower()]
        return loose[0] if len(loose) == 1 else None

    def value(self, value: t.Any) -> str:
        """A value in words: what ``Levels`` says it means, else as :func:`level_words` writes it."""
        i = self._level(value)
        return self.levels[i][1] if i is not None else level_words(value)

    def ordered(self, values: t.Iterable[t.Any]) -> list:
        """``values`` in the dictionary's ``Levels`` order; values it does not list keep their order, after."""
        def rank(item: tuple[int, t.Any]) -> tuple[int, int]:
            i = self._level(item[1])
            return (0, i) if i is not None else (1, item[0])
        return [v for _, v in sorted(enumerate(values), key=rank)]


def _first_sentence(text: str) -> str:
    """The text up to its first full stop followed by a space, without that stop."""
    head = re.split(r"(?<=[.!?])\s", text.strip(), maxsplit=1)[0]
    return head[:-1] if head.endswith(".") else head


def _shortened(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    cut = text[: limit - 1].rsplit(" ", 1)[0].rstrip(",;:")
    return f"{cut}…"


def short_title(text: str) -> str:
    """A description's title: its first sentence, cut at a word to :data:`TITLE_MAX_CHARS`."""
    return _shortened(_first_sentence(text), TITLE_MAX_CHARS)


def dictionary_words(dictionary: t.Mapping[str, t.Any] | None) -> dict[str, ColumnWords]:
    """The words a page writes for each column the dictionary describes. **Pure.**

    An entry the participants file's reader cannot read
    (``tables/participants.entry_problems``) gives no words: the column is
    written as the file writes it, and the problem is the dictionary check's to
    report (``python -m riseup.run.check_tables``), never this page's to guess
    around.

    Parameters
    ----------
    dictionary : mapping or None
        ``tables/participants.read_dictionary``'s output.

    Returns
    -------
    dict
        ``column -> ColumnWords``, for the columns with an entry that says
        something.
    """
    out: dict[str, ColumnWords] = {}
    for column, entry in (dictionary or {}).items():
        if participants_table.entry_problems(str(column), entry):
            continue
        description = (entry.get("Description") or "").strip() or None
        long_name = (entry.get("LongName") or "").strip() or None
        title = (_shortened(long_name, TITLE_MAX_CHARS) if long_name
                 else None if description is None else short_title(description)) or None
        levels = tuple(
            (str(k), participants_table.level_description(v))
            for k, v in (entry.get("Levels") or {}).items()
        )
        words = ColumnWords(
            column=str(column),
            title=title,
            description=description if description and description.rstrip(".") != title else None,
            units=(entry.get("Units") or "").strip() or None,
            levels=levels,
        )
        if words != ColumnWords(column=str(column)):
            out[str(column)] = words
    return out


def words_for(words: t.Mapping[str, ColumnWords] | None, column: str) -> ColumnWords:
    """One column's words, or words that say nothing when the dictionary has none for it."""
    return (words or {}).get(column) or ColumnWords(column=column)


# --------------------------------------------------------------------------
# Filtering people by a column
# --------------------------------------------------------------------------
#
# A condition on a column that agrees across a person's rows keeps or drops
# the person. A column that varies is a fact about a visit: a person matches
# when at least one of their rows does, and several such conditions must hold
# on the same row. Which kind a column is, is decided once per column across
# the cohort -- so the page can say it -- with a recorded threshold for "a
# handful of people disagree", below which the column is still about the
# person and the conflicting people are the user's to include or exclude.


@dataclasses.dataclass(frozen=True)
class FilterSettings:
    """The display threshold a filter was built with.

    Attributes
    ----------
    handful_people : int
        A column whose rows disagree for at most this many people is still a
        fact *about the person*, and those people are shown as conflicting
        rather than decided silently; past it the column *changes between
        visits*. 5: a column that should be constant, such as ``sex``, with a
        few data-entry conflicts stays about the person, while ``age``, which
        changes between visits for many people, is about the visit.
    """

    handful_people: int = 5


KIND_VALUES = "values"
KIND_RANGE = "range"
KIND_DATES = "dates"
LEVEL_PERSON = "person"
LEVEL_VISIT = "visit"

#: What each level is called on the page.
LEVEL_WORDS: dict[str, str] = {
    LEVEL_PERSON: "about the person",
    LEVEL_VISIT: "changes between visits",
}

#: What a condition does with people whose rows disagree on its column.
CONFLICTS_INCLUDE = "include"
CONFLICTS_EXCLUDE = "exclude"
CONFLICTS_ONLY = "only"
CONFLICT_CHOICES: tuple[str, ...] = (CONFLICTS_INCLUDE, CONFLICTS_EXCLUDE, CONFLICTS_ONLY)

_KIND_OF_CLASS = {BINARY: KIND_VALUES, CATEGORICAL: KIND_VALUES, CONTINUOUS: KIND_RANGE,
                  DATE: KIND_DATES}


@dataclasses.dataclass(frozen=True)
class FilterColumn:
    """A column a filter may use, and how.

    Attributes
    ----------
    column : str
    kind : str
        :data:`KIND_VALUES` (pick values), :data:`KIND_RANGE` (a numeric
        range) or :data:`KIND_DATES` (a date range).
    level : str
        :data:`LEVEL_PERSON` or :data:`LEVEL_VISIT`.
    n_conflicting : int
        People whose rows disagree on this column.
    options : tuple
        The values to pick from (:data:`KIND_VALUES`), or ``(low, high)``.
    column_class : str
    """

    column: str
    kind: str
    level: str
    n_conflicting: int
    options: tuple
    column_class: str


def filter_column_words(spec: FilterColumn, words: t.Mapping[str, ColumnWords] | None = None) -> str:
    """How the column picker names a column: its name and title, whether it is about the person, its class."""
    return (f"{words_for(words, spec.column).label} · {LEVEL_WORDS[spec.level]} · "
            f"{CLASS_LABELS[spec.column_class].lower()}")


def _as_dates(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce")


def filter_columns(
    frame: pd.DataFrame, settings: FilterSettings = FilterSettings()
) -> tuple[FilterColumn, ...]:
    """The columns a filter may use, most useful first (the profile's order).

    Only the profiler's displayable classes are offered: two values, a few
    values, a measurement, a date. Empty, same-for-everyone, per-person and
    free-text columns never are -- decided from the values, never a list.
    """
    profile = profile_participants(frame)
    out = []
    for row in profile.columns.itertuples():
        kind = _KIND_OF_CLASS.get(row.column_class)
        if kind is None:
            continue
        raw = frame[row.column]
        present = raw.dropna()
        if present.empty:
            continue
        if kind == KIND_VALUES:
            options = tuple(sorted(present.unique().tolist(), key=lambda v: (str(type(v)), v)))
        elif kind == KIND_DATES:
            dates = _as_dates(present).dropna()
            if dates.empty:
                continue
            options = (dates.min(), dates.max())
        else:
            numbers = pd.to_numeric(present, errors="coerce").dropna()
            options = (float(numbers.min()), float(numbers.max()))
        level = LEVEL_PERSON if row.n_disagree <= settings.handful_people else LEVEL_VISIT
        out.append(FilterColumn(str(row.column), kind, level, int(row.n_disagree), options,
                                str(row.column_class)))
    return tuple(out)


@dataclasses.dataclass(frozen=True)
class Condition:
    """One condition on one column.

    ``values`` for :data:`KIND_VALUES`; ``low``/``high`` (inclusive) for a
    range or dates; ``conflicts`` for a person-level column with people whose
    rows disagree.
    """

    column: str
    values: tuple = ()
    low: t.Any = None
    high: t.Any = None
    conflicts: str = CONFLICTS_EXCLUDE


@dataclasses.dataclass(frozen=True)
class Match:
    """Who a filter keeps.

    Attributes
    ----------
    people : tuple of str
        Matching participants, sorted.
    sessions : dict
        ``participant_id -> session_ids`` of the rows that matched the
        visit-level conditions, where the file carries ``session_id``. Empty
        when no visit-level condition was given.
    n_people : int
        People in the participants file.
    active : bool
        Whether any condition was given.
    """

    people: tuple[str, ...]
    sessions: dict[str, tuple[str, ...]]
    n_people: int
    active: bool


def _row_mask(series: pd.Series, spec: FilterColumn, cond: Condition) -> pd.Series:
    if spec.kind == KIND_VALUES:
        return series.isin(list(cond.values)) & series.notna()
    values = _as_dates(series) if spec.kind == KIND_DATES else pd.to_numeric(series, errors="coerce")
    mask = values.notna()
    if cond.low is not None:
        mask &= values >= (pd.Timestamp(cond.low) if spec.kind == KIND_DATES else cond.low)
    if cond.high is not None:
        mask &= values <= (pd.Timestamp(cond.high) if spec.kind == KIND_DATES else cond.high)
    return mask.fillna(False).astype(bool)


def label_states(frame: pd.DataFrame) -> tuple[str, ...]:
    """The label states the file uses, for a "has a period labelled" condition."""
    column = schema.LABEL_STATE_COLUMN
    if column not in frame.columns:
        return ()
    return tuple(sorted(frame[column].dropna().astype(str).unique()))


def apply_filter(
    frame: pd.DataFrame,
    conditions: t.Sequence[Condition],
    *,
    label_state: str | None = None,
    labelled: t.Sequence[t.Collection[str]] = (),
    settings: FilterSettings = FilterSettings(),
) -> Match:
    """The people a set of conditions keeps.

    Parameters
    ----------
    frame : pandas.DataFrame
        The participants file as supplied.
    conditions : sequence of Condition
        On columns :func:`filter_columns` offers.
    label_state : str, optional
        Keep only people with at least one period labelled this state.
    labelled : sequence of collections of str, optional
        One per label-file condition: the people it keeps
        (``viz.views.cohort_labels.people_with``). A person must be in every one.
    settings : FilterSettings, optional

    Raises
    ------
    ValueError
        A condition on a column the filter does not offer.
    """
    ids = frame[schema.PARTICIPANT_ID_COLUMN].astype(str)
    everyone = pd.Index(sorted(ids.unique()))
    offered = {c.column: c for c in filter_columns(frame, settings)}
    keep = pd.Series(True, index=everyone)
    row_ok = pd.Series(True, index=frame.index)
    visit_given = False
    reduced = reduce_participants(frame) if conditions else None
    for cond in conditions:
        spec = offered.get(cond.column)
        if spec is None:
            raise ValueError(f"'{cond.column}' is not a column the filter can use.")
        if spec.level == LEVEL_VISIT:
            row_ok &= _row_mask(frame[cond.column], spec, cond)
            visit_given = True
            continue
        status = reduced.status[cond.column].reindex(everyone)
        agreed = reduced.values[cond.column].reindex(everyone)
        matches = pd.Series(False, index=everyone)
        is_agreed = status == reduce.AGREED
        matches[is_agreed] = _row_mask(agreed[is_agreed], spec, cond).to_numpy()
        conflicting = status == reduce.DISAGREED
        if cond.conflicts == CONFLICTS_INCLUDE:
            matches |= conflicting
        elif cond.conflicts == CONFLICTS_ONLY:
            matches = conflicting
        keep &= matches
    sessions: dict[str, tuple[str, ...]] = {}
    if visit_given:
        hit = frame[row_ok.to_numpy()]
        keep &= pd.Series(everyone.isin(hit[schema.PARTICIPANT_ID_COLUMN].astype(str)),
                          index=everyone)
        if schema.SESSION_COLUMN in frame.columns:
            for pid, rows in hit.groupby(hit[schema.PARTICIPANT_ID_COLUMN].astype(str)):
                named = tuple(str(s) for s in rows[schema.SESSION_COLUMN].dropna().unique())
                if named:
                    sessions[pid] = named
    if label_state is not None and schema.LABEL_STATE_COLUMN in frame.columns:
        with_state = frame[frame[schema.LABEL_STATE_COLUMN].astype("string") == label_state]
        keep &= pd.Series(everyone.isin(with_state[schema.PARTICIPANT_ID_COLUMN].astype(str)),
                          index=everyone)
    for kept in labelled:
        keep &= pd.Series(everyone.isin({str(p) for p in kept}), index=everyone)
    people = tuple(str(p) for p in everyone[keep.to_numpy()])
    return Match(
        people=people,
        sessions={p: s for p, s in sessions.items() if p in set(people)},
        n_people=int(len(everyone)),
        active=bool(conditions) or label_state is not None or bool(labelled),
    )


__all__ = [
    "BINARY",
    "CATEGORICAL",
    "CLASS_LABELS",
    "CONSTANT",
    "CONTINUOUS",
    "ColumnWords",
    "COUNT_CHOICES",
    "COUNT_PEOPLE",
    "COUNT_VISITS",
    "ColumnDescription",
    "DATE",
    "EMPTY",
    "FREE_TEXT",
    "GROUPABLE_CLASSES",
    "Head",
    "IDENTIFIER",
    "MANY_LEVEL_TEXT",
    "Profile",
    "ProfileSettings",
    "RANK_ORDER",
    "Reduced",
    "STRUCTURAL_COLUMNS",
    "WITHHELD_CLASSES",
    "CONFLICTS_EXCLUDE",
    "CONFLICTS_INCLUDE",
    "CONFLICTS_ONLY",
    "CONFLICT_CHOICES",
    "Condition",
    "FilterColumn",
    "FilterSettings",
    "KIND_DATES",
    "KIND_RANGE",
    "KIND_VALUES",
    "LEVEL_PERSON",
    "LEVEL_VISIT",
    "LEVEL_WORDS",
    "Match",
    "TITLE_MAX_CHARS",
    "apply_filter",
    "classify",
    "dictionary_words",
    "filter_column_words",
    "filter_columns",
    "free_text_columns",
    "label_states",
    "describe_column",
    "level_words",
    "participants_head",
    "profile_participants",
    "reduce_participants",
    "short_title",
    "words_for",
]
