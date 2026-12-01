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
own shape, and value 1 on event and count rows. Cleaning (bounds, units) is the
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
    """Read the root's covariates table and its dictionary, priced first.

    Nothing is renamed, dropped or re-valued. As ``participants.read_participants``
    does, a type the format could not carry is restored and nothing else: for
    ``csv``/``tsv`` the ``date`` column is parsed, and a text column that came
    back as ``object`` becomes ``string``. A malformed file is left for
    :func:`check_covariates` to report.

    Parameters
    ----------
    root : Path or str
        Dataset root, or a bucket URI (with ``filesystem``).
    filesystem : pyarrow.fs.FileSystem, optional
        Required for a ``gs://`` root.
    names : sequence of str, optional
        Read only the rows of these names (``None``, the default: every name).
        Pushed down to the parquet reader as a filter on ``name``; a ``csv`` or
        ``tsv`` file is read whole and filtered after. The dictionary is always
        returned whole. The price stays the whole file's
        (:func:`covariates_bytes`), an upper bound.
    byte_budget : int, optional
        Bytes above which the read is refused; ``None`` is
        ``io.budget.BYTE_BUDGET_WARN``, read at call time.
    force_full_read : bool, optional
        Read whatever the size.

    Returns
    -------
    (pandas.DataFrame, dict)
        The table as read, and the dictionary as parsed. Neither is gated: call
        :func:`assert_covariates` on the pair.

    Raises
    ------
    FileNotFoundError
        When the root holds no covariates table, or the table without its
        dictionary.
    ValueError
        When the read is over the byte budget, the dictionary is not a JSON
        object, or several table formats are present.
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
        # supplied table is read in each format, local or remote.
        frame = participants_table._read_file(path, fmt, filesystem)
        if wanted is not None and "name" in frame.columns:
            frame = frame.loc[frame["name"].isin(wanted).to_numpy(dtype=bool)].reset_index(drop=True)
    if fmt != "parquet" and "date" in frame.columns:
        try:
            frame["date"] = pd.to_datetime(frame["date"]).astype(schema.COVARIATES_DTYPES["date"])
        except (ValueError, TypeError):
            pass  # left as read: the gate reports it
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
            issues.append(f"{where}: must be a mapping with keys {list(DICTIONARY_KEYS)}")
            continue
        if set(entry) != set(DICTIONARY_KEYS):
            issues.append(f"{where}: keys must be exactly {list(DICTIONARY_KEYS)}, "
                          f"got {sorted(entry)}")
            continue
        if entry["kind"] not in KINDS:
            issues.append(f"{where}: kind must be one of {list(KINDS)}, got {entry['kind']!r}")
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
    return [f"{_TABLE}: 'value' holds {sorted(set(text[token].astype(str)))} on {int(token.sum())} row(s) of "
            f"{people} participant(s): {participants_table.MISSING_RULE}. A covariate's value is a finite number, "
            "so a fact with no value has no row: delete those rows"]


def check_covariates(table: pd.DataFrame, dictionary: Mapping) -> list[str]:
    """Check a covariates table and its dictionary. **Pure.**

    Parameters
    ----------
    table : pandas.DataFrame
        As :func:`read_covariates` returns it.
    dictionary : Mapping
        ``{name: {"kind", "unit", "derived_from", "description"}}``.

    Returns
    -------
    list of str
        Every problem found; empty when the pair conforms. Messages give counts
        and covariate names, never a participant id.
    """
    issues = _check_dictionary(dictionary)
    missing = [c for c in schema.COVARIATES_COLUMNS if c not in table.columns]
    if missing:
        return issues + [f"{_TABLE}: missing required column(s) {missing}. Required: "
                         f"{schema.COVARIATES_COLUMNS}."]
    issues += _token_values(table)
    try:
        schema._assert_columns_and_dtypes(
            table, schema.COVARIATES_COLUMNS, schema.COVARIATES_DTYPES, _TABLE
        )
    except schema.SchemaError as exc:
        # Every later check assumes the declared types.
        return issues + [str(exc)]

    for check in (
        lambda: schema._assert_identifier(table, "participant_id", _TABLE, required=True),
        lambda: schema._assert_populated(table, "name", _TABLE),
        lambda: schema._assert_unique_key(table, KEY, _TABLE),
    ):
        try:
            check()
        except schema.SchemaError as exc:
            issues.append(str(exc))

    dates = table["date"]
    if dates.isna().any():
        issues.append(f"{_TABLE}: 'date' must be populated, found {int(dates.isna().sum())} null(s)")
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
                          f"{shown}{' ...' if len(unknown) > len(shown) else ''}")
        one_valued = [n for n, e in dictionary.items()
                      if isinstance(e, Mapping) and e.get("kind") in (_EVENT, _COUNT)]
        rows = table["name"].isin(one_valued).fillna(False).to_numpy(dtype=bool)
        not_one = rows & np.isfinite(values) & (values != 1.0)
        if not_one.any():
            bad = sorted(table.loc[not_one, "name"].unique())
            issues.append(f"{_TABLE}: an event or count row has value 1.0; "
                          f"{int(not_one.sum())} row(s) of {bad} do not")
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
        raise CovariateSetError(f"not in {DICTIONARY_FILENAME}: {unknown}")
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
        problems.append(f"not in {DICTIONARY_FILENAME}: {unknown}")
    stray = [n for n in exempt if n not in names]
    if stray:
        problems.append(f"exempt names the set does not read: {stray}")
    if exempt:
        riders = [n for n in names if n not in exempt]
        if riders:
            problems.append(f"a set declaring an exemption holds only exempt names; "
                            f"not exempt: {riders}")
    known = [n for n in names if n in dictionary]
    for name, families in set_conflicts(dictionary, known, defined_by).items():
        if name not in exempt:
            problems.append(f"{name!r} is derived from {families}, which decide who is a case or a "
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
        raise CovariateSetError(f"not in {DICTIONARY_FILENAME}: {unknown}")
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
