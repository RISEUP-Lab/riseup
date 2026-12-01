"""The sessions table: which participants row describes each of a store's sessions.

``wearables/sessions.parquet`` (``schema.SESSIONS_COLUMNS``)
is an **optional** canonical table. A store
holds it when its sessions are not the participants file's own -- a pathway
that cuts its sessions from the data (deployments) while the study keys its
participants file by visit -- and it records, per store session, the key of the
participants row describing it. A store without one is read the other way: the
participants file's ``session_id`` *is* the store's session.

Why a table, not a lookup
-------------------------
The mapping is a fact about the store's sessions, so it is recorded as data
with a contract and a gate (provenance travels on the row).
Generic code then reads data, never a pathway's name, and a user who
brings a store and a visit-keyed participants file can supply the table. The
judgement that made it (for a pathway cutting deployments, which visit is
nearest, within what tolerance) stays with the pathway that wrote it, in its
own record.

Three checks, two places
------------------------
- **On its own** (``schema.assert_canonical_sessions``, run by the store's
  writer): the columns, identifiers, one row per ``(participant_id,
  session_id)``.
- **Against the store** (:func:`check_against_store`): every session of the
  coverage table is listed, and every row names a session the coverage table
  holds; **against the participants file** (:func:`check_against_participants`):
  each row's ``participants_*`` pair names exactly one participants row.
  :func:`check_sessions` is both. They take a table that passed its gate (as
  :func:`read_sessions` returns it) and never restate it.
  ``riseup.run.check_tables`` reports them, and the label command refuses on them.

The store's sessions, one reader
--------------------------------
Which sessions a store holds is read in one place, :func:`read_store_sessions`:
every resolution's coverage table, priced, and only from a store whose every
coverage table is complete (a partial, stale or absent one refuses, naming the
command that finishes it). The label command, ``riseup.run.check_tables`` (which
reports the refusal as "not checked" and goes on) and the EmbracePlus runner's
``--backfill-sessions`` read them through it.

Who reads it: the label command (``riseup.run.labels``) and ``check_tables``.
Tasks and models never do -- a label file already names the store's sessions.
"""

from __future__ import annotations

import hashlib

import pandas as pd

from riseup.preprocessing import schema
from riseup.preprocessing.io import budget, canonical, paths

__all__ = [
    "PARTICIPANTS_KEY_COLUMNS",
    "SESSIONS_TABLE",
    "CoverageNotComplete",
    "check_against_participants",
    "check_against_store",
    "check_sessions",
    "fingerprint",
    "participants_keys",
    "place_rows",
    "read_sessions",
    "read_store_sessions",
    "sessions_state",
    "store_sessions",
]

#: The table's name in the store (``canonical.OPTIONAL_TABLES``).
SESSIONS_TABLE: str = "sessions"

#: The sessions table's columns naming a participants row, beside ``participant_id``.
PARTICIPANTS_KEY_COLUMNS: tuple[str, str] = ("participants_session_id", "participants_timestamp")

#: The participants file's columns each of :data:`PARTICIPANTS_KEY_COLUMNS` reads.
_SOURCE_OF: dict[str, str] = {"participants_session_id": schema.SESSION_COLUMN,
                              "participants_timestamp": "timestamp"}


def sessions_state(root: paths.StorePath, *, filesystem=None) -> str:
    """The sessions table's state on disk (``canonical.canonical_table_state``): ``absent`` is legitimate."""
    return canonical.canonical_table_state(root, SESSIONS_TABLE, filesystem=filesystem)


def read_sessions(
    root: paths.StorePath,
    *,
    filesystem=None,
    byte_budget: int | None = None,
    force_full_read: bool = False,
) -> pd.DataFrame | None:
    """The store's sessions table, or ``None`` when the store holds none.

    Priced first, as every read of a store is, and gated
    (``schema.assert_canonical_sessions``).

    Raises
    ------
    ValueError
        A table that is partial or stale (a build that has not finished: what
        it would return is not this build's), or a read over the byte budget.
    schema.SchemaError
        A table failing its gate.
    """
    state = sessions_state(root, filesystem=filesystem)
    if state == canonical.STATE_ABSENT:
        return None
    if state != canonical.STATE_COMPLETE:
        raise ValueError(f"the store's sessions table is {state}: a build has not finished writing it, so what "
                         "it holds is not this build's. Finish the build before reading it")
    message = budget.refusal(
        budget.table_bytes(root, table=SESSIONS_TABLE, filesystem=filesystem), force=force_full_read,
        budget=byte_budget, root=root, hint="the sessions table is read whole, once")
    if message is not None:
        raise budget.OverBudget(message)
    frame = canonical.read_canonical_tables(
        root, tables=[SESSIONS_TABLE], require_complete=True, filesystem=filesystem, progress=False)[SESSIONS_TABLE]
    schema.assert_canonical_sessions(frame)
    return frame


def fingerprint(sessions: pd.DataFrame) -> str:
    """A content hash of a sessions table: ``"sha256:<16 hex>"``, independent of row order. **Pure.**

    What a label file built through the table records of it
    (``outcomes.labels.label_rows_from_columns``), so the catalogue says
    which mapping placed its rows.
    """
    frame = sessions[schema.SESSIONS_COLUMNS].astype("string").fillna("")
    frame = frame.sort_values(schema.SESSIONS_COLUMNS, kind="stable")
    return "sha256:" + hashlib.sha256(frame.to_csv(index=False, lineterminator="\n").encode("utf-8")).hexdigest()[:16]


class CoverageNotComplete(ValueError):
    """The store's sessions cannot be read: some coverage table is not complete (:func:`read_store_sessions`)."""


def read_store_sessions(
    root: paths.StorePath,
    *,
    filesystem=None,
    byte_budget: int | None = None,
    force_full_read: bool = False,
    epoch_lengths: list[int] | None = None,
) -> pd.DataFrame:
    """The sessions the store holds, read from every coverage table: the one reader of them.

    ``participant_id`` and ``session_id``, distinct (:func:`store_sessions`),
    over every resolution the store holds an ``epochs`` table at. **Only from
    a store whose every coverage table is complete**: one that is partial,
    stale or absent at any resolution refuses, naming the table, its state and
    the command that finishes it (the coverage runner beside finished epochs,
    the unfinished build otherwise), since sessions read from part of a store (or
    from the build a rebuild is replacing) are not the store's, and a label file
    or a sessions table placed on them would describe sessions it does not hold.
    Each coverage table is priced first and refused over the byte budget, as
    every read of a store is.

    Read by the label command (``riseup.run.labels``), ``riseup.run.check_tables``
    and the EmbracePlus runner's ``--backfill-sessions``.

    Parameters
    ----------
    root : Path or str
        The dataset root, local or ``gs://`` (with ``filesystem``).
    filesystem : pyarrow.fs.FileSystem, optional
    byte_budget : int, optional
        The read's budget in bytes (``io/budget``); ``None`` is the default budget.
    force_full_read : bool
        Read over the budget.
    epoch_lengths : list of int, optional
        The store's resolutions, ``canonical.available_epoch_lengths(root)``,
        when the caller has already listed them, so the store is listed once;
        ``None`` lists them here. Always every resolution, never a choice.

    Returns
    -------
    pandas.DataFrame

    Raises
    ------
    CoverageNotComplete
        The store holds no ``epochs`` table, or a coverage table that is not
        complete (a ``ValueError``).
    ValueError
        A coverage table over the byte budget.
    """
    lengths = (canonical.available_epoch_lengths(root, filesystem=filesystem) if epoch_lengths is None
               else list(epoch_lengths))
    if not lengths:
        raise CoverageNotComplete("the store holds no epochs table, so no coverage table to read its sessions from")
    unfinished = []
    for length in lengths:
        state = canonical.canonical_table_state(root, "coverage", epoch_length_s=length, filesystem=filesystem)
        if state == canonical.STATE_COMPLETE:
            continue
        epochs_complete = canonical.canonical_table_state(
            root, "epochs", epoch_length_s=length, filesystem=filesystem) == canonical.STATE_COMPLETE
        # The coverage runner derives a missing coverage table, and marks it only beside finished epochs.
        if state in (canonical.STATE_ABSENT, canonical.STATE_PARTIAL) and epochs_complete:
            remedy = "derive it from the epochs: " + canonical.derive_coverage_command(root)
        else:
            remedy = ("a build has not finished writing the store: re-run the command that built it without "
                      "--overwrite to resume it (wearables/_BUILD.json records which)")
        unfinished.append(f"the coverage table at {length} s is {state} ({remedy})")
    if unfinished:
        raise CoverageNotComplete(
            "the store's sessions are read from its coverage tables, every one complete, and "
            + "; ".join(unfinished))
    frames = []
    for length in lengths:
        message = budget.refusal(
            budget.table_bytes(root, table="coverage", filesystem=filesystem, epoch_length_s=length),
            force=force_full_read, budget=byte_budget, root=root,
            hint="the coverage table is read once, for the store's sessions")
        if message is not None:
            raise budget.OverBudget(message)
        frames.append(canonical.read_canonical_tables(
            root, tables=["coverage"], epoch_length_s=length, columns=[schema.SESSION_COLUMN],
            require_complete=True, filesystem=filesystem, progress=False)["coverage"])
    return store_sessions(pd.concat(frames, ignore_index=True))


def store_sessions(coverage: pd.DataFrame) -> pd.DataFrame:
    """The store's sessions, ``participant_id`` and ``session_id``, distinct, from coverage tables. **Pure.**

    A row with no ``session_id`` (a store that records no sessions) names no
    session and is left out.
    """
    keys = coverage[[schema.PARTICIPANT_ID_COLUMN, schema.SESSION_COLUMN]].astype(schema.ID_DTYPE)
    keys = keys.loc[keys[schema.SESSION_COLUMN].notna().to_numpy(dtype=bool)]
    return keys.drop_duplicates().sort_values(schema.SESSIONS_KEY).reset_index(drop=True)


def participants_keys(participants: pd.DataFrame) -> pd.DataFrame:
    """Each participants row's key as a sessions table names it. **Pure.**

    ``participant_id``, ``participants_session_id`` (the file's ``session_id``,
    or empty when it has none) and ``participants_timestamp`` (its
    ``timestamp``, or empty), aligned to the file's rows.
    """
    out = pd.DataFrame({schema.PARTICIPANT_ID_COLUMN: participants[schema.PARTICIPANT_ID_COLUMN]
                        .astype(schema.ID_DTYPE).to_numpy()})
    for column, source in _SOURCE_OF.items():
        dtype = schema.SESSIONS_DTYPES[column]
        if source in participants.columns:
            values = participants[source]
            out[column] = (pd.to_datetime(values).astype(dtype) if dtype.startswith("datetime")
                           else values.astype(dtype)).to_numpy()
        else:
            out[column] = pd.Series([pd.NA] * len(participants), dtype=dtype).to_numpy()
    return out.astype({c: schema.SESSIONS_DTYPES[c] for c in out.columns})


def _comparable(frame: pd.DataFrame) -> pd.DataFrame:
    """A participants key as plain values that compare equal when empty (a file without the column).

    ``participant_id``, ``participants_session_id`` (text, a marker when empty)
    and ``participants_timestamp`` (nanoseconds, ``NaT`` as one integer).
    """
    key = [schema.PARTICIPANT_ID_COLUMN, *PARTICIPANTS_KEY_COLUMNS]
    frame = frame[key].astype({c: schema.SESSIONS_DTYPES[c] for c in key}).reset_index(drop=True)
    return pd.DataFrame({
        schema.PARTICIPANT_ID_COLUMN: frame[schema.PARTICIPANT_ID_COLUMN].astype(str).to_numpy(),
        "participants_session_id": frame["participants_session_id"].astype("string").fillna("\x00none")
        .astype(str).to_numpy(),
        "participants_timestamp": frame["participants_timestamp"].to_numpy().view("int64"),
    })


def place_rows(sessions: pd.DataFrame, participants: pd.DataFrame) -> pd.DataFrame:
    """The store sessions each participants row describes, by the sessions table. **Pure.**

    The one definition of the mapping read in that direction (the label
    command's): a row of ``participants`` describes every store session whose
    ``participants_*`` pair is its key.

    Returns
    -------
    pandas.DataFrame
        ``row`` (the participants row's position), ``participant_id`` and
        ``session_id`` (the store's), one line per (row, session); a row
        describing no session has no line.
    """
    key = list(_comparable(sessions).columns)
    left = _comparable(participants_keys(participants)).assign(row=range(len(participants)))
    right = _comparable(sessions).assign(**{schema.SESSION_COLUMN: sessions[schema.SESSION_COLUMN]
                                             .astype(schema.ID_DTYPE).to_numpy()})
    joined = left.merge(right, on=key, how="inner").sort_values(["row", schema.SESSION_COLUMN], kind="stable")
    return pd.DataFrame({"row": joined["row"].to_numpy(),
                         schema.PARTICIPANT_ID_COLUMN: joined[schema.PARTICIPANT_ID_COLUMN].astype(schema.ID_DTYPE)
                         .to_numpy(),
                         schema.SESSION_COLUMN: joined[schema.SESSION_COLUMN].to_numpy()}).reset_index(drop=True)


def _matches(sessions: pd.DataFrame, participants: pd.DataFrame) -> pd.Series:
    """How many participants rows each sessions row names, aligned to ``sessions``."""
    key = [schema.PARTICIPANT_ID_COLUMN, *PARTICIPANTS_KEY_COLUMNS]
    counts = _comparable(participants_keys(participants)).value_counts().rename("_n").reset_index()
    left = _comparable(sessions).assign(_row=range(len(sessions)))
    joined = left.merge(counts, on=key, how="left").sort_values("_row")
    return pd.Series(joined["_n"].fillna(0).astype(int).to_numpy(), index=sessions.index)


def check_against_store(sessions: pd.DataFrame, *, coverage: pd.DataFrame) -> list[str]:
    """Whether a sessions table maps the store's sessions, all of them and only them. **Pure.**

    Parameters
    ----------
    sessions : pandas.DataFrame
        The sessions table, passing ``schema.assert_canonical_sessions``.
    coverage : pandas.DataFrame
        The store's coverage table(s): ``participant_id`` and ``session_id``
        are read (every resolution's, concatenated, is the store's sessions).

    Returns
    -------
    list of str
        Counts only, never an identifier; empty when it does.
    """
    problems: list[str] = []
    held = store_sessions(coverage)
    listed = sessions[schema.SESSIONS_KEY].astype(schema.ID_DTYPE)
    pid = schema.PARTICIPANT_ID_COLUMN

    def missing_from(frame: pd.DataFrame, other: pd.DataFrame) -> pd.DataFrame:
        merged = frame.merge(other.drop_duplicates(), on=schema.SESSIONS_KEY, how="left", indicator=True)
        return merged.loc[(merged["_merge"] == "left_only").to_numpy(dtype=bool), schema.SESSIONS_KEY]

    unlisted = missing_from(held, listed)
    if len(unlisted):
        problems.append(
            f"the sessions table does not list {len(unlisted)} session(s) of the coverage table, of "
            f"{int(unlisted[pid].nunique()):,} participant(s): it maps every "
            "session the store holds to its participants row")
    stray = missing_from(listed, held)
    if len(stray):
        problems.append(
            f"the sessions table lists {len(stray)} session(s) the coverage table does not hold, of "
            f"{int(stray[pid].nunique()):,} participant(s): it maps the store's "
            "sessions and no other")
    return problems


def check_against_participants(sessions: pd.DataFrame, *, participants: pd.DataFrame) -> list[str]:
    """Whether each row of a sessions table names exactly one participants row. **Pure.**

    Matched on ``participant_id`` and, where the file has them, ``session_id``
    and ``timestamp``; an empty ``participants_*`` value where it has not.

    Parameters
    ----------
    sessions : pandas.DataFrame
        The sessions table, passing ``schema.assert_canonical_sessions``.
    participants : pandas.DataFrame
        The participants file, as ``tables/participants.read_participants`` returns it.

    Returns
    -------
    list of str
        Counts only; empty when every row names one row.
    """
    if sessions.empty:
        return []
    pid = schema.PARTICIPANT_ID_COLUMN
    problems: list[str] = []
    n = _matches(sessions, participants)
    for wrong, what in ((n == 0, "name no participants row"), (n > 1, "name several participants rows")):
        if wrong.any():
            people = int(sessions.loc[wrong.to_numpy(dtype=bool), pid].nunique())
            columns = [c for c in (schema.SESSION_COLUMN, "timestamp") if c in participants.columns]
            problems.append(
                f"{int(wrong.sum())} row(s) of the sessions table, of "
                f"{people:,} participant(s), {what} (matched on participant_id"
                + "".join(f" and {c}" for c in columns) + "): the participants file changed since the table "
                "was written, or the table was written against another file")
    return problems


def check_sessions(
    sessions: pd.DataFrame,
    *,
    coverage: pd.DataFrame,
    participants: pd.DataFrame | None,
) -> list[str]:
    """Why a sessions table does not describe its store and participants file, or ``[]``. **Pure.**

    :func:`check_against_store`, then :func:`check_against_participants` (skipped
    when ``participants`` is ``None``: the file cannot be read, reported apart).
    ``sessions`` has passed its gate (``schema.assert_canonical_sessions``), as
    :func:`read_sessions` and the store's writer ensure; this never restates it.
    """
    problems = check_against_store(sessions, coverage=coverage)
    if participants is not None:
        problems += check_against_participants(sessions, participants=participants)
    return problems
