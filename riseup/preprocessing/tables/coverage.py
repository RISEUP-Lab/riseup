"""Canonical coverage table: which days hold data, and from when to when.

``(participant_id, first_epoch)``, one row per **session-day**: a calendar day
on which a participant has at least one epoch in one session. Built from the
canonical ``epochs`` table at one resolution, and nothing else.

Why it exists
-------------
Every unit a model is fitted and scored on is a span of whole days inside a
coverage block (a run of recorded days whose holes are no wider than a gap
budget), and a classical window is further clipped to the block's complete
days. All of that is calendar arithmetic on three facts per day -- that it
holds data, which session it belongs to, and when its first epoch starts and
its last ends. This table holds exactly those facts, so any grid (any window
length, step or gap budget; a trait window or a single state-task day) is
computed from it without re-reading ``epochs``, which on AoU is a cohort-scale
read, and without computing a single feature.

``daily`` cannot answer the question: it drops part-recorded days at a
recording's edges and pads days with no data inside it
(``tables/daily.recorded_complete_days``).

What counts as recorded
-----------------------
A day holds data when it holds **any** epoch row, whatever the row's values:
non-wear is a recorded fact, since the device was recording. :func:`day_keys`
is the one definition -- the participant, session and calendar day each epoch
row puts on record -- read by :func:`build_coverage_table` and by
``windowing/segments.recorded_days_from_epochs`` alike.

Two sessions on one day
-----------------------
A deployment can end and the next begin on the same calendar day (a session
ending at 09:00 and the next starting at 11:00). Each gets its own row,
with its own first and last epoch, because each session's coverage block ends
or starts there, part-recorded. ``session_id`` is provenance and never part of
the key; the key is the day's first epoch, unique because ``epochs`` is unique
on ``(participant_id, timestamp)``. ``schema.assert_canonical_coverage`` refuses
two rows of one participant that overlap in time, and
``schema.assert_canonical_epochs`` refuses, by the same rule, the epochs that
would produce them (two sessions interleaved within a day).

What is derived, never stored
-----------------------------
A day is *complete* when ``first_epoch`` is its own midnight and
``last_epoch_end`` the next one. A block's complete-day range is its rows'
earliest ``first_epoch`` rounded up to midnight and latest ``last_epoch_end``
rounded down -- what ``tables/daily.complete_day_range`` computes from the
block's epochs. A hole inside a day does not make it incomplete.
"""

from __future__ import annotations

import pandas as pd

from riseup.preprocessing import schema

__all__ = ["build_coverage_table", "day_keys"]


def day_keys(epochs: pd.DataFrame) -> pd.DataFrame:
    """The participant, session and calendar day each epoch row puts on record.

    The one definition of "a day holds data": any epoch row, whatever its values,
    on the calendar date its epoch starts (naive local midnight, the universal
    join key). One row per epoch row, aligned to ``epochs.index``.

    Parameters
    ----------
    epochs : pd.DataFrame
        Carries ``participant_id`` and ``timestamp``, and ``session_id`` when the
        caller has one.

    Returns
    -------
    pd.DataFrame
        ``participant_id``, ``session_id`` (only when ``epochs`` carries it) and
        ``date``.
    """
    columns = [schema.PARTICIPANT_ID_COLUMN]
    if schema.SESSION_COLUMN in epochs.columns:
        columns.append(schema.SESSION_COLUMN)
    keys = epochs[columns].copy()
    keys["date"] = epochs["timestamp"].dt.normalize()
    return keys


def build_coverage_table(epochs: pd.DataFrame, epoch_length_s: int) -> pd.DataFrame:
    """The coverage table of one canonical epoch table.

    Pure: reads only ``participant_id``, ``session_id`` and ``timestamp``, so a
    caller holding just those three columns (a backfill reading the store's keys)
    gets the same table as one holding the whole frame.

    Parameters
    ----------
    epochs : pd.DataFrame
        Canonical epochs at one resolution, any number of participants and
        sessions, in any order. ``session_id`` may be absent or null; a null
        session is one unnamed session, not one per row.
    epoch_length_s : int
        The table's resolution. Required, because an empty frame carries none,
        and checked against the frame's ``epoch_length_s`` column when it has
        one.

    Returns
    -------
    pd.DataFrame
        :data:`schema.COVERAGE_COLUMNS`, typed per :data:`schema.COVERAGE_DTYPES`,
        sorted by ``(participant_id, first_epoch)``. Empty (typed) for an empty
        frame.

    Raises
    ------
    ValueError
        If a required column is missing, ``epoch_length_s`` is not a positive
        whole number, or the frame's own ``epoch_length_s`` disagrees with it.
    """
    if isinstance(epoch_length_s, bool) or int(epoch_length_s) != epoch_length_s or epoch_length_s < 1:
        raise ValueError(f"epoch_length_s must be a positive whole number of seconds, got {epoch_length_s!r}")
    epoch_length_s = int(epoch_length_s)
    missing = [c for c in (schema.PARTICIPANT_ID_COLUMN, "timestamp") if c not in epochs.columns]
    if missing:
        raise ValueError(f"epochs is missing required column(s) {schema.listed(missing)}")
    if "epoch_length_s" in epochs.columns and not epochs.empty:
        found = sorted(int(x) for x in epochs["epoch_length_s"].dropna().unique())
        if found != [epoch_length_s]:
            raise ValueError(
                f"epochs carries epoch_length_s {schema.listed(found)}, but the coverage table was asked for "
                f"{epoch_length_s} s: one resolution per table"
            )

    if epochs.empty:
        return pd.DataFrame(columns=schema.COVERAGE_COLUMNS).astype(schema.COVERAGE_DTYPES)

    keys = day_keys(epochs)
    if schema.SESSION_COLUMN in keys.columns:
        session = keys[schema.SESSION_COLUMN].astype(schema.ID_DTYPE)
    else:
        session = pd.Series(pd.NA, index=epochs.index, dtype=schema.ID_DTYPE)
    frame = pd.DataFrame(
        {
            schema.PARTICIPANT_ID_COLUMN: keys[schema.PARTICIPANT_ID_COLUMN].astype(schema.ID_DTYPE),
            schema.SESSION_COLUMN: session,
            "date": keys["date"],
            "timestamp": epochs["timestamp"],
        }
    )
    # dropna=False keeps a null session as one group of its own.
    grouped = frame.groupby(
        [schema.PARTICIPANT_ID_COLUMN, schema.SESSION_COLUMN, "date"], dropna=False, sort=False, observed=True
    )["timestamp"]
    table = grouped.agg(first_epoch="min", last_epoch="max", n_epochs="size").reset_index()
    table["last_epoch_end"] = table.pop("last_epoch") + pd.Timedelta(epoch_length_s, "s")
    table["epoch_length_s"] = epoch_length_s
    table = table.sort_values(schema.COVERAGE_KEY, kind="stable").reset_index(drop=True)
    return table[schema.COVERAGE_COLUMNS].astype(schema.COVERAGE_DTYPES)
