"""The store's sessions table from the segment index's join: which visit row each deployment came from.

PURE: frames in, frames out, no I/O. Imports nothing but pandas and the schema.

On this pathway a store session is a **deployment** cut from the data
(:mod:`.materialize._deployments`), while the participants file is keyed by
**visit**: ``session_id`` is the Empatica code handed out at the visit (so it
repeats), ``timestamp`` the visit's datetime. The segment index already joined
the two (:mod:`.materialize._reconcile`: the nearest visit row of the
deployment's code and serial suffix within ``--join-tolerance-days``) and
recorded, per matched deployment, the participant and the visit's **day**
(``visit_date``). :func:`session_rows` turns that join into rows of the store's
sessions table (``schema.SESSIONS_COLUMNS``):
per stored deployment, the participants row of
its participant and code on that day.

The judgement (which visit is nearest, and the tolerance) stays in the index
and its manifest; this module only reads the result back. The index joins on
the code, the serial suffix and the nearest day, but records per deployment
only its participant and the visit's day, not which row it took, so the mapping
keys on participant, code and day: **two rows of one participant and code on
one day are refused**, since nothing recorded tells them apart. That is the
shape of a device swapped within a visit (two serials under one code), which is
not supported yet; the refusal says so. A stored session the index did not
match, or a match whose row the participants file no longer holds, is refused
too: the index or the file changed since the store was built.

One device per person at a time
-------------------------------
RISE UP holds one recording of a person at any moment, whatever the device.
:func:`refuse_overlapping_recordings` refuses two deployments of one person
that overlap in time by any amount, before any signal is read, and never
chooses between them: which recording to keep is the study's, made by keeping
one of the two visit rows in the participants file. The epochs gate's
uniqueness on ``(participant_id, timestamp)`` stays the backstop on every
pathway.

Called by ``riseup.run.eplus`` up front, over every deployment the run will
process, and for each participant it processes, so the table is written with
the store's other tables, and by its ``--backfill-sessions`` mode for a store
built before the table existed (reading no signal). ``fetch.fetch_subject``
holds one participant's deployments to the overlap rule before decoding.
"""

from __future__ import annotations

import pandas as pd

from riseup.preprocessing import schema

from .materialize._constants import MATCHED

__all__ = ["refuse_overlapping_recordings", "session_rows"]

_PID = schema.PARTICIPANT_ID_COLUMN


def session_rows(
    deployments: pd.DataFrame,
    participants: pd.DataFrame,
    sessions: pd.DataFrame,
) -> pd.DataFrame:
    """The sessions table rows of ``sessions``, each deployment mapped to its visit row.

    Parameters
    ----------
    deployments : pandas.DataFrame
        The segment index's deployments (``materialize.read_deployments``):
        ``deployment_id``, ``participant_id``, ``code``, ``visit_date``,
        ``reconciliation``.
    participants : pandas.DataFrame
        The participants file (``tables/participants.read_participants``), with
        the pathway's ``session_id`` (the code) and ``timestamp``.
    sessions : pandas.DataFrame
        The store sessions to map: ``participant_id`` and ``session_id`` (a
        deployment id), e.g. one participant's epochs, or the coverage table.

    Returns
    -------
    pandas.DataFrame
        ``schema.SESSIONS_COLUMNS``, one row per distinct session of
        ``sessions``, sorted on ``schema.SESSIONS_KEY``; ``participants_session_id``
        is the visit's code and ``participants_timestamp`` its ``timestamp``.

    Raises
    ------
    ValueError
        A session that is no matched deployment of the index; a deployment
        whose participant, code and visit day name no participants row, or
        several (a device swapped within a visit, not supported yet; counts
        only, never an identifier).
    """
    for column in (schema.SESSION_COLUMN, "timestamp"):
        if column not in participants.columns:
            raise ValueError(f"the participants file has no {column!r}: this pathway's visit rows need it")
    wanted = (sessions[[_PID, schema.SESSION_COLUMN]].astype(schema.ID_DTYPE)
              .dropna().drop_duplicates().reset_index(drop=True))
    matched = deployments.loc[(deployments["reconciliation"] == MATCHED).to_numpy(dtype=bool)]
    index = pd.DataFrame({
        _PID: matched[_PID].astype(schema.ID_DTYPE).to_numpy(),
        schema.SESSION_COLUMN: matched["deployment_id"].astype(schema.ID_DTYPE).to_numpy(),
        "_code": matched["code"].astype(str).to_numpy(),
        "_day": pd.to_datetime(matched["visit_date"]).astype("datetime64[ns]").to_numpy(),
    })
    placed = wanted.merge(index, on=[_PID, schema.SESSION_COLUMN], how="left", validate="one_to_one")
    unplaced = placed["_code"].isna().to_numpy(dtype=bool)
    if unplaced.any():
        raise ValueError(
            f"{int(unplaced.sum())} stored session(s) of "
            f"{int(placed.loc[unplaced, _PID].nunique()):,} participant(s) "
            "are not deployments the segment index matched to a visit: the index was rebuilt with other settings "
            "since the store was built, or the store is another root's. Rebuild the store, or the index with the "
            "store's settings")

    visits = pd.DataFrame({
        _PID: participants[_PID].astype(schema.ID_DTYPE).to_numpy(),
        "_code": participants[schema.SESSION_COLUMN].astype(str).to_numpy(),
        "_day": pd.to_datetime(participants["timestamp"], errors="coerce").dt.normalize()
        .astype("datetime64[ns]").to_numpy(),
        "participants_session_id": participants[schema.SESSION_COLUMN].astype(schema.ID_DTYPE).to_numpy(),
        "participants_timestamp": pd.to_datetime(participants["timestamp"], errors="coerce")
        .astype("datetime64[ns]").to_numpy(),
    })
    n_rows = visits.groupby([_PID, "_code", "_day"], observed=True).size().rename("_n").reset_index()
    counted = placed.merge(n_rows, on=[_PID, "_code", "_day"], how="left")
    n = counted["_n"].fillna(0).astype(int)
    for wrong, what, why in (
        (n == 0, "name no participants row", "the participants file changed since the index was built; rebuild "
                 "it (python -m riseup.run.eplus_materialize --data-root <root> --overwrite)"),
        (n > 1, "name two or more participants rows on one day",
         "two visit rows of one participant under one device code on one day, such as a device swapped within a "
         "visit, are not supported yet: the index records each deployment's visit by its day, so the two rows "
         "cannot be told apart. Keep one row per participant, code and day in the participants file"),
    ):
        if wrong.any():
            raise ValueError(
                f"{int(wrong.sum())} stored deployment(s) of "
                f"{int(counted.loc[wrong.to_numpy(), _PID].nunique()):,} "
                f"participant(s) {what} (participant, device code and visit day): {why}")
    rows = counted.merge(visits, on=[_PID, "_code", "_day"], how="left", validate="many_to_one")
    out = rows[schema.SESSIONS_COLUMNS].astype(schema.SESSIONS_DTYPES)
    return out.sort_values(schema.SESSIONS_KEY, kind="stable").reset_index(drop=True)


def refuse_overlapping_recordings(deployments: pd.DataFrame, sessions: pd.DataFrame) -> None:
    """Refuse two recordings of one person that overlap in time, by any amount. **Pure.**

    RISE UP holds one device per person at a time and never chooses between two
    recordings: keeping one is the study's decision, made in the participants
    file. Two deployments of one participant overlap when one starts before the
    other ends (recordings that only touch do not). Only the deployments named
    by ``sessions`` are held to it, the ones a run will process: a recording the
    run leaves out (shorter than its duration gate) enters no store.

    Parameters
    ----------
    deployments : pandas.DataFrame
        The segment index's deployments (``materialize.read_deployments``):
        ``deployment_id``, ``participant_id``, ``start_utc``, ``end_utc``.
    sessions : pandas.DataFrame
        The deployments to hold to it: ``participant_id`` and ``session_id``
        (a deployment id), as :func:`session_rows` takes them.

    Raises
    ------
    ValueError
        Counts of the participants and recordings that overlap, never an
        identifier, and what to do.
    """
    wanted = (sessions[[_PID, schema.SESSION_COLUMN]].astype(schema.ID_DTYPE)
              .dropna().drop_duplicates().reset_index(drop=True))
    spans = pd.DataFrame({
        _PID: deployments[_PID].astype(schema.ID_DTYPE).to_numpy(),
        schema.SESSION_COLUMN: deployments["deployment_id"].astype(schema.ID_DTYPE).to_numpy(),
        "_start": pd.to_datetime(deployments["start_utc"], utc=True).to_numpy(),
        "_end": pd.to_datetime(deployments["end_utc"], utc=True).to_numpy(),
    })
    held = wanted.merge(spans, on=[_PID, schema.SESSION_COLUMN], how="inner")
    held = held.sort_values([_PID, "_start", "_end"], kind="stable").reset_index(drop=True)
    latest_end = held.groupby(_PID, sort=False)["_end"].transform(lambda ends: ends.cummax().shift())
    overlapping = (held["_start"] < latest_end).fillna(False).to_numpy(dtype=bool)
    if not overlapping.any():
        return
    people = int(held.loc[overlapping, _PID].nunique())
    raise ValueError(
        f"{people:,} participant(s) have two recordings that overlap in time: "
        "RISE UP holds one device per person at a time and does not choose between them, so keep one of the two "
        "visit rows in the participants file, then rebuild the segment index (python -m "
        "riseup.run.eplus_materialize --data-root <root> --overwrite, with the settings its manifest records)")
