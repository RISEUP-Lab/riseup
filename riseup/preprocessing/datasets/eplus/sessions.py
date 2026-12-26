"""The store's sessions table from the segment index's join: which visit row each deployment came from.

PURE: frames in, frames out, no I/O. Imports nothing but pandas, the schema, ``timebase``'s overlap rule and the
index's own constants.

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
Two deployments of one person that overlap in time by any amount
(:func:`overlapping_sessions`, by ``timebase.overlapping_spans``) are never
chosen between: which recording to keep is the study's, made by keeping one of
the two visit rows in the participants file. ``fetch.fetch_subject`` refuses
such a participant before decoding (:func:`refusals_for_overlaps`), so a build
records the refusal, names the two sessions and builds the others;
``riseup.run.eplus`` leaves them out of its run-wide checks and names them in a
dry run. :func:`refuse_overlapping_recordings` refuses a whole store instead,
for the ``--backfill-sessions`` mode, which writes one table for every stored
session. The epochs gate's uniqueness on ``(participant_id, timestamp)`` stays
the backstop on every pathway.

:func:`session_rows` is called by ``riseup.run.eplus`` up front, over every
deployment the run will process, and for each participant it processes, so the
table is written with the store's other tables, and by its
``--backfill-sessions`` mode for a store built before the table existed
(reading no signal).

Two bands under one code that the join cannot tell apart
--------------------------------------------------------
The index tells a code's bands apart by the last ``SERIAL_SUFFIX_LENGTH``
characters of their serial numbers only, so two bands recorded under one code
whose serials end alike could each have their sessions matched to the other's
visits. :func:`serial_clashes` finds them, from the participants file and the
bands on disk or in the index; the folder check warns of them, and
``riseup.run.eplus`` refuses each participant listed under such a code
(:func:`refusals_for_serial_clashes`) before any of their signal is read, and
builds the others.
"""

from __future__ import annotations

import pandas as pd

from riseup.preprocessing import schema, timebase

from .materialize._constants import MATCHED
from .materialize._constants import SERIAL_SUFFIX_LENGTH
from .materialize._deployments import serial_suffix
from .materialize._manifest import index_command

__all__ = ["CANNOT_TELL", "OPTIONAL_TABLES", "OVERLAP_REMEDY", "SERIAL_REMEDY", "bands_named",
           "overlapping_sessions", "refusals_for_overlaps", "refusals_for_serial_clashes",
           "refuse_overlapping_recordings", "serial_clashes", "session_rows"]

_PID = schema.PARTICIPANT_ID_COLUMN

#: The optional canonical tables this pathway's build writes (``canonical.OPTIONAL_TABLES``): the sessions table,
#: since its sessions are deployments cut from the data. What its runner passes as ``optional_tables``, and what a
#: page reads to name the tables the build writes.
OPTIONAL_TABLES: tuple[str, ...] = ("sessions",)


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
            raise ValueError(f"the participants file has no {column!r}: the EmbracePlus adapter's visit rows need it")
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
            "are not sessions the segment index matched to a visit: the index was built again with other "
            "settings since the tables were built, or the tables are another dataset folder's. Build the tables "
            "again, or the index with the settings the tables were built from")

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
        (n == 0, "name no participants row", "the participants file changed since the index was built; build "
                 f"it again ({index_command(overwrite=True)})"),
        (n > 1, "name two or more participants rows on one day",
         "two visit rows of one participant under one device code on one day, such as a device swapped within a "
         "visit, are not supported yet: the index records each session's visit by its day, so the two rows "
         "cannot be told apart. Keep one row per participant, code and day in the participants file"),
    ):
        if wrong.any():
            raise ValueError(
                f"{int(wrong.sum())} stored session(s) of "
                f"{int(counted.loc[wrong.to_numpy(), _PID].nunique()):,} "
                f"participant(s) {what} (participant, device code and visit day): {why}")
    rows = counted.merge(visits, on=[_PID, "_code", "_day"], how="left", validate="many_to_one")
    out = rows[schema.SESSIONS_COLUMNS].astype(schema.SESSIONS_DTYPES)
    return out.sort_values(schema.SESSIONS_KEY, kind="stable").reset_index(drop=True)


def overlapping_sessions(deployments: pd.DataFrame, sessions: pd.DataFrame) -> dict[str, str]:
    """Each participant two of whose recordings overlap in time, by any amount, with those recordings named. **Pure.**

    RISE UP holds one device per person at a time and never chooses between two
    recordings: keeping one is the study's decision, made in the participants
    file. Two deployments of one participant overlap when one starts before the
    other ends (recordings that only touch do not; ``timebase.overlapping_spans``).
    Only the deployments named by ``sessions`` are held to it, the ones a run will
    process: a recording the run leaves out (shorter than its duration gate)
    enters no store.

    Parameters
    ----------
    deployments : pandas.DataFrame
        The segment index's deployments (``materialize.read_deployments``):
        ``deployment_id``, ``participant_id``, ``start_utc``, ``end_utc``.
    sessions : pandas.DataFrame
        The deployments to hold to it: ``participant_id`` and ``session_id``
        (a deployment id), as :func:`session_rows` takes them.

    Returns
    -------
    dict of str to str
        ``participant_id`` to the sessions that overlap, in words: each pair as
        ``<session> (<first> to <last> UTC) and <session> (<first> to <last>
        UTC)``, pairs joined by ``; ``. Ordered by participant; empty when none
        overlaps.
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
    if held.empty:  # no deployment to hold, so none overlaps
        return {}
    pairs = timebase.overlapping_spans(held, group=_PID, start="_start", end="_end")

    def told(label) -> str:
        row = held.loc[label]
        start, end = pd.Timestamp(row["_start"]), pd.Timestamp(row["_end"])
        return f"{row[schema.SESSION_COLUMN]} ({start:%Y-%m-%d %H:%M:%S} to {end:%Y-%m-%d %H:%M:%S} UTC)"

    named: dict[str, list[str]] = {}
    for person, earlier, later in pairs.itertuples(index=False):
        named.setdefault(str(person), []).append(f"{told(earlier)} and {told(later)}")
    return {person: "; ".join(words) for person, words in sorted(named.items())}


#: Why a participant two of whose recordings overlap is refused, and how to build them, in the words of each refusal.
OVERLAP_REMEDY: str = (
    "RISE UP holds one device per person at a time and does not choose between two recordings: keep one of the two "
    f"visit rows in the participants file, then build the segment index again ({index_command(overwrite=True)}, "
    "with the settings its manifest records) and the tables again with --overwrite"
)


def refusals_for_overlaps(deployments: pd.DataFrame, sessions: pd.DataFrame) -> dict[str, str]:
    """Each participant two of whose recordings overlap in time, with the reason it is refused. **Pure.**

    The participants :func:`overlapping_sessions` names, each refused whole,
    before any of their signal is read; the others are built.

    Parameters
    ----------
    deployments, sessions : pandas.DataFrame
        As :func:`overlapping_sessions` takes them.

    Returns
    -------
    dict of str to str
        ``participant_id`` to the refusal's words, which name the two sessions
        and how to build the participant, not the participant.
    """
    return {person: f"two of their sessions overlap in time: {named}. {OVERLAP_REMEDY}."
            for person, named in overlapping_sessions(deployments, sessions).items()}


def refuse_overlapping_recordings(deployments: pd.DataFrame, sessions: pd.DataFrame) -> None:
    """Refuse a set of recordings two of which, of one person, overlap in time. **Pure.**

    The rule of :func:`overlapping_sessions`, for a step that writes one table
    for every session it is given and so cannot leave one participant out
    (``riseup.run.eplus --backfill-sessions``). A build refuses the participants
    concerned instead (:func:`refusals_for_overlaps`).

    Parameters
    ----------
    deployments, sessions : pandas.DataFrame
        As :func:`overlapping_sessions` takes them.

    Raises
    ------
    ValueError
        Counts of the participants and recordings that overlap, never an
        identifier, and what to do.
    """
    people = len(overlapping_sessions(deployments, sessions))
    if not people:
        return
    raise ValueError(
        f"{people:,} participant(s) have two recordings that overlap in time: "
        "RISE UP holds one device per person at a time and does not choose between them, so keep one of the two "
        "visit rows in the participants file, then build the segment index again "
        f"({index_command(overwrite=True)}, with the settings its manifest records)")


def serial_clashes(participants: pd.DataFrame, bands: pd.DataFrame) -> list[dict]:
    """The codes the participants file lists under which two bands' serial numbers end alike. **Pure.**

    The index matches a session to a visit by its code and the last
    ``SERIAL_SUFFIX_LENGTH`` characters of its band's serial number, so two
    bands recorded under one code whose serials end in the same characters
    cannot be told apart: either band's sessions could be matched to the
    other's visits. The bands are given with their whole serial (the folders'
    ``<code>-<serial>``, or the index's ``device_sn``); a code the
    participants file does not list is not processed, so it is not looked at.

    Parameters
    ----------
    participants : pandas.DataFrame
        The participants file: ``participant_id`` and ``session_id`` (the
        code).
    bands : pandas.DataFrame
        ``code`` and ``device_sn``, one row per file or deployment (repeats
        are harmless): the folder's listing (``materialize.Inventory.files``)
        or the index's deployments.

    Returns
    -------
    list of dict
        One per clashing code and suffix, ordered by code: ``code``,
        ``suffix``, ``serials`` (the bands' whole serials, sorted) and
        ``participants`` (those the file lists under the code, sorted). Empty
        when there is none.
    """
    if not len(bands):
        return []
    listed = participants[schema.SESSION_COLUMN].dropna().astype(str)
    found = (bands.loc[bands["code"].astype(str).isin(set(listed)).to_numpy(dtype=bool), ["code", "device_sn"]]
             .astype(str).drop_duplicates())
    found = found.assign(suffix=found["device_sn"].map(serial_suffix))
    clashes = []
    for (code, suffix), group in found.groupby(["code", "suffix"], sort=True):
        serials = tuple(sorted(group["device_sn"]))
        if len(serials) < 2:
            continue
        people = tuple(sorted(participants.loc[listed.index[listed == code], _PID].astype(str).unique()))
        clashes.append({"code": code, "suffix": suffix, "serials": serials, "participants": people})
    return clashes


def bands_named(clash: dict) -> str:
    """A clash's bands in words: ``bands X00001 and Y00001 both end in 001``."""
    serials = clash["serials"]
    return (f"bands {', '.join(serials[:-1])} and {serials[-1]} {'both' if len(serials) == 2 else 'all'} end in "
            f"{clash['suffix']}")


#: Why a clash cannot be built, in the words of the folder check and of each refusal.
CANNOT_TELL: str = (
    f"RISE UP tells a code's bands apart by the last {SERIAL_SUFFIX_LENGTH} characters of their serial numbers "
    "only, so it cannot tell whose each band's sessions are"
)

#: The two ways to build a participant listed under a clashing code, in the words of the folder check and of each
#: refusal.
SERIAL_REMEDY: str = (
    "remove that code's rows from the participants file (its recordings are then left out), or keep one band's "
    "folders under the code and process the other band's in a dataset folder of its own; then build the segment "
    f"index again ({index_command(overwrite=True)}, with the settings its manifest records) and the tables again "
    "with --overwrite"
)


def refusals_for_serial_clashes(participants: pd.DataFrame, bands: pd.DataFrame) -> dict[str, str]:
    """Each participant listed under a code whose bands end alike, with the reason it is refused. **Pure.**

    The participants :func:`serial_clashes` names, each refused whole: which of
    the code's sessions are theirs cannot be told, so none of their tables is
    built, and the participants listed under no such code are built.

    Parameters
    ----------
    participants, bands : pandas.DataFrame
        As :func:`serial_clashes` takes them.

    Returns
    -------
    dict of str to str
        ``participant_id`` to the refusal's words, which name the
        participant, each code with its bands, and how to build them.
    """
    codes: dict[str, list[str]] = {}
    for clash in serial_clashes(participants, bands):
        for person in clash["participants"]:
            codes.setdefault(person, []).append(f"session_id {clash['code']} ({bands_named(clash)})")
    return {
        person: f"the participants file lists them under {'; '.join(named)}. {CANNOT_TELL}. To build them, {SERIAL_REMEDY}."
        for person, named in sorted(codes.items())
    }
