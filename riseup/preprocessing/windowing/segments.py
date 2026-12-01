"""Coverage blocks, and the windows enumerated over them.

Two steps live here, and the names keep them apart. **Segmentation**
(:func:`find_coverage_blocks`) finds the stretches of a recording with no hole
wider than the caller allows -- *blocks*, numbered by ``block_id``.
**Windowing** (:func:`enumerate_windows`) places fixed-length windows inside
those blocks -- numbered by ``window_index`` within a block and ``window_uid``
within one call. A window's stable identity is ``(participant_id, block_id,
window_index)``.

A **coverage block** is one contiguous stretch of a participant's recording:
the unit that a sliding window may never cross. Blocks break on two things --
a recording gap longer than the caller's ``max_gap_days``, and a session
boundary -- and both breaks exist for the same reason. A window spanning a
hole of more than a year between two deployments of one participant, as
episodic studies have, is not a week of data; it is two days of data with a
year of nothing imputed between them, and no mask makes that meaningful.

This module is the segmentation layer, and it is deliberately *not* a
windowed-feature layer. It answers "which spans of time exist, and where do
the windows fall" and nothing else. It reads no signal, opens no file, and
computes no feature -- the same discipline ``io/tree.py`` follows, and for
the same reason: the thing you reach for to decide whether a cohort-scale
read is affordable must not itself be that read.

Why blocks rather than windows
------------------------------
The obvious output would be one row per window. At cohort scale with
``length=7, step_size=1`` that is tens of millions of rows, and it is *specific to
those two numbers* -- changing the window length rebuilds it. A block table
is orders of magnitude smaller, and every ``(length, step_size, target_gap_days,
target_horizon_days)`` is enumerated from it by arithmetic. So one
segmentation serves masked reconstruction, next-day forecasting and
supervised classification alike, with no rebuild between them.

``enumerate_windows`` is what turns a block into windows, and it is cheap
enough to call per training run rather than materialise.

What "recorded" means is the caller's decision
----------------------------------------------
:func:`find_coverage_blocks` takes a frame of *recorded days*, one row per
``(participant_id, date)`` the device actually produced data for. It does not
derive that itself, and the reason is a trap worth naming: the canonical
``daily`` table cannot answer the question. ``tables/daily.build_daily_table``
reindexes onto the complete day range between the first and last epoch, so a
day with no epochs at all is *present* in ``daily`` carrying
``n_valid_hours=0`` and ``wear_minutes=0`` -- exactly what a fully recorded
but entirely non-worn day carries. Presence and validity are different
questions. The canonical **coverage** table answers the first one
(``tables/coverage.py``): one row per session-day holding any epoch, built from
``epochs`` by the store writer, so a grid needs no read of ``epochs`` at all.

:func:`recorded_days_from_epochs` names the same days from an epochs frame in
memory, by the same definition (``tables/coverage.day_keys``). A caller that knowingly wants a
validity-based rule instead can build the frame itself; the point is that the
choice is visible at the call site rather than buried here.

Partial boundary days are kept
------------------------------
Unlike ``tables/daily.complete_day_range`` -- which rounds the first midnight
*up* and the last *down*, discarding partial days entirely -- a block spans
whole calendar days from the first recorded date to the last, inclusive. That
divergence is deliberate and confined to this layer.

``complete_day_range``'s rule is right for the classical sweep, where a
half-recorded day is a day whose denominator is wrong and averaging over it
understates activity. It is wrong for the DL path, where an E4 session
running 14:00 Monday to 12:00 Wednesday (~46 h) contains exactly
**one** complete day but **three** day-slots, one of them fully observed.
Discarding two thirds of a cohort's only recording to protect an average that
this layer never computes would be the tail wagging the dog. The observed
mask records which hours are real; a consumer wanting the strict behaviour
filters on it. Facts, not policy -- and ``windowing/classical.py``'s own use
of ``complete_day_range`` is untouched.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from riseup.preprocessing.tables import coverage, reduce
from riseup.preprocessing.windowing import stream

#: Columns of the coverage-block table, in order.
BLOCK_COLUMNS: list[str] = [
    "participant_id",
    "block_id",
    "session_id",
    "first_date",
    "last_date",
    "n_days",
    "n_recorded_days",
]

BLOCK_DTYPES: dict[str, str] = {
    # The canonical participant key -- a string everywhere.
    "participant_id": "string",
    # Sequential within participant, from 0. A participant with no gap longer
    # than `max_gap_days` and no session boundary has exactly block 0.
    "block_id": "int64",
    # Descriptive provenance, never part of a key -- the same contract the
    # canonical tables give it. `<NA>` when the block's days disagree, which
    # can only happen with `respect_sessions=False`, and means "the sessions
    # disagree", never "no session".
    "session_id": "string",
    # Inclusive calendar bounds, naive local midnight. `last_date` is the last
    # day WITH data, so the block's half-open time span is
    # [first_date, last_date + 1 day).
    "first_date": "datetime64[ns]",
    "last_date": "datetime64[ns]",
    # Calendar days spanned: (last_date - first_date).days + 1. This is the
    # number of day-slots a densified payload allocates for the block.
    "n_days": "int64",
    # Days that actually carried data. `n_recorded_days / n_days` is the
    # block's density -- 1.0 when nothing was bridged, lower when
    # `max_gap_days` bridged something. Carried so a consumer can tell a
    # dense block from a bridged one without re-reading anything.
    "n_recorded_days": "int64",
}

#: Columns of the enumerated-window table, in order.
WINDOW_COLUMNS: list[str] = [
    "window_uid",
    "participant_id",
    "session_id",
    "block_id",
    "window_index",
    "window_start",
    "window_end",
    "target_start",
    "target_end",
    "has_target",
]

WINDOW_DTYPES: dict[str, str] = {
    # Global row number, and the ONLY thing a PyTorch Sampler ever sees: a
    # batch is a list of integers, so no storage detail leaks into sampling.
    "window_uid": "int64",
    "participant_id": "string",
    "session_id": "string",
    "block_id": "int64",
    # 0..n-1 WITHIN THE BLOCK, in time order. This is what makes "the previous
    # window" an O(1) `-1` for a recursive model, and `window_index == 0` the
    # boundary test -- no datetime arithmetic, no groupby.
    "window_index": "int64",
    # Half-open: [window_start, window_end). Both naive local time, at the day
    # start hour the windows were enumerated with (midnight at 0; window_extent).
    "window_start": "datetime64[ns]",
    "window_end": "datetime64[ns]",
    # The prediction target's span, half-open, or NaT when no target was
    # requested. Separate from the input span because the two are disjoint for
    # a forecasting task -- the model sees [window_start, window_end) and is
    # scored on [target_start, target_end).
    "target_start": "datetime64[ns]",
    "target_end": "datetime64[ns]",
    # False when the target would run past the end of the block. The last
    # window of every block is unusable for forecasting and perfectly usable
    # for masked reconstruction, so this is a FILTER, not a dropped row --
    # one enumeration serves both regimes.
    "has_target": "bool",
}


def recorded_days_from_epochs(epochs: pd.DataFrame) -> pd.DataFrame:
    """The calendar days a canonical epoch table actually carries rows for.

    The presence question, answered from the one table that can answer it.
    Every row of ``epochs`` is a slot the source reported; a day absent from
    the result had no epoch at all, which is what a recording gap is.

    Parameters
    ----------
    epochs : pd.DataFrame
        A canonical epoch table. May span any number of participants,
        sessions and epoch lengths -- this only groups.

    Returns
    -------
    pd.DataFrame
        Columns ``participant_id``, ``date`` and, when ``epochs`` carries it,
        ``session_id``. One row per recorded ``(participant_id, date)``, or
        per ``(participant_id, session_id, date)`` where sessions are present.
        Sorted, deduplicated, and safe to pass straight to
        :func:`find_coverage_blocks`.
    """
    columns = ["participant_id"]
    if "session_id" in epochs.columns:
        columns.append("session_id")

    if epochs.empty:
        empty = pd.DataFrame({c: pd.Series(dtype="string") for c in columns})
        empty["date"] = pd.Series(dtype="datetime64[ns]")
        return empty

    # The day each row puts on record, by the coverage table's own definition.
    days = coverage.day_keys(epochs)
    return (
        days.drop_duplicates()
        .sort_values(columns + ["date"])
        .reset_index(drop=True)
    )


def gap_histogram(days: pd.DataFrame) -> pd.Series:
    """How often each run length of *missing* days occurs, across participants.

    The quantity ``max_gap_days`` is measured in, so a budget can be read
    straight off it: every gap at or below the budget is bridged, every longer
    one breaks a block.

    Parameters
    ----------
    days : pandas.DataFrame
        :func:`recorded_days_from_epochs` output (``participant_id``, ``date``).

    Returns
    -------
    pandas.Series
        Occurrences, indexed by the number of consecutive missing days,
        ascending. Empty when no participant's record has a gap.
    """
    frame = days.sort_values(["participant_id", "date"])
    step = frame.groupby("participant_id")["date"].diff().dt.days
    missing = (step - 1).dropna()
    return missing[missing > 0].astype(int).value_counts().sort_index()


def find_coverage_blocks(
    days: pd.DataFrame,
    *,
    max_gap_days: int,
    respect_sessions: bool = True,
    deployment_regime: str | None = None,
) -> pd.DataFrame:
    """Split recorded days into contiguous blocks a window may not cross.

    Parameters
    ----------
    days : pd.DataFrame
        Recorded days: ``participant_id``, ``date``, and optionally
        ``session_id``. One row per day the device produced data for --
        :func:`recorded_days_from_epochs` builds it. Duplicates are collapsed
        and order does not matter.
    max_gap_days : int
        The longest run of *missing* days that is bridged rather than broken
        on. Required, no default, and cohort-specific: a
        Fitbit cohort that skips a charging day wants this above 0, while an
        episodic study's holes of a year or more between deployments want it
        far below that. ``0`` breaks on
        any missing day at all. Must be non-negative.

        **In an episodic cohort this only ever governs holes INSIDE one
        deployment**, because the deployment boundary breaks the block first
        whatever the budget says.
    respect_sessions : bool, optional
        When True (default) and ``days`` carries ``session_id``, a session
        boundary breaks a block even with no gap in the dates. Two deployments
        that happen to abut are still two deployments. Rows with a null
        ``session_id`` are treated as one unnamed session rather than as
        many.
    deployment_regime : str, optional
        The cohort's declared regime, from
        ``io/canonical.dataset_deployment_regime`` -- one of
        ``canonical.DEPLOYMENT_REGIMES``, or ``None`` (default) for a root that
        declares none.

        Passed as a **parameter, never read here**. This module opens no file --
        the property that lets it be the thing you reach for to decide whether a
        cohort-scale read is affordable -- so the root is read by the caller and
        the answer handed in.

        Its only effect is to refuse ``respect_sessions=False`` on an
        ``"episodic"`` cohort -- see *Raises*. It never changes how a conformant
        call segments anything.

    Returns
    -------
    pd.DataFrame
        :data:`BLOCK_COLUMNS`, typed per :data:`BLOCK_DTYPES`, sorted by
        ``(participant_id, first_date)``. Empty (0 rows, correctly typed) when
        ``days`` is empty.

    Raises
    ------
    ValueError
        If ``max_gap_days`` is negative, a required column is missing,
        ``deployment_regime`` is not a known regime, or an ``"episodic"`` cohort
        is asked for ``respect_sessions=False``.
    """
    if max_gap_days < 0:
        raise ValueError(f"max_gap_days must be non-negative, got {max_gap_days!r}")

    if deployment_regime is not None:
        # Imported at call time, not module scope, for two measured reasons.
        # `io/canonical.py` does `import pyarrow.parquet as pq` at module level;
        # keeping this call-local leaves `pyarrow.parquet` out of the import
        # graph of anyone who merely imports this module (verified: absent
        # either way). And nothing else in `windowing/` depends on `io/`, so a
        # module-level import would be the first edge in that direction for a
        # constant used in one branch. The constant stays beside its reader
        # rather than being copied here.
        from riseup.preprocessing.io import canonical

        if deployment_regime not in canonical.DEPLOYMENT_REGIMES:
            raise ValueError(
                f"deployment_regime must be one of {canonical.DEPLOYMENT_REGIMES} "
                f"or None, got {deployment_regime!r}"
            )
        if deployment_regime == "episodic" and not respect_sessions:
            # Refused rather than merely discouraged, because the question has
            # no coherent answer -- not because the answer would be poor. In an
            # episodic cohort the device is issued and returned, so between two
            # deployments the participant was never expected to be wearing
            # anything. A block spanning both is not a longer observation; it is
            # two observations with a study calendar imputed between them, and
            # no `max_gap_days` makes that meaningful. Deployments can sit more
            # than a year apart.
            raise ValueError(
                "respect_sessions=False on an 'episodic' cohort: this asks for a "
                "coverage block that spans two deployments, and between them the "
                "device was in a drawer at the study centre rather than on the "
                "participant. The hole is a fact about the study calendar, not "
                "about the person, so bridging it is meaningless at any width. "
                "Use respect_sessions=True, or correct DeploymentRegime in the "
                "root's dataset_description.json if this cohort is really "
                "continuous."
            )

    missing = [c for c in ("participant_id", "date") if c not in days.columns]
    if missing:
        raise ValueError(f"days is missing required column(s) {missing}")

    empty = pd.DataFrame(columns=BLOCK_COLUMNS).astype(BLOCK_DTYPES)
    if days.empty:
        return empty

    use_sessions = respect_sessions and "session_id" in days.columns

    frame = days[["participant_id", "date"]].copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    if use_sessions:
        # A null session must not split a participant into one block per day,
        # so it becomes one explicit unnamed group rather than many NaN-unequal
        # ones. The sentinel never reaches the output; session_id is recovered
        # by an agree-or-null reduction below.
        frame["_session"] = days["session_id"].astype("string").fillna("\x00none")
    group_columns = ["participant_id"] + (["_session"] if use_sessions else [])

    frame = (
        frame.drop_duplicates(subset=group_columns + ["date"])
        .sort_values(group_columns + ["date"])
        .reset_index(drop=True)
    )

    # Edge-diff run finding, the idiom sensors/eda/decompose.contiguous_segments
    # and sensors/accelerometer/nonwear.bool_mask_to_bouts already use -- here
    # over calendar days rather than sample indices. A block starts wherever
    # the group changes or the run of missing days exceeds the budget.
    step_days = frame["date"].diff().dt.days
    group_changed = np.zeros(len(frame), dtype=bool)
    for column in group_columns:
        # `ne` on a nullable string dtype yields a nullable boolean; a leading
        # <NA> compare is the first row, which always starts a block.
        group_changed |= frame[column].ne(frame[column].shift()).to_numpy(
            dtype=bool, na_value=True
        )
    # step_days is the distance between consecutive recorded days, so the
    # number of days MISSING between them is step_days - 1.
    gap_too_wide = (step_days - 1).gt(max_gap_days).fillna(False).to_numpy()
    frame["_block_key"] = (group_changed | gap_too_wide).cumsum()

    grouped = frame.groupby("_block_key", sort=True)
    blocks = pd.DataFrame(
        {
            "participant_id": grouped["participant_id"].first(),
            "first_date": grouped["date"].min(),
            "last_date": grouped["date"].max(),
            "n_recorded_days": grouped["date"].size(),
        }
    ).reset_index(drop=True)

    if use_sessions:
        session = grouped["_session"].first().reset_index(drop=True)
        blocks["session_id"] = session.where(session != "\x00none", pd.NA).astype("string")
    else:
        blocks["session_id"] = _agree_or_null_sessions(days, frame, grouped)

    blocks["n_days"] = (blocks["last_date"] - blocks["first_date"]).dt.days + 1
    blocks = blocks.sort_values(["participant_id", "first_date"]).reset_index(drop=True)
    blocks["block_id"] = blocks.groupby("participant_id").cumcount()

    return blocks[BLOCK_COLUMNS].astype(BLOCK_DTYPES)


def _agree_or_null_sessions(days, frame, grouped) -> pd.Series:
    """Session per block when sessions did not define the blocks.

    With ``respect_sessions=False`` a block may legitimately span several
    sessions, so the value collapses to ``<NA>`` when they disagree -- the
    ``tables/reduce.single_or_none`` contract, meaning "the sessions
    disagree", never "no session". The dataset-root contract states the same
    rule for the store as a whole.

    **The dedup that used to be here was a bug**. The lookup
    was collapsed to one row per ``(participant_id, date)`` *before* the
    agreement check, so a session whose entire calendar-day footprint sat inside
    another's -- a sub-24 h deployment sharing a day with its neighbour -- was
    discarded by the dedup, and the block reported the survivor as though every
    row agreed. The two consumers then failed silently rather than loudly:
    ``dense.hydrate_epochs`` adds ``session_id`` to its merge keys once every
    block carries one, so the swallowed session's epochs matched no block and
    were dropped by the inner join into ``mask=0``, indistinguishable from "the
    device was not recording"; and
    ``labeling._session_spans``' deliberate refusal never fired, so a timeline
    was built in which that session's label simply did not exist.

    Reduction is now :func:`tables.reduce.single_or_none_by_group` -- this
    package's sanctioned vectorised form of exactly this operation, which already
    returns ``pd.NA`` both for "the rows disagreed" and for "every row was null".
    A hand-rolled ``nunique``/``first``/``where`` was what drifted from the
    contract in the first place.
    """
    n_blocks = grouped.ngroups
    if "session_id" not in days.columns:
        return pd.Series([pd.NA] * n_blocks, dtype="string")

    # NOT deduplicated: a calendar day carrying two sessions must contribute
    # BOTH, or the disagreement is invisible to the reduction below.
    lookup = days[["participant_id", "date", "session_id"]].assign(
        date=lambda d: pd.to_datetime(d["date"]).dt.normalize()
    )
    merged = frame.merge(lookup, on=["participant_id", "date"], how="left")

    # `_block_key` is a cumsum starting at 1, not a dense index, while
    # `single_or_none_by_group` wants codes in [0, n_groups) aligned with
    # `grouped`'s own sort order. `factorize(sort=True)` gives exactly that,
    # since groupby(sort=True) orders by the key's value.
    codes, _ = pd.factorize(merged["_block_key"], sort=True)
    return reduce.single_or_none_by_group(merged["session_id"], codes, n_blocks)


def window_extent(blocks: pd.DataFrame, *, day_start_hour: int) -> pd.DataFrame:
    """Where a block's windows may lie when a day starts at ``day_start_hour``: ``origin`` and ``end``, half-open.

    The blocks stay on calendar days (the canonical tables, and so the
    recorded days and the gap budget, are on midnight days); only the windows
    move. A day of the shifted calendar is the stream's (``stream.window_date``):
    the day dated D holds ``[D - 1 + h, D + h)``. ``origin`` is the start of the
    day holding the block's first instant, ``end`` the end of the day holding its
    last, so every recorded hour of the block lies in exactly one day.

    At ``h = 0`` this is ``[first_date, last_date + 1 day)``, the block's own
    calendar span. At any other hour the extent is one day longer: the day dated
    ``first_date`` holds the block's first morning (its first half falls before
    the block), and the day dated ``last_date + 1`` its last afternoon.

    Parameters
    ----------
    blocks : pd.DataFrame
        :func:`find_coverage_blocks` output.
    day_start_hour : int
        The hour a day starts at, 0 to 23 (``stream.check_day_start_hour``).
        Required, no default: it decides which hours a window holds.

    Returns
    -------
    pd.DataFrame
        ``origin`` and ``end`` (``datetime64[ns]``) and ``n_window_days``
        (``int64``, the days between them), aligned to ``blocks``' index.
    """
    hour = pd.Timedelta(stream.check_day_start_hour(day_start_hour), "h")
    day = pd.Timedelta(1, "D")
    first = pd.DatetimeIndex(blocks["first_date"])
    last_instant = pd.DatetimeIndex(blocks["last_date"]) + day - pd.Timedelta(1, "ns")
    origin = stream.window_date(first, day_start_hour=day_start_hour) - day + hour
    end = stream.window_date(last_instant, day_start_hour=day_start_hour) + hour
    return pd.DataFrame(
        {
            "origin": origin.to_numpy("datetime64[ns]"),
            "end": end.to_numpy("datetime64[ns]"),
            "n_window_days": ((end - origin) // day).to_numpy(dtype=np.int64),
        },
        index=blocks.index,
    )


def enumerate_windows(
    blocks: pd.DataFrame,
    *,
    length: int,
    step_size: int,
    day_start_hour: int,
    target_gap_days: int | None = None,
    target_horizon_days: int | None = None,
) -> pd.DataFrame:
    """Enumerate the sliding windows that fall inside each coverage block.

    Pure calendar arithmetic -- no signal is read and nothing is cached. This
    is what makes the block table task-agnostic: a different ``length`` or
    ``target_horizon_days`` is another call, not another build.

    Parameters
    ----------
    blocks : pd.DataFrame
        :func:`find_coverage_blocks` output.
    length : int
        Window length in **whole calendar days**. Required, no default, and
        at least 1. Days rather than hours because the day is the axis every
        canonical table shares, and because a 3600 s epoch grid makes day *d*
        of a window exactly rows ``24d:24(d+1)``.

        ``length=1`` is legitimate and is what a device whose battery cannot
        outlast two days must use -- an E4 runs about two days on one charge.
    step_size : int
        Stride in whole calendar days. Required, no default. Must satisfy
        ``0 < step_size <= length``.

        At ``step_size=1`` consecutive windows share ``(length-1)/length`` of
        their input -- 86 % at ``length=7``. That is fine for training and
        fatal for a split: partitions must be drawn on ``participant_id``,
        never on ``window_uid``.
    day_start_hour : int
        The hour a window's days start at, 0 to 23. Required, no default.
        Windows are placed from each block's :func:`window_extent`
        ``origin``: midnight of ``first_date`` at 0, so every window then starts
        at midnight; ``h`` on the day before ``first_date`` otherwise.
    target_gap_days : int or None, optional
        Days between the input span's end and the target span's start.
        ``0`` makes the target begin the moment the input ends, which is
        next-day forecasting. ``None`` (default) means no target is
        enumerated; must be given together with ``target_horizon_days``.
    target_horizon_days : int or None, optional
        Length of the target span in whole calendar days, at least 1.

    Returns
    -------
    pd.DataFrame
        :data:`WINDOW_COLUMNS`, typed per :data:`WINDOW_DTYPES`, sorted by
        ``(participant_id, window_start)`` -- the physical order that makes
        within-participant chronology, contiguous per-participant
        ``window_uid`` ranges, and participant-level splits all free.
        ``target_start``/``target_end`` are ``NaT`` when no target was
        requested. Empty (0 rows, correctly typed) when no block is long
        enough to hold one window.

    Raises
    ------
    ValueError
        On any invalid length, stride or target specification.
    """
    if length < 1:
        raise ValueError(f"length must be at least 1 day, got {length!r}")
    if step_size <= 0 or step_size > length:
        raise ValueError(
            f"step_size must satisfy 0 < step_size <= length ({length}), got {step_size!r}"
        )
    if (target_gap_days is None) != (target_horizon_days is None):
        raise ValueError(
            "target_gap_days and target_horizon_days must be given together or "
            f"both omitted, got {target_gap_days!r} and {target_horizon_days!r}"
        )
    if target_gap_days is not None:
        if target_gap_days < 0:
            raise ValueError(f"target_gap_days must be non-negative, got {target_gap_days!r}")
        if target_horizon_days < 1:
            raise ValueError(
                f"target_horizon_days must be at least 1 day, got {target_horizon_days!r}"
            )

    empty = pd.DataFrame(columns=WINDOW_COLUMNS).astype(WINDOW_DTYPES)
    if blocks.empty:
        return empty

    extent = window_extent(blocks, day_start_hour=day_start_hour)
    n_days = extent["n_window_days"].to_numpy()
    # How many strides fit: the window's last legal start is n_days - length
    # days after the extent's origin, inclusive.
    n_windows = np.where(n_days >= length, (n_days - length) // step_size + 1, 0)
    if not n_windows.any():
        return empty

    keep = n_windows > 0
    blocks = blocks.loc[keep].reset_index(drop=True)
    extent = extent.loc[keep].reset_index(drop=True)
    n_windows = n_windows[keep]

    block_row = np.repeat(np.arange(len(blocks)), n_windows)
    # 0,1,..,k-1 per block, without a Python loop: a global ramp minus each
    # block's own starting offset.
    offsets = np.repeat(np.cumsum(n_windows) - n_windows, n_windows)
    window_index = np.arange(len(block_row)) - offsets

    origin = extent["origin"].to_numpy("datetime64[ns]")[block_row]
    window_start = origin + (window_index * step_size).astype("timedelta64[D]")
    window_end = window_start + np.timedelta64(length, "D")

    windows = pd.DataFrame(
        {
            "participant_id": blocks["participant_id"].to_numpy()[block_row],
            "session_id": blocks["session_id"].to_numpy()[block_row],
            "block_id": blocks["block_id"].to_numpy()[block_row],
            "window_index": window_index,
            "window_start": window_start,
            "window_end": window_end,
        }
    )

    if target_gap_days is None:
        windows["target_start"] = pd.NaT
        windows["target_end"] = pd.NaT
        windows["has_target"] = False
    else:
        windows["target_start"] = window_end + np.timedelta64(target_gap_days, "D")
        windows["target_end"] = windows["target_start"] + np.timedelta64(
            target_horizon_days, "D"
        )
        # The extent's exclusive end: last_date + 1 day at h = 0.
        block_end = extent["end"].to_numpy("datetime64[ns]")[block_row]
        windows["has_target"] = windows["target_end"].to_numpy() <= block_end

    windows = windows.sort_values(["participant_id", "window_start"]).reset_index(drop=True)
    windows["window_uid"] = np.arange(len(windows), dtype=np.int64)
    return windows[WINDOW_COLUMNS].astype(WINDOW_DTYPES)
