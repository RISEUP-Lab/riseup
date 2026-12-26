"""The densified payload a window is a slice of.

The canonical ``epochs`` table is **sparse**: an hour the source never
reported has no row at all. A vendor path builds its grid as the outer join
of the hours the source reported, so an unreported hour is unknown, and
``tables/epochs.aggregate_epochs`` mirrors it. That is the
right shape for a canonical table, and the wrong shape for a tensor.

This module builds the other one: a dense array in which every day of a
coverage block occupies exactly ``86400 / epoch_length_s`` contiguous slots,
absent slots carrying null with ``mask=0``. A day is a calendar day when the
caller's day starts at midnight, and the stream's shifted day otherwise
(``segments.window_extent``: the day dated D holds ``[D - 1 + h, D + h)``).
Two things follow, and they are the entire reason the layer exists.

**Indexing becomes arithmetic.** In a sparse table, "the rows for
2026-06-05 through 2026-06-12" requires a search, and the block that comes
back is not a fixed length, so it must be scattered into a ``(7, 24, C)``
tensor row by row -- per item, inside the DataLoader's hot loop. Dense, the
same question is ``row_start + 24*day_offset`` and a reshape.

**Densification is the padding.** A session starting at 14:00 yields a first
day with ten observed slots and fourteen ``mask=0`` ones -- the same shape as
every other day, no special case, and the mask is the record of exactly which
hours were real. Nothing else in the stack needs a padding concept.

Sparse stays the source of truth
--------------------------------
Nothing here is written to disk. The canonical store keeps the sparse tables
unchanged -- padding them would be the "absence must not look like data"
failure this package is built to avoid. The dense array is a
**derived cache**: rebuildable, deletable, never the thing a result cites.
Whether it is ever persisted, and in what format, is deliberately left open
until a measurement demands it; today it is built in memory and thrown away.

Bounded by the block, never across it
-------------------------------------
Densification runs *inside* a coverage block and never bridges between them.
Densifying across a hole of more than a year between two of a participant's
deployments would manufacture thousands of empty slots and, worse, let a
recursive consumer walk "day 50 to day 450" as though it were one step.
``segments.find_coverage_blocks`` is what draws that boundary; this module
only allocates what the blocks declare.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from riseup.preprocessing.timebase import NS_PER_S
from riseup.preprocessing.windowing import segments

#: Seconds in a calendar day, absent a DST transition. A local day that is 23
#: or 25 hours long still gets exactly ``epochs_per_day`` slots; keeping the
#: slot count fixed is what makes the tensor rectangular at all. The two
#: changes do not look alike here. A spring day's missing hour has no row, so
#: its slot is masked. An autumn day's repeated hour has one naive local time
#: for two hours, so both would land in one slot, the later overwriting the
#: earlier, and the mask would show a complete day: what keeps the second row
#: out is the canonical epochs gate, whose ``(participant_id, timestamp)`` key
#: refuses a duplicate. Either way, where the recording declares a timezone,
#: ``WINDOW_QC_*``'s ``dst_affected`` is what says to keep such a window out of
#: primary analysis; with none declared the check cannot run, and it is False.
SECONDS_PER_DAY: int = 86_400

#: Nanoseconds in a calendar day: a ``datetime64[ns]`` difference divided by it
#: counts days. The dense array's day offsets and the label join's
#: (``labeling``) are both counted in it, so a label lands on the day it names.
NS_PER_DAY: int = SECONDS_PER_DAY * NS_PER_S

#: Columns :func:`plan_dense_layout` adds to the block table. ``origin`` is the
#: instant slot ``row_start`` holds (``segments.window_extent``): the block's
#: ``first_date`` at a midnight day start, ``h`` on the day before otherwise.
LAYOUT_COLUMNS: list[str] = [
    "origin", "n_window_days", "epochs_per_day", "n_slots", "row_start", "row_stop",
]


def epochs_per_day(epoch_length_s: int) -> int:
    """Slots one calendar day occupies at a given epoch resolution.

    Parameters
    ----------
    epoch_length_s : int
        Epoch length in seconds. Must divide :data:`SECONDS_PER_DAY` exactly.

    Returns
    -------
    int
        ``86400 // epoch_length_s`` -- 24 at 3600 s, 1440 at 60 s.

    Raises
    ------
    ValueError
        If the resolution does not tile a day. A day that is not a whole
        number of epochs has no fixed slot count, so the day axis stops being
        an integer index and every guarantee in this module dissolves.
    """
    if epoch_length_s <= 0 or SECONDS_PER_DAY % epoch_length_s:
        raise ValueError(
            f"epoch_length_s must divide {SECONDS_PER_DAY} exactly, got {epoch_length_s!r}"
        )
    return SECONDS_PER_DAY // epoch_length_s


def plan_dense_layout(
    blocks: pd.DataFrame, *, epoch_length_s: int, day_start_hour: int
) -> pd.DataFrame:
    """Assign each coverage block a contiguous row range in the dense array.

    Pure arithmetic over the block table -- reads no signal and allocates
    nothing. Call it to size a hydration before paying for one.

    Parameters
    ----------
    blocks : pd.DataFrame
        ``segments.find_coverage_blocks`` output.
    epoch_length_s : int
        Epoch resolution. Required, no default.
    day_start_hour : int
        The hour the payload's days start at, 0 to 23. Required, no default.
        At 0 a block's slots are its calendar days; at ``h`` they are
        the shifted days of ``segments.window_extent``, one more than the
        block's calendar days.

    Returns
    -------
    pd.DataFrame
        ``blocks`` plus :data:`LAYOUT_COLUMNS`. ``row_start``/``row_stop`` are
        half-open bounds into the dense array; ``row_stop`` of the last row is
        its total length. Row order is preserved, so a caller may rely on the
        blocks it passed in coming back in the same order.
    """
    per_day = epochs_per_day(epoch_length_s)
    layout = blocks.copy()
    extent = segments.window_extent(layout, day_start_hour=day_start_hour)
    layout["origin"] = extent["origin"]
    layout["n_window_days"] = extent["n_window_days"]
    n_slots = layout["n_window_days"].to_numpy(dtype=np.int64) * per_day
    layout["epochs_per_day"] = per_day
    layout["n_slots"] = n_slots
    layout["row_stop"] = np.cumsum(n_slots)
    layout["row_start"] = layout["row_stop"] - n_slots
    return layout


def dense_length(layout: pd.DataFrame) -> int:
    """Total slots a layout describes -- the dense array's first dimension."""
    return int(layout["row_stop"].iloc[-1]) if len(layout) else 0


def allocation_bytes(n_slots: int, *, n_channels: int, dtype=np.float32) -> int:
    """Bytes held by ``n_slots`` slots of ``n_channels`` values plus their bool mask.

    The one definition of what a dense array costs in memory: the values at
    ``dtype``'s width and the mask at one byte per element (``np.bool_``).
    :func:`describe_allocation` states it for a layout; ``models/data/arrays``
    prices the windows it gathers with it.
    """
    per_element = np.dtype(dtype).itemsize + np.dtype(np.bool_).itemsize
    return int(n_slots) * int(n_channels) * per_element


def describe_allocation(layout: pd.DataFrame, *, n_channels: int, dtype=np.float32) -> str:
    """A one-line statement of what hydrating this layout will cost.

    Any cohort-scale read states its byte volume up
    front, and a hydration is exactly that. Call this and print it *before*
    :func:`hydrate_epochs`, never after.
    """
    n = dense_length(layout)
    gib = allocation_bytes(n, n_channels=n_channels, dtype=dtype) / 1024**3
    return (
        f"{len(layout):,} blocks -> {n:,} slots x {n_channels} channels "
        f"({np.dtype(dtype).name} values + bool mask) = {gib:.2f} GiB in memory"
    )


def hydrate_epochs(
    epochs: pd.DataFrame,
    layout: pd.DataFrame,
    *,
    channels: list[str],
    epoch_length_s: int,
    values: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    dtype=np.float32,
) -> tuple[np.ndarray, np.ndarray]:
    """Scatter sparse epoch rows into the dense array their layout describes.

    Parameters
    ----------
    epochs : pd.DataFrame
        Canonical epoch rows. May cover any subset of ``layout``'s blocks --
        rows belonging to no block in the layout are ignored, which is what
        makes streaming possible: allocate once against the whole layout, then
        call this per participant batch.
    layout : pd.DataFrame
        :func:`plan_dense_layout` output. Must describe every block the caller
        intends to fill, not merely those in this batch.
    channels : list of str
        Epoch columns to carry, **declared** rather than discovered -- the channel axis is part of the contract with
        ``riseup/models/``, and a cohort-dependent width silently changes what
        a trained model means. Each must be a column of ``epochs``.
    epoch_length_s : int
        Epoch resolution. Required, no default.
    values, mask : np.ndarray, optional
        Pre-allocated destinations, as returned by an earlier call. ``None``
        (default) allocates both for the whole layout.
    dtype : optional
        Value dtype, default ``np.float32``. Think before reaching for
        ``float16``: its 11-bit mantissa is exact only to 2048, and an hourly
        step count exceeds that, so steps would round while a heart rate
        would not.

    Returns
    -------
    tuple of np.ndarray
        ``(values, mask)``, shapes ``(dense_length(layout), len(channels))``.
        ``values`` is NaN wherever nothing was observed; ``mask`` is True
        exactly where a non-null value was written.

        The mask is **per-channel value presence**, deliberately not
        ``wear_flag.fillna(False)``: some All of Us participants carry a
        tracker with no HR sensor and therefore an all-``<NA>`` ``wear_flag``,
        and masking on that would drop every such participant out of
        pre-training entirely. Pass ``wear_flag`` as its own channel and let the model
        decide.

    Raises
    ------
    ValueError
        If a declared channel is absent from ``epochs``, or a supplied
        destination array has the wrong shape.
    """
    per_day = epochs_per_day(epoch_length_s)
    n_rows = dense_length(layout)
    n_channels = len(channels)
    shape = (n_rows, n_channels)

    if values is None:
        values = np.full(shape, np.nan, dtype=dtype)
    elif values.shape != shape:
        raise ValueError(f"values has shape {values.shape}, expected {shape}")
    if mask is None:
        mask = np.zeros(shape, dtype=bool)
    elif mask.shape != shape:
        raise ValueError(f"mask has shape {mask.shape}, expected {shape}")

    if epochs.empty or not n_rows:
        return values, mask

    absent = [c for c in channels if c not in epochs.columns]
    if absent:
        raise ValueError(f"channels not found in epochs: {absent}")

    frame, rows = _dense_rows(epochs, layout, epoch_length_s=epoch_length_s, columns=channels)
    if frame.empty:
        return values, mask

    for index, channel in enumerate(channels):
        column = pd.to_numeric(frame[channel], errors="coerce").to_numpy(dtype=np.float64)
        observed = ~np.isnan(column)
        target = rows[observed]
        values[target, index] = column[observed].astype(dtype, copy=False)
        mask[target, index] = True

    return values, mask


def _dense_rows(
    epochs: pd.DataFrame, layout: pd.DataFrame, *, epoch_length_s: int, columns: list[str]
) -> tuple[pd.DataFrame, np.ndarray]:
    """The epoch rows that land in ``layout``, with ``columns``, and the dense row each lands on.

    The one definition of where a sparse row goes, shared by :func:`hydrate_epochs`
    and :func:`span_mask`: a row belongs to the block of its participant (and
    session, when every block names one) whose calendar days hold its timestamp,
    and lands ``(timestamp - origin) // epoch_length_s`` slots into that block.

    Raises
    ------
    ValueError
        If a row falls inside more than one block.
    """
    # One merge rather than a per-block loop: the block a row belongs to is a
    # join on participant, and the slot within it is arithmetic on the
    # timestamp. A cohort-scale hydration is then vectorised end to end.
    keys = ["participant_id"]
    if "session_id" in epochs.columns and layout["session_id"].notna().all():
        keys.append("session_id")

    frame = epochs[keys + ["timestamp"] + list(columns)].copy()
    # Tag rows BEFORE the merge: the merge is what fans a row out across
    # blocks, so a post-merge id would make every duplicate look unique.
    frame["_row"] = np.arange(len(frame))
    bounds = layout[keys + ["first_date", "last_date", "origin", "row_start"]]
    frame = frame.merge(bounds, on=keys, how="inner")
    empty = np.empty(0, dtype=np.int64)
    if frame.empty:
        return frame, empty

    # A participant may own several blocks, so the merge fans out; keep only
    # the pairing where the timestamp actually falls inside the block. This is
    # also what silently drops rows in a gap that `max_gap_days` refused to
    # bridge -- they belong to no block and must not be written anywhere.
    day = frame["timestamp"].dt.normalize()
    inside = (day >= frame["first_date"]) & (day <= frame["last_date"])
    frame = frame.loc[inside]
    if frame.empty:
        return frame, empty

    # Every epoch row must land in exactly ONE block. Two blocks of the same
    # participant sharing a calendar day -- two sessions on one day, with
    # `respect_sessions=True` -- would otherwise match twice and the second
    # write would silently win, corrupting the values and inflating the mask.
    # Refuse rather than write something plausible.
    duplicated = frame["_row"].duplicated()
    if duplicated.any():
        offending = frame.loc[duplicated, "participant_id"].unique()[:3].tolist()
        raise ValueError(
            f"{int(duplicated.sum())} epoch row(s) fall inside more than one coverage "
            f"block (e.g. participant_id {offending}). Blocks of one participant must "
            "not overlap in calendar days; re-run find_coverage_blocks with "
            "respect_sessions=False, or reconcile the overlapping sessions."
        )

    # The slot is counted from the layout's origin, the instant row_start holds:
    # first_date at a midnight day start, h on the day before otherwise. Block
    # membership above stays on calendar days, as the blocks do.
    elapsed_ns = (
        frame["timestamp"].to_numpy("datetime64[ns]").astype("int64")
        - frame["origin"].to_numpy("datetime64[ns]").astype("int64")
    )
    slot = elapsed_ns // (int(epoch_length_s) * 1_000_000_000)
    return frame, frame["row_start"].to_numpy(dtype=np.int64) + slot


def span_mask(
    epochs: pd.DataFrame,
    layout: pd.DataFrame,
    *,
    epoch_length_s: int,
    span: np.ndarray | None = None,
) -> np.ndarray:
    """Which slots of the dense array lie inside their block's recording span.

    A slot is **in span** when it lies between its block's first epoch row and
    its last, inclusive: inside the stretch the device recorded, whether or not
    a value arrived there. A slot outside it -- the hours before a block's first
    epoch and after its last, which a day starting away from midnight, or a
    partial first or last day, leaves in the array -- records the absence of a
    recording, not a fact about the person. ``mask`` cannot tell the two apart:
    both are NaN there.

    Parameters
    ----------
    epochs : pd.DataFrame
        Canonical epoch rows, as for :func:`hydrate_epochs`; any subset of the
        layout's blocks, so it streams by participant batch as hydration does.
        A block's rows must arrive in one call.
    layout : pd.DataFrame
        :func:`plan_dense_layout` output.
    epoch_length_s : int
        Epoch resolution. Required, no default.
    span : np.ndarray, optional
        A destination from an earlier call, shape ``(dense_length(layout),)``.

    Returns
    -------
    np.ndarray
        ``(dense_length(layout),)`` bool.
    """
    n_rows = dense_length(layout)
    if span is None:
        span = np.zeros(n_rows, dtype=bool)
    elif span.shape != (n_rows,):
        raise ValueError(f"span has shape {span.shape}, expected {(n_rows,)}")
    if epochs.empty or not n_rows:
        return span
    frame, rows = _dense_rows(epochs, layout, epoch_length_s=epoch_length_s, columns=[])
    if not len(rows):
        return span
    # A block is its row_start; its span runs from its first row to its last.
    extent = pd.DataFrame({"block": frame["row_start"].to_numpy(dtype=np.int64), "row": rows})
    extent = extent.groupby("block")["row"].agg(["min", "max"])
    delta = np.zeros(n_rows + 1, dtype=np.int64)
    np.add.at(delta, extent["min"].to_numpy(), 1)
    np.add.at(delta, extent["max"].to_numpy() + 1, -1)
    span |= np.cumsum(delta[:-1]) > 0
    return span


def span_rows(
    spans: pd.DataFrame,
    layout: pd.DataFrame,
    *,
    epoch_length_s: int,
    start_column: str = "window_start",
    end_column: str = "window_end",
) -> pd.DataFrame:
    """Dense row bounds for a set of spans -- the fetch, reduced to two integers.

    This is the arithmetic the whole design rests on, and it is deliberately
    generic over which span is asked for: pass ``window_start``/``window_end``
    for a model's input, ``target_start``/``target_end`` for its forecasting
    target. One enumeration, two questions.

    Parameters
    ----------
    spans : pd.DataFrame
        Rows carrying ``participant_id``, ``block_id`` and the two named date
        columns -- ``segments.enumerate_windows`` output, or a subset of it.
    layout : pd.DataFrame
        :func:`plan_dense_layout` output.
    epoch_length_s : int
        Epoch resolution. Required, no default.
    start_column, end_column : str, optional
        Which span to resolve. Defaults resolve the input window.

    Returns
    -------
    pd.DataFrame
        ``row_start`` and ``row_stop``, half-open, aligned to ``spans``' own
        index. Both are ``<NA>`` where the span is null (a window with no
        target) or falls outside its block.

    Notes
    -----
    A span's bounds are counted in epochs from the layout's ``origin``, so a
    window enumerated at the layout's day start hour lands on whole days of
    the payload. A bound between two epoch starts rounds down to the epoch
    holding it.
    """
    epochs_per_day(epoch_length_s)  # refuses a resolution that does not tile a day
    epoch_ns = int(epoch_length_s) * NS_PER_S
    bounds = layout[["participant_id", "block_id", "origin", "row_start", "row_stop"]]
    merged = spans[["participant_id", "block_id", start_column, end_column]].merge(
        bounds, on=["participant_id", "block_id"], how="left"
    )

    origin = merged["origin"].to_numpy("datetime64[ns]").astype("int64")
    start_slots = (merged[start_column].to_numpy("datetime64[ns]").astype("int64") - origin) // epoch_ns
    end_slots = (merged[end_column].to_numpy("datetime64[ns]").astype("int64") - origin) // epoch_ns

    base = merged["row_start"].to_numpy(dtype="float64")
    row_start = base + start_slots
    row_stop = base + end_slots

    # A null span (no target requested) and a span outside its block are both
    # "no rows", and neither may quietly return a plausible-looking slice.
    valid = (
        merged[start_column].notna().to_numpy()
        & merged[end_column].notna().to_numpy()
        & (row_start >= base)
        & (row_stop <= merged["row_stop"].to_numpy(dtype="float64"))
    )
    result = pd.DataFrame(
        {
            "row_start": pd.array(np.where(valid, row_start, np.nan), dtype="Int64"),
            "row_stop": pd.array(np.where(valid, row_stop, np.nan), dtype="Int64"),
        },
        index=spans.index,
    )
    return result
