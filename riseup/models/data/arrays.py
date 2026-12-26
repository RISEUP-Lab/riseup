"""The units' hourly data as arrays -- the input of every array model.

A **unit** (``models/tasks/units.py``) is a span of *L* whole days of one
person. An **array model** (``models/supervised/``) reads a unit not as a row of
named features but as its data, slot by slot: ``(L, epochs_per_day, channels)``
values plus a same-shape **mask** saying which slots hold a measurement. On a
store of hourly tracker summaries that is ``(7, 24, 2)`` -- seven days, twenty-four hours, ``steps`` and
``hr_avg``. This module turns a units table into those arrays.

Three steps, in this order:

1. **Price, then refuse or proceed.** The epochs read is priced from the shards
   holding the units' participants and refused above the byte budget, as every
   priced read is (``io/budget``); the memory the arrays will hold is priced with
   ``dense.allocation_bytes`` and refused above :data:`MEMORY_LIMIT_BYTES`
   (:class:`MemoryLimitExceeded`), and, below it, a warning is printed where it
   is close to the memory this computer has (``io.processes.memory_warning``):
   the ceiling is fixed, and a laptop may have less to give.
   Nothing is read before both answers are yes. A cohort-scale hydration does not
   fit a typical cloud workspace's memory, so this in-memory path is for a
   round's units, not for a cohort.
2. **Hydrate.** The sparse ``epochs`` rows are scattered into a dense array
   (``windowing/dense.hydrate_epochs``), one shard at a time, and each unit's
   window is sliced out of it (``dense.span_rows``). A slot the source never
   reported is ``mask=False`` with value ``0``: the zero is a fill, and the mask
   beside it says so.
3. **Standardise** (optional here). Per channel, a transform (``log1p`` for
   ``steps``) then a z-score, applied to observed slots only. The statistics are
   **fitted per round on the fit folds' units only** (:func:`fit_normalisation`,
   then :func:`standardise`) -- reading no label, so no leakage -- and recorded
   with the inputs. Precomputed statistics may be given instead. The root's
   ``normalisation/`` files are deliberately not used: they are fitted on the
   ``pretrain_fit`` set, and a cohort whose people are all in
   ``pretrain_held_out`` has none.

Two levels
----------
- ``level="unit"``: one array per unit, ``values`` of shape
  ``(n_units, L, epochs_per_day, C)``, row *i* being ``units.iloc[i]``.
- ``level="sequence"``: one array per **sequence** -- a person's units within
  one coverage block, in time order -- of shape
  ``(n_sequences, max_units, L, epochs_per_day, C)``, padded at the end, with a
  ``unit_mask`` (``(n_sequences, max_units)``, ``False`` on padding) and each
  unit's ``day_offset`` from the sequence's first unit. The coverage block here
  is drawn with its **own** gap budget, ``sequence_max_gap_days`` (default
  ``reader.DEFAULT_MAX_GAP_DAYS``, 7, the DL path's), not the unit grid's: a
  budget of 1 would cut a multi-year record into many short sequences. Days in
  a sequence that hold no unit (a hole, or days of no eligible unit) are not
  tokens at all; the day offsets say where each unit lies, so a model sees the
  hole as a jump in position. ``members`` lists, per sequence, the ordered unit
  keys it holds, so a sequence's prediction maps back to its units.

A matched units table lists a control's unit once per matched set. The unit
level keeps those rows (row *i* is still ``units.iloc[i]``); the sequence level
counts each window once.
"""

from __future__ import annotations

import dataclasses
import typing as t
import warnings

# isort: off
from riseup.models import openmp

openmp.load_torch_first()  # before riseup.preprocessing, which loads skdh
# isort: on

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from riseup.models.data import normalise
from riseup.models.data.memory import MEMORY_LIMIT_BYTES  # defined there, so reading it loads no torch
from riseup.models.data.reader import DEFAULT_MAX_GAP_DAYS
from riseup.models.tasks import support
from riseup.models.tasks import units as task_units
from riseup.models import schema as models_schema
from riseup.preprocessing import schema
from riseup.preprocessing.io import budget, canonical, paths, processes
from riseup.preprocessing.windowing import dense, segments
from riseup.preprocessing.windowing.features.circadian import cosinor

__all__ = [
    "LEVELS",
    "MEMORY_LIMIT_BYTES",
    "UNIT_KEY",
    "ArrayInputs",
    "MemoryLimitExceeded",
    "assemble",
    "attach_targets",
    "fit_normalisation",
    "price_memory",
    "price_units",
    "standardise",
]

#: The two levels an array model scores at.
LEVELS: tuple[str, ...] = ("unit", "sequence")

#: A unit's key in a units table, without the matched analysis's ``set_id``.
UNIT_KEY: list[str] = list(models_schema.UNIT_KEY)



class MemoryLimitExceeded(processes.MemoryCeiling):
    """The arrays would hold more than the memory ceiling (:func:`price_memory`): a refusal before anything is read,
    naming what would fit, not the computer running out (``io.processes.MemoryCeiling``, a ``MemoryError``).

    Attributes
    ----------
    n_bytes, limit : int or None
        What the arrays would hold, and the ceiling, in bytes.
    statement : str or None
        :func:`price_memory`'s statement of the price, for a caller that words the refusal its own way.
    """

    def __init__(self, message: str, *, n_bytes: int | None = None, limit: int | None = None,
                 statement: str | None = None) -> None:
        super().__init__(message)
        self.n_bytes, self.limit, self.statement = n_bytes, limit, statement


#: Value dtype of the arrays. float32: an hourly step count is exact in it.
VALUE_DTYPE = np.float32

_ONE_DAY = pd.Timedelta(1, "D")
_GATHER_CHUNK = 4096


@dataclasses.dataclass(frozen=True, eq=False)
class ArrayInputs:
    """Units as arrays, with what decided them.

    Attributes
    ----------
    level : str
        ``"unit"`` or ``"sequence"``.
    values : numpy.ndarray
        float32. ``(n, L, epochs_per_day, C)`` at the unit level,
        ``(n, max_units, L, epochs_per_day, C)`` at the sequence level. ``0``
        wherever ``mask`` is False.
    mask : numpy.ndarray
        bool, the shape of ``values``: True exactly where a measurement exists.
    index : pandas.DataFrame
        One row per array row. Unit level: the units table's rows, in order and
        with its index. Sequence level: ``participant_id``, ``block_id``,
        ``window_start`` (of the first unit), ``window_end`` (of the last),
        ``n_units``, ``outer_fold`` and ``session_id`` (where the units carry
        them; a block's units share one session), and ``target`` where the units
        carry it (:func:`attach_targets` adds it to the fit side's pieces).
    channels : tuple of str
        The channel axis, in order.
    epoch_length_s, window_len : int
        Slot length in seconds; *L* in days.
    normalisation : dict or None
        ``None`` for native units; else ``{"statistics": ChannelTransform state,
        "fitted_on": counts or None}``.
    unit_mask, day_offset : numpy.ndarray or None
        Sequence level only: ``(n, max_units)`` bool (False on padding) and
        int64 days from the sequence's first unit start (0 on padding).
    members : pandas.DataFrame or None
        Sequence level only: one row per (``sequence``, ``position``) with the
        unit key and ``block_id``, in sequence then time order.
    sequence_max_gap_days : int or None
        Sequence level only: the gap budget that drew the sequences' blocks.
    allocation : str
        The priced statement of what the call held in memory.
    """

    level: str
    values: np.ndarray
    mask: np.ndarray
    index: pd.DataFrame
    channels: tuple[str, ...]
    epoch_length_s: int
    window_len: int
    normalisation: dict | None = None
    unit_mask: np.ndarray | None = None
    day_offset: np.ndarray | None = None
    members: pd.DataFrame | None = None
    sequence_max_gap_days: int | None = None
    allocation: str = ""

    def __len__(self) -> int:
        return int(self.values.shape[0])

    @property
    def epochs_per_day(self) -> int:
        return dense.epochs_per_day(self.epoch_length_s)

    def model_inputs(self) -> dict[str, np.ndarray]:
        """Keyword arguments for a model's ``fit`` / ``predict_proba``.

        ``values`` and ``mask``; at the sequence level also ``unit_mask`` and
        ``day_offset``.
        """
        out = {"values": self.values, "mask": self.mask}
        if self.level == "sequence":
            out.update(unit_mask=self.unit_mask, day_offset=self.day_offset)
        return out

    def take(self, positions: t.Sequence[int] | np.ndarray) -> "ArrayInputs":
        """The rows at integer ``positions``, in that order (arrays are copied)."""
        positions = np.asarray(positions, dtype=np.int64)
        members = None
        if self.members is not None:
            keep = self.members.loc[self.members["sequence"].isin(positions)].copy()
            renumber = {int(old): new for new, old in enumerate(positions)}
            keep["sequence"] = keep["sequence"].map(renumber).astype("int64")
            members = keep.sort_values(["sequence", "position"]).reset_index(drop=True)
        return dataclasses.replace(
            self,
            values=self.values[positions],
            mask=self.mask[positions],
            index=self.index.iloc[positions],
            unit_mask=None if self.unit_mask is None else self.unit_mask[positions],
            day_offset=None if self.day_offset is None else self.day_offset[positions],
            members=members,
        )

    def record(self) -> dict[str, t.Any]:
        """What a run records of its inputs: shapes, settings and statistics, no participant."""
        observed = (self.mask if self.unit_mask is None else self.mask[self.unit_mask]).reshape(
            -1, len(self.channels))
        return {
            "level": self.level,
            "shape": list(self.values.shape),
            "channels": list(self.channels),
            "epoch_length_s": int(self.epoch_length_s),
            "window_len": int(self.window_len),
            "observed_fraction": {
                c: float(observed[:, i].mean()) if len(observed) else None
                for i, c in enumerate(self.channels)
            },
            "normalisation": self.normalisation,
            "sequence_max_gap_days": self.sequence_max_gap_days,
            "allocation": self.allocation,
        }


# --- pricing ---------------------------------------------------------------------


def price_memory(
    *,
    n_dense_slots: int,
    n_gathered_slots: int,
    n_channels: int,
    memory_limit_bytes: int | None = None,
    warn_near: bool = True,
) -> tuple[int, str]:
    """The bytes the arrays will hold, and a refusal above the limit.

    Parameters
    ----------
    n_dense_slots : int
        Slots of the dense hydration (``dense.dense_length`` of its layout).
    n_gathered_slots : int
        Slots of the output arrays (rows x ``L`` x ``epochs_per_day``).
    n_channels : int
    memory_limit_bytes : int, optional
        Default :data:`MEMORY_LIMIT_BYTES`, read at call time.
    warn_near : bool
        Warn where the arrays are close to the memory the process may use (below); a caller pricing several sets
        warns once itself, for the largest.

    Returns
    -------
    tuple
        ``(bytes, statement)``.

    Raises
    ------
    MemoryLimitExceeded
        Above the limit, naming what would fit.

    Warns
    -----
    RuntimeWarning
        Below the limit, where the arrays are close to the memory this computer
        (or its container) lets a process use (``io.processes.memory_warning``):
        a warning, never a refusal.
    """
    limit = MEMORY_LIMIT_BYTES if memory_limit_bytes is None else int(memory_limit_bytes)
    hydration = dense.allocation_bytes(n_dense_slots, n_channels=n_channels, dtype=VALUE_DTYPE)
    gathered = dense.allocation_bytes(n_gathered_slots, n_channels=n_channels, dtype=VALUE_DTYPE)
    total = hydration + gathered
    statement = (
        f"{n_dense_slots:,} dense slots ({budget.human(hydration)}) + {n_gathered_slots:,} gathered "
        f"slots ({budget.human(gathered)}) x {n_channels} channels = {budget.human(total)} in memory"
    )
    if total > limit:
        raise MemoryLimitExceeded(
            f"assembling these arrays would hold {statement}, above the limit of {budget.human(limit)}. "
            "Assemble fewer units at a time (a round's units, a shard's participants), or raise "
            "the ceiling if the machine has the room (--memory-limit-gib on riseup.run.experiment and "
            "riseup.run.explain; riseup.experiments.ExperimentOptions(memory_limit_gib=...) for "
            "riseup.experiments.run).",
            n_bytes=int(total), limit=int(limit), statement=statement,
        )
    close = processes.memory_warning(total, what="assembling these arrays") if warn_near else None
    if close is not None:
        warnings.warn(close, RuntimeWarning, stacklevel=2)
    return total, statement


def _price_read(
    root, participant_ids: list[str], *, epoch_length_s: int, filesystem, byte_budget, force_full_read
) -> tuple[pd.DataFrame | None, list[int], str]:
    """The shard index, the shards holding these participants and a statement of the read, once the budget allows it."""
    index = canonical.read_shard_index(root, "epochs", epoch_length_s=epoch_length_s, filesystem=filesystem)
    if index is None:
        estimated = budget.table_bytes(root, table="epochs", filesystem=filesystem, epoch_length_s=epoch_length_s)
        shards: list[int] = []
    else:
        index = index.assign(participant_id=index["participant_id"].astype(str))
        held = set(index["participant_id"])
        absent = sorted(set(participant_ids) - held)
        if absent:
            raise ValueError(
                f"{len(absent):,} unit participant(s) have no epochs in this store "
                "(the units and the store do not belong together)"
            )
        shards = sorted(
            int(s) for s in index.loc[index["participant_id"].isin(set(participant_ids)), "shard_idx"].unique()
        )
        estimated = budget.estimate_read_bytes(
            root, n_selected=len(shards), n_total=int(index["shard_idx"].nunique()),
            table="epochs", filesystem=filesystem, epoch_length_s=epoch_length_s)
    message = budget.refusal(
        estimated, force=force_full_read, budget=byte_budget,
        hint="assemble fewer units (one round's, or a sample of participants) at a time",
        root=root,
    )
    if message is not None:
        raise budget.OverBudget(message)
    volume = "unpriced (forced)" if estimated is None else f"~{budget.human(estimated)}"
    where = "the single-file table" if index is None else f"{len(shards)} shard(s)"
    return index, shards, f"epochs read {volume} from {where}"


# --- the hydration ---------------------------------------------------------------


def _windows(units: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, int]:
    """Each distinct window once, the window of every unit row, and *L*."""
    missing = [c for c in UNIT_KEY if c not in units.columns]
    if missing:
        raise ValueError(f"the units table has no column(s) {missing}")
    keys = units[UNIT_KEY].reset_index(drop=True)
    keys = keys.astype({schema.PARTICIPANT_ID_COLUMN: str})
    lengths = (keys["window_end"] - keys["window_start"]).dt.days.unique()
    if len(lengths) != 1 or lengths[0] < 1:
        raise ValueError(f"every unit must span the same whole number of days, found {sorted(lengths)}")
    windows = keys.drop_duplicates().sort_values(UNIT_KEY).reset_index(drop=True)
    windows["window"] = np.arange(len(windows), dtype=np.int64)
    of_row = keys.merge(windows, on=UNIT_KEY, how="left")["window"].to_numpy(dtype=np.int64)
    return windows, of_row, int(lengths[0])


def _pseudo_blocks(windows: pd.DataFrame) -> pd.DataFrame:
    """Each person's windows merged into non-overlapping day runs: the blocks the hydration lays out.

    Overlapping or abutting windows share one run, so no epoch row falls in two
    blocks (``dense.hydrate_epochs`` refuses that) and no day is hydrated twice.
    """
    pid = schema.PARTICIPANT_ID_COLUMN
    frame = windows.sort_values([pid, "window_start"]).reset_index(drop=True)
    reach = frame.groupby(pid, sort=False)["window_end"].cummax()
    previous = reach.groupby(frame[pid], sort=False).shift(1)
    starts = previous.isna() | (frame["window_start"] > previous)
    frame["block_id"] = starts.astype(int).groupby(frame[pid], sort=False).cumsum() - 1
    blocks = frame.groupby([pid, "block_id"], sort=True).agg(
        first_date=("window_start", "min"), end=("window_end", "max")).reset_index()
    blocks["last_date"] = blocks["end"] - _ONE_DAY
    blocks["n_days"] = (blocks["end"] - blocks["first_date"]).dt.days.astype("int64")
    blocks["session_id"] = pd.Series(pd.NA, index=blocks.index, dtype="string")
    blocks = blocks.drop(columns="end")
    windows = windows.merge(
        frame[[pid, "window_start", "window_end", "block_id"]], on=UNIT_KEY, how="left")
    return blocks, windows


def _hydrate(
    root, windows: pd.DataFrame, *, channels: list[str], epoch_length_s: int, window_len: int,
    index: pd.DataFrame | None, shards: list[int], filesystem, progress: bool,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """The dense array of the windows' days, and each window's first dense row.

    Only ``timestamp`` and the channels are read where the schema declares every channel and the epochs table's
    first file holds it; otherwise every column, so a column of the user's own in the table is a channel as any
    other, and a channel the table lacks is refused here, naming it."""
    present = canonical.epoch_table_columns(root, epoch_length_s, filesystem=filesystem) or []
    columns = (["timestamp", *channels]
               if all(c in schema.EPOCH_DTYPES and c in present for c in channels) else None)
    blocks, windows = _pseudo_blocks(windows)
    layout = dense.plan_dense_layout(blocks, epoch_length_s=epoch_length_s, day_start_hour=0)
    values = np.full((dense.dense_length(layout), len(channels)), np.nan, dtype=VALUE_DTYPE)
    mask = np.zeros(values.shape, dtype=bool)
    wanted = set(windows[schema.PARTICIPANT_ID_COLUMN])
    batches = (
        [sorted(wanted)] if index is None else
        [sorted(set(index.loc[index["shard_idx"] == s, "participant_id"]) & wanted) for s in shards]
    )
    for members in tqdm(batches, desc="hydrating units", unit="shard", disable=not progress):
        epochs = canonical.read_canonical_tables(
            root, tables=["epochs"], epoch_length_s=epoch_length_s, participant_ids=members,
            require_complete=True, filesystem=filesystem, progress=False, columns=columns,
        )["epochs"]
        if epochs.empty:
            continue
        keep = [schema.PARTICIPANT_ID_COLUMN, "timestamp", *channels]
        missing = [c for c in channels if c not in epochs.columns]
        if missing:
            raise ValueError(f"channels not found in epochs: {missing}")
        dense.hydrate_epochs(
            epochs[keep], layout, channels=channels, epoch_length_s=epoch_length_s,
            values=values, mask=mask, dtype=VALUE_DTYPE)
    rows = dense.span_rows(windows, layout, epoch_length_s=epoch_length_s)
    if rows["row_start"].isna().any():  # unreachable: every window is inside its own run
        raise AssertionError("a window fell outside the layout built from it")
    windows = windows.assign(row_start=rows["row_start"].to_numpy(dtype=np.int64))
    return values, mask, windows


def _gather(values, mask, row_starts: np.ndarray, *, n_slots: int, out_values, out_mask) -> None:
    """Copy each window's ``n_slots`` dense rows into the flat output, in chunks; fill unobserved with 0."""
    offsets = np.arange(n_slots, dtype=np.int64)
    for begin in range(0, len(row_starts), _GATHER_CHUNK):
        chunk = row_starts[begin:begin + _GATHER_CHUNK]
        rows = chunk[:, None] + offsets[None, :]
        observed = mask[rows]
        out_mask[begin:begin + len(chunk)] = observed
        out_values[begin:begin + len(chunk)] = np.where(observed, values[rows], 0.0)


# --- sequences -------------------------------------------------------------------


def _sequence_blocks(
    root, windows: pd.DataFrame, *, epoch_length_s: int, sequence_max_gap_days: int,
    filesystem, byte_budget, force_full_read,
) -> pd.DataFrame:
    """Each window's coverage block under ``sequence_max_gap_days``."""
    pid = schema.PARTICIPANT_ID_COLUMN
    coverage = support.read_coverage(
        root, epoch_length_s, participant_ids=sorted(set(windows[pid])), filesystem=filesystem,
        byte_budget=byte_budget, force_full_read=force_full_read)
    blocks = segments.find_coverage_blocks(
        coverage[[pid, schema.SESSION_COLUMN, "date"]],
        max_gap_days=sequence_max_gap_days,
        respect_sessions=task_units.RESPECT_SESSIONS,
        deployment_regime=canonical.dataset_deployment_regime(root, filesystem=filesystem),
    )
    blocks = blocks.astype({pid: str})
    paired = windows.merge(blocks[[pid, "block_id", "first_date", "last_date"]], on=pid, how="left")
    inside = (paired["window_start"] >= paired["first_date"]) & (
        paired["window_end"] - _ONE_DAY <= paired["last_date"])
    paired = paired.loc[inside.fillna(False).to_numpy(dtype=bool)]
    counts = paired.groupby("window").size().reindex(windows["window"], fill_value=0)
    if (counts != 1).any():
        raise ValueError(
            f"{int((counts == 0).sum()):,} unit(s) lie in no coverage block and "
            f"{int((counts > 1).sum()):,} in several, under sequence_max_gap_days="
            f"{sequence_max_gap_days}; it must be at least the unit grid's gap budget, and the units must "
            "come from this store")
    return windows.merge(paired[["window", "block_id"]], on="window", how="left")


def _constant_per(frame: pd.DataFrame, by: str, column: str) -> pd.Series:
    """``column``'s one value per ``by`` group (a sequence), refusing a group holding several.

    A sequence is a person's units in one coverage block, and a block never
    crosses a session, so it lies inside one scoring key at every level built
    (``models.schema.scoring_key``): a ``target`` constant per scoring key
    (``tasks.units``' one-class rule) is constant per sequence. For ``target``
    it runs on the fit and tuning units only (:func:`attach_targets`): a
    predicted sequence never carries one.

    Whatever the column's dtype (a class, a value task's number), a missing
    value is skipped, and a group holding none gives a missing value.
    """
    grouped = frame.groupby(by, sort=True)[column]
    several = grouped.nunique(dropna=True) > 1
    if several.any():
        raise ValueError(
            f"{int(several.sum()):,} sequence(s) hold units of several {column} values. A "
            "sequence takes one value; score this task with unit-level rungs, or draw shorter blocks "
            "(a smaller sequence_max_gap_days)")
    return grouped.first()


def attach_targets(inputs: "ArrayInputs", units: pd.DataFrame, *, columns: t.Sequence[str]) -> "ArrayInputs":
    """``inputs`` with ``columns`` (target columns, and ``occasion_id`` when carried) of ``units`` added to its index.

    The fit side's view.

    The arrays are assembled over observation columns only, the predicted units
    with the rest; the fit and tuning pieces then get their
    targets here. Unit level: joined on the unit key, row by row. Sequence
    level: each sequence's one value over its member units
    (:func:`_constant_per`).

    Raises
    ------
    ValueError
        A row (a sequence's member) with no unit in ``units``, or a sequence
        whose units hold several values.
    """
    pid = schema.PARTICIPANT_ID_COLUMN
    columns = list(columns)
    source = units[UNIT_KEY + columns].astype({pid: str}).drop_duplicates(UNIT_KEY)
    if inputs.level == "unit":
        keyed = inputs.index[UNIT_KEY].astype({pid: str}).reset_index(drop=True).merge(
            source, on=UNIT_KEY, how="left", validate="many_to_one", indicator=True)
        if (keyed["_merge"] != "both").any():
            raise ValueError(f"{int((keyed['_merge'] != 'both').sum())} array row(s) have no unit to take a target from")
        index = inputs.index.copy()
        for column in columns:
            index[column] = keyed[column].astype(units[column].dtype).to_numpy()
        return dataclasses.replace(inputs, index=index)
    members = inputs.members.astype({pid: str}).merge(source, on=UNIT_KEY, how="left", validate="many_to_one",
                                                      indicator=True)
    if (members["_merge"] != "both").any():
        raise ValueError(f"{int((members['_merge'] != 'both').sum())} sequence member(s) have no unit to take a "
                         "target from")
    index = inputs.index.copy()
    for column in columns:
        values = _constant_per(members, "sequence", column).reindex(range(len(index)))
        index[column] = pd.array(values.to_numpy(), dtype=units[column].dtype)
    return dataclasses.replace(inputs, index=index)


# --- the layout, priced before anything is read -----------------------------------


def _checked(level: str, sequence_max_gap_days: int | None, channels: t.Sequence[str]) -> list[str]:
    """The channels, once the level, its gap budget and the channels are a request :func:`assemble` takes."""
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}, got {level!r}")
    if level == "unit" and sequence_max_gap_days is not None:
        raise ValueError("sequence_max_gap_days belongs to the sequence level")
    channels = list(channels)
    if not channels:
        raise ValueError("channels must name at least one epoch column")
    return channels


@dataclasses.dataclass(frozen=True, eq=False)
class _Layout:
    """What an assembly lays out before it reads an epoch: each distinct window (at the sequence level with its
    sequence and position), the window of every unit row, *L*, the slots per day, the sequences' gap budget, and the
    slots of the dense hydration and of the output arrays (what :func:`price_memory` prices)."""

    windows: pd.DataFrame
    of_row: np.ndarray
    window_len: int
    per_day: int
    gap: int | None
    n_sequences: int
    max_units: int
    n_dense_slots: int
    n_gathered_slots: int


def _layout(units: pd.DataFrame, root, *, epoch_length_s: int, level: str, sequence_max_gap_days: int | None,
            filesystem, byte_budget, force_full_read) -> _Layout:
    """The layout of :func:`assemble`'s arrays over ``units``: from the units alone at the unit level; at the sequence
    level the coverage blocks are read too (priced), as the sequences are drawn from them."""
    per_day = dense.epochs_per_day(epoch_length_s)
    windows, of_row, window_len = _windows(units)
    n_slots = window_len * per_day
    pid = schema.PARTICIPANT_ID_COLUMN
    n_sequences = max_units = 0
    if level == "sequence":
        gap = DEFAULT_MAX_GAP_DAYS if sequence_max_gap_days is None else int(sequence_max_gap_days)
        if gap < 0:
            raise ValueError(f"sequence_max_gap_days must be non-negative, got {gap}")
        windows = _sequence_blocks(
            root, windows, epoch_length_s=epoch_length_s, sequence_max_gap_days=gap,
            filesystem=filesystem, byte_budget=byte_budget, force_full_read=force_full_read)
        windows = windows.sort_values([pid, "block_id", "window_start"]).reset_index(drop=True)
        group = windows.groupby([pid, "block_id"], sort=False)
        windows["sequence"] = group.ngroup().astype("int64")
        windows["position"] = group.cumcount().astype("int64")
        n_sequences = int(windows["sequence"].max()) + 1 if len(windows) else 0
        max_units = int(windows["position"].max()) + 1 if len(windows) else 0
        n_gathered = n_sequences * max_units * n_slots
    else:
        gap = None
        n_gathered = len(of_row) * n_slots
    blocks, _ = _pseudo_blocks(windows[UNIT_KEY + ["window"]])
    return _Layout(windows=windows, of_row=of_row, window_len=window_len, per_day=per_day, gap=gap,
                   n_sequences=n_sequences, max_units=max_units,
                   n_dense_slots=int(blocks["n_days"].sum()) * per_day, n_gathered_slots=int(n_gathered))


def price_units(
    units: pd.DataFrame,
    root: paths.StorePath,
    *,
    channels: t.Sequence[str],
    epoch_length_s: int,
    level: str,
    sequence_max_gap_days: int | None = None,
    filesystem=None,
    byte_budget: int | None = None,
    force_full_read: bool = False,
    memory_limit_bytes: int | None = None,
    warn_near: bool = True,
) -> tuple[int, str, int]:
    """The memory :func:`assemble` would hold for ``units``, priced as it prices it, without reading an epoch.

    The same layout and the same :func:`price_memory` as :func:`assemble`, so a planner (an explanation's, for the
    largest round it will read) refuses before anything is computed what :func:`assemble` would refuse when it is
    reached. The parameters are :func:`assemble`'s, and ``warn_near`` :func:`price_memory`'s.

    The price is of the arrays alone, the quantity the limit bounds: what reads them can hold more. The third
    value, the gathered arrays' bytes (values and mask), is what a copy of them would add.

    Returns
    -------
    tuple
        ``(bytes, statement, gathered bytes)``: the first two as :func:`price_memory` returns them.

    Raises
    ------
    MemoryLimitExceeded
        Above ``memory_limit_bytes`` (a ``MemoryError``).
    ValueError
        As :func:`assemble` refuses the units or the level; the coverage read over the byte budget (the sequence
        level).
    """
    channels = _checked(level, sequence_max_gap_days, channels)
    layout = _layout(units, root, epoch_length_s=epoch_length_s, level=level,
                     sequence_max_gap_days=sequence_max_gap_days, filesystem=filesystem, byte_budget=byte_budget,
                     force_full_read=force_full_read)
    n_bytes, statement = price_memory(n_dense_slots=layout.n_dense_slots, n_gathered_slots=layout.n_gathered_slots,
                                      n_channels=len(channels), memory_limit_bytes=memory_limit_bytes,
                                      warn_near=warn_near)
    return n_bytes, statement, dense.allocation_bytes(layout.n_gathered_slots, n_channels=len(channels),
                                                      dtype=VALUE_DTYPE)


# --- the entry point -------------------------------------------------------------


def assemble(
    units: pd.DataFrame,
    root: paths.StorePath,
    *,
    channels: t.Sequence[str],
    epoch_length_s: int,
    level: str,
    normalisation: normalise.ChannelTransform | None = None,
    sequence_max_gap_days: int | None = None,
    filesystem=None,
    byte_budget: int | None = None,
    force_full_read: bool = False,
    memory_limit_bytes: int | None = None,
    progress: bool = True,
) -> ArrayInputs:
    """Hydrate the units' windows into arrays (module docstring).

    Parameters
    ----------
    units : pandas.DataFrame
        A units table (``tasks.units.UNITS_COLUMNS``) or any frame with
        ``participant_id``, ``window_start``, ``window_end``; every unit the
        same length. ``target`` and ``outer_fold`` are carried where present.
    root : Path or str
        The dataset root the units were built from.
    channels : sequence of str
        Epoch columns, in order: the channel axis, declared.
    epoch_length_s : int
        The resolution to read (the task spec's ``unit.epoch_length_s``).
    level : {"unit", "sequence"}
    normalisation : ChannelTransform, optional
        Precomputed statistics to standardise with. ``None`` (default) returns
        native units, for :func:`fit_normalisation` / :func:`standardise` per
        round.
    sequence_max_gap_days : int, optional
        Sequence level only: the gap budget drawing the sequences' coverage
        blocks. Default :data:`reader.DEFAULT_MAX_GAP_DAYS`. Recorded.
    filesystem, byte_budget, force_full_read
        As for every priced read; the epochs read (and, at the sequence level,
        the coverage read) is refused above the budget.
    memory_limit_bytes : int, optional
        Refuse above it (:func:`price_memory`). Default :data:`MEMORY_LIMIT_BYTES`.
    progress : bool
        A progress bar over the shards read.

    Returns
    -------
    ArrayInputs

    Raises
    ------
    ValueError
        An unknown level, units of several lengths, a participant with no
        epochs, a read over the byte budget, a unit in no sequence block.
    MemoryLimitExceeded
        Arrays above the memory limit (a ``MemoryError``).
    """
    channels = _checked(level, sequence_max_gap_days, channels)
    layout = _layout(units, root, epoch_length_s=epoch_length_s, level=level,
                     sequence_max_gap_days=sequence_max_gap_days, filesystem=filesystem, byte_budget=byte_budget,
                     force_full_read=force_full_read)
    windows, of_row, window_len, per_day = layout.windows, layout.of_row, layout.window_len, layout.per_day
    gap, n_sequences, max_units = layout.gap, layout.n_sequences, layout.max_units
    n_slots = window_len * per_day
    pid = schema.PARTICIPANT_ID_COLUMN

    _, statement = price_memory(
        n_dense_slots=layout.n_dense_slots, n_gathered_slots=layout.n_gathered_slots,
        n_channels=len(channels), memory_limit_bytes=memory_limit_bytes)
    index, shards, read_statement = _price_read(
        root, sorted(set(windows[pid])), epoch_length_s=epoch_length_s, filesystem=filesystem,
        byte_budget=byte_budget, force_full_read=force_full_read)
    statement = f"{read_statement}; {statement}"

    dense_values, dense_mask, hydrated = _hydrate(
        root, windows[UNIT_KEY + ["window"]], channels=channels, epoch_length_s=epoch_length_s,
        window_len=window_len, index=index, shards=shards, filesystem=filesystem, progress=progress)
    start_of = hydrated.set_index("window")["row_start"]
    n_channels = len(channels)

    if level == "unit":
        out_values = np.zeros((len(of_row), n_slots, n_channels), dtype=VALUE_DTYPE)
        out_mask = np.zeros(out_values.shape, dtype=bool)
        _gather(dense_values, dense_mask, start_of.loc[of_row].to_numpy(dtype=np.int64),
                n_slots=n_slots, out_values=out_values, out_mask=out_mask)
        del dense_values, dense_mask
        shape = (len(of_row), window_len, per_day, n_channels)
        inputs = ArrayInputs(
            level=level, values=out_values.reshape(shape), mask=out_mask.reshape(shape),
            index=units.copy(), channels=tuple(channels), epoch_length_s=int(epoch_length_s),
            window_len=window_len, allocation=statement)
    else:
        flat = (windows["sequence"] * max_units + windows["position"]).to_numpy(dtype=np.int64)
        out_values = np.zeros((n_sequences * max_units, n_slots, n_channels), dtype=VALUE_DTYPE)
        out_mask = np.zeros(out_values.shape, dtype=bool)
        staged_values = np.zeros((min(len(flat), _GATHER_CHUNK), n_slots, n_channels), dtype=VALUE_DTYPE)
        staged_mask = np.zeros(staged_values.shape, dtype=bool)
        starts = start_of.loc[windows["window"]].to_numpy(dtype=np.int64)
        for begin in range(0, len(flat), _GATHER_CHUNK):
            stop = min(begin + _GATHER_CHUNK, len(flat))
            k = stop - begin
            _gather(dense_values, dense_mask, starts[begin:stop], n_slots=n_slots,
                    out_values=staged_values[:k], out_mask=staged_mask[:k])
            out_values[flat[begin:stop]] = staged_values[:k]
            out_mask[flat[begin:stop]] = staged_mask[:k]
        del dense_values, dense_mask
        unit_mask = np.zeros(n_sequences * max_units, dtype=bool)
        unit_mask[flat] = True
        first = windows.groupby("sequence")["window_start"].transform("min")
        day_offset = np.zeros(n_sequences * max_units, dtype=np.int64)
        day_offset[flat] = (windows["window_start"] - first).dt.days.to_numpy(dtype=np.int64)

        unit_rows = units.reset_index(drop=True).astype({pid: str})
        # A sequence carries its person's fold and its block's session (one per block),
        # and a target only where the units carry one (never a predicted unit's).
        carried = [c for c in ("target", "outer_fold", schema.SESSION_COLUMN) if c in unit_rows.columns]
        attached = windows.merge(unit_rows[UNIT_KEY + carried], on=UNIT_KEY, how="left")
        index_frame = windows.groupby("sequence", sort=True).agg(
            participant_id=(pid, "first"), block_id=("block_id", "first"),
            window_start=("window_start", "min"), window_end=("window_end", "max"),
            n_units=("window", "size")).reset_index(drop=True)
        for column in carried:
            index_frame[column] = _constant_per(attached, "sequence", column).to_numpy()
            index_frame[column] = index_frame[column].astype(unit_rows[column].dtype)
        index_frame = index_frame.astype({pid: schema.ID_DTYPE, "block_id": "int64", "n_units": "int64"})
        members = windows[["sequence", "position", pid, "block_id", "window_start", "window_end"]].astype(
            {pid: schema.ID_DTYPE}).reset_index(drop=True)
        shape = (n_sequences, max_units, window_len, per_day, n_channels)
        inputs = ArrayInputs(
            level=level, values=out_values.reshape(shape), mask=out_mask.reshape(shape),
            index=index_frame, channels=tuple(channels), epoch_length_s=int(epoch_length_s),
            window_len=window_len, unit_mask=unit_mask.reshape(n_sequences, max_units),
            day_offset=day_offset.reshape(n_sequences, max_units), members=members,
            sequence_max_gap_days=gap, allocation=statement)

    if normalisation is not None:
        inputs = standardise(inputs, normalisation)
    return inputs


# --- standardisation -------------------------------------------------------------


def _observed_rows(inputs: ArrayInputs) -> tuple[np.ndarray, np.ndarray]:
    """Values and mask flattened to ``(slots, C)``, each distinct unit counted once."""
    n_channels = len(inputs.channels)
    if inputs.level == "unit":
        key = inputs.index[UNIT_KEY].reset_index(drop=True).astype({schema.PARTICIPANT_ID_COLUMN: str})
        first = ~key.duplicated().to_numpy()
        values, mask = inputs.values[first], inputs.mask[first]
    else:
        values, mask = inputs.values[inputs.unit_mask], inputs.mask[inputs.unit_mask]
    return values.reshape(-1, n_channels), mask.reshape(-1, n_channels)


def fit_normalisation(
    inputs: ArrayInputs, *, transforms: t.Mapping[str, str] | None = None
) -> tuple[normalise.ChannelTransform, dict[str, t.Any]]:
    """Per-channel transform-then-z-score statistics of ``inputs``' observed slots.

    Call it on **the fit folds' units only**, in native units; it reads no
    label. A unit listed twice (a control in two matched sets) counts once; an
    hour inside two overlapping windows counts twice, once per window.

    Parameters
    ----------
    inputs : ArrayInputs
        Native units (``normalisation is None``).
    transforms : mapping, optional
        Channel -> transform overrides of ``normalise.DEFAULT_TRANSFORMS``
        (``steps`` -> ``log1p``), checked by ``normalise.resolve_transforms``.

    Returns
    -------
    tuple
        The ``normalise.ChannelTransform`` and the counts behind it:
        ``n_units`` and per-channel ``n_values``.
    """
    if inputs.normalisation is not None:
        raise ValueError("these inputs are already standardised; fit on native units")
    resolved = normalise.resolve_transforms(inputs.channels, transforms)
    values, mask = _observed_rows(inputs)
    moments = normalise.RunningMoments(len(inputs.channels))
    for position, transform in enumerate(resolved):
        moments.update(position, cosinor.apply_transform(values[mask[:, position], position], transform))
    mean, std = moments.finalise()
    transform = normalise.ChannelTransform(
        channels=tuple(inputs.channels), transforms=resolved,
        mean=tuple(float(m) for m in mean), std=tuple(float(s) for s in std))
    n_units = int(len(values) // max(inputs.window_len * inputs.epochs_per_day, 1))
    return transform, {"n_units": n_units, "n_values": {c: int(n) for c, n in zip(inputs.channels, moments.n)}}


def standardise(
    inputs: ArrayInputs,
    transform: normalise.ChannelTransform,
    *,
    fitted_on: t.Mapping[str, t.Any] | None = None,
    in_place: bool = False,
) -> ArrayInputs:
    """``inputs`` with every observed slot transformed and z-scored; unobserved slots stay 0.

    Each channel is standardised :data:`_GATHER_CHUNK` rows at a time, so its float64 working values are one
    chunk's, never the whole channel's; every slot is computed on its own, so the values do not depend on the chunk.

    Parameters
    ----------
    inputs : ArrayInputs
        Native units.
    transform : normalise.ChannelTransform
        Its channels must be ``inputs.channels``, in order.
    fitted_on : mapping, optional
        What the statistics were fitted on (:func:`fit_normalisation`'s counts),
        recorded beside them.
    in_place : bool
        Write the standardised values over ``inputs.values`` instead of into a new array, for a caller that never
        reads the native values again (``models.apply.array_inputs``): the arrays are then held once. Unobserved
        slots are 0 already (:class:`ArrayInputs`).
    """
    if inputs.normalisation is not None:
        raise ValueError("these inputs are already standardised")
    if tuple(transform.channels) != tuple(inputs.channels):
        raise ValueError(f"statistics are of channels {transform.channels}, the inputs carry {inputs.channels}")
    values = inputs.values if in_place else np.zeros_like(inputs.values)
    for position, name in enumerate(transform.transforms):
        for begin in range(0, len(inputs), _GATHER_CHUNK):
            rows = slice(begin, begin + _GATHER_CHUNK)
            observed = inputs.mask[rows, ..., position]
            native = inputs.values[rows, ..., position][observed]
            scaled = (cosinor.apply_transform(native, name) - transform.mean[position]) / transform.std[position]
            values[rows, ..., position][observed] = scaled.astype(VALUE_DTYPE)
            del native, scaled
    record = {"statistics": transform.state_dict(), "fitted_on": None if fitted_on is None else dict(fitted_on)}
    return dataclasses.replace(inputs, values=values, normalisation=record)
