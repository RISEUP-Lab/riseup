"""The canonical store, as batches: the hand-over from the canonical tables to the models.

The whole interface is one line::

    train_loader, val_loader, test_loader = get_datasets(args)

It reads one canonical table, ``epochs``, of a dataset root and yields windows of days as torch tensors, one
loader per split. The same code reads a local root and a ``gs://`` canonical store in a bucket.

1. Where the data comes from
----------------------------

A dataset reaches the canonical tables through its pathway, which earlier steps ran and checked:

    the source (a vendor export, a cloud database, raw sensor files)
      → materialize()   optional, once per project, where the source is too costly to re-read
      → fetch()         every run                → the bytes in memory
      → adapt()         pure, no I/O             → THE CANONICAL TABLES
      → this module

**The canonical tables are the contract**, not any on-disk layout. There are
four of them, and this module reads exactly one:

| table | key | read here? |
|---|---|---|
| ``epochs`` | ``(participant_id, timestamp)`` | **yes -- this is the one** |
| ``intervals`` | ``(participant_id, night_date)`` | no (sleep episodes, one row per night) |
| ``daily`` | ``(participant_id, date)`` | no (per-day rollups) |
| ``participants`` | ``participant_id`` | no -- **supplied by the dataset owner**, and where label spans live (section 6) |

A cohort-scale store holds years of hourly epochs for each of many thousands of
people: hundreds of millions of rows. It is split into **shards** of a few
hundred participants each, plus a small ``index.parquet`` mapping
``participant_id -> shard_idx``.

2. Vocabulary (upstream terms this module uses without explaining)
------------------------------------------------------------------

- **``epoch``** -- one time bin of one participant. A vendor store of hourly
  summaries has ``epoch_length_s=3600``, so an epoch is one hour; a raw-sensor
  store is typically 60 s. Never assume 24 slots in a day; use
  ``dense.epochs_per_day()``.

- 🛑 **the epochs table is SPARSE** -- the single most important fact here. An
  hour the device did not report has **no row at all**. It is not a zero. A
  zero step count is a real measurement a tracker makes; absence is a different
  thing entirely, and conflating them is the failure mode the whole upstream
  design guards against.

- **``participant_id``** -- a *string* (``"sub-001"``, ``"ZZZ_012"``).
  Path-safe by construction, because it becomes a filename.

- **``session_id``** -- which deployment a row came from. Descriptive
  provenance, deliberately **never** part of a uniqueness key. A cohort with
  one continuous follow-up may have none; a study that issues and collects
  devices has one per deployment.

- **``shard``** -- a file holding a few hundred participants of the epochs
  table. Participants never straddle shards, which is what makes a shard a safe
  unit of streaming.

- **``coverage block``** -- a contiguous stretch of one participant's recording,
  and **the unit a window may never cross**. Broken by a recording gap wider
  than ``max_gap_days``, and by a session boundary. See section 3.

- **``window``** -- ``window_len`` consecutive days inside one coverage block,
  each starting at the reader's ``day_start_hour`` (calendar days at 0; the
  stream's noon-to-noon days at 12). This is one training sample.

- **``mask``** -- per-channel value presence: ``True`` exactly where a real
  value exists. See section 5 for why this is *not* ``wear_flag``.

3. Four upstream design rules that shape the data
-------------------------------------------------

These are not this module's inventions. They are load-bearing decisions of the
preprocessing layer, and they explain why the data has the shape it does.

**(a) Absence must not look like data.** Hence the sparse table, hence NaN
rather than zero, hence ``wear_flag`` being *nullable* with three states --
``True`` = evidence of wear, ``False`` = evidence of NON-wear, ``<NA>`` = the
source could not tell. Anywhere a value is filled in, check that it is not a
manufactured measurement.

**(b) Cache the index, stream the payload.** Nothing between the canonical
table and the tensor is materialised on disk. A window table at
``length=7, step_size=1`` would run to tens of millions of rows at cohort scale
and be specific to those two numbers; the coverage-block table it is derived
from is far smaller. So changing ``window_len``, ``step_size`` or the target
spec is a **re-enumeration, not a rebuild**, and costs nothing.

**(c) A window may never cross a coverage block.** Bridging a hole would hand
the model a week that did not happen. ``max_gap_days`` decides how wide a hole
is still bridged, and 🛑 **it is per consumer**: the classical feature sweep
uses **1**, this path uses **7**. Deliberately different -- *bridge the noise,
break on the signal*. A one-day hole is a charging gap and says nothing about a
person; a nine-day hole may **be** the symptom (withdrawal and disrupted
routine are part of what an episode looks like). Bridging destroys that signal
for a scalar mean and **preserves** it for a mask a model can condition on.
7 is provisional, and a training curve may overturn it.

**(d) Densification is the padding.** The dense array gives every day exactly
``86400/epoch_length_s`` slots, so a window is a *slice* rather than a search.
Bridged and unreported hours become NaN with ``mask=False``. Nothing else in
the stack needs a padding concept, and none should be added.

4. What one item is
-------------------


    {
      "values":         FloatTensor (window_len, epochs_per_day, n_channels),
      "mask":           BoolTensor  (same shape),
      "participant_id": str,
      "block_id":       int,      # which coverage block
      "window_index":  int,      # position within that block, 0-based
      "window_start_ns": int,     # pd.Timestamp(n, unit="ns")
      "in_span":        BoolTensor  (window_len, epochs_per_day),
                                  # inside the block's recording span (dense.span_mask)
      # only when flag_channels are configured: 1/0, NaN for <NA> or no row
      "flags":          FloatTensor (window_len, epochs_per_day, n_flags),
      # only when a forecasting target is configured:
      "target_values":  FloatTensor (target_horizon_days, epochs_per_day, C),
      "target_mask":    BoolTensor  (same shape),
    }

At the defaults (hourly epochs, ``steps`` and ``hr_avg``) that is ``(7, 24, 2)``
-- seven days, twenty-four hours, two channels. Torch's default collate batches
all of these, including the ``str``, which is why ``window_start`` is an int and
not a ``datetime``.

**Which regime?** With no target every enumerated window is yielded, which suits
masked reconstruction (LSM-2's regime). **Next-day forecasting with
error-as-surprise** -- forecast day *d+1* from days *[d-L, d)*, and treat
forecast error as novelty -- is ``target_gap_days=0, target_horizon_days=1``.
One enumeration serves both; only the flags differ.

5. Guarantees, and the evidence behind them
-------------------------------------------

Not one line of window arithmetic lives in this module. It *composes*
``windowing/segments.py`` and ``windowing/dense.py``, so their acceptance
evidence covers this path:

- **A slice is exactly the rows a timestamp filter returns.** Checked by
  ``windowing/verify.check_slices_match_filters``, and again here through the
  reshape and the torch conversion.
- **Every non-null epoch value reaches the array.** ``mask.sum()`` equals the
  sparse non-null count, channel by channel. A merge that dropped rows would
  turn them silently into ``mask=0``, indistinguishable from "the device was
  not recording", so the count is checked.
- **The splits are disjoint on ``participant_id`` and reproducible** from
  the seed and the ids alone -- the same split on any machine.
  ``riseup/preprocessing/outcomes/splits.py`` is the one definition.
- **The observed fraction differs by channel.** On a wrist tracker ``steps`` is
  rarely null and ``hr_avg`` often is (a tracker without a heart-rate sensor
  has none at all), so the two channels have very different mask densities.
  That is expected, not a bug.

6. What the loader does not do, and where it is done instead
------------------------------------------------------------

Three things are left out **on purpose**; each is a decision that belongs with
the model rather than with the loader:

**No standardisation.** Values arrive in native units, and ``steps`` and
``hr_avg`` differ by orders of magnitude, so something is needed before a
shared-scale loss. It is applied one layer up, at the training step:
``models/data/normalise.py`` fits the per-channel statistics over the
``pretrain_fit`` set **only** and ``objectives.prepare`` applies them, so the fitted
transform travels with the checkpoint and the artifact rather than with the
loader -- which is what lets those weights be re-run on another cohort.

**No cohort-level statistics.** Nothing is computed over the cohort before the
first batch, so the loader never costs a second pass over the whole cohort.
(The normalisation fit is a separate, bounded and priced pass over
``--norm-shards`` shards, done once and cached beside the data.)

**No labels.** A labelling is read on its own (``riseup/preprocessing/outcomes/labels.py``), and
``riseup/preprocessing/labeling.py`` joins it, keyed on ``participant_id``, where it is wanted -- *joined, never
stored*, because labels get revised and cosinor fits do not. There is deliberately **no EHR-offset parameter
anywhere in the package**: whoever supplies the labels writes the spans that express their belief (EHR
documentation, for one, lags true onset).

7. Four things not to change quietly
------------------------------------

Each may change for a reason; this is what it costs.

1. 🛑 **Split on ``participant_id``, never on windows.** At ``step_size=1``
   consecutive windows share ``(length-1)/length`` of their input -- **86 % at
   length=7**. A window-level split leaks nearly the whole evaluation set into
   training and gives a beautiful, meaningless validation curve.
2. 🛑 **The mask is per-channel value presence, not ``wear_flag``.** A
   participant whose tracker has no heart-rate sensor at all (several basic
   wrist trackers have none) is ``<NA>`` on ``wear_flag`` for **every epoch of
   their record**. Masking on it would drop every such person out of
   pre-training. To let the model condition on wear, pass ``wear_flag`` as its
   own channel.
3. 🛑 **NaN is preserved; the mask carries the truth.** A naive ``.mean()``
   gives NaN, and that loudness is the point. Fill at the tokeniser, where the
   choice is visible.
4. 🛑 **The channel axis is declared, never discovered.** A cohort-dependent
   width silently changes what a trained model means.

8. Why an IterableDataset, and how to get a map-style one
---------------------------------------------------------

A cohort-scale dense hydration **does not fit a typical cloud workspace's
memory**, even at two channels, so the array is never built whole.

A map-style ``Dataset`` needs ``__len__``, which needs a cohort-wide block table
*before the first batch* -- a pass over every shard -- and then a
shard-blocked ``Sampler``, because a shuffled index over hundreds of shards misses any
reasonable cache almost every time and re-hydrates a shard per sample.

Streaming one shard at a time avoids both: **one shard's array at a time**, shard
locality for free, no cohort pre-pass. Three costs, stated plainly:

- **No ``len(loader)``.** A wrong length is worse than none. Count steps.
- **Shuffling is within-shard plus shard-order, not global.** Call
  ``loader.dataset.set_epoch(n)`` between epochs -- ``DataLoader`` has no hook
  that does it.
- **One epoch reads the epochs table ~3x** when all three splits are consumed,
  because splits are drawn on ``participant_id``
  while the store is *sharded* on ``participant_id``.

**Validation is not read this way.** ``pretrain`` does not stream the
``pretrain_select`` set: :class:`ValidationSample` reads a bounded, spread set of shards **once
per run** and holds a fixed, participant-stratified sample of their windows as
dense arrays, so every evaluation scores the same windows. It builds its samples
through the same code as the iterator (``_HydratedShard``), so the two can never
disagree about which windows exist. It is also the seed of an in-memory mode
for small stores.

**For a map-style dataset:** materialise the block table once (stream the shards,
call ``segments.find_coverage_blocks`` per shard, concatenate -- it is small
and cheap to cache), then ``enumerate_windows`` gives a global
``window_uid``, which is precisely what ``segments.py`` designed it for, and
``dense.span_rows`` turns any window into two integers. A shard-blocked sampler
is still wanted. Nothing here blocks that.

9. Where to read more
---------------------

- ``docs/developer/models/index.md`` -- the models documentation's page on this module.
- ``riseup/preprocessing/windowing/{segments,dense,verify}.py`` -- the three
  modules this one composes.
"""

from __future__ import annotations

import dataclasses
import typing as t
from pathlib import Path

# isort: off
from riseup.models import openmp

openmp.load_torch_first()  # before riseup.preprocessing, which loads skdh
# isort: on

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, IterableDataset, default_collate

from riseup.preprocessing import schema
from riseup.preprocessing.io import canonical, paths
from riseup.preprocessing.outcomes import split_files, splits
from riseup.preprocessing.windowing import dense, segments, stream

#: The channel axis is **declared, never discovered**. A
#: cohort-dependent width silently changes what a trained model means, so the
#: default names a wrist tracker's two vendor signals and a different cohort
#: passes its own.
DEFAULT_CHANNELS: tuple[str, ...] = ("steps", "hr_avg")

#: The DL path's recommended gap budget, in days -- a value to pass, not a
#: default: ``max_gap_days`` is value-deciding, so
#: :class:`ReaderConfig` and ``riseup.run.pretrain`` require it.
#: ``windowing/classical.py`` uses **1** and that
#: difference is deliberate: *bridge the noise, break on the signal*. A one-day
#: hole is a charging gap; a nine-day hole may **be** the symptom, and bridging
#: it destroys that signal for a scalar mean while preserving it for a mask a
#: model can condition on. Provisional, and cheap to overturn -- nothing is
#: materialised, so changing it is one re-enumeration.
DEFAULT_MAX_GAP_DAYS: int = 7

#: Split names, in the order :func:`get_datasets` returns them. Defined in
#: ``riseup/preprocessing/outcomes/splits.py``; named here so the modelling side has one module to import.
PRETRAIN_SETS: tuple[str, ...] = splits.PRETRAIN_SETS


@dataclasses.dataclass(frozen=True)
class ReaderConfig:
    """Everything that decides *which windows exist* and *what they contain*.

    Separated from ``args`` so every behaviour below is testable without an
    ``argparse.Namespace``; :func:`get_datasets` is the thin adapter between
    the two.

    Attributes
    ----------
    data_root : Path or str
        A canonical store root -- a local path, or a ``gs://`` URI. Never
        hardcoded: the same code reads a local root and a bucket.
    epoch_length_s : int
        The resolution the store holds. A fact about the store, not a
        preference; a vendor store of hourly summaries holds 3600 s epochs.
    channels : tuple of str
        Epoch columns to carry, in order. This *is* the channel axis.
    window_len, step_size : int
        Window length and stride, in whole calendar days. ``step_size=1`` gives
        maximally overlapping windows, which is fine for training and fatal for
        a split drawn on anything but ``participant_id``.
    max_gap_days : int
        The longest run of missing days bridged rather than broken on.
        **Required, keyword-only**: it decides which windows exist, so it has no
        default. The DL path's recommended value is
        :data:`DEFAULT_MAX_GAP_DAYS`.
    day_start_hour : int
        The hour a window's days start at, 0 to 23
        (``stream.check_day_start_hour``). **Required, keyword-only**:
        it decides which hours a window holds. At 0 a window is calendar days,
        as before the field existed; at 12 it is noon-to-noon days, for a model
        that reads whole nights. The blocks and the gap
        budget stay on calendar days (``segments.window_extent``).
    target_gap_days, target_horizon_days : int or None
        A forecasting target's offset and length, in days, or ``None`` for no
        target (masked reconstruction). Given together or not at all. When
        given, windows whose target would run past the end of their coverage
        block are **dropped**, so every sample in a batch has the same keys.
    respect_sessions : bool
        Whether a session boundary breaks a coverage block. True is right for
        every cohort that issues and collects a device; an ``"episodic"`` root
        refuses False outright.
    pretrain_select_fraction, pretrain_held_out_fraction : float
        Fractions of *participants*, not of windows.
    split_strategy : str
        One of ``splits.STRATEGY_NAMES``. ``"hash"`` assigns each participant from
        ``(seed, participant_id)`` alone, so a grown cohort moves nobody.
        ``"frozen"`` reads ``<root>/splits/<split_name>.parquet`` instead
        (``outcomes/split_files.py``); ``pretrain_select_fraction``, ``pretrain_held_out_fraction`` and the seed
        then do not decide the split.
    split_name : str or None
        The frozen split's name (``"my_split"``). Required by, and only by,
        ``"frozen"``.
    split_min : tuple of (str, float)
        ``"frozen"`` only: keep a participant only where each numeric column of
        the split file is at least the value (``(("my_column", 10.0),)``). A
        participant below one leaves their set and joins no other.
    seed : int
        Seeds the participant split (under a drawing strategy) and the
        shuffling. A drawn split is a pure function of the seed and the
        participant ids, so it is reproducible across machines and across runs.
    flag_channels : tuple of str
        Epoch columns carried beside the channels but **never normalised**:
        indicators a model reads as facts, such as ``wear_flag``. Yielded as
        ``flags``, ``1``/``0`` for True/False and NaN where the column is
        ``<NA>`` or the hour has no row. Empty by default; none may also be a
        channel. Set by the runner from the objective's ``needs_flags``.
    max_shards : int or None
        Read at most this many shards per split. A smoke bound, not a sampling
        strategy -- shard order tracks ``participant_id``, which in a cohort may
        track enrolment date, so a truncated read is not a random subcohort.
    require_complete : bool
        Refuse a sharded table with no ``_COMPLETE`` marker. Default True, and
        this is exactly the case ``io/canonical.py`` documents it for: a
        half-written store looks precisely like a smaller cohort.
    """

    data_root: Path | str
    epoch_length_s: int = 3600
    channels: tuple[str, ...] = DEFAULT_CHANNELS
    window_len: int = 7
    step_size: int = 1
    # Required: value-deciding. Keyword-only, so it keeps its
    # place among the fields (and in every recorded spec) while having no default.
    max_gap_days: int = dataclasses.field(kw_only=True)
    day_start_hour: int = dataclasses.field(kw_only=True)
    target_gap_days: int | None = None
    target_horizon_days: int | None = None
    respect_sessions: bool = True
    pretrain_select_fraction: float = 0.15
    pretrain_held_out_fraction: float = 0.15
    split_strategy: str = splits.DEFAULT_STRATEGY
    split_name: str | None = None
    split_min: tuple[tuple[str, float], ...] = ()
    seed: int = 1234
    flag_channels: tuple[str, ...] = ()
    max_shards: int | None = None
    require_complete: bool = True

    def __post_init__(self) -> None:
        if not self.channels:
            raise ValueError("channels must name at least one epoch column")
        object.__setattr__(self, "day_start_hour", stream.check_day_start_hour(self.day_start_hour))
        object.__setattr__(self, "flag_channels", tuple(str(c) for c in self.flag_channels))
        overlap = sorted(set(self.flag_channels) & set(self.channels))
        if overlap or len(set(self.flag_channels)) != len(self.flag_channels):
            raise ValueError(
                f"flag_channels must be distinct and not channels; {overlap or list(self.flag_channels)} "
                "would be both normalised and read as a fact"
            )
        # A manifest round-trips the tuple as a list of lists; one sorted form,
        # so a config rebuilt from a manifest equals the one that wrote it.
        object.__setattr__(
            self, "split_min", tuple(sorted((str(c), float(v)) for c, v in self.split_min))
        )
        if self.split_strategy == splits.FROZEN_STRATEGY:
            if not self.split_name or not schema.ID_PATTERN.fullmatch(self.split_name):
                raise ValueError(
                    f"the frozen strategy needs a split_name matching {schema.ID_PATTERN.pattern}, "
                    f"got {self.split_name!r}"
                )
        else:
            if self.split_name is not None or self.split_min:
                raise ValueError(
                    "split_name and split_min belong to the frozen strategy; "
                    f"{self.split_strategy!r} draws its split"
                )
            # Fail at construction rather than at the first read: `splits.assign`
            # owns the rules, and an empty cohort exercises every one of them.
            splits.assign(
                [],
                pretrain_select_fraction=self.pretrain_select_fraction,
                pretrain_held_out_fraction=self.pretrain_held_out_fraction,
                seed=self.seed,
                strategy=self.split_strategy,
            )
        if self.max_shards is not None and self.max_shards < 1:
            raise ValueError(f"max_shards must be at least 1, got {self.max_shards!r}")
        # length/step/target validity is enumerate_windows' contract; raising
        # it here as well would be a second definition to keep in step.

    @property
    def has_target(self) -> bool:
        """Whether a forecasting target is configured."""
        return self.target_horizon_days is not None


@dataclasses.dataclass(frozen=True)
class ResolvedSplit:
    """A :class:`ReaderConfig`'s split of one store, with what a run records of it.

    Attributes
    ----------
    parts : dict
        ``{split: [participant_id]}`` of the store's participants.
    description : dict
        ``splits.describe`` or ``splits.describe_frozen``: the manifest's and
        the normalisation record's ``split``. Counts and hashes, never ids.
    split_id : str
        The run spec's ``split_id``: ``splits.split_id`` of a drawing rule, or
        ``splits.frozen_split_id`` of a frozen split.
    """

    parts: dict[str, list[str]]
    description: dict[str, t.Any]
    split_id: str


def resolve_split(
    config: ReaderConfig,
    participant_ids: t.Sequence[str],
    *,
    root: Path | str | None = None,
    filesystem=None,
) -> ResolvedSplit:
    """``config``'s participant split of a store's cohort, its description and its id.

    The one place a :class:`ReaderConfig` turns into a split, so a runner that
    prints the split, the loaders that read it and the run spec that names it
    cannot disagree. A drawing strategy calls ``splits.assign``; ``"frozen"``
    reads the split file (``split_files.read_frozen_split``, refused unless
    frozen) and keeps the store's participants (``split_files.parts_for_store``,
    which refuses a store participant the file does not list).

    Parameters
    ----------
    config : ReaderConfig
    participant_ids : sequence of str
        The store's participants.
    root, filesystem
        The resolved store; ``paths.resolve(config.data_root)`` when ``root`` is
        None. Read only under ``"frozen"``.
    """
    if config.split_strategy != splits.FROZEN_STRATEGY:
        parts = splits.assign(
            participant_ids,
            pretrain_select_fraction=config.pretrain_select_fraction,
            pretrain_held_out_fraction=config.pretrain_held_out_fraction,
            seed=config.seed,
            strategy=config.split_strategy,
        )
        rule = dict(pretrain_select_fraction=config.pretrain_select_fraction,
                    pretrain_held_out_fraction=config.pretrain_held_out_fraction, seed=config.seed,
                    strategy=config.split_strategy)
        return ResolvedSplit(parts, splits.describe(parts, **rule), splits.split_id(**rule))

    if root is None:
        root, filesystem = paths.resolve(config.data_root)
    frozen = split_files.read_frozen_split(root, config.split_name, filesystem=filesystem)
    parts = split_files.parts_for_store(frozen, participant_ids, minimums=config.split_min)
    named = dict(name=frozen.name, minimums=config.split_min)
    return ResolvedSplit(
        parts,
        splits.describe_frozen(parts, frozen_assignment_hash=frozen.assignment_hash, **named),
        splits.frozen_split_id(assignment_hash=frozen.assignment_hash, **named),
    )


def split_for(config: ReaderConfig, participant_ids: t.Sequence[str], **where) -> dict[str, list[str]]:
    """``config``'s participant split of a cohort: :func:`resolve_split`'s ``parts``."""
    return resolve_split(config, participant_ids, **where).parts


def cohort_shards(
    root: Path | str,
    *,
    epoch_length_s: int,
    filesystem=None,
) -> pd.DataFrame:
    """``participant_id -> shard_idx`` for the store's epoch table.

    A thin name over ``io/canonical.cohort_participants``, which is the one
    definition of "who is in this store": a sharded table answers from its index
    and opens no shard; a single-file table is opened for its ``participant_id``
    column only, never the whole table.
    Kept here so the modelling side has one module to import.

    Returns
    -------
    pd.DataFrame
        Columns ``participant_id`` (string) and ``shard_idx`` (int64).
    """
    return canonical.cohort_participants(
        root, "epochs", epoch_length_s=epoch_length_s, filesystem=filesystem
    )


class CanonicalWindowDataset(IterableDataset):
    """One split of a canonical store, streamed shard by shard.

    Each item is one window of one participant. See the module docstring for
    why this is iterable rather than map-style.

    Parameters
    ----------
    config : ReaderConfig
        The window configuration and the store root.
    participant_ids : sequence of str
        This split's participants. A subset of the store's cohort; the other
        splits' participants are never read by this dataset.
    root : Path or str
        The resolved store root (``io/paths.resolve``'s first return value).
    filesystem : pyarrow.fs.FileSystem or None
        Its filesystem, ``None`` for a local root.
    shard_index : pd.DataFrame
        :func:`cohort_shards` output for the whole store.
    deployment_regime : str or None
        The root's declared regime, read **once** by the caller and passed in.
        ``windowing/segments.py`` opens no file and must keep that property, so
        it takes the answer rather than the root.

    Yields
    ------
    dict
        ``values`` and ``mask``, each ``(window_len, epochs_per_day,
        n_channels)``; ``participant_id`` (str), ``block_id`` and
        ``window_index`` (int), ``window_start_ns`` (int, nanoseconds since
        the Unix epoch -- read it back with ``pd.Timestamp(n, unit="ns")``; an
        ``int`` rather than a ``datetime`` because that is what torch's default
        collate can batch). With a target configured, also ``target_values``
        and ``target_mask``.

        ``window_uid`` is deliberately **absent**:
        ``segments.enumerate_windows`` assigns it per call, so a per-shard
        enumeration's uid is not stable across shards or runs, and shipping one
        would imply a global identity it does not have.
        ``(participant_id, block_id, window_index)`` is the stable key.
    """

    def __init__(
        self,
        config: ReaderConfig,
        participant_ids: t.Sequence[str],
        *,
        root: Path | str,
        filesystem=None,
        shard_index: pd.DataFrame,
        deployment_regime: str | None = None,
    ) -> None:
        self.config = config
        self.root = root
        self.filesystem = filesystem
        self.deployment_regime = deployment_regime
        self._epoch = 0
        #: (shards finished, windows yielded from the current one) this pass.
        self._position: tuple[int, int] = (0, 0)
        self._resume_at: tuple[int, int] | None = None

        mine = set(map(str, participant_ids))
        index = shard_index.loc[shard_index["participant_id"].astype(str).isin(mine)]
        #: shard_idx -> the participants of this split that live in it. This is
        #: the whole work plan: shards are the unit of reading, and a shard is
        #: read only if this split has someone in it.
        self.members: dict[int, list[str]] = {
            int(shard): sorted(str(p) for p in frame["participant_id"])
            for shard, frame in index.groupby("shard_idx", sort=True)
        }
        self.participant_ids: list[str] = sorted(mine)

    # -- plumbing ------------------------------------------------------------

    def set_epoch(self, epoch: int) -> None:
        """Reshuffle for training epoch ``epoch``.

        🛑 ``DataLoader`` does **not** call this for you -- unlike
        ``DistributedSampler``, an ``IterableDataset`` has no hook it fires. A
        training loop that never calls it sees the same order every epoch.
        """
        self._epoch = int(epoch)
        self._position = (0, 0)
        self._resume_at = None

    def state_dict(self) -> dict[str, int]:
        """Where this pass has got to, so a resumed run continues rather than restarts.

        ``(epoch, shards finished, windows yielded from the current shard)``.
        Shard order and window order are pure functions of ``(seed, epoch,
        shard)``, so those three integers are the whole position.

        Exact under ``num_workers=0``. With worker processes the iteration
        happens in copies of this object, the position here never advances,
        and a resume restarts the interrupted epoch.
        """
        shards_done, windows_in_shard = self._position
        return {
            "epoch": self._epoch,
            "shards_done": shards_done,
            "windows_in_shard": windows_in_shard,
        }

    def load_state_dict(self, state: t.Mapping[str, int]) -> None:
        """Continue from a :meth:`state_dict`. Finished shards are skipped **unread**."""
        self._epoch = int(state["epoch"])
        self._position = (int(state["shards_done"]), int(state["windows_in_shard"]))
        self._resume_at = self._position

    def describe(self) -> str:
        """One line: how much of the store this split will actually read.

        🛑 **It does not pair a whole-split participant count with a capped
        shard count.** Under ``max_shards=2``, "the whole split's participant
        count across 2 shard(s)" would be two true numbers in a false sentence:
        a reader would carry the split's count off into an estimate. When the
        cap bites, what is *reachable* is reported beside the split's size.

        Every count is exact, as every count RISE UP prints.
        """
        shards = self._planned_shards()
        total = f"{len(self.participant_ids):,}"
        if len(shards) == len(self.members):
            return f"{total} participants across {len(shards):,} shard(s)"

        reachable = f"{sum(len(self.members[shard]) for shard in shards):,}"
        return (
            f"{reachable} of {total} participants reachable -- "
            f"{len(shards):,} of {len(self.members):,} shard(s), capped by max_shards"
        )

    def _planned_shards(self) -> list[int]:
        """The shards this split reads in one pass, before worker splitting."""
        shards = sorted(self.members)
        if self.config.max_shards is not None:
            shards = shards[: self.config.max_shards]
        return shards

    def _my_shards(self) -> list[int]:
        """This worker's shards, shuffled for the current epoch.

        Shards are shuffled first and *then* dealt out, so each worker's slice
        differs between epochs rather than each worker owning the same shards
        forever.
        """
        shards = self._planned_shards()
        rng = np.random.default_rng([self.config.seed, self._epoch])
        shards = [shards[i] for i in rng.permutation(len(shards))]

        info = torch.utils.data.get_worker_info()
        if info is None:
            return shards
        return shards[info.id :: info.num_workers]

    # -- the pipeline --------------------------------------------------------

    def _read_shard(self, shard: int) -> pd.DataFrame:
        """The epoch rows of this split's participants in one shard.

        ``participant_ids=`` filters both *which shard files are opened* and the
        returned frame, which is what keeps one split from ever seeing another
        split's rows -- the split is enforced at the read, not merely at the
        sampler.

        The filter is pyarrow's, applied as the shard's parquet file is read
        (``io/canonical._read_frame``), so the frame holds only this split's
        rows. The runner still prices a pass as *shard reads*, not as a
        fraction of participants: ``pretrain_select`` reading "its 15 %" of a
        shard is priced as the shard.
        """
        tables = canonical.read_canonical_tables(
            self.root,
            tables=["epochs"],
            epoch_length_s=self.config.epoch_length_s,
            participant_ids=self.members[shard],
            filesystem=self.filesystem,
            require_complete=self.config.require_complete,
            progress=False,
        )
        return tables["epochs"]

    def hydrate_shard(
        self, shard: int
    ) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, pd.DataFrame]:
        """Read one shard and turn it into windows over a dense array.

        Public because it is the honest unit of work and is what a test, a
        notebook, or a future map-style reader wants to call directly.

        Returns
        -------
        tuple
            ``(windows, values, mask, rows, flags, in_span)``. ``rows`` carries
            ``row_start`` and ``row_stop`` for each window's input span and,
            when a target is configured, ``target_row_start``/``target_row_stop``,
            aligned to ``windows``' positional order. ``flags`` is the dense
            ``(n_rows, len(flag_channels))`` array of the flag channels, never
            normalised; ``in_span`` the ``(n_rows,)`` mask of slots inside their
            block's recording span (``dense.span_mask``).
        """
        config = self.config

        # STEP 1 -- the only read. Everything below is arithmetic on what this
        # returns. `epochs` is SPARSE: an unreported hour has no row.
        epochs = self._read_shard(shard)

        # STEP 2 -- which calendar days does this person actually have rows for?
        # This must come from `epochs` and nowhere else. The `daily` table
        # cannot answer it: `build_daily_table` reindexes onto the complete day
        # range, so a day with no epochs at all is PRESENT there carrying
        # `n_valid_hours=0` -- identical to a fully recorded but entirely
        # non-worn day. Presence and validity are different questions.
        #
        # STEP 3 -- group those days into coverage blocks, breaking on a gap
        # wider than `max_gap_days` and on a session boundary. This is the
        # decision that stops a window spanning a hole (module docstring, 3c).
        blocks = segments.find_coverage_blocks(
            segments.recorded_days_from_epochs(epochs),
            max_gap_days=config.max_gap_days,
            respect_sessions=config.respect_sessions,
            # Passed as a value, never read from disk here: `segments.py` opens
            # no file, which is the property that lets it be the thing you
            # reach for to decide whether a big read is affordable.
            deployment_regime=self.deployment_regime,
        )

        # STEP 4 -- slide windows over the blocks. Pure calendar arithmetic:
        # no signal is touched, nothing is cached. THIS is the call you re-run
        # when you change your mind about window_len or the target spec.
        windows = segments.enumerate_windows(
            blocks,
            length=config.window_len,
            step_size=config.step_size,
            day_start_hour=config.day_start_hour,
            target_gap_days=config.target_gap_days,
            target_horizon_days=config.target_horizon_days,
        )
        if config.has_target:
            # A ragged sample would break the default collate, so a window
            # whose target runs past the end of its block is dropped rather
            # than yielded without one. `has_target` is a filter by design --
            # the same enumeration serves masked reconstruction with no filter
            # at all.
            windows = windows.loc[windows["has_target"]].reset_index(drop=True)
        if windows.empty:
            empty = np.empty((0, len(config.channels)), dtype=np.float32)
            return (windows, empty, empty.astype(bool), pd.DataFrame(),
                    np.empty((0, len(config.flag_channels)), dtype=np.float32), np.empty(0, dtype=bool))

        # STEP 5 -- decide where each block lands in one flat array. Pure
        # arithmetic; allocates nothing. `describe_allocation(layout, ...)` will
        # price it before anything is allocated.
        layout = dense.plan_dense_layout(
            blocks, epoch_length_s=config.epoch_length_s, day_start_hour=config.day_start_hour
        )

        # STEP 6 -- scatter the sparse rows into that array, one
        # shard at a time. NaN wherever nothing was
        # observed; `mask` True exactly where a real value was written.
        #
        # This also accepts pre-allocated `values=`/`mask=` destinations, which
        # is how a whole cohort layout would be hydrated in participant batches
        # for the map-style path.
        values, mask = dense.hydrate_epochs(
            epochs,
            layout,
            channels=list(config.channels) + list(config.flag_channels),
            epoch_length_s=config.epoch_length_s,
        )
        # The flag channels ride the same scatter and are split off: facts, never
        # normalised, with no mask of their own (NaN is their "no value").
        n_channels = len(config.channels)
        flags = values[:, n_channels:].copy()
        if config.flag_channels:
            values, mask = values[:, :n_channels].copy(), mask[:, :n_channels].copy()
        # Which slots lie inside their block's recording span: a NaN slot before
        # a block's first epoch is not one the device recorded and missed.
        in_span = dense.span_mask(epochs, layout, epoch_length_s=config.epoch_length_s)

        # STEP 7 -- reduce every window to two integers into that array. Done
        # ONCE per shard rather than per sample: __getitem__-style per-window
        # merging is what makes a naive version unusable on a real shard.
        rows = dense.span_rows(windows, layout, epoch_length_s=config.epoch_length_s)
        if config.has_target:
            target = dense.span_rows(
                windows,
                layout,
                epoch_length_s=config.epoch_length_s,
                start_column="target_start",
                end_column="target_end",
            )
            rows = rows.assign(
                target_row_start=target["row_start"], target_row_stop=target["row_stop"]
            )
        return windows, values, mask, rows, flags, in_span

    def __iter__(self) -> t.Iterator[dict]:
        config = self.config

        # A recorded position applies to the single-process shard list only: a
        # worker owns a different slice, so with workers the epoch restarts.
        skip_shards, skip_windows = self._resume_at or (0, 0)
        self._resume_at = None
        if torch.utils.data.get_worker_info() is not None:
            skip_shards, skip_windows = 0, 0

        for shard_position, shard in enumerate(self._my_shards()):
            if shard_position < skip_shards:
                continue
            self._position = (shard_position, 0)
            hydrated = _HydratedShard.build(*self.hydrate_shard(shard), config=config)
            if hydrated is None:
                continue

            # Shuffling is two-level and neither level is global: shard ORDER
            # is permuted in `_my_shards`, and window order WITHIN a shard here.
            # That is the price of streaming (module docstring, 8). It is
            # adequate because a shard is a few hundred unrelated participants
            # and many windows, so a batch is already a broad mix of people --
            # but it is not the same as sampling uniformly from the cohort, which
            # an objective that needs it must ask for.
            #
            # Seeded on (seed, epoch, shard) so a given epoch replays exactly,
            # and so two workers handling different shards cannot collide.
            order = hydrated.positions
            rng = np.random.default_rng([self.config.seed, self._epoch, int(shard)])
            order = order[rng.permutation(len(order))]
            first = skip_windows if shard_position == skip_shards else 0

            for yielded, i in enumerate(order[first:], start=first + 1):
                # Recorded before the yield: the generator is suspended here
                # while the consumer holds the sample.
                self._position = (shard_position, yielded)
                # Native units, deliberately: standardisation is applied at the
                # training step by `objectives.prepare`, from statistics fitted
                # on the pretrain_fit set by `data/normalise.py`, so the fitted
                # transform travels with the checkpoint rather than the loader.
                yield hydrated.sample(i)


@dataclasses.dataclass(frozen=True)
class _HydratedShard:
    """One hydrated shard, and the one definition of which of its windows are yielded
    and what a yielded sample is.

    Both :class:`CanonicalWindowDataset` (streaming) and :class:`ValidationSample`
    (held) build samples through this, so the two can never disagree about which
    windows exist or what a sample holds.
    """

    values: np.ndarray
    mask: np.ndarray
    flags: np.ndarray
    in_span: np.ndarray
    per_day: int
    n_channels: int
    has_target: bool
    #: Positions (into the arrays below) of the windows that are yielded.
    positions: np.ndarray
    row_start: np.ndarray
    row_stop: np.ndarray
    target_start: np.ndarray | None
    target_stop: np.ndarray | None
    participant: np.ndarray
    block_id: np.ndarray
    window_index: np.ndarray
    window_start: np.ndarray
    window_end: np.ndarray

    @classmethod
    def build(
        cls,
        windows: pd.DataFrame,
        values: np.ndarray,
        mask: np.ndarray,
        rows: pd.DataFrame,
        flags: np.ndarray,
        in_span: np.ndarray,
        *,
        config: ReaderConfig,
    ) -> "_HydratedShard | None":
        """From :meth:`CanonicalWindowDataset.hydrate_shard`'s output; ``None`` when empty."""
        if windows.empty:
            return None
        # A window whose span did not resolve is <NA> rather than a
        # plausible-looking slice; it is not yielded, rather than yielding a
        # tensor of the wrong length.
        resolved = rows["row_start"].notna().to_numpy()
        if config.has_target:
            resolved &= rows["target_row_start"].notna().to_numpy()
        return cls(
            values=values,
            mask=mask,
            flags=flags,
            in_span=in_span,
            per_day=dense.epochs_per_day(config.epoch_length_s),
            n_channels=len(config.channels),
            has_target=config.has_target,
            positions=np.flatnonzero(resolved),
            row_start=rows["row_start"].to_numpy(dtype="float64"),
            row_stop=rows["row_stop"].to_numpy(dtype="float64"),
            target_start=(
                rows["target_row_start"].to_numpy(dtype="float64") if config.has_target else None
            ),
            target_stop=(
                rows["target_row_stop"].to_numpy(dtype="float64") if config.has_target else None
            ),
            participant=windows["participant_id"].astype(str).to_numpy(),
            block_id=windows["block_id"].to_numpy(dtype=np.int64),
            window_index=windows["window_index"].to_numpy(dtype=np.int64),
            window_start=windows["window_start"].to_numpy("datetime64[ns]").astype("int64"),
            window_end=windows["window_end"].to_numpy("datetime64[ns]").astype("int64"),
        )

    def sample(self, i: int) -> dict:
        """The sample for window position ``i`` (the module docstring, section 4)."""
        per_day, n_channels = self.per_day, self.n_channels
        sample = {
            "values": _tensor(self.values, self.row_start[i], self.row_stop[i], per_day, n_channels),
            "mask": _tensor(self.mask, self.row_start[i], self.row_stop[i], per_day, n_channels),
            "participant_id": str(self.participant[i]),
            "block_id": int(self.block_id[i]),
            "window_index": int(self.window_index[i]),
            "window_start_ns": int(self.window_start[i]),
            "in_span": _tensor(
                self.in_span[:, None], self.row_start[i], self.row_stop[i], per_day, 1
            )[..., 0],
        }
        if self.flags.shape[1]:
            sample["flags"] = _tensor(
                self.flags, self.row_start[i], self.row_stop[i], per_day, self.flags.shape[1]
            )
        if self.has_target:
            sample["target_values"] = _tensor(
                self.values, self.target_start[i], self.target_stop[i], per_day, n_channels
            )
            sample["target_mask"] = _tensor(
                self.mask, self.target_start[i], self.target_stop[i], per_day, n_channels
            )
        return sample


def select_windows(
    participant: np.ndarray,
    window_start: np.ndarray,
    window_end: np.ndarray,
    *,
    k: int,
    seed: int,
) -> np.ndarray:
    """Up to ``k`` windows per participant, drawn at random without overlapping spans.

    The validation sample's selection rule.
    Precision in a validation loss comes from the number of **people**, not of
    windows, because one person's windows are strongly correlated: many people
    with a few windows each beats a few people with many. And windows that
    overlap are near-copies (at ``step_size=1`` a 7-day window shares 6/7 of its
    input with the next), so the ``k`` drawn for one person never overlap.

    Each person's non-overlapping set starts at a window drawn at random among
    those overlapping their first, so the picks do not all sit at block start +
    0, 7, 14... days: with daily steps and 7-day windows, a start offset of 0-6
    days, which keeps a person's windows from always beginning on one weekday.
    Only starts that still leave the person
    ``min(k, the most they could give)`` windows are drawn from, so nobody gives
    fewer windows for it.

    Parameters
    ----------
    participant, window_start, window_end : np.ndarray
        One entry per candidate window; ``window_start``/``window_end`` as
        comparable numbers (nanoseconds). A window is ``[start, end)``.
    k : int
        Windows per participant. ``0`` keeps every window. A participant with
        fewer non-overlapping windows than ``k`` contributes as many as their
        recording holds, never fewer.
    seed : int
        With the participant id, seeds each person's draw (the start, then the
        ``k``) through a process-stable hash (``splits.hash_unit_interval``), so
        the selection is the same on every machine and does not move when
        another participant joins the cohort.

    Returns
    -------
    np.ndarray
        Positions of the chosen windows, ascending.
    """
    if k < 0:
        raise ValueError(f"k must be 0 (all) or positive, got {k!r}")
    if k == 0:
        return np.arange(len(participant))
    chosen: list[int] = []
    for person in np.unique(participant):
        candidates = np.flatnonzero(participant == person)
        ordered = candidates[np.lexsort((window_start[candidates], window_end[candidates]))]
        # The possible starts: every window overlapping the first to end. From
        # each, the largest set of non-overlapping windows by earliest end first
        # (the interval-scheduling rule, optimal from offset 0); a random draw
        # that rejected overlaps could strand a person with fewer windows than
        # they have.
        first_end = int(window_end[ordered[0]])
        tilings = [
            _disjoint_from(ordered[j:], window_start, window_end)
            for j in range(len(ordered))
            if int(window_start[ordered[j]]) < first_end
        ]
        enough = min(k, len(tilings[0]))
        tilings = [tiling for tiling in tilings if len(tiling) >= enough]
        draw = int(splits.hash_unit_interval(str(person), seed=seed) * 2**63)
        rng = np.random.default_rng(draw)
        disjoint = tilings[int(rng.integers(len(tilings)))]
        order = rng.permutation(len(disjoint))
        chosen.extend(disjoint[j] for j in order[:k])
    return np.sort(np.asarray(chosen, dtype=np.int64))


def _disjoint_from(
    ordered: np.ndarray, window_start: np.ndarray, window_end: np.ndarray
) -> list[int]:
    """The non-overlapping windows taken greedily from ``ordered`` (earliest end first),
    starting with its first window."""
    disjoint: list[int] = []
    last_end = None
    for i in ordered:
        if last_end is None or int(window_start[i]) >= last_end:
            disjoint.append(int(i))
            last_end = int(window_end[i])
    return disjoint


class ValidationSample:
    """A fixed validation sample, held in memory for a whole run.

    The same windows are scored at every
    evaluation, so successive validation losses are **paired**: noise common to
    two checkpoints cancels when they are compared, which is what patience and
    the choice of ``best.pt`` rely on.

    Which windows: the ``pretrain_select`` participants of ``shards`` (chosen
    by the caller, spread across shard order by ``normalise.plan_shards``), and up to
    ``windows_per_participant`` of each person's windows (:func:`select_windows`).
    Both at ``0`` is "every window of every ``pretrain_select`` participant" --
    the limit of the same code path, not a separate mode.

    Held as the **dense arrays** of each shard plus two row offsets per chosen
    window, never as per-window tensors: at ``step_size=1`` a window repeats
    most of its neighbour, so per-window copies would cost several times the
    data. Batches are cut at each evaluation, in a fixed order (participant,
    block, window). Hydration happens on the first :meth:`batches` call, so a
    run that never validates reads nothing.

    Parameters
    ----------
    config : ReaderConfig
    participant_ids : sequence of str
        The ``pretrain_select`` set's participants.
    root, filesystem, shard_index, deployment_regime
        As for :class:`CanonicalWindowDataset`.
    shards : sequence of int
        The shards to read, each once.
    windows_per_participant : int
        ``k`` for :func:`select_windows`; ``0`` for all.
    batch_size : int
    """

    def __init__(
        self,
        config: ReaderConfig,
        participant_ids: t.Sequence[str],
        *,
        root: Path | str,
        filesystem=None,
        shard_index: pd.DataFrame,
        deployment_regime: str | None = None,
        shards: t.Sequence[int],
        windows_per_participant: int,
        batch_size: int,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {batch_size!r}")
        if windows_per_participant < 0:
            raise ValueError(
                f"windows_per_participant must be 0 (all) or positive, got {windows_per_participant!r}"
            )
        self._dataset = CanonicalWindowDataset(
            config,
            participant_ids,
            root=root,
            filesystem=filesystem,
            shard_index=shard_index,
            deployment_regime=deployment_regime,
        )
        unknown = sorted(set(map(int, shards)) - set(self._dataset.members))
        if unknown:
            raise ValueError(f"shard(s) {unknown} hold no participant of this split")
        self.shards: list[int] = sorted(set(map(int, shards)))
        self.windows_per_participant = int(windows_per_participant)
        self.batch_size = int(batch_size)
        self._held: list[tuple[_HydratedShard, np.ndarray]] | None = None

    def _hydrate(self) -> list[tuple[_HydratedShard, np.ndarray]]:
        if self._held is None:
            held = []
            for shard in self.shards:
                hydrated = _HydratedShard.build(
                    *self._dataset.hydrate_shard(shard), config=self._dataset.config
                )
                if hydrated is None:
                    continue
                candidates = hydrated.positions
                picked = select_windows(
                    hydrated.participant[candidates],
                    hydrated.window_start[candidates],
                    hydrated.window_end[candidates],
                    k=self.windows_per_participant,
                    seed=self._dataset.config.seed,
                )
                positions = candidates[picked]
                # A fixed order: participant, then block, then window.
                key = np.lexsort(
                    (
                        hydrated.window_index[positions],
                        hydrated.block_id[positions],
                        hydrated.participant[positions],
                    )
                )
                held.append((hydrated, positions[key]))
            self._held = held
        return self._held

    @property
    def n_windows(self) -> int:
        """How many windows are scored at each evaluation (hydrates on first use)."""
        return int(sum(len(positions) for _, positions in self._hydrate()))

    @property
    def n_participants(self) -> int:
        """How many participants those windows come from (hydrates on first use)."""
        people = set()
        for hydrated, positions in self._hydrate():
            people.update(hydrated.participant[positions].tolist())
        return len(people)

    def batches(self) -> t.Iterator[dict]:
        """The held windows, collated into batches, in the same order every time."""
        pending: list[dict] = []
        for hydrated, positions in self._hydrate():
            for i in positions:
                pending.append(hydrated.sample(int(i)))
                if len(pending) == self.batch_size:
                    yield default_collate(pending)
                    pending = []
        if pending:
            yield default_collate(pending)


def _tensor(
    array: np.ndarray, start: float, stop: float, per_day: int, n_channels: int
) -> torch.Tensor:
    """One span of the dense array as a ``(days, epochs_per_day, channels)`` tensor.

    The day axis is separated rather than left flat because it is the axis the
    pre-trained architectures take (LSM-2's ViT patches, Apple WBM's weekly
    tensors) and because it costs nothing: a span is a whole number of days by
    construction, so the reshape is a view.

    Copied rather than viewed: a view would keep the whole shard's array alive
    for as long as any sample referencing it, and a window is ~1.3 KiB.
    """
    start, stop = int(start), int(stop)
    length = stop - start
    if length <= 0 or length % per_day:
        # Not defensive noise: a store whose epoch_length_s does not match the
        # table it holds would otherwise reshape into silently wrong days.
        raise ValueError(
            f"span of {length} slots is not a whole number of days of {per_day} slots"
        )
    block = np.array(array[start:stop], copy=True).reshape(length // per_day, per_day, n_channels)
    return torch.from_numpy(block)


def build_loaders(
    config: ReaderConfig,
    *,
    batch_size: int,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Three loaders over one canonical store, split on ``participant_id``.

    Parameters
    ----------
    config : ReaderConfig
        The store and the window configuration.
    batch_size : int
        Windows per batch.
    num_workers : int, optional
        ``DataLoader`` workers. Each takes a disjoint slice of the shards, so a
        window is produced exactly once per pass regardless of this value.

    Returns
    -------
    tuple of DataLoader
        ``(pretrain_fit, pretrain_select, pretrain_held_out)``, in that order (``splits.PRETRAIN_SETS``).

    Notes
    -----
    ``shuffle=`` is not passed and cannot be: an ``IterableDataset`` shuffles
    itself. :meth:`CanonicalWindowDataset.set_epoch` is what re-randomises it.
    """
    root, filesystem = paths.resolve(config.data_root)
    shard_index = cohort_shards(
        root, epoch_length_s=config.epoch_length_s, filesystem=filesystem
    )
    regime = canonical.dataset_deployment_regime(root, filesystem=filesystem)

    parts = split_for(
        config, shard_index["participant_id"].astype(str).tolist(), root=root, filesystem=filesystem
    )

    loaders = []
    for split in PRETRAIN_SETS:
        dataset = CanonicalWindowDataset(
            config,
            parts[split],
            root=root,
            filesystem=filesystem,
            shard_index=shard_index,
            deployment_regime=regime,
        )
        loaders.append(
            DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, drop_last=False)
        )
    return tuple(loaders)


def config_from_args(args) -> ReaderConfig:
    """Build a :class:`ReaderConfig` from an argparse namespace.

    Every field is read with :func:`getattr` and the dataclass' own default, so
    a caller passing a partial namespace gets the documented defaults rather
    than an ``AttributeError`` naming a field they never heard of. ``data_root``,
    ``max_gap_days`` and ``day_start_hour`` are the exceptions -- there is no
    sensible default for *which store*, and none for a value-deciding gap budget
    or day start.
    """
    if not getattr(args, "data_root", None):
        raise ValueError("args.data_root is required: there is no default store")
    if getattr(args, "max_gap_days", None) is None:
        raise ValueError(
            "args.max_gap_days is required: it decides which windows exist, so it has no "
            f"default (the DL path's recommended value is {DEFAULT_MAX_GAP_DAYS})"
        )
    if getattr(args, "day_start_hour", None) is None:
        raise ValueError(
            "args.day_start_hour is required: it decides which hours a window holds, so it has "
            "no default (0 for calendar days, 12 for noon-to-noon days)"
        )

    fields = {f.name for f in dataclasses.fields(ReaderConfig)} - {"data_root"}
    supplied = {name: getattr(args, name) for name in fields if hasattr(args, name)}
    if "channels" in supplied and supplied["channels"] is not None:
        supplied["channels"] = tuple(supplied["channels"])
    return ReaderConfig(data_root=args.data_root, **supplied)


def get_datasets(args) -> tuple[DataLoader, DataLoader, DataLoader]:
    """``train_loader, val_loader, test_loader = get_datasets(args)``.

    The hand-over from the canonical tables to the models, and the only function
    in this module the modelling code needs to know about.

    Parameters
    ----------
    args : argparse.Namespace or SimpleNamespace
        Must carry ``data_root``. Everything else falls back to
        :class:`ReaderConfig`'s documented defaults; ``batch_size`` and
        ``num_workers`` default to 32 and 0.

    Returns
    -------
    tuple of DataLoader
        ``(pretrain_fit, pretrain_select, pretrain_held_out)``. See
        :class:`CanonicalWindowDataset` for what one item holds.
    """
    return build_loaders(
        config_from_args(args),
        batch_size=getattr(args, "batch_size", 32),
        num_workers=getattr(args, "num_workers", 0),
    )


__all__ = [
    "DEFAULT_CHANNELS",
    "DEFAULT_MAX_GAP_DAYS",
    "PRETRAIN_SETS",
    "CanonicalWindowDataset",
    "ReaderConfig",
    "ValidationSample",
    "build_loaders",
    "cohort_shards",
    "config_from_args",
    "get_datasets",
    "ResolvedSplit",
    "resolve_split",
    "select_windows",
    "split_for",
]

