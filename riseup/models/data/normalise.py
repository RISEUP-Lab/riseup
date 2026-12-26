"""Population normalisation -- fitted once on the ``pretrain_fit`` set, kept beside the data.

The reader hands over values in native units (hourly ``steps`` reach the
thousands, ``hr_avg`` sits near 60), so an unnormalised shared-scale loss is
almost entirely a loss on steps. This module owns the fix, and three rules
shape it:

1. **Fitted on the ``pretrain_fit`` participants only.** Statistics that saw
   a ``pretrain_select`` or ``pretrain_held_out`` participant leak them into
   every model trained under those statistics.
2. **Fitted from the ``epochs`` table, not from windows.** At ``step_size=1``
   an interior hour appears in ``window_len`` windows and an edge hour in one,
   so a pass over windows weights hours unevenly. One read per shard of the
   table itself weights every observed hour once.
3. **Exact, in bounded memory.** Per channel the pass accumulates a count, a
   sum and a sum of squares (:class:`RunningMoments`). Those merge across
   shards, so the result equals the all-in-RAM answer while holding one shard
   at a time -- a cohort-scale hydration does not fit a typical cloud workspace's memory.

The file
--------

``<root>/normalisation/<slug>.json``, written by :func:`load_or_fit` when
absent or under ``overwrite=True``. It holds the statistics **and the settings
that decide them** (:data:`NORM_KEYS`): a run whose settings disagree with the
stored file is **refused**, never silently served statistics fitted for
something else -- the same rule as ``io/features``' ``config.json``. So is a
file fitted on another build of the canonical tables, when both builds are known
(:func:`fitted_on_another_build`), as ``riseup.run.windowing`` refuses to
resume a feature store over a rebuilt one. A build that never recorded itself as
finished counts as a build: statistics fitted on one record its id under a key of
their own (``io.features.UNFINISHED_BUILD_KEY``, beside a ``null``
``canonical_build_id``), and every record is compared with the root's last
recorded build, finished or not. The
fitted :class:`ChannelTransform` also travels inside every checkpoint, because
weights without their input transform cannot be run on another cohort.

Two statistics
--------------

``moments`` (:func:`load_or_fit`, :class:`ChannelTransform`) is the mean and SD of every observed
value, the default. ``robust`` (:func:`load_or_fit_robust`, :class:`RobustTransform`) is the median
and IQR of the ``pretrain_fit`` participants' **worn** hours, with a second, likelihood-target form of each
channel (log steps over hours with steps): the day tokeniser's.
A median does not merge from sums, so rule 3 holds there through a fixed-grid histogram
(:class:`RunningHistogram`), exact to half a declared bin (:data:`ROBUST_GRID`). The two live in
separate files; an objective declares which it reads (``statistic`` on its class).

A full pass over a cohort is a cohort-scale read: the caller picks the shards
(:func:`plan_shards`, spread across the store because shard order tracks
enrolment date) and prices them with ``io/budget`` before calling in.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import typing as t

import numpy as np
from tqdm.auto import tqdm

from riseup.models.io import runs
from riseup.preprocessing.io import budget, canonical, features, paths
from riseup.preprocessing.windowing.features.circadian import cosinor

if t.TYPE_CHECKING:  # torch stays out of the import graph of the fitting pass
    import pandas as pd
    import torch

#: Directory under a dataset root holding the fitted statistics.
NORMALISATION_DIRNAME: str = paths.NORMALISATION_DIRNAME

#: The settings that decide the statistics. Compared on every load; a
#: disagreement is a refusal. The counts and the timestamp are recorded beside
#: them and not compared. ``canonical_build_id`` is recorded beside them too and
#: compared apart (:func:`fitted_on_another_build`), because an unknown build is
#: not a different build: equality alone would refuse a record from before build
#: records existed. So is ``unfinished_build_id`` (``io.features.UNFINISHED_BUILD_KEY``),
#: written only for statistics fitted on a build that never recorded itself as
#: finished, so a record fitted on a finished build holds what it held before.
NORM_KEYS: tuple[str, ...] = ("epoch_length_s", "channels", "transforms", "split", "shards")

#: Channel -> transform applied before the z-score, for channels the caller
#: does not name. The vocabulary and the column binding are
#: ``cosinor.TRANSFORMS`` / ``cosinor.TRANSFORM_SIGNALS``; anything not listed
#: here is ``"raw"``.
DEFAULT_TRANSFORMS: dict[str, str] = {"steps": "log1p", "enmo": "log_mg_plus_1"}


def resolve_transforms(
    channels: t.Sequence[str], overrides: t.Mapping[str, str] | None = None
) -> tuple[str, ...]:
    """One transform per channel, in channel order, each checked against its column.

    Raises
    ------
    ValueError
        For an override naming a channel that is not carried, or a transform
        ``cosinor.check_transform_applies`` does not permit on that column.
    """
    overrides = dict(overrides or {})
    unknown = sorted(set(overrides) - set(channels))
    if unknown:
        raise ValueError(f"transform given for channel(s) not carried: {unknown}")
    resolved = []
    for channel in channels:
        transform = overrides.get(channel, DEFAULT_TRANSFORMS.get(channel, "raw"))
        cosinor.check_transform_applies(transform, channel)
        resolved.append(transform)
    return tuple(resolved)


@dataclasses.dataclass(frozen=True)
class ChannelTransform:
    """Per-channel ``transform -> z-score``, as pure data.

    ``NaN`` is preserved by :meth:`apply`: an unobserved slot stays loud until
    the tokeniser fills it, where the choice is visible beside the mask.

    Attributes
    ----------
    channels : tuple of str
        The channel axis, in order.
    transforms : tuple of str
        One of ``cosinor.TRANSFORMS`` per channel.
    mean, std : tuple of float
        Of the **transformed** values, over the ``pretrain_fit`` participants.
    """

    channels: tuple[str, ...]
    transforms: tuple[str, ...]
    mean: tuple[float, ...]
    std: tuple[float, ...]

    def __post_init__(self) -> None:
        n = len(self.channels)
        if not (len(self.transforms) == len(self.mean) == len(self.std) == n):
            raise ValueError("channels, transforms, mean and std must have one entry per channel")
        if any(not np.isfinite(s) or s <= 0 for s in self.std):
            raise ValueError(f"std must be finite and positive, got {self.std}")

    def _transformed(self, values: "torch.Tensor", inverse: bool = False) -> "torch.Tensor":
        return _torch_transform(values, self.transforms, inverse=inverse)

    def apply(self, values: "torch.Tensor") -> "torch.Tensor":
        """Native units -> normalised. ``values`` is ``(..., n_channels)``; NaN stays NaN.

        The torch counterpart of ``cosinor.apply_transform`` (a test pins the
        two together). It does not re-check for negative values -- that would
        cost a device sync per batch; the fitting pass goes through the numpy
        function, which raises on one.
        """
        mean = values.new_tensor(self.mean)
        std = values.new_tensor(self.std)
        return (self._transformed(values) - mean) / std

    def invert(self, values: "torch.Tensor") -> "torch.Tensor":
        """Normalised -> native units."""
        mean = values.new_tensor(self.mean)
        std = values.new_tensor(self.std)
        return self._transformed(values * std + mean, inverse=True)

    def state_dict(self) -> dict[str, list]:
        """Plain lists, so it rides inside a checkpoint and a JSON file alike."""
        return {k: list(v) for k, v in dataclasses.asdict(self).items()}

    @classmethod
    def from_state_dict(cls, state: t.Mapping[str, t.Sequence]) -> "ChannelTransform":
        return cls(**{f.name: tuple(state[f.name]) for f in dataclasses.fields(cls)})


def _torch_transform(
    values: "torch.Tensor", transforms: t.Sequence[str], *, inverse: bool = False
) -> "torch.Tensor":
    """``cosinor.apply_transform`` per channel, in torch: the one definition both transforms apply."""
    import torch

    columns = []
    for index, transform in enumerate(transforms):
        x = values[..., index]
        if transform == "log1p":
            x = torch.expm1(x) if inverse else torch.log1p(x)
        elif transform == "log_mg_plus_1":
            x = (
                torch.expm1(x) / cosinor.MG_PER_G
                if inverse
                else torch.log1p(x * cosinor.MG_PER_G)
            )
        columns.append(x)
    return torch.stack(columns, dim=-1)


class RunningMoments:
    """Streaming per-channel count, sum and sum of squares, in float64.

    Mergeable, so shards can be reduced independently and in any order; the
    result is the exact population mean and standard deviation of everything
    seen. NumPy on the CPU by design: MPS has no float64, and a sum of squares
    over ~10^9 values is where float32 stops being exact enough.
    """

    def __init__(self, n_channels: int) -> None:
        self.n = np.zeros(n_channels, dtype=np.int64)
        self.sum = np.zeros(n_channels, dtype=np.float64)
        self.sum_sq = np.zeros(n_channels, dtype=np.float64)

    def update(self, channel: int, values: np.ndarray) -> None:
        """Add one channel's values; non-finite entries are not observations."""
        values = np.asarray(values, dtype=np.float64)
        values = values[np.isfinite(values)]
        self.n[channel] += values.size
        self.sum[channel] += values.sum()
        self.sum_sq[channel] += np.square(values).sum()

    def merge(self, other: "RunningMoments") -> None:
        self.n += other.n
        self.sum += other.sum
        self.sum_sq += other.sum_sq

    def finalise(self) -> tuple[np.ndarray, np.ndarray]:
        """``(mean, std)`` per channel (population std).

        Raises
        ------
        ValueError
            If a channel has fewer than two observations or no spread: a
            z-score by zero is a computed-nothing that would read as data.
        """
        if np.any(self.n < 2):
            raise ValueError(f"a channel has fewer than two observed values: n={self.n.tolist()}")
        mean = self.sum / self.n
        variance = np.maximum(self.sum_sq / self.n - np.square(mean), 0.0)
        if np.any(variance <= 0):
            raise ValueError(f"a channel has no spread: variance={variance.tolist()}")
        return mean, np.sqrt(variance)


def slug_for(*, epoch_length_s: int, channels: t.Sequence[str], statistic: str = "moments") -> str:
    """The file's stem: what it is statistics *of*. Everything else is compared, not named.

    The robust statistic (:func:`load_or_fit_robust`) lives in its own file, ``_robust`` appended, so a
    root may hold both for one set of channels.
    """
    if statistic not in STATISTICS:
        raise ValueError(f"statistic must be one of {STATISTICS}, got {statistic!r}")
    stem = f"E{int(epoch_length_s)}_{'-'.join(channels)}"
    return stem if statistic == "moments" else f"{stem}_{statistic}"


def normalisation_path(root: paths.StorePath, slug: str) -> paths.StorePath:
    return paths.join(root, NORMALISATION_DIRNAME, f"{slug}.json")


def plan_shards(
    shard_index: "pd.DataFrame", participant_ids: t.Iterable[str], n_shards: int
) -> list[int]:
    """Which shards a bounded pass reads: ``n_shards`` spread across the store, 0 for all.

    Only shards holding one of ``participant_ids`` are candidates. Spread rather
    than a prefix because shard order tracks ``participant_id``, which in a
    cohort may track enrolment date (``io/budget.select_shards``). The one rule for
    both bounded passes: the normalisation fit (``pretrain_fit`` participants) and the
    validation sample (``pretrain_select`` participants, ``reader.ValidationSample``).
    """
    if n_shards < 0:
        raise ValueError(f"n_shards must be 0 (all) or positive, got {n_shards!r}")
    mine = set(map(str, participant_ids))
    holding = shard_index.loc[shard_index["participant_id"].astype(str).isin(mine), "shard_idx"]
    candidates = sorted({int(s) for s in holding})
    if not candidates:
        raise ValueError("no shard holds any of these participants")
    if n_shards == 0 or n_shards >= len(candidates):
        return candidates
    return budget.select_shards(candidates, n_shards, mode="spread")


def fit(
    root: paths.StorePath,
    *,
    epoch_length_s: int,
    channels: t.Sequence[str],
    transforms: t.Sequence[str],
    train_ids: t.Iterable[str],
    shard_index: "pd.DataFrame",
    shards: t.Sequence[int],
    filesystem=None,
    require_complete: bool = True,
    progress: bool = True,
) -> tuple[ChannelTransform, dict[str, t.Any]]:
    """One streaming pass over ``shards`` of the ``epochs`` table -> the fitted transform.

    Reads only ``pretrain_fit`` participants (the filter is applied at the read, as in
    the reader), one shard in memory at a time.

    Returns
    -------
    tuple
        The :class:`ChannelTransform`, and the counts the record carries:
        ``n_participants`` and per-channel ``n_values``.
    """
    mine = set(map(str, train_ids))
    index = shard_index.assign(participant_id=shard_index["participant_id"].astype(str))
    moments = RunningMoments(len(channels))
    n_participants = 0

    for shard in tqdm(list(shards), desc="normalisation", unit="shard", disable=not progress):
        members = sorted(
            set(index.loc[index["shard_idx"] == shard, "participant_id"]) & mine
        )
        if not members:
            continue
        epochs = canonical.read_canonical_tables(
            root,
            tables=["epochs"],
            epoch_length_s=epoch_length_s,
            participant_ids=members,
            filesystem=filesystem,
            require_complete=require_complete,
            progress=False,
        )["epochs"]
        n_participants += int(epochs["participant_id"].nunique())
        for position, (channel, transform) in enumerate(zip(channels, transforms)):
            if channel not in epochs.columns:
                raise ValueError(f"the epochs table has no column {channel!r}")
            raw = epochs[channel].to_numpy(dtype="float64", na_value=np.nan)
            moments.update(position, cosinor.apply_transform(raw, transform))

    mean, std = moments.finalise()
    transform = ChannelTransform(
        channels=tuple(channels),
        transforms=tuple(transforms),
        mean=tuple(float(m) for m in mean),
        std=tuple(float(s) for s in std),
    )
    return transform, {
        "n_participants": n_participants,
        "n_values": {c: int(n) for c, n in zip(channels, moments.n)},
    }


def _comparable(value: t.Any) -> t.Any:
    # JSON round-trips tuples as lists; compare in JSON's own terms.
    return json.loads(json.dumps(value))


def read_record(root: paths.StorePath, slug: str, *, filesystem=None) -> dict | None:
    """The stored record, or ``None`` when there is none."""
    path = normalisation_path(root, slug)
    if not paths.exists(path, filesystem):
        return None
    return json.loads(paths.read_text(path, filesystem))


def fitted_on_another_build(record: t.Mapping[str, t.Any] | None, build_id: str | None) -> bool:
    """Whether ``record``'s statistics were fitted on another build of the canonical tables than ``build_id``.

    ``build_id`` is the root's last recorded build, finished or not
    (``runs.BuildRead.current``); the record's build is read the same way
    (``io.features.build_read``: its ``canonical_build_id``, or the id of the
    unfinished build it was fitted on). True only when both builds are known and
    differ. ``None`` on either side is *unknown*, never *out of date*
    (``io/canonical.is_other_build``): a record fitted before build records
    existed, or a store without one, is reused. A known mismatch is refused
    because a rebuild can change the values the statistics describe (a wear
    rule, an adapter fix), and the run that reused them would record the new
    build beside the old build's statistics.
    """
    return canonical.is_other_build(features.build_read(record or {}), build_id)


def load_or_fit(
    root: paths.StorePath,
    *,
    epoch_length_s: int,
    channels: t.Sequence[str],
    transforms: t.Sequence[str],
    train_ids: t.Iterable[str],
    split: t.Mapping[str, t.Any],
    shard_index: "pd.DataFrame",
    shards: t.Sequence[int],
    filesystem=None,
    overwrite: bool = False,
    require_complete: bool = True,
    progress: bool = True,
) -> tuple[ChannelTransform, dict[str, t.Any], bool]:
    """The root's normalisation for these settings: loaded when present, fitted when not.

    Parameters
    ----------
    split : mapping
        ``splits.describe(...)`` of the split ``train_ids`` came from. Compared,
        so statistics fitted under one split are never served under another.
    shards : sequence of int
        The shards a fit reads (:func:`plan_shards`); priced by the caller.
    overwrite : bool
        Refit and replace the file instead of comparing against it.

    Returns
    -------
    tuple
        ``(transform, record, fitted)`` -- ``fitted`` is False when the file
        was reused.

    Raises
    ------
    ValueError
        When a stored file disagrees on any of :data:`NORM_KEYS`, or was fitted on
        another build of the canonical tables (:func:`fitted_on_another_build`).
        A fit over any number of participants is made
        (computing is never refused for a small cohort); one with fewer than two
        observed values of a channel is refused by :func:`fit`.
    """
    slug = slug_for(epoch_length_s=epoch_length_s, channels=channels)
    requested = {
        "epoch_length_s": int(epoch_length_s),
        "channels": list(channels),
        "transforms": list(transforms),
        "split": dict(split),
        "shards": [int(s) for s in shards],
    }

    # None is "unknown", never "out of date" (runs.read_build).
    build = runs.read_build(root, filesystem=filesystem)
    stored = _stored_record(root, slug, requested, keys=NORM_KEYS, build=build,
                            filesystem=filesystem, overwrite=overwrite)
    if stored is not None:
        return ChannelTransform.from_state_dict(stored["statistics"]), stored, False

    transform, counts = fit(
        root,
        epoch_length_s=epoch_length_s,
        channels=channels,
        transforms=transforms,
        train_ids=train_ids,
        shard_index=shard_index,
        shards=shards,
        filesystem=filesystem,
        require_complete=require_complete,
        progress=progress,
    )
    record = _write_record(root, slug, requested, transform, counts, build=build, filesystem=filesystem)
    return transform, record, True


def _stored_record(
    root: paths.StorePath,
    slug: str,
    requested: t.Mapping[str, t.Any],
    *,
    keys: t.Sequence[str],
    build: runs.BuildRead,
    filesystem,
    overwrite: bool,
) -> dict | None:
    """The stored record when it may be served for ``requested``; ``None`` when there is none (or ``overwrite``).

    The one refusal both fits share: a record disagreeing on any of ``keys``, or
    fitted on another build of the canonical tables than ``build``'s current one
    (finished or not), is refused rather than served.
    """
    stored = None if overwrite else read_record(root, slug, filesystem=filesystem)
    if stored is None:
        return None
    differing = {
        key: {"stored": stored.get(key), "requested": _comparable(requested[key])}
        for key in keys
        if _comparable(stored.get(key)) != _comparable(requested[key])
    }
    if differing:
        raise ValueError(
            f"the normalisation at {normalisation_path(root, slug)} was fitted under "
            f"different settings -- {differing}. Statistics fitted for one split, "
            "transform or shard sample must not be served under another. Re-run with "
            "overwrite to refit."
        )
    if fitted_on_another_build(stored, build.current):
        raise ValueError(
            f"the normalisation at {normalisation_path(root, slug)} was fitted on build "
            f"{features.build_read(stored)} of the canonical tables, and {build.since()}. "
            "Statistics of one build must not standardise another. Re-run with overwrite to refit."
        )
    return stored


def _write_record(
    root: paths.StorePath,
    slug: str,
    requested: t.Mapping[str, t.Any],
    transform: "ChannelTransform | RobustTransform",
    counts: t.Mapping[str, t.Any],
    *,
    build: runs.BuildRead,
    filesystem,
) -> dict:
    record = {
        **requested,
        "statistics": transform.state_dict(),
        **counts,
        "canonical_build_id": build.canonical_build_id,
        # Only for a build that never recorded itself as finished: a record on any other holds what it held before.
        **build.unfinished(),
        "fitted_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }
    path = normalisation_path(root, slug)
    paths.mkdir(paths.parent(path), filesystem)
    paths.write_bytes(path, json.dumps(record, indent=2).encode(), filesystem)
    return record


# --- the robust statistic: median and IQR over worn hours ---------------------------------------
#
# The day tokeniser standardises by the median and interquartile range of its pretrain_fit participants'
# worn hours: population statistics, fitted once and held fixed, so
# between-person differences survive. A median is not mergeable from a count and two sums, so the fit
# streams each shard into a fixed-grid histogram (:class:`RunningHistogram`), exact to half a bin, and
# reads the quantiles off it at the end. The grid is declared per (channel, transform) and recorded.

#: The two statistics a fit computes: ``moments`` (mean and SD over every observed value, :func:`fit`)
#: and ``robust`` (median and IQR over worn hours, :func:`fit_robust`). An objective declares its own
#: (``statistic`` on the class); ``moments`` where it declares none.
STATISTICS: tuple[str, ...] = ("moments", "robust")

#: The target forms the robust fit computes beside the input's: ``raw`` is the value itself;
#: ``log_positive`` its log where it is above zero and NaN otherwise.
TARGET_TRANSFORMS: tuple[str, ...] = ("raw", "log_positive")

#: Each channel's target form, for a likelihood whose continuous part sees only some values: the hurdle
#: model scores zero steps as a point mass, so its Gaussian sees log S over S > 0 only.
#: A channel not listed is ``raw``.
ROBUST_TARGET_TRANSFORMS: dict[str, str] = {"steps": "log_positive"}

#: The histogram grid of each (channel, transform) the robust fit accepts: ``(lower, upper, width)`` on
#: the transformed scale. Half the width bounds every quantile's error; it is recorded in the file, and a
#: pair not listed is refused, naming it. Hourly steps reach a few tens of thousands, so their logs stay
#: below 12; a heart rate stays below 300 bpm.
ROBUST_GRID: dict[tuple[str, str], tuple[float, float, float]] = {
    ("steps", "log1p"): (0.0, 12.0, 1e-3),
    ("steps", "log_positive"): (-12.0, 12.0, 1e-3),
    ("hr_avg", "raw"): (0.0, 300.0, 1e-2),
}

#: The settings that decide the robust statistics. Compared on every load, as :data:`NORM_KEYS` are.
ROBUST_NORM_KEYS: tuple[str, ...] = (
    "statistic", "epoch_length_s", "channels", "transforms", "target_transforms", "worn_column", "grid",
    "split", "shards",
)


class RunningHistogram:
    """Counts of values on a fixed grid, mergeable across shards; quantiles to within half a bin.

    Bin ``i`` holds ``[lower + i * width, lower + (i + 1) * width)``; two more bins hold the values below
    ``lower`` and at or above ``upper``. A quantile is read as ``numpy.quantile``'s ``linear`` method reads
    it -- the order statistics either side of ``q * (n - 1)``, interpolated -- with each order statistic
    replaced by its bin's midpoint, so it is within ``width / 2`` of the exact answer.
    """

    def __init__(self, lower: float, upper: float, width: float) -> None:
        if not (np.isfinite(lower) and np.isfinite(upper) and width > 0 and upper > lower):
            raise ValueError(f"a histogram grid needs lower < upper and width > 0, got {lower}, {upper}, {width}")
        n_bins = int(round((upper - lower) / width))
        if not np.isclose(lower + n_bins * width, upper):
            raise ValueError(f"width {width} does not tile [{lower}, {upper})")
        self.grid = (float(lower), float(upper), float(width))
        self.n_bins = n_bins
        self.counts = np.zeros(n_bins + 2, dtype=np.int64)

    @property
    def n(self) -> int:
        return int(self.counts.sum())

    @property
    def n_outside(self) -> int:
        """Values below the grid or at or above its top: counted, never placed."""
        return int(self.counts[0] + self.counts[-1])

    def update(self, values: np.ndarray) -> None:
        lower, _, width = self.grid
        x = np.asarray(values, dtype=np.float64).ravel()
        x = x[np.isfinite(x)]
        index = np.clip(np.floor((x - lower) / width).astype(np.int64) + 1, 0, self.n_bins + 1)
        self.counts += np.bincount(index, minlength=self.n_bins + 2)

    def merge(self, other: "RunningHistogram") -> None:
        if other.grid != self.grid:
            raise ValueError(f"cannot merge histograms on different grids, {self.grid} and {other.grid}")
        self.counts += other.counts

    def quantile(self, q: float) -> float:
        """The ``q`` quantile, to within half a bin. Refused below two values, or where it leaves the grid."""
        n = self.n
        if n < 2:
            raise ValueError(f"a quantile needs at least 2 values, got {n}")
        position = q * (n - 1)
        k = int(np.floor(position))
        cumulative = np.cumsum(self.counts)
        bins = np.searchsorted(cumulative, [k, min(k + 1, n - 1)], side="right")
        if (bins == 0).any() or (bins == self.n_bins + 1).any():
            raise ValueError(
                f"the {q} quantile falls outside the grid {self.grid}: widen the grid in ROBUST_GRID"
            )
        lower, _, width = self.grid
        mid = lower + (bins - 0.5) * width
        return float(mid[0] + (position - k) * (mid[1] - mid[0]))


def _numpy_target(values: np.ndarray, target: str) -> np.ndarray:
    if target == "log_positive":
        out = np.full(values.shape, np.nan)
        positive = values > 0
        out[positive] = np.log(values[positive])
        return out
    return values


@dataclasses.dataclass(frozen=True)
class RobustTransform:
    """Per-channel ``transform -> (x - median) / IQR``, with a likelihood target scaled the same way.

    The robust sibling of :class:`ChannelTransform`, with the same :meth:`apply` and :meth:`invert`, so
    ``objectives.prepare`` reads either. ``NaN`` is preserved.

    Attributes
    ----------
    channels, transforms : tuple of str
        The channel axis and the input transform of each (``cosinor.TRANSFORMS``).
    centre, scale : tuple of float
        The median and IQR of each **transformed** channel over the ``pretrain_fit`` participants' worn hours.
    target_transforms : tuple of str
        Each channel's target form (:data:`TARGET_TRANSFORMS`).
    target_centre, target_scale : tuple of float
        The median and IQR of each target form over the same hours (and values above zero, for
        ``log_positive``).
    """

    channels: tuple[str, ...]
    transforms: tuple[str, ...]
    centre: tuple[float, ...]
    scale: tuple[float, ...]
    target_transforms: tuple[str, ...]
    target_centre: tuple[float, ...]
    target_scale: tuple[float, ...]

    def __post_init__(self) -> None:
        n = len(self.channels)
        fields = (self.transforms, self.centre, self.scale, self.target_transforms, self.target_centre,
                  self.target_scale)
        if any(len(f) != n for f in fields):
            raise ValueError("every field of a RobustTransform has one entry per channel")
        if any(not np.isfinite(s) or s <= 0 for s in (*self.scale, *self.target_scale)):
            raise ValueError(f"every IQR must be finite and positive, got {self.scale}, {self.target_scale}")
        unknown = sorted(set(self.target_transforms) - set(TARGET_TRANSFORMS))
        if unknown:
            raise ValueError(f"target transforms are {TARGET_TRANSFORMS}, got {unknown}")

    def apply(self, values: "torch.Tensor") -> "torch.Tensor":
        """Native units -> the encoder's input scale. ``values`` is ``(..., n_channels)``; NaN stays NaN."""
        return (_torch_transform(values, self.transforms) - values.new_tensor(self.centre)) / values.new_tensor(
            self.scale
        )

    def invert(self, values: "torch.Tensor") -> "torch.Tensor":
        """The encoder's input scale -> native units."""
        native = values * values.new_tensor(self.scale) + values.new_tensor(self.centre)
        return _torch_transform(native, self.transforms, inverse=True)

    def apply_target(self, values: "torch.Tensor") -> "torch.Tensor":
        """Native units -> the likelihood's target scale; NaN where the target form is undefined (S = 0)."""
        import torch

        columns = []
        for index, target in enumerate(self.target_transforms):
            x = values[..., index]
            if target == "log_positive":
                x = torch.where(x > 0, torch.log(x.clamp(min=torch.finfo(x.dtype).tiny)),
                                torch.full_like(x, float("nan")))
            columns.append((x - self.target_centre[index]) / self.target_scale[index])
        return torch.stack(columns, dim=-1)

    def state_dict(self) -> dict[str, t.Any]:
        """Plain lists and a ``kind``, so :func:`transform_from_state_dict` knows which transform it holds."""
        return {"kind": "robust", **{k: list(v) for k, v in dataclasses.asdict(self).items()}}

    @classmethod
    def from_state_dict(cls, state: t.Mapping[str, t.Any]) -> "RobustTransform":
        return cls(**{f.name: tuple(state[f.name]) for f in dataclasses.fields(cls)})


def transform_from_state_dict(state: t.Mapping[str, t.Any]) -> "ChannelTransform | RobustTransform":
    """Either transform from its ``state_dict``: a ``kind`` of ``robust`` is a :class:`RobustTransform`, no
    ``kind`` a :class:`ChannelTransform` (every record and artifact from before the robust statistic)."""
    kind = state.get("kind")
    if kind is None:
        return ChannelTransform.from_state_dict(state)
    if kind == "robust":
        return RobustTransform.from_state_dict(state)
    raise ValueError(f"unknown transform kind {kind!r}")


def _grid(channel: str, transform: str) -> tuple[float, float, float]:
    if (channel, transform) not in ROBUST_GRID:
        raise ValueError(
            f"the robust statistic has no histogram grid for {channel!r} under {transform!r}; it is declared "
            f"for {sorted(ROBUST_GRID)} (normalise.ROBUST_GRID)"
        )
    return ROBUST_GRID[(channel, transform)]


def robust_target_transforms(channels: t.Sequence[str]) -> tuple[str, ...]:
    """Each channel's target form (:data:`ROBUST_TARGET_TRANSFORMS`; ``raw`` where none is declared)."""
    return tuple(ROBUST_TARGET_TRANSFORMS.get(c, "raw") for c in channels)


def fit_robust(
    root: paths.StorePath,
    *,
    epoch_length_s: int,
    channels: t.Sequence[str],
    transforms: t.Sequence[str],
    worn_column: str,
    train_ids: t.Iterable[str],
    shard_index: "pd.DataFrame",
    shards: t.Sequence[int],
    filesystem=None,
    require_complete: bool = True,
    progress: bool = True,
) -> tuple[RobustTransform, dict[str, t.Any]]:
    """One streaming pass over ``shards`` of the ``epochs`` table -> the median and IQR of every channel.

    Reads only ``pretrain_fit`` participants, one shard at a time, as :func:`fit` does, and keeps only their
    **worn** hours: ``worn_column`` True, with ``<NA>`` read as not worn, explicitly. Of each channel it
    keeps the transformed input and its target form (:func:`robust_target_transforms`) over the worn
    hours carrying a value -- above zero too for ``log_positive``.

    Returns
    -------
    tuple
        The :class:`RobustTransform`, and the counts the record carries: ``n_participants``, and per
        channel ``n_values`` and ``n_outside_grid`` of the input and the target.
    """
    targets = robust_target_transforms(channels)
    inputs = [RunningHistogram(*_grid(c, tr)) for c, tr in zip(channels, transforms)]
    outputs = [RunningHistogram(*_grid(c, tr)) for c, tr in zip(channels, targets)]
    mine = set(map(str, train_ids))
    index = shard_index.assign(participant_id=shard_index["participant_id"].astype(str))
    n_participants = 0

    for shard in tqdm(list(shards), desc="normalisation (robust)", unit="shard", disable=not progress):
        members = sorted(set(index.loc[index["shard_idx"] == shard, "participant_id"]) & mine)
        if not members:
            continue
        epochs = canonical.read_canonical_tables(
            root,
            tables=["epochs"],
            epoch_length_s=epoch_length_s,
            participant_ids=members,
            filesystem=filesystem,
            require_complete=require_complete,
            progress=False,
        )["epochs"]
        absent = [c for c in (*channels, worn_column) if c not in epochs.columns]
        if absent:
            raise ValueError(f"the epochs table has no column(s) {absent}")
        n_participants += int(epochs["participant_id"].nunique())
        worn = epochs[worn_column].astype("boolean").fillna(False).to_numpy(dtype=bool)
        for position, (channel, transform, target) in enumerate(zip(channels, transforms, targets)):
            raw = epochs[channel].to_numpy(dtype="float64", na_value=np.nan)[worn]
            inputs[position].update(cosinor.apply_transform(raw, transform))
            outputs[position].update(_numpy_target(raw, target))

    def median_iqr(histograms):
        centre = tuple(h.quantile(0.5) for h in histograms)
        scale = tuple(h.quantile(0.75) - h.quantile(0.25) for h in histograms)
        return centre, scale

    centre, scale = median_iqr(inputs)
    target_centre, target_scale = median_iqr(outputs)
    transform = RobustTransform(
        channels=tuple(channels), transforms=tuple(transforms), centre=centre, scale=scale,
        target_transforms=targets, target_centre=target_centre, target_scale=target_scale,
    )
    return transform, {
        "n_participants": n_participants,
        "n_values": {"input": {c: h.n - h.n_outside for c, h in zip(channels, inputs)},
                     "target": {c: h.n - h.n_outside for c, h in zip(channels, outputs)}},
        "n_outside_grid": {"input": {c: h.n_outside for c, h in zip(channels, inputs)},
                           "target": {c: h.n_outside for c, h in zip(channels, outputs)}},
    }


def load_or_fit_robust(
    root: paths.StorePath,
    *,
    epoch_length_s: int,
    channels: t.Sequence[str],
    transforms: t.Sequence[str],
    worn_column: str,
    train_ids: t.Iterable[str],
    split: t.Mapping[str, t.Any],
    shard_index: "pd.DataFrame",
    shards: t.Sequence[int],
    filesystem=None,
    overwrite: bool = False,
    require_complete: bool = True,
    progress: bool = True,
) -> tuple[RobustTransform, dict[str, t.Any], bool]:
    """The root's robust normalisation for these settings: loaded when present, fitted when not.

    :func:`load_or_fit`'s contract for the robust statistic: the record sits at its own slug
    (``..._robust.json``), is compared on :data:`ROBUST_NORM_KEYS` and refused when it disagrees or was
    fitted on another build, and holds quantiles and counts only -- never a histogram or an id.

    Returns
    -------
    tuple
        ``(transform, record, fitted)`` -- ``fitted`` is False when the file was reused.
    """
    targets = robust_target_transforms(channels)
    slug = slug_for(epoch_length_s=epoch_length_s, channels=channels, statistic="robust")
    pairs = [*zip(channels, transforms), *zip(channels, targets)]
    requested = {
        "statistic": "robust",
        "epoch_length_s": int(epoch_length_s),
        "channels": list(channels),
        "transforms": list(transforms),
        "target_transforms": list(targets),
        "worn_column": str(worn_column),
        "grid": {f"{c}/{tr}": list(_grid(c, tr)) for c, tr in pairs},
        "split": dict(split),
        "shards": [int(s) for s in shards],
    }
    build = runs.read_build(root, filesystem=filesystem)
    stored = _stored_record(root, slug, requested, keys=ROBUST_NORM_KEYS, build=build,
                            filesystem=filesystem, overwrite=overwrite)
    if stored is not None:
        return RobustTransform.from_state_dict(stored["statistics"]), stored, False
    transform, counts = fit_robust(
        root, epoch_length_s=epoch_length_s, channels=channels, transforms=transforms, worn_column=worn_column,
        train_ids=train_ids, shard_index=shard_index, shards=shards, filesystem=filesystem,
        require_complete=require_complete, progress=progress,
    )
    record = _write_record(root, slug, requested, transform, counts, build=build, filesystem=filesystem)
    return transform, record, True


__all__ = [
    "DEFAULT_TRANSFORMS",
    "NORMALISATION_DIRNAME",
    "NORM_KEYS",
    "ROBUST_GRID",
    "ROBUST_NORM_KEYS",
    "ROBUST_TARGET_TRANSFORMS",
    "STATISTICS",
    "TARGET_TRANSFORMS",
    "ChannelTransform",
    "RobustTransform",
    "RunningHistogram",
    "RunningMoments",
    "fit",
    "fit_robust",
    "fitted_on_another_build",
    "load_or_fit",
    "load_or_fit_robust",
    "normalisation_path",
    "plan_shards",
    "read_record",
    "resolve_transforms",
    "robust_target_transforms",
    "slug_for",
    "transform_from_state_dict",
]
