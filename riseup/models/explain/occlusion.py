"""Block occlusion for the array networks: how much a channel, an hour of the day or a day of the window moves a unit's
prediction when it is marked missing.

**Captum's ``FeatureAblation``** (the ``captum`` package of
``riseup[explain]``), wrapped, with each block **marked missing through the
mask**:

- the input attributed is *present*, a tensor of ones the shape of the
  arrays, with baseline 0;
- the forward reads ``network(values, mask & present.bool())``, so an ablated
  slot is unobserved exactly as a gap is (``supervised.networks.slot_features``):
  its value never reaches a weight, and its flag says it is missing.

A block's value is then ``f(x) - f(x with the block's mask cleared)``, in the
output the predictions report (``fit.array_outputs``): a classifier's
**probability** of each explained class, a regressor's number in the
**target's units**. Positive means the block raised the output.

The blocks
    Each block is one channel's, in three kinds (:data:`BLOCKS`):

    - ``channel``: the channel over the whole window;
    - ``hour``: the channel at one hour of the day, over every day of the
      window (one slot where a day holds no whole hours, as integrated
      gradients' hour axis);
    - ``day``: the channel on one day of the window.

    The kinds overlap, so each is a ``FeatureAblation`` call of its own: a unit
    costs ``3 + C (1 + H + L)`` forward passes per output
    (:func:`forward_passes`).
Reading the answer
    Captum writes a block's value into every cell of the block, so one cell
    per block is read, never their sum. ``n_observed`` counts the block's
    observed slots; a block with none was missing already, and its value is
    NaN (Captum gives 0), as integrated gradients' cells with nothing observed
    are.
Unit-level networks only
    A sequence network reads several units at once, so its blocks would span
    units: it is refused.
What it shows, and what not
    A channel removed alone, while the others stay, shows the network an input
    it saw in training only as often as that channel went missing alone.
"""

from __future__ import annotations

import dataclasses
import typing as t

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from riseup.models import explain
from riseup.models.explain import gradients, tables

__all__ = ["BLOCKS", "Occlusion", "forward_passes", "mean_abs_rows", "occlusion", "unit_rows"]

#: The kinds of block, in the order they are computed and written (each an axis of ``attributions.parquet``).
BLOCKS: tuple[str, ...] = ("channel", "hour", "day")

_KEY = ["participant_id", "window_start", "window_end"]


@dataclasses.dataclass(frozen=True)
class Occlusion:
    """A network's block occlusion over some arrays, in memory.

    Attributes
    ----------
    values : dict
        Output -> block kind -> ``(n_units, n_positions, n_channels)``: each
        block's value, NaN where it observed nothing. ``n_positions`` is 1 for
        ``channel``, the hours of the day for ``hour``, the window's days for
        ``day``.
    observed : dict
        Block kind -> ``(n_units, n_positions, n_channels)`` int64: each block's
        observed slots.
    outputs : list of str
    scale : str
        ``probability`` or ``target_units``.
    n_forwards : int
        The unit forward passes made (:func:`forward_passes`).
    """

    values: dict[str, dict[str, np.ndarray]]
    observed: dict[str, np.ndarray]
    outputs: list[str]
    scale: str
    n_forwards: int


def _n_blocks(n_channels: int, epochs_per_day: int, window_len: int) -> dict[str, int]:
    cells, _ = gradients._hours(int(epochs_per_day))
    return {"channel": int(n_channels), "hour": cells * int(n_channels), "day": int(window_len) * int(n_channels)}


def forward_passes(n_units: int, *, n_channels: int, epochs_per_day: int, window_len: int, n_outputs: int = 1) -> int:
    """The unit forward passes block occlusion makes: per unit and output, one unablated pass per block kind and
    one per block, ``3 + C (1 + H + L)``."""
    blocks = _n_blocks(n_channels, epochs_per_day, window_len)
    return int(n_units) * int(n_outputs) * (len(BLOCKS) + sum(blocks.values()))


def _feature_masks(window_len: int, epochs_per_day: int, n_channels: int) -> dict[str, np.ndarray]:
    """Block kind -> ``(1, L, E, C)`` block ids: each slot's block, numbered from 0."""
    _, width = gradients._hours(epochs_per_day)
    day, slot, channel = np.meshgrid(np.arange(window_len), np.arange(epochs_per_day), np.arange(n_channels),
                                     indexing="ij")
    ids = {"channel": channel, "hour": (slot // width) * n_channels + channel, "day": day * n_channels + channel}
    return {kind: ids[kind][None].astype("int64") for kind in BLOCKS}


def _observed(mask: np.ndarray) -> dict[str, np.ndarray]:
    """Block kind -> each block's observed slots, ``(n, n_positions, C)``."""
    n, days, per_day, channels = mask.shape
    cells, width = gradients._hours(per_day)
    seen = mask.astype("int64")
    return {"channel": seen.sum(axis=(1, 2))[:, None, :],
            "hour": seen.reshape(n, days, cells, width, channels).sum(axis=(1, 3)),
            "day": seen.sum(axis=2)}


def _one_cell(found: np.ndarray, kind: str, width: int) -> np.ndarray:
    """One cell of each block of ``found`` (``(n, L, E, C)``, a block's value in each of its cells)."""
    if kind == "channel":
        return found[:, :1, 0, :]
    if kind == "hour":
        return found[:, 0, ::width, :]
    return found[:, :, 0, :]


def occlusion(model, inputs: t.Any, *, output_kind: str, outputs: list[str], targets: list[int],
              batch_size: int | None = None, progress: bool = False) -> Occlusion:
    """Captum's block occlusion of a kept network on its standardised arrays (module docstring).

    Parameters
    ----------
    model : supervised.base.SupervisedArrayModel or SupervisedArrayRegressor
        Restored and in evaluation mode (``artifacts.load_model``).
    inputs : data.arrays.ArrayInputs
        Unit level, standardised with the kept statistics, as the model reads them.
    output_kind : str
        The model's declared kind (``ModelSpec.output_kind``): ``probability`` or ``regression``.
    outputs : list of str
        The outputs explained (``fit.output_names``).
    targets : list of int
        Each output's column in the forward's result: a class index (1 for a
        binary task's positive class), 0 for a regressor.
    batch_size : int, optional
        Units per batch; the model's own when ``None``.
    progress : bool
        A ``tqdm`` bar over the blocks, batch by batch.

    Raises
    ------
    explain.ExplainRefused
        A sequence network, an output kind no network has, or ``captum`` not installed.
    """
    if inputs.level == "sequence":
        raise explain.ExplainRefused("block occlusion explains the unit-level networks: a sequence network reads "
                                     "several units at once, so its blocks would span units")
    if output_kind not in gradients.ARRAY_SCALES:
        raise explain.ExplainRefused(f"block occlusion explains a network's {sorted(gradients.ARRAY_SCALES)} "
                                     f"outputs, not {output_kind!r}")
    import torch

    attr = explain.require("captum.attr")
    base = gradients._forward(model, output_kind)
    made = [0]

    def forward(present, values, mask):
        made[0] += int(values.shape[0])
        return base(values, mask & present.bool())

    ablation = attr.FeatureAblation(forward)
    device = model.device_
    size = int(batch_size or model.batch_size)
    n, days, per_day, channels = inputs.values.shape
    _, width = gradients._hours(per_day)
    masks = {kind: torch.from_numpy(ids).to(device) for kind, ids in _feature_masks(days, per_day, channels).items()}
    n_blocks = _n_blocks(channels, per_day, days)
    observed = _observed(inputs.mask)
    found = {o: {kind: np.zeros(observed[kind].shape, dtype="float64") for kind in BLOCKS} for o in outputs}
    n_batches = -(-n // size) if n else 0
    bar = tqdm(total=n_batches * len(outputs) * sum(n_blocks.values()), desc="occlusion", unit="block",
               disable=not progress)
    for begin in range(0, n, size):
        rows = slice(begin, min(begin + size, n))
        values = torch.from_numpy(np.ascontiguousarray(inputs.values[rows])).to(device)
        mask = torch.from_numpy(np.ascontiguousarray(inputs.mask[rows])).to(device)
        present = torch.ones_like(values)
        for output, target in zip(outputs, targets):
            for kind in BLOCKS:
                result = ablation.attribute(present, baselines=0.0, target=int(target),
                                            additional_forward_args=(values, mask), feature_mask=masks[kind],
                                            perturbations_per_eval=1)
                # To the CPU first: MPS holds no float64 (Apple's GPU), so the cast must follow the move.
                found[output][kind][rows] = _one_cell(result.detach().cpu().double().numpy(), kind, width)
                bar.update(n_blocks[kind])
    bar.close()
    for output in outputs:
        for kind in BLOCKS:
            found[output][kind][observed[kind] == 0] = np.nan
    return Occlusion(values=found, observed=observed, outputs=list(outputs), scale=gradients.ARRAY_SCALES[output_kind],
                     n_forwards=int(made[0]))


def unit_rows(found: Occlusion, inputs: t.Any) -> pd.DataFrame:
    """``attributions.parquet`` rows of axes ``channel``, ``hour`` and ``day``, method ``occlusion``: each unit's
    blocks, positions as integrated gradients' (the hour of the day, the day of the window, from 0)."""
    keys = inputs.index[_KEY].reset_index(drop=True)
    frames = []
    for output in found.outputs:
        for c, channel in enumerate(inputs.channels):
            for kind in BLOCKS:
                values, seen = found.values[output][kind], found.observed[kind]
                for p in range(values.shape[1]):
                    position = None if kind == "channel" else p
                    frames.append(gradients._frame(keys, output, channel, kind, position, values[:, p, c],
                                                   seen[:, p, c]))
    if not frames:
        return tables.empty_attributions()
    rows = pd.concat(frames, ignore_index=True)
    rows["method"] = "occlusion"
    return rows.astype(tables.ATTRIBUTION_DTYPES)[tables.ATTRIBUTION_COLUMNS]


def mean_abs_rows(found: Occlusion, inputs: t.Any, *, n_people: int, round_: str = tables.ROUND_ALL) -> pd.DataFrame:
    """``importance.parquet`` rows: per channel (a group) and output, the mean over units of the absolute value of
    the channel's block, a unit that observed none of the channel counting 0 (its prediction does not move).
    ``round_`` is the rows' ``round`` (``tables.round_label``)."""
    rows = []
    for output in found.outputs:
        block = np.nan_to_num(found.values[output]["channel"][:, 0, :], nan=0.0)
        for c, channel in enumerate(inputs.channels):
            rows.append({"method": "occlusion", "kind": "group", "input": channel, "output": output,
                         "statistic": "mean_abs", "round": round_, "scale": found.scale,
                         "value": float(np.abs(block[:, c]).mean()) if len(block) else 0.0,
                         "ci_low": np.nan, "ci_high": np.nan, "n_people": int(n_people),
                         "n_units": int(len(block))})
    return pd.DataFrame(rows, columns=tables.IMPORTANCE_COLUMNS).astype(tables.IMPORTANCE_DTYPES)
