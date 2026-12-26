"""Integrated gradients for the array networks: which days, hours and channels drive a unit's prediction.

**Captum's ``IntegratedGradients``** (Sundararajan
et al. 2017; the ``captum`` package of ``riseup[explain]``), wrapped: the
gradient of the network's output with respect to its input array, averaged
along the straight path from a **baseline** to the unit, times the unit's
distance from the baseline. Its defining property is **completeness**: a
unit's attributions add up to its output minus the baseline's output, up to the
path integral's numerical error, which falls as ``n_steps`` grows (Captum's
convergence delta; :class:`GradientAttributions` records the largest).

The baseline
    **Zero in the standardised space** a kept network reads
    (``data.arrays.standardise``): every observed slot at its channel's training
    mean (``models.data.normalise``), the mask unchanged. So a slot's
    attribution says how much its distance from the mean pushed the
    prediction.
Masked slots get no attribution
    An unobserved slot is ``0`` with ``mask`` False, equal to the baseline, and
    the network reads its value through the mask (``supervised.networks.slot_features``),
    so its attribution is exactly zero: there is nothing there to attribute.
    The reductions count the observed slots in each cell (``n_observed``) and a
    cell with none -- a gap day, an hour never recorded -- is NaN, never a
    zero that reads as "no effect" (``tables.assert_attributions``).
What is attributed
    The output the predictions report (``fit.array_outputs``): a classifier's
    **probability** of each explained class (the positive class of a binary
    task), a regressor's number in the **target's units**.
Never the full array
    The attributions are summed per unit -- per channel, per hour of the day,
    per day of the window (:func:`unit_rows`) -- and averaged per person into
    one day-by-hour map per channel (:func:`person_rows`); the array itself is
    held in memory one batch at a time and written nowhere.
"""

from __future__ import annotations

import dataclasses
import typing as t

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from riseup.models import explain
from riseup.models.explain import tables

__all__ = ["ARRAY_SCALES", "GradientAttributions", "integrated_gradients", "mean_abs_rows", "person_rows", "unit_rows"]

#: The space an array network's attributions are in, by its declared output kind (``ModelSpec.output_kind``).
ARRAY_SCALES: dict[str, str] = {"probability": "probability", "regression": "target_units"}

_KEY = ["participant_id", "window_start", "window_end"]


@dataclasses.dataclass(frozen=True)
class GradientAttributions:
    """A network's integrated gradients over some arrays, in memory.

    Attributes
    ----------
    values : dict
        Output -> attributions of ``inputs.values``' shape (float64).
    outputs : list of str
    scale : str
        ``tables.SCALES``: ``probability`` or ``target_units``.
    delta : float
        The largest absolute completeness gap over every unit and output:
        ``|sum of attributions - (f(x) - f(baseline))|`` (Captum's convergence delta).
    n_steps : int
    """

    values: dict[str, np.ndarray]
    outputs: list[str]
    scale: str
    delta: float
    n_steps: int


def _forward(model, output_kind: str):
    """The network's reported outputs, differentiable: probabilities per class, or the number in the target's units."""
    import torch

    network = model.network_

    def forward(values, *extra):
        logits = network(values, *extra).float()
        if output_kind == "regression":
            return logits[:, :1] * float(model.target_sd_) + float(model.target_mean_)
        if logits.shape[-1] == 1:
            positive = torch.sigmoid(logits[:, 0])
            return torch.stack([1 - positive, positive], dim=-1)
        return torch.softmax(logits, dim=-1)

    return forward


def integrated_gradients(model, inputs: t.Any, *, output_kind: str, outputs: list[str], targets: list[int],
                         n_steps: int, batch_size: int | None = None, progress: bool = False) -> GradientAttributions:
    """Captum's integrated gradients of a kept network on its standardised arrays (module docstring).

    Parameters
    ----------
    model : supervised.base.SupervisedArrayModel or SupervisedArrayRegressor
        Restored and in evaluation mode (``artifacts.load_model``).
    inputs : data.arrays.ArrayInputs
        Standardised with the kept statistics, as the model reads them.
    output_kind : str
        The model's declared kind (``ModelSpec.output_kind``): ``probability`` or ``regression``.
    outputs : list of str
        The outputs explained (``fit.output_names``).
    targets : list of int
        Each output's column in the forward's result: a class index (1 for a
        binary task's positive class), 0 for a regressor.
    n_steps : int
        Points along the path (Captum's Gauss-Legendre rule): the setting the
        completeness error falls with.
    batch_size : int, optional
        Units per batch; the model's own when ``None``.
    progress : bool
        A ``tqdm`` bar over the batches.

    Raises
    ------
    explain.ExplainRefused
        ``captum`` not installed, or an output kind no network has.
    """
    if output_kind not in ARRAY_SCALES:
        raise explain.ExplainRefused(f"integrated gradients explain a network's {sorted(ARRAY_SCALES)} outputs, "
                                     f"not {output_kind!r}")
    import torch

    attr = explain.require("captum.attr")
    forward = _forward(model, output_kind)
    gradients = attr.IntegratedGradients(forward)
    device = model.device_
    size = int(batch_size or model.batch_size)
    n = len(inputs)
    out = {o: np.zeros(inputs.values.shape, dtype="float64") for o in outputs}
    delta = 0.0
    extra_names = ("unit_mask", "day_offset") if inputs.level == "sequence" else ()
    for begin in tqdm(range(0, n, size), desc="integrated gradients", unit="batch", disable=not progress):
        rows = slice(begin, min(begin + size, n))
        values = torch.from_numpy(np.ascontiguousarray(inputs.values[rows])).to(device)
        extra = [torch.from_numpy(np.ascontiguousarray(inputs.mask[rows])).to(device)]
        extra += [torch.from_numpy(np.ascontiguousarray(getattr(inputs, name)[rows])).to(device)
                  for name in extra_names]
        for output, target in zip(outputs, targets):
            result, gap = gradients.attribute(values, baselines=torch.zeros_like(values), target=int(target),
                                              additional_forward_args=tuple(extra), n_steps=int(n_steps),
                                              internal_batch_size=size, return_convergence_delta=True)
            # To the CPU first: MPS holds no float64 (Apple's GPU), so the cast must follow the move.
            out[output][rows] = result.detach().cpu().double().numpy()
            delta = max(delta, float(gap.abs().max().item()) if gap.numel() else 0.0)
    return GradientAttributions(values=out, outputs=list(outputs), scale=ARRAY_SCALES[output_kind], delta=delta,
                                n_steps=int(n_steps))


def _hours(epochs_per_day: int) -> tuple[int, int]:
    """(cells per day on the hour axis, slots per cell): hours where a day holds whole hours, else its slots."""
    if epochs_per_day % 24 == 0:
        return 24, epochs_per_day // 24
    return epochs_per_day, 1


def _unit_axes(attributions: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, ...]:
    """Unit level: ``(n, L, E, C)`` -> per channel ``(n, C)``, per hour ``(n, H, C)``, per day ``(n, L, C)``, and
    the observed counts of each, attributions at unobserved slots left out (they are zero)."""
    n, days, per_day, channels = attributions.shape
    cells, width = _hours(per_day)
    observed = mask.astype("int64")
    by_hour = attributions.reshape(n, days, cells, width, channels).sum(axis=(1, 3))
    seen_hour = observed.reshape(n, days, cells, width, channels).sum(axis=(1, 3))
    return (attributions.sum(axis=(1, 2)), observed.sum(axis=(1, 2)), by_hour, seen_hour,
            attributions.sum(axis=2), observed.sum(axis=2))


def _as_units(inputs: t.Any, attributions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The unit-shaped view of a level's arrays: a sequence's real units summed into one row per sequence."""
    if inputs.level != "sequence":
        return attributions, inputs.mask
    keep = inputs.unit_mask[:, :, None, None, None]
    return (np.where(keep, attributions, 0.0).sum(axis=1),
            np.where(keep, inputs.mask, False).sum(axis=1))


def unit_rows(gradients: GradientAttributions, inputs: t.Any) -> pd.DataFrame:
    """``attributions.parquet`` rows of axes ``channel``, ``hour`` and ``day``: each unit's sums.

    At the sequence level a row is a sequence's (its first unit's start, its last
    unit's end, as its prediction is keyed), its units' sums added.
    """
    keys = inputs.index[_KEY].reset_index(drop=True)
    channels = list(inputs.channels)
    frames = []
    for output in gradients.outputs:
        values, mask = _as_units(inputs, gradients.values[output])
        by_channel, seen_channel, by_hour, seen_hour, by_day, seen_day = _unit_axes(values, mask)
        for c, channel in enumerate(channels):
            frames.append(_frame(keys, output, channel, "channel", None, by_channel[:, c], seen_channel[:, c]))
            for h in range(by_hour.shape[1]):
                frames.append(_frame(keys, output, channel, "hour", h, by_hour[:, h, c], seen_hour[:, h, c]))
            for d in range(by_day.shape[1]):
                frames.append(_frame(keys, output, channel, "day", d, by_day[:, d, c], seen_day[:, d, c]))
    if not frames:
        return tables.empty_attributions()
    return pd.concat(frames, ignore_index=True).astype(tables.ATTRIBUTION_DTYPES)[tables.ATTRIBUTION_COLUMNS]


def _frame(keys: pd.DataFrame, output: str, channel: str, axis: str, position: int | None, values: np.ndarray,
           observed: np.ndarray) -> pd.DataFrame:
    n = len(keys)
    observed = np.asarray(observed, dtype="int64")
    return pd.DataFrame({
        "method": "integrated_gradients",
        "participant_id": keys["participant_id"].astype(str).to_numpy(),
        "window_start": keys["window_start"].to_numpy(),
        "window_end": keys["window_end"].to_numpy(),
        "output": output, "input": channel, "axis": axis,
        "position": pd.array([position] * n, dtype="Int64"),
        "value": np.where(observed > 0, np.asarray(values, dtype="float64"), np.nan),
        "input_value": np.nan,
        "n_observed": pd.array(observed, dtype="Int64"),
    })


def person_rows(gradients: GradientAttributions, inputs: t.Any, *, progress: bool = False) -> pd.DataFrame:
    """``attributions.parquet`` rows of axis ``person_day_hour``: each person's mean day-by-hour map per channel.

    A cell's value is the mean of the person's units' attributions at that day
    of the window and hour of the day, over the units that observed it
    (``n_observed``); NaN where none did. ``progress``: a ``tqdm`` bar over the people.
    """
    pids = inputs.index["participant_id"].astype(str).reset_index(drop=True)
    channels = list(inputs.channels)
    frames = []
    for output in gradients.outputs:
        values, mask = _as_units(inputs, gradients.values[output])
        n, days, per_day, n_channels = values.shape
        cells, width = _hours(per_day)
        summed = values.reshape(n, days, cells, width, n_channels).sum(axis=3)
        seen = mask.astype("int64").reshape(n, days, cells, width, n_channels).sum(axis=3) > 0
        for pid in tqdm(sorted(pids.unique()), desc="people mapped", unit="person", disable=not progress):
            rows = np.flatnonzero((pids == pid).to_numpy())
            count = seen[rows].sum(axis=0)
            total = np.where(seen[rows], summed[rows], 0.0).sum(axis=0)
            mean = np.where(count > 0, total / np.maximum(count, 1), np.nan)
            for c, channel in enumerate(channels):
                none = np.full(days * cells, np.datetime64("NaT", "ns"))
                frames.append(pd.DataFrame({
                    "method": "integrated_gradients", "participant_id": pid,
                    "window_start": none, "window_end": none, "output": output, "input": channel,
                    "axis": "person_day_hour",
                    "position": pd.array(np.arange(days * cells), dtype="Int64"),
                    "value": mean[:, :, c].reshape(-1), "input_value": np.nan,
                    "n_observed": pd.array(count[:, :, c].reshape(-1), dtype="Int64"),
                }))
    if not frames:
        return tables.empty_attributions()
    return pd.concat(frames, ignore_index=True).astype(tables.ATTRIBUTION_DTYPES)[tables.ATTRIBUTION_COLUMNS]


def mean_abs_rows(gradients: GradientAttributions, inputs: t.Any, *, n_people: int,
                  round_: str = tables.ROUND_ALL) -> pd.DataFrame:
    """``importance.parquet`` rows: per channel (a group) and output, the mean over units of the absolute sum of
    the channel's attributions over the unit's window. ``round_`` is the rows' ``round`` (``tables.round_label``)."""
    rows = []
    for output in gradients.outputs:
        values, mask = _as_units(inputs, gradients.values[output])
        by_channel = values.sum(axis=(1, 2))
        for c, channel in enumerate(inputs.channels):
            rows.append({"method": "integrated_gradients", "kind": "group", "input": channel, "output": output,
                         "statistic": "mean_abs", "round": round_, "scale": gradients.scale,
                         "value": float(np.abs(by_channel[:, c]).mean()) if len(by_channel) else 0.0,
                         "ci_low": np.nan, "ci_high": np.nan, "n_people": int(n_people),
                         "n_units": int(len(by_channel))})
    frame = pd.DataFrame(rows, columns=tables.IMPORTANCE_COLUMNS)
    return frame.astype(tables.IMPORTANCE_DTYPES)
