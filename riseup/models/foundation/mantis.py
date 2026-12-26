"""Mantis V2 (Huawei Noah's Ark Lab, Apache-2.0) as a frozen embedder.

Mantis is a small (4.2 M parameter) transformer pre-trained, contrastively, to
give time series vectors that a classifier can separate -- the use a probe
makes of it. It reads **one channel at a time**, cut into 32 tokens, and
**takes no mask**: every value it sees is treated as real. The library takes a
series of any length that is a multiple of 32 (the mantis-tsfm 1.1.0 README);
the model was pre-trained on series of **512** values, and RISE UP resamples
every window to 512, as that README advises (below).

How a window is fed (``base.py`` for the shared part)
-----------------------------------------------------
- The days are flattened into one series per channel; each channel is
  embedded on its own.
- 🛑 **Gaps are filled first**, because the model cannot be told about them.
  ``gap_fill`` is a required setting with no default (it decides what the
  model sees); the one rule offered is ``"linear"`` -- linear
  interpolation between the nearest observed slots, the first or last observed
  value held flat at an edge. A filled stretch *looks like data* to the model;
  that is the price of this model, and the reason Chronos-2 and MOMENT, which
  take a mask, come first.
- 🛑 **Resampled to 512 slots, whatever the window's length** (:func:`resize`),
  as the Mantis README prescribes for other lengths: its ``resize`` is
  ``torch.nn.functional.interpolate(..., size=512, mode='linear',
  align_corners=False)``, the interpolation Mantis's own training
  augmentation uses too (``mantis.trainer.trainer_utils.augmentation.
  RandomCropResize``). Both directions: a 7-day hourly window (168 slots) is
  stretched to 512 values, so one model step is about a third of an hour; a
  one-day minute window (1,440 slots) is shrunk to 512, keeping about one
  value in 2.8. Shrinking takes no average: each of the 512 values is read
  between its two nearest slots, so at a large factor most slots are skipped,
  as in the authors' resize. The model is not told the series' resolution.
  The run records the length and the method (``resampled_to``,
  ``resample`` in the spec, ``foundation/cache.py``).

Pooling
-------
``"cls"`` -- the classification token, the model's default output
(``output_token="cls_token"``); ``"mean"`` -- the mean of the other tokens
(``"mean_token"``). Channels concatenated: ``d = C x 256``. The model is used
at its last transformer layer; the README's note that an intermediate layer
can probe better is not taken up here.
"""

from __future__ import annotations

import pathlib
import typing as t

import numpy as np

from riseup.models.foundation import base

#: Mantis' input length.
SEQ_LEN: int = 512
#: How a series is resampled to :data:`SEQ_LEN` (:func:`resize`); recorded in the run's spec.
RESAMPLE: str = "linear_half_pixel"
#: The gap-filling rules offered.
GAP_FILLS: tuple[str, ...] = ("linear",)
_OUTPUT_TOKEN: dict[str, str] = {"cls": "cls_token", "mean": "mean_token"}


def fill_linear(series: np.ndarray, observed: np.ndarray) -> np.ndarray:
    """Fill each ``(..., T)`` row's unobserved slots by linear interpolation.

    Edges hold the nearest observed value. A row with no observed slot is
    refused upstream (``Embedder.embeddable``) and never reaches here.
    """
    flat = series.reshape(-1, series.shape[-1]).astype(np.float64, copy=True)
    seen = observed.reshape(flat.shape)
    grid = np.arange(flat.shape[1])
    for row in range(flat.shape[0]):
        keep = seen[row]
        if not keep.all():
            flat[row] = np.interp(grid, grid[keep], flat[row, keep])
    return flat.reshape(series.shape).astype(np.float32)


def resize(series: np.ndarray, length: int) -> np.ndarray:
    """Resample each ``(..., T)`` row to ``length`` points: linear, half-pixel, either direction.

    The Mantis README's ``resize``, in NumPy: ``torch.nn.functional.interpolate``
    with ``mode='linear'`` and ``align_corners=False``. Output slot ``j`` reads
    the input at position ``max((j + 0.5) * T / length - 0.5, 0)`` -- the
    centres of the two grids aligned, not their end points -- interpolating
    linearly between the two nearest slots and holding the last slot beyond
    it. No antialiasing: shrinking skips slots rather than averaging them, as
    torch's linear mode does. ``length == T`` returns the series unchanged. The
    rows must be fully observed (gaps filled first, :func:`fill_linear`).

    Parameters
    ----------
    series : ndarray, shape (..., T)
        The rows to resample.
    length : int
        Points per row afterwards.

    Returns
    -------
    ndarray, shape (..., length), float32
    """
    if int(length) != length or length < 1:
        raise base.EmbedderError(f"length must be a positive whole number, got {length!r}")
    n_slots = series.shape[-1]
    position = np.maximum((np.arange(int(length)) + 0.5) * (n_slots / int(length)) - 0.5, 0.0)
    left = np.minimum(np.floor(position).astype(np.int64), n_slots - 1)
    right = np.minimum(left + 1, n_slots - 1)
    weight = position - left
    flat = series.astype(np.float64, copy=False)
    out = flat[..., left] * (1.0 - weight) + flat[..., right] * weight
    return out.astype(np.float32)


class MantisV2Embedder(base.Embedder):
    """Mantis V2, frozen, one channel at a time, gaps filled (module docstring).

    Parameters
    ----------
    gap_fill : str
        One of :data:`GAP_FILLS`. Required: no default.
    """

    key = "mantis_v2"
    POOLINGS = ("cls", "mean")
    WIDTH = 256
    #: Each channel is embedded on its own: Mantis is univariate.
    CHANNELS_TOGETHER = False
    #: The model takes no mask: gaps are filled first (``gap_fill``, module docstring).
    TAKES_MASK = False
    #: :func:`fill_linear` holds the first observed value flat back to the window's start and the last to its end.
    GAP_EDGES = "held"
    #: Not only rescaled: its convolution branches read each series standardised by its own mean and spread
    #: (mantis-tsfm 1.1.0, ``mantis/architecture/version2.py:53-55``, ``ts_scaler``), but every patch's raw mean and
    #: raw spread are tokens too, through a multi-scale encoder (``version2.py:59-67``), so the level and units a
    #: measure is recorded in change its numbers. Raw input is still its reference usage (no embedder's per-channel
    #: transform standardises its input; for this one that holds on the field-standard ground: its authors feed series
    #: as recorded, only resized, and encode the raw level and spread on purpose).
    RESCALES_INPUT = False
    #: Nothing fitted on people before it reads a window; any measure.
    FITTED_INPUT = None
    READS = None
    EPOCHS_PER_DAY = None  # any resolution
    #: Any length is read: every series is resampled to :data:`SEQ_LEN` first (module docstring).
    MAX_SERIES_LENGTH = None
    RESAMPLES_TO = SEQ_LEN
    RESAMPLE_METHOD = RESAMPLE

    def __init__(self, *, n_channels: int, epochs_per_day: int, window_len: int, pooling: str,
                 gap_fill: str) -> None:
        if gap_fill not in GAP_FILLS:
            raise base.EmbedderError(f"mantis_v2: gap_fill must be one of {GAP_FILLS}, got {gap_fill!r}")
        self.gap_fill = gap_fill
        super().__init__(n_channels=n_channels, epochs_per_day=epochs_per_day,
                         window_len=window_len, pooling=pooling)

    def _load(self, path: pathlib.Path, device: str) -> t.Any:
        from mantis.architecture import MantisV2

        # `from_pretrained` is an instance method on MantisV2: it carries the
        # instance's output token and device over to the loaded network.
        network = MantisV2(device=device, output_token=_OUTPUT_TOKEN[self.pooling]).from_pretrained(str(path))
        network.eval()
        if network.hidden_dim != self.WIDTH or network.num_patches * 16 != SEQ_LEN:
            raise RuntimeError("the checkpoint's shape is not the one this adapter was written for")
        return network

    def _embed_batch(self, series: np.ndarray, observed: np.ndarray) -> np.ndarray:
        import torch

        b, c, _ = series.shape
        filled = resize(fill_linear(series, observed), SEQ_LEN).reshape(b * c, 1, SEQ_LEN)
        vectors = self._model(torch.from_numpy(filled).to(self._device)).float()
        return vectors.reshape(b, c * self.WIDTH).cpu().numpy().astype(np.float32)


__all__ = ["GAP_FILLS", "MantisV2Embedder", "RESAMPLE", "SEQ_LEN", "fill_linear", "resize"]
