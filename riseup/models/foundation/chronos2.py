"""Chronos-2 (Amazon, Apache-2.0) as a frozen embedder.

Chronos-2 is an encoder-only transformer (120 M parameters, width 768) that
reads several channels **together** -- steps and heart rate inform each other
inside the model -- and treats a ``NaN`` as *not observed*:
``chronos2/model.py`` builds its mask from ``~isnan(context)`` and feeds the
value, the mask and a time encoding into every patch embedding, and a patch
with no observed slot is left out of attention.

How a window is fed (``base.py`` for the shared part)
-----------------------------------------------------
- The days are flattened into one series per channel; the window's ``C``
  channels go in as **one multivariate series** of ``C`` variates
  (``Chronos2Pipeline.embed`` on a ``(n, C, T)`` array).
- 🛑 **Missing slots are passed as ``NaN``**, the model's own missing-value
  route -- never zero-filled. The model scales each variate by the mean and
  standard deviation of its observed slots, so a constant affine
  standardisation upstream changes nothing; a non-linear transform such as
  ``log1p`` does, and is the cache's recorded setting.
- The series is cut into patches of 16 slots, left-padded with ``NaN`` to a
  whole number of patches: 168 hourly slots -> 11 patches.

What comes back, and the pooling
--------------------------------
Per window, ``(C, patches + 2, 768)``: one vector per patch per channel, then
a **[REG]** summary token, then a masked output-patch token
(``Chronos2Model.encode`` appends them in that order). Two poolings:

- ``"reg"`` -- the [REG] token of each channel. The model's own summary slot,
  one per variate; independent of how many patches were observed.
- ``"mean"`` -- the mean of each channel's patch vectors over the patches
  holding at least one observed slot (the patches the model attended to).

Either way the channels are concatenated: ``d = C x 768`` (1,536 for steps and
heart rate).
"""

from __future__ import annotations

import pathlib
import typing as t

import numpy as np

from riseup.models.foundation import base

#: Chronos-2's patch length, in slots (``Chronos2CoreConfig.input_patch_size``).
PATCH: int = 16


class Chronos2Embedder(base.Embedder):
    """Chronos-2's encoder, frozen, pooled per channel (module docstring)."""

    key = "chronos2"
    POOLINGS = ("reg", "mean")
    WIDTH = 768
    #: Several channels go in as one multivariate series (module docstring).
    CHANNELS_TOGETHER = True
    #: A missing slot goes in as ``NaN``, which the model masks (module docstring).
    TAKES_MASK = True
    #: Each series is standardised by its own NaN-aware mean and spread (then arcsinh) before it is read:
    #: ``Chronos2Pipeline.embed`` -> ``model.encode`` -> ``self.instance_norm(context)``
    #: (chronos-forecasting 3.0.0, ``chronos/chronos2/model.py:398``; ``InstanceNorm``,
    #: ``chronos/chronos_bolt.py:72``; at 2.3.2 the same code at ``model.py:408`` and ``chronos_bolt.py:95``).
    RESCALES_INPUT = True
    #: Each series by the mean and spread of its observed slots, over the whole window.
    RESCALES_BY = "series"
    #: Nothing fitted on people before it reads a window; any measure.
    FITTED_INPUT = None
    READS = None
    EPOCHS_PER_DAY = None  # any resolution
    #: The model's context length (``model_context_length``).
    MAX_SERIES_LENGTH = 8192

    def _load(self, path: pathlib.Path, device: str) -> t.Any:
        import torch
        from chronos import Chronos2Pipeline

        pipeline = Chronos2Pipeline.from_pretrained(str(path), device_map=device, dtype=torch.float32)
        pipeline.model.eval()
        if pipeline.model.chronos_config.input_patch_size != PATCH:
            raise RuntimeError("the checkpoint's patch size is not the one this adapter was written for")
        return pipeline

    def _patches_observed(self, observed: np.ndarray) -> np.ndarray:
        """``(b, C, T)`` flags -> ``(b, C, P)``: whether each patch holds an observed slot.

        The model left-pads to a whole number of patches, so the padding is
        added on the left here too, as unobserved.
        """
        b, c, length = observed.shape
        n_patches = -(-length // PATCH)
        padded = np.zeros((b, c, n_patches * PATCH), dtype=bool)
        padded[..., n_patches * PATCH - length:] = observed
        return padded.reshape(b, c, n_patches, PATCH).any(axis=-1)

    def _embed_batch(self, series: np.ndarray, observed: np.ndarray) -> np.ndarray:
        import torch

        pipeline = self._model
        # The pipeline's batch_size counts series (variates), not windows.
        embeddings, _ = pipeline.embed(series, batch_size=series.shape[0] * self.n_channels)
        stacked = torch.stack(embeddings).float()  # (b, C, P + 2, 768)
        n_patches = stacked.shape[2] - 2
        if self.pooling == "reg":
            pooled = stacked[:, :, n_patches, :]
        else:
            weights = torch.from_numpy(self._patches_observed(observed)).to(stacked.dtype)
            if weights.shape[2] != n_patches:
                raise RuntimeError(f"expected {weights.shape[2]} patches, the model returned {n_patches}")
            patch_vectors = stacked[:, :, :n_patches, :]
            pooled = (patch_vectors * weights[..., None]).sum(2) / weights.sum(2, keepdim=True)
        return pooled.reshape(series.shape[0], self.d).cpu().numpy().astype(np.float32)


__all__ = ["Chronos2Embedder", "PATCH"]
