"""MOMENT-1 (CMU Auton Lab, MIT) as a frozen embedder: small, base and large.

MOMENT is a T5 encoder pre-trained to reconstruct masked patches of time
series. It reads a fixed **512** slots in patches of **8**, one channel at a
time, and takes an ``input_mask`` saying which slots are real
(``momentfm/models/moment.py``, ``MOMENT.embed``).

How a window is fed (``base.py`` for the shared part)
-----------------------------------------------------
- The days are flattened into one series per channel, and **each channel goes
  in as its own univariate series** with its **own** mask. MOMENT's mask is
  shared by the channels of one input, so feeding the channels together could
  not say "heart rate missing, steps present"; one series per channel says it
  exactly, and costs nothing, because MOMENT processes channels independently
  anyway.
- 🛑 **Left-padded to 512 slots**, the padding marked unobserved. A 7-day
  hourly window (168 slots) is 344 slots of padding and 21 patches of data. The
  512-slot limit, per resolution: 21 days at 3600 s (24 slots a day), 10 days at
  1800 s (48), 1 day at 300 s (288); **no whole day at 60 s** (1,440 slots), so
  MOMENT cannot embed a minute store's units at all. A longer window is refused
  (``base.series_length_problem``, checked again when an experiment is
  planned), never truncated -- and never resampled: MOMENT's authors resample
  only fully observed series to 512 (their PTB-XL classification route,
  ``momentfm/data/ptbxl_classification_dataset.py``, ``scipy.interpolate.interp1d``)
  and publish no route for a series with gaps, which MOMENT reads through its
  mask.
- **Missing slots are zero-filled and marked unobserved** in the mask; the
  model's scaling (RevIN) uses the observed slots only. 🛑 **A patch counts as
  observed only when all 8 of its slots are** (``Masking.convert_seq_to_patch_view``):
  a patch with one missing hour is replaced by the model's mask token and left
  out of attention. That is MOMENT's rule, not ours, and it is why a window
  needs at least one fully observed patch per channel to be embedded
  (:meth:`MomentEmbedder._embeddable_series`); the patches align with the
  window's start because 512 - 168 = 344 is a multiple of 8, and are counted
  on the padded grid in general.

Pooling
-------
``"mean"`` -- the mean of a channel's patch vectors over its observed patches
(MOMENT's own ``reduction="mean"``, taken per channel rather than across
channels). Channels concatenated: ``d = C x width`` (512 / 768 / 1,024 per
channel for small / base / large).
"""

from __future__ import annotations

import pathlib
import typing as t

import numpy as np

from riseup.models.foundation import base
from riseup.models.foundation import catalogue

#: MOMENT's fixed input length and patch length (``seq_len``, ``patch_len``).
SEQ_LEN: int = 512
PATCH: int = 8


class MomentEmbedder(base.Embedder):
    """MOMENT's encoder, frozen, one channel at a time (module docstring)."""

    POOLINGS = ("mean",)
    #: Each channel goes in as its own univariate series, with its own mask.
    CHANNELS_TOGETHER = False
    #: The model takes an ``input_mask`` (module docstring).
    TAKES_MASK = True
    #: Each series is standardised by the mean and spread of its observed values before it is read:
    #: ``MOMENTPipeline.embed`` -> ``self.normalizer(x, mask=input_mask, mode="norm")`` (momentfm 0.1.5,
    #: ``momentfm/models/moment.py:254``; ``RevIN`` without affine, ``momentfm/models/layers/revin.py:53``).
    RESCALES_INPUT = True
    #: Each series by the mean and spread of its observed slots, the padding left out (the mask says which).
    RESCALES_BY = "series"
    #: Nothing fitted on people before it reads a window; any measure.
    FITTED_INPUT = None
    READS = None
    EPOCHS_PER_DAY = None  # any resolution
    MAX_SERIES_LENGTH = SEQ_LEN

    def _padded(self, observed: np.ndarray) -> np.ndarray:
        """``(b, C, T)`` -> ``(b, C, 512)`` observed flags, padding on the left unobserved."""
        b, c, length = observed.shape
        padded = np.zeros((b, c, SEQ_LEN), dtype=bool)
        padded[..., SEQ_LEN - length:] = observed
        return padded

    def _patches_observed(self, observed: np.ndarray) -> np.ndarray:
        """``(b, C, T)`` -> ``(b, C, 64)``: patches whose 8 slots are all observed."""
        padded = self._padded(observed)
        return padded.reshape(*padded.shape[:2], SEQ_LEN // PATCH, PATCH).all(axis=-1)

    def _embeddable_series(self, observed: np.ndarray) -> np.ndarray:
        return self._patches_observed(observed).any(axis=2).all(axis=1)

    def _load(self, path: pathlib.Path, device: str) -> t.Any:
        # No extra of riseup can carry momentfm (catalogue.MOMENT_INSTALL), so a missing library is refused with the
        # command that installs it by hand, never with a bare ImportError.
        try:
            from momentfm import MOMENTPipeline
        except ImportError as error:
            raise base.EmbedderError(catalogue.unavailable_words(
                self.key, "the Python package 'momentfm' is not installed")) from error

        model = MOMENTPipeline.from_pretrained(str(path), model_kwargs={"task_name": "embedding"})
        model.init()
        model.eval()
        if model.config.d_model != self.WIDTH or model.patch_len != PATCH or model.seq_len != SEQ_LEN:
            raise RuntimeError("the checkpoint's shape is not the one this adapter was written for")
        return model.to(device)

    def _embed_batch(self, series: np.ndarray, observed: np.ndarray) -> np.ndarray:
        import torch

        b, c, length = series.shape
        x = np.zeros((b * c, 1, SEQ_LEN), dtype=np.float32)
        x[:, 0, SEQ_LEN - length:] = np.nan_to_num(series, nan=0.0).reshape(b * c, length)
        input_mask = self._padded(observed).reshape(b * c, SEQ_LEN)
        device = self._device
        output = self._model.embed(
            x_enc=torch.from_numpy(x).to(device),
            input_mask=torch.from_numpy(input_mask.astype(np.float32)).to(device),
            reduction="none",
        )
        vectors = output.embeddings.float()[:, 0]  # (b * C, 64, width)
        weights = torch.from_numpy(
            self._patches_observed(observed).reshape(b * c, -1).astype(np.float32)
        ).to(vectors.device)
        pooled = (vectors * weights[..., None]).sum(1) / weights.sum(1, keepdim=True)
        return pooled.reshape(b, c * self.WIDTH).cpu().numpy().astype(np.float32)


class MomentSmallEmbedder(MomentEmbedder):
    key = "moment_small"
    WIDTH = 512


class MomentBaseEmbedder(MomentEmbedder):
    key = "moment_base"
    WIDTH = 768


class MomentLargeEmbedder(MomentEmbedder):
    key = "moment_large"
    WIDTH = 1024


__all__ = ["MomentBaseEmbedder", "MomentEmbedder", "MomentLargeEmbedder", "MomentSmallEmbedder",
           "PATCH", "SEQ_LEN"]
