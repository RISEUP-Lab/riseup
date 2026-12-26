"""Chronos-3 (Amazon, Apache-2.0) as a frozen embedder, in two sizes.

Chronos-3 is Chronos-2's successor from the same makers and package
(``chronos-forecasting`` 3): an encoder-only transformer that reads several
channels **together** (self-attention along time, group attention across the
channels of one window) and treats a ``NaN`` as *not observed*. Its
``Chronos3Pipeline.embed`` keeps Chronos-2's contract, so this adapter reads
it exactly as :mod:`.chronos2` reads Chronos-2 and inherits its poolings;
what differs is said here.

How a window is fed (``base.py`` and ``chronos2.py`` for the shared part)
------------------------------------------------------------------------
- The window's ``C`` channels go in as **one multivariate series** of ``C``
  variates (``Chronos3Pipeline.embed`` on a ``(n, C, T)`` array).
- 🛑 **Missing slots are passed as ``NaN``**, the model's own missing-value
  route: ``chronos3/model.py`` builds its mask from ``~isnan(context)``, feeds
  the value and the mask into every patch embedding, and leaves a patch with
  no observed slot out of attention.
- Patches of 16 slots, left-padded with ``NaN`` to a whole number of patches,
  as Chronos-2's. The context reads up to **32,768** slots per channel, so a
  week at one value a minute (10,080) is read whole.
- **The level and spread are read as recorded, as well as rescaled.** Each
  series is standardised by its own observed mean and spread (then arcsinh),
  as Chronos-2's is; but Chronos-3 also prepends a *frame token* made from that
  mean and spread (``chronos3/text_layers.py``, ``FrameToken``), so a
  measure's units change its numbers (:attr:`Chronos3Embedder.RESCALES_INPUT`).
- 🛑 **The text path is never reached.** These checkpoints were trained to
  read text as well (the steering of a forecast in words), through a separate
  text encoder the package downloads on first use, after a translation by a
  language model on AWS Bedrock. An embedding reads no text: the model then
  fills its text slots with its own learned no-text token, as in every
  forecast made without text, and ``embed`` drops those slots from what it
  returns. The adapter also unsets the pipeline's text encoder at load, so
  nothing here can fetch it.
- **CPU or CUDA, not Apple's MPS**: the frame token's features are computed in
  float64, which MPS lacks, so ``device="auto"`` runs Chronos-3 on the CPU of a
  Mac and ``device="mps"`` is refused (``base.Embedder.MPS_PROBLEM``).

What comes back, and the pooling
--------------------------------
Per window, ``(C, patches + 2, width)``: one vector per patch per channel,
then the **[REG]** summary token, then a forecast-patch token, as Chronos-2's.
``"reg"`` reads the [REG] token, ``"mean"`` the mean over the patches holding
an observed slot. 🛑 Neither reads a patch with nothing observed: where no
channel of a window is observed at a patch, the group attention there
averages over every window of the batch (``Chronos3Encoder.forward``'s
docstring, chronos-forecasting 3.0.0; Chronos-2's group attention does the
same, less markedly), so that patch's vector depends on the batch, and a
pooling that read it would change with ``batch_size``. Channels concatenated:
``d = C x width``.
"""

from __future__ import annotations

import pathlib
import typing as t

from riseup.models.foundation import chronos2

#: Chronos-3's patch length, in slots (``Chronos3ForecastingConfig.input_patch_size``): Chronos-2's.
PATCH: int = chronos2.PATCH
#: The model's context length in slots (``Chronos3ForecastingConfig.context_length``, the checkpoints' config).
CONTEXT_LENGTH: int = 32768


class Chronos3Embedder(chronos2.Chronos2Embedder):
    """Chronos-3's encoder, frozen, pooled per channel (module docstring); a size subclass sets the key and width."""

    POOLINGS = ("reg", "mean")
    CHANNELS_TOGETHER = True
    TAKES_MASK = True
    #: Not only rescaled: each series is standardised by its own NaN-aware mean and spread (then arcsinh) before it is
    #: read (chronos-forecasting 3.0.0, ``chronos/chronos3/model.py:296``, ``self.instance_norm(context)``;
    #: ``InstanceNorm``, ``chronos/chronos3/layers.py:40``), but the frame token prepended to every series is built from
    #: that mean and spread as recorded (``model.py:723``; ``FrameToken``, ``chronos/chronos3/text_layers.py:74``:
    #: ``asinh(loc / scale)``, ``sign(loc) log1p(|loc|)``, ``log(scale)``), so the level and units a measure is recorded
    #: in change its numbers. Raw input is its reference usage, as for MantisV2: its makers feed series as recorded.
    RESCALES_INPUT = False
    #: Chronos-2's ``"series"`` is not inherited: a model that reads the level as recorded names no rescaling.
    RESCALES_BY = None
    FITTED_INPUT = None
    READS = None
    EPOCHS_PER_DAY = None  # any resolution
    MAX_SERIES_LENGTH = CONTEXT_LENGTH
    #: chronos-forecasting 3.0.0, ``chronos/chronos3/text_layers.py:115``: the frame token's features count a series'
    #: observed steps in float64, a type MPS does not have.
    MPS_PROBLEM = "its frame token computes in float64, which MPS does not support"

    def __init__(self, *, n_channels: int, epochs_per_day: int, window_len: int, pooling: str) -> None:
        # Chronos-2's key and width are inherited until a size subclass sets its own: this class is not a model.
        if type(self) is Chronos3Embedder:
            raise TypeError("Chronos3Embedder is the part chronos3_small and chronos3_tiny share: build one of them")
        super().__init__(n_channels=n_channels, epochs_per_day=epochs_per_day, window_len=window_len,
                         pooling=pooling)

    def _load(self, path: pathlib.Path, device: str) -> t.Any:
        import torch
        from chronos import Chronos3Pipeline

        # float32 on every device: the checkpoints are stored in float16, and the upcast is exact.
        pipeline = Chronos3Pipeline.from_pretrained(str(path), device_map=device, dtype=torch.float32)
        pipeline.text_encoder = None  # the text path is never reached (module docstring)
        pipeline.model.eval()
        config = pipeline.model.chronos_config
        if (config.input_patch_size != PATCH or config.context_length != CONTEXT_LENGTH
                or pipeline.model.config.d_model != self.WIDTH or not config.use_reg_token):
            raise RuntimeError("the checkpoint's shape is not the one this adapter was written for")
        return pipeline


class Chronos3SmallEmbedder(Chronos3Embedder):
    key = "chronos3_small"
    WIDTH = 768


class Chronos3TinyEmbedder(Chronos3Embedder):
    key = "chronos3_tiny"
    WIDTH = 384


__all__ = ["CONTEXT_LENGTH", "Chronos3Embedder", "Chronos3SmallEmbedder", "Chronos3TinyEmbedder", "PATCH"]
