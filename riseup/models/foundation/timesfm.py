"""TimesFM 2.5 (Google Research, Apache-2.0) as a frozen embedder.

TimesFM 2.5 is a 200 M parameter decoder-only transformer, trained to forecast
the next values of a series. It reads **one channel at a time**, cut into
patches of 32 values, with **causal** attention: each patch reads only the
patches before it. RISE UP runs it through the ``transformers`` port of the
makers' checkpoint (``google/timesfm-2.5-200m-transformers``), loading the
decoder alone (:class:`transformers.TimesFm2_5Model`) from the forecasting
checkpoint: every weight of the decoder is in it, and the two forecast heads
are left out (refused at load if a decoder weight is missing).

How a window is fed (``base.py`` for the shared part)
-----------------------------------------------------
- The days are flattened into one series per channel; each channel is
  embedded on its own.
- 🛑 **Gaps are filled first, by the makers' own rule**, because the model's
  mask is built for padding at the front, not for gaps inside a window: a
  patch is left out of attention when its last slot is masked, and every
  position is shifted back by the number of such patches, which is right only
  when they all come first (``TimesFm2_5Model.forward``, transformers 5.19.0,
  ``models/timesfm2_5/modeling_timesfm2_5.py:603-607``). The makers' forecast
  route (google-research/timesfm at tag v3.0.2, the module
  ``timesfm.timesfm_2p5.timesfm_2p5_base``, ``forecast``) does
  ``linear_interpolation(strip_leading_nans(...))``: the slots before the
  first observed value are dropped, and the rest are filled by
  ``numpy.interp``, a straight line between the nearest observed values, the
  last observed value held flat after it. :func:`fill_as_the_makers_do` is
  that rule, with the dropped slots kept in place and marked as padding,
  which the model reads as their absence (below). ``gap_fill`` is a required
  setting with no default (it decides what the model sees); the one rule
  offered is ``"linear"``, this one. A filled stretch *looks like data* to the
  model, as for Mantis; Chronos-2, Chronos-3 and MOMENT take a mask instead.
- 🛑 **Each series then starts at 0**: each channel's first observed value in
  the window is subtracted from it (:func:`subtract_first_observed`,
  :data:`SHIFT`), in float32, the type the model reads, so a stretch
  constant from the window's start is exactly 0. The reason is the decoder's
  first step, which standardises each patch by the running mean and spread
  of the observed values up to and including it (``_update_running_stats``,
  ``_revin``), so a series' level and unit do not change its vectors
  (``RESCALES_INPUT``). A stretch constant from the start has a spread of
  exactly 0 only where float32 sums its value exactly (as it sums 0; 63.28's
  running spread is about 4e-6); otherwise the model divides by rounding
  error and reads the rounding as signal. Measured without the shift, on a
  channel constant throughout a week of hourly slots: 63.28 and 63.29 gave
  vectors 12.9 apart in Euclidean distance, where two varying windows were
  23.7 apart. A stretch of exactly 0 has a spread of 0, which ``_revin``
  replaces by 1, and is read as constant: with the shift, 63.28, 63.29, 0
  and 6,328 give one vector, and a channel with one observed value in a
  window (the makers' rule holds it flat) is read as constant too. In exact
  arithmetic the shift changes nothing else, because the decoder subtracts
  the running mean itself and reads only the standardised patches and their
  mask (``TimesFm2_5Model.forward`` concatenates ``normed_inputs`` and the
  mask; the running mean and spread are not inputs). In float32 a varying
  window's vector moves, and what moves is the unshifted path's rounding:
  the decoder's own subtraction of a running mean that is large against the
  spread loses digits, which the shift spares it. So the move grows with a
  measure's level over its spread (measured on hourly weeks: about 3e-5 for
  heart rate around 65 ± 12; 2.3e-4 under ``last`` and 1.3e-3 under ``mean``
  for a measure around 33.1 ± 0.05), and the shifted vector is the more
  exact: for that measure, against the decoder run in float64, the shifted
  vector is 2.7e-5 off and the unshifted 2.3e-4 (``last``). The shift is
  taken after the gap rule; the two orders agree in exact arithmetic, and in
  float32 to rounding. The padding stays 0. The makers' forecast route takes
  no such step: the forecast heads' output is multiplied back by the running
  spread, which shrinks the noise to rounding there, while RISE UP reads the
  decoder's states, where nothing scales it away. That route standardises
  nothing before the model by default (``ForecastConfig``'s
  ``normalize_inputs=False``); their model card's example and the
  ``transformers`` forecasting class standardise the whole padded series
  first, which, measured, moves the decoder's states by rounding only.
- **Padded at the front to a multiple of 32**, the padding marked
  (``past_values_padding`` 1) and its values 0, as the makers'
  ``forecast_naive`` pads (``timesfm_2p5_torch.py``). A patch that is padding
  throughout is left out of attention and of the positions, so how much
  padding comes first changes the vectors only by rounding, which is why a
  window's leading gap may be padding rather than filled: measured on a week
  of hourly values, 192 and 1,024 slots of padded input differ by at most
  4e-5 in values up to 34.
- **The exception that remains is the model's own** (the makers' route
  behaves the same): where the running spread is below 1e-6, ``_revin``
  divides by 1 instead, so a series whose spread is that small is read in
  its own unit.
- Context: at most 16,384 slots per channel (``context_length``), so a week at
  one value a minute (10,080) is read whole.

Pooling
-------
``"last"`` -- the decoder's output at the final patch, the only patch whose
causal attention has read the whole window; ``"mean"`` -- the mean of the
outputs over the patches the model reads, never over a patch that is padding
throughout (the model's own rule: a patch whose last slot is padding).
Channels concatenated: ``d = C x 1280``. The decoder's last layer is read; the
forecast heads are not run.
"""

from __future__ import annotations

import pathlib
import typing as t

import numpy as np

from riseup.models.foundation import base

#: The model's patch length (``config.patch_length``).
PATCH: int = 32
#: The model's context length (``config.context_length``): the most slots it reads per channel.
CONTEXT_LENGTH: int = 16384
#: The gap-filling rules offered: the makers' own (module docstring).
GAP_FILLS: tuple[str, ...] = ("linear",)
#: What each series is shifted by before the model reads it: its first observed value in the window
#: (:func:`subtract_first_observed`). Recorded in an embedding run's spec (``Embedder.SHIFTS_BY``); the name is
#: ``base.FIRST_OBSERVED``, one of ``base.SHIFTS``.
SHIFT: str = base.FIRST_OBSERVED


def fill_as_the_makers_do(series: np.ndarray, observed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The makers' rule for each ``(..., T)`` row: leading unobserved slots padding, the rest interpolated.

    google-research/timesfm (tag v3.0.2) feeds ``linear_interpolation(strip_leading_nans(x))``:
    the slots before the first observed value are dropped and the remaining gaps filled by
    ``numpy.interp``, the last observed value held flat after it. Here the dropped slots stay in
    place, set to 0 and marked as padding, which the model reads as their absence. A row with no
    observed slot is refused upstream (``Embedder.embeddable``) and never reaches here.

    Returns
    -------
    values : ndarray, float32, the shape of ``series``
        The filled series, 0 at the padding.
    padding : ndarray, bool, the shape of ``series``
        True at the leading slots before the first observed value.
    """
    length = series.shape[-1]
    flat = series.reshape(-1, length).astype(np.float64, copy=True)
    seen = observed.reshape(flat.shape)
    padding = np.zeros(flat.shape, dtype=bool)
    grid = np.arange(length)
    for row in range(flat.shape[0]):
        keep = seen[row]
        first = int(np.argmax(keep))
        if not keep.all():
            flat[row] = np.interp(grid, grid[keep], flat[row, keep])
        padding[row, :first] = True
        flat[row, :first] = 0.0
    return flat.reshape(series.shape).astype(np.float32), padding.reshape(series.shape)


def subtract_first_observed(values: np.ndarray, padding: np.ndarray) -> np.ndarray:
    """Each ``(..., T)`` row minus its first observed value, in float32: a stretch constant from the start becomes 0.

    Taken on :func:`fill_as_the_makers_do`'s output, so the first slot that is not padding holds the first observed
    value. The values are cast to float32, the type the model reads, before the subtraction, so two slots the model
    would read as equal give exactly 0, and the model's running spread over a stretch constant from the window's
    start is exactly 0 rather than float32 rounding error (module docstring). The padding stays 0. A row with no
    observed slot is refused upstream (``Embedder.embeddable``) and never reaches here.

    Returns
    -------
    ndarray, float32, the shape of ``values``
        The shifted series, 0 at the padding.
    """
    length = values.shape[-1]
    flat = np.asarray(values, dtype=np.float32).reshape(-1, length)
    lead = np.asarray(padding, dtype=bool).reshape(flat.shape)
    first = flat[np.arange(flat.shape[0]), np.argmax(~lead, axis=1)]
    shifted = np.where(lead, np.float32(0.0), flat - first[:, None])
    return shifted.reshape(values.shape)


class TimesFm25Embedder(base.Embedder):
    """TimesFM 2.5, frozen, one channel at a time, gaps filled by the makers' rule, each series shifted to start at 0.

    The module docstring says why each step is taken.

    Parameters
    ----------
    gap_fill : str
        One of :data:`GAP_FILLS`. Required: no default.
    """

    key = "timesfm_2p5"
    POOLINGS = ("last", "mean")
    WIDTH = 1280
    #: Each channel is embedded on its own: TimesFM is univariate.
    CHANNELS_TOGETHER = False
    #: The model's mask is for front padding only: gaps inside a window are filled first (``gap_fill``).
    TAKES_MASK = False
    #: :func:`fill_as_the_makers_do` leaves the slots before the first observed value out, as padding, and holds the
    #: last observed value flat to the window's end.
    GAP_EDGES = "start_left_out"
    #: Each patch is standardised by the running mean and spread of the observed values up to it before it is read
    #: (transformers 5.19.0, ``models/timesfm2_5/modeling_timesfm2_5.py:581-595``, ``_update_running_stats`` and
    #: ``_revin``), so a measure's level and unit do not change its numbers, but for the model's own exception: a
    #: spread below 1e-6 (module docstring). A stretch constant from the window's start is read as constant only
    #: because the adapter shifts it to exactly 0 first (``SHIFTS_BY``).
    RESCALES_INPUT = True
    #: Patch by patch, by the running mean and spread up to and including each patch, not by the series' own.
    RESCALES_BY = "running"
    #: Each channel's first observed value in the window is subtracted before the model reads it (module docstring).
    SHIFTS_BY = SHIFT
    #: Nothing fitted on people before it reads a window; any measure.
    FITTED_INPUT = None
    READS = None
    EPOCHS_PER_DAY = None  # any resolution
    MAX_SERIES_LENGTH = CONTEXT_LENGTH

    def __init__(self, *, n_channels: int, epochs_per_day: int, window_len: int, pooling: str,
                 gap_fill: str) -> None:
        if gap_fill not in GAP_FILLS:
            raise base.EmbedderError(f"timesfm_2p5: gap_fill must be one of {GAP_FILLS}, got {gap_fill!r}")
        self.gap_fill = gap_fill
        super().__init__(n_channels=n_channels, epochs_per_day=epochs_per_day,
                         window_len=window_len, pooling=pooling)

    def _load(self, path: pathlib.Path, device: str) -> t.Any:
        import torch
        from transformers import TimesFm2_5Model
        from transformers.utils import logging as hf_logging

        # The forecasting checkpoint holds the decoder under the prefix ``model.`` and the two forecast heads beside
        # it; loading the decoder alone leaves the heads out, which transformers reports as unexpected keys. That
        # report is expected here, so it is silenced; a missing decoder weight is refused below.
        verbosity = hf_logging.get_verbosity()
        hf_logging.set_verbosity_error()
        try:
            network, info = TimesFm2_5Model.from_pretrained(str(path), dtype=torch.float32,
                                                            output_loading_info=True)
        finally:
            hf_logging.set_verbosity(verbosity)
        if info["missing_keys"] or info["mismatched_keys"]:
            raise RuntimeError(f"the checkpoint lacks part of TimesFM's decoder: missing "
                               f"{sorted(info['missing_keys'])[:5]}, mismatched {info['mismatched_keys'][:5]}")
        config = network.config
        if (config.patch_length != PATCH or config.context_length != CONTEXT_LENGTH
                or config.hidden_size != self.WIDTH):
            raise RuntimeError("the checkpoint's shape is not the one this adapter was written for")
        return network.to(device).eval()

    def _embed_batch(self, series: np.ndarray, observed: np.ndarray) -> np.ndarray:
        import torch

        b, c, length = series.shape
        values, padding = fill_as_the_makers_do(series, observed)
        values = subtract_first_observed(values, padding)
        front = -length % PATCH
        values = np.pad(values.reshape(b * c, length), ((0, 0), (front, 0)))
        padding = np.pad(padding.reshape(b * c, length), ((0, 0), (front, 0)), constant_values=True)
        hidden = self._model(
            past_values=torch.from_numpy(values).to(self._device),
            past_values_padding=torch.from_numpy(padding.astype(np.int64)).to(self._device),
        ).last_hidden_state.float()
        if self.pooling == "last":
            vectors = hidden[:, -1]
        else:
            read = torch.from_numpy(~padding.reshape(b * c, -1, PATCH)[..., -1]).to(self._device)
            # Selected, not weighted by 0, so a padded patch's state never enters the sum, whatever it holds.
            kept = torch.where(read.unsqueeze(-1), hidden, torch.zeros((), dtype=hidden.dtype, device=hidden.device))
            vectors = kept.sum(dim=1) / read.sum(dim=1, keepdim=True).to(hidden.dtype)
        return vectors.reshape(b, c * self.WIDTH).cpu().numpy().astype(np.float32)


__all__ = ["CONTEXT_LENGTH", "GAP_FILLS", "PATCH", "SHIFT", "TimesFm25Embedder", "fill_as_the_makers_do",
           "subtract_first_observed"]
