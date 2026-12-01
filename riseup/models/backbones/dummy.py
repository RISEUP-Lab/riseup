"""🛑 The floor: predicts the channel mean, and learns nothing.

This is the right first model
precisely because it needs no GPU, no weights, no approval and no labelling --
it exercises every seam and nothing else. It is also the lower bound: a
result that does not clear this has not been shown to be a result.

After normalisation the channel mean is zero, so the prediction is zero and the
masked MSE is the variance of the target -- about 1. Any model whose loss does
not fall below that has learned nothing at all, and the number is worth
printing rather than assuming.

The mean is a learnable parameter rather than a literal zero, so the model
remains correct on unnormalised input and so the checkpoint, optimiser and
resume paths all exercise something. It is one parameter per channel.

Note this is *not* the supervised tasks' dummy, which assigns daily labels
uniformly at random. That one is a control for a supervised task and arrives
with the labelling; this is its unsupervised counterpart.

The engine's calling convention:
``forward(values, observed[, hidden])`` over
``(batch, T, channels)`` tokens for the within-window objectives, and
``forecast(values, observed, n_slots)`` for the forecast objective.
"""

from __future__ import annotations

import torch
from torch import nn


class DummyBaseline(nn.Module):
    """One learnable mean per channel, offered as the prediction everywhere.

    Parameters
    ----------
    n_channels, epochs_per_day, window_len : int
        The input shape the engine supplies (``registry.INPUT_SHAPE_KWARGS``).
        Only the channel count is used: a mean has no notion of a window.
    """

    def __init__(self, n_channels: int, *, epochs_per_day: int, window_len: int) -> None:
        super().__init__()
        self.channel_mean = nn.Parameter(torch.zeros(n_channels))

    def forward(
        self, values: torch.Tensor, observed: torch.Tensor, hidden: torch.Tensor | None = None
    ) -> torch.Tensor:
        """``(batch, T, channels)``: the mean at every slot, whatever was observed or hidden."""
        return self.channel_mean.expand(values.shape[0], values.shape[1], -1)

    def forecast(self, values: torch.Tensor, observed: torch.Tensor, n_slots: int) -> torch.Tensor:
        """``(batch, n_slots, channels)``: the mean over the whole horizon."""
        return self.channel_mean.expand(values.shape[0], n_slots, -1)
