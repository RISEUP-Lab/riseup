"""A decoder-only transformer over epoch tokens. **A placeholder to build on.**

Slot ``t``'s output may depend on slots ``<= t`` only (a causal attention
mask), so predicting slot ``t+1`` from it sees nothing of the future.
A test perturbs the future and checks the past does not
move.
"""

from __future__ import annotations

import torch
from torch import nn

from riseup.models.backbones.embedding import EpochTokenEmbedding


class CausalTransformer(nn.Module):
    """``(values, observed) -> a prediction per slot``, causally.

    Parameters
    ----------
    n_channels, epochs_per_day, window_len : int
        The input shape the engine supplies (``registry.INPUT_SHAPE_KWARGS``):
        the width of the channel axis, which is also the width of the
        prediction, and the window in slots per day and days, which sizes the
        position table.
    d_model, n_layers, n_heads, dropout : optional
        The usual transformer sizes. Small by default: this is a scaffold.
    """

    def __init__(
        self,
        n_channels: int,
        *,
        epochs_per_day: int,
        window_len: int,
        d_model: int = 64,
        n_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.embed = EpochTokenEmbedding(
            n_channels, d_model, max_tokens=epochs_per_day * window_len
        )
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, 4 * d_model, dropout, batch_first=True, norm_first=True
        )
        self.blocks = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_channels)

    def encode(self, values: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
        """Per-slot representations, ``(batch, T, d_model)``; slot ``t`` sees slots ``<= t``."""
        n_tokens = values.shape[1]
        causal = torch.triu(
            torch.ones(n_tokens, n_tokens, dtype=torch.bool, device=values.device), diagonal=1
        )
        return self.norm(self.blocks(self.embed(values, observed), mask=causal))

    def forward(self, values: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
        """``(batch, T, channels)``: output ``t`` is the prediction **of slot ``t+1``**."""
        return self.head(self.encode(values, observed))
