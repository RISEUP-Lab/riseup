"""A bidirectional transformer encoder that reconstructs hidden slots. **A placeholder.**

BERT-style: the objective hides a fraction of observed slots; the encoder sees
the rest, in both directions, and regresses what was hidden. Bidirectional
attention is fine inside a window that ends at ``t``.
"""

from __future__ import annotations

import torch
from torch import nn

from riseup.models.backbones.embedding import EpochTokenEmbedding


class MaskedEncoder(nn.Module):
    """``(values, observed, hidden) -> a reconstruction per slot``.

    Parameters
    ----------
    n_channels, epochs_per_day, window_len : int
        The input shape the engine supplies (``registry.INPUT_SHAPE_KWARGS``):
        the width of the channel axis, which is also the width of the
        reconstruction, and the window in slots per day and days, which sizes
        the position table.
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
            n_channels, d_model, max_tokens=epochs_per_day * window_len, mask_token=True
        )
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, 4 * d_model, dropout, batch_first=True, norm_first=True
        )
        self.blocks = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_channels)

    def encode(
        self, values: torch.Tensor, observed: torch.Tensor, hidden: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Per-slot representations, ``(batch, T, d_model)``. ``hidden=None`` hides nothing."""
        if hidden is None:
            hidden = torch.zeros(values.shape[:2], dtype=torch.bool, device=values.device)
        return self.norm(self.blocks(self.embed(values, observed, hidden)))

    def forward(
        self, values: torch.Tensor, observed: torch.Tensor, hidden: torch.Tensor | None = None
    ) -> torch.Tensor:
        """``(batch, T, channels)``: a reconstruction of every slot, hidden or not."""
        return self.head(self.encode(values, observed, hidden))
