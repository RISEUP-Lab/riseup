"""Epoch tokens -- the shared input layer of the placeholder backbones.

One token is **one epoch slot** (an hour, on an hourly store) carrying every channel. The
reader's ``(batch, days, epochs_per_day, channels)`` window is flattened to
``(batch, T, channels)`` by the objective before it reaches a model, so ``T`` is
``days * epochs_per_day`` and nothing here assumes 24.

**This is where an unobserved value is filled, and the fill is visible.** The
reader hands over NaN plus a mask; the objective turns NaN into zero, and this
layer feeds the model ``[value * observed, observed]`` -- so a filled zero is
always accompanied by the flag saying it was invented. After normalisation zero
is the population mean, which is the least informative thing to write there.
"""

from __future__ import annotations

import torch
from torch import nn


class EpochTokenEmbedding(nn.Module):
    """``(values, observed) -> (batch, T, d_model)`` with a learned position per slot.

    Parameters
    ----------
    n_channels : int
        Width of the channel axis.
    d_model : int
        Token width.
    max_tokens : int
        Longest window, in slots, the position table covers. A longer input raises.
    mask_token : bool
        Whether to learn an embedding added at *hidden* slots (masked
        reconstruction). A hidden slot's values and flags are zeroed first, so
        it is distinguishable from a merely unobserved one only by this token.
    """

    def __init__(
        self, n_channels: int, d_model: int, *, max_tokens: int, mask_token: bool = False
    ) -> None:
        super().__init__()
        self.max_tokens = max_tokens
        self.project = nn.Linear(2 * n_channels, d_model)
        self.position = nn.Embedding(max_tokens, d_model)
        self.mask_token = nn.Parameter(torch.zeros(d_model)) if mask_token else None
        if self.mask_token is not None:
            nn.init.normal_(self.mask_token, std=0.02)

    def forward(
        self, values: torch.Tensor, observed: torch.Tensor, hidden: torch.Tensor | None = None
    ) -> torch.Tensor:
        n_tokens = values.shape[1]
        if n_tokens > self.max_tokens:
            raise ValueError(
                f"a window of {n_tokens} slots exceeds max_tokens={self.max_tokens}; "
                "build the model with a larger max_tokens"
            )
        flags = observed.to(values.dtype)
        if hidden is not None:
            if self.mask_token is None:
                raise ValueError("this embedding was built without a mask token")
            keep = (~hidden).unsqueeze(-1).to(values.dtype)
            values, flags = values * keep, flags * keep
        tokens = self.project(torch.cat([values * flags, flags], dim=-1))
        tokens = tokens + self.position(torch.arange(n_tokens, device=values.device))
        if hidden is not None:
            tokens = tokens + hidden.unsqueeze(-1).to(values.dtype) * self.mask_token
        return tokens
