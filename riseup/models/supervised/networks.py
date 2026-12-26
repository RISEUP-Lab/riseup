"""The torch modules behind the supervised array models.

Every network reads a unit's ``values`` and ``mask`` of shape
``(batch, L, epochs_per_day, C)`` -- or, at the sequence level,
``(batch, max_units, L, epochs_per_day, C)`` with a ``unit_mask`` and a
``day_offset`` -- and returns ``(batch, n_outputs)``: a classifier's logits, or
a regressor's one standardised prediction (``supervised/base.py``). The encoder
is the same for both; only the head's width differs (:class:`Classifier`).

**How a missing slot enters.** :func:`slot_features` turns each slot into
``[value if observed else 0, observed flag]`` per channel, so a filled zero is
always accompanied by the flag saying it was invented, and the value written at
an unobserved slot -- whatever it is, NaN included -- never reaches a weight.
That is what makes a fully masked slot's content have no effect.

**Tokens.** The LSTM and the Transformer read the window as a sequence of
**tokens**, each ``patch_len`` consecutive slots (all channels and flags of
those slots, concatenated). The default patch is one hour's slots
(:func:`default_patch_len`): one slot at 3600 s epochs, 60 at 60 s epochs, so a
week is 168 tokens at either resolution.
"""

from __future__ import annotations

import math

import torch
from torch import nn

__all__ = [
    "CNNEncoder",
    "Classifier",
    "DayOffsetEncoding",
    "LSTMEncoder",
    "MLPEncoder",
    "SequenceNetwork",
    "TransformerEncoder",
    "default_patch_len",
    "slot_features",
]

SLOTS_PER_DAY_AT_ONE_HOUR: int = 24


def slot_features(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """``(..., C)`` values and mask -> ``(..., 2C)``: the observed value (0 where unobserved), then the flag."""
    observed = torch.where(mask, values, torch.zeros((), dtype=values.dtype, device=values.device))
    return torch.cat([observed, mask.to(values.dtype)], dim=-1)


def default_patch_len(epochs_per_day: int) -> int:
    """One hour's slots: ``epochs_per_day // 24`` where a day holds whole hours, else 1."""
    if epochs_per_day % SLOTS_PER_DAY_AT_ONE_HOUR == 0:
        return epochs_per_day // SLOTS_PER_DAY_AT_ONE_HOUR
    return 1


def _resolve_patch(epochs_per_day: int, patch_len: int | None) -> int:
    patch = default_patch_len(epochs_per_day) if patch_len is None else int(patch_len)
    if patch < 1 or epochs_per_day % patch:
        raise ValueError(f"patch_len must divide epochs_per_day={epochs_per_day}, got {patch_len!r}")
    return patch


def _tokens(features: torch.Tensor, patch: int) -> torch.Tensor:
    """``(B, L, E, F)`` -> ``(B, L*E/patch, patch*F)``: consecutive slots joined into one token."""
    batch, days, per_day, width = features.shape
    return features.reshape(batch, days * per_day // patch, patch * width)


class MLPEncoder(nn.Module):
    """The flattened window and its mask -> two hidden layers -> ``hidden_dim``."""

    def __init__(self, n_channels: int, *, epochs_per_day: int, window_len: int, hidden_dim: int,
                 dropout: float) -> None:
        super().__init__()
        n_inputs = window_len * epochs_per_day * 2 * n_channels
        self.out_dim = hidden_dim
        self.layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(n_inputs, hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout),
        )

    def forward(self, values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.layers(slot_features(values, mask))


class CNNEncoder(nn.Module):
    """1-D convolutions over the window's slot timeline, channels and flags as input channels.

    ``n_layers`` blocks of convolution -> GELU -> max-pool by 2, then dropout and a
    mean over what is left of the timeline -> ``n_filters``.
    """

    def __init__(self, n_channels: int, *, epochs_per_day: int, window_len: int, n_filters: int,
                 kernel_size: int, n_layers: int, dropout: float) -> None:
        super().__init__()
        if kernel_size < 1 or n_layers < 1:
            raise ValueError("kernel_size and n_layers must be at least 1")
        blocks: list[nn.Module] = []
        width = 2 * n_channels
        for _ in range(n_layers):
            blocks += [nn.Conv1d(width, n_filters, kernel_size, padding=kernel_size // 2), nn.GELU(),
                       nn.MaxPool1d(2, ceil_mode=True)]
            width = n_filters
        self.blocks = nn.Sequential(*blocks)
        self.dropout = nn.Dropout(dropout)
        self.out_dim = n_filters

    def forward(self, values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        features = slot_features(values, mask)
        batch, days, per_day, width = features.shape
        timeline = features.reshape(batch, days * per_day, width).transpose(1, 2)
        return self.dropout(self.blocks(timeline)).mean(dim=-1)


class LSTMEncoder(nn.Module):
    """An LSTM over the window's tokens; the top layer's last hidden state -> ``hidden_dim``.

    ``dropout`` is ``nn.LSTM``'s: applied to the output of every stacked layer but the last, so with one layer there
    is none. It is passed as 0 there, since ``nn.LSTM`` warns at a dropout above 0 with one layer; the domain refuses
    such a setting before a run (``models.domains.unread_by_count``).
    """

    def __init__(self, n_channels: int, *, epochs_per_day: int, window_len: int, hidden_dim: int,
                 n_layers: int, dropout: float, patch_len: int | None) -> None:
        super().__init__()
        self.patch = _resolve_patch(epochs_per_day, patch_len)
        self.lstm = nn.LSTM(self.patch * 2 * n_channels, hidden_dim, num_layers=n_layers, batch_first=True,
                            dropout=dropout if n_layers > 1 else 0.0)
        self.out_dim = hidden_dim

    def forward(self, values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        _, (hidden, _) = self.lstm(_tokens(slot_features(values, mask), self.patch))
        return hidden[-1]


class TransformerEncoder(nn.Module):
    """A Transformer encoder over the window's tokens, learned positions, mean-pooled -> ``d_model``."""

    def __init__(self, n_channels: int, *, epochs_per_day: int, window_len: int, d_model: int, n_layers: int,
                 n_heads: int, dropout: float, patch_len: int | None) -> None:
        super().__init__()
        self.patch = _resolve_patch(epochs_per_day, patch_len)
        n_tokens = window_len * epochs_per_day // self.patch
        self.project = nn.Linear(self.patch * 2 * n_channels, d_model)
        self.position = nn.Embedding(n_tokens, d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout, batch_first=True,
                                           norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.out_dim = d_model

    def forward(self, values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        tokens = self.project(_tokens(slot_features(values, mask), self.patch))
        tokens = tokens + self.position(torch.arange(tokens.shape[1], device=tokens.device))
        return self.norm(self.blocks(tokens)).mean(dim=1)


class DayOffsetEncoding(nn.Module):
    """A unit's day offset from its sequence's first unit -> a fixed sinusoidal vector of ``d_model``.

    Sinusoidal rather than learned so any offset has a position, however long the
    record: an AoU block may run for years.
    """

    def __init__(self, d_model: int, *, base: float = 10_000.0) -> None:
        super().__init__()
        half = (d_model + 1) // 2
        frequencies = torch.exp(-math.log(base) * torch.arange(half, dtype=torch.float32) / half)
        self.register_buffer("frequencies", frequencies, persistent=False)
        self.d_model = d_model

    def forward(self, day_offset: torch.Tensor) -> torch.Tensor:
        angles = day_offset.to(self.frequencies.dtype).unsqueeze(-1) * self.frequencies
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)[..., : self.d_model]


class SequenceNetwork(nn.Module):
    """A per-unit CNN trunk, then an LSTM or a Transformer across a block's units -> ``d_model``.

    Each real unit is encoded by :class:`CNNEncoder`, projected to ``d_model`` and
    given its day-offset position; padding is never encoded and is zero. The
    LSTM reads the units in time order and returns its output at each
    sequence's last real unit (padding sits after it, so it cannot reach that
    output); the Transformer masks padding as keys and mean-pools the real
    units.

    ``dropout`` is read by the trunk at every depth. The LSTM applies it as
    ``nn.LSTM`` does, between stacked layers only, so not at ``seq_layers`` 1;
    the Transformer in each of its layers.
    """

    MIXERS = ("lstm", "transformer")

    def __init__(self, n_channels: int, *, epochs_per_day: int, window_len: int, mixer: str,
                 trunk_filters: int, trunk_layers: int, kernel_size: int, d_model: int, seq_layers: int,
                 n_heads: int, dropout: float) -> None:
        super().__init__()
        if mixer not in self.MIXERS:
            raise ValueError(f"mixer must be one of {self.MIXERS}, got {mixer!r}")
        self.mixer = mixer
        self.trunk = CNNEncoder(n_channels, epochs_per_day=epochs_per_day, window_len=window_len,
                                n_filters=trunk_filters, kernel_size=kernel_size, n_layers=trunk_layers,
                                dropout=dropout)
        self.project = nn.Linear(self.trunk.out_dim, d_model)
        self.position = DayOffsetEncoding(d_model)
        if mixer == "lstm":
            self.sequence = nn.LSTM(d_model, d_model, num_layers=seq_layers, batch_first=True,
                                    dropout=dropout if seq_layers > 1 else 0.0)
        else:
            layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout, batch_first=True,
                                               norm_first=True)
            self.sequence = nn.TransformerEncoder(layer, seq_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.out_dim = d_model

    def forward(self, values: torch.Tensor, mask: torch.Tensor, unit_mask: torch.Tensor,
                day_offset: torch.Tensor) -> torch.Tensor:
        batch, max_units = unit_mask.shape
        encoded = self.project(self.trunk(values[unit_mask], mask[unit_mask]))
        units = encoded.new_zeros((batch, max_units, encoded.shape[-1]))
        units[unit_mask] = encoded
        keep = unit_mask.unsqueeze(-1).to(units.dtype)
        units = (units + self.position(day_offset)) * keep
        if self.mixer == "lstm":
            outputs, _ = self.sequence(units)
            last = unit_mask.sum(dim=1) - 1
            pooled = outputs[torch.arange(batch, device=outputs.device), last]
        else:
            outputs = self.sequence(units, src_key_padding_mask=~unit_mask)
            outputs = torch.where(unit_mask.unsqueeze(-1), outputs, torch.zeros_like(outputs))
            pooled = outputs.sum(dim=1) / keep.sum(dim=1)
        return self.norm(pooled)


class Classifier(nn.Module):
    """An encoder and a linear head: ``(*inputs) -> (batch, n_outputs)``.

    A classifier's head gives one logit per class (one for a binary task); a
    regressor's, one output, its standardised prediction
    (``supervised.base.SupervisedArrayRegressor``). The name is kept for both:
    a kept network's weights are keyed by it (``encoder.*``, ``head.*``).
    """

    def __init__(self, encoder: nn.Module, n_outputs: int) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(encoder.out_dim, n_outputs)

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(*inputs))
