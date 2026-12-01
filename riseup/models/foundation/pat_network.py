# Adapted from the Pretrained Actigraphy Transformer (PAT) by Franklin Y. Ruan, Aiwei Zhang, Jenny Y. Oh,
# SouYoung Jin and Nicholas C. Jacobson, https://github.com/njacobsonlab/Pretrained-Actigraphy-Transformer,
# licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Changes: the authors' Keras encoder
# (TransformerBlock, get_positional_embeddings and load_encoder_model in their notebooks) rewritten in PyTorch;
# the positional table computed in float64 and rounded once to float32; an optional mask leaving patches out of
# attention. This file is distributed under CC BY 4.0, as is the rest of the riseup package.
"""The PAT encoder in PyTorch: the network of :mod:`riseup.models.foundation.pat`, nothing else.

🛑 **Imports torch at module level**, so only :mod:`.pat`'s functions that run the
model import this module (inside the function). Listing the catalogue, or
reading :attr:`pat.PatEmbedder.MAX_SERIES_LENGTH`, never loads it.

It reproduces the Keras encoder of the authors' repository layer for layer
(``load_encoder_model`` and ``TransformerBlock`` in the fine-tuning demo the
README links; Supplementary Table 1 of Ruan et al.):

1. the series, a whole number of patches long, is cut into consecutive patches
   of ``patch_size`` minutes (Keras ``Reshape``);
2. each patch is mapped to ``embed_dim`` numbers by one linear layer
   (``Dense``, named ``dense``);
3. fixed sine-cosine positional embeddings are added -- the first half of the
   vector sines, the second half cosines, not interleaved
   (``get_positional_embeddings``; :func:`positional_embeddings` says why the
   table is computed in float64);
4. ``num_layers`` post-norm transformer blocks: multi-head self-attention with
   **``key_dim = embed_dim`` per head** (so ``num_heads x 96`` numbers inside
   attention, not 96 split across heads), a residual and a layer norm
   (epsilon 1e-6), a ReLU feed-forward network, a residual and a layer norm.

There is no class token and no final norm: the encoder's output is one
``embed_dim`` vector per patch.

The attention keeps Keras' own parameter shapes (``(embed_dim, heads,
key_dim)`` for the query, key and value kernels, ``(heads, key_dim,
embed_dim)`` for the output), so converting a checkpoint is a renaming
(``pat.keras_state_dict``); the dense and layer-norm layers are torch's own,
their kernels transposed on conversion.

**A patch can be left out.** :meth:`PatEncoder.forward` takes an optional
``keep`` mask over patches; a patch not kept is no key of any attention, so
the kept patches' outputs equal those of an encoder fed only the kept patches
with their own positions -- the input the encoder saw in pre-training, where
the masked autoencoder removes the masked patches before the encoder
(``MaskLayer`` in the pre-training notebook). A test holds the two equal, and
the weights test checks it against TensorFlow running that notebook's route.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def positional_embeddings(n_patches: int, embed_dim: int) -> torch.Tensor:
    """``(n_patches, embed_dim)`` float32: sines then cosines, the repository's formula.

    ``div_term = exp(arange(0, D, 2) * -ln(10000) / D)``; row *i* is
    ``[sin(i * div_term), cos(i * div_term)]``, concatenated
    (``get_positional_embeddings``).

    🛑 **Computed in float64 and rounded once to float32**, so the table is the
    exact sinusoid on every platform. The repository computes it in float32,
    whose ``exp`` and ``sin`` differ between implementations: TensorFlow's and
    torch's CPU kernels disagree by up to 1.2e-4 at the farthest patches of a
    week, each 5e-5 to 8e-5 from the exact value, and the published weights
    were trained on a TPU, a third implementation. With TensorFlow's own table
    the port matches TensorFlow to about 1e-5 per token
    (``tests/models/foundation/test_pat.py``).
    """
    position = torch.arange(n_patches, dtype=torch.float64)[:, None]
    div_term = torch.exp(torch.arange(0, embed_dim, 2, dtype=torch.float64) * (-math.log(10000.0) / embed_dim))
    table = torch.cat([torch.sin(position * div_term), torch.cos(position * div_term)], dim=-1)
    return table.to(torch.float32)


class KerasMultiHeadAttention(nn.Module):
    """Keras ``MultiHeadAttention`` (self-attention), with its parameter shapes kept.

    Queries are scaled by ``1 / sqrt(key_dim)`` before the dot product, as Keras
    does; ``F.scaled_dot_product_attention`` applies the same scale.
    """

    def __init__(self, embed_dim: int, num_heads: int, key_dim: int) -> None:
        super().__init__()
        self.query_kernel = nn.Parameter(torch.empty(embed_dim, num_heads, key_dim))
        self.query_bias = nn.Parameter(torch.empty(num_heads, key_dim))
        self.key_kernel = nn.Parameter(torch.empty(embed_dim, num_heads, key_dim))
        self.key_bias = nn.Parameter(torch.empty(num_heads, key_dim))
        self.value_kernel = nn.Parameter(torch.empty(embed_dim, num_heads, key_dim))
        self.value_bias = nn.Parameter(torch.empty(num_heads, key_dim))
        self.output_kernel = nn.Parameter(torch.empty(num_heads, key_dim, embed_dim))
        self.output_bias = nn.Parameter(torch.empty(embed_dim))
        self.key_dim = key_dim
        bound = 1.0 / math.sqrt(embed_dim)
        for parameter in self.parameters():
            nn.init.uniform_(parameter, -bound, bound)

    def _project(self, x: torch.Tensor, kernel: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        """``(b, t, d)`` -> ``(b, heads, t, key_dim)``."""
        return torch.einsum("btd,dhk->bhtk", x, kernel) + bias[None, :, None, :]

    def forward(self, x: torch.Tensor, key_keep: torch.Tensor | None = None) -> torch.Tensor:
        """Self-attention over ``(b, t, d)``; ``key_keep`` ``(b, t)`` bool says which tokens are keys."""
        query = self._project(x, self.query_kernel, self.query_bias)
        key = self._project(x, self.key_kernel, self.key_bias)
        value = self._project(x, self.value_kernel, self.value_bias)
        mask = None if key_keep is None else key_keep[:, None, None, :]
        attended = F.scaled_dot_product_attention(query, key, value, attn_mask=mask)
        return torch.einsum("bhtk,hkd->btd", attended, self.output_kernel) + self.output_bias


class PatBlock(nn.Module):
    """One post-norm transformer block (``TransformerBlock``); dropout is inactive at inference."""

    def __init__(self, embed_dim: int, num_heads: int, ff_dim: int, eps: float) -> None:
        super().__init__()
        self.attention = KerasMultiHeadAttention(embed_dim, num_heads, key_dim=embed_dim)
        self.norm1 = nn.LayerNorm(embed_dim, eps=eps)
        self.ff1 = nn.Linear(embed_dim, ff_dim)
        self.ff2 = nn.Linear(ff_dim, embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim, eps=eps)

    def forward(self, x: torch.Tensor, key_keep: torch.Tensor | None = None) -> torch.Tensor:
        out1 = self.norm1(x + self.attention(x, key_keep))
        return self.norm2(out1 + self.ff2(F.relu(self.ff1(out1))))


class PatEncoder(nn.Module):
    """The PAT encoder: patches -> linear embedding + positions -> transformer blocks.

    Parameters
    ----------
    patch_size, embed_dim, num_heads, ff_dim, num_layers : int
        The size's architecture (``pat.SIZES``).
    layer_norm_eps : float
        1e-6 in every published size.
    """

    def __init__(self, *, patch_size: int, embed_dim: int, num_heads: int, ff_dim: int,
                 num_layers: int, layer_norm_eps: float) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.patch_embedding = nn.Linear(patch_size, embed_dim)
        self.blocks = nn.ModuleList(
            PatBlock(embed_dim, num_heads, ff_dim, layer_norm_eps) for _ in range(num_layers)
        )

    def forward(self, x: torch.Tensor, keep: torch.Tensor | None = None) -> torch.Tensor:
        """``(b, T)`` float32 -> ``(b, T / patch_size, embed_dim)``, one vector per patch.

        ``T`` must be a whole number of patches. ``keep`` ``(b, P)`` bool, when
        given, leaves the other patches out of every attention; their own
        output rows are computed but mean nothing, and every row must keep at
        least one patch.
        """
        b, length = x.shape
        if length % self.patch_size:
            raise ValueError(f"the series is {length} slots, not a whole number of {self.patch_size}-slot patches")
        n_patches = length // self.patch_size
        if keep is not None and (keep.shape != (b, n_patches) or not bool(keep.any(dim=1).all())):
            raise ValueError("keep must be (batch, patches) and keep at least one patch per row")
        tokens = self.patch_embedding(x.reshape(b, n_patches, self.patch_size))
        tokens = tokens + positional_embeddings(n_patches, self.embed_dim).to(tokens.device)
        for block in self.blocks:
            tokens = block(tokens, keep)
        return tokens


__all__ = ["KerasMultiHeadAttention", "PatBlock", "PatEncoder", "positional_embeddings"]
