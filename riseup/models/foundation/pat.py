# Adapted from the Pretrained Actigraphy Transformer (PAT) by Franklin Y. Ruan, Aiwei Zhang, Jenny Y. Oh,
# SouYoung Jin and Nicholas C. Jacobson, https://github.com/njacobsonlab/Pretrained-Actigraphy-Transformer,
# licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Changes: the model sizes (the
# repository's README and notebooks) and the names of its Keras weights restated in Python to read the published
# encoder weights without TensorFlow; the authors' preprocessing (a z-score per minute fitted on people) applied
# from statistics given to the embedder; patches with a missing minute left out, as the encoder's pre-training
# leaves out masked patches. This file is distributed under CC BY 4.0, as is the rest of the riseup package.
"""The Pretrained Actigraphy Transformer (PAT; Ruan et al., CC-BY-4.0) as a frozen embedder.

PAT is a small transformer encoder (274,720 / 993,440 / 1,984,192 parameters
for small / medium / large) pre-trained as a masked autoencoder on **one value
per minute** of movement over a week (10,080 minutes) from NHANES participants
(Ruan et al., "A Foundation Model for Wearable Movement Data in Mental Health
Research", IEEE J Biomed Health Inform, doi:10.1109/JBHI.2026.3694809; code and
weights: github.com/njacobsonlab/Pretrained-Actigraphy-Transformer). It reads
**one series at a time**. The network is :mod:`.pat_network`, a PyTorch port of
the authors' Keras encoder, loaded from weights converted by
``scripts/foundation/convert_pat_weights.py`` (:func:`keras_state_dict`).

What the model was trained on (the input contract)
---------------------------------------------------
- **The unit.** NHANES 2003-04 and 2005-06: a hip-worn uniaxial ActiGraph
  AM-7164, activity counts per minute; 2011-12 and 2013-14 (the 29 k weight
  set): a wrist-worn ActiGraph GT3X+, the three axes summed into one value per
  minute (paper §III.B.1; NHANES released those years in MIMS units). Never
  ENMO.
- 🛑 **Standardised by the cohort, never raw.** Each NHANES cycle was z-scored
  with scikit-learn's ``StandardScaler`` (paper §III.B.1) over people, **minute
  by minute**: a ``(people, 10,080)`` matrix scaled column by column, so a value
  is how active the person was at that minute of the week compared with the
  others. The model does not rescale its input itself
  (:attr:`PatEmbedder.RESCALES_INPUT`).
- **Lengths.** Trained at 10,080 minutes; the positional embeddings are
  computed for any number of patches.

How a window is fed (``base.py`` for the shared part)
-----------------------------------------------------
- 🛑 **One value per minute only**: ``epochs_per_day`` must be 1,440, the
  resolution PAT was pre-trained on; any other grid is refused. A whole day is
  80 patches of 18 minutes (small, medium) or 160 of 9 (large), so a window of
  whole days never needs padding.
- 🛑 **At most a week** (:data:`TRAINED_LENGTH`, 10,080 minutes), the longest
  input the published weights were trained on. A longer window is refused,
  never truncated.
- Each channel is embedded on its own, as one series.
- 🛑 **Standardised with statistics fitted on people**, the published rule:
  each minute of the window (each position of the flattened series, per
  channel) has a mean and a standard deviation fitted on other people's
  windows, handed to the embedder as :class:`PositionStatistics` through
  :meth:`PatEmbedder.use_statistics` before :meth:`~PatEmbedder.embed`, which
  refuses without them. A value becomes ``(value - mean) / sd``, a standard
  deviation of zero counting as one (``StandardScaler``'s convention for a
  constant column). Which people the statistics are fitted on is the caller's
  decision, made outside this module.
- 🛑 **A patch with any missing minute is left out**: no other patch attends
  to it and the pooling skips it; the patches read keep their own positions.
  This is the input PAT's encoder saw in pre-training, where the masked
  autoencoder removes 90 % of the patches before the encoder, so the model is
  told about gaps at the patch level (:attr:`PatEmbedder.TAKES_MASK`), as
  MOMENT is about its 8-slot blocks. A window needs at least one whole patch
  per channel (:meth:`PatEmbedder._embeddable_series`).

Pooling
-------
``"mean"`` -- the mean of the encoder's output vectors over the patches it
read: the published embedding (global average pooling over the encoder's
output, Supplementary Table 1; the demo's ``GlobalAveragePooling1D``). PAT has
no class token. Channels concatenated: ``d = C x 96``.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import typing as t

import numpy as np

from riseup.models.foundation import base
# The statistics' one definition is the generic module's: the embeddings cache fits them there and hands them
# over through use_statistics, and may not import one model's module.
from riseup.models.foundation.standardise import PositionStatistics

#: Slots per day PAT reads: one per minute, its pre-training resolution.
EPOCHS_PER_DAY: int = 1440
#: The length the published weights were pre-trained on: a week of minutes.
TRAINED_LENGTH: int = 10_080
#: Numbers per patch vector in every published size.
EMBED_DIM: int = 96
#: The layer norms' epsilon in every published size (``TransformerBlock``).
LAYER_NORM_EPS: float = 1e-6


@dataclasses.dataclass(frozen=True)
class PatSize:
    """One published architecture (README FAQ; Supplementary Table 1)."""

    patch_size: int
    num_heads: int
    num_layers: int
    ff_dim: int = 256
    embed_dim: int = EMBED_DIM

    def config(self) -> dict[str, t.Any]:
        """The keyword arguments of ``pat_network.PatEncoder``."""
        return {"patch_size": self.patch_size, "embed_dim": self.embed_dim, "num_heads": self.num_heads,
                "ff_dim": self.ff_dim, "num_layers": self.num_layers, "layer_norm_eps": LAYER_NORM_EPS}


#: The three published sizes.
SIZES: dict[str, PatSize] = {
    "small": PatSize(patch_size=18, num_heads=6, num_layers=1),
    "medium": PatSize(patch_size=18, num_heads=12, num_layers=2),
    "large": PatSize(patch_size=9, num_heads=12, num_layers=4),
}


def whole_patches(observed: np.ndarray, patch_size: int) -> np.ndarray:
    """``(..., T)`` flags -> ``(..., T / patch_size)``: patches whose every slot is observed."""
    *lead, length = observed.shape
    return observed.reshape(*lead, length // patch_size, patch_size).all(axis=-1)


class PatEmbedder(base.Embedder):
    """PAT's encoder, frozen, one channel at a time (module docstring).

    Construction takes only the window's shape and the pooling; the
    statistics PAT's input is standardised with are data, handed over with
    :meth:`use_statistics` before :meth:`embed`.
    """

    #: The ``SIZES`` key.
    SIZE: t.ClassVar[str]
    POOLINGS = ("mean",)
    WIDTH = EMBED_DIM
    #: Each channel goes in as its own univariate series: PAT was pre-trained on one movement series.
    CHANNELS_TOGETHER = False
    #: Told about gaps at the patch level: a patch with a missing minute is left out of attention and pooling,
    #: as the masked autoencoder removes masked patches before the encoder in pre-training (``MaskLayer``,
    #: Pretraining/PAT_Pretraining.ipynb cell 22; paper §III.D.1).
    TAKES_MASK = True
    #: The encoder applies nothing to its input before the patch projection (``Reshape`` then ``Dense``:
    #: ``load_encoder_model`` in the fine-tuning demo the README links, and ``create_model`` in
    #: Pretraining/PAT_Pretraining.ipynb cell 22); its input is standardised beforehand with scikit-learn's
    #: ``StandardScaler`` fitted on people, minute by minute (paper §III.B.1; Fine-tuning/PAT_finetuning.ipynb
    #: cells 20 and 33, Model Explainability/PAT_Explainability.ipynb cell 15, the demo's cell 24). So the level
    #: and spread as given change its numbers.
    RESCALES_INPUT = False
    #: Its input is standardised across people minute by minute (the module docstring): the embeddings cache
    #: fits the statistics on one job's fit people (``foundation/standardise.py``) and hands them over.
    FITTED_INPUT = "per_position_zscore"
    #: Movement only: PAT was pre-trained on one movement value per minute (activity counts, or summed MIMS).
    READS = ("enmo", "mad", "steps")
    #: One value per minute, its pre-training resolution: any other grid is refused (``base.resolution_problem``).
    EPOCHS_PER_DAY = EPOCHS_PER_DAY
    MAX_SERIES_LENGTH = TRAINED_LENGTH

    def __init__(self, *, n_channels: int, epochs_per_day: int, window_len: int, pooling: str) -> None:
        # Another grid than one value a minute is refused by base.Embedder (EPOCHS_PER_DAY, resolution_problem).
        super().__init__(n_channels=n_channels, epochs_per_day=epochs_per_day,
                         window_len=window_len, pooling=pooling)
        self._statistics: PositionStatistics | None = None

    @property
    def patch_size(self) -> int:
        """Minutes per patch: 18 for small and medium, 9 for large."""
        return SIZES[self.SIZE].patch_size

    @property
    def statistics(self) -> PositionStatistics | None:
        """The statistics the input is standardised with, or ``None`` before :meth:`use_statistics`."""
        return self._statistics

    def use_statistics(self, statistics: PositionStatistics) -> None:
        """Standardise every window with these statistics from now on.

        Raises
        ------
        base.EmbedderError
            Not a :class:`PositionStatistics`, or not ``(n_channels,
            series_length)``.
        """
        if not isinstance(statistics, PositionStatistics):
            raise base.EmbedderError(f"{self.key}: statistics must be pat.PositionStatistics, "
                                     f"got {type(statistics).__name__}")
        expected = (self.n_channels, self.series_length)
        if statistics.mean.shape != expected:
            raise base.EmbedderError(f"{self.key}: statistics must be {expected} (channels, minutes of the "
                                     f"window), got {statistics.mean.shape}")
        self._statistics = statistics

    def embed(self, values: np.ndarray, mask: np.ndarray, *, batch_size: int, device: str = "cpu",
              weights_dir: str | pathlib.Path | None = None, cache_dir: str | pathlib.Path | None = None,
              download: bool = False, progress: bool = False) -> np.ndarray:
        """``base.Embedder.embed``, refused before :meth:`use_statistics` (module docstring)."""
        if self._statistics is None:
            raise base.EmbedderError(
                f"{self.key} reads each minute standardised with a mean and a standard deviation fitted on "
                "people (its authors' rule); none were given. Call use_statistics(...) first."
            )
        return super().embed(values, mask, batch_size=batch_size, device=device, weights_dir=weights_dir,
                             cache_dir=cache_dir, download=download, progress=progress)

    def _embeddable_series(self, observed: np.ndarray) -> np.ndarray:
        return whole_patches(observed, self.patch_size).any(axis=2).all(axis=1)

    def _load(self, path: pathlib.Path, device: str) -> t.Any:
        from safetensors.torch import load_file

        from riseup.models.foundation.pat_network import PatEncoder

        expected = SIZES[self.SIZE].config()
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        found = {name: config.get(name) for name in expected}
        if found != expected:
            raise RuntimeError(f"{self.key}: the checkpoint's architecture {found} is not the {self.SIZE} "
                               f"one this adapter was written for {expected}")
        network = PatEncoder(**expected)
        network.load_state_dict(load_file(str(path / "model.safetensors"), device="cpu"), strict=True)
        network.eval()
        return network.to(device)

    def _embed_batch(self, series: np.ndarray, observed: np.ndarray) -> np.ndarray:
        import torch

        b, c, length = series.shape
        statistics = self._statistics
        z = (series.astype(np.float64) - statistics.mean[None]) / statistics.scale[None]
        z = np.where(observed, z, 0.0).astype(np.float32)
        keep = torch.from_numpy(whole_patches(observed, self.patch_size).reshape(b * c, -1)).to(self._device)
        x = torch.from_numpy(np.ascontiguousarray(z.reshape(b * c, length))).to(self._device)
        tokens = self._model(x, keep).float()
        weights = keep.to(tokens.dtype)
        pooled = (tokens * weights[..., None]).sum(1) / weights.sum(1, keepdim=True)
        return pooled.reshape(b, c * self.WIDTH).cpu().numpy().astype(np.float32)


class PatSmallEmbedder(PatEmbedder):
    key = "pat_small"
    SIZE = "small"


class PatMediumEmbedder(PatEmbedder):
    key = "pat_medium"
    SIZE = "medium"


class PatLargeEmbedder(PatEmbedder):
    key = "pat_large"
    SIZE = "large"


# --- converting the published Keras weights ---------------------------------------------------

_ATTENTION = {"query/kernel:0": "query_kernel", "query/bias:0": "query_bias",
              "key/kernel:0": "key_kernel", "key/bias:0": "key_bias",
              "value/kernel:0": "value_kernel", "value/bias:0": "value_bias",
              "attention_output/kernel:0": "output_kernel", "attention_output/bias:0": "output_bias"}
_NORMS = {"gamma:0": "weight", "beta:0": "bias"}


class ConversionError(ValueError):
    """A Keras file that is not one of the published PAT encoders."""


def _text(value: t.Any) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def keras_state_dict(h5_path: str | pathlib.Path) -> tuple[dict[str, np.ndarray], dict[str, t.Any]]:
    """Read a published PAT encoder's Keras weights file into a ``PatEncoder`` state dict.

    The file is the one ``model.save_weights`` writes (Keras 2 HDF5): a group
    per layer, ``dense`` (the patch embedding) and
    ``encoder_layer_<i>_transformer`` (one per block), each listing its
    weights in ``weight_names``. Read with ``h5py`` only -- no TensorFlow.
    Values are copied unchanged: attention kernels keep Keras' shapes; dense
    kernels are transposed to torch's ``(out, in)``; layer-norm
    ``gamma``/``beta`` become ``weight``/``bias``.

    Returns
    -------
    state : dict of str to float32 ndarray
        Keys of ``pat_network.PatEncoder.state_dict()``.
    config : dict
        The architecture (``PatSize.config()``), its ``size`` name, and the
        file's ``keras_version``.

    Raises
    ------
    ConversionError
        A layer or weight other than the encoder's, a missing one, or an
        architecture that is none of :data:`SIZES` -- for instance the
        convolutional patch-embedding variant, or a fine-tuned model with its
        classification head.
    """
    import h5py

    state: dict[str, np.ndarray] = {}
    with h5py.File(h5_path, "r") as handle:
        try:
            return _read_keras_encoder(handle, h5_path, state)
        except KeyError as error:
            # A file without Keras 2's layer and weight listings (a Keras 3 file, or another HDF5 file): said as a
            # conversion error, as for any file that is not a published encoder, never a bare KeyError.
            raise ConversionError(f"{h5_path}: not a Keras 2 weights file of a PAT encoder (no {error} entry, which "
                                  "Keras 2's save_weights writes)") from None


def _read_keras_encoder(handle: t.Any, h5_path: str | pathlib.Path,
                        state: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], dict[str, t.Any]]:
    """The body of :func:`keras_state_dict`, on an open file: a missing listing raises ``KeyError``, which the caller
    says as a :class:`ConversionError`."""
    layers = [_text(name) for name in handle.attrs["layer_names"]]
    weighted = [name for name in layers if len(handle[name].attrs["weight_names"])]
    blocks = [name for name in weighted if name != "dense"]
    expected_blocks = [f"encoder_layer_{i}_transformer" for i in range(1, len(blocks) + 1)]
    if "dense" not in weighted or blocks != expected_blocks:
        raise ConversionError(f"{h5_path}: layers with weights {weighted} are not a PAT encoder's "
                              f"(dense, then {expected_blocks or 'encoder_layer_<i>_transformer'})")

    def read(layer: str) -> dict[str, np.ndarray]:
        group = handle[layer]
        return {_text(name): np.asarray(group[_text(name)], dtype=np.float32)
                for name in group.attrs["weight_names"]}

    dense = read("dense")
    if set(dense) != {"dense/kernel:0", "dense/bias:0"}:
        raise ConversionError(f"{h5_path}: unexpected patch-embedding weights {sorted(dense)}")
    state["patch_embedding.weight"] = dense["dense/kernel:0"].T.copy()
    state["patch_embedding.bias"] = dense["dense/bias:0"]
    for index, layer in enumerate(blocks):
        prefix = f"encoder_layer_{index + 1}_"
        names = {f"{prefix}attention/{k}": f"attention.{v}" for k, v in _ATTENTION.items()}
        for norm in ("norm1", "norm2"):
            names.update({f"{prefix}{norm}/{k}": f"{norm}.{v}" for k, v in _NORMS.items()})
        for ff in ("ff1", "ff2"):
            names.update({f"{prefix}{ff}/kernel:0": f"{ff}.weight", f"{prefix}{ff}/bias:0": f"{ff}.bias"})
        weights = read(layer)
        if set(weights) != set(names):
            raise ConversionError(f"{h5_path}: block {index + 1} holds {sorted(set(weights) ^ set(names))} "
                                  "beyond or short of a PAT block's weights")
        for keras_name, torch_name in names.items():
            value = weights[keras_name]
            if torch_name.endswith(("ff1.weight", "ff2.weight")):
                value = value.T.copy()
            state[f"blocks.{index}.{torch_name}"] = value
    keras_version = _text(handle.attrs.get("keras_version", "unknown"))

    patch_size, embed_dim = state["patch_embedding.weight"].shape[::-1]
    num_heads = state["blocks.0.attention.query_kernel"].shape[1] if blocks else 0
    ff_dim = state["blocks.0.ff1.weight"].shape[0] if blocks else 0
    found = PatSize(patch_size=int(patch_size), num_heads=int(num_heads), num_layers=len(blocks),
                    ff_dim=int(ff_dim), embed_dim=int(embed_dim))
    size = next((name for name, known in SIZES.items() if known == found), None)
    if size is None:
        raise ConversionError(f"{h5_path}: architecture {found} is none of the published sizes {SIZES}")
    return state, {"size": size, **found.config(), "keras_version": keras_version}


__all__ = ["EMBED_DIM", "EPOCHS_PER_DAY", "LAYER_NORM_EPS", "SIZES", "TRAINED_LENGTH", "ConversionError",
           "PatEmbedder", "PatLargeEmbedder", "PatMediumEmbedder", "PatSize", "PatSmallEmbedder",
           "PositionStatistics", "keras_state_dict", "whole_patches"]
