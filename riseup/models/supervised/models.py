"""The registered supervised array models (``registry.MODELS``).

Six classifiers, each :class:`~riseup.models.supervised.base.SupervisedArrayModel`
plus a network from ``networks`` and the sizes it takes. Defaults are small:
these are starting points to compare, not tuned architectures.

| Key | Class | Level | Network |
|---|---|---|---|
| ``mlp`` | :class:`MLPClassifier` | unit | flattened window and mask -> 2 hidden layers |
| ``cnn`` | :class:`CNNClassifier` | unit | 1-D convolutions over the slot timeline, mean-pooled |
| ``lstm`` | :class:`LSTMClassifier` | unit | an LSTM over hour tokens |
| ``transformer`` | :class:`TransformerClassifier` | unit | a Transformer encoder over hour tokens |
| ``seq_lstm`` | :class:`SequenceLSTMClassifier` | sequence | the CNN per unit -> an LSTM across a block's units |
| ``seq_transformer`` | :class:`SequenceTransformerClassifier` | sequence | the CNN per unit -> a Transformer across them, positions by day offset |

And a regressor for each unit-level classifier, ``<key>_regressor``:
:class:`~riseup.models.supervised.base.SupervisedArrayRegressor` with **the
classifier's encoder** (the same function, ``_encoder``, so the two networks
cannot drift) and one linear output, its sizes and defaults the classifier's,
and a loss of values (``loss``, ``huber_delta``) in place of a loss of classes
(``loss``, ``focal_gamma``). A key of its own, never a widened
classifier: a key names what the model is, and a registry entry is hashed
(``docs/developer/models/developer-guide/target-kinds.md``).

Each class's ``__init__`` names the input shape and its sizes, and passes every
training setting on as ``**training`` (the learning rate, the optimiser, the
scheduler, the loss: ``base.ArrayModelBase``'s *training menus*), which
``ArrayModelBase.__init_subclass__`` writes into its signature with their
defaults, so each default is written once, in ``base.py``. A sequence model
names ``batch_size`` itself: its default is 16, not 64.

| Key | Class |
|---|---|
| ``mlp_regressor`` | :class:`MLPRegressor` |
| ``cnn_regressor`` | :class:`CNNRegressor` |
| ``lstm_regressor`` | :class:`LSTMRegressor` |
| ``transformer_regressor`` | :class:`TransformerRegressor` |

The two sequence models have no regressor: ``seq_lstm_regressor`` and
``seq_transformer_regressor`` are a later item (registered and tested, or not
registered at all), so a value task is scored by unit-level rungs.
"""

from __future__ import annotations

import typing as t

from torch import nn

from riseup.models import domains
from riseup.models.supervised import networks
from riseup.models.supervised.base import SupervisedArrayModel, SupervisedArrayRegressor

__all__ = [
    "CNNClassifier",
    "CNNRegressor",
    "LSTMClassifier",
    "LSTMRegressor",
    "MLPClassifier",
    "MLPRegressor",
    "SequenceLSTMClassifier",
    "SequenceTransformerClassifier",
    "TransformerClassifier",
    "TransformerRegressor",
]


class MLPClassifier(SupervisedArrayModel):
    """``mlp``: the flattened window and its mask through two hidden layers of ``hidden_dim``."""

    level = "unit"

    def __init__(self, n_channels: int, *, epochs_per_day: int, window_len: int, hidden_dim: int = 128,
                 dropout: float = 0.1, **training: t.Any) -> None:
        super().__init__(n_channels, epochs_per_day=epochs_per_day, window_len=window_len, **training)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)

    def _encoder(self) -> nn.Module:
        return networks.MLPEncoder(self.n_channels, epochs_per_day=self.epochs_per_day,
                                   window_len=self.window_len, hidden_dim=self.hidden_dim, dropout=self.dropout)


class CNNClassifier(SupervisedArrayModel):
    """``cnn``: ``n_layers`` convolution blocks of ``n_filters`` over the slot timeline, mean-pooled."""

    level = "unit"

    def __init__(self, n_channels: int, *, epochs_per_day: int, window_len: int, n_filters: int = 32,
                 kernel_size: int = 5, n_layers: int = 3, dropout: float = 0.1, **training: t.Any) -> None:
        super().__init__(n_channels, epochs_per_day=epochs_per_day, window_len=window_len, **training)
        self.n_filters = int(n_filters)
        self.kernel_size = int(kernel_size)
        self.n_layers = int(n_layers)
        self.dropout = float(dropout)

    def _encoder(self) -> nn.Module:
        return networks.CNNEncoder(self.n_channels, epochs_per_day=self.epochs_per_day,
                                   window_len=self.window_len, n_filters=self.n_filters,
                                   kernel_size=self.kernel_size, n_layers=self.n_layers, dropout=self.dropout)


class LSTMClassifier(SupervisedArrayModel):
    """``lstm``: an LSTM of ``hidden_dim`` over tokens of ``patch_len`` slots (default one hour).

    ``dropout`` is torch's ``nn.LSTM`` dropout, applied to the output of every stacked layer but the last
    (:class:`~riseup.models.supervised.networks.LSTMEncoder`), so it is read only when ``n_layers`` is above 1; left
    out, it is 0 with one layer and 0.1 above (``models.domains.count_defaults``, the one declaration, which
    ``fit.resolve_params`` records). A dropout above 0 that one layer would ignore is refused before a run, fixed or
    searched (``models.domains.unread_by_count``); a search that draws ``n_layers`` and ``dropout`` together is
    allowed, since its trials with more than one layer read the dropout.
    """

    level = "unit"

    def __init__(self, n_channels: int, *, epochs_per_day: int, window_len: int, hidden_dim: int = 64,
                 n_layers: int = 1, dropout: float | None = None, patch_len: int | None = None,
                 **training: t.Any) -> None:
        super().__init__(n_channels, epochs_per_day=epochs_per_day, window_len=window_len, **training)
        self.hidden_dim = int(hidden_dim)
        self.n_layers = int(n_layers)
        if dropout is None:  # left out: 0 with one layer, 0.1 above (the domain's declaration)
            dropout = domains.count_defaults(domains.LSTM, {"n_layers": self.n_layers})["dropout"]
        self.dropout = float(dropout)
        self.patch_len = None if patch_len is None else int(patch_len)

    def _encoder(self) -> nn.Module:
        return networks.LSTMEncoder(self.n_channels, epochs_per_day=self.epochs_per_day,
                                    window_len=self.window_len, hidden_dim=self.hidden_dim,
                                    n_layers=self.n_layers, dropout=self.dropout, patch_len=self.patch_len)


class TransformerClassifier(SupervisedArrayModel):
    """``transformer``: a Transformer encoder of ``d_model`` over tokens of ``patch_len`` slots."""

    level = "unit"

    def __init__(self, n_channels: int, *, epochs_per_day: int, window_len: int, d_model: int = 32, n_layers: int = 2,
                 n_heads: int = 4, dropout: float = 0.1, patch_len: int | None = None, **training: t.Any) -> None:
        super().__init__(n_channels, epochs_per_day=epochs_per_day, window_len=window_len, **training)
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.dropout = float(dropout)
        self.patch_len = None if patch_len is None else int(patch_len)

    def _encoder(self) -> nn.Module:
        return networks.TransformerEncoder(self.n_channels, epochs_per_day=self.epochs_per_day,
                                           window_len=self.window_len, d_model=self.d_model,
                                           n_layers=self.n_layers, n_heads=self.n_heads, dropout=self.dropout,
                                           patch_len=self.patch_len)


class _SequenceClassifier(SupervisedArrayModel):
    """The two sequence models: a CNN trunk per unit, then ``MIXER`` across a block's units."""

    level = "sequence"
    MIXER: str = ""

    def _init_sequence(self, *, trunk_filters, trunk_layers, kernel_size, d_model, seq_layers, n_heads,
                       dropout) -> None:
        self.trunk_filters = int(trunk_filters)
        self.trunk_layers = int(trunk_layers)
        self.kernel_size = int(kernel_size)
        self.d_model = int(d_model)
        self.seq_layers = int(seq_layers)
        self.n_heads = int(n_heads)
        self.dropout = float(dropout)

    def _encoder(self) -> nn.Module:
        return networks.SequenceNetwork(
            self.n_channels, epochs_per_day=self.epochs_per_day, window_len=self.window_len, mixer=self.MIXER,
            trunk_filters=self.trunk_filters, trunk_layers=self.trunk_layers, kernel_size=self.kernel_size,
            d_model=self.d_model, seq_layers=self.seq_layers, n_heads=self.n_heads, dropout=self.dropout)


class SequenceLSTMClassifier(_SequenceClassifier):
    """``seq_lstm``: the CNN trunk per unit, then an LSTM of ``d_model`` across a block's units in time order.

    ``dropout`` is read by the trunk whatever ``seq_layers`` is; the LSTM across units applies it only between its
    stacked layers, as torch's ``nn.LSTM`` does, so not at ``seq_layers`` 1
    (:class:`~riseup.models.supervised.networks.SequenceNetwork`).
    """

    MIXER = "lstm"

    def __init__(self, n_channels: int, *, epochs_per_day: int, window_len: int, trunk_filters: int = 32,
                 trunk_layers: int = 3, kernel_size: int = 5, d_model: int = 32, seq_layers: int = 1,
                 dropout: float = 0.1, batch_size: int = 16, **training: t.Any) -> None:
        super().__init__(n_channels, epochs_per_day=epochs_per_day, window_len=window_len, batch_size=batch_size,
                         **training)
        # An LSTM has no attention heads; one is passed so the network's signature is shared.
        self._init_sequence(trunk_filters=trunk_filters, trunk_layers=trunk_layers, kernel_size=kernel_size,
                            d_model=d_model, seq_layers=seq_layers, n_heads=1, dropout=dropout)


class SequenceTransformerClassifier(_SequenceClassifier):
    """``seq_transformer``: the CNN trunk per unit, then a Transformer of ``d_model`` across a block's units."""

    MIXER = "transformer"

    def __init__(self, n_channels: int, *, epochs_per_day: int, window_len: int, trunk_filters: int = 32,
                 trunk_layers: int = 3, kernel_size: int = 5, d_model: int = 32, seq_layers: int = 2,
                 n_heads: int = 4, dropout: float = 0.1, batch_size: int = 16, **training: t.Any) -> None:
        super().__init__(n_channels, epochs_per_day=epochs_per_day, window_len=window_len, batch_size=batch_size,
                         **training)
        self._init_sequence(trunk_filters=trunk_filters, trunk_layers=trunk_layers, kernel_size=kernel_size,
                            d_model=d_model, seq_layers=seq_layers, n_heads=n_heads, dropout=dropout)


# --- the regressors: each classifier's encoder with one linear output ------------------------------


class MLPRegressor(SupervisedArrayRegressor):
    """``mlp_regressor``: :class:`MLPClassifier`'s network with one linear output."""

    level = "unit"
    _encoder = MLPClassifier._encoder

    def __init__(self, n_channels: int, *, epochs_per_day: int, window_len: int, hidden_dim: int = 128,
                 dropout: float = 0.1, **training: t.Any) -> None:
        super().__init__(n_channels, epochs_per_day=epochs_per_day, window_len=window_len, **training)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)


class CNNRegressor(SupervisedArrayRegressor):
    """``cnn_regressor``: :class:`CNNClassifier`'s network with one linear output."""

    level = "unit"
    _encoder = CNNClassifier._encoder

    def __init__(self, n_channels: int, *, epochs_per_day: int, window_len: int, n_filters: int = 32,
                 kernel_size: int = 5, n_layers: int = 3, dropout: float = 0.1, **training: t.Any) -> None:
        super().__init__(n_channels, epochs_per_day=epochs_per_day, window_len=window_len, **training)
        self.n_filters = int(n_filters)
        self.kernel_size = int(kernel_size)
        self.n_layers = int(n_layers)
        self.dropout = float(dropout)


class LSTMRegressor(SupervisedArrayRegressor):
    """``lstm_regressor``: :class:`LSTMClassifier`'s network with one linear output, and its ``dropout`` rule."""

    level = "unit"
    _encoder = LSTMClassifier._encoder

    def __init__(self, n_channels: int, *, epochs_per_day: int, window_len: int, hidden_dim: int = 64,
                 n_layers: int = 1, dropout: float | None = None, patch_len: int | None = None,
                 **training: t.Any) -> None:
        super().__init__(n_channels, epochs_per_day=epochs_per_day, window_len=window_len, **training)
        self.hidden_dim = int(hidden_dim)
        self.n_layers = int(n_layers)
        if dropout is None:  # left out: 0 with one layer, 0.1 above (the domain's declaration)
            dropout = domains.count_defaults(domains.LSTMRegressor, {"n_layers": self.n_layers})["dropout"]
        self.dropout = float(dropout)
        self.patch_len = None if patch_len is None else int(patch_len)


class TransformerRegressor(SupervisedArrayRegressor):
    """``transformer_regressor``: :class:`TransformerClassifier`'s network with one linear output."""

    level = "unit"
    _encoder = TransformerClassifier._encoder

    def __init__(self, n_channels: int, *, epochs_per_day: int, window_len: int, d_model: int = 32, n_layers: int = 2,
                 n_heads: int = 4, dropout: float = 0.1, patch_len: int | None = None, **training: t.Any) -> None:
        super().__init__(n_channels, epochs_per_day=epochs_per_day, window_len=window_len, **training)
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.dropout = float(dropout)
        self.patch_len = None if patch_len is None else int(patch_len)

