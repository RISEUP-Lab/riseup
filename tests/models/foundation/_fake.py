"""A weight-free embedder for the tests: the interface and the cache, without a checkpoint."""

from __future__ import annotations

import numpy as np

from riseup.models import registry
from riseup.models.foundation import base, catalogue

KEY = "fake_embedder"


class FakeEmbedder(base.Embedder):
    """Per channel: the mean, the spread and the observed share of its series, and a pooling flag.

    Deterministic, sensitive to the mask (a masked slot changes the observed
    share, a zero does not), and needing no weights.
    """

    key = KEY
    POOLINGS = ("summary",)
    WIDTH = 3
    CHANNELS_TOGETHER = False
    TAKES_MASK = True  # the observed share reads the mask
    RESCALES_INPUT = False  # its mean and spread are the series' own, as recorded
    FITTED_INPUT = None  # nothing fitted on people
    READS = None  # any measure
    EPOCHS_PER_DAY = None  # any resolution
    MAX_SERIES_LENGTH = 24 * 30

    def load(self, *, device="cpu", weights_dir=None, cache_dir=None, download=False):
        self._model, self._device = object(), "cpu"

    def _load(self, path, device):  # pragma: no cover - load is overridden
        raise AssertionError

    def _embed_batch(self, series, observed):
        mean = np.nanmean(series, axis=2)
        spread = np.nanstd(series, axis=2)
        share = observed.mean(axis=2)
        return np.stack([mean, spread, share], axis=2).reshape(series.shape[0], -1).astype(np.float32)


class FittedFakeEmbedder(FakeEmbedder):
    """The fake with a fitted input step: each slot z-scored with the statistics handed over, then summarised.

    Every statistics object it is given is appended to :data:`SEEN` (the instrument the leakage tests read), and a
    window is refused before any statistics arrive, as PAT refuses.
    """

    key = "fake_fitted"
    FITTED_INPUT = "per_position_zscore"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._statistics = None

    def use_statistics(self, statistics):
        from riseup.models.foundation import standardise

        if not isinstance(statistics, standardise.PositionStatistics):
            raise base.EmbedderError("statistics must be standardise.PositionStatistics")
        if statistics.mean.shape != (self.n_channels, self.series_length):
            raise base.EmbedderError(f"statistics of shape {statistics.mean.shape}")
        self._statistics = statistics
        SEEN.append(statistics)

    def _embed_batch(self, series, observed):
        if self._statistics is None:
            raise base.EmbedderError("no statistics were given")
        z = (series - self._statistics.mean[None]) / self._statistics.scale[None]
        return super()._embed_batch(np.where(observed, z, np.nan), observed)


#: Every ``PositionStatistics`` a ``FittedFakeEmbedder`` was given, in order (cleared by :func:`register_fitted`).
SEEN: list = []
FITTED_KEY = FittedFakeEmbedder.key


ENTRY = registry.Entry(
    key=KEY,
    builder="tests.models.foundation._fake:FakeEmbedder",
    summary="A test embedder.",
    spec=registry.ModelSpec(objectives=(), integration="loaded", licence="MIT",
                            input_kind="array", level="unit"),
    requires=(),
    params=("pooling",),
)
WEIGHTS = catalogue.Weights(repo_id="test/fake", revision="0" * 40, licence="MIT",
                            code_licence="MIT", size_bytes=0)
CARD = catalogue.Card(name="Fake", maker="The tests", reference="None: a test embedder.",
                      url="https://example.org/fake", parameters=1, trained_on="Nothing.",
                      trained_to="tell_apart", checked="2026-11-09")


def register(monkeypatch) -> None:
    """Add the fake to the catalogue for one test."""
    monkeypatch.setitem(catalogue.EMBEDDERS._entries, KEY, ENTRY)
    monkeypatch.setitem(catalogue.WEIGHTS, KEY, WEIGHTS)
    monkeypatch.setitem(catalogue.CARDS, KEY, CARD)


FITTED_ENTRY = registry.Entry(
    key=FITTED_KEY,
    builder="tests.models.foundation._fake:FittedFakeEmbedder",
    summary="A test embedder with a fitted input step.",
    spec=registry.ModelSpec(objectives=(), integration="loaded", licence="MIT",
                            input_kind="array", level="unit"),
    requires=(),
    params=("pooling",),
)


def register_fitted(monkeypatch) -> None:
    """Add the fitted fake to the catalogue for one test, its record of statistics emptied."""
    monkeypatch.setitem(catalogue.EMBEDDERS._entries, FITTED_KEY, FITTED_ENTRY)
    monkeypatch.setitem(catalogue.WEIGHTS, FITTED_KEY, WEIGHTS)
    monkeypatch.setitem(catalogue.CARDS, FITTED_KEY, CARD)
    SEEN.clear()


def arrays(n: int, *, days: int = 7, channels: int = 2, seed: int = 0):
    """Synthetic ``(n, days, 24, channels)`` values and a fully observed mask."""
    rng = np.random.default_rng(seed)
    values = rng.gamma(2.0, 50.0, size=(n, days, 24, channels)).astype(np.float32)
    return values, np.ones(values.shape, dtype=bool)
