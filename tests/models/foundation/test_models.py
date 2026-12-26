"""The real embedders on synthetic arrays. Needs the ``riseup[foundation]`` extra and the weights.

🛑 Never downloads: a checkpoint not already in the local Hugging Face cache
skips its tests (``weights.weights_available``). Marked ``weights``, so
``-m 'not weights'`` leaves them out altogether. Fetch the checkpoints with
``riseup.models.foundation.weights.download(key)``.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from riseup.models.foundation import catalogue, weights

pytestmark = pytest.mark.weights

#: Settings per embedder for these tests (every one a required setting).
PARAMS = {
    "chronos2": {"pooling": "reg"},
    "chronos3_small": {"pooling": "reg"},
    "chronos3_tiny": {"pooling": "reg"},
    "moment_small": {"pooling": "mean"},
    "moment_base": {"pooling": "mean"},
    "moment_large": {"pooling": "mean"},
    "mantis_v2": {"pooling": "cls", "gap_fill": "linear"},
    "timesfm_2p5": {"pooling": "last", "gap_fill": "linear"},
}
#: The embedders the (slower) probe runs on: one per family.
PROBED = ("chronos2", "chronos3_tiny", "moment_small", "mantis_v2", "timesfm_2p5")
#: The Chronos family: poolings ``reg`` and ``mean`` over the patches holding an observed slot.
CHRONOS = ("chronos2", "chronos3_small", "chronos3_tiny")

_LOADED: dict = {}


def _skip_unless_runnable(key: str) -> None:
    for module in catalogue.EMBEDDERS.get(key).requires:
        if importlib.util.find_spec(module) is None:
            pytest.skip(f"{module} is not installed (riseup[foundation])")
    if not weights.weights_available(key):
        pytest.skip(f"the {key} checkpoint is not in the local cache; nothing is downloaded")


def _embedder(key: str, pooling: str | None = None):
    params = dict(PARAMS[key], **({"pooling": pooling} if pooling else {}))
    name = (key, tuple(sorted(params.items())))
    if name not in _LOADED:
        _skip_unless_runnable(key)
        import torch

        torch.set_num_threads(4)  # other work shares the CPU
        _LOADED[name] = catalogue.EMBEDDERS.build(
            key, n_channels=2, epochs_per_day=24, window_len=7, **params
        )
    return _LOADED[name]


def _windows(n: int, seed: int = 0):
    """Two correlated channels with a daily rhythm: (n, 7, 24, 2) values and a full mask."""
    rng = np.random.default_rng(seed)
    hours = np.arange(7 * 24)
    phase = rng.uniform(0, 2 * np.pi, size=(n, 1))
    rhythm = np.sin(2 * np.pi * hours / 24 + phase)
    steps = np.clip(300 * (rhythm + 1) + rng.normal(0, 40, size=(n, hours.size)), 0, None)
    hr = 65 + 12 * rhythm + rng.normal(0, 3, size=(n, hours.size))
    values = np.stack([steps, hr], axis=-1).reshape(n, 7, 24, 2).astype(np.float32)
    return values, np.ones(values.shape, dtype=bool)


def _bursts(n: int, seed: int = 1):
    """No daily rhythm: rare bursts of activity on a flat floor, heart rate following them."""
    rng = np.random.default_rng(seed)
    length = 7 * 24
    on = rng.random((n, length)) < 0.08
    steps = np.where(on, rng.uniform(800, 2000, size=(n, length)), rng.uniform(0, 20, size=(n, length)))
    hr = 60 + 0.02 * steps + rng.normal(0, 3, size=(n, length))
    values = np.stack([steps, hr], axis=-1).reshape(n, 7, 24, 2).astype(np.float32)
    return values, np.ones(values.shape, dtype=bool)


@pytest.mark.parametrize("key", sorted(PARAMS))
def test_embed_gives_one_finite_row_of_width_d_per_window(key):
    embedder = _embedder(key)
    values, mask = _windows(3)
    out = embedder.embed(values, mask, batch_size=2)
    assert out.shape == (3, embedder.d) and out.dtype == np.float32 and np.isfinite(out).all()


@pytest.mark.parametrize("key", sorted(PARAMS))
def test_the_same_input_gives_the_same_output(key):
    embedder = _embedder(key)
    values, mask = _windows(2)
    np.testing.assert_array_equal(embedder.embed(values, mask, batch_size=2),
                                  embedder.embed(values, mask, batch_size=2))


@pytest.mark.parametrize("key", sorted(PARAMS))
def test_the_batch_size_moves_values_by_float_rounding_only(key):
    embedder = _embedder(key)
    values, mask = _windows(4)
    np.testing.assert_allclose(embedder.embed(values, mask, batch_size=1),
                               embedder.embed(values, mask, batch_size=4), rtol=1e-3, atol=1e-4)


@pytest.mark.parametrize("key, pooling", [(key, None) for key in sorted(PARAMS)] + [(key, "mean") for key in CHRONOS])
def test_the_batch_size_moves_values_by_float_rounding_only_when_windows_have_gaps(key, pooling):
    """Each window its own gaps, one with a stretch where no channel is observed: a window's vector is its own.

    Chronos-2's and Chronos-3's group attention averages over the whole batch at a patch where no channel of a window
    is observed; neither pooling reads such a patch (``chronos3.py``), and this holds both.
    """
    embedder = _embedder(key, pooling)
    values, mask = _windows(4)
    mask[0, 1, :, :] = False  # a whole day of both channels missing
    mask[1, 4, 6:18, 1] = False  # twelve hours of heart rate missing
    mask[2, 0, :12, 0] = False  # the first twelve hours of steps missing
    np.testing.assert_allclose(embedder.embed(values, mask, batch_size=1),
                               embedder.embed(values, mask, batch_size=4), rtol=1e-3, atol=1e-4)


@pytest.mark.parametrize("key", sorted(PARAMS))
def test_what_lies_under_the_mask_changes_nothing(key):
    """A missing slot is missing: its stored value (zero, or anything) never reaches the vector."""
    embedder = _embedder(key)
    values, mask = _windows(2)
    mask[:, 3, 8:16, 1] = False  # eight hours of heart rate missing on day 4
    other = values.copy()
    other[~mask] = 9999.0
    np.testing.assert_array_equal(embedder.embed(values, mask, batch_size=2),
                                  embedder.embed(other, mask, batch_size=2))


@pytest.mark.parametrize("key", sorted(PARAMS))
def test_a_gap_is_not_a_run_of_zeros(key):
    embedder = _embedder(key)
    values, mask = _windows(1)
    values[:, 3, 8:16, :] = 0.0
    gapped = mask.copy()
    gapped[:, 3, 8:16, :] = False
    assert not np.allclose(embedder.embed(values, gapped, batch_size=1),
                           embedder.embed(values, mask, batch_size=1), atol=1e-4)


@pytest.mark.parametrize("key", sorted(PARAMS))
def test_a_wholly_unobserved_channel_gives_a_nan_row(key):
    embedder = _embedder(key)
    values, mask = _windows(2)
    mask[0, :, :, 1] = False
    out = embedder.embed(values, mask, batch_size=2)
    assert np.isnan(out[0]).all() and np.isfinite(out[1]).all()


@pytest.mark.parametrize("key", CHRONOS)
def test_chronos_poolings_differ_and_mean_ignores_unobserved_patches(key):
    reg, mean = _embedder(key, "reg"), _embedder(key, "mean")
    values, mask = _windows(1)
    assert not np.allclose(reg.embed(values, mask, batch_size=1), mean.embed(values, mask, batch_size=1))
    mask[:, 0, :, :] = False  # the first day missing: the first patch holds nothing observed
    assert np.isfinite(mean.embed(values, mask, batch_size=1)).all()


def test_moment_refuses_a_window_with_no_fully_observed_patch():
    """MOMENT's own rule: a patch with one missing slot is not observed."""
    embedder = _embedder("moment_small")
    values, mask = _windows(1)
    mask[:, :, ::6, 0] = False  # one hour in six missing: no 8-hour patch is whole
    assert np.isnan(embedder.embed(values, mask, batch_size=1)).all()


def _minute_day(n: int, seed: int = 2):
    """One day at one minute: (n, 1, 1440, 2) values with a daily rhythm, an hour of heart rate missing."""
    rng = np.random.default_rng(seed)
    minutes = np.arange(1440)
    rhythm = np.sin(2 * np.pi * minutes / 1440 + rng.uniform(0, 2 * np.pi, size=(n, 1)))
    steps = np.clip(10 * (rhythm + 1) + rng.normal(0, 2, size=(n, minutes.size)), 0, None)
    hr = 65 + 12 * rhythm + rng.normal(0, 3, size=(n, minutes.size))
    values = np.stack([steps, hr], axis=-1).reshape(n, 1, 1440, 2).astype(np.float32)
    mask = np.ones(values.shape, dtype=bool)
    mask[:, 0, 600:660, 1] = False
    return values, mask


@pytest.mark.parametrize("key", sorted(PARAMS))
def test_a_one_day_minute_window_is_read_whole_or_refused_never_truncated(key):
    """1,440 values per channel: Chronos-2, -3 and TimesFM read them, Mantis resamples them to 512, MOMENT refuses
    them."""
    from riseup.models.foundation import base

    found = base.embedder_class(key)
    if found.MAX_SERIES_LENGTH is not None and found.MAX_SERIES_LENGTH < 1440:
        with pytest.raises(base.EmbedderError, match=f"reads at most {found.MAX_SERIES_LENGTH} slots"):
            found(n_channels=2, epochs_per_day=1440, window_len=1, **PARAMS[key])
        return
    _skip_unless_runnable(key)
    embedder = catalogue.EMBEDDERS.build(key, n_channels=2, epochs_per_day=1440, window_len=1, **PARAMS[key])
    values, mask = _minute_day(2)
    out = embedder.embed(values, mask, batch_size=2)
    assert out.shape == (2, embedder.d) and out.dtype == np.float32 and np.isfinite(out).all()
    assert not np.allclose(out[0], out[1])


@pytest.mark.parametrize("key", ("chronos3_small", "chronos3_tiny"))
def test_chronos3_reads_a_week_at_one_value_a_minute_whole(key):
    """10,080 values per channel, past Chronos-2's 8,192: Chronos-3's context of 32,768 reads the week whole."""
    from riseup.models.foundation import base

    with pytest.raises(base.EmbedderError, match="reads at most 8192 slots"):
        base.embedder_class("chronos2")(n_channels=2, epochs_per_day=1440, window_len=7, pooling="reg")
    _skip_unless_runnable(key)
    embedder = catalogue.EMBEDDERS.build(key, n_channels=2, epochs_per_day=1440, window_len=7, **PARAMS[key])
    days = [_minute_day(2, seed=10 + day) for day in range(7)]
    values = np.concatenate([v for v, _ in days], axis=1)
    mask = np.concatenate([m for _, m in days], axis=1)
    out = embedder.embed(values, mask, batch_size=2)
    assert out.shape == (2, embedder.d) and np.isfinite(out).all() and not np.allclose(out[0], out[1])


@pytest.mark.parametrize("key", PROBED)
def test_a_logistic_probe_separates_two_signal_families(key):
    """A daily rhythm against rhythmless bursts: the embeddings must carry the difference."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    embedder = _embedder(key)
    rhythmic, bursty = _windows(40, seed=3), _bursts(40, seed=4)
    values = np.concatenate([rhythmic[0], bursty[0]])
    mask = np.concatenate([rhythmic[1], bursty[1]])
    labels = np.repeat([0, 1], 40)
    x = embedder.embed(values, mask, batch_size=16)
    probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1))
    accuracy = cross_val_score(probe, x, labels, cv=5).mean()
    assert accuracy >= 0.9, accuracy


@pytest.mark.parametrize("key", PROBED)
def test_mps_agrees_with_the_cpu(key):
    import torch

    if not torch.backends.mps.is_available():
        pytest.skip("no MPS device")
    from riseup.models.foundation import base

    if base.embedder_class(key).MPS_PROBLEM is not None:  # its own code cannot run there: auto takes the CPU
        _skip_unless_runnable(key)
        values, mask = _windows(1)
        auto = catalogue.EMBEDDERS.build(key, n_channels=2, epochs_per_day=24, window_len=7, **PARAMS[key])
        assert np.isfinite(auto.embed(values, mask, batch_size=1, device="auto")).all() and auto.device == "cpu"
        named = catalogue.EMBEDDERS.build(key, n_channels=2, epochs_per_day=24, window_len=7, **PARAMS[key])
        with pytest.raises(base.EmbedderError, match="cannot run on Apple's MPS"):
            named.embed(values, mask, batch_size=1, device="mps")
        return
    cpu = _embedder(key)
    values, mask = _windows(2)
    expected = cpu.embed(values, mask, batch_size=2, device="cpu")
    on_mps = catalogue.EMBEDDERS.build(key, n_channels=2, epochs_per_day=24, window_len=7, **PARAMS[key])
    got = on_mps.embed(values, mask, batch_size=2, device="mps")
    assert on_mps.device == "mps"
    np.testing.assert_allclose(got, expected, rtol=1e-2, atol=1e-3)
