"""PAT, the Pretrained Actigraphy Transformer: the port, its converter and the embedder's rules.

Every test but the last runs on a **randomly initialised** encoder of the real
architecture, so it needs torch and nothing downloaded: shapes, the pooling,
the minute-only grid, the one-week limit, the reading it declares, the
statistics its input is standardised with (and that the result is the
published pipeline: ``StandardScaler``, the encoder, global average pooling),
patches with a missing minute left out, the H5 converter's mapping and
refusals, and that importing the embedder loads no torch.

The tests marked ``weights`` run the authors' weights. Two compare them with
TensorFlow's outputs of the authors' own Keras code: the port on the converted
files of both weight sets, and each registered embedder (``pat_small``,
``pat_medium``, ``pat_large``, the 29k set) on its pinned checkpoint, whose
SHA-256 is checked first. They need a directory named by
``RISEUP_PAT_CHECK_DIR`` holding ``converted/<set>/<size>/``
(``scripts/foundation/convert_pat_weights.py``'s output, sets ``29k`` and
``21k``) and ``refs/`` (inputs, TensorFlow's token outputs and its positional
table), and skip without it; the registered checkpoints are read from the local
Hugging Face cache and skip where they are not there. The last runs the
embeddings cache end to end on the registered small checkpoint. Nothing
downloads.
"""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest

from riseup.models.foundation import base, catalogue, pat, weights

torch = pytest.importorskip("torch")

from riseup.models.foundation import pat_network  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[3]
SCRIPT = REPO / "scripts" / "foundation" / "convert_pat_weights.py"
CLASSES = {"small": pat.PatSmallEmbedder, "medium": pat.PatMediumEmbedder, "large": pat.PatLargeEmbedder}


def _network(size: str, seed: int = 0) -> pat_network.PatEncoder:
    torch.manual_seed(seed)
    return pat_network.PatEncoder(**pat.SIZES[size].config()).eval()


def _minutes(n: int, *, days: int = 1, channels: int = 2, seed: int = 0):
    """``(n, days, 1440, channels)`` activity-like minutes: a daily rhythm, bursts, still nights."""
    rng = np.random.default_rng(seed)
    minute = np.arange(days * 1440)
    awake = np.clip(np.sin(2 * np.pi * (minute - 360) / 1440), 0, None)
    values = rng.gamma(1.5, 8.0, size=(n, channels, minute.size)) * (0.1 + awake)
    values[rng.random(values.shape) < 0.3] = 0.0
    values = values.reshape(n, channels, days, 1440).transpose(0, 2, 3, 1).astype(np.float32)
    return values, np.ones(values.shape, dtype=bool)


def _fitted(embedder: pat.PatEmbedder, values: np.ndarray, mask: np.ndarray) -> pat.PositionStatistics:
    """Per-position mean and standard deviation over these windows' observed values, as ``StandardScaler`` fits."""
    series = embedder.to_series(values, mask)[0].astype(np.float64)  # NaN where unobserved
    return pat.PositionStatistics(mean=np.nan_to_num(np.nanmean(series, axis=0)),
                                  sd=np.nan_to_num(np.nanstd(series, axis=0)))


def _embedder(size: str = "small", *, statistics_from=None, **overrides) -> pat.PatEmbedder:
    """An embedder of the real architecture with random weights, as if loaded on the CPU, with statistics."""
    kwargs = dict(n_channels=2, epochs_per_day=1440, window_len=1, pooling="mean")
    kwargs.update(overrides)
    embedder = CLASSES[size](**kwargs)
    embedder._model, embedder._device = _network(size), "cpu"
    values, mask = statistics_from or _minutes(40, days=embedder.window_len, channels=embedder.n_channels, seed=99)
    embedder.use_statistics(_fitted(embedder, values, mask))
    return embedder


# --- importing, and what the embedder accepts ---------------------------------------------------


def test_importing_the_embedder_loads_no_torch():
    """The network module imports torch; the embedder module must not, so listing and planning stay free."""
    code = ("import sys; from riseup.models.foundation import pat; "
            "assert pat.PatLargeEmbedder.MAX_SERIES_LENGTH == 10080; "
            "bad = [m for m in ('torch', 'riseup.models.foundation.pat_network', 'h5py', 'safetensors') "
            "if m in sys.modules]; assert not bad, bad")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_it_declares_how_it_reads_a_window():
    """One channel at a time; told about gaps (whole patches left out), so no gap_fill; does not rescale."""
    for cls in CLASSES.values():
        assert (cls.CHANNELS_TOGETHER, cls.TAKES_MASK, cls.RESCALES_INPUT) == (False, True, False)
        assert set(base.DECLARED_READING) | set(base.DECLARED_INPUT) <= set(vars(pat.PatEmbedder))
        assert (cls.FITTED_INPUT, cls.READS, cls.EPOCHS_PER_DAY) == ("per_position_zscore", ("enmo", "mad", "steps"),
                                                                     1440)
        keywords = {name for name, p in inspect.signature(cls).parameters.items() if p.kind is p.KEYWORD_ONLY}
        assert keywords == set(catalogue.INPUT_SHAPE_KWARGS) | {"pooling"}


@pytest.mark.parametrize("size", sorted(CLASSES))
def test_embed_gives_96_numbers_per_channel_for_every_size(size):
    values, mask = _minutes(3)
    out = _embedder(size).embed(values, mask, batch_size=2)
    assert out.shape == (3, 2 * 96) and out.dtype == np.float32 and np.isfinite(out).all()


def test_the_published_sizes_are_the_papers():
    """README FAQ and Supplementary Table 1; parameter counts as Keras reports them."""
    assert {name: (s.patch_size, s.num_heads, s.num_layers, s.ff_dim, s.embed_dim)
            for name, s in pat.SIZES.items()} == {
        "small": (18, 6, 1, 256, 96), "medium": (18, 12, 2, 256, 96), "large": (9, 12, 4, 256, 96)}
    counts = {name: sum(p.numel() for p in _network(name).parameters()) for name in pat.SIZES}
    assert counts == {"small": 274_720, "medium": 993_440, "large": 1_984_192}


def test_a_grid_other_than_one_value_per_minute_is_refused():
    """``EPOCHS_PER_DAY`` declared (1,440), refused in ``base.resolution_problem``'s one wording."""
    assert pat.PatEmbedder.EPOCHS_PER_DAY == pat.EPOCHS_PER_DAY == 1440
    with pytest.raises(base.EmbedderError) as refused:
        pat.PatSmallEmbedder(n_channels=1, epochs_per_day=24, window_len=7, pooling="mean")
    assert str(refused.value) == base.resolution_problem("pat_small", 1440, epochs_per_day=24)


def test_a_window_longer_than_a_week_is_refused_never_truncated():
    pat.PatSmallEmbedder(n_channels=1, epochs_per_day=1440, window_len=7, pooling="mean")
    with pytest.raises(base.EmbedderError, match="never truncate"):
        pat.PatSmallEmbedder(n_channels=1, epochs_per_day=1440, window_len=8, pooling="mean")


def test_pooling_has_no_default_and_there_is_no_gap_fill_setting():
    with pytest.raises(TypeError):
        pat.PatSmallEmbedder(n_channels=1, epochs_per_day=1440, window_len=1)
    with pytest.raises(base.EmbedderError, match="pooling"):
        pat.PatSmallEmbedder(n_channels=1, epochs_per_day=1440, window_len=1, pooling="cls")
    with pytest.raises(TypeError):
        pat.PatSmallEmbedder(n_channels=1, epochs_per_day=1440, window_len=1, pooling="mean", gap_fill="linear")


# --- the statistics ------------------------------------------------------------------------------


def test_embed_is_refused_until_statistics_are_given():
    embedder = pat.PatSmallEmbedder(n_channels=2, epochs_per_day=1440, window_len=1, pooling="mean")
    embedder._model, embedder._device = _network("small"), "cpu"
    values, mask = _minutes(1)
    with pytest.raises(base.EmbedderError, match="use_statistics"):
        embedder.embed(values, mask, batch_size=1)


def test_statistics_of_another_shape_or_with_bad_values_are_refused():
    embedder = pat.PatSmallEmbedder(n_channels=2, epochs_per_day=1440, window_len=1, pooling="mean")
    with pytest.raises(base.EmbedderError, match=r"\(2, 1440\)"):
        embedder.use_statistics(pat.PositionStatistics(mean=np.zeros((1, 1440)), sd=np.ones((1, 1440))))
    with pytest.raises(base.EmbedderError, match="PositionStatistics"):
        embedder.use_statistics((np.zeros((2, 1440)), np.ones((2, 1440))))
    with pytest.raises(base.EmbedderError, match="finite"):
        pat.PositionStatistics(mean=np.full((2, 1440), np.nan), sd=np.ones((2, 1440)))
    with pytest.raises(base.EmbedderError, match="negative"):
        pat.PositionStatistics(mean=np.zeros((2, 1440)), sd=-np.ones((2, 1440)))
    with pytest.raises(base.EmbedderError, match="one shape"):
        pat.PositionStatistics(mean=np.zeros((2, 1440)), sd=np.ones((2, 1439)))


def test_the_statistics_are_read_only_and_their_digest_names_their_values():
    stats = pat.PositionStatistics(mean=np.zeros((1, 1440)), sd=np.ones((1, 1440)))
    with pytest.raises(ValueError):
        stats.mean[0, 0] = 1.0
    other = pat.PositionStatistics(mean=np.zeros((1, 1440)), sd=np.full((1, 1440), 2.0))
    again = pat.PositionStatistics(mean=np.zeros((1, 1440)), sd=np.ones((1, 1440)))
    assert stats.digest() == again.digest() != other.digest() and len(stats.digest()) == 64


def test_the_vector_is_the_published_pipeline_standard_scaler_then_the_encoder_then_the_mean():
    """``StandardScaler`` fitted on people's windows, minute by minute; the encoder; global average pooling."""
    from sklearn.preprocessing import StandardScaler

    train, train_mask = _minutes(30, channels=1, seed=5)
    test, test_mask = _minutes(3, channels=1, seed=6)
    train[:, 0, 0:120, 0] = 0.0  # two hours nobody moved: StandardScaler's zero spread counts as one
    scaler = StandardScaler().fit(train.reshape(30, 1440))
    embedder = _embedder("medium", n_channels=1, statistics_from=(train, train_mask))
    np.testing.assert_allclose(embedder.statistics.scale[0], scaler.scale_, rtol=1e-6)
    with torch.inference_mode():
        tokens = embedder._model(torch.from_numpy(scaler.transform(test.reshape(3, 1440)).astype(np.float32)))
    np.testing.assert_allclose(embedder.embed(test, test_mask, batch_size=3), tokens.mean(1).numpy(),
                               rtol=0, atol=1e-5)


def test_the_level_as_given_changes_the_vector():
    """``RESCALES_INPUT`` is False: the same statistics on shifted values give other numbers."""
    embedder = _embedder("small")
    values, mask = _minutes(1)
    assert not np.allclose(embedder.embed(values, mask, batch_size=1),
                           embedder.embed(values + 5.0, mask, batch_size=1), atol=1e-4)


def test_the_batch_size_changes_no_value():
    embedder = _embedder("large")
    values, mask = _minutes(5, seed=3)
    mask[1, 0, 100:400, 0] = False
    np.testing.assert_allclose(embedder.embed(values, mask, batch_size=1),
                               embedder.embed(values, mask, batch_size=5), rtol=0, atol=1e-5)


# --- gaps -------------------------------------------------------------------------------------


def test_what_lies_under_the_mask_changes_nothing():
    embedder = _embedder("small")
    values, mask = _minutes(2)
    mask[:, 0, 600:700, 1] = False
    other = values.copy()
    other[~mask] = 9999.0
    np.testing.assert_array_equal(embedder.embed(values, mask, batch_size=2),
                                  embedder.embed(other, mask, batch_size=2))


def test_a_gap_is_not_a_run_of_zeros():
    embedder = _embedder("small")
    values, mask = _minutes(1)
    values[:, 0, 600:700, :] = 0.0
    gapped = mask.copy()
    gapped[:, 0, 600:700, :] = False
    assert not np.allclose(embedder.embed(values, gapped, batch_size=1),
                           embedder.embed(values, mask, batch_size=1), atol=1e-4)


def test_a_patch_with_a_missing_minute_is_left_out_the_others_read_at_their_own_positions():
    """The whole patches alone, with their positions, through the blocks: the pre-training encoder's input."""
    embedder = _embedder("large", n_channels=1)
    values, mask = _minutes(1, channels=1)
    mask[0, 0, 300:450, 0] = False
    series, observed = embedder.to_series(values, mask)
    stats = embedder.statistics
    z = np.where(observed, (series - stats.mean[None]) / stats.scale[None], 0.0).reshape(1440)
    kept = np.flatnonzero(pat.whole_patches(observed, 9).reshape(-1))
    network = embedder._model
    with torch.inference_mode():
        patches = torch.from_numpy(z.astype(np.float32)).reshape(1, 160, 9)
        tokens = network.patch_embedding(patches)[:, kept] + pat_network.positional_embeddings(160, 96)[kept]
        for block in network.blocks:
            tokens = block(tokens)
    np.testing.assert_allclose(embedder.embed(values, mask, batch_size=1), tokens.mean(1).numpy(),
                               rtol=0, atol=1e-5)
    assert kept.size == 160 - 17  # minutes 300-449 touch patches 33 to 49


def test_a_channel_with_no_whole_patch_gives_a_nan_row():
    embedder = _embedder("large")
    values, mask = _minutes(2)
    mask[0, 0, ::9, 1] = False  # one minute in nine missing: no 9-minute patch is whole
    out = embedder.embed(values, mask, batch_size=2)
    assert np.isnan(out[0]).all() and np.isfinite(out[1]).all()


# --- the converter ----------------------------------------------------------------------------


def _write_keras_file(path: pathlib.Path, network: pat_network.PatEncoder, *, extra_layer: bool = False) -> None:
    """A file laid out as Keras 2's ``save_weights`` writes the published encoders."""
    import h5py

    state = {k: v.detach().numpy() for k, v in network.state_dict().items()}
    n_layers = len(network.blocks)
    names = ["inputs", "reshape", "dense", "tf.__operators__.add_6"]
    names += [f"encoder_layer_{i}_transformer" for i in range(1, n_layers + 1)]
    names += ["dense_128"] if extra_layer else []
    with h5py.File(path, "w") as handle:
        handle.attrs["layer_names"] = np.array([n.encode() for n in names])
        handle.attrs["keras_version"] = b"2.15.0"
        for name in ("inputs", "reshape", "tf.__operators__.add_6"):
            handle.create_group(name).attrs["weight_names"] = np.array([], dtype="S1")

        def layer(name: str, weights: dict[str, np.ndarray]) -> None:
            group = handle.create_group(name)
            group.attrs["weight_names"] = np.array([k.encode() for k in weights])
            for key, value in weights.items():
                group.create_dataset(key, data=value)

        layer("dense", {"dense/kernel:0": state["patch_embedding.weight"].T,
                        "dense/bias:0": state["patch_embedding.bias"]})
        for i in range(n_layers):
            p, s = f"encoder_layer_{i + 1}_", f"blocks.{i}."
            weights = {f"{p}attention/{part}/{kind}:0": state[f"{s}attention.{field}_{kind}"]
                       for part, field in (("query", "query"), ("key", "key"), ("value", "value"),
                                           ("attention_output", "output"))
                       for kind in ("kernel", "bias")}
            for norm in ("norm1", "norm2"):
                weights[f"{p}{norm}/gamma:0"] = state[f"{s}{norm}.weight"]
                weights[f"{p}{norm}/beta:0"] = state[f"{s}{norm}.bias"]
            for ff in ("ff1", "ff2"):
                weights[f"{p}{ff}/kernel:0"] = state[f"{s}{ff}.weight"].T
                weights[f"{p}{ff}/bias:0"] = state[f"{s}{ff}.bias"]
            layer(f"encoder_layer_{i + 1}_transformer", weights)
        if extra_layer:
            layer("dense_128", {"dense_128/kernel:0": np.zeros((96, 128), np.float32)})


@pytest.mark.parametrize("size", sorted(pat.SIZES))
def test_a_keras_file_converts_to_the_same_network(tmp_path, size):
    source = _network(size, seed=1)
    _write_keras_file(tmp_path / "w.h5", source)
    state, config = pat.keras_state_dict(tmp_path / "w.h5")
    assert config["size"] == size and config["keras_version"] == "2.15.0"
    rebuilt = pat_network.PatEncoder(**pat.SIZES[size].config())
    rebuilt.load_state_dict({k: torch.from_numpy(v) for k, v in state.items()}, strict=True)
    x = torch.randn(2, 1440)
    with torch.inference_mode():
        torch.testing.assert_close(rebuilt.eval()(x), source(x), rtol=0, atol=0)


def test_a_keras_file_that_is_not_a_pat_encoder_is_refused(tmp_path):
    _write_keras_file(tmp_path / "head.h5", _network("small"), extra_layer=True)
    with pytest.raises(pat.ConversionError, match="not a PAT encoder"):
        pat.keras_state_dict(tmp_path / "head.h5")


def _script():
    spec = importlib.util.spec_from_file_location("convert_pat_weights", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_script_writes_a_checkpoint_the_embedder_loads_and_refuses_to_overwrite_it(tmp_path):
    script = _script()
    assert script.OVERWRITE is False
    source = _network("medium", seed=2)
    _write_keras_file(tmp_path / "PAT-M.h5", source)
    out = tmp_path / "checkpoint"
    script.main([str(tmp_path / "PAT-M.h5"), str(out)])
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert config["size"] == "medium" and config["licence"] == "CC-BY-4.0" and len(config["source_sha256"]) == 64
    embedder = pat.PatMediumEmbedder(n_channels=1, epochs_per_day=1440, window_len=1, pooling="mean")
    loaded = embedder._load(out, "cpu")
    x = torch.randn(1, 1440)
    with torch.inference_mode():
        torch.testing.assert_close(loaded(x), source(x), rtol=0, atol=0)
    with pytest.raises(SystemExit, match="REFUSING TO OVERWRITE"):
        script.main([str(tmp_path / "PAT-M.h5"), str(out)])
    script.main([str(tmp_path / "PAT-M.h5"), str(out), "--overwrite"])


def test_the_embedder_refuses_a_checkpoint_of_another_size(tmp_path):
    script = _script()
    _write_keras_file(tmp_path / "PAT-S.h5", _network("small"))
    script.main([str(tmp_path / "PAT-S.h5"), str(tmp_path / "small")])
    embedder = pat.PatLargeEmbedder(n_channels=1, epochs_per_day=1440, window_len=1, pooling="mean")
    with pytest.raises(RuntimeError, match="architecture"):
        embedder._load(tmp_path / "small", "cpu")


# --- against TensorFlow, on the published weights ---------------------------------------------

CHECK_DIR = os.environ.get("RISEUP_PAT_CHECK_DIR")


@pytest.mark.weights
@pytest.mark.parametrize("weight_set", ("29k", "21k"))
@pytest.mark.parametrize("size", sorted(pat.SIZES))
def test_the_port_matches_tensorflow_on_the_published_weights(monkeypatch, weight_set, size):
    """Tokens and pooled vectors against TensorFlow 2.15 running the authors' Keras code.

    As shipped, the positional table is the exact sinusoid; TensorFlow's is
    float32, up to ~1e-4 away at a week's farthest patches, so tokens agree to
    1e-4 of their scale and the pooled vector to 1e-5. With TensorFlow's own
    table the network agrees to float32 rounding, 5e-5 per token. The patch
    subset (``keep``) is checked against the pre-training notebook's route.
    """
    if CHECK_DIR is None:
        pytest.skip("RISEUP_PAT_CHECK_DIR is not set: no converted weights or TensorFlow references")
    checkpoint = pathlib.Path(CHECK_DIR) / "converted" / weight_set / size
    refs = pathlib.Path(CHECK_DIR) / "refs"
    if not (checkpoint / "model.safetensors").is_file() or not (refs / "tf_pos_1120.npy").is_file():
        pytest.skip(f"no converted {weight_set} {size} checkpoint or no references under {CHECK_DIR}")
    embedder = CLASSES[size](n_channels=1, epochs_per_day=1440, window_len=1, pooling="mean")
    network = embedder._load(checkpoint, "cpu")
    lengths = [n for n in (1440, 4320, 4338, 10080) if (refs / f"tokens_{weight_set}_{size}_L{n}.npy").is_file()]
    assert 10080 in lengths

    def run(x, keep=None):
        with torch.inference_mode():
            return network(torch.from_numpy(x), keep).numpy()

    for length in lengths:
        x = np.load(refs / f"inputs_L{length}.npy")
        reference = np.load(refs / f"tokens_{weight_set}_{size}_L{length}.npy")
        got = run(x)
        assert np.abs(got - reference).max() <= 1e-4 * np.abs(reference).max()
        np.testing.assert_allclose(got.mean(1), reference.mean(1), rtol=0, atol=1e-5)

    keep_index = np.load(refs / f"keep_{weight_set}_{size}.npy")
    x = np.load(refs / "inputs_L10080.npy")
    keep = torch.zeros((x.shape[0], 10080 // pat.SIZES[size].patch_size), dtype=torch.bool)
    keep[:, keep_index] = True
    subset = np.load(refs / f"subset_tokens_{weight_set}_{size}.npy")
    assert np.abs(run(x, keep)[:, keep_index] - subset).max() <= 1e-4 * np.abs(subset).max()

    tf_table = torch.from_numpy(np.load(refs / "tf_pos_1120.npy"))
    monkeypatch.setattr(pat_network, "positional_embeddings", lambda n, d: tf_table[:n])
    for length in lengths:
        reference = np.load(refs / f"tokens_{weight_set}_{size}_L{length}.npy")
        np.testing.assert_allclose(run(np.load(refs / f"inputs_L{length}.npy")), reference, rtol=0, atol=5e-5)


#: The SHA-256 of each registered checkpoint's ``model.safetensors`` at its pinned commit, as converted and uploaded:
#: the bytes the Hub serves are the bytes checked against TensorFlow.
PINNED_SHA256 = {
    "pat_small": "1ce59f0f0572bc758d1349fbedda6b1ded6a6592c66e5c7eea60c6dc3f01a5bf",
    "pat_medium": "91b0346b56c22726b314746a793451975523ab41f8e9baa42165a90db14edb53",
    "pat_large": "aaf22d2704089553d50b7cc96bd023f38281c30f24713a89bd5a9c1a4afe09e8",
}


def _registered_checkpoint(key: str) -> pathlib.Path:
    """The registered key's pinned checkpoint, from the local cache only, skipping where it is not there."""
    if not weights.weights_available(key):
        pytest.skip(f"the {key} checkpoint is not in the local cache; nothing is downloaded")
    return weights.resolve(key)


@pytest.mark.weights
@pytest.mark.parametrize("size", sorted(pat.SIZES))
def test_each_registered_size_is_its_pinned_checkpoint_and_matches_tensorflow(size):
    """``pat_<size>`` through the catalogue: the pinned file's bytes and SHA-256, the encoder's size (the card's
    parameters), and the registered embedder's pooled vector against TensorFlow's on the authors' 29k weights, as the
    port's test compares it (the mean of the reference tokens), on the windows of whole days the references hold."""
    key = f"pat_{size}"
    assert set(PINNED_SHA256) == {k for k in catalogue.EMBEDDERS.keys() if k.startswith("pat_")}
    checkpoint = _registered_checkpoint(key)
    pinned = catalogue.weights_for(key)
    assert checkpoint.name == pinned.revision  # the snapshot of the pinned commit, never another
    data = (checkpoint / "model.safetensors").read_bytes()
    assert len(data) == pinned.size_bytes
    assert hashlib.sha256(data).hexdigest() == PINNED_SHA256[key]
    if CHECK_DIR is None:
        pytest.skip("RISEUP_PAT_CHECK_DIR is not set: no TensorFlow references")
    refs = pathlib.Path(CHECK_DIR) / "refs"
    lengths = [n for n in (1440, 4320, 10080) if (refs / f"tokens_29k_{size}_L{n}.npy").is_file()]
    if not lengths:
        pytest.skip(f"no 29k {size} references under {CHECK_DIR}")
    assert 10080 in lengths
    for length in lengths:
        x = np.load(refs / f"inputs_L{length}.npy")  # the encoder's input as TensorFlow was given it
        reference = np.load(refs / f"tokens_29k_{size}_L{length}.npy")
        days = length // pat.EPOCHS_PER_DAY
        embedder = catalogue.EMBEDDERS.build(key, n_channels=1, epochs_per_day=pat.EPOCHS_PER_DAY, window_len=days,
                                             pooling="mean")
        # Mean 0 and spread 1 at every minute: the standardisation leaves the references' inputs as they are.
        embedder.use_statistics(pat.PositionStatistics(mean=np.zeros((1, length)), sd=np.ones((1, length))))
        values = x.reshape(x.shape[0], days, pat.EPOCHS_PER_DAY, 1).astype(np.float32)
        got = embedder.embed(values, np.ones(values.shape, dtype=bool), batch_size=2, device="cpu")
        np.testing.assert_allclose(got, reference.mean(1), rtol=0, atol=1e-5)
        assert sum(p.numel() for p in embedder._model.parameters()) == catalogue.card_for(key).parameters


def test_a_file_without_keras_2s_listings_is_refused_as_a_conversion_error(tmp_path):
    """A Keras 3 file, or any HDF5 file without ``layer_names`` or a layer's ``weight_names``: a ConversionError, never
    a bare KeyError."""
    import h5py

    with h5py.File(tmp_path / "keras3.h5", "w") as handle:
        handle.create_group("layers")
    with pytest.raises(pat.ConversionError, match="not a Keras 2 weights file of a PAT encoder"):
        pat.keras_state_dict(tmp_path / "keras3.h5")
    with h5py.File(tmp_path / "listless.h5", "w") as handle:
        handle.attrs["layer_names"] = np.array([b"dense"])
        handle.create_group("dense")
    with pytest.raises(pat.ConversionError, match="weight_names"):
        pat.keras_state_dict(tmp_path / "listless.h5")


@pytest.mark.weights
def test_the_cache_fits_pats_statistics_on_its_people_and_pat_reads_with_them(tmp_path):
    """End to end on the registered small checkpoint (``pat_small``, from the local cache): a run planned with its fit
    people, the statistics fitted by the cache on them and handed over through ``use_statistics``; every window's
    vector is PAT's own on those statistics, and the run names the pinned weights."""
    from riseup.models.foundation import cache, standardise
    from riseup.models.io import runs

    _registered_checkpoint("pat_small")
    (tmp_path / "dataset_description.json").write_text(json.dumps({"Acronym": "patcheck"}), encoding="utf-8", newline="\n")
    import pandas as pd

    starts = pd.to_datetime(["2025-01-06", "2025-01-07", "2025-01-08"])
    units = pd.DataFrame({"participant_id": np.repeat(["a", "b", "c"], 3), "window_start": np.tile(starts, 3)})
    units["window_end"] = units["window_start"] + pd.Timedelta(days=1)

    def assemble(windows, root, *, channels, epoch_length_s, filesystem):
        seeds = pd.util.hash_pandas_object(windows, index=False).to_numpy() % 2**32
        values = np.stack([np.random.default_rng(int(s)).gamma(2.0, 40.0, size=(1, 1440, 1)) for s in seeds])
        mask = np.ones(values.shape, dtype=bool)
        # c's first patch missing: left out of attention and pooling, as PAT's pre-training left masked patches out
        mask[(windows["participant_id"] == "c").to_numpy(), :, :18, :] = False
        return values.astype(np.float32), mask

    with pytest.raises(base.EmbedderError, match=r"reads only \['enmo', 'mad', 'steps'\]"):
        cache.plan(tmp_path, units, embedder="pat_small", params={"pooling": "mean"}, channels=["hr_avg"],
                   epoch_length_s=60, transforms={"hr_avg": "raw"}, fit_ids=["a", "b"])
    planned = cache.plan(tmp_path, units, embedder="pat_small", params={"pooling": "mean"}, channels=["enmo"],
                         epoch_length_s=60, transforms={"enmo": "raw"}, fit_ids=["a", "b"])
    pinned = catalogue.weights_for("pat_small")
    assert planned.spec.source["weights"] == {"repo_id": pinned.repo_id, "revision": pinned.revision}
    manifest = cache.compute(planned, batch_size=4, assemble=assemble, progress=False)
    assert manifest["status"] == "complete" and manifest["n_embedded"] == 9
    statistics = standardise.from_frame(runs.read_standardisation(tmp_path, planned.run_id), ["enmo"], 1440)
    fit_rows = units.loc[units["participant_id"].isin(["a", "b"])].reset_index(drop=True)
    values, mask = assemble(fit_rows, tmp_path, channels=["enmo"], epoch_length_s=60, filesystem=None)
    series = values[:, 0, :, 0].astype(np.float64)
    per_person = series.reshape(2, 3, 1440)  # each person's three windows, each person counted once
    np.testing.assert_allclose(statistics.mean[0], per_person.mean(axis=1).mean(axis=0), rtol=1e-6)
    direct = pat.PatSmallEmbedder(n_channels=1, epochs_per_day=1440, window_len=1, pooling="mean")
    direct.use_statistics(statistics)
    all_values, all_mask = assemble(planned.grid, tmp_path, channels=["enmo"], epoch_length_s=60, filesystem=None)
    expected = direct.embed(all_values, all_mask, batch_size=4)
    np.testing.assert_allclose(cache.read(tmp_path, planned.run_id).filter(like="emb_").to_numpy(), expected,
                               rtol=0, atol=1e-6)
    # Fitted on c alone, the first patch's minutes were never observed: refused, never filled in.
    alone = cache.plan(tmp_path, units, embedder="pat_small", params={"pooling": "mean"}, channels=["enmo"],
                       epoch_length_s=60, transforms={"enmo": "raw"}, fit_ids=["c"])
    with pytest.raises(base.EmbedderError, match=r"none of the 1 people .* was observed, per channel: \{'enmo': 18\}"):
        cache.compute(alone, batch_size=4, assemble=assemble, progress=False)
