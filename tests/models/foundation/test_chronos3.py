"""Chronos-3's own rules, on the real checkpoint: the text path never reached, float32, the level and spread read.

🛑 Never downloads: a checkpoint not already in the local Hugging Face cache skips its tests
(``weights.weights_available``). Marked ``weights``. What every embedder shares (shape, determinism, the batch, the
mask) is in ``test_models.py``.
"""

from __future__ import annotations

import importlib.util
import socket
import sys

import numpy as np
import pytest

from riseup.models.foundation import base, catalogue, weights

pytestmark = pytest.mark.weights

KEY = "chronos3_tiny"


def _skip_unless_runnable(key: str) -> None:
    for module in catalogue.EMBEDDERS.get(key).requires:
        if importlib.util.find_spec(module) is None:
            pytest.skip(f"{module} is not installed (riseup[foundation])")
    if not weights.weights_available(key):
        pytest.skip(f"the {key} checkpoint is not in the local cache; nothing is downloaded")


def _windows(n: int, seed: int = 0):
    """Steps and heart rate with a daily rhythm, (n, 7, 24, 2), six hours of heart rate missing in the first."""
    rng = np.random.default_rng(seed)
    hours = np.arange(7 * 24)
    rhythm = np.sin(2 * np.pi * hours / 24 + rng.uniform(0, 2 * np.pi, size=(n, 1)))
    steps = np.clip(300 * (rhythm + 1) + rng.normal(0, 40, size=(n, hours.size)), 0, None)
    hr = 65 + 12 * rhythm + rng.normal(0, 3, size=(n, hours.size))
    values = np.stack([steps, hr], axis=-1).reshape(n, 7, 24, 2).astype(np.float32)
    mask = np.ones(values.shape, dtype=bool)
    mask[0, 2, 6:12, 1] = False
    return values, mask


def test_an_embedding_runs_with_no_network_no_boto3_and_no_text_encoder(monkeypatch):
    """The text path (a language model on AWS Bedrock, then a text encoder fetched on first use) is never reached: the
    embedding runs with boto3 and botocore unimportable, every socket refused, and the text encoder's loaders
    raising; the loaded pipeline holds no text encoder."""
    _skip_unless_runnable(KEY)
    import transformers

    reached: list[str] = []  # recorded as well as refused, so a library catching the refusal cannot hide a call

    def refusing(name: str):
        def refuse(*args, **kwargs):
            reached.append(name)
            raise AssertionError(f"the text path was reached: {name}")
        return refuse

    monkeypatch.setitem(sys.modules, "boto3", None)
    monkeypatch.setitem(sys.modules, "botocore", None)
    monkeypatch.setattr(socket.socket, "connect", refusing("socket.connect"))
    monkeypatch.setattr(socket, "create_connection", refusing("socket.create_connection"))
    monkeypatch.setattr(transformers.AutoModel, "from_pretrained", refusing("AutoModel.from_pretrained"))
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", refusing("AutoTokenizer.from_pretrained"))
    embedder = catalogue.EMBEDDERS.build(KEY, n_channels=2, epochs_per_day=24, window_len=7, pooling="reg")
    values, mask = _windows(2)
    out = embedder.embed(values, mask, batch_size=2)
    assert reached == []
    assert np.isfinite(out).all()
    assert embedder._model.text_encoder is None


@pytest.mark.parametrize("key", ("chronos3_small", "chronos3_tiny"))
def test_the_checkpoint_stored_in_float16_loads_as_float32_value_for_value(key):
    """Every stored tensor is float16 and the loaded network holds each one's float32 upcast, exactly."""
    _skip_unless_runnable(key)
    import torch
    from safetensors import safe_open

    embedder = catalogue.EMBEDDERS.build(key, n_channels=2, epochs_per_day=24, window_len=7, pooling="reg")
    embedder.load()
    assert {p.dtype for p in embedder._model.model.parameters()} == {torch.float32}
    loaded = embedder._model.model.state_dict()
    with safe_open(str(weights.resolve(key) / "model.safetensors"), framework="pt") as stored:
        names = list(stored.keys())
        assert names
        for name in names:
            tensor = stored.get_tensor(name)
            assert tensor.dtype == torch.float16, name
            assert torch.equal(loaded[name], tensor.to(torch.float32)), name


def test_a_measure_s_units_change_chronos3_s_numbers_and_not_chronos2_s():
    """``RESCALES_INPUT``, held to the models: Chronos-2 standardises each series and reads nothing else of its level,
    so an affine change of a measure moves its vector by float rounding only; Chronos-3's frame token reads the level
    and spread as recorded, so the same change moves its vector."""
    _skip_unless_runnable("chronos2")
    _skip_unless_runnable(KEY)
    values, mask = _windows(2)
    rescaled = values.copy()
    rescaled[..., 1] = rescaled[..., 1] * 60.0 + 5.0  # heart rate in other units
    for key, moves in (("chronos2", False), (KEY, True)):
        assert base.facts(key)["rescales"] is not moves, key
        embedder = catalogue.EMBEDDERS.build(key, n_channels=2, epochs_per_day=24, window_len=7, pooling="reg")
        before, after = embedder.embed(values, mask, batch_size=2), embedder.embed(rescaled, mask, batch_size=2)
        assert (not np.allclose(before, after, rtol=1e-3, atol=1e-3)) is moves, key


def test_the_shared_class_is_not_a_model():
    """``Chronos3Embedder`` would inherit Chronos-2's key and width: only a size is built."""
    from riseup.models.foundation import chronos3

    with pytest.raises(TypeError, match="build one of them"):
        chronos3.Chronos3Embedder(n_channels=1, epochs_per_day=24, window_len=7, pooling="reg")


def test_the_library_still_cannot_run_chronos3_on_mps():
    """``MPS_PROBLEM`` holds only while the library fails on MPS: when a release of chronos-forecasting runs it there,
    this fails, and the class attribute goes, so Macs use their GPU again."""
    import torch

    if not torch.backends.mps.is_available():
        pytest.skip("no MPS device")
    _skip_unless_runnable(KEY)
    from chronos import Chronos3Pipeline

    pipeline = Chronos3Pipeline.from_pretrained(str(weights.resolve(KEY)), device_map="mps", dtype=torch.float32)
    pipeline.text_encoder = None
    values, _ = _windows(1)
    context = torch.from_numpy(values.reshape(1, -1, 2).transpose(0, 2, 1).copy())
    with pytest.raises(TypeError, match="float64"):
        pipeline.embed(context)

