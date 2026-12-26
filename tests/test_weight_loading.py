"""Model weights load on the calling thread in the test session (``tests/conftest.py``).

transformers loads safetensors weights in a pool of threads unless ``HF_DEACTIVATE_ASYNC_LOAD`` is set, and in a
long session that loading has deadlocked, hanging the whole run. The conftest sets it; these tests show it takes
effect: a load with it set never starts the pool, and the same load without it does, so the first test could fail.
"""

import os

import pytest


def _tiny_model(transformers, folder):
    """A one-layer BERT saved in ``folder``: the smallest model whose weights transformers loads from safetensors."""
    config = transformers.BertConfig(vocab_size=8, hidden_size=4, num_hidden_layers=1, num_attention_heads=1,
                                     intermediate_size=4, max_position_embeddings=8)
    transformers.BertModel(config).save_pretrained(folder)


def _refuse_pool(*args, **kwargs):
    raise AssertionError("the weights were loaded in a pool of threads")


def test_the_session_sets_the_variable():
    assert os.environ.get("HF_DEACTIVATE_ASYNC_LOAD") == "1"


def test_weights_load_on_the_calling_thread(tmp_path, monkeypatch):
    transformers = pytest.importorskip("transformers")
    loading = pytest.importorskip("transformers.core_model_loading")
    _tiny_model(transformers, tmp_path)
    monkeypatch.setattr(loading, "ThreadPoolExecutor", _refuse_pool)
    transformers.BertModel.from_pretrained(tmp_path)


def test_without_the_variable_a_pool_is_started(tmp_path, monkeypatch):
    transformers = pytest.importorskip("transformers")
    loading = pytest.importorskip("transformers.core_model_loading")
    _tiny_model(transformers, tmp_path)
    monkeypatch.delenv("HF_DEACTIVATE_ASYNC_LOAD")
    monkeypatch.setattr(loading, "ThreadPoolExecutor", _refuse_pool)
    with pytest.raises(AssertionError, match="pool of threads"):
        transformers.BertModel.from_pretrained(tmp_path)
