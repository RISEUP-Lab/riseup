"""The Embedder interface, on a weight-free embedder: shapes, flattening, the not-embeddable rule."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from riseup.models.foundation import base
from tests.models.foundation import _fake


def _embedder(**overrides):
    kwargs = dict(n_channels=2, epochs_per_day=24, window_len=7, pooling="summary")
    kwargs.update(overrides)
    return _fake.FakeEmbedder(**kwargs)


def test_embed_returns_one_float32_row_of_width_d_per_window():
    values, mask = _fake.arrays(5)
    out = _embedder().embed(values, mask, batch_size=2)
    assert out.shape == (5, 6) and out.dtype == np.float32
    assert np.isfinite(out).all()


def test_days_are_flattened_in_time_order_one_series_per_channel():
    embedder = _embedder(window_len=2, epochs_per_day=3)
    values = np.arange(2 * 3 * 2, dtype=np.float32).reshape(1, 2, 3, 2)
    series, observed = embedder.to_series(values, np.ones(values.shape, dtype=bool))
    assert series.shape == (1, 2, 6) and observed.all()
    np.testing.assert_array_equal(series[0, 0], values[0, :, :, 0].reshape(-1))
    np.testing.assert_array_equal(series[0, 1], values[0, :, :, 1].reshape(-1))


def test_an_unobserved_slot_becomes_nan_in_the_series():
    values, mask = _fake.arrays(1)
    mask[0, 0, 3, 1] = False
    series, observed = _embedder().to_series(values, mask)
    assert np.isnan(series[0, 1, 3]) and not observed[0, 1, 3]
    assert np.isfinite(np.delete(series[0, 1], 3)).all()


def test_a_window_with_a_wholly_unobserved_channel_gets_a_nan_row_not_a_vector():
    values, mask = _fake.arrays(3)
    mask[1, :, :, 0] = False
    out = _embedder().embed(values, mask, batch_size=8)
    assert np.isnan(out[1]).all()
    assert np.isfinite(out[[0, 2]]).all()


def test_a_masked_window_differs_from_the_same_window_zero_filled_as_observed():
    values, mask = _fake.arrays(1)
    gapped_mask = mask.copy()
    gapped_mask[0, 2:4] = False
    zeroed = values.copy()
    zeroed[0, 2:4] = 0.0
    embedder = _embedder()
    as_gap = embedder.embed(zeroed, gapped_mask, batch_size=1)
    as_zero = embedder.embed(zeroed, mask, batch_size=1)
    assert not np.allclose(as_gap, as_zero)


def test_what_lies_under_the_mask_changes_nothing():
    values, mask = _fake.arrays(2)
    mask[:, 1] = False
    other = values.copy()
    other[:, 1] = 12345.0
    embedder = _embedder()
    np.testing.assert_array_equal(embedder.embed(values, mask, batch_size=2),
                                  embedder.embed(other, mask, batch_size=2))


def test_the_batch_size_changes_no_value():
    values, mask = _fake.arrays(7)
    embedder = _embedder()
    np.testing.assert_allclose(embedder.embed(values, mask, batch_size=1),
                               embedder.embed(values, mask, batch_size=7), rtol=0, atol=1e-6)


def test_no_embeddable_window_loads_nothing_and_returns_nan():
    values, mask = _fake.arrays(2)
    mask[:] = False
    embedder = _embedder()
    out = embedder.embed(values, mask, batch_size=2)
    assert np.isnan(out).all() and embedder.device is None


@pytest.mark.parametrize(
    "values_shape, mask_change, match",
    [
        ((3, 7, 24, 3), None, "values must be"),
        ((3, 7, 24, 2), "dtype", "mask must be bool"),
        ((3, 7, 24, 2), "inf", "non-finite"),
    ],
)
def test_a_malformed_input_is_refused(values_shape, mask_change, match):
    values = np.ones(values_shape, dtype=np.float32)
    mask = np.ones(values_shape, dtype=bool)
    if mask_change == "dtype":
        mask = mask.astype(np.float32)
    if mask_change == "inf":
        values[0, 0, 0, 0] = np.inf
    with pytest.raises(base.EmbedderError, match=match):
        _embedder().embed(values, mask, batch_size=1)


def test_pooling_has_no_default_and_an_unknown_one_is_refused():
    with pytest.raises(TypeError):
        _fake.FakeEmbedder(n_channels=2, epochs_per_day=24, window_len=7)
    with pytest.raises(base.EmbedderError, match="pooling"):
        _embedder(pooling="max")


def test_a_window_longer_than_the_model_reads_is_refused_never_truncated():
    with pytest.raises(base.EmbedderError, match="never truncate"):
        _embedder(window_len=31)


def test_describe_names_the_weights_and_the_settings(monkeypatch):
    _fake.register(monkeypatch)
    described = _embedder().describe()
    assert described["model_id"] == "test/fake" and described["revision"] == "0" * 40
    assert described["d"] == 6 and described["pooling"] == "summary"
    assert _embedder().params() == {"pooling": "summary"}


# --- the class behind a catalogue key -----------------------------------


def test_embedder_class_is_the_catalogue_entrys_adapter_and_answers_to_its_key():
    from riseup.models.foundation import catalogue

    for key in catalogue.EMBEDDERS.keys():
        found = base.embedder_class(key)
        assert issubclass(found, base.Embedder) and found.key == key, key
        assert base.max_series_length(key) == found.MAX_SERIES_LENGTH, key


def test_embedder_class_imports_no_torch_and_no_model_package():
    """Planning, checking and describing an embedder need its class, never torch or the model's package."""
    import subprocess
    import sys

    code = (
        "import sys; from riseup.models.foundation import base, catalogue; "
        "found = [(base.embedder_class(k), base.facts(k)) for k in catalogue.EMBEDDERS.keys()]; assert found; "
        "bad = [m for m in ('torch', 'chronos', 'momentfm', 'mantis', 'transformers', 'huggingface_hub') "
        "if m in sys.modules]; assert not bad, bad"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_embedder_class_refuses_an_unknown_key_and_a_builder_that_is_not_an_embedder(monkeypatch):
    from riseup.models.foundation import catalogue

    with pytest.raises(KeyError, match="unknown embedder"):
        base.embedder_class("no_such_model")
    entry = dataclasses.replace(_fake.ENTRY, key="not_an_embedder",
                                builder="riseup.models.foundation.base:EmbedderError")
    monkeypatch.setitem(catalogue.EMBEDDERS._entries, entry.key, entry)
    with pytest.raises(TypeError, match="not an Embedder"):
        base.embedder_class("not_an_embedder")


def test_an_embedder_reads_its_series_as_given_unless_it_declares_a_resample():
    assert base.Embedder.RESAMPLES_TO is None
    assert _fake.FakeEmbedder.RESAMPLES_TO is None
    for name in [*base.DECLARED_READING, *base.DECLARED_INPUT]:
        assert not hasattr(base.Embedder, name), name  # declared by each adapter, no default


@pytest.mark.parametrize("name", ["CHANNELS_TOGETHER", "TAKES_MASK", "RESCALES_INPUT"])
@pytest.mark.parametrize("declared", [None, 1, "yes"])
def test_embedder_class_refuses_an_adapter_that_does_not_declare_its_reading(monkeypatch, name, declared):
    _fake.register(monkeypatch)
    if declared is None:
        monkeypatch.delattr(_fake.FakeEmbedder, name)
    else:
        monkeypatch.setattr(_fake.FakeEmbedder, name, declared)
    with pytest.raises(TypeError) as refused:
        base.embedder_class(_fake.KEY)
    assert str(refused.value) == f"{_fake.KEY}: FakeEmbedder must declare {name} ({base.DECLARED_READING[name]})"


@pytest.mark.parametrize("name, declared", [
    ("FITTED_INPUT", ...), ("FITTED_INPUT", "zscore"), ("FITTED_INPUT", 1),
    ("READS", ...), ("READS", ()), ("READS", "enmo"), ("READS", ("enmo", "enmo")), ("READS", ["enmo"]),
    ("EPOCHS_PER_DAY", ...), ("EPOCHS_PER_DAY", 0), ("EPOCHS_PER_DAY", 24.0), ("EPOCHS_PER_DAY", True),
])
def test_embedder_class_refuses_an_adapter_that_does_not_declare_its_input(monkeypatch, name, declared):
    """``FITTED_INPUT`` and ``READS`` have no default: undeclared, or a value outside their meaning, is
    refused naming what to declare; ``None`` is a declaration."""
    _fake.register(monkeypatch)
    if declared is ...:
        monkeypatch.delattr(_fake.FakeEmbedder, name)
    else:
        monkeypatch.setattr(_fake.FakeEmbedder, name, declared)
    with pytest.raises(TypeError) as refused:
        base.embedder_class(_fake.KEY)
    assert str(refused.value) == f"{_fake.KEY}: FakeEmbedder must declare {name} ({base.DECLARED_INPUT[name][1]})"
    monkeypatch.setattr(_fake.FakeEmbedder, name, None, raising=False)
    assert base.embedder_class(_fake.KEY) is _fake.FakeEmbedder


def test_an_embedder_with_no_fitted_step_refuses_statistics():
    model = _fake.FakeEmbedder(n_channels=1, epochs_per_day=24, window_len=1, pooling="summary")
    with pytest.raises(base.EmbedderError, match="needs no input statistics fitted on people"):
        model.use_statistics(object())


def test_every_embedder_refuses_a_window_too_long_for_it_in_the_one_wording():
    """MOMENT on a one-day minute window, Chronos-2 past 8,192: ``series_length_problem``'s words, verbatim."""
    from riseup.models.foundation import catalogue

    limited = [k for k in catalogue.EMBEDDERS.keys() if base.max_series_length(k) is not None]
    assert "moment_small" in limited and "mantis_v2" not in limited
    for key in limited:
        found = base.embedder_class(key)
        window_len = -(-(found.MAX_SERIES_LENGTH + 1) // 1440)
        params = {"gap_fill": "linear"} if "gap_fill" in catalogue.EMBEDDERS.get(key).params else {}
        with pytest.raises(base.EmbedderError) as refused:
            found(n_channels=1, epochs_per_day=1440, window_len=window_len, pooling=found.POOLINGS[0], **params)
        assert str(refused.value) == base.series_length_problem(
            key, found.MAX_SERIES_LENGTH, window_len=window_len, epochs_per_day=1440), key


def test_facts_follow_the_class_never_a_restatement(monkeypatch):
    _fake.register(monkeypatch)
    assert base.facts(_fake.KEY) == {"width": 3, "max_series_length": 24 * 30, "resamples_to": None,
                                     "gaps": "told", "channels": "one_at_a_time", "rescales": False,
                                     "fitted_input": None, "reads": None, "epochs_per_day": None}
    monkeypatch.setattr(_fake.FakeEmbedder, "CHANNELS_TOGETHER", True)
    monkeypatch.setattr(_fake.FakeEmbedder, "TAKES_MASK", False)
    monkeypatch.setattr(_fake.FakeEmbedder, "RESAMPLES_TO", 64)
    monkeypatch.setattr(_fake.FakeEmbedder, "RESCALES_INPUT", True)
    monkeypatch.setattr(_fake.FakeEmbedder, "FITTED_INPUT", "per_position_zscore")
    monkeypatch.setattr(_fake.FakeEmbedder, "READS", ("enmo", "steps"))
    monkeypatch.setattr(_fake.FakeEmbedder, "EPOCHS_PER_DAY", 1440)
    facts = base.facts(_fake.KEY)
    assert facts["epochs_per_day"] == 1440
    assert (facts["channels"], facts["gaps"], facts["resamples_to"], facts["rescales"], facts["fitted_input"],
            facts["reads"]) == ("together", "filled", 64, True, "per_position_zscore", ["enmo", "steps"])


def test_a_model_reading_one_resolution_refuses_another_in_the_one_wording(monkeypatch):
    """``EPOCHS_PER_DAY`` (PAT: 1,440): hourly windows refused at construction, so wherever an embedder is built
    (``cache.build_embedder``, an experiment's load), in ``base.resolution_problem``'s words."""
    from riseup.models.foundation import cache

    _fake.register(monkeypatch)
    monkeypatch.setattr(_fake.FakeEmbedder, "EPOCHS_PER_DAY", 1440)
    monkeypatch.setattr(_fake.FakeEmbedder, "MAX_SERIES_LENGTH", None)
    words = base.resolution_problem(_fake.KEY, 1440, epochs_per_day=24)
    assert words == ("fake_embedder reads 1,440 values a day, the resolution it was pre-trained on; these windows "
                     "have 24 a day. Build the canonical tables at that resolution (60-second epochs)")
    assert base.resolution_problem(_fake.KEY, None, epochs_per_day=24) is None
    with pytest.raises(base.EmbedderError) as refused:
        cache.build_embedder(_fake.KEY, {"pooling": "summary"}, channels=["steps"], transforms={"steps": "raw"},
                             epoch_length_s=3600, window_len=7)
    assert str(refused.value) == words
    model, _ = cache.build_embedder(_fake.KEY, {"pooling": "summary"}, channels=["steps"], transforms={"steps": "raw"},
                                    epoch_length_s=60, window_len=1)
    assert model.epochs_per_day == 1440
