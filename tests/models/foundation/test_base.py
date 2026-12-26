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


class _LoadsForReal(_fake.FakeEmbedder):
    """The fake with :meth:`base.Embedder.load` itself, so the device it chooses is the interface's."""

    load = base.Embedder.load

    def _load(self, path, device):
        return object()


class _NotOnMps(_LoadsForReal):
    MPS_PROBLEM = "a step computes in float64"


@pytest.mark.parametrize("cls, auto, mps", [(_LoadsForReal, "mps", "mps"), (_NotOnMps, "cpu", None)])
def test_auto_never_puts_a_model_on_mps_that_cannot_run_there_and_mps_is_refused_it(monkeypatch, cls, auto, mps):
    """``MPS_PROBLEM``: on a machine whose best device is MPS, ``auto`` runs such a model on the CPU and records it,
    and ``mps`` named outright is refused with the reason; any other model takes MPS."""
    import pathlib

    import torch

    from riseup.models.train import device as devices

    monkeypatch.setattr(devices, "resolve_device",
                        lambda name="auto": torch.device("mps" if name in ("auto", "mps") else name))
    monkeypatch.setattr(base.weights_io, "resolve", lambda key, **kwargs: pathlib.Path("."))
    embedder = cls(n_channels=1, epochs_per_day=24, window_len=7, pooling="summary")
    embedder.load(device="auto")
    assert embedder.device == auto
    named = cls(n_channels=1, epochs_per_day=24, window_len=7, pooling="summary")
    if mps is None:
        with pytest.raises(base.EmbedderError, match="cannot run on Apple's MPS: a step computes in float64"):
            named.load(device="mps")
        assert named.device is None
    else:
        named.load(device="mps")
        assert named.device == mps
    embedder.load(device="cpu")
    assert embedder.device == "cpu"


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


@pytest.mark.parametrize("declared", ["median", "First_Observed", 1, ("first_observed",)])
def test_embedder_class_refuses_a_shift_it_has_no_name_for(monkeypatch, declared):
    """``SHIFTS_BY`` is ``None`` (the default) or a name of ``base.SHIFTS``, whose words the plan prints: any other
    value is refused naming the ones there are."""
    _fake.register(monkeypatch)
    monkeypatch.setattr(_fake.FakeEmbedder, "SHIFTS_BY", declared)
    with pytest.raises(TypeError) as refused:
        base.embedder_class(_fake.KEY)
    assert str(refused.value) == (f"{_fake.KEY}: FakeEmbedder declares SHIFTS_BY {declared!r}; it must be None or one "
                                  f"of {sorted(base.SHIFTS)}")
    monkeypatch.setattr(_fake.FakeEmbedder, "SHIFTS_BY", base.FIRST_OBSERVED)
    assert base.embedder_class(_fake.KEY) is _fake.FakeEmbedder
    monkeypatch.setattr(_fake.FakeEmbedder, "SHIFTS_BY", None)
    assert base.embedder_class(_fake.KEY) is _fake.FakeEmbedder


@pytest.mark.parametrize("takes_mask, edges, refused", [
    (True, None, None),
    (True, "held", "must declare GAP_EDGES None, since it takes a mask (got 'held')"),
    (False, None, "must declare GAP_EDGES, one of ['held', 'start_left_out'], since it takes no mask (got None)"),
    (False, "linear", "must declare GAP_EDGES, one of ['held', 'start_left_out'], since it takes no mask "
                      "(got 'linear')"),
    (False, "held", None),
    (False, "start_left_out", None),
])
def test_embedder_class_holds_the_gap_edges_to_the_mask(monkeypatch, takes_mask, edges, refused):
    """A model whose gaps its adapter fills names the rule at a window's edges, which the page words
    (``GAP_EDGE_RULES``); a model told where values are missing names none."""
    _fake.register(monkeypatch)
    monkeypatch.setattr(_fake.FakeEmbedder, "TAKES_MASK", takes_mask)
    monkeypatch.setattr(_fake.FakeEmbedder, "GAP_EDGES", edges)
    if refused is None:
        assert base.embedder_class(_fake.KEY) is _fake.FakeEmbedder
        assert base.facts(_fake.KEY)["gap_edges"] == edges
        return
    with pytest.raises(TypeError) as error:
        base.embedder_class(_fake.KEY)
    assert str(error.value) == f"{_fake.KEY}: FakeEmbedder {refused}"


@pytest.mark.parametrize("rescales, by, refused", [
    (False, None, None),
    (False, "series", "must declare RESCALES_BY None, since it does not rescale its input (got 'series')"),
    (True, None, "must declare RESCALES_BY, one of ['series', 'running'], since it rescales its input (got None)"),
    (True, "patch", "must declare RESCALES_BY, one of ['series', 'running'], since it rescales its input "
                    "(got 'patch')"),
    (True, "series", None),
    (True, "running", None),
])
def test_embedder_class_holds_how_a_model_rescales_to_whether_it_does(monkeypatch, rescales, by, refused):
    """A model that rescales its input itself names how (``RESCALINGS``), so the page never says "each series" of a
    model that rescales patch by patch; a model that does not names nothing."""
    _fake.register(monkeypatch)
    monkeypatch.setattr(_fake.FakeEmbedder, "RESCALES_INPUT", rescales)
    monkeypatch.setattr(_fake.FakeEmbedder, "RESCALES_BY", by)
    if refused is None:
        assert base.embedder_class(_fake.KEY) is _fake.FakeEmbedder
        assert base.facts(_fake.KEY)["rescales_by"] == by
        return
    with pytest.raises(TypeError) as error:
        base.embedder_class(_fake.KEY)
    assert str(error.value) == f"{_fake.KEY}: FakeEmbedder {refused}"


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
                                     "shifts_by": None, "gaps": "told", "gap_edges": None, "channels": "one_at_a_time",
                                     "rescales": False, "rescales_by": None, "fitted_input": None, "reads": None,
                                     "epochs_per_day": None, "whole_blocks": False}
    monkeypatch.setattr(_fake.FakeEmbedder, "CHANNELS_TOGETHER", True)
    monkeypatch.setattr(_fake.FakeEmbedder, "TAKES_MASK", False)
    monkeypatch.setattr(_fake.FakeEmbedder, "GAP_EDGES", "start_left_out")
    monkeypatch.setattr(_fake.FakeEmbedder, "RESAMPLES_TO", 64)
    monkeypatch.setattr(_fake.FakeEmbedder, "RESCALES_INPUT", True)
    monkeypatch.setattr(_fake.FakeEmbedder, "RESCALES_BY", "running")
    monkeypatch.setattr(_fake.FakeEmbedder, "FITTED_INPUT", "per_position_zscore")
    monkeypatch.setattr(_fake.FakeEmbedder, "READS", ("enmo", "steps"))
    monkeypatch.setattr(_fake.FakeEmbedder, "EPOCHS_PER_DAY", 1440)
    monkeypatch.setattr(_fake.FakeEmbedder, "SHIFTS_BY", base.FIRST_OBSERVED)
    facts = base.facts(_fake.KEY)
    assert facts["epochs_per_day"] == 1440 and facts["shifts_by"] == "first_observed"
    assert (facts["gap_edges"], facts["rescales_by"]) == ("start_left_out", "running")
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


def test_the_models_that_read_whole_blocks_are_the_ones_the_words_name():
    """``facts(key)["whole_blocks"]`` is whether the adapter tightens ``Embedder.embeddable``; the words both runners
    print for a window given no vector name exactly those models' families (MOMENT, PAT)."""
    from riseup.models.foundation import catalogue

    blocks = {key for key in catalogue.EMBEDDERS.keys() if base.facts(key)["whole_blocks"]}
    families = {catalogue.card_for(key).name.split("-")[0].split(" ")[0] for key in blocks}
    assert blocks and families == {"MOMENT", "PAT"}
    assert "(MOMENT, PAT)" in base.NOT_EMBEDDABLE_WORDS and "a channel never recorded" in base.NOT_EMBEDDABLE_WORDS
    assert not base.facts("chronos2")["whole_blocks"]
