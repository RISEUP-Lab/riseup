"""How long a foundation model takes to read a study's windows (``riseup.viz.views.embed_estimate``), and how ⑤ says
it (``viz.views.foundation.reading_needed_words``)."""

from __future__ import annotations

import dataclasses

import pytest

from riseup.models.foundation import base, catalogue
from riseup.viz.views import build_estimate as be
from riseup.viz.views import embed_estimate as ee
from riseup.viz.views import foundation as foundation_view

RATES = ee.EmbedRates(
    devices={"cpu": ee.ReadRates(fixed_s=10.0, per_window_s={168: 0.001, 504: 0.002, 1440: 0.004},
                                 per_channel_s={168: 0.003, 504: 0.008, 1440: 0.030}),
             "mps": ee.ReadRates(fixed_s=20.0, per_window_s={168: 0.0, 1440: 0.002},
                                 per_channel_s={168: 0.002, 1440: 0.018})},
    channels=(1, 2, 3), measured="a test", checked="a test")


@pytest.fixture
def rates(monkeypatch):
    monkeypatch.setitem(ee.EMBED_RATES, "chronos2", RATES)


def test_the_estimate_is_the_fixed_cost_plus_each_window_at_its_length_and_measures(rates):
    one = ee.estimate_seconds("chronos2", n_windows=1000, slots=168, n_channels=1, engine="cpu")
    three = ee.estimate_seconds("chronos2", n_windows=1000, slots=168, n_channels=3, engine="cpu")
    assert one == pytest.approx(10 + 1 + 3) and three == pytest.approx(10 + 1 + 9)
    assert ee.estimate_seconds("chronos2", n_windows=1000, slots=1440, n_channels=2, engine="mps") == \
        pytest.approx(20 + 2 + 36)


def test_a_length_between_two_measured_is_read_off_the_line_joining_them(rates):
    cpu = RATES.devices["cpu"]
    share = (336 - 168) / (504 - 168)
    assert ee.per_window_seconds(cpu, 336, 2) == pytest.approx(0.001 + share * 0.001 + 2 * (0.003 + share * 0.005))
    share = (672 - 504) / (1440 - 504)
    assert ee.per_window_seconds(cpu, 672, 1) == pytest.approx(0.002 + share * 0.002 + 0.008 + share * 0.022)


def test_outside_the_lengths_or_the_measures_measured_there_is_no_time_rather_than_a_guess(rates):
    for slots in (24, 167, 1441, 2880):
        assert ee.estimate_seconds("chronos2", n_windows=1000, slots=slots, n_channels=2, engine="cpu") is None
    assert ee.estimate_seconds("chronos2", n_windows=1000, slots=None, n_channels=2, engine="cpu") is None
    for n_channels in (0, 4, 6):
        assert ee.estimate_seconds("chronos2", n_windows=1000, slots=168, n_channels=n_channels, engine="cpu") is None


def test_a_device_or_a_model_not_measured_has_no_estimate(rates):
    for engine in ("cuda", None, "no pytorch"):
        assert ee.estimate_seconds("chronos2", n_windows=1000, slots=168, n_channels=2, engine=engine) is None
    assert ee.estimate_seconds("moment_large", n_windows=1000, slots=168, n_channels=2, engine="cpu") is None
    for key in ("pat_small", "pat_medium", "pat_large"):  # registered, not timed: the page says no time
        assert key not in ee.EMBED_RATES
        for engine in ee.DEVICES:
            assert ee.estimate_seconds(key, n_windows=250, slots=1440, n_channels=1, engine=engine) is None


def test_the_reading_words_say_the_time_as_preprocess_says_a_builds(rates):
    model = foundation_view.model_from("chronos2", dataclasses.asdict(catalogue.card_for("chronos2")),
                                       base.facts("chronos2"), dataclasses.asdict(catalogue.weights_for("chronos2")))
    seconds = ee.estimate_seconds("chronos2", n_windows=9154, slots=168, n_channels=2, engine="cpu")
    once = {"n_windows": 9154, "n_bytes": 56_000_000, "n_runs": 1, "n_runs_done": 0}
    words = foundation_view.reading_needed_words(model, **once, seconds=seconds)
    assert words.startswith(foundation_view.reading_needed_words(model, **once))
    assert f"It takes {be.duration_words(seconds)} as timed on {be.MEASURED_ON}" in words
    assert words.endswith("another computer may be faster or slower.")
    assert "—" not in words
    plain = foundation_view.reading_needed_words(model, **once, seconds=None)
    # A set read once per training set shows no time: a rate for one full read would understate it.
    assert "It takes" not in foundation_view.reading_needed_words(model, **{**once, "n_runs": 3}, seconds=seconds)
    assert "It takes" not in plain


def test_every_measured_model_is_in_the_catalogue_on_devices_the_page_names():
    for key, model in ee.EMBED_RATES.items():
        assert key in catalogue.EMBEDDERS.keys(), key
        assert model.measured and model.checked and model.channels, key
        assert set(model.devices) <= set(ee.DEVICES), key
        for rates in model.devices.values():
            assert rates.fixed_s >= 0 and rates.per_window_s, key
            assert set(rates.per_window_s) == set(rates.per_channel_s), key  # both parts at the same lengths
            assert all(v >= 0 for v in [*rates.per_window_s.values(), *rates.per_channel_s.values()]), key
            for slots in rates.per_window_s:
                assert all(ee.per_window_seconds(rates, slots, n) > 0 for n in model.channels), key


def test_no_measured_length_is_one_the_model_cannot_read():
    for key, model in ee.EMBED_RATES.items():
        longest = base.embedder_class(key).MAX_SERIES_LENGTH  # None: any length (Mantis resamples)
        for rates in model.devices.values():
            assert longest is None or max(rates.per_window_s) <= longest, key
