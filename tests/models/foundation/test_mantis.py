"""Mantis V2's adapter without its weights: the gap fill, the resample to 512, what the run records."""

from __future__ import annotations

import importlib.util
import json
import pathlib

import numpy as np
import pandas as pd
import pytest

from riseup.models.foundation import base, cache, catalogue, mantis


def _series(n_rows: int, n_slots: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.gamma(2.0, 50.0, size=(n_rows, n_slots)).astype(np.float32)


@pytest.mark.parametrize("n_slots", [168, 512, 1440, 10080])
def test_resize_is_the_mantis_readmes_interpolation(n_slots):
    """``F.interpolate(size=512, mode='linear', align_corners=False)``, shorter and longer series alike."""
    torch = pytest.importorskip("torch")
    series = _series(3, n_slots)
    expected = torch.nn.functional.interpolate(torch.from_numpy(series)[:, None, :], size=mantis.SEQ_LEN,
                                               mode="linear", align_corners=False)[:, 0].numpy()
    got = mantis.resize(series, mantis.SEQ_LEN)
    assert got.shape == (3, mantis.SEQ_LEN) and got.dtype == np.float32
    np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-4)


def test_resize_to_its_own_length_changes_nothing():
    series = _series(4, mantis.SEQ_LEN)
    np.testing.assert_array_equal(mantis.resize(series, mantis.SEQ_LEN), series)


def test_resize_keeps_the_leading_axes_and_a_constant_series_constant():
    series = np.full((2, 3, 1440), 7.0, dtype=np.float32)
    out = mantis.resize(series, mantis.SEQ_LEN)
    assert out.shape == (2, 3, mantis.SEQ_LEN)
    np.testing.assert_array_equal(out, 7.0)


def test_resize_refuses_a_length_that_is_not_a_positive_whole_number():
    with pytest.raises(base.EmbedderError, match="positive whole number"):
        mantis.resize(_series(1, 10), 0)


def test_a_gap_is_filled_by_a_straight_line_and_an_edge_is_held_flat():
    series = np.array([[np.nan, 2.0, np.nan, np.nan, 8.0, np.nan]], dtype=np.float32)
    observed = ~np.isnan(series)
    np.testing.assert_array_equal(mantis.fill_linear(series, observed), [[2.0, 2.0, 4.0, 6.0, 8.0, 8.0]])
    # ... which is the edge rule the adapter declares, and the Models tab words (``base.facts``' ``gap_edges``).
    assert mantis.MantisV2Embedder.GAP_EDGES == "held" == base.facts("mantis_v2")["gap_edges"]


def test_mantis_reads_any_length_by_resampling_to_512():
    found = base.embedder_class("mantis_v2")
    assert found.MAX_SERIES_LENGTH is None
    assert found.RESAMPLES_TO == mantis.SEQ_LEN and found.RESAMPLE_METHOD == mantis.RESAMPLE
    for window_len, epochs_per_day in ((1, 1440), (7, 24), (7, 1440)):
        embedder = found(n_channels=1, epochs_per_day=epochs_per_day, window_len=window_len,
                         pooling="cls", gap_fill="linear")
        assert embedder.series_length == window_len * epochs_per_day


def test_the_module_says_512_is_the_pre_training_length_and_riseups_choice_not_the_librarys_only_one():
    """mantis-tsfm 1.1.0 takes any multiple of 32; 512 is the length it was pre-trained on, which RISE UP resamples
    to."""
    said = " ".join(mantis.__doc__.split())
    assert "exactly" not in said.split("How a window is fed")[0]
    assert "any length that is a multiple of 32" in said and "pre-trained on series of **512** values" in said
    assert mantis.SEQ_LEN == 512 and mantis.SEQ_LEN % 32 == 0


def test_the_network_reads_each_channel_filled_and_resampled_to_512():
    """At 1 x 1,440 the model gets one 512-value series per channel: the gaps filled, then resampled."""
    torch = pytest.importorskip("torch")
    embedder = base.embedder_class("mantis_v2")(n_channels=2, epochs_per_day=1440, window_len=1,
                                                pooling="cls", gap_fill="linear")
    seen = []

    def network(x):
        seen.append(x.numpy().copy())
        return torch.zeros(x.shape[0], embedder.WIDTH)

    embedder._model, embedder._device = network, "cpu"
    series = _series(2 * 2, 1440).reshape(2, 2, 1440)
    observed = np.ones(series.shape, dtype=bool)
    observed[0, 1, 100:400] = False
    series[~observed] = np.nan
    out = embedder._embed_batch(series, observed)
    assert out.shape == (2, embedder.d)
    expected = mantis.resize(mantis.fill_linear(series, observed), mantis.SEQ_LEN).reshape(4, 1, mantis.SEQ_LEN)
    np.testing.assert_array_equal(seen[0], expected)


# --- what an embedding run records ----------------------------------------


def _units(days: int) -> pd.DataFrame:
    starts = pd.date_range("2025-01-06", periods=3, freq=f"{days}D")
    frame = pd.DataFrame({"participant_id": ["sub-0"] * 3, "window_start": starts})
    frame["window_end"] = frame["window_start"] + pd.to_timedelta(days, unit="D")
    return frame


def _plan(root: pathlib.Path, embedder: str, params: dict, *, epoch_length_s: int, days: int):
    if not catalogue.EMBEDDERS.availability(embedder)[0]:
        pytest.skip(f"{embedder}'s package is not installed (riseup[foundation])")
    root.mkdir(parents=True, exist_ok=True)
    (root / "dataset_description.json").write_text(json.dumps({"Acronym": "mantisfixture"}),
                                                    encoding="utf-8", newline="\n")
    return cache.plan(root, _units(days), embedder=embedder, params=params, channels=["hr_avg"],
                      epoch_length_s=epoch_length_s, transforms={"hr_avg": "raw"})


def test_a_mantis_run_records_the_length_and_the_method_it_resamples_by(tmp_path):
    plan = _plan(tmp_path, "mantis_v2", {"pooling": "cls", "gap_fill": "linear"}, epoch_length_s=60, days=1)
    assert plan.spec.data["resampled_to"] == 512 and plan.spec.data["resample"] == "linear_half_pixel"
    assert plan.spec.data["window_len"] * plan.spec.data["epochs_per_day"] == 1440


def test_a_chronos2_run_records_no_resample(tmp_path):
    plan = _plan(tmp_path, "chronos2", {"pooling": "reg"}, epoch_length_s=60, days=1)
    assert "resampled_to" not in plan.spec.data and "resample" not in plan.spec.data


def test_another_resample_method_moves_the_run_id(tmp_path, monkeypatch):
    params = {"pooling": "cls", "gap_fill": "linear"}
    before = _plan(tmp_path, "mantis_v2", params, epoch_length_s=3600, days=7).run_id
    monkeypatch.setattr(mantis.MantisV2Embedder, "RESAMPLE_METHOD", "another_method")
    assert _plan(tmp_path, "mantis_v2", params, epoch_length_s=3600, days=7).run_id != before
