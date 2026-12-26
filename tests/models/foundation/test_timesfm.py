"""TimesFM 2.5's own rules: the makers' gap rule, the shift to each series' first observed value, a leading gap read as
absence, the poolings, the loading.

The gap rule's and the shift's tests on the prepared arrays, and the run id's, need no weights. The rest run the real
checkpoint and are marked ``weights``.
🛑 Never downloads: a checkpoint not already in the local Hugging Face cache skips its tests
(``weights.weights_available``). What every embedder shares (shape, determinism, the batch, the mask) is in
``test_models.py``.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import socket
import types

import numpy as np
import pandas as pd
import pytest

from riseup.models.foundation import base, cache, catalogue, timesfm, weights

KEY = "timesfm_2p5"


def _skip_unless_runnable() -> None:
    for module in catalogue.EMBEDDERS.get(KEY).requires:
        if importlib.util.find_spec(module) is None:
            pytest.skip(f"{module} is not installed (riseup[foundation])")
    if not weights.weights_available(KEY):
        pytest.skip(f"the {KEY} checkpoint is not in the local cache; nothing is downloaded")


def _build(pooling: str = "last", *, window_len: int = 7, epochs_per_day: int = 24, n_channels: int = 2):
    _skip_unless_runnable()
    return catalogue.EMBEDDERS.build(KEY, n_channels=n_channels, epochs_per_day=epochs_per_day,
                                     window_len=window_len, pooling=pooling, gap_fill="linear")


def _windows(n: int, days: int = 7, seed: int = 0):
    """Steps and heart rate with a daily rhythm, (n, days, 24, 2), fully observed."""
    rng = np.random.default_rng(seed)
    hours = np.arange(days * 24)
    rhythm = np.sin(2 * np.pi * hours / 24 + rng.uniform(0, 2 * np.pi, size=(n, 1)))
    steps = np.clip(300 * (rhythm + 1) + rng.normal(0, 40, size=(n, hours.size)), 0, None)
    hr = 65 + 12 * rhythm + rng.normal(0, 3, size=(n, hours.size))
    values = np.stack([steps, hr], axis=-1).reshape(n, days, 24, 2).astype(np.float32)
    return values, np.ones(values.shape, dtype=bool)


def test_the_gap_rule_is_the_makers_leading_slots_padding_inner_gaps_a_line_the_end_held():
    """google-research/timesfm (v3.0.2) feeds ``linear_interpolation(strip_leading_nans(x))``: the slots before the
    first observed value dropped (here: padding, value 0), each inner gap a straight line between its neighbours,
    and the last observed value held flat after it (``numpy.interp``)."""
    nan = np.nan
    series = np.array([[nan, nan, 2.0, nan, nan, 8.0, nan, nan]])
    observed = ~np.isnan(series)
    values, padding = timesfm.fill_as_the_makers_do(np.nan_to_num(series, nan=-5.0), observed)
    np.testing.assert_array_equal(padding, [[True, True, False, False, False, False, False, False]])
    np.testing.assert_allclose(values, [[0.0, 0.0, 2.0, 4.0, 6.0, 8.0, 8.0, 8.0]])
    assert values.dtype == np.float32 and padding.dtype == bool
    # ... which is the edge rule the adapter declares, and the Models tab words (``base.facts``' ``gap_edges``).
    assert timesfm.TimesFm25Embedder.GAP_EDGES == "start_left_out" == base.facts("timesfm_2p5")["gap_edges"]


def test_the_gap_rule_leaves_a_fully_observed_series_unchanged_and_keeps_the_shape():
    rng = np.random.default_rng(1)
    series = rng.normal(size=(3, 2, 40)).astype(np.float32)
    observed = np.ones(series.shape, dtype=bool)
    values, padding = timesfm.fill_as_the_makers_do(series, observed)
    np.testing.assert_array_equal(values, series)
    assert values.shape == series.shape and not padding.any()


def test_the_shift_takes_each_row_s_first_observed_value_off_a_constant_stretch_exactly_and_keeps_the_padding():
    """After the makers' rule, each row less its first observed value, in float32: a stretch constant from the start
    is exactly 0 (63.28 and 6,328 included, which float32 does not sum exactly), a value recorded once and held flat
    is 0 throughout, the padding stays 0, and what varies is its difference from the first observed value."""
    nan = np.nan
    series = np.array([[nan, nan, 63.28, nan, 63.28, 63.28, 70.0, nan],
                       [63.29] * 8,
                       [nan, 6328.0, nan, nan, nan, nan, nan, nan]], dtype=np.float32)
    observed = ~np.isnan(series)
    values, padding = timesfm.fill_as_the_makers_do(np.nan_to_num(series, nan=-5.0), observed)
    shifted = timesfm.subtract_first_observed(values, padding)
    assert shifted.dtype == np.float32 and shifted.shape == series.shape
    zero = np.float32(0.0)
    assert (shifted[0, :6] == zero).all() and (shifted[1] == zero).all() and (shifted[2] == zero).all()
    np.testing.assert_array_equal(shifted[0, 6:], np.float32(70.0) - np.float32(63.28))
    np.testing.assert_array_equal(padding, [[True, True] + [False] * 6, [False] * 8, [True] + [False] * 7])


def test_the_shift_commutes_with_the_gap_rule():
    """Taking the first observed value off after the gaps are filled gives what filling the shifted series gives:
    the same padding, the same line across each inner gap, the same value held at the end (values a float holds
    exactly, so the two orders agree to the bit)."""
    nan = np.nan
    series = np.array([[[nan, nan, 6.0, nan, nan, 12.0, 4.0, nan, 5.0, nan],
                        [3.0, nan, 7.0, 7.0, nan, nan, nan, 1.0, nan, nan]]])
    observed = ~np.isnan(series)
    after = timesfm.subtract_first_observed(*timesfm.fill_as_the_makers_do(np.nan_to_num(series), observed))
    first = np.array([[[6.0], [3.0]]])
    before, padding = timesfm.fill_as_the_makers_do(np.nan_to_num(series - first), observed)
    np.testing.assert_array_equal(after, before)
    np.testing.assert_array_equal(padding, [[[True, True] + [False] * 8, [False] * 10]])


def test_the_model_s_own_running_spread_over_a_constant_stretch_is_exactly_zero_once_shifted():
    """The decoder's own statistics (``TimesFm2_5Model._update_running_stats``, run patch by patch as ``forward``
    runs it): over a week of hourly 63.28, padded at the front as the adapter pads, the running spread is float32
    rounding error unshifted, and exactly 0 shifted, which ``_revin`` replaces by 1."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    series = np.full((1, 168), 63.28, dtype=np.float32)
    observed = np.ones(series.shape, dtype=bool)
    values, padding = timesfm.fill_as_the_makers_do(series, observed)

    def spreads(filled: np.ndarray) -> np.ndarray:
        front = -filled.shape[-1] % timesfm.PATCH
        padded = torch.from_numpy(np.pad(filled, ((0, 0), (front, 0))))
        masked = torch.from_numpy(np.pad(padding, ((0, 0), (front, 0)), constant_values=True))
        count = mean = std = padded.new_zeros(1)
        out = []
        for i in range(padded.shape[-1] // timesfm.PATCH):
            window = slice(i * timesfm.PATCH, (i + 1) * timesfm.PATCH)
            count, mean, std = transformers.TimesFm2_5Model._update_running_stats(
                count, mean, std, padded[:, window], masked[:, window])
            out.append(float(std[0]))
        return np.array(out)

    unshifted = spreads(values)
    assert (unshifted > 0).any() and (unshifted < 1e-4).all()
    np.testing.assert_array_equal(spreads(timesfm.subtract_first_observed(values, padding)), 0.0)


class _RecordingDecoder:
    """Stands in for the decoder: keeps what it is given and returns zeros."""

    def __call__(self, *, past_values, past_values_padding):
        import torch

        self.values, self.padding = past_values.numpy().copy(), past_values_padding.numpy().copy()
        n, length = past_values.shape
        return types.SimpleNamespace(last_hidden_state=torch.zeros(n, length // timesfm.PATCH, 1280))


def test_the_model_reads_each_channel_less_its_first_observed_value():
    """What ``_embed_batch`` hands the decoder: heart rate held at 63.28 after a leading gap of ten hours is 0 from
    its first observed slot, its padding as before (24 slots to reach 192, then the ten); steps are less their first
    value. Unshifted, the decoder would read 63.28."""
    pytest.importorskip("torch")
    embedder = timesfm.TimesFm25Embedder(n_channels=2, epochs_per_day=24, window_len=7, pooling="last",
                                         gap_fill="linear")
    embedder._model, embedder._device = _RecordingDecoder(), "cpu"
    values, mask = _windows(1)
    values[..., 1] = 63.28
    mask[:, 0, :10, 1] = False
    series, observed = embedder.to_series(values, mask)
    embedder._embed_batch(series, observed)
    read, padding = embedder._model.values, embedder._model.padding
    assert read.shape == padding.shape == (2, 192) and read.dtype == np.float32
    np.testing.assert_array_equal(padding[0], [1] * 24 + [0] * 168)
    np.testing.assert_array_equal(padding[1], [1] * 34 + [0] * 158)
    np.testing.assert_array_equal(read[1], 0.0)
    steps = values[0, ..., 0].reshape(-1)
    np.testing.assert_array_equal(read[0, 24:], steps - steps[0])
    np.testing.assert_array_equal(read[0, :24], 0.0)


def _plan(root: pathlib.Path, embedder: str, params: dict):
    root.mkdir(parents=True, exist_ok=True)
    (root / "dataset_description.json").write_text(json.dumps({"Acronym": "timesfmfixture"}),
                                                    encoding="utf-8", newline="\n")
    units = pd.DataFrame({"participant_id": ["sub-0"] * 3,
                          "window_start": pd.date_range("2025-01-06", periods=3, freq="7D")})
    units["window_end"] = units["window_start"] + pd.to_timedelta(7, unit="D")
    return cache.plan(root, units, embedder=embedder, params=params, channels=["steps", "hr_avg"],
                      epoch_length_s=3600, transforms={"steps": "raw", "hr_avg": "raw"})


def test_the_shift_enters_timesfm_s_run_id_and_no_other_embedder_s(tmp_path, monkeypatch):
    """An embedding run made before the shift is never read as one made with it: TimesFM's spec records the shift
    (``SHIFTS_BY``), which moves its run id; no other embedder declares one, so Chronos-2's spec holds the keys it
    always held and its id does not move."""
    params = {"pooling": "last", "gap_fill": "linear"}
    shifted = _plan(tmp_path, "timesfm_2p5", params)
    assert shifted.spec.data["shift"] == timesfm.SHIFT == "first_observed"
    monkeypatch.setattr(timesfm.TimesFm25Embedder, "SHIFTS_BY", None)
    unshifted = _plan(tmp_path, "timesfm_2p5", params)
    assert "shift" not in unshifted.spec.data and unshifted.run_id != shifted.run_id
    assert {k: v for k, v in shifted.spec.data.items() if k != "shift"} == unshifted.spec.data
    chronos = _plan(tmp_path, "chronos2", {"pooling": "reg"})
    assert set(chronos.spec.data) == {"epoch_length_s", "channels", "window_len", "epochs_per_day", "unit_grid",
                                      "n_windows"}
    monkeypatch.undo()
    assert base.Embedder.SHIFTS_BY is None
    assert [k for k in catalogue.EMBEDDERS.keys() if base.embedder_class(k).SHIFTS_BY is not None] == ["timesfm_2p5"]


def test_gap_fill_is_required_and_has_one_rule():
    with pytest.raises(TypeError):
        base.embedder_class(KEY)(n_channels=1, epochs_per_day=24, window_len=7, pooling="last")
    with pytest.raises(base.EmbedderError, match="gap_fill must be one of"):
        base.embedder_class(KEY)(n_channels=1, epochs_per_day=24, window_len=7, pooling="last", gap_fill="zero")


@pytest.mark.weights
@pytest.mark.parametrize("pooling", ("last", "mean"))
def test_a_leading_gap_is_read_as_absence_the_same_as_a_shorter_window(pooling):
    """The makers drop the slots before the first observed value; here they are padding, which the model leaves out
    of attention and of the positions. Two days missing at the start of a week give the vector of the five days
    after them read as a five-day window, to rounding."""
    week, five = _build(pooling), _build(pooling, window_len=5)
    values, mask = _windows(2)
    mask[:, :2] = False
    np.testing.assert_allclose(week.embed(values, mask, batch_size=2),
                               five.embed(values[:, 2:], mask[:, 2:], batch_size=2), rtol=1e-3, atol=2e-4)


#: The largest absolute difference allowed between two TimesFM vectors that differ by float32 rounding only: a varying
#: window with the shift and without it, and ``x`` against ``x + c`` for a measure constant from the window's start.
#: Measured on these tests' windows on one machine's CPU (transformers 5.19.0, torch 2.13.0, the same under 1, 4 and 8
#: threads): at most 3.8e-5 for the varying windows and 8.4e-5 for ``x + 0.01``, a ceiling met again across eight
#: seeds. The bound leaves room for another machine's arithmetic, where these tests would first run (they skip where
#: the weights are not, as in CI), and stays four orders below what the shift removes: unshifted, the ``x + c``
#: vectors were 5.7 to 7.4 apart. The rounding grows with a measure's level over its spread; these windows hold
#: steps and heart rate, whose spread is large against their level. A large ``c`` adds the rounding of ``x + c``
#: itself in float32, which no shift removes, so the offsets tested keep the values near their own scale.
SHIFT_ROUNDING: float = 5e-4


def _constant_from_the_start(n: int, *, stretch: int, level: float):
    """``_windows`` with heart rate held at ``level`` for its first ``stretch`` hours, varying after."""
    values, mask = _windows(n, seed=3)
    hr = values[..., 1].reshape(n, -1)
    hr[:, :stretch] = level
    values[..., 1] = hr.reshape(n, 7, 24)
    return values, mask


@pytest.mark.weights
@pytest.mark.parametrize("pooling", ("last", "mean"))
@pytest.mark.parametrize("recorded", ("throughout", "once"))
def test_a_measure_constant_across_the_window_gives_one_vector_whatever_its_value(pooling, recorded):
    """Heart rate constant at 63.28, 63.29, 0 or 6,328 over the observed part of the window, steps the same in every
    window: once shifted, the decoder reads exactly the same numbers, so the vectors are equal to the bit (each window
    embedded on its own: the same input gives the same output on one device). Unshifted, 63.28 and 63.29 were 12.9
    apart under ``last``, the model dividing by a running spread of rounding error."""
    embedder = _build(pooling)
    levels = (63.28, 63.29, 0.0, 6328.0)
    values, mask = _windows(1)
    values = np.repeat(values, len(levels), axis=0)
    mask = np.repeat(mask, len(levels), axis=0)
    values[..., 1] = np.array(levels, dtype=np.float32)[:, None, None]
    if recorded == "once":
        mask[..., 1] = False
        mask[:, 2, 5, 1] = True  # one reading, on day 3 at 05:00, held flat by the makers' rule
    vectors = embedder.embed(values, mask, batch_size=1)
    for row in vectors[1:]:
        np.testing.assert_array_equal(row, vectors[0])


@pytest.mark.weights
@pytest.mark.parametrize("pooling", ("last", "mean"))
@pytest.mark.parametrize("offset", (0.01, 5.0))
def test_a_measure_constant_from_the_start_then_varying_gives_x_and_x_plus_c_one_vector(pooling, offset):
    """Heart rate held at 63.28 for its first three days, then varying: ``x`` and ``x + c`` give the same vector to
    float32 rounding (``SHIFT_ROUNDING``), as the model's own invariance to a series' level says they should.
    Unshifted, the held stretch's running spread is rounding error above the model's 1e-6, and the two vectors were
    5.7 to 7.4 apart in each window."""
    embedder = _build(pooling)
    values, mask = _constant_from_the_start(3, stretch=72, level=63.28)
    moved = (values.astype(np.float64) + offset).astype(np.float32)
    difference = np.abs(embedder.embed(values, mask, batch_size=3) - embedder.embed(moved, mask, batch_size=3))
    assert difference.max() <= SHIFT_ROUNDING, difference.max()


@pytest.mark.weights
@pytest.mark.parametrize("pooling", ("last", "mean"))
def test_a_varying_window_moves_by_float32_rounding_only_under_the_shift(pooling, monkeypatch):
    """The decoder subtracts the running mean itself and reads only the standardised patches and their mask, so the
    shift moves a varying window's vector by rounding only: the vector with it against the vector without it (the
    step taken out), on windows with a leading gap and inner gaps, within ``SHIFT_ROUNDING``."""
    embedder = _build(pooling)
    values, mask = _windows(4, seed=7)
    mask[0, :2, :, 1] = False  # two days of heart rate missing at the start
    mask[1, 3, 6:18, 0] = False  # twelve hours of steps missing inside
    mask[2, 5:, :, :] = False  # the last two days missing in both: the last values held flat
    mask[3, 1, :, :] = False  # a whole day missing in both
    shifted = embedder.embed(values, mask, batch_size=4)
    monkeypatch.setattr(timesfm, "subtract_first_observed", lambda filled, padding: filled)
    unshifted = embedder.embed(values, mask, batch_size=4)
    difference = np.abs(shifted - unshifted)
    assert 0 < difference.max() <= SHIFT_ROUNDING, difference.max()
    assert np.abs(unshifted).max() > 10


@pytest.mark.weights
@pytest.mark.parametrize("level, spread, noise", ((65.0, 12.0, 3.0), (33.1, 0.05, 0.02), (20000.0, 1.0, 0.3)))
def test_the_shifted_vector_is_the_nearer_to_the_decoder_in_float64(monkeypatch, level, spread, noise):
    """What the shift moves for a varying measure is the unshifted path's float32 rounding: the decoder's own
    subtraction of the running mean loses digits where the level is large against the spread. Against the decoder
    run in float64 on the same series (in exact arithmetic the shift changes nothing, so either input is the
    reference: measured, they agree to 1e-11), the shifted float32 vector is the nearer, the more so the larger the
    level over the spread. Measured on these series (an hourly week each, ``last``), largest absolute difference
    from the reference, shifted against unshifted: 7.9e-6 against 3.6e-5 around 65 +- 12, 1.3e-5 against 1.6e-4
    around 33.1 +- 0.05, 3.8e-5 against 4.4e-3 around 20,000 +- 1."""
    import copy

    import torch

    embedder = _build("last", n_channels=1)
    hours = np.arange(7 * 24)
    rng = np.random.default_rng(5)
    series = (level + spread * np.sin(2 * np.pi * hours / 24) + rng.normal(0, noise, hours.size)).astype(np.float32)
    values, mask = series.reshape(1, 7, 24, 1), np.ones((1, 7, 24, 1), dtype=bool)
    shifted = embedder.embed(values, mask, batch_size=1)
    monkeypatch.setattr(timesfm, "subtract_first_observed", lambda filled, padding: filled)
    unshifted = embedder.embed(values, mask, batch_size=1)
    double = copy.deepcopy(embedder._model).double()
    front = -hours.size % timesfm.PATCH
    padded = np.pad(series.astype(np.float64) - np.float64(series[0]), (front, 0))[None]
    padding = np.pad(np.zeros(hours.size, dtype=np.int64), (front, 0), constant_values=1)[None]
    with torch.inference_mode():
        reference = double(past_values=torch.from_numpy(padded),
                           past_values_padding=torch.from_numpy(padding)).last_hidden_state[:, -1].numpy()
    off_shifted, off_unshifted = np.abs(shifted - reference).max(), np.abs(unshifted - reference).max()
    assert off_shifted < off_unshifted and off_shifted <= SHIFT_ROUNDING, (off_shifted, off_unshifted)


@pytest.mark.weights
def test_the_poolings_differ():
    last, mean = _build("last"), _build("mean")
    values, mask = _windows(1)
    assert not np.allclose(last.embed(values, mask, batch_size=1), mean.embed(values, mask, batch_size=1))


class _StubDecoder:
    """Stands in for the decoder: each patch's state is its index, and NaN at a patch that is padding throughout."""

    def __call__(self, *, past_values, past_values_padding):
        import torch

        n, length = past_values.shape
        index = torch.arange(length // timesfm.PATCH, dtype=torch.float32).repeat(n, 1)
        padded = past_values_padding.reshape(n, -1, timesfm.PATCH)[..., -1].bool()
        states = torch.where(padded, torch.full_like(index, float("nan")), index)
        return types.SimpleNamespace(last_hidden_state=states.unsqueeze(-1).expand(n, -1, 1280))


def test_mean_averages_the_patches_the_model_reads_and_never_a_padded_one():
    """``mean`` selects the patches whose last slot is not padding (the model's own rule), so a padded patch's state
    never enters the sum, whatever it holds: here NaN. 70 slots are padded at the front to 96, three patches; with
    the first 40 unobserved, patches 0 and 1 are padding throughout and patch 2, partly padded, is read (the model
    attends to it)."""
    pytest.importorskip("torch")
    embedder = timesfm.TimesFm25Embedder(n_channels=1, epochs_per_day=10, window_len=7, pooling="mean",
                                         gap_fill="linear")
    embedder._model, embedder._device = _StubDecoder(), "cpu"
    series = np.ones((1, 1, 70), dtype=np.float32)
    observed = np.ones(series.shape, dtype=bool)
    observed[..., :40] = False
    vector = embedder._embed_batch(series, observed)
    # The 26 + 40 leading slots pad patches 0 and 1 whole (their last slots, 31 and 63, are padding): the mean is 2.
    np.testing.assert_array_equal(vector, np.full((1, 1280), 2.0, dtype=np.float32))
    observed[..., :40] = True  # nothing unobserved: 26 slots of front padding, patch 0 partly padded, all three read
    np.testing.assert_array_equal(embedder._embed_batch(series, observed), np.full((1, 1280), 1.0, dtype=np.float32))


@pytest.mark.weights
def test_a_measure_s_units_do_not_change_timesfm_s_numbers():
    """``RESCALES_INPUT``, held to the model: each patch is standardised by the running mean and spread of what came
    before it, so heart rate as ``x * 60 + 5`` gives the same vector, to rounding."""
    embedder = _build("last")
    values, mask = _windows(2)
    other = values.copy()
    other[..., 1] = other[..., 1] * 60 + 5
    np.testing.assert_allclose(embedder.embed(values, mask, batch_size=2),
                               embedder.embed(other, mask, batch_size=2), rtol=1e-3, atol=2e-4)


@pytest.mark.weights
def test_the_decoder_loads_whole_from_the_forecasting_checkpoint_in_float32_with_no_network(monkeypatch):
    """Every decoder weight is in the forecasting checkpoint (``_load`` refuses a missing one); the forecast heads are
    left out; nothing is fetched."""
    _skip_unless_runnable()
    import torch

    reached: list[str] = []  # recorded as well as refused, so a library catching the refusal cannot hide a call

    def refusing(name: str):
        def refuse(*args, **kwargs):
            reached.append(name)
            raise AssertionError(f"the network was reached: {name}")
        return refuse

    monkeypatch.setattr(socket.socket, "connect", refusing("socket.connect"))
    monkeypatch.setattr(socket, "create_connection", refusing("socket.create_connection"))
    embedder = _build("last")
    values, mask = _windows(1)
    assert np.isfinite(embedder.embed(values, mask, batch_size=1)).all()
    assert reached == []
    network = embedder._model
    assert {p.dtype for p in network.parameters()} == {torch.float32}
    assert not any(name.startswith("output_projection") for name, _ in network.named_parameters())
    assert sum(p.numel() for p in network.parameters()) == 198_521_280


@pytest.mark.weights
def test_timesfm_reads_a_week_at_one_value_a_minute_whole():
    """10,080 values per channel, within TimesFM's context of 16,384."""
    embedder = _build("last", window_len=7, epochs_per_day=1440, n_channels=1)
    rng = np.random.default_rng(5)
    minutes = np.arange(7 * 1440)
    hr = 65 + 12 * np.sin(2 * np.pi * minutes / 1440 + rng.uniform(0, 2 * np.pi, size=(2, 1)))
    values = (hr + rng.normal(0, 3, size=hr.shape)).reshape(2, 7, 1440, 1).astype(np.float32)
    mask = np.ones(values.shape, dtype=bool)
    mask[0, 3, 100:400, 0] = False
    out = embedder.embed(values, mask, batch_size=2)
    assert out.shape == (2, 1280) and np.isfinite(out).all() and not np.allclose(out[0], out[1])


def _loading(monkeypatch, *, info=None, config=None, fails=False):
    """``_load`` with the decoder's ``from_pretrained`` replaced: it returns a stub network and the loading report
    given, or raises; and with transformers' verbosity set to a value ``_load`` must give back."""
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from transformers.utils import logging as hf_logging

    shape = dict(patch_length=timesfm.PATCH, context_length=timesfm.CONTEXT_LENGTH, hidden_size=1280)
    network = types.SimpleNamespace(config=types.SimpleNamespace(**(shape | (config or {}))))
    network.to = lambda device: network
    network.eval = lambda: network
    report = {"missing_keys": [], "mismatched_keys": [], "unexpected_keys": []} | (info or {})

    def from_pretrained(*args, **kwargs):
        assert kwargs.get("output_loading_info") is True and hf_logging.get_verbosity() == hf_logging.ERROR
        if fails:
            raise OSError("no checkpoint here")
        return network, report

    monkeypatch.setattr(transformers.TimesFm2_5Model, "from_pretrained", from_pretrained)
    hf_logging.set_verbosity_info()
    embedder = timesfm.TimesFm25Embedder(n_channels=1, epochs_per_day=24, window_len=7, pooling="last",
                                         gap_fill="linear")
    try:
        return embedder._load(pathlib.Path("unused"), "cpu")
    finally:
        restored = hf_logging.get_verbosity()
        hf_logging.set_verbosity_warning()
        assert restored == hf_logging.INFO, "transformers' verbosity was not given back"


def test_load_refuses_a_checkpoint_missing_a_decoder_weight_and_gives_the_verbosity_back(monkeypatch):
    with pytest.raises(RuntimeError, match="lacks part of TimesFM's decoder"):
        _loading(monkeypatch, info={"missing_keys": ["model.layers.0.attn.q.weight"]})


def test_load_refuses_a_mismatched_weight(monkeypatch):
    with pytest.raises(RuntimeError, match="lacks part of TimesFM's decoder"):
        _loading(monkeypatch, info={"mismatched_keys": [("model.layers.0.attn.q.weight", (1, 2), (2, 1))]})


@pytest.mark.parametrize("config", ({"patch_length": 16}, {"context_length": 2048}, {"hidden_size": 640}))
def test_load_refuses_a_checkpoint_of_another_shape(monkeypatch, config):
    with pytest.raises(RuntimeError, match="not the one this adapter was written for"):
        _loading(monkeypatch, config=config)


def test_load_accepts_the_forecast_heads_left_out_and_gives_the_verbosity_back_when_loading_fails(monkeypatch):
    """The heads are reported as unexpected keys and accepted; a load that raises still restores the verbosity."""
    assert _loading(monkeypatch, info={"unexpected_keys": ["output_projection_point.weight"]}) is not None
    with pytest.raises(OSError, match="no checkpoint here"):
        _loading(monkeypatch, fails=True)
