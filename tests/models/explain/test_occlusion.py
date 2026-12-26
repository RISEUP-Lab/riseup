"""Block occlusion for the array networks.

What it pins, on small networks and made-up arrays:

- a block's value is f(x) minus f(x with the block's mask cleared), for a classifier's probability and a
  regressor's number in the target's units;
- occluding a channel a network never reads gives 0 on every block with something observed, and NaN on a
  block with nothing observed, on a day of whole hours and on one that holds none;
- the rows pass the attributions and importance gates, a channel's importance is the mean absolute value of its
  block, and a block over nothing observed counts 0 there;
- the forward passes made are the count the dry run is given, and the bar runs over the blocks;
- a sequence network is refused, with the reason.
"""

from __future__ import annotations

import dataclasses
import types

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("captum")

from riseup.models import explain  # noqa: E402
from riseup.models.explain import occlusion, tables  # noqa: E402
from tests.models.explain.test_gradients import L, C, _Inputs, _network, _units  # noqa: E402


def _cleared(mask: np.ndarray, kind: str, position: int, channel: int, *, width: int = 1) -> np.ndarray:
    out = mask.copy()
    if kind == "channel":
        out[..., channel] = False
    elif kind == "hour":
        out[:, :, position * width:(position + 1) * width, channel] = False
    else:
        out[:, position, :, channel] = False
    return out


@pytest.mark.parametrize("key, params", [("mlp", {"hidden_dim": 16}), ("cnn", {"n_filters": 8, "n_layers": 2}),
                                         ("mlp_regressor", {"hidden_dim": 16})])
def test_a_blocks_value_is_the_output_minus_the_output_with_its_mask_cleared(key, params):
    inputs, y = _units(n=24)
    regression = key.endswith("_regressor")
    model = _network(key, inputs, y.astype("float64") * 10.0 if regression else y, **params)
    found = occlusion.occlusion(model, inputs, output_kind="regression" if regression else "probability",
                                outputs=["out"], targets=[0 if regression else 1], batch_size=len(inputs))
    assert found.scale == ("target_units" if regression else "probability")

    def output(mask: np.ndarray) -> np.ndarray:
        if regression:
            return model.predict(inputs.values, mask)
        return model.predict_proba(inputs.values, mask)[:, 1]

    full = output(inputs.mask)
    for kind, position, channel in (("channel", 0, 1), ("hour", 5, 0), ("day", 1, 1), ("day", 0, 0)):
        expected = full - output(_cleared(inputs.mask, kind, position, channel))
        got = found.values["out"][kind][:, position, channel]
        seen = found.observed[kind][:, position, channel] > 0
        np.testing.assert_allclose(got[seen], expected[seen], atol=1e-6 * max(1.0, float(np.abs(full).max())))
        assert np.isnan(got[~seen]).all()


class _ReadsChannelZero(torch.nn.Module):
    """A network whose output reads channel 0 alone (its values and its observed flags), never channel 1."""

    def __init__(self, n_inputs: int) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.linear = torch.nn.Linear(2 * n_inputs, 1)

    def forward(self, values, mask):
        observed = torch.where(mask[..., 0], values[..., 0], torch.zeros((), dtype=values.dtype))
        features = torch.cat([observed.flatten(1), mask[..., 0].to(values.dtype).flatten(1)], dim=1)
        return torch.tanh(self.linear(features))


@pytest.mark.parametrize("per_day", [24, 10])
def test_occluding_a_channel_the_network_never_reads_is_zero_where_observed_and_nan_where_not(per_day):
    rng = np.random.default_rng(1)
    n = 12
    values = rng.normal(size=(n, L, per_day, C)).astype("float32")
    mask = rng.random(size=values.shape) > 0.2
    mask[::3, 1, :, 1] = False  # a gap day of channel 1
    mask[:, :, 2, 1] = False    # a slot never recorded on channel 1
    mask[::4, :, :, 1] = False  # units without channel 1 at all
    values[~mask] = 0.0
    start = pd.Timestamp("2031-01-05") + pd.to_timedelta(np.arange(n) * L, unit="D")
    index = pd.DataFrame({"participant_id": [f"kp{i % 4:03d}" for i in range(n)], "window_start": start,
                          "window_end": start + pd.Timedelta(L, "D")})
    inputs = _Inputs(level="unit", values=values, mask=mask, index=index)
    network = _ReadsChannelZero(L * per_day).eval()
    model = types.SimpleNamespace(network_=network, device_="cpu", batch_size=5, target_sd_=2.0, target_mean_=1.0)
    found = occlusion.occlusion(model, inputs, output_kind="regression", outputs=["prediction"], targets=[0])
    hours = 24 if per_day == 24 else per_day
    assert found.values["prediction"]["hour"].shape == (n, hours, C)
    for kind in occlusion.BLOCKS:
        ignored = found.values["prediction"][kind][..., 1]
        seen = found.observed[kind][..., 1] > 0
        assert (ignored[seen] == 0.0).all()
        assert np.isnan(ignored[~seen]).all() and (~seen).any()
        read = found.values["prediction"][kind][..., 0]
        assert np.isfinite(read[found.observed[kind][..., 0] > 0]).all()
    rows = occlusion.unit_rows(found, inputs)
    tables.assert_attributions(rows)
    assert set(rows["method"]) == {"occlusion"} and set(rows["axis"]) == set(occlusion.BLOCKS)
    assert rows.loc[rows["axis"] == "hour", "position"].max() == hours - 1
    assert rows.loc[rows["axis"] == "day", "position"].max() == L - 1
    assert rows.loc[rows["axis"] == "channel", "position"].isna().all()
    unobserved = rows["n_observed"] == 0
    assert rows.loc[unobserved, "value"].isna().all() and unobserved.any()
    importance = occlusion.mean_abs_rows(found, inputs, n_people=4, round_="2")
    tables.assert_importance(pd.concat([importance, importance.assign(round="all")], ignore_index=True)
                             .astype(tables.IMPORTANCE_DTYPES))
    by_channel = importance.set_index("input")["value"]
    assert by_channel["hr_avg"] == 0.0  # channel 1: never read, and a unit without it counts 0
    expected = np.abs(found.values["prediction"]["channel"][:, 0, 0]).mean()
    assert by_channel["steps"] == pytest.approx(expected) and by_channel["steps"] > 0
    assert set(importance["round"]) == {"2"} and (importance["n_units"] == n).all()


def test_the_forward_passes_are_the_count_the_dry_run_is_given_and_the_bar_runs_over_the_blocks(monkeypatch):
    bars = []

    class Recording:
        def __init__(self, *, total, desc, unit, disable):
            self.total, self.done = total, 0
            bars.append(self)

        def update(self, n):
            self.done += n

        def close(self):
            pass

    monkeypatch.setattr(occlusion, "tqdm", Recording)
    inputs, y = _units(n=10, seed=3)
    model = _network("mlp", inputs, y, hidden_dim=8)
    found = occlusion.occlusion(model, inputs, output_kind="probability", outputs=["unwell"], targets=[1],
                                batch_size=4, progress=True)
    per_day = inputs.values.shape[2]
    assert found.n_forwards == occlusion.forward_passes(10, n_channels=C, epochs_per_day=per_day, window_len=L)
    assert found.n_forwards == 10 * (3 + C * (1 + 24 + L))
    (bar,) = bars
    assert bar.total == bar.done == 3 * C * (1 + 24 + L)  # three batches, each over every block


def test_a_sequence_network_is_refused_with_the_reason():
    inputs, _ = _units(n=6)
    sequences = dataclasses.replace(inputs, level="sequence")
    with pytest.raises(explain.ExplainRefused, match="sequence network.*span"):
        occlusion.occlusion(types.SimpleNamespace(), sequences, output_kind="probability", outputs=["unwell"],
                            targets=[1])
    with pytest.raises(explain.ExplainRefused, match="outputs"):
        occlusion.occlusion(types.SimpleNamespace(), inputs, output_kind="score", outputs=["unwell"], targets=[1])
