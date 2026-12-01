"""Integrated gradients for the array networks.

What it pins, on small networks fitted on made-up arrays:

- completeness: a unit's attributions add up to its output minus the baseline's output (zero in the
  standardised space, the mask unchanged), within a tolerance that shrinks as ``n_steps`` grows --
  a classifier's probability and a regressor's number in the target's units, at the unit level and
  the sequence level;
- a masked slot gets exactly no attribution, and a cell of the per-unit sums with no observed slot is
  NaN, never a zero (the gate holds it);
- the per-unit sums by channel, hour and day add up to the same total, and a person's day-by-hour map
  is the mean of their units';
- a missing ``captum`` is a refusal naming the extra.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("captum")

from riseup.models import explain, registry  # noqa: E402
from riseup.models.explain import gradients, tables  # noqa: E402

L, E, C = 2, 24, 2


@dataclasses.dataclass(frozen=True)
class _Inputs:
    """What ``gradients`` reads of ``data.arrays.ArrayInputs``."""

    level: str
    values: np.ndarray
    mask: np.ndarray
    index: pd.DataFrame
    channels: tuple[str, ...] = ("steps", "hr_avg")
    unit_mask: np.ndarray | None = None
    day_offset: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.values)


def _units(n: int = 48, *, seed: int = 0, gap_day: bool = True) -> tuple[_Inputs, np.ndarray]:
    rng = np.random.default_rng(seed)
    values = rng.normal(size=(n, L, E, C)).astype("float32")
    mask = rng.random(size=values.shape) > 0.15
    if gap_day:
        mask[::4, 1] = False  # a gap day in every fourth unit
    values[~mask] = 0.0
    y = (values[..., 0].mean(axis=(1, 2)) > 0).astype("int64")
    start = pd.Timestamp("2031-01-05") + pd.to_timedelta(np.arange(n) * L, unit="D")
    index = pd.DataFrame({"participant_id": [f"kp{i % 6:03d}" for i in range(n)], "window_start": start,
                          "window_end": start + pd.Timedelta(L, "D")})
    return _Inputs(level="unit", values=values, mask=mask, index=index), y


def _network(key: str, inputs: _Inputs, y, **params):
    torch.set_num_threads(2)
    model = registry.MODELS.build(key, n_channels=C, epochs_per_day=E, window_len=L, **params)
    extra = {} if inputs.level == "unit" else {"unit_mask": inputs.unit_mask, "day_offset": inputs.day_offset}
    if key.endswith("_regressor"):
        return model.fit(inputs.values, inputs.mask, y, device="cpu", seed=0, max_epochs=3, **extra)
    return model.fit(inputs.values, inputs.mask, np.where(y == 1, "unwell", "well"), device="cpu", seed=0,
                     max_epochs=3, classes=["well", "unwell"], **extra)


def _output(model, inputs: _Inputs, values: np.ndarray) -> np.ndarray:
    extra = {} if inputs.level == "unit" else {"unit_mask": inputs.unit_mask, "day_offset": inputs.day_offset}
    if hasattr(model, "predict_proba"):
        return model.predict_proba(values, inputs.mask, **extra)[:, 1]
    return model.predict(values, inputs.mask, **extra)


@pytest.mark.parametrize("key, params", [("mlp", {"hidden_dim": 16}), ("cnn", {"n_filters": 8, "n_layers": 2}),
                                         ("mlp_regressor", {"hidden_dim": 16})])
def test_a_units_attributions_add_up_to_its_output_minus_the_baselines(key, params):
    inputs, y = _units()
    regression = key.endswith("_regressor")
    model = _network(key, inputs, y.astype("float64") * 10.0 if regression else y, **params)
    kind = "regression" if regression else "probability"
    found = gradients.integrated_gradients(model, inputs, output_kind=kind, outputs=["out"],
                                           targets=[0 if regression else 1], n_steps=64)
    total = found.values["out"].sum(axis=(1, 2, 3))
    gap = _output(model, inputs, inputs.values) - _output(model, inputs, np.zeros_like(inputs.values))
    np.testing.assert_allclose(total, gap, atol=1e-3 * max(1.0, float(np.abs(gap).max())))
    assert found.delta < 1e-3 * max(1.0, float(np.abs(gap).max()))
    assert found.scale == ("target_units" if regression else "probability")


def test_the_completeness_error_falls_as_the_steps_grow():
    inputs, y = _units(seed=1)
    model = _network("cnn", inputs, y, n_filters=8, n_layers=2)
    coarse = gradients.integrated_gradients(model, inputs, output_kind="probability", outputs=["unwell"],
                                            targets=[1], n_steps=2)
    fine = gradients.integrated_gradients(model, inputs, output_kind="probability", outputs=["unwell"],
                                          targets=[1], n_steps=128)
    assert fine.delta < coarse.delta


def test_a_masked_slot_gets_no_attribution_and_a_cell_with_none_observed_is_nan():
    inputs, y = _units(seed=2)
    model = _network("mlp", inputs, y, hidden_dim=16)
    found = gradients.integrated_gradients(model, inputs, output_kind="probability", outputs=["unwell"],
                                           targets=[1], n_steps=16)
    assert (found.values["unwell"][~inputs.mask] == 0.0).all()
    rows = gradients.unit_rows(found, inputs)
    tables.assert_attributions(rows)
    gap_days = rows.loc[(rows["axis"] == "day") & (rows["position"] == 1)]
    unobserved = gap_days["n_observed"] == 0
    assert unobserved.sum() == 2 * len(range(0, len(inputs), 4))  # every fourth unit's day 1, both channels
    assert gap_days.loc[unobserved, "value"].isna().all()
    assert gap_days.loc[~unobserved, "value"].notna().all()


def test_the_sums_by_channel_hour_and_day_agree_and_a_persons_map_is_the_mean_of_their_units():
    inputs, y = _units(seed=3, gap_day=False)
    model = _network("mlp", inputs, y, hidden_dim=16)
    found = gradients.integrated_gradients(model, inputs, output_kind="probability", outputs=["unwell"],
                                           targets=[1], n_steps=16)
    rows = gradients.unit_rows(found, inputs)
    key = ["participant_id", "window_start", "input"]
    by = {axis: rows.loc[rows["axis"] == axis].groupby(key)["value"].sum() for axis in ("channel", "hour", "day")}
    np.testing.assert_allclose(by["hour"].sort_index(), by["channel"].sort_index(), atol=1e-9)
    np.testing.assert_allclose(by["day"].sort_index(), by["channel"].sort_index(), atol=1e-9)
    maps = gradients.person_rows(found, inputs)
    tables.assert_attributions(maps)
    person = "kp000"
    mine = np.flatnonzero(inputs.index["participant_id"] == person)
    expected = found.values["unwell"][mine, 1, 5, 0].mean()  # day 1, hour 5, steps
    cell = maps.loc[(maps["participant_id"] == person) & (maps["input"] == "steps") & (maps["position"] == 1 * 24 + 5)]
    assert float(cell["value"].iloc[0]) == pytest.approx(expected)
    importance = gradients.mean_abs_rows(found, inputs, n_people=6)
    tables.assert_importance(importance)
    assert set(importance["input"]) == {"steps", "hr_avg"}


def test_a_sequence_models_attributions_add_up_too():
    inputs, y = _units(n=24, seed=4, gap_day=False)
    n, max_units = 8, 3
    values = inputs.values.reshape(n, max_units, L, E, C)
    mask = inputs.mask.reshape(n, max_units, L, E, C)
    unit_mask = np.ones((n, max_units), dtype=bool)
    unit_mask[::2, 2] = False
    values = np.where(unit_mask[:, :, None, None, None], values, 0.0).astype("float32")
    mask = mask & unit_mask[:, :, None, None, None]
    index = inputs.index.iloc[::max_units].reset_index(drop=True)
    sequences = _Inputs(level="sequence", values=values, mask=mask, index=index, unit_mask=unit_mask,
                        day_offset=np.tile(np.arange(max_units) * L, (n, 1)).astype("int64"))
    labels = y.reshape(n, max_units)[:, 0]
    labels[:2] = [0, 1]
    model = _network("seq_lstm", sequences, labels, trunk_filters=4, trunk_layers=1, d_model=8, seq_layers=1)
    found = gradients.integrated_gradients(model, sequences, output_kind="probability", outputs=["unwell"],
                                           targets=[1], n_steps=64)
    gap = _output(model, sequences, values) - _output(model, sequences, np.zeros_like(values))
    np.testing.assert_allclose(found.values["unwell"].sum(axis=(1, 2, 3, 4)), gap, atol=1e-3)
    rows = gradients.unit_rows(found, sequences)
    tables.assert_attributions(rows)


def test_a_missing_captum_is_a_refusal_naming_the_extra(monkeypatch):
    import builtins

    real = builtins.__import__

    def without_captum(name, *args, **kwargs):
        if name.startswith("captum"):
            raise ImportError("no captum")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_captum)
    monkeypatch.setattr("importlib.import_module", lambda name: without_captum(name))
    with pytest.raises(explain.ExplainRefused, match=r"riseup\[explain\]"):
        explain.require("captum.attr")
