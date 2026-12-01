"""The controls: the dummy floor and the seasonal-naive forecaster.

Each can be wrong in a way that still produces a falling loss curve, so what
is pinned is what each *claims*: the dummy predicts one mean everywhere, and
``seasonal_naive`` really is same-weekday-last-week, so a skill score against
it means what it says.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from riseup.models import objectives  # noqa: E402
from riseup.models import registry  # noqa: E402
from tests.models import _helpers  # noqa: E402

CPU = torch.device("cpu")
PER_DAY = 24


def _build(key, *, window_len=7, **params):
    return registry.MODELS.build(
        key, n_channels=2, epochs_per_day=PER_DAY, window_len=window_len, **params
    )


def _days(n_days: int, batch: int = 1) -> torch.Tensor:
    """Slot values equal to the day index, so where a forecast came from is legible."""
    return (
        torch.arange(n_days, dtype=torch.float32)
        .repeat_interleave(PER_DAY)
        .reshape(1, n_days * PER_DAY, 1)
        .expand(batch, -1, 2)
        .clone()
    )


# --- the dummy --------------------------------------------------------------------


@pytest.mark.parametrize("hidden", [None, "some"])
def test_the_dummy_predicts_its_mean_at_every_slot_whatever_was_observed_or_hidden(hidden):
    net = _build("dummy")
    with torch.no_grad():
        net.channel_mean.copy_(torch.tensor([0.5, -2.0]))
    values = torch.randn(3, 168, 2)
    observed = torch.rand(3, 168, 2) > 0.5
    mask = torch.rand(3, 168) > 0.5 if hidden else None
    out = net(values, observed, mask)
    assert out.shape == (3, 168, 2)
    assert torch.equal(out[..., 0], torch.full((3, 168), 0.5))
    assert torch.equal(out[..., 1], torch.full((3, 168), -2.0))
    assert net.forecast(values, observed, 24).shape == (3, 24, 2)


def test_the_dummy_learns_the_mean_and_nothing_else():
    """Its one parameter per channel moves toward the target mean under the loss."""
    net = _build("dummy")
    optimiser = torch.optim.SGD(net.parameters(), lr=0.5)
    target = torch.zeros(4, 167, 2)
    target[..., 0], target[..., 1] = 1.0, -1.0
    for _ in range(50):
        loss = ((net(target, torch.ones_like(target, dtype=torch.bool))[:, :167] - target) ** 2).mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    assert net.channel_mean.detach().tolist() == pytest.approx([1.0, -1.0], abs=1e-3)
    assert sum(p.numel() for p in net.parameters()) == 2


# --- the seasonal control ---------------------------------------------------------


def test_seasonal_naive_predicts_the_same_weekday_a_week_earlier():
    """The control has to be what it claims, or the skill score means nothing.

    Day d of the window carries the constant d, so a 7-day window forecasting
    day 7 must return day 0 -- seven days earlier, the same weekday.
    """
    net = _build("seasonal_naive")
    values = _days(7)
    out = net.forecast(values, torch.ones_like(values, dtype=torch.bool), PER_DAY)
    assert out.shape == (1, PER_DAY, 2)
    assert torch.equal(out, torch.zeros_like(out))


def test_seasonal_naive_takes_consecutive_days_for_a_multi_day_horizon():
    """Day 9 comes from day 2, not from day 1 again.

    Repeating one reference day would make the control *worse* than it should
    be, which flatters every model scored against it.
    """
    net = _build("seasonal_naive")
    values = _days(7)
    out = net.forecast(values, torch.ones_like(values, dtype=torch.bool), 3 * PER_DAY)
    assert out[0, ::PER_DAY, 0].tolist() == [0.0, 1.0, 2.0]


def test_seasonal_naive_holds_the_last_slot_when_the_window_is_shorter_than_a_period():
    """No same-weekday reference exists, so it degrades to persistence, not zero."""
    net = _build("seasonal_naive", window_len=2)
    values = _days(2)
    out = net.forecast(values, torch.ones_like(values, dtype=torch.bool), 3 * PER_DAY)
    assert out[0, ::PER_DAY, 0].tolist() == [0.0, 1.0, 1.0]


def test_seasonal_naive_honours_its_period():
    net = _build("seasonal_naive", period_days=2)
    values = _days(7)
    out = net.forecast(values, torch.ones_like(values, dtype=torch.bool), PER_DAY)
    assert out[0, 0, 0].item() == 5.0  # day 7 from day 5, two days earlier
    with pytest.raises(ValueError, match="period_days"):
        _build("seasonal_naive", period_days=0)


def test_the_control_still_backpropagates_so_it_runs_through_the_same_loop():
    net = _build("seasonal_naive")
    values = _days(7, batch=2)
    out = net.forecast(values, torch.ones_like(values, dtype=torch.bool), PER_DAY)
    out.square().mean().backward()  # would raise if nothing in the graph required grad
    assert net._unused.grad is not None and net._unused.grad.item() == 0.0


def test_the_control_forecasts_and_only_forecasts():
    """Registered under ``forecast`` alone: within a window there is no same-weekday
    reference, and reconstructing the window by itself would score zero."""
    assert registry.MODELS.get("seasonal_naive").spec.objectives == ("forecast",)
    assert registry.capability(objective="next_token")["seasonal_naive"] == "input_contract"
    assert registry.capability(objective="forecast")["seasonal_naive"] is None
    net = _build("seasonal_naive")
    with pytest.raises(NotImplementedError):
        net(torch.zeros(1, 168, 2), torch.ones(1, 168, 2, dtype=torch.bool))


# --- through the objective ---------------------------------------------------------


def _forecast_batch(n=4, days=3, horizon=1, seed=0):
    generator = torch.Generator().manual_seed(seed)
    values = torch.rand(n, days, PER_DAY, 2, generator=generator) * 100
    mask = torch.rand(n, days, PER_DAY, 2, generator=generator) > 0.3
    target = torch.rand(n, horizon, PER_DAY, 2, generator=generator) * 100
    target_mask = torch.rand(n, horizon, PER_DAY, 2, generator=generator) > 0.3
    return {
        "values": torch.where(mask, values, torch.full_like(values, float("nan"))),
        "mask": mask,
        "target_values": torch.where(target_mask, target, torch.full_like(target, float("nan"))),
        "target_mask": target_mask,
        "participant_id": [f"p{i}" for i in range(n)],
    }


@pytest.mark.parametrize("key", ["dummy", "seasonal_naive"])
def test_a_control_steps_through_the_forecast_objective(key):
    net = _build(key, window_len=3)
    output = objectives.Forecast().step(net, _forecast_batch(), _helpers.TRANSFORM, device=CPU)
    assert torch.isfinite(output.loss) and output.loss.requires_grad
    assert int(output.n_scored) == int(_forecast_batch()["target_mask"].sum())
    assert {"loss", "mse", "reference_mse", "mse_steps", "mae_hr_avg"} <= set(output.scalars)


def test_a_target_position_nothing_was_observed_at_is_never_scored():
    batch = _forecast_batch()
    poisoned = dict(
        batch,
        target_values=torch.where(batch["target_mask"], batch["target_values"], torch.tensor(1e6)),
    )
    net = _build("seasonal_naive", window_len=3)
    step = objectives.Forecast().step
    assert torch.equal(
        step(net, batch, _helpers.TRANSFORM, device=CPU).loss,
        step(net, poisoned, _helpers.TRANSFORM, device=CPU).loss,
    )


def test_the_forecast_reference_is_persistence_at_one_horizon():
    """The last horizon's worth of the window, offered as the forecast -- yesterday."""
    batch = _forecast_batch()
    values, observed = objectives.prepare(batch, _helpers.TRANSFORM, CPU)
    target, scored = objectives.prepare_target(batch, _helpers.TRANSFORM, CPU)
    output = objectives.Forecast().step(_build("dummy", window_len=3), batch, _helpers.TRANSFORM, device=CPU)
    both = scored & observed[:, -PER_DAY:]
    persistence = (((values[:, -PER_DAY:] - target) ** 2) * both).sum() / both.sum()
    assert output.scalars["reference_mse"].item() == pytest.approx(persistence.item(), rel=1e-5)


def test_forecasting_without_a_target_is_refused_rather_than_guessed():
    batch = _forecast_batch()
    del batch["target_values"], batch["target_mask"]
    with pytest.raises(KeyError, match="target_values"):
        objectives.Forecast().step(_build("dummy", window_len=3), batch, _helpers.TRANSFORM, device=CPU)


def test_a_backbone_without_a_forecast_method_is_refused_by_name():
    net = registry.MODELS.build(
        "causal_transformer", n_channels=2, epochs_per_day=PER_DAY, window_len=3, d_model=16,
        n_heads=2, n_layers=1,
    )
    with pytest.raises(TypeError, match="CausalTransformer has no forecast"):
        objectives.Forecast().step(net, _forecast_batch(), _helpers.TRANSFORM, device=CPU)
    assert registry.capability(objective="forecast")["causal_transformer"] == "input_contract"


@pytest.mark.parametrize("model, objective", _helpers.CONTROL_PAIRS)
def test_every_control_pair_is_declared_and_buildable(model, objective):
    entry = registry.MODELS.get(model)
    assert objective in entry.spec.objectives
    assert registry.check_fit(entry, objective=objective) is None
    _build(model)
