"""What the two objectives may and may not score, and what a model may and may not see."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from riseup.models import objectives  # noqa: E402
from riseup.models import registry  # noqa: E402
from tests.models import _helpers  # noqa: E402

CPU = torch.device("cpu")


def _batch(n=4, days=3, per_day=24, channels=2, seed=0):
    generator = torch.Generator().manual_seed(seed)
    values = torch.rand(n, days, per_day, channels, generator=generator) * 100
    mask = torch.rand(n, days, per_day, channels, generator=generator) > 0.3
    values = torch.where(mask, values, torch.full_like(values, float("nan")))
    return {"values": values, "mask": mask, "participant_id": [f"p{i}" for i in range(n)]}


def _model(key):
    torch.manual_seed(0)
    return registry.MODELS.build(
        key, n_channels=2, epochs_per_day=24, window_len=3, d_model=16, n_heads=2, n_layers=1,
        dropout=0.0,
    ).eval()


def test_prepare_fills_nan_and_keeps_the_record_of_what_it_filled():
    batch = _batch()
    values, observed = objectives.prepare(batch, _helpers.TRANSFORM, CPU)
    assert values.shape == observed.shape == (4, 72, 2)
    assert torch.isfinite(values).all()
    assert torch.equal(observed, batch["mask"].flatten(1, 2))
    assert (values[~observed] == 0).all()


@pytest.mark.parametrize("model, objective", _helpers.PAIRS)
def test_a_position_nothing_was_observed_at_is_never_scored(model, objective):
    """Whatever sits under mask=False -- NaN, zero, a wild number -- the loss is the same."""
    net, step = _model(model), registry.OBJECTIVES.build(objective).step
    batch = _batch()
    poisoned = dict(batch, values=torch.where(batch["mask"], batch["values"], torch.tensor(1e6)))

    def loss(b):
        return step(net, b, _helpers.TRANSFORM, device=CPU,
                    generator=torch.Generator().manual_seed(3)).loss

    assert torch.equal(loss(batch), loss(poisoned))


def test_the_causal_model_sees_nothing_of_the_future():
    """Perturb slots after t, and outputs up to t must not move."""
    net = _model("causal_transformer")
    values, observed = objectives.prepare(_batch(), _helpers.TRANSFORM, CPU)
    cut = 30
    changed = values.clone()
    changed[:, cut + 1 :] += 5.0
    flipped = observed.clone()
    flipped[:, cut + 1 :] = ~flipped[:, cut + 1 :]
    with torch.no_grad():
        before, after = net(values, observed), net(changed, flipped)
    assert torch.allclose(before[:, : cut + 1], after[:, : cut + 1], atol=1e-6)
    assert not torch.allclose(before[:, cut + 1 :], after[:, cut + 1 :], atol=1e-6)


def test_the_masked_encoder_cannot_see_what_was_hidden_from_it():
    net = _model("masked_encoder")
    values, observed = objectives.prepare(_batch(), _helpers.TRANSFORM, CPU)
    hidden = torch.zeros(values.shape[:2], dtype=torch.bool)
    hidden[:, 10:20] = True
    changed = values.clone()
    changed[:, 10:20] += 7.0
    with torch.no_grad():
        assert torch.allclose(net(values, observed, hidden), net(changed, observed, hidden), atol=1e-6)


def test_only_observed_slots_are_hidden_and_only_hidden_slots_are_scored():
    objective = objectives.MaskedReconstruction(mask_ratio=0.5)
    _, observed = objectives.prepare(_batch(), _helpers.TRANSFORM, CPU)
    observed[:, :12] = False  # a stretch nothing was observed in
    hidden = objective.draw_hidden(observed, torch.Generator().manual_seed(1))
    assert not hidden[:, :12].any()
    assert 0.3 < hidden[:, 12:].float().mean() < 0.7

    output = objective.step(_model("masked_encoder"), _batch(), _helpers.TRANSFORM, device=CPU,
                            generator=torch.Generator().manual_seed(1))
    assert 0 < int(output.n_scored) < int(_batch()["mask"].sum())


def test_the_reference_scalar_is_the_trivial_predictors_error():
    batch = _batch()
    values, observed = objectives.prepare(batch, _helpers.TRANSFORM, CPU)
    output = objectives.NextToken().step(_model("causal_transformer"), batch, _helpers.TRANSFORM, device=CPU)
    both = observed[:, 1:] & observed[:, :-1]
    persistence = (((values[:, :-1] - values[:, 1:]) ** 2) * both).sum() / both.sum()
    assert output.scalars["reference_mse"].item() == pytest.approx(persistence.item(), rel=1e-5)
    assert set(output.scalars) >= {"loss", "mse", "mse_steps", "mae_hr_avg", "reference_mse"}


@pytest.mark.parametrize("model, objective", _helpers.PAIRS)
def test_every_objective_names_one_surprise_per_window_and_nan_where_nothing_was_scored(
    model, objective
):
    """The seam ``predict`` writes from: a value per window, never a zero for a
    window with nothing scored."""
    net, built = _model(model), registry.OBJECTIVES.build(objective)
    batch = _batch()
    batch["mask"][1] = False  # window 1: nothing observed at all
    output = built.step(net, batch, _helpers.TRANSFORM, device=CPU,
                        generator=torch.Generator().manual_seed(3))
    assert built.outputs == ("surprise",) and built.output_kind == "error"
    surprise = output.per_window["surprise"]
    assert surprise.shape == (4,) and not surprise.requires_grad
    assert torch.isnan(surprise[1]) and torch.isfinite(surprise[[0, 2, 3]]).all()
    assert (surprise[[0, 2, 3]] >= 0).all()
    # The batch loss is the scored-weighted mean of the per-window means.
    assert output.loss.item() > 0


@pytest.mark.parametrize("kwargs", [{"mask_ratio": 0.0}, {"mask_ratio": 1.0}, {"loss": "nonsense"}])
def test_an_incoherent_objective_is_refused(kwargs):
    with pytest.raises(ValueError):
        objectives.MaskedReconstruction(**kwargs)


def test_a_window_longer_than_the_position_table_is_refused():
    net = registry.MODELS.build("causal_transformer", n_channels=2, epochs_per_day=5, window_len=2)
    with pytest.raises(ValueError, match="max_tokens"):
        net(torch.zeros(1, 11, 2), torch.ones(1, 11, 2, dtype=torch.bool))


def test_every_loss_computes_its_own_error_not_the_fallthrough():
    """``_error`` treats any loss it does not name as Huber, so a name added to ``LOSSES``
    without its own branch would train as Huber, and the objectives' ``loss in LOSSES`` check
    would let it through. Each loss is held to a hand-computed value where they disagree."""
    prediction, target = torch.tensor([3.0]), torch.tensor([0.0])  # beyond Huber's delta of 1
    expected = {"mse": 9.0, "huber": 2.5}

    assert set(objectives.LOSSES) == set(expected)
    for loss in objectives.LOSSES:
        assert float(objectives._error(prediction, target, loss)) == pytest.approx(expected[loss]), loss
