"""Parameter groups and step-based schedules."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from riseup.models import registry  # noqa: E402
from riseup.models.train import optim  # noqa: E402
from riseup.models.train import schedule  # noqa: E402


def _model():
    return registry.MODELS.build(
        "masked_encoder", n_channels=2, epochs_per_day=24, window_len=1, d_model=16, n_heads=2,
        n_layers=1,
    )


def test_norms_biases_embeddings_and_tokens_take_no_weight_decay():
    model = _model()
    groups = optim.parameter_groups(model, lr=1e-3, weight_decay=0.1)
    decayed = {id(p) for g in groups if g["weight_decay"] > 0 for p in g["params"]}
    for name, parameter in model.named_parameters():
        expected = parameter.ndim > 1 and "position" not in name and "norm" not in name
        assert (id(parameter) in decayed) == expected, name
    assert id(model.embed.mask_token) not in decayed
    assert sum(len(g["params"]) for g in groups) == len(list(model.parameters()))


def test_a_prefix_multiplier_sets_a_separate_rate_and_zero_freezes():
    model = _model()
    groups = optim.parameter_groups(
        model, lr=1e-3, weight_decay=0.0, lr_multipliers={"embed.": 10.0, "blocks.": 0.0}
    )
    assert sorted({g["lr"] for g in groups}) == pytest.approx([1e-3, 1e-2])
    assert not any(p.requires_grad for p in model.blocks.parameters())
    assert all(p.requires_grad for p in model.head.parameters())


def _rates(scheduler, optimiser, n):
    rates = []
    for _ in range(n):
        rates.append(optimiser.param_groups[0]["lr"])
        optimiser.step()
        scheduler.step()
    return rates


def test_warmup_cosine_rises_then_decays_to_its_floor_by_step():
    optimiser = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    rates = _rates(schedule.warmup_cosine(optimiser, total_steps=100, warmup_fraction=0.1), optimiser, 100)
    assert rates[0] == pytest.approx(0.1) and rates[9] == pytest.approx(1.0)
    assert max(rates) == pytest.approx(1.0)
    assert all(a >= b for a, b in zip(rates[10:], rates[11:]))
    assert rates[-1] < 0.01


def test_constant_holds_the_base_rate_after_warmup():
    optimiser = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=2.0)
    rates = _rates(schedule.constant(optimiser, total_steps=20, warmup_fraction=0.25), optimiser, 20)
    assert rates[5:] == [2.0] * 15 and rates[0] < rates[4] <= 2.0


# --- the training menus' optimisers and epoch schedulers ------------------------------------------------------------


@pytest.mark.parametrize("key, kind", [("adamw", torch.optim.AdamW), ("adam", torch.optim.Adam),
                                       ("sgd", torch.optim.SGD)])
def test_every_optimiser_is_built_through_the_parameter_groups(key, kind):
    """No weight decay on norms, biases and embeddings, under every optimiser: the groups are parameter_groups'."""
    model = _model()
    optimiser = registry.OPTIMISERS.build(key, model=model, lr=1e-3, weight_decay=0.1)
    assert type(optimiser) is kind
    expected = optim.parameter_groups(_model(), lr=1e-3, weight_decay=0.1)
    assert [(g["weight_decay"], g["lr"], len(g["params"])) for g in optimiser.param_groups] == [
        (g["weight_decay"], g["lr"], len(g["params"])) for g in expected]


def test_adam_and_sgd_take_their_own_settings():
    adam = optim.build_adam(_model(), lr=1e-3, weight_decay=0.0, betas=(0.8, 0.99))
    assert adam.defaults["betas"] == (0.8, 0.99)
    sgd = optim.build_sgd(_model(), lr=1e-2, weight_decay=0.0, momentum=0.5, nesterov=True)
    assert sgd.defaults["momentum"] == 0.5 and sgd.defaults["nesterov"] is True
    with pytest.raises(ValueError, match="[Nn]esterov"):
        optim.build_sgd(_model(), lr=1e-2, momentum=0.0, nesterov=True)


def test_pretrainings_optimiser_defaults_are_unchanged():
    """Pre-training's behaviour is frozen: build_adamw keeps its defaults, and adam and sgd share them."""
    import inspect

    defaults = {n: p.default for n, p in inspect.signature(optim.build_adamw).parameters.items() if n != "model"}
    assert defaults == {"lr": 3e-4, "weight_decay": 0.05, "betas": (0.9, 0.95), "lr_multipliers": None}
    adam = {n: p.default for n, p in inspect.signature(optim.build_adam).parameters.items() if n != "model"}
    assert adam == defaults
    sgd = {n: p.default for n, p in inspect.signature(optim.build_sgd).parameters.items() if n != "model"}
    assert {n: sgd[n] for n in ("lr", "weight_decay", "lr_multipliers")} == {
        n: defaults[n] for n in ("lr", "weight_decay", "lr_multipliers")}


def _epoch_rates(scheduler, optimiser, scores):
    """The rate of each epoch, the scheduler stepped once after each (with that epoch's score when it reads one)."""
    rates = []
    for score in scores:
        rates.append(optimiser.param_groups[0]["lr"])
        optimiser.step()
        scheduler.step() if score is None else scheduler.step(score)
    return rates


def test_step_decay_multiplies_the_rate_every_step_epochs_epochs():
    optimiser = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    rates = _epoch_rates(schedule.step_decay(optimiser, step_epochs=3, gamma=0.5), optimiser, [None] * 8)
    assert rates == pytest.approx([1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.25, 0.25])


@pytest.mark.parametrize("greater, scores", [(False, [1.0, 0.9, 0.9, 0.9, 0.9, 0.9]),
                                             (True, [0.5, 0.6, 0.6, 0.6, 0.6, 0.6])])
def test_plateau_lowers_the_rate_once_the_score_stops_improving_in_its_direction(greater, scores):
    """factor 0.5, patience 2: two epochs without improvement are borne, the third lowers the rate."""
    optimiser = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    scheduler = schedule.plateau(optimiser, greater_is_better=greater, factor=0.5, patience=2)
    rates = _epoch_rates(scheduler, optimiser, scores)
    assert rates == pytest.approx([1.0, 1.0, 1.0, 1.0, 1.0, 0.5])


@pytest.mark.parametrize("builder, setting, words", [
    (schedule.step_decay, {"step_epochs": 0, "gamma": 0.1}, "step_epochs"),
    (schedule.step_decay, {"step_epochs": 2, "gamma": 0.0}, "gamma"),
    (schedule.plateau, {"greater_is_better": False, "factor": 1.0, "patience": 2}, "factor"),
    (schedule.plateau, {"greater_is_better": False, "factor": 0.5, "patience": -1}, "patience"),
])
def test_an_epoch_scheduler_refuses_a_setting_outside_its_range(builder, setting, words):
    optimiser = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    with pytest.raises(ValueError, match=words):
        builder(optimiser, **setting)


def test_each_departure_from_a_librarys_default_says_why_in_the_code():
    """Weight decay's exemptions, the plateau's 0.5 and 2 and k-means' stated n_init each carry their reason beside
    the code: the sources for the exemptions, torch's defaults against early stopping, the count recorded."""
    import inspect

    from riseup.models import domains

    optimiser = inspect.getsource(optim)
    for source in ("Trainer.get_decay_parameter_names", "minGPT", "nanoGPT"):
        assert source in optimiser, source
    settings = inspect.getsource(domains)
    assert "not torch's ReduceLROnPlateau defaults (factor 0.1, patience 10)" in settings
    assert "early stopping's patience of 5" in settings
    assert "never scikit-learn's default \"auto\"" in settings
    training = domains.MLP.model_fields
    assert (training["plateau_factor"].default, training["plateau_patience"].default, training["patience"].default) == (
        0.5, 2, 5)
