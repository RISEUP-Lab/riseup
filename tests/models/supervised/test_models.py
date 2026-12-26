"""The supervised array models: shapes, masking, weights, early stopping, seeding, learning.

All on made-up arrays whose right answers are known, so no data root is needed.
Torch is held to two CPU threads: other work shares the machine.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sklearn.metrics import roc_auc_score  # noqa: E402

from riseup.models import registry  # noqa: E402
from riseup.models.supervised import base  # noqa: E402
from riseup.models.train import losses  # noqa: E402

UNIT_MODELS = ["mlp", "cnn", "lstm", "transformer"]
SEQUENCE_MODELS = ["seq_lstm", "seq_transformer"]
ALL_MODELS = UNIT_MODELS + SEQUENCE_MODELS
L, E, C = 2, 24, 2

#: Small sizes, so a fit takes a second.
SMALL = {
    "mlp": {"hidden_dim": 16},
    "cnn": {"n_filters": 8, "n_layers": 2},
    "lstm": {"hidden_dim": 16},
    "transformer": {"d_model": 16, "n_layers": 1, "n_heads": 2},
    "seq_lstm": {"trunk_filters": 8, "trunk_layers": 2, "d_model": 16},
    "seq_transformer": {"trunk_filters": 8, "trunk_layers": 2, "d_model": 16, "seq_layers": 1, "n_heads": 2},
}


@pytest.fixture(autouse=True)
def _two_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(before)


def _build(key: str, **overrides):
    params = {**SMALL[key], "batch_size": 32, **overrides}
    return registry.MODELS.build(key, n_channels=C, epochs_per_day=E, window_len=L, **params)


def _units(n: int, *, seed: int, effect: float = 1.0, n_classes: int = 2):
    """``n`` unit arrays; class k shifts channel 0's observed values by ``k * effect``."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, n_classes, size=n)
    values = rng.normal(size=(n, L, E, C)).astype(np.float32)
    values[..., 0] += (y * effect)[:, None, None].astype(np.float32)
    mask = rng.random(size=values.shape) < 0.8
    values[~mask] = 0.0
    return values, mask, np.array([f"class{k}" for k in y])


def _sequences(n: int, *, seed: int, effect: float = 1.0, max_units: int = 4):
    """``n`` sequences of 1..max_units units, padded at the end."""
    rng = np.random.default_rng(seed)
    flat_values, flat_mask, _ = _units(n * max_units, seed=seed, effect=0.0)
    y = rng.integers(0, 2, size=n)
    values = flat_values.reshape(n, max_units, L, E, C)
    mask = flat_mask.reshape(n, max_units, L, E, C)
    values[..., 0] += np.where(mask[..., 0], (y * effect)[:, None, None, None], 0).astype(np.float32)
    lengths = rng.integers(1, max_units + 1, size=n)
    unit_mask = np.arange(max_units)[None, :] < lengths[:, None]
    values[~unit_mask] = 0.0
    mask[~unit_mask] = False
    day_offset = np.where(unit_mask, np.arange(max_units)[None, :] * L, 0).astype(np.int64)
    return values, mask, np.array([f"class{k}" for k in y]), unit_mask, day_offset


def _data(key: str, n: int, *, seed: int, effect: float = 1.0):
    """``(arrays kwargs, y)`` for the model's level."""
    if key in SEQUENCE_MODELS:
        values, mask, y, unit_mask, day_offset = _sequences(n, seed=seed, effect=effect)
        return {"values": values, "mask": mask, "unit_mask": unit_mask, "day_offset": day_offset}, y
    values, mask, y = _units(n, seed=seed, effect=effect)
    return {"values": values, "mask": mask}, y


def _fit(model, inputs, y, **kwargs):
    extra = {k: v for k, v in inputs.items() if k not in ("values", "mask")}
    options = {"device": "cpu", "seed": 0, "max_epochs": 2, **kwargs}
    return model.fit(inputs["values"], inputs["mask"], y, **extra, **options)


def _predict(model, inputs):
    extra = {k: v for k, v in inputs.items() if k not in ("values", "mask")}
    return model.predict_proba(inputs["values"], inputs["mask"], **extra)


# --- the registry ------------------------------------------------------------------


@pytest.mark.parametrize("key", ALL_MODELS)
def test_each_model_is_registered_as_a_supervised_array_model_of_its_level(key):
    entry = registry.MODELS.get(key)
    assert entry.spec.input_kind == "array" and entry.spec.objectives == () and entry.spec.needs_labels
    assert entry.spec.level == ("sequence" if key in SEQUENCE_MODELS else "unit")
    model = _build(key)
    assert isinstance(model, base.SupervisedArrayModel) and model.level == entry.spec.level
    assert set(registry.SUPERVISED_TRAINING_PARAMS) <= set(entry.params)


def test_an_unknown_input_kind_or_level_is_refused():
    with pytest.raises(ValueError, match="input_kind"):
        registry.ModelSpec(objectives=(), input_kind="image")
    with pytest.raises(ValueError, match="level"):
        registry.ModelSpec(objectives=(), level="window")


# --- shapes ----------------------------------------------------------------------


@pytest.mark.parametrize("key", ALL_MODELS)
def test_probabilities_have_one_column_per_class_and_sum_to_one(key):
    inputs, y = _data(key, 40, seed=1)
    model = _fit(_build(key), inputs, y)
    probabilities = _predict(model, inputs)
    assert probabilities.shape == (40, 2) and probabilities.dtype == np.float64
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, rtol=1e-6)
    assert model.classes_.tolist() == ["class0", "class1"]
    json.dumps(model.fit_record())


def test_a_multiclass_task_gets_one_column_per_class_in_the_given_order():
    values, mask, y = _units(60, seed=2, n_classes=3)
    model = _build("cnn").fit(values, mask, y, device="cpu", seed=0, max_epochs=1,
                              classes=["class2", "class0", "class1"])
    assert model.predict_proba(values, mask).shape == (60, 3)
    assert model.classes_.tolist() == ["class2", "class0", "class1"]


def test_wrong_inputs_are_refused():
    values, mask, y = _units(10, seed=3)
    mlp = _build("mlp")
    with pytest.raises(ValueError, match="values of shape"):
        mlp.fit(values[:, :1], mask[:, :1], y, device="cpu", seed=0, max_epochs=1)
    with pytest.raises(ValueError, match="belong to sequence-level"):
        mlp.fit(values, mask, y, device="cpu", seed=0, max_epochs=1, unit_mask=np.ones((10, 1), bool),
                day_offset=np.zeros((10, 1), int))
    with pytest.raises(ValueError, match="two distinct classes"):
        mlp.fit(values, mask, np.array(["a"] * 10), device="cpu", seed=0, max_epochs=1)
    with pytest.raises(ValueError, match="one weight per row"):
        mlp.fit(values, mask, y, np.ones(3), device="cpu", seed=0, max_epochs=1)
    seq_inputs, seq_y = _data("seq_lstm", 6, seed=3)
    with pytest.raises(ValueError, match="needs unit_mask"):
        _build("seq_lstm").fit(seq_inputs["values"], seq_inputs["mask"], seq_y, device="cpu", seed=0, max_epochs=1)
    holed = dict(seq_inputs, unit_mask=seq_inputs["unit_mask"].copy())
    holed["unit_mask"][:, 0] = False
    holed["unit_mask"][:, 1] = True
    with pytest.raises(ValueError, match="padding must follow"):
        _fit(_build("seq_lstm"), holed, seq_y)
    with pytest.raises(RuntimeError, match="fit the model"):
        _build("mlp").predict_proba(values, mask)


# --- masking -----------------------------------------------------------------------


@pytest.mark.parametrize("key", ALL_MODELS)
def test_what_is_written_at_an_unobserved_slot_has_no_effect(key):
    inputs, y = _data(key, 30, seed=4)
    model = _fit(_build(key), inputs, y)
    before = _predict(model, inputs)
    garbage = inputs["values"].copy()
    noise = np.random.default_rng(0).normal(scale=100, size=garbage.shape).astype(np.float32)
    garbage[~inputs["mask"]] = noise[~inputs["mask"]]
    garbage[~inputs["mask"] & (noise > 150)] = np.nan
    np.testing.assert_array_equal(_predict(model, dict(inputs, values=garbage)), before)


@pytest.mark.parametrize("key", SEQUENCE_MODELS)
def test_a_padded_unit_has_no_effect_whatever_it_holds(key):
    inputs, y = _data(key, 30, seed=5)
    model = _fit(_build(key), inputs, y)
    before = _predict(model, inputs)
    pad = ~inputs["unit_mask"]
    assert pad.any()
    values, mask, offset = inputs["values"].copy(), inputs["mask"].copy(), inputs["day_offset"].copy()
    values[pad] = 7.0
    mask[pad] = True
    offset[pad] = 999
    after = _predict(model, dict(inputs, values=values, mask=mask, day_offset=offset))
    np.testing.assert_allclose(after, before, rtol=1e-5, atol=1e-6)


# --- weights -----------------------------------------------------------------------


def test_doubling_one_persons_weights_changes_the_loss_as_its_formula_says():
    """The loss is sum(w * l) / sum(w): person A's rows count twice as much, and the total renormalises."""
    torch.manual_seed(0)
    logits = torch.randn(6, 1)
    targets = torch.tensor([0, 1, 1, 0, 1, 0])
    person_a = torch.tensor([True, True, True, False, False, False])
    per_row = torch.nn.functional.binary_cross_entropy_with_logits(logits[:, 0], targets.float(), reduction="none")
    even = torch.full((6,), 1 / 3)  # each person's rows sum to 1
    doubled = torch.where(person_a, 2 * even, even)
    got = losses.weighted_cross_entropy(logits, targets, doubled)
    expected = (2 * per_row[person_a].sum() / 3 + per_row[~person_a].sum() / 3) / 3
    assert float(got) == pytest.approx(float(expected), rel=1e-6)
    assert float(losses.weighted_cross_entropy(logits, targets, even)) == pytest.approx(float(per_row.mean()), rel=1e-6)
    # Scaling every weight alike changes nothing.
    assert float(losses.weighted_cross_entropy(logits, targets, 5 * doubled)) == pytest.approx(float(got), rel=1e-6)


def test_the_multiclass_loss_is_weighted_the_same_way():
    logits = torch.randn(4, 3)
    targets = torch.tensor([0, 2, 1, 2])
    weights = torch.tensor([1.0, 2.0, 0.0, 1.0])
    per_row = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    expected = (weights * per_row).sum() / weights.sum()
    assert float(losses.weighted_cross_entropy(logits, targets, weights)) == pytest.approx(float(expected), rel=1e-6)


def test_weights_are_relative_so_scaling_them_all_gives_the_same_fit():
    values, mask, y = _units(50, seed=6)
    plain = _build("mlp").fit(values, mask, y, device="cpu", seed=3, max_epochs=2)
    scaled = _build("mlp").fit(values, mask, y, np.full(50, 2.5), device="cpu", seed=3, max_epochs=2)
    np.testing.assert_allclose(scaled.predict_proba(values, mask), plain.predict_proba(values, mask), rtol=1e-5)


def test_up_weighting_one_class_moves_the_predictions_towards_it():
    values, mask, y = _units(120, seed=7, effect=0.0)  # no signal: the prior is all there is to learn
    heavy = np.where(y == "class1", 9.0, 1.0)
    plain = _build("mlp").fit(values, mask, y, device="cpu", seed=0, max_epochs=8)
    tilted = _build("mlp").fit(values, mask, y, heavy, device="cpu", seed=0, max_epochs=8)
    assert tilted.predict_proba(values, mask)[:, 1].mean() > plain.predict_proba(values, mask)[:, 1].mean() + 0.1


# --- early stopping and the kept state ---------------------------------------------


def test_training_stops_after_patience_epochs_without_improvement_and_keeps_the_best_state():
    values, mask, y = _units(40, seed=8)
    tune_values, tune_mask, tune_y = _units(20, seed=9)
    scores = iter([0.5, 0.7, 0.6, 0.6, 0.6, 0.9, 0.9])
    seen = []

    def score(y_true, y_score):
        seen.append(y_score.copy())
        return next(scores)

    model = _build("mlp", patience=3).fit(
        values, mask, y, tune=base.TuneSet(tune_values, tune_mask, tune_y),
        selection=(score, "max"), device="cpu", seed=0, max_epochs=20)
    assert model.best_epoch_ == 2 and model.n_epochs_ == 5 and model.stopped_early_
    assert [h["tune_score"] for h in model.history_] == [0.5, 0.7, 0.6, 0.6, 0.6]
    np.testing.assert_allclose(model.predict_proba(tune_values, tune_mask), seen[1], rtol=1e-6)


def test_by_default_the_weighted_validation_loss_selects_and_lower_is_better():
    values, mask, y = _units(60, seed=10)
    tune = _units(30, seed=11)
    model = _build("mlp", patience=2).fit(values, mask, y, tune=tune, device="cpu", seed=0, max_epochs=30)
    losses = [h["tune_loss"] for h in model.history_]
    assert model.history_[model.best_epoch_ - 1]["tune_loss"] == min(losses)
    assert model.n_epochs_ == 30 or model.n_epochs_ - model.best_epoch_ == 2


def test_without_a_tuning_fold_every_epoch_runs_and_the_last_state_is_kept():
    values, mask, y = _units(30, seed=12)
    model = _build("cnn").fit(values, mask, y, device="cpu", seed=0, max_epochs=4)
    assert model.n_epochs_ == 4 and model.best_epoch_ == 4 and not model.stopped_early_
    assert all(h["tune_loss"] is None for h in model.history_)


def test_a_nan_selection_score_never_counts_as_an_improvement():
    values, mask, y = _units(30, seed=13)
    scores = iter([0.6, float("nan"), float("nan"), float("nan")])
    model = _build("mlp", patience=3).fit(values, mask, y, tune=_units(10, seed=14),
                                          selection=base.Selection(lambda a, b: next(scores), True),
                                          device="cpu", seed=0, max_epochs=10)
    assert model.best_epoch_ == 1 and model.n_epochs_ == 4


def test_a_nan_first_epoch_is_never_the_provisional_best():
    """A first epoch whose score is NaN is no improvement either: the best is a finite epoch."""
    values, mask, y = _units(30, seed=13)
    scores = iter([float("nan"), 0.6, 0.5, 0.5, 0.5])
    model = _build("mlp", patience=3).fit(values, mask, y, tune=_units(10, seed=14),
                                          selection=base.Selection(lambda a, b: next(scores), True),
                                          device="cpu", seed=0, max_epochs=10)
    assert model.best_epoch_ == 2 and model.n_epochs_ == 5


def test_a_fit_no_epoch_of_which_scores_finite_fails_as_a_trial():
    """A network stopping early on a tuning fold that never gives it a finite score cannot choose its epoch
    count: its fit fails as a trial, with the reason (a model that cannot be scored on its selection data is not
    chosen), never keeping its first epoch as the best."""
    from riseup.models import search

    values, mask, y = _units(30, seed=13)
    with pytest.raises(search.TrialFailed) as failed:
        _build("mlp", patience=2).fit(values, mask, y, tune=_units(10, seed=14),
                                      selection=base.Selection(lambda a, b: float("nan"), True, name="auroc"),
                                      device="cpu", seed=0, max_epochs=10)
    assert failed.value.reason == base.NO_FINITE_SCORE.format(name="auroc", n=2)


# --- seeding -----------------------------------------------------------------------


@pytest.mark.parametrize("key", ["lstm", "seq_transformer"])
def test_a_seed_makes_a_fit_repeatable_and_another_seed_changes_it(key):
    inputs, y = _data(key, 40, seed=15)
    first = _predict(_fit(_build(key), inputs, y, seed=11), inputs)
    again = _predict(_fit(_build(key), inputs, y, seed=11), inputs)
    other = _predict(_fit(_build(key), inputs, y, seed=12), inputs)
    np.testing.assert_array_equal(first, again)
    assert not np.allclose(first, other)


# --- a planted signal is learned ---------------------------------------------------


@pytest.mark.parametrize("key", ALL_MODELS)
def test_a_planted_signal_is_learned_and_generalises(key):
    train, y_train = _data(key, 300, seed=20, effect=0.6)
    tune, y_tune = _data(key, 100, seed=21, effect=0.6)
    test, y_test = _data(key, 200, seed=22, effect=0.6)
    tune_set = base.TuneSet(y=y_tune, **tune)
    model = _fit(_build(key, lr=3e-3), train, y_train, tune=tune_set, max_epochs=15)
    auroc = roc_auc_score(y_test == "class1", _predict(model, test)[:, 1])
    assert auroc > 0.8, f"{key}: held-out AUROC {auroc:.3f}"


def test_shuffled_labels_give_chance_on_held_out_data():
    values, mask, y = _units(300, seed=30, effect=0.0)
    test_values, test_mask, test_y = _units(300, seed=31, effect=0.0)
    model = _build("mlp").fit(values, mask, y, device="cpu", seed=0, max_epochs=5)
    auroc = roc_auc_score(test_y == "class1", model.predict_proba(test_values, test_mask)[:, 1])
    assert 0.35 < auroc < 0.65


# --- devices -----------------------------------------------------------------------


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS device")
@pytest.mark.parametrize("key", ["cnn", "transformer", "seq_lstm"])
def test_a_fit_runs_on_mps(key):
    inputs, y = _data(key, 40, seed=40)
    model = _fit(_build(key), inputs, y, device="mps")
    assert model.device_.type == "mps" and model.fit_record()["device"] == "mps"
    cpu = _fit(_build(key), inputs, y, device="cpu")
    assert _predict(model, inputs).shape == _predict(cpu, inputs).shape == (40, 2)
