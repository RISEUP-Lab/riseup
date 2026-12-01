"""The supervised array regressors.

Each unit-level classifier has a regressor, ``<key>_regressor``: its encoder with one linear output,
trained on the standardised target, its predictions in the target's units. What this file holds:

- each regressor fits and predicts a planted number in the target's units;
- the target standardisation (the fit rows' mean and SD, ``ddof=0``, unweighted; SD 1 where it is 0
  or not finite) and its record in the fit record and the kept state;
- the MSE and Huber losses weighted and normalised exactly as the cross-entropy is;
- a kept regressor restored predicts the same;
- the registry: each regressor is its classifier's ``ModelSpec`` with the regression task kind, a
  regression output and its own domain, the sequence pair not registered, the regressors refused for
  a classification task and the classifiers for a value task;
- ``fit.array_outputs``, the one dispatch from a network to its predictions.

All on made-up arrays whose right answers are known, so no data root is needed. Torch is held to two
CPU threads: other work shares the machine.
"""

from __future__ import annotations

import dataclasses
import json
import typing as t

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from riseup.models import domains, fit, registry  # noqa: E402
from riseup.models.supervised import base  # noqa: E402
from riseup.models.train import losses  # noqa: E402

#: Each regressor and the classifier whose network it carries.
REGRESSORS = {"mlp_regressor": "mlp", "cnn_regressor": "cnn", "lstm_regressor": "lstm",
              "transformer_regressor": "transformer"}
L, E, C = 2, 24, 2

#: Small sizes, so a fit takes a second.
SMALL = {
    "mlp_regressor": {"hidden_dim": 16},
    "cnn_regressor": {"n_filters": 8, "n_layers": 2},
    "lstm_regressor": {"hidden_dim": 16},
    "transformer_regressor": {"d_model": 16, "n_layers": 1, "n_heads": 2},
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


def _units(n: int, *, seed: int, mean: float = 30.0, scale: float = 6.0):
    """``n`` unit arrays and a number per unit on a rating-scale range: ``mean + scale * signal + noise``, the
    signal planted in channel 0's observed values."""
    rng = np.random.default_rng(seed)
    signal = rng.normal(size=n)
    values = rng.normal(size=(n, L, E, C)).astype(np.float32)
    values[..., 0] += signal[:, None, None].astype(np.float32)
    mask = rng.random(size=values.shape) < 0.8
    values[~mask] = 0.0
    return values, mask, mean + scale * signal + rng.normal(0, 0.5, n)


# --- the registry ------------------------------------------------------------------


@pytest.mark.parametrize("key, classifier", sorted(REGRESSORS.items()))
def test_each_regressor_is_its_classifiers_spec_with_the_regression_kind(key, classifier):
    """A new key, the classifier's ModelSpec but for the task kinds, the output kind and the domain."""
    entry, twin = registry.MODELS.get(key), registry.MODELS.get(classifier)
    assert entry.spec == dataclasses.replace(twin.spec, task_kinds=registry.REGRESSION_TASK_KINDS,
                                             output_kind="regression", params_model=entry.spec.params_model)
    # Its sizes, the training settings and the training menus, then its loss of values (the classifier's: of classes).
    training = registry.SUPERVISED_TRAINING_PARAMS + registry.NETWORK_TRAINING_PARAMS
    sizes = twin.params[:-len(training + registry.ARRAY_CLASSIFICATION_PARAMS)]
    assert twin.params == sizes + training + registry.ARRAY_CLASSIFICATION_PARAMS
    assert entry.params == sizes + training + registry.ARRAY_REGRESSION_PARAMS
    assert entry.requires == twin.requires and entry.builder.endswith(f":{type(_build(key)).__name__}")
    # The domain is the classifier's, its loss of classes and focal's gamma replaced by a loss of values and Huber's
    # delta.
    mine, theirs = (m.model_json_schema() for m in (entry.spec.params_model, twin.spec.params_model))
    shared = set(theirs["properties"]) - set(registry.ARRAY_CLASSIFICATION_PARAMS)
    assert set(mine["properties"]) == shared | set(registry.ARRAY_REGRESSION_PARAMS)
    assert all(mine["properties"][name] == theirs["properties"][name] for name in shared)
    assert mine.get("required") == theirs.get("required") == ["max_epochs"]
    # The network is the classifier's encoder, the same function.
    assert type(_build(key))._encoder is type(registry.MODELS.build(
        classifier, n_channels=C, epochs_per_day=E, window_len=L))._encoder
    assert isinstance(_build(key), base.SupervisedArrayRegressor)
    assert not isinstance(_build(key), base.SupervisedArrayModel)


def test_the_classifiers_are_unchanged():
    """Add, never widen. Every array classifier keeps its kinds and its probability output; its parameters end
    with the training settings, the training menus and its loss of classes."""
    settings = (registry.SUPERVISED_TRAINING_PARAMS + registry.NETWORK_TRAINING_PARAMS
                + registry.ARRAY_CLASSIFICATION_PARAMS)
    for classifier in ("mlp", "cnn", "lstm", "transformer", "seq_lstm", "seq_transformer"):
        entry = registry.MODELS.get(classifier)
        spec = entry.spec
        assert spec.task_kinds == registry.SUPERVISED_TASK_KINDS and spec.output_kind == "probability", classifier
        assert entry.params[-len(settings):] == settings, classifier


def test_the_sequence_models_have_no_regressor():
    """A regressor is registered and tested, or not registered. A sequence takes its one target from its
    units through data.arrays.attach_targets, which reduces a class and refuses a value task's number."""
    known = set(registry.MODELS.keys())
    assert not {"seq_lstm_regressor", "seq_transformer_regressor"} & known
    regressors = [k for k in registry.supervised_keys(input_kind="array")
                  if registry.MODELS.get(k).spec.task_kinds == registry.REGRESSION_TASK_KINDS]
    assert sorted(regressors) == sorted(REGRESSORS)
    assert all(registry.MODELS.get(k).spec.level == "unit" for k in regressors)


def test_the_domains_losses_are_the_models():
    """One list of losses: each domain's choices (models/domains.py imports no torch) are the training losses
    serving its model's task kinds (registry.TRAINING_LOSSES, TRAINING_LOSS_TASK_KINDS)."""
    for key in registry.supervised_keys(input_kind="array"):
        spec = registry.MODELS.get(key).spec
        offered = set(t.get_args(spec.params_model.model_fields["loss"].annotation))
        serving = {loss for loss in registry.TRAINING_LOSSES.keys()
                   if set(spec.task_kinds) <= set(registry.TRAINING_LOSS_TASK_KINDS[loss])}
        assert offered == serving, key
    assert set(registry.TRAINING_LOSS_TASK_KINDS) == set(registry.TRAINING_LOSSES.keys())


def test_a_regressor_is_refused_for_a_classification_task_and_a_classifier_for_a_value_task():
    """The admission rule (ModelSpec.task_kinds) at experiment load, both ways."""
    from riseup.models import experiment as ex

    array = {"params": {"max_epochs": 1}, "channels": ["steps"]}
    for key, classifier in REGRESSORS.items():
        for kind in ("binary", "multiclass"):
            with pytest.raises(ex.ExperimentError, match=f"not for this {kind} task"):
                ex._rungs({"r": {"model": key, **array}}, 0, task_kind=kind)
        with pytest.raises(ex.ExperimentError, match="not for this regression task"):
            ex._rungs({"r": {"model": classifier, **array}}, 0, task_kind="regression")
        (rung,) = ex._rungs({"r": {"model": key, **array}}, 0, task_kind="regression")
        assert rung.input_kind == "array" and rung.level == "unit"


@pytest.mark.parametrize("params, words", [
    ({"loss": "focal"}, "loss"), ({"loss": "cross_entropy"}, "loss"), ({"loss": "huber", "huber_delta": 0.0},
                                                                          "huber_delta"),
    ({"loss": "huber", "huber_delta": -1.0}, "huber_delta"), ({"loss": "huber", "huber_delta": True}, "huber_delta"),
])
def test_a_loss_outside_its_domain_is_refused(params, words):
    """A loss of classes is no regressor's, and Huber's delta is a number above 0 (the domain and the model alike)."""
    from riseup.models import search

    with pytest.raises(ValueError, match=words):
        search.check_domains(None, model="mlp_regressor", params={"max_epochs": 1, **params})
    with pytest.raises(ValueError, match=words):
        _build("mlp_regressor", **params)


# --- the losses --------------------------------------------------------------------


def test_the_squared_error_is_weighted_and_normalised_as_the_cross_entropy():
    """sum(w * loss) / sum(w), or / the normaliser: person A's rows count twice, the total renormalises."""
    torch.manual_seed(0)
    predictions = torch.randn(6, 1)
    targets = torch.randn(6)
    person_a = torch.tensor([True, True, True, False, False, False])
    per_row = (predictions[:, 0] - targets) ** 2
    even = torch.full((6,), 1 / 3)
    doubled = torch.where(person_a, 2 * even, even)
    expected = (2 * per_row[person_a].sum() / 3 + per_row[~person_a].sum() / 3) / 3
    assert float(losses.weighted_mse(predictions, targets, doubled)) == pytest.approx(float(expected), rel=1e-6)
    assert float(losses.weighted_mse(predictions, targets, even)) == pytest.approx(float(per_row.mean()), rel=1e-6)
    assert float(losses.weighted_mse(predictions, targets, 5 * doubled)) == pytest.approx(float(expected), rel=1e-6)
    # The training batch's form: sum(w * loss) / the batch size.
    assert float(losses.weighted_mse(predictions, targets, doubled, normaliser=6)) == pytest.approx(
        float((doubled * per_row).sum() / 6), rel=1e-6)
    # (n, 1) and (n,) predictions are the same.
    assert float(losses.weighted_mse(predictions[:, 0], targets, doubled)) == float(
        losses.weighted_mse(predictions, targets, doubled))


def test_hubers_loss_is_quadratic_within_delta_and_linear_beyond_and_weighted_the_same_way():
    predictions = torch.tensor([[0.0], [0.0], [0.0], [0.0]])
    targets = torch.tensor([0.5, -1.0, 3.0, -4.0])
    weights = torch.tensor([1.0, 2.0, 0.0, 1.0])
    delta = 1.5
    errors = (predictions[:, 0] - targets).abs()
    per_row = torch.where(errors <= delta, 0.5 * errors ** 2, delta * (errors - 0.5 * delta))
    assert per_row.tolist() == pytest.approx([0.125, 0.5, 3.375, 4.875])
    expected = (weights * per_row).sum() / weights.sum()
    got = losses.weighted_huber(predictions, targets, weights, delta=delta)
    assert float(got) == pytest.approx(float(expected), rel=1e-6)
    assert float(losses.weighted_huber(predictions, targets, weights, delta=delta, normaliser=4)) == pytest.approx(
        float((weights * per_row).sum() / 4), rel=1e-6)
    # Within delta of every target, Huber's loss is half the squared error.
    near = torch.tensor([0.2, -0.3, 0.1, 0.0])
    assert float(losses.weighted_huber(predictions, near, weights, delta=delta)) == pytest.approx(
        0.5 * float(losses.weighted_mse(predictions, near, weights)), rel=1e-6)


def test_the_loss_a_regressor_trains_on_is_its_loss():
    values, mask, y = _units(80, seed=1)
    mse = _build("mlp_regressor").fit(values, mask, y, device="cpu", seed=0, max_epochs=2)
    huber = _build("mlp_regressor", loss="huber", huber_delta=0.5).fit(values, mask, y, device="cpu", seed=0,
                                                                         max_epochs=2)
    assert mse.fit_record()["params"]["loss"] == "mse" and huber.fit_record()["params"]["loss"] == "huber"
    assert huber.fit_record()["params"]["huber_delta"] == 0.5
    assert not np.allclose(mse.predict(values, mask), huber.predict(values, mask))
    # A different delta is a different fit under Huber's loss.
    other = _build("mlp_regressor", loss="huber", huber_delta=5.0).fit(values, mask, y, device="cpu", seed=0,
                                                                        max_epochs=2)
    assert not np.allclose(other.predict(values, mask), huber.predict(values, mask))


# --- standardisation ---------------------------------------------------------------


def test_the_target_is_standardised_on_the_fit_rows_unweighted():
    values, mask, y = _units(60, seed=2)
    weights = np.where(np.arange(60) % 3 == 0, 4.0, 0.5)
    model = _build("mlp_regressor").fit(values, mask, y, weights, device="cpu", seed=0, max_epochs=1)
    assert model.target_mean_ == pytest.approx(float(np.mean(y)), rel=0, abs=1e-12)
    assert model.target_sd_ == pytest.approx(float(np.std(y, ddof=0)), rel=0, abs=1e-12)
    recorded = {"mean": model.target_mean_, "sd": model.target_sd_}
    assert model.fit_record()["target_standardisation"] == recorded
    assert model.kept_state()["target_standardisation"] == recorded
    json.dumps(model.fit_record())
    json.dumps(model.kept_state())


@pytest.mark.parametrize("y, expected", [
    (np.full(5, 7.0), (7.0, 1.0)),                          # every target equal: SD 0
    (np.array([1e308, -1e308]), (0.0, 1.0)),                # an SD that is not finite
    (np.array([1.0, 3.0]), (2.0, 1.0)),                     # ddof 0: sqrt(((1-2)^2 + (3-2)^2) / 2) = 1
    (np.array([0.0, 4.0, 8.0]), (4.0, float(np.sqrt(32 / 3)))),
])
def test_the_standardisation_and_its_fallback(y, expected):
    mean, sd = base.target_standardisation(y)
    assert (mean, sd) == pytest.approx(expected)


def test_a_constant_target_is_predicted_in_its_units():
    """SD 0 falls back to 1, so the standardised targets are all 0 and every prediction lands near the constant."""
    values, mask, _ = _units(64, seed=3)
    model = _build("cnn_regressor", lr=1e-2).fit(values, mask, np.full(64, 12.0), device="cpu", seed=0,
                                                  max_epochs=30)
    assert model.target_sd_ == 1.0 and model.target_mean_ == 12.0
    assert np.abs(model.predict(values, mask) - 12.0).max() < 1.0


# --- fitting and predicting ----------------------------------------------------------


@pytest.mark.parametrize("key", sorted(REGRESSORS))
def test_each_regressor_learns_a_planted_number_in_the_targets_units(key):
    train_v, train_m, train_y = _units(300, seed=20)
    tune_v, tune_m, tune_y = _units(100, seed=21)
    test_v, test_m, test_y = _units(200, seed=22)
    model = _build(key, lr=3e-3).fit(train_v, train_m, train_y, tune=base.TuneSet(tune_v, tune_m, tune_y),
                                     device="cpu", seed=0, max_epochs=15)
    predicted = model.predict(test_v, test_m)
    assert predicted.shape == (200,) and predicted.dtype == np.float64
    # In the target's units: centred near its mean (30) and on its scale (SD 6), never the standardised ones.
    assert abs(predicted.mean() - test_y.mean()) < 2.0 and 3.0 < predicted.std() < 9.0
    assert np.corrcoef(predicted, test_y)[0, 1] > 0.8, key
    assert not hasattr(model, "predict_proba")


def test_early_stopping_reads_the_selection_in_the_targets_units():
    """The tuning fold's score is the caller's selection on predictions in the target's units (fit._selection with
    output_kind "regression" in an experiment), lower MAE better; without one, the tuning loss in SD units."""
    values, mask, y = _units(80, seed=4)
    tune_v, tune_m, tune_y = _units(40, seed=5)
    seen = []

    def mae(y_true, y_score):
        seen.append((np.asarray(y_true).copy(), np.asarray(y_score).copy()))
        return float(np.mean(np.abs(np.asarray(y_true) - y_score)))

    model = _build("mlp_regressor", patience=2).fit(values, mask, y, tune=base.TuneSet(tune_v, tune_m, tune_y),
                                                     selection=(mae, "min"), device="cpu", seed=0, max_epochs=6)
    first_true, first_score = seen[0]
    np.testing.assert_array_equal(first_true, tune_y)
    assert first_score.shape == (40,) and abs(first_score.mean() - y.mean()) < 3 * y.std()
    scores = [h["tune_score"] for h in model.history_]
    assert model.history_[model.best_epoch_ - 1]["tune_score"] == min(scores)
    np.testing.assert_allclose(model.predict(tune_v, tune_m), seen[model.best_epoch_ - 1][1], rtol=1e-6)
    # Without a selection, the weighted tuning loss decides, computed on the standardised targets.
    plain = _build("mlp_regressor", patience=2).fit(values, mask, y, tune=base.TuneSet(tune_v, tune_m, tune_y),
                                                     device="cpu", seed=0, max_epochs=6)
    standard = (tune_y - plain.target_mean_) / plain.target_sd_
    outputs = (plain.predict(tune_v, tune_m) - plain.target_mean_) / plain.target_sd_
    best = plain.history_[plain.best_epoch_ - 1]
    assert best["tune_loss"] == pytest.approx(float(np.mean((outputs - standard) ** 2)), rel=1e-4)
    assert best["tune_loss"] == min(h["tune_loss"] for h in plain.history_)


def test_a_seed_repeats_a_fit_and_unobserved_slots_have_no_effect():
    values, mask, y = _units(40, seed=6)
    first = _build("lstm_regressor").fit(values, mask, y, device="cpu", seed=11, max_epochs=2)
    again = _build("lstm_regressor").fit(values, mask, y, device="cpu", seed=11, max_epochs=2)
    np.testing.assert_array_equal(first.predict(values, mask), again.predict(values, mask))
    garbage = values.copy()
    garbage[~mask] = np.nan
    np.testing.assert_array_equal(first.predict(garbage, mask), first.predict(values, mask))


def test_wrong_targets_are_refused():
    values, mask, y = _units(10, seed=7)
    model = _build("mlp_regressor")
    with pytest.raises(ValueError, match="not finite"):
        model.fit(values, mask, np.where(np.arange(10) == 3, np.nan, y), device="cpu", seed=0, max_epochs=1)
    with pytest.raises(ValueError, match="one number per row"):
        model.fit(values, mask, y[:5], device="cpu", seed=0, max_epochs=1)
    with pytest.raises(TypeError, match="classes"):
        model.fit(values, mask, y, device="cpu", seed=0, max_epochs=1, classes=[0, 1])
    with pytest.raises(RuntimeError, match="fit the model"):
        _build("mlp_regressor").predict(values, mask)


# --- kept and restored -------------------------------------------------------------


@pytest.mark.parametrize("key", sorted(REGRESSORS))
def test_a_kept_regressor_restored_predicts_the_same(tmp_path, key):
    from riseup.models.io import artifacts

    values, mask, y = _units(50, seed=8)
    model = _build(key).fit(values, mask, y, device="cpu", seed=0, max_epochs=2)
    assert artifacts.save_model(tmp_path / "model", model, key=key, normalisation={"statistics": {}}) == "safetensors"
    spec = artifacts.read_spec(tmp_path / "model")
    assert spec["state"]["target_standardisation"] == {"mean": model.target_mean_, "sd": model.target_sd_}
    assert spec["state"]["n_outputs"] == 1 and "classes" not in spec["state"]
    assert spec["state"]["params"]["loss"] == "mse"
    loaded = artifacts.load_model(tmp_path / "model")
    assert isinstance(loaded, base.SupervisedArrayRegressor)
    np.testing.assert_array_equal(loaded.predict(values, mask), model.predict(values, mask))


# --- fit.array_outputs: the one dispatch -------------------------------------------


def test_array_outputs_dispatches_on_the_declared_output_kind():
    from riseup.models.data.arrays import ArrayInputs

    values, mask, y = _units(30, seed=9)
    import pandas as pd

    inputs = ArrayInputs(level="unit", values=values, mask=mask, index=pd.DataFrame({"row": range(30)}),
                         channels=("a", "b"), epoch_length_s=3600, window_len=L, allocation="")
    regressor = _build("mlp_regressor").fit(values, mask, y, device="cpu", seed=0, max_epochs=1)
    out = fit.array_outputs(regressor, inputs, output_kind="regression")
    assert out.shape == (30, 1) and out.dtype == np.float64
    np.testing.assert_array_equal(out[:, 0], regressor.predict(values, mask))
    classifier = registry.MODELS.build("mlp", n_channels=C, epochs_per_day=E, window_len=L, hidden_dim=8)
    classifier.fit(values, mask, (y > np.median(y)).astype(int), device="cpu", seed=0, max_epochs=1, classes=[0, 1])
    proba = fit.array_outputs(classifier, inputs, output_kind="probability")
    np.testing.assert_array_equal(proba, classifier.predict_proba(values, mask))
    with pytest.raises(ValueError, match="output kind"):
        fit.array_outputs(regressor, inputs, output_kind="score")
