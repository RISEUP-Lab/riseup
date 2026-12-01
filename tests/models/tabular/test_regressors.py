"""The table regressors.

``random_forest_regressor``, ``xgboost_regressor`` and the generic ``sklearn_regressor`` rung, each its
classifier's twin under a key of its own. Every model is fitted on a small in-memory table with a planted
number, so a working model must find it. XGBoost runs in a fresh process: on macOS it crashes beside a torch
that has run threaded work (``models/openmp.guard_second_runtime``), and this session loads torch first
(``tests/conftest.py``).
"""

from __future__ import annotations

import inspect
import json
import subprocess
import sys
import textwrap
import warnings

import numpy as np
import pandas as pd
import pytest

from riseup.models import registry
from riseup.models.tabular import models as table_models

pytest.importorskip("sklearn")


def _table(n=400, seed=0):
    """A planted number on a rating-scale range: ``20 + 5 * signal``, the signal one column, noise another."""
    rng = np.random.default_rng(seed)
    signal = rng.normal(size=n)
    X = pd.DataFrame({"signal": signal + rng.normal(0, 0.3, size=n), "noise": rng.normal(size=n)})
    X.loc[rng.random(n) < 0.1, "noise"] = np.nan  # missing values, as a feature store gives them
    return X, 20.0 + 5.0 * signal


def _in_a_fresh_process(code: str) -> str:
    result = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True,
                            timeout=300, encoding="utf-8")
    assert result.returncode == 0, result.stderr[-2000:]
    return result.stdout


def _fits_the_number(model, X, y) -> np.ndarray:
    predicted = model.predict(X)
    assert predicted.shape == (len(X), 1) and predicted.dtype == np.float64
    assert np.corrcoef(predicted[:, 0], y)[0, 1] > 0.9
    assert abs(predicted.mean() - y.mean()) < 1.0
    return predicted


# --- the random forest -----------------------------------------------------------------


def test_the_forest_regressor_finds_a_planted_number_with_the_classifiers_defaults():
    X, y = _table()
    model = registry.MODELS.build("random_forest_regressor")
    assert model.output_kind == "regression" and model.accepts_weights and not model.uses_tuning_fold
    _fits_the_number(model.fit(X, y, np.ones(len(y)), n_classes=0, seed=0), X, y)
    # The classifier's project defaults: the two forests differ only in their target.
    assert model.params == registry.MODELS.build("random_forest").params
    forest = model._estimator.steps[-1][1]
    assert type(forest).__name__ == "RandomForestRegressor"
    settings = (forest.n_estimators, forest.max_depth, forest.min_samples_leaf, forest.max_features)
    assert settings == (100, 12, 20, "sqrt")
    assert forest.random_state == 0
    defaults = {k: p.default for k, p in inspect.signature(table_models.random_forest_regressor).parameters.items()}
    assert defaults == {k: p.default for k, p in inspect.signature(table_models.random_forest).parameters.items()}


def test_the_forest_regressor_takes_weights():
    X, y = _table()
    w = np.where(np.arange(len(y)) % 2 == 0, 5.0, 0.2)
    a = registry.MODELS.build("random_forest_regressor", n_jobs=1).fit(X, y, n_classes=0, seed=0).predict(X)
    b = registry.MODELS.build("random_forest_regressor", n_jobs=1).fit(X, y, w, n_classes=0, seed=0).predict(X)
    assert not np.allclose(a, b)


# --- the generic regressor rung ------------------------------------------------------------


@pytest.mark.parametrize("path, params", [
    ("sklearn.neural_network.MLPRegressor",
     {"hidden_layer_sizes": [16], "max_iter": 2000, "learning_rate_init": 0.01}),
    ("sklearn.linear_model.LinearRegression", {}),
])
def test_any_sklearn_regressor_by_path_fits_and_is_seeded(path, params):
    X, y = _table()
    model = registry.MODELS.build("sklearn_regressor", estimator=path, estimator_params=params, scale=True)
    assert model.output_kind == "regression" and model.accepts_weights  # both take sample_weight (scikit-learn 1.9)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # an MLP's convergence on 400 invented rows
        first = _fits_the_number(model.fit(X, y, np.ones(len(y)), n_classes=0, seed=3), X, y)
        again = registry.MODELS.build("sklearn_regressor", estimator=path, estimator_params=params, scale=True)
        np.testing.assert_array_equal(again.fit(X, y, np.ones(len(y)), n_classes=0, seed=3).predict(X), first)
    estimator = model._estimator.steps[-1][1]
    if "random_state" in estimator.get_params():  # set to the round's seed when not given
        assert estimator.random_state == 3
    assert [name for name, _ in model._estimator.steps] == ["impute", "scale", "classifier"]


@pytest.mark.parametrize("path, message", [
    ("os.system", "scikit-learn class path"),
    ("sklearn.svm.SVC", "not a regressor"),
    ("sklearn.linear_model.LogisticRegression", "not a regressor"),
    ("sklearn.svm.NoSuchThing", "no scikit-learn class"),
    ("sklearn.utils.all_estimators", "not a scikit-learn estimator class"),
])
def test_a_path_that_is_not_a_scikit_learn_regressor_is_refused(path, message):
    with pytest.raises(ValueError, match=message):
        registry.MODELS.build("sklearn_regressor", estimator=path)


def test_the_two_generic_rungs_refuse_each_others_estimators():
    with pytest.raises(ValueError, match="not a classifier"):
        registry.MODELS.build("sklearn", estimator="sklearn.linear_model.Ridge")
    with pytest.raises(ValueError, match="not a regressor"):
        registry.MODELS.build("sklearn_regressor", estimator="sklearn.svm.LinearSVC")


def test_the_generic_regressor_rungs_values_are_scikit_learns_own_validation_at_load():
    """As for the classifier rung: a fixed value and a searched one outside scikit-learn's own
    constraints are refused when the experiment is loaded, never hours into a fit."""
    from riseup.models import experiment as ex

    rung = {"model": "sklearn_regressor", "sources": ["calendar"],
            "params": {"estimator": "sklearn.linear_model.Ridge", "estimator_params": {"alpha": -1.0}}}
    with pytest.raises(ex.ExperimentError, match="alpha"):
        ex._rungs({"r": rung}, 0, task_kind="regression")
    rung["params"]["estimator_params"] = {"alpha": 1.0}
    (loaded,) = ex._rungs({"r": rung}, 0, task_kind="regression")
    assert loaded.model == "sklearn_regressor"
    searched = {**rung, "search": {"method": "grid", "seed": 0,
                                   "parameters": {"estimator_params.alpha": {"values": [1.0, -2.0]}}}}
    with pytest.raises(ex.ExperimentError, match="alpha"):
        ex._rungs({"r": searched}, 0, task_kind="regression")
    # The classifier's output switch is no regressor's parameter: refused by scikit-learn's own words.
    switched = {**rung, "search": {"method": "grid", "seed": 0,
                                   "parameters": {"estimator_params.probability": {"values": [True, False]}}}}
    with pytest.raises(ex.ExperimentError, match="probability") as refused:
        ex._rungs({"r": switched}, 0, task_kind="regression")
    assert "switches the estimator between probabilities and scores" not in str(refused.value)


# --- XGBoost (a fresh process) ----------------------------------------------------------------


def test_the_xgboost_regressor_finds_a_number_stops_early_on_float_targets_and_is_kept(tmp_path):
    pytest.importorskip("xgboost")
    out = _in_a_fresh_process(f"""
        import json, pathlib
        import numpy as np, pandas as pd
        from riseup.models import registry
        from riseup.models.io import artifacts
        from riseup.models.tabular import models as table_models
        from riseup.models.train import context as trial_context

        def table(seed):
            rng = np.random.default_rng(seed)
            signal = rng.normal(size=400)
            X = pd.DataFrame({{"signal": signal + rng.normal(0, 0.3, size=400), "noise": rng.normal(size=400)}})
            X.loc[rng.random(400) < 0.1, "noise"] = np.nan
            # Fractional targets: an int64 cast of the tuning fold would truncate every one of them.
            return X, 20.0 + 5.0 * signal + 0.37

        X, y = table(0)
        Xt, yt = table(1)
        model = registry.MODELS.build("xgboost_regressor", n_jobs=1)
        assert model.output_kind == "regression" and not model.uses_tuning_fold
        assert model.params == registry.MODELS.build("xgboost", n_jobs=1).params
        predicted = model.fit(X, y, np.ones(len(y)), n_classes=0, seed=0).predict(X)
        assert predicted.shape == (400, 1) and np.corrcoef(predicted[:, 0], y)[0, 1] > 0.9
        assert type(model._estimator).__name__ == "XGBRegressor"

        stopped = registry.MODELS.build("xgboost_regressor", early_stopping_rounds=5, n_estimators=300, n_jobs=1)
        try:
            stopped.fit(X, y, n_classes=0, seed=0)
            raise SystemExit("no tuning fold was refused")
        except ValueError:
            pass
        stopped.fit(X, y, X_tune=Xt, y_tune=yt, w_tune=np.ones(400), n_classes=0, seed=0)
        n = stopped.iterations_chosen()
        assert n == stopped.chosen()["best_iteration"] + 1 and n < 300
        curve = stopped.curve()
        assert curve and {{s for s, _, _ in curve}} == {{"select"}}
        # The curve's last loss is XGBoost's RMSE on the tuning fold's own numbers, not their int64 truncation.
        last = curve[-1][2]
        at_last = stopped._estimator.predict(Xt, iteration_range=(0, len(curve)))
        assert abs(last - float(np.sqrt(np.mean((at_last - yt) ** 2)))) < 1e-4, last
        assert abs(last - float(np.sqrt(np.mean((at_last - np.floor(yt)) ** 2)))) > 1e-3
        refit = table_models.fixed_iteration_params("xgboost_regressor", stopped.params, n)
        assert refit["n_estimators"] == n and refit["early_stopping_rounds"] is None

        directory = pathlib.Path({str(tmp_path)!r}) / "model"
        assert artifacts.save_model(directory, stopped, key="xgboost_regressor") == "xgboost_json"
        loaded = artifacts.load_model(directory)
        assert loaded.key == "xgboost_regressor" and type(loaded._estimator).__name__ == "XGBRegressor"
        np.testing.assert_allclose(loaded.predict(Xt), stopped.predict(Xt), rtol=0, atol=1e-6)
        print(json.dumps({{"n": n, "files": sorted(p.name for p in directory.iterdir())}}))
    """)
    record = json.loads(out.strip().splitlines()[-1])
    # XGBoost's own JSON beside the wrapper, and the checksum of both written last (artifacts.WRITTEN_NAME).
    assert record["files"] == ["model.json", "wrapper.json", "written.json"] and record["n"] >= 1


def test_the_boosting_and_kept_format_lists_know_the_regressors():
    assert {"xgboost", "xgboost_regressor", "hgb", "hgb_regressor"} <= set(table_models.BOOSTING)
    assert table_models.XGBOOST_ESTIMATORS == {"xgboost": "XGBClassifier", "xgboost_regressor": "XGBRegressor"}
    assert "xgboost_regressor" in table_models._ITERATION_PARAMS
    with pytest.raises(ValueError, match="no early stopping"):
        table_models.fixed_iteration_params("random_forest_regressor", {}, 5)


def test_a_kept_xgboost_wrapper_naming_another_key_is_refused(tmp_path):
    from riseup.models.io import artifacts

    directory = tmp_path / "model"
    directory.mkdir()
    (directory / artifacts.XGBOOST_NAME).write_text("{}", encoding="utf-8", newline="\n")
    (directory / artifacts.WRAPPER_NAME).write_text(json.dumps({"key": "hgb", "params": {}, "n_classes": 2}), encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match="an XGBoost model is one of"):
        artifacts.load_model(directory)


def test_the_table_regressors_are_kept_and_reload(tmp_path):
    from riseup.models.io import artifacts

    X, y = _table()
    for key, params in (("random_forest_regressor", {"n_estimators": 10, "n_jobs": 1}),
                        ("sklearn_regressor", {"estimator": "sklearn.linear_model.LinearRegression"})):
        model = registry.MODELS.build(key, **params).fit(X, y, np.ones(len(y)), n_classes=0, seed=0)
        assert artifacts.save_model(tmp_path / key, model, key=key) == "skops"
        loaded = artifacts.load_model(tmp_path / key)
        np.testing.assert_allclose(loaded.predict(X), model.predict(X), rtol=0, atol=1e-12)
