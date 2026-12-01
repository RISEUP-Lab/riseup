"""The trust rule a kept ``skops`` file is loaded under.

``artifacts.TRUSTED_TYPES`` is an exact list: skops's own defaults are trusted, and beyond
them only the names listed there, each with its reason. What it pins:

- every listed name is exact (a class, by its full dotted name) and carries a reason;
- every table model a rung can keep loads and predicts exactly as it did when kept: the
  registry's table models, and every scikit-learn classifier the generic ``sklearn`` rung
  builds with its defaults, plus the constructor arguments that change what a fitted model
  holds (a nearest-neighbours index and its metric, an MLP's solver, a calibration method,
  a Gaussian process's multi-class rule), with two classes and with three;
- the ``*CV`` estimators a generic rung refuses (they choose a setting by cross-validation inside
  their own fit) are left out, and each is refused, so a newer scikit-learn's is too;
- the same for the regressors: the registry's table
  regressors, and every scikit-learn regressor the generic ``sklearn_regressor`` rung builds
  (``all_estimators(type_filter="regressor")``), with the arguments that change what it holds
  (a Tweedie loss's link, a nearest-neighbours index, an MLP's solver), on one target;
- a model needing a type off the list is still kept (the experiment does not hang on it),
  with a warning naming the type, and refused when loaded, naming it.

The crafted files that would run code when loaded are refused in ``test_apply.py``, through
``artifacts.load_model`` and ``riseup.run.apply``.
"""

from __future__ import annotations

import importlib
import warnings

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("skops")

from riseup.models import registry  # noqa: E402
from riseup.models.io import artifacts  # noqa: E402

#: Classifiers the generic rung cannot keep: each needs an estimator object, which a spec's JSON cannot give.
_NEEDS_AN_ESTIMATOR = {"ClassifierChain", "FixedThresholdClassifier", "MultiOutputClassifier", "OneVsOneClassifier",
                       "OneVsRestClassifier", "OutputCodeClassifier", "SelfTrainingClassifier", "StackingClassifier",
                       "TunedThresholdClassifierCV", "VotingClassifier"}


def _chooses_by_cv(name: str) -> bool:
    """A ``*CV`` estimator that a generic rung refuses (``tabular.models.FOLDS_THAT_FIT`` choose nothing)."""
    from riseup.models.tabular import models as table_models

    return name.endswith("CV") and name not in table_models.FOLDS_THAT_FIT


def _generic_rung_defaults() -> list[tuple[str, dict]]:
    from sklearn.utils import all_estimators

    out = []
    for name, cls in all_estimators(type_filter="classifier"):
        if name in _NEEDS_AN_ESTIMATOR or _chooses_by_cv(name):
            continue
        out.append((f"sklearn.{cls.__module__.split('.')[1]}.{name}", {}))
    return out


#: Constructor arguments that change which types a fitted model holds.
_VARIANTS: list[tuple[str, dict]] = [
    *[("sklearn.neighbors.KNeighborsClassifier", {"algorithm": algorithm, "metric": metric})
      for algorithm in ("ball_tree", "kd_tree", "brute")
      for metric in ("euclidean", "manhattan", "chebyshev", "minkowski")],
    ("sklearn.neighbors.KNeighborsClassifier", {"algorithm": "ball_tree", "p": 3}),
    ("sklearn.neighbors.RadiusNeighborsClassifier", {"algorithm": "ball_tree", "radius": 50.0}),
    ("sklearn.neural_network.MLPClassifier", {"solver": "sgd", "max_iter": 30}),
    ("sklearn.neural_network.MLPClassifier", {"solver": "lbfgs", "max_iter": 30}),
    *[("sklearn.calibration.CalibratedClassifierCV", {"method": method, "ensemble": ensemble})
      for method in ("sigmoid", "isotonic", "temperature") for ensemble in (True, False)],
    ("sklearn.gaussian_process.GaussianProcessClassifier", {"multi_class": "one_vs_one"}),
]

_REGISTRY_MODELS: list[tuple[str, dict]] = [
    ("hgb", {"max_iter": 10}), ("hgb", {"max_iter": 30, "early_stopping": True}), ("logreg", {}),
    ("random_forest", {"n_estimators": 5}), ("dummy_prior", {}), ("dummy_random", {}),
]

_CASES = ([(key, params) for key, params in _REGISTRY_MODELS]
          + [("sklearn", {"estimator": e, "estimator_params": p}) for e, p in _generic_rung_defaults() + _VARIANTS])


#: Regressors the generic regressor rung cannot keep with its defaults, each with the reason: an estimator object
#: (which a spec's JSON cannot give), several targets at once (a value task has one), or, for the two
#: decompositions, two components by default where one target allows one (kept below with ``n_components=1``).
_REGRESSOR_NEEDS_AN_ESTIMATOR = {"MultiOutputRegressor", "RegressorChain", "StackingRegressor", "VotingRegressor"}
_SEVERAL_TARGETS = {"MultiTaskElasticNet", "MultiTaskElasticNetCV", "MultiTaskLasso", "MultiTaskLassoCV"}
_ONE_COMPONENT = {"CCA", "PLSCanonical"}
#: Reads one column only (a rung with a one-column source): kept below on one column.
_ONE_COLUMN = {"IsotonicRegression"}


def _sklearn_path(cls) -> str:
    return f"sklearn.{cls.__module__.split('.')[1]}.{cls.__name__}"


def _generic_regressor_defaults() -> list[tuple[str, dict]]:
    from sklearn.utils import all_estimators

    skipped = _REGRESSOR_NEEDS_AN_ESTIMATOR | _SEVERAL_TARGETS | _ONE_COMPONENT
    return [(_sklearn_path(cls), {}) for name, cls in all_estimators(type_filter="regressor")
            if name not in skipped and not _chooses_by_cv(name)]


#: Constructor arguments that change which types a fitted regressor holds.
_REGRESSOR_VARIANTS: list[tuple[str, dict]] = [
    *[("sklearn.linear_model.TweedieRegressor", {"power": power, "link": link})
      for power in (0, 1.5, 3) for link in ("auto", "identity", "log")],
    *[("sklearn.neighbors.KNeighborsRegressor", {"algorithm": algorithm, "metric": metric})
      for algorithm in ("ball_tree", "kd_tree", "brute")
      for metric in ("euclidean", "manhattan", "chebyshev", "minkowski")],
    ("sklearn.neighbors.KNeighborsRegressor", {"algorithm": "ball_tree", "p": 3}),
    ("sklearn.neighbors.RadiusNeighborsRegressor", {"algorithm": "ball_tree", "radius": 50.0}),
    ("sklearn.neural_network.MLPRegressor", {"solver": "sgd", "max_iter": 30}),
    ("sklearn.neural_network.MLPRegressor", {"solver": "lbfgs", "max_iter": 30}),
    ("sklearn.cross_decomposition.CCA", {"n_components": 1}),
    ("sklearn.cross_decomposition.PLSCanonical", {"n_components": 1}),
    *[("sklearn.ensemble.HistGradientBoostingRegressor", {"loss": loss})
      for loss in ("absolute_error", "gamma", "poisson")],
]

_REGISTRY_REGRESSORS: list[tuple[str, dict]] = [
    ("hgb_regressor", {"max_iter": 10}), ("hgb_regressor", {"max_iter": 30, "early_stopping": True}), ("ridge", {}),
    ("random_forest_regressor", {"n_estimators": 5}), ("dummy_mean", {}), ("dummy_median", {}),
]

_REGRESSOR_CASES = ([(key, params) for key, params in _REGISTRY_REGRESSORS]
                    + [("sklearn_regressor", {"estimator": e, "estimator_params": p})
                       for e, p in _generic_regressor_defaults() + _REGRESSOR_VARIANTS])


def _data(n_classes: int) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(0)
    X = pd.DataFrame(np.abs(rng.normal(size=(150, 4))), columns=list("abcd"))
    X.iloc[3, 1] = np.nan
    y = pd.qcut(X["a"], n_classes, labels=False).to_numpy()
    return X, y


def _fitted(key: str, params: dict, n_classes: int):
    X, y = _data(n_classes)
    model = registry.MODELS.build(key, **params)
    kwargs = {"X_tune": X, "y_tune": y} if model.uses_tuning_fold else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # convergence and the like, on 150 invented rows
        model.fit(X, y, None, n_classes=n_classes, seed=0, **kwargs)
    return model, X


def _regression_data() -> tuple[pd.DataFrame, np.ndarray]:
    """150 invented rows and a positive number per row (so a Poisson, Gamma or Tweedie loss can fit it)."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(np.abs(rng.normal(size=(150, 4))), columns=list("abcd"))
    X.iloc[3, 1] = np.nan
    return X, 1.0 + 2.0 * X["a"].to_numpy() + np.abs(rng.normal(size=150))


def _fitted_regressor(key: str, params: dict):
    X, y = _regression_data()
    if params.get("estimator", "").rsplit(".", 1)[-1] in _ONE_COLUMN:
        X = X[["a"]]
    model = registry.MODELS.build(key, **params)
    kwargs = {"X_tune": X, "y_tune": y} if model.uses_tuning_fold else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X, y, None, n_classes=0, seed=0, **kwargs)
    return model, X


def test_every_trusted_type_is_an_exact_class_name_with_a_reason():
    assert set(artifacts.TRUSTED_WRAPPERS) <= set(artifacts.TRUSTED_TYPES)
    for name, reason in artifacts.TRUSTED_TYPES.items():
        assert isinstance(reason, str) and reason.strip(), name
        module, _, attribute = name.rpartition(".")
        if name == "sklearn.calibration._TemperatureScaling" and not hasattr(importlib.import_module(module),
                                                                             attribute):
            continue  # a scikit-learn older than its 'temperature' method
        assert isinstance(getattr(importlib.import_module(module), attribute), type), name
    assert not hasattr(artifacts, "TRUSTED_LIBRARIES"), "no library is trusted whole"


def test_the_list_a_file_is_loaded_with_does_not_depend_on_the_file():
    assert artifacts.trusted_types([]) == sorted(artifacts.TRUSTED_TYPES)
    assert artifacts.trusted_types(["numpy.dtype"]) == sorted(artifacts.TRUSTED_TYPES)
    with pytest.raises(artifacts.UntrustedModel, match=r"scipy\.stats\._continuous_distns\.norm_gen"):
        artifacts.trusted_types(["numpy.dtype", "scipy.stats._continuous_distns.norm_gen"])


@pytest.mark.parametrize("n_classes", [2, 3])
@pytest.mark.parametrize(("key", "params"), _CASES,
                         ids=[f"{k}:{p.get('estimator', '').rsplit('.', 1)[-1]}{p.get('estimator_params', p)}"
                              for k, p in _CASES])
def test_every_table_model_a_rung_can_keep_loads_and_predicts_the_same(tmp_path, key, params, n_classes):
    if n_classes == 3 and params.get("estimator_params", {}).get("multi_class") == "one_vs_one":
        pytest.skip("scikit-learn gives no probabilities for three classes under one_vs_one: nothing to score")
    model, X = _fitted(key, params, n_classes)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert artifacts.save_model(tmp_path / "model", model, key=key) == "skops"
    assert not [w for w in caught if "TRUSTED_TYPES" in str(w.message)], [str(w.message) for w in caught]
    loaded = artifacts.load_model(tmp_path / "model")
    # The units' key, which the random floor scores by (and every other model ignores).
    starts = pd.Timestamp("2031-01-06") + pd.to_timedelta(7 * np.arange(len(X)), "D")
    keys = pd.DataFrame({"participant_id": pd.array(["kt000"] * len(X), dtype="string"), "window_start": starts,
                         "window_end": starts + pd.Timedelta(7, "D")})
    # Not bit for bit: a forest sums its trees' probabilities in threads, in no fixed order, call to call.
    np.testing.assert_allclose(loaded.predict_proba(X, keys=keys), model.predict_proba(X, keys=keys), rtol=0,
                               atol=1e-12)


def test_a_model_needing_a_type_off_the_list_is_kept_with_a_warning_and_refused_when_loaded(tmp_path):
    model, _ = _fitted("sklearn", {"estimator": "sklearn.neighbors.KNeighborsClassifier",
                                   "estimator_params": {"algorithm": "ball_tree", "metric": "canberra"}}, 2)
    with pytest.warns(UserWarning, match=r"CanberraDistance64"):
        artifacts.save_model(tmp_path / "model", model, key="sklearn")
    assert (tmp_path / "model" / artifacts.SKOPS_NAME).is_file()
    with pytest.raises(artifacts.UntrustedModel, match=r"CanberraDistance64"):
        artifacts.load_model(tmp_path / "model")


def test_the_regressors_left_out_are_named_and_every_other_one_is_kept():
    """Every scikit-learn regressor is either a case below or left out with its reason, so a regressor a newer
    scikit-learn adds is a case, never silently skipped."""
    from sklearn.utils import all_estimators

    names = {name for name, _ in all_estimators(type_filter="regressor")}
    left_out = _REGRESSOR_NEEDS_AN_ESTIMATOR | _SEVERAL_TARGETS | _ONE_COMPONENT
    assert left_out | _ONE_COLUMN <= names
    kept = {p["estimator"].rsplit(".", 1)[-1] for k, p in _REGRESSOR_CASES if k == "sklearn_regressor"}
    refused = {name for name in names if _chooses_by_cv(name)} - _SEVERAL_TARGETS
    assert names == kept | refused | (_REGRESSOR_NEEDS_AN_ESTIMATOR | _SEVERAL_TARGETS)


def _cv_estimators() -> list[tuple[str, str]]:
    from sklearn.utils import all_estimators

    left_out = _NEEDS_AN_ESTIMATOR | _REGRESSOR_NEEDS_AN_ESTIMATOR | _SEVERAL_TARGETS
    return [(kind, _sklearn_path(cls)) for kind in ("classifier", "regressor")
            for name, cls in all_estimators(type_filter=kind) if _chooses_by_cv(name) and name not in left_out]


@pytest.mark.parametrize(("kind", "estimator"), _cv_estimators(), ids=lambda v: v.rsplit(".", 1)[-1])
def test_every_estimator_choosing_by_cross_validation_is_refused(kind, estimator):
    from riseup.models.tabular import models as table_models

    build = table_models.sklearn_estimator if kind == "classifier" else table_models.sklearn_regressor_estimator
    with pytest.raises(ValueError, match="chooses a setting by its own cross-validation"):
        build(estimator=estimator)


@pytest.mark.parametrize(("key", "params"), _REGRESSOR_CASES,
                         ids=[f"{k}:{p.get('estimator', '').rsplit('.', 1)[-1]}{p.get('estimator_params', p)}"
                              for k, p in _REGRESSOR_CASES])
def test_every_table_regressor_a_rung_can_keep_loads_and_predicts_the_same(tmp_path, key, params):
    model, X = _fitted_regressor(key, params)
    assert model.output_kind == "regression"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert artifacts.save_model(tmp_path / "model", model, key=key) == "skops"
    assert not [w for w in caught if "TRUSTED_TYPES" in str(w.message)], [str(w.message) for w in caught]
    loaded = artifacts.load_model(tmp_path / "model")
    assert loaded.key == key and loaded.output_kind == "regression"
    # Not bit for bit: a forest sums its trees' predictions in threads, in no fixed order, call to call.
    np.testing.assert_allclose(loaded.predict(X), model.predict(X), rtol=0, atol=1e-12)
