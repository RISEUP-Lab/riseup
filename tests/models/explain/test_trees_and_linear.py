"""SHAP for the tree models and the linear reading of the linear models.

What it pins, on inputs whose answers are known (``_known``):

- SHAP's additivity, unit by unit: a tree model's attributions add up to its output (in their own space:
  a boosted classifier's log-odds, a forest's probability, a regressor's number) minus the expected value,
  for ``hgb``, ``xgboost``, ``random_forest`` and their regressors, missing values included;
- a random forest is explained on its pipeline's imputed input, mapped back to the model's names;
- a linear model's coefficients on the standardised inputs are recovered (the true coefficient times
  the column's spread), and its terms add up to its linear predictor;
- the one column a label depends on is the largest mean absolute SHAP value;
- a model of the wrong family is refused, naming the family.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from riseup.models import explain, registry
from riseup.models.explain import frames, linear, tables, trees
from tests.models.explain import _known

pytest.importorskip("shap")

TREES = [("hgb", {"max_iter": 30}), ("xgboost", {"n_estimators": 30}), ("random_forest", {"n_estimators": 20})]
TREE_REGRESSORS = [("hgb_regressor", {"max_iter": 30}), ("xgboost_regressor", {"n_estimators": 30}),
                   ("random_forest_regressor", {"n_estimators": 20, "min_samples_leaf": 5})]


def _fitted(key: str, X: pd.DataFrame, y: np.ndarray, **params):
    model = registry.MODELS.build(key, **params)
    return model.fit(X, y, n_classes=0 if model.output_kind == "regression" else 2, seed=0)


@pytest.mark.parametrize("key, params", TREES + TREE_REGRESSORS, ids=lambda v: v if isinstance(v, str) else "")
def test_a_tree_models_shap_values_add_up_to_its_output_unit_by_unit(key, params):
    if key.startswith("xgboost"):
        pytest.importorskip("xgboost")
    regression = key.endswith("_regressor")
    X, y = _known.linear_values(n=300) if regression else _known.one_feature(n=300, missing=True)
    model = _fitted(key, X, y, **params)
    outputs = ["prediction"] if regression else ["unwell"]
    found = trees.tree_attributions(model, X, outputs=outputs)
    assert found.values.shape == (len(X), X.shape[1], 1)
    total = found.values.sum(axis=1) + found.expected
    np.testing.assert_allclose(total, trees.raw_output(model, X, n_outputs=1), atol=1e-5)
    expected_scale = "target_units" if regression else ("probability" if key == "random_forest" else "log_odds")
    assert found.scale == expected_scale


def test_a_forest_is_explained_on_its_imputed_input_under_the_models_names():
    X, y = _known.one_feature(n=200, missing=True)
    model = _fitted("random_forest", X, y, n_estimators=10)
    found = trees.tree_attributions(model, X, outputs=["unwell"])
    assert list(found.inputs.columns) == list(X.columns)
    assert not found.inputs.isna().any().any()  # the median imputation the forest reads
    hgb = trees.tree_attributions(_fitted("hgb", X, y, max_iter=10), X, outputs=["unwell"])
    assert hgb.inputs.isna().any().any()  # a boosted model reads a missing value as missing


def test_the_column_the_label_depends_on_has_the_largest_mean_absolute_shap_value():
    X, y = _known.one_feature(n=400)
    found = trees.tree_attributions(_fitted("hgb", X, y, max_iter=30), X, outputs=["unwell"])
    rows = frames.mean_abs_rows(found, method="shap", groups={"noise": ["noise_a", "noise_b", "noise_c"]},
                                n_people=len(X))
    tables.assert_importance(rows)
    inputs = rows.loc[rows["kind"] == "input"].set_index("input")["value"]
    assert inputs.idxmax() == "signal"
    local = frames.local_rows(found, _keys(len(X)), method="shap", raw_inputs=X)
    tables.assert_attributions(local)
    assert len(local) == len(X) * X.shape[1]


def test_a_linear_models_coefficients_are_recovered_on_the_standardised_inputs():
    X, y = _known.linear_values(n=3000)
    model = _fitted("ridge", X, y, alpha=1e-6)
    coefficients = linear.coefficients(model, list(X.columns), outputs=["prediction"]).set_index("input")["value"]
    spread = X.std(ddof=0)
    for column, beta in _known.BETA.items():
        assert coefficients[column] == pytest.approx(beta * spread[column], abs=0.01)


@pytest.mark.parametrize("key, regression", [("logreg", False), ("ridge", True)])
def test_a_linear_models_terms_add_up_to_its_linear_predictor(key, regression):
    X, y = _known.linear_values(n=300) if regression else _known.one_feature(n=300, missing=True)
    model = _fitted(key, X, y)
    outputs = ["prediction"] if regression else ["unwell"]
    found = linear.linear_attributions(model, X, outputs=outputs)
    np.testing.assert_allclose(found.values.sum(axis=1) + found.expected,
                               linear.output(model, X, n_outputs=1), atol=1e-9)
    if not regression:  # the predictor is the positive class's log-odds
        p = model.predict(X)[:, 1]
        np.testing.assert_allclose(linear.output(model, X, n_outputs=1)[:, 0], np.log(p / (1 - p)), atol=1e-6)
    assert found.scale == ("target_units" if regression else "log_odds")


def test_a_model_of_another_family_is_refused_naming_the_family():
    X, y = _known.one_feature(n=100)
    with pytest.raises(explain.ExplainRefused, match="tree models"):
        trees.tree_attributions(_fitted("logreg", X, y), X, outputs=["unwell"])
    with pytest.raises(explain.ExplainRefused, match="linear reading"):
        linear.linear_attributions(_fitted("hgb", X, y, max_iter=5), X, outputs=["unwell"])


def _keys(n: int) -> pd.DataFrame:
    start = pd.Timestamp("2031-01-05") + pd.to_timedelta(np.arange(n) * 7, unit="D")
    return pd.DataFrame({"participant_id": [f"kp{i % 50:03d}" for i in range(n)], "window_start": start,
                         "window_end": start + pd.Timedelta(7, "D")})
