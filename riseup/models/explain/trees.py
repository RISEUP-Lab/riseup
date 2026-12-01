"""SHAP for the tree models: each input's push on each unit's prediction, adding up to it exactly.

**SHAP's ``TreeExplainer``** (Lundberg et al.,
the ``shap`` package of ``riseup[explain]``), wrapped: it computes exact Shapley
values of a tree ensemble's output, so a unit's attributions add up to its
prediction minus the expected value (SHAP's additivity; :func:`raw_output` is
the number they add up to, and a test holds it unit by unit).

**The model's own input.** The attributions are of the estimator itself, on
the input it reads: a random forest's after its pipeline's median imputation
(``tabular.models._impute``), the boosted models' as given (they read a
missing value as missing, natively). The columns keep the model's names
(the imputer keeps every column, ``keep_empty_features=True``), so an
attribution is mapped back to its input by position.

**The space attributions are in** (``tables.SCALES``), which is the
explainer's own default for each estimator: a boosted classifier's
(``hgb``, ``xgboost``) **log-odds**, its raw output before the logistic
function, where its trees add; a random forest classifier's **probability**,
its trees' mean; a regressor's number in the **target's units**. A binary
task's attributions are of its positive class (class index 1, the output
``fit.output_names`` writes); a multiclass task's of every class.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from riseup.models import explain
from riseup.models.explain.frames import Attributions

__all__ = ["TREE_MODELS", "raw_output", "tree_attributions"]

#: The registered table models SHAP's ``TreeExplainer`` explains exactly (``registry.MODELS`` keys).
TREE_MODELS: tuple[str, ...] = ("hgb", "hgb_regressor", "xgboost", "xgboost_regressor", "random_forest",
                                "random_forest_regressor")

#: The models whose classifier's raw output is a probability (the trees' mean), not log-odds.
_FOREST_CLASSIFIERS: tuple[str, ...] = ("random_forest",)


def _split(model) -> tuple[object, object]:
    """The estimator a table model wraps, as (its input transformation or ``None``, the tree ensemble)."""
    estimator = model._estimator
    if type(estimator).__name__ == "Pipeline":
        return estimator[:-1], estimator[-1]
    return None, estimator


def _scale(model) -> str:
    if model.output_kind == "regression":
        return "target_units"
    return "probability" if model.key in _FOREST_CLASSIFIERS else "log_odds"


def _transformed(model, X: pd.DataFrame) -> pd.DataFrame:
    transform, _ = _split(model)
    if transform is None:
        return X.astype("float64")
    return pd.DataFrame(np.asarray(transform.transform(X), dtype="float64"), columns=X.columns, index=X.index)


def _as_read(model, inputs: pd.DataFrame):
    """The inputs as the ensemble is handed them: an array behind a pipeline (fitted on its imputer's output, which
    carries no column names), the frame otherwise."""
    transform, _ = _split(model)
    return inputs if transform is None else inputs.to_numpy()


def tree_attributions(model, X: pd.DataFrame, *, outputs: list[str]) -> Attributions:
    """Exact SHAP values of a kept tree model on ``X`` (module docstring).

    Parameters
    ----------
    model : tabular.models.TableModel
        A fitted model of :data:`TREE_MODELS`.
    X : pandas.DataFrame
        The units' inputs, the model's columns in its order.
    outputs : list of str
        The outputs explained, as ``fit.output_names`` names them: one for a
        binary or value task, every class (in the model's class order) for a
        multiclass one.

    Raises
    ------
    explain.ExplainRefused
        A model that is not a tree model, or ``shap`` not installed.
    """
    if model.key not in TREE_MODELS:
        raise explain.ExplainRefused(f"SHAP's TreeExplainer explains the tree models {list(TREE_MODELS)}; "
                                     f"{model.key!r} is not one")
    shap = explain.require("shap")
    _, ensemble = _split(model)
    inputs = _transformed(model, X)
    explainer = shap.TreeExplainer(ensemble)
    values = np.asarray(explainer.shap_values(_as_read(model, inputs)), dtype="float64")
    expected = np.atleast_1d(np.asarray(explainer.expected_value, dtype="float64"))
    if values.ndim == 2:  # one output: a regressor's, or a boosted binary classifier's positive class
        values, expected = values[:, :, None], expected[-1:]
    elif len(outputs) == 1:  # a forest's binary classifier: both classes, the positive one is index 1
        values, expected = values[:, :, 1:2], expected[1:2]
    if values.shape[2] != len(outputs):
        raise explain.ExplainRefused(f"SHAP gave {values.shape[2]} output(s) for {len(outputs)} explained")
    return Attributions(values=values, expected=expected, inputs=inputs, names=[str(c) for c in X.columns],
                        outputs=list(outputs), scale=_scale(model))


def raw_output(model, X: pd.DataFrame, *, n_outputs: int) -> np.ndarray:
    """``(n_units, n_outputs)``: the number a tree model's attributions add up to, in their space.

    A boosted classifier's log-odds (``decision_function``, or XGBoost's
    margin), a forest's probability, a regressor's prediction.
    """
    _, ensemble = _split(model)
    inputs = _as_read(model, _transformed(model, X))
    if model.output_kind == "regression":
        out = ensemble.predict(inputs)
    elif model.key in _FOREST_CLASSIFIERS:
        out = ensemble.predict_proba(inputs)
        out = out[:, 1:] if n_outputs == 1 else out
    elif hasattr(ensemble, "decision_function"):
        out = ensemble.decision_function(inputs)
    else:
        out = ensemble.predict(inputs, output_margin=True)
    return np.asarray(out, dtype="float64").reshape(len(X), n_outputs)
