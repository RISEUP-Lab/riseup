"""The linear models: coefficients on the standardised inputs, and each input's term per unit.

A linear model (``logreg``, ``ridge``) is median
imputation, standardisation and a linear predictor (``tabular.models._impute``):
on the standardised input *z* its output is ``b + sum_j w_j z_j`` -- the
log-odds of the positive class (each class's, multinomially, for a multiclass
task) or the predicted number. So:

- **global**: the coefficient ``w_j`` on the standardised input, signed
  (statistic ``coefficient``): the change in output for one standard deviation
  of the input, with the others held;
- **local**: the term ``w_j z_j`` for each unit. This is linear SHAP with the
  inputs independent (Lundberg and Lee 2017): the scaler centres each input on
  its fit rows' mean, so ``z_j`` is the unit's distance from the mean the model
  was fitted around, and a unit's terms add up to its output minus the
  intercept (:func:`linear_attributions`' ``expected``). No dependency beyond
  scikit-learn's own fitted attributes.

A probe over a foundation model's **embeddings** (``embeddings:<run>``) reads
embedding dimensions, which are not interpretable one by one; explaining one
is refused by ``models.explain.explanations`` until its global reading (each channel
permuted through the frozen embedder) is built.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from riseup.models import explain
from riseup.models.explain.frames import Attributions

__all__ = ["LINEAR_MODELS", "coefficients", "linear_attributions", "output"]

#: The registered table models read as a standardised linear predictor (``registry.MODELS`` keys).
LINEAR_MODELS: tuple[str, ...] = ("logreg", "ridge")


def _parts(model):
    """(imputation and scaling, the linear estimator) of a kept linear model."""
    if model.key not in LINEAR_MODELS:
        raise explain.ExplainRefused(f"the linear reading is for {list(LINEAR_MODELS)}; {model.key!r} is not one")
    pipeline = model._estimator
    return pipeline[:-1], pipeline[-1]


def _weights(estimator, n_outputs: int) -> tuple[np.ndarray, np.ndarray]:
    """``(n_inputs, n_outputs)`` coefficients and ``(n_outputs,)`` intercepts, in the outputs' order."""
    coef = np.atleast_2d(np.asarray(estimator.coef_, dtype="float64"))
    intercept = np.atleast_1d(np.asarray(estimator.intercept_, dtype="float64"))
    if coef.shape[0] != n_outputs:
        raise explain.ExplainRefused(f"the linear model holds {coef.shape[0]} coefficient row(s) for {n_outputs} "
                                     "output(s) explained")
    return coef.T, intercept


def linear_attributions(model, X: pd.DataFrame, *, outputs: list[str]) -> Attributions:
    """Each unit's terms ``w_j z_j`` (module docstring), in log-odds (``logreg``) or the target's units (``ridge``).

    Parameters
    ----------
    model : tabular.models.TableModel
        A fitted model of :data:`LINEAR_MODELS`.
    X : pandas.DataFrame
        The units' inputs, the model's columns in its order.
    outputs : list of str
        The outputs explained (``fit.output_names``).
    """
    transform, estimator = _parts(model)
    z = pd.DataFrame(np.asarray(transform.transform(X), dtype="float64"), columns=X.columns, index=X.index)
    weights, intercept = _weights(estimator, len(outputs))
    values = z.to_numpy()[:, :, None] * weights[None, :, :]
    scale = "target_units" if model.output_kind == "regression" else "log_odds"
    return Attributions(values=values, expected=intercept, inputs=z, names=[str(c) for c in X.columns],
                        outputs=list(outputs), scale=scale)


def coefficients(model, names: list[str], *, outputs: list[str]) -> pd.DataFrame:
    """The signed coefficient of each input on its standardised value, per output.

    Returns
    -------
    pandas.DataFrame
        ``input``, ``output``, ``value``.
    """
    _, estimator = _parts(model)
    weights, _ = _weights(estimator, len(outputs))
    return pd.DataFrame([{"input": name, "output": output, "value": float(weights[j, o])}
                         for o, output in enumerate(outputs) for j, name in enumerate(names)],
                        columns=["input", "output", "value"])


def output(model, X: pd.DataFrame, *, n_outputs: int) -> np.ndarray:
    """``(n_units, n_outputs)``: the linear predictor the terms add up to (log-odds, or the number)."""
    transform, estimator = _parts(model)
    z = np.asarray(transform.transform(X), dtype="float64")
    weights, intercept = _weights(estimator, n_outputs)
    return z @ weights + intercept
