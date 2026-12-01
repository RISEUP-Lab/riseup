"""Inputs whose right answers are known, and a lent score, for the explanation methods' tests.

:func:`one_feature` gives units whose class depends on one column only (``signal``)
beside columns of noise; :func:`linear_values` a number that is a known linear
function of the columns. :func:`lent_auroc` and :func:`lent_mae` stand in for what
``riseup.analysis.importance`` lends ``models.explain.permutation`` (the score over
everyone and under each people-resampling draw, greater is better), built from the
same bootstrap functions, so the pure methods are tested without a root.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from riseup.analysis import bootstrap

COLUMNS = ["signal", "noise_a", "noise_b", "noise_c"]


def one_feature(n: int = 400, *, seed: int = 0, missing: bool = False) -> tuple[pd.DataFrame, np.ndarray]:
    """``(X, y)``: ``y`` is 1 exactly where ``signal`` is above 0, plus a little label noise; the rest is noise."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, len(COLUMNS))), columns=COLUMNS)
    y = (X["signal"] + rng.normal(scale=0.2, size=n) > 0).to_numpy(dtype="int64")
    if missing:
        X.iloc[::9, 2] = np.nan
    return X, y


#: The coefficients of :func:`linear_values`, per raw column.
BETA = {"signal": 2.0, "noise_a": -0.3, "noise_b": 0.0, "noise_c": 0.5}


def linear_values(n: int = 2000, *, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    """``(X, y)`` with ``y = sum_j BETA[j] x_j`` plus small noise; each column with its own spread."""
    rng = np.random.default_rng(seed)
    spreads = np.array([1.0, 3.0, 0.5, 2.0])
    X = pd.DataFrame(rng.normal(size=(n, 4)) * spreads, columns=list(BETA))
    y = X.to_numpy() @ np.array(list(BETA.values())) + rng.normal(scale=0.05, size=n)
    return X, y


def _weights(y: np.ndarray, people: np.ndarray, n_draws: int, seed: int) -> np.ndarray:
    strata = bootstrap.cluster_strata(people, y, target_kind="classes")
    return bootstrap.stratified_cluster_weights(people, strata, n_draws, bootstrap.draw_seed(seed, "test"))


def lent_auroc(y: np.ndarray, *, n_draws: int = 20, seed: int = 0):
    """A lent score: AUROC of the positive column over everyone (``"score"``) and under ``n_draws`` draws of
    people (each unit its own person), stratified by class as ``riseup.analysis`` draws them."""
    from sklearn.metrics import roc_auc_score

    people = np.array([f"p{i:04d}" for i in range(len(y))])
    weights = _weights(y, people, n_draws, seed)

    def score(predictions: np.ndarray) -> dict[str, float]:
        s = np.asarray(predictions, dtype="float64")[:, -1]
        out = {"score": float(roc_auc_score(y, s))}
        out.update({f"draw_{b:05d}": float(roc_auc_score(y, s, sample_weight=w)) for b, w in enumerate(weights)})
        return out

    return score


def lent_mae(y: np.ndarray, *, n_draws: int = 20, seed: int = 0):
    """A lent score for a value: minus the mean absolute error (greater is better), over everyone and per draw."""
    people = np.array([f"p{i:04d}" for i in range(len(y))])
    weights = bootstrap.cluster_weights(people, n_draws, bootstrap.draw_seed(seed, "test"))

    def score(predictions: np.ndarray) -> dict[str, float]:
        error = np.abs(np.asarray(predictions, dtype="float64")[:, 0] - y)
        out = {"score": -float(error.mean())}
        out.update({f"draw_{b:05d}": -float(np.average(error, weights=w)) for b, w in enumerate(weights)})
        return out

    return score


def interval(draws: np.ndarray) -> tuple[float, float]:
    return bootstrap.percentile_interval(draws, 0.05)
