"""Regression metrics, with participant-clustered uncertainty.

🛑 **No result without its uncertainty, and the cluster is the
participant.** A window-level bootstrap resamples rows that are not independent
-- at ``step_size=1`` consecutive windows of one person share 86 % of their
input -- and produces an interval far narrower than the truth. Resampling
*participants* respects the dependence, and is the same reasoning that puts the
train/test split on ``participant_id``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["masked_mse", "skill", "clustered_interval"]

#: Bootstrap resamples. 1,000 is the usual floor for a percentile interval; it
#: costs nothing here because each resample is a groupby over a small frame.
DEFAULT_N_BOOTSTRAP: int = 1000


def masked_mse(predicted: np.ndarray, observed: np.ndarray) -> float:
    """Mean squared error over the rows given, which are already the observed ones."""
    if len(predicted) == 0:
        return float("nan")
    return float(np.mean((np.asarray(predicted) - np.asarray(observed)) ** 2))


def skill(model_error: float, control_error: float) -> float:
    """Fraction of a control's error removed. ``0`` is *no better than the control*.

    Returns ``nan`` when the control is itself perfect, since the ratio is then
    undefined rather than infinite.
    """
    if not np.isfinite(control_error) or control_error <= 0:
        return float("nan")
    return float(1.0 - model_error / control_error)


def clustered_interval(
    df: pd.DataFrame,
    *,
    value_column: str,
    cluster_column: str = "participant_id",
    statistic=np.mean,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """A participant-clustered bootstrap percentile interval.

    Resamples **participants** with replacement, not rows, so the interval
    reflects how much the estimate would move on a different sample of people --
    which is the population the claim is about.

    Returns
    -------
    (estimate, ci_low, ci_high)
        ``nan`` bounds when there are too few clusters to resample meaningfully.
    """
    if df.empty:
        return float("nan"), float("nan"), float("nan")

    values = df[value_column].to_numpy()
    estimate = float(statistic(values))

    groups = [g[value_column].to_numpy() for _, g in df.groupby(cluster_column)]
    if len(groups) < 2:
        # One cluster is not a sample of clusters. Report the estimate with no
        # interval rather than an interval of width zero, which would read as
        # certainty.
        return estimate, float("nan"), float("nan")

    rng = np.random.default_rng(seed)
    n = len(groups)
    draws = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        picked = rng.integers(0, n, size=n)
        draws[i] = statistic(np.concatenate([groups[j] for j in picked]))
    low, high = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return estimate, float(low), float(high)
