"""Balance between two groups: the standardised mean difference, one definition.

A **standardised mean difference** (SMD) says how far apart two groups sit on a
variable, in units of its spread: ``0.1`` is the usual rule of thumb for "well
balanced". Two places measure balance this way and must agree on what the
number means:

- a cohort's own split and matching, which balance the split and the matched
  sets on covariates;
- the experiment's balance report (``riseup.analysis.balance``), which
  measures the calendar inputs and covariates a model reads on the units actually scored.

The function lives here, in a module that names no cohort, so both import it
(one definition per rule).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["standardised_differences"]


def standardised_differences(values: pd.DataFrame, a: pd.Series, b: pd.Series, *, min_n: int) -> dict:
    """Standardised mean difference of each column of ``values`` between groups ``a`` and ``b``.

    ``(mean_a - mean_b) / sqrt((var_a + var_b) / 2)``, with sample variances, over the rows of
    each group with a value; a 0/1 column gives the usual difference of proportions. A column
    where either group has fewer than ``min_n`` values, or both variances are zero, gives NaN.
    """
    out = {}
    for column in values.columns:
        x, y = values.loc[a.to_numpy(dtype=bool), column].dropna(), values.loc[b.to_numpy(dtype=bool), column].dropna()
        if len(x) < int(min_n) or len(y) < int(min_n):
            out[column] = np.nan
            continue
        pooled = np.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2)
        out[column] = float((x.mean() - y.mean()) / pooled) if pooled > 0 else np.nan
    return out
