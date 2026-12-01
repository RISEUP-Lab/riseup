"""The forecasters of the per-person scorer: a feature's value expected today.

A forecaster reads the **reference days** (the past days the detector currently learns from) and
gives, per feature, today's **forecast**; the **residual** is observed minus forecast. Two are built,
each a model of its own:

- **F-a**, ``median``: the reference median of the feature. Its score is then today's percentile
  among the reference days.
- **F-b**, ``median_weekend``: the reference median plus a **weekend offset** on a weekend window
  (the reference's weekend median minus its weekday median). A window dated Saturday or Sunday is
  the weekend's: it holds Friday's or Saturday's night. On a weekday window the offset is 0. A
  member that cannot form its offset -- a feature with no weekend or no weekday value among the
  reference days -- gives no forecast for that feature that day (it is not *ready*).

A **circular** feature (``windowing/features/day.CIRCULAR``: the peak-activity hour, period 24) is
forecast by its **circular median** -- the observed value with the least summed circular distance
to the others, the smallest on a tie -- its offset is a circular difference, and its residual is
wrapped to ± half a period (``windowing/features/day.wrap``), so 23:00 against a forecast of 01:00 is
−2 hours. A tie is two summed distances within :func:`tie_margin` of each other, so float rounding
never decides it: the two middle values of an even count often tie exactly, and the batched circular
median (``common_mode._circular_medians``) adds the same distances in another order.

Pure functions over arrays: no state, no I/O. The scorer (:mod:`.scorer`) holds the reference.
"""

from __future__ import annotations

import numpy as np

# A circular difference is the circular features' fact (windowing/features/day), re-exported for the scorer.
from riseup.preprocessing.windowing.features.day import wrap

__all__ = ["FORECASTERS", "TIE_RTOL", "circular_median", "forecast", "tie_margin", "wrap"]

#: The forecasters a stream model names (``models.registry``: ``median_forecaster`` runs ``median``,
#: ``median_weekend_forecaster`` runs ``median_weekend``, ``forecaster_ensemble`` both under one gate).
FORECASTERS: tuple[str, ...] = ("median", "median_weekend")
#: Two candidates of a circular median tie when their summed distances differ by at most this fraction of
#: ``count × period`` (:func:`tie_margin`), the scale of a summed distance (which is at most half of it). Float
#: rounding errs by about 1e-16 of that scale, and a real difference this small decides nothing: over 365 values of an
#: hour of the day, 1e-9 × 365 × 24 h is 0.03 s.
TIE_RTOL: float = 1e-9


def tie_margin(count: np.ndarray | int, period: float) -> np.ndarray | float:
    """The largest gap between two summed circular distances over ``count`` values that is still a tie
    (:data:`TIE_RTOL` × ``count`` × ``period``): one definition for :func:`circular_median` and its batched form
    (``common_mode._circular_medians``), whose sums are formed in different orders and so round differently."""
    return TIE_RTOL * np.asarray(count, dtype="float64") * float(period)


def circular_median(values: np.ndarray, period: float) -> float:
    """The circular median of ``values`` (NaN ignored): the observed value with the least summed circular distance.

    The smallest such value on a tie (summed distances within :func:`tie_margin` of the least), so the rule is
    deterministic and float rounding never picks; NaN when no value is observed.
    """
    v = np.asarray(values, dtype="float64")
    v = np.mod(v[~np.isnan(v)], period)
    if v.size == 0:
        return float("nan")
    candidates, counts = np.unique(v, return_counts=True)
    distance = np.abs(wrap(candidates[:, None] - candidates[None, :], period))
    cost = distance @ counts
    tied = cost <= cost.min() + tie_margin(v.size, period)          # candidates ascend: the first is the smallest
    return float(candidates[int(np.argmax(tied))])


def _medians(reference: np.ndarray, period: float | None) -> np.ndarray:
    """Each column's (circular) median over the reference rows, NaN ignored; NaN for a column with no value.

    The linear median is ``numpy.nanmedian``'s value (the mean of the two middle values of an even count),
    computed by one sort of the columns, NaN sorting last.
    """
    n_rows, n_cols = reference.shape
    if n_rows == 0:
        return np.full(n_cols, np.nan)
    if period is not None:
        return np.array([circular_median(reference[:, j], period) for j in range(n_cols)])
    ordered = np.sort(reference, axis=0)
    count = (~np.isnan(reference)).sum(axis=0)
    columns = np.arange(n_cols)
    low = ordered[np.clip((count - 1) // 2, 0, None), columns]
    high = ordered[np.clip(count // 2, 0, n_rows - 1), columns]
    return np.where(count > 0, (low + high) / 2.0, np.nan)


def forecast(name: str, reference: np.ndarray, weekend: np.ndarray, *, today_weekend: bool,
             periods: np.ndarray) -> np.ndarray:
    """Today's forecast of every feature by forecaster ``name`` (module docstring).

    Parameters
    ----------
    name : str
        One of :data:`FORECASTERS`.
    reference : numpy.ndarray
        ``(r, F)`` float64: the feature values of the ``r`` reference days, NaN where missing.
    weekend : numpy.ndarray
        ``(r,)`` bool: which reference days are weekend windows.
    today_weekend : bool
        Whether today's window is a weekend's.
    periods : numpy.ndarray
        ``(F,)`` float64: each feature's period, NaN for a linear feature.

    Returns
    -------
    numpy.ndarray
        ``(F,)`` float64, NaN where no forecast is formed.

    Raises
    ------
    ValueError
        An unknown forecaster.
    """
    if name not in FORECASTERS:
        raise ValueError(f"unknown forecaster {name!r}; known: {list(FORECASTERS)}")
    n_features = reference.shape[1]
    out = np.full(n_features, np.nan)
    linear = np.isnan(periods)
    if linear.any():
        out[linear] = _medians(reference[:, linear], None)
    for j in np.flatnonzero(~linear):
        out[j] = circular_median(reference[:, j], float(periods[j]))
    if name == "median":
        return out
    # F-b: the weekend offset, the weekend median minus the weekday median, added on a weekend window.
    ends, days = reference[weekend], reference[~weekend]
    off = np.full(n_features, np.nan)
    if linear.any():
        off[linear] = _medians(ends[:, linear], None) - _medians(days[:, linear], None)
    for j in np.flatnonzero(~linear):
        period = float(periods[j])
        off[j] = wrap(circular_median(ends[:, j], period) - circular_median(days[:, j], period), period)
    shifted = out + (off if today_weekend else 0.0 * off)  # not ready (NaN) wherever the offset cannot be formed
    for j in np.flatnonzero(~linear):
        shifted[j] = np.mod(shifted[j], float(periods[j]))
    return shifted
