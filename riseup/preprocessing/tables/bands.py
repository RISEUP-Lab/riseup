"""The one rule for a quantile band: where the cut points fall, and which band a value is in.

People are banded by a numeric characteristic in two places: a study's matching (for example the age band within
which a control is matched to a case) and the novelty detectors' season term and population comparator
(``riseup.models.novelty.peers``, which re-exports both functions from here). One definition, so that a person falls
in the same band wherever a band is read, given the same cut points.

- :func:`cut_points`: the cut points of ``groups`` quantile bands: the quantiles ``k / groups``, ``k = 1 .. groups −
  1``, by numpy's linear rule, missing values ignored. Tertiles are ``groups = 3``.
- :func:`band_of`: each value's band, ``0 .. len(cuts)``. **A value equal to a cut point goes to the upper band**;
  a missing value is in no band, ``-1``. Tied cut points leave a band empty, which a consumer counts.

Example: over the values 1 to 7, the tertiles' cut points are 3.0 and 5.0; 2.9 is in band 0, 3.0 and 4.9 in band 1,
5.0 and 100 in band 2, and NaN in none (-1).

Pure: numpy only, no I/O.
"""

from __future__ import annotations

import numpy as np

__all__ = ["band_of", "cut_points"]


def cut_points(values: np.ndarray, groups: int) -> np.ndarray:
    """The cut points of ``groups`` quantile bands over ``values`` (NaN ignored): the quantiles ``k / groups``,
    ``k = 1 .. groups − 1``, numpy's linear rule.

    Parameters
    ----------
    values : array-like of float
        The values the bands are cut over; NaN is ignored.
    groups : int
        The number of bands, at least 2.

    Returns
    -------
    numpy.ndarray
        ``groups − 1`` cut points, ascending (equal ones possible).

    Raises
    ------
    ValueError
        ``groups`` below 2, or no value to cut.
    """
    if isinstance(groups, bool) or not isinstance(groups, (int, np.integer)) or groups < 2:
        raise ValueError(f"a quantile band needs at least 2 groups, got {groups!r}")
    v = np.asarray(values, dtype="float64")
    v = v[~np.isnan(v)]
    if not v.size:
        raise ValueError("no value to cut into bands: every value is missing")
    return np.quantile(v, [k / int(groups) for k in range(1, int(groups))])


def band_of(values: np.ndarray, cuts: np.ndarray) -> np.ndarray:
    """Each value's band: ``searchsorted(cuts, v, "right")``, ``0 .. len(cuts)``, so a value equal to a cut point
    goes to the upper band; ``-1`` for NaN. ``int64``.

    Parameters
    ----------
    values : array-like of float
        The values to band; NaN is in no band.
    cuts : array-like of float
        Cut points, ascending (:func:`cut_points`, or recorded ones).

    Returns
    -------
    numpy.ndarray
        ``int64``, one band per value.
    """
    v = np.asarray(values, dtype="float64")
    out = np.searchsorted(np.asarray(cuts, dtype="float64"), v, side="right").astype("int64")
    out[np.isnan(v)] = -1
    return out
