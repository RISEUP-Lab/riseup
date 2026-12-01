"""Shared QC primitives: plausibility-range checks, flagging utilities.

Used by both the raw-sensor pipelines under ``sensors/`` (research-grade raw
signal, post-calibration) and the vendor adapters under ``datasets/``
(pre-aggregated data, where plausibility QC is the *only* preprocessing step
that applies). Never re-derives values (e.g. never recomputes sleep
parameters from AoU data) -- flags physiologically implausible values
(e.g. impossible TST/WASO combinations) for downstream handling.

Deliberately threshold-agnostic: every bound is a required, explicit
caller-supplied argument, never a hardcoded default. Exact plausibility thresholds (accel-magnitude
range, temperature bounds, HR/step/TST-WASO plausibility) are scientific
decisions to be confirmed explicitly wherever this module is actually
called from -- not invented here. This module only provides the generic
range-check and monotonicity-check machinery those callers will use.
"""

import numpy as np


def check_timestamps_monotonic(time) -> np.ndarray:
    """Flag timestamps that do not strictly increase over the previous one.

    Parameters
    ----------
    time : array-like of datetime64
        Timestamps in their natural (recorded) order.

    Returns
    -------
    numpy.ndarray
        ``(N,)`` boolean array. ``True`` at index ``i`` (``i > 0``) means
        ``time[i] <= time[i - 1]``. Index 0 is always ``False`` -- there is
        no previous sample to violate.
    """
    time = np.asarray(time, dtype="datetime64[ns]")
    violation = np.zeros(len(time), dtype=bool)
    if len(time) > 1:
        violation[1:] = np.diff(time) <= np.timedelta64(0, "ns")
    return violation


def accel_magnitude(accel: np.ndarray) -> np.ndarray:
    """Euclidean norm of a tri-axial acceleration array.

    Pure geometry, not a plausibility judgment -- the resulting magnitude
    is typically fed into :func:`flag_out_of_range` with a caller-supplied
    bound (e.g. derived from ``meta.json``'s ``accelRange``).

    Parameters
    ----------
    accel : numpy.ndarray
        ``(N, 3)`` array of accelerations.

    Returns
    -------
    numpy.ndarray
        ``(N,)`` array of ``sqrt(x^2 + y^2 + z^2)``.
    """
    accel = np.asarray(accel)
    return np.sqrt(np.sum(accel**2, axis=-1))


def flag_out_of_range(
    values: np.ndarray,
    lower: float,
    upper: float,
    *,
    inclusive: bool = True,
) -> np.ndarray:
    """Flag values outside ``[lower, upper]``.

    Generic plausibility-range primitive -- reusable for accel magnitude,
    temperature, HR, steps, TST/WASO, etc. ``lower``/``upper`` are always
    supplied by the caller; this function never assumes a domain default.

    Parameters
    ----------
    values : numpy.ndarray
        Values to check. May contain ``NaN`` -- ``NaN`` is never flagged
        (absence of a value is not implausibility; that is a separate,
        missingness concern).
    lower, upper : float
        Plausible range bounds.
    inclusive : bool, optional
        Whether ``lower``/``upper`` themselves count as plausible. Default
        True.

    Returns
    -------
    numpy.ndarray
        Boolean array, same shape as ``values``. ``True`` means outside the
        plausible range.
    """
    values = np.asarray(values, dtype=float)
    if inclusive:
        in_range = (values >= lower) & (values <= upper)
    else:
        in_range = (values > lower) & (values < upper)
    return ~in_range & ~np.isnan(values)


def flag_at_rails(values: np.ndarray, rails, lsb: float) -> np.ndarray:
    """Flag values at either rail of the device that recorded them: saturation.

    The one definition of a saturated sample. A value is at a rail when it lies
    within half a step (``lsb / 2``) of it, or beyond it: a reading is a whole
    number of counts, so half a step tells the rail apart from the count next to
    it whatever the floating-point rounding, and a value beyond a rail is no less
    saturated. The rails are the device's own (``rawsignal.accel_rails``),
    declared by its adapter, and need not be symmetric: an E4's run from -2.000
    to +1.984 g.

    Parameters
    ----------
    values : numpy.ndarray
        Readings in the rails' unit, any shape. ``NaN`` is never flagged.
    rails : sequence of two floats
        ``(lowest, highest)``, the device's lowest and highest reading.
    lsb : float
        The device's step at its rails: one count.

    Returns
    -------
    numpy.ndarray
        Boolean array, same shape as ``values``. ``True`` means at a rail.

    Raises
    ------
    ValueError
        If the step is not positive or the rails are not at least two steps
        apart (then a value could be within half a step of both).
    """
    lower, upper = (float(r) for r in rails)
    lsb = float(lsb)
    if not lsb > 0:
        raise ValueError(f"the step at the rails must be positive; got {lsb}")
    if not upper - lower >= 2 * lsb:
        raise ValueError(f"rails {lower} and {upper} are not two steps of {lsb} apart")
    half = 0.5 * lsb
    # Strict inside the band: a value exactly half a step from a rail counts as at it.
    return flag_out_of_range(values, lower + half, upper - half, inclusive=False)
