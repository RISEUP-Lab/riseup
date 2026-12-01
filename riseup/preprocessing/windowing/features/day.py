"""The features of a streamed day: one row per window of ``windowing/stream.py``.

An online detector compares each day with the person's own past, feature by feature.
This module computes the features of every window of
one participant, pure and materialising nothing, causal by construction: a window's features read
that window's hours and its main sleep, and the two rules that look across windows -- the wear
rule's guard, and the activity slope of ``hr_activity_adj`` -- read only the windows up to it.

Two lists: :data:`FEATURES`, the first feature list, which every detector scores, and
:data:`EXTRA_FEATURES`, which a detector scores only when it names them
(``models.novelty.experiment.rung_features``). :data:`ALL_FEATURES` is both, in that order, and
:func:`day_features` computes the ones asked for, the first list by default.

The first feature list, every one per window (``NaN`` where it has no value):

======================  ==========================================================================
``steps_total``         steps summed over the window's **worn** hours (``hourly_wear_rule``), each
                        hour above ``max_signal_value`` nulled first, as the classical sweep nulls
                        it (``classical.implausible``)
``worn_hours``          hours with ``wear_flag`` True
``hr_waking_mean``      mean ``hr_avg`` over the hours with ``wear_flag`` True overlapping no part of
                        the main sleep; missing without a main sleep
``hr_sleep_min``        the lowest hourly ``hr_avg`` among the hours overlapping the main sleep (a
                        sleep begun before the window's start is clipped to the window): a resting
                        heart-rate stand-in
``peak_activity_hour``  hours since the window's start of the worn hour with the most steps, the
                        earliest on a tie; a **circular** feature, period 24 (:data:`CIRCULAR`)
``l5_start``            hours since the window's start of the first of the 5 consecutive worn hours
                        with the fewest summed steps, the earliest on a tie; missing when the
                        window holds no 5 consecutive worn hours with a step count each
``TST``, ``WASO``       the main sleep's total sleep time and wake after sleep onset, minutes
``sleep_onset``,        the main sleep's onset and wake as hours since the window's start (linear:
``wake_time``           an onset before the start is negative)
``midpoint``            ``(sleep_onset + wake_time) / 2``
======================  ==========================================================================

The extra features (provisional definitions):

======================  ==========================================================================
``hr_sleep_rest``       the mean ``hr_avg`` over the hours overlapping the main sleep (clipped to
                        the window, as ``hr_sleep_min``) whose step count is exactly 0, after the
                        ``max_signal_value`` nulling (a missing count is not 0), and whose ``hr_avg``
                        is present; missing without a main sleep or without such an hour. The
                        hourly form of the deployed resting heart rate at zero steps
``hr_activity_adj``     over the window's **waking hours** (those ``hr_waking_mean`` reads:
                        ``wear_flag`` True, overlapping no part of the main sleep; none without a
                        main sleep) with both an ``hr_avg`` and a step count, the mean of
                        ``hr_avg − β · log1p(steps)``: heart rate adjusted for the hour's activity.
                        β is the person's own least-squares slope (with an intercept) of hourly
                        ``hr_avg`` on ``log1p(steps)``, **frozen** at the first window whose
                        earlier windows hold :data:`HR_ACTIVITY_MIN_HOURS` such hours over which
                        ``log1p(steps)`` varies (:data:`SLOPE_VARIANCE_TOLERANCE`), estimated from
                        those hours and held for the rest of the record; missing before it
======================  ==========================================================================

The scorer's residual against the person's own reference then reads ``hr_activity_adj`` as "heart
rate higher than usual for the activity". Its slope is the one rule here fitted over windows: it reads
only windows earlier than the first it applies to, so changing data after window D changes no feature
dated D or earlier, and it is frozen once formed, so every value the scorer ranks a day's against was
computed with the same slope (a slope that kept learning would move the scale under the reference).

"Worn" for the step features is the hourly wear rule's (``tables/daily.HOURLY_WEAR_RULES``:
``flag``, or ``flag_or_signal``, a stepping hour counted worn), applied through
``tables/daily.effective_wear`` with its guard **causal**: an hour may be rescued by its steps only
once the person's device has reported a determined ``wear_flag`` in some window up to the hour's
own. The heart-rate features read ``wear_flag`` itself. ``max_signal_value`` and the wear rule are
required, with no default.
"""

from __future__ import annotations

import typing as t

import numpy as np
import pandas as pd

from riseup.preprocessing.tables import daily as daily_table
from riseup.preprocessing.windowing import classical
from riseup.preprocessing.windowing.stream import HOURS, StreamDays

__all__ = ["ALL_FEATURES", "CIRCULAR", "EXTRA_FEATURES", "FEATURES", "HR_ACTIVITY_MIN_HOURS", "L5_HOURS",
           "SLOPE_VARIANCE_TOLERANCE", "day_features", "wrap"]

#: The first feature list (module docstring), in its order: what every detector scores.
FEATURES: tuple[str, ...] = ("steps_total", "worn_hours", "hr_waking_mean", "hr_sleep_min", "peak_activity_hour",
                             "l5_start", "TST", "WASO", "sleep_onset", "wake_time", "midpoint")

#: The extra features (module docstring): scored only by a detector that names them, so adding one moves no
#: existing round's id (the learner hashes its feature list).
EXTRA_FEATURES: tuple[str, ...] = ("hr_sleep_rest", "hr_activity_adj")

#: Every feature :func:`day_features` computes, in the order its columns come in.
ALL_FEATURES: tuple[str, ...] = FEATURES + EXTRA_FEATURES

#: ``hr_activity_adj``: the waking hours with a heart rate and a step count the earlier windows must hold before
#: the person's activity slope is estimated -- a week of hours.
HR_ACTIVITY_MIN_HOURS: int = 168

#: ``hr_activity_adj``: ``log1p(steps)`` has no variance among the earlier hours when its sum of squared
#: deviations is at most this share of its sum of squares (floating-point cancellation, not a modelling choice).
SLOPE_VARIANCE_TOLERANCE: float = 1e-9

#: The circular features and their period in hours: a forecast of one is a circular median, and its
#: residual is wrapped to ± half a period.
CIRCULAR: dict[str, float] = {"peak_activity_hour": 24.0}


def wrap(values: np.ndarray, period: float) -> np.ndarray:
    """``values`` wrapped to ``[−period/2, period/2)``: a circular difference, as a :data:`CIRCULAR` feature's residual
    and change are read (23:00 against 01:00 is −2 hours)."""
    half = period / 2.0
    return np.mod(np.asarray(values, dtype="float64") + half, period) - half

#: The length of the least active run whose start is ``l5_start``, in hours.
L5_HOURS: int = 5


def _sleep_hours(days: StreamDays) -> np.ndarray:
    """``(n, 24)`` bool: which hours overlap the window's main sleep (clipped to the window)."""
    onset = days.sleep["onset_h"].to_numpy(dtype="float64")
    wake = days.sleep["wake_h"].to_numpy(dtype="float64")
    k = np.arange(HOURS, dtype="float64")
    with np.errstate(invalid="ignore"):
        return (onset[:, None] < k[None, :] + 1) & (wake[:, None] > k[None, :])


def _masked_mean(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    keep = mask & ~np.isnan(values)
    n = keep.sum(axis=1)
    total = np.where(keep, values, 0.0).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, total / np.maximum(n, 1), np.nan)


def _l5_start(steps: np.ndarray, worn: np.ndarray) -> np.ndarray:
    """The start of the least active run of :data:`L5_HOURS` worn hours with a step count each, per window."""
    usable = worn & ~np.isnan(steps)
    filled = np.where(usable, steps, 0.0)
    width = HOURS - L5_HOURS + 1
    runs = np.stack([filled[:, i:i + L5_HOURS].sum(axis=1) for i in range(width)], axis=1)
    whole = np.stack([usable[:, i:i + L5_HOURS].all(axis=1) for i in range(width)], axis=1)
    scored = np.where(whole, runs, np.inf)
    first = np.argmin(scored, axis=1).astype("float64")  # argmin takes the earliest of equal sums
    return np.where(whole.any(axis=1), first, np.nan)


def _hr_activity_adj(hr: np.ndarray, steps: np.ndarray, waking: np.ndarray) -> np.ndarray:
    """``hr_activity_adj`` per window (module docstring): the waking hours' ``hr − β·log1p(steps)``, β frozen.

    ``waking`` marks each window's waking hours (``wear_flag`` True, outside the main sleep; none in a window
    without one). The sums over the qualifying hours of every window **before** each one -- a cumulative sum
    shifted by one window -- give the slope that window could estimate; β is the first such slope formed from at
    least :data:`HR_ACTIVITY_MIN_HOURS` hours over which ``log1p(steps)`` varies, and is held for every later
    window. So a window's value reads nothing later than itself, and every value of a person is on one scale.
    """
    out = np.full(len(hr), np.nan)
    usable = waking & ~np.isnan(hr) & ~np.isnan(steps)
    x = np.where(usable, np.log1p(np.where(usable, steps, 0.0)), 0.0)
    y = np.where(usable, hr, 0.0)
    count = usable.sum(axis=1).astype("float64")
    per_window = np.stack([count, x.sum(axis=1), y.sum(axis=1), (x * x).sum(axis=1), (x * y).sum(axis=1)], axis=1)
    n, sx, sy, sxx, sxy = (np.cumsum(per_window, axis=0) - per_window).T   # every window dated before this one
    with np.errstate(invalid="ignore", divide="ignore"):
        spread = sxx - sx * sx / n                                          # n · var(x) over the earlier hours
        ready = (n >= HR_ACTIVITY_MIN_HOURS) & (spread > SLOPE_VARIANCE_TOLERANCE * np.maximum(sxx, 1.0))
    if not ready.any():
        return out
    first = int(np.argmax(ready))                                           # the window β is frozen at
    slope = (sxy[first] - sx[first] * sy[first] / n[first]) / spread[first]
    later = np.arange(len(hr)) >= first
    with np.errstate(invalid="ignore", divide="ignore"):
        adjusted = (per_window[:, 2] - slope * per_window[:, 1]) / count
    return np.where(later & (count > 0), adjusted, out)


def _check_features(features: t.Sequence[str]) -> list[str]:
    """``features`` checked against :data:`ALL_FEATURES` and put in its order."""
    names = list(features)
    unknown = sorted(set(names) - set(ALL_FEATURES))
    if unknown or len(set(names)) != len(names):
        raise ValueError(f"features are distinct names of {list(ALL_FEATURES)}; got {names!r}")
    return [f for f in ALL_FEATURES if f in names]


def day_features(days: StreamDays, *, max_signal_value: float | None, hourly_wear_rule: str,
                 features: t.Sequence[str] = FEATURES) -> pd.DataFrame:
    """Every window's features (module docstring): one row per window of ``days``, the columns ``features``, float64.

    Parameters
    ----------
    days : StreamDays
        One participant's windows (``windowing/stream.stream_windows``).
    max_signal_value : float or None
        The hourly steps above which an hour is a failed measurement, nulled (e.g. 15,000).
        ``None``: no bound. Required.
    hourly_wear_rule : str
        ``tables/daily.HOURLY_WEAR_RULES``: which hours count worn for the step features. Required.
    features : sequence of str
        Which features to compute, names of :data:`ALL_FEATURES`; the columns come in :data:`ALL_FEATURES`'s
        order whatever the order given. By default the first feature list, :data:`FEATURES`, so the frame a
        caller that asks for nothing else gets is the first list's.

    Raises
    ------
    ValueError
        An unknown wear rule, a bound that is not finite, a feature not in :data:`ALL_FEATURES` or named twice.
    """
    if hourly_wear_rule not in daily_table.HOURLY_WEAR_RULES:
        raise ValueError(f"hourly_wear_rule must be one of {list(daily_table.HOURLY_WEAR_RULES)}, got "
                         f"{hourly_wear_rule!r}")
    names = _check_features(features)
    n = len(days)
    steps = days.steps.copy()
    steps[classical.implausible(steps, max_signal_value)] = np.nan
    # The guard, causal: a device that has reported a determined wear_flag in some window up to this one.
    determined = np.maximum.accumulate((~np.isnan(days.wear)).any(axis=1)) if n else np.zeros(0, dtype=bool)
    worn = daily_table.effective_wear(days.wear, steps, hourly_wear_rule, determined=determined[:, None]) == 1.0
    flagged = days.wear == 1.0
    out = pd.DataFrame(index=pd.RangeIndex(n), columns=list(FEATURES), dtype="float64")
    counted = worn & ~np.isnan(steps)
    total = np.where(counted, steps, 0.0).sum(axis=1)
    out["steps_total"] = np.where(counted.any(axis=1), total, np.nan)
    out["worn_hours"] = days.worn_hours.astype("float64")
    asleep = _sleep_hours(days)
    has_sleep = ~np.isnan(days.sleep["wake_h"].to_numpy(dtype="float64"))
    waking = _masked_mean(days.hr, flagged & ~asleep)
    out["hr_waking_mean"] = np.where(has_sleep, waking, np.nan)
    sleeping = np.where(asleep & ~np.isnan(days.hr), days.hr, np.inf)
    low = sleeping.min(axis=1) if n else np.zeros(0)
    out["hr_sleep_min"] = np.where(np.isfinite(low), low, np.nan)
    active = np.where(counted, steps, -np.inf)
    peak = np.argmax(active, axis=1).astype("float64") if n else np.zeros(0)  # the earliest of equal maxima
    out["peak_activity_hour"] = np.where(counted.any(axis=1), peak, np.nan)
    out["l5_start"] = _l5_start(steps, worn) if n else np.zeros(0)
    out["TST"] = days.sleep["TST"].to_numpy(dtype="float64")
    out["WASO"] = days.sleep["WASO"].to_numpy(dtype="float64")
    out["sleep_onset"] = days.sleep["onset_h"].to_numpy(dtype="float64")
    out["wake_time"] = days.sleep["wake_h"].to_numpy(dtype="float64")
    out["midpoint"] = (out["sleep_onset"] + out["wake_time"]) / 2.0
    if "hr_sleep_rest" in names:
        still = asleep & (steps == 0.0) & ~np.isnan(days.hr)   # a nulled or missing count is NaN, never 0
        out["hr_sleep_rest"] = _masked_mean(days.hr, still)
    if "hr_activity_adj" in names:
        waking_hours = flagged & ~asleep & has_sleep[:, None]
        out["hr_activity_adj"] = _hr_activity_adj(days.hr, steps, waking_hours) if n else np.zeros(0)
    return out[names].astype("float64")
