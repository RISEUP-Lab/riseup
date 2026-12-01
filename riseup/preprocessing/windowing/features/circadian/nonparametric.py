"""Non-parametric rest-activity rhythm metrics (Witting et al. 1990; van Someren et al. 1996, 1999).

Signal-agnostic: every function here operates on a caller-supplied
``mean_profile``/``raw_hourly`` array built from whichever epoch column the
caller (``windowing/classical.py``) chose (ENMO on the raw-sensor path, steps
on the vendor path) -- this module has no opinion
on which signal it is.

L5/M10/RA are computed from the 24-bin mean hourly profile per window
(IS additionally requires the raw hourly-by-day matrix).

IV is computed from the raw sequential hourly series (all days in the
window, in chronological order), NOT from the mean profile -- consecutive
differences must cross day boundaries to capture overnight fragmentation.
This is the formulation of van Someren (1996), GGIR's ``g.IVIS`` and
pyActigraphy's ``_intradaily_variability``. (ADA's ``SimpleNonparametric``
differences the series at whatever resolution it is given, so on minute data
its IV is a different quantity.)

``raw_hourly``'s contract (all functions here that take it): shape
``(n_days, 24)``, one row per **calendar day in the window, in strict
chronological order** -- including any day the caller's own QC considers
invalid or entirely missing, which must still occupy its row, filled
entirely with ``NaN`` (never omitted/dropped). This is what lets
``compute_iv`` (below) tell a real day-boundary transition apart from a
data gap, and is exactly what ``windowing/classical.py``'s window-matrix
adapter produces.

Formulas:

    RA  = (M10 - L5) / (M10 + L5)
        where M10 = mean value in the most active consecutive 10 hours,
              L5  = mean value in the least active consecutive 5 hours
        (both computed on the 24-bin mean diurnal profile, with circular
        wrap-around -- see compute_l5_m10)

    IV  = mean( diff(x)² over only genuinely adjacent-hour pairs ) / var(x)
        where x is the full sequential hourly series across all days in the
        window (days concatenated in chronological order per the
        ``raw_hourly`` contract above). A pair (x_i, x_{i+1}) contributes to
        the numerator only when both are non-NaN -- see compute_iv's
        docstring for why the naive "drop NaN then diff" approach is wrong.

    IS  = [Σ_h n_h · (x̄_h - x̄)²] / [Σ_{h,d} (x_{h,d} - x̄)²]
        the share of the window's variance that hour of day explains: n_h is
        the number of valid observations at hour h, x̄_h their mean, x_{h,d}
        the observed value at hour h on day d, and x̄ the grand mean of all
        valid observations. On complete data n_h = n_days for every h, and
        this is exactly van Someren's N · Σ_h (x̄_h - x̄)² / (24 · Σ (x - x̄)²)
        -- see compute_is for why the count-weighted form is used

No ``skdh`` equivalent exists for any of these (confirmed by inspecting
``skdh.features.lib``/``skdh.utility`` directly). Hand-rolled, under the
package's build-only-where-no-implementation-exists rule, and cross-checked
numerically against GGIR 3.3.2, pyActigraphy 1.2.2 and ADA 1.0.4 on shared
inputs: on complete hourly data
IS and IV equal GGIR's exactly, and L5 and M10 do wherever neither span
crosses midnight (GGIR's spans cannot, so where the least active hours
straddle midnight it scores a later span); every difference elsewhere is
definitional.

References
----------
Witting W et al. (1990). Alterations in the circadian rest-activity rhythm in
aging and Alzheimer's disease. Biol Psychiatry 27:563-572. IS and IV defined.

van Someren EJW et al. (1996). Circadian rest-activity rhythm disturbances
in Alzheimer's disease. Biol Psychiatry 40:259-270.

van Someren EJW et al. (1999). Bright light therapy: improved sensitivity to
its effects on rest-activity rhythms in Alzheimer patients by application of
nonparametric methods. Chronobiol Int 16:505-518. GGIR's ``g.IVIS`` reference.

"""

from typing import NamedTuple

import numpy as np


# Minimum fraction of an L5/M10 span's hour bins that must be populated for
# that span to be scored. 0.5 is skdh's own default for the L5hr/M10hr
# instances of skdh.activity.endpoints.MinAcceleration/MaxAcceleration.
DEFAULT_REQUIRED_POINTS = 0.5


class L5M10Result(NamedTuple):
    l5: float
    l5_onset: float  # decimal hours [0, 24), circular
    m10: float
    m10_onset: float  # decimal hours [0, 24), circular


def compute_l5_m10(
    mean_profile: np.ndarray,
    *,
    required_points: float = DEFAULT_REQUIRED_POINTS,
) -> L5M10Result | None:
    """
    L5/M10: mean activity and onset clock-hour of the least/most active
    consecutive 5-/10-hour spans of the day.

    M10 = mean of the most active consecutive 10 hours in the mean diurnal
    profile; M10_onset = the clock hour that 10-hour span starts at.
    L5  = mean of the least active consecutive 5 hours; L5_onset likewise.

    Both searches wrap circularly across midnight (a duplicated profile is
    searched so a span straddling hour 23 -> hour 0 is found correctly).

    Missing hour bins are tolerated (GGIR computes its own non-parametric
    metrics with ``na.rm = TRUE`` and imposes no all-24-bins requirement).
    A span is scored from whichever of its bins are populated, provided at
    least ``required_points`` of them are; spans below that are excluded
    from the search rather than scored from too little data.

    Parameters
    ----------
    mean_profile : np.ndarray, shape (24,)
        Mean hourly value at hours 0-23, averaged across valid days in the
        window. ``NaN`` marks an hour-of-day that was never valid across
        the window (see ``windowing/classical.py``'s ``hourly_profile``
        construction). How many bins may be missing before the window is
        rejected outright is the caller's decision, not this function's --
        ``windowing/classical.py``'s ``min_populated_profile_bins`` gate.
    required_points : float, optional
        Minimum fraction of a span's bins that must be populated for that
        span to be scored, in ``(0, 1]``. Default ``0.5``, which is
        ``skdh``'s own default for the ``L5hr``/``M10hr`` instances of
        ``skdh.activity.endpoints.MinAcceleration``/``MaxAcceleration`` --
        a wrapped convention rather than an invented one.

    Returns
    -------
    L5M10Result or None
        None if ``mean_profile`` isn't a 24-bin array, or if no span has
        enough populated bins to score.
    """
    x = np.asarray(mean_profile, dtype=float)
    if x.ndim != 1 or len(x) != 24:
        return None
    if not 0.0 < required_points <= 1.0:
        raise ValueError(f"required_points must be in (0, 1], got {required_points}")

    # Duplicate profile to handle wrap-around (circular sliding window)
    xx = np.concatenate([x, x])
    populated = ~np.isnan(xx)

    def _span_means(width: int) -> np.ndarray:
        min_points = max(1, int(np.ceil(required_points * width)))
        means = np.full(24, np.nan)
        for i in range(24):
            if int(populated[i : i + width].sum()) >= min_points:
                means[i] = float(np.nanmean(xx[i : i + width]))
        return means

    m10_means = _span_means(10)
    l5_means = _span_means(5)
    if np.all(np.isnan(m10_means)) or np.all(np.isnan(l5_means)):
        return None

    m10_onset = int(np.nanargmax(m10_means))
    l5_onset = int(np.nanargmin(l5_means))

    return L5M10Result(
        l5=float(l5_means[l5_onset]),
        l5_onset=float(l5_onset),
        m10=float(m10_means[m10_onset]),
        m10_onset=float(m10_onset),
    )


def ra_from_l5_m10(result: L5M10Result) -> float | None:
    """Relative Amplitude from an L5/M10 result already in hand.

    RA = (M10 - L5) / (M10 + L5)

    The one definition of RA: :func:`compute_ra` and
    ``windowing/classical._extract_circadian_features`` both call it, so the
    RA on a row is always the ratio of the L5 and M10 beside it, under the
    same ``required_points`` rule.

    Parameters
    ----------
    result : L5M10Result
        From :func:`compute_l5_m10`.

    Returns
    -------
    float or None
        RA in ``[0, 1]`` for a non-negative signal, or ``None`` when
        ``M10 + L5 == 0`` (a degenerate profile).

    Notes
    -----
    On a signal that is zero during rest -- hourly step counts above all --
    ``L5 = 0`` and RA is exactly 1 whatever M10 is: RA then says only that the
    least active five hours held no activity.
    """
    denom = result.m10 + result.l5
    if denom < 1e-12:
        return None
    return float((result.m10 - result.l5) / denom)


def compute_ra(mean_profile: np.ndarray) -> float | None:
    """
    Relative Amplitude of the rest-activity rhythm, from a mean profile.

    RA = (M10 - L5) / (M10 + L5)

    RA ranges from 0 (no contrast between active and rest phases) to 1 (maximum
    contrast). A convenience over :func:`compute_l5_m10` (at its default
    ``required_points``) and :func:`ra_from_l5_m10`; a caller already holding
    an :class:`L5M10Result` should use the latter, which is what the sweep does.

    Parameters
    ----------
    mean_profile : np.ndarray, shape (24,)
        Mean hourly value at hours 0-23, averaged across valid days in the
        window. ``NaN`` bins are tolerated -- :func:`compute_l5_m10` scores a
        span from whichever of its bins are populated.

    Returns
    -------
    float or None
        RA, or ``None`` if :func:`compute_l5_m10` returns ``None`` (not a
        24-bin array, or no span with enough populated bins to score), or if
        the profile is degenerate (``M10 + L5 == 0``).
    """
    result = compute_l5_m10(mean_profile)
    if result is None:
        return None
    return ra_from_l5_m10(result)


def compute_iv(raw_hourly: np.ndarray) -> float | None:
    """
    Intradaily Variability — within-day fragmentation of the rhythm.

    IV = mean(diff(x)²) / var(x, ddof=0)

    where x is the full sequential hourly series across all days in the
    window, with days concatenated in chronological order (see this
    module's docstring for ``raw_hourly``'s full contract). Consecutive
    differences cross real day boundaries (hour 23 of day d → hour 0 of
    day d+1), which is essential for capturing overnight fragmentation.

    where ``var`` is the **population** variance (``ddof=0``). This matches
    the literal van Someren (1996) formulation and GGIR's ``g.IVIS.R``;
    pyActigraphy uses the sample variance (``ddof=1``) instead and so runs
    low by ``(n-1)/n``. See the inline note at the denominator.

    Note: this is NOT computed on the 24-bin mean diurnal profile. Using
    the mean profile would collapse all day-to-day information and make
    the day-boundary transitions meaningless.

    Gap handling: a diff is only taken between two
    positions that are genuinely adjacent in time. Naively dropping every
    NaN out of the flattened sequence before diffing -- what an earlier
    version of this function did -- silently treats two hours as adjacent
    even when a missing hour, or an entire invalid/missing day, separates
    them in real time, which inflates or deflates IV. Per this module's
    ``raw_hourly`` contract, an invalid/missing day is a full NaN row
    (never dropped from the array by the caller), so gaps of any size are
    visible here and both diff endpoints must be real (non-NaN) for that
    diff to count. On a window with no missing data at all, this reduces
    to byte-identical output to the pre-fix formula. The mean is over the
    pairs actually observed; GGIR's ``g.IVIS`` drops the same pairs but
    still divides by ``N - 1``, which reads isolated missing hours as
    smoothness (mean error -0.14 against the complete data when 19:00 and
    10 % of hours are missing).

    Parameters
    ----------
    raw_hourly : np.ndarray, shape (n_days, 24)
        Raw hourly values, one row per calendar day in the window (in
        chronological order, including invalid/missing days as an all-NaN
        row -- see this module's docstring). 24 columns for hours 0-23;
        an individual missing/invalid hour within an otherwise-valid day
        is also NaN.

    Returns
    -------
    float or None
        IV value (≥ 0), or None if fewer than 2 valid observations, no
        genuinely adjacent valid pair exists, or the series has zero
        variance (completely flat).
    """
    X = np.asarray(raw_hourly, dtype=float)
    if X.ndim != 2 or X.shape[1] != 24:
        return None

    # Chronological hour-of-day sequence; row order encodes real time
    # adjacency (see docstring) -- flattening preserves that ordering.
    x = X.flatten()
    valid = ~np.isnan(x)
    x_valid = x[valid]

    if len(x_valid) < 2:
        return None

    # ddof=0 (population variance). GGIR's own g.IVIS.R computes
    #   IV = N * sum(d^2) / [(N - 1) * sum((x - x_bar)^2)]
    # which is algebraically mean(d^2) / var(x, ddof=0), identical to the
    # literal van Someren (1996) published formula. pyActigraphy instead
    # uses pandas' .var() default (ddof=1), giving a value low by a factor
    # (n-1)/n -- ~0.6% on a 7-day hourly window, ~2.1% on a 2-day one.
    # GGIR is this project's stated reference, so ddof=0 it is.
    denom = np.var(x_valid, ddof=0)
    if denom < 1e-12:
        return None

    # Only count a diff between two positions that are BOTH real
    # observations -- this is what stops a diff from silently bridging a
    # missing hour or an invalid/missing day.
    pair_valid = valid[:-1] & valid[1:]
    if not np.any(pair_valid):
        return None
    diffs = np.diff(x)[pair_valid]

    num = np.mean(diffs**2)
    return float(num / denom)


def compute_is(
    mean_profile: np.ndarray,
    raw_hourly: np.ndarray,
) -> float | None:
    """
    Interdaily Stability -- day-to-day consistency of the rest-activity pattern.

    IS = Σ_h n_h (x̄_h - x̄)² / Σ_{h,d} (x_{h,d} - x̄)²

    the share of the window's variance explained by hour of day (the
    between-hour sum of squares over the total sum of squares). Higher IS
    means a more consistent, repeating 24-hour pattern across days.

    **Rule, and its reason.** On complete data, where every hour of day has
    ``n_days`` observations, this is *exactly* van Someren's
    ``N · Σ_h (x̄_h - x̄)² / (24 · Σ (x - x̄)²)`` and GGIR's ``g.IVIS``. They
    part only when observations are missing, and then van Someren's form
    weights every hour-of-day equally in the numerator while the denominator
    counts the hours actually observed -- so when the missing hours cluster at
    one time of day (nights without the device, a daily charging slot) it is
    no longer a share of variance at all and can exceed 1. Weighting each
    hour's squared deviation by its own count keeps IS the share it is
    defined to be, bounded in ``[0, 1]``, and needs no special case for an
    empty hour-of-day bin (``n_h = 0`` contributes nothing). Measured against
    the complete-data value over 2,000 simulated 7-day windows per missing
    pattern, it has the
    smallest bias and error of the forms in use -- van Someren's equal-weight
    form over the populated bins, GGIR's profile-mean form, pyActigraphy's
    ``ddof=1`` ratio: mean error -0.024 against +0.104, +0.051 and +0.095 when
    four nights in seven are missing, +0.014 against +0.088, +0.061 and +0.094
    on an AoU-like pattern.

    Parameters
    ----------
    mean_profile : np.ndarray, shape (24,)
        Mean hourly value at hours 0-23, derived from ``raw_hourly``
        (``mean_profile[h] = nanmean(raw_hourly[:, h])``) so that ``x̄_h`` is
        consistent with the counts. ``NaN`` marks an hour of day with no valid
        observation; how many may be missing before the window is rejected is
        the caller's decision -- ``windowing/classical.py``'s
        ``min_populated_profile_bins`` gate.
    raw_hourly : np.ndarray, shape (n_days, 24)
        Raw hourly values, one row per calendar day in the window (see this
        module's docstring for the full ``raw_hourly`` contract), 24 columns
        for hours 0-23. Missing/invalid hours (and entire invalid/missing
        days) are ``NaN``.

    Returns
    -------
    float or None
        IS in ``[0, 1]``, or ``None`` if a shape is wrong, nothing is valid,
        or the window has zero variance.
    """
    x_bar_h = np.asarray(mean_profile, dtype=float)
    X = np.asarray(raw_hourly, dtype=float)  # shape (n_days, 24)

    if x_bar_h.ndim != 1 or len(x_bar_h) != 24:
        return None
    if X.ndim != 2 or X.shape[1] != 24:
        return None

    n_h = np.sum(~np.isnan(X), axis=0)  # valid observations per hour of day
    populated = (n_h > 0) & ~np.isnan(x_bar_h)
    if not np.any(populated):
        return None

    x_bar = np.nanmean(X)  # grand mean over all valid observations
    num = np.sum(n_h[populated] * (x_bar_h[populated] - x_bar) ** 2)
    denom = np.nansum((X - x_bar) ** 2)

    if denom < 1e-12:
        return None
    return float(num / denom)
