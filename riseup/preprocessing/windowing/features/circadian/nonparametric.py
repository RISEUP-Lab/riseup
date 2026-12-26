"""Non-parametric rest-activity rhythm metrics (Witting et al. 1990; van Someren et al. 1996, 1999).

Signal-agnostic: every function here operates on a caller-supplied
``mean_profile``/``raw_hourly`` array built from whichever epoch column the
caller (``windowing/classical.py``) chose (ENMO on the raw-sensor path, steps
on the vendor path) -- this module has no opinion
on which signal it is.

L5/M10/RA are computed from the 24-bin mean hourly profile per window
(IS additionally requires the raw hourly-by-day matrix).

IV is computed from the raw sequential hourly series (all days in the
window, in chronological order), NOT from the mean profile. Witting's formula
indexes the whole recording, so its differences run across midnight.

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

    IV  = [(1/|P|) Σ_{i in P} (x_{i+1} - x_i)²] / [(1/N) Σ_{(d,h) in O} (x_{d,h} - x̄)²]
        where x_1 ... x_{24D} is the full sequential hourly series across all
        days in the window (days concatenated in chronological order per the
        ``raw_hourly`` contract above), O the observed pairs (d, h), N their
        number, and P the positions i at which x_i and x_{i+1} are both
        observed -- see compute_iv for why the naive "drop NaN then diff"
        approach is wrong.

    IS  = [Σ_h n_h · (x̄_h - x̄)²] / [Σ_{(d,h) in O} (x_{d,h} - x̄)²]
        the share of the window's variance that hour of day explains: n_h is
        the number of days on which hour h is observed, x̄_h their mean (the
        average day), x_{d,h} the observed value of day d at hour h, and x̄
        the mean of every observed value. On complete data n_h = n_days for
        every h, and this is exactly Witting's
        N · Σ_h (x̄_h - x̄)² / (24 · Σ (x - x̄)²)
        -- see compute_is for why the count-weighted form is used

No ``skdh`` equivalent exists for any of these (confirmed by inspecting
``skdh.features.lib``/``skdh.utility`` directly). Hand-rolled, under the
package's build-only-where-no-implementation-exists rule. On complete hourly
data IS and IV equal the values of GGIR 3.3-2's function ``g.IVIS`` given the
same hourly series and no threshold.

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
# that span to be scored. 0.5 is this package's setting. In skdh 0.17.15 the
# classes skdh.activity.endpoints.MinAcceleration/MaxAcceleration default to
# 1.0, and skdh's own activity pipeline (skdh/activity/core.py) passes 0.5 to
# the instances behind its L5hr, M5hr and M10hr endpoints.
DEFAULT_REQUIRED_POINTS = 0.5

# How near the best mean another L5/M10 span's mean may lie and still tie with
# it, as a share of the average day's largest absolute value. Two spans whose
# means are equal on paper differ by the rounding of their sums, a few parts in
# 1e16; a difference in the data is many orders of magnitude above 1e-12.
TIE_TOLERANCE = 1e-12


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
    """Compute L5 and M10, and the hour at which each begins, from an average day.

    L5 is the mean level of the least active 5 hours of the average day, and
    M10 that of the most active 10 hours: how quiet a person's rest is, and
    how active their day. The *average day* is a window's 24 hourly values,
    each the mean of that hour of the day over the window's days. The
    function slides a run of 5 consecutive hours, and one of 10, round the
    average day, and returns the lowest 5-hour mean and the highest 10-hour
    mean, each with the clock hour at which its run begins.

    The definition is that of van Someren et al. (1996): the mean of the
    5-hour period with the lowest level, and of the 10-hour period with the
    highest level, in the average 24-hour pattern. That a run may span
    midnight, how many of its hours must hold a value, and which run is taken
    among several with the same mean are RISE UP's own rules (see Notes).

    ``python -m riseup.run.windowing`` and
    ``riseup.preprocessing.extract_classical_features`` compute both for
    every window, as the columns ``L5``, ``L5_onset``, ``M10`` and
    ``M10_onset``, from an average day they build themselves. Call this
    function to compute them on an average day of your own.

    Parameters
    ----------
    mean_profile : numpy.ndarray, shape (24,)
        The average day: one value for each hour of the day, hour 0 (midnight
        to 01:00) first, in the signal's own unit and not transformed.
        ``NaN`` marks an hour of the day with no value. In a build it is the
        mean of each hour over the window's valid days, each hour's value
        being the signal's mean over the hour's worn epochs; from an array of
        hourly values with one row per day it is
        ``numpy.nanmean(hourly, axis=0)``.
    required_points : float, default 0.5
        The share of a run's hours that must hold a value for the run to
        count, above 0 and at most 1. The number of hours is rounded up: at
        the default, 3 of a 5-hour run and 5 of a 10-hour run. A run that
        counts is averaged over the hours that hold a value; a run with fewer
        is left out of the search. ``1.0`` asks for every hour of a run, so
        that one missing hour removes every run that crosses it. The default
        is RISE UP's own setting, and the one the commands use.

    Returns
    -------
    L5M10Result or None
        A named tuple of four numbers:

        - ``l5``: the lowest mean of a 5-hour run, in the signal's unit.
        - ``l5_onset``: the hour at which that run begins, a whole clock hour
          from 0 to 23 (2.0 is 02:00).
        - ``m10``: the highest mean of a 10-hour run, in the signal's unit.
        - ``m10_onset``: the hour at which that run begins, from 0 to 23.

        ``None`` when ``mean_profile`` is not an array of 24 values, or when
        no 5-hour run, or no 10-hour run, has enough hours with a value.

    Raises
    ------
    ValueError
        If ``required_points`` is 0 or less, or above 1 (checked once
        ``mean_profile`` is seen to be an array of 24 values); or if
        ``mean_profile`` holds something that is not a number, such as text.

    See Also
    --------
    - ``riseup.preprocessing.compute_ra``: the contrast between M10 and L5.
    - ``riseup.preprocessing.compute_is``: how alike the days are.
    - ``riseup.preprocessing.compute_iv``: how fragmented the rhythm is.
    - ``riseup.preprocessing.extract_classical_features``: computes every
      window's features for one participant.

    Notes
    -----
    With x̄_h the average day at hour h, read round midnight
    (x̄_{h+24} = x̄_h), and H_w(s) the hours among s, s+1, ..., s+w-1 at which
    it has a value, the mean of the run of w hours starting at hour s is

    ```text
    m_w(s) = (1/|H_w(s)|) Σ_{h in H_w(s)} x̄_h        for s = 0, ..., 23
    L5  = min over s of m_5(s)         l5_onset  = the s of that minimum
    M10 = max over s of m_10(s)        m10_onset = the s of that maximum
    ```

    The page *Circadian and descriptive features* of the user guide gives
    the same formula with its reading.

    A run counts only when at least ``required_points`` of its w hours,
    rounded up, have a value: at the default, 3 of 5 and 5 of 10. A run that
    counts is averaged over the hours that have a value.

    A run may span midnight: one that begins at 22:00 ends at 03:00.

    Among runs whose means are equal, the earliest starting hour is returned,
    counted from midnight. Means count as equal when they differ by no more
    than the rounding of their sums: by 1e-12 of the average day's largest
    absolute value or less. On a count such as hourly steps, a night without a
    step makes several 5-hour runs equal to 0, ``l5`` is then 0, and
    ``l5_onset`` is the earliest of their starting hours. With no step from
    23:00 to 06:00 that is 0.0, not 23.0.

    The two onsets are clock hours on a circle, where 23 and 0 are an hour
    apart: average or compare them with circular statistics.

    Examples
    --------
    The examples use a demo dataset of 20 invented people, each recorded for
    several months with a wristband that reports hourly steps and, for 18 of
    them, pulse rate. Make it first, in a terminal:

    ```bash
    python -m riseup.run.demo --data-root riseup-demo-study --kind longitudinal --participants 20
    ```

    One participant's first week of hourly pulse rate, as an array with a
    row for each day and a column for each hour, and its average day:

    >>> import numpy as np
    >>> from riseup.preprocessing import compute_l5_m10, read_canonical_tables
    >>> epochs = read_canonical_tables(
    ...     "riseup-demo-study",
    ...     tables=["epochs"],
    ...     epoch_length_s=3600,
    ...     participant_ids=["demo-006"],
    ... )["epochs"]
    >>> week = epochs[epochs["timestamp"] < "2025-01-29"]
    >>> week = week.assign(day=week["timestamp"].dt.date, hour=week["timestamp"].dt.hour)
    >>> hourly = week.pivot(index="day", columns="hour", values="hr_avg").to_numpy()
    >>> hourly.shape
    (7, 24)
    >>> average_day = np.nanmean(hourly, axis=0)

    The least active 5 hours begin at 02:00, at 62 beats a minute, and the
    most active 10 hours at 10:00, at 81:

    >>> result = compute_l5_m10(average_day)
    >>> round(result.l5, 1), result.l5_onset
    (61.8, 2.0)
    >>> round(result.m10, 1), result.m10_onset
    (81.3, 10.0)
    """
    x = np.asarray(mean_profile, dtype=float)
    if x.ndim != 1 or len(x) != 24:
        return None
    if not 0.0 < required_points <= 1.0:
        raise ValueError(f"required_points must be in (0, 1], got {required_points}")

    # Missing hours are tolerated: a run is scored from whichever of its hours
    # hold a value, provided at least ``required_points`` of them do, and is
    # otherwise left out of the search rather than scored from too little
    # data. How many hours of the average day may be missing before a window
    # is rejected outright is the sweep's decision
    # (``min_populated_profile_bins``), not this function's.
    #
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

    largest = np.nanmax(np.abs(x))
    tolerance = TIE_TOLERANCE * largest if np.isfinite(largest) else 0.0

    def _first_start(means: np.ndarray, best: float) -> float:
        """The earliest start whose mean ties with ``best``. Only the start: the value returned is ``best`` itself."""
        with np.errstate(invalid="ignore"):  # an infinite value minus itself
            ties = (means == best) | (np.abs(means - best) <= tolerance)
        return float(np.flatnonzero(ties)[0])

    l5, m10 = float(np.nanmin(l5_means)), float(np.nanmax(m10_means))
    return L5M10Result(
        l5=l5, l5_onset=_first_start(l5_means, l5), m10=m10, m10_onset=_first_start(m10_means, m10))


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
        RA, or ``None`` when ``M10 + L5`` is 0 or less (below ``1e-12``). It
        lies in ``[0, 1]`` for a non-negative signal whose average day held a
        value in every hour; with missing hours M10 can fall below L5, and RA
        below 0.

    Notes
    -----
    On a signal that is zero during rest -- hourly step counts above all --
    ``L5 = 0`` and RA is exactly 1 whenever M10 is above 0: RA then says only
    that the least active five hours held no activity.
    """
    denom = result.m10 + result.l5
    if denom < 1e-12:
        return None
    return float((result.m10 - result.l5) / denom)


def compute_ra(mean_profile: np.ndarray) -> float | None:
    """Compute relative amplitude (RA) from an average day.

    Relative amplitude says how large the contrast is between the active and
    the quiet part of the day: the difference between M10, the mean level of
    the most active 10 hours of the average day, and L5, that of the least
    active 5 hours, as a share of their sum. The *average day* is a window's
    24 hourly values, each the mean of that hour of the day over the window's
    days. The formula is that of van Someren et al. (1999).

    The function finds L5 and M10 as
    ``riseup.preprocessing.compute_l5_m10`` does, with its default
    ``required_points``, and returns their ratio.
    ``python -m riseup.run.windowing`` and
    ``riseup.preprocessing.extract_classical_features`` compute it for every
    window, as the column ``RA``, from an average day they build themselves.
    Call this function to compute it on an average day of your own.

    Parameters
    ----------
    mean_profile : numpy.ndarray, shape (24,)
        The average day: one value for each hour of the day, hour 0 (midnight
        to 01:00) first, in the signal's own unit and not transformed.
        ``NaN`` marks an hour of the day with no value. In a build it is the
        mean of each hour over the window's valid days, each hour's value
        being the signal's mean over the hour's worn epochs; from an array of
        hourly values with one row per day it is
        ``numpy.nanmean(hourly, axis=0)``.

    Returns
    -------
    float or None
        RA. For a signal that is never negative and an average day with a
        value in every hour, it lies from 0, no contrast, to 1. ``None`` when
        ``riseup.preprocessing.compute_l5_m10`` returns ``None``
        (``mean_profile`` is not an array of 24 values, or no run has enough
        hours with a value), or when M10 and L5 add up to 0 or less.

    Raises
    ------
    ValueError
        If ``mean_profile`` holds something that is not a number, such as
        text.

    See Also
    --------
    - ``riseup.preprocessing.compute_l5_m10``: L5 and M10 themselves, and the
      hour at which each begins.
    - ``riseup.preprocessing.compute_is``: how alike the days are.
    - ``riseup.preprocessing.compute_iv``: how fragmented the rhythm is.
    - ``riseup.preprocessing.extract_classical_features``: computes every
      window's features for one participant.

    Notes
    -----
    ```text
    RA = (M10 - L5) / (M10 + L5)
    ```

    The page *Circadian and descriptive features* of the user guide gives
    the same formula with its reading, and the formula of L5 and M10.

    RA is exactly 1 whenever L5 is 0 and M10 is above 0. Hourly step counts
    are 0 through a night without a step, so on steps RA is often 1 and then
    says only that the least active 5 hours held no step.

    Where hours of the average day are missing, each run is averaged over
    the hours it has, M10 can then fall below L5, and RA below 0.

    RA depends on where the signal's zero lies, so compare it only within
    one signal: a pulse rate never comes near 0, and its RA is small.

    Examples
    --------
    The examples use a demo dataset of 20 invented people, each recorded for
    several months with a wristband that reports hourly steps and, for 18 of
    them, pulse rate. Make it first, in a terminal:

    ```bash
    python -m riseup.run.demo --data-root riseup-demo-study --kind longitudinal --participants 20
    ```

    One participant's first week of hourly pulse rate, as an array with a
    row for each day and a column for each hour, and its average day:

    >>> import numpy as np
    >>> from riseup.preprocessing import compute_ra, read_canonical_tables
    >>> epochs = read_canonical_tables(
    ...     "riseup-demo-study",
    ...     tables=["epochs"],
    ...     epoch_length_s=3600,
    ...     participant_ids=["demo-006"],
    ... )["epochs"]
    >>> week = epochs[epochs["timestamp"] < "2025-01-29"]
    >>> week = week.assign(day=week["timestamp"].dt.date, hour=week["timestamp"].dt.hour)
    >>> hourly = week.pivot(index="day", columns="hour", values="hr_avg").to_numpy()
    >>> average_day = np.nanmean(hourly, axis=0)
    >>> round(compute_ra(average_day), 2)
    0.14

    The same week's steps: this person took no step between 01:00 and
    07:00, so L5 is 0 and RA is 1:

    >>> steps = week.pivot(index="day", columns="hour", values="steps").to_numpy()
    >>> compute_ra(np.nanmean(steps, axis=0))
    1.0
    """
    result = compute_l5_m10(mean_profile)
    if result is None:
        return None
    return ra_from_l5_m10(result)


def compute_iv(raw_hourly: np.ndarray) -> float | None:
    """Compute intradaily variability (IV) from a window's hourly values.

    Intradaily variability says how fragmented a rest-activity rhythm is: how
    large the changes from one hour to the next are, compared with the
    overall variation of the hourly values. A person who is active by day
    and still by night changes level twice a day, and has a low IV; frequent
    switches between rest and activity raise it. The measure is that of
    Witting et al. (1990), with RISE UP's own rule for missing hours (see
    Notes).

    ``python -m riseup.run.windowing`` and
    ``riseup.preprocessing.extract_classical_features`` compute it for every
    window, as the column ``IV``, from an array they build themselves. Call
    this function to compute it on hourly values of your own.

    Parameters
    ----------
    raw_hourly : numpy.ndarray, shape (n_days, 24)
        The hourly values, in the signal's own unit and not transformed: one
        row for each calendar day, in calendar order, and one column for each
        hour of the day, hour 0 (midnight to 01:00) first. ``NaN`` marks a
        missing hour. A day with no usable hour keeps its row, filled with
        ``NaN``: do not leave the row out, since the function reads the rows
        as one series, day after day, and a dropped row would make the hours
        on either side of the missing day look like neighbours. In a build,
        an hour's value is the signal's mean over the hour's worn epochs, and
        the hours that are not valid, and every hour of a day that is not
        valid, are ``NaN``.

    Returns
    -------
    float or None
        IV, 0 or more; higher means more fragmented. ``None`` when it cannot
        be computed: ``raw_hourly`` is not an array with 24 columns, it holds
        fewer than two values, no two values follow each other in time, or
        every value is the same.

    Raises
    ------
    ValueError
        If ``raw_hourly`` holds something that is not a number, such as text.

    See Also
    --------
    - ``riseup.preprocessing.compute_is``: how alike the days are.
    - ``riseup.preprocessing.compute_l5_m10``: the least active 5 hours and
      the most active 10 hours of the average day.
    - ``riseup.preprocessing.fit_cosinor_series``: a 24-hour cosine fitted to
      the same array.
    - ``riseup.preprocessing.extract_classical_features``: computes every
      window's features for one participant.

    Notes
    -----
    With x_1, ..., x_{24D} the values of the D days as one series in time
    order, O the observed pairs (d, h) of day and hour, N their number, x̄
    the mean of every observed value, and P the positions i at which x_i and
    x_{i+1} are both observed:

    ```text
    IV = [ (1/|P|) Σ_{i in P} (x_{i+1} - x_i)² ] / [ (1/N) Σ_{(d,h) in O} (x_{d,h} - x̄)² ]
    ```

    The mean squared change between successive hours, divided by the
    variance of the hourly values. The page *Circadian and descriptive
    features* of the user guide gives the same formula with its reading.

    When nothing is missing, |P| = N - 1 and this is the formula of Witting
    et al. (1990): N Σ (x_i - x_{i-1})² / ((N - 1) Σ (x_i - x̄)²). The
    differences run across midnight, from hour 23 of one day to hour 0 of
    the next. A difference is taken only between two observed hours that
    follow each other, never across a missing hour or a missing day, and the
    sum is divided by the number of differences taken: RISE UP's own rule,
    since the papers do not say how to compute IV once hours are missing.

    van Someren et al. (1999) give two landmarks: IV is near 0 for a perfect
    sine wave and about 2 for Gaussian noise.

    Examples
    --------
    The examples use a demo dataset of 20 invented people, each recorded for
    several months with a wristband that reports hourly steps and, for 18 of
    them, pulse rate. Make it first, in a terminal:

    ```bash
    python -m riseup.run.demo --data-root riseup-demo-study --kind longitudinal --participants 20
    ```

    One participant's first week of hourly steps, as an array with a row for
    each day and a column for each hour:

    >>> from riseup.preprocessing import compute_iv, read_canonical_tables
    >>> epochs = read_canonical_tables(
    ...     "riseup-demo-study",
    ...     tables=["epochs"],
    ...     epoch_length_s=3600,
    ...     participant_ids=["demo-006"],
    ... )["epochs"]
    >>> week = epochs[epochs["timestamp"] < "2025-01-29"]
    >>> week = week.assign(day=week["timestamp"].dt.date, hour=week["timestamp"].dt.hour)
    >>> hourly = week.pivot(index="day", columns="hour", values="steps").to_numpy()
    >>> hourly.shape
    (7, 24)
    >>> round(compute_iv(hourly), 2)
    1.35

    One hour of the week has no row in the table, and is ``NaN`` in the
    array; the two differences that would touch it are not taken.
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
    # missing hour or an invalid/missing day. Dropping every NaN out of the
    # flattened sequence before diffing would treat two hours as adjacent even
    # when a missing hour, or an entire invalid/missing day, separates them in
    # real time, which inflates or deflates IV. An invalid/missing day is a
    # full NaN row (never dropped from the array by the caller), so gaps of
    # any size are visible here. The mean is over the pairs actually observed;
    # GGIR's ``g.IVIS`` drops the same pairs but still divides by ``N - 1``,
    # which reads isolated missing hours as smoothness (mean error -0.14
    # against the complete data when 19:00 and 10 % of hours are missing).
    #
    # Not computed on the 24-value average day: that would collapse all
    # day-to-day information and make the day-boundary transitions meaningless.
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
    """Compute interdaily stability (IS) from a window's hourly values.

    Interdaily stability says how alike the days of a recording are: the
    share of the variance of the hourly values that the *average day*
    accounts for, the average day being the mean of each hour of the day over
    the days. It is 1 when every day repeats the average day exactly, and it
    falls as the days differ from one another. The measure is that of
    Witting et al. (1990), with RISE UP's own rule for missing hours (see
    Notes).

    ``python -m riseup.run.windowing`` and
    ``riseup.preprocessing.extract_classical_features`` compute it for every
    window, as the column ``IS``, from arrays they build themselves. Call
    this function to compute it on hourly values of your own.

    Parameters
    ----------
    mean_profile : numpy.ndarray, shape (24,)
        The average day of ``raw_hourly``: for each hour of the day, the mean
        of that hour's values over the days that have one, which is
        ``numpy.nanmean(raw_hourly, axis=0)``. ``NaN`` marks an hour of the
        day that no day observed. Pass the column means of ``raw_hourly``
        and nothing else: only then is the result a share of variance, from
        0 to 1.
    raw_hourly : numpy.ndarray, shape (n_days, 24)
        The hourly values, in the signal's own unit and not transformed: one
        row for each calendar day and one column for each hour of the day,
        hour 0 (midnight to 01:00) first. ``NaN`` marks a missing hour, and a
        day with no usable hour is a row of ``NaN``. In a build, an hour's
        value is the signal's mean over the hour's worn epochs, and the hours
        that are not valid, and every hour of a day that is not valid, are
        ``NaN``.

    Returns
    -------
    float or None
        IS, from 0 to 1 when ``mean_profile`` holds the column means of
        ``raw_hourly``. ``None`` when it cannot be computed:
        ``mean_profile`` is not an array of 24 values, ``raw_hourly`` is not
        an array with 24 columns, no hour of the day holds a value, or every
        value is the same.

    Raises
    ------
    ValueError
        If either array holds something that is not a number, such as text.

    See Also
    --------
    - ``riseup.preprocessing.compute_iv``: how fragmented the rhythm is, from
      the same array.
    - ``riseup.preprocessing.compute_l5_m10``: the least active 5 hours and
      the most active 10 hours of the average day.
    - ``riseup.preprocessing.fit_cosinor_series``: a 24-hour cosine fitted to
      the same array.
    - ``riseup.preprocessing.extract_classical_features``: computes every
      window's features for one participant.

    Notes
    -----
    With x_{d,h} the value of day d at hour h, O the observed pairs (d, h),
    n_h the number of days on which hour h is observed, x̄_h the average day
    at hour h, and x̄ the mean of every observed value:

    ```text
    IS = Σ_h n_h (x̄_h - x̄)² / Σ_{(d,h) in O} (x_{d,h} - x̄)²
    ```

    The numerator's sum runs over the hours of the day that are observed at
    least once. The page *Circadian and descriptive features* of the user
    guide gives the same formula with its reading.

    When every hour is observed, n_h is the number of days D, and this is
    the formula of Witting et al. (1990): N Σ_h (x̄_h - x̄)² / (24 Σ (x - x̄)²),
    with N = 24 D the number of values. Counting each hour of the day by its
    own number of observations is RISE UP's own rule for missing hours, on
    which the papers are silent: it keeps IS a share of variance, between 0
    and 1, however the missing hours fall.

    A short window does not reach 0: seven complete days of Gaussian noise
    give 0.14 on average.

    Examples
    --------
    The examples use a demo dataset of 20 invented people, each recorded for
    several months with a wristband that reports hourly steps and, for 18 of
    them, pulse rate. Make it first, in a terminal:

    ```bash
    python -m riseup.run.demo --data-root riseup-demo-study --kind longitudinal --participants 20
    ```

    One participant's first week of hourly steps, as an array with a row for
    each day and a column for each hour, and its average day:

    >>> import numpy as np
    >>> from riseup.preprocessing import compute_is, read_canonical_tables
    >>> epochs = read_canonical_tables(
    ...     "riseup-demo-study",
    ...     tables=["epochs"],
    ...     epoch_length_s=3600,
    ...     participant_ids=["demo-006"],
    ... )["epochs"]
    >>> week = epochs[epochs["timestamp"] < "2025-01-29"]
    >>> week = week.assign(day=week["timestamp"].dt.date, hour=week["timestamp"].dt.hour)
    >>> hourly = week.pivot(index="day", columns="hour", values="steps").to_numpy()
    >>> hourly.shape
    (7, 24)
    >>> average_day = np.nanmean(hourly, axis=0)
    >>> round(compute_is(average_day, hourly), 2)
    0.45

    The average day accounts for a little under half of the variance of this
    week's hourly steps.
    """
    x_bar_h = np.asarray(mean_profile, dtype=float)
    X = np.asarray(raw_hourly, dtype=float)  # shape (n_days, 24)

    if x_bar_h.ndim != 1 or len(x_bar_h) != 24:
        return None
    if X.ndim != 2 or X.shape[1] != 24:
        return None

    # The rule, and its reason. On complete data, where every hour of day has
    # ``n_days`` observations, this is exactly Witting's
    # ``N · Σ_h (x̄_h - x̄)² / (24 · Σ (x - x̄)²)``. The two part only when
    # observations are missing, and then the paper's form weights every
    # hour-of-day equally in the numerator while the denominator counts the
    # hours actually observed -- so when the missing hours cluster at one time
    # of day (nights without the device, a daily charging slot) it is no
    # longer a share of variance at all and can exceed 1. Weighting each
    # hour's squared deviation by its own count keeps IS the share it is
    # defined to be, bounded in ``[0, 1]``, and needs no special case for an
    # empty hour-of-day bin (``n_h = 0`` contributes nothing). Measured against
    # the complete-data value over 2,000 simulated 7-day windows per missing
    # pattern, it has the smallest bias and error of the forms compared -- the
    # equal-weight form over the populated bins, GGIR's profile-mean form, a
    # ratio of sample variances (``ddof=1``): mean error -0.024 against +0.104,
    # +0.051 and +0.095 when four nights in seven are missing, +0.014 against
    # +0.088, +0.061 and +0.094 on a pattern like a consumer tracker's.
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
