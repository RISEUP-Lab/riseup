"""Single-component cosinor fitting, in two explicitly-named variants.

Model, identical in both variants::

    y(t) = M + b1*cos(2*pi*h(t)/24) + b2*sin(2*pi*h(t)/24) + e

    MESOR     M    rhythm-adjusted 24-hour mean
    Amplitude A  = sqrt(b1^2 + b2^2)
    Acrophase phi= atan2(b2, b1), converted to clock hours [0, 24)
    R^2            proportion of variance explained -- see the warning below

where h(t) is the time of day of an observation: the centre of its hourly bin.

What differs is **what the model is fitted to**:

- :func:`fit_cosinor_profile` -- the window's 24-bin *mean diurnal profile*
  (each day's hour-of-day values already averaged together).
- :func:`fit_cosinor_series` -- the *full sequential hourly series*, every
  day's every hour as its own observation. This is GGIR's own formulation:
  ``GGIR:::cosinor_IS_IV_Analyses`` calls
  ``ActCR::ActCosinor(x = Xi_log, window = 1440/N)`` on the whole
  epoch-level series and reports ``R2 = cor(original, fittedY)^2`` over it.

Both are shipped (``schema.py``'s ``cosinor_profile_*``/``cosinor_series_*``)
rather than one being chosen, because the two disagree in an asymmetric and
useful way.

Why MESOR/amplitude/acrophase agree but R^2 does not
----------------------------------------------------
Averaging days before fitting is, on balanced data, an exact reweighting of
the same least-squares problem -- so the three *rhythm parameters* come out
near-identical: on a week of wrist ENMO the two routes agree on each to
within about one per cent of its value.

``R^2`` is a different matter. Day-averaging removes between-day variance
*before* the fit, so the profile-based ``R^2`` reports **how sinusoidal the
average day is**, not how much of the observed data's variance the rhythm
explains. On such a window it can read nearly twice the series-based value.
It is a real quantity, but it is not the quantity a
reader assumes when they see "cosinor R-squared", and it is *not* a
regularity index: between-day consistency is what ``IS`` measures, from the
same matrix, and the profile fit has averaged exactly that away.

**Report ``cosinor_series_r2``.** ``cosinor_profile_r2`` is kept alongside
it, not hidden, precisely because seeing both in one row makes the
distinction unmissable -- which a lone number never would.

Input transform
---------------
``ENMO`` is strongly right-skewed, so an untransformed least-squares fit is
dominated by the daytime tail. GGIR therefore fits ``log(x_mg + 1)``, and
``"log_mg_plus_1"`` follows it. Two deliberate departures from GGIR's
own handling:

- **Deterministic unit conversion.** GGIR guesses its input units
  (``if (max(Xi) < 13 && mean(Xi) < 1) Xi <- Xi * 1000``) because it must
  accept arbitrary input. This package knows its own units -- ``enmo`` is in
  ``g`` per ``schema.py`` -- so :func:`apply_transform` converts g -> mg
  unconditionally rather than reimplementing a heuristic that can misfire.
- **Applied before the profile is built, not after.** ``log(mean(x))`` is
  not ``mean(log(x))``. The caller (``windowing/classical.py``) transforms the
  hourly matrix *once*, then derives the mean profile from the transformed
  values, so both variants are genuinely two views of the same data.

The transform is cosinor-only, matching GGIR: in
``cosinor_IS_IV_Analyses``, ``Xi_log`` feeds ``ActCosinor``/
``ActExtendCosinor`` while ``g.IVIS`` is handed the un-logged ``Xi``. That
is also the right call independently -- IS/IV/RA are scale-invariant
(numerator and denominator are both quadratic in ``x``; RA is a ratio), so
transforming them would distort rather than standardise. ``mean``/``sd``/
``cv`` likewise stay in ``g``, where they are directly interpretable.

**Consequence, stated plainly:** under ``"log_mg_plus_1"`` (GGIR's transform
for ENMO), ``MESOR`` and ``amplitude`` are in log-mg units. They are *not* accelerations and cannot
be back-transformed to ``g`` -- ``E[log X] != log E[X]``. ``acrophase``
shifts slightly too (the log is monotone but non-linear, so the best-fitting
phase moves). ``R^2`` is unitless either way.
``transform="raw"`` fits in
``g``. Whichever ran is recorded per row in ``cosinor_transform``.

Where in its hour an observation sits
-------------------------------------
An hourly value is the mean over ``[h, h + 1)``, so the time it represents is
the **centre of its hour**, ``h + 0.5`` (:data:`BIN_CENTRE_H`), and that is the
time the fit gives it. Labelling a bin by its start (``h``) moves the fitted
peak half an hour early; labelling it by its end, as ``ActCR::ActCosinor`` does
(``time = rep(1:dim, n.days) / (60 / window)``), moves it half an hour late.
On a pure cosine sampled as hourly means the centre recovers the true peak
exactly; MESOR, amplitude and ``R^2`` do not depend on the label at all.

Standards status
----------------
No ``skdh`` equivalent exists for a cosinor fit (confirmed by inspecting
``skdh.features.lib``/``skdh.utility`` directly). Hand-rolled, under the
package's build-only-where-no-implementation-exists rule.
:func:`fit_cosinor_series` is **numerically cross-checked** against
``ActCR::ActCosinor`` 0.3.0, the cosinor GGIR 3.3.2 calls: on the same
transformed hourly series MESOR, amplitude and ``R^2`` agree to the fourth
decimal on synthetic and real Axivity inputs, with and without missing hours, and
the acrophase differs by exactly ActCR's half-hour end-of-bin label
(run by hand since it needs R).
The test
``test_cosinor.test_fit_cosinor_series_matches_actcr_actcosinor`` pins the
fit to ActCR's output on one transcribed series, to ``1e-8``.

What GGIR does differently, kept deliberately: on 60 s data GGIR fits the
minute series, so its log is applied to each minute before any averaging;
this package always fits hourly means and transforms the hourly mean. The
two therefore disagree on 60 s data (GGIR's MESOR is lower, by Jensen's
inequality, and its ``R^2`` far lower, because minute-level noise stays in the
residual); in exchange a 60 s and a 3600 s store of one recording, and an
hourly-only vendor cohort, describe the same quantity.

Window-level validity (minimum valid hours/days, QC pass/fail) is decided by
``windowing/classical.py`` before either function here is called. These
functions perform only the numerical preconditions an OLS fit itself needs,
not a QC policy.

Acrophase is returned in decimal hours [0, 24) and must be handled with
circular statistics -- never a linear mean/SD.

"""

from typing import NamedTuple

import numpy as np

#: Minimum number of populated observations required to fit the 3-parameter
#: model with at least one residual degree of freedom, which is what makes
#: ``r2`` meaningful. Identified from 3; 4 required.
MIN_POPULATED_BINS_FOR_FIT = 4

#: The transforms applied to the signal before fitting. **None is a default**: which
#: one is right depends on the column's unit (:data:`TRANSFORM_SIGNALS`), so every
#: caller names one. See this module's docstring.
TRANSFORMS: tuple[str, ...] = ("log_mg_plus_1", "log1p", "raw")

#: Which ``signal_column`` each transform may be applied to; ``None`` means any.
#:
#: **A transform is a statement about a unit, and the unit is the column's**. ``"log_mg_plus_1"`` is GGIR's rule for ENMO
#: in *g*: multiply by 1000 to reach mg, then ``log(x + 1)``. Applied to a
#: count it is ``log(1000x + 1)`` -- ``log(x) + 6.9`` for any non-zero count
#: and ``0`` at zero, a log with a 6.9-unit cliff that no reference uses.
#: Measured on the synthetic AoU ``steps`` store: it moves the acrophase by
#: more than an hour in a fifth of QC-passing windows against ``"raw"``
#: (p10/p90 -1.4/+1.4 h, max 9.7 h) and the series R² from 0.10 to 0.44, so
#: it is not a cosmetic difference. ``"log1p"`` is the count analogue --
#: ``log(x + 1)`` with no unit conversion -- and the two are kept distinct so
#: the ``cosinor_transform`` recorded on a row names exactly one operation.
#: ``windowing/classical.sweep_windows`` refuses a mismatch through
#: :func:`check_transform_applies`; a new g-valued or count-like column is
#: added here and nowhere else, the ``COUNT_LIKE_SIGNALS`` pattern.
TRANSFORM_SIGNALS: dict[str, tuple[str, ...] | None] = {
    "log_mg_plus_1": ("enmo",),
    "log1p": ("steps",),
    "raw": None,
}

#: Milligravity per gravity -- the deterministic g -> mg conversion used by
#: ``"log_mg_plus_1"``, in place of GGIR's units-guessing heuristic.
MG_PER_G = 1000.0

PROFILE_BINS = 24

#: Where an hourly bin's value is placed within its hour, in hours from the
#: bin's start: the centre, because the value is the mean over the hour. See
#: this module's docstring, "Where in its hour an observation sits".
BIN_CENTRE_H = 0.5


class CosinorResult(NamedTuple):
    """One cosinor fit. ``acrophase`` is decimal hours [0, 24), circular."""

    mesor: float
    amplitude: float
    acrophase: float
    r2: float


def check_transform_applies(transform: str, signal_column: str) -> None:
    """Refuse a transform whose unit assumption ``signal_column`` does not meet.

    Parameters
    ----------
    transform : str
        One of :data:`TRANSFORMS`.
    signal_column : str
        The epoch column about to be swept.

    Raises
    ------
    ValueError
        If ``transform`` is unknown, or :data:`TRANSFORM_SIGNALS` does not list
        ``signal_column`` under it.
    """
    if transform not in TRANSFORMS:
        raise ValueError(f"transform must be one of {TRANSFORMS}, got {transform!r}")
    permitted = TRANSFORM_SIGNALS[transform]
    if permitted is not None and signal_column not in permitted:
        raise ValueError(
            f"cosinor_transform={transform!r} is refused on signal_column "
            f"{signal_column!r}: it assumes a unit the column does not have "
            f"(permitted: {list(permitted)}). Use one of "
            f"{[t for t, s in TRANSFORM_SIGNALS.items() if s is None or signal_column in s]} "
            "-- see windowing/features/circadian/cosinor.TRANSFORM_SIGNALS."
        )


def apply_transform(values: np.ndarray, transform: str) -> np.ndarray:
    """Transform a signal array before cosinor fitting.

    Applied by the caller to the *hourly matrix*, once, before the mean
    diurnal profile is derived from it -- see this module's docstring for
    why the order matters and why this is cosinor-only.

    Parameters
    ----------
    values : numpy.ndarray
        Signal values, any shape. ``NaN`` propagates as ``NaN`` -- a missing
        hour stays missing.
    transform : {"log_mg_plus_1", "log1p", "raw"}
        ``"log_mg_plus_1"`` is GGIR's, **for ENMO in g**: convert
        ``g`` to ``mg``, then ``log(x + 1)``. The ``+1`` keeps ``x = 0``
        finite, which matters because ENMO is genuinely zero for long
        stretches of a still night. ``"log1p"`` is ``log(x + 1)`` with no
        unit conversion, for a **count** such as ``steps``. ``"raw"`` returns
        the input unchanged. Which columns each may be applied to is
        :data:`TRANSFORM_SIGNALS`, enforced by the sweep rather than here --
        this function sees an array, not a column name.

    Returns
    -------
    numpy.ndarray
        Transformed values, same shape as ``values``, always ``float``.

    Raises
    ------
    ValueError
        If ``transform`` is not one of :data:`TRANSFORMS`, or if a log
        transform is asked for on data containing negative values (``log`` of
        a negative is undefined; ENMO and a count are non-negative by
        construction, so a negative here means the wrong column was passed).
    """
    if transform not in TRANSFORMS:
        raise ValueError(f"transform must be one of {TRANSFORMS}, got {transform!r}")

    values = np.asarray(values, dtype=float)
    if transform == "raw":
        return values

    with np.errstate(invalid="ignore"):
        if np.any(values < 0):
            raise ValueError(
                f"transform={transform!r} requires non-negative values (ENMO and a "
                "count are non-negative by construction); got at least one negative "
                "value -- check that signal_column is an activity magnitude or a "
                "count, not a raw axis"
            )
    if transform == "log1p":
        return np.log(values + 1.0)
    return np.log(values * MG_PER_G + 1.0)


def fit_cosinor_profile(hourly_profile: np.ndarray) -> CosinorResult | None:
    """Fit the cosinor model to a 24-bin mean diurnal profile.

    The **profile-based** variant. Its ``mesor``/``amplitude``/``acrophase``
    are interchangeable with :func:`fit_cosinor_series`'s for practical
    purposes; its ``r2`` is **not** -- see this module's docstring before
    reporting it.

    Parameters
    ----------
    hourly_profile : numpy.ndarray, shape (24,)
        Mean signal value at each hour of the day (bin ``h`` covers
        ``[h, h + 1)`` and is fitted at its centre), already
        transformed by :func:`apply_transform` if a transform is in use.
        ``NaN`` bins are tolerated and dropped from the fit; at least
        :data:`MIN_POPULATED_BINS_FOR_FIT` must remain.

    Returns
    -------
    CosinorResult or None
        ``None`` if the profile isn't a 24-bin array, has fewer than
        :data:`MIN_POPULATED_BINS_FOR_FIT` populated bins, or is degenerate
        (zero variance across the populated bins).

    Notes
    -----
    Missing hour-of-day bins are dropped rather than voiding the fit: GGIR
    fits its own circadian models with ``na.rm = TRUE`` and gates on a
    *fraction* of valid data (``includecrit.part6 = 2/3``), not on
    completeness. How many bins may be missing before the window is rejected
    outright is ``windowing/classical.py``'s ``min_populated_profile_bins``
    gate, not this function's business.
    """
    y_full = np.asarray(hourly_profile, dtype=float)
    if y_full.ndim != 1 or len(y_full) != PROFILE_BINS:
        return None

    populated = ~np.isnan(y_full)
    hours = (np.arange(PROFILE_BINS, dtype=float) + BIN_CENTRE_H)[populated]
    return _fit(hours, y_full[populated])


def fit_cosinor_series(raw_hourly: np.ndarray) -> CosinorResult | None:
    """Fit the cosinor model to the full sequential hourly series.

    The **series-based** variant, matching GGIR's formulation. Every valid
    hour of every day in the window is one observation, so between-day
    variability stays in the residual and ``r2`` means what a reader
    expects: proportion of variance explained in the data as observed.
    This is the ``r2`` to report.

    Parameters
    ----------
    raw_hourly : numpy.ndarray, shape (n_days, 24)
        Hourly values, one row per calendar day in the window in
        chronological order, invalid/missing days as an all-``NaN`` row --
        ``nonparametric.py``'s ``raw_hourly`` contract, already transformed
        by :func:`apply_transform` if a transform is in use. Column ``h`` is
        hour-of-day ``h``, which is what supplies each observation's phase;
        row order is therefore irrelevant to this fit (unlike
        ``compute_iv``, which depends on it).

    Returns
    -------
    CosinorResult or None
        ``None`` if ``raw_hourly`` isn't an ``(n_days, 24)`` array, has
        fewer than :data:`MIN_POPULATED_BINS_FOR_FIT` valid observations, or
        is degenerate (zero variance).
    """
    matrix = np.asarray(raw_hourly, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] != PROFILE_BINS:
        return None

    values = matrix.reshape(-1)
    # Hour-of-day repeats every row; that -- not position in the series -- is
    # what the model reads as phase. Each bin sits at the centre of its hour.
    hours = np.tile(np.arange(PROFILE_BINS, dtype=float) + BIN_CENTRE_H, matrix.shape[0])

    populated = ~np.isnan(values)
    return _fit(hours[populated], values[populated])


def _fit(hours: np.ndarray, values: np.ndarray) -> CosinorResult | None:
    """Shared 3-parameter OLS behind both public variants.

    Kept as one implementation so the two variants can never drift apart on
    anything except what they are fed -- which is the entire intended
    difference between them.

    Parameters
    ----------
    hours : numpy.ndarray
        ``(N,)`` time of day of each observation in decimal hours -- the
        centre of its hourly bin -- already stripped of ``NaN`` positions.
    values : numpy.ndarray
        ``(N,)`` observed values, aligned to ``hours``.

    Returns
    -------
    CosinorResult or None
    """
    if len(values) < MIN_POPULATED_BINS_FOR_FIT:
        return None

    # Design matrix: [intercept, cos(2*pi*h/24), sin(2*pi*h/24)]
    design = np.column_stack(
        [
            np.ones(len(hours)),
            np.cos(2 * np.pi * hours / PROFILE_BINS),
            np.sin(2 * np.pi * hours / PROFILE_BINS),
        ]
    )

    try:
        beta, *_ = np.linalg.lstsq(design, values, rcond=None)
    except np.linalg.LinAlgError:
        return None

    mesor, b1, b2 = beta
    amplitude = np.sqrt(b1**2 + b2**2)

    # The model y = M + b1*cos(theta) + b2*sin(theta) expands A*cos(theta - phi)
    # with b1 = A*cos(phi) and b2 = A*sin(phi), so phi = atan2(b2, b1) and the
    # peak sits at theta = phi -- i.e. acrophase is peak clock time. (The
    # atan2(-b2, b1) form belongs to the y = M + A*cos(theta + phi)
    # parameterisation and would mirror the peak about midnight, reading a
    # late-afternoon peak as an early-morning one.)
    phi_hours = (np.arctan2(b2, b1) * PROFILE_BINS / (2 * np.pi)) % PROFILE_BINS

    residual_ss = np.sum((values - design @ beta) ** 2)
    total_ss = np.sum((values - np.mean(values)) ** 2)
    if total_ss < 1e-12:
        return None  # zero variance -- degenerate signal

    return CosinorResult(
        mesor=float(mesor),
        amplitude=float(amplitude),
        acrophase=float(phi_hours),
        r2=float(1.0 - residual_ss / total_ss),
    )
