"""skdh-wrapped van Hees autocalibration. Raw accelerometer signal only.

Wraps ``skdh``'s autocalibration behind this package's own module interface
rather than calling it directly from feature code, so it stays a swappable
backend. Does not apply to ``datasets/`` -- there is
no raw tri-axial signal to calibrate.

The fit is ``skdh``'s own (``CalibrateAccelerometer``'s iterative closest
point fit, with its parameter names and defaults, mirroring the published,
validated algorithm's own defaults rather than inventing new ones). **The loop
around it is this module's**: ``skdh`` fits the first ``min_hours`` of the
recording and adds 12 hours at a time until a fit meets its target or the
recording runs out, and :func:`calibrate` runs that same loop, on ``skdh``'s
own rolling 10-second statistics, so that it can do five things ``skdh``'s
public method does not:

- **Fit a recording holding less than ``min_hours`` on all of it**
  (:data:`MIN_FIT_HOURS`). van Hees et al. (2014) fit the first 72 hours of a
  recording, and *"If the file length is <3 days, then all available data are
  used"*; they considered only recordings of at least 24 hours. ``skdh``'s
  documentation of ``min_hours`` says the same and sets the floor: with less
  data than that, but more than 12 hours, calibration is still performed on
  all of it. Its code instead warns *"No Calibration performed"* and returns.
  This loop follows the method and the documentation: a recording holding at
  least 12 hours and less than ``min_hours`` is fitted once, on all its
  samples, and that fit ends as the last fit of any recording does (below).
  A recording holding less than 12 hours is not fitted. Hours are samples
  divided by the sampling rate, as in ``skdh``, so a gap adds none. The floor
  is *at least* 12 hours because a ``min_hours`` of 12 calibrates a recording
  of exactly 12 hours in ``skdh``.
- **Choose which still windows the fit is given** (:data:`GRAVITY_BAND_G`).
  A still sensor reads gravity, about 1 *g*: that is the premise of the method
  (van Hees et al. 2014), and the fit moves every still reading onto the unit
  sphere. ``skdh`` and GGIR leave out a still window only when an axis's mean
  is 2 *g* or more. A device whose range ends just below 2 *g* (an Empatica
  E4's highest reading is 1.984 *g*) can hold an axis at that limit for hours,
  and those windows then enter the fit, which can answer by shrinking the
  axes almost to nothing: every still reading lies on the sphere, the
  target is met, and the corrected signal is flat. So the fit takes
  only the still windows whose vector magnitude is within 0.5 *g* of 1 *g*,
  the rule the first version of pampro's calibration used (*"within 0.5g of
  1g"*).
- **Refuse a fit whose result is implausible** (:data:`MAX_GAIN_DIFFERENCE`).
  ``skdh`` accepts a fit by its error on the still windows alone, and gains
  near 0 put any reading on the unit sphere, so a fit that destroys the signal
  can pass. The band removes the cause seen so far; this refuses the outcome,
  whatever its cause: a fit with any axis's gain outside 1 +/- 0.2 neither
  ends the loop nor, as the last fit, is applied, as Axivity's omconvert
  discards it (``maximumScaleDiff = 0.2``).
- **End the loop as the method does** (:data:`APPLY_FIT_ABOVE_TARGET`). A fit
  *meets the target* when ``skdh``'s own test passes: the still windows
  reach beyond ``sphere_crit`` on both sides of every axis (without which no
  fit is made), and the fit's error, the mean distance from 1 *g* of the
  corrected still windows, is below 0.01 *g* (:data:`TARGET_ERROR_G`) and
  below the error before it. The loop stops at the first fit that meets the
  target and keeps every gain within the bound, and applies it. When the
  recording runs out first, ``skdh``'s code rejects the last fit and leaves
  the signal as recorded. van Hees et al. (2014) do otherwise: they replace
  the correction by none (gain 1, offset 0) only *"If the calibration error
  after autocalibration was higher than before autocalibration"*, *"to avoid
  a negative influence of autocalibration on the data"*; and GGIR, the
  method's reference implementation, applies the last fit whenever its error
  is not higher than before, even at 0.01 *g* or more (``g.part1``). So this
  loop decides on the last fit, the one on all the data, in this order: no
  fit could be made (``"sphere"``); a gain lies outside the bound
  (``"gain"``); the fit raised the error (``"error"``); otherwise the fit is
  applied, with ``target_met`` ``False``. The first test comes first because
  where no fit was made the two errors are equal and the coefficients are
  the identity, which must never count as applied. Equal errors (both
  rounded to five decimals, as ``skdh`` and GGIR round them) are not a rise,
  so such a fit is applied, as in GGIR. With ``apply_fit_above_target=False``
  the last fit is rejected as ``skdh``'s code rejects it.
- **Report what the fit did** (``fit_report``): how many hours it used, how
  many still windows it was given, how many the band left out, and its
  error before and after. ``skdh`` computes the errors and returns neither.

With the band, the gain bound and the end of the loop all switched off
(``gravity_band_g=None``, ``max_gain_difference=None``,
``apply_fit_above_target=False``) the loop gives ``skdh``'s own outcome,
coefficients and corrected signal exactly on every recording of ``min_hours``
or more, and on every one holding less than 12 hours (where neither attempts
a fit), which a test holds; ``skdh`` is pinned to one version for that reason,
because the fit and the rolling statistics are private to it. On a recording
in between, where ``skdh``'s code attempts nothing, the loop gives ``skdh``'s
outcome on the same recording with ``min_hours`` set to its length, which a
test holds too.

Four more adaptations beyond a literal passthrough:

- ``skdh`` requires ``time`` as unix seconds; this package's raw-signal
  table (the dataset adapter's output) is naive-local. Converted internally via ``datetime64[ns].astype("int64") / 1e9``,
  exact and lossless since naive timestamps are already stored as
  nanoseconds-since-epoch (no true UTC offset needed for this -- only
  self-consistent relative spacing matters to the calibration algorithm).
- **Three outcomes, told apart.** With less than 12 hours of data
  (:data:`MIN_FIT_HOURS`) no fit is attempted. Otherwise the loop fits, and
  either applies a fit or **rejects** the last one (``rejected_reason``:
  ``"sphere"``, ``"gain"`` or ``"error"``, above) and returns the input
  acceleration unchanged *beside the rejected coefficients*, with a
  ``UserWarning`` ("Recalibration not done ..."), as ``skdh`` does. So
  ``calibrated`` means **a fit was applied**, ``target_met`` whether that fit
  met the target, and a rejected fit's coefficients are kept as
  ``rejected_fit``, never reported as the correction. A last fit applied
  without meeting the target warns too ("Recalibration applied above the
  target ...").
- **An applied fit's coefficients are recorded too** (``applied_fit``).
  The gain bound is wide (1 +/- 0.2) and nothing bounds the offsets, so
  recording them is what lets a reader see a fit that is applied and unusual.
- **Whether the temperature term runs is the caller's**, by passing
  ``temperature`` or not. van Hees et al. (2014) model the drift of the
  *sensor's own* temperature, read from the on-board channel of the GENEActiv,
  the one device they used; RISE UP gives the Axivity's on-board channel,
  which also measures the device, to the same term. A skin thermometer (the
  Empatica E4's and EmbracePlus's) measures something else, so their pathways
  declare ``temperature_kind="skin"`` and the pipeline calibrates them without
  it (:func:`temperature_for_calibration`).
"""

import types
import typing as t
import warnings

import numpy as np
import numpy.typing as npt
from skdh.preprocessing import CalibrateAccelerometer
from skdh.preprocessing.calibrate import Store as _RollingStatistics

from riseup.preprocessing import timebase
from riseup.preprocessing.sensors.checks import (
    check_flag,
    check_number,
    check_one_per_sample,
)

#: The hours of signal the first fit reads by default, counted from the start of
#: a session: the first 72 hours, as van Hees et al. (2014) fit them, and
#: ``skdh``'s own default. GGIR, the method's reference implementation, reads
#: 168 hours by default (its parameter documentation, version 3.4-0): it
#: changed the default to 168 in its version 3.0-10 (its NEWS.md), because more
#: data gives a better model (its issue #1101). RISE UP keeps 72, the value the
#: method was published and evaluated with and the wrapped library's. :func:`calibrate`'s default, and
#: every raw-sensor command's (``--calibration-min-hours``), so that one value
#: holds on every device; a session holding less than this is fitted on all of
#: it (:data:`MIN_FIT_HOURS`). Recorded in a build's settings as
#: ``calibration_min_hours``.
DEFAULT_MIN_HOURS: float = 72.0

#: The least signal, in hours, a fit is attempted on. A session holding at least
#: this and less than ``min_hours`` is fitted once, on all of it (van Hees et
#: al. 2014: *"If the file length is <3 days, then all available data are
#: used"*, of recordings of at least 24 hours, the shortest they considered;
#: ``skdh``'s documentation of ``min_hours`` sets the floor: *"but still more
#: than 12 hours"*); one holding less is not fitted. "At least", because
#: ``skdh`` calibrates a 12-hour recording when ``min_hours`` is 12, its least.
#: Recorded in a build's settings as ``calibration_min_fit_hours``
#: (:data:`BUILD_SETTINGS`).
MIN_FIT_HOURS: int = 12

#: The still windows a fit is given, by their vector magnitude in *g*:
#: ``(lowest, highest)``, both kept. A still sensor reads gravity, so a still
#: window far from 1 *g* is a fault of the recording (an axis held at the end
#: of the range, a dead axis), not a point on the sphere. The band is that of
#: pampro's calibration as first published, which keeps still time whose vector
#: magnitude is *"within 0.5g of 1g"*; its maintained version keeps 0.8 to
#: 1.2 *g*. The wider one intervenes least. Recorded per recording in the QC
#: record (``calibration_gravity_band_g``) and in a build's settings
#: (:data:`BUILD_SETTINGS`).
GRAVITY_BAND_G: tuple[float, float] = (0.5, 1.5)

#: The largest difference from 1 an applied fit's gain may have, on any axis
#: (a *gain* is the scale the fit applies to one axis): a fit with one beyond
#: it does not end the loop, and as the last fit it is rejected and the signal
#: left as recorded. Axivity's omconvert discards a fit on the same check
#: (``maximumScaleDiff = 0.2``). Recorded where the band is.
MAX_GAIN_DIFFERENCE: float = 0.2

#: The calibration error, in *g*, a fit must fall below to meet the target (the
#: error is the mean distance from 1 *g* of the corrected still windows): van
#: Hees et al. (2014)'s 10 m*g*, *"close to the resolution of the data"*, and
#: ``skdh``'s, which writes it inside its fit rather than as a parameter. A fit
#: meets the target when its error is below this and below the error before it.
TARGET_ERROR_G: float = 0.01

#: What becomes of the last fit, the one on all of a session, when no fit has
#: met the target (:data:`TARGET_ERROR_G`) with every gain within
#: :data:`MAX_GAIN_DIFFERENCE`. ``True``: it is applied, with ``target_met``
#: ``False``, unless no fit could be made, a gain lies outside the bound, or the
#: fit raised the error. ``False``: it is rejected, as ``skdh``'s code rejects
#: it. ``True``, because van Hees et al. (2014) revert to no correction only
#: when the fit raised the error, and GGIR applies such a fit: a fit that
#: lowered the error, even short of 0.01 *g*, brings the still readings nearer
#: 1 *g* than none does. Recorded where the band is.
APPLY_FIT_ABOVE_TARGET: bool = True

#: What a build of raw-sensor tables records of the calibration beyond its
#: flags: each decides stored values, and no flag sets it, so two stores built
#: with and without one are told apart and a resume across a change is refused.
BUILD_SETTINGS: dict[str, t.Any] = {
    "calibration_gravity_band_g": GRAVITY_BAND_G,
    "calibration_max_gain_difference": MAX_GAIN_DIFFERENCE,
    "calibration_min_fit_hours": MIN_FIT_HOURS,
    "calibration_apply_fit_above_target": APPLY_FIT_ABOVE_TARGET,
}

#: Why the last fit, the one on all of a session, was rejected
#: (``rejected_reason``), in the order they are tested: the still windows do not
#: reach both sides of every axis, so no fit could be made; a gain lies outside
#: :data:`MAX_GAIN_DIFFERENCE`; the fit raised the error. With
#: ``apply_fit_above_target`` off the test is ``skdh``'s: a gain is tested only
#: on a fit that met the target, and ``"error"`` is every fit made that did not
#: meet it (an error that did not fall, or stayed at 0.01 *g* or more).
REJECTED_SPHERE: str = "sphere"
REJECTED_ERROR: str = "error"
REJECTED_GAIN: str = "gain"
REJECTED_REASONS: tuple[str, ...] = (REJECTED_SPHERE, REJECTED_ERROR, REJECTED_GAIN)

#: The keys of :func:`calibrate`'s ``fit_report``, in order.
FIT_REPORT_KEYS: tuple[str, ...] = (
    "hours_used",
    "n_still_windows",
    "n_still_windows_outside_band_in_fit",
    "error_before_g",
    "error_after_g",
)

#: The length of the windows stillness is judged in, in seconds: ``skdh``'s
#: (and van Hees et al. 2014's), which it does not expose as a parameter.
STILL_WINDOW_S: int = 10

#: ``skdh``'s own guard inside its fit: a window with an axis whose mean is
#: this many *g* or more is not still (*"to prevent clipped signals"*). Restated
#: by :func:`still_windows`, for counting only.
_SKDH_AXIS_MEAN_GUARD_G: float = 2.0

#: The decimals ``skdh`` rounds a fit's error to before testing it.
_SKDH_ERROR_DECIMALS: int = 5

#: The hours ``skdh`` adds to the fitted stretch each time a fit is not accepted.
_SKDH_STEP_HOURS: int = 12

#: What a pathway's ``temperature`` channel measures, as its adapter declares
#: it in ``metadata["temperature_kind"]`` (device knowledge, never inferred
#: from the data). ``"device"``: the accelerometer's own on-board temperature
#: (Axivity, GENEActiv), the quantity van Hees et al. (2014) correct for.
#: ``"skin"``: a skin thermometer (Empatica E4, EmbracePlus).
TEMPERATURE_KINDS: tuple[str, ...] = ("device", "skin")


def temperature_for_calibration(temperature, temperature_kind: str | None):
    """The temperature to give the calibration's temperature term, or ``None`` to drop it.

    Parameters
    ----------
    temperature : numpy.ndarray or None
        The recording's temperature channel, if it has one.
    temperature_kind : str or None
        What the channel measures, as the pathway declares it
        (:data:`TEMPERATURE_KINDS`). ``None``: the pathway declares nothing,
        and the channel is used as it always was.

    Returns
    -------
    numpy.ndarray or None
        ``temperature``, except ``None`` for a skin thermometer: van Hees et al.
        (2014)'s term models the sensor's own temperature, which skin
        temperature is not.

    Raises
    ------
    ValueError
        If ``temperature_kind`` is not ``None`` and not in :data:`TEMPERATURE_KINDS`.
    """
    if temperature_kind is not None and temperature_kind not in TEMPERATURE_KINDS:
        raise ValueError(
            f"temperature_kind must be one of {TEMPERATURE_KINDS} or None, got {temperature_kind!r}")
    return None if temperature_kind == "skin" else temperature


def _coefficients(
    offset: npt.ArrayLike, scale: npt.ArrayLike, temperature_scale: npt.ArrayLike
) -> dict[str, list[float]]:
    """A fit's coefficients as plain lists, for a JSON record."""
    return {
        "offset": np.asarray(offset, dtype=float).ravel().tolist(),
        "scale": np.asarray(scale, dtype=float).ravel().tolist(),
        "temperature_scale": np.asarray(temperature_scale, dtype=float).ravel().tolist(),
    }


def window_samples(fs: float) -> int:
    """Samples in one stillness window (:data:`STILL_WINDOW_S`) at ``fs`` Hz, as ``skdh`` counts them."""
    return int(STILL_WINDOW_S * fs)


def still_windows(window_sd: np.ndarray, window_mean: np.ndarray, *, sd_criteria: float) -> np.ndarray:
    """Which 10-second windows the fit calls still.

    ``skdh``'s rule, restated because its fit applies it without returning
    it: every axis's standard deviation below ``sd_criteria`` and every axis's
    mean below 2 *g* in size. Used to count and to report, never to choose what
    the fit takes: the fit applies its own rule to the windows it is given. A
    test holds the restatement to ``skdh``, by the fit's own error.

    Parameters
    ----------
    window_sd, window_mean : numpy.ndarray
        ``(W, 3)``: each window's per-axis standard deviation and mean, in *g*.
    sd_criteria : float
        The stillness threshold in *g* (:func:`calibrate`'s).

    Returns
    -------
    numpy.ndarray
        ``(W,)`` bool. A window holding a ``NaN`` is not still.
    """
    return (np.all(window_sd < sd_criteria, axis=1)
            & np.all(np.abs(window_mean) < _SKDH_AXIS_MEAN_GUARD_G, axis=1))


def within_gravity_band(window_mean: np.ndarray, gravity_band_g: tuple[float, float] | None) -> np.ndarray:
    """Which windows' vector magnitude lies inside the band, its two ends included.

    Parameters
    ----------
    window_mean : numpy.ndarray
        ``(W, 3)``: each window's per-axis mean, in *g*.
    gravity_band_g : tuple of float, or None
        ``(lowest, highest)`` in *g*; ``None`` is no band, and every window is inside.

    Returns
    -------
    numpy.ndarray
        ``(W,)`` bool. A window holding a ``NaN`` is outside a band.
    """
    if gravity_band_g is None:
        return np.ones(len(window_mean), dtype=bool)
    lowest, highest = gravity_band_g
    magnitude = np.linalg.norm(window_mean, axis=1)
    return (magnitude >= lowest) & (magnitude <= highest)


def within_gain_bound(scale: npt.ArrayLike, max_gain_difference: float | None) -> bool:
    """Whether every axis's gain lies within ``max_gain_difference`` of 1, the bound included.

    Parameters
    ----------
    scale : array-like
        A fit's gain on each axis.
    max_gain_difference : float or None
        :func:`calibrate`'s; ``None`` is no bound, and every fit is inside.

    Returns
    -------
    bool
        A fit with a ``NaN`` gain is outside a bound.
    """
    if max_gain_difference is None:
        return True
    return bool(np.all(np.abs(np.asarray(scale, dtype=float) - 1) <= max_gain_difference))


def _reaches_both_sides(window_mean: np.ndarray, sphere_crit: float) -> bool:
    """Whether the still windows reach beyond ``sphere_crit`` on both sides of every axis.

    ``skdh``'s rule for attempting a fit, restated because it returns the same for
    a fit it did not make and for one it made and did not accept. It decides
    whether a last fit can be applied above the target: where it is false no
    fit was made, so the coefficients are the identity and the two errors
    equal, and the session is rejected for ``"sphere"`` rather than counted as
    calibrated (:func:`_last_fit_rejected`). It is false with fewer than two
    still windows, since one window cannot lie on both sides of an axis.
    """
    return bool(len(window_mean)) and bool(
        np.all((window_mean.min(axis=0) < -sphere_crit) & (window_mean.max(axis=0) > sphere_crit)))


def _checked_gain_difference(max_gain_difference: float | None) -> float | None:
    """The gain bound as a float, or ``None``; refused unless above 0 and below 1."""
    if max_gain_difference is None:
        return None
    try:
        value = float(max_gain_difference)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"max_gain_difference must be None or a number above 0 and below 1, got {max_gain_difference!r}"
        ) from exc
    if not 0 < value < 1:
        raise ValueError(f"max_gain_difference must be above 0 and below 1, got {max_gain_difference!r}")
    return value


def _checked_band(gravity_band_g: t.Iterable[float] | None) -> tuple[float, float] | None:
    """The band as two floats, or ``None``; refused unless ``0 <= lowest < 1 < highest``."""
    if gravity_band_g is None:
        return None
    try:
        lowest, highest = (float(v) for v in gravity_band_g)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"gravity_band_g must be None or (lowest, highest) in g, got {gravity_band_g!r}") from exc
    if not 0 <= lowest < 1 < highest:
        raise ValueError(
            "gravity_band_g must hold 1 g, the reading of a still sensor, strictly inside it and start at "
            f"0 or above; got {gravity_band_g!r}")
    return lowest, highest


def _fit_error(
    window_mean: np.ndarray,
    offset: npt.ArrayLike,
    scale: npt.ArrayLike,
    temperature_term: npt.ArrayLike,
) -> float | None:
    """The mean distance from 1 *g* of the corrected still windows, rounded as ``skdh`` rounds it."""
    if not len(window_mean):
        return None
    corrected = (window_mean + offset) * scale + temperature_term
    error = np.mean(np.abs(np.linalg.norm(corrected, axis=1) - 1))
    return float(np.around(error, decimals=_SKDH_ERROR_DECIMALS))


def _last_fit_rejected(
    report: dict[str, t.Any],
    scale: npt.ArrayLike,
    *,
    fit_made: bool,
    gain_bound: float | None,
    gain_refused: bool,
    apply_fit_above_target: bool,
) -> str | None:
    """Why the last fit, the one on all of a session that no fit met the target on, is rejected; ``None``: applied.

    The order is the module docstring's. No fit made comes first: its two errors are equal and its
    coefficients the identity, which must never count as applied. An error after that is not a number
    is never "not higher", so such a fit is rejected. With ``apply_fit_above_target`` off, ``skdh``'s own
    end: the last fit is always rejected, for its gain only where it met the target (``gain_refused``).
    """
    if not apply_fit_above_target:
        if gain_refused:
            return REJECTED_GAIN
        return REJECTED_ERROR if fit_made else REJECTED_SPHERE
    if not fit_made:
        return REJECTED_SPHERE
    if not within_gain_bound(scale, gain_bound):
        return REJECTED_GAIN
    if not report["error_after_g"] <= report["error_before_g"]:
        return REJECTED_ERROR
    return None


def _errors_words(report: dict[str, t.Any]) -> str:
    """A fit's calibration error before and after it, for a warning: ``"0.0152 g before it, 0.0126 g after"``."""
    return f"{report['error_before_g']:g} g before it, {report['error_after_g']:g} g after"


def _rejected_words(
    reason: str, report: dict[str, t.Any], *, gain_bound: float | None, apply_fit_above_target: bool
) -> str:
    """What was wrong with a rejected last fit, for its warning."""
    if reason == REJECTED_SPHERE:
        return "could not be made, as the still windows do not reach both sides of every axis"
    if reason == REJECTED_GAIN:
        return f"rescales an axis by more than {gain_bound:g}"
    if apply_fit_above_target:
        return f"raised the calibration error ({_errors_words(report)})"
    return (f"did not bring the calibration error below {TARGET_ERROR_G:g} g and below the error before it "
            f"({_errors_words(report)})")


def _above_target_words(report: dict[str, t.Any]) -> str:
    """How an applied last fit fell short of the target, for its warning."""
    if report["error_after_g"] >= TARGET_ERROR_G:
        return f"its calibration error stayed at or above {TARGET_ERROR_G:g} g ({_errors_words(report)})"
    return f"it did not lower the calibration error ({_errors_words(report)})"


def check_settings(
    *,
    fs: float | None = None,
    apply: bool = True,
    sphere_crit: float = 0.3,
    min_hours: float = DEFAULT_MIN_HOURS,
    sd_criteria: float = 0.013,
    max_iter: int = 1000,
    tol: float = 1e-10,
    gravity_band_g: tuple[float, float] | None = GRAVITY_BAND_G,
    max_gain_difference: float | None = MAX_GAIN_DIFFERENCE,
    apply_fit_above_target: bool = APPLY_FIT_ABOVE_TARGET,
) -> None:
    """Refuse a setting :func:`calibrate` cannot use, before any signal is read.

    The parameters are :func:`calibrate`'s, with its defaults. Each range is the
    one in which the setting means what :func:`calibrate`'s docstring says:
    ``sphere_crit``, ``min_hours`` and ``tol`` may be 0 (scikit-digital-health
    reads a ``min_hours`` of 0 as its least, 12, and a ``tol`` of 0 runs every
    iteration), while an ``sd_criteria`` of 0 calls no window still and a
    ``max_iter`` of 0 fits nothing, so no recording could be calibrated.

    Raises
    ------
    TypeError
        If a number is not a number, or ``apply`` or ``apply_fit_above_target``
        is not ``True`` or ``False``.
    ValueError
        If ``fs`` is given and not above 0; if ``sphere_crit``, ``min_hours``
        or ``tol`` is below 0, or ``sd_criteria`` is not above 0; if
        ``max_iter`` is not a whole number of at least 1; if any is not finite;
        if ``gravity_band_g`` or ``max_gain_difference`` is not as
        :func:`calibrate` documents.
    """
    if fs is not None:
        check_number("fs", fs, above=0)
    check_flag("apply", apply)
    check_flag("apply_fit_above_target", apply_fit_above_target)
    check_number("sphere_crit", sphere_crit, at_least=0)
    check_number("min_hours", min_hours, at_least=0)
    check_number("sd_criteria", sd_criteria, above=0)
    check_number("max_iter", max_iter, at_least=1, whole=True)
    check_number("tol", tol, at_least=0)
    _checked_band(gravity_band_g)
    _checked_gain_difference(max_gain_difference)


def calibrate(
    time,
    accel: np.ndarray,
    *,
    temperature: np.ndarray | None = None,
    fs: float | None = None,
    apply: bool = True,
    sphere_crit: float = 0.3,
    min_hours: float = DEFAULT_MIN_HOURS,
    sd_criteria: float = 0.013,
    max_iter: int = 1000,
    tol: float = 1e-10,
    gravity_band_g: tuple[float, float] | None = GRAVITY_BAND_G,
    max_gain_difference: float | None = MAX_GAIN_DIFFERENCE,
    apply_fit_above_target: bool = APPLY_FIT_ABOVE_TARGET,
) -> dict[str, t.Any]:
    """Correct each axis's offset and scale from the moments the device lay still.

    An accelerometer's axes drift from their factory calibration, and a
    sensor that reads 1.02 *g* at rest adds a false 0.02 *g* of movement to
    every minute. Autocalibration (van Hees et al. 2014) corrects this from
    the recording itself. It finds the 10-second windows in which the device
    lay still. A still device measures gravity alone, so each of those
    readings should have a length of 1 *g*, and the method fits an offset and
    a scale for each axis (and, when a temperature is given, a temperature
    coefficient) that bring them onto a sphere of radius 1 *g*.

    The fit is scikit-digital-health's
    (``skdh.preprocessing.CalibrateAccelerometer``), with the library's
    defaults. It is tried on the first ``min_hours`` of the signal, then on
    12 hours more at a time, until a fit meets the target or the signal is
    used up. A fit *meets the target* when the still readings reach beyond
    ``sphere_crit`` on both sides of every axis, without which no fit is
    made, and the fit brings their mean distance from 1 *g* (the
    *calibration error*) below 0.01 *g* and below the error before it: the
    library's test. A signal holding less than ``min_hours``, but at least
    12 hours, is fitted once, on all of it. van Hees et al. (2014) fit all of
    a recording shorter than their 72 hours (the shortest they considered
    held 24 hours), and the library's documentation sets the floor of 12
    hours; the library's own code leaves such a signal uncalibrated. RISE UP
    adds two safeguards of its own, either of which can be switched off:
    only the still windows whose length is near 1 *g* enter the fit
    (``gravity_band_g``), and a fit that would rescale an axis too much does
    not end the search (``max_gain_difference``).

    When the signal is used up and no fit has met the target, what happens
    is decided on the last fit, the one on all of the signal. It is
    rejected if no fit could be made, if it rescales an axis beyond the
    bound, or if it raised the calibration error. Otherwise it is applied,
    and the result says it did not meet the target. This follows van Hees et
    al. (2014), who drop a correction only when it raised the error, so that
    autocalibration never makes the data worse, and GGIR, the method's
    reference implementation, which applies such a fit.
    scikit-digital-health's own code rejects it, and
    ``apply_fit_above_target=False`` does the same.

    There are three outcomes, and the result says which occurred. The
    signal held less than 12 hours and no fit was attempted; or the last fit
    was rejected; or a fit was applied, and ``target_met`` says whether it
    met the target. When no fit is applied, the signal comes back as it was
    given, with a warning; a fit applied without meeting the target warns
    too. Use the function after ``resample_to_uniform`` and before anything
    is measured from the signal, one *session* at a time (a session is one
    deployment of a device on a participant).

    Parameters
    ----------
    time : array-like of datetime64
        The time of each sample, one value per sample. It is used only to
        work out the sampling rate when ``fs`` is not given, so a time zone
        on it changes nothing.
    accel : numpy.ndarray of shape (N, 3)
        The acceleration along the three axes, in *g*, evenly sampled.
    temperature : numpy.ndarray of shape (N,), optional
        The temperature of the sensor itself, in °C, one value per sample.
        When it is given, the fit also estimates how each axis's reading
        changes with temperature, and the correction removes that change.
        Give it only for a device whose channel measures the device (an
        Axivity's does). Leave it out for a channel that measures the skin
        (an Empatica's): the method's temperature term models the sensor's
        own temperature. By default, only offset and scale are fitted.
    fs : float, optional
        The sampling rate, in samples per second, above 0. By default it is
        worked out from ``time``, as one over the mean spacing of the
        samples.
    apply : bool, default True
        Apply the fit the function settles on to the signal. With ``False``
        that fit is reported (``offset``, ``scale``, ``temperature_scale``,
        ``target_met``) and not applied: ``accel`` comes back as given and
        ``calibrated`` is ``False``.
    sphere_crit : float, default 0.3
        How far from zero, in *g*, the still readings must reach on both
        sides of every axis before a fit is made. It guards against fitting
        a device that lay in too few positions: a higher value asks for more
        varied positions, so fewer recordings are calibrated. It may be 0
        or more.
    min_hours : float, default 72
        The hours of signal the first fit reads, counted from the start: by
        default the first 72, as in van Hees et al. (2014). It is rounded up
        to a multiple of 12, so 24 means 24 and 30 means 36; the least is
        12, which 0 also means. A signal holding less than this, but at
        least 12 hours, is fitted on all of it. A signal holding less than
        12 hours is not calibrated, whatever the value. Hours are samples
        divided by ``fs``, so a gap in the signal adds none.
    sd_criteria : float, default 0.013
        The stillness threshold, in *g*, above 0. A 10-second window is
        still when the standard deviation of every axis is below it and the
        mean of every axis is below 2 *g* in size.
    max_iter : int, default 1000
        The most iterations one fit may take, a whole number of at least 1.
    tol : float, default 1e-10
        A fit stops iterating once the residuals of the two iterations
        before the current one differ by less than this, so it runs three
        iterations at the least. With 0 every fit runs ``max_iter``
        iterations.
    gravity_band_g : tuple of float or None, default (0.5, 1.5)
        The lowest and highest length, in *g*, a still window's mean reading
        may have to enter the fit; both ends are allowed. A still window far
        from 1 *g* is a fault of the recording, such as an axis held at the
        end of its range, and can pull the fit towards a wrong answer. The
        band must contain 1 and start at 0 or above. ``None`` gives the fit
        every still window, as the library alone does.
    max_gain_difference : float or None, default 0.2
        The most any axis's scale may differ from 1 in an applied fit. A fit
        beyond it does not end the search: more hours are tried, and with
        none left the fit is rejected. The library judges a fit by its error
        on the still windows alone, and this refuses one that rescales an
        axis implausibly, whatever its error. It must be above 0 and below
        1. ``None`` sets no bound, as in the library.
    apply_fit_above_target : bool, default True
        What becomes of the last fit, on all of the signal, when no fit has
        met the target. With ``True`` it is applied, with ``target_met``
        ``False``, provided a fit could be made, every scale is within
        ``max_gain_difference`` and the calibration error after it is not
        higher than before (two equal errors, each rounded to five decimals,
        count as not higher); otherwise it is rejected. This is the rule of
        van Hees et al. (2014) and of GGIR. With ``False`` it is rejected
        whatever its error, as scikit-digital-health's code does.

    Returns
    -------
    dict
        These entries:

        - ``"calibrated"`` (bool): a fit was applied to the returned
          ``accel``.
        - ``"target_met"`` (bool or None): whether the fit in ``offset``
          and ``scale`` met the target. ``True``: it did. ``False``: it is
          the last fit, applied (with ``apply``) though it did not, which
          only ``apply_fit_above_target`` allows. ``None`` when there is no
          such fit: none was attempted, or the last one was rejected.
        - ``"accel"``: the corrected signal, a new array of shape (N, 3),
          when ``calibrated`` is ``True``; otherwise the array you gave.
        - ``"offset"``, ``"scale"``: the fit's two coefficients for each
          axis, arrays of shape (3,); ``None`` when no fit was attempted or
          the last one was rejected. The corrected signal is
          ``(accel + offset) * scale``.
        - ``"temperature_scale"``: the fit's temperature coefficient for
          each axis, an array of shape (1, 3), all zero without a
          temperature; ``None`` when ``offset`` is. With a temperature, the
          correction adds the temperature's difference from its mean over
          the still windows, times this coefficient.
        - ``"applied_fit"``: the coefficients that were applied, as a dict
          of lists (``offset``, ``scale``, ``temperature_scale``); ``None``
          unless ``calibrated`` is ``True``.
        - ``"rejected_fit"``: the coefficients of the last fit when it was
          rejected, in the same form; they were not applied. ``None``
          otherwise.
        - ``"rejected_reason"``: why that fit was rejected; ``None`` unless
          ``rejected_fit`` is set. ``"sphere"``: the still readings did not
          reach both sides of every axis, so no fit could be made.
          ``"gain"``: a scale was outside ``max_gain_difference``.
          ``"error"``: the fit raised the error; with
          ``apply_fit_above_target`` set to ``False``, also a fit that did
          not lower it, or left it at 0.01 *g* or more.
        - ``"fit_report"``: what the last fit read, applied or rejected,
          as a dict; ``None`` when no fit was attempted. ``hours_used`` is
          the hours of signal it read, from the start (all of a signal
          holding less than ``min_hours``);
          ``n_still_windows`` the still windows it was given;
          ``n_still_windows_outside_band_in_fit`` the still windows in
          those hours that ``gravity_band_g`` left out (``None`` with the
          band switched off); ``error_before_g`` and ``error_after_g`` the
          mean distance from 1 *g* of the still windows it was given,
          before and after its correction, rounded to five decimals
          (``None`` when it was given no still window).
        - ``"temperature_term"`` (bool): a temperature was given.
        - ``"gravity_band_g"`` (list or ``None``), ``"max_gain_difference"``
          (float or ``None``), ``"apply_fit_above_target"`` (bool),
          ``"sd_criteria"`` (float) and ``"fs"`` (float): the settings the
          fit ran with; ``fs`` is the rate you gave, or the one worked out
          from ``time``.

    Raises
    ------
    ValueError
        If ``fs`` is given and is not above 0; if ``sphere_crit``,
        ``min_hours`` or ``tol`` is below 0; if ``sd_criteria`` is not above
        0; if ``max_iter`` is not a whole number of at least 1; if any of
        these is not finite; if ``gravity_band_g`` is neither ``None`` nor
        two numbers with 1 strictly between them and the lower at 0 or
        above; if ``max_gain_difference`` is neither ``None`` nor a number
        above 0 and below 1; if ``accel`` does not have one row of three
        values per value of ``time``, or ``temperature`` one value. Each is
        checked before any work is done.
    TypeError
        If a numeric setting is not a number, or ``apply`` or
        ``apply_fit_above_target`` is not ``True`` or ``False``.

    Warns
    -----
    UserWarning
        When the signal holds less than 12 hours, so no fit is attempted,
        and when the last fit is rejected: in both cases the signal is
        returned as given. And when the last fit is applied though it did
        not meet the target, with its error before and after; with ``apply``
        set to ``False`` the warning says the fit is kept and not applied.

    See Also
    --------
    - ``riseup.preprocessing.sensors.accelerometer.resample_to_uniform``:
      the step before, which makes the samples evenly spaced.
    - ``riseup.preprocessing.sensors.accelerometer.epoch_raw_signal``:
      measure movement from the calibrated signal.
    - ``riseup.preprocessing.sensors.accelerometer.detect_sleep``: find
      sleep in the calibrated signal.
    - ``riseup.preprocessing.extract_canonical_tables``: run the whole
      chain on one participant's files, including the steps that have no
      function of their own.

    Notes
    -----
    The default ``min_hours`` is the method's and the library's, and RISE
    UP's commands use it on every device. GGIR reads 168 hours by default
    (GGIR configuration parameters, version 3.4-0). It changed its default
    to 168 in its version 3.0-10 (GGIR NEWS, version 3.0-10), because more
    data gives a better model (GGIR issue #1101). RISE UP keeps 72, the
    value the method was published and evaluated with. An Empatica E4 is often worn for about two days at a
    time, so most of its sessions are fitted on all their hours.

    The fit, its target and its parameters ``sphere_crit``, ``min_hours``,
    ``sd_criteria``, ``max_iter`` and ``tol`` are scikit-digital-health's,
    with its defaults. ``gravity_band_g`` and ``max_gain_difference`` are
    RISE UP's additions, and ``apply_fit_above_target`` follows the method
    where the library's code departs from it. With ``gravity_band_g`` and
    ``max_gain_difference`` set to ``None`` and ``apply_fit_above_target``
    to ``False``, the outcome is the library's own on a signal of
    ``min_hours`` or more, and on one holding less than 12 hours. On a
    signal in between, the library's code attempts no fit, and RISE UP fits
    all of it, as the method and the library's documentation describe.

    References
    ----------
    van Hees VT, Fang Z, Langford J, Assah F, Mohammad A, da Silva IC,
    Trenell MI, White T, Wareham NJ, Brage S (2014). Autocalibration of
    accelerometer data for free-living physical activity assessment using
    local gravity and temperature: an evaluation on four continents.
    *J Appl Physiol* 117(7):738–744. doi:10.1152/japplphysiol.00421.2014.

    Migueles JH, Rowlands AV, Huber F, Sabia S, van Hees VT (2019). GGIR: a
    research community–driven open source R package for generating physical
    activity and sleep outcomes from multi-day raw accelerometer data.
    *J Meas Phys Behav* 2:188–196. doi:10.1123/jmpb.2018-0063.

    GGIR configuration parameters, version 3.4-0: the documentation of each
    argument of the R package GGIR and its default.
    https://wadpac.github.io/GGIR/articles/GGIRParameters.html

    GGIR NEWS, version 3.0-10: the change log of the R package GGIR, whose
    entry for that version changes the default of ``minloadcrit``, the hours
    the calibration reads first, to 168.
    https://github.com/wadpac/GGIR/blob/main/NEWS.md

    GGIR issue #1101, "Change default for parameter minloadcrit": the reasons
    given for that change.
    https://github.com/wadpac/GGIR/issues/1101

    The library that implements it: Adamowicz L, Christakis Y, Czech MD,
    Adamusiak T (2022). SciKit Digital Health: Python package for
    streamlined wearable inertial sensor data processing. *JMIR mHealth
    uHealth* 10(4):e36762. doi:10.2196/36762.

    Examples
    --------
    The examples read one recording of the ``sessions`` demo dataset: four
    invented people, each wearing an Empatica E4 for 41 hours. Make it
    first, in a terminal:

    ```bash
    python -m riseup.run.demo --data-root riseup-demo-sessions --kind sessions --participants 4
    ```

    An E4's ``acc.csv`` holds the start time in its first row (in seconds
    since 1970, UTC), the sampling rate in its second, and then one row per
    sample, in units of 1/64 *g*. The demo's people live in London in
    winter, where local time is UTC, so the times need no conversion:

    >>> import numpy as np
    >>> import pandas as pd
    >>> acc_file = "riseup-demo-sessions/sourcedata/sub-demo-001/ses-01/wearable/acc.csv"
    >>> start, hz = pd.read_csv(acc_file, header=None, nrows=2)[0]
    >>> accel = pd.read_csv(acc_file, header=None, skiprows=2).to_numpy() / 64
    >>> time = pd.date_range(
    ...     pd.Timestamp(start, unit="s"), periods=len(accel), freq=pd.Timedelta(1 / hz, unit="s")
    ... )
    >>> print(hz, "Hz for", len(accel) / hz / 3600, "hours")
    32.0 Hz for 41.0 hours

    The recording holds less than the default 72 hours, so the fit reads
    all 41 of them. The fit meets the target and is applied, it halves the
    error, and each axis is rescaled by less than half a percent:

    >>> from riseup.preprocessing.sensors.accelerometer import calibrate
    >>> result = calibrate(time, accel, fs=hz)
    >>> result["calibrated"], result["target_met"]
    (True, True)
    >>> np.round(result["scale"], 3)
    array([0.996, 0.996, 0.998])
    >>> report = result["fit_report"]
    >>> report["hours_used"], report["n_still_windows"]
    (41.0, 6632)
    >>> round(report["error_before_g"], 4), round(report["error_after_g"], 4)
    (0.003, 0.0015)

    Its first 10 hours alone are too short for a fit. No fit is attempted,
    the signal comes back as it was given, and a warning says why:

    >>> import warnings
    >>> first = accel[: int(10 * 3600 * hz)]
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     untouched = calibrate(time[: len(first)], first, fs=hz)
    >>> untouched["calibrated"], untouched["accel"] is first
    (False, True)
    >>> print(caught[0].message)
    Less than 12 hours of data (10.0 hours). No Calibration performed
    """
    check_settings(
        fs=fs, apply=apply, sphere_crit=sphere_crit, min_hours=min_hours,
        sd_criteria=sd_criteria, max_iter=max_iter, tol=tol, gravity_band_g=gravity_band_g,
        max_gain_difference=max_gain_difference, apply_fit_above_target=apply_fit_above_target,
    )
    check_one_per_sample(len(time), accel=accel, temperature=temperature)
    band = _checked_band(gravity_band_g)
    gain_bound = _checked_gain_difference(max_gain_difference)
    unix_time = timebase.to_unix_seconds(time)

    fitter = CalibrateAccelerometer(
        sphere_crit=sphere_crit,
        min_hours=min_hours,
        sd_criteria=sd_criteria,
        max_iter=max_iter,
        tol=tol,
    )
    outcome: dict[str, t.Any] = {
        "calibrated": False,
        "target_met": None,
        "accel": accel,
        "offset": None,
        "scale": None,
        "temperature_scale": None,
        "applied_fit": None,
        "rejected_fit": None,
        "rejected_reason": None,
        "temperature_term": temperature is not None,
        "gravity_band_g": None if band is None else list(band),
        "max_gain_difference": gain_bound,
        "apply_fit_above_target": bool(apply_fit_above_target),
        "sd_criteria": float(fitter.sd_crit),
        "fs": None,
        "fit_report": None,
    }

    # From here to the end of the loop, skdh's own `CalibrateAccelerometer.predict`, statement for
    # statement, but for four things: a signal holding less than `min_hours` and at least
    # MIN_FIT_HOURS is fitted on all of it, the windows outside the band are taken out of what the fit is
    # given, a fit skdh accepts with a gain outside the bound counts as one it did not accept, and the
    # warning for a last fit not accepted waits for the decision on it below.
    fs = 1 / np.mean(np.diff(unix_time)) if fs is None else fs
    outcome["fs"] = float(fs)
    n_window = window_samples(fs)
    n_first = int(fitter.min_hours * 3600 * fs)
    n_step = int(_SKDH_STEP_HOURS * 3600 * fs)
    n_samples = accel.shape[0]
    # Here the loop departs from skdh's code, which attempts nothing below `n_first`: below
    # MIN_FIT_HOURS nothing is attempted; from it up to `n_first`, the one fit reads every sample.
    if n_samples < int(MIN_FIT_HOURS * 3600 * fs):
        warnings.warn(
            f"Less than {MIN_FIT_HOURS} hours of data ({n_samples / (fs * 3600)} hours). "
            "No Calibration performed",
            UserWarning,
            stacklevel=2,
        )
        return outcome
    n_first = min(n_first, n_samples)

    statistics = _RollingStatistics(n_window)
    n_added = 0
    finished = False
    accepted = True
    while not finished:
        n_used = n_first + n_added * n_step
        statistics.acc_rsd = accel[:n_used]
        window_sd, window_mean = statistics.acc_rsd, statistics.acc_rm
        if temperature is not None:
            statistics.tmp_rm = temperature[:n_used]
            window_temperature = statistics.tmp_rm
        else:
            window_temperature = np.zeros(window_mean.shape[0])
        inside = within_gravity_band(window_mean, band)
        finished, offset, scale, temperature_scale, temperature_mean = (
            fitter._do_iterative_closest_point_fit(
                types.SimpleNamespace(
                    acc_rsd=window_sd[inside],
                    acc_rm=window_mean[inside],
                    tmp_rm=window_temperature[inside],
                )
            )
        )
        gain_refused = finished and not within_gain_bound(scale, gain_bound)
        finished = finished and not gain_refused
        if not finished and n_used >= n_samples:
            finished = True
            accepted = False
        n_added += 1

    still = still_windows(window_sd, window_mean, sd_criteria=fitter.sd_crit)
    given = still & inside
    centred = (window_temperature[given] - temperature_mean).reshape((-1, 1))
    # The band's count is None with the band switched off, as the whole-recording
    # counts are (axis_checks' `n_still_windows_below_gravity_band` and
    # `..._above_...`). The two errors are equal where no fit could be made: fewer
    # than two still windows, or an axis whose still readings do not reach both
    # sides of `sphere_crit`. The error test passes when the second is below 0.01
    # and below the first.
    outcome["fit_report"] = {
        "hours_used": float(min(n_used, n_samples) / (fs * 3600)),
        "n_still_windows": int(np.count_nonzero(given)),
        "n_still_windows_outside_band_in_fit": None if band is None else int(np.count_nonzero(still & ~inside)),
        "error_before_g": _fit_error(window_mean[given], 0.0, 1.0, 0.0),
        "error_after_g": _fit_error(window_mean[given], offset, scale, centred * temperature_scale),
    }

    if not accepted:
        hours = n_samples / (fs * 3600)
        reason = _last_fit_rejected(
            outcome["fit_report"], scale,
            fit_made=_reaches_both_sides(window_mean[given], fitter.sphere_crit),
            gain_bound=gain_bound, gain_refused=gain_refused, apply_fit_above_target=apply_fit_above_target,
        )
        if reason is not None:
            said = _rejected_words(reason, outcome["fit_report"], gain_bound=gain_bound,
                                   apply_fit_above_target=apply_fit_above_target)
            warnings.warn(
                f"Recalibration not done: no fit met the target with every gain within the bound on any stretch "
                f"up to the whole recording ({hours:.1f} hours), and the last fit, on all of it, {said}; the "
                "signal is left as recorded",
                UserWarning,
                stacklevel=2,
            )
            outcome.update(rejected_fit=_coefficients(offset, scale, temperature_scale), rejected_reason=reason)
            return outcome
        # Under apply=False nothing is applied: the fit is kept in the result, and the warning says so.
        done = ("Recalibration applied above the target", "is applied") if apply else (
            "Recalibration above the target reported, not applied (apply is False)", "is kept")
        warnings.warn(
            f"{done[0]}: no fit met the target with every gain within the bound on any stretch up to the whole "
            f"recording ({hours:.1f} hours), and the last fit, on all of it, {done[1]}, though "
            f"{_above_target_words(outcome['fit_report'])}",
            UserWarning,
            stacklevel=2,
        )
    outcome.update(offset=offset, scale=scale, temperature_scale=temperature_scale, target_met=accepted)
    if apply:
        # skdh's own expressions, so the corrected signal is the one it returns.
        if temperature is None:
            corrected = (accel + offset) * scale
        else:
            corrected = (accel + offset) * scale + (temperature - temperature_mean)[:, None] * temperature_scale
        outcome.update(
            calibrated=True,
            accel=corrected,
            applied_fit=_coefficients(offset, scale, temperature_scale),
        )
    return outcome
