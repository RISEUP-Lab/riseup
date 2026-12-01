"""skdh-wrapped van Hees autocalibration. Raw accelerometer signal only.

Wraps ``skdh``'s autocalibration behind this package's own module interface
rather than calling it directly from feature code, so it stays a swappable
backend. Does not apply to ``datasets/`` -- there is
no raw tri-axial signal to calibrate.

Thin wrapper around ``skdh.preprocessing.CalibrateAccelerometer`` -- same
parameter names/defaults, mirroring the published, validated algorithm's
own defaults rather than inventing new ones. Three adaptations beyond a
literal passthrough:

- ``skdh`` requires ``time`` as unix seconds; this package's raw-signal
  table (the dataset adapter's output) is naive-local. Converted internally via ``datetime64[ns].astype("int64") / 1e9``,
  exact and lossless since naive timestamps are already stored as
  nanoseconds-since-epoch (no true UTC offset needed for this -- only
  self-consistent relative spacing matters to the calibration algorithm).
- **Three outcomes, told apart.** With less than ``min_hours`` of
  data skdh returns an empty dict and attempts nothing. Otherwise it fits,
  and either accepts the fit and applies it, or **rejects** it (the
  calibration error did not fall below 0.01 *g*, or never improved, once all
  the data was used) and returns the input acceleration unchanged *beside the
  rejected coefficients*, with nothing but a ``UserWarning`` ("Recalibration
  not done ...") to say so. The rejection is detected by skdh's own result:
  the acceleration it returns **is the input array** (skdh rebinds ``accel``
  only when it applies a fit, ``CalibrateAccelerometer.predict``). So
  ``calibrated`` means **a fit was applied**, and a rejected fit's
  coefficients are kept as ``rejected_fit``, never reported as the correction.
- **An applied fit's coefficients are recorded too** (``applied_fit``).
  skdh's acceptance test bounds the fit's error on the still periods, not its
  coefficients, so it can accept a degenerate fit that shrinks every axis to
  a small fraction of its size. The fit is applied as skdh
  accepts it; recording its coefficients is what lets a reader see one.
- **Whether the temperature term runs is the caller's**, by passing
  ``temperature`` or not. van Hees et al. (2014) model the drift of the
  *sensor's own* temperature (a GENEActiv's or Axivity's on-board channel);
  a skin thermometer (the Empatica E4's and EmbracePlus's) measures something
  else, so their pathways declare ``temperature_kind="skin"`` and the
  pipeline calibrates them without it (:func:`temperature_for_calibration`).
"""

import numpy as np
from skdh.preprocessing import CalibrateAccelerometer

from riseup.preprocessing import timebase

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


def _coefficients(results: dict) -> dict:
    """skdh's fitted coefficients as plain lists, for a JSON record."""
    return {
        "offset": np.asarray(results["offset"], dtype=float).ravel().tolist(),
        "scale": np.asarray(results["scale"], dtype=float).ravel().tolist(),
        "temperature_scale": np.asarray(results["temperature scale"], dtype=float).ravel().tolist(),
    }


def calibrate(
    time,
    accel: np.ndarray,
    *,
    temperature: np.ndarray | None = None,
    fs: float | None = None,
    apply: bool = True,
    sphere_crit: float = 0.3,
    min_hours: float = 72,
    sd_criteria: float = 0.013,
    max_iter: int = 1000,
    tol: float = 1e-10,
) -> dict:
    """Run van Hees autocalibration on one continuous accelerometer stream.

    Parameters
    ----------
    time : array-like of datetime64
        Naive local timestamps, one per sample (the dataset adapter's
        convention).
    accel : numpy.ndarray
        ``(N, 3)`` array of accelerations in units of ``g``.
    temperature : numpy.ndarray, optional
        ``(N,)`` array of the sensor's own temperature in degC, enabling the
        temperature term; ``None`` fits offset and scale only (see
        :func:`temperature_for_calibration`).
    fs : float, optional
        Sampling frequency in Hz. If not provided, computed from ``time``.
    apply : bool, optional
        Apply an accepted fit to ``accel``. Default True. With ``False`` an
        accepted fit is reported (``offset``, ``scale``,
        ``temperature_scale``) but ``calibrated`` is ``False``: nothing was
        applied.
    sphere_crit, min_hours, sd_criteria, max_iter, tol
        Passed through to ``skdh.preprocessing.CalibrateAccelerometer`` --
        see its docstring. Defaults match skdh's own. skdh rounds
        ``min_hours`` **up** to a multiple of 12 (12 the least), so 24 means
        24 and 30 means 36.

    Returns
    -------
    dict
        ``calibrated`` (bool): a fit was applied to the returned ``accel``.
        ``accel``: calibrated when ``calibrated``, else the input unchanged.
        ``offset``, ``scale``, ``temperature_scale``: the accepted fit's
        coefficients, ``None`` when skdh accepted none. ``applied_fit``:
        ``None``, or the coefficients of the fit applied to the returned
        ``accel`` (``offset``, ``scale``, ``temperature_scale`` as lists), set
        exactly when ``calibrated`` is. ``rejected_fit``:
        ``None``, or the coefficients of a fit skdh attempted and rejected
        (``offset``, ``scale``, ``temperature_scale`` as lists), which were not
        applied. ``temperature_term`` (bool): the fit was given a temperature
        channel. With less than ``min_hours`` of data no fit is attempted:
        ``calibrated`` is ``False`` and every coefficient ``None``.
    """
    unix_time = timebase.to_unix_seconds(time)

    # Always apply inside skdh: whether it applied is how a rejected fit is
    # told from an accepted one (module docstring). The caller's `apply` is
    # honoured below.
    results = CalibrateAccelerometer(
        sphere_crit=sphere_crit,
        min_hours=min_hours,
        sd_criteria=sd_criteria,
        max_iter=max_iter,
        tol=tol,
    ).predict(
        time=unix_time,
        accel=accel,
        fs=fs,
        apply=True,
        temperature=temperature,
    )

    outcome = {
        "calibrated": False,
        "accel": accel,
        "offset": None,
        "scale": None,
        "temperature_scale": None,
        "applied_fit": None,
        "rejected_fit": None,
        "temperature_term": temperature is not None,
    }
    if not results:
        return outcome
    if results["accel"] is accel:
        outcome["rejected_fit"] = _coefficients(results)
        return outcome
    outcome.update(
        offset=results["offset"],
        scale=results["scale"],
        temperature_scale=results["temperature scale"],
    )
    if apply:
        outcome.update(calibrated=True, accel=results["accel"], applied_fit=_coefficients(results))
    return outcome
