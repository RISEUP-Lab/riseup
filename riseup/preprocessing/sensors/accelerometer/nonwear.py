"""skdh-wrapped SD/range non-wear detection, swappable backend. Raw accelerometer signal only.

Wraps ``skdh`` behind this package's own module interface. Produces the ``wear_flag`` column in the canonical
epoch-level schema for the research-grade/raw-signal path, where it is a
**physical** claim: an algorithm decided the device was on a body.

The vendor path has no signal for a non-wear algorithm to operate on, so its ``wear_flag`` is a **data-quality** claim
instead -- a coverage threshold on ``n_valid_minutes``, implemented once in
``tables/epochs.wear_from_coverage()``. **There is exactly one place each
rule is written, and neither path may grow a private copy of the other's.**

:func:`detect_wear`'s backend is selectable via ``method``:

- ``"accel_threshold"`` (default): ``skdh.preprocessing.AccelThresholdWearDetection``
  with skdh's defaults -- an axis is still when its SD is below 13 mg **and**
  its range below 67 mg, and a 60-minute window with two still axes is
  non-wear. Windows step every 15 minutes and each decides the block it
  starts at, so an off period's last 45 minutes read as worn; short wear runs
  between long non-wear are then reclassified as non-wear. It reads movement
  alone and is device-agnostic. It is skdh's version of the van Hees rule,
  not GGIR's current default (150 mg range, every block a still window covers
  flagged), and skdh is followed. The values
  are pinned by ``tests/preprocessing/sensors/accelerometer/test_library_pins.py``.
- ``"detach"``: ``skdh.preprocessing.DETACH`` -- SD plus absolute temperature
  (Vert et al. 2022), deciding at ~1 s. A deliberate opt-in.

**The default is not DETACH, and the backend is never chosen from whether a
temperature channel exists.** DETACH's thresholds (26/30 degC) were set on a
GENEActiv's skin-adjacent sensor. Whether they suit another device's
temperature depends on what it measures and how it is converted (an Axivity
AX6 reports its own device temperature, by Axivity's conversion of the raw
reading: ``readers.axivity_temperature_c``) and on how the device is worn. A
temperature *channel* says nothing about whether the *thresholds* suit the
device, so the caller chooses the backend per cohort and nothing infers it.
The E4's skin thermopile is the case DETACH was built for, and whether a
cohort should use it is that study's decision.

``skdh.preprocessing.FillGaps`` is chained after wear detection here because
gap-filled samples must be marked ``wear_flag=False`` (they are synthetic) and
that needs the wear mask as an input to the fill. skdh 0.17.15 prescribes no
order between the two.

Two adaptations beyond a literal passthrough:

- Both backends' ``predict()`` return ``wear`` as a ``(K, 2)`` array of
  wear-bout ``[start, stop]`` sample indices, not a boolean mask --
  :func:`detect_wear` converts this to a full-length boolean array (treating
  ``stop`` as inclusive, matching ``DETACH``'s documented convention; at the
  minute-scale windows either backend uses, an off-by-one at a bout edge is
  immaterial to any epoch resolution this package supports).
- ``FillGaps`` has no dedicated "wear" parameter, but treats any extra
  keyword array as an alignable data stream to gap-fill *if* a fill value
  for it is present in ``fill_values`` -- so :func:`fill_gaps` passes the
  boolean wear mask through this generic mechanism with
  ``fill_values={"wear": False,...}``, giving one output array that is
  already False at both real non-wear bouts and synthetic gap-fill
  samples, with no separate re-alignment step needed.
"""

import numpy as np
from skdh.preprocessing import DETACH, AccelThresholdWearDetection, FillGaps

from riseup.preprocessing import timebase

_WEAR_METHODS = ("accel_threshold", "detach")


def detect_wear(
    time,
    accel: np.ndarray,
    temperature: np.ndarray | None = None,
    *,
    fs: float | None = None,
    method: str = "accel_threshold",
    wear_kwargs: dict | None = None,
) -> np.ndarray:
    """Detect non-wear via a swappable skdh backend.

    Parameters
    ----------
    time : array-like of datetime64
        Naive local timestamps, one per sample (the dataset adapter's
        convention).
    accel : numpy.ndarray
        ``(N, 3)`` array of accelerations in units of ``g``.
    temperature : numpy.ndarray, optional
        ``(N,)`` array of temperature in degC. Required only for
        ``method="detach"`` -- ``"accel_threshold"`` doesn't use it at all.
    fs : float, optional
        Sampling frequency in Hz. If not provided, computed from ``time``.
    method : {"accel_threshold", "detach"}, optional
        Which skdh algorithm to wrap -- see this module's docstring.
        Default ``"accel_threshold"``.
    wear_kwargs : dict, optional
        Passed through verbatim to the chosen backend
        (``skdh.preprocessing.AccelThresholdWearDetection`` or
        ``skdh.preprocessing.DETACH``) -- see their docstrings for parameter
        names/defaults, which are used unmodified here.

    Returns
    -------
    numpy.ndarray
        ``(N,)`` boolean array, True where worn, aligned to ``time``.
    """
    if method not in _WEAR_METHODS:
        raise ValueError(f"method must be one of {_WEAR_METHODS}, got {method!r}")

    unix_time = timebase.to_unix_seconds(time)
    wear_kwargs = wear_kwargs or {}

    if method == "accel_threshold":
        results = AccelThresholdWearDetection(**wear_kwargs).predict(
            time=unix_time, accel=accel, fs=fs
        )
    else:
        if temperature is None:
            raise ValueError("temperature is required for method='detach'")
        results = DETACH(**wear_kwargs).predict(
            time=unix_time, accel=accel, temperature=temperature, fs=fs
        )

    wear_bouts = np.asarray(results["wear"])
    wear = np.zeros(len(unix_time), dtype=bool)
    for start, stop in wear_bouts:
        wear[start : stop + 1] = True
    return wear


def bool_mask_to_bouts(wear: np.ndarray) -> np.ndarray:
    """Convert a full-length boolean wear mask back to bout-index pairs.

    Inverse of :func:`detect_wear`'s own expansion (``wear[start:stop+1] =
    True``) -- some skdh processes (e.g. ``skdh.sleep.sleep.Sleep``) want
    wear expressed as ``(P, 2)`` stop-inclusive bout-index pairs rather than
    a full-length boolean array.

    Parameters
    ----------
    wear : numpy.ndarray
        ``(N,)`` boolean array, e.g. :func:`process`'s ``wear_flag`` output.

    Returns
    -------
    numpy.ndarray
        ``(P, 2)`` array of ``[start, stop]`` sample indices (stop
        inclusive) for each contiguous ``True`` run. Empty (``(0, 2)``) if
        ``wear`` has no ``True`` samples.
    """
    wear = np.asarray(wear, dtype=bool)
    if wear.size == 0 or not wear.any():
        return np.empty((0, 2), dtype=int)

    changes = np.diff(wear.astype(int))
    starts = np.where(changes == 1)[0] + 1
    stops = np.where(changes == -1)[0]
    if wear[0]:
        starts = np.r_[0, starts]
    if wear[-1]:
        stops = np.r_[stops, wear.size - 1]
    return np.column_stack([starts, stops]).astype(int)


#: Values written at gap-filled samples, merged under any caller override.
#:
#: ``accel``/``temperature`` are ``skdh``'s own defaults; ``wear: False``
#: reflects that filled samples are synthetic, not recorded.
#:
#: **The temperature entry is load-bearing beyond gap-filling.** ``0.0`` degC
#: lies outside ``sensors_extraction.DEFAULT_TEMPERATURE_RANGE_C``, so
#: ``epoching.epoch_raw_signal`` -- which averages only in-bound samples into
#: ``temp_avg`` -- excludes every synthetic sample without having to be told
#: which ones they are. Changing this to a plausible value would silently start
#: averaging manufactured temperature into a canonical column. A test in
#: ``tests/preprocessing/sensors/accelerometer/test_epoching.py`` pins the two
#: together.
DEFAULT_FILL_VALUES: dict = {"accel": [0.0, 0.0, 1.0], "temperature": 0.0, "wear": False}


def fill_gaps(
    time,
    accel: np.ndarray,
    temperature: np.ndarray | None,
    wear: np.ndarray,
    *,
    fs: float | None = None,
    fill_values: dict | None = None,
) -> dict:
    """Fill sampling gaps via ``skdh.preprocessing.FillGaps``.

    Parameters
    ----------
    time : array-like of datetime64
        Naive local timestamps, one per sample.
    accel : numpy.ndarray
        ``(N, 3)`` array of accelerations in units of ``g``.
    temperature : numpy.ndarray or None
        ``(N,)`` array of temperature in degC, or ``None`` for a device that
        records none (ActiGraph ``.gt3x``). ``skdh``'s ``FillGaps`` selects
        the streams it fills by type -- an absent stream is simply not one of
        them -- so a temperature-free recording gap-fills exactly as a
        temperature-bearing one does, minus that column.
    wear : numpy.ndarray
        ``(N,)`` boolean wear mask, e.g. from :func:`detect_wear`.
    fs : float, optional
        Sampling frequency in Hz. If not provided, computed from ``time``.
    fill_values : dict, optional
        Overrides for the fill values used at gap-filled samples. Merged
        over :data:`DEFAULT_FILL_VALUES` -- see that constant, whose
        ``temperature`` entry is what keeps synthetic samples out of the
        canonical ``temp_avg`` column.

    Returns
    -------
    dict
        ``time``, ``accel``, ``temperature``, ``wear_flag`` -- gap-filled
        and re-aligned to a continuous, evenly-sampled time series. May be
        longer than the inputs if gaps were found. ``temperature`` is
        ``None`` when none was supplied, so the key is always present and
        its absence is never mistaken for a run that lost the channel.
    """
    unix_time = timebase.to_unix_seconds(time)

    merged_fill_values = dict(DEFAULT_FILL_VALUES)
    if fill_values:
        merged_fill_values.update(fill_values)

    # FillGaps computes fs internally via `kwargs.get("fs", <fallback>)`,
    # which only applies the fallback when the "fs" key is absent -- an
    # explicit fs=None would be returned as-is and crash downstream. Only
    # pass fs through when the caller actually provided one.
    predict_kwargs = {"time": unix_time, "accel": accel, "wear": wear}
    # Only pass a stream that exists: FillGaps picks its aligned streams with
    # `isinstance(kwargs.get(i), ndarray)`, so an explicit `temperature=None`
    # is silently not filled -- and then not returned either.
    if temperature is not None:
        predict_kwargs["temperature"] = temperature
    if fs is not None:
        predict_kwargs["fs"] = fs

    results = FillGaps(fill_values=merged_fill_values).predict(**predict_kwargs)

    return {
        "time": (results["time"] * 1e9).astype("datetime64[ns]"),
        "accel": results["accel"],
        "temperature": results.get("temperature"),
        "wear_flag": results["wear"],
    }


def process(
    time,
    accel: np.ndarray,
    temperature: np.ndarray | None = None,
    *,
    fs: float | None = None,
    method: str = "accel_threshold",
    wear_kwargs: dict | None = None,
    fill_values: dict | None = None,
) -> dict:
    """Detect non-wear, then gap-fill -- the entry point ``epoching.py`` uses.

    Chains :func:`detect_wear` into :func:`fill_gaps`. ``temperature`` is
    optional in both, so a device that records none runs the whole chain
    unchanged: ``"accel_threshold"`` never reads it, and ``FillGaps`` fills
    whichever streams it is given.

    Checked against the installed ``skdh`` 0.17.15: ``FillGaps`` selects its
    aligned streams by type and fills ``accel``/``wear`` alone, so a missing
    temperature needs no special case here.

    Parameters
    ----------
    time : array-like of datetime64
        Naive local timestamps, one per sample.
    accel : numpy.ndarray
        ``(N, 3)`` array of accelerations in units of ``g``.
    temperature : numpy.ndarray, optional
        ``(N,)`` array of temperature in degC, or ``None`` for a device that
        records none. Required only for ``method="detach"``.
    fs : float, optional
        Sampling frequency in Hz. If not provided, computed from ``time``.
    method : {"accel_threshold", "detach"}, optional
        Passed through to :func:`detect_wear` -- see its docstring and this
        module's docstring. Default ``"accel_threshold"``.
    wear_kwargs : dict, optional
        Passed through to :func:`detect_wear`'s chosen backend.
    fill_values : dict, optional
        Overrides for :func:`fill_gaps`'s fill values.

    Returns
    -------
    dict
        ``time``, ``accel``, ``temperature``, ``wear_flag`` -- see
        :func:`fill_gaps` -- plus ``wear_fraction_recorded``: the worn share of
        the samples the device **recorded**, measured before the gap-fill.
        ``wear_flag.mean()`` over the returned array is the other denominator
        -- every synthetic sample counts as unworn -- so a recording with a
        long timing gap reports a lower figure there, and which of the two a
        QC record shows has to be said.
    """
    wear = detect_wear(
        time, accel, temperature, fs=fs, method=method, wear_kwargs=wear_kwargs
    )
    filled = fill_gaps(time, accel, temperature, wear, fs=fs, fill_values=fill_values)
    filled["wear_fraction_recorded"] = float(np.mean(wear)) if len(wear) else float("nan")
    return filled
