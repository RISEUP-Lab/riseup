"""ENMO, MAD. Raw accelerometer signal only.

Thin wrapper around ``skdh.activity.metrics.metric_enmo``/``metric_mad``.
Computed from the raw tri-axial signal *within one epoch's samples*, called
by ``epoching.py`` while it bins the raw-signal table -- not a post-hoc pass
over the already-built epoch-level table. Does not apply to the commercial
path, which has no raw tri-axial signal to compute these from.

- **ENMO** (Euclidean Norm Minus One), van Hees et al. 2013: per-sample
  vector magnitude minus 1 g, truncated at zero, averaged over the epoch.
- **MAD** (Mean Amplitude Deviation), Vaha-Ypya et al. 2015: mean absolute
  deviation of the per-sample vector magnitude from its own within-epoch
  mean.

``metric_enmo``/``metric_mad`` are windowed functions (``moving_mean`` over
non-overlapping ``wlen``-sample windows); called here with ``wlen`` set to
the exact number of samples in the epoch being computed, so a single call
reduces the whole epoch to one value -- confirmed against
``skdh.utility.math.moving_mean`` directly: with ``w_len == skip == len(x)``,
it returns the mean of the entire array, matching this module's previous
hand-rolled formulas element-for-element. This also means a partial epoch
(fewer samples than a full ``epoch_length_s`` window, e.g. at the very start
or end of a recording) is handled the same way as before -- no artificial
requirement of a full window, which the raw ``metric_enmo``/``metric_mad``
functions would otherwise impose via a single caller-wide ``wlen``.

Both are computed unconditionally over whatever samples an epoch contains,
regardless of ``wear_flag`` -- consistent with how these metrics are
computed in the wider actigraphy literature (e.g. GGIR): the metric value
and the wear/non-wear judgment are reported separately, and it is the
downstream consumer's choice whether to filter out non-worn epochs, not
this module's.

Both are computed inside ``epoching.py``'s raw-signal binning, the natural
place for them, rather than in a separate later pass.
"""

import numpy as np
from skdh.activity.metrics import metric_enmo, metric_mad


def enmo(accel: np.ndarray) -> float:
    """ENMO (Euclidean Norm Minus One) over one epoch's raw samples.

    Wraps ``skdh.activity.metrics.metric_enmo`` -- van Hees et al. 2013:
    per-sample ``max(0, ||accel|| - 1)``, averaged over the epoch.

    Parameters
    ----------
    accel : numpy.ndarray
        ``(N, 3)`` array of calibrated accelerations in units of ``g``, all
        samples belonging to one epoch.

    Returns
    -------
    float
        ENMO for the epoch, in ``g``.
    """
    accel = np.asarray(accel, dtype=float)
    return float(metric_enmo(accel, wlen=len(accel))[0])


def mad(accel: np.ndarray) -> float:
    """MAD (Mean Amplitude Deviation) over one epoch's raw samples.

    Wraps ``skdh.activity.metrics.metric_mad`` -- Vaha-Ypya et al. 2015:
    mean absolute deviation of the per-sample vector magnitude from its own
    within-epoch mean.

    Parameters
    ----------
    accel : numpy.ndarray
        ``(N, 3)`` array of calibrated accelerations in units of ``g``, all
        samples belonging to one epoch.

    Returns
    -------
    float
        MAD for the epoch, in ``g``.
    """
    accel = np.asarray(accel, dtype=float)
    return float(metric_mad(accel, wlen=len(accel))[0])
