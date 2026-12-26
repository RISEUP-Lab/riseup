"""Clipped, stuck and flat axes: measures of one recording, reported and nothing else.

An accelerometer axis can fail in ways the signal itself shows: it reads at the
end of its range (clipping), it holds one value for hours (stuck), or it stops
changing while the device plainly moves (flat). No published standard says
what to do about one: the field's tools each count one of these, by their own
rule and with their own threshold. So :func:`axis_report` counts each by its
source's rule and **decides nothing**: no row is dropped or changed,
``wear_flag`` keeps its meaning, and the counts go to the participant's quality record
for the reader to judge. The one verdict, :func:`exceeds_clipped_limit`, is on
the record's share of clipped samples, and removes nothing either.
:func:`clipped_sessions` is how a quality record is read for it.

The measures, each over the whole recording, on the signal the calibration is
given (re-gridded, not yet corrected, so they describe the recording and not
what a fit did to it):

- **Clipping, GGIR's rule** (``detect_nonwear_clipping`` scores a window, and
  ``g.weardec`` holds the score to 30 %): a 15-minute window
  is clipping when more than 30 % of one axis's samples lie beyond the device's
  range less 0.5 *g*, or any sample lies beyond one and a half times that. GGIR
  applies it after its calibration and treats the window as non-wear; here it
  is counted only.
- **A stuck axis, the UK Biobank pipeline's rule** (in its code,
  ``AccStats.countStuckVals``): a 10-second window in which an axis does not change at
  all (its standard deviation is 0) and its mean is beyond 1.5 *g*. That
  pipeline counts such a window as a data error and keeps it out of its
  calibration.
- **Still windows outside the gravity band**: the 10-second windows the
  calibration calls still (``calibration.still_windows``) whose vector
  magnitude is outside the band the calibration keeps
  (``calibration.GRAVITY_BAND_G``), counted below it and above it. A still
  sensor reads about 1 *g*, so these are the windows the band keeps out of a fit
  wherever they fall in the fitted stretch. **Above**: an axis held at the end
  of the range. **Below**: an axis held near 0 *g*, which no rule about the
  range's ends can see.
- **An axis flat while another moves**: a 10-second window in which one axis
  does not change at all while another's standard deviation is at or above the
  calibration's stillness criterion. This one is RISE UP's own; it is reported
  as a share with no threshold. How often a healthy recording shows it depends
  on the device: on a coarse sensor (an Empatica E4's step is 15.6 m*g*) an
  axis that changes little can hold one count through a whole window while
  the other axes move.

"An axis that does not change at all" is tested as its largest reading equal
to its smallest, which is the same statement as a standard deviation of 0 and
does not depend on how a mean rounds.
"""

from __future__ import annotations

import typing as t

import numpy as np
from skdh.utility import moving_sd

from riseup.preprocessing import rawsignal
from riseup.preprocessing.sensors.accelerometer import calibration

#: The share of a recording's samples with an axis at an end of the device's
#: range above which RISE UP names the recording: the share above which
#: Walmsley et al. (2022, *Br J Sports Med* 56:1008–1017,
#: doi:10.1136/bjsports-2021-104050) excluded a UK Biobank participant (more
#: than 1 % of readings clipped before or after calibration), implemented in
#: ``OxWearables/rap_wearables``; RISE UP counts before calibration, at the
#: device's own rails. The UK Biobank accelerometer study itself (Doherty et
#: al. 2017) flags clipped values and leaves no recording out for them. It
#: decides nothing here: :func:`exceeds_clipped_limit` says whether a
#: recording is over it.
CLIPPED_SHARE_LIMIT: float = 0.01

#: GGIR's clipping rule: the window in seconds, how far inside the device's
#: range a reading counts as near its end (in *g*), the share of one axis's
#: samples there that makes the window clipping, and the factor on that
#: threshold beyond which a single sample does.
GGIR_CLIPPING_WINDOW_S: int = 900
GGIR_CLIPPING_MARGIN_G: float = 0.5
GGIR_CLIPPING_SHARE: float = 0.3
GGIR_CLIPPING_HARD_FACTOR: float = 1.5

#: The UK Biobank pipeline's stuck-axis rule: an unchanging axis counts as
#: stuck when its mean is beyond this many *g*.
UKB_STUCK_MEAN_G: float = 1.5

#: The keys :func:`axis_report` returns, in order.
AXIS_REPORT_KEYS: tuple[str, ...] = (
    "frac_windows_clipping",
    "frac_windows_axis_stuck",
    "frac_windows_axis_flat_while_moving",
    "n_still_windows",
    "n_still_windows_below_gravity_band",
    "n_still_windows_above_gravity_band",
)

#: 15-minute windows read at a time when counting clipping, so the comparison's
#: temporaries stay a few megabytes whatever the recording's length.
_CLIPPING_CHUNK_WINDOWS: int = 8

#: 10-second windows read at a time when testing for an unchanging axis, for
#: the same reason.
_UNCHANGING_CHUNK_WINDOWS: int = 512


def _frac_windows_clipping(accel: np.ndarray, fs: float, accel_range_g: float) -> float | None:
    """The share of whole 15-minute windows GGIR's rule calls clipping; ``None`` with no whole window."""
    n_window = int(round(GGIR_CLIPPING_WINDOW_S * fs))
    n_windows = len(accel) // n_window if n_window else 0
    if not n_windows:
        return None
    near = float(accel_range_g) - GGIR_CLIPPING_MARGIN_G
    hard = GGIR_CLIPPING_HARD_FACTOR * near
    n_clipping = 0
    for start in range(0, n_windows, _CLIPPING_CHUNK_WINDOWS):
        # Sliced before it is reshaped: reshaping a column-ordered array (a table's
        # ``to_numpy()``) copies it, and a chunk's copy is a few megabytes.
        stop = min(start + _CLIPPING_CHUNK_WINDOWS, n_windows)
        size = np.abs(accel[start * n_window : stop * n_window].reshape(stop - start, n_window, 3))
        share_near = (size > near).mean(axis=1).max(axis=1)
        any_hard = (size > hard).any(axis=(1, 2))
        n_clipping += int(np.count_nonzero((share_near > GGIR_CLIPPING_SHARE) | any_hard))
    return n_clipping / n_windows


def axis_report(
    accel: np.ndarray,
    *,
    fs: float,
    accel_range_g: float | None,
    sd_criteria: float,
    gravity_band_g: tuple[float, float] | None,
) -> dict[str, float | int | None]:
    """Count one recording's clipped, stuck and flat windows. **Measures only.**

    Parameters
    ----------
    accel : numpy.ndarray
        ``(N, 3)`` accelerations in *g* on a uniform sample axis: the signal
        the calibration is given.
    fs : float
        Its sampling rate in Hz.
    accel_range_g : float or None
        The device's per-axis range in *g*, as its adapter declares it
        (``metadata["accel_range_g"]``); ``None`` where it declares none, and
        the clipping share is then ``None``: not checked, never checked
        against a guessed range.
    sd_criteria : float
        The calibration's stillness criterion in *g* (``calibrate``'s
        ``sd_criteria``): what "still" and "moves" mean here.
    gravity_band_g : tuple of float, or None
        The band the calibration keeps (``calibrate``'s ``gravity_band_g``);
        ``None`` where it is switched off, and the two counts of still windows
        outside it are then ``None``.

    Returns
    -------
    dict
        :data:`AXIS_REPORT_KEYS`. The three ``frac_`` keys are shares of the
        recording's whole windows (15-minute ones for clipping, 10-second ones
        for the other two), ``None`` for a recording shorter than one window.
        ``n_still_windows`` is the count of still 10-second windows, and
        ``n_still_windows_below_gravity_band`` and
        ``n_still_windows_above_gravity_band`` how many of them have a vector
        magnitude below and above the band: counts, so that a participant's
        sessions add up and a share is one over the other.
    """
    report: dict[str, float | int | None] = dict.fromkeys(AXIS_REPORT_KEYS)
    if accel_range_g is not None:
        report["frac_windows_clipping"] = _frac_windows_clipping(accel, fs, accel_range_g)

    n_window = calibration.window_samples(fs)
    n_windows = len(accel) // n_window if n_window else 0
    if not n_windows:
        return report
    # skdh's own rolling statistics, the ones its calibration reads: whole windows only.
    window_sd, window_mean = moving_sd(accel, n_window, n_window, axis=0, return_previous=True)
    unchanging = np.empty((n_windows, 3), dtype=bool)
    for start in range(0, n_windows, _UNCHANGING_CHUNK_WINDOWS):
        stop = min(start + _UNCHANGING_CHUNK_WINDOWS, n_windows)
        chunk = accel[start * n_window : stop * n_window].reshape(stop - start, n_window, 3)
        unchanging[start:stop] = chunk.max(axis=1) == chunk.min(axis=1)

    stuck = (unchanging & (np.abs(window_mean) > UKB_STUCK_MEAN_G)).any(axis=1)
    moving = window_sd >= sd_criteria
    flat_while_moving = np.zeros(n_windows, dtype=bool)
    for axis in range(3):
        others = [other for other in range(3) if other != axis]
        flat_while_moving |= unchanging[:, axis] & moving[:, others].any(axis=1)
    still = calibration.still_windows(window_sd, window_mean, sd_criteria=sd_criteria)

    report["frac_windows_axis_stuck"] = float(stuck.mean())
    report["frac_windows_axis_flat_while_moving"] = float(flat_while_moving.mean())
    report["n_still_windows"] = int(np.count_nonzero(still))
    if gravity_band_g is not None:
        outside = still & ~calibration.within_gravity_band(window_mean, gravity_band_g)
        # 1 g lies strictly inside every band, so it tells the two sides apart.
        over = np.linalg.norm(window_mean, axis=1) > 1
        report["n_still_windows_below_gravity_band"] = int(np.count_nonzero(outside & ~over))
        report["n_still_windows_above_gravity_band"] = int(np.count_nonzero(outside & over))
    return report


def exceeds_clipped_limit(clipped_share: float | None) -> bool | None:
    """Whether a recording's clipped share is over :data:`CLIPPED_SHARE_LIMIT`.

    The share is the quality record's ``frac_accel_axis_saturated``. The verdict is
    computed where it is read and stored nowhere, and nothing is removed on it:
    leaving a recording out is the study's choice.

    Parameters
    ----------
    clipped_share : float or None
        Share of samples with an axis at one of the device's own rails, 0 to 1.

    Returns
    -------
    bool or None
        ``None`` where the share is missing (the adapter declares no rails):
        not checked, never guessed.
    """
    if clipped_share is None or np.isnan(clipped_share):
        return None
    return bool(clipped_share > CLIPPED_SHARE_LIMIT)


class ClippedSession(t.NamedTuple):
    """One session of a quality record, held to the clipped limit.

    Attributes
    ----------
    session_id : str or None
        As the record holds it.
    share : float or None
        The share of its samples with an axis at one of the device's own rails.
    over : bool or None
        :func:`exceeds_clipped_limit` of that share: ``None``, with the
        share, where it was not counted at the device's own rails.
    """

    session_id: str | None
    share: float | None
    over: bool | None


def clipped_share(qc: t.Mapping[str, t.Any]) -> float | None:
    """The clipped share a quality record's checks hold, or ``None`` where it is no share to judge or show.

    The share counts only beside the rails it was counted at (``accel_rails_g``):
    an older record holds one counted against a symmetric range, which misses the
    upper rail of a device whose rails are not symmetric.

    Parameters
    ----------
    qc : mapping
        The record's ``raw_signal_qc``, or one session's ``qc``.
    """
    return qc.get("frac_accel_axis_saturated") if qc.get(rawsignal.ACCEL_RAILS_KEY) else None


def clipped_sessions(record: t.Mapping[str, t.Any]) -> list[ClippedSession]:
    """Which of a quality record's sessions are over the clipped limit. **Pure.**

    Read session by session: the record's own share (``raw_signal_qc``) is a mean
    over the sessions, and a study leaves out a session, not a person. Each share
    is :func:`clipped_share`'s.

    Parameters
    ----------
    record : mapping
        A parsed quality record.

    Returns
    -------
    list of ClippedSession
        In the record's order; empty for a record with no sessions (a vendor's).
    """
    checked = []
    for session in record.get("sessions") or []:
        # A record's content is not a contract: an entry of another shape holds no share to check.
        entry = session if isinstance(session, dict) else {}
        share = clipped_share(entry.get("qc") or {})
        checked.append(ClippedSession(entry.get("session_id"), share, exceeds_clipped_limit(share)))
    return checked
