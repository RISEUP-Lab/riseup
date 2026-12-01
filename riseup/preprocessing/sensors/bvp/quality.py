"""Per-sample pulse-wave quality, via NeuroKit's template-matching index.

Each pulse wave is correlated against the average pulse shape of the recording
it sits in; the index is that (Pearson) correlation, 1 for a wave identical to
the template and 0 for one uncorrelated with it, held over the wave's samples
up to the next detected peak. A correlation can be negative: rarely, but it
happens (a fraction of a per cent of a session's samples).
Loosely after Orphanidou et al. (2015). Because the score is held forward, a
stretch with no pulse wave inherits the last wave's; ``epoching.epoch_bvp``
reports no quality for an epoch holding no detected peak.

Two properties a caller must know
---------------------------------

**It is relative, and the reference is the session's own average.** Two
recordings each scoring 0.8 are not equally good in any absolute sense -- they
are each equally typical *of themselves*. So ``epochs.bvp_quality_mean`` ranks
epochs within a recording and does **not** compare across recordings, devices or
cohorts. That is enough for its intended job, which is filtering ``hr_avg``, and
not enough to be a feature. The docs say so and so does ``schema.py``.

**It is the expensive step of the whole E4 pipeline.** Measured on 64 Hz
BVP: ``ppg_clean`` costs 0.003 s per hour of signal and ``ppg_peaks`` 0.029, but
this costs **1.10** -- hours at cohort scale against minutes for the beat
detection. Hence ``compute=False``, which is what
``riseup.run.e4 --no-bvp-quality`` reaches, leaving the column null rather
than filling it with something cheaper and differently-defined.

The cheap alternatives were measured and rejected: ``skewness`` and ``kurtosis``
cost 0.03 s/h but are **unbounded** indices, so neither a mean nor a threshold
over them means what a reader would assume from a column called *quality*.
"""

import numpy as np

#: NeuroKit's quality backend. A correlation -- at most 1, and interpretable --
#: unlike the cheap, unbounded moment-based alternatives; see the module
#: docstring.
DEFAULT_QUALITY_METHOD: str = "templatematch"


def pulse_quality(
    cleaned,
    peaks,
    *,
    fs: float,
    method: str = DEFAULT_QUALITY_METHOD,
) -> np.ndarray | None:
    """A per-sample quality index for a cleaned BVP signal.

    Parameters
    ----------
    cleaned : array-like of float
        The filtered BVP, as ``beats.detect_beats`` returns in ``cleaned`` --
        passed in rather than re-filtered, so the index describes exactly the
        signal the beats were found in.
    peaks : array-like of int
        Every detected systolic peak, from ``beats.detect_beats``' ``peak_index``
        (not the plausibility-filtered ``beat_index``): the template is built
        from the pulse waves that are there, and pre-filtering them by implied
        rate would build the template from a cleaner recording than the one
        being scored.
    fs : float
        Sampling rate in Hz.
    method : str, optional
        NeuroKit backend. Default :data:`DEFAULT_QUALITY_METHOD`.

    Returns
    -------
    numpy.ndarray or None
        The index, one value per sample. ``None`` when **no template could be
        built** -- too few beats, or beats NeuroKit cannot segment into pulse
        waves and average -- which is *not* the same as a quality of zero, and
        is carried through to a null column rather than to a bad score. The
        caller tells the two ``None`` cases apart on the session's QC record
        (``quality_skipped``).

    Raises
    ------
    ValueError
        For a ``method`` NeuroKit does not recognise. That one is a caller's
        error and is deliberately not folded into the ``None`` return.
    """
    import neurokit2 as nk

    signal = np.asarray(cleaned, dtype=float)
    peak_index = np.asarray(peaks, dtype=int)
    # A template is an average over pulse waves; two waves do not make one.
    if signal.size == 0 or peak_index.size < 3:
        return None

    try:
        index = nk.ppg_quality(signal, peaks=peak_index, sampling_rate=fs, method=method)
    except (IndexError, ValueError) as error:
        # NeuroKit does not handle a recording it cannot template, and a
        # recording can reach both of its failure points: ``_calc_template_morph`` drops
        # every pulse wave containing a NaN, and with fewer than two left
        # ``signal_interpolate`` indexes an empty array (``IndexError``);
        # and ``_segment_window`` sizes the wave window from the mean beat
        # rate, which a degenerate peak train makes NaN, so ``epochs_create``
        # does ``int(NaN)`` (``ValueError``). Both mean "no template could be
        # built", the answer ``None`` already carries; letting them propagate
        # would cost the whole participant partway through a run, as the
        # guards in ``beats.detect_beats`` and ``eda/decompose._peaks_or_none``
        # record for the same class. Caught narrowly: NeuroKit's own
        # unknown-method error is a ``ValueError`` too and is re-raised.
        if "not recognised" in str(error):
            raise
        return None
    return np.asarray(index, dtype=float)
