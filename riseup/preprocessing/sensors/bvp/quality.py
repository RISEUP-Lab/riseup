"""Per-sample pulse-wave quality, via NeuroKit's template-matching index.

Each pulse wave is correlated against the average pulse shape of the recording
it sits in; the index is that (Pearson) correlation, 1 for a wave identical to
the template and 0 for one uncorrelated with it, held over the wave's samples
up to the next detected peak. A correlation can be negative, though this is rare.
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
not enough to be a feature.

**It is the slowest step of the pulse pipeline.** Rating a recording takes far
longer than cleaning it and finding its beats together: hours against minutes for
a whole study. Hence ``compute=False``, which is what ``--no-bvp-quality`` of the
device commands reaches, leaving the column null rather than filling it with
something cheaper and differently defined.

The cheap alternatives will not do: ``skewness`` and ``kurtosis`` are **unbounded**
indices, so neither a mean nor a threshold over them means what a reader would
assume from a column called *quality*.

Which methods are accepted
--------------------------

Only those whose score is a quality from 0 to 1, higher better
(``QUALITY_METHODS``): the pulse-rate variability keeps a window whose mean
quality is at least a threshold (``prv.DEFAULT_MIN_WINDOW_QUALITY``, 0.9), and
that rule means nothing on another kind of score. Every other method NeuroKit2
offers is refused by name, with the reason (``REFUSED_QUALITY_METHODS``).
"""

# What the rating costs, measured on 64 Hz BVP, in seconds per hour of signal: ``ppg_clean`` 0.003, ``ppg_peaks`` 0.029,
# the template matching 1.10; ``skewness`` and ``kurtosis`` 0.03.

import numpy as np

from . import beats

#: NeuroKit's quality backend. A correlation -- at most 1, and interpretable --
#: unlike the cheap, unbounded moment-based alternatives; see the module
#: docstring.
DEFAULT_QUALITY_METHOD: str = "templatematch"

#: The ``ppg_quality`` methods accepted, by every name NeuroKit2 takes for them
#: (case aside), each mapped to its method: template matching (loosely after
#: Orphanidou et al. 2015; a correlation, 1 at best) and Ho et al. (2025; each
#: beat interval rated 1 or 0).
QUALITY_METHODS: dict[str, str] = {
    "templatematch": "templatematch",
    "orphanidou2015": "templatematch",
    "ho2025": "ho2025",
    "ho": "ho2025",
    "ibi": "ho2025",
    "ici": "ho2025",
}

_NOT_A_QUALITY = (
    "its score is not a quality from 0 to 1 with higher better (on a wrist recording it can "
    "read above 1), so the pulse-rate variability's rule on a window's mean quality cannot read it"
)
_DISSIMILARITY = (
    "its score is 0 for a wave of the average shape and grows with the difference, so the "
    "pulse-rate variability's rule, which keeps a window whose mean quality is at least a "
    "threshold, would keep the worst windows"
)
_NEEDS_RAW = (
    "it needs the signal before cleaning (NeuroKit2's ppg_raw), which the pulse chain does not "
    "pass, and so gives no score"
)

#: The ``ppg_quality`` methods NeuroKit2 offers that are refused, each with the reason.
REFUSED_QUALITY_METHODS: dict[str, str] = {
    "dissimilarity": _DISSIMILARITY,
    "sabeti2019": _DISSIMILARITY,
    "skewness": _NOT_A_QUALITY,
    "kurtosis": _NOT_A_QUALITY,
    "entropy": _NOT_A_QUALITY,
    "perfusion": _NEEDS_RAW,
    "relative_power": _NEEDS_RAW,
}

#: The accepted methods NeuroKit2 can run only with the rate as an ``int``
#: (``ho2025`` finds its beats with Charlton's detector,
#: ``beats.INTEGER_RATE_PEAK_METHODS``).
INTEGER_RATE_QUALITY_METHODS: frozenset[str] = frozenset({"ho2025"})


def check_method(method: str, *, fs: float | None = None) -> str:
    """Refuse a quality method that is not accepted; return the method it names.

    Parameters
    ----------
    method : str
        A method name of NeuroKit2's ``ppg_quality``, case aside.
    fs : float, optional
        The sampling rate, once known: ``ho2025`` needs a whole number.

    Returns
    -------
    str
        The method the name stands for: ``"templatematch"`` or ``"ho2025"``.

    Raises
    ------
    TypeError
        If ``method`` is not a ``str``.
    ValueError
        If ``method`` is refused (:data:`REFUSED_QUALITY_METHODS`, with the
        reason) or unknown; if it is ``ho2025`` and ``fs`` is given and not a
        whole number.
    """
    if not isinstance(method, str):
        raise TypeError(f"quality_method must be a method name (a str), got {method!r}")
    key = method.lower()
    if key in REFUSED_QUALITY_METHODS:
        raise ValueError(f"quality_method {method!r} is refused: {REFUSED_QUALITY_METHODS[key]}")
    if key not in QUALITY_METHODS:
        raise ValueError(
            f"quality_method must be one of {sorted(QUALITY_METHODS)} (case aside), got {method!r}"
        )
    resolved = QUALITY_METHODS[key]
    if fs is not None:
        beats.library_rate(
            fs, method=f"quality_method {method!r}",
            needs_integer=resolved in INTEGER_RATE_QUALITY_METHODS,
        )
    return resolved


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
        NeuroKit backend, one of :data:`QUALITY_METHODS`. Default
        :data:`DEFAULT_QUALITY_METHOD`.

    Returns
    -------
    numpy.ndarray or None
        The index, one value per sample. ``None`` when **no template could be
        built** -- too few beats, or beats NeuroKit cannot segment into pulse
        waves and average -- which is *not* the same as a quality of zero, and
        is carried through to a null column rather than to a bad score. The
        caller tells the two ``None`` cases apart on the session's quality record
        (``quality_skipped``).

    Raises
    ------
    ValueError
        For a ``method`` that is not accepted (:func:`check_method`), checked
        first. That one is a caller's error and is deliberately not folded
        into the ``None`` return.
    """
    resolved = check_method(method, fs=fs)
    import neurokit2 as nk

    signal = np.asarray(cleaned, dtype=float)
    peak_index = np.asarray(peaks, dtype=int)
    # A template is an average over pulse waves; two waves do not make one.
    if signal.size == 0 or peak_index.size < 3:
        return None
    rate = beats.library_rate(
        fs, method=f"quality_method {method!r}",
        needs_integer=resolved in INTEGER_RATE_QUALITY_METHODS,
    )
    # ho2025 finds its own beats with Charlton's detector, which needs more
    # than its window of signal; shorter, there is no quality to give.
    if resolved == "ho2025" and signal.size <= beats.CHARLTON_WINDOW_S["charlton"] * rate:
        return None

    try:
        index = nk.ppg_quality(signal, peaks=peak_index, sampling_rate=rate, method=method)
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
