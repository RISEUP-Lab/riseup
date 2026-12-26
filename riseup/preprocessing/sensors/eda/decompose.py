"""Tonic/phasic decomposition and skin conductance response detection.

Wraps NeuroKit2, imported lazily so
that ``import riseup.preprocessing.sensors.eda`` stays free for anyone without
the ``riseup[e4]`` extra.

Two things here are this package's own and are the reason the module exists at
all rather than being a one-line call to ``nk.eda_process``.

1. The SCR amplitude criterion is ABSOLUTE, and NeuroKit's is not
-----------------------------------------------------------------

``nk.eda_peaks(..., amplitude_min=x)`` does **not** mean "at least x
microsiemens". Read from NeuroKit2 0.2.13's own source, both methods that accept
the parameter apply it as a fraction of the largest response present:

.. code-block:: python

   # neurokit2/eda/eda_findpeaks.py
   def _eda_findpeaks_neurokit(eda_phasic, amplitude_min=0.1):
       peaks = signal_findpeaks(eda_phasic, relative_height_min=amplitude_min,
                                relative_max=True)
   #... and, in _eda_findpeaks_kim2004:
       masked = amps > (amplitude_min * np.nanmax(amps))

So the threshold is set by whatever the biggest response in the array happens to
be, which makes the SCR count depend on **how the signal was chunked**. At
``amplitude_min=0.1``, an hour passed a minute at a time is held, in each quiet
minute, to a tenth of that minute's own largest response, and so can give
more responses than the same hour in one call -- a difference from nothing but
call structure, and one invisible in the output.

It also means the published minimum-amplitude standard of 0.05 microsiemens
cannot be expressed through that parameter at all.

**So**: ``amplitude_min=0.0``, then filter ``SCR_Amplitude`` in microsiemens
against :data:`DEFAULT_SCR_AMPLITUDE_MIN_US`. Every response is then held to the
same amplitude, whatever else the array holds, so the threshold no longer
depends on how the signal is cut.

2. Decomposition runs per contiguous VALID segment
--------------------------------------------------

The phasic component is obtained by high-pass filtering at 0.05 Hz (NeuroKit2's
``eda_phasic(method="highpass")``: a second-order Butterworth, applied forwards
and backwards, so zero phase; pinned by a test). Running that
across a discontinuity -- the join between two spans separated by a minute of
off-body noise -- manufactures a step response the skin never produced. So the
caller's validity mask (``quality.kleckner_validity``) splits the signal first,
and each segment is decomposed alone.

Segments shorter than :data:`DEFAULT_MIN_SEGMENT_S` are skipped: at a 0.05 Hz
cutoff the filter's settling time is ~20 s, so a shorter run is mostly transient.
Skipping is reported, not silent -- an epoch covered by no analysable segment
gets a **null** SCR count, never a zero.
"""

import importlib.util

import numpy as np

from .. import checks

#: Minimum SCR amplitude, in microsiemens, for a response to be counted. The
#: widely used threshold in electrodermal research (Boucsein et al. 2012), and an
#: **absolute** quantity -- see the module docstring for why NeuroKit's own
#: ``amplitude_min`` cannot express it. It is compared with NeuroKit's
#: ``SCR_Amplitude``, the rise of the high-passed phasic component from onset to
#: peak, which is smaller than the raw rise the convention describes (0.83-0.96
#: of it on synthetic responses). No rise-time, spacing or prominence criterion
#: is applied with it: every local maximum reaching it is a response.
DEFAULT_SCR_AMPLITUDE_MIN_US: float = 0.05

#: Shortest contiguous valid span, in seconds, that is decomposed at all. Below
#: this the 0.05 Hz high-pass has not settled and its output is transient rather
#: than signal.
DEFAULT_MIN_SEGMENT_S: float = 60.0

#: Longest interval in the time axis still counted as continuous, in seconds,
#: when splitting a valid span at recording holes. ``None`` defers to
#: ``timebase.find_breaks``' own default of 1.5 sampling intervals -- any
#: genuine discontinuity. The value has no per-row slot, so it is recorded in
#: the participant's quality record beside ``scr_amplitude_min_us``.
DEFAULT_MAX_GAP_S: float | None = None

#: NeuroKit's tonic/phasic separation method. ``"highpass"`` is Biopac
#: Acqknowledge's, cheap and deterministic. ``"cvxeda"`` needs ``cvxopt`` and is
#: orders of magnitude slower -- not a sane default for a cohort's thousands of hours of signal.
DEFAULT_PHASIC_METHOD: str = "highpass"

#: NeuroKit's peak-detection method. Exposed as a parameter per the house
#: pattern for algorithm forks (``nonwear.detect_wear(method=...)``).
DEFAULT_PEAK_METHOD: str = "neurokit"

#: The ``method`` names of NeuroKit2's ``eda_phasic`` that :func:`scr_events`
#: accepts, compared in lower case, as NeuroKit2 compares them; the names of
#: one method sit together, the default's first. Every method NeuroKit2 0.2.13
#: offers runs on wrist skin conductance at 4 Hz but ``cvxeda``, which needs a
#: package of its own (:data:`PHASIC_METHOD_PACKAGES`).
PHASIC_METHODS: tuple[str, ...] = (
    "highpass", "neurokit", "biopac", "acqknowledge",
    "smoothmedian", "median",
    "sparse", "sparseda",
    "cvxeda", "convex",
)

#: The package a phasic method needs beyond NeuroKit2's own dependencies. The
#: method is refused, naming the package, where it is not installed; RISE UP's
#: extras do not bring it.
PHASIC_METHOD_PACKAGES: dict[str, str] = {"cvxeda": "cvxopt", "convex": "cvxopt"}

#: The ``method`` names of NeuroKit2's ``eda_peaks`` that :func:`scr_events`
#: accepts, compared in lower case, the default's first.
PEAK_METHODS: tuple[str, ...] = (
    "neurokit", "neurokit2", "nk", "nk2",
    "gamboa2008", "gamboa",
)

# Why each other peak method of NeuroKit2 0.2.13 is refused. Each stops inside
# NeuroKit2 on wrist skin conductance, and in a build such an error fails the
# whole participant, whose batch is left unwritten:
# - kim2004 stops in `eda_peaks`' measurement of what it found (onsets and
#   peaks that do not pair, or a peak with no fall before the next). It runs on
#   simulated signals up to 32 Hz, so what fails is recorded signal, not a rate.
# - vanhalem2020 finds its peaks on a copy smoothed over 501 samples, and
#   `eda_peaks` measures them on the signal itself, where such a peak can be the
#   lowest point before the next. It stopped at simulated rates from 1 to 24 Hz
#   and from 64 to 256 Hz, so no rate a device records makes it reliable.
# - nabian2018 raises IndexError when a response's highest point is the first
#   sample of its window. Its own threshold, a tenth of the largest response
#   found so far, would also make the count depend on where the signal is cut.
REFUSED_PEAK_METHODS: dict[str, str] = {
    **dict.fromkeys(
        ("kim2004", "kim", "kbk", "biosppy"),
        "NeuroKit2 stops with an error while measuring the responses it finds in wrist "
        "recordings at 4 Hz",
    ),
    **dict.fromkeys(
        ("vanhalem2020", "vanhalem", "halem2020"),
        "it finds its peaks on a copy of the signal smoothed over 501 samples, NeuroKit2 "
        "measures them on the signal itself, and stops with an error where such a peak is "
        "the lowest point before the next, which happens at most sampling rates",
    ),
    **dict.fromkeys(
        ("nabian2018", "nabian"),
        "NeuroKit2 stops with an error on a stretch where a response peaks on the first sample "
        "of its window, which happens in wrist recordings at 4 Hz, and its threshold, a "
        "tenth of the largest response found so far, makes the count depend on where the "
        "signal is cut",
    ),
}

#: The cut-off, in Hz, of the high-pass filter with which NeuroKit2's
#: ``eda_phasic`` separates the responses from the level under the default
#: method (``_eda_phasic_highpass(cutoff=0.05)`` in NeuroKit2 0.2.13). It is
#: NeuroKit2's value, not a setting of RISE UP's: named here so that
#: :func:`scr_events` can refuse a sampling rate at or below twice it, where
#: the filter does not exist and NeuroKit2 stops with a ``TypeError``.
PHASIC_HIGHPASS_CUTOFF_HZ: float = 0.05

#: The length, in seconds, of the running median with which NeuroKit2's
#: ``eda_phasic`` takes out the level under ``"smoothmedian"`` (its
#: ``smoothing_factor``, 4 in NeuroKit2 0.2.13), in ``int(4 * fs)`` samples.
#: NeuroKit2's value, named so that :func:`check_scr_rate` can refuse a rate at
#: which the median holds fewer than two samples: below 0.25 Hz NeuroKit2 stops
#: with an error, and up to 0.5 Hz the median of one sample is the signal itself,
#: so the phasic part is zero and no response can be found.
PHASIC_MEDIAN_WINDOW_S: float = 4.0

#: The phasic methods built on that running median.
_MEDIAN_PHASIC_METHODS: tuple[str, ...] = ("smoothmedian", "median")

#: The phasic methods built on the high-pass filter (NeuroKit2's names for it).
_HIGHPASS_PHASIC_METHODS: tuple[str, ...] = ("highpass", "neurokit", "biopac", "acqknowledge")

#: The rate at or below which NeuroKit's default cleaner does nothing.
#: ``neurokit2.eda.eda_clean._eda_clean_neurokit`` (0.2.13) is a 3 Hz
#: low-pass and returns its input unchanged when ``sampling_rate <= 6`` -- a
#: 3 Hz cut-off is undefined at 4 Hz. So on the E4 every segment passes
#: through unfiltered, which is the right outcome; the call is skipped
#: explicitly and ``eda_cleaned`` on the result says which happened.
EDA_CLEAN_MIN_FS_HZ: float = 6.0

#: The fewest samples NeuroKit2's high-pass filter of the default phasic method
#: can process. The filter is a second-order Butterworth (``signal_filter``'s
#: default order), run forwards and backwards by SciPy's ``sosfiltfilt``, which
#: pads the stretch with ``3 * (2 * sections + 1)`` samples at each end, 9 for
#: the filter's one section, and stops with "The length of the input vector x
#: must be greater than padlen" on a stretch of 9 samples or fewer (NeuroKit2
#: 0.2.13, SciPy's default padding; pinned by a test).
PHASIC_HIGHPASS_MIN_SAMPLES: int = 10

#: The same for NeuroKit2's cleaning step, applied above
#: :data:`EDA_CLEAN_MIN_FS_HZ` whatever the phasic method: a fourth-order
#: low-pass, two sections, padded with 15 samples, so 16 at least.
EDA_CLEAN_MIN_SAMPLES: int = 16


def contiguous_segments(
    valid, *, fs: float, min_segment_s: float = DEFAULT_MIN_SEGMENT_S, breaks=None
):
    """The runs of consecutive ``True`` in ``valid`` that are long enough to use.

    Two things end a run, and they are different claims. ``valid`` going
    ``False`` says *the samples here are not usable*; a **break** says *there
    are no samples here at all* -- the device recorded nothing between one
    sample and the next. Both must end a segment, because the decomposition
    that follows indexes by sample position and would otherwise filter straight
    across the hole, manufacturing a step response out of nothing recorded.

    The length filter is applied **after** the cut, not before: a 30-minute run
    split by a hole into 25 and 5 minutes keeps both, while one split into 70
    and 3 seconds keeps only the first -- those 3 seconds are genuinely too
    short to decompose, and dropping them is the honest answer.

    Parameters
    ----------
    valid : array-like of bool
        Per-sample validity, as ``quality.kleckner_validity`` returns.
    fs : float
        Sampling rate in Hz -- what turns ``min_segment_s`` into samples.
    min_segment_s : float, optional
        Shortest run to return. Default :data:`DEFAULT_MIN_SEGMENT_S`.
    breaks : array-like of int, optional
        Sample positions **after** which the time axis is discontinuous, as
        ``timebase.find_breaks``' ``index``. ``None`` (the default) treats the
        samples as one uninterrupted series, which is right for an axis built
        from a single ``(start, n, rate)`` triple and wrong for a concatenated
        one. Positions outside the array are ignored.

    Returns
    -------
    list of tuple of int
        ``(start, stop)`` half-open index pairs, in order.
    """
    flags = np.asarray(valid, dtype=bool)
    if flags.size == 0:
        return []
    minimum = segment_samples(min_segment_s, fs)
    # Edge-padded diff: +1 where a run starts, -1 where it ends.
    padded = np.concatenate([[False], flags, [False]])
    edges = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1)

    # A break after sample `i` means a segment may not span `i -> i + 1`, so
    # `i + 1` becomes a cut point. Sorted and unique so the split below can walk
    # them in order.
    cuts = np.unique(np.asarray(breaks, dtype=int) + 1) if breaks is not None else None

    segments: list[tuple[int, int]] = []
    for a, b in zip(starts, stops):
        if cuts is None:
            pieces = [(int(a), int(b))]
        else:
            inner = cuts[(cuts > a) & (cuts < b)]
            bounds = np.concatenate(([a], inner, [b]))
            pieces = [(int(lo), int(hi)) for lo, hi in zip(bounds[:-1], bounds[1:])]
        segments.extend((lo, hi) for lo, hi in pieces if hi - lo >= minimum)
    return segments


def segment_samples(min_segment_s: float, fs: float) -> int:
    """The fewest samples a stretch keeps at ``fs`` under ``min_segment_s``: ``ceil(min_segment_s * fs)``.

    One definition, read by :func:`contiguous_segments`, which keeps a stretch
    of at least this many samples, and by :func:`check_scr_rate`, which refuses
    a ``min_segment_s`` that would keep one too short for NeuroKit2.
    """
    return int(np.ceil(min_segment_s * fs))


def _shortest_stretch(fs: float, phasic_method: str) -> tuple[int, str]:
    """The fewest samples NeuroKit2 can process in one stretch at ``fs``, and what sets that number.

    ``"sparse"`` and ``"cvxeda"`` have no bound of their own here: NeuroKit2's
    sparse method can stop on a stretch of any length (a flat one, or one in
    which it finds no response), so no length makes it safe.
    """
    bounds = [(1, "")]
    method = phasic_method.lower()
    if method in _HIGHPASS_PHASIC_METHODS:
        bounds.append((PHASIC_HIGHPASS_MIN_SAMPLES, "NeuroKit2's high-pass filter"))
    elif method in _MEDIAN_PHASIC_METHODS:
        bounds.append((int(PHASIC_MEDIAN_WINDOW_S * fs),
                       f"NeuroKit2's {PHASIC_MEDIAN_WINDOW_S:g}-second running median"))
    if fs > EDA_CLEAN_MIN_FS_HZ:
        bounds.append((EDA_CLEAN_MIN_SAMPLES, "NeuroKit2's cleaning filter"))
    return max(bounds, key=lambda bound: bound[0])


def check_scr_settings(
    *,
    fs: float | None = None,
    scr_amplitude_min_us: float = DEFAULT_SCR_AMPLITUDE_MIN_US,
    min_segment_s: float = DEFAULT_MIN_SEGMENT_S,
    phasic_method: str = DEFAULT_PHASIC_METHOD,
    peak_method: str = DEFAULT_PEAK_METHOD,
) -> None:
    """Refuse a setting of :func:`scr_events` that it cannot use, whatever the signal.

    :func:`scr_events` calls it first, and ``eda.check_settings`` for
    ``epoch_session``, without ``fs`` until the rate is known. NeuroKit2 is not
    imported: the method names are checked against :data:`PHASIC_METHODS` and
    :data:`PEAK_METHODS`, in any case.

    Raises
    ------
    TypeError
        If a number is not one, or a method is not a ``str``.
    ValueError
        If ``fs`` is given and is not finite and above twice
        :data:`PHASIC_HIGHPASS_CUTOFF_HZ`; if ``scr_amplitude_min_us`` or
        ``min_segment_s`` is negative or not finite; if a method is not one
        of the accepted names, or is in :data:`REFUSED_PEAK_METHODS`.
    ImportError
        If ``phasic_method`` needs a package that is not installed
        (:data:`PHASIC_METHOD_PACKAGES`).
    """
    for name, value in (("scr_amplitude_min_us", scr_amplitude_min_us), ("min_segment_s", min_segment_s)):
        number = checks.as_number(name, value)
        if not (np.isfinite(number) and number >= 0):
            raise ValueError(f"{name} must be a finite number, 0 or more, got {value!r}")
    _check_method(phasic_method, name="phasic_method", accepted=PHASIC_METHODS)
    package = PHASIC_METHOD_PACKAGES.get(phasic_method.lower())
    if package is not None and importlib.util.find_spec(package) is None:
        raise ImportError(
            f"phasic_method {phasic_method!r} needs the package {package}, which is not "
            f"installed (pip install {package})"
        )
    _check_method(peak_method, name="peak_method", accepted=PEAK_METHODS, refused=REFUSED_PEAK_METHODS)
    if fs is not None:
        check_scr_rate(fs, phasic_method=phasic_method, min_segment_s=min_segment_s)


def check_scr_rate(
    fs: float, *, phasic_method: str = DEFAULT_PHASIC_METHOD, min_segment_s: float | None = None
) -> None:
    """Refuse a sampling rate at which the responses cannot be separated from the level.

    Above all, ``fs`` must be above twice :data:`PHASIC_HIGHPASS_CUTOFF_HZ`: a
    signal sampled at ``fs`` holds nothing above ``fs / 2``, so at or below
    twice the cut-off the high-pass filter does not exist (NeuroKit2 stops with
    a ``TypeError`` that names no setting) and a response, which rises within
    seconds, cannot be seen. That rule holds whatever the method; the message
    names the filter only for a method that uses it. The running
    median of ``"smoothmedian"`` and ``"median"`` also needs two samples, so
    ``fs`` of at least ``2 / PHASIC_MEDIAN_WINDOW_S``, 0.5 Hz. ``phasic_method``
    must already have passed :func:`check_scr_settings`.

    Given ``min_segment_s``, the shortest stretch it keeps at ``fs``
    (:func:`segment_samples`) must also hold enough samples for NeuroKit2 to
    process it, so that no stretch can stop the work: at least
    :data:`PHASIC_HIGHPASS_MIN_SAMPLES` (10) for the high-pass methods,
    ``int(PHASIC_MEDIAN_WINDOW_S * fs)`` (the running median's window, 16 at
    4 Hz) for the median methods, and :data:`EDA_CLEAN_MIN_SAMPLES` (16) for
    any method above :data:`EDA_CLEAN_MIN_FS_HZ`, where NeuroKit2's cleaning
    filter runs first. So at 4 Hz with the default method ``min_segment_s``
    must be above 2.25 s. ``"sparse"`` and ``"cvxeda"`` have no bound of their
    own: NeuroKit2's sparse method can stop on a stretch of any length, such
    as a flat one.

    Raises
    ------
    TypeError
        If ``fs`` is not a number.
    ValueError
        If ``fs`` is not finite and above twice the cut-off, or is below
        0.5 Hz with a median method; if ``min_segment_s`` keeps a stretch too
        short at ``fs``, the message saying the shortest it accepts.
    """
    # The same bound for every method, each given its own reason: a method without the high-pass filter is not
    # refused for that filter.
    why = (
        f", twice the {PHASIC_HIGHPASS_CUTOFF_HZ} Hz cut-off of NeuroKit2's high-pass filter that separates the "
        "responses from the level"
        if phasic_method.lower() in _HIGHPASS_PHASIC_METHODS else
        f", so that it holds frequencies above {PHASIC_HIGHPASS_CUTOFF_HZ} Hz, where a skin conductance response, "
        "which rises within seconds, can be told from the level"
    )
    checks.check_rate(fs, above=2 * PHASIC_HIGHPASS_CUTOFF_HZ, why=why)
    lowest = 2 / PHASIC_MEDIAN_WINDOW_S
    if phasic_method.lower() in _MEDIAN_PHASIC_METHODS and fs < lowest:
        raise ValueError(
            f"fs must be at least {lowest:g} Hz with phasic_method {phasic_method!r}, so that "
            f"NeuroKit2's {PHASIC_MEDIAN_WINDOW_S:g}-second running median holds two samples, "
            f"got {fs!r}"
        )
    if min_segment_s is None:
        return
    need, what = _shortest_stretch(fs, phasic_method)
    if segment_samples(min_segment_s, fs) < need:
        raise ValueError(
            f"min_segment_s must be above {(need - 1) / fs:g} s at {fs:g} Hz, got {min_segment_s!r}: "
            f"every stretch analysed must hold at least {need} samples, the fewest {what} can process"
        )


def _check_method(value, *, name: str, accepted: tuple[str, ...], refused: dict | None = None) -> None:
    """Refuse a NeuroKit2 method name RISE UP does not accept, compared in lower case."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {value!r}")
    key = value.lower()
    if refused and key in refused:
        raise ValueError(f"{name} {value!r} is not accepted: {refused[key]}. Use one of {accepted}")
    if key not in accepted:
        raise ValueError(f"{name} must be one of {accepted}, in any case, got {value!r}")


def scr_events(
    eda,
    valid=None,
    *,
    fs: float,
    scr_amplitude_min_us: float = DEFAULT_SCR_AMPLITUDE_MIN_US,
    min_segment_s: float = DEFAULT_MIN_SEGMENT_S,
    phasic_method: str = DEFAULT_PHASIC_METHOD,
    peak_method: str = DEFAULT_PEAK_METHOD,
    breaks=None,
) -> dict:
    """Detect skin conductance responses in the valid stretches of a signal.

    A *skin conductance response* (SCR) is a quick rise of the skin
    conductance, a fraction of a microsiemens (µS) lasting a few seconds,
    made by a burst of sweat-gland activity. The responses are the *phasic*
    part of the signal, and they ride on its level, which drifts slowly over
    minutes and hours. This function finds them: it removes the slow level,
    finds the peaks of what is left, and keeps the peaks that rise by at
    least a threshold set in µS. Use it after ``kleckner_validity``, whose
    verdict says which samples can be trusted. It needs NeuroKit2, which
    comes with the ``e4`` extra (``pip install "riseup[e4]"``).

    The steps, in order:

    1. **Valid stretches.** The signal is cut at every invalid sample and at
       every hole in the recording, and each *stretch* of valid samples is
       processed on its own, so the filter of step 2 never joins two pieces
       of signal across an artefact and invents a response there. A stretch
       shorter than ``min_segment_s`` (60 seconds) is skipped, because the
       filter needs about 20 seconds to settle.
    2. **The phasic part.** NeuroKit2's ``eda_phasic`` with its default
       method, ``"highpass"``, the method of Biopac's AcqKnowledge
       software: a high-pass filter at 0.05 Hz (a second-order Butterworth
       filter, run forwards and backwards so that nothing is shifted in
       time) keeps what changes within seconds and removes the slow level.
    3. **The peaks.** NeuroKit2's ``eda_peaks`` with its default method,
       ``"neurokit"``, takes every local maximum of the phasic part as a
       candidate, and measures its amplitude as the rise from the trough
       before it to the peak.
    4. **The threshold.** A candidate is a response when its amplitude is at
       least ``scr_amplitude_min_us``, 0.05 µS by default: the minimum
       amplitude widely used in electrodermal research (Boucsein et al.
       2012). No other criterion, such as a rise time or a spacing between
       responses, is applied.

    One setting differs from NeuroKit2's default. NeuroKit2's own
    threshold (``amplitude_min`` of ``eda_peaks``, 0.1 by default) is a
    fraction of the largest peak in the signal it is given, so the same
    rise would count in one stretch and not in another, and it cannot
    express a threshold in µS: RISE UP sets it to 0 and applies the
    threshold of step 4 itself. NeuroKit2's cleaning step (``eda_clean``,
    a low-pass filter at 3 Hz) is applied before step 2 only to a signal
    sampled above 6 Hz. At 6 Hz or below NeuroKit2's step does not filter
    either: all it does there is replace a missing sample by the value
    before it. Leaving it out therefore changes nothing in a stretch
    without missing samples, which is every stretch when ``valid`` comes
    from ``kleckner_validity``.

    Parameters
    ----------
    eda : array-like of float
        The skin conductance samples, in µS, in time order and at the rate
        the device recorded them. In RISE UP's chain this is the signal as
        recorded, not the output of ``despike``, which only serves to judge
        the samples.
    valid : array-like of bool, optional
        One value for each sample of ``eda``: ``True`` where the sample can
        be trusted, as the ``valid`` entry of ``kleckner_validity`` gives
        it. By default every sample is taken as valid, artefacts and
        missing samples included, which is right only for a signal known
        to be clean. A missing sample (``NaN``) left inside a stretch is
        filled in by NeuroKit2 and counted as analysed: bridged in a
        straight line at 6 Hz or below, replaced by the value before it,
        with a warning, above 6 Hz. An infinite sample that ``valid`` does
        not mark invalid is refused, since NeuroKit2 cannot filter it: a
        missing reading is ``NaN``. The verdict of ``kleckner_validity``
        marks both kinds of sample invalid, so neither is inside a stretch.
    fs : float
        The sampling rate of ``eda``, in Hz. It turns ``min_segment_s`` into
        a number of samples, and the filter is designed for it; above 6 Hz,
        NeuroKit2's cleaning step is applied first. It must be above
        0.1 Hz, twice the 0.05 Hz cut-off of the high-pass filter of step
        2: at a slower rate the filter cannot be designed, and a response,
        which rises within seconds, cannot be seen; and at least 0.5 Hz with a
        median ``phasic_method``, so that its four-second running median
        holds two samples.
    scr_amplitude_min_us : float, default 0.05
        The smallest amplitude, in µS, that counts as a response, a finite
        number, 0 or more. A higher value keeps fewer responses; ``0``
        keeps every candidate that has an amplitude, the ripples of the
        noise included. Counts made with different thresholds cannot be
        compared.
    min_segment_s : float, default 60.0
        The shortest stretch of valid samples, in seconds, that is
        analysed, a finite number, 0 or more. A shorter one is skipped: no
        response is looked for in it, and its samples are not
        ``analysable``. A lower value analyses shorter stretches, in which
        more of the signal is the filter settling. It must keep stretches
        long enough for NeuroKit2 to process at ``fs``: a stretch kept
        holds at least ``ceil(min_segment_s * fs)`` samples, and that must
        be 10 or more with a high-pass ``phasic_method`` (the padding of its
        filter), as many as the four-second running median holds with a
        median one, and 16 or more above 6 Hz, where the cleaning filter
        runs first. So with the default method ``min_segment_s`` must be
        above 2.25 s at 4 Hz, and above 9 s at 1 Hz.
    phasic_method : str, default "highpass"
        How the phasic part is separated: the name of a method of
        NeuroKit2's ``eda_phasic``, in any case, passed to NeuroKit2 as
        given. The default is the high-pass filter of step 2 (also named
        ``"neurokit"``, ``"biopac"`` and ``"acqknowledge"``). The others
        accepted are ``"smoothmedian"`` (or ``"median"``), which subtracts
        a four-second running median; ``"sparse"`` (or ``"sparseda"``), a
        sparse deconvolution; and ``"cvxeda"`` (or ``"convex"``), which
        needs the package cvxopt, which RISE UP does not install. RISE UP's
        commands always use the default.
    peak_method : str, default "neurokit"
        How the peaks are found: the name of a method of NeuroKit2's
        ``eda_peaks``, in any case, passed to NeuroKit2 as given. The
        default is the one of step 3 (also named ``"neurokit2"``, ``"nk"``
        and ``"nk2"``); the other accepted is ``"gamboa2008"`` (or
        ``"gamboa"``), and the amplitudes are then what that method
        reports. NeuroKit2's other methods, ``"kim2004"``,
        ``"vanhalem2020"`` and ``"nabian2018"`` and their other names, are
        refused, each with its reason: NeuroKit2 stops with an error inside
        each of them on wrist recordings, which would end a whole session.
        RISE UP's commands always use the default.
    breaks : array-like of int, optional
        Where the recording has holes: the positions, counted from 0, of
        the samples after which the device recorded nothing for a while.
        ``breaks=[1199]`` says that the sample at position 1199 and the
        next one are not consecutive in time, and a stretch ends between
        them. By default the samples are taken as one uninterrupted
        recording, which is right for a file that stores a start time and a
        sampling rate (an Empatica E4's) and wrong for samples joined from
        several blocks. For samples with times ``t`` in seconds,
        ``np.flatnonzero(np.diff(t) > 1.5 / fs)`` finds the holes, as
        ``epoch_session`` does by default. A position outside the signal is
        ignored.

    Returns
    -------
    dict
        Eight entries. The first four are arrays with one value per
        response, in time order:

        - ``peak_index`` (numpy.ndarray of int): the position in ``eda`` of
          the response's peak, counted from 0. In a recording without
          holes the peak comes ``peak_index / fs`` seconds after the first
          sample.
        - ``amplitude`` (numpy.ndarray of float): its amplitude in µS,
          measured on the phasic part: the rise from the trough before the
          peak to the peak.
        - ``rise_time`` (numpy.ndarray of float): the seconds from that
          trough to the peak.
        - ``recovery_time`` (numpy.ndarray of float): the seconds from the
          peak to the first sample at which the phasic part is halfway
          back down to that trough's value, or lower. NeuroKit2 looks for
          it between the peak and the lowest point before the next rise,
          however small that rise, and needs two samples at or below the
          halfway level before that lowest point. Otherwise the value is
          ``NaN``, as it is for 9 of the 26 responses of the Examples.
        - ``analysable`` (numpy.ndarray of bool, one value per sample):
          ``True`` inside a stretch that was analysed. It tells a time with
          no response from a time that was never looked at.
        - ``n_segments`` (int): the stretches analysed.
        - ``analysable_fraction`` (float): the share of the samples inside
          one, from 0 to 1 (0.0 for an empty signal).
        - ``eda_cleaned`` (bool): whether NeuroKit2's cleaning step was
          applied, which is when ``fs`` is above 6 Hz.

    Raises
    ------
    ValueError
        Before any stretch is analysed: if ``fs`` is not above 0.1 Hz (0.5
        Hz for a median ``phasic_method``) or not finite; if
        ``scr_amplitude_min_us`` or ``min_segment_s`` is negative or not
        finite; if ``phasic_method`` or ``peak_method`` is not one of the
        names above, the refused ones with their reason; if
        ``min_segment_s`` keeps a stretch too short for NeuroKit2 at ``fs``
        (above), the message saying the shortest it accepts; if ``valid``
        does not have the length of ``eda``; if ``eda`` holds an infinite
        sample that ``valid`` does not mark invalid, the message saying how
        many. Also, raised inside NeuroKit2 while a stretch is analysed,
        with ``phasic_method="sparse"``: on some stretches whatever their
        length, such as a flat one or one in which the method finds no
        response. RISE UP's commands never use it.
    TypeError
        If ``fs``, ``scr_amplitude_min_us`` or ``min_segment_s`` is not a
        number, or a method is not a ``str``.
    ImportError
        If NeuroKit2 is not installed; or, before any stretch is analysed,
        if ``phasic_method`` names a method that needs a package that is
        not installed (``"cvxeda"`` needs cvxopt, which the ``e4`` extra
        does not bring).

    See Also
    --------
    - ``riseup.preprocessing.sensors.eda.kleckner_validity``: judge each
      sample valid or invalid, which gives ``valid``.
    - ``riseup.preprocessing.sensors.eda.epoch_session``: the whole skin
      conductance chain on one session, with the responses counted per
      epoch.

    Notes
    -----
    Zero responses and "not looked at" are different results. A stretch
    that was analysed and holds no response is ``analysable`` and
    contributes no response: a measured zero. A stretch that was skipped is
    not ``analysable``: nothing was measured there. Keep the two apart when
    you count responses over time, as ``epoch_session`` does.

    The amplitude is measured on the phasic part, after the high-pass
    filter, and not read off the recorded signal. A peak with no trough
    before it in its stretch, which the first rise of a stretch can be, has
    no amplitude and is not counted.

    The threshold is not stored with the responses. Record the value you
    used: two sets of counts made with different thresholds cannot be
    compared.

    References
    ----------
    The method:

    Boucsein W, Fowles DC, Grimnes S, Ben-Shakhar G, Roth WT, Dawson ME,
    Filion DL (2012). Publication recommendations for electrodermal
    measurements. *Psychophysiology* 49(8):1017-1034.
    doi:10.1111/j.1469-8986.2012.01384.x

    The library that implements it:

    Makowski D, Pham T, Lau ZJ, Brammer JC, Lespinasse F, Pham H, Schölzel
    C, Chen SHA (2021). NeuroKit2: a Python toolbox for neurophysiological
    signal processing. *Behavior Research Methods* 53(4):1689-1696.
    doi:10.3758/s13428-020-01516-y

    Examples
    --------
    The examples read twenty minutes of one recording of a demo dataset of
    four invented people: the skin conductance file of an Empatica E4,
    around the moment the participant takes the band off. Make the dataset
    first, in a terminal:

    ```bash
    python -m riseup.run.demo --data-root riseup-demo-sessions --kind sessions --participants 4
    ```

    An E4 file holds one number per row: the start time, the sampling rate
    in Hz, then the samples. The band comes off a little over 17 hours into
    this recording:

    >>> import numpy as np
    >>> folder = "riseup-demo-sessions/sourcedata/sub-demo-001/ses-01/wearable/"
    >>> start, fs = np.loadtxt(folder + "eda.csv", max_rows=2)
    >>> first, count = int(17 * 3600 * fs), int(20 * 60 * fs)
    >>> eda = np.loadtxt(folder + "eda.csv", skiprows=2 + first, max_rows=count)
    >>> float(fs), eda.shape
    (4.0, (4800,))

    Judge the samples first: smooth the signal, then apply the four rules
    (here without the skin temperature, so without rule 3):

    >>> from riseup.preprocessing.sensors.eda import despike, kleckner_validity, scr_events
    >>> valid = kleckner_validity(despike(eda, fs=fs)["eda"], fs=fs)["valid"]

    Detect the responses in the signal as recorded. The valid samples are
    one stretch: the eleven minutes before the band comes off, less the
    last four seconds, which rule 4 takes. They are 54.6 % of the samples,
    which is what ``analysable_fraction`` says. ``eda_cleaned`` is
    ``False`` because NeuroKit2's cleaning step does not run at 4 Hz. The
    stretch holds 26 responses:

    >>> events = scr_events(eda, valid, fs=fs)
    >>> sorted(events)
    ['amplitude', 'analysable', 'analysable_fraction', 'eda_cleaned', 'n_segments', 'peak_index', 'recovery_time', 'rise_time']
    >>> events["n_segments"], round(events["analysable_fraction"], 3), events["eda_cleaned"]
    (1, 0.546, False)
    >>> len(events["peak_index"])
    26

    The first five: where each peaks, its amplitude in µS, and the seconds
    it took to rise:

    >>> events["peak_index"][:5]
    array([ 79, 164, 212, 244, 281])
    >>> events["amplitude"][:5].round(3)
    array([0.452, 0.159, 0.051, 0.065, 0.626])
    >>> events["rise_time"][:5]
    array([2.75, 1.75, 1.5 , 1.25, 2.75])

    A position becomes a time through the sampling rate. These samples
    start ``first`` samples into the recording, whose start time is in
    seconds since 1970, in UTC. The times of the first two peaks:

    >>> import pandas as pd
    >>> seconds = start + (first + events["peak_index"][:2]) / fs
    >>> [str(time) for time in pd.to_datetime(seconds, unit="s")]
    ['2025-02-04 13:00:19.750000', '2025-02-04 13:00:41']

    Nine of the 26 responses have no recovery time: the phasic part turned
    upwards again before two samples had reached the halfway level:

    >>> int(np.isnan(events["recovery_time"]).sum())
    9

    Without the verdict, the fall of the signal when the band comes off is
    itself read as two large responses, the last two found:

    >>> unchecked = scr_events(eda, fs=fs)
    >>> unchecked["peak_index"][-2:], unchecked["amplitude"][-2:].round(2)
    (array([2639, 2682]), array([1.1 , 1.09]))

    A higher threshold keeps fewer responses:

    >>> len(scr_events(eda, valid, fs=fs, scr_amplitude_min_us=0.2)["peak_index"])
    16

    A peak method that NeuroKit2 cannot carry through is refused before
    anything is analysed, with the reason and the methods accepted:

    >>> scr_events(eda, valid, fs=fs, peak_method="kim2004")
    Traceback (most recent call last):
        ...
    ValueError: peak_method 'kim2004' is not accepted: NeuroKit2 stops with an error while measuring the responses it finds in wrist recordings at 4 Hz. Use one of ('neurokit', 'neurokit2', 'nk', 'nk2', 'gamboa2008', 'gamboa')
    """
    check_scr_settings(
        fs=fs,
        scr_amplitude_min_us=scr_amplitude_min_us,
        min_segment_s=min_segment_s,
        phasic_method=phasic_method,
        peak_method=peak_method,
    )
    import neurokit2 as nk

    values = np.asarray(eda, dtype=float)
    n = values.size
    flags = np.ones(n, dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    if flags.size != n:
        raise ValueError(f"valid has length {flags.size} against EDA's {n}")
    # NeuroKit2 has no answer for an infinite sample inside a stretch: above
    # 6 Hz it raises IndexError, at or below it the stretch yields nothing
    # while counting as analysed. A missing reading is NaN, which NeuroKit2
    # fills; Kleckner's rule 1 marks an infinite one invalid, so the chain
    # never reaches this.
    infinite = int(np.count_nonzero(np.isinf(values) & flags))
    if infinite:
        if valid is None:
            raise ValueError(
                f"eda holds {infinite} infinite sample(s); a missing reading is NaN. Replace them "
                "with NaN, or pass valid, such as kleckner_validity's verdict, which marks them invalid")
        raise ValueError(
            f"eda holds {infinite} infinite sample(s) marked valid; a missing reading is NaN. Mark "
            "them invalid, as kleckner_validity does, or replace them with NaN")

    analysable = np.zeros(n, dtype=bool)
    peak_index: list[int] = []
    amplitude: list[float] = []
    rise_time: list[float] = []
    recovery_time: list[float] = []

    eda_cleaned = fs > EDA_CLEAN_MIN_FS_HZ
    segments = contiguous_segments(
        flags, fs=fs, min_segment_s=min_segment_s, breaks=breaks
    )
    for start, stop in segments:
        analysable[start:stop] = True
        segment = values[start:stop]

        # See EDA_CLEAN_MIN_FS_HZ: at 4 Hz the cleaner is a no-op and is not
        # called, so the quality record cannot present a step that never ran.
        cleaned = nk.eda_clean(segment, sampling_rate=fs) if eda_cleaned else segment
        phasic = nk.eda_phasic(cleaned, sampling_rate=fs, method=phasic_method)
        # amplitude_min=0.0 keeps NeuroKit's relative gate wide open; the real,
        # absolute criterion is applied below. See the module docstring.
        info = _peaks_or_none(
            nk,
            phasic["EDA_Phasic"].to_numpy(),
            fs=fs,
            peak_method=peak_method,
        )
        if info is None:
            # A span with no detectable response at all -- flat, saturated, or
            # monotonic. It WAS analysed, so `analysable` stays True above and
            # its epochs earn a genuine 0 rather than a null. That distinction
            # is the whole reason this is not simply skipped.
            continue

        peaks = np.asarray(info.get("SCR_Peaks", []), dtype=float)
        amps = np.asarray(info.get("SCR_Amplitude", []), dtype=float)
        if peaks.size == 0:
            continue
        rises = _as_float_array(info.get("SCR_RiseTime"), peaks.size)
        recoveries = _as_float_array(info.get("SCR_RecoveryTime"), peaks.size)

        # THE absolute filter. NaN amplitudes are dropped rather than kept: an
        # unmeasurable amplitude cannot be compared to a threshold, and
        # counting it would let an unquantified response inflate the count.
        keep = np.isfinite(amps) & (amps >= scr_amplitude_min_us)
        peak_index.extend((peaks[keep] + start).astype(int).tolist())
        amplitude.extend(amps[keep].tolist())
        rise_time.extend(rises[keep].tolist())
        recovery_time.extend(recoveries[keep].tolist())

    # `rise_time` and `recovery_time` are carried even though no canonical
    # column consumes them yet: they are what the interval-grain SCR rows will
    # need (one row per event in its own ``wearables/intervals/scr.parquet``,
    # the type being a filename rather than an ``interval_type`` column), and
    # recomputing them means re-reading the signal.
    return {
        "peak_index": np.asarray(peak_index, dtype=int),
        "amplitude": np.asarray(amplitude, dtype=float),
        "rise_time": np.asarray(rise_time, dtype=float),
        "recovery_time": np.asarray(recovery_time, dtype=float),
        "analysable": analysable,
        "n_segments": len(segments),
        "analysable_fraction": float(analysable.mean()) if n else 0.0,
        "eda_cleaned": bool(eda_cleaned),
    }


def _peaks_or_none(nk, phasic: np.ndarray, *, fs: float, peak_method: str):
    """``nk.eda_peaks``, returning ``None`` where the span holds no peak at all.

    NeuroKit does not handle the empty case: with no candidate peaks it reaches
    ``info[what] / np.max(info[what])`` on a zero-length array and raises
    ``ValueError: zero-size array to reduction operation maximum``. A flat,
    saturated or monotonic span is perfectly ordinary in real ambulatory EDA --
    the E4 reports long constant stretches when contact is marginal -- so this
    would otherwise kill a whole participant partway through a cohort run.

    The exception is caught **narrowly**: ``scipy.signal.find_peaks`` is the
    same primitive NeuroKit uses underneath, so if it also finds nothing then
    "no peaks here" is the true answer and ``None`` is right. If it does find
    peaks, the ``ValueError`` came from something else and is re-raised rather
    than silently swallowed.
    """
    from scipy.signal import find_peaks

    try:
        _, info = nk.eda_peaks(
            phasic, sampling_rate=fs, method=peak_method, amplitude_min=0.0
        )
    except ValueError:
        if find_peaks(phasic)[0].size == 0:
            return None
        raise
    return info


def _as_float_array(values, size: int) -> np.ndarray:
    """NeuroKit's optional per-peak arrays, as floats of a known length."""
    if values is None:
        return np.full(size, np.nan)
    array = np.asarray(values, dtype=float)
    return array if array.size == size else np.full(size, np.nan)
