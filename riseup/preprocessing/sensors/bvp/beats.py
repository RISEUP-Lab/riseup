"""Blood volume pulse -> beat times and instantaneous pulse rate.

Wraps NeuroKit2's PPG stack. Imported lazily, per the ``riseup[e4]`` extra.

Rate here, variability next door
--------------------------------

This module produces the **rate** for ``epochs.hr_avg`` and the beat train that
``prv.py`` turns into per-night pulse-rate variability. The variability itself
is not computed here: it wants a 5-minute window, which fits neither the 60 s
epoch grid nor any canonical resolution, so it lands on a per-night
``intervals`` row instead (``sensors/bvp/prv.py``).

Naming: PPG-derived beat intervals give **pulse**-rate variability, not ECG
heart-rate variability. The distinction is real and the columns say ``prv_``.
``hr_avg`` keeps its name because the *rate* is the same quantity either way and
the column is shared with consumer devices, which report a heart rate of their own.

Three versions of the same peaks
--------------------------------

``detect_beats`` returns peak positions three times, and the difference
matters:

``peak_index``
    Whole samples, as NeuroKit's detector found them. What
    ``quality.pulse_quality`` templates against, what ``n_peaks`` counts and
    what ``bvp_quality_mean`` is shown beside.
``peak_index_corrected``
    The same train after NeuroKit2's Kubios artefact correction
    (``kubios_correct``), still on whole samples. This is what the
    **rate** (``hr_avg``) is built from: a missed beat doubles an interval and
    halves its rate, and 30-200 bpm cannot tell a halved 70 bpm (35 bpm) from
    a slow heart; the corrector, judging each beat against its neighbours, can.
``peak_index_refined``
    The *detected* peaks at sub-sample resolution, by ``refine_peaks``.
    This is what **variability** must be built from; PRV corrects it itself
    (``prv.correct_beats``), at a resolution the whole-sample correction would
    discard, so it is never corrected twice.

The Empatica E4 samples BVP at 64 Hz, so one sample is 15.6 ms. Rounding a peak to the
nearest sample adds independent uniform error of variance ``d**2 / 12`` to each
beat time (``d`` the sample interval), and while that error is zero-mean -- so a
mean *rate* over an epoch is essentially unbiased, only the endpoints of the
averaged interval surviving -- a *variance-like* quantity picks it up in
quadrature. A successive difference of intervals, ``t[k+2] - 2 t[k+1] + t[k]``,
carries six times the per-beat variance, so RMSSD gains ``d / sqrt(2)`` = 11.0 ms
in quadrature: **+1.7 % at a true 60 ms, +6.6 % at 30 ms, +14 % at 20 ms and
+49 % at 10 ms**, which a simulation of 64 Hz rounding reproduces. That is a
bias, not noise: it does not average out across windows or nights, and being
non-linear in the true value it compresses between-person differences exactly
at the low end.

So the consumers deliberately read different columns, and ``hr_avg`` is
unchanged by the refinement -- a test pins that.

A recording hole
----------------

Detection runs on the whole array, holes and all: NeuroKit's Elgendi detector
sets its threshold from the mean squared amplitude of the array it is handed,
so cutting the array changes the threshold each piece is searched with, and
can move peaks anywhere in it. But a beat interval whose span contains a
recording break (``timebase.find_breaks``) is no beat interval -- in sample
indices the hole is invisible and the interval looks ordinary (1.0 s across a
30-minute hole) -- so the rate of every such interval is dropped and counted,
and the Kubios correction runs on each continuous stretch's peaks separately,
never on an interval across a hole.
"""


import numpy as np

from .. import checks

#: Plausible instantaneous pulse rate, beats per minute: the beat intervals the
#: ``hrv-analysis`` library's ``remove_outliers`` keeps as plausible by default,
#: 300 to 2000 ms (``low_rri``, ``high_rri``). Neither skdh nor NeuroKit2
#: publishes a range, so it is a parameter everywhere and this is only the
#: default. It catches gross failures, not a halved or doubled rate: those fall
#: outside only below 60 bpm or above 100 bpm (a missed beat at 70 bpm reads
#: 35), which is the Kubios correction's job (``detect_beats``). And the upper
#: bound never binds on detected peaks with the default detector: Elgendi's
#: 0.3 s minimum delay between peaks (NeuroKit2's ``mindelay``) caps detection
#: at 192 bpm at 64 Hz (a peak must lie more than 19 samples after the last, so
#: the shortest interval is 20 samples, 0.3125 s); only peaks the correction
#: added or moved can be closer.
DEFAULT_HR_RANGE_BPM: tuple[float, float] = (30.0, 200.0)

#: NeuroKit cleaning and peak-detection backends: ``elgendi`` (Elgendi et al.
#: 2013) is NeuroKit2's own default for both. Cleaning is NeuroKit2's 0.5-8 Hz
#: Butterworth band-pass of order 2, applied forward and backward (zero phase).
#: Kept as NeuroKit2's default rather than benchmarked against the newer
#: detectors it also ships.
DEFAULT_CLEAN_METHOD: str = "elgendi"
DEFAULT_PEAK_METHOD: str = "elgendi"

#: NeuroKit2's ``ppg_clean`` filters, by every name it takes (case aside), each
#: with the upper edge of its pass band in Hz (``None`` for ``"none"``, which
#: filters nothing) and the fewest samples it runs on. NeuroKit2's and SciPy's
#: own values, restated so that a rate or a signal too small for the filter is
#: refused by name before the work: a filter's edge must lie below half the
#: sampling rate (SciPy's ``0 < Wn < fs/2``), and a zero-phase filter pads the
#: signal at both ends by three times its length and needs more samples than
#: that. A test pins each against the installed libraries.
CLEAN_METHODS: dict[str, tuple[float | None, int]] = {
    "elgendi": (8.0, 16),
    "elgendi2013": (8.0, 16),
    "nabian2018": (40.0, 10),
    "langevin2021": (3.5, 16),
    "langevin": (3.5, 16),
    "goda2024": (12.0, 28),
    "goda": (12.0, 28),
    "none": (None, 1),
}

#: NeuroKit2's ``ppg_peaks`` detectors, by every name it takes (case aside),
#: each mapped to its detector: Elgendi et al. (2013), Bishop and Ercole
#: (2018, MSPTD), and Charlton et al.'s faster MSPTD, version 2 (2025,
#: ``"charlton"``) or 1 (2024, ``"charlton2024"``). Each runs on the demo's
#: pulse signal; the Charlton detectors need an integer rate
#: (:data:`INTEGER_RATE_PEAK_METHODS`).
PEAK_METHODS: dict[str, str] = {
    "elgendi": "elgendi",
    "elgendi2013": "elgendi",
    "msptd": "bishop",
    "bishop2018": "bishop",
    "bishop": "bishop",
    "msptdfast": "charlton",
    "msptdfastv2": "charlton",
    "charlton2025": "charlton",
    "charlton": "charlton",
    "msptdfastv1": "charlton2024",
    "charlton2024": "charlton2024",
}

#: The detectors NeuroKit2 can run only with the rate as an ``int`` (it sizes
#: their windows as ``win_len * sampling_rate`` and passes that to ``range``),
#: as it documents ``sampling_rate``. A whole rate is handed over as an
#: ``int``, and a rate with a fraction is refused by name.
INTEGER_RATE_PEAK_METHODS: frozenset[str] = frozenset({"charlton", "charlton2024"})

#: The long moving-average window of Elgendi's detector, in seconds
#: (NeuroKit2's ``beatwindow``), which sets the shortest signal it runs on:
#: ``rint(0.667 * fs)`` samples, 43 at 64 Hz.
ELGENDI_BEAT_WINDOW_S: float = 0.667

#: The analysis window of Charlton's detectors, in seconds (NeuroKit2's
#: ``win_durn``): a signal must be longer than it.
CHARLTON_WINDOW_S: dict[str, int] = {"charlton": 6, "charlton2024": 8}

#: The fewest samples Bishop's detector (MSPTD) runs on.
BISHOP_MIN_SAMPLES: int = 3

#: How the rate's peaks are corrected for artefacts. ``"kubios"`` is
#: NeuroKit2's ``ppg_peaks(correct_artifacts=True)`` correction
#: (:func:`kubios_correct`), applied per continuous stretch; ``"none"`` keeps
#: the detected train, for measuring what the correction is worth. A named
#: ``method=``, the house pattern for algorithm forks.
PEAK_CORRECTION_METHODS: tuple[str, ...] = ("kubios", "none")
DEFAULT_PEAK_CORRECTION: str = "kubios"

#: How a whole-sample peak is resolved to sub-sample position. ``"parabolic"``
#: fits a parabola through the apex and its two neighbours; ``"none"`` keeps the
#: integer index, which is what every value produced used.
#: A named ``method=`` rather than a parallel code path, the house pattern for
#: algorithm forks.
PEAK_REFINEMENT_METHODS: tuple[str, ...] = ("parabolic", "none")
DEFAULT_PEAK_REFINEMENT: str = "parabolic"

#: The Kubios beat-artefact corrector's settings (Lipponen & Tarvainen 2019), as
#: NeuroKit2's ``signal_fixpeaks(method="Kubios")`` defaults them: the two
#: decision-boundary constants ``c1``/``c2``, the threshold multiplier
#: ``alpha``, the 91-beat window of the time-varying threshold and the 11-beat
#: median filter, with the correction repeated while the artefact count falls
#: (``iterative``). Passed to NeuroKit2 **explicitly**, so the values that ran
#: are the values the quality record states, whatever a later NeuroKit2 defaults
#: them to; a test pins them against the installed library's defaults.
KUBIOS_SETTINGS: dict = {
    "iterative": True,
    "c1": 0.13,
    "c2": 0.17,
    "alpha": 5.2,
    "window_width": 91,
    "medfilt_order": 11,
}

#: The artefact classes the Kubios corrector reports, by NeuroKit2's names.
KUBIOS_ARTEFACT_CLASSES: tuple[str, ...] = ("ectopic", "missed", "extra", "longshort")

#: Fewest beats the corrector is given. A shorter train passes through
#: unchanged: Kubios judges each beat against its neighbours' running
#: statistics, and three beats give it none to go on.
MIN_CORRECTABLE_BEATS: int = 4


def check_hr_range_bpm(hr_range_bpm) -> tuple[float, float]:
    """Refuse a range of plausible pulse rates that is not ``0 < lowest < highest``, both finite.

    One definition for the rate (:func:`detect_beats`) and the pulse-rate
    variability (``prv.summarise_episode``): a bound of 0 makes the longest
    plausible beat interval infinite (60 / 0), and a reversed range keeps no
    rate at all.

    Returns
    -------
    tuple of (float, float)
        The two bounds, as floats.

    Raises
    ------
    TypeError
        If ``hr_range_bpm`` is not a sequence, or a bound is not a number.
    ValueError
        If it does not hold two bounds, a bound is not finite, or the range is
        not ``0 < lowest < highest`` (``sensors.checks.check_ordered_pair``).
    """
    return checks.check_ordered_pair(
        "hr_range_bpm", hr_range_bpm, unit="beats per minute", lowest_above=0.0,
        why="a lowest rate of 0 makes the longest plausible beat interval infinite, and a reversed range keeps "
        "no rate at all",
    )


def _method(name: str, value, known) -> str:
    """``value`` lower-cased, as NeuroKit2 reads it; refused unless it is in ``known``."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a method name (a str), got {value!r}")
    key = value.lower()
    if key not in known:
        raise ValueError(f"{name} must be one of {sorted(known)} (case aside), got {value!r}")
    return key


def library_rate(fs: float, *, method: str, needs_integer: bool):
    """The rate to hand NeuroKit2: ``fs`` as it is, or an ``int`` for a method that needs one.

    NeuroKit2 documents ``sampling_rate`` as an ``int``. Most of its methods
    take a float, and a float is passed to them unchanged; the few that need
    an ``int`` get one when the rate is a whole number, as a rate read from
    the times of the samples is (``64.0``).

    Raises
    ------
    ValueError
        If ``needs_integer`` and ``fs`` is not a whole number.
    """
    if not needs_integer:
        return fs
    if not float(fs).is_integer():
        raise ValueError(
            f"{method} needs a whole-number sampling rate, as NeuroKit2 takes it; got fs={fs!r}"
        )
    return int(fs)


def check_settings(
    *,
    fs: float | None = None,
    clean_method: str = DEFAULT_CLEAN_METHOD,
    peak_method: str = DEFAULT_PEAK_METHOD,
    hr_range_bpm: tuple[float, float] = DEFAULT_HR_RANGE_BPM,
    peak_refinement: str = DEFAULT_PEAK_REFINEMENT,
    peak_correction: str = DEFAULT_PEAK_CORRECTION,
) -> None:
    """Refuse a setting :func:`detect_beats` would refuse or mishandle, whatever the signal.

    The settings are :func:`detect_beats`', with its names and defaults; it
    runs first there. ``fs`` may be ``None`` while the rate is not yet known
    (``sensors.bvp.check_settings``, before the rate is read from the times):
    the checks that need it then wait for :func:`detect_beats`.

    Raises
    ------
    TypeError
        If ``fs`` is not a number, or a method name is not a ``str``; if
        ``hr_range_bpm`` is not a pair of numbers.
    ValueError
        If ``fs`` is not positive and finite, or is not above twice the
        upper edge of the ``clean_method`` filter (16 Hz for the default,
        whose edge is 8 Hz), or is not a whole number with a Charlton
        detector; if a method name is not one of :data:`CLEAN_METHODS`,
        :data:`PEAK_METHODS`, :data:`PEAK_REFINEMENT_METHODS` or
        :data:`PEAK_CORRECTION_METHODS`; if ``hr_range_bpm`` is not
        ``0 < lowest < highest`` (:func:`check_hr_range_bpm`).
    """
    clean = _method("clean_method", clean_method, CLEAN_METHODS)
    peaks = _method("peak_method", peak_method, PEAK_METHODS)
    if peak_refinement not in PEAK_REFINEMENT_METHODS:
        raise ValueError(
            f"peak_refinement must be one of {PEAK_REFINEMENT_METHODS}, got {peak_refinement!r}"
        )
    if peak_correction not in PEAK_CORRECTION_METHODS:
        raise ValueError(
            f"peak_correction must be one of {PEAK_CORRECTION_METHODS}, got {peak_correction!r}"
        )
    check_hr_range_bpm(hr_range_bpm)
    if fs is None:
        return
    rate = checks.check_number("fs", fs)
    if not rate > 0:
        raise ValueError(f"fs must be positive, got {fs!r}")
    edge_hz = CLEAN_METHODS[clean][0]
    if edge_hz is not None and not rate > 2.0 * edge_hz:
        raise ValueError(
            f"fs={fs!r} is too low for clean_method {clean_method!r}: its filter keeps what "
            f"changes up to {edge_hz:g} times a second, which needs a sampling rate above "
            f"{2.0 * edge_hz:g} Hz"
        )
    library_rate(
        rate, method=f"peak_method {peak_method!r}",
        needs_integer=PEAK_METHODS[peaks] in INTEGER_RATE_PEAK_METHODS,
    )


def shortest_signal(fs: float, *, clean_method: str, peak_method: str) -> int:
    """The fewest samples :func:`detect_beats` runs on with these methods, at ``fs``.

    The larger of what the filter needs (:data:`CLEAN_METHODS`) and what the
    detector needs: Elgendi's long window (:data:`ELGENDI_BEAT_WINDOW_S`,
    43 samples at 64 Hz), more than Charlton's window
    (:data:`CHARLTON_WINDOW_S`), or :data:`BISHOP_MIN_SAMPLES`. The method
    names are taken as already checked (:func:`check_settings`).
    """
    detector = PEAK_METHODS[peak_method.lower()]
    if detector == "elgendi":
        needed = int(np.rint(ELGENDI_BEAT_WINDOW_S * fs))
    elif detector == "bishop":
        needed = BISHOP_MIN_SAMPLES
    else:
        needed = int(np.floor(CHARLTON_WINDOW_S[detector] * fs)) + 1
    return max(needed, CLEAN_METHODS[clean_method.lower()][1])


def _check_signal(values: np.ndarray, *, fs: float, clean_method: str, peak_method: str) -> None:
    """Refuse a signal :func:`detect_beats` cannot work on, before the work.

    An empty signal passes (it gives no peaks). Missing values (``NaN``) are
    NeuroKit2's to fill, but a signal of nothing else cannot be filled; an
    infinite value would spread through the filter and leave no peak in the
    whole signal.
    """
    if values.size == 0:
        return
    missing = np.isnan(values)
    if missing.all():
        raise ValueError(f"every one of the {values.size} values of bvp is missing (NaN)")
    infinite = int(np.isinf(values).sum())
    if infinite:
        raise ValueError(
            f"bvp holds {infinite} infinite value(s) of {values.size}; a missing reading must "
            "be NaN"
        )
    least = shortest_signal(fs, clean_method=clean_method, peak_method=peak_method)
    if values.size < least:
        raise ValueError(
            f"bvp holds {values.size} samples ({values.size / fs:.3g} s at {fs:g} Hz), too few for "
            f"clean_method {clean_method!r} and peak_method {peak_method!r}, which need at least "
            f"{least} ({least / fs:.3g} s)"
        )


def kubios_correct(peaks, *, sampling_rate: float) -> dict:
    """Kubios-correct one continuous train of peak positions, and name what it flagged.

    Wraps ``neurokit2.signal_fixpeaks(method="Kubios")`` -- Lipponen & Tarvainen's
    (2019) published method, in NeuroKit2's implementation -- rather than
    hand-rolling a threshold rule. The one definition of the Kubios
    call, shared by the rate (``detect_beats``, at the signal's own rate)
    and by PRV (``prv.correct_beats``, at a virtual 1000 Hz).

    Parameters
    ----------
    peaks : array-like of int
        Peak positions in samples of ``sampling_rate``, ascending, from **one
        continuous stretch** of signal: an interval across a recording hole is
        no beat interval, and the corrector would read it as one.
    sampling_rate : float
        The rate the positions count samples of.

    Returns
    -------
    dict
        ``peaks``
            The corrected train, ``int64`` sample positions. The correction is
            NeuroKit2's as it applies it: repeated while the artefact count
            falls (``KUBIOS_SETTINGS["iterative"]``). Beats it moves or inserts
            are interpolated between their neighbours and land on whole
            samples (NeuroKit2 truncates them); the rounding here only fixes
            the dtype.
        ``flagged``
            Sorted indices into the **input** train of the beats the **first**
            pass flagged, any class. These are the beats found artefactual in
            the train as detected, which is what an artefact budget counts.

    Notes
    -----
    Why two calls. NeuroKit2's iterative loop (``_signal_fixpeaks_kubios``)
    replaces its artefact lists with each later pass's, found on an already
    corrected train with beats inserted or removed, and returns only the last
    accepted pass's -- an empty dict when the second pass finds nothing left.
    So the flags of the original train come from a second, non-iterative call
    (``iterative=False``), whose lists are exactly the first pass's; the
    corrected train comes from the iterative call. The lists the iterative
    call returns can be shorter than the first pass's, or empty, though the
    first pass flagged beats.
    """
    import neurokit2 as nk

    train = np.asarray(peaks)
    if train.size < MIN_CORRECTABLE_BEATS:
        return {
            "peaks": np.rint(np.asarray(train, dtype=float)).astype(np.int64),
            "flagged": np.zeros(0, dtype=int),
        }

    first, _ = nk.signal_fixpeaks(
        train, sampling_rate=sampling_rate, method="Kubios", **{**KUBIOS_SETTINGS, "iterative": False}
    )
    _, corrected = nk.signal_fixpeaks(
        train, sampling_rate=sampling_rate, method="Kubios", **KUBIOS_SETTINGS
    )
    flagged = sorted(
        {
            int(i)
            for key in KUBIOS_ARTEFACT_CLASSES
            for i in np.asarray(first.get(key, []), dtype=int).ravel()
            if 0 <= int(i) < train.size
        }
    )
    return {
        "peaks": np.rint(np.asarray(corrected, dtype=float)).astype(np.int64),
        "flagged": np.asarray(flagged, dtype=int),
    }


def refine_peaks(signal, peaks, *, method: str = DEFAULT_PEAK_REFINEMENT):
    """Resolve whole-sample peak positions to sub-sample ones.

    Parameters
    ----------
    signal : array-like of float
        The signal the peaks were found in -- the *cleaned* one, since the
        apex of a filtered pulse wave is what the parabola should follow.
    peaks : array-like of int
        Whole-sample peak indices.
    method : {"parabolic", "none"}, optional
        ``"parabolic"`` (default) fits ``y = ax^2 + bx + c`` through each apex
        and its immediate neighbours and returns the vertex. ``"none"`` returns
        the input as floats, for
        measuring what the refinement is worth.

    Returns
    -------
    numpy.ndarray of float
        Sub-sample peak positions, same length as ``peaks``.

    Raises
    ------
    ValueError
        If ``method`` is not one of :data:`PEAK_REFINEMENT_METHODS`.

    Notes
    -----
    **Why this exists.** At an E4's 64 Hz one sample is 15.6 ms, and a peak
    rounded to the nearest sample carries up to +-7.8 ms of timing error. That
    is harmless for a mean rate and *not* harmless for RMSSD -- see this
    module's docstring for the inflation it adds.

    **Its known weakness.** A PPG systolic peak is broad, so its apex is less
    sharply defined than an ECG R-wave and a three-point parabola has less to
    grip. The vertex offset is therefore clamped to +-0.5 samples: a parabola
    through a near-flat apex can put the vertex far outside the bracket, and a
    peak that moves further than half a sample has been mislocated rather than
    refined. A flat or non-concave triplet keeps the integer index.
    """
    if method not in PEAK_REFINEMENT_METHODS:
        raise ValueError(
            f"method must be one of {PEAK_REFINEMENT_METHODS}, got {method!r}"
        )
    positions = np.asarray(peaks, dtype=float)
    if method == "none" or positions.size == 0:
        return positions

    values = np.asarray(signal, dtype=float)
    index = positions.astype(int)
    # Only interior peaks have both neighbours; an apex at either end keeps its
    # integer position rather than being extrapolated from one side.
    interior = (index > 0) & (index < values.size - 1)
    if not interior.any():
        return positions

    centre = index[interior]
    left, apex, right = values[centre - 1], values[centre], values[centre + 1]
    curvature = left - 2.0 * apex + right
    with np.errstate(divide="ignore", invalid="ignore"):
        offset = 0.5 * (left - right) / curvature
    # Concave-down and inside the bracket, or the triplet does not describe a
    # peak and the integer index is the honest answer.
    usable = np.isfinite(offset) & (curvature < 0) & (np.abs(offset) <= 0.5)
    positions[np.flatnonzero(interior)[usable]] = centre[usable] + offset[usable]
    return positions


def detect_beats(
    bvp,
    *,
    fs: float,
    clean_method: str = DEFAULT_CLEAN_METHOD,
    peak_method: str = DEFAULT_PEAK_METHOD,
    hr_range_bpm: tuple[float, float] = DEFAULT_HR_RANGE_BPM,
    peak_refinement: str = DEFAULT_PEAK_REFINEMENT,
    peak_correction: str = DEFAULT_PEAK_CORRECTION,
    breaks=None,
) -> dict:
    """Find the pulse peaks in a pulse-wave signal, and the pulse rate at each.

    A wrist device reads the pulse with light. Each heartbeat sends a wave of
    blood under the skin, and the device records how the blood volume rises
    and falls: the *blood volume pulse* (BVP), a technique called
    photoplethysmography (PPG). This function finds the top of each wave, its
    *systolic peak*, which marks one beat of the pulse. It then corrects the
    series of peaks for artefacts (a beat that was missed, found twice or
    misplaced), and turns the time between each peak and the one before it
    into a pulse rate, in beats per minute.

    Use it when you hold a pulse-wave signal and want its beats. To go from
    a recording to the pulse rate of each minute and the pulse-rate
    variability of each night in one call, use ``epoch_session``, which runs
    this function first.

    The steps, in order:

    1. **Clean.** A band-pass filter keeps what changes between 0.5 and 8
       times a second, where a pulse wave lies, and removes slow drift and
       fast noise. It is NeuroKit2's ``ppg_clean`` with its default method:
       a second-order Butterworth filter, run forwards and backwards so
       that it does not shift the peaks in time.
    2. **Detect.** The peaks are found by the method of Elgendi et al.
       (2013), which is NeuroKit2's ``ppg_peaks`` with its default method
       and settings. The cleaned signal is squared where it is positive. A
       pulse wave is wherever the average of that over a short window
       (0.111 seconds) rises above its average over a long one (0.667
       seconds) by a margin. The peak is the most prominent maximum of the
       cleaned signal inside the wave, and a peak closer than about 0.3
       seconds to the previous one is dropped.
    3. **Correct.** The detected peaks are corrected by the method of
       Lipponen and Tarvainen (2019), which NeuroKit2 calls Kubios
       (``signal_fixpeaks(method="Kubios")``, with NeuroKit2's default
       settings). It compares each interval between beats with those around
       it: a beat that should not be there is removed, a missing one is put
       back halfway between its neighbours, and a misplaced one is moved
       there. The correction is repeated for as long as each pass finds
       fewer artefacts than the one before. A series of fewer than four
       peaks is left as it is.
    4. **Rate.** Each interval between two successive corrected peaks gives
       a pulse rate, 60 divided by the interval in seconds, placed at the
       peak that ends the interval. A rate outside ``hr_range_bpm`` is
       discarded and counted. This step is RISE UP's own.
    5. **Locate between samples.** Each detected peak is also placed between
       samples, at the top of a parabola fitted through the peak's sample
       and its two neighbours in the cleaned signal. This is RISE UP's own
       step, the usual three-point interpolation of a peak; pulse-rate
       variability needs it and the pulse rate does not (see
       ``peak_refinement``).

    One setting departs from NeuroKit2's defaults. Its ``ppg_peaks`` leaves
    the correction of step 3 off unless asked (``correct_artifacts=True``),
    and RISE UP applies it by default. A missed beat doubles an interval and
    halves its rate, and half of 70 beats per minute is 35, still a
    plausible rate: only a method that compares each beat with its
    neighbours can catch it. On a recording with no hole, the corrected
    peaks are exactly those of ``ppg_peaks(correct_artifacts=True)``.

    The function needs NeuroKit2, which comes with the ``e4`` extra:
    ``pip install "riseup[e4]"``. It checks its settings, then the signal,
    before any of the steps, and refuses what they cannot serve by name
    (see Raises).

    Parameters
    ----------
    bvp : array-like of float
        The pulse-wave signal, one value per sample, evenly sampled at
        ``fs``. It is in the device's own units: with the default filter,
        its scale and its offset do not matter (without the filter,
        ``clean_method="none"``, its offset does). It must be the right way
        up, with the systolic peaks as its maxima: on an inverted signal
        the function finds the troughs of the waves instead. A missing
        reading is ``NaN`` (see Warns); an infinite value is refused, since
        the filter would spread it over the whole signal and leave no peak.
        It must hold at least as many samples as the filter and the
        detector need: 0.667 seconds, 43 samples at 64 Hz, with the default
        methods. Give the recording whole, not in pieces (see the Notes).
    fs : float
        The sampling rate, in samples per second (Hz): 64 on an Empatica E4.
        It must be above twice the upper edge of the filter of step 1:
        above 16 for the default filter, which keeps what changes up to 8
        times a second.
    clean_method : str, default "elgendi"
        The filter of step 1, a method name of NeuroKit2's ``ppg_clean``,
        case aside. ``"elgendi"`` (also ``"elgendi2013"``) is the 0.5 to
        8 Hz band-pass filter described above, and ``"none"`` skips the
        filter. NeuroKit2's others are ``"langevin2021"`` (0.7 to 3.5 Hz,
        a rate above 7), ``"goda2024"`` (0.5 to 12 Hz, a rate above 24)
        and ``"nabian2018"`` (up to 40 Hz, a rate above 80). Any other
        name is refused. RISE UP's commands use the default.
    peak_method : str, default "elgendi"
        The detector of step 2, a method name of NeuroKit2's ``ppg_peaks``,
        case aside: ``"elgendi"`` (also ``"elgendi2013"``); ``"bishop"``
        (Bishop and Ercole 2018, also ``"bishop2018"`` or ``"msptd"``),
        whose time grows much faster than the signal's length (about four
        minutes for fifteen minutes of signal on an Apple M4 Pro);
        ``"charlton"`` (also ``"charlton2025"``, ``"msptdfast"`` or
        ``"msptdfastv2"``) or ``"charlton2024"`` (also ``"msptdfastv1"``),
        Charlton et al.'s faster versions, which need more than 6 or 8
        seconds of signal and a whole-number rate (a whole ``fs`` such as
        64.0 is passed as an ``int``, and one with a fraction is refused).
        Any other name is refused. RISE UP's commands use the default.
    hr_range_bpm : tuple of (float, float), default (30.0, 200.0)
        The lowest and the highest plausible pulse rate, in beats per
        minute; the lowest above 0 and below the highest, both finite. A
        rate outside them is left out of ``rate_bpm`` and counted
        in ``n_implausible``; a rate equal to a bound is kept. The range
        changes ``beat_index``, ``rate_bpm`` and ``n_implausible``, and
        nothing else. The default is the range of beat intervals that the
        hrv-analysis library takes as plausible by default (300 to 2000
        milliseconds, in its ``remove_outliers``). It removes gross
        failures only: a halved or doubled rate often stays inside it,
        which is why step 3 exists. With the default detector the upper
        bound seldom acts: detected peaks are always more than 0.3 seconds
        apart (under 200 beats per minute), so only peaks that step 3 added
        or moved can be closer.
    peak_refinement : str, default "parabolic"
        How ``peak_index_refined`` is computed, ``"parabolic"`` or
        ``"none"``; it changes nothing else. ``"parabolic"`` is step 5; a
        peak whose three samples do not curve downwards, such as one on a
        flat top, keeps its whole-sample position. ``"none"`` returns the
        detected peaks on whole samples, as floats. The reason for the
        step is the sampling rate: at 64 Hz one sample lasts 15.6
        milliseconds, and rounding every peak to a whole sample adds a
        timing error to every beat. The error averages out of a mean pulse
        rate, but it inflates a measure of variability. The usual one,
        RMSSD (the root mean square of the differences between successive
        beat intervals), gains on average the sample interval divided by
        the square root of 2, about 11 milliseconds at 64 Hz. The two add
        in quadrature, which means that the reading is the square root of
        the sum of their squares: a true 30 milliseconds reads as about
        32, and a true 10 as about 15.
    peak_correction : str, default "kubios"
        How the peaks are corrected before the rate is computed,
        ``"kubios"`` or ``"none"``. ``"kubios"`` is step 3. With
        ``"none"`` the detected peaks are used as they are:
        ``peak_index_corrected`` equals ``peak_index`` and ``n_flagged``
        is 0. It changes ``peak_index_corrected``, ``beat_index``,
        ``rate_bpm`` and the counts ``n_flagged``, ``n_implausible`` and
        ``n_across_breaks``, and never ``peak_index`` or
        ``peak_index_refined``.
    breaks : array-like of int, optional
        Where the recording has holes: for a hole between sample ``i`` and
        sample ``i + 1``, the position ``i``. By default the recording is
        taken as continuous, as one session of an Empatica E4 is. Peaks are
        positions in the array, which do not show a hole, so the interval
        between the last peak before a thirty-minute hole and the first
        peak after it would look like an ordinary beat. With ``breaks``,
        that interval gives no rate (it is counted in ``n_across_breaks``),
        and step 3 corrects the peaks of each stretch between holes on
        their own. Steps 1 and 2 still run over the whole signal.

    Returns
    -------
    dict
        Ten entries. Every position is a sample index into ``bvp``, counted
        from 0. On a recording with no hole, a position divided by ``fs``
        is the time in seconds since the first sample. On a recording with
        holes it is not: read the time of a position from the times of the
        samples, interpolating for a position between two samples
        (``numpy.interp(position, numpy.arange(len(sample_time_s)),
        sample_time_s)``), as ``epoch_session`` does.

        - ``peak_index`` (array of int): the peaks as detected in step 2,
          on whole samples, before any correction.
        - ``peak_index_refined`` (array of float, as long as
          ``peak_index``): the same detected peaks, placed between samples
          by step 5. They are not corrected for artefacts. Pulse-rate
          variability is computed from these.
        - ``peak_index_corrected`` (array of int): the peaks after the
          correction of step 3, on whole samples. It can hold more or
          fewer peaks than ``peak_index``. The rate is computed from
          these.
        - ``beat_index`` (array of int): for each rate that was kept, the
          corrected peak that ends its interval.
        - ``rate_bpm`` (array of float, as long as ``beat_index``): the
          pulse rate at each of those peaks, in beats per minute.
        - ``n_peaks`` (int): the number of detected peaks.
        - ``n_flagged`` (int): the number of detected peaks that the
          first pass of the correction judged to be artefacts.
        - ``n_implausible`` (int): the number of intervals between
          corrected peaks, not across a hole, whose rate fell outside
          ``hr_range_bpm``.
        - ``n_across_breaks`` (int): the number of intervals between
          corrected peaks that span a hole. They give no rate, whatever
          their length.
        - ``cleaned`` (array of float, as long as ``bvp``): the filtered
          signal of step 1, in which the peaks were found.

        A signal with no pulse wave in it, such as a flat one, gives no
        peaks: that is a result, not an error. With fewer than two peaks
        there is no interval, so ``beat_index`` and ``rate_bpm`` are empty.
        An empty ``bvp`` gives empty arrays and counts of 0.

    Raises
    ------
    ValueError
        Before the signal is read, for a setting the steps cannot serve:
        if ``fs`` is not positive and finite, or is not above twice the
        upper edge of the filter (16 for the default); if ``clean_method``
        or ``peak_method`` is not one of the names above, or
        ``peak_correction`` or ``peak_refinement`` not one of its two
        values; if a bound of ``hr_range_bpm`` is not finite, or the range
        is not ``0 < lowest < highest``; if a Charlton detector is given a
        rate that is not a whole number. Then, before step 1: if every
        value of the signal is missing (``NaN``); if a value is infinite;
        if the signal holds values but fewer than the filter and the
        detector need (with the default methods, 0.667 seconds of signal,
        the long window of step 2: 43 samples at 64 Hz).
    TypeError
        If ``fs`` or a bound of ``hr_range_bpm`` is not a number, or a
        method name is not a ``str``.
    ImportError
        If NeuroKit2 is not installed.

    Warns
    -----
    NeuroKitWarning
        When the signal holds missing values (``NaN``). NeuroKit2 fills
        each with the last value before it (at the start of the signal,
        with the first value after it) and then filters the signal. A
        signal with nothing but missing values cannot be filled, and is
        refused.

    See Also
    --------
    - ``riseup.preprocessing.sensors.bvp.epoch_session``: the whole pulse
      chain on one recording session: this function, then the quality of
      the signal, the pulse rate of each epoch and the pulse-rate
      variability of each night.
    - ``riseup.preprocessing.sensors.bvp.summarise_episode``: one night's
      pulse-rate variability, from ``peak_index_refined``.

    Notes
    -----
    Give the function a recording whole. The margin of step 2 is set from
    the whole signal it is given (2 % of the mean of the squared signal),
    and the filter needs signal on both sides of a sample, so the peaks
    found in a stretch can differ when the stretch is processed alone.
    Where the recording has holes, pass the whole signal and name the holes
    in ``breaks``.

    The pulse rate and the pulse-rate variability read different entries.
    For the rate, use ``rate_bpm`` with ``beat_index``. For variability,
    pass ``peak_index_refined`` on, uncorrected: ``summarise_episode``
    corrects the peaks itself, on a millisecond grid, and correcting them
    twice would not be the same method.

    References
    ----------
    The methods:

    - Elgendi M, Norton I, Brearley M, Abbott D, Schuurmans D (2013)
      Systolic peak detection in acceleration photoplethysmograms measured
      from emergency responders in tropical conditions. *PLoS One*
      8(10):e76585. doi:10.1371/journal.pone.0076585.
    - Lipponen JA, Tarvainen MP (2019) A robust algorithm for heart rate
      variability time series artefact correction using novel beat
      classification. *J Med Eng Technol* 43:173–181.
      doi:10.1080/03091902.2019.1640306.

    The library that implements them:

    - Makowski D et al. (2021) NeuroKit2: a Python toolbox for
      neurophysiological signal processing. *Behav Res Methods*
      53:1689–1696. doi:10.3758/s13428-020-01516-y.

    Examples
    --------
    The examples read the pulse-wave file of a demo dataset: four invented
    people, each wearing an Empatica E4 for two nights. Make it first, in a
    terminal:

    ```bash
    python -m riseup.run.demo --data-root riseup-demo-sessions --kind sessions --participants 4
    ```

    An E4 file's first row is the time the recording started, its second
    row the sampling rate, and the samples follow, one per row. Read
    fifteen minutes of the first night, starting five hours into the
    recording, at 1 am:

    >>> import numpy as np
    >>> path = "riseup-demo-sessions/sourcedata/sub-demo-001/ses-01/wearable/bvp.csv"
    >>> start, fs = np.loadtxt(path, max_rows=2)
    >>> skip = int(5 * 3600 * fs)
    >>> bvp = np.loadtxt(path, skiprows=2 + skip, max_rows=int(15 * 60 * fs))
    >>> float(fs), bvp.shape
    (64.0, (57600,))

    Find the beats:

    >>> from riseup.preprocessing.sensors.bvp import detect_beats
    >>> beats = detect_beats(bvp, fs=fs)
    >>> sorted(beats)
    ['beat_index', 'cleaned', 'n_across_breaks', 'n_flagged', 'n_implausible',
     'n_peaks', 'peak_index', 'peak_index_corrected', 'peak_index_refined',
     'rate_bpm']
    >>> beats["n_peaks"], beats["n_implausible"]
    (864, 0)

    The first peaks, as detected and placed between samples, and the pulse
    rate at the peaks that end the first intervals:

    >>> beats["peak_index"][:4]
    array([ 22,  89, 156, 222])
    >>> beats["peak_index_refined"][:4].round(2)
    array([ 21.81,  88.53, 155.77, 221.54])
    >>> beats["beat_index"][:3]
    array([ 89, 156, 222])
    >>> beats["rate_bpm"][:3].round(1)
    array([57.3, 57.3, 58.2])
    >>> round(float(beats["rate_bpm"].mean()), 1)
    57.6
    """
    check_settings(
        fs=fs,
        clean_method=clean_method,
        peak_method=peak_method,
        hr_range_bpm=hr_range_bpm,
        peak_refinement=peak_refinement,
        peak_correction=peak_correction,
    )
    values = np.asarray(bvp, dtype=float)
    _check_signal(values, fs=fs, clean_method=clean_method, peak_method=peak_method)
    import neurokit2 as nk

    if values.size == 0:
        return _no_rate(values, np.zeros(0, dtype=int), np.zeros(0, dtype=int), 0,
                        refined=np.zeros(0, dtype=float))

    cleaned = nk.ppg_clean(values, sampling_rate=fs, method=clean_method)
    detector_rate = library_rate(
        fs, method=f"peak_method {peak_method!r}",
        needs_integer=PEAK_METHODS[peak_method.lower()] in INTEGER_RATE_PEAK_METHODS,
    )
    try:
        _, info = nk.ppg_peaks(cleaned, sampling_rate=detector_rate, method=peak_method)
        peaks = np.asarray(info.get("PPG_Peaks", []), dtype=int)
    except IndexError:
        # NeuroKit does not handle a span with no detectable pulse wave: with
        # no wave starts, `ppg_findpeaks` reaches `end_waves[end_waves >
        # beg_waves[0]]` on an empty array and raises. A pulseless span is
        # entirely ordinary in real wrist PPG -- the band off the wrist, or
        # pressed flat -- so letting this propagate would kill a participant
        # partway through a cohort run over a stretch of signal that simply has
        # no beats in it. No peaks is the correct answer, and it flows through
        # to a null `hr_avg` rather than to a fabricated rate.
        peaks = np.zeros(0, dtype=int)
    refined = refine_peaks(cleaned, peaks, method=peak_refinement)

    breaks_at = (
        np.zeros(0, dtype=int) if breaks is None else np.unique(np.asarray(breaks, dtype=int))
    )
    # Which continuous stretch each peak lies in: a break at i separates
    # samples i and i + 1, so a peak at i is the last of its stretch.
    stretch = np.searchsorted(breaks_at, peaks, side="left")
    # The correction is NeuroKit2's `ppg_peaks(correct_artifacts=True)`: that
    # call runs `signal_fixpeaks(method="Kubios")` on the detected peaks at the
    # signal's rate, which `kubios_correct` does with the same settings, so on
    # a recording with no break the corrected train is the one `ppg_peaks`
    # returns (a test pins it), and the detected peaks it keeps as
    # `PPG_Peaks_Uncorrected` are `peak_index` here. Where the recording
    # breaks, the correction runs on each continuous stretch's peaks
    # separately: the corrector judges each beat against its neighbours'
    # intervals, and the interval across a hole is not one.
    corrected, n_flagged = peaks, 0
    if peak_correction == "kubios" and peaks.size:
        parts = [kubios_correct(peaks[stretch == k], sampling_rate=fs) for k in np.unique(stretch)]
        corrected = np.concatenate([part["peaks"] for part in parts])
        n_flagged = int(sum(part["flagged"].size for part in parts))

    if corrected.size < 2:
        return _no_rate(cleaned, peaks, corrected, n_flagged, refined=refined)

    # Beat-to-beat intervals, in seconds, then the rate each implies. The rate
    # belongs to the interval, so it is attributed to the CLOSING beat: that
    # keeps every rate inside the span it was measured over, which matters at an
    # epoch boundary. Whole-sample peaks: refining would change `hr_avg` for no
    # gain, since a mean rate is unbiased under zero-mean jitter.
    intervals_s = np.diff(corrected) / fs
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = 60.0 / intervals_s
    in_range = np.isfinite(rate) & (rate >= hr_range_bpm[0]) & (rate <= hr_range_bpm[1])
    position = np.searchsorted(breaks_at, corrected, side="left")
    across = position[1:] != position[:-1]
    kept = in_range & ~across

    return {
        "beat_index": corrected[1:][kept],
        "rate_bpm": rate[kept],
        "n_peaks": int(peaks.size),
        # Kept as a quality signal: how many intervals the range rejected.
        "n_implausible": int((~in_range & ~across).sum()),
        "n_across_breaks": int(across.sum()),
        "n_flagged": n_flagged,
        # Returned so the quality pass does not repeat the filtering.
        "cleaned": cleaned,
        # Every detected peak, uncorrected and before the plausibility filter:
        # what `ppg_quality` needs to build its template.
        "peak_index": peaks,
        "peak_index_corrected": corrected,
        "peak_index_refined": refined,
    }


def _no_rate(cleaned, peaks, corrected, n_flagged, *, refined) -> dict:
    """``detect_beats``' result when fewer than two peaks leave no interval."""
    return {
        "beat_index": np.zeros(0, dtype=int),
        "rate_bpm": np.zeros(0, dtype=float),
        "n_peaks": int(peaks.size),
        "n_implausible": 0,
        "n_across_breaks": 0,
        "n_flagged": int(n_flagged),
        "cleaned": cleaned,
        "peak_index": peaks,
        "peak_index_corrected": np.asarray(corrected, dtype=int),
        "peak_index_refined": refined,
    }
