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
the column is shared with vendor cohorts.

Three versions of the same peaks
--------------------------------

:func:`detect_beats` returns peak positions three times, and the difference
matters:

``peak_index``
    Whole samples, as NeuroKit's detector found them. What
    ``quality.pulse_quality`` templates against, what ``n_peaks`` counts and
    what ``bvp_quality_mean`` is shown beside.
``peak_index_corrected``
    The same train after NeuroKit2's Kubios artefact correction
    (:func:`kubios_correct`), still on whole samples. This is what the
    **rate** (``hr_avg``) is built from: a missed beat doubles an interval and
    halves its rate, and 30-220 bpm cannot tell a halved 70 bpm (35 bpm) from
    a slow heart; the corrector, judging each beat against its neighbours, can.
``peak_index_refined``
    The *detected* peaks at sub-sample resolution, by :func:`refine_peaks`.
    This is what **variability** must be built from; PRV corrects it itself
    (``prv.correct_beats``), at a resolution the whole-sample correction would
    discard, so it is never corrected twice.

An E4 samples BVP at 64 Hz, so one sample is 15.6 ms. Rounding a peak to the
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
at the low end, which is the depression-associated direction.

So the consumers deliberately read different columns, and ``hr_avg`` is
unchanged by the refinement -- a test pins that.

A recording hole
----------------

Detection runs on the whole array, holes and all: NeuroKit's Elgendi detector
sets its threshold from the mean squared amplitude of the array it is handed,
so cutting the array anywhere moves peaks everywhere (``sensors.bvp`` measures
it). But a beat interval whose span contains a recording break
(``timebase.find_breaks``) is no beat interval -- in sample indices the hole is
invisible and the interval looks ordinary (1.0 s across a 30-minute hole) -- so
the rate of every such interval is dropped and counted, and the Kubios
correction runs on each continuous stretch's peaks separately, never on an
interval across a hole.
"""

import numpy as np

#: Plausible instantaneous pulse rate, beats per minute: wide enough for a
#: trained athlete asleep and for vigorous exercise. Not a cited standard --
#: neither skdh nor NeuroKit publishes one -- so it is a parameter everywhere and
#: this is only the default. It catches gross failures, not a halved or doubled
#: rate: those fall outside only below 60 bpm or above 110 bpm (a missed beat
#: at 70 bpm reads 35), which is the Kubios correction's job (``detect_beats``).
#: And the upper bound never binds with the default detector: Elgendi's 0.3 s
#: minimum delay between peaks (NeuroKit2's ``mindelay``) caps detection at
#: 192 bpm at 64 Hz (a peak must lie more than 19 samples after the last, so
#: the shortest interval is 20 samples, 0.3125 s).
DEFAULT_HR_RANGE_BPM: tuple[float, float] = (30.0, 220.0)

#: NeuroKit cleaning and peak-detection backends: ``elgendi`` (Elgendi et al.
#: 2013) is NeuroKit2's own default for both. Cleaning is NeuroKit2's 0.5-8 Hz
#: Butterworth band-pass of order 2, applied forward and backward (zero phase).
#: Kept as NeuroKit2's default rather than benchmarked against the newer
#: detectors it also ships.
DEFAULT_CLEAN_METHOD: str = "elgendi"
DEFAULT_PEAK_METHOD: str = "elgendi"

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
#: are the values the QC record states, whatever a later NeuroKit2 defaults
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


def kubios_correct(peaks, *, sampling_rate: float) -> dict:
    """Kubios-correct one continuous train of peak positions, and name what it flagged.

    Wraps ``neurokit2.signal_fixpeaks(method="Kubios")`` -- Lipponen & Tarvainen
    (2019), the validated reference implementation -- rather than hand-rolling a
    threshold rule. The one definition of the Kubios
    call, shared by the rate (:func:`detect_beats`, at the signal's own rate)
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
    corrected train comes from the iterative call. On a night of E4 signal the
    first pass can flag many times as many beats as the last accepted pass
    reports.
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
    module's docstring for the measured inflation.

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
    """Find systolic peaks and the instantaneous rate each implies.

    Parameters
    ----------
    bvp : array-like of float
        The BVP signal in the device's own arbitrary units, the right way up
        (systolic peaks are its maxima). Amplitude scale is irrelevant here:
        peak detection is shape-based.
    fs : float
        Sampling rate in Hz. Required.
    clean_method, peak_method : str, optional
        NeuroKit backend names, exposed per the house pattern for algorithm
        forks.
    hr_range_bpm : tuple of float, optional
        Bounds outside which an instantaneous rate is discarded as
        artefactual. Default :data:`DEFAULT_HR_RANGE_BPM`.
    peak_refinement : {"parabolic", "none"}, optional
        How ``peak_index_refined`` is computed. Affects **only** that key --
        the rate below is built from whole-sample peaks either way, so
        ``hr_avg`` is unchanged by this parameter.
    peak_correction : {"kubios", "none"}, optional
        How the rate's peaks are corrected (:data:`PEAK_CORRECTION_METHODS`).
        Affects **only** the rate: ``beat_index``, ``rate_bpm`` and the counts
        beside them.
    breaks : array-like of int, optional
        Sample positions **after** which the recording is discontinuous, as
        ``timebase.find_breaks`` returns them in ``index``. ``None`` (default)
        means one continuous recording, as an E4 session is.

    Returns
    -------
    dict
        ``beat_index``
            Sample index of each **retained** beat of the corrected train --
            the second of each interval pair, since a rate is a property of the
            interval and is attributed to the beat that closes it.
        ``rate_bpm``
            The instantaneous rate at each retained beat.
        ``n_peaks``, ``n_implausible``
            How many peaks were detected, and how many intervals of the
            corrected train, within one continuous stretch, fell outside
            ``hr_range_bpm``. The second is a quality signal worth keeping:
            wrist PPG in free living produces a great many.
        ``n_across_breaks``
            Intervals of the corrected train whose span contains a recording
            break: dropped, whatever rate they imply.
        ``n_flagged``
            Beats the corrector's first pass flagged on the detected train.
        ``cleaned``
            The filtered signal, returned so the quality pass does not repeat
            the filtering.
        ``peak_index``
            Every detected peak, uncorrected and before the plausibility
            filter -- what ``ppg_quality`` needs to build its template.
        ``peak_index_corrected``
            The Kubios-corrected train the rate is built from, whole samples.
        ``peak_index_refined``
            The detected peaks at sub-sample resolution (:func:`refine_peaks`).
            **This is the one variability must be built from**; see the module
            docstring for the measured cost of using the integer index instead.

    Raises
    ------
    ValueError
        If ``fs`` is not positive or ``peak_correction`` is not one of
        :data:`PEAK_CORRECTION_METHODS`.

    Notes
    -----
    The correction is NeuroKit2's ``ppg_peaks(correct_artifacts=True)``:
    that call runs ``signal_fixpeaks(method="Kubios")`` on the detected peaks
    at the signal's rate, which :func:`kubios_correct` does with the same
    settings, so on a recording with no break the corrected train is the one
    ``ppg_peaks`` returns (a test pins it). The detected peaks it keeps as
    ``PPG_Peaks_Uncorrected`` are ``peak_index`` here. Where the recording
    breaks, the correction runs on each continuous stretch's peaks
    separately: the corrector judges each beat against its neighbours'
    intervals, and the interval across a hole is not one.
    """
    import neurokit2 as nk

    values = np.asarray(bvp, dtype=float)
    if fs <= 0:
        raise ValueError(f"fs must be positive, got {fs!r}")
    if peak_correction not in PEAK_CORRECTION_METHODS:
        raise ValueError(
            f"peak_correction must be one of {PEAK_CORRECTION_METHODS}, got {peak_correction!r}"
        )
    if values.size == 0:
        return _no_rate(values, np.zeros(0, dtype=int), np.zeros(0, dtype=int), 0,
                        refined=np.zeros(0, dtype=float))

    cleaned = nk.ppg_clean(values, sampling_rate=fs, method=clean_method)
    try:
        _, info = nk.ppg_peaks(cleaned, sampling_rate=fs, method=peak_method)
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
        "n_implausible": int((~in_range & ~across).sum()),
        "n_across_breaks": int(across.sum()),
        "n_flagged": n_flagged,
        "cleaned": cleaned,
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
