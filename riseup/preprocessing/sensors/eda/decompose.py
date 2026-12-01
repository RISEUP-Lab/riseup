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
be, which makes the SCR count depend on **how the signal was chunked**. On a
clean hour of E4 signal at ``amplitude_min=0.1``, passed a minute at a time,
the same hour gives **many times** the responses of one call -- a difference
from nothing but call structure, and it would have been invisible in
the output.

It also means the published minimum-amplitude standard of 0.05 microsiemens
cannot be expressed through that parameter at all.

**So**: ``amplitude_min=0.0``, then filter ``SCR_Amplitude`` in microsiemens
against :data:`DEFAULT_SCR_AMPLITUDE_MIN_US`. Verified chunk-independent on the
same hour -- the count moves by at most a response at a chunk boundary -- at a
response rate physiologically sensible for a resting adult.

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

import numpy as np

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
#: the recording-grain QC record beside ``scr_amplitude_min_us``.
DEFAULT_MAX_GAP_S: float | None = None

#: NeuroKit's tonic/phasic separation method. ``"highpass"`` is Biopac
#: Acqknowledge's, cheap and deterministic. ``"cvxEDA"`` needs ``cvxopt`` and is
#: orders of magnitude slower -- not a sane default for a cohort's thousands of hours of signal.
DEFAULT_PHASIC_METHOD: str = "highpass"

#: NeuroKit's peak-detection method. Exposed as a parameter per the house
#: pattern for algorithm forks (``nonwear.detect_wear(method=...)``).
DEFAULT_PEAK_METHOD: str = "neurokit"

#: The rate at or below which NeuroKit's default cleaner does nothing.
#: ``neurokit2.eda.eda_clean._eda_clean_neurokit`` (0.2.13) is a 3 Hz
#: low-pass and returns its input unchanged when ``sampling_rate <= 6`` -- a
#: 3 Hz cut-off is undefined at 4 Hz. So on the E4 every segment passes
#: through unfiltered, which is the right outcome; the call is skipped
#: explicitly and ``eda_cleaned`` on the result says which happened.
EDA_CLEAN_MIN_FS_HZ: float = 6.0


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
    minimum = int(np.ceil(min_segment_s * fs))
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
    """Detect skin conductance responses in the valid spans of an EDA signal.

    Parameters
    ----------
    eda : array-like of float
        EDA in microsiemens at its native rate.
    valid : array-like of bool, optional
        Per-sample validity mask. ``None`` treats every sample as valid, which
        is right for a synthetic fixture and wrong for real ambulatory signal.
    fs : float
        Sampling rate in Hz. Required.
    scr_amplitude_min_us : float, optional
        Absolute minimum response amplitude, microsiemens. Default
        :data:`DEFAULT_SCR_AMPLITUDE_MIN_US`.
    min_segment_s : float, optional
        Passed to :func:`contiguous_segments`.
    phasic_method, peak_method : str, optional
        NeuroKit backend names.
    breaks : array-like of int, optional
        Sample positions after which the time axis is discontinuous, as
        ``timebase.find_breaks``' ``index``. Passed to
        :func:`contiguous_segments`, which ends a segment at each one so no
        span is decomposed across a recording hole. ``None`` treats the samples
        as one uninterrupted series.

    Returns
    -------
    dict
        ``peak_index``
            Integer sample indices, into the **original** array, of each
            accepted response's peak.
        ``amplitude``
            Each response's amplitude in microsiemens.
        ``rise_time``, ``recovery_time``
            Seconds, as NeuroKit reports them. Carried even though no canonical
            column consumes them yet: they are what the interval-grain SCR rows
            will need -- one row per event in its own
            ``wearables/intervals/scr.parquet``, the type being a filename
            rather than an ``interval_type`` column -- and
            recomputing means re-reading the signal.
        ``analysable``
            Boolean array over the original samples, ``True`` inside a segment
            that was actually decomposed. This is what tells an epoch with no
            responses apart from an epoch that was never looked at.
        ``n_segments``, ``analysable_fraction``
            Segment count and the fraction of samples inside one.
        ``eda_cleaned``
            Whether NeuroKit's cleaner actually ran -- ``False`` at or below
            :data:`EDA_CLEAN_MIN_FS_HZ`, where it is a no-op and is not called.
    """
    import neurokit2 as nk

    values = np.asarray(eda, dtype=float)
    n = values.size
    flags = np.ones(n, dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    if flags.size != n:
        raise ValueError(f"valid has length {flags.size} against EDA's {n}")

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
        # called, so the QC record cannot present a step that never ran.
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
