"""Beat train -> nocturnal pulse-rate variability, one summary per night.

Wraps NeuroKit2's HRV stack, imported lazily per the
``riseup[e4]`` extra. Produces the seven ``prv_*`` columns of the canonical
``intervals`` table; ``sensors_extraction._process_session`` attaches the result
to ``nightly`` and ``sensors/accelerometer/sleep_episodes.py`` carries it through.

PRV, not HRV
------------

These come from PPG pulse peaks, so they are **pulse**-rate variability. PRV
tracks ECG heart-rate variability well at rest and degrades with movement
(Schaefer & Vagedes 2013), which is half the reason this is confined to the
detected sleep episode. The other half is measured rather than argued: daytime
wrist PPG on an E4 scores a markedly lower mean pulse quality than at night.

What the numbers are
--------------------

Consecutive **non-overlapping** windows of ``window_length_s`` are tiled forward
from the episode's start; a trailing remainder shorter than one window is
dropped. An index is computed per window, and the **mean and sd across windows**
are what reach the row -- so ``prv_rmssd_sd`` is between-window dispersion
*within one night*, not a second variability index. The within-night trajectory
is deliberately discarded: recovering
it means re-reading the BVP, which is the expensive half.

Five minutes is the Task Force (1996) short-term standard and is the default,
but it is a **parameter** -- the package's design rules forbid a hardcoded
window length in a function body, and ``prv_window_length_s`` travels on the row because RMSSD
depends on it.

RMSSD is the load-bearing index (Shaffer & Ginsberg 2017: the recommended
time-domain measure for short recordings, and the most artefact-robust of the
family). SDNN over a 5-minute window is a *short-term* index and is **not** the
24 h SDNN most of the clinical literature reports. LF/HF is deliberately not
computed: contested as a "sympathovagal balance" index (Billman 2013, Heathers
2014) and the most fragile thing to derive from 64 Hz wrist PPG.

Absence is null, never zero
---------------------------

A night with no valid window returns null means and ``prv_n_windows_valid = 0``.
``0`` beats per minute is not a heart rate and ``0`` ms is not "no variability" --
the same rule ``epoching.epoch_bvp`` already follows. ``prv_n_windows_total``
rides beside ``_valid`` so a consumer can tell a genuinely low PRV from a night
where almost no usable pulse was seen.
"""

import numpy as np

from . import beats

#: The columns this module produces, in ``schema.SLEEP_EPISODE_COLUMNS`` order.
#: A test pins this against the schema so the two cannot drift.
PRV_CHANNELS: tuple[str, ...] = (
    "prv_rmssd_mean",
    "prv_rmssd_sd",
    "prv_sdnn_mean",
    "prv_sdnn_sd",
    "prv_n_windows_valid",
    "prv_n_windows_total",
    "prv_window_length_s",
)

#: Task Force (1996) short-term standard. A default, never a hardcoded value.
DEFAULT_WINDOW_LENGTH_S: int = 300

#: Fraction of a window's beats that may be flagged as artefactual before the
#: window is discarded. 5 % is the common working threshold in the HRV
#: literature; not a published standard, so it is a parameter everywhere.
DEFAULT_MAX_ARTEFACT_FRACTION: float = 0.05

#: Fraction of a window's *duration* that must be spanned by its beat train.
#: Guards the case artefact fraction cannot see: a window holding six clean
#: beats in its first thirty seconds and nothing after is not a 5-minute
#: measurement, however clean those six beats are.
DEFAULT_MIN_BEAT_COVERAGE: float = 0.8

#: Below this many beats an RMSSD is not worth reporting whatever the coverage.
DEFAULT_MIN_BEATS: int = 20

#: Plausible beat-to-beat interval, in bpm: **the same object** as
#: ``beats.DEFAULT_HR_RANGE_BPM``, since one bound governs both the rate and PRV
#: (``sensors.bvp.epoch_session`` passes its ``hr_range_bpm`` on to PRV).
#: **Not optional here.** ``detect_beats`` applies this filter before reporting a
#: *rate*, but PRV reads the unfiltered refined peaks -- it has to, because
#: dropping a beat silently welds its two neighbouring intervals into one. So the
#: filter is applied to the intervals instead, and an implausible one becomes a
#: gap rather than a value. An interval outside these bounds can be **many
#: minutes long** -- a stretch with no detectable pulse at all -- and that
#: single interval would multiply the session's RMSSD several-fold, which is
#: what happens when a gap is read as a beat.
DEFAULT_HR_RANGE_BPM: tuple[float, float] = beats.DEFAULT_HR_RANGE_BPM

#: Mean pulse-quality index a window must reach. Low pulse quality does not
#: merely add noise to RMSSD, it inflates it -- artefactual beats read as
#: variability -- so a stricter gate lowers and tightens the RMSSD it reports,
#: at the cost of the windows kept.
#:
#: Nocturnal RMSSD in healthy adults is roughly 20-60 ms, small beside the beat-timing
#: errors a moving wrist adds, so an ungated wrist-PPG PRV is dominated by artefact
#: rather than physiology. **0.9** trusts the value
#: over the yield,
#: with ``prv_n_windows_valid`` on the row to say what that cost. This is the one
#: threshold here that changes the *meaning* of the column rather than only its
#: yield, and it is recorded in the run's QC JSON for that reason.
DEFAULT_MIN_WINDOW_QUALITY: float = 0.9

#: Virtual sampling rate the artefact corrector runs at. NeuroKit's
#: ``signal_fixpeaks`` takes integer peak *indices*, so the refined float times
#: are expressed as whole samples of this rate: 1000 Hz is millisecond
#: resolution, the unit HRV is reported in. Rounding each beat to a grid of
#: step ``d`` adds independent uniform error of variance ``d**2 / 12`` per beat,
#: and a successive difference of intervals, ``t[k+2] - 2 t[k+1] + t[k]``,
#: carries six times that, so RMSSD gains ``sqrt(d**2 / 2)`` in quadrature:
#: **0.7 ms** at 1000 Hz, against **11.0 ms** at raw 64 Hz sample indices -- so
#: essentially all of the refinement survives.
CORRECTION_RATE_HZ: int = 1000


def episode_settings(overrides: dict | None = None) -> dict:
    """Every value-deciding setting of :func:`summarise_episode`, resolved.

    The defaults are this module's constants; ``overrides`` replaces any of
    them. What a caller passes on to :func:`summarise_episode`, and what a QC
    record states: every setting that decides which windows are kept or what
    their values are, so two stores can be compared from their records alone.

    Parameters
    ----------
    overrides : dict, optional
        Any of ``window_length_s``, ``min_beats``, ``min_beat_coverage``,
        ``max_artefact_fraction``, ``hr_range_bpm``, ``min_window_quality`` and
        ``correction_rate_hz``.

    Returns
    -------
    dict
        Those seven names with their resolved values.

    Raises
    ------
    TypeError
        For a name :func:`summarise_episode` does not take as a setting.
    """
    settings = {
        "window_length_s": DEFAULT_WINDOW_LENGTH_S,
        "min_beats": DEFAULT_MIN_BEATS,
        "min_beat_coverage": DEFAULT_MIN_BEAT_COVERAGE,
        "max_artefact_fraction": DEFAULT_MAX_ARTEFACT_FRACTION,
        "hr_range_bpm": DEFAULT_HR_RANGE_BPM,
        "min_window_quality": DEFAULT_MIN_WINDOW_QUALITY,
        "correction_rate_hz": CORRECTION_RATE_HZ,
    }
    unknown = sorted(set(overrides or {}) - set(settings))
    if unknown:
        raise TypeError(f"not a PRV setting: {unknown}; the settings are {sorted(settings)}")
    settings.update(overrides or {})
    return settings


def window_bounds(start_s: float, end_s: float, window_length_s: float) -> list[tuple[float, float]]:
    """Tile ``[start_s, end_s)`` with consecutive non-overlapping windows.

    Parameters
    ----------
    start_s, end_s : float
        Episode bounds, in seconds on any common origin.
    window_length_s : float
        Window length in seconds. No default here: a window length is always
        an explicit parameter.

    Returns
    -------
    list of (float, float)
        Half-open ``[w_start, w_end)`` pairs. A trailing remainder shorter than
        one window is **dropped** rather than measured short -- an RMSSD over a
        90-second offcut is a different quantity from one over five minutes, and
        averaging the two would put both under one column name.

    Raises
    ------
    ValueError
        If ``window_length_s`` is not positive.
    """
    if window_length_s <= 0:
        raise ValueError(f"window_length_s must be positive, got {window_length_s!r}")
    n = int((end_s - start_s) // window_length_s)
    return [
        (start_s + i * window_length_s, start_s + (i + 1) * window_length_s)
        for i in range(max(n, 0))
    ]


def correct_beats(peak_time_s, *, correction_rate_hz: int = CORRECTION_RATE_HZ) -> dict:
    """Repair a beat train, and say which beats were found artefactual.

    The Kubios corrector (Lipponen & Tarvainen 2019) through
    ``beats.kubios_correct``, the one wrapper of NeuroKit2's
    ``signal_fixpeaks(method="Kubios")``, run on the beat times expressed as
    whole samples of ``correction_rate_hz``.

    Parameters
    ----------
    peak_time_s : array-like of float
        Beat times in seconds, ascending, on any common origin. Sub-sample
        resolution is expected: see ``beats.refine_peaks``.
    correction_rate_hz : int, optional
        Virtual rate the corrector runs at. Default :data:`CORRECTION_RATE_HZ`.

    Returns
    -------
    dict
        ``time_s``
            The corrected beat train, in seconds on the input's origin.
        ``artefact_time_s``
            Times of the **input** beats the corrector's **first pass** flagged
            (any class), so a caller can attribute artefacts to whichever window
            they fell in. The first pass judges the train as detected; the
            later passes judge a train already repaired, so their flags are not
            a count of the input's artefacts (``beats.kubios_correct``).
        ``n_artefacts``
            How many, in total.

    Notes
    -----
    Correction runs **over the whole episode**, not per window: Kubios judges
    a beat against its neighbours' running statistics, so a five-minute slice
    gives it markedly less to go on than a seven-hour night. The windows are
    cut afterwards. The correction itself is NeuroKit2's iterative one,
    repeated while the artefact count falls (``beats.KUBIOS_SETTINGS``).
    """
    times = np.asarray(peak_time_s, dtype=float)
    if times.size < beats.MIN_CORRECTABLE_BEATS:
        # Too short for the corrector to have any context; pass it through.
        return {"time_s": times, "artefact_time_s": np.zeros(0, dtype=float), "n_artefacts": 0}

    origin = times[0]
    samples = np.round((times - origin) * correction_rate_hz).astype(np.int64)
    result = beats.kubios_correct(samples, sampling_rate=correction_rate_hz)
    flagged = result["flagged"]
    return {
        "time_s": result["peaks"].astype(float) / correction_rate_hz + origin,
        "artefact_time_s": times[flagged] if flagged.size else np.zeros(0, dtype=float),
        "n_artefacts": int(flagged.size),
    }


def _window_quality(quality_time_s, quality_value, lo, hi):
    """Mean pulse quality over one window, or ``None`` if it was never computed."""
    if quality_time_s is None or quality_value is None:
        return None
    inside = (quality_time_s >= lo) & (quality_time_s < hi)
    if not inside.any():
        return float("nan")
    return float(np.nanmean(quality_value[inside]))


def _window_indices(beats, artefacts, bounds, *, window_length_s, min_beats,
                    min_beat_coverage, max_artefact_fraction, hr_range_bpm,
                    quality_time_s, quality_value, min_window_quality):
    """RMSSD/SDNN for each window that passes the validity rules.

    Three things happen per window, in order, and each exists because of
    something measured on E4 signal rather than anticipated:

    1. **Implausible intervals become gaps, not values.** An interval outside
       ``hr_range_bpm`` is set to ``NaN`` rather than dropped -- dropping would
       weld its two neighbours into one fictitious interval. NeuroKit's
       ``hrv_time`` is NaN-aware, so the successive difference *spanning* a gap
       is excluded too, which is the behaviour a masked RMSSD needs.
    2. **Coverage is the sum of the surviving intervals**, not the span from
       first beat to last. A window holding a five-minute pulseless gap between
       two clean bursts spans the whole window and covers almost none of it;
       measuring the span would pass it.
    3. **The artefact budget counts both sources** -- the beats Kubios's first
       pass flagged on the train as detected (``correct_beats``), and the
       intervals the plausibility bounds rejected -- over the window's
       intervals in the corrected train.
    """
    import neurokit2 as nk

    max_rri_s = 60.0 / hr_range_bpm[0]
    min_rri_s = 60.0 / hr_range_bpm[1]

    rmssd: list[float] = []
    sdnn: list[float] = []
    for lo, hi in bounds:
        # Quality first: it is the cheapest rejection and the one that decides
        # whether the window is measuring physiology at all.
        if min_window_quality is not None:
            mean_quality = _window_quality(quality_time_s, quality_value, lo, hi)
            if mean_quality is None or not np.isfinite(mean_quality):
                continue
            if mean_quality < min_window_quality:
                continue

        inside = beats[(beats >= lo) & (beats < hi)]
        if inside.size < min_beats:
            continue

        intervals_s = np.diff(inside)
        implausible = (intervals_s < min_rri_s) | (intervals_s > max_rri_s)
        if implausible.all():
            continue
        if intervals_s[~implausible].sum() / window_length_s < min_beat_coverage:
            continue
        n_flagged = int(((artefacts >= lo) & (artefacts < hi)).sum())
        if (n_flagged + int(implausible.sum())) / intervals_s.size > max_artefact_fraction:
            continue

        rri_ms = intervals_s * 1000.0
        rri_ms[implausible] = np.nan
        # Float intervals straight in, so the sub-sample peak timing survives:
        # NeuroKit would otherwise re-derive them from integer sample indices
        # and reintroduce exactly the quantisation `refine_peaks` removed.
        indices = nk.hrv_time(
            {"RRI": rri_ms, "RRI_Time": inside[1:] - inside[0]},
            sampling_rate=CORRECTION_RATE_HZ,
        )
        value = float(indices["HRV_RMSSD"].iloc[0])
        if not np.isfinite(value):
            continue
        rmssd.append(value)
        sdnn.append(float(indices["HRV_SDNN"].iloc[0]))
    return np.asarray(rmssd, dtype=float), np.asarray(sdnn, dtype=float)


def summarise_episode(
    peak_time_s,
    *,
    start_s: float,
    end_s: float,
    window_length_s: int = DEFAULT_WINDOW_LENGTH_S,
    min_beats: int = DEFAULT_MIN_BEATS,
    min_beat_coverage: float = DEFAULT_MIN_BEAT_COVERAGE,
    max_artefact_fraction: float = DEFAULT_MAX_ARTEFACT_FRACTION,
    hr_range_bpm: tuple[float, float] = DEFAULT_HR_RANGE_BPM,
    quality_time_s=None,
    quality_value=None,
    min_window_quality: float | None = DEFAULT_MIN_WINDOW_QUALITY,
    correction_rate_hz: int = CORRECTION_RATE_HZ,
) -> dict:
    """Summarise one sleep episode's pulse-rate variability.

    Parameters
    ----------
    peak_time_s : array-like of float
        Beat times in seconds, ascending, on the same origin as ``start_s`` and
        ``end_s``. Expected to be sub-sample refined (``beats.refine_peaks``);
        integer sample times inflate RMSSD, measurably so -- see
        ``beats.py``'s module docstring.
    start_s, end_s : float
        The detected sleep episode's bounds.
    window_length_s : int, optional
        Length of each analysis window. Default
        :data:`DEFAULT_WINDOW_LENGTH_S`, and recorded on the output so two
        stores built with different values are distinguishable.
    min_beats, min_beat_coverage, max_artefact_fraction : optional
        The window validity rules. See the module constants.
    hr_range_bpm : tuple of float, optional
        Plausible instantaneous rate. An interval implying a rate outside this
        becomes a **gap** in the train rather than a value -- see
        :data:`DEFAULT_HR_RANGE_BPM` for the measurement behind it.
    quality_time_s, quality_value : array-like, optional
        Per-sample pulse quality and the times it was measured at, on the same
        origin as the beats. ``quality.pulse_quality``'s output.
    min_window_quality : float or None, optional
        Mean quality a window must reach. Default
        :data:`DEFAULT_MIN_WINDOW_QUALITY`. ``None`` disables the gate, which is
        **not** recommended: ungated wrist-PPG PRV is artefact-dominated, and
        the constant carries the measurement showing it. A window whose quality
        was never computed is **rejected** rather than admitted ungated, so
        ``--no-bvp-quality`` yields no PRV rather than inflated PRV.
    correction_rate_hz : int, optional
        Passed to :func:`correct_beats`.

    Returns
    -------
    dict
        The seven :data:`PRV_CHANNELS`. Means and sds are ``float`` or ``None``;
        counts are ``int``. ``None`` means *not measured*, never zero.

    Notes
    -----
    ``prv_rmssd_sd`` is ``None`` when exactly one window is valid: the sample sd
    of a single value is undefined, and reporting ``0.0`` would assert perfect
    stability across a night measured once.
    """
    times = np.asarray(peak_time_s, dtype=float)
    bounds = window_bounds(start_s, end_s, window_length_s)
    empty = {
        "prv_rmssd_mean": None,
        "prv_rmssd_sd": None,
        "prv_sdnn_mean": None,
        "prv_sdnn_sd": None,
        "prv_n_windows_valid": 0,
        "prv_n_windows_total": len(bounds),
        "prv_window_length_s": int(window_length_s),
    }
    if not bounds or times.size == 0:
        return empty

    episode = times[(times >= start_s) & (times < end_s)]
    if episode.size < min_beats:
        return empty

    corrected = correct_beats(episode, correction_rate_hz=correction_rate_hz)
    rmssd, sdnn = _window_indices(
        corrected["time_s"],
        corrected["artefact_time_s"],
        bounds,
        window_length_s=window_length_s,
        min_beats=min_beats,
        min_beat_coverage=min_beat_coverage,
        max_artefact_fraction=max_artefact_fraction,
        hr_range_bpm=hr_range_bpm,
        quality_time_s=None if quality_time_s is None else np.asarray(quality_time_s, dtype=float),
        quality_value=None if quality_value is None else np.asarray(quality_value, dtype=float),
        min_window_quality=min_window_quality,
    )
    if rmssd.size == 0:
        return empty

    return {
        "prv_rmssd_mean": float(np.mean(rmssd)),
        "prv_rmssd_sd": float(np.std(rmssd, ddof=1)) if rmssd.size > 1 else None,
        "prv_sdnn_mean": float(np.mean(sdnn)),
        "prv_sdnn_sd": float(np.std(sdnn, ddof=1)) if sdnn.size > 1 else None,
        "prv_n_windows_valid": int(rmssd.size),
        "prv_n_windows_total": len(bounds),
        "prv_window_length_s": int(window_length_s),
    }
