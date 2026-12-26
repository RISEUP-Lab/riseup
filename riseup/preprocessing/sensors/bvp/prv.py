"""Beat train -> nocturnal pulse-rate variability, one summary per night.

Wraps NeuroKit2's HRV stack, imported lazily per the
``riseup[e4]`` extra. Produces the seven ``prv_*`` columns of the canonical
``intervals`` table; ``sensors_extraction._process_session`` attaches the result
to ``nightly`` and ``sensors/accelerometer/sleep_episodes.py`` carries it through.

PRV, not HRV
------------

These come from PPG pulse peaks, so they are **pulse**-rate variability. PRV
tracks ECG heart-rate variability well enough at rest, and the agreement
worsens with physical activity (Schaefer & Vagedes 2013), which is why this is
confined to the detected sleep episode, taken as the rest: studies measure
variability during sleep as a standard resting state (Herzig et al. 2017).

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
but it is a **parameter**, and ``prv_window_length_s`` travels on the row because
RMSSD depends on it.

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

A recording hole
----------------

The Task Force (1996) prefers recordings free of missing data, with
interpolation as its alternative; RISE UP splits at each hole rather than
interpolate across it. So a hole in the recording (``timebase.find_breaks``,
the one definition the rate already splits at) splits the beat train:
``correct_beats`` corrects each stretch between holes on its own, and
``_window_indices`` never forms an interval from two beats on either side
of one. A hole is not left to the
plausibility bounds: the Kubios corrector reads the interval across a short
hole as a missed beat and fills it, so a hole of two or three seconds would
come out as plausible intervals and raise a window's RMSSD by half. The holes
arrive as times (``breaks_s``), passed down by ``sensors.bvp.epoch_session``;
without them the train is one stretch and nothing changes.
"""

import numpy as np

from .. import checks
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
#: window is discarded. 5 % is the acceptance threshold for corrected beats that
#: the Kubios HRV user's guide recommends and sets by default (Tarvainen et al.
#: 2021), used in five-minute windows by Schiweck et al. (2022). A parameter
#: everywhere.
DEFAULT_MAX_ARTEFACT_FRACTION: float = 0.05

#: Fraction of a window's *duration* that must be spanned by its beat train.
#: Guards the case artefact fraction cannot see: a window holding six clean
#: beats in its first thirty seconds and nothing after is not a 5-minute
#: measurement, however clean those six beats are. 80 % of a five-minute window
#: was used for a wrist pulse sensor by Rinne et al. (2023).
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


def check_settings(
    *,
    window_length_s: int = DEFAULT_WINDOW_LENGTH_S,
    min_beats: int = DEFAULT_MIN_BEATS,
    min_beat_coverage: float = DEFAULT_MIN_BEAT_COVERAGE,
    max_artefact_fraction: float = DEFAULT_MAX_ARTEFACT_FRACTION,
    hr_range_bpm: tuple[float, float] = DEFAULT_HR_RANGE_BPM,
    min_window_quality: float | None = DEFAULT_MIN_WINDOW_QUALITY,
    correction_rate_hz: int = CORRECTION_RATE_HZ,
) -> None:
    """Refuse a setting :func:`summarise_episode` would refuse or mishandle, whatever the beats.

    The settings are :func:`summarise_episode`'s, with its names and defaults
    (the ones :func:`episode_settings` resolves). It runs first in
    :func:`summarise_episode`, and ``sensors.bvp.check_settings`` runs it on
    ``epoch_session``'s ``prv_kwargs``, so a bad value is refused before any
    signal is read.

    Raises
    ------
    TypeError
        If a setting is not a number (``min_window_quality`` may be ``None``).
    ValueError
        If ``window_length_s`` is not a positive whole number of seconds
        (``prv_window_length_s`` holds it as a whole number); if
        ``min_beats`` is not a whole number of 0 or more; if
        ``min_beat_coverage`` or ``max_artefact_fraction`` is not a share
        from 0 to 1; if ``min_window_quality`` is not ``None`` or a quality
        from 0 to 1; if ``correction_rate_hz`` is not positive; if
        ``hr_range_bpm`` is not two finite rates with ``0 < lowest <
        highest`` (``beats.check_hr_range_bpm``).
    """
    length = checks.check_number("window_length_s", window_length_s)
    if not (length > 0 and length.is_integer()):
        raise ValueError(
            f"window_length_s must be a positive whole number of seconds, got {window_length_s!r}: "
            "prv_window_length_s records it as a whole number"
        )
    least = checks.check_number("min_beats", min_beats)
    if not (least >= 0 and least.is_integer()):
        raise ValueError(f"min_beats must be a whole number of 0 or more, got {min_beats!r}")
    for name, value in (
        ("min_beat_coverage", min_beat_coverage),
        ("max_artefact_fraction", max_artefact_fraction),
    ):
        checks.check_share(name, value)
    if min_window_quality is not None and not 0.0 <= checks.check_number(
        "min_window_quality", min_window_quality
    ) <= 1.0:
        raise ValueError(
            f"min_window_quality must be a quality from 0 to 1, 0 switching the check off, "
            f"got {min_window_quality!r}"
        )
    if not checks.check_number("correction_rate_hz", correction_rate_hz) > 0:
        raise ValueError(f"correction_rate_hz must be positive, got {correction_rate_hz!r}")
    beats.check_hr_range_bpm(hr_range_bpm)


def quality_check_on(min_window_quality: float | None) -> bool:
    """Whether rule 1, the check on a window's mean quality, runs.

    ``None`` and ``0`` both switch it off, one meaning for both, as the
    commands' ``--prv-min-window-quality 0`` does.
    """
    return min_window_quality is not None and min_window_quality != 0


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


def _stretch_of(time_s, breaks_s=None) -> np.ndarray:
    """Number the stretches between recording holes, and say which each time lies in.

    Parameters
    ----------
    time_s : array-like of float
        Times in seconds, on the origin of ``breaks_s``.
    breaks_s : array-like of float, optional
        For each hole in the recording, the time of the last sample before
        it, in any order. ``None`` or empty: one stretch.

    Returns
    -------
    numpy.ndarray of int
        For each time, how many holes start before it: times with the same
        number lie between the same two holes. A time equal to a hole's
        ``breaks_s`` is the last of the stretch before it, the rule
        ``beats.detect_beats`` applies to sample positions.

    Raises
    ------
    ValueError
        If ``breaks_s`` holds a value that is not finite.
    """
    times = np.asarray(time_s, dtype=float)
    cuts = _hole_times(breaks_s)
    if cuts is None:
        return np.zeros(times.size, dtype=np.int64)
    return np.searchsorted(cuts, times, side="left").astype(np.int64)


def _hole_times(breaks_s) -> np.ndarray | None:
    """``breaks_s`` as a sorted float array, or ``None``; refused if a value is not finite."""
    if breaks_s is None:
        return None
    cuts = np.sort(np.asarray(breaks_s, dtype=float).ravel())
    if not np.isfinite(cuts).all():
        bad = int((~np.isfinite(cuts)).sum())
        raise ValueError(f"breaks_s must hold finite times, one for each hole; {bad} of {cuts.size} are not")
    return cuts


def correct_beats(peak_time_s, *, correction_rate_hz: int = CORRECTION_RATE_HZ, breaks_s=None) -> dict:
    """Repair a beat train, and say which beats were found artefactual.

    The Kubios corrector (Lipponen & Tarvainen 2019) through
    ``beats.kubios_correct``, the one wrapper of NeuroKit2's
    ``signal_fixpeaks(method="Kubios")``, run on the beat times expressed as
    whole samples of ``correction_rate_hz``, on each stretch between recording
    holes on its own.

    Parameters
    ----------
    peak_time_s : array-like of float
        Beat times in seconds, ascending, on any common origin. Sub-sample
        resolution is expected: see ``beats.refine_peaks``.
    correction_rate_hz : int, optional
        Virtual rate the corrector runs at. Default :data:`CORRECTION_RATE_HZ`.
    breaks_s : array-like of float, optional
        For each hole in the recording, the time of the last sample before
        it, on the origin of ``peak_time_s``, in any order. A beat at that
        time is the last of the stretch before the hole, the rule
        ``beats.detect_beats`` applies to sample positions. ``None``: the
        train is one continuous stretch.

    Returns
    -------
    dict
        ``time_s``
            The corrected beat train, in seconds on the input's origin, the
            stretches in the input's order.
        ``stretch``
            For each corrected beat, the number of its stretch, counting the
            holes before it: two beats with different numbers are never
            neighbours.
        ``artefact_time_s``
            Times of the **input** beats the corrector's **first pass** flagged
            (any class), so a caller can attribute artefacts to whichever window
            they fell in. The first pass judges the train as detected; the
            later passes judge a train already repaired, so their flags are not
            a count of the input's artefacts (``beats.kubios_correct``).
        ``n_artefacts``
            How many, in total: the sum over the stretches.

    Raises
    ------
    ValueError
        If ``breaks_s`` holds a value that is not finite.

    Notes
    -----
    Correction runs **over each whole stretch of the episode**, not per window:
    Kubios judges a beat against its neighbours' running statistics, so a
    five-minute slice gives it markedly less to go on than a seven-hour night.
    The windows are cut afterwards. But it never runs across a hole: it would
    read the interval across a short one as a missed beat and fill it with
    beats nobody recorded. A stretch of fewer than
    ``beats.MIN_CORRECTABLE_BEATS`` beats passes through uncorrected, as the
    rate's does. The correction itself is NeuroKit2's iterative one, repeated
    while the artefact count falls (``beats.KUBIOS_SETTINGS``).
    """
    times = np.asarray(peak_time_s, dtype=float)
    stretch = _stretch_of(times, breaks_s)
    if times.size == 0:
        return {
            "time_s": times,
            "stretch": stretch,
            "artefact_time_s": np.zeros(0, dtype=float),
            "n_artefacts": 0,
        }
    # One stretch is the whole train: the loop then runs once, on a copy equal
    # to the input, with the input's first beat as the origin, so a recording
    # with no hole is corrected exactly as an unsplit train is.
    parts = []
    for number in np.unique(stretch):
        corrected = _correct_stretch(times[stretch == number], correction_rate_hz)
        parts.append((number, corrected))
    return {
        "time_s": np.concatenate([part["time_s"] for _, part in parts]),
        "stretch": np.concatenate(
            [np.full(part["time_s"].size, number, dtype=np.int64) for number, part in parts]
        ),
        "artefact_time_s": np.concatenate([part["artefact_time_s"] for _, part in parts]),
        "n_artefacts": int(sum(part["n_artefacts"] for _, part in parts)),
    }


def _correct_stretch(times: np.ndarray, correction_rate_hz: int) -> dict:
    """Kubios-correct one continuous stretch of beat times (seconds)."""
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


def _quality_series(quality_time_s, quality_value):
    """The quality series as float arrays (``None`` stays ``None``); refused if the lengths differ."""
    times = None if quality_time_s is None else np.asarray(quality_time_s, dtype=float).ravel()
    values = None if quality_value is None else np.asarray(quality_value, dtype=float).ravel()
    if times is not None and values is not None and times.size != values.size:
        raise ValueError(
            f"quality_time_s and quality_value must be as long as each other, one time for each "
            f"quality value; got {times.size} times and {values.size} values"
        )
    return times, values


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
                    quality_time_s, quality_value, min_window_quality, stretch=None):
    """RMSSD/SDNN for each window that passes the validity rules.

    Four things happen per window, in order, each for the reason it gives:

    1. **No interval spans a recording hole.** Two successive beats in
       different stretches (``stretch``, from ``correct_beats``) bound no beat
       interval: the pair is a gap, left out of every rule below and of the
       indices. A window holding a hole keeps the beats of both sides, and the
       rules judge it as they judge any window: its beat count is both sides'
       beats, and the hole's time is not covered.
    2. **Implausible intervals become gaps, not values.** An interval outside
       ``hr_range_bpm`` is set to ``NaN`` rather than dropped -- dropping would
       weld its two neighbours into one fictitious interval. NeuroKit's
       ``hrv_time`` is NaN-aware, so the successive difference *spanning* a gap
       is excluded too, which is the behaviour a masked RMSSD needs.
    3. **Coverage is the sum of the surviving intervals**, not the span from
       first beat to last. A window holding a five-minute pulseless gap between
       two clean bursts spans the whole window and covers almost none of it;
       measuring the span would pass it.
    4. **The artefact budget counts both sources** -- the beats Kubios's first
       pass flagged on the train as detected (``correct_beats``), and the
       intervals the plausibility bounds rejected -- over the window's
       intervals in the corrected train, the pairs across a hole not among them.
    """
    import neurokit2 as nk

    max_rri_s = 60.0 / hr_range_bpm[0]
    min_rri_s = 60.0 / hr_range_bpm[1]

    rmssd: list[float] = []
    sdnn: list[float] = []
    for lo, hi in bounds:
        # Quality first: it is the cheapest rejection and the one that decides
        # whether the window is measuring physiology at all.
        if quality_check_on(min_window_quality):
            mean_quality = _window_quality(quality_time_s, quality_value, lo, hi)
            if mean_quality is None or not np.isfinite(mean_quality):
                continue
            if mean_quality < min_window_quality:
                continue

        in_window = (beats >= lo) & (beats < hi)
        inside = beats[in_window]
        if inside.size < min_beats:
            continue

        intervals_s = np.diff(inside)
        # Without a hole `across` is all False, and every expression below
        # reduces to the one it replaced, value for value.
        across = (
            np.zeros(intervals_s.size, dtype=bool)
            if stretch is None
            else np.diff(stretch[in_window]) != 0
        )
        implausible = ((intervals_s < min_rri_s) | (intervals_s > max_rri_s)) & ~across
        gap = implausible | across
        if gap.all():
            continue
        if intervals_s[~gap].sum() / window_length_s < min_beat_coverage:
            continue
        n_flagged = int(((artefacts >= lo) & (artefacts < hi)).sum())
        n_intervals = intervals_s.size - int(across.sum())
        if (n_flagged + int(implausible.sum())) / n_intervals > max_artefact_fraction:
            continue

        rri_ms = intervals_s * 1000.0
        rri_ms[gap] = np.nan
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
    breaks_s=None,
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
    """Summarise the pulse-rate variability of one night's sleep period.

    *Pulse-rate variability* (PRV) is how much the time between one beat of
    the pulse and the next changes from beat to beat. It is the wrist's
    counterpart of heart-rate variability (HRV), which is measured from the
    heart's electrical signal. The two agree well when the wearer is at
    rest and less well during movement (Schäfer and Vagedes 2013), so
    RISE UP measures it over the night's sleep period, when the wrist is
    still.

    Given the times of the pulse peaks and the start and end of an episode,
    the function cuts the episode into consecutive windows (of five minutes
    by default), computes two measures of variability in every window that
    passes its quality checks, and returns the mean and the standard
    deviation of each measure across those windows, with the number of
    windows that passed. Both measures are computed from the *beat
    intervals*, the times from each beat to the next, and both are in
    milliseconds. RMSSD is the root mean square of the differences between
    successive beat intervals, and follows the fastest, beat-to-beat
    changes. SDNN is the standard deviation of the beat intervals, and
    follows all the variation inside the window.

    Use it when you hold the peaks of a pulse signal (from
    ``detect_beats``) and the bounds of a period to measure. To get every
    night of a recording in one call, use ``epoch_session``, which runs
    this function once per night.

    The steps, in order:

    1. **Correct.** The beats inside the episode are corrected for
       artefacts (a beat missed, found twice or misplaced) by the method
       of Lipponen and Tarvainen (2019), which NeuroKit2 calls Kubios
       (``signal_fixpeaks(method="Kubios")``, with NeuroKit2's default
       settings). The episode is corrected before it is cut, because the
       method judges each beat against the beats around it: all at once,
       or, where ``breaks_s`` names holes in the recording, each stretch
       between holes on its own, so that the beats on either side of a
       hole are never judged as neighbours.
    2. **Cut.** Windows of ``window_length_s`` are laid end to end from
       ``start_s``, without overlap. What is left at the end, shorter than
       a window, is not measured.
    3. **Check.** A window is kept only if it passes four checks, made in
       this order: the pulse signal's mean quality reaches
       ``min_window_quality``; it holds at least ``min_beats`` beats; its
       plausible beat intervals (those between corrected beats that imply
       a pulse rate inside ``hr_range_bpm``) add up to at least
       ``min_beat_coverage`` of its length; and at most
       ``max_artefact_fraction`` of its intervals are artefacts. The time
       from the last beat before a hole to the first after it is not a
       beat interval: a window holding a hole keeps the beats of both
       sides and is checked like any other, the hole adding nothing to
       its coverage and nothing to its count of intervals.
    4. **Measure.** RMSSD and SDNN of each kept window are computed by
       NeuroKit2's ``hrv_time``, from the window's plausible beat
       intervals. An interval that is still implausible after the
       correction is a gap: it is left out, and so is every difference
       between intervals that spans it. A window whose RMSSD cannot be
       computed is not kept.
    5. **Summarise.** The mean and the standard deviation of each measure
       are taken across the kept windows.

    Five minutes is the standard length of a short-term recording of
    heart-rate variability (Task Force 1996). Of the checks of step 3,
    the last two follow published practice: 5 % is the acceptance
    threshold for corrected beats that the guide to the Kubios HRV
    software recommends and sets by default (Tarvainen et al. 2021), and
    was used in five-minute windows by Schiweck et al. (2022); 80 %
    coverage of a five-minute window was used for a wrist pulse sensor by
    Rinne et al. (2023). The first two, and their values, are RISE UP's
    own choices, not a published standard. Each threshold is a parameter.

    The function needs NeuroKit2, which comes with the ``e4`` extra:
    ``pip install "riseup[e4]"``. It checks its settings, and that the
    quality series is whole, before any of the steps, and refuses what they
    cannot serve by name (see Raises).

    Parameters
    ----------
    peak_time_s : array-like of float
        The time of each pulse peak, in seconds, in ascending order (the
        order is not checked). The origin is yours to choose, as long as
        ``start_s``, ``end_s`` and ``quality_time_s`` share it. Give the
        peaks as detected and placed between samples, not corrected: the
        ``peak_index_refined`` of ``detect_beats``, turned into seconds.
        Peaks on whole samples inflate RMSSD: at 64 Hz, a true 30
        milliseconds reads as about 32 and a true 10 as about 15 (see
        ``peak_refinement`` in ``detect_beats``). Peaks outside the episode
        are ignored.
    start_s : float
        The start of the episode, in seconds on the same origin as the
        peaks. A peak at ``start_s`` is inside the episode. In a build of
        the canonical tables, the episode is the night's sleep period.
    end_s : float
        The end of the episode, in seconds on the same origin. A peak at
        ``end_s`` is outside the episode.
    breaks_s : array-like of float, optional
        Where the recording has holes, in seconds on the same origin as the
        peaks. A *hole* is a stretch of time in which the device wrote no
        samples; for each, give the time of the last sample before it. The
        beats are split there: a peak at or before that time belongs to the
        stretch before the hole, a later one to the stretch after it. Each
        stretch is corrected on its own (step 1), and no beat interval joins
        two stretches (step 3). ``epoch_session`` passes the holes it finds
        in the times of the samples, the same ones at which ``detect_beats``
        splits the pulse rate. By default, and with an empty array, the
        recording is taken as continuous, and the result is the same as
        without the parameter.
    window_length_s : int, default 300
        The length of each window, in seconds: a whole number above 0 (a
        whole float such as ``300.0`` is accepted). An episode holds as
        many windows as fit whole, so one shorter than a window holds none
        and is not measured. RMSSD and SDNN depend on the length they are
        computed over (a two-minute RMSSD and a five-minute one are
        different quantities), so the length is returned with the result,
        as a whole number; a length with a fraction is refused.
    min_beats : int, default 20
        The fewest beats a window must hold to be kept, a whole number of
        0 or more. An episode that holds fewer beats than this is not
        measured at all.
    min_beat_coverage : float, default 0.8
        The smallest share of a window's length that its plausible beat
        intervals must add up to, from 0 to 1. It rejects a window that
        holds a few clean beats and a long silence, which the other checks
        would pass. A higher value rejects more windows; 0 switches the
        check off. The default was used for a wrist pulse sensor by Rinne
        et al. (2023).
    max_artefact_fraction : float, default 0.05
        The largest share of a window's beat intervals that may be
        artefacts, from 0 to 1. The artefacts counted are the beats inside
        the window that the first pass of the correction flagged, plus the
        window's implausible intervals. A lower value rejects more windows.
        The default is the acceptance threshold for corrected beats that
        the guide to the Kubios HRV software recommends and sets by default
        (Tarvainen et al. 2021), used in five-minute windows by Schiweck et
        al. (2022).
    hr_range_bpm : tuple of (float, float), default (30.0, 200.0)
        The lowest and the highest plausible pulse rate, in beats per
        minute; the lowest above 0 and below the highest, both finite. The
        range is tested on the beats after the correction of step 1, not
        on the peaks as given. An interval between two successive corrected
        beats that implies a rate outside the range (with the default, one
        longer than 2 seconds or shorter than 0.3) is not a beat interval
        but a gap. It is left out of
        RMSSD and SDNN, it does not count towards ``min_beat_coverage``,
        and it counts as an artefact. A window whose intervals are all
        implausible is rejected. The range does not catch every silence
        in the pulse: see the Notes.
    quality_time_s : array-like of float, optional
        The time of each value of ``quality_value``, in seconds on the
        same origin as the peaks. It must be as long as ``quality_value``,
        or the call is refused.
    quality_value : array-like of float, optional
        The quality of the pulse signal over time, which the check on
        quality reads (``min_window_quality``). **Without it and its
        times, the default check rejects every window and nothing is
        measured.** ``epoch_session`` passes the quality of every sample,
        computed by NeuroKit2's ``ppg_quality`` as the Examples show. That
        quality is a correlation: 1 for a pulse wave of exactly the
        average shape of the signal's waves, 0 for one unrelated to it.
    min_window_quality : float or None, default 0.9
        The mean quality a window must reach to be kept: the mean of the
        quality values whose time falls inside the window, missing values
        left out. The check reads a quality from 0 to 1 in which higher is
        better, and the threshold is one too: a value below 0 or above 1
        is refused. While the check is on, a window with no quality value,
        or every window of a call without ``quality_value``, is rejected.
        ``None`` and ``0`` both switch the check off, as
        ``--prv-min-window-quality 0`` does on RISE UP's commands: the
        quality is then not read, and a window with no quality value is
        kept if it passes the other checks.

        The check and its default are RISE UP's own choice, on this
        reasoning: an error in the timing of the beats does not only make
        RMSSD noisier, on average it raises it (the arithmetic is that of
        peaks on whole samples: see ``peak_refinement`` in
        ``detect_beats``), so a poor signal reads as a higher variability.
        The default favours values that can be trusted over a high number
        of windows.

        Unlike the other checks, this one changes what the result means,
        not only how many windows are kept: results obtained with
        different thresholds are not comparable, and the threshold is not
        part of the result, so keep a record of it.
    correction_rate_hz : int, default 1000
        The grid on which step 1 works, in steps per second, above 0.
        NeuroKit2's
        correction takes whole-number positions, so the beat times are
        rounded to this grid first: to the millisecond by default, which
        changes RMSSD by a negligible amount (a true 10 milliseconds reads
        as about 10.02). A lower rate is coarser: at 64, the sampling rate
        of an Empatica E4, it would undo the placing of the peaks between
        samples.

    Returns
    -------
    dict
        Seven entries, named as the ``prv_`` columns of the canonical
        ``intervals`` table. ``None`` means not measured, never zero.

        - ``prv_rmssd_mean`` (float or None): the mean RMSSD of the kept
          windows, in milliseconds. ``None`` when no window was kept.
        - ``prv_rmssd_sd`` (float or None): the standard deviation of
          RMSSD across the kept windows (the sample standard deviation,
          dividing by their number less one). It is the spread between
          the windows of one night, not another measure of variability.
          ``None`` when fewer than two windows were kept.
        - ``prv_sdnn_mean`` (float or None): the mean SDNN of the kept
          windows, in milliseconds.
        - ``prv_sdnn_sd`` (float or None): the standard deviation of SDNN
          across the kept windows, with the same rule.
        - ``prv_n_windows_valid`` (int): the number of windows kept.
        - ``prv_n_windows_total`` (int): the number of windows the episode
          was cut into.
        - ``prv_window_length_s`` (int): ``window_length_s``, rounded down
          to a whole number.

    Raises
    ------
    ValueError
        Before the work: if ``window_length_s`` is not a whole number
        above 0; if ``min_beats`` is not a whole number of 0 or more; if
        ``min_beat_coverage`` or ``max_artefact_fraction`` is not a share
        from 0 to 1, or ``min_window_quality`` not ``None`` or a quality
        from 0 to 1; if ``correction_rate_hz`` is not above 0; if a bound
        of ``hr_range_bpm`` is not finite, or the range is not
        ``0 < lowest < highest``; if ``breaks_s`` holds a value that is not
        finite; if ``quality_time_s`` and ``quality_value`` differ in
        length.
    TypeError
        If a setting is not a number (``min_window_quality`` may be
        ``None``).
    ImportError
        If NeuroKit2 is not installed.

    See Also
    --------
    - ``riseup.preprocessing.sensors.bvp.detect_beats``: find the pulse
      peaks this function needs.
    - ``riseup.preprocessing.sensors.bvp.epoch_session``: the whole pulse
      chain on one recording session, with this function run on every
      night.
    - ``riseup.preprocessing.sensors.accelerometer.detect_sleep``: find
      each night's sleep period from the accelerometer.

    Notes
    -----
    Read the two counts with the values. A low RMSSD from 80 windows of 90
    describes the night; the same value from 2 windows of 90 describes
    ten minutes of it, and ``prv_n_windows_valid`` of 0 means the night was
    not measured, which is different from a variability of zero.

    Give the holes of a recording that has them. The Task Force (1996)
    prefers recordings free of missing data, with interpolation as its
    alternative; RISE UP splits at each hole rather than interpolate across
    it, and with ``breaks_s`` a hole splits the series of beats, however
    short it is.
    Without it, a hole is one more long interval between two beats, and
    the correction of step 1 reads a long interval as a missed beat: it
    adds a beat inside it and can move the beats around it. The range of
    plausible rates is tested afterwards, so a hole of a few seconds can
    come out, in whole or in part, as intervals inside the range, which
    are measured as beat intervals and raise RMSSD: in five minutes of a
    demo recording, a hole of 2 seconds given without ``breaks_s`` raised
    RMSSD from 33 to 52 milliseconds. Only what is still outside the
    range after the correction is a gap. A stretch between two holes
    that holds fewer than four beats is too short for the correction to
    judge, and its beats are used as given.

    A silence in the pulse while the device records, such as the band
    lifted from the skin for a few seconds, is not a hole: nothing in the
    times of the samples marks it, and step 1 treats it as it treats a
    hole that ``breaks_s`` does not name.

    SDNN here is computed over each window, five minutes by default. It is
    a short-term measure, and it is not the SDNN of a 24-hour recording,
    the other standard length (Task Force 1996).

    These are measures of the pulse at the wrist, named ``prv_`` and not
    ``hrv_`` to keep the difference from heart-rate variability visible.

    References
    ----------
    The methods:

    - Lipponen JA, Tarvainen MP (2019) A robust algorithm for heart rate
      variability time series artefact correction using novel beat
      classification. *J Med Eng Technol* 43:173–181.
      doi:10.1080/03091902.2019.1640306.
    - Rinne JKA et al. (2023) Evaluation of a wrist-worn
      photoplethysmography monitor for heart rate variability estimation
      in patients recovering from laparoscopic colon resection. *J Clin
      Monit Comput* 37:45–53. doi:10.1007/s10877-022-00854-w.
    - Schäfer A, Vagedes J (2013) How accurate is pulse rate variability
      as an estimate of heart rate variability? A review on studies
      comparing photoplethysmographic technology with an
      electrocardiogram. *Int J Cardiol* 166:15–29.
      doi:10.1016/j.ijcard.2012.03.119.
    - Schiweck C et al. (2022) Exhausted heart rate responses to repeated
      psychological stress in women with major depressive disorder.
      *Front Psychiatry* 13:869608. doi:10.3389/fpsyt.2022.869608.
    - Tarvainen MP, Lipponen JA, Niskanen J-P, Ranta-aho PO (2021)
      *Kubios HRV Software User's Guide*, version 3.5. Kubios Oy.
      https://www.kubios.com/downloads/Kubios_HRV_Users_Guide.pdf
    - Task Force of the European Society of Cardiology and the North
      American Society of Pacing and Electrophysiology (1996) Heart rate
      variability: standards of measurement, physiological interpretation
      and clinical use. *Circulation* 93:1043–1065.
      doi:10.1161/01.CIR.93.5.1043.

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

    Find the peaks, and turn those placed between samples into seconds
    since the first sample read:

    >>> from riseup.preprocessing.sensors.bvp import detect_beats, summarise_episode
    >>> beats = detect_beats(bvp, fs=fs)
    >>> peak_time_s = beats["peak_index_refined"] / fs

    The check on quality needs the quality of the signal. Compute it for
    every sample with NeuroKit2, as ``epoch_session`` does, from the
    cleaned signal and the detected peaks:

    >>> import neurokit2 as nk
    >>> quality = nk.ppg_quality(
    ...     beats["cleaned"], peaks=beats["peak_index"], sampling_rate=fs, method="templatematch"
    ... )
    >>> quality_time_s = np.arange(bvp.size) / fs

    Summarise the fifteen minutes, which stand in for a night here. They
    hold three windows of five minutes, and all three pass the checks:

    >>> night = summarise_episode(
    ...     peak_time_s,
    ...     start_s=0,
    ...     end_s=15 * 60,
    ...     quality_time_s=quality_time_s,
    ...     quality_value=quality,
    ... )
    >>> for name, value in night.items():
    ...     print(name, round(value, 1))
    prv_rmssd_mean 31.9
    prv_rmssd_sd 1.3
    prv_sdnn_mean 29.2
    prv_sdnn_sd 4.8
    prv_n_windows_valid 3
    prv_n_windows_total 3
    prv_window_length_s 300

    Without the quality, the default check rejects every window, and the
    night is not measured:

    >>> unmeasured = summarise_episode(peak_time_s, start_s=0, end_s=15 * 60)
    >>> unmeasured["prv_rmssd_mean"], unmeasured["prv_n_windows_valid"], unmeasured["prv_n_windows_total"]
    (None, 0, 3)
    """
    check_settings(
        window_length_s=window_length_s,
        min_beats=min_beats,
        min_beat_coverage=min_beat_coverage,
        max_artefact_fraction=max_artefact_fraction,
        hr_range_bpm=hr_range_bpm,
        min_window_quality=min_window_quality,
        correction_rate_hz=correction_rate_hz,
    )
    times = np.asarray(peak_time_s, dtype=float)
    # Checked before any early return, so a bad hole list or quality series is
    # refused whatever the episode holds.
    breaks_s = _hole_times(breaks_s)
    quality_time_s, quality_value = _quality_series(quality_time_s, quality_value)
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

    corrected = correct_beats(episode, correction_rate_hz=correction_rate_hz, breaks_s=breaks_s)
    rmssd, sdnn = _window_indices(
        corrected["time_s"],
        corrected["artefact_time_s"],
        bounds,
        stretch=corrected["stretch"],
        window_length_s=window_length_s,
        min_beats=min_beats,
        min_beat_coverage=min_beat_coverage,
        max_artefact_fraction=max_artefact_fraction,
        hr_range_bpm=hr_range_bpm,
        quality_time_s=quality_time_s,
        quality_value=quality_value,
        # `None` or 0 disables the gate (`quality_check_on`); why the gate
        # exists is recorded at `DEFAULT_MIN_WINDOW_QUALITY`. While it is on,
        # a window whose quality was never computed is rejected rather than
        # admitted ungated, so `--no-bvp-quality` yields no PRV rather than
        # ungated PRV.
        min_window_quality=min_window_quality,
    )
    if rmssd.size == 0:
        return empty

    # The sd is `None` when exactly one window is valid: the sample sd of a
    # single value is undefined, and reporting `0.0` would assert perfect
    # stability across a night measured once.
    return {
        "prv_rmssd_mean": float(np.mean(rmssd)),
        "prv_rmssd_sd": float(np.std(rmssd, ddof=1)) if rmssd.size > 1 else None,
        "prv_sdnn_mean": float(np.mean(sdnn)),
        "prv_sdnn_sd": float(np.std(sdnn, ddof=1)) if sdnn.size > 1 else None,
        "prv_n_windows_valid": int(rmssd.size),
        "prv_n_windows_total": len(bounds),
        "prv_window_length_s": int(window_length_s),
    }
