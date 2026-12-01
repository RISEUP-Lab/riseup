"""Blood volume pulse (BVP / PPG) pipeline -- raw waveform -> epoch channels.

Three stages:

1. :mod:`~riseup.preprocessing.sensors.bvp.beats` -- clean, find systolic peaks,
   correct them for artefacts (Kubios), turn beat-to-beat intervals into an
   instantaneous rate.
2. :mod:`~riseup.preprocessing.sensors.bvp.quality` -- NeuroKit's
   template-matching pulse quality index. Optional, and the expensive half.
3. :mod:`~riseup.preprocessing.sensors.bvp.epoching` -- ``hr_avg`` and
   ``bvp_quality_mean``.
4. :mod:`~riseup.preprocessing.sensors.bvp.prv` -- nocturnal pulse-rate
   variability, one summary per detected sleep episode. Runs only when the
   caller supplies sleep windows, and its output goes to ``intervals``, not to
   ``epochs``: a 5-minute window fits no canonical epoch resolution.

Why this runs over the whole recording, not only over nights
------------------------------------------------------------

Restricting BVP to detected sleep episodes was considered, on two arguments. The **cost** argument did not survive
measurement -- clean plus peak detection is 0.03 s per hour of 64 Hz signal.
The **motion** argument is real: daytime wrist PPG is badly corrupted, scoring
markedly lower mean quality than a night hour of the same session.

So motion becomes a *channel* rather than a *restriction*: ``hr_avg`` is emitted
everywhere and ``bvp_quality_mean`` says how much to trust each epoch. Two
honest columns, the analyst's threshold, and no canonical table quietly
containing a decision about what counts as good enough.

NeuroKit2 arrives through the ``riseup[e4]`` extra and is imported inside the
functions that need it.
"""

import numpy as np

from ... import rawsignal, timebase
from . import beats, epoching, prv, quality

__all__ = ["beats", "epoching", "prv", "quality", "epoch_session"]


def epoch_session(
    chunk,
    *,
    epoch_length_s: int,
    label: str = "",
    fs: float | None = None,
    hr_range_bpm: tuple[float, float] = beats.DEFAULT_HR_RANGE_BPM,
    compute_quality: bool = True,
    clean_method: str = beats.DEFAULT_CLEAN_METHOD,
    peak_method: str = beats.DEFAULT_PEAK_METHOD,
    quality_method: str = quality.DEFAULT_QUALITY_METHOD,
    peak_refinement: str = beats.DEFAULT_PEAK_REFINEMENT,
    peak_correction: str = beats.DEFAULT_PEAK_CORRECTION,
    max_gap_s: float | None = None,
    sleep_windows=None,
    prv_kwargs: dict | None = None,
) -> dict:
    """Run the whole BVP chain over one session's frame.

    The entry point ``sensors_extraction._join_modality`` calls.

    Parameters
    ----------
    chunk : pd.DataFrame
        One session's rows of the ``"bvp"`` raw frame -- ``time``,
        ``session_id``, ``bvp``.
    epoch_length_s : int
        Epoch length, matching the accelerometer grid these rows join onto.
    label : str, optional
        Subject/session label, used only in messages.
    fs : float, optional
        BVP sampling rate in Hz. ``None`` infers it from the median sample
        interval, exact for E4's reconstructed axis.
    hr_range_bpm : tuple of float, optional
        Plausibility bounds on the instantaneous rate, for ``hr_avg`` **and**
        for nocturnal PRV: one bound governs both, so it is passed on to
        ``prv.summarise_episode`` and stated in the PRV QC record.
    compute_quality : bool, optional
        Whether to run the template-matching pass. Default ``True``. ``False``
        leaves ``bvp_quality_mean`` null and saves about 1.1 s per hour of
        signal.
    clean_method, peak_method, quality_method : str, optional
        NeuroKit backend names.
    peak_refinement : {"parabolic", "none"}, optional
        Sub-sample peak refinement, which PRV needs and ``hr_avg`` does not use
        -- see ``beats.py``. Default :data:`beats.DEFAULT_PEAK_REFINEMENT`.
    peak_correction : {"kubios", "none"}, optional
        How the rate's peaks are corrected for artefacts, ``hr_avg`` only --
        see ``beats.detect_beats``. Default :data:`beats.DEFAULT_PEAK_CORRECTION`.
    max_gap_s : float, optional
        Longest interval in ``time`` still counted as continuous, in seconds.
        A wider one is a recording break: the beat interval across it gives
        ``hr_avg`` no rate, and the rate's artefact correction does not reach
        across it; see the Notes. ``None`` (the default) means 1.5 sampling
        intervals, and the value used is in the QC record.
    sleep_windows : pandas.DataFrame, optional
        Detected sleep episodes, with ``night_date``, ``tso_start`` and
        ``tso_end`` -- ``sleep_window.detect_sleep``'s ``nightly`` output.
        ``None`` (default) skips PRV entirely and returns no ``nights`` frame,
        which is what a caller epoching BVP without an accelerometer gets.
    prv_kwargs : dict, optional
        Forwarded to ``prv.summarise_episode`` (window length, validity rules),
        resolved by ``prv.episode_settings``. It need not carry
        ``hr_range_bpm``, which comes from the argument above; one that does
        must agree with it.

    Returns
    -------
    dict
        ``epochs``
            ``timestamp``, ``hr_avg`` and ``bvp_quality_mean``.
        ``qc``
            Peak counts, the implausible-interval count, the beats the
            corrector flagged (``n_peaks_flagged``), whether the quality pass
            ran, the recording holes found (``n_breaks``/``break_seconds``),
            the intervals dropped for spanning one
            (``n_intervals_across_breaks``) and the parameters used.
        ``nights``
            One row per supplied sleep window, keyed by ``night_date``, with the
            seven ``prv.PRV_CHANNELS``. **Present only when ``sleep_windows``
            was given** -- an absent key means "not asked for", which is what
            lets a caller tell it apart from "asked for and found nothing".

    Raises
    ------
    ValueError
        If ``prv_kwargs`` carries an ``hr_range_bpm`` other than the rate's.
    TypeError
        If ``prv_kwargs`` names something that is not a PRV setting.

    Notes
    -----
    PRV reuses the beats detected for ``hr_avg`` rather than re-detecting them,
    so the two can never disagree about which pulse waves were found -- and it
    reads ``peak_index_refined`` (the detected peaks, sub-sample, which it
    corrects itself at 1000 Hz) where the rate reads ``peak_index_corrected``
    (the detected peaks, Kubios-corrected on whole samples), which is the
    point of ``beats.py`` returning both.

    **Detection is not split at a recording hole; the rate is.** The beats
    are detected over the whole session, which is the opposite of
    ``sensors/eda/`` and is deliberate. On a deployment carrying holes,
    detecting beats per contiguous block instead of over the whole session
    changes a large share of epochs -- but splitting at *arbitrary* points that
    are not holes changes as many, and the hole-split differences do not
    cluster near the holes. The cause is upstream: ``neurokit2``'s
    ``_ppg_findpeaks_elgendi`` sets its detection threshold from
    ``np.mean(sqrd)`` over the whole array it is handed, so *any* chunking
    moves ``hr_avg`` everywhere. The hole itself is another matter: peak
    positions are sample indices, which do not see it, so the interval
    spanning a hole looks like an ordinary beat (1.0 s across 30 minutes) and
    implies a plausible rate. ``beats.detect_beats`` therefore drops every
    interval whose span contains a break, counts it
    (``n_intervals_across_breaks``), and runs the rate's Kubios correction on
    each continuous stretch separately. ``prv.py`` is protected by
    construction: it reads beat **times**, interpolated from the recorded
    axis, so the interval across a hole is as long as the hole, implausible
    and a gap, and its windows tile wall clock and fail
    ``min_beat_coverage`` where the hole is.
    """
    time = chunk[rawsignal.TIME_COLUMN].to_numpy()
    values = chunk[rawsignal.BVP_COLUMN].to_numpy(dtype=float)
    prv_settings = _prv_settings(hr_range_bpm, prv_kwargs)

    if fs is None:
        fs = timebase.infer_sampling_rate(time, label=f"{label} BVP")

    # Detection runs over the whole session; the rate drops the interval
    # across each break -- see the Notes.
    breaks = timebase.find_breaks(time, fs=fs, max_gap_s=max_gap_s)

    detected = beats.detect_beats(
        values,
        fs=fs,
        clean_method=clean_method,
        peak_method=peak_method,
        hr_range_bpm=hr_range_bpm,
        peak_refinement=peak_refinement,
        peak_correction=peak_correction,
        breaks=breaks["index"],
    )
    index = None
    if compute_quality:
        index = quality.pulse_quality(
            detected["cleaned"], detected["peak_index"], fs=fs, method=quality_method
        )

    epochs = epoching.epoch_bvp(time, detected, index, epoch_length_s=epoch_length_s)

    result = {"epochs": epochs}
    if sleep_windows is not None:
        result["nights"] = _summarise_nights(
            time,
            detected["peak_index_refined"],
            sleep_windows,
            quality_value=index,
            **prv_settings,
        )

    result["qc"] = {
            "fs": float(fs),
            "n_samples": int(values.size),
            "n_peaks": detected["n_peaks"],
            "n_beats_used": int(detected["beat_index"].size),
            "n_implausible_intervals": detected["n_implausible"],
            # Beats the rate's Kubios correction flagged on its first pass.
            "n_peaks_flagged": detected["n_flagged"],
            # The recording holes inside this session: how many, how much wall
            # clock they span, and how many beat intervals spanned one and so
            # gave no rate.
            "n_breaks": int(breaks["index"].size),
            "break_seconds": float(breaks["gap_s"].sum()),
            "n_intervals_across_breaks": detected["n_across_breaks"],
            # Distinguishes "we chose not to" from "we tried and there were too
            # few pulse waves to build a template" -- both leave the column
            # null, and only one of them is a property of the data.
            "quality_requested": bool(compute_quality),
            "quality_computed": index is not None,
            # Why the column is null when it was asked for: "too_few_peaks"
            # (under three pulse waves, no template to average) or
            # "no_template" (enough waves, but NeuroKit could not segment
            # them). None otherwise.
            "quality_skipped": _quality_skipped(compute_quality, detected["peak_index"], index),
            "parameters": {
                "hr_range_bpm": list(hr_range_bpm),
                "clean_method": clean_method,
                "peak_method": peak_method,
                "quality_method": quality_method if compute_quality else None,
                "peak_refinement": peak_refinement,
                "peak_correction": peak_correction,
                "kubios": dict(beats.KUBIOS_SETTINGS) if peak_correction == "kubios" else None,
                "max_gap_s": float(breaks["max_gap_s"]),
            },
    }
    if sleep_windows is not None:
        nights = result["nights"]
        result["qc"]["prv"] = {
            "n_nights": int(len(nights)),
            "n_nights_measured": int((nights["prv_n_windows_valid"] > 0).sum())
            if len(nights)
            else 0,
            "n_windows_valid": int(nights["prv_n_windows_valid"].sum()) if len(nights) else 0,
            "n_windows_total": int(nights["prv_n_windows_total"].sum()) if len(nights) else 0,
            # The quality gate belongs in the QC file for the same reason the
            # SCR threshold does: it changes the MEANING of the column, has no
            # per-row slot, and two stores built with different values are not
            # comparable. Only this file says which was used.
            "quality_available": index is not None,
            # Every value-deciding setting as it ran, the bound included: the
            # one hr_avg used (a single bound governs both).
            "parameters": {
                **{
                    name: list(value) if isinstance(value, tuple) else value
                    for name, value in prv_settings.items()
                },
                # Which flags rule 5 counts: the corrector's first pass on the
                # detected train (``beats.kubios_correct``).
                "artefact_count": "kubios_first_pass",
                "kubios": dict(beats.KUBIOS_SETTINGS),
            },
        }
    return result


def _prv_settings(hr_range_bpm, prv_kwargs) -> dict:
    """PRV's resolved settings, with the rate's bound: one bound governs both."""
    overrides = dict(prv_kwargs or {})
    bound = tuple(float(v) for v in hr_range_bpm)
    given = overrides.get("hr_range_bpm")
    if given is not None and tuple(float(v) for v in given) != bound:
        raise ValueError(
            f"prv_kwargs carries hr_range_bpm={tuple(given)!r} against the rate's "
            f"{bound!r}: one bound governs hr_avg and PRV, so pass it once, as "
            "epoch_session's hr_range_bpm"
        )
    overrides["hr_range_bpm"] = bound
    return prv.episode_settings(overrides)


def _quality_skipped(requested: bool, peak_index: np.ndarray, index) -> str | None:
    """Name the reason a requested quality index is absent, or ``None``."""
    if not requested or index is not None:
        return None
    if np.asarray(peak_index).size < 3:
        return "too_few_peaks"
    return "no_template"


def _summarise_nights(time, peak_index_refined, sleep_windows, *, quality_value=None, **prv_kwargs):
    """Per-night PRV for each supplied sleep window.

    The datetime/seconds boundary lives here so :mod:`prv` stays purely numeric
    and testable without a time axis.

    Peak *times* are interpolated from the sample-time axis at the refined
    fractional indices rather than computed as ``t0 + index / fs``. On E4 the
    axis is reconstructed and uniform so the two agree, but a recorded axis
    wanders -- a real Axivity's axis can drift by minutes mid-recording -- and
    reconstructing one here would
    reintroduce exactly the error the project forbids.

    The beat and quality times in seconds are the same for every night, so they
    are computed once, at the first night that needs them (:func:`_seconds_axis`),
    and every night reads the same arrays; :func:`prv.summarise_episode` never
    writes to them.
    """
    import pandas as pd

    stamps = pd.to_datetime(np.asarray(time))
    seconds = None
    rows = []
    for night in sleep_windows.itertuples():
        start, end = getattr(night, "tso_start", None), getattr(night, "tso_end", None)
        summary = dict.fromkeys(prv.PRV_CHANNELS)
        if (
            start is not None
            and end is not None
            and not pd.isna(start)
            and not pd.isna(end)
            and len(stamps) > 1
            and peak_index_refined.size
        ):
            if seconds is None:
                seconds = _seconds_axis(stamps, peak_index_refined, quality=quality_value is not None)
            origin, peak_time_s, quality_time_s = seconds
            summary = prv.summarise_episode(
                peak_time_s,
                start_s=(pd.Timestamp(start).value - origin) / 1e9,
                end_s=(pd.Timestamp(end).value - origin) / 1e9,
                quality_time_s=quality_time_s,
                quality_value=quality_value,
                **prv_kwargs,
            )
        rows.append({"night_date": getattr(night, "night_date", pd.NaT), **summary})

    frame = pd.DataFrame(rows, columns=["night_date", *prv.PRV_CHANNELS])
    for column in ("prv_n_windows_valid", "prv_n_windows_total", "prv_window_length_s"):
        frame[column] = frame[column].astype("Int64")
    return frame


def _seconds_axis(stamps, peak_index_refined, *, quality: bool):
    """``(origin, peak_time_s, quality_time_s)``: the recording's time origin in
    nanoseconds, the beats' times in seconds from it, and every sample's
    (``None`` without ``quality``), as :func:`_summarise_nights` hands them to
    :func:`prv.summarise_episode`.
    """
    origin = stamps[0].value
    axis_ns = np.asarray(stamps.astype("int64"), dtype=float)
    peak_ns = np.interp(peak_index_refined, np.arange(len(stamps)), axis_ns)
    return (
        origin,
        (peak_ns - origin) / 1e9,
        (axis_ns - origin) / 1e9 if quality else None,
    )
