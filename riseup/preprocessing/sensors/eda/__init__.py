"""Electrodermal activity (EDA) pipeline -- raw skin conductance -> epoch channels.

Three stages, in order, and the order is the design:

1. :mod:`~riseup.preprocessing.sensors.eda.quality` -- Kleckner et al. (2018)'s
   despiking low-pass filter, then their four rules on the filtered signal,
   producing a per-sample validity verdict. The filtered signal feeds the rules
   only; the stages below read the signal as recorded.
2. :mod:`~riseup.preprocessing.sensors.eda.decompose` -- NeuroKit2 tonic/phasic
   separation and SCR detection, run **only inside** the valid spans.
3. :mod:`~riseup.preprocessing.sensors.eda.epoching` -- the four canonical
   ``epochs`` channels.

Quality first, and it masks rather than annotates
-------------------------------------------------

The gate runs *before* the decomposition, not after, and its verdict removes
samples from the filter's input. Two independent reasons, and the weaker one is
the one usually given:

- The 0.05 Hz phasic high-pass has no way to know that the span it is filtering
  contains a minute of off-body noise. Filtering across that junction
  manufactures a step response, and the step is then detected as a genuine SCR.
- The four rules can reject a sizeable share of a session's samples, so this
  is not a rare correction.

What EDA does *not* do is set ``wear_flag`` -- see
:mod:`~riseup.preprocessing.sensors.eda.quality` for why skin contact and wear
are different claims that will legitimately disagree.

NeuroKit2 arrives through the ``riseup[e4]`` extra and is imported **inside**
the functions that need it, so importing this package costs nothing to a caller
who does not have it.
"""

import numpy as np

from ... import rawsignal, timebase
from ...windowing.dense import epochs_per_day
from . import decompose, epoching, quality

__all__ = ["decompose", "epoching", "quality", "epoch_session"]

#: Why rule 3 did not run, as the QC record states it.
RULE_3_SKIPPED_NO_COLUMN: str = "no temperature channel"
RULE_3_SKIPPED_ALL_MISSING: str = "temperature channel holds no value in this session"


def epoch_session(
    chunk,
    *,
    epoch_length_s: int,
    label: str = "",
    fs: float | None = None,
    eda_range_us: tuple[float, float] = quality.DEFAULT_EDA_RANGE_US,
    max_slew_us_per_s: float = quality.DEFAULT_MAX_SLEW_US_PER_S,
    temperature_range_c: tuple[float, float] = quality.DEFAULT_TEMPERATURE_RANGE_C,
    dilation_s: float = quality.DEFAULT_DILATION_S,
    min_segment_s: float = decompose.DEFAULT_MIN_SEGMENT_S,
    max_gap_s: float | None = decompose.DEFAULT_MAX_GAP_S,
    scr_amplitude_min_us: float = decompose.DEFAULT_SCR_AMPLITUDE_MIN_US,
    min_eda_coverage: float = epoching.DEFAULT_MIN_EDA_COVERAGE,
    phasic_method: str = decompose.DEFAULT_PHASIC_METHOD,
    peak_method: str = decompose.DEFAULT_PEAK_METHOD,
    despike: bool = True,
) -> dict:
    """Run the whole EDA chain over one session's frame.

    The entry point ``sensors_extraction._join_modality`` calls. One session,
    never a whole subject: two deployments weeks apart share no baseline, and a
    filter spanning the gap between them would be filtering across a month.

    Parameters
    ----------
    chunk : pd.DataFrame
        One session's rows of the ``"eda"`` raw frame -- ``time``,
        ``session_id``, ``eda`` and, where the device records one,
        ``temperature`` **on the EDA axis**.
    epoch_length_s : int
        Epoch length, matching the accelerometer grid these rows join onto.
        Must divide a day; refused before any signal is processed
        (``epoching.epoch_eda`` says why).
    label : str, optional
        Subject/session label, used only in messages.
    fs : float, optional
        EDA sampling rate in Hz. ``None`` (the default) infers it from the
        median interval of ``time``, which is exact for E4's reconstructed axis.
    eda_range_us, max_slew_us_per_s, temperature_range_c, dilation_s
        Kleckner's four thresholds -- see
        :func:`~riseup.preprocessing.sensors.eda.quality.kleckner_validity`.
    min_segment_s, scr_amplitude_min_us, phasic_method, peak_method
        Decomposition parameters -- see
        :func:`~riseup.preprocessing.sensors.eda.decompose.scr_events`.
    max_gap_s : float, optional
        Longest interval in ``time`` still counted as continuous, in seconds.
        A wider one is a **recording hole**, and a valid span is cut there so
        the phasic filter never runs across it -- see
        :func:`~riseup.preprocessing.timebase.find_breaks`. Default
        :data:`~riseup.preprocessing.sensors.eda.decompose.DEFAULT_MAX_GAP_S`,
        which defers to 1.5 sampling intervals: any genuine discontinuity.
    min_eda_coverage : float, optional
        Coverage below which ``eda_scl_mean`` is null.
    despike : bool, optional
        Run Kleckner's despiking filter before the four rules, as the paper
        does (``quality.despike``), one continuous stretch at a time between
        the recording holes found from ``time``. Default ``True``. ``False``
        scores the signal as recorded. Recorded in the QC record either way,
        under ``parameters.despike``, with the filter's design when it ran.

    Returns
    -------
    dict
        ``epochs``
            ``timestamp`` plus the four EDA channels.
        ``qc``
            The Kleckner rule fractions, the overall valid fraction, whether
            rule 3 ran (``has_temperature``) and, when it did not, why
            (``rule_3_skipped_reason``), the segment count, the recording holes found
            (``n_breaks``/``break_seconds``), the samples the rules scored
            unfiltered (``n_samples_unfiltered``: every sample when
            ``despike`` is off, otherwise those in a stretch shorter than the
            filter) and the parameters actually used -- the last because
            there is no per-row slot for them and a threshold nobody recorded
            is a threshold nobody can reproduce.

    Raises
    ------
    ValueError
        If ``epoch_length_s`` does not divide a day.

    Notes
    -----
    A ``temperature`` column holding no value in this session is treated as
    no column: rule 3 does not run, rather than flagging every sample for a
    missing temperature. A participant whose sessions disagree on the channel
    reaches here that way, the concatenated EDA frame carrying the column as
    all-``NaN`` for the session without it.

    A session whose axis is one uninterrupted block -- every E4 session, by
    construction of ``datasets/e4/adapt.build_time_axis`` -- has no break, so
    ``max_gap_s`` cannot change its output whatever it is set to.
    """
    # Refused here, before the filter and the decomposition, rather than only
    # where epoching would meet it at the end.
    epochs_per_day(epoch_length_s)
    time = chunk[rawsignal.TIME_COLUMN].to_numpy()
    values = chunk[rawsignal.EDA_COLUMN].to_numpy(dtype=float)
    temperature, rule_3_skipped_reason = _session_temperature(chunk)

    if fs is None:
        fs = timebase.infer_sampling_rate(time, label=f"{label} EDA")

    # Where the device stopped recording. Kleckner's rules say which samples
    # are usable; this says where there are no samples at all, and both end a
    # segment. The despiking filter is cut at them, so it never smooths across
    # a hole. The verdict below is deliberately NOT told about them: rule 2's
    # slew across a hole can only ever mark a junction sample invalid, which is
    # conservative, and the published rules stay applied verbatim.
    breaks = timebase.find_breaks(time, fs=fs, max_gap_s=max_gap_s)

    # The filtered signal feeds the four rules and nothing else: the SCR
    # detection and `eda_scl_mean` below read `values`, the signal as recorded.
    if despike:
        despiked = quality.despike(values, fs=fs, breaks=breaks["index"])
        rule_input = despiked["eda"]
        n_samples_unfiltered = despiked["n_samples_unfiltered"]
        despike_record = {"applied": True, **despiked["design"]}
    else:
        rule_input = values
        n_samples_unfiltered = int(values.size)
        despike_record = {"applied": False}

    verdict = quality.kleckner_validity(
        rule_input,
        temperature,
        fs=fs,
        eda_range_us=eda_range_us,
        max_slew_us_per_s=max_slew_us_per_s,
        temperature_range_c=temperature_range_c,
        dilation_s=dilation_s,
    )
    events = decompose.scr_events(
        values,
        verdict["valid"],
        fs=fs,
        scr_amplitude_min_us=scr_amplitude_min_us,
        min_segment_s=min_segment_s,
        phasic_method=phasic_method,
        peak_method=peak_method,
        breaks=breaks["index"],
    )
    epochs = epoching.epoch_eda(
        time,
        values,
        verdict["valid"],
        events,
        epoch_length_s=epoch_length_s,
        min_eda_coverage=min_eda_coverage,
    )

    return {
        "epochs": epochs,
        "qc": {
            "fs": float(fs),
            "n_samples": int(values.size),
            "valid_fraction": verdict["valid_fraction"],
            "rule_fractions": verdict["rule_fractions"],
            "has_temperature": verdict["has_temperature"],
            # Why rule 3 did not run, or None when it did.
            "rule_3_skipped_reason": rule_3_skipped_reason,
            "n_segments": events["n_segments"],
            # The recording holes inside this session: how many, and how much
            # wall clock they span. The accelerometer path has recorded the
            # same fact as `n_unmatched` in its resampling provenance since it
            # existed; this closes the asymmetry.
            "n_breaks": int(breaks["index"].size),
            "break_seconds": float(breaks["gap_s"].sum()),
            "analysable_fraction": events["analysable_fraction"],
            "n_scr": int(events["peak_index"].size),
            "n_samples_unfiltered": int(n_samples_unfiltered),
            # The provenance of every number above. Recording-grain, because
            # these are run-level constants and widening `epochs` by five
            # parameter columns to say so would be worse.
            "parameters": {
                "eda_range_us": list(eda_range_us),
                "max_slew_us_per_s": max_slew_us_per_s,
                "temperature_range_c": list(temperature_range_c),
                "dilation_s": dilation_s,
                "min_segment_s": min_segment_s,
                # Resolved, never the caller's `None`: a QC record saying
                # "default" names no number, and this one changes SCR counts.
                "max_gap_s": float(breaks["max_gap_s"]),
                "scr_amplitude_min_us": scr_amplitude_min_us,
                "min_eda_coverage": min_eda_coverage,
                "phasic_method": phasic_method,
                "peak_method": peak_method,
                # False at the E4's 4 Hz: NeuroKit's cleaner is a no-op at or
                # below 6 Hz and is not called (decompose.EDA_CLEAN_MIN_FS_HZ).
                "eda_cleaned": events["eda_cleaned"],
                # Kleckner's despiking filter: whether it ran before the rules
                # and, when it did, its design (quality.despiking_filter).
                "despike": despike_record,
            },
        },
    }


def _session_temperature(chunk) -> tuple:
    """The session's temperature on the EDA axis, or ``None`` and why rule 3 cannot run.

    A column with no value is no channel. Scored as present, every sample's
    temperature would be missing and rule 3 would invalidate the whole session,
    reporting a measured 0 % valid where nothing was measured.

    Returns
    -------
    tuple of (numpy.ndarray or None, str or None)
        The temperature, and ``None``; or ``None`` and the reason
        (:data:`RULE_3_SKIPPED_NO_COLUMN`, :data:`RULE_3_SKIPPED_ALL_MISSING`).
    """
    if rawsignal.TEMPERATURE_COLUMN not in chunk.columns:
        return None, RULE_3_SKIPPED_NO_COLUMN
    temperature = chunk[rawsignal.TEMPERATURE_COLUMN].to_numpy(dtype=float)
    if np.isnan(temperature).all():
        return None, RULE_3_SKIPPED_ALL_MISSING
    return temperature, None
