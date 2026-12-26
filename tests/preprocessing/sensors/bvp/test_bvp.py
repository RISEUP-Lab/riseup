"""Tests for the BVP pipeline: beat detection, quality, and the epoch channels.

Built on ``nk.ppg_simulate`` with a known heart rate, so the beat detection can
be checked against a number rather than against itself.
"""

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing.sensors.bvp import beats, epoching, prv, quality

FS = 64.0
SEED = 20260831


def _simulated(duration_s=120, heart_rate=70.0):
    nk = pytest.importorskip("neurokit2")
    return nk.ppg_simulate(
        duration=duration_s,
        sampling_rate=int(FS),
        heart_rate=heart_rate,
        random_state=SEED,
    )


# --- beat detection ---------------------------------------------------------


def test_the_detected_rate_matches_the_simulated_one():
    signal = _simulated(heart_rate=70.0)
    out = beats.detect_beats(signal, fs=FS)
    assert out["rate_bpm"].size > 0
    # Within 3 bpm of the truth: ppg_simulate applies its own rate variability,
    # so exact equality would be asserting something false.
    assert np.median(out["rate_bpm"]) == pytest.approx(70.0, abs=3.0)


def test_implausible_intervals_are_discarded_rather_than_averaged_in():
    signal = _simulated(heart_rate=70.0)
    wide = beats.detect_beats(signal, fs=FS, hr_range_bpm=(30.0, 220.0))
    narrow = beats.detect_beats(signal, fs=FS, hr_range_bpm=(69.0, 71.0))
    assert narrow["beat_index"].size <= wide["beat_index"].size
    assert narrow["n_implausible"] >= wide["n_implausible"]
    # The peak count is a property of the signal and does not move with the
    # plausibility window -- only which intervals are *used* does.
    assert narrow["n_peaks"] == wide["n_peaks"]
    assert ((narrow["rate_bpm"] >= 69.0) & (narrow["rate_bpm"] <= 71.0)).all()


def test_an_interval_implying_210_bpm_is_implausible_by_default():
    """The default range is the beat intervals the hrv-analysis library keeps as
    plausible, 300 to 2000 ms: 30 to 200 beats a minute. A regular train at 210
    bpm (intervals of 0.29 s) leaves PRV no plausible interval, though the old
    upper bound of 220 measured it; one at 190 bpm is measured."""
    assert beats.DEFAULT_HR_RANGE_BPM == (30.0, 200.0)
    rng = np.random.default_rng(SEED)

    def train(bpm):
        times = np.cumsum(60.0 / bpm + rng.normal(0.0, 0.002, int(330 * bpm / 60)))
        return times[times < 300.0]

    def windows(times, **kwargs):
        out = prv.summarise_episode(times, start_s=0.0, end_s=300.0, min_window_quality=None, **kwargs)
        return out["prv_n_windows_valid"]

    fast = train(210)
    assert windows(fast) == 0
    assert windows(fast, hr_range_bpm=(30.0, 220.0)) == 1
    assert windows(train(190)) == 1


def test_a_rate_is_attributed_to_the_beat_that_closes_its_interval():
    # A rate is a property of an interval. Attributing it to the opening beat
    # would place it before the samples it was measured over, which matters at
    # an epoch boundary.
    signal = _simulated(duration_s=60)
    out = beats.detect_beats(signal, fs=FS)
    corrected = out["peak_index_corrected"]
    assert out["beat_index"].size == corrected.size - 1 - out["n_implausible"] - out["n_across_breaks"]
    assert out["beat_index"].min() > corrected.min()


# --- the rate's artefact correction -------------------------------------------


def _with_missed_beats(signal, waves=(30, 60, 90), half_width=24):
    """``signal`` with three pulse waves flattened, so the detector misses them."""
    peaks = beats.detect_beats(signal, fs=FS, peak_correction="none")["peak_index"]
    damaged = signal.copy()
    for k in waves:
        lo, hi = peaks[k] - half_width, peaks[k] + half_width
        damaged[lo:hi] = np.linspace(damaged[lo], damaged[hi], hi - lo)
    return damaged


def test_hr_avg_is_built_from_kubios_corrected_peaks():
    """A missed beat doubles an interval: at 70 bpm the halved rate, ~35 bpm,
    lies inside 30-200 and was averaged into ``hr_avg``. The rate now reads
    NeuroKit2's Kubios-corrected train -- the one ``ppg_peaks(correct_artifacts=
    True)`` returns -- while the detected peaks stay what quality, PRV and
    ``n_peaks`` read."""
    nk = pytest.importorskip("neurokit2")
    damaged = _with_missed_beats(_simulated(duration_s=180, heart_rate=70.0))

    uncorrected = beats.detect_beats(damaged, fs=FS, peak_correction="none")
    corrected = beats.detect_beats(damaged, fs=FS)
    assert (uncorrected["rate_bpm"] < 45.0).any()  # uncorrected, the halved rates pass
    assert corrected["rate_bpm"].min() > 50.0
    assert corrected["peak_index_corrected"].size > corrected["peak_index"].size
    assert corrected["n_flagged"] > 0 and uncorrected["n_flagged"] == 0

    _, info = nk.ppg_peaks(corrected["cleaned"], sampling_rate=FS, correct_artifacts=True)
    np.testing.assert_array_equal(corrected["peak_index_corrected"], info["PPG_Peaks"])
    np.testing.assert_array_equal(corrected["peak_index"], info["PPG_Peaks_Uncorrected"])

    # Only the rate moves: the detected peaks, their count and the refined
    # positions PRV corrects itself are the same either way.
    for key in ("peak_index", "peak_index_refined"):
        np.testing.assert_array_equal(corrected[key], uncorrected[key])
    assert corrected["n_peaks"] == uncorrected["n_peaks"]


def test_an_unknown_peak_correction_is_refused():
    with pytest.raises(ValueError, match="peak_correction must be one of"):
        beats.detect_beats(np.zeros(10), fs=FS, peak_correction="median")


def test_too_few_peaks_yields_no_rate_rather_than_a_fabricated_one():
    out = beats.detect_beats(np.zeros(int(FS) * 5), fs=FS)
    assert out["rate_bpm"].size == 0
    assert out["beat_index"].size == 0


def test_an_empty_signal_is_handled():
    out = beats.detect_beats(np.zeros(0), fs=FS)
    assert out["n_peaks"] == 0
    assert out["rate_bpm"].size == 0


# --- quality ----------------------------------------------------------------


def test_quality_is_returned_per_sample_and_bounded():
    signal = _simulated()
    detected = beats.detect_beats(signal, fs=FS)
    index = quality.pulse_quality(detected["cleaned"], detected["peak_index"], fs=FS)
    assert index is not None
    assert index.size == signal.size
    assert np.nanmax(index) <= 1.0


def test_too_few_pulse_waves_returns_none_rather_than_a_zero_score():
    # A template is an average over pulse waves. "We could not build one" is a
    # different statement from "the quality was zero", and only one of them is
    # true here.
    assert quality.pulse_quality(np.zeros(100), np.array([10, 20]), fs=FS) is None
    assert quality.pulse_quality(np.zeros(0), np.zeros(0, dtype=int), fs=FS) is None


def test_a_recording_neurokit_cannot_template_returns_none_rather_than_raising():
    """A recording can make NeuroKit's template builder raise -- an
    ``IndexError`` once every pulse wave is dropped for a NaN, a
    ``ValueError`` once the beat rate comes out NaN. Both mean "no template
    could be built", which is what ``None`` already says, so neither costs
    the participant."""
    pytest.importorskip("neurokit2")
    detected = beats.detect_beats(_simulated(duration_s=30), fs=FS)
    assert detected["n_peaks"] >= 3

    # Every pulse wave holds a NaN, so no wave survives the template filter.
    holed = detected["cleaned"].copy()
    holed[::20] = np.nan
    assert quality.pulse_quality(holed, detected["peak_index"], fs=FS) is None

    # Peaks past the end of the signal: the beat rate is NaN and NeuroKit's
    # cycle window cannot be sized (``int(NaN)``).
    beyond = np.array([5000, 6000, 7000])
    assert quality.pulse_quality(detected["cleaned"], beyond, fs=FS) is None


def test_an_unknown_quality_method_still_raises():
    # The guard is narrow: an unknown method is refused by name before NeuroKit2
    # is called, and a caller's typo must not read as "no template".
    pytest.importorskip("neurokit2")
    detected = beats.detect_beats(_simulated(duration_s=30), fs=FS)
    with pytest.raises(ValueError, match="quality_method must be one of"):
        quality.pulse_quality(detected["cleaned"], detected["peak_index"], fs=FS, method="nope")


def test_epoch_session_records_why_quality_was_skipped(monkeypatch):
    """The QC record tells "chose not to", "too few beats" and "NeuroKit could
    not template" apart; the column is null in all three and everything else
    on the session is kept."""
    pytest.importorskip("neurokit2")
    from riseup.preprocessing.sensors import bvp

    signal = _simulated(duration_s=180)
    time = pd.date_range("2026-01-01 00:00:00", periods=signal.size, freq="15625000ns")
    chunk = pd.DataFrame({"time": time, "session_id": "s1", "bvp": signal})

    computed = bvp.epoch_session(chunk, epoch_length_s=60, fs=FS)
    assert computed["qc"]["quality_computed"] is True
    assert computed["qc"]["quality_skipped"] is None

    off = bvp.epoch_session(chunk, epoch_length_s=60, fs=FS, compute_quality=False)
    assert off["qc"]["quality_skipped"] is None and off["qc"]["quality_requested"] is False

    monkeypatch.setattr(quality, "pulse_quality", lambda *a, **k: None)
    failed = bvp.epoch_session(chunk, epoch_length_s=60, fs=FS)
    assert failed["qc"]["quality_requested"] is True
    assert failed["qc"]["quality_computed"] is False
    assert failed["qc"]["quality_skipped"] == "no_template"
    assert failed["epochs"]["bvp_quality_mean"].isna().all()
    assert failed["epochs"]["hr_avg"].notna().any()
    pd.testing.assert_series_equal(failed["epochs"]["hr_avg"], computed["epochs"]["hr_avg"])

    few = bvp.epoch_session(chunk.iloc[: int(FS * 2)], epoch_length_s=60, fs=FS)
    assert few["qc"]["quality_skipped"] == "too_few_peaks"


# --- epoching ---------------------------------------------------------------


def _epoch(signal, *, compute_quality=True, epoch_length_s=60):
    time = pd.date_range("2026-01-01 00:00:00", periods=signal.size, freq="15625000ns")
    detected = beats.detect_beats(signal, fs=FS)
    index = (
        quality.pulse_quality(detected["cleaned"], detected["peak_index"], fs=FS)
        if compute_quality
        else None
    )
    return epoching.epoch_bvp(time, detected, index, epoch_length_s=epoch_length_s)


def test_hr_avg_is_populated_and_plausible():
    out = _epoch(_simulated(duration_s=180, heart_rate=70.0))
    assert out["hr_avg"].notna().any()
    assert out["hr_avg"].median() == pytest.approx(70.0, abs=3.0)


def test_hr_avg_is_null_where_no_plausible_beat_was_found():
    # A flat signal has no beats. 0 bpm is not a heart rate.
    out = _epoch(np.zeros(int(FS) * 180))
    assert out["hr_avg"].isna().all()


def test_quality_is_null_when_the_pass_did_not_run():
    # --no-bvp-quality must leave the column null, not fill it with something
    # cheaper and differently defined.
    out = _epoch(_simulated(duration_s=180), compute_quality=False)
    assert out["bvp_quality_mean"].isna().all()
    # And the rate is unaffected: the two are independent.
    assert out["hr_avg"].notna().any()


def test_an_epoch_with_no_detected_peak_has_no_quality():
    """NeuroKit2 holds each pulse wave's score forward to the next detected
    peak, so a pulseless minute would inherit the last wave's score (0.96
    here). An epoch with no detected peak has no quality, and the epochs
    either side keep theirs."""
    signal = _simulated(duration_s=180)
    signal[int(FS) * 60 : int(FS) * 120] = 0.0  # the middle minute: samples, no pulse
    detected = beats.detect_beats(signal, fs=FS)
    index = quality.pulse_quality(detected["cleaned"], detected["peak_index"], fs=FS)
    assert np.nanmean(index[int(FS) * 60 : int(FS) * 120]) > 0.5  # the held score

    out = _epoch(signal)
    assert len(out) == 3
    assert np.isnan(out["bvp_quality_mean"].iloc[1])
    assert out["bvp_quality_mean"].iloc[[0, 2]].notna().all()


def test_an_epoch_covered_by_samples_but_no_beat_still_gets_a_row():
    # Otherwise the epoch would vanish and read downstream as "the BVP stream
    # did not cover this time", which is a different and false claim.
    signal = _simulated(duration_s=180)
    signal[: int(FS) * 60] = 0.0  # first minute: samples present, no pulse
    out = _epoch(signal)
    assert len(out) >= 3
    assert np.isnan(out["hr_avg"].iloc[0])


def test_a_quality_index_of_the_wrong_length_raises():
    signal = _simulated(duration_s=60)
    time = pd.date_range("2026-01-01", periods=signal.size, freq="15625000ns")
    detected = beats.detect_beats(signal, fs=FS)
    with pytest.raises(ValueError, match="quality index has length"):
        epoching.epoch_bvp(time, detected, np.zeros(5), epoch_length_s=60)


def test_an_empty_frame_returns_the_declared_columns():
    out = epoching.epoch_bvp(pd.to_datetime([]), beats.detect_beats(np.zeros(0), fs=FS), None,
                             epoch_length_s=60)
    assert list(out.columns) == ["timestamp", *epoching.BVP_CHANNELS]
    assert out.empty


# --- recording holes -------------------------------------------------------


def _holed_chunk():
    """Three minutes of pulse with a 30-minute hole after the first half."""
    signal = _simulated(duration_s=180)
    offsets = np.arange(signal.size) * 15_625_000
    offsets[signal.size // 2 :] += 1_800 * 1_000_000_000
    time = pd.Timestamp("2026-01-01") + pd.to_timedelta(offsets, unit="ns")
    return pd.DataFrame({"time": time, "session_id": "s1", "bvp": signal}), signal.size // 2


def test_the_beat_interval_spanning_a_hole_gives_no_rate():
    """In sample indices a hole is invisible: the interval spanning it looks
    like any other (about 1 s across 30 minutes) and implies a plausible rate.
    It is dropped and counted; no retained rate's interval spans the hole."""
    pytest.importorskip("neurokit2")
    from riseup.preprocessing.sensors import bvp

    chunk, first_after = _holed_chunk()
    found = bvp.epoch_session(chunk, epoch_length_s=60, fs=FS, compute_quality=False)
    assert found["qc"]["n_breaks"] == 1
    assert found["qc"]["break_seconds"] == pytest.approx(1800.015625)
    assert found["qc"]["parameters"]["max_gap_s"] == pytest.approx(1.5 / FS)
    assert found["qc"]["n_intervals_across_breaks"] == 1

    detected = beats.detect_beats(chunk["bvp"].to_numpy(), fs=FS, breaks=[first_after - 1])
    corrected = detected["peak_index_corrected"]
    opening = corrected[np.searchsorted(corrected, detected["beat_index"]) - 1]
    assert not ((opening < first_after) & (detected["beat_index"] >= first_after)).any()

    # The first beat after the hole closes the spanning interval, so its
    # epoch's rate comes only from the intervals after it.
    epochs = found["epochs"].set_index("timestamp")["hr_avg"]
    after = chunk["time"].iloc[corrected[np.searchsorted(corrected, first_after)]].floor("60s")
    assert np.isfinite(epochs.loc[after])


def test_a_hole_does_not_split_the_detection():
    """Detection still runs over the whole array: NeuroKit's Elgendi detector
    sets its threshold from the mean squared amplitude of the whole array it is
    handed, so splitting it would move peaks everywhere. Bridging the hole with
    a wide tolerance finds the same peaks, and gives the spanning interval its
    rate back."""
    pytest.importorskip("neurokit2")
    from riseup.preprocessing.sensors import bvp

    chunk, _ = _holed_chunk()
    found = bvp.epoch_session(chunk, epoch_length_s=60, fs=FS, compute_quality=False)
    bridged = bvp.epoch_session(
        chunk, epoch_length_s=60, fs=FS, compute_quality=False, max_gap_s=3600.0
    )
    assert bridged["qc"]["n_breaks"] == 0
    assert bridged["qc"]["n_intervals_across_breaks"] == 0
    assert found["qc"]["n_peaks"] == bridged["qc"]["n_peaks"]
    assert bridged["qc"]["n_beats_used"] == found["qc"]["n_beats_used"] + 1


def test_the_rate_correction_does_not_reach_across_a_hole():
    """The Kubios correction runs on each continuous stretch's peaks, so a
    peak it repairs is judged against neighbours on its own side of the hole:
    with a break, the corrected train is the two stretches corrected apart."""
    pytest.importorskip("neurokit2")
    chunk, first_after = _holed_chunk()
    values = chunk["bvp"].to_numpy()
    whole = beats.detect_beats(values, fs=FS, breaks=[first_after - 1])
    peaks = whole["peak_index"]
    apart = np.concatenate([
        beats.kubios_correct(peaks[peaks < first_after], sampling_rate=FS)["peaks"],
        beats.kubios_correct(peaks[peaks >= first_after], sampling_rate=FS)["peaks"],
    ])
    np.testing.assert_array_equal(whole["peak_index_corrected"], apart)
