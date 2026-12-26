"""Tests for SCR detection and the epoch channels it feeds.

The load-bearing test in this file is
:func:`test_the_scr_count_does_not_depend_on_how_the_signal_is_chunked`. It
pins the reason this package does not simply call ``nk.eda_peaks`` with a
threshold: NeuroKit's ``amplitude_min`` is *relative to the largest response in
the array passed*, so the same signal analysed in one call and in twelve gives
wildly different counts: called per minute, an hour of signal gives many
times the responses of one call.
"""

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing.sensors.eda import decompose, epoching

FS = 4.0
SEED = 20260831


def _simulated(duration_s=600, scr_number=12):
    """A seeded synthetic EDA trace, via NeuroKit's own simulator."""
    nk = pytest.importorskip("neurokit2")
    return nk.eda_simulate(
        duration=duration_s,
        sampling_rate=int(FS),
        scr_number=scr_number,
        drift=0.01,
        random_state=SEED,
    )


# --- contiguous_segments ----------------------------------------------------


def test_only_runs_at_least_min_segment_s_long_are_returned():
    valid = np.zeros(400, dtype=bool)
    valid[0:40] = True  # 10 s at 4 Hz -- too short
    valid[100:340] = True  # 60 s -- exactly long enough
    segments = decompose.contiguous_segments(valid, fs=FS, min_segment_s=60.0)
    assert segments == [(100, 340)]


def test_a_fully_valid_signal_is_one_segment():
    assert decompose.contiguous_segments(
        np.ones(400, dtype=bool), fs=FS, min_segment_s=60.0
    ) == [(0, 400)]


def test_a_fully_invalid_signal_yields_no_segments():
    assert decompose.contiguous_segments(
        np.zeros(400, dtype=bool), fs=FS, min_segment_s=60.0
    ) == []


# --- recording holes --------------------------------------------------------
#
# A break says "there are no samples here at all", which `valid` cannot express:
# Kleckner's rules speak about samples that exist. Both must end a segment,
# because the decomposition indexes by sample position.


def test_a_break_ends_a_segment_even_where_every_sample_is_valid():
    valid = np.ones(800, dtype=bool)
    assert decompose.contiguous_segments(valid, fs=FS, min_segment_s=60.0) == [(0, 800)]
    assert decompose.contiguous_segments(
        valid, fs=FS, min_segment_s=60.0, breaks=[399]
    ) == [(0, 400), (400, 800)]


def test_a_piece_left_too_short_by_a_break_is_dropped_and_its_sibling_kept():
    # The break falls 10 s before the end, so the tail cannot be decomposed
    # while the head still can. Dropping the tail is the honest answer: at
    # 4 Hz the 0.05 Hz high-pass has not settled in 10 s.
    segments = decompose.contiguous_segments(
        np.ones(800, dtype=bool), fs=FS, min_segment_s=60.0, breaks=[759]
    )
    assert segments == [(0, 760)]


def test_several_breaks_inside_one_run_all_cut():
    segments = decompose.contiguous_segments(
        np.ones(1200, dtype=bool), fs=FS, min_segment_s=60.0, breaks=[399, 799]
    )
    assert segments == [(0, 400), (400, 800), (800, 1200)]


def test_breaks_outside_a_run_do_not_split_it():
    valid = np.zeros(800, dtype=bool)
    valid[400:800] = True
    # A break in the invalid stretch has no run to cut.
    assert decompose.contiguous_segments(
        valid, fs=FS, min_segment_s=60.0, breaks=[100]
    ) == [(400, 800)]


@pytest.mark.parametrize("breaks", [None, []])
def test_no_breaks_reproduces_the_unsplit_result(breaks):
    valid = np.ones(800, dtype=bool)
    assert decompose.contiguous_segments(
        valid, fs=FS, min_segment_s=60.0, breaks=breaks
    ) == [(0, 800)]


def test_the_step_across_a_hole_is_not_detected_as_a_response():
    """The reason this exists at all.

    Two clean EDA stretches recorded either side of a gap differ in tonic level
    -- entirely ordinary, since the device was off the wrist in between.
    Concatenated and high-passed as one array, that level change is a step, and
    the step is detected as a skin conductance response that nothing recorded.

    The two stretches here are the *same* simulated trace, so the honest answer
    is knowable exactly: each half must yield the same responses at the same
    amplitudes. Welded, the junction instead fabricates three responses -- one
    of them the largest in the whole array -- and distorts the amplitude of the
    genuine response that follows it.
    """
    pytest.importorskip("neurokit2")
    before = _simulated(duration_s=300, scr_number=3)
    after = _simulated(duration_s=300, scr_number=3) + 5.0  # a higher tonic level
    values = np.concatenate([before, after])
    valid = np.ones(values.size, dtype=bool)
    junction = before.size - 1

    welded = decompose.scr_events(values, valid, fs=FS)
    cut = decompose.scr_events(values, valid, fs=FS, breaks=[junction])

    # Cut: the two halves are the same signal, so they must give the same
    # answer. Anything else would mean the split itself changed a measurement.
    head = cut["peak_index"][cut["peak_index"] <= junction]
    tail = cut["peak_index"][cut["peak_index"] > junction]
    assert np.array_equal(head, tail - before.size)
    amplitudes = cut["amplitude"]
    assert np.allclose(amplitudes[: head.size], amplitudes[head.size :])

    # Welded: extra responses appear at the junction and nowhere else.
    settling = int(round(20 * FS))  # the 0.05 Hz high-pass settling time
    near = lambda peaks: peaks[np.abs(peaks - junction) <= settling]
    assert near(welded["peak_index"]).size > near(cut["peak_index"]).size

    # The fabricated one is the largest response in the array -- a level change
    # across a hole dwarfs any real response, which is what makes this a
    # measurement nobody made rather than a small bias.
    loudest = welded["peak_index"][np.argmax(welded["amplitude"])]
    assert abs(loudest - junction) <= settling
    assert welded["amplitude"].max() > cut["amplitude"].max()

    # Away from the junction nothing moves: this cuts a segment, it does not
    # re-filter the signal. The guard band is twice the nominal settling time,
    # because the step's ringing outlasts it -- measured here, the furthest
    # fabricated response sits 23.75 s past the hole against a nominal 20 s.
    guard = 2 * settling
    far = lambda ev: ev["peak_index"][np.abs(ev["peak_index"] - junction) > guard]
    assert np.array_equal(far(welded), far(cut))


def test_a_break_splits_the_segment_count_the_qc_reports():
    values = np.concatenate([_simulated(duration_s=300), _simulated(duration_s=300)])
    valid = np.ones(values.size, dtype=bool)
    assert decompose.scr_events(values, valid, fs=FS)["n_segments"] == 1
    assert decompose.scr_events(values, valid, fs=FS, breaks=[1199])["n_segments"] == 2


# --- the absolute amplitude criterion ---------------------------------------


def test_the_scr_count_does_not_depend_on_how_the_signal_is_chunked():
    """The regression test for NeuroKit's relative ``amplitude_min``.

    A threshold expressed as a fraction of the largest response present makes
    the count a function of call structure rather than of the signal. An
    absolute microsiemens criterion makes it a function of the signal, which is
    what a canonical column has to be.

    Exact equality is not asserted: the phasic high-pass has an edge transient
    at every chunk boundary, so a response within a second or two of a cut can
    legitimately move. A tolerance of one response per boundary is the honest
    claim, and it is still far tighter than the many-fold spread the relative
    threshold produces.
    """
    signal = _simulated(duration_s=1200, scr_number=24)

    whole = decompose.scr_events(signal, fs=FS, min_segment_s=10.0)
    counts = {1: whole["peak_index"].size}
    for n_chunks in (4, 12):
        total = 0
        for chunk in np.array_split(signal, n_chunks):
            total += decompose.scr_events(chunk, fs=FS, min_segment_s=10.0)["peak_index"].size
        counts[n_chunks] = total

    assert counts[1] > 0, "the fixture produced no responses at all"
    for n_chunks, count in counts.items():
        assert abs(count - counts[1]) <= n_chunks, (
            f"chunking into {n_chunks} changed the count from {counts[1]} to {count}; "
            "the amplitude criterion is behaving relatively, not absolutely"
        )


def test_raising_the_absolute_threshold_can_only_remove_responses():
    signal = _simulated()
    low = decompose.scr_events(signal, fs=FS, min_segment_s=10.0, scr_amplitude_min_us=0.01)
    high = decompose.scr_events(signal, fs=FS, min_segment_s=10.0, scr_amplitude_min_us=0.5)
    assert high["peak_index"].size <= low["peak_index"].size
    # And every retained response clears the bar it was filtered against.
    assert (high["amplitude"] >= 0.5).all()
    assert (low["amplitude"] >= 0.01).all()


def test_decomposition_runs_only_inside_valid_spans():
    signal = _simulated()
    valid = np.ones(signal.size, dtype=bool)
    valid[: signal.size // 2] = False

    out = decompose.scr_events(signal, valid, fs=FS, min_segment_s=10.0)
    assert not out["analysable"][: signal.size // 2].any()
    assert out["analysable"][signal.size // 2 :].all()
    # No response may be attributed to a sample that was never analysed.
    assert (out["peak_index"] >= signal.size // 2).all()


def test_a_signal_with_no_analysable_span_reports_nothing_analysed():
    signal = _simulated()
    out = decompose.scr_events(signal, np.zeros(signal.size, dtype=bool), fs=FS)
    assert out["n_segments"] == 0
    assert out["peak_index"].size == 0
    assert not out["analysable"].any()


def test_a_validity_mask_of_the_wrong_length_raises():
    signal = _simulated(duration_s=120)
    with pytest.raises(ValueError, match="valid has length"):
        decompose.scr_events(signal, np.ones(5, dtype=bool), fs=FS)


# --- epoching ---------------------------------------------------------------


def _epoch_inputs(signal, valid=None, min_segment_s=10.0):
    time = pd.date_range("2026-01-01 00:00:00", periods=signal.size, freq="250ms")
    valid = np.ones(signal.size, dtype=bool) if valid is None else valid
    events = decompose.scr_events(signal, valid, fs=FS, min_segment_s=min_segment_s)
    return time, valid, events


def test_an_epoch_with_no_analysable_segment_gets_null_scr_not_zero():
    """Absence must not look like data, in one column.

    ``0`` asserts "no response happened here", which is a measurement. We did
    not make it, so the honest value is null.
    """
    signal = _simulated(duration_s=600)
    valid = np.ones(signal.size, dtype=bool)
    valid[: int(120 * FS)] = False  # the first two minutes are unusable
    time, valid, events = _epoch_inputs(signal, valid)

    out = epoching.epoch_eda(time, signal, valid, events, epoch_length_s=60)
    assert out["eda_scr_count"].iloc[:2].isna().all()
    assert out["eda_scr_amplitude_sum"].iloc[:2].isna().all()
    # And an epoch that WAS analysed keeps a genuine zero where it earned one.
    analysed = out["eda_scr_count"].iloc[2:]
    assert analysed.notna().all()


def test_scl_is_reported_from_a_valid_span_too_short_to_decompose():
    """The point of computing the tonic level as a sample statistic.

    A 30 s valid run cannot be decomposed -- the 0.05 Hz high-pass has not
    settled -- but it still has a mean level, and discarding it would throw away
    the channel with the strongest free-living evidence behind it.
    """
    signal = _simulated(duration_s=300)
    valid = np.zeros(signal.size, dtype=bool)
    valid[: int(45 * FS)] = True  # 45 s: over the 0.5 coverage bar, under 60 s
    # The real default, so the span is genuinely too short to decompose.
    time, valid, events = _epoch_inputs(signal, valid, min_segment_s=60.0)
    assert events["n_segments"] == 0

    out = epoching.epoch_eda(
        time, signal, valid, events, epoch_length_s=60, min_eda_coverage=0.5
    )
    assert out["eda_scl_mean"].iloc[0] == pytest.approx(signal[valid].mean())
    assert out["eda_scr_count"].iloc[0] is not None
    assert np.isnan(out["eda_scr_count"].iloc[0])


def test_scl_is_null_below_the_coverage_threshold():
    signal = _simulated(duration_s=300)
    valid = np.zeros(signal.size, dtype=bool)
    valid[: int(20 * FS)] = True  # 20 of 60 s -- a third, under 0.5
    time, valid, events = _epoch_inputs(signal, valid)

    out = epoching.epoch_eda(
        time, signal, valid, events, epoch_length_s=60, min_eda_coverage=0.5
    )
    assert np.isnan(out["eda_scl_mean"].iloc[0])
    # But the fraction itself is always reported: it is the measurement.
    assert out["eda_valid_fraction"].iloc[0] == pytest.approx(1 / 3, abs=0.01)


def test_scl_averages_only_valid_samples():
    signal = np.concatenate([np.full(120, 5.0), np.full(120, 100.0)])
    valid = np.concatenate([np.ones(120, dtype=bool), np.zeros(120, dtype=bool)])
    time, valid, events = _epoch_inputs(signal, valid)
    out = epoching.epoch_eda(time, signal, valid, events, epoch_length_s=60)
    # 120 samples at 4 Hz = 30 s, so this is the first epoch's whole valid half.
    assert out["eda_scl_mean"].iloc[0] == pytest.approx(5.0)


def test_scr_counts_sum_to_the_number_of_events_detected():
    # Each response is attributed to exactly one epoch -- the one its peak falls
    # in -- which is what makes eda_scr_count a legitimate _SUM_CHANNEL.
    signal = _simulated(duration_s=900, scr_number=20)
    time, valid, events = _epoch_inputs(signal)
    out = epoching.epoch_eda(time, signal, valid, events, epoch_length_s=60)
    assert out["eda_scr_count"].sum() == pytest.approx(events["peak_index"].size)
    assert out["eda_scr_amplitude_sum"].sum() == pytest.approx(events["amplitude"].sum())


def test_an_out_of_range_coverage_threshold_raises():
    signal = _simulated(duration_s=120)
    time, valid, events = _epoch_inputs(signal)
    with pytest.raises(ValueError, match="must be a share from 0 to 1"):
        epoching.epoch_eda(time, signal, valid, events, epoch_length_s=60, min_eda_coverage=1.5)


# --- the cleaner is a no-op at 4 Hz, and the record says so -----------------


def test_at_four_hertz_the_cleaner_does_not_run_and_the_result_says_so():
    """NeuroKit's `_eda_clean_neurokit` returns its input unchanged when
    `sampling_rate <= 6`, so it is not called there, and the QC block never
    presents a cleaning step that did not run."""
    signal = _simulated()
    at_4 = decompose.scr_events(signal, fs=FS)
    assert at_4["eda_cleaned"] is False
    assert FS <= decompose.EDA_CLEAN_MIN_FS_HZ
    # Same signal declared at a rate above the threshold: the cleaner runs.
    at_32 = decompose.scr_events(signal, fs=32.0)
    assert at_32["eda_cleaned"] is True


# --- an epoch length that does not divide a day ------------------------------


def test_bin_events_refuses_a_length_that_does_not_tile_a_day():
    """Without the refusal, responses off the Grouper's grid were dropped silently.

    ``floor`` anchors 7 s bins at the Unix epoch and ``pd.Grouper`` at the
    first day's midnight; 86,400 is not a multiple of 7, so the two grids
    disagree and a response could land in no epoch at all.
    """
    index = pd.date_range("2026-01-01", periods=3, freq="7s")
    with pytest.raises(ValueError, match="divide 86400"):
        epoching._bin_events(index[:1], [0.1], index=index, epoch_length_s=7)
    # Refused with no response to bin, too: the rule is about the grid.
    with pytest.raises(ValueError, match="divide 86400"):
        epoching._bin_events([], [], index=index, epoch_length_s=7)


@pytest.mark.parametrize("epoch_length_s", [7, 3601, 0])
def test_epoch_eda_refuses_a_length_that_does_not_tile_a_day(epoch_length_s):
    signal = np.full(400, 2.0)
    time, valid, events = _epoch_inputs(signal)
    with pytest.raises(ValueError, match="divide 86400"):
        epoching.epoch_eda(time, signal, valid, events, epoch_length_s=epoch_length_s)


@pytest.mark.parametrize("epoch_length_s", [1, 30, 60, 300, 3600])
def test_lengths_that_tile_a_day_bin_every_response(epoch_length_s):
    signal = _simulated(duration_s=900, scr_number=20)
    time, valid, events = _epoch_inputs(signal)
    out = epoching.epoch_eda(time, signal, valid, events, epoch_length_s=epoch_length_s)
    assert out["eda_scr_count"].sum() == pytest.approx(events["peak_index"].size)


# --- pins on the wrapped library ---------------------------------------------


def test_neurokit_s_highpass_phasic_is_a_zero_phase_second_order_butterworth_at_0_05_hz():
    """What ``phasic_method="highpass"`` computes in the installed NeuroKit2.

    The cut-off, the order and the zero phase are NeuroKit's defaults, inherited
    and not recorded per row; an upgrade that changed any of them would move
    every SCR count, so the equality is pinned against scipy's own filter.
    """
    nk = pytest.importorskip("neurokit2")
    from scipy import signal

    assert decompose.DEFAULT_PHASIC_METHOD == "highpass"
    eda = _simulated(duration_s=600)
    phasic = nk.eda_phasic(eda, sampling_rate=FS, method="highpass")["EDA_Phasic"].to_numpy()
    sos = signal.butter(2, decompose.PHASIC_HIGHPASS_CUTOFF_HZ, btype="highpass", output="sos", fs=FS)
    np.testing.assert_allclose(phasic, signal.sosfiltfilt(sos, eda), rtol=0, atol=1e-12)
    assert decompose.PHASIC_HIGHPASS_CUTOFF_HZ == 0.05


def test_the_neurokit2_values_the_rate_checks_rest_on_are_the_installed_ones():
    """``check_scr_rate`` refuses rates and stretch lengths by NeuroKit2's own values: the high-pass cut-off
    (0.05 Hz) and the running median's window (4 s). Pinned by NeuroKit2's defaults and by what its median method
    computes, so an upgrade that moved either fails here rather than leaving the refusals wrong."""
    import importlib
    import inspect

    nk = pytest.importorskip("neurokit2")
    from scipy import signal

    # The module, not the function the package exports under the same name.
    phasic_module = importlib.import_module("neurokit2.eda.eda_phasic")

    defaults = {name: inspect.signature(f).parameters for name, f in (
        ("highpass", phasic_module._eda_phasic_highpass), ("median", phasic_module._eda_phasic_mediansmooth))}
    assert defaults["highpass"]["cutoff"].default == decompose.PHASIC_HIGHPASS_CUTOFF_HZ == 0.05
    assert defaults["median"]["smoothing_factor"].default == decompose.PHASIC_MEDIAN_WINDOW_S == 4.0
    eda = _simulated(duration_s=600)
    tonic = nk.eda_phasic(eda, sampling_rate=FS, method="smoothmedian")["EDA_Tonic"].to_numpy()
    window = int(decompose.PHASIC_MEDIAN_WINDOW_S * FS)
    np.testing.assert_allclose(tonic, signal.medfilt(eda, kernel_size=window | 1), rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    ("fs", "method", "fewest"),
    [
        (1.0, "highpass", decompose.PHASIC_HIGHPASS_MIN_SAMPLES),
        (4.0, "highpass", decompose.PHASIC_HIGHPASS_MIN_SAMPLES),
        (8.0, "highpass", decompose.EDA_CLEAN_MIN_SAMPLES),
        (64.0, "highpass", decompose.EDA_CLEAN_MIN_SAMPLES),
        (1.0, "smoothmedian", 4),
        (4.0, "smoothmedian", 16),
        (8.0, "smoothmedian", 32),
    ],
)
def test_the_fewest_samples_neurokit2_processes_are_the_bound_the_check_reads(fs, method, fewest):
    """A stretch one sample shorter than the bound stops inside NeuroKit2 or SciPy; one of the bound's length is
    processed. The high-pass bound is SciPy's padding of a second-order filter run both ways (9 samples), the
    cleaning filter's (above 6 Hz) a fourth-order one's (15); the median's is its window."""
    nk = pytest.importorskip("neurokit2")
    assert decompose._shortest_stretch(fs, method)[0] == fewest

    def run(n):
        segment = 2 + 0.1 * np.sin(np.arange(n) / fs)
        cleaned = nk.eda_clean(segment, sampling_rate=fs) if fs > decompose.EDA_CLEAN_MIN_FS_HZ else segment
        nk.eda_phasic(cleaned, sampling_rate=fs, method=method)

    with pytest.raises((ValueError, TypeError)):
        run(fewest - 1)
    run(fewest)


@pytest.mark.parametrize(
    ("fs", "refused", "accepted"),
    [(4.0, 2.25, 2.3), (1.0, 9.0, 9.5), (2.0, 4.5, 5.0), (8.0, 1.875, 1.9)],
)
def test_a_shortest_stretch_too_short_to_filter_is_refused_at_its_rate(fs, refused, accepted):
    """``ceil(min_segment_s * fs)`` samples is the shortest stretch kept, and it must reach the bound at that rate:
    above 2.25 s at 4 Hz with the default method, 9 s at 1 Hz, and 15/8 s at 8 Hz, where the cleaning filter's 16
    samples bind."""
    with pytest.raises(ValueError, match=rf"min_segment_s must be above {refused:g} s at {fs:g} Hz"):
        decompose.check_scr_rate(fs, min_segment_s=refused)
    decompose.check_scr_rate(fs, min_segment_s=accepted)
    decompose.check_scr_rate(fs)  # no stretch length given, nothing to check


def test_scr_events_refuses_a_too_short_stretch_before_any_is_analysed():
    """The refusal comes from RISE UP, naming the setting, instead of from inside SciPy partway through."""
    pytest.importorskip("neurokit2")
    eda = _simulated(duration_s=600)
    with pytest.raises(ValueError, match="min_segment_s must be above 2.25 s at 4 Hz, got 1.0"):
        decompose.scr_events(eda, fs=FS, min_segment_s=1.0)
    # Stretches of exactly ten samples, the fewest the filter takes, are analysed.
    valid = np.tile(np.r_[np.ones(10, bool), np.zeros(5, bool)], 160)
    events = decompose.scr_events(eda, valid, fs=FS, min_segment_s=2.5)
    assert events["n_segments"] == 160


def test_neurokit_still_raises_on_a_span_with_no_peak():
    """The failure ``_peaks_or_none`` exists for; if NeuroKit stops raising, revisit it."""
    nk = pytest.importorskip("neurokit2")
    with pytest.raises(ValueError):
        nk.eda_peaks(np.zeros(400), sampling_rate=FS, method="neurokit", amplitude_min=0.0)


def test_a_flat_span_was_analysed_and_earns_zero_not_null():
    """The flat-span fallback: no peak at all is a measured zero.

    A flat conductance has a phasic component of exactly zero and no local
    maximum, NeuroKit raises, and ``_peaks_or_none`` returns ``None``. The span
    was still decomposed, so its epochs report 0 responses -- while an epoch
    no analysable span covered reports null.
    """
    nk = pytest.importorskip("neurokit2")
    flat_phasic = np.zeros(int(120 * FS))
    assert decompose._peaks_or_none(nk, flat_phasic, fs=FS, peak_method="neurokit") is None

    signal = np.full(int(300 * FS), 2.0)
    valid = np.ones(signal.size, dtype=bool)
    valid[: int(60 * FS)] = False  # the first epoch is never analysed
    time, valid, events = _epoch_inputs(signal, valid, min_segment_s=60.0)
    assert events["n_segments"] == 1
    assert events["peak_index"].size == 0

    out = epoching.epoch_eda(time, signal, valid, events, epoch_length_s=60)
    assert np.isnan(out["eda_scr_count"].iloc[0])
    assert np.isnan(out["eda_scr_amplitude_sum"].iloc[0])
    assert (out["eda_scr_count"].iloc[1:] == 0.0).all()
    assert (out["eda_scr_amplitude_sum"].iloc[1:] == 0.0).all()
