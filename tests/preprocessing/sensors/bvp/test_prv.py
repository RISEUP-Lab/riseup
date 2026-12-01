"""Nocturnal pulse-rate variability, and the 64 Hz timing problem it rests on.

The claim this module makes, and the first test below:

    At an E4's 64 Hz one sample is 15.6 ms, so peaks rounded to whole samples
    carry timing error that **inflates RMSSD** -- a bias, not noise. Parabolic
    sub-sample refinement removes it.

That is measured here on a synthetic pulse waveform with beats at *known*
non-integer sample positions, because it is the reason `beats.detect_beats`
returns peak positions twice and the reason `hr_avg` deliberately reads the
other one.

The rest pins the window tiling, the validity rules, and the rule that a
measurement which does not exist comes back null rather than zero.
"""

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing import schema
from riseup.preprocessing.sensors.bvp import beats, prv


FS = 64.0


def _pulse_signal(beat_times_s, *, duration_s, fs=FS):
    """A PPG-like waveform with systolic peaks at the given times.

    Deliberately asymmetric -- a narrow systolic peak plus a dicrotic shoulder --
    so peak detection has something realistically broad to find rather than a
    spike that would flatter the refinement.
    """
    n = int(duration_s * fs)
    t = np.arange(n) / fs
    signal = np.zeros(n)
    for beat in beat_times_s:
        d = t - beat
        signal += np.exp(-((d / 0.055) ** 2)) + 0.35 * np.exp(-(((d - 0.20) / 0.09) ** 2))
    return signal


def _beat_times(rmssd_ms, *, duration_s, seed, hr=60):
    rng = np.random.default_rng(seed)
    mean_rr = 60.0 / hr
    count = int(duration_s / mean_rr) + 20
    rr = mean_rr + rng.normal(0, rmssd_ms / 1000 / np.sqrt(2), count)
    times = np.cumsum(rr)
    return times[times < duration_s - 2]


# --- the measurement the whole design rests on ------------------------------


def test_refinement_recovers_beat_timing_lost_to_64_hz_sampling():
    truth = _beat_times(40, duration_s=300.0, seed=1)
    signal = _pulse_signal(truth, duration_s=300.0)

    def timing_rmse(method):
        found = beats.detect_beats(signal, fs=FS, peak_refinement=method)
        seconds = found["peak_index_refined"] / FS
        error = np.array([np.min(np.abs(truth - s)) for s in seconds])
        error = error[error < 0.15]  # drop anything that matched no real beat
        return float(np.sqrt(np.mean(error**2))) * 1000.0

    raw, refined = timing_rmse("none"), timing_rmse("parabolic")

    # Rounding to whole samples is uniform quantisation over one 15.6 ms sample,
    # so its RMS error is 15.6/sqrt(12) = 4.5 ms. Measured 4.50.
    assert 3.5 < raw < 5.5
    # Refinement takes it to well under a millisecond. Measured 0.21.
    assert refined < 1.0
    assert refined < raw / 5


def test_the_rate_path_does_not_use_the_refined_peaks():
    """`hr_avg` must be unchanged by refinement -- a mean rate is essentially
    unbiased under zero-mean jitter, so there is nothing to gain, and changing
    it would break byte-identity with every store already written."""
    signal = _pulse_signal(_beat_times(40, duration_s=120.0, seed=2), duration_s=120.0)
    with_refinement = beats.detect_beats(signal, fs=FS, peak_refinement="parabolic")
    without = beats.detect_beats(signal, fs=FS, peak_refinement="none")

    np.testing.assert_array_equal(with_refinement["beat_index"], without["beat_index"])
    np.testing.assert_array_equal(with_refinement["rate_bpm"], without["rate_bpm"])
    np.testing.assert_array_equal(with_refinement["peak_index"], without["peak_index"])
    # ...and the refined column is the one that actually differs.
    assert not np.array_equal(
        with_refinement["peak_index_refined"], without["peak_index_refined"]
    )


# --- refine_peaks itself ----------------------------------------------------


def test_a_known_sub_sample_apex_is_recovered_exactly():
    x = np.arange(21.0)
    signal = -((x - 10.25) ** 2)
    assert beats.refine_peaks(signal, [10], method="parabolic")[0] == pytest.approx(10.25)


def test_a_flat_or_non_concave_apex_keeps_its_integer_index():
    # A parabola through a flat triplet has no vertex; the honest answer is the
    # index that was found, not one extrapolated from a zero curvature.
    assert beats.refine_peaks(np.ones(21), [10], method="parabolic")[0] == 10.0


def test_edge_peaks_are_not_extrapolated():
    x = np.arange(21.0)
    signal = -((x - 10.25) ** 2)
    np.testing.assert_array_equal(
        beats.refine_peaks(signal, [0, 20], method="parabolic"), [0.0, 20.0]
    )


def test_none_returns_the_integer_positions():
    x = np.arange(21.0)
    np.testing.assert_array_equal(
        beats.refine_peaks(-((x - 10.25) ** 2), [10], method="none"), [10.0]
    )


def test_an_unknown_refinement_method_is_refused():
    with pytest.raises(ValueError, match="method must be one of"):
        beats.refine_peaks(np.zeros(10), [5], method="cubic")


# --- window tiling ----------------------------------------------------------


def test_windows_are_consecutive_and_non_overlapping():
    bounds = prv.window_bounds(0.0, 1500.0, 300.0)
    assert bounds == [(0.0, 300.0), (300.0, 600.0), (600.0, 900.0),
                      (900.0, 1200.0), (1200.0, 1500.0)]


def test_a_trailing_remainder_is_dropped_not_measured_short():
    """An RMSSD over a 90-second offcut is a different quantity from one over
    five minutes; averaging the two would put both under one column name."""
    bounds = prv.window_bounds(0.0, 1590.0, 300.0)
    assert len(bounds) == 5
    assert bounds[-1][1] == 1500.0


def test_an_episode_shorter_than_one_window_yields_none():
    assert prv.window_bounds(0.0, 200.0, 300.0) == []


def test_a_nonsense_window_length_is_refused():
    with pytest.raises(ValueError, match="window_length_s must be positive"):
        prv.window_bounds(0.0, 100.0, 0.0)


# --- the summary ------------------------------------------------------------


def test_a_clean_episode_recovers_its_rmssd():
    # min_window_quality=None throughout this block: these exercise the
    # arithmetic on a bare beat train, where there is no waveform to score.
    times = _beat_times(40, duration_s=1800.0, seed=5)
    out = prv.summarise_episode(times, start_s=0.0, end_s=1800.0, min_window_quality=None)
    assert out["prv_n_windows_total"] == 6
    assert out["prv_n_windows_valid"] == 6
    # sqrt(2) * the injected sd; artefact correction trims the extremes, so this
    # is a band rather than a point.
    assert 30.0 < out["prv_rmssd_mean"] < 50.0
    assert out["prv_sdnn_mean"] > 0
    assert out["prv_window_length_s"] == 300


def test_the_sd_is_dispersion_across_windows_not_a_second_index():
    times = _beat_times(40, duration_s=1800.0, seed=6)
    out = prv.summarise_episode(times, start_s=0.0, end_s=1800.0, min_window_quality=None)
    # Six windows of one homogeneous process: the spread between their RMSSDs is
    # small compared with the RMSSD itself. If this were a second within-window
    # variability measure it would be the same order as the mean.
    assert out["prv_rmssd_sd"] < out["prv_rmssd_mean"] / 2


def test_one_valid_window_reports_no_sd():
    """The sample sd of a single value is undefined; 0.0 would assert perfect
    stability across a night measured once."""
    times = _beat_times(40, duration_s=320.0, seed=7)
    out = prv.summarise_episode(times, start_s=0.0, end_s=320.0, min_window_quality=None)
    assert out["prv_n_windows_valid"] == 1
    assert out["prv_rmssd_mean"] is not None
    assert out["prv_rmssd_sd"] is None
    assert out["prv_sdnn_sd"] is None


def test_the_window_length_used_is_recorded_on_the_output():
    times = _beat_times(40, duration_s=1200.0, seed=8)
    for length in (120, 300):
        out = prv.summarise_episode(
            times, start_s=0.0, end_s=1200.0, window_length_s=length, min_window_quality=None
        )
        assert out["prv_window_length_s"] == length
    # ...and it changes the value, which is exactly why it is on the row.
    short = prv.summarise_episode(
        times, start_s=0.0, end_s=1200.0, window_length_s=120, min_window_quality=None
    )
    long = prv.summarise_episode(
        times, start_s=0.0, end_s=1200.0, window_length_s=300, min_window_quality=None
    )
    assert short["prv_n_windows_total"] != long["prv_n_windows_total"]


# --- absence is null, never zero --------------------------------------------


def test_an_episode_with_no_beats_measures_nothing_rather_than_zero():
    out = prv.summarise_episode(np.zeros(0), start_s=0.0, end_s=1800.0, min_window_quality=None)
    assert out["prv_rmssd_mean"] is None
    assert out["prv_sdnn_mean"] is None
    assert out["prv_n_windows_valid"] == 0
    assert out["prv_n_windows_total"] == 6


def test_a_sparse_window_is_rejected_rather_than_measured():
    # Twenty perfectly clean beats crammed into the first thirty seconds is not
    # a five-minute measurement, however clean those beats are.
    times = np.cumsum(np.full(25, 1.0))
    out = prv.summarise_episode(times, start_s=0.0, end_s=300.0, min_window_quality=None)
    assert out["prv_n_windows_total"] == 1
    assert out["prv_n_windows_valid"] == 0
    assert out["prv_rmssd_mean"] is None


def test_too_few_beats_is_not_measured():
    times = np.cumsum(np.full(5, 1.0))
    out = prv.summarise_episode(times, start_s=0.0, end_s=300.0, min_window_quality=None)
    assert out["prv_n_windows_valid"] == 0
    assert out["prv_rmssd_mean"] is None


def test_beats_outside_the_episode_are_not_counted():
    inside = _beat_times(40, duration_s=1200.0, seed=9)
    outside = inside + 5000.0
    both = np.sort(np.concatenate([inside, outside]))
    only = prv.summarise_episode(inside, start_s=0.0, end_s=1200.0, min_window_quality=None)
    mixed = prv.summarise_episode(both, start_s=0.0, end_s=1200.0, min_window_quality=None)
    assert mixed["prv_rmssd_mean"] == pytest.approx(only["prv_rmssd_mean"])


# --- artefact correction ----------------------------------------------------


def test_an_ectopic_beat_is_corrected_rather_than_inflating_rmssd():
    times = _beat_times(20, duration_s=900.0, seed=11)
    clean = prv.summarise_episode(times, start_s=0.0, end_s=900.0, min_window_quality=None)

    corrupted = times.copy()
    corrupted[200] -= 0.45  # one beat far too early, then far too late
    dirty = prv.summarise_episode(
        corrupted, start_s=0.0, end_s=900.0, min_window_quality=None
    )

    # Without correction a single 450 ms displacement would dominate the whole
    # window's RMSSD. It must not move the nightly mean much.
    assert dirty["prv_rmssd_mean"] == pytest.approx(clean["prv_rmssd_mean"], rel=0.35)


def _displaced_train(shift_s=0.25, seed=3):
    """A 600 s train at 60 bpm with 15 beats displaced in its first 300 s.

    NeuroKit2's iterative Kubios loop returns only the last accepted pass's
    flags; on this train the first pass flags 31 beats and the last 3.
    """
    rng = np.random.default_rng(seed)
    times = np.cumsum(1.0 + rng.normal(0, 0.02, 700))
    times = times[times < 600]
    displaced = times.copy()
    displaced[np.arange(20, 300, 18)[:15]] += shift_s
    return displaced


def test_the_artefact_budget_counts_the_first_passs_flags():
    """Rule 5 counts the beats Kubios flags on the train as
    detected -- the first pass -- not the last accepted pass's flags, which are
    found on a train already repaired. The correction itself stays iterative."""
    nk = pytest.importorskip("neurokit2")
    train = _displaced_train()
    samples = np.round((train - train[0]) * prv.CORRECTION_RATE_HZ).astype(np.int64)

    def count(info):
        return len({int(i) for key in beats.KUBIOS_ARTEFACT_CLASSES for i in info[key]})

    first, _ = nk.signal_fixpeaks(samples, sampling_rate=1000, method="Kubios", iterative=False)
    last, iterative = nk.signal_fixpeaks(samples, sampling_rate=1000, method="Kubios")
    assert count(first) > count(last)  # the case this test is about: 31 flags against 3

    corrected = prv.correct_beats(train)
    assert corrected["n_artefacts"] == count(first)
    np.testing.assert_array_equal(
        np.round((corrected["time_s"] - train[0]) * 1000).astype(np.int64), iterative
    )

    # 31 of about 300 intervals is over the 5 % budget, so the displaced window
    # is rejected; the clean second window is kept.
    out = prv.summarise_episode(train, start_s=0.0, end_s=600.0, min_window_quality=None)
    assert out["prv_n_windows_total"] == 2
    assert out["prv_n_windows_valid"] == 1


def test_rule_5_keeps_a_window_at_its_budget_and_rejects_one_over_it():
    """Pins the boundary of the artefact budget: a window whose flagged share
    equals ``max_artefact_fraction`` is kept, and one a hair over is not."""
    train = _displaced_train()
    window = train[train < 300.0]
    flagged = prv.correct_beats(train)["artefact_time_s"]
    corrected = prv.correct_beats(train)["time_s"]
    n_intervals = int(((corrected >= 0) & (corrected < 300.0)).sum()) - 1
    share = int((flagged < 300.0).sum()) / n_intervals
    assert window.size > prv.DEFAULT_MIN_BEATS and share > 0

    def valid(budget):
        return prv.summarise_episode(
            train, start_s=0.0, end_s=300.0, min_window_quality=None, max_artefact_fraction=budget
        )["prv_n_windows_valid"]

    assert valid(share) == 1
    assert valid(np.nextafter(share, 0.0)) == 0


def test_the_quality_gate_keeps_a_window_at_0_9_and_rejects_one_below():
    """Pins the boundary of rule 1 at the default gate: mean quality exactly
    0.9 is kept, a hair below is rejected. 19,200 samples of 0.9 (one 300 s
    window at 64 Hz) average to 0.9 exactly in float64."""
    times = _beat_times(40, duration_s=300.0, seed=13)
    quality_time = np.arange(int(300 * FS)) / FS

    def valid(level):
        return prv.summarise_episode(
            times, start_s=0.0, end_s=300.0,
            quality_time_s=quality_time, quality_value=np.full(quality_time.size, level),
        )["prv_n_windows_valid"]

    assert prv.DEFAULT_MIN_WINDOW_QUALITY == 0.9
    assert np.mean(np.full(quality_time.size, 0.9)) == 0.9
    assert valid(0.9) == 1
    assert valid(0.9 - 1e-9) == 0


def test_the_kubios_settings_are_the_installed_neurokit_defaults():
    """The settings are passed explicitly, so the record states what ran; this
    pins that they are NeuroKit2's own (Lipponen & Tarvainen 2019), so a change
    of NeuroKit2 default is seen rather than silently kept or silently missed."""
    pytest.importorskip("neurokit2")
    import importlib
    import inspect

    module = importlib.import_module("neurokit2.signal.signal_fixpeaks")

    detector = inspect.signature(module._find_artifacts).parameters
    entry = inspect.signature(module.signal_fixpeaks).parameters
    assert beats.KUBIOS_SETTINGS == {
        "iterative": entry["iterative"].default,
        **{name: detector[name].default for name in ("c1", "c2", "alpha", "window_width", "medfilt_order")},
    }


def test_correct_beats_passes_a_train_too_short_to_judge_straight_through():
    times = np.array([0.0, 1.0, 2.0])
    out = prv.correct_beats(times)
    np.testing.assert_array_equal(out["time_s"], times)
    assert out["n_artefacts"] == 0


# --- the contract with the schema -------------------------------------------


def test_the_channels_match_the_canonical_intervals_columns():
    declared = tuple(c for c in schema.SLEEP_EPISODE_COLUMNS if c.startswith("prv_"))
    assert prv.PRV_CHANNELS == declared


def test_every_channel_is_produced():
    out = prv.summarise_episode(
        _beat_times(40, duration_s=1200.0, seed=12), start_s=0.0, end_s=1200.0,
        min_window_quality=None,
    )
    assert set(out) == set(prv.PRV_CHANNELS)


# --- the session entry point ------------------------------------------------


def _session_chunk(duration_s=1800.0, seed=21):
    from riseup.preprocessing import rawsignal

    truth = _beat_times(40, duration_s=duration_s, seed=seed)
    signal = _pulse_signal(truth, duration_s=duration_s)
    start = pd.Timestamp("2026-01-01 23:00:00")
    return pd.DataFrame(
        {
            rawsignal.TIME_COLUMN: start
            + pd.to_timedelta(np.arange(signal.size) / FS, unit="s"),
            rawsignal.SESSION_COLUMN: "ses-001",
            rawsignal.BVP_COLUMN: signal,
        }
    ), start


def _nightly(start, *, offset_s=60, length_s=1600):
    return pd.DataFrame(
        {
            "night_date": [pd.Timestamp("2026-01-01")],
            "tso_start": [start + pd.Timedelta(seconds=offset_s)],
            "tso_end": [start + pd.Timedelta(seconds=offset_s + length_s)],
        }
    )


def test_epoch_session_summarises_the_supplied_sleep_windows():
    from riseup.preprocessing.sensors import bvp

    chunk, start = _session_chunk()
    result = bvp.epoch_session(
        chunk, epoch_length_s=60, sleep_windows=_nightly(start)
    )
    nights = result["nights"]
    assert list(nights.columns) == ["night_date", *prv.PRV_CHANNELS]
    assert len(nights) == 1
    assert nights["prv_rmssd_mean"].notna().all()
    assert nights["prv_n_windows_valid"].iloc[0] > 0
    assert result["qc"]["prv"]["n_nights_measured"] == 1


def test_no_sleep_windows_means_no_nights_key_at_all():
    """Absent is not the same as empty: a caller epoching BVP without an
    accelerometer never asked for PRV, and must be able to tell that apart from
    having asked and found nothing."""
    from riseup.preprocessing.sensors import bvp

    chunk, _ = _session_chunk(duration_s=300.0)
    result = bvp.epoch_session(chunk, epoch_length_s=60, compute_quality=False)
    assert "nights" not in result
    assert "prv" not in result["qc"]


def test_a_night_outside_the_bvp_coverage_measures_nothing():
    from riseup.preprocessing.sensors import bvp

    chunk, start = _session_chunk(duration_s=600.0)
    far = _nightly(start + pd.Timedelta(days=3))
    result = bvp.epoch_session(
        chunk, epoch_length_s=60, compute_quality=False, sleep_windows=far
    )
    nights = result["nights"]
    assert nights["prv_rmssd_mean"].isna().all()
    assert int(nights["prv_n_windows_valid"].iloc[0]) == 0


def test_the_count_columns_are_nullable_ints():
    """The gate compares dtype strings exactly, so a float count would fail it
    once these reach the intervals table."""
    from riseup.preprocessing.sensors import bvp

    chunk, start = _session_chunk()
    nights = bvp.epoch_session(
        chunk, epoch_length_s=60, sleep_windows=_nightly(start)
    )["nights"]
    for column in ("prv_n_windows_valid", "prv_n_windows_total", "prv_window_length_s"):
        assert str(nights[column].dtype) == "Int64", column


def test_prv_reuses_the_beats_hr_avg_was_built_from():
    """One detection pass, so the two columns cannot disagree about where the
    beats are -- and PRV costs no second read of the signal."""
    from riseup.preprocessing.sensors import bvp

    chunk, start = _session_chunk()
    without = bvp.epoch_session(chunk, epoch_length_s=60)
    with_prv = bvp.epoch_session(
        chunk, epoch_length_s=60, sleep_windows=_nightly(start)
    )
    pd.testing.assert_frame_equal(without["epochs"], with_prv["epochs"])


def _nights_from_fresh_arrays(time, peak_index_refined, sleep_windows, *, quality_value, **prv_kwargs):
    """Every night's PRV with the beat and quality times built anew for that
    night: the expression `_summarise_nights` evaluated inside its loop until
    the arrays were computed once for all nights."""
    stamps = pd.to_datetime(np.asarray(time))
    rows = []
    for night in sleep_windows.itertuples():
        summary = dict.fromkeys(prv.PRV_CHANNELS)
        if not (pd.isna(night.tso_start) or pd.isna(night.tso_end)):
            origin = stamps[0].value
            axis_ns = np.asarray(stamps.astype("int64"), dtype=float)
            peak_ns = np.interp(peak_index_refined, np.arange(len(stamps)), axis_ns)
            summary = prv.summarise_episode(
                (peak_ns - origin) / 1e9,
                start_s=(pd.Timestamp(night.tso_start).value - origin) / 1e9,
                end_s=(pd.Timestamp(night.tso_end).value - origin) / 1e9,
                quality_time_s=None if quality_value is None else (axis_ns - origin) / 1e9,
                quality_value=quality_value,
                **prv_kwargs,
            )
        rows.append({"night_date": night.night_date, **summary})
    frame = pd.DataFrame(rows, columns=["night_date", *prv.PRV_CHANNELS])
    for column in ("prv_n_windows_valid", "prv_n_windows_total", "prv_window_length_s"):
        frame[column] = frame[column].astype("Int64")
    return frame


@pytest.mark.parametrize("with_quality", [True, False], ids=["quality-gated", "ungated"])
def test_several_nights_share_one_set_of_beat_times_and_measure_what_fresh_ones_did(
    monkeypatch, with_quality
):
    """The beat and quality times are computed once and handed to every night.

    Each night's PRV equals the one measured from arrays built for that night
    alone, over three measured nights, a night with no bounds and a night after
    the recording. The shared arrays are made read-only before each night reads
    them, so a write into them by one night would fail here rather than reach
    the next."""
    from riseup.preprocessing import rawsignal
    from riseup.preprocessing.sensors import bvp
    from riseup.preprocessing.sensors.bvp import quality

    chunk, start = _session_chunk(duration_s=2400.0, seed=5)
    time = chunk[rawsignal.TIME_COLUMN].to_numpy()
    detected = beats.detect_beats(chunk[rawsignal.BVP_COLUMN].to_numpy(dtype=float), fs=FS)
    peaks = detected["peak_index_refined"]
    index = quality.pulse_quality(detected["cleaned"], detected["peak_index"], fs=FS) if with_quality else None
    # Ungated, so the nights without a quality pass still measure something.
    settings = {} if with_quality else {"min_window_quality": None}
    second = pd.Timedelta(1, "s")
    nights = pd.DataFrame(
        {
            "night_date": pd.date_range("2026-01-01", periods=5, freq="D"),
            "tso_start": [start + 60 * second, start + 800 * second, pd.NaT,
                          start + 1550 * second, start + pd.Timedelta(3, "D")],
            "tso_end": [start + 760 * second, start + 1500 * second, pd.NaT,
                        start + 2350 * second, start + pd.Timedelta(3, "D") + 700 * second],
        }
    )
    expected = _nights_from_fresh_arrays(time, peaks, nights, quality_value=index, **settings)

    summarise_episode = prv.summarise_episode
    handed = []

    def read_only(peak_time_s, *, quality_time_s=None, **kwargs):
        for array in (peak_time_s, quality_time_s):
            if array is not None:
                array.flags.writeable = False
        handed.append((peak_time_s, quality_time_s))
        return summarise_episode(peak_time_s, quality_time_s=quality_time_s, **kwargs)

    monkeypatch.setattr(prv, "summarise_episode", read_only)
    got = bvp._summarise_nights(time, peaks, nights, quality_value=index, **settings)

    pd.testing.assert_frame_equal(got, expected, check_exact=True)
    assert len(handed) == 4  # every night with bounds, the one after the recording included
    assert all(peak is handed[0][0] and qual is handed[0][1] for peak, qual in handed)
    assert int(got["prv_n_windows_valid"].iloc[[0, 1, 3]].min()) > 0  # the three nights measured


def test_without_a_quality_pass_there_is_no_prv_rather_than_inflated_prv():
    """Low pulse quality does not add noise to RMSSD, it *inflates* it -- so a
    window whose quality was never computed is rejected, not admitted ungated."""
    from riseup.preprocessing.sensors import bvp

    chunk, start = _session_chunk()
    nights = bvp.epoch_session(
        chunk, epoch_length_s=60, compute_quality=False, sleep_windows=_nightly(start)
    )["nights"]
    assert nights["prv_rmssd_mean"].isna().all()
    assert int(nights["prv_n_windows_valid"].iloc[0]) == 0
    # ...and the total still says how many windows there were, so the null is
    # legible as "rejected" rather than "no night here".
    assert int(nights["prv_n_windows_total"].iloc[0]) > 0


def test_the_quality_gate_and_its_parameters_reach_the_qc_report():
    """The gate changes the *meaning* of the column and has no per-row slot --
    the same position the SCR threshold is in. Only the QC file says which value
    a store was built with, so it has to be in there."""
    from riseup.preprocessing.sensors import bvp
    from riseup.preprocessing.sensors.bvp import prv as prv_module

    chunk, start = _session_chunk()
    qc = bvp.epoch_session(chunk, epoch_length_s=60, sleep_windows=_nightly(start))["qc"]
    assert qc["prv"]["quality_available"] is True
    assert qc["prv"]["parameters"]["min_window_quality"] == prv_module.DEFAULT_MIN_WINDOW_QUALITY
    assert qc["prv"]["parameters"]["window_length_s"] == prv_module.DEFAULT_WINDOW_LENGTH_S


def test_one_rate_bound_governs_hr_avg_and_prv():
    """``epoch_session``'s ``hr_range_bpm`` reaches PRV, and
    the PRV QC record states the bound it used; there is one default, shared."""
    from riseup.preprocessing.sensors import bvp

    assert prv.DEFAULT_HR_RANGE_BPM is beats.DEFAULT_HR_RANGE_BPM

    chunk, start = _session_chunk()
    nights = _nightly(start)
    default = bvp.epoch_session(chunk, epoch_length_s=60, sleep_windows=nights)
    narrow = bvp.epoch_session(
        chunk, epoch_length_s=60, sleep_windows=nights, hr_range_bpm=(59.0, 61.0)
    )
    assert narrow["qc"]["prv"]["parameters"]["hr_range_bpm"] == [59.0, 61.0]
    assert narrow["qc"]["parameters"]["hr_range_bpm"] == [59.0, 61.0]
    assert default["qc"]["prv"]["parameters"]["hr_range_bpm"] == list(beats.DEFAULT_HR_RANGE_BPM)
    # Most intervals of a 60 bpm train with 40 ms RMSSD fall outside 59-61
    # bpm, so the bound, having reached PRV, empties it.
    assert int(default["nights"]["prv_n_windows_valid"].iloc[0]) > 0
    assert int(narrow["nights"]["prv_n_windows_valid"].iloc[0]) == 0

    # A second bound for PRV alone is refused rather than silently used.
    with pytest.raises(ValueError, match="one bound governs"):
        bvp.epoch_session(
            chunk, epoch_length_s=60, sleep_windows=nights,
            prv_kwargs={"hr_range_bpm": (40.0, 180.0)},
        )


def test_the_prv_record_states_every_setting_that_ran():
    """The reporting template fills ``{min_beats}`` from the
    QC record, so the record carries it, the corrector's rate and settings, and
    which flags rule 5 counted."""
    from riseup.preprocessing.sensors import bvp

    chunk, start = _session_chunk()
    record = bvp.epoch_session(
        chunk, epoch_length_s=60, sleep_windows=_nightly(start), prv_kwargs={"window_length_s": 120}
    )["qc"]["prv"]["parameters"]
    assert record == {
        "window_length_s": 120,
        "min_beats": prv.DEFAULT_MIN_BEATS,
        "min_beat_coverage": prv.DEFAULT_MIN_BEAT_COVERAGE,
        "max_artefact_fraction": prv.DEFAULT_MAX_ARTEFACT_FRACTION,
        "hr_range_bpm": list(beats.DEFAULT_HR_RANGE_BPM),
        "min_window_quality": prv.DEFAULT_MIN_WINDOW_QUALITY,
        "correction_rate_hz": prv.CORRECTION_RATE_HZ,
        "artefact_count": "kubios_first_pass",
        "kubios": beats.KUBIOS_SETTINGS,
    }
    with pytest.raises(TypeError, match="not a PRV setting"):
        prv.episode_settings({"window_lenght_s": 120})


def test_an_implausible_interval_becomes_a_gap_not_a_value():
    """A stretch with no detectable pulse shows up as one enormous interval.
    One many minutes long alone multiplies a session's RMSSD several-fold if it
    is read as a beat."""
    times = _beat_times(30, duration_s=900.0, seed=31)
    gapped = np.concatenate([times[times < 400], times[times > 500]])

    intact = prv.summarise_episode(times, start_s=0.0, end_s=900.0, min_window_quality=None)
    holed = prv.summarise_episode(gapped, start_s=0.0, end_s=900.0, min_window_quality=None)

    # The window holding the gap is rejected on coverage rather than measured;
    # whichever windows survive must not have absorbed a 100-second "interval".
    assert holed["prv_n_windows_valid"] < intact["prv_n_windows_valid"]
    if holed["prv_rmssd_mean"] is not None:
        assert holed["prv_rmssd_mean"] < 200.0


def test_coverage_is_the_sum_of_intervals_not_the_span():
    """Two clean bursts either end of a window span the whole of it and cover
    almost none -- measuring the span would let that through."""
    burst = np.concatenate([np.cumsum(np.full(25, 1.0)), 270.0 + np.cumsum(np.full(25, 1.0))])
    out = prv.summarise_episode(burst, start_s=0.0, end_s=300.0, min_window_quality=None)
    assert out["prv_n_windows_valid"] == 0
    assert out["prv_rmssd_mean"] is None
