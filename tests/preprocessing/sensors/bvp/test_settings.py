"""The pulse steps refuse what they cannot serve, by name, before the work.

Each refusal here replaces an error from inside NeuroKit2, SciPy or the
arithmetic, or a silent empty result: an epoch length that puts the epochs and
the beats on two grids, a quality method whose score the windows' rule cannot
read, a range of plausible rates with a bound of 0, a rate too low for the
filter, a signal too short for the detector or with nothing but missing values,
``sleep_windows`` without the columns it is read by, quality arrays of unequal
length, a window length with a fraction. The tables of method names and limits
are pinned against the installed libraries, so a later NeuroKit2 that changes
them fails here rather than in a build.
"""

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing.sensors import bvp
from riseup.preprocessing.sensors.bvp import beats, prv, quality

FS = 64.0
SEED = 20261208
STEP = "15625000ns"  # one sample at 64 Hz


def _nk():
    return pytest.importorskip("neurokit2")


def _signal(duration_s=120, heart_rate=60.0, fs=FS):
    return _nk().ppg_simulate(
        duration=duration_s, sampling_rate=int(fs), heart_rate=heart_rate, random_state=SEED
    )


def _chunk(signal):
    time = pd.date_range("2026-01-01 23:00:00", periods=signal.size, freq=STEP)
    return pd.DataFrame({"time": time, "bvp": signal})


def _nights(start, end, date="2026-01-01"):
    return pd.DataFrame(
        {
            "night_date": [pd.Timestamp(date)],
            "tso_start": [pd.Timestamp(start)],
            "tso_end": [pd.Timestamp(end)],
        }
    )


# --- epoch_session's settings, checked before anything is read --------------


@pytest.mark.parametrize("length", [7, 0, -60, 86401])
def test_an_epoch_length_that_does_not_divide_a_day_is_refused(length):
    """Epochs are binned from midnight and beats from 1970: on a length that
    does not divide a day the two grids disagree, and ``hr_avg`` was empty on
    most dates. Refused before ``chunk`` is read: an empty frame without the
    columns would raise ``KeyError`` if it were."""
    with pytest.raises(ValueError, match="epoch_length_s must divide 86400"):
        bvp.epoch_session(pd.DataFrame(), epoch_length_s=length)
    with pytest.raises(ValueError, match="epoch_length_s must divide 86400"):
        bvp.check_settings(epoch_length_s=length)


def test_a_text_epoch_length_is_a_type_error():
    with pytest.raises(TypeError, match="epoch_length_s must be a number"):
        bvp.check_settings(epoch_length_s="60")


@pytest.mark.parametrize(
    "settings, error, match",
    [
        ({"hr_range_bpm": (0.0, 200.0)}, ValueError, "the lower above 0 and below the upper"),
        ({"hr_range_bpm": (30.0, 0.0)}, ValueError, "the lower above 0 and below the upper"),
        ({"hr_range_bpm": (30.0, float("nan"))}, ValueError, "two finite numbers"),
        ({"hr_range_bpm": (30.0,)}, ValueError, "must be two numbers"),
        ({"hr_range_bpm": 30.0}, TypeError, "must be two numbers"),
        ({"fs": 16.0}, ValueError, "above 16 Hz"),
        ({"fs": 0.0}, ValueError, "fs must be positive"),
        ({"clean_method": "nabian2018", "fs": 64.0}, ValueError, "above 80 Hz"),
        ({"clean_method": "butterworth"}, ValueError, "clean_method must be one of"),
        ({"peak_method": "pantompkins"}, ValueError, "peak_method must be one of"),
        ({"peak_method": "charlton", "fs": 64.5}, ValueError, "whole-number sampling rate"),
        ({"peak_refinement": "cubic"}, ValueError, "peak_refinement must be one of"),
        ({"peak_correction": "median"}, ValueError, "peak_correction must be one of"),
        ({"quality_method": "nope"}, ValueError, "quality_method must be one of"),
        ({"quality_method": "ho2025", "fs": 64.5}, ValueError, "whole-number sampling rate"),
        ({"compute_quality": "yes"}, TypeError, "compute_quality must be True or False"),
        ({"max_gap_s": 0.0}, ValueError, "max_gap_s must be positive"),
        ({"max_gap_s": -1.0, "fs": 64.0}, ValueError, "max_gap_s must be positive"),
        ({"prv_kwargs": {"window_length_s": 150.5}}, ValueError, "positive whole number"),
        ({"prv_kwargs": {"min_window_quality": 1.5}}, ValueError, "a quality from 0 to 1"),
        ({"prv_kwargs": {"min_beats": -1}}, ValueError, "min_beats must be a whole number"),
        ({"prv_kwargs": {"min_beat_coverage": 1.2}}, ValueError, "a share from 0 to 1"),
        ({"prv_kwargs": {"max_artefact_fraction": -0.1}}, ValueError, "a share from 0 to 1"),
        ({"prv_kwargs": {"correction_rate_hz": 0}}, ValueError, "correction_rate_hz must be positive"),
        ({"prv_kwargs": {"hr_range_bpm": (40.0, 180.0)}}, ValueError, "one bound governs"),
        ({"prv_kwargs": {"no_such_setting": 1}}, TypeError, "not a PRV setting"),
        ({"prv_kwargs": [("window_length_s", 300)]}, TypeError, "prv_kwargs must be a dict"),
    ],
)
def test_every_bad_setting_is_refused_before_chunk_is_read(settings, error, match):
    with pytest.raises(error, match=match):
        bvp.check_settings(epoch_length_s=60, **settings)
    with pytest.raises(error, match=match):
        bvp.epoch_session(pd.DataFrame(), epoch_length_s=60, **settings)


def test_the_defaults_pass():
    bvp.check_settings(epoch_length_s=60)
    bvp.check_settings(epoch_length_s=60, fs=64.0, max_gap_s=5.0, prv_kwargs={"min_window_quality": None})


@pytest.mark.parametrize("fs", [None, 64.0])
def test_an_infinite_gap_tolerance_is_accepted_with_and_without_the_rate(fs):
    """No hole at all: one answer whether or not the rate is known yet, as the skin conductance's check gives
    (``timebase.check_max_gap_s``), where it was refused without the rate and accepted with it."""
    from riseup.preprocessing.sensors import eda

    bvp.check_settings(epoch_length_s=60, fs=fs, max_gap_s=float("inf"))
    eda.check_settings(epoch_length_s=60, fs=None if fs is None else 4.0, max_gap_s=float("inf"))


def test_a_rate_read_from_the_times_is_checked_before_the_work(monkeypatch):
    """A check that needs the rate runs once it is known: a 64.5 Hz axis
    refuses ``ho2025`` before a single beat is detected."""
    _nk()
    detected = []
    monkeypatch.setattr(beats, "detect_beats", lambda *a, **k: detected.append(1))
    n = 64 * 30
    chunk = pd.DataFrame(
        {"time": pd.Timestamp("2026-01-01") + pd.to_timedelta(np.arange(n) / 64.5, unit="s"),
         "bvp": np.zeros(n)}
    )
    with pytest.raises(ValueError, match="whole-number sampling rate"):
        bvp.epoch_session(chunk, epoch_length_s=60, quality_method="ho2025")
    assert not detected


# --- sleep_windows ----------------------------------------------------------


@pytest.mark.parametrize("missing", ["night_date", "tso_start", "tso_end"])
def test_sleep_windows_without_a_column_it_reads_is_refused_naming_it(missing):
    nights = _nights("2026-01-02 00:00", "2026-01-02 00:10").drop(columns=missing)
    with pytest.raises(ValueError, match=missing):
        bvp.epoch_session(pd.DataFrame(), epoch_length_s=60, sleep_windows=nights)


def test_sleep_windows_that_is_not_a_table_is_a_type_error():
    with pytest.raises(TypeError, match="sleep_windows must be a pandas DataFrame"):
        bvp.epoch_session(pd.DataFrame(), epoch_length_s=60, sleep_windows=[("a", "b", "c")])


# --- the night summary's types ----------------------------------------------


def test_the_value_columns_are_floats_when_every_night_is_missing():
    """A night whose bounds are missing has every column missing, and the
    value columns are still ``float64`` (they were ``object``, holding
    ``None``); the counts stay ``Int64``."""
    _nk()
    chunk = _chunk(_signal(duration_s=60))
    nights = _nights(pd.NaT, pd.NaT)
    got = bvp.epoch_session(chunk, epoch_length_s=60, sleep_windows=nights)["nights"]
    for column in ("prv_rmssd_mean", "prv_rmssd_sd", "prv_sdnn_mean", "prv_sdnn_sd"):
        assert str(got[column].dtype) == "float64", column
        assert got[column].isna().all()
    for column in ("prv_n_windows_valid", "prv_n_windows_total", "prv_window_length_s"):
        assert str(got[column].dtype) == "Int64", column
    # A night with no bounds was not measured at all: its counts are missing too.
    assert got["prv_n_windows_valid"].isna().all()

    empty = bvp.epoch_session(chunk, epoch_length_s=60, sleep_windows=nights.iloc[:0])["nights"]
    assert empty.empty
    assert str(empty["prv_rmssd_mean"].dtype) == "float64"


def test_a_night_with_no_bounds_has_missing_counts_and_an_unmeasured_one_zero():
    """Both are true: a night without a sleep period was never cut into
    windows, and a night with one that the pulse does not cover was cut into
    windows of which none passed."""
    _nk()
    chunk = _chunk(_signal(duration_s=60))
    nights = pd.concat(
        [_nights(pd.NaT, pd.NaT), _nights("2026-01-05 00:00", "2026-01-05 00:15", "2026-01-04")],
        ignore_index=True,
    )
    got = bvp.epoch_session(chunk, epoch_length_s=60, sleep_windows=nights)["nights"]
    assert got["prv_n_windows_valid"].isna().iloc[0]
    assert int(got["prv_n_windows_valid"].iloc[1]) == 0
    assert int(got["prv_n_windows_total"].iloc[1]) == 3


# --- the quality methods ----------------------------------------------------


def test_the_accepted_and_refused_quality_names_are_every_name_neurokit2_takes():
    """Every name NeuroKit2's ``ppg_quality`` takes is either accepted or
    refused with a reason, and no other name is listed."""
    nk = _nk()
    signal = _signal(duration_s=30)
    cleaned = nk.ppg_clean(signal, sampling_rate=int(FS))
    for name in [*quality.QUALITY_METHODS, *quality.REFUSED_QUALITY_METHODS]:
        try:
            nk.ppg_quality(cleaned, sampling_rate=int(FS), method=name)
        except ValueError as error:
            assert "not recognised" not in str(error), name
    with pytest.raises(ValueError, match="not recognised"):
        nk.ppg_quality(cleaned, sampling_rate=int(FS), method="no_such_method")
    assert not set(quality.QUALITY_METHODS) & set(quality.REFUSED_QUALITY_METHODS)


@pytest.mark.parametrize("name", sorted(quality.REFUSED_QUALITY_METHODS))
def test_a_quality_method_the_windows_rule_cannot_read_is_refused_with_its_reason(name):
    with pytest.raises(ValueError, match=f"quality_method '{name}' is refused: "):
        quality.check_method(name)
    with pytest.raises(ValueError, match="is refused"):
        bvp.check_settings(epoch_length_s=60, quality_method=name.upper())


def test_the_accepted_quality_methods_score_from_0_to_1():
    """The windows' rule keeps a window whose mean quality is at least a
    threshold from 0 to 1, so an accepted method must score in that range,
    higher better: template matching gives a correlation, ``ho2025`` 1 or 0."""
    nk = _nk()
    signal = _signal(duration_s=60)
    detected = beats.detect_beats(signal, fs=FS)
    for name in quality.QUALITY_METHODS:
        index = quality.pulse_quality(detected["cleaned"], detected["peak_index"], fs=FS, method=name)
        assert index is not None, name
        assert np.nanmax(index) <= 1.0, name
        assert np.nanmean(index) > 0.5, name
    assert nk  # imported for the skip


def test_ho2025_runs_on_a_rate_read_from_the_times():
    """NeuroKit2 takes the rate as an ``int`` for ``ho2025``, and the rate read
    from the times is ``64.0``: it is handed over as ``64``."""
    _nk()
    chunk = _chunk(_signal(duration_s=120))
    got = bvp.epoch_session(chunk, epoch_length_s=60, quality_method="ho2025")
    assert got["qc"]["quality_computed"] is True
    assert got["qc"]["fs"] == 64.0
    values = got["epochs"]["bvp_quality_mean"].dropna()
    assert len(values) and values.between(0.0, 1.0).all()


def test_ho2025_on_a_signal_too_short_for_its_detector_gives_no_quality():
    _nk()
    signal = _signal(duration_s=5)
    detected = beats.detect_beats(signal, fs=FS)
    assert detected["n_peaks"] >= 3
    assert quality.pulse_quality(detected["cleaned"], detected["peak_index"], fs=FS, method="ho2025") is None


# --- detect_beats: the methods and the limits, pinned against the libraries --


@pytest.mark.parametrize("name", sorted(beats.CLEAN_METHODS))
def test_each_filters_rate_and_length_limits_are_the_librarys(name):
    """Just above twice the filter's edge the filter runs, at twice it SciPy
    refuses it; on the fewest samples listed it runs, on one fewer it does not."""
    nk = _nk()
    edge, least = beats.CLEAN_METHODS[name]
    rate = 128.0 if edge is None else 2.0 * edge + 0.5
    rng = np.random.default_rng(SEED)
    nk.ppg_clean(rng.normal(size=least), sampling_rate=rate, method=name)
    if least > 1:
        with pytest.raises(ValueError):
            nk.ppg_clean(rng.normal(size=least - 1), sampling_rate=rate, method=name)
    if edge is not None:
        with pytest.raises(ValueError, match="critical frequencies"):
            nk.ppg_clean(rng.normal(size=200), sampling_rate=2.0 * edge, method=name)
        with pytest.raises(ValueError, match=f"above {2.0 * edge:g} Hz"):
            beats.check_settings(fs=2.0 * edge, clean_method=name)


@pytest.mark.parametrize("rate", [32.0, 64.0, 128.0])
@pytest.mark.parametrize("peak_method", ["elgendi", "bishop", "charlton", "charlton2024"])
def test_the_shortest_signal_is_the_detectors_own(rate, peak_method):
    """On ``shortest_signal`` samples the default filter and the detector run;
    on one fewer NeuroKit2 fails, and ``detect_beats`` refuses it by name."""
    nk = _nk()
    long = np.interp(np.arange(int(20 * rate)) / rate, np.arange(20 * 64) / 64.0, _signal(duration_s=20))
    least = beats.shortest_signal(rate, clean_method="elgendi", peak_method=peak_method)
    library_rate = int(rate) if peak_method.startswith("charlton") else rate

    def library(n):
        cleaned = nk.ppg_clean(long[:n], sampling_rate=rate)
        nk.ppg_peaks(cleaned, sampling_rate=library_rate, method=peak_method)

    library(least)
    with pytest.raises((TypeError, ValueError)):
        library(least - 1)
    beats.detect_beats(long[:least], fs=rate, peak_method=peak_method)
    with pytest.raises(ValueError, match="too few for clean_method"):
        beats.detect_beats(long[: least - 1], fs=rate, peak_method=peak_method)


def test_the_default_shortest_signal_is_43_samples_at_64_hz():
    assert beats.shortest_signal(64.0, clean_method="elgendi", peak_method="elgendi") == 43


@pytest.mark.parametrize("name", sorted(beats.PEAK_METHODS))
def test_every_accepted_detector_runs_on_a_rate_read_from_the_times(name):
    """The Charlton detectors need an ``int`` rate; a whole float is handed over as one."""
    _nk()
    if beats.PEAK_METHODS[name] == "bishop":
        signal = _signal(duration_s=20)  # Bishop's detector is slow on long signals
    else:
        signal = _signal(duration_s=60)
    got = beats.detect_beats(signal, fs=np.float64(64.0), peak_method=name)
    assert got["n_peaks"] > 10


def test_a_signal_of_nothing_but_missing_values_is_refused():
    with pytest.raises(ValueError, match="missing"):
        beats.detect_beats(np.full(500, np.nan), fs=FS)


def test_an_infinite_value_is_refused_rather_than_emptying_the_signal():
    """One infinite sample spreads through the filter and leaves no peak in the
    whole signal; a missing reading is ``NaN``."""
    _nk()
    signal = _signal(duration_s=30)
    signal[100] = np.inf
    with pytest.raises(ValueError, match="1 infinite value"):
        beats.detect_beats(signal, fs=FS)


def test_a_signal_with_some_missing_values_is_still_filled_by_neurokit2():
    nk = _nk()
    signal = _signal(duration_s=30)
    signal[:100] = np.nan
    with pytest.warns(nk.misc.NeuroKitWarning):
        got = beats.detect_beats(signal, fs=FS)
    assert got["n_peaks"] > 10


@pytest.mark.parametrize("hr_range_bpm", [(0.0, 200.0), (30.0, 0.0), (200.0, 30.0)])
def test_detect_beats_refuses_a_range_with_a_bound_of_0_or_reversed(hr_range_bpm):
    with pytest.raises(ValueError, match="the lower above 0 and below the upper"):
        beats.detect_beats(np.zeros(1000), fs=FS, hr_range_bpm=hr_range_bpm)


# --- summarise_episode ------------------------------------------------------


def _train(duration_s=900.0):
    rng = np.random.default_rng(SEED)
    return np.cumsum(1.0 + rng.normal(0.0, 0.02, int(duration_s) + 10))


@pytest.mark.parametrize("hr_range_bpm", [(0.0, 200.0), (30.0, 0.0)])
def test_summarise_episode_refuses_a_range_with_a_bound_of_0(hr_range_bpm):
    with pytest.raises(ValueError, match="the lower above 0 and below the upper"):
        prv.summarise_episode(_train(), start_s=0.0, end_s=600.0, hr_range_bpm=hr_range_bpm)


def test_quality_arrays_of_unequal_length_are_refused():
    with pytest.raises(ValueError, match="as long as each other"):
        prv.summarise_episode(
            _train(), start_s=0.0, end_s=600.0,
            quality_time_s=np.arange(100.0), quality_value=np.ones(99),
        )


def test_a_window_length_with_a_fraction_is_refused_and_a_whole_float_accepted():
    with pytest.raises(ValueError, match="positive whole number"):
        prv.summarise_episode(_train(), start_s=0.0, end_s=600.0, window_length_s=150.5)
    got = prv.summarise_episode(
        _train(), start_s=0.0, end_s=600.0, window_length_s=150.0, min_window_quality=None
    )
    assert got["prv_window_length_s"] == 150
    assert got["prv_n_windows_total"] == 4


def test_a_min_window_quality_of_0_switches_the_rule_off_as_none_does():
    """0 and ``None`` mean the same, as on the commands: with either, a window
    with no quality value is kept."""
    train = _train()
    off = prv.summarise_episode(train, start_s=0.0, end_s=900.0, min_window_quality=None)
    zero = prv.summarise_episode(train, start_s=0.0, end_s=900.0, min_window_quality=0)
    assert off["prv_n_windows_valid"] == 3
    assert zero == off


@pytest.mark.parametrize("value", [-0.1, 1.01, float("nan")])
def test_a_min_window_quality_outside_0_to_1_is_refused(value):
    with pytest.raises(ValueError, match="min_window_quality"):
        prv.summarise_episode(_train(), start_s=0.0, end_s=600.0, min_window_quality=value)
