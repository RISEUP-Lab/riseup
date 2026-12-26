"""The skin conductance steps refuse a setting they cannot use before they do any work.

``eda.check_settings`` takes ``epoch_session``'s settings and refuses every value the chain would
refuse or mishandle whatever the samples; ``epoch_session`` calls it first, and each step checks its
own settings first too. A refusal names the setting and the value and is raised by RISE UP, never
from inside NeuroKit2 or SciPy.

The method names are an allow-list: every name NeuroKit2 0.2.13 offers was run on skin conductance
at 4 Hz, and the ones that stop inside NeuroKit2 are refused with the reason. The tests at the end
pin that NeuroKit2 still stops on them, so an upgrade that mends one is noticed.
"""

from __future__ import annotations

import importlib.util
import inspect
import io

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing.sensors import eda
from riseup.preprocessing.sensors.eda import decompose, epoching, quality

FS = 4.0
NAN, INF = float("nan"), float("inf")


def _chunk(values, *, fs=FS):
    """One session's frame at ``fs`` Hz."""
    step_ns = int(round(1e9 / fs))
    time = pd.Timestamp("2026-01-01") + pd.to_timedelta(np.arange(len(values)) * step_ns, unit="ns")
    return pd.DataFrame({"time": time, "session_id": "s1", "eda": np.asarray(values, dtype=float)})


@pytest.fixture
def no_work(monkeypatch):
    """Make every step that touches the samples fail the test if it is reached."""

    def _unreachable(*args, **kwargs):  # pragma: no cover - the point is it is never called
        raise AssertionError("a step ran before the settings were checked")

    for module, name in ((quality, "despike"), (quality, "kleckner_validity"), (decompose, "scr_events")):
        monkeypatch.setattr(module, name, _unreachable)


@pytest.fixture(scope="module")
def demo_eda():
    """The first two hours of the first skin conductance file of the sessions demo, in memory."""
    from riseup.demo import sessions

    demo = sessions.build(0, n_participants=4, session_hours=7)
    for path, data in demo.sourcedata():
        if path.lower().endswith("eda.csv"):
            values = np.loadtxt(io.BytesIO(data))
            fs = float(values[1])
            return values[2 : 2 + int(2 * 3600 * fs)], fs
    raise AssertionError("the demo wrote no skin conductance file")  # pragma: no cover


# --- check_settings: the same settings as epoch_session ------------------------------------------


def test_check_settings_takes_epoch_sessions_settings_with_their_defaults():
    session = inspect.signature(eda.epoch_session).parameters
    check = inspect.signature(eda.check_settings).parameters
    assert list(check) == [name for name in session if name != "chunk"]
    for name, parameter in check.items():
        assert parameter.kind is inspect.Parameter.KEYWORD_ONLY, name
        assert parameter.default == session[name].default, name


def test_check_settings_accepts_the_defaults_and_refuses_an_unknown_name():
    eda.check_settings(epoch_length_s=60)
    eda.check_settings(epoch_length_s=60, fs=FS)
    with pytest.raises(TypeError, match="unexpected keyword"):
        eda.check_settings(epoch_length_s=60, max_gap=1.0)


#: (setting, value, error, words in the message): each refused whatever the samples.
REFUSED = [
    ("epoch_length_s", 7, ValueError, "divide 86400"),
    ("eda_range_us", (60.0, 0.05), ValueError, "lower below the upper"),
    ("eda_range_us", (0.05, INF), ValueError, "finite"),
    ("eda_range_us", (0.05, NAN), ValueError, "finite"),
    ("eda_range_us", (0.05, 30.0, 60.0), ValueError, "two numbers"),
    ("eda_range_us", 60.0, TypeError, "two numbers"),
    ("temperature_range_c", (40.0, 30.0), ValueError, "lower below the upper"),
    ("temperature_range_c", ("30", "40"), TypeError, "must be a number"),
    ("max_slew_us_per_s", 0.0, ValueError, "must be positive"),
    ("max_slew_us_per_s", NAN, ValueError, "must be positive"),
    ("dilation_s", -1.0, ValueError, "0 or more"),
    ("dilation_s", INF, ValueError, "0 or more"),
    ("dilation_s", NAN, ValueError, "0 or more"),
    ("min_segment_s", -1.0, ValueError, "0 or more"),
    ("min_segment_s", NAN, ValueError, "0 or more"),
    ("scr_amplitude_min_us", -0.01, ValueError, "0 or more"),
    ("scr_amplitude_min_us", INF, ValueError, "0 or more"),
    ("min_eda_coverage", 1.5, ValueError, "must be a share from 0 to 1"),
    ("min_eda_coverage", NAN, ValueError, "must be a share from 0 to 1"),
    ("min_eda_coverage", "0.5", TypeError, "must be a share, got"),
    ("max_gap_s", 0.0, ValueError, "max_gap_s must be positive"),
    ("phasic_method", "wavelet", ValueError, "phasic_method must be one of"),
    ("phasic_method", 3, TypeError, "phasic_method must be a str"),
    ("peak_method", "unknown", ValueError, "peak_method must be one of"),
    ("peak_method", "kim2004", ValueError, "is not accepted"),
    ("peak_method", "VanHalem2020", ValueError, "is not accepted"),
    ("peak_method", "nabian2018", ValueError, "is not accepted"),
    ("despike", "yes", TypeError, "despike must be True or False"),
    ("fs", 0.0, ValueError, "fs must be positive"),
    ("fs", INF, ValueError, "fs must be positive"),
    ("fs", "4", TypeError, "fs must be a number"),
    ("fs", True, TypeError, "fs must be a number"),
]


@pytest.mark.parametrize("setting, value, error, words", REFUSED, ids=lambda v: repr(v)[:24])
def test_check_settings_refuses_a_setting_no_samples_could_use(setting, value, error, words):
    settings = {"epoch_length_s": 60, setting: value}
    with pytest.raises(error, match=words):
        eda.check_settings(**settings)


@pytest.mark.parametrize("setting, value, error, words", REFUSED, ids=lambda v: repr(v)[:24])
def test_epoch_session_refuses_it_before_any_step_runs(no_work, setting, value, error, words):
    settings = {"epoch_length_s": 60, "fs": FS, setting: value}
    with pytest.raises(error, match=words):
        eda.epoch_session(_chunk(np.full(400, 2.0)), **settings)


# --- the settings that need the sampling rate ----------------------------------------------------


#: (rate in Hz, settings, words): refused once the rate is known.
REFUSED_AT_A_RATE = [
    (4.0, {"max_gap_s": 0.2}, "less than one sampling interval"),
    (0.5, {}, "twice the 0.35 Hz despiking cut-off"),
    (0.1, {"despike": False}, "twice the 0.05 Hz cut-off"),
    # The same bound for a method without the high-pass filter, which is not named as the reason.
    (0.1, {"despike": False, "phasic_method": "sparse"},
     r"^fs must be above 0.1 Hz, so that it holds frequencies above 0.05 Hz, where a skin conductance response, "
     r"which rises within seconds, can be told from the level, got 0.1$"),
    (0.4, {"despike": False, "phasic_method": "smoothmedian"}, "running median holds two samples"),
    (0.4, {"despike": False, "phasic_method": "Median"}, "running median holds two samples"),
    # A stretch too short for the high-pass filter: 2 s at 4 Hz keeps 8 samples, 5 s at 1 Hz (an EmbracePlus
    # session at its slowest rate) 5; the filter needs 10.
    (4.0, {"min_segment_s": 2.0}, "min_segment_s must be above 2.25 s at 4 Hz"),
    (1.0, {"min_segment_s": 5.0}, "min_segment_s must be above 9 s at 1 Hz"),
]


@pytest.mark.parametrize("fs, settings, words", REFUSED_AT_A_RATE)
def test_a_setting_that_needs_the_rate_is_refused_when_the_rate_is_given(fs, settings, words):
    with pytest.raises(ValueError, match=words):
        eda.check_settings(epoch_length_s=60, fs=fs, **settings)


@pytest.mark.parametrize("fs, settings, words", REFUSED_AT_A_RATE)
def test_and_as_soon_as_it_is_read_from_the_times(no_work, fs, settings, words):
    with pytest.raises(ValueError, match=words):
        eda.epoch_session(_chunk(np.full(400, 2.0), fs=fs), epoch_length_s=60, **settings)


def test_without_the_rate_check_settings_leaves_the_rate_rules_for_later():
    # The tolerance and the rates are checked against fs only once it is known.
    eda.check_settings(epoch_length_s=60, max_gap_s=0.01, despike=False, phasic_method="smoothmedian", min_segment_s=0)


def test_a_median_method_at_half_a_hertz_and_the_high_pass_just_above_its_bound_run():
    eda.check_settings(epoch_length_s=60, fs=0.5, despike=False, phasic_method="smoothmedian")
    decompose.check_scr_rate(0.11)


# --- each step checks its own settings first -----------------------------------------------------


def test_kleckner_validity_refuses_a_reversed_range_before_judging(monkeypatch):
    with pytest.raises(ValueError, match="eda_range_us must be two finite numbers"):
        quality.kleckner_validity(np.full(10, 2.0), fs=FS, eda_range_us=(60.0, 0.05))
    with pytest.raises(ValueError, match="temperature_range_c must be two finite numbers"):
        quality.kleckner_validity(np.full(10, 2.0), fs=FS, temperature_range_c=(40.0, 30.0))


@pytest.mark.parametrize("fs", [0.0, NAN, INF])
def test_kleckner_validity_refuses_a_rate_that_is_not_positive_and_finite(fs):
    with pytest.raises(ValueError, match="fs must be positive"):
        quality.kleckner_validity(np.full(10, 2.0), fs=fs)


def test_scr_events_refuses_its_rate_by_name_where_neurokit2_raised_a_type_error():
    # At 0.1 Hz the 0.05 Hz high-pass is at the signal's highest frequency, and NeuroKit2 raised a
    # TypeError that named no setting.
    with pytest.raises(ValueError, match=r"fs must be above 0\.1 Hz, twice the 0\.05 Hz cut-off"):
        decompose.scr_events(np.full(1200, 2.0), fs=0.1)


def test_scr_events_checks_its_methods_before_importing_neurokit2(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def _no_neurokit(name, *args, **kwargs):
        if name == "neurokit2":  # pragma: no cover - the point is it is never imported
            raise AssertionError("neurokit2 was imported before the settings were checked")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_neurokit)
    with pytest.raises(ValueError, match="peak_method 'kim2004' is not accepted"):
        decompose.scr_events(np.full(1200, 2.0), fs=FS, peak_method="kim2004")


def test_epoch_eda_refuses_a_coverage_outside_0_to_1():
    with pytest.raises(ValueError, match="must be a share from 0 to 1"):
        epoching.check_min_eda_coverage(-0.1)


# --- the method names ----------------------------------------------------------------------------


def test_the_method_names_are_compared_in_lower_case_and_passed_on_as_given():
    eda.check_settings(epoch_length_s=60, phasic_method="HighPass", peak_method="NK")
    signal = np.full(1200, 2.0)
    result = eda.epoch_session(_chunk(signal), epoch_length_s=60, fs=FS, phasic_method="Biopac")
    assert result["qc"]["parameters"]["phasic_method"] == "Biopac"


def test_every_name_neurokit2_offers_is_accepted_or_refused_with_a_reason():
    phasic = {"cvxeda", "convex", "sparse", "sparseda", "median", "smoothmedian",
              "neurokit", "highpass", "biopac", "acqknowledge"}
    peaks = {"gamboa2008", "gamboa", "kim", "kbk", "kim2004", "biosppy", "nk", "nk2", "neurokit",
             "neurokit2", "vanhalem2020", "vanhalem", "halem2020", "nabian2018", "nabian"}
    assert set(decompose.PHASIC_METHODS) == phasic
    assert set(decompose.PEAK_METHODS) | set(decompose.REFUSED_PEAK_METHODS) == peaks
    assert not set(decompose.PEAK_METHODS) & set(decompose.REFUSED_PEAK_METHODS)
    assert decompose.DEFAULT_PHASIC_METHOD == decompose.PHASIC_METHODS[0]
    assert decompose.DEFAULT_PEAK_METHOD == decompose.PEAK_METHODS[0]


def test_cvxeda_is_refused_naming_cvxopt_where_it_is_not_installed(monkeypatch):
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a: None if name == "cvxopt" else real_find_spec(name, *a))
    for name in ("cvxeda", "cvxEDA", "convex"):
        with pytest.raises(ImportError, match="needs the package cvxopt"):
            eda.check_settings(epoch_length_s=60, phasic_method=name)


def test_cvxeda_is_accepted_where_cvxopt_is_installed(monkeypatch):
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a: object() if name == "cvxopt" else real_find_spec(name, *a))
    eda.check_settings(epoch_length_s=60, phasic_method="cvxeda")


@pytest.mark.parametrize("phasic_method, peak_method", [
    ("highpass", "neurokit"), ("smoothmedian", "neurokit"), ("sparse", "neurokit"),
    ("highpass", "gamboa2008"),
])
def test_each_accepted_method_runs_on_the_demos_skin_conductance(demo_eda, phasic_method, peak_method):
    pytest.importorskip("neurokit2")
    signal, fs = demo_eda
    valid = quality.kleckner_validity(quality.despike(signal, fs=fs)["eda"], fs=fs)["valid"]
    events = decompose.scr_events(signal, valid, fs=fs, phasic_method=phasic_method, peak_method=peak_method)
    assert events["n_segments"] >= 1
    assert events["peak_index"].size > 0


@pytest.mark.parametrize("peak_method", ["kim2004", "vanhalem2020"])
def test_neurokit2_still_stops_on_the_refused_methods_on_the_demo(demo_eda, peak_method):
    """If this fails, NeuroKit2 now handles the method: reconsider refusing it."""
    nk = pytest.importorskip("neurokit2")
    signal, fs = demo_eda
    phasic = nk.eda_phasic(signal, sampling_rate=fs, method="highpass")["EDA_Phasic"].to_numpy()
    with pytest.raises(ValueError):
        nk.eda_peaks(phasic, sampling_rate=fs, method=peak_method, amplitude_min=0.0)


def test_neurokit2_still_stops_on_nabian2018_where_a_response_peaks_on_its_first_sample():
    """If this fails, NeuroKit2 now handles the method: reconsider refusing it."""
    nk = pytest.importorskip("neurokit2")
    walk = 2.0 + np.cumsum(np.random.default_rng(13).normal(0.0, 0.01, 600))
    phasic = nk.eda_phasic(walk, sampling_rate=4, method="highpass")["EDA_Phasic"].to_numpy()
    with pytest.raises(IndexError):
        nk.eda_peaks(phasic, sampling_rate=4, method="nabian2018", amplitude_min=0.0)


# --- an infinite sample ----------------------------------------------------------------------------


def test_scr_events_refuses_an_infinite_sample_naming_how_many():
    signal = np.full(1200, 2.0)
    signal[[100, 700]] = [INF, -INF]
    with pytest.raises(ValueError, match=r"eda holds 2 infinite sample\(s\); a missing reading is NaN"):
        decompose.scr_events(signal, fs=FS)
    with pytest.raises(ValueError, match=r"eda holds 2 infinite sample\(s\) marked valid"):
        decompose.scr_events(signal, np.ones(1200, dtype=bool), fs=FS)


def test_scr_events_takes_an_infinite_sample_marked_invalid():
    signal = np.full(1200, 2.0)
    signal[100] = INF
    valid = np.ones(1200, dtype=bool)
    valid[100] = False
    events = decompose.scr_events(signal, valid, fs=FS)
    assert events["n_segments"] == 1


def test_epoch_session_processes_a_session_holding_an_infinite_sample_and_judges_it_invalid():
    """No refusal in the chain: rule 1 marks an infinite sample out of range (and rule 2 its jump),
    so a session holding one is processed and no infinite value reaches the epochs."""
    nk = pytest.importorskip("neurokit2")
    signal = nk.eda_simulate(duration=600, sampling_rate=4, scr_number=12, drift=0.01, random_state=7)
    signal[1000] = INF
    result = eda.epoch_session(_chunk(signal), epoch_length_s=60, fs=FS)
    epochs = result["epochs"]
    assert len(epochs) == 10
    assert np.isfinite(epochs[list(epoching.EDA_CHANNELS)].to_numpy()).all()
    assert result["qc"]["rule_fractions"]["out_of_range"] == pytest.approx(1 / signal.size)
    assert result["qc"]["valid_fraction"] < 1.0
