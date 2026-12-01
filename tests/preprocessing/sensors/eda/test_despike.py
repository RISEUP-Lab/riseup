"""Tests for Kleckner et al. (2018)'s despiking filter (``quality.despike``).

The paper filters the EDA with a low-pass FIR before testing the four rules
(section II-C): 2,057 taps at 32 Hz, 0.35 Hz cut-off, linear phase. These tests
pin the filter as re-derived for the device's rate, what it does to a spike the
rules would otherwise flag, and that it never runs across a recording hole or
a missing sample.
"""

import numpy as np
import pytest
from scipy import signal

from riseup.preprocessing.sensors.eda import quality

FS = 4.0


# --- the design -------------------------------------------------------------


@pytest.mark.parametrize(("fs", "numtaps"), [(4.0, 257), (32.0, 2057), (16.0, 1029)])
def test_the_paper_s_span_is_kept_and_the_length_re_derived_for_the_rate(fs, numtaps):
    """2,057 taps at 32 Hz is the paper's own filter; 257 at the E4's 4 Hz."""
    design = quality.despiking_filter(fs)["design"]
    assert design["numtaps"] == numtaps
    assert design["span_s"] <= quality.DESPIKE_SPAN_S


@pytest.mark.parametrize("fs", [3.999024238085907, 4.0, 4.0001])
def test_a_rate_inferred_either_side_of_four_hertz_gets_the_same_filter(fs):
    """4 Hz sits on a rounding tie; the floor keeps jitter from flipping the length."""
    assert quality.despiking_filter(fs)["design"]["numtaps"] == 257


def test_the_taps_are_the_firwin_hamming_low_pass_at_the_paper_s_cut_off():
    built = quality.despiking_filter(FS)
    expected = signal.firwin(257, 0.35, window="hamming", fs=FS)
    np.testing.assert_array_equal(built["taps"], expected)
    taps = built["taps"]
    # Symmetric (linear phase) and unit gain at DC, so a level passes unchanged.
    np.testing.assert_allclose(taps, taps[::-1])
    assert taps.sum() == pytest.approx(1.0)
    # firwin's cut-off is the half-amplitude point; far above it the gain is gone.
    freqs, response = signal.freqz(taps, worN=[0.35, 1.0], fs=FS)
    assert abs(response[0]) == pytest.approx(0.5, abs=0.01)
    assert abs(response[1]) < 1e-3


def test_the_design_is_recorded_with_its_reference():
    design = quality.despiking_filter(FS)["design"]
    assert design["cutoff_hz"] == 0.35
    assert design["fs"] == FS
    assert design["window"] == "hamming"
    assert "firwin" in design["method"]
    assert "Kleckner" in design["reference"]


def test_a_rate_with_no_room_for_the_cut_off_raises():
    with pytest.raises(ValueError, match="twice the 0.35 Hz"):
        quality.despiking_filter(0.5)


# --- what it does to the signal ---------------------------------------------


def test_a_level_and_a_trend_pass_unchanged_up_to_the_edges():
    """Odd reflection at each end preserves a constant and a straight line."""
    ramp = np.linspace(1.0, 3.0, 2000)
    out = quality.despike(ramp, fs=FS)["eda"]
    np.testing.assert_allclose(out, ramp, atol=1e-9)


def test_the_group_delay_is_removed():
    """A symmetric bump stays centred where it was, not 128 samples later."""
    bump = np.full(2000, 2.0)
    bump[990:1011] += np.hanning(21)
    out = quality.despike(bump, fs=FS)["eda"]
    assert int(np.argmax(out)) == 1000


def test_a_spike_the_rules_flag_unfiltered_passes_after_filtering():
    """The paper's purpose for the filter: a one-sample jump is noise, not skin.

    A 3 microsiemens jump between consecutive 4 Hz samples is a 12 microsiemens/s
    slew, over rule 2's 10, and rule 4 then removes 5 s either side. After the
    0.35 Hz low-pass the same spike is a small, slow bump that no rule flags.
    """
    eda = np.full(4000, 2.0)
    eda[2000] = 5.0
    temperature = np.full(eda.size, 33.0)

    raw = quality.kleckner_validity(eda, temperature, fs=FS)
    assert not raw["valid"][2000]
    assert raw["valid_fraction"] < 1.0

    filtered = quality.despike(eda, fs=FS)["eda"]
    after = quality.kleckner_validity(filtered, temperature, fs=FS)
    assert after["valid"].all()


def test_a_one_sample_dropout_is_smoothed_out_of_rule_1():
    eda = np.full(4000, 2.0)
    eda[1500] = 0.0  # below rule 1's 0.05 floor for one sample
    filtered = quality.despike(eda, fs=FS)["eda"]
    assert filtered.min() > 0.05


# --- holes and missing samples ----------------------------------------------


def test_no_filter_runs_across_a_hole():
    """Two levels either side of a hole stay themselves, to rounding: the filtering's arithmetic gives
    a level back 2e-16 off on x86-64 (exact on Apple's arm64), while a filter run across the hole
    moves the samples beside it by whole units."""
    eda = np.concatenate([np.full(600, 1.0), np.full(600, 20.0)])
    cut = quality.despike(eda, fs=FS, breaks=[599])
    np.testing.assert_allclose(cut["eda"], eda, rtol=1e-12, atol=0)
    assert cut["n_stretches"] == 2

    # Told nothing, the filter smooths the step across the junction.
    welded = quality.despike(eda, fs=FS)["eda"]
    assert 1.0 < welded[599] < 20.0
    assert 1.0 < welded[600] < 20.0


def test_a_missing_sample_stays_missing_and_does_not_spread():
    eda = np.full(2000, 2.0)
    eda[1000] = np.nan
    out = quality.despike(eda, fs=FS)
    assert np.isnan(out["eda"][1000])
    assert np.isfinite(np.delete(out["eda"], 1000)).all()
    assert out["n_stretches"] == 2


def test_a_stretch_shorter_than_the_filter_is_left_unfiltered_and_counted():
    long = np.full(1000, 2.0)
    short = np.full(100, 7.0)
    short[50] = 12.0  # a spike the filter would have smoothed
    eda = np.concatenate([long, short])
    out = quality.despike(eda, fs=FS, breaks=[999])
    np.testing.assert_array_equal(out["eda"][1000:], short)
    assert out["n_stretches_unfiltered"] == 1
    assert out["n_samples_unfiltered"] == 100


def test_an_empty_signal_is_returned_empty():
    out = quality.despike(np.zeros(0), fs=FS)
    assert out["eda"].size == 0
    assert out["n_stretches"] == 0
