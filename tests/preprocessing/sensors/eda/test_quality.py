"""Tests for Kleckner et al. (2018)'s four rules.

Each rule is exercised alone, on a signal built so that exactly one of them can
fire. That matters more than usual here: the four overlap heavily on real data
(a span off the wrist is out of range *and* cold *and* adjacent to a
transition), so a test on realistic signal would pass with any three of them
implemented.
"""

import numpy as np
import pytest

from riseup.preprocessing.sensors.eda import quality

FS = 4.0


def _clean(n=400, value=1.0):
    """A constant, plausible, wrist-temperature recording -- nothing to flag."""
    return np.full(n, value), np.full(n, 33.0)


def test_a_clean_signal_is_entirely_valid():
    eda, temperature = _clean()
    out = quality.kleckner_validity(eda, temperature, fs=FS)
    assert out["valid"].all()
    assert out["valid_fraction"] == 1.0
    assert out["has_temperature"] is True


def test_rule_1_flags_values_outside_the_published_range():
    eda, temperature = _clean()
    eda[100] = 0.01  # below 0.05 uS -- the dominant real-world failure
    eda[200] = 75.0  # above 60 uS
    out = quality.kleckner_validity(
        eda, temperature, fs=FS, dilation_s=0.0, max_slew_us_per_s=1e9
    )
    assert not out["valid"][100]
    assert not out["valid"][200]
    assert out["rule_fractions"]["out_of_range"] == pytest.approx(2 / len(eda))


def test_rule_1s_ceiling_is_a_parameter_not_a_constant():
    # Some E4 work raises it to the device's own 100 uS maximum. It must be
    # reachable without editing the module.
    eda, temperature = _clean()
    eda[50] = 75.0
    # Rule 2 disabled, so only rule 1's ceiling can decide this sample: a 74 uS
    # step is also a slew violation, and the test would otherwise pass for the
    # wrong reason.
    strict = quality.kleckner_validity(
        eda, temperature, fs=FS, dilation_s=0.0, max_slew_us_per_s=1e9
    )
    assert not strict["valid"][50]
    relaxed = quality.kleckner_validity(
        eda, temperature, fs=FS, dilation_s=0.0, max_slew_us_per_s=1e9,
        eda_range_us=(0.05, 100.0),
    )
    assert relaxed["valid"][50]


def test_rule_2_flags_both_endpoints_of_too_fast_a_change():
    # A slew is a property of the INTERVAL, and there is no way to tell which
    # of the two readings was the bad one, so both are flagged.
    eda, temperature = _clean()
    eda[200] = 5.0  # a 4 uS jump at 4 Hz = 16 uS/s, over the 10 uS/s rule
    out = quality.kleckner_validity(eda, temperature, fs=FS, dilation_s=0.0)
    assert not out["valid"][199]
    assert not out["valid"][200]
    assert out["valid"][198]


def test_rule_2_is_scaled_by_the_sampling_rate_not_by_the_sample_index():
    # The same jump is a violation at 4 Hz and not at 0.5 Hz. This is why fs is
    # required rather than inferred inside the function.
    eda, temperature = _clean()
    eda[200] = 4.0  # a 3 uS step
    assert not quality.kleckner_validity(eda, temperature, fs=4.0, dilation_s=0.0)["valid"][200]
    assert quality.kleckner_validity(eda, temperature, fs=0.5, dilation_s=0.0)["valid"][200]


def test_rule_3_flags_temperatures_that_imply_the_band_is_off():
    eda, temperature = _clean()
    temperature[150:160] = 22.0  # room air
    out = quality.kleckner_validity(eda, temperature, fs=FS, dilation_s=0.0)
    assert not out["valid"][150:160].any()
    assert out["valid"][149]
    assert out["rule_fractions"]["temperature"] == pytest.approx(10 / len(eda))


def test_rule_3_is_skipped_and_reported_rather_than_silently_passed():
    # An ActiGraph records no temperature. Treating "no thermometer" as "the
    # thermometer said 33 C" would report a cleaner signal than was measured.
    eda, _ = _clean()
    out = quality.kleckner_validity(eda, None, fs=FS)
    assert out["has_temperature"] is False
    assert out["rule_fractions"]["temperature"] is None
    assert out["valid"].all()


def test_rule_4_dilates_a_flagged_span_by_five_seconds_either_side():
    eda, temperature = _clean()
    temperature[200] = 22.0
    out = quality.kleckner_validity(eda, temperature, fs=FS, dilation_s=5.0)
    # 5 s at 4 Hz = 20 samples on each side, inclusive of the flagged one.
    assert not out["valid"][180:221].any()
    assert out["valid"][179]
    assert out["valid"][221]


def test_missing_samples_are_invalid_and_counted_apart_from_implausible_ones():
    # qc.flag_out_of_range deliberately never flags NaN -- absence is not
    # implausibility -- so this module has to invalidate it separately, and the
    # two counts stay distinguishable in the report.
    eda, temperature = _clean()
    eda[300] = np.nan
    out = quality.kleckner_validity(
        eda, temperature, fs=FS, dilation_s=0.0, max_slew_us_per_s=1e9
    )
    assert not out["valid"][300]
    assert out["rule_fractions"]["missing"] == pytest.approx(1 / len(eda))
    assert out["rule_fractions"]["out_of_range"] == 0.0


def test_a_length_mismatch_raises_rather_than_broadcasting():
    # Rule 3 judges each EDA sample by the temperature at that instant. A
    # silently truncated or recycled temperature array would score the wrong
    # samples, and nothing downstream could detect it.
    eda, _ = _clean(n=400)
    with pytest.raises(ValueError, match="sample-aligned"):
        quality.kleckner_validity(eda, np.full(399, 33.0), fs=FS)


def test_an_empty_signal_reports_zero_valid_rather_than_raising():
    out = quality.kleckner_validity(np.zeros(0), None, fs=FS)
    assert out["valid"].size == 0
    assert out["valid_fraction"] == 0.0


@pytest.mark.parametrize("fs", [0.0, -4.0])
def test_a_non_positive_rate_raises(fs):
    with pytest.raises(ValueError, match="fs must be positive"):
        quality.kleckner_validity(np.ones(10), None, fs=fs)
