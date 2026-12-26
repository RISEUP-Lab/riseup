"""Tests for sensors_extraction.py's raw-signal plausibility QC (`_raw_signal_qc`).

qc.py's primitives had no production caller until this wiring; these tests
cover the composition of those primitives into a per-recording QC record,
plus how the bound for accelerometer magnitude is established (the cast
sidecar's own `accelRange`, or an explicit override, or "not checked"), and
how saturation is counted: at either of the rails each adapter declares for its
device, within half a count.
"""

import numpy as np
import pytest

from riseup.preprocessing import rawsignal
from riseup.preprocessing import sensors_extraction
from riseup.preprocessing.datasets.axivity import adapt as axivity_adapt
from riseup.preprocessing.datasets.e4 import adapt as e4_adapt
from riseup.preprocessing.datasets.eplus import adapt as eplus_adapt

#: What each raw-sensor adapter declares of its accelerometer, built by the
#: adapter's own rule: the range, and the rails with their step.
DEVICES: dict[str, dict] = {
    # 8-bit two's complement at 64 counts per g: -2.000 to +1.984 g.
    "e4": {
        "accel_range_g": e4_adapt.ACCEL_RANGE_G,
        **rawsignal.accel_rails(e4_adapt.ACC_COUNT_MIN, e4_adapt.ACC_COUNT_MAX, 1 / e4_adapt.ACC_LSB_PER_G),
    },
    # An AX6 at +/-8 g: 16 bits at 1/4096 g, -8.000 to +7.99976 g.
    "ax6_8g": {
        "accel_range_g": 8.0,
        **axivity_adapt.accel_rails_of({"AccelRange": 8.0, "AccelUnit": 1 / 4096, "AccelPacking": "unpacked"}),
    },
    # An AX3 at +/-8 g, packed: the sensor's 10-bit mode, -8.000 to +7.984 g.
    "ax3_8g_packed": {
        "accel_range_g": 8.0,
        **axivity_adapt.accel_rails_of({"AccelRange": 8.0, "AccelUnit": 1 / 256, "AccelPacking": "packed"}),
    },
    # An AX3 at +/-8 g, unpacked: full resolution, 1/256 g, -8.000 to +7.996 g.
    "ax3_8g_unpacked": {
        "accel_range_g": 8.0,
        **axivity_adapt.accel_rails_of({"AccelRange": 8.0, "AccelUnit": 1 / 256, "AccelPacking": "unpacked"}),
    },
    # An EmbracePlus as its imuParams declare it: -32768 to 32768 counts at 1/2048 g.
    "eplus": {"accel_range_g": 16.0, **eplus_adapt.accel_rails_of([[-32768, 32768]], 16 / 32768)},
}

#: The device most tests below run on: an AX6 at +/-8 g.
AX6_8G = DEVICES["ax6_8g"]


def _signal(n=100, *, magnitude=1.0, temperature=28.0):
    time = np.arange(n) * np.timedelta64(80, "ms") + np.datetime64("2026-01-01T00:00:00")
    accel = np.zeros((n, 3))
    accel[:, 2] = magnitude
    return time, accel, np.full(n, float(temperature))


def _epochs_with(wear, temp):
    import pandas as pd

    return pd.DataFrame(
        {
            "wear_flag": pd.array(wear, dtype="boolean"),
            "temp_avg": np.asarray(temp, dtype=float),
        }
    )


def test_wear_temperature_counts_cross_tabulate_the_verdict_against_the_skin():
    # Four epochs the accelerometer called worn -- one of them on a cold wrist
    # -- and four it called off, two of them on warm skin. One epoch of each
    # verdict has no temperature and enters no count.
    epochs = _epochs_with(
        wear=[True, True, True, True, False, False, False, False],
        temp=[34.0, 35.0, 26.0, np.nan, 34.0, 33.0, 22.0, np.nan],
    )
    counts = sensors_extraction._wear_temperature_counts(epochs, (30.0, 40.0))
    assert counts == {
        "skin_temperature_range_c": [30.0, 40.0],
        "n_epochs_temperature_checked": 6,
        "n_epochs_nonwear": 3,
        "n_epochs_nonwear_warm": 2,
        "n_epochs_worn": 3,
        "n_epochs_worn_cold": 1,
    }


def test_wear_temperature_check_not_run_reports_none_not_zero():
    # A zero would read as "measured, and no disagreement"; None says the
    # caller never declared the channel to be skin temperature (ICL's is not).
    epochs = _epochs_with(wear=[True, False], temp=[34.0, 34.0])
    counts = sensors_extraction._wear_temperature_counts(epochs, None)
    assert set(counts) == set(sensors_extraction.WEAR_TEMPERATURE_KEYS)
    assert all(v is None for v in counts.values())


def test_wear_temperature_counts_sum_across_sessions():
    # Counts, so a subject is the sum of its sessions; a fraction would have
    # to be re-weighted and the reducer weights by sample count, not epochs.
    a = sensors_extraction._wear_temperature_counts(
        _epochs_with(wear=[False, False], temp=[34.0, 22.0]), (30.0, 40.0)
    )
    b = sensors_extraction._wear_temperature_counts(
        _epochs_with(wear=[False, True], temp=[35.0, 25.0]), (30.0, 40.0)
    )
    rolled = sensors_extraction._aggregate_qc(
        [{"qc": a, "n_samples": 10}, {"qc": b, "n_samples": 10}]
    )
    assert rolled["n_epochs_nonwear"] == 3
    assert rolled["n_epochs_nonwear_warm"] == 2
    assert rolled["n_epochs_worn_cold"] == 1
    assert rolled["skin_temperature_range_c"] == [30.0, 40.0]


def test_temperature_entries_come_from_the_sessions_that_have_one():
    """A session without temperature reports its temperature entries as None; the subject's come from the
    sessions that have one, and are None only when none has, beside the count of those without."""
    with_temperature = {
        **sensors_extraction._wear_temperature_counts(
            _epochs_with(wear=[False, True], temp=[35.0, 25.0]), (30.0, 40.0)),
        "has_temperature": True, "frac_temperature_out_of_range": 0.5,
    }
    without = {**dict.fromkeys(sensors_extraction.WEAR_TEMPERATURE_KEYS), "has_temperature": False,
               "frac_temperature_out_of_range": None}
    rolled = sensors_extraction._aggregate_qc(
        [{"qc": with_temperature, "n_samples": 10}, {"qc": without, "n_samples": 30}])
    assert rolled["n_epochs_worn_cold"] == 1 and rolled["n_epochs_nonwear_warm"] == 1
    assert rolled["frac_temperature_out_of_range"] == 0.5
    assert rolled["skin_temperature_range_c"] == [30.0, 40.0]
    assert rolled["has_temperature"] is True and rolled["n_sessions_without_temperature"] == 1
    keys = list(rolled)
    assert keys.index("n_sessions_without_temperature") == keys.index("has_temperature") + 1
    alone = sensors_extraction._aggregate_qc([{"qc": without, "n_samples": 30}])
    assert alone["n_epochs_worn_cold"] is None and alone["frac_temperature_out_of_range"] is None
    assert alone["n_sessions_without_temperature"] == 1


def test_clean_signal_reports_no_violations():
    time, accel, temperature = _signal()

    report = sensors_extraction._raw_signal_qc(
        time,
        accel,
        temperature,
        metadata={**AX6_8G, "read_errors": 0},
        accel_magnitude_max_g=None,
        temperature_range_c=sensors_extraction.DEFAULT_TEMPERATURE_RANGE_C,
    )

    assert report["n_timestamp_violations"] == 0
    assert report["frac_accel_axis_saturated"] == 0.0
    assert report["frac_accel_out_of_range"] == 0.0
    assert report["frac_temperature_out_of_range"] == 0.0
    assert report["accel_range_g"] == 8.0
    assert report["accel_rails_g"] == [-8.0, 32767 / 4096]
    assert report["accel_lsb_g"] == 1 / 4096
    # Derived from the per-axis range, not equal to it: all three axes at the
    # rail simultaneously is a legitimate sqrt(3) * 8 g magnitude.
    assert report["accel_magnitude_max_g"] == pytest.approx(np.sqrt(3) * 8.0)
    assert report["read_errors"] == 0


def test_non_monotonic_timestamps_are_counted():
    time, accel, temperature = _signal(n=10)
    time[5] = time[4]  # a duplicate tick, which a stable sort leaves in place
    time[8] = time[6]  # and a backward one

    report = sensors_extraction._raw_signal_qc(
        time, accel, temperature,
        metadata={}, accel_magnitude_max_g=None,
        temperature_range_c=sensors_extraction.DEFAULT_TEMPERATURE_RANGE_C,
    )

    assert report["n_timestamp_violations"] == 2


def test_impossible_magnitude_is_flagged():
    time, accel, temperature = _signal(n=10)
    accel[3, 0] = 20.0  # beyond sqrt(3) * 8 g: no scaling of this device does that

    report = sensors_extraction._raw_signal_qc(
        time, accel, temperature,
        metadata=AX6_8G, accel_magnitude_max_g=None,
        temperature_range_c=sensors_extraction.DEFAULT_TEMPERATURE_RANGE_C,
    )

    assert report["frac_accel_out_of_range"] == pytest.approx(0.1)


def test_legitimate_multi_axis_magnitude_is_not_flagged():
    # The distinction this split exists for: |a| = 8*sqrt(3) = 13.86 g on an
    # 8 g device is ordinary vigorous movement with every axis at the rail,
    # not an error -- but it *is* clipping, so it belongs in the saturation
    # fraction and not in the out-of-range one.
    time, accel, temperature = _signal(n=10)
    accel[3] = [8.0, 8.0, 8.0]

    report = sensors_extraction._raw_signal_qc(
        time, accel, temperature,
        metadata=AX6_8G, accel_magnitude_max_g=None,
        temperature_range_c=sensors_extraction.DEFAULT_TEMPERATURE_RANGE_C,
    )

    assert report["frac_accel_out_of_range"] == 0.0
    assert report["frac_accel_axis_saturated"] == pytest.approx(0.1)


def test_axis_saturation_counts_samples_sitting_exactly_at_the_rail():
    # A clipped sample reads exactly +/-8.000 g on a +/-8 g device; an inclusive bound would
    # report zero clipping on a visibly clipped recording.
    time, accel, temperature = _signal(n=10)
    accel[2, 1] = -8.0

    report = sensors_extraction._raw_signal_qc(
        time, accel, temperature,
        metadata=AX6_8G, accel_magnitude_max_g=None,
        temperature_range_c=sensors_extraction.DEFAULT_TEMPERATURE_RANGE_C,
    )

    assert report["frac_accel_axis_saturated"] == pytest.approx(0.1)


def _qc_of(accel, metadata):
    time, _, temperature = _signal(n=len(accel))
    return sensors_extraction._raw_signal_qc(
        time, accel, temperature,
        metadata=metadata, accel_magnitude_max_g=None,
        temperature_range_c=sensors_extraction.DEFAULT_TEMPERATURE_RANGE_C,
    )


def _at_rest(n=10):
    accel = np.zeros((n, 3))
    accel[:, 2] = 1.0
    return accel


@pytest.mark.parametrize("device", sorted(DEVICES))
def test_a_sample_at_either_rail_is_saturated(device):
    # One sample at the lowest reading (x), one at the highest (y): both are
    # clipping, whatever the device's rails, symmetric or not.
    metadata = DEVICES[device]
    low, high = metadata["accel_rails_g"]
    accel = _at_rest()
    accel[2, 0] = low
    accel[5, 1] = high

    report = _qc_of(accel, metadata)

    assert report["frac_accel_axis_saturated"] == pytest.approx(0.2)
    assert report["accel_rails_g"] == [low, high]
    assert report["accel_lsb_g"] == metadata["accel_lsb_g"]


@pytest.mark.parametrize("device", sorted(DEVICES))
def test_a_sample_within_half_a_count_of_a_rail_is_at_it(device):
    metadata = DEVICES[device]
    (low, high), lsb = metadata["accel_rails_g"], metadata["accel_lsb_g"]
    accel = _at_rest()
    accel[2, 0] = low + 0.49 * lsb
    accel[5, 2] = high - 0.49 * lsb

    assert _qc_of(accel, metadata)["frac_accel_axis_saturated"] == pytest.approx(0.2)


@pytest.mark.parametrize("device", sorted(DEVICES))
def test_the_count_next_to_a_rail_is_not_saturated(device):
    metadata = DEVICES[device]
    (low, high), lsb = metadata["accel_rails_g"], metadata["accel_lsb_g"]
    accel = _at_rest()
    accel[2, 0] = low + lsb
    accel[5, 1] = high - lsb

    assert _qc_of(accel, metadata)["frac_accel_axis_saturated"] == 0.0


def test_an_e4_axis_stuck_at_its_positive_rail_is_counted():
    # An E4 axis held at its positive rail (+127 counts, +1.984 g) in most
    # samples: tested against +/-2 g it would read as almost no clipping.
    accel = _at_rest(100)
    accel[:61, 2] = 127 / 64

    assert _qc_of(accel, DEVICES["e4"])["frac_accel_axis_saturated"] == pytest.approx(0.61)


def test_a_declared_range_without_rails_is_not_checked_as_a_symmetric_one():
    # The range still bounds the magnitude; saturation needs the device's rails
    # and is not run against +/-range in their absence.
    accel = _at_rest()
    accel[2, 0] = -8.0

    report = _qc_of(accel, {"accel_range_g": 8.0})

    assert report["frac_accel_axis_saturated"] is None
    assert report["accel_rails_g"] is None and report["accel_lsb_g"] is None
    assert report["frac_accel_out_of_range"] == 0.0


def test_saturated_samples_are_reported_as_a_fraction_of_samples_not_of_axis_values():
    # Two axes of one sample at a rail are one saturated sample.
    accel = _at_rest()
    low, high = AX6_8G["accel_rails_g"]
    accel[3] = [low, high, 1.0]

    assert _qc_of(accel, AX6_8G)["frac_accel_axis_saturated"] == pytest.approx(0.1)


def test_explicit_bound_overrides_the_sidecar():
    time, accel, temperature = _signal(n=10, magnitude=4.0)

    from_sidecar = sensors_extraction._raw_signal_qc(
        time, accel, temperature,
        metadata=AX6_8G, accel_magnitude_max_g=None,
        temperature_range_c=sensors_extraction.DEFAULT_TEMPERATURE_RANGE_C,
    )
    overridden = sensors_extraction._raw_signal_qc(
        time, accel, temperature,
        metadata=AX6_8G, accel_magnitude_max_g=2.0,
        temperature_range_c=sensors_extraction.DEFAULT_TEMPERATURE_RANGE_C,
    )

    assert from_sidecar["frac_accel_out_of_range"] == 0.0
    assert overridden["accel_magnitude_max_g"] == 2.0
    assert overridden["frac_accel_out_of_range"] == 1.0
    # The saturation check keeps using the sidecar's per-axis range either way.
    assert overridden["frac_accel_axis_saturated"] == 0.0


def test_no_declared_range_reports_not_checked_rather_than_guessing():
    # A subject whose sessions declare different ranges (or none at all) has
    # no single bound; reporting None keeps "didn't check" distinguishable
    # from "checked and found nothing".
    time, accel, temperature = _signal()

    report = sensors_extraction._raw_signal_qc(
        time, accel, temperature,
        metadata={"accel_range_g": None}, accel_magnitude_max_g=None,
        temperature_range_c=sensors_extraction.DEFAULT_TEMPERATURE_RANGE_C,
    )

    assert report["accel_magnitude_max_g"] is None
    assert report["frac_accel_out_of_range"] is None
    assert report["accel_range_g"] is None
    assert report["frac_accel_axis_saturated"] is None
    assert report["accel_rails_g"] is None and report["accel_lsb_g"] is None


def test_implausible_temperature_is_flagged():
    time, accel, temperature = _signal(n=10)
    temperature[:2] = -40.0  # a sensor fault or a mis-scaled channel

    report = sensors_extraction._raw_signal_qc(
        time, accel, temperature,
        metadata={}, accel_magnitude_max_g=None,
        temperature_range_c=sensors_extraction.DEFAULT_TEMPERATURE_RANGE_C,
    )

    assert report["frac_temperature_out_of_range"] == pytest.approx(0.2)


def test_read_errors_absent_from_a_pre_fix_cast_reports_none():
    time, accel, temperature = _signal()

    report = sensors_extraction._raw_signal_qc(
        time, accel, temperature,
        metadata={}, accel_magnitude_max_g=None,
        temperature_range_c=sensors_extraction.DEFAULT_TEMPERATURE_RANGE_C,
    )

    assert report["read_errors"] is None


# --- temperature-free devices (ActiGraph .gt3x) ------------------------------


def test_absent_temperature_reports_not_checked_not_clean():
    """A bound that could not be applied is None, never a clean 0.0.

    Same convention `accel_magnitude_max_g` already follows: a QC record
    where the check never ran must be distinguishable from one where it ran
    and found nothing.
    """
    time, accel, _ = _signal()

    report = sensors_extraction._raw_signal_qc(
        time, accel, None,
        metadata=AX6_8G, accel_magnitude_max_g=None,
        temperature_range_c=sensors_extraction.DEFAULT_TEMPERATURE_RANGE_C,
    )

    assert report["has_temperature"] is False
    assert report["frac_temperature_out_of_range"] is None
    assert report["temperature_range_c"] is None
    # The accelerometer checks are unaffected -- they never needed temperature.
    assert report["frac_accel_out_of_range"] == 0.0
    assert report["frac_accel_axis_saturated"] == 0.0


def test_present_temperature_reports_the_bounds_it_used():
    time, accel, temperature = _signal()

    report = sensors_extraction._raw_signal_qc(
        time, accel, temperature,
        metadata={}, accel_magnitude_max_g=None,
        temperature_range_c=sensors_extraction.DEFAULT_TEMPERATURE_RANGE_C,
    )

    assert report["has_temperature"] is True
    assert report["temperature_range_c"] == [10.0, 45.0]
