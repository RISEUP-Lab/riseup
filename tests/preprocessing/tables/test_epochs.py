"""Unit tests for the canonical epoch table's source-neutral half.

``aggregate_epochs()`` and ``wear_from_coverage()`` -- pure fixtures throughout
except the last two tests, which run against real Axivity pipeline output on the ICL root.
"""

import warnings
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing import schema
from riseup.preprocessing.sensors.accelerometer import epoching
from riseup.preprocessing.tables import epochs as epoch_table

#: What ``aggregate_epochs`` requires and never defaults:
#: which mean channels are worn-only, and the coarser wear flag's threshold.
#: Most of this suite was written against all-epoch means and the 20-of-60
#: coverage rule, and pins that baseline once here; the tests of the worn-only
#: means and of the threshold pass their own, and
#: ``test_the_worn_only_channels_and_the_threshold_are_required`` holds the
#: package to refusing a call without them.
_BASELINE = {
    "worn_only_means": (),
    "min_valid_fraction": epoch_table.DEFAULT_MIN_VALID_FRACTION,
}


def _aggregate(frame, **kwargs):
    """``aggregate_epochs`` with :data:`_BASELINE` for whatever ``kwargs`` leaves out."""
    if "min_valid_minutes" in kwargs:
        kwargs.setdefault("min_valid_fraction", None)
    return epoch_table.aggregate_epochs(frame, **{**_BASELINE, **kwargs})


def _epochs(
    n=1440,
    *,
    epoch_length_s=60,
    start="2026-01-01",
    participant_id="sub-001",
    session_id="ses-001",
    wear=True,
    enmo=0.01,
    mad=np.nan,
    steps=np.nan,
    hr_avg=np.nan,
    temp_avg=np.nan,
    eda_scl_mean=np.nan,
    eda_valid_fraction=np.nan,
    eda_scr_count=np.nan,
    eda_scr_amplitude_sum=np.nan,
    bvp_quality_mean=np.nan,
    n_valid_minutes=pd.NA,
    source="icl_raw",
):
    """A clean single-subject canonical epoch table."""
    return pd.DataFrame(
        {
            "participant_id": participant_id,
            "session_id": session_id,
            "timestamp": pd.date_range(start, periods=n, freq=f"{epoch_length_s}s"),
            "epoch_length_s": epoch_length_s,
            "enmo": enmo,
            "mad": mad,
            "steps": steps,
            "hr_avg": hr_avg,
            "temp_avg": temp_avg,
            "eda_scl_mean": eda_scl_mean,
            "eda_valid_fraction": eda_valid_fraction,
            "eda_scr_count": eda_scr_count,
            "eda_scr_amplitude_sum": eda_scr_amplitude_sum,
            "bvp_quality_mean": bvp_quality_mean,
            "n_valid_minutes": n_valid_minutes,
            "wear_flag": wear,
            "sleep_stage": "wake",
            "source": source,
        }
    ).astype(schema.EPOCH_DTYPES)


# --- wear_from_coverage -----------------------------------------------------


def test_an_aggregate_to_value_is_read_in_whole_seconds_and_anything_else_is_refused():
    """As a runner takes it (text) or a build record holds it: ``"off"`` is none, never a number truncated."""
    assert epoch_table.aggregate_seconds(epoch_table.NO_AGGREGATE) is None
    assert epoch_table.aggregate_seconds(None) is None
    assert epoch_table.aggregate_seconds("3600") == 3600
    assert epoch_table.aggregate_seconds(3600) == 3600 and epoch_table.aggregate_seconds(3600.0) == 3600
    assert epoch_table.aggregate_seconds(np.int64(300)) == 300
    for refused in (3600.5, float("nan"), float("inf"), "3600.5", "an hour", True, [3600]):
        with pytest.raises(ValueError):
            epoch_table.aggregate_seconds(refused)


def test_coverage_at_or_above_the_threshold_is_worn():
    # The coverage threshold, resolution-generally: 20 of 60 minutes.
    flags = epoch_table.wear_from_coverage([0, 19, 20, 60], epoch_length_s=3600)
    assert flags.tolist() == [False, False, True, True]


def test_the_default_threshold_is_a_fraction_so_it_survives_a_change_of_resolution():
    # "20 minutes" is unsatisfiable at a 60 s epoch; a third of the epoch is not.
    assert epoch_table.DEFAULT_MIN_VALID_FRACTION == 20.0 / 60.0
    hourly = epoch_table.wear_from_coverage([20.0], epoch_length_s=3600)
    minute = epoch_table.wear_from_coverage([1.0], epoch_length_s=60)
    assert hourly.tolist() == minute.tolist() == [True]


def test_an_absolute_threshold_overrides_the_default_fraction():
    flags = epoch_table.wear_from_coverage(
        [10, 30], epoch_length_s=3600, min_valid_minutes=30
    )
    assert flags.tolist() == [False, True]


def test_a_fractional_threshold_is_taken_relative_to_the_epoch():
    flags = epoch_table.wear_from_coverage(
        [29, 30], epoch_length_s=3600, min_valid_fraction=0.5
    )
    assert flags.tolist() == [False, True]


def test_rejects_two_thresholds_at_once():
    with pytest.raises(ValueError, match="at most one of"):
        epoch_table.wear_from_coverage(
            [30], epoch_length_s=3600, min_valid_minutes=20, min_valid_fraction=0.5
        )


@pytest.mark.parametrize("minutes", [-1, 61, float("nan")])
def test_a_threshold_in_minutes_outside_the_epoch_is_refused(minutes):
    """The bound a fraction has, 0 to 1, in minutes: above the epoch's length no epoch could be worn."""
    with pytest.raises(ValueError, match=r"min_valid_minutes must lie in \[0, 60\] for a 3600 s epoch"):
        epoch_table.wear_from_coverage([30], epoch_length_s=3600, min_valid_minutes=minutes)
    with pytest.raises(ValueError, match=r"min_valid_minutes must lie in \[0, 60\]"):
        epoch_table.resolve_wear_threshold_minutes(epoch_length_s=3600, min_valid_minutes=minutes)


@pytest.mark.parametrize(("minutes", "epoch_length_s"), [(0, 3600), (60, 3600), (1, 60), (0.5, 30)])
def test_a_threshold_in_minutes_from_0_to_the_epoch_is_accepted(minutes, epoch_length_s):
    assert epoch_table.resolve_wear_threshold_minutes(
        epoch_length_s=epoch_length_s, min_valid_minutes=minutes
    ) == minutes


def test_the_threshold_is_checked_before_the_coverage_is_read():
    with pytest.raises(ValueError, match="min_valid_minutes must lie in"):
        epoch_table.wear_from_coverage([1000], epoch_length_s=3600, min_valid_minutes=90)


@pytest.mark.parametrize("fraction", [-0.1, 1.5, float("nan")])
def test_the_share_rule_names_its_setting(fraction):
    with pytest.raises(ValueError, match="min_wear_fraction_per_hour must be a share from 0 to 1"):
        epoch_table.check_min_valid_fraction(fraction, name="min_wear_fraction_per_hour")
    with pytest.raises(ValueError, match="min_valid_fraction must be a share from 0 to 1"):
        epoch_table.resolve_wear_threshold_minutes(epoch_length_s=3600, min_valid_fraction=fraction)


@pytest.mark.parametrize("fraction", [None, "0.5", b"0.5", bytearray(b"0.5"), np.array("0.5"), True, np.False_,
                                      np.array(True), np.array(True, dtype=object)])
def test_a_share_that_is_not_a_number_or_is_a_flag_is_refused_by_the_one_share_rule(fraction):
    with pytest.raises(TypeError, match=r"min_valid_fraction must be a share, got .*: give a number from 0 to 1"):
        epoch_table.check_min_valid_fraction(fraction)
    if fraction is not None:  # None there is the default share
        with pytest.raises(TypeError, match="min_valid_fraction must be a share"):
            epoch_table.resolve_wear_threshold_minutes(epoch_length_s=3600, min_valid_fraction=fraction)


@pytest.mark.parametrize("fraction", [None, "0.5", b"0.5", True, np.array(True, dtype=object)])
def test_a_sensor_share_and_a_wear_share_refuse_the_same_values(fraction):
    from riseup.preprocessing.sensors import checks

    with pytest.raises(TypeError) as wear:
        epoch_table.check_min_valid_fraction(fraction, name="x")
    with pytest.raises(TypeError) as sensor:
        checks.check_share("x", fraction)
    assert str(wear.value) == str(sensor.value)


@pytest.mark.parametrize("fraction", [0.5, np.float32(0.5), np.array(0.5), Decimal("0.5"), Fraction(1, 2)])
def test_a_sensor_share_and_a_wear_share_accept_the_same_numbers(fraction):
    from riseup.preprocessing.sensors import checks

    assert epoch_table.check_min_valid_fraction(fraction) == checks.check_share("x", fraction) == 0.5


def test_a_coarser_length_names_the_setting_the_caller_takes():
    with pytest.raises(ValueError, match=r"^target_epoch_length_s must be one of"):
        epoch_table.validate_aggregation_lengths(60, 30)
    for target, says in ((30, "aggregate_to must be one of"), (60, "aggregate_to equals the source resolution"),
                         (900, "aggregate_to=900 is not a whole multiple")):
        with pytest.raises(ValueError, match=f"^{says}"):
            epoch_table.validate_aggregation_lengths(600 if target == 900 else 60, target, name="aggregate_to")


def test_wear_from_coverage_is_annotated_with_what_it_returns():
    import typing

    returned = epoch_table.wear_from_coverage([0, 30], epoch_length_s=3600)
    assert isinstance(returned, typing.get_type_hints(epoch_table.wear_from_coverage)["return"])


def test_missing_coverage_raises_rather_than_assuming_wear():
    # An all-worn column is indistinguishable downstream from a genuinely
    # well-worn recording, so absence of the measure must be loud.
    with pytest.raises(ValueError, match="cannot be invented"):
        epoch_table.wear_from_coverage(None, epoch_length_s=3600)


def test_null_coverage_reads_as_undetermined_not_as_either_answer():
    """Undetermined, not raised: were `wear_flag` a non-nullable bool there
    would be nowhere to put "undetermined", and forcing the caller to
    `fillna(0)` would make every participant with no HR sensor read as
    wear_flag=False on every epoch of their record."""
    result = epoch_table.wear_from_coverage([30, None], epoch_length_s=3600)
    assert str(result.dtype) == "boolean"
    assert bool(result[0]) is True
    assert pd.isna(result[1])


def test_undetermined_coverage_is_not_treated_as_zero():
    """A null must not be read as a coverage of 0 -- that is `False`, not `<NA>`."""
    result = epoch_table.wear_from_coverage([0, None], epoch_length_s=3600)
    assert bool(result[0]) is False
    assert pd.isna(result[1])


def test_a_null_never_trips_the_plausibility_guard():
    """`flag_out_of_range` treats a missing value as un-checkable, not as
    out of range -- otherwise every undetermined epoch would raise."""
    result = epoch_table.wear_from_coverage([None, None], epoch_length_s=3600)
    assert result.isna().all()


def test_coverage_with_no_nulls_is_still_fully_determined():
    """The accelerometer path passes non-null coverage and must see no `<NA>`."""
    result = epoch_table.wear_from_coverage([60, 5], epoch_length_s=3600)
    assert not result.isna().any()
    assert result.tolist() == [True, False]


def test_coverage_longer_than_the_epoch_is_refused():
    with pytest.raises(ValueError, match=r"must lie in \[0, 60.0\]"):
        epoch_table.wear_from_coverage([61], epoch_length_s=3600)


def test_rejects_a_resolution_outside_the_canonical_union():
    with pytest.raises(ValueError, match="epoch_length_s must be one of"):
        epoch_table.wear_from_coverage([30], epoch_length_s=7)


def test_accepts_a_pandas_series_with_the_schema_dtype():
    series = pd.Series([0, 45], dtype="Int64")
    assert epoch_table.wear_from_coverage(series, epoch_length_s=3600).tolist() == [
        False,
        True,
    ]


# --- aggregate_epochs: the canonical contract -------------------------------


def test_aggregation_output_passes_the_conformance_gate():
    out = _aggregate(_epochs(), target_epoch_length_s=3600)
    schema.assert_canonical_epochs(out)
    assert list(out.columns) == schema.EPOCH_COLUMNS


def test_one_row_per_target_epoch_at_the_target_resolution():
    out = _aggregate(_epochs(1440), target_epoch_length_s=3600)
    assert len(out) == 24
    assert (out["epoch_length_s"] == 3600).all()
    assert out["timestamp"].tolist() == list(
        pd.date_range("2026-01-01", periods=24, freq="h")
    )


def test_empty_in_empty_out():
    out = _aggregate(_epochs().iloc[0:0], target_epoch_length_s=3600)
    assert out.empty
    assert list(out.columns) == schema.EPOCH_COLUMNS
    schema.assert_canonical_epochs(out)


def test_several_participants_are_aggregated_independently():
    a = _epochs(1440, participant_id=1)
    b = _epochs(1440, participant_id=2, enmo=0.05)
    out = _aggregate(
        pd.concat([a, b], ignore_index=True), target_epoch_length_s=3600
    )
    assert len(out) == 48
    assert out.groupby("participant_id")["enmo"].mean().round(6).tolist() == [0.01, 0.05]


# --- aggregate_epochs: resolution validation --------------------------------


def test_target_must_be_an_allowed_aggregation_resolution():
    # 5 s is a legal *raw* resolution but never an aggregation target.
    with pytest.raises(ValueError, match="target_epoch_length_s must be one of"):
        _aggregate(_epochs(), target_epoch_length_s=5)


def test_refuses_to_upsample():
    with pytest.raises(ValueError, match="only ever coarsens"):
        _aggregate(
            _epochs(24, epoch_length_s=3600), target_epoch_length_s=300
        )


def test_refuses_a_no_op_aggregation():
    with pytest.raises(ValueError, match="equals the source resolution"):
        _aggregate(_epochs(), target_epoch_length_s=60)


def test_refuses_a_target_that_is_not_a_whole_multiple_of_the_source():
    # Unreachable through the public function today -- every coarser pair the
    # three allow-lists admit happens to divide exactly -- so the guard is
    # checked directly. It is what stops a future entry in either list from
    # silently producing target epochs that straddle source epochs.
    with pytest.raises(ValueError, match="not a whole multiple"):
        epoch_table.validate_aggregation_lengths(400, 900)


def test_refuses_a_table_carrying_two_sources():
    frame = _epochs(120)
    frame.loc[frame.index[60:], "source"] = "aou_fitbit_vendor"
    with pytest.raises(ValueError, match="single source"):
        _aggregate(frame, target_epoch_length_s=3600)


def test_refuses_a_non_canonical_input():
    with pytest.raises(schema.SchemaError):
        _aggregate(
            _epochs().drop(columns=["wear_flag"]), target_epoch_length_s=3600
        )


# --- aggregate_epochs: what each channel does -------------------------------


def test_enmo_aggregation_reconstructs_the_coarser_mean_exactly():
    frame = _epochs(120)
    rng = np.random.default_rng(0)
    frame["enmo"] = rng.uniform(0.0, 0.5, len(frame))
    out = _aggregate(frame, target_epoch_length_s=3600)
    expected = frame.groupby(frame["timestamp"].dt.floor("h"))["enmo"].mean()
    np.testing.assert_allclose(out["enmo"].to_numpy(), expected.to_numpy())


def test_a_channel_not_named_worn_only_is_averaged_over_every_epoch():
    # The epoch tables report ENMO unconditionally; which epochs a coarser
    # mean covers is the caller's choice, and here it names none.
    frame = _epochs(60)
    frame.loc[frame.index[:30], "wear_flag"] = False
    frame.loc[frame.index[:30], "enmo"] = 0.0
    frame.loc[frame.index[30:], "enmo"] = 1.0
    out = _aggregate(frame, target_epoch_length_s=3600)
    assert out["enmo"].iloc[0] == pytest.approx(0.5)


# --- aggregate_epochs: worn-only means and the threshold ---------------------


def test_the_worn_only_channels_and_the_threshold_are_required():
    frame = _epochs(120)
    with pytest.raises(TypeError, match="worn_only_means"):
        epoch_table.aggregate_epochs(frame, target_epoch_length_s=3600, min_valid_fraction=0.5)
    with pytest.raises(ValueError, match="threshold"):
        epoch_table.aggregate_epochs(frame, target_epoch_length_s=3600, worn_only_means=())
    with pytest.raises(ValueError, match="at most one"):
        epoch_table.aggregate_epochs(
            frame, target_epoch_length_s=3600, worn_only_means=(),
            min_valid_fraction=0.5, min_valid_minutes=30,
        )


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize(
    ("thresholds", "refusal"),
    [
        ({"min_valid_fraction": 0.5, "min_valid_minutes": 30}, "at most one"),
        ({"min_valid_fraction": 1.5}, "min_valid_fraction must be a share from 0 to 1"),
        ({"min_valid_fraction": -0.5}, "min_valid_fraction must be a share from 0 to 1"),
        ({"min_valid_minutes": 61}, r"min_valid_minutes must lie in \[0, 60\] for a 3600 s epoch"),
        ({"min_valid_minutes": -1}, r"min_valid_minutes must lie in \[0, 60\]"),
    ],
)
def test_the_threshold_is_checked_before_the_aggregation_and_on_an_empty_table(thresholds, refusal, empty, monkeypatch):
    """Refused before a target epoch is summed (the aggregation's first step never runs), and on an empty table,
    which is returned before the rest of the work."""
    frame = _epochs(120).iloc[0:0] if empty else _epochs(120)

    def _never(*args, **kwargs):
        raise AssertionError("the aggregation ran")

    monkeypatch.setattr(epoch_table, "_resolve_coverage", _never)
    with pytest.raises(ValueError, match=refusal):
        epoch_table.aggregate_epochs(frame, target_epoch_length_s=3600, worn_only_means=(), **thresholds)


def test_minutes_are_bounded_by_the_target_epoch_not_the_source():
    """15 of a 15-minute epoch is the whole of it; 16 is more than it can hold."""
    out = _aggregate(_epochs(120), target_epoch_length_s=900, min_valid_minutes=15)
    assert out["wear_flag"].all()
    with pytest.raises(ValueError, match=r"\[0, 15\] for a 900 s epoch"):
        _aggregate(_epochs(120), target_epoch_length_s=900, min_valid_minutes=16)


def test_worn_only_means_names_only_mean_channels():
    with pytest.raises(ValueError, match="not mean channels"):
        _aggregate(_epochs(120), target_epoch_length_s=3600, worn_only_means=("steps",))
    with pytest.raises(ValueError, match="collection of column names"):
        _aggregate(_epochs(120), target_epoch_length_s=3600, worn_only_means="enmo")


def test_the_raw_sensor_worn_only_channels_are_the_bodys():
    # temp_avg is not wear-masked at write time, and
    # eda_valid_fraction and bvp_quality_mean describe the recording.
    assert epoch_table.WORN_MEAN_CHANNELS == ("enmo", "hr_avg", "eda_scl_mean")
    assert set(epoch_table.WORN_MEAN_CHANNELS) <= set(epoch_table._MEAN_CHANNELS)


def test_a_worn_only_mean_averages_the_worn_minutes_alone():
    frame = _epochs(60, hr_avg=70.0, eda_scl_mean=2.0, temp_avg=30.0,
                    eda_valid_fraction=1.0, bvp_quality_mean=0.9)
    off = frame.index[:20]
    frame.loc[off, "wear_flag"] = False
    frame.loc[off, ["enmo", "hr_avg", "eda_scl_mean"]] = [0.0, 50.0, 0.5]
    frame.loc[off, ["temp_avg", "eda_valid_fraction", "bvp_quality_mean"]] = [24.0, 0.0, 0.3]
    out = _aggregate(frame, target_epoch_length_s=3600,
                     worn_only_means=epoch_table.WORN_MEAN_CHANNELS).iloc[0]
    assert out["enmo"] == pytest.approx(0.01)
    assert out["hr_avg"] == pytest.approx(70.0)
    assert out["eda_scl_mean"] == pytest.approx(2.0)
    # ... while the recording's channels keep the mean over all sixty minutes.
    assert out["temp_avg"] == pytest.approx((20 * 24.0 + 40 * 30.0) / 60)
    assert out["eda_valid_fraction"] == pytest.approx(40 / 60)
    assert out["bvp_quality_mean"] == pytest.approx((20 * 0.3 + 40 * 0.9) / 60)


def test_undetermined_wear_is_not_worn_for_a_worn_only_mean():
    frame = _epochs(2, epoch_length_s=1800, source="aou_fitbit_vendor")
    frame["hr_avg"] = [60.0, 80.0]
    frame["n_valid_minutes"] = pd.array([30, 30], dtype="Int64")
    frame["wear_flag"] = pd.array([True, None], dtype="boolean")
    out = _aggregate(frame, target_epoch_length_s=3600, worn_only_means=("hr_avg",))
    assert out["hr_avg"].iloc[0] == pytest.approx(60.0)


def test_an_unworn_hour_has_no_worn_only_mean():
    frame = _epochs(120, wear=False, hr_avg=60.0)
    frame.loc[frame.index[60:], "wear_flag"] = True
    out = _aggregate(frame, target_epoch_length_s=3600,
                     worn_only_means=epoch_table.WORN_MEAN_CHANNELS)
    assert np.isnan(out["enmo"].iloc[0]) and np.isnan(out["hr_avg"].iloc[0])
    assert out["enmo"].iloc[1] == pytest.approx(0.01)
    assert out["wear_flag"].tolist() == [False, True]


def test_the_coarser_wear_flag_at_the_hour_rules_share():
    # 30 of 60 minutes worn is a worn hour at 0.5, as hourly_summary's 0.5
    # makes it a valid hour; 29 is not.
    frame = _epochs(120)
    frame.loc[frame.index[:30], "wear_flag"] = False
    frame.loc[frame.index[60:91], "wear_flag"] = False
    out = _aggregate(frame, target_epoch_length_s=3600, min_valid_fraction=0.5)
    assert out["n_valid_minutes"].tolist() == [30, 29]
    assert out["wear_flag"].tolist() == [True, False]


def test_mad_is_dropped_with_a_warning_rather_than_averaged():
    frame = _epochs(60, mad=0.02)
    with pytest.warns(UserWarning, match="dropping a populated 'mad'"):
        out = _aggregate(frame, target_epoch_length_s=3600)
    assert out["mad"].isna().all()


def test_an_absent_mad_is_dropped_without_a_warning():
    # The warning exists to flag a real loss, not to fire on every raw table
    # that never populated the column.
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        _aggregate(_epochs(60), target_epoch_length_s=3600)


def test_steps_are_summed():
    out = _aggregate(
        _epochs(120, steps=3.0, source="aou_fitbit_vendor"), target_epoch_length_s=3600
    )
    assert (out["steps"] == 180.0).all()


def test_unreported_steps_stay_null_rather_than_zero():
    out = _aggregate(_epochs(120), target_epoch_length_s=3600)
    assert out["steps"].isna().all()


def test_hr_avg_is_weighted_by_measured_coverage():
    # Vendor path: n_valid_minutes IS the sample count, so weighting by it
    # reconstructs the coarser mean exactly rather than averaging averages.
    frame = _epochs(2, epoch_length_s=1800, source="aou_fitbit_vendor")
    frame["hr_avg"] = [60.0, 80.0]
    frame["n_valid_minutes"] = pd.array([10, 30], dtype="Int64")
    out = _aggregate(frame, target_epoch_length_s=3600)
    assert out["hr_avg"].iloc[0] == pytest.approx((60 * 10 + 80 * 30) / 40)


def test_temp_avg_aggregates_as_a_weighted_mean():
    # Legitimate for the same reason it is for enmo and is NOT for mad: each
    # source value is already a mean over that epoch's own samples, so a
    # weighted mean of them is the mean over the coarser bucket.
    frame = _epochs(2, epoch_length_s=1800, source="icl_AX6")
    frame["temp_avg"] = [30.0, 34.0]
    frame["n_valid_minutes"] = pd.array([10, 30], dtype="Int64")
    out = _aggregate(frame, target_epoch_length_s=3600)
    assert out["temp_avg"].iloc[0] == pytest.approx((30 * 10 + 34 * 30) / 40)


def test_temp_avg_skips_nulls_rather_than_poisoning_the_hour():
    # An epoch nulled by the coverage rule must not null the hour containing
    # it -- the remaining epochs are still measurements.
    frame = _epochs(2, epoch_length_s=1800, source="icl_AX6")
    frame["temp_avg"] = [np.nan, 34.0]
    out = _aggregate(frame, target_epoch_length_s=3600)
    assert out["temp_avg"].iloc[0] == pytest.approx(34.0)


def test_temp_avg_is_null_for_an_hour_with_no_temperature_at_all():
    out = _aggregate(_epochs(120), target_epoch_length_s=3600)
    assert out["temp_avg"].isna().all()


def test_equal_weights_can_be_demanded_explicitly():
    frame = _epochs(2, epoch_length_s=1800, source="aou_fitbit_vendor")
    frame["hr_avg"] = [60.0, 80.0]
    frame["n_valid_minutes"] = pd.array([10, 30], dtype="Int64")
    out = _aggregate(
        frame, target_epoch_length_s=3600, weights="equal"
    )
    assert out["hr_avg"].iloc[0] == pytest.approx(70.0)


@pytest.mark.parametrize("weights", ["auto", "n_valid_minutes"])
def test_an_hour_whose_coverage_is_all_zero_has_a_null_mean_wherever_coverage_weights(weights):
    # "auto" weights by coverage on a table that populates it, so the default
    # disclaims the values the source reported no valid minute for, as the
    # explicit choice does; equal weights still average them.
    frame = _epochs(2, epoch_length_s=1800, source="aou_fitbit_vendor")
    frame["hr_avg"] = [60.0, 80.0]
    frame["n_valid_minutes"] = pd.array([0, 0], dtype="Int64")
    out = _aggregate(frame, target_epoch_length_s=3600, weights=weights)
    assert out["hr_avg"].isna().all()
    assert out["n_valid_minutes"].iloc[0] == 0
    equal = _aggregate(frame, target_epoch_length_s=3600, weights="equal")
    assert equal["hr_avg"].iloc[0] == pytest.approx(70.0)


def test_weighting_by_coverage_is_refused_when_there_is_none():
    with pytest.raises(ValueError, match="n_valid_minutes is empty"):
        _aggregate(
            _epochs(120), target_epoch_length_s=3600, weights="n_valid_minutes"
        )


def test_a_partly_populated_coverage_column_is_refused():
    frame = _epochs(120, source="aou_fitbit_vendor")
    frame["n_valid_minutes"] = pd.array([1] * 60 + [None] * 60, dtype="Int64")
    with pytest.raises(ValueError, match="populated on 60 of 120 rows"):
        _aggregate(frame, target_epoch_length_s=3600)


# --- unknown wear stays unknown -------------------------------------------------


def _minutes_with_unknown_wear():
    """Three hours of minute epochs as a raw-sensor table has them (no ``n_valid_minutes``): the first hour
    worn, the second's first half of unknown wear and its second half worn, the third of unknown wear
    throughout. ``enmo`` differs from minute to minute."""
    frame = _epochs(180, temp_avg=30.0)
    frame["enmo"] = np.arange(180, dtype=float) / 1000.0
    frame["wear_flag"] = pd.array([True] * 60 + [None] * 30 + [True] * 30 + [None] * 60, dtype="boolean")
    return frame


def test_an_epoch_whose_every_source_epoch_has_unknown_wear_keeps_unknown_wear():
    """Missing is not zero: an hour whose every minute has ``<NA>`` wear is undetermined, not "0 minutes, not
    worn". Its worn-only means are missing (no minute was worn), its other means are as before."""
    out = _aggregate(_minutes_with_unknown_wear(), target_epoch_length_s=3600,
                     worn_only_means=("enmo",), min_valid_fraction=0.5)
    schema.assert_canonical_epochs(out)
    last = out.iloc[2]
    assert pd.isna(last["wear_flag"]) and pd.isna(last["n_valid_minutes"])
    assert np.isnan(last["enmo"])
    assert last["temp_avg"] == pytest.approx(30.0)
    assert out["wear_flag"].tolist()[:2] == [True, True]


def test_where_some_source_wear_is_known_the_minutes_worn_decide_as_before():
    """Source epochs of unknown wear add no worn minutes, and the threshold decides: the second hour has 30
    known worn minutes, worn at half the hour and not at two thirds, and is never ``<NA>``."""
    frame = _minutes_with_unknown_wear()
    half = _aggregate(frame, target_epoch_length_s=3600, min_valid_fraction=0.5)
    assert half["n_valid_minutes"].tolist()[:2] == [60, 30] and half["wear_flag"].tolist()[:2] == [True, True]
    strict = _aggregate(frame, target_epoch_length_s=3600, min_valid_fraction=2 / 3)
    assert strict["wear_flag"].tolist()[:2] == [True, False]
    one_known = _epochs(60)
    one_known["wear_flag"] = pd.array([False] + [None] * 59, dtype="boolean")
    out = _aggregate(one_known, target_epoch_length_s=3600)
    assert out["n_valid_minutes"].tolist() == [0] and out["wear_flag"].tolist() == [False]


def test_a_table_with_measured_coverage_aggregates_as_before():
    """Where the input fills ``n_valid_minutes``, nothing changes, an undetermined ``wear_flag`` beside a measured
    coverage included: these are the values the rule gave before unknown wear was kept unknown."""
    frame = _epochs(8, epoch_length_s=900, source="aou_fitbit_vendor", steps=100.0, temp_avg=20.0)
    frame["n_valid_minutes"] = pd.array([15, 15, 0, 5, 15, 10, 15, 15], dtype="Int64")
    frame["hr_avg"] = [60.0, 70.0, np.nan, 90.0, 60.0, 80.0, 70.0, 50.0]
    frame["wear_flag"] = pd.array([True, True, False, None, True, None, True, True], dtype="boolean")
    out = _aggregate(frame, target_epoch_length_s=3600, worn_only_means=("hr_avg",))
    assert out["n_valid_minutes"].tolist() == [35, 55]
    assert out["wear_flag"].tolist() == [True, True]
    assert out["hr_avg"].tolist() == pytest.approx([65.0, 60.0])
    assert out["temp_avg"].tolist() == pytest.approx([20.0, 20.0])
    assert out["steps"].tolist() == [400.0, 400.0]


def test_a_table_this_function_wrote_can_be_aggregated_again():
    """Minutes to 15 minutes to hours across stretches of unknown wear. The 15-minute table holds ``<NA>``
    coverage and wear on its unknown quarters and whole minutes elsewhere; a second aggregation reads those
    rows as coverage unknown rather than refusing a partly filled column, and gives the hours that
    aggregating the minutes at once gives."""
    minutes = _minutes_with_unknown_wear()
    settings = dict(worn_only_means=("enmo",), min_valid_fraction=0.5)
    quarters = _aggregate(minutes, target_epoch_length_s=900, **settings)
    unknown = [False] * 4 + [True] * 2 + [False] * 2 + [True] * 4
    assert quarters["n_valid_minutes"].isna().tolist() == unknown
    assert quarters["wear_flag"].isna().tolist() == unknown
    twice = _aggregate(quarters, target_epoch_length_s=3600, **settings)
    once = _aggregate(minutes, target_epoch_length_s=3600, **settings)
    for column in ("timestamp", "n_valid_minutes", "wear_flag", "enmo"):
        pd.testing.assert_series_equal(twice[column], once[column])
    assert twice["n_valid_minutes"].tolist()[:2] == [60, 30] and pd.isna(twice["wear_flag"].iloc[2])


def test_a_missing_coverage_beside_a_known_wear_is_still_refused():
    """Only a row missing both is read as coverage unknown; a missing coverage on a row whose wear is set is
    still a partly filled column."""
    frame = _epochs(120, source="aou_fitbit_vendor")
    frame["n_valid_minutes"] = pd.array([1] * 60 + [None] * 60, dtype="Int64")
    frame.loc[frame.index[90:], "wear_flag"] = pd.NA
    with pytest.raises(ValueError, match="populated on 60 of 120 rows, and missing on 30 whose wear_flag is set"):
        _aggregate(frame, target_epoch_length_s=3600)


def test_rejects_an_unknown_weighting():
    with pytest.raises(ValueError, match="weights must be one of"):
        _aggregate(
            _epochs(), target_epoch_length_s=3600, weights="inverse-variance"
        )


def test_sleep_stage_is_dropped_rather_than_reduced_to_a_modal_hour():
    out = _aggregate(_epochs(120), target_epoch_length_s=3600)
    assert out["sleep_stage"].isna().all()


# --- aggregate_epochs: n_valid_minutes and the wear flag it feeds -----------


def test_downsampling_writes_the_coverage_it_measured():
    out = _aggregate(_epochs(120), target_epoch_length_s=3600)
    assert out["n_valid_minutes"].tolist() == [60, 60]


def test_coverage_on_the_raw_path_is_derived_from_wear_not_from_row_count():
    # Non-wear and gap-filled samples are exactly what is invalid there, and
    # both are already wear_flag=False.
    frame = _epochs(60)
    frame.loc[frame.index[:45], "wear_flag"] = False
    out = _aggregate(frame, target_epoch_length_s=3600)
    assert out["n_valid_minutes"].tolist() == [15]


def test_measured_coverage_is_summed_rather_than_re_derived():
    frame = _epochs(2, epoch_length_s=1800, source="aou_fitbit_vendor")
    frame["n_valid_minutes"] = pd.array([12, 25], dtype="Int64")
    out = _aggregate(frame, target_epoch_length_s=3600)
    assert out["n_valid_minutes"].tolist() == [37]


def test_the_target_wear_flag_comes_from_the_coverage_threshold():
    # A half-worn hour says so on the row rather than inheriting the finer
    # grid's all-or-nothing flag.
    frame = _epochs(60)
    frame.loc[frame.index[:40], "wear_flag"] = False
    out = _aggregate(frame, target_epoch_length_s=3600)
    assert out["n_valid_minutes"].tolist() == [20]
    assert out["wear_flag"].tolist() == [True]
    stricter = _aggregate(
        frame, target_epoch_length_s=3600, min_valid_fraction=0.5
    )
    assert stricter["wear_flag"].tolist() == [False]


def test_a_partial_target_epoch_is_kept_and_its_shortfall_recorded():
    # Not dropped, not padded: n_valid_minutes carries the fact.
    frame = _epochs(90)  # 1 full hour + 30 minutes
    out = _aggregate(frame, target_epoch_length_s=3600)
    assert out["n_valid_minutes"].tolist() == [60, 30]


def test_a_target_epoch_with_no_source_epochs_produces_no_row():
    frame = _epochs(180)
    gap = (frame["timestamp"] >= "2026-01-01 01:00") & (
        frame["timestamp"] < "2026-01-01 02:00"
    )
    out = _aggregate(frame[~gap], target_epoch_length_s=3600)
    assert out["timestamp"].dt.hour.tolist() == [0, 2]


def test_target_epochs_are_clock_aligned_by_flooring():
    frame = _epochs(60, start="2026-01-01 00:40")
    out = _aggregate(frame, target_epoch_length_s=1800)
    assert out["timestamp"].tolist() == [
        pd.Timestamp("2026-01-01 00:30"),
        pd.Timestamp("2026-01-01 01:00"),
        pd.Timestamp("2026-01-01 01:30"),
    ]


# --- the per-function allow-lists -------------------------------------------


@pytest.mark.parametrize("epoch_length_s", schema.ALLOWED_RAW_ACC_EPOCH_LENGTHS_S)
def test_epoch_raw_signal_accepts_every_raw_accelerometer_resolution(epoch_length_s):
    n = 3600
    time = pd.date_range("2026-01-01", periods=n, freq="s")
    accel = np.tile(np.array([0.0, 0.0, 1.0]), (n, 1))
    out = epoching.epoch_raw_signal(
        time,
        accel,
        np.ones(n, dtype=bool),
        participant_id=1,
        source="icl_raw",
        epoch_length_s=epoch_length_s,
    )
    assert len(out) == n // epoch_length_s
    schema.assert_canonical_epochs(out)


def test_epoch_raw_signal_still_refuses_an_aggregation_only_resolution():
    # Hourly epoching of a raw signal destroys the sub-minute structure
    # ENMO/MAD exist to summarise -- it is aggregate_epochs()'s job instead.
    n = 60
    time = pd.date_range("2026-01-01", periods=n, freq="s")
    accel = np.tile(np.array([0.0, 0.0, 1.0]), (n, 1))
    with pytest.raises(ValueError, match="aggregate_epochs"):
        epoching.epoch_raw_signal(
            time,
            accel,
            np.ones(n, dtype=bool),
            participant_id=1,
            source="icl_raw",
            epoch_length_s=3600,
        )


def test_the_three_allow_lists_stand_in_the_documented_relation():
    raw = set(schema.ALLOWED_RAW_ACC_EPOCH_LENGTHS_S)
    aggregated = set(schema.ALLOWED_EPOCH_LENGTHS_S)
    assert raw & aggregated == {60}
    assert set(schema.ALLOWED_CANONICAL_EPOCH_LENGTHS_S) == raw | aggregated


# --- against real pipeline output -------------------------------------------


def _one_real_subject(icl_store):
    from riseup.preprocessing.io import canonical

    store = canonical.read_canonical_tables(
        icl_store, tables=["epochs"], epoch_length_s=60
    )["epochs"]
    return store[store["participant_id"] == store["participant_id"].iloc[0]].reset_index(drop=True)


def test_aggregates_real_icl_epochs_to_hourly(icl_store):
    minute = _one_real_subject(icl_store)

    hourly = _aggregate(minute, target_epoch_length_s=3600)
    schema.assert_canonical_epochs(hourly)

    # Real wear is partial, so coverage must be a genuine measurement.
    assert 0 < hourly["n_valid_minutes"].max() <= 60
    assert 0.0 < hourly["wear_flag"].mean() < 1.0
    # ENMO is a mean of means over the same samples: the coarse mean must sit
    # inside the fine range and reconstruct the recording-wide mean closely.
    assert hourly["enmo"].min() >= minute["enmo"].min()
    assert hourly["enmo"].max() <= minute["enmo"].max()


def test_hourly_icl_epochs_round_trip_through_the_canonical_store(icl_store, tmp_path):
    import json

    from riseup.preprocessing.io import canonical

    minute = _one_real_subject(icl_store)
    hourly = _aggregate(minute, target_epoch_length_s=3600)

    (tmp_path / "dataset_description.json").write_text(
        json.dumps({"TabularFileFormat": "parquet"}), encoding="utf-8", newline="\n"
    )
    canonical.write_canonical_tables({"epochs": hourly}, tmp_path)
    back = canonical.read_canonical_tables(tmp_path, tables=["epochs"])["epochs"]
    pd.testing.assert_frame_equal(back, hourly)


# --- session_id through the aggregation --------------------------------------


def test_session_id_survives_aggregation_when_the_rows_agree():
    out = _aggregate(_epochs(120), target_epoch_length_s=3600)
    assert set(out["session_id"]) == {"ses-001"}
    assert str(out["session_id"].dtype) == "string"


def test_a_bucket_spanning_two_sessions_reduces_to_na():
    # Not hypothetical: a session can start around midday, so a coarse bucket can
    # genuinely contain the tail of one deployment and the head of the next.
    # Naming one of them would state something untrue about the reduced row.
    #
    # 120 minute-epochs = two whole hours; the changeover at minute 30 falls
    # INSIDE the first hour, so that bucket has no single session while the
    # second one does.
    epochs = _epochs(120)
    epochs.loc[epochs.index[30:], "session_id"] = "ses-002"
    out = _aggregate(epochs, target_epoch_length_s=3600)
    assert out["session_id"].isna().iloc[0]
    assert out["session_id"].iloc[1] == "ses-002"


def test_buckets_aligned_with_the_changeover_each_keep_their_own():
    # The contrast case: when the deployments do not overlap a bucket, nothing
    # is lost -- the reduction is only lossy where the data genuinely is.
    epochs = _epochs(120)
    epochs.loc[epochs.index[60:], "session_id"] = "ses-002"
    out = _aggregate(epochs, target_epoch_length_s=3600)
    assert list(out["session_id"]) == ["ses-001", "ses-002"]


def test_an_all_null_session_id_aggregates_to_null_not_to_a_dropped_column():
    epochs = _epochs(120, session_id=pd.NA)
    out = _aggregate(epochs, target_epoch_length_s=3600)
    assert "session_id" in out.columns
    assert out["session_id"].isna().all()
