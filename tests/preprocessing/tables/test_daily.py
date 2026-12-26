"""Unit tests for the canonical daily table.

Pure fixtures throughout except the last test, which checks the table against
real Axivity pipeline output on the ICL root.
"""

import decimal
import warnings

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing import schema
from riseup.preprocessing.tables import daily as daily_table
from riseup.preprocessing.windowing import classical
from tests._requires import needs_aou


def _epochs(
    n_days=3,
    *,
    epoch_length_s=60,
    wear=True,
    start="2026-01-01",
    steps=None,
    participant_id="sub-001",
    session_id="ses-001",
):
    """A clean single-subject epoch table spanning whole calendar days."""
    per_day = 86400 // epoch_length_s
    n = n_days * per_day
    frame = pd.DataFrame(
        {
            "participant_id": participant_id,
            "session_id": session_id,
            "timestamp": pd.date_range(start, periods=n, freq=f"{epoch_length_s}s"),
            "epoch_length_s": epoch_length_s,
            "enmo": 0.01,
            "mad": 0.02,
            "steps": np.nan if steps is None else steps,
            "hr_avg": np.nan,
            "temp_avg": np.nan,
            "eda_scl_mean": np.nan,
            "eda_valid_fraction": np.nan,
            "eda_scr_count": np.nan,
            "eda_scr_amplitude_sum": np.nan,
            "bvp_quality_mean": np.nan,
            "n_valid_minutes": pd.NA,
            "wear_flag": wear,
            "sleep_stage": "wake",
            "source": "icl_raw",
        }
    ).astype(schema.EPOCH_DTYPES)
    return frame


# --- the canonical contract -------------------------------------------------


def test_build_daily_table_passes_the_conformance_gate():
    table = daily_table.build_daily_table(_epochs(3))
    schema.assert_canonical_daily(table)
    assert list(table.columns) == schema.DAILY_COLUMNS


def test_one_row_per_complete_calendar_day():
    table = daily_table.build_daily_table(_epochs(5))
    assert len(table) == 5
    assert table["date"].tolist() == list(pd.date_range("2026-01-01", periods=5, freq="D"))


def test_empty_input_gives_an_empty_but_typed_table():
    empty = daily_table.build_daily_table(_epochs(1).iloc[0:0])
    assert empty.empty
    assert list(empty.columns) == schema.DAILY_COLUMNS
    schema.assert_canonical_daily(empty)


def test_a_recording_shorter_than_one_complete_day_gives_no_rows():
    # A partial day is excluded entirely rather than reported as a short day:
    # its denominator is wrong, so averaging over it understates activity
    # rather than reporting it as missing.
    partial = _epochs(2).iloc[100:200]
    assert daily_table.build_daily_table(partial).empty


def test_rejects_a_multi_subject_table():
    a, b = _epochs(2), _epochs(2)
    b["participant_id"] = pd.array(["sub-002"] * len(b), dtype="string")
    with pytest.raises(ValueError, match="single participant_id"):
        daily_table.build_daily_table(pd.concat([a, b]))


def _with_undetermined_hours(n_days=4):
    """Epochs whose wear is undetermined ten hours a day, with ``enmo`` on every epoch and ``steps`` on none.

    What a rule reading the signal would resolve differently for the two columns (``wear | signal > 0``), so a
    test that the signal cannot change ``daily`` is not passed vacuously by a table worn throughout.
    """
    epochs = _epochs(n_days)
    epochs.loc[epochs["timestamp"].dt.hour.isin(range(9, 19)), "wear_flag"] = pd.NA
    assert epochs["enmo"].notna().all() and epochs["steps"].isna().all()
    return epochs


@pytest.mark.parametrize("function", [daily_table.build_daily_table, daily_table.compute_daily_validity])
@pytest.mark.parametrize("column", ["enmo", "steps", "source", "timestamp", "absent"])
def test_signal_column_is_deprecated_and_changes_nothing(function, column):
    """Given, it warns and is ignored: the same table for a column of numbers, of text, of times or none.

    The wear rule is pinned to ``flag``, so wear is read from ``wear_flag`` alone and no column of the result
    depends on a signal; it used to be required, looked up and averaged (a column of text raised).
    """
    epochs = _with_undetermined_hours()
    without = function(epochs)
    with pytest.warns(FutureWarning, match=rf"{function.__name__}: signal_column is deprecated and has no effect"):
        given = function(epochs, signal_column=column)
    pd.testing.assert_frame_equal(given, without)
    assert len(without) > 0


def test_the_warning_points_at_the_caller():
    with pytest.warns(FutureWarning) as record:
        daily_table.build_daily_table(_epochs(2), signal_column="enmo")
    assert [w.filename for w in record] == [__file__]


@pytest.mark.parametrize("function", [daily_table.build_daily_table, daily_table.compute_daily_validity])
def test_without_signal_column_nothing_is_deprecated(function):
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        function(_with_undetermined_hours())
    assert not [w for w in record if "signal_column" in str(w.message)]


def test_the_hourly_summary_without_a_signal_leaves_only_its_two_means_empty():
    """The daily table asks for no signal; the sweep, which reads one, gets what it always got."""
    epochs = _with_undetermined_hours(2)
    dates = daily_table.recorded_complete_days(epochs, 60)
    given = daily_table.hourly_summary(epochs, dates, "enmo", 0.5, wear_rule="flag")
    without = daily_table.hourly_summary(epochs, dates, None, 0.5, wear_rule="flag")
    means = ["signal_mean", "masked_signal_mean"]
    pd.testing.assert_frame_equal(without.drop(columns=means), given.drop(columns=means))
    assert without[means].isna().all().all() and given["signal_mean"].notna().any()
    with pytest.raises(ValueError, match="'flag_or_signal' reads the signal as wear evidence"):
        daily_table.hourly_summary(epochs, dates, None, 0.5, wear_rule="flag_or_signal")


# --- the input, checked before the work -----------------------------------


@pytest.mark.parametrize("function", [daily_table.build_daily_table, daily_table.compute_daily_validity])
def test_a_timestamp_given_twice_is_refused(function):
    """Each copy of a row would be counted: a day doubled reads 2,880 minutes of wear."""
    epochs = _epochs(2)
    doubled = pd.concat([epochs, epochs.iloc[[100, 200]]]).sort_values("timestamp", kind="stable")
    first = epochs["timestamp"].iloc[100]
    with pytest.raises(ValueError, match=rf"repeats a time: 2 row\(s\) .*, the first {first}\."):
        function(doubled)


@pytest.mark.parametrize("function", [daily_table.build_daily_table, daily_table.compute_daily_validity])
def test_times_with_a_time_zone_are_refused(function):
    epochs = _epochs(2)
    epochs["timestamp"] = epochs["timestamp"].dt.tz_localize("Europe/London")
    with pytest.raises(ValueError, match=r"time zone") as refused:
        function(epochs)
    assert "'timestamp'" in str(refused.value) and "Europe/London" in str(refused.value)


def test_session_id_stays_optional():
    epochs = _epochs(2).drop(columns=["session_id"])
    assert daily_table.build_daily_table(epochs)["session_id"].isna().all()


@pytest.mark.parametrize("function", [daily_table.build_daily_table, daily_table.compute_daily_validity])
@pytest.mark.parametrize("fraction", [-0.1, 1.5, float("nan")])
def test_an_hour_share_outside_0_to_1_is_refused_before_anything_else(function, fraction):
    """Above 1 no hour could be valid; below 0 an hour with no data would be. Refused on an empty table too."""
    for epochs in (_epochs(2), _epochs(1).iloc[0:0]):
        with pytest.raises(ValueError, match="min_wear_fraction_per_hour must be a share from 0 to 1"):
            function(epochs, min_wear_fraction_per_hour=fraction)


_NOT_A_SHARE = [(None, "NoneType"), (pd.NA, "NAType"), ("0.5", "str"), ("half", "str"), (True, "bool"),
                (False, "bool"), (np.True_, "bool")]


@pytest.mark.parametrize("function", [daily_table.build_daily_table, daily_table.compute_daily_validity])
@pytest.mark.parametrize("fraction, type_name", _NOT_A_SHARE)
def test_an_hour_share_that_is_not_a_number_or_is_a_flag_is_refused_in_words(function, fraction, type_name):
    """None and pd.NA met Python's own float() error, text a bare comparison error or none, and True or False were
    read as a share of 1 or 0; each is refused by the one share check, naming the setting and the value, before
    anything else."""
    for epochs in (_epochs(2), _epochs(1).iloc[0:0]):
        with pytest.raises(TypeError, match=rf"min_wear_fraction_per_hour must be a share, got .* "
                                            rf"\({type_name}\): give a number from 0 to 1"):
            function(epochs, min_wear_fraction_per_hour=fraction)


@pytest.mark.parametrize("function", [daily_table.build_daily_table, daily_table.compute_daily_validity])
@pytest.mark.parametrize("fraction", [np.float32(0.5), np.float64(0.5), np.array(0.5), decimal.Decimal("0.5")])
def test_an_hour_share_that_reads_as_a_number_passes_as_before(function, fraction):
    """The refusal of a value that is not a number, or is a flag, moves no value that was accepted."""
    expected = function(_epochs(2), min_wear_fraction_per_hour=float(fraction))
    table = function(_epochs(2), min_wear_fraction_per_hour=fraction)
    pd.testing.assert_frame_equal(table, expected)


@pytest.mark.parametrize("fraction", [0, 1])
def test_the_hour_share_may_be_0_or_1(fraction):
    table = daily_table.build_daily_table(_epochs(2), min_wear_fraction_per_hour=fraction)
    assert (table["n_valid_hours"] == 24).all()


# --- derived columns --------------------------------------------------------


def test_wear_minutes_counts_worn_epochs():
    table = daily_table.build_daily_table(_epochs(2))
    assert (table["wear_minutes"] == 1440.0).all()


def test_wear_minutes_is_worn_epochs_times_the_epoch_length():
    # Worn epochs times the epoch length: at hourly resolution a
    # fully-worn day is 1440 minutes, each worn hour counting 60.
    hourly = daily_table.build_daily_table(_epochs(2, epoch_length_s=3600))
    assert (hourly["wear_minutes"] == 1440.0).all()


def test_unworn_days_report_zero_wear_minutes():
    table = daily_table.build_daily_table(_epochs(2, wear=False))
    assert (table["wear_minutes"] == 0.0).all()
    assert not table["is_valid_day"].any()


def test_steps_are_summed_when_present():
    table = daily_table.build_daily_table(_epochs(2, steps=1.0))
    assert (table["steps_total"] == 1440.0).all()


def test_absent_steps_stay_null_rather_than_zero():
    # A day with no reported steps is unknown, not a day of zero walking.
    table = daily_table.build_daily_table(_epochs(2))
    assert table["steps_total"].isna().all()


def test_resting_hr_is_always_null_from_an_epoch_table():
    # No epoch-level source on any path -- a vendor daily summary supplies it.
    table = daily_table.build_daily_table(_epochs(2))
    assert table["resting_hr"].isna().all()


# --- validity and its provenance --------------------------------------------


def test_thresholds_are_recorded_on_every_row():
    # Recorded per row so a validity decision is auditable standalone and
    # re-deriving it at another threshold is a filter, not a re-run.
    table = daily_table.build_daily_table(
        _epochs(3),
        min_wear_fraction_per_hour=0.75,
        min_valid_hours_per_day=20,
    )
    assert (table["min_wear_fraction_per_hour"] == 0.75).all()
    assert (table["min_valid_hours_per_day"] == 20).all()


def test_a_fully_worn_day_is_valid_with_24_valid_hours():
    table = daily_table.build_daily_table(_epochs(2))
    assert (table["n_valid_hours"] == 24).all()
    assert table["is_valid_day"].all()


def test_a_fully_worn_day_is_valid_at_the_largest_minimum_of_24_hours():
    table = daily_table.build_daily_table(
        _epochs(2), min_valid_hours_per_day=24
    )
    assert table["is_valid_day"].all() and (table["min_valid_hours_per_day"] == 24).all()


@pytest.mark.parametrize("hours, says", [
    (25, "must be at most 24 hours, got 25: a day has 24, so no day could be valid"),
    (float("inf"), "must be at most 24 hours, got inf"),
    (0.5, "must be a whole number of hours, got 0.5"),
    (16.5, "must be a whole number of hours, got 16.5: the daily table records it as one on every row"),
])
def test_a_minimum_above_24_hours_or_with_a_fraction_is_refused_before_any_work(hours, says):
    """Above 24 no day could be valid; a fraction would be applied as given and recorded without it on every
    row, so a row's verdict could not be derived again. Refused first by every function taking the minimum,
    naming the setting and the value, as 0 is."""
    for epochs in (_epochs(1).iloc[:0], _with_a_day_missing()):
        with pytest.raises(ValueError, match=f"min_valid_hours_per_day {says}"):
            daily_table.build_daily_table(epochs, min_valid_hours_per_day=hours)
        with pytest.raises(ValueError, match=f"min_valid_hours_per_day {says}"):
            daily_table.compute_daily_validity(epochs, min_valid_hours_per_day=hours)
    with pytest.raises(ValueError, match=f"min_valid_hours_per_day {says}"):
        daily_table.daily_validity(_hourly_one_day().iloc[:0], hours, epoch_length_s=60)


@pytest.mark.parametrize("hours, type_name", [
    (True, "bool"), (np.bool_(True), "bool"), ("16", "str"), (pd.NA, "NAType"), (None, "NoneType"),
    (decimal.Decimal(16), "Decimal"), (complex(16), "complex"),
])
def test_a_minimum_that_is_not_a_real_number_is_refused_in_words(hours, type_name):
    """Python counts True as 1 hour, and a string or pd.NA met a bare comparison error; each is refused as the other
    settings are, naming the setting and the value."""
    with pytest.raises(TypeError, match=rf"min_valid_hours_per_day must be a number of hours, got .* \({type_name}\): "
                                        "give a whole number from 1 to 24"):
        daily_table.check_min_valid_hours_per_day(hours)


@pytest.mark.parametrize("hours, says", [
    (np.float64(16.5), "must be a whole number of hours, got 16.5:"),
    (np.int64(25), "must be at most 24 hours, got 25:"),
    (np.float32(0), "must be above 0 hours, got 0.0:"),
])
def test_a_numpy_number_is_printed_as_it_reads(hours, says):
    with pytest.raises(ValueError, match=f"min_valid_hours_per_day {says}"):
        daily_table.check_min_valid_hours_per_day(hours)


@pytest.mark.parametrize("hours", [16, 16.0, np.int64(16), np.float64(16.0), 1, 24])
def test_a_whole_number_of_hours_is_accepted_in_every_numeric_type(hours):
    daily_table.check_min_valid_hours_per_day(hours)


def test_a_whole_number_given_as_a_float_is_accepted_and_recorded_as_it():
    as_int = daily_table.build_daily_table(_with_a_day_missing(), min_valid_hours_per_day=16)
    as_float = daily_table.build_daily_table(_with_a_day_missing(),
                                             min_valid_hours_per_day=16.0)
    pd.testing.assert_frame_equal(as_int, as_float)


def _with_a_day_missing(n_days=3):
    """``_epochs(n_days)`` with the whole of 2 January left out: a day with no epochs between two stretches."""
    frame = _epochs(n_days)
    day2 = pd.Timestamp("2026-01-02")
    return frame[(frame["timestamp"] < day2) | (frame["timestamp"] >= day2 + pd.Timedelta(days=1))]


_REFUSED = r"min_valid_hours_per_day must be above 0 hours, got"


def _hourly_one_day():
    """``hourly_summary`` of one fully worn day: what ``daily_validity`` reads."""
    return daily_table.hourly_summary(_epochs(1), pd.DatetimeIndex(["2026-01-01"]), "enmo", 0.5, wear_rule="flag")


@pytest.mark.parametrize("hours", [0, -1, -0.5, float("nan")])
def test_a_minimum_of_zero_hours_or_below_is_refused_before_any_work(hours):
    """At 0 hours the day with no epochs between two stretches of recording would count as valid
    (0 >= 0), so every function taking the minimum refuses it first, naming the setting and the
    value: even on an empty epoch table, which would otherwise return an empty table."""
    for epochs in (_epochs(1).iloc[:0], _with_a_day_missing()):
        with pytest.raises(ValueError, match=_REFUSED):
            daily_table.build_daily_table(epochs, min_valid_hours_per_day=hours)
        with pytest.raises(ValueError, match=_REFUSED):
            daily_table.compute_daily_validity(epochs, min_valid_hours_per_day=hours)
    hourly = _hourly_one_day()
    for frame in (hourly, hourly.iloc[:0]):
        with pytest.raises(ValueError, match=_REFUSED):
            daily_table.daily_validity(frame, hours, epoch_length_s=60)


def test_at_the_smallest_minimum_a_day_with_no_epochs_is_not_valid():
    """The gap day keeps its row, with no wear, and is not valid at 1 hour, the smallest minimum allowed."""
    for hours in (1, 1.0):
        table = daily_table.build_daily_table(
            _with_a_day_missing(), min_valid_hours_per_day=hours
        ).set_index("date")
        assert len(table) == 3
        gap = table.loc[pd.Timestamp("2026-01-02")]
        assert gap["wear_minutes"] == 0.0 and not gap["is_valid_day"]
        assert table["is_valid_day"].sum() == 2


def test_a_day_absent_from_the_epochs_still_gets_an_invalid_row():
    # A gap must be visible as an invalid day, not silently missing.
    frame = _epochs(3)
    day2 = pd.Timestamp("2026-01-02")
    frame = frame[
        (frame["timestamp"] < day2) | (frame["timestamp"] >= day2 + pd.Timedelta(days=1))
    ]
    table = daily_table.build_daily_table(frame)
    assert len(table) == 3
    row = table.loc[table["date"] == day2].iloc[0]
    assert row["n_valid_hours"] == 0
    assert not row["is_valid_day"]
    assert row["wear_minutes"] == 0.0


# --- a day is valid on its wear time -----------------------------------------


def _worn_minutes_per_hour(epochs, minutes):
    """``epochs`` (60 s) with only the first ``minutes`` of every hour worn."""
    epochs = epochs.copy()
    epochs["wear_flag"] = pd.array(epochs["timestamp"].dt.minute < minutes, dtype="boolean")
    return epochs


def test_a_60s_day_worn_half_of_every_hour_is_not_valid():
    """Every hour is a valid hour (30 of 60 minutes worn), but the day holds
    12 h of wear time, under 16 h. GGIR's ``nvalidhours`` rejects it, and so
    does this table now; counting half-worn clock hours accepted it."""
    epochs = _worn_minutes_per_hour(_epochs(2), 30)
    table = daily_table.build_daily_table(epochs)
    assert (table["n_valid_hours"] == 24).all()
    assert (table["wear_minutes"] == 720.0).all()
    assert not table["is_valid_day"].any()
    reduced = daily_table.compute_daily_validity(epochs)
    assert not reduced["is_valid_day"].any() and (reduced["n_valid_hours"] == 24).all()


def test_a_60s_day_is_valid_at_exactly_sixteen_hours_of_wear_time():
    # 40 worn minutes in each of 24 hours is 960 minutes, exactly 16 h: valid.
    # One worn minute fewer is under the threshold, though all 24 hours stay
    # valid hours.
    epochs = _worn_minutes_per_hour(_epochs(2), 40)
    first_worn = epochs.index[epochs["wear_flag"].fillna(False).to_numpy(dtype=bool)][0]
    epochs.loc[first_worn, "wear_flag"] = False
    table = daily_table.build_daily_table(epochs).set_index("date")
    day1, day2 = pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-02")
    assert table.loc[day1, "wear_minutes"] == 959.0 and table.loc[day2, "wear_minutes"] == 960.0
    assert (table["n_valid_hours"] == 24).all()
    assert not table.loc[day1, "is_valid_day"]
    assert table.loc[day2, "is_valid_day"]


def test_at_3600s_wear_time_and_valid_hours_give_the_same_days():
    """Wear time and valid hours agree: at 3600 s an hour is one epoch, so the
    worn epochs times the epoch length are the valid hours, and every day keeps
    its verdict. This is why All of Us, built at 3600 s, does not move."""
    rng = np.random.default_rng(7)
    epochs = _epochs(40, epoch_length_s=3600)
    states = rng.choice(np.array([True, False, None], dtype=object), size=len(epochs), p=[0.6, 0.3, 0.1])
    epochs["wear_flag"] = pd.array(states, dtype="boolean")
    for hours in (12, 14, 16, 18):
        table = daily_table.build_daily_table(
            epochs, min_valid_hours_per_day=hours
        )
        assert table["is_valid_day"].tolist() == (table["n_valid_hours"] >= hours).tolist()
        assert 0 < table["is_valid_day"].sum() < len(table)  # not vacuous


def test_is_valid_day_is_wear_minutes_against_the_threshold():
    """Auditable from the row alone: under the pinned ``flag`` rule the verdict is
    ``wear_minutes >= 60 * min_valid_hours_per_day``, undetermined epochs
    counting as not worn."""
    rng = np.random.default_rng(11)
    epochs = _epochs(6)
    states = rng.choice(np.array([True, False, None], dtype=object), size=len(epochs), p=[0.7, 0.2, 0.1])
    epochs["wear_flag"] = pd.array(states, dtype="boolean")
    for hours in (14, 16, 17):
        table = daily_table.build_daily_table(epochs, min_valid_hours_per_day=hours)
        assert table["is_valid_day"].tolist() == (table["wear_minutes"] >= 60 * hours).tolist()


def test_the_hourly_summary_counts_each_hours_worn_epochs():
    epochs = _worn_minutes_per_hour(_epochs(1), 25)
    epochs.loc[epochs["timestamp"].dt.hour == 3, "wear_flag"] = pd.NA
    hourly = daily_table.hourly_summary(
        epochs, pd.DatetimeIndex([pd.Timestamp("2026-01-01")]), "enmo", 0.5, wear_rule="flag"
    ).set_index("hour")
    assert hourly.loc[0, "n_worn_epochs"] == 25 and hourly.loc[0, "n_epochs"] == 60
    assert hourly.loc[3, "n_worn_epochs"] == 0  # undetermined is never worn


def test_daily_validity_needs_the_epoch_length():
    hourly = daily_table.hourly_summary(
        _epochs(1), pd.DatetimeIndex([pd.Timestamp("2026-01-01")]), "enmo", 0.5, wear_rule="flag"
    )
    with pytest.raises(TypeError):
        daily_table.daily_validity(hourly, 16)
    with pytest.raises(ValueError, match="epoch_length_s"):
        daily_table.daily_validity(hourly, 16, epoch_length_s=0)


def test_the_sweep_counts_wear_time_as_the_table_does():
    # Ten 60 s days, half of every hour worn: 24 valid hours a day, 12 h of wear
    # time, so the sweep finds no valid day either.
    epochs = _worn_minutes_per_hour(_epochs(10), 30)
    table = daily_table.build_daily_table(epochs)
    _features, qc = classical.sweep_windows(
        epochs, length=7, step_size=7, signal_column="enmo", max_gap_days=0,
        descriptive_gate="worn", hourly_wear_rule="flag", max_signal_value=None,
        cosinor_transform="log_mg_plus_1",
    )
    assert not table["is_valid_day"].any()
    assert (qc["n_valid_days"] == 0).all() and (qc["valid_hours_fraction"] == 1.0).all()


# --- the value-deciding defaults, pinned --------------------------------------


def test_the_validity_defaults_are_the_published_ones():
    # Half the hour worn (the package's own rule) and GGIR's includedaycrit, 16 h.
    assert daily_table.DEFAULT_MIN_WEAR_FRACTION_PER_HOUR == 0.5
    assert daily_table.DEFAULT_MIN_VALID_HOURS_PER_DAY == 16


@pytest.mark.parametrize("runner", ["axivity", "e4", "eplus", "windowing"])
def test_every_runner_defaults_to_the_package_validity_thresholds(runner):
    """A runner restating 0.5 or 16 is a second definition; this catches it drifting."""
    import importlib

    parser = importlib.import_module(f"riseup.run.{runner}").build_parser()
    assert parser.get_default("min_wear_fraction_per_hour") == daily_table.DEFAULT_MIN_WEAR_FRACTION_PER_HOUR
    assert parser.get_default("min_valid_hours_per_day") == daily_table.DEFAULT_MIN_VALID_HOURS_PER_DAY


# --- one definition of "valid day" ------------------------------------------


def test_the_canonical_table_agrees_with_compute_daily_validity():
    # Both must come from the same computation -- two definitions of "valid
    # day" in one package is exactly what moving this here prevents.
    epochs = _epochs(6)
    table = daily_table.build_daily_table(epochs)
    reduced = daily_table.compute_daily_validity(epochs)
    pd.testing.assert_series_equal(
        table["n_valid_hours"].astype("int64").reset_index(drop=True),
        reduced["n_valid_hours"].reset_index(drop=True),
    )
    pd.testing.assert_series_equal(
        table["is_valid_day"].reset_index(drop=True),
        reduced["is_valid_day"].reset_index(drop=True),
    )


def test_the_sweep_still_exposes_the_moved_names():
    # windowing/classical.py re-exports them, so existing callers and tests are
    # untouched by the move.
    assert classical.compute_daily_validity is daily_table.compute_daily_validity
    assert classical.DEFAULT_MIN_WEAR_FRACTION_PER_HOUR == (
        daily_table.DEFAULT_MIN_WEAR_FRACTION_PER_HOUR
    )
    assert classical.DEFAULT_MIN_VALID_HOURS_PER_DAY == (
        daily_table.DEFAULT_MIN_VALID_HOURS_PER_DAY
    )


def test_the_sweep_and_the_table_agree_on_which_days_are_valid():
    epochs = _epochs(10)
    table = daily_table.build_daily_table(epochs)
    _features, qc = classical.sweep_windows(
        epochs, length=7, step_size=1, signal_column="enmo", max_gap_days=0,
        # "flag" is what `build_daily_table` pins, so this is the comparison the
        # test is making: same rule, same answer. Under "flag_or_signal" the two
        # are ALLOWED to diverge -- see
        # test_the_sweep_may_be_more_permissive_than_the_canonical_table.
        descriptive_gate="worn", hourly_wear_rule="flag", max_signal_value=None,
        cosinor_transform="log_mg_plus_1",
    )
    # Every window spans 7 days; with all days valid the sweep must agree.
    assert table["is_valid_day"].all()
    assert (qc["n_valid_days"] == 7).all()


# --- the daily table is round-trippable through the store -------------------


def test_daily_table_round_trips_through_the_canonical_store(tmp_path):
    import json

    from riseup.preprocessing.io import canonical

    (tmp_path / "dataset_description.json").write_text(
        json.dumps({"TabularFileFormat": "parquet"}), encoding="utf-8", newline="\n"
    )
    table = daily_table.build_daily_table(_epochs(4))
    canonical.write_canonical_tables({"daily": table}, tmp_path)
    back = canonical.read_canonical_tables(tmp_path, tables=["daily"])["daily"]
    pd.testing.assert_frame_equal(back, table)


# --- against real pipeline output -------------------------------------------


def test_builds_from_real_icl_epochs(icl_store):
    from riseup.preprocessing.io import canonical

    store = canonical.read_canonical_tables(
        icl_store, tables=["epochs"], epoch_length_s=60
    )["epochs"]
    epochs = store[store["participant_id"] == store["participant_id"].iloc[0]]

    table = daily_table.build_daily_table(epochs)
    schema.assert_canonical_daily(table)
    assert len(table) > 0
    # Real wear is partial, so this must be a genuine measurement rather than
    # a constant -- a table that reported every day fully worn would mean the
    # wear flag never reached it.
    assert 0.0 < table["wear_minutes"].mean() < 1440.0


def _synthetic_aou_sample(n_participants):
    """``epochs`` (3600 s) and ``daily`` of a spread sample of ``data/AoU``'s participants."""
    from pathlib import Path

    from riseup.preprocessing.io import canonical

    root = Path(__file__).resolve().parents[3] / "data" / "AoU"
    if not (root / "wearables" / "daily").exists():
        pytest.skip("needs the synthetic All of Us root, which the public tree leaves out")
    ids = canonical.read_canonical_tables(
        root, tables=["daily"], columns=["participant_id"], progress=False
    )["daily"]["participant_id"].drop_duplicates().sort_values()
    sample = ids.iloc[:: max(1, len(ids) // n_participants)].tolist()
    return canonical.read_canonical_tables(
        root, tables=["epochs", "daily"], epoch_length_s=3600, participant_ids=sample, progress=False
    )


@needs_aou
def test_synthetic_all_of_us_daily_is_unmoved_by_the_wear_time_rule():
    """The frozen proof for the wear-time rule: All of Us is built at
    3600 s, where an hour is one epoch, so counting wear time gives every day
    the verdict counting valid hours gave. Rebuilt in memory from the
    synthetic root's stored ``epochs`` with this code, ``is_valid_day``,
    ``n_valid_hours`` and ``wear_minutes`` equal the stored ``daily`` table.

    A spread sample of 150 participants keeps it to seconds; the whole root
    (1,500 participants, 544,530 days) was compared once by hand, with no
    difference.
    """
    from riseup.preprocessing.datasets.aou import adapt

    stored = _synthetic_aou_sample(150)
    daily = stored["daily"]
    rebuilt = adapt.adapt_daily(
        stored["epochs"],
        min_wear_fraction_per_hour=float(daily["min_wear_fraction_per_hour"].iloc[0]),
        min_valid_hours_per_day=int(daily["min_valid_hours_per_day"].iloc[0]),
    )
    key = ["participant_id", "date"]
    before = daily.set_index(key).sort_index()
    after = rebuilt.set_index(key).sort_index()
    assert before.index.equals(after.index) and len(before) > 0
    for column in ("is_valid_day", "n_valid_hours", "wear_minutes"):
        pd.testing.assert_series_equal(before[column], after[column], check_dtype=False)


def test_synthetic_all_of_us_steps_sweep_keeps_its_valid_days():
    """The frozen proof for the sweep: All of Us's steps sweep counts an hour worn
    under ``hourly_wear_rule="flag_or_signal"`` (a stepping hour is worn), and at
    3600 s that effective wear is still one epoch per hour. So on the synthetic
    root every day keeps the verdict of the clock-hour rule it replaced
    (``n_valid_hours >= min_valid_hours_per_day``, ``n_valid_hours`` being
    unchanged code), on the hourly summary the sweep builds and in each
    window's ``n_valid_days``. Settings as the stored ``E3600_L7_S7_steps``
    store's ``config.json``. The whole root was checked once by hand.
    """
    stored = _synthetic_aou_sample(30)
    epochs = stored["epochs"]
    checked = 0
    for _pid, group in epochs.groupby("participant_id"):
        group = group.sort_values("timestamp").reset_index(drop=True)
        bounded = group.copy()
        bounded.loc[classical.implausible(bounded["steps"], 15000.0), "steps"] = np.nan
        _first, _last, dates = daily_table.complete_day_range(bounded, 3600)
        hourly = daily_table.hourly_summary(bounded, dates, "steps", 0.5, wear_rule="flag_or_signal")
        days = daily_table.daily_validity(hourly, 16, epoch_length_s=3600).set_index("date")
        clock_hour_rule = days["n_valid_hours"] >= 16
        pd.testing.assert_series_equal(days["is_valid_day"], clock_hour_rule, check_names=False)

        _features, qc = classical.sweep_windows(
            group, length=7, step_size=7, signal_column="steps", max_gap_days=1,
            descriptive_gate="observed", hourly_wear_rule="flag_or_signal", max_signal_value=15000.0,
            cosinor_transform="log1p", deployment_regime="continuous",
        )
        for row in qc.itertuples():
            span = clock_hour_rule[(clock_hour_rule.index >= row.window_start) & (clock_hour_rule.index < row.window_end)]
            assert row.n_valid_days == int(span.sum())
        checked += len(qc)
    assert checked > 0


# --- session_id on the daily row ---------------------------------------------


def test_session_id_reaches_the_daily_row():
    daily = daily_table.build_daily_table(_epochs(2))
    assert set(daily["session_id"]) == {"ses-001"}
    assert str(daily["session_id"].dtype) == "string"


def test_a_day_straddling_two_sessions_reduces_to_na():
    epochs = _epochs(2)
    midpoint = len(epochs) // 4  # part-way through day 0
    epochs.loc[epochs.index[midpoint:], "session_id"] = "ses-002"
    daily = daily_table.build_daily_table(epochs)
    assert daily["session_id"].isna().iloc[0]
    assert daily["session_id"].iloc[1] == "ses-002"


def _two_deployments(first_start, second_start, *, n_days=3):
    """Two sessions of one participant, each ``n_days`` long, weeks apart."""
    return pd.concat(
        [
            _epochs(n_days, start=first_start, session_id="ses-001"),
            _epochs(n_days, start=second_start, session_id="ses-002"),
        ],
        ignore_index=True,
    )


def test_a_partial_day_where_a_deployment_ends_or_starts_gets_no_row():
    # ses-001 runs 01-01 12:00 -> 01-04 11:59, ses-002 01-10 12:00 -> 01-13
    # 11:59. 01-04 and 01-10 are as half-recorded as the recording's own first
    # and last days, so they are dropped too -- not only 01-01 and 01-13.
    epochs = _two_deployments("2026-01-01 12:00", "2026-01-10 12:00")
    table = daily_table.build_daily_table(epochs)
    dates = set(table["date"])

    for edge in ("2026-01-01", "2026-01-04", "2026-01-10", "2026-01-13"):
        assert pd.Timestamp(edge) not in dates
    # Complete days of each deployment keep their rows.
    for whole in ("2026-01-02", "2026-01-03", "2026-01-11", "2026-01-12"):
        assert pd.Timestamp(whole) in dates


def test_a_dropped_interior_edge_day_leaks_nothing_into_its_neighbour():
    # 01-04 (ses-001's half day) is dropped from `dates` in the MIDDLE of the
    # range, while the row selection still spans the whole range. Its epochs
    # must not land on 01-03: that day's values are exactly what ses-001 alone
    # would give.
    first = _epochs(3, start="2026-01-01 12:00", session_id="ses-001", steps=5)
    second = _epochs(3, start="2026-01-10 12:00", session_id="ses-002", steps=7)
    both = daily_table.build_daily_table(pd.concat([first, second], ignore_index=True))
    alone = daily_table.build_daily_table(first)
    day = pd.Timestamp("2026-01-03")
    b = both.set_index("date").loc[day]
    a = alone.set_index("date").loc[day]
    for column in ("wear_minutes", "steps_total", "n_valid_hours", "is_valid_day", "session_id"):
        assert b[column] == a[column], column
    assert b["wear_minutes"] == 1440 and b["steps_total"] == 5 * 1440


def test_days_between_deployments_are_still_padded_invalid_rows():
    # Out of scope and unchanged: a day with no epochs at all is a row, invalid.
    epochs = _two_deployments("2026-01-01 12:00", "2026-01-10 12:00")
    table = daily_table.build_daily_table(epochs).set_index("date")
    gap = pd.date_range("2026-01-05", "2026-01-09", freq="D")
    assert gap.isin(table.index).all()
    assert not table.loc[gap, "is_valid_day"].any()
    assert (table.loc[gap, "wear_minutes"] == 0).all()


def test_a_partial_edge_day_that_would_pass_validity_gets_no_row():
    # A deployment starting at 07:00 leaves 17 worn hours on its first day --
    # over the 16-hour threshold, so is_valid_day would read True on a day whose
    # totals are missing 7 hours. Measured against the participant's whole
    # recording it was an interior day and kept; it is an edge.
    epochs = _two_deployments("2026-01-01 00:00", "2026-01-05 07:00", n_days=2)
    assert pd.Timestamp("2026-01-05") in daily_table.complete_day_range(epochs, 60)[2]
    table = daily_table.build_daily_table(epochs)
    assert pd.Timestamp("2026-01-05") not in set(table["date"])
    assert table.set_index("date").loc[pd.Timestamp("2026-01-06"), "is_valid_day"]


def test_session_edge_days_are_only_the_recordings_ends_for_one_session():
    epochs = _epochs(3, start="2026-01-01 12:00")
    assert daily_table.session_edge_days(epochs, 60).tolist() == [
        pd.Timestamp("2026-01-01"),
        pd.Timestamp("2026-01-04"),
    ]


def test_the_reduced_validity_frame_has_the_same_days_as_the_table():
    epochs = _two_deployments("2026-01-01 12:00", "2026-01-10 12:00")
    table = daily_table.build_daily_table(epochs)
    reduced = daily_table.compute_daily_validity(epochs)
    assert table["date"].tolist() == reduced["date"].tolist()
    pd.testing.assert_series_equal(
        table["is_valid_day"].reset_index(drop=True),
        reduced["is_valid_day"].reset_index(drop=True),
    )


def test_an_all_null_session_id_stays_a_column():
    epochs = _epochs(2, session_id=pd.NA)
    daily = daily_table.build_daily_table(epochs)
    assert "session_id" in daily.columns
    assert daily["session_id"].isna().all()


# --- the hourly wear rule ----------------------------------------------------


def _wear_frame(wear, signal, column="steps"):
    n = len(wear)
    return pd.DataFrame(
        {
            "wear_flag": pd.array(wear, dtype="boolean"),
            column: signal,
        }
    ).assign(**{column: signal})


def test_flag_returns_the_source_column_untouched():
    f = _wear_frame([True, False, pd.NA], [10.0, 10.0, 10.0])
    got = daily_table._effective_wear(f, f, "steps", "flag")
    assert got.tolist() == [True, False, pd.NA]


def test_flag_or_signal_only_ever_adds_evidence():
    """Kleene, as the All of Us adapter's wear rule documents it:
    <NA> | True is True, <NA> | False stays <NA>. The rule can never assert
    non-wear that was not measured.

    The leading determined row is load-bearing: without it the guard would
    disable the rule entirely, which is a different behaviour tested separately.
    """
    f = _wear_frame([True, pd.NA, pd.NA], [0.0, 5.0, 0.0])
    got = daily_table._effective_wear(f, f, "steps", "flag_or_signal")
    assert got[1] is True or bool(got[1])       # <NA> | True  -> True
    assert pd.isna(got[2])                      # <NA> | False -> <NA>


def test_the_guard_disables_the_rule_for_a_wholly_undetermined_subject():
    """🛑 A device that never reported wear cannot have an hour rescued -- only
    its waking half reconstructed and its night discarded."""
    f = _wear_frame([pd.NA, pd.NA, pd.NA], [500.0, 500.0, 0.0])
    got = daily_table._effective_wear(f, f, "steps", "flag_or_signal")
    assert got.isna().all()


def test_one_determined_epoch_anywhere_enables_the_rule():
    f = _wear_frame([True, pd.NA, pd.NA], [0.0, 500.0, 0.0])
    got = daily_table._effective_wear(f, f, "steps", "flag_or_signal")
    assert got.tolist() == [True, True, pd.NA]


def test_the_guard_reads_the_whole_frame_not_the_slice():
    """Whether a device can report wear is a property of the PARTICIPANT, so a
    date range holding only <NA> rows must not disable the rule for a subject
    whose record has determined rows elsewhere."""
    whole = _wear_frame([True, pd.NA, pd.NA], [0.0, 500.0, 500.0])
    slice_ = whole.iloc[1:]
    got = daily_table._effective_wear(whole, slice_, "steps", "flag_or_signal")
    assert got.tolist() == [True, True]


def test_flag_or_signal_overrides_a_measured_false_and_that_is_documented():
    """🛑 The count-like-signal hazard, pinned so it is a known property rather
    than a surprise. `>0` outranks a measured non-wear -- deliberate for steps
    (a step IS evidence the wrist moved), and wrong for `enmo`, which is
    non-zero on a desk. The module cannot tell which column it was handed, so
    the caller chooses; ICL and E4 pass "flag"."""
    f = _wear_frame([True, False, pd.NA, pd.NA], [0.02] * 3 + [0.0], column="enmo")
    got = daily_table._effective_wear(f, f, "enmo", "flag_or_signal")
    assert got.tolist() == [True, True, True, pd.NA]
    # ... and "flag" is the rule that leaves such a column alone.
    assert daily_table._effective_wear(f, f, "enmo", "flag").tolist() == [
        True, False, pd.NA, pd.NA
    ]


def test_an_unknown_wear_rule_is_refused_with_no_default():
    with pytest.raises(ValueError, match="unknown wear_rule"):
        daily_table.hourly_summary(
            _epochs(2), pd.DatetimeIndex([pd.Timestamp("2026-01-01")]),
            "enmo", 0.5, wear_rule="hr_or_steps",
        )
