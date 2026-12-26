"""Tests for riseup.preprocessing.windowing.classical.

Pure unit tests on small, hand-built multi-day epoch fixtures -- no ICL
dependency for correctness (mirrors features/test_descriptive.py's
approach). Fixtures use epoch_length_s=3600 (one row per hour) purely for
test-construction convenience -- classical.py places no restriction
on epoch_length_s (unlike epoching.py's real {1,5,60}s constraint), so this
is a valid input shape for isolated unit testing of this module's own
sweep/QC logic.
"""

import numpy as np
import pandas as pd
import pytest
from zoneinfo import ZoneInfoNotFoundError

from riseup.preprocessing.windowing import classical as _classical_module
from riseup.preprocessing.tables import daily as daily_table
from riseup.preprocessing.windowing.features.circadian import cosinor
from riseup.preprocessing.schema import WINDOW_QC_COLUMNS, WINDOWED_FEATURE_COLUMNS

#: The three parameters `sweep_windows` requires and never defaults, fixed here
#: at the behaviour this suite was written against.
#:
#: They are undefaulted in the package on purpose -- each decides what a feature
#: value MEANS, so none may be inherited (see `DESCRIPTIVE_GATES`,
#: `HOURLY_WEAR_RULES`, and `max_signal_value`). Restating all three in 66 flat
#: call sites would bury the two or three tests that actually vary them, so the
#: suite pins its baseline once, here, and
#: `test_the_three_value_parameters_are_required` asserts the package itself
#: still refuses to default them.
_BASELINE = {
    "descriptive_gate": "worn",
    "hourly_wear_rule": "flag",
    "max_signal_value": None,
}


class _ClassicalWithBaseline:
    """`classical`, but `sweep_windows` carries the baseline triple.

    A shim rather than a rename so every existing `classical.X` reference --
    constants, helpers, the module's other functions -- keeps resolving.
    """

    def __getattr__(self, name):
        return getattr(_classical_module, name)

    @staticmethod
    def sweep_windows(*args, **kwargs):
        # The cosinor transform is bound to the column's unit
        # and the package default is ENMO's, so a sweep of a count or a rate
        # is refused without one. The matching transform is supplied here so
        # the two dozen call sites need not restate it; the refusal itself is
        # pinned by test_the_enmo_transform_is_refused_on_a_count_signal,
        # which calls the module directly.
        transform = {"steps": "log1p", "hr_avg": "raw"}.get(
            kwargs.get("signal_column"), "log_mg_plus_1"
        )
        return _classical_module.sweep_windows(
            *args, **{**_BASELINE, "cosinor_transform": transform, **kwargs}
        )


classical = _ClassicalWithBaseline()

_CIRCADIAN_COLUMNS = [
    "cosinor_profile_mesor", "cosinor_profile_amplitude",
    "cosinor_profile_acrophase_h", "cosinor_profile_r2",
    "cosinor_series_mesor", "cosinor_series_amplitude",
    "cosinor_series_acrophase_h", "cosinor_series_r2",
    "IS", "IV", "L5", "L5_onset", "M10", "M10_onset", "RA",
]


def _epochs(
    rows, *, participant_id="sub-001", session_id="ses-001",
    epoch_length_s=3600, source="icl_raw", signal_column="enmo",
):
    """rows: list of (timestamp, wear_flag, signal_value)."""
    n = len(rows)
    df = pd.DataFrame(
        {
            "participant_id": pd.array([participant_id] * n, dtype="string"),
            "session_id": pd.array([session_id] * n, dtype="string"),
            "timestamp": pd.to_datetime([r[0] for r in rows]) if n else pd.to_datetime([]),
            "epoch_length_s": [epoch_length_s] * n,
            "enmo": [np.nan] * n,
            "mad": [np.nan] * n,
            "steps": [np.nan] * n,
            "hr_avg": [np.nan] * n,
            "n_valid_minutes": pd.array([pd.NA] * n, dtype="Int64"),
            "wear_flag": [r[1] for r in rows],
            "sleep_stage": pd.array([pd.NA] * n, dtype="string"),
            "source": [source] * n,
        }
    )
    df[signal_column] = [r[2] for r in rows]
    return df


def _full_days(dates, *, signal_fn, wear=True, epoch_length_s=3600):
    """One fully-worn hourly row for every hour of every date in `dates`."""
    rows = []
    for date in dates:
        for hour in range(24):
            ts = pd.Timestamp(date) + pd.Timedelta(hour, "h")
            rows.append((ts, wear, signal_fn(date, hour)))
    return _epochs(rows, epoch_length_s=epoch_length_s)


def _diurnal(date, hour):
    # Clear day/night contrast so cosinor/L5-M10/RA/IS are all non-degenerate.
    return 5.0 if 8 <= hour < 20 else 1.0


def _clean_epochs(n_days=9, start="2026-01-01"):
    dates = pd.date_range(start, periods=n_days, freq="D")
    return _full_days(dates, signal_fn=_diurnal)


def _epochs_with_invalid_days(n_valid_days, n_invalid_days, start="2026-01-01"):
    """`n_valid_days` fully-worn days, then `n_invalid_days` days with only
    10 worn hours each (< the default min_valid_hours_per_day=16)."""
    dates = pd.date_range(start, periods=n_valid_days + n_invalid_days, freq="D")
    rows = []
    for i, date in enumerate(dates):
        invalid = i >= n_valid_days
        for hour in range(24):
            wear = (not invalid) or hour < 10
            rows.append((date + pd.Timedelta(hour, "h"), wear, _diurnal(date, hour)))
    return _epochs(rows)


# --- validation --------------------------------------------------------------


def test_length_below_minimum_raises():
    # The floor is 1, so 0 is the first illegal value.
    with pytest.raises(ValueError):
        classical.sweep_windows(_clean_epochs(), length=0, step_size=1, signal_column="enmo", max_gap_days=0)


def test_length_above_maximum_raises():
    with pytest.raises(ValueError):
        classical.sweep_windows(_clean_epochs(), length=29, step_size=1, signal_column="enmo", max_gap_days=0)


def test_length_boundary_values_accepted():
    epochs = _clean_epochs(n_days=28)
    with pytest.warns(UserWarning):
        classical.sweep_windows(epochs, length=1, step_size=1, signal_column="enmo", max_gap_days=0)
    with pytest.warns(UserWarning):
        classical.sweep_windows(epochs, length=2, step_size=1, signal_column="enmo", max_gap_days=0)
    classical.sweep_windows(epochs, length=28, step_size=1, signal_column="enmo", max_gap_days=0)


# --- length=1 and circadian non-applicability ---------------------------------


def test_one_day_windows_are_enumerated_one_per_complete_day():
    # The bound that matters for the day-token framing: `length=1` yields one
    # window per complete calendar day, not zero and not one short.
    epochs = _clean_epochs(n_days=9)
    with pytest.warns(UserWarning):
        features_df, qc_df = classical.sweep_windows(
            epochs, length=1, step_size=1, signal_column="enmo"
        , max_gap_days=0)
    assert len(features_df) == 9
    assert len(qc_df) == 9
    spans = (features_df["window_end"] - features_df["window_start"]).unique()
    assert list(spans) == [pd.Timedelta(1, "D")]


def test_one_day_windows_populate_descriptive_and_nan_circadian():
    # The whole point of the change: a short sweep answers a NARROWER question,
    # it does not fail. mean/sd/cv are real numbers on every row.
    epochs = _clean_epochs(n_days=5)
    with pytest.warns(UserWarning):
        features_df, qc_df = classical.sweep_windows(
            epochs, length=1, step_size=1, signal_column="enmo"
        , max_gap_days=0)
    assert features_df[["mean", "sd", "cv"]].notna().all().all()
    assert features_df[_CIRCADIAN_COLUMNS].isna().all().all()
    assert not qc_df["qc_pass"].any()


def test_circadian_not_applicable_replaces_the_measured_reasons():
    # It is emitted INSTEAD OF the two measured reasons, never alongside them:
    # those describe checks that could not meaningfully run at this length.
    epochs = _clean_epochs(n_days=5)
    with pytest.warns(UserWarning):
        _, qc_df = classical.sweep_windows(
            epochs, length=1, step_size=1, signal_column="enmo"
        , max_gap_days=0)
    reasons = set(qc_df["qc_fail_reasons"])
    assert reasons == {classical.QC_REASON_CIRCADIAN_NOT_APPLICABLE}
    assert classical.QC_REASON_INSUFFICIENT_VALID_DAYS not in ",".join(reasons)
    assert classical.QC_REASON_INSUFFICIENT_PROFILE_BINS not in ",".join(reasons)


def test_not_applicable_fires_on_any_length_below_the_valid_day_threshold():
    # Not a `length == 1` special case: the rule is arithmetic on
    # `length < min_valid_days_per_window`, whatever the caller set it to.
    epochs = _clean_epochs(n_days=12)
    with pytest.warns(UserWarning):
        _, qc_df = classical.sweep_windows(
            epochs, length=6, step_size=1, signal_column="enmo",
            min_valid_days_per_window=7,
            max_gap_days=0,
        )
    assert set(qc_df["qc_fail_reasons"]) == {classical.QC_REASON_CIRCADIAN_NOT_APPLICABLE}


def test_a_long_enough_window_still_reports_the_measured_reason():
    # The guard against over-reaching: where the threshold IS reachable, a
    # window that misses it must still say so as a measurement.
    epochs = _epochs_with_invalid_days(n_valid_days=2, n_invalid_days=5)
    _, qc_df = classical.sweep_windows(
        epochs, length=7, step_size=7, signal_column="enmo",
        min_valid_days_per_window=5,
        max_gap_days=0,
    )
    assert qc_df.iloc[0]["qc_fail_reasons"] == classical.QC_REASON_INSUFFICIENT_VALID_DAYS


def test_not_applicable_still_reports_what_it_measured():
    # "Not applicable" suppresses a REASON, never a measurement: the QC table
    # is still the record of what was seen, so a NaN stays explainable.
    epochs = _clean_epochs(n_days=3)
    with pytest.warns(UserWarning):
        _, qc_df = classical.sweep_windows(
            epochs, length=1, step_size=1, signal_column="enmo"
        , max_gap_days=0)
    row = qc_df.iloc[0]
    assert int(row["n_valid_days"]) == 1
    assert int(row["n_populated_profile_bins"]) == 24
    assert int(row["n_hours_total"]) == 24
    assert int(row["n_valid_hours"]) == 24


def test_dst_is_reported_alongside_not_applicable():
    # DST is orthogonal: a 23-hour day still distorts the descriptive columns
    # even where no circadian estimate was attempted.
    epochs = _clean_epochs(n_days=3, start="2026-03-28")  # 29 March is the transition
    with pytest.warns(UserWarning):
        _, qc_df = classical.sweep_windows(
            epochs, length=1, step_size=1, signal_column="enmo",
            timezone="Europe/London",
            max_gap_days=0,
        )
    affected = qc_df[qc_df["dst_affected"]]
    assert len(affected) == 1
    reasons = affected.iloc[0]["qc_fail_reasons"].split(",")
    assert classical.QC_REASON_CIRCADIAN_NOT_APPLICABLE in reasons
    assert classical.QC_REASON_DST_TRANSITION in reasons


def test_qc_pass_keeps_its_meaning_at_length_one():
    # qc_pass has always meant "the circadian columns on this row are usable".
    # Nothing about this change may loosen it -- a consumer filtering on
    # qc_pass must never receive a row whose circadian columns are NaN.
    epochs = _clean_epochs(n_days=5)
    with pytest.warns(UserWarning):
        features_df, qc_df = classical.sweep_windows(
            epochs, length=1, step_size=1, signal_column="enmo"
        , max_gap_days=0)
    passing = features_df[qc_df["qc_pass"].to_numpy()]
    assert passing.empty


def test_step_size_zero_or_negative_raises():
    with pytest.raises(ValueError):
        classical.sweep_windows(_clean_epochs(), length=7, step_size=0, signal_column="enmo", max_gap_days=0)
    with pytest.raises(ValueError):
        classical.sweep_windows(_clean_epochs(), length=7, step_size=-1, signal_column="enmo", max_gap_days=0)


def test_step_size_greater_than_length_raises():
    with pytest.raises(ValueError):
        classical.sweep_windows(_clean_epochs(), length=7, step_size=8, signal_column="enmo", max_gap_days=0)


def test_multi_participant_id_raises():
    a = _clean_epochs()
    b = _clean_epochs()
    b["participant_id"] = pd.array(["sub-002"] * len(b), dtype="string")
    epochs = pd.concat([a, b], ignore_index=True)
    with pytest.raises(ValueError):
        classical.sweep_windows(epochs, length=7, step_size=1, signal_column="enmo", max_gap_days=0)


def test_multi_epoch_length_raises():
    epochs = _clean_epochs()
    epochs.loc[0, "epoch_length_s"] = 60
    with pytest.raises(ValueError):
        classical.sweep_windows(epochs, length=7, step_size=1, signal_column="enmo", max_gap_days=0)


def test_multi_source_raises():
    epochs = _clean_epochs()
    epochs.loc[0, "source"] = "other"
    with pytest.raises(ValueError):
        classical.sweep_windows(epochs, length=7, step_size=1, signal_column="enmo", max_gap_days=0)


def test_missing_signal_column_raises():
    with pytest.raises(ValueError):
        classical.sweep_windows(_clean_epochs(), length=7, step_size=1, signal_column="not_a_column", max_gap_days=0)


def _settings(signal_column):
    return dict(length=7, step_size=1, signal_column=signal_column, max_gap_days=1, descriptive_gate="observed",
                hourly_wear_rule="flag", max_signal_value=None, min_valid_days_per_window=7,
                min_populated_profile_bins=classical.PROFILE_BINS, timezone=None, cosinor_transform="raw")


@pytest.mark.parametrize("column", ["participant_id", "timestamp", "source", "wear_flag", "sleep_stage"])
def test_a_canonical_column_that_holds_no_numbers_is_refused_by_the_settings_check(column):
    """A window's mean, sd and cv need numbers: refused on the settings alone, before an epoch is read."""
    with pytest.raises(ValueError, match=f"signal_column '{column}' holds no numbers"):
        classical.check_sweep_settings(**_settings(column))


def test_a_python_callers_own_numeric_column_still_sweeps():
    """A column outside the canonical ones is the caller's own: the settings check leaves it to the epochs given."""
    classical.check_sweep_settings(**_settings("light_lux"))
    epochs = _clean_epochs()
    epochs["light_lux"] = 10.0
    features, _ = classical.sweep_windows(epochs, length=7, step_size=1, signal_column="light_lux", max_gap_days=0,
                                          descriptive_gate="observed", hourly_wear_rule="flag",
                                          max_signal_value=None, cosinor_transform="raw")
    assert len(features) > 0


def test_window_boundaries_not_implemented():
    with pytest.raises(NotImplementedError):
        classical.sweep_windows(
            _clean_epochs(),
            length=7,
            step_size=1,
            signal_column="enmo",
            window_boundaries=pd.DataFrame({"window_start": [], "window_end": []}),
            max_gap_days=0,
        )


# --- boundary alignment --------------------------------------------------


def test_partial_leading_day_excluded_and_exact_trailing_midnight_kept():
    # Hours 5-23 on day 1 (partial day, excluded); full days 2-4, with day
    # 4's last epoch (hour 23) ending exactly at 2026-01-05 00:00:00 --
    # exercises both the "round up" (day 1) and "already exact" (day 4) edges.
    rows = [(pd.Timestamp("2026-01-01") + pd.Timedelta(h, "h"), True, 1.0) for h in range(5, 24)]
    for date in pd.date_range("2026-01-02", periods=3, freq="D"):
        rows += [(date + pd.Timedelta(h, "h"), True, 1.0) for h in range(24)]
    epochs = _epochs(rows)

    daily = classical.compute_daily_validity(epochs)
    assert daily["date"].tolist() == list(pd.date_range("2026-01-02", periods=3, freq="D"))


def test_too_few_complete_days_returns_empty_frames():
    features_df, qc_df = classical.sweep_windows(
        _clean_epochs(n_days=3), length=7, step_size=1, signal_column="enmo"
    , max_gap_days=0)
    assert features_df.empty and list(features_df.columns) == WINDOWED_FEATURE_COLUMNS
    assert qc_df.empty and list(qc_df.columns) == WINDOW_QC_COLUMNS


def test_empty_epochs_returns_empty_frames():
    features_df, qc_df = classical.sweep_windows(_epochs([]), length=7, step_size=1, signal_column="enmo", max_gap_days=0)
    assert features_df.empty
    assert qc_df.empty


# --- sweep mechanics -----------------------------------------------------


def test_sweep_produces_expected_overlapping_windows():
    features_df, qc_df = classical.sweep_windows(
        _clean_epochs(n_days=9), length=7, step_size=1, signal_column="enmo"
    , max_gap_days=0)
    assert len(features_df) == 3
    assert len(qc_df) == 3
    expected_starts = pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03"])
    assert features_df["window_start"].tolist() == list(expected_starts)
    assert features_df["window_end"].tolist() == list(expected_starts + pd.Timedelta(7, "D"))


def test_step_size_equal_length_gives_nonoverlapping_tiling():
    features_df, _ = classical.sweep_windows(
        _clean_epochs(n_days=14), length=7, step_size=7, signal_column="enmo"
    , max_gap_days=0)
    assert features_df["window_start"].tolist() == [pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-08")]


# --- QC logic --------------------------------------------------------------


def test_hour_valid_at_exactly_the_wear_fraction_threshold():
    # Two 30-min epochs per hour. Hour 08: 1 worn + 1 unworn -> wear_fraction
    # exactly 0.5, meeting the default >=0.5 threshold (valid). Hour 09: 0
    # worn + 2 unworn -> wear_fraction 0 (invalid).
    rows = [
        (pd.Timestamp("2026-01-01 08:00:00"), True, 1.0),
        (pd.Timestamp("2026-01-01 08:30:00"), False, 1.0),
        (pd.Timestamp("2026-01-01 09:00:00"), False, 1.0),
        (pd.Timestamp("2026-01-01 09:30:00"), False, 1.0),
    ]
    epochs = _epochs(rows, epoch_length_s=1800)
    hourly = daily_table.hourly_summary(
        epochs, pd.DatetimeIndex([pd.Timestamp("2026-01-01")]), "enmo", 0.5,
        wear_rule="flag",
    )

    row_08 = hourly[(hourly["date"] == pd.Timestamp("2026-01-01")) & (hourly["hour"] == 8)].iloc[0]
    row_09 = hourly[(hourly["date"] == pd.Timestamp("2026-01-01")) & (hourly["hour"] == 9)].iloc[0]
    assert bool(row_08["is_valid_hour"]) is True
    assert bool(row_09["is_valid_hour"]) is False


def test_day_valid_at_exactly_min_valid_hours_threshold():
    def make_day(date, n_worn_hours):
        return [(date + pd.Timedelta(h, "h"), h < n_worn_hours, 1.0) for h in range(24)]

    rows = make_day(pd.Timestamp("2026-01-01"), 16) + make_day(pd.Timestamp("2026-01-02"), 15)
    daily = classical.compute_daily_validity(_epochs(rows))
    valid = daily.set_index("date")["is_valid_day"]
    assert bool(valid[pd.Timestamp("2026-01-01")]) is True
    assert bool(valid[pd.Timestamp("2026-01-02")]) is False


@pytest.mark.parametrize("hours", [0, -2])
def test_a_minimum_of_zero_valid_hours_is_refused_before_the_epochs_are_read(hours):
    """The sweep reads the day table's own rule (``daily_validity``), under which a day with no wear
    inside a block would count towards a window's valid days at 0 hours: refused first, as
    ``tables.daily`` refuses it, even for epochs it would otherwise return empty frames for."""
    for epochs in (_epochs([]), _clean_epochs()):
        with pytest.raises(ValueError, match="min_valid_hours_per_day must be above 0 hours"):
            classical.sweep_windows(epochs, length=7, step_size=1, signal_column="enmo", max_gap_days=1,
                                    min_valid_hours_per_day=hours)


@pytest.mark.parametrize("fraction", [1.5, -0.1, float("nan")])
def test_a_wear_share_outside_0_to_1_is_refused_before_the_epochs_are_read(fraction):
    """Above 1 no hour could count, and every circadian feature came out empty without a word."""
    for epochs in (_epochs([]), _clean_epochs()):
        with pytest.raises(ValueError, match=r"min_wear_fraction_per_hour must be a share from 0 to 1"):
            classical.sweep_windows(epochs, length=7, step_size=1, signal_column="enmo", max_gap_days=1,
                                    min_wear_fraction_per_hour=fraction)
    with pytest.raises(TypeError, match="min_wear_fraction_per_hour must be a share"):
        classical.sweep_windows(_clean_epochs(), length=7, step_size=1, signal_column="enmo", max_gap_days=1,
                                min_wear_fraction_per_hour="0.5")


@pytest.mark.parametrize("fraction", [0, 1])
def test_a_wear_share_of_0_or_1_is_taken(fraction):
    _, qc = classical.sweep_windows(_clean_epochs(), length=7, step_size=1, signal_column="enmo", max_gap_days=1,
                                    min_wear_fraction_per_hour=fraction)
    assert len(qc) and qc["qc_pass"].all()


def test_window_fails_qc_when_valid_days_below_threshold_despite_long_enough_length():
    epochs = _epochs_with_invalid_days(n_valid_days=5, n_invalid_days=5)  # 10 complete days
    features_df, qc_df = classical.sweep_windows(epochs, length=10, step_size=10, signal_column="enmo", max_gap_days=0)
    assert len(qc_df) == 1
    assert qc_df.iloc[0]["n_valid_days"] == 5
    assert bool(qc_df.iloc[0]["qc_pass"]) is False
    assert features_df.iloc[0][_CIRCADIAN_COLUMNS].isna().all()


def test_window_always_fails_qc_when_length_below_reliability_threshold():
    epochs = _clean_epochs(n_days=6)  # all 6 days fully valid
    features_df, qc_df = classical.sweep_windows(epochs, length=6, step_size=6, signal_column="enmo", max_gap_days=0)
    assert len(qc_df) == 1
    assert qc_df.iloc[0]["n_valid_days"] == 6
    assert bool(qc_df.iloc[0]["qc_pass"]) is False
    assert features_df.iloc[0][_CIRCADIAN_COLUMNS].isna().all()


# --- output shape / linkage -------------------------------------------------


def test_features_and_qc_linked_one_to_one():
    features_df, qc_df = classical.sweep_windows(
        _clean_epochs(n_days=9), length=7, step_size=1, signal_column="enmo"
    , max_gap_days=0)
    assert len(features_df) == len(qc_df)
    key_cols = ["participant_id", "window_start", "window_end"]
    assert features_df[key_cols].equals(qc_df[key_cols])
    assert list(features_df.columns) == WINDOWED_FEATURE_COLUMNS
    assert list(qc_df.columns) == WINDOW_QC_COLUMNS


# --- NaN-out behavior --------------------------------------------------------


def test_circadian_columns_populated_on_passing_clean_window():
    features_df, qc_df = classical.sweep_windows(
        _clean_epochs(n_days=7), length=7, step_size=7, signal_column="enmo"
    , max_gap_days=0)
    assert bool(qc_df.iloc[0]["qc_pass"]) is True
    assert features_df.iloc[0][_CIRCADIAN_COLUMNS].notna().all()


def test_coverage_fraction_matches_qc_valid_hours_fraction():
    epochs = _epochs_with_invalid_days(n_valid_days=5, n_invalid_days=2)  # 7 complete days
    features_df, qc_df = classical.sweep_windows(epochs, length=7, step_size=7, signal_column="enmo", max_gap_days=0)
    np.testing.assert_allclose(features_df.iloc[0]["coverage_fraction"], qc_df.iloc[0]["valid_hours_fraction"])


def test_descriptive_stats_populated_even_on_qc_failing_window():
    # NaN-out is scoped to the circadian columns only (confirmed with the
    # user) -- mean/sd from the window's worn epochs are still computed
    # regardless of qc_pass.
    features_df, qc_df = classical.sweep_windows(
        _clean_epochs(n_days=6), length=6, step_size=6, signal_column="enmo"
    , max_gap_days=0)
    assert bool(qc_df.iloc[0]["qc_pass"]) is False
    row = features_df.iloc[0]
    assert not np.isnan(row["mean"])
    assert not np.isnan(row["sd"])
    assert not np.isnan(row["cv"])


# --- compute_daily_validity --------------------------------------------------


def test_compute_daily_validity_row_count_matches_complete_days():
    daily = classical.compute_daily_validity(_clean_epochs(n_days=5))
    assert len(daily) == 5


def test_compute_daily_validity_fully_absent_day_gets_its_own_invalid_row():
    rows = []
    for date in [pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-03")]:
        rows += [(date + pd.Timedelta(h, "h"), True, 1.0) for h in range(24)]
    daily = classical.compute_daily_validity(_epochs(rows))

    assert len(daily) == 3  # 2026-01-02 gets its own row despite having no epochs at all
    gap_row = daily[daily["date"] == pd.Timestamp("2026-01-02")].iloc[0]
    assert gap_row["n_valid_hours"] == 0
    assert bool(gap_row["is_valid_day"]) is False


# --- QC gate: minimum valid days, populated profile bins --------------------


def _clean_signal(_date, hour):
    return 1.0 + np.cos(2 * np.pi * (hour - 16) / 24)


def test_min_valid_days_per_window_below_the_project_floor_raises():
    epochs = _full_days(pd.date_range("2026-01-01", periods=7, freq="D"), signal_fn=_clean_signal)

    with pytest.raises(ValueError, match="at least 5 days"):
        classical.sweep_windows(
            epochs, length=5, step_size=1, signal_column="enmo", min_valid_days_per_window=4
        , max_gap_days=0)


def test_relaxed_five_day_floor_is_accepted_and_can_pass():
    # A short pilot recording: one too short for the 7-day standard still
    # exercises the circadian path under the explicit project floor.
    epochs = _full_days(pd.date_range("2026-01-01", periods=6, freq="D"), signal_fn=_clean_signal)

    features_df, qc_df = classical.sweep_windows(
        epochs, length=5, step_size=1, signal_column="enmo", min_valid_days_per_window=5
    , max_gap_days=0)

    assert len(qc_df) == 2
    assert qc_df["qc_pass"].all()
    assert (qc_df["min_valid_days_per_window"] == 5).all()
    for column in _CIRCADIAN_COLUMNS:
        assert features_df[column].notna().all()


def test_length_below_min_valid_days_warns_instead_of_failing_silently():
    epochs = _full_days(pd.date_range("2026-01-01", periods=7, freq="D"), signal_fn=_clean_signal)

    with pytest.warns(UserWarning, match="circadian family is not applicable"):
        features_df, qc_df = classical.sweep_windows(
            epochs, length=5, step_size=1, signal_column="enmo", min_valid_days_per_window=7
        , max_gap_days=0)

    assert not qc_df["qc_pass"].any()
    # The warning is not the only record of it: the reason on
    # the row says the same thing, so a saved table is self-explaining even
    # when nobody saw the warning.
    assert set(qc_df["qc_fail_reasons"]) == {classical.QC_REASON_CIRCADIAN_NOT_APPLICABLE}
    assert features_df[["mean", "sd", "cv"]].notna().all().all()


def test_the_circadian_question_applies_from_a_window_as_long_as_the_valid_days_it_needs():
    assert classical.circadian_applies(7, 7) and classical.circadian_applies(8, 7)
    assert not classical.circadian_applies(6, 7)


def test_n_populated_profile_bins_reported_and_gated():
    dates = pd.date_range("2026-01-01", periods=7, freq="D")
    rows = []
    for date in dates:
        for hour in range(24):
            ts = pd.Timestamp(date) + pd.Timedelta(hour, "h")
            # Hours 0-6 are never worn on any day: 7 profile bins are empty on
            # every single day, so the mean profile can only reach 17 bins.
            # Each day still keeps 17 valid hours, clearing the 16h/day gate --
            # which is exactly the blind spot this column exists to cover.
            worn = hour >= 7
            rows.append((ts, worn, _clean_signal(date, hour)))
    epochs = _epochs(rows)

    _f, qc_df = classical.sweep_windows(
        epochs, length=7, step_size=1, signal_column="enmo"
    , max_gap_days=0)
    assert (qc_df["n_valid_days"] == 7).all()  # the day-level gate is satisfied
    assert (qc_df["n_populated_profile_bins"] == 17).all()
    assert qc_df["qc_pass"].all()  # 17 >= the 2/3-derived default of 16

    # One more missing hour-of-day drops it to 16 -- still passing -- and two
    # more to 15, which does not.
    _f2, qc_strict = classical.sweep_windows(
        epochs, length=7, step_size=1, signal_column="enmo", min_populated_profile_bins=18
    , max_gap_days=0)
    assert not qc_strict["qc_pass"].any()
    assert (qc_strict["min_populated_profile_bins"] == 18).all()


def test_qc_failing_on_profile_bins_nans_circadian_but_keeps_descriptive():
    dates = pd.date_range("2026-01-01", periods=7, freq="D")
    rows = []
    for date in dates:
        for hour in range(24):
            ts = pd.Timestamp(date) + pd.Timedelta(hour, "h")
            rows.append((ts, hour >= 7, _clean_signal(date, hour)))
    epochs = _epochs(rows)

    features_df, qc_df = classical.sweep_windows(
        epochs, length=7, step_size=1, signal_column="enmo", min_populated_profile_bins=24
    , max_gap_days=0)

    assert not qc_df["qc_pass"].any()
    for column in _CIRCADIAN_COLUMNS:
        assert features_df[column].isna().all()
    for column in ("mean", "sd", "cv"):
        assert features_df[column].notna().all()


def test_min_populated_profile_bins_out_of_range_raises():
    epochs = _full_days(pd.date_range("2026-01-01", periods=7, freq="D"), signal_fn=_clean_signal)

    with pytest.raises(ValueError, match=r"min_populated_profile_bins must be in \[1, 24\]"):
        classical.sweep_windows(
            epochs, length=7, step_size=1, signal_column="enmo", min_populated_profile_bins=25
        , max_gap_days=0)


# --- coverage-block bounding -------------------------------------------------


def _epochs_with_a_hole(before, hole, after, start="2026-01-01"):
    """`before` recorded days, then `hole` days with NO ROWS, then `after`."""
    rows = []
    day = 0
    for _ in range(before):
        date = pd.Timestamp(start) + pd.Timedelta(day, "D")
        rows += [(date + pd.Timedelta(h, "h"), True, _diurnal(date, h)) for h in range(24)]
        day += 1
    day += hole  # days that simply have no rows at all
    for _ in range(after):
        date = pd.Timestamp(start) + pd.Timedelta(day, "D")
        rows += [(date + pd.Timedelta(h, "h"), True, _diurnal(date, h)) for h in range(24)]
        day += 1
    return _epochs(rows)


def test_a_window_spanning_a_gap_is_not_emitted():
    # The defect this closes: without bounding the sweep strides straight over
    # the hole and reports a mean for a week that did not happen.
    epochs = _epochs_with_a_hole(before=5, hole=3, after=5)

    unbounded, _ = classical.sweep_windows(
        epochs, length=5, step_size=1, signal_column="enmo", max_gap_days=99
    )
    bounded, _ = classical.sweep_windows(
        epochs, length=5, step_size=1, signal_column="enmo", max_gap_days=0
    )

    assert len(unbounded) > len(bounded)
    # Only the two all-inside-a-block windows survive: days 1-5 and days 9-13.
    assert len(bounded) == 2
    starts = [t.date().isoformat() for t in bounded["window_start"]]
    assert starts == ["2026-01-01", "2026-01-09"]


def test_every_emitted_window_lies_inside_one_block():
    epochs = _epochs_with_a_hole(before=6, hole=4, after=6)
    features_df, _ = classical.sweep_windows(
        epochs, length=3, step_size=1, signal_column="enmo", max_gap_days=0
    )
    # No emitted window may contain a day that has no epochs.
    recorded = set(epochs["timestamp"].dt.normalize())
    for _, row in features_df.iterrows():
        span = pd.date_range(row["window_start"], row["window_end"] - pd.Timedelta(1, "D"))
        assert set(span) <= recorded


def test_bounding_is_a_no_op_on_a_contiguous_recording():
    # A single-week recording is calendar-contiguous, so this is the property
    # that guarantees bounding costs such a cohort nothing.
    epochs = _clean_epochs(n_days=9)
    strict, strict_qc = classical.sweep_windows(
        epochs, length=5, step_size=1, signal_column="enmo", max_gap_days=0
    )
    loose, loose_qc = classical.sweep_windows(
        epochs, length=5, step_size=1, signal_column="enmo", max_gap_days=99
    )
    pd.testing.assert_frame_equal(strict, loose)
    pd.testing.assert_frame_equal(strict_qc, loose_qc)


def test_max_gap_days_bridges_a_hole_it_is_allowed_to():
    # The budget is a dial, not a switch: a 1-day hole bridged at 1 keeps the
    # windows that a budget of 0 refuses.
    epochs = _epochs_with_a_hole(before=4, hole=1, after=4)
    strict, _ = classical.sweep_windows(
        epochs, length=4, step_size=1, signal_column="enmo", max_gap_days=0
    )
    bridged, _ = classical.sweep_windows(
        epochs, length=4, step_size=1, signal_column="enmo", max_gap_days=1
    )
    assert len(bridged) > len(strict)


def test_bounding_does_not_react_to_a_merely_invalid_day():
    # Bounding is about ROW PRESENCE, not wear validity -- a poorly worn day
    # still has epochs, so it never breaks a block. (If this ever flips, every
    # QC threshold silently becomes a segmentation parameter too.)
    epochs = _epochs_with_invalid_days(n_valid_days=3, n_invalid_days=3)
    bounded, _ = classical.sweep_windows(
        epochs, length=3, step_size=1, signal_column="enmo", max_gap_days=0
    )
    unbounded, _ = classical.sweep_windows(
        epochs, length=3, step_size=1, signal_column="enmo", max_gap_days=99
    )
    pd.testing.assert_frame_equal(bounded, unbounded)


def test_a_session_boundary_breaks_a_block_when_respected():
    # Two abutting deployments are still two deployments (E4's case).
    rows_a, rows_b = [], []
    for i in range(4):
        date = pd.Timestamp("2026-01-01") + pd.Timedelta(i, "D")
        rows_a += [(date + pd.Timedelta(h, "h"), True, _diurnal(date, h)) for h in range(24)]
    for i in range(4, 8):
        date = pd.Timestamp("2026-01-01") + pd.Timedelta(i, "D")
        rows_b += [(date + pd.Timedelta(h, "h"), True, _diurnal(date, h)) for h in range(24)]
    epochs = pd.concat(
        [_epochs(rows_a, session_id="ses-001"), _epochs(rows_b, session_id="ses-002")],
        ignore_index=True,
    )

    respected, _ = classical.sweep_windows(
        epochs, length=4, step_size=1, signal_column="enmo",
        max_gap_days=0, respect_sessions=True,
    )
    ignored, _ = classical.sweep_windows(
        epochs, length=4, step_size=1, signal_column="enmo",
        max_gap_days=0, respect_sessions=False,
    )
    # Dates are contiguous, so only the session boundary can separate them.
    assert len(respected) == 2          # one window per session
    assert len(ignored) == 5            # the sweep strides straight across


def test_max_gap_days_is_required():
    # No default: what counts as a break is cohort-specific and scientific,
    # the same reasoning behind a runner's required --wear-rule.
    with pytest.raises(TypeError):
        classical.sweep_windows(
            _clean_epochs(), length=5, step_size=1, signal_column="enmo"
        )


def test_negative_max_gap_days_raises():
    with pytest.raises(ValueError, match="max_gap_days must be non-negative"):
        classical.sweep_windows(
            _clean_epochs(), length=5, step_size=1, signal_column="enmo", max_gap_days=-1
        )


def test_no_block_long_enough_returns_empty_tables_not_an_error():
    # Every block shorter than `length` is a legitimate outcome, not a failure.
    epochs = _epochs_with_a_hole(before=2, hole=5, after=2)
    features_df, qc_df = classical.sweep_windows(
        epochs, length=4, step_size=1, signal_column="enmo", max_gap_days=0
    )
    assert features_df.empty and qc_df.empty
    assert list(features_df.columns) == WINDOWED_FEATURE_COLUMNS
    assert list(qc_df.columns) == WINDOW_QC_COLUMNS


# --- placement is re-anchored per block --------------------------------------


def _dl_windows(epochs, *, length, step_size, max_gap_days):
    """The DL path's placement for the same epochs -- the reference grid."""
    from riseup.preprocessing.windowing import segments

    blocks = segments.find_coverage_blocks(
        segments.recorded_days_from_epochs(epochs),
        max_gap_days=max_gap_days,
        respect_sessions=True,
    )
    return segments.enumerate_windows(blocks, length=length, step_size=step_size, day_start_hour=0)


def _starts(frame):
    return [t.date().isoformat() for t in frame["window_start"]]


def test_the_stride_restarts_at_each_block():
    # Days 1-6 recorded, 7-10 missing, 11-16 recorded. Anchored once at the
    # recording's first midnight, a stride of 2 lands on days 1,3,5,7,9,11,...
    # so the second block's first window would start on day 11 only because
    # 10 days happens to be even; with a 5-day hole it would start on day 12
    # and skip day 11. Anchored per block it starts on day 11 regardless.
    for hole in (4, 5):
        epochs = _epochs_with_a_hole(before=6, hole=hole, after=6)
        features_df, _ = classical.sweep_windows(
            epochs, length=2, step_size=2, signal_column="enmo", max_gap_days=0
        )
        second_block_first_day = (
            pd.Timestamp("2026-01-01") + pd.Timedelta(6 + hole, "D")
        ).date().isoformat()
        assert second_block_first_day in _starts(features_df), hole
        assert _starts(features_df) == _starts(
            _dl_windows(epochs, length=2, step_size=2, max_gap_days=0)
        )


def test_classical_placement_equals_dl_placement_on_whole_days():
    # On a recording of whole days the two halves of windowing/ must agree
    # exactly, at every stride -- not only at step_size=1.
    epochs = _epochs_with_a_hole(before=9, hole=3, after=8)
    for length, step_size in [(1, 1), (3, 1), (3, 2), (3, 3), (4, 3)]:
        features_df, qc_df = classical.sweep_windows(
            epochs, length=length, step_size=step_size, signal_column="enmo", max_gap_days=0
        )
        dl = _dl_windows(epochs, length=length, step_size=step_size, max_gap_days=0)
        assert _starts(features_df) == _starts(dl), (length, step_size)
        assert _starts(qc_df) == _starts(dl), (length, step_size)


def test_classical_grid_is_a_subset_of_the_dl_grid_on_a_partial_boundary_day():
    # The recording runs from 12:00 on day 1 to 12:00 on day 8. The DL path
    # keeps both partial days and anchors on the first; the classical
    # path discards both. What must hold is that every classical window is a
    # DL window -- a subset, not a grid shifted by one day, which is what
    # anchoring at first_midnight and striding at 2 would have produced.
    rows = []
    for d in range(8):
        date = pd.Timestamp("2026-01-01") + pd.Timedelta(d, "D")
        hours = range(12, 24) if d == 0 else range(12) if d == 7 else range(24)
        rows += [(date + pd.Timedelta(h, "h"), True, _diurnal(date, h)) for h in hours]
    epochs = _epochs(rows)

    features_df, _ = classical.sweep_windows(
        epochs, length=2, step_size=2, signal_column="enmo", max_gap_days=0
    )
    dl = _dl_windows(epochs, length=2, step_size=2, max_gap_days=0)

    # The DL grid: 01, 03, 05, 07 -- anchored on the partial first day and
    # running onto the partial last one.
    assert _starts(dl) == ["2026-01-01", "2026-01-03", "2026-01-05", "2026-01-07"]
    # The classical grid clips both ends and is otherwise the same grid.
    assert _starts(features_df) == ["2026-01-03", "2026-01-05"]
    assert set(_starts(features_df)) <= set(_starts(dl))


def test_placement_at_step_size_one_is_unchanged_by_re_anchoring():
    # At step_size=1 every midnight inside a block is a window start under
    # either anchoring, which is why re-anchoring moved no stored value. Pin
    # the set directly against the helper so a future placement change at
    # stride 1 cannot pass unnoticed.
    epochs = _epochs_with_a_hole(before=6, hole=2, after=5)
    features_df, _ = classical.sweep_windows(
        epochs, length=3, step_size=1, signal_column="enmo", max_gap_days=0
    )
    first = pd.Timestamp("2026-01-01")
    expected = [first + pd.Timedelta(k, "D") for k in range(0, 4)] + [
        first + pd.Timedelta(k, "D") for k in range(8, 11)
    ]
    assert list(features_df["window_start"]) == expected


# --- the complete-day clip is per block --------------------------------------


def _hourly_rows(start, end):
    """Fully-worn hourly rows from `start` (inclusive) to `end` (exclusive)."""
    stamps = pd.date_range(start, end, freq="h", inclusive="left")
    return [(ts, True, _diurnal(ts, ts.hour)) for ts in stamps]


def _two_deployments():
    # Two E4-shaped deployments of one participant, each starting at 14:00 and
    # ending at 15:00 two days later. Only 2026-03-03 (Tue) and 2026-03-07
    # (Sat) are whole days; the other four recorded days are partial, and none
    # of them is the recording's own first or last day except the first Monday
    # and the last Sunday.
    rows_a = _hourly_rows("2026-03-02 14:00", "2026-03-04 15:00")  # Mon 14:00 -> Wed 15:00
    rows_b = _hourly_rows("2026-03-06 14:00", "2026-03-08 15:00")  # Fri 14:00 -> Sun 15:00
    return pd.concat(
        [_epochs(rows_a, session_id="ses-001"), _epochs(rows_b, session_id="ses-002")],
        ignore_index=True,
    )


def test_interior_session_boundaries_are_clipped_to_complete_days():
    # Were the clip the recording's, the first session's partial Wednesday
    # (00:00-15:00) and the second's partial Friday (14:00-24:00) would be
    # swept as whole days -- with a mean over 15 or 10 hours of a diurnal
    # signal reported under a day's label.
    epochs = _two_deployments()
    features_df, qc_df = classical.sweep_windows(
        epochs, length=1, step_size=1, signal_column="enmo", max_gap_days=0
    )
    assert _starts(features_df) == ["2026-03-03", "2026-03-07"]
    assert (qc_df["n_valid_hours"] == 24).all()
    # A whole day of the fixture: 12 hours at 5.0 and 12 at 1.0.
    assert np.allclose(features_df["mean"], 3.0)


def test_a_partial_day_beside_a_gap_is_clipped_too():
    # One continuous deployment with the device off from Wednesday 16:00 to
    # Saturday 14:00. Two whole missing days break the block at max_gap_days=0,
    # and the half-days either side of the hole are partial exactly as the
    # recording's own ends are -- the "interior boundaries are whole days by
    # construction" premise the old clip rested on was false for gaps as well.
    rows = _hourly_rows("2026-03-02 00:00", "2026-03-04 16:00") + _hourly_rows(
        "2026-03-07 14:00", "2026-03-10 00:00"
    )
    features_df, _ = classical.sweep_windows(
        _epochs(rows), length=1, step_size=1, signal_column="enmo", max_gap_days=0
    )
    assert _starts(features_df) == ["2026-03-02", "2026-03-03", "2026-03-08", "2026-03-09"]


def test_a_window_longer_than_a_blocks_complete_days_is_not_placed():
    # Each ~49 h deployment holds exactly one complete day, so no two-day
    # window fits inside either block's complete-day range. Under the old
    # clip, both blocks emitted two-day windows built from a whole day plus a
    # partial one.
    features_df, qc_df = classical.sweep_windows(
        _two_deployments(), length=2, step_size=1, signal_column="enmo", max_gap_days=0
    )
    assert features_df.empty and qc_df.empty


def test_per_block_clip_keeps_the_classical_grid_inside_the_dl_grid():
    epochs = _two_deployments()
    features_df, _ = classical.sweep_windows(
        epochs, length=1, step_size=1, signal_column="enmo", max_gap_days=0
    )
    dl = _dl_windows(epochs, length=1, step_size=1, max_gap_days=0)
    # The DL grid keeps every partial day; the classical grid is the
    # strict subset of it that survives the clip.
    assert set(_starts(features_df)) < set(_starts(dl))


# --- DST / local-clock QC ----------------------------------------------------


def test_no_timezone_reports_the_dst_check_as_not_run():
    # `None` must not look like "checked and clean": timezone is null, and
    # dst_affected is False only because nothing was checked.
    _, qc_df = classical.sweep_windows(
        _clean_epochs(n_days=7), length=7, step_size=7, signal_column="enmo"
    , max_gap_days=0)
    assert qc_df["timezone"].isna().all()
    assert not qc_df["dst_affected"].any()
    assert (qc_df["n_dst_transition_days"] == 0).all()
    assert bool(qc_df.iloc[0]["qc_pass"]) is True


def test_window_clear_of_a_transition_passes_with_a_timezone_set():
    epochs = _clean_epochs(n_days=7, start="2026-07-01")  # BST throughout
    _, qc_df = classical.sweep_windows(
        epochs, length=7, step_size=7, signal_column="enmo", timezone="Europe/London"
    , max_gap_days=0)
    assert (qc_df["timezone"] == "Europe/London").all()
    assert not qc_df["dst_affected"].any()
    assert bool(qc_df.iloc[0]["qc_pass"]) is True
    assert qc_df.iloc[0]["qc_fail_reasons"] == ""


def test_window_containing_a_dst_transition_fails_qc_but_keeps_its_values():
    # The policy: compute + flag + exclude. A DST window is *computable*, so
    # NaN-ing it would destroy the transparency the flag exists to provide --
    # only qc_pass says to keep it out of primary circadian analysis.
    epochs = _clean_epochs(n_days=7, start="2026-03-26")  # spans 29 March
    features_df, qc_df = classical.sweep_windows(
        epochs, length=7, step_size=7, signal_column="enmo", timezone="Europe/London"
    , max_gap_days=0)

    row, qc_row = features_df.iloc[0], qc_df.iloc[0]
    assert bool(qc_row["dst_affected"]) is True
    assert int(qc_row["n_dst_transition_days"]) == 1
    assert bool(qc_row["qc_pass"]) is False
    assert qc_row["qc_fail_reasons"] == classical.QC_REASON_DST_TRANSITION
    # ...and the values are still there.
    assert row[_CIRCADIAN_COLUMNS].notna().all()


def test_dst_reason_is_reported_alongside_a_blocking_reason():
    # Both kinds of failure can fire at once; qc_fail_reasons must name both,
    # and the blocking one still wins on whether the columns are computed.
    epochs = _epochs_with_invalid_days(
        n_valid_days=2, n_invalid_days=5, start="2026-03-26"
    )
    features_df, qc_df = classical.sweep_windows(
        epochs,
        length=7,
        step_size=7,
        signal_column="enmo",
        min_valid_days_per_window=5,
        timezone="Europe/London",
        max_gap_days=0,
    )

    reasons = qc_df.iloc[0]["qc_fail_reasons"].split(",")
    assert classical.QC_REASON_INSUFFICIENT_VALID_DAYS in reasons
    assert classical.QC_REASON_DST_TRANSITION in reasons
    assert features_df.iloc[0][_CIRCADIAN_COLUMNS].isna().all()


def test_dst_transition_only_affects_the_windows_that_contain_it():
    # The cost of the policy, made concrete: with a 1-day stride the single
    # transition day sits inside `length` consecutive windows, not one.
    epochs = _clean_epochs(n_days=14, start="2026-03-23")  # 29 March is day 7
    _, qc_df = classical.sweep_windows(
        epochs, length=5, step_size=1, signal_column="enmo",
        min_valid_days_per_window=5, timezone="Europe/London",
        max_gap_days=0,
    )
    assert int(qc_df["dst_affected"].sum()) == 5
    assert qc_df["qc_pass"].sum() == len(qc_df) - 5


def test_unknown_timezone_raises_rather_than_skipping_the_check():
    with pytest.raises(ZoneInfoNotFoundError):
        classical.sweep_windows(
            _clean_epochs(n_days=7), length=7, step_size=7,
            signal_column="enmo", timezone="Europe/Atlantis",
            max_gap_days=0,
        )


# --- cosinor variants + transform, at the sweep level ------------------------


def test_the_enmo_transform_is_refused_on_a_count_signal():
    # GGIR's log(mg + 1) is a rule for ENMO in g. On a step
    # count it is log(1000x + 1), a log with a 6.9-unit cliff at zero that no
    # reference uses, and it moved the acrophase by over an hour in a fifth of
    # synthetic-AoU windows. The default is therefore refused off ENMO, and
    # the count analogue has its own name so the row says which ran.
    rows = []
    for date in pd.date_range("2026-01-01", periods=9, freq="D"):
        rows += [(date + pd.Timedelta(h, "h"), True, 300.0 if 8 <= h < 20 else 5.0) for h in range(24)]
    epochs = _epochs(rows, signal_column="steps")
    # The module itself, not the shim, which supplies the matching transform.
    sweep = _classical_module.sweep_windows
    with pytest.raises(ValueError, match="refused on signal_column 'steps'"):
        sweep(
            epochs, length=7, step_size=1, signal_column="steps", max_gap_days=0,
            cosinor_transform="log_mg_plus_1", **_BASELINE,
        )
    features_df, _ = sweep(
        epochs, length=7, step_size=1, signal_column="steps", max_gap_days=0,
        cosinor_transform="log1p", **_BASELINE,
    )
    assert (features_df["cosinor_transform"] == "log1p").all()
    with pytest.raises(ValueError, match="refused on signal_column 'enmo'"):
        sweep(
            _clean_epochs(), length=7, step_size=1, signal_column="enmo", max_gap_days=0,
            cosinor_transform="log1p", **_BASELINE,
        )


def test_cosinor_transform_is_recorded_per_row():
    features_df, _ = classical.sweep_windows(
        _clean_epochs(n_days=7), length=7, step_size=7, signal_column="enmo"
    , max_gap_days=0)
    assert (features_df["cosinor_transform"] == "log_mg_plus_1").all()


def test_cosinor_transform_is_required_not_defaulted():
    # A package default of ENMO's rule, which the sweep refuses on every other
    # column, would make the documented public entry point raise for `steps`
    # unless a caller overrode a *default*. Required, like the three value
    # parameters `_BASELINE` pins; the module itself, not the shim, which
    # supplies one.
    with pytest.raises(TypeError, match="cosinor_transform"):
        _classical_module.sweep_windows(
            _clean_epochs(n_days=7), length=7, step_size=7, signal_column="enmo",
            max_gap_days=0, **_BASELINE,
        )


def test_raw_transform_changes_cosinor_but_not_npar_or_descriptive():
    # The transform is cosinor-only, matching GGIR (its g.IVIS receives the
    # un-logged series). NPAR is scale-invariant and descriptive stats stay in
    # g, so neither may move when the transform changes.
    epochs = _clean_epochs(n_days=7)
    logged, _ = classical.sweep_windows(
        epochs, length=7, step_size=7, signal_column="enmo"
    , max_gap_days=0)
    raw, _ = classical.sweep_windows(
        epochs, length=7, step_size=7, signal_column="enmo", cosinor_transform="raw"
    , max_gap_days=0)

    for column in ("IS", "IV", "L5", "M10", "RA", "mean", "sd", "cv"):
        np.testing.assert_allclose(logged[column], raw[column], rtol=1e-12)
    assert logged.iloc[0]["cosinor_series_mesor"] != raw.iloc[0]["cosinor_series_mesor"]
    assert raw.iloc[0]["cosinor_transform"] == "raw"


def test_both_cosinor_variants_are_populated_on_a_passing_window():
    features_df, qc_df = classical.sweep_windows(
        _clean_epochs(n_days=7), length=7, step_size=7, signal_column="enmo"
    , max_gap_days=0)
    assert bool(qc_df.iloc[0]["qc_pass"]) is True
    row = features_df.iloc[0]
    for variant in ("profile", "series"):
        for param in ("mesor", "amplitude", "acrophase_h", "r2"):
            assert not np.isnan(row[f"cosinor_{variant}_{param}"])


# --- session_id on the derived rows ------------------------------------------


def _seven_clean_days(session_ids=None):
    rows = [
        (pd.Timestamp("2026-01-01") + pd.Timedelta(h, "h"), True, 0.01 + 0.001 * (h % 24))
        for h in range(24 * 7)
    ]
    epochs = _epochs(rows)
    if session_ids is not None:
        epochs["session_id"] = pd.array(session_ids, dtype="string")
    return epochs


def test_session_id_reaches_both_derived_tables():
    # sweep builds its frames with pd.DataFrame(rows, columns=...), which emits
    # an all-null column SILENTLY when a declared name is never populated --
    # the opposite failure mode from the canonical producers, and the reason
    # this is pinned rather than assumed.
    features, qc = classical.sweep_windows(
        _seven_clean_days(), signal_column="enmo", length=7, step_size=1
    , max_gap_days=0)
    assert len(features) >= 1
    assert set(features["session_id"]) == {"ses-001"}
    assert set(qc["session_id"]) == {"ses-001"}


def test_a_window_straddling_two_sessions_reduces_to_na():
    n = 24 * 7
    epochs = _seven_clean_days(["ses-001"] * (n // 2) + ["ses-002"] * (n - n // 2))
    features, qc = classical.sweep_windows(
        epochs, signal_column="enmo", length=7, step_size=1
    , max_gap_days=0)
    assert features["session_id"].isna().all()
    assert qc["session_id"].isna().all()


def test_features_and_qc_agree_on_the_session():
    n = 24 * 7
    epochs = _seven_clean_days(["ses-001"] * (n // 2) + ["ses-002"] * (n - n // 2))
    features, qc = classical.sweep_windows(
        epochs, signal_column="enmo", length=7, step_size=1
    , max_gap_days=0)
    pd.testing.assert_series_equal(features["session_id"], qc["session_id"])


# =============================================================================
# The three value parameters. Each decides what a feature value
# MEANS rather than which rows exist, so each is required and undefaulted, and
# each bakes into the feature store's config.json.
# =============================================================================


def _hourly_steps(n_days, *, wear, waking=(7, 22), rate=380, night=8, seed=7):
    """One subject, hourly `steps`, with an explicit wear_flag for every epoch.

    `wear` is a scalar (True / False / pd.NA) applied to every epoch, which is
    what the vendor path actually produces: the AoU participants with
    no HR sensor are <NA> on EVERY row of their record, not on some of them.
    """
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2022-01-01", periods=24 * n_days, freq="h")
    hour = ts.hour.to_numpy()
    awake = (hour >= waking[0]) & (hour <= waking[1])
    steps = np.where(awake, rng.poisson(rate, len(ts)), rng.poisson(night, len(ts)))
    rows = [(t, wear, float(v)) for t, v in zip(ts, steps)]
    frame = _epochs(rows, source="aou", signal_column="steps")
    # The schema declares `wear_flag` nullable, and `_epochs` builds it from a
    # plain list -- which lands as numpy `bool` when every value is True. Tests
    # below assign pd.NA into it, so pin the declared dtype here rather than
    # letting pandas upcast (and warn) at the assignment.
    frame["wear_flag"] = frame["wear_flag"].astype("boolean")
    return frame


def test_the_three_value_parameters_are_required():
    """No default, for the reason `max_gap_days` has none: each decides what a
    value means, and a default is how such a choice reaches a cohort-scale
    store without anyone making it. Asserted against the real function, since
    this module's `classical` shim supplies them for every other test."""
    epochs = _hourly_steps(8, wear=True)
    common = dict(length=7, step_size=1, signal_column="steps", max_gap_days=1)
    for omitted in ("descriptive_gate", "hourly_wear_rule", "max_signal_value"):
        kwargs = {**common, **_BASELINE}
        del kwargs[omitted]
        with pytest.raises(TypeError, match=omitted):
            _classical_module.sweep_windows(epochs, **kwargs)


def test_an_unknown_gate_or_rule_is_refused_by_name():
    epochs = _hourly_steps(8, wear=True)
    with pytest.raises(ValueError, match="unknown descriptive_gate"):
        classical.sweep_windows(
            epochs, length=7, step_size=1, signal_column="steps",
            max_gap_days=1, descriptive_gate="wear",  # near-miss for "worn"
        )
    with pytest.raises(ValueError, match="unknown hourly_wear_rule"):
        classical.sweep_windows(
            epochs, length=7, step_size=1, signal_column="steps",
            max_gap_days=1, hourly_wear_rule="hr_or_steps",  # the AoU spelling
        )
    with pytest.raises(ValueError, match="max_signal_value must be finite"):
        classical.sweep_windows(
            epochs, length=7, step_size=1, signal_column="steps",
            max_gap_days=1, max_signal_value=float("nan"),
        )


# --- the descriptive gate ----------------------------------------------------


def _means(epochs, **kw):
    features, _ = classical.sweep_windows(
        epochs, length=7, step_size=1, signal_column="steps", max_gap_days=1, **kw
    )
    return features


def test_an_undetermined_participant_contributes_nothing_under_worn():
    """The defect, pinned. `wear_flag.fillna(False)` reads the ABSENCE of a
    measurement as a measurement of non-wear, so a participant whose tracker has
    no HR sensor yields an empty mask and NaN in all three columns."""
    features = _means(_hourly_steps(21, wear=pd.NA), descriptive_gate="worn")
    assert len(features) == 15
    assert features["mean"].notna().sum() == 0
    assert features[["mean", "sd", "cv"]].isna().all().all()


def test_observed_gives_the_same_answer_as_a_peer_with_identical_data():
    """The fix, and the strongest statement of it: two participants whose step
    data is byte-identical and whose ONLY difference is the watch they own must
    get the same feature values."""
    na_participant = _hourly_steps(21, wear=pd.NA)
    hr_participant = _hourly_steps(21, wear=True)
    assert na_participant["steps"].equals(hr_participant["steps"])

    observed = _means(na_participant, descriptive_gate="observed")
    peer = _means(hr_participant, descriptive_gate="worn")

    assert observed["mean"].notna().sum() == len(observed) == 15
    for column in ("mean", "sd", "cv"):
        pd.testing.assert_series_equal(
            observed[column], peer[column], check_names=False
        )


def test_observed_is_not_ignore_wear_a_measured_false_still_excludes():
    """`fillna(True)` is "not positively reported as non-wear", not "assume
    worn". A measured False is the one state that IS a measurement, so it must
    still be excluded -- otherwise a charging hour logged as zero steps would be
    counted as genuine inactivity."""
    epochs = _hourly_steps(21, wear=True)
    # Silence half the record as measured non-wear, at a distinctive value.
    off = epochs["timestamp"].dt.hour < 12
    epochs.loc[off, "wear_flag"] = False
    epochs.loc[off, "steps"] = 99_999.0

    features = _means(epochs, descriptive_gate="observed")
    assert features["mean"].notna().all()
    # If the False rows leaked in, every mean would be dragged toward 99,999.
    assert features["mean"].max() < 1_000


def test_observed_still_needs_a_value_to_average():
    """The other half of the conjunction: an epoch with an undetermined flag AND
    no reading has nothing to contribute, and must not be counted as a zero."""
    epochs = _hourly_steps(21, wear=pd.NA)
    epochs["steps"] = np.nan
    features = _means(epochs, descriptive_gate="observed")
    assert features["mean"].isna().all()


def test_the_descriptive_gate_does_not_touch_the_circadian_family():
    """The two routes are separate by design: a cosinor fit genuinely does need
    the device to have been on the wrist overnight, so relaxing the descriptive
    gate must not silently populate circadian columns."""
    epochs = _hourly_steps(21, wear=pd.NA)
    worn, qc_worn = classical.sweep_windows(
        epochs, length=7, step_size=1, signal_column="steps", max_gap_days=1,
        descriptive_gate="worn",
    )
    observed, qc_observed = classical.sweep_windows(
        epochs, length=7, step_size=1, signal_column="steps", max_gap_days=1,
        descriptive_gate="observed",
    )
    pd.testing.assert_frame_equal(worn[_CIRCADIAN_COLUMNS], observed[_CIRCADIAN_COLUMNS])
    pd.testing.assert_frame_equal(qc_worn, qc_observed)


# --- the hourly wear rule, and its guard -------------------------------------


def _valid_days(epochs, **kw):
    _f, qc = classical.sweep_windows(
        epochs, length=7, step_size=1, signal_column="steps", max_gap_days=1, **kw
    )
    return qc


def test_flag_or_signal_recovers_hours_for_a_partly_determined_participant():
    """A device that reports HR most of the time, with some
    hours undetermined. A stepping hour is additional evidence about an hour
    already partly observed, so it is legitimate to count it."""
    epochs = _hourly_steps(21, wear=True)
    # Ten waking hours: the sensor dropped out, but the step counter kept
    # working. 24 - 10 = 14 determined hours, below min_valid_hours_per_day=16,
    # so under "flag" these are not merely fewer hours -- they are invalid DAYS.
    gaps = epochs["timestamp"].dt.hour.isin(range(9, 19))
    epochs.loc[gaps, "wear_flag"] = pd.NA

    flag = _valid_days(epochs, hourly_wear_rule="flag")
    rescued = _valid_days(epochs, hourly_wear_rule="flag_or_signal")
    assert rescued["n_valid_hours"].sum() > flag["n_valid_hours"].sum()
    assert rescued["n_valid_days"].sum() > flag["n_valid_days"].sum()


def test_the_guard_refuses_to_reconstruct_a_participant_with_no_determined_wear():
    """🛑 The guard. For a participant whose device NEVER reported wear, steps
    are the only evidence -- so the rule would reconstruct their waking day,
    discard their night, and turn signal_mean into a mean conditional on
    activity. Measured: the reported mean stays ~380 while the true 24 h mean
    falls from 253 to 173 as the waking day shortens. So it must not fire."""
    epochs = _hourly_steps(21, wear=pd.NA)
    flag = _valid_days(epochs, hourly_wear_rule="flag")
    guarded = _valid_days(epochs, hourly_wear_rule="flag_or_signal")
    pd.testing.assert_frame_equal(flag, guarded)
    assert guarded["n_valid_hours"].sum() == 0


def test_the_guard_reads_the_whole_record_not_the_window():
    """Whether a device can report wear at all is a property of the PARTICIPANT.
    One determined epoch anywhere in the record is enough to enable the rule, so
    it cannot flip between one window and the next."""
    epochs = _hourly_steps(21, wear=pd.NA)
    epochs.loc[epochs.index[-1], "wear_flag"] = True  # a single determined hour

    enabled = _valid_days(epochs, hourly_wear_rule="flag_or_signal")
    assert enabled["n_valid_hours"].sum() > 0


def test_the_sweep_may_be_more_permissive_than_the_canonical_table():
    """The canonical `daily` table is PINNED to "flag", so the sweep can adopt a
    more permissive hourly rule without the store being rebuilt. This asserts
    the pin: `build_daily_table` is unmoved by a parameter the sweep honours."""
    from riseup.preprocessing.tables import daily as daily_table

    epochs = _hourly_steps(21, wear=True)
    gaps = epochs["timestamp"].dt.hour.isin(range(9, 19))
    epochs.loc[gaps, "wear_flag"] = pd.NA

    table = daily_table.build_daily_table(epochs)
    assert _valid_days(epochs, hourly_wear_rule="flag_or_signal")[
        "n_valid_days"
    ].sum() > _valid_days(epochs, hourly_wear_rule="flag")["n_valid_days"].sum()
    # ... and the canonical table matches the pinned rule, not the sweep's.
    after = daily_table.build_daily_table(epochs)
    pd.testing.assert_frame_equal(table, after)
    assert table["is_valid_day"].sum() == 0


# --- the plausibility bound --------------------------------------------------


def _spiked(n_days=28, at=24 * 14 + 12, value=500_000.0):
    epochs = _hourly_steps(n_days, wear=True)
    epochs.loc[epochs.index[at], "steps"] = value
    return epochs


def test_one_artefact_hour_contaminates_seven_windows_when_unbounded():
    """The measurement, pinned as the thing being fixed. `qc_pass` cannot flag
    it: qc_pass answers "were the circadian columns computable", which has
    nothing to do with whether a value is physically possible."""
    clean = _means(_hourly_steps(28, wear=True), max_signal_value=None)
    dirty = _means(_spiked(), max_signal_value=None)

    moved = ~np.isclose(clean["mean"], dirty["mean"])
    assert moved.sum() == 7
    assert (dirty.loc[moved, "mean"] / clean.loc[moved, "mean"] > 10).all()

    _f, qc = classical.sweep_windows(
        _spiked(), length=7, step_size=1, signal_column="steps",
        max_gap_days=1, max_signal_value=None,
    )
    assert qc["qc_pass"].all()
    assert (qc["n_epochs_implausible"] == 0).all()


def test_the_bound_restores_the_clean_value_and_says_it_did():
    clean = _means(_hourly_steps(28, wear=True), max_signal_value=None)
    bounded = _means(_spiked(), max_signal_value=15_000.0)

    # EXACTLY the frame you get by handing the sweep the same record with that
    # one reading already absent -- which is the precise claim: the value is
    # nulled, and nothing else about the window changes.
    nulled = _hourly_steps(28, wear=True)
    nulled.loc[nulled.index[24 * 14 + 12], "steps"] = np.nan
    pd.testing.assert_frame_equal(bounded, _means(nulled, max_signal_value=None))

    # And it is the artefact that is gone, not the signal: the contaminated run
    # moved the mean by >10x, this one by well under 1 %.
    assert np.allclose(clean["mean"], bounded["mean"], rtol=0.01)

    _f, qc = classical.sweep_windows(
        _spiked(), length=7, step_size=1, signal_column="steps",
        max_gap_days=1, max_signal_value=15_000.0,
    )
    assert (qc["n_epochs_implausible"] > 0).sum() == 7
    assert qc["n_epochs_implausible"].max() == 1
    # Removing an artefact is not a window FAILING -- qc_pass keeps its meaning.
    assert qc["qc_pass"].all()


def test_the_bound_reaches_the_circadian_route_too():
    """Applied once, before the hourly summary, so both routes see the same
    values -- otherwise a cosinor fit and a mean would disagree about what the
    signal was."""
    spiked = _spiked()
    unbounded, _ = classical.sweep_windows(
        spiked, length=7, step_size=1, signal_column="steps",
        max_gap_days=1, max_signal_value=None,
    )
    bounded, _ = classical.sweep_windows(
        spiked, length=7, step_size=1, signal_column="steps",
        max_gap_days=1, max_signal_value=15_000.0,
    )
    assert not np.allclose(
        unbounded["M10"].to_numpy(), bounded["M10"].to_numpy(), equal_nan=True
    )


def test_a_bounded_epoch_is_nulled_not_dropped():
    """The hour still exists, so coverage denominators keep counting it: an
    artefact is a failed measurement, not an absent one."""
    _f, unbounded = classical.sweep_windows(
        _spiked(), length=7, step_size=1, signal_column="steps",
        max_gap_days=1, max_signal_value=None,
    )
    _f, bounded = classical.sweep_windows(
        _spiked(), length=7, step_size=1, signal_column="steps",
        max_gap_days=1, max_signal_value=15_000.0,
    )
    pd.testing.assert_series_equal(
        unbounded["n_hours_total"], bounded["n_hours_total"]
    )
    pd.testing.assert_series_equal(unbounded["n_days_total"], bounded["n_days_total"])


def test_no_bound_reports_zero_rather_than_null():
    """"No epoch exceeded a bound that did not exist" is true, so the column is
    0 rather than NaN -- an int64 column with a real zero, not a missing value."""
    _f, qc = classical.sweep_windows(
        _hourly_steps(10, wear=True), length=7, step_size=1,
        signal_column="steps", max_gap_days=1, max_signal_value=None,
    )
    assert qc["n_epochs_implausible"].dtype == "int64"
    assert (qc["n_epochs_implausible"] == 0).all()


def test_flag_or_signal_is_refused_on_a_continuous_signal():
    """🛑 `flag_or_signal` reads `signal > 0` as
    "the wrist moved", which is true of a count and false of a continuous
    channel: hr_avg is non-zero on every hour with a reading, so the rule would
    flip every measured non-wear hour to worn. tables/daily.py deliberately does
    not infer this from the column name; the sweep decides, by a declared set."""
    epochs = _hourly_steps(21, wear=True)
    epochs["hr_avg"] = 70.0
    assert "hr_avg" not in classical.COUNT_LIKE_SIGNALS
    with pytest.raises(ValueError, match="COUNT_LIKE_SIGNALS"):
        classical.sweep_windows(
            epochs, length=7, step_size=1, signal_column="hr_avg", max_gap_days=1,
            descriptive_gate="observed", hourly_wear_rule="flag_or_signal",
            max_signal_value=None,
        )
    # The same column under "flag" is fine, and "steps" under either rule is fine.
    classical.sweep_windows(
        epochs, length=7, step_size=1, signal_column="hr_avg", max_gap_days=1,
        descriptive_gate="observed", hourly_wear_rule="flag", max_signal_value=None,
    )
    for signal in classical.COUNT_LIKE_SIGNALS:
        assert signal in epochs.columns


def test_mad_is_refused_as_a_windowed_signal():
    """MAD is a deviation about each epoch's own mean: a window's mean/sd/cv of it
    is a different, smaller quantity under the same name."""
    epochs = _hourly_steps(21, wear=True)
    epochs["mad"] = 0.01
    from riseup.preprocessing import schema

    assert "mad" in schema.NON_AGGREGABLE_SIGNALS
    with pytest.raises(ValueError, match="NON_AGGREGABLE_SIGNALS"):
        classical.sweep_windows(
            epochs, length=7, step_size=1, signal_column="mad", max_gap_days=1,
            descriptive_gate="observed", hourly_wear_rule="flag", max_signal_value=None,
        )


@pytest.mark.parametrize("max_gap_days", [0, 1, 3])
def test_place_windows_counts_exactly_the_rows_the_sweep_writes(max_gap_days):
    """The gap-budget preview must agree with the sweep, row for row."""
    epochs = _hourly_steps(30, wear=True)
    # A 2-day hole: bridged at a budget of 3, a break at 0 and 1.
    hole = (epochs["timestamp"] >= "2022-01-10") & (epochs["timestamp"] < "2022-01-12")
    epochs = epochs[~hole].reset_index(drop=True)
    placed = classical.place_windows(
        epochs, epoch_length_s=3600, length=7, step_size=1, max_gap_days=max_gap_days,
        respect_sessions=True,
    )
    features, _ = classical.sweep_windows(
        epochs, length=7, step_size=1, signal_column="steps", max_gap_days=max_gap_days,
        descriptive_gate="observed", hourly_wear_rule="flag", max_signal_value=None,
    )
    assert len(placed) == len(features)
    assert [s for s, _ in placed] == list(features["window_start"])
    # Bridging the hole places the windows that span it; breaking there does not.
    assert len(placed) == {0: 16, 1: 16, 3: 24}[max_gap_days]  # 3 + 13 apart, 24 bridged


def test_gap_histogram_counts_runs_of_missing_days():
    from riseup.preprocessing.windowing import segments

    days = pd.DataFrame({
        "participant_id": ["a"] * 4 + ["b"] * 2,
        "date": pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-05", "2025-01-07",
                                "2025-01-01", "2025-01-03"]),
    })
    assert segments.gap_histogram(days).to_dict() == {1: 2, 2: 1}


# --- one family per store: cosinor from heart rate, NPAR from steps ------------


def _aou_like_epochs(n_days=10, start="2026-01-05"):
    """Hourly AoU-shaped rows carrying both ``steps`` and ``hr_avg``, with the
    heart rate (and so ``wear_flag``) missing on some nights and one whole day,
    and steps zero at night -- the pattern that gives the two signals different
    valid hours."""
    rng = np.random.default_rng(11)
    dates = pd.date_range(start, periods=n_days, freq="D")
    rows = []
    for d, date in enumerate(dates):
        for hour in range(24):
            ts = date + pd.Timedelta(hour, "h")
            night = hour < 7
            hr_missing = d == 4 or (night and d % 3 == 0)
            hr = np.nan if hr_missing else 60 + 15 * np.cos(2 * np.pi * (hour + 0.5 - 16) / 24) + rng.normal(0, 2)
            steps = 0.0 if night else float(rng.integers(0, 900))
            rows.append((ts, not hr_missing, hr, steps))
    df = _epochs([(t, w, h) for t, w, h, _ in rows], signal_column="hr_avg", source="aou_fitbit")
    df["steps"] = [s for *_, s in rows]
    return df


def test_two_signal_stores_of_one_recording_share_every_window_key():
    # A study may take some columns from an `hr_avg` sweep and others from a
    # `steps` sweep. That join is sound only if the
    # two sweeps place the same windows -- placement comes from the epochs'
    # timestamps, never from the signal -- while each keeps its own QC, since
    # which hours are valid does depend on the signal.
    epochs = _aou_like_epochs()
    common = dict(length=7, step_size=1, max_gap_days=1)
    hr_f, hr_q = classical.sweep_windows(epochs, signal_column="hr_avg", **common)
    st_f, st_q = classical.sweep_windows(
        epochs, signal_column="steps", hourly_wear_rule="flag_or_signal", **common
    )
    key = ["participant_id", "window_start", "window_end"]
    assert len(hr_f) > 0
    pd.testing.assert_frame_equal(hr_f[key].reset_index(drop=True), st_f[key].reset_index(drop=True))
    pd.testing.assert_frame_equal(hr_q[key].reset_index(drop=True), st_q[key].reset_index(drop=True))
    # Each family's own QC: the steps rule also counts an hour with no heart
    # rate as worn when steps were recorded in it (day 4's daytime), so the
    # valid-hour counts differ between the two stores on the same window.
    assert not hr_q["n_valid_hours"].equals(st_q["n_valid_hours"])


# --- a window's rows, found by position ---------------------------------------


def _swept_state(monkeypatch, epochs, **kwargs):
    """The `_SweepState` that `sweep_windows` builds for `epochs`, caught at its first window."""
    states = []
    window_row = _classical_module._window_row

    def spy(state, window_start, window_end):
        states.append(state)
        return window_row(state, window_start, window_end)

    monkeypatch.setattr(_classical_module, "_window_row", spy)
    classical.sweep_windows(epochs, **kwargs)
    assert states, "the sweep placed no window, so it built no state"
    return states[0]


def _gapped_epochs_with_undated_rows():
    """Hourly steps from 10:00 on 1 January to 18:00 on 10 January, with no rows
    on 5-6 January, two rows with no timestamp, two values above the bound, and
    the rows shuffled, so the sweep has to sort them."""
    hours = pd.date_range("2026-01-01 10:00", "2026-01-10 18:00", freq="h")
    hours = hours[(hours < pd.Timestamp("2026-01-05")) | (hours >= pd.Timestamp("2026-01-07"))]
    rng = np.random.default_rng(7)
    rows = [(ts, True, float(rng.integers(0, 900))) for ts in hours]
    rows[30] = (rows[30][0], True, 20_000.0)
    rows[-5] = (rows[-5][0], True, 50_000.0)
    rows += [(pd.NaT, True, 10.0), (pd.NaT, False, 20.0)]
    epochs = _epochs(rows, signal_column="steps", source="aou_fitbit")
    return epochs.iloc[rng.permutation(len(epochs))].reset_index(drop=True)


def test_a_windows_rows_are_the_rows_its_bounds_select(monkeypatch):
    """The slice `_window_row` reads is the frame the comparison with the
    window's bounds selects: same rows, same order, same dtypes, the same
    implausible count. At the recording's edges, in an empty window, over the
    gap, at bounds off the hour, and with undated rows, which no window holds."""
    state = _swept_state(
        monkeypatch, _gapped_epochs_with_undated_rows(),
        length=3, step_size=1, signal_column="steps", hourly_wear_rule="flag_or_signal",
        max_signal_value=15_000.0, max_gap_days=2,
    )
    assert int(state.epochs["timestamp"].isna().sum()) == 2
    assert int(state.implausible_at.sum()) == 2

    day, hour = pd.Timedelta(1, "D"), pd.Timedelta(1, "h")
    midnight = pd.Timestamp("2026-01-01")
    first, last = state.dated_timestamps.iloc[0], state.dated_timestamps.iloc[-1]
    windows = [
        (midnight - 3 * day, midnight - day),  # wholly before the recording: empty
        (midnight, midnight + 3 * day),  # opens before the first row
        (first, first + hour),  # the first row alone
        (midnight + 3 * day, midnight + 7 * day),  # across the gap
        (midnight + 4 * day, midnight + 6 * day),  # inside the gap: empty
        (last, last + hour),  # the last row alone
        (midnight + 8 * day, midnight + 12 * day),  # runs past the last row
        (midnight + 12 * day, midnight + 14 * day),  # wholly after: empty
        (midnight + 2 * day, midnight + 2 * day),  # no length: empty
        (midnight + pd.Timedelta(30 * 61, "min"), midnight + pd.Timedelta(30 * 81, "min")),  # off the hour
        *[(start, start + 3 * day) for start in pd.date_range(midnight, periods=11)],  # each day's window
    ]
    for window_start, window_end in windows:
        selected = (state.epochs["timestamp"] >= window_start) & (state.epochs["timestamp"] < window_end)
        rows = _classical_module._window_rows(state, window_start, window_end)
        pd.testing.assert_frame_equal(
            state.epochs.iloc[rows], state.epochs.loc[selected], check_exact=True
        )
        assert int(state.implausible_at.iloc[rows].sum()) == int(state.implausible_at.loc[selected].sum())
