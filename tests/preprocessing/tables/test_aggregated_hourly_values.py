"""A 3600 s table built by ``extract_canonical_tables`` carries the 60 s table's hourly values.

The coarser table of a raw-sensor store averages the body's channels over
worn minutes and flags an hour worn at the hour rule's share
(``min_wear_fraction_per_hour``), so that ``tables/daily.hourly_summary``
gives the same hourly matrix at either resolution and the classical sweep the
same circadian features.

What is **not** claimed, and pinned here so it stays known: a day's wear time
at 3600 s counts each worn hour as 60 minutes, so a day of partly worn
hours can be valid at one resolution and not the other; and the descriptive
family (``mean``/``sd``/``cv``) averages epochs, not hours, so it differs by
construction.
"""

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing import schema, sensors_extraction
from riseup.preprocessing.tables import daily as daily_table
from riseup.preprocessing.windowing import classical

_CIRCADIAN = [
    "cosinor_profile_mesor", "cosinor_profile_amplitude", "cosinor_profile_acrophase_h",
    "cosinor_profile_r2", "cosinor_series_mesor", "cosinor_series_amplitude",
    "cosinor_series_acrophase_h", "cosinor_series_r2", "IS", "IV", "L5", "L5_onset", "M10",
    "M10_onset", "RA",
]
_SIGNALS = ("enmo", "hr_avg", "eda_scl_mean")


def _recording(n_days=12, seed=3):
    """A 60 s recording with whole-hour non-wear, partly worn hours, and null values."""
    rng = np.random.default_rng(seed)
    timestamp = pd.date_range("2026-03-02", periods=n_days * 1440, freq="60s")
    hour = timestamp.hour.to_numpy() + timestamp.minute.to_numpy() / 60
    minute = timestamp.minute.to_numpy()
    phase = np.cos(2 * np.pi * (hour - 15) / 24)
    enmo = np.clip(0.03 + 0.025 * phase + rng.normal(0, 0.01, len(timestamp)), 0, None)
    hr = 65 + 12 * phase + rng.normal(0, 3, len(timestamp))
    hr[rng.random(len(timestamp)) < 0.05] = np.nan
    scl = 2 + 0.5 * phase + rng.normal(0, 0.1, len(timestamp))
    scl[rng.random(len(timestamp)) < 0.1] = np.nan

    hod = timestamp.hour.to_numpy()
    worn = np.ones(len(timestamp), dtype=bool)
    worn[hod == 2] = False                       # a whole hour off, every night
    worn[(hod == 14) & (minute >= 35)] = False   # 35 of 60 worn: a valid hour
    worn[(hod == 15) & (minute >= 25)] = False   # 25 of 60 worn: not valid
    worn[(hod == 20) & (minute >= 30)] = False   # exactly half: valid at 0.5
    day = (timestamp - timestamp[0]).days.to_numpy()
    worn[(day == 10) & (hod >= 6) & (hod < 13)] = False  # seven hours off: an invalid day
    # Off the wrist the accelerometer still reports: values that would bias an
    # all-minutes mean.
    enmo[~worn] = 0.0
    hr[~worn] = 40.0
    scl[~worn] = 0.1

    frame = pd.DataFrame({
        "participant_id": "sub-001", "session_id": "ses-001", "timestamp": timestamp,
        "epoch_length_s": 60, "enmo": enmo, "mad": 0.01, "steps": np.nan, "hr_avg": hr,
        "temp_avg": 31.0, "eda_scl_mean": scl, "eda_valid_fraction": 1.0, "eda_scr_count": 0.0,
        "eda_scr_amplitude_sum": 0.0, "bvp_quality_mean": 0.9, "n_valid_minutes": pd.NA,
        "wear_flag": worn, "sleep_stage": "wake", "source": "icl_raw",
    }).astype(schema.EPOCH_DTYPES)
    schema.assert_canonical_epochs(frame)
    return frame


def _both_resolutions(monkeypatch, epochs):
    """The 60 s table and the 3600 s table ``extract_canonical_tables`` builds from it."""
    monkeypatch.setattr(sensors_extraction, "extract_epochs",
                        lambda *a, **k: {"epochs": epochs, "nightly": None, "provenance": {}})
    monkeypatch.setattr(sensors_extraction.features_sleep, "aggregate_sleep_episodes", lambda *a: None)
    with pytest.warns(UserWarning, match="dropping a populated 'mad'"):
        out = sensors_extraction.extract_canonical_tables(
            "root", "sub-001", participant_id="sub-001", dataset="axivity", signal_column="enmo",
            min_wear_fraction_per_hour=0.5, min_valid_hours_per_day=16, aggregate_to=3600,
        )
    return out["epochs"], out["epochs_aggregated"]


@pytest.mark.parametrize("signal", _SIGNALS)
def test_a_3600s_table_reproduces_the_60s_hourly_matrix(monkeypatch, signal):
    minute, hourly_table = _both_resolutions(monkeypatch, _recording())
    _first, _last, dates = daily_table.complete_day_range(minute, 60)
    fine = daily_table.hourly_summary(minute, dates, signal, 0.5, wear_rule="flag")
    coarse = daily_table.hourly_summary(hourly_table, dates, signal, 0.5, wear_rule="flag")

    assert fine["is_valid_hour"].tolist() == coarse["is_valid_hour"].tolist()
    assert 0 < (~fine["is_valid_hour"]).sum() < len(fine)  # partly worn hours are in the test
    np.testing.assert_allclose(fine["masked_signal_mean"], coarse["masked_signal_mean"], rtol=1e-12)
    valid = fine["is_valid_hour"].to_numpy()
    np.testing.assert_allclose(fine["signal_mean"][valid], coarse["signal_mean"][valid], rtol=1e-12)
    fine_hours = fine.groupby("date")["is_valid_hour"].sum()
    coarse_hours = coarse.groupby("date")["is_valid_hour"].sum()
    pd.testing.assert_series_equal(fine_hours, coarse_hours)


@pytest.mark.parametrize("signal, transform", [("enmo", "log_mg_plus_1"), ("hr_avg", "raw")])
def test_a_3600s_table_gives_the_60s_circadian_features(monkeypatch, signal, transform):
    minute, hourly_table = _both_resolutions(monkeypatch, _recording())
    kwargs = dict(length=7, step_size=1, signal_column=signal, max_gap_days=0,
                  descriptive_gate="observed", hourly_wear_rule="flag", max_signal_value=None,
                  cosinor_transform=transform)
    fine_features, fine_qc = classical.sweep_windows(minute, **kwargs)
    coarse_features, coarse_qc = classical.sweep_windows(hourly_table, **kwargs)

    assert len(fine_features) == len(coarse_features) > 0
    # Day 10 is invalid at both resolutions, so the windows holding it fail
    # and the others pass: both outcomes are compared.
    assert fine_qc["qc_pass"].any() and not fine_qc["qc_pass"].all()
    for column in ("n_valid_days", "valid_hours_fraction", "n_populated_profile_bins", "qc_pass"):
        assert fine_qc[column].tolist() == coarse_qc[column].tolist(), column
    np.testing.assert_allclose(
        fine_features[_CIRCADIAN].to_numpy(dtype=float),
        coarse_features[_CIRCADIAN].to_numpy(dtype=float),
        rtol=1e-9, atol=1e-12,
    )


def test_a_day_of_partly_worn_hours_can_be_valid_at_3600s_only(monkeypatch):
    """Known and documented: at 3600 s the hour is the unit of wear time, so
    20 hours each worn 45 minutes are 15 h of wear at 60 s (not a valid day at
    16 h) and 20 worn hours at 3600 s (valid). The hourly matrix still agrees."""
    epochs = _recording(n_days=3)
    hod = epochs["timestamp"].dt.hour.to_numpy()
    minute = epochs["timestamp"].dt.minute.to_numpy()
    day = (epochs["timestamp"].dt.normalize() == pd.Timestamp("2026-03-03")).to_numpy()
    worn = epochs["wear_flag"].to_numpy(dtype=bool).copy()
    worn[day] = ~((hod[day] < 4) | (minute[day] >= 45))
    epochs["wear_flag"] = pd.array(worn, dtype="boolean")
    fine, coarse = _both_resolutions(monkeypatch, epochs)
    fine_day = daily_table.build_daily_table(fine, signal_column="enmo").set_index("date")
    coarse_day = daily_table.build_daily_table(coarse, signal_column="enmo").set_index("date")
    target = pd.Timestamp("2026-03-03")
    assert fine_day.loc[target, "wear_minutes"] == 20 * 45
    assert coarse_day.loc[target, "wear_minutes"] == 20 * 60
    assert fine_day.loc[target, "n_valid_hours"] == coarse_day.loc[target, "n_valid_hours"] == 20
    assert not fine_day.loc[target, "is_valid_day"]
    assert coarse_day.loc[target, "is_valid_day"]
