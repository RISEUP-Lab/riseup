"""``extract_canonical_tables`` and ``extract_subject_features``.

The per-participant assembly and the raw-accelerometer sweep, each defined once
for every raw-sensor runner. The computations they call are tested where they
live; what is pinned here is the wiring -- what is forwarded, what is pinned, and
that the pinned rules cannot drift.
"""

import pandas as pd
import pytest

from riseup.preprocessing import sensors_extraction
from tests.preprocessing.tables.test_daily import _epochs as _daily_epochs


def test_extract_canonical_tables_forwards_to_extract_epochs_and_assembles(monkeypatch):
    calls = {}

    def _epochs(root, subject_id, **kwargs):
        calls.update(root=root, subject_id=subject_id, **kwargs)
        return {"epochs": "E", "nightly": "N", "provenance": "P"}

    monkeypatch.setattr(sensors_extraction, "extract_epochs", _epochs)
    monkeypatch.setattr(
        sensors_extraction.features_sleep, "aggregate_sleep_episodes",
        lambda epochs, nightly: ("intervals", epochs, nightly),
    )
    monkeypatch.setattr(
        sensors_extraction.daily_table, "build_daily_table",
        lambda epochs, **kwargs: ("daily", epochs, kwargs),
    )
    monkeypatch.setattr(
        sensors_extraction.epoch_table, "aggregate_epochs",
        lambda epochs, **kwargs: ("aggregated", epochs, kwargs),
    )
    common = dict(
        participant_id="sub-001", dataset="axivity", signal_column="enmo",
        min_wear_fraction_per_hour=0.5, min_valid_hours_per_day=16, epoch_length_s=60,
    )

    out = sensors_extraction.extract_canonical_tables("root", "sub-001", aggregate_to=3600, **common)

    assert calls == {
        "root": "root", "subject_id": "sub-001", "participant_id": "sub-001",
        "dataset": "axivity", "epoch_length_s": 60,
    }
    assert out["intervals"] == ("intervals", "E", "N")
    assert out["daily"] == (
        "daily", "E",
        {"signal_column": "enmo", "min_wear_fraction_per_hour": 0.5, "min_valid_hours_per_day": 16},
    )
    # The body's channels over worn minutes, and the
    # coarser wear flag at the build's own hour rule, never a library default.
    assert out["epochs_aggregated"] == (
        "aggregated", "E",
        {"target_epoch_length_s": 3600, "worn_only_means": ("enmo", "hr_avg", "eda_scl_mean"),
         "min_valid_fraction": 0.5},
    )
    assert (out["participant_id"], out["epochs"], out["nightly"], out["provenance"]) == (
        "sub-001", "E", "N", "P"
    )
    assert sensors_extraction.extract_canonical_tables(
        "root", "sub-001", aggregate_to=None, **common
    )["epochs_aggregated"] is None


def test_the_assembled_daily_table_does_not_depend_on_signal_column(monkeypatch):
    # The docstring's claim, at the entry point: under the pinned wear_rule="flag" the column is
    # validated and inert. A block of undetermined wear_flag is what a signal rule would read.
    epochs = _daily_epochs(4)
    epochs.loc[epochs["timestamp"].dt.hour.isin(range(9, 19)), "wear_flag"] = pd.NA
    assert epochs["enmo"].notna().all() and epochs["steps"].isna().all()
    monkeypatch.setattr(sensors_extraction, "extract_epochs",
                        lambda *a, **k: {"epochs": epochs, "nightly": None, "provenance": {}})
    monkeypatch.setattr(sensors_extraction.features_sleep, "aggregate_sleep_episodes", lambda *a: None)

    def _daily(signal_column):
        return sensors_extraction.extract_canonical_tables(
            "root", "sub-001", participant_id="sub-001", dataset="axivity", signal_column=signal_column,
            min_wear_fraction_per_hour=0.5, min_valid_hours_per_day=10, aggregate_to=None,
        )["daily"]

    by_enmo = _daily("enmo")
    assert len(by_enmo) == 4
    pd.testing.assert_frame_equal(by_enmo, _daily("steps"))
    with pytest.raises(ValueError, match="signal_column 'absent' not found"):
        _daily("absent")


def test_the_sweep_applies_the_accelerometer_rules_and_the_recording_zone(monkeypatch):
    seen = {}

    def _classical(epochs, **kwargs):
        seen.update(kwargs, epochs=epochs)
        return {"features": "F", "qc": "Q"}

    monkeypatch.setattr(sensors_extraction, "extract_classical_features", _classical)
    subject = {"epochs": "E", "provenance": {"timezone": "Europe/London"}}

    out = sensors_extraction.extract_subject_features(
        subject, signal_column="enmo", length=5, step_size=1, max_gap_days=0,
        cosinor_transform="log_mg_plus_1", min_wear_fraction_per_hour=0.5,
        min_valid_hours_per_day=16, min_valid_days_per_window=5, min_populated_profile_bins=16,
    )

    assert out == {"features": "F", "qc": "Q"}
    assert seen["epochs"] == "E" and seen["nightly"] is None
    assert seen["timezone"] == "Europe/London" and seen["cosinor_transform"] == "log_mg_plus_1"
    assert {key: seen[key] for key in sensors_extraction.ACCELEROMETER_SWEEP_RULES} == {
        "descriptive_gate": "worn", "hourly_wear_rule": "flag", "max_signal_value": None,
    }


def test_the_accelerometer_rules_cannot_be_edited_in_place():
    with pytest.raises(TypeError):
        sensors_extraction.ACCELEROMETER_SWEEP_RULES["descriptive_gate"] = "observed"
