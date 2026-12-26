"""``extract_canonical_tables`` and ``extract_subject_features``.

The per-participant assembly and the raw-accelerometer sweep, each defined once
for every raw-sensor runner. The computations they call are tested where they
live; what is pinned here is the wiring -- what is forwarded, what is pinned, and
that the pinned rules cannot drift.
"""

import warnings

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
        participant_id="sub-001", dataset="axivity",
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
        {"min_wear_fraction_per_hour": 0.5, "min_valid_hours_per_day": 16},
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


def test_signal_column_is_deprecated_and_reaches_no_table(monkeypatch):
    # Under the daily table's pinned wear_rule="flag" no table depends on a signal, so the parameter is warned of
    # and not passed on: any name, a column of text or none, gives the same tables. A block of undetermined
    # wear_flag is what a signal rule would read.
    epochs = _daily_epochs(4)
    epochs.loc[epochs["timestamp"].dt.hour.isin(range(9, 19)), "wear_flag"] = pd.NA
    assert epochs["enmo"].notna().all() and epochs["steps"].isna().all()
    monkeypatch.setattr(sensors_extraction, "extract_epochs",
                        lambda *a, **k: {"epochs": epochs, "nightly": None, "provenance": {}})
    monkeypatch.setattr(sensors_extraction.features_sleep, "aggregate_sleep_episodes", lambda *a: None)

    def _daily(**given):
        return sensors_extraction.extract_canonical_tables(
            "root", "sub-001", participant_id="sub-001", dataset="axivity",
            min_wear_fraction_per_hour=0.5, min_valid_hours_per_day=10, aggregate_to=None, **given,
        )["daily"]

    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        without = _daily()
    assert len(without) == 4
    for column in ("enmo", "steps", "source", "absent"):
        with pytest.warns(FutureWarning, match="extract_canonical_tables: signal_column is deprecated") as record:
            pd.testing.assert_frame_equal(_daily(signal_column=column), without)
        # One warning, the entry point's, pointed at its caller: the daily table is not given it.
        assert [w.filename for w in record if w.category is FutureWarning] == [__file__]


def _refused_before_reading(**settings):
    """Call the entry point with ``settings`` over the defaults, where reading a recording fails the test."""
    def _never(*args, **kwargs):
        raise AssertionError("extract_epochs ran")

    defaults = dict(participant_id="sub-001", dataset="axivity", min_wear_fraction_per_hour=0.5,
                    min_valid_hours_per_day=16, aggregate_to=3600)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sensors_extraction, "extract_epochs", _never)
        return sensors_extraction.extract_canonical_tables("nowhere", "sub-001", **{**defaults, **settings})


@pytest.mark.parametrize(
    ("settings", "refusal"),
    [
        ({"aggregate_to": 7200}, "^aggregate_to must be one of"),
        ({"aggregate_to": 30}, "^aggregate_to must be one of"),
        ({"aggregate_to": 60}, r"^aggregate_to equals the source resolution \(60s\)"),
        ({"aggregate_to": 60, "epoch_length_s": 60}, "equals the source resolution"),
        ({"aggregate_to": 300, "epoch_length_s": 60}, None),
        ({"aggregate_to": 900, "epoch_length_s": 30}, None),
        ({"min_wear_fraction_per_hour": 1.5}, "min_wear_fraction_per_hour must be a share from 0 to 1"),
        ({"min_wear_fraction_per_hour": -0.1, "aggregate_to": None}, "min_wear_fraction_per_hour must be a share from 0 to 1"),
        ({"min_wear_fraction_per_hour": float("nan"), "aggregate_to": None}, "min_wear_fraction_per_hour"),
    ],
)
def test_the_tables_settings_are_refused_before_anything_is_read(settings, refusal):
    """``aggregate_to`` against the epoch length extract_epochs will use (60 s by default), and the hour rule's
    share also without ``aggregate_to``, since the daily table reads it: refused before a recording is read, not
    after every session has been processed. An allowed pair reaches extract_epochs."""
    if refusal is None:
        with pytest.raises(AssertionError, match="extract_epochs ran"):
            _refused_before_reading(**settings)
    else:
        with pytest.raises(ValueError, match=refusal):
            _refused_before_reading(**settings)


@pytest.mark.parametrize("fraction", [None, "0.5", True, False])
def test_a_wear_share_that_is_not_a_number_or_is_a_flag_is_refused_before_anything_is_read(fraction):
    """The one share check (``tables.epochs.check_min_valid_fraction``) refuses it in words, where ``None`` met
    Python's own ``float()`` error and ``True`` was read as 1."""
    with pytest.raises(TypeError, match=r"^min_wear_fraction_per_hour must be a share, got .*: give a number from "
                                        r"0 to 1"):
        _refused_before_reading(min_wear_fraction_per_hour=fraction, aggregate_to=None)


def test_an_epoch_length_extract_epochs_refuses_is_left_to_it():
    """Not compared with ``aggregate_to`` first, so the refusal is extract_epochs' own, about the epoch length."""
    with pytest.raises(AssertionError, match="extract_epochs ran"):
        _refused_before_reading(aggregate_to=3600, epoch_length_s=7)


def test_extract_epochs_default_epoch_length_is_read_from_its_signature():
    import inspect

    default = inspect.signature(sensors_extraction.extract_epochs).parameters["epoch_length_s"].default
    assert sensors_extraction._EXTRACT_EPOCHS_EPOCH_LENGTH_S == default == 60


@pytest.mark.parametrize("hours", [0, -1])
def test_a_minimum_of_zero_valid_hours_is_refused_before_anything_is_read(hours, monkeypatch):
    """``daily`` keeps a row with no wear for each day between two sessions, which would count as
    valid at 0 hours; the refusal comes before a recording is read, not after every session has
    been processed."""
    def _never(*args, **kwargs):
        raise AssertionError("extract_epochs ran")

    monkeypatch.setattr(sensors_extraction, "extract_epochs", _never)
    with pytest.raises(ValueError, match="min_valid_hours_per_day must be above 0 hours"):
        sensors_extraction.extract_canonical_tables(
            "nowhere", "sub-001", participant_id="sub-001", dataset="axivity",
            min_wear_fraction_per_hour=0.5, min_valid_hours_per_day=hours, aggregate_to=None,
        )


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
