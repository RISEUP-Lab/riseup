"""``io/qc_summary.py`` -- one shape for the per-recording QC record.

Every raw-sensor runner builds its per-recording QC record with
``qc_summary.build_qc_summary`` and writes it through the one writer, so the
records share one shape. These tests pin the shared key set, the builder's
purity, and the one writer.
"""

import json

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing.io import qc_summary


def _provenance(**overrides) -> dict:
    base = {
        "dataset": "axivity",
        "qc": {"n_timestamp_violations": 0, "has_temperature": True},
        "time_axis": "recorded",
        "fs": 100.0,
        "wear_method": "accel_threshold",
        "timezone": "Europe/London",
        "single_timezone_assumed": True,
        "resampling": None,
        "n_sessions": 1,
        "n_sessions_calibrated": 1,
        "n_sessions_calibrated_above_target": 0,
        "n_sessions_without_night": 0,
        "sessions": [{"session_id": None}],
    }
    base.update(overrides)
    return base


def _intervals(flags) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "night_qc_pass": [f == "" for f in flags],
            "night_qc_flags": pd.array(flags, dtype="string"),
        }
    )


def _daily(valid) -> pd.DataFrame:
    return pd.DataFrame({"is_valid_day": np.asarray(valid, dtype=bool)})


def test_the_record_carries_exactly_the_shared_keys_in_order():
    summary = qc_summary.build_qc_summary(
        subject_id="sub-001",
        participant_id="sub-001",
        provenance=_provenance(),
        intervals=_intervals(["", "TSO_TOO_SHORT"]),
        daily=_daily([True, False, True]),
    )
    assert tuple(summary) == qc_summary.QC_SUMMARY_KEYS
    assert summary["sleep_nights"]["n_nights"] == 2
    assert summary["sleep_nights"]["n_nights_qc_fail"] == 1
    assert summary["sleep_nights"]["night_qc_flag_counts"] == {"TSO_TOO_SHORT": 1}
    assert summary["days"] == {"n_days": 3, "n_valid_days": 2}
    # The per-night bounds are recorded once here, not per row.
    assert set(summary["sleep_nights"]["bounds"]) == {
        "min_tso_duration_min", "max_tso_duration_min",
        "min_night_coverage_fraction", "sleep_efficiency_bounds", "min_night_valid_hours",
    }


def test_a_source_whose_nights_no_day_window_found_records_no_bound_on_valid_hours():
    # The All of Us runner records these for nights that are never checked for valid hours, and its
    # records keep the four bounds they have always held.
    assert list(qc_summary.night_qc_bounds()) == [
        "min_tso_duration_min", "max_tso_duration_min",
        "min_night_coverage_fraction", "sleep_efficiency_bounds",
    ]
    assert qc_summary.night_qc_bounds(day_windows=True) == {
        **qc_summary.night_qc_bounds(), "min_night_valid_hours": 16.0}


def test_a_cohort_appends_keys_after_the_shared_ones_and_may_not_shadow_them():
    extra = {"adapter_sessions": [{"SessionCode": "1"}], "sensors": ["accelerometer"]}
    summary = qc_summary.build_qc_summary(
        subject_id="ZZZ_001", participant_id="ZZZ_001", provenance=_provenance(dataset="e4"),
        intervals=_intervals([]), daily=_daily([]), extra=extra,
    )
    assert tuple(summary) == qc_summary.QC_SUMMARY_KEYS + ("adapter_sessions", "sensors")
    assert summary["days"] == {"n_days": 0, "n_valid_days": 0}
    with pytest.raises(ValueError, match="may not redefine"):
        qc_summary.build_qc_summary(
            subject_id="x", participant_id="x", provenance=_provenance(),
            intervals=_intervals([]), daily=_daily([]), extra={"dataset": "other"},
        )


def test_night_qc_flag_counts_is_a_tally_over_comma_joined_codes():
    counts = qc_summary.night_qc_flag_counts(
        _intervals(["", "A,B", "B", pd.NA])
    )
    assert counts == {"A": 1, "B": 2}


def test_the_writer_round_trips_through_json_and_creates_the_directory(tmp_path):
    summary = qc_summary.build_qc_summary(
        subject_id="sub-001", participant_id="sub-001", provenance=_provenance(),
        intervals=_intervals([""]), daily=_daily([True]),
    )
    path = tmp_path / "wearables" / "qc" / "sub-001_qc_summary.json"
    assert qc_summary.write_qc_summary(path, summary) == path
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert tuple(payload) == qc_summary.QC_SUMMARY_KEYS
    assert payload["participant_id"] == "sub-001"


def test_the_builder_is_pure(tmp_path, monkeypatch):
    import builtins
    import pathlib

    real_open, real_path_open = builtins.open, pathlib.Path.open

    def _refuse(*args, **kwargs):
        raise AssertionError("build_qc_summary touched a file")

    monkeypatch.setattr(builtins, "open", _refuse)
    monkeypatch.setattr(pathlib.Path, "open", _refuse)
    try:
        qc_summary.build_qc_summary(
            subject_id="s", participant_id="s", provenance=_provenance(),
            intervals=_intervals([""]), daily=_daily([True]),
        )
    finally:
        monkeypatch.setattr(builtins, "open", real_open)
        monkeypatch.setattr(pathlib.Path, "open", real_path_open)


# --- summarise_modalities ----------------------------------------------------
#
# The roll-up names every field it carries, so a key added to a pipeline's own
# QC report reaches the participant-level view only if it is named here too.
# That allowlist silently dropped `n_breaks`/`break_seconds` when they were
# added; these tests are what would have caught it.


def _session(modality, **report):
    return {"modalities": {modality: report}}


def test_recording_holes_are_summed_across_a_participants_deployments():
    sessions = [
        _session("eda", n_samples=100, n_breaks=2, break_seconds=1800.5),
        _session("eda", n_samples=300, n_breaks=1, break_seconds=90.25),
    ]
    summary = qc_summary.summarise_modalities(sessions)["eda"]
    assert summary["n_breaks"] == 3
    assert summary["break_seconds"] == pytest.approx(1890.75)


def test_holes_are_summed_not_sample_weighted():
    """A hole is precisely where there are no samples to weight by."""
    sessions = [
        _session("bvp", n_samples=1, n_breaks=1, break_seconds=600.0),
        _session("bvp", n_samples=999, n_breaks=0, break_seconds=0.0),
    ]
    summary = qc_summary.summarise_modalities(sessions)["bvp"]
    assert summary["break_seconds"] == 600.0


def test_a_modality_reporting_no_holes_carries_neither_key():
    """Absent, not zero: a pipeline that never measured holes did not find none."""
    summary = qc_summary.summarise_modalities([_session("eda", n_samples=10)])["eda"]
    assert "n_breaks" not in summary
    assert "break_seconds" not in summary


def _eda_rules(n_samples, temperature, slew=0.0):
    return _session("eda", n_samples=n_samples, has_temperature=temperature is not None,
                    rule_fractions={"out_of_range": 0.1, "slew": slew, "temperature": temperature, "missing": 0.0})


def test_rule_3s_share_is_over_the_sessions_it_ran_in_and_the_summary_says_how_many():
    """Two sessions with a temperature, one without: what rule 3 rejected is divided by the two's samples alone."""
    sessions = [_eda_rules(100, 0.5), _eda_rules(300, 0.1, slew=0.2), _eda_rules(600, None)]
    summary = qc_summary.summarise_modalities(sessions)["eda"]
    assert summary["n_sessions"] == 3 and summary["n_sessions_rule_3"] == 2
    assert summary["rule_fractions"]["temperature"] == pytest.approx((50 + 30) / 400)
    # The other rules ran in every session, so theirs are over every sample.
    assert summary["rule_fractions"]["slew"] == pytest.approx(60 / 1000)
    assert summary["rule_fractions"]["out_of_range"] == pytest.approx(0.1)


def test_rule_3_that_ran_in_no_session_has_no_share():
    summary = qc_summary.summarise_modalities([_eda_rules(100, None), _eda_rules(300, None)])["eda"]
    assert summary["rule_fractions"]["temperature"] is None and summary["n_sessions_rule_3"] == 0


def test_the_roll_up_names_each_session_without_samples_and_why():
    sessions = [
        {"session_id": "ses-01", **_session("eda", n_samples=10)},
        {"session_id": "ses-02", **_session("eda", skipped="no file in this session", skipped_reason="no file",
                                            n_samples=0)},
        # A report written before the reason was recorded held no samples, which is all it said.
        {"session_id": "ses-03", **_session("eda", skipped="no samples in this session", n_samples=0)},
    ]
    summary = qc_summary.summarise_modalities(sessions)["eda"]
    assert summary["n_sessions_skipped"] == 2
    assert summary["sessions_skipped"] == {"ses-02": "no file", "ses-03": "no samples"}
    assert summary["every_session_skipped"] is False
    every = qc_summary.summarise_modalities(sessions[1:])["eda"]
    assert every["every_session_skipped"] is True
    none = qc_summary.summarise_modalities(sessions[:1])["eda"]
    assert none["sessions_skipped"] == {} and none["every_session_skipped"] is False


def test_the_sensors_a_participant_lacked_are_read_from_the_two_counts():
    record = {"modalities": {"eda": {"n_sessions": 2, "n_sessions_skipped": 2},
                             "bvp": {"n_sessions": 2, "n_sessions_skipped": 1},
                             "accelerometer": {"n_sessions": 2}}}
    assert qc_summary.sensors_lacking(record) == {"bvp": "some_sessions", "eda": "every_session"}
    assert qc_summary.sensors_lacking({"modalities": {"eda": {"n_sessions": 1, "n_sessions_skipped": 0}}}) == {}
    assert qc_summary.sensors_lacking({}) == {}
    assert qc_summary.sensors_lacking({"modalities": {"eda": {"n_sessions": "2", "n_sessions_skipped": True}}}) == {}


def test_every_field_a_pipeline_reports_reaches_the_roll_up():
    """The allowlist must keep up with both pipelines' own QC reports.

    Catches the failure mode directly: a scalar added to ``eda.epoch_session``
    or ``bvp.epoch_session`` that nobody added here is invisible to any reader
    of the participant-level record.
    """
    scalars = {
        "eda": ("n_samples", "valid_fraction", "analysable_fraction", "n_scr",
                "n_breaks", "break_seconds", "n_samples_unfiltered"),
        "bvp": ("n_samples", "n_peaks", "n_beats_used", "n_implausible_intervals",
                "n_breaks", "break_seconds", "n_peaks_flagged", "n_intervals_across_breaks"),
    }
    for modality, fields in scalars.items():
        report = dict.fromkeys(fields, 1)
        report["n_samples"] = 10
        summary = qc_summary.summarise_modalities([_session(modality, **report)])[modality]
        missing = [f for f in fields if f not in summary]
        assert not missing, f"{modality}: {missing} never reach the participant record"
