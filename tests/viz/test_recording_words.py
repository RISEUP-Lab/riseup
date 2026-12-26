"""The Recording views' words and defaults: devices, the sleep window, Coverage's gap choice,
counts, the channels Signal opens on.

Each judgement is held on the stranger recording (two sessions of an invented
cohort) and on an All of Us-shaped one: no session, a vendor device per row.
"""

from __future__ import annotations

import dataclasses
import pathlib

import pandas as pd
import pytest

from riseup.preprocessing import provenance
from riseup.preprocessing.windowing import classical
from riseup.viz import palette
from riseup.viz import words
from riseup.viz.views import coverage
from riseup.viz.views import features
from riseup.viz.views import qc_record
from riseup.viz.views import recording
from riseup.viz.views import signals
from tests.viz import _fixtures as fx


@pytest.fixture
def root(tmp_path) -> pathlib.Path:
    return fx.write_recording_root(tmp_path / "rec")


@pytest.fixture
def rec(root) -> recording.Recording:
    return recording.load_recording(root, fx.RECORDING_ID, epoch_length_s=3600)


def _no_sessions(rec: recording.Recording) -> recording.Recording:
    """The same record as All of Us holds one: no session, devices named by a vendor's model."""
    epochs = rec.epochs.assign(session_id=pd.NA, source="aou_Charge-5").astype(
        {"session_id": rec.epochs["session_id"].dtype, "source": rec.epochs["source"].dtype}
    )
    return dataclasses.replace(rec, epochs=epochs, sources=("aou_Charge-5",), acronym="aou",
                               deployment_regime="continuous")


# --- counts ----------------------------------------------------------------------------------


def test_a_count_is_said_in_plain_english():
    assert words.plural(1, "day") == "1 day"
    assert words.plural(3, "session") == "3 sessions"
    assert words.plural(0, "day") == "0 days"
    assert words.plural(2, "stretch") == "2 stretches"
    assert words.plural(2, "whole day") == "2 whole days"
    assert words.plural(1_500, "window") == "1,500 windows"


def test_an_irregular_word_gives_its_plural():
    assert words.plural(1, "person", "people") == "1 person"
    assert words.plural(3, "person", "people") == "3 people"
    assert words.plural(0, "person", "people") == "0 people"


def test_a_size_too_small_to_round_reads_under_a_tenth_of_a_mebibyte():
    assert words.size_words(2_000) == words.size_words(2_000, about=True) == "under 0.1 MB"
    assert words.size_words(0) == "under 0.1 MB"
    assert words.size_words(3_000_000) == "3.0 MB"
    assert words.size_words(3_000_000, about=True) == "about 3.0 MB"
    # Decimal, as a file browser counts: 136.5 MiB is 143 MB, and whole megabytes from 10 MB.
    assert words.size_words(136.5 * 1024**2) == "143 MB"
    assert words.size_words(1_400_000_000) == "1.4 GB"
    assert words.size_words(None) == "an unknown amount"


def test_an_example_path_is_written_as_this_machine_writes_one(monkeypatch):
    monkeypatch.setattr(words.os, "name", "posix")
    assert words.example_path("data", "my_labels.csv") == "/data/my_labels.csv"
    monkeypatch.setattr(words.os, "name", "nt")
    assert words.example_path("data", "my_labels.csv") == "C:\\data\\my_labels.csv"


# --- the device, not the source --------------------------------------------------------------


def test_a_device_is_named_by_its_model():
    assert recording.device_words(["mystudy_E4"], "mystudy") == ("E4",)
    assert recording.device_words(["aou_Charge-5", "aou_Sense", "aou_Charge-5"], "aou") == (
        "Charge-5", "Sense")
    assert recording.device_words([f"aou_{provenance.MODEL_UNKNOWN}"], "aou") == (
        "device not recorded",)
    assert recording.device_words(["aou"], "aou") == ("more than one device",)
    # A root that declares no acronym cannot be read back: the source as it is.
    assert recording.device_words(["vendor_x"], None) == ("vendor_x",)


def test_a_channel_names_its_device(rec):
    assert rec.acronym == fx.ACRONYM
    assert rec.devices == ("vendor",)
    assert recording.channel_label("hr_avg", rec.devices) == "Pulse rate (bpm) · vendor"
    assert recording.channel_label("enmo", rec.devices) == "Movement (ENMO, g)"
    aou = _no_sessions(rec)
    assert recording.channel_label("hr_avg", aou.devices) == "Pulse rate (bpm) · Charge-5"


# --- the sleep window ------------------------------------------------------------------------


def test_the_app_says_sleep_window():
    assert palette.SLEEP_EPISODE.label == "Sleep window"
    assert palette.SLEEP_STAGE["awake_in_spt"].label == "Awake during the sleep window"
    assert signals.OVERLAY_SLEEP == "Sleep windows"


# --- Coverage's gap choice -------------------------------------------------------------------


def test_the_gap_choice_is_the_features_panes_and_says_no_jargon():
    assert coverage.GAP_LABEL == features.CONFIG_WORDS["max_gap_days"][0]
    said = " ".join([coverage.GAP_LABEL, coverage.GAP_PLACEHOLDER, coverage.GAP_HELP,
                     coverage.stretches_lane(7), coverage.stretches_lane(0)]).lower()
    for jargon in ("gap budget", "coverage block", "classical windowing", "deep-learning path",
                   "(s)"):
        assert jargon not in said
    assert coverage.gap_words(1) == "1 day" and coverage.gap_words(7) == "7 days"
    assert coverage.stretches_lane(7) == "Stretches (gaps up to 7 days bridged)"


def test_the_summary_counts_sessions_only_where_there_are_some(rec):
    assert "· 2 sessions ·" in coverage.summary_words(coverage.coverage(rec, max_gap_days=None))
    aou = coverage.summary_words(coverage.coverage(_no_sessions(rec), max_gap_days=None))
    assert "session" not in aou and aou.startswith("5 recorded days over ")


# --- Features --------------------------------------------------------------------------------


def test_only_a_count_is_per_epoch():
    assert classical.COUNT_LIKE_SIGNALS == ("steps",)
    assert features.feature_label("mean", {"signal_column": "steps", "epoch_length_s": 3600}) == (
        "Mean (steps per 1 h epoch)")
    assert features.feature_label("mean", {"signal_column": "enmo", "epoch_length_s": 60}) == (
        "Mean (g)")
    assert features.feature_label("sd", {"signal_column": "hr_avg", "epoch_length_s": 3600}) == (
        "Standard deviation (bpm)")


# --- Quality checks --------------------------------------------------------------------------


def test_codes_are_said_in_words():
    assert qc_record.format_value("dataset", "e4") == "Empatica E4"
    assert qc_record.format_value("wear_method", "accel_threshold") == "Movement only (van Hees)"
    assert qc_record.format_value("resampling.backend", "actipy.processing.resample") == (
        "actipy's resampler")
    assert qc_record.format_value("resampling.backend", "riseup.nearest_regrid") == (
        "RISE UP's nearest-neighbour re-grid")
    assert qc_record.format_value("raw_signal_qc.temperature_conversion", "raw * 75 / 256 - 50") == (
        "Axivity's own: reading × 75 / 256 − 50 °C")
    assert qc_record.format_value("peak_method", "neurokit") == "NeuroKit"
    assert qc_record.format_value("sensors", ["accelerometer", "eda"]).startswith("Movement")
    assert qc_record.format_value("resampling.match_tolerance", "1s") == "1 s"
    assert qc_record.key_words("modalities.eda.rule_fractions.slew") == "changing implausibly fast"
    # A code with no words is kept, never guessed at.
    assert qc_record.format_value("peak_method", "brand_new") == "brand_new"


def test_a_recorded_range_is_low_to_high_with_a_minus_sign_never_a_dash():
    """The rails are never said as "−2–1.98438 g", a dash between a negative and a positive number, and six
    digits of a step the device counts in. Each bound is said with its unit, a negative one with a minus
    sign."""
    assert qc_record.format_value("raw_signal_qc.accel_rails_g", [-2.0, 1.984375]) == (
        f"{qc_record.MINUS}2 g to 1.984 g")
    assert qc_record.format_value("raw_signal_qc.accel_rails_g", (-8, 7.99609375)) == (
        f"{qc_record.MINUS}8 g to 7.996 g")
    assert qc_record.format_value("raw_signal_qc.temperature_range_c", [30.0, 40.0]) == "30 °C to 40 °C"
    assert qc_record.format_value("eda_range_us", [0.05, 60.0]) == "0.05 µS to 60 µS"
    assert qc_record.range_words(1200, 15000) == "1,200 to 15,000"  # no unit: the numbers alone
    for words in (qc_record.format_value("raw_signal_qc.accel_rails_g", [-2.0, 1.984375]),
                  qc_record.format_value("hr_range_bpm", [40, 200])):
        assert "–" not in words and "-" not in words


def test_shares_are_percentages_and_the_double_negative_is_gone():
    assert qc_record.format_value("min_eda_coverage", 0.5) == "50 %"
    assert qc_record.format_value("min_beat_coverage", 0.8) == "80 %"
    assert qc_record.format_value("sleep_nights.bounds.sleep_efficiency_bounds", [0.0, 100.0]) == (
        "0 % to 100 %")
    assert qc_record.key_words("resampling.drop_unmatched") == "A grid point with no sample nearby is"
    assert qc_record.format_value("resampling.drop_unmatched", True) == "dropped, leaving a gap"


def test_n_unmatched_is_labelled_by_what_it_counts():
    """The grid's points less the samples out: not a count of points dropped, since a recording
    already on the grid comes back as it was, and with nothing dropped it can be above 0."""
    assert qc_record.key_words("resampling.n_unmatched") == "Grid points minus samples out"
    assert qc_record.SESSION_COLUMNS["resampling.n_unmatched"] == "Grid points minus samples out"


def test_the_zone_reads_the_same_in_the_headline_and_the_recording_section(root, rec):
    record = {**fx.QC_RECORD, "timezone": None, "single_timezone_assumed": False,
              "adapter_sessions": [{"SessionCode": "ses-01"}]}
    report = qc_record.qc_report(record, rec)
    head = {r.label: r.value for r in report.headline}
    section = {r.label: r.value for r in report.sections[0].rows}
    assert head["Time zone"] == section["Time zone"] == (
        "per session, and the sessions differ (see Device, per session)")


def test_the_records_device_is_named(rec):
    report = qc_record.qc_report({"participant_id": "9000001", "source": "aou_Versa-3"},
                                 _no_sessions(rec))
    assert {r.label: r.value for r in report.sections[0].rows}["Device"] == "Versa-3"


def test_usable_and_analysable_are_told_apart_under_skin_conductance(rec):
    record = {**fx.QC_RECORD,
              "modalities": {"eda": {"valid_fraction": 0.5, "analysable_fraction": 0.4}}}
    eda = next(s for s in qc_record.qc_report(record, rec).sections
               if s.title == qc_record.MODALITY_WORDS["eda"])
    assert eda.note == qc_record.EDA_NOTE
    assert "Usable signal" in eda.note and "Analysable signal" in eda.note


def test_the_temperature_shares_own_sessions_are_said_only_of_a_record_that_counts_them(rec):
    """An older record's share is over every session, so nothing else is claimed of it."""
    def note(**more):
        record = {**fx.QC_RECORD, "modalities": {"eda": {"valid_fraction": 0.5, **more}}}
        return next(s for s in qc_record.qc_report(record, rec).sections
                    if s.title == qc_record.MODALITY_WORDS["eda"]).note

    assert "have a temperature to check" not in note()
    assert note(n_sessions_rule_3=2) == qc_record.EDA_NOTE + qc_record.EDA_TEMPERATURE_NOTE


# --- what Signal opens on --------------------------------------------------------------------


@pytest.mark.parametrize("channels, expected", [
    (("enmo", "hr_avg", "temp_avg", "eda_scl_mean"), ("enmo", "hr_avg")),  # E4
    (("steps", "hr_avg"), ("steps", "hr_avg")),                             # All of Us
    (("enmo", "temp_avg"), ("enmo",)),                                      # Axivity
    (("hr_avg", "temp_avg"), ("hr_avg",)),                                  # no activity channel
    ((), ()),
])
def test_signal_opens_on_activity_with_pulse_rate_where_there_is_one(rec, channels, expected):
    assert signals.default_channels(dataclasses.replace(rec, channels=channels)) == expected


# --- the applied calibration fit --------------------------------------------------------------


def test_an_applied_fit_is_a_fact_with_its_scale_and_no_tick(rec):
    record = {**fx.QC_RECORD,
              "raw_signal_qc": {**fx.QC_RECORD["raw_signal_qc"], "calibrated": True},
              "sessions": [
                  {"session_id": "ses-01", "qc": {"calibrated": True},
                   "calibration_applied_fit": {"offset": [0.0, 0.0, 0.0],
                                               "scale": [1.0123, 0.99456, 1.0],
                                               "temperature_scale": None}},
                  # A degenerate fit skdh accepted: shown as it is, never judged.
                  {"session_id": "ses-02", "qc": {"calibrated": True},
                   "calibration_applied_fit": {"offset": [0.0, 0.0, 0.0],
                                               "scale": [0.08, 0.11, 0.00412],
                                               "temperature_scale": None}},
                  {"session_id": "ses-03", "qc": {"calibrated": False},
                   "calibration_applied_fit": None},
              ]}
    report = qc_record.qc_report(record, rec)
    marked = {r.label: r.verdict for s in report.sections for r in s.rows}
    assert marked["Calibrated"] is None  # applied is a fact, not a good fit
    sessions = next(s for s in report.sections if s.title == qc_record.SECTION_TITLES["sessions"])
    assert list(sessions.table["Calibration scale (x, y, z)"]) == [
        "1.01, 0.995, 1", "0.08, 0.11, 0.00412", "no fit applied"]
    # No docs site, so the note names no page the reader cannot open.
    assert "accelerometer methods" not in sessions.note and "1 leaves the axis as recorded" in sessions.note
    # A record from before the fit was recorded has no such column and no note.
    older = qc_record.qc_report(fx.QC_RECORD, rec)
    old_sessions = next(s for s in older.sections if s.title == qc_record.SECTION_TITLES["sessions"])
    assert "Calibration scale (x, y, z)" not in old_sessions.table.columns and old_sessions.note is None


def test_the_fit_report_and_the_axis_counts_are_worded_and_carry_no_verdict(rec):
    from riseup.preprocessing.sensors.accelerometer import axis_checks, calibration

    raw = {**fx.QC_RECORD["raw_signal_qc"], "calibration_gravity_band_g": [0.5, 1.5],
           "calibration_max_gain_difference": 0.2, "frac_windows_clipping": 0.125, "frac_windows_axis_stuck": 0.031,
           "frac_windows_axis_flat_while_moving": 0.5, "n_still_windows": 5300,
           "n_still_windows_below_gravity_band": 200, "n_still_windows_above_gravity_band": 12}
    fit = {"offset": [0.0, 0.0, 0.0], "scale": [1.004, 0.998, 0.998], "temperature_scale": None}
    record = {**fx.QC_RECORD, "raw_signal_qc": raw, "sessions": [
        {"session_id": "ses-01", "qc": {"calibrated": True}, "calibration_applied_fit": fit,
         "calibration_rejected_reason": None,
         "calibration_fit_report": {"hours_used": 24.0, "n_still_windows": 5088,
                                    "n_still_windows_outside_band_in_fit": 212,
                                    "error_before_g": 0.01632, "error_after_g": 0.0041}},
        {"session_id": "ses-02", "qc": {"calibrated": False}, "calibration_applied_fit": None,
         "calibration_rejected_reason": "gain",
         "calibration_fit_report": {"hours_used": 44.2, "n_still_windows": 0, "n_still_windows_outside_band_in_fit": None,
                                    "error_before_g": None, "error_after_g": None}},
        # Too short for a fit: the report is there, with nothing in it.
        {"session_id": "ses-03", "qc": {"calibrated": False}, "calibration_applied_fit": None,
         "calibration_rejected_reason": None, "calibration_fit_report": dict.fromkeys(calibration.FIT_REPORT_KEYS)},
    ]}
    report = qc_record.qc_report(record, rec)
    movement = next(s for s in report.sections if s.title == qc_record.SECTION_TITLES["raw_signal_qc"])
    said = {r.label: (r.value, r.verdict) for r in movement.rows}
    assert said["Size of a still reading for the calibration to use it"] == ("0.5 g to 1.5 g", None)
    assert said["15-minute stretches with readings near the range limit (GGIR's rule)"] == ("12.5 %", None)
    assert said["10-second stretches with an axis stuck beyond 1.5 g (UK Biobank's rule)"] == ("3.1 %", None)
    assert said["10-second stretches with one axis flat while another moves"] == ("50 %", None)
    assert said["Still 10-second stretches"] == ("5,300", None)
    assert said["Still 10-second stretches reading far below 1 g"] == ("200", None)
    assert said["Still 10-second stretches reading far above 1 g"] == ("12", None)
    assert said["Furthest from 1 a calibration fit's scale may be"] == ("0.2", None)
    # Every key the pipeline writes for them has words of its own.
    for key in (*axis_checks.AXIS_REPORT_KEYS, "calibration_gravity_band_g", "calibration_max_gain_difference"):
        assert f"raw_signal_qc.{key}" in qc_record.KEY_WORDS, key
    for key in calibration.FIT_REPORT_KEYS:
        assert f"calibration_fit_report.{key}" in qc_record.SESSION_COLUMNS, key

    sessions = next(s for s in report.sections if s.title == qc_record.SECTION_TITLES["sessions"])
    table = sessions.table
    assert list(table["Hours the calibration fit read"]) == ["24 h", "44.2 h", "no fit attempted"]
    assert list(table["Still 10-second stretches the fit used"]) == ["5,088", "0", "no fit attempted"]
    assert list(table["Still stretches the fit left out, too far from 1 g"]) == [
        "212", "not recorded", "no fit attempted"]
    assert list(table["Calibration error before"]) == ["0.01632 g", "not recorded", "no fit attempted"]
    assert list(table["Calibration error after"]) == ["0.0041 g", "not recorded", "no fit attempted"]
    assert "Calibration error is how far the still readings are from 1 g" in sessions.note
    assert "changes no axis's scale by more than 0.2" in sessions.note
    assert list(table["Why a calibration fit was rejected"]) == [
        "none rejected", "it would have changed an axis's scale by more than 0.2", "no fit attempted"]
    assert set(qc_record.VALUE_WORDS["calibration_rejected_reason"]) == set(calibration.REJECTED_REASONS)


def _session(session_id, *, calibrated, met, before=None, after=None, reason=None, above_target=True):
    """A session entry of the QC record with its calibration outcome."""
    qc = {"calibrated": calibrated, "calibration_target_met": met, "calibration_rejected": reason is not None,
          "calibration_apply_fit_above_target": above_target}
    fit = {"offset": [0.0, 0.0, 0.0], "scale": [1.004, 0.998, 0.998], "temperature_scale": None}
    return {"session_id": session_id, "qc": qc, "calibration_applied_fit": fit if calibrated else None,
            "calibration_rejected_reason": reason,
            "calibration_fit_report": {"hours_used": 41.0, "n_still_windows": 5000,
                                       "n_still_windows_outside_band_in_fit": 0,
                                       "error_before_g": before, "error_after_g": after}}


def test_a_fit_applied_short_of_its_target_is_said_so_with_a_mark(rec):
    from riseup.preprocessing.sensors.accelerometer import calibration

    raw = {**fx.QC_RECORD["raw_signal_qc"], "calibrated": True, "calibration_target_met": False,
           "calibration_apply_fit_above_target": True}
    record = {**fx.QC_RECORD, "raw_signal_qc": raw, "sessions": [
        _session("ses-01", calibrated=True, met=True, before=0.01632, after=0.0041),
        _session("ses-02", calibrated=True, met=False, before=0.0152, after=0.0126)]}
    report = qc_record.qc_report(record, rec)
    movement = next(s for s in report.sections if s.title == qc_record.SECTION_TITLES["raw_signal_qc"])
    said = {r.label: (r.value, r.verdict) for r in movement.rows}
    label = qc_record.KEY_WORDS["raw_signal_qc.calibration_target_met"]
    assert said[label] == ("no: in 1 of 2 sessions, the fit was applied though its error stayed at or above 0.01 g",
                           qc_record.BAD)
    assert said["Calibrated"] == ("yes", None)
    assert said[qc_record.KEY_WORDS["raw_signal_qc.calibration_apply_fit_above_target"]] == ("yes", None)
    sessions = next(s for s in report.sections if s.title == qc_record.SECTION_TITLES["sessions"])
    assert list(sessions.table["Calibration fit met its target"]) == [
        "yes", "no: the fit was applied though its error stayed at or above 0.01 g"]
    assert list(sessions.table["Calibration scale (x, y, z)"]) == ["1, 0.998, 0.998", "1, 0.998, 0.998"]
    assert "the last fit, on the whole session, is applied if it did not raise the error" in sessions.note
    assert "below 0.01 g and below where it started" in sessions.note
    # One session: no count of sessions.
    alone = {**record, "sessions": record["sessions"][1:]}
    said = {r.label: r.value for s in qc_record.qc_report(alone, rec).sections for r in s.rows}
    assert said[label] == "no: the fit was applied though its error stayed at or above 0.01 g"
    # Every key the pipeline writes for it has words of its own.
    for key in ("calibration_target_met", "calibration_apply_fit_above_target"):
        assert f"raw_signal_qc.{key}" in qc_record.KEY_WORDS, key
    assert "qc.calibration_target_met" in qc_record.SESSION_COLUMNS
    assert calibration.BUILD_SETTINGS["calibration_apply_fit_above_target"] is True


def test_the_target_words_say_how_a_fit_fell_short_and_when_there_was_none():
    words = qc_record.target_met_words
    assert words(True) == "yes" and words(None) == "no fit applied"
    # Without a report, or without its error after, the words do not guess which way it fell short.
    assert words(False) == "no: the fit was applied though it did not meet the target"
    assert words(False, [None]) == words(False, [{"error_before_g": 0.02}]) == words(False)
    assert words(False, [{"error_after_g": 0.0126}]) == (
        "no: the fit was applied though its error stayed at or above 0.01 g")
    # Equal errors below 0.01 g: applied, as not higher, though not lowered.
    assert words(False, [{"error_before_g": 0.003, "error_after_g": 0.003}]) == (
        "no: the fit was applied though it did not lower the error")
    assert words(False, [{"error_after_g": 0.003}, {"error_after_g": 0.012}], n_sessions=3) == (
        "no: in 2 of 3 sessions, the fit was applied though it did not meet the target")


def _target_row(record, rec):
    """The participant's target row, as (words, mark)."""
    said = {r.label: (r.value, r.verdict) for s in qc_record.qc_report(record, rec).sections for r in s.rows}
    return said[qc_record.KEY_WORDS["raw_signal_qc.calibration_target_met"]]


def test_a_session_applied_short_of_its_target_is_said_and_marked_though_another_had_no_fit(rec):
    # Sessions [False, None]: the participant's value rolls up to None, as [True, None] does; the count and the
    # sessions keep the session applied short of its target.
    raw = {**fx.QC_RECORD["raw_signal_qc"], "calibrated": False, "calibration_target_met": None,
           "calibration_apply_fit_above_target": True}
    record = {**fx.QC_RECORD, "raw_signal_qc": raw, "n_sessions": 2, "n_sessions_calibrated": 1,
              "n_sessions_calibrated_above_target": 1, "sessions": [
                  _session("ses-01", calibrated=True, met=False, before=0.0152, after=0.0126),
                  _session("ses-02", calibrated=False, met=None, before=0.005, after=0.0061, reason="error")]}
    assert _target_row(record, rec) == (
        "no: in 1 of 2 sessions, the fit was applied though its error stayed at or above 0.01 g", qc_record.BAD)
    said = {r.label: r.value for s in qc_record.qc_report(record, rec).sections for r in s.rows}
    assert said[qc_record.KEY_WORDS["n_sessions_calibrated_above_target"]] == "1"
    # A record without its sessions still says it, from the count, and marks it: no report to read.
    bare = {k: v for k, v in record.items() if k != "sessions"}
    assert _target_row(bare, rec) == (
        "no: in 1 of 2 sessions, the fit was applied though it did not meet the target", qc_record.BAD)


def test_a_fit_applied_with_equal_errors_below_the_target_is_said_and_not_marked(rec):
    # Equal errors below 0.01 g: the sensor read close to 1 g before the fit as after it, a well-calibrated sensor.
    raw = {**fx.QC_RECORD["raw_signal_qc"], "calibrated": True, "calibration_target_met": False,
           "calibration_apply_fit_above_target": True}
    equal = _session("ses-01", calibrated=True, met=False, before=0.0042, after=0.0042)
    record = {**fx.QC_RECORD, "raw_signal_qc": raw, "sessions": [equal]}
    assert _target_row(record, rec) == ("no: the fit was applied though it did not lower the error", None)
    sessions = next(s for s in qc_record.qc_report(record, rec).sections
                    if s.title == qc_record.SECTION_TITLES["sessions"])
    assert list(sessions.table["Calibration fit met its target"]) == [
        "no: the fit was applied though it did not lower the error"]
    # Beside a session whose error stayed at or above 0.01 g, the participant's row is marked for that one.
    record["sessions"] = [equal, _session("ses-02", calibrated=True, met=False, before=0.0152, after=0.0126)]
    assert _target_row(record, rec) == (
        "no: in 2 of 2 sessions, the fit was applied though it did not meet the target", qc_record.BAD)
    assert qc_record.short_of_target_marked({"error_after_g": 0.0042}) is False
    assert qc_record.short_of_target_marked({"error_after_g": 0.01}) is True
    assert qc_record.short_of_target_marked(None) is qc_record.short_of_target_marked({}) is True


def test_a_participant_with_a_session_uncalibrated_has_no_single_target(rec):
    raw = {**fx.QC_RECORD["raw_signal_qc"], "calibrated": False, "calibration_target_met": None,
           "calibration_apply_fit_above_target": True}
    record = {**fx.QC_RECORD, "raw_signal_qc": raw, "sessions": [
        _session("ses-01", calibrated=True, met=True, before=0.016, after=0.004),
        _session("ses-02", calibrated=False, met=None, before=0.005, after=0.0061, reason="error")]}
    report = qc_record.qc_report(record, rec)
    said = {r.label: (r.value, r.verdict) for s in report.sections for r in s.rows}
    assert said[qc_record.KEY_WORDS["raw_signal_qc.calibration_target_met"]] == (
        "not every session had a fit applied", None)
    sessions = next(s for s in report.sections if s.title == qc_record.SECTION_TITLES["sessions"])
    assert list(sessions.table["Calibration fit met its target"]) == ["yes", "no fit applied"]
    # Under this rule a fit is rejected for its error only where it raised it.
    assert list(sessions.table["Why a calibration fit was rejected"]) == [
        "none rejected", "it would have moved the still readings further from 1 g"]


def test_a_rejection_for_its_error_under_a_build_that_rejected_every_fit_short_of_its_target_keeps_its_words(rec):
    # Built with the setting off, or before it was recorded: "error" was any fit that did not meet the target.
    for above_target in (False, None):
        entry = _session("ses-01", calibrated=False, met=None, before=0.0191, after=0.0137, reason="error",
                         above_target=above_target)
        if above_target is None:
            del entry["qc"]["calibration_apply_fit_above_target"], entry["qc"]["calibration_target_met"]
        record = {**fx.QC_RECORD, "sessions": [entry]}
        sessions = next(s for s in qc_record.qc_report(record, rec).sections
                        if s.title == qc_record.SECTION_TITLES["sessions"])
        assert list(sessions.table["Why a calibration fit was rejected"]) == [qc_record.ERROR_SHORT_OF_TARGET]
        assert "is applied when it brings the error below 0.01 g and below where it started" in (sessions.note or "")


def _clipped(session_id, share):
    return {"session_id": session_id,
            "qc": {"frac_accel_axis_saturated": share, "accel_rails_g": None if share is None else [-2.0, 1.984375]}}


def test_a_session_over_the_clipped_limit_is_marked_whatever_the_other_sessions_hold(rec):
    # The whole recording's share is under 1 %: one session of three is over, and that one is marked.
    raw = {**fx.QC_RECORD["raw_signal_qc"], "frac_accel_axis_saturated": 0.006}
    record = {**fx.QC_RECORD, "raw_signal_qc": raw, "sessions": [
        _clipped("ses-01", 0.0002), _clipped("ses-02", 0.031), _clipped("ses-03", None)]}
    report = qc_record.qc_report(record, rec)
    marked = {r.label: (r.value, r.verdict) for r in report.headline if r.verdict}
    assert marked == {"Movement samples at the sensor's range limit": ("over 1 % in 1 of 3 sessions (ses-02: 3.1 %)", qc_record.BAD)}
    sessions = next(s for s in report.sections if s.title == qc_record.SECTION_TITLES["sessions"])
    assert list(sessions.table["Samples at the range limit"]) == ["0.02 %", "3.1 %, over the 1 % limit", "not checked"]
    movement = next(s for s in report.sections if s.title == qc_record.SECTION_TITLES["raw_signal_qc"])
    assert "Nothing was removed. To leave one out," in movement.note and "UK Biobank" not in movement.note

    alone = qc_record.qc_report({**record, "sessions": [_clipped(None, 0.612)]}, rec)
    assert {r.value for r in alone.headline if r.verdict} == {"61.2 %, over the 1 % limit"}


def test_a_share_counted_before_the_rails_were_declared_is_not_shown_as_a_number(rec):
    # The whole recording's row and the session's say the same: neither shows the stale 0.4 %.
    old = {"frac_accel_axis_saturated": 0.004}
    record = {**fx.QC_RECORD, "raw_signal_qc": old, "sessions": [{"session_id": "ses-01", "qc": old}]}
    report = qc_record.qc_report(record, rec)
    sections = {s.title: s for s in report.sections}
    [row] = sections[qc_record.SECTION_TITLES["raw_signal_qc"]].rows
    assert (row.label, row.value) == ("Samples at the range limit", "not checked")
    assert list(sections[qc_record.SECTION_TITLES["sessions"]].table[row.label]) == ["not checked"]


def test_a_recording_under_the_clipped_limit_or_not_checked_carries_no_mark(rec):
    for entries in ([_clipped("ses-01", 0.01)], [_clipped("ses-01", None)],
                    # A record from before the device's rails were: its share missed an E4's upper rail.
                    [{"session_id": "ses-01", "qc": {"frac_accel_axis_saturated": 0.5}}]):
        report = qc_record.qc_report({**fx.QC_RECORD, "sessions": entries}, rec)
        assert not [r for r in report.headline if r.verdict]
        movement = next(s for s in report.sections if s.title == qc_record.SECTION_TITLES["raw_signal_qc"])
        assert movement.note is None


def test_a_group_of_values_is_a_row_each_not_one_cut_cell(rec):
    record = {**fx.QC_RECORD, "modalities": {"eda": {"rule_fractions": {
        "out_of_range": 0.425, "slew": 8.9e-07, "temperature": 0.0665, "missing": 0.0}}}}
    eda = next(s for s in qc_record.qc_report(record, rec).sections
               if s.title == qc_record.MODALITY_WORDS["eda"])
    rows = {r.label: r.value for r in eda.rows}
    assert rows["Signal removed: level outside the plausible range"] == "42.5 %"
    assert rows["Signal removed: changing implausibly fast"] == "less than 0.001 %"
    assert "do not add up" in qc_record.EDA_NOTE


def test_the_calendar_span_is_worded_for_a_record_with_or_without_sessions():
    for key in ("n_days", "days.n_days"):
        assert "session" not in qc_record.key_words(key)


def test_a_record_with_no_session_draws_no_sessions_lane(rec):
    from riseup.viz.render import mpl

    def lanes(fig):
        return [label.get_text() for label in fig.axes[0].get_yticklabels()]

    assert lanes(mpl.coverage_figure(coverage.coverage(rec, max_gap_days=None)))[0] == "Sessions"
    aou = coverage.coverage(_no_sessions(rec), max_gap_days=7)
    assert not aou.has_sessions
    assert lanes(mpl.coverage_figure(aou)) == ["Recorded days", coverage.stretches_lane(7)]


def test_a_night_flagged_twice_is_said_so(rec):
    record = {**fx.QC_RECORD, "sleep_nights": {
        "n_nights": 7, "n_nights_qc_fail": 1,
        "night_qc_flag_counts": {"TSO_TOO_SHORT": 1, "TRUNCATED_DAY_WINDOW": 1}}}
    head = {r.label: r.value for r in qc_record.qc_report(record, rec).headline}
    assert head["Nights"] == "7 detected · 1 flagged, some for more than one reason"
    assert sum(1 for label in head if label.startswith("Flagged: ")) == 2
