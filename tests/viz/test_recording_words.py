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
