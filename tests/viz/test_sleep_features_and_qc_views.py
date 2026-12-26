"""``views.sleep``, ``views.features`` and ``views.qc_record``, on the fixture recording.

The fixture is the stranger root's awkward participant: two sessions 66 days
apart on an episodic root, a partial first day, no accelerometer.
"""

from __future__ import annotations

import dataclasses

import pathlib

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing import schema
from riseup.preprocessing.io import canonical
from riseup.preprocessing.io import features as features_io
from riseup.preprocessing.io.qc_summary import QC_SUMMARY_KEYS
from riseup.preprocessing.sensors.accelerometer import sleep_episodes
from riseup.preprocessing.windowing import classical
from riseup.preprocessing.windowing.features.circadian import cosinor
from riseup.viz.views import actigram
from riseup.viz.views import features
from riseup.viz.views import qc_record
from riseup.viz.views import recording
from riseup.viz.views import sleep

from . import _fixtures as fx

REPO = pathlib.Path(__file__).resolve().parents[2]


@pytest.fixture
def root(tmp_path) -> pathlib.Path:
    return fx.write_recording_root(tmp_path / "rec")


@pytest.fixture
def rec(root) -> recording.Recording:
    return recording.load_recording(root, fx.RECORDING_ID, epoch_length_s=3600)


def _with_intervals(rec: recording.Recording, **changes) -> recording.Recording:
    intervals = rec.intervals.copy()
    for column, values in changes.items():
        intervals[column] = values
    return recording.Recording(**{**rec.__dict__, "intervals": intervals})


# --- one definition per vocabulary ---------------------------------------------------


def test_every_night_flag_the_pipeline_writes_has_words():
    assert set(sleep.FLAG_WORDS) == (
        set(sleep_episodes.NIGHT_QC_FLAGS) | set(sleep_episodes.RETIRED_NIGHT_QC_FLAGS) | {schema.MULTI_LOG_FLAG})


def test_every_intervals_column_has_a_table_heading():
    assert set(sleep.TABLE_COLUMNS) == set(schema.SLEEP_EPISODE_COLUMNS) - {"participant_id"}


def test_sleep_latency_is_never_charted_on_any_root():
    charted = {m.column for m in sleep.MEASURES} | {m.epoch_column for m in sleep.MEASURES}
    assert not charted & set(sleep.TABLE_ONLY)


def test_the_rhythm_features_are_the_columns_qc_pass_speaks_for():
    assert set(features.RHYTHM_FEATURES) == set(classical._NAN_CIRCADIAN_FEATURES)
    assert set(features.SUMMARY_FEATURES) | set(features.RHYTHM_FEATURES) | {
        "participant_id", "session_id", "window_start", "window_end", "coverage_fraction",
        "source", "cosinor_transform",
    } == set(schema.WINDOWED_FEATURE_COLUMNS)


def test_every_feature_has_help_and_every_setting_has_words():
    assert set(features.FEATURE_HELP) == set(features.RHYTHM_FEATURES) | set(features.SUMMARY_FEATURES)
    assert set(features_io.CONFIG_KEYS) <= set(features.CONFIG_WORDS)


def test_each_cosinor_transform_names_its_own_unit():
    units = {t: features.transform_unit(t, "steps") for t in cosinor.TRANSFORMS}
    assert len(set(units.values())) == len(cosinor.TRANSFORMS)
    assert units["raw"] == "steps"


def test_every_channel_label_carries_its_unit():
    for channel, unit in recording.CHANNEL_UNITS.items():
        assert unit.lower() in recording.CHANNEL_LABELS[channel].lower() or channel in (
            "eda_valid_fraction", "bvp_quality_mean", "n_valid_minutes"
        ), channel
    assert set(recording.CHANNEL_UNITS) == set(recording.CHANNEL_ORDER)


def test_every_standard_qc_key_has_words():
    for key in QC_SUMMARY_KEYS:
        assert key in qc_record.KEY_WORDS or key in qc_record.SECTION_TITLES or key in (
            "raw_signal_qc",
        ), key


def test_every_key_of_the_aou_record_has_words():
    records = sorted((REPO / "data" / "AoU" / "wearables" / "qc").glob("*_qc_summary.json"))
    if not records:
        pytest.skip("no local synthetic AoU store")
    import json

    record = json.loads(records[0].read_text(encoding="utf-8"))
    named = set(qc_record.KEY_WORDS) | set(qc_record.SECTION_TITLES)
    assert set(record) <= named, set(record) - named


# --- sleep ----------------------------------------------------------------------------


def test_flag_words_take_their_numbers_from_the_record_and_invent_none():
    bounds = {"min_tso_duration_min": 240.0}
    assert sleep.flag_words("TSO_TOO_SHORT", bounds) == "sleep window under 4 h"
    assert sleep.flag_words("TSO_TOO_SHORT", None) == "sleep window shorter than the minimum"
    assert sleep.flag_words("TOO_FEW_VALID_HOURS", {"min_night_valid_hours": 16.0}) == (
        "under 16 valid hours in the night's noon-to-noon day")
    assert sleep.flag_words("TOO_FEW_VALID_HOURS", bounds) == "too few valid hours in the night's noon-to-noon day"
    assert sleep.flag_words("SLEEP_AT_RECORDING_EDGE") == "sleep runs up to the start or the end of the recording"
    # A code only older tables hold still has its words.
    assert sleep.flag_words("TRUNCATED_DAY_WINDOW") == "cut off at the edge of the recording"
    assert sleep.flag_words("SOMETHING_NEW") == "SOMETHING_NEW"
    assert sleep.flags_in_words("") == "passed"


def test_the_limits_in_words_name_only_what_the_record_says_was_applied():
    older = {"min_tso_duration_min": 180.0, "sleep_efficiency_bounds": [0.0, 100.0]}
    assert not any("valid hours" in s or "recording" in s for s in sleep.bounds_words(older))
    now = sleep.bounds_words({**older, "min_night_valid_hours": 16.0})
    assert any("holds under 16 valid hours" in s for s in now)
    assert any("start or the end of the recording" in s for s in now)


def test_the_diary_tells_nights_no_sleep_and_gaps_apart(rec):
    view = sleep.sleep_view(rec, bounds=None)
    kinds = [type(r).__name__ for r in view.rows]
    # Two nights in ses-01; the 66-day hole between sessions collapses to one
    # "no device issued" divider on this episodic root; 2026-05-10 is recorded,
    # so is the next day, and no night was detected: said, not skipped.
    # The last recorded day of each session has no night after it: that is
    # "the recording stops", never "no sleep detected".
    assert kinds == ["NightRow", "NightRow", "EndedRow", "GapRow", "NoSleepRow", "EndedRow"]
    gap = view.rows[3]
    assert gap.kind == actigram.GAP_NO_DEVICE and gap.collapsed
    assert view.summary.n_no_sleep == 1


def test_a_hole_is_the_same_days_on_the_diary_and_on_the_actigram(rec):
    # One absence, one size: the diary has a
    # row for every recorded day, so its gaps are the actigram's. Counted
    # between night rows, the session's last recorded day fell into the hole
    # and the diary read one day more.
    def gaps(rows):
        return [(r.first_date, r.n_days, r.kind) for r in rows if isinstance(r, actigram.GapRow)]

    diary = gaps(sleep.sleep_view(rec, bounds=None).rows)
    assert diary and diary == gaps(actigram.actigram(rec, rec.channels[0]).rows)
    assert diary[0][:2] == (pd.Timestamp("2026-03-05"), 66)


def test_a_night_without_times_keeps_its_row_and_its_measures(rec):
    rec = _with_intervals(rec, sleep_onset=[pd.NaT, rec.intervals["sleep_onset"].iloc[1]],
                          wake_time=[pd.NaT, rec.intervals["wake_time"].iloc[1]])
    view = sleep.sleep_view(rec, bounds=None)
    first = view.rows[0]
    assert isinstance(first, sleep.NightRow) and first.onset is None
    assert np.isfinite(sleep.measure_series(view, sleep.MEASURE_TST).values[0])


def test_the_clock_extends_past_the_next_noon_rather_than_clip_a_night(rec):
    late = rec.intervals["night_date"] + pd.Timedelta(hours=38)
    view = sleep.sleep_view(_with_intervals(rec, wake_time=late), bounds=None)
    assert view.axis_hours == (0.0, 26.0)


def test_the_typical_night_is_the_median_of_the_nights_that_passed(rec):
    rec = _with_intervals(rec, TST=[400.0, 100.0], night_qc_pass=[True, False],
                          night_qc_flags=["", "TSO_TOO_SHORT"])
    s = sleep.sleep_view(rec, bounds=None).summary
    assert (s.n_passed, s.n_flagged, s.median_tst_min) == (1, 1, 400.0)
    assert s.flag_counts == {"TSO_TOO_SHORT": 1}


def test_measures_are_offered_only_where_this_person_has_values(rec):
    view = sleep.sleep_view(rec, bounds=None)
    assert sleep.MEASURE_PRV not in view.measures  # no PPG on this device
    assert sleep.MEASURE_TST in view.measures
    assert view.prv_note is None


def test_missing_pulse_rate_variability_is_explained_from_the_rows(rec):
    rec = _with_intervals(rec, prv_n_windows_total=pd.array([80, 60], dtype="Int64"),
                          prv_n_windows_valid=pd.array([0, 0], dtype="Int64"),
                          prv_window_length_s=pd.array([300, 300], dtype="Int64"))
    note = sleep.sleep_view(rec, bounds=None).prv_note
    assert note.startswith("Pulse-rate variability could not be measured on any night")
    assert "none of the 140 windows (5 min each)" in note


def test_the_table_is_in_words_and_keeps_columns_beyond_the_schema(rec):
    rec = _with_intervals(rec, sleep_type=["stages", "classic"])
    table = sleep.night_table(sleep.sleep_view(rec, bounds=None))
    assert "Night of" in table.columns and "Checks" in table.columns
    assert "sleep_type" in table.columns
    assert "TST_epoch" not in table.columns  # all-empty columns are left out


# --- features -------------------------------------------------------------------------


@pytest.fixture
def froot(root) -> pathlib.Path:
    return fx.write_feature_sets(root)


def test_the_sets_are_offered_in_words(froot):
    sets = {s.slug: s for s in features.feature_sets(froot)}
    assert set(sets) == {fx.FEATURE_SLUG, fx.NOT_APPLICABLE_SLUG}
    assert all(s.complete for s in sets.values())
    assert sets[fx.FEATURE_SLUG].label.startswith("Pulse rate (bpm) · 2-day windows")


def test_the_lane_takes_the_first_reason_and_every_reason_is_counted(froot, rec):
    view = features.feature_windows(features.read_person_windows(froot, fx.RECORDING_ID, fx.FEATURE_SLUG))
    assert list(view.windows["lane"]) == [
        features.LANE_PASS, classical.QC_REASON_INSUFFICIENT_VALID_DAYS,
        classical.QC_REASON_DST_TRANSITION, features.LANE_PASS,
    ]
    assert list(view.windows["dst"]) == [False, False, True, False]
    lines = " ".join(features.qc_lines(view))
    assert "usable in 2" in lines
    assert "In 1, the window had too few valid days" in lines
    assert "In 1, too few hours of the day had data" in lines
    assert "clocks changed" in lines


def test_a_line_is_broken_across_sessions(froot):
    view = features.feature_windows(features.read_person_windows(froot, fx.RECORDING_ID, fx.FEATURE_SLUG))
    assert list(view.windows["joined"]) == [False, True, True, False]


def test_summary_features_keep_their_values_on_a_failed_window(froot):
    view = features.feature_windows(features.read_person_windows(froot, fx.RECORDING_ID, fx.FEATURE_SLUG))
    [mean, is_] = features.panels(view, ["mean", "IS"])
    assert np.isfinite(mean.values).all()
    assert np.isnan(is_.values[1]) and np.isfinite(is_.values[2])  # DST: kept, computable


def test_a_set_that_never_asked_the_rhythm_question_says_so_once(froot, rec):
    view = features.feature_windows(
        features.read_person_windows(froot, fx.RECORDING_ID, fx.NOT_APPLICABLE_SLUG)
    )
    assert not view.applicable
    assert view.offered == features.SUMMARY_FEATURES
    assert features.qc_lines(view) == ["3 windows."]
    note = features.not_applicable_note(view, rec)
    # The fixture's set names min_valid_days_per_window 2, below the sweep's floor of 5.
    assert note.startswith("This feature set has no circadian features (stability, variability, amplitude, "
                           "cosinor): they need windows of at least 2 days, and its windows are 1 day long. ")
    assert "That was a choice made when the set was computed, not a problem with this recording." in note
    # This recording's longest stretch holds 2 whole days: no set could give them. Below the set's own threshold,
    # the floor is said as the fewest any set may ask for, never as a second "needs" beside the first.
    assert note.endswith("This recording's longest stretch holds 2 whole days. No feature set computes them from "
                         "fewer than 5 valid days, so no feature set will give them.")
    view7 = dataclasses.replace(view, config={**view.config, "min_valid_days_per_window": 7})
    assert features.not_applicable_note(view7, rec).endswith(
        "A feature set may ask for fewer valid days than this one's 7, but never fewer than 5, so no feature set "
        "will give them.")


def test_a_session_keeps_only_its_windows(froot):
    person = features.read_person_windows(froot, fx.RECORDING_ID, fx.FEATURE_SLUG)
    assert len(features.feature_windows(person, session="ses-02").windows) == 1


def test_clock_features_are_marked_and_cosinor_axes_name_the_transform(froot):
    view = features.feature_windows(features.read_person_windows(froot, fx.RECORDING_ID, fx.FEATURE_SLUG))
    [onset, mesor] = features.panels(view, ["L5_onset", "cosinor_profile_mesor"])
    assert onset.clock and not mesor.clock
    assert mesor.label == "Cosinor, average day: middle level (bpm)"


def test_the_overlap_is_said(froot):
    view = features.feature_windows(features.read_person_windows(froot, fx.RECORDING_ID, fx.FEATURE_SLUG))
    assert "share 1 of their 2 days" in features.overlap_note(view)


def test_a_person_absent_from_a_set_is_said_with_the_reason_when_measurable(froot, rec):
    config = {"length": 7, "max_gap_days": 1, "respect_sessions": True}
    # Counted in whole days, as windows are placed: the 3 calendar days hold 2.
    assert "holds 2 whole days, fewer than the set's 7-day windows need" in features.absent_note(
        "X", config, rec)
    # A config that does not say how windows were placed gives no reason,
    # rather than one worked out under a guessed gap budget.
    assert features.absent_note("X", {"length": 7}, rec) == "X has no windows in this feature set."


def test_the_window_table_is_in_words(froot):
    view = features.feature_windows(features.read_person_windows(froot, fx.RECORDING_ID, fx.FEATURE_SLUG))
    table = features.window_table(view, features.panels(view, ["mean"]))
    assert list(table["Rhythm checks"])[1] == "Too few valid days; Too few hours of the day covered"


# --- the QC record ---------------------------------------------------------------------


def test_a_missing_record_is_said_not_raised(root):
    found = qc_record.read_qc_record(root, fx.RECORDING_ID)
    assert found.record is None and found.problem == qc_record.MISSING == "missing"
    assert found.last_build.state == canonical.BUILD_UNRECORDED


def test_a_missing_record_is_said_by_whether_rise_up_built_the_tables(root):
    """Tables brought ready-made usually have no record; a finished build that wrote none for any recording left
    nothing missing; otherwise a store RISE UP built lacks one only when a build did not finish, and the words say
    what to do. Said from what the store holds, never from the dataset's name."""
    import shutil

    from riseup.preprocessing.io import run_marker

    where = " (`wearables/qc/x.json`)"

    def words() -> str:
        found = qc_record.read_qc_record(root, fx.RECORDING_ID)
        return qc_record.missing_words(fx.RECORDING_ID, where, found.last_build, found.n_records)

    brought = words()
    assert brought == (f"This dataset has no quality record for {fx.RECORDING_ID}{where}. Records are written when "
                       "the tables are built from the original recordings; tables brought ready-made usually have "
                       "none.")

    build = canonical.start_build(root, command="x", overwrite=True)
    stopped = words()
    assert "RISE UP built these tables" in stopped and "the last build did not finish" in stopped
    assert "Rebuild them on the **Preprocess** tab" in stopped and "ready-made" not in stopped

    with run_marker.hold(root, command="x"):
        running = words()
    assert "a run is writing this dataset now" in running

    canonical.finish_build(root, build)
    none_written = words()  # no record for any recording: that build wrote none (a demo dataset's, say)
    assert "wrote no quality record for any recording, so nothing is missing" in none_written
    assert "Rebuild" not in none_written

    shutil.move(fx.write_qc_record(root), canonical.qc_path(root, "someone-else"))
    finished = words()  # others' records beside it: this one is missing
    assert "most likely means a build did not finish" in finished and "Preprocess" in finished
    canonical.qc_path(root, "someone-else").unlink()


def test_the_headline_counts_recorded_days_not_the_records_calendar(root, rec):
    fx.write_qc_record(root)
    report = qc_record.qc_report(qc_record.read_qc_record(root, fx.RECORDING_ID).record, rec)
    head = {r.label: r.value for r in report.headline}
    assert head["Recorded"].startswith("5 days in 2 sessions")
    assert "999" not in " ".join(head.values())
    assert head["Nights"] == "2 detected · 1 flagged"
    assert head["Flagged: sleep window under 4 h"] == "1"  # a row per reason, never a cut cell


def test_only_the_records_own_verdicts_are_marked(root, rec):
    fx.write_qc_record(root)
    report = qc_record.qc_report(qc_record.read_qc_record(root, fx.RECORDING_ID).record, rec)
    marked = {r.label: r.verdict for s in report.sections for r in s.rows if r.verdict}
    assert marked == {"Calibrated": qc_record.BAD, "Nights that failed the night checks": qc_record.BAD}


def test_values_are_in_words_and_unknown_keys_are_kept(root, rec):
    fx.write_qc_record(root)
    report = qc_record.qc_report(qc_record.read_qc_record(root, fx.RECORDING_ID).record, rec)
    rows = {r.label: r.value for s in report.sections for r in s.rows}
    assert rows["Samples at the range limit"] == "less than 0.001 %"
    assert rows["Time inside breaks"] == "1 h 0 min"
    assert rows["Shortest sleep window accepted"] == "4 h"
    assert rows["nordklinik_extra: pruefung"] == "3"  # a key we have no words for, kept
    eda = next(s for s in report.sections if s.title == qc_record.MODALITY_WORDS["eda"])
    assert [(r.label, r.value) for r in eda.settings] == [
        ("Smallest skin conductance response counted", "0.05 µS")
    ]


def test_night_bounds_come_from_the_record(root):
    fx.write_qc_record(root)
    record = qc_record.read_qc_record(root, fx.RECORDING_ID).record
    assert qc_record.night_bounds(record)["min_tso_duration_min"] == 240.0
    assert qc_record.night_bounds({"dataset": "aou"}) is None


def test_percent_is_readable():
    assert qc_record.percent(0.0) == "0 %"
    assert qc_record.percent(0.964) == "96.4 %"
    assert qc_record.percent(1.0) == "100 %"
    assert qc_record.percent(5.4e-05) == "0.0054 %"
