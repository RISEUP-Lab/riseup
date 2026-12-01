"""The Cohort sub-tab's view models: the filter and the recording summaries."""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing import schema
from riseup.preprocessing.io import canonical
from riseup.preprocessing.tables import reduce
from riseup.viz.views import cohort
from riseup.viz.views import cohort_summary as summary

from . import _fixtures as fx


def _long_file() -> pd.DataFrame:
    """Four people, two visits each, with every shape the filter must tell apart.

    - ``geschlecht`` agrees on every row, except for P3, whose visits disagree;
    - ``alter`` changes between visits for everyone (a visit-level column);
    - ``arm`` is missing for P4;
    - ``notiz`` is free text and must never be offered.
    """
    return pd.DataFrame({
        "participant_id": pd.array(["P1", "P1", "P2", "P2", "P3", "P3", "P4", "P4"],
                                   dtype=schema.ID_DTYPE),
        "session_id": ["v1", "v2"] * 4,
        "geschlecht": ["w", "w", "m", "m", "w", "m", "m", "m"],
        "alter": [30.5, 31.5, 50.5, 51.5, 40.5, 41.5, 60.5, 61.5],
        "arm": ["a", "a", "b", "b", "a", "a", None, None],
        "notiz": [f"Besuch {i}: Teilnehmer berichtet ueber Schlaf." for i in range(8)],
    })


# --- the filter ---------------------------------------------------------------------


def test_columns_are_offered_by_class_and_decided_person_or_visit():
    specs = {c.column: c for c in cohort.filter_columns(_long_file())}
    assert set(specs) == {"geschlecht", "alter", "arm"}  # free text is never offered
    assert specs["geschlecht"].level == cohort.LEVEL_PERSON
    assert specs["geschlecht"].n_conflicting == 1
    assert specs["alter"].kind == cohort.KIND_RANGE


def test_past_the_handful_a_column_changes_between_visits():
    settings = cohort.FilterSettings(handful_people=3)
    specs = {c.column: c for c in cohort.filter_columns(_long_file(), settings)}
    assert specs["alter"].level == cohort.LEVEL_VISIT  # disagrees for all 4
    assert specs["geschlecht"].level == cohort.LEVEL_PERSON


def test_conflicting_people_are_the_users_to_include_or_exclude():
    frame = _long_file()
    w = lambda conflicts: cohort.apply_filter(  # noqa: E731
        frame, [cohort.Condition("geschlecht", values=("w",), conflicts=conflicts)]
    ).people
    assert w(cohort.CONFLICTS_EXCLUDE) == ("P1",)
    assert w(cohort.CONFLICTS_INCLUDE) == ("P1", "P3")
    assert w(cohort.CONFLICTS_ONLY) == ("P3",)


def test_visit_level_conditions_must_hold_on_the_same_visit():
    frame = _long_file()
    settings = cohort.FilterSettings(handful_people=0)  # every varying column is visit-level
    # alter 31-41 matches P1's v2 (31.5) and P3's v1 (40.5); geschlecht w on the same row
    # keeps P1 (v2 is w) and P3 (v1 is w), with the sessions that matched.
    match = cohort.apply_filter(
        frame,
        [cohort.Condition("alter", low=31.0, high=41.0),
         cohort.Condition("geschlecht", values=("w",))],
        settings=settings,
    )
    assert match.people == ("P1", "P3")
    assert match.sessions == {"P1": ("v2",), "P3": ("v1",)}


def test_a_person_with_no_value_does_not_match():
    match = cohort.apply_filter(_long_file(), [cohort.Condition("arm", values=("a", "b"))])
    assert "P4" not in match.people


def test_no_condition_keeps_everyone_and_is_not_active():
    match = cohort.apply_filter(_long_file(), [])
    assert match.people == ("P1", "P2", "P3", "P4") and not match.active


def test_a_condition_on_a_column_the_filter_does_not_offer_is_refused():
    with pytest.raises(ValueError, match="not a column the filter can use"):
        cohort.apply_filter(_long_file(), [cohort.Condition("notiz", values=("x",))])


def test_labels_filter_people_who_have_a_period_of_that_state(tmp_path):
    root = fx.write_recording_root(tmp_path / "rec")
    frame = pd.read_parquet(root / "participants.parquet")
    assert cohort.label_states(frame) == ("episode", "stabil")
    match = cohort.apply_filter(frame, [], label_state="episode")
    assert match.people == (fx.RECORDING_ID,) and match.active


def test_dates_filter_by_range(tmp_path):
    frame = fx.make_participants(fx.participant_ids(6))
    spec = next(c for c in cohort.filter_columns(frame) if c.column == "letzter_kontakt")
    assert spec.kind == cohort.KIND_DATES
    low, high = spec.options
    match = cohort.apply_filter(frame, [cohort.Condition("letzter_kontakt", low=low, high=low)])
    assert 1 <= len(match.people) < 6


# --- membership and the table -------------------------------------------------------


def test_membership_counts_both_ways():
    m = summary.membership(_long_file(), ["P1", "P2", "X9"])
    assert (m.n_file, m.n_both, m.n_file_only, m.n_store_only) == (4, 2, 2, 1)
    words = summary.membership_words(m)
    assert "2 do not" in words and "1 recording has no row" in words


def test_the_matches_table_says_conflicts_and_missing_recordings():
    table = summary.matches_table(_long_file(), ["P1", "P3"], ["P1"], columns=["geschlecht"])
    assert list(table["Recording"]) == ["yes", summary.NO_RECORDING]
    assert list(table["geschlecht"]) == ["w", "differs between visits"]
    # When everyone listed has a recording, the column says nothing and is left out.
    assert "Recording" not in summary.matches_table(_long_file(), ["P1"], ["P1"]).columns


# --- the summaries ------------------------------------------------------------------


@pytest.fixture
def sharded(tmp_path) -> pathlib.Path:
    """The stranger root with its store written as one shard per person."""
    root = fx.write_root(tmp_path / "nk", with_store=False, epoch_length_s=3600)
    ids = fx.participant_ids(6)
    tables = fx.make_tables(ids, epoch_length_s=3600)
    plan = canonical.plan_shards(ids, persons_per_shard=1)
    for idx, pid in enumerate(ids):
        batch = {name: frame[frame["participant_id"] == pid] for name, frame in tables.items()}
        canonical.write_canonical_shard(batch, root, shard_idx=idx, shard_index=plan)
    for table in ("epochs", "daily", "intervals"):
        canonical.finalize_canonical_table(
            root, table, shard_index=plan, epoch_length_s=3600 if table == "epochs" else None
        )
    return root


def test_a_small_store_is_read_whole_and_priced(sharded):
    ids = fx.participant_ids(6)
    plan = summary.plan_summary(sharded, ids)
    assert not plan.sampled and plan.people == tuple(ids)
    assert plan.estimated_bytes and plan.estimated_bytes > 0
    assert "6 people" in summary.plan_words(plan)


def test_a_large_read_is_sampled_by_default_and_says_so(sharded, monkeypatch):
    monkeypatch.setattr(summary, "READ_WHOLE_BELOW", 0)
    monkeypatch.setattr(summary, "SAMPLE_SHARDS", 2)
    ids = fx.participant_ids(6)
    plan = summary.plan_summary(sharded, ids)
    assert plan.sampled and len(plan.shards) == 2 and len(plan.people) == 2
    assert plan.full_allowed
    assert summary.plan_words(plan).startswith("Reads a sample: 2 of the 6 batches of the canonical tables")
    everyone = summary.plan_summary(sharded, ids, read_all=True)
    assert not everyone.sampled and len(everyone.people) == 6


def test_reading_everyone_past_the_budget_is_refused(sharded, monkeypatch):
    from riseup.preprocessing.io import budget

    monkeypatch.setattr(budget, "BYTE_BUDGET_WARN", 1)
    plan = summary.plan_summary(sharded, fx.participant_ids(6), read_all=True)
    assert plan.refusal and "over the" in plan.refusal
    with pytest.raises(ValueError):
        summary.summarise(sharded, plan)


def test_the_budget_holds_the_read_that_runs_not_only_reading_everyone(sharded, monkeypatch):
    # Six people in six parts is under SAMPLE_SHARDS, so it is read whole with
    # no sampling and no `read_all` -- and must still be held to the budget.
    from riseup.preprocessing.io import budget

    monkeypatch.setattr(budget, "BYTE_BUDGET_WARN", 1)
    whole = summary.plan_summary(sharded, fx.participant_ids(6))
    assert not whole.sampled and whole.refusal and "over the" in whole.refusal
    with pytest.raises(ValueError):
        summary.summarise(sharded, whole)
    # A sample of large parts is still a large read.
    monkeypatch.setattr(summary, "READ_WHOLE_BELOW", 0)
    monkeypatch.setattr(summary, "SAMPLE_SHARDS", 2)
    sampled = summary.plan_summary(sharded, fx.participant_ids(6))
    assert sampled.sampled and sampled.refusal


def test_recorded_days_come_from_the_epochs_not_the_daily_rows(tmp_path):
    root = fx.write_recording_root(tmp_path / "rec")
    plan = summary.plan_summary(root, [fx.RECORDING_ID])
    row = summary.summarise(root, plan).set_index("participant_id").loc[fx.RECORDING_ID]
    # Two sessions: three days in March and two in May. The 66 days between are no one's.
    assert row["recorded_days"] == 5 and row["n_sessions"] == 2
    # 2 March to 11 May, both counted: what a per-person date shift leaves comparable.
    assert row["span_days"] == 71
    assert row["nights"] == 2
    assert row["wear_known_percent"] < 100  # the fixture carries wear it could not judge


def test_the_distribution_keeps_missing_and_conflicting_as_groups():
    frame = _long_file()
    s = pd.DataFrame({"participant_id": ["P1", "P2", "P3", "P4"],
                      "recorded_days": [5, 6, 7, 8]})
    d = summary.distribution(s, "recorded_days", participants=frame, group_column="arm")
    assert [g for g, _ in d.groups] == ["a", "b", summary.MISSING_GROUP]
    d = summary.distribution(s, "recorded_days", participants=frame, group_column="geschlecht")
    assert [g for g, _ in d.groups] == ["m", "w", summary.CONFLICT_GROUP]
    assert np.array_equal(d.groups[-1][1], [7])


def test_a_split_by_a_participants_column_keeps_the_measures_words_as_its_label():
    # The figure's title and axis read the label: the measure's words, never each person's group.
    frame = _long_file()
    s = pd.DataFrame({"participant_id": ["P1", "P2", "P3", "P4"],
                      "recorded_days": [5, 6, 7, 8]})
    for column in ("arm", "geschlecht", None):
        d = summary.distribution(s, "recorded_days", participants=frame, group_column=column)
        assert isinstance(d.label, str)
        assert d.label == summary.measure_words("recorded_days")


def test_a_group_value_reads_as_the_reader_would_write_it():
    assert summary.level_words(1.0) == "1"
    assert summary.level_words(pd.Timestamp("2026-03-02")) == "2026-03-02"


# --- the dictionary's words ---------------------------------------------------------

_DICTIONARY = {
    "geschlecht": {"Description": "Sex, as recorded.", "Levels": {"w": "Female", "m": "Male"}},
    "arm": {"LongName": "Study arm", "Description": "The arm drawn at enrolment. Never changes.",
            "Levels": {"b": "Control", "a": "Intervention"}},
    "alter": {"Description": "Age at the visit", "Units": "years"},
    "notiz": {"Description": ""},
    "kaputt": {"Levels": "not a mapping"},
}


def test_the_dictionary_gives_titles_descriptions_units_and_levels_in_its_order():
    words = cohort.dictionary_words(_DICTIONARY)
    assert words["geschlecht"].title == "Sex, as recorded"
    assert words["geschlecht"].description is None, "a one-sentence description is the title"
    assert words["arm"].label == "arm: Study arm"
    assert words["arm"].description == "The arm drawn at enrolment. Never changes."
    assert words["alter"].units == "years"
    assert [k for k, _ in words["arm"].levels] == ["b", "a"]
    # An empty entry says nothing, and an unreadable one is the dictionary check's to report.
    assert "notiz" not in words and "kaputt" not in words
    assert cohort.dictionary_words(None) == {}


def test_a_long_first_sentence_is_cut_at_a_word():
    long = "Young Mania Rating Scale item 9, disruptive or aggressive behaviour, double-weighted and scored 0-8"
    [title] = [w.title for w in cohort.dictionary_words({"item_09": {"Description": long}}).values()]
    assert len(title) <= cohort.TITLE_MAX_CHARS and title.endswith("…")
    assert long.startswith(title[:-1])


def test_a_value_reads_as_its_level_whatever_type_the_file_gave_it():
    words = cohort.dictionary_words({
        "lithium": {"Description": "On lithium.", "Levels": {"0": "No", "1": "Yes"}},
        "flag": {"Description": "A flag.", "Levels": {"true": "Flagged", "false": "Not flagged"}},
    })
    lithium = words["lithium"]
    assert [lithium.value(v) for v in ("1", 0, 1.0, np.int64(0))] == ["Yes", "No", "Yes", "No"]
    assert lithium.value("7") == "7", "a value Levels does not list is written as it is"
    assert words["flag"].value(True) == "Flagged"
    assert lithium.ordered(["1", "7", "0"]) == ["0", "1", "7"]
    # A column with no entry: its name alone, its values as written.
    plain = cohort.words_for(words, "kohorte")
    assert (plain.label, plain.value(2.0), plain.ordered(["b", "a"])) == ("kohorte", "2", ["b", "a"])


def test_the_picker_table_and_groups_use_the_dictionarys_words():
    frame = _long_file()
    words = cohort.dictionary_words(_DICTIONARY)
    [spec] = [s for s in cohort.filter_columns(frame) if s.column == "arm"]
    assert cohort.filter_column_words(spec, words).startswith("arm: Study arm · about the person")
    table = summary.matches_table(frame, ["P1", "P2", "P3"], ["P1"], columns=["arm", "geschlecht"],
                                  words=words)
    assert list(table["arm"]) == ["Intervention", "Control", "Intervention"]
    assert list(table["geschlecht"]) == ["Female", "Male", "differs between visits"]
    s = pd.DataFrame({"participant_id": ["P1", "P2", "P3", "P4"], "recorded_days": [5, 6, 7, 8]})
    d = summary.distribution(s, "recorded_days", participants=frame, group_column="arm", words=words)
    assert [g for g, _ in d.groups] == ["Control", "Intervention", summary.MISSING_GROUP]


def test_a_group_is_boxed_from_five_people_and_says_its_median():
    assert not summary.draws_box([1, 2, 3, 4]) and summary.draws_box([1, 2, 3, 4, 5])
    assert summary.group_words([]) == "n = 0"
    assert summary.group_words([7]) == "n = 1\nmedian 7"
    assert summary.group_words([10, 20, 30, 40, 50.5]) == "n = 5\nmedian 30 (IQR 20–40)"


# --- a column that changes between visits: each session in its own visit's group ------------


def _visit_file() -> pd.DataFrame:
    """Two people, two visits each: P1 inpatient then outpatient, P2 outpatient twice."""
    return pd.DataFrame({
        "participant_id": pd.array(["P1", "P1", "P2", "P2"], dtype=schema.ID_DTYPE),
        "session_id": pd.array(["s1", "s2", "s1", "s2"], dtype=schema.ID_DTYPE),
        "setting": ["in", "out", "out", None],
    })


def test_only_a_column_that_changes_between_visits_is_split_by_session():
    # Four people all aging between visits: past a handful of one, the column describes a visit.
    specs = {s.column: s for s in cohort.filter_columns(_long_file(), cohort.FilterSettings(handful_people=1))}
    assert specs["alter"].level == cohort.LEVEL_VISIT and summary.splits_by_session(specs["alter"])
    [spec] = [s for s in cohort.filter_columns(_long_file()) if s.column == "arm"]
    assert not summary.splits_by_session(spec) and not summary.splits_by_session(None)


def test_each_session_takes_its_own_visits_value():
    placed = summary.session_values(_visit_file(), "setting", sessions=None).set_index(
        ["participant_id", "session_id"])
    assert placed.loc[("P1", "s1"), "value"] == "in" and placed.loc[("P1", "s2"), "value"] == "out"
    assert placed.loc[("P2", "s2"), "status"] == reduce.ABSENT
    # No session_id and no sessions table: nothing can be placed, and the page says why.
    assert summary.session_values(_visit_file().drop(columns="session_id"), "setting", sessions=None) is None
    assert "no session_id" in summary.unplaced_words("setting")


def test_a_sessions_table_places_a_deployment_on_the_visit_it_belongs_to():
    sessions = pd.DataFrame({
        "participant_id": ["P1", "P1", "P2"], "session_id": ["dep-a", "dep-b", "dep-c"],
        "participants_session_id": ["s1", "s2", "s1"], "participants_timestamp": pd.NaT,
    }).astype(schema.SESSIONS_DTYPES)
    placed = summary.session_values(_visit_file(), "setting", sessions=sessions).set_index(
        ["participant_id", "session_id"])
    assert placed["value"].to_dict() == {("P1", "dep-a"): "in", ("P1", "dep-b"): "out", ("P2", "dep-c"): "out"}


def test_the_per_session_figure_counts_sessions_and_keeps_the_unplaced_apart():
    placed = summary.session_values(_visit_file(), "setting", sessions=None)
    measured = pd.DataFrame({"participant_id": ["P1", "P1", "P2", "P2", "P2"],
                             "session_id": ["s1", "s2", "s1", "s2", "s9"],
                             "recorded_days": [3, 4, 5, 6, 7]})
    d = summary.session_distribution(measured, "recorded_days", placed=placed, group_column="setting")
    assert [(g, list(v)) for g, v in d.groups] == [("in", [3]), ("out", [4, 5]),
                                                  (summary.MISSING_GROUP, [6, 7])]
    assert (d.n_sessions, d.n_people) == (5, 2)
    assert d.subtitle.startswith("5 sessions of 2 people, each in the group of its own visit")


def test_a_session_is_measured_on_its_own(tmp_path):
    root = fx.write_recording_root(tmp_path / "rec")
    plan = summary.plan_summary(root, [fx.RECORDING_ID])
    rows = summary.summarise(root, plan, by_session=True).set_index("session_id")
    assert list(rows.columns[:1]) == ["participant_id"] and "n_sessions" not in rows.columns
    assert (rows.loc["ses-01", "recorded_days"], rows.loc["ses-02", "recorded_days"]) == (3, 2)
    assert (rows.loc["ses-01", "span_days"], rows.loc["ses-02", "span_days"]) == (3, 2)
    assert rows["nights"].sum() == 2


def test_a_column_that_changes_between_visits_is_offered_as_a_split(tmp_path):
    root = fx.write_outcome_root(tmp_path / "out", n_participants=12)
    frame = pd.read_parquet(root / "participants.parquet")
    profile, specs = cohort.profile_participants(frame), cohort.filter_columns(frame)
    offered = summary.split_columns(profile, specs)
    # Few people keep one sex across visits here, so no person-level split holds it; per visit it groups.
    assert "geschlecht" not in profile.groupable and "geschlecht" in offered
    assert set(profile.groupable) <= set(offered)
    assert "alter_jahre" not in offered, "a measurement is never a split"


# --- what each person can contribute: signals, and the longest run of whole days ---------------


def test_each_person_lists_the_signals_they_have(tmp_path):
    root = fx.write_recording_root(tmp_path / "rec")
    plan = summary.plan_summary(root, fx.participant_ids(6))
    row = summary.summarise(root, plan).set_index("participant_id").loc[fx.RECORDING_ID]
    # This cohort's device has no accelerometer: movement and steps are never listed.
    assert row["signals"] == "pulse rate, temperature"
    assert summary.signal_words("eda_scl_mean") == "skin conductance level"


def test_the_longest_stretch_counts_whole_days_and_stops_at_each_session(tmp_path):
    root = fx.write_recording_root(tmp_path / "rec")
    plan = summary.plan_summary(root, fx.participant_ids(6))
    # NK-01: ses-01 starts at 14:00 on 2 March (2 whole days after it), ses-02 holds 2;
    # no gap, however wide, joins two sessions.
    for gap in (0, 14):
        assert summary.longest_stretches(root, plan, max_gap_days=gap)[fx.RECORDING_ID] == 2
    per_session = summary.longest_stretches(root, plan, max_gap_days=0, by_session=True)
    assert per_session[(fx.RECORDING_ID, "ses-01")] == 2 and per_session[(fx.RECORDING_ID, "ses-02")] == 2
    people = summary.with_stretch(summary.summarise(root, plan), summary.longest_stretches(
        root, plan, max_gap_days=1))
    shown = summary.summary_table(people, max_gap_days=1)
    assert "Longest stretch, whole days (gaps up to 1 day bridged)" in shown.columns
    sessions = summary.with_stretch(summary.summarise(root, plan, by_session=True), per_session)
    assert list(sessions.loc[sessions["participant_id"] == fx.RECORDING_ID, summary.STRETCH_COLUMN]) == [2, 2]


def test_the_stretch_is_a_measure_only_with_its_gap():
    assert summary.measure_words(summary.STRETCH_COLUMN, max_gap_days=0) == (
        "Longest stretch, whole days (no empty day bridged)")
    with pytest.raises(ValueError, match="max_gap_days"):
        summary.measure_words(summary.STRETCH_COLUMN)


def test_membership_names_who_has_no_recording_and_says_one_in_the_singular():
    m = summary.membership(_long_file(), ["P1", "P2", "X9"])
    assert m.not_recorded == ("P3", "P4")
    one = summary.membership(_long_file(), ["P1"])
    words = summary.membership_words(summary.Membership(1, 1, 1, 0, 0))
    assert words.startswith("1 person in the participants file · 1 has a recording")
    assert "3 do not" in summary.membership_words(one)
    lonely = summary.membership_words(summary.Membership(4, 1, 1, 3, 0))
    assert "1 has a recording" in lonely and "1 have" not in lonely
    assert summary.membership_words(summary.Membership(2, 1, 1, 1, 0)).count("1 does not") == 1
    assert summary.membership_words(summary.Membership(0, 1, 0, 0, 1)).startswith("1 person has a recording.")


def test_a_read_of_one_person_is_said_in_the_singular_and_a_tiny_one_under_a_tenth_of_a_mebibyte():
    plan = summary.SummaryPlan(people=("P1",), n_requested=1, shards=(0,), n_shards=1, epoch_length_s=60,
                               estimated_bytes=2_000, full_bytes=2_000, sampled=False, full_allowed=True,
                               refusal=None)
    words = summary.plan_words(plan)
    assert "(1 person, under 0.1 MB)" in words
    assert "people" not in words and "0.0 MB" not in words
