"""Tests for ``labeling.py`` -- the label-domain join.

No local dataset root carries labels in its participants file (``data/AoU``'s
label files are fabricated ones under ``labels/``, ICL's file is
participant_id + session_id), so this slice is tested against synthetic
fixtures throughout. That is the same discipline every
pure ``adapt()`` is held to, but it does mean the acceptance evidence here is
tests plus the synthetic-AoU smoke run, not a byte-level comparison with a
real root.

The running example is one participant `P`, used across most tests:

    supplied            recorded
    ------------------  ----------------------
    07-25..07-31 euthymic
    08-01..08-10 episode      07-27 .. 08-08
    08-11..08-31 euthymic

The recording is deliberately narrower than the labels at both ends. That gap
is what the label-domain design exists to preserve.
"""

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing import labeling, schema
from riseup.preprocessing.windowing import segments

P_SPANS = [
    ("2022-07-25", "2022-07-31", "euthymic"),
    ("2022-08-01", "2022-08-10", "episode"),
    ("2022-08-11", "2022-08-31", "euthymic"),
]


def participants(spans=None, participant_ids=None, **overrides):
    """A supplied participants frame carrying label spans."""
    spans = P_SPANS if spans is None else spans
    ids = participant_ids if participant_ids is not None else ["P"] * len(spans)
    frame = pd.DataFrame(
        {
            "participant_id": pd.array(ids, dtype=schema.ID_DTYPE),
            "label_start": pd.to_datetime([s for s, _, _ in spans]),
            "label_end": pd.to_datetime([e for _, e, _ in spans]),
            "label_state": pd.array([st for _, _, st in spans], dtype=schema.ID_DTYPE),
        }
    )
    for key, value in overrides.items():
        frame[key] = value
    return frame


def windows(spans, participant_ids=None, targets=None):
    """A windows frame in the shape both consumers key on."""
    ids = participant_ids if participant_ids is not None else ["P"] * len(spans)
    frame = pd.DataFrame(
        {
            "participant_id": pd.array(ids, dtype=schema.ID_DTYPE),
            "window_start": pd.to_datetime([s for s, _ in spans]),
            "window_end": pd.to_datetime([e for _, e in spans]),
        }
    )
    if targets is not None:
        frame["target_start"] = pd.to_datetime([s for s, _ in targets])
        frame["target_end"] = pd.to_datetime([e for _, e in targets])
    return frame


def timeline(spans=None, **kwargs):
    kwargs.setdefault("max_timeline_days", 3650)
    return labeling.build_label_timeline(participants(spans), **kwargs)


# --- mode detection ----------------------------------------------------------


def test_span_mode_is_detected_from_the_span_columns():
    assert labeling.detect_label_mode(participants()) == "span"


def test_a_cohort_with_no_label_columns_is_mode_none():
    frame = pd.DataFrame({"participant_id": pd.array(["P"], dtype=schema.ID_DTYPE)})
    assert labeling.detect_label_mode(frame) == "none"


def test_session_id_alone_does_not_trigger_session_mode():
    # E4's file carries session_id for provenance. Being forced into session
    # mode by its mere presence would ignore spans the owner supplied.
    frame = participants(participant_ids=["P", "P", "P"])
    frame["session_id"] = pd.array(["s1", "s1", "s2"], dtype=schema.ID_DTYPE)
    assert labeling.detect_label_mode(frame) == "span"


def test_a_state_with_no_way_to_place_it_refuses():
    frame = pd.DataFrame(
        {
            "participant_id": pd.array(["P"], dtype=schema.ID_DTYPE),
            "label_state": pd.array(["episode"], dtype=schema.ID_DTYPE),
        }
    )
    with pytest.raises(schema.SchemaError, match="no way to place the label"):
        labeling.detect_label_mode(frame)


def test_building_a_timeline_for_an_unlabelled_cohort_refuses_rather_than_returning_empty():
    frame = pd.DataFrame({"participant_id": pd.array(["P"], dtype=schema.ID_DTYPE)})
    with pytest.raises(ValueError, match="supplied no labels"):
        labeling.build_label_timeline(frame, max_timeline_days=3650)


# --- the timeline ------------------------------------------------------------


def test_the_timeline_spans_the_labels_not_the_recording():
    t = timeline()
    assert t.index.loc[0, "origin_date"] == pd.Timestamp("2022-07-25")
    # 07-25 .. 08-31 inclusive
    assert int(t.index.loc[0, "n_days"]) == 38
    assert t.codes.size == 38


def test_the_vocabulary_is_sorted_and_codes_follow_it():
    t = timeline()
    assert t.vocabulary == {"episode": 0, "euthymic": 1}
    assert t.states == ["episode", "euthymic"]


def test_the_codes_array_matches_the_supplied_spans():
    t = timeline()
    expected = np.array([1] * 7 + [0] * 10 + [1] * 21, dtype=np.int8)
    np.testing.assert_array_equal(t.codes, expected)


def test_a_closed_span_includes_its_final_day():
    # The one-day error the both-ends convention exists to prevent. A span ending
    # 2022-07-31 labels 07-31 and does not label 08-01.
    t = timeline()
    assert t.codes[6] == t.vocabulary["euthymic"]  # 07-31
    assert t.codes[7] == t.vocabulary["episode"]  # 08-01


def test_a_day_in_no_span_is_unlabelled_never_a_control_label():
    # The gap 08-05..08-07 is not euthymic; it is unknown.
    t = timeline(
        [
            ("2022-08-01", "2022-08-04", "episode"),
            ("2022-08-08", "2022-08-12", "euthymic"),
        ]
    )
    assert (t.codes[4:7] == labeling.LABEL_UNLABELLED).all()


def test_a_demographics_row_contributes_no_day_and_no_vocabulary_entry():
    # A null label_state marks a non-label row.
    frame = pd.DataFrame(
        {
            "participant_id": pd.array(["P"] * 4, dtype=schema.ID_DTYPE),
            "label_start": pd.to_datetime(
                ["2022-07-25", "2022-08-01", "2022-08-11", None]
            ),
            "label_end": pd.to_datetime(
                ["2022-07-31", "2022-08-10", "2022-08-31", None]
            ),
            "label_state": pd.array(
                ["euthymic", "episode", "euthymic", None], dtype=schema.ID_DTYPE
            ),
        }
    )
    t = labeling.build_label_timeline(frame, max_timeline_days=3650)
    assert t.vocabulary == {"episode": 0, "euthymic": 1}
    assert t.codes.size == 38


def test_a_state_with_a_blank_date_refuses_the_timeline_rather_than_vanishing():
    # Same rule as the participants gate, applied here because a frame need
    # not have passed check_participants to reach this function.
    frame = pd.DataFrame(
        {
            "participant_id": pd.array(["P"] * 3, dtype=schema.ID_DTYPE),
            "label_start": pd.to_datetime(["2022-07-25", "2022-08-01", None]),
            "label_end": pd.to_datetime(["2022-07-31", "2022-08-10", None]),
            "label_state": pd.array(["euthymic", "episode", "euthymic"], dtype=schema.ID_DTYPE),
        }
    )
    with pytest.raises(schema.SchemaError, match="incomplete date range"):
        labeling.build_label_timeline(frame, max_timeline_days=3650)


def test_the_vocabulary_is_not_portable_across_cohorts():
    # Pinned rather than discovered later. Two cohorts sharing a state name
    # but differing in which others are present give it different codes.
    a = timeline([("2022-01-01", "2022-01-10", "euthymic")])
    b = timeline(
        [
            ("2022-01-01", "2022-01-10", "euthymic"),
            ("2022-01-11", "2022-01-20", "episode"),
        ]
    )
    assert a.vocabulary["euthymic"] == 0
    assert b.vocabulary["euthymic"] == 1


def test_an_implausible_timeline_is_refused():
    with pytest.raises(ValueError, match="longer than max_timeline_days"):
        labeling.build_label_timeline(
            participants([("1980-01-01", "2022-08-31", "episode")]),
            max_timeline_days=3650,
        )


def test_the_refusal_of_a_long_timeline_states_its_count_exactly():
    # The conventions page lists this refusal among the messages that are not floored.
    spans = [("2020-01-01", "2021-06-01", "episode")] * 3
    with pytest.raises(ValueError, match=r"^3 participant\(s\) have a label timeline longer than"):
        labeling.build_label_timeline(participants(spans, participant_ids=["p1", "p2", "p3"]),
                                      max_timeline_days=100)


def _one_day_spans(n):
    """``n`` single-day spans, each naming its own state."""
    return [
        (
            (pd.Timestamp("2000-01-01") + pd.Timedelta(i, "D")).strftime("%Y-%m-%d"),
            (pd.Timestamp("2000-01-01") + pd.Timedelta(i, "D")).strftime("%Y-%m-%d"),
            f"state_{i:03d}",
        )
        for i in range(n)
    ]


def test_a_vocabulary_at_the_int8_ceiling_is_accepted():
    t = labeling.build_label_timeline(
        participants(_one_day_spans(labeling.MAX_LABEL_STATES)),
        max_timeline_days=3650,
    )
    assert len(t.vocabulary) == labeling.MAX_LABEL_STATES
    # The ceiling is real: the largest code must still round-trip through int8
    # alongside the sentinel.
    assert t.codes.dtype == np.int8
    assert t.codes.max() == labeling.MAX_LABEL_STATES - 1


def test_too_many_states_are_refused_before_overflowing_int8():
    with pytest.raises(ValueError, match="int8 vocabulary"):
        labeling.build_label_timeline(
            participants(_one_day_spans(labeling.MAX_LABEL_STATES + 1)),
            max_timeline_days=3650,
        )


# --- transitions -------------------------------------------------------------


def test_abutting_spans_with_different_states_are_a_transition():
    t = timeline()
    assert list(t.transitions["transition_date"]) == [
        pd.Timestamp("2022-08-01"),
        pd.Timestamp("2022-08-11"),
    ]


def test_a_gap_between_spans_is_not_a_transition():
    # The state changed somewhere inside 08-05..08-07, and nothing says when.
    # Naming a date there would fabricate an onset.
    t = timeline(
        [
            ("2022-08-01", "2022-08-04", "episode"),
            ("2022-08-08", "2022-08-12", "euthymic"),
        ]
    )
    assert t.transitions.empty


def test_the_timeline_boundary_is_not_a_transition():
    t = timeline([("2022-08-01", "2022-08-10", "episode")])
    assert t.transitions.empty


def test_abutting_spans_with_the_same_state_are_not_a_transition():
    t = timeline(
        [
            ("2022-08-01", "2022-08-04", "episode"),
            ("2022-08-05", "2022-08-12", "episode"),
        ]
    )
    assert t.transitions.empty


# --- label_facts, the worked example ----------------------------------------


def test_the_worked_window_reports_the_agreed_facts():
    t = timeline()
    facts = labeling.label_facts(windows([("2022-08-02", "2022-08-09")]), t)
    row = facts.iloc[0]
    assert row["n_states_in_window"] == 1
    assert row["dominant_state"] == "episode"
    assert row["dominant_state_fraction"] == 1.0
    assert row["state_at_window_start"] == "episode"
    assert row["state_at_window_end"] == "episode"
    assert row["label_status"] == "labelled"
    assert row["days_since_prev_labelled_transition"] == 1
    assert row["days_to_next_labelled_transition"] == 2


def test_transition_distance_survives_the_end_of_the_recording():
    # THE regression test for the whole design. The recording stops 08-08; the
    # next transition is documented 08-11. A block-clipped array cannot see it
    # and would report <NA> on the last window of the recording -- the highest
    # value row for a prospective-detection task.
    t = timeline()
    last_window = windows([("2022-08-02", "2022-08-09")])
    assert labeling.label_facts(last_window, t).iloc[0][
        "days_to_next_labelled_transition"
    ] == 2


def test_state_at_window_end_is_the_last_day_in_the_window_not_the_day_after():
    # window_end is exclusive: [07-25, 08-01) ends ON 07-31, which is euthymic.
    # codes[row_stop] would return 08-01 -- episode. Plausible, wrong, silent.
    t = timeline()
    facts = labeling.label_facts(windows([("2022-07-25", "2022-08-01")]), t)
    assert facts.iloc[0]["state_at_window_end"] == "euthymic"


def test_the_gold_standard_prospective_window_is_distinguishable():
    t = timeline()
    facts = labeling.label_facts(
        windows(
            [("2022-07-25", "2022-08-01"), ("2022-07-29", "2022-08-05")],
        ),
        t,
    )
    clean, mixed = facts.iloc[0], facts.iloc[1]
    assert clean["n_states_in_window"] == 1
    assert clean["days_to_next_labelled_transition"] == 0  # onset is the next day
    assert mixed["n_states_in_window"] == 2


def test_facts_are_aligned_to_the_windows_index_not_merged():
    t = timeline()
    w = windows([("2022-08-02", "2022-08-09"), ("2022-07-25", "2022-08-01")])
    w.index = [17, 4]
    facts = labeling.label_facts(w, t)
    assert list(facts.index) == [17, 4]
    joined = w.join(facts)
    assert joined.loc[17, "state_at_window_end"] == "episode"
    assert joined.loc[4, "state_at_window_end"] == "euthymic"


# --- gaps and status ---------------------------------------------------------


def test_a_partial_gap_denominates_over_the_whole_window():
    # Q: euthymic 03-01..03-05, nothing 03-06..03-08, episode 03-09..03-20.
    t = timeline(
        [
            ("2022-03-01", "2022-03-05", "euthymic"),
            ("2022-03-09", "2022-03-20", "episode"),
        ]
    )
    facts = labeling.label_facts(windows([("2022-03-04", "2022-03-11")]), t)
    row = facts.iloc[0]
    assert row["label_status"] == "partial_gap"
    assert row["n_states_in_window"] == 2  # the unlabelled days are not a state
    # 2 of 7, not 2 of 4 -- the fraction is what makes the gap visible.
    assert row["dominant_state_fraction"] == pytest.approx(2 / 7)
    assert row["dominant_state_is_tied"]
    assert pd.isna(row["dominant_state"])


def test_a_window_entirely_outside_any_span_is_a_gap():
    t = timeline([("2022-08-01", "2022-08-10", "episode")])
    facts = labeling.label_facts(windows([("2022-08-15", "2022-08-22")]), t)
    row = facts.iloc[0]
    assert row["label_status"] == "gap"
    assert row["n_states_in_window"] == 0
    assert pd.isna(row["dominant_state"])


def test_a_participant_absent_from_the_label_table_is_a_gap_not_a_crash():
    t = timeline()
    facts = labeling.label_facts(
        windows([("2022-08-02", "2022-08-09")], participant_ids=["OTHER"]), t
    )
    assert facts.iloc[0]["label_status"] == "gap"
    assert pd.isna(facts.iloc[0]["days_to_next_labelled_transition"])


def test_a_tie_returns_no_dominant_state():
    t = timeline(
        [
            ("2022-08-01", "2022-08-02", "episode"),
            ("2022-08-03", "2022-08-04", "euthymic"),
        ]
    )
    facts = labeling.label_facts(windows([("2022-08-01", "2022-08-05")]), t)
    assert facts.iloc[0]["dominant_state_is_tied"]
    assert pd.isna(facts.iloc[0]["dominant_state"])


# --- the target span ---------------------------------------------------------


def test_target_columns_are_omitted_when_no_target_span_is_supplied():
    t = timeline()
    facts = labeling.label_facts(windows([("2022-08-02", "2022-08-09")]), t)
    assert list(facts.columns) == (
        labeling.LABEL_FACT_COLUMNS + labeling.LABEL_PROVENANCE_COLUMNS
    )
    assert not any(c.startswith("target_") for c in facts.columns)


def test_target_facts_are_computed_when_the_span_is_supplied():
    t = timeline()
    facts = labeling.label_facts(
        windows(
            [("2022-07-25", "2022-08-01")],
            targets=[("2022-08-01", "2022-08-02")],
        ),
        t,
    )
    row = facts.iloc[0]
    assert list(facts.columns) == (
        labeling.LABEL_FACT_COLUMNS
        + labeling.TARGET_FACT_COLUMNS
        + labeling.LABEL_PROVENANCE_COLUMNS
    )
    # The gold-standard case: a clean euthymic week whose target day is onset.
    assert row["state_at_window_end"] == "euthymic"
    assert row["target_dominant_state"] == "episode"


def test_requiring_a_target_that_is_absent_raises():
    t = timeline()
    with pytest.raises(ValueError, match="include_target=True"):
        labeling.label_facts(
            windows([("2022-08-02", "2022-08-09")]), t, include_target=True
        )


def test_a_target_can_be_skipped_even_when_present():
    t = timeline()
    facts = labeling.label_facts(
        windows([("2022-07-25", "2022-08-01")], targets=[("2022-08-01", "2022-08-02")]),
        t,
        include_target=False,
    )
    assert not any(c.startswith("target_") for c in facts.columns)


# --- provenance --------------------------------------------------------------


def test_every_row_carries_the_label_source_version():
    t = timeline()
    facts = labeling.label_facts(
        windows([("2022-08-02", "2022-08-09"), ("2022-07-25", "2022-08-01")]), t
    )
    assert (facts["label_source_version"] == t.label_source_version).all()
    assert t.label_source_version.startswith("sha256:")


def test_editing_a_span_changes_the_hash():
    a = timeline()
    b = timeline(
        [
            ("2022-07-25", "2022-07-30", "euthymic"),  # one day earlier
            ("2022-08-01", "2022-08-10", "episode"),
            ("2022-08-11", "2022-08-31", "euthymic"),
        ]
    )
    assert a.label_source_version != b.label_source_version


def test_reordering_rows_leaves_the_hash_unchanged():
    a = timeline()
    b = timeline(list(reversed(P_SPANS)))
    assert a.label_source_version == b.label_source_version


def test_the_version_hashes_the_candidate_columns_in_their_order():
    assert labeling.LABEL_VERSION_COLUMNS == (
        "participant_id", "label_start", "label_end", "label_state", "session_id", "label_value", "occasion_id")


def test_a_frame_without_label_value_hashes_as_it_did_before_it_was_a_candidate():
    # The value this frame hashed to before label_value joined the candidates.
    assert labeling.label_source_version(participants()) == "sha256:3398ab7ac138b939"


def test_label_value_enters_the_version():
    one = participants(label_value=[1.0, 2.0, 3.0])
    two = participants(label_value=[1.0, 2.0, 4.0])
    assert labeling.label_source_version(one) != labeling.label_source_version(two)
    assert labeling.label_source_version(one) != labeling.label_source_version(participants())


def test_the_label_file_gate_still_refuses_a_value_column():
    with pytest.raises(ValueError):
        labeling.assert_label_file(participants(label_value=[1.0, 2.0, 3.0]))


# --- session mode ------------------------------------------------------------


def _session_participants():
    return pd.DataFrame(
        {
            "participant_id": pd.array(["ZZZ_036"] * 2, dtype=schema.ID_DTYPE),
            "session_id": pd.array(["1000001", "1000002"], dtype=schema.ID_DTYPE),
            "label_state": pd.array(["euthymic", "episode"], dtype=schema.ID_DTYPE),
        }
    )


def _session_blocks():
    days = pd.DataFrame(
        {
            "participant_id": pd.array(["ZZZ_036"] * 8, dtype=schema.ID_DTYPE),
            "session_id": pd.array(["1000001"] * 3 + ["1000002"] * 5, dtype=schema.ID_DTYPE),
            "date": pd.to_datetime(
                [
                    "2023-03-01", "2023-03-02", "2023-03-03",
                    "2023-03-04", "2023-03-05", "2023-03-06",
                    "2023-03-07", "2023-03-08",
                ]
            ),
        }
    )
    return segments.find_coverage_blocks(days, max_gap_days=1)


def test_session_mode_labels_each_deployment():
    t = labeling.build_label_timeline(
        _session_participants(), max_timeline_days=3650, blocks=_session_blocks()
    )
    assert t.vocabulary == {"episode": 0, "euthymic": 1}
    np.testing.assert_array_equal(
        t.codes, np.array([1, 1, 1, 0, 0, 0, 0, 0], dtype=np.int8)
    )


def test_a_session_label_matching_no_block_is_warned_with_a_count_and_no_id():
    # The EmbracePlus trap: the study file names a visit, the produced
    # session_id is the deployment. One of two labels vanishes at the join.
    participants = _session_participants()
    participants.loc[1, "session_id"] = "visit_2"
    with pytest.warns(UserWarning, match=r"1 of the \d+ sessions in the label file \(1 participant\) has no recordings, and is left out") as record:
        t = labeling.build_label_timeline(
            participants, max_timeline_days=3650, blocks=_session_blocks()
        )
    assert "ZZZ_036" not in str(record[0].message)
    # The timeline holds the matched deployment only (its three days).
    assert t.vocabulary == {"euthymic": 0}
    np.testing.assert_array_equal(t.codes, np.array([0, 0, 0], dtype=np.int8))


def test_session_labels_matching_no_block_at_all_refuse_rather_than_an_empty_timeline():
    participants = _session_participants()
    participants["session_id"] = pd.array(["visit_1", "visit_2"], dtype=schema.ID_DTYPE)
    with pytest.raises(ValueError, match="no supplied session label matches") as exc:
        labeling.build_label_timeline(
            participants, max_timeline_days=3650, blocks=_session_blocks()
        )
    assert "sessions table" in str(exc.value) and "ZZZ_036" not in str(exc.value)


def test_session_mode_reports_no_transitions():
    # The state changed between deployments, but nothing says when. Reporting a
    # date would fabricate an onset out of a battery life.
    t = labeling.build_label_timeline(
        _session_participants(), max_timeline_days=3650, blocks=_session_blocks()
    )
    assert t.transitions.empty
    facts = labeling.label_facts(
        windows([("2023-03-01", "2023-03-04")], participant_ids=["ZZZ_036"]), t
    )
    assert pd.isna(facts.iloc[0]["days_to_next_labelled_transition"])
    assert facts.iloc[0]["dominant_state"] == "euthymic"


def test_session_mode_refuses_an_unresolvable_session_key():
    blocks = _session_blocks()
    blocks.loc[0, "session_id"] = pd.NA
    with pytest.raises(ValueError, match="resolvable 'session_id'"):
        labeling.build_label_timeline(
            _session_participants(), max_timeline_days=3650, blocks=blocks
        )


def test_the_session_refusal_names_no_participant():
    blocks = _session_blocks()
    blocks.loc[0, "session_id"] = pd.NA
    with pytest.raises(ValueError) as excinfo:
        labeling.build_label_timeline(
            _session_participants(), max_timeline_days=3650, blocks=blocks
        )
    assert "ZZZ_036" not in str(excinfo.value)


def test_session_mode_without_blocks_raises():
    with pytest.raises(ValueError, match="session mode needs `blocks`"):
        labeling.build_label_timeline(_session_participants(), max_timeline_days=3650)


def test_blocks_in_span_mode_are_refused_rather_than_ignored():
    with pytest.raises(ValueError, match="passed in span mode"):
        labeling.build_label_timeline(
            participants(), max_timeline_days=3650, blocks=_session_blocks()
        )


# --- the report --------------------------------------------------------------


def test_the_report_names_the_vocabulary_and_the_source_version():
    t = timeline()
    report = labeling.label_vocabulary_report(t)
    assert report["vocabulary"] == {"episode": 0, "euthymic": 1}
    assert report["label_source_version"] == t.label_source_version
    assert report["n_transitions"] == 2


def test_the_report_counts_a_state_exactly_however_few_hold_it():
    t = timeline()
    report = labeling.label_vocabulary_report(t)
    # One participant: counted exactly (no floor in riseup/; All of Us's notebook floors what it commits).
    assert set(report["per_state"]) == {"episode", "euthymic"}
    assert report["per_state"]["episode"]["n_participants"] == 1
    assert report["per_state"]["episode"]["n_days"] == int((t.codes == t.vocabulary["episode"]).sum()) > 0


def test_the_report_reports_counts_above_twenty():
    spans, ids = [], []
    for i in range(25):
        spans.append(("2022-08-01", "2022-08-10", "episode"))
        ids.append(f"P{i:03d}")
    t = labeling.build_label_timeline(
        participants(spans, participant_ids=ids), max_timeline_days=3650
    )
    report = labeling.label_vocabulary_report(t)
    assert report["per_state"]["episode"]["n_participants"] == 25
    assert report["per_state"]["episode"]["n_days"] == 250


def test_near_duplicate_states_are_reported():
    t = timeline(
        [
            ("2022-08-01", "2022-08-04", "euthymic"),
            ("2022-08-05", "2022-08-12", "Euthymic"),
        ]
    )
    report = labeling.label_vocabulary_report(t)
    assert report["near_duplicate_states"]


def test_the_report_counts_unlabelled_days():
    t = timeline(
        [
            ("2022-08-01", "2022-08-04", "episode"),
            ("2022-08-08", "2022-08-12", "euthymic"),
        ]
    )
    report = labeling.label_vocabulary_report(t)
    assert report["unlabelled_days"] == 3


# --- allocation --------------------------------------------------------------


def test_the_allocation_is_priced_before_it_is_paid():
    line = labeling.describe_label_allocation(participants())
    assert "1 participants" in line
    assert "38 day-slots" in line


# --- the DL path -------------------------------------------------------------


def test_enumerate_windows_output_joins_without_translation():
    # The contract that lets one module serve both consumers: segments' own
    # output is accepted as-is, target columns included.
    days = pd.DataFrame(
        {
            "participant_id": pd.array(["P"] * 20, dtype=schema.ID_DTYPE),
            "date": pd.date_range("2022-07-27", periods=20, freq="D"),
        }
    )
    blocks = segments.find_coverage_blocks(days, max_gap_days=1)
    enumerated = segments.enumerate_windows(
        blocks, length=7, step_size=1, target_gap_days=0, target_horizon_days=1, day_start_hour=0
    )
    facts = labeling.label_facts(enumerated, timeline())
    assert len(facts) == len(enumerated)
    assert "target_dominant_state" in facts.columns
    assert facts["label_status"].notna().all()


# --- edges of the timeline ---------------------------------------------------
#
# A window is not obliged to fall inside the label timeline. Only the overlap
# is read, and the parts outside it are unlabelled like any other unknown day.


def test_a_window_straddling_the_start_of_the_timeline_reads_only_the_overlap():
    t = timeline([("2022-08-01", "2022-08-10", "episode")])
    facts = labeling.label_facts(windows([("2022-07-28", "2022-08-04")]), t)
    row = facts.iloc[0]
    assert row["label_status"] == "partial_gap"
    # 08-01..08-03 of a seven-day window, denominated over the whole window.
    assert row["dominant_state_fraction"] == pytest.approx(3 / 7)
    assert pd.isna(row["state_at_window_start"])  # the day itself is unlabelled
    assert row["state_at_window_end"] == "episode"


def test_a_window_straddling_the_end_of_the_timeline_reads_only_the_overlap():
    t = timeline([("2022-08-01", "2022-08-10", "episode")])
    facts = labeling.label_facts(windows([("2022-08-07", "2022-08-14")]), t)
    row = facts.iloc[0]
    assert row["dominant_state_fraction"] == pytest.approx(4 / 7)
    assert row["state_at_window_start"] == "episode"
    assert pd.isna(row["state_at_window_end"])


def test_a_window_entirely_outside_the_timeline_is_a_gap():
    t = timeline([("2022-08-01", "2022-08-10", "episode")])
    facts = labeling.label_facts(windows([("2022-07-01", "2022-07-08")]), t)
    assert facts.iloc[0]["label_status"] == "gap"
    assert pd.isna(facts.iloc[0]["dominant_state_fraction"])


def test_a_zero_length_window_is_a_gap_rather_than_a_crash():
    t = timeline([("2022-08-01", "2022-08-10", "episode")])
    facts = labeling.label_facts(windows([("2022-08-05", "2022-08-05")]), t)
    assert facts.iloc[0]["label_status"] == "gap"


def test_an_all_null_state_column_yields_an_empty_vocabulary_not_a_crash():
    # Every row is a demographics row: no state AND no dates, so there is
    # nothing to label with. (Dates with a null state are a blank cell and are
    # refused, not read as demographics.)
    frame = participants([("2022-08-01", "2022-08-10", "episode")])
    frame["label_state"] = pd.array([None], dtype=schema.ID_DTYPE)
    frame[["label_start", "label_end"]] = pd.NaT
    t = labeling.build_label_timeline(frame, max_timeline_days=3650)
    assert t.vocabulary == {}
    facts = labeling.label_facts(windows([("2022-08-01", "2022-08-08")]), t)
    assert facts.iloc[0]["label_status"] == "gap"
    assert facts.iloc[0]["n_states_in_window"] == 0
    assert labeling.label_vocabulary_report(t)["n_participants"] == 0


# --- transition distances across many participants ---------------------------
#
# `_transition_distances` resolves every window against every participant's
# transitions with ONE global `searchsorted`, using a packed (participant, day)
# key. That is the least obvious code in the module and the easiest place for a
# boundary to leak between two people, so it is checked against a brute-force
# implementation rather than against hand-computed expectations.


def _many_participant_timeline(seed=11, n_people=12):
    rng = np.random.default_rng(seed)
    spans, ids = [], []
    for person in range(n_people):
        day = pd.Timestamp("2022-01-01") + pd.Timedelta(int(rng.integers(0, 60)), "D")
        for k in range(int(rng.integers(2, 6))):
            length = int(rng.integers(3, 20))
            spans.append(
                (
                    day.strftime("%Y-%m-%d"),
                    (day + pd.Timedelta(length - 1, "D")).strftime("%Y-%m-%d"),
                    ["euthymic", "episode", "prodromal"][k % 3],
                )
            )
            ids.append(f"P{person:02d}")
            day += pd.Timedelta(length, "D")
    frame = participants(spans, participant_ids=ids)
    return frame, labeling.build_label_timeline(frame, max_timeline_days=3650)


def _random_windows(timeline_index, seed=12, n=2000):
    rng = np.random.default_rng(seed)
    people = list(timeline_index["participant_id"])
    ids, starts, ends = [], [], []
    for _ in range(n):
        person = people[int(rng.integers(0, len(people)))]
        start = pd.Timestamp("2022-01-01") + pd.Timedelta(int(rng.integers(0, 160)), "D")
        ids.append(person)
        starts.append(start)
        ends.append(start + pd.Timedelta(7, "D"))
    return pd.DataFrame(
        {
            "participant_id": pd.array(ids, dtype=schema.ID_DTYPE),
            "window_start": starts,
            "window_end": ends,
        }
    )


def test_transition_distances_match_a_brute_force_search_across_participants():
    _, tl = _many_participant_timeline()
    w = _random_windows(tl.index)
    facts = labeling.label_facts(w, tl)

    index = tl.index.set_index("participant_id")
    by_person = {
        person: np.sort(group["transition_date"].to_numpy("datetime64[ns]"))
        for person, group in tl.transitions.groupby("participant_id")
    }

    n_overlapping = 0
    for i in range(len(w)):
        person = w["participant_id"].iloc[i]
        start = np.datetime64(w["window_start"].iloc[i])
        end = np.datetime64(w["window_end"].iloc[i])
        origin = np.datetime64(index.loc[person, "origin_date"])
        stop = origin + np.timedelta64(int(index.loc[person, "n_days"]), "D")
        overlaps = (end > origin) and (start < stop)
        n_overlapping += overlaps

        dates = by_person.get(person, np.array([], dtype="datetime64[ns]"))
        after, before = dates[dates >= end], dates[dates <= start]
        expected_next = (
            int((after[0] - end) / np.timedelta64(1, "D"))
            if len(after) and overlaps
            else None
        )
        expected_prev = (
            int((start - before[-1]) / np.timedelta64(1, "D"))
            if len(before) and overlaps
            else None
        )
        got_next = facts["days_to_next_labelled_transition"].iloc[i]
        got_prev = facts["days_since_prev_labelled_transition"].iloc[i]

        assert (expected_next is None) == pd.isna(got_next)
        assert expected_next is None or expected_next == got_next
        assert (expected_prev is None) == pd.isna(got_prev)
        assert expected_prev is None or expected_prev == got_prev

    # The fixture has to actually exercise both sides, or the assertions above
    # are vacuous.
    assert 0 < n_overlapping < len(w)
    assert len(tl.transitions) > 10


def test_transition_distances_are_na_outside_the_timeline_even_when_one_exists():
    # Deliberate, not a limitation: such a window is `gap`, so answering "the
    # last transition was N days ago" would imply the state has held since --
    # the closed-world reading, which a day in no span never gets.
    t = timeline()
    facts = labeling.label_facts(windows([("2022-09-05", "2022-09-12")]), t)
    row = facts.iloc[0]
    assert row["label_status"] == "gap"
    assert pd.isna(row["days_since_prev_labelled_transition"])
    assert pd.isna(row["days_to_next_labelled_transition"])


def test_a_window_straddling_an_edge_still_reports_transition_distances():
    # Straddling IS overlapping, so it is reported normally -- the contrast that
    # makes the rule above a rule rather than an accident.
    t = timeline()
    facts = labeling.label_facts(windows([("2022-07-22", "2022-07-29")]), t)
    row = facts.iloc[0]
    assert row["label_status"] == "partial_gap"
    assert row["days_to_next_labelled_transition"] == 3  # 08-01 minus 07-29


def test_an_empty_windows_frame_returns_an_empty_frame():
    t = timeline()
    facts = labeling.label_facts(windows([]).iloc[0:0], t)
    assert len(facts) == 0
    assert list(facts.columns) == (
        labeling.LABEL_FACT_COLUMNS + labeling.LABEL_PROVENANCE_COLUMNS
    )


# --- the join is row-chunked, and chunking changes nothing -----------------


def test_chunking_the_join_changes_neither_values_nor_dtypes_nor_index(monkeypatch):
    """`label_facts` chunks its per-span temporaries by rows: allocated for the
    whole cohort at once they would reach several GB at the DL path's cohort
    scale. A chunk of 2 over five windows forces three chunks, one of them a
    single row, and the result must be the one-shot result."""
    t = timeline()
    w = windows(
        [("2022-08-02", "2022-08-09"), ("2022-07-25", "2022-08-01"),
         ("2022-08-15", "2022-08-22"), ("2022-07-20", "2022-07-27"), ("2022-08-08", "2022-08-15")],
        targets=[("2022-08-09", "2022-08-10"), ("2022-08-01", "2022-08-02"),
                 ("2022-08-22", "2022-08-23"), ("2022-07-27", "2022-07-28"), ("2022-08-15", "2022-08-16")],
    )
    w.index = [17, 4, 9, 1, 30]
    one_shot = labeling.label_facts(w, t)
    monkeypatch.setattr(labeling, "_GATHER_CHUNK_ROWS", 2)
    chunked = labeling.label_facts(w, t)
    pd.testing.assert_frame_equal(chunked, one_shot)
    assert list(chunked.index) == [17, 4, 9, 1, 30]
    assert str(chunked["dominant_state"].dtype) == "category"
    assert str(chunked["label_status"].dtype) == "category"


def test_an_empty_windows_frame_comes_back_typed_from_the_chunked_join():
    t = timeline()
    facts = labeling.label_facts(windows([]), t)
    assert len(facts) == 0
    assert list(facts.columns) == labeling.LABEL_FACT_COLUMNS + labeling.LABEL_PROVENANCE_COLUMNS
    assert str(facts["label_status"].dtype) == "category"


# --- the label file's own refusals -------------------------------------------


def test_a_label_file_passes_the_gate():
    labeling.assert_label_file(participants())


def test_a_label_file_row_with_no_span_and_no_state_is_refused_with_a_count():
    rows = participants(P_SPANS + [(None, None, None), (None, None, None)])
    with pytest.raises(schema.SchemaError, match=r"2 row\(s\).*a missing label is no row"):
        labeling.assert_label_file(rows)


def test_the_same_row_stays_a_demographics_row_in_the_participants_gate():
    # Only the label file refuses it: in participants it carries demographics.
    schema.assert_canonical_participants(participants(P_SPANS + [(None, None, None)]))


def test_an_empty_string_state_is_refused():
    rows = participants([("2022-07-25", "2022-07-31", ""), *P_SPANS[1:]])
    with pytest.raises(schema.SchemaError, match=r"1 row\(s\) have an empty 'label_state'"):
        labeling.assert_label_file(rows)


def test_a_whitespace_only_state_is_left_to_the_near_duplicate_report():
    # Only the empty string is refused at the gate.
    labeling.assert_label_file(participants([("2022-07-25", "2022-07-31", " "), *P_SPANS[1:]]))


# --- session-mode label files -------------------------------------------------


def session_file(rows=None):
    """A session-mode label file from ``(participant_id, session_id, state)``; invented ids."""
    rows = rows if rows is not None else [("P", "dep-a", "low"), ("P", "dep-b", "high"), ("Q", "dep-c", "low")]
    return pd.DataFrame({
        "participant_id": pd.array([r[0] for r in rows], dtype=schema.ID_DTYPE),
        "session_id": pd.array([r[1] for r in rows], dtype=schema.ID_DTYPE),
        "label_state": pd.array([r[2] for r in rows], dtype=schema.ID_DTYPE),
    })


def session_coverage(sessions):
    """A coverage table from ``(participant_id, session_id, first_day, last_day)``, hourly epochs, days included."""
    from riseup.preprocessing.tables import coverage as coverage_table

    frames = []
    for pid, session, first, last in sessions:
        ts = pd.date_range(first, pd.Timestamp(last) + pd.Timedelta(1, "D"), freq="h", inclusive="left")
        frames.append(pd.DataFrame({"participant_id": pid, "session_id": session, "timestamp": ts}))
    epochs = pd.concat(frames, ignore_index=True)
    epochs = epochs.astype({"participant_id": schema.ID_DTYPE, "session_id": schema.ID_DTYPE})
    return coverage_table.build_coverage_table(epochs, 3600)


COVERAGE_SESSIONS = [
    ("P", "dep-a", "2023-03-01", "2023-03-05"),
    ("P", "dep-b", "2023-03-20", "2023-03-22"),
    ("Q", "dep-c", "2023-04-02", "2023-04-03"),
]


def test_the_two_modes_and_their_columns_are_one_definition():
    assert labeling.LABEL_FILE_MODES == ("span", "session")
    assert labeling.LABEL_FILE_SESSION_COLUMNS == ("participant_id", "session_id", "label_state")
    assert labeling.label_file_columns("span") == labeling.LABEL_FILE_COLUMNS
    assert labeling.label_file_columns("session") == labeling.LABEL_FILE_SESSION_COLUMNS


def test_the_mode_is_read_from_the_column_set_in_any_order():
    assert labeling.label_file_mode(participants()) == "span"
    assert labeling.label_file_mode(session_file()) == "session"
    assert labeling.label_file_mode(session_file()[["label_state", "session_id", "participant_id"]]) == "session"


def test_a_column_set_of_neither_mode_names_both():
    with pytest.raises(ValueError, match=r"label_start.*session_id"):
        labeling.label_file_mode(participants(session_id=pd.array(["s"] * 3, dtype=schema.ID_DTYPE)))


def test_a_session_mode_file_passes_the_gate_read_or_named():
    labeling.assert_label_file(session_file())
    labeling.assert_label_file(session_file(), mode="session", name="mood_by_visit")


def test_a_mode_given_must_be_the_columns_own():
    with pytest.raises(ValueError, match="span-mode label file has exactly the columns"):
        labeling.assert_label_file(session_file(), mode="span", name="mood_by_visit")
    with pytest.raises(ValueError, match="unknown label file mode"):
        labeling.assert_label_file(session_file(), mode="visit")


def test_a_session_mode_file_in_another_column_order_is_refused_by_the_gate():
    with pytest.raises(ValueError, match="in that order"):
        labeling.assert_label_file(session_file()[["session_id", "participant_id", "label_state"]])


@pytest.mark.parametrize("column, message", [
    ("label_state", r"1 row\(s\) have no 'label_state'.*a missing label is no row"),
    ("session_id", r"1 row\(s\) have no 'session_id'.*never a visit code"),
])
def test_a_session_row_without_a_state_or_a_session_is_refused(column, message):
    rows = session_file()
    rows.loc[1, column] = pd.NA
    with pytest.raises(schema.SchemaError, match=message):
        labeling.assert_label_file(rows)


def test_a_session_row_with_an_empty_state_is_refused():
    with pytest.raises(schema.SchemaError, match="empty 'label_state'"):
        labeling.assert_label_file(session_file([("P", "dep-a", ""), ("Q", "dep-c", "low")]))


def test_a_session_labelled_twice_is_refused():
    rows = session_file([("P", "dep-a", "low"), ("P", "dep-a", "high")])
    with pytest.raises(schema.SchemaError, match=r"\['participant_id', 'session_id'\] must be unique"):
        labeling.assert_label_file(rows)


def test_a_session_id_that_is_not_path_safe_is_refused():
    with pytest.raises(schema.SchemaError, match="'session_id' must match"):
        labeling.assert_label_file(session_file([("P", "visit 1/arm", "low")]))


@pytest.mark.parametrize("rows", [
    pytest.param(lambda: session_file([("P", "dep-a", "low"), ("P", "dep-a", "high")]), id="session"),
    pytest.param(lambda: participants([("2022-07-25", "2022-08-02", "euthymic"), *P_SPANS[1:]]), id="span"),
])
def test_every_gate_message_names_the_labelling(rows):
    with pytest.raises(schema.SchemaError, match="label file 'mood_by_visit'"):
        labeling.assert_label_file(rows(), name="mood_by_visit")


def test_session_labels_become_each_sessions_first_to_last_recorded_day():
    spans = labeling.session_labels_to_spans(session_file(), session_coverage(COVERAGE_SESSIONS))
    assert tuple(spans.columns) == labeling.LABEL_FILE_COLUMNS
    labeling.assert_label_file(spans, mode="span")
    got = {(r.participant_id, r.label_state): (str(r.label_start.date()), str(r.label_end.date()))
           for r in spans.itertuples()}
    assert got == {("P", "low"): ("2023-03-01", "2023-03-05"), ("P", "high"): ("2023-03-20", "2023-03-22"),
                   ("Q", "low"): ("2023-04-02", "2023-04-03")}


def test_a_converted_label_naming_no_recorded_session_is_counted_and_never_named():
    rows = session_file([("P", "dep-a", "low"), ("P", "visit2", "high")])
    with pytest.warns(UserWarning, match=r"1 of the 2 sessions in the label file \(1 participant\) has no recordings") as record:
        spans = labeling.session_labels_to_spans(rows, session_coverage(COVERAGE_SESSIONS))
    assert len(spans) == 1
    assert "visit2" not in str(record[0].message)



def _labels_on(n_people, n_unmatched_people):
    """Two session label rows per invented person; the first ``n_unmatched_people`` name no recorded session."""
    ids = [f"p{i:02d}" for i in range(n_people) for _ in range(2)]
    rows = pd.DataFrame({"participant_id": pd.array(ids, dtype="string"),
                         "session_id": pd.array(["s1", "s2"] * n_people, dtype="string")})
    matched = np.array([i // 2 >= n_unmatched_people for i in range(2 * n_people)])
    return rows, matched


@pytest.mark.parametrize("n_unmatched_people, expected", [
    (3, "6 of the 60 sessions in the label file (3 participants) have no recordings, and are left out"),
    (25, "50 of the 60 sessions in the label file (25 participants) have no recordings"),
])
def test_unmatched_session_labels_print_every_count_exactly(n_unmatched_people, expected):
    """Rows and participants are both counted exactly, however few people they cover (no floor in riseup/)."""
    rows, matched = _labels_on(30, n_unmatched_people)
    with pytest.warns(UserWarning) as record:
        n = labeling.report_unmatched_session_labels(rows, matched, what="the units")
    assert n == 2 * n_unmatched_people
    assert expected in str(record[0].message)


def test_converted_labels_matching_no_session_at_all_are_refused():
    rows = session_file([("P", "visit1", "low"), ("P", "visit2", "high")])
    with pytest.raises(ValueError, match="no supplied session label matches"):
        labeling.session_labels_to_spans(rows, session_coverage(COVERAGE_SESSIONS))


def test_two_labelled_sessions_sharing_a_day_cannot_become_spans():
    # Two deployments meeting on one calendar day (a device swapped at noon).
    sessions = [("P", "dep-a", "2023-03-01", "2023-03-05"), ("P", "dep-b", "2023-03-05", "2023-03-09")]
    with pytest.raises(ValueError, match="share a calendar day"):
        labeling.session_labels_to_spans(session_file()[:2], session_coverage(sessions))


def test_a_store_without_sessions_has_nothing_to_convert():
    coverage = session_coverage(COVERAGE_SESSIONS)
    coverage["session_id"] = pd.array([pd.NA] * len(coverage), dtype=schema.ID_DTYPE)
    with pytest.raises(ValueError, match="records no recording sessions"):
        labeling.session_labels_to_spans(session_file(), coverage)


def test_every_label_column_read_is_hashed():
    """A column a label file is read by enters its version, in either mode.

    A label column the package reads but does not hash would let two files that
    the task layer reads differently share one ``label_source_version``, and so
    one ``labelling_id``. ``occasion_id`` is in both lists.
    """
    read = (set(labeling.LABEL_FILE_COLUMNS) | set(labeling.LABEL_FILE_SESSION_COLUMNS)
            | set(labeling.LABEL_FILE_OCCASION_COLUMNS))
    assert read <= set(labeling.LABEL_VERSION_COLUMNS)
    rows = session_file()
    moved = rows.assign(session_id=pd.array(["dep-a", "dep-x", "dep-c"], dtype=schema.ID_DTYPE))
    assert labeling.label_source_version(moved) != labeling.label_source_version(rows)
    grouped = occasion_file()
    regrouped = grouped.assign(occasion_id=pd.array(["v1", "v2", "v1"], dtype=schema.ID_DTYPE))
    assert labeling.label_source_version(regrouped) != labeling.label_source_version(grouped)


# --- occasions: a session-mode file grouping its sessions into visits ------------------------------


def occasion_file(rows=None):
    """A session-mode label file with occasions, from ``(participant_id, session_id, occasion_id, state)``.

    Invented ids: P's visit ``v1`` was recorded as two sessions (a device swapped mid-visit).
    """
    rows = rows if rows is not None else [
        ("P", "dep-a", "v1", "low"), ("P", "dep-b", "v1", "low"), ("Q", "dep-c", "v1", "high")]
    return pd.DataFrame({
        column: pd.array([r[i] for r in rows], dtype=schema.ID_DTYPE)
        for i, column in enumerate(labeling.LABEL_FILE_OCCASION_COLUMNS)
    })


def test_the_occasion_form_is_one_definition_and_session_mode_only():
    assert labeling.LABEL_FILE_OCCASION_COLUMNS == ("participant_id", "session_id", "occasion_id", "label_state")
    assert labeling.label_file_columns("session", occasions=True) == labeling.LABEL_FILE_OCCASION_COLUMNS
    assert schema.OCCASION_COLUMN == "occasion_id"
    with pytest.raises(ValueError, match="only a session-mode label file carries it"):
        labeling.label_file_columns("span", occasions=True)


def test_a_file_with_occasions_is_session_mode_and_passes_the_gate():
    rows = occasion_file()
    assert labeling.label_file_mode(rows) == "session"
    assert labeling.label_file_mode(rows[["occasion_id", "label_state", "session_id", "participant_id"]]) == "session"
    assert labeling.carries_occasions(rows) and not labeling.carries_occasions(session_file())
    labeling.assert_label_file(rows)
    labeling.assert_label_file(rows, mode="session", name="mood_by_visit")


def test_a_file_with_occasions_in_another_order_is_refused():
    rows = occasion_file()[["participant_id", "occasion_id", "session_id", "label_state"]]
    with pytest.raises(ValueError, match="in that order"):
        labeling.assert_label_file(rows, mode="session")


def test_an_occasion_whose_sessions_carry_two_states_is_refused_without_naming_it():
    rows = occasion_file([("P", "dep-a", "v1", "low"), ("P", "dep-b", "v1", "high"), ("Q", "dep-c", "v1", "high")])
    with pytest.raises(schema.SchemaError, match=r"label file 'mood_by_visit': 1 occasion\(s\) carry two states") \
            as caught:
        labeling.assert_label_file(rows, name="mood_by_visit")
    assert "dep-" not in str(caught.value) and "'P'" not in str(caught.value)


def test_two_people_may_share_an_occasion_name_with_different_states():
    # The occasion is keyed by person: Q's "v1" is not P's.
    labeling.assert_label_file(occasion_file([("P", "dep-a", "v1", "low"), ("Q", "dep-c", "v1", "high")]))


def test_an_occasion_id_must_be_a_populated_identifier_string():
    rows = occasion_file()
    with pytest.raises(schema.SchemaError, match="row\\(s\\) have no 'occasion_id'"):
        labeling.assert_label_file(rows.assign(occasion_id=pd.array(["v1", None, "v1"], dtype=schema.ID_DTYPE)))
    with pytest.raises(schema.SchemaError, match="not an identifier"):
        labeling.assert_label_file(rows.assign(occasion_id=pd.array(["v 1", "v 1", "v1"], dtype=schema.ID_DTYPE)))
    with pytest.raises(schema.SchemaError, match="must be 'string'"):
        labeling.assert_label_file(rows.assign(occasion_id=[1, 1, 1]))


def test_a_file_without_occasions_hashes_as_it_did_before_occasion_id_was_a_candidate():
    # The values these frames hashed to before occasion_id joined the candidates.
    assert labeling.label_source_version(participants()) == "sha256:3398ab7ac138b939"
    assert labeling.label_source_version(session_file()) == SESSION_FILE_VERSION


#: What :func:`session_file`'s default rows hashed to before ``occasion_id`` was a candidate.
SESSION_FILE_VERSION = "sha256:2d06d2000bddac99"


def test_session_labels_to_spans_reads_a_file_with_occasions():
    spans = labeling.session_labels_to_spans(occasion_file(), session_coverage(COVERAGE_SESSIONS))
    assert tuple(spans.columns) == labeling.LABEL_FILE_COLUMNS and len(spans) == 3


def test_the_refusal_of_a_session_row_without_a_session_names_no_pathway():
    """A generic refusal a stranger meets speaks of the store's sessions, never of one device's."""
    rows = pd.DataFrame({"participant_id": pd.array(["p1"], dtype="string"),
                         "session_id": pd.array([None], dtype="string"),
                         "label_state": pd.array(["a"], dtype="string")})
    with pytest.raises(schema.SchemaError) as refused:
        labeling.assert_label_file(rows, mode="session")
    message = str(refused.value)
    assert "coverage table" in message and "EmbracePlus" not in message and "deployment" not in message
