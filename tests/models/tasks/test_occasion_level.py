"""Occasions in the task layer.

A session-mode label file may group its sessions into **occasions** (a study's
visit, recorded as one or more sessions). ``level: "occasion"`` scores each
occasion once; the units table gains no column, so no ``units_hash`` moves, and
the occasion is reached through ``session_id``. All ids are invented: the
episodic study of ``test_session_labels.py``, whose people p1 and p3 wore two
devices -- p1's two deployments being one visit.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from riseup.models.tasks import spec, support, units
from riseup.preprocessing import labeling, schema
from tests.models.tasks import test_session_labels as sessions
from tests.models.tasks._frames import folds

#: (participant, session, occasion, state): p1's two deployments are one visit; p3's are two.
VISITS = [("p1", "dep-11", "v1", "low"), ("p1", "dep-12", "v1", "low"), ("p2", "dep-21", "v1", "low"),
          ("p3", "dep-31", "v1", "high"), ("p3", "dep-32", "v2", "low"), ("p4", "dep-41", "v1", "high")]


def _visits(rows=VISITS) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=list(labeling.LABEL_FILE_OCCASION_COLUMNS)).astype(schema.ID_DTYPE)


def _spec(**changes):
    return sessions._spec(**{"level": "occasion", **changes})


def _build(s, rows=None):
    return sessions._build(s, sessions._coverage(), _visits() if rows is None else rows)


# --- the spec ------------------------------------------------------------------------------------


def test_level_occasion_needs_session_mode():
    assert _spec().level == "occasion"
    with pytest.raises(spec.TaskSpecError, match="level 'occasion'.*labelling_mode 'span'"):
        _spec(labelling_mode="span")


def test_level_occasion_refuses_matched_sets():
    with pytest.raises(spec.TaskSpecError, match="matched"):
        _spec(matched=True)


# --- the units: no column, the same rows ---------------------------------------------------------


def test_the_units_are_those_of_the_session_level_and_carry_no_occasion():
    by_occasion = _build(_spec())
    by_session = _build(_spec(level="session"))
    pd.testing.assert_frame_equal(by_occasion, by_session)
    assert list(by_occasion.columns) == units.UNITS_COLUMNS
    # The occasion column moves no units hash: a file without it gives the same units.
    three = _visits()[list(labeling.LABEL_FILE_SESSION_COLUMNS)]
    plain = _build(_spec(level="session"), three)
    assert units.units_hash(by_occasion, target_kind="classes") == units.units_hash(plain, target_kind="classes")


def test_the_session_to_occasion_map_is_beside_the_units():
    occasions = units.occasion_map(_visits())
    assert list(occasions.columns) == ["participant_id", "session_id", "occasion_id"]
    assert units.occasion_map(sessions._ratings()) is None
    keyed = units.with_occasions(_build(_spec()), occasions)
    assert keyed.groupby(["participant_id", "occasion_id"], observed=True)["session_id"].nunique().to_dict() == {
        ("p1", "v1"): 2, ("p2", "v1"): 1, ("p3", "v1"): 1, ("p3", "v2"): 1, ("p4", "v1"): 1}
    # Absent map: an occasion column of nulls, never a guess.
    assert units.with_occasions(_build(_spec()), None)["occasion_id"].isna().all()


def test_a_file_without_occasions_is_refused_at_level_occasion():
    with pytest.raises(units.UnitsRefused, match="names none"):
        _build(_spec(), sessions._ratings())


def test_the_gate_reads_the_groups_through_the_map():
    built = _build(_spec())
    occasions = units.occasion_map(_visits())
    units.assert_units(built, matched=False, level="occasion", task_folds=folds(sessions.ASSIGNMENT),
                       occasions=occasions)
    with pytest.raises(ValueError, match="pass occasions"):
        units.assert_units(built, matched=False, level="occasion")
    # A unit whose session is in no occasion cannot be scored at that level.
    partial = occasions.loc[occasions["session_id"] != "dep-12"]
    with pytest.raises(schema.SchemaError, match="belong to no occasion"):
        units.assert_units(built, matched=False, level="occasion", occasions=partial)
    # Two sessions of one occasion in two classes break the one-class rule there (and only there).
    torn = built.copy()
    torn.loc[torn["session_id"] == "dep-12", "target"] = "high"
    units.assert_units(torn, matched=False, level="session")
    with pytest.raises(schema.SchemaError, match="level 'occasion' holds units of two classes"):
        units.assert_units(torn, matched=False, level="occasion", occasions=occasions)


def test_a_report_group_cannot_split_an_occasion():
    """At this level no report group splits a state: an occasion carries one, so a group keeps it or drops it whole."""
    rows = _visits([("p1", "dep-11", "v1", "lowish"), ("p1", "dep-12", "v1", "lowish"), *VISITS[2:]])
    s = _spec(classes={"high": ["high"], "low": ["low", "lowish"]}, report_groups={"lowish": ["lowish"]})
    assert set(_build(s, rows).loc[lambda u: u["participant_id"] == "p1", "label_state"]) == {"lowish"}
    split = rows.assign(label_state=rows["label_state"].mask(rows["session_id"] == "dep-12", "low"))
    with pytest.raises(schema.SchemaError, match="two states"):
        labeling.assert_label_file(split)


def test_the_counts_add_occasions_at_that_level_only():
    built = _build(_spec())
    occasions = units.occasion_map(_visits())
    at_occasion = units.class_counts(built, level="occasion", occasions=occasions).set_index(["outer_fold", "target"])
    # Fold 0, low: p1's one visit over two deployments, and p3's second visit.
    assert at_occasion.loc[(0, "low"), "n_occasions"] == 2
    assert at_occasion.loc[(0, "low"), "n_participants"] == 2
    at_session = units.class_counts(built, level="session").set_index(["outer_fold", "target"])
    assert at_session.loc[(0, "low"), "n_sessions"] == 3
    # The participant-level columns are frozen; a level adds only its own.
    assert list(units.class_counts(built, level="participant").columns) == [
        "outer_fold", "target", "n_units", "n_participants"]
    assert "n_occasions" not in at_session.columns and "n_sessions" not in at_occasion.columns


def test_the_two_class_refusal_names_the_occasion_level():
    with pytest.raises(units.UnitsRefused) as caught:
        _build(_spec(level="participant"))
    message = str(caught.value)
    assert '"level": "session" or "level": "occasion"' in message and "grouped into occasions" in message


# --- on a root ------------------------------------------------------------------------------------


#: TaskUnits.record()'s keys, frozen inside an experiment's identity: an occasion adds none.
RECORD_KEYS = {"task_spec", "task_spec_hash", "task_kind", "classes", "units_hash", "labelling_id",
               "label_source_version", "assignment_hash", "fold_assignment_hash", "matching_hash", "n_folds",
               "label_spans_off_record", "counts"}


def test_build_task_keeps_the_map_beside_the_units_and_out_of_the_record(tmp_path):
    root = sessions._root(tmp_path, label_rows=_visits())
    built = support.build_task(root, _spec())
    assert set(built.record()) == RECORD_KEYS
    assert built.occasions is not None and len(built.occasions) == len(VISITS)
    assert "n_occasions" in built.counts.columns
    # At session level the same file keeps its map too (the scored rows carry it), and the same units.
    by_session = support.build_task(root, _spec(level="session"))
    assert by_session.occasions is not None and by_session.units_hash == built.units_hash
    assert "n_occasions" not in by_session.counts.columns


def test_build_task_refuses_level_occasion_on_a_file_without_occasions(tmp_path):
    root = sessions._root(tmp_path)
    with pytest.raises(support.NotSupported, match=r"names no occasion.*occasion_id"):
        support.build_task(root, _spec())
    assert support.build_task(root, _spec(level="session")).occasions is None


def test_the_occasion_file_reads_back_in_its_order(tmp_path):
    from riseup.preprocessing.outcomes import labels

    root = sessions._root(tmp_path, label_rows=_visits()[["label_state", "occasion_id", "session_id",
                                                          "participant_id"]])
    got = labels.read_labelling(root, "mood_by_deployment")
    assert got.mode == "session" and tuple(got.rows.columns) == labeling.LABEL_FILE_OCCASION_COLUMNS
    assert json.dumps(sorted(got.kept_states)) == '["high", "low"]'
