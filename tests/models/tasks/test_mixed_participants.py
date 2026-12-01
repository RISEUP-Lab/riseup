"""People in more than one class.

A **mixed participant** holds units of two classes or more after the spec's class
mapping (states in no class do not count). They are **kept, with a
warning**, where the task scores each recording or visit: the split is by person,
so nobody is fitted and scored in one round, and RISE UP never chooses who goes in.
One result per person (level ``participant``) cannot be compared with two classes,
so it is refused for them, naming them and the ways out. ``"refuse"`` is an opt-in
that refuses them at any level; ``"exclude"`` was removed. Nothing is written to
``labels/``. On the invented episodic root (``tests/models/_episodic.py``) half the
people change state between their two sessions.
"""

from __future__ import annotations

import pandas as pd
import pytest

from riseup.models.tasks import spec as task_spec
from riseup.models.tasks import support
from riseup.models.tasks import units as task_units
from tests.models import _episodic


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    return _episodic.write_episodic_root(tmp_path_factory.mktemp("mixed") / "root", n_people=48)


def _spec(**changes):
    return task_spec.load({**_episodic.TASK, **changes})


def test_the_field_is_read_and_hashed_only_when_set():
    plain = _spec()
    assert plain.mixed_participants is None and "mixed_participants" not in plain.to_dict()
    refuse = _spec(mixed_participants="refuse")
    assert refuse.to_dict()["mixed_participants"] == "refuse" and refuse.spec_hash() != plain.spec_hash()
    with pytest.raises(task_spec.TaskSpecError, match="mixed_participants must be one of"):
        _spec(mixed_participants="drop")


def test_exclude_is_refused_naming_its_removal():
    with pytest.raises(task_spec.TaskSpecError, match="was removed: RISE UP does not choose who"):
        _spec(mixed_participants="exclude")


def test_absent_keeps_them_at_session_level_and_lists_them(root):
    built = support.build_task(root, _spec())
    several = built.several_states
    assert len(several) == 24 and set(several["n_keys"]) == {2}
    assert {tuple(h) for h in several["held"]} == {("unwell", "well")}
    assert built.units.groupby("participant_id")["target"].nunique().max() == 2
    # Derived from the units: in no record key, so no experiment's identity moves.
    assert "several_states" not in built.record() and "mixed_participants_excluded" not in built.record()
    text = task_units.several_states_warning(several, n_people=int(built.units["participant_id"].nunique()),
                                             labelling=built.spec.labelling, target_kind="classes",
                                             level=built.spec.level)
    first = several["participant_id"].iloc[0]
    assert text.startswith("24 of the 48 people in this analysis have recording sessions in more than one group "
                           f"of `{_episodic.LABELLING}` (for example {first}: unwell and well). They are kept"), text
    # The results stay valid, since the split is by person: a person's recordings stay together in it.
    assert ("They are kept, and the results are still valid: a person's recording sessions always stay together "
            "in the split, so no model is evaluated on someone it learnt from.") in text and " part" not in text
    assert ("Each recording session is treated as a separate case, so the results mix differences between people "
            "with changes within a person over time, and a person with more recording sessions counts for more.") \
        in text
    # What to do for one result per person, in practical terms.
    assert ("To have one group per person, keep one recording session each (the first, for example) by a rule of "
            "your own, and make a label file without the others.") in text
    assert "not yet" not in text and text.endswith("All 24 people and their groups are listed below.")
    # None of the words the dashboard keeps off its pages.
    assert not [w for w in (" state", " class", "target", "ranking") if w in text], text


def test_with_no_label_file_named_the_warning_says_the_label_file():
    people = pd.DataFrame({"participant_id": ["a"], "n_keys": [2], "held": [("x", "y")]})
    text = task_units.several_states_warning(people, n_people=3, labelling=None, target_kind="classes",
                                             level="session")
    assert "1 of the 3 people in this analysis have recording sessions in more than one group of the label file " \
           "(for example a: x and y)" in text


def test_at_the_visit_level_the_warning_speaks_of_visits():
    people = pd.DataFrame({"participant_id": ["a"], "n_keys": [2], "held": [("x", "y")]})
    text = task_units.several_states_warning(people, n_people=3, labelling="mood", target_kind="classes",
                                             level="occasion")
    assert "have visits in more than one group of `mood`" in text
    assert "a person's visits always stay together in the split" in text
    assert "keep one visit each" in text and "recording session" not in text


def test_one_result_per_person_is_refused_naming_them_and_the_ways_out(root):
    with pytest.raises(support.NotSupported) as error:
        support.build_task(root, _spec(level="participant"))
    message = str(error.value)
    assert "24 participant(s) hold units of two classes or more" in message, message
    assert "first 10: " in message and message.count(", ep") >= 9, message
    assert "score each recording or visit, \"level\": \"session\" or \"level\": \"occasion\"" in message, message
    assert "make a label file with one state per person by a rule of your own" in message, message


def test_refuse_refuses_at_any_level_with_a_count(root):
    for level in ("session", "participant"):
        with pytest.raises(support.NotSupported, match=r"mixed_participants is 'refuse', and 24 participant\(s\) "
                                                         r"hold units of two classes"):
            support.build_task(root, _spec(level=level, mixed_participants="refuse"))


def test_nobody_varying_lists_nobody():
    units = pd.DataFrame({"participant_id": ["a", "a", "b"], "session_id": ["s1", "s2", "s1"],
                          "target": ["x", "x", "y"]})
    assert task_units.people_in_several_states(units, level="session", target_kind="classes").empty


def test_a_value_task_lists_people_whose_values_differ():
    units = pd.DataFrame({"participant_id": ["a", "a", "a", "b", "b"], "session_id": ["s1", "s1", "s2", "s1", "s2"],
                          "target_value": [12.0, 12.0, 3.0, 7.0, 7.0]})
    people = task_units.people_in_several_states(units, level="session", target_kind="value")
    assert people.to_dict(orient="records") == [{"participant_id": "a", "n_keys": 2, "held": (3.0, 12.0)}]
    text = task_units.several_states_warning(people, n_people=2, labelling="score_total", target_kind="value",
                                             level="session")
    assert "1 of the 2 people in this analysis have recording sessions with different numbers in `score_total` " \
           "(for example a: 3, 12)" in text and text.endswith("All 1 people and their numbers are listed below.")
    # A number is never called a label.
    assert "label" not in text.replace("label file", "") and "To have one number per person" in text


def test_a_part_left_without_a_class_is_refused_naming_the_class():
    units = pd.DataFrame({"participant_id": ["a", "b", "c", "d"], "outer_fold": [0, 0, 1, 1],
                          "target": ["unwell", "well", "well", "well"]})
    with pytest.raises(support.NotSupported) as error:
        support._check_folds(units, _spec(level="participant"), 2)
    assert "part 1 has no unit of ['unwell']" in str(error.value)
    assert "mixed_participants" not in str(error.value)
