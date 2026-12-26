"""``tasks.spec``: a task spec is checked on its own before it meets any data."""

from __future__ import annotations

import ast
import inspect
import json

import pytest

from riseup.models import schema as models_schema
from riseup.models.tasks import spec
from riseup.preprocessing.windowing import stream
from tests.models.tasks._frames import PRIMARY


def _with(**changes):
    raw = json.loads(json.dumps(PRIMARY))
    for key, value in changes.items():
        if value is None:
            raw.pop(key, None)
        else:
            raw[key] = value
    return raw


def test_the_primary_question_loads_with_its_kind_and_classes():
    s = spec.load(PRIMARY)
    assert s.kind == "binary"
    assert s.class_names == ("case", "control")
    assert s.class_of_state == {"present": "case", "control_b": "control", "control_a": "control"}
    assert s.positive_states == ("present",)
    assert s.matched is False


def test_a_resolved_spec_reloads_to_itself_and_keeps_its_hash():
    s = spec.load(_with(matched=True, representative={"column": "subsample", "values": ["random"]},
                        report_groups={"group_b": ["control_b"]}))
    # The resolved form leaves the preset's name out (it is never hashed): a reload names it again.
    again = spec.load({"task": s.task, **s.to_dict()})
    assert again == s
    assert again.spec_hash() == s.spec_hash()


def test_the_hash_moves_with_the_question_and_not_with_state_order():
    s = spec.load(PRIMARY)
    reordered = _with(classes={"case": ["present"], "control": ["control_a", "control_b"]})
    assert spec.load(reordered).spec_hash() == s.spec_hash()
    other = _with(unit={**PRIMARY["unit"], "length": 14, "step_size": 14})
    assert spec.load(other).spec_hash() != s.spec_hash()
    assert spec.load(_with(matched=True)).spec_hash() != s.spec_hash()


def test_a_file_is_read(tmp_path):
    path = tmp_path / "task.json"
    path.write_text(json.dumps(PRIMARY), encoding="utf-8", newline="\n")
    assert spec.load(path) == spec.load(PRIMARY)
    path.write_text("{not json", encoding="utf-8", newline="\n")
    with pytest.raises(spec.TaskSpecError, match="not valid JSON"):
        spec.load(path)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"signals": ["steps"]}, "unknown field"),
        ({"split": None}, "missing required"),
        # The state task is built: it pins its target rule, level and unit.
        ({"task": "state"}, "pins it to"),
        ({"task": "regression"}, "unknown task"),
        ({"classes": {"case": ["present"]}}, "at least two classes"),
        ({"classes": {"case": ["present"], "control": ["present"]}}, "in two classes"),
        ({"classes": {"case": [], "control": ["control_b"]}}, "non-empty list"),
        ({"classes": {"case mix": ["present"], "control": ["control_b"]}}, "name"),
        ({"positive_class": None}, "positive_class is required"),
        ({"positive_class": "present"}, "not one of the classes"),
        ({"target_rule": "majority"}, "unknown target_rule"),
        ({"unit": {"epoch_length_s": 3600, "length": 7, "step_size": 7}}, "max_gap_days"),
        ({"unit": {"epoch_length_s": 3600, "length": 7, "step_size": 8, "max_gap_days": 1}}, "may not exceed"),
        ({"unit": {"epoch_length_s": 3600, "length": True, "step_size": 1, "max_gap_days": 1}}, "whole number"),
        ({"unit": {"epoch_length_s": 3600, "length": 7, "step_size": 7, "max_gap_days": -1}}, "at least 0"),
        ({"unit": {**PRIMARY["unit"], "context": 28}}, "unknown field"),
        ({"unit": {**PRIMARY["unit"], "respect_sessions": False}}, "never spans two sessions"),
        ({"unit": {**PRIMARY["unit"], "anchor": "recording"}}, "designed later"),
        ({"unit": {**PRIMARY["unit"], "anchor": "monday"}}, "unknown unit.anchor"),
        ({"unit": {**PRIMARY["unit"], "context_days": 28}}, "reserved"),
        ({"unit": {**PRIMARY["unit"], "day_start_hour": 12}}, "belong to the state task"),
        ({"level": "episode"}, "the state task's"),
        ({"level": "unit"}, "reserved for the state task, not built"),
        ({"level": "visit"}, "unknown level"),
        ({"labelling_mode": "events"}, "unknown labelling_mode"),
        ({"matched": True, "level": "session"}, "matched is for level 'participant'"),
        ({"anchors": "depressive_state__anchors"}, "belong to the state task"),
        ({"cold_in": ["depressive_state"]}, "belong to the state task"),
        ({"outputs": ["a", "b"]}, "reserved"),
        ({"min_history_days": 30}, "belong to the state task"),
        ({"task": None}, "missing required field"),
        ({"matched": "yes"}, "true or false"),
        ({"representative": {"column": "subsample"}}, "representative"),
        ({"report_groups": {"third": ["control"]}}, "in no class"),
    ],
)
def test_a_spec_wrong_on_its_own_is_refused_naming_the_field(changes, message):
    with pytest.raises(spec.TaskSpecError, match=message):
        spec.load(_with(**changes))


def test_an_unknown_field_is_refused_naming_every_field_a_spec_may_hold():
    """The refusal lists what the check accepts: the state task's own fields too, said to be the state task's."""
    with pytest.raises(spec.TaskSpecError, match="unknown field") as caught:
        spec.load(_with(signals=["steps"]))
    message = str(caught.value)
    for name in (*spec._REQUIRED_FIELDS, *spec._OPTIONAL_FIELDS, *spec.STATE_FIELDS, *spec.STATE_OPTIONAL_FIELDS):
        assert repr(name) in message, f"{name!r} is accepted by the check but not named by the refusal"
    assert "state task" in message


def test_multiclass_takes_no_positive_class_and_no_matched_sets():
    three = {"present": ["present"], "possible": ["possible"], "control": ["control_b"]}
    s = spec.load(_with(classes=three, positive_class=None))
    assert s.kind == "multiclass"
    assert s.positive_states == ()
    with pytest.raises(spec.TaskSpecError, match="binary task"):
        spec.load(_with(classes=three))
    with pytest.raises(spec.TaskSpecError, match="matched is for a binary task"):
        spec.load(_with(classes=three, positive_class=None, matched=True))


@pytest.mark.parametrize(("changes", "message"), [
    ({"target_rule": ["whole_unit_in_one_state"]}, "unknown target_rule"),
    ({"positive_class": ["case"]}, "class name"),
    ({"labelling": "depressive trait"}, "labelling"),
    ({"representative": {"column": "subsample", "values": [{"a": 1}]}}, "strings, numbers"),
])
def test_a_wrongly_typed_field_is_a_spec_error_not_a_crash(changes, message):
    with pytest.raises(spec.TaskSpecError, match=message):
        spec.load(_with(**changes))


def test_the_order_of_representative_values_does_not_move_the_hash():
    one = spec.load(_with(representative={"column": "subsample", "values": ["random", "extra"]}))
    two = spec.load(_with(representative={"column": "subsample", "values": ["extra", "random"]}))
    assert one.spec_hash() == two.spec_hash()


# --- declarations: what the labels are made of -----------------------------------------------------


def test_defined_by_is_read_sorted_and_kept_out_of_the_hash():
    plain = spec.load(_with(report_groups={"group_b": ["control_b"]}))
    declared = spec.load(_with(
        defined_by=["family_c", "family_b"],
        report_groups={"group_b": {"states": ["control_b"], "defined_by": ["family_a", "family_b"]}}))
    assert declared.defined_by == ("family_b", "family_c")
    assert declared.group_defined_by("group_b") == ("family_a", "family_b")
    # A declaration changes no unit: the resolved dict and its hash do not move.
    assert declared.to_dict() == plain.to_dict()
    assert declared.spec_hash() == plain.spec_hash()
    assert declared.to_dict()["report_groups"] == {"group_b": ["control_b"]}
    assert declared.declarations() == {"defined_by": ["family_b", "family_c"],
                                       "report_groups": {"group_b": ["family_a", "family_b"]}}


def test_no_declaration_is_none_and_an_empty_one_is_a_declaration():
    assert spec.load(PRIMARY).defined_by is None
    assert spec.load(_with(defined_by=[])).defined_by == ()
    groups = spec.load(_with(report_groups={"group_b": {"states": ["control_b"]}}))
    assert groups.report_groups == (("group_b", ("control_b",)),)
    assert groups.group_defined_by("group_b") is None
    assert groups.declarations()["report_groups"] == {"group_b": None}


@pytest.mark.parametrize(("changes", "message"), [
    ({"defined_by": "family_b"}, "must be a list"),
    ({"defined_by": ["family_b", "family_b"]}, "twice"),
    ({"defined_by": ["heart failure"]}, "name"),
    ({"report_groups": {"group_b": {"defined_by": ["family_a"]}}}, "list of states or"),
    ({"report_groups": {"group_b": {"states": ["control_b"], "why": "x"}}}, "list of states or"),
    ({"report_groups": {"group_b": {"states": ["control"], "defined_by": []}}}, "in no class"),
])
def test_a_malformed_declaration_is_refused(changes, message):
    with pytest.raises(spec.TaskSpecError, match=message):
        spec.load(_with(**changes))


# --- presets and axes ------------------------------------------------------------------------------------


def test_the_preset_fills_every_axis_the_file_leaves_out():
    s = spec.load(PRIMARY)
    assert (s.task, s.level, s.labelling_mode, s.target_rule, s.unit.anchor) == (
        "trait_supervised", "participant", "span", "whole_unit_in_one_state", "calendar")
    assert s.target_kind == "classes"


def test_stating_the_axes_is_the_same_question_as_leaving_them_to_the_preset():
    explicit = _with(level="participant", labelling_mode="span", unit={**PRIMARY["unit"], "anchor": "calendar"})
    assert spec.load(explicit) == spec.load(PRIMARY)
    assert spec.load(explicit).spec_hash() == spec.load(PRIMARY).spec_hash()


def test_a_field_the_file_sets_wins_over_the_preset():
    s = spec.load(_with(level="session"))
    assert s.level == "session" and s.spec_hash() != spec.load(PRIMARY).spec_hash()
    assert spec.load(_with(labelling_mode="session")).labelling_mode == "session"


def test_to_dict_names_every_axis_and_never_the_preset():
    out = spec.load(PRIMARY).to_dict()
    assert list(out) == ["labelling", "level", "labelling_mode", "classes", "positive_class", "target_rule",
                         "unit", "split", "matched", "representative", "report_groups"]
    assert list(out["unit"]) == ["epoch_length_s", "length", "step_size", "max_gap_days", "anchor"]
    assert "task" not in out


def test_built_and_declared_tasks_are_read_from_the_presets():
    from riseup.models.tasks import presets

    assert spec.BUILT_TASKS == tuple(n for n, p in presets.PRESETS.items() if p.built)
    assert spec.DECLARED_TASKS == tuple(n for n, p in presets.PRESETS.items() if not p.built)
    assert set(spec.BUILT_TASKS) | set(spec.DECLARED_TASKS) == set(presets.PRESETS)


def test_representative_all_is_accepted_and_recorded_as_written():
    """``"all"`` says everyone scored is a representative sample; absent still means none."""
    s = spec.load(_with(representative="all"))
    assert s.representative == spec.REPRESENTATIVE_ALL and s.to_dict()["representative"] == "all"
    assert spec.load(_with()).representative is None
    assert s.spec_hash() != spec.load(_with()).spec_hash()
    with pytest.raises(spec.TaskSpecError, match='or \'all\''):
        spec.load(_with(representative="everyone"))


@pytest.mark.parametrize("name, owner", [("_EPISODE", models_schema.EPISODE),
                                         ("_STATE_EPOCH_LENGTH_S", stream.STREAM_EPOCH_LENGTH_S)])
def test_the_state_tasks_level_and_resolution_are_their_owners_definitions(name, owner):
    # An equality or ``is`` check passes by accident on an interned literal, so the binding is read in the source.
    assert getattr(spec, name) == owner
    (value,) = [node.value for node in ast.parse(inspect.getsource(spec)).body
                if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets)]
    assert not isinstance(value, ast.Constant), f"spec.{name} is a second literal {ast.unparse(value)}"
