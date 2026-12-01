"""``tasks.presets``: what a preset fills in, and that no other module branches on a preset's name.

The sweep: anywhere under
``riseup/`` but ``tasks/presets.py``, no ``.startswith`` with a prefix of a preset name, and no
``==``, ``!=``, ``in`` or ``not in`` comparison of a preset-name literal with an attribute or key
named ``task`` (``spec.task``, ``entry.get("task")``, ``raw["task"]``). Docstrings are exempt.
``"state"`` stays a legitimate word elsewhere (a jobs table's column, AoU's own cohort code).
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from riseup.models.tasks import presets, spec

RISEUP = Path(__file__).resolve().parents[3] / "riseup"
PRESETS_MODULE = RISEUP / "models" / "tasks" / "presets.py"


def _names_task(node: ast.AST) -> bool:
    """Whether ``node`` is ``<x>.task``, ``<x>["task"]`` or ``<x>.get("task", ...)``."""
    if isinstance(node, ast.Attribute):
        return node.attr == "task"
    if isinstance(node, ast.Subscript):
        return isinstance(node.slice, ast.Constant) and node.slice.value == "task"
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get":
        return bool(node.args) and isinstance(node.args[0], ast.Constant) and node.args[0].value == "task"
    return False


def _preset_literals(node: ast.AST) -> list[str]:
    values = [node] if isinstance(node, ast.Constant) else list(getattr(node, "elts", []))
    return [v.value for v in values if isinstance(v, ast.Constant) and v.value in presets.PRESETS]


def _offences(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "startswith":
            for arg in node.args:
                values = [arg] if isinstance(arg, ast.Constant) else list(getattr(arg, "elts", []))
                for value in values:
                    if (isinstance(value, ast.Constant) and isinstance(value.value, str) and value.value
                            and any(name.startswith(value.value) for name in presets.PRESETS)):
                        out.append(f"{path}:{node.lineno}: startswith({value.value!r})")
        if isinstance(node, ast.Compare):
            operands = [node.left, *node.comparators]
            for i, op in enumerate(node.ops):
                if not isinstance(op, (ast.Eq, ast.NotEq, ast.In, ast.NotIn)):
                    continue
                left, right = operands[i], operands[i + 1]
                for one, other in ((left, right), (right, left)):
                    if _names_task(other) and _preset_literals(one):
                        out.append(f"{path}:{node.lineno}: compares task with {_preset_literals(one)}")
    return out


def test_no_module_but_presets_branches_on_a_preset_name():
    offences = [o for path in sorted(RISEUP.rglob("*.py")) if path != PRESETS_MODULE for o in _offences(path)]
    assert not offences, "\n".join(offences)


def test_the_sweep_catches_what_it_is_for(tmp_path):
    bad = tmp_path / "bad.py"
    bad.write_text('def f(entry, spec, raw):\n'
                   '    a = entry.get("task") == "state"\n'
                   '    b = spec.task.startswith("trait")\n'
                   '    c = raw["task"] in ("trait_supervised",)\n'
                   '    d = jobs["state"] != "complete"\n', encoding="utf-8", newline="\n")
    found = _offences(bad)
    assert len(found) == 3 and not any(":5:" in f for f in found)


def test_every_preset_names_its_axes():
    for preset in presets.PRESETS.values():
        # A built preset pins its question; the state task's is novelty,
        # built with it.
        question = {"question"} if preset.built else set()
        assert set(preset.axes) == {"level", "labelling_mode", "target_rule", "unit.anchor"} | question, preset.name
        if preset.built:
            assert preset.pinned["question"] == preset.axes["question"], preset.name
    assert presets.get("trait_supervised").axes["question"] == "prediction"
    assert presets.get("trait_unsupervised").axes["question"] == "clustering"
    assert presets.get("trait_supervised").matched_sets_task == "trait"
    assert presets.get("state").axes["question"] == "novelty"
    assert presets.get("state").pinned == {"question": "novelty", "level": "episode", "labelling_mode": "span",
                                           "target_rule": "state_of_day", "unit.length": 1, "unit.step_size": 1,
                                           "unit.max_gap_days": 0}
    with pytest.raises(KeyError, match="known"):
        presets.get("regression")


def test_expand_fills_what_the_file_leaves_out_and_keeps_what_it_sets():
    raw = {"task": "trait_supervised", "unit": {"length": 7}, "level": "session"}
    out = presets.expand(raw)
    assert out["level"] == "session" and out["labelling_mode"] == "span"
    assert out["target_rule"] == "whole_unit_in_one_state" and out["unit"] == {"length": 7, "anchor": "calendar"}
    assert raw == {"task": "trait_supervised", "unit": {"length": 7}, "level": "session"}  # a copy


def test_a_pinned_field_may_not_be_contradicted():
    with pytest.raises(spec.TaskSpecError, match="pins it to 1"):
        presets.expand({"task": "state", "unit": {"length": 7}})
    assert presets.expand({"task": "state", "unit": {"length": 1}})["level"] == "episode"
