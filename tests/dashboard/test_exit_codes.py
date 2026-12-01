"""The dashboard reads how a run ended by the runners' named exit codes, never by their numbers.

``riseup.run._entry`` defines the codes every runner shares (already complete,
a live run marker, stopped) and ``riseup.run.experiment`` the paused search's;
a tab that spells one as a number keeps reading the old number when the
definition moves, and shows a stopped or paused run as an error.
"""

from __future__ import annotations

import ast
from pathlib import Path

from riseup.run import _entry
from riseup.run import experiment

DASHBOARD = Path(__file__).resolve().parents[2] / "riseup" / "dashboard"
NAMED = {_entry.EXIT_ALREADY_COMPLETE, _entry.EXIT_RUN_IN_PROGRESS, _entry.EXIT_STOPPED, experiment.EXIT_PAUSED}


def _reads_an_exit_code(node: ast.AST) -> bool:
    return any((isinstance(n, ast.Name) and n.id in ("code", "exit_code"))
               or (isinstance(n, ast.Constant) and n.value == "exit_code") for n in ast.walk(node))


def _spelled_codes(path: Path) -> list[str]:
    hits = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Compare) and _reads_an_exit_code(node):
            operands = [node.left, *node.comparators]
        elif isinstance(node, ast.Dict) and any(isinstance(k, ast.Attribute) and k.attr.startswith("EXIT_")
                                                for k in node.keys):
            operands = node.keys
        else:
            continue
        hits += [f"{path.relative_to(DASHBOARD)}:{o.lineno} {o.value}" for o in operands
                 if isinstance(o, ast.Constant) and type(o.value) is int and o.value in NAMED]
    return hits


def test_no_tab_spells_a_named_exit_code_as_a_number():
    found = [hit for path in sorted(DASHBOARD.rglob("*.py")) for hit in _spelled_codes(path)]
    assert not found, f"an exit code spelled as a number where _entry or experiment names it: {found}"
