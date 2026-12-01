"""Nothing in ``riseup/`` names a grouping.

What a clustering is chosen by and read against are label files the user made; no code may treat a
rating scale's states as special. Swept over every module of ``riseup/``: no identifier and no string
outside a docstring names HDRS or YMRS. A docstring may cite a scale's total as an example of a value
label file (a scale's ``*_total``), which names no state.
"""

from __future__ import annotations

import ast
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1] / "riseup"
NAMED = re.compile(r"hdrs|ymrs", re.IGNORECASE)


def _docstrings(tree: ast.AST) -> set[int]:
    ids = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", [])
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                    and isinstance(body[0].value.value, str):
                ids.add(id(body[0].value))
    return ids


def test_no_code_in_riseup_names_hdrs_or_ymrs():
    found = []
    for path in sorted(ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        docs = _docstrings(tree)
        for node in ast.walk(tree):
            text = None
            if isinstance(node, ast.Name):
                text = node.id
            elif isinstance(node, ast.Attribute):
                text = node.attr
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                text = node.name
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs:
                text = node.value
            if text is not None and NAMED.search(text):
                found.append(f"{path.relative_to(ROOT.parent)}:{getattr(node, 'lineno', '?')}: {text[:80]!r}")
    assert not found, "\n".join(found)
