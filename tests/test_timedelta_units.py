"""No ``Timedelta`` under ``riseup/`` is built through NumPy's deprecated generic unit.

pandas builds a ``Timedelta`` given keyword arguments (``pd.Timedelta(days=1)``) or a string
(``pd.Timedelta("5min")``, ``pd.to_timedelta("5min")``) through NumPy's generic timedelta unit,
which NumPy has deprecated and says will become an error. A number with its unit given
(``pd.Timedelta(1, "D")``, ``pd.to_timedelta(n, unit="min")``) does not go through it, and
arithmetic on such values does not either. So every call site gives the number and its unit.

The sweep reads call sites rather than running the code, so it covers every module, the
dashboard's tabs included, which cannot run without a browser; it cannot follow a string held in
a variable.
"""

from __future__ import annotations

import ast
import pathlib
import warnings

import pandas as pd

import riseup

RISEUP_ROOT = pathlib.Path(riseup.__file__).parent

#: The keyword arguments a ``Timedelta`` or ``to_timedelta`` call may name: the value itself,
#: its unit and the error policy. Any other (``days=``, ``minutes=``, ...) is the deprecated path.
ALLOWED_KEYWORDS = frozenset({"value", "arg", "unit", "errors"})


def _generic_unit_calls(path: pathlib.Path) -> list[str]:
    """Each ``Timedelta``/``to_timedelta`` call in ``path`` that goes through the generic unit."""
    source = path.read_text(encoding="utf-8")
    found = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else ""
        if name not in ("Timedelta", "to_timedelta"):
            continue
        keywords = {k.arg for k in node.keywords if k.arg} - ALLOWED_KEYWORDS
        first = node.args[0] if node.args else None
        text = isinstance(first, ast.JoinedStr) or (
            isinstance(first, ast.Constant) and isinstance(first.value, str)
        )
        if keywords or text:
            found.append(f"{path.relative_to(RISEUP_ROOT)}:{node.lineno}: {ast.get_source_segment(source, node)}")
    return found


def test_every_timedelta_gives_its_number_and_unit() -> None:
    offenders = [call for path in sorted(RISEUP_ROOT.rglob("*.py")) for call in _generic_unit_calls(path)]
    assert not offenders, (
        "build these from a number and its unit, e.g. pd.Timedelta(1, \"D\"), not keyword arguments "
        "or a string, which go through NumPy's deprecated generic unit:\n" + "\n".join(offenders)
    )


def test_the_forms_the_sweep_accepts_do_not_warn() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        stamp = pd.Timestamp("2024-03-01")
        assert stamp + pd.Timedelta(1, "D") + pd.Timedelta(90, "min") == pd.Timestamp("2024-03-02 01:30")
        assert pd.Timedelta(value=2, unit="h") == pd.to_timedelta(120, unit="min")
        assert (pd.Series([stamp]) + pd.to_timedelta(pd.Series([3]), unit="D")).iloc[0] == pd.Timestamp("2024-03-04")
