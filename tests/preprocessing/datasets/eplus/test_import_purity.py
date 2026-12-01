"""The EmbracePlus package must import without the ``riseup[eplus]`` extra.

The mechanism behind the optional-dependency rule, applied to this subtree as
to every cohort pathway. ``fastavro`` may be imported only inside a function. And the two pure
modules -- the deployment cut and the visit join -- import nothing but numpy,
pandas and their own package, so the whole scientific content of the index is
unit-testable with no file and no data access.
"""

import ast
import pathlib

import pytest

import riseup.preprocessing.datasets.eplus as eplus_package

#: Nothing under ``datasets/eplus/`` may import these at module level.
FORBIDDEN_TOP_LEVEL_IMPORTS = frozenset({"fastavro", "avro"})

EPLUS_ROOT = pathlib.Path(eplus_package.__file__).parent

#: The modules that must stay pure, and the exact set each may import.
PURE_MODULES = {
    "materialize/_deployments.py": {"numpy", "pandas"},
    "materialize/_reconcile.py": {"numpy", "pandas"},
    "materialize/_constants.py": {"re"},
    "materialize/_avro.py": set(),
    # adapt.py's package-relative imports (provenance, rawsignal, timebase) are
    # pinned by tests/preprocessing/datasets/eplus/test_adapt.py, which also
    # resolves relative names; this scan sees the absolute ones.
    "adapt.py": {"warnings", "numpy", "pandas"},
}


def _eplus_modules() -> list[pathlib.Path]:
    return sorted(EPLUS_ROOT.rglob("*.py"))


def _module_level_imports(path: pathlib.Path) -> set[str]:
    """Top-level package names imported at module scope (not inside a function)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    return names


def _all_imports(path: pathlib.Path) -> set[str]:
    """Every absolute import anywhere in the module, nested ones included."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    return names


def test_there_are_eplus_modules_to_check():
    assert len(_eplus_modules()) >= 6


@pytest.mark.parametrize("path", _eplus_modules(), ids=lambda p: p.name)
def test_no_module_level_optional_dependency(path: pathlib.Path):
    offending = _module_level_imports(path) & FORBIDDEN_TOP_LEVEL_IMPORTS
    assert not offending, (
        f"{path.relative_to(EPLUS_ROOT)} imports {sorted(offending)} at module level; "
        "the riseup[eplus] extra must be imported lazily inside functions"
    )


@pytest.mark.parametrize("relative,allowed", sorted(PURE_MODULES.items()))
def test_the_pure_modules_import_exactly_what_they_declare(relative, allowed):
    # Exact equality, not a subset: this set is not a place to add names to
    # make a failure go away.
    assert _all_imports(EPLUS_ROOT / relative) == allowed


def test_the_package_imports_without_fastavro(monkeypatch):
    import importlib
    import sys

    monkeypatch.setitem(sys.modules, "fastavro", None)  # makes `import fastavro` raise
    for name in list(sys.modules):
        if name.startswith("riseup.preprocessing.datasets.eplus"):
            monkeypatch.delitem(sys.modules, name)
    module = importlib.import_module("riseup.preprocessing.datasets.eplus.materialize")
    assert callable(module.materialize)


def test_eplus_does_not_import_another_cohorts_adapter():
    # One cohort adapter must not depend on another; the manifest pattern is
    # copied from a vendor pathway, not imported, and the nearest-sample hold E4 also uses
    # lives in the shared `timebase`, not in `datasets/e4/`.
    for path in _eplus_modules():
        text = path.read_text(encoding="utf-8")
        for other in ("aou", "axivity", "e4"):
            assert f"datasets.{other}" not in text and f"from ..{other}" not in text, (path, other)
