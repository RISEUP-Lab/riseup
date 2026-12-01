"""``riseup.experiments`` sits above ``models`` and ``analysis``: only the runners and the dashboard import it.

``models`` and ``analysis`` talk through the run store, never through imports,
and the one place they meet in code is this
package. If either imported it, the
package would become a dependency of the layers it joins and the separation it
exists to keep would be gone.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

import riseup

RISEUP_ROOT = pathlib.Path(riseup.__file__).parent
PACKAGE = "riseup.experiments"
EXPERIMENTS_ROOT = RISEUP_ROOT / "experiments"

#: The packages allowed to import ``riseup.experiments``: the runners, the dashboard, and itself.
ALLOWED = ("riseup.run", "riseup.dashboard", PACKAGE)


def _module_name(path: pathlib.Path) -> str:
    parts = list(path.relative_to(RISEUP_ROOT.parent).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _modules() -> list[pathlib.Path]:
    return sorted(RISEUP_ROOT.rglob("*.py"))


def _targets(path: pathlib.Path) -> set[str]:
    """Every name the file imports, at any scope: ``from X import Y`` gives both ``X`` and ``X.Y``,
    so ``from riseup import experiments`` is seen as ``riseup.experiments``."""
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module)
            names.update(f"{node.module}.{alias.name}" for alias in node.names)
    return names


def _imports(path: pathlib.Path, package: str) -> set[str]:
    return {n for n in _targets(path) if n == package or n.startswith(package + ".")}


def _allowed(module: str) -> bool:
    return any(module == p or module.startswith(p + ".") for p in ALLOWED)


def test_there_are_modules_to_check():
    assert len(_modules()) >= 100 and (EXPERIMENTS_ROOT / "pipeline.py").exists()


@pytest.mark.parametrize("path", [p for p in _modules() if not _allowed(_module_name(p))],
                         ids=lambda p: str(p.relative_to(RISEUP_ROOT)))
def test_only_the_runners_and_the_dashboard_import_the_experiments_package(path):
    offending = _imports(path, PACKAGE)
    assert not offending, (
        f"{path.relative_to(RISEUP_ROOT)} imports {sorted(offending)}. riseup.experiments joins models and "
        "analysis, so neither may depend on it, and nothing below the runners and the dashboard may either.")


def test_the_rule_is_live_the_experiment_runner_imports_the_package():
    """Guard against the sweep passing because nothing imports the package at all."""
    assert _imports(RISEUP_ROOT / "run" / "experiment.py", PACKAGE)


@pytest.mark.parametrize("path", sorted(EXPERIMENTS_ROOT.rglob("*.py")), ids=lambda p: p.name)
def test_the_package_imports_neither_torch_nor_streamlit(path):
    """Torch is the runner's to load, and only when the spec may run a model on it (``models.registry.needs_torch``):
    XGBoost must not share a process with a torch that has run threaded work. Streamlit is the
    dashboard's alone."""
    assert not _imports(path, "torch") and not _imports(path, "streamlit")
