"""The demo compartment (``riseup/demo/``): what it may import, and who may import it.

- **Out**: a demo module imports the standard library, ``numpy``, ``pandas``,
  ``scipy``, ``tqdm``, its own package, and a short list of public ``riseup``
  modules (:data:`ALLOWED_RISEUP`), never ``riseup.{models, analysis,
  experiments, viz, dashboard, run}``; and one cohort module, the E4 pathway's
  fixture generator, only from ``riseup/demo/sessions.py`` and only inside a
  function (:data:`COHORT_IMPORTS`).
- **In**: nothing under ``riseup/`` imports the compartment but its runner,
  ``riseup/run/demo.py``, which imports the light package (``riseup.demo``, for
  its kinds) at module level and the builders and the writer inside functions;
  so importing the runner loads no ``riseup.demo`` module but the package
  (checked in a fresh interpreter, as the dashboard imports the runner's parser).
"""

from __future__ import annotations

import ast
import pathlib
import subprocess
import sys

import riseup

RISEUP = pathlib.Path(riseup.__file__).parent
DEMO = RISEUP / "demo"
REPO = RISEUP.parent

#: Third-party packages a demo module may import.
THIRD_PARTY: frozenset[str] = frozenset({"numpy", "pandas", "scipy", "tqdm"})

#: The ``riseup`` modules a demo module may import, beside its own package.
ALLOWED_RISEUP: frozenset[str] = frozenset({
    "riseup.preprocessing.schema",
    "riseup.preprocessing.provenance",
    "riseup.preprocessing.build_settings",
    "riseup.preprocessing.io.canonical",
    "riseup.preprocessing.io.paths",
    "riseup.preprocessing.io.processes",
    "riseup.preprocessing.io.run_marker",
    "riseup.preprocessing.tables.daily",
    "riseup.preprocessing.tables.epochs",
    "riseup.preprocessing.tables.participants",
    "riseup.preprocessing.sensors.accelerometer.sleep_episodes",
    "riseup.preprocessing.sensors.bvp.prv",
    "riseup.preprocessing.sensors.eda.quality",
})

#: The one cohort import, by importer: allowed only inside a function.
COHORT_IMPORTS: dict[str, frozenset[str]] = {
    "riseup/demo/sessions.py": frozenset({"riseup.preprocessing.datasets.e4.synthetic"}),
}

#: The packages a demo module never imports.
FORBIDDEN: tuple[str, ...] = tuple(f"riseup.{name}" for name in ("models", "analysis", "experiments", "viz",
                                                                   "dashboard", "run"))


def _imports(path: pathlib.Path) -> list[tuple[str, bool]]:
    """Every module ``path`` imports, each with whether the import is at module level. ``from X import Y`` counts
    as ``X.Y`` when ``Y`` is a module of ``X`` here, else as ``X``."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    top = {id(node) for node in tree.body}
    out: list[tuple[str, bool]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out += [(alias.name, id(node) in top) for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            for alias in node.names:
                candidate = f"{node.module}.{alias.name}"
                parts = candidate.split(".")
                is_module = parts[0] == "riseup" and (
                    REPO.joinpath(*parts).with_suffix(".py").is_file() or REPO.joinpath(*parts).is_dir())
                out.append((candidate if is_module else node.module, id(node) in top))
    return out


def _demo_modules() -> list[pathlib.Path]:
    return sorted(DEMO.glob("*.py"))


def test_the_compartment_is_found():
    """Every module the sweeps below must reach, the three kinds' builders among them, so a sweep finding none of
    them cannot pass by finding nothing."""
    names = {p.stem for p in _demo_modules()}
    assert {"__init__", "cohort", "minutes", "root", "longitudinal", "episodic", "sessions", "write"} <= names


def test_a_demo_module_imports_only_what_it_may():
    wrong = []
    for path in _demo_modules():
        where = path.relative_to(REPO).as_posix()
        for module, at_top in _imports(path):
            root = module.split(".")[0]
            if root in sys.stdlib_module_names or root in THIRD_PARTY:
                continue
            if module == "riseup.demo" or module.startswith("riseup.demo."):
                continue
            if module in ALLOWED_RISEUP:
                continue
            if module in COHORT_IMPORTS.get(where, ()) and not at_top:
                continue
            wrong.append(f"{where}: {module}" + (" (at module level)" if at_top else ""))
    assert not wrong, "a demo module imports outside the compartment's allow-list:\n  " + "\n  ".join(wrong)


def test_no_demo_module_imports_a_layer_above_preprocessing():
    for path in _demo_modules():
        for module, _ in _imports(path):
            assert not module.startswith(FORBIDDEN), (path.name, module)


def test_only_the_runner_imports_the_compartment():
    importers = {}
    for path in sorted(RISEUP.rglob("*.py")):
        if path.is_relative_to(DEMO):
            continue
        found = [(m, top) for m, top in _imports(path) if m == "riseup.demo" or m.startswith("riseup.demo.")]
        if found:
            importers[path.relative_to(REPO).as_posix()] = found
    assert set(importers) == {"riseup/run/demo.py"}, importers
    at_top = {m for m, top in importers["riseup/run/demo.py"] if top}
    assert at_top == {"riseup.demo"}, "the runner imports the builders and the writer inside functions only"


def test_importing_the_runner_loads_no_demo_module_but_the_package():
    code = ("import sys, riseup.run.demo\n"
            "print(sorted(m for m in sys.modules if m == 'riseup.demo' or m.startswith('riseup.demo.')))")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8",
                            timeout=300, cwd=REPO)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "['riseup.demo']"


def test_the_package_is_light():
    code = ("import sys, riseup\nbefore = set(sys.modules)\nimport riseup.demo\n"
            "print(sorted(set(sys.modules) - before))")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8",
                            timeout=300, cwd=REPO)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "['riseup.demo']"
