"""The dependency direction between the generic core and the cohort adapters.

The generic core -- ``riseup.models``, ``riseup.analysis``, ``riseup.experiments``,
``riseup.viz``, the generic runners and every shared ``riseup.preprocessing``
module -- serves any cohort, so it must not depend on one. A cohort is a package under
``riseup/preprocessing/datasets/``, **discovered** here rather than listed, so a
new cohort is covered with no edit to this file.

Two allow-lists name the only exceptions, each with its reason (an entry for a cohort whose package
is not in this tree is dropped):

- :data:`COHORT_RUNNERS` -- a cohort's runner is the runner half of its adapter,
  not generic core, and may import its own cohort (and no other);
- :data:`PATHWAY_DISPATCH` -- the dashboard and viz modules that dispatch to a
  pathway's own reader or check, at function scope (an
  adapter is not finished until it works in the dashboard).

Five sweeps:

1. no generic module imports a cohort, at any scope (``ast.walk``);
2. a cohort runner, and a cohort package, imports only its own cohort;
3. every allow-list entry is still live, so an allow-list cannot outgrow the code;
4. in a subprocess, importing the generic core loads no cohort module -- the
   check the AST sweeps cannot make, since an import can be dynamic;
5. every ``riseup.*`` and ``tests.*`` import under ``riseup/`` and ``tests/`` resolves in this
   tree, so a cohort removed from it (All of Us, in the public package) cannot leave a dangling
   import. The only imports allowed to name a module the tree lacks are guarded ones: a pathway
   dispatch of :data:`PATHWAY_DISPATCH` (reached only where ``datasets.pathway_available``), and
   one inside a test function that skips before it (``tests/_requires``).
"""

from __future__ import annotations

import ast
import pathlib
import subprocess
import sys

import pytest

import riseup
from riseup.preprocessing import datasets

RISEUP_ROOT = pathlib.Path(riseup.__file__).parent
REPO_ROOT = RISEUP_ROOT.parent
DATASETS = RISEUP_ROOT / "preprocessing" / "datasets"
DATASETS_PACKAGE = "riseup.preprocessing.datasets"

#: Every cohort: a package directory under ``preprocessing/datasets/``.
COHORTS: tuple[str, ...] = tuple(sorted(
    path.name for path in DATASETS.iterdir()
    if path.is_dir() and (path / "__init__.py").exists() and not path.name.startswith("_")
))

#: A cohort runner and the one cohort it is the runner half of.
COHORT_RUNNERS: dict[str, str] = {
    "riseup.run.aou": "aou",
    "riseup.run.aou_materialize": "aou",
    "riseup.run.e4": "e4",
    "riseup.run.eplus": "eplus",
    "riseup.run.eplus_materialize": "eplus",
    "riseup.run.axivity": "axivity",
}

#: ``(importing module, imported cohort module)`` -> why it is allowed. Each
#: must stay at function scope, so importing the module loads no cohort.
PATHWAY_DISPATCH: dict[tuple[str, str], str] = {
    ("riseup.dashboard.cache", "riseup.preprocessing.datasets.aou.workbench"):
        "the AoU pathway's cache bucket, resolved only when the AoU pathway is shown",
    ("riseup.dashboard.cache", "riseup.preprocessing.datasets.eplus.materialize"):
        "the EmbracePlus pathway's segment-index state, read only for that pathway",
    ("riseup.dashboard.tabs.preprocess", "riseup.preprocessing.datasets.aou.compliance"):
        "the AoU cache check, which is outside the get_root_check registry",
    ("riseup.viz.views.preprocess", "riseup.preprocessing.datasets.aou.compliance"):
        "the AoU cache check, which is outside the get_root_check registry",
    ("riseup.viz.views.preprocess", "riseup.preprocessing.datasets.aou.adapt"):
        "a stopped All of Us build's resolution, its cache's own, which its record does not state; read only for an "
        "All of Us record",
    ("riseup.viz.views.preprocess", "riseup.preprocessing.datasets.eplus.materialize"):
        "whether a stopped EmbracePlus build's tables were made from an index built since (the eplus command's "
        "refusal); read only for an EmbracePlus record",
    ("riseup.viz.views.preprocess", "riseup.preprocessing.datasets.eplus.sessions"):
        "the optional tables an EmbracePlus build writes, as its runner passes them; read only for an EmbracePlus "
        "record",
    ("riseup.preprocessing.build_cost", "riseup.preprocessing.datasets.e4.fetch"):
        "a build's cost (its time and memory) lists an E4 root's recordings and stream files through its pathway's fetch",
    ("riseup.preprocessing.build_cost", "riseup.preprocessing.datasets.axivity.fetch"):
        "a build's cost lists an Axivity root's recordings through its pathway's fetch",
    ("riseup.preprocessing.build_cost", "riseup.preprocessing.datasets.eplus.fetch"):
        "a build's cost reads an EmbracePlus root's segment index through its pathway's fetch",
    ("riseup.viz.views.raw", "riseup.preprocessing.datasets.axivity.fetch"):
        "the Raw signal view reads an Axivity recording through its pathway's fetch",
    ("riseup.viz.views.raw", "riseup.preprocessing.datasets.axivity.adapt"):
        "the Raw signal view shapes an Axivity recording through its pathway's adapt",
    ("riseup.viz.views.raw", "riseup.preprocessing.datasets.e4.fetch"):
        "the Raw signal view reads an E4 session through its pathway's fetch",
    ("riseup.viz.views.raw", "riseup.preprocessing.datasets.e4.adapt"):
        "the Raw signal view shapes an E4 session through its pathway's adapt",
    ("riseup.viz.views.raw", "riseup.preprocessing.datasets.eplus.fetch"):
        "the Raw signal view reads an EmbracePlus deployment through its pathway's fetch",
    ("riseup.viz.views.raw", "riseup.preprocessing.datasets.eplus.adapt"):
        "the Raw signal view shapes an EmbracePlus deployment through its pathway's adapt",
    ("riseup.demo.sessions", "riseup.preprocessing.datasets.e4.synthetic"):
        "the demo's sessions root writes its recordings with the E4 pathway's own fixture generator",
}


# --- the import graph, from source ------------------------------------------


def _module_name(path: pathlib.Path) -> str:
    parts = list(path.relative_to(REPO_ROOT).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _modules() -> dict[str, pathlib.Path]:
    return {_module_name(path): path for path in sorted(RISEUP_ROOT.rglob("*.py"))}


def _imports(module: str, path: pathlib.Path) -> list[tuple[str, bool]]:
    """Every module ``module`` imports, at any scope, with whether it is top-level.

    ``from a.b import c`` yields both ``a.b`` and ``a.b.c`` (``c`` may be a
    submodule); relative imports are resolved against the module's package.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    top_level = {id(node) for node in tree.body}
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    found: list[tuple[str, bool]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")
                base = base[: len(base) - (node.level - 1)]
                stem = ".".join(base + ([node.module] if node.module else []))
            else:
                stem = node.module or ""
            names = [stem] + [f"{stem}.{alias.name}" for alias in node.names]
        else:
            continue
        found += [(name, id(node) in top_level) for name in names]
    return found


def _cohort_of(module: str) -> str | None:
    """The cohort a module belongs to, or ``None`` for a generic one."""
    for cohort in COHORTS:
        prefix = f"{DATASETS_PACKAGE}.{cohort}"
        if module == prefix or module.startswith(prefix + "."):
            return cohort
    return None


def _cohort_imports() -> dict[str, list[tuple[str, bool]]]:
    """Per importing module, the cohort modules it imports (outside its own cohort)."""
    found: dict[str, list[tuple[str, bool]]] = {}
    for module, path in _modules().items():
        own = _cohort_of(module)
        hits = [
            (name, top) for name, top in _imports(module, path)
            if _cohort_of(name) is not None and _cohort_of(name) != own
        ]
        if hits:
            found[module] = hits
    return found


def _generic(module: str) -> bool:
    return _cohort_of(module) is None and module not in COHORT_RUNNERS


#: Every pathway dispatch, before :data:`PATHWAY_DISPATCH` keeps only the cohorts on disk: sweep 5 lets
#: one of an absent cohort name a module the tree lacks.
DECLARED_DISPATCH: dict[tuple[str, str], str] = dict(PATHWAY_DISPATCH)

# A cohort absent from this tree (All of Us, which the public package leaves out) keeps no allow-list entry.
COHORT_RUNNERS = {module: cohort for module, cohort in COHORT_RUNNERS.items() if cohort in COHORTS}
PATHWAY_DISPATCH = {key: why for key, why in PATHWAY_DISPATCH.items() if _cohort_of(key[1]) is not None}


# --- the sweeps --------------------------------------------------------------


def test_the_cohorts_are_discovered():
    """Guard against an empty glob passing every sweep vacuously.

    All of Us is among them exactly where its pathway is installed: the disk and
    ``datasets.pathway_available`` give the one answer.
    """
    assert {"axivity", "e4", "eplus"} <= set(COHORTS)
    assert ("aou" in COHORTS) == datasets.pathway_available("aou")
    assert all(datasets.pathway_available(cohort) for cohort in COHORTS)


def test_no_generic_module_imports_a_cohort():
    """Sweep 1: at any scope, except an allow-listed pathway dispatch inside a function."""
    offending = []
    for module, hits in _cohort_imports().items():
        if not _generic(module):
            continue
        for name, top in hits:
            allowed = (module, name) in PATHWAY_DISPATCH or any(
                key[0] == module and key[1].startswith(name + ".") for key in PATHWAY_DISPATCH
            )
            if not allowed or top:
                offending.append(f"{module} -> {name}{' (module level)' if top else ''}")
    assert not offending, (
        "the generic core imports a cohort adapter:\n  " + "\n  ".join(sorted(set(offending)))
        + "\nMove the shared name out of the adapter (to preprocessing.schema or "
        "preprocessing.io), or, for a dashboard/viz pathway dispatch, import it inside the "
        "function and add it to PATHWAY_DISPATCH with its reason."
    )


def test_a_cohort_runner_or_package_imports_only_its_own_cohort():
    """Sweep 2."""
    offending = []
    for module, hits in _cohort_imports().items():
        own = COHORT_RUNNERS.get(module, _cohort_of(module))
        if own is None:
            continue  # generic: sweep 1
        offending += [f"{module} -> {name}" for name, _ in hits if _cohort_of(name) != own]
    assert not offending, "a cohort imports another cohort:\n  " + "\n  ".join(sorted(set(offending)))


def test_every_allow_list_entry_is_still_live():
    """Sweep 3: an entry the code no longer needs is removed, not kept "just in case"."""
    modules = _modules()
    stale = [module for module in COHORT_RUNNERS if module not in modules]
    for module, cohort in COHORT_RUNNERS.items():
        if module in modules and not any(
            _cohort_of(name) == cohort for name, _ in _imports(module, modules[module])
        ):
            stale.append(f"{module} (imports no {cohort} module)")
    dispatch = _cohort_imports()
    for importer, imported in PATHWAY_DISPATCH:
        if imported not in {name for name, _ in dispatch.get(importer, [])}:
            stale.append(f"{importer} -> {imported}")
    assert not stale, "stale allow-list entries:\n  " + "\n  ".join(stale)


def _generic_runners() -> list[str]:
    return sorted(
        module for module in _modules()
        if module.startswith("riseup.run.") and not module.rpartition(".")[2].startswith("_")
        and module not in COHORT_RUNNERS
    )


@pytest.mark.parametrize(
    "target", ["riseup.models", "riseup.analysis", "riseup.experiments", "riseup.viz", *_generic_runners()],
)
def test_importing_the_generic_core_loads_no_cohort(target):
    """Sweep 4, in a fresh interpreter: what the AST cannot see (a dynamic import)."""
    code = (
        "import importlib, sys\n"
        f"importlib.import_module({target!r})\n"
        f"print('\\n'.join(sorted(m for m in sys.modules if m.startswith({DATASETS_PACKAGE + '.'!r}))))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO_ROOT, check=False, encoding="utf-8",
    )
    assert result.returncode == 0, result.stderr[-2000:]
    loaded = [name for name in result.stdout.split() if _cohort_of(name) is not None]
    assert not loaded, f"importing {target} loads cohort modules: {loaded}"


def test_the_generic_runners_are_discovered():
    runners = _generic_runners()
    assert {"riseup.run.windowing", "riseup.run.experiment", "riseup.run.pretrain"} <= set(runners)
    assert not set(runners) & set(COHORT_RUNNERS)


# --- sweep 5: every import resolves -------------------------------------------------------------

#: What a test calls, or the mark it carries, to skip before it imports a module a tree may lack.
SKIP_GUARDS = frozenset({"require_aou", "require_path", "needs_aou", "needs_path", "importorskip", "skip", "skipif"})

#: The packages whose imports sweep 5 resolves.
SWEPT = ("riseup", "tests")


def _module_file(module: str) -> pathlib.Path | None:
    """The file of a ``riseup.*`` or ``tests.*`` module in this tree, or ``None`` when the tree lacks it."""
    base = REPO_ROOT.joinpath(*module.split("."))
    for path in (base.with_suffix(".py"), base / "__init__.py"):
        if path.is_file():
            return path
    return None


def _bound_names(path: pathlib.Path) -> set[str] | None:
    """The names a module binds outside its functions and classes, or ``None`` when it may bind any."""
    names: set[str] = set()
    stack = list(ast.parse(path.read_text(encoding="utf-8")).body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name == "__getattr__":
                return None
            names.add(node.name)
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if any(alias.name == "*" for alias in node.names):
                return None
            names |= {alias.asname or alias.name.split(".")[0] for alias in node.names}
            continue
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
        stack.extend(ast.iter_child_nodes(node))
    return names


def _imported(node: ast.AST, package: str) -> list[str]:
    """The ``riseup.*``/``tests.*`` names an import (or a constant ``import_module``) asks for that the tree lacks."""
    if isinstance(node, ast.Import):
        wanted = [alias.name for alias in node.names]
        return [name for name in wanted if name.split(".")[0] in SWEPT and _module_file(name) is None]
    if isinstance(node, ast.Call):
        name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", None)
        if name != "import_module" or not node.args or not isinstance(node.args[0], ast.Constant):
            return []
        target = node.args[0].value
        if not isinstance(target, str) or target.split(".")[0] not in SWEPT:
            return []
        return [target] if _module_file(target) is None else []
    if not isinstance(node, ast.ImportFrom):
        return []
    if node.level:
        base = package.split(".")
        stem = ".".join(base[: len(base) - (node.level - 1)] + ([node.module] if node.module else []))
    else:
        stem = node.module or ""
    if stem.split(".")[0] not in SWEPT:
        return []
    parent = _module_file(stem)
    if parent is None:
        return [stem]
    bound = _bound_names(parent)
    return [
        f"{stem}.{alias.name}" for alias in node.names
        if alias.name != "*" and _module_file(f"{stem}.{alias.name}") is None
        and bound is not None and alias.name not in bound
    ]


def _guarded(function: ast.FunctionDef | ast.AsyncFunctionDef | None, line: int) -> bool:
    """Whether a test function skips, by a mark or a call before ``line``, before it reaches an import there."""
    if function is None:
        return False

    def names(nodes) -> set[str]:
        return {n.id if isinstance(n, ast.Name) else n.attr for tree in nodes for n in ast.walk(tree)
                if isinstance(n, (ast.Name, ast.Attribute))}

    if names(function.decorator_list) & SKIP_GUARDS:
        return True
    calls = [n for n in ast.walk(function) if isinstance(n, ast.Call) and n.lineno < line]
    return bool(names(call.func for call in calls) & SKIP_GUARDS)


def _dangling_imports() -> list[str]:
    found = []
    for path in sorted(p for root in SWEPT for p in (REPO_ROOT / root).rglob("*.py")):
        module = _module_name(path)
        package = module if path.name == "__init__.py" else module.rpartition(".")[0]
        tree = ast.parse(path.read_text(encoding="utf-8"))
        enclosing: dict[int, ast.FunctionDef | ast.AsyncFunctionDef] = {}
        for function in ast.walk(tree):
            if isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for node in ast.walk(function):
                    enclosing.setdefault(id(node), function)  # outermost first: a test, not its closure
        for node in ast.walk(tree):
            for missing in _imported(node, package):
                function = enclosing.get(id(node))
                dispatch = function is not None and any(
                    importer == module and (imported == missing or imported.startswith(missing + "."))
                    and _cohort_of(imported) is None
                    for importer, imported in DECLARED_DISPATCH
                )
                if dispatch or (path.parts[len(REPO_ROOT.parts)] == "tests" and _guarded(function, node.lineno)):
                    continue
                found.append(f"{path.relative_to(REPO_ROOT).as_posix()}:{node.lineno} {missing}")
    return found


def test_every_import_resolves():
    """Sweep 5: nothing imports a module, or a name, the tree lacks, unless it is guarded."""
    dangling = _dangling_imports()
    assert not dangling, (
        "imports of modules or names this tree lacks:\n  " + "\n  ".join(dangling)
        + "\nA module a tree may lack (All of Us's, absent from the public package) is imported only inside a "
        "function: in riseup/, a PATHWAY_DISPATCH entry reached through datasets.pathway_available; in tests/, a "
        "test that skips first (tests/_requires: needs_aou, require_aou, needs_path, require_path)."
    )


def test_the_import_sweep_sees_a_dangling_import(tmp_path, monkeypatch):
    """Sweep 5 is not blind: a module the tree lacks, a name its module does not bind, and an unguarded test."""
    tree = ast.parse(
        "from riseup.preprocessing.datasets import no_such_cohort\n"
        "from riseup.preprocessing import no_such_module\n"
        "import riseup.no_such_package\n"
        "from riseup.preprocessing.datasets import pathway_available\n"
        "def test_x():\n    from tests.no_such_helper import build\n"
    )
    missing = [name for node in ast.walk(tree) for name in _imported(node, "tests")]
    assert missing == ["riseup.preprocessing.datasets.no_such_cohort", "riseup.preprocessing.no_such_module",
                       "riseup.no_such_package", "tests.no_such_helper"]
    (function,) = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    assert not _guarded(function, function.body[0].lineno)
    guarded = ast.parse("def test_x():\n    require_aou()\n    from tests.no_such_helper import build\n").body[0]
    assert _guarded(guarded, guarded.body[1].lineno)
