"""The layering rules for ``riseup/viz/`` and ``riseup/dashboard/``, pinned.

Both rules are stated in the two packages' module docstrings. A docstring
does not survive four workstreams; an assertion on the import graph does. This
is the same kind of AST sweep that holds a pathway's optional extras to imports
inside a function (``tests/preprocessing/datasets/eplus/test_import_purity.py``).

Two rules:

1. **Nothing may import from ``riseup.dashboard``.** It is the only package
   allowed to depend on all the others, which only means anything if the
   dependency is one-directional.
2. **Only ``riseup/dashboard/`` may import ``streamlit``.** ``riseup/viz/``
   stays importable and testable with neither streamlit nor the dashboard
   extra installed, which keeps the framework swappable and every view model
   unit-testable with no browser.
"""

from __future__ import annotations

import ast
import pathlib
import subprocess
import sys

import pytest

import riseup as _riseup_package
import riseup.dashboard as _dashboard_package
import riseup.viz as _viz_package

RISEUP_ROOT = pathlib.Path(_riseup_package.__file__).parent
VIZ_ROOT = pathlib.Path(_viz_package.__file__).parent
DASHBOARD_ROOT = pathlib.Path(_dashboard_package.__file__).parent


def _modules(root: pathlib.Path) -> list[pathlib.Path]:
    return sorted(root.rglob("*.py"))


def _module_level_imports(path: pathlib.Path) -> set[str]:
    """Top-level package names imported at module scope (not inside a function)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in tree.body:  # module scope only -- nested imports are the point
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    return names


def _imports_package(path: pathlib.Path, package: str) -> set[str]:
    """Every import of ``package`` or a submodule of it, from anywhere in the file.

    Comparing a dotted name against a bare package name is the mistake this
    exists to prevent: ``import streamlit.web`` contributes the dotted name
    ``"streamlit.web"``, so ``"streamlit" in names`` is False and a rule
    written that way passes while the import it forbids is right there.
    """
    return {
        name
        for name in _dotted_imports(path)
        if name == package or name.startswith(f"{package}.")
    }


def _dotted_imports(path: pathlib.Path) -> set[str]:
    """Every dotted module path imported anywhere, module scope or nested.

    ``ast.walk`` rather than ``tree.body``, because "nothing may import from
    the dashboard" is absolute: a lazy import inside a function would break the
    rule exactly as thoroughly as one at the top of the file.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module)
    return names


def _dotted_targets(path: pathlib.Path) -> set[str]:
    """Like :func:`_dotted_imports`, but resolving ``from X import Y`` to ``X.Y``.

    :func:`_dotted_imports` keeps only ``X``, which is all the "nothing may
    import from the dashboard" rules need -- importing *anything* from a package
    is the violation. A rule that permits one submodule and forbids its siblings
    needs the name too, so this reports both ``X`` and ``X.Y``.

    ``Y`` may be a symbol rather than a submodule (``from riseup.models import
    schema`` vs ``from riseup.models.schema import SchemaError``). Reporting both
    forms is deliberate: it costs a false name that matches nothing, and it
    means a rule cannot be evaded by importing a submodule's contents directly.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module)
            names.update(f"{node.module}.{alias.name}" for alias in node.names)
    return names


# --- rule 1: the dependency direction ---------------------------------------


def test_there_are_modules_to_check():
    """Guard against the whole file silently passing over an empty glob."""
    assert len(_modules(VIZ_ROOT)) >= 2
    assert len(_modules(DASHBOARD_ROOT)) >= 6
    assert len(_modules(RISEUP_ROOT)) >= 100


@pytest.mark.parametrize(
    "path",
    [p for p in _modules(RISEUP_ROOT) if DASHBOARD_ROOT not in p.parents],
    ids=lambda p: p.name,
)
def test_nothing_outside_the_dashboard_imports_from_it(path: pathlib.Path):
    offending = _imports_package(path, "riseup.dashboard")
    assert not offending, (
        f"{path.relative_to(RISEUP_ROOT)} imports {sorted(offending)}. The "
        "dashboard is the only package that may import from all the others, and "
        "nothing may import from the dashboard -- otherwise the orchestrator "
        "becomes a dependency and the layering it exists to express is gone."
    )


@pytest.mark.parametrize("path", _modules(VIZ_ROOT), ids=lambda p: p.name)
def test_viz_does_not_import_analysis_or_models(path: pathlib.Path):
    """Otherwise "visualise the analysis results" drags the stack into viz.

    ``viz/views/`` reads *stores*, which is a preprocessing concern. Analysis
    and model outputs arrive as frames produced by their own modules and are
    handed straight to ``render/``, so rendering one needs no dependency here.
    """
    offending = {
        name
        for name in _dotted_imports(path)
        if name.startswith(("riseup.analysis", "riseup.models"))
    }
    assert not offending, f"{path.name} imports {sorted(offending)}"


ANALYSIS_ROOT = RISEUP_ROOT / "analysis"


@pytest.mark.parametrize("path", _modules(ANALYSIS_ROOT), ids=lambda p: p.name)
def test_analysis_imports_only_the_models_contract_never_its_implementation(
    path: pathlib.Path,
):
    """``analysis -> preprocessing, and models.schema ONLY``.

    The producer owns the contract -- the same shape as ``models ->
    preprocessing.schema``. 🛑 The exemption is for ``models.schema`` and nothing
    else: an analysis that imported a *model* would make "compare N runs" depend
    on which models were installed, when the whole point is that the two
    packages talk through a store on disk.

    ``models.io`` is permitted too, because reading a run directory is reading
    the store, not the implementation -- it imports no architecture and no torch.
    """
    permitted = ("riseup.models.schema", "riseup.models.io")
    offending = {
        name
        for name in _dotted_targets(path)
        # `riseup.models` itself is the bare package of a `from riseup.models
        # import schema`, which `_dotted_targets` also reports as
        # `riseup.models.schema` -- the specific name is what the rule is about.
        if name.startswith("riseup.models.") and not name.startswith(permitted)
    }
    assert not offending, (
        f"{path.name} imports {sorted(offending)}. `analysis` may import "
        "`models.schema` (the contract) and `models.io` (the store), never a "
        "model."
    )


@pytest.mark.parametrize("path", _modules(ANALYSIS_ROOT), ids=lambda p: p.name)
def test_analysis_never_imports_torch(path: pathlib.Path):
    """A claim is made about numbers on disk, not about a network.

    This is what lets ``analysis`` run in an environment where the model cannot
    -- and it is why a metric family is chosen from ``output_kind`` rather than
    by asking a model what it produced.
    """
    offending = {n for n in _dotted_imports(path) if n.split(".")[0] == "torch"}
    assert not offending, f"{path.name} imports {sorted(offending)}"


# --- rule 2: who may import streamlit ---------------------------------------


@pytest.mark.parametrize("path", _modules(VIZ_ROOT), ids=lambda p: p.name)
def test_viz_never_imports_streamlit(path: pathlib.Path):
    """Not at module level and not inside a function.

    A ``@st.cache_data`` in the library would be a streamlit dependency in the
    library, which is the concrete form this mistake takes. The decorators live
    in ``riseup/dashboard/cache.py``, wrapping the pure function.
    """
    offending = _imports_package(path, "streamlit")
    assert not offending, (
        f"{path.relative_to(VIZ_ROOT)} imports {sorted(offending)}. The caching decorators "
        "belong to the application: this library must stay importable and "
        "testable with neither streamlit nor the dashboard extra installed."
    )


@pytest.mark.parametrize(
    "path",
    [p for p in _modules(RISEUP_ROOT) if DASHBOARD_ROOT not in p.parents],
    ids=lambda p: p.name,
)
def test_only_the_dashboard_imports_streamlit(path: pathlib.Path):
    """The rule stated positively, over the whole package."""
    offending = _imports_package(path, "streamlit")
    assert not offending, (
        f"{path.relative_to(RISEUP_ROOT)} imports {sorted(offending)}, which only "
        "riseup/dashboard/ may do."
    )


def test_the_dashboard_package_root_imports_no_streamlit():
    """``import riseup.dashboard`` must work without the extra installed.

    The console script is installed whether or not the extra is, so it has to
    be able to load far enough to say which extra is missing. A streamlit
    import in ``__init__.py`` would replace that sentence with a traceback.
    """
    assert "streamlit" not in _module_level_imports(DASHBOARD_ROOT / "__init__.py")


def test_the_console_entry_point_imports_streamlit_lazily():
    """``cli.py`` is reached before the extra is known to be present."""
    assert "streamlit" not in _module_level_imports(DASHBOARD_ROOT / "cli.py")
    assert _imports_package(DASHBOARD_ROOT / "cli.py", "streamlit"), (
        "cli.run must import streamlit somewhere -- if this fails the lazy "
        "import was removed rather than moved."
    )


#: The packages of the ``models`` extra that ``riseup[dashboard]`` alone does not install, by the name each is
#: imported under (scikit-learn, h5py and Pillow come with it, through scikit-digital-health and Streamlit).
ONLY_IN_THE_MODELS_EXTRA = ("einops", "pydantic", "ruamel", "safetensors", "schedulefree", "skops", "tensorboard",
                            "torch", "torchaudio", "torchinfo", "torchvision", "wandb")

_PAGE_WITHOUT_THE_MODELS_EXTRA = """
import sys
class Without:  # a finder that does not find the packages named, as where they are not installed
    def __init__(self, finder):
        self.finder = finder
    def find_spec(self, name, path=None, target=None):
        return None if name.partition(".")[0] in sys.argv[2:] else self.finder.find_spec(name, path, target)
    def __getattr__(self, name):
        return getattr(self.finder, name)
sys.meta_path[:] = [Without(finder) for finder in sys.meta_path]
from streamlit.testing.v1 import AppTest
page = AppTest.from_file(sys.argv[1], default_timeout=300).run()
assert not page.exception, [e.message for e in page.exception]
print(*[tab.label for tab in page.tabs], sep="\\n")
"""


def test_the_dashboard_starts_without_the_models_extra():
    """``riseup[dashboard]`` alone starts the dashboard, every tab in place: processing recordings and reading tables
    need no modelling library, and Study design says what to install when a study is designed. The page is drawn in a
    process of its own, because in this one the modelling library is already imported."""
    drawn = subprocess.run([sys.executable, "-c", _PAGE_WITHOUT_THE_MODELS_EXTRA, str(DASHBOARD_ROOT / "app.py"),
                            *ONLY_IN_THE_MODELS_EXTRA], capture_output=True, text=True, encoding="utf-8", check=False)
    assert drawn.returncode == 0, drawn.stderr[-3000:]
    assert {"Dataset", "Preprocess", "Explore", "Study design", "Models", "Results"} <= set(drawn.stdout.splitlines())
