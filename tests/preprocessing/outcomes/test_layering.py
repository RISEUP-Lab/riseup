"""The outcome modules sit in ``preprocessing``, below every layer that reads them.

The reason for the move: ``viz``
may not import ``models`` (``tests/dashboard/test_import_purity.py``), so today
the dashboard cannot read a label file. Once the reader lives in
``riseup.preprocessing.outcomes``, ``viz`` reaches it with no ``models`` in
the process, which holds only while ``preprocessing`` imports nothing from the
layers above it (each layer imports only downward;
``preprocessing`` imports no ``models``).

Two checks, as ``tests/test_dependency_direction.py`` makes them: an AST sweep
of every ``preprocessing`` module (at any scope, so a lazy import inside a
function is caught), and a fresh interpreter that imports the modules and reads
a label file, then lists what was loaded (what an AST cannot see).
"""

from __future__ import annotations

import ast
import pathlib
import subprocess
import sys
import textwrap

import pytest

import riseup

RISEUP_ROOT = pathlib.Path(riseup.__file__).parent
REPO_ROOT = RISEUP_ROOT.parent
PREPROCESSING_ROOT = RISEUP_ROOT / "preprocessing"
NEW_PACKAGE = "riseup.preprocessing.outcomes"

#: The packages above ``preprocessing``: what it may never import.
LAYERS_ABOVE = ("riseup.models", "riseup.analysis", "riseup.experiments", "riseup.viz", "riseup.dashboard",
                "riseup.run")


def _module_name(path: pathlib.Path) -> str:
    parts = list(path.relative_to(REPO_ROOT).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _imports(path: pathlib.Path) -> set[str]:
    """Every module imported anywhere in the file; ``from a import b`` gives ``a`` and ``a.b``, relative resolved."""
    module = _module_name(path)
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")
                base = base[: len(base) - (node.level - 1)]
                stem = ".".join(base + ([node.module] if node.module else []))
            else:
                stem = node.module or ""
            names.add(stem)
            names.update(f"{stem}.{alias.name}" for alias in node.names)
    return names


def _above(name: str) -> bool:
    return any(name == layer or name.startswith(f"{layer}.") for layer in LAYERS_ABOVE)


def test_the_outcome_modules_are_in_the_sweep():
    found = {_module_name(p) for p in PREPROCESSING_ROOT.rglob("*.py")}
    assert {f"{NEW_PACKAGE}.labels", f"{NEW_PACKAGE}.split_files", f"{NEW_PACKAGE}.splits"} <= found


@pytest.mark.parametrize(
    "path", sorted(PREPROCESSING_ROOT.rglob("*.py")), ids=lambda p: str(p.relative_to(PREPROCESSING_ROOT)),
)
def test_preprocessing_imports_nothing_from_the_layers_above_it(path):
    offending = sorted(name for name in _imports(path) if _above(name))
    assert not offending, (
        f"{path.relative_to(REPO_ROOT)} imports {offending}. preprocessing is the bottom layer: the "
        "outcome contract's code lives here so that viz can read a label file without models."
    )


def _loaded_above(code: str, *, importer: str | None = None) -> list[str]:
    """Run ``code`` in a fresh interpreter; the ``riseup`` modules above ``preprocessing`` it loaded.

    ``importer`` is a layer the code imports on purpose (``riseup.viz``), left out of the answer.
    """
    probe = textwrap.dedent(code) + textwrap.dedent(f"""
        import sys
        print("\\n".join(sorted(m for m in sys.modules if m.startswith("riseup."))))
    """)
    result = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, cwd=REPO_ROOT,
                            check=False, encoding="utf-8")
    assert result.returncode == 0, result.stderr[-3000:]
    return [name for name in result.stdout.split()
            if _above(name) and not (importer and (name == importer or name.startswith(f"{importer}.")))]


@pytest.mark.parametrize("module", [NEW_PACKAGE, f"{NEW_PACKAGE}.labels", f"{NEW_PACKAGE}.split_files",
                                    f"{NEW_PACKAGE}.splits"])
def test_importing_an_outcome_module_loads_no_layer_above_preprocessing(module):
    loaded = _loaded_above(f"import importlib\nimportlib.import_module({module!r})\n")
    assert not loaded, f"importing {module} loads {loaded}"


def test_viz_reads_a_label_file_with_no_models_in_the_process(tmp_path):
    """What ``viz`` needs for the dashboard: list the labellings, read the catalogue, read one file.

    Read in the child too, not only imported, so a lazy import of ``models``
    inside the reader is caught.
    """
    labels_dir = tmp_path / "labels"
    labels_dir.mkdir()
    code = f"""
        import pandas as pd
        import riseup.viz
        from riseup.preprocessing.outcomes.labels import list_labellings, read_catalogue, read_labelling

        root = {str(tmp_path)!r}
        rows = pd.DataFrame({{
            "participant_id": pd.array(["p1", "p2"], dtype="string"),
            "label_start": pd.to_datetime(["2022-01-01", "2022-01-01"]),
            "label_end": pd.to_datetime(["2022-01-31", "2022-01-31"]),
            "label_state": pd.array(["case", "control"], dtype="string"),
        }})
        rows.to_parquet(root + "/labels/demo_trait.parquet", index=False)
        assert read_catalogue(root) is None
        assert list(list_labellings(root)["name"]) == ["demo_trait"]
        got = read_labelling(root, "demo_trait")
        assert got.kept_states == ("case", "control"), got.kept_states
        assert len(got.rows) == 2
    """
    loaded = _loaded_above(code, importer="riseup.viz")
    assert not loaded, f"reading a label file from riseup.viz through {NEW_PACKAGE}.labels loads {loaded}"
