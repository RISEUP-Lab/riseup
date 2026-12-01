"""``datasets/layout.py`` names the generic layout's folders for every pathway."""

import ast
from pathlib import Path

import riseup.preprocessing.datasets as datasets_package
from riseup.preprocessing.datasets import layout

DATASETS_ROOT = Path(datasets_package.__file__).resolve().parent


def test_the_sourcedata_folder_name_is_bound_only_in_layout():
    # A second binding would let one pathway list a folder the others no longer use.
    binding = sorted(
        f"{path.relative_to(DATASETS_ROOT)}:{node.lineno}"
        for path in DATASETS_ROOT.rglob("*.py")
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, (ast.Assign, ast.AnnAssign))
        and isinstance(node.value, ast.Constant)
        and node.value.value == layout.SOURCEDATA_DIR
    )
    assert [site.split(":")[0] for site in binding] == ["layout.py"], binding
