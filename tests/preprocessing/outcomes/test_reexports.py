"""The outcome contract's code lives in ``riseup.preprocessing.outcomes``; the old paths only re-export it.

Label files, the label
catalogue, frozen split files and split draws -- read, write, gates, draws --
move from ``riseup/models/data/{labels,split_files,splits}.py`` to
``riseup/preprocessing/outcomes/{labels,split_files,splits}.py``, because
RISE UP's contract is a set of files on a dataset root and ``preprocessing``
delivers it. The logic lives only there (one definition per rule).

The old modules stay, as **re-exports only**: code written against them, and
fingerprinted files that are never edited, name them. So every public name each
old module offers today is still importable from it, and is **the same object**
as the new module's -- a second copy would be a second definition, and a test
that monkeypatched one would miss the other. ``riseup/models`` keeps only
consumption: it defines none of the contract's functions and calls none of its
writers.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import pathlib
import types

import pytest

import riseup

RISEUP_ROOT = pathlib.Path(riseup.__file__).parent
MODELS_ROOT = RISEUP_ROOT / "models"

NEW_PACKAGE = "riseup.preprocessing.outcomes"
OLD_PACKAGE = "riseup.models.data"
MODULES = ("labels", "split_files", "splits")

#: Every public name each old module defined before the move, read from its
#: source: functions, classes, constants and aliases, whether or not its ``__all__`` lists them
#: (``splits.matched_sets_hash`` and ``splits.column_strata`` are imported by name and are not in it).
TODAY_PUBLIC_NAMES: dict[str, tuple[str, ...]] = {
    "labels": (
        "BuiltLabels", "CATALOGUE_FILENAME", "LABELS_DIRNAME", "Labelling", "OCCASION_PREFIX",
        "PLACED_BY_SESSIONS_TABLE", "PLACED_BY_SESSION_ID", "PLACED_BY_SPAN", "RESERVED_SUFFIXES",
        "STATE_SEPARATOR", "kept_states", "label_rows_from_columns", "label_rows_from_participants",
        "labelling_id", "list_labellings", "read_catalogue", "read_labelling", "selections_of",
        "write_catalogue", "write_label_file",
    ),
    "split_files": (
        "FOLD_RECORD_KEY", "FROZEN_BY", "FROZEN_BY_KEY", "FROZEN_RECORD_FILENAME", "FROZEN_RECORD_SUFFIX",
        "FrozenSplit", "MATCHING_RECORD_KEY", "SPLITS_DIRNAME", "SUBSETS_FROM_FOLDS", "SUBSETS_RECORD_KEY",
        "SUBSETS_SUPPLIED", "SUBSET_RECORD_KEY", "add_subsets", "check_matched_sets", "freeze_split",
        "frozen_by_package", "frozen_record_file", "matching_file", "parts_for_store", "read_frozen_split",
        "read_matched_sets", "record_file_in_force", "subsets_from_frozen_folds",
    ),
    "splits": (
        "Assignment", "DEFAULT_MISSING_POLICY", "DEFAULT_STRATEGY", "TASK_FOLD_COLUMN", "FOLD_RULES",
        "FROZEN_STRATEGY", "MATCHED_SET_COLUMNS", "MATCHED_SET_ROLES", "MISSING_POLICIES", "MISSING_STRATUM",
        "PRETRAIN_SETS", "STRATA_JOIN", "STRATEGIES", "STRATEGY_NAMES", "TASK_SETS", "TASK_SET_COLUMN",
        "TASK_SET_SHORT_NAMES", "assign", "assignment_hash", "check_subset_mapping", "column_strata",
        "combine_strata", "default_subset_mapping", "describe", "describe_frozen", "draw_folds",
        "fold_assignment_hash", "folds_from_frame", "format_subset_mapping", "frozen_split_id",
        "hash_unit_interval", "matched_sets_hash", "outer_folds", "parse_balance_column",
        "parse_subset_mapping", "parts_from_frame", "split_id", "subset_assignment_hash",
        "subsets_from_folds", "subsets_from_frame",
    ),
}

#: The contract's writers: one writer per file kind, all in the new modules.
OUTCOME_WRITERS = ("write_label_file", "write_catalogue", "freeze_split", "add_subsets", "subsets_from_frozen_folds")


def _new(module: str) -> types.ModuleType:
    return importlib.import_module(f"{NEW_PACKAGE}.{module}")


def _old(module: str) -> types.ModuleType:
    return importlib.import_module(f"{OLD_PACKAGE}.{module}")


def _old_path(module: str) -> pathlib.Path:
    return MODELS_ROOT / "data" / f"{module}.py"


# --- the new home ---------------------------------------------------------------


def test_the_outcomes_package_is_a_preprocessing_subpackage():
    package = importlib.import_module(NEW_PACKAGE)
    assert pathlib.Path(package.__file__).parent == RISEUP_ROOT / "preprocessing" / "outcomes"
    for module in MODULES:
        assert pathlib.Path(_new(module).__file__) == RISEUP_ROOT / "preprocessing" / "outcomes" / f"{module}.py"


@pytest.mark.parametrize("module", MODULES)
def test_every_public_name_of_today_is_defined_at_the_new_path(module):
    new = _new(module)
    missing = [name for name in TODAY_PUBLIC_NAMES[module] if not hasattr(new, name)]
    assert not missing, f"{NEW_PACKAGE}.{module} lacks {missing}"


@pytest.mark.parametrize("module", MODULES)
def test_the_functions_and_classes_are_defined_in_the_new_module(module):
    """Their ``__module__`` names the new home: the logic was moved, not wrapped."""
    new = _new(module)
    elsewhere = {
        name: obj.__module__
        for name in TODAY_PUBLIC_NAMES[module]
        if (inspect.isfunction(obj := getattr(new, name)) or inspect.isclass(obj))
        and obj.__module__ != f"{NEW_PACKAGE}.{module}"
    }
    assert not elsewhere, f"defined outside {NEW_PACKAGE}.{module}: {elsewhere}"


# --- the old paths: re-exports, the same objects -----------------------------------


@pytest.mark.parametrize("module", MODULES)
def test_every_public_name_of_today_is_still_importable_from_the_old_path(module):
    old = _old(module)
    missing = [name for name in TODAY_PUBLIC_NAMES[module] if not hasattr(old, name)]
    assert not missing, f"{OLD_PACKAGE}.{module} no longer offers {missing}"


@pytest.mark.parametrize("module", MODULES)
def test_the_old_path_hands_out_the_new_modules_objects(module):
    """Identity, not equality: one definition, reached by two names."""
    old, new = _old(module), _new(module)
    different = [name for name in TODAY_PUBLIC_NAMES[module] if getattr(old, name) is not getattr(new, name)]
    assert not different, f"{OLD_PACKAGE}.{module} holds its own copy of {different}"


@pytest.mark.parametrize("module", MODULES)
def test_the_old_module_holds_no_logic(module):
    """Only a docstring, imports and ``__all__``: nothing is defined, computed or wrapped there."""
    tree = ast.parse(_old_path(module).read_text(encoding="utf-8"))
    offending = []
    for i, node in enumerate(tree.body):
        if i == 0 and isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) \
                and isinstance(node.value.value, str):
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if all(isinstance(t, ast.Name) and t.id == "__all__" for t in targets):
                continue
        offending.append(f"line {node.lineno}: {type(node).__name__}")
    assert not offending, (
        f"{_old_path(module).relative_to(RISEUP_ROOT.parent)} must only re-export "
        f"{NEW_PACKAGE}.{module}; it holds {offending}"
    )


@pytest.mark.parametrize("module", MODULES)
def test_the_old_module_re_exports_from_its_new_counterpart(module):
    """It imports its new counterpart (or names from it), and nothing from ``riseup`` outside the new package."""
    tree = ast.parse(_old_path(module).read_text(encoding="utf-8"))
    sources = set()
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            if node.module == NEW_PACKAGE:
                sources.update(f"{NEW_PACKAGE}.{alias.name}" for alias in node.names)
            else:
                sources.add(node.module)
        elif isinstance(node, ast.Import):
            sources.update(alias.name for alias in node.names)
    riseup_sources = {s for s in sources if s.split(".")[0] == "riseup"}
    assert f"{NEW_PACKAGE}.{module}" in riseup_sources, riseup_sources
    assert all(s.startswith(f"{NEW_PACKAGE}.") for s in riseup_sources), riseup_sources


# --- riseup/models keeps only consumption -------------------------------------------


def _models_modules() -> list[pathlib.Path]:
    shims = {_old_path(module) for module in MODULES}
    return [path for path in sorted(MODELS_ROOT.rglob("*.py")) if path not in shims]


def test_models_defines_none_of_the_outcome_contracts_functions_or_classes():
    defined = {
        name
        for module in MODULES
        for name, obj in vars(_new(module)).items()
        if not name.startswith("_") and (inspect.isfunction(obj) or inspect.isclass(obj))
        and obj.__module__ == f"{NEW_PACKAGE}.{module}"
    }
    assert defined, "the new modules define nothing: the sweep would be vacuous"
    offending = []
    for path in _models_modules():
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name in defined:
                offending.append(f"{path.relative_to(RISEUP_ROOT)}: {node.name}")
    assert not offending, (
        "riseup/models defines a function or class of the outcome contract, a second definition: "
        + ", ".join(offending)
    )


def test_models_calls_none_of_the_outcome_writers():
    """Writing a label file, a catalogue or a split is ``preprocessing``'s; ``models`` reads them."""
    offending = []
    for path in _models_modules():
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            name = node.attr if isinstance(node, ast.Attribute) else node.id if isinstance(node, ast.Name) else None
            if name in OUTCOME_WRITERS:
                offending.append(f"{path.relative_to(RISEUP_ROOT)}:{node.lineno}: {name}")
    assert not offending, "riseup/models names an outcome writer:\n  " + "\n  ".join(offending)
