"""The run and model stores' two refusals at their edge (``io/runs.py``, "Two refusals at the store's edge").

Each prevents a failure that reports *success*:

- **a bucket URI with no filesystem.** ``pathlib.Path("gs://b/k")`` is the relative local path ``gs:/b/k``, so a
  store handed one would write a directory named ``gs:`` on the machine's own disk and return: individual-level
  data outside the bucket. A sweep holds every function of ``io/runs.py`` and ``io/artifacts.py``
  that reads, writes or lists to calling ``paths.location`` first, and a sample is called to show the refusal and
  that nothing lands;
- **rows naming another run.** ``run_id`` is the directory and a column; the table gate checks the column's form,
  which another run's well-formed id passes.
"""

from __future__ import annotations

import ast
import inspect
import pathlib

import pandas as pd
import pytest

from riseup.models import schema
from riseup.models.io import artifacts, runs
from riseup.preprocessing.io import paths, run_marker
from tests.models.io.test_runs import _predictions, _scores, _spec

REMOTE = "gs://example-bucket"

#: The two stores, each with one function the sweep must find guarded, so a parse that found nothing cannot pass.
STORES = [(runs, "write_manifest"), (artifacts, "save_model")]

#: The functions of ``paths`` taking a ``filesystem`` that never touch storage: the guard itself, the scheme
#: stripping and the question of whether a filesystem has directories.
NOT_STORAGE: frozenset[str] = frozenset({"location", "fs_path", "creates_directories"})


def _storage_functions() -> dict[str, frozenset[str]]:
    """Every function of ``paths`` and ``run_marker`` that reads, writes or lists, by module name: those taking a
    ``filesystem``, so a helper added to either is swept the day it is added."""
    found = {}
    for alias, module in (("paths", paths), ("run_marker", run_marker)):
        found[alias] = frozenset(
            name for name, fn in vars(module).items()
            if inspect.isfunction(fn) and fn.__module__ == module.__name__
            and "filesystem" in inspect.signature(fn).parameters and name not in NOT_STORAGE)
    return found


def _calls(node: ast.AST, alias: str) -> list[tuple[int, str]]:
    return [(call.lineno, call.func.attr) for call in ast.walk(node)
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
            and isinstance(call.func.value, ast.Name) and call.func.value.id == alias]


def _guarded_and_unguarded(module) -> tuple[list[str], list[str]]:
    storage = _storage_functions()
    tree = ast.parse(pathlib.Path(module.__file__).read_text(encoding="utf-8"))
    guarded, unguarded = [], []
    for function in tree.body:
        if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        io_lines = [line for alias, names in storage.items() for line, name in _calls(function, alias)
                    if name in names]
        if not io_lines:
            continue
        guard_lines = [line for line, name in _calls(function, "paths") if name == "location"]
        (guarded if guard_lines and min(guard_lines) < min(io_lines) else unguarded).append(function.name)
    return guarded, unguarded


@pytest.mark.parametrize("module, known", STORES, ids=["runs", "artifacts"])
def test_every_function_that_touches_storage_calls_paths_location_first(module, known):
    """A function added later that reads, writes or lists is held to the rule the day it is added."""
    guarded, unguarded = _guarded_and_unguarded(module)
    assert not unguarded, (f"{module.__name__}: {unguarded} touch storage before calling paths.location, so a "
                           "gs:// root given no filesystem would be written to the local disk")
    assert known in guarded


#: A run id for the calls below; the guard refuses before anything reads it.
RUN_ID = runs.compute_run_id(_spec())


@pytest.mark.parametrize("call", [
    lambda: runs.read_manifest(f"{REMOTE}/runs/{RUN_ID}"),
    lambda: runs.write_manifest(f"{REMOTE}/runs/{RUN_ID}", runs.start_manifest(spec=_spec(), command=None)),
    lambda: runs.run_state(f"{REMOTE}/runs/{RUN_ID}"),
    lambda: runs.list_runs(REMOTE),
    lambda: runs.list_rounds(REMOTE),
    lambda: runs.write_predictions(REMOTE, RUN_ID, _predictions(RUN_ID)),
    lambda: runs.read_predictions(REMOTE, RUN_ID),
    lambda: runs.write_score_part(REMOTE, RUN_ID, "scores", 0, _scores(RUN_ID)),
    lambda: runs.write_search(f"{REMOTE}/searches/search-{'0' * 16}.json", {}),
    lambda: artifacts.read_spec(f"{REMOTE}/models/m"),
    lambda: artifacts.list_models(REMOTE),
    lambda: artifacts.save_model(f"{REMOTE}/models/m", object(), key="dummy_prior"),
    lambda: artifacts.load_model(f"{REMOTE}/models/m"),
], ids=["read_manifest", "write_manifest", "run_state", "list_runs", "list_rounds", "write_predictions",
        "read_predictions", "write_score_part", "write_search", "read_spec", "list_models", "save_model",
        "load_model"])
def test_a_bucket_uri_with_no_filesystem_is_refused_and_nothing_lands_locally(call, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="URI but no filesystem"):
        call()
    assert list(tmp_path.iterdir()) == [], "the store wrote to the local disk"


def test_a_local_root_given_as_text_is_not_refused(tmp_path):
    """The guard refuses a URI only: a local path given as a string is a local root (``paths.as_location``)."""
    root = str(tmp_path)
    runs.write_manifest(runs.run_dir(root, RUN_ID), runs.start_manifest(spec=_spec(), command=None))
    runs.write_predictions(root, RUN_ID, _predictions(RUN_ID))
    assert runs.list_runs(root) == [RUN_ID]
    assert len(runs.read_predictions(root, RUN_ID)) == 3


@pytest.mark.parametrize("write, frame, name", [
    (runs.write_predictions, _predictions, runs.PREDICTIONS_NAME),
    (runs.write_select_predictions, _predictions, runs.SELECT_PREDICTIONS_NAME),
    (runs.write_scores, _scores, runs.SCORES_NAME),
    (lambda base, run_id, df: runs.write_score_part(base, run_id, "scores", 0, df), _scores,
     "scores/part-00000.parquet"),
], ids=["predictions", "select_predictions", "scores", "score_part"])
def test_rows_naming_another_run_are_refused_and_nothing_is_written(write, frame, name, tmp_path):
    """The rows are read back by their column, not their path, so the two must agree."""
    theirs = runs.compute_run_id(_spec(seed=2))
    with pytest.raises(schema.SchemaError, match="must agree"):
        write(tmp_path, RUN_ID, frame(theirs))
    assert not paths.exists(paths.join(runs.run_dir(tmp_path, RUN_ID), name), None)

    write(tmp_path, RUN_ID, frame(RUN_ID))  # and its own rows write
    assert paths.exists(paths.join(runs.run_dir(tmp_path, RUN_ID), name), None)


def test_one_foreign_row_among_the_runs_own_is_refused(tmp_path):
    mixed = pd.concat([_predictions(RUN_ID), _predictions(runs.compute_run_id(_spec(seed=2))).iloc[:1]],
                      ignore_index=True)
    with pytest.raises(schema.SchemaError, match="must agree"):
        runs.write_predictions(tmp_path, RUN_ID, mixed)
