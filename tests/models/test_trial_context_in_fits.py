"""A context per round, and every ``report`` call a fit makes.

``run_experiment(...,
context_factory=...)`` makes one context per fitted round, with the round's directory
(``runs/task-*/learner-*/setting-*/round-*``) and its identity labels, and
hands it to the fit (``fit.fit(..., context=...)``). The calls (a fit calls ``report``
per epoch, per step or after a boosting fit):

- **a boosting fit** (``hgb``, ``xgboost``; ``models/tabular/models.py``) reports
  **once**, after the fit, its per-iteration curve in that one call (each scalar's
  ``step`` an iteration): a round that early-stops on its selection part has a curve
  of at least two iterations. Read as "every boosting fit", a refit with early
  stopping off included;
- **a non-boosting table model** (``dummy_prior``, ``logreg``) never reports;
- **an array model** (``models/supervised/base.py``) reports **once per epoch**, with
  the epoch given, its training loss as ``fit/loss``; a round with
  selection data reports something on it (``select/...``), a refit, which has none,
  nothing on it;
- every scalar a ``meters.Scalar`` named as ``wandb_sink.SCALAR_NAME`` requires.

The contexts are injected by wrapping ``models.experiment.run_experiment`` under
``experiments.run_rounds``. XGBoost
runs in a fresh process, where torch is never loaded (``models/openmp``: it crashes
beside torch on macOS), and that process also pins that a table-only experiment
reporting through a context still loads no torch (``riseup.run.experiment``'s
promise, so its XGBoost rungs run multi-threaded).
"""

from __future__ import annotations

import inspect
import json
import math
import pathlib
import subprocess
import sys
import textwrap
import typing as t

import pytest

from riseup import experiments
from riseup.models import experiment as ex
from riseup.models import fit
from riseup.models.train import meters
from riseup.models.train.logging import wandb_sink
from tests.models import _parts_root as pr
from tests.models._contexts import RecordingFactory

pytest.importorskip("sklearn")

TABLE_RUNGS = {
    "prior": {"model": "dummy_prior", "sources": []},
    "linear": {"model": "logreg", "sources": ["calendar"]},
    "boost": {"model": "hgb", "params": pr.HGB_STOPPING, "sources": ["calendar"]},
}
TABLE_KEYS = ("dummy_prior", "logreg", "hgb")

#: Patience above the epoch budget, so the select round runs every epoch.
MLP = {"max_epochs": 3, "batch_size": 16, "patience": 10}


def _run_with_contexts(root, spec_path, **kwargs):
    """``experiments.run_rounds`` with a recording factory handed to ``run_experiment``."""
    factory = RecordingFactory()
    real = ex.run_experiment

    def with_contexts(plan, **options):
        options["context_factory"] = factory
        return real(plan, **options)

    plan = experiments.prepare(root, experiments.load(spec_path))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ex, "run_experiment", with_contexts)
        experiments.run_rounds(plan, progress=False, **kwargs)
    return factory


def _fitted_rounds(root) -> list[pathlib.Path]:
    """The rounds a fit wrote predictions into."""
    return [d for d in pr.round_dirs(root)
            if (d / "predictions.parquet").exists() or (d / "select_predictions.parquet").exists()]


def _contexts_of(factory: RecordingFactory, round_dir: pathlib.Path):
    return [c for c in factory.made if pr.same_dir(c.directory, round_dir)]


def _check_scalars(scalars) -> None:
    assert all(isinstance(s, meters.Scalar) for s in scalars), [type(s) for s in scalars]
    bad = [s.name for s in scalars if not wandb_sink.SCALAR_NAME.match(s.name)]
    assert not bad, bad


def test_the_seams_take_a_context_and_default_to_none():
    """``run_experiment(..., context_factory=None)`` and ``fit.fit(..., context=None)``."""
    assert inspect.signature(ex.run_experiment).parameters["context_factory"].default is None
    assert inspect.signature(fit.fit).parameters["context"].default is None


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    directory = tmp_path_factory.mktemp("a6-context-tables")
    root = pr.write_parts_root(directory / "root")
    factory = _run_with_contexts(root, pr.spec(directory, "single_split", rungs=TABLE_RUNGS))
    return root, factory


def test_every_fitted_round_gets_one_context_made_with_its_directory(tables):
    root, factory = tables
    fitted = _fitted_rounds(root)
    roles = {pr.role_of(d)[0] for d in fitted}
    assert roles == {"select", "refit"}, roles
    assert len(fitted) == 2 * len(TABLE_RUNGS)
    for round_dir in fitted:
        assert len(_contexts_of(factory, round_dir)) == 1, round_dir.name
    assert len(factory.made) == len(fitted), "a context made for no fitted round"
    for context in factory.made:
        assert isinstance(context.labels, t.Mapping), type(context.labels)


def test_a_boosting_fit_reports_once_with_its_per_iteration_curve(tables):
    root, factory = tables
    boosted = [d for d in _fitted_rounds(root) if pr.model_of(d, TABLE_KEYS) == "hgb"]
    assert {pr.role_of(d)[0] for d in boosted} == {"select", "refit"}
    for round_dir in boosted:
        (context,) = _contexts_of(factory, round_dir)
        assert len(context.calls) == 1, f"{round_dir.name}: {len(context.calls)} reports for one boosting fit"
        scalars = context.calls[0].scalars
        _check_scalars(scalars)
        assert all(math.isfinite(s.value) for s in scalars)
        if pr.role_of(round_dir)[0] == "select":
            # Early stopping on the selection part: the curve has at least the first iteration and one more.
            iterations = {s.step for s in scalars}
            assert len(iterations) >= 2, iterations


def test_a_non_boosting_table_model_never_reports(tables):
    root, factory = tables
    for round_dir in _fitted_rounds(root):
        if pr.model_of(round_dir, TABLE_KEYS) == "hgb":
            continue
        for context in _contexts_of(factory, round_dir):
            assert context.calls == [], f"{round_dir.name} reported {len(context.calls)} time(s)"


@pytest.fixture(scope="module")
def arrays(tmp_path_factory):
    pytest.importorskip("torch")
    directory = tmp_path_factory.mktemp("a6-context-arrays")
    root = pr.write_parts_root(directory / "root")
    rungs = {"mlp": {"model": "mlp", "params": MLP, "channels": ["steps", "hr_avg"]}}
    factory = _run_with_contexts(root, pr.spec(directory, "single_split", rungs=rungs), device="cpu")
    return root, factory


def _epochs(context) -> list:
    epochs = [call.epoch for call in context.calls]
    assert all(e is not None for e in epochs), "a per-epoch report names its epoch"
    assert epochs and epochs[0] in (0, 1) and epochs == list(range(epochs[0], epochs[0] + len(epochs))), epochs
    return epochs


def test_an_array_model_reports_once_per_epoch(arrays):
    root, factory = arrays
    rounds = {pr.role_of(d)[0]: d for d in _fitted_rounds(root)}
    assert set(rounds) == {"select", "refit"}
    (select,) = _contexts_of(factory, rounds["select"])
    assert len(_epochs(select)) == MLP["max_epochs"], "patience above the budget: every epoch runs, and reports"
    (refit,) = _contexts_of(factory, rounds["refit"])
    assert 1 <= len(_epochs(refit)) <= MLP["max_epochs"]
    for context in (select, refit):
        for call in context.calls:
            _check_scalars(call.scalars)
            names = {s.name for s in call.scalars}
            assert "fit/loss" in names, names


def test_an_array_round_reports_on_its_selection_data_and_a_refit_on_none(arrays):
    root, factory = arrays
    rounds = {pr.role_of(d)[0]: d for d in _fitted_rounds(root)}
    (select,) = _contexts_of(factory, rounds["select"])
    (refit,) = _contexts_of(factory, rounds["refit"])
    for call in select.calls:
        assert any(s.name.startswith("select/") for s in call.scalars), [s.name for s in call.scalars]
    for call in refit.calls:
        assert not any(s.name.startswith("select/") for s in call.scalars), [s.name for s in call.scalars]


# --- XGBoost, in a process without torch ------------------------------------------------------

_FRESH = """
    import json, pathlib, sys
    from riseup import experiments
    from riseup.models import experiment as ex

    made = []

    class Context:
        def __init__(self, directory, labels):
            self.directory, self.calls = directory, []

        def report(self, step, scalars, *, epoch=None):
            scalars = list(scalars)
            self.calls.append({"names": [s.name for s in scalars], "steps": sorted({int(s.step) for s in scalars}),
                               "finite": all(s.value == s.value and abs(s.value) != float("inf") for s in scalars),
                               "types": sorted({type(s).__name__ for s in scalars})})

    def factory(directory, labels):
        made.append(Context(directory, labels))
        return made[-1]

    real = ex.run_experiment

    def with_contexts(plan, **options):
        options["context_factory"] = factory
        return real(plan, **options)

    ex.run_experiment = with_contexts
    plan = experiments.prepare(sys.argv[1], experiments.load(sys.argv[2]))
    experiments.run_rounds(plan, progress=False)
    print(json.dumps({"torch": "torch" in sys.modules,
                      "contexts": [{"directory": str(pathlib.Path(str(c.directory)).resolve()), "calls": c.calls}
                                   for c in made]}))
"""


@pytest.fixture(scope="module")
def fresh(tmp_path_factory):
    pytest.importorskip("xgboost")
    directory = tmp_path_factory.mktemp("a6-context-xgboost")
    root = pr.write_parts_root(directory / "root")
    rungs = {
        "xgb": {"model": "xgboost", "params": {"n_estimators": 30, "early_stopping_rounds": 3, "n_jobs": 1},
                "sources": ["calendar"]},
        "boost": {"model": "hgb", "params": pr.HGB_STOPPING, "sources": ["calendar"]},
        "prior": {"model": "dummy_prior", "sources": []},
    }
    path = pr.spec(directory, "single_split", rungs=rungs)
    repo = pathlib.Path(__file__).resolve().parents[2]
    result = subprocess.run([sys.executable, "-c", textwrap.dedent(_FRESH), str(root), str(path)],
                            capture_output=True, text=True, timeout=600, cwd=repo, encoding="utf-8")
    assert result.returncode == 0, result.stderr[-3000:]
    return root, json.loads(result.stdout.strip().splitlines()[-1])


def test_an_xgboost_fit_reports_once_with_its_per_iteration_curve(fresh):
    root, out = fresh
    by_dir = {}
    for context in out["contexts"]:
        by_dir.setdefault(context["directory"], []).append(context)
    rounds = [d for d in _fitted_rounds(root) if pr.model_of(d, ("xgboost", "hgb", "dummy_prior")) == "xgboost"]
    assert {pr.role_of(d)[0] for d in rounds} == {"select", "refit"}
    for round_dir in rounds:
        (context,) = by_dir[str(round_dir.resolve())]
        assert len(context["calls"]) == 1, f"{round_dir.name}: {len(context['calls'])} reports for one boosting fit"
        call = context["calls"][0]
        assert call["types"] in ([], ["Scalar"]) and call["finite"], call
        assert all(wandb_sink.SCALAR_NAME.match(n) for n in call["names"]), call["names"]
        if pr.role_of(round_dir)[0] == "select":
            assert len(call["steps"]) >= 2, call["steps"]


def test_a_table_only_experiment_reporting_through_a_context_loads_no_torch(fresh):
    _, out = fresh
    assert any(c["calls"] for c in out["contexts"]), "nothing reported, so nothing was checked"
    assert out["torch"] is False, ("a table-only experiment loaded torch: its XGBoost rungs would run single-threaded "
                                   "on macOS, and torch would load after skdh (models/openmp.py)")
