"""The experiment runner's search, weights and W&B flags, parsed, checked and carried as one ``ExperimentOptions``.

``riseup.run.experiment`` takes these flags -- ``--search-hours H``, ``--weights-budget-gib G``,
``--wandb``, ``--wandb-project``, ``--wandb-entity`` -- parsed and checked, and carries
them in one frozen dataclass, ``models.experiment.ExperimentOptions``, through
``experiments.run`` into ``run_experiment``; what each does is tested in the last
sections. What it pins:

- the dataclass: frozen, one field per flag (``search_hours``, ``weights_budget_gib``,
  ``wandb``, ``wandb_project``, ``wandb_entity``, the flags' own names), every one
  defaulted to "not asked for" (``None``, ``False``);
- the checks, as bad arguments (exit 2) before anything is fitted: hours and GiB
  positive numbers; ``--wandb-project`` required with ``--wandb``;
- the carry: the runner hands the options to the library (a notebook or the dashboard
  calling the library must meet the same checks, so they are the library's), and the
  library hands them to ``run_experiment`` (``run_experiment(..., options=...)``;
  ``experiments.run(..., options=...)``);
- ``--search-hours`` and ``--weights-budget-gib``: an unsearched experiment,
  or one within its weights budget, runs unrefused (what each does is tested in
  ``tests/models/search/test_search_in_experiments.py`` and
  ``tests/models/test_keep_weights.py``);
- ``--wandb``: taken by the runner and the library, every round that reports tracked
  in the project given; a dry run with it fits nothing and opens no W&B run;
- and, on the same root, a rerun of a recorded experiment prints its lines before its refusal in a pipe too.
"""
from __future__ import annotations

import dataclasses

import pytest

from riseup import experiments
from riseup.experiments import pipeline
from riseup.models import experiment as ex
from riseup.run import experiment as runner
from tests.models import _parts_root as pr
from tests.models import _recording as rc

pytest.importorskip("sklearn")

FIELDS = {"search_hours": None, "weights_budget_gib": None, "wandb": False, "wandb_project": None,
          "wandb_entity": None}



def _options(**changes):
    return ex.ExperimentOptions(**changes)


class _Captured(Exception):
    pass


def _main(argv) -> int:
    try:
        return runner.main([str(a) for a in argv])
    except SystemExit as stop:
        return stop.code if isinstance(stop.code, int) else 1


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    return pr.write_parts_root(tmp_path_factory.mktemp("a6-options") / "root")


def _spec(tmp_path, rung="prior", model="dummy_prior"):
    """A one-rung spec. A refusal is tested on ``logreg``, whose rounds no other test here fits, so a fit is seen."""
    sources = [] if model.startswith("dummy") else ["calendar"]
    return pr.spec(tmp_path, "single_split", rungs={rung: {"model": model, "sources": sources}},
                   name=f"{rung}.json")


def _rounds(root) -> set:
    return {d.name for d in pr.round_dirs(root)}


# --- the dataclass ----------------------------------------------------------------------------


def test_the_options_are_one_frozen_dataclass_defaulting_to_nothing_asked():
    options = _options()
    assert dataclasses.is_dataclass(options)
    assert set(FIELDS) <= {f.name for f in dataclasses.fields(options)}
    assert {name: getattr(options, name) for name in FIELDS} == FIELDS
    with pytest.raises(dataclasses.FrozenInstanceError):
        options.search_hours = 2.0


def test_the_runner_parses_every_flag():
    args = runner.build_parser().parse_args([
        "--data-root", "root", "--experiment", "spec.json", "--search-hours", "1.5", "--weights-budget-gib", "2",
        "--wandb", "--wandb-project", "proj", "--wandb-entity", "team"])
    assert (args.search_hours, args.weights_budget_gib, args.wandb, args.wandb_project, args.wandb_entity) == (
        1.5, 2.0, True, "proj", "team")
    plain = runner.build_parser().parse_args(["--data-root", "root", "--experiment", "spec.json"])
    assert {name: getattr(plain, name) for name in FIELDS} == FIELDS
    # A novelty experiment's record step's processes, carried to the library as one option.
    record = runner.build_parser().parse_args(["--data-root", "root", "--experiment", "spec.json",
                                               "--record-workers", "2", "--workers", "6"])
    assert runner._options(record).record_workers == 2 and runner._options(record).workers == 6
    assert runner._options(plain).record_workers is None


# --- the checks -------------------------------------------------------------------------------


@pytest.mark.parametrize("words, named", [
    (["--search-hours", "0"], "search-hours"),
    (["--search-hours", "-2"], "search-hours"),
    (["--search-hours", "soon"], "search-hours"),
    (["--weights-budget-gib", "0"], "weights-budget-gib"),
    (["--weights-budget-gib", "-1"], "weights-budget-gib"),
    (["--wandb"], "wandb-project"),
], ids=["hours-zero", "hours-negative", "hours-word", "gib-zero", "gib-negative", "wandb-without-project"])
def test_a_flag_out_of_bounds_is_a_bad_argument_and_fits_nothing(root, tmp_path, capsys, words, named):
    before = _rounds(root)
    assert _main(["--data-root", root, "--experiment", _spec(tmp_path, model="logreg"), *words]) == 2
    err = capsys.readouterr().err
    assert named in err and "unrecognized arguments" not in err, err[-1000:]
    assert _rounds(root) == before


# --- the carry --------------------------------------------------------------------------------


def test_the_runner_hands_every_flag_to_the_library_unrefused(root, tmp_path, monkeypatch):
    """Whichever library step first receives ``options=``, it receives every flag as given."""
    for module in (experiments, pipeline):
        for name in ("prepare", "run_rounds", "run", "record"):
            real = getattr(module, name)

            def capture(*args, _real=real, **kwargs):
                if "options" in kwargs:
                    raise _Captured(kwargs["options"])
                return _real(*args, **kwargs)

            monkeypatch.setattr(module, name, capture)
    argv = ["--data-root", root, "--experiment", _spec(tmp_path), "--search-hours", "1.5", "--weights-budget-gib",
            "2", "--wandb", "--wandb-project", "proj", "--wandb-entity", "team"]
    with pytest.raises(_Captured) as caught:
        _main(argv)
    assert caught.value.args[0] == _options(search_hours=1.5, weights_budget_gib=2.0, wandb=True,
                                            wandb_project="proj", wandb_entity="team")


def _recording_run_experiment(monkeypatch):
    seen = []
    real = ex.run_experiment

    def record(plan, **kwargs):
        seen.append(kwargs)
        return real(plan, **kwargs)

    monkeypatch.setattr(ex, "run_experiment", record)
    return seen


def test_the_library_hands_its_options_to_run_experiment(root, tmp_path, monkeypatch):
    seen = _recording_run_experiment(monkeypatch)
    experiments.run(root, _spec(tmp_path, rung="library"), options=_options(), progress=False)
    assert len(seen) == 1 and seen[0]["options"] == _options()


def test_the_runner_without_a_flag_hands_run_experiment_the_defaults(root, tmp_path, monkeypatch):
    seen = _recording_run_experiment(monkeypatch)
    assert _main(["--data-root", root, "--experiment", _spec(tmp_path, rung="runner")]) == 0
    assert len(seen) == 1 and seen[0].get("options", _options()) == _options()


# --- --search-hours and --weights-budget-gib ------------------------------------------------------


def test_search_hours_runs_an_unsearched_experiment_unrefused(root, tmp_path):
    """``--search-hours`` is built; with nothing to search the deadline never falls and the run completes."""
    done = experiments.run(root, _spec(tmp_path, rung="hours", model="logreg"), options=_options(search_hours=1.5),
                           progress=False)
    assert done.scored["analysis_id"]


def test_weights_budget_gib_runs_an_experiment_within_its_budget_unrefused(root, tmp_path):
    """``--weights-budget-gib`` is built; an experiment whose kept weights are estimated within it completes."""
    done = experiments.run(root, _spec(tmp_path, rung="budget", model="logreg"),
                           options=_options(weights_budget_gib=2.0), progress=False)
    assert done.scored["analysis_id"]


# --- --wandb ----------------------------------------------------------------------------------

#: A rung whose select round reports a curve (a boosting model stopping early), so W&B has a round to track.
BOOST = {"model": "hgb", "params": pr.HGB_STOPPING, "sources": ["calendar"]}


def _tracked(root) -> list:
    """The rounds that recorded a history: the rounds a W&B run is opened for."""
    return [d for d in pr.round_dirs(root) if (d / "history.parquet").exists()]


def test_wandb_is_taken_by_the_runner_and_tracks_every_round_that_reports(tmp_path, monkeypatch):
    """``--wandb`` fits and opens one W&B run per round that reports, in the project and entity given."""
    fake = rc.install_fake_wandb(monkeypatch)
    root = pr.write_parts_root(tmp_path / "root")
    path = pr.spec(tmp_path, "single_split", rungs={"boost": BOOST}, name="boost.json")
    code = _main(["--data-root", root, "--experiment", path, "--wandb", "--wandb-project", "proj",
                  "--wandb-entity", "team"])
    assert code == 0
    tracked = _tracked(root)
    assert tracked and len(fake.runs) == len(tracked), (len(fake.runs), [d.name for d in tracked])
    for run in fake.runs:
        assert (run.kwargs.get("project"), run.kwargs.get("entity"), run.finished) == ("proj", "team", 0), run.kwargs


def test_wandb_is_taken_by_the_library(tmp_path, monkeypatch):
    """Replaces the library's not-built refusal: ``experiments.run(options=...)`` with ``wandb`` tracks the rounds."""
    fake = rc.install_fake_wandb(monkeypatch)
    root = pr.write_parts_root(tmp_path / "root")
    path = pr.spec(tmp_path, "single_split", rungs={"boost": BOOST}, name="boost.json")
    experiments.run(root, path, options=_options(wandb=True, wandb_project="p"), progress=False)
    tracked = _tracked(root)
    assert tracked and len(fake.runs) == len(tracked)
    assert {run.kwargs.get("project") for run in fake.runs} == {"p"}


def test_a_dry_run_with_wandb_fits_nothing_and_opens_no_wandb_run(root, tmp_path, capsys, monkeypatch):
    """Replaces ``test_wandb_is_refused_under_dry_run_too``: a dry run with ``--wandb`` plans, fits nothing and opens
    no W&B run; ``prepare`` takes the option."""
    fake = rc.install_fake_wandb(monkeypatch)
    before = _rounds(root)
    path = _spec(tmp_path, rung="dry_wandb", model="logreg")
    code = _main(["--data-root", root, "--experiment", path, "--dry-run", "--wandb", "--wandb-project", "p"])
    out = capsys.readouterr()
    assert code == 0, (out.out + out.err)[-2000:]
    assert _rounds(root) == before and fake.runs == []
    plan = experiments.prepare(root, experiments.load(path), options=_options(wandb=True, wandb_project="p"))
    assert plan.spec is not None and fake.runs == []


# --- a rerun's lines, in order ----------------------------------------------------------------------------------------


class _Stream:
    """One of two streams writing into one shared list: stderr at once, stdout when flushed, as a pipe buffers it."""

    def __init__(self, shared: list[str], *, buffered: bool) -> None:
        self.shared, self.buffered, self.pending = shared, buffered, []

    def write(self, text: str) -> int:
        (self.pending if self.buffered else self.shared).append(text)
        return len(text)

    def flush(self) -> None:
        self.shared.extend(self.pending)
        self.pending.clear()

    def isatty(self) -> bool:
        return False


def test_a_rerun_prints_its_lines_and_its_refusal_in_order_through_a_pipe(root, tmp_path, monkeypatch):
    """Run again on a recorded experiment (exit 3): the plan's lines and the jobs line (stdout) reach a pipe before
    the refusal (stderr), as they do in a terminal. Nothing is scored again, so no scored-rows line is printed."""
    import sys

    path = _spec(tmp_path, rung="again")
    assert _main(["--data-root", root, "--experiment", path]) == 0
    shared: list[str] = []
    out = _Stream(shared, buffered=True)
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", _Stream(shared, buffered=False))
    assert _main(["--data-root", root, "--experiment", path]) == 3
    out.flush()
    text = "".join(shared)
    assert "jobs             :" in text and "is already recorded under" in text
    assert "scored rows      :" not in text
    assert text.rindex("weights kept     :") < text.index("jobs             :") < text.index("is already recorded under")
