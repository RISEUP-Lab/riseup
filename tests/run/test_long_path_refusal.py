"""``python -m riseup.run.experiment`` refuses, before writing anything, an experiment whose results' paths would be
over a Windows path limit, saying what to shorten.

The limit is this machine's (``paths.path_length_limit``: a number only on a Windows with long paths off), set here
just under or at what the experiment needs, as the Dataset tab's tests do.
"""

from __future__ import annotations

import pytest

from riseup.experiments import places
from riseup.models import experiment as ex
from riseup.models.io import runs
from riseup.preprocessing.io import paths
from riseup.run import experiment as runner
from tests.models import _episodic

pytest.importorskip("sklearn")

RUNGS = {"dummy": {"model": "dummy_prior", "sources": []}}


def _plan(root, spec):
    from riseup import experiments

    return experiments.prepare(root, experiments.load(str(spec)))


def _needed(root, spec) -> int:
    """What the experiment's rounds need: the plan's shapes (its roles, outer rounds, models), its label file."""
    plan = _plan(root, spec)
    return len(runs.longest_round_path(root, labelling=plan.spec.task.labelling, question=plan.spec.task.question,
                                       rounds=ex.round_shapes(plan)))


def _written(root) -> list:
    return [p for name in ("runs", "analysis") for p in (root / name).rglob("*")] if root.exists() else []


@pytest.mark.parametrize("dry_run", [True, False])
def test_an_experiment_over_the_limit_is_refused_in_plain_words_and_writes_nothing(dry_run, tmp_path, capsys,
                                                                                   monkeypatch):
    root = _episodic.write_episodic_root(tmp_path / "root")
    spec = _episodic.experiment_spec(tmp_path, rungs=RUNGS)
    limit = _needed(root, spec) - 1
    monkeypatch.setattr(paths, "path_length_limit", lambda: limit)
    argv = ["--data-root", str(root), "--experiment", str(spec)] + (["--dry-run"] if dry_run else [])
    assert runner.main(argv) == 1
    err = capsys.readouterr().err
    assert "REFUSED: This experiment would save files whose path is up to" in err
    assert f"limits a file's path to {limit} characters" in err and "1 character shorter" in err
    assert "nothing was written" in err and f"C:\\data\\{root.name}" in err
    assert f'label file "{_episodic.TASK["labelling"]}"' in err and 'model "dummy_prior"' in err
    assert not _written(root)


def test_the_library_refuses_it_too_before_anything_is_trained(tmp_path, monkeypatch):
    """``experiments.run`` asks the same question once it has planned, before the first round, in the same words."""
    from riseup import experiments

    root = _episodic.write_episodic_root(tmp_path / "root")
    spec = _episodic.experiment_spec(tmp_path, rungs=RUNGS)
    limit = _needed(root, spec) - 1
    monkeypatch.setattr(paths, "path_length_limit", lambda: limit)
    with pytest.raises(ValueError, match="This experiment would save files whose path is up to") as refused:
        experiments.run(root, spec, progress=False)
    assert str(refused.value) == places.long_path_refusal(_plan(root, spec), limit=limit)
    assert not _written(root)


def test_an_experiment_that_fits_under_the_limit_is_planned(tmp_path, capsys, monkeypatch):
    root = _episodic.write_episodic_root(tmp_path / "root")
    spec = _episodic.experiment_spec(tmp_path, rungs=RUNGS)
    monkeypatch.setattr(paths, "path_length_limit", lambda: _needed(root, spec))
    assert runner.main(["--data-root", str(root), "--experiment", str(spec), "--dry-run"]) == 0
    assert "REFUSED" not in capsys.readouterr().err


def test_the_refusal_is_asked_of_a_plan_and_says_nothing_where_no_limit_applies(tmp_path):
    """What a launcher can ask before it launches (``experiments.places.long_path_refusal``): the runner's words."""
    root = _episodic.write_episodic_root(tmp_path / "root")
    spec = _episodic.experiment_spec(tmp_path, rungs={"dummy": RUNGS["dummy"],
                                                      "linear": {"model": "logreg", "sources": ["calendar"]}})
    plan = _plan(root, spec)
    needed = _needed(root, spec)
    words = places.long_path_refusal(plan, limit=needed - 5)
    assert "5 characters shorter" in words and 'the model "dummy_prior"' in words
    assert places.long_path_refusal(plan, limit=needed) is None
    assert places.long_path_refusal(plan, limit=None) is None
