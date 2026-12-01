"""The kept-model hook and its one call.

The kept-model
pointer (``learner-*/kept/<analysis_id>.json``) needs the experiment's
``analysis_id``, which only ``riseup.experiments`` computes; so
``riseup/models/kept.py``'s ``record_experiment(plan, outcome, analysis_id)`` is called by
``pipeline.score_and_record`` **once the ``analysis_id`` is computed** -- with the plan,
the rounds' outcome and that id. What it writes is pinned by the kept-model tests, so
nothing is asserted of it here beyond taking those three.
"""

from __future__ import annotations

import inspect

import pytest

from riseup import experiments
from riseup.experiments import pipeline
from tests.models import _parts_root as pr

pytest.importorskip("sklearn")


def _kept():
    from riseup.models import kept

    return kept


def test_the_stub_takes_a_plan_an_outcome_and_an_analysis_id():
    hook = _kept().record_experiment
    assert list(inspect.signature(hook).parameters)[:3] == ["plan", "outcome", "analysis_id"]


def test_score_and_record_hands_the_hook_the_experiments_analysis_id(tmp_path, monkeypatch):
    kept = _kept()
    real = kept.record_experiment
    calls = []

    def spy(*args, **kwargs):
        bound = inspect.signature(real).bind(*args, **kwargs)
        calls.append(dict(bound.arguments))
        return real(*args, **kwargs)

    monkeypatch.setattr(kept, "record_experiment", spy)
    if hasattr(pipeline, "record_experiment"):  # imported by name into the pipeline
        monkeypatch.setattr(pipeline, "record_experiment", spy)
    root = pr.write_parts_root(tmp_path / "root")
    done = experiments.run(root, pr.spec(tmp_path, "single_split", rungs={
        "prior": {"model": "dummy_prior", "sources": []}}), progress=False)
    assert len(calls) == 1, f"the hook was called {len(calls)} times"
    (call,) = calls
    assert call["analysis_id"] == done.scored["analysis_id"]
    assert call["plan"] is done.plan and call["outcome"] is done.outcome
