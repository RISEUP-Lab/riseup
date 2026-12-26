"""A fit that refuses beside a round (the season term's, the population comparator's table) is the experiment's
refusal, and the plan reads the store's build by the store's one rule."""

from __future__ import annotations

import inspect
import types

import pytest

from riseup.models.experiment import ExperimentError
from riseup.models.novelty import common_mode, population_reference
from riseup.models.novelty import experiment as novelty_experiment
from riseup.preprocessing.io import canonical


def _plan() -> types.SimpleNamespace:
    unit = types.SimpleNamespace(epoch_length_s=3600, day_start_hour=0, min_worn_hours=16)
    spec = types.SimpleNamespace(task=types.SimpleNamespace(split="s", unit=unit), novelty={"day": {}})
    return types.SimpleNamespace(root="root", filesystem=None, split_id="split-1", build_id=None, spec=spec,
                                 novelty=types.SimpleNamespace(common_mode={"id": "cm-0123456789abcdef"}, people=()))


def _refuses(*args, **kwargs):
    raise ValueError("no peer holds a worn day")


def test_the_season_terms_refusal_is_the_experiments_and_names_the_term(monkeypatch):
    monkeypatch.setattr(common_mode, "fit_or_reuse", _refuses)
    monkeypatch.setattr(novelty_experiment, "_strata_fingerprint", lambda *a: None)
    term = object.__new__(novelty_experiment._Term)
    term.plan, term.workers, term.progress, term.settings, term._table, term._record = _plan(), 1, False, {}, None, None
    with pytest.raises(ExperimentError, match="the common-mode term cm-0123456789abcdef: no peer holds a worn day"):
        term.table()


def test_the_comparators_refusal_is_the_experiments_and_names_the_rung(monkeypatch):
    monkeypatch.setattr(population_reference, "fit_or_reuse", _refuses)
    monkeypatch.setattr(novelty_experiment._Comparator, "config", lambda self: None)
    comparator = object.__new__(novelty_experiment._Comparator)
    comparator.plan, comparator.rung = _plan(), types.SimpleNamespace(name="population")
    comparator.workers, comparator.progress, comparator.identity, comparator.settings = 1, False, {"id": "pr-0"}, {}
    comparator._reference, comparator._record = None, None
    with pytest.raises(ExperimentError, match="rung 'population': no peer holds a worn day"):
        comparator.reference()


def test_a_refusal_that_is_the_experiments_already_is_not_wrapped_again():
    error = ExperimentError("rung 'a': refused")
    assert novelty_experiment._refusal("rung 'a'", error) is error
    wrapped = novelty_experiment._refusal("rung 'a'", ValueError("refused"))
    assert type(wrapped) is ExperimentError and str(wrapped) == "rung 'a': refused"


def test_the_plan_reads_the_stores_build_by_the_stores_own_rule(monkeypatch, tmp_path):
    """The build a plan records is ``canonical.complete_build_id``'s: the module holds no reading of its own of the
    build record."""
    source = inspect.getsource(novelty_experiment)
    assert "canonical.complete_build_id(" in source
    assert "read_build_record" not in source and 'get("complete")' not in source
    assert canonical.complete_build_id(tmp_path) is None            # a store with no record: unknown
