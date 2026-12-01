"""A rung's search in an experiment spec, inline or a file, recorded by its normalised content.

The experiment loader reads a rung's ``search`` as an inline mapping or the
path of a YAML/JSON file, resolved as a task file is (from the working
directory, else beside the spec), and records it -- in ``spec.raw``, which the
``analysis_id`` hashes -- in its normalised form, never as written: the same
search written inline, in a file, or with its keys in another order is one
question.
"""

from __future__ import annotations

import json

import pytest

from riseup.models import experiment as ex
from riseup.models import search
from tests.models.tasks._frames import PRIMARY

pytest.importorskip("sklearn")

SEARCH = {"method": "random", "seed": 0, "n_trials": 4,
          "parameters": {"learning_rate": {"distribution": "log_uniform_values", "min": 0.01, "max": 0.3},
                         "max_depth": {"values": [None, 3]}}}
YAML = """\
parameters:
  max_depth: {values: [null, 3]}
  learning_rate: {max: 3e-1, distribution: log_uniform_values, min: 1e-2}
n_trials: 4
seed: 0
method: random
"""


def _spec(search_field) -> dict:
    return {
        "task": dict(PRIMARY), "protocol": "nested_cv", "inner": "holdout", "weighting": "per_person",
        "level_aggregation": {"units": "mean_probability", "blocks": "mean"},
        "rungs": {"classical": {"model": "hgb", "params": {"max_iter": 20}, "sources": ["calendar"],
                                "search": search_field}},
        "selection": {"metric": "auroc", "level": "person"},
        "metrics": {"report": ["auroc"], "threshold_policy": None},
        "bootstrap": {"n": 10, "seed": 0}, "seed": 0,
    }


def test_a_search_file_beside_the_spec_is_read_and_recorded_by_its_content(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # not where the spec lives: the file is found beside the spec
    folder = tmp_path / "specs"
    (folder / "searches").mkdir(parents=True)
    (folder / "searches" / "hgb.yaml").write_text(YAML, encoding="utf-8", newline="\n")
    path = folder / "experiment.json"
    path.write_text(json.dumps(_spec("searches/hgb.yaml")), encoding="utf-8", newline="\n")
    (tmp_path / "elsewhere").mkdir()
    monkeypatch.chdir(tmp_path / "elsewhere")

    from_file = ex.load_experiment(path)
    inline = ex.load_experiment(_spec(SEARCH))
    assert from_file.rungs[0].search == inline.rungs[0].search == search.normalise(SEARCH)
    assert from_file.raw == inline.raw  # one question: what the analysis_id hashes is the same
    assert from_file.raw["rungs"]["classical"]["search"] == search.normalise(SEARCH)


def test_a_search_files_refusal_names_the_rung():
    bad = {**SEARCH, "parameters": {"max_depth": {"values": [-3]}}}
    with pytest.raises(ex.ExperimentError, match=r"rung 'classical': search: .*max_depth"):
        ex.load_experiment(_spec(bad))


def test_a_missing_search_file_is_refused(tmp_path):
    with pytest.raises(ex.ExperimentError, match="no search file"):
        ex.load_experiment(_spec(str(tmp_path / "absent.yaml")))


@pytest.mark.parametrize("rung, name", [
    ({"model": "hgb", "params": {"max_depth": -3}, "sources": ["calendar"]}, "max_depth"),
    ({"model": "logreg", "params": {"C": 0.0}, "sources": ["calendar"]}, "C"),
    ({"model": "mlp", "params": {"max_epochs": 2, "dropout": 1.5}, "channels": ["steps"]}, "dropout"),
    ({"model": "mlp", "params": {"max_epochs": 0}, "channels": ["steps"]}, "max_epochs"),
], ids=["hgb", "logreg", "mlp-dropout", "mlp-max_epochs"])
def test_a_fixed_value_outside_its_domain_is_refused_on_a_rung_that_searches_nothing(rung, name):
    """A fixed ``params`` value outside its domain is refused when the spec is loaded, searched or not."""
    raw = _spec(None)
    raw["rungs"] = {"plain": rung}
    with pytest.raises(ex.ExperimentError, match=rf"rung 'plain': params\.{name}: .*outside the domain"):
        ex.load_experiment(raw)


def test_check_domains_without_a_search_checks_the_fixed_params_only():
    assert search.check_domains(None, model="hgb", params={"max_depth": 3, "early_stopping": True}) is None
    assert search.check_domains(None, model="dummy_random", params={}) is None
    with pytest.raises(ValueError, match="max_depth"):
        search.check_domains(None, model="hgb", params={"max_depth": -3})
