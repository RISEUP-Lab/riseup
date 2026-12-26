"""``riseup.experiments.design``: the Study design and Models tabs' readings of the registries, each one call."""

from __future__ import annotations

import pytest

from riseup.experiments import compose
from riseup.experiments import design
from riseup.experiments import pipeline
from riseup.models import registry
from riseup.models.tasks import presets


def test_the_protocols_are_each_analysis_presets():
    assert design.protocols("classification") == presets.get(compose.TASK_PRESET).protocols
    assert design.protocols("regression") == presets.get(compose.TASK_PRESET).protocols
    assert design.protocols("clustering") == presets.get(compose.CLUSTERING_PRESET).protocols
    assert design.protocols("pretraining") == ()


def test_why_a_model_cannot_run_is_check_fits_answer():
    models = list(compose.models_for("binary"))
    reasons = design.unavailable(models, channels=["steps"], epoch_length_s=3600)
    assert set(reasons) == set(models)
    for key, reason in reasons.items():
        assert reason == registry.check_fit(registry.MODELS.get(key), channels=["steps"], epoch_length_s=3600)
        assert reason is None or reason in registry.UNAVAILABLE_REASONS


def test_a_composed_rungs_role_is_the_pipelines():
    assert design.rung_role({"model": "dummy_prior"}) == pipeline.rung_role("dummy_prior") == "reference"
    assert design.rung_role({"model": "hgb"}) == "learner"
    assert design.rung_role({"model": "hgb", "permute_targets": "persons"}) == "control"


def test_the_candidate_settings_are_every_competing_rungs_trials_as_the_experiment_counts_them():
    """Each rung but a permutation control competes, once per trial of its search (``search.n_candidates``, the
    count ``models.experiment`` plans a job with), once without one; nothing is counted until a learner is listed,
    and a search that cannot be read is refused, naming its model."""
    from riseup.models import search as search_mod

    floor = {"model": "dummy_prior", "sources": []}
    grid = {"method": "grid", "seed": 0,
            "parameters": {"max_depth": {"values": [2, 3, 4]}, "learning_rate": {"values": [0.1, 0.2]}}}
    searched = {"model": "hgb", "sources": ["calendar"], "search": grid}
    control = {**searched, "permute_targets": "persons", "seeds": [0, 1, 2]}
    assert search_mod.n_candidates(grid) == 6
    assert design.candidate_settings({"dummy_prior": floor}) is None  # the trivial baseline alone: nothing chosen yet
    assert design.candidate_settings({}) is None
    assert design.candidate_settings({"dummy_prior": floor, "hgb": searched}) == 7
    assert design.candidate_settings({"dummy_prior": floor, "hgb": searched, "hgb_permuted": control,
                                      "logreg": {"model": "logreg", "sources": ["calendar"]}}) == 8
    random = {"method": "random", "seed": 0, "n_trials": 5, "parameters": {"max_depth": {"values": [2, 3, 4]}}}
    assert design.candidate_settings({"hgb": {**searched, "search": random}}) == 5
    unfinished = {"method": "random", "seed": 0, "parameters": {"max_depth": {"values": [2, 3, 4]}}}  # no n_trials
    with pytest.raises(ValueError, match="model 'hgb''s search cannot be read as it stands"):
        design.candidate_settings({"dummy_prior": floor, "hgb": {**searched, "search": unfinished}})


def test_a_models_settings_are_its_domain_with_the_choice_reading_each():
    from riseup.models import domains

    rows = {s.name: s for s in design.settings("mlp")}
    declared = registry.MODELS.get("mlp").spec.params_model
    assert set(rows) == set(declared.model_fields) - set(registry.INPUT_SHAPE_KWARGS)
    assert rows["optimiser"].kind == "choice" and rows["optimiser"].choices == ("adamw", "adam", "sgd")
    assert rows["momentum"].read_when == domains.reads(declared)["momentum"] == ("optimiser", ("sgd",))
    assert rows["max_epochs"].required and not rows["max_epochs"].searchable
    assert design.settings("dummy_prior") == [] or all(not s.searchable for s in design.settings("dummy_prior"))
    assert design.is_network("mlp") and not design.is_network("hgb")
    assert design.early_stopping_choices()[0] == "selection"
