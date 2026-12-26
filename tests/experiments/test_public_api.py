"""The functions ``riseup.experiments`` exports for its users are the ones the user guide documents.

A user imports from the package itself (``from riseup import experiments``) and never needs to know
which module defines a function. Each export is the same object as its definition, so the long path
keeps working and there is one definition to patch or document.
"""

from __future__ import annotations

import riseup.experiments as experiments
from riseup.analysis import leaderboard
from riseup.analysis.io import results
from riseup.experiments import pipeline, readers
from riseup.models import apply as apply_module
from riseup.models import experiment as experiment_module
from riseup.models import search

#: The functions the user guide gives an API card, each with its definition.
DOCUMENTED = {
    "run": pipeline.run,
    "load": pipeline.load,
    "apply": apply_module.apply,
    "read_application": readers.read_application,
    "list_experiments": results.list_experiments,
    "read_experiment": results.read_experiment,
    "list_cluster_comparisons": results.list_cluster_comparisons,
    "read_cluster_comparison": results.read_cluster_comparison,
    "recorded_task_nodes": leaderboard.recorded_task_nodes,
    "task_view": leaderboard.task_view,
    "experiments_view": leaderboard.experiments_view,
    "headline": leaderboard.headline,
}


def test_all_lists_every_documented_function():
    missing = sorted(set(DOCUMENTED) - set(experiments.__all__))
    assert not missing, missing


def test_each_documented_export_is_its_definition():
    for name, definition in DOCUMENTED.items():
        assert getattr(experiments, name) is definition, name


def test_all_names_only_what_the_package_holds():
    for name in experiments.__all__:
        assert hasattr(experiments, name), name


#: The types a caller of ``run`` builds or catches, each with its definition: documented on ``run``'s card.
TYPES = {
    "ExperimentOptions": experiment_module.ExperimentOptions,
    "SearchPaused": search.SearchPaused,
}


def test_the_types_a_caller_of_run_needs_are_exported_as_their_definitions():
    for name, definition in TYPES.items():
        assert name in experiments.__all__ and getattr(experiments, name) is definition, name
    doc = pipeline.run.__doc__
    assert "riseup.experiments.ExperimentOptions" in doc and "riseup.experiments.SearchPaused" in doc
    for internal in ("models.experiment.ExperimentOptions", "models.search.SearchPaused", "memory_limit_bytes"):
        assert internal not in doc, f"run's docstring names {internal}, which a user cannot rely on"
