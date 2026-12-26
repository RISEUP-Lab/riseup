"""An experiment, run and scored: the one place ``models`` and ``analysis`` meet in code.

``models`` fits and predicts; ``analysis`` turns predictions and labels into
claims. They are siblings that talk through the run store, never through each
other's implementation
(``tests/models/test_import_purity.py`` keeps ``models`` from importing
``analysis``, and ``tests/dashboard/test_import_purity.py`` keeps what
``analysis`` imports of ``models`` to its output contract, ``models.schema``, and
its run store, ``models.io``). That is what lets
``analysis`` score predictions RISE UP did not make.

An experiment needs both, and in one sequence: a fit chooses its settings with
``analysis``'s metrics, each round's rows are reduced with ``analysis``'s
aggregation, and the scored rows are handed to ``analysis`` at the end. This
package sits **above** both and does that joining,
so the runner (``riseup.run.experiment``) and a notebook call one
library function rather than each repeating it::

    from riseup import experiments

    done = experiments.run("data/my_study", "specs/experiments/my_experiment.json")
    done.scored["analysis_id"]

The layering, pinned by tests: ``models`` and ``analysis`` never import this
package, and only the runners and the dashboard may. The dashboard launches
fits as a detached runner, never in its own process: XGBoost must not share a
process with a torch that has run threaded work, and on macOS torch must load
before ``riseup.preprocessing`` (``models.openmp.load_torch_first``), which the
runner does for an experiment that may run a model on torch
(``models.registry.needs_torch``: an array rung, or an ``apply`` rung) and
a caller of :func:`run` in its own process does first.

``run`` is four steps, each public for a caller that needs to act between them
(the runner prints the plan before anything is fitted):

=================  ===========================================================
``load``           the experiment spec, read and checked, its scoring too
``prepare``        the plan: the units, the rounds and their run ids, every read priced
``run_rounds``     every (rung, round) fitted, with ``analysis``'s functions lent to ``models``
``record``         the scored rows handed to ``analysis``, and the record written
=================  ===========================================================

The package is also where a user reads back what experiments wrote, so that one import serves the
whole route: it re-exports the record readers of ``analysis.io.results`` (``list_experiments``,
``read_experiment``, ``list_cluster_comparisons``, ``read_cluster_comparison``), the leaderboards of
``analysis.leaderboard`` (``recorded_task_nodes``, ``task_view``, ``experiments_view``, ``headline``),
``models.apply.apply``, which applies a kept model to a dataset folder, and
``readers.read_application``, which reads an application's scores back. A caller of :func:`run` builds
its options and catches a paused search through the same import: ``models.experiment.ExperimentOptions``
and ``models.search.SearchPaused`` are re-exported as ``ExperimentOptions`` and ``SearchPaused``
(``tests/experiments/test_public_api.py`` holds the list). Those two are imported when asked for: their
modules need the ``models`` extra, and the dashboard, which starts without it, imports this package.
"""

import typing as t

from riseup.analysis.io.results import (
    list_cluster_comparisons,
    list_experiments,
    read_cluster_comparison,
    read_experiment,
)
from riseup.analysis.leaderboard import experiments_view, headline, recorded_task_nodes, task_view
from riseup.experiments.pipeline import (
    AlreadyRecorded,
    ExperimentRun,
    NothingChosen,
    NotScored,
    RescoreRefused,
    SpecRefused,
    check_rescore,
    check_scoring,
    experiment_id,
    load,
    prepare,
    record,
    run,
    run_rounds,
    score_and_record,
)
from riseup.experiments.readers import read_application
from riseup.models.apply import apply

if t.TYPE_CHECKING:
    from riseup.models.experiment import ExperimentOptions
    from riseup.models.search import SearchPaused

__all__ = [
    "AlreadyRecorded",
    "ExperimentOptions",
    "ExperimentRun",
    "NothingChosen",
    "NotScored",
    "RescoreRefused",
    "SearchPaused",
    "SpecRefused",
    "apply",
    "check_rescore",
    "check_scoring",
    "experiment_id",
    "experiments_view",
    "headline",
    "list_cluster_comparisons",
    "list_experiments",
    "load",
    "prepare",
    "read_application",
    "read_cluster_comparison",
    "read_experiment",
    "record",
    "recorded_task_nodes",
    "run",
    "run_rounds",
    "score_and_record",
    "task_view",
]


def __getattr__(name: str):
    if name == "ExperimentOptions":
        from riseup.models.experiment import ExperimentOptions

        return ExperimentOptions
    if name == "SearchPaused":
        from riseup.models.search import SearchPaused

        return SearchPaused
    raise AttributeError(f"module 'riseup.experiments' has no attribute {name!r}")
