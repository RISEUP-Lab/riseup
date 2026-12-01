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
"""

from riseup.experiments.pipeline import (
    NO_BALANCE_REPORT,
    UNDECIDED_VOTE,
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

__all__ = [
    "AlreadyRecorded",
    "ExperimentRun",
    "NO_BALANCE_REPORT",
    "NothingChosen",
    "NotScored",
    "RescoreRefused",
    "SpecRefused",
    "UNDECIDED_VOTE",
    "check_rescore",
    "check_scoring",
    "experiment_id",
    "load",
    "prepare",
    "record",
    "run",
    "run_rounds",
    "score_and_record",
]
