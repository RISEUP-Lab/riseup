"""Outputs plus labels become claims.

``models`` produces a fitted artifact and a table of
outputs; ``analysis`` consumes those outputs plus labels and produces
evaluation, stratification and comparison. They are siblings that talk through
a store on disk, **never through imports** -- with one exemption:

    analysis  ->  preprocessing, and models.schema / models.io ONLY

the contract and the store, never the implementation. The producer owns the
contract, the same shape as ``models -> preprocessing.schema``. The reverse is
not allowed either: ``models`` imports nothing from ``analysis``
(``tests/models/test_import_purity.py``). Where a fit selects a model on a
tuning fold with the code it is judged by,
``analysis``'s functions are lent to it as callables by ``riseup.experiments``,
the package above both that runs and scores an experiment.

🛑 **This is where a scientific claim is made, and nowhere else.** A
training-time metric is a model-selection device, an evaluation metric is a
scientific claim, and the second never lives in ``models/``. Three consequences
that are easy to lose:

- **No result without its uncertainty**, and intervals are
  **participant-clustered**. Windows within one person are not independent, so a
  window-level bootstrap is far too narrow.
- **Comparison refuses what it cannot compare.** Two runs share an axis
  only if they share cohort, split and labelling.
- **``analysis/`` output is the only candidate for leaving the
  Workbench**, and then only through an explicit export step that holds every
  stratum to the floor the dataset declares (``DisclosureFloor``; the step is
  decided, not built).

Two paths: ``experiment.evaluate`` scores an experiment's scored rows (the
supervised trait task); ``evaluate.evaluate_run`` scores one prediction run (the single-run path). The open scoring questions
of episode detection -- what a true positive is when episode boundaries are fuzzy,
the tolerance threshold, how to score a subject with several episodes -- are
answered for online novelty detection (the ``state`` task):
the episode metrics in ``metrics/episodes.py``,
the tolerance in the alarm policies of ``novelty/alarms.py``. For every other
task they are **not settled here**.
"""
