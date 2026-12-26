"""``fit`` -- one (rung, outer round) of an experiment onto the run tree: its trials, its choice, its refit.

The second verb. A **round** is one fit --
one setting fitted once on some people -- and what it scores. One call of
:func:`fit` is one outer round of one rung (a **job**): it fits or reuses every
round that job needs and writes each as a directory of the run tree
(``models/io/runs.py``)::

    <root>/runs/task-<labelling>-<h>/learner-<model>-<h>/setting-<h>/
        round-o<k>-select-<h>/     each trial fitted on the fit parts, chosen on the select part
            manifest.json  select_predictions.parquet
        round-o<k>-inner-<h>/      under inner cv: each trial on each inner round
        round-o<k>-refit-<h>/      the chosen setting on the fit and select parts (inner cv: on the
            manifest.json  predictions.parquet                           fit parts), scoring the evaluate part

A trial's rounds sit under the trial's own setting; the refit under the chosen
one. A round that is already complete is **skipped**, read back where its
predictions are needed, so a job that died resumes at the round it died on and
two experiments reaching one fit share its round. Each round holds its own run
marker while it is fitted (``_RUNNING.json``).

Three rules, by construction rather than by a check:

- **A round writes the predictions of the part it held out**: a ``select`` or
  ``inner`` round its select part's (``select_predictions.parquet``), a
  ``refit`` round the evaluate part's (``predictions.parquet``), which no model
  that chose anything has seen. Without a refit (``single_split`` under a tuned
  threshold), the chosen select round's model writes the evaluate part's
  predictions into that same round, listed in its manifest's ``parts["scored"]``.
- **Rows reach a model in the units table's order, always.** A refit on the
  fit and select parts reads their rows interleaved as the units table holds
  them (:func:`_in_units_order`), never a concatenation of parts, so it is the
  fit of those people a single round would make, bit for bit. The ``units_*``
  arguments are slices of one units table whose index is each row's position
  in it; that index is what the order is read from.
- **A round keeps its model only when asked** (``keep``): the
  deployable model of a job (its refit, its chosen select round without a
  refit, ``nested_cv``'s final round) and the select rounds a rung's
  ``keep_weights`` asks for (``models.kept.SelectKeeper``) write their fitted
  model into the round's ``model/`` (``models/io/artifacts.py``), under the
  round's marker; a complete round asked for a model it does not hold fits it
  again (same rows, same seed, so the same model) and writes only that
  (``ensure``), its manifest then saying so (:data:`MODEL_FITTED_AGAIN`). With
  ``--keep-scoring-models`` a job's scoring model is kept the same way: its
  refit, or its chosen select round without a refit (``kept.KeepPlan.scoring``),
  with no ``kept.json``. A round's ``checkpoints/`` never outlive it.

A round's identity is its fit (``runs.FIELD_LEVELS``; :func:`round_spec`): its
role, the fingerprints of the people it is fitted on and -- for a ``select`` or
``inner`` round, always -- chosen on, the seed, the target and level only when
the fit reads them (early stopping, an array model), a refit's iteration count.
The parts it scores are outputs. So a finished round is **skipped** when asked
for again, by any experiment, and a job that died resumes at the round it died
on.

What is fitted on
-----------------
**The unmatched units.** Every eligible unit of the fit folds, whatever the
matched sets say: the matched reading is a way of *scoring* predictions (which
people are compared with which), not of fitting, so a matched and an unmatched
result share their fit runs. The scored fold's every unit is predicted.

**Weights**: with ``weighting="per_person"`` each
training row weighs ``1 / n_p`` for a person with ``n_p`` rows in the fit, so
every person carries the same total, then all are scaled by
``n_rows / n_persons`` so the mean weight is 1. The scaling changes no ratio;
it keeps a model's weight-denominated settings (logistic regression's
regularisation, XGBoost's ``min_child_weight``) on the scale they have for an
unweighted fit. The tuning fold is weighted the same way. Prediction is
unweighted. A model that takes no weights is refused for a weighted fit.

The predictions
---------------
``output_kind`` ``"probability"`` (or ``"score"`` for an estimator with
``decision_function`` only), one row per predicted unit per class **output**,
``output`` the class name: a **binary** task writes its positive class only
(the task spec's ``positive_class``), a multiclass one every class. A **value**
task's regressor (``output_kind`` ``"regression"``) writes one output per unit,
``models.schema.REGRESSION_OUTPUT``, a number in the target's units. A
**sequence** model's prediction is keyed by its first unit's ``window_start``
and its last unit's ``window_end``.

Choosing: the search service and the inner rounds
--------------------------------------------------
A job chooses before it predicts. Every trial (one trial of the rung's own
setting without a search) is fitted on each inner round's fit parts -- one
inner round, the fit parts against the select part, under ``single_split`` and
``inner: "holdout"``; the inner rounds of ``inner: "cv"`` -- as a round of its
own under the trial's setting, and scored on its select part's predictions
through the lent ``selection_scorer``. Which candidates are tried, when the
search ends and which trial won is the **search service**'s
(``models.search.run_search``), handed an *objective* that fits
one candidate's rounds and returns what they measured (the target and every
tracked metric, means over the inner rounds): a table rung's objective in
:func:`_fit_table_job`, an array rung's in :func:`_fit_array_job` (searchable:
the arrays hydrated once per job, each trial's select round stopping early on
the target, its network freed before the next).
A trial whose rounds could not be scored (one class, a target that is not
finite) or whose predictions are not finite (:func:`_check_finite`) is a
*failed* trial and the search goes on; a trial that runs out of memory pauses
the search (``search.SearchOutOfMemory``), and a bug stops it. **A job none
of whose settings could be scored** -- a search with no successful trial, or a
rung with nothing to choose whose one setting could not be fitted -- has no
model in its round: :class:`NotChosen` says why, and the
experiment goes on without it there (scikit-learn's ``error_score=nan``). A
rung with nothing to choose whose one setting was fitted but could not be
scored (the floor, which reports no label-free criterion) keeps that setting,
refitted and scored as any other, and only does not compete. Trials tied at
the best score are drawn among with the rung's seed and reported
(``search.choose``). Then the chosen setting is
refitted as a ``refit`` round: on the fit and select parts at the iteration
count (a table model) or epoch count (an array model) chosen on the select
part, or under ``inner: "cv"`` on every fit part for the median
of the inner rounds' chosen counts, rounded half up
(``tabular.models.fixed_iteration_params``). An array rung under ``inner:
"cv"`` is refused at load (its inner rounds are not built).
``nested_cv``'s **final round** is a job too: :func:`fit` with ``final=True``
(the inner scheme over every part, or a ``bayes`` search fitted *K* times) or
:func:`fit_final` (the best mean over the outer rounds' trials), its round of
role ``final`` fitted on every part, scoring nothing.

The service records the search as it runs (``learner-*/searches/search-<h16>.json``,
``search.SearchRecord`` through ``runs.write_search``), one visit per trial --
the setting's hash (:func:`_setting_hash`, the trial's ``setting-<h16>``), the
target (``score``) and every tracked metric (``scalars``), each inner round's
target in ``inner_scores``, the rounds that fitted it -- after every trial, so
a killed or paused run (``deadline``, ``--search-hours``) resumes where it
stopped, trial for trial. A job with a search and, under ``inner: "cv"``, a
job with nothing to choose (one visit) write one; an unsearched job
under ``single_split`` or ``inner: "holdout"`` writes none. The trials and the
choice are also returned to the experiment (``FitOutcome.trials``,
``FitOutcome.chosen``), which records them; leaderboard (a) is read from the
search records (``analysis.leaderboard.trials_table``).

What each round records of its selection data
---------------------------------------------
Every ``select`` and ``inner`` round -- every learner's, one with nothing to
choose included -- gets its ``metrics.json`` entry (``runs.write_metrics``)
once its selection predictions exist: the target and every tracked metric
(the experiment's ``metrics.report``) on its selection part at the selection
level, the scoring keys per class they cover, the threshold they were computed
at. All of it through the lent scorer (``selection_scorer``; ``riseup/models``
computes no metric), from the round's own ``select_predictions.parquet``, so
a round fitted earlier, by another experiment, is scored the same way; an
entry already there for the same scoring configuration is read, never
recomputed. Threshold metrics only at a threshold the fit can know -- ``fixed``
(its value) or ``train_prevalence`` (the positive share among the round's fit
units at the task's level, through the lent ``round_threshold``) -- never per round under ``tuned``.
A search ranks its trials by these targets.

The trial context
-----------------
Each round fitted gets a trial context (``train/context.py``) from the
``context`` factory, made with the round's directory and its identity labels
(:func:`round_labels`) once its marker is held, handed to the fitter, and
closed when the round ends; without a factory, the null context. What a fit
reports through it is its model's (``supervised/base.py``, a boosting model in
``tabular/models.py``); a skipped round gets none.

Which input kind
----------------
The model's registry entry says (``ModelSpec.input_kind``): a **table** model is
handed rows of :class:`~riseup.models.data.tabular.TableInputs`; an **array**
model the hourly arrays ``models/data/arrays.assemble`` builds, through
:func:`_fit_array_job` (``nested_cv``'s final round through :func:`_fit_final_array`).
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import math
import time
import typing as t

import numpy as np
import pandas as pd

from riseup.models import registry, schema
from riseup.models.io import runs
from riseup.models.train import context as trial_context
from riseup.preprocessing import schema as pre_schema
from riseup.preprocessing.io import paths, run_marker

__all__ = [
    "ARRAY_FIT_SETTINGS",
    "DIVERGED",
    "FINAL_NOT_CHOSEN",
    "MODEL_FITTED_AGAIN",
    "NOT_CHOSEN",
    "NOT_FITTED",
    "NOT_SCORED_ON_SELECTION",
    "TARGET_NOT_FINITE",
    "TARGET_UNDEFINED_ON_KEYS",
    "TOO_FEW_KEYS",
    "fit_describe",
    "ArraySource",
    "FinalFailed",
    "FitOutcome",
    "FitRequired",
    "NotChosen",
    "RoundOutcome",
    "RoundSpec",
    "WEIGHTINGS",
    "array_outputs",
    "choose_final",
    "class_indices",
    "fit",
    "fit_targets",
    "fit_final",
    "fit_round",
    "output_names",
    "person_weights",
    "plan_fit",
    "refit_iterations",
    "resolve_params",
    "round_labels",
    "round_spec",
    "task_content",
]

#: The manifest field saying a round's model was fitted again to be written after the round was complete (``ensure``:
#: same rows, same seed), ``true``, and absent where the round's model was written by the fit that made its
#: predictions. A table model fitted again is the same model; a network may not be, so a reader comparing the model's
#: predictions with the round's reads it.
MODEL_FITTED_AGAIN: str = "model_fitted_again"

#: Settings an array model's fit takes beside its builder's parameters, each
#: required (it decides the result, so it has no default) and recorded in the
#: run spec's ``model`` beside them.
ARRAY_FIT_SETTINGS: tuple[str, ...] = ("max_epochs",)

#: The weightings a fit accepts.
WEIGHTINGS: tuple[str, ...] = ("per_person", "none")

# --- why a round, or a whole job, could not be scored (an unscorable model) -------
# The library's own sentences, each a format string filled in where it is raised; the readers that put them in
# plain words (the Results tab, the dashboard's refusals) hold their patterns to these.

#: A select or inner round's ``metrics.json`` reason when a **model-reported** target (a clustering's label-free
#: criterion) is undefined on its selection keys: ``target`` filled in.
TARGET_UNDEFINED_ON_KEYS: str = ("the model-reported target {target!r} is undefined on these keys (one cluster among "
                                 "them, or as many clusters as keys)")

#: A select or inner round's ``metrics.json`` reason when its target has no finite value: ``target`` and ``value``
#: (``None`` where the model reports no such criterion: the floor, which reads no column).
TARGET_NOT_FINITE: str = "the target {target!r} is not finite ({value!r})"

#: A trial whose model predicted values that are not finite (:func:`_check_finite`): ``key``, ``n`` and ``what``.
DIVERGED: str = "model {key!r} diverged: {n} of its predictions on {what} are not finite"

#: A clustering trial whose fit part holds fewer keys than its clusters: ``n`` keys, ``k`` clusters.
TOO_FEW_KEYS: str = "{n} fit key(s) cannot be split into {k} clusters"

#: A trial's reason when one of its rounds could not be scored on its selection data: the rounds' ``reason``.
NOT_SCORED_ON_SELECTION: str = "the setting could not be scored on its selection data: {reason}"

#: :class:`NotChosen`'s reason for a job whose every setting failed: ``key``, ``n`` settings tried, and their
#: distinct ``reasons`` joined by ``"; "``.
NOT_CHOSEN: str = ("no setting of model {key!r} could be scored on its selection data in this round ({n} tried), so "
                   "it has no model there: {reasons}")

#: :class:`NotChosen`'s reason for a job with nothing to choose whose one setting could not be fitted: ``key`` and
#: the trial's ``reason``.
NOT_FITTED: str = "model {key!r} could not be fitted on this round's data, so it has no model there: {reason}"

#: Why ``nested_cv``'s final round of a rung is not fitted when the rung (any seed of it) has no model in some outer
#: round: its ``rounds`` (``"1"``, ``"0 and 2"``, ``"0, 1 and 2"``), recorded as the final job's reason. A decision
#: under either inner scheme: the outer rounds estimate a kept model's performance, so a rung missing
#: one keeps none, even where its final round could choose a setting.
FINAL_NOT_CHOSEN: str = ("it has no model in outer round(s) {rounds}, so it keeps no model: a final round is fitted "
                         "only for a rung with a model in every outer round, the rounds that estimate the kept "
                         "model's performance")

_PID = pre_schema.PARTICIPANT_ID_COLUMN
_KEY = list(schema.UNIT_KEY)


@dataclasses.dataclass(frozen=True)
class ArraySource:
    """What an array model reads: epoch channels at one resolution.

    Attributes
    ----------
    channels : tuple of str
        Epoch columns, in order (e.g. ``("steps", "hr_avg")``).
    epoch_length_s : int
        The resolution, which is the task's unit's.
    """

    channels: tuple[str, ...]
    epoch_length_s: int

    def record(self) -> list[dict[str, t.Any]]:
        return [{"channels": list(self.channels), "epoch_length_s": int(self.epoch_length_s)}]


@dataclasses.dataclass(frozen=True)
class RoundSpec:
    """One round of a protocol: which parts it fits on, selects on and evaluates (``experiment.rounds_for``).

    Attributes
    ----------
    outer : int or str
        The outer round's number (its evaluate part under ``nested_cv``, 0
        under ``single_split``), or ``"final"`` for ``nested_cv``'s final round
        (``experiment.FINAL_ROUND``), fitted on every part and scored on none.
    fit_parts : tuple of int
        The parts fitted on; empty under ``single_split``, which reads subsets.
    select_part : int or None
        The part chosen on, under ``nested_cv`` with ``inner: "holdout"``.
    evaluate_part : int or None
        The part scored; ``None`` under ``single_split`` and for the final round.
    inner : tuple or None
        Under ``inner: "cv"``, the inner rounds ``((fit_parts, select_part), ...)``:
        every part of ``fit_parts`` in turn as the select part, fitted on the
        others. ``None`` otherwise.
    subsets : dict or None
        ``single_split``'s round, read from the units' task sets rather than
        their parts (``experiment.SINGLE_SPLIT_SUBSETS``): ``{"fit": "task_fit",
        "select": "task_select", "evaluate": "task_evaluate"}``; its scored rows
        carry ``fold`` 0. ``None`` under ``nested_cv``.
    describe : bool
        The ``descriptive`` protocol's one round:
        fitted on, and assigning, every person the task reads; no part, no
        subset, nothing chosen or held out. Its scored rows carry ``fold`` 0.
    """

    outer: int | str
    fit_parts: tuple[int, ...]
    select_part: int | None
    evaluate_part: int | None
    inner: tuple | None = None
    subsets: dict | None = None
    describe: bool = False

    def record(self) -> dict[str, t.Any]:
        """The round as the experiment record writes it: ``describe`` only when set, so every other protocol's
        record keeps its form."""
        out = dataclasses.asdict(self)
        if not self.describe:
            out.pop("describe")
        return out


@dataclasses.dataclass(frozen=True)
class RoundOutcome:
    """What :func:`fit_round` did for one round.

    Attributes
    ----------
    run_id : str
        The round's id: its path below ``runs/`` (``runs.round_id``).
    state : str
        ``"fitted"`` (this call fitted it) or ``"skipped"`` (already complete).
    run_dir : str
    manifest : dict
    model : object or None
        Always ``None``: a fitted model is written to the round's ``model/``
        when kept, and never held after its round (an array search frees each
        trial's network).
    """

    run_id: str
    state: str
    run_dir: str
    manifest: dict
    model: t.Any = None


@dataclasses.dataclass(frozen=True)
class FitOutcome:
    """What one :func:`fit` call -- one job, one rung's outer round -- did.

    Attributes
    ----------
    run_id : str
        The **scoring round**: the one holding the evaluate part's
        ``predictions.parquet`` -- the refit round, or without a refit the
        chosen select round.
    state : str
        ``"fitted"`` when this call fitted any round, ``"skipped"`` when every
        round was complete already.
    run_dir : str
        The scoring round's directory.
    manifest : dict
        The scoring round's manifest.
    rounds : dict
        ``{"select": [round ids], "refit": round id or None}``: the chosen
        setting's select (or inner) rounds and the refit round -- what the
        experiment record points at.
    trials : pandas.DataFrame
        ``runs.TRIALS_COLUMNS``: every trial on every inner round, with the
        round directory that holds each fit and its selection score (NaN only
        where the round has none: a failed fit, nothing to score it by).
    chosen : dict
        The choice: ``params`` (the candidate, dotted), ``trial``, ``score``,
        ``tied_trials`` (when a tie was drawn), ``inner_iterations``,
        ``refit_iterations``, ``n_refit_units``, ``n_refit_participants``, and
        the model's own record.
    select_predictions : pandas.DataFrame
        The chosen setting's selection predictions (the select part's; under
        ``inner: "cv"`` the inner rounds' pooled, every fit unit once), on the
        predictions contract.
    search : str or None
        The job's search record (``runs.search_id``, a path below ``runs/``):
        a searched job's, or under ``inner: "cv"`` a job with nothing to
        choose's one-visit record; ``None`` otherwise.
    settings : dict
        Each setting the job tried, by its hash: ``candidate``, ``trial``,
        ``status``, ``score`` (its target on the selection data, the mean over
        inner rounds), ``iterations`` and ``rounds`` (one per inner round).
        What ``nested_cv``'s final round chooses among under ``inner:
        "holdout"``.
    kept : str or None
        The round holding the job's deployable model when it keeps one
        (``keep.deployable``): its refit, final or chosen select round.
    mapping_predictions : pandas.DataFrame or None
        A clustering job's only: the predictions of
        its selection keys by **the model that scores the evaluation data**
        (the refit's, or the chosen select round's without one) -- what the
        cluster with the largest share of the positive class is identified on,
        since a refit renumbers clusters. ``None`` for every other job, and for
        a final round, which identifies no cluster.
    """

    run_id: str
    state: str
    run_dir: str
    manifest: dict
    rounds: dict
    trials: pd.DataFrame
    chosen: dict
    select_predictions: pd.DataFrame
    search: str | None = None
    settings: dict = dataclasses.field(default_factory=dict)
    kept: str | None = None
    mapping_predictions: pd.DataFrame | None = None


class FitRequired(ValueError):
    """A round that is not complete, met while a rescore (which never fits) is running."""


class NotChosen(ValueError):
    """A job with no model in its round: no setting of its rung could be scored on the round's selection data.

    Raised by :func:`fit` where a search ended with no successful trial (``models.search.SearchFailed``), or where
    a rung with nothing to choose could not be fitted (its one trial failed, :data:`NOT_FITTED`). The rung is
    not chosen in that round and nothing is refitted or predicted there; the experiment goes on with the other
    rungs (``models.experiment.run_experiment`` records it, failed, with ``reason``), as scikit-learn's search does
    with a candidate whose every fit failed under ``error_score=nan``. A rung with nothing to choose whose one
    setting was fitted but could not be scored is not one: it is refitted and scored, and only does not compete.

    Attributes
    ----------
    reason : str
        :data:`NOT_CHOSEN` or :data:`NOT_FITTED`, filled in.
    search : str or None
        The job's search record id (``runs.search_id``), whose visits say each trial's reason; ``None`` without one.
    rounds : list of str
        The rounds the trials reached, a failed one included.
    trials : pandas.DataFrame
        The job's trials table (``runs.TRIALS_COLUMNS``), every score NaN.
    """

    def __init__(self, reason: str, *, search: str | None, rounds: t.Sequence[str], trials: pd.DataFrame) -> None:
        self.reason = str(reason)
        self.search = search
        self.rounds = list(rounds)
        self.trials = trials
        super().__init__(self.reason)


def _not_chosen(key: str, result, *, search_id: str | None, records: t.Sequence[dict]) -> NotChosen:
    """A search with no successful trial as :class:`NotChosen`: each trial's reason once, the prefix the objective
    adds (:data:`NOT_SCORED_ON_SELECTION`) said once for all."""
    prefix = NOT_SCORED_ON_SELECTION.format(reason="")
    reasons = "; ".join(dict.fromkeys(str(v["reason"]).removeprefix(prefix) for v in result.trials))
    rounds = list(dict.fromkeys(str(r["round"]) for r in records if r.get("round")))
    return NotChosen(NOT_CHOSEN.format(key=key, n=len(result.trials), reasons=reasons), search=search_id,
                     rounds=rounds, trials=runs.trials_frame(records))


def _not_fitted(key: str, reason: str, rounds: t.Sequence[str], *, search_id: str | None = None) -> NotChosen:
    """A rung with nothing to choose whose one trial failed to be fitted (``reason``) as :class:`NotChosen`: the
    same words whether it ran no search or, under ``inner: "cv"``, a search of one trial (``search_id``)."""
    records = [{"trial": 0, "inner_round": i, "params": "{}", "score": float("nan"), "chosen_iteration": None,
                "seconds": None, "round": run_id} for i, run_id in enumerate(rounds)]
    return NotChosen(NOT_FITTED.format(key=key, reason=reason), search=search_id, rounds=list(rounds),
                     trials=runs.trials_frame(records))


def _unchosen(key: str, search, result, *, search_id: str | None, records: t.Sequence[dict]) -> NotChosen:
    """A job whose search scored no trial and that keeps no setting (:func:`_only_setting` said so) as
    :class:`NotChosen`: :data:`NOT_FITTED` for a rung with nothing to choose (its one setting could not be fitted),
    :data:`NOT_CHOSEN` for one that searched."""
    if search is None:
        rounds = list(dict.fromkeys(str(r["round"]) for r in records if r.get("round")))
        return _not_fitted(key, str(result.trials[0]["reason"]), rounds, search_id=search_id)
    return _not_chosen(key, result, search_id=search_id, records=records)


# --- small pure pieces ------------------------------------------------------------


def resolve_params(key: str, params: t.Mapping[str, t.Any]) -> dict[str, t.Any]:
    """A model's hyperparameters with every builder default filled in: what a run records and hashes.

    So a run's identity is the values it ran with, not the subset its spec
    wrote: a builder default that changes re-identifies every run that took it.
    A default that depends on a count (``models.domains.count_defaults``: an
    LSTM's ``dropout``, 0 with one layer and 0.1 above) is written as the value
    the builder takes for the given count.

    Raises
    ------
    ValueError
        A parameter the model does not declare (naming those it does).
    """
    entry = registry.MODELS.get(key)
    is_array = entry.spec is not None and entry.spec.input_kind == "array"
    accepted = set(entry.params) | (set(ARRAY_FIT_SETTINGS) if is_array else set())
    unknown = sorted(set(params) - accepted)
    if unknown:
        raise ValueError(f"model {key!r} takes no parameter(s) {unknown}; it takes {sorted(accepted)}")
    if is_array:
        lacking = [k for k in ARRAY_FIT_SETTINGS if k not in params]
        if lacking:
            raise ValueError(f"array model {key!r} needs {lacking} in its params: it decides the result, "
                             "so it has no default")
    resolved: dict[str, t.Any] = {}
    try:
        resolved = registry.MODELS.defaults(key)
    except ImportError:
        # Unavailable here (its requirements are missing): record what was given;
        # building it will say what is missing.
        pass
    resolved.update(params)
    if entry.spec is not None and entry.spec.params_model is not None:
        # A default that depends on a count (an LSTM's dropout on its layers), written as the value the builder takes.
        from riseup.models import domains

        resolved.update(domains.count_defaults(entry.spec.params_model, params))
    return resolved


def open_count_defaults(key: str, params: t.Mapping[str, t.Any],
                        given: t.Collection[str] | None) -> dict[str, t.Any]:
    """A rung's resolved setting less each default that depends on a count the rung did not give.

    A rung's base spec holds its setting resolved (:func:`resolve_params`), a count-dependent default filled for the
    rung's own count (``models.domains.count_defaults``: an LSTM's dropout, 0 with one layer and 0.1 above). A search
    that draws the count merges each candidate into that setting, so the filled value would stand as if given and
    every trial would take the default of the rung's count, not its own. Left out here where ``given`` (the names the
    rung's params wrote) lacks it, each trial's :func:`resolve_params` fills it for the trial's count; with no search
    it fills the same value back, so nothing that was not searched changes. ``given`` ``None`` keeps the setting as it
    is.
    """
    entry = registry.MODELS.get(key)
    if given is None or entry.spec is None or entry.spec.params_model is None:
        return dict(params)
    from riseup.models import domains

    open_ = set(domains.count_defaults(entry.spec.params_model, {})) - set(given)
    return {name: value for name, value in params.items() if name not in open_}


def refit_iterations(counts: t.Sequence[int]) -> int:
    """The iteration (or epoch) count a refit or ``nested_cv``'s final round runs for: the median of its chosen select
    rounds' counts, rounded half up (``floor(median + 0.5)``, never Python's half-to-even ``round``).

    The one definition: the fitter runs the count and the planner (``models.experiment``) names the refit round by
    it, so a second spelling would name a round that is never fitted.
    """
    return int(math.floor(float(np.median([int(c) for c in counts])) + 0.5))


def output_names(class_names: t.Sequence[str], positive_class: str | None, *, n_clusters: int | None = None,
                 scores: bool = True) -> list[str]:
    """The outputs a fit run writes: the positive class of a binary task, every class of a multiclass one, and
    ``models.schema.REGRESSION_OUTPUT`` for a value task (no class: one number per unit).

    A **clustering** fit (``n_clusters`` given) is named from its number of
    clusters, never from the classes: ``assignment``, then ``cluster_0`` .. ``cluster_<k-1>``
    (``models.schema.clustering_outputs``), the scores left out for a model that gives none (``scores``
    false: Ward)."""
    if n_clusters is not None:
        names = schema.clustering_outputs(n_clusters)
        return names if scores else names[:1]
    if not class_names:
        return [schema.REGRESSION_OUTPUT]
    if len(class_names) == 2:
        if positive_class is None:
            raise ValueError("a binary task names its positive class")
        return [positive_class]
    return list(class_names)


def class_indices(targets: pd.Series, class_names: t.Sequence[str], positive_class: str | None) -> np.ndarray:
    """Targets as class indices: a binary task's positive class is 1, the other 0; else the class order.

    Raises
    ------
    ValueError
        A target that is no class of the task.
    """
    values = targets.astype("string")
    unknown = sorted(set(values.dropna().unique()) - set(class_names))
    if unknown or values.isna().any():
        raise ValueError(f"target(s) {unknown or ['<NA>']} are no class of {list(class_names)}")
    if len(class_names) == 2:
        return (values == positive_class).to_numpy(dtype=bool).astype("int64")
    order = {name: i for i, name in enumerate(class_names)}
    return values.map(order).to_numpy(dtype="int64")


def target_column(class_names: t.Sequence[str]) -> str:
    """The units column a fit's ``y`` is read from (:func:`fit_targets`): ``target`` for a classification task,
    ``target_value`` for a value task (no classes). What an array job carries onto its fit and select pieces."""
    return "target" if class_names else "target_value"


def fit_targets(rows: pd.DataFrame, class_names: t.Sequence[str], positive_class: str | None, *,
                reads_labels: bool = True) -> np.ndarray | None:
    """What a fit is handed as ``y``, by the task's target kind: the one dispatch.

    A classification task (``class_names`` given): class indices
    (:func:`class_indices`). A value task (no classes): ``target_value`` as
    ``float64``. A model that reads no labels (``ModelSpec.needs_labels``
    false): ``None``, whatever ``rows`` hold -- no target reaches its fit.
    Table and array models alike.

    Raises
    ------
    ValueError
        A target that is no class of the task; a value task's rows without a
        finite ``target_value`` on every row.
    """
    if not reads_labels:
        return None
    if class_names:
        return class_indices(rows[target_column(class_names)], class_names, positive_class)
    values = rows[target_column(class_names)].to_numpy(dtype="float64")
    if not np.isfinite(values).all():
        raise ValueError(f"{int((~np.isfinite(values)).sum())} unit(s) of the fit carry no finite target_value")
    return values


def array_outputs(model: t.Any, inputs: t.Any, *, output_kind: str) -> np.ndarray:
    """A supervised array model's predictions of ``inputs`` (an ``arrays.ArrayInputs``), by its output kind.

    The one dispatch, for a round's fit (:func:`_fit_array_job`,
    :func:`_fit_final_array`) and a kept model's application
    (``apply._predict_array``, through ``apply.array_inputs``): ``"probability"`` (a classifier) is
    ``predict_proba``'s ``(n, n_classes)``; ``"regression"`` (a regressor) is
    ``predict``'s numbers in the target's units, as one column ``(n, 1)``, the
    shape ``TableModel.predict`` gives a regressor's. ``output_kind`` is the
    model's declared kind (``ModelSpec.output_kind``), never assumed.

    Raises
    ------
    ValueError
        An output kind no array model has.
    """
    extra = inputs.model_inputs()
    values, mask = extra.pop("values"), extra.pop("mask")
    if output_kind == "probability":
        return np.asarray(model.predict_proba(values, mask, **extra), dtype="float64")
    if output_kind == "regression":
        return np.asarray(model.predict(values, mask, **extra), dtype="float64").reshape(len(values), 1)
    raise ValueError(f"an array model's output kind is 'probability' or 'regression' (ModelSpec.output_kind), got "
                     f"{output_kind!r}")


def person_weights(participant_ids: pd.Series, weighting: str) -> np.ndarray | None:
    """Per-row weights for one fit (module docstring), or ``None`` for ``weighting="none"``.

    ``1 / n_p`` per row of a person with ``n_p`` rows, scaled to a mean of 1.
    """
    if weighting not in WEIGHTINGS:
        raise ValueError(f"weighting must be one of {WEIGHTINGS}, got {weighting!r}")
    if weighting == "none":
        return None
    ids = participant_ids.astype(str).reset_index(drop=True)
    counts = ids.map(ids.value_counts()).to_numpy(dtype="float64")
    weights = 1.0 / counts
    return weights * (len(ids) / ids.nunique())


# --- the spec of a rung and of its rounds -----------------------------------------------


def task_content(task_record: t.Mapping[str, t.Any], *, reads_labels: bool = True) -> dict[str, t.Any]:
    """The task level's ``task`` field from ``TaskUnits.record()`` (the unmatched units): what is learned, on whom.

    The task spec as a dict (it names the labelling and the split), its hash,
    the units hash, the label file's version and the split's fingerprints --
    never a participant, a count or a model (``runs.FIELD_LEVELS``).

    A task whose fit reads no labels (``reads_labels`` false, the preset's
    ``fit_reads_labels``) carries **no label version** and the
    units' **observation hash** (``tasks.units.observation_hash``) in place of
    their units hash, which hashes the targets: changing every label then
    moves none of its fits' ids. A labelled task's content is as it was.

    A **state** task's (task kind ``novelty``) is the third form: the spec, its
    hash, the split and each events labelling's version (``events_versions``), no units hash and no label version,
    since a stream round's scores read the knowledge dates and no state label.
    """
    split = {"name": task_record["task_spec"]["split"], "assignment_hash": task_record["assignment_hash"],
             "fold_assignment_hash": task_record["fold_assignment_hash"]}
    if task_record.get("subset_assignment_hash") is not None:
        split["subset_assignment_hash"] = task_record["subset_assignment_hash"]
    if task_record.get("task_kind") == schema.NOVELTY:
        # A stream round's: its scores read the events labellings' knowledge dates
        # and no state labelling, so it holds their versions and no units hash; a moved cold day re-scores the
        # record and re-runs no round, a moved event re-runs every round.
        return {
            "spec": dict(task_record["task_spec"]),
            "task_spec_hash": task_record["task_spec_hash"],
            "events_versions": dict(task_record["events_versions"]),
            "split": split,
        }
    if not reads_labels:
        return {
            "spec": dict(task_record["task_spec"]),
            "task_spec_hash": task_record["task_spec_hash"],
            "observation_hash": task_record["observation_hash"],
            "split": split,
        }
    return {
        "spec": dict(task_record["task_spec"]),
        "task_spec_hash": task_record["task_spec_hash"],
        "units_hash": task_record["units_hash"],
        "label_source_version": task_record["label_source_version"],
        "split": split,
    }


def plan_fit(
    *,
    model: str,
    params: t.Mapping[str, t.Any],
    task_record: t.Mapping[str, t.Any],
    weighting: str,
    level: str,
    inputs: list[dict[str, t.Any]],
    selection: dict[str, t.Any] | None,
    seed: int,
    split_id: str,
    cohort: str,
    labelling_id: str | None,
    canonical_build_id: str | None,
    permute_targets: str | None = None,
    permute_within: str | None = None,
    reads_labels: bool = True,
    permute_scheme: str | None = None,
    unfinished_build_id: str | None = None,
) -> runs.RunSpec:
    """The :class:`~riseup.models.io.runs.RunSpec` a rung's rounds are built from, without touching anything.

    Its task, learner and setting levels are complete: the task from
    ``task_record`` (``TaskUnits.record()`` of the **unmatched** units,
    :func:`task_content`), the learner from the model's key, ``inputs``,
    ``weighting``, ``level`` and ``permute_targets``, the setting from the
    resolved parameters. Its round level is open -- no ``role``, no ``folds``
    -- until :func:`round_spec` closes it for one round. ``permute_targets``
    and ``permute_within`` mark a permutation control and the column its
    classes are permuted within (the protocol's part column): the draw
    differs by it, so they are the learner's, as is ``permute_scheme``
    (``RunSpec.permute_scheme``: a value task's control). ``selection`` is what
    a **select** round's fit reads of its selection data (``{"by":
    "validation_loss"}`` for early stopping, the target and level for an array
    model, ``None`` for a fit that reads none); ``seed`` the replicate.
    ``reads_labels`` false (a task whose fit reads no labels):
    the task carries no label version (:func:`task_content`) and the run names
    no labelling. ``canonical_build_id`` and ``unfinished_build_id`` are the
    build read (``runs.read_build``): the second is set only for a build that
    never recorded itself as finished, so every other round keeps its id.
    """
    return runs.RunSpec(
        verb="fit",
        model={"key": model, **resolve_params(model, params)},
        seed=int(seed),
        split_id=split_id,
        cohort=cohort,
        labelling_id=labelling_id if reads_labels else None,
        canonical_build_id=canonical_build_id,
        unfinished_build_id=unfinished_build_id,
        selection=selection,
        task=task_content(task_record, reads_labels=reads_labels),
        weighting=weighting,
        level=level,
        inputs=list(inputs),
        permute_targets=permute_targets,
        permute_within=None if permute_targets is None else permute_within,
        permute_scheme=None if permute_targets is None else permute_scheme,
    )


#: The outer label a ``describe`` round is written under: none (``round-describe-<h16>``), whatever its round's
#: ``RoundSpec.outer``; the planner finds it under the same (``models.experiment.plan_experiment``).
DESCRIBE_OUTER: None = None


def round_spec(
    base: runs.RunSpec,
    *,
    role: str,
    fit_ids: t.Iterable[str],
    select_ids: t.Iterable[str] | None = None,
    params: t.Mapping[str, t.Any] | None = None,
    iterations: int | None = None,
    selection: t.Any = ...,
) -> runs.RunSpec:
    """One round's spec from a rung's base (:func:`plan_fit`): its role, its people, its setting, its count.

    Parameters
    ----------
    base : RunSpec
    role : str
        One of ``runs.ROLES``.
    fit_ids, select_ids
        The participants the round is fitted on and (``select``/``inner``
        rounds, always) chosen on; fingerprinted (``runs.people_fingerprint``).
    params : mapping, optional
        The round's resolved setting where it is not the base's (a trial).
    iterations : int, optional
        A refit's iteration count, chosen on selection data.
    selection
        The round's ``selection``; the base's when not given, ``None`` for a
        refit, which reads no selection data.
    """
    folds: dict[str, t.Any] = {"fit": runs.people_fingerprint(fit_ids)}
    if select_ids is not None:
        folds["select"] = runs.people_fingerprint(select_ids)
    model = base.model if params is None else {"key": base.model["key"], **params}
    chosen = base.selection if selection is ... else selection
    return dataclasses.replace(
        base, role=role, folds=folds, model=model, selection=chosen,
        refit=None if iterations is None else {"iterations": int(iterations)})


def round_labels(spec: runs.RunSpec, *, outer: int | str | None = None, inner: int | None = None,
                 run_id: str | None = None) -> dict[str, t.Any]:
    """A round's identity labels, what a context factory is handed beside the round's directory.

    The four level directories' names (``task``, ``learner``, ``setting``,
    ``round``), the round's id (its path below ``runs/``), its role, outer and
    inner round, the model's key and its resolved setting (``params``):
    readable, and no data -- what a tracker groups and names a round by.
    """
    run_id = runs.round_id(spec, outer=outer) if run_id is None else run_id
    names = runs.split_round_id(run_id)
    return {**names, "round_id": run_id, "role": spec.role, "outer": outer, "inner": inner,
            "model": spec.model["key"], "params": {k: v for k, v in spec.model.items() if k != "key"}}


# --- one round --------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class _RoundResult:
    """What a round's fitter returns: the predictions it made, and what the fit chose."""

    output_kind: str
    select: tuple[pd.DataFrame, np.ndarray] | None = None
    predict: tuple[pd.DataFrame, np.ndarray] | None = None
    chosen: dict = dataclasses.field(default_factory=dict)
    chosen_iteration: int | None = None
    stop_reason: str | None = None
    model: t.Any = None
    extra: dict = dataclasses.field(default_factory=dict)


def _proba_frame(run_id, keys, proba, outputs, class_names, positive_class) -> pd.DataFrame:
    return _predictions_frame(run_id, keys, proba, outputs, class_names, positive_class)


def _proba_from_predictions(table: pd.DataFrame, keys: pd.DataFrame, class_names: t.Sequence[str],
                            positive_class: str | None) -> np.ndarray:
    """A written predictions table back as an ``(n, n_classes)`` array in ``keys``' row order.

    The inverse of :func:`_predictions_frame`, for a round read back rather
    than fitted: a binary task's positive-class column fills ``[1 - p, p]``; a
    value task's one output fills the one column.
    """
    wanted = keys[_KEY].astype({_PID: str}).reset_index(drop=True)
    wanted["_order"] = np.arange(len(wanted))
    table = table.astype({_PID: str})
    # The outputs written (output_names): a binary task's positive class, every class, or a value task's one
    # number; the array has a column per class (binary: both), or one for a value task.
    columns = output_names(class_names, positive_class)
    out = np.empty((len(wanted), max(len(class_names), 1)), dtype="float64")
    for i, name in enumerate(columns):
        mine = table.loc[(table["output"] == name).to_numpy(dtype=bool), _KEY + ["value"]]
        joined = wanted.merge(mine, on=_KEY, how="left", validate="one_to_one").sort_values("_order")
        if joined["value"].isna().any():
            raise ValueError(f"a complete round's predictions lack {int(joined['value'].isna().sum())} unit(s) of "
                             "the part it is read for")
        values = joined["value"].to_numpy(dtype="float64")
        if len(class_names) == 2:
            out[:, 1], out[:, 0] = values, 1.0 - values
        else:
            out[:, i] = values
    return out


def fit_round(
    root: paths.StorePath,
    *,
    spec: runs.RunSpec,
    outer: int | str | None,
    fitter: t.Callable[[], _RoundResult],
    parts: t.Mapping[str, t.Sequence],
    outputs: t.Sequence[str],
    class_names: t.Sequence[str],
    positive_class: str | None,
    n_fit_units: int,
    n_fit_participants: int,
    inner: int | None = None,
    overwrite: bool = False,
    rescore: bool = False,
    command: str | None = None,
    filesystem=None,
    context_factory: trial_context.ContextFactory | None = None,
    keep: bool = False,
    ensure: bool = False,
    **ledger: t.Any,
) -> RoundOutcome:
    """Fit one round into its directory of the tree, or skip it when it is complete.

    The round's state decides (``runs.run_state``): ``complete`` is skipped
    (unless ``overwrite``), ``running`` -- a live marker -- refuses
    (``run_marker.RunInProgress``, exit 4), ``absent`` and ``resumable`` (a
    stale marker, a ``failed`` or ``stopped`` manifest) are fitted. The level
    files are written where absent, the marker held, a ``running`` manifest
    written before the fit, the tables written and the manifest finished
    ``complete`` -- or ``failed`` (``stopped`` on a SIGTERM) when the fitter
    raises, which propagates.

    Parameters
    ----------
    root : Path or str
    spec : RunSpec
        The round's spec (:func:`round_spec`).
    outer : int or str or None
        The outer round's label (``o<k>``), in no hash.
    fitter : callable
        ``fitter(context)``: fits the round, reporting to ``context`` (its
        trial context), and returns a :class:`_RoundResult`; called only when
        the round is fitted.
    parts : mapping
        The readable parts: ``{"fit": [...], "select": [...], "scored": [...]}``
        -- part numbers, or ``single_split``'s subset names -- recorded in the
        manifest and hashed nowhere.
    outputs, class_names, positive_class
        What the predictions tables write.
    n_fit_units, n_fit_participants : int
    inner : int, optional
        An inner round's number within its outer round.
    overwrite : bool
        Refit a complete round rather than skipping it.
    rescore : bool
        A rescore never fits: a round that is not complete raises :class:`FitRequired`.
    command : str, optional
        Recorded in the manifest and the run marker.
    context_factory : ContextFactory, optional
        Makes the round's trial context (module docstring), once the round is
        to be fitted and its marker held; closed when the round ends, before
        its manifest is finished (so a complete round's records are written).
        ``None``: the null context.
    keep : bool
        Write the fitted model into the round's ``model/`` when this call fits
        it (``artifacts.save_model``), under the marker, before the manifest
        says ``complete``. A round fitted again that held a model keeps one.
    ensure : bool
        For a complete round skipped: when it holds no model, fit it again
        (``fitter`` with the null context: same rows, same seed, so the same
        model) and write only the model, under ``runs.amend_round``; its
        predictions and manifest stay as they are but for ``model_format`` and
        :data:`MODEL_FITTED_AGAIN`. A rescore fits nothing: the round stays
        without a model.
    **ledger
        Anything else the manifest records (counts, the device, ...).

    Raises
    ------
    run_marker.RunInProgress
        A live process is fitting this round.
    FitRequired
        ``rescore`` and the round is not complete (or holds no model ``ensure`` asks for).
    search.TrialFailed
        The fit failed as a trial (a model that diverged, more clusters than keys), now or when the round was
        fitted: recorded in its manifest (``runs.TRIAL_FAILED_FIELD``), a settled outcome raised again without
        fitting, a rescore included; ``overwrite`` fits it again.
    """
    from riseup.models import search as search_mod
    from riseup.models.io import artifacts

    run_id = runs.find_round(root, spec, outer=outer, filesystem=filesystem)
    directory = runs.run_dir(root, run_id)
    models_dir = paths.join(directory, runs.MODEL_DIRNAME)
    state = runs.run_state(directory, filesystem=filesystem)
    settled = None if overwrite or state != "resumable" else runs.failed_trial(directory, filesystem=filesystem)
    if settled is not None:
        # A failed trial, as a search record keeps one: the same rows and seed fail the same way, so it is never
        # fitted again (and a rescore, which never fits, reads it as recorded).
        marker = run_marker.read_marker(directory, filesystem)
        if marker is not None and run_marker.marker_state(marker) == run_marker.STALE:
            run_marker.clear_marker(directory, filesystem)
        raise search_mod.TrialFailed(settled)
    if state == "complete" and not overwrite:
        marker = run_marker.read_marker(directory, filesystem)
        if marker is not None and run_marker.marker_state(marker) == run_marker.STALE:
            # A crash after the round completed left its marker: swept now, not left for a reader to wonder at.
            run_marker.clear_marker(directory, filesystem)
        manifest = runs.read_manifest(directory, filesystem=filesystem) or {}
        # Reused as it is: said when it was made under other code or packages (never refused; runs.version_drift).
        runs.warn_version_drift(manifest, reused="a complete fit round")
        # A rescore fits nothing, a model included: the round stays without one (the experiment says so).
        if ensure and not rescore and artifacts.has_model(models_dir, filesystem=filesystem) is None:
            manifest = _ensure_model(directory, spec=spec, fitter=fitter, filesystem=filesystem)
        return RoundOutcome(run_id=run_id, state="skipped", run_dir=str(directory), manifest=manifest)
    if rescore:
        raise FitRequired(f"round {run_id} is {state}, and a rescore never fits; run without --rescore to fit it")
    # A round fitted again that held a model keeps one: the kept weights now describe this fit (a kept round's
    # model is rewritten, never left describing another fit).
    keep = bool(keep) or artifacts.has_model(models_dir, filesystem=filesystem) is not None
    runs.write_level_files(root, spec, outer=outer, filesystem=filesystem)
    paths.mkdir(directory, filesystem)
    recorded_parts = {k: [_part(v) for v in parts.get(k, [])] for k in ("fit", "select", "scored")}
    # A live marker -- another process fitting this round -- raises RunInProgress here.
    with run_marker.hold(directory, command=command or "fit", filesystem=filesystem):
        manifest = runs.start_manifest(
            spec=spec, command=command, outer=outer,
            role=spec.role, inner=inner, parts=recorded_parts,
            seed=int(spec.seed), data_root=str(root), class_names=list(class_names), positive_class=positive_class,
            outputs=list(outputs), n_fit_units=int(n_fit_units), n_fit_participants=int(n_fit_participants),
            stop_reason=None, chosen_iteration=None, seconds=None, peak_rss_bytes=None, peak_device_bytes=None,
            **ledger,
        )
        runs.write_manifest(directory, manifest, filesystem=filesystem)
        # A round fitted again (overwritten, or resumed after a crash) is scored again: an earlier fit's
        # selection scores describe a model this fit replaces.
        paths.remove_file(paths.join(directory, runs.METRICS_NAME), filesystem)
        started = time.perf_counter()
        status, exit_code, extra = "failed", 1, {}
        context = (trial_context.NullContext(directory) if context_factory is None
                   else context_factory(directory, round_labels(spec, outer=outer, inner=inner, run_id=run_id)))
        closed = False
        try:
            result = fitter(context)
            declared = getattr(registry.MODELS.get(spec.model["key"]).spec, "output_kind", None)
            if result.output_kind not in schema.ROUND_OUTPUT_KINDS or (
                    declared is not None and result.output_kind != declared):
                # The model's declared kind is read, never assumed: a number is no probability.
                raise ValueError(f"model {spec.model['key']!r} returned output kind {result.output_kind!r}; it "
                                 f"declares {declared!r}, and a fitted round's is one of "
                                 f"{list(schema.ROUND_OUTPUT_KINDS)}")
            extra = {"output_kind": result.output_kind, "chosen": result.chosen,
                     "chosen_iteration": result.chosen_iteration, "stop_reason": result.stop_reason, **result.extra}
            if result.select is not None:
                table = _proba_frame(run_id, result.select[0], result.select[1], outputs, class_names, positive_class)
                if table["value"].isna().any():
                    raise ValueError(f"model {spec.model['key']!r} predicted {int(table['value'].isna().sum())} "
                                     "missing value(s) on its selection data")
                runs.write_select_predictions(root, run_id, table, filesystem=filesystem)
                extra["n_select_rows"] = int(len(table))
            if result.predict is not None:
                table = _proba_frame(run_id, result.predict[0], result.predict[1], outputs, class_names,
                                     positive_class)
                if table["value"].isna().any():
                    raise ValueError(f"model {spec.model['key']!r} predicted {int(table['value'].isna().sum())} "
                                     "missing value(s)")
                runs.write_predictions(root, run_id, table, filesystem=filesystem)
                extra["n_rows"] = int(len(table))
            if keep:
                if result.model is None:
                    raise ValueError(f"model {spec.model['key']!r}'s round is kept, and its fit returned no model")
                paths.remove_tree(models_dir, filesystem)
                extra["model_format"] = artifacts.save_model(
                    models_dir, result.model, key=spec.model["key"],
                    normalisation=(result.chosen or {}).get("normalisation"), filesystem=filesystem)
            # No checkpoint outlives its round; the weights a round keeps are its model/.
            paths.remove_tree(paths.join(directory, runs.CHECKPOINTS_DIRNAME), filesystem)
            closed = True
            trial_context.close(context)
            status, exit_code = "complete", 0
        except search_mod.TrialFailed as failed:
            # Settled: the round is never fitted again for it but under --overwrite (runs.failed_trial).
            extra[runs.TRIAL_FAILED_FIELD] = failed.reason
            raise
        except SystemExit as stop:
            status = "stopped"
            exit_code = stop.code if isinstance(stop.code, int) else 1
            raise
        finally:
            if not closed:
                with contextlib.suppress(Exception):  # the fit's own error is the one to report
                    trial_context.close(context)
            manifest = runs.finish_manifest(
                manifest, status=status, exit_code=exit_code, seconds=time.perf_counter() - started,
                peak_rss_bytes=runs.peak_rss_bytes(), peak_device_bytes=runs.peak_device_bytes(), **extra)
            runs.write_manifest(directory, manifest, filesystem=filesystem)
    return RoundOutcome(run_id=run_id, state="fitted", run_dir=str(directory), manifest=manifest)


def _ensure_model(directory, *, spec: runs.RunSpec, fitter: t.Callable, filesystem) -> dict:
    """A complete round's model, fitted again and written into its ``model/`` under its marker (``fit_round``'s
    ``ensure``); its tables untouched. Returns the manifest, ``model_format`` and :data:`MODEL_FITTED_AGAIN` added."""
    from riseup.models.io import artifacts

    result = fitter(trial_context.NullContext(directory))
    if result.model is None:
        raise ValueError(f"model {spec.model['key']!r}'s round is kept, and its fit returned no model")
    models_dir = paths.join(directory, runs.MODEL_DIRNAME)
    with runs.amend_round(directory, filesystem=filesystem, command="amend kept model") as manifest:
        paths.remove_tree(models_dir, filesystem)
        fmt = artifacts.save_model(models_dir, result.model, key=spec.model["key"],
                                   normalisation=(result.chosen or {}).get("normalisation"), filesystem=filesystem)
        manifest = {**manifest, "model_format": fmt, MODEL_FITTED_AGAIN: True}
        runs.write_manifest(directory, manifest, filesystem=filesystem)
    return manifest


def _part(value: t.Any) -> int | str:
    """A part as a manifest records it: an outer part's number, or a task set's name."""
    return str(value) if isinstance(value, str) else int(value)


def _score_evaluate_into(root, run_id: str, keys: pd.DataFrame, proba: np.ndarray, *, outputs, class_names,
                         positive_class, scored: t.Sequence, filesystem, model: t.Any = None,
                         key: str | None = None, normalisation: t.Mapping | None = None) -> dict:
    """Without a refit: write the evaluate part's predictions into the chosen select round and list the part scored.

    A complete round is written into only under its marker (``runs.amend_round``):
    the predictions first, then (when ``model`` is given, the round being the
    deployable one) its kept model, then the manifest's ``parts["scored"]``;
    a crash between them leaves a round :func:`_scored_evaluate` repairs next time.
    """
    from riseup.models.io import artifacts

    table = _proba_frame(run_id, keys, proba, outputs, class_names, positive_class)
    if table["value"].isna().any():
        raise ValueError(f"the chosen model predicted {int(table['value'].isna().sum())} missing value(s)")
    directory = runs.run_dir(root, run_id)
    with runs.amend_round(directory, filesystem=filesystem, command="amend predictions") as manifest:
        runs.write_predictions(root, run_id, table, filesystem=filesystem)
        manifest = _with_scored(manifest, scored, n_rows=int(len(table)))
        if model is not None:
            models_dir = paths.join(directory, runs.MODEL_DIRNAME)
            paths.remove_tree(models_dir, filesystem)
            manifest["model_format"] = artifacts.save_model(models_dir, model, key=key, normalisation=normalisation,
                                                            filesystem=filesystem)
            # The model that wrote these predictions: not one fitted again after them.
            manifest.pop(MODEL_FITTED_AGAIN, None)
        runs.write_manifest(directory, manifest, filesystem=filesystem)
    return manifest


def _with_scored(manifest: t.Mapping[str, t.Any], scored: t.Sequence, *, n_rows: int | None = None) -> dict:
    parts = dict(manifest.get("parts") or {})
    parts["scored"] = sorted({*(parts.get("scored") or []), *(_part(v) for v in scored)}, key=str)
    out = {**manifest, "parts": parts}
    if n_rows is not None:
        out["n_rows"] = n_rows
    return out


def _scored_evaluate(root, run_id: str, *, scored: t.Sequence, overwrite: bool, rescore: bool, filesystem,
                     rebuild: t.Callable[[], tuple[pd.DataFrame, np.ndarray, t.Any, t.Mapping | None]], outputs,
                     class_names, positive_class, keep: bool = False, key: str | None = None) -> dict:
    """The chosen select round's predictions of the evaluate part, in place (no refit), and its kept model.

    Written already (by this experiment or another reaching the round): left
    as they are, the manifest repaired under the marker if a crash left the
    part unlisted. Absent, or ``overwrite``: ``rebuild()`` fits the round's
    model again -- same rows, same seed, so the same model -- and predicts the
    part, written under ``runs.amend_round``. With ``keep`` (the round holds the
    job's deployable model, or its scoring model) the model is written into the
    round's ``model/`` too, by the same rebuild; a round whose predictions are
    there and whose model is not is rebuilt for the model alone, its manifest
    then saying so (:data:`MODEL_FITTED_AGAIN`). ``rebuild()`` returns
    ``(keys, proba, model, normalisation)``. A rescore fits nothing.
    """
    from riseup.models.io import artifacts

    directory = runs.run_dir(root, run_id)
    manifest = runs.read_manifest(directory, filesystem=filesystem) or {}
    present = paths.exists(paths.join(directory, runs.PREDICTIONS_NAME), filesystem)
    held = artifacts.has_model(paths.join(directory, runs.MODEL_DIRNAME), filesystem=filesystem) is not None
    if present and not overwrite:
        listed = {str(p) for p in (manifest.get("parts") or {}).get("scored") or []}
        if not {str(_part(v)) for v in scored} <= listed:
            with runs.amend_round(directory, filesystem=filesystem, command="amend parts") as manifest:
                manifest = _with_scored(manifest, scored)
                runs.write_manifest(directory, manifest, filesystem=filesystem)
        if keep and not held and not rescore:  # a rescore fits nothing, a model included
            _, _, model, normalisation = rebuild()
            with runs.amend_round(directory, filesystem=filesystem, command="amend kept model") as manifest:
                models_dir = paths.join(directory, runs.MODEL_DIRNAME)
                manifest = {**manifest, "model_format": artifacts.save_model(
                    models_dir, model, key=key, normalisation=normalisation, filesystem=filesystem),
                    MODEL_FITTED_AGAIN: True}
                runs.write_manifest(directory, manifest, filesystem=filesystem)
        return manifest
    if rescore:
        raise FitRequired(f"round {run_id} holds no predictions of the evaluate part, and a rescore never fits")
    keys, proba, model, normalisation = rebuild()
    kept = model if (keep or held) else None
    return _score_evaluate_into(root, run_id, keys, proba, outputs=outputs, class_names=class_names,
                                positive_class=positive_class, scored=scored, filesystem=filesystem, model=kept,
                                key=key, normalisation=normalisation)


# --- fitting ------------------------------------------------------------------------------


def _predictions_frame(run_id: str, keys: pd.DataFrame, proba: np.ndarray, outputs: list[str],
                       class_names: t.Sequence[str], positive_class: str | None) -> pd.DataFrame:
    if not class_names and outputs and outputs[0] == schema.ASSIGNMENT_OUTPUT:
        # A clustering fit (no class: its outputs are named from its clusters): one column per output, in order.
        values = np.asarray(proba, dtype="float64").reshape(len(keys), -1)
        columns = {name: values[:, i] for i, name in enumerate(outputs)}
    elif not class_names:  # a value task: the regressor's one column (TableModel.predict)
        columns = {schema.REGRESSION_OUTPUT: np.asarray(proba, dtype="float64").reshape(len(keys), -1)[:, 0]}
    elif len(class_names) == 2:
        columns = {positive_class: proba[:, 1]}
    else:
        columns = {name: proba[:, i] for i, name in enumerate(class_names)}
    frames = []
    for name in outputs:
        frames.append(pd.DataFrame({
            "run_id": run_id,
            "participant_id": keys[_PID].astype(str).to_numpy(),
            "window_start": keys["window_start"].to_numpy(),
            "window_end": keys["window_end"].to_numpy(),
            "output": name,
            "value": columns[name],
        }))
    table = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=schema.PREDICTION_COLUMNS)
    return table.astype(schema.PREDICTION_DTYPES)[schema.PREDICTION_COLUMNS]


def _in_units_order(*frames: pd.DataFrame) -> pd.DataFrame:
    """Slices of one units table put back into that table's order: **the order rows reach a model**.

    The rule: rows reach a model in the
    units table's order, whatever parts they come from, so a refit on the fit
    and select parts is the fit of those people a single round would make,
    bit for bit (a boosting model sums gradients in row order; above 200,000
    rows its bins are drawn by index). The slices are ``units.loc[mask]``
    frames of one table whose index is each row's position in it -- the fit
    verb's precondition on its units arguments -- and this is their union sorted
    by that index, never a concatenation of parts.

    Raises
    ------
    ValueError
        A row in two slices (the parts of a round are disjoint sets of people).
    """
    together = pd.concat([f for f in frames if f is not None])
    if together.index.has_duplicates:
        raise ValueError("a unit sits in two of the round's parts")
    return together.sort_index(kind="stable")


def _inner_rounds(inner: t.Sequence[t.Mapping[str, t.Any]] | None, units_fit: pd.DataFrame,
                  units_tune: pd.DataFrame | None) -> tuple[pd.DataFrame, list[tuple[np.ndarray, np.ndarray]]]:
    """The rows a job's trials read, and each inner round as (fit, select) positions into them.

    A job with a select part (``single_split``, ``inner: "holdout"``): one
    inner round, the fit parts against the select part. ``inner: "cv"``
    (``inner``, ``[{"fit": [...], "tune": j}, ...]``): each inner round's parts
    within ``units_fit``, whose select parts together cover every fit unit
    exactly once. Either way the rows are in the units table's order
    (:func:`_in_units_order`) and a select part shares no person with the parts
    fitted on (a part is a set of people); a check holds it.
    """
    if inner:
        rows = units_fit.reset_index(drop=True)
        folds = rows["outer_fold"].to_numpy()
        out = [(np.flatnonzero(np.isin(folds, r["fit"])), np.flatnonzero(folds == r["tune"])) for r in inner]
        covered = np.sort(np.concatenate([tune for _, tune in out]))
        if not np.array_equal(covered, np.arange(len(rows))):
            raise ValueError("the inner rounds' select parts must cover the job's fit units exactly once")
    else:
        if units_tune is None:
            raise ValueError("a job chooses on a select part or on inner rounds, and this one has neither")
        # The fit and select rows interleaved back into the units table's order (their index), so the
        # refit below reads them as a direct fit of the same people would.
        rows = _in_units_order(units_fit, units_tune)
        fitted = rows.index.isin(units_fit.index)
        out = [(np.flatnonzero(fitted), np.flatnonzero(~fitted))]
        rows = rows.reset_index(drop=True)
    ids = rows[_PID].astype(str).to_numpy()
    for fit_pos, tune_pos in out:
        if not len(fit_pos) or not len(tune_pos):
            raise ValueError("an inner round has no unit to fit on or none to choose on")
        if set(ids[fit_pos]) & set(ids[tune_pos]):
            raise ValueError("an inner round's select part shares a person with the parts it is fitted on")
    return rows, out


def _trial_scalars(entries: t.Sequence[dict], *, metric: str) -> dict[str, float]:
    """What a trial measured on its selection data: the target and every tracked metric, each the mean over
    the trial's inner rounds (one round outside ``inner: "cv"``), keyed by the experiment's own names."""
    scalars = {metric: float(np.mean([float(e["target"]["value"]) for e in entries]))}
    for name in entries[0]["metrics"]:
        values = [e["metrics"].get(name) for e in entries]
        if name != metric and all(v is not None for v in values):
            scalars[name] = float(np.mean(values))
    return scalars


def _failed_entries(entries: t.Sequence[dict]) -> str | None:
    """The reasons a trial's rounds could not be scored on their selection data, or ``None`` when every one was."""
    failed = [e for e in entries if e["status"] != "ok"]
    if not failed:
        return None
    return "; ".join(dict.fromkeys(str(e["reason"]) for e in failed))


def _search_record_for(root, base: runs.RunSpec, *, search, scoring: "_Scoring", roles: dict, outer, filesystem,
                       overwrite: bool):
    """Where a job's search is recorded (``runs.search_id``): one record per search and outer round."""
    from riseup.models import search as search_mod

    search_id = runs.search_id(base, search=search, scoring=scoring.config(), roles=roles)
    record = search_mod.SearchRecord(runs.search_path(root, search_id),
                                     outer_round=runs.FINAL if outer == runs.FINAL else int(outer),
                                     filesystem=filesystem, fresh=overwrite)
    return search_id, record


def _manifest_facts(root, round_ids: t.Sequence[str], filesystem) -> tuple[list, list]:
    """Each round's chosen iteration count and seconds, from its manifest (a trial fitted by an earlier run)."""
    counts, seconds = [], []
    for run_id in round_ids:
        manifest = runs.read_manifest(runs.run_dir(root, run_id), filesystem=filesystem) or {}
        counts.append(manifest.get("chosen_iteration"))
        seconds.append(manifest.get("seconds"))
    return counts, seconds


def _trial_rows(result, fitted: t.Mapping[str, dict], *, root, filesystem, inner: bool) -> list[dict]:
    """The job's trials table rows from a search's result: one per (trial, inner round), each with the round that
    fitted it (``runs.TRIALS_COLUMNS``)."""
    rows = []
    for visit in result.trials:
        candidate = result.candidates[visit["trial"]]
        params = json.dumps(candidate, sort_keys=True)
        trial = fitted.get(visit["setting"])
        round_ids = list(trial["rounds"]) if trial is not None else list(visit.get("rounds") or [])
        if trial is not None and len(trial["seconds"]) == len(round_ids):
            counts, seconds = trial["iterations"], trial["seconds"]
        else:  # fitted by an earlier run, or a round the trial failed in: its manifest says
            counts, seconds = _manifest_facts(root, round_ids, filesystem)
        scores = visit["inner_scores"] if inner and visit["inner_scores"] is not None else [visit["score"]] * len(
            round_ids)
        for i, run_id in enumerate(round_ids):
            score = scores[i] if i < len(scores) else None
            rows.append({"trial": int(visit["trial"]), "inner_round": i, "params": params,
                         "score": float("nan") if score is None else float(score),
                         "chosen_iteration": counts[i] if i < len(counts) else None,
                         "seconds": seconds[i] if i < len(seconds) else None, "round": run_id})
    return rows


def _keeper_for(root, keep, scoring: "_Scoring", *, scope, first_round: str, filesystem, overwrite: bool):
    """A job's live ``top_k``/``all`` keeping of its select-round weights (``kept.SelectKeeper``), or ``None``."""
    from riseup.models import kept as kept_mod

    if keep is None or not keep.keeps_select or not scoring.active:
        return None
    return kept_mod.SelectKeeper(root, keep, greater_is_better=scoring.greater_is_better(), scope=scope,
                                 first_round=first_round, filesystem=filesystem, fresh=overwrite)


def _settings_of(trials: t.Sequence[t.Mapping[str, t.Any]], candidates: t.Mapping[str, dict],
                 records: t.Sequence[t.Mapping[str, t.Any]]) -> dict[str, dict[str, t.Any]]:
    """Each setting a job tried, by its hash: the candidate, its status and target, its rounds and their counts.

    What ``nested_cv``'s final round chooses among under ``inner: "holdout"``:
    ``trials`` are the job's visits (``setting``, ``trial``, ``status``,
    ``score``), ``candidates`` each setting's candidate, ``records`` the
    trials table rows (``trial``, ``chosen_iteration``, ``round``).
    """
    by_trial: dict[int, list[t.Mapping[str, t.Any]]] = {}
    for row in records:
        by_trial.setdefault(int(row["trial"]), []).append(row)
    out: dict[str, dict[str, t.Any]] = {}
    for visit in trials:
        rows = by_trial.get(int(visit["trial"]), [])
        out[str(visit["setting"])] = {
            "candidate": dict(candidates[str(visit["setting"])]), "trial": int(visit["trial"]),
            "status": visit["status"], "score": visit["score"],
            "iterations": [r.get("chosen_iteration") for r in rows], "rounds": [r.get("round") for r in rows]}
    return out


def _only_setting(search, *, inner_rounds: int, trial: dict | None, read_back: t.Callable[[], dict]) -> dict | None:
    """The one setting of a rung with nothing to choose whose search scored no trial, when it was fitted.

    A rung with nothing to choose runs a search of one trial under ``inner: "cv"``; that trial fails when
    its rounds cannot be scored (the floor reports no label-free criterion), and its setting is still the rung's,
    fitted and refitted as under ``inner: "holdout"``, where such a rung runs no search: it only does not compete
    (scikit-learn refits a search's one candidate whatever its score). ``None`` -- the rung has no model in the
    round -- for a rung that searched (none of its settings may be chosen unscored) or whose one setting could not
    be fitted (fewer rounds scored than ``inner_rounds``). ``trial`` is the setting's trial fitted by this process,
    ``read_back`` reads it from the run tree (a search replayed from its record fits nothing).
    """
    from riseup.models import search as search_mod

    if search is not None:
        return None
    if trial is None:
        try:
            trial = read_back()
        except search_mod.TrialFailed:
            return None
    return trial if len(trial["entries"]) == inner_rounds else None


def _fit_table_job(key: str, params: dict, base: runs.RunSpec, *, search, inner, refit: bool, outer, parts, inputs,
                   units_fit: pd.DataFrame, units_tune: pd.DataFrame | None, units_predict: pd.DataFrame,
                   class_names, positive_class, scoring: "_Scoring", deadline: float | None, rounds_kw,
                   keep=None, final: bool = False, trial_spec: runs.RunSpec | None = None,
                   trial_role: str | None = None) -> FitOutcome:
    """A table rung's job: its trials as rounds, each scored on its selection data, the choice through the search
    service, the refit (or ``nested_cv``'s final) round, and its search record (module docstring).

    ``keep`` (``kept.KeepPlan``) says what the job keeps: its deployable model
    (the refit or final round's, or the chosen select round's without a
    refit) and its select rounds' weights under ``top_k`` or ``all``
    (``kept.SelectKeeper``, live). ``final`` makes the refit ``nested_cv``'s
    final round (role ``final``): fitted on every row, predicting nothing, its
    selection predictions the chosen setting's pooled out-of-fold ones.
    ``trial_spec`` is the base the trial rounds are hashed from (the outer
    rounds' own, so a final search shares their fits), ``trial_role`` their
    role (``select`` for the outer rounds' select rounds that ``bayes``'s final
    search fits again).
    """
    from riseup.models import search as search_mod
    from riseup.models.tabular import models as table_models

    root = rounds_kw["root"]
    filesystem = rounds_kw.get("filesystem")
    trial_base = base if trial_spec is None else trial_spec
    n_classes = len(class_names)
    outputs = output_names(class_names, positive_class)
    rows, inner_positions = _inner_rounds(inner, units_fit, units_tune)
    X_all = inputs.take(rows)
    # The fit's y, by the task's target kind; None for a model that reads no labels.
    y_all = fit_targets(rows, class_names, positive_class, reads_labels=registry.MODELS.get(key).spec.needs_labels)
    tune_y = (lambda positions: None) if y_all is None else (lambda positions: y_all[positions])
    ids_all = rows[_PID].astype(str).to_numpy()
    role = trial_role or ("inner" if inner else "select")
    inner_labels = ([{"fit": list(r["fit"]), "select": [r["tune"]]} for r in inner] if inner
                    else [{"fit": list(parts["fit"]), "select": list(parts["select"])}])
    if search is not None and not scoring.active:
        raise ValueError("a search ranks its trials by the experiment's selection metric, and this experiment names "
                         "none")
    prepared = []
    for i, (fit_pos, tune_pos) in enumerate(inner_positions):
        prepared.append({"fit": fit_pos, "tune": tune_pos, "labels": inner_labels[i],
                         "w_fit": person_weights(rows[_PID].iloc[fit_pos], base.weighting),
                         "w_tune": person_weights(rows[_PID].iloc[tune_pos], base.weighting),
                         "people": {"fit": int(len(set(ids_all[fit_pos]))), "select": int(len(set(ids_all[tune_pos])))}})
    greater = scoring.greater_is_better() if scoring.active else True
    refits = bool(inner) or bool(refit) or final
    # A search without the lent scorer was refused above, never fitted at its base setting as if nothing had been
    # asked; inner rounds without a scorer run the one setting, scoring nothing (a library caller
    # lending no analysis).
    chooses = scoring.active and (search is not None or bool(inner))
    states: list[str] = []
    # Each trial fitted by this process, by its setting's hash: its rounds and what they left (their selection
    # predictions, their iteration counts). No trial's model is kept in memory: without a
    # refit the chosen one is fitted again, same rows, same seed.
    fitted: dict[str, dict[str, t.Any]] = {}
    keeper = None
    tentative = keep is not None and keep.keeps_select

    def setting_of(candidate: dict) -> tuple[dict, dict, str]:
        """A candidate's setting (the rung's params under it, dotted names nested), resolved, and its hash."""
        setting = search_mod.merge_setting(params, candidate)
        resolved = resolve_params(key, setting)
        return setting, resolved, _setting_hash(trial_base, resolved)

    def evaluate(candidate: dict, *, read_back: bool = False, ensure: bool = False) -> dict[str, t.Any]:
        """The trial's rounds, one per inner round, fitted or read back, each scored on its selection data.

        A round fitted now keeps its model when the job keeps select weights
        (``tentative``: the keeper cuts the pool back once the trial is
        scored); ``ensure`` writes a skipped round's missing model (it entered
        the pool, or is the deployable model without a refit)."""
        setting, resolved, setting_hash = setting_of(candidate)
        kw = {**rounds_kw, "overwrite": False} if read_back else rounds_kw
        trial: dict[str, t.Any] = {"candidate": dict(candidate), "setting": setting, "hash": setting_hash,
                                   "probas": [], "iterations": [], "rounds": [], "entries": [], "seconds": [],
                                   "states": []}
        # Registered before its rounds run: a trial that fails in its third inner round keeps
        # the two rounds that completed, and the one that failed, in its visit and in the trials table.
        fitted[setting_hash] = trial
        for i, r in enumerate(prepared):
            fit_pos, tune_pos = r["fit"], r["tune"]
            spec = round_spec(trial_base, role=role, fit_ids=ids_all[fit_pos], select_ids=ids_all[tune_pos],
                              params=resolved)
            tune_keys = rows.iloc[tune_pos][_KEY].reset_index(drop=True)
            trial["rounds"].append(runs.find_round(root, spec, outer=outer, filesystem=filesystem))

            def fitter(context, fit_pos=fit_pos, tune_pos=tune_pos, r=r, setting=setting):
                model = registry.MODELS.build(key, **setting)
                if trial_base.weighting != "none" and not model.accepts_weights:
                    raise ValueError(
                        f"model {key!r} takes no sample weights, so it cannot be fitted with weighting "
                        f"{trial_base.weighting!r}; use weighting 'none' for it, or another model")
                X_tune = X_all.iloc[tune_pos]
                on = model.uses_tuning_fold
                model.fit(X_all.iloc[fit_pos], tune_y(fit_pos), r["w_fit"], X_tune=X_tune if on else None,
                          y_tune=tune_y(tune_pos) if on else None, w_tune=r["w_tune"] if on else None,
                          n_classes=n_classes, seed=trial_base.seed, context=context,
                          people=r["people"] if on else {"fit": r["people"]["fit"]}, groups=ids_all[fit_pos])
                proba = np.asarray(model.predict(X_tune, keys=tune_keys), dtype="float64")
                _check_finite(proba, key, what="its selection data")
                n_iter = model.iterations_chosen()
                return _RoundResult(output_kind=model.output_kind, select=(tune_keys, proba), chosen=model.chosen(),
                                    chosen_iteration=n_iter, stop_reason=None if n_iter is None else "validation_loss",
                                    model=model)

            outcome = fit_round(spec=spec, outer=outer, inner=i if inner else None, fitter=fitter,
                                parts={"fit": r["labels"]["fit"], "select": r["labels"]["select"], "scored": []},
                                outputs=outputs, class_names=class_names, positive_class=positive_class,
                                n_fit_units=int(len(fit_pos)), n_fit_participants=int(len(set(ids_all[fit_pos]))),
                                n_select_units=int(len(tune_pos)), keep=tentative, ensure=ensure, **kw)
            trial["states"].append(outcome.state)
            states.append(outcome.state)
            if outcome.run_id != trial["rounds"][-1]:  # pragma: no cover -- find_round names the round fit_round fits
                trial["rounds"][-1] = outcome.run_id
            proba = _proba_from_predictions(runs.read_select_predictions(root, outcome.run_id, filesystem=filesystem),
                                            tune_keys, class_names, positive_class)
            # The round's scores on its selection data (metrics.json): what a search ranks its trials by.
            trial["entries"].append(scoring.round_entry(root, outcome.run_id, index=rows.iloc[tune_pos], proba=proba,
                                                        fit_units=rows.iloc[fit_pos], part=r["labels"]["select"][0],
                                                        output_kind=outcome.manifest["output_kind"]))
            trial["probas"].append(proba)
            trial["seconds"].append(outcome.manifest.get("seconds"))
            trial["iterations"].append(outcome.manifest.get("chosen_iteration"))
        return trial

    def offered(trial: dict[str, t.Any]) -> None:
        """Hand a scored trial to the keeper (``top_k``/``all``): its weights kept or released, the pool cut back."""
        if keeper is None:
            return
        failed = _failed_entries(trial["entries"]) is not None or any(e is None for e in trial["entries"])
        score = None if failed else float(np.mean([float(e["target"]["value"]) for e in trial["entries"]]))
        candidate = trial["candidate"]
        keeper.offer(trial["hash"], score, list(trial["rounds"]),
                     ensure=lambda: evaluate(candidate, read_back=True, ensure=True))

    search_record = None
    if chooses:
        # The search service: the objective fits a candidate's rounds and returns what they measured; a round
        # whose target could not be scored fails the trial, and the service records every trial.
        def objective(candidate: dict, context) -> dict[str, float]:
            trial = evaluate(candidate)
            offered(trial)
            reason = _failed_entries(trial["entries"])
            if reason is not None:
                raise search_mod.TrialFailed(NOT_SCORED_ON_SELECTION.format(reason=reason))
            return _trial_scalars(trial["entries"], metric=scoring.metric)

        def visit_extra(index: int, candidate: dict) -> dict[str, t.Any]:
            trial = fitted.get(setting_of(candidate)[2])
            if trial is None or not trial["rounds"]:
                return {}
            # The rounds the trial reached (a failed one included) and, under inner cv, the target of each one it
            # scored, None for a round it did not.
            extra: dict[str, t.Any] = {"rounds": list(trial["rounds"])}
            if inner:
                scores = [e["target"]["value"] for e in trial["entries"]]
                extra["inner_scores"] = scores + [None] * (len(trial["rounds"]) - len(scores))
            return extra

        roles = {"rounds": [{"fit": runs.people_fingerprint(ids_all[r["fit"]]),
                             "select": runs.people_fingerprint(ids_all[r["tune"]])} for r in prepared]}
        search_record, record = _search_record_for(root, base, search=search, scoring=scoring, roles=roles, outer=outer,
                                                   filesystem=filesystem, overwrite=bool(rounds_kw.get("overwrite")))
        if tentative:
            first = round_spec(trial_base, role=role, fit_ids=ids_all[prepared[0]["fit"]],
                               select_ids=ids_all[prepared[0]["tune"]])
            keeper = _keeper_for(root, keep, scoring, scope={"search": search_record}, first_round=runs.round_id(first),
                                 filesystem=filesystem, overwrite=bool(rounds_kw.get("overwrite")))
        try:
            result = search_mod.run_search(
                search, objective, target=search_mod.Target(scoring.metric, greater, "metric"), seed=base.seed,
                record=record, deadline=deadline, setting_id=lambda candidate: setting_of(candidate)[2],
                visit_extra=visit_extra)
        except search_mod.SearchFailed as failed:  # no trial succeeded: see below
            result = failed.result
        if result.stopped_by == "paused":
            raise search_mod.SearchPaused(record.path, len(result.trials))
        candidates = {setting_of(c)[2]: c for c in result.candidates}
        if keeper is not None:
            # A search replayed from its record offered none of its trials: they are ranked here, once.
            keeper.settle(result.trials, lambda h: (lambda: evaluate(candidates[h], read_back=True, ensure=True)))
        records = _trial_rows(result, fitted, root=root, filesystem=filesystem, inner=bool(inner))
        settings = _settings_of(result.trials, candidates, records)
        if result.chosen is None:
            # A rung with nothing to choose (inner cv's grid of one) whose one setting was fitted keeps it,
            # unscored; a rung whose every setting failed has no model in this round.
            best = _only_setting(search, inner_rounds=len(prepared), trial=fitted.get(setting_of({})[2]),
                                 read_back=lambda: evaluate({}, read_back=True))
            if best is None:
                raise _unchosen(key, search, result, search_id=search_record, records=records)
            best_trial, tied = 0, (0,)
        else:
            best_trial, tied = result.chosen_trial, result.tied
            best = fitted.get(setting_of(result.chosen)[2]) or evaluate(result.chosen, read_back=True)
    else:
        # One trial of the rung's own setting, no record (a learner with nothing to choose under single_split or
        # inner holdout; a library caller scoring nothing). A fit that fails gives the rung no model in this round.
        try:
            best = evaluate({})
        except search_mod.TrialFailed as failed:
            trial = fitted.get(setting_of({})[2]) or {"rounds": []}
            raise _not_fitted(key, failed.reason, trial["rounds"]) from failed
        if tentative:
            keeper = _keeper_for(root, keep, scoring, scope={"rounds": list(best["rounds"])},
                                 first_round=best["rounds"][0], filesystem=filesystem,
                                 overwrite=bool(rounds_kw.get("overwrite")))
            offered(best)
        best_trial, tied = 0, (0,)
        records = [{"trial": 0, "inner_round": i, "params": "{}",
                    "score": float("nan") if e is None or e["status"] != "ok" else float(e["target"]["value"]),
                    "chosen_iteration": best["iterations"][i], "seconds": best["seconds"][i], "round": best["rounds"][i]}
                   for i, e in enumerate(best["entries"])]
        ok = all(e is not None and e["status"] == "ok" for e in best["entries"])
        settings = {best["hash"]: {
            "candidate": {}, "trial": 0, "status": "ok" if ok else "failed",
            "score": float(np.mean([float(e["target"]["value"]) for e in best["entries"]])) if ok else None,
            "iterations": list(best["iterations"]), "rounds": list(best["rounds"])}}
    setting = best["setting"]
    counts = [n for n in best["iterations"] if n is not None]
    scores = [float(e["target"]["value"]) for e in best["entries"] if e is not None and e["status"] == "ok"]
    chosen: dict[str, t.Any] = {
        "params": best["candidate"], "trial": int(best_trial),
        "score": float(np.mean(scores)) if scores and len(scores) == len(best["entries"]) else None,
        "inner_iterations": counts or None,
    }
    if len(tied) > 1:
        # Flagged: the record and the console say which trials tied and which was drawn.
        chosen["tied_trials"] = list(tied)
    if inner:  # the inner rounds' out-of-fold predictions, pooled: every fit unit once
        order = np.concatenate([r["tune"] for r in prepared])
        pooled_keys = rows.iloc[order][_KEY].reset_index(drop=True)
        pooled_proba = np.concatenate(best["probas"])
    else:  # the select part's (under single_split, task_select's), before the refit
        pooled_keys = rows.iloc[prepared[0]["tune"]][_KEY].reset_index(drop=True)
        pooled_proba = best["probas"][0]
    select_table = _proba_frame("pending", pooled_keys, pooled_proba, outputs, class_names, positive_class)
    select_table = select_table.assign(run_id=best["rounds"][0]).astype({"run_id": "string"})
    deployable = keep is not None and keep.deployable
    # The job's own model round keeps its weights when it is the deployable model or a scoring model (no kept.json
    # for a scoring model: ``kept`` below names the deployable round only).
    keeping = keep is not None and keep.keeps_model
    kept_round = None
    if refits:
        # The refit round sits under the chosen trial's setting: its spec is the trial's
        # resolved setting, the iteration count chosen for it at the round (``refit``); the fitter alone runs
        # the model for that count (``fixed_iteration_params``). nested_cv's final round is the same fit of every
        # row (role final), predicting nothing: its selection predictions are the pooled ones above.
        n_iterations = None
        fitted_setting = setting
        if registry.MODELS.build(key, **setting).uses_tuning_fold:
            n_iterations = refit_iterations(counts)
            fitted_setting = table_models.fixed_iteration_params(key, setting, n_iterations)
            chosen["refit_iterations"] = n_iterations
        if final:
            spec = round_spec(base, role="final", fit_ids=ids_all, params=resolve_params(key, setting),
                              iterations=n_iterations)
        else:
            spec = round_spec(base, role="refit", fit_ids=ids_all, params=resolve_params(key, setting),
                              iterations=n_iterations, selection=None)
        predict_keys = units_predict[_KEY].reset_index(drop=True)
        w_all = person_weights(rows[_PID], base.weighting)

        def refitter(context):
            model = registry.MODELS.build(key, **fitted_setting)
            model.fit(X_all, y_all, w_all, n_classes=n_classes, seed=base.seed, context=context,
                      people={"fit": int(len(set(ids_all)))}, groups=ids_all)
            if final:
                return _RoundResult(output_kind=model.output_kind, select=(pooled_keys, pooled_proba),
                                    chosen=model.chosen(), chosen_iteration=n_iterations, model=model)
            proba = np.asarray(model.predict(inputs.take(units_predict), keys=predict_keys), dtype="float64")
            return _RoundResult(output_kind=model.output_kind, predict=(predict_keys, proba), chosen=model.chosen(),
                                chosen_iteration=n_iterations, model=model)

        refit_labels = sorted({*parts["fit"], *(parts["select"] if not inner else [])}, key=str)
        outcome = fit_round(spec=spec, outer=runs.FINAL if final else outer, fitter=refitter,
                            parts={"fit": refit_labels, "select": [], "scored": [] if final else list(parts["evaluate"])},
                            outputs=outputs, class_names=class_names, positive_class=positive_class,
                            n_fit_units=int(len(rows)), n_fit_participants=int(rows[_PID].nunique()),
                            n_scored_units=0 if final else int(len(units_predict)), keep=keeping,
                            ensure=keeping, **rounds_kw)
        states.append(outcome.state)
        chosen["n_refit_units"] = int(len(rows))
        chosen["n_refit_participants"] = int(rows[_PID].nunique())
        chosen.update(outcome.manifest.get("chosen") or {})
        scoring_round, refit_id = outcome, outcome.run_id
        kept_round = outcome.run_id if deployable else None
    else:
        # The chosen select round's model predicts the evaluate part: fitted again, same rows, same seed,
        # when the round holds no such predictions; written under the round's marker, with its model
        # when the round is the job's deployable one.
        run_id = best["rounds"][0]
        directory = runs.run_dir(root, run_id)

        def rebuild():
            r = prepared[0]
            model = registry.MODELS.build(key, **setting)
            on = model.uses_tuning_fold
            model.fit(X_all.iloc[r["fit"]], tune_y(r["fit"]), r["w_fit"], X_tune=X_all.iloc[r["tune"]] if on else None,
                      y_tune=tune_y(r["tune"]) if on else None, w_tune=r["w_tune"] if on else None,
                      n_classes=n_classes, seed=trial_base.seed, groups=ids_all[r["fit"]])
            keys = units_predict[_KEY].reset_index(drop=True)
            return keys, np.asarray(model.predict(inputs.take(units_predict), keys=keys), dtype="float64"), model, None

        before = paths.exists(paths.join(directory, runs.PREDICTIONS_NAME), filesystem)
        manifest = _scored_evaluate(root, run_id, scored=parts["evaluate"], overwrite=bool(rounds_kw.get("overwrite")),
                                    rescore=bool(rounds_kw.get("rescore")), filesystem=filesystem, rebuild=rebuild,
                                    outputs=outputs, class_names=class_names, positive_class=positive_class,
                                    keep=keeping, key=key)
        if not before or rounds_kw.get("overwrite"):
            states.append("fitted")
        chosen.update(manifest.get("chosen") or {})
        scoring_round = RoundOutcome(run_id=run_id, state="skipped", run_dir=str(directory), manifest=manifest)
        refit_id = None
        kept_round = run_id if deployable else None
    rounds_out = {"select": list(best["rounds"]), "refit": None if final else refit_id}
    if final:
        rounds_out["final"] = refit_id
    return FitOutcome(
        run_id=scoring_round.run_id, state="fitted" if "fitted" in states else "skipped",
        run_dir=scoring_round.run_dir, manifest=scoring_round.manifest, rounds=rounds_out,
        trials=runs.trials_frame(records), chosen=chosen, select_predictions=select_table, search=search_record,
        settings=settings, kept=kept_round)


# --- a clustering rung's job -------------------------------------------------------------------------------------------


def _cluster_level(spec: runs.RunSpec) -> tuple[str, str]:
    """A clustering round's task level and pooling: ``spec.task``'s level, and ``spec.level``'s ``key:<pool>``."""
    task_level = ((spec.task or {}).get("spec") or {}).get("level")
    kind, _, pool = (spec.level or "").partition(":")
    if kind != "key" or not pool or not task_level:
        raise ValueError(f"a clustering round's input level is 'key:<pool>' and its task names a level; got "
                         f"{spec.level!r} at task level {task_level!r}")
    return str(task_level), pool


def _key_frame(pooled: t.Any, rows: pd.DataFrame) -> pd.DataFrame:
    """Each pooled key with what its scored rows carry: its scoring key, ``session_id`` and ``occasion_id`` (null
    where the level pools past them), its span, ``n_units``, and the target columns its units carry (one class per
    key, the units' rule; ``label_state`` the first in sorted order, as a reduced scored row takes it)."""
    keys = pooled.keys.copy()
    for column in (pre_schema.SESSION_COLUMN, pre_schema.OCCASION_COLUMN):
        if column not in keys.columns:
            keys[column] = pd.array([pd.NA] * len(keys), dtype="string")
    held = [c for c in ("label_state", "target") if c in rows.columns]
    if held:
        frame = rows[held].reset_index(drop=True).assign(_key=pooled.key_of_unit)
        frame = frame.sort_values(["_key", *held], kind="stable")
        firsts = frame.groupby("_key", sort=True)[held].first()
        for column in held:
            keys[column] = firsts[column].reindex(range(len(keys))).astype("string").to_numpy()
    return keys


def _cluster_selection_rows(keys: pd.DataFrame, values: np.ndarray, outputs: t.Sequence[str],
                            target_kind: str) -> pd.DataFrame:
    """A part's clustering predictions as one rung's unmatched scored rows at the key level, what the lent scorer reads.

    One row per key and output, keyed by the key's span, each output of its kind
    (``models.schema.output_kind_of``: ``assignment``, or ``score`` for ``cluster_<j>``), the key's target
    columns where the task has a labelling (``target_kind`` ``classes``; ``none`` carries none).
    """
    values = np.asarray(values, dtype="float64").reshape(len(keys), -1)
    n = len(keys)
    frames = []
    targets = {c: keys[c].astype("string").to_numpy() for c in schema.TARGET_COLUMNS[target_kind]}
    for i, name in enumerate(outputs):
        frames.append(pd.DataFrame({
            "rung": "tune", "fold": pd.array([0] * n, dtype="Int64"), "analysis": "unmatched",
            "participant_id": keys[_PID].astype(str).to_numpy(),
            "session_id": keys[pre_schema.SESSION_COLUMN].astype("string").to_numpy(),
            "occasion_id": keys[pre_schema.OCCASION_COLUMN].astype("string").to_numpy(),
            "window_start": keys["window_start"].astype("datetime64[ns]").to_numpy(),
            "window_end": keys["window_end"].astype("datetime64[ns]").to_numpy(),
            "set_id": pd.array([pd.NA] * n, dtype="Int64"), "role": pd.array([pd.NA] * n, dtype="string"),
            "representative": False, **targets, "output": name,
            "output_kind": schema.output_kind_of(name, task_kind=schema.CLUSTERING, declared="assignment"),
            "value": values[:, i]}))
    columns = schema.scored_row_columns(target_kind)
    out = (pd.concat(frames, ignore_index=True) if frames
           else pd.DataFrame(columns=columns))
    return out[columns].astype(schema.scored_row_dtypes(target_kind))


def _cluster_from_predictions(table: pd.DataFrame, keys: pd.DataFrame, outputs: t.Sequence[str]) -> np.ndarray:
    """A written clustering predictions table back as ``(n_keys, n_outputs)`` in ``keys``' row order."""
    wanted = keys[_KEY].astype({_PID: str}).reset_index(drop=True)
    wanted["_order"] = np.arange(len(wanted))
    table = table.astype({_PID: str})
    out = np.empty((len(wanted), len(outputs)), dtype="float64")
    for i, name in enumerate(outputs):
        mine = table.loc[(table["output"] == name).to_numpy(dtype=bool), _KEY + ["value"]]
        joined = wanted.merge(mine, on=_KEY, how="left", validate="one_to_one").sort_values("_order")
        if joined["value"].isna().any():
            raise ValueError(f"a complete round's predictions lack {int(joined['value'].isna().sum())} key(s) of the "
                             "part it is read for")
        out[:, i] = joined["value"].to_numpy(dtype="float64")
    return out


def _cluster_outputs(key: str, setting: t.Mapping[str, t.Any]) -> list[str]:
    """The outputs a clustering setting's fit writes (``ClusterModel.outputs``: named from its clusters)."""
    return list(registry.MODELS.build(key, **setting).outputs())


def _fit_cluster_job(key: str, params: dict, base: runs.RunSpec, *, search, inner, refit: bool, outer, parts,
                     inputs, units_fit: pd.DataFrame, units_tune: pd.DataFrame | None, units_predict: pd.DataFrame,
                     scoring: "_Scoring", overall: "_Scoring | None", deadline: float | None, rounds_kw,
                     target_kind: str, keep=None, final: bool = False, trial_spec: runs.RunSpec | None = None,
                     trial_role: str | None = None) -> FitOutcome:
    """A clustering rung's job: :func:`_fit_table_job` at the key level.

    The units are pooled to one row per scoring key (``data.tabular.pool``,
    by the task's level and the rung's pooling, ``RunSpec.level``
    ``key:<pool>``) before anything is fitted, so a round's fit, selection and
    evaluate parts are sets of keys (a key's units are one person's, so one
    part's). **No target reaches a fit**: the model is handed the fit
    keys' pooled rows only; the selection keys' targets reach the lent scorer
    alone (:meth:`_Scoring.round_entry`), with the **model-reported**
    label-free criteria (``ClusterModel.report_selection``, on the selection
    keys in the fitted pipeline's standardised space) beside them. ``scoring``
    is the rung's own target (its ``selection``, else the experiment's), what
    its search ranks trials by; ``overall`` the experiment's, recorded too
    when it differs, so the overall choice ranks the rung by the experiment's
    metric on the same rounds.

    The refit (or, without one, the chosen select round's model) predicts the
    evaluate keys and **its own selection keys** (the select part; under
    ``inner: "cv"`` every fit key): the latter, its ``select_predictions``, are
    what the cluster with the largest share of the positive class is
    identified on, with the model that scores the evaluation data, never
    on ``task_evaluate``. ``nested_cv``'s final round (``final``) predicts
    nothing and identifies no cluster.
    """
    from riseup.models import search as search_mod
    from riseup.models.data import tabular as tabular_data

    root = rounds_kw["root"]
    filesystem = rounds_kw.get("filesystem")
    trial_base = base if trial_spec is None else trial_spec
    task_level, pool = _cluster_level(base)
    rows, inner_positions = _inner_rounds(inner, units_fit, units_tune)
    pooled = tabular_data.pool(inputs.take(rows), rows, level=task_level, pool=pool)
    keyframe = _key_frame(pooled, rows)
    X_all = pooled.X
    ids_all = keyframe[_PID].astype(str).to_numpy()
    role = trial_role or ("inner" if inner else "select")
    inner_labels = ([{"fit": list(r["fit"]), "select": [r["tune"]]} for r in inner] if inner
                    else [{"fit": list(parts["fit"]), "select": list(parts["select"])}])
    if search is not None and not scoring.active:
        raise ValueError("a search ranks its trials by the experiment's selection metric, and this experiment names "
                         "none")
    prepared = []
    for i, (fit_pos, tune_pos) in enumerate(inner_positions):
        fit_keys, tune_keys = pooled.positions(fit_pos), pooled.positions(tune_pos)
        if np.intersect1d(fit_keys, tune_keys).size:
            raise ValueError("a scoring key lies on both sides of a round: a key's units are one person's")
        prepared.append({"fit": fit_keys, "tune": tune_keys, "labels": inner_labels[i],
                         "people": {"fit": int(len(set(ids_all[fit_keys]))),
                                    "select": int(len(set(ids_all[tune_keys])))}})
    greater = scoring.greater_is_better() if scoring.active else True
    refits = bool(inner) or bool(refit) or final
    chooses = scoring.active and (search is not None or bool(inner))
    states: list[str] = []
    fitted: dict[str, dict[str, t.Any]] = {}
    keeper = None
    tentative = keep is not None and keep.keeps_select

    def setting_of(candidate: dict) -> tuple[dict, dict, str]:
        setting = search_mod.merge_setting(params, candidate)
        resolved = resolve_params(key, setting)
        return setting, resolved, _setting_hash(trial_base, resolved)

    def keys_at(positions: np.ndarray) -> pd.DataFrame:
        return keyframe.iloc[positions][_KEY].reset_index(drop=True)

    def entries_for(run_id: str, positions: np.ndarray, values: np.ndarray, outputs: list[str], reported, part):
        index = keyframe.iloc[positions].reset_index(drop=True)
        rows_ = _cluster_selection_rows(index, values, outputs, target_kind)
        kw = dict(index=index, proba=None, rows=rows_, fit_units=index.iloc[:0], part=part, output_kind="assignment",
                  reported=reported)
        entry = scoring.round_entry(root, run_id, **kw)
        if overall is not None and overall.active and overall.config() != scoring.config():
            overall.round_entry(root, run_id, **kw)
        return entry

    def evaluate(candidate: dict, *, read_back: bool = False, ensure: bool = False) -> dict[str, t.Any]:
        setting, resolved, setting_hash = setting_of(candidate)
        outputs = _cluster_outputs(key, setting)
        kw = {**rounds_kw, "overwrite": False} if read_back else rounds_kw
        trial: dict[str, t.Any] = {"candidate": dict(candidate), "setting": setting, "hash": setting_hash,
                                   "probas": [], "iterations": [], "rounds": [], "entries": [], "seconds": [],
                                   "states": [], "outputs": outputs}
        fitted[setting_hash] = trial
        for i, r in enumerate(prepared):
            spec = round_spec(trial_base, role=role, fit_ids=ids_all[r["fit"]], select_ids=ids_all[r["tune"]],
                              params=resolved)
            tune_keys = keys_at(r["tune"])
            trial["rounds"].append(runs.find_round(root, spec, outer=outer, filesystem=filesystem))

            def fitter(context, r=r, setting=setting, spec=spec, tune_keys=tune_keys):
                model = registry.MODELS.build(key, **setting)
                if len(r["fit"]) < model.n_clusters:
                    raise search_mod.TrialFailed(TOO_FEW_KEYS.format(n=len(r["fit"]), k=model.n_clusters))
                X_tune = X_all.iloc[r["tune"]]
                model.fit(X_all.iloc[r["fit"]], seed=trial_base.seed, keys=keys_at(r["fit"]),
                          round_key=spec.folds["fit"], context=context)
                values = np.asarray(model.predict(X_tune, keys=tune_keys), dtype="float64")
                _check_finite(values, key, what="its selection data")
                reported = model.report_selection(X_tune, keys=tune_keys)
                return _RoundResult(output_kind=model.output_kind, select=(tune_keys, values), model=model,
                                    extra={"reported": {"select": reported}})

            outcome = fit_round(spec=spec, outer=outer, inner=i if inner else None, fitter=fitter,
                                parts={"fit": r["labels"]["fit"], "select": r["labels"]["select"], "scored": []},
                                outputs=outputs, class_names=(), positive_class=None,
                                n_fit_units=int(pooled.keys["n_units"].to_numpy()[r["fit"]].sum()),
                                n_fit_participants=int(len(set(ids_all[r["fit"]]))),
                                n_select_units=int(pooled.keys["n_units"].to_numpy()[r["tune"]].sum()),
                                n_fit_keys=int(len(r["fit"])), n_select_keys=int(len(r["tune"])),
                                keep=tentative, ensure=ensure, **kw)
            trial["states"].append(outcome.state)
            states.append(outcome.state)
            values = _cluster_from_predictions(
                runs.read_select_predictions(root, outcome.run_id, filesystem=filesystem), tune_keys, outputs)
            reported = ((outcome.manifest.get("reported") or {}).get("select")) or {}
            trial["entries"].append(entries_for(outcome.run_id, r["tune"], values, outputs, reported,
                                                r["labels"]["select"][0]))
            trial["probas"].append(values)
            trial["seconds"].append(outcome.manifest.get("seconds"))
            trial["iterations"].append(None)
        return trial

    def offered(trial: dict[str, t.Any]) -> None:
        if keeper is None:
            return
        failed = _failed_entries(trial["entries"]) is not None or any(e is None for e in trial["entries"])
        score = None if failed else float(np.mean([float(e["target"]["value"]) for e in trial["entries"]]))
        candidate = trial["candidate"]
        keeper.offer(trial["hash"], score, list(trial["rounds"]),
                     ensure=lambda: evaluate(candidate, read_back=True, ensure=True))

    search_record = None
    if chooses:
        def objective(candidate: dict, context) -> dict[str, float]:
            trial = evaluate(candidate)
            offered(trial)
            reason = _failed_entries(trial["entries"])
            if reason is not None:
                raise search_mod.TrialFailed(NOT_SCORED_ON_SELECTION.format(reason=reason))
            return _trial_scalars(trial["entries"], metric=scoring.metric)

        def visit_extra(index: int, candidate: dict) -> dict[str, t.Any]:
            trial = fitted.get(setting_of(candidate)[2])
            if trial is None or not trial["rounds"]:
                return {}
            extra: dict[str, t.Any] = {"rounds": list(trial["rounds"])}
            if inner:
                scores = [e["target"]["value"] for e in trial["entries"]]
                extra["inner_scores"] = scores + [None] * (len(trial["rounds"]) - len(scores))
            return extra

        roles = {"rounds": [{"fit": runs.people_fingerprint(ids_all[r["fit"]]),
                             "select": runs.people_fingerprint(ids_all[r["tune"]])} for r in prepared]}
        search_record, record = _search_record_for(root, base, search=search, scoring=scoring, roles=roles, outer=outer,
                                                   filesystem=filesystem, overwrite=bool(rounds_kw.get("overwrite")))
        if tentative:
            first = round_spec(trial_base, role=role, fit_ids=ids_all[prepared[0]["fit"]],
                               select_ids=ids_all[prepared[0]["tune"]])
            keeper = _keeper_for(root, keep, scoring, scope={"search": search_record}, first_round=runs.round_id(first),
                                 filesystem=filesystem, overwrite=bool(rounds_kw.get("overwrite")))
        try:
            result = search_mod.run_search(
                search, objective, target=search_mod.Target(scoring.metric, greater, "metric"), seed=base.seed,
                record=record, deadline=deadline, setting_id=lambda candidate: setting_of(candidate)[2],
                visit_extra=visit_extra)
        except search_mod.SearchFailed as failed:  # no trial succeeded: see below
            result = failed.result
        if result.stopped_by == "paused":
            raise search_mod.SearchPaused(record.path, len(result.trials))
        candidates = {setting_of(c)[2]: c for c in result.candidates}
        if keeper is not None:
            keeper.settle(result.trials, lambda h: (lambda: evaluate(candidates[h], read_back=True, ensure=True)))
        records = _trial_rows(result, fitted, root=root, filesystem=filesystem, inner=bool(inner))
        settings = _settings_of(result.trials, candidates, records)
        if result.chosen is None:
            # As a table job: the floor under inner cv (one setting, fitted, reporting no criterion) keeps it.
            best = _only_setting(search, inner_rounds=len(prepared), trial=fitted.get(setting_of({})[2]),
                                 read_back=lambda: evaluate({}, read_back=True))
            if best is None:
                raise _unchosen(key, search, result, search_id=search_record, records=records)
            best_trial, tied = 0, (0,)
        else:
            best_trial, tied = result.chosen_trial, result.tied
            best = fitted.get(setting_of(result.chosen)[2]) or evaluate(result.chosen, read_back=True)
    else:
        try:
            best = evaluate({})
        except search_mod.TrialFailed as failed:
            trial = fitted.get(setting_of({})[2]) or {"rounds": []}
            raise _not_fitted(key, failed.reason, trial["rounds"]) from failed
        if tentative:
            keeper = _keeper_for(root, keep, scoring, scope={"rounds": list(best["rounds"])},
                                 first_round=best["rounds"][0], filesystem=filesystem,
                                 overwrite=bool(rounds_kw.get("overwrite")))
            offered(best)
        best_trial, tied = 0, (0,)
        records = [{"trial": 0, "inner_round": i, "params": "{}",
                    "score": float("nan") if e is None or e["status"] != "ok" else float(e["target"]["value"]),
                    "chosen_iteration": None, "seconds": best["seconds"][i], "round": best["rounds"][i]}
                   for i, e in enumerate(best["entries"])]
        ok = all(e is not None and e["status"] == "ok" for e in best["entries"])
        settings = {best["hash"]: {
            "candidate": {}, "trial": 0, "status": "ok" if ok else "failed",
            "score": float(np.mean([float(e["target"]["value"]) for e in best["entries"]])) if ok else None,
            "iterations": list(best["iterations"]), "rounds": list(best["rounds"])}}
    setting, outputs = best["setting"], best["outputs"]
    scores = [float(e["target"]["value"]) for e in best["entries"] if e is not None and e["status"] == "ok"]
    chosen: dict[str, t.Any] = {
        "params": best["candidate"], "trial": int(best_trial),
        "score": float(np.mean(scores)) if scores and len(scores) == len(best["entries"]) else None,
        "inner_iterations": None,
    }
    if len(tied) > 1:
        chosen["tied_trials"] = list(tied)
    if inner:  # the job's selection keys under inner cv: every fit key (the refit model's own)
        select_positions = np.arange(len(keyframe))
        order = np.concatenate([r["tune"] for r in prepared])
        pooled_keys, pooled_values = keys_at(order), np.concatenate(best["probas"])
    else:
        select_positions = prepared[0]["tune"]
        pooled_keys, pooled_values = keys_at(prepared[0]["tune"]), best["probas"][0]
    select_keys = keys_at(select_positions)
    # The chosen setting's selection predictions before any refit: task_select's leaderboard side.
    select_table = _proba_frame("pending", pooled_keys, pooled_values, outputs, (), None)
    select_table = select_table.assign(run_id=best["rounds"][0]).astype({"run_id": "string"})
    deployable = keep is not None and keep.deployable
    kept_round = None
    predict_pooled = (None if final else
                      tabular_data.pool(inputs.take(units_predict), units_predict, level=task_level, pool=pool))
    predict_keys = None if predict_pooled is None else predict_pooled.keys[_KEY].reset_index(drop=True)

    def scoring_values(model) -> tuple[np.ndarray, np.ndarray, dict]:
        """The scoring model's predictions of the evaluate keys and of its selection keys, and its criteria."""
        evaluate_values = np.asarray(model.predict(predict_pooled.X, keys=predict_keys), dtype="float64")
        select_values = np.asarray(model.predict(X_all.iloc[select_positions], keys=select_keys), dtype="float64")
        reported = {"evaluate": model.report_selection(predict_pooled.X, keys=predict_keys)}
        return evaluate_values, select_values, reported

    if refits:
        resolved = resolve_params(key, setting)
        if final:
            spec = round_spec(base, role="final", fit_ids=ids_all, params=resolved)
        else:
            spec = round_spec(base, role="refit", fit_ids=ids_all, params=resolved, selection=None)

        def refitter(context, spec=spec):
            model = registry.MODELS.build(key, **setting)
            model.fit(X_all, seed=base.seed, keys=keys_at(np.arange(len(keyframe))), round_key=spec.folds["fit"],
                      context=context)
            if final:
                return _RoundResult(output_kind=model.output_kind, model=model)
            evaluate_values, select_values, reported = scoring_values(model)
            return _RoundResult(output_kind=model.output_kind, predict=(predict_keys, evaluate_values),
                                select=(select_keys, select_values), model=model, extra={"reported": reported})

        refit_labels = sorted({*parts["fit"], *(parts["select"] if not inner else [])}, key=str)
        outcome = fit_round(spec=spec, outer=runs.FINAL if final else outer, fitter=refitter,
                            parts={"fit": refit_labels, "select": [], "scored": [] if final else list(parts["evaluate"])},
                            outputs=outputs, class_names=(), positive_class=None,
                            n_fit_units=int(len(rows)), n_fit_participants=int(len(set(ids_all))),
                            n_fit_keys=int(len(keyframe)),
                            n_scored_units=0 if final else int(len(units_predict)), keep=deployable,
                            ensure=deployable, **rounds_kw)
        states.append(outcome.state)
        chosen["n_refit_units"] = int(len(rows))
        chosen["n_refit_participants"] = int(len(set(ids_all)))
        scoring_round, refit_id = outcome, outcome.run_id
        kept_round = outcome.run_id if deployable else None
        mapping_table = None if final else runs.read_select_predictions(root, outcome.run_id, filesystem=filesystem)
    else:
        # The chosen select round's model scores the evaluate keys; its selection keys' predictions are the
        # select round's own.
        run_id = best["rounds"][0]
        directory = runs.run_dir(root, run_id)

        def rebuild():
            r = prepared[0]
            model = registry.MODELS.build(key, **setting)
            spec = round_spec(trial_base, role=role, fit_ids=ids_all[r["fit"]], select_ids=ids_all[r["tune"]],
                              params=resolve_params(key, setting))
            model.fit(X_all.iloc[r["fit"]], seed=trial_base.seed, keys=keys_at(r["fit"]), round_key=spec.folds["fit"])
            values = np.asarray(model.predict(predict_pooled.X, keys=predict_keys), dtype="float64")
            return predict_keys, values, model, None

        before = paths.exists(paths.join(directory, runs.PREDICTIONS_NAME), filesystem)
        manifest = _scored_evaluate(root, run_id, scored=parts["evaluate"], overwrite=bool(rounds_kw.get("overwrite")),
                                    rescore=bool(rounds_kw.get("rescore")), filesystem=filesystem, rebuild=rebuild,
                                    outputs=outputs, class_names=(), positive_class=None, keep=deployable, key=key)
        if not before or rounds_kw.get("overwrite"):
            states.append("fitted")
        scoring_round = RoundOutcome(run_id=run_id, state="skipped", run_dir=str(directory), manifest=manifest)
        refit_id = None
        kept_round = run_id if deployable else None
        mapping_table = runs.read_select_predictions(root, run_id, filesystem=filesystem)
    rounds_out = {"select": list(best["rounds"]), "refit": None if final else refit_id}
    if final:
        rounds_out["final"] = refit_id
    return FitOutcome(
        run_id=scoring_round.run_id, state="fitted" if "fitted" in states else "skipped",
        run_dir=scoring_round.run_dir, manifest=scoring_round.manifest, rounds=rounds_out,
        trials=runs.trials_frame(records), chosen=chosen, select_predictions=select_table, search=search_record,
        settings=settings, kept=kept_round, mapping_predictions=mapping_table)


def fit_describe(
    root: paths.StorePath,
    *,
    spec: runs.RunSpec,
    inputs: t.Any,
    units: pd.DataFrame,
    parts: t.Sequence,
    overwrite: bool = False,
    rescore: bool = False,
    command: str | None = None,
    filesystem=None,
    context: trial_context.ContextFactory | None = None,
    keep: t.Any = None,
) -> FitOutcome:
    """The descriptive mode's one round of a clustering rung: role ``describe``.

    Every key of ``units`` -- the split's ``pretrain_held_out`` set, or everyone with
    coverage -- is pooled (``data.tabular.pool``), fitted on and assigned by
    the same model, its rung's own setting: **nothing is chosen** (no search,
    no selection, no refit) and **nothing is held out**. The round writes the
    keys' predictions (``predictions.parquet``) and the model-reported
    label-free criteria on those same keys (its manifest's ``reported``), and
    keeps its model when ``keep.deployable``.

    Raises
    ------
    ValueError
        Fewer keys than clusters.
    """
    from riseup.models.data import tabular as tabular_data

    key = spec.model["key"]
    setting = {k: v for k, v in spec.model.items() if k != "key"}
    task_level, pool = _cluster_level(spec)
    rows = _in_units_order(units).reset_index(drop=True)
    pooled = tabular_data.pool(inputs.take(rows), rows, level=task_level, pool=pool)
    keys = pooled.keys[_KEY].reset_index(drop=True)
    ids = pooled.keys[_PID].astype(str).to_numpy()
    outputs = _cluster_outputs(key, setting)
    round_ = round_spec(spec, role="describe", fit_ids=ids, selection=None)

    def fitter(context):
        model = registry.MODELS.build(key, **setting)
        if len(keys) < model.n_clusters:
            raise ValueError(f"{len(keys)} key(s) cannot be split into {model.n_clusters} clusters")
        model.fit(pooled.X, seed=spec.seed, keys=keys, round_key=round_.folds["fit"], context=context)
        values = np.asarray(model.predict(pooled.X, keys=keys), dtype="float64")
        return _RoundResult(output_kind=model.output_kind, predict=(keys, values), model=model,
                            extra={"reported": {"descriptive": model.report_selection(pooled.X, keys=keys)}})

    deployable = keep is not None and keep.deployable
    outcome = fit_round(root, spec=round_, outer=DESCRIBE_OUTER, fitter=fitter,
                        parts={"fit": list(parts), "select": [], "scored": list(parts)}, outputs=outputs,
                        class_names=(), positive_class=None, n_fit_units=int(len(rows)),
                        n_fit_participants=int(len(set(ids))), n_fit_keys=int(len(keys)), n_scored_units=int(len(rows)),
                        overwrite=overwrite, rescore=rescore, command=command, filesystem=filesystem,
                        context_factory=context, keep=deployable, ensure=deployable)
    return FitOutcome(run_id=outcome.run_id, state=outcome.state, run_dir=outcome.run_dir, manifest=outcome.manifest,
                      rounds={"select": [], "refit": None, "describe": outcome.run_id},
                      trials=pd.DataFrame(columns=list(runs.TRIALS_COLUMNS)).astype(runs.TRIALS_DTYPES),
                      chosen={"params": {}, "trial": 0, "score": None,
                              "chosen_by": "nothing: the descriptive mode chooses nothing"},
                      select_predictions=pd.DataFrame(columns=schema.PREDICTION_COLUMNS).astype(
                          schema.PREDICTION_DTYPES),
                      search=None, settings={}, kept=outcome.run_id if deployable else None)


def _setting_hash(base: runs.RunSpec, resolved: t.Mapping[str, t.Any]) -> str:
    """The run tree's setting hash of a resolved setting under a rung's base spec: what a search record's visit
    names a trial by (the trial's rounds sit under ``setting-<this hash>``)."""
    return runs.level_hashes(dataclasses.replace(base, model={"key": base.model["key"], **resolved}))["setting"]


def _check_finite(proba: np.ndarray, key: str, *, what: str) -> None:
    """A model whose predictions are not finite diverged: a failed trial, not a bug.

    Raises
    ------
    search.TrialFailed
    """
    from riseup.models import search as search_mod

    bad = int((~np.isfinite(np.asarray(proba, dtype="float64"))).sum())
    if bad:
        raise search_mod.TrialFailed(DIVERGED.format(key=key, n=bad, what=what))


def _selection_rows(index: pd.DataFrame, proba: np.ndarray, *, class_names: t.Sequence[str],
                    positive_class: str | None, output_kind: str) -> pd.DataFrame:
    """A part's predictions as one rung's unmatched scored rows, what the lent scorer reads.

    One row per unit (or sequence) and output, with its participant, session,
    occasion (when ``index`` carries one), span and target, from ``index``
    (the part's units, in ``proba``'s row order). ``output_kind`` is the
    model's declared kind (never assumed a probability). A value task
    (no ``class_names``) carries ``target_value`` in place of the class
    (``models.schema.scored_row_columns``).
    """
    proba = np.asarray(proba, dtype="float64")
    outputs = output_names(class_names, positive_class)
    ids = index[_PID].astype(str).to_numpy()
    n = len(ids)
    kind = "classes" if class_names else "value"
    if kind == "classes":
        targets = index["target"].astype(str).to_numpy()
        target_columns = {"label_state": targets, "target": targets}
    else:
        target_columns = {"target_value": index["target_value"].to_numpy(dtype="float64")}
    sessions, occasions = (
        index[c].astype("string").to_numpy() if c in index.columns else pd.array([pd.NA] * n, dtype="string")
        for c in (pre_schema.SESSION_COLUMN, pre_schema.OCCASION_COLUMN))
    starts = index["window_start"].astype("datetime64[ns]").to_numpy()
    ends = index["window_end"].astype("datetime64[ns]").to_numpy()
    frames = []
    for name in outputs:
        column = 0 if kind == "value" else 1 if len(class_names) == 2 else list(class_names).index(name)
        frames.append(pd.DataFrame({
            "rung": "tune", "fold": pd.array([0] * n, dtype="Int64"), "analysis": "unmatched",
            "participant_id": ids, "session_id": sessions, "occasion_id": occasions,
            "window_start": starts, "window_end": ends,
            "set_id": pd.array([pd.NA] * n, dtype="Int64"),
            "role": pd.array([pd.NA] * n, dtype="string"), "representative": False,
            **target_columns, "output": name, "output_kind": output_kind,
            "value": proba.reshape(n, -1)[:, column]}))
    return (pd.concat(frames, ignore_index=True)[schema.scored_row_columns(kind)]
            .astype(schema.scored_row_dtypes(kind)))


def _selection(selection, selection_scorer, tune_index, *, class_names, positive_class, output_kind=None,
               threshold=None):
    """A chooser on selection data: ``None`` (no metric, or early stopping on the loss), or a ``(fn, direction)``
    pair scoring a part by the experiment's selection metric through the lent scorer
    (``riseup.analysis.selection.score``).

    ``fn(y_true, proba)`` builds the part's scored rows (:func:`_selection_rows`)
    and hands them to ``selection_scorer([metric])``'s function, which the
    lender bound to the selection level, the task's level and kind, the
    positive class and the unit aggregation
    (``experiments.pipeline._selection_scorer``), never through ``RunSpec``,
    whose fields are hashed. What an array model stops early on. ``threshold``
    is the round's (:meth:`_Scoring.threshold_for`), the one its selection
    scores are recorded at: a selection metric reads scores, so only a unit
    aggregation deciding at it (``majority_vote``) reads it.

    A selection holding ``"by": "validation_loss"`` -- a rung whose
    ``early_stopping_on`` is ``"loss"`` (``models.experiment._round_selection``)
    -- gives no chooser, whatever else it
    holds: the network stops early on its weighted validation loss. A
    ``nested_cv`` final round's selection holds the metric and level too, for
    ranking the outer rounds' trials, and they choose no epoch.

    **A score undefined on the part fails the trial** (``search.TrialFailed``,
    :data:`NOT_SCORED_ON_SELECTION`), as a round's scoring reads it
    (``_Scoring._values``): ``models.schema.UndefinedOnData`` (a part of one
    class only, or predictions that are not finite) or a ``ValueError`` from the
    metric. A model that cannot be scored on its selection data is not chosen:
    the round chooses among the others and records the reason. Any other
    ``SchemaError`` (a metric refused on this output kind) is a configuration,
    and stops the run.
    """
    if selection is None or selection.get("by") == "validation_loss" or not selection.get("metric"):
        return None
    if selection_scorer is None:
        raise NotImplementedError(
            f"choosing on the selection data by {selection['metric']!r} needs a selection scorer "
            "(riseup.analysis.selection), and none was given; drop 'selection' to stop early on the validation loss")
    metric = selection["metric"]
    if output_kind is None:
        raise ValueError("a chooser scores the model's predictions as what it declares them to be: pass its "
                         "output_kind (ModelSpec.output_kind)")
    fn, directions = selection_scorer([metric])

    def score(y_true, proba):
        from riseup.models import search as search_mod

        rows = _selection_rows(tune_index, proba, class_names=class_names, positive_class=positive_class,
                               output_kind=output_kind)
        def not_scored(error: Exception) -> Exception:
            return search_mod.TrialFailed(NOT_SCORED_ON_SELECTION.format(reason=str(error) or type(error).__name__))

        try:
            return float(fn(rows, threshold=threshold)[metric])
        except schema.UndefinedOnData as error:
            raise not_scored(error) from error
        except schema.SchemaError:
            raise  # a refusal (of the metric on this output kind, of the rows): a configuration, never the data
        except ValueError as error:  # the metric's function finding the value undefined (_Scoring._values)
            raise not_scored(error) from error

    score.__name__ = f"{metric}@{selection.get('level')}"
    return (score, directions[metric])


@dataclasses.dataclass(frozen=True)
class _Scoring:
    """How a job scores its rounds' selection data (module docstring, *What each round records*).

    ``scorer`` is the lent ``selection_scorer(names) -> (fn, directions)``;
    ``target`` the experiment's ``selection`` (``{"metric", "level"}``);
    ``tracked`` its ``metrics.report``; ``threshold_policy`` its declared
    policy; ``round_threshold`` the lent ``(fit_units, tune_rows) ->
    threshold``. Inactive (nothing scored, no ``metrics.json``) without a
    scorer or a target: a library caller that lends no ``analysis``.
    ``aggregation`` is the experiment's unit aggregation, which the scoring
    configuration holds under a vote only (``runs.metrics_scoring``).
    """

    scorer: t.Callable | None
    target: dict | None
    tracked: tuple[str, ...]
    threshold_policy: dict | None
    round_threshold: t.Callable | None
    class_names: tuple[str, ...]
    positive_class: str | None
    task_level: str | None
    filesystem: t.Any = None
    task_kind: str | None = None
    aggregation: str | None = None

    @property
    def active(self) -> bool:
        return self.scorer is not None and bool(self.target) and bool(self.target.get("metric"))

    @property
    def metric(self) -> str:
        return str(self.target["metric"])

    def names(self) -> list[str]:
        """The target first, then every tracked metric, each once."""
        return list(dict.fromkeys([self.metric, *self.tracked]))

    def config(self) -> dict[str, t.Any]:
        """The scoring configuration (``runs.metrics_scoring``): the key of a round's ``metrics.json`` entry."""
        return runs.metrics_scoring(target=self.metric, level=str(self.target.get("level")), tracked=self.tracked,
                                    threshold=self.threshold_policy, aggregation=self.aggregation)

    def greater_is_better(self) -> bool:
        return self.scorer([self.metric])[1][self.metric] == "max"

    def threshold_for(self, fit_units: pd.DataFrame) -> float | None:
        """The threshold a round's threshold metrics are computed at: ``fixed``'s value, ``train_prevalence``
        over the round's fit units, none under ``tuned`` or without a policy."""
        policy = (self.threshold_policy or {}).get("policy")
        if policy == "fixed":
            return float(self.threshold_policy["value"])
        if policy == "train_prevalence":
            if self.round_threshold is None:
                raise ValueError("the train_prevalence threshold policy needs a round_threshold function "
                                 "(riseup.experiments lends one)")
            return float(self.round_threshold(fit_units, None))
        return None

    def recorded_threshold(self, value: float | None) -> dict | None:
        """``metrics.json``'s ``threshold``: the policy and the value the round was scored at."""
        if not self.threshold_policy:
            return None
        return {"policy": str(self.threshold_policy["policy"]), "value": None if value is None else float(value)}

    def epoch_scorer(self, index: pd.DataFrame, threshold: float | None, *, output_kind: str) -> t.Callable | None:
        """``(y_true, proba) -> {name: value}`` on a part (``index``, its units in row order): what an array model
        reports per epoch on that set; ``None`` when inactive.

        A report chooses nothing, so a value undefined on the set this epoch is left out, the target's included,
        by the rule a round reads its tracked metrics by (:meth:`_values`): ``models.schema.UndefinedOnData`` on
        the whole set (one class only) leaves out every metric, a metric's ``ValueError`` (no finite prediction, a
        calibration slope of a constant prediction) that metric alone; any other ``SchemaError`` is a refusal and
        is raised. The chooser on the selection data (:func:`_selection`) and the round's scoring decide what the
        fit is."""
        if not self.active:
            return None

        def score(y_true, proba):
            rows = _selection_rows(index, proba, class_names=self.class_names, positive_class=self.positive_class,
                                   output_kind=output_kind)
            try:
                return self._values(rows, threshold, {}, target_fails=False)
            except schema.UndefinedOnData:
                return {}

        return score

    def counts(self, index: pd.DataFrame) -> dict[str, t.Any]:
        """``metrics.json``'s ``n``: the task's scoring keys among the part's units, and per class (a value
        task has no class: ``per_class`` is empty; nor has a clustering task with no labelling)."""
        key = schema.scoring_key(self.task_level) if self.task_level else [_PID]
        present = [c for c in key if c in index.columns]
        if not self.class_names or "target" not in index.columns:
            return {"scoring_keys": int(len(index[present].drop_duplicates())), "per_class": {}}
        keys = index[present + ["target"]].astype({"target": str}).drop_duplicates(present)
        per_class = keys["target"].value_counts()
        return {"scoring_keys": int(len(keys)), "per_class": {str(k): int(v) for k, v in per_class.items()}}

    def round_entry(self, root, run_id: str, *, index: pd.DataFrame, proba: np.ndarray | None, fit_units: pd.DataFrame,
                    part: t.Any, output_kind: str, rows: pd.DataFrame | None = None,
                    reported: t.Mapping[str, t.Any] | None = None) -> dict | None:
        """The round's ``metrics.json`` entry for this scoring: read when written already, else computed from its
        selection predictions (``proba`` over ``index``) and written (``runs.write_metrics``). ``None`` inactive.

        A clustering round passes its selection data's scored ``rows`` itself
        (one per key and output, :func:`_cluster_selection_rows`) and the **model-reported** values the fitted
        model computed on them (``reported``: the label-free criteria, which need the features the lent scorer
        never sees): a name the scorer does not compute is taken from ``reported``, an undefined one (``None``)
        recorded as undefined, the target failing the round.

        **Only a value undefined on the data fails the round** (``models.schema.UndefinedOnData``: one class only,
        a target that is not finite, a model-reported criterion undefined on its keys, a ``ValueError`` from
        scoring the target, :meth:`_values`): a fact about the model on these people, which leaves the rung
        without a model in the round (:class:`NotChosen`). Any other refusal -- a metric refused on the round's
        output kind, rows that are not what the scorer reads -- is a configuration and stops the run, as does
        any other error; but a code bug raising ``ValueError`` on the target's scoring path reads as a failed
        round (:meth:`_values` says why).
        """
        if not self.active:
            return None
        directory = runs.run_dir(root, run_id)
        scoring = self.config()
        found = runs.read_metrics(directory, scoring=scoring, filesystem=self.filesystem)
        if found is not None:
            return found
        threshold = self.threshold_for(fit_units)
        payload: dict[str, t.Any] = {
            "scoring": scoring, "part": _part(part), "level": str(self.target["level"]),
            "n": self.counts(index), "threshold": self.recorded_threshold(threshold)}
        undefined: dict[str, str] = {}
        try:
            if rows is None:
                rows = _selection_rows(index, proba, class_names=self.class_names, positive_class=self.positive_class,
                                       output_kind=output_kind)
            values = self._values(rows, threshold, undefined)
            for name in self.names():
                if name not in values and reported is not None and name in reported:
                    if reported[name] is None:
                        if name == self.metric:
                            raise schema.UndefinedOnData(TARGET_UNDEFINED_ON_KEYS.format(target=name))
                        undefined[name] = "undefined on these keys"
                    else:
                        values[name] = float(reported[name])
            target = values.get(self.metric)  # a model-reported target the model did not report: not finite below
            if target is None or not math.isfinite(float(target)):
                raise schema.UndefinedOnData(TARGET_NOT_FINITE.format(target=self.metric, value=target))
        except schema.UndefinedOnData as error:  # undefined on these people (one class only, ...): recorded
            payload.update(target={"name": self.metric, "value": None}, metrics={}, status="failed",
                           reason=str(error) or type(error).__name__)
        else:
            metrics = {name: (float(values[name]) if math.isfinite(float(values[name])) else None)
                       for name in self.tracked if values.get(name) is not None}
            if reported is not None:
                # The model-reported values beside the target, the target's included.
                metrics.update({name: (None if reported[name] is None else float(reported[name]))
                                for name in self.tracked if name in reported and name not in metrics})
            metrics.update({name: None for name in undefined})
            payload.update(target={"name": self.metric, "value": float(target)}, metrics=metrics, status="ok",
                           reason=None)
            if undefined:
                # Only when some tracked metric was undefined, so every other entry keeps its shape.
                payload["undefined"] = dict(undefined)
        return runs.write_metrics(directory, payload, filesystem=self.filesystem)

    def _values(self, rows: pd.DataFrame, threshold: float | None, undefined: dict[str, str], *,
                target_fails: bool = True) -> dict[str, float]:
        """The target and every tracked metric on a part's rows, in one pass where every one is defined.

        A ``ValueError`` from scoring a metric reads as its value undefined on these rows: the convention
        ``analysis.experiment`` counts undefined values by, a metric's function raising one (a calibration slope of
        a constant prediction). A **tracked** one never fails the target's score: when the one pass raises, each
        metric is scored alone, an undefined tracked one recorded in ``undefined`` (name -> reason) and left out,
        and a ``ValueError`` from scoring the target alone raises ``models.schema.UndefinedOnData``, which fails
        the round. That call is the lent scorer's whole path (``analysis.selection.scores``: the reduction to
        scoring keys and the arrays as well as the metric's function), and any ``ValueError`` on it is read so:
        **a code bug raising ``ValueError`` there reads as a failed round**, the one error this cannot tell from
        an undefined value. Rows of one class only are undefined too (the scorer raises ``UndefinedOnData``
        itself). Any other ``SchemaError`` -- a metric refused on the round's output kind
        (``analysis.metrics.registry.MetricError`` is one), rows the scorer refuses -- is a refusal, never an
        undefined value, and is raised: it stops the run. Where the one pass succeeds -- every classification
        round of the experiments built, whose tracked metrics are defined wherever their target is -- the values
        are its. ``target_fails=False`` (a per-epoch report, :meth:`epoch_scorer`, which chooses nothing) records
        an undefined target in ``undefined`` as a tracked one, never raising.
        """
        fn, _ = self.scorer(self.names())
        try:
            return fn(rows, threshold=threshold)
        except schema.SchemaError:
            # Undefined on the data (UndefinedOnData: one class only) fails the round; any other refusal -- of a
            # metric on this output kind (analysis's MetricError is a SchemaError), of the rows -- stops the run.
            raise
        except ValueError:
            pass  # read as undefined (a metric's function): each is scored alone below, the target's failing the round
        values: dict[str, float] = {}
        for name in self.names():
            one, _ = self.scorer([name])
            try:
                values.update(one(rows, threshold=threshold))
            except schema.SchemaError:
                raise
            except ValueError as error:  # a metric function's own: the value is undefined on these rows
                if name == self.metric and target_fails:
                    raise schema.UndefinedOnData(str(error) or type(error).__name__) from error
                undefined[name] = str(error) or type(error).__name__
        return values


def _replayed_rates(root, run_id: str, *, key: str, fit_params: t.Mapping[str, t.Any], shape: t.Mapping[str, int],
                    n_rows: int, max_epochs: int, n_epochs: int, filesystem) -> tuple[list[list[float]], str]:
    """The learning rates a refit replays: its select round's, per epoch, each optimiser step's
    (``supervised/base.py``, *The training menus*).

    Read from the select round's ``history.parquet`` (its ``train/lr`` series, by
    epoch and step: the rate each step applied) when it holds them -- every round
    an experiment fits records. A round fitted without a recording context holds
    none; then a schedule that reads no score is the same function of the step in
    every fit of the setting, and ``scheduled_rates`` gives it for the select
    round's ``n_rows`` fit rows and ``max_epochs`` budget. One that reads the
    tuning score (``plateau``) cannot be known without its record and is refused.

    Returns
    -------
    rates : list of list of float
        The first ``n_epochs`` epochs' rates.
    from : str
        ``"history"`` or ``"schedule"``: where they came from, for the refit's record.
    """
    from riseup.models.train.logging import recording

    history = recording.read_history(runs.run_dir(root, run_id), filesystem=filesystem)
    if history is not None:
        rows = history[(history["set"] == "train") & (history["name"] == "lr")]
        if len(rows):
            epochs = sorted(int(e) for e in rows["epoch"].dropna().unique())
            if epochs[:n_epochs] != list(range(1, n_epochs + 1)):
                raise ValueError(f"round {run_id} records learning rates for epochs {epochs[:3]}..{epochs[-3:]}, and "
                                 f"its refit replays epochs 1..{n_epochs}")
            rates = [rows.loc[rows["epoch"] == e].sort_values("step")["value"].astype(float).tolist()
                     for e in range(1, n_epochs + 1)]
            return rates, "history"
    model = registry.MODELS.build(key, **shape, **fit_params)
    try:
        return model.scheduled_rates(n_rows, max_epochs=max_epochs, n_epochs=n_epochs), "schedule"
    except ValueError as error:
        raise ValueError(f"the refit of round {run_id} replays its learning rates, and the round records none "
                         f"(fitted without a recording context): {error}") from error


def _fit_array_job(entry, params, base: runs.RunSpec, source: "ArraySource", *, search, refit: bool, outer, parts,
                   units_fit, units_tune, units_predict, class_names, positive_class, device, level,
                   sequence_max_gap_days, byte_budget, force_full_read, scoring: "_Scoring", memory_limit_bytes,
                   deadline: float | None, rounds_kw, keep=None) -> FitOutcome:
    """An array rung's job: hydrate once, a select round per trial that stops early on the target, the choice, a
    refit round at the chosen epoch count; what it keeps as the table job does (``keep``, ``kept.KeepPlan``).

    Through ``models/data/arrays`` and the supervised array model's
    ``fit(values, mask, y, sample_weight, *, tune, selection, device, seed,
    max_epochs, unit_mask, day_offset)`` -- ``y`` from :func:`fit_targets`,
    ``classes`` given to a classifier only -- and its predictions through
    :func:`array_outputs`, by the output kind its entry declares (a
    classifier's probabilities, a regressor's numbers). The
    job's units are hydrated **once**, whatever its trials -- its people
    are spread over every shard, so three reads would move the same shards
    three times -- and split by person (a part, or a task set, is a set of
    people). Each trial's select round standardises on the fit parts' units
    only (``arrays.fit_normalisation``), reading no label, stops early on the
    select part (by the target through the lent scorer, or its validation
    loss) and predicts it; its network is freed before the next trial. With a
    search the service chooses among the trials
    (``search.run_search``); without one the rung's own setting is the one
    trial. With ``refit`` (``single_split`` and ``nested_cv`` with ``inner:
    "holdout"``) the refit round is a second model on the
    fit and select parts together, their rows in the units table's order,
    for the epoch count the chosen select round stopped at (``max_epochs`` =
    its best epoch, no select part), replaying that round's learning rate
    epoch by epoch (:func:`_replayed_rates`),
    with statistics fitted afresh on those two sets, predicting the
    evaluate part; without one the chosen select round's model predicts it.
    Each round records its statistics (``chosen.normalisation``); neither
    touches the root's ``normalisation/``.
    A sequence model gives one prediction per sequence, keyed by its first
    unit's start and its last unit's end; weights are per person over sequences.
    Each round reports per epoch to its trial context (``supervised/base.py``),
    its sets scored by the lent scorer (``_Scoring.epoch_scorer``), and every
    select round's ``metrics.json`` is written from its selection predictions.
    """
    # What the network's predictions are, as its registry entry declares it (read, never assumed).
    array_output_kind = entry.spec.output_kind
    if array_output_kind is None:
        raise ValueError(f"model {entry.key!r} declares no output kind (ModelSpec.output_kind)")
    from riseup.models import search as search_mod
    from riseup.models.data import arrays
    from riseup.models.supervised import base as supervised
    from riseup.models.tasks import units as task_units

    root = rounds_kw["root"]
    filesystem = rounds_kw.get("filesystem")
    outputs = output_names(class_names, positive_class)
    if units_tune is None:
        raise ValueError("an array rung's job needs a select part: it stops early on it")
    if search is not None and not scoring.active:
        raise ValueError("a search ranks its trials by the experiment's selection metric, and this experiment names "
                         "none")
    pieces_of = {"fit": units_fit, "tune": units_tune, "predict": units_predict}
    # The arrays are assembled over observation columns only, the predicted units with
    # the rest; the fit and select pieces get their targets afterwards.
    observed = [c for c in task_units.OBSERVATION_COLUMNS if c in units_fit.columns]
    together = pd.concat([u[observed] for u in pieces_of.values()], ignore_index=True)
    hydrated = arrays.assemble(
        together, root, channels=list(source.channels), epoch_length_s=source.epoch_length_s, level=level,
        sequence_max_gap_days=sequence_max_gap_days if level == "sequence" else None, filesystem=filesystem,
        byte_budget=byte_budget, force_full_read=force_full_read, memory_limit_bytes=memory_limit_bytes,
        progress=False)
    if level == "unit":
        bounds = np.cumsum([0] + [len(u) for u in pieces_of.values()])
        positions = {k: np.arange(bounds[i], bounds[i + 1]) for i, k in enumerate(pieces_of)}
    else:
        # Each sequence goes with its person's part: a part, or a task set, is a set of people.
        people = hydrated.index[_PID].astype(str).to_numpy()
        positions = {k: np.flatnonzero(np.isin(people, u[_PID].astype(str).unique())) for k, u in pieces_of.items()}
    # With the target (fit_targets' column: a class, or a value task's number), the occasion when the units carry
    # one: the select part's scored rows group by it at level "occasion".
    carried = {name: [target_column(class_names)]
               + [c for c in (pre_schema.OCCASION_COLUMN,) if c in pieces_of[name].columns]
               for name in ("fit", "tune")}
    fit_ids = units_fit[_PID].astype(str).to_numpy()
    tune_ids = units_tune[_PID].astype(str).to_numpy()
    tune_index = _index_of(hydrated, positions["tune"], units_tune, carried["tune"])
    greater = scoring.greater_is_better() if scoring.active else True
    states: list[str] = []
    # Each trial fitted by this process, by its setting's hash (no network kept); and each trial's round, named
    # before it is fitted, so a trial that fails keeps its round in its visit and in the trials table.
    fitted: dict[str, dict[str, t.Any]] = {}
    reached: dict[str, str] = {}
    keeper = None
    tentative = keep is not None and keep.keeps_select
    deployable = keep is not None and keep.deployable
    # The deployable model or a scoring model: the job's own model round keeps its weights (kept.json: deployable only).
    keeping = keep is not None and keep.keeps_model

    def setting_of(candidate: dict) -> tuple[dict, int, dict, str]:
        """A candidate's setting: the network's parameters (without ``max_epochs``), its epoch budget, the resolved
        setting the round hashes, and that setting's hash."""
        resolved = resolve_params(entry.key, search_mod.merge_setting(params, candidate))
        fit_params = dict(resolved)
        max_epochs = int(fit_params.pop("max_epochs"))
        return fit_params, max_epochs, resolved, _setting_hash(base, resolved)

    # A classifier is told its classes (class indices, in the task's order); a regressor has none.
    class_kw = _array_classes(array_output_kind, class_names)

    def targets(piece):
        return fit_targets(piece.index, class_names, positive_class)

    def weights(piece):
        return person_weights(piece.index[_PID].reset_index(drop=True), base.weighting)

    def proba_of(model, piece):
        return array_outputs(model, piece, output_kind=array_output_kind)

    def network(piece, fit_params, *, tune, chooser, epochs, context, watch, rates=None):
        shape = {"n_channels": len(source.channels), "epochs_per_day": piece.epochs_per_day,
                 "window_len": piece.window_len}
        net = registry.MODELS.build(entry.key, **shape, **fit_params)
        extra = piece.model_inputs()
        net.fit(extra.pop("values"), extra.pop("mask"), targets(piece), weights(piece), tune=tune,
                selection=chooser, device=device, seed=base.seed, max_epochs=int(epochs),
                **class_kw, progress=False, context=context, watch=watch, rates=rates, **extra)
        return net

    def watched(piece, fit_units):
        """A set the fit reports on per epoch: its people, its tracked metrics at the round's threshold."""
        return supervised.Watched(participant_ids=piece.index[_PID].astype(str).to_numpy(),
                                  score=scoring.epoch_scorer(piece.index, scoring.threshold_for(fit_units),
                                                             output_kind=array_output_kind))

    def record_of(net, piece):
        record = net.fit_record()
        record.pop("history", None)
        record["inputs"] = {k: v for k, v in piece.record().items() if k != "normalisation"}
        record["normalisation"] = piece.normalisation
        return record

    def select_model(context, fit_params, max_epochs):
        """A select round's model under one setting: standardised on the fit parts, stopped early on the select
        part. One function, so the no-refit rebuild (same seed, same rows) is the fit that was recorded."""
        pieces = {k: hydrated.take(v) for k, v in positions.items()}
        for name in carried:
            pieces[name] = arrays.attach_targets(pieces[name], pieces_of[name], columns=carried[name])
        transform, fitted_on = arrays.fit_normalisation(pieces["fit"])
        # Rebound, so the unstandardised copies are freed: one standardised copy beside the hydrated
        # arrays is what the memory ceiling allows for (arrays.MEMORY_LIMIT_BYTES).
        pieces = {k: arrays.standardise(v, transform, fitted_on=fitted_on) for k, v in pieces.items()}
        tune = supervised.TuneSet.from_inputs(pieces["tune"], targets(pieces["tune"]), weights(pieces["tune"]))
        chooser = _selection(base.selection, scoring.scorer, pieces["tune"].index, class_names=class_names,
                             positive_class=positive_class, output_kind=array_output_kind,
                             threshold=scoring.threshold_for(units_fit) if scoring.active else None)
        watch = None
        if not trial_context.is_null(context):
            watch = {"fit": watched(pieces["fit"], units_fit), "select": watched(pieces["tune"], units_fit)}
        net = network(pieces["fit"], fit_params, tune=tune, chooser=chooser, epochs=max_epochs, context=context,
                      watch=watch)
        return net, pieces

    # Without a search and without a refit the one select round predicts the evaluate part itself; with a
    # search only the chosen trial's round may, after the choice, so no trial's round scores it.
    predicts_evaluate = not refit and search is None

    def select_trial(candidate: dict, *, read_back: bool = False, ensure: bool = False) -> dict[str, t.Any]:
        """The trial's select round under its setting, fitted or read back, scored on its selection data; its
        network written into ``model/`` when the job keeps select weights (``tentative``) or ``ensure`` asks."""
        fit_params, max_epochs, resolved, setting_hash = setting_of(candidate)
        kw = {**rounds_kw, "overwrite": False} if read_back else rounds_kw
        select_spec = round_spec(base, role="select", fit_ids=fit_ids, select_ids=tune_ids, params=resolved)
        reached[setting_hash] = runs.find_round(root, select_spec, outer=outer, filesystem=filesystem)
        held: dict[str, t.Any] = {}

        def select_fitter(context):
            net, pieces = select_model(context, fit_params, max_epochs)
            select_proba = proba_of(net, pieces["tune"])
            _check_finite(select_proba, entry.key, what="its selection data")
            select = (pieces["tune"].index[_KEY].reset_index(drop=True), select_proba)
            predict = None
            if predicts_evaluate:
                predict = (pieces["predict"].index[_KEY].reset_index(drop=True), proba_of(net, pieces["predict"]))
            record = record_of(net, pieces["predict"])
            best_epoch = max(1, int(record["best_epoch"]))
            held["best_epoch"] = best_epoch
            del pieces  # the trial's network is freed once its round is written: fit_round keeps no model
            return _RoundResult(output_kind=array_output_kind, select=select, predict=predict, chosen=record,
                                chosen_iteration=best_epoch,
                                stop_reason="early_stopping" if record.get("stopped_early") else "max_epochs",
                                model=net)

        select_round = fit_round(spec=select_spec, outer=outer, fitter=select_fitter,
                                 parts={"fit": list(parts["fit"]), "select": list(parts["select"]),
                                        "scored": list(parts["evaluate"]) if predicts_evaluate else []},
                                 outputs=outputs, class_names=class_names, positive_class=positive_class,
                                 n_fit_units=int(len(units_fit)), n_fit_participants=int(units_fit[_PID].nunique()),
                                 n_select_units=int(len(units_tune)), device=device, keep=tentative, ensure=ensure,
                                 **kw)
        best_epoch = held.get("best_epoch", select_round.manifest.get("chosen_iteration"))
        if best_epoch is None:
            raise ValueError(f"round {select_round.run_id} records no chosen epoch count")
        select_table = runs.read_select_predictions(root, select_round.run_id, filesystem=filesystem)
        # The select round's scores on its selection data (metrics.json), from its selection predictions.
        entry_ = scoring.round_entry(root, select_round.run_id, index=tune_index,
                                     proba=_proba_from_predictions(select_table, tune_index[_KEY], class_names,
                                                                   positive_class),
                                     fit_units=units_fit, part=parts["select"][0], output_kind=array_output_kind)
        trial = {"candidate": dict(candidate), "fit_params": fit_params, "resolved": resolved, "hash": setting_hash,
                 "round": select_round, "best_epoch": int(best_epoch), "select_table": select_table, "entry": entry_,
                 "state": select_round.state}
        fitted[setting_hash] = trial
        states.append(select_round.state)
        return trial

    def offered(trial: dict[str, t.Any]) -> None:
        """Hand a scored trial to the keeper (``top_k``/``all``): its weights kept or released, the pool cut back."""
        if keeper is None:
            return
        entry_ = trial["entry"]
        score = None if entry_ is None or entry_["status"] != "ok" else float(entry_["target"]["value"])
        candidate = trial["candidate"]
        keeper.offer(trial["hash"], score, [trial["round"].run_id],
                     ensure=lambda: select_trial(candidate, read_back=True, ensure=True))

    search_record = None
    if search is not None:
        def objective(candidate: dict, context) -> dict[str, float]:
            trial = select_trial(candidate)
            offered(trial)
            reason = _failed_entries([trial["entry"]])
            if reason is not None:
                raise search_mod.TrialFailed(NOT_SCORED_ON_SELECTION.format(reason=reason))
            return _trial_scalars([trial["entry"]], metric=scoring.metric)

        def visit_extra(index: int, candidate: dict) -> dict[str, t.Any]:
            reached_id = reached.get(setting_of(candidate)[3])
            return {} if reached_id is None else {"rounds": [reached_id]}

        roles = {"rounds": [{"fit": runs.people_fingerprint(fit_ids), "select": runs.people_fingerprint(tune_ids)}]}
        search_record, record = _search_record_for(root, base, search=search, scoring=scoring, roles=roles, outer=outer,
                                                   filesystem=filesystem, overwrite=bool(rounds_kw.get("overwrite")))
        if tentative:
            first = round_spec(base, role="select", fit_ids=fit_ids, select_ids=tune_ids)
            keeper = _keeper_for(root, keep, scoring, scope={"search": search_record}, first_round=runs.round_id(first),
                                 filesystem=filesystem, overwrite=bool(rounds_kw.get("overwrite")))
        try:
            result = search_mod.run_search(
                search, objective, target=search_mod.Target(scoring.metric, greater, "metric"), seed=base.seed,
                record=record, deadline=deadline, setting_id=lambda candidate: setting_of(candidate)[3],
                visit_extra=visit_extra)
        except search_mod.SearchFailed as failed:  # no trial succeeded: the rung has no model here
            result = failed.result
        if result.stopped_by == "paused":
            raise search_mod.SearchPaused(record.path, len(result.trials))
        candidates = {setting_of(c)[3]: c for c in result.candidates}
        if keeper is not None:
            keeper.settle(result.trials, lambda h: (lambda: select_trial(candidates[h], read_back=True, ensure=True)))
        records = []
        for visit in result.trials:
            trial = fitted.get(visit["setting"])
            round_ids = ([trial["round"].run_id] if trial is not None else [reached[visit["setting"]]]
                         if visit["setting"] in reached else list(visit.get("rounds") or []))
            for run_id in round_ids:
                manifest = trial["round"].manifest if trial is not None else (
                    runs.read_manifest(runs.run_dir(root, run_id), filesystem=filesystem) or {})
                records.append({"trial": int(visit["trial"]), "inner_round": 0,
                                "params": json.dumps(result.candidates[visit["trial"]], sort_keys=True),
                                "score": float("nan") if visit["score"] is None else float(visit["score"]),
                                "chosen_iteration": manifest.get("chosen_iteration"), "seconds": manifest.get("seconds"),
                                "round": run_id})
        settings = _settings_of(result.trials, candidates, records)
        if result.chosen is None:
            raise _not_chosen(entry.key, result, search_id=search_record, records=records)
        best_trial, tied = result.chosen_trial, result.tied
        best = fitted.get(setting_of(result.chosen)[3]) or select_trial(result.chosen, read_back=True)
    else:
        try:
            best = select_trial({})
        except search_mod.TrialFailed as failed:
            raise _not_fitted(entry.key, failed.reason, [reached[setting_of({})[3]]]) from failed
        if tentative:
            keeper = _keeper_for(root, keep, scoring, scope={"rounds": [best["round"].run_id]},
                                 first_round=best["round"].run_id, filesystem=filesystem,
                                 overwrite=bool(rounds_kw.get("overwrite")))
            offered(best)
        best_trial, tied = 0, (0,)
        entry0 = best["entry"]
        ok = entry0 is not None and entry0["status"] == "ok"
        # The one trial carries its round's selection score, as a table job's does: NaN only where it has none.
        records = [{"trial": 0, "inner_round": 0, "params": "{}",
                    "score": float(entry0["target"]["value"]) if ok else float("nan"),
                    "chosen_iteration": int(best["best_epoch"]), "seconds": best["round"].manifest.get("seconds"),
                    "round": best["round"].run_id}]
        settings = {best["hash"]: {"candidate": {}, "trial": 0, "status": "ok" if ok else "failed",
                                   "score": float(entry0["target"]["value"]) if ok else None,
                                   "iterations": [int(best["best_epoch"])], "rounds": [best["round"].run_id]}}
    select_round, best_epoch, select_table = best["round"], int(best["best_epoch"]), best["select_table"]
    entry_ = best["entry"]
    chosen: dict[str, t.Any] = {
        "params": best["candidate"], "trial": int(best_trial),
        "score": float(entry_["target"]["value"]) if entry_ is not None and entry_["status"] == "ok" else None,
        "inner_iterations": [best_epoch]}
    if len(tied) > 1:
        chosen["tied_trials"] = list(tied)
    if not refit:
        # As the table job: a complete select round reached by a no-refit experiment is given the
        # evaluate part's predictions by its model fitted again (same seed), under the round's marker.
        def rebuild():
            net, pieces = select_model(trial_context.NullContext(select_round.run_dir), best["fit_params"],
                                       setting_of(best["candidate"])[1])
            keys = pieces["predict"].index[_KEY].reset_index(drop=True)
            proba = proba_of(net, pieces["predict"])
            normalisation = pieces["predict"].normalisation
            del pieces
            return keys, proba, net, normalisation

        before = paths.exists(paths.join(select_round.run_dir, runs.PREDICTIONS_NAME), filesystem)
        manifest = _scored_evaluate(root, select_round.run_id, scored=parts["evaluate"],
                                    overwrite=bool(rounds_kw.get("overwrite")) and select_round.state != "fitted",
                                    rescore=bool(rounds_kw.get("rescore")), filesystem=filesystem, rebuild=rebuild,
                                    outputs=outputs, class_names=class_names, positive_class=positive_class,
                                    keep=keeping, key=entry.key)
        if not before:
            states.append("fitted")
        chosen.update(manifest.get("chosen") or {})
        return FitOutcome(run_id=select_round.run_id, state="fitted" if "fitted" in states else "skipped",
                          run_dir=select_round.run_dir, manifest=manifest,
                          rounds={"select": [select_round.run_id], "refit": None}, trials=runs.trials_frame(records),
                          chosen=chosen, select_predictions=select_table, search=search_record, settings=settings,
                          kept=select_round.run_id if deployable else None)

    # --- the refit round: the fit and select parts together, for the chosen epoch count ------------------------
    epochs = best_epoch
    chosen["refit_iterations"] = epochs
    refit_spec = round_spec(base, role="refit", fit_ids=np.concatenate([fit_ids, tune_ids]), params=best["resolved"],
                            iterations=epochs, selection=None)
    refit_params = best["fit_params"]

    def refit_fitter(context):
        # The fit and select rows in the units table's order (_in_units_order), the hydrated
        # positions reordered with them (at the sequence level, by each sequence's first unit).
        both_parts = _in_units_order(units_fit, units_tune)
        both_positions = np.concatenate([positions["fit"], positions["tune"]])
        if level == "unit":
            order = np.argsort(np.concatenate([units_fit.index.to_numpy(), units_tune.index.to_numpy()]),
                               kind="stable")
        else:
            heads = hydrated.index.iloc[both_positions]
            order = np.lexsort((heads["window_start"].to_numpy(), heads[_PID].astype(str).to_numpy()))
        both_positions = both_positions[order]
        both_parts = both_parts.reset_index(drop=True)
        both = arrays.attach_targets(hydrated.take(both_positions), both_parts, columns=carried["fit"])
        transform, fitted_on = arrays.fit_normalisation(both)
        both = arrays.standardise(both, transform, fitted_on=fitted_on)
        watch = None
        if not trial_context.is_null(context):
            watch = {"fit": watched(both, both_parts)}
        # F1: the refit replays the chosen select round's learning rates, epoch by epoch (_replayed_rates).
        rates, rates_from = _replayed_rates(
            root, select_round.run_id, key=entry.key, fit_params=refit_params,
            shape={"n_channels": len(source.channels), "epochs_per_day": both.epochs_per_day,
                   "window_len": both.window_len},
            n_rows=len(positions["fit"]), max_epochs=setting_of(best["candidate"])[1], n_epochs=epochs,
            filesystem=filesystem)
        net = network(both, refit_params, tune=None, chooser=None, epochs=epochs, context=context, watch=watch,
                      rates=rates)
        del both
        predicting = arrays.standardise(hydrated.take(positions["predict"]), transform, fitted_on=fitted_on)
        record = record_of(net, predicting)
        record["refit"] = {"epochs": epochs, "n_units": int(len(both_parts)),
                           "n_participants": int(both_parts[_PID].nunique()),
                           "rates": {"round": select_round.run_id, "from": rates_from}}
        return _RoundResult(output_kind=array_output_kind,
                            predict=(predicting.index[_KEY].reset_index(drop=True), proba_of(net, predicting)),
                            chosen=record, chosen_iteration=epochs, model=net)

    both_ids = np.concatenate([fit_ids, tune_ids])
    refit_round = fit_round(spec=refit_spec, outer=outer, fitter=refit_fitter,
                            parts={"fit": sorted({*parts["fit"], *parts["select"]}, key=str), "select": [],
                                   "scored": list(parts["evaluate"])},
                            outputs=outputs, class_names=class_names, positive_class=positive_class,
                            n_fit_units=int(len(units_fit) + len(units_tune)), n_fit_participants=int(len(set(both_ids))),
                            n_scored_units=int(len(units_predict)), device=device, keep=keeping,
                            ensure=keeping, **rounds_kw)
    states.append(refit_round.state)
    chosen["n_refit_units"] = int(len(units_fit) + len(units_tune))
    chosen["n_refit_participants"] = int(len(set(both_ids)))
    chosen.update(refit_round.manifest.get("chosen") or {})
    return FitOutcome(run_id=refit_round.run_id, state="fitted" if "fitted" in states else "skipped",
                      run_dir=refit_round.run_dir, manifest=refit_round.manifest,
                      rounds={"select": [select_round.run_id], "refit": refit_round.run_id},
                      trials=runs.trials_frame(records), chosen=chosen, select_predictions=select_table,
                      search=search_record, settings=settings, kept=refit_round.run_id if deployable else None)


class FinalFailed(ValueError):
    """``nested_cv``'s final round could not choose a setting: none was scored successfully in every outer
    round. The rung keeps no model; its outer rounds stand."""


def choose_final(outcomes: t.Sequence[FitOutcome], *, greater_is_better: bool, seed: int,
                 searched: bool, recorded: t.Callable[[str], bool] | None = None) -> dict[str, t.Any]:
    """``nested_cv``'s final setting under ``inner: "holdout"``: the best mean over the outer rounds.

    ``grid`` and ``random`` draw one candidate sequence in every outer round
    (seeded by the search's own seed), so a setting's mean is taken over the
    rounds that scored it; only the settings scored successfully in **every**
    round compete. Settings tied at the best mean are drawn among with the
    rung's ``seed`` (``search.choose``). A rung that searched nothing has
    one setting, chosen whatever its scores.

    ``recorded`` (a setting's hash → whether its final round is complete), on
    a rescore only, which never fits: where the draw falls on a setting with no
    final round while another setting tied at the best has one, that one is
    taken, so a rule that widens a tie (scores equal up to rounding) does not
    leave a recorded experiment unable to rescore. Asked only when settings tie.
    A first run and a rerun draw with the seed, whatever else the root holds
    (a round is shared by every experiment that fits it).

    Returns
    -------
    dict
        ``setting`` (its hash), ``candidate``, ``score`` (its mean, ``None``
        for a rung with nothing to choose), ``means`` (every competing
        setting's), ``tied`` (the settings tied at the best mean, drawn among),
        ``iterations`` and ``rounds`` (the chosen setting's, one per outer round).

    Raises
    ------
    FinalFailed
        No setting scored successfully in every outer round.
    """
    from riseup.models import search as search_mod

    if not searched:
        (setting, info), = outcomes[0].settings.items()
        per_round = [o.settings[setting] for o in outcomes]
        scores = [r["score"] for r in per_round]
        mean = float(np.mean(scores)) if all(v is not None for v in scores) else None
        return {"setting": setting, "candidate": dict(info["candidate"]), "score": mean,
                "means": {setting: mean}, "tied": [],
                "iterations": [n for r in per_round for n in r["iterations"]],
                "rounds": [rid for r in per_round for rid in r["rounds"]]}
    common = None
    for outcome in outcomes:
        ok = {h for h, info in outcome.settings.items()
              if info["status"] == "ok" and info["score"] is not None and math.isfinite(float(info["score"]))}
        common = ok if common is None else common & ok
    if not common:
        raise FinalFailed(f"no setting was scored successfully in every one of the {len(outcomes)} outer rounds, so "
                          "the final round has nothing to choose: its search's stopping rule, or failed "
                          "trials, left the rounds without a setting in common")
    order = sorted(common)
    means = {h: float(np.mean([float(o.settings[h]["score"]) for o in outcomes])) for h in order}
    index, tied = search_mod.choose([means[h] for h in order], greater_is_better=greater_is_better, seed=seed)
    if recorded is not None and len(tied) > 1 and not recorded(order[index]):
        index = next((i for i in tied if recorded(order[i])), index)
    setting = order[index]
    per_round = [o.settings[setting] for o in outcomes]
    return {"setting": setting, "candidate": dict(per_round[0]["candidate"]), "score": means[setting],
            "means": means, "tied": [order[i] for i in tied] if len(tied) > 1 else [],
            "iterations": [n for r in per_round for n in r["iterations"]],
            "rounds": [rid for r in per_round for rid in r["rounds"]]}


def fit_final(
    root: paths.StorePath,
    *,
    spec: runs.RunSpec,
    outcomes: t.Sequence[FitOutcome],
    inputs: t.Any,
    units: pd.DataFrame,
    parts: t.Sequence[int],
    class_names: t.Sequence[str],
    positive_class: str | None,
    greater_is_better: bool,
    searched: bool,
    device: str = "auto",
    sequence_max_gap_days: int | None = None,
    filesystem=None,
    byte_budget: int | None = None,
    force_full_read: bool = False,
    overwrite: bool = False,
    rescore: bool = False,
    command: str | None = None,
    memory_limit_bytes: int | None = None,
    context: trial_context.ContextFactory | None = None,
    keep: t.Any = None,
    given: t.Collection[str] | None = None,
) -> FitOutcome:
    """``nested_cv``'s final round under ``inner: "holdout"`` without a ``bayes`` search.

    The setting with the best mean selection score over the *K* outer rounds,
    read from their trials (:func:`choose_final`), fitted on **every** unit of
    ``pretrain_held_out`` (rows in the units table's order) at the median of its outer
    rounds' chosen iteration counts, rounded half up, where its fit stops
    early (a table model's early stopping; an array model's best epoch), as a
    round of role ``final``. It scores nothing: its
    ``select_predictions.parquet`` is the chosen setting's selection
    predictions over the *K* select parts, pooled (every part once). Its model
    is kept when ``keep.deployable``. Every outer round's search must have
    finished: a paused one stopped the run before this round.

    Parameters
    ----------
    spec : RunSpec
        The final round's base spec (``plan_fit``; its ``selection`` reads the
        target whenever the rung chose anything).
    outcomes : sequence of FitOutcome
        The rung's *K* outer rounds' jobs (their ``settings``).
    inputs : TableInputs or ArraySource
    units : pandas.DataFrame
        Every unit of ``pretrain_held_out`` (the rung's units, a ``.loc`` slice of the units table).
    parts : sequence of int
        Every part, as the manifest records them.
    greater_is_better : bool
        The target's direction.
    searched : bool
        Whether the rung searched (else its one setting is the final one).

    Raises
    ------
    FinalFailed
        No setting scored successfully in every outer round.
    """
    from riseup.models.tabular import models as table_models

    key = spec.model["key"]
    entry = registry.MODELS.get(key)
    is_table = entry.spec is not None and entry.spec.input_kind == "table"
    params = open_count_defaults(key, {k: v for k, v in spec.model.items() if k != "key"}, given)
    from riseup.models import search as search_mod

    clustering = entry.spec is not None and entry.spec.level == "key"

    def recorded(setting_hash: str) -> bool:
        """Whether this setting's final round is complete on the root (``choose_final``'s ``recorded``)."""
        candidate = outcomes[0].settings[setting_hash]["candidate"]
        merged = search_mod.merge_setting(params, candidate)
        if clustering:
            round_h = round_spec(spec, role="final", fit_ids=_cluster_final_ids(spec, inputs, units),
                                 params=resolve_params(key, merged))
        else:
            counts_h = [int(n) for o in outcomes for n in o.settings[setting_hash]["iterations"] if n is not None]
            stops_h = (not is_table) or registry.MODELS.build(key, **merged).uses_tuning_fold
            ids_h = _in_units_order(units).reset_index(drop=True)[_PID].astype(str).to_numpy()
            round_h = round_spec(spec, role="final", fit_ids=ids_h, params=resolve_params(key, merged),
                                 iterations=refit_iterations(counts_h) if stops_h and counts_h else None)
        run_id = runs.find_round(root, round_h, outer=runs.FINAL, filesystem=filesystem)
        return runs.run_state(runs.run_dir(root, run_id), filesystem=filesystem) == "complete"

    choice = choose_final(outcomes, greater_is_better=greater_is_better, seed=int(spec.seed), searched=searched,
                          recorded=recorded if rescore else None)

    if clustering:
        return _fit_final_cluster(root, spec=spec, choice=choice, inputs=inputs, units=units, parts=parts,
                                  overwrite=overwrite, rescore=rescore, command=command, filesystem=filesystem,
                                  context=context, keep=keep)

    setting = search_mod.merge_setting(params, choice["candidate"])
    resolved = resolve_params(key, setting)
    counts = [int(n) for n in choice["iterations"] if n is not None]
    stops = (not is_table) or registry.MODELS.build(key, **setting).uses_tuning_fold
    n_iterations = refit_iterations(counts) if stops and counts else None
    rows = _in_units_order(units).reset_index(drop=True)
    ids = rows[_PID].astype(str).to_numpy()
    outputs = output_names(class_names, positive_class)
    # The chosen setting's selection predictions over the K select parts: every part once, pooled.
    tables = [runs.read_select_predictions(root, rid, filesystem=filesystem) for rid in choice["rounds"]]
    pooled_table = pd.concat(tables, ignore_index=True)
    pooled_keys = pooled_table.loc[pooled_table["output"] == outputs[0], _KEY].reset_index(drop=True)
    pooled_proba = _proba_from_predictions(pooled_table, pooled_keys, class_names, positive_class)
    round_ = round_spec(spec, role="final", fit_ids=ids, params=resolved, iterations=n_iterations)
    chosen = {"params": choice["candidate"], "setting": choice["setting"], "score": choice["score"],
              "means": choice["means"], "tied_settings": choice["tied"], "refit_iterations": n_iterations,
              "chosen_by": "the best mean selection score over the outer rounds"}

    if is_table:
        weights = person_weights(rows[_PID], spec.weighting)
        X = inputs.take(rows)
        y = fit_targets(rows, class_names, positive_class, reads_labels=entry.spec.needs_labels)
        fitted_setting = table_models.fixed_iteration_params(key, setting, n_iterations) if n_iterations else setting

        def fitter(context):
            model = registry.MODELS.build(key, **fitted_setting)
            model.fit(X, y, weights, n_classes=len(class_names), seed=spec.seed, context=context,
                      people={"fit": int(len(set(ids)))}, groups=ids)
            return _RoundResult(output_kind=model.output_kind, select=(pooled_keys, pooled_proba),
                                chosen={**model.chosen(), **chosen}, chosen_iteration=n_iterations, model=model)
    else:
        def fitter(context):
            return _fit_final_array(entry, resolved, spec, inputs, rows, epochs=n_iterations, chosen=chosen,
                                    select=(pooled_keys, pooled_proba), class_names=class_names,
                                    positive_class=positive_class, device=device,
                                    level=(spec.level or "unit").split(":", 1)[0],
                                    sequence_max_gap_days=sequence_max_gap_days, root=root, filesystem=filesystem,
                                    byte_budget=byte_budget, force_full_read=force_full_read,
                                    memory_limit_bytes=memory_limit_bytes, context=context)

    deployable = keep is not None and keep.deployable
    outcome = fit_round(root, spec=round_, outer=runs.FINAL, fitter=fitter,
                        parts={"fit": list(parts), "select": [], "scored": []}, outputs=outputs,
                        class_names=class_names, positive_class=positive_class, n_fit_units=int(len(rows)),
                        n_fit_participants=int(len(set(ids))), n_scored_units=0, overwrite=overwrite, rescore=rescore,
                        command=command, filesystem=filesystem, context_factory=context, keep=deployable,
                        ensure=deployable, **({"device": device} if not is_table else {}))
    chosen.update({k: v for k, v in (outcome.manifest.get("chosen") or {}).items() if k not in chosen})
    select_table = _proba_frame(outcome.run_id, pooled_keys, pooled_proba, outputs, class_names, positive_class)
    return FitOutcome(run_id=outcome.run_id, state=outcome.state, run_dir=outcome.run_dir, manifest=outcome.manifest,
                      rounds={"select": list(choice["rounds"]), "refit": None, "final": outcome.run_id},
                      trials=pd.DataFrame(columns=list(runs.TRIALS_COLUMNS)).astype(runs.TRIALS_DTYPES),
                      chosen=chosen, select_predictions=select_table, search=None,
                      settings={}, kept=outcome.run_id if deployable else None)


def _cluster_final_ids(spec: runs.RunSpec, inputs: t.Any, units: pd.DataFrame) -> np.ndarray:
    """A clustering rung's final round's fit ids: one per pooled key, in the units table's order, as
    :func:`_fit_final_cluster` fits them."""
    from riseup.models.data import tabular as tabular_data

    task_level, pool = _cluster_level(spec)
    rows = _in_units_order(units).reset_index(drop=True)
    return tabular_data.pool(inputs.take(rows), rows, level=task_level, pool=pool).keys[_PID].astype(str).to_numpy()


def _fit_final_cluster(root, *, spec: runs.RunSpec, choice: t.Mapping[str, t.Any], inputs: t.Any, units: pd.DataFrame,
                       parts: t.Sequence[int], overwrite: bool, rescore: bool, command: str | None, filesystem,
                       context, keep) -> FitOutcome:
    """A clustering rung's ``nested_cv`` final round: the chosen setting fitted on every key, no target.

    It scores nothing and identifies no cluster: a cluster index means nothing
    across fits, so the outer rounds' selection predictions are not pooled
    into it, and a kept model of it carries no ``positive_cluster``.
    """
    from riseup.models import search as search_mod
    from riseup.models.data import tabular as tabular_data

    key = spec.model["key"]
    params = {k: v for k, v in spec.model.items() if k != "key"}
    setting = search_mod.merge_setting(params, choice["candidate"])
    resolved = resolve_params(key, setting)
    task_level, pool = _cluster_level(spec)
    rows = _in_units_order(units).reset_index(drop=True)
    pooled = tabular_data.pool(inputs.take(rows), rows, level=task_level, pool=pool)
    keys = pooled.keys[_KEY].reset_index(drop=True)
    ids = pooled.keys[_PID].astype(str).to_numpy()
    outputs = _cluster_outputs(key, setting)
    round_ = round_spec(spec, role="final", fit_ids=ids, params=resolved)
    chosen = {"params": choice["candidate"], "setting": choice["setting"], "score": choice["score"],
              "means": choice["means"], "tied_settings": choice["tied"],
              "chosen_by": "the best mean selection score over the outer rounds"}

    def fitter(context):
        model = registry.MODELS.build(key, **setting)
        model.fit(pooled.X, seed=spec.seed, keys=keys, round_key=round_.folds["fit"], context=context)
        return _RoundResult(output_kind=model.output_kind, chosen=dict(chosen), model=model)

    deployable = keep is not None and keep.deployable
    outcome = fit_round(root, spec=round_, outer=runs.FINAL, fitter=fitter,
                        parts={"fit": list(parts), "select": [], "scored": []}, outputs=outputs, class_names=(),
                        positive_class=None, n_fit_units=int(len(rows)), n_fit_participants=int(len(set(ids))),
                        n_fit_keys=int(len(keys)), n_scored_units=0, overwrite=overwrite, rescore=rescore,
                        command=command, filesystem=filesystem, context_factory=context, keep=deployable,
                        ensure=deployable)
    return FitOutcome(run_id=outcome.run_id, state=outcome.state, run_dir=outcome.run_dir, manifest=outcome.manifest,
                      rounds={"select": list(choice["rounds"]), "refit": None, "final": outcome.run_id},
                      trials=pd.DataFrame(columns=list(runs.TRIALS_COLUMNS)).astype(runs.TRIALS_DTYPES),
                      chosen=chosen,
                      select_predictions=pd.DataFrame(columns=schema.PREDICTION_COLUMNS).astype(
                          schema.PREDICTION_DTYPES),
                      search=None, settings={}, kept=outcome.run_id if deployable else None)


def _fit_final_array(entry, resolved: t.Mapping[str, t.Any], spec: runs.RunSpec, source: "ArraySource",
                     rows: pd.DataFrame, *, epochs: int | None, chosen: dict, select, class_names, positive_class,
                     device, level, sequence_max_gap_days, root, filesystem, byte_budget, force_full_read,
                     memory_limit_bytes, context) -> _RoundResult:
    """An array rung's final round: every unit hydrated once, standardised on itself, the network fitted for the
    chosen epoch count with no selection data (as a refit is), its statistics kept with it. ``y`` from
    :func:`fit_targets`, ``classes`` for a classifier only, the output kind its entry declares.

    Its learning rate follows the schedule every outer round's select round ran: over the rung's ``max_epochs``,
    stopped at the chosen count (``ArrayModelBase.scheduled_rates``), so at each fraction of each epoch it is what
    those rounds' rates were, whichever round. A scheduler reading the tuning score (``plateau``) is refused here:
    its trajectories differ by outer round. The rule for it is settled but not built: the final round would replay
    the median of the outer rounds' rates."""
    from riseup.models.data import arrays
    from riseup.models.supervised import base as supervised
    from riseup.models.tasks import units as task_units

    output_kind = entry.spec.output_kind
    if output_kind is None:
        raise ValueError(f"model {entry.key!r} declares no output kind (ModelSpec.output_kind)")
    if epochs is None:
        raise ValueError(f"model {entry.key!r}'s final round needs the outer rounds' chosen epoch counts")
    fit_params = dict(resolved)
    max_epochs = int(fit_params.pop("max_epochs"))
    observed = [c for c in task_units.OBSERVATION_COLUMNS if c in rows.columns]
    hydrated = arrays.assemble(
        rows[observed], root, channels=list(source.channels), epoch_length_s=source.epoch_length_s, level=level,
        sequence_max_gap_days=sequence_max_gap_days if level == "sequence" else None, filesystem=filesystem,
        byte_budget=byte_budget, force_full_read=force_full_read, memory_limit_bytes=memory_limit_bytes,
        progress=False)
    carried = [target_column(class_names)] + [c for c in (pre_schema.OCCASION_COLUMN,) if c in rows.columns]
    every = arrays.attach_targets(hydrated, rows, columns=carried)
    transform, fitted_on = arrays.fit_normalisation(every)
    every = arrays.standardise(every, transform, fitted_on=fitted_on)
    shape = {"n_channels": len(source.channels), "epochs_per_day": every.epochs_per_day, "window_len": every.window_len}
    net = registry.MODELS.build(entry.key, **shape, **fit_params)
    extra = every.model_inputs()
    targets = fit_targets(every.index, class_names, positive_class)
    weights = person_weights(every.index[_PID].reset_index(drop=True), spec.weighting)
    watch = None
    if not trial_context.is_null(context):
        watch = {"fit": supervised.Watched(participant_ids=every.index[_PID].astype(str).to_numpy(), score=None)}
    # The schedule every outer round's select round ran -- over the rung's max_epochs, stopped at the chosen count --
    # on this round's own batches: the same rate at the same fraction of the same epoch, whichever round.
    try:
        rates = net.scheduled_rates(len(targets), max_epochs=max_epochs, n_epochs=int(epochs))
    except ValueError as error:
        raise ValueError(f"rung model {entry.key!r}: nested_cv's final round has no tuning fold and K outer rounds' "
                         f"learning-rate trajectories; it would replay the median of the outer rounds' rates, a "
                         f"rule settled but not built (a refit replays its one select round's): {error}") from error
    net.fit(extra.pop("values"), extra.pop("mask"), targets, weights, tune=None, selection=None, device=device,
            seed=spec.seed, max_epochs=int(epochs), **_array_classes(output_kind, class_names), progress=False,
            context=context, watch=watch, rates=rates, **extra)
    record = net.fit_record()
    record.pop("history", None)
    record["inputs"] = {k: v for k, v in every.record().items() if k != "normalisation"}
    record["normalisation"] = every.normalisation
    record["final"] = {"epochs": int(epochs), "n_units": int(len(rows)), "n_participants": int(rows[_PID].nunique())}
    return _RoundResult(output_kind=output_kind, select=select, chosen={**record, **chosen}, chosen_iteration=epochs,
                        model=net)


def _array_classes(output_kind: str, class_names: t.Sequence[str]) -> dict[str, list[int]]:
    """``fit``'s ``classes`` for a supervised array model: a classifier's class indices in the task's order (so
    ``predict_proba``'s columns are the task's classes), nothing for a regressor, which has no class."""
    return {"classes": list(range(len(class_names)))} if output_kind == "probability" else {}


def _index_of(hydrated, positions: np.ndarray, units: pd.DataFrame, columns: t.Sequence[str]) -> pd.DataFrame:
    """The index of the hydrated rows at ``positions`` with ``columns`` of ``units`` attached
    (``arrays.attach_targets``), without copying their arrays: what a part's scored rows are keyed by."""
    from riseup.models.data import arrays

    n = len(hydrated.index)
    light = dataclasses.replace(hydrated, values=np.empty((n, 0), dtype="float32"), mask=np.empty((n, 0), dtype=bool))
    return arrays.attach_targets(light.take(positions), units, columns=columns).index.reset_index(drop=True)


def fit(
    root: paths.StorePath,
    *,
    spec: runs.RunSpec,
    outer: int | str | None,
    parts: t.Mapping[str, t.Sequence],
    inputs: t.Any,
    units_fit: pd.DataFrame,
    units_tune: pd.DataFrame | None,
    units_predict: pd.DataFrame,
    class_names: t.Sequence[str],
    positive_class: str | None,
    search: dict | None = None,
    inner: t.Sequence[t.Mapping[str, t.Any]] | None = None,
    refit: bool = False,
    target: dict | None = None,
    device: str = "auto",
    sequence_max_gap_days: int | None = None,
    filesystem=None,
    byte_budget: int | None = None,
    force_full_read: bool = False,
    overwrite: bool = False,
    rescore: bool = False,
    command: str | None = None,
    selection_scorer: t.Callable[[t.Sequence[str]], tuple[t.Callable[..., dict], dict]] | None = None,
    memory_limit_bytes: int | None = None,
    context: trial_context.ContextFactory | None = None,
    tracked: t.Sequence[str] = (),
    threshold_policy: t.Mapping[str, t.Any] | None = None,
    round_threshold: t.Callable[..., float] | None = None,
    deadline: float | None = None,
    keep: t.Any = None,
    final: bool = False,
    given: t.Collection[str] | None = None,
    trial_spec: runs.RunSpec | None = None,
    trial_role: str | None = None,
    own_target: dict | None = None,
    target_kind: str = "classes",
    unit_aggregation: str | None = None,
) -> FitOutcome:
    """Fit one job -- one rung's outer round -- onto the run tree, skipping every round already complete.

    A **clustering** rung (a key-level model, ``ModelSpec.level`` ``"key"``)
    runs :func:`_fit_cluster_job`: its units pooled to one row per scoring key,
    fitted with no target (``units_fit`` must carry none, ``units_tune``
    keeps its target for the scorer alone), unweighted.

    Parameters
    ----------
    root : Path or str
        The dataset root; the rounds go under ``<root>/runs/``.
    spec : RunSpec
        The rung's base spec (:func:`plan_fit`): its task, learner and
        setting levels, its seed, and what a select round's fit reads of its
        selection data (``selection``).
    outer : int or str or None
        The outer round's label (``o<k>``; ``single_split``'s is 0).
    parts : mapping
        The readable parts of the outer round, ``{"fit": [...], "select":
        [...], "evaluate": [...]}``: part numbers, or ``single_split``'s subset
        names. Recorded in each round's manifest, hashed nowhere.
    inputs : TableInputs or ArraySource
        A table model's assembled table (over at least these units), or an
        array model's channels.
    units_fit, units_tune, units_predict : pandas.DataFrame
        Unmatched units of the fit parts and the select part (``None`` under
        ``inner: "cv"``, whose inner rounds split ``units_fit``), with their
        targets (``tasks.units.UNITS_COLUMNS``), and of the evaluate part with
        its **observation columns only** (``tasks.units.OBSERVATION_COLUMNS``):
        a fit never receives the targets of the rows it predicts,
        by construction rather than by how the code happens to be
        written. Each is a ``.loc[mask]`` slice of one units table, its index
        the rows' positions in that table: the order rows reach a model
        (module docstring).
    class_names, positive_class
        The task spec's classes, in order, and its positive class (binary).
    search : dict, optional
        The rung's checked search (``models.search.check_search``): its
        candidates are the trials, run and chosen among by the search service
        (``models.search.run_search``), a table or an array model's alike.
        ``None``: one trial, the rung's own setting.
    inner : sequence of mapping, optional
        ``inner: "cv"``'s inner rounds, ``[{"fit": [...], "tune": j}, ...]``
        over the fit parts; the refit then runs on every fit part.
    refit : bool
        Refit the chosen setting on the fit and select parts (``single_split``,
        ``inner: "holdout"``); ``False`` lets the chosen select round's model
        predict the evaluate part.
    target : dict, optional
        The experiment's ``selection`` (``{"metric", "level"}``): what a
        search ranks its trials by, through ``selection_scorer``, and the
        target every select and inner round's ``metrics.json`` holds.
    device : str
        For an array model (``train/device.py``); a table model ignores it.
    sequence_max_gap_days : int, optional
        A sequence model's gap budget for its coverage blocks (the level in
        ``spec`` records it too).
    filesystem, byte_budget, force_full_read
        As for every priced read.
    overwrite : bool
        Refit complete rounds rather than skipping them.
    rescore : bool
        Fit nothing: a round that is not complete raises :class:`FitRequired`.
    command : str, optional
        Recorded in each manifest and run marker.
    selection_scorer : callable, optional
        ``selection_scorer(names) -> (fn, directions)``, lent by
        ``riseup.experiments`` (``models`` imports nothing from ``analysis``):
        ``fn(rows, *, threshold=None) -> {name: value}`` scores a part's rows by
        ``riseup.analysis.selection.score`` at the experiment's selection
        level, ``directions`` says ``"max"`` or ``"min"`` per name (from the
        metric registry). What every select and inner round's ``metrics.json``
        is computed with, what a table model's search ranks its trials by, what
        an array model stops early on and reports per epoch. ``None``: nothing
        is scored (no ``metrics.json``, no search). A table model's early
        stopping uses its own validation loss and ignores it.
    memory_limit_bytes : int, optional
        An array model's memory ceiling for its hydrated arrays
        (``data/arrays.price_memory``); ``None`` is ``arrays.MEMORY_LIMIT_BYTES``.
        A property of the machine, not of the fit: hashed nowhere.
    context : ContextFactory, optional
        The trial contexts' factory (``train/context.py``): each round this
        job fits gets the context it makes with the round's directory and
        labels (:func:`round_labels`). ``None``: every round the null context.
    tracked : sequence of str
        The experiment's ``metrics.report``: the metrics every select and
        inner round records on its selection data beside the target, and an
        array model reports per epoch on each set.
    threshold_policy : mapping, optional
        The experiment's declared threshold policy: a threshold metric is
        computed per round only under ``fixed`` or ``train_prevalence``.
    round_threshold : callable, optional
        ``(fit_units, tune_rows) -> threshold``, lent by ``riseup.experiments``:
        under ``train_prevalence``, the positive share among a round's fit
        units at the task's level (``analysis.thresholds``), which the fit knows.
    deadline : float, optional
        A ``time.monotonic()`` instant past which a search starts no trial
        (``--search-hours``): the search pauses, its record says
        so, and :class:`~riseup.models.search.SearchPaused` is raised.
    keep : kept.KeepPlan, optional
        What the job keeps: its deployable model, its scoring model
        (``scoring``: the refit, or the chosen select round without a refit,
        with no ``kept.json``), and its select rounds' weights under
        ``top_k`` or ``all``. ``None`` keeps nothing. A clustering job keeps
        its deployable model and select weights only.
    final : bool
        ``nested_cv``'s final round by its inner scheme (a table
        model): ``inner`` runs over every part, and the chosen setting's fit
        of every row is the round of role ``final``, predicting nothing.
        Under ``inner: "holdout"`` with a ``bayes`` search, ``inner`` is the
        outer rounds' (fit, select) parts and ``trial_role`` ``"select"``:
        each trial fitted *K* times. Without a ``bayes`` search, the
        final round under ``inner: "holdout"`` is :func:`fit_final`'s.
    trial_spec, trial_role
        The base the trial rounds are hashed from (the outer rounds' own, so a
        final search shares their fits) and their role; ``spec`` and the job's
        own role by default.
    own_target : dict, optional
        A clustering rung's own label-free criterion (its ``selection``):
        what its search ranks trials by in place of
        ``target``, which every round records beside it for the overall choice.
    target_kind : str
        The task's target kind (``classes``, or ``none`` without a labelling):
        the columns a clustering round's selection rows carry.
    unit_aggregation : str, optional
        The experiment's ``level_aggregation.units``. The scoring configuration
        holds it under a vote only (``runs.metrics_scoring``), so a vote's
        selection scores and search records are never a mean's.

    Returns
    -------
    FitOutcome

    Raises
    ------
    ValueError
        ``units_predict`` carrying a target column, a model unavailable here, a
        weighted fit of a model that takes no weights, or a model asking for
        selection data this job lacks.
    run_marker.RunInProgress
        A live process is fitting one of the job's rounds.
    FitRequired
        ``rescore`` met a round that is not complete.
    search.SearchPaused
        The deadline fell during the job's search.
    search.SearchOutOfMemory
        A trial of the job's search ran out of memory: the search is paused at that trial, and the same command
        continues it.
    NotChosen
        No setting of the job could be scored on its selection data, or its one setting could not be fitted: the
        rung has no model in this round.
    """
    from riseup.models.tasks import units as task_units

    held = task_units.target_columns_in(units_predict)
    if held:
        raise ValueError(f"units_predict carries target column(s) {held}: a fit is handed the predicted units' "
                         "observation columns only (tasks.units.OBSERVATION_COLUMNS)")
    if spec.verb != "fit" or spec.role is not None:
        raise ValueError("fit takes a rung's base spec (plan_fit): verb 'fit', no role")
    key = spec.model["key"]
    entry = registry.MODELS.get(key)
    available, reason = registry.MODELS.availability(key)
    if not available:
        raise ValueError(f"model {key!r} is unavailable: {reason}")
    params = open_count_defaults(key, {k: v for k, v in spec.model.items() if k != "key"}, given)
    level = (spec.level or "unit").split(":", 1)[0]
    is_table = entry.spec is not None and entry.spec.input_kind == "table"
    unlabelled = not task_units.target_columns_in(units_fit)
    if unlabelled and (entry.spec is None or entry.spec.needs_labels):
        raise ValueError(f"model {key!r} reads labels, and the units it is fitted on carry no target column: a task "
                         "whose fit reads no labels names label-free models only")
    clustering = entry.spec is not None and entry.spec.level == "key"
    if unlabelled and target and not clustering:
        raise ValueError("the units carry no target, so their selection data cannot be scored: a task whose fit "
                         "reads no labels chooses by no label but a clustering task's")
    n_unscorable = {}
    if is_table and hasattr(inputs, "scorable"):
        # A unit a required source has no row for (an embedding) is left out of the
        # fit and gets no prediction; the scored rows carry it as unscored.
        def scorable_only(units, name):
            if units is None:
                return None
            ok = inputs.scorable(units)
            n_unscorable[name] = int((~ok).sum())
            return units.loc[ok] if not ok.all() else units

        units_fit, units_tune, units_predict = (scorable_only(units_fit, "fit"), scorable_only(units_tune, "tune"),
                                                scorable_only(units_predict, "predict"))
    rounds_kw = dict(root=root, overwrite=overwrite, rescore=rescore, command=command, filesystem=filesystem,
                     n_unscorable=n_unscorable, context_factory=context)
    task_spec = (spec.task or {}).get("spec") or {}
    scoring = _Scoring(scorer=selection_scorer, target=dict(target) if target else None, tracked=tuple(tracked),
                       threshold_policy=dict(threshold_policy) if threshold_policy else None,
                       round_threshold=round_threshold, class_names=tuple(class_names), positive_class=positive_class,
                       task_level=task_spec.get("level"), filesystem=filesystem, aggregation=unit_aggregation)
    if clustering:
        if spec.weighting != "none":
            raise ValueError(f"model {key!r} takes no sample weights; refused for a weighted fit (a clustering rung "
                             "counts each scoring key once: weighting 'none')")
        own = scoring
        if own_target is not None:
            # The rung's own label-free criterion chooses its setting; the experiment's is recorded beside it.
            # It reads at the experiment's selection level (a key-level model's: person).
            own = dataclasses.replace(scoring, target={"level": (target or {}).get("level", "participant"),
                                                       **dict(own_target)})
        return _fit_cluster_job(key, params, spec, search=search, inner=inner, refit=refit, outer=outer, parts=parts,
                                inputs=inputs, units_fit=units_fit, units_tune=units_tune,
                                units_predict=units_predict, scoring=own, overall=scoring, deadline=deadline,
                                rounds_kw=rounds_kw, target_kind=target_kind, keep=keep, final=final,
                                trial_spec=trial_spec, trial_role=trial_role)
    if is_table:
        model = registry.MODELS.build(key, **params)
        if spec.weighting != "none" and not model.accepts_weights:
            raise ValueError(
                f"model {key!r} takes no sample weights, so it cannot be fitted with weighting "
                f"{spec.weighting!r}; use weighting 'none' for it, or another model")
        return _fit_table_job(key, params, spec, search=search, inner=inner, refit=refit, outer=outer, parts=parts,
                              inputs=inputs, units_fit=units_fit, units_tune=units_tune, units_predict=units_predict,
                              class_names=class_names, positive_class=positive_class, scoring=scoring,
                              deadline=deadline, rounds_kw=rounds_kw, keep=keep, final=final, trial_spec=trial_spec,
                              trial_role=trial_role)
    if final:
        raise ValueError(f"model {key!r} is an array model: nested_cv's final round by a search fitted K times (bayes) "
                         "is built for table models only")
    if inner:
        raise ValueError(f"model {key!r} is an array model: inner rounds (inner \"cv\") are built for table models "
                         "only")
    if entry.spec is not None and entry.spec.accepts_weights is False and spec.weighting != "none":
        raise ValueError(f"model {key!r} takes no sample weights; refused for a weighted fit")
    return _fit_array_job(entry, dict(params), spec, inputs, search=search, refit=refit, outer=outer, parts=parts,
                          units_fit=units_fit, units_tune=units_tune, units_predict=units_predict,
                          class_names=class_names, positive_class=positive_class, device=device, level=level,
                          sequence_max_gap_days=sequence_max_gap_days, byte_budget=byte_budget,
                          force_full_read=force_full_read, scoring=scoring,
                          memory_limit_bytes=memory_limit_bytes, deadline=deadline, rounds_kw=rounds_kw, keep=keep)
