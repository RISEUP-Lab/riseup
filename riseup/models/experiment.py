"""The experiment: every rung, every round, one units table, one hand-over to ``analysis``.

An **experiment** answers one task spec's question with several models side by
side, on the same people, so their results can be compared. It is a JSON file
-- the **experiment spec** -- naming the task spec, the **protocol** (which
rounds), the **rungs** (each a model plus the inputs it reads), the weighting,
the aggregation, the metrics and the bootstrap::

    {
      "task": "specs/tasks/my_task.json",
      "protocol": "nested_cv",
      "inner": "holdout",
      "weighting": "per_person",
      "level_aggregation": {"units": "mean_probability", "blocks": "length_weighted"},
      "rungs": {
        "dummy":       {"model": "dummy_random", "seeds": [0, 1, 2], "sources": []},
        "missingness": {"model": "hgb", "params": {...}, "sources": ["window_qc:E3600_L7_S7_steps"]},
        "demographics": {"model": "hgb", "params": {...},
                         "sources": ["demographics[birth_year=year_of_birth,sex=sex_at_birth]"]},
        ...
      },
      "selection": {"metric": "auroc", "level": "person"},
      "metrics": {"report": ["auroc", "auprc", "brier"], "threshold_policy": null},
      "bootstrap": {"n": 1000, "seed": 0},
      "seed": 0
    }

What happens, in order
----------------------
1. **The units, twice** (``tasks.support.build_task``): the task spec with
   ``matched`` false gives every eligible unit, which every model is fitted on
   and predicts; when the spec asks for the matched sets, the spec as given
   gives each unit's set membership, which only the scoring reads. So a matched
   and an unmatched result come from the same fit runs.
2. **The rounds** (:func:`rounds_for`). A
   **round** is one fit and what it scores: the people it is fitted on, chosen
   on and scored on. A **part** is one of the *K* equal pieces of ``pretrain_held_out`` (the
   split's ``task_fold``; *outer fold* in older pages), read from the split,
   never given. The four protocols (:data:`PROTOCOLS`):

   - ``single_split`` -- one round, read from the units' **task sets**
     rather than their parts: every setting fitted on ``task_fit`` and scored
     on ``task_select`` (a search, early stopping), the chosen setting refitted
     on both at the chosen iteration count (the spec's ``refit``, true by
     default and written into the spec before it is hashed; false under a
     ``tuned`` threshold, when the chosen select model scores
     ``task_evaluate`` itself), and ``task_evaluate`` scored once. Every rung
     is scored on ``task_select`` before its refit, whether or not it chooses,
     so the outcome holds both sides (:class:`ScoredSubset`).
     Refused at planning, ``--dry-run`` included: a split without subsets, and
     a subset missing a class. A split drawn from fractions
     alone (no parts) runs here and nowhere else.
   - ``nested_cv`` with ``inner: "holdout"`` (*K* ≥ 3) -- outer round *k*
     evaluates part *k*, selects on part (*k* + 1) mod *K* and fits on the
     other *K* − 2; then exactly as ``single_split``: scored on the select part
     before the refit, refitted on the fit and select parts at the chosen
     iteration count, the evaluate part scored. A rung with nothing to choose
     is fitted, scored and refitted the same way, and its refit is the
     fit of the *K* − 1 parts the retired ``cv`` protocol's round made.
   - ``nested_cv`` with ``inner: "cv"`` (*K* ≥ 3) -- outer round *k* evaluates
     part *k*; **inner rounds** over the other *K* − 1 parts, each selecting
     on one and fitting on the rest, a setting's score its mean over them; the
     chosen setting refitted on all *K* − 1 at the median of the inner rounds'
     chosen iteration counts, rounded half up. Every table rung runs its inner
     rounds; an array rung is refused here: its inner rounds are not
     built (it is fitted and searched under ``inner: "holdout"`` and
     ``single_split``).
   - ``nested_cv``'s **final round** -- the procedure run once
     more on all of ``pretrain_held_out``, once every outer round is fitted: under ``inner:
     "holdout"`` the setting with the best mean selection score over the *K*
     outer rounds (``fit.fit_final``; under ``bayes``, one more search whose
     trials are the outer rounds' select rounds), under ``inner: "cv"`` the
     inner scheme over every part; fitted on every part, scoring nothing: the
     kept model, whose expected performance is the outer rounds' pooled result,
     each round's own choice pooled (it has no untouched data of its own;
     ``record["final_round"]``): the rung's own row in leaderboard (b) for its
     kept model, the procedure row ``overall_choice@rounds`` for the overall
     choice (``analysis.leaderboard.OVERALL_RUNG``).
   - ``descriptive`` -- a clustering task's alone: one round per rung, fitted
     on everyone the task reads and assigning them, nothing chosen and nothing
     held out (``fit.fit_describe``; :data:`DESCRIPTIVE_MARK`).
   - ``apply`` -- no fit: each rung names a kept model (``{"kept":
     "<analysis_id>/<rung>"}`` or a kept round's directory) that scores the
     units, built without a label file or a split (``models.apply``;
     :func:`_plan_apply`, :func:`_run_apply`). On the cohort its model was
     kept on, a rung is scored only over the people that model's experiment
     held out for evaluation (``models.apply.whom_scored``).

   ``holdout``, ``cv``, ``cv_tuned`` and ``nested`` are retired and refused,
   each naming its replacement (:data:`RETIRED_PROTOCOLS`).
3. **The inputs**: a table rung's sources are assembled once for every unit
   (``data/tabular.assemble``); an array rung names its epoch channels.
4. **Each (rung, round) is one fit run** (``models/fit.py``), skipped when
   already complete, so a crashed experiment resumes where it died.
5. **The scored rows** (``models.schema.SCORED_ROW_COLUMNS``): each round's predictions
   joined to the predicted fold's units, once for the unmatched reading and,
   when matched, once per set membership for each **matched reading** the
   spec's ``matched_scoring`` asks for (:func:`matched_reading_units`:
   ``matched``, each member over the case's period; ``matched_common``,
   each set trimmed to the range of dates all its members cover; absent means
   ``matched`` alone). Each row carries its unit's key (``session_id``,
   ``window_start``, ``window_end``) and, when the task's label file
   groups sessions into occasions, its ``occasion_id``, and the rows are
   reduced to one per scoring key -- the task's ``level``, a person, a session
   or an occasion -- (per set) as
   soon as each round is read (``riseup.experiments`` hands in
   ``riseup.analysis.aggregate`` as ``reduce_rows``), so the long unit-level table is never held for a whole
   experiment. **A fit never receives the targets of the rows it predicts**:
   it is handed the predicted fold's observation columns
   only, and the table inputs are assembled over observation columns. Beside
   the rows, every reading's units with their calendar inputs
   (:func:`calendar_table`; the unmatched reading always, for a task with a
   positive class), which ``riseup.analysis.balance`` describes.
6. **The hand-over**, by ``riseup.experiments`` (the package above
   ``models`` and ``analysis``, since ``models`` imports nothing from
   ``analysis``): the scored rows and the
   thresholds go to ``riseup.analysis.experiment.evaluate``, and the
   experiment record to ``analysis/<analysis_id>/`` through
   ``riseup.analysis.io.results``. ``models`` computes no metric.

Identity: the question, not the path
------------------------------------
The record's ``spec`` -- inside the experiment's identity
(``analysis.io.results.IDENTITY_FIELDS``) -- holds the task spec's content
(``task_spec``, ``TaskSpec.to_dict``), never where it was read from: moving or
renaming the task file, or editing ``description``, leaves the ``analysis_id``
as it was. Where it came from is recorded beside it, outside the identity, as
``spec_source``: the ``task`` field as written (a path, or the inline spec),
the ``description``, and ``task_preset``, the preset the task spec named
(``ExperimentSpec.source``). ``selection.level`` is recorded as written.

Rungs with seeds
----------------
A rung with ``"seeds": [0, 1, 2]`` is three rungs, ``dummy@seed0`` …
``dummy@seed2``, each its own fit runs; without ``seeds`` a rung takes the
experiment's ``seed``.

Selection
---------
``selection`` (``{"metric", "level"}``) is **required** under ``single_split``
and ``nested_cv``: they always choose, at least among learners
(the overall choice), so the target has no default; it is
refused under ``apply``, which chooses nothing. ``choose_among`` optionally
narrows the overall choice to the rungs it names (a control refused in
it), recorded only when set.

Thresholds
----------
A ``threshold_policy`` decides where a threshold metric (sensitivity at a
threshold, …) cuts (``analysis.thresholds``). ``fixed`` states a value.
``train_prevalence`` (the positive share of the **people** the round's
scoring model was fitted on: the fit parts, or under ``single_split``
``task_fit`` for ``task_select``'s numbers and ``task_fit`` + ``task_select``
for the refit model's) and ``tuned`` (chosen on the selection data's
predictions) are computed per (rung, round) by the lent ``round_threshold``
and handed over as the thresholds table (``models.schema.THRESHOLD_COLUMNS``).
A round writes its selection data's predictions beside its scored part's,
for this; under ``inner: "cv"`` they are the chosen setting's inner rounds'
out-of-fold predictions, pooled, which cover the round's fit parts -- so the
threshold, chosen on inner models, is applied to the refit, and is approximate.
A ``tuned`` threshold under
``nested_cv`` with ``inner: "holdout"`` is **refused**: its
rounds would keep their chosen select model unrefitted while the final
round's model is a refit, so the rounds would validate another procedure than
the one kept; ``inner: "cv"`` takes it.

Search
------
A rung may carry a ``search`` -- a search file in W&B's ``parameters`` syntax,
inline or the path of a YAML or JSON file read beside the spec, and recorded
(and hashed) in its normalised form (``models/search.py``): candidate settings of
its hyperparameters, tried inside each round on the round's selection data,
which it never scores, and ranked by the experiment's ``selection`` metric.
Under ``single_split`` and
``inner: "holdout"`` a trial is fitted on the fit parts (``task_fit``) and
scored on the select part (``task_select``), and the chosen setting is
refitted on both at the iteration count chosen there; under
``inner: "cv"`` a trial's score is its mean over the *K* − 1 inner rounds, and
the chosen setting is refitted on all *K* − 1 parts, running for the median
of the inner rounds' chosen iteration counts where early stopping is on.
Trials tied at the best score are drawn among with the rung's seed and
flagged (``search.choose``). Refused: a search on
``dummy_random`` (nothing to search), a ``bayes`` search on an array rung
under ``nested_cv`` (its final round's search is built for table rungs), a
network under ``nested_cv`` whose scheduler follows the tuning score
(``registry.SCORE_SCHEDULERS``, fixed or drawn: its final round, fitted with no
tuning data, would replay the median of the outer rounds' rates, a rule settled
but not built), and at the spec's top level (a space is a model's).

What early stopping watches
---------------------------
An array rung (a network) stops early on its round's selection data, after
``patience`` epochs without improvement. Its ``early_stopping_on``
(:data:`EARLY_STOPPING_ON`) says on what: ``"selection"`` (the default) the
experiment's selection metric, ``"loss"`` the loss on those people, as a
table rung stopping early does. Either way only the selection data are read
(only the selection data choose). :func:`_round_selection` is
the one definition of what a select round's fit reads, so the round's record
and hash say which it was (``{"by": "validation_loss"}`` for ``"loss"``);
``"selection"`` is recorded nowhere, so no earlier spec's id moves. Refused
on any other rung (a table model stopping early stops on its own loss).

Kept models
-----------
Each rung keeps its deployable model in its round of the run tree -- under
``single_split`` the refit (the chosen select round's model when ``refit`` is
false), under ``nested_cv`` the final round; the first listed seed's
replicate; no permutation control -- with ``kept.json``, its record of
purpose (``models.kept``); a rung's ``keep_weights``
(``"chosen"``, the default; ``"top_k"`` with ``top_k``; ``"all"``) keeps its
select rounds' weights too. With ``--keep-scoring-models``
(:attr:`ExperimentOptions.keep_scoring_models`, in no identity) each job also
keeps its **scoring model**, the model it scores on the people it holds out
(:func:`keeps_scoring`: under ``nested_cv`` each outer round's refit, under
``single_split`` a permutation control's), with no ``kept.json`` and claimed
by a scoring record (``models.kept.write_scoring_records``); refused under
``descriptive`` and ``apply``. :func:`weights_estimate` estimates what the
experiment keeps at planning, refused above ``--weights-budget-gib``.

Covariate sets
--------------
A rung may read **covariates** -- dated facts from outside the wearable record,
supplied at the root (``preprocessing.tables.covariates``) -- through a source
``covariates:<set>``, where ``<set>`` is declared in the spec's
``covariate_sets``::

    "covariate_sets": {
      "clinical": {"inputs": {"weight": 500, "event_a": null, ...}},
      "contacts": {"inputs": {"contact_day": 100}, "exempt": ["contact_day"],
                   "reason": "measures how far contacts alone separate the classes"}
    }

``inputs`` maps each covariate to how old a value may be, in days (``null``:
any age, and what an event takes); it changes what a value means, so it has no
default. **The set lists what it wants; the task decides what it may have.**
The spec is checked on its own at load (every set read by some rung, checked on
the whole spec before a ``--rungs`` subset; **one set per rung**, so an exemption
can never ride beside a non-exempt set; a source naming no declared set; an
exemption with no ``reason``; a task, or a report group, without ``defined_by``
under a covariates rung) and against the root's dictionary at planning
(``covariates.check_inputs``, then the leakage rule ``covariates.check_set``
with the task's ``defined_by``), before anything is fitted. A ``--rungs`` subset
drops from the recorded spec every set its rungs do not read, so its record
matches a spec written without them.

**A permuted set is a null reference** (``"permute": "persons"``):
each of the task's people
reads another's covariate record, at their own units' dates, so the inputs keep
their kinds, their missingness and their constancy within a person while their
link to the label is broken. A rung reading one measures what person-constant
inputs cost a model with nothing to learn from them (pseudo-replication);
the rung's
``seed`` draws the permutation (:func:`permute_persons`), so ``"seeds"`` gives
several draws. Its block is read per rung, after the shared assembly
(:func:`run_experiment`), so two sets of the same names never share a column.

The permutation control
-----------------------
A rung with ``"permute_targets": "persons"``
is fitted and scored on **each person's class permuted**
among the people of the same outer part (``nested_cv``) or task set
(``single_split``), drawn once with the rung's seed and the same in every
round (:func:`permute_targets`; ``"seeds"`` gives several draws): a person
keeps one class across their units, every part its number of people per class
(at ``session`` or ``occasion`` level its number of sessions or occasions per
class moves, since each person carries their own count to the class they
take), so every round stays scorable, and the labels carry nothing: **its
expected AUROC is 0.5**. The seed is also the model's ``random_state``, as
every rung's seed is: ``hgb`` draws no validation split from it (its early
stopping reads the tuning fold, or is off), but above 200,000 fit rows
scikit-learn subsamples rows to set its bins, so there the seed moves the fit
too. Each draw then varies the permutation and the fit together, which does
not bias the null. Each seed is one **draw** (one
permutation), and the twin is read on the **mean of its draws**
(``riseup.analysis.permutation.read_draws``): flagged when the mean is further
from 0.5 than a two-sided Student's t test allows, on the draws' own spread,
at 5 % over the experiment's control readings: each of its *m* readings (every
control on every scored subset) at 5 % / *m*
(``riseup.analysis.permutation.read_family``). Above chance points at a leak:
a person on both sides of the fit/score boundary, or the units' targets
reaching the inputs after the units were built. (It cannot see true labels baked into a feature store: its targets
are not the true ones.) Below chance points at a defect, such as a flipped
label. Fewer than 20 draws are read and marked weak; one draw is not read. One
draw's people-resampling interval is not the reading, because under chance it
is too narrow: each fold's permuted labels are also part of every other fold's
training data (*reciprocity*), so the folds' AUROCs move together and the mean
over folds spreads wider than the interval says; the draws' own spread carries
that. The same draws give the original rung's permutation p-value, (k + 1) /
(B + 1) (``riseup.analysis.permutation.permutation_p_value``), the original being
the rung the twin copies (:func:`control_originals`). Any rung gets a twin by
copying it and adding the field (``classical_permuted``). Where someone's class
varies across their scoring keys (kept, with a warning, at ``session`` or
``occasion`` level), each person takes a donor's classes instead
(:func:`permute_targets`). Its matched
readings are not computed (permuting breaks the case and control roles;
reported not applicable). The field enters the rung's run spec only when set,
so no existing run id moves and a twin never shares a fit run with its
original. The record lists the twins as **controls**, with their draws and
originals; ``riseup.experiments`` records each control's reading (the control
sits beside the reference rungs, never chosen), flags one off chance without
refusing anything, and records the originals' p-values. A control keeps no
model, so under ``nested_cv`` it has no final round, whose one product is the
kept model: its jobs, its fits and its record entries are its outer rounds'.

**No person on both sides.** Before each outer round is fitted,
:func:`_check_round_people` checks that no participant is both among the units
it fits or chooses on and among those it scores, and refuses otherwise: the
split guarantees it, this checks it with certainty, and the twin is the second
line of defence, not the only one.

**Not applicable**: for a rung reading covariates, a report group whose
``defined_by``, with the task's, meets any covariate's ``derived_from``
(``covariates.set_conflicts``, exempt names included) is reported not
applicable for that rung (``plan.not_applicable``; ``riseup.analysis.experiment``
writes the row).

Tracking: every round fitted records what its fit reports (``history.parquet``,
TensorBoard events) through the context factory ``riseup.experiments`` hands
:func:`run_experiment`, and with ``ExperimentOptions.wandb`` its W&B run
(``train/logging/recording.py``).
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import pathlib
import time
import typing as t
import warnings

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from riseup.models import fit as fit_verb
from riseup.models import registry, schema
from riseup.models import search as search_mod
from riseup.models.data import domain as domain_mod
from riseup.models.data import tabular
from riseup.models.io import runs
from riseup.models.tasks import presets
from riseup.models.tasks import spec as task_spec
from riseup.models.tasks import support
from riseup.models.tasks import units as task_units
from riseup.preprocessing import schema as pre_schema
from riseup.preprocessing.io import budget, canonical, paths
from riseup.preprocessing.io import features as features_io
from riseup.preprocessing.outcomes import splits as split_rules
from riseup.preprocessing.windowing import dense

__all__ = [
    "BLOCK_AGGREGATIONS",
    "BudgetRefused",
    "CALENDAR_TABLE_KEY",
    "COVARIATE_PREFIX",
    "CovariateSet",
    "DEFAULT_EARLY_STOPPING_ON",
    "EARLY_STOPPING_ON",
    "EMBED_COMMAND",
    "FITTED_INPUT_INNER_CV",
    "FITTED_INPUT_NESTED_BAYES",
    "FITTED_INPUT_REFUSALS",
    "fitted_input_refusal",
    "recorded_inputs",
    "EmbeddingSet",
    "FINAL_ROUND",
    "INNERS",
    "KeptRung",
    "MATCHED_DATES",
    "MATCHED_READING",
    "NOT_APPLICABLE_REASON",
    "PERMUTATIONS",
    "ScoredSubset",
    "ExperimentError",
    "ExperimentOptions",
    "ExperimentOutcome",
    "ExperimentPlan",
    "ExperimentSpec",
    "PROTOCOLS",
    "RETIRED_PROTOCOLS",
    "Rung",
    "SINGLE_SPLIT_SUBSETS",
    "THRESHOLD_POLICIES",
    "apply_overrides",
    "apply_scoring",
    "calendar_table",
    "control_originals",
    "demographics_target_columns",
    "load_experiment",
    "matched_reading_units",
    "NightSetLimits",
    "night_set_limits",
    "TARGET_PERMUTATIONS",
    "permute_persons",
    "permute_targets",
    "plan_experiment",
    "rounds_for",
    "run_experiment",
    "scored_rows_for_round",
    "weights_estimate",
    "identity_fields",
    "keeps_scoring",
    "scoring_jobs",
    "scoring_rounds_to_fit",
    "several_states_record",
    "PERSON_DONORS",
    "array_bytes",
    "embed_command",
    "embedding_plans",
    "METRICS_FIELDS",
    "array_round_units",
    "check_calibration_folds",
    "check_device",
    "fit_units",
    "network_rungs",
]

#: The four protocols (module docstring).
PROTOCOLS: tuple[str, ...] = ("single_split", "nested_cv", "descriptive", "apply")

#: How ``nested_cv`` chooses inside each outer round: on one select part, or by an inner cross-validation.
INNERS: tuple[str, ...] = ("holdout", "cv")

#: The retired protocols and what replaces each: refused, naming the replacement.
RETIRED_PROTOCOLS: dict[str, tuple[str, str | None]] = {
    "holdout": ("single_split", None),
    "cv": ("nested_cv", "holdout"),
    "cv_tuned": ("nested_cv", "holdout"),
    "nested": ("nested_cv", "cv"),
}

#: Why a design refuses a rung reading an embedding set whose embedder fits its input on people
#: (``foundation.base.Embedder.FITTED_INPUT``): the answers of :func:`fitted_input_refusal`.
FITTED_INPUT_INNER_CV: str = "inner_cv"
FITTED_INPUT_NESTED_BAYES: str = "nested_bayes"
FITTED_INPUT_REFUSALS: tuple[str, ...] = (FITTED_INPUT_INNER_CV, FITTED_INPUT_NESTED_BAYES)


def fitted_input_refusal(fitted_input: str | None, *, protocol: str | None, inner: str | None,
                         search_method: str | None) -> str | None:
    """Why a rung reading an embedding set whose embedder declares ``fitted_input`` cannot run under this design, or
    ``None`` when it can: the one rule, by which :func:`load_experiment` refuses such a rung and the Models tab lists
    such a model as not offered (a job's statistics are fitted on its fit people only, never
    on people any choice in the job is made on). **Pure**: no root, no spec, no class imported.

    - :data:`FITTED_INPUT_INNER_CV`: ``nested_cv`` with ``inner: "cv"``, where every training person is a selection
      person in some inner round;
    - :data:`FITTED_INPUT_NESTED_BAYES`: ``nested_cv`` with a ``bayes`` search, whose final round is one more search
      whose every trial refits an outer round's select round on the final round's inputs, whose statistics were fitted
      on every part, that round's select part included. A grid or random search reads the final
      setting from the outer rounds' trials, and ``single_split`` has no final round, so neither is refused.

    ``fitted_input`` is the embedder's ``FITTED_INPUT`` (``None``: nothing fitted on people, never refused);
    ``search_method`` the rung's search method, ``None`` for a rung not searched.
    """
    if fitted_input is None or protocol != "nested_cv":
        return None
    if inner == "cv":
        return FITTED_INPUT_INNER_CV
    if search_method == "bayes":
        return FITTED_INPUT_NESTED_BAYES
    return None


#: ``single_split``'s round: the task sets it fits on, selects on and evaluates, by role -- the outcome contract's
#: own names (``splits.TASK_SET_SHORT_NAMES``).
SINGLE_SPLIT_SUBSETS: dict[str, str] = split_rules.TASK_SET_SHORT_NAMES

#: The ``outer`` of ``nested_cv``'s final round: fitted on every part, scored on nothing. An alias
#: of ``runs.FINAL``, the one definition of "final" (the run tree's label, which ``fit`` and the leaderboards read).
FINAL_ROUND: str = runs.FINAL

#: The threshold policies.
THRESHOLD_POLICIES: tuple[str, ...] = schema.THRESHOLD_POLICIES

#: How a matched set is scored:
#: ``case_period`` -- each member over the case's period (the
#: ``matched`` reading); ``common`` -- each set trimmed to the range of dates
#: every member covers (``tasks.units.common_dates``, the ``matched_common``
#: reading). The spec's ``matched_scoring.dates`` names one or two, the first
#: primary; absent means ``case_period`` alone.
MATCHED_DATES: tuple[str, ...] = ("case_period", "common")

#: The reading each rule's scores are reported under (named by rule, always).
MATCHED_READING: dict[str, str] = {"case_period": "matched", "common": "matched_common"}

#: How a sequence model's person score combines the person's blocks (``level_aggregation.blocks``):
#: ``length_weighted`` -- the mean over blocks weighted by each block's number of
#: units, so a long block is more evidence than a short one and a person's score
#: is on the footing of a unit-level model's (the mean over all their units);
#: ``mean`` -- every block counts once, whatever its length.
BLOCK_AGGREGATIONS: tuple[str, ...] = ("length_weighted", "mean")

#: The gap budget a sequence model's blocks are cut with unless the spec says
#: otherwise: the DL path's, not the unit grid's 1 day,
#: which would fragment a year of everyday wear into short runs. Always recorded.
DEFAULT_SEQUENCE_MAX_GAP_DAYS: int = 7

#: The novelty experiment's field stating the detector's quiet period *R* in days (after an alarm no other fires
#: for *R* days; part of the detector, so it stays at its length under every labelling the detector is read on):
#: required, and never the labelling's hot window.
QUIET_PERIOD_FIELD: str = "quiet_period_days"
#: The novelty experiment's optional field naming its **main detector**, by the name ``models.novelty.experiment.
#: detectors`` gives it: the one whose verdict at the strict budget is the study's conclusion
#: (``analysis.novelty.measures``, ``warns``). It chooses nothing and is in no round's id; it is in the experiment's
#: identity when given, since it is what the experiment concludes from.
MAIN_DETECTOR_FIELD: str = "main_detector"
#: The novelty experiment's optional field naming the groups its main detector's results are described in, on the
#: evaluation set (``analysis.novelty.measures.by_start_group``): each grouping one participants column, with the values
#: that make its groups or the ages that cut its bands (:func:`_start_groups`). It chooses and concludes nothing and is
#: in no round's id; it is in the experiment's identity when given, so the groups are fixed before the evaluation set
#: is opened. Refused without a main detector: no other detector is described by group.
START_GROUPS_FIELD: str = "start_groups"
#: The keys of a grouping of :data:`START_GROUPS_FIELD`: one of these two forms.
_START_GROUP_FORMS: tuple[frozenset[str], ...] = (frozenset({"column", "groups"}),
                                                  frozenset({"column", "groups", "others"}),
                                                  frozenset({"column", "ages"}))
#: The novelty experiment's optional field naming how its main detector's controls are read apart by their care before
#: the start they are matched to, on the evaluation set (``analysis.novelty.measures.by_control_group``):
#: ``{<characteristic>: <rule>}``, characteristics of the split's table of its controls' care
#: (``preprocessing.outcomes.control_care``), each by a rule of ``control_care.RULES`` (:func:`_control_groups`). As
#: :data:`START_GROUPS_FIELD`: it chooses and concludes nothing, is in no round's id, is in the experiment's identity
#: only when given, and is refused without a main detector.
CONTROL_GROUPS_FIELD: str = "control_groups"
#: The novelty experiment's optional field naming the windows of its main detector's controls the alarms are read in
#: (``analysis.novelty.measures.by_control_windows``): a list of names of the split's table of its controls' windows
#: (``preprocessing.outcomes.control_windows``), which says how each is read (:func:`_control_windows`). As
#: :data:`CONTROL_GROUPS_FIELD`: it chooses and concludes nothing, is in no round's id, is in the experiment's identity
#: only when given, and is refused without a main detector. Unlike it, it is read on every set the run reads.
CONTROL_WINDOWS_FIELD: str = "control_windows"
_REQUIRED = ("task", "protocol", "weighting", "level_aggregation", "rungs", "metrics", "bootstrap", "seed")
_OPTIONAL = ("selection", "sequence_max_gap_days", "search", "description", "matched_scoring", "covariate_sets",
             "refit", "inner", "choose_among", "night_sets", "groupings", "budget", "alarm_grids",
             "direction", "readings", "day", "common_mode", "population_reference", "contrast", "embedding_sets",
             QUIET_PERIOD_FIELD, MAIN_DETECTOR_FIELD, START_GROUPS_FIELD, CONTROL_GROUPS_FIELD, CONTROL_WINDOWS_FIELD)
#: A novelty experiment's own fields: every one but ``readings``, ``main_detector``, ``start_groups``,
#: ``control_groups``, ``control_windows`` and ``common_mode`` required for a state task and refused for any other.
#: ``budget`` and ``alarm_grids`` (the alarm grids, each named by the rungs that read it, :func:`_check_alarm_grids`)
#: are the downstream grid, read off stored scores (in the experiment's identity and each rung's scoring configuration,
#: in no round's id), and so is
#: ``quiet_period_days``, the detector's quiet period *R* (no other alarm for that many days
#: after one), which ``models.novelty.experiment.plan`` reads in place of the labelling's hot window;
#: ``direction`` and ``day`` enter every round (a scorer setting; the learner's inputs);
#: ``readings`` choose nothing, and nor do ``main_detector`` (:func:`_check_main_detector`), ``start_groups``,
#: ``control_groups`` and ``control_windows``; ``common_mode`` defines the one term and enters the learner's inputs of
#: each rung whose ``common_mode`` switch is true, and nothing when absent (``models.novelty.common_mode``,
#: :func:`_check_common_mode`); ``population_reference``
#: is required exactly when a rung's model is the population comparator, and
#: enters that rung's inputs alone (``models.novelty.population_reference``); ``contrast`` likewise
#: for the directional contrast, entering its rungs' inputs alone (``models.novelty.contrast``).
NOVELTY_FIELDS: tuple[str, ...] = ("budget", "alarm_grids", "direction", "day", "readings", "common_mode",
                                   "population_reference", "contrast", QUIET_PERIOD_FIELD, MAIN_DETECTOR_FIELD,
                                   START_GROUPS_FIELD, CONTROL_GROUPS_FIELD, CONTROL_WINDOWS_FIELD)
_NOVELTY_REQUIRED: tuple[str, ...] = ("budget", "alarm_grids", "direction", "day", QUIET_PERIOD_FIELD)
#: The fields an experiment spec no longer takes, each with what replaced it: refused on any spec, naming the new form.
RETIRED_FIELDS: dict[str, str] = {
    "top_m": "alarm_grids",
    "alarm_policies": "alarm_grids",
}
#: What a retired field's refusal says (:data:`RETIRED_FIELDS`).
RETIRED_FIELDS_NOTE: str = (
    "a novelty experiment gives alarm_grids, {<grid name>: [{\"top_m\": [...], \"alarm_policies\": [...]}, ...]}, a "
    "grid the union of its blocks (each every M of its top_m with every policy of its alarm_policies), and each rung "
    "names its grid (\"alarm_grid\": <grid name>), so each detector searches its own settings")
#: The ``day`` block's keys: the hourly step cap and the step features' wear rule, both required.
DAY_FIELDS: tuple[str, ...] = ("max_signal_value", "hourly_wear_rule")
#: The fields a novelty experiment refuses, each with why.
_NOVELTY_REFUSED: dict[str, str] = {
    "refit": "nothing is fitted across people, so there is nothing to refit",
    "matched_scoring": "a state task reads no matched sets",
    "covariate_sets": "a stream model reads the streamed day only",
    "night_sets": "a stream model reads the streamed day only; its sleep comes from the main sleep of each window",
    "embedding_sets": "a stream model reads the streamed day only",
    "groupings": "groupings are a clustering experiment's",
    "sequence_max_gap_days": "a stream round reads each person's whole record (the task's reset_after_days decides "
                             "a gap)",
    "inner": "the protocol is single_split",
}
_SET_FIELDS = ("inputs", "exempt", "reason", "permute")
#: A night set's fields, each required: ``min_nights`` decides what a
#: summary means, so it has no default.
_NIGHT_SET_FIELDS = ("columns", "statistics", "min_nights")
#: An embedding set's fields, each required: every one decides what its vectors mean.
_EMBEDDING_SET_FIELDS = ("embedder", "params", "channels", "transforms")
#: The one command computing an experiment's embedding sets, filled with the root, the experiment spec and the sets:
#: the refusal of a set not yet computed (:func:`run_experiment`), the runner's own messages and the dashboard say it
#: alike.
EMBED_COMMAND: str = "python -m riseup.run.embed --data-root {root} --experiment {spec} --sets {sets}"
#: What a rung under ``apply`` holds: a kept model's reference, and nothing else.
_KEPT_FIELDS = ("kept",)

#: What a covariate set may be permuted over to make a null reference (``"permute"``).
PERMUTATIONS: tuple[str, ...] = ("persons",)

#: What a rung's targets may be permuted over to make a permutation control (``"permute_targets"``).
TARGET_PERMUTATIONS: tuple[str, ...] = ("persons",)

#: The prefix of a covariate's column, in a table model's inputs and in the
#: balance report's data (``data/tabular.COVARIATE_PREFIX``, its one definition).
COVARIATE_PREFIX: str = tabular.COVARIATE_PREFIX

#: Why a report-group stratum is not applicable to a rung reading covariates.
NOT_APPLICABLE_REASON: str = "the stratum's controls are chosen on records the rung reads"

#: The columns of ``ExperimentPlan.jobs`` (its docstring); the first eight, less ``state``, are the record's ``runs``.
JOB_COLUMNS: tuple[str, ...] = ("rung", "round", "outer", "evaluate_part", "select_part", "fit_parts", "subsets",
                                "refit", "run_id", "rounds", "state", "inner", "n_trials", "n_fits")

#: A job's state at planning when the search decides at run time which rounds it needs (its trials'
#: settings are drawn as it runs), beside ``runs.STATES``.
UNRESOLVED: str = "unresolved"

#: What :func:`run_experiment`'s progress bar counts, by its label: its jobs, each one model in one round (the final
#: round included), which may train that model several times (a job's ``n_fits``: one per trial, inner round and
#: refit). The dashboard says what the count is in the same words (``viz.views.machine``). The bar shows the count and
#: the time (:data:`PROGRESS_FORMAT`), no rate: a rate per model round would read as one per training.
PROGRESS_LABEL: str = "model rounds"
PROGRESS_FORMAT: str = "{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]"
_RUNG_FIELDS = ("model", "params", "sources", "channels", "seeds", "search", "permute_targets", "keep_weights",
                "top_k", "pool", "selection", "domains", "early_stopping_on", "common_mode", "alarm_grid")
#: What an array rung's early stopping may watch on its round's selection data (module docstring, *What early
#: stopping watches*): the experiment's selection metric, or the loss.
EARLY_STOPPING_ON: tuple[str, ...] = ("selection", "loss")
#: What it watches when the rung says nothing: today's behaviour, resolved, so writing it moves no id.
DEFAULT_EARLY_STOPPING_ON: str = "selection"
#: What a stream rung (a per-person detector) refuses, each with why.
_STREAM_REFUSED: dict[str, str] = {
    "sources": "a stream model reads the streamed day, not table sources",
    "channels": "a stream model reads the streamed day, not epoch channels",
    "seeds": "a per-person detector draws nothing, so its replicates would be one detector",
    "permute_targets": "the time-shift surrogate is this task's control",
    "keep_weights": "a per-person detector keeps no weight",
    "top_k": "a per-person detector keeps no weight",
    "pool": "pooling is a clustering rung's",
    "selection": "the experiment's selection chooses a detector",
}
#: The scored subset of the ``descriptive`` protocol's rows (``models.schema.SCORED_SETS``):
#: everyone the task reads, fitted on and read at once.
DESCRIPTIVE_SUBSET: str = "descriptive"
#: The part label of its one round (what its round's manifest names as fitted on and scored).
DESCRIPTIVE_PART: str = "everyone"
#: What a descriptive experiment's record says of every result (``analysis.clustering.DESCRIPTIVE_MARK``'s
#: words, held equal by a test, since ``models`` imports nothing from ``analysis``).
DESCRIPTIVE_MARK: str = "descriptive: fitted and read on the same people; nothing held out"
#: The pooling a clustering rung takes when it names none: the mean, resolved
#: into the recorded rung, so writing it is the same question as leaving it out.
DEFAULT_POOL: str = "mean"
#: ``selection``'s fields: the target and its level, and optionally the goal (in an id only when written).
SELECTION_FIELDS: tuple[str, ...] = ("metric", "level", "goal")
#: ``metrics``' keys: the metrics reported and the cut-off policy. Any other is refused, as an unknown top-level
#: field is: the recorded spec keeps these two alone, so another key would change nothing and be dropped unseen.
METRICS_FIELDS: tuple[str, ...] = ("report", "threshold_policy")
#: What ``selection.goal`` may say; checked against the metric registry's direction by ``riseup.experiments``.
GOALS: tuple[str, ...] = ("maximize", "minimize")
#: The generic rungs: any scikit-learn classifier, any regressor, by the class path its ``params`` name
#: (``estimator``). Each rung names one, never its search, so that what the rung outputs is known before anything is
#: fitted.
GENERIC_MODELS: tuple[str, ...] = ("sklearn", "sklearn_regressor")
#: The generic ``sklearn`` rung's estimator arguments that switch its output kind (``SVC(probability=...)``:
#: ``predict_proba`` or ``decision_function``), set in ``params`` and never searched, as the early-stopping
#: switches are (``search.SWITCHES``): the gate checks the tracked metrics against one output kind per rung.
OUTPUT_SWITCHES: tuple[str, ...] = ("probability",)
_PID = pre_schema.PARTICIPANT_ID_COLUMN
_KEY = list(schema.UNIT_KEY)

#: The scored-rows contract and the thresholds side table are ``models.schema``'s:
#: ``SCORED_ROW_COLUMNS`` (gated by ``assert_scored_rows``) and ``THRESHOLD_COLUMNS``.


class ExperimentError(ValueError):
    """An experiment spec that cannot run as written; the message names the field."""


class BudgetRefused(budget.OverBudget):
    """The experiment's reads are over the byte budget; the message is the standard refusal."""


@dataclasses.dataclass(frozen=True)
class ExperimentOptions:
    """How an experiment runs, beside what it is: the runner's flags.

    Public as ``riseup.experiments.ExperimentOptions``, the ``options`` of
    ``riseup.experiments.run``, whose docstring lists each field for a user.
    Carried from ``riseup.run.experiment`` through ``experiments.run`` into
    :func:`plan_experiment` and :func:`run_experiment`, so a
    notebook or the dashboard calling the library meets the same checks and
    refusals as the command line. None of them enters an identity: they bound
    or watch a run, they do not change what it computes. Every field defaults
    to "not asked for".

    Attributes
    ----------
    search_hours : float or None
        ``--search-hours``: wall-clock hours, counted from the start of
        :func:`run_experiment`, after which a search starts no more trials
        and pauses, resumably (``models.search.run_search``'s
        ``deadline``): its record says ``stopped_by: "paused"``, the run
        stops without a record, and the same command run again continues it.
    weights_budget_gib : float or None
        ``--weights-budget-gib``: refuse at planning, ``--dry-run`` included,
        when the estimate of the weights the experiment keeps
        (:func:`weights_estimate`: its deployable models and what each rung's
        ``keep_weights`` asks for) exceeds this many GiB (a
        planning estimate, never a live budget).
    memory_limit_gib : float or None
        ``--memory-limit-gib``, the run's one memory limit, in GiB
        (:attr:`memory_limit_bytes` in bytes): Ward's memory estimate is
        refused above it at planning (:func:`ward_bytes`), and an array
        rung's hydrated arrays above it at fitting (:func:`run_experiment`);
        ``data.memory.MEMORY_LIMIT_BYTES`` when not given.
    wandb : bool
        ``--wandb``: track each round fitted in W&B under the
        user's own login (``experiments.pipeline.recording_factory``),
        online on a local root, offline on a ``gs://`` one
        (``wandb_sink.mode_for_root``), with ``--wandb-project`` required.
    wandb_project, wandb_entity : str or None
        ``--wandb-project`` (required with ``wandb``) and ``--wandb-entity``.
        The account is the user's own login; never a key.
    workers : int or None
        ``--workers``: the processes a novelty experiment's stream rounds
        score in, one canonical shard's people to a process at a time
        (``models.novelty.rounds.score_parts``), so it bounds the memory a
        round holds as well as its speed; ``None`` is ``models.novelty.rounds.default_workers`` (the cores this
        machine lets a run use, and no more than its memory holds at about 1.5 GiB a process).
        Refused at planning for an experiment with no stream round.
    record_workers : int or None
        ``--record-workers``: the processes a novelty experiment's record step
        records its rungs in, one rung to a process
        (``experiments.novelty.score_and_record``), so it bounds the record
        step's memory, about one selection-data layout a process
        (``experiments.novelty.record_peak_bytes``), independently of
        ``workers``. ``None``: ``experiments.novelty.REMOTE_RECORD_PROCESSES``
        (2) on a remote root (memory-safe in a cloud workspace whose memory
        is capped), ``min(workers, rungs)`` on a local one. In no
        identity; refused at planning for an experiment with no stream round.
    unseal_evaluate : bool
        ``--unseal-evaluate``: read a novelty experiment's ``task_evaluate``,
        which its record and printout leave sealed otherwise
        (``experiments.novelty.evaluate_seal``). Readings
        never choose, so unsealing is a ``--rescore``; once unsealed, a record
        stays so. In no identity; refused at planning for an experiment that
        is not a novelty experiment.
    keep_scoring_models : bool
        ``--keep-scoring-models``: keep the weights of each round whose
        predictions the experiment scores on people held out from it
        (:func:`keeps_scoring`): under ``nested_cv`` each outer round's refit,
        under ``single_split`` a permutation control's scoring round (an
        ordinary rung's is its deployable model, kept already), of each
        supervised rung's first seed listed (a control's first draw). Changes
        no fit, choice or score, so it enters no identity; counted by
        :func:`weights_estimate`. A clustering rung and a per-person detector
        keep nothing more; refused at planning under ``descriptive`` and
        ``apply``, where nothing is held out.
    choose_after_unseal : bool
        ``--choose-after-unseal``: let a novelty experiment make a new choice
        on a split on which an experiment's ``task_evaluate`` is already
        unsealed, which is refused otherwise
        (``experiments.novelty.check_choice``); its record then says so,
        naming the experiments unsealed. In no identity; refused at planning
        for an experiment that is not a novelty experiment.

    Raises
    ------
    ValueError
        Hours or GiB that are not positive numbers; ``wandb`` without a
        project; a project or entity without ``wandb``; ``workers`` or
        ``record_workers`` that is not a positive whole number; a switch
        (``wandb``, ``unseal_evaluate``, ``choose_after_unseal``,
        ``keep_scoring_models``) that is not true or false.
    """

    search_hours: float | None = None
    weights_budget_gib: float | None = None
    memory_limit_gib: float | None = None
    wandb: bool = False
    wandb_project: str | None = None
    wandb_entity: str | None = None
    workers: int | None = None
    unseal_evaluate: bool = False
    record_workers: int | None = None
    choose_after_unseal: bool = False
    keep_scoring_models: bool = False

    @property
    def memory_limit_bytes(self) -> int | None:
        """:attr:`memory_limit_gib` in bytes (GiB of 1024³ bytes, as ``--memory-limit-gib`` reads them); ``None`` when
        not given, which every reader takes as ``data.memory.MEMORY_LIMIT_BYTES``."""
        return None if self.memory_limit_gib is None else int(self.memory_limit_gib * 1024**3)

    def __post_init__(self) -> None:
        for name in ("workers", "record_workers"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
                raise ValueError(f"{name} must be a positive whole number, got {value!r}")
        for name in ("search_hours", "weights_budget_gib", "memory_limit_gib"):
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) \
                    or value <= 0:
                raise ValueError(f"{name.replace('_', '-')} must be a positive number, got {value!r}")
            object.__setattr__(self, name, float(value))
        if not isinstance(self.wandb, bool):
            raise ValueError(f"wandb is true or false, got {self.wandb!r}")
        if not isinstance(self.unseal_evaluate, bool):
            raise ValueError(f"unseal_evaluate is true or false, got {self.unseal_evaluate!r}")
        if not isinstance(self.choose_after_unseal, bool):
            raise ValueError(f"choose_after_unseal is true or false, got {self.choose_after_unseal!r}")
        if not isinstance(self.keep_scoring_models, bool):
            raise ValueError(f"keep_scoring_models is true or false, got {self.keep_scoring_models!r}")
        for name in ("wandb_project", "wandb_entity"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name.replace('_', '-')} is a non-empty name, got {value!r}")
        if self.wandb and self.wandb_project is None:
            raise ValueError("--wandb needs --wandb-project: the W&B project the rounds are tracked in")
        if not self.wandb and (self.wandb_project is not None or self.wandb_entity is not None):
            raise ValueError("--wandb-project and --wandb-entity name where --wandb tracks the rounds; give --wandb "
                             "with them, or drop them")


def search_deadline(options: ExperimentOptions | None, *, now: float | None = None) -> float | None:
    """The ``time.monotonic()`` instant past which a search starts no trial (``--search-hours``), or ``None``.

    Counted from ``now`` (the start of the run): one deadline for every search
    of the experiment, so a run of several searched rungs pauses whichever is
    running when the hours are up and the next run continues from there.
    """
    if options is None or options.search_hours is None:
        return None
    return (time.monotonic() if now is None else float(now)) + float(options.search_hours) * 3600.0


# --- the spec ---------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Rung:
    """One rung after seed expansion.

    Attributes
    ----------
    name : str
        ``<rung>`` or ``<rung>@seed<k>``.
    base : str
        The rung's name in the spec.
    model : str
        A key of ``registry.MODELS`` that needs labels.
    params : dict
        As written in the spec; :func:`fit.resolve_params` fills the defaults.
    sources : tuple of str
        A table model's sources (``data/tabular``).
    channels : tuple of str
        An array model's epoch channels.
    seed : int
    input_kind, level : str
        From the model's registry entry.
    search : dict or None
        The rung's hyperparameter search, checked and resolved
        (``models.search.check_search``); ``None`` when it searches nothing.
    permute_targets : str or None
        ``"persons"`` for a permutation control (module docstring); ``None``
        reads the real targets.
    keep_weights : str
        What the rung keeps beside its deployable model (``models.kept.KEEP_WEIGHTS``):
        ``"chosen"`` (the default, nothing more), ``"top_k"``
        (the ``top_k`` best settings' select-round weights) or ``"all"``.
    top_k : int or None
        With ``keep_weights`` ``"top_k"``.
    pool : str or None
        A clustering rung's pooling (``data.tabular.POOLS``):
        how a scoring key's units become one vector, hashed in the
        learner (``RunSpec.level`` ``key:<pool>``). ``None`` for every other rung.
    selection : dict or None
        A clustering rung's own label-free criterion (``{"metric": "silhouette"}``):
        what its search chooses its setting by, in place of the
        experiment's ``selection``; the overall choice still ranks it by the
        experiment's. ``None``: the experiment's.
    domains : tuple or None
        A stream rung's domains, ``((domain, (feature, ...)), ...)`` in the
        spec's order: which features enter its daily score, hashed in the learner. ``None`` for every other rung.
    early_stopping_on : str
        What an array rung's early stopping watches on its round's selection data (:data:`EARLY_STOPPING_ON`):
        ``"selection"`` (the default, :data:`DEFAULT_EARLY_STOPPING_ON`) or ``"loss"``; read by
        :func:`_round_selection`. Every other rung holds the default, which it does not read.
    common_mode : bool or None
        A per-person stream rung's switch for the experiment's common-mode term (the season term): ``True`` reads
        it, ``False`` does not, so one experiment holds the detectors with and without it
        (``models.novelty.experiment.reads_term``). Required on every per-person rung of an experiment with the
        ``common_mode`` field and refused otherwise (:func:`_check_common_mode`); ``None`` for every other rung.
    alarm_grid : str or None
        A stream rung's alarm grid: the name of one of the experiment's ``alarm_grids``, whose configurations its
        rounds are calibrated and chosen over (``analysis.novelty.calibrate.parse_grid``). Required on every stream
        rung, refused on any other (:func:`_check_alarm_grids`); ``None`` for every other rung.
    """

    name: str
    base: str
    model: str
    params: dict
    sources: tuple[str, ...]
    channels: tuple[str, ...]
    seed: int
    input_kind: str
    level: str
    search: dict | None = None
    permute_targets: str | None = None
    keep_weights: str = "chosen"
    top_k: int | None = None
    pool: str | None = None
    selection: dict | None = None
    domains: tuple[tuple[str, tuple[str, ...]], ...] | None = None
    early_stopping_on: str = DEFAULT_EARLY_STOPPING_ON
    common_mode: bool | None = None
    alarm_grid: str | None = None

    @property
    def run_level(self) -> str | None:
        """A key-level rung's input level as its run spec hashes it, ``key:<pool>``; ``None`` otherwise."""
        return f"key:{self.pool}" if self.level == "key" else None


@dataclasses.dataclass(frozen=True)
class KeptRung:
    """One rung of an ``apply`` experiment: a kept model that scores the units, nothing fitted.

    Attributes
    ----------
    name : str
        The rung's name in the spec.
    kept : str
        The kept reference as written:
        ``<analysis_id>/<rung>``, resolved on the experiment's own root, or a
        path to a round directory holding ``kept.json``.
    analysis_id, rung : str or None
        The reference's two halves in its first form, read by ``kept.parse_reference`` (the rung without a
        replicate's ``@seed<k>``); ``None`` for a path.
    """

    name: str
    kept: str
    analysis_id: str | None = None
    rung: str | None = None


@dataclasses.dataclass(frozen=True)
class CovariateSet:
    """One covariate set of the experiment spec (``covariate_sets``), checked for shape at load.

    Attributes
    ----------
    name : str
    inputs : tuple of (str, int or None)
        Each covariate and the oldest a value may be, in days, in the spec's
        order (the order of the columns a rung reads). The rules per kind are
        checked against the root's dictionary at planning
        (``covariates.check_inputs``).
    exempt : tuple of str
        Names read although the task's labels are made of their records;
        a set declaring one holds only exempt
        names (``covariates.check_set``).
    reason : str or None
        Required with an exemption, recorded with it.
    permute : str or None
        ``"persons"``: a null reference, each person reading another's record
        (module docstring, :func:`permute_persons`); ``None`` reads the record as it is.
    """

    name: str
    inputs: tuple[tuple[str, int | None], ...]
    exempt: tuple[str, ...] = ()
    reason: str | None = None
    permute: str | None = None

    @property
    def names(self) -> tuple[str, ...]:
        """The covariates, in the set's order."""
        return tuple(name for name, _ in self.inputs)

    def to_dict(self) -> dict[str, t.Any]:
        """The set as the experiment spec records it: ``inputs`` a list of ``[name, max_age_days]``,
        as in :meth:`record`, so the column order is part of the experiment's identity too
        (canonical JSON sorts an object's keys)."""
        out: dict[str, t.Any] = {"inputs": [[name, limit] for name, limit in self.inputs]}
        if self.exempt:
            out["exempt"] = list(self.exempt)
            out["reason"] = self.reason
        if self.permute is not None:
            out["permute"] = self.permute
        return out

    def record(self) -> dict[str, t.Any]:
        """The set as a run's inputs record it: ``inputs`` a list of ``[name, max_age_days]``,
        so the column order is part of the run id (canonical JSON sorts an object's keys).
        ``permute`` only when set, so a set read as it is keeps its run ids."""
        out = {"inputs": [[name, limit] for name, limit in self.inputs], "exempt": list(self.exempt),
               "reason": self.reason}
        if self.permute is not None:
            out["permute"] = self.permute
        return out


@dataclasses.dataclass(frozen=True)
class NightSet:
    """One night set of the experiment spec (``night_sets``), checked at load.

    A rung reads it as the source ``nights:<name>``: each named ``intervals``
    column summarised over a unit's nights by each named statistic
    (``preprocessing.windowing.nights.summarise``), the columns
    ``night__<column>__<statistic>``.

    Attributes
    ----------
    name : str
    columns : tuple of str
        Names from ``nights.NIGHT_COLUMNS``, in the spec's order.
    statistics : tuple of str
        Names from ``nights.NIGHT_STATISTICS`` (``mean``, ``sd``, ``n``), in
        the spec's order.
    min_nights : int
        The fewest usable nights a column's ``mean`` and ``sd`` are computed
        from (required; refused above the unit's length at planning).
    """

    name: str
    columns: tuple[str, ...]
    statistics: tuple[str, ...]
    min_nights: int

    def to_dict(self) -> dict[str, t.Any]:
        """The set as the experiment spec records it."""
        return {"columns": list(self.columns), "statistics": list(self.statistics), "min_nights": int(self.min_nights)}

    def record(self) -> dict[str, t.Any]:
        """The set as a run's inputs, ``kept.json`` and ``tabular.assemble`` read it: the same dict."""
        return self.to_dict()


@dataclasses.dataclass(frozen=True)
class EmbeddingSet:
    """One embedding set of the experiment spec (``embedding_sets``), checked at load.

    A rung reads it as the source ``embeddings:<name>``: a frozen foundation
    model's vector for each of the task's windows, computed once by
    ``riseup.run.embed`` into a run of its own (``models/foundation/cache``) and
    resolved to that run at planning (:func:`embedding_plans`), so the saved
    spec never names a run id and a rebuild or other windows give another run.

    Attributes
    ----------
    name : str
    embedder : str
        A key of ``foundation.catalogue.EMBEDDERS``.
    params : tuple of (str, value)
        Exactly the embedder's settings (``pooling``, and ``gap_fill`` where
        the model needs one), in the entry's order.
    channels : tuple of str
        Epoch columns, in the order their vectors are concatenated.
    transforms : tuple of (str, str)
        One transform per channel (``foundation.cache.TRANSFORMS``), in channel order.
    """

    name: str
    embedder: str
    params: tuple[tuple[str, t.Any], ...]
    channels: tuple[str, ...]
    transforms: tuple[tuple[str, str], ...]

    def to_dict(self) -> dict[str, t.Any]:
        """The set as the experiment spec writes it."""
        return {"embedder": self.embedder, "params": dict(self.params), "channels": list(self.channels),
                "transforms": dict(self.transforms)}

    def record(self) -> dict[str, t.Any]:
        """The set as a rung's inputs and ``kept.json`` record it: :meth:`to_dict`. The spec's own record keeps the
        set as the file holds it (:func:`load_experiment`)."""
        return self.to_dict()


@dataclasses.dataclass(frozen=True)
class ExperimentSpec:
    """An experiment spec, read and checked by :func:`load_experiment`.

    ``raw`` is the spec as it runs -- overrides applied, rungs subset,
    defaults resolved, the task spec's content (never its path) -- which is what
    the record keeps and the ``analysis_id`` hashes. ``inner`` is
    ``nested_cv``'s (``None`` otherwise); ``refit`` is resolved and written into
    ``raw`` under every protocol but ``apply``, where it is ``None``;
    ``choose_among`` is the rungs the
    overall choice is narrowed to, ``None`` when every rung but the controls
    competes. Under ``apply`` ``rungs`` is empty and ``kept`` holds each
    rung's kept model. ``source`` is where it came
    from, recorded outside the identity as ``spec_source`` (module docstring):
    ``task`` (the path or inline spec as given), ``description`` (or ``None``)
    and ``task_preset``. ``groupings`` (a clustering experiment's)
    are the label files its assignments are read against: outside
    ``raw`` and every hash, recorded beside the record (``record["groupings"]``),
    so adding one to a recorded experiment is a ``--rescore``, never a refit. ``embedding_sets`` are the sets its
    rungs read (:class:`EmbeddingSet`), resolved to their runs at planning. ``path`` is the experiment file it was
    read from, resolved to an absolute path (``None`` for a mapping), outside ``raw`` and every hash: the command
    computing its embedding sets names it (:data:`EMBED_COMMAND`), from any working directory. ``novelty`` (a state task's
    experiment) holds its :data:`NOVELTY_FIELDS` as given (``readings`` an empty
    list when absent); ``None`` for every other task, whose ``unit_aggregation`` and ``block_aggregation`` are
    then the aggregators (``None`` for a novelty task, whose alarm policy aggregates its days).
    ``declared_alarm_grids`` (a novelty experiment's) is every alarm grid the spec as written declares, before a
    ``--rungs`` subset narrows ``novelty["alarm_grids"]`` to the grids its rungs name: what ``riseup.experiments``'
    gate parses, so a spec is valid or not whatever the subset keeps; outside ``raw`` and every hash.
    """

    raw: dict
    task: task_spec.TaskSpec
    protocol: str
    weighting: str
    unit_aggregation: str | None
    block_aggregation: str | None
    rungs: tuple[Rung, ...]
    selection: dict | None
    metrics: dict
    bootstrap: dict
    seed: int
    sequence_max_gap_days: int
    matched_dates: tuple[str, ...] = ("case_period",)
    covariate_sets: t.Mapping[str, CovariateSet] = dataclasses.field(default_factory=dict)
    night_sets: t.Mapping[str, NightSet] = dataclasses.field(default_factory=dict)
    source: dict = dataclasses.field(default_factory=dict)
    refit: bool | None = None
    inner: str | None = None
    choose_among: tuple[str, ...] | None = None
    kept: tuple[KeptRung, ...] = ()
    groupings: tuple[str, ...] = ()
    novelty: dict | None = None
    embedding_sets: t.Mapping[str, EmbeddingSet] = dataclasses.field(default_factory=dict)
    path: str | None = None
    declared_alarm_grids: t.Mapping[str, t.Any] | None = None

    @property
    def matched_readings(self) -> tuple[str, ...]:
        """The matched readings scored, the primary first; empty for a task without matched sets."""
        if not self.task.matched:
            return ()
        return tuple(MATCHED_READING[rule] for rule in self.matched_dates)


def _fail(message: str) -> t.NoReturn:
    raise ExperimentError(message)


def _parse_value(text: str) -> t.Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def apply_overrides(raw: dict, overrides: t.Sequence[str]) -> dict:
    """``raw`` with each ``path=value`` set (``rungs.classical.model=xgboost``); a new dict.

    The value is read as JSON when it parses (numbers, ``true``, lists,
    objects), otherwise as a string. A path through a missing object creates it.
    """
    out = copy.deepcopy(raw)
    for item in overrides:
        if "=" not in item:
            _fail(f"--set takes path=value, got {item!r}")
        path, _, text = item.partition("=")
        parts = [p for p in path.strip().split(".") if p]
        if not parts:
            _fail(f"--set {item!r} names no field")
        node = out
        for part in parts[:-1]:
            child = node.get(part) if isinstance(node, dict) else None
            if child is None:
                child = {}
                node[part] = child
            if not isinstance(child, dict):
                _fail(f"--set {item!r}: {part!r} is not an object")
            node = child
        node[parts[-1]] = _parse_value(text)
    return out


def _resolve_task_path(text: str, base_dir: pathlib.Path | None) -> pathlib.Path:
    path = pathlib.Path(text)
    if path.is_absolute() or path.exists() or base_dir is None:
        return path
    return base_dir / path


#: Where :func:`load_experiment` reads a relative ``task`` (or search-file) path from: the working
#: directory when it exists there, else beside the experiment file. Public for a reader that opens
#: the task file an experiment names (``riseup.experiments.specs``), so the rule has one definition.
resolve_task_path = _resolve_task_path


def _check_rung_name(name: t.Any) -> str:
    if not isinstance(name, str) or not pre_schema.ID_PATTERN.fullmatch(name):
        _fail(f"a rung name must be letters, digits, '.', '_' or '-', got {name!r}")
    return name


def _rungs(raw_rungs: t.Any, seed: int, base_dir: pathlib.Path | None = None,
           task_kind: str | None = None) -> tuple[Rung, ...]:
    """The rungs, each checked (module docstring; the gate's model side: the model's task kinds, its
    parameter domains, scikit-learn's own validation of the generic rung's values, the search)."""
    if not isinstance(raw_rungs, dict) or not raw_rungs:
        _fail("rungs must map rung names to {model, params, sources} objects, and name at least one")
    known = set(registry.MODELS.keys())
    # The models a rung of this task may name: those declaring its kind (every supervised one when unknown).
    named = (sorted(registry.rung_keys(task_kind)) if task_kind is not None
             else sorted(registry.supervised_keys()))
    out: list[Rung] = []
    for name, body in raw_rungs.items():
        _check_rung_name(name)
        if not isinstance(body, dict):
            _fail(f"rung {name!r} must be an object")
        unknown = sorted(set(body) - set(_RUNG_FIELDS))
        if unknown:
            _fail(f"rung {name!r} has unknown field(s) {unknown}; a rung holds {sorted(_RUNG_FIELDS)}")
        model = body.get("model")
        if not isinstance(model, str) or model not in known:
            _fail(f"rung {name!r}: model {model!r} is not a supervised model; known: {named}")
        spec = registry.MODELS.get(model).spec
        if spec is None or not spec.task_kinds:
            # The admission rule: a model serves the task kinds it declares, and one that declares
            # none (a pre-training model, an embedder) is no rung.
            _fail(f"rung {name!r}: model {model!r} is not a supervised model: it declares no task kind "
                  f"(ModelSpec.task_kinds), so no experiment rung names it; known: {named}")
        if not spec.needs_labels and task_kind not in (None, schema.CLUSTERING, schema.NOVELTY):
            # A label-free rung is admitted in a clustering task and in a novelty task, whose
            # per-person detectors read no label, and in no other. The message names the clustering task only:
            # the novelty task is held out of the public documentation, and this refusal never fires in it.
            _fail(f"rung {name!r}: model {model!r} reads no labels, and a label-free rung is admitted in a clustering "
                  f"task (trait_unsupervised), not in this {task_kind} task")
        if task_kind is not None and task_kind not in spec.task_kinds:
            # The gate: a model not declared for the task kind.
            _fail(f"rung {name!r}: model {model!r} is declared for {list(spec.task_kinds)} task(s), not for this "
                  f"{task_kind} task (ModelSpec.task_kinds); the models a {task_kind} rung may name are {named}")
        params = body.get("params") or {}
        if not isinstance(params, dict):
            _fail(f"rung {name!r}: params must be an object")
        if "seeds" in params:
            _fail(f"rung {name!r}: seeds belong to the rung (\"seeds\": [...]), not to its params")
        if spec.input_kind == "stream":
            # Before the parameters are resolved, so a contrast asking for an ensemble is refused with its reason.
            from riseup.models.novelty import contrast as contrast_mod

            if model == contrast_mod.MODEL_KEY:
                try:
                    contrast_mod.refuse_members(name, params, body.get("search"))
                except ValueError as error:
                    _fail(str(error))
        try:
            fit_verb.resolve_params(model, params)
            if spec.params_model is not None:  # every fixed value inside its domain, searched or not
                search_mod.check_domains(None, model=model, params=params)
        except ValueError as error:
            _fail(f"rung {name!r}: {error}")
        if model in GENERIC_MODELS and "estimator" not in params:
            # Here, before the search is read: what a model's output is (its probabilities or its scores), and so which
            # metrics it can be chosen and read by, is asked of the estimator its params name (gate.output_kind_of).
            _fail(f"rung {name!r}: model {model!r} names its scikit-learn estimator in params, \"estimator\": "
                  "\"sklearn.<module>.<Class>\", and this rung's params name none. One estimator per rung: a search "
                  "draws the estimator's own arguments (estimator_params.<argument>), never the estimator; to compare "
                  "estimators, give each a rung of its own")
        sources = body.get("sources") or []
        channels = body.get("channels") or []
        if not isinstance(sources, list) or not isinstance(channels, list):
            _fail(f"rung {name!r}: sources and channels are lists")
        domains = None
        if spec.input_kind == "stream":
            for field, why in _STREAM_REFUSED.items():
                if field in body:
                    _fail(f"rung {name!r}: {field} is refused for a stream model: {why}")
            if "direction" in params:
                _fail(f"rung {name!r}: direction is the experiment's field (\"direction\": {{...}}), written into every "
                      "round's setting by the planner, not a rung's parameter")
            domains = _stream_domains(name, body.get("domains"))
        elif "domains" in body:
            _fail(f"rung {name!r}: domains belong to a stream model's rung (a novelty task), not to {model!r}")
        alarm_grid = body.get("alarm_grid")
        if spec.input_kind == "stream":
            # Which of the experiment's grids exist, and which rungs share one, is checked once the experiment's
            # fields are read (_check_alarm_grids); here, its form.
            if "alarm_grid" not in body:
                _fail(f"rung {name!r}: alarm_grid is required on a novelty rung: it names the alarm grid (one of the "
                      "experiment's alarm_grids) its rounds are calibrated and chosen over, which decides its alarms, "
                      "so it has no default")
            if not isinstance(alarm_grid, str) or not pre_schema.ID_PATTERN.fullmatch(alarm_grid):
                _fail(f"rung {name!r}: alarm_grid names one grid of the experiment's alarm_grids (letters, digits, '.', "
                      f"'_' or '-'), got {alarm_grid!r}")
        elif "alarm_grid" in body:
            _fail(f"rung {name!r}: alarm_grid belongs to a novelty rung (a stream model's, which names the alarm grid "
                  f"its rounds are read through), not to {model!r}")
        reads_term = body.get("common_mode")
        if "common_mode" in body and (spec.input_kind != "stream" or not isinstance(reads_term, bool)):
            # Whether the experiment's term applies to the rung is checked once the experiment's fields are read
            # (_check_common_mode); here, its form.
            _fail(f"rung {name!r}: common_mode is a novelty rung's switch for the experiment's common-mode term, "
                  f"true or false; got {reads_term!r} on a {spec.input_kind} model's rung")
        if spec.input_kind == "table":
            if channels:
                _fail(f"rung {name!r}: {model!r} is a table model; it reads sources, not channels")
            for source in sources:
                try:
                    tabular.parse_source(source)
                except ValueError as error:
                    _fail(f"rung {name!r}: {error}")
            if model in registry.NO_INPUT_MODELS and sources:
                _fail(f"rung {name!r}: {model} reads no column; give it no sources")
            if model not in registry.NO_INPUT_MODELS and not sources:
                _fail(f"rung {name!r}: {model!r} needs at least one source to read")
        elif spec.input_kind == "array":
            if sources:
                _fail(f"rung {name!r}: {model!r} is an array model; it reads channels, not sources")
            if not channels or not all(isinstance(c, str) and c for c in channels):
                _fail(f"rung {name!r}: an array model names its epoch channels")
        search = body.get("search")
        if search is not None:
            if isinstance(search, str):  # a search file: beside the experiment spec, as a task file
                search = _resolve_task_path(search, base_dir)
            try:
                search = search_mod.check_search(search, model=model, params=params)
            except ValueError as error:
                _fail(f"rung {name!r}: search: {error}")
        if model in GENERIC_MODELS:
            # Both generic rungs' domains are scikit-learn's own validation; the output switches are a
            # classifier's (a regressor's one prediction is its predict).
            try:
                _check_estimator_values(params, search, output_switches=model == "sklearn")
            except ValueError as error:
                _fail(f"rung {name!r}: {error}")
        keep_weights, top_k = _keep_weights(name, body)
        stops_on = _early_stopping_on(name, body, model=model, input_kind=spec.input_kind)
        pool, own_selection = _clustering_fields(name, body, spec=spec, model=model, params=params, search=search)
        permute = body.get("permute_targets")
        if permute is not None and permute not in TARGET_PERMUTATIONS:
            _fail(f"rung {name!r}: permute_targets must be one of {list(TARGET_PERMUTATIONS)} (a permutation "
                  f"control) or absent, got {permute!r}")
        seeds = body.get("seeds")
        if seeds is None:
            expanded = [(name, int(seed))]
        else:
            if (not isinstance(seeds, list) or not seeds
                    or not all(isinstance(s, int) and not isinstance(s, bool) for s in seeds)
                    or len(set(seeds)) != len(seeds)):
                _fail(f"rung {name!r}: seeds must be a non-empty list of distinct whole numbers")
            expanded = [(schema.seed_rung(name, s), int(s)) for s in seeds]
        for rung_name, rung_seed in expanded:
            out.append(Rung(name=rung_name, base=name, model=model, params=dict(params),
                            sources=tuple(sources), channels=tuple(channels), seed=rung_seed,
                            input_kind=spec.input_kind, level=spec.level, search=search,
                            permute_targets=permute, keep_weights=keep_weights, top_k=top_k, pool=pool,
                            selection=own_selection, domains=domains, early_stopping_on=stops_on,
                            common_mode=reads_term, alarm_grid=alarm_grid))
    return tuple(out)


def _may_schedule_on_score(rung: Rung) -> bool:
    """Whether an array rung's learning-rate schedule follows each epoch's tuning score
    (``registry.SCORE_SCHEDULERS``): its ``scheduler`` fixed in ``params`` (else its domain's default), or drawn by
    any alternative of its search."""
    declared = registry.MODELS.get(rung.model).spec.params_model
    field = None if declared is None else declared.model_fields.get("scheduler")
    if field is None:
        return False
    fixed = rung.params.get("scheduler", field.get_default(call_default_factory=True))
    for alternative in (rung.search or {}).get("space") or [{}]:
        entry = alternative.get("scheduler")
        drawn = ([fixed] if entry is None else list(entry["values"]) if entry["kind"] == "choice"
                 else [entry.get("value")])
        if set(drawn) & set(registry.SCORE_SCHEDULERS):
            return True
    return False


def _early_stopping_on(name: str, body: t.Mapping[str, t.Any], *, model: str, input_kind: str) -> str:
    """A rung's ``early_stopping_on`` (module docstring, *What early stopping watches*), checked; the default
    resolved. An array rung's alone: a table model stopping early stops on its own validation loss, and a stream
    or key-level model stops nothing."""
    if "early_stopping_on" not in body:
        return DEFAULT_EARLY_STOPPING_ON
    value = body["early_stopping_on"]
    if input_kind != "array":
        _fail(f"rung {name!r}: early_stopping_on says what a network's early stopping watches on its round's selection "
              f"data, and {model!r} is a {input_kind} model (a table model stopping early stops on its own "
              "validation loss): remove it")
    if value not in EARLY_STOPPING_ON:
        _fail(f"rung {name!r}: early_stopping_on is one of {list(EARLY_STOPPING_ON)} (the experiment's selection "
              f"metric, or the loss, each on the round's selection data), got {value!r}")
    return str(value)


def _stream_domains(name: str, value: t.Any) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """A stream rung's ``domains``, checked: each domain a non-empty list of features of
    ``day_features.ALL_FEATURES`` (the first list and the extra features), no feature
    in two domains; the spec's order kept. Required: which features enter the daily score decides it."""
    from riseup.preprocessing.windowing.features import day as day_features

    if not isinstance(value, dict) or not value:
        _fail(f"rung {name!r}: a stream model needs its domains, {{\"<domain>\": [<feature>, ...], ...}} over the "
              f"day features {list(day_features.ALL_FEATURES)} (they decide the daily score, so there is no default)")
    seen: dict[str, str] = {}
    out = []
    for domain, features in value.items():
        if not isinstance(domain, str) or not pre_schema.ID_PATTERN.fullmatch(domain) or "." in domain:
            _fail(f"rung {name!r}: a domain's name is letters, digits, '_' or '-', got {domain!r}")
        if not isinstance(features, list) or not features or not all(isinstance(f, str) for f in features) \
                or len(set(features)) != len(features):
            _fail(f"rung {name!r}: domain {domain!r} is a non-empty list of distinct features, got {features!r}")
        unknown = sorted(set(features) - set(day_features.ALL_FEATURES))
        if unknown:
            _fail(f"rung {name!r}: domain {domain!r} names {unknown}, outside the day features "
                  f"{list(day_features.ALL_FEATURES)}")
        twice = sorted(f for f in features if f in seen)
        if twice:
            _fail(f"rung {name!r}: feature(s) {twice} are in domains {seen[twice[0]]!r} and {domain!r}; a feature is "
                  "in one domain")
        seen.update({f: domain for f in features})
        out.append((domain, tuple(features)))
    return tuple(out)


#: The label-free criteria a clustering rung's own ``selection`` may name, and the models reporting each:
#: ``models.registry.RUNG_SELECTION_CRITERIA``, defined there beside the rule that reads it
#: (``registry.selection_unscored``).
RUNG_SELECTION_CRITERIA: dict[str, tuple[str, ...] | None] = registry.RUNG_SELECTION_CRITERIA


def _clustering_fields(name: str, body: t.Mapping[str, t.Any], *, spec, model: str, params: t.Mapping[str, t.Any],
                       search: dict | None) -> tuple[str | None, dict | None]:
    """A rung's ``pool`` and own ``selection``, checked: a key-level rung's alone.

    ``pool`` defaults to :data:`DEFAULT_POOL`; ``selection`` is
    ``{"metric": <criterion>}`` naming one of :data:`RUNG_SELECTION_CRITERIA`
    (a label-free criterion: a label-based one is the experiment's to name,
    never a rung's). A clustering model's ``n_clusters`` has no default: given
    in ``params`` or searched.
    """
    from riseup.models.data import tabular as tabular_data

    keyed = spec.level == "key"
    if not keyed:
        stray = [f for f in ("pool", "selection") if f in body]
        if stray:
            _fail(f"rung {name!r}: {stray} belong to a clustering rung (a model pooled per scoring key), and "
                  f"{model!r} is not one")
        return None, None
    pool = body.get("pool", DEFAULT_POOL)
    if pool not in tabular_data.POOLS:
        _fail(f"rung {name!r}: pool must be one of {list(tabular_data.POOLS)} (the mean of each column over a key's "
              f"units, or the mean and the SD across them), got {pool!r}")
    searched = set()
    for alternative in (search or {}).get("space") or []:
        searched |= set(alternative)
    if "n_clusters" not in params and "n_clusters" not in searched:
        _fail(f"rung {name!r}: {model!r} needs n_clusters, in params or searched: it decides what an assignment "
              "means, so it has no default")
    own = body.get("selection")
    if own is None:
        return pool, None
    if not isinstance(own, dict) or set(own) != {"metric"}:
        _fail(f"rung {name!r}: a rung's selection is {{\"metric\": <label-free criterion>}}, one of "
              f"{sorted(RUNG_SELECTION_CRITERIA)}, got {own!r}")
    metric = own["metric"]
    if metric not in RUNG_SELECTION_CRITERIA:
        _fail(f"rung {name!r}: a rung's own selection names a label-free criterion, one of "
              f"{sorted(RUNG_SELECTION_CRITERIA)}; {metric!r} is not one (a label-based metric is the experiment's "
              "selection)")
    models_of = RUNG_SELECTION_CRITERIA[metric]
    if models_of is not None and model not in models_of:
        _fail(f"rung {name!r}: {metric!r} is reported by {list(models_of)} only, not by {model!r}")
    return pool, {"metric": str(metric)}


def _keep_weights(name: str, body: t.Mapping[str, t.Any]) -> tuple[str, int | None]:
    """A rung's ``keep_weights`` and ``top_k``, checked; the default resolved.

    ``"chosen"`` (the default: the deployable model only), ``"top_k"`` with
    ``top_k``: a whole number >= 1, or ``"all"``. ``top_k`` belongs to
    ``"top_k"`` alone.
    """
    from riseup.models import kept

    given = "keep_weights" in body
    value = body.get("keep_weights", kept.DEFAULT_KEEP_WEIGHTS)
    if value not in kept.KEEP_WEIGHTS:
        _fail(f"rung {name!r}: keep_weights is one of {list(kept.KEEP_WEIGHTS)} (the deployable model only; the "
              f"top_k best settings' select-round weights beside it; every setting's), got {value!r}")
    top_k = body.get("top_k")
    if "top_k" in body and value != "top_k":
        _fail(f"rung {name!r}: top_k counts the settings keep_weights \"top_k\" keeps, and keep_weights is "
              f"{value!r}" + ("" if given else " (absent: \"chosen\")") + "; write \"keep_weights\": \"top_k\" "
              "with it, or drop top_k")
    if value == "top_k":
        if "top_k" not in body:
            _fail(f"rung {name!r}: keep_weights \"top_k\" keeps the top_k best settings' select-round weights, and "
                  "top_k is missing: give it, a whole number >= 1")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            _fail(f"rung {name!r}: top_k is a whole number >= 1 (how many settings' select-round weights "
                  f"keep_weights \"top_k\" keeps), got {top_k!r}")
    return value, (int(top_k) if value == "top_k" else None)


def _check_estimator_values(params: t.Mapping[str, t.Any], search: dict | None, *,
                            output_switches: bool = True) -> None:
    """The generic rungs' domains are scikit-learn's own validation: their fixed
    ``estimator_params``, and every value a search would hand them -- each listed value, each constant, both ends
    of each range -- one at a time over the fixed ones, at load. ``output_switches``: refuse a search over
    :data:`OUTPUT_SWITCHES` (the classifier rung ``sklearn``; the regressor rung ``sklearn_regressor`` has no
    probabilities to switch).

    Raises
    ------
    ValueError
        Scikit-learn's own message, prefixed with where the value is.
    """
    from riseup.models.tabular import models as table_models

    estimator = params.get("estimator")
    fixed = dict(params.get("estimator_params") or {})
    if not isinstance(estimator, str):
        return  # the domain gate (check_domains) has refused it already
    try:
        table_models.validate_estimator_params(estimator, fixed)
    except ValueError as error:
        raise ValueError(f"params.estimator_params: {error}") from None
    prefix = "estimator_params."
    for i, alternative in enumerate((search or {}).get("space") or []):
        where = "search" + (f" (one_of[{i}])" if len(search["space"]) > 1 else "")
        for name, entry in alternative.items():
            if not name.startswith(prefix) or name.count(".") != 1:
                continue
            leaf = name[len(prefix):]
            if output_switches and leaf in OUTPUT_SWITCHES:
                # A switch, like early stopping (search.SWITCHES): whether the estimator gives probabilities or
                # scores decides which metrics can be computed on every trial, so every trial must share it.
                raise ValueError(f"{where}: {name} switches the estimator between probabilities and scores "
                                 f"(predict_proba or decision_function), which every trial must share, since the "
                                 "tracked metrics are computed on each one; set it in params")
            if entry["kind"] == "choice":
                values = list(entry["values"])
            elif entry["kind"] == "constant":
                values = [entry["value"]]
            else:
                values = [entry["low"], entry["high"]]
            for value in values:
                try:
                    table_models.validate_estimator_params(estimator, {**fixed, leaf: value})
                except ValueError as error:
                    raise ValueError(f"{where}: {name}: {error}") from None


def _covariate_sets(value: t.Any) -> dict[str, CovariateSet]:
    """``covariate_sets`` checked for shape: what a spec can get wrong without a dictionary."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        _fail('covariate_sets must map set names to {"inputs": {...}} objects')
    out: dict[str, CovariateSet] = {}
    for name, body in value.items():
        if not isinstance(name, str) or not pre_schema.ID_PATTERN.fullmatch(name):
            _fail(f"a covariate set's name must be letters, digits, '.', '_' or '-', got {name!r}")
        where = f"covariate_sets[{name!r}]"
        if not isinstance(body, dict):
            _fail(f"{where} must be an object")
        unknown = sorted(set(body) - set(_SET_FIELDS))
        if unknown:
            _fail(f"{where} has unknown field(s) {unknown}; a set holds {sorted(_SET_FIELDS)}")
        inputs = body.get("inputs")
        if not isinstance(inputs, dict) or not inputs:
            _fail(f"{where}.inputs must map each covariate to its max_age_days (a whole number of days, or "
                  "null for any age); there is no default")
        for key in inputs:
            if not isinstance(key, str) or not key:
                _fail(f"{where}.inputs: {key!r} is not a covariate name")
        exempt = body.get("exempt") or []
        if not isinstance(exempt, list) or not all(isinstance(e, str) and e for e in exempt):
            _fail(f"{where}.exempt must be a list of covariate names")
        if len(set(exempt)) != len(exempt):
            _fail(f"{where}.exempt names a covariate twice")
        reason = body.get("reason")
        if exempt and (not isinstance(reason, str) or not reason.strip()):
            _fail(f"{where} exempts {exempt} from the leakage rule and states no reason; an exemption is "
                  "recorded with why it is made: give it a \"reason\"")
        if not exempt and reason is not None:
            _fail(f"{where} states a reason but exempts nothing; a reason belongs to an exemption")
        permute = body.get("permute")
        if permute is not None and permute not in PERMUTATIONS:
            _fail(f"{where}.permute must be one of {list(PERMUTATIONS)} (a null reference) or absent, got {permute!r}")
        out[name] = CovariateSet(name=name, inputs=tuple(inputs.items()), exempt=tuple(exempt),
                                 reason=reason if exempt else None, permute=permute)
    return out


def _night_sets(value: t.Any) -> dict[str, NightSet]:
    """``night_sets`` checked: each set's fields, columns and statistics, against the closed lists of ``nights``."""
    from riseup.preprocessing.windowing import nights

    if value is None:
        return {}
    if not isinstance(value, dict):
        _fail('night_sets must map set names to {"columns": [...], "statistics": [...], "min_nights": n} objects')
    out: dict[str, NightSet] = {}
    for name, body in value.items():
        if not isinstance(name, str) or not pre_schema.ID_PATTERN.fullmatch(name):
            _fail(f"a night set's name must be letters, digits, '.', '_' or '-', got {name!r}")
        where = f"night_sets[{name!r}]"
        if not isinstance(body, dict):
            _fail(f"{where} must be an object")
        unknown = sorted(set(body) - set(_NIGHT_SET_FIELDS))
        if unknown:
            _fail(f"{where} has unknown field(s) {unknown}; a night set holds {list(_NIGHT_SET_FIELDS)}")
        missing = [f for f in _NIGHT_SET_FIELDS if f not in body]
        if missing:
            _fail(f"{where} is missing {missing}: each decides what the summaries mean, so none has a default")
        # The request's checks are the summary's own (nights.check_request), so a spec and a call refuse alike.
        try:
            columns, statistics, min_nights = nights.check_request(body["columns"], body["statistics"],
                                                                   body["min_nights"])
        except ValueError as error:
            _fail(f"{where}: {error}")
        out[name] = NightSet(name=name, columns=tuple(columns), statistics=tuple(statistics), min_nights=min_nights)
    return out


def _embedding_set_names(value: t.Any) -> list[str]:
    """``embedding_sets``' names, its form checked: an object of objects, each name an identifier that is not a run
    id (an ``embeddings:<run id>`` source reads that run, pinned, so a set of that name could not be told from it)."""
    if value is None:
        return []
    if not isinstance(value, dict):
        _fail('embedding_sets must map set names to {"embedder": ..., "params": {...}, "channels": [...], '
              '"transforms": {...}} objects')
    for name in value:
        if not isinstance(name, str) or not pre_schema.ID_PATTERN.fullmatch(name):
            _fail(f"an embedding set's name must be letters, digits, '.', '_' or '-', got {name!r}")
        if schema.RUN_ID_PATTERN.fullmatch(name):
            _fail(f"embedding set {name!r} has the form of a run id: an embeddings:<run id> source reads that run, "
                  "pinned; name the set otherwise")
    return list(value)


def _embedding_sets(value: t.Mapping[str, t.Any], unit: task_spec.UnitSpec) -> dict[str, EmbeddingSet]:
    """``embedding_sets`` checked at the task's window shape: each set's fields, embedder, settings, channels and
    transforms, and that its embedder reads the task's windows (``foundation.cache.build_embedder``, which imports
    no torch). A set refused here is refused before anything is saved or computed."""
    from riseup.models.foundation import base as foundation
    from riseup.models.foundation import cache as foundation_cache

    out: dict[str, EmbeddingSet] = {}
    for name, body in value.items():
        where = f"embedding_sets[{name!r}]"
        if not isinstance(body, dict):
            _fail(f"{where} must be an object")
        unknown = sorted(set(body) - set(_EMBEDDING_SET_FIELDS))
        if unknown:
            _fail(f"{where} has unknown field(s) {unknown}; an embedding set holds {list(_EMBEDDING_SET_FIELDS)}")
        missing = [f for f in _EMBEDDING_SET_FIELDS if f not in body]
        if missing:
            _fail(f"{where} is missing {missing}: each decides what the vectors mean, so none has a default")
        embedder, params, channels, transforms = (body[f] for f in _EMBEDDING_SET_FIELDS)
        if not isinstance(embedder, str):
            _fail(f"{where}.embedder names an embedder, got {embedder!r}")
        if not isinstance(params, dict):
            _fail(f"{where}.params must be an object of the embedder's settings, got {params!r}")
        if not isinstance(channels, list) or not all(isinstance(c, str) for c in channels):
            _fail(f"{where}.channels must be a list of epoch columns, got {channels!r}")
        if not isinstance(transforms, dict):
            _fail(f"{where}.transforms must map each channel to its transform, got {transforms!r}")
        try:
            model, ordered = foundation_cache.build_embedder(
                embedder, params, channels=channels, transforms=transforms, epoch_length_s=int(unit.epoch_length_s),
                window_len=int(unit.length))
        except (foundation.EmbedderError, ValueError) as error:
            _fail(f"{where}: {error}")
        out[name] = EmbeddingSet(name=name, embedder=embedder,
                                 params=tuple((key, params[key]) for key in model.params()),
                                 channels=tuple(channels), transforms=tuple(ordered.items()))
    return out


def _sets_read(raw_rungs: t.Any, kind: str = "covariates") -> dict[str, list[str]]:
    """Set name -> the rungs (as the spec names them) whose sources read it as ``<kind>:<set>`` (``covariates``,
    ``nights`` or ``embeddings``; an ``embeddings`` source naming a run id reads that run, pinned, and no set).
    Malformed rungs are left to :func:`_rungs`."""
    out: dict[str, list[str]] = {}
    for rung, body in (raw_rungs or {}).items() if isinstance(raw_rungs, dict) else ():
        sources = body.get("sources") if isinstance(body, dict) else None
        for text in sources if isinstance(sources, list) else ():
            try:
                source = tabular.parse_source(text)
            except ValueError:
                continue
            if source.kind == kind and not (kind == "embeddings" and schema.RUN_ID_PATTERN.fullmatch(source.name)):
                out.setdefault(source.name, []).append(rung)
    return out


def _rungs_with_several_sets(raw_rungs: t.Any) -> dict[str, list[str]]:
    """Rung -> the covariate sets it reads, for each rung reading more than one."""
    per_rung: dict[str, list[str]] = {}
    for name, rungs in _sets_read(raw_rungs).items():
        for rung in dict.fromkeys(rungs):
            per_rung.setdefault(rung, []).append(name)
    return {rung: sets for rung, sets in per_rung.items() if len(sets) > 1}


def _check_declarations(task: task_spec.TaskSpec, rungs: t.Sequence[str], task_field: t.Any) -> None:
    """A covariates rung needs the task's and every report group's ``defined_by``."""
    where = task_field if isinstance(task_field, str) else "the task spec"
    if task.defined_by is None:
        _fail(f"rung(s) {sorted(rungs)} read covariates, and the task spec declares no \"defined_by\": add to {where} "
              "the families whose records decide who is a case or a control, e.g. \"defined_by\": [\"family_a\"]")
    bare = [name for name, _ in task.report_groups if task.group_defined_by(name) is None]
    if bare:
        _fail(f"rung(s) {sorted(rungs)} read covariates, and report group(s) {bare} declare no \"defined_by\": in "
              f"{where}, write each as {{\"states\": [...], \"defined_by\": [...]}}, naming what its subset adds to "
              "the task's ([] when it adds nothing)")


def load_experiment(
    source: str | pathlib.Path | t.Mapping[str, t.Any],
    *,
    overrides: t.Sequence[str] = (),
    only_rungs: t.Sequence[str] | None = None,
) -> ExperimentSpec:
    """Read an experiment spec, apply ``--set`` overrides and a ``--rungs`` subset, and check it.

    Parameters
    ----------
    source : path or mapping
        The JSON file, or its parsed content. A relative ``task`` path is read
        from the working directory, else beside the experiment file.
    overrides : sequence of str
        ``path=value`` items (:func:`apply_overrides`), applied before checking
        and kept in the recorded spec, so they change the ``analysis_id``.
    only_rungs : sequence of str, optional
        Rung names as the spec writes them (before seed expansion): only these
        run, and only these are in the recorded spec. A ``choose_among``
        keeps the names among them, and is refused when it keeps none.

    Raises
    ------
    ExperimentError
        Anything the spec gets wrong, naming the field.
    """
    base_dir = None
    if isinstance(source, (str, pathlib.Path)):
        base_dir = pathlib.Path(source).resolve().parent
        try:
            raw = json.loads(pathlib.Path(source).read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            _fail(f"{source} is not valid JSON: {error}")
    else:
        raw = copy.deepcopy(dict(source))
    if not isinstance(raw, dict):
        _fail("an experiment spec is a JSON object")
    raw = apply_overrides(raw, overrides)
    retired = [k for k in RETIRED_FIELDS if k in raw]
    if retired:
        _fail(f"field(s) {retired} are retired: {RETIRED_FIELDS_NOTE}")
    unknown = sorted(set(raw) - set(_REQUIRED) - set(_OPTIONAL))
    if unknown:
        _fail(f"unknown field(s) {unknown}; an experiment spec holds {sorted(_REQUIRED + _OPTIONAL)}")
    missing = [k for k in _REQUIRED if k not in raw]
    if missing:
        _fail(f"missing required field(s) {missing}: each changes what a result means, so none has a default")
    if raw.get("search") is not None:
        _fail('search is a rung\'s field, since a space is a model\'s: move it into the rung '
              '("rungs": {"<name>": {"model": ..., "search": {...}}})')

    # Covariate sets are checked on the whole spec, before a --rungs subset drops any rung.
    covariate_sets = _covariate_sets(raw.get("covariate_sets"))
    read = _sets_read(raw["rungs"])
    undeclared = {name: rungs for name, rungs in read.items() if name not in covariate_sets}
    if undeclared:
        _fail("; ".join(f"rung(s) {rungs} read covariates:{name}, which covariate_sets does not declare"
                        for name, rungs in undeclared.items()))
    # One set per rung: a set is how a rung's covariates are declared, and the leakage
    # rule (an exemption holds only exempt names) is checked set by set, so a second
    # covariates source would let an exemption ride beside a non-exempt set.
    doubled = _rungs_with_several_sets(raw["rungs"])
    if doubled:
        _fail("; ".join(f"rung {rung!r} reads {len(sets)} covariate sets {sets}" for rung, sets in doubled.items())
              + ": a rung reads one covariates source; merge them into one set in covariate_sets (an "
              "exempt covariate is read in a set of its own, by a rung of its own)")
    unread = [name for name in covariate_sets if name not in read]
    if unread:
        _fail(f"covariate set(s) {unread} are read by no rung; name each in a rung's sources "
              "(\"covariates:<set>\") or remove it")
    # Night sets likewise, on the whole spec; a rung may read several (their columns differ by name).
    night_sets = _night_sets(raw.get("night_sets"))
    nights_read = _sets_read(raw["rungs"], kind="nights")
    undeclared = {name: rungs for name, rungs in nights_read.items() if name not in night_sets}
    if undeclared:
        _fail("; ".join(f"rung(s) {rungs} read nights:{name}, which night_sets does not declare"
                        for name, rungs in undeclared.items()))
    unread = [name for name in night_sets if name not in nights_read]
    if unread:
        _fail(f"night set(s) {unread} are read by no rung; name each in a rung's sources (\"nights:<set>\") or "
              "remove it")

    # Embedding sets' names are checked now; their cross-checks against the rungs run once the task is read (a novelty
    # task refuses the field first), on every rung of the spec, before a --rungs subset is applied to them.
    embedding_names = _embedding_set_names(raw.get("embedding_sets"))
    all_rungs = copy.deepcopy(raw["rungs"])

    if only_rungs is not None:
        wanted = list(only_rungs)
        absent = [r for r in wanted if r not in (raw["rungs"] or {})]
        if absent:
            _fail(f"--rungs names {absent}, which the spec does not hold; it holds {sorted(raw['rungs'])}")
        raw["rungs"] = {k: v for k, v in raw["rungs"].items() if k in wanted}
        among = raw.get("choose_among")
        if isinstance(among, list) and all(isinstance(v, str) for v in among):
            # choose_among keeps the names --rungs keeps, so a subset is chosen among the same rungs the
            # spec chooses among; a subset holding none of them has nothing to choose, and is refused.
            raw["choose_among"] = [v for v in among if v in raw["rungs"]]
            if not raw["choose_among"]:
                _fail(f"--rungs {wanted} keeps none of the rungs choose_among names ({among}), so nothing would "
                      "compete in the overall choice; keep one of them, or set choose_among with --set")
        read = _sets_read(raw["rungs"])
        covariate_sets = {name: body for name, body in covariate_sets.items() if name in read}
        nights_read = _sets_read(raw["rungs"], kind="nights")
        night_sets = {name: body for name, body in night_sets.items() if name in nights_read}

    task_field = raw["task"]
    try:
        if isinstance(task_field, dict):
            task = task_spec.load(task_field)
        elif isinstance(task_field, str):
            task = task_spec.load(_resolve_task_path(task_field, base_dir))
        else:
            _fail("task is a task spec's path or its content")
    except FileNotFoundError as error:
        _fail(f"task: no such task spec ({error})")
    except task_spec.TaskSpecError as error:
        _fail(f"task: {error}")
    novelty = _novelty_fields(raw, task)

    # Embedding sets on the whole spec: a rung reading an undeclared set, and a set no rung reads, are refused;
    # --rungs then keeps the sets its rungs read, each checked at the task's window shape.
    embeddings_read = _sets_read(all_rungs, kind="embeddings")
    undeclared = {name: rungs for name, rungs in embeddings_read.items() if name not in embedding_names}
    if undeclared:
        _fail("; ".join(f"rung(s) {rungs} read embeddings:{name}, which embedding_sets does not declare (an "
                        "embeddings source names a declared set, or a run id)" for name, rungs in undeclared.items()))
    unread = [name for name in embedding_names if name not in embeddings_read]
    if unread:
        _fail(f"embedding set(s) {unread} are read by no rung; name each in a rung's sources (\"embeddings:<set>\") "
              "or remove it")
    kept_embeddings = [name for name in embedding_names if name in _sets_read(raw["rungs"], kind="embeddings")]
    embedding_sets = _embedding_sets({name: raw["embedding_sets"][name] for name in kept_embeddings}, task.unit)

    protocol = raw["protocol"]
    if protocol in RETIRED_PROTOCOLS:
        replacement, inner_of = RETIRED_PROTOCOLS[protocol]
        _fail(f"protocol {protocol!r} is retired: write "
              f"\"protocol\": \"{replacement}\"" + (f" with \"inner\": \"{inner_of}\"" if inner_of else "")
              + f". The protocols are {PROTOCOLS}")
    if protocol not in PROTOCOLS:
        _fail(f"protocol must be one of {PROTOCOLS}, got {protocol!r}")
    declared = presets.get(task.task).protocols
    if protocol not in declared:
        # A preset says which protocols its question may be answered by.
        _fail(f"protocol {protocol!r} is not one the task's preset {task.task!r} declares: it declares "
              f"{list(declared)}")
    inner = raw.get("inner")
    if protocol == "nested_cv":
        if inner is None:
            _fail(f"protocol 'nested_cv' needs \"inner\": one of {INNERS} (how each outer round chooses: on its "
                  "select part, or by an inner cross-validation); it decides the result, so it has no default")
        if inner not in INNERS:
            _fail(f"inner must be one of {INNERS}, got {inner!r}")
    elif "inner" in raw:
        _fail(f"inner belongs to protocol 'nested_cv'; protocol {protocol!r} has no inner rounds to choose by")
    weighting = raw["weighting"]
    if weighting not in fit_verb.WEIGHTINGS:
        _fail(f"weighting must be one of {fit_verb.WEIGHTINGS}, got {weighting!r}")
    agg = raw["level_aggregation"]
    if novelty is not None:
        # The alarm policy is this task's aggregation over days, and nothing is fitted across people to weight.
        if weighting != "none":
            _fail(f"a novelty experiment's weighting is \"none\": nothing is fitted across people (got {weighting!r})")
        if agg is not None:
            _fail("a novelty experiment's level_aggregation is null: the alarm policy is its aggregation over days "
                  f"(got {agg!r})")
        agg = {"units": None, "blocks": None}
    elif not isinstance(agg, dict) or set(agg) != {"units", "blocks"}:
        _fail('level_aggregation must be {"units": <aggregator>, "blocks": <block aggregation>}')
    elif agg["blocks"] not in BLOCK_AGGREGATIONS:
        _fail(f"level_aggregation.blocks must be one of {BLOCK_AGGREGATIONS}, got {agg['blocks']!r}")
    elif not isinstance(agg["units"], str):
        _fail("level_aggregation.units names an aggregator of riseup.analysis.aggregate")
    seed = raw["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int):
        _fail(f"seed must be a whole number, got {seed!r}")
    metrics = raw["metrics"]
    if not isinstance(metrics, dict) or "report" not in metrics:
        _fail('metrics must be {"report": [...], "threshold_policy": ...}')
    unknown = sorted((key for key in metrics if key not in METRICS_FIELDS), key=str)
    if unknown:
        _fail(f"unknown key(s) {unknown} in metrics; metrics holds {list(METRICS_FIELDS)}")
    report = metrics["report"]
    if not isinstance(report, (list, tuple)) or not all(isinstance(name, str) for name in report):
        _fail(f"metrics.report is a list of metric names, got {report!r}")
    metrics = {"report": list(report), "threshold_policy": metrics.get("threshold_policy")}
    policy = metrics["threshold_policy"]
    tuned = False
    if policy is not None:
        if not isinstance(policy, dict) or policy.get("policy") not in THRESHOLD_POLICIES:
            _fail(f"metrics.threshold_policy must be null or {{\"policy\": one of {THRESHOLD_POLICIES}, ...}}")
        tuned = policy["policy"] == "tuned"
        if protocol == "apply":
            # An applied model decides by the rule kept with it (kept.json's decision_rule, recorded in each
            # application); an apply experiment states none of its own, and tuned/train_prevalence fit nothing here.
            _fail(f"protocol 'apply' takes no threshold policy (got {policy['policy']!r}): each kept model decides by "
                  "the decision rule kept with it, which its application records; write "
                  "\"threshold_policy\": null and report metrics that read the scores")
        if protocol == "descriptive":
            _fail(f"protocol 'descriptive' chooses nothing, a threshold included: write "
                  f"\"threshold_policy\": null (got {policy['policy']!r})")
        if tuned and protocol == "nested_cv" and inner == "holdout":
            _fail("a tuned threshold under nested_cv with inner \"holdout\" is refused: each round "
                  "would keep its chosen select model unrefitted while the final "
                  "model is a refit on every part, so the rounds would validate another procedure than the one "
                  "kept. Use inner \"cv\" (the rounds and the final model both refit, and the threshold comes from "
                  "the pooled inner out-of-fold predictions), or another threshold policy")
        if policy["policy"] == "fixed" and not isinstance(policy.get("value"), (int, float)):
            _fail("a fixed threshold policy states its value")
        if task.kind != "binary":
            _fail("a threshold policy is for a binary task" + (": a novelty detector's threshold is calibrated to "
                  "the false-alarm budget on the selection data, so write \"threshold_policy\": null"
                  if novelty is not None else ""))
    bootstrap = raw["bootstrap"]
    if not isinstance(bootstrap, dict) or set(bootstrap) != {"n", "seed"}:
        _fail('bootstrap must be {"n": <resamples>, "seed": <seed>}')
    # Checked here, as the top-level seed is, so a value the scoring cannot use is refused before anything is fitted:
    # n draws per interval (0: scores with no interval), and the seed numpy's generator takes (a whole number, never
    # negative).
    if isinstance(bootstrap["n"], bool) or not isinstance(bootstrap["n"], int) or bootstrap["n"] < 0:
        _fail(f"bootstrap.n must be a whole number >= 0 (0: scores with no interval), got {bootstrap['n']!r}")
    if isinstance(bootstrap["seed"], bool) or not isinstance(bootstrap["seed"], int) or bootstrap["seed"] < 0:
        _fail(f"bootstrap.seed must be a whole number >= 0, got {bootstrap['seed']!r}")
    selection = raw.get("selection")
    if protocol == "apply":
        if "selection" in raw:
            _fail("selection belongs to the protocols that choose (single_split, nested_cv); protocol 'apply' "
                  "fits and chooses nothing: remove it")
    elif protocol == "descriptive":
        if "selection" in raw:
            _fail("selection belongs to the protocols that choose (single_split, nested_cv); protocol "
                  "'descriptive' chooses nothing: every rung is fitted on and read on the "
                  "same people, so several settings are several rungs, each reported: remove it")
    elif (selection is None or not isinstance(selection, dict) or not {"metric", "level"} <= set(selection)
          or not set(selection) <= set(SELECTION_FIELDS) or not selection.get("metric") or not selection.get("level")):
        _fail(f"protocol {protocol!r} always chooses, at least among its rungs, so the target is required and "
              'has no default: "selection": {"metric": ..., "level": "unit" | "person"} '
              '(optionally "goal": "maximize" | "minimize")')
    elif "goal" in selection and selection["goal"] not in GOALS:
        # The gate: a goal is checked against the registry's direction (riseup.experiments);
        # one that is not a direction is refused here.
        _fail(f"selection.goal is one of {list(GOALS)}, got {selection['goal']!r}: it states the direction the "
              f"metric registry gives {selection['metric']!r}, and is refused when it contradicts it")
    # A novelty experiment fits nothing across people: nothing to refit, nothing recorded (its refit is refused).
    refit = None if novelty is not None else _refit(raw, protocol, inner=inner, tuned=tuned)
    gap = raw.get("sequence_max_gap_days", DEFAULT_SEQUENCE_MAX_GAP_DAYS)
    if isinstance(gap, bool) or not isinstance(gap, int) or gap < 0:
        _fail(f"sequence_max_gap_days must be a whole number >= 0, got {gap!r}")

    matched_dates = _matched_dates(raw.get("matched_scoring"), task)
    if covariate_sets:
        _check_declarations(task, sorted({r for rungs in read.values() for r in rungs}), task_field)

    kept: tuple[KeptRung, ...] = ()
    if protocol == "apply":
        rungs: tuple[Rung, ...] = ()
        kept = _kept_rungs(raw["rungs"])
    else:
        rungs = _rungs(raw["rungs"], seed, base_dir, task_kind=task.kind)
        _check_family_overlap(rungs, night_sets=night_sets)
    if novelty is not None:
        _check_novelty(task, protocol=protocol, selection=selection, rungs=rungs, novelty=novelty)
        # On the whole spec, before --rungs narrows it, so a spec is valid or not whatever the subset keeps.
        whole = rungs if only_rungs is None else _rungs(all_rungs, seed, base_dir, task_kind=task.kind)
        declared_grids = _check_alarm_grids(whole, rungs, novelty)
        _check_main_detector(whole, rungs, novelty)
    else:
        declared_grids = None
    fit_only = sorted({r.base for r in rungs if r.model in registry.FIT_ONLY_MODELS})
    if fit_only and protocol != "descriptive":
        # Ward assigns the keys it is fitted on and no other.
        _fail(f"rung(s) {fit_only} assign only the keys they are fitted on (no predict), so they run under protocol "
              f"'descriptive' alone, where everyone is fitted and assigned at once; not under {protocol!r}")
    if inner == "cv" and any(r.input_kind == "array" for r in rungs):
        arrays = sorted({r.base for r in rungs if r.input_kind == "array"})
        _fail(f"rung(s) {arrays} are array rungs, and their inner rounds under inner \"cv\" are not built (an "
              "array rung is fitted and searched under inner \"holdout\" and single_split); use inner \"holdout\" "
              "for them")
    bayes_arrays = sorted({r.base for r in rungs if r.input_kind == "array" and r.search is not None
                           and r.search["method"] == "bayes"})
    if protocol == "nested_cv" and bayes_arrays:
        _fail(f"rung(s) {bayes_arrays} are array rungs with a bayes search under nested_cv: its final round is one more "
              "search whose every trial is fitted K times, which is built for table rungs only. Use "
              "a grid or random search (the final setting is then read from the outer rounds' trials), or "
              "single_split")
    # An embedding set whose model is standardised with statistics fitted on each job's fit people:
    # a protocol whose rounds would fit or choose on people outside those statistics' job is refused, by
    # fitted_input_refusal (the one rule, which the Models tab asks too).
    refused_by: dict[str, set[str]] = {}
    for r in rungs:
        for read in r.sources:  # not `source`: the spec's own path, which the record names below
            parsed = tabular.parse_source(read)
            if parsed.kind != "embeddings" or parsed.name not in embedding_sets:
                continue
            why = fitted_input_refusal(_fitted_input(embedding_sets[parsed.name]), protocol=protocol, inner=inner,
                                       search_method=None if r.search is None else r.search["method"])
            if why is not None:
                refused_by.setdefault(why, set()).add(r.base)
    if refused_by.get(FITTED_INPUT_INNER_CV):
        _fail(f"rung(s) {sorted(refused_by[FITTED_INPUT_INNER_CV])} read an embedding set whose model is standardised "
              "with statistics fitted on the people a job is fitted on, never on people the job chooses on; under "
              "nested_cv with inner 'cv' every training person is a selection person in some inner round. Use inner "
              "'holdout' or single_split")
    bayes_fitted = sorted(refused_by.get(FITTED_INPUT_NESTED_BAYES, ()))
    if bayes_fitted:
        _fail(f"rung(s) {bayes_fitted} read an embedding set whose model is standardised with statistics fitted on "
              "each job's fit people, with a bayes search under nested_cv: its final round is one more search whose "
              "every trial refits an outer round's select round on the final round's inputs, whose statistics were "
              "fitted on every part, that round's select part included. Use a grid or random "
              "search (the final setting is then read from the outer rounds' trials), or single_split")
    score_arrays = sorted({r.base for r in rungs if r.input_kind == "array" and _may_schedule_on_score(r)})
    if protocol == "nested_cv" and score_arrays:
        # The final round's refusal (fit._fit_final_array), moved to loading so no outer round runs first.
        _fail(f"rung(s) {score_arrays} are networks whose learning-rate schedule follows each epoch's tuning score "
              f"(scheduler {list(registry.SCORE_SCHEDULERS)}, fixed or drawn by their search), and under nested_cv "
              "the final round is fitted on every part with no tuning data: it would replay the median of the outer "
              "rounds' rates, a rule settled but not built yet. Use another scheduler under nested_cv, or "
              "single_split, whose refit replays its one select round's rates")
    choose_among = _choose_among(raw.get("choose_among"), rungs, protocol)
    groupings = _groupings(raw.get("groupings"), task)
    if task.clustering:
        _check_clustering(task, protocol=protocol, inner=inner, selection=selection, rungs=rungs,
                          weighting=weighting)

    # The question, not where it was read from (module docstring): the task
    # file's path and the description are recorded outside the identity.
    recorded = {
        **{k: raw[k] for k in _REQUIRED if k != "task"},
        "rungs": _recorded_rungs(raw["rungs"], rungs),
        "task_spec": task.to_dict(),
        "metrics": metrics,
        "selection": selection,
        "sequence_max_gap_days": gap,
    }
    source_record = {"task": copy.deepcopy(task_field), "description": raw.get("description"),
                     "task_preset": task.task}
    if groupings:
        # Outside the identity: the groupings choose nothing, so they are recorded where the source is.
        source_record["groupings"] = list(groupings)
    if inner is not None:
        recorded["inner"] = inner
    if matched_dates != ("case_period",):
        # Recorded (and hashed) only when it differs from the case-period rule alone, so no
        # existing analysis_id moves and ["case_period"] is the same question as absent.
        recorded["matched_scoring"] = {"dates": list(matched_dates)}
    if refit is not None:
        # Resolved and written before the spec is hashed: the record says what ran,
        # and a redundant "refit": true hashes like its absence.
        recorded["refit"] = refit
    if choose_among is not None:
        # Only when set: a spec without it is the same question as before the field.
        recorded["choose_among"] = list(choose_among)
    if covariate_sets:
        # Recorded (and hashed) only when a rung reads covariates, so no existing
        # analysis_id moves. The declarations decide which strata are reported,
        # and they are outside task_spec, so they are recorded here.
        recorded["covariate_sets"] = {name: body.to_dict() for name, body in covariate_sets.items()}
        recorded["task_declarations"] = task.declarations()
    if night_sets:
        # Recorded (and hashed) only when a rung reads one, so no existing analysis_id moves.
        recorded["night_sets"] = {name: body.to_dict() for name, body in night_sets.items()}
    if embedding_sets:
        # Recorded (and hashed) only when a rung reads one, so no existing analysis_id moves; kept exactly as the
        # file holds it (--set overrides applied), the sets the kept rungs read.
        recorded["embedding_sets"] = {name: copy.deepcopy(raw["embedding_sets"][name]) for name in embedding_sets}
    if novelty is not None:
        # The novelty fields, as given (each checked here or by riseup.experiments' gate): in the identity. A
        # stream round reads each person's whole record, so no sequence gap budget is recorded.
        recorded.update(copy.deepcopy(novelty))
        recorded.pop("sequence_max_gap_days", None)
    return ExperimentSpec(
        raw=recorded, task=task, protocol=protocol, weighting=weighting, unit_aggregation=agg["units"],
        block_aggregation=agg["blocks"], rungs=rungs, selection=selection, metrics=metrics,
        bootstrap=dict(bootstrap), seed=int(seed), sequence_max_gap_days=int(gap),
        matched_dates=matched_dates, covariate_sets=covariate_sets, night_sets=night_sets, source=source_record,
        refit=refit,
        inner=inner, choose_among=choose_among, kept=kept, groupings=groupings, novelty=novelty,
        embedding_sets=embedding_sets, path=None if base_dir is None else str(pathlib.Path(source).resolve()),
        declared_alarm_grids=declared_grids,
    )


def _novelty_fields(raw: t.Mapping[str, t.Any], task: task_spec.TaskSpec) -> dict[str, t.Any] | None:
    """A novelty experiment's own fields (:data:`NOVELTY_FIELDS`), checked for their form; ``None`` for another task.

    The forms that need ``analysis`` (an alarm policy's, the budget's) are checked by ``riseup.experiments``'s gate;
    here: each required field present, ``direction`` naming day features one-sidedly (``day_features.ALL_FEATURES``;
    each rung reads the part naming its own features, ``models.novelty.experiment.rung_direction``), ``day`` its two
    keys, ``alarm_grids`` a non-empty mapping of grid names to their blocks (what is inside a grid is
    ``analysis.novelty.calibrate.parse_grid``'s, through ``riseup.experiments``' gate; which rungs name which grid,
    :func:`_check_alarm_grids`), ``quiet_period_days`` a whole number of days of at least one,
    ``readings`` a list of ``{"labelling", "classes"?}``, ``main_detector`` absent or a name (whether a detector of the
    experiment has it, :func:`_check_main_detector`), ``start_groups`` absent or its groupings
    (:func:`_start_groups`), ``control_groups`` absent or its characteristics (:func:`_control_groups`),
    ``control_windows`` absent or its names (:func:`_control_windows`),
    ``common_mode`` absent
    or one of its two forms, every key of ``models.novelty.common_mode.FIELDS`` (trailing) or of ``ANNUAL_FIELDS``
    (annual; ``common_mode.check_field``; which rungs read it is each rung's switch, :func:`_check_common_mode`).
    Refused for any other task,
    and the fields of :data:`_NOVELTY_REFUSED` refused for a novelty task.
    """
    from riseup.models.novelty import common_mode as common_mode_mod
    from riseup.models.novelty import scorer as scorer_mod
    from riseup.preprocessing.tables import daily as daily_table
    from riseup.preprocessing.windowing.features import day as day_features

    given = [k for k in NOVELTY_FIELDS if k in raw]
    if not task.novelty:
        if given:
            _fail(f"field(s) {given} are a novelty experiment's (a state task's), and this "
                  f"task is {task.task!r}: remove them")
        return None
    missing = [k for k in _NOVELTY_REQUIRED if k not in raw]
    if missing:
        _fail(f"a novelty experiment needs {missing}: each decides what its alarms mean, so none has a default "
              "(budget: the false alarms a person-year; alarm_grids: the configurations each rung's rounds are read "
              "through; direction: "
              "the features read one-sidedly, {} for none; day: the hourly step cap and wear rule; "
              f"{QUIET_PERIOD_FIELD}: the days after an alarm in which no other may fire, part of the detector and "
              "the same whatever the labelling's hot window)")
    for name, why in _NOVELTY_REFUSED.items():
        if name in raw:
            _fail(f"{name} is refused for a novelty experiment: {why}")
    direction = raw["direction"]
    if not isinstance(direction, dict) or not all(isinstance(k, str) and v in scorer_mod.DIRECTIONS
                                                  for k, v in direction.items()):
        _fail(f"direction maps a feature to one of {list(scorer_mod.DIRECTIONS)} (a feature absent is two-sided; {{}} "
              f"reads every one two-sided), got {direction!r}")
    unknown = sorted(set(direction) - set(day_features.ALL_FEATURES))
    if unknown:
        _fail(f"direction names {unknown}, which the day features do not hold: {list(day_features.ALL_FEATURES)}")
    day = raw["day"]
    if not isinstance(day, dict) or set(day) != set(DAY_FIELDS):
        _fail(f"day is {{\"max_signal_value\": <steps an hour, or null>, \"hourly_wear_rule\": <rule>}}, exactly; got "
              f"{day!r}")
    cap = day["max_signal_value"]
    if cap is not None and (isinstance(cap, bool) or not isinstance(cap, (int, float)) or not math.isfinite(cap)
                            or cap <= 0):
        _fail(f"day.max_signal_value is a positive number of steps an hour, or null for no cap; got {cap!r}")
    if day["hourly_wear_rule"] not in daily_table.HOURLY_WEAR_RULES:
        _fail(f"day.hourly_wear_rule is one of {list(daily_table.HOURLY_WEAR_RULES)}, got {day['hourly_wear_rule']!r}")
    grids = raw["alarm_grids"]
    if not isinstance(grids, dict) or not grids:
        _fail(f"alarm_grids maps each alarm grid's name to its blocks, {{<name>: [{{\"top_m\": [...], "
              f"\"alarm_policies\": [...]}}, ...]}}, at least one grid; got {grids!r}")
    for grid_name in grids:
        if not isinstance(grid_name, str) or not pre_schema.ID_PATTERN.fullmatch(grid_name):
            _fail(f"an alarm grid's name must be letters, digits, '.', '_' or '-', as a rung's, got {grid_name!r}")
    quiet = raw[QUIET_PERIOD_FIELD]
    if isinstance(quiet, bool) or not isinstance(quiet, int) or quiet < 1:
        _fail(f"{QUIET_PERIOD_FIELD} is a whole number of days of at least 1, got {quiet!r}")
    readings = raw.get("readings", [])
    if not isinstance(readings, list):
        _fail(f"readings is a list of {{\"labelling\": <state labelling>, \"classes\"?: {{...}}}}, got {readings!r}")
    seen = set()
    for entry in readings:
        if not isinstance(entry, dict) or "labelling" not in entry or not set(entry) <= {"labelling", "classes"} \
                or not isinstance(entry["labelling"], str):
            _fail(f"a reading is {{\"labelling\": <state labelling>, \"classes\"?: {{\"hot\": [...], \"cold\": [...]}}}}, "
                  f"got {entry!r}")
        classes = entry.get("classes")
        if classes is not None and (not isinstance(classes, dict) or set(classes) != set(dict(task.classes))
                                    or not all(isinstance(v, list) and v and all(isinstance(s, str) for s in v)
                                               for v in classes.values())):
            _fail(f"reading {entry['labelling']!r}: classes names the task's classes {sorted(dict(task.classes))}, each "
                  f"a non-empty list of states; got {classes!r}")
        key = json.dumps(entry, sort_keys=True)
        if key in seen:
            _fail(f"readings repeats {entry!r}")
        seen.add(key)
    fields = {"budget": copy.deepcopy(raw["budget"]), "alarm_grids": copy.deepcopy(grids),
              "direction": dict(direction), "day": dict(day),
              "readings": copy.deepcopy(readings), QUIET_PERIOD_FIELD: int(quiet)}
    if MAIN_DETECTOR_FIELD in raw:
        # Only when given, as common_mode: an experiment naming none keeps its analysis_id.
        main = raw[MAIN_DETECTOR_FIELD]
        if not isinstance(main, str) or not main:
            _fail(f"{MAIN_DETECTOR_FIELD} is the name of one of the experiment's detectors, got {main!r}; leave it out "
                  "to name none")
        fields[MAIN_DETECTOR_FIELD] = main
    if START_GROUPS_FIELD in raw:
        # Only when given, as main_detector.
        if MAIN_DETECTOR_FIELD not in raw:
            _fail(f"{START_GROUPS_FIELD} describes the main detector's results by group, and this experiment names no "
                  f"{MAIN_DETECTOR_FIELD}: name it, or leave {START_GROUPS_FIELD} out")
        fields[START_GROUPS_FIELD] = _start_groups(raw[START_GROUPS_FIELD])
    if CONTROL_GROUPS_FIELD in raw:
        # Only when given, as start_groups.
        if MAIN_DETECTOR_FIELD not in raw:
            _fail(f"{CONTROL_GROUPS_FIELD} reads the main detector's controls apart by their care, and this experiment "
                  f"names no {MAIN_DETECTOR_FIELD}: name it, or leave {CONTROL_GROUPS_FIELD} out")
        fields[CONTROL_GROUPS_FIELD] = _control_groups(raw[CONTROL_GROUPS_FIELD])
    if CONTROL_WINDOWS_FIELD in raw:
        # Only when given, as control_groups.
        if MAIN_DETECTOR_FIELD not in raw:
            _fail(f"{CONTROL_WINDOWS_FIELD} reads the main detector's alarms in windows of its controls, and this "
                  f"experiment names no {MAIN_DETECTOR_FIELD}: name it, or leave {CONTROL_WINDOWS_FIELD} out")
        fields[CONTROL_WINDOWS_FIELD] = _control_windows(raw[CONTROL_WINDOWS_FIELD])
    if "common_mode" in raw:
        # Only when given: the fields are recorded (and hashed) as returned, so an experiment without the term keeps
        # its analysis_id.
        try:
            fields["common_mode"] = common_mode_mod.check_field(raw["common_mode"])
        except ValueError as error:
            _fail(str(error))
    if "population_reference" in raw:
        # Only when given, as common_mode (whether a rung needs it is _check_novelty's, once the rungs are read).
        from riseup.models.novelty import population_reference as reference_mod

        try:
            fields["population_reference"] = reference_mod.check_field(raw["population_reference"])
        except ValueError as error:
            _fail(str(error))
    if "contrast" in raw:
        # Only when given, as population_reference (whether a rung needs it is _check_novelty's).
        from riseup.models.novelty import contrast as contrast_mod

        try:
            fields["contrast"] = contrast_mod.check_field(raw["contrast"])
        except ValueError as error:
            _fail(str(error))
    return fields


def _start_groups(raw: t.Any) -> dict[str, dict[str, t.Any]]:
    """The groups the main detector's results are described in (:data:`START_GROUPS_FIELD`), checked for their form.

    ``{<grouping>: {"column": <participants column>, "groups": {<group>: [<value>, ...], ...}, "others"?: <group>}}``,
    where ``others`` names the group of everyone in none of ``groups``, a missing value included; or
    ``{<grouping>: {"column": <a year of birth>, "ages": [<age>, ...]}}``, the ages that open each band after the
    first. For example ``{"age": {"column": "year_of_birth", "ages": [45, 65]}, "device": {"column": "own_device",
    "groups": {"own": [true]}, "others": "provided"}}``. Whether the participants file holds the columns, and values of
    their kind, is checked where the experiment is run (``experiments.novelty.start_groups``).

    Raises
    ------
    ExperimentError
        Another form; a name that is not letters, digits, ``.``, ``_`` or ``-``; two groups of one name; a value in two
        groups of one grouping; ages that are not whole, positive and increasing.
    """
    form = ("{<grouping>: {\"column\": <participants column>, \"groups\": {<group>: [<value>, ...]}, \"others\"?: "
            "<group>}} or {<grouping>: {\"column\": <a year of birth>, \"ages\": [<age>, ...]}}")
    if not isinstance(raw, dict) or not raw:
        _fail(f"{START_GROUPS_FIELD} is {form}, at least one grouping; got {raw!r}")

    def named(value: t.Any) -> bool:
        return isinstance(value, str) and pre_schema.ID_PATTERN.fullmatch(value) is not None

    for grouping, field in raw.items():
        where = f"{START_GROUPS_FIELD} {grouping!r}"
        if not named(grouping) or not isinstance(field, dict) or frozenset(field) not in _START_GROUP_FORMS:
            _fail(f"{START_GROUPS_FIELD} is {form}, a name of letters, digits, '.', '_' or '-'; got {grouping!r}: "
                  f"{field!r}")
        if not isinstance(field["column"], str) or not field["column"]:
            _fail(f"{where}: column names a participants column, got {field['column']!r}")
        if "ages" in field:
            ages = field["ages"]
            if not isinstance(ages, list) or not ages or any(
                    isinstance(a, bool) or not isinstance(a, int) or a < 1 for a in ages) or ages != sorted(set(ages)):
                _fail(f"{where}: ages are whole and increasing, each the first age of a band, got {ages!r}")
            continue
        groups = field["groups"]
        if not isinstance(groups, dict) or not groups or not all(
                isinstance(values, list) and values and all(isinstance(v, (str, int, float)) for v in values)
                for values in groups.values()):
            _fail(f"{where}: groups maps each group's name to the values in it, at least one each; got {groups!r}")
        names = [*groups, *((field["others"],) if "others" in field else ())]
        if not all(map(named, names)) or len(set(names)) != len(names):
            _fail(f"{where}: each group has a name of its own, of letters, digits, '.', '_' or '-'; got {names!r}")
        values = [(isinstance(v, bool), v) for held in groups.values() for v in held]
        if len(set(values)) != len(values):
            _fail(f"{where}: a value is named twice, and a person is in one group of a grouping; got {groups!r}")
    return copy.deepcopy(dict(raw))


def _control_groups(raw: t.Any) -> dict[str, str]:
    """The characteristics the main detector's controls are read apart by (:data:`CONTROL_GROUPS_FIELD`), checked for
    their form.

    ``{<characteristic>: <rule>}``: for example ``{"antidepressant": "yes_no", "visit_days": "thirds"}``. Whether the
    split has a table of its controls' care, whether it holds the characteristics for the task's labelling, and
    whether each is of the kind its rule reads, is checked where the experiment is run
    (``experiments.novelty.control_groups``).

    Raises
    ------
    ExperimentError
        Another form, or a rule that ``preprocessing.outcomes.control_care.RULES`` does not name.
    """
    from riseup.preprocessing.outcomes import control_care

    if not isinstance(raw, dict) or not raw or not all(
            isinstance(name, str) and pre_schema.ID_PATTERN.fullmatch(name) for name in raw):
        _fail(f"{CONTROL_GROUPS_FIELD} is {{<characteristic>: <rule>}}, at least one characteristic of the split's table "
              f"of its controls' care; got {raw!r}")
    unknown = {name: rule for name, rule in raw.items() if not isinstance(rule, str) or rule not in control_care.RULES}
    if unknown:
        _fail(f"{CONTROL_GROUPS_FIELD}: each characteristic is read by one of {list(control_care.RULES)}, got {unknown!r}")
    return dict(raw)


def _control_windows(raw: t.Any) -> list[str]:
    """The windows of its controls the main detector's alarms are read in (:data:`CONTROL_WINDOWS_FIELD`), checked for
    their form: a list of names, for example ``["new_job", "before_exam"]``. Whether the split has a table of its
    controls' windows, and whether it holds the names for the task's labelling, is checked where the experiment is run
    (``experiments.novelty.control_windows``).

    Raises
    ------
    ExperimentError
        Another form; no name; a name twice.
    """
    if not isinstance(raw, list) or not raw or not all(
            isinstance(name, str) and pre_schema.ID_PATTERN.fullmatch(name) for name in raw) or len(set(raw)) != len(raw):
        _fail(f"{CONTROL_WINDOWS_FIELD} is a list of names of the split's table of its controls' windows, at least one "
              f"and each once; got {raw!r}")
    return list(raw)


def _check_novelty(task: task_spec.TaskSpec, *, protocol: str, selection: dict | None, rungs: t.Sequence[Rung],
                   novelty: t.Mapping[str, t.Any] | None = None) -> None:
    """What a novelty experiment refuses beside its own fields."""
    if protocol == "apply":
        _fail("applying a kept novelty detector to another root is declared and refused until a second cohort is "
              "integrated: run it under single_split here")
    if protocol != "single_split":
        _fail(f"a novelty experiment runs under single_split, not {protocol!r}")
    if selection is None or selection.get("level") != schema.EPISODE:
        _fail(f"a novelty experiment chooses at the level of its starts: \"selection\": {{\"metric\": ..., \"level\": "
              f"\"{schema.EPISODE}\"}}, got {selection!r}")
    for rung in rungs:
        if rung.input_kind != "stream":
            _fail(f"rung {rung.base!r}: {rung.model!r} is not a stream model; a novelty task's rungs are per-person "
                  "detectors (registry: input kind 'stream')")
    _check_population_reference(rungs, novelty)
    _check_contrast(rungs, novelty)
    _check_recent_change(rungs, novelty)
    _check_common_mode(rungs, novelty)


def _check_alarm_grids(whole: t.Sequence[Rung], rungs: t.Sequence[Rung],
                       novelty: dict[str, t.Any]) -> dict[str, t.Any]:
    """The experiment's alarm grids against its rungs, on ``whole`` (every rung of the spec as written, before a
    ``--rungs`` subset): each rung names a declared grid, each grid is named by a rung, and the rungs of one detector
    (``models.novelty.experiment.detectors_of``) name one grid, since the forecaster is chosen within a detector
    over one set of settings. Then ``novelty["alarm_grids"]``
    keeps the grids ``rungs`` (the subset run) name, as the record keeps them, as a subset keeps its covariate sets.
    Returns every declared grid, before the narrowing (``ExperimentSpec.declared_alarm_grids``): what is inside each
    is ``analysis.novelty.calibrate.parse_grid``'s, through ``riseup.experiments``' gate, which parses them all."""
    from riseup.models.novelty import experiment as novelty_experiment

    grids = novelty["alarm_grids"]
    undeclared: dict[str, list[str]] = {}
    for rung in whole:
        if rung.alarm_grid not in grids:
            undeclared.setdefault(str(rung.alarm_grid), [])
            if rung.base not in undeclared[str(rung.alarm_grid)]:
                undeclared[str(rung.alarm_grid)].append(rung.base)
    if undeclared:
        _fail("; ".join(f"rung(s) {names} name alarm grid {grid!r}, which alarm_grids does not declare"
                        for grid, names in undeclared.items()) + f" (it declares {sorted(grids)})")
    named = {rung.alarm_grid for rung in whole}
    unread = [name for name in grids if name not in named]
    if unread:
        _fail(f"alarm grid(s) {unread} are named by no rung: remove them, or name each in a rung's alarm_grid")
    of = {rung.base: rung.alarm_grid for rung in whole}
    for name, detector in novelty_experiment.detectors_of(whole).items():
        by_grid: dict[str, list[str]] = {}
        for base in detector.rungs:
            by_grid.setdefault(str(of[base]), []).append(base)
        if len(by_grid) > 1:
            _fail(f"detector {name!r} reads more than one alarm grid ({by_grid}): its rungs differ only in their "
                  "forecaster, and the forecaster is chosen within a detector over one set of settings, so they name "
                  "one grid")
    kept = {rung.alarm_grid for rung in rungs}
    novelty["alarm_grids"] = {name: grid for name, grid in grids.items() if name in kept}
    return copy.deepcopy(dict(grids))


def _check_main_detector(whole: t.Sequence[Rung], rungs: t.Sequence[Rung], novelty: dict[str, t.Any]) -> None:
    """The main detector (:data:`MAIN_DETECTOR_FIELD`), where the spec names one, against the detectors of ``whole``
    (every rung of the spec as written, before a ``--rungs`` subset; ``models.novelty.experiment.detectors_of``). Then
    ``novelty`` keeps it under the name the subset run gives that detector (``<kind>:<first rung>`` becomes ``<kind>``
    where the subset holds one detector of the kind), or drops it where the subset leaves out any of its rungs: which
    rung stands for a detector is chosen on the development set among all of them, so a subset holding some would draw
    the conclusion on a rung the subset picked. An experiment without its whole main detector names none, and
    describes none by group and reads none in the controls' windows (:data:`START_GROUPS_FIELD`,
    :data:`CONTROL_GROUPS_FIELD` and :data:`CONTROL_WINDOWS_FIELD` dropped with it)."""
    from riseup.models.novelty import experiment as novelty_experiment

    if MAIN_DETECTOR_FIELD not in novelty:
        return
    name = novelty.pop(MAIN_DETECTOR_FIELD)
    detectors = novelty_experiment.detectors_of(whole)
    if name not in detectors:
        _fail(f"{MAIN_DETECTOR_FIELD} names {name!r}, which is no detector of this experiment: {list(detectors)} (a "
              "detector is the rungs that differ only in their forecaster)")
    for kept_name, detector in novelty_experiment.detectors_of(rungs).items():
        if set(detector.rungs) == set(detectors[name].rungs):
            novelty[MAIN_DETECTOR_FIELD] = kept_name
    if MAIN_DETECTOR_FIELD not in novelty:
        novelty.pop(START_GROUPS_FIELD, None)
        novelty.pop(CONTROL_GROUPS_FIELD, None)
        novelty.pop(CONTROL_WINDOWS_FIELD, None)


def _check_common_mode(rungs: t.Sequence[Rung], novelty: t.Mapping[str, t.Any] | None) -> None:
    """The common-mode term's switch on each rung (``Rung.common_mode``): the experiment's ``common_mode`` field
    defines the one term, fitted once on the peers; each per-person rung says whether it reads it (``true``) or not
    (``false``), so the detectors with and without the term sit in one experiment and are compared on the same
    draws. With the field, the switch is required on every
    per-person rung and at least one says ``true``; without it, every switch is refused. A population comparator
    takes none: it compares people on the same date, so no season term applies to it."""
    from riseup.models.novelty import population_reference as reference_mod

    given = novelty is not None and "common_mode" in novelty
    comparators = sorted({r.base for r in rungs if r.model == reference_mod.MODEL_KEY and r.common_mode is not None})
    if comparators:
        _fail(f"rung(s) {comparators} are population comparators, which compare people on the same date and read no "
              "common-mode term: remove their common_mode")
    per_person = [r for r in rungs if r.model != reference_mod.MODEL_KEY]
    flagged = sorted({r.base for r in per_person if r.common_mode is not None})
    if not given:
        if flagged:
            _fail(f"rung(s) {flagged} set common_mode, and the experiment has no common_mode field (the term they "
                  "would read): remove their common_mode, or give the field")
        return
    if per_person and not flagged:
        _fail(f"the experiment gives common_mode, and its per-person rung(s) {sorted({r.base for r in per_person})} "
              "do not say whether they read it: give each \"common_mode\": true (it reads the term, as every rung "
              "did before the switch) or false (it does not)")
    missing = sorted({r.base for r in per_person if r.common_mode is None})
    if missing:
        _fail(f"rung(s) {missing} do not say whether they read the experiment's common-mode term: \"common_mode\": "
              "true or false is required on every per-person rung of an experiment with the field")
    if not any(r.common_mode for r in per_person):
        _fail("no rung reads the experiment's common-mode term (no rung's common_mode is true): remove the "
              "common_mode field")


def _check_contrast(rungs: t.Sequence[Rung], novelty: t.Mapping[str, t.Any] | None) -> None:
    """The directional contrast's rungs and field: the field is required
    when a rung's model is ``directional_contrast`` and refused otherwise; each such rung has exactly one domain of two
    or more features, none circular, each with a ``high`` or ``low`` direction in the experiment's ``direction``
    (``contrast.check_rung``; an ensemble is refused with the rung, ``contrast.refuse_members``). An experiment with
    the field and no ``common_mode`` is admitted: its target is then fitted on unadjusted features."""
    from riseup.models.novelty import contrast as contrast_mod

    contrasts = [r for r in rungs if r.model == contrast_mod.MODEL_KEY]
    given = novelty is not None and "contrast" in novelty
    if contrasts and not given:
        _fail(f"rung(s) {sorted({r.base for r in contrasts})} are directional contrasts, and the experiment has no "
              f"contrast field: it names the peers the target is fitted on, the complete days a peer needs and the "
              f"shards read, each of which decides the target (keys {list(contrast_mod.FIELDS)})")
    if given and not contrasts:
        _fail(f"contrast is the directional contrast's field, and no rung's model is {contrast_mod.MODEL_KEY!r}: "
              "remove it")
    for rung in contrasts:
        try:
            contrast_mod.check_rung(rung.base, rung.domains, dict(novelty["direction"]))
        except ValueError as error:
            _fail(str(error))


def _check_recent_change(rungs: t.Sequence[Rung], novelty: t.Mapping[str, t.Any] | None) -> None:
    """The recent change's rungs: each reads one feature, in one domain, not circular, which the experiment's
    ``direction`` reads ``low`` or ``high`` (``recent_change.check_rung``); and every setting it may run at names each
    parameter, with stretches that can hold the days asked of them and never overlap (``models.recent_change``). The
    settings are checked one by one before anything is read, so a search of them is a grid."""
    from riseup.models import search as search_mod
    from riseup.models.novelty import models as stream_models
    from riseup.models.novelty import recent_change as recent_mod

    named = (*recent_mod.SPAN_FIELDS, "compare")
    for rung in rungs:
        if rung.model != recent_mod.MODEL_KEY:
            continue
        settings: t.Iterable[t.Mapping[str, t.Any]] = [{}]
        if rung.search is not None:
            search = search_mod._normalised(rung.search)
            if search["method"] != "grid":
                _fail(f"rung {rung.base!r}: a {recent_mod.MODEL_KEY} rung's search is a grid, whose every setting is "
                      f"checked before anything is read, got {search['method']!r}")
            settings = search_mod._grid(search["space"])
        try:
            recent_mod.check_rung(rung.base, rung.domains, dict((novelty or {}).get("direction") or {}))
            for setting in settings:
                given = search_mod.merge_setting(rung.params, setting)
                missing = [name for name in named if name not in given]
                if missing:
                    raise ValueError(f"{recent_mod.MODEL_KEY} needs {missing} in params or in the search: each decides "
                                     "the scores")
                stream_models.recent_change(**{name: given[name] for name in named})
        except ValueError as error:
            _fail(str(error) if str(error).startswith("rung ") else f"rung {rung.base!r}: {error}")


def _check_population_reference(rungs: t.Sequence[Rung], novelty: t.Mapping[str, t.Any] | None) -> None:
    """The population comparator's rungs and field: the field is required when
    a rung's model is ``population_reference`` and refused otherwise. Such a rung has nothing to search: the direction
    is the planner's, which the rung and search checks refuse a rung to give, and the days it averages, where it is
    given any (``population_reference.Recent``), are part of what the detector is. A rung given them reads one feature,
    in one domain, not circular, with a direction (``recent_change.check_rung``)."""
    from riseup.models.novelty import models as stream_models
    from riseup.models.novelty import population_reference as reference_mod
    from riseup.models.novelty import recent_change as recent_mod

    for rung in rungs:
        if rung.model != reference_mod.MODEL_KEY:
            continue
        if rung.search is not None:
            _fail(f"rung {rung.base!r}: a {reference_mod.MODEL_KEY} rung has nothing to search: the days it averages, "
                  "if any, are its params'")
        given = {name: rung.params.get(name) for name in reference_mod.RECENT_FIELDS}
        try:
            stream_models.population_reference(**given)
            if given["recent_days"] is not None:
                recent_mod.check_rung(rung.base, rung.domains, dict((novelty or {}).get("direction") or {}),
                                      model=reference_mod.RECENT_FORM)
        except ValueError as error:
            _fail(str(error) if str(error).startswith("rung ") else f"rung {rung.base!r}: {error}")
    comparators = sorted({r.base for r in rungs if r.model == reference_mod.MODEL_KEY})
    given = novelty is not None and "population_reference" in novelty
    if comparators and not given:
        _fail(f"rung(s) {comparators} are population comparators, and the experiment has no population_reference "
              f"field: it names the peers, the cells, the log features and min_people, each of which decides the "
              f"table they are scored against (keys {list(reference_mod.FIELDS)})")
    if given and not comparators:
        _fail(f"population_reference is the population comparator's field, and no rung's model is "
              f"{reference_mod.MODEL_KEY!r}: remove it")


def _check_clustering(task: task_spec.TaskSpec, *, protocol: str, inner: str | None, selection: dict | None,
                      rungs: t.Sequence[Rung], weighting: str) -> None:
    """What a clustering experiment refuses at loading, naming it.

    ``weighting`` ``none`` (each key counts once; no clustering model takes
    weights); every rung a clustering rung (a key-level model: what a clustering task
    reads); ``selection.level`` ``person`` or ``participant`` (a key-level model
    has no unit reading); a permutation control only with a labelling (it
    permutes classes); ``split: null`` only under ``descriptive``; a rung's own
    selection not under ``inner: "cv"``, whose overall choice reads the search
    records its own target ranks (a limit of this build).
    """
    if weighting != "none":
        _fail(f"a clustering counts each scoring key once, and its models take no sample weights: weighting is "
              f"'none', got {weighting!r}")
    plain = sorted({r.base for r in rungs if r.level != "key"})
    if plain:
        _fail(f"rung(s) {plain} are not clustering models: a clustering task's rungs pool each scoring key's units "
              f"into one vector (models of level 'key': {registry.rung_keys(schema.CLUSTERING)})")
    if selection is not None and selection.get("level") not in ("person", "participant"):
        _fail(f"a clustering is scored per scoring key, so selection.level is 'person' (or 'participant'), checked "
              f"against the task's level {task.level!r}; got {selection.get('level')!r}")
    permuted = sorted({r.base for r in rungs if r.permute_targets is not None})
    if permuted and not task.labelled:
        _fail(f"rung(s) {permuted} permute the task's classes, and the task has no labelling: there is nothing to "
              "permute")
    if task.split is None and protocol != "descriptive":
        _fail(f"the task names no split (split: null), which the descriptive protocol alone reads; protocol "
              f"{protocol!r} fits, chooses and scores on the people a frozen split holds out from pre-training: name a "
              "split in the task")
    if protocol == "descriptive":
        _check_descriptive(rungs)
    own = sorted({r.base for r in rungs if r.selection is not None})
    if own and protocol == "nested_cv" and inner == "cv":
        _fail(f"rung(s) {own} choose by their own criterion, which is built under single_split and nested_cv with "
              "inner 'holdout' (the overall choice reads each round's selection scores); use inner 'holdout'")


def _check_descriptive(rungs: t.Sequence[Rung]) -> None:
    """What a ``descriptive`` experiment's rungs refuse: anything that chooses.

    A ``search``, a rung's own ``selection``, a permutation control (it is read
    against chance on held-out people's classes, and nothing is held out
    here), and ``keep_weights`` beyond the deployable model (there are no select
    rounds to keep). Several settings are several rungs, each reported.
    """
    for field, test, why in (
            ("search", lambda r: r.search is not None, "a search chooses a setting"),
            ("selection", lambda r: r.selection is not None, "a rung's own criterion chooses its setting"),
            ("permute_targets", lambda r: r.permute_targets is not None,
             "a permutation control is read on held-out classes, and nothing is held out"),
            ("keep_weights", lambda r: r.keep_weights != "chosen", "there are no select rounds whose weights to keep")):
        named = sorted({r.base for r in rungs if test(r)})
        if named:
            _fail(f"rung(s) {named}: {field} is refused under protocol 'descriptive', which chooses nothing and "
                  f"holds nothing out: {why}. Write several settings as several rungs")


def _check_groupings(root: paths.StorePath, names: t.Sequence[str], *, filesystem=None) -> None:
    """Each grouping a label file of states on the root, refused at planning, named.

    Reads the listing of ``labels/``, the catalogue and, where a file's entry
    lists no states, its parquet footer: a listed name with no file is
    refused, and so is a **value** label file (a number per key is no
    partition: band it into states first). A file's kind is read by the one
    reader of it with no label row read (``tasks.support._label_kind``: an
    entry listing states is a state file's, otherwise the columns decide,
    ``labeling.label_file_kind``), so a value file the package wrote, whose
    entry records its kind under ``built_from``, is refused too.
    """
    from riseup.preprocessing.outcomes import labels

    listed = labels.list_labellings(root, filesystem=filesystem)
    absent = [n for n in names if n not in set(listed["name"])]
    if absent:
        _fail(f"grouping(s) {absent} name no label file on the root (labels/<name>.parquet; held: "
              f"{sorted(listed['name'])}): make one from a participants column with riseup.run.labels, or drop it")
    catalogue = (labels.read_catalogue(root, filesystem=filesystem) or {}).get("files") or {}
    valued = []
    for name in names:
        try:
            kind = support._label_kind(root, name, catalogue.get(f"{name}.parquet") or {}, filesystem=filesystem)
        except ValueError as error:
            _fail(f"grouping {name!r}: its label file's kind cannot be read ({error})")
        if kind == "value":
            valued.append(name)
    if valued:
        _fail(f"grouping(s) {valued} are value label files (a number per key): a grouping is a partition into "
              "states, so a value is banded into states first")


def _groupings(value: t.Any, task: task_spec.TaskSpec) -> tuple[str, ...]:
    """``groupings`` checked: a clustering experiment's list of label files.

    Each a labelling's name (a label file's stem), named once; the task's own
    labelling is always read first and need not be listed (listed, it is read
    once). Whether each is a state file on the root is the plan's question
    (:func:`plan_experiment`). Nothing in ``riseup/`` names a grouping: the
    user's label files are what is read.
    """
    if value is None:
        return ()
    if not task.clustering:
        _fail("groupings are what a clustering's assignments are read against, and this "
              "task asks no clustering question")
    if (not isinstance(value, list) or not all(isinstance(v, str) and pre_schema.ID_PATTERN.fullmatch(v)
                                               for v in value) or len(set(value)) != len(value)):
        _fail("groupings must be a list of distinct labelling names (label files on the root, e.g. \"sex\", "
              f"\"age_band\"), got {value!r}")
    return tuple(v for v in value if v != task.labelling)


def _recorded_rungs(raw_rungs: t.Mapping[str, t.Any], rungs: t.Sequence[Rung]) -> dict[str, t.Any]:
    """The rungs as the record keeps them: each search in its normalised form, never as written.

    The same search, inline or in a file, with its keys in any order, is one
    question and hashes alike; where a file was read from is not part of it.
    ``keep_weights`` is recorded only when it is not the default ``"chosen"``
    (a new field enters an id only when set).
    """
    from riseup.models import kept

    out = copy.deepcopy(dict(raw_rungs))
    for rung in rungs:
        if rung.search is not None:
            out[rung.base]["search"] = copy.deepcopy(rung.search)
        if rung.pool is not None:
            # A clustering rung's pooling, resolved ("mean" by default and recorded).
            out[rung.base]["pool"] = rung.pool
        if out[rung.base].get("keep_weights") == kept.DEFAULT_KEEP_WEIGHTS:
            # The default, resolved: writing it is the same question as leaving it out.
            del out[rung.base]["keep_weights"]
        if out[rung.base].get("early_stopping_on") == DEFAULT_EARLY_STOPPING_ON:
            # Likewise: a network stopping on the selection metric is today's question, written or not.
            del out[rung.base]["early_stopping_on"]
    return out


def _refit(raw: t.Mapping[str, t.Any], protocol: str, *, inner: str | None, tuned: bool) -> bool | None:
    """The spec's ``refit``, resolved against its protocol and recorded.

    ``single_split``: whether the chosen setting is refitted on ``task_fit`` +
    ``task_select`` before it scores ``task_evaluate``. It
    defaults to ``true``, except under a ``tuned`` threshold policy, whose
    threshold is chosen on ``task_select`` with the model before the refit and
    need not suit the refit one: there it defaults to ``false``, and ``true`` is
    refused. ``nested_cv`` always refits -- with ``inner: "cv"``
    as the retired ``nested`` did, and with ``inner: "holdout"`` because its
    rounds validate the final round's model, itself a refit -- so
    ``true`` is accepted and ``false`` refused. ``apply`` fits nothing:
    ``refit`` is refused and ``None`` returned, so nothing is recorded.
    """
    if "refit" in raw and not isinstance(raw["refit"], bool):
        _fail(f"refit must be true or false, got {raw['refit']!r}")
    given = raw.get("refit")
    if protocol == "single_split":
        if given is True and tuned:
            _fail("refit is true and the threshold policy is tuned: a tuned threshold is chosen on task_select with "
                  "the model before the refit, and need not suit the refit model. Set refit to false (the default "
                  "under a tuned policy), or use another threshold policy")
        return (not tuned) if given is None else given
    if protocol == "nested_cv":
        if given is False:
            why = ("its rounds validate the final model, which is a refit on every part"
                   if inner == "holdout" else "each round refits its chosen setting on its K - 1 parts")
            _fail(f"nested_cv always refits: {why}; refit false is not a nested_cv protocol")
        return True
    if given is not None:
        if protocol == "descriptive":
            _fail("refit belongs to the protocols that choose (single_split, nested_cv); protocol 'descriptive' "
                  "fits each rung once on everyone it reads and chooses nothing: remove it")
        _fail("refit belongs to the protocols that fit (single_split, nested_cv); protocol 'apply' fits nothing")
    return None


def _kept_rungs(raw_rungs: t.Any) -> tuple[KeptRung, ...]:
    """``apply``'s rungs: each ``{"kept": <reference>}`` and nothing else."""
    from riseup.models import kept as kept_mod

    if not isinstance(raw_rungs, dict) or not raw_rungs:
        _fail('under protocol \'apply\' rungs must map rung names to {"kept": "<analysis_id>/<rung>"} objects, '
              "and name at least one")
    out = []
    for name, body in raw_rungs.items():
        _check_rung_name(name)
        if not isinstance(body, dict):
            _fail(f"rung {name!r} must be an object")
        unknown = sorted(set(body) - set(_KEPT_FIELDS))
        if unknown:
            _fail(f"rung {name!r} has field(s) {unknown}: under protocol 'apply' a rung is its kept model and "
                  f"nothing else, {{\"kept\": \"<analysis_id>/<rung>\"}} (nothing is fitted; the model's own "
                  "record of purpose says what it is)")
        reference = body.get("kept")
        if not isinstance(reference, str) or not reference.strip():
            _fail(f"rung {name!r}: under protocol 'apply' a rung names its kept model, \"kept\": "
                  "\"<analysis_id>/<rung>\" (resolved on this root) or a path to a round directory holding kept.json")
        parsed = kept_mod.parse_reference(reference)
        out.append(KeptRung(name=name, kept=reference, analysis_id=parsed[0] if parsed else None,
                            rung=parsed[1] if parsed else None))
    return tuple(out)


def _choose_among(value: t.Any, rungs: t.Sequence[Rung], protocol: str) -> tuple[str, ...] | None:
    """``choose_among`` checked: rung names as the spec writes them, no control among them."""
    if value is None:
        return None
    if protocol in ("apply", "descriptive"):
        _fail(f"choose_among narrows the overall choice among fitted rungs, and protocol {protocol!r} chooses nothing")
    if (not isinstance(value, list) or not value or not all(isinstance(v, str) for v in value)
            or len(set(value)) != len(value)):
        _fail("choose_among must be a non-empty list of distinct rung names (as the spec writes them)")
    bases = {r.base: r for r in rungs}
    unknown = [v for v in value if v not in bases]
    if unknown:
        _fail(f"choose_among names {unknown}, which the spec's rungs do not hold; they are {sorted(bases)}")
    controls = [v for v in value if bases[v].permute_targets is not None]
    if controls:
        _fail(f"choose_among names {controls}, which are permutation controls: a control models nothing, so it is "
              "shown beside the rungs and never chosen")
    return tuple(value)


def _check_family_overlap(rungs: t.Sequence[Rung], *, night_sets: t.Mapping[str, NightSet] | None = None) -> None:
    """Refuse two ``features`` sources of one store that give a column in common.

    Every rung's table sources are assembled into **one** table
    (:func:`run_experiment`), so ``features:S[descriptive]`` in one rung and
    ``features:S`` (every family) in another would give the same columns twice
    -- refused by ``tabular.assemble`` at fit time, after the plan printed. It
    is refused here instead, naming the sources. The columns are compared, not
    the families, so ``features:S[IS]`` beside ``features:S[nonparametric]`` is
    refused too (``tabular.Source.feature_columns``). The working remedy is
    disjoint columns, the broader rung naming both sources; naming one source
    in both rungs would change what the narrower rung reads. Two night sets
    giving one column (``night__TST__mean``), in one rung or in two, are
    refused the same way, naming both sets: their summaries may differ
    (another ``min_nights``) under one name.
    """
    given: dict[str, str] = {}
    for rung in rungs:
        for text in rung.sources:
            source = tabular.parse_source(text)
            if source.kind != "nights" or source.name not in (night_sets or {}):
                continue
            for column in tabular.night_columns(night_sets[source.name].record()):
                other = given.setdefault(column, source.name)
                if other != source.name:
                    _fail(f"night sets {other!r} and {source.name!r} both give the column {column!r}; every rung's "
                          "sources are assembled into one table, so a column may come from one set only. Name "
                          "each column and statistic in one set, and let a rung read both sets")
    by_store: dict[str, list[tabular.Source]] = {}
    for rung in rungs:
        for text in rung.sources:
            source = tabular.parse_source(text)
            if source.kind == "features" and all(s.text != source.text for s in by_store.get(source.name, [])):
                by_store.setdefault(source.name, []).append(source)
    for store, sources in by_store.items():
        for i, first in enumerate(sources):
            for second in sources[i + 1:]:
                shared = [c for c in first.feature_columns if c in set(second.feature_columns)]
                if shared:
                    # Named by family where whole families are shared, else by column.
                    families = sorted(set(first.families) & set(second.families))
                    whole = [c for f in families for c in tabular.FEATURE_FAMILIES[f]]
                    what = (f"famil(ies) {families}" if sorted(whole) == sorted(shared) else f"column(s) {shared}")
                    _fail(f"sources {first.text!r} and {second.text!r} both read the {what} of "
                          f"store {store!r}; every rung's sources are assembled into one table, so a column "
                          "may come from one source only. Give the sources disjoint families and columns, and "
                          "let the broader rung name both: e.g. 'features:<store>[descriptive]' in one rung, "
                          "and in the other that same source beside one naming the families it adds")


def _matched_dates(scoring: t.Any, task: task_spec.TaskSpec) -> tuple[str, ...]:
    """``matched_scoring`` checked and resolved: the rules, the primary first (module constant MATCHED_DATES)."""
    if scoring is None:
        return ("case_period",)
    if not task.matched:
        _fail("matched_scoring says how matched sets are scored, and the task spec reads none (matched is false)")
    if not isinstance(scoring, dict) or set(scoring) != {"dates"}:
        _fail('matched_scoring must be {"dates": <rule> or [<primary>, <secondary>]}')
    dates = scoring["dates"]
    dates = [dates] if isinstance(dates, str) else dates
    if (not isinstance(dates, list) or not 1 <= len(dates) <= len(MATCHED_DATES)
            or not all(isinstance(d, str) for d in dates) or len(set(dates)) != len(dates)):
        _fail(f"matched_scoring.dates must be one of {MATCHED_DATES} or a list of distinct ones, the first "
              f"primary; got {scoring['dates']!r}")
    unknown = [d for d in dates if d not in MATCHED_DATES]
    if unknown:
        _fail(f"matched_scoring.dates names {unknown}; the rules are {MATCHED_DATES}")
    return tuple(dates)


# --- the rounds -----------------------------------------------------------------------


def rounds_for(protocol: str, n_parts: int, *, inner: str | None = None) -> list[fit_verb.RoundSpec]:
    """The rounds of a protocol over *K* parts (module docstring).

    ``single_split`` is one round, read from the units' task sets rather
    than their parts (:data:`SINGLE_SPLIT_SUBSETS`; ``n_parts`` is not read);
    its scored rows carry ``fold`` 0. ``nested_cv`` is *K* outer rounds, then
    its **final** round (``outer`` :data:`FINAL_ROUND`, fitted on every part):
    with ``inner: "holdout"`` round *k* evaluates part *k*, selects on part
    (*k* + 1) mod *K* and fits on the rest; with ``inner: "cv"`` it evaluates
    part *k* and its ``inner`` rounds are each other part *j* in turn as the
    select part, fitted on the remaining *K* − 2 (the final round's inner
    rounds run over all *K* parts). ``apply`` has no rounds: nothing is fitted.
    ``descriptive`` is one round (``describe``), fitted on and assigning every
    person the task reads.

    Raises
    ------
    ExperimentError
        A retired or unknown protocol; ``nested_cv`` without an ``inner``, with
        an unknown one, or with fewer than 3 parts; an ``inner`` outside
        ``nested_cv``.
    """
    if protocol in RETIRED_PROTOCOLS:
        replacement, inner_of = RETIRED_PROTOCOLS[protocol]
        _fail(f"protocol {protocol!r} is retired: its rounds are {replacement!r}'s"
              + (f" with inner {inner_of!r}" if inner_of else ""))
    if protocol not in PROTOCOLS:
        _fail(f"protocol must be one of {PROTOCOLS}, got {protocol!r}")
    if protocol == "single_split":
        if inner is not None:
            _fail("single_split has no inner rounds")
        return [fit_verb.RoundSpec(outer=0, fit_parts=(), select_part=None, evaluate_part=None,
                                   subsets=dict(SINGLE_SPLIT_SUBSETS))]
    if protocol == "apply":
        if inner is not None:
            _fail("apply has no inner rounds")
        return []
    if protocol == "descriptive":
        if inner is not None:
            _fail("descriptive has no inner rounds")
        # One round per rung, fitted on and assigning everyone it reads.
        return [fit_verb.RoundSpec(outer=0, fit_parts=(), select_part=None, evaluate_part=None, describe=True)]
    if inner not in INNERS:
        _fail(f"nested_cv's rounds need an inner, one of {INNERS}; got {inner!r}")
    if n_parts < 3:
        _fail(f"protocol 'nested_cv' needs at least 3 parts (task_fold); the split has "
              f"{n_parts if n_parts else 'none'}"
              + (": draw it with --n-folds K" if not n_parts else ""))
    out = []
    parts = range(n_parts)
    for k in parts:
        select = (k + 1) % n_parts if inner == "holdout" else None
        fit_parts = tuple(p for p in parts if p != k and p != select)
        inner_rounds = None
        if inner == "cv":
            inner_rounds = tuple((tuple(p for p in fit_parts if p != j), j) for j in fit_parts)
        out.append(fit_verb.RoundSpec(outer=k, fit_parts=fit_parts, select_part=select, evaluate_part=k,
                                      inner=inner_rounds))
    final_inner = None
    if inner == "cv":
        final_inner = tuple((tuple(p for p in parts if p != j), j) for j in parts)
    out.append(fit_verb.RoundSpec(outer=FINAL_ROUND, fit_parts=tuple(parts), select_part=None, evaluate_part=None,
                                  inner=final_inner))
    return out


# --- the plan ----------------------------------------------------------------------------


@dataclasses.dataclass
class ExperimentPlan:
    """Everything an experiment will do, decided before anything is fitted.

    Attributes
    ----------
    root, filesystem
    spec : ExperimentSpec
    task_units : TaskUnits
        The unmatched units: what every model is fitted on and predicts.
    matched_units : TaskUnits or None
        The matched units, when the task spec asks for the matched sets.
    rounds : list of RoundSpec
        :func:`rounds_for`'s, ``nested_cv``'s final round last.
    jobs : pandas.DataFrame
        One row per **job**, a (rung, outer round): ``rung``, ``round`` (the
        index into ``rounds``), ``outer`` (the round's ``outer``: a part
        number, or :data:`FINAL_ROUND`), ``evaluate_part``, ``select_part``,
        ``fit_parts``, ``subsets``, ``refit`` (whether the job refits on its
        fit and select parts), ``run_id`` (at planning the job's first round
        in the run tree -- its select round, or its first inner round --
        where the planner can name it, ``None`` for a searched rung; after the
        run the job's **scoring round**, the one holding the evaluate part's
        predictions), ``rounds`` (``{"select": [...], "refit": ...}``: at
        planning every round an unsearched job's spec determines, the refit
        ``None`` until its count is known; after the run the round directories
        the job read), ``state`` (at planning the least complete of those
        rounds' ``runs.run_state``, :data:`UNRESOLVED` for a searched rung and
        for the final round, whose setting is chosen as the run goes; after the run
        ``fitted`` or ``skipped``), ``inner`` (the inner rounds, ``[{"fit":
        [...], "tune": j}, ...]``, under ``inner: "cv"``; ``None`` otherwise),
        ``n_trials`` (the trials the job's search runs, 1 without one) and
        ``n_fits`` (the model fits it makes, the final round's included).
        A permutation control has no job for ``nested_cv``'s final round: that
        round's one product is the kept model, and a control keeps none.
    run_specs : dict
        ``(rung name, round index) -> RunSpec``: the rung's **base spec**
        (``fit.plan_fit``; its task, learner and setting levels, the seed, what
        a select round's fit reads), from which ``fit.round_spec`` builds each
        round's. Every round of ``rounds`` for every rung, a control's final
        round included, though it is no job.
    priced : dict
        What each read costs, in bytes (``None`` when unpriced).
    store_configs : dict
        Each feature store's ``config.json`` that a table rung reads.
    build_id, unfinished_build_id : str or None
        The build of the canonical tables the experiment reads (``runs.read_build``): ``build_id`` a finished
        one's id, ``unfinished_build_id`` the id of one that never recorded itself as finished (``None`` otherwise).
        Both are in every round's id and the experiment's (:func:`identity_fields`); the second is recorded only
        where it is set, so nothing planned on a finished build moves.
    covariates : (table, dictionary) or None
        The root's covariates, the names the sets use only: read once, at
        planning, and handed to ``data/tabular.assemble``.
    covariates_source_versions : dict
        Set name -> ``covariates.source_version`` over its names.
    not_applicable : list of dict
        ``{rung, stratum, covariates, families, reason}`` per report group not
        applicable to a rung reading covariates; recorded with the
        experiment.
    weights : dict
        Rung -> the weights it keeps, estimated at planning
        (:func:`weights_estimate`): ``sets`` (how many weight sets),
        ``bytes_each`` and ``bytes``.
    applications : dict
        Under ``apply``: rung -> its planned application (``models.apply.ApplicationPlan``).
    intervals : pandas.DataFrame or None
        The root's intervals table for the units' participants and the
        columns the night sets name: read once, at planning, and handed to
        ``data/tabular.assemble`` (``None`` when no rung reads a night set).
    night_counts : dict
        Night set -> column -> how many units hold at least its ``min_nights``
        usable nights of the column: printed with the plan.
    novelty : models.novelty.experiment.NoveltyPlan or None
        A novelty experiment's people, selection subsets, quiet period, the bytes one stream round reads
        and the counts per subset (``models.novelty.experiment.plan``); ``None`` for every other experiment.
    embeddings : dict
        Embedding set -> its resolved run as plain data (:func:`embedding_plans`, :func:`_embedding_entry`):
        ``run_id``, ``embedder``, ``channels``, ``state`` (``runs.run_state``), ``n_windows``, ``series_length``
        (the slots a window holds per channel, ``base.Embedder.series_length``), ``d``, ``n_parts``,
        ``n_parts_done``, ``estimated_bytes``, ``n_not_embeddable`` and ``n_channel_unobserved`` (``None`` until
        the run is complete), and its ``runs`` (one per job for a set whose embedder fits its input on people, each
        with its ``outer``, ``n_people``, ``fitted_on``, ``run_id``, ``state``, ``n_parts`` and ``n_parts_done``;
        the one run otherwise), ``n_runs`` and ``n_runs_complete``. For a fitted set ``run_id`` is ``None``,
        ``state`` the least complete of its runs and the counts their sums (:func:`_embedding_set_entry`). A set
        not yet computed is planned and priced, never refused here; fitting refuses it (:func:`run_experiment`),
        naming :data:`EMBED_COMMAND`.
    """

    root: t.Any
    filesystem: t.Any
    spec: ExperimentSpec
    task_units: support.TaskUnits
    matched_units: support.TaskUnits | None
    rounds: list[fit_verb.RoundSpec]
    jobs: pd.DataFrame
    run_specs: dict
    priced: dict
    store_configs: dict
    cohort: str
    build_id: str | None
    split_id: str
    unfinished_build_id: str | None = None
    covariates: tuple[pd.DataFrame, dict] | None = None
    covariates_source_versions: dict[str, str] = dataclasses.field(default_factory=dict)
    not_applicable: list[dict[str, t.Any]] = dataclasses.field(default_factory=list)
    weights: dict[str, dict[str, int]] = dataclasses.field(default_factory=dict)
    applications: dict[str, t.Any] = dataclasses.field(default_factory=dict)
    intervals: pd.DataFrame | None = None
    night_counts: dict[str, dict[str, int]] = dataclasses.field(default_factory=dict)
    novelty: t.Any = None
    embeddings: dict[str, dict[str, t.Any]] = dataclasses.field(default_factory=dict)

    def unfinished_build(self) -> dict[str, str]:
        """What a record made from this plan adds beside its ``canonical_build_id``: the id of a build that never
        recorded itself as finished, under its own key; nothing for any other build (``runs.BuildRead.unfinished``)."""
        return runs.BuildRead(self.build_id, self.unfinished_build_id).unfinished()

    @property
    def embedding_runs(self) -> dict[t.Any, dict[str, str]]:
        """Job (its round's ``outer``) -> embedding set -> the run that job's ``embeddings:<set>`` sources read: a
        set's one run for every job, or, for a set whose embedder fits its input on people, the job's own
        (:func:`embedding_plans`)."""
        return {rnd.outer: self.embedding_runs_for(rnd.outer) for rnd in self.rounds}

    def embedding_runs_for(self, outer: t.Any) -> dict[str, str]:
        """Embedding set -> the run the job of round ``outer`` reads: what ``tabular.assemble`` takes for that job."""
        return {name: _run_of_job(name, entry, outer) for name, entry in self.embeddings.items()}

    @property
    def weights_bytes(self) -> int:
        """The estimate of every weight set the experiment keeps, in bytes (:func:`weights_estimate`)."""
        return int(sum(entry["bytes"] for entry in self.weights.values()))

    @property
    def not_applicable_strata(self) -> dict[str, list[str]]:
        """Rung -> the report groups not applicable to it: what ``analysis.experiment.evaluate`` takes."""
        out: dict[str, list[str]] = {}
        for entry in self.not_applicable:
            out.setdefault(entry["rung"], []).append(entry["stratum"])
        return out


def _uses_tuning(rung: Rung) -> bool:
    if rung.input_kind == "stream":
        return False
    if rung.input_kind == "array":
        return True
    if rung.level == "key":
        # A clustering model never reads its selection data in its fit; its n_clusters
        # may be searched, so it is not built here.
        return False
    model = registry.MODELS.build(rung.model, **rung.params)
    return bool(model.uses_tuning_fold)


def _check_rung_runs(rung: Rung, weighting: str) -> None:
    if rung.input_kind != "table":
        return
    accepts_weights = (registry.MODELS.get(rung.model).spec.accepts_weights if rung.level == "key"
                       else registry.MODELS.build(rung.model, **rung.params).accepts_weights)
    if weighting != "none" and not accepts_weights:
        _fail(f"rung {rung.name!r}: {rung.model!r} takes no sample weights, so it cannot be fitted with weighting "
              f"{weighting!r}; it is refused rather than fitted unweighted")


def _chooses(rung: Rung) -> bool:
    """Whether a rung's fit reads its selection data: an array rung (early stopping on the target), a table rung
    stopping early, or a search. A fixed learner is scored on the selection data without reading it."""
    return rung.input_kind == "array" or rung.search is not None or _uses_tuning(rung)


def _round_selection(rung: Rung, *, selection: dict | None, final: bool = False,
                     vote: dict | None = None) -> dict | None:
    """The base spec's ``selection``: what a select round's fit reads of its selection data; ``None`` when none.

    A table rung stopping early chooses by its validation loss; an array rung
    by the selection metric (``models/fit.py``), or by its validation loss
    when its ``early_stopping_on`` is ``"loss"`` (module docstring, *What early
    stopping watches*; the array job then passes no chooser). A search ranks its trials by
    the experiment's selection metric **after** their fits, so a trial's round
    hashes no target unless its fit stops early: the target and level enter a
    round's hash only when its fit reads them, and a
    fixed learner without early stopping hashes none. The **final** round of
    ``nested_cv`` (``final``) reads the target whenever the rung chose anything
    (a search, early stopping, an array rung): the final choice ranks the
    outer rounds' trials by it.

    ``vote`` (:func:`_vote_selection`: the aggregation and its cut-off, under
    an aggregation that decides at the threshold; ``None`` otherwise) joins the
    target wherever a fit reads it, since every selection score is then read on
    each key's share of units at the cut-off: a vote, a mean and two cut-offs
    name different rounds. Under every other aggregation nothing is added, so
    no round's id moves.
    """
    out: dict | None = None
    if rung.input_kind == "array" and rung.early_stopping_on == "loss":
        out = {"by": "validation_loss"}
    elif rung.input_kind != "table":
        out = {**selection, **(vote or {})} if selection else None
    elif _uses_tuning(rung):
        out = {"by": "validation_loss"}
    if final and _chooses(rung) and selection:
        out = {**(out or {}), "metric": selection["metric"], "level": selection["level"], **(vote or {})}
    return out


def _vote_selection(spec: ExperimentSpec) -> dict | None:
    """What a round reading the target also reads under a vote: ``{"aggregation", "threshold"}``, the unit
    aggregation and the fixed cut-off its units are compared with, when the aggregation decides at the threshold
    (``runs.VOTE_AGGREGATIONS``); ``None`` under every other aggregation (:func:`_round_selection`)."""
    if spec.unit_aggregation not in runs.VOTE_AGGREGATIONS:
        return None
    value = (spec.metrics.get("threshold_policy") or {}).get("value")
    return {"aggregation": spec.unit_aggregation, "threshold": None if value is None else float(value)}


def array_bytes(root, task: support.TaskUnits, epoch_length_s: int, n_rounds: int, filesystem) -> int | None:
    """What hydrating every round's units would read: one pass over the shards holding the task's people, per round
    (an estimate; ``None`` unpriced). An array rung's rounds, and ``riseup.run.embed``'s sets, each read once."""
    index = canonical.read_shard_index(root, "epochs", epoch_length_s=epoch_length_s, filesystem=filesystem)
    if index is None:
        per_round = budget.table_bytes(root, table="epochs", filesystem=filesystem, epoch_length_s=epoch_length_s)
        return None if per_round is None else per_round * n_rounds
    ids = set(task.units[_PID].astype(str))
    held = index.loc[index["participant_id"].astype(str).isin(ids), "shard_idx"].nunique()
    per_round = budget.estimate_read_bytes(root, n_selected=int(held), n_total=int(index["shard_idx"].nunique()),
                                           table="epochs", filesystem=filesystem, epoch_length_s=epoch_length_s)
    return None if per_round is None else per_round * n_rounds


def _store_provenance(rung: Rung, configs: dict, epoch_length_s: int, *,
                      covariate_sets: t.Mapping[str, CovariateSet] | None = None,
                      task: task_spec.TaskSpec | None = None,
                      source_versions: t.Mapping[str, str] | None = None,
                      demographics: t.Mapping[str, list[str]] | None = None,
                      participants_versions: t.Mapping[str, str] | None = None,
                      night_sets: t.Mapping[str, NightSet] | None = None,
                      embedding_sets: t.Mapping[str, EmbeddingSet] | None = None,
                      embedding_runs: t.Mapping[str, str] | None = None) -> list[dict[str, t.Any]]:
    """What a rung's run hashes about its inputs (``RunSpec.inputs``).

    A ``covariates:<set>`` entry carries the set (inputs in order, exemption,
    reason), the task's and its report groups' ``defined_by``, and the table's
    content hash over the set's names, so a changed limit, declaration or table
    is a new run. A ``demographics[...]``
    entry carries its columns by role, the lookup rules the root's
    participants file allows, in order (``demographics``: source text -> rules,
    from ``tabular.demographics_lookup``), so a file gaining ``session_id`` or
    ``timestamp`` is a new run, and the file's content version over the columns
    it reads (``participants_versions``: source text -> version, from
    ``tabular.demographics_version``), so a changed value is a new run.
    A ``nights:<set>`` entry carries the set (columns, statistics,
    ``min_nights``); the intervals it reads are a produced table, identified by
    the run's build (``canonical_build_id``, or ``unfinished_build_id`` for a
    build that never recorded itself as finished). An ``embeddings:<set>`` entry
    carries the set (:meth:`EmbeddingSet.record`) and the run it resolved to
    (``embedding_run``, from :func:`embedding_plans`), whose id hashes the
    windows and the build: a rebuild or other windows are a new learner and a
    new experiment id, as a re-swept feature set is. An ``embeddings:<run id>``
    entry, pinned, is its source text alone.
    """
    if rung.input_kind == "array":
        return fit_verb.ArraySource(channels=rung.channels, epoch_length_s=epoch_length_s).record()
    out = []
    for text in rung.sources:
        source = tabular.parse_source(text)
        entry: dict[str, t.Any] = {"source": text}
        if source.kind in ("features", "window_qc"):
            entry["config"] = configs[source.name]
        elif source.kind == "demographics":
            entry.update({"columns": dict(source.columns), "lookup": list(demographics[text]),
                          "participants_version": participants_versions[text]})
        elif source.kind == "covariates":
            declared = task.declarations()
            entry.update({
                "set": covariate_sets[source.name].record(),
                "defined_by": declared["defined_by"],
                "report_groups_defined_by": declared["report_groups"],
                "covariates_source_version": source_versions[source.name],
            })
        elif source.kind == "nights":
            entry["set"] = night_sets[source.name].record()
        elif source.kind == "embeddings" and source.name in (embedding_sets or {}):
            entry.update({"set": embedding_sets[source.name].record(),
                          "embedding_run": embedding_runs[source.name]})
        out.append(entry)
    return out


def _check_covariates(spec: ExperimentSpec, dictionary: t.Mapping) -> None:
    """Every set against the root's dictionary and the task's ``defined_by``; a warning for an unmatched declaration."""
    from riseup.preprocessing.tables import covariates as covariates_table

    task = spec.task
    for name, body in spec.covariate_sets.items():
        try:
            covariates_table.check_inputs(dictionary, dict(body.inputs))
            covariates_table.check_set(dictionary, body.names, task.defined_by, exempt=body.exempt)
        except covariates_table.CovariateSetError as error:
            _fail(f"covariate set {name!r}: {error}")
    # A declared name no covariate is made of refuses nothing: on an unfamiliar root it may be
    # right, or a typo ("heart-failure" for "heart_failure"), so it is said, not refused.
    vocabulary = {f for entry in dictionary.values() for f in entry.get("derived_from", [])}
    declared = {"the task": task.defined_by or ()}
    declared.update({f"report group {g!r}": task.group_defined_by(g) or () for g, _ in task.report_groups})
    for where, names in declared.items():
        stray = sorted(set(names) - vocabulary)
        if stray:
            warnings.warn(f"{where} declares defined_by {stray}, which no covariate's derived_from names in this "
                          "root's dictionary: a typo would refuse nothing", UserWarning, stacklevel=3)


def _not_applicable(spec: ExperimentSpec, dictionary: t.Mapping) -> list[dict[str, t.Any]]:
    """Per rung reading covariates, the report groups whose declarations meet its covariates (exempt names too)."""
    from riseup.preprocessing.tables import covariates as covariates_table

    task = spec.task
    out = []
    for rung in spec.rungs:
        names: list[str] = []
        for text in rung.sources:
            source = tabular.parse_source(text)
            if source.kind == "covariates":
                names += [n for n in spec.covariate_sets[source.name].names if n not in names]
        if not names:
            continue
        for group, _ in task.report_groups:
            combined = sorted(set(task.defined_by or ()) | set(task.group_defined_by(group) or ()))
            conflicts = covariates_table.set_conflicts(dictionary, names, combined)
            if conflicts:
                out.append({"rung": rung.name, "stratum": group, "covariates": sorted(conflicts),
                            "families": sorted({f for fams in conflicts.values() for f in fams}),
                            "reason": NOT_APPLICABLE_REASON})
    return out


def permute_persons(table: pd.DataFrame, participant_ids: t.Iterable[str], seed: int) -> pd.DataFrame:
    """A null reference's covariates table: each person of ``participant_ids`` given another's record.

    The people are sorted, a permutation drawn with ``seed``, and person *i*
    receives the rows of the person the permutation sends to *i*; rows of anyone
    outside ``participant_ids`` are dropped. Read with ``covariates.as_of`` at the
    receiving person's own dates, every input keeps its kind, its rate of
    missingness and its constancy within a person, and loses its link to that
    person's label. A person may draw their own record (chance 1 in *n*).

    Parameters
    ----------
    table : pandas.DataFrame
        A gated covariates table (``participant_id``, ``date``, ``name``, ``value``).
    participant_ids : iterable of str
        The task's people (the unmatched units'), each received and given once.
    seed : int
        The reading rung's seed.

    Returns
    -------
    pandas.DataFrame
        The table's columns and dtypes, relabelled.
    """
    people = np.array(sorted(pd.unique(pd.Series(list(participant_ids), dtype="string").dropna())), dtype=object)
    order = np.random.default_rng(int(seed)).permutation(len(people))
    recipient_of = dict(zip(people[order], people))
    recipient = table[_PID].astype("string").map(recipient_of)
    kept = recipient.notna().to_numpy(dtype=bool)
    out = table.loc[kept].copy()
    out[_PID] = recipient[kept].to_numpy(dtype=object)
    return out.astype({_PID: table[_PID].dtype}).reset_index(drop=True)


#: ``RunSpec.permute_scheme`` of a permutation control whose draw gives people donors' values
#: (:func:`permute_targets`): every value task's control, and a class task's where someone's class varies.
PERSON_DONORS: str = "person_donors"


def permute_targets(units: pd.DataFrame, *, seed: int, within: str, target_kind: str = "classes",
                    level: str | None = None) -> pd.DataFrame:
    """A permutation control's units: each person given a donor's targets, from the people of their part.

    ``within`` names the part (``"outer_fold"``, or ``"task_set"`` under
    ``single_split``). Within each part, in sorted order, the people (sorted)
    are permuted with one generator seeded with ``seed``, whatever their number
    of scoring keys, and person *i* takes the targets of the person the
    permutation sends to *i*, their **donor**:

    - a donor whose target is one class, or one value, across their units gives
      it to every unit of the recipient -- for a class, with the donor's state
      (their most common, the first sorted on a tie), so a state still names one
      class and a report group still reads one side;
    - a donor whose target varies across their scoring keys at ``level``
      (``tasks.units.people_in_several_states``) gives their per-key targets
      (and, for a class, each key's state) in an order drawn at random, one per
      key of the recipient's in the keys' sorted order, used again in that order
      when the recipient has more keys than the donor (each donor key once
      before any twice) and the first ones only when fewer.

    So a person's targets all come from one other person, which keeps the
    resemblance between one person's recordings in the null (moving each key's
    target on its own makes the null too narrow); the donor is drawn whatever
    their number of keys, and their order is drawn, so neither how often a
    person was seen nor which visit came first carries a target into the
    control. (Moving people only among those with as many keys kept that link,
    so its draws read above chance.) It is not an
    exact permutation where someone varies: a part's targets may then change a
    little, and in a small part a class held only by varying people may go
    unused in a draw. Where nobody varies the draw is exactly the one used
    before people in several states were kept: each person keeps one class,
    and each part its number of people per class. The
    keys' orders come from a second generator (``seed``, 1), so the people's
    permutation never depends on who varies.

    A ``value`` task moves ``target_value`` the same way; an earlier version
    moved each scoring key's value on its own, so its controls' learner identity
    carries ``RunSpec.permute_scheme`` (:data:`PERSON_DONORS`), as a class
    task's does where someone varies, and no earlier round is reused. ``level``
    is required for a value task, and for a class task where someone varies.
    Only the target columns change; every other column is the units table's.

    ``seed`` is the control rung's seed, which also seeds its model
    (``random_state``; module docstring, *The permutation control*).

    Raises
    ------
    ValueError
        No ``level`` where it is needed; the units lack the level's key columns
        (``occasion_id`` at ``occasion``: ``tasks.units.with_occasions``).
    """
    value = target_kind == "value"
    target = "target_value" if value else "target"
    if value and level is None:
        raise ValueError("a value task's permutation gives each person a donor's values: pass the task's level")
    people = units[_PID].astype(str)
    firsts = units.groupby(people.to_numpy(), observed=True)[target].first()
    spread = units.groupby(people.to_numpy(), observed=True)[target].nunique()
    varying = set(spread.index[spread > 1].astype(str))
    if varying and level is None:
        raise ValueError("some participant holds units of two classes, and a donor's classes are given key by key: "
                         "pass the task's level")
    state = None
    if not value:
        state = (units.assign(_pid=people.to_numpy()).groupby(["_pid", "label_state"], observed=True).size()
                 .rename("n").reset_index().sort_values(["_pid", "n", "label_state"], ascending=[True, False, True])
                 .drop_duplicates("_pid").set_index("_pid")["label_state"])
    part = units.groupby(people.to_numpy(), observed=True)[within].first()
    rng = np.random.default_rng(int(seed))
    takes: dict[str, str] = {}
    for _, members in sorted(part.groupby(part.astype(str), sort=True), key=lambda kv: kv[0]):
        ids = np.array(sorted(members.index.astype(str)), dtype=object)
        order = rng.permutation(len(ids))
        takes.update(dict(zip(ids, ids[order])))
    out = units.copy()
    donor = people.map(takes)
    new_target = donor.map(firsts).to_numpy(dtype="float64" if value else object)
    new_state = None if value else donor.map(state).to_numpy(dtype=object)
    if varying:
        per_key, position = _key_positions(units, people, level, target, value)
        sequences = {str(pid): list(zip(g["target"], g["state"]))
                     for pid, g in per_key.loc[per_key["pid"].isin(varying)].groupby("pid", sort=True)}
        n_keys = per_key.groupby("pid", sort=True).size()
        orders = np.random.default_rng([int(seed), 1])
        given: dict[str, list[tuple]] = {}
        for recipient in sorted(takes):
            seq = sequences.get(takes[recipient])
            if seq is None:
                continue  # a constant donor: firsts and state above
            drawn = orders.permutation(len(seq))
            given[recipient] = [seq[drawn[j % len(seq)]] for j in range(int(n_keys[recipient]))]
        for row in np.flatnonzero(donor.isin(varying).to_numpy(dtype=bool)):
            item = given[people.iat[row]][position[row]]
            new_target[row] = item[0]
            if not value:
                new_state[row] = item[1]
    out[target] = new_target
    if not value:
        out["label_state"] = new_state
    kept = {target: units[target].dtype}
    if not value:
        kept["label_state"] = units["label_state"].dtype
    return out.astype(kept)


def _key_positions(units: pd.DataFrame, people: pd.Series, level: str, target: str,
                   value: bool) -> tuple[pd.DataFrame, np.ndarray]:
    """Every person's (target, state) per scoring key, in the keys' sorted order (``pid``, ``k``, ``target``,
    ``state``), and each unit's key position within its person: what :func:`permute_targets` gives and fills."""
    key = schema.scoring_key(level)
    missing = [c for c in key if c not in units.columns]
    if missing:
        raise ValueError(f"a permutation at level {level!r} gives a donor's targets key by key over {key}, and "
                         f"the units lack {missing} (tasks.units.with_occasions adds occasion_id)")
    keyed = units[key].astype("string").fillna("\x00none").astype(str)
    frame = pd.DataFrame({"pid": people.to_numpy(), "k": keyed.agg("\x1f".join, axis=1).to_numpy(dtype=object),
                          "target": units[target].to_numpy(),
                          "state": (units["label_state"].astype("string").to_numpy(dtype=object) if not value
                                    else np.full(len(units), None, dtype=object))})
    grouped = frame.groupby(["pid", "k"], sort=True, observed=True)
    per_key = grouped["target"].first().to_frame()
    per_key["state"] = None if value else grouped["state"].agg(
        lambda v: (v.dropna().value_counts().sort_index(kind="stable").sort_values(ascending=False, kind="stable")
                   .index[0] if v.notna().any() else None))
    per_key = per_key.reset_index()
    per_key["pos"] = per_key.groupby("pid", sort=False).cumcount()
    position = frame[["pid", "k"]].merge(per_key[["pid", "k", "pos"]], on=["pid", "k"], how="left")["pos"]
    return per_key, position.to_numpy(dtype=np.int64)


def several_states_record(task: support.TaskUnits) -> dict[str, t.Any] | None:
    """The experiment record's ``several_states``: every person kept in more than one state, and the warning.

    ``None`` when nobody is (``TaskUnits.several_states``). Outside the record's
    identity: it is derived from the units, whose hash is in the identity.
    ``people`` lists each one's ``participant_id``, ``n_keys`` (recordings or
    visits scored) and ``held`` (their classes, or their distinct values).
    Exact, like every count an experiment record keeps
    (a floor applies only at an export step).
    """
    people = task.several_states
    if people is None or not len(people):
        return None
    kind = task.spec.target_kind
    n_people = int(task.units[_PID].nunique())
    return {
        "target_kind": kind,
        "level": task.spec.level,
        "n_people": n_people,
        "n_in_several_states": int(len(people)),
        "warning": task_units.several_states_warning(people, n_people=n_people, labelling=task.spec.labelling,
                                                     target_kind=kind, level=task.spec.level),
        "people": [{"participant_id": str(r.participant_id), "n_keys": int(r.n_keys),
                    "held": [str(h) for h in r.held] if kind == "classes" else [float(h) for h in r.held]}
                   for r in people.itertuples(index=False)],
    }


def demographics_target_columns(root, task: str, labelling: str | None, *, filesystem=None) -> tuple[str, ...]:
    """The participants columns a ``demographics[...]`` source may not name in a study of this task and label file.

    Those the label file was built from, as its catalogue entry records them (``labels.built_from_columns``), on a
    task whose fit reads labels (``presets``' ``fit_reads_labels``). Empty where no fit reads labels (a clustering's
    is told nothing of them), where there is no label file, and for a supplied file recording no column. The one
    definition: the refusal at planning reads it, and so does the Models tab, which leaves these columns out of its
    lists (``riseup.experiments.design.label_source_columns``).
    """
    if labelling is None or not presets.get(task).fit_reads_labels:
        return ()
    from riseup.preprocessing.outcomes import labels as labels_mod

    entry = ((labels_mod.read_catalogue(root, filesystem=filesystem) or {}).get("files") or {}).get(
        f"{labelling}.parquet")
    return labels_mod.built_from_columns(entry)


def control_originals(rungs: t.Sequence[Rung]) -> dict[str, list[str]]:
    """Each permutation control's originals: the rungs, as the results name them, that the control copies.

    A twin is its original copied with ``"permute_targets"`` added and seeds of its
    own, so its original is every rung that is not a control and
    has the same model, resolved parameters (``fit.resolve_params``: a default
    written out or left implicit is the same value), sources, channels and search;
    each replicate of an original with several seeds, in the spec's order. A
    control whose spec holds no such rung has none, and so no permutation p-value
    (``riseup.analysis.permutation``). Keyed by the control's name in the spec.
    """
    def learner(rung: Rung) -> str:
        return json.dumps({"model": rung.model, "params": fit_verb.resolve_params(rung.model, rung.params),
                           "sources": list(rung.sources), "channels": list(rung.channels), "search": rung.search},
                          sort_keys=True, default=str)

    reals = [(rung.name, learner(rung)) for rung in rungs if rung.permute_targets is None]
    out: dict[str, list[str]] = {}
    for control in rungs:
        if control.permute_targets is not None and control.base not in out:
            copied = learner(control)
            out[control.base] = [name for name, real in reals if real == copied]
    return out


def _check_embeddings(root, source: tabular.Source, unit: task_spec.UnitSpec, *, run_id: str,
                      grid_hash: str | None = None, n_windows: int | None = None, fitted_on: str | None = None,
                      filesystem) -> None:
    """An ``embeddings`` source's run is complete, from the root's build, at the task's window shape, and readable.

    From the run's manifest and one listing, never a table read: (1) the
    manifest is there, an embedding run's, ``complete``; (2) every part it
    counts is written (``runs.list_embedding_parts``); (3) the build: a run
    computed from another build of the canonical tables than the root's is
    refused (``canonical.is_other_build``; either build unknown is accepted),
    as a feature set is (``tabular.check_store``); (4) its epoch and window
    lengths are the task's; (5) for a set's run only (``grid_hash`` and
    ``n_windows`` given, from :func:`embedding_plans`), it covers exactly the
    task's windows; (6) its embedder reads at most its ``MAX_SERIES_LENGTH``
    slots per channel (``foundation.base.series_length_problem``); (7) for a
    run whose embedder fits its input on people (``fitted_on`` given, the
    job's people's fingerprint), its statistics were fitted on exactly those
    people and are stored, one row per channel and position
    (``runs.read_standardisation``). A pinned run (``embeddings:<run id>``)
    is held to (1)-(4) and (6), and refused when its statistics were fitted on
    people: they belong to one job's fit people, not to every job. Which of
    the task's windows a pinned run lacks is counted at fit time
    (``tabular.TableInputs.scorable``).
    """
    from riseup.models.foundation import base as foundation

    try:
        directory = runs.run_dir(root, run_id)
        manifest = runs.read_manifest(directory, filesystem=filesystem)
    except ValueError as error:  # a malformed run id
        _fail(f"source {source.text!r}: {error}")
    if manifest is None:
        _fail(f"source {source.text!r}: no embedding run {run_id!r} under runs/; compute it with "
              "python -m riseup.run.embed first")
    if manifest.get("output_kind") != "embedding":
        _fail(f"source {source.text!r}: run {run_id!r} is not an embedding run (output_kind "
              f"{manifest.get('output_kind')!r})")
    if manifest.get("status") != "complete":
        _fail(f"source {source.text!r}: embedding run {run_id!r} is {manifest.get('status') or 'unfinished'}, not "
              "complete; finish it with python -m riseup.run.embed (it resumes at the part it stopped on)")
    expected = list(range(int(manifest.get("n_parts") or 0)))
    written = runs.list_embedding_parts(root, run_id, filesystem=filesystem)
    if written != expected:
        missing = sorted(set(expected) - set(written))
        _fail(f"source {source.text!r}: embedding run {run_id!r} counts {len(expected)} part(s) and "
              + (f"part(s) {missing} are missing" if missing else f"holds {len(written)}")
              + "; compute it again with python -m riseup.run.embed --overwrite")
    # The build the run read, finished or not, against the root's last recorded build, finished or not.
    made_from = features_io.build_read(manifest.get("spec") or {})
    build = runs.read_build(root, filesystem=filesystem)
    if canonical.is_other_build(made_from, build.current):
        _fail(f"source {source.text!r}: the embeddings were computed from build {made_from} of the canonical tables, "
              f"and {build.since()}. Compute them again from the current tables (python -m riseup.run.embed)")
    data = (manifest.get("spec") or {}).get("data") or {}
    key = ((manifest.get("spec") or {}).get("model") or {}).get("key")
    held = (data.get("epoch_length_s"), data.get("window_len"))
    if held != (unit.epoch_length_s, unit.length):
        _fail(f"source {source.text!r}: the embeddings were computed on {held[1]}-day windows at {held[0]} s, and "
              f"the task's units are {unit.length} days at {unit.epoch_length_s} s")
    if grid_hash is not None and data.get("unit_grid") != grid_hash:
        _fail(f"source {source.text!r}: embedding run {run_id!r} was computed over other windows than this task's "
              f"(grid {data.get('unit_grid')}, the task's {grid_hash})")
    if n_windows is not None and not (data.get("n_windows") == manifest.get("n_windows") == int(n_windows)):
        _fail(f"source {source.text!r}: embedding run {run_id!r} covers {manifest.get('n_windows')} window(s) of "
              f"the {data.get('n_windows')} it was planned on, and the task has {int(n_windows)}")
    if key is not None:
        problem = foundation.series_length_problem(
            key, foundation.max_series_length(key), window_len=unit.length,
            epochs_per_day=dense.epochs_per_day(int(unit.epoch_length_s)))
        if problem is not None:
            _fail(f"source {source.text!r}: {problem}")
    standardisation = ((manifest.get("spec") or {}).get("normalisation") or {}).get("standardisation", "none")
    if grid_hash is None and standardisation not in (None, "none"):
        _fail(f"source {source.text!r}: embedding run {run_id!r} was embedded with input statistics fitted on one "
              "job's people, so it belongs to that job alone; name its embedding set (embeddings:<set>) instead")
    if fitted_on is not None:
        held_on = standardisation.get("fitted_on") if isinstance(standardisation, dict) else None
        if held_on != fitted_on:
            _fail(f"source {source.text!r}: embedding run {run_id!r} holds input statistics fitted on other people "
                  f"({held_on}) than this job's fit people ({fitted_on})")
        stored = runs.read_standardisation(root, run_id, filesystem=filesystem)
        expected = len(data.get("channels") or []) * int(data.get("window_len") or 0) * int(
            data.get("epochs_per_day") or 0)
        if stored is None or len(stored) != expected:
            _fail(f"source {source.text!r}: embedding run {run_id!r} holds "
                  + ("no input statistics" if stored is None else f"{len(stored)} row(s) of input statistics")
                  + f", where its channels and window need {expected}; compute it again with python -m "
                  "riseup.run.embed --overwrite")


def _run_of_job(name: str, entry: t.Mapping[str, t.Any], outer: t.Any) -> str:
    """The run a set's entry gives the job of round ``outer``: its one run, or the job's own for a fitted set."""
    if entry.get("run_id") is not None:
        return str(entry["run_id"])
    for run in entry.get("runs") or []:
        if run["outer"] == outer:
            return str(run["run_id"])
    _fail(f"embedding set {name!r} has no run for round {outer!r}")


def _embedding_set_entry(planned: t.Mapping[t.Any, t.Any]) -> dict[str, t.Any]:
    """A set's runs (:func:`embedding_plans`' ``{key: EmbeddingPlan}``) as :attr:`ExperimentPlan.embeddings` holds it.

    A set read the same by every job (key ``None``) is its run's :func:`_embedding_entry`. A set whose embedder fits
    its input on people has one run per job: ``run_id`` is ``None``, ``state`` the least complete of its runs, the
    parts and the bytes summed, and the windows given no vector counted once every run is complete (they depend on the
    windows alone, ``base.Embedder.embeddable``, never on the statistics)."""
    entries = {key: _embedding_entry(p) for key, p in planned.items()}

    def run(key: t.Any, entry: dict) -> dict[str, t.Any]:
        fit_ids = planned[key].fit_ids
        return {"outer": key, "n_people": None if fit_ids is None else len(fit_ids),
                "fitted_on": None if fit_ids is None else runs.people_fingerprint(fit_ids),
                **{k: entry[k] for k in ("run_id", "state", "n_parts", "n_parts_done")}}

    listed = [run(key, entry) for key, entry in entries.items()]
    n_complete = sum(r["state"] == "complete" for r in listed)
    if None in planned:
        return {**entries[None], "runs": listed, "n_runs": 1, "n_runs_complete": n_complete}
    first = next(iter(entries.values()))
    complete = n_complete == len(listed)
    return {
        "run_id": None, "embedder": first["embedder"], "channels": first["channels"],
        "state": min((e["state"] for e in entries.values()), key=_STATE_RANK.__getitem__),
        "n_windows": first["n_windows"], "series_length": first["series_length"], "d": first["d"],
        "n_parts": sum(e["n_parts"] for e in entries.values()),
        "n_parts_done": sum(e["n_parts_done"] for e in entries.values()),
        "estimated_bytes": sum(e["estimated_bytes"] for e in entries.values()),
        "n_not_embeddable": first["n_not_embeddable"] if complete else None,
        "n_channel_unobserved": first["n_channel_unobserved"] if complete else None,
        "runs": listed, "n_runs": len(listed), "n_runs_complete": n_complete,
    }


def _job_first_fit(rnd: fit_verb.RoundSpec, people: t.Callable[..., list[str]],
                   everyone: t.Sequence[str]) -> tuple[str, list[str], list[str] | None]:
    """A job's first fit: its role, the people it is fitted on, the people it chooses on (``None`` when it chooses
    on none). The one definition the job loop of :func:`plan_experiment` and a fitted embedding set's statistics
    (:func:`embedding_plans`) both read: ``single_split`` fits on ``task_fit`` and chooses on ``task_select``;
    ``nested_cv``'s outer round *k* under ``inner: "holdout"`` fits on its fit parts and chooses on part *k* + 1, and
    under ``inner: "cv"`` its first inner round; the final round fits on every part; ``descriptive`` on everyone."""
    role = _first_role(rnd)
    if role == "describe":
        return role, list(everyone), None
    if rnd.subsets is not None:
        return role, people(rnd.subsets["fit"]), people(rnd.subsets["select"])
    if role == "final":
        return role, people(*rnd.fit_parts), None
    if rnd.inner is None:
        return role, people(*rnd.fit_parts), people(rnd.select_part)
    fit, tune = rnd.inner[0]
    return role, people(*fit), people(tune)


def _first_role(rnd: fit_verb.RoundSpec) -> str:
    """The role of a job's first fit (:func:`_job_first_fit`): ``describe`` under ``descriptive``, ``select`` under
    ``single_split`` and ``nested_cv``'s ``inner: "holdout"``, ``inner`` under ``inner: "cv"``, ``final`` for
    ``nested_cv``'s final round."""
    if rnd.describe:
        return "describe"
    if rnd.subsets is not None:
        return "select"
    if rnd.outer == FINAL_ROUND:
        return "final"
    return "select" if rnd.inner is None else "inner"


def _final_trial_role(spec: ExperimentSpec, rung: Rung) -> str | None:
    """The role of the rounds ``nested_cv``'s final round fits before its own (:func:`_run_final`), or ``None``:
    under ``inner: "cv"`` its own inner rounds (``inner``); under ``inner: "holdout"``, a Bayesian search's trials,
    replayed on the outer rounds' parts (``select``); otherwise none, its setting read from the outer rounds'."""
    if spec.inner == "cv":
        return "inner"
    if rung.search is not None and rung.search["method"] == "bayes":
        return "select"
    return None


def _reports_curve(rung: Rung) -> bool:
    """Whether a round of ``rung`` may report a training curve, and so hold TensorBoard's event file.

    Its model's declaration first (``registry.ModelSpec.reports_curve``): a network reports each epoch. A boosting
    table model reports only with early stopping on (``tabular.models.TableModel.reports_curve``, read from the
    rung's model built with its parameters), or when its search may turn it on (its switch,
    ``tabular.models.curve_switch``, among the searched parameters).
    """
    spec = registry.MODELS.get(rung.model).spec
    if spec is None or not spec.reports_curve:
        return False
    if spec.input_kind != "table":
        return True
    from riseup.models.tabular import models as table_models

    space = (rung.search or {}).get("space") or [(rung.search or {}).get("parameters") or {}]
    if table_models.curve_switch(rung.model) in {name for alternative in space for name in alternative}:
        return True
    return bool(registry.MODELS.build(rung.model, **rung.params).reports_curve)


def round_shapes(plan: ExperimentPlan) -> list[runs.RoundShape]:
    """Every kind of round the plan writes, as far as a round's path length goes (``runs.longest_round_path``).

    Per job (:attr:`ExperimentPlan.jobs`), the rounds the code that fits it writes: its first fit's role
    (:func:`_first_role`) under the job's outer label, then its refit's (the job's ``refit``); ``nested_cv``'s final
    round, under no label, with the rounds it fits before its own (:func:`_final_trial_role`); a descriptive round
    under ``fit.DESCRIBE_OUTER``; a novelty experiment's stream rounds (``novelty.experiment.ROLE``, ``OUTER``). A
    searched job's trials are rounds of its first fit's role. Each carries its model's kept format
    (``artifacts.kept_format``) and whether its rounds may report a training curve (:func:`_reports_curve`).
    """
    from riseup.models.io import artifacts

    rungs = {rung.name: rung for rung in plan.spec.rungs}
    out: list[runs.RoundShape] = []
    for job in plan.jobs.to_dict("records"):
        rung = rungs[job["rung"]]
        kept, curve = artifacts.kept_format(rung.model), _reports_curve(rung)

        def shape(role: str, outer: t.Any, rung: Rung = rung, kept: str = kept, curve: bool = curve) -> runs.RoundShape:
            return runs.RoundShape(model=rung.model, role=role, outer=outer, kept_format=kept, curve=curve)

        if plan.novelty is not None:
            from riseup.models.novelty import experiment as novelty_experiment

            out.append(shape(novelty_experiment.ROLE, novelty_experiment.OUTER))
            continue
        rnd = plan.rounds[job["round"]]
        role = _first_role(rnd)
        if role == "describe":
            out.append(shape(role, fit_verb.DESCRIBE_OUTER))
        elif role == "final":
            out.append(shape(role, FINAL_ROUND))
            trials = _final_trial_role(plan.spec, rung)
            if trials is not None:
                out.append(shape(trials, FINAL_ROUND))
        else:
            out.append(shape(role, rnd.outer))
            if job["refit"]:
                out.append(shape("refit", rnd.outer))
    return out


def _report_outer(plan: ExperimentPlan) -> t.Any:
    """The job whose embedding runs a report over every unit reads (the clustering preview, the pooling report): the
    kept model's, ``nested_cv``'s final round, else the first round."""
    if any(r.outer == FINAL_ROUND for r in plan.rounds):
        return FINAL_ROUND
    return plan.rounds[0].outer if plan.rounds else None


def _embedding_entry(plan_) -> dict[str, t.Any]:
    """An embedding run (a ``foundation.cache.EmbeddingPlan``) as :attr:`ExperimentPlan.embeddings` holds it: what
    it is, how far it got, what it costs. Its manifest and one listing, nothing else. The part count is the run's
    own once it has a manifest (a run may be written in parts of another size than the plan's, which is never
    hashed); the plan's only for a run not started."""
    filesystem = plan_.filesystem
    directory = runs.run_dir(plan_.root, plan_.run_id)
    state = runs.run_state(directory, filesystem=filesystem)
    manifest = runs.read_manifest(directory, filesystem=filesystem) if state != "absent" else None
    complete = state == "complete"
    return {
        "run_id": plan_.run_id,
        "embedder": plan_.embedder.key,
        "channels": list(plan_.channels),
        "state": state,
        "n_windows": int(len(plan_.grid)),
        "series_length": int(plan_.embedder.series_length),
        "d": int(plan_.embedder.d),
        "n_parts": int(manifest["n_parts"]) if manifest and manifest.get("n_parts") is not None
        else int(plan_.n_parts),
        "n_parts_done": len(runs.list_embedding_parts(plan_.root, plan_.run_id, filesystem=filesystem)),
        "estimated_bytes": int(plan_.estimated_bytes),
        "n_not_embeddable": int(manifest["n_not_embeddable"]) if complete and manifest else None,
        "n_channel_unobserved": ({str(k): int(v) for k, v in (manifest.get("n_channel_unobserved") or {}).items()}
                                 if complete and manifest else None),
    }


def _check_single_split(task: support.TaskUnits, spec: ExperimentSpec, *,
                        matched: support.TaskUnits | None = None) -> None:
    """Refuse a ``single_split`` the task's units cannot run, before anything is fitted (``--dry-run`` included).

    The units must carry their task sets (``tasks.units.TASK_SET_COLUMN``):
    the split names them, ``riseup.run.split --add-subsets`` or ``--fractions``
    draws them. And each subset must hold every class: ``task_select``, or the
    selection metric is undefined there; ``task_fit``, or no
    model can be fitted; ``task_evaluate``, or the headline cannot be
    computed. When the task reads matched sets (``matched``), each scored
    subset (``task_select``, ``task_evaluate``) must hold sets with members of
    every class, or its matched reading could not be scored. Good data and
    good splits are the user's responsibility; RISE UP refuses, with the
    reason and the counts (exact), what it cannot learn from honestly.
    """
    units = task.units
    if task_units.TASK_SET_COLUMN not in units.columns:
        _fail(f"protocol 'single_split' fits on task_fit, chooses on task_select and scores task_evaluate, and split "
              f"{spec.task.split!r} names no task sets. Add them from its parts, then run again: python -m "
              f"riseup.run.split --data-root <root> --name {spec.task.split} --add-subsets "
              "fit=2-4,select=1,evaluate=0 (alone, --add-subsets takes that default); or draw a split from "
              "fractions (--fractions fit=a,select=b,evaluate=c)")
    if spec.task.target_kind != "classes":
        _check_roles_hold_units(task, spec, by=task_units.TASK_SET_COLUMN, roles=list(SINGLE_SPLIT_SUBSETS.values()))
        return
    people = units[[_PID, task_units.TASK_SET_COLUMN, "target"]].drop_duplicates()
    lacking = []
    for subset in SINGLE_SPLIT_SUBSETS.values():
        held = people.loc[(people[task_units.TASK_SET_COLUMN] == subset).to_numpy(dtype=bool), "target"].value_counts()
        missing = [c for c in spec.task.class_names if int(held.get(c, 0)) == 0]
        if missing:
            counts = ", ".join(f"{c}: {int(held.get(c, 0)):,}" for c in spec.task.class_names)
            lacking.append(f"{subset} holds no unit of {missing} ({counts} participants)")
    if lacking:
        _fail("protocol 'single_split' needs every class in every task set -- on task_select, or the selection "
              "metric is undefined there; on task_fit, to fit; on task_evaluate, to score -- and " + "; ".join(lacking)
              + ". Give the split other task sets (each a set of whole parts that holds every class, or "
              "fractions drawn within every class), or use nested_cv")
    if matched is None:
        return
    members = matched.units[[_PID, task_units.TASK_SET_COLUMN, "set_id", "target"]].drop_duplicates()
    for subset in (SINGLE_SPLIT_SUBSETS["select"], SINGLE_SPLIT_SUBSETS["evaluate"]):
        mine = members.loc[(members[task_units.TASK_SET_COLUMN] == subset).to_numpy(dtype=bool)]
        missing = [c for c in spec.task.class_names if not (mine["target"] == c).any()]
        if missing:
            people_of = {c: int(mine.loc[(mine["target"] == c).to_numpy(dtype=bool), _PID].nunique())
                         for c in spec.task.class_names}
            counts = ", ".join(f"{c}: {n:,}" for c, n in people_of.items())
            lacking.append(f"{subset}'s matched sets hold no member of {missing} ({counts} participants, "
                           f"{int(mine['set_id'].nunique()):,} sets)")
    if lacking:
        _fail("protocol 'single_split' scores each scored subset's matched sets, and " + "; ".join(lacking)
              + ". Drop 'matched' to run the unmatched analysis, or give the split other task sets")


def _check_roles_hold_units(task: support.TaskUnits, spec: ExperimentSpec, *, by: str, roles: t.Sequence) -> None:
    """A value task's refusal: every role (a task set, or a part) holds units.

    A role with no unit has nothing to fit on, choose on or score. A part whose
    values do not vary is **counted, never refused** (R² is undefined there;
    the count is printed with the plan, ``riseup.run.experiment``, from
    ``tasks.units.constant_value_parts``).
    """
    units = task.units
    held = units[by].astype(object).tolist()
    empty = [r for r in roles if r not in held]
    if empty:
        what = "task set(s)" if by == task_units.TASK_SET_COLUMN else "part(s)"
        n = f"{int(units[_PID].nunique()):,}"
        _fail(f"protocol {spec.protocol!r} fits, chooses and scores on every role, and {what} {empty} hold no unit "
              f"of this value task ({n} participants hold units in the others). Give the split other task sets, "
              "or check that the value label file labels sessions of every role's people")


#: The bytes per pair of keys Ward's condensed distances take: one float64 each.
WARD_BYTES_PER_PAIR: int = 8


def ward_bytes(n_keys: int) -> int:
    """A lower bound on Ward's memory for ``n_keys`` keys: the condensed distances alone, *n* (*n* - 1) / 2 float64s
    (about 0.4 GB at 10,000 keys, 1.6 GB at 20,000)."""
    n = int(n_keys)
    return n * (n - 1) // 2 * WARD_BYTES_PER_PAIR


def n_keys(units: pd.DataFrame, level: str) -> int:
    """How many scoring keys ``units`` hold at ``level`` (a person, a session or an occasion each)."""
    key = schema.scoring_key(level)
    return int(len(units[key].astype("string").fillna("\x00none").drop_duplicates()))


def _check_describe(task: support.TaskUnits, spec: ExperimentSpec, *, options: ExperimentOptions | None) -> None:
    """``descriptive``'s planning refusals: fewer keys than a rung's clusters,
    and Ward above the memory limit (its estimate, :func:`ward_bytes`, against ``--memory-limit-gib``, else the
    array rungs' default ceiling ``data.memory.MEMORY_LIMIT_BYTES``)."""
    from riseup.models.data import memory

    units = task_units.with_occasions(task.units, task.occasions) if task.occasions is not None else task.units
    keys = n_keys(units, spec.task.level)
    given = None if options is None else options.memory_limit_bytes
    limit = memory.MEMORY_LIMIT_BYTES if given is None else given
    for rung in spec.rungs:
        k = rung.params.get("n_clusters")
        if k is not None and keys < int(k):
            _fail(f"rung {rung.name!r}: {keys} key(s) cannot be split into {k} clusters")
        if rung.model in registry.FIT_ONLY_MODELS and ward_bytes(keys) > limit:
            _fail(f"rung {rung.name!r}: {rung.model} over {keys:,} keys needs at least {ward_bytes(keys) / 1024**3:.2f} "
                  f"GiB (the condensed distances alone), above the memory limit of "
                  f"{limit / 1024**3:.2f} GiB (--memory-limit-gib): raise the limit on a larger machine, or cluster "
                  "fewer keys")


def _check_nested_cv(task: support.TaskUnits, spec: ExperimentSpec, *,
                     matched: support.TaskUnits | None = None) -> None:
    """Refuse a ``nested_cv`` the split cannot carry, before anything is fitted (``--dry-run`` included).

    The split must have parts (``task_fold``): one drawn from fractions alone
    has task sets and no parts, so only ``single_split`` reads it.
    And every class of the task must have a
    unit in every part (``tasks.support._check_folds``), since each round
    selects on one part and scores another: the splitter balances on a
    labelling's states and cannot know a task's classes, so it only warns
    where a state has fewer holders than parts, and the refusal, naming the
    class and the parts, is the experiment's. When the
    task reads matched sets (``matched``), the same holds of the matched units
    (a unit once per set membership), or some part's matched reading could not
    be scored: refused with the remedy of dropping ``matched``.
    """
    if task.n_folds == 0:
        _fail(f"protocol 'nested_cv' rotates the split's parts (task_fold), and split {spec.task.split!r} has none: "
              "it was drawn from fractions alone (--fractions), which gives task sets and no parts. Draw a "
              "split with parts (python -m riseup.run.split --data-root <root> --n-folds K, K >= 3), or run it under single_split")
    if spec.task.target_kind != "classes":
        _check_roles_hold_units(task, spec, by="outer_fold", roles=list(range(task.n_folds)))
        return
    try:
        support._check_folds(task.units, spec.task, task.n_folds,
                             stratified_labelling=support._stratified_on(task.split_record))
    except support.NotSupported as error:
        _fail(f"protocol 'nested_cv' selects on one part and scores another in every round, so {error}")
    if matched is None:
        return
    try:
        support._check_folds(matched.units, spec.task, task.n_folds,
                             stratified_labelling=support._stratified_on(task.split_record))
    except support.NotSupported as error:
        _fail(f"protocol 'nested_cv' scores each part's matched sets, and among the matched units {error}. "
              "Drop 'matched' to run the unmatched analysis, or give the split other parts")


def _people_of(units: pd.DataFrame) -> t.Callable[..., list[str]]:
    """``people(*parts) -> participant ids``: the people of some parts (numbers) or task sets (names)."""
    fold = units["outer_fold"].to_numpy()
    subset = (units[task_units.TASK_SET_COLUMN].to_numpy(dtype=object) if task_units.TASK_SET_COLUMN in units.columns
              else None)
    ids = units[_PID].astype(str).to_numpy()

    def people(*parts) -> list[str]:
        if parts and all(isinstance(p, str) for p in parts):
            if subset is None:
                raise ValueError("the units carry no task sets")
            return sorted(set(ids[np.isin(subset, list(parts))]))
        return sorted(set(ids[np.isin(fold, list(parts))]))

    return people


#: A round's states, least complete first: a job's state is its least complete known round's.
_STATE_RANK: dict[str, int] = {"absent": 0, "resumable": 1, "running": 2, "complete": 3}


def _known_rounds(root, base: runs.RunSpec, *, role: str, selects: t.Sequence[tuple[list[str], list[str]]],
                  refit_ids: list[str] | None, uses_tuning: bool, outer, filesystem) -> tuple[dict, str]:
    """An unsearched job's rounds as its spec determines them, and the state of the least complete one.

    The select (or inner) rounds are known outright; the refit's count is
    None for a learner that stops nowhere, else the count its select round
    chose (the median over inner rounds), read from the select rounds'
    manifests once they are complete -- until then the refit is unknown and
    the job's state is already below ``complete``. A select or inner round
    whose fit failed as a trial (``runs.failed_trial``) settles the job: it
    chose no model (``fit.NotChosen``), the rounds after it are never fitted
    and it has no refit, so its state is ``complete``.
    """
    select_ids, states, counts = [], [], []
    for fit_ids, chosen_ids in selects:
        run_id = runs.find_round(root, fit_verb.round_spec(base, role=role, fit_ids=fit_ids, select_ids=chosen_ids),
                                 outer=outer, filesystem=filesystem)
        directory = runs.run_dir(root, run_id)
        state = runs.run_state(directory, filesystem=filesystem)
        select_ids.append(run_id)
        if state == "resumable" and runs.failed_trial(directory, filesystem=filesystem) is not None:
            return {"select": select_ids, "refit": None}, min([*states, "complete"], key=_STATE_RANK.__getitem__)
        states.append(state)
        if state == "complete":
            counts.append((runs.read_manifest(directory, filesystem=filesystem) or {}).get("chosen_iteration"))
    refit_id = None
    if refit_ids is not None:
        iterations = None
        if uses_tuning:
            if len(counts) < len(selects) or any(c is None for c in counts):
                return {"select": select_ids, "refit": None}, min(states, key=_STATE_RANK.__getitem__)
            iterations = fit_verb.refit_iterations(counts)
        refit_id = runs.find_round(root, fit_verb.round_spec(base, role="refit", fit_ids=refit_ids,
                                                             iterations=iterations, selection=None),
                                   outer=outer, filesystem=filesystem)
        states.append(runs.run_state(runs.run_dir(root, refit_id), filesystem=filesystem))
    return {"select": select_ids, "refit": refit_id}, min(states, key=_STATE_RANK.__getitem__)


# --- the weights kept, estimated at planning --------------------------------------------------

#: What one kept weight set holds beside its parameters, estimated: its ``spec.json`` or ``wrapper.json``, its
#: ``kept.json``, a ``skops`` file's schema.
KEPT_OVERHEAD_BYTES: int = 16 * 1024
#: Per tree node of a kept boosting or forest model, estimated: scikit-learn's predictor records (about 60 bytes
#: each) and XGBoost's JSON (verbose: about 200 bytes a node).
_NODE_BYTES: dict[str, int] = {"hgb": 64, "random_forest": 80, "xgboost": 200}
#: A pinned embeddings source's width (``embeddings:<run id>``), its run not read at planning: an upper estimate. A
#: set's is its channels times its embedder's width.
_EMBEDDING_WIDTH: int = 1024


def _searched_maxima(search: dict | None) -> list[dict[str, t.Any]]:
    """Each alternative of a normalised search as its largest values: what a weight set may grow to."""
    if search is None:
        return [{}]
    out = []
    for alternative in search.get("space") or [{}]:
        largest: dict[str, t.Any] = {}
        for name, entry in alternative.items():
            if entry["kind"] == "choice":
                numbers = [v for v in entry["values"] if isinstance(v, (int, float)) and not isinstance(v, bool)]
                largest[name] = max(numbers) if numbers else entry["values"][0]
            elif entry["kind"] == "constant":
                largest[name] = entry["value"]
            else:
                largest[name] = entry["high"]
        out.append(largest)
    return out


def _n_columns(rung: Rung, spec: ExperimentSpec) -> int:
    """How many input columns a table rung reads, estimated from its sources (no store is read)."""
    n = 0
    for text in rung.sources:
        source = tabular.parse_source(text)
        if source.kind == "features":
            n += len(source.feature_columns)
        elif source.kind == "window_qc":
            n += len(tabular.WINDOW_QC_FEATURES)
        elif source.kind == "demographics":
            n += len(source.columns)
        elif source.kind == "calendar":
            n += len(tabular.CALENDAR_COLUMNS)
        elif source.kind == "covariates":
            n += 2 * len(spec.covariate_sets[source.name].names)
        elif source.kind == "nights":
            body = spec.night_sets[source.name]
            n += len(body.columns) * len(body.statistics)
        elif source.kind == "embeddings" and source.name in spec.embedding_sets:
            from riseup.models.foundation import base as foundation

            body = spec.embedding_sets[source.name]
            n += len(body.channels) * int(foundation.embedder_class(body.embedder).WIDTH)
        else:
            n += _EMBEDDING_WIDTH
    return max(n, 1)


def _model_bytes(rung: Rung, spec: ExperimentSpec, *, n_units: int) -> int:
    """One kept weight set of ``rung``, estimated at planning: an upper estimate from its settings, never a
    measurement (the largest value its search may try, every tree grown to its bound)."""
    from riseup.models import search as search_mod

    # One output per class (a binary task's positive class only); a regressor's one number.
    n_out = 1 if len(spec.task.class_names) <= 2 else len(spec.task.class_names)
    best = 0
    for largest in _searched_maxima(rung.search):
        params = fit_verb.resolve_params(rung.model, search_mod.merge_setting(rung.params, largest))
        if rung.input_kind == "array":
            shape = {"n_channels": len(rung.channels), "epochs_per_day": dense.epochs_per_day(int(spec.task.unit.epoch_length_s)),
                     "window_len": int(spec.task.unit.length)}
            network = registry.MODELS.build(rung.model, **shape, **{k: v for k, v in params.items()
                                                                     if k != "max_epochs"})
            encoder = network._encoder()
            n_parameters = sum(int(p.numel()) for p in encoder.parameters())
            n_parameters += (int(getattr(encoder, "out_dim", 0)) + 1) * n_out
            size = 4 * n_parameters
        else:
            columns = _n_columns(rung, spec)
            trees_per_round = n_out
            leaves_bound = max(1, n_units // max(int(params.get("min_samples_leaf") or 1), 1))
            if rung.model in registry.NO_INPUT_MODELS:
                size = 8 * (n_out + 1)
            elif rung.model in ("logreg", "ridge"):
                size = 8 * ((columns + 1) * n_out + 3 * columns)
            elif rung.model in ("hgb", "hgb_regressor"):
                leaves = params.get("max_leaf_nodes") or leaves_bound
                if params.get("max_depth"):
                    leaves = min(leaves, 2 ** int(params["max_depth"]))
                size = int(params["max_iter"]) * trees_per_round * (2 * int(leaves) - 1) * _NODE_BYTES["hgb"]
            elif rung.model in ("random_forest", "random_forest_regressor"):
                leaves = leaves_bound if params.get("max_depth") is None else min(leaves_bound,
                                                                                  2 ** int(params["max_depth"]))
                size = int(params["n_estimators"]) * (2 * int(leaves) - 1) * (_NODE_BYTES["random_forest"] + 8 * n_out)
            elif rung.model in ("xgboost", "xgboost_regressor"):
                nodes = 2 ** (int(params["max_depth"]) + 1) - 1
                size = int(params["n_estimators"]) * trees_per_round * nodes * _NODE_BYTES["xgboost"]
            else:
                # Any scikit-learn estimator: one may keep its training rows (a support vector machine's), so the
                # estimate is the fit table itself.
                size = 8 * n_units * (columns + 1)
        best = max(best, int(size))
    return best + KEPT_OVERHEAD_BYTES


def _keeps_deployable(rung: Rung, spec: ExperimentSpec) -> bool:
    """Whether a rung keeps a deployable model: not a control, and its first listed seed's replicate.

    A model that assigns only the keys it was fitted on (Ward, ``registry.FIT_ONLY_MODELS``) keeps none: it
    could score no other root.
    """
    if rung.permute_targets is not None or rung.model in registry.FIT_ONLY_MODELS:
        return False
    return _first_listed(rung, spec)


def _first_listed(rung: Rung, spec: ExperimentSpec) -> bool:
    """Whether the rung is its spec rung's first seed listed (a control's first draw): the replicate that keeps."""
    return next(r.name for r in spec.rungs if r.base == rung.base) == rung.name


def keeps_scoring(rung: Rung, spec: ExperimentSpec, job: t.Mapping[str, t.Any]) -> bool:
    """Whether a job keeps its **scoring model** under ``--keep-scoring-models``
    (:attr:`ExperimentOptions.keep_scoring_models`, which the caller reads).

    The scoring model is the model whose predictions the experiment scores on
    the people the job holds out: its refit, or its chosen select round
    without a refit. Kept, as a deployable model is (:func:`_keeps_deployable`),
    for a rung's first seed listed only, a permutation control's first draw;
    a floor is kept as any supervised rung. Under ``nested_cv`` each outer
    round's job keeps it (the final round holds no one out); under
    ``single_split`` an ordinary rung's scoring model is its deployable
    model, kept already, so only a permutation control's job keeps it. A
    clustering rung (level ``key``) and a per-person detector (a stream rung)
    keep nothing more, nor does any job under ``descriptive`` or ``apply``.

    ``job`` is a row of :attr:`ExperimentPlan.jobs` (its ``outer`` and ``subsets`` are read).
    """
    if spec.protocol not in ("nested_cv", "single_split") or rung.level == "key" or rung.input_kind == "stream":
        return False
    if not _first_listed(rung, spec) or str(job["outer"]) == str(FINAL_ROUND):
        return False
    if isinstance(job["subsets"], t.Mapping):  # single_split
        return rung.permute_targets is not None
    return True


def scoring_jobs(spec: ExperimentSpec, jobs: pd.DataFrame, *, keep_scoring_models: bool) -> pd.Series:
    """Per job of ``jobs`` (:attr:`ExperimentPlan.jobs`), whether it keeps its scoring model (:func:`keeps_scoring`);
    every job ``False`` without ``keep_scoring_models``. Indexed as ``jobs``."""
    by_rung = {r.name: r for r in spec.rungs}
    if not keep_scoring_models or jobs.empty:
        return pd.Series(False, index=jobs.index, dtype=bool)
    return pd.Series([keeps_scoring(by_rung[str(job["rung"])], spec, job) for _, job in jobs.iterrows()],
                     index=jobs.index, dtype=bool)


def weights_estimate(spec: ExperimentSpec, jobs: pd.DataFrame, *, n_units: int,
                     keep_scoring_models: bool = False) -> dict[str, dict[str, int]]:
    """The weights an experiment keeps, estimated at planning: per rung, its weight sets and bytes.

    A rung keeps its deployable model (one set: the refit, the chosen select
    round's model, or ``nested_cv``'s final round; none for a control or a
    replicate after the first seed) and, under ``keep_weights``, its
    select rounds' weights in every job that tries settings: ``top_k`` the
    ``top_k`` best (or every one, when fewer are tried), ``all`` every one,
    each setting's weight set being its rounds' (its *K* − 1 inner rounds under
    ``inner: "cv"``; *K* in a final round's own search). With
    ``keep_scoring_models``, one set more for each job keeping its scoring
    model (:func:`scoring_jobs`: under ``nested_cv`` *K* a rung, and *K* its
    control). Each set is estimated
    from the rung's settings (the largest its search may try) and the task's
    units, an upper estimate (:func:`_model_bytes`), never a measurement: no
    model is built but a network's, to count its parameters.

    Returns
    -------
    dict
        Rung -> ``{"sets", "bytes_each", "bytes"}``.
    """
    out: dict[str, dict[str, int]] = {}
    scoring = scoring_jobs(spec, jobs, keep_scoring_models=keep_scoring_models)
    for rung in spec.rungs:
        mine = jobs.loc[jobs["rung"] == rung.name]
        sets = 1 if _keeps_deployable(rung, spec) and len(mine) else 0
        sets += int(scoring.loc[mine.index].sum())
        if rung.keep_weights in ("top_k", "all"):
            for _, job in mine.iterrows():
                final = job["outer"] == FINAL_ROUND
                if final and spec.inner == "holdout" and not (rung.search and rung.search["method"] == "bayes"):
                    continue  # chosen from the outer rounds' trials: no select round of its own
                per_setting = len(job["inner"]) if job["inner"] else (
                    len(jobs.loc[(jobs["rung"] == rung.name) & (jobs["outer"] != FINAL_ROUND)]) if final else 1)
                trials = int(job["n_trials"])
                kept_settings = trials if rung.keep_weights == "all" else min(int(rung.top_k), trials)
                sets += kept_settings * per_setting
        each = _model_bytes(rung, spec, n_units=n_units) if sets else 0
        out[rung.name] = {"sets": int(sets), "bytes_each": int(each), "bytes": int(sets * each)}
    return out


def _refuse_over_weights_budget(weights: t.Mapping[str, t.Mapping[str, int]], options: ExperimentOptions | None) -> None:
    """``--weights-budget-gib``: refuse the plan when the estimate is over it, naming the rungs that keep most.

    Raises
    ------
    ExperimentError
    """
    if options is None or options.weights_budget_gib is None:
        return
    total = sum(entry["bytes"] for entry in weights.values())
    limit = float(options.weights_budget_gib) * 1024 ** 3
    if total <= limit:
        return
    heaviest = sorted(weights.items(), key=lambda kv: -kv[1]["bytes"])[:3]
    detail = "; ".join(f"rung {name}: {entry['sets']} set(s) of ~{budget.human(entry['bytes_each'])}"
                       for name, entry in heaviest if entry["bytes"])
    scoring = (", without --keep-scoring-models only the deployable model of each rung and no round's scoring "
               "model" if options.keep_scoring_models else "")
    _fail(f"the weights this experiment keeps are estimated at ~{budget.human(total)} ({detail}), above "
          f"--weights-budget-gib {options.weights_budget_gib:g} (an estimate at planning, never a live "
          "budget). Keep fewer -- keep_weights \"chosen\" (the default) keeps the deployable model only, a smaller "
          f"top_k fewer select rounds{scoring} -- or raise the budget")


def _check_channels(root, unit, channels: t.Sequence[str], *, who: str, filesystem,
                    unusable: t.Mapping[str, t.Mapping[str, t.Any]] | None = None) -> None:
    """Refuse a channel this root cannot give at the unit's resolution, before anything is priced or loaded.

    The three checks every reader of the recording's own measures gets: a
    channel the root declares unusable (``canonical.dataset_unusable_columns``),
    one its epoch table at the unit's resolution does not hold as a column, and
    one that column holds no value of in any row (its footers only,
    ``canonical.epoch_columns_without_values``: no epoch is read). ``who`` names
    the reader in the refusal (``rung 'mlp'``, ``embedding set 'chronos2'``).
    """
    if unusable is None:
        try:
            unusable = canonical.dataset_unusable_columns(root, filesystem=filesystem)
        except ValueError as error:
            _fail(str(error))
    declared = [c for c in channels if c in unusable.get("epochs", {})]
    if declared:
        _fail(f"{who} reads channel {declared[0]!r}, and "
              + canonical.unusable_message(root, "epochs", declared[0], unusable["epochs"][declared[0]]))
    held = canonical.epoch_table_columns(root, unit.epoch_length_s, filesystem=filesystem)
    if held is None:
        _fail(f"{who} reads epochs at {unit.epoch_length_s} s, and the root holds no epoch table at that resolution")
    absent = [c for c in channels if c not in held]
    if absent:
        _fail(f"{who} reads channel(s) {absent}, which the root's epoch table at {unit.epoch_length_s} s does not "
              f"hold as columns; it holds {sorted(held)}")
    # A conformant table has every declared channel's column, so one the device does not record is null in every
    # row; refused here rather than by the normalisation statistics at the first fit, or as windows none embeds.
    empty = canonical.epoch_columns_without_values(root, unit.epoch_length_s, list(channels), filesystem=filesystem)
    if empty:
        _fail(f"{who} reads channel(s) {empty}, which the root's epoch table at {unit.epoch_length_s} s holds no "
              "value of in any row (its device does not record them)")


class NightSetLimits(t.NamedTuple):
    """What a night set may ask of a task's units (:func:`night_set_limits`).

    Attributes
    ----------
    refused_statistics : dict of str to str
        Each statistic the units cannot give, with why (the planning refusal's own words after "names <statistic>,
        and ").
    max_min_nights : int
        The largest ``min_nights`` a unit can hold: its length in days.
    """

    refused_statistics: dict[str, str]
    max_min_nights: int


def night_set_limits(unit_length: int) -> NightSetLimits:
    """The limits a task's unit length puts on a night set: pure, read by planning and by a form before it.

    A unit of one day holds one night, so a spread across nights (``sd``) has nothing to spread over; a unit of
    ``unit_length`` days holds at most that many nights, so ``min_nights`` cannot ask for more.

    Parameters
    ----------
    unit_length : int
        The task's unit length, in days.

    Returns
    -------
    NightSetLimits
    """
    refused: dict[str, str] = {}
    if int(unit_length) == 1:
        refused["sd"] = "the task's unit is one day: a one-day unit holds one night; name mean (and n) only"
    return NightSetLimits(refused_statistics=refused, max_min_nights=int(unit_length))


def _check_named_columns(root, spec: ExperimentSpec, read_sets: t.Mapping[str, NightSet], unit, *,
                         filesystem) -> None:
    """Refuse at planning what a night set or an array rung names that this root cannot give.

    A night set naming ``sd`` over one-day units (a one-day unit holds one
    night), ``min_nights`` above the unit's length (both :func:`night_set_limits`), a column the root declares
    unusable (``canonical.dataset_unusable_columns``), or no complete intervals
    table; an array rung's channel, by :func:`_check_channels` (a shape
    refusal, before anything is priced or loaded).
    """
    try:
        unusable = canonical.dataset_unusable_columns(root, filesystem=filesystem)
    except ValueError as error:
        _fail(str(error))
    limits = night_set_limits(int(unit.length))
    for name, body in read_sets.items():
        for statistic, why in limits.refused_statistics.items():
            if statistic in body.statistics:
                _fail(f"night set {name!r} names {statistic}, and {why}")
        if body.min_nights > limits.max_min_nights:
            _fail(f"night set {name!r} asks for min_nights={body.min_nights}, and the task's unit of {unit.length} "
                  f"day(s) holds at most {unit.length} night(s): lower min_nights (--set night_sets.{name}.min_nights=...)")
        for column in body.columns:
            if column in unusable.get("intervals", {}):
                _fail(f"night set {name!r} names {column!r}, and "
                      + canonical.unusable_message(root, "intervals", column, unusable["intervals"][column]))
    if read_sets:
        try:
            tabular.check_intervals(root, filesystem=filesystem)
        except ValueError as error:
            _fail(f"night set(s) {sorted(read_sets)}: {error}")
    for rung in spec.rungs:
        declared = [c for c in rung.channels if c in unusable.get("epochs", {})]
        if declared:
            _fail(f"rung {rung.name!r} reads channel {declared[0]!r}, and "
                  + canonical.unusable_message(root, "epochs", declared[0], unusable["epochs"][declared[0]]))
        if rung.input_kind == "array":
            _check_channels(root, unit, rung.channels, who=f"rung {rung.name!r}", filesystem=filesystem,
                            unusable=unusable)


def embedding_plans(
    root: paths.StorePath,
    spec: ExperimentSpec,
    *,
    task: support.TaskUnits | None = None,
    filesystem=None,
    byte_budget: int | None = None,
    force_full_read: bool = False,
    part_units: int | None = None,
) -> dict[str, t.Any]:
    """Each embedding set of ``spec`` resolved to its runs: ``{set: {key: foundation.cache.EmbeddingPlan}}``. Reads
    no epoch and loads no torch.

    The one definition of a set's runs: ``foundation.cache.plan`` over the
    **unmatched** task's units (a matched task's windows are the same, so it
    resolves to the same runs), with the set's embedder, settings, channels and
    transforms at the unit's resolution. The run id hashes the windows and the
    canonical build, so a rebuild or other windows resolve to another run
    while the saved spec never changes. Both :func:`plan_experiment` and
    ``riseup.run.embed`` call it. Each set's channels are checked first
    (:func:`_check_channels`).

    A set whose embedder fits nothing on people has **one run** (key
    ``None``), read by every job. A set whose embedder declares a fitted input
    step (``foundation.base.Embedder.FITTED_INPUT``) has **one run per job**
    (keyed by the round's ``outer``): its statistics fitted on the people the
    job's first fit is fitted on (:func:`_job_first_fit`),
    never on people any choice in the job is made on, nor on
    those it predicts: ``task_fit`` under ``single_split`` (its refit reads the
    same run), an outer round's fit parts under ``nested_cv`` with ``inner:
    "holdout"`` and every part for its final round, everyone under
    ``descriptive``. The spec's protocol and inner decide them; its ``refit``
    changes none (the refit reads its job's run).

    Parameters
    ----------
    root : Path or str
    spec : ExperimentSpec
    task : TaskUnits, optional
        The unmatched task's units; built when not given
        (``tasks.support.build_task``, priced), as :func:`plan_experiment` builds them.
    filesystem, byte_budget, force_full_read
        As for every priced read (the task's coverage, labels and split).
    part_units : int, optional
        Windows per written part (``foundation.cache.PART_UNITS`` when not
        given): never hashed, fixed for the life of a run.

    Raises
    ------
    ExperimentError
        A channel the root cannot give, a root declaring no cohort, or a set
        its embedder refuses at the task's windows; for a fitted set, a split
        without the task sets or parts the protocol reads. (``nested_cv``
        with ``inner: "cv"``, and a ``bayes`` search under ``nested_cv``, are
        refused for a rung reading one at load, :func:`load_experiment`.)
    """
    from riseup.models.foundation import base as foundation
    from riseup.models.foundation import cache as foundation_cache

    if not spec.embedding_sets:
        return {}
    unit = spec.task.unit
    if task is None:
        task = support.build_task(root, dataclasses.replace(spec.task, matched=False), filesystem=filesystem,
                                  byte_budget=byte_budget, force_full_read=force_full_read)
    try:
        unusable = canonical.dataset_unusable_columns(root, filesystem=filesystem)
    except ValueError as error:
        _fail(str(error))
    out: dict[str, dict[t.Any, t.Any]] = {}
    jobs: list[tuple[t.Any, list[str]]] | None = None
    for name, body in spec.embedding_sets.items():
        _check_channels(root, unit, body.channels, who=f"embedding set {name!r}", filesystem=filesystem,
                        unusable=unusable)
        settings = dict(embedder=body.embedder, params=dict(body.params), channels=body.channels,
                        epoch_length_s=int(unit.epoch_length_s), transforms=dict(body.transforms),
                        part_units=foundation_cache.PART_UNITS if part_units is None else int(part_units))
        try:
            fitted = _fitted_input(body) is not None
            if not fitted:
                out[name] = {None: foundation_cache.plan(root, task.units, **settings)}
                continue
            # Under inner "cv", or a bayes search under nested_cv, refused at load (load_experiment).
            if jobs is None:
                jobs = _fit_people_of_jobs(spec, task)
            out[name] = {outer: foundation_cache.plan(root, task.units, fit_ids=fit_ids, **settings)
                         for outer, fit_ids in jobs}
        except (foundation.EmbedderError, runs.NoCohort) as error:
            _fail(f"embedding set {name!r}: {error}")
    return out


def _fitted_input(body: EmbeddingSet) -> str | None:
    """The set's embedder's fitted input step (``foundation.base.Embedder.FITTED_INPUT``), or ``None``. Reads the
    class only."""
    from riseup.models.foundation import base as foundation

    return foundation.embedder_class(body.embedder).FITTED_INPUT


def _fit_people_of_jobs(spec: ExperimentSpec, task: support.TaskUnits) -> list[tuple[t.Any, list[str]]]:
    """Each round's ``outer`` and the people its jobs' first fit is fitted on (:func:`_job_first_fit`), from the
    split's task sets or parts; refused, as an :class:`ExperimentError`, where the split lacks them."""
    rounds = rounds_for(spec.protocol, task.n_folds, inner=spec.inner)
    if not rounds:
        _fail(f"protocol {spec.protocol!r} fits nothing, so no input statistics can be fitted for its embedding sets")
    people = _people_of(task.units)
    everyone = sorted(set(task.units[_PID].astype(str)))
    try:
        return [(rnd.outer, _job_first_fit(rnd, people, everyone)[1]) for rnd in rounds]
    except ValueError as error:
        _fail(f"an embedding set's input statistics are fitted on each job's fit people, read from the split: "
              f"{error}")


def _plan_nights(root, task: support.TaskUnits, read_sets: t.Mapping[str, NightSet], night_texts: t.Sequence[str],
                 unit, *, filesystem, byte_budget: int | None, force_full_read: bool):
    """The intervals the night sets read, once, and how many units reach each column's ``min_nights``.

    The nights sources are assembled over every unit, as a model would read
    them, so a column no usable night carries (not available on this root) or
    a statistic no unit reaches is refused at planning, ``--dry-run`` included.
    """
    from riseup.preprocessing.windowing import nights

    records = {name: body.record() for name, body in read_sets.items()}
    observed = task.units[list(task_units.OBSERVATION_COLUMNS)]
    try:
        intervals = tabular.read_intervals_for(root, records, participant_ids=observed[_PID].astype(str),
                                               filesystem=filesystem, byte_budget=byte_budget,
                                               force_full_read=force_full_read)
        tabular.assemble(observed, list(night_texts), root, unit=unit, filesystem=filesystem,
                         byte_budget=byte_budget, force_full_read=force_full_read, night_sets=records,
                         intervals=intervals)
    except ValueError as error:
        _fail(str(error))
    windows = observed[list(nights.WINDOW_COLUMNS)]
    counts = {}
    for name, body in read_sets.items():
        summary = nights.summarise(intervals, windows, columns=body.columns, statistics=["n"],
                                   min_nights=body.min_nights)
        counts[name] = {c: int((summary[f"{c}__n"] >= body.min_nights).sum()) for c in body.columns}
    return intervals, counts


def plan_experiment(
    root: paths.StorePath,
    spec: ExperimentSpec,
    *,
    filesystem=None,
    byte_budget: int | None = None,
    force_full_read: bool = False,
    options: ExperimentOptions | None = None,
    recorded: bool = False,
) -> ExperimentPlan:
    """Build the units, list the rounds and their run ids, and price every read. Fits nothing.

    Reads the coverage table, the label file and the split (each priced, as
    ``tasks.support.build_task`` does), the feature stores' ``config.json`` and,
    when a rung reads covariates, the covariates table (the sets' names only,
    priced): its content hash is part of the run ids. No feature row and no
    epoch.

    Raises
    ------
    tasks.support.NotSupported
        The task cannot run on this root.
    ExperimentError
        A rung that cannot run as written (a store on another grid, early
        stopping under ``cv``, a weighted fit of a model that takes none), or
        a covariate set the root's dictionary refuses: an unknown name, a
        limit its kind does not take, or a covariate made of the records the
        task's labels are made of (``covariates.check_set``).
    BudgetRefused
        The experiment's reads over the byte budget.

    ``options`` (:class:`ExperimentOptions`): ``weights_budget_gib`` refuses
    the plan (an :class:`ExperimentError`) when the weights it would keep are
    estimated above it (:func:`weights_estimate`, the scoring models
    counted with ``keep_scoring_models``), before anything is fitted;
    ``keep_scoring_models`` is refused under ``descriptive`` and ``apply``.

    ``recorded``: the plan of an experiment already recorded, rebuilt to be read
    (``experiments.readers``), passed to ``tasks.support.build_task``; launching
    never sets it.
    """
    if options is not None and options.workers is not None and spec.novelty is None:
        raise ExperimentError("--workers sets the processes a novelty experiment's stream rounds score in, and this "
                              "experiment has no stream round: run it without --workers")
    if options is not None and options.record_workers is not None and spec.novelty is None:
        raise ExperimentError("--record-workers sets the processes a novelty experiment's record step records its "
                              "rungs in, and this experiment has no stream round: run it without --record-workers")
    if options is not None and options.unseal_evaluate and spec.novelty is None:
        raise ExperimentError("--unseal-evaluate unseals a novelty experiment's task_evaluate readings, and this "
                              "experiment is not a novelty experiment: nothing of it is sealed. Run it without "
                              "--unseal-evaluate")
    if options is not None and options.choose_after_unseal and spec.novelty is None:
        raise ExperimentError("--choose-after-unseal lets a novelty experiment choose on a split whose task_evaluate "
                              "has been unsealed, and this experiment is not a novelty experiment: nothing of it is "
                              "sealed. Run it without --choose-after-unseal")
    if options is not None and options.keep_scoring_models and spec.protocol in ("descriptive", "apply"):
        what = ("fits each rung once on everyone it assigns" if spec.protocol == "descriptive"
                else "fits nothing: its kept models score the units")
        raise ExperimentError(f"--keep-scoring-models keeps the models an experiment scores on people held out from "
                              f"them, and protocol {spec.protocol!r} {what}, holding no one out. Run it without "
                              "--keep-scoring-models")
    if spec.novelty is not None and options is not None and options.wandb:
        raise ExperimentError("--wandb tracks rounds that train, and a novelty experiment's stream rounds train "
                              "nothing: what they record is in the run tree (each round's metrics.json, the search "
                              "records) and the experiment record. Run it without --wandb")
    if spec.protocol == "apply":
        return _plan_apply(root, spec, filesystem=filesystem, byte_budget=byte_budget, force_full_read=force_full_read)
    if spec.novelty is not None:
        # A state task's experiment: one stream round per scorer setting.
        from riseup.models.novelty import experiment as novelty_experiment

        return novelty_experiment.plan(root, spec, filesystem=filesystem, byte_budget=byte_budget,
                                       force_full_read=force_full_read, options=options)
    try:
        # Every fit run id and analysis id records the cohort.
        cohort = runs.require_cohort(root, filesystem=filesystem)
    except runs.NoCohort as error:
        _fail(str(error))
    unmatched_spec = dataclasses.replace(spec.task, matched=False)
    # A matched task is built twice; the second build takes the first's reads and grid (support.SharedReads).
    shared = support.SharedReads() if spec.task.matched else None
    task = support.build_task(root, unmatched_spec, filesystem=filesystem, byte_budget=byte_budget,
                              force_full_read=force_full_read, shared=shared, recorded=recorded)
    keyed = task_units.with_occasions(task.units, task.occasions)
    unnamed = [c for c in schema.scoring_key(spec.task.level) if keyed[c].isna().any()]
    if unnamed:
        # The scoring key must be total on every scored row (models.schema.assert_scored_rows).
        _fail(f"level {spec.task.level!r} scores each ({', '.join(schema.scoring_key(spec.task.level))}) once, and "
              f"{int(keyed[unnamed].isna().any(axis=1).sum()):,} unit(s) have no "
              f"{', '.join(unnamed)}: this store records no recording sessions for them")
    matched = None
    if spec.task.matched:
        matched = support.build_task(root, spec.task, filesystem=filesystem, byte_budget=byte_budget,
                                     force_full_read=force_full_read, shared=shared, recorded=recorded)
    if spec.protocol == "single_split":
        _check_single_split(task, spec, matched=matched)
    elif spec.protocol == "descriptive":
        _check_describe(task, spec, options=options)
    else:
        _check_nested_cv(task, spec, matched=matched)
    if spec.groupings:
        _check_groupings(root, spec.groupings, filesystem=filesystem)
    rounds = rounds_for(spec.protocol, task.n_folds, inner=spec.inner)
    unit = spec.task.unit

    configs: dict[str, dict] = {}
    table_sources: list[str] = []
    for rung in spec.rungs:
        _check_rung_runs(rung, spec.weighting)
        for text in rung.sources:
            if text not in table_sources:
                table_sources.append(text)
            source = tabular.parse_source(text)
            if source.kind in ("features", "window_qc") and source.name not in configs:
                try:
                    configs[source.name] = tabular.check_store(
                        root, source.name, unit, split=spec.task.split, assignment_hash=task.assignment_hash,
                        filesystem=filesystem)
                except ValueError as error:
                    _fail(f"rung {rung.name!r}: {error}")
            if source.kind == "features":
                circadian = source.circadian_families
                config = configs[source.name]
                minimum = config.get("min_valid_days_per_window")
                if circadian and minimum is not None and int(config["length"]) < int(minimum):
                    _fail(tabular.circadian_not_applicable_message(
                        source.text, circadian, length=int(config["length"]), minimum=int(minimum)))

    if spec.covariate_sets:
        from riseup.preprocessing.tables import covariates as covariates_table

        if covariates_table.covariates_bytes(root, filesystem=filesystem) is None:
            _fail(f"rung(s) read covariates, and this root holds no covariates table with its dictionary "
                  f"({covariates_table.COVARIATES_STEM}.{{parquet,csv,tsv}} and "
                  f"{covariates_table.DICTIONARY_FILENAME}, supplied by the dataset owner beside participants)")
    night_texts = [s for s in table_sources if tabular.parse_source(s).kind == "nights"]
    read_sets = {tabular.parse_source(s).name: spec.night_sets[tabular.parse_source(s).name] for s in night_texts}
    if read_sets or any(r.input_kind == "array" for r in spec.rungs):
        _check_named_columns(root, spec, read_sets, unit, filesystem=filesystem)
    # Each embedding set resolved to its run over the unmatched units: planned and priced whether or not it is
    # computed yet; fitting refuses one that is not (run_experiment), the dry run never does.
    resolved = embedding_plans(root, spec, task=task, filesystem=filesystem, byte_budget=byte_budget,
                               force_full_read=force_full_read)
    embeddings = {name: _embedding_set_entry(planned) for name, planned in resolved.items()}

    def runs_of_job(outer: t.Any) -> dict[str, str]:
        """Embedding set -> the run the job of round ``outer`` reads (``ExperimentPlan.embedding_runs_for``)."""
        return {name: _run_of_job(name, entry, outer) for name, entry in embeddings.items()}

    def fitted_set(text: str) -> bool:
        source = tabular.parse_source(text)
        return source.kind == "embeddings" and source.name in embeddings and embeddings[source.name]["run_id"] is None

    priced: dict[str, int | None] = {}
    if table_sources:
        once = {name: entry["run_id"] for name, entry in embeddings.items() if entry["run_id"] is not None}
        priced.update(tabular.price_sources(root, [tabular.parse_source(s) for s in table_sources
                                                   if not fitted_set(s)],
                                            filesystem=filesystem, epoch_length_s=unit.epoch_length_s,
                                            embedding_runs=once))
        for text in table_sources:
            source = tabular.parse_source(text)
            if fitted_set(text):
                # One run per job, each read once: priced as the sum of its runs, a run not complete at the table it
                # will be.
                total = 0
                for run in embeddings[source.name]["runs"]:
                    if run["state"] != "complete":
                        total += resolved[source.name][run["outer"]].estimated_bytes
                        continue
                    listed = tabular.price_sources(root, [source], filesystem=filesystem,
                                                   embedding_runs={source.name: run["run_id"]})[text]
                    total = None if listed is None or total is None else total + listed
                priced[text] = total
            elif source.kind == "embeddings" and source.name in embeddings \
                    and embeddings[source.name]["state"] != "complete":
                # Not computed yet (or not finished): priced at the table it will be, so a dry run is never refused
                # as unpriced (a half-written run's listing would understate it).
                priced[text] = embeddings[source.name]["estimated_bytes"]
    array_rungs = [r for r in spec.rungs if r.input_kind == "array"]
    for rung in array_rungs:
        priced[f"epochs for rung {rung.name}"] = array_bytes(root, task, unit.epoch_length_s, len(rounds), filesystem)
    if any(_keeps_deployable(r, spec) and domain_mod.reads_wearables(_rung_inputs(r)) for r in spec.rungs):
        # A kept model records its domain, the device models on the daily rows it was fitted on:
        # read at keep time, priced here (nothing to read where the root holds no daily table).
        daily = domain_mod.daily_source_bytes(root, filesystem=filesystem)
        if daily is not None:
            priced["daily"] = daily
    if priced:
        total = None if any(v is None for v in priced.values()) else int(sum(priced.values()))
        message = budget.refusal(
            total, force=force_full_read, budget=byte_budget,
            hint="run fewer rungs (--rungs), or sweep feature stores over the task's participants only",
            root=root,
        )
        if message is not None:
            raise BudgetRefused(message)

    # Each demographics source's columns must exist (so --dry-run fails on a wrong
    # name), and its lookup rules and the file's content over its columns on this
    # root enter the run ids.
    demographics: dict[str, list[str]] = {}
    participants_versions: dict[str, str] = {}
    texts = [s for s in table_sources if tabular.parse_source(s).kind == "demographics"]
    if texts:
        from riseup.preprocessing.tables import participants as participants_table

        try:
            people = participants_table.read_participants(root, filesystem=filesystem)
            dictionary = participants_table.read_dictionary(root, filesystem=filesystem)
        except (FileNotFoundError, ValueError) as error:
            _fail(f"a demographics source reads the root's participants file: {error}")
        target_columns = demographics_target_columns(root, spec.task.task, spec.task.labelling, filesystem=filesystem)
        for text in texts:
            reading = tabular.demographics_reading_target(tabular.parse_source(text), target_columns)
            if reading:
                _fail(f"source {text!r} reads the participants column(s) {reading}, from which the task's label "
                      f"file {spec.task.labelling!r} was built: the model would read its own target. Name only "
                      "the other role (demographics[age=<column>] or demographics[sex=<column>])")
            try:
                demographics[text] = tabular.demographics_lookup(people, tabular.parse_source(text))
                participants_versions[text] = tabular.demographics_version(people, tabular.parse_source(text),
                                                                           dictionary)
            except ValueError as error:
                _fail(str(error))

    if texts:
        # The demographics columns as a model would read them, over every unit: a
        # column with no value for any unit is refused now, not at the first fit.
        try:
            tabular.assemble(task.units[list(task_units.OBSERVATION_COLUMNS)], texts, root, unit=unit,
                             filesystem=filesystem, byte_budget=byte_budget, force_full_read=force_full_read)
        except ValueError as error:
            _fail(str(error))
    for text in table_sources:
        source = tabular.parse_source(text)
        if source.kind != "embeddings":
            continue
        if source.name in embeddings:
            # A set's run is checked once it is complete (and again before anything is fitted); until then it is
            # planned, priced and said not computed. A fitted set's runs, each against its job's people.
            for run in embeddings[source.name]["runs"]:
                if run["state"] == "complete":
                    _check_embeddings(root, source, unit, run_id=run["run_id"],
                                      grid_hash=resolved[source.name][run["outer"]].spec.data["unit_grid"],
                                      n_windows=embeddings[source.name]["n_windows"], fitted_on=run["fitted_on"],
                                      filesystem=filesystem)
        else:
            _check_embeddings(root, source, unit, run_id=source.name, filesystem=filesystem)
    intervals, night_counts = None, {}
    if read_sets:
        intervals, night_counts = _plan_nights(root, task, read_sets, night_texts, unit, filesystem=filesystem,
                                               byte_budget=byte_budget, force_full_read=force_full_read)

    covariates, versions, not_applicable = None, {}, []
    if spec.covariate_sets:
        from riseup.preprocessing.tables import covariates as covariates_table

        sets = {name: dict(body.inputs) for name, body in spec.covariate_sets.items()}
        try:
            covariates = tabular.read_covariates_for(root, sets, filesystem=filesystem, byte_budget=byte_budget,
                                                     force_full_read=force_full_read)
        except ValueError as error:
            _fail(str(error))
        try:
            covariates_table.assert_covariates(*covariates)
        except ValueError as error:  # schema.SchemaError
            _fail(f"the root's covariates table fails its gate: {error}")
        _check_covariates(spec, covariates[1])
        versions = {name: covariates_table.source_version(covariates[0], covariates[1], body.names)
                    for name, body in spec.covariate_sets.items()}
        not_applicable = _not_applicable(spec, covariates[1])

    # One reading of the build: a finished one's id, or, beside an unknown one, the id of a build that never recorded
    # itself as finished, so the same experiment on two such builds is two experiments with two sets of rounds.
    build = runs.read_build(root, filesystem=filesystem)
    build_id = build.canonical_build_id
    split_id = split_rules.frozen_split_id(name=spec.task.split, assignment_hash=task.assignment_hash)
    record = task.record()
    level_of = {r.name: r.level for r in spec.rungs}
    people = _people_of(task.units)
    # A permutation control's classes are permuted within the protocol's part column: the draw differs
    # by it, so it is the control learner's (RunSpec.permute_within). Decided here, once: run_experiment
    # reads it from the control's run spec.
    permute_within = task_units.TASK_SET_COLUMN if spec.protocol == "single_split" else "outer_fold"
    # Whether the task's fit reads labels (its preset's fit_reads_labels): a fit that does not is identified
    # without the label version (fit.task_content) and handed the observation columns only (run_experiment).
    reads_labels = presets.get(spec.task.task).fit_reads_labels

    rows, run_specs = [], {}
    k_parts = task.n_folds
    everyone = sorted(set(task.units[_PID].astype(str)))
    vote = _vote_selection(spec)
    for rung in spec.rungs:
        # The input level hashed in the learner: a unit, a sequence and its gap budget, or a key and its pooling.
        level = ("unit" if level_of[rung.name] == "unit" else rung.run_level if level_of[rung.name] == "key"
                 else f"sequence:{spec.sequence_max_gap_days}")
        n_trials = 1 if rung.search is None else search_mod.n_candidates(rung.search)
        bayes = rung.search is not None and rung.search["method"] == "bayes"
        selection = _round_selection(rung, selection=spec.selection, vote=vote)
        # Per job: a set read the same by every job names the same run in each (so its ids are as they were); a set
        # whose embedder fits its input on people names the job's own run.
        inputs_of = {rnd.outer: _store_provenance(
            rung, configs, unit.epoch_length_s, covariate_sets=spec.covariate_sets, task=spec.task,
            source_versions=versions, demographics=demographics, participants_versions=participants_versions,
            night_sets=spec.night_sets, embedding_sets=spec.embedding_sets, embedding_runs=runs_of_job(rnd.outer))
            for rnd in rounds}
        for index, rnd in enumerate(rounds):
            inputs = inputs_of[rnd.outer]
            inner = None if rnd.inner is None else [{"fit": list(f), "tune": j} for f, j in rnd.inner]
            final = rnd.outer == FINAL_ROUND
            if rnd.describe:
                # descriptive: one fit on everyone the task reads, assigning them; nothing chosen.
                base = fit_verb.plan_fit(
                    model=rung.model, params=rung.params, task_record=record, weighting=spec.weighting, level=level,
                    inputs=inputs, selection=None, seed=rung.seed, split_id=split_id, cohort=cohort,
                    labelling_id=task.labelling_id, canonical_build_id=build_id,
                    unfinished_build_id=build.unfinished_build_id, reads_labels=reads_labels)
                run_specs[(rung.name, index)] = base
                run_id = runs.find_round(root, fit_verb.round_spec(base, role="describe", fit_ids=everyone,
                                                                   selection=None),
                                         outer=fit_verb.DESCRIBE_OUTER, filesystem=filesystem)
                rows.append({
                    "rung": rung.name, "round": index, "outer": rnd.outer, "evaluate_part": None,
                    "select_part": None, "fit_parts": [], "subsets": None, "refit": False, "run_id": run_id,
                    "rounds": {"describe": run_id},
                    "state": runs.run_state(runs.run_dir(root, run_id), filesystem=filesystem), "inner": None,
                    "n_trials": 1, "n_fits": 1,
                })
                continue
            base = fit_verb.plan_fit(
                model=rung.model, params=rung.params, task_record=record, weighting=spec.weighting, level=level,
                inputs=inputs,
                selection=(_round_selection(rung, selection=spec.selection, final=True, vote=vote) if final
                           else selection),
                seed=rung.seed, split_id=split_id, cohort=cohort, labelling_id=task.labelling_id,
                canonical_build_id=build_id, unfinished_build_id=build.unfinished_build_id,
                permute_targets=rung.permute_targets, permute_within=permute_within, reads_labels=reads_labels,
                permute_scheme=(PERSON_DONORS if spec.task.target_kind == "value" or task.several_states is not None
                                else None),
            )
            run_specs[(rung.name, index)] = base
            if final and rung.permute_targets is not None:
                # A permutation control keeps no model (_keeps_deployable), and the final round's one product is the
                # kept model: a control has no final job, so it is neither fitted nor recorded. Its base spec stays
                # in run_specs, which holds every round of the protocol for every rung: what a rung reads
                # (_inputs_by_rung, in the experiment's id) is recorded over those rounds, whatever was fitted.
                continue
            if rnd.subsets is not None:
                # single_split: every rung is fitted on task_fit and scored on task_select, whether
                # or not it chooses; its fit reads task_select only when it chooses there.
                refit = bool(spec.refit)
                n_fits = n_trials + (1 if refit else 0)
                first = _job_first_fit(rnd, people, everyone)
            elif final:
                # Planned, hashed and counted; fitted after the outer rounds. Its fit reads every part; under inner
                # holdout its choice reads the outer rounds' trials, under inner cv its own inner rounds.
                refit = True
                n_fits = (n_trials * len(inner) + 1) if inner is not None else (k_parts * n_trials + 1 if bayes else 1)
                first = _job_first_fit(rnd, people, everyone)
            elif spec.inner == "holdout":
                # As single_split, on parts: the select part always recorded.
                refit = True
                n_fits = n_trials + 1
                first = _job_first_fit(rnd, people, everyone)
            else:
                # inner cv: every rung runs its inner rounds, then a refit on all its fit parts.
                refit = True
                n_fits = n_trials * len(inner) + 1
                first = _job_first_fit(rnd, people, everyone)
            # Every round the job's spec already determines, and its least complete one's state: an
            # unsearched job's select (or inner) rounds and its refit, whose count a select
            # round's manifest gives once complete. A searched rung's trials are drawn as it runs, so its
            # rounds are resolved then (UNRESOLVED).
            # The final round's setting is chosen as the run goes (from the outer rounds' trials, or by its own
            # search): resolved then, as a searched job's rounds are.
            run_id, known, state = None, None, UNRESOLVED
            if final:
                state = UNRESOLVED
            elif rung.search is None:
                if rnd.subsets is not None:
                    selects = [(people(rnd.subsets["fit"]), people(rnd.subsets["select"]))]
                    refit_ids = people(rnd.subsets["fit"], rnd.subsets["select"]) if refit else None
                elif spec.inner == "holdout":
                    selects = [(people(*rnd.fit_parts), people(rnd.select_part))]
                    refit_ids = people(*rnd.fit_parts, rnd.select_part)
                else:
                    selects = [(people(*r["fit"]), people(r["tune"])) for r in inner]
                    refit_ids = people(*rnd.fit_parts)
                known, state = _known_rounds(root, base, role=first[0], selects=selects, refit_ids=refit_ids,
                                             uses_tuning=_uses_tuning(rung), outer=rnd.outer, filesystem=filesystem)
                run_id = known["select"][0]
            rows.append({
                "rung": rung.name, "round": index, "outer": rnd.outer,
                "evaluate_part": rnd.evaluate_part, "select_part": rnd.select_part, "fit_parts": list(rnd.fit_parts),
                "subsets": None if rnd.subsets is None else dict(rnd.subsets), "refit": refit, "run_id": run_id,
                "rounds": known, "state": state, "inner": inner, "n_trials": n_trials, "n_fits": n_fits,
            })
    jobs = pd.DataFrame(rows, columns=JOB_COLUMNS)
    weights = weights_estimate(spec, jobs, n_units=len(task.units),
                               keep_scoring_models=options is not None and options.keep_scoring_models)
    _refuse_over_weights_budget(weights, options)
    return ExperimentPlan(root=root, filesystem=filesystem, spec=spec, task_units=task, matched_units=matched,
                          rounds=rounds, jobs=jobs, run_specs=run_specs, priced=priced, store_configs=configs,
                          cohort=cohort, build_id=build_id, unfinished_build_id=build.unfinished_build_id,
                          split_id=split_id, covariates=covariates,
                          covariates_source_versions=versions, not_applicable=not_applicable, weights=weights,
                          intervals=intervals, night_counts=night_counts, embeddings=embeddings)


# --- the apply protocol -------------------------------------------------------------------------


def _plan_apply(root, spec: ExperimentSpec, *, filesystem, byte_budget: int | None,
                force_full_read: bool) -> ExperimentPlan:
    """An ``apply`` experiment's plan: each rung's kept model found on this root and checked against the
    experiment's task (unit, level, classes), the units built once without a label file or a split,
    every read priced before the first is made (``apply.units_prices``, ``apply.input_prices``). Writes nothing.

    Raises
    ------
    ExperimentError
        A kept reference that does not resolve, a kept model whose unit, level, classes or inputs differ (naming
        what differs), a kept model deciding by another unit aggregation than the experiment's (a vote, which an
        apply spec cannot state), a class the root's labels lack.
    BudgetRefused
        The reads over the byte budget, refused before any is read.
    """
    from riseup.models import apply as apply_mod
    from riseup.models import kept as kept_mod
    from riseup.models.tasks import units as units_mod

    try:
        cohort = runs.require_cohort(root, filesystem=filesystem)
    except runs.NoCohort as error:
        _fail(str(error))
    task = spec.task
    # Every kept model found and checked against the task, and every read priced, before the first read: the units'
    # (once) and each model's inputs.
    found_models: list[tuple[KeptRung, t.Any]] = []
    priced: dict[str, int | None] = apply_mod.units_prices(root, task, filesystem=filesystem)
    for kept_rung in spec.kept:
        try:
            found = kept_mod.resolve(kept_rung.kept, kept_root=root, target_root=root, filesystem=filesystem)
            apply_mod.check_task(task, apply_mod.kept_task(found))
        except (kept_mod.KeptRefused, support.NotSupported) as error:
            _fail(f"rung {kept_rung.name!r} ({kept_rung.kept}): {error}")
        # The experiment scores every rung by its own unit aggregation (an apply spec takes no threshold policy, so
        # never a vote): a kept model deciding by another rule would be scored by a rule it does not decide by.
        kept_aggregation = (found.record.get("decision_rule") or {}).get("aggregation")
        if kept_aggregation is not None and kept_aggregation != spec.unit_aggregation:
            _fail(f"rung {kept_rung.name!r} ({kept_rung.kept}): the kept model decides by aggregation "
                  f"{kept_aggregation!r}, and this experiment scores by {spec.unit_aggregation!r} "
                  "(level_aggregation.units), so it would be scored by a rule it does not decide by. "
                  "riseup.run.apply applies a kept model by its own rule, its cut-off included")
        found_models.append((kept_rung, found))
        for what, n_bytes in apply_mod.input_prices(root, found.record, epoch_length_s=task.unit.epoch_length_s,
                                                    filesystem=filesystem).items():
            priced[f"{what} for rung {kept_rung.name}"] = n_bytes
    total = None if any(v is None for v in priced.values()) else int(sum(priced.values()))
    message = budget.refusal(total, force=force_full_read, budget=byte_budget,
                             hint="apply fewer kept models (--rungs)", root=root)
    if message is not None:
        raise BudgetRefused(message)
    applications: dict[str, t.Any] = {}
    units = None
    rows = []
    for kept_rung, found in found_models:
        try:
            if units is None:
                units = apply_mod.application_units(root, task, filesystem=filesystem, byte_budget=byte_budget,
                                                    force_full_read=force_full_read)
            planned = apply_mod.plan(root, found, task=task, units=units, filesystem=filesystem,
                                     byte_budget=byte_budget, force_full_read=force_full_read)
        except (kept_mod.KeptRefused, support.NotSupported) as error:
            _fail(f"rung {kept_rung.name!r} ({kept_rung.kept}): {error}")
        applications[kept_rung.name] = planned
        rows.append({"rung": kept_rung.name, "round": None, "outer": None, "evaluate_part": None, "select_part": None,
                     "fit_parts": [], "subsets": None, "refit": False, "run_id": planned.run_id,
                     "rounds": {"kept": found.round_id}, "state": planned.state, "inner": None, "n_trials": 0,
                     "n_fits": 0})
    labelled = units.labelled
    if labelled is None:
        # A root without the task's label file: the units carry no target (predictions only).
        if task.target_kind == "classes":
            table = units.units.assign(label_state=pd.array([pd.NA] * len(units.units), dtype="string"),
                                       target=pd.array([pd.NA] * len(units.units), dtype="string"))
        else:
            table = units.units.assign(target_value=np.full(len(units.units), np.nan))
        counts = pd.DataFrame(columns=["fold", "target", "n_units", "n_participants"])
        labelling_id = label_version = None
    else:
        table = labelled.drop(columns=[c for c in (pre_schema.OCCASION_COLUMN,) if c in labelled.columns])
        counts = (units_mod.class_counts(table, level=task.level, occasions=units.occasions)
                  if task.target_kind == "classes" else
                  units_mod.value_counts(table, level=task.level, occasions=units.occasions))
        labelling_id, label_version = units.labelling.labelling_id, units.labelling.label_source_version
    task_units_ = support.TaskUnits(
        spec=task, units=table.reset_index(drop=True),
        units_hash=units_mod.units_hash(table, target_kind=task.target_kind) if labelled is not None else "",
        counts=counts, labelling_id=labelling_id, label_source_version=label_version, assignment_hash=None,
        fold_assignment_hash=None, matching_hash=None, n_folds=0, label_spans_off_record=None,
        occasions=units.occasions)
    build = runs.read_build(root, filesystem=filesystem)
    return ExperimentPlan(root=root, filesystem=filesystem, spec=spec, task_units=task_units_, matched_units=None,
                          rounds=[], jobs=pd.DataFrame(rows, columns=JOB_COLUMNS), run_specs={}, priced=priced,
                          store_configs={}, cohort=cohort, build_id=build.canonical_build_id,
                          unfinished_build_id=build.unfinished_build_id, split_id="", applications=applications)


def _application_scoring(plan: ExperimentPlan, planned, labelled_ids: t.Collection[str]):
    """Who one rung's application is scored over (``models.apply.whom_scored``, the rule
    ``riseup.experiments.readers`` reads ``riseup.run.apply``'s applications by): on the cohort its model was kept
    on, the labelled people its experiment held out for evaluation; on another, everyone labelled."""
    from riseup.models import apply as apply_mod

    return apply_mod.whom_scored(plan.root, planned.kept.record, labelled_ids, labelled=planned.labelled,
                                 same_cohort=planned.same_cohort is not None, filesystem=plan.filesystem)


def _scoring_entry(planned, whom, n_people: int | None) -> dict[str, t.Any]:
    """One rung's entry of an ``apply`` experiment record's ``scored_on``: whether the root holds the task's
    labels, whether its model was kept on this root's cohort, how its scores are read (``apply.HELD_OUT``,
    ``apply.EXTERNAL_CHECK``, or ``None``: nobody), over how many people, and why nobody."""
    return {"labelled": bool(planned.labelled), "same_cohort": planned.same_cohort is not None,
            "scoring": whom.scoring, "n_people_scored": None if whom.scoring is None else n_people,
            "reason": whom.reason}


def apply_scoring(plan: ExperimentPlan) -> dict[str, dict[str, t.Any]]:
    """Who each rung of an ``apply`` experiment's plan will be scored over, before anything is applied.

    The rule is ``models.apply.whom_scored``'s, over the people the root's labels
    give the task's units: on the cohort a rung's model was kept on, only those
    its experiment held out for evaluation (``apply.scored_on``); on another,
    everyone labelled. What ``--dry-run`` prints; the run records the same
    entries over the people its applications scored (``record["scored_on"]``).

    Returns
    -------
    dict
        Rung -> ``{"labelled", "same_cohort", "scoring", "n_people_scored", "reason"}``.
    """
    out = {}
    for name, planned in plan.applications.items():
        labelled = planned.units.labelled
        ids = set() if labelled is None else set(labelled[_PID].astype(str))
        whom = _application_scoring(plan, planned, ids)
        out[str(name)] = _scoring_entry(planned, whom, len(ids) if whom.people is None else len(whom.people))
    return out


def _run_apply(plan: ExperimentPlan, *, device: str, overwrite: bool, command: str | None, byte_budget: int | None,
               force_full_read: bool, progress: bool, reduce_rows, rescore: bool) -> ExperimentOutcome:
    """An ``apply`` experiment: each rung's kept model applied to the root (``models.apply.run``; nothing fitted),
    its scored rows, where the root has labels, handed on under the rung's name.

    Each application is ``<root>/runs/apply-<h16>/``, read back when complete.
    ``rescore`` applies nothing: an application that is not complete is refused.

    **Whom a rung is scored over** is ``models.apply.whom_scored``'s rule, the
    one ``riseup.experiments.readers`` reads an application by: on the cohort
    its model was kept on, only the labelled people its experiment held out for
    evaluation (a ``single_split`` model's ``task_evaluate``; nobody for
    ``nested_cv``'s final round); on another cohort, everyone labelled. The
    application is written whole either way; only the rows handed on are those
    people's. The record says it per rung (``scored_on``, outside the
    identity: the question and the units are the same), and the balance
    report describes the people some rung scored.
    """
    from riseup.models import apply as apply_mod

    spec = plan.spec
    collected, states, run_ids, entries, applied = [], [], [], {}, []
    scored_on: dict[str, dict] = {}
    scored_people: set[str] = set()
    cluster_info: dict[str, dict] = {"positive_clusters": {}, "reported": {}, "imputed": {}}
    for name, planned in tqdm(plan.applications.items(), desc="applications", unit="model", disable=not progress):
        if rescore and planned.state != "complete":
            raise fit_verb.FitRequired(f"application {planned.run_id} of rung {name!r} is {planned.state}, and a "
                                       "rescore applies nothing; run without --rescore")
        application = apply_mod.run(planned, overwrite=overwrite, device=device, command=command,
                                    byte_budget=byte_budget, force_full_read=force_full_read)
        states.append("applied" if application.state == "applied" else "skipped")  # nothing is fitted
        run_ids.append(application.run_id)
        applied.append(application.directory)
        entries[name] = [{"round": None, "outer": None, "evaluate_part": None, "select_part": None, "fit_parts": [],
                          "subsets": None, "refit": False, "inner": None, "run_id": application.run_id,
                          "rounds": {"kept": planned.kept.round_id}, "state": "complete", "trials": None,
                          "chosen": None, "search": None, "kept": planned.kept.reference,
                          "kept_id": planned.kept.kept_id,
                          "decision_rule": dict(planned.kept.record["decision_rule"])}]
        held = application.scored_rows
        people = set() if held is None else set(held[_PID].astype(str))
        whom = _application_scoring(plan, planned, people)
        if whom.people is not None:
            people &= whom.people
        scored_on[str(name)] = _scoring_entry(planned, whom, len(people))
        if whom.scoring is not None:
            if whom.people is not None:
                held = held.loc[held[_PID].astype(str).isin(whom.people).to_numpy(dtype=bool)].reset_index(drop=True)
            rows = held.assign(rung=name).astype(schema.scored_row_dtypes(spec.task.target_kind))
            collected.append(rows if reduce_rows is None else reduce_rows(rows))
            scored_people |= people
        if spec.task.clustering:
            # The cluster the kept round identified on its own selection data, read from its rule: an application
            # never identifies one on the root it scores; none, no cluster_auroc.
            rule = planned.kept.record["decision_rule"]
            cluster_info["positive_clusters"].setdefault(None, {})[(name, 0)] = rule.get("positive_cluster")
    jobs = plan.jobs.copy()
    jobs["state"] = states
    jobs["run_id"] = run_ids
    kind = spec.task.target_kind
    rows = (pd.concat(collected, ignore_index=True) if collected
            else pd.DataFrame(columns=schema.scored_row_columns(kind)).astype(schema.scored_row_dtypes(kind)))
    calendar = None
    if collected and spec.task.positive_class is not None:
        calendar = calendar_table(plan, {}, byte_budget=byte_budget, force_full_read=force_full_read)
        # The people some rung scored: everyone labelled, but on a kept model's own cohort.
        calendar = calendar.loc[calendar[_PID].astype(str).isin(scored_people).to_numpy(dtype=bool)].reset_index(
            drop=True)
        calendar["fold"] = pd.array([0] * len(calendar), dtype="Int64")
    record = {
        "spec": spec.raw,
        "spec_source": dict(spec.source),
        "units": plan.task_units.record(),
        "matched_units": None,
        "cohort": plan.cohort,
        "runs": entries,
        "applications": applied,
        "scored_on": scored_on,
        "analyses": ["unmatched"],
        "primary_matched": None,
        "trim": None,
        "rounds": [],
        "canonical_build_id": plan.build_id,
        **plan.unfinished_build(),
        "inputs": _inputs_by_rung(plan),
        "split_id": None,
        "missing_inputs": [],
        "unpredicted": [],
        "thresholds": [],
        "code_version": runs.code_version(),
        "packages": runs.package_versions(),
        "memory_limit_bytes": None,
        "kept": {},
    }
    several = several_states_record(plan.task_units)
    if several is not None:
        record["several_states"] = several
    return ExperimentOutcome(record=record, rows=rows, thresholds=None, jobs=jobs, calendar=calendar, selection=None,
                             clustering=cluster_info if spec.task.clustering else None)


def identity_fields(plan: ExperimentPlan) -> dict[str, t.Any]:
    """The fields of a fitting experiment's record its id is a hash of, as the record holds them.

    ``spec``, ``units``, ``cohort``, ``matched_units``, ``canonical_build_id``,
    ``unfinished_build_id`` (only where the plan read a build that never recorded
    itself as finished: :meth:`ExperimentPlan.unfinished_build`) and ``inputs``
    (``analysis.io.results.IDENTITY_FIELDS`` and
    ``OPTIONAL_IDENTITY_FIELDS``): what was asked, of which data. Read off the
    plan, so the id an experiment will be recorded under is known before
    anything is fitted (a dry run finding it recorded); :func:`run_experiment`
    writes these into its record. Not an ``apply`` or novelty experiment's.
    """
    return {
        "spec": plan.spec.raw,
        "units": plan.task_units.record(),
        "matched_units": None if plan.matched_units is None else plan.matched_units.record(),
        "cohort": plan.cohort,
        "canonical_build_id": plan.build_id,
        **plan.unfinished_build(),
        "inputs": _inputs_by_rung(plan),
    }


def dataset_reads(
    task: task_spec.TaskSpec | None = None,
    *,
    plan: ExperimentPlan | None = None,
    splits: t.Iterable[str | None] = (),
    features: t.Iterable[str | None] | None = (),
) -> dict[str, t.Any]:
    """Everything a model run reads of its dataset by name, as its registration declares it (``io.run_marker``).

    The one list every model runner registers from, so that a command writing a part of the dataset the run reads
    is refused while it runs (``run_marker.overlap``). Always the canonical tables; then, by name:

    - the label files of ``task`` (the plan's task when ``plan`` is given): its labelling, its ``cold_in``
      labellings and its events files (``anchors``, ``resumes``), each read where its units are built
      (``tasks.support.build_task``);
    - with ``plan``, what its record reads too: each novelty reading's labelling and the ``anchors`` files of that
      labelling's family (``tasks.support.family_anchors``, read off the root's label catalogue, as
      ``tasks.support.reading_starts`` finds them), and the spec's ``groupings``;
    - the task's split, and ``splits``;
    - the feature sets: ``features``, or with ``plan`` every store its rungs read (:attr:`ExperimentPlan.
      store_configs`) and, under ``apply``, every store its kept models read;
    - with ``plan``, the embedding runs its rungs read (:attr:`ExperimentPlan.embeddings`).

    Parameters
    ----------
    task : tasks.spec.TaskSpec, optional
        The task whose units the run builds; ``None`` with ``plan``, or for a run reading no task (pretraining).
    plan : ExperimentPlan, optional
        An experiment's plan.
    splits : iterable of str
        Other splits the run reads by name (pretraining's frozen split).
    features : iterable of str, or None
        Feature configurations the run reads, ``None`` for every one; added to the plan's.

    Returns
    -------
    dict
        ``run_marker.parts``' record.
    """
    from riseup.preprocessing.io import run_marker
    from riseup.preprocessing.outcomes import labels as label_files

    if task is None and plan is not None:
        task = plan.spec.task
    names: list[str | None] = []
    split_names: list[str | None] = list(splits)
    if task is not None:
        names.extend([task.labelling, *(task.cold_in or ())])
        names.extend(getattr(task, role, None) for role in label_files.EVENTS_ROLES)
        split_names.append(task.split)
    stores = None if features is None else list(features)
    embeddings: list[str | None] = []
    if plan is not None:
        spec = plan.spec
        readings = [entry["labelling"] for entry in ((spec.novelty or {}).get("readings") or [])]
        if readings:
            listing = label_files.list_labellings(plan.root, filesystem=plan.filesystem)
            family_of = dict(zip(listing["name"].astype(str), listing["family"]))
            for name in readings:
                names.extend([name, *support.family_anchors(listing, family_of.get(name))])
        names.extend(spec.groupings)
        if stores is not None:
            stores.extend(plan.store_configs)
            for application in (plan.applications or {}).values():
                stores.extend((application.kept.record.get("inputs") or {}).get("stores") or ())
        for entry in (plan.embeddings or {}).values():
            embeddings.append(entry.get("run_id"))
            embeddings.extend(run.get("run_id") for run in entry.get("runs") or ())
    return run_marker.parts(tables=True, labels=names, splits=split_names, features=stores, embeddings=embeddings)


def scoring_rounds_to_fit(plan: ExperimentPlan, runs_record: t.Mapping[str, t.Any]) -> list[str]:
    """The scoring rounds ``--keep-scoring-models`` keeps that hold no model yet, in a recorded experiment.

    ``runs_record`` is the experiment record's ``runs`` (rung -> its jobs'
    entries). An entry kept as a scoring model (:func:`keeps_scoring`, read
    from its ``outer`` and ``subsets``), complete, whose scoring round
    (``run_id``) holds no model is one the run fits again to save it
    (``models.fit``'s ``ensure``: same rows, same seed): one model trained
    each. Sorted.
    """
    from riseup.models import kept as kept_mod

    spec = plan.spec
    found: set[str] = set()
    for rung in spec.rungs:
        for entry in runs_record.get(rung.name) or []:
            run_id = entry.get("run_id")
            if (entry.get("state") == "complete" and isinstance(run_id, str) and keeps_scoring(rung, spec, entry)
                    and not kept_mod.holds_model(plan.root, run_id, filesystem=plan.filesystem)):
                found.add(run_id)
    return sorted(found)


def _inputs_by_rung(plan: ExperimentPlan) -> dict[str, t.Any] | None:
    """What each rung read, by rung: the experiment record's ``inputs``, hashed in its id (``results.OPTIONAL_IDENTITY_FIELDS``).

    For a fitting experiment, the rung's base run spec's ``inputs``: what the
    learner level of the run tree hashes (:func:`_store_provenance`: each
    feature set's ``config.json``, the covariates' and the participants file's
    content versions, a network's channels), recorded once where it is the same
    in every round. A rung reading an embedding set fitted on people reads one
    run per job, so its inputs differ by round and are recorded by round,
    ``{outer: inputs}`` (the outer as text); :func:`recorded_inputs` gives one
    round's of either form, for a reader that needs what was read, not which
    run. For an
    ``apply`` experiment, what each application's id hashes about the model and
    its inputs: its ``source`` (kept model, decision rule, the weights'
    checksum when held) and its ``data.inputs``. ``None`` when there are no
    rungs to read anything, so such a record keeps the id it had.
    """
    if plan.applications:
        by_rung = {str(name): {"source": dict(planned.spec.source),
                               "inputs": (planned.spec.data or {}).get("inputs")}
                   for name, planned in plan.applications.items()}
    else:
        rounds_of: dict[str, dict[str, t.Any]] = {}
        for (name, index), base in plan.run_specs.items():
            rounds_of.setdefault(str(name), {})[str(plan.rounds[index].outer)] = base.inputs
        by_rung = {}
        for name, found in rounds_of.items():
            first = next(iter(found.values()))
            # The single form wherever the rounds agree, so no earlier record's id moves.
            by_rung[name] = first if all(inputs == first for inputs in found.values()) else found
    return by_rung or None


def recorded_inputs(entry: t.Any) -> t.Any:
    """One round's inputs of a rung as an experiment record keeps them (:func:`_inputs_by_rung`): the entry itself,
    or, where they are recorded by round (a rung reading an embedding set fitted on people), the first round's. Every
    round reads the same sources and sets; only the run each job read differs."""
    if isinstance(entry, t.Mapping) and entry and all(isinstance(v, list) for v in entry.values()):
        return next(iter(entry.values()))
    return entry


# --- the scored rows -------------------------------------------------------------------


def _output_kind(manifest: t.Mapping[str, t.Any]) -> str:
    """What a complete round's values are (``models.schema.SCORED_OUTPUT_KINDS``), as its manifest records it.

    Read, never defaulted: a value with no declared kind would be read
    as a probability of a class, which a regressor's number is not.

    Raises
    ------
    ValueError
        A manifest recording no ``output_kind``.
    """
    kind = manifest.get("output_kind")
    if kind not in schema.SCORED_OUTPUT_KINDS:
        raise ValueError(f"round {manifest.get('run_id') or manifest.get('round')!r} records output kind {kind!r}; "
                         f"a scored round records one of {list(schema.SCORED_OUTPUT_KINDS)}")
    return str(kind)


def _plain(value: t.Any) -> t.Any:
    """A record's value as plain JSON-able data: numpy scalars to Python, NaN to ``None``."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and value != value:
        return None
    return value


def _rows_from(units: pd.DataFrame, values: pd.DataFrame, *, rung: str, analysis: str,
               output_kind: str, outputs: t.Sequence[str], fold: int | None = None,
               target_kind: str = "classes", task_kind: str | None = None) -> pd.DataFrame:
    """Every unit of ``units`` once per output, its predicted value or NaN where it has none.

    A unit with no prediction stays, with a missing ``value``: ``analysis``
    counts what a rung could not score rather than losing it. Each row carries
    its unit's key: ``session_id`` and the unit's ``window_start`` and
    ``window_end`` (a sequence's span, when ``units`` were re-keyed to their
    sequences); and its ``occasion_id`` when ``units`` carry one
    (``tasks.units.with_occasions``), null otherwise.
    """
    grid = units.reset_index(drop=True).merge(pd.DataFrame({"output": pd.array(list(outputs), dtype="string")}),
                                              how="cross")
    joined = grid.merge(values.astype({"output": "string"}), on=_KEY + ["output"], how="left",
                        validate="many_to_one")
    n = len(joined)
    out = pd.DataFrame({
        "rung": rung,
        "fold": (joined["outer_fold"].astype("Int64") if fold is None
                 else pd.array([fold] * n, dtype="Int64")),
        "analysis": analysis,
        "participant_id": joined[_PID].astype(str),
        "session_id": joined[pre_schema.SESSION_COLUMN].astype("string"),
        "occasion_id": (joined[pre_schema.OCCASION_COLUMN].astype("string") if pre_schema.OCCASION_COLUMN in
                        joined.columns else pd.array([pd.NA] * n, dtype="string")),
        "window_start": joined["window_start"].astype("datetime64[ns]"),
        "window_end": joined["window_end"].astype("datetime64[ns]"),
        "set_id": (joined["set_id"].astype("Int64") if analysis in schema.MATCHED_ANALYSES
                   else pd.array([pd.NA] * n, dtype="Int64")),
        "role": (joined["role"].astype("string") if analysis in schema.MATCHED_ANALYSES
                 else pd.array([pd.NA] * n, dtype="string")),
        "representative": joined["representative"].astype("boolean"),
        **{c: joined[c].astype(schema.scored_row_dtypes(target_kind)[c]) for c in schema.TARGET_COLUMNS[target_kind]},
        "output": joined["output"].astype("string"),
        # One kind per rung, or a clustering rung's pair, each output its own (models.schema.output_kind_of).
        "output_kind": (output_kind if task_kind != schema.CLUSTERING else
                        [schema.output_kind_of(o, task_kind=task_kind, declared=output_kind)
                         for o in joined["output"].astype(str)]),
        "value": joined["value"].astype("float64"),
    })
    return out.astype(schema.scored_row_dtypes(target_kind))[schema.scored_row_columns(target_kind)]


def scored_rows_for_round(
    predictions: pd.DataFrame,
    *,
    rung: str,
    output_kind: str,
    unmatched_units: pd.DataFrame,
    matched_units: pd.DataFrame | t.Mapping[str, pd.DataFrame] | None,
    level: str = "unit",
    outputs: t.Sequence[str] | None = None,
    block_aggregation: str = "mean",
    fold: int | None = None,
    target_kind: str = "classes",
    task_level: str | None = None,
    task_kind: str | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """One round's predictions as scored rows, for the unmatched reading and (when given) each matched one.

    ``target_kind`` names the target columns the rows carry
    (``models.schema.scored_row_columns``): the class (``classes``) or the
    number (``value``), read from the units.

    Parameters
    ----------
    predictions : pandas.DataFrame
        The round's ``predictions.parquet`` (``models.schema.PREDICTION_COLUMNS``).
    rung, output_kind : str
    unmatched_units : pandas.DataFrame
        The predicted fold's unmatched units; with ``occasion_id``
        (``tasks.units.with_occasions``) when the task's label file groups its
        sessions into occasions, which the rows then carry.
    matched_units : pandas.DataFrame, mapping or None
        The predicted fold's matched units (a unit once per set membership):
        one table, read as the ``matched`` reading, or reading name -> table for
        several matched readings (``models.schema.MATCHED_ANALYSES``).
    level : {"unit", "sequence"}
        At the sequence level a prediction covers a person's units from its
        ``window_start`` to its ``window_end`` (one coverage block); a unit
        belongs to the prediction of its person whose span contains it.
    outputs : sequence of str, optional
        The outputs the fit run writes (its manifest's ``outputs``); by default
        those the predictions hold. A unit with no prediction gets a row per
        output with a missing ``value``.
    block_aggregation : str
        The sequence level only (:data:`BLOCK_AGGREGATIONS`), how the rows let a
        person's score combine their blocks. ``length_weighted``: one row per
        unit, each carrying its sequence's value, so the person's mean weights
        each block by its number of units (in the matched readings, its units in
        that set). ``mean``: one row per sequence (per set the sequence has a
        unit in), so a person's blocks count equally whatever their length; the
        row keeps its first unit's ``label_state``, which is safe because
        ``tasks.units.build_units`` refuses a scoring-key group whose states a
        report group splits: any of the group's states puts it in the same
        strata.
    fold : int, optional
        The ``fold`` every row carries; by default each unit's ``outer_fold``.
        ``single_split``'s round gives 0: its scored subset is scored as one,
        whichever parts it was made from.
    task_level, task_kind : str, optional
        At the **key** level (a clustering model)
        a prediction covers a scoring key's units -- its person's, session's
        or occasion's at ``task_level`` -- from its first unit's
        ``window_start`` to its last unit's ``window_end``: each unit is
        re-keyed by its key's span, and the rows are **one per key** (the
        key's first unit's columns, its ``label_state`` the first in sorted
        order), so the reduction to one score per key reads one value.
        ``task_kind`` ``clustering`` gives each output its kind
        (``models.schema.output_kind_of``).

    Returns
    -------
    rows : pandas.DataFrame
        ``models.schema.SCORED_ROW_COLUMNS``, unit- (or sequence-) level: each
        row carries its unit's (or sequence's) ``session_id``, ``window_start``
        and ``window_end``.
    counts : dict
        ``units_unpredicted`` (unmatched units with no prediction) and, per
        matched reading, ``<reading>_units_unpredicted``
        (``matched_units_unpredicted`` is always present): counted, never
        dropped in silence.
    """
    values = predictions[["participant_id", "window_start", "window_end", "output", "value"]].copy()
    values[_PID] = values[_PID].astype(pre_schema.ID_DTYPE)
    if outputs is None:
        outputs = sorted(values["output"].astype(str).unique())
    kw = {"rung": rung, "output_kind": output_kind, "outputs": outputs, "fold": fold, "target_kind": target_kind,
          "task_kind": task_kind}
    if level == "key":
        if task_level is None:
            raise ValueError("a key-level prediction covers a scoring key's units: pass task_level")
        if matched_units is not None:
            raise ValueError("a clustering task has no matched reading")
        keyed, counts_key = _units_by_key(unmatched_units, values, task_level=task_level)
        return _rows_from(keyed, values, analysis="unmatched", **kw), counts_key
    um = unmatched_units.reset_index(drop=True)
    if matched_units is None:
        readings: dict[str, pd.DataFrame] = {}
    elif isinstance(matched_units, pd.DataFrame):
        readings = {"matched": matched_units}
    else:
        readings = dict(matched_units)
    stray = sorted(set(readings) - set(schema.MATCHED_ANALYSES))
    if stray:
        raise ValueError(f"matched_units names reading(s) {stray}; the matched readings are "
                         f"{list(schema.MATCHED_ANALYSES)}")
    readings = {r: u.reset_index(drop=True) for r, u in readings.items()}
    counts = {"units_unpredicted": 0, "matched_units_unpredicted": 0}
    parts = []
    if level == "sequence" and block_aggregation not in BLOCK_AGGREGATIONS:
        raise ValueError(f"block_aggregation must be one of {BLOCK_AGGREGATIONS}, got {block_aggregation!r}")
    if level == "sequence":
        spans = values[_KEY].drop_duplicates().rename(columns={"window_start": "_ws", "window_end": "_we"})

        def to_sequences(units: pd.DataFrame) -> tuple[pd.DataFrame, int]:
            """Each unit re-keyed by the sequence containing it; a unit in none keeps its own key (unscored)."""
            numbered = units.assign(_row=np.arange(len(units)))
            joined = numbered.merge(spans, on=_PID, how="left")
            inside = (joined["window_start"] >= joined["_ws"]) & (joined["window_end"] <= joined["_we"])
            contained = joined.loc[inside.to_numpy(dtype=bool, na_value=False)]
            contained = contained.drop(columns=["window_start", "window_end"]).rename(
                columns={"_ws": "window_start", "_we": "window_end"})
            lone = numbered.loc[~numbered["_row"].isin(contained["_row"])]
            parts = [contained.drop(columns="_row")] + ([lone.drop(columns="_row")] if len(lone) else [])
            return pd.concat(parts, ignore_index=True), len(lone)

        def once(sequences: pd.DataFrame, key: list[str]) -> pd.DataFrame:
            """One row per sequence (``mean``), or every unit kept, each with its sequence's key (``length_weighted``)."""
            return sequences if block_aggregation == "length_weighted" else sequences.drop_duplicates(key)

        seq_um, counts["units_unpredicted"] = to_sequences(um)
        parts.append(_rows_from(once(seq_um, _KEY), values, analysis="unmatched", **kw))
        for reading, mu in readings.items():
            seq_mu, counts[f"{reading}_units_unpredicted"] = to_sequences(mu)
            parts.append(_rows_from(once(seq_mu, _KEY + ["set_id"]), values, analysis=reading, **kw))
    else:
        predicted = values[_KEY].drop_duplicates().assign(_hit=True)

        def unpredicted(units: pd.DataFrame) -> int:
            hit = units[_KEY].merge(predicted, on=_KEY, how="left")["_hit"].notna()
            return int((~hit.to_numpy(dtype=bool)).sum())

        counts["units_unpredicted"] = unpredicted(um)
        parts.append(_rows_from(um, values, analysis="unmatched", **kw))
        for reading, mu in readings.items():
            counts[f"{reading}_units_unpredicted"] = unpredicted(mu)
            parts.append(_rows_from(mu, values, analysis=reading, **kw))
    rows = parts[0] if len(parts) == 1 else pd.concat(parts, ignore_index=True)
    return rows, counts




def _units_by_key(units: pd.DataFrame, values: pd.DataFrame, *, task_level: str) -> tuple[pd.DataFrame, dict]:
    """Units re-keyed by their scoring key's span, one row per key (``scored_rows_for_round`` at the key level).

    Each key's span is its first unit's ``window_start`` to its last unit's
    ``window_end`` (the span its prediction is keyed by); its row keeps
    the first unit's columns, ``label_state`` the first in sorted order (a key
    holds one class, the units' rule). A key with no prediction keeps its span
    and is counted as unpredicted, in units.
    """
    key = schema.scoring_key(task_level)
    frame = units.reset_index(drop=True)
    names = frame[key].astype("string").fillna("\x00none")
    group = pd.MultiIndex.from_frame(names).factorize()[0]
    spans = pd.DataFrame({"_g": group, "window_start": frame["window_start"], "window_end": frame["window_end"]})
    spans = spans.groupby("_g", sort=True).agg(_ws=("window_start", "min"), _we=("window_end", "max"))
    ordered = frame.assign(_g=group)
    if "label_state" in ordered.columns:
        ordered = ordered.sort_values(["_g", "label_state"], kind="stable")
    firsts = ordered.drop_duplicates("_g", keep="first").set_index("_g").sort_index()
    firsts["window_start"] = spans["_ws"].astype("datetime64[ns]")
    firsts["window_end"] = spans["_we"].astype("datetime64[ns]")
    keyed = firsts.reset_index(drop=True)
    predicted = values[_KEY].drop_duplicates().assign(_hit=True)
    hit = keyed[_KEY].merge(predicted, on=_KEY, how="left")["_hit"].notna().to_numpy(dtype=bool)
    n_units = np.bincount(group, minlength=len(keyed))
    return keyed, {"units_unpredicted": int(n_units[~hit].sum()), "matched_units_unpredicted": 0}


# --- the matched readings -----------------------------------------------------------------


def matched_reading_units(plan: ExperimentPlan) -> tuple[dict[str, pd.DataFrame], dict | None]:
    """The units each matched reading scores, the primary first, and the common-range trim's counts.

    ``matched`` (the ``case_period`` rule) scores the matched units as built;
    ``matched_common`` scores them trimmed by ``tasks.units.common_dates``,
    applied fold by fold (a set lies in one fold), so the counts are per fold.
    Scoring only: every fit reads the unmatched units, so nothing is refitted.

    Returns
    -------
    (readings, trim) : tuple
        Reading name -> units, in the spec's order (empty for a task without
        matched sets); and ``{reading: {fold: counts, ..., "all": summed}}`` for
        the trimmed reading, ``None`` without one. Each counts entry carries
        ``n_participants`` beside the dropped counts.
    """
    if plan.matched_units is None:
        return {}, None
    matched = plan.matched_units.units.reset_index(drop=True)
    readings: dict[str, pd.DataFrame] = {}
    trim = None
    for rule, reading in zip(plan.spec.matched_dates, plan.spec.matched_readings):
        if rule == "case_period":
            readings[reading] = matched
            continue
        kept, per_fold = [], {}
        for fold in sorted(int(f) for f in matched["outer_fold"].dropna().unique()):
            part, counts = task_units.common_dates(matched.loc[(matched["outer_fold"] == fold).to_numpy(dtype=bool)])
            kept.append(part)
            per_fold[str(fold)] = counts
        if per_fold:
            per_fold[schema.FOLD_ALL] = {k: int(sum(c[k] for c in per_fold.values()))
                                         for k in next(iter(per_fold.values()))}
        readings[reading] = (pd.concat(kept, ignore_index=True) if kept else matched.iloc[:0]).astype(
            task_units.UNITS_DTYPES)
        trim = {reading: per_fold}
    return readings, trim


# --- the balance report's data --------------------------------------------------------

#: The identifying columns of :func:`calendar_table`, before the calendar inputs.
CALENDAR_TABLE_KEY: tuple[str, ...] = (
    "analysis", "fold", "set_id", "role", "participant_id", "session_id", "occasion_id", "representative",
    "label_state", "target")


def calendar_table(
    plan: ExperimentPlan,
    readings: t.Mapping[str, pd.DataFrame],
    *,
    byte_budget: int | None = None,
    force_full_read: bool = False,
    covariates: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Every reading's units with the calendar inputs beside them: what the balance report describes.

    Each person's first day (``models.data.tabular.first_days``) comes from
    the coverage rows of their first recorded day the plan kept
    (``tasks.support.first_day_coverage``; one priced read of the coverage
    table of the task's participants for a plan without them); the inputs are
    ``models.data.tabular.calendar_inputs``, the definition the calendar rung
    reads. Fits nothing and computes no statistic: the description is
    ``riseup.analysis.balance``'s.

    Parameters
    ----------
    plan : ExperimentPlan
    readings : mapping
        Reading name -> the units it scores (matched units, a member once per
        set); ``unmatched`` is added from the plan.
    covariates : pandas.DataFrame, optional
        The unit key and the ``covariate__<name>`` columns the experiment's
        rungs read, from the assembled inputs: joined on the unit key (every
        matched unit is an unmatched unit, so the join is exact), never read a
        second time.

    Returns
    -------
    pandas.DataFrame
        :data:`CALENDAR_TABLE_KEY` then ``models.data.tabular.CALENDAR_COLUMNS``,
        then the covariate columns when given, one row per unit and reading.
    """
    unmatched = plan.task_units.units.reset_index(drop=True)
    occasions = plan.task_units.occasions
    ids = sorted(unmatched[_PID].astype(str).unique())
    coverage = support.first_day_coverage(plan.task_units, plan.root, participant_ids=ids, filesystem=plan.filesystem,
                                          byte_budget=byte_budget, force_full_read=force_full_read)
    first = tabular.first_days(coverage)
    parts = []
    for reading, units in {"unmatched": unmatched, **dict(readings)}.items():
        units = units.reset_index(drop=True)
        frame = pd.DataFrame({
            "analysis": pd.array([reading] * len(units), dtype="string"),
            "fold": units["outer_fold"].astype("Int64"),
            "set_id": units["set_id"].astype("Int64"),
            "role": units["role"].astype("string"),
            "participant_id": units[_PID].astype("string"),
            "session_id": units[pre_schema.SESSION_COLUMN].astype("string"),
            "occasion_id": task_units.with_occasions(units, occasions)[pre_schema.OCCASION_COLUMN].astype("string"),
            "representative": units["representative"].astype("boolean"),
            "label_state": units["label_state"].astype("string"),
            "target": units["target"].astype("string"),
        })
        blocks = [frame, tabular.calendar_inputs(units, first)]
        if covariates is not None:
            columns = [c for c in covariates.columns if c not in _KEY]
            joined = units[_KEY].merge(covariates[_KEY + columns].assign(_hit=True), on=_KEY, how="left",
                                       validate="many_to_one")
            lost = int(joined["_hit"].isna().sum())
            if lost:
                raise ValueError(f"{lost} unit(s) of the {reading} reading are not among the assembled units; "
                                 "the balance report's covariates cannot be joined")
            blocks.append(joined[columns].reset_index(drop=True))
        parts.append(pd.concat(blocks, axis=1))
    return pd.concat(parts, ignore_index=True)


# --- running ---------------------------------------------------------------------------


@dataclasses.dataclass
class ScoredSubset:
    """One more scored side of a ``single_split`` experiment: ``task_select``, before the refit.

    Its rows are each rung's chosen model's predictions of ``task_select``,
    fitted on ``task_fit`` -- leaderboard (b) on ``task_select``, which is
    optimistic by construction (the chosen setting is the best of the trials
    there) and is read against ``task_evaluate``'s.

    Attributes
    ----------
    subset : str
        ``"task_select"``.
    rows, thresholds, calendar
        As :class:`ExperimentOutcome`'s, on this subset: its thresholds those
        of the model before the refit (``train_prevalence`` on ``task_fit``; a
        ``tuned`` threshold, chosen on ``task_select`` itself, is in-sample here,
        like everything on this side).
    """

    subset: str
    rows: pd.DataFrame
    thresholds: pd.DataFrame | None
    calendar: pd.DataFrame | None = None


@dataclasses.dataclass
class ExperimentOutcome:
    """What :func:`run_experiment` produced.

    Attributes
    ----------
    record : dict
        The experiment record: ``spec`` (as run), ``units`` (the unmatched
        units' identities), ``matched_units``, ``cohort``, ``runs`` (each rung's
        rounds and their run ids), the missing-input and unpredicted counts, the
        thresholds; under ``apply``, ``scored_on``, whom each rung was scored over
        (:func:`apply_scoring`'s entries, over the people its application scored).
    rows : pandas.DataFrame
        The scored rows handed to ``analysis`` (``models.schema.SCORED_ROW_COLUMNS``).
    thresholds : pandas.DataFrame or None
        ``models.schema.THRESHOLD_COLUMNS``, for the ``train_prevalence`` and
        ``tuned`` policies; ``None`` otherwise.
    jobs : pandas.DataFrame
        The plan's jobs, with each one's state after the run (``fitted`` /
        ``skipped``; under ``apply``, ``applied`` / ``skipped``: nothing is
        fitted).
    calendar : pandas.DataFrame or None
        The data the balance report describes (:func:`calendar_table`): the
        units of every reading -- the unmatched one always, the matched ones
        when the task reads sets -- with their calendar inputs and, when a rung
        reads covariates, one ``covariate__<name>`` column per covariate read
        (``__missing`` included); ``None`` for a task with no positive class
        (multiclass: the report compares a case class with the rest). The
        experiments package hands it to ``riseup.analysis.balance.balance``.
    selection : ScoredSubset or None
        Under ``single_split``, the ``task_select`` side; ``rows``, ``thresholds`` and
        ``calendar`` above are then ``task_evaluate``'s, every row's ``fold`` 0.
        ``None`` under ``nested_cv``, whose rows are the evaluate parts only:
        each round's select part's
        predictions stay in its run, for the round's own selection scores.
    clustering : dict or None
        A clustering task's readings beside its rows,
        for ``riseup.experiments`` to hand ``analysis``:
        ``positive_clusters`` and ``reported``, each side (a scored subset's
        name, or ``None`` for ``nested_cv``'s evaluate parts) -> ``(rung,
        fold)`` -> the cluster identified on that round's selection data with
        its scoring model, or the model-reported label-free criteria;
        ``imputed``, rung -> each scoring key's "any pooled value imputed"
        flag. Individual-level, never in the record. ``None`` otherwise.
    scoring_models : dict
        With ``--keep-scoring-models`` (:attr:`ExperimentOptions.keep_scoring_models`): rung -> the rounds it keeps
        as scoring models (:func:`keeps_scoring`), sorted, each holding its model; what their scoring records claim
        (``models.kept.write_scoring_records``). In no record: the experiment's record already names each job's
        scoring round (its entry's ``run_id``; ``rounds["refit"]`` where it refits). ``{}`` without the option.
    """

    record: dict
    rows: pd.DataFrame
    thresholds: pd.DataFrame | None
    jobs: pd.DataFrame
    calendar: pd.DataFrame | None = None
    selection: ScoredSubset | None = None
    clustering: dict | None = None
    scoring_models: dict = dataclasses.field(default_factory=dict)


#: The side a clustering reading belongs to in :attr:`ExperimentOutcome.clustering`: a scored subset's name, or
#: ``None`` for the evaluate parts of ``nested_cv``.
_Side = t.Optional[str]


# --- the kept models ------------------------------------------------------------------------------


def _final_statement(inner: str | None) -> str:
    """What ``nested_cv``'s kept model is, and what its expected performance is: said in the record."""
    out = ("The kept model is nested_cv's final round: the procedure -- choosing on the selection data, "
           "then fitting the choice -- run once more on every part. It has no untouched data of its own: "
           "every participant of the task took part in choosing and fitting it. Its expected performance is the "
           "procedure's, estimated by the outer rounds' pooled evaluate predictions, each round's own choice pooled, "
           "never a score of this model: for this rung's kept model, the rung's own row in leaderboard (b), "
           "each round's own choice of setting; for the experiment's overall choice, (b)'s procedure row, each "
           "round's own choice of rung -- the chosen rung's own row was chosen on parts that are also its "
           "evaluation parts, so it is no estimate of what the choice delivers.")
    if inner == "holdout":
        out += (" Under inner holdout it was chosen on all K select parts at once, while each round chose on its "
                "single select part, so the rounds' pooled estimate measures a choice made on fewer people than this "
                "model's.")
    return out


def _single_split_statement(refit: bool) -> str:
    """What ``single_split``'s kept model is, and where its expected performance comes from: in ``kept.json``."""
    fitted = ("the chosen setting refitted on task_fit and task_select" if refit else
              "the chosen select round's model, fitted on task_fit and chosen on task_select (refit false)")
    return (f"The kept model is single_split's deployable model: {fitted}. task_evaluate is untouched by its fit and "
            "its choice: its scores there are its expected performance.")


def _decision_threshold(spec: ExperimentSpec, round_threshold, *, fit_units: pd.DataFrame,
                        tune_rows: pd.DataFrame | None) -> dict[str, t.Any] | None:
    """The threshold a kept model decides by: the policy, and its value as the kept round's own.

    ``fixed``: the spec's value. ``train_prevalence``: the positive share among
    the units the kept model was fitted on, at the task's level (``fit_units``). ``tuned``: the
    cut-off chosen on ``tune_rows``, the kept model's selection data (under
    ``nested_cv``'s inner cv, the inner scheme's pooled out-of-fold
    predictions over every part). ``None`` without a policy.
    """
    policy = spec.metrics.get("threshold_policy")
    if not policy:
        return None
    name = policy["policy"]
    if name == "fixed":
        return {"policy": "fixed", "value": float(policy["value"])}
    if round_threshold is None:
        raise ValueError(f"the {name!r} threshold policy needs a round_threshold function (riseup.experiments lends one)")
    if name == "train_prevalence":
        return {"policy": name, "value": float(round_threshold(fit_units, None))}
    if tune_rows is None:
        raise ValueError("a tuned threshold is chosen on the kept model's selection data, and it has none")
    return {"policy": name, "objective": policy.get("objective"), "value": float(round_threshold(fit_units, tune_rows))}


def _pooled_rows(outcome, rung: Rung, rung_units: pd.DataFrame, spec: ExperimentSpec) -> pd.DataFrame | None:
    """A final round's pooled selection predictions as unmatched scored rows: what a tuned threshold is chosen on."""
    if (spec.metrics.get("threshold_policy") or {}).get("policy") != "tuned":
        return None
    rows, _ = scored_rows_for_round(
        outcome.select_predictions, rung=rung.name, output_kind=_output_kind(outcome.manifest),
        outputs=outcome.manifest.get("outputs"), unmatched_units=rung_units, matched_units=None, level=rung.level,
        block_aggregation=spec.block_aggregation, target_kind=spec.task.target_kind)
    return rows


def _kept_record(plan: ExperimentPlan, rung: Rung, *, round_id: str, manifest: t.Mapping[str, t.Any],
                 outer: t.Any, threshold: dict | None, columns: t.Sequence[str] | None,
                 fitted_ids: t.Iterable[str] = (), cluster: t.Mapping[str, t.Any] | None = None) -> dict[str, t.Any]:
    """A kept round's record of purpose, ``kept.json`` (``models.kept.KEPT_FIELDS``, plus an optional ``validated``).

    ``task``: the task spec (``TaskSpec.to_dict``, the preset's name, its states
    and kind). ``inputs``: a table model's sources, the configuration of each
    feature store it reads (every one of ``features.CONFIG_KEYS`` it holds)
    and its columns in the order it was fitted on; a network's channels, epoch
    length and input level. ``learner`` and ``setting``: the model, its
    directories, the resolved setting. ``decision_rule``: the threshold
    (:func:`_decision_threshold`), the unit aggregation and the task's level.
    ``normalisation``: a network's fitted input statistics. ``provenance``:
    the cohort, the split, the canonical build, the code and package versions
    that wrote the weights (``model/written.json``, else the round's
    manifest), the round, the root it
    was kept on, the protocol, the replicate's seed, what its
    expected performance is and its **domain** (``data/domain.read_domain``
    over ``fitted_ids``, the people its round was fitted on: the cohort, the
    deployment regime, the device models), which ``apply`` compares with the
    target's. ``validated`` (``kept.OPTIONAL_KEPT_FIELDS``) is written
    ``false`` for a clustering kept with no labelling, which nothing validates.
    Nothing hashes ``kept.json``.
    """
    from riseup.models import kept as kept_mod
    from riseup.models.io import artifacts
    from riseup.preprocessing.io import features

    spec, task = plan.spec, plan.spec.task
    names = runs.split_round_id(round_id)
    model_spec = (manifest.get("spec") or {}).get("model") or {}
    if rung.input_kind == "table":
        stores = {}
        for text in rung.sources:
            source = tabular.parse_source(text)
            if source.kind in ("features", "window_qc"):
                config = plan.store_configs[source.name]
                stores[source.name] = {"name": source.name,
                                       **{k: config[k] for k in features.CONFIG_KEYS if k in config}}
        inputs: dict[str, t.Any] = {"kind": "table", "sources": list(rung.sources), "columns": list(columns or []),
                                    "stores": stores}
        sets = sorted({tabular.parse_source(text).name for text in rung.sources
                       if tabular.parse_source(text).kind == "covariates"})
        if sets:
            inputs["covariate_sets"] = {name: spec.covariate_sets[name].record() for name in sets}
        night = sorted({tabular.parse_source(text).name for text in rung.sources
                        if tabular.parse_source(text).kind == "nights"})
        if night:
            # Exactly what tabular.assemble takes, so apply rebuilds the set as it is (only when read).
            inputs["night_sets"] = {name: spec.night_sets[name].record() for name in night}
        embedded = sorted({tabular.parse_source(text).name for text in rung.sources
                           if tabular.parse_source(text).kind == "embeddings"
                           and tabular.parse_source(text).name in spec.embedding_sets})
        if embedded:
            # A record only: what the model read, and the run each set resolved to (apply refuses embeddings).
            inputs["embedding_sets"] = {name: spec.embedding_sets[name].record() for name in embedded}
            # The kept job's own runs: a set fitted on people names the run its statistics were fitted for.
            inputs["embedding_runs"] = {name: plan.embedding_runs_for(outer)[name] for name in embedded}
    else:
        inputs = {"kind": "array", "channels": list(rung.channels), "epoch_length_s": int(task.unit.epoch_length_s),
                  "level": rung.level,
                  "sequence_max_gap_days": spec.sequence_max_gap_days if rung.level == "sequence" else None}
    chosen = manifest.get("chosen") or {}
    fmt = manifest.get("model_format") or artifacts.has_model(kept_mod.model_dir(plan.root, round_id),
                                                              filesystem=plan.filesystem)
    # The code and packages that wrote the weights (model/written.json), else the round's: not the keeping's.
    written = artifacts.read_written(kept_mod.model_dir(plan.root, round_id), filesystem=plan.filesystem) or manifest
    evaluation = (_final_statement(spec.inner) if spec.protocol == "nested_cv"
                  else _single_split_statement(bool(spec.refit)))
    record = {
        "kept_id": kept_mod.kept_id(round_id),
        "task": {**task.to_dict(), "task": task.task, "states": list(task.states), "kind": task.kind},
        "inputs": inputs,
        "learner": {"model": rung.model, "directory": names["learner"], "input_kind": rung.input_kind,
                    "input_level": (manifest.get("spec") or {}).get("level"), "weighting": spec.weighting},
        "setting": {"directory": names["setting"], "params": {k: v for k, v in model_spec.items() if k != "key"}},
        "chosen_iteration": manifest.get("chosen_iteration"),
        "decision_rule": (_cluster_rule(rung, manifest, task, cluster) if rung.level == "key" else
                          {"threshold": threshold, "aggregation": spec.unit_aggregation, "level": task.level,
                           "positive_class": task.positive_class,
                           "block_aggregation": spec.block_aggregation if rung.level == "sequence" else None}),
        "normalisation": chosen.get("normalisation") if rung.input_kind == "array" else None,
        "provenance": {"cohort": plan.cohort, "split": {"name": task.split, "split_id": plan.split_id},
                       "canonical_build_id": plan.build_id, **plan.unfinished_build(),
                       "code_version": written.get("code_version"),
                       "packages": written.get("packages"), "round": round_id,
                       "role": manifest.get("role"), "root": str(plan.root), "protocol": spec.protocol,
                       "inner": spec.inner, "seed": int(rung.seed), "evaluation": evaluation,
                       # Priced at planning (plan_experiment's "daily"), so read here unchecked.
                       "domain": domain_mod.read_domain(plan.root, fitted_ids,
                                                        reads_wearables=domain_mod.reads_wearables(inputs),
                                                        filesystem=plan.filesystem)},
        "format": fmt,
    }
    if rung.level == "key" and not task.labelled:
        # A clustering with no labelling: nothing validates its clusters, as kept.json says only as false.
        record["validated"] = False
    return _plain(record)


def _cluster_rule(rung: Rung, manifest: t.Mapping[str, t.Any], task: task_spec.TaskSpec,
                  cluster: t.Mapping[str, t.Any] | None) -> dict[str, t.Any]:
    """A kept clustering model's decision rule (``kept.CLUSTER_RULE``): its level, its
    pooling, its number of clusters, and the cluster with the largest share of the positive class identified on the
    kept round's selection data (``cluster``: ``{"positive_cluster", "positive_cluster_from"}``), or null where the
    round has none (``nested_cv``'s final round, ``descriptive``)."""
    from riseup.models import kept as kept_mod

    params = ((manifest.get("spec") or {}).get("model") or {})
    cluster = dict(cluster or {})
    return {"rule": kept_mod.CLUSTER_RULE, "level": task.level, "pool": rung.pool,
            "n_clusters": int(params["n_clusters"]), "positive_cluster": cluster.get("positive_cluster"),
            "positive_cluster_from": cluster.get("positive_cluster_from")}


def _rung_inputs(rung: Rung) -> dict[str, t.Any]:
    """A rung's inputs in a kept record's shape, as far as ``domain.reads_wearables`` reads them."""
    return {"kind": rung.input_kind, "sources": list(rung.sources)}


def _keep_round(plan: ExperimentPlan, rung: Rung, outcome, *, outer: t.Any, threshold: dict | None,
                columns: t.Sequence[str] | None, fitted_ids: t.Iterable[str],
                cluster: t.Mapping[str, t.Any] | None = None) -> dict[str, t.Any] | None:
    """Write a job's kept round's ``kept.json`` (``kept.write_kept``) and return the record's entry for its rung;
    ``None``, warned, for a round holding no model (one a rescore reached, which fits nothing)."""
    from riseup.models import kept as kept_mod

    round_id = outcome.kept
    if not kept_mod.holds_model(plan.root, round_id, filesystem=plan.filesystem):
        # A rescore fits nothing: a deployable round fitted before models were kept stays without one.
        warnings.warn(f"rung {rung.name!r}: its deployable round {round_id} holds no model, and a rescore fits "
                      "nothing: no kept model is recorded for it; run without --rescore to keep it", UserWarning,
                      stacklevel=2)
        return None
    manifest = runs.read_manifest(runs.run_dir(plan.root, round_id), filesystem=plan.filesystem) or {}
    record = _kept_record(plan, rung, round_id=round_id, manifest=manifest, outer=outer, threshold=threshold,
                          columns=columns,
                          fitted_ids=fitted_ids, cluster=cluster)
    held = kept_mod.write_kept(plan.root, round_id, record, filesystem=plan.filesystem)
    # This experiment's own rule: kept.record_experiment adds it to the round's record when the round was kept first
    # under another one. A clustering model's is its nearest-cluster rule.
    rule = (record["decision_rule"] if rung.level == "key" else
            _plain({"threshold": threshold, "aggregation": plan.spec.unit_aggregation,
                    "level": plan.spec.task.level, "positive_class": plan.spec.task.positive_class,
                    "block_aggregation": plan.spec.block_aggregation if rung.level == "sequence" else None}))
    return {"round": round_id, "kept_id": held["kept_id"], "rung": rung.name, "seed": int(rung.seed),
            "format": held["format"], "role": manifest.get("role"), "decision_rule": rule}


def _check_round_people(units: pd.DataFrame, *, fitted: np.ndarray, scored: np.ndarray, rung: str,
                        labels: t.Mapping[str, t.Sequence]) -> None:
    """Refuse an outer round that would fit (or choose) on a person it scores, before it is fitted.

    ``fitted`` marks the units the round's models learn from -- its fit parts
    and its select part, which a refit fits on and a choice reads the targets
    of -- and ``scored`` the units its evaluate part scores, both over the units
    table. A person is a participant: the split assigns people, not units, to
    parts, so the two sides share no participant, and the frozen split's gate
    holds that today. This is the direct check of it:
    the
    permutation control catches a person on both sides only statistically,
    this with certainty. The select side under ``single_split``, scored by the
    model fitted on ``task_fit`` alone, is held by the fit verb's own check
    that a select part shares no person with the parts it is fitted on
    (``fit._inner_rounds``). It reads nothing but the participant ids, so it
    moves no id and no result.

    Raises
    ------
    ValueError
        Some participant is both fitted and scored in the round (the count is
        given; no id).
    """
    ids = units[_PID].astype(str).to_numpy()
    both = set(ids[fitted]) & set(ids[scored])
    if both:
        parts = ", ".join(f"{side} {list(labels[side])}" for side in ("fit", "select", "evaluate") if labels[side])
        raise ValueError(
            f"rung {rung!r}, the round with {parts}: {len(both)} participant(s) would be both fitted and scored, "
            "which a split of people into parts never allows; check the units' outer_fold and task_set columns "
            "(every unit of a person in one part)")


def _fit_final_job(plan: ExperimentPlan, rung: Rung, job, *, base_spec, rung_units: pd.DataFrame, inputs,
                   outer_outcomes, keep, device, byte_budget, force_full_read, overwrite, rescore, command,
                   selection_scorer, memory_limit_bytes, context_factory, round_threshold, deadline):
    """``nested_cv``'s final round of one rung, once every outer round is fitted.

    Under ``inner: "cv"``, the inner scheme over every part, then the chosen
    setting fitted on all of ``pretrain_held_out`` (``fit.fit(..., final=True)``); under
    ``inner: "holdout"`` with a ``bayes`` search, one more search whose every
    trial is the outer rounds' *K* select rounds; otherwise the setting with
    the best mean over the outer rounds' trials (``fit.fit_final``).

    Raises
    ------
    fit.FinalFailed
        No setting scored successfully in every outer round.
    """
    spec = plan.spec
    k_parts = plan.task_units.n_folds
    observed = list(task_units.OBSERVATION_COLUMNS)
    labels = {"fit": list(range(k_parts)), "select": [], "evaluate": []}
    common = dict(device=device, sequence_max_gap_days=spec.sequence_max_gap_days if rung.level == "sequence" else None,
                  filesystem=plan.filesystem, byte_budget=byte_budget, force_full_read=force_full_read,
                  overwrite=overwrite, rescore=rescore, command=command, memory_limit_bytes=memory_limit_bytes,
                  context=context_factory)
    if _final_trial_role(spec, rung) is not None:
        outer = [i for i, r in enumerate(plan.rounds) if r.outer != FINAL_ROUND]
        inner = job["inner"] if spec.inner == "cv" else [
            {"fit": list(plan.rounds[i].fit_parts), "tune": plan.rounds[i].select_part} for i in outer]
        none = np.zeros(len(rung_units), dtype=bool)
        return fit_verb.fit(
            plan.root, spec=base_spec, outer=FINAL_ROUND, parts=labels, inputs=inputs, units_fit=rung_units,
            units_tune=None, units_predict=rung_units.loc[none, observed], class_names=spec.task.class_names,
            positive_class=spec.task.positive_class, search=rung.search, inner=inner, refit=True,
            target=spec.selection, selection_scorer=selection_scorer, tracked=tuple(spec.metrics["report"]),
            threshold_policy=spec.metrics.get("threshold_policy"), round_threshold=round_threshold,
            deadline=deadline, keep=keep, final=True, trial_spec=plan.run_specs[(rung.name, outer[0])],
            trial_role="select" if spec.inner == "holdout" else None, own_target=rung.selection,
            target_kind=spec.task.target_kind, given=tuple(rung.params), unit_aggregation=spec.unit_aggregation,
            **common)
    greater = True
    # A clustering rung's own label-free criterion chose its setting in every outer round: the final round's
    # best mean over them reads its direction.
    target = rung.selection or spec.selection
    if selection_scorer is not None and target is not None:
        greater = selection_scorer([target["metric"]])[1][target["metric"]] == "max"
    return fit_verb.fit_final(
        plan.root, spec=base_spec, outcomes=outer_outcomes, inputs=inputs, units=rung_units,
        parts=list(range(k_parts)), class_names=spec.task.class_names, positive_class=spec.task.positive_class,
        greater_is_better=greater, searched=rung.search is not None, keep=keep, given=tuple(rung.params), **common)


def embed_command(plan: ExperimentPlan, names: t.Sequence[str]) -> str:
    """:data:`EMBED_COMMAND` for ``names``, the embedding sets of ``plan`` to compute: the experiment spec's file as
    it was read (a placeholder for one given as a mapping)."""
    return EMBED_COMMAND.format(root=plan.root, spec=plan.spec.path or "<the experiment spec>",
                                sets=",".join(names))


def _refuse_pending_embeddings(plan: ExperimentPlan) -> None:
    """Refuse to fit while an embedding set's run is not complete, naming the command that computes it; then hold
    each complete one to :func:`_check_embeddings` (its manifest and a listing, read now, not at planning)."""
    if not plan.embeddings:
        return
    run_states = {name: [runs.run_state(runs.run_dir(plan.root, run["run_id"]), filesystem=plan.filesystem)
                         for run in entry["runs"]] for name, entry in plan.embeddings.items()}
    states = {name: min(found, key=_STATE_RANK.__getitem__) for name, found in run_states.items()}
    pending = [name for name, state in states.items() if state != "complete"]
    if pending:
        said = ", ".join(f"{name} ({states[name]})" for name in pending)
        _fail(f"embedding set(s) {said} are not computed yet: a frozen model must first read the task's windows. Run "
              f"{embed_command(plan, pending)} (with the same --set overrides, if any), then this command again")
    unit, grid_hash = plan.spec.task.unit, _grid_hash(plan)
    for name, entry in plan.embeddings.items():
        for run in entry["runs"]:
            _check_embeddings(plan.root, tabular.parse_source(f"embeddings:{name}"), unit, run_id=run["run_id"],
                              grid_hash=grid_hash, n_windows=entry["n_windows"], fitted_on=run["fitted_on"],
                              filesystem=plan.filesystem)


def _may_fit(plan: ExperimentPlan, rung: str, *, overwrite: bool) -> bool:
    """Whether a run of ``plan`` may fit something of ``rung``: every round again with ``overwrite``, else any job not
    complete (``UNRESOLVED`` among them: a searched job's rounds and a final round are drawn as the run goes)."""
    if overwrite:
        return True
    return any(state != "complete" for state in plan.jobs.loc[plan.jobs["rung"] == rung, "state"])


def network_rungs(plan: ExperimentPlan, *, overwrite: bool = False, rescore: bool = False) -> list[str]:
    """The rungs a run of ``plan`` may train or apply a network for: the ones the device is checked for
    (:func:`check_device`). The arrays' memory is priced for every array rung, whatever its rounds' state
    (``experiments.pipeline.network_memory``).

    An array rung (``Rung.input_kind`` ``"array"``) with a round to fit (every round with ``overwrite``, else one not
    complete), or, under ``apply``, a rung whose kept model is a network (``models.apply.reads_arrays``) with its
    application to write. A table model, a clustering model and a novelty experiment's detectors run on no device; a
    rescore fits and applies nothing. In the spec's order, a rung run under several seeds once per seed.
    """
    if rescore or plan.spec.novelty is not None:
        return []
    if plan.spec.protocol == "apply":
        from riseup.models import apply as apply_mod

        return [str(name) for name, planned in plan.applications.items()
                if apply_mod.reads_arrays(planned.kept.record) and (overwrite or planned.state != "complete")]
    return [r.name for r in plan.spec.rungs if r.input_kind == "array" and _may_fit(plan, r.name, overwrite=overwrite)]


def check_device(plan: ExperimentPlan, device: str, *, overwrite: bool = False, rescore: bool = False) -> None:
    """Refuse a ``device`` this computer does not have, before anything is fitted, where a network would run on it.

    The device is resolved as a network's fit resolves it (``train.device.resolve_device``, the one rule: ``"cuda"``
    needs CUDA, ``"mps"`` needs Apple's MPS, ``"auto"`` takes what there is), but at planning, so the refusal that a
    network's turn would meet comes before the first round is fitted, never after the models before it are fitted and
    saved, and ``--dry-run`` meets it too. Only where :func:`network_rungs` names a rung: every other model runs on
    no device, so an experiment of table models, clustering models or novelty detectors alone takes any device and is
    never refused for one (it decides nothing there).

    Raises
    ------
    RuntimeError
        ``device`` names a GPU this computer does not have, or a device torch does not know, naming the rungs that
        would run on it.
    """
    networks = network_rungs(plan, overwrite=overwrite, rescore=rescore)
    if not networks:
        return
    from riseup.models.train import device as devices

    try:
        devices.resolve_device(device)
    except RuntimeError as error:
        raise RuntimeError(f"{error}: rung(s) {networks} would train or apply a network on it. Run with device "
                           "'auto' (the GPU this computer has, else the CPU), 'cpu', or on a computer that has it"
                           ) from error


def fit_units(plan: ExperimentPlan) -> pd.DataFrame:
    """The units every fit of ``plan`` reads its rows from: the plan's units, in order, each with its occasion where the
    label file groups sessions into occasions. :func:`run_experiment` fits on them, and
    :func:`check_calibration_folds` checks the same rows."""
    units = plan.task_units.units.reset_index(drop=True)
    if plan.task_units.occasions is not None:
        # The label file groups its sessions into occasions: every unit carries its
        # occasion from here on, into the fit and tuning units and the scored rows; never
        # into the units table, its hash, or what a fit predicts.
        units = task_units.with_occasions(units, plan.task_units.occasions)
    return units


def _control_units(units: pd.DataFrame, rung: Rung, spec: ExperimentSpec, *, within: str) -> pd.DataFrame:
    """A permutation control's units: :func:`permute_targets` drawn with the rung's seed, within the part column its
    plan decided (``RunSpec.permute_within``). The one draw, fitted on by :func:`run_experiment` and checked by
    :func:`check_calibration_folds`."""
    # The rung's seed draws the permutation and is its model's random_state (the fit's seed): one draw varies
    # both together, which does not bias the null (module docstring, The permutation control).
    # Whole people move, a varying person's targets key by key: told the kind and the level.
    return permute_targets(units, seed=rung.seed, within=within, target_kind=spec.task.target_kind,
                           level=spec.task.level)


#: The settings a search may draw that decide a generic rung's own folds: its estimator's ``cv``, alone or with all its
#: arguments. A rung whose search draws one is checked at its fit only (:func:`check_calibration_folds`), since which
#: values its trials meet is decided as the search runs. Which estimator it is, no search draws
#: (:data:`GENERIC_MODELS`).
_FOLD_SETTINGS: tuple[str, ...] = ("estimator_params", "estimator_params.cv")


def _calibration_folds_of(plan: ExperimentPlan, rung: Rung) -> int | None:
    """How many folds grouped by person ``rung``'s every fit is given (``TableModel.calibration_folds``), where the plan
    can tell; ``None`` for a rung whose estimator has none, or whose fits :func:`check_calibration_folds` leaves to
    the fit: one reading a source of ``data.tabular.REQUIRED_KINDS`` (a unit it has no row for is left out of the
    fit, and the plan reads no such row), or one whose search draws a setting of :data:`_FOLD_SETTINGS`."""
    entry = registry.MODELS.get(rung.model)
    if (rung.input_kind != "table" or entry.spec is None or entry.spec.level == "key" or not entry.spec.needs_labels
            or not registry.MODELS.availability(rung.model)[0]):
        return None
    if any(tabular.parse_source(text).kind in tabular.REQUIRED_KINDS for text in rung.sources):
        return None
    if rung.search is not None and any(name in _FOLD_SETTINGS for alternative in rung.search["space"]
                                       for name in alternative):
        return None
    base = plan.run_specs[(rung.name, 0)]
    # The model each of the rung's fits builds when nothing is drawn (fit.fit, fit.fit_final).
    params = fit_verb.open_count_defaults(rung.model, {k: v for k, v in base.model.items() if k != "key"},
                                          tuple(rung.params))
    return registry.MODELS.build(rung.model, **params).calibration_folds()


#: Which units a fit reads, as :func:`_table_fits` names them: ``("parts", numbers)``, the units of those outer
#: parts; ``("sets", names)``, those of those task sets; ``("all", ())``, every unit. Sorted, so a set is named once.
_FitRows = tuple[str, tuple[t.Any, ...]]


def _table_fits(plan: ExperimentPlan, rung: Rung, job: t.Mapping[str, t.Any]) -> list[tuple[str, _FitRows]]:
    """Every fit a table rung's job may make, as (where, which units it reads, :data:`_FitRows`): its trials' fits,
    and its refit's or final fit's, as :func:`run_experiment`, ``fit.fit`` and ``fit.fit_final`` choose their rows.

    ``single_split``: ``task_fit``, and ``task_fit`` with ``task_select`` where the rung is refitted. ``nested_cv``:
    an outer round's fit parts (each inner round's under ``inner: "cv"``) and its refit's (the fit parts, with the
    select part under ``inner: "holdout"``); the final round's fit of every unit, after the rounds it fits before it
    (:func:`_final_trial_role`: its inner rounds over every part, or a Bayesian search's trials on the outer rounds'
    fit parts). A fit reads the same rows whichever trial it is. A refit or final fit is listed even where the run
    will skip it, because its job chose no model: which job will is known only once its trials are scored."""
    rnd = plan.rounds[int(job["round"])]

    def parts(numbers: t.Iterable[t.Any]) -> _FitRows:
        return ("parts", tuple(sorted(numbers, key=str)))

    def named(rows: _FitRows) -> str:
        return f"part{'s' if len(rows[1]) > 1 else ''} {', '.join(str(n) for n in rows[1])}"

    if rnd.describe:
        return []
    if rnd.subsets is not None:
        fit, select = rnd.subsets["fit"], rnd.subsets["select"]
        out = [(f"{fit}, where its trials are fitted", ("sets", (fit,)))]
        if bool(job["refit"]):
            out.append((f"{fit} with {select}, where it is refitted", ("sets", tuple(sorted((fit, select))))))
        return out
    if rnd.outer == FINAL_ROUND:
        out = []
        if _final_trial_role(plan.spec, rung) is not None:
            inner = (job["inner"] if plan.spec.inner == "cv"
                     else [{"fit": list(r.fit_parts)} for r in plan.rounds if r.outer != FINAL_ROUND])
            out += [(f"{named(rows)}, where the final round's trials are fitted", rows)
                    for rows in (parts(r["fit"]) for r in inner)]
        return out + [("every part, where the final round is fitted", ("all", ()))]
    fitted = parts(rnd.fit_parts)
    if job["inner"]:
        trials = [(f"{named(rows)}, where outer round {rnd.outer}'s inner rounds are fitted", rows)
                  for rows in (parts(r["fit"]) for r in job["inner"])]
        refit = fitted
    else:
        trials = [(f"{named(fitted)}, where outer round {rnd.outer}'s trials are fitted", fitted)]
        refit = parts([*rnd.fit_parts, rnd.select_part])
    return [*trials, (f"{named(refit)}, where outer round {rnd.outer} refits it", refit)]


def _fit_rows(units: pd.DataFrame, rows: _FitRows) -> np.ndarray:
    """Which of ``units`` a fit reads (:data:`_FitRows`), as a mask: built when its check runs, one at a time."""
    kind, names = rows
    if kind == "all":
        return np.ones(len(units), dtype=bool)
    if kind == "parts":
        return np.isin(units["outer_fold"].to_numpy(), list(names))
    task_set = units[task_units.TASK_SET_COLUMN].to_numpy(dtype=object)
    return np.logical_or.reduce([task_set == name for name in names])


def check_calibration_folds(plan: ExperimentPlan, *, overwrite: bool = False, rescore: bool = False,
                            progress: bool = True) -> None:
    """Refuse a rung whose own folds cannot divide the people of a fit it may make, before anything is fitted.

    An estimator of ``tabular.models.FOLDS_THAT_FIT`` (``CalibratedClassifierCV``) fits part of itself on folds grouped
    by person, which ``tabular.models.grouped_calibration_folds`` makes from each fit's rows, refusing rows they cannot
    divide: fewer people than folds, or a fold whose training or held-out part holds nobody of a class. Met at the
    fit, that refusal comes after the rungs listed before it are trained and saved, and under ``nested_cv`` after
    the rung's own earlier rounds. Here the same function is run, before the first round, over the rows of every fit
    the rung's jobs may make (:func:`_table_fits`), as each fit would read them: :func:`fit_units`, a permutation
    control's draw of them (:func:`_control_units`), their class indices (``fit.fit_targets``) and each row's
    person. The folds depend only on how many rows of each class each person has, so a fit refused here would be
    refused at the fit, for the reason given, named with the rung and the fit. Each set of rows is checked once per
    fold count and draw, and found only when its check runs (:func:`_fit_rows`), so one set's rows and one control's
    draw are held at a time.

    A refit or final fit is checked even where the run would skip it because its job chose no model, which is known
    only once the job's trials are scored; its people are not its trials', so it may be refused where they are not
    (with ``cv`` 2, people holding (1, 1) and (4, 1) rows of two classes divide, and with a third holding (0, 2) they
    do not). Where the plan cannot tell, the fit still refuses
    (:func:`_calibration_folds_of`): a rung reading an embedding set, whose units without a row are left out of its
    fits, and a rung whose search draws the estimator or its ``cv``. A rescore fits nothing, and a job complete on
    the root is fitted again only with ``overwrite``, so neither is checked. :func:`run_experiment` does not call
    it: ``experiments.pipeline.check_before_fitting`` does, for ``experiments.run`` and
    ``python -m riseup.run.experiment``, ``--dry-run`` included.

    Raises
    ------
    ExperimentError
        A fit whose people the rung's folds cannot divide, naming the rung, the fit and the reason.
    """
    from riseup.models.tabular import models as table_models

    spec = plan.spec
    if (rescore or spec.novelty is not None or spec.protocol not in ("single_split", "nested_cv")
            or not spec.task.class_names or not presets.get(spec.task.task).fit_reads_labels):
        return
    # (rung, where, fold count, draw), keyed by what defines each check: the draw, the fold count and the rows
    # (_FitRows), in the spec's order. A control's draw changes only the targets, so its rows are the units' own.
    checks: dict[tuple, tuple[Rung, str, int, tuple | None]] = {}
    for rung in spec.rungs:
        n_splits = _calibration_folds_of(plan, rung)
        if n_splits is None:
            continue
        draw = None if rung.permute_targets is None else (rung.seed, plan.run_specs[(rung.name, 0)].permute_within)
        for _, job in plan.jobs.loc[plan.jobs["rung"] == rung.name].iterrows():
            if job["state"] == "complete" and not overwrite:
                continue
            for where, rows in _table_fits(plan, rung, job):
                checks.setdefault((draw, n_splits, rows), (rung, where, n_splits, draw))
    if not checks:
        return
    units = fit_units(plan)
    target = fit_verb.target_column(spec.task.class_names)
    frame, held = units, None  # one control's draw at a time, as run_experiment holds it
    for (_, _, rows), (rung, where, n_splits, draw) in tqdm(list(checks.items()), desc="checking calibration folds",
                                                             disable=not progress, leave=False):
        if draw != held:
            frame = None  # the draw held before is let go before the next is drawn
            frame = units if draw is None else _control_units(units, rung, spec, within=draw[1])
            held = draw
        fitted = frame.loc[_fit_rows(units, rows), [target, _PID]]
        y = fit_verb.fit_targets(fitted, spec.task.class_names, spec.task.positive_class)
        try:
            table_models.grouped_calibration_folds(y, fitted[_PID].astype(str).to_numpy(), n_splits)
        except ValueError as error:
            _fail(f"rung {rung.name!r} cannot be fitted on {where}: {error}")


def array_round_units(plan: ExperimentPlan, rung: str) -> pd.DataFrame:
    """The units ``rung``'s largest round assembles as arrays, their observation columns: those of every part its
    rounds read.

    An array round assembles its fit, select and evaluate parts' units at once (``fit``'s array job: under
    ``single_split`` its three task sets, under ``nested_cv`` every part), and a final round every unit
    (``fit._fit_final_array``), so the largest of its rounds holds the union of what they read. What
    ``experiments.pipeline.network_memory`` prices at planning, against the limit the rounds will meet.
    """
    units = plan.task_units.units
    keep = np.zeros(len(units), dtype=bool)
    for index in plan.jobs.loc[plan.jobs["rung"] == rung, "round"]:
        rnd = plan.rounds[int(index)]
        if rnd.outer == FINAL_ROUND:
            keep[:] = True
            break
        if rnd.subsets is not None:
            keep |= units[task_units.TASK_SET_COLUMN].isin(list(rnd.subsets.values())).to_numpy(dtype=bool)
        else:
            parts = [*rnd.fit_parts, rnd.evaluate_part] + ([] if rnd.select_part is None else [rnd.select_part])
            keep |= units["outer_fold"].isin(parts).to_numpy(dtype=bool)
    return units.loc[keep, list(task_units.OBSERVATION_COLUMNS)].reset_index(drop=True)


def _grid_hash(plan: ExperimentPlan) -> str:
    """The hash of the task's windows, as an embedding run records it (``foundation.cache.unit_grid_hash``)."""
    from riseup.models.foundation import cache as foundation_cache

    return foundation_cache.unit_grid_hash(foundation_cache.unit_grid(plan.task_units.units))


def rungs_without_a_model(failed_rounds: t.Mapping[str, t.Iterable[t.Any]],
                          seeds_of: t.Mapping[str, t.Sequence[str]]) -> dict[str, list[int]]:
    """Every rung left without a model because a job of its rung chose none, with the outer rounds: the one rule.

    A replicated rung goes whole: when any seed of a base rung has no model in an outer round (``fit.NotChosen``),
    every seed of it counts as having none there, whichever seed it was -- as an unreplicated rung that failed
    there. Such a rung keeps no model (its final round is not fitted, ``fit.FINAL_NOT_CHOSEN``; under
    ``single_split`` its deployable model is not kept, :func:`run_experiment`), and leaderboard (b) leaves it out
    in every part (``experiments.pipeline.without_a_model``).

    Parameters
    ----------
    failed_rounds : mapping
        Each rung name (``<base>`` or ``<base>@seed<k>``) -> the outer rounds whose job chose no model.
    seeds_of : mapping
        Each base rung -> the names its rows carry, every seed.

    Returns
    -------
    dict
        Each rung name left without a model -> its base's rounds without one, in order.
    """
    out: dict[str, list[int]] = {}
    for seeds in seeds_of.values():
        rounds = sorted({int(k) for name in seeds for k in failed_rounds.get(name, ())})
        if rounds:
            out.update({str(name): list(rounds) for name in seeds})
    return out


def run_experiment(
    plan: ExperimentPlan,
    *,
    device: str = "auto",
    overwrite: bool = False,
    command: str | None = None,
    byte_budget: int | None = None,
    force_full_read: bool = False,
    progress: bool = True,
    reduce_rows: t.Callable[[pd.DataFrame], pd.DataFrame] | None = None,
    selection_scorer: t.Callable[[t.Sequence[str]], tuple[t.Callable[..., dict], dict]] | None = None,
    round_threshold: t.Callable[..., float] | None = None,
    rescore: bool = False,
    context_factory: t.Any = None,
    options: ExperimentOptions | None = None,
    cluster_mapper: t.Callable[[pd.DataFrame], int | None] | None = None,
    novelty_scorings: t.Mapping[str, t.Any] | None = None,
    workers: int | None = None,
) -> ExperimentOutcome:
    """Fit every round of every job not yet complete and build the scored rows and the record.

    Writes each job's rounds into the run tree under ``runs/`` (``models.fit``);
    nothing else. The scoring and the record's writing are ``riseup.experiments``'s, because
    ``models`` imports nothing from ``analysis``
    (``tests/models/test_import_purity.py``); the three callables below are how
    that package lends ``analysis``'s functions to this loop
    (``experiments.pipeline.run_rounds``).

    Parameters
    ----------
    plan : ExperimentPlan
    device : str
        For array rungs.
    overwrite : bool
        Refit complete rounds instead of skipping them.
    command : str, optional
        Recorded in each fit run's manifest.
    byte_budget, force_full_read
        As for every priced read (the table inputs, the arrays).
    progress : bool
        Show a tqdm bar over the (rung, round) jobs.
    reduce_rows : callable, optional
        Applied to each round's scored rows as soon as they are built -- one row
        per scoring key (per set) through ``riseup.analysis.aggregate``, so the long
        unit-level table is never held for a whole experiment. ``None`` keeps
        the rows unit-level.
    selection_scorer : callable, optional
        ``selection_scorer(names) -> (fn, directions)``: every round's scores
        on its selection data (``metrics.json``), a search's ranking, an
        array model's early stopping and per-epoch tracked metrics
        (``models/fit.py``).
    round_threshold : callable, optional
        ``(fit_units, tune_rows) -> threshold`` under a ``train_prevalence`` or
        ``tuned`` policy: ``fit_units`` the round's fit units, ``tune_rows`` the
        tuning fold's unmatched scored rows of the rung (``None`` without a
        tuning fold). Its values form the thresholds table.
    rescore : bool
        Fit nothing: a round that is not complete raises ``fit.FitRequired``.
    context_factory : ContextFactory, optional
        Makes each fitted round's trial context (``train/context.py``), handed
        to every fit (``fit.fit(..., context=...)``); ``None``: the null
        context, nothing reported.
    options : ExperimentOptions, optional
        The run's options: ``search_hours`` sets every search's deadline
        (:func:`search_deadline`); ``memory_limit_gib`` is the array rungs'
        memory ceiling (``data/arrays.price_memory``; ``None``:
        ``data.memory.MEMORY_LIMIT_BYTES``), a property of the machine
        recorded as ``record["memory_limit_bytes"]``, outside every identity
        and hashed into no run id; ``weights_budget_gib`` was checked at
        planning; ``wandb`` is read by the context factory;
        ``keep_scoring_models`` keeps each job's scoring model
        (:func:`keeps_scoring`; a complete round holding none fits it again,
        ``models.fit``'s ``ensure``), the rounds kept claimed by their scoring
        records once every job is done and listed in the outcome's
        ``scoring_models``. ``None``: the defaults.
    cluster_mapper : callable, optional
        A clustering task's ``(rows) -> j``, lent by ``riseup.experiments``
        (``analysis.clustering.positive_cluster``): the cluster with the
        largest share of the positive class among a round's selection keys
        scored by the model that scores its evaluation data, recorded
        with the round and its kept model; ``None``: no cluster identified.
    novelty_scorings : mapping, optional
        A novelty experiment's lent scorers, by rung name (``experiments.novelty.scorings``: one
        ``NoveltyScoring`` an alarm grid): what a stream round's selection score is (``models.novelty.experiment``).
        Required for one, read by no other.
    workers : int, optional
        The processes a stream round scores its people in; ``None``: ``models.novelty.rounds.default_workers``.

    Raises
    ------
    search.SearchPaused
        A search's deadline fell: its record says ``paused``, nothing is
        scored or recorded, and the same run continues it.

    What it keeps: each rung's deployable model -- under
    ``single_split`` its refit (its chosen select round's model when
    ``refit`` is false), under ``nested_cv`` its final round, fitted once
    every outer round is (``fit.fit_final``, or ``fit.fit`` by the inner
    scheme over every part) -- with the round's ``kept.json``
    (:func:`_kept_record`; the threshold its decision rule decides by computed
    as the round's own, through ``round_threshold``), and the select rounds a
    rung's ``keep_weights`` asks for. The record says which round each rung
    keeps (``record["kept"]``, from which ``models.kept.record_experiment``
    writes the pointers once the experiment's id exists) and, under
    ``nested_cv``, what the final model's expected performance is
    (``record["final_round"]``). A rung whose final round has no
    setting to choose keeps nothing, said in the record and warned.
    Under ``apply`` the kept models score the units instead
    (:func:`_run_apply`): nothing is fitted.
    """
    if plan.spec.protocol == "apply":
        return _run_apply(plan, device=device, overwrite=overwrite, command=command, byte_budget=byte_budget,
                          force_full_read=force_full_read, progress=progress, reduce_rows=reduce_rows,
                          rescore=rescore)
    if plan.spec.novelty is not None:
        from riseup.models.novelty import experiment as novelty_experiment

        if novelty_scorings is None:
            raise ValueError("a novelty experiment's stream rounds are scored by lent scorers, one a rung's alarm "
                             "grid (riseup.experiments lends them): pass novelty_scorings")
        return novelty_experiment.run(plan, scorings=novelty_scorings, overwrite=overwrite, rescore=rescore,
                                      command=command, progress=progress, options=options, workers=workers)
    _refuse_pending_embeddings(plan)  # --rescore included: its rounds read the same runs
    from riseup.models import kept as kept_mod

    deadline = search_deadline(options)
    spec = plan.spec
    # The array rungs' ceiling: the options' one memory limit (None: data.memory.MEMORY_LIMIT_BYTES).
    memory_limit_bytes = None if options is None else options.memory_limit_bytes
    units = fit_units(plan)
    # What a fit is handed of the units it predicts, and what the inputs are assembled
    # over: the observation columns, never a target.
    observed = list(task_units.OBSERVATION_COLUMNS)
    matched = None if plan.matched_units is None else plan.matched_units.units.reset_index(drop=True)
    readings, trim = matched_reading_units(plan)
    set_inputs = {n: dict(b.inputs) for n, b in spec.covariate_sets.items()}
    permuted = {n for n, b in spec.covariate_sets.items() if b.permute is not None}

    def is_permuted(text: str) -> bool:
        source = tabular.parse_source(text)
        return source.kind == "covariates" and source.name in permuted

    def is_fitted(text: str) -> bool:
        source = tabular.parse_source(text)
        return source.kind == "embeddings" and (plan.embeddings.get(source.name) or {}).get("run_id", "") is None

    # A permuted set is read per rung (its rung's seed draws it), never in the shared table; nor is an embedding set
    # whose embedder fits its input on people, read per job from the job's own run.
    sources = [s for r in spec.rungs for s in r.sources if not is_permuted(s) and not is_fitted(s)]
    unique_sources = list(dict.fromkeys(sources))
    fitted_sources = list(dict.fromkeys(s for r in spec.rungs for s in r.sources if is_fitted(s)))
    inputs = None

    def first_days_of(ids: list[str]) -> pd.DataFrame:
        """The calendar source's coverage rows, from those the plan kept (no read of the table)."""
        return support.first_day_coverage(plan.task_units, plan.root, participant_ids=ids, filesystem=plan.filesystem,
                                          byte_budget=byte_budget, force_full_read=force_full_read)

    if unique_sources:
        inputs = tabular.assemble(units[observed], unique_sources, plan.root, unit=spec.task.unit,
                                  filesystem=plan.filesystem, coverage_reader=first_days_of,
                                  byte_budget=byte_budget, force_full_read=force_full_read,
                                  split=spec.task.split, assignment_hash=plan.task_units.assignment_hash,
                                  covariate_sets=set_inputs, covariates=plan.covariates,
                                  night_sets={n: b.record() for n, b in spec.night_sets.items()} or None,
                                  intervals=plan.intervals,
                                  embedding_runs={name: entry["run_id"] for name, entry in plan.embeddings.items()
                                                  if entry["run_id"] is not None})
    # One rung's joined table at a time: the outer rounds run rung by rung, and nested_cv's
    # final rounds after them all, so a permuted block is built once for a rung's outer rounds
    # and once more for its final round, and freed when the next rung starts. A fitted set's
    # block is one round's at a time: the job of round ``outer`` reads its own run (the final
    # rounds, all of round ``final``, share one).
    joined: dict[tuple[str, t.Any], tabular.TableInputs] = {}
    fitted_block: dict[t.Any, tabular.TableInputs] = {}

    def fitted_inputs(outer: t.Any) -> tabular.TableInputs:
        if outer not in fitted_block:
            fitted_block.clear()
            fitted_block[outer] = tabular.assemble(
                units[observed], fitted_sources, plan.root, unit=spec.task.unit, filesystem=plan.filesystem,
                byte_budget=byte_budget, force_full_read=force_full_read,
                embedding_runs=plan.embedding_runs_for(outer))
        return fitted_block[outer]

    def table_inputs(rung: Rung, outer: t.Any) -> tabular.TableInputs:
        """The rung's columns for the job of round ``outer``: the shared table's, beside the job's own block of an
        embedding set fitted on people and the rung's permuted block, when it reads them."""
        shared = [s for s in rung.sources if not is_permuted(s) and not is_fitted(s)]
        out = inputs.select_sources(shared) if inputs is not None else (
            tabular.TableInputs(frame=units[_KEY].copy(), columns=[], absent={}, provenance=[]))
        fitted = [s for s in rung.sources if is_fitted(s)]
        if fitted:
            out = out.join(fitted_inputs(outer).select_sources(fitted))
        own = [s for s in rung.sources if is_permuted(s)]
        if not own:
            return out.select_sources(list(rung.sources)) if fitted else out
        key = (rung.name, outer if fitted else None)
        if key not in joined:
            joined.clear()
            table = permute_persons(plan.covariates[0], units[_PID], rung.seed)
            block = tabular.assemble(
                units[observed], own, plan.root, unit=spec.task.unit, filesystem=plan.filesystem, byte_budget=byte_budget,
                force_full_read=force_full_read, covariate_sets=set_inputs, covariates=(table, plan.covariates[1]))
            joined[key] = out.join(block).select_sources(list(rung.sources))
        return joined[key]
    by_rung = {r.name: r for r in spec.rungs}
    # A permutation control's units, per seed: the same draw for every round of the rung,
    # so a person's permuted class is one across the rounds that fit and score them;
    # drawn once for its outer rounds and again, the same draw, for its final round.
    # The column it is permuted within is the plan's (decided once, in plan_experiment, and
    # hashed into the control's run ids as RunSpec.permute_within): read here, never decided again.
    permuted_units: dict[tuple[int, str], pd.DataFrame] = {}

    def units_of(rung: Rung, base_spec: runs.RunSpec) -> pd.DataFrame:
        if rung.permute_targets is None:
            return units
        drawn = (rung.seed, base_spec.permute_within)
        if drawn not in permuted_units:
            permuted_units.clear()
            permuted_units[drawn] = _control_units(units, rung, spec, within=base_spec.permute_within)
        return permuted_units[drawn]

    reads_labels = presets.get(spec.task.task).fit_reads_labels

    def fitted_columns(frame: pd.DataFrame) -> pd.DataFrame:
        """What a fit is handed of the units it is fitted on: every column, or -- when the task's fit reads no
        labels -- the observation columns only, so no target reaches it. The units it is chosen
        on keep their targets, which reach the lent scorer alone (a label-based
        selection of a label-free model's setting)."""
        if reads_labels:
            return frame
        return frame[[c for c in frame.columns if c not in task_units.target_columns_in(frame)]]

    fold = units["outer_fold"].to_numpy()
    subset = (units[task_units.TASK_SET_COLUMN].to_numpy(dtype=object) if task_units.TASK_SET_COLUMN in units.columns
              else None)
    policy = spec.metrics.get("threshold_policy") or {}
    table_policy = policy.get("policy") in schema.TABLE_POLICIES
    if table_policy and round_threshold is None:
        raise ValueError(f"the {policy['policy']!r} threshold policy needs a round_threshold function "
                         "(riseup.experiments lends one)")

    def select(folds: t.Iterable[int]) -> np.ndarray:
        return np.isin(fold, list(folds))

    def part(name: str) -> np.ndarray:
        return subset == name

    def in_part(frame: pd.DataFrame, rnd: fit_verb.RoundSpec, which: str) -> np.ndarray:
        """Which of a matched reading's units the round scores on its ``which`` side (``evaluate`` or
        ``select``): a part, or a task set."""
        if rnd.subsets is not None:
            return (frame[task_units.TASK_SET_COLUMN] == rnd.subsets[which]).to_numpy(dtype=bool)
        part_number = rnd.evaluate_part if which == "evaluate" else rnd.select_part
        return (frame["outer_fold"] == part_number).to_numpy(dtype=bool)

    collected: list[pd.DataFrame] = []
    unpredicted: list[dict[str, t.Any]] = []
    thresholds: list[dict[str, t.Any]] = []
    # A clustering task's readings beside its rows: per side and (rung, fold).
    cluster_info: dict[str, dict] = {"positive_clusters": {}, "reported": {}, "imputed": {}}
    cluster_records: list[dict[str, t.Any]] = []
    # The holdout's task_select side (leaderboard (b) on task_select, before the refit).
    selected: list[pd.DataFrame] = []
    selected_thresholds: list[dict[str, t.Any]] = []
    states: list[str] = []
    scoring_rounds: list[str | None] = []
    rounds_read: list[dict | None] = []
    # Each job's trials and choice, for the record (leaderboard (a)); keyed as run_specs is.
    choices: dict[tuple[str, int], dict[str, t.Any]] = {}
    # Each rung's outer rounds' jobs (the final round chooses from them), its kept model, a failed final round.
    outer_outcomes: dict[str, list] = {}
    kept_entries: dict[str, dict[str, t.Any]] = {}
    final_failed: dict[str, str] = {}
    # Each (rung, round) job that chose no model (fit.NotChosen), with its reason; each rung's outer rounds
    # without one, which leave it no final round.
    not_chosen: dict[tuple[str, int], str] = {}
    unchosen_rounds: dict[str, list] = {}
    seeds_of: dict[str, list[str]] = {}
    # --keep-scoring-models: each rung's rounds kept as scoring models, claimed by their scoring records after the loop.
    keep_scoring = options is not None and options.keep_scoring_models
    scoring_models: dict[str, list[str]] = {}
    for r in spec.rungs:
        seeds_of.setdefault(r.base, []).append(r.name)
    # nested_cv's final rounds after every outer round of every rung: whether a rung keeps a model reads every seed
    # of it (rungs_without_a_model), so it is decided before any of its final rounds is fitted.
    jobs = plan.jobs.copy()
    finals = (jobs["outer"].astype(str) == FINAL_ROUND).to_numpy(dtype=bool)
    jobs = pd.concat([jobs.loc[~finals], jobs.loc[finals]])
    for _, job in tqdm(jobs.iterrows(), total=len(jobs), desc=PROGRESS_LABEL, bar_format=PROGRESS_FORMAT,
                       disable=not progress):
        rung = by_rung[job["rung"]]
        rnd = plan.rounds[int(job["round"])]
        # The rung's targets: the real ones, or a permutation control's (fitted and scored on them).
        rung_units = units_of(rung, plan.run_specs[(rung.name, int(job["round"]))])
        # A permutation control has no matched reading: permuting breaks the case and control roles.
        rung_readings = {} if rung.permute_targets is not None else readings
        deployable = _keeps_deployable(rung, spec) and (rnd.subsets is not None or rnd.outer == FINAL_ROUND
                                                        or rnd.describe)
        # --keep-scoring-models: the job's scoring model too, where keeps_scoring says the job has one to keep.
        keep = kept_mod.KeepPlan(deployable=deployable, select=rung.keep_weights, k=rung.top_k, seed=rung.seed,
                                 scoring=keep_scoring and keeps_scoring(rung, spec, job))
        if rung.input_kind == "table":
            rung_inputs = table_inputs(rung, rnd.outer)
        else:
            rung_inputs = fit_verb.ArraySource(channels=rung.channels, epoch_length_s=spec.task.unit.epoch_length_s)
        if rnd.outer == FINAL_ROUND:
            # nested_cv's final round: the procedure once more on every part, after every outer round.
            base_spec = plan.run_specs[(rung.name, int(job["round"]))]
            without = rungs_without_a_model(unchosen_rounds, seeds_of)
            if rung.name in without:
                # A rung (any seed of it) with no model in some outer round keeps none.
                rounds_ = [str(k) for k in without[rung.name]]
                said = rounds_[0] if len(rounds_) == 1 else f"{', '.join(rounds_[:-1])} and {rounds_[-1]}"
                final_failed[rung.name] = fit_verb.FINAL_NOT_CHOSEN.format(rounds=said)
                warnings.warn(f"rung {rung.name!r} keeps no model: {final_failed[rung.name]}", UserWarning,
                              stacklevel=2)
                states.append("failed")
                scoring_rounds.append(None)
                rounds_read.append(None)
                continue
            try:
                outcome = _fit_final_job(
                    plan, rung, job, base_spec=base_spec, rung_units=rung_units, inputs=rung_inputs,
                    outer_outcomes=outer_outcomes.get(rung.name, []), keep=keep, device=device,
                    byte_budget=byte_budget, force_full_read=force_full_read, overwrite=overwrite, rescore=rescore,
                    command=command, selection_scorer=selection_scorer, memory_limit_bytes=memory_limit_bytes,
                    context_factory=context_factory, round_threshold=round_threshold, deadline=deadline)
            except (fit_verb.FinalFailed, fit_verb.NotChosen) as failed:
                warnings.warn(f"rung {rung.name!r} keeps no model: {failed}", UserWarning, stacklevel=2)
                final_failed[rung.name] = str(failed)
                states.append("failed")
                scoring_rounds.append(None)
                rounds_read.append(None)
                if isinstance(failed, fit_verb.NotChosen):  # its search's failed trials, for leaderboard (a)
                    choices[(rung.name, int(job["round"]))] = {
                        "trials": _plain(failed.trials.astype(object).where(failed.trials.notna(), None)
                                         .to_dict(orient="records")), "chosen": None, "search": failed.search}
                continue
            states.append(outcome.state)
            scoring_rounds.append(outcome.run_id)
            rounds_read.append(dict(outcome.rounds))
            choices[(rung.name, int(job["round"]))] = {
                "trials": outcome.trials.astype(object).where(outcome.trials.notna(), None).to_dict(orient="records"),
                "chosen": _plain(outcome.chosen), "search": outcome.search}
            if outcome.kept is not None:
                threshold = _decision_threshold(
                    spec, round_threshold, fit_units=rung_units,
                    tune_rows=_pooled_rows(outcome, rung, rung_units, spec))
                # The final round is fitted on every part: every unit's participant. A clustering final round has no
                # selection data: its kept rule identifies no cluster.
                entry = _keep_round(plan, rung, outcome, outer=rnd.outer, threshold=threshold,
                                    columns=getattr(rung_inputs, "columns", None),
                                    fitted_ids=rung_units[_PID].astype(str))
                if entry is not None:
                    kept_entries[rung.base] = entry
            continue
        if rnd.describe:
            # descriptive: one fit on everyone the task reads, assigning them. The refusal of
            # a participant both fitted and scored in one round (_check_round_people) is lifted for it alone.
            base_spec = plan.run_specs[(rung.name, int(job["round"]))]
            outcome = fit_verb.fit_describe(
                plan.root, spec=base_spec, inputs=rung_inputs, units=units[observed], parts=[DESCRIPTIVE_PART],
                overwrite=overwrite, rescore=rescore, command=command, filesystem=plan.filesystem,
                context=context_factory, keep=keep)
            states.append(outcome.state)
            scoring_rounds.append(outcome.run_id)
            rounds_read.append(dict(outcome.rounds))
            choices[(rung.name, int(job["round"]))] = {"trials": [], "chosen": _plain(outcome.chosen), "search": None}
            predictions = runs.read_predictions(plan.root, outcome.run_id, filesystem=plan.filesystem)
            rows, counts = scored_rows_for_round(
                predictions, rung=rung.name, output_kind=_output_kind(outcome.manifest),
                outputs=outcome.manifest.get("outputs"), unmatched_units=rung_units, matched_units=None,
                level=rung.level, block_aggregation=spec.block_aggregation, target_kind=spec.task.target_kind,
                task_level=spec.task.level, task_kind=spec.task.kind, fold=0)
            schema.assert_scored_rows(rows, level=spec.task.level, target_kind=spec.task.target_kind,
                                      task_kind=spec.task.kind)
            unpredicted.append({"rung": rung.name, "fold": 0, "task_set": DESCRIPTIVE_SUBSET, **counts})
            collected.append(rows if reduce_rows is None else reduce_rows(rows))
            reported = (outcome.manifest.get("reported") or {}).get("descriptive") or {}
            cluster_info["reported"].setdefault(DESCRIPTIVE_SUBSET, {})[(rung.name, 0)] = reported
            cluster_records.append({"rung": rung.name, "task_set": DESCRIPTIVE_SUBSET, "fold": 0,
                                    "round": outcome.run_id, "positive_cluster": None, "positive_cluster_from": None,
                                    "reported": reported})
            if outcome.kept is not None:
                entry = _keep_round(plan, rung, outcome, outer=rnd.outer, threshold=None,
                                    columns=getattr(rung_inputs, "columns", None),
                                    fitted_ids=rung_units[_PID].astype(str),
                                    cluster={"positive_cluster": None, "positive_cluster_from": None})
                if entry is not None:
                    kept_entries[rung.base] = entry
            continue
        if rnd.subsets is not None:
            fit_mask, tune_mask = part(rnd.subsets["fit"]), part(rnd.subsets["select"])
            predict_mask = part(rnd.subsets["evaluate"])
            labels = {"fit": [rnd.subsets["fit"]], "select": [rnd.subsets["select"]],
                      "evaluate": [rnd.subsets["evaluate"]]}
        else:
            fit_mask = select(rnd.fit_parts)
            predict_mask = select([rnd.evaluate_part])
            tune_mask = None if rnd.select_part is None else select([rnd.select_part])
            labels = {"fit": list(rnd.fit_parts), "select": [] if rnd.select_part is None else [rnd.select_part],
                      "evaluate": [rnd.evaluate_part]}
        _check_round_people(units, fitted=fit_mask if tune_mask is None else fit_mask | tune_mask,
                            scored=predict_mask, rung=rung.name, labels=labels)
        # single_split's scored rows carry fold 0: its subset is scored as one, whichever parts made it.
        holdout = {"fold": 0} if rnd.subsets is not None else {}
        scored_fold = 0 if rnd.subsets is not None else int(rnd.evaluate_part)
        base_spec = plan.run_specs[(rung.name, int(job["round"]))]
        refit = bool(job["refit"])
        # The units a fit is handed: the fit part's without a target when the fit reads none, the select part's
        # with theirs, for the scorer alone; under inner cv the fit parts are their own selection data, and a
        # label-free model is handed their pooled inputs only, never a target (fit.fit_targets, ClusterModel.fit).
        try:
            outcome = fit_verb.fit(
                plan.root, spec=base_spec, outer=rnd.outer, parts=labels, inputs=rung_inputs,
                units_fit=(rung_units.loc[fit_mask] if rnd.inner is not None
                           else fitted_columns(rung_units.loc[fit_mask])),
                units_tune=None if tune_mask is None else rung_units.loc[tune_mask],
                units_predict=units.loc[predict_mask, observed], class_names=spec.task.class_names,
                positive_class=spec.task.positive_class, search=rung.search, inner=job["inner"],
                refit=refit and rnd.inner is None, target=spec.selection, device=device,
                sequence_max_gap_days=spec.sequence_max_gap_days if rung.level == "sequence" else None,
                filesystem=plan.filesystem, byte_budget=byte_budget, force_full_read=force_full_read,
                overwrite=overwrite, rescore=rescore, command=command, selection_scorer=selection_scorer,
                memory_limit_bytes=memory_limit_bytes, context=context_factory, tracked=tuple(spec.metrics["report"]),
                threshold_policy=spec.metrics.get("threshold_policy"), round_threshold=round_threshold,
                deadline=deadline, keep=keep, own_target=rung.selection, target_kind=spec.task.target_kind,
                given=tuple(rung.params), unit_aggregation=spec.unit_aggregation,
            )
        except fit_verb.NotChosen as failed:
            # No setting could be scored on this round's selection data: the rung is not chosen here and has no
            # model, no prediction and no row in this round; every other rung goes on as usual.
            warnings.warn(f"rung {rung.name!r} has no model in round {rnd.outer}: {failed.reason}", UserWarning,
                          stacklevel=2)
            not_chosen[(rung.name, int(job["round"]))] = failed.reason
            unchosen_rounds.setdefault(rung.name, []).append(rnd.outer)
            states.append("failed")
            scoring_rounds.append(None)
            rounds_read.append({"select": list(failed.rounds), "refit": None})
            choices[(rung.name, int(job["round"]))] = {
                "trials": _plain(failed.trials.astype(object).where(failed.trials.notna(), None)
                                 .to_dict(orient="records")), "chosen": None, "search": failed.search}
            continue
        states.append(outcome.state)
        scoring_rounds.append(outcome.run_id)
        rounds_read.append(dict(outcome.rounds))
        outer_outcomes.setdefault(rung.name, []).append(outcome)
        if keep.scoring and kept_mod.holds_model(plan.root, outcome.run_id, filesystem=plan.filesystem):
            # Kept (a rescore fits nothing, so a round without its model stays without it, and is not listed).
            scoring_models.setdefault(rung.name, []).append(outcome.run_id)
        cluster = None
        if rung.level == "key":
            cluster = _cluster_round(plan, rung, outcome, rnd, scored_fold=scored_fold, rung_units=rung_units,
                                     mapping_mask=fit_mask if rnd.inner is not None else tune_mask,
                                     cluster_mapper=cluster_mapper, info=cluster_info, records=cluster_records)
        if outcome.kept is not None:
            # single_split's deployable model: the refit, or the chosen select round without one; its decision
            # rule's threshold is the one task_evaluate is scored at (the refit model knew task_fit and task_select).
            knew = (fit_mask | tune_mask) if (refit and tune_mask is not None) else fit_mask
            tune_rows_kept = None
            if (spec.metrics.get("threshold_policy") or {}).get("policy") == "tuned" and tune_mask is not None:
                tune_rows_kept, _ = scored_rows_for_round(
                    outcome.select_predictions, rung=rung.name, output_kind=_output_kind(outcome.manifest),
                    outputs=outcome.manifest.get("outputs"), unmatched_units=rung_units.loc[tune_mask],
                    matched_units=None, level=rung.level, block_aggregation=spec.block_aggregation,
                    target_kind=spec.task.target_kind)
            threshold = _decision_threshold(spec, round_threshold, fit_units=rung_units.loc[knew],
                                            tune_rows=tune_rows_kept)
            entry = _keep_round(plan, rung, outcome, outer=rnd.outer, threshold=threshold,
                                columns=getattr(rung_inputs, "columns", None),
                                fitted_ids=rung_units.loc[knew, _PID].astype(str), cluster=cluster)
            if entry is not None:
                kept_entries[rung.base] = entry
        choices[(rung.name, int(job["round"]))] = {
            "trials": outcome.trials.astype(object).where(outcome.trials.notna(), None).to_dict(orient="records"),
            "chosen": _plain(outcome.chosen), "search": outcome.search}
        predictions = runs.read_predictions(plan.root, outcome.run_id, filesystem=plan.filesystem)
        output_kind = _output_kind(outcome.manifest)
        outputs = outcome.manifest.get("outputs")
        rows, counts = scored_rows_for_round(
            predictions, rung=rung.name, output_kind=output_kind, outputs=outputs,
            unmatched_units=rung_units.loc[predict_mask],
            matched_units=None if matched is None or not rung_readings else {
                reading: frame.loc[in_part(frame, rnd, "evaluate")] for reading, frame in rung_readings.items()},
            level=rung.level, block_aggregation=spec.block_aggregation, target_kind=spec.task.target_kind,
            task_level=spec.task.level, task_kind=spec.task.kind, **holdout,
        )
        schema.assert_scored_rows(rows, level=spec.task.level, target_kind=spec.task.target_kind,
                                  task_kind=spec.task.kind)
        named = {"task_set": rnd.subsets["evaluate"]} if rnd.subsets is not None else {}
        unpredicted.append({"rung": rung.name, "fold": scored_fold, **named, **counts})
        collected.append(rows if reduce_rows is None else reduce_rows(rows))
        tune_rows = None
        tune_predictions = outcome.select_predictions
        if rnd.subsets is not None:
            # task_select, scored by the chosen model before the refit: every rung has a row there.
            # Under nested_cv the select part's predictions stay in their rounds: the results table holds
            # the evaluate parts only, and the selection scores are the round's (metrics.json).
            select_rows, select_counts = scored_rows_for_round(
                tune_predictions, rung=rung.name, output_kind=output_kind, outputs=outputs,
                unmatched_units=rung_units.loc[tune_mask],
                matched_units=None if matched is None or not rung_readings else {
                    reading: frame.loc[in_part(frame, rnd, "select")] for reading, frame in rung_readings.items()},
                level=rung.level, block_aggregation=spec.block_aggregation, target_kind=spec.task.target_kind,
                task_level=spec.task.level, task_kind=spec.task.kind, **holdout,
            )
            schema.assert_scored_rows(select_rows, level=spec.task.level, target_kind=spec.task.target_kind,
                                      task_kind=spec.task.kind)
            if rung.level == "key" and cluster_mapper is not None and spec.task.positive_class is not None:
                # task_select's side is the chosen model before its refit: its cluster is identified on task_select
                # itself, the selection data (in-sample, as everything on this side).
                cluster_info["positive_clusters"].setdefault(rnd.subsets["select"], {})[(rung.name, scored_fold)] = (
                    cluster_mapper(select_rows.loc[(select_rows["analysis"] == "unmatched").to_numpy(dtype=bool)]))
            unpredicted.append({"rung": rung.name, "fold": scored_fold, "task_set": rnd.subsets["select"],
                                **select_counts})
            selected.append(select_rows if reduce_rows is None else reduce_rows(select_rows))
            tune_rows = select_rows.loc[(select_rows["analysis"] == "unmatched").to_numpy(dtype=bool)]
        if table_policy:
            if rnd.subsets is not None:
                # Before the refit the model knew task_fit; after it, task_fit and task_select.
                knew = (fit_mask | tune_mask) if refit else fit_mask
                thresholds.append({
                    "rung": rung.name, "fold": scored_fold, "output": spec.task.positive_class,
                    "threshold": float(round_threshold(rung_units.loc[knew], tune_rows)), "policy": policy["policy"]})
                selected_thresholds.append({
                    "rung": rung.name, "fold": scored_fold, "output": spec.task.positive_class,
                    "threshold": float(round_threshold(rung_units.loc[fit_mask], tune_rows)),
                    "policy": policy["policy"]})
                continue
            if rnd.inner is not None:  # inner cv: the pooled inner out-of-fold predictions cover the fit parts
                tune_mask = fit_mask
            if tune_mask is not None:
                tune_rows, _ = scored_rows_for_round(
                    tune_predictions, rung=rung.name, output_kind=output_kind, outputs=outputs,
                    unmatched_units=rung_units.loc[tune_mask], matched_units=None, level=rung.level,
                    block_aggregation=spec.block_aggregation, target_kind=spec.task.target_kind)
            # The model that scores the evaluate part knew the fit parts and, after inner holdout's
            # refit, the select part too (tune_mask is then the select part's; under inner cv the fit parts').
            knew = (fit_mask | tune_mask) if (refit and tune_mask is not None) else fit_mask
            thresholds.append({
                "rung": rung.name, "fold": scored_fold, "output": spec.task.positive_class,
                "threshold": float(round_threshold(rung_units.loc[knew], tune_rows)), "policy": policy["policy"]})
    jobs["state"] = states
    jobs["run_id"] = scoring_rounds
    jobs["rounds"] = rounds_read
    # The scoring models' claim, before anything else can cut a pool back (the experiment's id is written into it
    # once it exists: kept.record_scoring).
    kept_mod.write_scoring_records(plan.root, [r for ids in scoring_models.values() for r in ids],
                                   filesystem=plan.filesystem)
    for name in rungs_without_a_model(unchosen_rounds, seeds_of):
        # A rung (any seed of it) with no model in some round keeps none: under single_split its first seed's
        # deployable model was kept before a later seed failed; no pointer names it.
        kept_entries.pop(by_rung[name].base, None)

    def table_of(parts: list[pd.DataFrame]) -> pd.DataFrame:
        kind = spec.task.target_kind
        return (pd.concat(parts, ignore_index=True) if parts
                else pd.DataFrame(columns=schema.scored_row_columns(kind)).astype(schema.scored_row_dtypes(kind)))

    def thresholds_of(entries: list[dict[str, t.Any]]) -> pd.DataFrame | None:
        if not table_policy:
            return None
        return pd.DataFrame(entries, columns=schema.THRESHOLD_COLUMNS).astype(schema.THRESHOLD_DTYPES)

    rows = table_of(collected)
    threshold_table = thresholds_of(thresholds)
    single_round = next((r for r in plan.rounds if r.subsets is not None), None)
    pooling = {}
    for rung in spec.rungs:
        if rung.level == "key" and rung.name not in pooling:
            pooling[rung.name], cluster_info["imputed"][rung.name] = _pooling_report(
                table_inputs(rung, _report_outer(plan)), units, level=spec.task.level, pool=rung.pool,
                descriptive=spec.protocol == "descriptive")
    calendar = None
    calendars: dict[str, pd.DataFrame | None] = {}
    if spec.task.positive_class is not None:
        # The balance report needs a positive class: every binary task gets one, its
        # unmatched reading at least; a multiclass task records why it has none.
        covariate_frame = None
        covariate_cols = [c for c in (inputs.columns if inputs is not None else [])
                          if c.startswith(tabular.COVARIATE_PREFIX)]
        if covariate_cols:
            covariate_frame = inputs.frame[_KEY + covariate_cols]
        calendar = calendar_table(plan, readings, byte_budget=byte_budget, force_full_read=force_full_read,
                                  covariates=covariate_frame)
        if single_round is not None:
            # Each scored subset described as a scored fold is: its own units, as fold 0.
            firsts = units.drop_duplicates(_PID)
            subset_of = pd.Series(firsts[task_units.TASK_SET_COLUMN].to_numpy(),
                                  index=firsts[_PID].astype(str).to_numpy())
            people = calendar["participant_id"].astype(str).map(subset_of)
            for side in ("select", "evaluate"):
                kept = calendar.loc[(people == single_round.subsets[side]).to_numpy(dtype=bool)].copy()
                kept["fold"] = pd.array([0] * len(kept), dtype="Int64")
                calendars[side] = kept.reset_index(drop=True)
            calendar = calendars["evaluate"]
    selection = None
    if single_round is not None:
        selection = ScoredSubset(subset=single_round.subsets["select"], rows=table_of(selected),
                                 thresholds=thresholds_of(selected_thresholds), calendar=calendars.get("select"))
    # The record's view of each job: the rounds it read in the run tree (its scoring round as ``run_id``,
    # every round under ``rounds``), its trials and its choice, and whether it is complete or failed.
    runs_record = jobs.assign(state=jobs["state"].map(lambda s: s if s == "failed" else "complete"))
    runs_entries: dict[str, list[dict[str, t.Any]]] = {}
    for name, group in runs_record.groupby("rung", sort=False):
        entries = group[["round", "outer", "evaluate_part", "select_part", "fit_parts", "subsets", "refit", "inner",
                         "run_id", "rounds", "state"]].astype(object).to_dict(orient="records")
        for entry in entries:
            entry.update(choices.get((name, int(entry["round"])), {"trials": None, "chosen": None, "search": None}))
            if entry["state"] == "failed" and str(entry["outer"]) == FINAL_ROUND:
                # The final round had no setting to choose; the rung keeps no model.
                entry["reason"] = final_failed.get(str(name))
            elif entry["state"] == "failed":
                # An outer round's job that chose no model (fit.NotChosen); a final job's is the one above.
                entry["reason"] = not_chosen.get((str(name), int(entry["round"])))
                entry["failed_at"] = "selection"
        runs_entries[str(name)] = entries
    identity = identity_fields(plan)
    record = {
        "spec": identity["spec"],
        # Where the spec came from, outside the identity (module docstring).
        "spec_source": dict(spec.source),
        "units": identity["units"],
        "matched_units": identity["matched_units"],
        "cohort": identity["cohort"],
        "runs": runs_entries,
        "analyses": ["unmatched"] + list(readings),
        "primary_matched": next(iter(readings), None),
        "trim": trim,
        "rounds": [r.record() for r in plan.rounds],
        "canonical_build_id": identity["canonical_build_id"],
        **plan.unfinished_build(),
        # In the experiment's id (results.OPTIONAL_IDENTITY_FIELDS), with the build: what each rung read.
        "inputs": identity["inputs"],
        "split_id": plan.split_id,
        "missing_inputs": [] if inputs is None else (
            inputs.missing_by_class(units) if spec.task.target_kind == "classes"
            else inputs.missing_counts()).astype(object).to_dict(orient="records"),
        "unpredicted": unpredicted,
        "thresholds": [] if threshold_table is None else threshold_table.astype(object).to_dict(orient="records"),
        "code_version": runs.code_version(),
        # Outside every identity, as the code version: the versions of the packages deciding the numbers.
        "packages": runs.package_versions(),
        # The machine's array ceiling (None: data.memory.MEMORY_LIMIT_BYTES); outside the identity.
        "memory_limit_bytes": None if memory_limit_bytes is None else int(memory_limit_bytes),
        # Outside the identity: the round holding each rung's kept model (models.kept.record_experiment writes the
        # pointers from it once the experiment's id exists), and the weights estimate planning checked.
        "kept": kept_entries,
        "weights_estimate": {name: dict(entry) for name, entry in plan.weights.items()},
    }
    if spec.protocol == "nested_cv":
        # Outside the identity: what the kept model of nested_cv is, and what its expected performance is.
        record["final_round"] = {"statement": _final_statement(spec.inner), "failed": dict(final_failed)}
    if pooling:
        # Outside the identity: each clustering rung's keys per subset, its units
        # per key and the shares imputed, and the cluster each round identified on its selection data.
        record["clustering"] = {"pooling": pooling, "rounds": cluster_records}
    if selection is not None:
        # Outside every identity: which subset each side scored, and task_select's thresholds.
        record["thresholds"] = [{**r, "task_set": single_round.subsets["evaluate"]} for r in record["thresholds"]]
        if selection.thresholds is not None:
            record["thresholds"] += [{**r, "task_set": selection.subset}
                                     for r in selection.thresholds.astype(object).to_dict(orient="records")]
    demographics = [] if inputs is None else [p for p in inputs.provenance if "lookup_counts" in p]
    if demographics:
        # How many units each lookup rule resolved, per demographics source and column:
        # outside every identity, so a reader sees how many read a row dated after their start.
        record["demographics_lookup"] = {p["source"]: {"lookup": list(p["lookup"]), "units": p["lookup_counts"]}
                                         for p in demographics}
    several = several_states_record(plan.task_units)
    if several is not None:
        # Outside the record's identity fields (derived from the units, whose hash is in it): the people kept in
        # more than one state, all of them, with the warning.
        record["several_states"] = several
    controls = {}
    for rung in spec.rungs:
        if rung.permute_targets is not None:
            controls.setdefault(rung.base, {"permute_targets": rung.permute_targets, "rungs": []})["rungs"].append(
                rung.name)
    if controls:
        # Outside the record's identity fields (the rungs' field is in spec): which rungs are controls, and
        # the rungs each copies, whose permutation p-values its draws give (riseup.experiments reads both).
        for name, originals in control_originals(spec.rungs).items():
            controls[name]["originals"] = originals
        record["controls"] = controls
    if spec.covariate_sets:
        # Outside the record's identity fields (the sets and declarations are in spec).
        record["not_applicable"] = list(plan.not_applicable)
        record["covariates_source_versions"] = dict(plan.covariates_source_versions)
    return ExperimentOutcome(record=record, rows=rows, thresholds=threshold_table, jobs=jobs, calendar=calendar,
                             selection=selection, clustering=cluster_info if pooling else None,
                             scoring_models={name: sorted(ids) for name, ids in scoring_models.items()})


def _cluster_round(plan: ExperimentPlan, rung: Rung, outcome, rnd: fit_verb.RoundSpec, *, scored_fold: int,
                   rung_units: pd.DataFrame, mapping_mask: np.ndarray | None, cluster_mapper, info: dict,
                   records: list) -> dict[str, t.Any]:
    """A clustering job's readings beside its rows, and its kept rule's cluster.

    The cluster with the largest share of the positive class among the
    round's selection keys, **scored by the model that scores the evaluation
    data** (the job's ``mapping_predictions``: a refit's own selection keys),
    through the lent ``cluster_mapper``; the model-reported criteria on the
    scored side (the scoring round's ``reported``) and, under
    ``single_split``, on ``task_select`` (the chosen select round's). Filled
    into ``info`` (sides -> (rung, fold)) and ``records`` (the record's
    ``clustering.rounds``). Returns ``{"positive_cluster", "positive_cluster_from"}``
    for the kept rule.
    """
    spec = plan.spec
    side = rnd.subsets["evaluate"] if rnd.subsets is not None else None
    selection_side = rnd.subsets["select"] if rnd.subsets is not None else rnd.select_part
    reported = (outcome.manifest.get("reported") or {}).get("evaluate") or {}
    info["reported"].setdefault(side, {})[(rung.name, scored_fold)] = reported
    if rnd.subsets is not None and outcome.rounds.get("select"):
        chosen = runs.read_manifest(runs.run_dir(plan.root, outcome.rounds["select"][0]),
                                    filesystem=plan.filesystem) or {}
        info["reported"].setdefault(rnd.subsets["select"], {})[(rung.name, scored_fold)] = (
            (chosen.get("reported") or {}).get("select") or {})
    positive = None
    if (cluster_mapper is not None and spec.task.positive_class is not None and mapping_mask is not None
            and outcome.mapping_predictions is not None and len(outcome.mapping_predictions)):
        rows, _ = scored_rows_for_round(
            outcome.mapping_predictions, rung=rung.name, output_kind="assignment",
            outputs=outcome.manifest.get("outputs"), unmatched_units=rung_units.loc[mapping_mask],
            matched_units=None, level="key", target_kind=spec.task.target_kind, task_level=spec.task.level,
            task_kind=spec.task.kind, fold=scored_fold)
        positive = cluster_mapper(rows)
    info["positive_clusters"].setdefault(side, {})[(rung.name, scored_fold)] = positive
    where = None if positive is None else (str(selection_side) if isinstance(selection_side, str)
                                           else f"part {selection_side}" if selection_side is not None
                                           else "the inner rounds' parts")
    records.append({"rung": rung.name, "fold": int(scored_fold), "task_set": side, "round": outcome.run_id,
                    "positive_cluster": positive, "positive_cluster_from": where, "reported": _plain(reported)})
    return {"positive_cluster": positive, "positive_cluster_from": where}


def clustering_preview(plan: ExperimentPlan, *, byte_budget: int | None = None, force_full_read: bool = False,
                       memory_limit_bytes: int | None = None) -> dict[str, dict[str, t.Any]]:
    """What each clustering rung will pool, read before anything is fitted.

    Per rung: its keys per scored subset (or part, or everyone under
    ``descriptive``) with their units per key and the share of keys whose
    pooled value of each column is missing, so imputed (a pooled SD's included,
    ``mean_sd``); and, for Ward, its memory estimate (:func:`ward_bytes`) against
    the limit. Reads the rungs' table inputs over the task's units (priced at
    planning, as every input); fits nothing, writes nothing. Exact numbers,
    printed by ``--dry-run``, as every count RISE UP prints.
    """
    from riseup.models.data import memory

    spec = plan.spec
    rungs = [r for r in spec.rungs if r.level == "key"]
    if not rungs:
        return {}
    units = plan.task_units.units.reset_index(drop=True)
    if plan.task_units.occasions is not None:
        units = task_units.with_occasions(units, plan.task_units.occasions)
    sources = list(dict.fromkeys(s for r in rungs for s in r.sources))
    inputs = None
    if sources:
        inputs = tabular.assemble(units[list(task_units.OBSERVATION_COLUMNS)], sources, plan.root,
                                  unit=spec.task.unit, filesystem=plan.filesystem, byte_budget=byte_budget,
                                  force_full_read=force_full_read, split=spec.task.split,
                                  assignment_hash=plan.task_units.assignment_hash, covariates=plan.covariates,
                                  intervals=plan.intervals, embedding_runs=plan.embedding_runs_for(_report_outer(plan)))
    limit = memory.MEMORY_LIMIT_BYTES if memory_limit_bytes is None else int(memory_limit_bytes)
    keys = n_keys(units, spec.task.level)
    out: dict[str, dict[str, t.Any]] = {}
    for rung in rungs:
        table = (inputs.select_sources(list(rung.sources)) if inputs is not None and rung.sources else
                 tabular.TableInputs(frame=units[_KEY].copy(), columns=[], absent={}, provenance=[]))
        report, _ = _pooling_report(table, units, level=spec.task.level, pool=rung.pool,
                                    descriptive=spec.protocol == "descriptive")
        entry: dict[str, t.Any] = {"pool": rung.pool, "subsets": report}
        if rung.model in registry.FIT_ONLY_MODELS:
            entry["memory"] = {"n_keys": keys, "bytes": ward_bytes(keys), "limit_bytes": limit}
        out[rung.name] = entry
    return out


def _pooling_report(inputs: tabular.TableInputs, units: pd.DataFrame, *, level: str, pool: str,
                    descriptive: bool = False) -> tuple[dict[str, t.Any], pd.DataFrame]:
    """A clustering rung's keys per subset (``data.tabular.pooling_report``), and each key's flag.

    The units pooled as the rung's rounds pool them (its inputs, the task's
    level, its pooling); per task set where the units carry them, else per
    part, and under ``descriptive`` everyone at once, as
    :data:`DESCRIPTIVE_SUBSET`. Returns the report (subset or part -> report)
    and one row per key: its scoring key's columns and ``any_imputed``.
    """
    rows = units.reset_index(drop=True)
    pooled = tabular.pool(inputs.take(rows), rows, level=level, pool=pool)
    report = {}
    if not descriptive:
        by = task_units.TASK_SET_COLUMN if task_units.TASK_SET_COLUMN in rows.columns else "outer_fold"
        first = pd.Series(np.arange(len(rows))).groupby(pooled.key_of_unit).min().sort_index().to_numpy()
        part = rows[by].to_numpy(dtype=object)[first]
        for value in sorted({v for v in part if not pd.isna(v)}, key=str):
            report[str(value)] = tabular.pooling_report(pooled, np.flatnonzero(part == value))
    if not report:  # the descriptive mode: everyone at once
        report[DESCRIPTIVE_SUBSET] = tabular.pooling_report(pooled)
    flags = pooled.keys[schema.scoring_key(level)].copy()
    flags["any_imputed"] = pooled.missing.any(axis=1).to_numpy() if len(pooled.missing.columns) else False
    return _plain(report), flags
