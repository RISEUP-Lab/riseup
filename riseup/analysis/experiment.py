"""An experiment's scored rows become its results table and its paired differences.

This is where layer 2 makes the claims of an experiment.
The experiment
runner (layer 3) fits every **rung** (a model with its inputs) in every
**round** (one fit, predicting one outer fold) and hands :func:`evaluate` one
table of **scored rows** (``models.schema.SCORED_ROW_COLUMNS``): each row a
rung's score for one unit, with the person, fold, class and -- in the matched
reading -- matched set it belongs to. :func:`evaluate` never sees a window.

What one result row says, top down
----------------------------------
1. **One score per scoring key.** Rows are aggregated per (rung, reading,
   fold, set) and the task's scoring key -- the person at ``level``
   ``participant``, the person and session at ``session``
   (``analysis.aggregate.aggregation_key``; ``mean_probability`` is the
   headline). A group with no scorable row is not scored, and is **counted**
   (the ``n_unscored`` rows, in people).
2. **One metric value per fold.** Each outer fold was predicted by a model
   fitted without it, and each fold's model is calibrated differently, so the
   metric is computed per fold, never on the pooled folds.
3. **The summary is the mean over folds** (``fold == "all"``). Under
   ``single_split`` a scored subset is one round, ``fold`` 0, so the
   summary is that round's value and interval; ``task_set`` says which
   subset (``task_select`` before the refit, ``task_evaluate`` after it).
4. **Its interval** comes from a bootstrap that resamples **people within each
   fold** (``analysis.bootstrap``) -- the participant is the cluster at every
   level, so a person's sessions move together -- stratified
   by the **set of classes the person holds** (at ``participant`` that is
   their one class), recomputes every fold's metric and averages; the 2.5th
   and 97.5th percentiles of those averages are the interval. It is
   conditional on the fitted models (and on each round's threshold): refitting
   is not resampled. A fold where every stratum holds one person (one case and
   one control; a value cell of one person) has NaN bounds, since no draw can
   differ from the sample (``bootstrap.can_vary``); the mean over folds has
   NaN bounds only where no fold can vary.
5. **A paired difference** between two rungs -- the second's metric minus the
   first's (``rung_b`` − ``rung_a``, as ``compare.compare``) -- is computed on the people both
   score, with the *same* resampled people for both in every draw, so what the
   two have in common cancels (the paired table).

The readings (the ``analysis`` column)
-------------------------------------
- ``unmatched`` -- every case against every control in its fold.
- ``matched`` -- the members of the frozen matched sets: each member is
  scored once **per set**, over that set's dates (the case's period), so a
  control reused in two sets counts twice, each time over its own dates.
- ``matched_common`` -- the same sets, each trimmed to the range of dates every
  member covers (``models.tasks.units.common_dates``), when the experiment
  asks for it (``matched_scoring``). Scored exactly as ``matched``.

Every matched reading (``models.schema.MATCHED_ANALYSES``) gives two numbers:

  - the **pooled AUROC** (and every other requested metric) over all members of
    a fold's sets -- the headline;
  - the **matched-pairs concordance** (``matched_concordance``): within each
    set, the share of (case, control) pairs in which the case scores higher,
    ties counting one half -- which is the within-set AUROC
    (``sklearn.metrics.roc_auc_score`` on the set) -- averaged over a fold's
    sets, then over folds.

  A set whose case, or every one of whose controls, has no score is dropped
  from both and counted (the ``n_sets_dropped`` rows). The pooled metrics'
  interval resamples **people** (a reused control's memberships move together);
  the concordance's interval resamples **sets**, its own unit of averaging.
  Prevalence-dependent metrics are not reported in the matched reading: the
  share of cases there is fixed by the design (its number of controls per case).

The strata (the ``stratum`` column)
-----------------------------------
- ``all`` -- everyone scored.
- ``representative`` -- the representative subsample (the task spec's
  ``representative``). **Prevalence-dependent metrics are reported here only**.
  A task whose spec says ``representative: "all"`` (every person scored is a
  representative sample) has no such stratum: there the ``all`` stratum
  of the unmatched reading carries the prevalence-dependent metrics. A task
  with no representative subsample reports none of them.
- one per **report group** of the task spec. A group names label states; it
  **replaces, for each class it touches, that class's rows by the rows of its
  states**, and keeps the classes it does not touch whole. So a group of
  control states (``control_a``) compares *every case against that kind of
  control*; a group of case states compares *those cases against every
  control*; a group naming states of both classes is a plain subgroup.

**Not applicable**. For a rung reading
covariates made of the records a report group's controls are chosen on, that
group's stratum is not a comparison the rung may make: the caller says so
(``not_applicable``, rung -> strata; computed by ``models.experiment`` from the
declarations), and the stratum gets, per reading, **one row** with ``metric``
``models.schema.NOT_APPLICABLE``, ``fold == "all"``, ``value`` NaN and every
count 0, instead of its metrics -- never dropped in silence. No paired row and
no dropped-set count is written for that rung in that stratum; the reason is in
the experiment record's ``not_applicable``. A whole **reading** may be not
applicable to a rung too (``not_applicable_readings``): a permutation control
has no matched reading, since permuting breaks the case and control roles.
It gets one such row per
reading, in the ``all`` stratum, and nothing else of that reading.

**A paired difference compares rungs scored on the same targets.** A rung
named in ``unpaired`` (a permutation control, whose targets are its own) enters
no paired difference: against another rung it would compare answers to two
questions, and in a report-group stratum, chosen by state, two different sets
of people. Any other pair whose common people carry different targets is
refused.

A fold missing a class is refused in ``all``, the headline. In a breakdown
stratum (``representative``, a report group) that rung's metrics are not
reported for the stratum, and an ``n_folds_one_class`` row counts the folds
that lacked a class: a small subgroup (one kind of control, say) must not stop
the headline. A **pair** whose common people lack a class in some fold gets the
same treatment in every stratum, ``all`` included: its differences are not
reported there, and an ``n_folds_one_class`` row in the paired table counts the
folds. Two rungs that each hold every class can still share people of one
class only (each failed to score different people), which is known only after
fitting, so it is counted rather than refused.

**An undefined value is counted, never a number standing in for it**. A
metric whose function raises ``ValueError`` in some fold -- precision
where nobody is decided positive at the threshold
(``metrics.classification``) -- writes no value for that rung in that stratum
and a count row ``<metric>:n_folds_undefined`` (:func:`undefined_metric`)
instead, in every stratum, ``all`` included, as a value task's metrics do; a
pair either of whose rungs has it undefined in some fold gets the same count
row in the paired table. A bootstrap draw on which it is undefined is dropped
from the interval and counted in ``results.attrs["undefined_draws"]``.

Counts on every row
-------------------
``n_participants``, ``n_positive`` and ``n_negative`` are distinct people (a
reused control counted once), at every level. At ``level`` ``session`` a person
is counted in every class one of their sessions holds, so ``n_positive +
n_negative`` may exceed ``n_participants``; each count is computed, never one
subtracted from another. On a ``fold == "all"`` row they are summed over
folds, which is a count of distinct people because each person is in one fold.
The two count rows put their count in ``value`` and its people in
``n_participants``, so an export step's floor applies to them as to
everything else. A value task's rows carry ``n_participants`` alone
(``models.schema.result_count_columns``): a number has no class
to count.
"""

from __future__ import annotations

import dataclasses
import itertools
import re
import typing as t

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from riseup.analysis import aggregate as aggregate_mod
from riseup.analysis import bootstrap
from riseup.analysis import selection
from riseup.analysis import thresholds as thresholds_mod
from riseup.analysis.evaluate import STRATUM_ALL
from riseup.analysis.metrics import registry
from riseup.analysis.metrics.regression import DEFAULT_N_BOOTSTRAP
from riseup.models import schema

__all__ = [
    "ALPHA",
    "COUNT_METRICS",
    "MATCHED_CONCORDANCE",
    "N_FOLDS_ONE_CLASS",
    "N_FOLDS_UNDEFINED",
    "SPREAD_NOTE",
    "EMPTY_REPRESENTATIVE_NOTE",
    "N_SETS_DROPPED",
    "N_UNSCORED",
    "NOT_APPLICABLE",
    "PENDING_ANALYSIS_ID",
    "REPRESENTATIVE_ALL",
    "SEED_RUNG",
    "SEED_SD_SUFFIX",
    "SEED_SUMMARY_SUFFIX",
    "STRATUM_ALL",
    "STRATUM_REPRESENTATIVE",
    "UNMARKED",
    "check_asked",
    "check_metrics",
    "evaluate",
    "is_count_row",
    "prevalence_rows",
    "prevalence_stratum",
    "undefined_metric",
]

#: Every interval an experiment reports is the central ``1 - ALPHA`` of its people-resampling draws: the default of
#: :func:`evaluate` and of ``analysis.clustering``'s readings, and what a later cluster comparison reads at
#: (``experiments.cluster_comparisons``), so the comparison's intervals are the experiment's own.
ALPHA: float = 0.05

#: The representative subsample's stratum name.
STRATUM_REPRESENTATIVE: str = "representative"

#: The task spec's ``representative`` value saying everyone scored is a
#: representative sample: no ``representative`` stratum, and the ``all``
#: stratum carries the prevalence-dependent metrics. Spelled here because
#: ``analysis`` imports nothing of ``models`` but its schema and stores
#: (``tests/dashboard/test_import_purity.py``); a test holds it equal to
#: ``models.tasks.spec.REPRESENTATIVE_ALL``, the task spec's definition.
REPRESENTATIVE_ALL: str = "all"

#: The matched-pairs concordance, reported in the matched reading only.
MATCHED_CONCORDANCE: str = "matched_concordance"

#: People with rows but no scorable one, per (rung, reading, fold).
N_UNSCORED: str = "n_unscored"

#: Matched sets dropped because their case, or every control, has no score.
N_SETS_DROPPED: str = "n_sets_dropped"

#: In a breakdown stratum, the folds in which a rung's cell lacks a class; the
#: stratum's metrics are then not reported for that rung. In the
#: paired table, in every stratum, the folds in which the people a pair both
#: scores lack a class; the pair's differences are then not reported there.
N_FOLDS_ONE_CLASS: str = "n_folds_one_class"

#: The count of the folds in which a metric is undefined: R² on a fold whose values do not vary, the
#: calibration slope of a constant prediction (the floors), precision where nobody is decided positive. Written as
#: ``<metric>:n_folds_undefined`` (:func:`undefined_metric`), so each metric's count is its own row; that metric's
#: values are then not reported for the rung in that stratum, as a breakdown stratum short of a class is not.
N_FOLDS_UNDEFINED: str = "n_folds_undefined"

COUNT_METRICS: tuple[str, ...] = (N_UNSCORED, N_SETS_DROPPED, N_FOLDS_ONE_CLASS)


def undefined_metric(name: str) -> str:
    """The results row counting the folds in which metric ``name`` is undefined: ``<name>:n_folds_undefined``."""
    return f"{name}:{N_FOLDS_UNDEFINED}"


def is_count_row(metric: str) -> bool:
    """Whether a results row's ``metric`` is a count (:data:`COUNT_METRICS`, or an undefined-folds count)."""
    return metric in COUNT_METRICS or metric.endswith(f":{N_FOLDS_UNDEFINED}")

#: A stratum not applicable to a rung: ``models.schema.NOT_APPLICABLE``.
NOT_APPLICABLE: str = schema.NOT_APPLICABLE

#: ``analysis_id`` of a table :func:`evaluate` returns before the record store
#: stamps the real one (``io.results.write_experiment``).
PENDING_ANALYSIS_ID: str = "pending"

#: A rung that is one seed of several: ``<rung>@seed<k>`` (its one definition is ``models.schema``'s).
SEED_RUNG: re.Pattern[str] = schema.SEED_RUNG

#: The seed summary: rung ``<base>@seeds`` carries the mean over seeds, and
#: metric ``<metric>:seed_sd`` the standard deviation across them.
SEED_SUMMARY_SUFFIX: str = "@seeds"
SEED_SD_SUFFIX: str = ":seed_sd"

_RESERVED_STRATA = (STRATUM_ALL, STRATUM_REPRESENTATIVE)


@dataclasses.dataclass(frozen=True)
class _Cell:
    """One rung's scores in one fold of one (reading, stratum), one per scoring key, sorted on its key.

    ``keys`` identifies each score -- (set, participant) at ``participant``,
    (set, participant, session) at ``session`` -- so two rungs' cells are paired
    on them; ``persons`` is each score's participant, the bootstrap's cluster at
    every level.
    """

    keys: tuple
    persons: np.ndarray
    sets: np.ndarray | None
    case: np.ndarray | None
    y: np.ndarray
    s: np.ndarray
    threshold: float | None

    def take(self, mask: np.ndarray) -> "_Cell":
        keys = tuple(k for k, m in zip(self.keys, mask) if m)
        return _Cell(keys, self.persons[mask], None if self.sets is None else self.sets[mask],
                     None if self.case is None else self.case[mask], self.y[mask], self.s[mask],
                     self.threshold)


def evaluate(
    rows: pd.DataFrame,
    *,
    task_kind: str,
    target_kind: str,
    level: str,
    representative: t.Any,
    positive_class: str | None,
    metrics: t.Sequence[str],
    threshold_policy: t.Mapping[str, t.Any] | None,
    matched: bool,
    report_groups: t.Mapping[str, t.Sequence[str]] | t.Sequence[tuple[str, t.Sequence[str]]] | None,
    bootstrap_n: int = DEFAULT_N_BOOTSTRAP,
    seed: int = 0,
    aggregation: str = "mean_probability",
    thresholds: pd.DataFrame | None = None,
    alpha: float = ALPHA,
    analysis_id: str | None = None,
    progress: bool = True,
    not_applicable: t.Mapping[str, t.Collection[str]] | None = None,
    task_set: str | None = None,
    not_applicable_readings: t.Mapping[str, t.Collection[str]] | None = None,
    unpaired: t.Collection[str] = (),
    marks: t.Mapping[str, tuple[str, str]] | None = None,
    reference_rungs: t.Mapping[str, str] | None = None,
    clustering: t.Mapping[str, t.Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score an experiment: the results table and the paired differences.

    A **clustering** task (``task_kind`` ``clustering``) is scored by
    ``analysis.clustering.evaluate``, handed ``clustering``'s
    ``positive_clusters``, ``reported`` and ``groupings``.

    A ``value`` task (``target_kind``, a regression) is scored by
    :func:`_evaluate_values`: the same cells, folds, bootstrap and pairs, one
    stratum rule fewer (none), its own counts and refusals (module
    docstring, *A value task*).

    Parameters
    ----------
    rows : pandas.DataFrame
        Scored rows (``models.schema.SCORED_ROW_COLUMNS``), every rung and
        reading together. Rows already aggregated to one per scoring key are
        accepted: ``mean_probability`` then leaves them unchanged.
    task_kind : str
        ``models.schema.BINARY`` or ``MULTICLASS``.
    target_kind : str
        The task's target kind (``TaskSpec.target_kind``: ``"classes"`` or
        ``"value"``): what the bootstrap's strata are made of
        (``bootstrap.cluster_strata``) and which counts the tables carry
        (``models.schema.result_count_columns``).
    level : str
        The task's level (``models.schema.LEVELS``): what one score is
        (``aggregate.aggregation_key``), and what the rows' gate checks one
        target per.
    representative : None, object or "all"
        The task spec's ``representative`` form: ``None`` (no representative
        subsample: no prevalence-dependent metric is reported), the column form
        (the rows' ``representative`` flag names the ``representative``
        stratum, where those metrics are reported), or ``"all"`` (every person
        scored is representative: no ``representative`` stratum, and the
        unmatched reading's ``all`` stratum carries them).
    positive_class : str or None
        The class that is 1 (binary); ``None`` for multiclass.
    metrics : sequence of str
        Registered metrics (``metrics.get_metric``) for ``task_kind``. A
        prevalence-dependent one needs a representative subsample (the column
        form with representative rows, or ``"all"``); ``accuracy`` needs
        ``balanced_accuracy`` beside it; a threshold metric needs a policy.
    threshold_policy : mapping or None
        ``analysis.thresholds.parse_policy``'s input; ``None`` when no
        threshold is used.
    matched : bool
        Whether the task reads matched sets. ``True`` scores the rows of every
        matched reading (``models.schema.MATCHED_ANALYSES``) by their sets, and
        any ``unmatched`` rows beside them; ``False`` refuses a matched
        reading's rows. Binary only.
    report_groups : mapping or None
        Group name -> label states (the task spec's ``report_groups``).
    bootstrap_n : int
        Draws per interval; ``0`` gives estimates with no interval.
    seed : int
    aggregation : str
        ``analysis.aggregate.AGGREGATORS``; ``majority_vote`` needs a policy.
    thresholds : pandas.DataFrame, optional
        The runner's side table (``models.schema.THRESHOLD_COLUMNS``) for the
        ``tuned`` and ``train_prevalence`` policies.
    alpha : float
        The interval is the central ``1 - alpha``; :data:`ALPHA` by default.
    analysis_id : str, optional
        Stamped on every row; :data:`PENDING_ANALYSIS_ID` until
        ``io.results.write_experiment`` stamps the real one.
    progress : bool
        Show a ``tqdm`` bar over the (reading, stratum, rung) cells.
    not_applicable : mapping, optional
        Rung (as the rows name it) -> the report groups whose stratum is not
        applicable to it (module docstring). Only report groups may be
        named, never ``all`` or ``representative``.
    task_set : str, optional
        Under ``single_split``, the task set the rows were scored on
        (``models.schema.SCORED_SETS``), stamped on every row: the rows are
        then one round's, every ``fold`` 0, and the summary over folds is that
        round itself, with its people-resampling interval. ``None`` (null)
        over outer folds.
    not_applicable_readings : mapping, optional
        Rung -> the matched readings not applicable to it (a permutation
        control's): no rows of those readings are expected for it, and one
        ``NOT_APPLICABLE`` row per reading is written instead.
    unpaired : collection of str, optional
        Rungs that enter no paired difference: a permutation control's, scored
        on targets of its own. Empty by default: every pair of rungs.
    marks : mapping, optional
        Rung -> ``(role, choice)`` (``models.schema.RESULT_ROLES``,
        ``RESULT_CHOICES``): what leaderboard (b) marks each rung's rows with,
        decided by the experiment's overall choice
        (``analysis.leaderboard.overall_choice``). A replicate
        ``<base>@seed<k>`` and its summary ``<base>@seeds`` take ``<base>``'s
        marks unless named themselves. ``None`` marks every row
        ``unmarked``: scored outside an experiment's choice.
    reference_rungs : mapping, optional
        A value task only: model key -> the rung (as the rows name it) whose
        predictions a metric with that ``Metric.reference_model`` is read
        against (``skill`` against ``dummy_mean``), on the people both
        score.

    Returns
    -------
    (results, paired) : tuple of pandas.DataFrame
        ``models.schema.experiment_result_columns(target_kind)`` and
        ``paired_columns(target_kind)`` (for ``classes``,
        ``EXPERIMENT_RESULT_COLUMNS`` and ``PAIRED_COLUMNS``), each gated with
        the kind. ``results.attrs["undefined_draws"]`` lists, per cell, the
        bootstrap draws dropped from its interval because a metric was
        undefined on them (module docstring): ``rung``, ``fold``, ``stratum``,
        ``metric``, ``n_draws``, ``n_undefined``, and for ``classes`` the
        reading, ``analysis``.

    Raises
    ------
    SchemaError
        Every refusal names what to change: rows off the contract, a metric or
        aggregation that does not apply, a threshold metric with no policy, a
        policy without its table, matched rows without ``matched`` (or the
        reverse), a rung missing a fold, or a (reading, stratum, rung, fold)
        cell holding one class only.
    """
    if task_kind == schema.CLUSTERING:
        if matched or report_groups or threshold_policy or not_applicable:
            raise schema.SchemaError(
                "a clustering task has no matched sets, report groups, threshold policy or strata not applicable: "
                "its assignments are read against the experiment's groupings")
        from riseup.analysis import clustering as clustering_mod

        extra = dict(clustering or {})
        return clustering_mod.evaluate(
            rows, target_kind=target_kind, level=level, representative=representative, positive_class=positive_class,
            metrics=metrics, bootstrap_n=bootstrap_n, seed=seed, alpha=alpha, aggregation=aggregation,
            analysis_id=analysis_id, task_set=task_set, marks=marks,
            positive_clusters=extra.get("positive_clusters"), reported=extra.get("reported"),
            groupings=extra.get("groupings"), progress=progress)
    if target_kind == "value":
        if task_kind != schema.REGRESSION:
            raise schema.SchemaError(f"a value target makes a {schema.REGRESSION!r} task, not {task_kind!r}")
        if matched or report_groups or threshold_policy or not_applicable:
            raise schema.SchemaError(
                "a value task has no matched sets, report groups, threshold policy or strata not applicable: each "
                "is about classes")
        return _evaluate_values(
            rows, level=level, representative=representative, metrics=metrics, bootstrap_n=bootstrap_n, seed=seed,
            aggregation=aggregation, alpha=alpha, analysis_id=analysis_id, progress=progress,
            task_set=task_set, unpaired=unpaired, marks=marks, reference_rungs=reference_rungs or {})
    schema.assert_scored_rows(rows, level=level)
    if rows.empty:
        raise schema.SchemaError("no scored rows to evaluate")
    everyone = _representative_form(representative)
    classes = selection.task_classes(rows, task_kind, positive_class)
    aggregate_mod.get_aggregator(aggregation, task_kind)
    rungs = list(dict.fromkeys(rows["rung"].tolist()))
    resolved = _resolve_metrics(rows, metrics, task_kind, threshold_policy=threshold_policy, aggregation=aggregation)
    policy = thresholds_mod.parse_policy(threshold_policy)
    if task_kind == schema.MULTICLASS and policy is not None:
        raise schema.SchemaError(
            "a multiclass decision is the most probable class; a threshold policy does not apply")
    rounds = set(zip(rows["rung"].tolist(), rows["fold"].astype(int).tolist()))
    cut = thresholds_mod.resolve_thresholds(policy, thresholds, rounds, output=positive_class)

    readings = [r for r in schema.SCORED_ANALYSES if (rows["analysis"] == r).any()]
    on_sets = [r for r in readings if r in schema.MATCHED_ANALYSES]
    if on_sets and not matched:
        raise schema.SchemaError(
            f"rows of the matched reading(s) {on_sets} were given with matched=False; a task without matched "
            "sets has the unmatched reading only")
    if matched and not on_sets:
        raise schema.SchemaError(
            f"matched=True, but no row belongs to a matched reading ({list(schema.MATCHED_ANALYSES)})")
    if matched and task_kind != schema.BINARY:
        raise schema.SchemaError("the matched reading is binary by construction (a case and its controls)")
    groups = _report_groups(rows, report_groups)
    excluded = _not_applicable(not_applicable, rungs, groups)
    # Over both readings, so a group touches its class even in a reading lacking its states
    # (whose cells then hold one class and are refused, rather than silently being everyone).
    class_of_state = dict(zip(rows["label_state"], rows["target"]))
    if any(m.prevalence_dependent for m in resolved.values()):
        named = [n for n, m in resolved.items() if m.prevalence_dependent]
        if representative is None:
            raise schema.SchemaError(
                f"prevalence-dependent metric(s) {named} are reported on a representative sample only, and "
                "the task names none: name one in the task spec ('representative': {\"column\": ..., "
                "\"values\": [...]}, or \"all\" when everyone scored is one)")
        unmatched = rows["analysis"] == "unmatched"
        if not everyone and not (unmatched & rows["representative"]).any():
            raise schema.SchemaError(
                f"prevalence-dependent metric(s) {named} are reported on the "
                "representative subsample only, and no unmatched row is representative")

    context = _Context(
        task_kind=task_kind, positive_class=positive_class, classes=classes,
        aggregation=aggregation, cut=cut, bootstrap_n=int(bootstrap_n), seed=int(seed),
        alpha=float(alpha), level=level, target_kind=target_kind)
    result_rows: list[dict] = []
    paired_rows: list[dict] = []
    undefined_draws: list[dict] = []
    closed_readings = {rung: set(names) for rung, names in (not_applicable_readings or {}).items()}
    unknown = sorted(set(closed_readings) - set(rungs))
    if unknown:
        raise schema.SchemaError(f"not_applicable_readings names rung(s) {unknown} with no scored row")
    unknown = sorted(set(unpaired) - set(rungs))
    if unknown:
        raise schema.SchemaError(f"unpaired names rung(s) {unknown} with no scored row")
    every_rung = rungs
    for reading in readings:
        part = rows[rows["analysis"] == reading]
        folds = sorted(set(part["fold"].astype(int).tolist()))
        rungs = [r for r in every_rung if reading not in closed_readings.get(r, ())]
        for rung in every_rung:
            if rung not in rungs:
                if (part["rung"] == rung).any():
                    raise schema.SchemaError(f"rung {rung!r} has rows of the {reading} reading, which is not "
                                             "applicable to it")
                result_rows.append(_count_row(rung, schema.FOLD_ALL, STRATUM_ALL, reading, NOT_APPLICABLE,
                                              float("nan"), 0, 0, 0, target_kind=target_kind))
        for rung in rungs:
            have = set(part.loc[part["rung"] == rung, "fold"].astype(int).tolist())
            if have != set(folds):
                raise schema.SchemaError(
                    f"rung {rung!r} has rows in fold(s) {sorted(have)} of the {reading} reading, which "
                    f"spans {folds}; a mean over folds needs every fold scored by every rung")
        result_rows += _unscored_rows(part, reading, rungs, folds, context)
        strata = _strata(part, reading, groups, class_of_state, representative_stratum=_column_form(representative))
        bar = tqdm(total=len(strata) * len(rungs), desc=f"evaluate · {reading}",
                   disable=not progress, leave=False)
        for name, mask in strata:
            # The prevalence-dependent metrics' one stratum: the representative subsample,
            # or, when everyone is representative ("all"), everyone.
            include_prev = reading == "unmatched" and name == prevalence_stratum(representative)
            chosen = {n: m for n, m in resolved.items() if include_prev or not m.prevalence_dependent}
            closed = {r for r in rungs if name in excluded.get(r, ())}
            applicable = [r for r in rungs if r not in closed]
            stratum_cells, dropped = _cells(part[mask], reading, name, applicable, folds, context)
            result_rows += dropped
            draws: dict = {}
            for rung in rungs:
                if rung in closed:
                    result_rows.append(_count_row(rung, schema.FOLD_ALL, name, reading, NOT_APPLICABLE,
                                                  float("nan"), 0, 0, 0, target_kind=target_kind))
                else:
                    result_rows += _rung_rows(stratum_cells, rung, folds, reading, name, chosen, context, draws,
                                              undefined_draws)
                bar.update(1)
            for rung_a, rung_b in itertools.combinations([r for r in applicable if r not in unpaired], 2):
                paired_rows += _paired_rows(
                    stratum_cells, rung_a, rung_b, folds, reading, name, chosen, context, draws)
        bar.close()

    result_rows += _seed_summary(result_rows, target_kind)
    for row in result_rows:
        row["role"], row["choice"] = _mark(row["rung"], marks)
    results, paired = _tables(result_rows, paired_rows, target_kind, analysis_id, task_set)
    results.attrs["undefined_draws"] = undefined_draws
    return results, paired


# --- set-up ----------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class _Context:
    task_kind: str
    positive_class: str | None
    classes: list[str]
    aggregation: str
    cut: dict
    bootstrap_n: int
    seed: int
    alpha: float
    level: str
    target_kind: str


def prevalence_stratum(representative: t.Any) -> str | None:
    """The one stratum a reading that depends on how common each class is may be made on (module docstring, *The
    strata*): ``representative`` where the task names a representative subsample by a split column, ``all`` where
    everyone scored is one (``"all"``), ``None`` where the task names none (a study that chose how many people to
    recruit in each class, whose share of each class is its own choice). The prevalence-dependent metrics are
    reported on it alone (:func:`evaluate`), and so is any other such reading (:func:`prevalence_rows`)."""
    if representative is None:
        return None
    return STRATUM_ALL if _representative_form(representative) else STRATUM_REPRESENTATIVE


def prevalence_rows(rows: pd.DataFrame, representative: t.Any) -> pd.DataFrame | None:
    """The scored rows of :func:`prevalence_stratum`: the people a reading that depends on how common each class is
    may be made on, such as a calibration curve (``analysis.curves.calibration_curve``), which compares predicted
    probabilities with the share of a class among the people read, as the Brier score does.

    Parameters
    ----------
    rows : pandas.DataFrame
        Scored rows of the unmatched reading (``models.schema.scored_row_columns``, as
        ``experiments.readers.scored_rows`` rebuilds them), their ``representative`` flag included.
    representative : None, object or "all"
        The task spec's ``representative`` form, as :func:`evaluate` takes it.

    Returns
    -------
    pandas.DataFrame or None
        Every row under ``"all"``; the rows flagged ``representative`` under the column form, as the
        ``representative`` stratum holds them; ``None`` where the task names no representative sample, or where no
        row is in it.
    """
    stratum = prevalence_stratum(representative)
    if stratum is None:
        return None
    if stratum == STRATUM_ALL:
        return rows
    mine = rows.loc[rows["representative"].to_numpy(dtype=bool)]
    return mine if len(mine) else None


def _column_form(representative: t.Any) -> bool:
    """Whether the task names a representative subsample by a split column: the one form with its own stratum."""
    return representative is not None and not _representative_form(representative)


def _representative_form(representative: t.Any) -> bool:
    """Whether the task's ``representative`` form is ``"all"``; any other string is refused."""
    if isinstance(representative, str):
        if representative != REPRESENTATIVE_ALL:
            raise schema.SchemaError(
                f"representative is None, a column form, or {REPRESENTATIVE_ALL!r}; got {representative!r}")
        return True
    return False


def check_asked(metrics: t.Sequence[str]) -> list[str]:
    """Refuse a list of metrics to report that names none, or names one twice; return it as a list.

    The rules every experiment's ``metrics.report`` keeps, whatever its kind: with no metric there is nothing to
    report (and nothing to print a result by), and a metric named twice is either computed once and recorded as if
    asked once, or twice over the same rows (``analysis.metrics.registry.check_named_once``, the piece a clustering's
    evaluator and a selection score keep too). :func:`check_metrics` applies them first;
    ``riseup.experiments.check_scoring`` applies them to every spec when it is loaded, a clustering's and a novelty
    experiment's included, whose other rules are their own.

    Raises
    ------
    SchemaError
        No metric, or a metric named twice, the list given in the message.
    """
    names = list(metrics)
    if not names:
        raise schema.SchemaError("no metric asked for")
    return registry.check_named_once(names)


def check_metrics(metrics: t.Sequence[str], task_kind: str, *, threshold_policy: t.Any, aggregation: str,
                  no_policy_because: str | None = None) -> None:
    """Refuse the metrics asked for where no scored row could make them right: the rules on names and policy.

    - At least one metric, none named twice (:func:`check_asked`).
    - :data:`MATCHED_CONCORDANCE` is never asked for: it is reported in every matched reading.
    - ``accuracy`` never without ``balanced_accuracy`` beside it: on unbalanced classes accuracy rewards
      predicting the larger class, and the balanced figure shows it.
    - A metric computed at a threshold (``Metric.needs_threshold``: recall, F1, ...) or an aggregation
      deciding by one (a majority vote) needs a ``threshold_policy``, which says where the cut-off comes
      from; without one the decision would be a hidden default.

    :func:`evaluate` applies them before it scores, and ``riseup.experiments.check_scoring`` before
    anything is fitted (``--dry-run`` included), so a spec breaking one never fits a round to be refused.

    Parameters
    ----------
    metrics : sequence of str
        The metrics to report, as the experiment's ``metrics.report`` names them.
    task_kind : str
        ``models.schema.TASK_KINDS``; each metric must apply to it (the registry's refusal).
    threshold_policy : mapping or None
        The experiment's threshold policy, as written (``analysis.thresholds.parse_policy``).
    aggregation : str
        The units' aggregation to a scoring key (``analysis.aggregate.AGGREGATORS``).
    no_policy_because : str, optional
        Why no threshold policy can be stated where these metrics are reported (an ``apply`` experiment's
        models each decide by their own kept rule): a metric needing a threshold is then refused with this
        reason, rather than asked for a policy.

    Raises
    ------
    SchemaError
        The rule broken, naming the metrics (``MetricError``, its subclass, for a metric the registry
        refuses).
    """
    names = check_asked(metrics)
    if MATCHED_CONCORDANCE in names:
        raise schema.SchemaError(
            f"{MATCHED_CONCORDANCE!r} is reported in every matched reading; it is not asked for")
    if "accuracy" in names and "balanced_accuracy" not in names:
        raise schema.SchemaError(
            "accuracy is never reported without balanced_accuracy beside it; name both")
    needs = [name for name in names if registry.get_metric(name, task_kind).needs_threshold]
    if aggregate_mod.get_aggregator(aggregation, task_kind).needs_threshold:
        needs.append(f"aggregation {aggregation!r}")
    if not needs or thresholds_mod.parse_policy(threshold_policy) is not None:
        return
    if no_policy_because is not None:
        raise schema.SchemaError(f"{needs} decide(s) at a threshold, and no threshold policy applies here: "
                                 f"{no_policy_because}")
    raise schema.SchemaError(
        f"a threshold metric or a majority vote was asked for with no threshold_policy ({needs}); state "
        f"one of {list(thresholds_mod.POLICIES)}")


def _resolve_metrics(rows: pd.DataFrame, metrics: t.Sequence[str], task_kind: str, *, threshold_policy: t.Any,
                     aggregation: str) -> dict:
    check_metrics(metrics, task_kind, threshold_policy=threshold_policy, aggregation=aggregation)
    names = list(metrics)
    out = {}
    for name in names:
        for kind in rows["output_kind"].unique():
            out[name] = registry.get_metric(name, task_kind, output_kind=str(kind))
    return out


def _report_groups(rows: pd.DataFrame, groups) -> dict[str, frozenset]:
    if not groups:
        return {}
    items = groups.items() if isinstance(groups, t.Mapping) else groups
    out: dict[str, frozenset] = {}
    for name, states in items:
        if name in _RESERVED_STRATA:
            raise schema.SchemaError(f"a report group may not be called {name!r}, a stratum's name")
        if name in out:
            raise schema.SchemaError(f"report group {name!r} is named twice")
        states = frozenset(states)
        if not states:
            raise schema.SchemaError(f"report group {name!r} names no state")
        out[name] = states
    pairs = rows[["label_state", "target"]].drop_duplicates()
    two = pairs["label_state"].duplicated(keep=False)
    if two.any():
        raise schema.SchemaError(
            f"label state(s) {sorted(pairs.loc[two, 'label_state'].unique())} belong to two classes")
    carried = set(pairs["label_state"])
    for name, states in out.items():
        if not states & carried:
            raise schema.SchemaError(
                f"report group {name!r} names state(s) {sorted(states)}, which no scored row "
                "carries; it would silently be the whole cohort")
    return out


def _not_applicable(mapping, rungs: list[str], groups: dict) -> dict[str, frozenset]:
    """``not_applicable`` checked: known rungs, report groups only."""
    if not mapping:
        return {}
    out: dict[str, frozenset] = {}
    for rung, strata in mapping.items():
        if rung not in rungs:
            raise schema.SchemaError(f"not_applicable names rung {rung!r}, which no scored row carries")
        strata = frozenset(strata)
        reserved = sorted(strata & set(_RESERVED_STRATA))
        if reserved:
            raise schema.SchemaError(
                f"not_applicable names {reserved} for rung {rung!r}; only a report group's stratum can be "
                "not applicable (its controls are a group chosen on other records)")
        unknown = sorted(strata - set(groups))
        if unknown:
            raise schema.SchemaError(f"not_applicable names {unknown} for rung {rung!r}, which are not report groups")
        out[rung] = strata
    return out


def _strata(part: pd.DataFrame, reading: str, groups: dict,
            groups_class_of: dict, *, representative_stratum: bool) -> list[tuple[str, np.ndarray]]:
    """Each stratum's name and row mask: ``all``; ``representative`` when the task names
    a subsample by a split column (``representative_stratum``) and any row is in it --
    under ``"all"`` it would repeat ``all``, and with no subsample there is none; and
    one per report group."""
    out = [(STRATUM_ALL, np.ones(len(part), dtype=bool))]
    representative = part["representative"].to_numpy(dtype=bool)
    if representative_stratum and representative.any():
        out.append((STRATUM_REPRESENTATIVE, representative))
    class_of = {**groups_class_of, **dict(zip(part["label_state"], part["target"]))}
    states = part["label_state"].to_numpy()
    targets = part["target"].to_numpy()
    for name, group in groups.items():
        touched = {class_of[s] for s in group if s in class_of}
        mask = np.isin(states, list(group)) | ~np.isin(targets, list(touched))
        out.append((name, mask))
    return out


# --- cells -----------------------------------------------------------------------


def _cells(rows: pd.DataFrame, reading: str, stratum: str, rungs, folds, ctx: _Context):
    """Person scores per (rung, fold), the matched drop rule applied; plus the dropped-set count rows."""
    threshold = ctx.cut if ctx.aggregation == "majority_vote" else None
    people = aggregate_mod.aggregate(rows, method=ctx.aggregation, level=ctx.level, threshold=threshold)
    cells: dict[tuple[str, int], _Cell] = {}
    dropped_rows: list[dict] = []
    for rung in rungs:
        totals = np.zeros(4, dtype=int)  # sets, people, cases, controls
        per_fold: dict[int, tuple] = {}
        for fold in folds:
            sub = people[(people["rung"] == rung) & (people["fold"].astype(int) == fold)]
            keys, y, s = selection.person_arrays(
                sub, task_kind=ctx.task_kind, positive_class=ctx.positive_class, classes=ctx.classes,
                level=ctx.level)
            persons = keys[schema.CV_GROUP_KEY].to_numpy(dtype=object)
            sets = case = None
            if reading in schema.MATCHED_ANALYSES:
                sets = keys["set_id"].to_numpy(dtype="int64")
                case = (keys["role"] == "case").to_numpy()
                if not np.array_equal(case, y == 1):
                    raise schema.SchemaError(
                        "matched rows: a member's role disagrees with its target (a case is the "
                        "positive class)")
            if ctx.aggregation == "majority_vote":
                threshold = aggregate_mod.MAJORITY
            else:
                threshold = ctx.cut.get((rung, fold))
            keytuple = _cell_keys(keys, persons, ctx.level)
            cell = _Cell(keytuple, persons, sets, case, y, s, threshold)
            if reading in schema.MATCHED_ANALYSES:
                cell, lost = _drop_incomplete_sets(cell, rows, rung, fold)
                per_fold[fold] = lost
                totals += np.array(lost)
            cells[(rung, fold)] = cell
        if reading in schema.MATCHED_ANALYSES:
            for fold, lost in [*per_fold.items(), (schema.FOLD_ALL, tuple(totals))]:
                dropped_rows.append(_count_row(rung, fold, stratum, reading, N_SETS_DROPPED, *lost,
                                               target_kind=ctx.target_kind))
    return cells, dropped_rows


def _cell_keys(keys: pd.DataFrame, persons: np.ndarray, level: str) -> tuple:
    """Each score's identity in a cell: (set, participant), plus the session at ``session``.

    At ``participant`` exactly the tuples the cells have always carried, so the
    bootstrap's seeds (drawn on them) are unchanged.
    """
    sets = (keys["set_id"].fillna(-1).astype("int64").tolist() if "set_id" in keys.columns
            else [-1] * len(persons))
    rest = [c for c in schema.scoring_key(level) if c != schema.CV_GROUP_KEY]
    columns = [sets, persons.tolist(), *[keys[c].astype(object).tolist() for c in rest]]
    return tuple(zip(*columns))


def _drop_incomplete_sets(cell: _Cell, rows: pd.DataFrame, rung: str, fold: int):
    """Keep the sets with a scored case and at least one scored control; count the rest.

    A set may lose every row of a member (unscorable), so the sets a fold
    *should* hold are read from the rows, not from the scores.
    """
    keep = np.zeros(len(cell.y), dtype=bool)
    complete = set()
    for set_id in np.unique(cell.sets):
        here = cell.sets == set_id
        if cell.case[here].any() and (~cell.case[here]).any():
            complete.add(int(set_id))
            keep |= here
    mine = rows[(rows["rung"] == rung) & (rows["fold"].astype(int) == fold)]
    expected = mine.drop_duplicates(["set_id", "participant_id"])
    lost = expected[~expected["set_id"].astype("int64").isin(complete)]
    n_sets = int(lost["set_id"].nunique())
    n_people = int(lost["participant_id"].nunique())
    n_cases = int(lost.loc[lost["role"] == "case", "participant_id"].nunique())
    n_controls = int(lost.loc[lost["role"] == "control", "participant_id"].nunique())
    return cell.take(keep), (n_sets, n_people, n_cases, n_controls)


def _people_by_class(persons: np.ndarray, y: np.ndarray, positive: int | None,
                     n_classes: int) -> tuple[int, int, int]:
    """(n_participants, n_positive, n_negative): distinct people, each count computed, none subtracted.

    ``positive`` is the class index counted as positive; ``None`` (a
    macro-averaged multiclass metric) takes the class with the fewest people
    (the first on a tie), so the floor is held on the smallest group a number
    describes. A person is counted in every class one of their scores holds:
    at ``session`` level the positive and negative counts may overlap.
    """
    people = pd.Series(persons, dtype=object)
    n = int(people.nunique())
    if positive is None:
        sizes = [int(people[y == k].nunique()) for k in range(n_classes)]
        positive = int(np.argmin(sizes))
    pos = int(people[y == positive].nunique())
    neg = int(people[y != positive].nunique())
    return n, pos, neg


def _counts(cell: _Cell, metric: registry.Metric | None, ctx: _Context) -> tuple[int, int, int]:
    """(n_participants, n_positive, n_negative): distinct people, for the floor (:func:`_people_by_class`)."""
    if ctx.task_kind == schema.BINARY:
        positive = 1
    elif metric is not None and metric.one_vs_rest is not None:
        positive = ctx.classes.index(metric.one_vs_rest)
    else:
        positive = None
    return _people_by_class(cell.persons, cell.y, positive, len(ctx.classes))


# --- computing -------------------------------------------------------------------


def _arrays(cell: _Cell, metric: registry.Metric, ctx: _Context):
    if metric.one_vs_rest is not None:
        if metric.one_vs_rest not in ctx.classes:
            raise schema.SchemaError(
                f"{metric.name!r} names class {metric.one_vs_rest!r}, which is not among {ctx.classes}")
        k = ctx.classes.index(metric.one_vs_rest)
        return (cell.y == k).astype(int), cell.s[:, k]
    return cell.y, cell.s


def _has_classes(cell: _Cell, metric: registry.Metric | None, ctx: _Context) -> bool:
    """Whether the cell holds every class the metric compares."""
    present = set(np.unique(cell.y).tolist())
    if metric is not None and metric.one_vs_rest is not None:
        return ctx.classes.index(metric.one_vs_rest) in present and len(present) >= 2
    needed = set(range(len(ctx.classes))) if ctx.task_kind == schema.MULTICLASS else {0, 1}
    return needed <= present


def _check_classes(cell: _Cell, metric: registry.Metric | None, ctx: _Context, where: str) -> None:
    """Refuse a cell missing a class -- in the ``all`` stratum, the headline."""
    if not _has_classes(cell, metric, ctx):
        present = set(np.unique(cell.y).tolist())
        raise schema.SchemaError(
            f"{where} holds {len(present)} class(es) of {len(ctx.classes)}; a person-level metric "
            "needs people of every class in every fold. Drop the stratum or the report group, or "
            "check the units")


def _metric_value(metric: registry.Metric, cell: _Cell, ctx: _Context, weights=None) -> float:
    y, s = _arrays(cell, metric, ctx)
    if weights is not None:
        keep = weights > 0
        y, s, weights = y[keep], s[keep], weights[keep]
    try:
        return metric.fn(y, s, sample_weight=weights, threshold=cell.threshold)
    except ValueError:
        return float("nan")


def _person_weights(cell: _Cell, reading: str, stratum: str, fold: int, ctx: _Context) -> np.ndarray:
    """The cell's draws: people resampled within the strata of the classes each holds."""
    rng = bootstrap.draw_seed(ctx.seed, "people", reading, stratum, fold, cell.keys)
    strata = bootstrap.cluster_strata(cell.persons, cell.y, target_kind=ctx.target_kind)
    return bootstrap.stratified_cluster_weights(cell.persons, strata, ctx.bootstrap_n, rng)


def _person_varies(cell: _Cell, ctx: _Context) -> bool:
    """Whether a draw of :func:`_person_weights` can differ from the cell itself (``bootstrap.can_vary``)."""
    strata = bootstrap.cluster_strata(cell.persons, cell.y, target_kind=ctx.target_kind)
    return bootstrap.can_vary(cell.persons, strata)


def _set_concordance(cell: _Cell) -> tuple[np.ndarray, np.ndarray]:
    """(set ids, within-set AUROC per set): the matched-pairs concordance, ties counting one half."""
    from sklearn.metrics import roc_auc_score

    ids = np.unique(cell.sets)
    values = np.array([roc_auc_score(cell.y[cell.sets == i], cell.s[cell.sets == i]) for i in ids])
    return ids, values


def _draws_for(metric_name: str, cell: _Cell, rung: str, reading: str, stratum: str, fold: int,
               metric: registry.Metric | None, ctx: _Context, cache: dict) -> tuple[float, np.ndarray, bool]:
    """(estimate, bootstrap draws, whether a draw can vary) for one cell, cached on its rows so paired reuse is
    free."""
    key = (rung, metric_name, fold, cell.keys)
    if key in cache:
        return cache[key]
    b = ctx.bootstrap_n
    if metric_name == MATCHED_CONCORDANCE:
        ids, values = _set_concordance(cell)
        estimate = float(values.mean())
        varies = bootstrap.can_vary(ids)
        if b:
            rng = bootstrap.draw_seed(ctx.seed, "sets", reading, stratum, fold, tuple(ids.tolist()))
            w = bootstrap.cluster_weights(ids, b, rng)
            draws = (w @ values) / w.sum(axis=1)
        else:
            draws = np.empty(0)
    else:
        estimate = _metric_value(metric, cell, ctx)
        varies = _person_varies(cell, ctx)
        if b:
            weights = _person_weights(cell, reading, stratum, fold, ctx)
            draws = np.array([_metric_value(metric, cell, ctx, weights[i]) for i in range(b)])
        else:
            draws = np.empty(0)
    cache[key] = (estimate, draws, varies)
    return cache[key]


def _summarise(per_fold: dict, ctx: _Context) -> dict:
    """Per-fold (estimate, interval) and the mean over folds with its interval, from ``(estimate, draws, varies)``
    per fold: a fold whose draws cannot vary has NaN bounds, and the mean has them only where no fold can vary
    (``bootstrap.can_vary``). The mean and its interval are ``bootstrap.mean_of_rounds``'."""
    nan = float("nan")
    out = {}
    for fold, (estimate, draws, varies) in per_fold.items():
        out[str(fold)] = (estimate, *(bootstrap.percentile_interval(draws, ctx.alpha) if varies else (nan, nan)))
    folds = list(per_fold.values())
    out[schema.FOLD_ALL] = bootstrap.mean_of_rounds(
        [e for e, _, _ in folds], [d if ctx.bootstrap_n else np.empty(0) for _, d, _ in folds],
        [v for _, _, v in folds], ctx.alpha)
    return out


def _metric_items(chosen: dict, reading: str):
    items = [(name, metric) for name, metric in chosen.items()]
    if reading in schema.MATCHED_ANALYSES:
        items.append((MATCHED_CONCORDANCE, None))
    return items


def _one_class_folds(cells, rungs, folds, metric, ctx) -> list[int]:
    """The folds in which any of ``rungs``' cells lacks a class the metric compares."""
    return [f for f in folds if not all(_has_classes(cells[(r, f)], metric, ctx) for r in rungs)]


def _rung_rows(cells, rung, folds, reading, stratum, chosen, ctx, cache, undefined_draws) -> list[dict]:
    """A rung's rows in one (reading, stratum).

    In the ``all`` stratum a fold missing a class is refused: the headline must
    not be a mean over fewer folds. In a breakdown stratum (``representative``,
    a report group) the metric is **not reported** for that rung -- no fold
    values, no mean, no interval -- and one ``n_folds_one_class`` row says how
    many folds lacked a class, so a small group of controls cannot stop the headline
    and its absence is still visible. A metric undefined in some fold (its
    function raised: precision with nobody decided positive) is not reported
    either, in every stratum, and one ``<metric>:n_folds_undefined`` row counts
    those folds; a draw on which it is undefined is counted in
    ``undefined_draws`` (module docstring).
    """
    out = []
    short: set[int] = set()
    for name, metric in _metric_items(chosen, reading):
        if stratum != STRATUM_ALL:
            bad = _one_class_folds(cells, [rung], folds, metric, ctx)
            if bad:
                short |= set(bad)
                continue
        per_fold, counts, undefined = {}, {}, []
        for fold in folds:
            cell = cells[(rung, fold)]
            _check_classes(cell, metric, ctx, f"rung {rung!r}, {reading} reading, stratum {stratum!r}, fold {fold}")
            estimate, draws, varies = _draws_for(name, cell, rung, reading, stratum, fold, metric, ctx, cache)
            if not np.isfinite(estimate):
                undefined.append(fold)
                continue
            per_fold[fold] = (estimate, draws, varies)
            counts[str(fold)] = _counts(cell, metric, ctx)
            _count_undefined_draws(undefined_draws, draws, rung=rung, analysis=reading, fold=str(fold),
                                   stratum=stratum, metric=name)
        if undefined:
            n, pos, neg = np.sum([_counts(cells[(rung, f)], metric, ctx) for f in folds], axis=0).tolist()
            out.append(_count_row(rung, schema.FOLD_ALL, stratum, reading, undefined_metric(name),
                                  len(undefined), n, pos, neg, target_kind=ctx.target_kind))
            continue
        counts[schema.FOLD_ALL] = tuple(np.sum(list(counts.values()), axis=0).tolist())
        if ctx.bootstrap_n:
            mean_draws = np.mean(np.vstack([d for _, d, _ in per_fold.values()]), axis=0)
            _count_undefined_draws(undefined_draws, mean_draws, rung=rung, analysis=reading, fold=schema.FOLD_ALL,
                                   stratum=stratum, metric=name)
        for fold, (value, low, high) in _summarise(per_fold, ctx).items():
            out.append(_row(rung=rung, fold=fold, stratum=stratum, analysis=reading, metric=name,
                            value=value, ci_low=low, ci_high=high, counts=counts[fold], target_kind=ctx.target_kind))
    if short:
        n, pos, neg = np.sum([_counts(cells[(rung, f)], None, ctx) for f in folds], axis=0).tolist()
        out.append(_count_row(rung, schema.FOLD_ALL, stratum, reading, N_FOLDS_ONE_CLASS,
                              len(short), n, pos, neg, target_kind=ctx.target_kind))
    return out


def _common(cell_a: _Cell, cell_b: _Cell, matched: bool) -> tuple[_Cell, _Cell]:
    """Both cells restricted to the (set, person) keys both score -- and, matched, to complete sets."""
    shared = set(cell_a.keys) & set(cell_b.keys)
    a = cell_a.take(np.array([k in shared for k in cell_a.keys], dtype=bool))
    b = cell_b.take(np.array([k in shared for k in cell_b.keys], dtype=bool))
    if matched and len(a.y):
        keep = np.zeros(len(a.y), dtype=bool)
        for set_id in np.unique(a.sets):
            here = a.sets == set_id
            if a.case[here].any() and (~a.case[here]).any():
                keep |= here
        a, b = a.take(keep), b.take(keep)
    return a, b


def _paired_rows(cells, rung_a, rung_b, folds, reading, stratum, chosen, ctx, cache) -> list[dict]:
    """A pair's differences in one (reading, stratum), on the people both rungs score.

    A metric the people both score cannot be computed on in some fold -- they
    hold one class there, because the two rungs failed to score different
    people of the other, or a breakdown stratum is short of a class -- is
    **not reported** for the pair, in every stratum, ``all`` included, and one
    ``n_folds_one_class`` row counts the folds that lacked a class, as
    :func:`_rung_rows` does for a rung's breakdown. Which people a model fails
    to score is known only after fitting, so the pair's gap is counted, never
    refused; a rung's own headline missing a class is still refused, by
    :func:`_rung_rows`, before any pair is formed. A metric undefined for
    either rung in some fold (its function raised) is not reported for the
    pair either, and one ``<metric>:n_folds_undefined`` row counts those
    folds, as :func:`_rung_rows` counts a rung's.
    """
    out = []
    commons = {f: _common(cells[(rung_a, f)], cells[(rung_b, f)], reading in schema.MATCHED_ANALYSES)
               for f in folds}
    for fold, (a, b) in commons.items():
        # Before any class check: a pair on different targets is refused, never counted as one-class.
        if a.keys != b.keys or not np.array_equal(a.y, b.y):
            raise schema.SchemaError(
                f"rungs {rung_a!r} and {rung_b!r} together, {reading} reading, stratum {stratum!r}, fold {fold} "
                "score the same people under different targets: a paired difference compares rungs scored on "
                "the same targets (a permutation control is passed as unpaired)")
    short: set[int] = set()
    for name, metric in _metric_items(chosen, reading):
        bad = [fold for fold, (a, _) in commons.items() if not _has_classes(a, metric, ctx)]
        if bad:
            short |= set(bad)
            continue
        per_fold, counts, undefined = {}, {}, []
        for fold in folds:
            a, b = commons[fold]
            # The same keys give the same resampled people (or sets) for both.
            est_a, draws_a, varies_a = _draws_for(name, a, rung_a, reading, stratum, fold, metric, ctx, cache)
            est_b, draws_b, varies_b = _draws_for(name, b, rung_b, reading, stratum, fold, metric, ctx, cache)
            if not (np.isfinite(est_a) and np.isfinite(est_b)):
                undefined.append(fold)
                continue
            # Second minus first, as compare.compare; the same people, so both vary or neither does.
            per_fold[fold] = (est_b - est_a, draws_b - draws_a, varies_a and varies_b)
            counts[str(fold)] = _counts(a, metric, ctx)
        if undefined:
            totals = tuple(np.sum([_counts(commons[f][0], metric, ctx) for f in folds], axis=0).tolist())
            out.append(_row(rung_a=rung_a, rung_b=rung_b, fold=schema.FOLD_ALL, stratum=stratum, analysis=reading,
                            metric=undefined_metric(name), value=float(len(undefined)), ci_low=float("nan"),
                            ci_high=float("nan"), counts=totals, target_kind=ctx.target_kind))
            continue
        counts[schema.FOLD_ALL] = tuple(np.sum(list(counts.values()), axis=0).tolist())
        for fold, (value, low, high) in _summarise(per_fold, ctx).items():
            out.append(_row(rung_a=rung_a, rung_b=rung_b, fold=fold, stratum=stratum, analysis=reading,
                            metric=name, value=value, ci_low=low, ci_high=high, counts=counts[fold],
                            target_kind=ctx.target_kind))
    if short:
        counts = tuple(np.sum([_counts(commons[f][0], None, ctx) for f in folds], axis=0).tolist())
        out.append(_row(rung_a=rung_a, rung_b=rung_b, fold=schema.FOLD_ALL, stratum=stratum, analysis=reading,
                        metric=N_FOLDS_ONE_CLASS, value=float(len(short)), ci_low=float("nan"),
                        ci_high=float("nan"), counts=counts, target_kind=ctx.target_kind))
    return out


# --- count and summary rows ----------------------------------------------------------


def _row(*, counts, target_kind: str, **fields) -> dict:
    """A results or paired row: ``fields`` and its people counts, ``counts`` in the order of the kind's
    ``models.schema.result_count_columns`` (three for classes, the people alone for a value)."""
    names = schema.result_count_columns(target_kind)
    return {**fields, **{name: int(count) for name, count in zip(names, counts, strict=True)}}


def _count_row(rung, fold, stratum, reading, metric, value, *counts, target_kind: str) -> dict:
    return _row(rung=rung, fold=str(fold), stratum=stratum, analysis=reading, metric=metric,
                value=float(value), ci_low=float("nan"), ci_high=float("nan"), counts=counts,
                target_kind=target_kind)


def _unscored_rows(part, reading, rungs, folds, ctx: _Context) -> list[dict]:
    """Per (rung, fold), the people with a scoring-key group that has rows but no scorable one.

    Groups by ``aggregate.aggregation_key(level)`` and counts distinct people per
    class by :func:`_people_by_class` (binary: the positive class; multiclass:
    the smallest class), the counts every result row carries.
    """
    lost = aggregate_mod.unscored(part, level=ctx.level)
    index = {c: i for i, c in enumerate(ctx.classes)}
    positive = 1 if ctx.task_kind == schema.BINARY else None
    out = []
    for rung in rungs:
        mine = lost[lost["rung"] == rung]
        totals = np.zeros(3, dtype=int)
        for fold in folds:
            here = mine[mine["fold"].astype(int) == fold]
            if ctx.task_kind == schema.BINARY:
                y = (here["target"] == ctx.positive_class).to_numpy(dtype=int)
            else:
                y = here["target"].map(index).to_numpy()
            counts = _people_by_class(here[schema.CV_GROUP_KEY].to_numpy(dtype=object), y, positive,
                                      len(ctx.classes))
            totals += counts
            out.append(_count_row(rung, fold, STRATUM_ALL, reading, N_UNSCORED, counts[0], *counts,
                                  target_kind=ctx.target_kind))
        out.append(_count_row(rung, schema.FOLD_ALL, STRATUM_ALL, reading, N_UNSCORED, totals[0], *totals,
                              target_kind=ctx.target_kind))
    return out


def _seed_summary(result_rows: list[dict], target_kind: str) -> list[dict]:
    """For rungs ``<base>@seed<k>`` (two or more seeds): the mean over seeds and its spread.

    One row per (base, stratum, reading, metric) at ``fold == "all"``: rung
    ``<base>@seeds`` with the mean of the seeds' summaries (no interval: the
    seeds' spread is not a confidence interval), and metric
    ``<metric>:seed_sd`` with their standard deviation. Each of the kind's
    counts (``models.schema.result_count_columns``) is the smallest over seeds.
    """
    frame = pd.DataFrame([r for r in result_rows if r["fold"] == schema.FOLD_ALL
                          and not is_count_row(r["metric"]) and r["metric"] != NOT_APPLICABLE])
    if frame.empty:
        return []
    found = frame["rung"].str.extract(SEED_RUNG)
    frame = frame.assign(base=found["base"]).dropna(subset=["base"])
    out = []
    for (base, stratum, reading, metric), group in frame.groupby(
            ["base", "stratum", "analysis", "metric"], sort=True):
        if group["rung"].nunique() < 2:
            continue
        counts = tuple(int(group[c].min()) for c in schema.result_count_columns(target_kind))
        common = dict(rung=f"{base}{SEED_SUMMARY_SUFFIX}", fold=schema.FOLD_ALL, stratum=stratum,
                      analysis=reading, ci_low=float("nan"), ci_high=float("nan"), counts=counts,
                      target_kind=target_kind)
        out.append(_row(metric=metric, value=float(group["value"].mean()), **common))
        out.append(_row(metric=f"{metric}{SEED_SD_SUFFIX}", value=float(group["value"].std(ddof=1)),
                        **common))
    return out


#: The mark of a row scored outside an experiment's choice (``evaluate`` without ``marks``).
UNMARKED: str = "unmarked"


def _mark(rung: str, marks: t.Mapping[str, tuple[str, str]] | None) -> tuple[str, str]:
    """A row's ``(role, choice)``: its rung's in ``marks``, a replicate's or seed summary's its base's."""
    if marks is None:
        return UNMARKED, UNMARKED
    if rung in marks:
        return tuple(marks[rung])
    found = SEED_RUNG.match(rung)
    base = found["base"] if found else (rung[: -len(SEED_SUMMARY_SUFFIX)] if rung.endswith(SEED_SUMMARY_SUFFIX)
                                        else None)
    if base is not None and base in marks:
        return tuple(marks[base])
    raise schema.SchemaError(f"marks names no (role, choice) for rung {rung!r}: every rung of leaderboard (b) is marked")


def _frame(records: list[dict], columns: list[str], dtypes: dict, analysis_id: str) -> pd.DataFrame:
    frame = pd.DataFrame(records, columns=[c for c in columns if c != "analysis_id"])
    frame.insert(0, "analysis_id", analysis_id)
    return frame[columns].astype(dtypes).reset_index(drop=True)


def _tables(result_rows: list[dict], paired_rows: list[dict], target_kind: str, analysis_id: str | None,
            task_set: str | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The results and paired tables in ``target_kind``'s columns (``models.schema.experiment_result_columns``,
    ``paired_columns``), stamped and gated with that kind."""
    stamp = analysis_id or PENDING_ANALYSIS_ID
    results = _frame(result_rows, schema.experiment_result_columns(target_kind),
                     schema.experiment_result_dtypes(target_kind), stamp)
    paired = _frame(paired_rows, schema.paired_columns(target_kind), schema.paired_dtypes(target_kind), stamp)
    for table in (results, paired):
        table["task_set"] = pd.array([task_set] * len(table), dtype="string")
    schema.assert_experiment_results(results, target_kind=target_kind)
    schema.assert_paired(paired, target_kind=target_kind)
    return results, paired


# --- a value task (a regression): the second evaluator ------------------------------------

#: What a value task's record says where a spread-dependent metric (``Metric.spread_dependent``: R², skill) is
#: reported on everyone because the task names no representative subsample.
SPREAD_NOTE: str = ("{metrics} depend on the spread of the target among the people scored, and the task names no "
                    "representative sample: they are reported on everyone scored, so they describe this cohort's "
                    "spread, not a population's")


#: What a value task's record says when the task names a representative subsample by a split column and none of
#: the people scored is in it: the spread-dependent metrics are then reported on everyone.
EMPTY_REPRESENTATIVE_NOTE: str = ("the task names a representative subsample, and none of the people scored here is "
                                  "in it: {metrics} are reported on everyone scored, so they describe this cohort's "
                                  "spread, not a population's")


def _evaluate_values(rows: pd.DataFrame, *, level: str, representative: t.Any, metrics: t.Sequence[str],
                     bootstrap_n: int, seed: int, aggregation: str, alpha: float, analysis_id: str | None,
                     progress: bool, task_set: str | None, unpaired: t.Collection[str],
                     marks: t.Mapping[str, tuple[str, str]] | None,
                     reference_rungs: t.Mapping[str, str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """:func:`evaluate` for a value task: one score per scoring key, a metric per fold, the mean, the pairs.

    The rules, by what differs from the classes form:

    - **One score per scoring key**: the aggregator of the task's kind
      (``mean_value``, the visit's mean) over its units; ``y`` its
      ``target_value``, ``s`` its score.
    - **The bootstrap resamples people within each fold, unstratified**
      (``bootstrap.cluster_strata`` gives a value one stratum).
    - **Strata**: ``all``, and ``representative`` when the task names a
      subsample by a split column. A **spread-dependent** metric
      (``Metric.spread_dependent``: R², skill) is reported on the
      representative subsample where the task names one and someone scored is
      in it, and otherwise on everyone, with :data:`SPREAD_NOTE` (or
      :data:`EMPTY_REPRESENTATIVE_NOTE`) in ``results.attrs["notes"]``.
    - **A reference metric** (``Metric.reference_model``: skill against
      ``dummy_mean``) reads the reference rung's scores on the people both
      score, under the same draws (``reference_rungs``); a rung of which the
      reference scores nobody in some fold has it undefined there.
    - **An undefined metric** (a ``ValueError`` from its function: R² on a fold
      whose values do not vary, the calibration slope of a constant
      prediction) writes no value for the rung in that stratum and a count row
      ``<metric>:n_folds_undefined`` (:func:`undefined_metric`) instead,
      never failing the gate; a bootstrap draw on which it is undefined is
      dropped from the interval and counted in ``results.attrs["undefined_draws"]``.
    - **Counts**: a number has no class, so the rows carry
      ``n_participants`` alone, the tables' value form
      (``models.schema.experiment_result_columns("value")``,
      ``paired_columns("value")``), and an export floor reads the people.
    """
    schema.assert_scored_rows(rows, level=level, target_kind="value")
    if rows.empty:
        raise schema.SchemaError("no scored rows to evaluate")
    stray = sorted(set(rows["analysis"]) - {"unmatched"})
    if stray:
        raise schema.SchemaError(f"a value task has the unmatched reading only; rows of {stray} were given")
    everyone = _representative_form(representative)
    aggregate_mod.get_aggregator(aggregation, schema.REGRESSION)
    # A value task takes no threshold policy (evaluate refuses one).
    resolved = _resolve_metrics(rows, metrics, schema.REGRESSION, threshold_policy=None, aggregation=aggregation)
    rungs = list(dict.fromkeys(rows["rung"].tolist()))
    unknown = sorted(set(unpaired) - set(rungs))
    if unknown:
        raise schema.SchemaError(f"unpaired names rung(s) {unknown} with no scored row")
    for name, metric in resolved.items():
        model = metric.reference_model
        if model is not None and reference_rungs.get(model) not in rungs:
            raise schema.SchemaError(
                f"metric {name!r} is read against the {model!r} rung's predictions, and the rows hold no such rung "
                f"(reference_rungs: {dict(reference_rungs)})")
    folds = sorted(set(rows["fold"].astype(int).tolist()))
    for rung in rungs:
        have = set(rows.loc[rows["rung"] == rung, "fold"].astype(int).tolist())
        if have != set(folds):
            raise schema.SchemaError(
                f"rung {rung!r} has rows in fold(s) {sorted(have)}, and the reading spans {folds}; a mean over folds "
                "needs every fold scored by every rung")
    context = _Context(task_kind=schema.REGRESSION, positive_class=None, classes=[], aggregation=aggregation,
                       cut={}, bootstrap_n=int(bootstrap_n), seed=int(seed), alpha=float(alpha), level=level,
                       target_kind="value")
    spread = [n for n, m in resolved.items() if m.spread_dependent]
    flagged = rows["representative"].to_numpy(dtype=bool)
    # The representative subsample is a stratum only when the task names one by a column and someone scored is
    # in it; otherwise the spread-dependent metrics are reported on everyone, with a note saying so.
    column_form = _column_form(representative) and bool(flagged.any())
    strata = [(STRATUM_ALL, np.ones(len(rows), dtype=bool))]
    if column_form:
        strata.append((STRATUM_REPRESENTATIVE, flagged))
    notes: list[str] = []
    if spread and _column_form(representative) and not column_form:
        notes.append(EMPTY_REPRESENTATIVE_NOTE.format(metrics=spread))
    elif spread and not column_form and not everyone:
        notes.append(SPREAD_NOTE.format(metrics=spread))
    undefined_draws: list[dict] = []
    result_rows = _value_unscored_rows(rows, rungs, folds, context)
    paired_rows: list[dict] = []
    bar = tqdm(total=len(strata) * len(rungs), desc="evaluate · unmatched", disable=not progress, leave=False)
    for name, mask in strata:
        # Spread-dependent metrics on the representative subsample where the task names one by a column,
        # else on everyone.
        chosen = {n: m for n, m in resolved.items()
                  if not m.spread_dependent or name == (
                      STRATUM_REPRESENTATIVE if column_form else STRATUM_ALL)}
        cells = _value_cells(rows[mask], rungs, folds, context)
        cache: dict = {}
        for rung in rungs:
            result_rows += _value_rung_rows(cells, rung, folds, name, chosen, context, cache, reference_rungs,
                                            undefined_draws)
            bar.update(1)
        for rung_a, rung_b in itertools.combinations([r for r in rungs if r not in unpaired], 2):
            paired_rows += _value_paired_rows(cells, rung_a, rung_b, folds, name, chosen, context, cache,
                                              reference_rungs, undefined_draws)
    bar.close()
    result_rows += _seed_summary(result_rows, "value")
    for row in result_rows:
        row["role"], row["choice"] = _mark(row["rung"], marks)
    results, paired = _tables(result_rows, paired_rows, "value", analysis_id, task_set)
    results.attrs["notes"] = notes
    results.attrs["undefined_draws"] = undefined_draws
    return results, paired


def _value_cells(rows: pd.DataFrame, rungs, folds, ctx: _Context) -> dict[tuple[str, int], _Cell]:
    """One score per scoring key per (rung, fold), sorted on its key: ``y`` the value, ``s`` the score."""
    people = aggregate_mod.aggregate(rows, method=ctx.aggregation, level=ctx.level)
    cells: dict[tuple[str, int], _Cell] = {}
    for rung in rungs:
        for fold in folds:
            here = (people["rung"] == rung).to_numpy(dtype=bool) & (people["fold"].astype(int) == fold).to_numpy(
                dtype=bool)
            mine = rows.loc[(rows["rung"] == rung).to_numpy(dtype=bool)
                            & (rows["fold"].astype(int) == fold).to_numpy(dtype=bool)]
            keys, y, s = selection.value_arrays(people.loc[here], mine, level=ctx.level)
            persons = keys[schema.CV_GROUP_KEY].to_numpy(dtype=object)
            cells[(rung, fold)] = _Cell(_cell_keys(keys, persons, ctx.level), persons, None, None, y, s, None)
    return cells


def _aligned(*cells: _Cell) -> tuple[_Cell, ...]:
    """Every cell restricted to the scoring keys all of them score, in the first cell's (sorted) order."""
    shared = set(cells[0].keys)
    for cell in cells[1:]:
        shared &= set(cell.keys)
    return tuple(cell.take(np.array([k in shared for k in cell.keys], dtype=bool)) for cell in cells)


def _value_metric(metric: registry.Metric, cell: _Cell, reference: _Cell | None, weights=None) -> float:
    """The metric on a value cell (and its reference cell, aligned), ``NaN`` where it is undefined."""
    y, s = cell.y, cell.s
    ref = None if reference is None else reference.s
    if weights is not None:
        keep = weights > 0
        y, s, weights = y[keep], s[keep], weights[keep]
        ref = None if ref is None else ref[keep]
    kwargs = {"y_reference": ref} if reference is not None else {}
    try:
        return float(metric.fn(y, s, sample_weight=weights, **kwargs))
    except ValueError:
        return float("nan")


def _value_draws(name: str, metric: registry.Metric, cell: _Cell, reference: _Cell | None, rung: str, stratum: str,
                 fold: int, ctx: _Context, cache: dict) -> tuple[float, np.ndarray, bool]:
    """(estimate, bootstrap draws, whether a draw can vary) for one value cell, cached on its keys so a pair's reuse
    is free."""
    key = (rung, name, fold, cell.keys)
    if key in cache:
        return cache[key]
    estimate = _metric_value_or_nan(metric, cell, reference)
    if ctx.bootstrap_n:
        weights = _person_weights(cell, "unmatched", stratum, fold, ctx)
        draws = np.array([_value_metric(metric, cell, reference, weights[i]) for i in range(ctx.bootstrap_n)])
    else:
        draws = np.empty(0)
    cache[key] = (estimate, draws, _person_varies(cell, ctx))
    return cache[key]


def _metric_value_or_nan(metric: registry.Metric, cell: _Cell, reference: _Cell | None) -> float:
    if not len(cell.y):
        return float("nan")
    return _value_metric(metric, cell, reference)


def _reference_of(metric: registry.Metric, cells, fold: int, reference_rungs: t.Mapping[str, str]) -> _Cell | None:
    model = metric.reference_model
    return None if model is None else cells[(reference_rungs[model], fold)]


def _value_counts(cell: _Cell) -> tuple[int]:
    """``(n_participants,)`` of a value cell, its distinct people: a value row's one count
    (``models.schema.result_count_columns("value")``)."""
    return (int(pd.Series(cell.persons, dtype=object).nunique()),)


def _value_rung_rows(cells, rung, folds, stratum, chosen, ctx, cache, reference_rungs, undefined_draws) -> list[dict]:
    """A rung's rows in one stratum: each metric per fold and their mean, or its undefined-folds count."""
    out = []
    for name, metric in chosen.items():
        per_fold, counts, undefined = {}, {}, []
        for fold in folds:
            cell = cells[(rung, fold)]
            reference = _reference_of(metric, cells, fold, reference_rungs)
            if reference is not None:
                cell, reference = _aligned(cell, reference)
            estimate, draws, varies = _value_draws(name, metric, cell, reference, rung, stratum, fold, ctx, cache)
            if not np.isfinite(estimate):
                undefined.append(fold)
                continue
            per_fold[fold] = (estimate, draws, varies)
            counts[str(fold)] = _value_counts(cell)
            _count_undefined_draws(undefined_draws, draws, rung=rung, fold=str(fold), stratum=stratum, metric=name)
        if undefined:
            totals = tuple(np.sum([_value_counts(cells[(rung, f)]) for f in folds], axis=0).tolist())
            out.append(_count_row(rung, schema.FOLD_ALL, stratum, "unmatched", undefined_metric(name),
                                  len(undefined), *totals, target_kind=ctx.target_kind))
            continue
        counts[schema.FOLD_ALL] = tuple(np.sum(list(counts.values()), axis=0).tolist())
        summary = _summarise(per_fold, ctx)
        if ctx.bootstrap_n:
            mean_draws = np.mean(np.vstack([d for _, d, _ in per_fold.values()]), axis=0)
            _count_undefined_draws(undefined_draws, mean_draws, rung=rung, fold=schema.FOLD_ALL, stratum=stratum,
                                   metric=name)
        for fold, (value, low, high) in summary.items():
            out.append(_row(rung=rung, fold=fold, stratum=stratum, analysis="unmatched", metric=name,
                            value=value, ci_low=low, ci_high=high, counts=counts[fold], target_kind=ctx.target_kind))
    return out


def _value_paired_rows(cells, rung_a, rung_b, folds, stratum, chosen, ctx, cache, reference_rungs,
                       undefined_draws) -> list[dict]:
    """A pair's differences (``rung_b`` − ``rung_a``) in one stratum, on the scoring keys both (and any
    reference) score, under the same draws; a metric undefined in some fold for the pair gives its count row."""
    out = []
    for fold in folds:
        a, b = _aligned(cells[(rung_a, fold)], cells[(rung_b, fold)])
        if a.keys != b.keys or not np.array_equal(a.y, b.y):
            raise schema.SchemaError(
                f"rungs {rung_a!r} and {rung_b!r} together, stratum {stratum!r}, fold {fold} score the same people "
                "under different values: a paired difference compares rungs scored on the same targets (a "
                "permutation control is passed as unpaired)")
    for name, metric in chosen.items():
        per_fold, counts, undefined = {}, {}, []
        for fold in folds:
            reference = _reference_of(metric, cells, fold, reference_rungs)
            group = (cells[(rung_a, fold)], cells[(rung_b, fold)]) + ((reference,) if reference is not None else ())
            aligned = _aligned(*group)
            a, b = aligned[0], aligned[1]
            ref = aligned[2] if reference is not None else None
            est_a, draws_a, varies_a = _value_draws(name, metric, a, ref, rung_a, stratum, fold, ctx, cache)
            est_b, draws_b, varies_b = _value_draws(name, metric, b, ref, rung_b, stratum, fold, ctx, cache)
            if not (np.isfinite(est_a) and np.isfinite(est_b)):
                undefined.append(fold)
                continue
            per_fold[fold] = (est_b - est_a, draws_b - draws_a, varies_a and varies_b)
            counts[str(fold)] = _value_counts(a)
        if undefined:
            totals = tuple(np.sum([_value_counts(_aligned(cells[(rung_a, f)], cells[(rung_b, f)])[0])
                                   for f in folds], axis=0).tolist())
            out.append(_row(rung_a=rung_a, rung_b=rung_b, fold=schema.FOLD_ALL, stratum=stratum,
                            analysis="unmatched", metric=undefined_metric(name), value=float(len(undefined)),
                            ci_low=float("nan"), ci_high=float("nan"), counts=totals, target_kind=ctx.target_kind))
            continue
        counts[schema.FOLD_ALL] = tuple(np.sum(list(counts.values()), axis=0).tolist())
        for fold, (value, low, high) in _summarise(per_fold, ctx).items():
            out.append(_row(rung_a=rung_a, rung_b=rung_b, fold=fold, stratum=stratum, analysis="unmatched",
                            metric=name, value=value, ci_low=low, ci_high=high, counts=counts[fold],
                            target_kind=ctx.target_kind))
    return out


def _count_undefined_draws(into: list[dict], draws: np.ndarray, **where) -> None:
    """Record how many of a cell's bootstrap draws were undefined (dropped from its interval), when any were."""
    n = int((~np.isfinite(np.asarray(draws, dtype="float64"))).sum())
    if n:
        into.append({**where, "n_draws": int(len(draws)), "n_undefined": n})


def _value_unscored_rows(rows: pd.DataFrame, rungs, folds, ctx: _Context) -> list[dict]:
    """Per (rung, fold), the people with a scoring-key group that has rows but no scorable one: ``value`` and
    ``n_participants`` both that number of people."""
    lost = aggregate_mod.unscored(rows, level=ctx.level)
    out = []
    for rung in rungs:
        mine = lost[lost["rung"] == rung]
        total = 0
        for fold in folds:
            here = mine[mine["fold"].astype(int) == fold]
            n = int(here[schema.CV_GROUP_KEY].nunique())
            total += n
            out.append(_count_row(rung, fold, STRATUM_ALL, "unmatched", N_UNSCORED, n, n, target_kind=ctx.target_kind))
        out.append(_count_row(rung, schema.FOLD_ALL, STRATUM_ALL, "unmatched", N_UNSCORED, total, total,
                              target_kind=ctx.target_kind))
    return out
