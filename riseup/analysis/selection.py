"""Model selection on a tuning fold: one number from one rung's scored rows.

Metrics are computed at two moments:

1. **evaluation** -- out-of-fold predictions go to the results table
   (``analysis.experiment``), with intervals;
2. **model selection, while fitting** -- on a round's **selection data** (its
   select part, or its inner rounds), to stop training early, choose a
   threshold, or choose hyperparameters.

:func:`score` serves the second moment, with the same metric and aggregation
code as the first, so that what a model is selected on and what it is judged on
cannot drift apart. :func:`scores` gives several metrics on the same rows at
once -- the target and every tracked metric of a round's selection data, each
exactly what :func:`score` gives it alone -- checking and reducing the rows once
rather than once per metric. The experiment runner (layer 3) imports both. A
selection score is a training device, never a claim: it carries no
interval and is written nowhere by this module.

The selection levels (an experiment spec's ``selection.level``, recorded as
written; not the task's ``level``):

- ``"unit"`` scores rows as they are, optionally weighted (the fit's
  per-person weights, so the validation loss is on the training loss's footing:
  weighted ``log_loss`` at unit level is the array models' early-stopping
  default). A multiclass task joins each unit's class rows on the unit key the
  scored rows carry;
- ``"person"``, or its synonym ``"participant"``, aggregates first
  (``analysis.aggregate``) by the **task's** scoring key
  (``aggregate.aggregation_key(task_level)``), then scores one number per
  scoring key -- per person at task level ``participant``, per session at
  ``session``. ``auroc`` this way is the default otherwise.
"""

from __future__ import annotations

import typing as t

import numpy as np
import pandas as pd

from riseup.analysis import aggregate as aggregate_mod
from riseup.analysis.metrics import registry
from riseup.models import schema

__all__ = ["LEVELS", "SYNONYMS", "canonical_level", "one_vs_rest", "person_arrays", "score", "scores",
           "task_classes", "value_arrays"]

#: The selection levels. ``"participant"`` is a synonym of ``"person"``: both
#: reduce by the task's scoring key; the spec's own word is what is recorded.
LEVELS: tuple[str, ...] = ("unit", "person", "participant")

#: The selection levels that aggregate before scoring.
_AGGREGATING: tuple[str, ...] = ("person", "participant")

#: Each synonym of a selection level, and the level it names (:func:`canonical_level`).
SYNONYMS: dict[str, str] = {"participant": "person"}


def canonical_level(level: str) -> str:
    """The selection level ``level`` names: ``"person"`` for its synonym ``"participant"``, any other unchanged.

    A record keeps the spec's own word. The readings that list experiments
    (``analysis.leaderboard.task_view`` and ``experiments_view``) give levels by this, so the two words are one
    level and one experiment reads one word.
    """
    return SYNONYMS.get(level, level)


def score(
    rows: pd.DataFrame,
    *,
    metric: str,
    level: str,
    task_level: str,
    task_kind: str,
    positive_class: str | None,
    aggregation: str = "mean_probability",
    sample_weight: t.Any = None,
    threshold: float | None = None,
) -> float:
    """One rung's metric on its tuning-fold rows, for early stopping or model selection.

    Parameters
    ----------
    rows : pandas.DataFrame
        Scored rows (``models.schema.SCORED_ROW_COLUMNS``) of **one rung** and
        one reading. Rows whose ``value`` is NaN are left out (and their
        weights with them).
    metric : str
        A registered metric for ``task_kind`` (``metrics.get_metric``); its
        ``greater_is_better`` says which direction is an improvement.
    level : {"unit", "person", "participant"}
        The selection level (:data:`LEVELS`).
    task_level : str
        The task's level (``models.schema.LEVELS``): the rows' scoring key, which
        the gate checks one target per and ``person``/``participant`` reduce by.
    task_kind : str
        ``models.schema.BINARY``, ``MULTICLASS`` or ``REGRESSION`` (a value
        task: each unit's or scoring key's prediction against its
        ``target_value``).
    positive_class : str or None
        Required for a binary task, ``None`` for a multiclass or regression one.
    aggregation : str
        ``person`` level only (``analysis.aggregate.AGGREGATORS``).
    sample_weight : array-like, optional
        ``unit`` level only: one weight per row of ``rows``.
    threshold : float, optional
        For a threshold metric (and for ``majority_vote``). Required by them,
        refused by nothing else.

    Returns
    -------
    float

    Raises
    ------
    SchemaError
        Rows that fail the contract, several rungs or readings, an
        inapplicable metric, a missing threshold, weights at person level,
        unit-level rows already reduced (no unit dates), or a fold without
        both classes.
    """
    return _scores(rows, {metric: threshold}, level=level, task_level=task_level, task_kind=task_kind,
                   positive_class=positive_class, aggregation=aggregation, sample_weight=sample_weight)[metric]


def scores(
    rows: pd.DataFrame,
    *,
    metrics: t.Sequence[str],
    level: str,
    task_level: str,
    task_kind: str,
    positive_class: str | None,
    aggregation: str = "mean_probability",
    sample_weight: t.Any = None,
    threshold: float | None = None,
) -> dict[str, float]:
    """Several metrics on one rung's tuning-fold rows: the rows checked, and reduced to people, once.

    What the lent scorer of ``riseup.experiments`` computes for a round's
    selection data -- the target and every tracked metric --
    in one pass: each value is **exactly** what :func:`score` gives that
    metric alone, a threshold metric at ``threshold`` and every other metric
    as without one (a cut-off is a decision; the rest read scores). Under an
    aggregation that decides at the threshold (``majority_vote``), every
    metric reads it: each scoring key's score is then the share of its rows
    at or above the threshold, whatever the metric. The rows'
    gate and their reduction to one score per scoring key run once per
    threshold in use rather than once per metric.

    Parameters
    ----------
    metrics : sequence of str
        Registered metrics for ``task_kind``, each once; a threshold metric
        needs ``threshold``.
    rows, level, task_level, task_kind, positive_class, aggregation, sample_weight
        As :func:`score`.
    threshold : float, optional
        The cut-off a threshold metric is computed at, and under
        ``majority_vote`` the one every metric's vote is taken at (required
        there).

    Returns
    -------
    dict
        Metric name -> value, in the order ``metrics`` names them.

    Raises
    ------
    SchemaError
        As :func:`score`, for any metric; a metric named twice
        (``registry.check_named_once``, the rule every evaluator keeps).
    """
    names = registry.check_named_once(metrics)
    kinds = rows["output_kind"].unique() if "output_kind" in rows.columns else []
    # A clustering rung's rows carry its pair of kinds: each metric reads its own output (_cluster_scores).
    output_kind = str(kinds[0]) if len(kinds) and task_kind != schema.CLUSTERING else None
    # An aggregation deciding at the threshold (a vote) reduces every metric's rows at it, as score does.
    voting = aggregate_mod.get_aggregator(aggregation).needs_threshold
    at = {name: threshold if voting or registry.get_metric(name, task_kind, output_kind=output_kind).needs_threshold
          else None for name in names}
    return _scores(rows, at, level=level, task_level=task_level, task_kind=task_kind,
                   positive_class=positive_class, aggregation=aggregation, sample_weight=sample_weight)


def _scores(rows: pd.DataFrame, at: t.Mapping[str, float | None], *, level: str, task_level: str, task_kind: str,
            positive_class: str | None, aggregation: str, sample_weight: t.Any) -> dict[str, float]:
    """Each metric of ``at`` computed at its own threshold (``None``: none), the one definition of a selection score.

    The rows are gated once; at person level they are reduced once per
    distinct threshold (``majority_vote`` reads it; the other aggregations do
    not), and each metric then reads the same arrays :func:`score` alone would.
    """
    if task_kind == schema.REGRESSION:
        return _value_scores(rows, at, level=level, task_level=task_level, aggregation=aggregation,
                             sample_weight=sample_weight)
    if task_kind == schema.CLUSTERING:
        return _cluster_scores(rows, at, level=level, task_level=task_level, positive_class=positive_class,
                               aggregation=aggregation, sample_weight=sample_weight)
    schema.assert_scored_rows(rows, level=task_level)
    if level not in LEVELS:
        raise schema.SchemaError(f"level must be one of {list(LEVELS)}, got {level!r}")
    for column in ("rung", "analysis"):
        if rows[column].nunique() > 1:
            raise schema.SchemaError(f"score takes one {column}'s rows; got several")
    kinds = rows["output_kind"].unique()
    resolved = {name: registry.get_metric(name, task_kind, output_kind=str(kinds[0]) if len(kinds) else None)
                for name in at}
    for name, m in resolved.items():
        if m.needs_threshold and at[name] is None:
            raise schema.SchemaError(f"{name!r} is computed at a threshold; pass one")
    classes = task_classes(rows, task_kind, positive_class)
    out: dict[str, float] = {}

    if level == "unit":
        if rows["window_start"].isna().any():
            raise schema.SchemaError(
                "a unit-level score needs unit rows, and these rows are already reduced (no unit "
                "dates); score at level='person'")
        if task_kind == schema.MULTICLASS:
            return {name: _multiclass_unit_score(rows, m, classes, sample_weight) for name, m in resolved.items()}
        keep = rows["value"].notna().to_numpy()
        weight = None
        if sample_weight is not None:
            weight = np.asarray(sample_weight, dtype="float64")
            if weight.shape != (len(rows),):
                raise schema.SchemaError(
                    f"sample_weight has shape {weight.shape}; one weight per row ({len(rows)}) is needed")
            weight = weight[keep]
        y = (rows["target"].to_numpy()[keep] == positive_class).astype(int)
        s = rows["value"].to_numpy(dtype="float64")[keep]
        _both_classes(y)
        for name, m in resolved.items():
            out[name] = m.fn(y, s, sample_weight=weight, threshold=at[name])
        return out

    if sample_weight is not None:
        raise schema.SchemaError(
            "sample_weight is for unit level; at person level every person counts once")
    method = aggregate_mod.get_aggregator(aggregation, task_kind).name
    reduced: dict[t.Any, tuple[np.ndarray, np.ndarray]] = {}
    for name, m in resolved.items():
        threshold = at[name]
        if threshold not in reduced:
            people = aggregate_mod.aggregate(rows, method=method, level=task_level, threshold=threshold)
            _, y_all, s_all = person_arrays(people, task_kind=task_kind, positive_class=positive_class,
                                            classes=classes, level=task_level)
            reduced[threshold] = (y_all, s_all)
        y, s = reduced[threshold]
        if aggregation == "majority_vote":
            threshold = aggregate_mod.MAJORITY
        y, s = one_vs_rest(m, y, s, classes)
        _both_classes(y)
        out[name] = m.fn(y, s, threshold=threshold)
    return out


def _value_scores(rows: pd.DataFrame, at: t.Mapping[str, float | None], *, level: str, task_level: str,
                  aggregation: str, sample_weight: t.Any) -> dict[str, float]:
    """:func:`_scores` for a regression task: ``y_true`` the rows' ``target_value``, ``y_score`` their ``value``.

    ``unit`` scores each unit's prediction against its value, optionally
    weighted; ``person``/``participant`` aggregates first by the task's scoring
    key (the visit's mean, ``mean_value``). A metric read against
    another rung (``Metric.reference_model``) is refused: one rung's rows hold
    no reference (the lent scorer leaves it out).
    """
    schema.assert_scored_rows(rows, level=task_level, target_kind="value")
    if level not in LEVELS:
        raise schema.SchemaError(f"level must be one of {list(LEVELS)}, got {level!r}")
    for column in ("rung", "analysis"):
        if rows[column].nunique() > 1:
            raise schema.SchemaError(f"score takes one {column}'s rows; got several")
    resolved = {name: registry.get_metric(name, schema.REGRESSION, output_kind="regression") for name in at}
    for name, m in resolved.items():
        if m.reference_model is not None:
            raise schema.SchemaError(f"{name!r} is read against the {m.reference_model!r} rung's predictions, which "
                                     "one rung's selection rows do not hold")
    if level == "unit":
        if rows["window_start"].isna().any():
            raise schema.SchemaError(
                "a unit-level score needs unit rows, and these rows are already reduced (no unit "
                "dates); score at level='person'")
        keep = rows["value"].notna().to_numpy()
        weight = None
        if sample_weight is not None:
            weight = np.asarray(sample_weight, dtype="float64")
            if weight.shape != (len(rows),):
                raise schema.SchemaError(
                    f"sample_weight has shape {weight.shape}; one weight per row ({len(rows)}) is needed")
            weight = weight[keep]
        y = rows["target_value"].to_numpy(dtype="float64")[keep]
        s = rows["value"].to_numpy(dtype="float64")[keep]
        return {name: float(m.fn(y, s, sample_weight=weight)) for name, m in resolved.items()}
    if sample_weight is not None:
        raise schema.SchemaError(
            "sample_weight is for unit level; at person level every person counts once")
    method = aggregate_mod.get_aggregator(aggregation, schema.REGRESSION).name
    people = aggregate_mod.aggregate(rows, method=method, level=task_level)
    _, y, s = value_arrays(people, rows, level=task_level)
    return {name: float(m.fn(y, s)) for name, m in resolved.items()}


def _cluster_scores(rows: pd.DataFrame, at: t.Mapping[str, float | None], *, level: str, task_level: str,
                    positive_class: str | None, aggregation: str, sample_weight: t.Any) -> dict[str, float]:
    """:func:`_scores` for a clustering task: one row per key, read against its class.

    ``ami`` and ``ari`` read each key's assignment against its class;
    ``cluster_auroc`` the score of the cluster with the largest share of the
    positive class **among these rows** -- the selection data, where mapping a
    cluster to a class is a choice allowed. Model-reported criteria (the
    silhouette, ...) are never computed here: the fitted model reports them
    (``Metric.model_reported``), and asking for one is refused. A key-level
    model has no unit-level reading: ``level`` ``unit`` is refused.
    """
    from riseup.analysis import clustering

    if level not in _AGGREGATING:
        raise schema.SchemaError(f"a clustering is scored per scoring key (selection level 'person' or "
                                 f"'participant'); level {level!r} is refused: a key-level model has no unit reading")
    if sample_weight is not None:
        raise schema.SchemaError("sample_weight is for unit level; a clustering scores every key once")
    target_kind = "classes" if "target" in rows.columns else "none"
    schema.assert_scored_rows(rows, level=task_level, target_kind=target_kind, task_kind=schema.CLUSTERING)
    for column in ("rung", "analysis"):
        if rows[column].nunique() > 1:
            raise schema.SchemaError(f"score takes one {column}'s rows; got several")
    aggregate_mod.get_aggregator(aggregation, schema.CLUSTERING)
    resolved = {name: registry.get_metric(name, schema.CLUSTERING) for name in at}
    reported = [name for name, m in resolved.items() if m.model_reported]
    if reported:
        raise schema.SchemaError(f"{reported} are reported by the fitted model (they read the features), never "
                                 "computed from scored rows")
    if target_kind != "classes":
        if resolved:
            raise schema.SchemaError(f"{sorted(resolved)} read the task's classes, and the task has no labelling")
        return {}
    table = clustering.key_table(rows, level=task_level)
    table = table.loc[table[schema.ASSIGNMENT_OUTPUT].notna()]
    classes = sorted(set(table["target"].astype(str)))
    codes = pd.Index(classes).get_indexer(table["target"].astype(str))
    _both_classes(codes)
    assigned = table[schema.ASSIGNMENT_OUTPUT].to_numpy(dtype="float64")
    out: dict[str, float] = {}
    for name, m in resolved.items():
        if name == "cluster_auroc":
            if positive_class is None:
                raise schema.SchemaError("cluster_auroc reads the positive class's cluster; the task names none")
            j = clustering.positive_cluster(table, positive_class=positive_class)
            column = f"{schema.CLUSTER_OUTPUT_PREFIX}{j}"
            if j is None or column not in table.columns:
                raise ValueError("cluster_auroc needs a score per cluster, and this model gives none")
            y = (table["target"].astype(str) == str(positive_class)).to_numpy(dtype=int)
            out[name] = float(m.fn(y, table[column].to_numpy(dtype="float64")))
        else:
            out[name] = float(m.fn(codes, assigned))
    return out


def value_arrays(people: pd.DataFrame, rows: pd.DataFrame, *, level: str) -> tuple[pd.DataFrame, np.ndarray,
                                                                                    np.ndarray]:
    """(keys, ``y_true``, ``y_score``) of a value task's aggregated rows, sorted on ``aggregation_key(level)``.

    :func:`person_arrays`' value form: ``y_true`` each scoring key's
    ``target_value`` (one per key, the units' rule), read from ``people`` when
    the aggregation carried it, else from ``rows`` (its first per key);
    ``y_score`` the aggregated ``value``.
    """
    key = [c for c in aggregate_mod.aggregation_key(level) if c in people.columns]
    ordered = people.sort_values(key, kind="stable").reset_index(drop=True)
    if "target_value" not in ordered.columns:
        firsts = rows.groupby(key, dropna=False, observed=True, sort=False)["target_value"].first().reset_index()
        ordered = ordered.merge(firsts, on=key, how="left", validate="many_to_one")
    keys = ordered[key]
    return (keys, ordered["target_value"].to_numpy(dtype="float64"), ordered["value"].to_numpy(dtype="float64"))


#: A unit's key on scored rows of one rung and reading: its fold and set, then the
#: unit key (``models.schema.UNIT_KEY``).
_UNIT_ROW_KEY: tuple[str, ...] = ("fold", "set_id", *schema.UNIT_KEY)


def _multiclass_unit_score(rows: pd.DataFrame, metric: registry.Metric, classes: list[str],
                           sample_weight: t.Any) -> float:
    """A multiclass metric over units: each unit's class rows joined on its key, one row per unit.

    A unit missing a class's value is left out (with its weight), as a NaN
    row is at the binary unit level.
    """
    key = list(_UNIT_ROW_KEY)
    frame = rows[[*key, "target", "output", "value"]].copy()
    weighted = sample_weight is not None
    if weighted:
        weight = np.asarray(sample_weight, dtype="float64")
        if weight.shape != (len(rows),):
            raise schema.SchemaError(
                f"sample_weight has shape {weight.shape}; one weight per row ({len(rows)}) is needed")
        frame["_w"] = weight
    grouped = frame.groupby(key, observed=True, dropna=False, sort=True)
    if weighted and (grouped["_w"].nunique() > 1).any():
        raise schema.SchemaError("a unit's class rows carry different weights; a weight is one per unit")
    wide = frame.pivot_table(index=key, columns="output", values="value", aggfunc="first", dropna=False)
    wide = wide.reindex(columns=list(classes))
    first = grouped[["target", *(["_w"] if weighted else [])]].first().reindex(wide.index)
    keep = wide.notna().all(axis=1).to_numpy()
    index = {c: i for i, c in enumerate(classes)}
    y = first["target"].map(index).to_numpy()[keep].astype(int)
    s = wide.to_numpy(dtype="float64")[keep]
    w = first["_w"].to_numpy(dtype="float64")[keep] if weighted else None
    y, s = one_vs_rest(metric, y, s, classes)
    _both_classes(y)
    return metric.fn(y, s, sample_weight=w, threshold=None)


def one_vs_rest(metric: registry.Metric, y: np.ndarray, s: np.ndarray,
                classes: t.Sequence[str] | None) -> tuple[np.ndarray, np.ndarray]:
    """The arrays ``metric`` reads, from a task's class indices and scores.

    A per-class metric of a multiclass task (``auroc_ovr:<class>``, ``Metric.one_vs_rest``) reads its class against
    the rest: ``y`` 1 where the class index is that class's and 0 elsewhere, ``s`` that class's column of the scores.
    Any other metric reads the arrays as they are.

    Parameters
    ----------
    metric : registry.Metric
    y : ndarray
        One class index per entry (an index into ``classes``).
    s : ndarray
        The scores: one column per class for a multiclass task.
    classes : sequence of str or None
        The class names in index order (:func:`task_classes`); ``None`` where the task has none (a regression).

    Raises
    ------
    ValueError
        A per-class metric naming a class that is not among ``classes`` (a plain ``ValueError``, as the inline
        reductions it replaced raised: a fitted trial records it as a failed trial).
    """
    if metric.one_vs_rest is None:
        return y, s
    if classes is None or metric.one_vs_rest not in classes:
        raise ValueError(
            f"{metric.name!r} names class {metric.one_vs_rest!r}, which is not among {list(classes or [])}")
    k = list(classes).index(metric.one_vs_rest)
    return (np.asarray(y) == k).astype(int), np.asarray(s)[:, k]


def task_classes(rows: pd.DataFrame, task_kind: str, positive_class: str | None) -> list[str]:
    """The class names in index order: [negative, positive] for binary, sorted for multiclass.

    Refuses a binary task without its positive class or with rows for another
    output (a binary task writes its positive class only), and a multiclass task
    given a positive class.
    """
    if task_kind == schema.BINARY:
        if positive_class is None:
            raise schema.SchemaError("a binary task needs its positive_class")
        stray = sorted(set(rows["output"].unique()) - {positive_class})
        if stray:
            raise schema.SchemaError(
                f"a binary task's rows carry the positive class {positive_class!r} only; got {stray}")
        return ["<negative>", positive_class]
    if task_kind == schema.MULTICLASS:
        if positive_class is not None:
            raise schema.SchemaError("a multiclass task has no positive_class")
        return sorted(set(rows["output"].unique()) | set(rows["target"].unique()))
    raise schema.SchemaError(f"unknown task kind {task_kind!r}; kinds are {list(schema.TASK_KINDS)}")


def person_arrays(
    people: pd.DataFrame,
    *,
    task_kind: str,
    positive_class: str | None,
    classes: t.Sequence[str],
    level: str,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """(keys, ``y_true``, ``y_score``) from aggregated rows, sorted on ``aggregation_key(level)``.

    ``keys`` holds the ``analysis.aggregate.aggregation_key(level)`` columns
    present (plus ``role`` when present), one row per scoring key (per set
    membership), aligned with the two arrays.

    Binary: ``y_true`` is 1 for the positive class, ``y_score`` one column.
    Multiclass: ``y_true`` is the index of the person's class in ``classes``,
    ``y_score`` an ``(n, k)`` array with one column per class; a person missing
    a class's score is refused.
    """
    key = [c for c in aggregate_mod.aggregation_key(level) if c in people.columns]
    if task_kind == schema.BINARY:
        ordered = people.sort_values(key, kind="stable").reset_index(drop=True)
        keys = ordered[[*key, *(["role"] if "role" in ordered.columns else [])]]
        return (keys, (ordered["target"] == positive_class).to_numpy(dtype=int),
                ordered["value"].to_numpy(dtype="float64"))
    indexed = people.set_index([*key, "output"])
    wide = indexed["value"].unstack("output").sort_index()
    targets = indexed["target"].groupby(level=list(range(len(key))), dropna=False).first()
    targets = targets.reindex(wide.index)
    absent = [c for c in classes if c not in wide.columns]
    if absent or wide.isna().any().any():
        raise schema.SchemaError(
            "a multiclass score needs every class's probability for every person; "
            f"{int(wide.isna().any(axis=1).sum()) if not absent else len(wide)} person(s) lack one")
    index = {c: i for i, c in enumerate(classes)}
    keys = wide.index.to_frame(index=False)
    return (keys, targets.map(index).to_numpy(dtype=int),
            wide[list(classes)].to_numpy(dtype="float64"))


def _both_classes(y: np.ndarray) -> None:
    """Refuse rows of one class: a fact about the data (``models.schema.UndefinedOnData``), never a configuration."""
    if len(np.unique(y)) < 2:
        raise schema.UndefinedOnData(
            "the rows hold one class only; a selection score needs people of both")
