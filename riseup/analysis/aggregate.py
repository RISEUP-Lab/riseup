"""From scored rows to one score per scoring key: the aggregation registry.

A model scores **units** (windows of *L* days) or sequences of them; the claim
is about what the task's **level** scores once -- a person at ``participant``, a
recording session at ``session`` (``models.schema.scoring_key``). An
**aggregator** turns a group's rows into the one number it is scored by.
In the
matched reading a person is scored once **per matched set** they belong to, so
the grouping is :func:`aggregation_key`: (rung, reading, fold, set) plus the
scoring key. A control reused in two sets has two scores, each over that set's
dates. Every reduction in ``riseup/models`` and ``riseup/analysis`` that groups
"one per person" reads :func:`aggregation_key`; none spells the key again.

Four aggregators, each recorded with the result:

- ``mean_probability`` -- the mean of the person's row values, for a binary or
  multiclass task. It keeps a ranking, so AUROC applies. **The headline.** On
  rows already aggregated to one per person (the runner may do so per round to
  bound its memory) it is the identity.
- ``mean_value`` -- the same mean, for a regression task: a scoring key's
  prediction is the mean of its units' predicted values, so a visit's
  prediction is the mean of its units'. A name of its own
  because an aggregator's name is a hashed spec value (``level_aggregation``):
  ``mean_probability`` keeps the kinds it had, and no id moves.
- ``key_value`` -- a clustering task's: the scoring key's one value, as its
  key-level model gave it (an assignment, a cluster's score). A clustering rung
  writes one row per key and output, so this is the identity; a group whose
  values differ is refused, since an assignment is never averaged.
- ``majority_vote`` -- the share of the person's rows at or above a threshold.
  Needs a threshold (from a threshold policy, ``analysis.thresholds``) and is
  refused without one; binary only. Its person-level decision is then
  ``share >= 0.5`` -- *against one half*. It needs unit rows:
  on rows already aggregated to person level it would vote once.

Exact constants
---------------
Every aggregator takes its group's mean as ``first + mean(x - first)``: the
group's first value plus the mean of each value's offset from it. A constant
group's offsets are all 0, so its mean is exactly its value, which a plain mean
of *n* copies of *p* need not be (``(0.1 + 0.1 + 0.1) / 3 != 0.1``). It matters
for a constant score: ``dummy_prior`` scores every unit its base rate, and a
plain mean that moved in its last bit with the number of units a person holds
would let AUROC rank the people by it, so the floor would score other than 0.5.
On any other group the two means differ in their last bits only.

``majority_vote`` is the exception: its share is the count of the group's
votes over its number of rows, *k* / *n*. Its rows are 0 and 1, whose sum is
exact, so two groups with equal counts over equal rows have one share whatever
the order of their rows, and AUROC ties them; the offset form would not (one
vote of three is ``1 - 2/3`` when the first row voted, a different float from
``1/3``). A constant vote is exactly 0 or 1 either way.

A row whose ``value`` is ``NaN`` is a unit the rung could not score. It is left
out of the person's score; **a person with no scorable row is not scored and is
counted** (:func:`unscored`), never dropped in silence.
"""

from __future__ import annotations

import dataclasses
import typing as t

import numpy as np
import pandas as pd

from riseup.models import schema

__all__ = [
    "AGGREGATORS",
    "Aggregator",
    "CARRIED_COLUMNS",
    "MAJORITY",
    "PERSON_KEY",
    "aggregate",
    "aggregation_key",
    "get_aggregator",
    "unscored",
]

#: The columns every aggregation groups by before the scoring key: one score per
#: (rung, reading, fold, matched set). ``set_id`` is null throughout the
#: unmatched reading, so there it adds nothing.
_GROUP_PREFIX: tuple[str, ...] = ("rung", "analysis", "fold", "set_id")


def aggregation_key(level: str) -> tuple[str, ...]:
    """The grouping one score is computed over at task ``level``: the one definition.

    ``("rung", "analysis", "fold", "set_id") + models.schema.scoring_key(level)``:
    at ``participant`` one score per (rung, reading, fold, set, person), at
    ``session`` one per (..., person, session).

    Raises
    ------
    ValueError
        A level not in ``models.schema.LEVELS``.
    """
    return _GROUP_PREFIX + tuple(schema.scoring_key(level))


#: The participant-level grouping, ``aggregation_key("participant")``: one score
#: per (rung, reading, fold, matched set, participant).
PERSON_KEY: tuple[str, ...] = aggregation_key("participant")

#: Columns constant within a person (or a set membership) that travel with the
#: score, each where the rows carry it: a classification task's class
#: (``target``) or a regression task's number (``target_value``), each in its
#: kind's place (``models.schema.scored_row_columns``). A group in which one of
#: them varies is refused: one target per scoring key.
CARRIED_COLUMNS: tuple[str, ...] = ("target", "target_value", "representative", "role", "output_kind")

#: The share at or above which a majority vote calls a person positive.
MAJORITY: float = 0.5


@dataclasses.dataclass(frozen=True)
class Aggregator:
    """One registered aggregator.

    Attributes
    ----------
    name : str
    needs_threshold : bool
        Refused without a threshold.
    kinds : tuple of str
        The task kinds it applies to.
    description : str
    """

    name: str
    needs_threshold: bool
    kinds: tuple[str, ...]
    description: str


#: Every aggregator's ``kinds`` is written out, never ``schema.TASK_KINDS``:
#: an aggregator's name is a hashed spec value (``level_aggregation``), so what
#: it applies to must not widen by itself when a task kind is added.
AGGREGATORS: dict[str, Aggregator] = {
    "mean_probability": Aggregator(
        "mean_probability", False, (schema.BINARY, schema.MULTICLASS),
        "the mean of the person's row values; keeps a ranking, so AUROC applies"),
    "majority_vote": Aggregator(
        "majority_vote", True, (schema.BINARY,),
        "the share of the person's rows at or above a threshold; positive when the share is at "
        "least one half"),
    "mean_value": Aggregator(
        "mean_value", False, (schema.REGRESSION,),
        "the mean of a regression task's predicted values over the scoring key's rows; a visit's "
        "prediction is the mean of its units'"),
    "key_value": Aggregator(
        "key_value", False, (schema.CLUSTERING,),
        "a clustering task's: the scoring key's one value (its assignment, a cluster's score), as its key-level "
        "model gave it; a key whose rows differ is refused"),
}


def get_aggregator(name: str, task_kind: str | None = None) -> Aggregator:
    """The registered aggregator ``name``, refusing an unknown one or one that does not apply to ``task_kind``."""
    if name not in AGGREGATORS:
        raise schema.SchemaError(f"unknown aggregation {name!r}; registered are {sorted(AGGREGATORS)}")
    aggregator = AGGREGATORS[name]
    if task_kind is not None and task_kind not in aggregator.kinds:
        raise schema.SchemaError(
            f"aggregation {name!r} applies to {list(aggregator.kinds)} tasks, not {task_kind!r}")
    return aggregator


def _row_thresholds(rows: pd.DataFrame, threshold: t.Any) -> np.ndarray:
    """One threshold per row, from a number, a thresholds table or a {(rung, fold): value} mapping."""
    if threshold is None:
        raise schema.SchemaError(
            "aggregation 'majority_vote' needs a threshold; state a threshold policy")
    if isinstance(threshold, pd.DataFrame):
        schema.assert_thresholds(threshold)
        joined = rows[["rung", "fold", "output"]].merge(
            threshold[["rung", "fold", "output", "threshold"]], on=["rung", "fold", "output"],
            how="left", validate="many_to_one")
        values = joined["threshold"].to_numpy(dtype="float64")
    elif isinstance(threshold, t.Mapping):
        keys = zip(rows["rung"].tolist(), rows["fold"].tolist())
        values = np.array([threshold.get(k, np.nan) for k in keys], dtype="float64")
    else:
        values = np.full(len(rows), float(threshold))
    if np.isnan(values).any():
        raise schema.SchemaError(
            f"{int(np.isnan(values).sum())} row(s) have no threshold for their (rung, fold)")
    return values


def aggregate(
    rows: pd.DataFrame,
    *,
    level: str,
    method: str = "mean_probability",
    threshold: t.Any = None,
) -> pd.DataFrame:
    """Aggregate scored rows to one score per :func:`aggregation_key` group (per scoring key per set).

    Parameters
    ----------
    rows : pandas.DataFrame
        Scored rows (``models.schema.SCORED_ROW_COLUMNS``), or any frame with
        the :func:`aggregation_key` columns, ``output`` and ``value``.
    level : str
        The task's level (``models.schema.LEVELS``): the grouping is
        :func:`aggregation_key` of it, and ``output`` is always added to it, so
        a multiclass task keeps one score per class.
    method : str
        A key of :data:`AGGREGATORS`.
    threshold : float, pandas.DataFrame or mapping, optional
        ``majority_vote`` only: one number, a thresholds table
        (``models.schema.THRESHOLD_COLUMNS``), or ``{(rung, fold): value}``.

    Returns
    -------
    pandas.DataFrame
        :func:`aggregation_key` + ``output`` + the :data:`CARRIED_COLUMNS`
        present + ``value`` (the group's score) + ``n_rows`` (scorable rows it
        was computed from). Groups with no scorable row are absent; count them
        with :func:`unscored`.

    Raises
    ------
    SchemaError
        An unknown method, a missing threshold, a multiclass majority vote, or
        a carried column that varies within a group.
    """
    aggregator = get_aggregator(method)
    by = list(aggregation_key(level))
    missing = [c for c in [*by, "output", "value"] if c not in rows.columns]
    if missing:
        raise schema.SchemaError(f"cannot aggregate: rows lack column(s) {missing}")
    carried = [c for c in CARRIED_COLUMNS if c in rows.columns and c not in by]
    keys = [*by, "output"]
    scored = rows.loc[rows["value"].notna(), [*keys, *carried, "value"]]
    if aggregator.needs_threshold:
        if scored["output"].nunique() > 1:
            raise schema.SchemaError(
                "aggregation 'majority_vote' is binary only; these rows carry several outputs")
        cut = _row_thresholds(scored, threshold)
        scored = scored.assign(value=(scored["value"].to_numpy() >= cut).astype("float64"))
    grouped = scored.groupby(keys, dropna=False, observed=True, sort=True)
    if aggregator.name == "key_value" and len(scored) and (grouped["value"].nunique() > 1).any():
        raise schema.SchemaError(
            "aggregation 'key_value' reads a scoring key's one value, and a key's rows hold several: a "
            "clustering rung writes one row per key and output, and an assignment is never averaged")
    # Every aggregator's mean is ``first + mean(x - first)`` (module docstring, *Exact constants*): a constant
    # group's mean is then exactly its value, which a plain mean of its copies need not be.
    first = grouped["value"].transform("first").to_numpy(dtype="float64")
    offsets = scored.assign(value=scored["value"].to_numpy(dtype="float64") - first)
    out = offsets.groupby(keys, dropna=False, observed=True, sort=True)["value"].agg(["mean", "size"])
    if aggregator.needs_threshold:
        # A vote's share is its count over its rows, k / n (module docstring, *Exact constants*): equal counts are
        # one value whatever the rows' order, where the offset form would leave 1 - 2/3 apart from 1/3.
        out["mean"] = grouped["value"].sum().to_numpy(dtype="float64") / out["size"].to_numpy(dtype="float64")
    else:
        out["mean"] = grouped["value"].first().to_numpy(dtype="float64") + out["mean"].to_numpy(dtype="float64")
    out = out.rename(columns={"mean": "value", "size": "n_rows"})
    if carried:
        varying = grouped[carried].nunique(dropna=False)
        bad = [c for c in carried if (varying[c] > 1).any()]
        if bad:
            raise schema.SchemaError(
                f"column(s) {bad} vary within an aggregation group; they are one fact per "
                "person (per set membership in the matched reading)")
        out = grouped[carried].first().join(out)
    out = out.reset_index()
    out["n_rows"] = out["n_rows"].astype("int64")
    return out[[*keys, *carried, "value", "n_rows"]]


def unscored(rows: pd.DataFrame, *, level: str) -> pd.DataFrame:
    """The :func:`aggregation_key` groups with rows but no scorable one (every ``value`` NaN): who is not scored.

    Returns the :func:`aggregation_key` (``level``) columns plus the
    :data:`CARRIED_COLUMNS` present, one row per unscored group. A person must
    be counted, never dropped in silence.
    """
    by = list(aggregation_key(level))
    carried = [c for c in CARRIED_COLUMNS if c in rows.columns and c not in by]
    has_value = rows["value"].notna().groupby(
        [rows[c] for c in by], dropna=False, observed=True).any()
    lost = has_value[~has_value].index
    if len(lost) == 0:
        return pd.DataFrame({c: pd.Series(dtype=rows[c].dtype) for c in [*by, *carried]})
    firsts = rows.groupby(by, dropna=False, observed=True)[carried].first() if carried else None
    frame = lost.to_frame(index=False)
    if firsts is not None:
        frame = frame.merge(firsts.reset_index(), on=by, how="left")
    return frame
