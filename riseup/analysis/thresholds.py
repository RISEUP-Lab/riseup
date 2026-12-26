"""Threshold policies: where the cut-off of a threshold metric comes from.

A **threshold** turns a score into a yes/no decision (positive when ``score >=
threshold``); recall, specificity and the rest are computed at one. Where the
threshold comes from is a scientific choice, so it is a named **policy**, a
required field of the experiment spec whenever a threshold metric is asked for,
and recorded with the result:

- ``fixed`` -- a stated value, e.g. ``{"policy": "fixed", "value": 0.5}``;
- ``train_prevalence`` -- the share of the positive class among the **scoring
  keys** of the round's fitted folds (``models.schema.scoring_key`` at the
  task's level: people at ``participant``, sessions at ``session``, occasions at
  ``occasion``; ``{"policy": "train_prevalence"}``). It reads no held-out label;
- ``tuned`` -- chosen on the round's **selection data** to maximise a stated
  objective (``{"policy": "tuned", "objective": "youden"}``): ``youden``
  (sensitivity + specificity − 1) or a binary threshold metric whose larger
  value is better (``balanced_accuracy``, ``f1``, ...), but none of
  :data:`EXTREME_OBJECTIVES`, each largest at an extreme cut-off. Under
  ``single_split`` on ``task_select``, under ``nested_cv`` with ``inner:
  "cv"`` on the pooled inner out-of-fold predictions; refused under ``inner:
  "holdout"``. An
  objective that depends on the share of positives (:func:`prevalence_dependent`)
  needs a representative sample, which ``riseup.experiments.check_scoring``
  checks, since only the task says whether one is named.

The last two need information from outside the scored fold, which ``analysis``
never sees. So the **experiment runner computes them per round** -- with
:func:`train_prevalence_threshold` and :func:`tune_threshold`, so the rule has
one definition -- and hands ``analysis.experiment.evaluate`` a side table,
``models.schema.THRESHOLD_COLUMNS``: one row per (rung, fold, output) with the
threshold the scored fold is classified at. A threshold is fixed per round and
not re-chosen inside the bootstrap: intervals are conditional on the fitted
model and its threshold, as they are on the fitted model alone.
"""

from __future__ import annotations

import dataclasses
import typing as t

import numpy as np
import pandas as pd

from riseup.analysis import aggregate as aggregate_mod
from riseup.analysis.metrics import registry
from riseup.models import schema

__all__ = [
    "EXTREME_OBJECTIVES",
    "POLICIES",
    "TABLE_POLICIES",
    "YOUDEN",
    "ThresholdPolicy",
    "make_thresholds",
    "parse_policy",
    "prevalence_dependent",
    "resolve_thresholds",
    "train_prevalence_threshold",
    "tune_threshold",
]

#: The policies (``models.schema.THRESHOLD_POLICIES``, the one definition the planner checks a spec against).
POLICIES: tuple[str, ...] = schema.THRESHOLD_POLICIES

#: The policies whose value the runner computes and passes as a side table (``models.schema.TABLE_POLICIES``).
TABLE_POLICIES: tuple[str, ...] = schema.TABLE_POLICIES

#: Youden's J, the default-free name of the usual tuning objective.
YOUDEN: str = "youden"

#: The binary threshold metrics a ``tuned`` cut-off may not make largest, on any design, each with why (sensitivity,
#: specificity and precision): made largest alone, each is largest at
#: an extreme cut-off, where :func:`tune_threshold`, taking the highest cut-off on a tie, lands. A metric is refused by
#: adding it here.
EXTREME_OBJECTIVES: dict[str, str] = {
    "recall": "sensitivity alone is largest at the lowest score of any positive, where everyone scoring as high is "
              "called positive",
    "specificity": "specificity alone is largest at the highest score, where nearly everyone is called negative",
    "precision": "precision alone counts no positive left uncalled, so it is usually largest at a very high cut-off, "
                 "where only the few highest scores are called positive: when the highest score is one positive's, "
                 "precision is 1 there, with that one person called positive",
}


@dataclasses.dataclass(frozen=True)
class ThresholdPolicy:
    """A parsed threshold policy.

    Attributes
    ----------
    policy : str
        One of :data:`POLICIES`.
    value : float or None
        ``fixed`` only: the threshold.
    objective : str or None
        ``tuned`` only: :data:`YOUDEN` or a binary threshold metric with
        ``greater_is_better``, none of :data:`EXTREME_OBJECTIVES`.
    """

    policy: str
    value: float | None = None
    objective: str | None = None

    def to_dict(self) -> dict[str, t.Any]:
        """The policy as recorded with a result."""
        out: dict[str, t.Any] = {"policy": self.policy}
        if self.value is not None:
            out["value"] = self.value
        if self.objective is not None:
            out["objective"] = self.objective
        return out


def parse_policy(spec: t.Mapping[str, t.Any] | ThresholdPolicy | None) -> ThresholdPolicy | None:
    """Read and check a policy as written in an experiment spec; ``None`` stays ``None``.

    No field has a default: ``fixed`` needs a finite ``value``, on the scale
    of the output it cuts, ``tuned`` needs ``objective``. Unknown keys are
    refused. No range is checked, since a policy is read before the output
    kind is known: a fixed cut-off outside [0, 1] on a probability decides
    every row alike.

    Raises
    ------
    SchemaError
    """
    if spec is None or isinstance(spec, ThresholdPolicy):
        return spec
    if not isinstance(spec, t.Mapping) or "policy" not in spec:
        raise schema.SchemaError(
            f"a threshold policy is {{\"policy\": one of {list(POLICIES)}, ...}}, got {spec!r}")
    policy = spec["policy"]
    allowed = {"fixed": {"policy", "value"}, "train_prevalence": {"policy"},
               "tuned": {"policy", "objective"}}
    if policy not in allowed:
        raise schema.SchemaError(f"unknown threshold policy {policy!r}; policies are {list(POLICIES)}")
    stray = sorted(set(spec) - allowed[policy])
    if stray:
        raise schema.SchemaError(f"threshold policy {policy!r} takes no {stray}")
    if policy == "fixed":
        value = spec.get("value")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
            raise schema.SchemaError(f"threshold policy 'fixed' needs a finite 'value', got {value!r}")
        return ThresholdPolicy("fixed", value=float(value))
    if policy == "tuned":
        objective = spec.get("objective")
        _check_objective(objective)
        return ThresholdPolicy("tuned", objective=objective)
    return ThresholdPolicy("train_prevalence")


def _check_objective(objective: t.Any) -> None:
    if objective == YOUDEN:
        return
    if not isinstance(objective, str):
        raise schema.SchemaError(
            f"threshold policy 'tuned' needs an 'objective' ({YOUDEN!r} or a binary threshold "
            f"metric), got {objective!r}")
    metric = registry.get_metric(objective, schema.BINARY)
    if not metric.needs_threshold or not metric.greater_is_better:
        raise schema.SchemaError(
            f"objective {objective!r} must be {YOUDEN!r} or a binary threshold metric whose larger "
            "value is better")
    if objective in EXTREME_OBJECTIVES:
        raise schema.SchemaError(
            f"objective {objective!r} is not one a cut-off is chosen to make largest: "
            f"{EXTREME_OBJECTIVES[objective]}. Choose {YOUDEN!r} or balanced_accuracy, which weigh both groups")


def prevalence_dependent(objective: str) -> bool:
    """Whether a ``tuned`` cut-off's objective depends on the share of positives among the people it is chosen on.

    :data:`YOUDEN` does not (sensitivity and specificity are each read within one group); a metric is as the registry
    declares it (``Metric.prevalence_dependent``). Such an objective sets the cut-off for the sample's mix of groups,
    and the cut-off is kept with the model, so ``riseup.experiments.check_scoring`` refuses it on a task naming no
    representative sample.

    Raises
    ------
    SchemaError
        An objective :func:`parse_policy` refuses.
    """
    _check_objective(objective)
    if objective == YOUDEN:
        return False
    return bool(registry.get_metric(objective, schema.BINARY).prevalence_dependent)


def train_prevalence_threshold(people: pd.DataFrame, *, positive_class: str, level: str) -> float:
    """The ``train_prevalence`` threshold: the positive class's share among the fitted folds' scoring keys.

    Parameters
    ----------
    people : pandas.DataFrame
        ``models.schema.scoring_key(level)`` and ``target`` of the round's fit
        units (one row per unit or per scoring key; each counted once, since
        the fit weights every person equally): the
        share of people at ``participant``, of sessions at ``session`` -- the
        prevalence of what is scored.
    positive_class : str
    level : str
        The task's level (``models.schema.LEVELS``).

    Raises
    ------
    SchemaError
        No rows, or a scoring key with two targets.
    """
    key = schema.scoring_key(level)
    per_key = people.groupby(key, observed=True, dropna=False)["target"].agg(["nunique", "first"])
    if per_key.empty:
        raise schema.SchemaError("train_prevalence: the fitted folds hold no people")
    if (per_key["nunique"] > 1).any():
        raise schema.SchemaError(f"train_prevalence: a {level} carries more than one target")
    return float((per_key["first"] == positive_class).mean())


def tune_threshold(
    rows: pd.DataFrame,
    *,
    positive_class: str,
    objective: str,
    level: str,
    aggregation: str = "mean_probability",
) -> float:
    """The ``tuned`` threshold: the cut-off at the task's level maximising ``objective`` on a tuning fold.

    Parameters
    ----------
    rows : pandas.DataFrame
        The round's tuning-fold scored rows (``models.schema.SCORED_ROW_COLUMNS``)
        of one rung, binary, unmatched.
    positive_class : str
    objective : str
        :data:`YOUDEN` or a binary threshold metric with ``greater_is_better``, none of :data:`EXTREME_OBJECTIVES`.
    level : str
        The task's level (``models.schema.LEVELS``): the scores are one per
        ``analysis.aggregate.aggregation_key(level)``.
    aggregation : str
        ``mean_probability``: the threshold is chosen on the scores at the
        task's level, the level it is applied at. ``majority_vote`` is refused: its threshold
        acts on rows, and choosing it needs the vote at every candidate.

    Returns
    -------
    float
        Among the candidate thresholds (the observed person scores) the one
        with the best objective; on a tie, values ``models.schema.scores_tie``
        counts as one score, the highest (the most conservative call), so
        Youden's J and balanced accuracy, (J + 1) / 2, choose the same one. A
        candidate at which the objective is undefined (its function raises
        ``ValueError``) is skipped, never scored as a number standing in for
        it; none of the objectives admitted today is undefined anywhere on a
        tuning fold of both classes (precision, undefined where nobody is
        decided positive, is one of :data:`EXTREME_OBJECTIVES`). Youden's J
        comes from ``sklearn.metrics.roc_curve``.

    Raises
    ------
    SchemaError
        Several rungs, a matched reading, an unknown objective, a tuning fold
        without both classes, or an objective undefined at every candidate.
    """
    _check_objective(objective)
    if aggregation != "mean_probability":
        raise schema.SchemaError("tune_threshold chooses on person scores: aggregation must be "
                                 "'mean_probability'")
    if rows["rung"].nunique() > 1 or (rows["analysis"] != "unmatched").any():
        raise schema.SchemaError("tune_threshold takes one rung's unmatched rows")
    people = aggregate_mod.aggregate(rows, method=aggregation, level=level)
    y = (people["target"] == positive_class).to_numpy(dtype=int)
    s = people["value"].to_numpy(dtype="float64")
    if y.min(initial=1) == y.max(initial=0):
        raise schema.SchemaError("tune_threshold: the tuning fold needs people of both classes")
    if objective == YOUDEN:
        from sklearn.metrics import roc_curve

        fpr, tpr, cuts = roc_curve(y, s, drop_intermediate=False)
        finite = np.isfinite(cuts)
        # roc_curve lists thresholds from the highest down, as the candidates below are.
        return float(cuts[finite][_highest_best((tpr - fpr)[finite])])
    metric = registry.get_metric(objective, schema.BINARY)
    candidates = np.unique(s)[::-1]
    values = np.array([_objective_at(metric, y, s, c) for c in candidates])
    if not np.isfinite(values).any():
        raise schema.SchemaError(f"tune_threshold: {objective!r} is undefined at every candidate threshold")
    return float(candidates[_highest_best(values)])


# Two values of an objective are a tie when ``models.schema.scores_tie`` says they are one score (within
# ``models.schema.SCORE_TIE_TOLERANCE``, 1e-12, absolutely or relative to the larger), and the highest cut-off wins it
# (:func:`tune_threshold`). Equal fractions computed by different routes (Youden's J from ``sklearn.metrics.roc_curve``,
# a metric from its own counts) differ in the last bits, near 1e-16; with the tolerance, balanced accuracy, (J + 1) / 2,
# chooses the cut-off Youden's J chooses, ties included. Two different values of these objectives on n scoring units
# (fractions whose denominators are at most 2n) differ by at least 1 / (4n²), above the tolerance while n is under
# 500,000.
def _highest_best(values: np.ndarray) -> int:
    """The position of the best value among candidates listed from the highest cut-off down: the first that ties the
    largest finite value (``models.schema.scores_tie``), so the highest cut-off wins a tie. ``NaN`` (undefined) is
    skipped."""
    best = np.nanmax(values)
    return int(np.flatnonzero(schema.scores_tie(values, best))[0])


def _objective_at(metric: registry.Metric, y: np.ndarray, s: np.ndarray, cut: float) -> float:
    """The objective at one candidate threshold; ``NaN`` where its function raises ``ValueError`` (the value is
    undefined there), so :func:`tune_threshold` skips the candidate. A refusal (``SchemaError``) is raised."""
    try:
        return float(metric.fn(y, s, threshold=cut))
    except schema.SchemaError:
        raise
    except ValueError:
        return float("nan")


def make_thresholds(records: t.Iterable[t.Mapping[str, t.Any]]) -> pd.DataFrame:
    """A thresholds side table (``models.schema.THRESHOLD_COLUMNS``) from dicts, cast and gated."""
    frame = pd.DataFrame(list(records), columns=schema.THRESHOLD_COLUMNS).astype(schema.THRESHOLD_DTYPES)
    schema.assert_thresholds(frame)
    return frame


def resolve_thresholds(
    policy: ThresholdPolicy | None,
    thresholds: pd.DataFrame | None,
    rounds: t.Iterable[tuple[str, int]],
    *,
    output: str,
) -> dict[tuple[str, int], float]:
    """One threshold per (rung, fold) scored, refusing what does not fit the policy.

    ``fixed`` takes its value and refuses a side table (one source per number);
    ``train_prevalence`` and ``tuned`` require the table to hold every (rung,
    fold) scored, for ``output``, under the same policy name. With no policy
    the result is empty.

    Raises
    ------
    SchemaError
    """
    rounds = sorted(set(rounds))
    if policy is None:
        if thresholds is not None:
            raise schema.SchemaError("a thresholds table was given without a threshold policy")
        return {}
    if policy.policy == "fixed":
        if thresholds is not None:
            raise schema.SchemaError(
                "threshold policy 'fixed' takes its value from the spec; a thresholds table "
                "would be a second source for the same number")
        return {key: float(policy.value) for key in rounds}
    if thresholds is None:
        raise schema.SchemaError(
            f"threshold policy {policy.policy!r} needs the experiment's thresholds table "
            "(models.schema.THRESHOLD_COLUMNS): its value comes from outside the scored fold")
    schema.assert_thresholds(thresholds)
    wrong = sorted(set(thresholds["policy"]) - {policy.policy})
    if wrong:
        raise schema.SchemaError(
            f"the thresholds table holds policy {wrong}, but the experiment states {policy.policy!r}")
    table = thresholds[thresholds["output"] == output]
    lookup = {(str(r), int(f)): float(v) for r, f, v in
              zip(table["rung"], table["fold"], table["threshold"])}
    absent = [key for key in rounds if key not in lookup]
    if absent:
        raise schema.SchemaError(
            f"the thresholds table has no row for {len(absent)} (rung, fold) round(s), e.g. "
            f"{absent[0]}, output {output!r}")
    return {key: lookup[key] for key in rounds}
