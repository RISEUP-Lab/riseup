"""The score permutation importance is read by: lent to ``models.explain.explanations``, with its people-resampling draws.

``models`` computes no metric, so an
explanation run is lent its score by the runner (``riseup.run.explain``):
:class:`ImportanceScorer`, called on the explained units' scored rows
(``models.schema.SCORED_ROW_COLUMNS``) after each shuffle of an input. It gives
the task's selection metric -- the experiment's ``selection.metric`` at its
``selection.level``, or :data:`DEFAULT_METRICS` at the participant level when no
experiment names the kept model -- computed exactly as a round's selection data
are (``analysis.selection``: the same aggregation to the task's scoring key, the
same metric registry), over everyone (``"score"``) and under each of
``n_draws`` people-resampling draws (``"draw_<b>"``): **the bootstrap of the
experiment intervals** (``analysis.bootstrap``: people resampled within the
strata of the classes they hold, as weights), drawn once from the first rows
it scores and reused on every call, so each draw scores the same people
before and after a shuffle and the loss's interval is paired. An explanation
pooled over rounds is lent one scorer per round, each with its own ``stream``
of draws (:class:`ImportanceScorer`), and the rounds' readings are pooled by
``analysis.bootstrap.mean_of_rounds``, as the experiments' tables pool their
folds.

A draw's value is the metric's own on the people it holds
(``analysis.metrics.draws.value``), and the draws of one call are scored
together (``analysis.metrics.draws.values``): vectorised across the draws for
the selection metrics that read the scores alone and have a vectorised form
(``draws.VECTORISED``: the defaults, ``auroc`` and ``mae``, among them), so a
call costs about one pass over the draws' weights rather than one
``sklearn.metrics`` call per draw. A per-class metric (``auroc_ovr:<class>``)
has none, and is scored one draw at a time. A vectorised value
can differ from the one-at-a-time value in the last bits, relative to its size:
never by more than ``draws.TOLERANCE`` (1e-12) times the larger of 1 and the
value (``tests/analysis/test_metric_draws.py``).

Every value is **oriented so that greater is better**: a metric where smaller
is better (MAE, the Brier score) is negated, so a loss is always the
baseline's score minus the shuffled one's. :meth:`ImportanceScorer.interval`
is the percentile interval of the experiments' tables, at 95 % (NaN where no
draw can differ from the people scored, ``bootstrap.can_vary``), and
:meth:`ImportanceScorer.report` the score itself on the people explained, with
its interval, for the run's ``metrics.json`` (not negated).
"""

from __future__ import annotations

import typing as t

import numpy as np
import pandas as pd

from riseup.analysis import aggregate as aggregate_mod
from riseup.analysis import bootstrap, selection
from riseup.analysis import experiment as experiment_mod
from riseup.analysis.metrics import draws as draws_mod
from riseup.analysis.metrics import registry
from riseup.models import schema

__all__ = ["ALPHA", "DEFAULT_METRICS", "ImportanceScorer", "default_metric"]

#: The selection metric of each task kind when no experiment names one (AUROC for
#: classes, MAE for values).
DEFAULT_METRICS: dict[str, str] = {schema.BINARY: "auroc", schema.MULTICLASS: "auroc_ovr_macro",
                                   schema.REGRESSION: "mae"}

#: The interval's level: the experiments' own (``analysis.experiment.ALPHA``), so an importance's interval reads as
#: the experiment's tables do.
ALPHA: float = experiment_mod.ALPHA


def default_metric(task_kind: str) -> str:
    """:data:`DEFAULT_METRICS`' metric for ``task_kind`` (``models.schema.TASK_KINDS``)."""
    if task_kind not in DEFAULT_METRICS:
        raise ValueError(f"no default importance metric for task kind {task_kind!r}; kinds: {sorted(DEFAULT_METRICS)}")
    return DEFAULT_METRICS[task_kind]


class ImportanceScorer:
    """The lent score of an explanation run (module docstring).

    Parameters
    ----------
    task_kind : str
        ``models.schema.BINARY``, ``MULTICLASS`` or ``REGRESSION``.
    task_level : str
        The task's level (``models.schema.LEVELS``): the scoring key the rows reduce to.
    metric : str
        A registered metric of ``task_kind`` that reads scores and needs no threshold.
    level : str
        ``analysis.selection.LEVELS``: ``"unit"``, or ``"person"`` / ``"participant"`` (aggregated first).
    positive_class : str or None
    aggregation : str
        The units' aggregation to a scoring key (``analysis.aggregate.AGGREGATORS``).
    n_draws : int
        People-resampling draws, at least 1.
    seed : int
        The draws' seed (``bootstrap.draw_seed``).
    stream : int, optional
        Which stream of draws: ``None`` for one set of people (``bootstrap.draw_seed(seed, "explain", metric,
        level)``); an outer part for one round of a pooled explanation, whose people are drawn from a stream of
        their own (``bootstrap.draw_seed(seed, "explain", metric, level, stream)``).

    Attributes
    ----------
    alpha : float
        The interval's level (:data:`ALPHA`).

    Raises
    ------
    ValueError
        A metric that does not apply, needs a threshold, or is read against another rung's predictions; fewer
        than one draw; an unknown level.
    """

    def __init__(self, *, task_kind: str, task_level: str, metric: str, level: str, positive_class: str | None,
                 aggregation: str, n_draws: int, seed: int, stream: int | None = None) -> None:
        output_kind = "regression" if task_kind == schema.REGRESSION else None
        found = registry.get_metric(metric, task_kind, output_kind=output_kind)
        if found.needs_threshold or found.reference_model is not None:
            raise ValueError(f"metric {metric!r} reads a threshold or another rung's predictions; permutation "
                             "importance is scored by a metric of the scores alone")
        if level not in selection.LEVELS:
            raise ValueError(f"level must be one of {list(selection.LEVELS)}, got {level!r}")
        if task_kind == schema.MULTICLASS and level == "unit":
            raise ValueError("a multiclass task's importance is scored at the person level")
        if int(n_draws) < 1:
            raise ValueError(f"at least one resampling draw, got {n_draws}")
        self.task_kind, self.task_level, self.metric, self.level = task_kind, task_level, metric, level
        self.positive_class, self.n_draws, self.seed = positive_class, int(n_draws), int(seed)
        self.stream = None if stream is None else int(stream)
        self.alpha = ALPHA
        self.greater_is_better = bool(found.greater_is_better)
        self._metric = found
        self._method = aggregate_mod.get_aggregator(aggregation, task_kind).name
        self._clusters: np.ndarray | None = None
        self._classes: list[str] | None = None
        self._weights: np.ndarray | None = None
        self._varies: bool | None = None
        self._keys = [f"draw_{b:05d}" for b in range(self.n_draws)]

    # --- the arrays a metric reads --------------------------------------------------------------

    def _arrays(self, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(clusters, ``y_true``, ``y_score``): one entry per scoring key, or per unit at the unit level."""
        value = self.task_kind == schema.REGRESSION
        schema.assert_scored_rows(rows, level=self.task_level, target_kind="value" if value else "classes")
        if self.level == "unit":
            keep = rows["value"].notna().to_numpy()
            kept = rows.loc[keep]
            y = (kept["target_value"].to_numpy(dtype="float64") if value
                 else (kept["target"] == self.positive_class).to_numpy(dtype=int))
            return kept["participant_id"].astype(str).to_numpy(), y, kept["value"].to_numpy(dtype="float64")
        people = aggregate_mod.aggregate(rows, method=self._method, level=self.task_level)
        if value:
            keys, y, s = selection.value_arrays(people, rows, level=self.task_level)
        else:
            classes = selection.task_classes(rows, self.task_kind, self.positive_class)
            keys, y, s = selection.person_arrays(people, task_kind=self.task_kind, positive_class=self.positive_class,
                                                 classes=classes, level=self.task_level)
            self._classes = classes
        return keys["participant_id"].astype(str).to_numpy(), y, s

    def _draw_weights(self, clusters: np.ndarray, y: np.ndarray) -> np.ndarray:
        if self._weights is None:
            kind = "value" if self.task_kind == schema.REGRESSION else "classes"
            labels = np.zeros(len(y), dtype=np.int64) if kind == "value" else np.asarray(y, dtype=np.int64)
            strata = bootstrap.cluster_strata(clusters, labels, target_kind=kind)
            parts = () if self.stream is None else (self.stream,)
            rng = bootstrap.draw_seed(self.seed, "explain", self.metric, self.level, *parts)
            self._clusters = clusters.copy()
            # Held with each draw's weights contiguous: every call gathers a draw's rows in the order of the scores.
            self._weights = np.ascontiguousarray(
                bootstrap.stratified_cluster_weights(clusters, strata, self.n_draws, rng))
            self._varies = bootstrap.can_vary(clusters, strata)
        elif not np.array_equal(clusters, self._clusters):
            raise ValueError("an importance score is drawn over one set of scoring keys, in one order; these rows "
                             "reduce to another")
        return self._weights

    def _read(self, y: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The arrays the metric reads (``selection.one_vs_rest``): a per-class metric (``auroc_ovr:<class>``) reads
        its class against the rest, as ``selection.score`` scores it. The draws stay stratified by every class, as an
        experiment's are (:meth:`_draw_weights` is given the class indices)."""
        return selection.one_vs_rest(self._metric, y, s, self._classes)

    def _value(self, y: np.ndarray, s: np.ndarray) -> float:
        """The metric over everyone scored (``metrics.draws.value``, no weights)."""
        return draws_mod.value(self._metric, *self._read(y, s))

    def _draws(self, y: np.ndarray, s: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """The metric under each draw (``metrics.draws.values``: the draws scored together where the metric has a
        vectorised form, one at a time otherwise)."""
        return draws_mod.values(self._metric, *self._read(y, s), weights)

    # --- what is lent ---------------------------------------------------------------------------

    def __call__(self, rows: pd.DataFrame) -> dict[str, float]:
        """``{"score": s, "draw_00000": s_0, ...}``: the metric over everyone and under each draw, greater is better."""
        clusters, y, s = self._arrays(rows)
        weights = self._draw_weights(clusters, y)
        sign = 1.0 if self.greater_is_better else -1.0
        out = {"score": sign * self._value(y, s)}
        out.update(zip(self._keys, (sign * self._draws(y, s, weights)).tolist()))
        return out

    def interval(self, draws: np.ndarray) -> tuple[float, float]:
        """The 95 % percentile interval of the finite draws (``bootstrap.percentile_interval``); ``(nan, nan)`` where
        no draw can differ from the people scored (``bootstrap.can_vary``: every stratum holds one person)."""
        if self._varies is False:
            return float("nan"), float("nan")
        return bootstrap.percentile_interval(np.asarray(draws, dtype="float64"), ALPHA)

    @property
    def varies(self) -> bool:
        """Whether a draw can differ from the people scored (``bootstrap.can_vary``), once rows have been scored.

        Raises
        ------
        ValueError
            Nothing scored yet: the draws are made from the first rows scored.
        """
        if self._varies is None:
            raise ValueError("the draws are made from the first rows scored, and none has been scored yet")
        return bool(self._varies)

    def reading(self, rows: pd.DataFrame) -> tuple[float, np.ndarray, bool]:
        """The metric on these rows as it reads (not negated), its value under each draw, and whether a draw can
        differ from the people scored: what ``bootstrap.mean_of_rounds`` pools over rounds."""
        clusters, y, s = self._arrays(rows)
        weights = self._draw_weights(clusters, y)
        return self._value(y, s), self._draws(y, s, weights), self.varies

    def report(self, rows: pd.DataFrame) -> dict[str, t.Any]:
        """The metric on the people explained, as it reads (not negated), with its interval: ``metrics.json``."""
        clusters, y, s = self._arrays(rows)
        value, draws, _ = self.reading(rows)
        low, high = self.interval(draws)
        return {"metric": self.metric, "level": self.level, "value": value,
                "ci_low": None if np.isnan(low) else low, "ci_high": None if np.isnan(high) else high,
                "n_people": int(len(np.unique(clusters))),
                "n_units": int(len(rows[list(schema.UNIT_KEY)].drop_duplicates()))}
