"""The metric registry: every metric, with what it applies to.

A **metric** here is a named function from the correct answers and a model's
scores to one number. Each one declares the facts below, and those facts -- not
the caller -- decide where it may be computed:

- the **task kinds** it applies to (``models.schema.TASK_KINDS``). A metric
  asked for on the wrong kind is refused;
- its **family** -- the kind of claim it makes: ``discrimination`` (does the
  model order or separate people), ``calibration`` (is a probability right as a
  probability) or ``regression`` (how far a point prediction is from the
  value). Which families an output kind admits is
  ``models.schema.metrics_apply_to``, **the one applicability list**: a metric
  whose family an output does not admit is refused on it. A calibration metric
  (the Brier score, the log loss) therefore reads the value as a probability and
  is refused on an uncalibrated ``score`` (:attr:`Metric.needs_probability` is
  that fact read back from the family, never declared beside it), and a
  regression metric is refused on anything but a point prediction;
- whether it **needs a threshold** -- a cut-off turning a score into a yes/no
  decision (recall, specificity, ...). Such a metric is refused unless the
  caller states a *threshold policy* (``analysis.thresholds``);
- whether it is **prevalence-dependent** -- its value moves with the share of
  positives in the people scored (AUPRC, precision, the Brier score, ...). Such
  a metric is reported on the representative sample only, because the people
  scored may be enriched for cases, and its share of positives
  then means nothing outside it;
- whether it is **spread-dependent** -- its value moves with the spread of the
  target in the people scored (R², skill: the wider the values, the more there
  is to explain), as AUPRC moves with prevalence. Reported on the
  representative sample where the task names one, otherwise on everyone with a
  note in the record; never refused;
- whether it is **selectable** -- may choose a setting at all. A regression's
  calibration readings (the mean error, the slope of observed on predicted)
  have an ideal value but no better direction, so they are reported and never
  chosen on; such a metric declares ``greater_is_better=None``;
- its **reference model**, where its value is relative to another rung's
  predictions for the same rows (skill, against ``dummy_mean``): its function
  then takes them as ``y_reference=``;
- what it **reads** of a model's output: the scores, or a decision made from
  them (:data:`READS`);
- its **chance** value, where a permutation control may be read on it: the
  value its draws centre on when the targets carry nothing (0.5 for AUROC and
  concordance, 0 for the adjusted mutual information and Rand index;
  ``analysis.permutation.read_draws`` tests a control's draws against it);
- whether it is **model-reported** (a clustering's label-free criteria, the
  silhouette and its kin): computed by the
  fitted model on the features (which scored rows never carry) and recorded in
  a round's ``metrics.json``, so it has no function here (``fn`` ``None``) and
  ``analysis.selection`` never computes it.

The classification metrics wrap ``sklearn.metrics`` and the regression metrics
wrap ``sklearn.metrics`` or ``scipy.stats`` wherever an equivalent exists
(wrap a validated computation). Both are imported inside
the functions, so ``import riseup.analysis`` needs no extra installed;
computing a metric does.
"""

from __future__ import annotations

import dataclasses
import inspect
import typing as t

from riseup.models import schema

__all__ = [
    "FAMILIES",
    "ONE_VS_REST_SEPARATOR",
    "Metric",
    "MetricError",
    "check_named_once",
    "family_of",
    "get_metric",
    "metric_names",
    "register",
    "DECISIONS",
    "READS",
    "SCORES",
]

#: Separates a per-class metric from its class: ``auroc_ovr:case`` is the
#: one-vs-rest AUROC of class ``case`` in a multiclass task.
ONE_VS_REST_SEPARATOR: str = ":"

#: The metric families (``models.schema.METRIC_FAMILIES``, the words
#: ``models.schema.metrics_apply_to`` draws from): a metric declaring another is
#: refused, since no output kind could admit it. Read, never restated.
FAMILIES: tuple[str, ...] = schema.METRIC_FAMILIES


class MetricError(schema.SchemaError):
    """A metric that does not exist, does not apply where it was asked for, or is declared wrongly."""


@dataclasses.dataclass(frozen=True)
class Metric:
    """One registered metric.

    Attributes
    ----------
    name : str
    kinds : tuple of str
        The task kinds it applies to.
    needs_threshold : bool
        Computed at a threshold; refused without a threshold policy.
    prevalence_dependent : bool
        Reported on the representative subsample only.
    fn : callable
        ``fn(y_true, y_score, *, sample_weight=None, threshold=None) -> float``,
        and ``y_reference=None`` besides for a regression metric. For a binary
        metric ``y_true`` is 0/1 and ``y_score`` one score per row; for a
        multiclass one ``y_true`` is the class index (into the sorted class
        names) and ``y_score`` an ``(n, k)`` array, one column per class in
        that order; for a regression one both are numbers in the target's
        units. ``sample_weight`` is how the bootstrap resamples: a draw of
        people with replacement is the same computation as integer weights
        (``analysis.bootstrap``). A value that is undefined on the rows given
        (one class only, a constant target for R²) raises ``ValueError``.
    greater_is_better : bool or None
        The direction model selection reads (``analysis.selection``). ``None``
        for a metric with an ideal value but no better direction (the mean
        error, best at 0); only an unselectable metric may declare it.
    one_vs_rest : str or None
        Set on a per-class multiclass metric (``auroc_ovr:<class>``): the
        caller reduces the task to that class against the rest and calls
        ``fn``, a binary function.
    reads : str
        What the metric reads of a model's output (:data:`READS`): the
        **scores** themselves (a ranking metric, a proper score, an error), or
        a **decision** made from them -- at a threshold (``needs_threshold``)
        or at the most probable class. Declared on every metric, no default: a
        search's target must read the scores, and the
        gate (``riseup.experiments.gate``) reads this field to say which may.
    family : str
        The kind of claim it makes, one of :data:`FAMILIES`; checked against
        ``models.schema.metrics_apply_to(output_kind)``, the one list of what
        each output kind admits (:func:`get_metric`). Declared on every
        metric, no default.
    description : str
    selectable : bool
        Whether its value may choose a setting (a search's target, the overall
        choice). Default ``True``. A metric that may not is still reported.
    spread_dependent : bool
        Its value moves with the target's spread in the people scored; reported
        on the representative subsample where the task names one, otherwise on
        everyone with a note. Never refuses, unlike
        ``prevalence_dependent``. Default ``False``.
    reference_model : str or None
        The registry key of the rung whose predictions for the same rows the
        value is relative to (``skill``: ``dummy_mean``); ``fn`` then takes
        them as ``y_reference=``. Default ``None``.
    chance : float or None
        The value a permutation control's draws centre on when its targets
        carry nothing (module docstring); ``None``: no control is read on it.
    model_reported : bool
        Computed by the fitted model, never here (module docstring); ``fn`` is
        ``None``. Default ``False``.
    """

    name: str
    kinds: tuple[str, ...]
    needs_threshold: bool
    prevalence_dependent: bool
    fn: t.Callable[..., float]
    greater_is_better: bool | None = True
    one_vs_rest: str | None = None
    reads: str = dataclasses.field(kw_only=True)
    family: str = dataclasses.field(kw_only=True)
    description: str = ""
    selectable: bool = dataclasses.field(default=True, kw_only=True)
    spread_dependent: bool = dataclasses.field(default=False, kw_only=True)
    reference_model: str | None = dataclasses.field(default=None, kw_only=True)
    chance: float | None = dataclasses.field(default=None, kw_only=True)
    model_reported: bool = dataclasses.field(default=False, kw_only=True)

    def __post_init__(self) -> None:
        if self.model_reported != (self.fn is None):
            raise MetricError(f"metric {self.name!r}: a model-reported metric has no function (fn None), and every "
                              "other one has one")
        if self.reads not in READS:
            raise MetricError(f"metric {self.name!r}: reads is one of {list(READS)}, got {self.reads!r}")
        if self.family not in FAMILIES:
            raise MetricError(
                f"metric {self.name!r}: family is one of {list(FAMILIES)} (models.schema.METRIC_FAMILIES), "
                f"got {self.family!r}")
        if self.needs_threshold and self.reads != DECISIONS:
            raise MetricError(f"metric {self.name!r} is computed at a threshold, so it reads {DECISIONS!r}")
        if self.needs_probability and self.reads != SCORES:
            raise MetricError(f"metric {self.name!r} reads probabilities, so it reads {SCORES!r}")
        if self.greater_is_better is None and self.selectable:
            raise MetricError(
                f"metric {self.name!r} has no better direction (greater_is_better=None), so it cannot choose: "
                "declare selectable=False")
        if self.prevalence_dependent and self.spread_dependent:
            raise MetricError(
                f"metric {self.name!r}: prevalence (a class's share) and spread (a value's) are two targets' "
                "facts; a metric moves with one of them")
        if self.reference_model is not None:
            if not isinstance(self.reference_model, str) or not self.reference_model:
                raise MetricError(f"metric {self.name!r}: reference_model is a registry key, got "
                                  f"{self.reference_model!r}")
            if "y_reference" not in inspect.signature(self.fn).parameters:
                raise MetricError(
                    f"metric {self.name!r} is relative to {self.reference_model!r}'s predictions, so its "
                    "function takes them as y_reference=")

    @property
    def needs_probability(self) -> bool:
        """Reads ``y_score`` as a probability: refused on an output kind of ``score``.

        Read off :attr:`family`: true when a probability output admits the
        family and an uncalibrated score does not
        (``models.schema.metrics_apply_to``). Never declared beside the
        family, so the two cannot disagree.
        """
        return self.family in schema.metrics_apply_to("probability") - schema.metrics_apply_to("score")


#: What a metric reads (:attr:`Metric.reads`): the scores, or decisions made from them.
SCORES: str = "scores"
DECISIONS: str = "decisions"
READS: tuple[str, ...] = (SCORES, DECISIONS)


#: (name, kind) -> Metric. One name may mean the same idea in two kinds
#: (``accuracy`` is binary at a threshold and multiclass at the most probable
#: class), so the kind is part of the key; one name is one family in every kind.
_REGISTRY: dict[tuple[str, str], Metric] = {}

#: Names of per-class multiclass metrics, completed by ``:<class>``.
_ONE_VS_REST: dict[str, Metric] = {}


def register(metric: Metric, *, one_vs_rest_family: bool = False) -> Metric:
    """Add a metric to the registry; a second definition of one (name, kind) raises.

    ``one_vs_rest_family`` registers a binary function as the per-class family
    ``<name>:<class>`` of multiclass tasks instead. A name registered for
    several kinds keeps one family in all of them, since it names one idea
    (:func:`family_of` reads it by name alone).
    """
    if one_vs_rest_family:
        if metric.name in _ONE_VS_REST:
            raise MetricError(f"metric family {metric.name!r} is already registered")
        _ONE_VS_REST[metric.name] = metric
        return metric
    for kind in metric.kinds:
        if kind not in schema.TASK_KINDS:
            raise MetricError(f"unknown task kind {kind!r}; kinds are {list(schema.TASK_KINDS)}")
        if (metric.name, kind) in _REGISTRY:
            raise MetricError(f"metric {metric.name!r} is already registered for {kind!r}")
        other = next((m for (n, _), m in _REGISTRY.items() if n == metric.name), None)
        if other is not None and other.family != metric.family:
            raise MetricError(
                f"metric {metric.name!r} is a {other.family!r} metric already; one name is one family in every "
                f"kind, so it cannot be registered as {metric.family!r} for {kind!r}")
        _REGISTRY[(metric.name, kind)] = metric
    return metric


def metric_names(task_kind: str) -> list[str]:
    """Every metric name that applies to ``task_kind``; per-class families as ``<name>:<class>``."""
    _check_kind(task_kind)
    _load()
    names = sorted(name for name, kind in _REGISTRY if kind == task_kind)
    if task_kind == schema.MULTICLASS:
        names += sorted(f"{name}{ONE_VS_REST_SEPARATOR}<class>" for name in _ONE_VS_REST)
    return names


def check_named_once(metrics: t.Sequence[str]) -> list[str]:
    """Refuse metrics naming one twice; return them as a list.

    The one rule every reader of a list of metrics keeps: the experiment's
    (``analysis.experiment.check_metrics``), a clustering's
    (``analysis.clustering.evaluate``) and a selection score's
    (``analysis.selection.scores``). A metric named twice is either computed
    once and recorded as if asked once, or twice over the same rows: either
    way the list asked for is not the one reported.

    Raises
    ------
    SchemaError
        A metric is named twice, the list given in the message.
    """
    names = list(metrics)
    if len(set(names)) != len(names):
        raise schema.SchemaError(f"a metric is named twice in {names}")
    return names


def family_of(name: str) -> str:
    """The family of the metric registered as ``name``, under whichever task kind (one name is one family).

    For a caller that knows an output kind but no task kind -- the single-run
    path, ``analysis.evaluate.evaluate_run`` -- and checks the family against
    ``models.schema.metrics_apply_to``, the one applicability list.

    Raises
    ------
    MetricError
        ``name`` is not registered under any task kind.
    """
    _load()
    for (registered, _), metric in _REGISTRY.items():
        if registered == name:
            return metric.family
    family, _, cls = name.partition(ONE_VS_REST_SEPARATOR)
    if cls and family in _ONE_VS_REST:
        return _ONE_VS_REST[family].family
    raise MetricError(f"{name!r} is not a registered metric")


def get_metric(name: str, task_kind: str, *, output_kind: str | None = None) -> Metric:
    """The registered metric ``name`` for ``task_kind``, refusing one that does not apply.

    Parameters
    ----------
    name : str
        A registered name, or ``<family>:<class>`` for a per-class multiclass
        metric (``auroc_ovr:case``).
    task_kind : str
        One of ``models.schema.TASK_KINDS``.
    output_kind : str, optional
        What the scored values are (``models.schema.SCORED_OUTPUT_KINDS``).
        When given, a metric whose family the output kind does not admit
        (``models.schema.metrics_apply_to``) is refused: a probability metric
        on a ``score``, a classification metric on a point prediction.

    Raises
    ------
    MetricError
        An unknown name, a metric that does not apply to the kind, or one whose
        family the output kind does not admit. The message lists what does
        apply.
    """
    _check_kind(task_kind)
    _load()
    metric = _REGISTRY.get((name, task_kind))
    if metric is None and ONE_VS_REST_SEPARATOR in name:
        family, _, cls = name.partition(ONE_VS_REST_SEPARATOR)
        base = _ONE_VS_REST.get(family)
        if base is not None and task_kind == schema.MULTICLASS and cls:
            metric = dataclasses.replace(base, name=name, kinds=(schema.MULTICLASS,), one_vs_rest=cls)
    if metric is None:
        known = {n for n, _ in _REGISTRY} | set(_ONE_VS_REST)
        where = "is not a registered metric" if name.partition(ONE_VS_REST_SEPARATOR)[0] not in known \
            else f"does not apply to a {task_kind} task"
        raise MetricError(
            f"{name!r} {where}. Metrics for a {task_kind} task: {metric_names(task_kind)}. "
            "A metric asked for on the wrong task kind is refused rather than coerced.")
    if output_kind is not None:
        if output_kind not in schema.ROUND_OUTPUT_KINDS:
            # A scored row's kinds, and a stream round's (novelty: its scores tables, read by the episode metrics).
            raise MetricError(
                f"unknown output_kind {output_kind!r}; scored rows carry {list(schema.SCORED_OUTPUT_KINDS)} and a "
                f"stream round's scores {schema.NOVELTY!r}")
        families = schema.metrics_apply_to(output_kind)
        if metric.family not in families:
            if metric.needs_probability and output_kind == "score":
                raise MetricError(
                    f"{name!r} reads its scores as probabilities, and these are an uncalibrated "
                    f"{output_kind!r}. Ask for a ranking metric (auroc) instead.")
            raise MetricError(
                f"{name!r} is a {metric.family!r} metric, and a {output_kind!r} output admits "
                f"{sorted(families)} metrics (models.schema.metrics_apply_to). A metric asked for on the wrong "
                "output kind is refused rather than coerced.")
    return metric


def _check_kind(task_kind: str) -> None:
    if task_kind not in schema.TASK_KINDS:
        raise MetricError(f"unknown task kind {task_kind!r}; kinds are {list(schema.TASK_KINDS)}")


def _load() -> None:
    """Import the modules that register the metrics (done once, on first use)."""
    from riseup.analysis.metrics import classification  # noqa: F401
    from riseup.analysis.metrics import clustering  # noqa: F401
    from riseup.analysis.metrics import episodes  # noqa: F401
    from riseup.analysis.metrics import values  # noqa: F401
