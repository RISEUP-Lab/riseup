"""The metric half of the gate an experiment spec passes.

The gate refuses, with its reason, what a fit would otherwise meet hours in.
Its *model* half -- a model not declared for the task kind, a value or a
range end outside a parameter's domain, scikit-learn's own validation of the
generic rung, a goal that is not a direction -- lives in
``riseup.models.experiment``, which knows the registries of models. Its
*metric* half lives here, because it reads the **metric registry**
(``riseup.analysis.metrics``), which ``riseup.models`` may not import
(``tests/models/test_import_purity.py``), and this package is where the two
layers meet. :func:`check_selection` is what ``experiments.load`` calls after
``check_scoring``, so every refusal below reaches ``--dry-run``:

- the target and every tracked metric must apply to the task kind **and to
  each rung's output** (:data:`OUTPUT_KIND_REFUSAL`): a metric that reads probabilities (``brier``,
  ``log_loss``) is refused on a rung whose model gives uncalibrated scores
  (the generic ``sklearn`` rung on an estimator with ``decision_function``
  only). Whether a metric scores a model is ``models.registry.selection_unscored``,
  the one definition (:func:`selection_unscored` looks up the metric's facts for it);
- **a rung's search must be able to rank its settings** (:data:`UNREPORTED_SEARCH_TARGET`): the criterion it
  searches by -- its own ``selection``, else the experiment's target -- is checked by the same rule, and one the
  model never reports (the floor searched by the silhouette) is refused, since no setting could ever be scored;
- **the target must score at least one model the choice is made among**
  (:data:`NO_COMPETING_SCORED`): a model-reported criterion that a model does not report (the
  silhouette, which the floor never reports) is not refused for that model -- it is fitted and scored, and only
  does not compete --, but where it scores none of them nothing could be chosen;
- **the target reads scores, never decisions**: a metric computed at a
  threshold (``recall``, ``f1``, ...) or from each unit's most probable class
  (a multiclass ``accuracy``) is refused as ``selection.metric``, since the
  setting (a ranking) and the cut-off (a decision about costs) are separate
  choices; such a metric may still be tracked. Which metrics read the scores
  is each metric's own declaration, ``Metric.reads`` in the registry
  (``analysis.metrics.SCORES`` or ``DECISIONS``), the one definition;
- a written ``selection.goal`` must agree with the registry's direction:
  maximising a loss is never intended;
- **the target is a selectable metric** (``Metric.selectable``): a
  calibration reading or ``skill`` (read against another rung) is reported,
  never chosen on; a regression task chooses on ``mae``.
"""

from __future__ import annotations

import typing as t

__all__ = ["NO_COMPETING_SCORED", "OUTPUT_KIND_REFUSAL", "UNREPORTED_SEARCH_TARGET", "check_selection", "message",
           "output_kind_of", "selection_unscored"]

_GOAL_OF = {True: "maximize", False: "minimize"}

#: The refusal of a metric the rung's output cannot give a value to (``models.registry.UNSCORED_OUTPUT_KIND``): the
#: ``rung``, its ``model`` and ``output``, the metric's ``role`` (``the target`` or ``a tracked metric``), its
#: ``metric`` name and ``family``, and the families the output ``admitted`` (``models.schema.metrics_apply_to``).
OUTPUT_KIND_REFUSAL: str = (
    "rung {rung!r} (model {model!r}, which outputs {output!r}): {role} {metric!r} cannot be computed on what this "
    "model outputs: {metric!r} is a {family!r} metric, and an output of kind {output!r} admits only {admitted}. "
    "Choose another metric, or another model")

#: The refusal of a rung that searches its settings by a criterion it never reports (``models.registry``'s
#: ``UNSCORED_NOT_REPORTED``: its own ``selection``, else the experiment's): the ``rung``, its ``model`` and the
#: ``metric``. No setting could be scored, so none could be chosen, in any round.
UNREPORTED_SEARCH_TARGET: str = (
    "rung {rung!r} (model {model!r}) searches its settings by {metric!r}, which this model never reports: no "
    "setting could be scored, so it could never have a model. Search it by a criterion it reports, or give it one "
    "fixed setting")

#: The refusal of a selection metric that scores none of the models the choice is made among: the
#: ``metric``, and each competing model's ``reasons`` (``'<rung>' ('<model>') reports no '<metric>'``, joined by
#: ``"; "``). Every round would choose nothing, and the run would stop once every model is fitted.
NO_COMPETING_SCORED: str = (
    "selection.metric {metric!r} gives none of the models the choice is made among a score on the selection data: "
    "{reasons}. Nothing could be chosen, so the run would stop once every model is fitted. Choose another selection "
    "metric, or add a model it scores")


def selection_unscored(model: str, metric: str, *, task_kind: str, output_kind: str | None = None) -> str | None:
    """Whether ``metric`` gives ``model`` a score on its selection data, and if not, why
    (``models.registry.selection_unscored``, the one definition, handed the metric's facts from the metric
    registry, which ``riseup.models`` may not import).

    Parameters
    ----------
    model : str
        A model's registry key.
    metric : str
        A metric registered for ``task_kind``.
    task_kind : str
        The task's kind (``models.schema.TASK_KINDS``).
    output_kind : str, optional
        What the rung's model outputs (:func:`output_kind_of`); required for a model that is not a clustering
        model.

    Returns
    -------
    str or None
        ``None`` when it scores the model; ``models.registry.UNSCORED_OUTPUT_KIND`` (a configuration mismatch,
        refused by :func:`check_selection`) or ``models.registry.UNSCORED_NOT_REPORTED`` (the model reports no
        such criterion: it is fitted and scored, and does not compete).
    """
    from riseup.analysis.metrics import get_metric
    from riseup.models import registry

    entry = get_metric(metric, task_kind)
    return registry.selection_unscored(model, metric, family=entry.family, model_reported=entry.model_reported,
                                       output_kind=output_kind)


def message(error: BaseException) -> str:
    """An exception's message whole, for a refusal that passes it on.

    ``str`` of a ``KeyError`` quotes its message, so a ``KeyError``'s own text
    is its first argument; every other exception's is ``str(error)``. Never a
    strip of quote characters, which also clips a message that begins with a
    quoted name (``'auroc_ovr_macro' does not apply to a binary task``).
    """
    if isinstance(error, KeyError) and len(error.args) == 1 and isinstance(error.args[0], str):
        return error.args[0]
    return str(error)


def output_kind_of(rung: t.Any) -> str:
    """What a rung's model outputs (``models.schema.SCORED_OUTPUT_KINDS``): ``probability``, ``score`` or
    ``regression``, as the model declares it -- never a default.

    A table model says (``TableModel.output_kind``: the generic ``sklearn``
    rung reads its estimator, ``score`` for one with ``decision_function``
    only); an array model's registry entry declares it
    (``ModelSpec.output_kind``). A search over the estimator's arguments does
    not change which estimator it is.

    Raises
    ------
    ValueError
        A model that declares no output kind.
    """
    from riseup.models import registry

    if rung.input_kind != "table" or rung.level == "key":
        # An array model's, and a clustering model's (its assignment; its n_clusters may
        # be searched, so it is not built here), from its registry entry.
        kind = registry.MODELS.get(rung.model).spec.output_kind
        if kind is None:
            raise ValueError(f"model {rung.model!r} declares no output kind (ModelSpec.output_kind)")
        return str(kind)
    return str(registry.MODELS.build(rung.model, **rung.params).output_kind)


def _output_refusal(rung: t.Any, name: str, *, role: str, family: str, output_kind: str) -> str:
    """:data:`OUTPUT_KIND_REFUSAL` for ``rung`` and metric ``name``, naming the output the metric reads on the
    rung's model (``models.registry.output_read``)."""
    from riseup.models import registry, schema

    output = registry.output_read(rung.model, family, output_kind=output_kind)
    return OUTPUT_KIND_REFUSAL.format(rung=rung.base, model=rung.model, output=output, role=role, metric=name,
                                      family=family, admitted=sorted(schema.metrics_apply_to(output)))


def check_selection(spec: t.Any) -> None:
    """Refuse a target or tracked metric that does not apply, a search by a criterion its model never reports, a
    target that scores no competing model, a decision metric as the target, a goal against the registry (module
    docstring). Nothing is read, nothing fitted.

    Parameters
    ----------
    spec : models.experiment.ExperimentSpec
        A loaded spec; one without ``selection`` (``apply``) has no target to check, and its
        tracked metrics are still checked against each rung's output.

    Raises
    ------
    ValueError
        With the reason: the metric's name, the rung's, what the model outputs, the direction.
    """
    from riseup.analysis.metrics import get_metric
    from riseup.analysis.metrics.registry import SCORES, metric_names

    from riseup.models import registry

    kind = spec.task.kind
    selection = spec.selection or {}
    target = selection.get("metric")
    names = list(dict.fromkeys(([target] if target else []) + list(spec.metrics["report"])))
    try:
        # Each metric must apply to the task kind (check_scoring said so already) and to what each rung outputs
        # (models.registry.selection_unscored); the target must score some model the choice is made among.
        unreported: dict[str, str] = {}
        for rung in spec.rungs:
            output_kind = output_kind_of(rung)
            for name in names:
                role = "the target" if name == target else "a tracked metric"
                try:
                    why = selection_unscored(rung.model, name, task_kind=kind, output_kind=output_kind)
                except (KeyError, ValueError) as error:
                    raise ValueError(f"rung {rung.base!r} ({rung.model!r}, output {output_kind!r}): {role} "
                                     f"{name!r} cannot be computed on it: {error}")
                if why == registry.UNSCORED_OUTPUT_KIND:
                    raise ValueError(_output_refusal(rung, name, role=role, family=get_metric(name, kind).family,
                                                     output_kind=output_kind))
                if why == registry.UNSCORED_NOT_REPORTED and name == target:
                    unreported.setdefault(rung.base, rung.model)
            # What the rung's search ranks its settings by: its own selection (a clustering rung's label-free
            # criterion), else the experiment's target -- through the same rule.
            own = (getattr(rung, "selection", None) or {}).get("metric")
            searched_by = own or target
            if searched_by and spec.protocol in ("single_split", "nested_cv"):
                role = "its own selection metric" if own else "the target"
                try:
                    why = selection_unscored(rung.model, searched_by, task_kind=kind, output_kind=output_kind)
                except (KeyError, ValueError) as error:
                    raise ValueError(f"rung {rung.base!r} ({rung.model!r}, output {output_kind!r}): {role} "
                                     f"{searched_by!r} cannot be computed on it: {error}")
                if why == registry.UNSCORED_OUTPUT_KIND:
                    raise ValueError(_output_refusal(rung, searched_by, role=role,
                                                     family=get_metric(searched_by, kind).family,
                                                     output_kind=output_kind))
                if why == registry.UNSCORED_NOT_REPORTED and rung.search is not None:
                    # Settings that can never be told apart: the rung could never have a model. A rung with one
                    # fixed setting is fitted and scored, and only does not compete (not refused).
                    raise ValueError(UNREPORTED_SEARCH_TARGET.format(rung=rung.base, model=rung.model,
                                                                     metric=searched_by))
        if target and spec.protocol in ("single_split", "nested_cv"):
            from riseup.experiments import pipeline

            competing = {base: info["model"] for base, info in pipeline.choice_rungs(spec).items() if info["competes"]}
            if competing and set(competing) <= set(unreported):
                reasons = "; ".join(f"{base!r} ({model!r}) reports no {target!r}" for base, model in competing.items())
                raise ValueError(NO_COMPETING_SCORED.format(metric=target, reasons=reasons))
        if target:
            metric = get_metric(target, kind)
            if not metric.selectable:
                # A metric never chosen on (calibration's readings, and skill, whose reference rung's
                # predictions no round's selection data hold): the target is chosen among the selectable ones.
                allowed = [n for n in metric_names(kind)
                           if get_metric(n.replace("<class>", "x"), kind).selectable
                           and get_metric(n.replace("<class>", "x"), kind).reads == SCORES]
                raise ValueError(
                    f"selection.metric {target!r} is not one a model is chosen on (Metric.selectable is false): a "
                    f"{kind} task's target is one of {allowed}; track {target!r} in metrics.report instead")
            if metric.reads != SCORES:
                how = ("at a threshold" if metric.needs_threshold else "from each unit's most probable class")
                allowed = [n for n in metric_names(kind) if get_metric(n.replace("<class>", "x"), kind).reads == SCORES]
                raise ValueError(
                    f"selection.metric {target!r} is computed {how}: a decision, and the target reads scores "
                    f"-- the setting is a ranking and the cut-off a separate choice (the threshold "
                    f"policy). A {kind} task's target is one of {allowed}; track {target!r} in metrics.report "
                    "instead")
            goal = selection.get("goal")
            if goal is not None and goal != _GOAL_OF[bool(metric.greater_is_better)]:
                raise ValueError(
                    f"selection.goal {goal!r} contradicts the metric registry: {target!r} is to "
                    f"{_GOAL_OF[bool(metric.greater_is_better)]} (a target's direction comes from the "
                    "registry, never from the spec); drop goal, or write the direction the registry gives")
    except KeyError as error:  # a KeyError's message comes quoted: message() unquotes it, whole
        raise ValueError(message(error)) from error
