"""The classification metrics and aggregators as they stood when frozen, held.

Metrics and an aggregator for a further task kind, ``regression``, sit beside them.
Nothing added may
change what exists: every registered (metric, task kind) keeps its name, its
declarations, its value and where it applies; the two aggregators keep their
names, their thresholds and their kinds; the single-run path
(``analysis.evaluate.evaluate_run``) admits exactly the (metric, output kind)
pairs it admitted. A metric's or aggregator's name is a hashed spec value
(``metrics.report``, ``selection.metric``, ``level_aggregation``), so any of
these moving would move ids or change what a recorded experiment means.

The literals below were captured from the registry at the base, before any
change; a test that disagrees with them is a regression, never a snapshot to
refresh.
"""

from __future__ import annotations

import numpy as np
import pytest

from riseup.analysis import aggregate
from riseup.analysis import evaluate
from riseup.analysis.metrics import registry
from riseup.models import schema

_P = ("probability", "score")  # admitted on both scored output kinds
_PROB = ("probability",)  # reads a probability: refused on a score

#: (name, kind) -> (needs_threshold, prevalence_dependent, greater_is_better,
#: needs_probability, reads, output kinds admitted, value, weighted value) at the base.
FROZEN_METRICS: dict[tuple[str, str], tuple] = {
    ("accuracy", "binary"): (True, True, True, False, "decisions", _P, 0.325, 0.36904761904761907),
    ("accuracy", "multiclass"): (False, True, True, False, "decisions", _P, 0.325, 0.34523809523809523),
    ("auprc", "binary"): (False, True, True, False, "scores", _P, 0.46947875762768104, 0.45947740723899255),
    ("auroc", "binary"): (False, False, True, False, "scores", _P, 0.28535353535353536, 0.3159090909090909),
    ("auroc_ovr_macro", "multiclass"): (False, False, True, False, "scores", _P, 0.5144071648655689,
                                        0.4489461087443331),
    ("balanced_accuracy", "binary"): (True, False, True, False, "decisions", _P, 0.31565656565656564,
                                      0.36477272727272725),
    ("balanced_accuracy", "multiclass"): (False, False, True, False, "decisions", _P, 0.3185185185185185,
                                          0.30095238095238097),
    ("brier", "binary"): (False, True, False, True, "scores", _PROB, 0.43396140039501574, 0.414463205958302),
    ("f1", "binary"): (True, True, True, False, "decisions", _P, 0.4, 0.43010752688172044),
    ("f1_macro", "multiclass"): (False, True, True, False, "decisions", _P, 0.3068462401795735,
                                 0.30108225108225106),
    ("fnr", "binary"): (True, False, False, False, "decisions", _P, 0.5909090909090908, 0.5454545454545454),
    ("fpr", "binary"): (True, False, False, False, "decisions", _P, 0.7777777777777778, 0.725),
    ("log_loss", "binary"): (False, True, False, True, "scores", _PROB, 1.2517414908276883, 1.1773672779283717),
    ("log_loss", "multiclass"): (False, True, False, True, "scores", _PROB, 1.5261832177168249,
                                 1.6077802472121385),
    ("precision", "binary"): (True, True, True, False, "decisions", _P, 0.391304347826087, 0.40816326530612246),
    ("precision_macro", "multiclass"): (False, True, True, False, "decisions", _P, 0.3334818775995247,
                                        0.31602022529441887),
    ("recall", "binary"): (True, False, True, False, "decisions", _P, 0.4090909090909091, 0.45454545454545453),
    ("recall_macro", "multiclass"): (False, False, True, False, "decisions", _P, 0.3185185185185185,
                                     0.30095238095238097),
    ("specificity", "binary"): (True, False, True, False, "decisions", _P, 0.2222222222222222, 0.275),
    # The per-class family, resolved as auroc_ovr:<class>: a binary AUROC of one class against the rest.
    ("auroc_ovr:<class>", "multiclass"): (False, False, True, False, "scores", _P, 0.28535353535353536,
                                          0.3159090909090909),
}

#: The classification task kinds at the base: every frozen metric's kind is one of them.
CLASSIFICATION_KINDS: tuple[str, ...] = ("binary", "multiclass")

#: Kinds a frozen metric or aggregator is asked for: the base's, the added ``regression``, and a nonsense one.
ASKED_KINDS: tuple[str, ...] = ("binary", "multiclass", "regression", "vibes")

#: name -> (needs_threshold, kinds) at the base.
FROZEN_AGGREGATORS: dict[str, tuple[bool, tuple[str, ...]]] = {
    "mean_probability": (False, ("binary", "multiclass")),
    "majority_vote": (True, ("binary",)),
}

#: The single-run path's admitted (metric, output kind) pairs at the base; every other pair asked is refused.
FROZEN_EVALUATE_ADMITS: frozenset[tuple[str, str]] = frozenset(
    {("mse", "regression"), ("mse", "error"), ("mae", "regression"), ("mae", "error")})
EVALUATE_ASKED_METRICS: tuple[str, ...] = ("mse", "mae", "rmse", "r2", "auroc", "brier", "banana")


def _data():
    """The fixed data the literals were computed on (seeded; the order of draws is part of it)."""
    rng = np.random.default_rng(20261018)
    yb, sb = rng.integers(0, 2, 40), rng.random(40)
    w = rng.integers(1, 4, 40).astype(float)
    ym, sm = rng.integers(0, 3, 40), rng.dirichlet(np.ones(3), 40)
    return {"binary": (yb, sb), "multiclass": (ym, sm), "w": w}


def _resolve(name: str, kind: str) -> registry.Metric:
    return registry.get_metric(name.replace("<class>", "b"), kind)


def test_the_classification_metrics_registered_are_exactly_the_frozen_ones():
    for kind in CLASSIFICATION_KINDS:
        assert set(registry.metric_names(kind)) == {n for n, k in FROZEN_METRICS if k == kind}, kind


def test_every_frozen_metric_keeps_its_declarations():
    for (name, kind), (threshold, prevalence, greater, probability, reads, *_rest) in FROZEN_METRICS.items():
        metric = _resolve(name, kind)
        assert (metric.needs_threshold, metric.prevalence_dependent, metric.greater_is_better,
                metric.needs_probability, metric.reads) == (threshold, prevalence, greater, probability, reads), \
            (name, kind)
        assert metric.kinds == (kind,) if name.endswith("<class>") else kind in metric.kinds


def test_every_frozen_metric_keeps_its_value_with_and_without_weights():
    data = _data()
    for (name, kind), (*_decl, value, weighted) in FROZEN_METRICS.items():
        metric = _resolve(name, kind)
        y, s = data["binary"] if name.endswith("<class>") else data[kind]
        at = 0.5 if metric.needs_threshold else None
        assert metric.fn(y, s, threshold=at) == pytest.approx(value, rel=1e-12, abs=1e-15), (name, kind)
        assert metric.fn(y, s, sample_weight=data["w"], threshold=at) == pytest.approx(
            weighted, rel=1e-12, abs=1e-15), (name, kind)


def test_every_frozen_metric_applies_where_it_applied_and_is_refused_where_it_was_refused():
    for (name, kind), (*_decl, admitted, _value, _weighted) in FROZEN_METRICS.items():
        asked = name.replace("<class>", "b")
        for task_kind in ASKED_KINDS:
            if (name, task_kind) in FROZEN_METRICS:  # accuracy, log_loss, ... are one name in two kinds
                registry.get_metric(asked, task_kind)
            else:
                with pytest.raises(registry.MetricError):
                    registry.get_metric(asked, task_kind)
        registry.get_metric(asked, kind, output_kind=None)
        for output_kind in (*schema.OUTPUT_KINDS, "vibes"):
            if output_kind in admitted:
                registry.get_metric(asked, kind, output_kind=output_kind)
            else:
                with pytest.raises(registry.MetricError):
                    registry.get_metric(asked, kind, output_kind=output_kind)


def test_the_frozen_aggregators_keep_their_names_thresholds_and_kinds():
    for name, (threshold, kinds) in FROZEN_AGGREGATORS.items():
        aggregator = aggregate.AGGREGATORS[name]
        assert (aggregator.name, aggregator.needs_threshold, tuple(aggregator.kinds)) == (name, threshold, kinds)
        for task_kind in ASKED_KINDS:
            if task_kind in kinds:
                assert aggregate.get_aggregator(name, task_kind) is aggregator
            else:
                with pytest.raises(schema.SchemaError):
                    aggregate.get_aggregator(name, task_kind)


def test_no_new_aggregator_applies_to_a_classification_task():
    for name, aggregator in aggregate.AGGREGATORS.items():
        if name not in FROZEN_AGGREGATORS:
            assert not set(aggregator.kinds) & set(CLASSIFICATION_KINDS), name


def test_the_single_run_path_admits_exactly_the_pairs_it_admitted(tmp_path):
    for metric in EVALUATE_ASKED_METRICS:
        for output_kind in schema.OUTPUT_KINDS:
            try:
                evaluate.evaluate_run(tmp_path, "predict-0123456789abcdef", None, output_kind=output_kind,
                                      metrics=(metric,))
            except schema.SchemaError as error:
                refused = "do not apply" in str(error)
            except FileNotFoundError:
                refused = False  # past the applicability check, at the read of a run that is not there
            assert refused == ((metric, output_kind) not in FROZEN_EVALUATE_ADMITS), (metric, output_kind)
