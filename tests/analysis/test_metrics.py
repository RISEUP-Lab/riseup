"""The metric registry: what applies where, and values with known answers."""

from __future__ import annotations

import numpy as np
import pytest

from riseup.analysis.metrics import MetricError, get_metric, metric_names
from riseup.models import schema


def test_a_perfect_ranking_scores_one_and_a_reversed_one_zero():
    y = np.array([0, 0, 1, 1])
    auroc = get_metric("auroc", schema.BINARY)
    assert auroc.fn(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert auroc.fn(y, np.array([0.9, 0.8, 0.2, 0.1])) == 0.0


def test_a_random_ranking_scores_about_one_half():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 20_000)
    assert abs(get_metric("auroc", schema.BINARY).fn(y, rng.random(len(y))) - 0.5) < 0.02


def test_a_hand_computed_auroc_counts_ties_as_one_half():
    # Positives 0.8, 0.4; negatives 0.5, 0.4. Pairs: 0.8>0.5, 0.8>0.4, 0.4<0.5, 0.4=0.4 -> 2.5 / 4.
    y = np.array([1, 1, 0, 0])
    assert get_metric("auroc", schema.BINARY).fn(y, np.array([0.8, 0.4, 0.5, 0.4])) == 0.625


def test_threshold_metrics_call_a_row_positive_at_or_above_the_threshold():
    y = np.array([1, 1, 0, 0, 0])
    s = np.array([0.7, 0.5, 0.5, 0.2, 0.1])  # at 0.5: TP 2, FP 1, TN 2, FN 0
    value = {name: get_metric(name, schema.BINARY).fn(y, s, threshold=0.5)
             for name in ("recall", "specificity", "precision", "fpr", "fnr", "accuracy",
                          "balanced_accuracy")}
    assert value["recall"] == 1.0
    assert value["specificity"] == pytest.approx(2 / 3)
    assert value["precision"] == pytest.approx(2 / 3)
    assert value["fpr"] == pytest.approx(1 / 3)
    assert value["fnr"] == 0.0
    assert value["accuracy"] == pytest.approx(4 / 5)
    assert value["balanced_accuracy"] == pytest.approx((1 + 2 / 3) / 2)


def test_precision_with_no_row_decided_positive_is_undefined_never_zero():
    # TP = FP = 0: precision is 0/0, a share of no decisions, which a 0 would pass off as a measured value.
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.4])
    precision = get_metric("precision", schema.BINARY)
    with pytest.raises(ValueError, match="no row is decided positive at this threshold"):
        precision.fn(y, s, threshold=0.9)
    assert precision.fn(y, s, threshold=0.35) == 1.0
    # The one row decided positive weighted 0 (a bootstrap draw that left it out) decides nothing either.
    with pytest.raises(ValueError, match="no row is decided positive"):
        precision.fn(y, s, sample_weight=np.array([1.0, 1.0, 1.0, 0.0]), threshold=0.35)


def test_precision_macro_with_a_class_decided_for_no_row_is_undefined_never_averaged_as_zero():
    macro = get_metric("precision_macro", schema.MULTICLASS)
    scores = np.array([[0.8, 0.1, 0.1], [0.2, 0.7, 0.1], [0.6, 0.3, 0.1], [0.1, 0.8, 0.1]])
    with pytest.raises(ValueError, match=r"no row is decided class \[2\]"):
        macro.fn(np.array([0, 1, 2, 2]), scores)
    # Decided 0, 1, 0, 1, 2 against 0, 1, 2, 2, 2: class 0 1/2, class 1 1/2, class 2 1.
    decided = np.vstack([scores, [[0.1, 0.1, 0.8]]])
    assert macro.fn(np.array([0, 1, 2, 2, 2]), decided) == pytest.approx((1 / 2 + 1 / 2 + 1) / 3)


def test_a_threshold_metric_without_a_threshold_is_refused():
    with pytest.raises(MetricError, match="needs a threshold"):
        get_metric("recall", schema.BINARY).fn(np.array([0, 1]), np.array([0.2, 0.8]))


def test_integer_weights_are_the_same_computation_as_repeated_rows():
    """What lets the bootstrap pass a draw as sample_weight."""
    rng = np.random.default_rng(1)
    y, s = rng.integers(0, 2, 60), rng.random(60)
    w = rng.integers(1, 4, 60)
    repeated = np.repeat(np.arange(60), w)
    for name in ("auroc", "auprc", "brier", "log_loss"):
        fn = get_metric(name, schema.BINARY).fn
        assert fn(y, s, sample_weight=w) == pytest.approx(fn(y[repeated], s[repeated]))
    fn = get_metric("recall", schema.BINARY).fn
    assert fn(y, s, sample_weight=w, threshold=0.5) == pytest.approx(
        fn(y[repeated], s[repeated], threshold=0.5))


def test_each_metric_declares_its_kind_threshold_prevalence_and_probability_needs():
    auroc, auprc, brier = (get_metric(n, schema.BINARY) for n in ("auroc", "auprc", "brier"))
    assert not auroc.needs_threshold and not auroc.prevalence_dependent
    assert auprc.prevalence_dependent
    assert brier.needs_probability and not brier.greater_is_better
    assert get_metric("recall", schema.BINARY).needs_threshold
    assert get_metric("accuracy", schema.MULTICLASS).needs_threshold is False


def test_a_metric_on_the_wrong_task_kind_is_refused():
    with pytest.raises(MetricError, match="does not apply to a binary task"):
        get_metric("auroc_ovr_macro", schema.BINARY)
    with pytest.raises(MetricError, match="not a registered metric"):
        get_metric("auroc_banana", schema.BINARY)
    # regression is a task kind, and auroc does not apply to it.
    with pytest.raises(MetricError, match="does not apply to a regression task"):
        get_metric("auroc", schema.REGRESSION)
    with pytest.raises(MetricError, match="unknown task kind"):
        get_metric("auroc", "vibes")


def test_a_probability_metric_is_refused_on_an_uncalibrated_score():
    with pytest.raises(MetricError, match="uncalibrated"):
        get_metric("brier", schema.BINARY, output_kind="score")
    assert get_metric("auroc", schema.BINARY, output_kind="score").name == "auroc"


def test_multiclass_metrics_read_one_column_per_class_in_sorted_order():
    y = np.array([0, 1, 2, 2])
    s = np.eye(3)[y] * 0.8 + 0.2 / 3
    assert get_metric("auroc_ovr_macro", schema.MULTICLASS).fn(y, s) == 1.0
    assert get_metric("accuracy", schema.MULTICLASS).fn(y, s) == 1.0
    per_class = get_metric("auroc_ovr:b", schema.MULTICLASS)
    assert per_class.one_vs_rest == "b" and per_class.kinds == (schema.MULTICLASS,)


def test_the_names_listed_are_the_names_that_resolve():
    for kind in schema.TASK_KINDS:
        for name in metric_names(kind):
            get_metric(name.replace("<class>", "x"), kind)


def test_the_package_docstring_describes_every_metric_module_as_built():
    from pathlib import Path

    import riseup.analysis.metrics as metrics

    here = Path(metrics.__file__).parent
    modules = sorted(p.stem for p in here.glob("*.py") if p.stem not in {"__init__", "registry"})
    assert modules == ["classification", "clustering", "draws", "episodes", "regression", "values"]
    for name in modules:
        assert f"``{name}`` --" in metrics.__doc__, name
    assert "not written yet" not in metrics.__doc__
    assert {"improvement_over_chance", "hit_rate", "chance_reference", "false_alarms_per_person_year",
            "lead_time_median"} <= set(metric_names(schema.NOVELTY))
