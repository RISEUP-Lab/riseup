"""Every registered metric declares what it reads, the one definition the gate ranks a target by.

``Metric.reads`` is ``scores`` (a ranking metric, a proper score) or ``decisions`` (computed at a
threshold or at the most probable class); a search's target must read the scores, so the
gate (``experiments.gate.check_selection``) reads this field rather than a list of its own.
"""

from __future__ import annotations

import dataclasses

import pytest

from riseup.analysis.metrics import registry
from riseup.analysis.metrics.registry import DECISIONS, READS, SCORES, Metric, get_metric, metric_names


def test_every_registered_metric_declares_what_it_reads_consistently():
    registry._load()
    seen = 0
    for kind in ("binary", "multiclass"):
        for name in metric_names(kind):
            metric = get_metric(name.replace("<class>", "case"), kind)
            seen += 1
            assert metric.reads in READS, (name, kind, metric.reads)
            if metric.needs_threshold:
                assert metric.reads == DECISIONS, (name, kind)
            if metric.needs_probability:
                assert metric.reads == SCORES, (name, kind)
    assert seen >= 19
    assert {get_metric(n, "binary").reads for n in ("auroc", "auprc", "brier", "log_loss")} == {SCORES}
    assert {get_metric(n, "binary").reads for n in ("recall", "f1", "accuracy")} == {DECISIONS}
    assert {get_metric(n, "multiclass").reads for n in ("accuracy", "balanced_accuracy", "f1_macro")} == {DECISIONS}
    assert {get_metric(n, "multiclass").reads for n in ("auroc_ovr_macro", "log_loss", "auroc_ovr:case")} == {SCORES}


def test_reads_has_no_default_and_is_checked():
    fields = {f.name: f for f in dataclasses.fields(Metric)}
    assert fields["reads"].default is dataclasses.MISSING and fields["reads"].kw_only
    with pytest.raises(TypeError):
        Metric("x", ("binary",), False, False, lambda *a, **k: 0.0)  # no reads
    with pytest.raises(registry.MetricError, match="reads is one of"):
        Metric("x", ("binary",), False, False, lambda *a, **k: 0.0, reads="ranks", family="discrimination")
    with pytest.raises(registry.MetricError, match="threshold"):
        Metric("x", ("binary",), True, False, lambda *a, **k: 0.0, reads=SCORES, family="discrimination")
    # A metric needs a probability when its family is calibration (read off the family).
    with pytest.raises(registry.MetricError, match="probabilities"):
        Metric("x", ("binary",), False, False, lambda *a, **k: 0.0, reads=DECISIONS, family="calibration")
