"""The metric registry's declarations.

Every metric declares its **family**, the one fact its applicability to an
output kind is read from (``models.schema.metrics_apply_to``, the one list);
``needs_probability`` is read back from it, never declared beside it. Three
declarations default for every classification metric: ``selectable`` (true),
``spread_dependent`` (false) and ``reference_model`` (none).
"""

from __future__ import annotations

import dataclasses

import pytest

from riseup.analysis.metrics import registry
from riseup.analysis.metrics.registry import FAMILIES, SCORES, Metric, MetricError
from riseup.models import schema


def _fn(y_true, y_score, *, sample_weight=None, threshold=None):
    return 0.0


def _relative(y_true, y_score, *, sample_weight=None, threshold=None, y_reference=None):
    return 0.0


def _each_registered():
    registry._load()
    for (name, kind), metric in registry._REGISTRY.items():
        yield name, kind, metric
    for name, metric in registry._ONE_VS_REST.items():
        yield f"{name}:<class>", schema.MULTICLASS, metric


def test_family_is_keyword_only_with_no_default_and_is_checked_against_the_applicability_list():
    fields = {f.name: f for f in dataclasses.fields(Metric)}
    assert fields["family"].kw_only and fields["family"].default is dataclasses.MISSING
    with pytest.raises(TypeError):
        Metric("x", ("binary",), False, False, _fn, reads=SCORES)  # no family
    with pytest.raises(MetricError, match="family is one of"):
        Metric("x", ("binary",), False, False, _fn, reads=SCORES, family="vibes")
    assert FAMILIES is schema.METRIC_FAMILIES
    assert set(FAMILIES) == set().union(*(schema.metrics_apply_to(k) for k in schema.OUTPUT_KINDS))


def test_the_new_declarations_default_as_declared():
    metric = Metric("x", ("binary",), False, False, _fn, reads=SCORES, family="discrimination")
    assert (metric.selectable, metric.spread_dependent, metric.reference_model) == (True, False, None)
    for name in ("selectable", "spread_dependent", "reference_model"):
        assert {f.name: f for f in dataclasses.fields(Metric)}[name].kw_only


def test_every_registered_metric_declares_a_family_some_output_admits():
    for name, kind, metric in _each_registered():
        assert metric.family in FAMILIES, (name, kind)
        assert any(metric.family in schema.metrics_apply_to(k) for k in schema.OUTPUT_KINDS), (name, kind)


def test_needs_probability_is_the_calibration_family_read_back():
    for name, kind, metric in _each_registered():
        assert metric.needs_probability == (metric.family == "calibration"), (name, kind)
    assert "needs_probability" not in {f.name for f in dataclasses.fields(Metric)}


def test_every_classification_metric_keeps_the_defaults():
    for name, kind, metric in _each_registered():
        if kind in (schema.BINARY, schema.MULTICLASS):
            assert metric.selectable and not metric.spread_dependent and metric.reference_model is None, name
            assert metric.family in ("discrimination", "calibration"), name


def test_a_metric_with_no_direction_must_be_unselectable():
    with pytest.raises(MetricError, match="selectable=False"):
        Metric("x", ("binary",), False, False, _fn, greater_is_better=None, reads=SCORES, family="discrimination")
    metric = Metric("x", ("binary",), False, False, _fn, greater_is_better=None, reads=SCORES,
                    family="discrimination", selectable=False)
    assert metric.greater_is_better is None and not metric.selectable


def test_a_metric_moves_with_prevalence_or_with_spread_not_both():
    with pytest.raises(MetricError, match="not both|one of them"):
        Metric("x", ("binary",), False, True, _fn, reads=SCORES, family="discrimination", spread_dependent=True)


def test_a_relative_metric_takes_its_reference_predictions():
    with pytest.raises(MetricError, match="y_reference"):
        Metric("x", ("binary",), False, False, _fn, reads=SCORES, family="discrimination",
               reference_model="dummy_mean")
    with pytest.raises(MetricError, match="registry key"):
        Metric("x", ("binary",), False, False, _relative, reads=SCORES, family="discrimination",
               reference_model="")
    metric = Metric("x", ("binary",), False, False, _relative, reads=SCORES, family="discrimination",
                    reference_model="dummy_mean")
    assert metric.reference_model == "dummy_mean"


def test_one_name_is_one_family_in_every_kind(monkeypatch):
    registry._load()
    monkeypatch.setattr(registry, "_REGISTRY", dict(registry._REGISTRY))
    with pytest.raises(MetricError, match="one name is one family"):
        registry.register(Metric("auroc", ("multiclass",), False, False, _fn, reads=SCORES, family="calibration"))


def test_family_of_reads_a_name_under_any_kind():
    assert registry.family_of("auroc") == "discrimination"
    assert registry.family_of("log_loss") == "calibration"
    assert registry.family_of("auroc_ovr:case") == "discrimination"
    with pytest.raises(MetricError, match="not a registered metric"):
        registry.family_of("banana")
