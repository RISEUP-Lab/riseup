"""selection.score: the tuning-fold number layer 3 selects models on."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from riseup.analysis import selection
from riseup.models import schema
from tests.analysis._rows import people, scored_rows


def _week(k: int) -> dict:
    start = pd.Timestamp("2020-01-06") + pd.Timedelta(weeks=k)
    return {"window_start": start, "window_end": start + pd.Timedelta(days=7)}


def _rows():
    """Unit rows: each carries its unit's dates."""
    return scored_rows([
        {"fold": 1, "participant_id": "c1", "target": "case", "value": 0.9, **_week(0)},
        {"fold": 1, "participant_id": "c1", "target": "case", "value": 0.1, **_week(1)},  # person mean 0.5
        {"fold": 1, "participant_id": "k1", "target": "control", "value": 0.4, **_week(0)},
        {"fold": 1, "participant_id": "k2", "target": "control", "value": 0.6, **_week(0)},
    ])


def test_person_level_aggregates_first():
    # Person scores: case 0.5; controls 0.4, 0.6 -> AUROC 1/2.
    assert selection.score(_rows(), metric="auroc", level="person", task_level="participant", task_kind=schema.BINARY,
                           positive_class="case") == 0.5


def test_unit_level_scores_rows_as_they_are_with_weights():
    # Rows: case 0.9, 0.1; controls 0.4, 0.6 -> pairs 0.9 beats both, 0.1 neither: 1/2.
    assert selection.score(_rows(), metric="auroc", level="unit", task_level="participant", task_kind=schema.BINARY,
                           positive_class="case") == 0.5
    weighted = selection.score(_rows(), metric="log_loss", level="unit", task_level="participant", task_kind=schema.BINARY,
                               positive_class="case", sample_weight=[0.5, 0.5, 1.0, 1.0])
    assert np.isfinite(weighted)


def test_a_perfect_tuning_fold_scores_one():
    rows = people(5, 1, score=lambda case, rng: 0.8 if case else 0.2)
    assert selection.score(rows, metric="auroc", level="person", task_level="participant", task_kind=schema.BINARY,
                           positive_class="case") == 1.0


def test_refusals():
    rows = _rows()
    kwargs = dict(task_level="participant", task_kind=schema.BINARY, positive_class="case")
    with pytest.raises(schema.SchemaError, match="pass one"):
        selection.score(rows, metric="recall", level="person", **kwargs)
    with pytest.raises(schema.SchemaError, match="unit level"):
        selection.score(rows, metric="auroc", level="person", sample_weight=[1, 1, 1, 1], **kwargs)
    with pytest.raises(schema.SchemaError, match="level must be"):
        selection.score(rows, metric="auroc", level="window", **kwargs)
    with pytest.raises(schema.SchemaError, match="one class only"):
        selection.score(rows[rows["target"] == "control"], metric="auroc", level="person", **kwargs)
    assert selection.score(rows, metric="recall", level="person", threshold=0.5, **kwargs) == 1.0


# --- scores: several metrics in one pass, each exactly what score gives it alone -----------------------------


def _many(n_people: int = 12, seed: int = 0):
    """Unit rows of a binary task: each person several units with drawn scores, every value distinct."""
    rng = np.random.default_rng(seed)
    records = []
    for i in range(n_people):
        case = i % 3 == 0
        for k in range(3):
            records.append({"fold": 0, "participant_id": f"p{i:02d}", "target": "case" if case else "control",
                            "value": float(np.clip(rng.normal(0.6 if case else 0.4, 0.2), 0.01, 0.99)), **_week(k)})
    return scored_rows(records)


BINARY = dict(task_level="participant", task_kind=schema.BINARY, positive_class="case")
SCORE_METRICS = ["auroc", "auprc", "brier", "log_loss"]
CUT_METRICS = ["recall", "specificity", "balanced_accuracy"]


@pytest.mark.parametrize("level", ["person", "participant", "unit"])
@pytest.mark.parametrize("threshold", [None, 0.45])
def test_scores_equals_score_metric_by_metric_bit_for_bit(level, threshold):
    rows = _many()
    names = SCORE_METRICS + (CUT_METRICS if threshold is not None else [])
    got = selection.scores(rows, metrics=names, level=level, threshold=threshold, **BINARY)
    assert list(got) == names
    for name in names:
        alone = selection.score(rows, metric=name, level=level, **BINARY,
                                threshold=threshold if name in CUT_METRICS else None)
        assert got[name] == alone, name  # exact: the same arrays reach the same function


def test_scores_reduces_the_rows_once_whatever_the_number_of_metrics(monkeypatch):
    from riseup.analysis import aggregate

    calls = []
    real = aggregate.aggregate
    monkeypatch.setattr(aggregate, "aggregate", lambda *a, **k: calls.append(1) or real(*a, **k))
    selection.scores(_many(), metrics=SCORE_METRICS + CUT_METRICS, level="person", threshold=0.5, **BINARY)
    # One reduction per threshold in use: the score metrics' (none) and the cut-off metrics' (0.5).
    assert len(calls) == 2
    calls.clear()
    selection.scores(_many(), metrics=SCORE_METRICS, level="person", **BINARY)
    assert len(calls) == 1


def test_scores_refuses_what_score_refuses():
    rows = _many()
    with pytest.raises(schema.SchemaError, match="pass one"):
        selection.scores(rows, metrics=["auroc", "recall"], level="person", **BINARY)
    with pytest.raises(schema.SchemaError, match="named twice"):
        selection.scores(rows, metrics=["auroc", "auroc"], level="person", **BINARY)
    with pytest.raises(schema.SchemaError, match="one class only"):
        selection.scores(rows[rows["target"] == "control"], metrics=["auroc"], level="person", **BINARY)


def test_a_metric_named_twice_is_one_rule_for_selection_and_every_evaluator():
    """A selection score, the experiment's metric check and a clustering's evaluator refuse a metric named twice by
    one rule (``registry.check_named_once``), in one message; none of them writes the refusal again."""
    import inspect

    from riseup.analysis import clustering, experiment
    from riseup.analysis.metrics import registry

    names = ["auroc", "brier", "auroc"]
    with pytest.raises(schema.SchemaError) as rule:
        registry.check_named_once(names)
    with pytest.raises(schema.SchemaError) as scored:
        selection.scores(_many(), metrics=names, level="person", **BINARY)
    with pytest.raises(schema.SchemaError) as checked:
        experiment.check_metrics(names, schema.BINARY, threshold_policy=None, aggregation="mean_probability")
    assert str(scored.value) == str(checked.value) == str(rule.value) == f"a metric is named twice in {names}"
    for module in (selection, experiment, clustering):
        assert "a metric is named twice" not in inspect.getsource(module), module.__name__



def _multiclass(seed: int = 3):
    """Unit rows of a three-class task: one row per unit and class, each unit's probabilities summing to 1."""
    rng = np.random.default_rng(seed)
    records = []
    for cls in ("a", "b", "c"):
        for i in range(6):
            for k in range(2):
                values = rng.random(3)
                for out, value in zip(("a", "b", "c"), values / values.sum()):
                    records.append({"fold": 0, "participant_id": f"{cls}{i}", "target": cls, "label_state": cls,
                                    "output": out, "value": float(value), **_week(k)})
    return scored_rows(records)


MULTICLASS = dict(task_level="participant", task_kind=schema.MULTICLASS, positive_class=None)


@pytest.mark.parametrize("level", ["person", "unit"])
def test_scores_equals_score_on_a_multiclass_task_one_vs_rest_included(level):
    """``scores`` and ``score`` agree on the multiclass branches of the shared computation, bit for bit."""
    rows = _multiclass()
    names = ["auroc_ovr_macro", "auroc_ovr:b", "log_loss"]
    got = selection.scores(rows, metrics=names, level=level, **MULTICLASS)
    for name in names:
        assert got[name] == selection.score(rows, metric=name, level=level, **MULTICLASS), name


def test_scores_equals_score_under_a_majority_vote():
    """``scores`` and ``score`` agree under a vote, which reduces the rows at the threshold, and whose metrics read
    the majority."""
    rows = _many()
    names = ["recall", "specificity", "balanced_accuracy"]
    got = selection.scores(rows, metrics=names, level="person", threshold=0.45, aggregation="majority_vote", **BINARY)
    for name in names:
        assert got[name] == selection.score(rows, metric=name, level="person", threshold=0.45,
                                            aggregation="majority_vote", **BINARY), name


@pytest.mark.parametrize("names", [["auroc"], SCORE_METRICS + CUT_METRICS], ids=["auroc-alone", "every-metric"])
def test_under_a_majority_vote_a_metric_reading_scores_reads_the_vote_at_the_threshold(names):
    """A vote reduces each person's rows at the threshold, so every metric reads the vote, one needing no threshold
    too: the person's score is the share of rows at or above the cut-off. ``scores`` hands every metric the
    threshold, as ``score`` alone does (the lent scorer chooses a vote's models on AUROC by default)."""
    rows = _many()
    got = selection.scores(rows, metrics=names, level="person", threshold=0.45, aggregation="majority_vote", **BINARY)
    assert list(got) == names
    for name in names:
        assert got[name] == selection.score(rows, metric=name, level="person", threshold=0.45,
                                            aggregation="majority_vote", **BINARY), name
