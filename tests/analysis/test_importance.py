"""The score lent to an explanation's permutation importance (``analysis.importance``).

What it pins, on made-up scored rows whose answers are known (``tests/analysis/_rows.py``):

- its point is exactly what ``analysis.selection.score`` gives the same rows (one definition of a selection
  score), at the person and the unit level;
- its draws are the experiments' bootstrap: people resampled within their class, the same draws on every call,
  and a call on rows that reduce to other people is refused;
- a metric where smaller is better is negated, so a loss is always the baseline minus the shuffled score;
- a threshold metric is refused; the report gives the metric as it reads, with its interval and its counts;
- one round of a pooled explanation draws its people from a stream of its own (``stream``), and no stream gives
  the draws of one set of people as they were drawn before streams existed, bit for bit; ``reading`` gives what
  ``bootstrap.mean_of_rounds`` pools.
"""

from __future__ import annotations

import numpy as np
import pytest

from riseup.analysis import bootstrap, importance, selection
from riseup.models import schema
from tests.analysis._rows import people, value_people


def _unit_rows():
    rows = people(8, 1, score=lambda case, rng: rng.uniform(0.1, 0.8) if case else rng.uniform(0.0, 0.7))
    start = np.datetime64("2031-01-05")
    rows["window_start"] = [start + np.timedelta64(7 * (i % 3), "D") for i in range(len(rows))]
    rows["window_end"] = rows["window_start"] + np.timedelta64(7, "D")
    return rows


def _scorer(**kwargs):
    base = dict(task_kind=schema.BINARY, task_level="participant", metric="auroc", level="participant",
                positive_class="case", aggregation="mean_probability", n_draws=25, seed=0)
    return importance.ImportanceScorer(**{**base, **kwargs})


@pytest.mark.parametrize("level", ["participant", "unit"])
def test_the_point_is_selections_score_of_the_same_rows(level):
    rows = _unit_rows()
    expected = selection.score(rows, metric="auroc", level=level, task_level="participant", task_kind=schema.BINARY,
                               positive_class="case")
    assert _scorer(level=level)(rows)["score"] == expected


def test_the_draws_are_fixed_per_scorer_and_resample_people_within_their_class():
    rows = _unit_rows()
    scorer = _scorer()
    first, second = scorer(rows), scorer(rows)
    assert first == second and len(first) == 26
    assert len({round(v, 12) for k, v in first.items() if k != "score"}) > 1  # the draws differ from one another
    weights = scorer._weights
    assert weights.shape == (25, 16)
    cases = np.array([c.split("-")[1] == "case" for c in scorer._clusters])
    assert (weights[:, cases].sum(axis=1) == cases.sum()).all()  # each class keeps its count in every draw
    other = rows.loc[~rows["participant_id"].str.endswith("-0")]
    with pytest.raises(ValueError, match="one set of scoring keys"):
        scorer(other)


def test_a_metric_where_smaller_is_better_is_negated():
    rows = value_people({"model": lambda i: i + 1.0}, folds=1, n=8)
    scorer = importance.ImportanceScorer(task_kind=schema.REGRESSION, task_level="participant", metric="mae",
                                         level="participant", positive_class=None, aggregation="mean_value",
                                         n_draws=5, seed=0)
    scored = scorer(rows)
    assert scored["score"] == pytest.approx(-1.0) and not scorer.greater_is_better
    assert scorer.report(rows)["value"] == pytest.approx(1.0)


def test_a_threshold_metric_is_refused_and_the_defaults_are_auroc_and_mae():
    with pytest.raises(ValueError, match="threshold"):
        _scorer(metric="recall")
    assert importance.default_metric(schema.BINARY) == "auroc"
    assert importance.default_metric(schema.REGRESSION) == "mae"


def test_the_report_gives_the_metric_with_its_interval_and_counts():
    rows = _unit_rows()
    report = _scorer().report(rows)
    assert set(report) == {"metric", "level", "value", "ci_low", "ci_high", "n_people", "n_units"}
    assert report["n_people"] == 16 and report["n_units"] == len(rows[list(schema.UNIT_KEY)].drop_duplicates())
    assert report["ci_low"] <= report["value"] <= report["ci_high"]


def test_no_stream_draws_as_before_and_a_stream_draws_its_own_people():
    rows = _unit_rows()
    scorer = _scorer()
    scored = scorer(rows)
    clusters, y, _ = scorer._arrays(rows)
    strata = bootstrap.cluster_strata(clusters, y.astype(np.int64), target_kind="classes")
    before = bootstrap.stratified_cluster_weights(clusters, strata, 25,
                                                  bootstrap.draw_seed(0, "explain", "auroc", "participant"))
    assert np.array_equal(scorer._weights, before)
    streamed = _scorer(stream=2)
    assert streamed(rows)["score"] == scored["score"]
    own = bootstrap.stratified_cluster_weights(clusters, strata, 25,
                                               bootstrap.draw_seed(0, "explain", "auroc", "participant", 2))
    assert np.array_equal(streamed._weights, own) and not np.array_equal(own, before)


def test_the_reading_is_the_report_unrounded_with_its_draws():
    rows = _unit_rows()
    scorer = _scorer()
    with pytest.raises(ValueError, match="none has been scored"):
        _ = scorer.varies
    value, draws, varies = scorer.reading(rows)
    report = scorer.report(rows)
    assert value == report["value"] and varies is True and draws.shape == (25,)
    assert (report["ci_low"], report["ci_high"]) == scorer.interval(draws)
    assert scorer.alpha == importance.ALPHA


def _three_classes():
    from tests.analysis.test_selection import _multiclass

    return _multiclass()


def test_a_per_class_metric_reads_its_class_against_the_rest_as_selection_scores_it():
    """``auroc_ovr:<class>`` reads one class's column against the rest: the point is ``selection.score``'s and every
    draw is a number (the scores' whole matrix used to reach the binary AUROC, which gave NaN)."""
    rows = _three_classes()
    scorer = importance.ImportanceScorer(task_kind=schema.MULTICLASS, task_level="participant", metric="auroc_ovr:b",
                                         level="participant", positive_class=None, aggregation="mean_probability",
                                         n_draws=25, seed=0)
    scored = scorer(rows)
    expected = selection.score(rows, metric="auroc_ovr:b", level="person", task_level="participant",
                               task_kind=schema.MULTICLASS, positive_class=None)
    assert scored["score"] == expected and np.isfinite(expected)
    assert all(np.isfinite(v) for v in scored.values())
    report = scorer.report(rows)
    assert report["value"] == expected and report["ci_low"] <= expected <= report["ci_high"]


def test_a_per_class_metrics_draws_keep_every_class_as_an_experiments_do():
    """The draws are stratified by every class, not by the class against the rest: each of the three keeps its count
    in every draw, as ``analysis.experiment``'s bootstrap keeps them."""
    rows = _three_classes()
    scorer = importance.ImportanceScorer(task_kind=schema.MULTICLASS, task_level="participant", metric="auroc_ovr:b",
                                         level="participant", positive_class=None, aggregation="mean_probability",
                                         n_draws=25, seed=0)
    scorer(rows)
    clusters, y, _ = scorer._arrays(rows)
    strata = bootstrap.cluster_strata(clusters, y.astype(np.int64), target_kind="classes")
    assert np.array_equal(scorer._weights, bootstrap.stratified_cluster_weights(
        clusters, strata, 25, bootstrap.draw_seed(0, "explain", "auroc_ovr:b", "participant")))
    for cls in ("a", "b", "c"):
        members = np.array([c.startswith(cls) for c in scorer._clusters])
        assert (scorer._weights[:, members].sum(axis=1) == members.sum()).all()


def test_one_vs_rest_reads_one_class_against_the_rest_and_leaves_any_other_metric_as_it_is():
    from riseup.analysis.metrics import registry
    from riseup.preprocessing.schema import SchemaError

    y = np.array([0, 1, 2, 1])
    s = np.array([[0.6, 0.3, 0.1], [0.2, 0.7, 0.1], [0.1, 0.1, 0.8], [0.3, 0.4, 0.3]])
    per_class = registry.get_metric("auroc_ovr:b", schema.MULTICLASS)
    got_y, got_s = selection.one_vs_rest(per_class, y, s, ["a", "b", "c"])
    assert got_y.tolist() == [0, 1, 0, 1] and got_s.tolist() == [0.3, 0.7, 0.1, 0.4]
    macro = registry.get_metric("auroc_ovr_macro", schema.MULTICLASS)
    same_y, same_s = selection.one_vs_rest(macro, y, s, ["a", "b", "c"])
    assert same_y is y and same_s is s
    unknown = "'auroc_ovr:b' names class 'b', which is not among \\['a', 'c', 'd'\\]"
    with pytest.raises(ValueError, match=unknown) as caught:
        selection.one_vs_rest(per_class, y, s, ["a", "c", "d"])
    assert not isinstance(caught.value, SchemaError)  # a failed trial, as before, not a stopped run
