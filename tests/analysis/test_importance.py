"""The score lent to an explanation's permutation importance (``analysis.importance``).

What it pins, on made-up scored rows whose answers are known (``tests/analysis/_rows.py``):

- its point is exactly what ``analysis.selection.score`` gives the same rows (one definition of a selection
  score), at the person and the unit level;
- its draws are the experiments' bootstrap: people resampled within their class, the same draws on every call,
  and a call on rows that reduce to other people is refused;
- a metric where smaller is better is negated, so a loss is always the baseline minus the shuffled score;
- a threshold metric is refused; the report gives the metric as it reads, with its interval and its counts.
"""

from __future__ import annotations

import numpy as np
import pytest

from riseup.analysis import importance, selection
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
