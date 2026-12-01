"""``analysis.clustering`` under case-control sampling, and the pieces of a cluster comparison's record.

What it pins:

- :func:`case_control`: each category's distribution over the clusters, and each cluster's odds ratio
  of every category against a reference, with Woolf's interval (scipy's sample odds ratio), ``None`` on
  a zero cell with the four counts beside it; both unchanged when one category is sampled more;
- :func:`default_reference`: the first category of the file's order that someone read holds;
- :func:`overlap` with no representative sample: no AMI, ARI or enrichment, the case-control readings,
  and the people read (``n_read``, the mix) counted, not zero; ``n_representative`` under each answer;
- :func:`contingency_table` lays out a recorded reading as it lays out the reading;
- :func:`comparison_record` and :func:`comparison_funnel`.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from riseup.analysis import clustering
from riseup.models import schema

Z95 = 1.959963984540054


def _woolf(a, b, c, d):
    ratio = (a * d) / (b * c)
    half = Z95 * math.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    return ratio, math.exp(math.log(ratio) - half), math.exp(math.log(ratio) + half)


def test_two_categories_give_one_odds_ratio_per_cluster_with_woolfs_interval():
    # Cluster 0 holds 7 of the 10 cases and 2 of the 10 controls.
    assignment = [0] * 7 + [1] * 3 + [0] * 2 + [1] * 8
    labels = ["case"] * 10 + ["control"] * 10
    shares, ratios = clustering.case_control(assignment, labels, reference="control")
    assert {(r["cluster"], r["category"]): r["share"] for r in shares} == {
        (0, "case"): 0.7, (0, "control"): 0.2, (1, "case"): 0.3, (1, "control"): 0.8}
    assert [r["category"] for r in ratios] == ["case", "case"] and {r["reference"] for r in ratios} == {"control"}
    first = ratios[0]
    assert (first["a"], first["b"], first["c"], first["d"]) == (7, 3, 2, 8)
    expected = _woolf(7, 3, 2, 8)
    assert first["odds_ratio"] == pytest.approx(expected[0])
    assert (first["ci_low"], first["ci_high"]) == pytest.approx(expected[1:])
    assert ratios[1]["odds_ratio"] == pytest.approx(1 / expected[0])  # cluster 1 is cluster 0's complement


def test_a_zero_cell_gives_no_odds_ratio_and_keeps_its_counts():
    shares, ratios = clustering.case_control([0, 0, 1, 1], ["a", "a", "b", "b"], reference="a")
    assert all(r["odds_ratio"] is None and r["ci_low"] is None and r["ci_high"] is None for r in ratios)
    assert (ratios[0]["a"], ratios[0]["b"], ratios[0]["c"], ratios[0]["d"]) == (0, 2, 2, 0)


def test_odds_ratios_and_column_shares_do_not_move_when_one_category_is_sampled_more():
    rng = np.random.default_rng(3)
    labels = np.array(["a"] * 30 + ["b"] * 30 + ["c"] * 30)
    assignment = rng.integers(0, 3, size=len(labels))
    # Sampling category "c" three times as often (each of its people three times) changes the mix only.
    more = np.concatenate([labels, np.repeat(labels[labels == "c"], 2)])
    more_assigned = np.concatenate([assignment, np.repeat(assignment[labels == "c"], 2)])
    one = clustering.case_control(assignment, labels, reference="a")
    three = clustering.case_control(more_assigned, more, reference="a")
    for left, right in zip(one[0], three[0]):
        assert left["share"] == pytest.approx(right["share"])
    for left, right in zip(one[1], three[1]):
        if left["odds_ratio"] is not None:
            assert left["odds_ratio"] == pytest.approx(right["odds_ratio"])
    # Three categories: each other category against the reference, per cluster; the reference has none.
    assert {(r["cluster"], r["category"]) for r in one[1]} == {(k, c) for k in range(3) for c in ("b", "c")}


def test_the_default_reference_is_the_first_held_in_the_files_order():
    assert clustering.default_reference(["b", "a", "c"], ("c", "a", "b")) == "c"
    assert clustering.default_reference(["b", "a"], ("c", "a", "b")) == "a"  # "c" is held by nobody read
    assert clustering.default_reference(["b", "a"]) == "a"  # no order: the first in sorted order
    assert clustering.default_reference([]) is None


def _assignments(people, clusters):
    return pd.DataFrame({"participant_id": pd.array(people, dtype="string"), "output": schema.ASSIGNMENT_OUTPUT,
                         "value": np.asarray(clusters, dtype="float64")})


def _states(people, states, *, order=None):
    frame = pd.DataFrame({"participant_id": pd.array(people, dtype="string"),
                          "state": pd.array(states, dtype="string")})
    if order is not None:
        frame.attrs[clustering.CATEGORY_ORDER_ATTR] = tuple(order)
    return frame


PEOPLE = [f"p{i:02d}" for i in range(12)]
CLUSTERS = [0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0]
STATES = ["x", "x", "x", "y", "y", "y", "x", "y", "y", "x", None, "x"]  # p10 carries none: unlabelled


def test_case_control_reads_the_people_in_one_category_and_one_cluster_without_ami():
    found = clustering.overlap(_assignments(PEOPLE, CLUSTERS), _states(PEOPLE, STATES, order=("y", "x")),
                               level="participant", representative=None)
    assert found.ami is None and found.ari is None and found.note == clustering.NO_REPRESENTATIVE_GROUPING
    assert found.enrichment == []  # one against the rest moves with the sampling fractions
    assert found.n_read == found.n_participants == 11 and found.n_unlabelled == 1 and found.n_people == 12
    assert found.class_mix == {"x": 6, "y": 5} and found.participants_by_state == {"x": 6, "y": 5}
    assert found.n_representative == 0
    assert {r["reference"] for r in found.odds_ratios} == {"y"}  # the file's order, not the sorted one
    by_cluster = {r["cluster"]: r for r in found.odds_ratios}
    assert (by_cluster[0]["a"], by_cluster[0]["b"], by_cluster[0]["c"], by_cluster[0]["d"]) == (5, 1, 1, 4)
    assert sum(r["n"] for r in found.column_shares if r["category"] == "x") == 6
    record = found.record()
    assert record["odds_ratios"] == found.odds_ratios and record["n_representative"] == 0
    named = clustering.overlap(_assignments(PEOPLE, CLUSTERS), _states(PEOPLE, STATES), level="participant",
                               representative=None, reference_category="x")
    assert {r["reference"] for r in named.odds_ratios} == {"x"}


def test_population_and_column_forms_keep_ami_and_enrichment_and_count_whom_the_answer_marks():
    rows = _assignments(PEOPLE, CLUSTERS)
    everyone = clustering.overlap(rows, _states(PEOPLE, STATES), level="participant", representative=False)
    assert everyone.ami is not None and everyone.enrichment and everyone.odds_ratios == []
    assert everyone.column_shares == [] and everyone.n_representative == 12 and everyone.n_read == 11
    marked = rows.assign(representative=[i % 2 == 0 for i in range(12)])
    some = clustering.overlap(marked, _states(PEOPLE, STATES), level="participant", representative=True)
    assert some.n_representative == 6 and some.n_read == 5  # p10 (unlabelled) is marked, and not read
    assert some.ami is not None and some.odds_ratios == []


def test_a_recorded_reading_lays_out_the_same_contingency_table():
    found = clustering.overlap(_assignments(PEOPLE, CLUSTERS), _states(PEOPLE, STATES), level="participant",
                               representative=False)
    pd.testing.assert_frame_equal(clustering.contingency_table(found.record()), clustering.contingency_table(found))


def _rows(people, clusters, *, rung, fold):
    """Clustering scored rows at level participant, as a scored side holds them: each person's assignment."""
    frame = pd.DataFrame([{"rung": rung, "analysis": "unmatched", "fold": fold, "participant_id": pid,
                           "session_id": pd.NA, "occasion_id": pd.NA, "window_start": pd.Timestamp("2031-01-01"),
                           "window_end": pd.Timestamp("2031-02-01"), "set_id": pd.NA, "role": pd.NA,
                           "representative": True, "output": schema.ASSIGNMENT_OUTPUT, "output_kind": "assignment",
                           "value": float(cluster)} for pid, cluster in zip(people, clusters)])
    return frame.astype(schema.scored_row_dtypes("none"))[schema.scored_row_columns("none")]


def test_comparison_record_lays_out_every_rung_and_fold_and_the_mean():
    people = [f"q{i:02d}" for i in range(20)]
    states = _states(people, ["a" if i % 2 else "b" for i in range(20)])
    rows = pd.concat([_rows(people[:10], [i % 2 for i in range(10)], rung="kmeans", fold=0),
                      _rows(people[10:], [i // 5 for i in range(10)], rung="kmeans", fold=1),
                      _rows(people[:10], [0] * 10, rung="dummy", fold=0),
                      _rows(people[10:], [0] * 5 + [1] * 5, rung="dummy", fold=1)], ignore_index=True)
    reading = clustering.grouping_readings(rows, states, labelling="g", level="participant", representative="all",
                                           target_kind="none", bootstrap_n=10, seed=0)
    laid = clustering.comparison_record(reading, models={"kmeans": "kmeans", "dummy": "dummy_cluster"},
                                        left_out=["kmeans_permuted"])
    assert [(r["rung"], r["fold"], r["model"]) for r in laid["readings"]] == [
        ("kmeans", 0, "kmeans"), ("kmeans", 1, "kmeans"), ("dummy", 0, "dummy_cluster"), ("dummy", 1, "dummy_cluster")]
    assert all(isinstance(r["overlap"], dict) and "contingency" in r["overlap"] for r in laid["readings"])
    assert all(set(row) == set(clustering.GROUPING_SCORE_COLUMNS) for row in laid["scores"])
    assert {row["fold"] for row in laid["scores"]} == {"0", "1", schema.FOLD_ALL}
    assert len(laid["notes"]) == 1 and "kmeans_permuted" in laid["notes"][0]
    # The dummy's fold 0 has one cluster: AMI is 0 there, and its rows carry no NaN (JSON has none).
    assert all(v is None or math.isfinite(v) for row in laid["scores"] for v in (row["value"], row["ci_low"],
                                                                                   row["ci_high"]))


def test_the_funnel_counts_the_files_people_assigned_on_the_side_read():
    rows = _assignments(["p0", "p1", "p2", "p3"], [0, 1, 0, 1])
    states = _states(["p0", "p1", "p2", "p3"], ["x", None, "y", "x"])
    funnel, held = clustering.comparison_funnel(rows, states, ["p0", "p1", "p2", "p9"], level="participant")
    assert funnel == {"in_file": 4, "clustered": 4, "on_side": 3}
    assert held.to_dict() == {"p0": "x", "p1": clustering.UNLABELLED, "p2": "y"}
