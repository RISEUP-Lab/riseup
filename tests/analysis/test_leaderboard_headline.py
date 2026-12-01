"""``analysis.leaderboard.recorded_task_nodes`` and ``headline``: what the Results tab is picked by and shows first."""

from __future__ import annotations

import pytest

from riseup.analysis import leaderboard
from riseup.analysis.io import results as results_io
from tests.analysis import _choice_root as cr

pytest.importorskip("sklearn")


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    directory = tmp_path_factory.mktemp("headline")
    root = cr.write_choice_root(directory / "root")
    recorded = cr.run_experiments(root, directory, which={k: cr.EXPERIMENTS[k] for k in ("first", "third")})
    return root, recorded


def test_the_task_nodes_are_those_experiments_are_recorded_on(tree):
    root, recorded = tree
    nodes = leaderboard.recorded_task_nodes(root)
    assert list(nodes.columns) == ["task_node", "labelling", "split", "n_experiments", "analysis_ids", "protocols"]
    assert nodes["split"].tolist() == [cr.SPLIT]
    assert len(nodes["protocols"].iloc[0]) >= 1
    assert nodes["task_node"].tolist() == [cr.task_node(root)]
    assert nodes["labelling"].tolist() == [cr.LABELLING] and nodes["n_experiments"].tolist() == [2]
    assert sorted(nodes["analysis_ids"].iloc[0]) == sorted(r["analysis_id"] for r in recorded.values())


def test_a_root_with_no_experiment_lists_no_node(tmp_path):
    assert leaderboard.recorded_task_nodes(cr.write_choice_root(tmp_path / "root")).empty


def test_the_headline_is_each_rungs_pooled_result_on_each_scored_subset(tree):
    root, recorded = tree
    results = results_io.read_experiment(root, recorded["first"]["analysis_id"]).results
    stratum, head = leaderboard.headline(results, metric="auroc")
    assert stratum == "all"
    assert set(head["task_set"]) == {"task_select", "task_evaluate"}
    assert set(head["rung"]) == {"by_sex", "by_year", "prior"}
    expected = cr.headline(results, subset="task_evaluate")
    got = head.loc[head["task_set"] == "task_evaluate"].set_index("rung")["value"]
    assert {str(k): float(v) for k, v in got.items()} == pytest.approx(
        {str(k): float(v) for k, v in expected.items()})


def test_a_metric_the_results_do_not_hold_has_no_headline(tree):
    root, recorded = tree
    results = results_io.read_experiment(root, recorded["first"]["analysis_id"]).results
    stratum, head = leaderboard.headline(results, metric="mae")
    assert stratum is None and head.empty
