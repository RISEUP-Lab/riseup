"""``analysis.leaderboard.recorded_task_nodes`` and ``headline``: what the Results tab is picked by and shows first.

Also what every record reader refuses alike: a cloud location given without its filesystem (``paths.location``, the
one definition), and a task folder ``runs/`` does not hold, by both views; and the one dtype convention of the
leaderboard functions, their empty frames typed like full ones.
"""

from __future__ import annotations

import pandas as pd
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


def test_the_task_nodes_are_typed_as_the_views_type_their_text_found_or_none(tree, tmp_path):
    """Pandas strings with ``<NA>`` where empty, as ``task_view`` and ``experiments_view`` type theirs; a folder with
    no experiment gives the same columns and types."""
    root, _ = tree
    expected = {"task_node": "string", "labelling": "string", "split": "string", "n_experiments": "int64",
                "analysis_ids": "object", "protocols": "object"}
    found = leaderboard.recorded_task_nodes(root)
    none = leaderboard.recorded_task_nodes(cr.write_choice_root(tmp_path / "root"))
    assert {c: str(t) for c, t in found.dtypes.items()} == expected
    assert {c: str(t) for c, t in none.dtypes.items()} == expected
    assert isinstance(found["analysis_ids"].iloc[0], list)


def test_a_metric_with_no_headline_gives_rows_typed_as_the_results_type_them(tree):
    root, recorded = tree
    results = results_io.read_experiment(root, recorded["first"]["analysis_id"]).results
    _, found = leaderboard.headline(results, metric="auroc")
    _, none = leaderboard.headline(results, metric="mae")
    assert none.empty and list(none.columns) == list(found.columns)
    pd.testing.assert_series_equal(none.dtypes, found.dtypes)


def test_both_views_refuse_a_task_folder_runs_does_not_hold(tree):
    root, _ = tree
    absent = "task-group-0000000000000000"
    with pytest.raises(FileNotFoundError, match="no task node"):
        leaderboard.task_view(root, absent)
    with pytest.raises(FileNotFoundError, match="no task node"):
        leaderboard.experiments_view(root, absent)


@pytest.mark.parametrize("read", [
    lambda root: leaderboard.recorded_task_nodes(root),
    lambda root: leaderboard.task_view(root, "task-group-0000000000000000"),
    lambda root: leaderboard.experiments_view(root, "task-group-0000000000000000"),
    lambda root: results_io.list_experiments(root),
    lambda root: results_io.list_cluster_comparisons(root),
    lambda root: results_io.read_experiment(root, "ex-0000000000000000"),
    lambda root: results_io.read_cluster_comparison(root, "cc-0000000000000000"),
], ids=["recorded_task_nodes", "task_view", "experiments_view", "list_experiments", "list_cluster_comparisons",
        "read_experiment", "read_cluster_comparison"])
def test_every_record_reader_refuses_a_cloud_location_given_without_its_filesystem(read):
    """Never taken as a folder on the local disk, where it would list nothing and read nothing."""
    with pytest.raises(ValueError, match="no filesystem"):
        read("gs://riseup-nowhere/study")
