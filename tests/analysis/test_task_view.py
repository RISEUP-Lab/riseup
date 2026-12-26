"""The task node's view, one leaderboard across the experiments on one task node.

``analysis.leaderboard.task_view(root, cr.task_node, *, filesystem=None)``
returns a ``pandas.DataFrame``: every learner's winner under one task node, across the
experiments recorded on it, per protocol and target, with how many settings each learner
has tried in total. It displays; the kept model stays each experiment's winner.

Three experiments on one task node (the same task spec and split on the root of
:mod:`tests.analysis._choice_root`), each run through ``riseup.experiments.run``:

- ``first``: ``by_sex``, ``by_year`` and ``prior``, chosen by AUROC;
- ``second``: ``by_year``'s learner searched over two other settings (a grid over ``C``)
  and ``prior``, chosen by AUROC;
- ``third``: ``by_year`` alone, chosen by the Brier score (another target).

So under (``single_split``, ``auroc``) the year learner has tried three settings (one in
the first experiment, two more in the second; the third tries the first's again), the
sex learner one and the base rate one, whichever way "in total" is read (across the task
node, or within the protocol and target); under (``single_split``, ``brier``) only the
year learner appears.

Conventions these tests assume (names assumed beyond the pinned ones):
``cr.task_node`` is the task directory's name under ``runs/`` (``task-<labelling>-<h16>``);
the view has the columns ``protocol``, ``target`` (the target metric's name), ``learner``
(the learner node: its directory name, or a value holding its 16-hex hash) and
``n_settings`` (the distinct settings the learner has tried); one row per (protocol,
target, learner); the winning setting appears in its row by its 16-hex hash. Learners are
told apart on disk by their ``learner.json`` (the inputs each reads).
"""

from __future__ import annotations

import pandas as pd
import pytest

from tests.analysis import _choice_root as cr

pytest.importorskip("sklearn")


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    directory = tmp_path_factory.mktemp("task-view")
    root = cr.write_choice_root(directory / "root")
    recorded = cr.run_experiments(root, directory)
    return root, recorded, cr.task_node(root)


@pytest.fixture(scope="module")
def view(tree):
    from riseup.analysis import leaderboard

    root, _, node = tree
    out = leaderboard.task_view(root, node)
    assert isinstance(out, pd.DataFrame)
    return out


def test_the_experiments_share_one_task_node_whose_learners_hold_their_settings(tree):
    """The premise, from the run tree: one task node, three learners, the year learner's three settings
    beside one each for the other two."""
    root, recorded, node = tree
    assert len({r["analysis_id"] for r in recorded.values()}) == len(cr.EXPERIMENTS)
    nodes = cr.learners(root, node)
    on_disk = {name: len([p for p in directory.glob("setting-*") if p.is_dir()]) for name, directory in nodes.items()}
    assert on_disk == cr.SETTINGS_TRIED


def test_the_view_has_its_columns(view):
    assert cr.VIEW_COLUMNS <= set(view.columns), sorted(view.columns)
    assert len(view)


def test_one_row_per_learner_protocol_and_target(tree, view):
    """Every learner's winner under the node, per protocol and target, across the experiments."""
    root, _, node = tree
    nodes = cr.learners(root, node)
    assert set(view["protocol"].astype(str)) == {"single_split"}
    for target, expected in (("auroc", {"sex", "year", "prior"}), ("brier", {"year"})):
        mine = cr.in_target(view, target)
        found = {name for name, directory in nodes.items() if len(cr.rows_of(mine, directory))}
        assert found == expected, (target, sorted(found))
        for name in expected:
            assert len(cr.rows_of(mine, nodes[name])) == 1, (target, name)
    assert len(view) == 4


def test_the_settings_tried_in_total_across_the_experiments(tree, view):
    """The year learner tried one setting in the first experiment and two in the second."""
    root, _, node = tree
    nodes = cr.learners(root, node)
    auroc = cr.in_target(view, "auroc")
    got = {name: int(cr.rows_of(auroc, directory)["n_settings"].iloc[0]) for name, directory in nodes.items()}
    assert got == cr.SETTINGS_TRIED


def test_the_settings_tried_are_the_run_trees_own_directories(tmp_path):
    """A directory under the node that is no level of the tree (a stray ``learner-notes/``, a ``setting-old/``
    copied aside) is not a learner or a setting tried: the walker's grammar, ``runs.LEVEL_DIR_PATTERNS``."""
    from riseup.analysis import leaderboard
    from riseup.models.io import runs

    h = "0123456789abcdef"
    node = f"task-status-{h}"
    learner = runs.runs_dir(tmp_path) / node / f"learner-dummy-{h}"
    (learner / f"setting-{h}").mkdir(parents=True)
    (learner / "setting-old").mkdir()
    (learner.parent / "learner-notes").mkdir()
    assert leaderboard.settings_tried(tmp_path, node) == {f"learner-dummy-{h}": 1}
    assert leaderboard.TASK_NODE_PATTERN is runs.LEVEL_DIR_PATTERNS["task"]


def test_each_row_names_its_learners_winning_setting(tree, view):
    """The row is the learner's winner: one of the settings it tried, by its hash."""
    root, _, node = tree
    nodes = cr.learners(root, node)
    for name, directory in nodes.items():
        settings = {cr.hash_of(p) for p in directory.glob("setting-*")}
        for _, row in cr.rows_of(view, directory).iterrows():
            hashes = {h for value in row.astype(str) for h in cr.H16.findall(value)}
            assert hashes & settings, (name, row.to_dict())


def test_the_view_reads_only_the_task_node_it_is_given(tree, tmp_path):
    """Another task node on the same root (another split) adds rows to its own view only."""
    from riseup import experiments
    from riseup.analysis import leaderboard
    from riseup.models.data import split_files
    from tests.models import _episodic

    root, _, node = tree
    before = leaderboard.task_view(root, node)
    # The same draw frozen under a second name is a second task node.
    other = "choice_twin_v1"
    split_files.freeze_split(root, other, pd.read_parquet(root / "splits" / f"{cr.SPLIT}.parquet"),
                             provenance={"how": "the test's twin of choice_v1"})
    path = _episodic.experiment_spec(tmp_path, rungs={"by_sex": cr.BY_SEX}, protocol="single_split",
                                     task={**cr.TASK, "split": other}, metrics=("auroc",), name="other.json")
    experiments.run(root, path, progress=False)
    nodes = sorted(p.name for p in (root / "runs").glob("task-*") if p.is_dir())
    assert len(nodes) == 2 and node in nodes, nodes
    after = leaderboard.task_view(root, node)
    pd.testing.assert_frame_equal(after.reset_index(drop=True), before.reset_index(drop=True))
    (twin,) = [n for n in nodes if n != node]
    assert len(leaderboard.task_view(root, twin)) == 1


def test_person_and_its_synonym_participant_are_ranked_together(tmp_path):
    """Two experiments asking the same question, one choosing at level ``participant`` and one at ``person``: the
    two words name one level (``analysis.selection.canonical_level``), so each model has one row, shown at
    ``person``, counting both experiments; the list of experiments says ``person`` for both, so one experiment
    reads one word wherever ``riseup.run.leaderboard`` prints it."""
    from riseup import experiments
    from riseup.analysis import leaderboard

    root = cr.write_choice_root(tmp_path / "root")
    rungs = {"by_sex": cr.BY_SEX, "prior": cr.PRIOR}
    for level in ("participant", "person"):
        path = cr.spec(tmp_path, "single_split", rungs=rungs, name=f"{level}.json",
                       selection={"metric": "auroc", "level": level})
        experiments.run(root, path, progress=False)
    view = leaderboard.task_view(root, cr.task_node(root))
    assert view["level"].tolist() == ["person", "person"]
    assert sorted(view["rung"]) == ["by_sex", "prior"]
    assert view["n_experiments"].tolist() == [2, 2]
    assert leaderboard.experiments_view(root, cr.task_node(root))["level"].tolist() == ["person", "person"]


def test_one_score_stored_as_two_floats_is_a_tie_the_first_experiment_by_id_takes(tmp_path):
    """The same model scored the same in two experiments, its score stored as two floats a unit in the last place
    apart (``models.schema.scores_tie``): the row is the first experiment's by id, not the one whose float is
    higher."""
    import json

    import numpy as np

    from riseup import experiments
    from riseup.analysis import leaderboard

    root = cr.write_choice_root(tmp_path / "root")
    for name, rungs in (("one.json", {"prior": cr.PRIOR, "by_sex": cr.BY_SEX}),
                        ("two.json", {"prior": cr.PRIOR, "by_year": cr.BY_YEAR})):
        experiments.run(root, cr.spec(tmp_path, "single_split", rungs=rungs, name=name), progress=False)
    first, second = sorted(p.name for p in (root / "analysis").iterdir() if p.name.startswith("ex-"))
    scores = []
    for analysis_id in (first, second):
        record = json.loads((root / "analysis" / analysis_id / "record.json").read_text(encoding="utf-8"))
        scores.append(record["overall_choice"]["rungs"]["prior"]["rounds"][0]["score"])
    assert scores[0] == scores[1]
    # Store the first experiment's score one unit in the last place lower, as another order of its sums could.
    path = root / "analysis" / first / "record.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["overall_choice"]["rungs"]["prior"]["rounds"][0]["score"] = float(np.nextafter(scores[0], -np.inf))
    path.write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8", newline="\n")
    view = leaderboard.task_view(root, cr.task_node(root))
    assert view.loc[view["rung"] == "prior", "analysis_id"].tolist() == [first]
