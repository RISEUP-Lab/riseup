"""``python -m riseup.run.leaderboard``, the views printed and written as tables, counts exact.

New prints are exact, with no floor. ``python -m
riseup.run.leaderboard --data-root <root> --task <node> [--out <dir>]`` prints the
views; ``--out`` writes them as tables, with no floor.

The root (:mod:`tests.analysis._choice_root`) **declares a disclosure floor of 20**, and the
leaderboard, like every runner, prints and writes its counts exactly on it, nothing as
``<20`` (RISE UP floors nothing it prints). Two
experiments on one task node (as in ``tests/analysis/test_task_view.py``): the year learner
tries three settings in total, the sex learner and the base rate one each.

Conventions these tests assume: ``--task`` takes the task node's directory
name; the runner is an installed module with ``build_parser``, ``get_args``, ``run`` and
``main`` like every runner, ``main`` returning the exit code; ``--out``
names a directory the runner creates, and the views are written into it as ``.parquet``,
``.csv`` or ``.tsv`` files, one of which is the task view (its ``learner`` and
``n_settings`` columns, as ``analysis.leaderboard.task_view`` returns them).
"""

from __future__ import annotations

import contextlib
import io
import re

import pandas as pd
import pytest

from tests.analysis import _choice_root as cr

pytest.importorskip("sklearn")

FLOORED = re.compile(r"<\s*20\b")
TWO = {name: cr.EXPERIMENTS[name] for name in ("first", "second")}


@pytest.fixture(scope="module")
def floored_tree(tmp_path_factory):
    directory = tmp_path_factory.mktemp("leaderboard-runner")
    root = cr.write_choice_root(directory / "root", disclosure_floor=20)
    cr.run_experiments(root, directory, which=TWO)
    node = cr.task_node(root)
    return root, node, cr.learners(root, node)


def _main(argv) -> tuple[int, str, str]:
    from riseup.run import leaderboard as runner

    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = runner.main([str(a) for a in argv])
        except SystemExit as stop:
            code = stop.code if isinstance(stop.code, int) else 1
    return code, out.getvalue(), err.getvalue()


def test_the_runner_is_an_installed_module_like_every_runner():
    from riseup.run import leaderboard as runner

    for name in ("build_parser", "get_args", "run", "main"):
        assert callable(getattr(runner, name, None)), name
    options = {o for action in runner.build_parser()._actions for o in action.option_strings}
    assert {"--data-root", "--task", "--out"} <= options


def test_it_prints_the_view_with_its_counts_exact(floored_tree):
    root, node, nodes = floored_tree
    code, out, err = _main(["--data-root", root, "--task", node])
    assert code == 0, err[-2000:]
    for name, directory in nodes.items():
        lines = [line for line in out.splitlines() if cr.hash_of(directory) in line]
        assert lines, f"the {name} learner ({directory.name}) is not printed"
        wanted = cr.SETTINGS_TRIED[name]
        assert any(re.search(rf"(?<![\w.]){wanted}(?![\w.])", line) for line in lines), (
            f"the {name} learner's {wanted} setting(s) tried are not on its line: {lines}")
    assert not FLOORED.search(out + err), "a count is printed floored; the leaderboard adds no floor"


def test_out_writes_the_views_as_tables_that_read_back(floored_tree, tmp_path):
    from riseup.analysis import leaderboard

    root, node, nodes = floored_tree
    target = tmp_path / "views"
    code, _, err = _main(["--data-root", root, "--task", node, "--out", target])
    assert code == 0, err[-2000:]
    files = sorted(p for p in target.rglob("*") if p.suffix in (".parquet", ".csv", ".tsv"))
    assert files, f"--out wrote no table under {target}: {sorted(p.name for p in target.rglob('*'))}"
    tables = {}
    for path in files:
        if path.suffix == ".parquet":
            tables[path] = pd.read_parquet(path)
        else:
            tables[path] = pd.read_csv(path, sep="\t" if path.suffix == ".tsv" else ",")
        assert len(tables[path].columns), path.name
    views = [t for t in tables.values() if {"learner", "n_settings"} <= set(t.columns)]
    assert views, f"no table written holds the task view's learner and n_settings: {[p.name for p in files]}"
    expected = leaderboard.task_view(root, node)

    def settings(table: pd.DataFrame) -> dict[str, list[int]]:
        auroc = cr.in_target(table, "auroc") if "target" in table.columns else table
        return {name: sorted(int(v) for v in cr.rows_of(auroc, directory)["n_settings"])
                for name, directory in nodes.items()}

    assert any(settings(t) == settings(expected) for t in views)
    assert settings(expected) == {name: [n] for name, n in cr.SETTINGS_TRIED.items()}
    for path, table in tables.items():
        text = table.astype(str).to_string()
        assert not FLOORED.search(text), f"{path.name} holds a floored count; the leaderboard adds no floor"


def _views(task_kind: str):
    """A hand-built experiments view and task view of one experiment of ``task_kind`` that chose rung ``median``."""
    from riseup.analysis import leaderboard

    experiments = pd.DataFrame([{
        "analysis_id": "ex-0123456789abcdef", "protocol": "single_split", "inner": None,
        "target": "improvement_over_chance", "level": "person", "selection_data": "task_fit+task_select",
        "chosen": "median", "score": 0.12, "tied": "", "among": "median, season", "n_rungs": 2,
        "task_kind": task_kind}], columns=leaderboard.EXPERIMENTS_VIEW_COLUMNS).astype(leaderboard.EXPERIMENTS_VIEW_DTYPES)
    task = pd.DataFrame([{
        "protocol": "single_split", "inner": None, "target": "improvement_over_chance", "level": "person",
        "threshold_policy": None, "learner": f"learner-{rung}-{'0' * 16}", "model": rung, "role": "learner",
        "setting": "0" * 16, "score": score, "setting_score": None, "analysis_id": "ex-0123456789abcdef",
        "rung": rung, "chosen_overall": rung == "median", "n_experiments": 1, "n_settings": 1}
        for rung, score in (("median", 0.12), ("season", 0.08))], columns=leaderboard.TASK_VIEW_COLUMNS)
    return task, experiments


def test_a_novelty_experiments_overall_choice_is_printed_with_its_across_detectors_label(capsys):
    """A novelty experiment's overall choice is one rung across detectors, never its headline (each detector's own
    choice is read): the experiments line and the chosen learner's row both say so; another task kind's are printed
    unlabelled."""
    from riseup.models.novelty.experiment import ACROSS_DETECTORS
    from riseup.run import leaderboard as runner

    runner._print_views(*_views("novelty"), "task-mood-0123456789abcdef")
    out = capsys.readouterr().out
    assert f"overall choice median ({ACROSS_DETECTORS}) 0.120 on task_fit+task_select (2 rungs)" in out
    assert f"(rung median, its overall choice ({ACROSS_DETECTORS}); 1 experiment(s))" in out
    assert out.count(ACROSS_DETECTORS) == 2                                  # the season rung's row is not chosen
    runner._print_views(*_views("binary"), "task-mood-0123456789abcdef")
    out = capsys.readouterr().out
    assert "overall choice median 0.120 on task_fit+task_select (2 rungs)" in out
    assert "(rung median, its overall choice; 1 experiment(s))" in out and ACROSS_DETECTORS not in out
