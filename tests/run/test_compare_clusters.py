"""``riseup.run.compare_clusters``: the command line of a cluster comparison.

On the kept-models fixture root with one recorded ``single_split`` clustering and a label file it never
named (``sex``). What it pins:

- exit 0 for a dry run (nothing written; the outcome names the id, ``absent``, the funnel and the bytes to
  read) and for a comparison written (``written_to`` too); a dry run of a recorded one is 0, ``complete``;
- exit 3 for one already recorded, and 0 with ``--overwrite``;
- exit 1 with one line on stderr starting ``REFUSED: `` for a refusal: the clustering's own labelling, a value
  file, the units moved since (``RecordMoved``, a ``ValueError`` caught before the generic exit 2);
- exit 2 for bad arguments (the sampling flags, an empty root) and for a read over the byte budget;
- exit 143 when stopped.
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import signal

import pandas as pd
import pytest

from riseup.experiments import cluster_comparisons as cc
from riseup.preprocessing.io import processes
from riseup.run import _entry
from riseup.run import compare_clusters as runner
from tests.experiments import _analyse_roots as ar
from tests.models import _kept_root as kr


@pytest.fixture(scope="module")
def made(tmp_path_factory) -> tuple[pathlib.Path, str]:
    from riseup import experiments

    base = tmp_path_factory.mktemp("compare-clusters-runner")
    root = kr.write_root(base / "root")
    kr.build_features(root)
    ar.write_sex_labels(root)
    path = ar._clustering_spec(base / "specs", "single", {"kmeans": ar.KMEANS})
    return root, experiments.run(root, path, progress=False).scored["analysis_id"]


def _run(root, analysis_id, *extra, labelling="sex", sampling=("--sampling", "population"), outcome=None,
         monkeypatch=None) -> int:
    if outcome is not None:
        monkeypatch.setenv(_entry.RESULT_ENV, str(outcome))
    return runner.main(["--data-root", str(root), "--experiment-id", analysis_id, "--labelling", labelling,
                        *sampling, *extra])


def _outcome(path: pathlib.Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_a_dry_run_writes_nothing_and_reports_the_id_the_funnel_and_the_bytes(made, tmp_path, monkeypatch):
    root, analysis_id = made
    outcome = tmp_path / "dry.json"
    assert _run(root, analysis_id, "--dry-run", outcome=outcome, monkeypatch=monkeypatch) == 0
    found = _outcome(outcome)
    assert found["exit_code"] == 0 and found["state"] == "absent"
    assert found["comparison_id"].startswith("cc-") and found["bytes_to_read"] > 0
    assert found["funnel"] == {"in_file": kr.N_PEOPLE, "clustered": 12, "on_side": 12}
    assert "written_to" not in found
    assert not list((root / "analysis").glob("cc-*"))


def test_a_comparison_is_written_then_refused_again_and_overwritten(made, tmp_path, monkeypatch, capsys):
    root, analysis_id = made
    written = tmp_path / "written.json"
    assert _run(root, analysis_id, "--sampling-value", "0", sampling=(
        "--sampling", "column", "--sampling-column", "task_fold"), outcome=written, monkeypatch=monkeypatch) == 0
    found = _outcome(written)
    directory = pathlib.Path(found["written_to"])
    assert found["state"] == "complete" and directory.name == found["comparison_id"]
    record = json.loads((directory / "record.json").read_text(encoding="utf-8"))
    assert record["representative"] == {"column": "task_fold", "values": [0]}
    again = tmp_path / "again.json"
    assert _run(root, analysis_id, "--sampling-value", "0", sampling=(
        "--sampling", "column", "--sampling-column", "task_fold"), outcome=again,
        monkeypatch=monkeypatch) == _entry.EXIT_ALREADY_COMPLETE
    assert _outcome(again)["state"] == "complete"
    assert "already recorded" in capsys.readouterr().err
    dry = tmp_path / "dry-again.json"
    assert _run(root, analysis_id, "--sampling-value", "0", "--dry-run", sampling=(
        "--sampling", "column", "--sampling-column", "task_fold"), outcome=dry, monkeypatch=monkeypatch) == 0
    assert _outcome(dry)["state"] == "complete"
    assert _run(root, analysis_id, "--sampling-value", "0", "--overwrite", sampling=(
        "--sampling", "column", "--sampling-column", "task_fold")) == 0


def _refused(capsys) -> str:
    lines = [line for line in capsys.readouterr().err.splitlines() if line.strip()]
    assert len([line for line in lines if line.startswith("REFUSED: ")]) == 1, lines
    return next(line for line in lines if line.startswith("REFUSED: "))


def test_refusals_exit_1_with_one_refused_line(made, tmp_path, capsys):
    root, analysis_id = made
    assert _run(root, analysis_id, labelling=kr.LABELLING) == 1
    assert "own labelling" in _refused(capsys)
    ar.write_value_labels(root, "age")
    try:
        assert _run(root, analysis_id, labelling="age") == 1
        assert "--bands" in _refused(capsys)
    finally:
        (root / "labels" / "age.parquet").unlink()
    assert _run(root, analysis_id, "--sampling-value", "7", sampling=(
        "--sampling", "column", "--sampling-column", "task_fold")) == 1
    assert "holds '7'" in _refused(capsys)
    moved = pathlib.Path(shutil.copytree(root, tmp_path / "moved"))
    rows = pd.read_parquet(moved / "labels" / f"{kr.LABELLING}.parquet")
    rows.loc[rows["participant_id"] != "kp000"].to_parquet(moved / "labels" / f"{kr.LABELLING}.parquet", index=False)
    assert _run(moved, analysis_id) == 1  # RecordMoved, a ValueError, is a refusal, never bad arguments
    assert "Run it again" in _refused(capsys)


@pytest.mark.parametrize("extra, sampling", [
    ((), ("--sampling", "column")),
    (("--sampling-column", "task_fold"), ("--sampling", "population")),
    (("--reference-category", "M"), ("--sampling", "population")),
    ((), ("--sampling", "everyone")),
])
def test_bad_arguments_exit_2(made, extra, sampling):
    root, analysis_id = made
    if sampling[1] == "everyone":
        with pytest.raises(SystemExit) as caught:  # argparse refuses an unknown choice itself
            _run(root, analysis_id, *extra, sampling=sampling)
        assert caught.value.code == 2
        return
    assert _run(root, analysis_id, *extra, sampling=sampling) == 2


def test_an_empty_root_and_a_read_over_the_budget_exit_2(made, capsys):
    root, analysis_id = made
    with pytest.raises(SystemExit) as caught:
        runner.main(["--data-root", "", "--experiment-id", analysis_id, "--labelling", "sex", "--sampling",
                     "population"])
    assert caught.value.code == 2
    assert _run(root, analysis_id, "--byte-budget-gib", "0.000000001") == 2
    assert "would read about" in capsys.readouterr().err


@pytest.mark.skipif(processes.STOP_BY_FILE or not hasattr(signal, "SIGTERM"), reason="no SIGTERM to send")
def test_a_stopped_comparison_exits_143(made, monkeypatch):
    root, analysis_id = made

    def stopped(*args, **kwargs):
        os.kill(os.getpid(), signal.SIGTERM)

    previous = signal.getsignal(signal.SIGTERM)
    monkeypatch.setattr(cc, "plan_cluster_comparison", stopped)
    try:
        with pytest.raises(SystemExit) as caught:
            _run(root, analysis_id)
    finally:
        signal.signal(signal.SIGTERM, previous)
    assert caught.value.code == _entry.EXIT_STOPPED == 143


def test_a_comparison_recorded_by_another_launch_meanwhile_exits_3(made, tmp_path, monkeypatch, capsys):
    import dataclasses

    root, analysis_id = made
    assert _run(root, analysis_id, "--overwrite", sampling=("--sampling", "case-control")) == 0
    plan = cc.plan_cluster_comparison

    def planned_before_the_other_wrote(*args, **kwargs):
        return dataclasses.replace(plan(*args, **kwargs), state="absent")

    monkeypatch.setattr(cc, "plan_cluster_comparison", planned_before_the_other_wrote)
    outcome = tmp_path / "raced.json"
    assert _run(root, analysis_id, sampling=("--sampling", "case-control"), outcome=outcome,
                monkeypatch=monkeypatch) == _entry.EXIT_ALREADY_COMPLETE
    assert _outcome(outcome)["state"] == "complete"
    assert "REFUSED" not in capsys.readouterr().err
    # What the command's help and the writer's docstring say of a race, as it happens: the second stops with 3.
    from riseup.analysis.io import results

    for said in (runner.__doc__, results.write_cluster_comparison.__doc__):
        flat = " ".join(said.split())
        assert "the later one standing" not in flat and "exits 3" in flat, flat


def test_force_full_read_lifts_the_budget_on_the_clusterings_sources(made):
    root, analysis_id = made
    # The split fits (a byte over it, against the GiB conversion's rounding); the sources do not.
    small = ((root / "splits" / f"{kr.SPLIT}.parquet").stat().st_size + 1) / 1024**3
    assert _run(root, analysis_id, "--dry-run", "--byte-budget-gib", repr(small)) == 2
    assert _run(root, analysis_id, "--dry-run", "--byte-budget-gib", repr(small), "--force-full-read") == 0
