"""``--keep-scoring-models`` at the experiment runner.

What the flag does to the run tree is pinned in ``tests/models/test_keep_scoring_models.py``; here,
what the runner adds, on the parts root (``tests/models/_parts_root.py``):

- the flag is carried as ``ExperimentOptions.keep_scoring_models``, off by default;
- ``--weights-budget-gib`` counts the scoring models: a budget the experiment keeps within without the
  flag refuses it with the flag, ``--dry-run`` included, naming the flag;
- the dry run says how many scoring models the run keeps; on an experiment already recorded, how many
  rounds it fits again to save their models (one model trained each);
- run again on a recorded experiment, the flag saves the scoring models (fitted again: same rows, same
  seed, the manifest saying so), claims them under the experiment's id, rewrites nothing else, and
  exits 3 as any recorded experiment does; the next dry run has nothing left to fit;
- refused under ``descriptive`` (exit 1, naming why);
- a clustering rung keeps nothing more, and the plan says so.
"""

from __future__ import annotations

import json
import pathlib
import shutil

import pytest

from riseup.models import experiment as ex
from riseup.models import fit, kept
from riseup.run import experiment as runner
from tests.models import _kept_root as kr
from tests.models import _parts_root as pr

pytest.importorskip("sklearn")

HGB = {"model": "hgb", "params": pr.HGB_FIXED, "sources": ["calendar"]}
RUNGS = {
    "hgb": {**HGB, "seeds": [0, 1]},
    "hgb_permuted": {**HGB, "permute_targets": "persons"},
    "prior": {"model": "dummy_prior", "sources": []},
}
#: The rungs keeping scoring models (the first seed listed, the control, the floor), K = 3 outer rounds each.
KEEPING = ("hgb@seed0", "hgb_permuted", "prior")
N_SCORING = 3 * len(KEEPING)


@pytest.fixture(scope="module")
def base(tmp_path_factory) -> pathlib.Path:
    return pr.write_parts_root(tmp_path_factory.mktemp("keep-scoring-runner") / "root")


def _copy(base: pathlib.Path, where: pathlib.Path) -> pathlib.Path:
    shutil.copytree(base, where)
    return where


def _spec(directory: pathlib.Path, protocol: str = "nested_cv", rungs: dict = RUNGS, **fields) -> pathlib.Path:
    directory.mkdir(parents=True, exist_ok=True)
    return pr.spec(directory, protocol, rungs=rungs, **fields)


def _files(directory: pathlib.Path) -> dict[str, bytes]:
    return {p.relative_to(directory).as_posix(): p.read_bytes() for p in sorted(directory.rglob("*")) if p.is_file()}


def test_the_flag_is_carried_as_an_option_off_by_default(tmp_path):
    common = ["--data-root", str(tmp_path), "--experiment", "x.json"]
    assert runner._options(runner.get_args(common)).keep_scoring_models is False
    assert runner._options(runner.get_args([*common, "--keep-scoring-models"])).keep_scoring_models is True


def test_the_weights_budget_counts_the_scoring_models(base, tmp_path):
    spec_path = _spec(tmp_path / "specs")
    spec = ex.load_experiment(spec_path)
    without = ex.plan_experiment(base, spec).weights_bytes
    with_flag = ex.plan_experiment(base, spec, options=ex.ExperimentOptions(keep_scoring_models=True)).weights_bytes
    assert with_flag > without > 0
    budget = f"{(with_flag + without) / 2 / 1024 ** 3:.12g}"
    assert kr.run_experiment(base, spec_path, "--dry-run", "--weights-budget-gib", budget) == 0
    assert kr.run_experiment(base, spec_path, "--dry-run", "--weights-budget-gib", budget,
                             "--keep-scoring-models") == 1


def test_a_recorded_experiment_run_again_with_the_flag_saves_its_scoring_models_and_exits_3(base, tmp_path, capsys):
    root = _copy(base, tmp_path / "root")
    spec_path = _spec(tmp_path / "specs")
    assert kr.run_experiment(root, spec_path) == 0
    (analysis_id,) = kr.analysis_ids(root)
    record = kr.record(root, analysis_id)
    scoring = sorted(e["run_id"] for rung in KEEPING for e in record["runs"][rung]
                     if str(e["outer"]) != ex.FINAL_ROUND)
    assert len(scoring) == N_SCORING and not any(kept.holds_model(root, r) for r in scoring)
    analysis, runs_before = _files(root / "analysis"), _files(root / "runs")
    capsys.readouterr()

    # The dry run: how many are kept, and how many rounds are fitted again to save them. It writes nothing.
    assert kr.run_experiment(root, spec_path, "--dry-run", "--keep-scoring-models") == 0
    out = capsys.readouterr().out
    assert f"scoring models   : {N_SCORING} kept" in out
    assert (f"already recorded : {analysis_id}; the run walks its rounds, fits {N_SCORING} round(s) again to save "
            f"their models ({N_SCORING} model(s) trained") in out
    assert _files(root / "runs") == runs_before

    # The run: every scoring model saved and claimed under the experiment's id, nothing else rewritten, exit 3.
    assert kr.run_experiment(root, spec_path, "--keep-scoring-models") == 3
    captured = capsys.readouterr()
    assert f"scoring models   : {N_SCORING} now kept (--keep-scoring-models)" in captured.out
    assert f"experiment {analysis_id} is already recorded" in captured.err
    for round_id in scoring:
        assert kept.holds_model(root, round_id), round_id
        manifest = json.loads((root / "runs" / round_id / "manifest.json").read_text(encoding="utf-8"))
        assert manifest[fit.MODEL_FITTED_AGAIN] is True, round_id
        assert not (root / "runs" / round_id / "kept.json").exists()
    claimed = []
    for path in (root / "runs").glob("task-*/learner-*/kept/scoring-*.json"):
        body = kept.read_scoring_record(path)
        assert body["analysis_id"] == analysis_id
        claimed += body["rounds"]
    assert sorted(claimed) == scoring
    assert _files(root / "analysis") == analysis
    after = _files(root / "runs")
    for name, body in runs_before.items():
        if not name.endswith("manifest.json") or not name.startswith(tuple(f"{r}/" for r in scoring)):
            assert after[name] == body, name

    # Nothing is left to fit.
    assert kr.run_experiment(root, spec_path, "--dry-run", "--keep-scoring-models") == 0
    assert "fits 0 round(s) again" in capsys.readouterr().out


def test_the_flag_is_refused_under_descriptive(base, tmp_path, capsys):
    task = {**{k: v for k, v in pr.TASK.items() if k != "target_rule"}, "task": "trait_unsupervised"}
    body = {"task": task, "protocol": "descriptive", "weighting": "none",
            "level_aggregation": {"units": "key_value", "blocks": "mean"},
            "rungs": {"dummy": {"model": "dummy_cluster", "params": {"n_clusters": 2}}},
            "metrics": {"report": ["ami", "ari", "silhouette"], "threshold_policy": None},
            "bootstrap": {"n": 20, "seed": 0}, "seed": 0}
    path = tmp_path / "describe.json"
    path.write_text(json.dumps(body), encoding="utf-8", newline="\n")
    assert kr.run_experiment(base, path, "--dry-run", "--keep-scoring-models") == 1
    assert "REFUSED: --keep-scoring-models" in capsys.readouterr().err


def test_a_clustering_rung_keeps_nothing_more_and_the_plan_says_so(base, tmp_path, capsys):
    task = {**{k: v for k, v in pr.TASK.items() if k != "target_rule"}, "task": "trait_unsupervised"}
    body = {"task": task, "protocol": "nested_cv", "inner": "holdout", "weighting": "none",
            "level_aggregation": {"units": "key_value", "blocks": "mean"},
            "rungs": {"dummy": {"model": "dummy_cluster", "params": {"n_clusters": 2}}},
            "selection": {"metric": "ami", "level": "participant"},
            "metrics": {"report": ["ami", "ari"], "threshold_policy": None},
            "bootstrap": {"n": 20, "seed": 0}, "seed": 0}
    path = tmp_path / "cluster.json"
    path.write_text(json.dumps(body), encoding="utf-8", newline="\n")
    spec = ex.load_experiment(path)
    plan = ex.plan_experiment(base, spec, options=ex.ExperimentOptions(keep_scoring_models=True))
    assert plan.weights == ex.plan_experiment(base, spec).weights
    assert not ex.scoring_jobs(spec, plan.jobs, keep_scoring_models=True).any()
    assert kr.run_experiment(base, path, "--dry-run", "--keep-scoring-models") == 0
    out = capsys.readouterr().out
    assert "--keep-scoring-models: a clustering rung keeps nothing more" in out
    assert "scoring models   : 0 kept" in out

