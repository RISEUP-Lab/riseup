"""Keeping the scoring models: ``ExperimentOptions(keep_scoring_models=True)``, ``--keep-scoring-models``.

A **scoring model** is the model of a round whose predictions an experiment scores on people held out
from it. What it pins, on the parts root (``tests/models/_parts_root.py``: three parts, a calendar
signal, nothing swept):

- under ``nested_cv`` the option keeps each outer round's refit, *K* weight sets per rung and *K* for its
  permutation control, of the **first seed listed** only (a control's first draw); a floor is kept as
  any rung; the final round is kept as before, with its ``kept.json``;
- **no ``kept.json``** beside a scoring round, and a **scoring record** under its learner claiming the
  rounds, ``{"rounds", "analysis_id"}``, its id the experiment's;
- a model saved when its round was fitted carries no ``model_fitted_again``;
- **no experiment id moves**: the same ``analysis_id`` with and without the option;
- **an experiment run without the option keeps exactly what it kept before**: the files under ``runs/``
  are those of a run with the option, but for the scoring rounds' ``model/`` and the scoring records;
- the weights estimate counts the scoring rounds;
- under ``single_split`` an ordinary rung keeps nothing more, and a control keeps its scoring round:
  its refit, or its chosen select round when ``refit`` is false;
- the option is refused under ``descriptive`` and ``apply``, naming why;
- which jobs keep (``models.experiment.keeps_scoring``): never a clustering rung's, a stream rung's or a
  final round's.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib

import pytest

from riseup import experiments
from riseup.models import experiment as ex
from riseup.models import fit, kept
from tests.models import _kept_root as kr
from tests.models import _parts_root as pr

pytest.importorskip("sklearn")

HGB = {"model": "hgb", "params": pr.HGB_FIXED, "sources": ["calendar"]}
RUNGS = {
    "hgb": {**HGB, "seeds": [0, 1]},
    "hgb_permuted": {**HGB, "permute_targets": "persons", "seeds": [0, 1]},
    "prior": {"model": "dummy_prior", "sources": []},
}
#: The rungs keeping scoring models: the first seed listed, a control's first draw, the floor.
KEEPING = ("hgb@seed0", "hgb_permuted@seed0", "prior")
NOT_KEEPING = ("hgb@seed1", "hgb_permuted@seed1")
K = 3


def _options(**fields) -> ex.ExperimentOptions:
    return ex.ExperimentOptions(**fields)


@dataclasses.dataclass(frozen=True)
class Ran:
    root: pathlib.Path
    run: experiments.ExperimentRun

    @property
    def analysis_id(self) -> str:
        return self.run.scored["analysis_id"]

    @property
    def record(self) -> dict:
        return self.run.outcome.record

    def outer_entries(self, rung: str) -> list[dict]:
        return [e for e in self.record["runs"][rung] if str(e["outer"]) != ex.FINAL_ROUND]

    def refits(self, rung: str) -> list[str]:
        return [e["rounds"]["refit"] for e in self.outer_entries(rung)]

    def manifest(self, round_id: str) -> dict:
        return json.loads((self.root / "runs" / round_id / "manifest.json").read_text(encoding="utf-8"))

    def files(self) -> set[str]:
        return {p.relative_to(self.root / "runs").as_posix() for p in (self.root / "runs").rglob("*") if p.is_file()}


def _run(directory: pathlib.Path, *, keep: bool, protocol: str = "nested_cv", rungs: dict = RUNGS,
         **fields) -> Ran:
    root = pr.write_parts_root(directory / "root")
    (directory / "specs").mkdir(parents=True, exist_ok=True)
    path = pr.spec(directory / "specs", protocol, rungs=rungs, **fields)
    run = experiments.run(root, path, progress=False, options=_options(keep_scoring_models=keep))
    return Ran(root, run)


@pytest.fixture(scope="module")
def nested(tmp_path_factory) -> Ran:
    return _run(tmp_path_factory.mktemp("scoring-nested"), keep=True)


@pytest.fixture(scope="module")
def plain(tmp_path_factory) -> Ran:
    """The same experiment on the same data, run without the option."""
    return _run(tmp_path_factory.mktemp("scoring-plain"), keep=False)


# --- nested_cv ------------------------------------------------------------------------------------


def test_each_kept_rung_keeps_k_outer_refits(nested):
    for rung in KEEPING:
        refits = nested.refits(rung)
        assert len(refits) == K and all(refits), rung
        assert [e["run_id"] for e in nested.outer_entries(rung)] == refits, "the scoring round is the refit"
        assert all(kept.holds_model(nested.root, r) for r in refits), rung
    assert nested.run.outcome.scoring_models == {rung: sorted(nested.refits(rung)) for rung in KEEPING}


def test_a_later_seed_and_a_later_draw_keep_no_scoring_model(nested):
    for rung in NOT_KEEPING:
        assert not any(kept.holds_model(nested.root, r) for r in nested.refits(rung)), rung


def test_no_kept_json_beside_a_scoring_round_and_the_final_round_kept_as_before(nested):
    for rung in KEEPING:
        for round_id in nested.refits(rung):
            assert not (nested.root / "runs" / round_id / "kept.json").exists(), round_id
    # The deployable models are the pointers' rounds, each with its kept.json; a control keeps none.
    pointed = kr.kept_by_rung(nested.root, nested.analysis_id)
    assert set(pointed) == {"hgb", "prior"}
    for entry in pointed.values():
        assert (nested.root / "runs" / entry["round"] / "kept.json").is_file()
        assert "-final-" in entry["round"]
    scoring = {r for rung in KEEPING for r in nested.refits(rung)}
    holding = {r.rel for r in kr.holding(nested.root)}
    assert holding == scoring | {e["round"] for e in pointed.values()}


def test_the_scoring_records_claim_exactly_the_scoring_rounds_and_name_the_experiment(nested):
    records = sorted((nested.root / "runs").glob("task-*/learner-*/kept/scoring-*.json"))
    assert records
    claimed: list[str] = []
    for path in records:
        body = kept.read_scoring_record(path)
        assert body["analysis_id"] == nested.analysis_id
        assert all(r.startswith(path.parent.parent.relative_to(nested.root / "runs").as_posix() + "/")
                   for r in body["rounds"]), "a record lists its own learner's rounds"
        claimed += body["rounds"]
    assert sorted(claimed) == sorted(r for rung in KEEPING for r in nested.refits(rung))


def test_a_model_saved_when_its_round_was_fitted_is_not_marked_fitted_again(nested):
    for rung in KEEPING:
        for round_id in nested.refits(rung):
            assert fit.MODEL_FITTED_AGAIN not in nested.manifest(round_id), round_id


def test_the_weights_estimate_counts_the_scoring_rounds(nested, plain):
    with_option, without = nested.run.plan.weights, plain.run.plan.weights
    assert {r: e["sets"] for r, e in without.items()} == {"hgb@seed0": 1, "hgb@seed1": 0, "hgb_permuted@seed0": 0,
                                                          "hgb_permuted@seed1": 0, "prior": 1}
    assert {r: e["sets"] for r, e in with_option.items()} == {"hgb@seed0": 1 + K, "hgb@seed1": 0,
                                                              "hgb_permuted@seed0": K, "hgb_permuted@seed1": 0,
                                                              "prior": 1 + K}
    assert nested.record["weights_estimate"] == with_option


# --- what does not move -----------------------------------------------------------------------------


def test_no_experiment_id_moves(nested, plain):
    assert nested.analysis_id == plain.analysis_id


def test_without_the_option_the_run_keeps_exactly_what_it_kept_before(nested, plain):
    """Only the deployable models are kept, and the run tree holds the same files as the run with the option but
    for the scoring rounds' weights and their records."""
    pointed = kr.kept_by_rung(plain.root, plain.analysis_id)
    assert {r.rel for r in kr.holding(plain.root)} == {e["round"] for e in pointed.values()}
    assert not list((plain.root / "runs").rglob("scoring-*.json"))
    assert plain.run.outcome.scoring_models == {}
    scoring = {r for rung in KEEPING for r in nested.refits(rung)}
    extra = nested.files() - plain.files()
    assert plain.files() <= nested.files()
    assert extra and all(
        any(f.startswith(f"{r}/{kr.MODEL_DIR}/") for r in scoring)
        or (f.split("/")[2] == kr.KEPT_DIRNAME and kept.SCORING_RECORD.fullmatch(f.split("/")[-1]))
        for f in extra), sorted(extra)[:10]


# --- single_split ---------------------------------------------------------------------------------------

SINGLE = {"hgb": HGB, "hgb_permuted": {**HGB, "permute_targets": "persons"}}


@pytest.mark.parametrize("refit", [True, False], ids=["refit", "no-refit"])
def test_under_single_split_a_control_keeps_its_scoring_round_and_a_rung_nothing_more(tmp_path, refit):
    policy = None if refit else {"policy": "tuned", "objective": "youden"}
    ran = _run(tmp_path, keep=True, protocol="single_split", rungs=SINGLE, threshold_policy=policy)
    assert ran.run.plan.spec.raw["refit"] is refit
    (entry,) = ran.record["runs"]["hgb_permuted"]
    scoring = entry["rounds"]["refit"] if refit else entry["run_id"]
    assert scoring == entry["run_id"] and ("-refit-" if refit else "-select-") in scoring
    assert kept.holds_model(ran.root, scoring)
    assert not (ran.root / "runs" / scoring / "kept.json").exists()
    assert ran.run.outcome.scoring_models == {"hgb_permuted": [scoring]}
    (record,) = (ran.root / "runs").glob("task-*/learner-*/kept/scoring-*.json")
    assert kept.read_scoring_record(record) == {"rounds": [scoring], "analysis_id": ran.analysis_id}
    # The ordinary rung: its deployable model and nothing more.
    deployable = kr.kept_by_rung(ran.root, ran.analysis_id)["hgb"]["round"]
    assert {r.rel for r in kr.holding(ran.root)} == {deployable, scoring}
    assert ran.run.plan.weights["hgb"]["sets"] == 1 and ran.run.plan.weights["hgb_permuted"]["sets"] == 1


# --- refused, and kept by no one -------------------------------------------------------------------------


def _descriptive_spec(directory: pathlib.Path) -> pathlib.Path:
    task = {**{k: v for k, v in pr.TASK.items() if k != "target_rule"}, "task": "trait_unsupervised"}
    body = {"task": task, "protocol": "descriptive", "weighting": "none",
            "level_aggregation": {"units": "key_value", "blocks": "mean"},
            "rungs": {"dummy": {"model": "dummy_cluster", "params": {"n_clusters": 2}}},
            "metrics": {"report": ["ami", "ari", "silhouette"], "threshold_policy": None},
            "bootstrap": {"n": 20, "seed": 0}, "seed": 0}
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "describe.json"
    path.write_text(json.dumps(body), encoding="utf-8", newline="\n")
    return path


@pytest.mark.parametrize("protocol", ["descriptive", "apply"])
def test_the_option_is_refused_where_nothing_is_held_out(tmp_path, protocol):
    path = (_descriptive_spec(tmp_path) if protocol == "descriptive"
            else kr.apply_spec(tmp_path, kept={"hgb": "ex-0123456789abcdef/hgb"}))
    spec = ex.load_experiment(path)
    with pytest.raises(ex.ExperimentError, match=rf"--keep-scoring-models.*{protocol!r}.*holding no one out"):
        ex.plan_experiment(tmp_path / "root", spec, options=_options(keep_scoring_models=True))
    assert not (tmp_path / "root").exists()


def test_the_option_is_a_switch():
    assert _options().keep_scoring_models is False
    with pytest.raises(ValueError, match="keep_scoring_models"):
        _options(keep_scoring_models="yes")


def _job(outer, subsets=None) -> dict:
    return {"outer": outer, "subsets": subsets}


def test_which_jobs_keep_a_scoring_model(tmp_path):
    spec = ex.load_experiment(pr.spec(tmp_path, "nested_cv", rungs=RUNGS))
    by = {r.name: r for r in spec.rungs}
    assert ex.keeps_scoring(by["hgb@seed0"], spec, _job(0))
    assert ex.keeps_scoring(by["hgb_permuted@seed0"], spec, _job(2))
    assert ex.keeps_scoring(by["prior"], spec, _job(1))
    assert not ex.keeps_scoring(by["hgb@seed0"], spec, _job(ex.FINAL_ROUND))
    assert not ex.keeps_scoring(by["hgb@seed1"], spec, _job(0))
    assert not ex.keeps_scoring(by["hgb_permuted@seed1"], spec, _job(0))
    for level, kind in (("key", "table"), ("stream", "stream")):
        other = dataclasses.replace(by["hgb@seed0"], level=level, input_kind=kind)
        assert not ex.keeps_scoring(other, spec, _job(0)), (level, kind)
    single = ex.load_experiment(pr.spec(tmp_path, "single_split", rungs=SINGLE, name="single.json"))
    by = {r.name: r for r in single.rungs}
    subsets = {"fit": "task_fit", "select": "task_select", "evaluate": "task_evaluate"}
    assert not ex.keeps_scoring(by["hgb"], single, _job(0, subsets))
    assert ex.keeps_scoring(by["hgb_permuted"], single, _job(0, subsets))


# --- orthogonal to keep_weights --------------------------------------------------------------------------

GRID = {"method": "grid", "seed": 0, "parameters": {"max_iter": {"values": [4, 12]}}}
SEARCHED = {"grid": {"model": "hgb", "params": {k: v for k, v in pr.HGB_FIXED.items() if k != "max_iter"},
                     "sources": ["calendar"], "search": GRID, "keep_weights": "top_k", "top_k": 1}}


def test_the_option_adds_the_refits_to_what_keep_weights_keeps(tmp_path):
    """A rung's ``keep_weights`` keeps select rounds; the option adds the outer refits, and takes none away."""
    with_option = _run(tmp_path / "with", keep=True, rungs=SEARCHED)
    without = _run(tmp_path / "without", keep=False, rungs=SEARCHED)
    assert with_option.analysis_id == without.analysis_id
    refits = set(with_option.refits("grid"))
    assert len(refits) == K
    plain = {r.rel for r in kr.holding(without.root)}
    assert any("-select-" in r for r in plain), "top_k keeps select rounds"
    assert not plain & refits
    assert {r.rel for r in kr.holding(with_option.root)} == plain | refits
