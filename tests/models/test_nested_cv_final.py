"""``nested_cv``'s final round: the procedure run once more on all of ``pretrain_held_out``, and kept.

What it pins,
on a small root in K = 3 parts with a planted signal, under both inners:

- **the kept model is the final round's**: every rung's pointer names its
  ``round-final-*``, which is fitted on every part, scores nothing, and holds the
  weights; no outer round keeps any;
- **``inner: "holdout"``**: the final setting is the one with the best **mean selection
  score over the K outer rounds**, read from the rounds' trials (each round's search
  record); ``grid`` and ``random`` draw **one candidate sequence in every outer round**,
  seeded by the search's seed only, so the mean is taken over the settings scored
  in every round -- with a stopping rule the rounds may stop at different trials, and the
  final setting is still the best mean among the settings every round scored; no further
  search runs for the final round under ``grid`` or ``random``;
- **``inner: "cv"``**: the final round runs the inner scheme over all K parts (one more
  search record, ``outer_round: "final"``, each visit with K inner scores) and keeps the
  setting it chose; a ``tuned`` threshold for the kept model is the one chosen on that
  scheme's pooled out-of-fold predictions (every test unit once, the final round's
  ``select_predictions.parquet``), recomputed here with ``analysis.thresholds.tune_threshold``;
- **the record says** the kept model has no untouched data of its own, its expected
  performance being the rounds' pooled result;
- **a paused outer search holds the final round**: with ``--search-hours`` spent,
  nothing is kept, and a rerun without it completes the final round;
- **a network's final round** keeps safetensors and its normalisation;
- **no tuned threshold under an inner holdout**: a ``tuned`` threshold under ``inner: "holdout"``
  is refused at planning (regression).

Readings: the target is the Brier score (lower is better; read from the search record's
``target.greater_is_better`` where it says), so settings rarely tie; where "the record"
holds that statement is open, so the experiment record, the kept pointers and the final
rounds' ``kept.json`` are all read for it.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import re

import numpy as np
import pandas as pd
import pytest

from riseup import experiments
from riseup.models import experiment as ex
from tests.models import _kept_root as kr

pytest.importorskip("sklearn")

BRIER = {"metric": "brier", "level": "participant"}
SEARCHED = {"early_stopping": False, "min_samples_leaf": 5}
GRID = {"method": "grid", "seed": 0, "parameters": {"max_iter": {"values": [2, 8, 30]}}}
#: Five random trials, stopped after one trial without improvement: the outer rounds may stop at different trials.
RANDOM = {"method": "random", "seed": 0, "n_trials": 5, "stop": {"patience": 1, "min_delta": 0.0},
          "parameters": {"learning_rate": {"distribution": "log_uniform_values", "min": 0.02, "max": 0.5},
                         "max_iter": {"values": [3, 10, 30]}}}
TUNED = {"policy": "tuned", "objective": "youden"}


def _searched(block: dict) -> dict:
    return {"model": "hgb", "params": SEARCHED, "sources": [kr.FEATURES], "search": block}


PRIOR = {"model": "dummy_prior", "sources": []}
HOLDOUT_RUNGS = {"grid": _searched(GRID), "prior": PRIOR,
                 "mlp": {"model": "mlp", "params": kr.MLP, "channels": ["steps"]}}
#: On a root of its own, so the stopping rule is read apart from the rest.
STOPPED_RUNGS = {"random": _searched(RANDOM)}
CV_RUNGS = {"grid": _searched(GRID), "prior": PRIOR}


@dataclasses.dataclass(frozen=True)
class Ran:
    root: pathlib.Path
    run: experiments.ExperimentRun

    @property
    def analysis_id(self) -> str:
        return self.run.scored["analysis_id"]

    def kept(self, rung: str) -> kr.Round:
        return kr.kept_round(self.root, self.analysis_id, rung)


def _run(directory: pathlib.Path, inner: str, rungs: dict, **fields) -> Ran:
    root = kr.write_root(directory / "root")
    kr.build_features(root)
    path = kr.spec(directory / "specs", "nested_cv", inner, rungs=rungs, selection=BRIER, **fields)
    return Ran(root, experiments.run(root, path, progress=False))


@pytest.fixture(scope="module")
def holdout(tmp_path_factory) -> Ran:
    return _run(tmp_path_factory.mktemp("final-holdout"), "holdout", HOLDOUT_RUNGS)


@pytest.fixture(scope="module")
def stopped(tmp_path_factory) -> Ran:
    return _run(tmp_path_factory.mktemp("final-stopped"), "holdout", STOPPED_RUNGS)


@pytest.fixture(scope="module")
def cv(tmp_path_factory) -> Ran:
    return _run(tmp_path_factory.mktemp("final-cv"), "cv", CV_RUNGS, threshold_policy=TUNED,
                metrics=("auroc", "brier", "recall"))


def _parts(value) -> set:
    if value is None:
        return set()
    if isinstance(value, (str, int)):
        value = [value]
    return {int(v) if isinstance(v, str) and v.isdigit() else v for v in value}


# --- the kept model is the final round's ------------------------------------------------------------


@pytest.mark.parametrize("which, rungs", [("holdout", HOLDOUT_RUNGS), ("cv", CV_RUNGS)])
def test_each_rung_keeps_its_final_round_and_no_outer_round_holds_weights(request, which, rungs):
    ran = request.getfixturevalue(which)
    pointed = kr.kept_by_rung(ran.root, ran.analysis_id)
    for rung in rungs:
        assert rung in pointed, f"rung {rung!r} has no kept model: {sorted(pointed)}"
        assert ran.kept(rung).role == "final", (rung, pointed[rung]["round"])
    assert {r.rel for r in kr.holding(ran.root)} == {e["round"] for e in pointed.values()}


@pytest.mark.parametrize("which, rungs", [("holdout", HOLDOUT_RUNGS), ("cv", CV_RUNGS)])
def test_the_final_round_is_fitted_on_all_of_test_and_scores_nothing(request, which, rungs):
    ran = request.getfixturevalue(which)
    for rung in rungs:
        final = ran.kept(rung)
        manifest = final.manifest()
        assert manifest["status"] == "complete", rung
        assert final.outer is None, "the final round is no outer round's (round-final-<h16>)"
        assert _parts(manifest["parts"]["fit"]) == set(range(kr.N_PARTS)), (rung, manifest["parts"])
        assert not _parts(manifest["parts"].get("scored")), (rung, manifest["parts"])
        if "n_fit_participants" in manifest:
            assert manifest["n_fit_participants"] == kr.N_PEOPLE, rung
        predictions = final.path / "predictions.parquet"
        assert not predictions.exists() or pd.read_parquet(predictions).empty, f"{rung}'s final round scored people"
        assert final.kept() is not None and final.holds_model(), rung


# --- inner holdout: the best mean over the outer rounds, from their trials ----------------------------


def _records(ran: Ran, rung: str, method: str) -> tuple[dict[int, dict], list[dict]]:
    """The rung's outer rounds' search records by outer round, and any record of its final round."""
    outer, final = {}, []
    for record in kr.searches(ran.kept(rung).learner):
        if not isinstance(record.get("search"), dict) or record["search"].get("method") != method:
            continue
        if record["outer_round"] == ex.FINAL_ROUND:
            final.append(record)
        else:
            k = int(record["outer_round"])
            assert k not in outer, f"two {method} searches for outer round {k}"
            outer[k] = record
    return outer, final


def _greater(record: dict) -> bool:
    return bool(record.get("target", {}).get("greater_is_better", False))  # the Brier score: lower is better


def _sequence(record: dict) -> list[str]:
    return [v["setting"] for v in sorted(record["visits"], key=lambda v: v["trial"])]


def _best_mean(records: dict[int, dict]) -> tuple[set[str], dict[str, float]]:
    """The settings with the best mean score among those scored successfully in every outer round."""
    scored: dict[str, dict[int, float]] = {}
    for k, record in records.items():
        for visit in record["visits"]:
            if visit.get("status") != "failed" and visit.get("score") is not None and np.isfinite(visit["score"]):
                scored.setdefault(visit["setting"], {})[k] = float(visit["score"])
    common = {s: float(np.mean(list(v.values()))) for s, v in scored.items() if len(v) == len(records)}
    assert common, "no setting was scored in every outer round"
    greater = _greater(next(iter(records.values())))
    best = (max if greater else min)(common.values())
    return {s for s, m in common.items() if m == best}, common


@pytest.mark.parametrize("which, rung, method", [("holdout", "grid", "grid"), ("stopped", "random", "random")])
def test_under_inner_holdout_every_outer_round_tries_one_candidate_sequence(request, which, rung, method):
    outer, _ = _records(request.getfixturevalue(which), rung, method)
    assert sorted(outer) == list(range(kr.N_PARTS)), f"{method}: outer rounds {sorted(outer)}"
    sequences = [_sequence(outer[k]) for k in sorted(outer)]
    longest = max(sequences, key=len)
    assert all(s == longest[:len(s)] for s in sequences), sequences
    if method == "grid":
        assert all(len(s) == 3 for s in sequences)


def test_under_inner_holdout_the_final_setting_has_the_best_mean_selection_score(holdout):
    outer, final = _records(holdout, "grid", "grid")
    best, means = _best_mean(outer)
    assert len(means) == 3
    assert holdout.kept("grid").setting_hash in best, (holdout.kept("grid").setting_hash, means)
    assert not final, "under inner holdout the final choice is read from the rounds' trials, not a new search"


def test_under_inner_holdout_a_stopped_search_is_chosen_among_settings_every_round_scored(stopped):
    """A stopping rule may end the rounds' searches at different trials; the final setting is the best mean
    among the settings scored successfully in every round."""
    outer, final = _records(stopped, "random", "random")
    best, _ = _best_mean(outer)
    assert stopped.kept("random").setting_hash in best
    assert not final
    reasons = {outer[k].get("stopped_by") for k in outer}
    assert reasons <= {"patience", "n_trials"}, reasons


# --- inner cv: the inner scheme over all K parts ------------------------------------------------------


def test_under_inner_cv_the_final_round_runs_the_inner_scheme_over_all_parts(cv):
    _, final = _records(cv, "grid", "grid")
    assert len(final) == 1, f"{len(final)} final search records"
    (record,) = final
    assert len(record["visits"]) == 3
    assert all(len(v["inner_scores"]) == kr.N_PARTS for v in record["visits"]), record["visits"]
    means = {v["setting"]: float(np.mean(v["inner_scores"])) for v in record["visits"]}
    best = (max if _greater(record) else min)(means.values())
    assert record["chosen"]["setting"] in {s for s, m in means.items() if m == best}
    assert cv.kept("grid").setting_hash == record["chosen"]["setting"]


def test_a_tuned_threshold_under_inner_cv_comes_from_the_pooled_inner_out_of_fold_predictions(cv):
    from riseup.analysis import thresholds

    final = cv.kept("grid")
    pooled = pd.read_parquet(final.path / "select_predictions.parquet")
    units = cv.run.plan.task_units.units.reset_index(drop=True)
    key = ["participant_id", "window_start", "window_end"]
    assert len(pooled) == len(units) and not pooled.duplicated(key).any(), "every test unit once"
    assert set(pooled["participant_id"].astype(str)) == set(kr.people())
    rows, _ = ex.scored_rows_for_round(pooled, rung="grid", output_kind="probability", outputs=[kr.POSITIVE],
                                       unmatched_units=units, matched_units=None, level="unit")
    expected = thresholds.tune_threshold(rows, positive_class=kr.POSITIVE, objective="youden",
                                         level=kr.TASK["level"], aggregation="mean_probability")
    threshold = final.kept()["decision_rule"]["threshold"]
    assert threshold["policy"] == "tuned"
    assert threshold["value"] == pytest.approx(expected, abs=1e-12)


# --- the record ---------------------------------------------------------------------------------------


def test_the_record_says_the_kept_model_has_no_untouched_data_of_its_own(holdout):
    documents = [("record.json", kr.record(holdout.root, holdout.analysis_id))]
    documents += [(str(p), body) for p, body in kr.pointers(holdout.root, holdout.analysis_id).items()]
    documents += [(holdout.kept(r).rel, holdout.kept(r).kept()) for r in HOLDOUT_RUNGS]
    said = [where for where, doc in documents
            if re.search(r"untouched", json.dumps(doc), re.IGNORECASE)
            and re.search(r"pooled|procedure", json.dumps(doc), re.IGNORECASE)]
    assert said, "no record says the final model has no untouched data, its estimate the rounds' pooled result"


def test_under_inner_holdout_the_statement_says_what_the_rounds_measure_and_claims_no_direction():
    """The rounds chose on one select part each, the kept model on all of them: the statement says the rounds
    measure a choice made on fewer people, and makes no absolute claim about the estimate's direction."""
    from riseup.models import experiment as ex

    holdout_text, cv_text = ex._final_statement("holdout"), ex._final_statement("cv")
    assert holdout_text.endswith("so the rounds' pooled estimate measures a choice made on fewer people than this "
                                 "model's.")
    assert "never optimistic" not in holdout_text and "conservative" not in holdout_text
    assert "select parts at once" not in cv_text


# --- a network's final round ---------------------------------------------------------------------------


def test_a_networks_final_round_keeps_safetensors_and_its_normalisation(holdout):
    final = holdout.kept("mlp")
    assert {"model.safetensors", "spec.json"} <= {p.name for p in final.model_dir.iterdir()}
    assert final.kept()["normalisation"]
    assert not kr.pickles_in(final.model_dir)


# --- a paused round holds the final round -----------------------------------------------------------


def test_a_paused_outer_search_holds_the_final_round_until_a_rerun_completes_it(tmp_path):
    root = kr.write_root(tmp_path / "root")
    kr.build_features(root)
    path = kr.spec(tmp_path / "specs", "nested_cv", "holdout", rungs={"grid": _searched(GRID)}, selection=BRIER)
    kr.run_experiment(root, path, "--search-hours", "1e-9")
    assert not [r.rel for r in kr.tree(root) if r.role == "final" and r.holds_model()], \
        "the final round ran while an outer round's search was paused"
    paused = [r for learner in kr.learners(root) for r in kr.searches(learner) if r.get("stopped_by") == "paused"]
    assert paused, "no search record says it was paused"
    assert kr.run_experiment(root, path) == 0
    (analysis_id,) = kr.analysis_ids(root)
    final = kr.kept_round(root, analysis_id, "grid")
    assert final.role == "final" and final.holds_model()


# --- a tuned threshold under inner holdout: regression ------------------------------------------------


def test_a_tuned_threshold_under_inner_holdout_is_refused_at_planning(tmp_path):
    raw = json.loads(kr.spec(tmp_path, "nested_cv", "holdout", rungs={"prior": PRIOR}, threshold_policy=TUNED)
                     .read_text(encoding="utf-8"))
    with pytest.raises(ex.ExperimentError) as refused:
        ex.load_experiment(raw)
    message = str(refused.value)
    assert "tuned" in message and re.search(r"inner\W{1,6}cv\b", message), message


# --- a replay keeps the final setting already fitted ---------------------------------------------------------------


def test_a_tied_setting_whose_final_round_is_recorded_is_kept_over_the_draw():
    """Settings tied at the best mean are drawn among with the seed; on a replay, where the draw falls on a setting
    with no final round and another tied setting has one, that one is kept (a rule that widens a tie never moves a
    final setting already fitted). Asked only when settings tie."""
    from riseup.models import fit
    from riseup.models import search as search_mod

    low, high = 0.5833333333333333, 0.5833333333333334

    def outcome(scores):
        return dataclasses.make_dataclass("Outcome", ["settings"])(settings={
            h: {"status": "ok", "score": v, "candidate": {"max_iter": i}, "iterations": [None], "rounds": [f"r-{h}"]}
            for i, (h, v) in enumerate(scores.items())})

    outcomes = [outcome({"a": 0.4, "b": high, "c": low})] * 3
    seed = next(s for s in range(50) if search_mod.choose([0.4, high, low], greater_is_better=True, seed=s)[0] == 2)
    drawn = fit.choose_final(outcomes, greater_is_better=True, seed=seed, searched=True)
    assert drawn["setting"] == "c" and drawn["tied"] == ["b", "c"]
    kept = fit.choose_final(outcomes, greater_is_better=True, seed=seed, searched=True,
                            recorded=lambda h: h == "b")
    assert kept["setting"] == "b" and kept["tied"] == ["b", "c"] and kept["rounds"] == ["r-b"] * 3
    asked = []
    fit.choose_final([outcome({"a": 0.4, "b": 0.6})] * 3, greater_is_better=True, seed=seed, searched=True,
                     recorded=lambda h: asked.append(h) or False)
    assert asked == []


def test_a_rescore_finds_the_final_round_of_the_setting_it_fitted_and_a_run_asks_nothing(tmp_path, monkeypatch):
    """On a rescore, what ``fit_final`` asks ``choose_final`` names the final round the run fitted, by the same
    identity: true for the kept setting, false for every other one. A run that may fit (a first run, a rerun) asks
    nothing, so its draw never depends on rounds another experiment left on the root."""
    from riseup.models import fit

    root = kr.write_root(tmp_path / "root")
    kr.build_features(root)
    path = kr.spec(tmp_path / "specs", "nested_cv", "holdout", rungs={"grid": _searched(GRID)}, selection=BRIER)
    ran = Ran(root, experiments.run(root, path, progress=False))
    kept = ran.kept("grid").setting_hash
    asked = []
    original = fit.choose_final

    def spy(outcomes, **kwargs):
        asked.append((outcomes, kwargs["recorded"]))
        return original(outcomes, **kwargs)

    monkeypatch.setattr(fit, "choose_final", spy)
    experiments.run(root, path, progress=False, rescore=True)
    (outcomes, recorded), = asked
    assert recorded is not None and recorded(kept)
    assert not [h for h in outcomes[0].settings if h != kept and recorded(h)]
    asked.clear()
    from riseup.experiments import pipeline

    with pytest.raises(pipeline.AlreadyRecorded):  # it fits what it would, then finds the record
        experiments.run(root, path, progress=False)
    assert [recorded for _, recorded in asked] == [None]
