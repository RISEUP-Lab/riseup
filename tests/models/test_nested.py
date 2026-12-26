"""A search inside a job, and ``nested_cv``'s two inners: the rounds' hashes, the trials, the refit, the leakage check.

The rounds themselves are ``test_protocols.py``'s; the run tree's
layout ``test_run_tree.py``'s. Here: what a job writes into the tree
and returns to the experiment.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from riseup.models import experiment as ex
from riseup.models.tasks import units as task_units
from riseup.models import fit
from riseup.models.io import runs
from riseup.models.tabular import models as table_models
from tests.models import _units
from tests.models.tasks._frames import PRIMARY

pytest.importorskip("sklearn")

CLASSES = ("case", "control")
#: ``TaskUnits.record()`` of :data:`PRIMARY`, as the task level hashes it (``fit.task_content``).
RECORD = {"task_spec": dict(PRIMARY), "task_spec_hash": "a" * 16, "units_hash": "b" * 16,
          "label_source_version": "sha256:" + "c" * 8, "assignment_hash": "d" * 16, "fold_assignment_hash": "e" * 16}
SELECTION = {"metric": "auroc", "level": "person"}
GRID = {"method": "grid", "seed": 0,
        "parameters": {"max_leaf_nodes": {"values": [3, 15]}, "learning_rate": {"values": [0.05, 0.3]}}}


def _scorer():
    from riseup.experiments import pipeline

    # The lent scorer, for several metrics: selection_scorer(names) -> (fn, directions).
    return pipeline._selection_scorer("binary", "participant", level=SELECTION["level"], positive_class="case")


def _raw(protocol="nested_cv", rung=None, inner="holdout", **changes):
    """A spec under ``protocol``; ``inner`` is written under ``nested_cv`` only (``None`` leaves it out)."""
    raw = {
        "task": dict(PRIMARY), "protocol": protocol, "weighting": "per_person",
        "level_aggregation": {"units": "mean_probability", "blocks": "mean"},
        "rungs": {"classical": rung or {"model": "hgb", "params": {"max_iter": 20}, "sources": ["calendar"],
                                        "search": GRID}},
        "selection": SELECTION, "metrics": {"report": ["auroc"], "threshold_policy": None},
        "bootstrap": {"n": 10, "seed": 0}, "seed": 0,
    }
    if protocol == "nested_cv" and inner is not None:
        raw["inner"] = inner
    raw.update(changes)
    return raw


# --- the spec ----------------------------------------------------------------------------


def test_a_searched_rung_carries_its_checked_block():
    spec = ex.load_experiment(_raw())
    assert spec.rungs[0].search == {"method": "grid", "seed": 0, "space": [
        {"learning_rate": {"kind": "choice", "values": [0.05, 0.3]},
         "max_leaf_nodes": {"kind": "choice", "values": [3, 15]}}]}
    assert spec.raw["rungs"]["classical"]["search"] == spec.rungs[0].search  # recorded normalised
    assert ex.load_experiment(_raw(inner="cv")).inner == "cv"


@pytest.mark.parametrize("raw, message", [
    (_raw(selection=None), "has no default"),
    (_raw(selection={"metric": "auroc"}), "has no default"),
    (_raw(search=GRID), "a rung's field"),
    (_raw(rung={"model": "dummy_random", "sources": [], "search": GRID}), "nothing to search"),
    (_raw(rung={"model": "mlp", "params": {"max_epochs": 1}, "channels": ["steps"], "search": GRID}),
     "takes no parameter"),  # an array rung may search; GRID names hgb's parameters, not mlp's
    (_raw(rung={"model": "hgb", "sources": ["calendar"], "search": {**GRID, "parameters": {"depth": {"values": [1, 2]}}}}),
     "takes no parameter"),
    (_raw(inner="cv", rung={"model": "mlp", "params": {"max_epochs": 1}, "channels": ["steps"]}),
     "array rungs, and their inner rounds under inner \"cv\" are not built"),
    # A bayes search's final round is built for table rungs only: an array rung's is untested.
    (_raw(rung={"model": "mlp", "params": {"max_epochs": 1}, "channels": ["steps"],
                "search": {"method": "bayes", "seed": 0, "n_trials": 2,
                           "parameters": {"lr": {"distribution": "log_uniform_values", "min": 1e-4, "max": 1e-2}}}}),
     "array rungs with a bayes search under nested_cv"),
    # A schedule following the tuning score is not replayed by nested_cv's final round (the median of the outer
    # rounds' rates is the rule, not built): refused at loading, fixed or drawn by a search, before any outer round
    # runs.
    (_raw(rung={"model": "mlp", "params": {"max_epochs": 1, "scheduler": "plateau"}, "channels": ["steps"]}),
     "learning-rate schedule follows each epoch's tuning score"),
    (_raw(rung={"model": "mlp", "params": {"max_epochs": 1}, "channels": ["steps"],
                "search": {"method": "grid", "seed": 0,
                           "parameters": {"scheduler": {"values": ["constant", "plateau"]}}}}),
     "learning-rate schedule follows each epoch's tuning score"),
])
def test_a_search_that_cannot_run_is_refused_before_anything_is_fitted(raw, message):
    with pytest.raises(ex.ExperimentError, match=message):
        ex.load_experiment(raw)


def test_a_plateau_schedule_runs_where_its_one_select_round_is_replayed():
    """single_split refits on its one select round's rates, so a plateau schedule is taken there; and a network on
    another schedule under nested_cv."""
    plateau = {"model": "mlp", "params": {"max_epochs": 1, "scheduler": "plateau"}, "channels": ["steps"]}
    assert ex.load_experiment(_raw(protocol="single_split", rung=plateau)).rungs[0].params["scheduler"] == "plateau"
    stepping = {**plateau, "params": {"max_epochs": 1, "scheduler": "step"}}
    assert ex.load_experiment(_raw(rung=stepping)).rungs[0].params["scheduler"] == "step"


def test_a_tuned_threshold_runs_under_inner_cv_and_early_stopping_under_both_inners():
    """A tuned threshold is refused under inner holdout, naming inner cv; early stopping chooses on the
    round's selection data under every protocol that fits."""
    rung = {"model": "hgb", "params": {"early_stopping": True}, "sources": ["calendar"]}
    tuned = {"report": ["auroc"], "threshold_policy": {"policy": "tuned"}}
    assert ex.load_experiment(_raw(inner="cv", rung=rung, metrics=tuned)).refit is True
    with pytest.raises(ex.ExperimentError, match="tuned threshold under nested_cv"):
        ex.load_experiment(_raw(inner="holdout", rung=rung, metrics=tuned))
    for inner in ("holdout", "cv"):
        spec = ex.load_experiment(_raw(inner=inner, rung=rung))
        ex._check_rung_runs(spec.rungs[0], "per_person")
    ex._check_rung_runs(ex.load_experiment(_raw(protocol="single_split", rung=rung)).rungs[0], "per_person")


# --- the base spec and what a round hashes --------------------------------------------------


def _plan_like(rung_body, inner, *, final=False):
    """The base spec ``plan_experiment`` builds for one rung under ``nested_cv`` with ``inner`` (what a select
    round's fit reads of its selection data; with ``final``, the final round's)."""
    spec = ex.load_experiment(_raw(inner=inner, rung=rung_body))
    rung = spec.rungs[0]
    return fit.plan_fit(model=rung.model, params=rung.params, task_record=RECORD, weighting="per_person",
                        level="unit", inputs=[{"source": "calendar"}],
                        selection=ex._round_selection(rung, selection=SELECTION, final=final),
                        seed=rung.seed, split_id="s" * 16, cohort="aou", labelling_id="L", canonical_build_id=None)


def test_a_select_round_hashes_the_target_only_when_its_fit_reads_it_and_the_final_round_when_the_rung_chose():
    """A fixed learner's rounds hash no selection; early stopping hashes its validation loss; a search's
    trials read no target (the search ranks them after their fits). The final round reads
    the target whenever the rung chose anything, since the final choice ranks the outer rounds' trials by it."""
    plain = {"model": "hgb", "params": {"max_iter": 20}, "sources": ["calendar"]}
    for inner in ("holdout", "cv"):
        assert _plan_like(plain, inner).selection is None
        assert _plan_like({**plain, "params": {"early_stopping": True}}, inner).selection == {"by": "validation_loss"}
        assert _plan_like({**plain, "search": GRID}, inner).selection is None
        assert _plan_like(plain, inner, final=True).selection is None
        assert _plan_like({**plain, "search": GRID}, inner, final=True).selection == SELECTION
        assert _plan_like({**plain, "params": {"early_stopping": True}}, inner, final=True).selection == {
            "by": "validation_loss", **SELECTION}
    # Three base specs whose round level differs by their selection alone: the setting is one.
    fixed, stopping = _plan_like(plain, "cv"), _plan_like({**plain, "params": {"early_stopping": True}}, "cv")
    assert runs.level_hashes(fixed)["round"] != runs.level_hashes(stopping)["round"]
    assert runs.level_hashes(fixed)["learner"] == runs.level_hashes(stopping)["learner"]


NETWORK = {"model": "mlp", "params": {"max_epochs": 1}, "channels": ["steps"]}


def test_a_network_stopping_on_its_loss_hashes_its_validation_loss_and_the_default_moves_nothing():
    """``early_stopping_on``: ``"loss"`` makes a select round read the loss on its
    selection data, as a table rung stopping early does; the default, written or not, is today's round and id."""
    today = _plan_like(NETWORK, "holdout")
    assert today.selection == SELECTION  # the selection metric, as before the field
    assert _plan_like({**NETWORK, "early_stopping_on": "selection"}, "holdout") == today
    stopping = _plan_like({**NETWORK, "early_stopping_on": "loss"}, "holdout")
    assert stopping.selection == {"by": "validation_loss"}
    assert runs.level_hashes(stopping)["round"] != runs.level_hashes(today)["round"]
    assert runs.level_hashes(stopping)["learner"] == runs.level_hashes(today)["learner"]
    # The final round ranks the outer rounds' trials by the target, so it reads both.
    assert _plan_like({**NETWORK, "early_stopping_on": "loss"}, "holdout", final=True).selection == {
        "by": "validation_loss", **SELECTION}
    assert _plan_like(NETWORK, "holdout", final=True).selection == SELECTION
    single = ex.load_experiment(_raw(protocol="single_split", rung={**NETWORK, "early_stopping_on": "loss"}))
    assert single.rungs[0].early_stopping_on == "loss"
    assert ex._round_selection(single.rungs[0], selection=SELECTION) == {"by": "validation_loss"}


def test_the_default_early_stopping_is_recorded_nowhere_so_no_id_moves():
    written = ex.load_experiment(_raw(rung={**NETWORK, "early_stopping_on": "selection"}))
    absent = ex.load_experiment(_raw(rung=NETWORK))
    assert written.raw == absent.raw and "early_stopping_on" not in absent.raw["rungs"]["classical"]
    assert absent.rungs[0].early_stopping_on == ex.DEFAULT_EARLY_STOPPING_ON == "selection"
    loss = ex.load_experiment(_raw(rung={**NETWORK, "early_stopping_on": "loss"}))
    assert loss.raw["rungs"]["classical"]["early_stopping_on"] == "loss" and loss.raw != absent.raw


@pytest.mark.parametrize("rung, message", [
    ({**NETWORK, "early_stopping_on": "auroc"}, "early_stopping_on is one of"),
    ({"model": "hgb", "params": {"early_stopping": True}, "sources": ["calendar"], "early_stopping_on": "loss"},
     "a table model stopping early stops on its own validation loss"),
    ({"model": "hgb", "sources": ["calendar"], "early_stopping_on": "selection"}, "is a table model"),
])
def test_early_stopping_on_is_an_array_rungs_and_one_of_two(rung, message):
    with pytest.raises(ex.ExperimentError, match=message):
        ex.load_experiment(_raw(protocol="single_split", rung=rung))


def test_the_base_spec_hashes_the_rungs_params_never_the_choice():
    """Every round id is known from the base and the round's people; a trial's round sits under its own setting."""
    searched = _plan_like({"model": "hgb", "params": {"max_iter": 20}, "sources": ["calendar"], "search": GRID},
                          "holdout")
    assert searched.model == {"key": "hgb", **fit.resolve_params("hgb", {"max_iter": 20})}
    assert searched.role is None and searched.folds is None and searched.refit is None
    trial = fit.round_spec(searched, role="select", fit_ids=["a", "b"], select_ids=["c"],
                           params=fit.resolve_params("hgb", {"max_iter": 20, "learning_rate": 0.3}))
    own = fit.round_spec(searched, role="select", fit_ids=["a", "b"], select_ids=["c"])
    assert runs.level_hashes(trial)["setting"] != runs.level_hashes(own)["setting"]
    assert runs.level_hashes(trial)["learner"] == runs.level_hashes(own)["learner"]


# --- fitting ---------------------------------------------------------------------------------


def _units_and_inputs(n_people=60):
    units = _units.units_table(n_people=n_people)
    return units, _units.inputs_for(units)


#: single_split's default mapping over five parts: part 0 evaluates, part 1 selects, the rest fit.
SINGLE_SPLIT_PART = {0: "task_evaluate", 1: "task_select"}


def _single_split_part(units):
    return units["outer_fold"].map(lambda f: SINGLE_SPLIT_PART.get(int(f), "task_fit")).to_numpy(dtype=object)


def _fit_round(tmp_path, units, inputs, *, protocol, inner=None, params=None, search=GRID, predict=0, refit=True,
               seed=0):
    """One job as ``run_experiment`` would run it: outer round ``predict`` of ``protocol`` (``nested_cv`` with
    ``inner``, or ``single_split``), on the units table's parts or task sets."""
    if protocol == "nested_cv" and inner is None:
        inner = "holdout"
    rnd = ex.rounds_for(protocol, 5, inner=inner)[predict]
    fold = units["outer_fold"]
    inner_rounds = [{"fit": list(f), "tune": j} for f, j in rnd.inner] if rnd.inner else None
    selection = {"by": "validation_loss"} if (params or {}).get("early_stopping") else None
    if rnd.subsets is not None:  # single_split: masks from the units' task sets
        part = _single_split_part(units)
        fit_mask, tune_mask, predict_mask = (part == rnd.subsets[k] for k in ("fit", "select", "evaluate"))
        parts = {"fit": [rnd.subsets["fit"]], "select": [rnd.subsets["select"]], "evaluate": [rnd.subsets["evaluate"]]}
    else:
        fit_mask = fold.isin(rnd.fit_parts).to_numpy(dtype=bool)
        tune_mask = None if rnd.select_part is None else (fold == rnd.select_part).to_numpy(dtype=bool)
        predict_mask = (fold == predict).to_numpy(dtype=bool)
        parts = {"fit": list(rnd.fit_parts), "select": [] if rnd.select_part is None else [rnd.select_part],
                 "evaluate": [predict]}
        refit = inner == "holdout"
    base = fit.plan_fit(model="hgb", params=params or {"max_iter": 30}, task_record=RECORD, weighting="per_person",
                        level="unit", inputs=[{"source": "fake"}], selection=selection, seed=seed,
                        split_id="s" * 16, cohort="aou", labelling_id="L", canonical_build_id=None)
    checked = None if search is None else ex.search_mod.check_search(search, model="hgb", params=params or {})
    out = fit.fit(tmp_path, spec=base, outer=rnd.outer, parts=parts, inputs=inputs,
                  units_fit=units.loc[fit_mask],
                  units_tune=None if tune_mask is None else units.loc[tune_mask],
                  units_predict=units.loc[predict_mask, task_units.OBSERVATION_COLUMNS],
                  class_names=CLASSES, positive_class="case", search=checked, inner=inner_rounds, refit=refit,
                  target=SELECTION, selection_scorer=_scorer())
    return base, out


def _setting_of(run_id: str) -> str:
    return runs.split_round_id(run_id)["setting"]


def test_an_inner_holdout_search_fits_each_trial_as_a_round_of_its_own_setting_then_refits_the_chosen_one(tmp_path):
    units, inputs = _units_and_inputs()
    base, out = _fit_round(tmp_path, units, inputs, protocol="nested_cv", inner="holdout")
    trials = out.trials
    assert list(trials.columns) == list(runs.TRIALS_COLUMNS)
    assert len(trials) == 4 and set(trials["inner_round"]) == {0}
    # Four trials, four settings, one select round each, under one learner.
    assert len({_setting_of(r) for r in trials["round"]}) == 4
    assert len({runs.split_round_id(r)["learner"] for r in trials["round"]}) == 1
    chosen = out.chosen
    tied = trials.loc[trials["score"] == trials["score"].max(), "trial"].astype(int).tolist()
    assert chosen["trial"] in tied  # a tie is drawn with the rung's seed, and flagged
    assert chosen.get("tied_trials", tied) == tied
    best = trials.loc[trials["trial"] == chosen["trial"]].iloc[0]
    assert chosen["params"] == json.loads(best["params"])
    # The refit round sits under the chosen trial's setting, fitted on the fit and select parts.
    assert out.rounds == {"select": [best["round"]], "refit": out.run_id}
    assert _setting_of(out.run_id) == _setting_of(best["round"])
    assert out.manifest["role"] == "refit" and out.manifest["parts"]["fit"] == [1, 2, 3, 4]
    assert chosen["n_refit_units"] == int(units["outer_fold"].isin([1, 2, 3, 4]).sum())
    predictions = runs.read_predictions(tmp_path, out.run_id)
    assert set(predictions["participant_id"]) == set(units.loc[units["outer_fold"] == 0, "participant_id"])
    assert set(out.select_predictions["participant_id"]) == set(units.loc[units["outer_fold"] == 1, "participant_id"])
    # The refit's spec is the chosen setting, resolved; the base's is the rung's own.
    assert out.manifest["spec"]["model"] == {"key": "hgb", **fit.resolve_params("hgb", {"max_iter": 30,
                                                                                       **chosen["params"]})}
    assert base.model == {"key": "hgb", **fit.resolve_params("hgb", {"max_iter": 30})}


@pytest.mark.parametrize("protocol, inner", [("nested_cv", "holdout"), ("nested_cv", "cv"), ("single_split", None)])
def test_the_scored_parts_labels_never_reach_the_search(tmp_path, protocol, inner):
    """Shuffle the scored part's labels: the trials score the same, the same setting is chosen, and the refit
    model (which never sees the scored part) predicts the same values.

    Under single_split the scored part is task_evaluate (part 0 under the default mapping).
    """
    units, inputs = _units_and_inputs()
    _, first = _fit_round(tmp_path / "a", units, inputs, protocol=protocol, inner=inner)
    shuffled = units.copy()
    scored = (shuffled["outer_fold"] == 0).to_numpy()
    rng = np.random.default_rng(1)
    shuffled.loc[scored, "target"] = rng.permutation(shuffled.loc[scored, "target"].to_numpy())
    _, second = _fit_round(tmp_path / "b", shuffled, inputs, protocol=protocol, inner=inner)
    assert first.chosen["params"] == second.chosen["params"]
    a, b = runs.read_predictions(tmp_path / "a", first.run_id), runs.read_predictions(tmp_path / "b", second.run_id)
    pd.testing.assert_series_equal(a["value"], b["value"])
    pd.testing.assert_series_equal(first.trials["score"], second.trials["score"])


def test_inner_cv_scores_a_trial_over_four_inner_rounds_refits_and_pools_their_predictions(tmp_path):
    units, inputs = _units_and_inputs()
    base, out = _fit_round(tmp_path, units, inputs, protocol="nested_cv", inner="cv",
                           params={"max_iter": 200, "early_stopping": True})
    trials = out.trials
    assert len(trials) == 4 * 4 and sorted(trials["inner_round"].unique()) == [0, 1, 2, 3]
    assert len(set(trials["round"])) == 16, "every (trial, inner round) its own round"
    means = trials.groupby("trial")["score"].mean()
    chosen = out.chosen
    tied = [int(t) for t in means.index[means == means.max()]]
    assert chosen["trial"] in tied and chosen.get("tied_trials", tied) == tied
    assert np.isclose(chosen["score"], means.max())
    best = trials.loc[trials["trial"] == chosen["trial"], "chosen_iteration"].astype(int).tolist()
    assert chosen["inner_iterations"] == best
    assert chosen["refit_iterations"] == int(np.floor(np.median(best) + 0.5))
    assert out.manifest["role"] == "refit" and out.manifest["spec"]["refit"] == {"iterations": chosen["refit_iterations"]}
    assert out.rounds["select"] == trials.loc[trials["trial"] == chosen["trial"], "round"].tolist()
    # The pooled inner out-of-fold predictions: every fit-part unit exactly once.
    tune = out.select_predictions
    fit_units = units.loc[units["outer_fold"] != 0]
    assert len(tune) == len(fit_units)
    assert not tune.duplicated(["participant_id", "window_start"]).any()
    assert set(tune["participant_id"]) == set(fit_units["participant_id"])
    # An inner round's manifest: role inner, its number, fitted on three parts, chosen on one.
    manifest = runs.read_manifest(runs.run_dir(tmp_path, out.rounds["select"][0]))
    assert manifest["role"] == "inner" and manifest["inner"] == 0 and len(manifest["parts"]["fit"]) == 3
    assert manifest["parts"]["select"] == [1] and manifest["parts"]["scored"] == []


def test_inner_cv_without_a_search_still_chooses_its_iterations_on_inner_rounds(tmp_path):
    units, inputs = _units_and_inputs()
    _, out = _fit_round(tmp_path, units, inputs, protocol="nested_cv", inner="cv", search=None,
                        params={"max_iter": 200, "early_stopping": True})
    trials = out.trials
    # The one trial of a learner with nothing to choose runs through the search service too, so
    # each inner round's row carries its selection score.
    assert len(trials) == 4 and trials["score"].notna().all() and out.chosen["params"] == {}
    assert out.chosen["refit_iterations"] >= 1


def test_a_fixed_iteration_refit_switches_early_stopping_off():
    assert table_models.fixed_iteration_params("hgb", {"max_iter": 500, "early_stopping": True}, 37) == {
        "max_iter": 37, "early_stopping": False}
    assert table_models.fixed_iteration_params("xgboost", {"early_stopping_rounds": 10}, 12) == {
        "n_estimators": 12, "early_stopping_rounds": None}
    with pytest.raises(ValueError, match="no early stopping"):
        table_models.fixed_iteration_params("logreg", {}, 3)
    with pytest.raises(ValueError, match="at least 1"):
        table_models.fixed_iteration_params("hgb", {}, 0)
    units, inputs = _units_and_inputs()
    X, y = inputs.take(units), (units["target"] == "case").to_numpy(dtype=int)
    stopped = table_models.hgb(max_iter=300, early_stopping=True)
    stopped.fit(X.iloc[:300], y[:300], X_tune=X.iloc[300:], y_tune=y[300:], n_classes=2, seed=0)
    assert stopped.iterations_chosen() == stopped.chosen()["n_iter"]
    assert table_models.hgb().iterations_chosen() is None


def test_trials_have_a_gate():
    good = [{"trial": 0, "inner_round": 0, "params": '{"a": 1}', "score": 0.5, "chosen_iteration": None,
             "seconds": 0.1, "round": "task-x-" + "0" * 16}]
    assert len(runs.trials_frame(good)) == 1
    with pytest.raises(ValueError, match="JSON object"):
        runs.trials_frame([{**good[0], "params": "nope"}])
    with pytest.raises(ValueError, match="one row per"):
        runs.trials_frame(good + good)
