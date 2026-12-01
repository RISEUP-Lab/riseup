"""The ``single_split`` protocol as one job in the run tree: fit on task_fit, choose on task_select,
refit on both, score task_evaluate.

The units are ``tests/models/_units``' synthetic ones,
their task sets the default mapping over five parts (part 0 evaluates, part 1 selects, the rest
fit).
"""

from __future__ import annotations

import json

import pytest

from riseup.models import experiment as ex
from riseup.models import fit
from riseup.models.io import runs
from riseup.models.tabular import models as table_models
from tests.models.test_nested import RECORD, _fit_round, _raw, _single_split_part, _units_and_inputs

pytest.importorskip("sklearn")


@pytest.fixture
def captured(monkeypatch):
    """Every TableModel.fit call: how many rows it was fitted on, with which settings."""
    calls = []
    real = table_models.TableModel.fit

    def record(self, X, y, sample_weight=None, **kwargs):
        calls.append({"n_rows": len(X), "params": dict(self.params), "tuned": kwargs.get("X_tune") is not None})
        return real(self, X, y, sample_weight, **kwargs)

    monkeypatch.setattr(table_models.TableModel, "fit", record)
    return calls


def test_the_refit_trains_on_fit_and_select_at_the_chosen_iteration_count(tmp_path, captured):
    """The chosen settings and the iteration count early stopping chose on task_select."""
    units, inputs = _units_and_inputs()
    part = _single_split_part(units)
    _, out = _fit_round(tmp_path, units, inputs, protocol="single_split", search=None,
                        params={"max_iter": 200, "early_stopping": True})
    chosen, trials = out.chosen, out.trials
    assert len(trials) == 1 and chosen["refit_iterations"] == int(trials["chosen_iteration"].iloc[0])
    both = int(((part == "task_fit") | (part == "task_select")).sum())
    assert chosen["n_refit_units"] == both
    # The trial was fitted on task_fit, stopping on task_select; the refit on both, for that count, no stopping.
    trial, refit = captured
    assert trial["n_rows"] == int((part == "task_fit").sum()) and trial["tuned"]
    assert refit["n_rows"] == both and not refit["tuned"]
    assert refit["params"]["max_iter"] == chosen["refit_iterations"] and refit["params"]["early_stopping"] is False
    assert out.rounds["refit"] == out.run_id and len(out.rounds["select"]) == 1
    # The refit round sits under the chosen trial's setting, the count at the round.
    assert runs.split_round_id(out.run_id)["setting"] == runs.split_round_id(out.rounds["select"][0])["setting"]
    assert out.manifest["spec"]["refit"] == {"iterations": chosen["refit_iterations"]}
    # The refit round predicts task_evaluate; task_select's predictions are the chosen model's, before the refit.
    predicted = set(runs.read_predictions(tmp_path, out.run_id)["participant_id"])
    assert predicted == set(units.loc[part == "task_evaluate", "participant_id"])
    assert set(out.select_predictions["participant_id"]) == set(units.loc[part == "task_select", "participant_id"])
    # The manifests name the subsets, not part numbers: the labels of what each round read and scored.
    assert out.manifest["parts"] == {"fit": ["task_fit", "task_select"], "select": [], "scored": ["task_evaluate"]}
    select = runs.read_manifest(runs.run_dir(tmp_path, out.rounds["select"][0]))
    assert select["parts"] == {"fit": ["task_fit"], "select": ["task_select"], "scored": []}


def test_a_rung_that_chooses_nothing_is_fitted_scored_on_test_select_then_refitted(tmp_path, captured):
    """Every rung has task_select predictions, so leaderboard (b) on task_select compares like with like."""
    units, inputs = _units_and_inputs()
    part = _single_split_part(units)
    _, out = _fit_round(tmp_path, units, inputs, protocol="single_split", search=None, params={"max_iter": 20})
    assert [c["n_rows"] for c in captured] == [int((part == "task_fit").sum()),
                                               int(((part == "task_fit") | (part == "task_select")).sum())]
    assert "refit_iterations" not in out.chosen  # nothing stopped early: the settings as written
    assert out.select_predictions["participant_id"].isin(units.loc[part == "task_select", "participant_id"]).all()
    assert out.manifest["spec"]["refit"] is None if "refit" in out.manifest["spec"] else True


def test_without_refit_the_chosen_model_predicts_test_evaluate_into_its_select_round(tmp_path, captured):
    """Under a tuned threshold the holdout runs without a refit; the chosen select round
    writes task_evaluate's predictions into itself and lists the part scored."""
    units, inputs = _units_and_inputs()
    part = _single_split_part(units)
    _, out = _fit_round(tmp_path, units, inputs, protocol="single_split", search=None,
                        params={"max_iter": 200, "early_stopping": True}, refit=False)
    # Two fits of one model: the trial's, and -- no trial's model is kept in memory -- the
    # same fit again (same rows, same seed) to predict task_evaluate; no refit on both subsets.
    assert len(captured) == 2 and "n_refit_units" not in out.chosen
    assert captured[0] == captured[1] and captured[0]["n_rows"] == int((part == "task_fit").sum())
    assert out.chosen["n_iter"] >= 1
    assert out.rounds == {"select": [out.run_id], "refit": None}
    manifest = out.manifest
    assert manifest["role"] == "select"
    assert manifest["parts"] == {"fit": ["task_fit"], "select": ["task_select"], "scored": ["task_evaluate"]}
    assert set(runs.read_predictions(tmp_path, out.run_id)["participant_id"]) == set(
        units.loc[part == "task_evaluate", "participant_id"])
    assert set(runs.read_select_predictions(tmp_path, out.run_id)["participant_id"]) == set(
        units.loc[part == "task_select", "participant_id"])
    # Asked again, the round is complete and its predictions in place: nothing fitted.
    _, again = _fit_round(tmp_path, units, inputs, protocol="single_split", search=None,
                          params={"max_iter": 200, "early_stopping": True}, refit=False)
    assert again.state == "skipped" and len(captured) == 2


def test_a_search_under_the_holdout_chooses_on_test_select_then_refits(tmp_path, captured):
    units, inputs = _units_and_inputs()
    _, out = _fit_round(tmp_path, units, inputs, protocol="single_split")
    trials = out.trials
    assert len(trials) == 4 and set(trials["inner_round"]) == {0}
    chosen = out.chosen
    assert trials.loc[trials["trial"] == chosen["trial"], "score"].iloc[0] == trials["score"].max()
    assert captured[-1]["params"]["learning_rate"] == chosen["params"]["learning_rate"]
    assert len(captured) == 5 and out.rounds["refit"] == out.run_id


def test_a_tie_is_flagged_in_the_choice_and_drawn_the_same_on_a_rerun(tmp_path):
    """Stumps make max_leaf_nodes irrelevant, so the two trials tie exactly."""
    units, inputs = _units_and_inputs()
    tie = {"method": "grid", "seed": 0, "parameters": {"max_leaf_nodes": {"values": [15, 31]}}}
    params = {"max_iter": 20, "max_depth": 1}
    chosen = {}
    for seed in range(8):
        _, out = _fit_round(tmp_path / f"s{seed}", units, inputs, protocol="single_split", search=tie, params=params,
                            seed=seed)
        assert out.trials["score"].nunique() == 1
        assert out.chosen["tied_trials"] == [0, 1]
        chosen[seed] = out.chosen["trial"]
        _, again = _fit_round(tmp_path / f"r{seed}", units, inputs, protocol="single_split", search=tie, params=params,
                              seed=seed)
        assert again.chosen["trial"] == chosen[seed]
    assert set(chosen.values()) == {0, 1}, "the rung's seed draws the trial, not the order the trials ran in"


# --- the spec and the rounds' identity -----------------------------------------------------------


def _spec(protocol, **changes):
    return ex.load_experiment(_raw(protocol=protocol, **changes))


def test_refit_defaults_to_true_under_single_split_and_is_recorded():
    spec = _spec("single_split")
    assert spec.refit is True and spec.raw["refit"] is True
    assert _spec("single_split", refit=False).raw["refit"] is False
    tuned = {"report": ["auroc"], "threshold_policy": {"policy": "tuned", "objective": "youden"}}
    assert _spec("single_split", metrics=tuned).refit is False  # a tuned threshold turns the refit off
    with pytest.raises(ex.ExperimentError, match="refit is true and the threshold policy is tuned"):
        _spec("single_split", metrics=tuned, refit=True)


@pytest.mark.parametrize("protocol, inner, refit, match", [
    ("nested_cv", "holdout", False, "nested_cv always refits"),
    ("nested_cv", "cv", False, "nested_cv always refits"),
    ("single_split", None, "yes", "true or false"),
])
def test_refit_false_belongs_to_single_split(protocol, inner, refit, match):
    """nested_cv's rounds validate its final refit, so they always refit."""
    with pytest.raises(ex.ExperimentError, match=match):
        _spec(protocol, inner=inner, refit=refit)


def test_a_round_is_its_fit_subset_names_and_part_numbers_are_labels():
    """A round hashes the people it is fitted on and chosen on, never the names of its parts, so a
    single_split round on the same people as an inner-holdout round is one round; other people, another."""
    base = fit.plan_fit(model="hgb", params={"max_iter": 20, "early_stopping": True}, task_record=RECORD,
                        weighting="per_person", level="unit", inputs=[{"source": "calendar"}],
                        selection={"by": "validation_loss"}, seed=0, split_id="s" * 16, cohort="aou",
                        labelling_id="L", canonical_build_id=None)
    people = {k: [f"p{k}{i}" for i in range(3)] for k in range(5)}
    rotated = fit.round_spec(base, role="select", fit_ids=people[2] + people[3] + people[4], select_ids=people[1])
    same = fit.round_spec(base, role="select", fit_ids=people[4] + people[2] + people[3], select_ids=people[1])
    other = fit.round_spec(base, role="select", fit_ids=people[2] + people[3], select_ids=people[1])
    assert runs.round_id(rotated, outer=0) == runs.round_id(same, outer=0)
    assert runs.round_id(rotated, outer=0) != runs.round_id(other, outer=0)
    assert rotated.folds == {"fit": runs.people_fingerprint(people[2] + people[3] + people[4]),
                             "select": runs.people_fingerprint(people[1])}
    assert json.loads(json.dumps(rotated.payload())) == rotated.payload()
    assert runs.compute_run_id(runs.RunSpec.from_payload(rotated.payload()), outer=0) == runs.compute_run_id(
        rotated, outer=0)


def test_a_scored_subset_with_no_matched_set_is_refused_at_planning():
    """A matched reading needs sets on task_select and task_evaluate; a split that leaves none there is
    refused before anything is fitted, rather than after every fit."""
    import types

    import pandas as pd

    spec = _spec("single_split")
    people = [("a", "task_fit", "case"), ("b", "task_fit", "control"), ("c", "task_select", "case"),
              ("d", "task_select", "control"), ("e", "task_evaluate", "case"), ("f", "task_evaluate", "control")]
    units = pd.DataFrame(people, columns=["participant_id", "task_set", "target"])
    task = types.SimpleNamespace(units=units)
    in_sets = units.assign(set_id=[0, 0, 1, 1, 2, 2])
    ex._check_single_split(task, spec, matched=types.SimpleNamespace(units=in_sets))
    no_select = in_sets.loc[in_sets["task_set"] != "task_select"]
    with pytest.raises(ex.ExperimentError, match="task_select's matched sets hold no member of \\['case', 'control'\\]"):
        ex._check_single_split(task, spec, matched=types.SimpleNamespace(units=no_select))
    with pytest.raises(ex.ExperimentError, match="task_evaluate holds no unit of \\['case'\\]"):
        ex._check_single_split(types.SimpleNamespace(units=units.loc[units["participant_id"] != "e"]), spec)
