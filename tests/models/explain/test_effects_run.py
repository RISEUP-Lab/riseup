"""ALE and block occlusion in an explanation: ``models.explain.explanations`` and ``python -m riseup.run.explain``.

What it pins:

- **which models**: ``explanations.methods_for`` offers ``ale`` to every table model but the floors, and
  ``occlusion`` to the networks reading one unit at a time, never to a sequence network;
- **the plan**: ALE's settings in the identity (its bins, its fewest units per bin, its c-ICE people, its seed and
  the rule choosing its inputs, never the inputs it picks), occlusion's blocks and removal; named effect inputs
  are another explanation; refused: ALE asked for without permutation importance to choose its inputs and none
  named, effect inputs naming no input of the model, effect inputs without ALE, ALE on a classifier giving scores
  alone; left out of a default run, with a note, where it cannot be read;
- **ALE end to end**, on a ``nested_cv`` root whose experiment kept its scoring models: the effects table passes
  its gate; each input explained has its pooled curve and one curve per round, the pooled curve's units the sum of
  the rounds'; the inputs are the ones the pooled permutation losses rank first, at most two from one group; each
  round draws c-ICE lines of its own people, one unit each; the steps feature's pooled curve falls (``unwell``
  people walk less); the manifest's ``effects`` names the rule and each input's missing units and rounds without
  a curve; the dry run's estimate prices the predictions;
- **occlusion end to end**, on the same root's network: its importance rows per round and pooled (the pooled row
  the mean of the rounds'), its attribution rows per channel, hour and day, as many as the plan estimated;
- **the network's arrays at planning**: a round above the memory limit refused before any model is read, in one
  sentence naming the largest round, its price, the reason and the remedy; a warning that the arrays are close to
  the memory the process may use said once, for the largest round, at planning, and not again as rounds load.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import types

import numpy as np
import pandas as pd
import pytest

from riseup import experiments
from riseup.models import experiment as ex
from riseup.models.explain import explanations
from riseup.models.explain import ExplainRefused, effects, tables
from tests.models import _kept_root as kr

pytest.importorskip("sklearn")
pytest.importorskip("captum")
pytest.importorskip("torch")

RUNGS = {
    "logreg": {"model": "logreg", "sources": [kr.FEATURES]},
    "mlp": {"model": "mlp", "params": kr.MLP, "channels": ["steps", "hr_avg"]},
}


# --- which models ------------------------------------------------------------------------------------


def test_ale_is_offered_to_every_table_model_but_the_floors_and_occlusion_to_unit_level_networks():
    table = {"kind": "table", "columns": ["a"]}
    assert explanations.methods_for("logreg", table) == ("permutation", "linear", "ale")
    assert explanations.methods_for("hgb", table) == ("permutation", "shap", "ale")
    assert explanations.methods_for("sklearn", table) == ("permutation", "ale")
    assert explanations.methods_for("dummy_prior", table) == ("permutation",)
    unit = {"kind": "array", "channels": ["steps"], "level": "unit"}
    assert explanations.methods_for("mlp", unit) == ("permutation", "integrated_gradients", "occlusion")
    assert explanations.methods_for("mlp", {**unit, "level": "sequence"}) == ("permutation", "integrated_gradients")


# --- the rule choosing ALE's inputs --------------------------------------------------------------------


def _found(model: str = "logreg") -> types.SimpleNamespace:
    h16 = "0123456789abcdef"
    return types.SimpleNamespace(record={"learner": {"model": model}}, root=pathlib.Path("unused"),
                                 round_id=f"task-mood-{h16}/learner-{model}-{h16}/setting-{h16}/round-refit-{h16}",
                                 filesystem=None)


COLUMNS = ["steps__mean", "steps__std", "hr__mean"]
CHOSEN = ("permutation", "linear", "ale")


def _rule(chosen=CHOSEN, *, asked=CHOSEN, effect_inputs=None, model="logreg", notes=None):
    return explanations._effects_rule(_found(model), chosen, asked=asked, effect_inputs=effect_inputs,
                                      columns=COLUMNS, notes=[] if notes is None else notes)


def test_the_default_rule_is_permutations_and_names_no_input():
    assert _rule() == (CHOSEN, {"by": "permutation", "n": effects.DEFAULT_EFFECT_INPUTS,
                                "per_group": effects.DEFAULT_EFFECT_PER_GROUP})
    assert _rule(("permutation", "linear"), asked=None) == (("permutation", "linear"), None)


def test_named_inputs_are_the_rule_in_their_order():
    assert _rule(effect_inputs=["steps__std", " hr__mean", "steps__std"])[1] == {"named": ["steps__std", "hr__mean"]}
    assert _rule(("ale",), asked=["ale"], effect_inputs=["hr__mean"]) == (("ale",), {"named": ["hr__mean"]})


@pytest.mark.parametrize("kwargs, words", [
    ({"chosen": ("ale",), "asked": ["ale"]}, "--effect-inputs"),
    ({"effect_inputs": ["steps__max"]}, "not inputs of the model"),
    ({"effect_inputs": ["", " "]}, "name no input"),
    ({"chosen": ("permutation",), "asked": ["permutation"], "effect_inputs": ["hr__mean"]},
     "does not run"),
])
def test_the_rule_refuses_what_it_cannot_read(kwargs, words):
    with pytest.raises(ExplainRefused, match=words):
        _rule(**kwargs)


def test_a_default_run_without_permutation_leaves_ale_out_with_a_note():
    notes: list[str] = []
    assert _rule(("linear", "ale"), asked=None, notes=notes) == (("linear",), None)
    assert len(notes) == 1 and "ALE left out" in notes[0] and "permutation" in notes[0]


def test_a_classifier_giving_scores_alone_has_no_ale(monkeypatch):
    from riseup.models.io import runs

    monkeypatch.setattr(runs, "read_manifest", lambda *a, **k: {"output_kind": "score"})
    with pytest.raises(ExplainRefused, match="scores"):
        _rule(("permutation", "ale"), asked=["permutation", "ale"], model="sklearn")
    with pytest.raises(ExplainRefused, match="scores"):
        _rule(("permutation", "ale"), asked=None, model="sklearn", effect_inputs=["hr__mean"])
    notes: list[str] = []
    assert _rule(("permutation", "ale"), asked=None, model="sklearn", notes=notes) == (("permutation",), None)
    assert "ALE left out" in notes[0]
    monkeypatch.setattr(runs, "read_manifest", lambda *a, **k: {"output_kind": "probability"})
    assert _rule(("permutation", "ale"), asked=None, model="sklearn")[0] == ("permutation", "ale")


# --- end to end, on a nested_cv root that kept its scoring models ----------------------------------


@dataclasses.dataclass(frozen=True)
class Nested:
    root: pathlib.Path
    analysis_id: str


@pytest.fixture(scope="module")
def nested(tmp_path_factory) -> Nested:
    directory = tmp_path_factory.mktemp("explain-effects")
    root = kr.write_root(directory / "root", seed=0)
    kr.build_features(root)
    ran = experiments.run(root, kr.spec(directory / "specs", "nested_cv", "holdout", rungs=RUNGS), progress=False,
                          options=ex.ExperimentOptions(keep_scoring_models=True))
    return Nested(root, ran.scored["analysis_id"])


def _explain(root: pathlib.Path, *argv) -> int:
    from riseup.run import explain as runner

    try:
        code = runner.main(["--data-root", str(root), "--no-figures", *[str(a) for a in argv]])
    except SystemExit as stop:
        return stop.code if isinstance(stop.code, int) else 1
    return 0 if code is None else code


def _explained(nested: Nested, rung: str, *argv) -> pathlib.Path:
    before = {p.name for p in (nested.root / "runs").glob("explain-*")}
    assert _explain(nested.root, "--kept", f"{nested.analysis_id}/{rung}", "--n-draws", 20, *argv) == 0
    [added] = sorted({p.name for p in (nested.root / "runs").glob("explain-*")} - before)
    return nested.root / "runs" / added


def _manifest(run: pathlib.Path) -> dict:
    return json.loads((run / "manifest.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def ale_run(nested) -> pathlib.Path:
    return _explained(nested, "logreg")


def test_every_input_explained_has_its_pooled_curve_and_one_per_round(ale_run):
    manifest = _manifest(ale_run)
    assert manifest["explanandum"] == "scoring_rounds" and manifest["methods"] == ["permutation", "linear", "ale"]
    found = pd.read_parquet(ale_run / "effects.parquet")
    tables.assert_effects(found)
    curves = found.loc[found["method"] == "ale"]
    rounds = {str(p["part"]) for p in manifest["pieces"]}
    assert len(rounds) == kr.N_PARTS
    for name, body in manifest["effects"]["inputs"].items():
        mine = curves.loc[curves["input"] == name]
        drawn = set(mine["round"]) - {tables.ROUND_ALL}
        assert tables.ROUND_ALL in set(mine["round"]), name
        assert drawn == rounds - {str(p) for p in body["rounds_without_curve"]}, name
        pooled = mine.loc[mine["round"] == tables.ROUND_ALL].set_index("position")
        if not body["rounds_without_curve"]:
            # Every round's units in the pooled curve's bins.
            by_round = mine.loc[mine["round"] != tables.ROUND_ALL].groupby("position")["n_units"].sum()
            assert pooled["n_units"].iloc[1:].tolist() == by_round.iloc[1:].tolist(), name


def test_the_inputs_are_those_the_pooled_permutation_losses_rank_first(ale_run):
    manifest = _manifest(ale_run)
    rule = {"by": "permutation", "n": effects.DEFAULT_EFFECT_INPUTS, "per_group": effects.DEFAULT_EFFECT_PER_GROUP}
    assert manifest["effects"]["inputs_rule"] == rule
    assert manifest["spec"]["data"]["settings"]["ale"] == {
        "n_bins": effects.DEFAULT_ALE_BINS, "min_bin_units": effects.DEFAULT_MIN_BIN_UNITS,
        "ice_people": effects.DEFAULT_ICE_PEOPLE, "inputs_rule": rule, "seed": 0}
    importance = pd.read_parquet(ale_run / "importance.parquet")
    own = importance.loc[(importance["method"] == "permutation") & (importance["kind"] == "input")
                         & (importance["round"] == tables.ROUND_ALL)]
    # One group (the store's descriptive family) holds every input: its first two by their own loss.
    expected = sorted(own.itertuples(), key=lambda r: (-r.value, r.input))[:effects.DEFAULT_EFFECT_PER_GROUP]
    assert list(manifest["effects"]["inputs"]) == [r.input for r in expected]
    assert "steps__mean" in manifest["effects"]["inputs"]


def test_the_steps_features_pooled_curve_falls(ale_run):
    found = pd.read_parquet(ale_run / "effects.parquet")
    curve = found.loc[(found["method"] == "ale") & (found["input"] == "steps__mean")
                      & (found["round"] == tables.ROUND_ALL)].sort_values("position")
    assert curve["output"].unique().tolist() == [kr.POSITIVE] and set(curve["scale"]) == {"probability"}
    assert curve["value"].iloc[-1] < curve["value"].iloc[0]


def test_each_round_draws_ice_lines_of_its_own_people_one_unit_each(nested, ale_run):
    found = pd.read_parquet(ale_run / "effects.parquet")
    lines = found.loc[found["method"] == "ice"]
    manifest = _manifest(ale_run)
    split = pd.read_parquet(nested.root / "splits" / f"{kr.SPLIT}.parquet")
    for piece in manifest["pieces"]:
        mine = lines.loc[lines["round"] == str(piece["part"])]
        assert set(mine["input"]) == set(manifest["effects"]["inputs"])
        people = set(split.loc[split["task_fold"] == piece["part"], "participant_id"].astype(str))
        for _, rows in mine.groupby(["input", "output"]):
            units = rows[["participant_id", "window_start"]].drop_duplicates()
            assert units["participant_id"].is_unique
            assert set(units["participant_id"]) <= people
            assert 0 < len(units) <= min(effects.DEFAULT_ICE_PEOPLE, piece["n_people"])
        assert (mine.loc[mine["position"] == 0, "value"] == 0).all()


def test_named_inputs_are_another_explanation_and_alone_need_no_permutation(nested, ale_run):
    run = _explained(nested, "logreg", "--methods", "ale", "--effect-inputs", "steps__mean")
    manifest = _manifest(run)
    assert manifest["methods"] == ["ale"] and manifest["run_id"] != _manifest(ale_run)["run_id"]
    assert manifest["effects"]["inputs_rule"] == {"named": ["steps__mean"]}
    found = pd.read_parquet(run / "effects.parquet")
    assert set(found["input"]) == {"steps__mean"}
    before = pd.read_parquet(ale_run / "effects.parquet")
    same = before.loc[(before["input"] == "steps__mean") & (before["method"] == "ale")]
    # The same grid and the same curves: the steps feature's grid is drawn from its own values alone.
    pd.testing.assert_frame_equal(found.loc[found["method"] == "ale"].reset_index(drop=True),
                                  same.reset_index(drop=True))


def test_ale_without_permutation_or_named_inputs_is_refused(nested, capsys):
    assert _explain(nested.root, "--kept", f"{nested.analysis_id}/logreg", "--methods", "ale") == 1
    err = capsys.readouterr().err
    assert "permutation" in err and "--effect-inputs" in err
    assert _explain(nested.root, "--kept", f"{nested.analysis_id}/logreg", "--effect-inputs", "nope") == 1
    assert "not inputs of the model" in capsys.readouterr().err


def test_the_dry_runs_estimate_prices_ale_and_occlusion(nested):
    from riseup.run import explain as runner

    planned = runner.plan_reference(nested.root, f"{nested.analysis_id}/logreg")
    estimate = runner.plan_record(planned)["estimate"]
    n_columns = len(planned.inputs_record["columns"])
    ice_units = sum(min(effects.DEFAULT_ICE_PEOPLE, p.units["participant_id"].nunique()) for p in planned.pieces)
    assert estimate["n_ale_predictions"] == effects.ale_predictions(
        planned.n_units, n_inputs=min(effects.DEFAULT_EFFECT_INPUTS, n_columns), n_ice_units=ice_units)
    assert "n_occlusion_forwards" not in estimate
    network = runner.plan_reference(nested.root, f"{nested.analysis_id}/mlp", methods=["occlusion"])
    assert runner.plan_record(network)["estimate"]["n_occlusion_forwards"] > 0
    assert network.spec.data["settings"]["occlusion"] == {"blocks": ["channel", "hour", "day"], "removal": "mask"}


def test_occlusion_reads_each_round_and_pools_as_their_mean(nested):
    from riseup.run import explain as runner

    run = _explained(nested, "mlp", "--methods", "occlusion")
    manifest = _manifest(run)
    assert manifest["methods"] == ["occlusion"] and manifest["effects"] is None
    importance = pd.read_parquet(run / "importance.parquet")
    tables.assert_importance(importance)
    assert set(importance["method"]) == {"occlusion"} and set(importance["kind"]) == {"group"}
    assert set(importance["statistic"]) == {"mean_abs"} and set(importance["input"]) == {"steps", "hr_avg"}
    labels = {str(p["part"]) for p in manifest["pieces"]}
    for channel, rows in importance.groupby("input"):
        assert set(rows["round"]) == labels | {tables.ROUND_ALL}, channel
        rounds = rows.loc[rows["round"] != tables.ROUND_ALL, "value"]
        headline = rows.loc[rows["round"] == tables.ROUND_ALL, "value"].iloc[0]
        assert headline == pytest.approx(rounds.mean(), abs=1e-12), channel
    attributions = pd.read_parquet(run / "attributions.parquet")
    assert set(attributions["method"]) == {"occlusion"} and set(attributions["axis"]) == {"channel", "hour", "day"}
    planned = runner.plan_reference(nested.root, f"{nested.analysis_id}/mlp", methods=["occlusion"])
    assert len(attributions) == planned.estimate()["n_attribution_rows"]
    assert np.isfinite(importance["value"]).all()


def test_a_pooled_networks_round_over_the_limit_is_refused_naming_the_largest_round(nested, monkeypatch):
    from riseup.models.data import arrays
    from riseup.preprocessing.io import budget
    from riseup.run import explain as runner

    largest = runner.plan_reference(nested.root, f"{nested.analysis_id}/mlp", methods=["permutation"]).arrays
    assert largest["round"] != tables.ROUND_ALL

    def never(*args, **kwargs):
        raise AssertionError("a model was loaded")

    monkeypatch.setattr(explanations, "_load", never)
    limit = largest["n_bytes"] - 1  # the largest round alone is over it
    with pytest.raises(arrays.MemoryLimitExceeded) as refused:
        runner.plan_reference(nested.root, f"{nested.analysis_id}/mlp", methods=["permutation"],
                              memory_limit_bytes=limit)
    assert str(refused.value) == (
        f"the largest round's arrays (outer round {largest['round']}'s) would hold {largest['statement']}, above the "
        f"limit of {budget.human(limit)}: an explanation holds one round's arrays at a time, over every unit of the "
        "round (permutation importance reads them all), and nothing was explained. Raise the limit on a machine with "
        "the room (--memory-limit-gib on riseup.run.explain; memory_limit_bytes in Python).")


def test_arrays_close_to_the_memory_are_said_once_at_planning_not_again_as_each_round_loads(nested, monkeypatch):
    import warnings

    from riseup.preprocessing.io import processes
    from riseup.run import explain as runner

    monkeypatch.setattr(processes, "memory_warning", lambda n_bytes, *, what: f"{what} would hold about {n_bytes} B")
    with warnings.catch_warnings(record=True) as planning:
        warnings.simplefilter("always")
        planned = runner.plan_reference(nested.root, f"{nested.analysis_id}/mlp", methods=["occlusion"])
    said = [str(w.message) for w in planning if issubclass(w.category, RuntimeWarning)]
    assert said == [f"the largest round's arrays of this explanation would hold about {planned.arrays['n_bytes']} B"]
    with warnings.catch_warnings(record=True) as running:
        warnings.simplefilter("always")
        explanations.run(planned, progress=False, overwrite=True)
    assert not [w for w in running if "assembling these arrays would hold about" in str(w.message)]
