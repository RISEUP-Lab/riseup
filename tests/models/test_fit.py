"""``models/fit.py``: a job's rounds in the run tree, each keyed by what its fit is.

The pure pieces (weights, outputs, resolved parameters) as before; the fitting
through ``fit.fit`` (a job: a rung's outer round) and ``fit.round_spec`` (one
round's identity). The run tree's layout and sharing are
``tests/models/test_run_tree.py``'s.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from riseup.models import fit, schema
from riseup.models.tasks import units as task_units
from riseup.models.io import runs
from tests.models import _units

pytest.importorskip("sklearn")

CLASSES = ("case", "control")
#: ``TaskUnits.record()`` of an invented task: what the task level hashes (``fit.task_content``).
RECORD = {
    "task_spec": {"labelling": "mood", "level": "participant", "split": "mood_v1", "classes": {"case": ["case"]}},
    "task_spec_hash": "a" * 16, "units_hash": "b" * 16, "label_source_version": "sha256:" + "c" * 8,
    "assignment_hash": "d" * 16, "fold_assignment_hash": "e" * 16,
}
#: One outer round over five parts: fitted on 2-4, chosen on 1, scoring 0.
PARTS = {"fit": [2, 3, 4], "select": [1], "evaluate": [0]}


def _spec(model="hgb", params=None, weighting="per_person", **kw):
    """A rung's base spec (``fit.plan_fit``): its task, learner and setting levels, the seed, its selection."""
    return fit.plan_fit(
        model=model, params=params or {}, task_record=RECORD, weighting=weighting, level=kw.pop("level", "unit"),
        inputs=kw.pop("inputs", [{"source": "fake"}]), selection=kw.pop("selection", None),
        seed=kw.pop("seed", 0), split_id="s" * 16, cohort="aou", labelling_id="L", canonical_build_id=None,
        permute_targets=kw.pop("permute_targets", None),
    )


def _round(units, predict=0, tune=1):
    """The fit, select and predicted units of one round; the predicted ones with their observation columns
    only, as the runner hands them."""
    fold = units["outer_fold"]
    fit_mask = (fold != predict) & (fold != tune)
    return (units.loc[fit_mask.to_numpy(dtype=bool)],
            units.loc[(fold == tune).to_numpy(dtype=bool)],
            units.loc[(fold == predict).to_numpy(dtype=bool), task_units.OBSERVATION_COLUMNS])


def _fit(root, spec, units, inputs, **kw):
    u_fit, u_tune, u_pred = _round(units)
    return fit.fit(root, spec=spec, outer=0, parts=PARTS, inputs=inputs, units_fit=u_fit, units_tune=u_tune,
                   units_predict=u_pred, class_names=kw.pop("class_names", CLASSES),
                   positive_class=kw.pop("positive_class", "case"), refit=True, **kw)


# --- the pure pieces ----------------------------------------------------------------


def test_per_person_weights_give_every_person_the_same_total_and_a_mean_of_one():
    ids = pd.Series(["a"] * 6 + ["b"] * 2 + ["c"])
    w = fit.person_weights(ids, "per_person")
    totals = pd.Series(w).groupby(ids).sum()
    assert np.allclose(totals, totals.iloc[0]) and np.isclose(w.mean(), 1.0)
    assert fit.person_weights(ids, "none") is None
    with pytest.raises(ValueError, match="weighting"):
        fit.person_weights(ids, "per_unit")


def test_a_binary_task_writes_its_positive_class_only_a_multiclass_one_every_class():
    assert fit.output_names(CLASSES, "case") == ["case"]
    assert fit.output_names(("a", "b", "c"), None) == ["a", "b", "c"]
    y = fit.class_indices(pd.Series(["case", "control", "case"]), CLASSES, "case")
    assert y.tolist() == [1, 0, 1]
    with pytest.raises(ValueError, match="no class"):
        fit.class_indices(pd.Series(["case", "other"]), CLASSES, "case")


def test_the_resolved_parameters_are_what_the_setting_is():
    """A builder default is part of the setting's identity; an unknown parameter is refused."""
    resolved = fit.resolve_params("hgb", {"max_iter": 50})
    assert resolved["max_iter"] == 50 and resolved["learning_rate"] == 0.1 and resolved["early_stopping"] is False
    with pytest.raises(ValueError, match="takes no parameter"):
        fit.resolve_params("hgb", {"n_estimators": 5})
    assert runs.level_hashes(_spec(params={"max_iter": 100})) == runs.level_hashes(_spec())


def _ids(units, *parts):
    return units.loc[units["outer_fold"].isin(parts), "participant_id"].astype(str)


def test_a_change_moves_its_own_level_and_what_lies_below_never_above():
    """The setting's hash moves with a parameter, the learner's with the model or the weighting, the
    round's with the seed or the people; each level above stays."""
    units = _units.units_table()
    base = runs.level_hashes(_spec())
    changes = {
        "setting": _spec(params={"max_iter": 50}),
        "learner": _spec(weighting="none"),
        "learner-model": _spec(model="logreg"),
        "round": _spec(seed=1),
    }
    for moved, spec in changes.items():
        hashes = runs.level_hashes(spec)
        level = runs.LEVELS.index(moved.split("-")[0])
        for i, name in enumerate(runs.LEVELS):
            if i < level:
                assert hashes[name] == base[name], (moved, name)  # a level above never moves
            elif i == level:
                assert hashes[name] != base[name], (moved, name)  # the changed level does
        # (what lies below may: another model's resolved defaults are another setting)
    # The people a round reads: another select part, another round of the same setting.
    one = fit.round_spec(_spec(), role="select", fit_ids=_ids(units, 2, 3, 4), select_ids=_ids(units, 1))
    other = fit.round_spec(_spec(), role="select", fit_ids=_ids(units, 1, 3, 4), select_ids=_ids(units, 2))
    assert runs.round_id(one, outer=0) != runs.round_id(other, outer=0)
    assert runs.split_round_id(runs.round_id(one, outer=0))["setting"] == \
        runs.split_round_id(runs.round_id(other, outer=0))["setting"]
    # The outer label is readable, in no hash: the same fit under another label is one round hash.
    assert runs.split_round_id(runs.round_id(one, outer=3))["round"].endswith(runs.level_hashes(one)["round"])
    # A refit at a chosen count is another round of the same setting.
    refit = fit.round_spec(_spec(), role="refit", fit_ids=_ids(units, 1, 2, 3, 4), selection=None)
    at_count = fit.round_spec(_spec(), role="refit", fit_ids=_ids(units, 1, 2, 3, 4), iterations=7, selection=None)
    assert runs.level_hashes(refit)["round"] != runs.level_hashes(at_count)["round"]
    assert runs.level_hashes(refit)["setting"] == runs.level_hashes(at_count)["setting"]


# --- fitting ------------------------------------------------------------------------


def test_a_job_writes_its_select_and_refit_rounds_and_is_skipped_when_asked_again(tmp_path):
    units = _units.units_table()
    inputs = _units.inputs_for(units)
    spec = _spec()
    first = _fit(tmp_path, spec, units, inputs)
    assert first.state == "fitted" and schema.ROUND_ID_PATTERN.fullmatch(first.run_id)
    assert first.rounds["refit"] == first.run_id and len(first.rounds["select"]) == 1
    (select_id,) = first.rounds["select"]
    # The refit round holds the evaluate part's predictions; the select round the select part's. No model file.
    table = runs.read_predictions(tmp_path, first.run_id)
    schema.assert_predictions(table)
    _, u_tune, u_pred = _round(units)
    assert set(table["output"]) == {"case"} and len(table) == len(u_pred)
    assert set(table["participant_id"]) == set(u_pred["participant_id"])
    assert set(runs.read_select_predictions(tmp_path, select_id)["participant_id"]) == set(u_tune["participant_id"])
    assert sorted(p.name for p in runs.run_dir(tmp_path, first.run_id).iterdir()) == [
        "manifest.json", "predictions.parquet"]
    assert sorted(p.name for p in runs.run_dir(tmp_path, select_id).iterdir()) == [
        "manifest.json", "select_predictions.parquet"]
    manifest = runs.read_manifest(runs.run_dir(tmp_path, first.run_id))
    assert manifest["status"] == "complete" and manifest["output_kind"] == "probability"
    assert manifest["role"] == "refit" and manifest["parts"] == {"fit": [1, 2, 3, 4], "select": [], "scored": [0]}
    assert manifest["spec"]["folds"] == {"fit": runs.people_fingerprint(_ids(units, 1, 2, 3, 4))}
    select = runs.read_manifest(runs.run_dir(tmp_path, select_id))
    assert select["role"] == "select" and select["parts"] == {"fit": [2, 3, 4], "select": [1], "scored": []}
    # The trials: one, the rung's own setting, in the select round.
    assert len(first.trials) == 1 and first.trials["round"].iloc[0] == select_id
    assert first.chosen["trial"] == 0 and first.chosen["n_refit_units"] == len(units) - len(u_pred)
    again = _fit(tmp_path, spec, units, inputs)
    assert again.state == "skipped" and again.run_id == first.run_id and again.rounds == first.rounds


def test_a_planted_signal_is_found_out_of_part(tmp_path):
    from sklearn.metrics import roc_auc_score

    units = _units.units_table(n_people=60)
    inputs = _units.inputs_for(units)
    out = _fit(tmp_path, _spec(), units, inputs)
    truth = units.loc[units["outer_fold"] == 0]  # the scorer's side holds the targets; the fit never did
    table = runs.read_predictions(tmp_path, out.run_id).merge(
        truth[["participant_id", "window_start", "target"]].astype({"participant_id": "string"}),
        on=["participant_id", "window_start"])
    assert roc_auc_score(table["target"] == "case", table["value"]) > 0.75


def test_early_stopping_chooses_on_the_select_part_and_the_refit_runs_for_its_count(tmp_path):
    units = _units.units_table(n_people=60)
    inputs = _units.inputs_for(units)
    spec = _spec(params={"early_stopping": True, "max_iter": 200}, selection={"by": "validation_loss"})
    out = _fit(tmp_path, spec, units, inputs)
    (select_id,) = out.rounds["select"]
    select = runs.read_manifest(runs.run_dir(tmp_path, select_id))
    assert 0 < select["chosen_iteration"] <= 200 and select["stop_reason"] == "validation_loss"
    assert select["spec"]["selection"] == {"by": "validation_loss"}
    assert out.chosen["refit_iterations"] == select["chosen_iteration"]
    refit = out.manifest
    assert refit["spec"]["refit"] == {"iterations": select["chosen_iteration"]} and "selection" not in refit["spec"]
    # The refit round sits under the select round's setting: its spec is the setting as chosen, with the
    # count at the round; the model it ran was built for that count, early stopping off.
    assert refit["spec"]["model"] == select["spec"]["model"]
    assert runs.split_round_id(out.run_id)["setting"] == runs.split_round_id(select_id)["setting"]
    assert refit["chosen"] == {} or "n_iter" not in refit["chosen"]


def test_a_weighted_fit_of_a_model_that_takes_no_weights_is_refused_before_any_round(tmp_path):
    units = _units.units_table()
    inputs = _units.inputs_for(units)
    spec = _spec(model="sklearn", params={"estimator": "sklearn.neighbors.KNeighborsClassifier"})
    with pytest.raises(ValueError, match="takes no sample weights"):
        _fit(tmp_path, spec, units, inputs)
    assert not (tmp_path / runs.RUNS_DIRNAME).exists()
    ok = _spec(model="sklearn", params={"estimator": "sklearn.neighbors.KNeighborsClassifier"}, weighting="none")
    assert _fit(tmp_path, ok, units, inputs).state == "fitted"


def test_every_table_fit_is_given_each_rows_person(tmp_path, monkeypatch):
    """The round's fit and its refit pass each fit row's person (``groups``), which ``CalibratedClassifierCV``'s
    folds are grouped by: one per row, the person of that row."""
    from riseup.models.tabular import models as table_models

    units = _units.units_table()
    inputs = _units.inputs_for(units)
    real = table_models.TableModel.fit
    given: list[tuple[int, list]] = []

    def recording(self, X, *args, groups=None, **kwargs):
        assert groups is not None and len(groups) == len(X)
        given.append((len(X), sorted(set(groups))))
        return real(self, X, *args, groups=groups, **kwargs)

    monkeypatch.setattr(table_models.TableModel, "fit", recording)
    spec = _spec(model="sklearn", params={"estimator": "sklearn.calibration.CalibratedClassifierCV",
                                          "estimator_params": {"cv": 2}})
    assert _fit(tmp_path, spec, units, inputs).state == "fitted"
    u_fit, u_tune, _ = _round(units)
    fit_people = sorted(set(u_fit["participant_id"].astype(str)))
    refit_people = sorted(set(pd.concat([u_fit, u_tune])["participant_id"].astype(str)))
    assert given == [(len(u_fit), fit_people), (len(u_fit) + len(u_tune), refit_people)]


def test_a_nested_runs_inner_cv_fits_and_its_final_round_give_each_rows_person(tmp_path_factory, monkeypatch):
    """Under ``nested_cv`` with ``inner: "cv"``, the inner rounds' fits and the final round's fit pass each fit row's
    person too, so ``CalibratedClassifierCV``'s folds are grouped there as in a single split."""
    from riseup import experiments
    from riseup.models.tabular import models as table_models
    from tests.models import _kept_root as kr

    root = kr.write_root(tmp_path_factory.mktemp("grouped-nested") / "root")
    kr.build_features(root)
    real = table_models.TableModel.fit
    given: list[bool] = []

    def recording(self, X, *args, groups=None, **kwargs):
        given.append(groups is not None and len(groups) == len(X))
        return real(self, X, *args, groups=groups, **kwargs)

    monkeypatch.setattr(table_models.TableModel, "fit", recording)
    rung = {"model": "sklearn", "params": {"estimator": "sklearn.calibration.CalibratedClassifierCV",
                                           "estimator_params": {"cv": 2}}, "sources": [kr.FEATURES]}
    path = kr.spec(root.parent / "specs", "nested_cv", "cv", rungs={"cal": rung}, metrics=("auroc",))
    experiments.run(root, path, progress=False)
    plan = experiments.prepare(root, experiments.load(path))
    assert len(given) > len(plan.rounds) and all(given), given


def test_a_round_that_fails_mid_fit_is_recorded_failed_and_resumes(tmp_path, monkeypatch):
    from riseup.models.tabular import models as table_models

    units = _units.units_table()
    inputs = _units.inputs_for(units)
    real = table_models.TableModel.fit
    calls = {"n": 0}

    def dying(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("dies")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(table_models.TableModel, "fit", dying)
    with pytest.raises(RuntimeError, match="dies"):
        _fit(tmp_path, _spec(), units, inputs)
    (failed,) = runs.list_rounds(tmp_path)
    assert runs.read_manifest(runs.run_dir(tmp_path, failed))["status"] == "failed"
    assert runs.run_state(runs.run_dir(tmp_path, failed)) == "resumable"
    out = _fit(tmp_path, _spec(), units, inputs)
    assert out.state == "fitted" and out.rounds["select"] == [failed]
    assert runs.read_manifest(runs.run_dir(tmp_path, failed))["status"] == "complete"


def test_a_multiclass_job_writes_every_class(tmp_path):
    classes = ("a", "b", "c")
    units = _units.units_table(n_people=45, classes=classes)
    inputs = _units.inputs_for(units, positive="a")
    out = _fit(tmp_path, _spec(), units, inputs, class_names=classes, positive_class=None)
    table = runs.read_predictions(tmp_path, out.run_id)
    assert set(table["output"]) == set(classes)
    sums = table.groupby(["participant_id", "window_start"])["value"].sum()
    assert np.allclose(sums, 1.0)


def test_a_job_takes_a_base_spec_not_a_round(tmp_path):
    units = _units.units_table()
    inputs = _units.inputs_for(units)
    closed = fit.round_spec(_spec(), role="select", fit_ids=_ids(units, 2, 3, 4), select_ids=_ids(units, 1))
    with pytest.raises(ValueError, match="no role"):
        _fit(tmp_path, closed, units, inputs)


def test_an_array_model_states_its_epochs_and_a_selection_metric_waits_for_the_scorer():
    """``max_epochs`` decides the result, so it has no default; choosing by a metric
    needs ``riseup.analysis.selection``, handed in by the runner."""
    with pytest.raises(ValueError, match="max_epochs"):
        fit.resolve_params("mlp", {})
    assert fit.resolve_params("mlp", {"max_epochs": 3})["max_epochs"] == 3
    with pytest.raises(ValueError, match="takes no parameter"):
        fit.resolve_params("hgb", {"max_epochs": 3})
    tune_index = pd.DataFrame({"participant_id": ["a"], "target": ["case"], "window_start": [pd.Timestamp("2022-01-03")],
                               "window_end": [pd.Timestamp("2022-01-10")]})
    assert fit._selection(None, None, tune_index, class_names=CLASSES, positive_class="case") is None
    with pytest.raises(NotImplementedError, match="analysis.selection"):  # no scorer handed in
        fit._selection({"metric": "auroc", "level": "person"}, None, tune_index, class_names=CLASSES,
                       positive_class="case")
    # The lent scorer: selection_scorer(names) -> (fn, directions), fn(rows) -> {name: value},
    # the levels, the task's kind and the positive class bound by the lender (tests/experiments/test_selection_scorer.py).
    seen = {}

    def lent(names):
        seen["names"] = list(names)

        def scorer(rows, **kw):
            seen.update(kw, n=len(rows))
            return {"brier": 0.7}
        return scorer, {"brier": "min"}

    # The model's declared output kind is read, never assumed.
    fn, direction = fit._selection({"metric": "brier", "level": "person"}, lent, tune_index, class_names=CLASSES,
                                   positive_class="case", output_kind="probability")
    assert direction == "min" and fn(np.array([1]), np.array([[0.2, 0.8]])) == 0.7
    assert seen == {"names": ["brier"], "n": 1, "threshold": None}


def test_a_networks_chooser_scores_its_selection_data_at_the_rounds_threshold():
    """Under a vote every selection score is taken at the round's cut-off, what a network stops early on too: the
    chooser passes the scorer the threshold it is given (the round's, ``_Scoring.threshold_for``, which its recorded
    selection scores read), and AUROC then reads each person's share of windows at or above it."""
    from riseup.analysis import selection as analysis_selection
    from riseup.experiments import pipeline

    index = pd.DataFrame({"participant_id": [f"p{i // 3}" for i in range(12)],
                          "target": ["case"] * 6 + ["control"] * 6,
                          "window_start": pd.date_range("2022-01-03", periods=12, freq="7D"),
                          "window_end": pd.date_range("2022-01-10", periods=12, freq="7D")})
    positive = np.array([0.9, 0.6, 0.2, 0.7, 0.3, 0.2, 0.4, 0.6, 0.1, 0.2, 0.1, 0.3])
    proba = np.column_stack([1 - positive, positive])  # a binary model's positive class is its column 1
    voting = pipeline._selection_scorer("binary", "participant", level="participant", positive_class="case",
                                        aggregation="majority_vote")
    fn, direction = fit._selection({"metric": "auroc", "level": "participant"}, voting, index, class_names=CLASSES,
                                   positive_class="case", output_kind="probability", threshold=0.5)
    rows = fit._selection_rows(index, proba, class_names=CLASSES, positive_class="case", output_kind="probability")
    expected = analysis_selection.score(rows, metric="auroc", level="participant", task_level="participant",
                                        task_kind="binary", positive_class="case", aggregation="majority_vote",
                                        threshold=0.5)
    # Shares 2/3, 1/3 (cases) and 1/3, 0 (controls): one tie across the classes.
    assert direction == "max" and fn(None, proba) == expected == 0.875


def test_a_selection_score_undefined_on_the_tuning_data_fails_the_trial_and_a_refusal_stops_the_run():
    """A network's chooser on a tuning fold of one class only cannot score it: the trial fails with the reason
    (``search.TrialFailed``), so the round has no model there and the run goes on; a metric's ``ValueError`` is
    read the same way. A refusal (any other ``SchemaError``) is a configuration, and is raised."""
    from riseup.experiments import pipeline
    from riseup.models import search

    def index(targets):
        return pd.DataFrame({"participant_id": [f"p{i}" for i in range(len(targets))], "target": targets,
                             "window_start": pd.date_range("2022-01-03", periods=len(targets), freq="7D"),
                             "window_end": pd.date_range("2022-01-10", periods=len(targets), freq="7D")})

    real = pipeline._selection_scorer("binary", "participant", level="participant", positive_class="case")
    proba = np.tile([0.3, 0.7], (4, 1))
    selection = {"metric": "auroc", "level": "participant"}
    kw = dict(class_names=CLASSES, positive_class="case", output_kind="probability")
    fn, _ = fit._selection(selection, real, index(["case", "control"] * 2), **kw)
    assert fn(None, proba) == 0.5
    fn, _ = fit._selection(selection, real, index(["control"] * 4), **kw)
    with pytest.raises(search.TrialFailed) as failed:
        fn(None, proba)
    assert failed.value.reason == fit.NOT_SCORED_ON_SELECTION.format(
        reason="the rows hold one class only; a selection score needs people of both")

    def lent(error):
        def scorer(rows, **kw):
            raise error
        return lambda names: (scorer, {"auroc": "max"})

    fn, _ = fit._selection(selection, lent(ValueError("undefined here")), index(["case", "control"] * 2), **kw)
    with pytest.raises(search.TrialFailed, match="undefined here"):
        fn(None, proba)
    fn, _ = fit._selection(selection, lent(schema.SchemaError("refused")), index(["case", "control"] * 2), **kw)
    with pytest.raises(schema.SchemaError, match="refused") as refused:
        fn(None, proba)
    assert not isinstance(refused.value, search.TrialFailed)


def test_a_per_epoch_report_leaves_out_what_is_undefined_metric_by_metric_and_raises_a_refusal():
    """A network's per-epoch report on a set chooses nothing: a regressor's constant prediction leaves out the
    calibration slope alone (its MAE reported), NaN predictions leave out every metric; a refusal is raised."""
    from riseup.experiments import pipeline

    def scoring(scorer):
        return fit._Scoring(scorer=scorer, target={"metric": "mae", "level": "participant"},
                            tracked=("mae", "calibration_slope"), threshold_policy=None, round_threshold=None,
                            class_names=(), positive_class=None, task_level="session")

    n = 8
    index = pd.DataFrame({"participant_id": pd.array([f"p{i % 4}" for i in range(n)], dtype="string"),
                          "session_id": pd.array([f"s{i}" for i in range(n)], dtype="string"),
                          "window_start": pd.date_range("2026-01-05", periods=n, freq="D"),
                          "window_end": pd.date_range("2026-01-06", periods=n, freq="D"),
                          "target_value": np.arange(n, dtype="float64")})
    real = pipeline._selection_scorer(schema.REGRESSION, "session", level="participant", positive_class=None,
                                      aggregation="mean_value")
    report = scoring(real).epoch_scorer(index, None, output_kind="regression")
    constant = report(None, np.full(n, 0.5))
    assert set(constant) == {"mae"} and constant["mae"] == pytest.approx(np.mean(np.abs(0.5 - np.arange(n))))
    assert report(None, np.full(n, np.nan)) == {}

    def refusing(names):
        def fn(rows, **kw):
            raise schema.SchemaError("refused")
        return fn, {name: "min" for name in names}

    with pytest.raises(schema.SchemaError, match="refused"):
        scoring(refusing).epoch_scorer(index, None, output_kind="regression")(None, np.full(n, 0.5))


# --- the refit's iteration count ----------------------------------------------------------------------


def test_the_refit_runs_the_median_count_rounded_half_up():
    """Half up, never Python's half-to-even ``round``: 2.5 gives 3, as 3.5 gives 4."""
    assert [fit.refit_iterations(c) for c in ([2, 3], [3, 4], [5], [1, 4, 9], [7, 8, 9, 10])] == [3, 4, 5, 4, 9]


def test_the_refit_count_is_spelled_once():
    """The fitter runs it and the planner names the refit round by it: a median rounded anywhere else in
    ``riseup/models`` is a second spelling of the rule (``fit.refit_iterations``)."""
    import ast
    import pathlib

    models = pathlib.Path(fit.__file__).resolve().parent
    found = []
    for path in sorted(models.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "floor"
                    and any(isinstance(n, ast.Attribute) and n.attr == "median" for n in ast.walk(node))):
                found.append(f"{path.relative_to(models)}:{node.lineno}")
    assert found == [f"fit.py:{_line_of_the_rule()}"], found


def _line_of_the_rule() -> int:
    import inspect

    source, start = inspect.getsourcelines(fit.refit_iterations)
    return start + next(i for i, line in enumerate(source) if "math.floor" in line)


# --- an unsearched job's one trial ------------------------------------------------------------------


def test_an_unsearched_jobs_one_trial_carries_its_selection_score_for_a_network_as_for_a_table_model(tmp_path):
    """The trial's score is its select round's, the setting's, for an ``mlp`` as for an ``hgb``: a scored trial
    never reads as an unscored one (NaN)."""
    import math

    pytest.importorskip("torch")
    from riseup import experiments
    from tests.models import _recording as rc

    root = rc.write_root(tmp_path / "root")
    captured: dict[str, list] = {}
    with pytest.MonkeyPatch.context() as patch:
        rc.install_fake_wandb(patch)
        for name in ("_fit_array_job", "_fit_table_job"):
            def wrapped(*args, _real=getattr(fit, name), _name=name, **kwargs):
                outcome = _real(*args, **kwargs)
                captured.setdefault(_name, []).append(outcome)
                return outcome

            patch.setattr(fit, name, wrapped)
        experiments.run(root, rc.spec(tmp_path, {"net": rc.MLP_RUNG, "boost": rc.BOOST_RUNG}), progress=False,
                        device="cpu")
    for name in ("_fit_array_job", "_fit_table_job"):
        (outcome,) = captured[name]
        (setting,) = outcome.settings.values()
        (score,) = outcome.trials["score"].tolist()
        assert setting["status"] == "ok" and math.isfinite(score) and score == setting["score"], (name, score)
