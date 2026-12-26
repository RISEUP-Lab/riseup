"""The stranger outcome root under ``single_split``, and a value task on it, end to end.

``tests/models/tasks/test_stranger_outcome_root.py`` runs a three-class experiment under
``nested_cv``; this file adds the same question under ``single_split`` (the task kind's
handling must not break multiclass under either protocol), and a **value**
task (a regression) through the
public runners: a session-mode value label file written by the package's own writer, the
regression floors and a gradient-boosting regressor on the cohort's per-visit demographics, a
permutation control read on concordance, under ``single_split`` and ``nested_cv``.

The regressors run on the same root, end to end:
``dummy_mean``, an array regressor (``mlp_regressor``), ``xgboost_regressor``,
``random_forest_regressor`` and the generic ``sklearn_regressor`` (``MLPRegressor``), each kept model
applied to a root without the value file (``validated: false``).

The value is invented (a per-visit score derived from the visit's coded state and the person's
age, with noise); nothing is a real participant, id or date.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import pytest

from riseup.models import experiment as ex
from riseup.models import schema
from riseup.preprocessing import schema as pre_schema
from riseup.preprocessing.outcomes import labels
from tests.models.tasks import test_stranger_outcome_root as stranger
from tests.viz import _fixtures

pytest.importorskip("sklearn")

VALUE_LABELLING = "skala_summe"
DEMOGRAPHICS = stranger.DEMOGRAPHICS
UNIT = stranger.UNIT
VALUE_METRICS = ("mae", "rmse", "r2", "skill", "mean_error", "calibration_slope", "concordance")

VALUE_TASK = {"task": "trait_supervised", "target_kind": "value", "labelling": VALUE_LABELLING,
              "labelling_mode": "session", "level": "session", "unit": UNIT, "split": stranger.SPLIT,
              "representative": "all"}


def _value_rows(root: pathlib.Path) -> pd.DataFrame:
    """A session-mode value label file over the outcome root's visits: a number per labelled session."""
    codes = _fixtures.outcome_codes(30)
    people = pd.read_parquet(root / "participants.parquet")[["participant_id", "session_id", "alter_jahre"]]
    kept = codes[codes[_fixtures.CODE_COLUMN].notna()].merge(
        people.astype({"participant_id": str, "session_id": str}).astype(
            {"participant_id": pre_schema.ID_DTYPE, "session_id": pre_schema.ID_DTYPE}),
        on=["participant_id", "session_id"], how="left")
    rng = np.random.default_rng(3)
    value = (4.0 * kept[_fixtures.CODE_COLUMN].to_numpy(dtype="float64")
             + 0.1 * kept["alter_jahre"].to_numpy(dtype="float64") + rng.normal(0, 1, len(kept)))
    return pd.DataFrame({
        "participant_id": kept["participant_id"].astype(pre_schema.ID_DTYPE).to_numpy(),
        "session_id": kept["session_id"].astype(pre_schema.ID_DTYPE).to_numpy(),
        "label_value": value.astype("float64"),
    })


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    """The outcome root, its split drawn with three parts and given task sets by ``riseup.run.split``."""
    from riseup.run import split

    root = _fixtures.write_outcome_root(tmp_path_factory.mktemp("single") / "root")
    assert split.main(stranger._split_args(root)) == 0
    assert split.main(["--data-root", str(root), "--name", stranger.SPLIT,
                       "--add-subsets", "fit=2,select=1,evaluate=0"]) == 0
    labels.write_label_file(root, VALUE_LABELLING, _value_rows(root), mode="session",
                            entry={"description": "an invented per-visit score"})
    return root


def _write(directory: pathlib.Path, name: str, spec: dict) -> pathlib.Path:
    path = directory / f"{name}.json"
    path.write_text(json.dumps(spec), encoding="utf-8", newline="\n")
    return path


def _run(root: pathlib.Path, path: pathlib.Path) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Dry run (writes nothing), the run, and the new record with its results and paired tables, read back by the
    store's reader (``analysis.io.results.read_experiment``: cast and gated with the record's target kind)."""
    from riseup.analysis.io import results as results_io
    from riseup.run import experiment as runner

    analysis = root / "analysis"
    before = set(analysis.glob("*")) if analysis.exists() else set()
    assert runner.main(["--data-root", str(root), "--experiment", str(path), "--dry-run"]) == 0
    assert (set(analysis.glob("*")) if analysis.exists() else set()) == before
    assert runner.main(["--data-root", str(root), "--experiment", str(path)]) == 0
    (record_dir,) = set(analysis.glob("*")) - before
    record = json.loads((record_dir / "record.json").read_text(encoding="utf-8"))
    back = results_io.read_experiment(root, record_dir.name)
    assert back.record == record
    return record, back.results, back.paired


# --- three classes under single_split -----------------------------------------------------------


def test_the_three_class_task_runs_end_to_end_under_single_split(root, tmp_path):
    task, metrics, selection = stranger.TASKS["multiclass"]
    spec = {"task": task, "protocol": "single_split", "weighting": "per_person",
            "level_aggregation": {"units": "mean_probability", "blocks": "mean"},
            "rungs": stranger._rungs(), "selection": {"metric": selection, "level": "participant"},
            "metrics": {"report": list(metrics), "threshold_policy": None},
            "bootstrap": {"n": 20, "seed": 0}, "seed": 0}
    record, results, paired = _run(root, _write(tmp_path, "multiclass__single", spec))
    assert record["units"]["task_kind"] == "multiclass" and "target_kind" not in record["units"]
    # The classes tables keep their columns (only the value form differs).
    assert list(results.columns) == schema.EXPERIMENT_RESULT_COLUMNS
    assert list(paired.columns) == schema.PAIRED_COLUMNS
    headline = results[(results["stratum"] == "all") & (results["fold"] == "all")]
    assert set(headline["task_set"]) == {"task_select", "task_evaluate"}
    for subset in ("task_select", "task_evaluate"):
        mine = headline[headline["task_set"] == subset]
        for rung in ("dummy@seed0", "demographics"):
            assert set(metrics) <= set(mine.loc[mine["rung"] == rung, "metric"]), (subset, rung)
    assert record["overall_choice"]["chosen"] in {"dummy", "demographics"}


# --- a value task ------------------------------------------------------------------------------


def _value_spec(protocol: str, *, inner: str | None = None, level: str = "session") -> dict:
    rungs = {
        "dummy_mean": {"model": "dummy_mean", "sources": []},
        "dummy_median": {"model": "dummy_median", "sources": []},
        "demographics": {"model": "hgb_regressor", "params": {"max_iter": 20, "early_stopping": False},
                         "sources": [DEMOGRAPHICS]},
        "demographics_permuted": {"model": "hgb_regressor", "params": {"max_iter": 20, "early_stopping": False},
                                  "sources": [DEMOGRAPHICS], "permute_targets": "persons", "seeds": [0, 1, 2]},
    }
    spec = {"task": {**VALUE_TASK, "level": level}, "protocol": protocol, "weighting": "per_person",
            "level_aggregation": {"units": "mean_value", "blocks": "mean"}, "rungs": rungs,
            "selection": {"metric": "mae", "level": "participant"},
            "metrics": {"report": list(VALUE_METRICS), "threshold_policy": None},
            "bootstrap": {"n": 20, "seed": 0}, "seed": 0}
    if inner is not None:
        spec["inner"] = inner
    return spec


def test_a_value_tasks_control_is_a_learner_of_its_own_scheme(root, tmp_path):
    """A value task's control gives each person a donor's values, which changed its draw, so
    its learner carries ``permute_scheme`` and a round fitted under an older draw is never reused; the real rungs
    keep theirs."""
    plan = ex.plan_experiment(root, ex.load_experiment(_write(tmp_path, "scheme.json",
                                                              _value_spec("nested_cv", inner="holdout"))))
    schemes = {name: spec.permute_scheme for (name, _), spec in plan.run_specs.items()}
    assert {s for n, s in schemes.items() if "permuted" in n} == {ex.PERSON_DONORS}
    assert {s for n, s in schemes.items() if "permuted" not in n} == {None}
    control = next(spec for (name, _), spec in plan.run_specs.items() if "permuted" in name)
    assert control.payload()["permute_scheme"] == "person_donors"


@pytest.mark.parametrize("protocol, inner", [("single_split", None), ("nested_cv", "holdout")])
def test_a_value_task_runs_end_to_end(root, tmp_path, protocol, inner):
    record, results, paired = _run(root, _write(tmp_path, f"value__{protocol}", _value_spec(protocol, inner=inner)))
    units = record["units"]
    assert units["task_kind"] == "regression" and units["target_kind"] == "value" and units["classes"] == []
    assert units["task_spec"]["target_kind"] == "value" and units["task_spec"]["target_rule"] == "value_of_unit"
    headline = results[(results["stratum"] == "all") & (results["fold"] == "all") & (results["analysis"] == "unmatched")]
    # The learner and the floors carry every metric that is defined for them; the floors' calibration slope is
    # undefined (a constant prediction): counted, never a value.
    learner = set(headline.loc[headline["rung"] == "demographics", "metric"])
    assert set(VALUE_METRICS) - {"calibration_slope"} <= learner
    floor = set(headline.loc[headline["rung"] == "dummy_mean", "metric"])
    assert "calibration_slope" not in floor and "calibration_slope:n_folds_undefined" in floor
    # dummy_mean's skill against itself is exactly 0.
    skill = headline[(headline["rung"] == "dummy_mean") & (headline["metric"] == "skill")]
    assert (skill["value"] == 0.0).all()
    # A number has no class: every row, the count rows included, counts the people alone.
    assert list(results.columns) == schema.experiment_result_columns("value")
    assert list(paired.columns) == schema.paired_columns("value")
    assert not {"n_positive", "n_negative"} & (set(results.columns) | set(paired.columns))
    values = headline[headline["metric"] == "mae"]
    assert (values["n_participants"] > 0).all()
    undefined = headline[headline["metric"] == "calibration_slope:n_folds_undefined"]
    assert len(undefined) and (undefined["n_participants"] > 0).all()
    # Paired differences against dummy_mean, the controls left out.
    against = paired[(paired["rung_a"] == "dummy_mean") & (paired["metric"] == "mae") & (paired["fold"] == "all")]
    assert "demographics" in set(against["rung_b"])
    assert not paired["rung_a"].str.contains("permuted").any() and not paired["rung_b"].str.contains("permuted").any()
    # The control is read on concordance; the balance report says why it does not apply.
    readings = record["control_readings"]
    assert readings and {r["metric"] for r in readings} == {"concordance"}
    assert record["balance"] == {"none": "no balance report: it compares a positive class with the rest, and a "
                                         "value task has no class"}
    # The overall choice chooses on MAE, lower is better; the floors compete, the control never does.
    choice = record["overall_choice"]
    assert choice["target"]["name"] == "mae" and choice["target"]["greater_is_better"] is False
    assert "demographics_permuted" not in choice["among"]
    # The floors compete: their calibration slope (tracked) is undefined, their MAE (the target) is not.
    for floor in ("dummy_mean", "dummy_median"):
        assert all(r["status"] == "ok" and r["score"] is not None for r in choice["rungs"][floor]["rounds"]), floor
    if protocol == "single_split":
        assert set(results["task_set"].dropna()) == {"task_select", "task_evaluate"}
    # Each rung keeps its deployable model, its decision rule with no threshold.
    kept = record["kept"]
    assert {"dummy_mean", "dummy_median", "demographics"} <= set(kept)
    assert kept["demographics"]["decision_rule"]["threshold"] is None
    # A rescore rewrites the value record from its fit runs, in the value form, to the same tables.
    from riseup.analysis.io import results as results_io
    from riseup.run import experiment as runner

    path = tmp_path / f"value__{protocol}.json"
    assert runner.main(["--data-root", str(root), "--experiment", str(path), "--rescore"]) == 0
    again = results_io.read_experiment(root, record["analysis_id"])
    pd.testing.assert_frame_equal(again.results, results)
    pd.testing.assert_frame_equal(again.paired, paired)


def test_a_value_task_refuses_what_it_cannot_ask(root, tmp_path, capsys):
    """A spec refused is exit 2, a task the root cannot support exit 1 (``riseup.run.experiment``)."""
    from riseup.run import experiment as runner

    # skill needs exactly one dummy_mean rung.
    spec = _value_spec("single_split")
    del spec["rungs"]["dummy_mean"]
    assert runner.main(["--data-root", str(root), "--experiment",
                        str(_write(tmp_path, "no_reference", spec)), "--dry-run"]) == 2
    assert "dummy_mean" in capsys.readouterr().err
    # skill is reported, never chosen on.
    spec = _value_spec("single_split")
    spec["selection"]["metric"] = "skill"
    assert runner.main(["--data-root", str(root), "--experiment",
                        str(_write(tmp_path, "skill_target", spec)), "--dry-run"]) == 2
    assert "not one a model is chosen on" in capsys.readouterr().err
    # A classifier is not a regression rung (ModelSpec.task_kinds), a table or an array one.
    spec = _value_spec("single_split")
    spec["rungs"]["demographics"]["model"] = "hgb"
    assert runner.main(["--data-root", str(root), "--experiment",
                        str(_write(tmp_path, "classifier", spec)), "--dry-run"]) == 2
    assert "declared for" in capsys.readouterr().err
    spec = _value_spec("single_split")
    spec["rungs"]["network"] = {"model": "mlp", "params": {"max_epochs": 1}, "channels": ["hr_avg"]}
    assert runner.main(["--data-root", str(root), "--experiment",
                        str(_write(tmp_path, "array_classifier", spec)), "--dry-run"]) == 2
    assert "declared for" in capsys.readouterr().err
    # The generic regressor rung builds a regressor only.
    spec = _value_spec("single_split")
    spec["rungs"]["demographics"] = {"model": "sklearn_regressor", "params": {"estimator": "sklearn.svm.SVC"},
                                     "sources": [DEMOGRAPHICS]}
    assert runner.main(["--data-root", str(root), "--experiment",
                        str(_write(tmp_path, "generic_classifier", spec)), "--dry-run"]) == 2
    assert "not a regressor" in capsys.readouterr().err
    # A value task at participant level is refused.
    spec = _value_spec("single_split", level="participant")
    assert runner.main(["--data-root", str(root), "--experiment",
                        str(_write(tmp_path, "participant", spec)), "--dry-run"]) == 2
    assert "'participant'" in capsys.readouterr().err
    # A value task reads a value file: the state file is refused naming both words.
    spec = _value_spec("single_split")
    spec["task"]["labelling"] = _fixtures.OUTCOME_LABELLING
    assert runner.main(["--data-root", str(root), "--experiment",
                        str(_write(tmp_path, "state_file", spec)), "--dry-run"]) == 1
    err = capsys.readouterr().err
    assert "state file" in err and "value" in err


# --- a kept regression model applied -----------------------------------------------------------


def test_a_kept_regression_model_applied_to_a_root_without_the_value_file_is_unvalidated(root, tmp_path_factory,
                                                                                          tmp_path, capsys):
    from riseup.run import apply as apply_runner

    record, _, _ = _run(root, _write(tmp_path, "value__kept", {**_value_spec("single_split"),
                                                                "bootstrap": {"n": 5, "seed": 1}}))
    analysis_id = next(p.name for p in (root / "analysis").iterdir()
                       if json.loads((p / "record.json").read_text(encoding="utf-8"))["spec"]["bootstrap"] == {"n": 5, "seed": 1})
    kept = json.loads((root / "runs" / record["kept"]["demographics"]["round"] / "kept.json").read_text(encoding="utf-8"))
    assert kept["task"]["target_kind"] == "value" and kept["task"]["kind"] == "regression"
    assert kept["decision_rule"]["threshold"] is None and "validated" not in kept
    # On the root it was kept on, which holds the value file: scored rows carry the value, and it is validated.
    capsys.readouterr()
    assert apply_runner.main(["--data-root", str(root), "--kept", f"{analysis_id}/demographics"]) == 0
    out = capsys.readouterr().out
    assert "validated        : false" not in out
    applied = sorted((root / "runs").glob("apply-*"))[-1]
    assert "validated" not in json.loads((applied / "manifest.json").read_text(encoding="utf-8"))  # written only as false
    scored = pd.read_parquet(applied / "scored_rows.parquet")
    assert "target_value" in scored.columns and "target" not in scored.columns
    # On a root without it: predictions only, validated false, said on the console and in the manifest.
    other = _fixtures.write_outcome_root(tmp_path_factory.mktemp("other") / "root")
    assert apply_runner.main(["--data-root", str(other), "--kept-root", str(root), "--kept",
                              f"{analysis_id}/demographics"]) == 0
    out = capsys.readouterr().out
    assert "validated        : false" in out
    (applied,) = (other / "runs").glob("apply-*")
    manifest = json.loads((applied / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["validated"] is False and manifest["labelled"] is False
    assert not (applied / "scored_rows.parquet").exists()
    predictions = pd.read_parquet(applied / "predictions.parquet")
    assert set(predictions["output"]) == {"prediction"} and predictions["value"].notna().all()


def _applied_back(root: pathlib.Path, reference: str, capsys) -> tuple[str, object]:
    """Apply a kept model back to its own cohort through ``riseup.run.apply``; return what the command printed and
    the application as ``riseup.experiments.read_application`` reads it."""
    from riseup import experiments
    from riseup.models import apply as apply_mod
    from riseup.run import apply as apply_runner

    capsys.readouterr()
    assert apply_runner.main(["--data-root", str(root), "--kept", reference, "--overwrite"]) == 0
    out = capsys.readouterr().out
    return out, experiments.read_application(root, apply_mod.plan(root, reference).run_id, bootstrap_n=5)


def test_a_kept_value_model_applied_back_is_scored_and_the_reference_reads_skill_against_itself(root, tmp_path,
                                                                                               capsys):
    """A kept regression model applied to its own cohort is scored on its experiment's evaluation people, by the
    command and the reader alike. ``dummy_mean``, the model ``skill`` is read against, reads it against itself (0),
    as its experiment's reference rung does; another model reports no ``skill``, its reference absent from an
    application."""
    spec = {**_value_spec("single_split"), "bootstrap": {"n": 5, "seed": 2}}
    spec["rungs"] = {k: v for k, v in spec["rungs"].items() if k in ("dummy_mean", "demographics")}
    record, _, _ = _run(root, _write(tmp_path, "value__applied", spec))
    out, floor = _applied_back(root, f"{record['analysis_id']}/dummy_mean", capsys)
    assert "people its experiment held out for evaluation" in out and "could not be computed" not in out, out[-3000:]
    assert floor.about["scoring"] == "held_out" and floor.about["task_kind"] == "regression"
    scores = floor.scores.set_index("metric")
    assert scores.loc["skill", "value"] == 0.0 and {"mae", "rmse"} <= set(scores.index)
    assert "  skill          : 0.000" in out, out[-3000:]
    out, learner = _applied_back(root, f"{record['analysis_id']}/demographics", capsys)
    assert "could not be computed" not in out, out[-3000:]
    assert "skill" not in set(learner.scores["metric"]) and "mae" in set(learner.scores["metric"])


def test_a_kept_three_class_model_applied_back_is_scored_on_its_evaluation_people(root, tmp_path, capsys):
    """A multiclass model's application is scored at each unit's most probable class and by its scores, with no
    cut-off, over its experiment's evaluation people."""
    task, metrics, selection = stranger.TASKS["multiclass"]
    spec = {"task": task, "protocol": "single_split", "weighting": "per_person",
            "level_aggregation": {"units": "mean_probability", "blocks": "mean"},
            "rungs": stranger._rungs(), "selection": {"metric": selection, "level": "participant"},
            "metrics": {"report": list(metrics), "threshold_policy": None},
            "bootstrap": {"n": 5, "seed": 2}, "seed": 0}
    record, _, _ = _run(root, _write(tmp_path, "multiclass__applied", spec))
    out, applied = _applied_back(root, f"{record['analysis_id']}/demographics", capsys)
    assert "people its experiment held out for evaluation" in out and "could not be computed" not in out, out[-3000:]
    assert applied.about["task_kind"] == "multiclass" and applied.about["cutoff"] is None
    assert {"auroc_ovr_macro", "log_loss"} <= set(applied.scores["metric"])
    assert applied.scores["value"].notna().all()


def test_a_ridge_probe_reads_embeddings_on_a_value_task(root, tmp_path):
    """The embedder's regression rung: ``ridge`` on an ``embeddings:<run>`` source, on fixtures only."""
    from riseup.models.io import runs
    from riseup.models.tasks import spec as task_spec
    from riseup.models.tasks import support

    task = support.build_task(root, task_spec.load(VALUE_TASK))
    run_id = "predict-00000000feedbeef"
    directory = runs.run_dir(root, run_id)
    (directory / runs.EMBEDDINGS_DIRNAME).mkdir(parents=True, exist_ok=True)
    table = task.units[["participant_id", "window_start", "window_end"]].drop_duplicates().reset_index(drop=True)
    table["participant_id"] = table["participant_id"].astype("string")
    rng = np.random.default_rng(0)
    for k in range(4):
        table[f"emb_{k}"] = rng.normal(size=len(table)).astype("float32")
    table.to_parquet(directory / runs.EMBEDDINGS_DIRNAME / "part-00000.parquet", index=False)
    runs.write_manifest(directory, {"status": "complete", "output_kind": "embedding", "d": 4, "n_parts": 1,
                                    "run_id": run_id, "spec": {"data": {"epoch_length_s": 60, "window_len": 1}}})
    spec = _value_spec("single_split")
    spec["rungs"] = {"dummy_mean": {"model": "dummy_mean", "sources": []},
                     "probe": {"model": "ridge", "params": {"alpha": 1.0}, "sources": [f"embeddings:{run_id}"]}}
    spec["bootstrap"] = {"n": 5, "seed": 2}
    record, results, _ = _run(root, _write(tmp_path, "value__probe", spec))
    headline = results[(results["rung"] == "probe") & (results["fold"] == "all") & (results["stratum"] == "all")]
    assert {"mae", "rmse", "r2", "skill"} <= set(headline["metric"])
    assert "probe" in record["kept"]


def test_a_ridge_readout_reads_an_embedding_set_on_a_value_task(root, tmp_path, monkeypatch):
    """The readout of a number: ``ridge`` searched over
    ``compose.READOUT_FIXED``'s grid, on a set declared in the spec and computed by its run, on this minute root's
    one-day windows (1,440 slots per channel: the weight-free embedder is let read them)."""
    from riseup.experiments import compose
    from riseup.models.foundation import cache
    from tests.models.foundation import _fake

    _fake.register(monkeypatch)
    monkeypatch.setattr(_fake.FakeEmbedder, "MAX_SERIES_LENGTH", None)
    spec = _value_spec("single_split")
    spec["rungs"] = {"dummy_mean": {"model": "dummy_mean", "sources": []},
                     "readout": compose.readout_body("value", "fake")}
    spec["embedding_sets"] = {"fake": {"embedder": _fake.KEY, "params": {"pooling": "summary"},
                                       "channels": ["hr_avg"], "transforms": {"hr_avg": "raw"}}}
    spec["bootstrap"] = {"n": 5, "seed": 2}
    path = _write(tmp_path, "value__readout", spec)
    loaded = ex.load_experiment(path)
    assert loaded.rungs[1].search["method"] == "grid" and loaded.rungs[1].model == "ridge"
    planned = ex.embedding_plans(root, loaded)["fake"][None]
    assert planned.spec.data["epochs_per_day"] == 1440 and planned.spec.data["window_len"] == 1
    manifest = cache.compute(planned, batch_size=32, progress=False)
    assert manifest["status"] == "complete"
    record, results, _ = _run(root, path)
    headline = results[(results["rung"] == "readout") & (results["fold"] == "all") & (results["stratum"] == "all")]
    assert {"mae", "rmse", "r2", "skill"} <= set(headline["metric"])
    assert record["inputs"]["readout"][0]["embedding_run"] == manifest["run_id"]
    plan = ex.plan_experiment(root, loaded)
    assert int(plan.jobs.loc[plan.jobs["rung"] == "readout", "n_trials"].max()) == 6  # the six values of alpha


def test_on_a_minute_day_chronos_fits_mantis_resamples_and_moment_is_refused_at_load(root):
    """One-day windows at 60 s are 1,440 slots per channel: Chronos-2 reads up to 8,192, Mantis resamples any length
    to 512 (its run records so), MOMENT reads 512 and is refused before anything is saved, in the one wording."""
    from riseup.experiments import compose

    def spec_with(key: str) -> dict:
        spec = _value_spec("single_split")
        spec["rungs"] = {"readout": compose.readout_body("value", key)}
        spec["embedding_sets"] = {key: compose.embedding_set(key, channels=["hr_avg"])}
        return spec

    with pytest.raises(ex.ExperimentError, match=r"moment_small reads at most 512 slots per channel; a window of "
                                                 r"1 days x 1440 slots is 1440"):
        ex.load_experiment(spec_with("moment_small"))
    chronos = ex.embedding_plans(root, ex.load_experiment(spec_with("chronos2")))["chronos2"][None]
    mantis = ex.embedding_plans(root, ex.load_experiment(spec_with("mantis_v2")))["mantis_v2"][None]
    assert chronos.spec.data["epochs_per_day"] == 1440 and "resampled_to" not in chronos.spec.data
    assert mantis.spec.data["resampled_to"] == 512 and mantis.spec.data["resample"]


# --- the regressors end to end ------------------------------------------------------------------------------------

#: The ladder: the floor, an array regressor and the three table regressors, small and fast.
LADDER = {
    "dummy_mean": {"model": "dummy_mean", "sources": []},
    "network": {"model": "mlp_regressor", "params": {"max_epochs": 1}, "channels": ["hr_avg", "temp_avg"]},
    "xgboost": {"model": "xgboost_regressor", "params": {"n_estimators": 20, "max_depth": 3, "n_jobs": 1,
                                                         "early_stopping_rounds": 5}, "sources": [DEMOGRAPHICS]},
    "forest": {"model": "random_forest_regressor", "params": {"n_estimators": 20, "n_jobs": 1},
               "sources": [DEMOGRAPHICS]},
    "generic": {"model": "sklearn_regressor", "params": {
        "estimator": "sklearn.neural_network.MLPRegressor",
        "estimator_params": {"hidden_layer_sizes": [8], "max_iter": 300}, "scale": True}, "sources": [DEMOGRAPHICS]},
}

#: Each kept learner's format: a network's safetensors, XGBoost's own JSON, skops for the scikit-learn ones.
LADDER_FORMATS = {"network": "safetensors", "xgboost": "xgboost_json", "forest": "skops", "generic": "skops"}

#: Run in a fresh process: on macOS XGBoost crashes beside a torch that has run threaded work
#: (``models/openmp.guard_second_runtime``), and this session loads torch first (``tests/conftest.py``).
_LADDER_RUN = r"""
import json, pathlib, sys
from riseup.run import apply, experiment

root, other, spec = (pathlib.Path(a) for a in sys.argv[1:4])
analysis = root / "analysis"
before = set(analysis.glob("*")) if analysis.exists() else set()
for extra in (["--dry-run"], []):
    assert experiment.main(["--data-root", str(root), "--experiment", str(spec), "--device", "cpu", *extra]) == 0
(record_dir,) = set(analysis.glob("*")) - before
applied = {}
for rung in sys.argv[4:]:
    seen = set((other / "runs").glob("apply-*")) if (other / "runs").exists() else set()
    code = apply.main(["--data-root", str(other), "--kept-root", str(root), "--kept", f"{record_dir.name}/{rung}",
                       "--device", "cpu"])
    assert code == 0, (rung, code)
    (directory,) = set((other / "runs").glob("apply-*")) - seen
    applied[rung] = str(directory)
print(json.dumps({"analysis_id": record_dir.name, "applied": applied}))
"""


@pytest.mark.parametrize("protocol, inner", [("single_split", None), ("nested_cv", "holdout")])
def test_the_regressors_run_end_to_end_and_their_kept_models_apply_unvalidated(root, tmp_path_factory, tmp_path,
                                                                             protocol, inner):
    pytest.importorskip("torch")
    pytest.importorskip("xgboost")
    import subprocess
    import sys

    spec = {**_value_spec(protocol, inner=inner), "rungs": LADDER, "bootstrap": {"n": 5, "seed": 3}}
    path = _write(tmp_path, f"value__ladder__{protocol}", spec)
    other = _fixtures.write_outcome_root(tmp_path_factory.mktemp("ladder_other") / "root")
    repo = pathlib.Path(__file__).resolve().parents[3]
    result = subprocess.run([sys.executable, "-c", _LADDER_RUN, str(root), str(other), str(path), *LADDER_FORMATS],
                            capture_output=True, text=True, timeout=900, cwd=repo, encoding="utf-8")
    assert result.returncode == 0, (result.stdout[-2000:], result.stderr[-3000:])
    ran = json.loads(result.stdout.strip().splitlines()[-1])
    from riseup.analysis.io import results as results_io

    back = results_io.read_experiment(root, ran["analysis_id"])
    assert back.record["units"]["task_kind"] == "regression"
    headline = back.results[(back.results["stratum"] == "all") & (back.results["fold"] == "all")
                            & (back.results["analysis"] == "unmatched")]
    if protocol == "single_split":
        headline = headline[headline["task_set"] == "task_evaluate"]
    # MAE, RMSE and R² for every rung, the floor included; each a number on the target's scale.
    for rung in LADDER:
        mine = headline[headline["rung"] == rung].set_index("metric")["value"]
        assert {"mae", "rmse", "r2"} <= set(mine.index), (rung, sorted(mine.index))
        assert 0 < mine["mae"] <= mine["rmse"] and np.isfinite(mine["r2"]), rung
    # Every learner a regression rung on its declared kind; the overall choice made on MAE among them.
    marks = back.results.drop_duplicates("rung").set_index("rung")
    assert {marks.loc[r, "role"] for r in LADDER_FORMATS} == {"learner"}
    assert marks.loc["dummy_mean", "role"] == "reference"
    assert back.record["overall_choice"]["target"]["name"] == "mae"
    # Each rung's kept model, in its format, applied to a root without the value file: predictions only.
    from riseup.models.io import runs

    key = ["participant_id", "window_start", "window_end"]
    for rung, fmt in LADDER_FORMATS.items():
        kept = back.record["kept"][rung]
        assert kept["format"] == fmt, rung
        directory = pathlib.Path(ran["applied"][rung])
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["validated"] is False and manifest["labelled"] is False, rung
        assert manifest["output_kind"] == "regression" and manifest["outputs"] == [schema.REGRESSION_OUTPUT], rung
        assert not (directory / "scored_rows.parquet").exists(), rung
        predictions = pd.read_parquet(directory / "predictions.parquet")
        assert set(predictions["output"]) == {schema.REGRESSION_OUTPUT} and np.isfinite(predictions["value"]).all()
        if rung != "network":
            # A table regressor's number on the target's scale (the invented scores run from about 4 to 20). A
            # one-epoch network promises no scale: a wide one overshoots in its first optimiser steps.
            assert 0 < predictions["value"].mean() < 40, (rung, predictions["value"].mean())
        if protocol == "single_split":
            # The second root is written from the same seed, so its units are the first's: on the units the kept
            # model (the refit) scored, applying it gives the same numbers, in the target's units, every format.
            fitted = runs.read_predictions(root, kept["round"])
            joined = fitted[key + ["value"]].merge(predictions[key + ["value"]], on=key,
                                                   suffixes=("_fitted", "_applied"))
            assert len(joined) == len(fitted) > 0, rung
            np.testing.assert_allclose(joined["value_applied"], joined["value_fitted"], rtol=1e-5, atol=1e-5,
                                       err_msg=rung)
