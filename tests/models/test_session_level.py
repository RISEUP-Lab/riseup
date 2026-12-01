"""The scoring key through the experiment runner, on a synthetic episodic root.

- an experiment at ``level: "session"`` runs end to end: planned, fitted, scored and recorded;
- a fit never receives the targets of the rows it predicts: rewriting them leaves
  every prediction bitwise identical, for a table rung and an array rung at both input levels;
- no participant sits on both sides of a population fit, in any round of any protocol, at either level,
  and the bootstrap's clusters are participants;
- the balance report is built for the unmatched reading, and a multiclass task says why it has none.

The root is invented (``tests/models/_episodic.py``): no real participant, id or date.
"""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from riseup.experiments import pipeline
from riseup.models import experiment as ex
from riseup.models import fit, schema
from riseup.models.io import runs
from riseup.models.tasks import support
from riseup.models.tasks import units as task_units
from riseup.models.tasks import spec as task_spec
from riseup.run import experiment as runner
from tests.models import _episodic, _units

pytest.importorskip("sklearn")

DEMOGRAPHICS = "demographics[age=age,sex=sex]"
HGB = {"max_iter": 20, "early_stopping": False}


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    return _episodic.write_episodic_root(tmp_path_factory.mktemp("episodic") / "root")


@pytest.fixture(scope="module")
def occasion_root(tmp_path_factory):
    """The episodic root with each visit held as two sessions and grouped into an occasion."""
    return _episodic.write_episodic_root(tmp_path_factory.mktemp("occasions") / "root", occasions=True)


def _table_rungs():
    return {"dummy": {"model": "dummy_random", "seeds": [0], "sources": []},
            "demographics": {"model": "hgb", "params": HGB, "sources": [DEMOGRAPHICS]},
            "calendar": {"model": "hgb", "params": HGB, "sources": ["calendar"]}}


# --- end to end at session level ------------------------------------------------------------------


def test_a_session_level_experiment_runs_end_to_end(root, tmp_path, monkeypatch, capsys):
    seen = {}
    real = pipeline.score_and_record

    def keep(plan, outcome, **kw):
        seen["plan"], seen["outcome"] = plan, outcome
        seen["scored"] = real(plan, outcome, **kw)
        return seen["scored"]

    monkeypatch.setattr(pipeline, "score_and_record", keep)
    path = _episodic.experiment_spec(tmp_path, rungs=_table_rungs(),
                                     threshold_policy={"policy": "train_prevalence"},
                                     metrics=("auroc", "auprc", "brier", "recall"))
    assert runner.main(["--data-root", str(root), "--experiment", str(path), "--dry-run"]) == 0
    assert runner.main(["--data-root", str(root), "--experiment", str(path)]) == 0
    outcome = seen["outcome"]
    rows = outcome.rows
    # One reduced row per (rung, fold, person, session): the scoring key total, no unit dates.
    schema.assert_scored_rows(rows, level="session")
    assert rows["session_id"].notna().all() and rows["window_start"].isna().all()
    units = seen["plan"].task_units.units
    sessions = units[["participant_id", "session_id"]].drop_duplicates()
    for rung in rows["rung"].unique():
        assert len(rows[rows["rung"] == rung]) == len(sessions)
    # The thresholds are each round's share of positive sessions among the fitted folds.
    assert outcome.thresholds["threshold"].between(0, 1).all()
    record_dir = root / "analysis" / seen["scored"]["analysis_id"]
    results = pd.read_parquet(record_dir / "results.parquet")
    record = json.loads((record_dir / "record.json").read_text(encoding="utf-8"))
    schema.assert_experiment_results(results)
    # People who changed state are counted on both sides; nothing is subtracted.
    headline = results[(results["metric"] == "auroc") & (results["stratum"] == "all") & (results["fold"] == "all")]
    assert (headline["n_positive"] + headline["n_negative"] > headline["n_participants"]).all()
    # representative "all": AUPRC and Brier sit in the all stratum of the unmatched reading, and nowhere else.
    for metric in ("auprc", "brier"):
        assert set(results.loc[results["metric"] == metric, "stratum"]) == {"all"}
    assert "representative" not in set(results["stratum"])
    # The balance report describes the unmatched reading.
    assert record["balance"]["inputs"] and (record_dir / "balance.parquet").exists()


def test_the_same_question_at_participant_level_is_refused_naming_the_remedies(root, tmp_path, capsys):
    task = {**_episodic.TASK, "level": "participant"}
    path = _episodic.experiment_spec(tmp_path, rungs=_table_rungs(), task=task)
    assert runner.main(["--data-root", str(root), "--experiment", str(path), "--dry-run"]) == 1
    err = capsys.readouterr().err
    assert "two classes" in err and "['unwell', 'well']" in err and '"level": "session"' in err


def test_a_multiclass_task_records_why_it_has_no_balance_report(root, tmp_path, monkeypatch):
    seen = {}
    real = pipeline.score_and_record

    def keep(plan, outcome, **kw):
        seen["outcome"] = outcome
        seen["scored"] = real(plan, outcome, **kw)
        return seen["scored"]

    monkeypatch.setattr(pipeline, "score_and_record", keep)
    path = _episodic.experiment_spec(tmp_path, rungs={"dummy": {"model": "dummy_random", "sources": []}},
                                     task=_episodic.MULTICLASS_TASK, metrics=("auroc_ovr_macro",), name="multi.json",
                                     selection={"metric": "auroc_ovr_macro", "level": "participant"})
    assert runner.main(["--data-root", str(root), "--experiment", str(path)]) == 0
    assert seen["outcome"].calendar is None and seen["scored"]["balance"] is None
    record = json.loads((root / "analysis" / seen["scored"]["analysis_id"] / "record.json").read_text(encoding="utf-8"))
    assert record["balance"] == {"none": pipeline.NO_BALANCE_REPORT}


def test_a_prevalence_dependent_metric_without_a_representative_sample_is_refused_before_fitting(root, tmp_path,
                                                                                                capsys):
    task = {k: v for k, v in _episodic.TASK.items() if k != "representative"}
    path = _episodic.experiment_spec(tmp_path, rungs=_table_rungs(), task=task, metrics=("auroc", "auprc"))
    before = set(runs.list_runs(root))
    assert runner.main(["--data-root", str(root), "--experiment", str(path)]) == 2
    assert "representative" in capsys.readouterr().err and set(runs.list_runs(root)) == before


# --- end to end at occasion level ------------------------------------------------------------------

#: TaskUnits.record()'s keys, frozen inside every experiment's identity: an occasion adds none.
RECORD_KEYS = {"task_spec", "task_spec_hash", "task_kind", "classes", "units_hash", "labelling_id",
               "label_source_version", "assignment_hash", "fold_assignment_hash", "matching_hash", "n_folds",
               "label_spans_off_record", "counts"}


def _keep_outcome(monkeypatch) -> dict:
    seen = {}
    real = pipeline.score_and_record

    def keep(plan, outcome, **kw):
        seen["plan"], seen["outcome"] = plan, outcome
        seen["scored"] = real(plan, outcome, **kw)
        return seen["scored"]

    monkeypatch.setattr(pipeline, "score_and_record", keep)
    return seen


def test_an_occasion_level_experiment_scores_each_visit_once(occasion_root, tmp_path, monkeypatch):
    """Each visit is held as two sessions; at level occasion it is one scored row per rung."""
    seen = _keep_outcome(monkeypatch)
    path = _episodic.experiment_spec(tmp_path, rungs=_table_rungs(),
                                     task=_episodic.OCCASION_TASK, threshold_policy={"policy": "train_prevalence"},
                                     metrics=("auroc", "auprc", "brier", "recall"))
    assert runner.main(["--data-root", str(occasion_root), "--experiment", str(path), "--dry-run"]) == 0
    assert runner.main(["--data-root", str(occasion_root), "--experiment", str(path)]) == 0
    plan, outcome = seen["plan"], seen["outcome"]
    rows = outcome.rows
    # One reduced row per (rung, fold, person, occasion): the occasion total, the session and dates gone.
    schema.assert_scored_rows(rows, level="occasion")
    assert rows["occasion_id"].notna().all() and rows["session_id"].isna().all() and rows["window_start"].isna().all()
    keyed = task_units.with_occasions(plan.task_units.units, plan.task_units.occasions)
    visits = keyed[["participant_id", "occasion_id"]].drop_duplicates()
    sessions = keyed[["participant_id", "session_id"]].drop_duplicates()
    assert len(sessions) == 2 * len(visits)
    for rung in rows["rung"].unique():
        assert len(rows[rows["rung"] == rung]) == len(visits)
    record_dir = occasion_root / "analysis" / seen["scored"]["analysis_id"]
    results = pd.read_parquet(record_dir / "results.parquet")
    record = json.loads((record_dir / "record.json").read_text(encoding="utf-8"))
    schema.assert_experiment_results(results)
    headline = results[(results["metric"] == "auroc") & (results["stratum"] == "all") & (results["fold"] == "all")]
    assert (headline["n_positive"] + headline["n_negative"] > headline["n_participants"]).all()
    # The record: the frozen keys, the occasions counted at their level, the units those of the session level.
    assert set(record["units"]) == RECORD_KEYS
    assert all("n_occasions" in c and "n_sessions" not in c for c in record["units"]["counts"])
    at_session = support.build_task(occasion_root, task_spec.load({**_episodic.OCCASION_TASK, "level": "session"}))
    assert record["units"]["units_hash"] == at_session.units_hash
    assert record["balance"]["inputs"] and (record_dir / "balance.parquet").exists()


def test_at_session_level_the_scored_rows_keep_the_occasion(occasion_root, tmp_path, monkeypatch):
    """Whenever the label file carries occasion_id the scored rows do, at session level too."""
    seen = _keep_outcome(monkeypatch)
    task = {**_episodic.OCCASION_TASK, "level": "session"}
    path = _episodic.experiment_spec(tmp_path, task=task, metrics=("auroc",),
                                     rungs={"dummy": {"model": "dummy_random", "seeds": [0], "sources": []}})
    assert runner.main(["--data-root", str(occasion_root), "--experiment", str(path)]) == 0
    rows = seen["outcome"].rows
    schema.assert_scored_rows(rows, level="session")
    assert rows["session_id"].notna().all() and rows["occasion_id"].notna().all()
    # Two sessions per visit, each scored: twice the rows of the occasion level.
    assert rows.groupby(["participant_id", "occasion_id"])["session_id"].nunique().eq(2).all()


def test_the_unit_rows_carry_the_occasion_and_an_array_rung_chooses_by_it(occasion_root, tmp_path):
    """Unit-level scored rows carry occasion_id; an array rung choosing on its tuning fold groups by it."""
    pytest.importorskip("torch")
    rungs = {"mlp": {"model": "mlp", "params": ARRAY, "channels": ["steps", "hr_avg"]}}
    spec = ex.load_experiment(_episodic.experiment_spec(tmp_path, rungs=rungs,
                                                        task=_episodic.OCCASION_TASK, metrics=("auroc",)))
    plan = ex.plan_experiment(occasion_root, spec)
    plan = dataclasses.replace(plan, jobs=plan.jobs.loc[plan.jobs["evaluate_part"] == 0].reset_index(drop=True))
    seen = []
    # The lent scorer, for several metrics: selection_scorer(names) -> (fn, directions).
    real = pipeline._selection_scorer(spec.task.kind, spec.task.level, level=spec.selection["level"],
                                      positive_class=spec.task.positive_class)

    def scorer(names):
        score, directions = real(names)

        def spy(rows, **kw):
            seen.append(rows)
            return score(rows, **kw)
        return spy, directions

    outcome = ex.run_experiment(plan, device="cpu", progress=False, overwrite=True, selection_scorer=scorer)
    schema.assert_scored_rows(outcome.rows, level="occasion")
    assert outcome.rows["occasion_id"].notna().all() and outcome.rows["window_start"].notna().all()
    assert seen and all(r["occasion_id"].notna().all() for r in seen)


# --- a fit never receives the targets of the rows it predicts --------------------------------------


def _flip(units: pd.DataFrame, fold: int) -> pd.DataFrame:
    """The units with every target (and state) of ``fold`` rewritten to the other class."""
    out = units.copy()
    mine = (out["outer_fold"] == fold).to_numpy(dtype=bool)
    swap = {"unwell": "well", "well": "unwell"}
    out.loc[mine, "target"] = out.loc[mine, "target"].map(swap).astype("string")
    out.loc[mine, "label_state"] = out.loc[mine, "target"]
    return out.astype(task_units.UNITS_DTYPES)


ARRAY = {"max_epochs": 1, "batch_size": 16}


@pytest.mark.parametrize("rungs", [
    pytest.param({"calendar": {"model": "hgb", "params": HGB, "sources": ["calendar", DEMOGRAPHICS]}}, id="table"),
    pytest.param({"mlp": {"model": "mlp", "params": ARRAY, "channels": ["steps", "hr_avg"]}}, id="array-unit"),
    pytest.param({"seq": {"model": "seq_lstm", "params": ARRAY, "channels": ["steps", "hr_avg"]}},
                 id="array-sequence"),
])
def test_rewriting_the_predicted_rows_targets_changes_no_prediction(root, tmp_path, rungs):
    if any("channels" in r for r in rungs.values()):
        pytest.importorskip("torch")
    spec = ex.load_experiment(_episodic.experiment_spec(tmp_path, rungs=rungs))
    plan = ex.plan_experiment(root, spec)
    plan = dataclasses.replace(plan, jobs=plan.jobs.loc[plan.jobs["evaluate_part"] == 0].reset_index(drop=True))
    kw = dict(device="cpu", progress=False, overwrite=True,
              selection_scorer=pipeline._selection_scorer(spec.task.kind, spec.task.level,
                                                          level=spec.selection["level"],
                                                          positive_class=spec.task.positive_class))
    first = ex.run_experiment(plan, **kw)
    # The scoring rounds (the refits): their ids hash the people, not the targets, so a rerun addresses them.
    before = {r: runs.read_predictions(root, r) for r in first.jobs["run_id"]}
    flipped = dataclasses.replace(plan, task_units=dataclasses.replace(
        plan.task_units, units=_flip(plan.task_units.units, 0)))
    ex.run_experiment(flipped, **kw)
    for run_id, table in before.items():
        pd.testing.assert_frame_equal(runs.read_predictions(root, run_id), table, check_exact=True)
    # The control: rewriting a fitted fold's targets does move the predictions, so the test can fail.
    fitted = dataclasses.replace(plan, task_units=dataclasses.replace(
        plan.task_units, units=_flip(plan.task_units.units, int(plan.jobs["fit_parts"].iloc[0][0]))))
    ex.run_experiment(fitted, **kw)
    assert any(not runs.read_predictions(root, r)["value"].equals(t["value"]) for r, t in before.items())


def test_a_fit_is_refused_the_targets_of_the_units_it_predicts(tmp_path):
    units = _units.units_table()
    inputs = _units.inputs_for(units)
    fold = units["outer_fold"]
    from tests.models.test_fit import RECORD

    spec = fit.plan_fit(model="hgb", params={"max_iter": 5}, task_record=RECORD, weighting="per_person",
                        level="unit", inputs=[], selection=None, seed=0, split_id="s" * 16, cohort="c",
                        labelling_id=None, canonical_build_id=None)
    kw = dict(spec=spec, outer=0, parts={"fit": [2, 3, 4], "select": [1], "evaluate": [0]}, inputs=inputs,
              units_fit=units.loc[(fold.isin([2, 3, 4])).to_numpy(dtype=bool)],
              units_tune=units.loc[(fold == 1).to_numpy(dtype=bool)], refit=True,
              class_names=("case", "control"), positive_class="case")
    for held in (["target"], ["label_state"], ["label_state", "target"]):
        predicted = units.loc[(fold == 0).to_numpy(dtype=bool), task_units.OBSERVATION_COLUMNS + held]
        with pytest.raises(ValueError, match="target column"):
            fit.fit(tmp_path, units_predict=predicted, **kw)
    assert not any(tmp_path.iterdir())  # refused before a run directory exists


# --- the participant is the grouping key -----------------------------------------------------------


@pytest.mark.parametrize("inner", ex.INNERS)
@pytest.mark.parametrize("level", schema.LEVELS)
def test_no_participant_sits_on_both_sides_of_a_population_fit(root, occasion_root, inner, level):
    """The cross-validation grouping key is the participant at every level, so in every round of nested_cv
    under either inner the people fitted on, chosen on and scored are disjoint, inner rounds included
    (single_split reads subsets, each a set of whole parts: tests/models/test_protocols_on_a_root.py)."""
    if level == "occasion":
        units = support.build_task(occasion_root, task_spec.load(_episodic.OCCASION_TASK)).units
    elif level == "session":
        units = support.build_task(root, task_spec.load(_episodic.TASK)).units
    else:
        units = _units.units_table(n_people=40, n_folds=5)
    n_parts = int(units["outer_fold"].nunique())
    who = units.groupby("outer_fold", observed=True)[schema.CV_GROUP_KEY].agg(lambda s: set(s.astype(str)))
    assert all(a.isdisjoint(b) for i, a in who.items() for j, b in who.items() if i != j)
    for rnd in ex.rounds_for("nested_cv", n_parts, inner=inner):
        fitted = set().union(*(who[f] for f in rnd.fit_parts))
        if rnd.outer != ex.FINAL_ROUND:
            assert fitted.isdisjoint(who[rnd.evaluate_part])
        if rnd.select_part is not None:
            assert fitted.isdisjoint(who[rnd.select_part]) and who[rnd.select_part].isdisjoint(who[rnd.evaluate_part])
        for inner_fit, inner_select in rnd.inner or ():
            assert set().union(*(who[f] for f in inner_fit)).isdisjoint(who[inner_select])


# The episode level is novelty detection's, scored by its own evaluation (analysis.novelty.readings), whose
# resampling of people is tested there.
@pytest.mark.parametrize("level", [lv for lv in schema.LEVELS if lv != schema.EPISODE])
def test_the_bootstraps_clusters_are_participants_at_every_level(level, monkeypatch):
    """In resampling too: every cluster handed to the bootstrap is a participant id."""
    from riseup.analysis import bootstrap, experiment
    from tests.analysis.test_scoring_key import OCCASION, SESSION, _binary_rows, _occasion_rows, _session_rows

    seen = []
    real = bootstrap.stratified_cluster_weights

    def spy(clusters, strata, n, rng):
        seen.append(np.asarray(clusters))
        return real(clusters, strata, n, rng)

    monkeypatch.setattr(bootstrap, "stratified_cluster_weights", spy)
    if level in ("session", "occasion"):
        rows = _session_rows() if level == "session" else _occasion_rows()
        experiment.evaluate(rows, metrics=["auroc"], bootstrap_n=5, seed=0, progress=False, target_kind="classes",
                            **(SESSION if level == "session" else OCCASION))
    else:
        rows = _binary_rows()
        experiment.evaluate(rows, task_kind="binary", positive_class="case", metrics=["auroc"], threshold_policy=None,
                            matched=False, report_groups=None, bootstrap_n=5, seed=0, progress=False,
                            target_kind="classes", level="participant", representative=None)
    people = set(rows["participant_id"].astype(str))
    assert seen and all(set(c.tolist()) <= people for c in seen)
    if level != "participant":  # a person's two sessions (or occasions) are one cluster, never two
        assert any(len(c) > len(set(c.tolist())) for c in seen)
