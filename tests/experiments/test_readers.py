"""``riseup.experiments.readers``: a recorded experiment's scored rows, rebuilt from its rounds, and its kept models.

On the root of :mod:`tests.analysis._choice_root`, whose scores are known by construction:
the rebuilt rows must give back exactly the results the record holds
(the Results tab draws its curves from them).
"""

from __future__ import annotations

import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from riseup import experiments
from riseup.analysis.io import results as results_io
from riseup.experiments import readers
from riseup.preprocessing.outcomes import labels
from tests.analysis import _choice_root as cr

RUNGS = {"by_sex": cr.BY_SEX, "by_year": cr.BY_YEAR, "prior": cr.PRIOR, "control": cr.CONTROL}


def _run(directory, protocol, inner=None):
    root = cr.write_choice_root(directory / "root")
    path = cr.spec(directory, protocol, inner, rungs=RUNGS)
    return root, experiments.run(root, path, progress=False).scored["analysis_id"]


@pytest.fixture(scope="module")
def single(tmp_path_factory):
    return _run(tmp_path_factory.mktemp("readers-single"), "single_split")


@pytest.fixture(scope="module")
def nested(tmp_path_factory):
    return _run(tmp_path_factory.mktemp("readers-nested"), "nested_cv", "holdout")


def _auroc(rows: pd.DataFrame) -> float:
    return roc_auc_score(rows["target"].astype(str) == cr.POSITIVE, rows["value"].astype(float))


def test_the_rebuilt_rows_give_back_the_recorded_results_under_single_split(single):
    root, analysis_id = single
    rows = readers.scored_rows(root, analysis_id)
    recorded = results_io.read_experiment(root, analysis_id).results
    assert set(rows["rung"]) == {"by_sex", "by_year", "prior"}  # no permutation control
    assert set(rows["task_set"]) == {"task_evaluate"}
    for rung, mine in rows.groupby("rung"):
        assert mine["participant_id"].is_unique  # reduced to one row per person, as analysis scored them
        expected = recorded.loc[(recorded["rung"] == rung) & (recorded["metric"] == "auroc")
                                & (recorded["task_set"] == "task_evaluate") & (recorded["fold"] == "all")
                                & (recorded["stratum"] == "all") & (recorded["analysis"] == "unmatched"), "value"]
        assert _auroc(mine) == pytest.approx(float(expected.iloc[0]), abs=1e-12)


def test_the_rebuilt_rows_give_back_each_outer_rounds_result_under_nested_cv(nested):
    root, analysis_id = nested
    rows = readers.scored_rows(root, analysis_id)
    recorded = results_io.read_experiment(root, analysis_id).results
    assert rows["task_set"].isna().all()
    for (rung, fold), mine in rows.groupby(["rung", "fold"]):
        expected = recorded.loc[(recorded["rung"] == rung) & (recorded["metric"] == "auroc")
                                & (recorded["fold"] == str(fold)) & (recorded["stratum"] == "all")
                                & (recorded["analysis"] == "unmatched"), "value"]
        assert _auroc(mine) == pytest.approx(float(expected.iloc[0]), abs=1e-12)
    assert rows.groupby("rung")["participant_id"].nunique().eq(cr.N_PARTS * 12).all()  # every part held out once


def test_the_record_gives_back_the_spec_it_ran(single):
    root, analysis_id = single
    record = results_io.read_record(root, analysis_id)
    assert experiments.load(readers.spec_of_record(record)).raw == record["spec"]


def test_a_searched_rungs_record_gives_back_its_spec_and_its_rows(tmp_path):
    # The record holds a search normalised, which a search file may not take (`space`): it is written back.
    searched = {**cr.BY_YEAR, "search": {"method": "grid", "seed": 0, "parameters": {"C": {"values": [0.1, 1.0]}}}}
    root = cr.write_choice_root(tmp_path / "root")
    path = cr.spec(tmp_path, "single_split", rungs={"by_year": searched, "prior": cr.PRIOR})
    analysis_id = experiments.run(root, path, progress=False).scored["analysis_id"]
    record = results_io.read_record(root, analysis_id)
    assert "space" in record["spec"]["rungs"]["by_year"]["search"]
    assert experiments.load(readers.spec_of_record(record)).raw == record["spec"]
    rows = readers.scored_rows(root, analysis_id, rungs=["by_year"])
    assert len(rows) and set(rows["rung"]) == {"by_year"}


def test_each_rung_that_kept_a_model_has_its_record_of_purpose(single):
    root, analysis_id = single
    kept = readers.kept_records(root, analysis_id)
    assert set(kept) == {"by_sex", "by_year", "prior"}
    assert all(k["kept_id"].startswith("kept-") and k["provenance"]["protocol"] == "single_split"
               for k in kept.values())


def test_a_root_changed_since_is_refused_rather_than_drawn(tmp_path):
    root, analysis_id = _run(tmp_path, "single_split")
    read = labels.read_labelling(root, cr.LABELLING)
    rows = read.rows.iloc[1:].reset_index(drop=True)  # one person's label gone: other units
    labels.write_label_file(root, cr.LABELLING, rows, mode=read.mode, entry={
        k: v for k, v in (read.entry or {}).items() if k != "label_source_version"}, overwrite=True)
    with pytest.raises(readers.RecordMoved, match="other units"):
        readers.scored_rows(root, analysis_id)


def test_a_recorded_experiment_is_read_as_recorded_after_a_refusal_lists_its_estimator(tmp_path, monkeypatch):
    """A refusal listed after an experiment was recorded (``tabular.models.CHOICES_ON_FIT_DATA``) strands none of
    its rows: they are rebuilt as recorded (the Results tab's per-model views read them). Running it again, a
    rescore included, loads the spec outside that reading and is refused, with the reason."""
    from riseup.experiments import pipeline
    from riseup.models.tabular import models as table_models

    root = cr.write_choice_root(tmp_path / "root")
    generic = {"model": "sklearn", "params": {"estimator": "sklearn.linear_model.LogisticRegression"},
               "sources": ["calendar"]}
    path = cr.spec(tmp_path, "single_split", None, rungs={"generic": generic})
    analysis_id = experiments.run(root, path, progress=False).scored["analysis_id"]
    before = readers.scored_rows(root, analysis_id)
    monkeypatch.setitem(table_models.CHOICES_ON_FIT_DATA, "LogisticRegression",
                        ("a setting on the data it is fitted on", None, "name another estimator", None))
    pd.testing.assert_frame_equal(readers.scored_rows(root, analysis_id), before)
    with pytest.raises(pipeline.SpecRefused, match="only task_select chooses"):
        experiments.run(root, path, progress=False, rescore=True)


def test_a_novelty_record_has_no_vote_cut():
    """A novelty experiment's spec holds no unit aggregation: no cut-off is read for it."""
    import types

    assert readers._vote_cut(types.SimpleNamespace(unit_aggregation=None, metrics={"threshold_policy": None})) is None
