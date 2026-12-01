"""``riseup.experiments.results``: what the Results tab needs said about a record that only ``models`` or
``analysis`` can say.

- **Every** metric the experiment reports is listed, never one picked for the reader: the
  selection metric first, then the spec's order; a metric that needs a threshold only where the
  spec states its threshold policy (the Models tab asks it), and a count
  row (people not scored) is no metric.
- Each is read on everyone or on the representative people as ``analysis.evaluate`` writes it,
  and which way is better is the metric registry's.
- A calibration curve is drawn only where every scored row is a probability
  (``models.schema.metrics_apply_to``).
- A clustering's agreement is shown pooled when read on one side, and part by part under
  ``nested_cv`` with the pooled reading marked (``models.schema.FOLD_ALL``).
- An applied model's scores (``readers.application_frames``' ``metrics``) are one row per metric,
  the reading over every fold, its count rows left out, each with which way is better.
- A **readout** of frozen foundation models is recognised from what the record says a rung read (every input an
  embedding set), never from its name; named by its models' cards, its learner from the spec, and the people it gave
  no score read from the results' own count rows, by the set they were scored on.
"""

from __future__ import annotations

import pandas as pd
import pytest

from riseup.analysis import evaluate
from riseup.experiments import results as er
from riseup.models import schema as model_schema


def _row(metric: str, *, rung: str = "hgb", subset: str = "task_evaluate", stratum: str = evaluate.STRATUM_ALL,
         value: float = 0.7) -> dict:
    return {"analysis_id": "ex-0123456789abcdef", "rung": rung, "role": "learner", "choice": "chosen",
            "fold": model_schema.FOLD_ALL, "task_set": subset, "stratum": stratum, "analysis": "unmatched",
            "metric": metric, "value": value, "ci_low": value - 0.1, "ci_high": value + 0.1, "n_participants": 24,
            "n_positive": 8, "n_negative": 16}


def _record(report, selection="auroc", task_kind="binary") -> dict:
    return {"spec": {"selection": {"metric": selection} if selection else None, "metrics": {"report": report}},
            "units": {"task_kind": task_kind}}


def test_every_reported_metric_is_listed_the_selection_metric_first_and_no_count_row():
    results = pd.DataFrame([_row("brier"), _row("auroc"), _row("auprc", stratum="representative"),
                            _row("n_unscored")])
    record = _record(["brier", "auprc", "auroc"])
    assert er.reported_metrics(record, results) == ["auroc", "brier", "auprc"]
    # A metric the spec asked for that the results do not hold is not invented.
    assert er.reported_metrics(_record(["brier", "log_loss"]), results) == ["auroc", "brier"]
    # An experiment that chose nothing (descriptive): the spec's order.
    assert er.reported_metrics(_record(["brier", "auroc"], selection=None), results) == ["brier", "auroc"]


def test_a_metric_that_needs_a_threshold_is_reported_only_where_the_spec_states_its_policy():
    """The Models tab asks where the cut-off comes from: with a policy the metrics computed at
    it are reported; without one they are left out. A multiclass decision at the most probable class needs no
    threshold and is shown, as a composed experiment reports it."""
    results = pd.DataFrame([_row("auroc"), _row("recall"), _row("balanced_accuracy"), _row("brier")])
    report = ["auroc", "recall", "balanced_accuracy", "brier"]
    assert er.reported_metrics(_record(report), results) == ["auroc", "brier"]
    with_policy = _record(report)
    with_policy["spec"]["metrics"]["threshold_policy"] = {"policy": "train_prevalence"}
    assert er.reported_metrics(with_policy, results) == ["auroc", "recall", "balanced_accuracy", "brier"]
    multiclass = _record(["auroc_ovr_macro", "accuracy", "balanced_accuracy", "f1_macro"], selection="auroc_ovr_macro",
                         task_kind="multiclass")
    held = pd.DataFrame([_row("auroc_ovr_macro"), _row("accuracy"), _row("balanced_accuracy"), _row("f1_macro")])
    assert er.reported_metrics(multiclass, held) == ["auroc_ovr_macro", "accuracy", "balanced_accuracy", "f1_macro"]


def test_each_reported_metric_says_on_whom_it_was_read_and_which_way_is_better():
    results = pd.DataFrame([_row("auroc"), _row("brier"), _row("auprc", stratum="representative")])
    found = {r.metric: r for r in er.reported(_record(["auroc", "brier", "auprc"]), results)}
    assert (found["auroc"].on_everyone, found["auroc"].greater_is_better, found["auroc"].is_selection) == (
        True, True, True)
    assert (found["brier"].greater_is_better, found["brier"].is_selection) == (False, False)
    assert found["auprc"].on_everyone is False  # read on the representative people only
    assert found["auroc"].rows["value"].tolist() == [0.7]


def test_a_metric_undefined_for_a_model_is_listed_with_its_folds_never_left_out_unsaid():
    """A score undefined for a rung in some fold (macro precision where some group has nobody placed in it) writes a
    count row and no value (``analysis.experiment.undefined_metric``): it is still listed, each such rung with its
    folds, so a reported score never drops off the page unsaid."""
    from riseup.analysis import experiment as analysis_experiment

    undefined = analysis_experiment.undefined_metric("precision_macro")
    results = pd.DataFrame([
        _row("auroc_ovr_macro"), _row("balanced_accuracy"),
        {**_row(undefined, rung="dummy_prior", value=5.0), "task_set": None},
        {**_row(undefined, rung="hgb", value=2.0), "task_set": None},
        {**_row(undefined, rung="hgb", stratum="representative", value=2.0), "task_set": None},
        _row("f1_macro"), {**_row(analysis_experiment.undefined_metric("f1_macro"), value=0.0), "task_set": None}])
    record = _record(["auroc_ovr_macro", "balanced_accuracy", "precision_macro", "f1_macro"],
                     selection="auroc_ovr_macro", task_kind="multiclass")
    assert er.reported_metrics(record, results) == ["auroc_ovr_macro", "balanced_accuracy", "precision_macro",
                                                    "f1_macro"]
    found = {r.metric: r for r in er.reported(record, results)}
    assert found["precision_macro"].undefined == {"dummy_prior": 5, "hgb": 2}  # on everyone, once each
    assert found["precision_macro"].rows.empty and found["precision_macro"].on_everyone is None
    assert found["f1_macro"].undefined == {} and found["balanced_accuracy"].undefined == {}  # a zero count says nothing
    per_subset = pd.DataFrame([_row("auroc"), _row(analysis_experiment.undefined_metric("precision"), rung="floor",
                                                   subset="task_select", value=1.0)])
    policy = _record(["auroc", "precision"])
    policy["spec"]["metrics"]["threshold_policy"] = {"policy": "fixed", "value": 0.5}
    assert {r.metric: r.undefined for r in er.reported(policy, per_subset)}["precision"] == {
        "floor on task_select": 1}


def test_a_reading_with_no_better_direction_and_an_unknown_metric_claim_none():
    results = pd.DataFrame([_row("mae"), _row("mean_error"), _row("no_such_metric")])
    found = {r.metric: r for r in er.reported(_record(["mae", "mean_error", "no_such_metric"], selection="mae",
                                                       task_kind="regression"), results)}
    assert found["mae"].greater_is_better is False
    assert found["mean_error"].greater_is_better is None and found["no_such_metric"].greater_is_better is None


def test_a_calibration_curve_is_drawn_only_on_probabilities():
    assert er.calibration_applies(pd.DataFrame({"output_kind": ["probability", "probability"]}))
    assert not er.calibration_applies(pd.DataFrame({"output_kind": ["score"]}))
    assert not er.calibration_applies(pd.DataFrame({"output_kind": ["probability", "score"]}))
    assert er.calibration_applies(pd.DataFrame({"output_kind": pd.Series([], dtype="string")}))


def test_the_agreement_rows_are_pooled_on_one_side_and_part_by_part_under_nested_cv():
    scores = pd.DataFrame({"rung": "km", "fold": ["0", "1", model_schema.FOLD_ALL], "metric": "ami",
                           "value": [0.1, 0.2, 0.15], "ci_low": 0.0, "ci_high": 0.5, "n_participants": 12})
    one_side = er.agreement_rows(scores, per_part=False)
    assert one_side["fold"].tolist() == [model_schema.FOLD_ALL] and one_side["pooled"].tolist() == [True]
    parts = er.agreement_rows(scores, per_part=True)
    assert parts["pooled"].tolist() == [False, False, True] and len(parts) == 3


def test_an_applications_scores_are_one_row_per_metric_over_every_fold_and_no_count_row():
    rows = []
    for fold in ("0", model_schema.FOLD_ALL):
        rows += [{**_row("auroc", value=0.9 if fold == "0" else 0.8), "fold": fold},
                 {**_row("brier"), "fold": fold}, {**_row("n_unscored", value=0.0), "fold": fold}]
    scores = er.application_scores(pd.DataFrame(rows))
    assert list(scores.columns) == er.APPLICATION_SCORE_COLUMNS
    assert scores["metric"].tolist() == ["auroc", "brier"] and scores["value"].tolist() == [0.8, 0.7]
    assert scores["greater_is_better"].tolist() == [True, False] and scores["on_everyone"].all()
    assert er.application_scores(None).empty and er.application_scores(pd.DataFrame(rows).iloc[0:0]).empty


# --- readouts of frozen foundation models ----------------------------------------------------------------------


def _set_entry(name: str, embedder: str) -> dict:
    """A rung's recorded input reading an embedding set (``models.experiment._store_provenance``)."""
    return {"source": f"embeddings:{name}", "embedding_run": "predict-0123456789abcdef",
            "set": {"embedder": embedder, "params": {"pooling": "summary"}, "channels": ["steps"],
                    "transforms": {"steps": "raw"}}}


def _readout_record() -> dict:
    features = {"source": "features:E3600_L7_S7_steps[descriptive]", "config": {}}
    return {
        "spec": {"rungs": {"chronos2": {"model": "hgb"}, "probe": {"model": "logreg"}, "ridge_probe": {"model": "ridge"},
                           "pinned": {"model": "logreg"}, "mixed": {"model": "logreg"},
                           "probe_permuted": {"model": "logreg", "permute_targets": "persons"}}},
        "inputs": {
            "chronos2": [features],  # named like a foundation model, reading features: not a readout
            "probe": [_set_entry("fake", "fake_embedder")],
            "ridge_probe@seed1": [_set_entry("fake", "fake_embedder"), _set_entry("other", "not_in_the_catalogue")],
            "pinned": [{"source": "embeddings:predict-0123456789abcdef"}],  # a run pinned by its id: no set, no card
            "mixed": [_set_entry("fake", "fake_embedder"), features],  # not a readout of the set alone
            "probe_permuted": [_set_entry("fake", "fake_embedder")],
        },
    }


@pytest.fixture
def _fake_registered(monkeypatch):
    from tests.models.foundation import _fake

    _fake.register(monkeypatch)


def test_a_readout_is_recognised_from_what_its_record_says_it_read_never_from_its_name(_fake_registered):
    found = er.readouts(_readout_record())
    assert sorted(found) == ["probe", "probe_permuted", "ridge_probe@seed1"]
    assert found["probe"] == {"sets": ["fake"], "embedders": ["fake_embedder"], "model_names": ["Fake"],
                              "learner": "logreg", "control": False, "unscored": {}}
    assert found["probe_permuted"]["control"] is True  # its spec rung's permute_targets
    # A seed replicate's learner is its spec rung's; a model gone from the catalogue keeps its key as its name.
    assert found["ridge_probe@seed1"]["learner"] == "ridge"
    assert found["ridge_probe@seed1"]["model_names"] == ["Fake", "not_in_the_catalogue"]
    assert er.readouts({}) == {} and er.readouts({"inputs": {"probe": {"kind": "array"}}}) == {}


def test_the_people_a_readout_gave_no_score_are_the_results_own_counts_by_the_set_they_were_scored_on(
        _fake_registered):
    def count(rung, value, *, subset="task_evaluate", fold=model_schema.FOLD_ALL, stratum=evaluate.STRATUM_ALL,
              reading="unmatched"):
        return {**_row("n_unscored", rung=rung, subset=subset, stratum=stratum, value=value), "fold": fold,
                "analysis": reading}

    results = pd.DataFrame([
        count("probe", 2.0), count("probe", 1.0, subset="task_select"),
        count("probe", 9.0, fold="0"), count("probe", 9.0, stratum="female"), count("probe", 9.0, reading="matched"),
        count("chronos2", 5.0), _row("auroc", rung="probe"), count("ridge_probe@seed1", 3.0, subset=None),
        {**_row("auroc", rung="ridge_probe@seeds")},
    ])
    results.loc[results["rung"] == "ridge_probe@seed1", "role"] = "control"  # a control known by its results' role
    found = er.readouts(_readout_record(), results)
    assert found["probe"]["unscored"] == {"task_evaluate": 2, "task_select": 1}  # over every fold, on everyone
    assert found["ridge_probe@seed1"]["control"] is True and found["probe"]["control"] is False
    assert found["ridge_probe@seed1"]["unscored"] == {None: 3}  # nested_cv: the held-out parts, no subset
    assert "chronos2" not in found
    # The summary of a seeded readout's replicates is named as they are; it carries no count of its own.
    assert found["ridge_probe@seeds"]["model_names"] == ["Fake", "not_in_the_catalogue"]
    assert found["ridge_probe@seeds"]["unscored"] == {}
