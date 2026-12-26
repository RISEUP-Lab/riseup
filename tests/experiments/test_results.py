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
- The **corrected interval** beside a mean over rounds is ``analysis.bootstrap.corrected_t_interval`` of each
  pooled key's per-round values, computed on read from the results, paired and importance tables (a null
  ``task_set`` matching itself); NaN with one round (``single_split``), with no rounds or one not finite, and on a
  count row; and it is read at the level of the record's own people interval (``record_level``). An
  explanation's own pooled score gets the same interval from the rounds' scores its ``metrics.json`` holds.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from riseup.analysis import bootstrap, evaluate, importance
from riseup.analysis import experiment as analysis_experiment
from riseup.experiments import results as er
from riseup.models import schema as model_schema
from riseup.models.explain import tables
from tests.analysis._rows import SCORING, people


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


def test_an_applications_scores_have_the_same_columns_and_types_when_nobody_is_scored():
    """A caller reads an empty table as it reads a full one: every column keeps its type, whatever the rows (a metric
    with no better direction included, which leaves its direction missing rather than turning the column to
    objects)."""
    rows = [{**_row(name), "fold": model_schema.FOLD_ALL} for name in ("auroc", "brier")]
    full = er.application_scores(pd.DataFrame(rows).astype(model_schema.EXPERIMENT_RESULT_DTYPES))
    assert len(full) == 2
    counts_only = pd.DataFrame([{**_row("n_unscored", value=0.0), "fold": model_schema.FOLD_ALL}])
    for nobody in (None, pd.DataFrame(rows).iloc[0:0], counts_only):
        empty = er.application_scores(nobody)
        assert empty.empty and list(empty.columns) == er.APPLICATION_SCORE_COLUMNS
        pd.testing.assert_series_equal(empty.dtypes, full.dtypes)
    no_direction = er.application_scores(pd.DataFrame([{**_row("mean_error"), "fold": model_schema.FOLD_ALL}]))
    assert no_direction["greater_is_better"].isna().all()
    pd.testing.assert_series_equal(no_direction.dtypes, full.dtypes)
    assert full.dtypes.astype(str).to_dict() == er.APPLICATION_SCORE_DTYPES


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


# The corrected interval beside a mean over rounds.

_RESULT_KEY = ["rung", "task_set", "stratum", "analysis", "metric"]
_PAIRED_KEY = ["rung_a", "rung_b", "task_set", "stratum", "analysis", "metric"]


def _scored(folds: int, *, task_set: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A results and a paired table as an experiment writes them: over ``folds`` outer parts (``task_set`` null),
    or one round of a scored subset (``single_split``)."""
    rng = np.random.default_rng(11)
    rows = pd.concat([
        people(6, folds, score=lambda case, r: r.uniform(0.2, 0.9) if case else r.uniform(0.0, 0.7), rng=rng,
               representative=True),
        people(6, folds, score=lambda case, r: r.random(), rung="other", rng=rng, representative=True)],
        ignore_index=True)
    return analysis_experiment.evaluate(
        rows, task_kind=model_schema.BINARY, positive_class="case", metrics=["auroc", "brier"], threshold_policy=None,
        matched=False, report_groups=None, bootstrap_n=40, seed=0, progress=False, task_set=task_set, **SCORING)


def _expected(frame: pd.DataFrame, key: dict, round_column: str, alpha: float) -> tuple[float, float]:
    mine = np.ones(len(frame), dtype=bool)
    for column, value in key.items():
        mine &= frame[column].isna().to_numpy() if pd.isna(value) else (frame[column] == value).to_numpy(dtype=bool)
    rounds = frame.loc[mine & (frame[round_column] != model_schema.FOLD_ALL).to_numpy(dtype=bool), "value"]
    return bootstrap.corrected_t_interval(rounds.to_numpy(dtype="float64"), alpha)


@pytest.mark.parametrize("which", ["results", "paired"])
def test_each_pooled_key_under_nested_cv_gets_the_corrected_interval_of_its_folds(which):
    results, paired = _scored(5)
    frame, by = (results, _RESULT_KEY) if which == "results" else (paired, _PAIRED_KEY)
    assert frame["task_set"].isna().all()  # over outer folds: the key's null must still match itself
    found = er.corrected_intervals(frame, by=by, round_column="fold", pooled=model_schema.FOLD_ALL, alpha=0.05)
    pooled = frame.loc[frame["fold"] == model_schema.FOLD_ALL, by].reset_index(drop=True)
    assert list(found.columns) == [*by, er.CORRECTED_LOW, er.CORRECTED_HIGH]
    pd.testing.assert_frame_equal(found[by], pooled)
    scored = 0
    for key, low, high in zip(found[by].to_dict("records"), found[er.CORRECTED_LOW], found[er.CORRECTED_HIGH]):
        if analysis_experiment.is_count_row(str(key["metric"])):
            assert np.isnan(low) and np.isnan(high)  # a count's pooled value is a total, not a mean over rounds
            continue
        expected = _expected(frame, key, "fold", 0.05)
        assert np.isfinite(low) and (low, high) == expected
        # Centred on the stored pooled value.
        stored = frame.loc[(frame["fold"] == model_schema.FOLD_ALL).to_numpy(dtype=bool)
                           & np.logical_and.reduce([(frame[c] == key[c]).fillna(False).to_numpy(dtype=bool)
                                                    for c in by if c != "task_set"])].iloc[0]
        assert (low + high) / 2 == pytest.approx(stored["value"], abs=1e-12)
        scored += 1
    assert scored == sum(not analysis_experiment.is_count_row(m) for m in found["metric"].astype(str)) >= 3


def test_a_pooled_row_with_no_rounds_or_a_round_not_finite_has_no_corrected_interval():
    results, _ = _scored(5)
    extra = results.loc[results["metric"] == "auroc"].iloc[[-1]].assign(
        metric=analysis_experiment.N_FOLDS_ONE_CLASS, value=2.0, stratum="control_a")
    broken = results.loc[(results["metric"] == "brier") & (results["rung"] == "model")].assign(metric="log_loss")
    broken.loc[broken["fold"] == "2", "value"] = np.nan
    frame = pd.concat([results, extra, broken], ignore_index=True)
    found = er.corrected_intervals(frame, by=_RESULT_KEY, round_column="fold", pooled=model_schema.FOLD_ALL,
                                   alpha=0.05).set_index(["metric", "stratum", "rung"])
    for where in [(analysis_experiment.N_FOLDS_ONE_CLASS, "control_a", "other"), ("log_loss", "representative", "model")]:
        assert found.loc[where, [er.CORRECTED_LOW, er.CORRECTED_HIGH]].isna().all()


def test_a_trivial_baseline_scoring_alike_in_every_part_has_no_corrected_interval():
    """A constant score's AUROC is 0.5 in every outer part: the parts agree exactly, so its pooled row gets empty
    bounds (``analysis.bootstrap.corrected_t_interval``), not the interval 0.5 to 0.5; the model beside it keeps its
    own."""
    rng = np.random.default_rng(3)
    rows = pd.concat([
        people(6, 5, score=lambda case, r: r.uniform(0.2, 0.9) if case else r.uniform(0.0, 0.7), rng=rng,
               representative=True),
        people(6, 5, score=lambda case, r: 0.5, rung="prior", rng=rng, representative=True)], ignore_index=True)
    results, _ = analysis_experiment.evaluate(
        rows, task_kind=model_schema.BINARY, positive_class="case", metrics=["auroc"], threshold_policy=None,
        matched=False, report_groups=None, bootstrap_n=40, seed=0, progress=False, **SCORING)
    folds = results.loc[(results["rung"] == "prior") & (results["metric"] == "auroc")
                        & (results["stratum"] == evaluate.STRATUM_ALL) & (results["analysis"] == "unmatched")
                        & (results["fold"] != model_schema.FOLD_ALL)]
    assert len(folds) == 5 and (folds["value"] == 0.5).all()
    found = er.corrected_intervals(results, by=_RESULT_KEY, round_column="fold", pooled=model_schema.FOLD_ALL,
                                   alpha=0.05)
    auroc = found.loc[(found["metric"] == "auroc").to_numpy(dtype=bool)
                      & (found["stratum"] == evaluate.STRATUM_ALL).to_numpy(dtype=bool)
                      & (found["analysis"] == "unmatched").to_numpy(dtype=bool)].set_index("rung")
    assert auroc.loc["prior", [er.CORRECTED_LOW, er.CORRECTED_HIGH]].isna().all()
    assert np.isfinite(auroc.loc["model", [er.CORRECTED_LOW, er.CORRECTED_HIGH]].to_numpy(dtype="float64")).all()


def test_a_single_split_record_has_no_corrected_interval():
    results, paired = _scored(1, task_set="task_evaluate")
    for frame, by in [(results, _RESULT_KEY), (paired, _PAIRED_KEY)]:
        found = er.corrected_intervals(frame, by=by, round_column="fold", pooled=model_schema.FOLD_ALL, alpha=0.05)
        assert len(found) == int((frame["fold"] == model_schema.FOLD_ALL).sum()) > 0
        assert found[[er.CORRECTED_LOW, er.CORRECTED_HIGH]].isna().all().all()


def test_an_explanations_pooled_score_gets_the_corrected_interval_of_its_rounds_scores():
    rounds = {"0": {"value": 0.70}, "1": {"value": 0.72}, "2": {"value": 0.74}}
    metrics = {"metric": "auroc", "value": 0.72, "ci_low": 0.65, "ci_high": 0.79, "rounds": rounds}
    low, high = er.score_corrected_interval(metrics, alpha=0.05)
    assert (low, high) == bootstrap.corrected_t_interval([0.70, 0.72, 0.74], 0.05)
    assert (low, high) == pytest.approx((0.6414, 0.7986), abs=1e-4)  # 0.72 ± t(0.975, 2) · sqrt((1/3 + 1/2) · 4e-4)
    for undefined in (None, {"value": 0.72}, {**metrics, "rounds": {"0": {"value": 0.7}}},
                      {**metrics, "rounds": {**rounds, "1": {"value": None}}}):
        assert np.isnan(er.score_corrected_interval(undefined, alpha=0.05)).all()  # no score, one round, a null


def test_a_by_that_names_two_pooled_rows_alike_is_refused():
    results, _ = _scored(5)
    with pytest.raises(ValueError, match="more than once"):
        er.corrected_intervals(results, by=["rung", "metric"], round_column="fold", pooled=model_schema.FOLD_ALL,
                               alpha=0.05)
    with pytest.raises(ValueError, match="no column"):
        er.corrected_intervals(results, by=["rung", "nothing"], round_column="fold", pooled=model_schema.FOLD_ALL,
                               alpha=0.05)


def _importance() -> pd.DataFrame:
    """A pooled explanation's importance over three rounds: permutation (with its people interval) and SHAP."""
    rng = np.random.default_rng(5)
    rows = []
    for method, statistic, scale, low in [("permutation", "loss_of_score", "auroc", 0.0),
                                          ("shap", "mean_abs", "log_odds", np.nan)]:
        for name in ["steps", "sleep"]:
            values = rng.normal(0.05, 0.02, 3)
            for part, value in enumerate(values):
                rows.append({"method": method, "kind": "input", "input": name, "output": tables.ALL_OUTPUTS
                             if method == "permutation" else "case", "statistic": statistic,
                             "round": tables.round_label(part), "scale": scale, "value": value,
                             "ci_low": value - 0.01 if np.isfinite(low) else np.nan,
                             "ci_high": value + 0.01 if np.isfinite(low) else np.nan, "n_people": 10,
                             "n_units": 30})
            rows.append({**rows[-1], "round": tables.ROUND_ALL, "value": float(values.mean()), "n_people": 30,
                         "n_units": 90})
    frame = pd.DataFrame(rows, columns=tables.IMPORTANCE_COLUMNS).astype(tables.IMPORTANCE_DTYPES)
    tables.assert_importance(frame)
    return frame


def test_an_importance_table_gets_the_corrected_interval_of_its_rounds_the_same_way():
    frame = _importance()
    by = [c for c in tables.IMPORTANCE_KEY if c != "round"]
    found = er.corrected_intervals(frame, by=by, round_column="round", pooled=tables.ROUND_ALL, alpha=0.1)
    assert len(found) == 4
    for key, low, high in zip(found[by].to_dict("records"), found[er.CORRECTED_LOW], found[er.CORRECTED_HIGH]):
        assert np.isfinite(low) and (low, high) == _expected(frame.rename(columns={"round": "fold"}), key, "fold", 0.1)


def test_the_corrected_interval_is_read_at_the_level_of_the_records_own_people_interval():
    # An experiment's spec keeps n and seed only: its people interval is at evaluate's default level.
    experiment = {"spec": {"protocol": "nested_cv", "bootstrap": {"n": 1000, "seed": 0}}}
    assert er.record_level(experiment) == analysis_experiment.ALPHA
    # A cluster comparison keeps its level beside its draws.
    assert er.record_level({"bootstrap": {"n": 200, "seed": 1, "alpha": 0.1}}) == 0.1


def test_an_explanations_manifest_keeps_no_level_and_is_read_at_the_importance_scorers():
    manifest = {"run_id": "xp-0123456789abcdef", "verb": "explain", "status": "complete",
                "scoring": {"metric": "auroc", "level": "person", "aggregation": "mean_probability", "n_draws": 200,
                            "seed": 0, "source": "experiment", "greater_is_better": True},
                "methods": ["permutation"], "contract": 2}
    assert "bootstrap" not in manifest
    assert er.record_level(manifest) == importance.ALPHA
