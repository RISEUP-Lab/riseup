"""experiment.evaluate on made-up scored rows whose right answers are known.

Every number asserted here is either true by construction (a perfect model
scores 1) or computed by hand in the test's comment.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from riseup.analysis import aggregate, bootstrap, experiment, thresholds
from riseup.models import schema
from tests.analysis._rows import SCORING, people, scored_rows, value_people

BINARY = dict(task_kind=schema.BINARY, positive_class="case", **SCORING)


def _evaluate(rows, metrics=("auroc",), *, policy=None, matched=False, groups=None, n=0, **kw):
    return experiment.evaluate(rows, metrics=list(metrics), threshold_policy=policy, matched=matched,
                               report_groups=groups, bootstrap_n=n, seed=0, progress=False,
                               **{**BINARY, **kw})


def _value(results, *, rung="model", fold="all", stratum="all", analysis="unmatched", metric="auroc"):
    hit = results[(results["rung"] == rung) & (results["fold"] == fold)
                  & (results["stratum"] == stratum) & (results["analysis"] == analysis)
                  & (results["metric"] == metric)]
    assert len(hit) == 1, hit
    return hit.iloc[0]


# --- the known answers ------------------------------------------------------------


def test_perfect_predictions_score_one_with_a_degenerate_interval():
    rows = people(10, 3, score=lambda case, rng: 0.9 if case else 0.1)
    results, _ = _evaluate(rows, n=100)
    row = _value(results)
    assert (row["value"], row["ci_low"], row["ci_high"]) == (1.0, 1.0, 1.0)
    assert (row["n_participants"], row["n_positive"], row["n_negative"]) == (60, 30, 30)


def test_reversed_predictions_score_zero():
    rows = people(10, 3, score=lambda case, rng: 0.1 if case else 0.9)
    assert _value(_evaluate(rows)[0])["value"] == 0.0


def test_random_predictions_score_about_one_half():
    rows = people(200, 5, score=lambda case, rng: rng.random())
    assert abs(_value(_evaluate(rows)[0])["value"] - 0.5) < 0.05


def test_a_hand_computed_case_is_the_mean_of_per_fold_person_aucs():
    # Fold 0: case a has units 0.9 and 0.7 -> 0.8; case b 0.4; controls 0.5, 0.1.
    #   Pairs: 0.8>0.5, 0.8>0.1, 0.4<0.5, 0.4>0.1 -> 3/4.
    # Fold 1: case c 0.3; controls 0.3 (a tie, one half) and 0.7 -> 0.5/2 = 1/4.
    # Summary: (0.75 + 0.25) / 2 = 0.5 -- not the pooled AUROC (7.5 of 12 pairs, 0.625).
    rows = scored_rows([
        {"fold": 0, "participant_id": "a", "target": "case", "value": 0.9},
        {"fold": 0, "participant_id": "a", "target": "case", "value": 0.7},
        {"fold": 0, "participant_id": "b", "target": "case", "value": 0.4},
        {"fold": 0, "participant_id": "k", "target": "control", "value": 0.5},
        {"fold": 0, "participant_id": "l", "target": "control", "value": 0.1},
        {"fold": 1, "participant_id": "c", "target": "case", "value": 0.3},
        {"fold": 1, "participant_id": "m", "target": "control", "value": 0.3},
        {"fold": 1, "participant_id": "n", "target": "control", "value": 0.7},
    ])
    results, _ = _evaluate(rows)
    assert _value(results, fold="0")["value"] == 0.75
    assert _value(results, fold="1")["value"] == 0.25
    assert _value(results)["value"] == 0.5
    assert _value(results)["n_participants"] == 7


def test_rows_already_aggregated_to_person_level_give_the_same_results():
    rows = people(8, 3, score=lambda case, rng: 0.7 * rng.random() + (0.3 if case else 0.0), units=4)
    once = aggregate.aggregate(rows, level="participant")
    pre = scored_rows([{"fold": int(r.fold), "participant_id": r.participant_id, "target": r.target,
                        "value": r.value} for r in once.itertuples()])
    a, _ = _evaluate(rows, n=50)
    b, _ = _evaluate(pre, n=50)
    pd.testing.assert_frame_equal(a, b)


def test_the_interval_covers_the_truth_on_a_simulated_null_most_of_the_time():
    """Random scores: the true AUROC is 1/2. A 95 % interval should hold it in about 95 % of studies."""
    covered = 0
    n_studies = 30
    for study in range(n_studies):
        rng = np.random.default_rng(100 + study)
        rows = people(20, 3, score=lambda case, r: r.random(), rng=rng)
        row = _value(experiment.evaluate(
            rows, metrics=["auroc"], threshold_policy=None, matched=False, report_groups=None,
            bootstrap_n=200, seed=study, progress=False, **BINARY)[0])
        covered += row["ci_low"] <= 0.5 <= row["ci_high"]
    assert covered >= 0.8 * n_studies


def test_a_person_with_no_scorable_row_is_counted_and_left_out():
    rows = people(5, 2, score=lambda case, rng: 0.9 if case else 0.1)
    rows.loc[rows["participant_id"] == "p0-case-0", "value"] = np.nan
    results, _ = _evaluate(rows)
    lost = _value(results, metric=experiment.N_UNSCORED)
    assert (lost["value"], lost["n_participants"], lost["n_positive"]) == (1.0, 1, 1)
    assert _value(results)["n_participants"] == 19


# --- thresholds -------------------------------------------------------------------------


def test_threshold_metrics_use_the_policy_and_fixed_needs_no_table():
    # Person scores in each fold: cases 0.7, 0.4; controls 0.6, 0.1. At 0.5: recall 1/2, specificity 1/2.
    records = []
    for fold in range(2):
        for pid, target, value in (("c1", "case", 0.7), ("c2", "case", 0.4),
                                   ("k1", "control", 0.6), ("k2", "control", 0.1)):
            records.append({"fold": fold, "participant_id": f"{pid}-{fold}", "target": target,
                            "value": value})
    results, _ = _evaluate(scored_rows(records), ("auroc", "recall", "specificity"),
                           policy={"policy": "fixed", "value": 0.5})
    assert _value(results, metric="recall")["value"] == 0.5
    assert _value(results, metric="specificity")["value"] == 0.5


def test_precision_undefined_in_a_fold_is_counted_never_averaged_as_zero():
    # "floor" scores everyone 0.3 in fold 0, under the threshold 0.5: nobody decided positive, so no precision
    # there. In fold 1 it scores cases 0.6 and controls 0.4 (precision 1). "model" decides both folds rightly.
    records = []
    for fold in range(2):
        for pid, target in (("c1", "case"), ("c2", "case"), ("k1", "control"), ("k2", "control")):
            case = target == "case"
            records.append({"rung": "model", "fold": fold, "participant_id": f"{pid}-{fold}", "target": target,
                            "value": 0.9 if case else 0.1})
            records.append({"rung": "floor", "fold": fold, "participant_id": f"{pid}-{fold}", "target": target,
                            "value": 0.3 if fold == 0 else (0.6 if case else 0.4)})
    results, paired = _evaluate(scored_rows(records), ("auroc", "precision"),
                                policy={"policy": "fixed", "value": 0.5}, representative="all")
    undefined = _value(results, rung="floor", metric=experiment.undefined_metric("precision"))
    assert (undefined["value"], undefined["n_participants"], undefined["n_positive"], undefined["n_negative"]) \
        == (1.0, 8, 4, 4)
    assert results[(results["rung"] == "floor") & (results["metric"] == "precision")].empty
    assert experiment.is_count_row(experiment.undefined_metric("precision"))
    assert _value(results, rung="model", metric="precision")["value"] == 1.0
    assert _value(results, rung="floor", fold="0")["value"] == 0.5   # its AUROC is still reported
    pair = paired[(paired["rung_a"] == "model") & (paired["rung_b"] == "floor") & (paired["fold"] == "all")]
    assert dict(zip(pair["metric"], pair["value"])) == {"auroc": -0.25, experiment.undefined_metric("precision"): 1.0}
    assert results.attrs["undefined_draws"] == []


def test_a_bootstrap_draw_with_nobody_decided_positive_is_dropped_and_counted():
    # One case per fold scores 0.9, everyone else 0.1: a draw that leaves that case out decides nobody positive.
    rows = people(5, 2, score=lambda case, rng: 0.1)
    rows.loc[rows["participant_id"].str.endswith("-case-0"), "value"] = 0.9
    results, _ = _evaluate(rows, ("auroc", "precision"), policy={"policy": "fixed", "value": 0.5},
                           representative="all", n=200)
    row = _value(results, metric="precision")
    assert (row["value"], row["ci_low"], row["ci_high"]) == (1.0, 1.0, 1.0)
    counted = {d["fold"]: d for d in results.attrs["undefined_draws"]}
    assert set(counted) == {"0", "1", "all"}
    for fold, entry in counted.items():
        assert {k: entry[k] for k in ("rung", "analysis", "stratum", "metric", "n_draws")} == {
            "rung": "model", "analysis": "unmatched", "stratum": "all", "metric": "precision", "n_draws": 200}
        assert 0 < entry["n_undefined"] < 200
    assert counted["all"]["n_undefined"] >= max(counted["0"]["n_undefined"], counted["1"]["n_undefined"])


def test_a_tuned_policy_reads_the_runners_table_per_round():
    rows = people(4, 2, score=lambda case, rng: 0.6 if case else 0.4)
    table = thresholds.make_thresholds([
        {"rung": "model", "fold": 0, "output": "case", "threshold": 0.5, "policy": "tuned"},
        {"rung": "model", "fold": 1, "output": "case", "threshold": 0.7, "policy": "tuned"}])
    results, _ = _evaluate(rows, ("recall",), policy={"policy": "tuned", "objective": "youden"},
                           thresholds=table)
    assert _value(results, metric="recall", fold="0")["value"] == 1.0
    assert _value(results, metric="recall", fold="1")["value"] == 0.0


def test_a_thresholds_table_without_a_policy_is_refused():
    rows = people(4, 2, score=lambda case, rng: rng.random())
    table = thresholds.make_thresholds([
        {"rung": "model", "fold": f, "output": "case", "threshold": 0.5, "policy": "tuned"}
        for f in range(2)])
    with pytest.raises(schema.SchemaError, match="without a threshold policy"):
        _evaluate(rows, thresholds=table)


def test_majority_vote_decides_against_one_half():
    # Case a: units 0.9, 0.2, 0.8 -> 2/3 of units above 0.5 -> positive. Control k: 0.6, 0.1, 0.2 -> 1/3.
    records = []
    for fold in range(2):
        for pid, target, values in (("a", "case", (0.9, 0.2, 0.8)), ("k", "control", (0.6, 0.1, 0.2))):
            for v in values:
                records.append({"fold": fold, "participant_id": f"{pid}{fold}", "target": target, "value": v})
    results, _ = _evaluate(scored_rows(records), ("auroc", "recall", "specificity"),
                           policy={"policy": "fixed", "value": 0.5}, aggregation="majority_vote")
    assert _value(results, metric="recall")["value"] == 1.0
    assert _value(results, metric="specificity")["value"] == 1.0


# --- strata -------------------------------------------------------------------------------


def test_prevalence_dependent_metrics_are_reported_on_the_representative_stratum_only():
    rows = people(6, 2, score=lambda case, rng: 0.9 if case else 0.1)
    rows["representative"] = pd.array(rows["participant_id"].str.endswith(("-0", "-1", "-2")),
                                      dtype="boolean")
    results, _ = _evaluate(rows, ("auroc", "auprc"))
    auprc = results[results["metric"] == "auprc"]
    assert set(auprc["stratum"]) == {experiment.STRATUM_REPRESENTATIVE}
    assert set(results.loc[results["metric"] == "auroc", "stratum"]) == {"all", "representative"}
    assert _value(results, stratum="representative", metric="auprc")["n_participants"] == 12


@pytest.mark.parametrize("representative", [SCORING["representative"], "all"], ids=["column form", "everyone"])
def test_the_prevalence_rows_are_the_stratum_the_prevalence_dependent_metrics_are_reported_on(representative):
    """``prevalence_stratum`` names the stratum ``evaluate`` reports the Brier score on, and ``prevalence_rows`` holds
    its people: the one rule any other reading that depends on how common a class is (a calibration curve) reads."""
    rows = people(6, 2, score=lambda case, rng: 0.8 if case else 0.3)
    rows["representative"] = pd.array(rows["participant_id"].str.endswith(("-0", "-1", "-2")), dtype="boolean")
    results, _ = _evaluate(rows, ("auroc", "brier"), representative=representative)
    stratum = experiment.prevalence_stratum(representative)
    assert set(results.loc[results["metric"] == "brier", "stratum"]) == {stratum}
    drawn = experiment.prevalence_rows(rows, representative)
    assert _value(results, stratum=stratum, metric="brier")["n_participants"] == drawn["participant_id"].nunique()
    if representative == "all":
        assert len(drawn) == len(rows)
    else:
        assert drawn["representative"].all() and len(drawn) == int(rows["representative"].sum())


def test_with_no_representative_sample_there_are_no_prevalence_rows():
    """Under case-control (``representative`` ``None``) nobody is drawn from the population, as where the column form
    marks no row scored: no rows, as no prevalence-dependent metric is reported."""
    rows = people(4, 2, score=lambda case, rng: rng.random())
    assert experiment.prevalence_stratum(None) is None
    assert experiment.prevalence_rows(rows, None) is None
    assert experiment.prevalence_rows(rows, SCORING["representative"]) is None


def test_a_prevalence_dependent_metric_with_no_representative_row_is_refused():
    rows = people(4, 2, score=lambda case, rng: rng.random())
    with pytest.raises(schema.SchemaError, match="representative subsample only"):
        _evaluate(rows, ("auroc", "auprc"))


def test_a_group_of_control_states_compares_every_case_against_that_group():
    rows = people(4, 2, score=lambda case, rng: rng.random())
    kind_a = rows["participant_id"].str.match(r"p\d-control-[01]$")
    rows.loc[kind_a, "label_state"] = "control_a"
    results, _ = _evaluate(rows, groups={"b_only": ["control_b"]})
    row = _value(results, stratum="b_only")
    assert (row["n_positive"], row["n_negative"]) == (8, 4)  # every case; half the controls


def test_a_group_of_case_states_compares_those_cases_against_every_control():
    rows = people(4, 2, score=lambda case, rng: rng.random())
    prevalent = rows["participant_id"].str.match(r"p\d-case-[01]$")
    rows.loc[prevalent, "label_state"] = "prevalent"
    results, _ = _evaluate(rows, groups={"present": ["present"]})
    row = _value(results, stratum="present")
    assert (row["n_positive"], row["n_negative"]) == (4, 8)


# --- the matched reading -------------------------------------------------------------------


def _matched_rows():
    """Two complete sets in fold 0, with control k1 reused, and two sets that must be dropped.

    Set 1: case c1 0.6; controls k1 0.4, k2 0.6 -> concordance (1 + 1/2) / 2 = 0.75.
    Set 2: case c2 0.2; controls k1 0.5, k3 0.1 -> concordance (0 + 1) / 2 = 0.5.
    Fold 0 concordance: 0.625. Pooled AUROC over members: cases 0.6, 0.2 against controls
    0.4, 0.6, 0.5, 0.1 -> (1 + 1/2 + 1 + 1) + (0 + 0 + 0 + 1) = 4.5 of 8 = 0.5625.
    Set 3 has an unscorable case, set 4 only unscorable controls: both dropped, counted.
    Fold 1 repeats sets 1 and 2 with new people so the summary has two folds.
    """
    records = []
    for fold in range(2):
        def add(set_id, pid, role, value):
            records.append({"analysis": "matched", "fold": fold, "set_id": 10 * fold + set_id,
                            "participant_id": f"{pid}-{fold}", "role": role,
                            "target": "case" if role == "case" else "control", "value": value})
        add(1, "c1", "case", 0.6); add(1, "k1", "control", 0.4); add(1, "k2", "control", 0.6)
        add(2, "c2", "case", 0.2); add(2, "k1", "control", 0.5); add(2, "k3", "control", 0.1)
        add(3, "c3", "case", np.nan); add(3, "k4", "control", 0.3)
        add(4, "c4", "case", 0.5); add(4, "k5", "control", np.nan)
    return scored_rows(records)


def test_the_matched_reading_reports_pooled_auroc_and_concordance_by_hand():
    results, _ = _evaluate(_matched_rows(), matched=True)
    assert _value(results, analysis="matched", fold="0", metric="auroc")["value"] == 0.5625
    concordance = _value(results, analysis="matched", fold="0", metric=experiment.MATCHED_CONCORDANCE)
    assert concordance["value"] == 0.625
    pooled = _value(results, analysis="matched", fold="0", metric="auroc")
    # Distinct people: c1, c2, k1 (once, though in two sets), k2, k3.
    assert (pooled["n_participants"], pooled["n_positive"], pooled["n_negative"]) == (5, 2, 3)


def test_incomplete_sets_are_dropped_from_both_and_counted():
    results, _ = _evaluate(_matched_rows(), matched=True)
    dropped = _value(results, analysis="matched", fold="0", metric=experiment.N_SETS_DROPPED)
    assert (dropped["value"], dropped["n_participants"]) == (2.0, 4)
    assert _value(results, analysis="matched", metric=experiment.N_SETS_DROPPED)["value"] == 4.0


def test_the_matched_interval_resamples_people_and_the_concordance_sets():
    results, _ = _evaluate(_matched_rows(), matched=True, n=200)
    for metric in ("auroc", experiment.MATCHED_CONCORDANCE):
        row = _value(results, analysis="matched", metric=metric)
        assert row["ci_low"] <= row["ci_high"]


def test_matched_rows_without_matched_are_refused_and_the_reverse():
    with pytest.raises(schema.SchemaError, match="matched=False"):
        _evaluate(_matched_rows(), matched=False)
    with pytest.raises(schema.SchemaError, match="no row belongs to a matched reading"):
        _evaluate(people(3, 2, score=lambda c, r: r.random()), matched=True)


def test_both_readings_are_scored_from_one_table():
    unmatched = people(4, 2, score=lambda case, rng: 0.9 if case else 0.1)
    results, _ = _evaluate(pd.concat([unmatched, _matched_rows()], ignore_index=True), matched=True)
    assert set(results["analysis"]) == {"unmatched", "matched"}


# --- paired differences ----------------------------------------------------------------------


def test_the_paired_difference_is_on_the_people_both_score():
    good = people(15, 3, score=lambda case, rng: 0.9 if case else 0.1, rung="good")
    noise = people(15, 3, score=lambda case, rng: rng.random(), rung="noise")
    noise.loc[noise["participant_id"] == "p0-case-0", "value"] = np.nan  # noise does not score one
    results, paired = _evaluate(pd.concat([good, noise], ignore_index=True), n=200)
    row = paired[(paired["fold"] == "all") & (paired["metric"] == "auroc") & (paired["stratum"] == "all")].iloc[0]
    assert (row["rung_a"], row["rung_b"]) == ("good", "noise")
    assert row["n_participants"] == 89
    # Second minus first (rung_b - rung_a), the sign analysis.compare.compare uses:
    assert row["ci_high"] < 0  # noise falls short of good
    # Good is perfect on everyone, and the shared people are exactly the ones noise scores,
    # so the difference is noise's own summary minus one.
    assert row["value"] == pytest.approx(_value(results, rung="noise")["value"] - 1.0)


def test_a_rung_paired_with_an_identical_rung_differs_by_exactly_zero():
    a = people(10, 2, score=lambda case, rng: rng.random(), rung="a", rng=np.random.default_rng(3))
    b = a.assign(rung=pd.array(["b"] * len(a), dtype="string"))
    _, paired = _evaluate(pd.concat([a, b], ignore_index=True), n=100)
    row = paired[(paired["fold"] == "all") & (paired["metric"] == "auroc")].iloc[0]
    assert (row["value"], row["ci_low"], row["ci_high"]) == (0.0, 0.0, 0.0)


# --- seeds and multiclass ---------------------------------------------------------------------


def test_seeds_get_a_summary_row_of_their_mean_and_spread():
    seeds = [people(5, 2, score=lambda c, r: r.random(), rung=f"dummy@seed{k}",
                    rng=np.random.default_rng(k)) for k in range(3)]
    results, _ = _evaluate(pd.concat(seeds, ignore_index=True))
    per_seed = [_value(results, rung=f"dummy@seed{k}")["value"] for k in range(3)]
    assert _value(results, rung="dummy@seeds")["value"] == pytest.approx(np.mean(per_seed))
    assert _value(results, rung="dummy@seeds", metric="auroc:seed_sd")["value"] == pytest.approx(
        np.std(per_seed, ddof=1))


def test_a_perfect_multiclass_model_scores_one():
    records = []
    for fold in range(2):
        for cls in ("a", "b", "c"):
            for i in range(3):
                for out in ("a", "b", "c"):
                    records.append({"fold": fold, "participant_id": f"{cls}{i}-{fold}", "target": cls,
                                    "label_state": cls, "output": out,
                                    "value": 0.8 if out == cls else 0.1})
    rows = scored_rows(records)
    results, _ = experiment.evaluate(
        rows, task_kind=schema.MULTICLASS, positive_class=None, **SCORING,
        metrics=["auroc_ovr_macro", "auroc_ovr:b", "balanced_accuracy"], threshold_policy=None,
        matched=False, report_groups=None, bootstrap_n=0, seed=0, progress=False)
    for metric in ("auroc_ovr_macro", "auroc_ovr:b", "balanced_accuracy"):
        assert _value(results, metric=metric)["value"] == 1.0
    assert _value(results, metric="auroc_ovr:b")["n_positive"] == 6
    assert _value(results, metric="auroc_ovr_macro")["n_positive"] == 6  # the smallest class


# --- refusals ---------------------------------------------------------------------------------


@pytest.mark.parametrize("metrics, kwargs, match", [
    (["auroc_ovr_macro"], {}, "does not apply to a binary task"),
    (["recall"], {}, "no threshold_policy"),
    (["accuracy"], {"policy": {"policy": "fixed", "value": 0.5}}, "balanced_accuracy"),
    (["recall"], {"policy": {"policy": "tuned", "objective": "youden"}}, "thresholds table"),
    (["auroc", "auroc"], {}, "named twice"),
    (["auroc"], {"groups": {"all": ["present"]}}, "may not be called"),
    (["auroc"], {"groups": {"typo": ["no_such_state"]}}, "no scored row carries"),
])
def test_what_evaluate_refuses(metrics, kwargs, match):
    rows = people(4, 2, score=lambda case, rng: rng.random())
    with pytest.raises(schema.SchemaError, match=match):
        _evaluate(rows, metrics, **kwargs)


@pytest.mark.parametrize("metrics, policy, aggregation, match", [
    ([], None, "mean_probability", "no metric"),
    (["auroc", "auroc"], None, "mean_probability", "named twice"),
    (["auroc", experiment.MATCHED_CONCORDANCE], None, "mean_probability", "not asked for"),
    (["auroc", "accuracy"], {"policy": "fixed", "value": 0.5}, "mean_probability", "balanced_accuracy"),
    (["auroc", "recall"], None, "mean_probability", r"no threshold_policy \(\['recall'\]\)"),
    (["auroc"], None, "majority_vote", "no threshold_policy"),
])
def test_the_rules_on_names_and_policy_read_no_row(metrics, policy, aggregation, match):
    """One definition, which evaluate applies before scoring and the experiment's gate before fitting."""
    with pytest.raises(schema.SchemaError, match=match):
        experiment.check_metrics(metrics, schema.BINARY, threshold_policy=policy, aggregation=aggregation)


def test_where_no_policy_applies_a_threshold_metric_is_refused_with_the_reason():
    with pytest.raises(schema.SchemaError, match=r"\['recall'\].*no threshold policy applies here: kept rules"):
        experiment.check_metrics(["auroc", "recall"], schema.BINARY, threshold_policy=None,
                                 aggregation="mean_probability", no_policy_because="kept rules")
    experiment.check_metrics(["auroc", "brier"], schema.BINARY, threshold_policy=None,
                             aggregation="mean_probability", no_policy_because="kept rules")
    experiment.check_metrics(["auroc", "recall", "accuracy", "balanced_accuracy"], schema.BINARY,
                             threshold_policy={"policy": "fixed", "value": 0.5}, aggregation="mean_probability")


def test_a_fold_with_one_class_is_refused():
    rows = people(4, 2, score=lambda case, rng: rng.random())
    rows = rows[~((rows["fold"] == 1) & (rows["target"] == "case"))]
    with pytest.raises(schema.SchemaError, match="fold 1 holds 1 class"):
        _evaluate(rows)


def test_a_breakdown_stratum_missing_a_class_is_left_out_and_counted_not_refused():
    """A small group of controls must not stop the headline."""
    a = people(4, 2, score=lambda case, rng: rng.random(), rung="a")
    b = people(4, 2, score=lambda case, rng: rng.random(), rung="b")
    rows = pd.concat([a, b], ignore_index=True)
    # Only fold 0 holds a control of kind control_a.
    tier = rows["participant_id"] == "p0-control-0"
    rows.loc[tier, "label_state"] = "control_a"
    results, paired = _evaluate(rows, groups={"group_a": ["control_a"]})
    assert _value(results, rung="a")["value"] >= 0  # the headline is reported
    in_group = results[results["stratum"] == "group_a"]
    assert set(in_group["metric"]) == {experiment.N_FOLDS_ONE_CLASS}
    row = _value(results, rung="a", stratum="group_a", metric=experiment.N_FOLDS_ONE_CLASS)
    assert row["value"] == 1.0  # fold 1 lacks the group
    # The pair's people lack the group in fold 1 too: its metrics are left out and the fold counted.
    in_group = paired[paired["stratum"] == "group_a"]
    assert in_group["metric"].tolist() == [experiment.N_FOLDS_ONE_CLASS]
    assert in_group[["fold", "value", "n_participants", "n_positive", "n_negative"]].iloc[0].tolist() == [
        "all", 1.0, 9, 8, 1]  # fold 0: four cases and the group's control; fold 1: four cases


def _scored_by_one_rung_each(groups_state: str | None = None) -> pd.DataFrame:
    """Rungs ``a`` and ``b``, three cases and three controls in each of two folds; in fold 1 the cases ``a``
    scores and those ``b`` scores are disjoint, so each rung holds both classes and the people both score hold
    one. With ``groups_state``, two of fold 1's cases (one per rung) and one of fold 0's carry that state."""
    a = people(3, 2, score=lambda case, rng: rng.random(), rung="a")
    b = people(3, 2, score=lambda case, rng: rng.random(), rung="b", rng=np.random.default_rng(1))
    if groups_state is None:
        a.loc[a["participant_id"].isin(["p1-case-0", "p1-case-1"]), "value"] = np.nan
        b.loc[b["participant_id"] == "p1-case-2", "value"] = np.nan
    else:
        a.loc[a["participant_id"] == "p1-case-0", "value"] = np.nan
        b.loc[b["participant_id"] == "p1-case-1", "value"] = np.nan
    rows = pd.concat([a, b], ignore_index=True)
    if groups_state is not None:
        rows.loc[rows["participant_id"].isin(["p0-case-0", "p1-case-0", "p1-case-1"]), "label_state"] = groups_state
    return rows


def test_a_pair_whose_common_people_lack_a_class_in_the_headline_is_counted_not_refused():
    """Which people a model fails to score is known only after fitting, so a pair whose
    common people lack a class in a fold gets a count row in the paired table, in the ``all`` stratum
    too, rather than refusing the experiment; each rung's own headline is reported."""
    results, paired = _evaluate(_scored_by_one_rung_each())
    assert _value(results, rung="a")["value"] >= 0 and _value(results, rung="b")["value"] >= 0
    assert paired["metric"].tolist() == [experiment.N_FOLDS_ONE_CLASS]
    row = paired.iloc[0]
    assert (row["rung_a"], row["rung_b"], row["fold"], row["stratum"], row["analysis"]) == (
        "a", "b", "all", "all", "unmatched")
    assert row["value"] == 1.0 and np.isnan(row["ci_low"]) and np.isnan(row["ci_high"])
    # The people both rungs scored: fold 0's six, fold 1's three controls.
    assert (row["n_participants"], row["n_positive"], row["n_negative"]) == (9, 3, 6)


def test_a_pair_whose_common_people_lack_a_class_in_a_report_group_is_counted_not_skipped():
    """In a report-group stratum such a pair gets the count row rather than no row, while its ``all``
    stratum, where the common people hold both classes, is compared."""
    results, paired = _evaluate(_scored_by_one_rung_each("present_x"), groups={"x": ["present_x"]})
    for rung in ("a", "b"):  # each rung holds both classes in the group, so its metric is reported
        assert _value(results, rung=rung, stratum="x")["value"] >= 0
    assert set(paired.loc[paired["stratum"] == "all", "metric"]) == {"auroc"}
    in_group = paired[paired["stratum"] == "x"]
    assert in_group["metric"].tolist() == [experiment.N_FOLDS_ONE_CLASS]
    # Fold 0: its group case and three controls; fold 1: three controls.
    assert in_group[["fold", "value", "n_participants", "n_positive", "n_negative"]].iloc[0].tolist() == [
        "all", 1.0, 7, 1, 6]


def test_a_probability_metric_on_a_score_rung_is_refused():
    rows = people(4, 2, score=lambda case, rng: rng.random())
    rows["output_kind"] = pd.array(["score"] * len(rows), dtype="string")
    rows["representative"] = pd.array([True] * len(rows), dtype="boolean")
    with pytest.raises(schema.SchemaError, match="uncalibrated"):
        _evaluate(rows, ("auroc", "brier"))


def test_a_rung_missing_a_fold_is_refused():
    a = people(4, 2, score=lambda case, rng: rng.random(), rung="a")
    b = people(4, 2, score=lambda case, rng: rng.random(), rung="b")
    b = b[b["fold"] == 0]
    with pytest.raises(schema.SchemaError, match="every fold scored by every rung"):
        _evaluate(pd.concat([a, b], ignore_index=True))


def test_every_matched_reading_is_scored_by_its_sets_alone_or_beside_another():
    """matched_common is read exactly as matched (models.schema.MATCHED_ANALYSES): pooled AUROC and concordance."""
    rows = _matched_rows()
    common = rows.assign(analysis=pd.array(["matched_common"] * len(rows), dtype="string"))
    alone, _ = _evaluate(common, matched=True)
    assert _value(alone, analysis="matched_common", fold="0", metric="auroc")["value"] == 0.5625
    assert _value(alone, analysis="matched_common", fold="0", metric="matched_concordance")["value"] == 0.625
    both, paired = _evaluate(pd.concat([rows, common], ignore_index=True), matched=True)
    assert {"matched", "matched_common"} <= set(both["analysis"])
    with pytest.raises(schema.SchemaError, match="matched=False"):
        _evaluate(common, matched=False)


# --- the holdout: one scored round per subset --------------------------------------------------------------


def test_a_single_scored_round_is_reported_with_its_people_resampling_interval():
    """The holdout scores each subset as one round, fold 0: the summary over folds is that round itself."""
    rows = people(30, 1, score=lambda case, rng: 0.7 * rng.random() + (0.3 if case else 0.0))
    results, _ = _evaluate(rows, n=200, task_set="task_evaluate")
    one, summary = _value(results, fold="0"), _value(results, fold="all")
    assert (summary["value"], summary["ci_low"], summary["ci_high"]) == (one["value"], one["ci_low"], one["ci_high"])
    assert summary["ci_low"] < summary["value"] < summary["ci_high"]
    assert (summary["n_participants"], summary["n_positive"]) == (60, 30)
    assert set(results["task_set"]) == {"task_evaluate"}


def test_the_scored_subset_is_stamped_on_every_row_and_checked():
    rows = people(10, 1, score=lambda case, rng: rng.random(), rung="a")
    rows = pd.concat([rows, people(10, 1, score=lambda case, rng: rng.random(), rung="b")], ignore_index=True)
    results, paired = _evaluate(rows, task_set="task_select")
    assert set(results["task_set"]) == {"task_select"} and set(paired["task_set"]) == {"task_select"}
    over_folds, _ = _evaluate(rows)
    assert over_folds["task_set"].isna().all()
    with pytest.raises(schema.SchemaError, match="task_set holds"):
        _evaluate(rows, task_set="task_fit")


# --- a reading not applicable to a rung (a permutation control) ----------------------------


def _with_a_twin():
    """``model`` with both readings; ``twin`` with the unmatched reading only."""
    unmatched = people(4, 2, score=lambda case, rng: 0.9 if case else 0.1)
    twin = people(4, 2, score=lambda case, rng: rng.random(), rung="twin")
    return pd.concat([unmatched, twin, _matched_rows()], ignore_index=True)


def test_a_closed_reading_is_one_not_applicable_row_and_no_paired_row():
    results, paired = _evaluate(_with_a_twin(), matched=True, not_applicable_readings={"twin": ["matched"]})
    mine = results[(results["rung"] == "twin") & (results["analysis"] == "matched")]
    assert mine["metric"].tolist() == [schema.NOT_APPLICABLE]
    unmatched = set(results.loc[(results["rung"] == "twin") & (results["analysis"] == "unmatched"), "metric"])
    assert "auroc" in unmatched and schema.NOT_APPLICABLE not in unmatched
    assert not ((paired["analysis"] == "matched") & paired[["rung_a", "rung_b"]].isin(["twin"]).any(axis=1)).any()


def test_a_closed_reading_with_rows_and_an_unknown_rung_are_refused():
    rows = _with_a_twin()
    with pytest.raises(schema.SchemaError, match="no scored row"):
        _evaluate(rows, matched=True, not_applicable_readings={"nobody": ["matched"]})
    twin_matched = _matched_rows().assign(rung="twin").astype(schema.SCORED_ROW_DTYPES)
    with pytest.raises(schema.SchemaError, match="not applicable to it"):
        _evaluate(pd.concat([rows, twin_matched], ignore_index=True), matched=True,
                  not_applicable_readings={"twin": ["matched"]})


# --- a paired difference compares rungs scored on the same targets --------------------------


def test_an_unpaired_rung_enters_no_paired_difference():
    rows = pd.concat([people(4, 2, score=lambda case, rng: 0.9 if case else 0.1),
                      people(4, 2, score=lambda case, rng: rng.random(), rung="twin"),
                      people(4, 2, score=lambda case, rng: 0.6 if case else 0.4, rung="other")], ignore_index=True)
    results, paired = _evaluate(rows, unpaired=["twin"])
    assert set(results["rung"]) >= {"model", "twin", "other"}
    assert not paired[["rung_a", "rung_b"]].isin(["twin"]).any(axis=None)
    assert {tuple(p) for p in paired[["rung_a", "rung_b"]].drop_duplicates().to_numpy()} == {("model", "other")}
    with pytest.raises(schema.SchemaError, match=r"unpaired names rung\(s\) \['nobody'\]"):
        _evaluate(rows, unpaired=["nobody"])


def test_a_pair_whose_common_people_carry_different_targets_is_refused():
    model = people(4, 2, score=lambda case, rng: 0.9 if case else 0.1)
    twin = people(4, 2, score=lambda case, rng: rng.random(), rung="twin")
    moved = twin["participant_id"] == twin["participant_id"].iloc[0]
    twin.loc[moved, "target"] = "control"
    twin.loc[moved, "label_state"] = "control_b"
    with pytest.raises(schema.SchemaError, match="under different targets"):
        _evaluate(pd.concat([model, twin], ignore_index=True))
    # With report groups (strata chosen by state) the pair is refused too, never skipped as one-class.
    groups = {"group_b": ["control_b"]}
    with pytest.raises(schema.SchemaError, match="under different targets"):
        _evaluate(pd.concat([model, twin], ignore_index=True), groups=groups)
    _evaluate(pd.concat([model, twin], ignore_index=True), unpaired=["twin"])
    _evaluate(pd.concat([model, twin], ignore_index=True), unpaired=["twin"], groups=groups)


def test_in_a_breakdown_stratum_a_pair_on_different_targets_is_refused_before_its_class_check():
    # Through evaluate the 'all' stratum refuses such a pair first, so the order inside a breakdown
    # stratum is pinned here: one class on one side (which skips a breakdown stratum's metric) and
    # different targets on the common people must refuse, never return no row.
    from riseup.analysis.metrics import registry

    keys = ((0, "p1"), (0, "p2"))
    persons = np.array(["p1", "p2"], dtype=object)
    one_class = experiment._Cell(keys, persons, None, None, np.array([0, 0]), np.array([0.2, 0.4]), None)
    both = experiment._Cell(keys, persons, None, None, np.array([0, 1]), np.array([0.2, 0.4]), None)
    ctx = experiment._Context(task_kind=schema.BINARY, positive_class="case", classes=["control", "case"],
                              aggregation="mean_probability", cut={}, bootstrap_n=0, seed=0, alpha=0.05,
                              level="participant", target_kind="classes")
    chosen = {"auroc": registry.get_metric("auroc", schema.BINARY, output_kind="probability")}
    cells = {("a", 0): one_class, ("b", 0): both}
    with pytest.raises(schema.SchemaError, match="under different targets"):
        experiment._paired_rows(cells, "a", "b", [0], "unmatched", "group_b", chosen, ctx, {})
    # The same targets on both sides, one class: the metric is left out and the fold counted.
    cells = {("a", 0): one_class, ("b", 0): one_class}
    rows = experiment._paired_rows(cells, "a", "b", [0], "unmatched", "group_b", chosen, ctx, {})
    assert [(r["metric"], r["value"], r["n_participants"]) for r in rows] == [(experiment.N_FOLDS_ONE_CLASS, 1.0, 2)]


# --- (b)'s marks ---------------------------------------------------------------------------------


def test_every_row_carries_its_rungs_marks_a_replicate_and_its_summary_their_bases():
    seeds = [people(5, 2, score=lambda c, r: r.random(), rung=f"dummy@seed{k}", rng=np.random.default_rng(k))
             for k in range(2)]
    model = people(5, 2, score=lambda c, r: 0.9 if c else 0.1, rung="model")
    rows = pd.concat([*seeds, model], ignore_index=True)
    marks = {"dummy": ("reference", "not_chosen"), "model": ("learner", "chosen")}
    results, _ = _evaluate(rows, marks=marks)
    got = results.groupby("rung")[["role", "choice"]].agg(set).to_dict(orient="index")
    assert got == {"dummy@seed0": {"role": {"reference"}, "choice": {"not_chosen"}},
                   "dummy@seed1": {"role": {"reference"}, "choice": {"not_chosen"}},
                   "dummy@seeds": {"role": {"reference"}, "choice": {"not_chosen"}},
                   "model": {"role": {"learner"}, "choice": {"chosen"}}}
    # The marks are labels: every number is what it is unmarked.
    unmarked, _ = _evaluate(rows)
    assert set(unmarked["role"]) == set(unmarked["choice"]) == {experiment.UNMARKED}
    pd.testing.assert_frame_equal(results.drop(columns=["role", "choice"]),
                                  unmarked.drop(columns=["role", "choice"]))


def test_a_rung_without_marks_is_refused_when_marks_are_given():
    rows = people(5, 2, score=lambda c, r: 0.9 if c else 0.1, rung="model")
    with pytest.raises(schema.SchemaError, match="marks names no"):
        _evaluate(rows, marks={"other": ("learner", "chosen")})


# --- a value task's counts -------------------------------------------------------------------


def test_a_value_tasks_tables_count_the_people_and_no_class():
    """No n_positive or n_negative on any value row -- metric, count, undefined-folds or seed-summary row."""
    rows = value_people({
        "floor": lambda i: 2.5,  # a constant: its calibration slope is undefined (a count row)
        "learner@seed0": lambda i: i + 0.5 if i else float("nan"),  # person 0 unscored in each fold
        "learner@seed1": lambda i: i - 0.5 if i else float("nan"),
    })
    results, paired = experiment.evaluate(
        rows, task_kind=schema.REGRESSION, target_kind="value", level="participant", representative="all",
        positive_class=None, metrics=["mae", "calibration_slope"], threshold_policy=None, matched=False,
        report_groups=None, bootstrap_n=0, seed=0, aggregation="mean_value", progress=False)
    assert list(results.columns) == schema.experiment_result_columns("value")
    assert list(paired.columns) == schema.paired_columns("value")
    assert not {"n_positive", "n_negative"} & (set(results.columns) | set(paired.columns))
    # Each kind of row counts its people.
    floor = _value(results, rung="floor", metric="mae")
    assert floor["n_participants"] == 12
    undefined = _value(results, rung="floor", metric=experiment.undefined_metric("calibration_slope"))
    assert (undefined["value"], undefined["n_participants"]) == (2.0, 12)
    lost = _value(results, rung="learner@seed0", metric=experiment.N_UNSCORED)
    assert (lost["value"], lost["n_participants"]) == (2.0, 2)
    summary = _value(results, rung="learner@seeds", metric="mae")
    assert (summary["value"], summary["n_participants"]) == (0.5, 10)
    pair = paired[(paired["rung_a"] == "floor") & (paired["rung_b"] == "learner@seed0") & (paired["fold"] == "all")]
    assert dict(zip(pair["metric"], pair["n_participants"])) == {
        "mae": 10, experiment.undefined_metric("calibration_slope"): 10}
    # The classes path keeps its tables exactly.
    classes, classes_paired = _evaluate(pd.concat([people(5, 2, score=lambda c, r: 0.9 if c else 0.1),
                                                   people(5, 2, score=lambda c, r: r.random(), rung="dummy")],
                                                  ignore_index=True))
    assert list(classes.columns) == schema.EXPERIMENT_RESULT_COLUMNS
    assert list(classes_paired.columns) == schema.PAIRED_COLUMNS
    assert classes.dtypes.astype(str).to_dict() == schema.EXPERIMENT_RESULT_DTYPES


# --- no interval where no draw can differ from the sample -------------------------------------


def test_can_vary_asks_for_a_stratum_of_two_or_more_clusters():
    """``bootstrap.can_vary``: a stratum of one cluster gives it weight 1 in every draw, so only a stratum of two or
    more can move a draw; with no strata every cluster is in one pool. A cluster's rows count once."""
    assert not bootstrap.can_vary(np.array(["a", "k"]), np.array([2, 1]))  # one case, one control
    assert not bootstrap.can_vary(np.array(["a", "a", "k"]), np.array([2, 2, 1]))  # a's two rows are one person
    assert bootstrap.can_vary(np.array(["a", "b", "k"]), np.array([2, 2, 1]))
    assert not bootstrap.can_vary(np.array([], dtype=object), np.array([], dtype="int64"))
    assert not bootstrap.can_vary(np.array([7, 7])) and bootstrap.can_vary(np.array([7, 8]))
    with pytest.raises(ValueError, match="one stratum per row"):
        bootstrap.can_vary(np.array(["a", "b"]), np.array([1]))


def test_a_fold_whose_every_stratum_holds_one_person_has_no_interval():
    """Fold 0 holds one case and one control, so each bootstrap stratum holds one person and every draw is the
    fold itself. Its bounds are NaN, never an interval of width zero, and its estimate is the one read with no draws.
    Fold 1 holds two of each and keeps its interval, so the mean over folds keeps one too; with every fold like fold
    0, the mean has none either. A paired difference on such a fold has none."""
    rows = scored_rows([
        {"fold": 0, "participant_id": "a", "target": "case", "value": 0.9},
        {"fold": 0, "participant_id": "k", "target": "control", "value": 0.2},
        {"fold": 1, "participant_id": "b", "target": "case", "value": 0.8},
        {"fold": 1, "participant_id": "c", "target": "case", "value": 0.3},
        {"fold": 1, "participant_id": "l", "target": "control", "value": 0.4},
        {"fold": 1, "participant_id": "m", "target": "control", "value": 0.1},
    ])
    drawn, _ = _evaluate(rows, n=200)
    bare, _ = _evaluate(rows)
    alone = _value(drawn, fold="0")
    assert alone["value"] == _value(bare, fold="0")["value"] == 1.0
    assert np.isnan(alone["ci_low"]) and np.isnan(alone["ci_high"])
    two = _value(drawn, fold="1")
    assert two["value"] == 0.75 and two["ci_low"] < two["ci_high"]
    mean = _value(drawn)
    assert mean["value"] == _value(bare)["value"] == 0.875
    assert np.isfinite(mean["ci_low"]) and np.isfinite(mean["ci_high"])

    singles = scored_rows([
        {"fold": 0, "participant_id": "a", "target": "case", "value": 0.9},
        {"fold": 0, "participant_id": "k", "target": "control", "value": 0.2},
        {"fold": 1, "participant_id": "b", "target": "case", "value": 0.3},
        {"fold": 1, "participant_id": "l", "target": "control", "value": 0.6},
    ])
    twin = singles.assign(rung=pd.array(["twin"] * len(singles), dtype="string"),
                          value=singles["value"].to_numpy()[::-1])
    results, paired = _evaluate(pd.concat([singles, twin], ignore_index=True), n=200)
    for rung in ("model", "twin"):
        for fold in ("0", "1", "all"):
            row = _value(results, rung=rung, fold=fold)
            assert np.isnan(row["ci_low"]) and np.isnan(row["ci_high"])
    assert _value(results, rung="model")["value"] == 0.5
    assert paired["ci_low"].isna().all() and paired["ci_high"].isna().all()


def test_a_value_cell_of_one_person_has_no_interval():
    """On a value task: one stratum for everyone, so a fold of one person cannot vary; two people can."""
    one = value_people({"model": lambda i: i + 1.0}, folds=2, n=1)
    two = value_people({"model": lambda i: i + 1.0 if i else i + 3.0}, folds=2, n=2)
    for rows, finite in ((one, False), (two, True)):
        results, _ = experiment.evaluate(
            rows, task_kind=schema.REGRESSION, target_kind="value", level="participant", representative="all",
            positive_class=None, metrics=["mae"], threshold_policy=None, matched=False, report_groups=None,
            bootstrap_n=200, seed=0, aggregation="mean_value", progress=False)
        for fold in ("0", "1", "all"):
            row = _value(results, fold=fold, metric="mae")
            assert np.isfinite(row["value"])
            assert np.isfinite(row["ci_low"]) == finite and np.isfinite(row["ci_high"]) == finite
