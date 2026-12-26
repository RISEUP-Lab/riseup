"""``riseup.analysis.curves``: the curves behind a rung's scores, as frames for a figure."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn import metrics

from riseup.analysis import curves


def _rows(targets, values, *, output="case", kind="probability", representative=True):
    n = len(values)
    return pd.DataFrame({"participant_id": [f"p{i}" for i in range(n)], "session_id": pd.NA, "occasion_id": pd.NA,
                         "target": targets, "output": [output] * n, "output_kind": [kind] * n,
                         "value": pd.array(values, dtype="float64"),
                         "representative": pd.array(np.broadcast_to(representative, n), dtype="boolean")})


#: A task naming its representative people by a split column, as the task spec writes it.
MARKED = {"column": "subsample", "values": ["random"]}


def test_the_roc_curve_is_scikit_learns_and_its_area_the_auroc():
    rng = np.random.default_rng(1)
    targets = rng.choice(["case", "control"], size=60)
    values = rng.uniform(size=60)
    curve = curves.roc_curve(_rows(targets, values), classes=["case"])
    assert set(curve["class"]) == {"case"} and curve["n"].iloc[0] == 60
    assert curve["n_positive"].iloc[0] == int((targets == "case").sum())
    area = np.trapezoid(curve["true_positive_rate"], curve["false_positive_rate"])
    assert area == pytest.approx(metrics.roc_auc_score(targets == "case", values))


def test_an_unscored_row_is_left_out_and_a_class_alone_gives_no_curve():
    rows = _rows(["case", "control", "case"], [0.9, 0.1, None])
    assert curves.roc_curve(rows, classes=["case"])["n"].iloc[0] == 2
    assert curves.roc_curve(_rows(["case", "case"], [0.2, 0.3]), classes=["case"]).empty


def test_each_class_of_a_multiclass_task_is_drawn_one_against_the_rest():
    targets = ["a", "b", "c"] * 4
    frame = pd.concat([_rows(targets, np.linspace(0, 1, 12), output=c) for c in "abc"], ignore_index=True)
    assert set(curves.roc_curve(frame, classes=["a", "b", "c"])["class"]) == {"a", "b", "c"}


def test_the_calibration_curve_is_scikit_learns():
    from sklearn import calibration

    rng = np.random.default_rng(2)
    values = rng.uniform(size=200)
    targets = np.where(rng.uniform(size=200) < values, "case", "control")
    curve = curves.calibration_curve(_rows(targets, values), positive_class="case", representative="all", n_bins=5,
                                     strategy="quantile")
    observed, predicted = calibration.calibration_curve(targets == "case", values, n_bins=5, strategy="quantile")
    assert np.allclose(curve["observed"], observed) and np.allclose(curve["mean_predicted"], predicted)
    assert (curve["n"] == 200).all()


def test_a_calibration_curve_is_drawn_on_the_people_drawn_from_the_population_only():
    """Under a marked part, the curve is scikit-learn's on the marked rows alone, as the Brier score is read there;
    under case-control, or where no row scored is marked, it is refused rather than drawn on a mix the study chose."""
    from sklearn import calibration

    rng = np.random.default_rng(3)
    values = rng.uniform(size=300)
    targets = np.where(rng.uniform(size=300) < values, "case", "control")
    marked = rng.uniform(size=300) < 0.4
    rows = _rows(targets, values, representative=marked)
    curve = curves.calibration_curve(rows, positive_class="case", representative=MARKED, n_bins=5,
                                     strategy="quantile")
    observed, predicted = calibration.calibration_curve(targets[marked] == "case", values[marked], n_bins=5,
                                                        strategy="quantile")
    assert np.allclose(curve["observed"], observed) and np.allclose(curve["mean_predicted"], predicted)
    assert (curve["n"] == int(marked.sum())).all()
    with pytest.raises(ValueError, match="drawn from the population only, and the task names none"):
        curves.calibration_curve(rows, positive_class="case", representative=None, n_bins=5, strategy="quantile")
    with pytest.raises(ValueError, match="no row scored is among them"):
        curves.calibration_curve(_rows(targets, values, representative=False), positive_class="case",
                                 representative=MARKED, n_bins=5, strategy="quantile")


def test_a_calibration_curve_is_refused_on_scores_that_are_not_probabilities():
    with pytest.raises(ValueError, match="probabilities"):
        curves.calibration_curve(_rows(["case", "control"], [2.0, -1.0], kind="score"), positive_class="case",
                                 representative="all", n_bins=5, strategy="quantile")
    with pytest.raises(ValueError, match="strategy"):
        curves.calibration_curve(_rows(["case", "control"], [0.2, 0.4]), positive_class="case",
                                 representative="all", n_bins=5, strategy="nearest")


def test_a_value_tasks_rows_become_observed_and_predicted_pairs():
    rows = pd.DataFrame({"participant_id": ["p1", "p2", "p3"], "session_id": ["s1", "s1", "s1"],
                         "occasion_id": pd.NA, "target_value": [10.0, 20.0, 30.0],
                         "value": pd.array([11.0, None, 29.0], dtype="float64")})
    pairs = curves.predicted_observed(rows)
    assert pairs["observed"].tolist() == [10.0, 30.0] and pairs["predicted"].tolist() == [11.0, 29.0]
