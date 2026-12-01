"""A report-group stratum not applicable to a rung reading covariates.

One row per (rung, stratum, reading) with ``metric == "not_applicable"``, NaN
value, zero counts -- never dropped in silence; no paired row; the gate allows
a null value on such a row only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from riseup.analysis import compare, experiment
from riseup.analysis.io import results as results_io
from riseup.models import schema
from tests.analysis._rows import SCORING, people

GROUPS = {"group_b": ["control_b"], "group_a": ["control_a"]}


def _rows():
    parts = []
    for rung in ("demographics", "clinical"):
        rows = people(12, 3, score=lambda case, rng: min(1.0, rng.random() * 0.7 + (0.3 if case else 0)), rung=rung)
        tier = rows["participant_id"].str.endswith(("0", "2", "4", "6", "8")) & (rows["target"] == "control")
        rows.loc[tier.to_numpy(dtype=bool), "label_state"] = "control_a"
        parts.append(rows)
    return pd.concat(parts, ignore_index=True).astype(schema.SCORED_ROW_DTYPES)


def _evaluate(rows, not_applicable):
    return experiment.evaluate(rows, task_kind=schema.BINARY, positive_class="case", metrics=["auroc"], **SCORING,
                               threshold_policy=None, matched=False, report_groups=GROUPS, bootstrap_n=5,
                               seed=0, progress=False, not_applicable=not_applicable)


def test_a_not_applicable_stratum_is_one_row_instead_of_its_metrics():
    results, paired = _evaluate(_rows(), {"clinical": ["group_b"]})
    mine = results[(results["rung"] == "clinical") & (results["stratum"] == "group_b")]
    assert len(mine) == 1
    row = mine.iloc[0]
    assert row["metric"] == schema.NOT_APPLICABLE and row["fold"] == schema.FOLD_ALL
    assert np.isnan(row["value"]) and np.isnan(row["ci_low"]) and np.isnan(row["ci_high"])
    assert (row["n_participants"], row["n_positive"], row["n_negative"]) == (0, 0, 0)
    # Every other stratum of the rung, and the other rung's, keep their metrics.
    assert set(results.loc[results["rung"] == "clinical", "stratum"]) == {"all", "group_b", "group_a"}
    others = results[(results["rung"] == "demographics") & (results["stratum"] == "group_b")]
    assert set(others["metric"]) == {"auroc"} and others["value"].notna().all()
    # No paired difference in that stratum; the others keep theirs.
    assert set(paired["stratum"]) == {"all", "group_a"}


def test_without_the_mapping_the_results_are_unchanged():
    rows = _rows()
    plain, plain_paired = _evaluate(rows, None)
    empty, empty_paired = _evaluate(rows, {})
    pd.testing.assert_frame_equal(plain, empty)
    pd.testing.assert_frame_equal(plain_paired, empty_paired)
    kept = _evaluate(rows, {"clinical": ["group_b"]})[0]
    same = plain[~((plain["rung"] == "clinical") & (plain["stratum"] == "group_b"))]
    pd.testing.assert_frame_equal(
        same.reset_index(drop=True),
        kept[kept["metric"] != schema.NOT_APPLICABLE].reset_index(drop=True))


@pytest.mark.parametrize(("mapping", "message"), [
    ({"clinical": ["all"]}, "only a report group"),
    ({"clinical": ["representative"]}, "only a report group"),
    ({"clinical": ["third"]}, "not report groups"),
    ({"nobody": ["group_b"]}, "no scored row"),
])
def test_only_a_known_rungs_report_group_can_be_not_applicable(mapping, message):
    with pytest.raises(schema.SchemaError, match=message):
        _evaluate(_rows(), mapping)


def _results(**row):
    base = {"analysis_id": "ex-0", "rung": "clinical", "role": "learner", "choice": "not_chosen", "fold": "all",
            "stratum": "group_b", "analysis": "unmatched",
            "metric": schema.NOT_APPLICABLE, "value": np.nan, "ci_low": np.nan, "ci_high": np.nan,
            "n_participants": 0, "n_positive": 0, "n_negative": 0}
    base.update(row)
    return pd.DataFrame([base], columns=schema.EXPERIMENT_RESULT_COLUMNS).astype(schema.EXPERIMENT_RESULT_DTYPES)


def test_the_gate_allows_a_null_value_on_a_not_applicable_row_only():
    schema.assert_experiment_results(_results())
    schema.assert_experiment_results(_results(), floor=20)  # it describes nobody: nothing to floor
    with pytest.raises(schema.SchemaError, match="null"):
        schema.assert_experiment_results(_results(metric="auroc", n_participants=40, n_positive=20,
                                                  n_negative=20))
    for wrong in ({"value": 0.5}, {"n_participants": 3}, {"fold": "0"}, {"ci_low": 0.1, "ci_high": 0.2}):
        with pytest.raises(schema.SchemaError, match="describes nobody"):
            schema.assert_experiment_results(_results(**wrong))


def test_compare_skips_a_not_applicable_row():
    results, paired = _evaluate(_rows(), {"clinical": ["group_b"]})
    record = {"cohort": "x", "units": {"task_spec_hash": "a", "labelling_id": "l", "assignment_hash": "s",
                                       "fold_assignment_hash": "f", "units_hash": "u", "counts": None},
              "matched_units": None, "spec": {"protocol": "cv", "level_aggregation": {}}}
    one = results_io.Experiment(record, results, paired)
    frame = compare.compare(one, one)
    assert schema.NOT_APPLICABLE not in set(frame["metric"])
    assert not ((frame["rung"] == "clinical") & (frame["stratum"] == "group_b")).any()
