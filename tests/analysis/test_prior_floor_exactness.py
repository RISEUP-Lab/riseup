"""The base-rate floor scores AUROC exactly 0.5: every aggregator's mean is exact on a constant.

``analysis.aggregate.aggregate`` takes every
group's mean as ``first + mean(x - first)``, for ``mean_probability`` as for ``mean_value``.

1. **A constant's mean is the constant**, for every base rate *k*/*n* (*n* up to 40) over
   groups of 1 to 80 rows, where a plain mean of the copies is not (the fixture can tell).
2. **End to end**: ``dummy_prior`` under ``nested_cv`` on a root whose people hold unequal
   numbers of units scores AUROC exactly 0.5 in every part and overall, where a plain mean
   of its own predictions would rank the people by their numbers of units in some part
   (the fixture can tell).
"""

from __future__ import annotations

import fractions

import numpy as np
import pandas as pd
import pytest

from riseup import experiments
from riseup.analysis import aggregate
from riseup.models.io import runs
from tests.models import test_protocols_on_a_root as protocols

pytest.importorskip("sklearn")

#: Every share of cases a fit on up to 40 people can give, once each.
BASE_RATES = sorted({float(fractions.Fraction(k, n)) for n in range(2, 41) for k in range(1, n)})
#: Units per person.
SIZES = range(1, 81)


def _constant_rows() -> pd.DataFrame:
    """One rung per base rate, each with one person per group size, every row scoring the base rate."""
    sizes = np.array(SIZES)
    per_rung = int(sizes.sum())
    people = np.repeat([f"p{n:03d}" for n in sizes], sizes)
    n = len(BASE_RATES) * per_rung
    return pd.DataFrame({
        "rung": np.repeat([f"r{i:03d}" for i in range(len(BASE_RATES))], per_rung),
        "analysis": "unmatched", "fold": pd.array(np.zeros(n, dtype="int64"), dtype="Int64"),
        "set_id": pd.array([pd.NA] * n, dtype="Int64"), "participant_id": np.tile(people, len(BASE_RATES)),
        "output": "case", "value": np.repeat(BASE_RATES, per_rung),
    })


@pytest.mark.parametrize("method", ["mean_probability", "mean_value"])
def test_a_constants_mean_is_exactly_the_constant_at_any_group_size(method):
    rows = _constant_rows()
    out = aggregate.aggregate(rows, level="participant", method=method)
    expected = out["rung"].str[1:].astype(int).map(dict(enumerate(BASE_RATES)))
    assert (out["value"].to_numpy() == expected.to_numpy()).all()
    assert sorted(out["n_rows"].unique()) == list(SIZES)
    # The fixture can tell: a plain mean of the copies misses the constant for many (rate, size) pairs.
    plain = rows.groupby(["rung", "participant_id"])["value"].mean().to_numpy()
    assert (plain != rows.groupby(["rung", "participant_id"])["value"].first().to_numpy()).sum() > 100


def test_the_base_rate_floor_scores_exactly_one_half_in_every_part(tmp_path):
    from sklearn.metrics import roc_auc_score

    # 63 people in three parts: the parts' shares of cases differ from one half, and people hold 1 to 5 units.
    root = protocols.write_root(tmp_path / "root", n_parts=3, n_people=63)
    path = protocols._spec(tmp_path, "nested_cv", "holdout", rungs={"prior": {"model": "dummy_prior", "sources": []}})
    done = experiments.run(root, path, progress=False)
    results = done.scored["results"]
    auroc = results[(results["rung"] == "prior") & (results["metric"] == "auroc")
                    & (results["analysis"] == "unmatched")]
    assert set(auroc["fold"]) == {"0", "1", "2", "all"}
    assert (auroc["value"] == 0.5).all(), auroc[["fold", "stratum", "value"]].to_dict(orient="records")
    # The fixture can tell: a plain mean of the floor's predictions ranks the people in some part.
    units = done.plan.task_units.units
    case = (units.drop_duplicates("participant_id").set_index("participant_id")["target"].astype(str) == "unwell")
    plain = []
    for entry in done.outcome.record["runs"]["prior"]:
        if entry["outer"] == runs.FINAL:
            continue
        means = runs.read_predictions(root, entry["run_id"]).groupby("participant_id")["value"].mean()
        plain.append(roc_auc_score(case.loc[means.index.astype(str)].to_numpy(), means.to_numpy()))
    assert any(value != 0.5 for value in plain), plain
