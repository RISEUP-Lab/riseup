"""Leaderboard (a), the long trials table, read from search records.

On hand-written records, written through ``runs.write_search`` (the one writer, which the search
service writes through). ``analysis.leaderboard.trials_table`` reads those files and
builds the long table whose columns are exactly ``analysis_id``, ``rung``,
``outer_round``, ``trial``, ``setting``, ``inner_round``, ``status``, ``metric``,
``value``, ``is_target``, ``chosen``, ``tied``, ``chosen_iteration``, ``seconds``
(``models.schema.EXPERIMENT_TRIALS_COLUMNS``).

The call: ``trials_table(searches)``, ``searches`` mapping each rung's name to its search
files (one per outer round), with ``filesystem=`` as every reader takes it. The
``analysis_id`` column is one value for the whole table (stamped when the record is
written, as every analysis table is).

What each row is, as tested: one per (rung, outer round, trial, inner round, metric).
A visit's ``scalars`` give its rows with ``inner_round`` null; under ``inner: "cv"`` its
``inner_scores`` (the target on each inner round, in order) give the target's rows
with ``inner_round`` 0, 1, .... ``is_target`` marks the record's target metric,
``chosen`` every row of the chosen trial, ``tied`` every row of the trials tied at the
best score when there are two or more. A failed trial keeps its rows: at least its
target's, with ``status`` ``"failed"`` and no value. ``chosen_iteration`` is a column
(read from the rounds where they exist, which hand-written records have none of), not
checked here.
"""

from __future__ import annotations

import math
import pathlib

import pandas as pd
import pytest

from riseup.analysis import leaderboard
from riseup.models.io import runs

COLUMNS = ["analysis_id", "rung", "outer_round", "trial", "setting", "inner_round", "status", "metric", "value",
           "is_target", "chosen", "tied", "chosen_iteration", "seconds"]

SEARCH_SPACE = {"method": "grid", "seed": 0,
                "space": [{"learning_rate": {"kind": "choice", "values": [0.05, 0.1, 0.2, 0.3]}}]}


def _visit(trial, setting, score, scalars, *, status="ok", reason=None, inner=None, seconds=0.25):
    return {"trial": trial, "setting": setting, "status": status, "reason": reason, "score": score,
            "inner_scores": inner, "scalars": scalars, "seconds": seconds}


#: Outer round 0 of rung "boost": a failed trial, and a tie at the best score drawn as trial 3.
BOOST_0 = {
    "search": SEARCH_SPACE, "target": {"name": "auroc", "greater_is_better": True}, "outer_round": 0,
    "visits": [
        _visit(0, "a000000000000000", 0.70, {"auroc": 0.70, "brier": 0.21}, seconds=0.5),
        _visit(1, "a111111111111111", None, {}, status="failed", reason="non-finite score", seconds=0.1),
        _visit(2, "a222222222222222", 0.74, {"auroc": 0.74, "brier": 0.20}, seconds=0.4),
        _visit(3, "a333333333333333", 0.74, {"auroc": 0.74, "brier": 0.19}, seconds=0.3),
    ],
    "stopped_by": "grid", "chosen": {"setting": "a333333333333333", "trial": 3, "score": 0.74, "tied": [2, 3]},
    "n_failed": 1,
}

#: Outer round 1 of rung "boost": no tie.
BOOST_1 = {
    "search": SEARCH_SPACE, "target": {"name": "auroc", "greater_is_better": True}, "outer_round": 1,
    "visits": [
        _visit(0, "a000000000000000", 0.68, {"auroc": 0.68, "brier": 0.22}),
        _visit(1, "a111111111111111", 0.66, {"auroc": 0.66, "brier": 0.23}),
    ],
    "stopped_by": "grid", "chosen": {"setting": "a000000000000000", "trial": 0, "score": 0.68, "tied": []},
    "n_failed": 0,
}

#: Outer round 0 of rung "net", chosen by an inner cross-validation over two inner rounds; the target a loss.
NET_0 = {
    "search": {"method": "random", "seed": 1, "n_trials": 2,
               "space": [{"lr": {"kind": "float", "low": 1e-4, "high": 1e-2, "log": True}}]},
    "target": {"name": "log_loss", "greater_is_better": False}, "outer_round": 0,
    "visits": [
        _visit(0, "b000000000000000", 0.65, {"log_loss": 0.65, "auroc": 0.61}, inner=[0.6, 0.7]),
        _visit(1, "b111111111111111", 0.55, {"log_loss": 0.55, "auroc": 0.69}, inner=[0.5, 0.6]),
    ],
    "stopped_by": "n_trials", "chosen": {"setting": "b111111111111111", "trial": 1, "score": 0.55, "tied": []},
    "n_failed": 0,
}


def _write(directory: pathlib.Path, name: str, record: dict) -> pathlib.Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"search-{name}.json"
    runs.write_search(path, record)
    return path


@pytest.fixture
def table(tmp_path):
    boost = tmp_path / "runs" / "task-mood-0123456789abcdef" / "learner-hgb-0123456789abcdef" / "searches"
    net = tmp_path / "runs" / "task-mood-0123456789abcdef" / "learner-mlp-fedcba9876543210" / "searches"
    searches = {
        "boost": [_write(boost, "1000000000000000", BOOST_0), _write(boost, "1000000000000001", BOOST_1)],
        "net": [_write(net, "2000000000000000", NET_0)],
    }
    return leaderboard.trials_table(searches)


def _rows(table, rung, outer, trial, *, metric=None, inner=None):
    mask = ((table["rung"] == rung) & (table["outer_round"].astype(str) == str(outer))
            & (table["trial"].astype(int) == trial)).to_numpy(dtype=bool)
    out = table.loc[mask]
    if metric is not None:
        out = out.loc[(out["metric"] == metric).to_numpy(dtype=bool)]
    if inner is None:
        return out.loc[out["inner_round"].isna().to_numpy(dtype=bool)]
    return out.loc[(out["inner_round"].astype("Float64") == inner).fillna(False).to_numpy(dtype=bool)]


def _one(table, *args, **kwargs) -> pd.Series:
    out = _rows(table, *args, **kwargs)
    assert len(out) == 1, (args, kwargs, len(out))
    return out.iloc[0]


def test_the_columns_are_exactly_leaderboard_as(table):
    assert list(table.columns) == COLUMNS
    assert table["analysis_id"].nunique() == 1


def test_every_scalar_of_a_trial_is_a_row_the_target_marked(table):
    for metric, value, is_target in (("auroc", 0.70, True), ("brier", 0.21, False)):
        row = _one(table, "boost", 0, 0, metric=metric)
        assert row["value"] == pytest.approx(value) and bool(row["is_target"]) is is_target
        assert row["status"] == "ok" and row["setting"] == "a000000000000000"
        assert row["seconds"] == pytest.approx(0.5)
    assert set(_rows(table, "boost", 1, 1)["metric"]) == {"auroc", "brier"}


def test_the_chosen_trial_is_marked_on_every_row_and_only_there(table):
    for rung, outer, chosen in (("boost", 0, 3), ("boost", 1, 0), ("net", 0, 1)):
        mine = table.loc[((table["rung"] == rung) & (table["outer_round"].astype(str) == str(outer))).to_numpy(
            dtype=bool)]
        marked = set(mine.loc[mine["chosen"].astype(bool), "trial"].astype(int))
        assert marked == {chosen}, (rung, outer, marked)
        assert mine.loc[mine["trial"].astype(int) == chosen, "chosen"].astype(bool).all()


def test_a_tie_marks_every_tied_trial_and_none_without_one(table):
    zero = table.loc[((table["rung"] == "boost") & (table["outer_round"].astype(str) == "0")).to_numpy(dtype=bool)]
    assert set(zero.loc[zero["tied"].astype(bool), "trial"].astype(int)) == {2, 3}
    elsewhere = table.loc[~((table["rung"] == "boost") & (table["outer_round"].astype(str) == "0")).to_numpy(
        dtype=bool)]
    assert not elsewhere["tied"].astype(bool).any()


def test_a_failed_trial_keeps_its_rows_without_a_value(table):
    failed = _rows(table, "boost", 0, 1)
    assert len(failed) >= 1 and (failed["status"] == "failed").all()
    target = failed.loc[failed["metric"] == "auroc"]
    assert len(target) == 1 and math.isnan(float(target["value"].iloc[0]))
    assert not failed["chosen"].astype(bool).any()
    others = table.loc[~((table["rung"] == "boost") & (table["outer_round"].astype(str) == "0")
                         & (table["trial"].astype(int) == 1)).to_numpy(dtype=bool)]
    assert (others["status"] == "ok").all()


def test_inner_scores_are_the_targets_rows_per_inner_round(table):
    for trial, inner in ((0, [0.6, 0.7]), (1, [0.5, 0.6])):
        for i, value in enumerate(inner):
            row = _one(table, "net", 0, trial, metric="log_loss", inner=i)
            assert row["value"] == pytest.approx(value) and bool(row["is_target"])
        mean = _one(table, "net", 0, trial, metric="log_loss")
        assert mean["value"] == pytest.approx(sum(inner) / len(inner))
        assert not bool(_one(table, "net", 0, trial, metric="auroc")["is_target"])
    assert table.loc[table["rung"] == "boost", "inner_round"].isna().all()


def test_the_table_is_the_contract_its_gate_holds(table):
    """Leaderboard (a)'s columns: the schema's constant is the table's, and its gate passes the table
    as the record's writer stamps it (one chosen trial per rung and outer round, the chosen one among the tied)."""
    from riseup.models import schema

    assert list(schema.EXPERIMENT_TRIALS_COLUMNS) == COLUMNS
    schema.assert_experiment_trials(table.assign(analysis_id="ex-0123456789abcdef").astype({"analysis_id": "string"}))
