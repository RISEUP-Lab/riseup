"""A value task's floors, exactly (check 3, corrections 1 and 2).

1. **The visit mean of a constant is the constant**: ``mean_value`` is ``first + mean(x - first)``, so a group
   of identical values that floating point cannot represent exactly (0.1) averages to exactly that value, in
   one stage or two (units to sessions, sessions to occasions). ``mean_probability`` takes the same arithmetic,
   so ``dummy_prior``'s base rate is exact per person too.
2. **So a floor's constant prediction stays constant**: its concordance is exactly 0.5 and its calibration
   slope undefined (counted) at every level.
3. **An undefined tracked metric never fails the target's score** at fit time: a floor whose calibration slope
   is undefined still has its MAE, and so competes in the overall choice.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from riseup.analysis import aggregate
from riseup.analysis import experiment as evaluation
from riseup.models import schema

pytest.importorskip("sklearn")


def _rows(values, *, sessions, occasions, rung="floor", targets=None):
    """Value-task scored rows: one per unit, the given prediction values, sessions and occasions."""
    n = len(values)
    days = pd.date_range("2026-01-05", periods=n, freq="D")
    frame = pd.DataFrame({
        "rung": rung, "analysis": "unmatched", "fold": pd.array([0] * n, dtype="Int64"),
        "participant_id": [f"p{o}" for o in occasions], "session_id": list(sessions),
        "occasion_id": [f"v{o}" for o in occasions], "window_start": days, "window_end": days + pd.Timedelta(1, "D"),
        "set_id": pd.array([pd.NA] * n, dtype="Int64"), "role": pd.array([pd.NA] * n, dtype="string"),
        "representative": True,
        "target_value": np.asarray(targets if targets is not None else [float(o) for o in occasions]),
        "output": schema.REGRESSION_OUTPUT, "output_kind": "regression", "value": np.asarray(values, dtype="float64"),
    })
    return frame[schema.scored_row_columns("value")].astype(schema.scored_row_dtypes("value"))


@pytest.mark.parametrize("n", [3, 7])
def test_a_constant_groups_mean_is_exactly_its_value(n):
    assert (0.1 + 0.1 + 0.1) / 3 != 0.1  # what the plain mean of a constant's copies can give
    rows = _rows([0.1] * n, sessions=["s1"] * n, occasions=[1] * n)
    assert aggregate.aggregate(rows, level="session", method="mean_value")["value"].tolist() == [0.1]


def test_two_stages_keep_a_constant_exact_and_mean_probability_takes_the_same_arithmetic():
    # Units to sessions, then sessions to the occasion: the two-stage reduction of an occasion-level task.
    rows = _rows([0.1] * 7, sessions=["s1"] * 3 + ["s2"] * 4, occasions=[1] * 7)
    sessions = aggregate.aggregate(rows, level="session", method="mean_value")
    staged = rows.drop_duplicates(["session_id"]).reset_index(drop=True).assign(
        value=sessions["value"].to_numpy(), window_start=pd.NaT, window_end=pd.NaT)
    assert aggregate.aggregate(staged, level="occasion", method="mean_value")["value"].tolist() == [0.1]
    # mean_probability is the same arithmetic (one definition), so a constant's mean is exact there too.
    plain = rows.assign(output_kind="probability")
    got = aggregate.aggregate(plain, level="session", method="mean_probability")["value"].tolist()
    assert got == [0.1, 0.1]


@pytest.mark.parametrize("level", ["session", "occasion"])
def test_a_floors_concordance_is_exactly_one_half_and_its_slope_undefined(level):
    # Nine visits, each of two sessions of three units; the floor predicts 0.1 everywhere, the learner varies.
    occasions = [o for o in range(9) for _ in range(6)]
    sessions = [f"s{o}{i // 3}" for o in range(9) for i in range(6)]
    targets = [float(o % 4) for o in occasions]
    floor = _rows([0.1] * len(occasions), sessions=sessions, occasions=occasions, targets=targets)
    learner = _rows(np.linspace(0, 1, len(occasions)), sessions=sessions, occasions=occasions, targets=targets,
                    rung="learner")
    rows = pd.concat([floor, learner], ignore_index=True)
    results, _ = evaluation.evaluate(
        rows, task_kind=schema.REGRESSION, target_kind="value", level=level, representative="all",
        positive_class=None, metrics=["mae", "concordance", "calibration_slope", "skill"], threshold_policy=None,
        matched=False, report_groups=None, bootstrap_n=0, seed=0, aggregation="mean_value", progress=False,
        reference_rungs={"dummy_mean": "floor"})
    head = results[(results["rung"] == "floor") & (results["fold"] == "all") & (results["stratum"] == "all")]
    values = dict(zip(head["metric"], head["value"]))
    assert values["concordance"] == 0.5 and values["skill"] == 0.0
    assert "calibration_slope" not in values and values["calibration_slope:n_folds_undefined"] == 1.0


def test_an_undefined_tracked_metric_never_fails_the_targets_score(tmp_path):
    """A floor's round: MAE is its target, the calibration slope (tracked) is undefined on its constant prediction."""
    from riseup.experiments import pipeline
    from riseup.models import fit
    from riseup.models.io import runs

    scorer = pipeline._selection_scorer(schema.REGRESSION, "session", level="participant", positive_class=None,
                                        aggregation="mean_value")
    scoring = fit._Scoring(scorer=scorer, target={"metric": "mae", "level": "participant"},
                           tracked=("mae", "rmse", "calibration_slope", "skill"), threshold_policy=None,
                           round_threshold=None, class_names=(), positive_class=None, task_level="session")
    n = 12
    index = pd.DataFrame({
        "participant_id": pd.array([f"p{i % 6}" for i in range(n)], dtype="string"),
        "session_id": pd.array([f"s{i}" for i in range(n)], dtype="string"),
        "window_start": pd.date_range("2026-01-05", periods=n, freq="D"),
        "window_end": pd.date_range("2026-01-06", periods=n, freq="D"),
        "target_value": np.arange(n, dtype="float64")})
    run_id = "fit-0123456789abcdef"
    directory = runs.run_dir(tmp_path, run_id)
    directory.mkdir(parents=True)
    from riseup.preprocessing.io import run_marker

    with run_marker.hold(directory, command="test"):
        entry = scoring.round_entry(tmp_path, run_id, index=index, proba=np.full((n, 1), 0.1),
                                    fit_units=index, part="task_select", output_kind="regression")
    assert entry["status"] == "ok" and entry["target"]["value"] == pytest.approx(np.mean(np.abs(0.1 - np.arange(n))))
    assert entry["metrics"]["calibration_slope"] is None and "constant" in entry["undefined"]["calibration_slope"]
    assert entry["metrics"]["rmse"] is not None and "skill" not in entry["metrics"]  # skill reads another rung


def test_a_representative_column_with_nobody_scored_in_it_reports_the_spread_metrics_on_everyone():
    """A task naming a representative subsample none of whose people is scored keeps R² and skill."""
    occasions = [o for o in range(8) for _ in range(2)]
    sessions = [f"s{o}{i}" for o in range(8) for i in range(2)]
    targets = [float(o % 3) for o in occasions]
    floor = _rows([0.1] * len(occasions), sessions=sessions, occasions=occasions, targets=targets)
    learner = _rows(np.linspace(0, 2, len(occasions)), sessions=sessions, occasions=occasions, targets=targets,
                    rung="learner")
    rows = pd.concat([floor, learner], ignore_index=True).assign(
        representative=pd.array([False] * (2 * len(occasions)), dtype="boolean"))
    results, _ = evaluation.evaluate(
        rows, task_kind=schema.REGRESSION, target_kind="value", level="session",
        representative={"column": "core", "values": [True]}, positive_class=None,
        metrics=["mae", "r2", "skill"], threshold_policy=None, matched=False, report_groups=None, bootstrap_n=0,
        seed=0, aggregation="mean_value", progress=False, reference_rungs={"dummy_mean": "floor"})
    learner_all = results[(results["rung"] == "learner") & (results["stratum"] == "all")]
    assert {"r2", "skill"} <= set(learner_all["metric"]) and "representative" not in set(results["stratum"])
    assert any("none of the people scored" in note for note in results.attrs["notes"])


def _lent_scoring(raises: dict):
    """A ``_Scoring`` whose lent scorer raises ``raises[name]`` for a metric named in it, else scores 1.0."""
    from riseup.models import fit

    def lent(names):
        def fn(rows, *, threshold=None):
            for name in names:
                if name in raises:
                    raise raises[name]
            return {name: 1.0 for name in names}
        return fn, {name: "min" for name in names}

    return fit._Scoring(scorer=lent, target={"metric": "mae", "level": "participant"},
                        tracked=("mae", "tracked"), threshold_policy=None, round_threshold=None, class_names=(),
                        positive_class=None, task_level="session")


def _round_entry(tmp_path, scoring, run_id: str):
    from riseup.models.io import runs
    from riseup.preprocessing.io import run_marker

    index = pd.DataFrame({"participant_id": pd.array(["p0", "p1"], dtype="string"),
                          "session_id": pd.array(["s0", "s1"], dtype="string"),
                          "window_start": pd.date_range("2026-01-05", periods=2, freq="D"),
                          "window_end": pd.date_range("2026-01-06", periods=2, freq="D"),
                          "target_value": np.array([1.0, 2.0])})
    directory = runs.run_dir(tmp_path, run_id)
    directory.mkdir(parents=True)
    with run_marker.hold(directory, command="test"):
        return scoring.round_entry(tmp_path, run_id, index=index, proba=np.ones((2, 1)), fit_units=index,
                                   part="task_select", output_kind="regression")


def test_a_refusal_in_scoring_stops_the_run_and_is_never_recorded(tmp_path):
    """A SchemaError (a metric refused on the output kind, analysis's MetricError) is a configuration or a bug: it
    is raised, never a failed round of a model that could not be scored, and nothing is written."""
    from riseup.models.io import runs

    scoring = _lent_scoring({"tracked": schema.SchemaError("'tracked' does not apply to a regression output")})
    with pytest.raises(schema.SchemaError, match="does not apply"):
        _round_entry(tmp_path, scoring, "fit-00000000000000aa")
    assert runs.read_metrics(runs.run_dir(tmp_path, "fit-00000000000000aa"), scoring=scoring.config()) is None


def test_only_a_value_undefined_on_the_data_fails_the_round(tmp_path):
    """One class only (UndefinedOnData) and the target's own function finding it undefined (a ValueError, the
    convention analysis counts undefined values by) fail the round with the reason; a tracked one's is recorded
    undefined."""
    one_class = _round_entry(tmp_path, _lent_scoring({"mae": schema.UndefinedOnData(
        "the rows hold one class only; a selection score needs people of both")}), "fit-00000000000000ab")
    assert one_class["status"] == "failed" and one_class["reason"].startswith("the rows hold one class only")
    undefined = _round_entry(tmp_path, _lent_scoring({"mae": ValueError("no rows to score")}),
                             "fit-00000000000000ac")
    assert undefined["status"] == "failed" and undefined["reason"] == "no rows to score"
    tracked = _round_entry(tmp_path, _lent_scoring({"tracked": ValueError("undefined here")}), "fit-00000000000000ad")
    assert tracked["status"] == "ok" and tracked["undefined"] == {"tracked": "undefined here"}
