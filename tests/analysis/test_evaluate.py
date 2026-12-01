"""Run outputs plus a truth become a results table -- and the dummy baseline's run end to end.

The last test is the first acceptance of the modelling path: *the
dummy baseline end to end -- pretrain, predict, a run directory, one metric
out of ``analysis/``*, through the runners. Everything above it tests one seam
of that chain with no torch.

The end-to-end test runs a model rather than hand-writing its table.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from riseup.analysis import evaluate
from riseup.analysis.io import results as results_io
from riseup.analysis.metrics import regression
from riseup.models import schema
from riseup.models.io import runs
from riseup.preprocessing.outcomes import splits

N_PARTICIPANTS = 40
N_WINDOWS = 10


def _spec() -> runs.RunSpec:
    return runs.RunSpec(
        verb="predict",
        model={"key": "dummy"},
        objective={"key": "forecast", "loss": "mse"},
        cohort="test",
        split_id=splits.split_id(strategy="hash", seed=1234, pretrain_select_fraction=0.15, pretrain_held_out_fraction=0.15),
        seed=1234,
        source={"run_id": "pretrain-0123456789abcdef", "split": "pretrain_held_out", "checkpoint": "artifact"},
    )


def _write(root, spec: runs.RunSpec, *, status: str) -> str:
    """A manifest in the run's directory, as a runner leaves it."""
    manifest = runs.start_manifest(spec=spec, command="test")
    if status != "running":
        manifest = runs.finish_manifest(manifest, status=status)
    run_id = manifest["run_id"]
    runs.write_manifest(runs.run_dir(root, run_id), manifest)
    return run_id


def _predictions(run_id: str, value: float = 0.0) -> pd.DataFrame:
    start = pd.Timestamp("2022-03-01")
    rows = [
        {
            "run_id": run_id,
            "participant_id": f"sub-{p:03d}",
            "window_start": start + pd.Timedelta(w, "D"),
            "window_end": start + pd.Timedelta(w + 7, "D"),
            "output": "surprise",
            "value": value,
        }
        for p in range(N_PARTICIPANTS)
        for w in range(N_WINDOWS)
    ]
    return pd.DataFrame(rows).astype(schema.PREDICTION_DTYPES)


def _truth(predictions: pd.DataFrame, *, scale: float = 1.0, seed: int = 0):
    rng = np.random.default_rng(seed)
    truth = predictions[["participant_id", "window_start", "window_end", "output"]].copy()
    truth["observed"] = rng.normal(0.0, scale, len(truth))
    return truth


# --- the clustered interval --------------------------------------------------


def test_the_interval_resamples_participants_not_rows():
    """🛑 The interval resamples participants, not rows.

    Windows within one person are not independent -- at ``step_size=1``
    consecutive windows share 86 % of their input -- so a row-level bootstrap
    produces an interval far narrower than the truth. Clustering on the
    participant must widen it.
    """
    rng = np.random.default_rng(0)
    # A strong per-participant offset: rows within a person are highly
    # correlated, which is exactly the case a row-level bootstrap gets wrong.
    offsets = rng.normal(0, 1.0, N_PARTICIPANTS)
    df = pd.DataFrame(
        {
            "participant_id": np.repeat([f"sub-{i:03d}" for i in range(N_PARTICIPANTS)], N_WINDOWS),
            "score": np.repeat(offsets, N_WINDOWS) + rng.normal(0, 0.05, N_PARTICIPANTS * N_WINDOWS),
        }
    )
    _, low, high = regression.clustered_interval(df, value_column="score", seed=0)

    rows = df["score"].to_numpy()
    naive = np.quantile([rng.choice(rows, len(rows)).mean() for _ in range(300)], [0.025, 0.975])
    assert (high - low) > (naive[1] - naive[0]) * 2


def test_a_single_cluster_reports_no_interval_rather_than_a_width_of_zero():
    """One cluster is not a sample of clusters; zero width would read as certainty."""
    df = pd.DataFrame({"participant_id": ["sub-001"] * 10, "score": np.arange(10.0)})
    estimate, low, high = regression.clustered_interval(df, value_column="score")
    assert np.isfinite(estimate)
    assert np.isnan(low) and np.isnan(high)


def test_skill_is_the_fraction_of_the_controls_error_removed():
    assert regression.skill(1.0, 4.0) == pytest.approx(0.75)
    assert regression.skill(4.0, 4.0) == pytest.approx(0.0)
    assert np.isnan(regression.skill(1.0, 0.0))


# --- evaluate ----------------------------------------------------------------


def test_a_metric_that_does_not_apply_to_the_output_kind_is_refused(tmp_path):
    """🛑 Refused, not coerced -- the shape of ``check_transform_applies``."""
    run_id = _write(tmp_path, _spec(), status="complete")
    predictions = _predictions(run_id)
    runs.write_predictions(tmp_path, run_id, predictions)
    with pytest.raises(schema.SchemaError, match="do not apply to output_kind"):
        evaluate.evaluate_run(
            tmp_path, run_id, _truth(predictions), output_kind="probability", metrics=("mse",)
        )


def test_the_truth_is_passed_in_and_never_stored(tmp_path):
    """Labels are joined, never stored.

    A predictions table that carried its own truth would freeze one labelling
    into an artifact ``analysis`` is supposed to re-score under three.
    """
    assert "observed" not in schema.PREDICTION_COLUMNS
    assert "label" not in schema.PREDICTION_COLUMNS


def test_scoring_a_mean_predictor_against_unit_noise_recovers_the_variance(tmp_path):
    """The dummy predicts the channel mean, so its MSE is the target's variance."""
    run_id = _write(tmp_path, _spec(), status="complete")
    predictions = _predictions(run_id, value=0.0)
    runs.write_predictions(tmp_path, run_id, predictions)

    results = evaluate.evaluate_run(
        tmp_path, run_id, _truth(predictions, scale=1.0), output_kind="error"
    )
    schema.assert_results(results)
    mse = results.loc[results["metric"] == "mse", "value"].iloc[0]
    assert mse == pytest.approx(1.0, abs=0.15)


def test_every_result_row_carries_its_interval_and_its_participant_count(tmp_path):
    run_id = _write(tmp_path, _spec(), status="complete")
    predictions = _predictions(run_id)
    runs.write_predictions(tmp_path, run_id, predictions)

    results = evaluate.evaluate_run(
        tmp_path, run_id, _truth(predictions), output_kind="error", metrics=("mse", "mae")
    )
    assert len(results) == 2
    assert results["n_participants"].eq(N_PARTICIPANTS).all()
    assert results["ci_low"].notna().all()
    assert (results["ci_low"] <= results["value"]).all()
    assert (results["value"] <= results["ci_high"]).all()


def test_an_unsupervised_run_records_its_labelling_as_none_not_as_a_null(tmp_path):
    """`labelling_id` is required; "none" is a value, a null would be a gap."""
    run_id = _write(tmp_path, _spec(), status="complete")
    predictions = _predictions(run_id)
    runs.write_predictions(tmp_path, run_id, predictions)
    results = evaluate.evaluate_run(tmp_path, run_id, _truth(predictions), output_kind="error")
    assert results["labelling_id"].eq("none").all()


def test_the_analysis_id_does_not_depend_on_the_order_runs_are_listed_in():
    """Comparing A with B is the same analysis as comparing B with A."""
    a = results_io.compute_analysis_id(
        run_ids=["predict-1111111111111111", "predict-2222222222222222"], labelling_id=None,
        metrics=["mse"],
    )
    b = results_io.compute_analysis_id(
        run_ids=["predict-2222222222222222", "predict-1111111111111111"], labelling_id=None,
        metrics=["mse"],
    )
    assert a == b


def test_results_round_trip_through_the_store(tmp_path):
    run_id = _write(tmp_path, _spec(), status="complete")
    predictions = _predictions(run_id)
    runs.write_predictions(tmp_path, run_id, predictions)
    results = evaluate.evaluate_run(tmp_path, run_id, _truth(predictions), output_kind="error")
    analysis_id = results["analysis_id"].iloc[0]
    results_io.write_results(tmp_path, analysis_id, results, manifest={"runs": [run_id]})
    pd.testing.assert_frame_equal(results, results_io.read_results(tmp_path, analysis_id))


def test_the_results_store_applies_no_floor_inside_the_perimeter(tmp_path):
    """The floor is an export step's. A stratum of five is written here and
    refused only where the export gate passes the floor."""
    run_id = _write(tmp_path, _spec(), status="complete")
    predictions = _predictions(run_id)
    runs.write_predictions(tmp_path, run_id, predictions.head(5 * N_WINDOWS))
    results = evaluate.evaluate_run(tmp_path, run_id, _truth(predictions), output_kind="error")
    assert results["n_participants"].eq(5).all()
    results_io.write_results(tmp_path, results["analysis_id"].iloc[0], results)
    with pytest.raises(schema.SchemaError, match="or fewer"):
        schema.assert_results(results, floor=schema.DISCLOSURE_FLOOR)


# --- the dummy baseline end to end --------------------------------------------


def test_the_dummy_baseline_runs_end_to_end(tmp_path):
    """🛑 The modelling path's first acceptance, in one test.

    pretrain -> predict -> a run directory -> one metric out of ``analysis/``,
    through the runners. The dummy is the right first model precisely because
    it needs no GPU, no weights, no approval and no labelling: it exercises
    every seam and nothing else.

    The truth handed to ``evaluate_run`` is zero for every window, so ``mae`` is
    the mean surprise with a participant-clustered interval -- the number the
    dummy-versus-model comparison is made of. What a truth *is* for an
    error-kind output beyond that is an open question, not settled here.
    """
    pytest.importorskip("torch")
    from riseup.run import predict as predict_runner
    from riseup.run import pretrain as pretrain_runner
    from tests.models import _helpers
    from tests.models.test_pretrain_runner import _argv

    root = _helpers.store(tmp_path / "store", n_participants=40, persons_per_shard=8, n_days=12)
    small = ["--window-len", "3", "--pretrain-select-fraction", "0.25", "--pretrain-held-out-fraction", "0.25", "--batch-size",
             "8", "--device", "cpu", "--norm-shards", "0",
             "--max-gap-days", "7", "--day-start-hour", "0"]

    # pretrain: the artifact, never reading a participant held out from pre-training.
    argv = ["--data-root", str(root), "--model", "dummy", "--objective", "forecast",
            *_helpers.FORECAST_FLAGS, "--max-steps", "4", "--val-every", "2",
            "--checkpoint-every", "2", *small]
    assert pretrain_runner.main(argv) == 0
    (source,) = runs.list_runs(root)
    assert runs.run_state(runs.run_dir(root, source)) == "complete"

    # predict: the held-out split, one row per window.
    assert predict_runner.main(["--data-root", str(root), "--run", source, "--split", "pretrain_held_out",
                                "--device", "cpu"]) == 0
    (run_id,) = [r for r in runs.list_runs(root) if r.startswith("predict-")]
    manifest = runs.read_manifest(runs.run_dir(root, run_id))
    assert manifest["status"] == "complete" and manifest["spec"]["source"]["run_id"] == source
    predictions = runs.read_predictions(root, run_id)
    assert len(predictions) > 0 and predictions["participant_id"].nunique() > 1

    # one metric out of analysis/, with its interval and its participant count.
    truth = predictions[["participant_id", "window_start", "window_end", "output"]].assign(observed=0.0)
    results = evaluate.evaluate_run(
        root, run_id, truth, output_kind=manifest["output_kind"], metrics=("mae",)
    )
    schema.assert_results(results)
    row = results.iloc[0]
    assert row["metric"] == "mae" and row["value"] == pytest.approx(predictions["value"].mean())
    assert row["n_participants"] == predictions["participant_id"].nunique()
    assert row["ci_low"] <= row["value"] <= row["ci_high"]
    analysis_id = results["analysis_id"].iloc[0]
    results_io.write_results(root, analysis_id, results, manifest={"runs": [run_id]})
    assert len(results_io.read_results(root, analysis_id)) == 1

    # 🛑 and a finished run is refused rather than silently redone.
    assert predict_runner.main(["--data-root", str(root), "--run", source, "--split", "pretrain_held_out"]) == 3
