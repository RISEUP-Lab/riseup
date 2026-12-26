"""An explanation pooled over rounds, as the experiment pools its scores (``models.explain.explanations``,
``riseup.run.explain``).

What it pins:

- **pooling** (synthetic losses): a pooled row's value is the mean of its rounds' values and its interval
  ``analysis.bootstrap.mean_of_rounds``' over their draws, its people and units the sums; pooled over one
  round, a row is that round's own reading, which is today's single-piece reading of it; a ``mean_abs`` and a
  coefficient row pool as the mean of their rounds'; a key lacking a round's row is refused, never pooled over fewer;
- **reproduction** refuses a unit-set mismatch either way, and measures the largest difference otherwise; a
  floor explained against another model's inputs is held to the units it explains; ``reproduced`` is ``true``
  only where every round was compared, ``false`` where a compared one fails, null otherwise;
- **the people sample** is everyone up to ``max_people``, else a seeded draw of that many, the same each time;
- **end to end**, on a ``nested_cv`` root (``inner: "cv"``) whose experiment kept its scoring models
  (``--keep-scoring-models``): the rung is explained by the models the experiment scored, each on its own
  part (``scoring_rounds``), every one reproducing its recorded predictions; each key holds its ``"all"`` row
  and one row per round; ``metrics.json``'s mean over rounds is the experiment's own value for the rung; the
  people sample bounds the local attributions; the dry run's record names the explanandum, the pieces, the
  sample and whether the control's scoring models are kept;
- **the control**, explained the same way (``--control``): its scoring rounds, scored on the shuffled labels it
  was fitted on (its baseline the experiment's score for it), its
  name in the identity and the manifest; refused where the rung has none, where its scoring models were not
  kept, and where the record's inputs for it differ from the rung's;
- **refusals**: a pooled reading with a round whose baseline score is undefined, as each round's score is read
  whichever methods run, and at planning where a round's people hold one class; attribution rows above the ceiling,
  naming ``--max-people``;
- **the contract**: an explanation written under an earlier contract has another id, so it is never read back
  as complete.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import shutil

import numpy as np
import pandas as pd
import pytest

from riseup import experiments
from riseup.analysis import bootstrap
from riseup.models.explain import explanations
from riseup.models import experiment as ex
from riseup.models import kept as kept_mod
from riseup.models.schema import SchemaError
from riseup.models.explain import ExplainRefused, permutation, tables
from tests.models import _kept_root as kr

pytest.importorskip("shap")

# --- pooling, on synthetic losses ------------------------------------------------------------------


class _Scorer:
    """What pooling reads of a round's lent scorer."""

    def __init__(self, varies: bool = True) -> None:
        self.varies, self.alpha = varies, 0.05

    @staticmethod
    def interval(draws: np.ndarray) -> tuple[float, float]:
        return bootstrap.percentile_interval(draws, 0.05)


def _losses(rng: np.random.Generator, names: list[str], shift: float, n_draws: int = 200) -> permutation.Losses:
    point = rng.normal(shift, 0.01, size=(len(names), 10))
    draws = rng.normal(shift, 0.05, size=(len(names), 10, n_draws))
    return permutation.Losses(names=names, point=point, draws=draws, baseline=0.8)


def _reading(label: str, part: int | None, losses: permutation.Losses, *, n_people: int,
             varies: bool = True) -> explanations._Reading:
    reading = explanations._Reading(label=label, part=part, n_units=3 * n_people, n_people=n_people)
    reading.losses = [("input", losses)]
    reading.scorer = _Scorer(varies)
    summary = permutation.summarise(losses, interval=reading.scorer.interval)
    reading.importance = [summary.assign(method="permutation", kind="input", output="case",
                                         statistic="loss_of_score", round=label, scale="auroc",
                                         n_people=n_people, n_units=3 * n_people)]
    return reading


def test_a_pooled_row_is_the_mean_of_its_rounds_with_mean_of_rounds_interval():
    rng = np.random.default_rng(0)
    names = ["steps__mean", "hr__mean"]
    readings = [_reading(str(k), k, _losses(rng, names, 0.1 * (k + 1)), n_people=10 + k) for k in range(3)]
    [pooled] = explanations._pooled_importance(readings, pool=bootstrap.mean_of_rounds, metric="auroc")
    for i, name in enumerate(names):
        row = pooled.set_index("input").loc[name]
        rounds = [r.losses[0][1] for r in readings]
        expected = bootstrap.mean_of_rounds([float(l.point[i].mean()) for l in rounds],
                                            [l.draws[i].mean(axis=0) for l in rounds], [True] * 3, 0.05)
        assert (row["value"], row["ci_low"], row["ci_high"]) == expected
        assert row["value"] == pytest.approx(np.mean([float(l.point[i].mean()) for l in rounds]), abs=1e-15)
        assert (row["n_people"], row["n_units"], row["round"]) == (33, 99, tables.ROUND_ALL)
    table = pd.concat([f for r in readings for f in r.importance] + [pooled], ignore_index=True)[
        tables.IMPORTANCE_COLUMNS].astype(tables.IMPORTANCE_DTYPES)
    tables.assert_importance(table)


def test_pooled_over_one_round_a_row_is_that_rounds_own_single_piece_reading():
    losses = _losses(np.random.default_rng(1), ["steps__mean"], 0.2)
    [pooled] = explanations._pooled_importance([_reading("0", 0, losses, n_people=12)],
                                               pool=bootstrap.mean_of_rounds, metric="auroc")
    single = permutation.summarise(losses, interval=_Scorer.interval).iloc[0]
    row = pooled.iloc[0]
    assert row["value"] == pytest.approx(single["value"], abs=1e-15)
    assert (row["ci_low"], row["ci_high"]) == (single["ci_low"], single["ci_high"])


def test_no_interval_where_no_round_varies():
    rng = np.random.default_rng(2)
    readings = [_reading(str(k), k, _losses(rng, ["x"], 0.1), n_people=1, varies=False) for k in range(2)]
    [pooled] = explanations._pooled_importance(readings, pool=bootstrap.mean_of_rounds, metric="auroc")
    assert np.isnan(pooled["ci_low"]).all() and np.isfinite(pooled["value"]).all()


def test_attribution_and_coefficient_rows_pool_as_their_rounds_mean():
    readings = []
    for k, value in enumerate((0.2, 0.4, 0.9)):
        reading = explanations._Reading(label=str(k), part=k, n_units=6, n_people=2)
        reading.importance = [pd.DataFrame([
            {"method": "shap", "kind": "input", "input": "x", "output": "case", "statistic": "mean_abs",
             "round": str(k), "scale": "log_odds", "value": value, "ci_low": np.nan, "ci_high": np.nan,
             "n_people": 2, "n_units": 6},
            {"method": "linear", "kind": "input", "input": "x", "output": "case", "statistic": "coefficient",
             "round": str(k), "scale": tables.COEFFICIENT_SCALE, "value": -value, "ci_low": np.nan,
             "ci_high": np.nan, "n_people": 2, "n_units": 6}])]
        readings.append(reading)
    [pooled] = explanations._pooled_importance(readings, pool=bootstrap.mean_of_rounds, metric=None)
    pooled = pooled.set_index("method")
    assert pooled.loc["shap", "value"] == pytest.approx(0.5) and pooled.loc["linear", "value"] == pytest.approx(-0.5)
    assert (pooled["round"] == tables.ROUND_ALL).all() and (pooled["n_people"] == 6).all()


def test_a_pooled_key_lacking_a_rounds_row_is_refused_naming_it():
    readings = []
    for k in range(3):
        reading = explanations._Reading(label=str(k), part=k, n_units=6, n_people=2)
        inputs = ["x", "y"] if k != 1 else ["x"]  # round 1 holds no row of y
        reading.importance = [pd.DataFrame([
            {"method": "shap", "kind": "input", "input": name, "output": "case", "statistic": "mean_abs",
             "round": str(k), "scale": "log_odds", "value": 0.1, "ci_low": np.nan, "ci_high": np.nan,
             "n_people": 2, "n_units": 6} for name in inputs])]
        readings.append(reading)
    with pytest.raises(ExplainRefused, match=r"1 attribution or coefficient key\(s\) lack.*'y'.*lacks round\(s\) "
                                             r"\['1'\]"):
        explanations._pooled_importance(readings, pool=bootstrap.mean_of_rounds, metric=None)
    rng = np.random.default_rng(3)
    permuted = [_reading(str(k), k, _losses(rng, ["x", "y"] if k != 2 else ["x"], 0.1), n_people=4)
                for k in range(3)]
    with pytest.raises(ExplainRefused, match=r"1 permutation input\(s\) or group\(s\) lack.*'y'.*\['2'\]"):
        explanations._pooled_importance(permuted, pool=bootstrap.mean_of_rounds, metric="auroc")


# --- reproduction and the sample -------------------------------------------------------------------


def _predictions(pids: list[str], values: list[float]) -> pd.DataFrame:
    start = pd.Timestamp("2031-01-05")
    return pd.DataFrame({"run_id": "r", "participant_id": pids, "window_start": start,
                         "window_end": start + pd.Timedelta(7, "D"), "output": "case", "value": values}).astype(
        {"participant_id": "string", "output": "string", "window_start": "datetime64[ns]",
         "window_end": "datetime64[ns]"})


def test_reproduction_measures_the_largest_difference_and_refuses_another_unit_set():
    recorded = _predictions(["p1", "p2", "p3"], [0.1, 0.5, 0.9])
    assert explanations.reproduction_error(_predictions(["p1", "p2", "p3"], [0.1, 0.5 + 2e-7, 0.9]),
                                           recorded) == pytest.approx(2e-7)
    with pytest.raises(ExplainRefused, match="1 it made that are not explained"):
        explanations.reproduction_error(_predictions(["p1", "p2"], [0.1, 0.5]), recorded)
    with pytest.raises(ExplainRefused, match="1 prediction"):
        explanations.reproduction_error(_predictions(["p1", "p2", "p3", "p4"], [0.1, 0.5, 0.9, 0.2]), recorded)
    # A floor explained against another model's inputs: held to the units it explains.
    assert explanations.reproduction_error(_predictions(["p1", "p2"], [0.1, 0.5]), recorded,
                                           within_recorded=True) == 0.0


def test_reproduced_is_true_only_where_every_round_was_compared():
    import types

    def readings(*errors):
        out = []
        for k, error in enumerate(errors):
            reading = explanations._Reading(label=str(k), part=k, n_units=2, n_people=1)
            reading.reproduction = error
            out.append(reading)
        return out

    scored = types.SimpleNamespace(reproducible=True)
    assert explanations._reproduced(scored, readings(0.0, 1e-7, 0.0)) is True
    assert explanations._reproduced(scored, readings(0.0, None, 0.0)) is None  # one round not compared
    assert explanations._reproduced(scored, readings(None, None)) is None
    assert explanations._reproduced(scored, readings(0.0, None, 1e-2)) is False  # a compared round that fails
    assert explanations._reproduced(types.SimpleNamespace(reproducible=False), readings(0.0)) is None


def test_the_sample_is_everyone_up_to_max_people_else_a_seeded_draw():
    units = pd.DataFrame({"participant_id": [f"p{i:02d}" for i in range(30) for _ in range(2)]})
    assert len(explanations.sample_people(units, max_people=30, seed=0, part=None)) == 30
    drawn = explanations.sample_people(units, max_people=7, seed=0, part=1)
    assert len(drawn) == 7 and list(drawn) == sorted(drawn)
    assert drawn == explanations.sample_people(units, max_people=7, seed=0, part=1)
    assert drawn != explanations.sample_people(units, max_people=7, seed=0, part=2)


# --- end to end, on a nested_cv root that kept its scoring models -----------------------------------

RUNGS = {
    "logreg": {"model": "logreg", "sources": [kr.FEATURES]},
    "logreg_permuted": {"model": "logreg", "sources": [kr.FEATURES], "permute_targets": "persons",
                        "seeds": [0, 1]},
    "prior": {"model": "dummy_prior", "sources": []},
}


@dataclasses.dataclass(frozen=True)
class Nested:
    root: pathlib.Path
    analysis_id: str
    record: dict
    results: pd.DataFrame


@pytest.fixture(scope="module")
def nested(tmp_path_factory) -> Nested:
    directory = tmp_path_factory.mktemp("explain-pooled")
    root = kr.write_root(directory / "root", seed=0)
    kr.build_features(root)
    ran = experiments.run(root, kr.spec(directory / "specs", "nested_cv", "cv", rungs=RUNGS), progress=False,
                          options=ex.ExperimentOptions(keep_scoring_models=True))
    from riseup.analysis.io import results

    analysis_id = ran.scored["analysis_id"]
    return Nested(root, analysis_id, results.read_record(root, analysis_id),
                  results.read_results(root, analysis_id, validate=False))


def _explain(root: pathlib.Path, *argv) -> int:
    from riseup.run import explain as runner

    try:
        code = runner.main(["--data-root", str(root), "--no-figures", *[str(a) for a in argv]])
    except SystemExit as stop:
        return stop.code if isinstance(stop.code, int) else 1
    return 0 if code is None else code


def _run_dir(root: pathlib.Path, before: set[str]) -> pathlib.Path:
    [added] = sorted({p.name for p in (root / "runs").glob("explain-*")} - before)
    return root / "runs" / added


def _explained(nested: Nested, *argv) -> pathlib.Path:
    before = {p.name for p in (nested.root / "runs").glob("explain-*")}
    assert _explain(nested.root, "--kept", f"{nested.analysis_id}/logreg", "--n-draws", 50, *argv) == 0
    return _run_dir(nested.root, before)


@pytest.fixture(scope="module")
def pooled(nested) -> pathlib.Path:
    return _explained(nested)


def _manifest(run: pathlib.Path) -> dict:
    return json.loads((run / "manifest.json").read_text(encoding="utf-8"))


def test_the_rung_is_explained_by_the_models_the_experiment_scored_each_reproducing(nested, pooled):
    from riseup.run import explain as runner

    manifest = _manifest(pooled)
    assert manifest["explanandum"] == "scoring_rounds" and manifest["in_sample"] is False
    assert manifest["contract"] == explanations.CONTRACT and manifest["control"] is None
    scoring = runner.scoring_rounds_for(nested.record, "logreg")
    assert sorted(scoring) == list(range(kr.N_PARTS))
    assert [(p["part"], p["round"]) for p in manifest["pieces"]] == sorted(scoring.items())
    assert all(p["weights_sha256"] and p["model_fitted_again"] is False for p in manifest["pieces"])
    assert manifest["reproduced"] is True
    assert manifest["checks"]["reproduction_max_error"] <= explanations.TABLE_REPRODUCTION_TOLERANCE
    assert set(manifest["checks"]["rounds"]) == {str(k) for k in range(kr.N_PARTS)}
    assert manifest["sample"] == {"max_people": explanations.DEFAULT_MAX_PEOPLE,
                                  "n_people": {str(p["part"]): p["n_people"] for p in manifest["pieces"]}}
    effects = pd.read_parquet(pooled / "effects.parquet")
    tables.assert_effects(effects)
    assert set(effects["round"]) == {tables.ROUND_ALL} | {str(k) for k in range(kr.N_PARTS)}


def test_each_key_holds_its_pooled_row_and_one_row_per_round_and_pools_as_their_mean(pooled):
    importance = pd.read_parquet(pooled / "importance.parquet")
    tables.assert_importance(importance)
    base = [c for c in tables.IMPORTANCE_KEY if c != "round"]
    for key, rows in importance.groupby(base):
        assert sorted(rows["round"]) == sorted([tables.ROUND_ALL] + [str(k) for k in range(kr.N_PARTS)]), key
        rounds = rows.loc[rows["round"] != tables.ROUND_ALL]
        headline = rows.loc[rows["round"] == tables.ROUND_ALL].iloc[0]
        assert headline["value"] == pytest.approx(rounds["value"].mean(), abs=1e-12), key
        assert headline["n_units"] == rounds["n_units"].sum(), key
    permuted = importance.loc[(importance["method"] == "permutation") & (importance["round"] == tables.ROUND_ALL)]
    assert permuted.loc[permuted["kind"] == "input"].set_index("input")["value"].idxmax() == "steps__mean"


def test_the_mean_over_rounds_is_the_experiments_own_value_for_the_rung(nested, pooled):
    metrics = json.loads((pooled / "metrics.json").read_text(encoding="utf-8"))
    assert set(metrics["rounds"]) == {str(k) for k in range(kr.N_PARTS)}
    assert metrics["value"] == pytest.approx(np.mean([r["value"] for r in metrics["rounds"].values()]), abs=1e-12)
    results = nested.results
    own = results.loc[(results["rung"] == "logreg") & (results["fold"] == "all") & (results["stratum"] == "all")
                      & (results["analysis"] == "unmatched") & (results["metric"] == "auroc"), "value"]
    assert metrics["value"] == pytest.approx(float(own.iloc[0]), abs=1e-9)
    for part, body in metrics["rounds"].items():
        fold = results.loc[(results["rung"] == "logreg") & (results["fold"] == part) & (results["stratum"] == "all")
                           & (results["analysis"] == "unmatched") & (results["metric"] == "auroc"), "value"]
        assert body["value"] == pytest.approx(float(fold.iloc[0]), abs=1e-9), part


def test_the_score_line_gives_the_interval_across_the_parts_the_results_tab_gives_the_rung(nested, capsys):
    """The rung's interval across the parts as the Results tab reads it: none on this root, whose every part the
    rung ranks perfectly (AUROC 1 in each, so no interval of no width is shown, here or there); where the rounds'
    scores differ, Nadeau and Bengio's corrected interval of them, at the manifest's level."""
    from riseup.analysis import bootstrap
    from riseup.experiments import results as experiment_results
    from riseup.models.io import runs
    from riseup.run import explain as runner

    capsys.readouterr()
    run = _explained(nested, "--methods", "permutation", "--n-draws", 40)
    out = capsys.readouterr().out
    manifest, metrics = _manifest(run), json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    assert set(metrics) == {*runs.EXPLAIN_METRICS_FIELDS, "rounds"}  # nothing stored: the interval is read
    results = nested.results
    corrected = experiment_results.corrected_intervals(
        results, by=["rung", "task_set", "stratum", "analysis", "metric"], round_column="fold", pooled="all",
        alpha=experiment_results.record_level(nested.record))
    own = corrected.loc[(corrected["rung"] == "logreg") & (corrected["stratum"] == "all")
                        & (corrected["analysis"] == "unmatched") & (corrected["metric"] == "auroc")].iloc[0]
    assert {body["value"] for body in metrics["rounds"].values()} == {1.0}  # the root's premise
    assert np.isnan(own["t_low"]) and np.isnan(own["t_high"])  # the rung's own, on Results: none
    assert runner.score_across_parts(manifest, metrics) is None and "across the parts :" not in out
    rounds = {part: {**body, "value": 1.0 - 0.01 * int(part)} for part, body in metrics["rounds"].items()}
    differing = {**metrics, "rounds": rounds}
    low, high = runner.score_across_parts(manifest, differing)
    expected = bootstrap.corrected_t_interval([body["value"] for body in rounds.values()],
                                              experiment_results.record_level(manifest))
    assert (low, high) == pytest.approx(expected, abs=1e-12) and low < high
    single = {**manifest, "pieces": manifest["pieces"][:1]}
    chosen = {**manifest, "explanandum": "select_rounds"}
    assert runner.score_across_parts(single, differing) is None and runner.score_across_parts(chosen, differing) is None


def test_the_people_sample_bounds_the_local_attributions(nested):
    run = _explained(nested, "--max-people", 3, "--methods", "linear")
    manifest = _manifest(run)
    assert all(n <= 3 for n in manifest["sample"]["n_people"].values())
    attributions = pd.read_parquet(run / "attributions.parquet")
    assert attributions["participant_id"].nunique() == sum(manifest["sample"]["n_people"].values())
    importance = pd.read_parquet(run / "importance.parquet")
    attributed = importance.loc[(importance["statistic"] == "mean_abs") & (importance["round"] != "all")]
    assert set(attributed["n_people"]) <= {1, 2, 3}
    coefficients = importance.loc[(importance["statistic"] == "coefficient") & (importance["round"] != "all")]
    assert set(coefficients["n_people"]) == {p["n_people"] for p in manifest["pieces"]}


def test_the_dry_runs_record_names_the_explanandum_the_pieces_and_the_sample(nested, capsys):
    from riseup.run import _entry
    from riseup.run import explain as runner

    planned = runner.plan_reference(nested.root, f"{nested.analysis_id}/logreg", max_people=4)
    record = runner.plan_record(planned)
    assert record["explanandum"] == "scoring_rounds" and record["control"] is None
    assert record["control_kept"] is True and record["n_outer_rounds"] == kr.N_PARTS
    assert [p["part"] for p in record["pieces"]] == list(range(kr.N_PARTS))
    assert set(record["pieces"][0]) == {"round", "part", "n_units", "n_people"}
    assert record["sample"]["max_people"] == 4 and all(n <= 4 for n in record["sample"]["n_people"].values())
    assert {"n_pieces", "n_sampled_units", "n_sampled_people"} <= set(record["estimate"])
    assert _explain(nested.root, "--kept", f"{nested.analysis_id}/logreg", "--dry-run") == 0
    out = capsys.readouterr().out
    assert "scoring_rounds" in out and "control kept     : yes" in out and "sample" in out
    assert f"(ceiling {explanations.DEFAULT_MAX_ATTRIBUTION_ROWS:,}); memory ~" in out  # stated, about 0.5 GB per 1e6
    assert explanations.DEFAULT_MAX_ATTRIBUTION_ROWS * explanations.ATTRIBUTION_GB_PER_MILLION_ROWS / 1e6 <= 4.0
    # ALE reads each round's inputs twice more when pooled, once more for a single piece; the price line says so.
    assert planned.reads_per_piece() == 3 and "read up to 3 times per round" in out
    assert runner.plan_reference(nested.root, f"{nested.analysis_id}/logreg", subset="all").reads_per_piece() == 2
    assert runner.plan_reference(nested.root, f"{nested.analysis_id}/logreg",
                                 methods=["permutation"]).reads_per_piece() == 1
    assert _explain(nested.root, "--kept", f"{nested.analysis_id}/logreg", "--methods", "permutation",
                    "--dry-run") == 0
    assert "times per round" not in capsys.readouterr().out
    del _entry


def test_a_read_over_the_budget_at_run_time_exits_2_and_another_refusal_1(nested, monkeypatch, capsys):
    from riseup.preprocessing.io import budget

    for raised, code, words in ((budget.OverBudget("this read is over the byte budget"), 2, "over the byte budget"),
                                (ValueError("predictions that are not finite"), 1, "REFUSED: predictions")):
        def refuse(*args, error=raised, **kwargs):
            raise error

        with monkeypatch.context() as patch:
            patch.setattr(explanations, "run", refuse)
            assert _explain(nested.root, "--kept", f"{nested.analysis_id}/logreg", "--methods", "linear",
                            "--overwrite") == code
        assert words in capsys.readouterr().err


def test_the_scoring_time_is_one_timed_call_of_the_lent_scorer_times_the_calls(nested):
    from riseup.run import explain as runner

    planned = runner.plan_reference(nested.root, f"{nested.analysis_id}/logreg", n_draws=10)
    seen, streams = [], []

    class Fake:
        def __call__(self, rows):
            seen.append(rows)
            return {"score": 0.5}

    def score_for(stream):
        streams.append(stream)
        return Fake()

    ticks = iter([100.0, 100.25])
    seconds = runner.scoring_seconds(planned, score_for=score_for, clock=lambda: next(ticks))
    largest = max(planned.pieces, key=lambda p: len(p.units))
    assert streams == [largest.part] and len(seen) == 1  # one call, on the largest round's units
    assert len(seen[0]) == len(largest.units) and set(seen[0]["participant_id"]) == set(
        largest.units["participant_id"])
    calls = planned.estimate()["n_predictions"]
    total = sum(len(p.units) for p in planned.pieces)
    assert seconds == pytest.approx(0.25 * calls * total / len(largest.units))
    record = runner.plan_record(planned, metric_seconds=seconds)
    assert record["estimate"]["metric_seconds"] == pytest.approx(seconds)
    assert runner.plan_record(planned)["estimate"]["metric_seconds"] > 0  # timed with the lent scorer itself
    without = runner.plan_reference(nested.root, f"{nested.analysis_id}/logreg", methods=["linear"])
    assert runner.scoring_seconds(without, score_for=score_for) is None
    assert runner.plan_record(without)["estimate"]["metric_seconds"] is None


def test_permutation_calls_the_scorer_as_often_as_the_plan_counts(nested):
    from riseup.run import explain as runner

    planned = runner.plan_reference(nested.root, f"{nested.analysis_id}/logreg", methods=["permutation"], n_draws=5,
                                    seed=11)
    lent = runner.lent_score_for(planned)
    counters = []

    class Counting:
        """The lent scorer, counting its calls (what the plan's estimate counts)."""

        def __init__(self, scorer) -> None:
            self.scorer, self.n = scorer, 0
            counters.append(self)

        def __call__(self, rows):
            self.n += 1
            return self.scorer(rows)

        def __getattr__(self, name):
            return getattr(self.scorer, name)

    explanations.run(planned, score_for=lambda stream: Counting(lent(stream)), pool=runner.lent_pool(),
                     progress=False, overwrite=True)
    estimate = planned.estimate()
    assert [c.n for c in counters] == [estimate["n_predictions"]] * len(planned.pieces)
    assert estimate["n_metric_evaluations"] == estimate["n_predictions"] * (1 + 5) * len(planned.pieces)


def test_the_control_is_explained_the_same_way_on_the_shuffled_labels_it_was_fitted_on(nested):
    from riseup.run import explain as runner

    run = _explained(nested, "--control", "--methods", "permutation")
    manifest = _manifest(run)
    twin = "logreg_permuted@seed0"
    assert manifest["control"] == twin and manifest["source"]["control"] == twin
    assert manifest["spec"]["source"]["control"] == twin
    assert manifest["explanandum"] == "scoring_rounds" and manifest["reproduced"] is True
    assert [p["round"] for p in manifest["pieces"]] == [r for _, r in sorted(
        runner.scoring_rounds_for(nested.record, twin).items())]
    rung = _manifest(_explained(nested, "--methods", "permutation"))
    assert rung["spec"]["labelling_id"] == manifest["spec"]["labelling_id"]
    assert rung["run_id"] != manifest["run_id"]
    # Its baseline is the experiment's score for the control, pooled and round by round, as a rung's is: the labels it
    # was fitted on, drawn again as the experiment drew them.
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    results = nested.results
    mine = results.loc[(results["rung"] == twin) & (results["stratum"] == "all")
                       & (results["analysis"] == "unmatched") & (results["metric"] == "auroc")].set_index("fold")
    assert metrics["value"] == pytest.approx(float(mine.loc["all", "value"]), abs=1e-9)
    for part, body in metrics["rounds"].items():
        assert body["value"] == pytest.approx(float(mine.loc[part, "value"]), abs=1e-9), part
    true = json.loads((_run_dir_of(nested, rung["run_id"]) / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["value"] != pytest.approx(true["value"], abs=1e-9)  # not the true labels' score


def _run_dir_of(nested: Nested, run_id: str) -> pathlib.Path:
    return nested.root / "runs" / run_id


def test_a_control_whose_labels_cannot_be_drawn_again_is_refused(nested, monkeypatch):
    from riseup.models.io import runs
    from riseup.run import explain as runner

    read = runs.read_manifest

    def recorded(scheme=None, seed=None, permute=True):
        def reader(directory, **kw):
            manifest = read(directory, **kw)
            if manifest is None or "spec" not in manifest:
                return manifest
            spec = dict(manifest["spec"])
            if scheme is not None:
                spec["permute_scheme"] = scheme
            if seed is not None and str(directory).endswith(seed[0]):
                spec["seed"] = seed[1]
            if not permute:
                spec.pop("permute_targets", None)
            return {**manifest, "spec": spec}
        return reader

    rounds = runner.scoring_rounds_for(nested.record, "logreg_permuted@seed0")
    cases = [(recorded(scheme="earlier_scheme"), "scheme 'earlier_scheme'"),
             (recorded(seed=(rounds[1], 7)), "different draws"),
             (recorded(permute=False), "not a permutation control's")]
    for reader, words in cases:
        with monkeypatch.context() as patch:
            patch.setattr(runs, "read_manifest", reader)
            with pytest.raises(ExplainRefused, match=words):
                runner.plan_reference(nested.root, f"{nested.analysis_id}/logreg", control=True)


def test_a_failed_control_names_no_round_and_a_rung_with_seeds_finds_its_control():
    from riseup.run import explain as runner

    failed = {"spec": {"protocol": "single_split"},
              "runs": {"logreg_permuted": [{"outer": 0, "run_id": None, "state": "failed",
                                            "rounds": {"select": ["a"], "refit": None}}]}}
    assert runner.control_rounds_for(failed, "logreg_permuted") is None  # not the round "None"
    replicated = {"controls": {"logreg_permuted": {"originals": ["logreg@seed0", "logreg@seed1"],
                                                   "rungs": ["logreg_permuted@seed0", "logreg_permuted@seed1"]}}}
    assert runner.control_of(replicated, "logreg") == "logreg_permuted@seed0"
    assert runner.control_of(replicated, "logreg@seed1") == "logreg_permuted@seed0"
    assert runner.control_of(replicated, "prior") is None


def test_the_control_is_refused_where_it_cannot_be_explained(nested, monkeypatch, capsys):
    from riseup.run import explain as runner

    assert _explain(nested.root, "--kept", f"{nested.analysis_id}/prior", "--control") == 1
    assert "no permutation control" in capsys.readouterr().err
    record = json.loads(json.dumps(nested.record))
    record["inputs"]["logreg_permuted@seed0"] = []
    with monkeypatch.context() as patch:
        patch.setattr(runner, "_experiment_of", lambda *a, **k: record)
        with pytest.raises(ExplainRefused, match="inputs for control"):
            runner.plan_reference(nested.root, f"{nested.analysis_id}/logreg", control=True)
    unscored = json.loads(json.dumps(nested.record))
    for entry in unscored["runs"]["logreg_permuted@seed0"]:
        entry["rounds"] = {**(entry.get("rounds") or {}), "refit": None}  # every fit failed
    with monkeypatch.context() as patch:
        patch.setattr(runner, "_experiment_of", lambda *a, **k: unscored)
        with pytest.raises(ExplainRefused, match="no scored round"):
            runner.plan_reference(nested.root, f"{nested.analysis_id}/logreg", control=True)
        assert runner.plan_record(runner.plan_reference(
            nested.root, f"{nested.analysis_id}/logreg"))["control_kept"] is False  # the rung itself still plans
    refit = runner.scoring_rounds_for(nested.record, "logreg_permuted@seed0")[1]
    model = kept_mod.model_dir(nested.root, refit)
    aside = model.with_name("model-aside")
    shutil.move(model, aside)
    try:
        with pytest.raises(ExplainRefused, match="--keep-scoring-models"):
            runner.plan_reference(nested.root, f"{nested.analysis_id}/logreg", control=True)
        assert runner.plan_record(runner.plan_reference(
            nested.root, f"{nested.analysis_id}/logreg"))["control_kept"] is False
    finally:
        shutil.move(aside, model)


def test_a_pooled_reading_with_a_round_whose_baseline_is_undefined_is_refused(nested):
    from riseup.run import explain as runner

    planned = runner.plan_reference(nested.root, f"{nested.analysis_id}/logreg", methods=["permutation"],
                                    n_draws=10, seed=3)
    lent = runner.lent_score_for(planned)

    def score_for(stream):
        scorer = lent(stream)
        if stream == 1:
            real = scorer.reading
            scorer.reading = lambda rows: (float("nan"), *real(rows)[1:])
        return scorer

    with pytest.raises(ExplainRefused, match="outer round 1's baseline score"):
        explanations.run(planned, score_for=score_for, pool=runner.lent_pool(), progress=False)


def test_the_undefined_baseline_refuses_whichever_methods_run(nested):
    from riseup.run import explain as runner

    planned = runner.plan_reference(nested.root, f"{nested.analysis_id}/logreg", methods=["linear"], n_draws=10,
                                    seed=3)
    assert "permutation" not in planned.methods
    lent = runner.lent_score_for(planned)

    def score_for(stream):
        scorer = lent(stream)
        if stream == 2:
            real = scorer.reading
            scorer.reading = lambda rows: (float("nan"), *real(rows)[1:])
        return scorer

    with pytest.raises(ExplainRefused, match="outer round 2's baseline score"):
        explanations.run(planned, score_for=score_for, pool=runner.lent_pool(), progress=False)


def test_a_round_whose_people_hold_one_class_is_refused_at_planning(nested, monkeypatch):
    from riseup.models.tasks import support
    from riseup.run import explain as runner

    real = support.build_task

    def one_class(*args, **kwargs):
        built = real(*args, **kwargs)
        units = built.units.copy()
        units.loc[(units["outer_fold"] == 1).fillna(False).to_numpy(dtype=bool), "target"] = kr.POSITIVE
        return dataclasses.replace(built, units=units)

    monkeypatch.setattr(support, "build_task", one_class)
    for methods in (["linear"], ["permutation"]):  # whichever methods run, the score of each round is read
        with pytest.raises(ExplainRefused, match=rf"1 outer round\(s\) is undefined.*outer round 1 "
                                                 rf"\(.*\): \['{kr.POSITIVE}'\]"):
            runner.plan_reference(nested.root, f"{nested.analysis_id}/logreg", methods=methods, n_draws=10)
    assert _explain(nested.root, "--kept", f"{nested.analysis_id}/logreg", "--dry-run") == 1  # refused, exit 1


@pytest.mark.parametrize(("fitted_again", "cause"), [(False, "the inputs are not the ones it was scored on"),
                                                     (True, "second fit of the same rows and seed")])
def test_a_table_model_that_does_not_reproduce_is_refused_naming_the_cause(nested, monkeypatch, fitted_again, cause):
    from riseup.run import explain as runner

    planned = runner.plan_reference(nested.root, f"{nested.analysis_id}/logreg", methods=["linear"], seed=7)
    planned = dataclasses.replace(planned, pieces=tuple(dataclasses.replace(p, model_fitted_again=fitted_again)
                                                        for p in planned.pieces))
    monkeypatch.setattr(explanations, "reproduction_error", lambda *a, **k: 1e-3)
    with pytest.raises(ExplainRefused, match=f"up to 0.001 away.*{cause}"):
        explanations.run(planned, progress=False)


def test_attribution_rows_above_the_ceiling_are_refused_naming_max_people(nested):
    from riseup.models import apply as apply_mod
    from riseup.run import explain as runner

    found = kept_mod.resolve(f"{nested.analysis_id}/logreg", target_root=nested.root)
    scoring = runner.scoring_for(found, nested.record, apply_mod.kept_task(found), n_draws=10, seed=0)
    with pytest.raises(ValueError, match="--max-people"):
        explanations.plan(nested.root, found, methods=["linear"], scoring=scoring,
                          scoring_rounds=runner.scoring_rounds_for(nested.record, "logreg"), max_attribution_rows=1)


def test_an_explanation_under_an_earlier_contract_is_never_read_back_as_complete(nested, monkeypatch):
    from riseup.run import explain as runner

    asked = dict(methods=["linear"], seed=5)
    with monkeypatch.context() as patch:
        patch.setattr(explanations, "CONTRACT", 1)
        earlier = runner.plan_reference(nested.root, f"{nested.analysis_id}/logreg", **asked)
        written = explanations.run(earlier, progress=False)
        assert written.state == "explained"
    current = runner.plan_reference(nested.root, f"{nested.analysis_id}/logreg", **asked)
    assert current.run_id != earlier.run_id and current.state == "absent"
    assert current.spec.data["contract"] == explanations.CONTRACT == 3


# --- a run stopped part-way, resumed --------------------------------------------------------------


def _run_files(run: pathlib.Path) -> dict[str, bytes]:
    """The run's tables and score, byte for byte: everything but its manifest (which holds times) and its marker."""
    return {p.relative_to(run).as_posix(): p.read_bytes() for p in sorted(run.rglob("*"))
            if p.is_file() and p.name not in ("manifest.json", "_RUNNING.json")}


#: The manifest's fields that say when and how long a run ran, which two runs of one explanation never share.
_WHEN = ("created_utc", "finished_utc", "seconds", "command")


@pytest.mark.parametrize("stop", [RuntimeError("the machine went down"), SystemExit(143)],
                         ids=["a_crash", "a_stop"])
def test_a_run_stopped_after_a_round_resumes_there_and_writes_what_an_unstopped_run_writes(nested, monkeypatch, stop):
    """The marker and a running manifest come before the first round, each round's rows are kept as it completes,
    and the same call without ``overwrite`` explains only the rounds not finished: the rounds before the stop are
    not read again, and the files are byte for byte those of a run never stopped."""
    from riseup.experiments import readers
    from riseup.models.io import runs
    from riseup.run import explain as runner

    planned = runner.plan_reference(nested.root, f"{nested.analysis_id}/logreg",
                                    methods=["permutation", "linear", "ale"], n_draws=20, seed=5)
    labels = [planned.label(p) for p in planned.pieces]
    assert len(labels) >= 3

    def explain(**kwargs):
        return explanations.run(planned, score_for=runner.lent_score_for(planned), pool=runner.lent_pool(),
                                progress=False, **kwargs)

    unstopped = explain(overwrite=True)
    run = pathlib.Path(unstopped.directory)
    files, attributions, manifest = _run_files(run), unstopped.attributions, _manifest(run)
    assert not (run / runs.EXPLAIN_PIECES_DIRNAME).exists()
    assert manifest["n_attribution_rows"] == len(attributions) > 0

    real, read = explanations._read_piece, []

    def stops_after_the_first_round(plan_, piece, *args, **kwargs):
        if read:
            raise stop
        read.append(plan_.label(piece))
        return real(plan_, piece, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(explanations, "_read_piece", stops_after_the_first_round)
        with pytest.raises(type(stop)):
            explain(overwrite=True)
    stopped = _manifest(run)
    assert stopped["status"] == ("stopped" if isinstance(stop, SystemExit) else "failed")
    assert "checks" not in stopped and not (run / "_RUNNING.json").exists()
    assert runs.explain_pieces_done(nested.root, planned.run_id) == labels[:1]
    assert not (run / "importance.parquet").exists() and not (run / "attributions.parquet").exists()
    listed = {r.run_id: r for r in readers.explanations(nested.root)}
    assert listed[planned.run_id].status == stopped["status"]  # listed as not finished, its manifest gated
    with pytest.raises(SchemaError, match="lacks \\['checks'\\]"):  # a complete run's checks are never missing
        tables.assert_manifest({**stopped, "status": "complete"})
    assert runner.plan_reference(nested.root, f"{nested.analysis_id}/logreg", methods=["permutation", "linear", "ale"],
                                 n_draws=20, seed=5).state == "resumable"

    read.clear()
    with monkeypatch.context() as patch:
        patch.setattr(explanations, "_read_piece",
                      lambda plan_, piece, *a, **k: read.append(plan_.label(piece)) or real(plan_, piece, *a, **k))
        resumed = explain()
    assert read == labels[1:]  # the first round is not read again
    assert resumed.state == "explained" and _run_files(run) == files
    pd.testing.assert_frame_equal(resumed.attributions, attributions)
    again = _manifest(run)
    assert {k: v for k, v in again.items() if k not in _WHEN} == {k: v for k, v in manifest.items() if k not in _WHEN}
    assert not (run / runs.EXPLAIN_PIECES_DIRNAME).exists()


def _resumable(nested, **planning):
    """A plan on the nested root, the call that explains it, and the files and manifest of a run never stopped."""
    from riseup.run import explain as runner

    planned = runner.plan_reference(nested.root, f"{nested.analysis_id}/logreg", **planning)

    def explain(**kwargs):
        return explanations.run(planned, score_for=runner.lent_score_for(planned), pool=runner.lent_pool(),
                                progress=False, **kwargs)

    run = pathlib.Path(explain(overwrite=True).directory)
    return planned, explain, run, _run_files(run), _manifest(run)


def _counting(monkeypatch, read: list) -> None:
    real = explanations._read_piece
    monkeypatch.setattr(explanations, "_read_piece",
                        lambda plan_, piece, *a, **k: read.append(plan_.label(piece)) or real(plan_, piece, *a, **k))


def test_a_round_that_died_before_its_record_was_written_is_explained_again(nested, monkeypatch):
    """A round's record is written last: one that died while writing its rows (here its losses, the last of them)
    is not finished, and the next call explains it again over whatever it left, never reading that, and writes the
    files of a run never stopped. Were the record written first, the half-written round would count as finished
    and this would fail."""
    from riseup.models.io import runs
    from riseup.preprocessing.io import paths

    planned, explain, run, files, _ = _resumable(nested, methods=["permutation", "linear"], n_draws=20, seed=7)
    labels = [planned.label(p) for p in planned.pieces]
    real = paths.write_bytes

    def dies(path, data, filesystem):
        if str(path).endswith(f"{runs.EXPLAIN_PIECES_DIRNAME}/{labels[1]}/{runs.EXPLAIN_LOSSES_NAME}"):
            raise OSError("the disk went away while the second round's losses were written")
        return real(path, data, filesystem)

    with monkeypatch.context() as patch:
        patch.setattr(paths, "write_bytes", dies)
        with pytest.raises(OSError, match="the disk went away"):
            explain(overwrite=True)
    assert _manifest(run)["status"] == "failed"
    assert runs.explain_pieces_done(nested.root, planned.run_id) == labels[:1]
    half = run / runs.EXPLAIN_PIECES_DIRNAME / labels[1]
    for name in (runs.IMPORTANCE_NAME, runs.ATTRIBUTIONS_NAME):  # read on the resume, these would refuse it
        assert (half / name).exists()
        (half / name).write_bytes(b"not a parquet file")
    read: list[str] = []
    with monkeypatch.context() as patch:
        _counting(patch, read)
        explain()
    assert read == labels[1:] and _run_files(run) == files


def test_a_killed_run_resumes_over_its_running_manifest_and_stale_marker(nested, monkeypatch):
    """A process killed outright leaves its manifest ``running`` and its marker behind, naming a process that is
    gone: the explanation is resumable, and the next call takes the marker over and explains only the rounds not
    finished, writing the files of a run never stopped."""
    import socket
    import subprocess
    import sys

    from riseup.models.io import runs
    from riseup.preprocessing.io import run_marker
    from riseup.run import explain as runner

    planned, explain, run, files, manifest = _resumable(nested, methods=["linear"], seed=11)
    labels = [planned.label(p) for p in planned.pieces]
    real, read = explanations._read_piece, []

    def killed(plan_, piece, *args, **kwargs):
        if read:
            raise RuntimeError("killed")
        read.append(plan_.label(piece))
        return real(plan_, piece, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(explanations, "_read_piece", killed)
        with pytest.raises(RuntimeError):
            explain(overwrite=True)
    # What SIGKILL leaves: no finally ran, so the manifest still says running, and the marker names the dead process.
    gone = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"], capture_output=True, text=True,
                          encoding="utf-8", check=True)
    body = {**_manifest(run), "status": "running", "finished_utc": None}
    body.pop("exit_code", None)
    runs.write_manifest(run, body)
    (run / "_RUNNING.json").write_text(json.dumps({"host": socket.gethostname(), "pid": int(gone.stdout),
                                                   "command": "explain", "started_utc": "2031-01-01T00:00:00Z",
                                                   "build_id": None}), encoding="utf-8", newline="\n")
    assert run_marker.marker_state(run_marker.read_marker(run, None)) == run_marker.STALE
    assert runner.plan_reference(nested.root, f"{nested.analysis_id}/logreg", methods=["linear"],
                                 seed=11).state == "resumable"
    read.clear()
    with monkeypatch.context() as patch:
        _counting(patch, read)
        explain()
    assert read == labels[1:] and _run_files(run) == files
    again = _manifest(run)
    assert again["status"] == "complete" and not (run / "_RUNNING.json").exists()
    assert {k: v for k, v in again.items() if k not in _WHEN} == {k: v for k, v in manifest.items() if k not in _WHEN}


def test_a_round_made_under_other_versions_is_reused_with_a_warning_and_recorded(nested, monkeypatch):
    """Each round records the code and package versions it was made under: a resume warns for each reused round
    that differs, naming it (a warning, never a refusal), the files are those of a run never stopped, and the
    complete manifest records which round was made under what; a run whose rounds all match records nothing more."""
    from riseup.models.io import runs

    planned, explain, run, files, manifest = _resumable(nested, methods=["linear"], seed=23)
    labels = [planned.label(p) for p in planned.pieces]
    assert "piece_versions" not in manifest
    real, read = explanations._read_piece, []

    def stops(plan_, piece, *args, **kwargs):
        if len(read) == 2:
            raise RuntimeError("stopped")
        read.append(plan_.label(piece))
        return real(plan_, piece, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(explanations, "_read_piece", stops)
        with pytest.raises(RuntimeError):
            explain(overwrite=True)
    assert runs.explain_pieces_done(nested.root, planned.run_id) == labels[:2]
    record_path = run / runs.EXPLAIN_PIECES_DIRNAME / labels[0] / runs.EXPLAIN_PIECE_NAME
    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert {f: record[f] for f in explanations.PIECE_VERSION_FIELDS} == {
        "code_version": runs.code_version(), "packages": runs.package_versions(), "device": None}
    record_path.write_text(json.dumps({**record, "code_version": "0123abc", "packages": {
        **record["packages"], "numpy": "0.0.1"}}, indent=2, sort_keys=True), encoding="utf-8", newline="\n")
    with pytest.warns(runs.VersionDrift, match=f"outer round {labels[0]}'s reading.*numpy 0.0.1") as caught:
        explain()
    assert [str(w.message) for w in caught.list if issubclass(w.category, runs.VersionDrift)
            and f"outer round {labels[1]}'s" in str(w.message)] == []  # the round made here is not named
    assert _run_files(run) == files
    again = _manifest(run)
    assert again["piece_versions"][labels[0]]["code_version"] == "0123abc"
    assert again["piece_versions"][labels[1]]["code_version"] == runs.code_version()
    assert {k: v for k, v in again.items() if k not in (*_WHEN, "piece_versions")} == \
        {k: v for k, v in manifest.items() if k not in _WHEN}


def test_pieces_left_by_a_run_killed_after_completing_are_removed_by_the_next_call(nested, monkeypatch, capsys):
    """A process killed between its complete manifest and removing its pieces leaves a complete explanation that
    still holds them: the removal is best effort, said and not raised, and the next call removes them under the
    marker, the runner's refusal of a complete explanation (exit 3) included."""
    from riseup.models.io import runs
    from riseup.run import explain as runner

    planned, explain, run, files, _ = _resumable(nested, methods=["linear"], seed=17)

    def fails(*args, **kwargs):
        raise OSError("the bucket refused the delete")

    with monkeypatch.context() as patch:
        patch.setattr(runs, "remove_explain_pieces", fails)
        with pytest.warns(RuntimeWarning, match="is complete, but its pieces could not be removed"):
            explain(overwrite=True)
    assert _manifest(run)["status"] == "complete" and (run / runs.EXPLAIN_PIECES_DIRNAME).exists()
    code = runner.main(["--data-root", str(nested.root), "--kept", f"{nested.analysis_id}/logreg",
                        "--methods", "linear", "--seed", "17", "--no-figures"])
    assert code == 3 and not (run / runs.EXPLAIN_PIECES_DIRNAME).exists()
    assert _run_files(run) == files and not (run / "_RUNNING.json").exists()
    (run / runs.EXPLAIN_PIECES_DIRNAME / "0").mkdir(parents=True)  # and from Python, reading it back
    explain()
    assert not (run / runs.EXPLAIN_PIECES_DIRNAME).exists()


def test_an_overwrite_explains_an_unfinished_run_from_its_first_round(nested, monkeypatch):
    """``overwrite`` discards the finished rounds of a run stopped part-way and reads every round again."""
    from riseup.models.io import runs
    from riseup.run import explain as runner

    planned = runner.plan_reference(nested.root, f"{nested.analysis_id}/logreg", methods=["linear"], seed=9)
    labels = [planned.label(p) for p in planned.pieces]
    real, read = explanations._read_piece, []

    def stops(plan_, piece, *args, **kwargs):
        if read:
            raise RuntimeError("stopped")
        read.append(plan_.label(piece))
        return real(plan_, piece, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(explanations, "_read_piece", stops)
        with pytest.raises(RuntimeError):
            explanations.run(planned, progress=False, overwrite=True)
    assert runs.explain_pieces_done(nested.root, planned.run_id) == labels[:1]
    read.clear()
    with monkeypatch.context() as patch:
        patch.setattr(explanations, "_read_piece",
                      lambda plan_, piece, *a, **k: read.append(plan_.label(piece)) or real(plan_, piece, *a, **k))
        explanations.run(planned, progress=False, overwrite=True)
    assert read == labels


def test_the_runner_stopped_by_ctrl_c_says_the_same_command_continues_and_it_does(nested, monkeypatch, capsys):
    """Ctrl-C after the first round: exit 130, one line saying the same command continues where it stopped (a
    resuming runner, ``_entry.RESUMING_RUNNERS``); run again without ``--overwrite``, it reads the other rounds only."""
    from riseup.run import _entry

    argv = ["--kept", f"{nested.analysis_id}/logreg", "--methods", "linear", "--seed", 13]
    before = {p.name for p in (nested.root / "runs").glob("explain-*")}
    real, read = explanations._read_piece, []

    def interrupted(plan_, piece, *args, **kwargs):
        if read:
            raise KeyboardInterrupt
        read.append(plan_.label(piece))
        return real(plan_, piece, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(explanations, "_read_piece", interrupted)
        assert _explain(nested.root, *argv) == _entry.EXIT_INTERRUPTED
    assert "it continues where it stopped" in capsys.readouterr().err
    run = _run_dir(nested.root, before)
    assert _manifest(run)["status"] == "failed"
    first, read[:] = list(read), []
    with monkeypatch.context() as patch:
        patch.setattr(explanations, "_read_piece",
                      lambda plan_, piece, *a, **k: read.append(plan_.label(piece)) or real(plan_, piece, *a, **k))
        assert _explain(nested.root, *argv) == 0
    assert first and not set(first) & set(read) and _manifest(run)["status"] == "complete"


def test_an_unfinished_explanation_whose_model_was_fitted_again_loses_its_pieces_when_the_next_starts(nested,
                                                                                                    monkeypatch):
    """An unfinished explanation's id holds its rounds' checksums, so once a round is fitted again no call resumes
    it: the next explanation of the same kept model removes its pieces, under its marker (a stale one taken over),
    says so in one line and keeps its manifest. Left as they are: one whose checksums are today's (the same call
    resumes it), a complete one, another kept model's, and one whose marker is live or was written on another
    machine, each of the last two said in one line."""
    import os
    import socket
    import subprocess
    import sys
    import warnings

    from riseup.models.io import runs
    from riseup.run import explain as runner

    kept = f"{nested.analysis_id}/logreg"
    planned = runner.plan_reference(nested.root, kept, methods=["linear"], seed=41)
    real, read = explanations._read_piece, []

    def stops(plan_, piece, *args, **kwargs):
        if read:
            raise RuntimeError("stopped")
        read.append(plan_.label(piece))
        return real(plan_, piece, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(explanations, "_read_piece", stops)
        with pytest.raises(RuntimeError):
            explanations.run(planned, progress=False, overwrite=True)
    resumable = pathlib.Path(planned.directory)
    pieces = runs.EXPLAIN_PIECES_DIRNAME
    gone = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"], capture_output=True, text=True,
                          encoding="utf-8", check=True)
    here = socket.gethostname()

    def earlier(name: str, *, kept_id: str | None = None, status: str | None = None, holder=None,
                refitted: str = "round") -> pathlib.Path:
        """A copy of the stopped run as an earlier fit's: its first round's checksum, or the kept model's own, is not
        the one on disk now."""
        target = nested.root / "runs" / f"explain-{name}"
        shutil.copytree(resumable, target)
        manifest = _manifest(target)
        source = manifest["spec"]["source"]
        first = next(iter(source["rounds_weights"]))
        assert source["rounds_weights"][first] and source["weights_sha256"]  # the checksums are recorded
        if refitted == "round":
            source["rounds_weights"][first] = {f: "0" * 64 for f in source["rounds_weights"][first]}
        else:
            source["weights_sha256"] = {f: "0" * 64 for f in source["weights_sha256"]}
        source["kept_id"] = kept_id or source["kept_id"]
        manifest["status"] = status or manifest["status"]
        runs.write_manifest(target, manifest)
        if holder is not None:
            (target / "_RUNNING.json").write_text(json.dumps({"host": holder[0], "pid": holder[1], "command": "explain",
                                                              "started_utc": "2031-01-01T00:00:00Z", "build_id": None}),
                                                  encoding="utf-8", newline="\n")
        return target

    made = {"orphan": earlier("00000000000000a1"), "kept_refitted": earlier("00000000000000a7", refitted="kept"),
            "stale": earlier("00000000000000a2", holder=(here, int(gone.stdout))),
            "live": earlier("00000000000000a3", holder=(here, os.getpid())),
            "elsewhere": earlier("00000000000000a4", holder=("another-machine", 1)),
            "complete": earlier("00000000000000a5", status="complete"),
            "other_model": earlier("00000000000000a6", kept_id="kept-0000000000000000")}
    manifests = {name: (run / "manifest.json").read_bytes() for name, run in made.items()}
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            following = runner.plan_reference(nested.root, kept, methods=["linear"], seed=43)
            assert all((run / pieces).exists() for run in made.values())  # planning removes nothing
            explanations.run(following, progress=False, overwrite=True)
        said = [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)
                and "unfinished pieces" in str(w.message)]
        for name in ("orphan", "kept_refitted", "stale"):
            assert not (made[name] / pieces).exists() and not (made[name] / "_RUNNING.json").exists()
            assert [s for s in said if made[name].name in s] == [
                f"removed the unfinished pieces of explanation {made[name].name}: its model was fitted again since it "
                "started, so no call resumes it"]
        for name in ("live", "elsewhere", "complete", "other_model"):
            assert (made[name] / pieces).exists()
        assert (resumable / pieces).exists() and not [s for s in said if resumable.name in s]
        [live] = [s for s in said if made["live"].name in s]
        assert live.endswith(f"but process {os.getpid()} on this machine holds its marker")
        [elsewhere] = [s for s in said if made["elsewhere"].name in s]
        assert "keeps its unfinished pieces" in elsewhere and "written on 'another-machine'" in elsewhere
        assert not [s for s in said if made["complete"].name in s or made["other_model"].name in s]
        assert {name: (run / "manifest.json").read_bytes() for name, run in made.items()} == manifests
        assert len(said) == 5
    finally:
        for run in [*made.values(), resumable]:
            shutil.rmtree(run, ignore_errors=True)
