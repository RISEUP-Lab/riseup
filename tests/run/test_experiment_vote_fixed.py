"""``majority_vote`` with a fixed cut-off, through ``riseup.run.experiment`` end to end.

The experiment states the cut-off (``{"policy": "fixed", "value": 0.5}``), so the runner accepts the vote: each
window at or above it votes for the positive class, and a scoring key (a recording session here) is positive when at
least half its windows do. One small experiment, a reference rung, a table rung and a network rung, each chosen on
AUROC at the selection level:

- every round's selection score is the vote's AUROC on its selection data, a network's early stopping included, so
  every rung competes in the overall choice;
- the results are the vote taken on each round's unit rows, the decision against one half: recall, specificity and
  AUROC equal a count by hand;
- every kept model keeps the rule it was scored by, the vote and its stated cut-off;
- the held-out rows read back for the Results tab give each recording session its vote share.

The root is invented (``tests/models/_episodic.py``): no real participant, id or date.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from riseup.experiments import pipeline
from riseup.models import kept as kept_mod
from riseup.models.io import runs
from riseup.run import experiment as runner
from tests.models import _episodic

pytest.importorskip("sklearn")
pytest.importorskip("torch")

CUT = 0.5
RUNGS = {
    "dummy": {"model": "dummy_random", "seeds": [0], "sources": []},
    "demographics": {"model": "hgb", "params": {"max_iter": 20, "early_stopping": False},
                     "sources": ["demographics[age=age,sex=sex]"]},
    "mlp": {"model": "mlp", "params": {"max_epochs": 2, "batch_size": 16}, "channels": ["steps", "hr_avg"]},
}


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """The fixed-vote experiment, run once: what the runner returned, the rounds' outcome and the record."""
    tmp = tmp_path_factory.mktemp("vote")
    root = _episodic.write_episodic_root(tmp / "root")
    path = _episodic.experiment_spec(tmp, rungs=RUNGS, metrics=("auroc", "recall", "specificity"),
                                     threshold_policy={"policy": "fixed", "value": CUT},
                                     level_aggregation={"units": "majority_vote", "blocks": "mean"})
    seen = {}
    real = pipeline.score_and_record

    def keep(plan, outcome, **kw):
        seen["outcome"] = outcome
        seen["scored"] = real(plan, outcome, **kw)
        return seen["scored"]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pipeline, "score_and_record", keep)
        argv = ["--data-root", str(root), "--experiment", str(path), "--device", "cpu"]
        seen["dry_run"] = runner.main([*argv, "--dry-run"])
        seen["code"] = runner.main(argv)
    record_dir = root / "analysis" / seen["scored"]["analysis_id"]
    seen["record"] = json.loads((record_dir / "record.json").read_text(encoding="utf-8"))
    seen["results"] = pd.read_parquet(record_dir / "results.parquet")
    seen["root"] = root
    return seen


def test_the_runner_accepts_a_fixed_vote_and_records_it(run):
    assert run["dry_run"] == 0 and run["code"] == 0


def test_every_rung_is_chosen_on_the_votes_auroc_a_networks_early_stopping_included(run):
    """Each round's selection score (AUROC on the vote's shares) is defined for every rung: none failed to score its
    selection data, so all three compete."""
    choice = run["record"]["overall_choice"]
    assert set(choice["among"]) == set(RUNGS)
    for rung in RUNGS:
        rounds = choice["rungs"][rung]["rounds"]
        assert rounds and all(r["status"] == "ok" and 0.0 <= r["score"] <= 1.0 for r in rounds), rung


def test_the_results_are_the_vote_on_each_rounds_windows_counted_by_hand(run):
    from sklearn.metrics import roc_auc_score

    rows = run["outcome"].rows
    rows = rows.loc[rows["analysis"] == "unmatched"]
    assert rows["window_start"].notna().all()  # the vote is taken on unit rows, never on rows already reduced
    results = run["results"]
    results = results.loc[(results["analysis"] == "unmatched") & (results["stratum"] == "all")]
    for (rung, fold), group in rows.groupby(["rung", "fold"]):
        votes = group.assign(vote=(group["value"] >= CUT).astype(float))
        sessions = votes.groupby(["participant_id", "session_id"]).agg(share=("vote", "mean"),
                                                                        target=("target", "first"))
        positive = (sessions["target"] == "unwell").to_numpy()
        decided = sessions["share"].to_numpy() >= 0.5
        expected = {"recall": (decided & positive).sum() / positive.sum(),
                    "specificity": (~decided & ~positive).sum() / (~positive).sum(),
                    "auroc": roc_auc_score(positive, sessions["share"].to_numpy())}
        got = results.loc[(results["rung"] == rung) & (results["fold"] == str(fold))].set_index("metric")["value"]
        for metric, value in expected.items():
            assert got[metric] == pytest.approx(value, abs=1e-12), (rung, fold, metric)


def test_every_kept_model_keeps_the_vote_and_its_stated_cut_off(run):
    entries = run["record"]["kept"]
    assert set(entries) == set(RUNGS)
    for rung, entry in entries.items():
        record = kept_mod.read_kept(runs.run_dir(run["root"], entry["round"]))
        rule = record["decision_rule"]
        assert rule["aggregation"] == "majority_vote" and rule["threshold"] == {"policy": "fixed", "value": CUT}, rung


def test_the_rows_read_back_give_each_session_its_share_of_windows_at_the_cut_off(run):
    """``readers.scored_rows`` rebuilds the per-session scores the Results tab draws its curves from: under a vote,
    each session's share of windows at or above the cut-off, the scores the AUROC was computed on."""
    from riseup.experiments import readers

    rebuilt = readers.scored_rows(run["root"], run["scored"]["analysis_id"])
    assert rebuilt["window_start"].isna().all()  # one row per scoring key
    rows = run["outcome"].rows
    rows = rows.loc[rows["analysis"] == "unmatched"]
    expected = (rows.assign(vote=(rows["value"] >= CUT).astype(float))
                .groupby(["rung", "participant_id", "session_id"])["vote"].mean())
    got = rebuilt.set_index(["rung", "participant_id", "session_id"])["value"]
    assert len(got) == len(expected) and got.sort_index().to_numpy().tolist() == expected.sort_index().tolist()


def test_applying_a_kept_vote_model_reports_no_metric_that_reads_a_probability(tmp_path):
    """``riseup.run.apply`` scores a kept model by its own rule, here the vote at its cut-off: each session's share of
    windows is not a probability, so the application's scores leave out the Brier score and the log loss, as an
    experiment under a vote refuses them, and keep the ranking metric and those at the cut-off."""
    from riseup.experiments import readers
    from riseup.run import apply as apply_runner
    from riseup.run import split as split_runner

    root = _episodic.write_episodic_root(tmp_path / "root")
    rungs = {"demographics": RUNGS["demographics"]}
    path = _episodic.experiment_spec(tmp_path, rungs=rungs, metrics=("auroc", "recall"), protocol="single_split",
                                     threshold_policy={"policy": "fixed", "value": CUT},
                                     level_aggregation={"units": "majority_vote", "blocks": "mean"})
    assert split_runner.main(["--data-root", str(root), "--name", "episodic_v1",
                              "--add-subsets", "fit=2,select=1,evaluate=0"]) == 0
    seen = {}
    real = pipeline.score_and_record

    def keep(plan, outcome, **kw):
        seen["scored"] = real(plan, outcome, **kw)
        return seen["scored"]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pipeline, "score_and_record", keep)
        assert runner.main(["--data-root", str(root), "--experiment", str(path), "--device", "cpu"]) == 0
    kept = f"{seen['scored']['analysis_id']}/demographics"
    assert (apply_runner.main(["--data-root", str(root), "--kept", kept]) or 0) == 0
    applications = readers.applications(root)
    column = next(c for c in applications.columns if "application" in c)
    frames = readers.application_frames(root, str(applications.iloc[0][column]))
    reported = set(frames["metrics"]["metric"])
    assert not reported & {"brier", "log_loss"}, sorted(reported)
    assert {"auroc", "recall"} <= reported, sorted(reported)
