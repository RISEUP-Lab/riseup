"""The task view never ranks two threshold policies together on a target computed at a threshold.

A target such as recall is computed at the threshold the experiment's policy sets
(``metrics.threshold_policy``), so two experiments under two policies measured two things under one name;
an AUROC reads the scores alone, so the policy changes nothing about it. The root is hand-written -- a run
tree's directories and experiment records -- as in ``test_task_view_controls.py``.
"""

from __future__ import annotations

import json

from riseup.analysis import leaderboard

TASK = "task-mood-" + "1" * 16
LEARNER = "learner-logreg-" + "a" * 16
FIXED = {"policy": "fixed", "value": 0.3}
TUNED = {"policy": "tuned", "objective": "youden"}


def _record(root, analysis_id: str, *, target: str, policy, score: float, setting: str) -> None:
    (root / "runs" / TASK / LEARNER / f"setting-{setting}").mkdir(parents=True, exist_ok=True)
    round_id = f"{TASK}/{LEARNER}/setting-{setting}/round-select-{'e' * 16}"
    rungs = {"a": {"role": "learner", "model": "logreg", "competes": True, "learner": LEARNER,
                   "rounds": [{"outer_round": 0, "score": score, "setting": setting, "status": "ok", "reason": None}],
                   "mean": score}}
    record = {"spec": {"protocol": "single_split", "metrics": {"report": [target], "threshold_policy": policy}},
              "units": {"task_kind": "binary"},
              "runs": {"a": [{"outer": 0, "run_id": round_id, "rounds": {"select": [round_id], "refit": None},
                              "state": "complete"}]},
              "overall_choice": {"among": ["a"], "chosen": "a", "score": score, "tied": [],
                                 "per_round": [{"outer_round": 0, "chosen": "a", "score": score, "tied": []}],
                                 "target": {"name": target, "level": "person", "greater_is_better": True},
                                 "selection_data": "task_select", "rungs": rungs, "says": []}}
    directory = root / "analysis" / analysis_id
    directory.mkdir(parents=True)
    (directory / "record.json").write_text(json.dumps(record), encoding="utf-8", newline="\n")


def test_two_policies_on_a_threshold_target_are_two_rows_each_naming_its_policy(tmp_path):
    root = tmp_path / "root"
    _record(root, "ex-" + "1" * 16, target="recall", policy=FIXED, score=0.9, setting="b" * 16)
    _record(root, "ex-" + "2" * 16, target="recall", policy=TUNED, score=0.6, setting="c" * 16)
    view = leaderboard.task_view(root, TASK)
    assert len(view) == 2 and list(view["n_experiments"]) == [1, 1]
    assert set(view["threshold_policy"]) == {json.dumps(FIXED, sort_keys=True), json.dumps(TUNED, sort_keys=True)}


def test_two_policies_on_a_target_reading_the_scores_are_one_row_with_no_policy(tmp_path):
    root = tmp_path / "root"
    _record(root, "ex-" + "1" * 16, target="auroc", policy=FIXED, score=0.7, setting="b" * 16)
    _record(root, "ex-" + "2" * 16, target="auroc", policy=TUNED, score=0.8, setting="c" * 16)
    view = leaderboard.task_view(root, TASK)
    assert len(view) == 1 and view["n_experiments"].iloc[0] == 2
    assert view["threshold_policy"].isna().all() and view["score"].iloc[0] == 0.8


def test_the_policy_is_read_only_where_the_target_is_computed_at_a_threshold():
    record = {"spec": {"metrics": {"threshold_policy": FIXED}}, "units": {"task_kind": "binary"}}
    assert leaderboard.threshold_policy_of(record, "specificity") == json.dumps(FIXED, sort_keys=True)
    assert leaderboard.threshold_policy_of(record, "brier") is None
    assert leaderboard.threshold_policy_of({"spec": record["spec"]}, "recall") is None  # no task kind recorded
    assert leaderboard.threshold_policy_of(record, "not_a_metric") is None
