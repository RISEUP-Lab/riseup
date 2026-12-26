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


def _record(root, analysis_id: str, *, target: str, policy, score: float, setting: str, budget=None,
            units: str | None = None) -> None:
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
    if units is not None:  # the unit aggregation, with the selection level it is read at
        record["spec"].update(level_aggregation={"units": units, "blocks": "mean"},
                              selection={"metric": target, "level": "participant"})
    if budget is not None:  # a novelty experiment's spec: no threshold policy, a false-alarm budget
        record["spec"] = {"protocol": "single_split", "budget": budget}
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


def test_two_novelty_experiments_under_two_budgets_are_two_rows_each_naming_its_budget(tmp_path):
    """The improvement over chance is read at the threshold the false-alarm budget sets: another budget, another
    measure under the same name."""
    root = tmp_path / "root"
    one, two = {"strict": 1.0, "lenient": 2.0}, {"strict": 2.0, "lenient": 4.0}
    _record(root, "ex-" + "1" * 16, target="improvement_over_chance", policy=None, score=0.1, setting="b" * 16,
            budget=one)
    _record(root, "ex-" + "2" * 16, target="improvement_over_chance", policy=None, score=0.3, setting="c" * 16,
            budget=two)
    _record(root, "ex-" + "3" * 16, target="improvement_over_chance", policy=None, score=0.2, setting="d" * 16,
            budget=two)
    view = leaderboard.task_view(root, TASK).sort_values("score").reset_index(drop=True)
    assert list(view["score"]) == [0.1, 0.3] and list(view["n_experiments"]) == [1, 2]
    assert list(view["threshold_policy"]) == [json.dumps({"budget": b}, sort_keys=True) for b in (one, two)]


def test_a_novelty_experiments_secondary_budgets_leave_its_threshold_policy_as_it_was(tmp_path):
    """Secondary budgets are read at the configuration already chosen and move no target: two experiments that differ
    only in them are one row, under the policy of their two budgets."""
    root = tmp_path / "root"
    two = {"strict": 4.0, "lenient": 12.0}
    more = {**two, "secondary": {"other_strict": 1.0, "other_lenient": 2.0}}
    _record(root, "ex-" + "1" * 16, target="improvement_over_chance", policy=None, score=0.1, setting="b" * 16,
            budget=two)
    _record(root, "ex-" + "2" * 16, target="improvement_over_chance", policy=None, score=0.3, setting="c" * 16,
            budget=more)
    view = leaderboard.task_view(root, TASK)
    assert len(view) == 1 and view["n_experiments"].iloc[0] == 2
    assert view["threshold_policy"].iloc[0] == json.dumps({"budget": two}, sort_keys=True)


VOTE = json.dumps({**FIXED, "units": "majority_vote"}, sort_keys=True)


def test_a_vote_is_never_ranked_with_a_mean_whatever_the_target(tmp_path):
    """Under a vote each person's score is the share of their windows at or above the cut-off, so a target read per
    person reads the cut-off, an AUROC too: a vote's scores are kept apart from a mean's under the same name and the
    same policy, and its policy names the vote."""
    root = tmp_path / "root"
    for i, (target, units) in enumerate([("auroc", "majority_vote"), ("auroc", "mean_probability"),
                                         ("recall", "majority_vote"), ("recall", "mean_probability")]):
        _record(root, f"ex-{i + 1:016d}", target=target, policy=FIXED, score=0.5 + i / 10, setting=f"{i + 1:x}" * 16,
                units=units)
    view = leaderboard.task_view(root, TASK).set_index(["target", "threshold_policy"], drop=False)
    assert len(view) == 4 and list(view["n_experiments"]) == [1, 1, 1, 1]
    assert set(view.loc["auroc", "threshold_policy"].fillna("none")) == {VOTE, "none"}
    assert set(view.loc["recall", "threshold_policy"]) == {VOTE, json.dumps(FIXED, sort_keys=True)}


def test_a_vote_at_the_unit_level_reads_no_cut_off_on_a_target_reading_the_scores():
    """At the unit level each window is scored as it is, and no vote is taken."""
    spec = {"metrics": {"threshold_policy": FIXED}, "level_aggregation": {"units": "majority_vote", "blocks": "mean"}}
    record = {"spec": {**spec, "selection": {"metric": "auroc", "level": "unit"}}, "units": {"task_kind": "binary"}}
    assert leaderboard.threshold_policy_of(record, "auroc") is None
    assert leaderboard.threshold_policy_of(record, "recall") == json.dumps(FIXED, sort_keys=True)
    record["spec"]["selection"]["level"] = "person"
    assert leaderboard.threshold_policy_of(record, "auroc") == VOTE == leaderboard.threshold_policy_of(record, "recall")
