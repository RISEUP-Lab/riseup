"""The task view says which score it shows: ``score`` and the kept setting's own ``setting_score``.

Under ``nested_cv`` a learner's ``score`` is what the overall choice compared, the mean over
the outer rounds of each round's own chosen setting, while its ``setting`` is the final
round's; that setting's own mean is the final round's choice (``chosen.means``, as the
record's entry for the round holds it; under ``inner: "cv"``, ``chosen.score``). Under
``single_split`` the two are one number. The root is hand-written -- a run tree's directories
and the experiment records -- so every number is the test's own.
"""

from __future__ import annotations

import json

import pandas as pd

from riseup.analysis import leaderboard

TASK = "task-mood-" + "1" * 16
LEARNER = "learner-hgb-" + "a" * 16
ROUND_PICKS = {0: ("b" * 16, 0.70), 1: ("c" * 16, 0.80)}  # each outer round chose its own setting
FINAL = "c" * 16
TARGET = {"name": "auroc", "level": "person", "greater_is_better": True}


def _record(protocol: str, inner: str | None, final_chosen: dict | None) -> dict:
    entries, rounds = [], []
    for outer, (setting, score) in ROUND_PICKS.items():
        round_id = f"{TASK}/{LEARNER}/setting-{setting}/round-o{outer}-refit-{'d' * 16}"
        entries.append({"outer": outer, "run_id": round_id, "state": "complete",
                        "rounds": {"select": [round_id.replace("refit", "select")], "refit": round_id}})
        rounds.append({"outer_round": outer, "score": score, "setting": setting, "status": "ok", "reason": None})
    if final_chosen is not None:
        entries.append({"outer": "final", "run_id": f"{TASK}/{LEARNER}/setting-{FINAL}/round-final-{'e' * 16}",
                        "state": "complete", "chosen": final_chosen})
    mean = sum(score for _, score in ROUND_PICKS.values()) / len(ROUND_PICKS)
    if protocol == "single_split":
        rounds, mean = rounds[:1], rounds[0]["score"]
        entries = entries[:1]
    rung = {"role": "learner", "model": "hgb", "competes": True, "learner": LEARNER, "rounds": rounds, "mean": mean}
    return {"spec": {"protocol": protocol, "inner": inner}, "runs": {"boosted": entries},
            "overall_choice": {"among": ["boosted"], "chosen": "boosted", "score": mean, "tied": [], "per_round": [],
                               "target": TARGET, "selection_data": "…", "rungs": {"boosted": rung}, "says": []}}


def _view(tmp_path, record: dict):
    root = tmp_path / "root"
    for setting in {s for s, _ in ROUND_PICKS.values()} | {FINAL}:
        (root / "runs" / TASK / LEARNER / f"setting-{setting}").mkdir(parents=True, exist_ok=True)
    directory = root / "analysis" / ("ex-" + "f" * 16)
    directory.mkdir(parents=True)
    (directory / "record.json").write_text(json.dumps(record), encoding="utf-8", newline="\n")
    (row,) = leaderboard.task_view(root, TASK).itertuples(index=False)
    return row


def test_under_nested_cv_the_score_is_the_rounds_picks_and_the_setting_score_the_kept_settings(tmp_path):
    chosen = {"setting": FINAL, "score": 0.74, "means": {"b" * 16: 0.69, FINAL: 0.74}}
    row = _view(tmp_path, _record("nested_cv", "holdout", chosen))
    assert row.setting == FINAL
    assert row.score == 0.75, "the mean over the rounds' own picks, what the overall choice compared"
    assert row.setting_score == 0.74, "the final setting's own mean over the outer rounds"


def test_under_inner_cv_the_setting_score_is_the_final_rounds_inner_mean(tmp_path):
    row = _view(tmp_path, _record("nested_cv", "cv", {"score": 0.71, "params": {}}))
    assert (row.setting, row.score, row.setting_score) == (FINAL, 0.75, 0.71)


def test_before_a_final_round_is_recorded_neither_is_known(tmp_path):
    row = _view(tmp_path, _record("nested_cv", "holdout", None))
    assert row.score == 0.75 and pd.isna(row.setting) and pd.isna(row.setting_score)


def test_under_single_split_the_two_scores_are_one_number(tmp_path):
    row = _view(tmp_path, _record("single_split", None, None))
    assert row.setting == "b" * 16 and row.score == row.setting_score == 0.70
