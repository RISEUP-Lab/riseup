"""The task view never ranks a permutation control among the learners.

A control's targets are permuted on purpose, so it models nothing and can win nothing: the view
lists its learner after the learners of its (protocol, target), marked ``control``, however it
scored. The root is hand-written -- a run tree's directories and one experiment record whose
``overall_choice`` holds a control scoring above every learner -- so the order is the rule's,
never a draw's.
"""

from __future__ import annotations

import contextlib
import io
import json

import pandas as pd

from riseup.analysis import leaderboard

TASK = "task-mood-" + "1" * 16
LEARNERS = {"a": ("learner-logreg-" + "a" * 16, "learner", "logreg", 0.6),
            "floor": ("learner-dummy_prior-" + "b" * 16, "reference", "dummy_prior", 0.5),
            "ctl": ("learner-hgb-" + "c" * 16, "control", "hgb", 0.9)}
SETTING = "d" * 16


def _root(tmp_path):
    root = tmp_path / "root"
    runs_entries, rungs = {}, {}
    for rung, (learner, role, model, score) in LEARNERS.items():
        (root / "runs" / TASK / learner / f"setting-{SETTING}").mkdir(parents=True)
        round_id = f"{TASK}/{learner}/setting-{SETTING}/round-select-{'e' * 16}"
        runs_entries[rung] = [{"outer": 0, "run_id": round_id, "rounds": {"select": [round_id], "refit": None},
                               "state": "complete"}]
        rungs[rung] = {"role": role, "model": model, "competes": role != "control", "learner": learner,
                       "rounds": [{"outer_round": 0, "score": score, "setting": SETTING, "status": "ok",
                                   "reason": None}], "mean": score}
    record = {"spec": {"protocol": "single_split"}, "runs": runs_entries,
              "overall_choice": {"among": ["a", "floor"], "chosen": "a", "score": 0.6, "tied": [],
                                 "per_round": [{"outer_round": 0, "chosen": "a", "score": 0.6, "tied": []}],
                                 "target": {"name": "auroc", "level": "person", "greater_is_better": True},
                                 "selection_data": "task_select", "rungs": rungs, "says": []}}
    directory = root / "analysis" / ("ex-" + "f" * 16)
    directory.mkdir(parents=True)
    (directory / "record.json").write_text(json.dumps(record), encoding="utf-8", newline="\n")
    return root


def test_a_control_is_listed_after_the_learners_never_ranked_among_them(tmp_path):
    view = leaderboard.task_view(_root(tmp_path), TASK)
    assert list(view["learner"]) == [LEARNERS[r][0] for r in ("a", "floor", "ctl")]
    assert list(view["role"]) == ["learner", "reference", "control"]
    # Its score is shown, as every control's is, though it is the highest.
    assert view.loc[view["role"] == "control", "score"].iloc[0] == 0.9


def test_the_runner_prints_the_controls_apart(tmp_path):
    from riseup.run import leaderboard as runner

    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert runner.main(["--data-root", str(_root(tmp_path)), "--task", TASK]) == 0
    lines = out.getvalue().splitlines()
    header = next(i for i, line in enumerate(lines) if "never ranked among the learners" in line)
    assert all(LEARNERS["ctl"][0] not in line for line in lines[:header])
    assert any(LEARNERS["ctl"][0] in line for line in lines[header:])
    assert pd.Series(lines).str.contains(LEARNERS["a"][0]).any()
