"""The overall choice's rules on hand-written selection scores (``analysis.leaderboard.overall_choice``, ``marks``).

The end-to-end tests (``test_overall_choice.py``) run experiments on an invented root;
these feed the pure function the rows ``selection_scores`` would read, to pin what
no small root reaches cheaply: a rung that cannot be scored in a round, a round where
nothing can be, a tie under ``nested_cv``, the marks without a choice.
"""

from __future__ import annotations

import pytest

from riseup.analysis import leaderboard


def _draw(scores, *, greater_is_better, seed):
    """models.search.choose's rule, written out: the first best unless tied, a tie drawn with numpy's seed."""
    import numpy as np

    best = max(scores) if greater_is_better else min(scores)
    tied = tuple(i for i, v in enumerate(scores) if v == best)
    if len(tied) == 1:
        return tied[0], tied
    return int(tied[int(np.random.default_rng(seed).integers(len(tied)))]), tied


def _row(rung, k, score, status="ok", reason=None):
    return {"rung": rung, "outer_round": k, "score": score, "status": status, "reason": reason,
            "setting": "0" * 16, "learner": f"learner-x-{rung:0>16}"[:33], "task": "task-t-" + "0" * 16}


RUNGS = {
    "a": {"role": "learner", "model": "logreg", "competes": True, "seeds": ["a"]},
    "b": {"role": "learner", "model": "hgb", "competes": True, "seeds": ["b@seed0", "b@seed1"]},
    "floor": {"role": "reference", "model": "dummy_prior", "competes": True, "seeds": ["floor"]},
    "ctl": {"role": "control", "model": "hgb", "competes": False, "seeds": ["ctl"]},
}
AUROC = {"name": "auroc", "level": "person", "greater_is_better": True}


def _choose(rows, protocol="nested_cv", rungs=RUNGS, target=AUROC, seed=0):
    return leaderboard.overall_choice(rows, rungs=rungs, target=target, protocol=protocol, seed=seed, draw=_draw,
                                      selection_data="each outer round's select part")


def test_a_rung_missing_a_round_competes_in_no_other_rounds_mean():
    rows = [_row("a", 0, 0.9), _row("a", 1, 0.9, "failed", "one class only"),
            _row("b@seed0", 0, 0.7), _row("b@seed1", 0, 0.6), _row("b@seed0", 1, 0.7), _row("b@seed1", 1, 0.8),
            _row("floor", 0, 0.5), _row("floor", 1, 0.5), _row("ctl", 0, 0.99), _row("ctl", 1, 0.99)]
    got = _choose(rows)
    # Round 0: a (0.9) beats b's mean (0.65); round 1: a cannot compete, b's mean is 0.75.
    assert [(r["outer_round"], r["chosen"]) for r in got["per_round"]] == [(0, "a"), (1, "b")]
    # Overall: a has no mean (a round failed), so b (0.7) beats the floor (0.5); the control never competes.
    assert got["chosen"] == "b" and got["score"] == pytest.approx(0.7)
    assert got["rungs"]["a"]["mean"] is None
    assert got["rungs"]["b"]["rounds"][0]["seeds"] == {"b@seed0": 0.7, "b@seed1": 0.6}
    assert got["among"] == ["a", "b", "floor"]
    assert any("rung a has no selection score in round 1 (one class only)" in s for s in got["says"])


def test_a_loss_is_minimised_and_a_tie_under_nested_cv_is_said_per_round_and_overall():
    brier = {"name": "brier", "level": "person", "greater_is_better": False}
    rungs = {k: v for k, v in RUNGS.items() if k in ("a", "floor")}
    rows = [_row("a", 0, 0.2), _row("floor", 0, 0.2), _row("a", 1, 0.2), _row("floor", 1, 0.2)]
    got = _choose(rows, rungs=rungs, target=brier, seed=3)
    assert set(got["tied"]) == {"a", "floor"}
    assert got["chosen"] == ["a", "floor"][int(__import__("numpy").random.default_rng(3).integers(2))]
    assert sum("a tie at brier" in s for s in got["says"]) == 3  # rounds 0 and 1, and overall


def test_nothing_chosen_when_no_competing_rung_has_a_score():
    rows = [_row("a", 0, None, "failed", "no select round")]
    got = _choose(rows, protocol="single_split", rungs={"a": RUNGS["a"]})
    assert got["chosen"] is None and got["score"] is None and got["per_round"][0]["chosen"] is None
    assert any(s.startswith("nothing was chosen") for s in got["says"])
    assert leaderboard.marks(got, {"a": RUNGS["a"]}, protocol="single_split") == {"a": ("learner", "no_choice")}


def test_the_marks_follow_the_protocol():
    rows = [_row(n, 0, s) for n, s in (("a", 0.9), ("b@seed0", 0.6), ("b@seed1", 0.6), ("floor", 0.5),
                                         ("ctl", 0.99))]
    single = _choose(rows, protocol="single_split")
    assert leaderboard.marks(single, RUNGS, protocol="single_split") == {
        "a": ("learner", "chosen"), "b": ("learner", "not_chosen"), "floor": ("reference", "not_chosen"),
        "ctl": ("control", "not_competing")}
    nested = _choose(rows, protocol="nested_cv")
    marks = leaderboard.marks(nested, RUNGS, protocol="nested_cv")
    assert marks["a"] == ("learner", "chosen_on_its_evaluation_parts")
    assert marks[leaderboard.OVERALL_RUNG] == ("overall_choice", "chosen")


def test_the_overall_rung_can_be_no_rung_name():
    from riseup.preprocessing import schema

    assert not schema.ID_PATTERN.fullmatch(leaderboard.OVERALL_RUNG)


def test_a_floor_chosen_with_no_learner_competing_is_not_said_to_beat_any():
    """choose_among may leave only references: the record says so, and does not say a learner lost."""
    from tests.analysis import _choice_root as cr

    rungs = {**RUNGS, "a": {**RUNGS["a"], "competes": False}, "b": {**RUNGS["b"], "competes": False}}
    rows = [_row(n, 0, s) for n, s in (("a", 0.9), ("b@seed0", 0.6), ("b@seed1", 0.6), ("floor", 0.5),
                                         ("ctl", 0.99))]
    got = _choose(rows, protocol="single_split", rungs=rungs)
    assert got["chosen"] == "floor"
    assert not cr.said(cr.BEAT_CHANCE, got["says"])
    assert any("no learner competed" in s for s in got["says"])
    # With b competing at 0.4 the floor beats a learner, and that is said.
    rows_low = [r if r["rung"] not in ("b@seed0", "b@seed1") else {**r, "score": 0.4} for r in rows]
    low = _choose(rows_low, protocol="single_split", rungs={**rungs, "b": RUNGS["b"]})
    assert low["chosen"] == "floor" and cr.said(cr.BEAT_CHANCE, low["says"])


@pytest.mark.parametrize("inner, words", [("holdout", leaderboard.INNER_HOLDOUT_PARTS),
                                          ("cv", leaderboard.INNER_CV_PARTS)])
def test_the_overall_choice_says_what_a_part_was_under_each_inner_scheme(inner, words):
    """The overall choice says what a part was: under inner holdout, the select part of one outer round; under
    inner cv, selection data in the inner rounds of the other K - 1 outer rounds."""
    from tests.analysis import _choice_root as cr

    rows = [_row("a", k, 0.9) for k in range(3)] + [_row("floor", k, 0.5) for k in range(3)]
    rungs = {k: RUNGS[k] for k in ("a", "floor")}
    got = leaderboard.overall_choice(rows, rungs=rungs, target=AUROC, protocol="nested_cv", seed=0, draw=_draw,
                                     selection_data="…", inner=inner)
    note = [s for s in got["says"] if s.startswith("the overall choice's performance is estimated")]
    assert len(note) == 1 and f"({words})" in note[0]
    assert cr.said(cr.SAME_PARTS, note)
    other = leaderboard.INNER_CV_PARTS if inner == "holdout" else leaderboard.INNER_HOLDOUT_PARTS
    assert other not in note[0]


@pytest.mark.parametrize("protocol", ["single_split", "nested_cv"])
def test_a_floor_chosen_after_every_learner_failed_is_not_said_to_beat_one(protocol):
    """Learners that could not be scored did not compete, so none was beaten."""
    from tests.analysis import _choice_root as cr

    rounds = range(1 if protocol == "single_split" else 3)
    rows = [_row("a", k, None, "failed", "one class only") for k in rounds]
    rows += [_row("floor", k, 0.5) for k in rounds]
    rungs = {k: RUNGS[k] for k in ("a", "floor")}
    got = _choose(rows, protocol=protocol, rungs=rungs)
    assert got["chosen"] == "floor"
    assert not cr.said(cr.BEAT_CHANCE, got["says"])
    assert any("every learner in the choice (a) failed to be scored" in s for s in got["says"])
    # One round scored is not enough under nested_cv, whose choice reads the mean over every round.
    if protocol == "nested_cv":
        partly = [_row("a", 0, 0.9)] + rows[1:]
        got = _choose(partly, protocol=protocol, rungs=rungs)
        assert got["chosen"] == "floor" and not cr.said(cr.BEAT_CHANCE, got["says"])


def test_a_job_that_chose_no_model_gives_its_own_reason_as_its_selection_score():
    """A job recorded failed at selection (``models.fit.NotChosen``) reads its runs entry's reason, never the
    run tree's; a final round is no outer round."""
    reason = "no setting of model 'kmeans' could be scored on its selection data in this round (2 tried), ..."
    runs_record = {"a": [{"outer": 0, "state": "failed", "failed_at": "selection", "run_id": None, "reason": reason,
                          "rounds": {"select": [], "refit": None}, "search": None},
                         {"outer": "final", "state": "failed", "run_id": None, "reason": "kept no model"}]}
    (score,) = leaderboard.selection_scores(runs_record, root="unused", scoring={}, inner_cv=False)
    assert score["status"] == "failed" and score["score"] is None and score["reason"] == reason
    (cv,) = leaderboard.selection_scores(runs_record, root="unused", scoring={}, inner_cv=True)
    assert cv["reason"] == reason


def test_every_round_choosing_and_no_rung_scored_in_every_round_chooses_nothing_overall():
    """Each round chooses among the rungs it could score; with no rung scored in every round none has a mean,
    nothing is chosen overall, and the procedure's row is still marked (each round chose)."""
    rows = [_row("a", 0, None, "failed", "unscorable"), _row("a", 1, 0.8),
            _row("floor", 0, 0.5), _row("floor", 1, None, "failed", "unscorable")]
    rungs = {k: RUNGS[k] for k in ("a", "floor")}
    got = _choose(rows, protocol="nested_cv", rungs=rungs)
    assert got["chosen"] is None and got["score"] is None
    assert [r["chosen"] for r in got["per_round"]] == ["floor", "a"]
    assert any(s.startswith("nothing was chosen overall: no competing rung was scored on the selection data in "
                            "every round") for s in got["says"])
    assert not any(s.startswith("nothing was chosen: ") for s in got["says"])
    marks = leaderboard.marks(got, rungs, protocol="nested_cv")
    assert marks == {"a": ("learner", "no_choice"), "floor": ("reference", "no_choice"),
                     leaderboard.OVERALL_RUNG: ("overall_choice", "chosen")}
    # A round that chose nothing leaves no procedure row to mark.
    stuck = _choose([_row("a", 0, None, "failed", "x"), _row("a", 1, 0.8)], protocol="nested_cv",
                    rungs={"a": RUNGS["a"]})
    assert leaderboard.OVERALL_RUNG not in leaderboard.marks(stuck, {"a": RUNGS["a"]}, protocol="nested_cv")
