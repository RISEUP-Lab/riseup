"""A novelty experiment's choice within each detector (``experiments.novelty.detector_choices``), its marks in
leaderboard (b) and the pairs its comparisons read, on invented selection scores.

The detectors with and without the season term sit in one experiment, and the forecaster is chosen within each
detector. The record's ``overall_choice`` stays the choice over every competing rung; each detector's choice reads
the same scores.
"""

from __future__ import annotations

import copy
import types

import pandas as pd
import pytest

from riseup.analysis import leaderboard
from riseup.experiments import novelty, pipeline
from riseup.models import experiment as ex
from riseup.models import search
from tests.models.novelty.test_experiment_spec import _switched

#: Each rung's selection score (``analysis.leaderboard.selection_scores``' rows), the comparator's the best.
SCORES = {"median0": 0.3, "median1": 0.5, "median2": 0.4, "population": 0.6}


def _plan(raw: dict):
    spec = ex.load_experiment(raw)
    counts = pd.DataFrame({"task_set": ["task_fit", "task_select"], "n_people": [3, 2]})
    return types.SimpleNamespace(spec=spec, novelty=types.SimpleNamespace(
        selection_label="task_fit+task_select", selection_subsets=("task_fit", "task_select"), counts=counts))


def _raw(**changes) -> dict:
    """Two detectors of forecasters (median0 and median2 with the term, median1 without) and a comparator."""
    raw = _switched(True, False, True, comparator=True)
    raw["rungs"]["median2"]["model"] = "median_weekend_forecaster"
    raw.update(copy.deepcopy(changes))
    return raw


def _scores(failed: tuple[str, ...] = ()) -> list[dict]:
    return [{"rung": name, "outer_round": 0, "score": None if name in failed else value,
             "status": "failed" if name in failed else "ok", "reason": "no configuration reached the budget"
             if name in failed else None, "setting": "0" * 16, "learner": f"learner-{name}", "task": "task-x"}
            for name, value in SCORES.items()]



def _choices(raw: dict, failed: tuple[str, ...] = ()):
    plan = _plan(raw)
    return plan, novelty.detector_choices(plan, None, scores=_scores(failed))


def test_each_detector_chooses_among_its_own_rungs_and_the_overall_choice_stays_over_every_rung():
    plan, choices = _choices(_raw())
    assert list(choices) == ["season", "idiographic", "comparator"]
    assert {name: entry["choice"]["chosen"] for name, entry in choices.items()} == {
        "season": "median2", "idiographic": "median1", "comparator": "population"}
    assert choices["season"]["choice"]["among"] == ["median0", "median2"]
    assert set(choices["season"]["choice"]["rungs"]) == {"median0", "median2"}
    assert choices["season"]["rungs"] == ["median0", "median2"] and choices["season"]["common_mode"] is True
    assert choices["season"]["choice"]["says"] == [novelty.CHANCE_NOTE] and choices["season"]["says"] == []
    # The overall choice: every competing rung, by the same rule as pipeline.overall_choice's (one definition).
    overall = novelty.overall_choice(plan, None, scores=_scores())
    assert overall["chosen"] == "population" and overall["among"] == list(SCORES)
    rungs = pipeline.choice_rungs(plan.spec)
    made = leaderboard.overall_choice(
        _scores(), rungs=rungs, target={"name": "improvement_over_chance", "level": "episode",
                                        "greater_is_better": True},
        protocol="single_split", seed=0, draw=search.choose, selection_data="task_fit+task_select")
    # The choice as the one rule makes it, each number then under its own name (the trial's score kept beside).
    assert {k: overall[k] for k in ("chosen", "among", "tied")} == {k: made[k] for k in ("chosen", "among", "tied")}
    assert overall == novelty.name_scores(made, _scores(), rungs) and overall["trial_score"] == made["trial_score"]


def test_leaderboard_b_marks_each_rungs_place_in_its_detectors_choice():
    plan, choices = _choices(_raw())
    marks = novelty.detector_marks(choices, pipeline.choice_rungs(plan.spec), protocol="single_split")
    assert marks == {"median0": ("learner", "not_chosen"), "median2": ("learner", "chosen"),
                     "median1": ("learner", "chosen"), "population": ("learner", "chosen")}


def test_a_record_with_one_detector_marks_as_the_overall_choice_does():
    raw = _switched(True, True)
    raw["rungs"]["median1"]["model"] = "median_weekend_forecaster"
    plan = _plan(raw)
    scores = [s for s in _scores() if s["rung"] in ("median0", "median1")]
    choices = novelty.detector_choices(plan, None, scores=scores)
    overall = novelty.overall_choice(plan, None, scores=scores)
    rungs = pipeline.choice_rungs(plan.spec)
    assert list(choices) == ["season"] and choices["season"]["choice"]["chosen"] == overall["chosen"] == "median1"
    assert novelty.detector_marks(choices, rungs, protocol="single_split") == leaderboard.marks(
        overall, rungs, protocol="single_split")
    assert novelty.detector_pairs(choices) == []              # no comparison among one detector's forecasters


def test_a_detector_choose_among_leaves_out_has_no_choice_and_enters_no_pair():
    plan, choices = _choices(_raw(choose_among=["median0", "median2", "population"]))
    assert choices["idiographic"]["choice"] is None
    assert choices["idiographic"]["says"] == [novelty.NO_DETECTOR_CHOICE]
    marks = novelty.detector_marks(choices, pipeline.choice_rungs(plan.spec), protocol="single_split")
    assert marks["median1"] == ("learner", "not_competing")
    assert novelty.detector_pairs(choices) == [("median2", "population")]


def test_a_detector_whose_rungs_could_not_be_scored_chose_nothing():
    plan, choices = _choices(_raw(), failed=("median1",))
    assert choices["idiographic"]["choice"]["chosen"] is None
    marks = novelty.detector_marks(choices, pipeline.choice_rungs(plan.spec), protocol="single_split")
    assert marks["median1"] == ("learner", "no_choice")
    assert novelty.detector_pairs(choices) == [("median2", "population")]


def test_the_comparisons_pair_the_detectors_chosen_rungs_in_the_detectors_order():
    _, choices = _choices(_raw())
    assert novelty.detector_pairs(choices) == [("median2", "median1"), ("median2", "population"),
                                               ("median1", "population")]


@pytest.mark.parametrize("raw", [_raw(), _switched(None, None, term=False)])
def test_every_rung_is_in_exactly_one_detector(raw):
    plan = _plan(raw)
    from riseup.models.novelty import experiment as novelty_experiment

    held = [r for d in novelty_experiment.detectors(plan.spec).values() for r in d.rungs]
    assert sorted(held) == sorted(r.base for r in plan.spec.rungs)


def test_a_tie_across_detectors_gives_the_overall_choices_rung_to_its_detector():
    """Three rungs tied on the selection data across two detectors (median0 and median2 of the season detector, the
    comparator's population): the overall choice draws among the three and the season detector among its two, with
    the one seed, and the two draws part (seed 1: median2 overall, median0 for the detector alone). The season
    detector takes the overall choice's rung, which is its own and among its tied ones; the comparator's own draw
    stands."""
    raw = _raw(seed=1)
    plan = _plan(raw)
    scores = [{**row, "score": {"median0": 0.6, "median1": 0.3, "median2": 0.6, "population": 0.6}[row["rung"]]}
              for row in _scores()]
    overall = novelty.overall_choice(plan, None, scores=scores)
    assert overall["chosen"] == "median2" and overall["tied"] == ["median0", "median2", "population"]
    assert search.choose([0.6, 0.6], greater_is_better=True, seed=1)[0] == 0       # the detector's own draw: median0
    choices = novelty.detector_choices(plan, None, scores=scores)
    season = choices["season"]["choice"]
    assert season["chosen"] == "median2" and season["tied"] == ["median0", "median2"]
    assert season["per_round"][0]["chosen"] == "median2" and season["score"] == 0.6
    assert season["says"] == [novelty.CHANCE_NOTE, novelty.TIE_TAKEN_NOTE]
    assert choices["comparator"]["choice"]["chosen"] == "population"
    assert choices["comparator"]["choice"]["says"] == [novelty.CHANCE_NOTE]
    assert novelty.detector_choices(plan, None, scores=scores, overall=overall) == choices
    marks = novelty.detector_marks(choices, pipeline.choice_rungs(plan.spec), protocol="single_split")
    assert marks["median2"] == ("learner", "chosen") and marks["median0"] == ("learner", "not_chosen")
