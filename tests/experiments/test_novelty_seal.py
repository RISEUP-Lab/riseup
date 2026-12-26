"""The seal on ``task_evaluate`` across the experiments of one split (``experiments.novelty``), on invented records.

A record here is a ``record.json`` written by hand under ``analysis/``: the functions read nothing else of an
experiment, so no round is fitted.
"""

from __future__ import annotations

import json
import types

from riseup.analysis.io import results as results_store
from riseup.experiments import novelty

SPLIT, OTHER_SPLIT = "sp-0000000000000001", "sp-0000000000000002"
NODE_A = "task-depression-" + "a" * 16
NODE_B = "task-covid-" + "b" * 16


def _round(node: str) -> str:
    return f"{node}/learner-median-{'c' * 16}/setting-{'d' * 16}/round-0-{'e' * 16}"


def _write(root, analysis_id: str, *, split_id: str | None, node: str, evaluate: dict | None) -> None:
    record = {"spec": {}, "units": {}, "cohort": "invented", "split_id": split_id,
              "runs": {"median": [{"run_id": _round(node), "rounds": {"select": [_round(node)]}}]},
              "novelty": {} if evaluate is None else {"evaluate": evaluate}}
    folder = results_store.analysis_dir(root, analysis_id)
    folder.mkdir(parents=True)
    (folder / results_store.RECORD).write_text(json.dumps(record), encoding="utf-8", newline="\n")


def _plan(root, **novelty_fields):
    fields = {"unseal_evaluate": False, "choose_after_unseal": False, **novelty_fields}
    return types.SimpleNamespace(root=root, filesystem=None, split_id=SPLIT, novelty=types.SimpleNamespace(**fields))


def test_the_seal_names_every_unsealed_experiment_of_the_split_whatever_its_task_node(tmp_path):
    """Two conditions share a split's people, each on its own task node: unsealing one is named by the other's
    record, and an experiment on another split, or still sealed, or with no split, is not."""
    stamp = "2030-01-01T00:00:00+00:00"
    _write(tmp_path, "ex-" + "1" * 16, split_id=SPLIT, node=NODE_A, evaluate={"sealed": False, "unsealed_at": stamp})
    _write(tmp_path, "ex-" + "2" * 16, split_id=SPLIT, node=NODE_B, evaluate={"sealed": True})
    _write(tmp_path, "ex-" + "3" * 16, split_id=OTHER_SPLIT, node=NODE_A,
           evaluate={"sealed": False, "unsealed_at": stamp})
    _write(tmp_path, "ex-" + "4" * 16, split_id=None, node=NODE_A, evaluate={"sealed": False, "unsealed_at": stamp})
    _write(tmp_path, "ex-" + "5" * 16, split_id=SPLIT, node=NODE_B, evaluate=None)      # not a novelty experiment
    first = {"analysis_id": "ex-" + "1" * 16, "unsealed_at": stamp}
    assert novelty.unsealed_on_split(tmp_path, SPLIT) == [first]
    assert novelty.unsealed_on_split(tmp_path, None) == []
    # The record of the experiment on the other task node (the other condition) names it.
    seal = novelty.evaluate_seal(_plan(tmp_path), "ex-" + "2" * 16, {"split_id": SPLIT})
    assert seal["sealed"] is True and seal["unsealed_on_split"] == [first]
    assert "unsealed_on_task" not in seal
    # An experiment never lists itself, and stays unsealed with its first stamp.
    own = novelty.evaluate_seal(_plan(tmp_path), "ex-" + "1" * 16, {"split_id": SPLIT})
    assert own["sealed"] is False and own["unsealed_at"] == stamp and own["unsealed_on_split"] == []


def _experiment_plan(root, *, budget: float = 1.0, **novelty_fields):
    """A plan holding what an experiment's id hashes (``models.novelty.experiment.identity_fields``) and the seal's
    switches; ``budget`` stands for any setting of the spec, so another budget is another experiment."""
    plan = _plan(root, **novelty_fields)
    plan.spec = types.SimpleNamespace(raw={"budget": budget})
    plan.task_units = types.SimpleNamespace(record=lambda: {"units_hash": "u"})
    plan.cohort, plan.build_id = "invented", None
    return plan


def _record_it(root, plan, *, evaluate: dict | None = None) -> str:
    analysis_id = novelty.planned_id(plan)
    _write(root, analysis_id, split_id=SPLIT, node=NODE_A, evaluate=evaluate or {"sealed": True})
    return analysis_id


def test_nothing_is_refused_while_the_split_is_sealed(tmp_path):
    _write(tmp_path, "ex-" + "2" * 16, split_id=SPLIT, node=NODE_B, evaluate={"sealed": True})
    found = novelty.check_choice(_experiment_plan(tmp_path))
    assert found.unsealed == () and found.new_choice and not found.recorded and not found.fits_nothing
    assert novelty.check_choice(_experiment_plan(tmp_path), overwrite=True).fits_nothing is False


def test_a_new_choice_is_refused_once_the_split_is_unsealed_unless_the_flag_is_passed(tmp_path):
    import pytest

    stamp = "2030-01-01T00:00:00+00:00"
    opener = "ex-" + "1" * 16
    _write(tmp_path, opener, split_id=SPLIT, node=NODE_B, evaluate={"sealed": False, "unsealed_at": stamp})
    # No record under its id: it would choose now, whatever the flags of the run.
    for flags in ({}, {"overwrite": True}, {"rescore": True}):
        with pytest.raises(novelty.ChoiceAfterUnseal, match=f"{opener}.*has no record yet.*--choose-after-unseal"):
            novelty.check_choice(_experiment_plan(tmp_path), **flags)
    allowed = novelty.check_choice(_experiment_plan(tmp_path, choose_after_unseal=True))
    assert allowed.new_choice and not allowed.fits_nothing
    assert [u["analysis_id"] for u in allowed.unsealed] == [opener]
    # An experiment on another split is never refused by this one's unsealing.
    elsewhere = _experiment_plan(tmp_path)
    elsewhere.split_id = OTHER_SPLIT
    assert novelty.check_choice(elsewhere).unsealed == ()


def test_an_experiment_recorded_before_the_unsealing_is_rescored_and_never_refitted(tmp_path):
    import pytest

    plan = _experiment_plan(tmp_path, budget=2.0)
    mine = _record_it(tmp_path, plan)
    _write(tmp_path, "ex-" + "1" * 16, split_id=SPLIT, node=NODE_B,
           evaluate={"sealed": False, "unsealed_at": "2030-01-01T00:00:00+00:00"})
    rescored = novelty.check_choice(plan, rescore=True)
    assert rescored.analysis_id == mine and rescored.recorded and not rescored.new_choice
    assert not rescored.fits_nothing                              # a rescore fits nothing already
    assert novelty.check_choice(plan).fits_nothing is True        # neither flag: read, never fitted again
    with pytest.raises(novelty.ChoiceAfterUnseal, match="--overwrite would refit its rounds and search again"):
        novelty.check_choice(plan, overwrite=True)
    again = _experiment_plan(tmp_path, budget=2.0, choose_after_unseal=True)
    assert novelty.check_choice(again, overwrite=True).new_choice is True
    assert novelty.check_choice(again).fits_nothing is False      # the flag lets a missing round be fitted
    # The experiment that unsealed the split is held to the same rule: its own refit is a new choice.
    opener = _experiment_plan(tmp_path, budget=3.0)
    _record_it(tmp_path, opener, evaluate={"sealed": False, "unsealed_at": "2030-01-02T00:00:00+00:00"})
    with pytest.raises(novelty.ChoiceAfterUnseal):
        novelty.check_choice(opener, overwrite=True)


def test_the_record_states_a_choice_made_after_the_unsealing_and_a_rescore_keeps_the_statement(tmp_path):
    import pytest

    stamp = "2030-01-01T00:00:00+00:00"
    opener = {"analysis_id": "ex-" + "1" * 16, "unsealed_at": stamp}
    _write(tmp_path, opener["analysis_id"], split_id=SPLIT, node=NODE_B,
           evaluate={"sealed": False, "unsealed_at": stamp})
    record = {"split_id": SPLIT}
    # A choice recorded before stays unmarked when rescored, and unsealing it marks nothing.
    before = _experiment_plan(tmp_path, budget=2.0, unseal_evaluate=True)
    mine = _record_it(tmp_path, before)
    seal = novelty.evaluate_seal(before, mine, record, new_choice=False)
    assert seal["sealed"] is False and seal["chosen_after_unseal"] is None
    assert seal["unsealed_on_split"] == [opener]
    # A new choice: refused where the record is written too, and stated with the flag.
    late = _experiment_plan(tmp_path, budget=4.0)
    with pytest.raises(novelty.ChoiceAfterUnseal):
        novelty.evaluate_seal(late, novelty.planned_id(late), record, new_choice=True)
    late = _experiment_plan(tmp_path, budget=4.0, choose_after_unseal=True)
    seal = novelty.evaluate_seal(late, novelty.planned_id(late), record, new_choice=True)
    assert seal["sealed"] is True
    assert seal["chosen_after_unseal"]["unsealed"] == [opener]
    assert seal["chosen_after_unseal"]["says"] == novelty.CHOSEN_AFTER_UNSEAL_NOTE and seal["chosen_after_unseal"]["at"]
    # Rescored later without the flag, the record keeps its statement.
    late_id = _record_it(tmp_path, late, evaluate=seal)
    kept = novelty.evaluate_seal(_experiment_plan(tmp_path, budget=4.0), late_id, record, new_choice=False)
    assert kept["chosen_after_unseal"] == seal["chosen_after_unseal"]
    # While nothing is unsealed a new choice is unmarked.
    assert novelty.evaluate_seal(_experiment_plan(tmp_path), "ex-" + "9" * 16, {"split_id": OTHER_SPLIT},
                                 new_choice=True)["chosen_after_unseal"] is None
