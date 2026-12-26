"""What a novelty record states by name: its one alpha, the store's worn-hour rule, the choice's score and the
development set. Each on hand-written plans, choices and records."""

from __future__ import annotations

import dataclasses
import inspect
import json
import types

import numpy as np
import pandas as pd
import pytest

from riseup.analysis import experiment as analysis_experiment
from riseup.analysis.io import results as results_store
from riseup.experiments import novelty
from riseup.preprocessing.io import canonical

FIT, SELECT, EVALUATE = "task_fit", "task_select", "task_evaluate"


def _plan(people: dict[str, int], selection=(FIT, SELECT), root=None) -> types.SimpleNamespace:
    counts = pd.DataFrame({"task_set": pd.array(list(people), dtype="string"), "n_people": list(people.values())})
    plan = types.SimpleNamespace(root=root, filesystem=None)
    plan.novelty = types.SimpleNamespace(selection_subsets=tuple(selection), counts=counts,
                                         selection_label="+".join(selection))
    return plan


# --- one alpha -------------------------------------------------------------------------------------------------------


def test_every_interval_of_the_record_reads_the_one_alpha():
    """The record step writes no alpha of its own: the intervals and the comparisons read ``ALPHA``."""
    source = inspect.getsource(novelty)
    assert "0.05" not in source
    assert source.count("analysis_experiment.ALPHA") == 2 and analysis_experiment.ALPHA == 0.05


# --- the store's worn-hour rule --------------------------------------------------------------------------------------


def test_the_record_states_the_stores_worn_hour_rule_from_its_build_record(tmp_path):
    path = canonical.build_record_path(tmp_path)
    path.parent.mkdir(parents=True)
    build = {"build_id": "b" * 32, "complete": True, "runner": "invented",
             "settings": {"wear_rule": "any_signal", "batch_size": 10}, "fingerprint": "sha256:00"}
    path.write_text(json.dumps(build), encoding="utf-8", newline="\n")
    entry = novelty.store_entry(_plan({SELECT: 3}, root=tmp_path))
    assert entry["wear_rule"] == "any_signal" and entry["says"] == novelty.STORE_NOTE
    assert {k: entry[k] for k in ("build_id", "complete", "runner", "settings", "fingerprint")} == build


def test_a_store_with_no_build_record_or_no_rule_states_none(tmp_path):
    entry = novelty.store_entry(_plan({SELECT: 3}, root=tmp_path))
    assert entry["wear_rule"] is None and entry["build_id"] is None and entry["settings"] is None
    path = canonical.build_record_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"build_id": "b" * 32, "complete": True}), encoding="utf-8", newline="\n")
    assert novelty.store_entry(_plan({SELECT: 3}, root=tmp_path))["wear_rule"] is None


# --- the groups the main detector is described by ---------------------------------------------------------------------


def test_the_start_groups_columns_are_read_and_checked_from_the_participants_file(tmp_path):
    """Nobody here is "Other", so the value is named; Person D, outside the task, is not read. A column the file lacks,
    a value of another kind and a year of birth that is no number are each refused, naming the field."""
    pd.DataFrame({"participant_id": ["A", "B", "C", "D"], "sex": ["Female", "Male", "Male", "Other"],
                  "year_of_birth": [1978, 1960, 1950, 1990], "own_device": [True, False, True, True]}).to_parquet(
        tmp_path / "participants.parquet", index=False)

    def read(fields):
        plan = types.SimpleNamespace(root=tmp_path, filesystem=None, spec=types.SimpleNamespace(
            novelty={} if fields is None else {"start_groups": fields}))
        plan.task_units = types.SimpleNamespace(units=pd.DataFrame({"participant_id": ["A", "B", "C", "A"]}))
        return novelty.start_groups(plan)

    assert read(None) is None
    fields = {"sex": {"column": "sex", "groups": {"female": ["Female"], "male": ["Male"], "other": ["Other"]}},
              "age": {"column": "year_of_birth", "ages": [45, 65]}}
    groupings, columns, entry = read(fields)
    assert groupings == fields and sorted(columns["participant_id"]) == ["A", "B", "C"]
    assert entry["unheld"] == {"sex": ["Other"]} and entry["groupings"] == fields
    assert entry["says"] == novelty.START_GROUPS_NOTE and entry["participants_fingerprint"]
    json.dumps(entry)                                                        # the record holds it as JSON
    for field, message in (({"g": {"column": "site", "groups": {"a": ["x"]}}}, "start_groups: .*no column 'site'"),
                           ({"g": {"column": "own_device", "groups": {"a": ["yes"]}}}, "^start_groups 'g'.*match nobody"),
                           ({"g": {"column": "sex", "ages": [45]}}, "start_groups: .*'sex' is read for a number")):
        with pytest.raises(ValueError, match=message):
            read(field)


def test_what_the_record_says_of_the_store_moves_no_id():
    record = {"spec": {"budget": {"strict": 1.0}}, "units": {"units_hash": "u"}, "cohort": "invented",
              "runs": {}, "canonical_build_id": "b" * 32}
    said = {**record, "novelty": {"store": {"wear_rule": "any_signal"}, "development": {"subset": SELECT}}}
    assert results_store.compute_experiment_id(said) == results_store.compute_experiment_id(record)


def test_the_table_of_the_controls_care_is_read_and_checked_before_a_fit(tmp_path):
    """The split's table is read for the task's labelling, and the entry says what each characteristic is and which
    table was read. A split without the table, a characteristic it lacks and a rule of the other kind are each refused,
    naming the field."""
    from riseup.preprocessing.outcomes import control_care, split_files

    people = pd.DataFrame({"participant_id": list("ABC"), "pretrain_set": "pretrain_held_out", "task_fold": 0})
    sets = pd.DataFrame({"set_id": [1, 1, 1], "task": "state", "labelling": "low_mood", "case_state": "low",
                         "role": ["case", "control", "control"], "participant_id": list("ABC"), "rank": [0, 1, 2],
                         "window_start": pd.Timestamp("2024-01-01"), "window_end": pd.Timestamp("2024-01-07")})
    split_files.freeze_split(tmp_path, "invented_v1", people, provenance={}, matched_sets=sets)

    def read(rules):
        plan = types.SimpleNamespace(root=tmp_path, filesystem=None, spec=types.SimpleNamespace(
            novelty={} if rules is None else {"control_groups": rules},
            task=types.SimpleNamespace(split="invented_v1", labelling="low_mood")))
        return novelty.control_groups(plan)

    assert read(None) is None
    with pytest.raises(ValueError, match="^control_groups: split 'invented_v1' has no table of its controls' care"):
        read({"visit_days": "thirds"})
    version = control_care.write_control_care(
        tmp_path, split_files.read_frozen_split(tmp_path, "invented_v1"),
        pd.DataFrame({"set_id": [1, 1], "participant_id": ["B", "C"], "name": "visit_days", "value": [3.0, 8.0]}),
        characteristics={"visit_days": control_care.Characteristic("number", "days with a visit", ("low_mood",))},
        source={"release": "R1"})
    rules, table, entry = read({"visit_days": "thirds"})
    assert rules == {"visit_days": "thirds"} and table["visit_days"].tolist() == [3.0, 8.0]
    assert entry["says"] == novelty.CONTROL_GROUPS_NOTE and entry["version"] == version
    assert entry["characteristics"] == {"visit_days": {"rule": "thirds", "kind": "number",
                                                       "description": "days with a visit"}}
    assert entry["source"] == {"release": "R1"} and entry["labelling"] == "low_mood" and entry["matching_hash"]
    json.dumps(entry)                                                        # the record holds it as JSON
    for field, message in (({"treated": "yes_no"}, "control_groups: .*holds no 'treated'"),
                           ({"visit_days": "yes_no"}, "control_groups: .*of kind 'number'")):
        with pytest.raises(ValueError, match=message):
            read(field)


def test_the_table_of_the_controls_windows_is_read_and_checked_before_a_fit(tmp_path):
    """As the table of their care. The entry says how each kind named is read, which windows it leaves out and what they
    are, and which table of which split was read; a split without the table, a name it lacks for the task's labelling and
    windows that others leave out are each refused, naming the field."""
    from riseup.preprocessing.outcomes import control_windows, split_files

    people = pd.DataFrame({"participant_id": list("ABC"), "pretrain_set": "pretrain_held_out", "task_fold": 0})
    sets = pd.DataFrame({"set_id": [1, 1, 1, 2, 2], "task": "state",
                         "labelling": ["low_mood"] * 3 + ["infection"] * 2, "case_state": "low",
                         "role": ["case", "control", "control", "case", "control"], "participant_id": list("ABCAB"),
                         "rank": [0, 1, 2, 0, 1], "window_start": pd.Timestamp("2024-01-01"),
                         "window_end": pd.Timestamp("2024-01-07")})
    split_files.freeze_split(tmp_path, "invented_v1", people, provenance={}, matched_sets=sets)

    def read(names):
        plan = types.SimpleNamespace(root=tmp_path, filesystem=None, spec=types.SimpleNamespace(
            novelty={} if names is None else {"control_windows": names},
            task=types.SimpleNamespace(split="invented_v1", labelling="low_mood")))
        return novelty.control_windows(plan)

    assert read(None) is None
    with pytest.raises(ValueError, match="^control_windows: split 'invented_v1' has no table of its controls' windows"):
        read(["before_exam"])
    kinds = {"before_exam": control_windows.ControlWindows("within_person", "10 days before an exam", ("low_mood",),
                                                           "near_exam"),
             "near_exam": control_windows.ControlWindows("left_out", "to any exam's day", ("low_mood",)),
             "new_job": control_windows.ControlWindows("false_alarms", "30 days from a new job", ("infection",))}
    frozen = split_files.read_frozen_split(tmp_path, "invented_v1")
    version = control_windows.write_control_windows(
        tmp_path, frozen, pd.DataFrame({"participant_id": ["B", "B", "B"], "name": ["before_exam", "near_exam", "new_job"],
                                        "window_start": pd.to_datetime(["2024-03-01", "2024-03-01", "2024-06-01"]),
                                        "window_end": pd.to_datetime(["2024-03-10", "2024-03-11", "2024-06-30"])}),
        windows=kinds, source={"release": "R1"})
    declared, rows, entry = read(["before_exam"])
    assert declared == {"before_exam": kinds["before_exam"]} and rows["name"].tolist() == ["before_exam", "near_exam"]
    assert entry == {
        "says": novelty.CONTROL_WINDOWS_NOTE, "labelling": "low_mood", "version": version, "split": "invented_v1",
        "assignment_hash": frozen.assignment_hash, "matching_hash": frozen.record[split_files.MATCHING_RECORD_KEY],
        "source": {"release": "R1"},
        "windows": {"before_exam": {"rule": "within_person", "description": "10 days before an exam",
                                    "labellings": ["low_mood"], "left_out": "near_exam"}},
        "left_out": {"near_exam": {"rule": "left_out", "description": "to any exam's day", "labellings": ["low_mood"],
                                   "left_out": None}}}
    json.dumps(entry)                                                        # the record holds it as JSON
    for names, message in ((["new_job"], "control_windows: .*holds no 'new_job' windows of the controls of 'low_mood'"),
                           (["before_exam", "holiday"], "control_windows: .*holds no 'holiday'"),
                           (["near_exam"], "control_windows: 'near_exam' is of rule 'left_out'")):
        with pytest.raises(ValueError, match=message):
            read(names)


# --- the development set ---------------------------------------------------------------------------------------------


def test_a_split_with_nobody_in_task_fit_is_read_once_under_task_selects_name():
    plan = _plan({SELECT: 40, EVALUATE: 20})                    # no row for task_fit: nobody with a span
    assert novelty.development_label(plan) == SELECT
    assert novelty.subsets_read(plan, sealed=True) == [(SELECT, (FIT, SELECT))]
    assert [label for label, _ in novelty.subsets_read(plan)] == [SELECT, EVALUATE]
    assert novelty.development_label(_plan({FIT: 0, SELECT: 40})) == SELECT


def test_where_task_fit_holds_people_the_two_sets_are_read_as_before():
    plan = _plan({FIT: 60, SELECT: 40, EVALUATE: 20})
    assert novelty.development_label(plan) == "task_fit+task_select"
    assert novelty.subsets_read(plan, sealed=True) == [("task_fit+task_select", (FIT, SELECT)), (SELECT, (SELECT,))]
    across = _plan({FIT: 60, SELECT: 40}, selection=(SELECT,))  # a model fitted across people chooses on task_select
    assert novelty.subsets_read(across, sealed=True) == [(SELECT, (SELECT,))]


def test_a_reader_finds_the_development_set_by_the_name_the_record_states():
    assert novelty.development_subset({"development": {"subset": SELECT}}, (FIT, SELECT)) == SELECT
    assert novelty.development_subset({}, (FIT, SELECT)) == "task_fit+task_select"   # a record that states none


# --- the choice's score ----------------------------------------------------------------------------------------------


def _choice() -> dict:
    """Two rungs: ``a`` improves by 0.2 with more false alarms (trial score 0.15), ``b`` by 0.1 (0.09)."""
    def rung(score):
        return {"role": "learner", "model": "m", "competes": True, "learner": "l", "mean": score,
                "rounds": [{"outer_round": 0, "setting": "s", "status": "ok", "reason": None, "score": score}]}
    return {"among": ["a", "b"], "chosen": "a", "score": 0.15, "tied": [],
            "per_round": [{"outer_round": 0, "chosen": "a", "score": 0.15, "tied": []}],
            "target": {"name": "improvement_over_chance", "level": "episode", "greater_is_better": True},
            "selection_data": SELECT, "rungs": {"a": rung(0.15), "b": rung(0.09)}, "says": []}


SCORES = [{"rung": "a", "outer_round": 0, "score": 0.15, "measure": 0.2, "status": "ok"},
          {"rung": "b", "outer_round": 0, "score": 0.09, "measure": 0.1, "status": "ok"}]
RUNGS = {"a": {"seeds": ["a"]}, "b": {"seeds": ["b"]}}


def test_the_choices_score_is_the_measure_its_target_names_and_the_trials_score_has_its_own_name():
    choice = novelty.name_scores(_choice(), SCORES, RUNGS)
    assert choice["chosen"] == "a" and choice["among"] == ["a", "b"]           # the choice is as it was made
    assert choice["score"] == 0.2 and choice["trial_score"] == 0.15
    assert choice["per_round"][0]["score"] == 0.2 and choice["per_round"][0]["trial_score"] == 0.15
    assert choice["rungs"]["b"]["mean"] == 0.1 and choice["rungs"]["b"]["trial_mean"] == 0.09
    assert choice["rungs"]["b"]["rounds"][0] == {"outer_round": 0, "setting": "s", "status": "ok", "reason": None,
                                                 "score": 0.1, "trial_score": 0.09}
    assert choice["score_says"] == novelty.TRIAL_SCORE_NOTE


def test_a_rung_that_was_not_scored_and_a_choice_of_nothing_keep_no_number():
    choice = _choice()
    choice["rungs"]["b"]["mean"] = choice["rungs"]["b"]["rounds"][0]["score"] = None
    choice["rungs"]["b"]["rounds"][0]["status"] = "failed"
    named = novelty.name_scores(choice, SCORES[:1], RUNGS)
    assert named["rungs"]["b"]["mean"] is None and named["rungs"]["b"]["rounds"][0]["score"] is None
    nothing = _choice()
    nothing.update(chosen=None, score=None, per_round=[{"outer_round": 0, "chosen": None, "score": None, "tied": []}])
    named = novelty.name_scores(nothing, SCORES, RUNGS)
    assert named["score"] is None and named["trial_score"] is None and named["per_round"][0]["score"] is None


def test_a_round_whose_entry_holds_no_such_measure_keeps_the_trials_score_under_both_names():
    scores = [dict(row, measure=None) for row in SCORES]
    choice = novelty.name_scores(_choice(), scores, RUNGS)
    assert choice["score"] == choice["trial_score"] == pytest.approx(0.15)


# --- a reading's controls --------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class _Layout:
    """What ``_paired`` reads of a layout: its people, who is a control, and the pairs placed on it."""

    n_people: int
    controls: np.ndarray
    pairs: object = None

    def with_pairs(self, matched, units):
        placed, refused = matched
        return dataclasses.replace(self, pairs=types.SimpleNamespace(
            control=np.asarray(placed, dtype="int64"), refused_control=np.asarray(refused, dtype="int64")))


def _lay() -> _Layout:
    return _Layout(n_people=5, controls=np.array([False, True, True, True, False]))   # the task's controls: 1, 2, 3


@pytest.mark.parametrize("own", [True, False])
def test_a_readings_controls_are_those_matched_to_its_own_starts_whichever_sets_pair_it(own):
    """The reading pairs two starts with persons 1 and 3; person 2's start is left out and takes her with it, out of
    the false alarms too: with sets of its own, and with the task's sets alike."""
    pairs = {"reading": (([1, 3, 1], []), own, {"controls": novelty.PAIRS_CONTROLS})}
    lay = novelty._paired(_lay(), pairs, "reading", None)
    assert lay.controls.tolist() == [False, True, False, True, False]


def test_a_control_whose_pair_is_refused_stays_in_the_false_alarms_while_its_start_is_read():
    """Person 3 is not cold on one hot day of the case's, so the pair is not read; her start is, and her other cold
    days still count. A refused control outside the layout (-1) has no row to count."""
    pairs = {"reading": (([1], [3, -1]), True, {"controls": novelty.PAIRS_CONTROLS})}
    lay = novelty._paired(_lay(), pairs, "reading", None)
    assert lay.controls.tolist() == [False, True, False, True, False]


def test_a_reading_none_of_whose_starts_holds_a_pair_has_no_control_unless_the_split_has_no_matched_sets():
    none = novelty._paired(_lay(), {"reading": (None, False, {"controls": novelty.NO_CONTROLS})}, "reading", None)
    assert not none.controls.any()
    unmatched = novelty._paired(_lay(), {"reading": (None, False, {"controls": novelty.TASK_CONTROLS})}, "reading",
                                None)
    assert unmatched.controls.tolist() == _lay().controls.tolist()
    assert novelty._paired(_lay(), {}, "reading", None).controls.tolist() == _lay().controls.tolist()


# --- the choice a run reached ----------------------------------------------------------------------------------------


def _made(threshold: float = 2.5, chosen: str = "a") -> tuple[dict, dict]:
    detector = {"round": "task-x/learner-y/setting-z/round-1", "rule": "alarm_policy", "policy": {"policy": "cusum"},
                "top_m": 1, "threshold": threshold, "quiet_period_days": 90, "budget": 1.0,
                "budgets": {"1": threshold, "2": 2.0}}
    record = {"detectors": {"a": detector, "b": dict(detector, top_m=2)},
              "detector_choices": {"idiographic": {"choice": {"chosen": chosen}}, "season": {"choice": None}},
              "record_step": {"seconds": 3.0}}
    return record, {"chosen": chosen, "score": 0.2}


def test_two_runs_that_reach_the_same_settings_and_thresholds_made_the_same_choice():
    """Whatever else the record holds (its timings, its scores), and as JSON reads a recorded one back."""
    first, again = novelty.choice_of(*_made()), novelty.choice_of(*_made())
    again_record, again_overall = _made()
    again_record["record_step"] = {"seconds": 99.0}
    again_overall["score"] = 0.21
    assert first == again == novelty.choice_of(json.loads(json.dumps(again_record)), again_overall)
    assert first["settings"]["a"]["budgets"] == {"1": 2.5, "2": 2.0} and first["detectors"]["season"] is None


@pytest.mark.parametrize("changed", [dict(threshold=2.6), dict(chosen="b")])
def test_another_threshold_or_another_chosen_rung_is_another_choice(changed):
    assert novelty.choice_of(*_made(**changed)) != novelty.choice_of(*_made())


def test_a_record_that_holds_no_choice_is_no_runs_choice():
    assert novelty.choice_of({}, None) != novelty.choice_of(*_made())
