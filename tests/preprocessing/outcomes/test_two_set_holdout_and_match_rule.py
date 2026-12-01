"""The outcome contract's additions for a study that fits nothing across the people it scores.

- A **two-set holdout**: a frozen split may declare its task sets as ``task_select`` (a development set) and
  ``task_evaluate`` (an evaluation set), ``task_fit`` empty, in its freeze record; the gate accepts the empty set only
  under the declaration, and ``task_fold`` mirrors the two sets so matched sets read as on any split.
- The matched sets' optional ``match_rule`` column: kept by the gate, the same on every row of a set, fingerprinted
  where present; a file without it reads and hashes exactly as before.
- The label versions a split's roles were drawn on, checked by a reader of those labellings.

A split frozen before task sets could be declared (three task sets made from five folds, a legacy record, matched
sets without ``match_rule``) behaves exactly as before: the last tests pin it.
"""

from __future__ import annotations

import hashlib
import json

import pandas as pd
import pytest

from riseup.preprocessing.outcomes import split_files, splits


def _two_set_frame():
    """Ten people: four in the pool, three in the development set, two in the evaluation set, one with no set."""
    rows = [("p1", "pretrain_fit", None), ("p2", "pretrain_fit", None), ("p3", "pretrain_fit", None),
            ("p4", "pretrain_select", None),
            ("d1", "pretrain_held_out", "task_select"), ("d2", "pretrain_held_out", "task_select"),
            ("d3", "pretrain_held_out", "task_select"),
            ("e1", "pretrain_held_out", "task_evaluate"), ("e2", "pretrain_held_out", "task_evaluate"),
            ("x1", None, None)]
    task_set = pd.array([r[2] for r in rows], dtype="string")
    return pd.DataFrame({
        "participant_id": pd.array([r[0] for r in rows], dtype="string"),
        "pretrain_set": pd.array([r[1] for r in rows], dtype="string"),
        "task_set": task_set,
        "task_fold": pd.array([None if pd.isna(s) else splits.TWO_TASK_SET_FOLDS[s] for s in task_set], dtype="Int64"),
    })


def _sets(rows, *, match_rule=None):
    """rows: (set_id, role, participant_id, rank); one hot window, 1-7 Jan 2022, on every row."""
    frame = pd.DataFrame({
        "set_id": [r[0] for r in rows], "task": "state", "labelling": "study_b",
        "case_state": "hot_test_first_day", "role": [r[1] for r in rows],
        "participant_id": pd.array([r[2] for r in rows], dtype="string"), "rank": [r[3] for r in rows],
        "window_start": pd.Timestamp("2022-01-03"), "window_end": pd.Timestamp("2022-01-09"),
    })
    if match_rule is not None:
        frame[splits.MATCH_RULE_COLUMN] = match_rule
    return frame


SETS = [(0, "case", "d1", 0), (0, "control", "d2", 1), (1, "case", "e1", 0), (1, "control", "e2", 1),
        (2, "case", "d3", 0)]                                    # set 2: a start kept without a control


def _freeze(tmp_path, frame=None, **kwargs):
    kwargs = {"task_sets": splits.TWO_TASK_SETS, "provenance": {"strategy": "supplied"}, **kwargs}
    return split_files.freeze_split(tmp_path, "novel_v1", _two_set_frame() if frame is None else frame, **kwargs)


# --- the two-set declaration ----------------------------------------------------------------------------------------


def test_a_declared_two_set_split_freezes_and_reads_back_with_its_matched_sets(tmp_path):
    record = _freeze(tmp_path, matched_sets=_sets(SETS, match_rule=[0, 0, 1, 1, 3]))
    assert record[split_files.TASK_SETS_RECORD_KEY] == ["task_select", "task_evaluate"]
    frozen = split_files.read_frozen_split(tmp_path, "novel_v1")
    assert frozen.declared_task_sets == splits.TWO_TASK_SETS and frozen.subsets_frozen
    assert sorted(frozen.task_sets.value_counts().items()) == [("task_evaluate", 2), ("task_select", 3)]
    assert frozen.task_folds.to_dict() == {"d1": 1, "d2": 1, "d3": 1, "e1": 0, "e2": 0}
    sets = split_files.read_matched_sets(frozen, tmp_path)
    assert sets[splits.MATCH_RULE_COLUMN].tolist() == [0, 0, 1, 1, 3]
    assert str(sets[splits.MATCH_RULE_COLUMN].dtype) == "int8"
    # Freezing the same split again writes nothing.
    report = {}
    _freeze(tmp_path, matched_sets=_sets(SETS, match_rule=[0, 0, 1, 1, 3]), report=report)
    assert report == {"written": False, "unchanged": True}


def test_without_the_declaration_an_empty_task_fit_is_still_refused(tmp_path):
    with pytest.raises(ValueError, match=r"holds nobody in \['task_fit'\].*declares"):
        _freeze(tmp_path, task_sets=None)
    # Nor does a file frozen with the declaration read under a record that lost it.
    _freeze(tmp_path)
    record_path = tmp_path / "splits" / split_files.frozen_record_file("novel_v1")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    del record[split_files.TASK_SETS_RECORD_KEY]
    record_path.write_text(json.dumps(record), encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match="holds nobody in"):
        split_files.read_frozen_split(tmp_path, "novel_v1")


def test_under_the_declaration_task_fit_is_refused_and_both_sets_need_people(tmp_path):
    frame = _two_set_frame()
    frame.loc[frame["participant_id"] == "d3", "task_set"] = "task_fit"
    with pytest.raises(ValueError, match="not among.*two-set holdout"):
        _freeze(tmp_path, frame=frame)
    frame = _two_set_frame().drop(columns="task_fold")
    frame.loc[frame["task_set"] == "task_evaluate", "task_set"] = "task_select"
    with pytest.raises(ValueError, match=r"holds nobody in \['task_evaluate'\]; a two-set holdout"):
        _freeze(tmp_path, frame=frame)


def test_under_the_declaration_task_fold_mirrors_the_task_sets(tmp_path):
    frame = _two_set_frame()
    frame.loc[frame["participant_id"] == "e1", "task_fold"] = 1
    with pytest.raises(ValueError, match="mirrors its task_set.*1 participant"):
        _freeze(tmp_path, frame=frame)


def test_only_the_three_sets_or_the_two_of_a_holdout_can_be_declared():
    assert splits.check_task_set_declaration(None) == splits.TASK_SETS
    assert splits.check_task_set_declaration(["task_evaluate", "task_select"]) == splits.TWO_TASK_SETS
    for bad in (["task_fit", "task_evaluate"], ["task_select"], "task_select", ["select", "evaluate"]):
        with pytest.raises(ValueError, match="declare"):
            splits.check_task_set_declaration(bad)


def test_a_matched_set_never_spans_the_development_and_evaluation_sets(tmp_path):
    across = [(0, "case", "d1", 0), (0, "control", "e1", 1)]
    with pytest.raises(ValueError, match="different outer folds"):
        _freeze(tmp_path, matched_sets=_sets(across))


# --- match_rule -------------------------------------------------------------------------------------------------------


def test_match_rule_is_hashed_where_present_and_a_file_without_it_hashes_as_before():
    plain = _sets(SETS)
    assert splits.matched_sets_hash(plain) == _hash_before_match_rule(plain)
    ruled = _sets(SETS, match_rule=[0, 0, 1, 1, 3])
    assert splits.matched_sets_hash(ruled) != splits.matched_sets_hash(plain)
    assert splits.matched_sets_hash(ruled) != splits.matched_sets_hash(_sets(SETS, match_rule=[0, 0, 2, 2, 3]))
    shuffled = ruled.sample(frac=1, random_state=3).reset_index(drop=True)
    assert splits.matched_sets_hash(shuffled) == splits.matched_sets_hash(ruled)


@pytest.mark.parametrize("rule, match", [
    ([0, 1, 1, 1, 3], "different match_rule"),                  # set 0's case and control disagree
    ([0, 0, 4, 4, 3], r"not among \[0, 1, 2, 3\]"),
    ([0, 0, 1.5, 1.5, 3], "whole number"),
    ([0, 0, None, None, 3], "whole number"),
    (["0", "0", "1", "1", "3"], "whole number"),
])
def test_a_malformed_match_rule_is_refused(tmp_path, rule, match):
    with pytest.raises(ValueError, match=match):
        _freeze(tmp_path, matched_sets=_sets(SETS, match_rule=rule))


# --- the label versions -----------------------------------------------------------------------------------------------


def test_a_labelling_changed_after_the_freeze_is_refused_on_read(tmp_path):
    _freeze(tmp_path, provenance={"strategy": "supplied",
                                  split_files.LABEL_VERSIONS_KEY: {"study_b": "v-a", "study_b__hot3": "v-b"}})
    frozen = split_files.read_frozen_split(tmp_path, "novel_v1")
    split_files.check_label_versions(frozen, {"study_b": "v-a", "study_a": "anything"})
    with pytest.raises(ValueError, match=r"study_b__hot3 \(read v-c, frozen v-b\).*new split"):
        split_files.check_label_versions(frozen, {"study_b": "v-a", "study_b__hot3": "v-c"})


# --- a legacy split behaves exactly as before ------------------------------------------------------------------------


def _hash_before_match_rule(frame):
    """``splits.matched_sets_hash`` as it was before ``match_rule`` existed, restated to pin that nothing moved."""
    columns = ["set_id", "task", "labelling", "case_state", "role", "participant_id", "rank", "window_start",
               "window_end"]
    f = frame[columns].sort_values(["set_id", "rank"], kind="stable")
    text = {c: f[c].astype(str) for c in columns}
    for c in ("window_start", "window_end"):
        text[c] = pd.to_datetime(f[c]).dt.strftime("%Y-%m-%d")
    for c in ("set_id", "rank"):
        text[c] = f[c].astype("int64").astype(str)
    lines = text[columns[0]]
    for c in columns[1:]:
        lines = lines + "\t" + text[c]
    digest = hashlib.sha256()
    for line in lines:
        digest.update(f"{line}\n".encode())
    return digest.hexdigest()[:16]


def _legacy_split(tmp_path):
    """Five outer folds of held-out people, three task sets made from them, a legacy record, sets without a rule."""
    ids = [f"9{i:06d}" for i in range(30)]
    held = ids[:20]
    frame = pd.DataFrame({
        "participant_id": pd.array(ids, dtype="string"),
        "site": pd.array(["site_a"] * 30, dtype="string"),
        "pretrain_set": pd.array(["pretrain_held_out"] * 20 + ["pretrain_fit"] * 8 + ["pretrain_select"] * 2,
                                 dtype="string"),
        "held_reason": pd.array(["random"] * 20 + [None] * 10, dtype="string"),
        "task_fold": pd.array([i % 5 for i in range(20)] + [None] * 10, dtype="Int64"),
    })
    sets = pd.DataFrame({
        "set_id": [0, 0, 0], "task": "state", "labelling": "study_a", "case_state": "episode",
        "role": ["case", "control", "control"], "participant_id": pd.array([held[0], held[5], held[10]], dtype="string"),
        "rank": [0, 1, 2], "window_start": pd.to_datetime(["2022-01-01", "2022-02-01", "2022-03-01"]),
        "window_end": pd.to_datetime(["2022-04-01", "2022-05-01", "2022-06-01"]),
    })
    directory = tmp_path / "splits"
    directory.mkdir()
    frame.to_parquet(directory / "legacy_v1.parquet", index=False)
    sets.to_parquet(directory / "legacy_v1_matching.parquet", index=False)
    record = {"split": "legacy_v1", "file": "splits/legacy_v1.parquet",
              "assignment_hash": splits.assignment_hash(splits.parts_from_frame(frame)),
              split_files.FOLD_RECORD_KEY: splits.fold_assignment_hash(splits.folds_from_frame(frame)),
              split_files.MATCHING_RECORD_KEY: _hash_before_match_rule(sets)}
    (directory / split_files.FROZEN_RECORD_FILENAME).write_text(json.dumps(record), encoding="utf-8", newline="\n")
    return frame, sets


def test_a_legacy_split_reads_and_takes_its_task_sets_exactly_as_before(tmp_path):
    frame, sets = _legacy_split(tmp_path)
    frozen = split_files.read_frozen_split(tmp_path, "legacy_v1")
    assert frozen.declared_task_sets == splits.TASK_SETS
    read = split_files.read_matched_sets(frozen, tmp_path)
    assert list(read.columns) == list(splits.MATCHED_SET_COLUMNS)              # no match_rule appears
    assert splits.matched_sets_hash(read) == frozen.record[split_files.MATCHING_RECORD_KEY]
    # Task sets from its folds: three, each holding someone, added to the legacy record without overwrite.
    split_files.add_subsets(tmp_path, "legacy_v1")
    again = split_files.read_frozen_split(tmp_path, "legacy_v1")
    assert set(again.task_sets) == set(splits.TASK_SETS)
    assert split_files.TASK_SETS_RECORD_KEY not in again.record
    # Its frame with task_fit emptied is refused, as it always was: it declares no two-set holdout.
    emptied = again.frame.copy()
    emptied.loc[emptied["task_set"] == "task_fit", "task_set"] = "task_select"
    with pytest.raises(ValueError, match="holds nobody in"):
        split_files.check_split_frame(emptied, where="legacy_v1")
