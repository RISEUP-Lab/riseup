"""The frozen split: ``data/split_files.py``, its pure half in ``data/splits.py``, and the reader's use of it."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from riseup.preprocessing.outcomes import split_files, splits


def _frame(rows):
    """rows: (participant_id, split or None, n_valid_days or None, task_fold or None)."""
    return pd.DataFrame({
        "participant_id": pd.array([r[0] for r in rows], dtype="string"),
        "status": pd.array(["included" if r[1] else "excluded" for r in rows], dtype="string"),
        "pretrain_set": pd.array([r[1] for r in rows], dtype="string"),
        "task_fold": pd.array([r[3] for r in rows], dtype="Int64"),
        "n_valid_days": pd.array([r[2] for r in rows], dtype="Int64"),
    })


ROWS = [("a", "pretrain_fit", 50, None), ("b", "pretrain_fit", 10, None), ("c", "pretrain_select", 40, None),
        ("d", "pretrain_held_out", 60, 0), ("e", "pretrain_held_out", None, 1), ("f", None, 2, None)]


def write_split(root, frame, *, name="my_split_v1", frozen=True, record=None, folds=True):
    """``folds=False`` writes the record a split frozen before folds were fingerprinted holds."""
    directory = root / split_files.SPLITS_DIRNAME
    directory.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(directory / f"{name}.parquet", index=False)
    if frozen:
        if record is None:
            record = {"split": name, "file": f"splits/{name}.parquet",
                      "assignment_hash": splits.assignment_hash(splits.parts_from_frame(frame))}
            if folds and splits.TASK_FOLD_COLUMN in frame.columns:
                record[split_files.FOLD_RECORD_KEY] = splits.fold_assignment_hash(splits.folds_from_frame(frame))
        (directory / split_files.FROZEN_RECORD_FILENAME).write_text(json.dumps(record), encoding="utf-8", newline="\n")
    return root


@pytest.fixture
def root(tmp_path):
    return write_split(tmp_path, _frame(ROWS))


# --- the pure half ----------------------------------------------------------


def test_an_excluded_participant_is_in_no_set():
    parts = splits.parts_from_frame(_frame(ROWS))
    assert parts == {"pretrain_fit": ["a", "b"], "pretrain_select": ["c"], "pretrain_held_out": ["d", "e"]}


def test_a_frozen_split_is_read_never_drawn():
    with pytest.raises(ValueError, match="read, not drawn"):
        splits.assign(["a"], pretrain_select_fraction=0.1, pretrain_held_out_fraction=0.1, seed=1, strategy=splits.FROZEN_STRATEGY)
    assert splits.FROZEN_STRATEGY in splits.STRATEGY_NAMES and splits.FROZEN_STRATEGY not in splits.STRATEGIES


def test_the_frozen_split_id_moves_with_the_membership_the_name_and_the_filter():
    base = dict(name="my_split_v1", assignment_hash="0" * 16, minimums=())
    same = splits.frozen_split_id(**base)
    assert same == splits.frozen_split_id(**base)
    for change in ({"name": "my_split_v2"}, {"assignment_hash": "1" * 16}, {"minimums": [("n_valid_days", 20)]}):
        assert splits.frozen_split_id(**{**base, **change}) != same, change


def test_the_fold_fingerprint_is_who_is_in_which_fold_and_nothing_else():
    frame = _frame(ROWS)
    fingerprint = splits.fold_assignment_hash(splits.folds_from_frame(frame))
    assert splits.folds_from_frame(frame) == {0: ["d"], 1: ["e"]}
    shuffled = frame.iloc[::-1].assign(n_valid_days=0, status="included")
    assert splits.fold_assignment_hash(splits.folds_from_frame(shuffled)) == fingerprint
    swapped = frame.assign(task_fold=frame["task_fold"].map({0: 1, 1: 0}).astype("Int64"))
    assert splits.fold_assignment_hash(splits.folds_from_frame(swapped)) != fingerprint
    # Same sets, other folds: the sets' hash cannot see it, which is why the folds have their own.
    assert splits.assignment_hash(splits.parts_from_frame(swapped)) == splits.assignment_hash(
        splits.parts_from_frame(frame))


def test_the_frozen_description_carries_counts_and_hashes_never_an_id():
    parts = splits.parts_from_frame(_frame(ROWS))
    described = splits.describe_frozen(parts, name="my_split_v1", frozen_assignment_hash="x", minimums=())
    assert described["n"] == {"pretrain_fit": 2, "pretrain_select": 1, "pretrain_held_out": 2}
    assert not any(pid in json.dumps(described) for pid in ('"a"', '"d"'))


# --- reading ----------------------------------------------------------------


def test_a_frozen_split_reads_back_with_its_hash_and_folds(root):
    frozen = split_files.read_frozen_split(root, "my_split_v1")
    assert frozen.assignment_hash == frozen.record["assignment_hash"]
    assert frozen.fold_assignment_hash == frozen.record[split_files.FOLD_RECORD_KEY] and frozen.folds_frozen
    assert frozen.task_folds.to_dict() == {"d": 0, "e": 1}
    assert str(frozen.frame[splits.TASK_FOLD_COLUMN].dtype) == "Int64"


def test_folds_changed_after_the_freeze_are_refused(root):
    frame = _frame(ROWS)
    swapped = frame.assign(task_fold=frame["task_fold"].map({0: 1, 1: 0}).astype("Int64"))
    swapped.to_parquet(root / "splits" / "my_split_v1.parquet", index=False)
    with pytest.raises(ValueError, match="outer folds changed after they were frozen"):
        split_files.read_frozen_split(root, "my_split_v1")
    frame.drop(columns="task_fold").to_parquet(root / "splits" / "my_split_v1.parquet", index=False)
    with pytest.raises(ValueError, match="no task_fold column"):
        split_files.read_frozen_split(root, "my_split_v1")


def test_a_record_frozen_before_folds_were_fingerprinted_still_reads(tmp_path):
    """A split frozen before folds were fingerprinted: pre-training reads it; a consumer of the folds sees they
    are not frozen."""
    write_split(tmp_path, _frame(ROWS), folds=False)
    frozen = split_files.read_frozen_split(tmp_path, "my_split_v1")
    assert not frozen.folds_frozen
    assert frozen.fold_assignment_hash == splits.fold_assignment_hash(splits.folds_from_frame(_frame(ROWS)))


def test_a_split_without_folds_has_no_fold_fingerprint(tmp_path):
    write_split(tmp_path, _frame(ROWS).drop(columns="task_fold"))
    frozen = split_files.read_frozen_split(tmp_path, "my_split_v1")
    assert frozen.fold_assignment_hash is None and not frozen.folds_frozen
    with pytest.raises(KeyError, match="no task_fold column"):
        frozen.task_folds


def test_folds_stored_as_whole_floats_read_as_integers(tmp_path):
    """Parquet written without pandas' metadata stores a nullable integer column as floats."""
    frame = _frame(ROWS)
    write_split(tmp_path, frame.assign(task_fold=frame["task_fold"].astype("float64")), frozen=False)
    frozen = split_files.read_frozen_split(tmp_path, "my_split_v1", allow_unfrozen=True)
    assert str(frozen.frame[splits.TASK_FOLD_COLUMN].dtype) == "Int64"
    assert frozen.fold_assignment_hash == splits.fold_assignment_hash(splits.folds_from_frame(frame))


def _with_folds(folds):
    """ROWS with task_fold replaced, in ROWS order."""
    frame = _frame(ROWS)
    return frame.assign(task_fold=pd.array(folds, dtype="object"))


@pytest.mark.parametrize("folds, match", [
    ([None, None, None, 0, None, None], "have no task_fold"),
    ([0, None, None, 0, 1, None], "outside pretrain_held_out"),
    ([None, None, None, 0, 2, None], "none empty"),
    ([None, None, None, -1, 0, None], "none empty"),
    ([None, None, None, 0, 0.5, None], "not a whole number"),
    ([None, None, None, "0", "1", None], "whole numbers"),
])
def test_malformed_folds_are_refused(tmp_path, folds, match):
    write_split(tmp_path, _with_folds(folds), frozen=False)
    with pytest.raises(ValueError, match=match):
        split_files.read_frozen_split(tmp_path, "my_split_v1", allow_unfrozen=True)


def test_a_file_changed_after_the_freeze_is_refused(root):
    moved = _frame([(r[0], "pretrain_select" if r[0] == "a" else r[1], r[2], r[3]) for r in ROWS])
    moved.to_parquet(root / "splits" / "my_split_v1.parquet", index=False)
    with pytest.raises(ValueError, match="changed after it was frozen"):
        split_files.read_frozen_split(root, "my_split_v1")


def test_an_unfrozen_split_is_refused_unless_asked(tmp_path):
    write_split(tmp_path, _frame(ROWS), frozen=False)
    with pytest.raises(ValueError, match="not frozen"):
        split_files.read_frozen_split(tmp_path, "my_split_v1")
    assert split_files.read_frozen_split(tmp_path, "my_split_v1", allow_unfrozen=True).record is None


def test_a_freeze_record_of_another_split_does_not_freeze_this_one(tmp_path):
    write_split(tmp_path, _frame(ROWS), name="my_split_v2", record={"split": "my_split_v1", "file": "splits/my_split_v1.parquet",
                                                                "assignment_hash": "x"})
    with pytest.raises(ValueError, match="not frozen"):
        split_files.read_frozen_split(tmp_path, "my_split_v2")


def test_a_record_naming_another_file_is_refused(tmp_path):
    write_split(tmp_path, _frame(ROWS), record={"split": "my_split_v1", "file": "splits/other.parquet",
                                                "assignment_hash": "x"})
    with pytest.raises(ValueError, match="names the file"):
        split_files.read_frozen_split(tmp_path, "my_split_v1")


@pytest.mark.parametrize("bad, match", [
    (lambda f: f.assign(pretrain_set=f["pretrain_set"].replace("pretrain_select", "holdout")), "not among"),
    (lambda f: pd.concat([f, f.iloc[:1]], ignore_index=True), "appear twice"),
    (lambda f: f.drop(columns="participant_id"), r"lacks the column\(s\) \['participant_id'\]"),
])
def test_a_malformed_file_is_refused(tmp_path, bad, match):
    write_split(tmp_path, bad(_frame(ROWS)), frozen=False)
    with pytest.raises(ValueError, match=match):
        split_files.read_frozen_split(tmp_path, "my_split_v1", allow_unfrozen=True)


def test_a_missing_split_and_a_bad_name_are_refused(root):
    with pytest.raises(FileNotFoundError):
        split_files.read_frozen_split(root, "my_split_v2")
    with pytest.raises(ValueError, match="not a split name"):
        split_files.read_frozen_split(root, "../my_split_v1")
    with pytest.raises(ValueError, match="byte budget"):
        split_files.read_frozen_split(root, "my_split_v1", byte_budget=10)


# --- the store's participants -----------------------------------------------


def test_a_store_participant_the_file_does_not_list_is_refused(root):
    frozen = split_files.read_frozen_split(root, "my_split_v1")
    with pytest.raises(ValueError, match="different builds"):
        split_files.parts_for_store(frozen, ["a", "z"])


def test_a_file_participant_the_store_lacks_is_simply_not_read(root):
    frozen = split_files.read_frozen_split(root, "my_split_v1")
    assert split_files.parts_for_store(frozen, ["a", "c", "f"]) == {"pretrain_fit": ["a"], "pretrain_select": ["c"], "pretrain_held_out": []}


def test_a_minimum_drops_people_from_their_set_and_never_moves_anyone(root):
    frozen = split_files.read_frozen_split(root, "my_split_v1")
    parts = split_files.parts_for_store(frozen, list("abcdef"), minimums=[("n_valid_days", 30)])
    assert parts == {"pretrain_fit": ["a"], "pretrain_select": ["c"], "pretrain_held_out": ["d"]}       # e has no value: it fails
    for name, ids in parts.items():
        assert set(ids) <= set(frozen.parts[name])


def test_a_minimum_needs_a_numeric_column_of_the_file(root):
    frozen = split_files.read_frozen_split(root, "my_split_v1")
    with pytest.raises(ValueError, match="no column"):
        split_files.parts_for_store(frozen, ["a"], minimums=[("longest_run", 1)])
    with pytest.raises(ValueError, match="not numeric"):
        split_files.parts_for_store(frozen, ["a"], minimums=[("status", 1)])


# --- the reader ---------------------------------------------------------------


def test_the_reader_config_asks_the_frozen_strategy_for_a_name_and_only_it():
    pytest.importorskip("torch")
    from riseup.models.data import reader

    with pytest.raises(ValueError, match="split_name"):
        reader.ReaderConfig(data_root="x", max_gap_days=7, day_start_hour=0, split_strategy="frozen")
    with pytest.raises(ValueError, match="belong to the frozen strategy"):
        reader.ReaderConfig(data_root="x", max_gap_days=7, day_start_hour=0, split_name="my_split_v1")
    with pytest.raises(ValueError, match="belong to the frozen strategy"):
        reader.ReaderConfig(data_root="x", max_gap_days=7, day_start_hour=0, split_min=(("n_valid_days", 1),))
    config = reader.ReaderConfig(data_root="x", max_gap_days=7, day_start_hour=0, split_strategy="frozen", split_name="my_split_v1",
                                 split_min=[["n_valid_days", 20]])
    assert config.split_min == (("n_valid_days", 20.0),)


def test_resolve_split_reads_the_frozen_file_for_the_stores_participants(tmp_path):
    pytest.importorskip("torch")
    from riseup.models.data import reader
    from tests.models import _helpers

    root = _helpers.store(tmp_path, n_participants=6)
    ids = reader.cohort_shards(root, epoch_length_s=3600)["participant_id"].astype(str).tolist()
    sets = ["pretrain_fit", "pretrain_fit", "pretrain_select", "pretrain_held_out", "pretrain_held_out", None]
    write_split(root, _frame([(pid, s, 30, 0 if s == "pretrain_held_out" else None) for pid, s in zip(ids, sets)]))
    config = reader.ReaderConfig(data_root=root, max_gap_days=7, day_start_hour=0, split_strategy="frozen", split_name="my_split_v1")
    resolved = reader.resolve_split(config, ids)
    assert resolved.parts == {"pretrain_fit": ids[:2], "pretrain_select": ids[2:3], "pretrain_held_out": ids[3:5]}
    frozen_hash = split_files.read_frozen_split(root, "my_split_v1").assignment_hash
    assert resolved.split_id == splits.frozen_split_id(name="my_split_v1", assignment_hash=frozen_hash)
    assert resolved.description["frozen_assignment_hash"] == frozen_hash


# --- matched sets -----------------------------------------------------------

MATCH_ROWS = [("a", "pretrain_fit", 50, None), ("d", "pretrain_held_out", 60, 0), ("g", "pretrain_held_out", 60, 0), ("h", "pretrain_held_out", 60, 0),
              ("e", "pretrain_held_out", 60, 1)]


def _sets(rows):
    """rows: (set_id, role, participant_id, rank, window_start, window_end)."""
    return pd.DataFrame({
        "set_id": [r[0] for r in rows], "task": "trait", "labelling": "dx", "case_state": "case",
        "role": [r[1] for r in rows], "participant_id": pd.array([r[2] for r in rows], dtype="string"),
        "rank": [r[3] for r in rows], "window_start": pd.to_datetime([r[4] for r in rows]),
        "window_end": pd.to_datetime([r[5] for r in rows]),
    })


SETS = [(0, "case", "d", 0, "2021-01-01", "2021-12-31"), (0, "control", "g", 1, "2021-01-01", "2021-12-31"),
        (0, "control", "h", 2, "2021-01-01", "2021-12-31"), (1, "case", "e", 0, "2022-01-01", "2022-03-31")]


def write_matched(tmp_path, sets, *, record=True):
    """A frozen split of MATCH_ROWS with ``sets`` beside it; ``record`` fingerprints them in _FROZEN.json."""
    root = write_split(tmp_path, _frame(MATCH_ROWS))
    directory = root / split_files.SPLITS_DIRNAME
    sets.to_parquet(directory / split_files.matching_file("my_split_v1"), index=False)
    if record:
        frozen = json.loads((directory / split_files.FROZEN_RECORD_FILENAME).read_text(encoding="utf-8"))
        frozen[split_files.MATCHING_RECORD_KEY] = splits.matched_sets_hash(sets)
        (directory / split_files.FROZEN_RECORD_FILENAME).write_text(json.dumps(frozen), encoding="utf-8", newline="\n")
    return root


def test_the_matched_sets_hash_is_the_rows_and_nothing_of_their_order_or_storage():
    sets = _sets(SETS)
    shuffled = sets.sample(frac=1, random_state=1).reset_index(drop=True)
    as_text = sets.assign(window_start=sets["window_start"].dt.strftime("%Y-%m-%d"))
    assert splits.matched_sets_hash(sets) == splits.matched_sets_hash(shuffled) == splits.matched_sets_hash(as_text)
    moved = sets.assign(window_end=pd.to_datetime(["2021-12-30", "2021-12-31", "2021-12-31", "2022-03-31"]))
    assert splits.matched_sets_hash(moved) != splits.matched_sets_hash(sets)


def test_frozen_matched_sets_read_back_checked(tmp_path):
    root = write_matched(tmp_path, _sets(SETS))
    frozen = split_files.read_frozen_split(root, "my_split_v1")
    assert frozen.matching_frozen
    out = split_files.read_matched_sets(frozen, root)
    assert list(out.columns) == list(splits.MATCHED_SET_COLUMNS) and len(out) == 4
    assert str(out["participant_id"].dtype) == "string" and out["rank"].dtype == "int64"


def test_matched_sets_nobody_froze_are_refused_unless_asked(tmp_path):
    root = write_matched(tmp_path, _sets(SETS), record=False)
    frozen = split_files.read_frozen_split(root, "my_split_v1")
    assert not frozen.matching_frozen
    with pytest.raises(ValueError, match="not frozen"):
        split_files.read_matched_sets(frozen, root)
    assert len(split_files.read_matched_sets(frozen, root, allow_unfrozen=True)) == 4


def test_matched_sets_changed_after_the_freeze_are_refused(tmp_path):
    root = write_matched(tmp_path, _sets(SETS))
    changed = _sets(SETS[:3])                                    # set 1 dropped after freezing
    changed.to_parquet(root / split_files.SPLITS_DIRNAME / split_files.matching_file("my_split_v1"), index=False)
    with pytest.raises(ValueError, match="changed after it was frozen"):
        split_files.read_matched_sets(split_files.read_frozen_split(root, "my_split_v1"), root)


@pytest.mark.parametrize("rows, match", [
    ([(0, "case", "d", 0, "2021-01-01", "2021-12-31"), (0, "control", "a", 1, "2021-01-01", "2021-12-31")],
     "not in pretrain_held_out"),                                # a is in pretrain_fit
    ([(0, "case", "d", 0, "2021-01-01", "2021-12-31"), (0, "control", "e", 1, "2021-01-01", "2021-12-31")],
     "different outer folds"),
    ([(0, "control", "d", 1, "2021-01-01", "2021-12-31"), (0, "control", "g", 2, "2021-01-01", "2021-12-31")],
     "exactly one case"),
    ([(0, "case", "d", 0, "2021-01-01", "2021-12-31"), (0, "control", "g", 0, "2021-01-01", "2021-12-31")],
     "rank 0"),
    ([(0, "case", "d", 0, "2021-12-31", "2021-01-01")], "ends before it starts|does not end before"),
])
def test_malformed_matched_sets_are_refused(tmp_path, rows, match):
    root = write_matched(tmp_path, _sets(rows))
    with pytest.raises(ValueError, match=match):
        split_files.read_matched_sets(split_files.read_frozen_split(root, "my_split_v1"), root)


def test_force_full_read_lifts_the_budget_on_a_split_and_its_matched_sets(tmp_path, monkeypatch):
    """The budget a run was given (or the default, which ``None`` means, read at call time) refuses both files, and
    ``force_full_read`` lifts it, as on every other priced read."""
    from riseup.preprocessing.io import budget

    root = write_matched(tmp_path, _sets(SETS))
    with pytest.raises(budget.OverBudget, match="byte budget"):
        split_files.read_frozen_split(root, "my_split_v1", byte_budget=10)
    frozen = split_files.read_frozen_split(root, "my_split_v1", byte_budget=10, force_full_read=True)
    with pytest.raises(budget.OverBudget, match="byte budget"):
        split_files.read_matched_sets(frozen, root, byte_budget=10)
    assert len(split_files.read_matched_sets(frozen, root, byte_budget=10, force_full_read=True)) == 4
    monkeypatch.setattr(budget, "BYTE_BUDGET_WARN", 10)
    with pytest.raises(budget.OverBudget, match="byte budget"):
        split_files.read_frozen_split(root, "my_split_v1")
    with pytest.raises(budget.OverBudget, match="byte budget"):
        split_files.read_matched_sets(frozen, root)
    assert len(split_files.read_frozen_split(root, "my_split_v1", force_full_read=True).frame) == len(MATCH_ROWS)


def test_a_split_without_matched_sets_says_so(root):
    with pytest.raises(FileNotFoundError, match="no matched sets"):
        split_files.read_matched_sets(split_files.read_frozen_split(root, "my_split_v1"), root)


# --- freezing --------------------------------------------------------------------------------------------


def _drawn(n=40, **kwargs):
    ids = [f"x{i:03d}" for i in range(n)]
    kwargs = {"pretrain_held_out_fraction": 0.5, "pretrain_select_fraction": 0.2, "n_folds": 3, "seed": 11, "fold_rule": "hash", **kwargs}
    return splits.draw_folds(ids, **kwargs)


PROVENANCE = {"strategy": "hash", "seed": 11, "pretrain_held_out_fraction": 0.5, "pretrain_select_fraction": 0.2, "n_folds": 3,
              "stratified_on": None}


def test_a_frozen_split_is_written_with_its_own_record_and_reads_back(tmp_path):
    frame = _drawn()
    record = split_files.freeze_split(tmp_path, "mine_v1", frame, provenance=PROVENANCE)
    assert set(record) == {"split", "file", "assignment_hash", "fold_assignment_hash", "provenance", "frozen",
                           "frozen_by"}
    assert record["frozen_by"] == split_files.FROZEN_BY
    assert record["file"] == "splits/mine_v1.parquet" and record["provenance"] == PROVENANCE
    on_disk = json.loads((tmp_path / "splits" / "mine_v1.frozen.json").read_text(encoding="utf-8"))
    assert on_disk == record
    assert not (tmp_path / "splits" / split_files.FROZEN_RECORD_FILENAME).exists()
    read = split_files.read_frozen_split(tmp_path, "mine_v1")
    assert read.record == record and read.folds_frozen
    assert read.assignment_hash == record["assignment_hash"]
    assert read.fold_assignment_hash == record["fold_assignment_hash"]


def test_an_identical_refreeze_returns_the_record_and_writes_nothing(tmp_path):
    first = split_files.freeze_split(tmp_path, "mine_v1", _drawn(), provenance=PROVENANCE)
    before = {p.name: p.stat().st_mtime_ns for p in (tmp_path / "splits").iterdir()}
    again = split_files.freeze_split(tmp_path, "mine_v1", _drawn().sample(frac=1, random_state=0),
                                     provenance={"anything": "else"})
    assert again == first
    assert {p.name: p.stat().st_mtime_ns for p in (tmp_path / "splits").iterdir()} == before


def test_another_assignment_under_a_frozen_name_is_refused_unless_overwritten(tmp_path):
    first = split_files.freeze_split(tmp_path, "mine_v1", _drawn(), provenance=PROVENANCE)
    other = _drawn(seed=12)
    with pytest.raises(ValueError, match="is frozen .* new name"):
        split_files.freeze_split(tmp_path, "mine_v1", other, provenance=PROVENANCE)
    record = split_files.freeze_split(tmp_path, "mine_v1", other, provenance=PROVENANCE, overwrite=True)
    assert record["assignment_hash"] != first["assignment_hash"]
    kept = [p for p in (tmp_path / "splits").glob("mine_v1.frozen.*.json")]
    assert len(kept) == 1 and ":" not in kept[0].name
    assert json.loads(kept[0].read_text(encoding="utf-8")) == first
    assert split_files.read_frozen_split(tmp_path, "mine_v1").assignment_hash == record["assignment_hash"]


def test_other_folds_over_the_same_sets_are_another_split(tmp_path):
    frame = _drawn()
    split_files.freeze_split(tmp_path, "mine_v1", frame, provenance=PROVENANCE)
    moved = frame.copy()
    held_out = (moved["pretrain_set"] == "pretrain_held_out").to_numpy(dtype=bool)
    moved.loc[held_out, "task_fold"] = (moved.loc[held_out, "task_fold"] + 1) % 3
    with pytest.raises(ValueError, match="another assignment, other outer folds"):
        split_files.freeze_split(tmp_path, "mine_v1", moved, provenance=PROVENANCE)


def test_a_legacy_record_freezes_its_own_split(root):
    """my_split_v1 keeps reading _FROZEN.json; freezing it again identically writes nothing."""
    legacy = json.loads((root / "splits" / split_files.FROZEN_RECORD_FILENAME).read_text(encoding="utf-8"))
    assert split_files.freeze_split(root, "my_split_v1", _frame(ROWS), provenance={}) == legacy
    assert not (root / "splits" / "my_split_v1.frozen.json").exists()
    with pytest.raises(ValueError, match=r"is frozen \(splits/_FROZEN.json\)"):
        split_files.freeze_split(root, "my_split_v1", _frame([("a", "pretrain_select", 50, None), *ROWS[1:]]), provenance={})


def test_overwrite_never_replaces_a_split_the_package_did_not_freeze(tmp_path):
    """A legacy record, or one carrying matching_hash, refuses overwrite=True too.

    A synthetic copy in tmp_path, never a real root.
    """
    legacy = write_split(tmp_path / "legacy", _frame(ROWS))
    other = _frame([("a", "pretrain_select", 50, None), *ROWS[1:]])
    before = (legacy / "splits" / "my_split_v1.parquet").read_bytes()
    with pytest.raises(ValueError, match=r"legacy _FROZEN.json.*never overwrites a split it did not freeze"):
        split_files.freeze_split(legacy, "my_split_v1", other, provenance={}, overwrite=True)
    assert (legacy / "splits" / "my_split_v1.parquet").read_bytes() == before
    assert not list((legacy / "splits").glob("my_split_v1.frozen*.json"))

    matched = tmp_path / "matched"
    record = split_files.freeze_split(matched, "mine_v1", _drawn(), provenance=PROVENANCE)
    own = matched / "splits" / split_files.frozen_record_file("mine_v1")
    # A record frozen with matched sets before the package marked its own (by a study's scripts): no frozen_by.
    old = {k: v for k, v in record.items() if k != split_files.FROZEN_BY_KEY}
    own.write_text(json.dumps({**old, split_files.MATCHING_RECORD_KEY: "0" * 16}), encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match="matching_hash.*not freeze"):
        split_files.freeze_split(matched, "mine_v1", _drawn(seed=12), provenance=PROVENANCE, overwrite=True)
    assert json.loads(own.read_text(encoding="utf-8"))[split_files.MATCHING_RECORD_KEY] == "0" * 16


def test_a_splits_own_record_is_read_before_the_legacy_one(root):
    split_files.freeze_split(root, "other_v1", _drawn(), provenance=PROVENANCE)
    assert split_files.read_frozen_split(root, "my_split_v1").record["split"] == "my_split_v1"
    assert split_files.read_frozen_split(root, "other_v1").record["provenance"] == PROVENANCE


def test_an_unfrozen_file_with_another_assignment_is_not_replaced_silently(tmp_path):
    write_split(tmp_path, _frame(ROWS), name="mine_v1", frozen=False)
    with pytest.raises(ValueError, match="exists, unfrozen"):
        split_files.freeze_split(tmp_path, "mine_v1", _drawn(), provenance=PROVENANCE)
    record = split_files.freeze_split(tmp_path, "mine_v1", _frame(ROWS), provenance=PROVENANCE)
    assert split_files.read_frozen_split(tmp_path, "mine_v1").record == record


@pytest.mark.parametrize("name, frame, provenance, match", [
    ("../up", None, PROVENANCE, "not a split name"),
    ("mine_v1", None, {"when": pd.Timestamp("2026-01-01")}, "JSON-serialisable"),
    ("mine_v1", "no_held_out_fold", PROVENANCE, "in pretrain_held_out have no task_fold"),
])
def test_a_bad_freeze_is_refused_before_anything_is_written(tmp_path, name, frame, provenance, match):
    drawn = _drawn()
    if frame == "no_held_out_fold":
        drawn.loc[(drawn["pretrain_set"] == "pretrain_held_out").to_numpy(dtype=bool).nonzero()[0][0], "task_fold"] = pd.NA
    with pytest.raises(ValueError, match=match):
        split_files.freeze_split(tmp_path, name, drawn, provenance=provenance)
    assert not (tmp_path / "splits").exists()


# --- task sets --------------------------------------------------------------------------

#: The default mapping of the holdout over three folds: fold 0 evaluates, fold 1 selects, fold 2 fits.
PART_OF_FOLD = {0: "task_evaluate", 1: "task_select", 2: "task_fit"}


def _with_subsets(frame, part_of_fold=PART_OF_FOLD):
    out = frame.copy()
    out["task_set"] = pd.array(out["task_fold"].map(part_of_fold), dtype="string")
    return out


def test_the_subset_fingerprint_is_who_plays_which_part_and_nothing_else():
    frame = _with_subsets(_drawn())
    subsets = splits.subsets_from_frame(frame)
    assert set(subsets) == set(splits.TASK_SETS)
    shuffled = splits.subsets_from_frame(frame.sample(frac=1, random_state=3))
    assert splits.subset_assignment_hash(subsets) == splits.subset_assignment_hash(shuffled)
    moved = frame.copy()
    first = moved.index[moved["task_set"] == "task_fit"][0]
    moved.loc[first, "task_set"] = "task_select"
    assert splits.subset_assignment_hash(splits.subsets_from_frame(moved)) != splits.subset_assignment_hash(subsets)


def test_frozen_subsets_read_back_with_their_fingerprint(tmp_path):
    frame = _with_subsets(_drawn())
    record = split_files.freeze_split(tmp_path, "mine_v1", frame, provenance=PROVENANCE)
    assert record[split_files.SUBSET_RECORD_KEY] == splits.subset_assignment_hash(splits.subsets_from_frame(frame))
    assert record[split_files.SUBSETS_RECORD_KEY]["from"] == split_files.SUBSETS_SUPPLIED
    read = split_files.read_frozen_split(tmp_path, "mine_v1")
    assert read.subsets_frozen and read.subset_assignment_hash == record[split_files.SUBSET_RECORD_KEY]
    held_out = frame.loc[frame["pretrain_set"] == "pretrain_held_out"].set_index("participant_id")
    assert read.task_sets.astype(str).to_dict() == held_out["task_set"].astype(str).to_dict()


def test_a_split_without_subsets_has_no_subset_fingerprint(tmp_path):
    record = split_files.freeze_split(tmp_path, "mine_v1", _drawn(), provenance=PROVENANCE)
    assert split_files.SUBSET_RECORD_KEY not in record
    read = split_files.read_frozen_split(tmp_path, "mine_v1")
    assert read.subset_assignment_hash is None and not read.subsets_frozen
    with pytest.raises(KeyError):
        read.task_sets


@pytest.mark.parametrize("change, match", [
    ("outside_held_out", "outside pretrain_held_out"),
    ("missing", "have no task_set"),
    ("unknown", r"not among \['task_fit'"),
    ("empty", r"holds nobody in \['task_select'\]"),
])
def test_malformed_subsets_are_refused(tmp_path, change, match):
    frame = _with_subsets(_drawn())
    held_out = (frame["pretrain_set"] == "pretrain_held_out").to_numpy(dtype=bool)
    if change == "outside_held_out":
        frame.loc[frame.index[~held_out][0], "task_set"] = "task_fit"
    elif change == "missing":
        frame.loc[frame.index[held_out][0], "task_set"] = pd.NA
    elif change == "unknown":
        frame.loc[frame.index[held_out][0], "task_set"] = "task_tune"
    else:
        frame.loc[frame["task_set"] == "task_select", "task_set"] = "task_fit"
    with pytest.raises(ValueError, match=match):
        split_files.freeze_split(tmp_path, "mine_v1", frame, provenance=PROVENANCE)
    assert not (tmp_path / "splits").exists()


def test_subsets_changed_after_the_freeze_are_refused(tmp_path):
    frame = _with_subsets(_drawn())
    split_files.freeze_split(tmp_path, "mine_v1", frame, provenance=PROVENANCE)
    moved = frame.copy()
    moved.loc[moved.index[moved["task_set"] == "task_fit"][0], "task_set"] = "task_evaluate"
    moved.to_parquet(tmp_path / "splits" / "mine_v1.parquet", index=False)
    with pytest.raises(ValueError, match="task sets changed after they were frozen"):
        split_files.read_frozen_split(tmp_path, "mine_v1")
    frame.drop(columns="task_set").to_parquet(tmp_path / "splits" / "mine_v1.parquet", index=False)
    with pytest.raises(ValueError, match="no task_set column.*changed after they were frozen"):
        split_files.read_frozen_split(tmp_path, "mine_v1")


def test_subsets_the_record_does_not_fingerprint_read_but_are_not_frozen(tmp_path):
    split_files.freeze_split(tmp_path, "mine_v1", _drawn(), provenance=PROVENANCE)
    _with_subsets(_drawn()).to_parquet(tmp_path / "splits" / "mine_v1.parquet", index=False)
    read = split_files.read_frozen_split(tmp_path, "mine_v1")
    assert read.subset_assignment_hash is not None and not read.subsets_frozen


def test_adding_subsets_to_a_frozen_split_needs_no_overwrite_and_keeps_its_record(tmp_path):
    """The sets and folds are unchanged, so the record is carried forward with the subsets added."""
    first = split_files.freeze_split(tmp_path, "mine_v1", _drawn(), provenance=PROVENANCE)
    mapping = {"from": split_files.SUBSETS_FROM_FOLDS,
               "mapping": {"task_fit": [2], "task_select": [1], "task_evaluate": [0]}}
    record = split_files.freeze_split(tmp_path, "mine_v1", _with_subsets(_drawn()), provenance={"ignored": True},
                                      subsets_from=mapping)
    assert {k: v for k, v in record.items() if k not in (split_files.SUBSET_RECORD_KEY,
                                                         split_files.SUBSETS_RECORD_KEY)} == first
    assert {k: v for k, v in record[split_files.SUBSETS_RECORD_KEY].items() if k != "frozen"} == mapping
    kept = list((tmp_path / "splits").glob("mine_v1.frozen.*.json"))
    assert len(kept) == 1 and json.loads(kept[0].read_text(encoding="utf-8")) == first
    read = split_files.read_frozen_split(tmp_path, "mine_v1")
    assert read.record == record and read.subsets_frozen and read.assignment_hash == first["assignment_hash"]
    # The same subsets again: nothing written.
    before = {p.name: p.stat().st_mtime_ns for p in (tmp_path / "splits").iterdir()}
    assert split_files.freeze_split(tmp_path, "mine_v1", _with_subsets(_drawn()), provenance=PROVENANCE,
                                    subsets_from=mapping) == record
    assert {p.name: p.stat().st_mtime_ns for p in (tmp_path / "splits").iterdir()} == before


def test_changing_frozen_subsets_needs_overwrite_on_a_split_the_package_froze(tmp_path):
    split_files.freeze_split(tmp_path, "mine_v1", _with_subsets(_drawn()), provenance=PROVENANCE)
    swapped = _with_subsets(_drawn(), {0: "task_select", 1: "task_evaluate", 2: "task_fit"})
    with pytest.raises(ValueError, match="other task sets.*overwrite=True"):
        split_files.freeze_split(tmp_path, "mine_v1", swapped, provenance=PROVENANCE)
    with pytest.raises(ValueError, match="other task sets"):
        split_files.freeze_split(tmp_path, "mine_v1", _drawn(), provenance=PROVENANCE)  # removing them
    record = split_files.freeze_split(tmp_path, "mine_v1", swapped, provenance=PROVENANCE, overwrite=True)
    assert split_files.read_frozen_split(tmp_path, "mine_v1").subset_assignment_hash == \
        record[split_files.SUBSET_RECORD_KEY]


def _legacy_with_sets(tmp_path):
    """A legacy-record split with matched sets: set 0 in fold 0, set 1 in fold 1, k in fold 2."""
    rows = MATCH_ROWS + [("k", "pretrain_held_out", 60, 2)]
    root = write_split(tmp_path, _frame(rows))
    directory = root / split_files.SPLITS_DIRNAME
    _sets(SETS).to_parquet(directory / split_files.matching_file("my_split_v1"), index=False)
    record = json.loads((directory / split_files.FROZEN_RECORD_FILENAME).read_text(encoding="utf-8"))
    record[split_files.MATCHING_RECORD_KEY] = splits.matched_sets_hash(_sets(SETS))
    (directory / split_files.FROZEN_RECORD_FILENAME).write_text(json.dumps(record), encoding="utf-8", newline="\n")
    return root, rows, record


def test_a_legacy_split_takes_its_subsets_and_keeps_its_legacy_record(tmp_path):
    """A legacy split's case: _FROZEN.json is carried forward whole with the subset keys added, the
    previous kept beside it as _FROZEN.<stamp>.json; changing the subsets afterwards is refused, overwrite too."""
    root, rows, legacy = _legacy_with_sets(tmp_path)
    cut = _with_subsets(_frame(rows), {0: "task_fit", 1: "task_evaluate", 2: "task_select"})
    cut.loc[cut["participant_id"] == "h", "task_set"] = "task_select"  # h leaves its set's subset
    with pytest.raises(ValueError, match="a set's members sit in different task sets"):
        split_files.freeze_split(root, "my_split_v1", cut, provenance={})

    frame = _with_subsets(_frame(rows), {0: "task_fit", 1: "task_evaluate", 2: "task_select"})
    record = split_files.freeze_split(root, "my_split_v1", frame, provenance={}, subsets_from={"from": "folds"})
    assert {k: v for k, v in record.items() if k not in (split_files.SUBSET_RECORD_KEY,
                                                         split_files.SUBSETS_RECORD_KEY)} == legacy
    directory = root / split_files.SPLITS_DIRNAME
    assert json.loads((directory / split_files.FROZEN_RECORD_FILENAME).read_text(encoding="utf-8")) == record
    kept = list(directory.glob("_FROZEN.*.json"))
    assert len(kept) == 1 and json.loads(kept[0].read_text(encoding="utf-8")) == legacy
    assert not (directory / "my_split_v1.frozen.json").exists()
    read = split_files.read_frozen_split(root, "my_split_v1")
    assert read.subsets_frozen and read.matching_frozen
    assert len(split_files.read_matched_sets(read, root)) == len(SETS)

    swapped = _with_subsets(_frame(rows), {0: "task_fit", 1: "task_select", 2: "task_evaluate"})
    with pytest.raises(ValueError, match="other task sets.*legacy _FROZEN.json"):
        split_files.freeze_split(root, "my_split_v1", swapped, provenance={}, overwrite=True)


def test_reading_matched_sets_refuses_a_set_cut_by_the_subsets(tmp_path):
    root, rows, legacy = _legacy_with_sets(tmp_path)
    cut = _with_subsets(_frame(rows), {0: "task_fit", 1: "task_evaluate", 2: "task_select"})
    cut.loc[cut["participant_id"] == "h", "task_set"] = "task_select"
    directory = root / split_files.SPLITS_DIRNAME
    cut.to_parquet(directory / "my_split_v1.parquet", index=False)  # written past freeze_split, as a stranger might
    read = split_files.read_frozen_split(root, "my_split_v1")  # the record fingerprints no subsets yet
    with pytest.raises(ValueError, match="different task sets"):
        split_files.read_matched_sets(read, root)


def test_add_subsets_makes_them_from_whole_folds_on_a_legacy_split(tmp_path):
    """Subsets added to a legacy split, on a synthetic legacy split: the default mapping."""
    root, rows, legacy = _legacy_with_sets(tmp_path)
    record = split_files.add_subsets(root, "my_split_v1")
    assert record[split_files.SUBSETS_RECORD_KEY]["mapping"] == splits.default_subset_mapping(3)
    read = split_files.read_frozen_split(root, "my_split_v1")
    assert (read.task_sets.astype(str) == read.task_folds.map({0: "task_evaluate", 1: "task_select",
                                                                   2: "task_fit"})).all()
    assert read.matching_frozen and read.assignment_hash == legacy["assignment_hash"]
    again = split_files.add_subsets(root, "my_split_v1")
    assert again == record and len(list((root / "splits").glob("_FROZEN.*.json"))) == 1


def test_subsets_are_not_made_from_folds_the_record_does_not_fingerprint(tmp_path):
    root = write_split(tmp_path, _frame(ROWS + [("g", "pretrain_held_out", 60, 2)]), folds=False)
    with pytest.raises(ValueError, match="does not fingerprint"):
        split_files.add_subsets(root, "my_split_v1")


# --- supplied matched sets and who froze a split -------------------------------------------------------


def _member_sets(members):
    """Matched sets from ``(set_id, participant_id, role)``."""
    rows = []
    for set_id, pid, role in members:
        rows.append({"set_id": set_id, "task": "trait", "labelling": "mood", "case_state": "low", "role": role,
                     "participant_id": pid, "rank": 0 if role == "case" else 1,
                     "window_start": pd.Timestamp("2024-01-01"), "window_end": pd.Timestamp("2024-01-07")})
    return pd.DataFrame(rows)


def test_supplied_matched_sets_are_checked_written_and_fingerprinted(tmp_path):
    frame = _drawn(pretrain_held_out_fraction=1, pretrain_select_fraction=0)
    folds = frame.set_index("participant_id")["task_fold"]
    same = [p for p in folds.index if folds[p] == folds.iloc[0]][:2]
    record = split_files.freeze_split(tmp_path, "mine_v1", frame, provenance=PROVENANCE,
                                      matched_sets=_member_sets([(1, same[0], "case"), (1, same[1], "control")]))
    assert record[split_files.MATCHING_RECORD_KEY] and record[split_files.FROZEN_BY_KEY] == split_files.FROZEN_BY
    frozen = split_files.read_frozen_split(tmp_path, "mine_v1")
    assert len(split_files.read_matched_sets(frozen, tmp_path)) == 2
    other = [p for p in folds.index if folds[p] != folds.iloc[0]][0]
    with pytest.raises(ValueError, match="different outer folds"):
        split_files.freeze_split(tmp_path, "mine_v2", frame, provenance=PROVENANCE,
                                 matched_sets=_member_sets([(1, same[0], "case"), (1, other, "control")]))
    with pytest.raises(ValueError, match="kept whole within outer folds"):
        split_files.freeze_split(tmp_path, "mine_v3", frame.drop(columns="task_fold"), provenance=PROVENANCE,
                                 matched_sets=_member_sets([(1, same[0], "case"), (1, same[1], "control")]))


@pytest.mark.parametrize("sets_frozen", [True, False], ids=["changed", "unfrozen"])
def test_a_matched_sets_refusal_names_the_record_in_force(tmp_path, sets_frozen):
    """A split frozen with its own record, and no legacy one: both refusals name ``<name>.frozen.json``."""
    frame = _drawn(pretrain_held_out_fraction=1, pretrain_select_fraction=0)
    folds = frame.set_index("participant_id")["task_fold"]
    case, control = [p for p in folds.index if folds[p] == folds.iloc[0]][:2]
    sets = _member_sets([(1, case, "case"), (1, control, "control")])
    split_files.freeze_split(tmp_path, "mine_v1", frame, provenance=PROVENANCE,
                             **({"matched_sets": sets} if sets_frozen else {}))
    sets.assign(window_end=pd.Timestamp("2024-01-08")).to_parquet(
        tmp_path / split_files.SPLITS_DIRNAME / split_files.matching_file("mine_v1"), index=False)
    frozen = split_files.read_frozen_split(tmp_path, "mine_v1")
    assert frozen.record_file == split_files.record_file_in_force(tmp_path, "mine_v1") == "mine_v1.frozen.json"
    with pytest.raises(ValueError, match="changed after it was frozen" if sets_frozen else "not frozen") as error:
        split_files.read_matched_sets(frozen, tmp_path)
    assert "mine_v1.frozen.json" in str(error.value)
    assert split_files.FROZEN_RECORD_FILENAME not in str(error.value)


def test_a_package_split_with_matched_sets_never_changes_its_subsets_and_an_overwrite_sets_old_sets_aside(tmp_path):
    frame = _drawn(pretrain_held_out_fraction=1, pretrain_select_fraction=0)
    folds = frame.set_index("participant_id")["task_fold"]
    same = [p for p in folds.index if folds[p] == 0][:2]
    sets = _member_sets([(1, same[0], "case"), (1, same[1], "control")])
    with_subsets = frame.assign(task_set=frame["task_fold"].map({0: "task_evaluate", 1: "task_select",
                                                                     2: "task_fit"}).astype("string"))
    split_files.freeze_split(tmp_path, "mine_v1", with_subsets, provenance=PROVENANCE, matched_sets=sets)
    moved = frame.assign(task_set=frame["task_fold"].map({0: "task_evaluate", 1: "task_fit",
                                                              2: "task_select"}).astype("string"))
    with pytest.raises(ValueError, match="never change"):
        split_files.freeze_split(tmp_path, "mine_v1", moved, provenance=PROVENANCE, matched_sets=sets,
                                 overwrite=True)
    # Another assignment without subsets would remove them, so it is refused too, overwrite included.
    with pytest.raises(ValueError, match="no choice comes to depend on task_evaluate"):
        split_files.freeze_split(tmp_path, "mine_v1", _drawn(pretrain_held_out_fraction=1, pretrain_select_fraction=0, seed=12),
                                 provenance=PROVENANCE, overwrite=True)
    assert (tmp_path / "splits" / "mine_v1_matching.parquet").exists()


def test_changing_the_matched_sets_too_does_not_unfreeze_the_subsets(tmp_path):
    """A split frozen with matched sets and task sets never changes its task sets, overwrite
    included and whatever else changes; here one control of one set changes beside them."""
    frame = _drawn(pretrain_held_out_fraction=1, pretrain_select_fraction=0)
    folds = frame.set_index("participant_id")["task_fold"]
    in_zero = [p for p in folds.index if folds[p] == 0]
    sets = _member_sets([(1, in_zero[0], "case"), (1, in_zero[1], "control")])
    with_subsets = frame.assign(task_set=frame["task_fold"].map({0: "task_evaluate", 1: "task_select",
                                                                     2: "task_fit"}).astype("string"))
    split_files.freeze_split(tmp_path, "mine_v1", with_subsets, provenance=PROVENANCE, matched_sets=sets)
    held = (tmp_path / "splits" / "mine_v1.frozen.json").read_text(encoding="utf-8")
    moved = frame.assign(task_set=frame["task_fold"].map({0: "task_evaluate", 1: "task_fit",
                                                              2: "task_select"}).astype("string"))
    other_control = _member_sets([(1, in_zero[0], "case"), (1, in_zero[2], "control")])
    with pytest.raises(ValueError, match="no choice comes to depend on task_evaluate") as refused:
        split_files.freeze_split(tmp_path, "mine_v1", moved, provenance=PROVENANCE, matched_sets=other_control,
                                 overwrite=True)
    assert "new name" in str(refused.value)
    assert (tmp_path / "splits" / "mine_v1.frozen.json").read_text(encoding="utf-8") == held
    # The subsets as they are, with the changed sets, are a change overwrite may make.
    split_files.freeze_split(tmp_path, "mine_v1", with_subsets, provenance=PROVENANCE, matched_sets=other_control,
                             overwrite=True)
    assert split_files.read_frozen_split(tmp_path, "mine_v1").subset_assignment_hash == json.loads(held)[
        split_files.SUBSET_RECORD_KEY]


def test_an_overwrite_with_new_subsets_sets_old_matched_sets_aside_without_checking_them(tmp_path):
    """The old matched sets are set aside, not held to the new subsets they are about to leave."""
    frame = _drawn(pretrain_held_out_fraction=1, pretrain_select_fraction=0)
    folds = frame.set_index("participant_id")["task_fold"]
    same = [p for p in folds.index if folds[p] == 0][:2]
    split_files.freeze_split(tmp_path, "mine_v1", frame, provenance=PROVENANCE,
                             matched_sets=_member_sets([(1, same[0], "case"), (1, same[1], "control")]))
    other = _drawn(pretrain_held_out_fraction=1, pretrain_select_fraction=0, seed=12)
    other = other.assign(task_set=other["task_fold"].map({0: "task_evaluate", 1: "task_select",
                                                             2: "task_fit"}).astype("string"))
    report: dict = {}
    split_files.freeze_split(tmp_path, "mine_v1", other, provenance=PROVENANCE, overwrite=True, report=report)
    assert report == {"written": True, "unchanged": False}
    assert len(list((tmp_path / "splits").glob("mine_v1_matching.*.parquet"))) == 1
    again: dict = {}
    split_files.freeze_split(tmp_path, "mine_v1", other, provenance=PROVENANCE, report=again)
    assert again == {"written": False, "unchanged": True}


def test_a_foreign_marker_is_not_the_packages():
    assert split_files.frozen_by_package({split_files.FROZEN_BY_KEY: "someone.else"}, "x.frozen.json") is False
    assert split_files.frozen_by_package({split_files.FROZEN_BY_KEY: split_files.FROZEN_BY}, "x.frozen.json")
    assert split_files.frozen_by_package({}, "x.frozen.json")
    assert not split_files.frozen_by_package({split_files.MATCHING_RECORD_KEY: "a"}, "x.frozen.json")
    assert not split_files.frozen_by_package({split_files.FROZEN_BY_KEY: split_files.FROZEN_BY},
                                             split_files.FROZEN_RECORD_FILENAME)


# --- a record marked with frozen_by's earlier value (FROZEN_BY_EARLIER) ------------------------------


def _frozen_earlier(tmp_path) -> dict:
    """A split this package froze before ``freeze_split`` moved: its own record, marked ``FROZEN_BY_EARLIER[0]``."""
    frame = _drawn()
    write_split(tmp_path, frame, name="mine_v1", frozen=False)
    record = {"split": "mine_v1", "file": "splits/mine_v1.parquet",
              "assignment_hash": splits.assignment_hash(splits.parts_from_frame(frame)),
              split_files.FOLD_RECORD_KEY: splits.fold_assignment_hash(splits.folds_from_frame(frame)),
              "provenance": PROVENANCE, "frozen": "2026-01-01T12:00:00+00:00",
              split_files.FROZEN_BY_KEY: split_files.FROZEN_BY_EARLIER[0]}
    (tmp_path / "splits" / split_files.frozen_record_file("mine_v1")).write_text(json.dumps(record, indent=2), encoding="utf-8", newline="\n")
    return record


def test_a_record_marked_with_an_earlier_value_is_the_packages(tmp_path):
    record = _frozen_earlier(tmp_path)
    assert split_files.frozen_by_package(record, split_files.frozen_record_file("mine_v1")) is True
    assert split_files.read_frozen_split(tmp_path, "mine_v1").record == record


def test_overwrite_proceeds_over_a_record_marked_with_an_earlier_value_and_keeps_it_beside(tmp_path):
    first = _frozen_earlier(tmp_path)
    other = _drawn(seed=12)
    with pytest.raises(ValueError, match="overwrite=True"):
        split_files.freeze_split(tmp_path, "mine_v1", other, provenance=PROVENANCE)
    record = split_files.freeze_split(tmp_path, "mine_v1", other, provenance=PROVENANCE, overwrite=True)
    assert record["assignment_hash"] != first["assignment_hash"]
    assert record[split_files.FROZEN_BY_KEY] == split_files.FROZEN_BY  # a new freeze names today's writer
    kept = list((tmp_path / "splits").glob("mine_v1.frozen.*.json"))
    assert len(kept) == 1 and json.loads(kept[0].read_text(encoding="utf-8")) == first


def test_adding_subsets_carries_an_earlier_marker_forward_unchanged(tmp_path):
    first = _frozen_earlier(tmp_path)
    record = split_files.add_subsets(tmp_path, "mine_v1")
    assert record[split_files.FROZEN_BY_KEY] == split_files.FROZEN_BY_EARLIER[0]
    added = (split_files.SUBSET_RECORD_KEY, split_files.SUBSETS_RECORD_KEY)
    assert {k: v for k, v in record.items() if k not in added} == first
    on_disk = json.loads((tmp_path / "splits" / split_files.frozen_record_file("mine_v1")).read_text(encoding="utf-8"))
    assert on_disk == record and split_files.read_frozen_split(tmp_path, "mine_v1").subsets_frozen


# --- a file without pretrain_set ---------------------------------------------------------


def _every_column():
    """A split file holding every column a split may: the three pre-training sets and one person in none, folds,
    task sets and a study's own column."""
    return pd.DataFrame({
        "participant_id": ["p01", "p02", "p03", "p04", "p05", "p06", "p07", "p08"],
        "pretrain_set": ["pretrain_fit", "pretrain_select", None, "pretrain_held_out", "pretrain_held_out",
                         "pretrain_held_out", "pretrain_held_out", "pretrain_held_out"],
        "task_fold": pd.array([None, None, None, 0, 1, 2, 0, 1], dtype="Int64"),
        "task_set": [None, None, None, "task_evaluate", "task_select", "task_fit", "task_evaluate", "task_select"],
        "site": ["a", "b", "a", "b", "a", "b", "a", "b"],
    })


def _all_held_out():
    """Everyone held out from pre-training, in three folds and the three task sets."""
    return pd.DataFrame({
        "participant_id": ["p01", "p02", "p03", "p04", "p05", "p06"],
        "pretrain_set": ["pretrain_held_out"] * 6,
        "task_fold": pd.array([0, 1, 2, 0, 1, 2], dtype="Int64"),
        "task_set": ["task_evaluate", "task_select", "task_fit"] * 2,
    })


def test_a_file_with_pretrain_set_keeps_its_identity_and_its_frame(tmp_path):
    """Pinned as the reader gave them before the column became optional: a file that has it is read as before."""
    split_files.freeze_split(tmp_path, "pinned", _every_column(), provenance={"strategy": "supplied"})
    read = split_files.read_frozen_split(tmp_path, "pinned")
    assert read.assignment_hash == read.record["assignment_hash"] == "3718763d284cc40a"
    assert read.fold_assignment_hash == "518df8ee05598f2f" and read.subset_assignment_hash == "71ef1333581b0d66"
    assert splits.frozen_split_id(name="pinned", assignment_hash=read.assignment_hash) == "bb5734381d73a8f4"
    assert read.parts == {"pretrain_fit": ["p01"], "pretrain_select": ["p02"],
                          "pretrain_held_out": ["p04", "p05", "p06", "p07", "p08"]}
    assert {c: str(t) for c, t in read.frame.dtypes.items()} == {
        "participant_id": "string", "pretrain_set": "string", "task_fold": "Int64", "task_set": "string",
        "site": "object"}
    expected = _every_column()
    assert read.frame.astype(object).where(read.frame.notna(), None).to_dict("list") == (
        expected.astype(object).where(expected.notna(), None).to_dict("list"))


def test_a_file_without_pretrain_set_holds_everyone_out_of_pretraining(tmp_path):
    """Read as the column filled with pretrain_held_out: the same people in each set, fold and task set, so the
    same fingerprints, and the column comes back after participant_id."""
    with_column = _all_held_out()
    write_split(tmp_path, with_column.drop(columns="pretrain_set"), frozen=False)
    read = split_files.read_frozen_split(tmp_path, "my_split_v1", allow_unfrozen=True)
    assert read.parts == {"pretrain_fit": [], "pretrain_select": [],
                          "pretrain_held_out": ["p01", "p02", "p03", "p04", "p05", "p06"]}
    assert read.assignment_hash == splits.assignment_hash(splits.parts_from_frame(with_column)) == "4fbf07007c9f1020"
    assert read.fold_assignment_hash == splits.fold_assignment_hash(splits.folds_from_frame(with_column))
    assert read.subset_assignment_hash == splits.subset_assignment_hash(splits.subsets_from_frame(with_column))
    assert list(read.frame.columns) == ["participant_id", "pretrain_set", "task_fold", "task_set"]
    assert str(read.frame["pretrain_set"].dtype) == "string"
    assert read.frame["pretrain_set"].tolist() == ["pretrain_held_out"] * 6
    assert read.task_sets.to_dict() == dict(zip(with_column["participant_id"], with_column["task_set"]))


def test_a_frame_without_pretrain_set_freezes_to_the_split_with_it_and_is_written_with_it(tmp_path):
    with_column = _all_held_out()
    record = split_files.freeze_split(tmp_path, "mine", with_column.drop(columns="pretrain_set"),
                                      provenance={"strategy": "supplied"})
    assert record["assignment_hash"] == splits.assignment_hash(splits.parts_from_frame(with_column))
    on_disk = pd.read_parquet(tmp_path / "splits" / "mine.parquet")
    assert on_disk["pretrain_set"].tolist() == ["pretrain_held_out"] * 6
    # The same split: freezing the frame with the column filled finds it frozen already, and writes nothing.
    done = {}
    again = split_files.freeze_split(tmp_path, "mine", with_column, provenance={"strategy": "other"}, report=done)
    assert again == record and done["written"] is False


@pytest.mark.parametrize("written", ["Pretrain_set", "pretrain_set ", "pretrain-set", "PRETRAIN SET"])
def test_the_column_named_nearly_right_is_refused_not_read_as_absent(tmp_path, written):
    """A column that is ``pretrain_set`` written otherwise would read as absent, so as everyone held out: refused."""
    frame = _all_held_out()
    frame.loc[0, "pretrain_set"] = "pretrain_fit"
    write_split(tmp_path, frame.rename(columns={"pretrain_set": written}), frozen=False)
    with pytest.raises(ValueError, match=f"has no column 'pretrain_set' but has {written!r}"):
        split_files.read_frozen_split(tmp_path, "my_split_v1", allow_unfrozen=True)


def test_a_file_naming_the_column_otherwise_is_refused_not_read_as_without_it(tmp_path):
    """``split`` in place of ``pretrain_set`` is another tool's name for it: refused, never read as absent."""
    renamed = _all_held_out().rename(columns={"pretrain_set": "split"})
    write_split(tmp_path, renamed, frozen=False)
    with pytest.raises(ValueError, match="names RISE UP does not read"):
        split_files.read_frozen_split(tmp_path, "my_split_v1", allow_unfrozen=True)


# --- the cut points a study's record holds ------------------------------------


def _recorded(tmp_path, **provenance):
    split_files.freeze_split(tmp_path, "mine_v1", _drawn(), provenance={**PROVENANCE, **provenance})
    return split_files.read_frozen_split(tmp_path, "mine_v1")


def test_a_records_cut_points_are_read_under_their_columns_key(tmp_path):
    frozen = _recorded(tmp_path, height_cut_points=[1.5, 1.7], income_cut_points=[20])
    assert split_files.CUT_POINTS_SUFFIX == "_cut_points"
    assert split_files.recorded_cut_points(frozen, "height", groups=3) == (1.5, 1.7)
    assert split_files.recorded_cut_points(frozen, "income", groups=2) == (20.0,)
    # Tied cut points are a study's own (many people at one value): read as they are, a band empty between them.
    assert split_files.recorded_cut_points(_recorded(tmp_path / "tied", height_cut_points=[1.6, 1.6]), "height",
                                           groups=3) == (1.6, 1.6)


@pytest.mark.parametrize("held, groups, match", [
    ({}, 3, "holds no height_cut_points in its provenance"),
    ({"height_cut_points": [1.5, 1.7]}, 4, r"holds 2 cut point\(s\) of 'height'.*3 band\(s\), not the 4"),
    ({"height_cut_points": []}, 3, "holds 0 cut point"),
    ({"height_cut_points": [1.7, 1.5]}, 3, "ascending finite numbers"),
    ({"height_cut_points": [1.5, None]}, 3, "ascending finite numbers"),
    ({"height_cut_points": [1.5, float("inf")]}, 3, "ascending finite numbers"),
    ({"height_cut_points": [True, 2]}, 3, "ascending finite numbers"),
    ({"height_cut_points": "1.5, 1.7"}, 3, "ascending finite numbers"),
])
def test_a_record_that_does_not_hold_the_bands_asked_for_is_refused(tmp_path, held, groups, match):
    """Never read as none, and never cut anew: people would be banded otherwise than the study banded them."""
    with pytest.raises(ValueError, match=match):
        split_files.recorded_cut_points(_recorded(tmp_path, **held), "height", groups=groups)


def test_a_split_without_a_freeze_record_holds_no_cut_points(tmp_path):
    write_split(tmp_path, _frame(ROWS), frozen=False)
    frozen = split_files.read_frozen_split(tmp_path, "my_split_v1", allow_unfrozen=True)
    with pytest.raises(ValueError, match="has no freeze record"):
        split_files.recorded_cut_points(frozen, "height", groups=3)


# --- a cloud location -------------------------------------------------------


@pytest.mark.parametrize("call", [
    pytest.param(lambda root, frozen: split_files.list_splits(root), id="list_splits"),
    pytest.param(lambda root, frozen: split_files.read_frozen_split(root, "my_split_v1"), id="read_frozen_split"),
    pytest.param(lambda root, frozen: split_files.freeze_split(root, "mine_v1", _drawn(), provenance=PROVENANCE),
                 id="freeze_split"),
    pytest.param(lambda root, frozen: split_files.freeze_split(root, "mine_v1", _drawn(), provenance=PROVENANCE,
                                                               dry_run=True), id="freeze_split-dry_run"),
    pytest.param(lambda root, frozen: split_files.add_subsets(root, "my_split_v1"), id="add_subsets"),
    pytest.param(lambda root, frozen: split_files.record_file_in_force(root, "my_split_v1"),
                 id="record_file_in_force"),
    pytest.param(lambda root, frozen: split_files.read_matched_sets(frozen, root), id="read_matched_sets"),
    pytest.param(lambda root, frozen: split_files.frozen_label_versions(root), id="frozen_label_versions"),
])
def test_a_cloud_location_without_its_filesystem_is_refused_by_every_split_function(tmp_path, monkeypatch, call):
    """Taken as a path of this computer, ``gs://`` names a folder ``gs:`` in the current one, which would read as
    empty and be written to."""
    frozen = split_files.read_frozen_split(write_matched(tmp_path / "local", _sets(SETS)), "my_split_v1")
    here = tmp_path / "here"
    here.mkdir()
    monkeypatch.chdir(here)
    monkeypatch.setattr(pd, "read_parquet", lambda *a, **k: pytest.fail("reached for the cloud location"))
    with pytest.raises(ValueError, match="is a URI but no filesystem= was given"):
        call("gs://bucket/study", frozen)
    assert list(here.iterdir()) == []


def test_a_cloud_location_with_its_filesystem_is_written_and_read(tmp_path, monkeypatch):
    from pyarrow import fs

    monkeypatch.chdir(tmp_path)
    (tmp_path / "bucket").mkdir()
    bucket = fs.SubTreeFileSystem(str(tmp_path), fs.LocalFileSystem())
    root = "gs://bucket/study"
    record = split_files.freeze_split(root, "mine_v1", _drawn(), provenance=PROVENANCE, filesystem=bucket)
    assert split_files.list_splits(root, filesystem=bucket) == ["mine_v1"]
    assert split_files.read_frozen_split(root, "mine_v1", filesystem=bucket).record == record
    assert [p.name for p in tmp_path.iterdir()] == ["bucket"]


# --- matched sets moved aside, and another program's record -----------------------------------------------------------


def test_matched_sets_moved_aside_are_not_listed_while_their_split_exists(tmp_path):
    frame = _drawn(pretrain_held_out_fraction=1, pretrain_select_fraction=0)
    folds = frame.set_index("participant_id")["task_fold"]
    same = [p for p in folds.index if folds[p] == 0][:2]
    split_files.freeze_split(tmp_path, "mine_v1", frame, provenance=PROVENANCE,
                             matched_sets=_member_sets([(1, same[0], "case"), (1, same[1], "control")]))
    split_files.freeze_split(tmp_path, "mine_v1", _drawn(pretrain_held_out_fraction=1, pretrain_select_fraction=0,
                                                         seed=12), provenance=PROVENANCE, overwrite=True)
    [aside] = (tmp_path / "splits").glob("mine_v1_matching.*.parquet")
    assert split_files.list_splits(tmp_path) == ["mine_v1"]
    # Its split gone, the file is somebody's to look at, and a name of another form was never RISE UP's.
    (tmp_path / "splits" / "mine_v1.parquet").rename(tmp_path / "splits" / "mine_v1_matching.old.parquet")
    assert split_files.list_splits(tmp_path) == [aside.name.removesuffix(".parquet"), "mine_v1_matching.old"]


def test_a_record_another_program_wrote_is_refused_by_that_programs_name(tmp_path):
    split_files.freeze_split(tmp_path, "mine_v1", _drawn(), provenance=PROVENANCE)
    path = tmp_path / "splits" / split_files.frozen_record_file("mine_v1")
    record = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**record, split_files.FROZEN_BY_KEY: "studytools.freeze"}), encoding="utf-8",
                    newline="\n")
    with pytest.raises(ValueError, match="its record says it was frozen by 'studytools.freeze'") as refused:
        split_files.freeze_split(tmp_path, "mine_v1", _drawn(seed=12), provenance=PROVENANCE, overwrite=True)
    assert split_files.MATCHING_RECORD_KEY not in str(refused.value)
