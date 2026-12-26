"""``python -m riseup.run.split``: draw a split over a store's cohort and freeze it."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from riseup.preprocessing.io import run_marker
from riseup.preprocessing.outcomes import labels, split_files, splits
from riseup.run import _entry
from riseup.run import split as runner
from tests.models.data.test_reader import _store

ARGS = ["--name", "mine_v1", "--n-folds", "2", "--seed", "7", "--pretrain-held-out-fraction", "0.5", "--pretrain-select-fraction", "0.25"]


@pytest.fixture
def root(tmp_path):
    (tmp_path / "store").mkdir()
    return _store(tmp_path / "store", n_participants=12, persons_per_shard=4, n_days=3)


def _argv(root, *extra):
    return ["--data-root", str(root), *ARGS, *extra]


def test_a_dry_run_prints_counts_and_writes_nothing(root, capsys):
    assert runner.main(_argv(root, "--dry-run")) == 0
    out = capsys.readouterr().out
    assert "participants   : 12" in out and "outer folds    : 2 over the held-out participants" in out
    assert "--dry-run" in out
    assert not (root / "splits").exists()
    assert "sub-0" not in out  # counts only, never an identifier


def test_a_run_freezes_the_drawn_split_with_its_provenance(root, capsys):
    assert runner.main(_argv(root)) == 0
    frozen = split_files.read_frozen_split(root, "mine_v1")
    ids = [f"sub-{i:03d}" for i in range(1, 13)]
    expected = splits.draw_folds(ids, pretrain_held_out_fraction=0.5, pretrain_select_fraction=0.25, n_folds=2, seed=7, fold_rule="dealt")
    assert frozen.assignment_hash == splits.assignment_hash(splits.parts_from_frame(expected))
    assert frozen.folds_frozen
    assert frozen.record["provenance"] == {
        "strategy": "hash", "seed": 7, "pretrain_held_out_fraction": 0.5, "pretrain_select_fraction": 0.25, "n_folds": 2,
        "fold_rule": "dealt", "stratified_on": None, "balanced_on": [], "n_excluded": 0, "subsets": None,
        "defaults": ["fold_rule"]}
    assert "record         : splits/mine_v1.frozen.json" in capsys.readouterr().out
    assert not run_marker.read_marker(root)


def test_the_same_run_again_writes_nothing_and_another_is_refused(root, capsys):
    assert runner.main(_argv(root)) == 0
    record = (root / "splits" / "mine_v1.frozen.json").read_text(encoding="utf-8")
    capsys.readouterr()
    assert runner.main(_argv(root)) == 0
    assert "already frozen with this assignment" in capsys.readouterr().out
    assert (root / "splits" / "mine_v1.frozen.json").read_text(encoding="utf-8") == record
    other = [a if a != "7" else "8" for a in _argv(root)]
    assert runner.main(other) == 1
    assert "is frozen" in capsys.readouterr().err
    assert runner.main([*other, "--overwrite"]) == 0
    assert len(list((root / "splits").glob("mine_v1.frozen.*.json"))) == 1


def test_everyone_in_test_is_a_cohort_with_nothing_to_pretrain(root):
    argv = ["--data-root", str(root), "--name", "all_test", "--n-folds", "2", "--seed", "3",
            "--pretrain-held-out-fraction", "1", "--pretrain-select-fraction", "0"]
    assert runner.main(argv) == 0
    frame = split_files.read_frozen_split(root, "all_test").frame
    assert set(frame["pretrain_set"]) == {"pretrain_held_out"}


def test_stratified_folds_record_the_labelling_they_were_drawn_on(root, capsys):
    ids = [f"sub-{i:03d}" for i in range(1, 13)]
    rows = pd.DataFrame({"participant_id": pd.array(ids[:8], dtype="string"),
                         "session_id": pd.array([pd.NA] * 8, dtype="string"),
                         "label_state": pd.array(["low", "high"] * 4, dtype="string")})
    rows["session_id"] = pd.array([f"ses-{i}" for i in range(8)], dtype="string")
    version = labels.write_label_file(root, "mood", rows, mode="session")
    assert runner.main(_argv(root, "--stratify-labelling", "mood", "--pretrain-held-out-fraction", "1",
                             "--pretrain-select-fraction", "0")) == 0
    out = capsys.readouterr().out
    assert "balance on labels/mood.parquet" in out and "unlabelled" in out
    record = split_files.read_frozen_split(root, "mine_v1").record
    assert record["provenance"]["stratified_on"] == {"labelling": "mood", "label_source_version": version}
    frame = split_files.read_frozen_split(root, "mine_v1").frame
    strata = runner.strata_from_labelling(rows, ids)
    per_fold = pd.crosstab(frame["task_fold"], frame["participant_id"].astype(str).map(strata))
    assert (per_fold.max() - per_fold.min() <= 1).all()


def test_each_setting_left_out_takes_its_recorded_default(root, capsys):
    """K is given (it has no default); everyone in pretrain_held_out, dealt parts, seed 0,
    subsets by the default mapping."""
    assert runner.main(["--data-root", str(root), "--name", "dflt", "--n-folds", "5"]) == 0
    out = capsys.readouterr().out
    assert "seed 0 (default), held-out fraction 1 (default), pre-training selection fraction 0 (default)" in out
    assert "outer folds    : 5 over the held-out participants, dealt (default)" in out
    assert "fit=2-4,select=1,evaluate=0 (the default mapping) (default)" in out
    frozen = split_files.read_frozen_split(root, "dflt")
    provenance = frozen.record["provenance"]
    assert provenance["defaults"] == ["fold_rule", "pretrain_held_out_fraction", "pretrain_select_fraction", "seed", "subsets"]
    assert provenance["subsets"] == {"task_fit": [2, 3, 4], "task_select": [1], "task_evaluate": [0]}
    assert frozen.subsets_frozen and frozen.record[split_files.SUBSETS_RECORD_KEY]["from"] == "folds"
    sizes = frozen.task_folds.value_counts()
    assert sizes.max() - sizes.min() <= 1  # dealt: within one person of each other


def test_a_live_run_on_the_store_is_refused(root):
    with run_marker.hold(root, command="another run"):
        assert runner.main(_argv(root)) == _entry.EXIT_RUN_IN_PROGRESS


def test_pretraining_refuses_an_empty_train_set_by_name(root, capsys):
    pytest.importorskip("torch")
    from riseup.run import pretrain

    argv = ["--data-root", str(root), "--name", "all_test", "--n-folds", "2", "--seed", "3",
            "--pretrain-held-out-fraction", "1", "--pretrain-select-fraction", "0"]
    assert runner.main(argv) == 0
    capsys.readouterr()
    code = pretrain.main(["--data-root", str(root), "--model", "dummy", "--objective", "next_token",
                          "--window-len", "2", "--max-gap-days", "7", "--day-start-hour", "0", "--split-strategy", "frozen",
                          "--split-name", "all_test",
                          "--device", "cpu", "--dry-run"])
    assert code == 2
    assert "the split puts nobody in" in capsys.readouterr().err  # pre-training's refusal (riseup.models.pretrain)


# --- --add-subsets -----------------------------------------------------------------------

SUBSET_ARGS = ["--name", "mine_v1", "--n-folds", "3", "--seed", "7", "--pretrain-held-out-fraction", "1", "--pretrain-select-fraction", "0",
               "--no-subsets"]


def _drawn_three(root):
    """A frozen split of everyone in pretrain_held_out, over three folds: what --add-subsets makes task sets from."""
    assert runner.main(["--data-root", str(root), *SUBSET_ARGS]) == 0
    return split_files.read_frozen_split(root, "mine_v1")


def test_add_subsets_dry_run_prints_the_mapping_and_counts_and_writes_nothing(root, capsys):
    _drawn_three(root)
    before = {p.name: p.read_bytes() for p in (root / "splits").iterdir()}
    capsys.readouterr()
    assert runner.main(["--data-root", str(root), "--name", "mine_v1", "--add-subsets", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "fit=2,select=1,evaluate=0  (the default mapping)" in out
    assert "task_fit" in out and "task_select" in out and "task_evaluate" in out and "--dry-run" in out
    assert "sub-0" not in out  # counts only, never an identifier
    assert {p.name: p.read_bytes() for p in (root / "splits").iterdir()} == before


def test_add_subsets_reads_the_split_past_the_budget_only_with_force_full_read(root, capsys):
    _drawn_three(root)
    capsys.readouterr()
    argv = ["--data-root", str(root), "--name", "mine_v1", "--add-subsets", "--byte-budget-gib", "0.000001"]
    assert (root / "splits" / "mine_v1.parquet").stat().st_size > 0.000001 * 1024**3
    assert runner.main(argv) == 1 and "byte budget" in capsys.readouterr().err
    assert runner.main([*argv, "--force-full-read"]) == 0


def test_add_subsets_freezes_them_from_the_folds_and_a_second_run_writes_nothing(root, capsys):
    drawn = _drawn_three(root)
    capsys.readouterr()
    argv = ["--data-root", str(root), "--name", "mine_v1", "--add-subsets", "fit=0,select=1,evaluate=2"]
    assert runner.main(argv) == 0
    assert "record         : splits/mine_v1.frozen.json" in capsys.readouterr().out
    frozen = split_files.read_frozen_split(root, "mine_v1")
    assert frozen.subsets_frozen and frozen.assignment_hash == drawn.assignment_hash
    assert frozen.fold_assignment_hash == drawn.fold_assignment_hash
    part_of = {0: "task_fit", 1: "task_select", 2: "task_evaluate"}
    assert (frozen.task_sets.astype(str) == frozen.task_folds.map(part_of)).all()
    assert frozen.record[split_files.SUBSETS_RECORD_KEY]["mapping"] == {
        "task_fit": [0], "task_select": [1], "task_evaluate": [2]}
    assert frozen.record["provenance"] == drawn.record["provenance"]
    assert len(list((root / "splits").glob("mine_v1.frozen.*.json"))) == 1
    assert not run_marker.read_marker(root)

    record = (root / "splits" / "mine_v1.frozen.json").read_text(encoding="utf-8")
    assert runner.main(argv) == 0
    assert "already holds these task sets" in capsys.readouterr().out
    assert (root / "splits" / "mine_v1.frozen.json").read_text(encoding="utf-8") == record
    # Other subsets once frozen: refused here, accepted with --overwrite on a split the package froze.
    other = ["--data-root", str(root), "--name", "mine_v1", "--add-subsets"]
    assert runner.main(other) == 1 and "other task sets" in capsys.readouterr().err
    assert runner.main([*other, "--overwrite"]) == 0


@pytest.mark.parametrize("mapping, message", [
    ("fit=0,select=1", "gives ['task_evaluate'] no fold"),
    ("fit=0-1,select=1,evaluate=2", "more than once"),
    ("fit=0,select=1,evaluate=3", "folds are 0..2"),
    ("train=0,select=1,evaluate=2", "cannot read"),
])
def test_a_mapping_that_does_not_name_every_fold_once_is_refused(root, capsys, mapping, message):
    _drawn_three(root)
    capsys.readouterr()
    assert runner.main(["--data-root", str(root), "--name", "mine_v1", "--add-subsets", mapping]) == 1
    assert message in capsys.readouterr().err


def test_add_subsets_refuses_a_split_without_folds_or_with_too_few(root, tmp_path, capsys):
    ids = [f"sub-{i:03d}" for i in range(1, 13)]
    frame = splits.draw_folds(ids, pretrain_held_out_fraction=0.5, pretrain_select_fraction=0.25, n_folds=2, seed=7, fold_rule="hash")
    split_files.freeze_split(root, "two_v1", frame, provenance={})
    split_files.freeze_split(root, "nofolds_v1", frame.drop(columns=splits.TASK_FOLD_COLUMN), provenance={})
    assert runner.main(["--data-root", str(root), "--name", "nofolds_v1", "--add-subsets"]) == 1
    assert "has no outer folds" in capsys.readouterr().err
    assert runner.main(["--data-root", str(root), "--name", "nofolds_v1", "--add-subsets", "fit=0,select=1,evaluate=2"]) == 1
    assert "has no outer folds" in capsys.readouterr().err
    assert runner.main(["--data-root", str(root), "--name", "two_v1", "--add-subsets"]) == 1
    assert "at least 3 outer folds" in capsys.readouterr().err
    assert runner.main(["--data-root", str(root), "--name", "absent_v1", "--add-subsets"]) == 1


def test_add_subsets_takes_none_of_the_draws_settings():
    with pytest.raises(SystemExit):
        runner.get_args(["--data-root", "x", "--name", "x", "--add-subsets", "--seed", "1"])
    with pytest.raises(SystemExit):
        runner.get_args(["--data-root", "x", "--name", "x", "--add-subsets", "--stratify-labelling", "L"])
    args = runner.get_args(["--data-root", "x", "--name", "x", "--add-subsets"])
    assert args.add_subsets == "" and args.seed is None


def test_a_dry_run_refuses_what_the_real_run_would(root, capsys):
    """Other subsets than those frozen: the dry run says so, as the real run would, and writes nothing."""
    _drawn_three(root)
    assert runner.main(["--data-root", str(root), "--name", "mine_v1", "--add-subsets"]) == 0
    before = {p.name: p.read_bytes() for p in (root / "splits").iterdir()}
    capsys.readouterr()
    other = ["--data-root", str(root), "--name", "mine_v1", "--add-subsets", "fit=0,select=1,evaluate=2", "--dry-run"]
    assert runner.main(other) == 1 and "other task sets" in capsys.readouterr().err
    assert runner.main([*other, "--overwrite"]) == 0
    assert {p.name: p.read_bytes() for p in (root / "splits").iterdir()} == before


def test_subsets_a_split_file_carries_unfrozen_are_replaced_only_when_asked(root, capsys):
    """A study's own subsets, not frozen yet, are never replaced by subsets made from the folds in silence."""
    drawn = _drawn_three(root)
    frame = drawn.frame.copy()
    frame[splits.TASK_SET_COLUMN] = pd.array(frame[splits.TASK_FOLD_COLUMN].map(
        {0: "task_fit", 1: "task_evaluate", 2: "task_select"}), dtype="string")
    frame.to_parquet(root / "splits" / "mine_v1.parquet", index=False)  # supplied, not frozen
    capsys.readouterr()
    argv = ["--data-root", str(root), "--name", "mine_v1", "--add-subsets"]
    assert runner.main(argv) == 1 and "not replaced silently" in capsys.readouterr().err
    assert runner.main([*argv, "--overwrite"]) == 0
    frozen = split_files.read_frozen_split(root, "mine_v1")
    assert frozen.subsets_frozen and (frozen.task_sets.astype(str) == frozen.task_folds.map(
        {0: "task_evaluate", 1: "task_select", 2: "task_fit"})).all()


# --- balancing on participants columns ------------------------------------------------------------

IDS = [f"sub-{i:03d}" for i in range(1, 13)]


def _people(root, *, levels: bool = True, **columns):
    """One row per store participant with ``columns`` (lists of 12); with ``levels``, a dictionary listing each
    text column's values under ``Levels``, which makes it a category a split may balance on."""
    frame = pd.DataFrame({"participant_id": pd.array(IDS, dtype="string"), **columns})
    frame.to_parquet(root / "participants.parquet", index=False)
    if levels:
        _levels(root, frame)


def _levels(root, frame):
    """``participants.json`` giving every text column but the id ``Levels``: each value it holds."""
    import json

    text = [c for c in frame.columns if c != "participant_id" and not pd.api.types.is_numeric_dtype(frame[c])]
    (root / "participants.json").write_text(json.dumps(
        {c: {"Levels": {str(v): str(v) for v in frame[c].dropna().unique()}} for c in text}), encoding="utf-8", newline="\n")


def test_a_categorical_column_balances_the_folds_and_prints_its_balance(root, capsys):
    _people(root, sex=pd.array(["f", "m"] * 6, dtype="string"))
    assert runner.main(["--data-root", str(root), "--name", "s", "--n-folds", "3", "--stratify-column", "sex"]) == 0
    out = capsys.readouterr().out
    assert "balance on sex (held-out participants per fold):" in out and "  f " in out
    frozen = split_files.read_frozen_split(root, "s")
    per_fold = pd.crosstab(frozen.task_folds.to_numpy(), frozen.task_folds.index.map(dict(zip(IDS, ["f", "m"] * 6))))
    assert (per_fold.max() - per_fold.min() <= 1).all()
    (source,) = frozen.record["provenance"]["balanced_on"]
    assert source["column"] == "sex" and source["missing"] == "refuse" and source["fingerprint"].startswith("sha256:")


def test_a_missing_value_is_refused_unless_a_policy_says_otherwise(root, capsys):
    _people(root, sex=pd.array(["f", "m"] * 5 + [None, None], dtype="string"))
    argv = ["--data-root", str(root), "--name", "s", "--n-folds", "2", "--stratify-column", "sex"]
    assert runner.main(argv) == 1 and "--missing sex=stratum" in capsys.readouterr().err
    assert runner.main([*argv, "--missing", "sex=stratum", "--dry-run"]) == 0
    assert "missing" in capsys.readouterr().out
    assert runner.main([*argv, "--missing", "sex=exclude"]) == 0
    frozen = split_files.read_frozen_split(root, "s")
    assert frozen.frame["pretrain_set"].isna().sum() == 2 and frozen.record["provenance"]["n_excluded"] == 2
    (source,) = frozen.record["provenance"]["balanced_on"]
    assert source["missing"] == "exclude" and source["n_missing"] == 2  # the policy given, recorded
    assert "2 excluded by a missing value" in capsys.readouterr().out


def test_a_column_that_is_not_per_person_is_refused_with_a_count(root, capsys):
    people = pd.DataFrame({"participant_id": pd.array(IDS + ["sub-001"], dtype="string"),
                           "session_id": pd.array(["a"] * 12 + ["b"], dtype="string"),
                           "age": [30.0] * 12 + [31.0]})
    people.to_parquet(root / "participants.parquet", index=False)
    argv = ["--data-root", str(root), "--name", "s", "--n-folds", "2", "--stratify-column", "age:q2"]
    assert runner.main(argv) == 1
    assert "not per-person: 1 participant(s)" in capsys.readouterr().err


def test_a_numeric_column_needs_bins_quantiles_or_cut_points(root, capsys):
    _people(root, year=[1950.0 + 5 * i for i in range(12)])
    argv = ["--data-root", str(root), "--name", "s", "--n-folds", "2", "--stratify-column"]
    assert runner.main([*argv, "year"]) == 1 and "give it bins" in capsys.readouterr().err
    assert runner.main([*argv, "year:q3", "--dry-run"]) == 0
    assert runner.main([*argv, "year:1970,1990"]) == 0
    (source,) = split_files.read_frozen_split(root, "s").record["provenance"]["balanced_on"]
    assert source["bins"] == {"rule": "edges", "edges": [1970.0, 1990.0]}


def test_the_hash_rule_balances_nothing(root, capsys):
    _people(root, sex=pd.array(["f", "m"] * 6, dtype="string"))
    assert runner.main(["--data-root", str(root), "--name", "s", "--n-folds", "2", "--fold-rule", "hash",
                        "--stratify-column", "sex"]) == 1
    assert "balances nothing" in capsys.readouterr().err


# --- a supplied split ---------------------------------------------------------------------------------


def test_a_supplied_copy_of_a_drawn_split_freezes_to_the_same_assignment(root, tmp_path, capsys):
    assert runner.main(["--data-root", str(root), "--name", "drawn", "--n-folds", "3"]) == 0
    drawn = split_files.read_frozen_split(root, "drawn")
    copy = tmp_path / "theirs.tsv"
    drawn.frame.to_csv(copy, sep="\t", index=False, lineterminator="\n")
    assert runner.main(["--data-root", str(root), "--name", "theirs", "--from-file", str(copy)]) == 0
    supplied = split_files.read_frozen_split(root, "theirs")
    assert supplied.assignment_hash == drawn.assignment_hash
    assert supplied.fold_assignment_hash == drawn.fold_assignment_hash
    assert supplied.subset_assignment_hash == drawn.subset_assignment_hash
    provenance = supplied.record["provenance"]
    assert provenance["strategy"] == "supplied" and provenance["source"] == "theirs.tsv"
    import hashlib

    assert provenance["source_sha256"] == hashlib.sha256(copy.read_bytes()).hexdigest()  # the bytes, not the name
    assert supplied.record[split_files.SUBSETS_RECORD_KEY]["from"] == "supplied"


def test_a_store_participant_missing_from_a_supplied_file_is_refused_or_put_outside(root, tmp_path, capsys):
    frame = pd.DataFrame({"participant_id": IDS[1:] + ["sub-999"], "pretrain_set": ["pretrain_held_out"] * 12,
                          "task_fold": [i % 2 for i in range(12)]})
    path = tmp_path / "theirs.csv"
    frame.to_csv(path, index=False, lineterminator="\n")
    argv = ["--data-root", str(root), "--name", "theirs", "--from-file", str(path)]
    assert runner.main(argv) == 1 and "1 participant(s) of the store are not in theirs.csv" in capsys.readouterr().err
    assert runner.main([*argv, "--outside-split"]) == 0
    out = capsys.readouterr().out
    assert "1 not in the store" in out and "outside        : 1 store participant" in out
    frozen = split_files.read_frozen_split(root, "theirs")
    assert frozen.record["provenance"]["n_outside_split"] == 1 and frozen.record["provenance"]["n_not_in_store"] == 1
    assert frozen.frame.set_index("participant_id").loc["sub-001", "pretrain_set"] is pd.NA


def test_supplied_matched_sets_are_checked_and_frozen_with_the_split(root, tmp_path, capsys):
    frame = pd.DataFrame({"participant_id": IDS, "pretrain_set": ["pretrain_held_out"] * 12, "task_fold": [i % 2 for i in range(12)]})
    path = tmp_path / "theirs.parquet"
    frame.to_parquet(path, index=False)
    sets = pd.DataFrame({"set_id": [1, 1, 2, 2], "task": "trait", "labelling": "mood", "case_state": "low",
                         "role": ["case", "control", "case", "control"],
                         "participant_id": ["sub-001", "sub-003", "sub-002", "sub-004"], "rank": [0, 1, 0, 1],
                         "window_start": pd.Timestamp("2024-01-01"), "window_end": pd.Timestamp("2024-01-07")})
    sets_path = tmp_path / "sets.parquet"
    sets.to_parquet(sets_path, index=False)
    argv = ["--data-root", str(root), "--name", "theirs", "--from-file", str(path), "--matched-sets", str(sets_path)]
    assert runner.main(argv) == 0
    frozen = split_files.read_frozen_split(root, "theirs")
    assert frozen.matching_frozen and frozen.record[split_files.FROZEN_BY_KEY] == split_files.FROZEN_BY
    assert len(split_files.read_matched_sets(frozen, root)) == 4
    across = sets.assign(participant_id=["sub-001", "sub-002", "sub-003", "sub-004"])  # sub-002 is in fold 1
    across.to_parquet(sets_path, index=False)
    assert runner.main([*argv[:3], "theirs2", *argv[4:]]) == 1
    assert "different outer folds" in capsys.readouterr().err


def test_the_ways_in_take_only_their_own_flags():
    for argv in (["--from-file", "f.tsv", "--seed", "1"], ["--from-file", "f.tsv", "--stratify-column", "sex"],
                 ["--outside-split"], ["--matched-sets", "s.parquet"], ["--stratify-column", "sex", "--missing", "age=stratum"],
                 ["--stratify-column", "sex", "--missing", "sex=drop"]):
        with pytest.raises(SystemExit):
            runner.get_args(["--data-root", "x", "--name", "x", *argv])


def test_a_supplied_text_file_reads_an_empty_or_na_split_as_in_no_set(root, tmp_path):
    lines = ["participant_id\tpretrain_set\ttask_fold"] + [f"{pid}\tpretrain_held_out\t{i % 2}" for i, pid in enumerate(IDS[:10])]
    lines += [f"{IDS[10]}\t\t", f"{IDS[11]}\tn/a\t"]
    path = tmp_path / "theirs.tsv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    assert runner.main(["--data-root", str(root), "--name", "theirs", "--from-file", str(path)]) == 0
    frame = split_files.read_frozen_split(root, "theirs").frame.set_index("participant_id")
    assert frame.loc[IDS[10], "pretrain_set"] is pd.NA and frame.loc[IDS[11], "pretrain_set"] is pd.NA


def test_a_store_participant_with_no_participants_row_is_counted_as_such(root, capsys):
    people = pd.DataFrame({"participant_id": pd.array(IDS[:10], dtype="string"),
                           "sex": pd.array(["f", "m"] * 5, dtype="string")})
    people.to_parquet(root / "participants.parquet", index=False)
    _levels(root, people)
    argv = ["--data-root", str(root), "--name", "s", "--n-folds", "2", "--stratify-column", "sex"]
    assert runner.main(argv) == 1
    assert "2 of the store's participants have no participants row at all" in capsys.readouterr().err
    assert runner.main([*argv, "--missing", "sex=stratum"]) == 0
    (source,) = split_files.read_frozen_split(root, "s").record["provenance"]["balanced_on"]
    assert source["n_no_participants_row"] == 2 and source["n_missing"] == 2


def test_a_supplied_text_file_reads_only_n_a_and_empty_as_missing(root, tmp_path, capsys):
    """``None``, ``NA`` and ``null`` are text in a supplied tsv or csv: a split value spelled so is refused with
    the rule, naming the user's file, never read as "in no set" in silence."""
    from riseup.preprocessing.tables import participants as participants_table

    lines = ["participant_id\tpretrain_set\ttask_fold"] + [f"{pid}\tpretrain_held_out\t{i % 2}" for i, pid in enumerate(IDS[:10])]
    lines += [f"{IDS[10]}\tNone\t", f"{IDS[11]}\tNA\t"]
    path = tmp_path / "theirs.tsv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    assert runner.main(["--data-root", str(root), "--name", "theirs", "--from-file", str(path)]) == 1
    err = capsys.readouterr().err
    assert "theirs.tsv" in err and "splits/theirs.parquet" not in err
    assert "'NA', 'None'" in err and "2 row(s)" in err and participants_table.MISSING_RULE in err
    assert not (root / "splits" / "theirs.parquet").exists()


def test_a_supplied_identifier_spelled_like_a_missing_token_is_an_identifier(root, tmp_path, capsys):
    frame = pd.DataFrame({"participant_id": IDS + ["NA"], "pretrain_set": ["pretrain_held_out"] * 13,
                          "task_fold": [i % 2 for i in range(13)]})
    path = tmp_path / "theirs.csv"
    frame.to_csv(path, index=False, lineterminator="\n")
    assert runner.main(["--data-root", str(root), "--name", "theirs", "--from-file", str(path)]) == 0
    assert "1 not in the store" in capsys.readouterr().out
    assert "NA" in set(split_files.read_frozen_split(root, "theirs").frame["participant_id"])


def test_a_dry_run_draw_makes_the_freeze_checks_the_real_run_makes(root, capsys):
    """A dry run refuses what the real run refuses, and says when the split is frozen identically."""
    assert runner.main(_argv(root)) == 0
    capsys.readouterr()
    other = [a if a != "7" else "8" for a in _argv(root)]
    assert runner.main([*other, "--dry-run"]) == 1
    assert "is frozen" in capsys.readouterr().err
    record = (root / "splits" / "mine_v1.frozen.json").read_text(encoding="utf-8")
    assert runner.main([*_argv(root), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "already frozen with this assignment" in out and "writes nothing" in out
    assert (root / "splits" / "mine_v1.frozen.json").read_text(encoding="utf-8") == record
    assert runner.main([*other, "--overwrite", "--dry-run"]) == 0  # overwrite is the real run's way through
    assert (root / "splits" / "mine_v1.frozen.json").read_text(encoding="utf-8") == record


def test_a_column_without_levels_is_refused_as_a_balancing_column(root, capsys):
    import json

    _people(root, levels=False, arm=pd.array(["a", "b"] * 6, dtype="string"))
    argv = ["--data-root", str(root), "--name", "s", "--n-folds", "2", "--stratify-column", "arm"]
    assert runner.main(argv) == 1
    assert "Levels" in capsys.readouterr().err
    (root / "participants.json").write_text(json.dumps({"arm": {"Levels": {"a": "Arm A", "b": "Arm B"}}}), encoding="utf-8", newline="\n")
    assert runner.main(argv) == 0


# --- what a draw records and warns -----------------------------------------------------------------------


def test_a_labelling_and_a_column_are_both_recorded_in_balanced_on(root):
    ids = [f"sub-{i:03d}" for i in range(1, 13)]
    rows = pd.DataFrame({"participant_id": pd.array(ids, dtype="string"),
                         "session_id": pd.array([f"ses-{i}" for i in range(12)], dtype="string"),
                         "label_state": pd.array(["low", "high"] * 6, dtype="string")})
    version = labels.write_label_file(root, "mood", rows, mode="session")
    _people(root, sex=pd.array(["f", "f", "m"] * 4, dtype="string"))
    assert runner.main(["--data-root", str(root), "--name", "s", "--n-folds", "2", "--stratify-labelling", "mood",
                        "--stratify-column", "sex"]) == 0
    provenance = split_files.read_frozen_split(root, "s").record["provenance"]
    labelling, column = provenance["balanced_on"]
    assert labelling == {"labelling": "mood", "label_source_version": version} == provenance["stratified_on"]
    assert column["column"] == "sex" and column["kind"] == "categorical"


def test_a_stratum_smaller_than_k_is_warned_by_name_and_size(root, capsys):
    _people(root, sex=pd.array(["f"] * 10 + ["x"] * 2, dtype="string"))
    assert runner.main(["--data-root", str(root), "--name", "s", "--n-folds", "3", "--stratify-column", "sex",
                        "--dry-run"]) == 0
    assert ("warning: stratum 'x' holds 2 held-out participant(s), fewer than the 3 parts: some parts hold none of it"
            in capsys.readouterr().out)


@pytest.mark.parametrize("parts", [["task_fold"], []])
def test_supplied_test_people_the_store_does_not_hold_are_warned_about(root, tmp_path, capsys, parts):
    frame = pd.DataFrame({"participant_id": IDS + ["sub-901", "sub-902"], "pretrain_set": ["pretrain_held_out"] * 14})
    if parts:
        frame["task_fold"] = [i % 2 for i in range(14)]
    path = tmp_path / "theirs.csv"
    frame.to_csv(path, index=False, lineterminator="\n")
    assert runner.main(["--data-root", str(root), "--name", "theirs", "--from-file", str(path), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "warning: 2 held-out participant(s) of the file are not in this dataset, so no analysis here scores them" in out
    assert ("they count in the parts shown" in out) is bool(parts)


def test_the_warnings_the_page_shows_are_in_plain_words(root, tmp_path, monkeypatch):
    """Study design shows the outcome record's warnings, the runner's own: no 'store', 'task' or 'fold' in them, and
    every count kept."""
    frame = pd.DataFrame({"participant_id": IDS + ["sub-901", "sub-902"], "pretrain_set": ["pretrain_held_out"] * 14,
                          "task_fold": [i % 2 for i in range(14)]})
    path = tmp_path / "theirs.csv"
    frame.to_csv(path, index=False, lineterminator="\n")
    target = tmp_path / "outcome.json"
    monkeypatch.setenv(_entry.RESULT_ENV, str(target))
    assert runner.main(["--data-root", str(root), "--name", "theirs", "--from-file", str(path), "--dry-run"]) == 0
    _people(root, sex=pd.array(["f"] * 10 + ["x"] * 2, dtype="string"))
    warnings = json.loads(target.read_text(encoding="utf-8"))["warnings"]
    assert runner.main(["--data-root", str(root), "--name", "s", "--n-folds", "3", "--stratify-column", "sex",
                        "--dry-run"]) == 0
    warnings += json.loads(target.read_text(encoding="utf-8"))["warnings"]
    assert len(warnings) == 2 and "2 held-out participant(s)" in warnings[0] and "the 3 parts" in warnings[1]
    for words in warnings:
        assert not any(term in words for term in ("store", "task", "fold")), words


def test_each_warning_keeps_its_facts_for_the_page_to_word(root, tmp_path, monkeypatch):
    """The outcome record holds each warning's facts beside its text (``warning_facts``), from which Study design
    words it (``split_use.warning_words``): the stratum's value per balancing source, its size and the folds it
    misses."""
    from riseup.viz.views import split_use

    target = tmp_path / "outcome.json"
    monkeypatch.setenv(_entry.RESULT_ENV, str(target))
    _people(root, sex=pd.array(["f"] * 10 + ["x"] * 2, dtype="string"))
    assert runner.main(["--data-root", str(root), "--name", "s", "--n-folds", "3", "--stratify-column", "sex",
                        "--dry-run"]) == 0
    record = json.loads(target.read_text(encoding="utf-8"))
    ((facts,),) = [record["warning_facts"]]
    assert facts["text"] == record["warnings"][0]
    assert (facts["kind"], facts["values"], facts["size"], facts["places"], facts["of"]) == (
        "stratum", [{"name": "sex", "value": "x"}], 2, "parts", 3)
    assert len(facts["missed"]) == 1
    assert split_use.warning_words(facts) == (
        f"Only 2 people have sex x, fewer than the 3 folds: fold {facts['missed'][0]} has none.")


def test_a_label_files_value_in_a_warning_is_each_persons_every_category_and_said_so(root, tmp_path, monkeypatch):
    """On an episodic root ⑤ may warn *Only 1 person has mood_state episode and group case* while ② counts 32
    people with *episode*. The stratum of a label file is each person's set of categories over all their
    labels (``strata_from_labelling``), so the one person is the only one whose every label is *episode*; the page
    says so, the column's value first, and the count is the runner's, unchanged."""
    from riseup.viz.views import split_use

    rows = pd.DataFrame({
        "participant_id": pd.array([pid for pid in IDS for _ in range(2)], dtype="string"),
        "session_id": pd.array(["ses-01", "ses-02"] * len(IDS), dtype="string"),
        # sub-001: episode at both sessions; sub-002..007: episode, then well; the others: well at both.
        "label_state": pd.array(["episode", "episode"] + ["episode", "well"] * 6 + ["well", "well"] * 5,
                                dtype="string")})
    labels.write_label_file(root, "mood", rows, mode="session")
    _people(root, sex=pd.array(["f"] * 12, dtype="string"))
    target = tmp_path / "outcome.json"
    monkeypatch.setenv(_entry.RESULT_ENV, str(target))
    assert runner.main(["--data-root", str(root), "--name", "s", "--n-folds", "3", "--stratify-labelling", "mood",
                        "--stratify-column", "sex", "--dry-run"]) == 0
    record = json.loads(target.read_text(encoding="utf-8"))
    (facts,) = [f for f in record["warning_facts"] if f["kind"] == "stratum"]
    assert facts["values"] == [{"name": "mood", "value": "episode"}, {"name": "sex", "value": "f"}]
    assert facts["size"] == 1  # the one person whose every label is episode; 7 hold it at some session
    folds = " and ".join(str(f) for f in facts["missed"])
    assert split_use.balance_of(record).warnings == (
        f"Only 1 person has sex f and mood episode (no other category in any of their labels), fewer than the 3 "
        f"folds: folds {folds} have none.",)
    # A person with no label in the file is said to have none, never "unlabelled".
    words = split_use.warning_words({**facts, "values": [{"name": "mood", "value": "unlabelled"},
                                                         {"name": "sex", "value": "f"}]}, label_files=(True, False))
    assert words.startswith("Only 1 person has sex f and no label in mood, ")


# --- the split runner's nits -------------------------------------------------------------------------------


def test_a_balancing_column_that_names_no_column_is_a_usage_error_not_a_traceback(capsys):
    with pytest.raises(SystemExit) as stopped:
        runner.get_args(["--data-root", "x", "--name", "x", "--n-folds", "2", "--stratify-column", ":q3"])
    assert stopped.value.code == 2 and "names no column" in capsys.readouterr().err


def test_the_balancing_sources_records_are_printed(root, capsys):
    ids = [f"sub-{i:03d}" for i in range(1, 13)]
    rows = pd.DataFrame({"participant_id": pd.array(ids, dtype="string"),
                         "session_id": pd.array([f"ses-{i}" for i in range(12)], dtype="string"),
                         "label_state": pd.array(["low", "high"] * 6, dtype="string")})
    version = labels.write_label_file(root, "mood", rows, mode="session")
    _people(root, year=[1950.0 + 5 * i for i in range(12)])
    assert runner.main(["--data-root", str(root), "--name", "s", "--n-folds", "2", "--stratify-labelling", "mood",
                        "--stratify-column", "year:1970,1990", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert f"labels/mood.parquet, label_source_version {version}" in out
    assert "year: numeric, in bins at 1970, 1990" in out and "missing: refuse" in out and "fingerprint sha256:" in out


def test_supplied_matched_sets_are_priced_and_named_in_the_record(root, tmp_path, capsys, monkeypatch):
    from riseup.preprocessing.io import budget

    frame = pd.DataFrame({"participant_id": IDS, "pretrain_set": ["pretrain_held_out"] * 12, "task_fold": [i % 2 for i in range(12)]})
    path = tmp_path / "theirs.parquet"
    frame.to_parquet(path, index=False)
    sets = pd.DataFrame({"set_id": [1, 1], "task": "trait", "labelling": "mood", "case_state": "low",
                         "role": ["case", "control"], "participant_id": ["sub-001", "sub-003"], "rank": [0, 1],
                         "window_start": pd.Timestamp("2024-01-01"), "window_end": pd.Timestamp("2024-01-07")})
    sets_path = tmp_path / "sets.parquet"
    sets.to_parquet(sets_path, index=False)
    argv = ["--data-root", str(root), "--name", "theirs", "--from-file", str(path), "--matched-sets", str(sets_path)]
    assert runner.main(argv) == 0
    import hashlib

    provenance = split_files.read_frozen_split(root, "theirs").record["provenance"]
    assert provenance["matched_sets_source"] == "sets.parquet"
    assert provenance["matched_sets_sha256"] == hashlib.sha256(sets_path.read_bytes()).hexdigest()
    real = budget.refusal
    monkeypatch.setattr(budget, "refusal", lambda n, **k: "too big" if n == sets_path.stat().st_size else real(n, **k))
    assert runner.main([*argv[:3], "theirs2", *argv[4:]]) == 2
    assert "too big" in capsys.readouterr().err


@pytest.mark.parametrize("over", ["split", "matched_sets"])
def test_an_over_budget_supplied_file_is_refused_before_it_is_read(root, tmp_path, capsys, monkeypatch, over):
    """Priced from its size: neither the split file nor the matched-sets file is read past the budget."""
    import pathlib

    small = tmp_path / "theirs.tsv"
    pd.DataFrame({"participant_id": IDS, "pretrain_set": ["pretrain_held_out"] * 12,
                  "task_fold": [i % 2 for i in range(12)]}).to_csv(small, sep="\t", index=False, lineterminator="\n")
    big = tmp_path / "big.tsv"
    big.write_bytes(b"x" * (256 * 1024))
    reads = []
    real = pathlib.Path.read_bytes
    monkeypatch.setattr(pathlib.Path, "read_bytes", lambda self: reads.append(self.resolve()) or real(self))
    argv = ["--data-root", str(root), "--name", "theirs", "--byte-budget-gib", "0.000001"]
    argv += ["--from-file", str(big)] if over == "split" else ["--from-file", str(small), "--matched-sets", str(big)]
    assert small.stat().st_size < 1024 < big.stat().st_size
    assert runner.main(argv) == 2 and "--byte-budget-gib" in capsys.readouterr().err
    assert big.resolve() not in reads


def test_stratifying_on_a_value_labelling_is_refused_by_name(root, capsys):
    """A value file (label_value) holds no states, so it cannot give each person a stratum: not built."""
    ids = [f"sub-{i:03d}" for i in range(1, 13)]
    rows = pd.DataFrame({"participant_id": pd.array(ids[:8], dtype="string"),
                         "session_id": pd.array([f"ses-{i}" for i in range(8)], dtype="string"),
                         "label_value": [float(i) for i in range(8)]})
    labels.write_label_file(root, "phq9_total", rows, mode="session")
    assert runner.main(_argv(root, "--stratify-labelling", "phq9_total", "--pretrain-held-out-fraction", "1",
                             "--pretrain-select-fraction", "0")) == 1
    err = capsys.readouterr().err
    assert "labels/phq9_total.parquet is a value label file" in err and "not built" in err
    assert not (root / "splits").exists()


def test_a_dry_run_adds_its_exact_counts_and_balance_to_the_outcome_record(root, monkeypatch, tmp_path):
    """What the dashboard's Model ▸ Split reads before a split is frozen."""
    ids = [f"sub-{i:03d}" for i in range(1, 13)]
    rows = pd.DataFrame({"participant_id": pd.array(ids[:8], dtype="string"),
                         "session_id": pd.array([f"ses-{i}" for i in range(8)], dtype="string"),
                         "label_state": pd.array(["low", "high"] * 4, dtype="string")})
    labels.write_label_file(root, "mood", rows, mode="session")
    target = tmp_path / "outcome.json"
    monkeypatch.setenv(_entry.RESULT_ENV, str(target))
    assert runner.main(["--data-root", str(root), "--name", "mine_v1", "--n-folds", "2",
                        "--fractions", "fit=1/2,select=1/4,evaluate=1/4", "--stratify-labelling", "mood",
                        "--dry-run"]) == 0
    outcome = json.loads(target.read_text(encoding="utf-8"))
    assert outcome["dry_run"] is True and outcome["n_participants"] == 12
    assert outcome["sets"] == {"pretrain_fit": 0, "pretrain_select": 0, "pretrain_held_out": 12}
    assert sum(outcome["parts"].values()) == 12 and set(outcome["parts"]) == {"0", "1"}
    assert sum(outcome["subsets"].values()) == 12
    by_part = [r for r in outcome["balance"] if r["where"] in ("0", "1")]
    by_subset = [r for r in outcome["balance"] if r["where"].startswith("task_")]
    assert {r["stratum"] for r in by_part} == {"low", "high", "unlabelled"}
    assert sum(r["n_participants"] for r in by_part) == 12 == sum(r["n_participants"] for r in by_subset)
    assert not (root / "splits").exists()


def test_a_supplied_files_dry_run_adds_its_exact_counts_to_the_outcome_record(root, monkeypatch, tmp_path):
    """What Study design's *Use your own file* shows before the split is frozen: the sets, parts and task sets as
    the file gives them, and the people put in no set or not in the store."""
    frame = pd.DataFrame({"participant_id": IDS[1:] + ["sub-999"], "pretrain_set": ["pretrain_held_out"] * 10 + ["pretrain_fit"] * 2,
                          "task_fold": [i % 2 for i in range(10)] + [None, None],
                          "task_set": ["task_fit", "task_select", "task_evaluate", "task_fit", "task_fit",
                                          "task_select", "task_evaluate", "task_fit", "task_fit", "task_fit",
                                          None, None]})
    path = tmp_path / "theirs.csv"
    frame.to_csv(path, index=False, lineterminator="\n")
    target = tmp_path / "outcome.json"
    monkeypatch.setenv(_entry.RESULT_ENV, str(target))
    assert runner.main(["--data-root", str(root), "--name", "theirs", "--from-file", str(path), "--outside-split",
                        "--dry-run"]) == 0
    outcome = json.loads(target.read_text(encoding="utf-8"))
    assert outcome["dry_run"] is True and outcome["n_participants"] == 13 and outcome["n_listed"] == 12
    assert (outcome["n_outside_split"], outcome["n_not_in_store"]) == (1, 1)
    assert outcome["sets"] == {"pretrain_fit": 2, "pretrain_select": 0, "pretrain_held_out": 10}
    assert outcome["parts"] == {"0": 5, "1": 5}
    assert outcome["subsets"] == {"task_fit": 6, "task_select": 2, "task_evaluate": 2}
    assert len(outcome["warnings"]) == 0  # the participant not in the store is in pretrain_fit, so no fold misses them
    assert not (root / "splits").exists()


def test_a_category_fewer_than_k_keeps_its_facts_with_the_sets_it_misses(root, tmp_path, monkeypatch):
    """A label file's category with fewer people than the folds is warned, and its facts name the folds it
    misses and the sets made from them, which the page words (``split_use.warning_words``)."""
    from riseup.viz.views import split_use

    ids = [f"sub-{i:03d}" for i in range(1, 13)]
    rows = pd.DataFrame({"participant_id": pd.array(ids, dtype="string"),
                         "session_id": pd.array([f"ses-{i}" for i in range(12)], dtype="string"),
                         "label_state": pd.array(["low"] * 10 + ["rare"] * 2, dtype="string")})
    labels.write_label_file(root, "mood", rows, mode="session")
    target = tmp_path / "outcome.json"
    monkeypatch.setenv(_entry.RESULT_ENV, str(target))
    assert runner.main(["--data-root", str(root), "--name", "s", "--n-folds", "3", "--stratify-labelling", "mood",
                        "--dry-run"]) == 0
    record = json.loads(target.read_text(encoding="utf-8"))
    assert [f["text"] for f in record["warning_facts"]] == record["warnings"]
    stratum, category = record["warning_facts"]
    assert stratum["kind"] == "stratum" and stratum["values"] == [{"name": "mood", "value": "rare"}]
    assert (category["kind"], category["label_file"], category["category"], category["size"], category["of"]) == (
        "category", "mood", "rare", 2, 3)
    (missed,) = category["missed"]
    assert category["missed_sets"] == [{0: "task_evaluate", 1: "task_select", 2: "task_fit"}[missed]]
    assert split_use.warning_words(category).startswith(
        f"Only 2 people have the category rare of mood, fewer than the 3 folds: fold {missed} has none, and so the ")


# --- a supplied file without pretrain_set --------------------------------------------------------------


def test_a_supplied_file_without_pretrain_set_holds_everyone_it_lists_out_of_pretraining(root, tmp_path, capsys):
    """Said in the printout, frozen with the column written in full, and the same split as the file with it."""
    path = tmp_path / "theirs.csv"
    pd.DataFrame({"participant_id": IDS[1:], "task_fold": [i % 2 for i in range(11)]}).to_csv(
        path, index=False, lineterminator="\n")
    argv = ["--data-root", str(root), "--name", "theirs", "--from-file", str(path), "--outside-split"]
    assert runner.main([*argv, "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "pretrain_set   : not in theirs.csv, so everyone it lists is held out from pre-training" in out
    assert "  pretrain_held_out: 11" in out and "  pretrain_fit     : 0" in out
    assert runner.main(argv) == 0
    frozen = split_files.read_frozen_split(root, "theirs")
    by_id = frozen.frame.set_index("participant_id")["pretrain_set"]
    assert by_id.loc["sub-001"] is pd.NA  # the store participant the file does not list: in no set (--outside-split)
    assert by_id.drop("sub-001").tolist() == ["pretrain_held_out"] * 11
    filled = tmp_path / "filled.csv"
    pd.read_csv(path).assign(pretrain_set="pretrain_held_out").to_csv(filled, index=False, lineterminator="\n")
    assert runner.main(["--data-root", str(root), "--name", "filled", "--from-file", str(filled),
                        "--outside-split"]) == 0
    other = split_files.read_frozen_split(root, "filled")
    assert (other.assignment_hash, other.fold_assignment_hash) == (frozen.assignment_hash,
                                                                   frozen.fold_assignment_hash)


def test_a_supplied_file_without_participant_id_is_refused_by_name(root, tmp_path, capsys):
    path = tmp_path / "theirs.csv"
    pd.DataFrame({"person": IDS, "pretrain_set": ["pretrain_held_out"] * 12}).to_csv(path, index=False,
                                                                                     lineterminator="\n")
    assert runner.main(["--data-root", str(root), "--name", "theirs", "--from-file", str(path)]) == 1
    assert "theirs.csv lacks the column(s) ['participant_id']" in capsys.readouterr().err


def test_pretraining_refuses_a_split_supplied_without_pretrain_set_by_name(root, tmp_path, capsys):
    pytest.importorskip("torch")
    from riseup.run import pretrain

    path = tmp_path / "theirs.csv"
    pd.DataFrame({"participant_id": IDS}).to_csv(path, index=False, lineterminator="\n")
    assert runner.main(["--data-root", str(root), "--name", "theirs", "--from-file", str(path)]) == 0
    capsys.readouterr()
    code = pretrain.main(["--data-root", str(root), "--model", "dummy", "--objective", "next_token",
                          "--window-len", "2", "--max-gap-days", "7", "--day-start-hour", "0",
                          "--split-strategy", "frozen", "--split-name", "theirs", "--device", "cpu", "--dry-run"])
    assert code == 2
    err = capsys.readouterr().err
    assert "the split puts nobody in pretrain_fit" in err and "without a pretrain_set column" in err


# --- a live run seen first, and the refusals in the command's own words ----------------------------------------------


@pytest.mark.parametrize("extra", [(), ("--dry-run",)])
@pytest.mark.parametrize("way", ["draw", "supply", "add_subsets"])
def test_a_live_run_is_seen_before_anything_is_read(root, tmp_path, capsys, monkeypatch, way, extra):
    if way == "add_subsets":
        _drawn_three(root)
    argv = {"draw": _argv(root),
            "supply": ["--data-root", str(root), "--name", "mine_v1", "--from-file", str(tmp_path / "not-there.tsv")],
            "add_subsets": ["--data-root", str(root), "--name", "mine_v1", "--add-subsets"]}[way]
    capsys.readouterr()
    with monkeypatch.context() as patched:
        patched.setattr(runner, "store_participants",
                        lambda *a, **k: pytest.fail("the store was read beside a live run"))
        patched.setattr(split_files, "read_frozen_split",
                        lambda *a, **k: pytest.fail("the split was read beside a live run"))
        with run_marker.hold(root, command="another run"):
            assert runner.main([*argv, *extra]) == _entry.EXIT_RUN_IN_PROGRESS
        out = capsys.readouterr()
        assert "REFUSING TO START: Another run is writing this dataset" in out.err and out.out == ""
        with run_marker.reading(root, command="a model run", reads=run_marker.parts(splits=["mine_v1"])):
            assert runner.main([*argv, *extra]) == _entry.EXIT_RUN_IN_PROGRESS
        assert "A model run is reading split 'mine_v1'" in capsys.readouterr().err


def test_a_split_already_frozen_the_same_way_is_refused_too_beside_a_live_run(root, capsys):
    assert runner.main(_argv(root)) == 0
    with run_marker.hold(root, command="another run"):
        assert runner.main(_argv(root)) == _entry.EXIT_RUN_IN_PROGRESS
    with run_marker.reading(root, command="a model run", reads=run_marker.parts(splits=["another"])):
        assert runner.main(_argv(root)) == 0


def test_a_refused_redraw_names_the_commands_option(root, capsys):
    assert runner.main(_argv(root)) == 0
    other = [a if a != "7" else "8" for a in _argv(root)]
    capsys.readouterr()
    for extra in ((), ("--dry-run",)):
        assert runner.main([*other, *extra]) == 1
        err = capsys.readouterr().err
        assert "or pass --overwrite to replace it" in err and "overwrite=True" not in err


def test_a_coverage_read_over_the_byte_budget_is_refused_with_one_prefix(root, capsys, monkeypatch):
    from riseup.preprocessing.io import budget, canonical

    monkeypatch.setattr(canonical, "read_shard_index", lambda *a, **k: None)  # as a single-file store reads
    assert runner.main([*_argv(root), "--byte-budget-gib", "1e-9"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("error: this run would read") and "REFUSED" not in err
    assert issubclass(budget.OverBudget, ValueError)
