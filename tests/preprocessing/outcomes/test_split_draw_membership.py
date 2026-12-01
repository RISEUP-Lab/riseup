"""Every path a split is drawn by gives each person a pinned part, set and fold; and the gate's refusal of other names.

The literals below pin, on 40 made-up people, what each draw path gives: the hash and permutation strategies, parts
dealt with strata and by the hash rule, task sets made from whole parts, task sets drawn from fractions (with and
without parts), and ``riseup.run.split --add-subsets``. A change that moves anyone between parts, sets or folds fails
here.

A token is three characters: the pre-training set (``f`` ``pretrain_fit``, ``s`` ``pretrain_select``, ``h``
``pretrain_held_out``), the task set (``F`` ``task_fit``, ``S`` ``task_select``, ``E`` ``task_evaluate``) and the
outer fold, each ``-`` where the person has none.
"""

from __future__ import annotations

import pandas as pd
import pytest

from riseup.preprocessing.outcomes import split_files, splits

IDS = [f"sub-{i:02d}" for i in range(40)]
STRATA = {pid: ("a" if i % 3 == 0 else "b" if i % 3 == 1 else "c") for i, pid in enumerate(IDS)}

PART = {"f": splits.PRETRAIN_FIT, "s": splits.PRETRAIN_SELECT, "h": splits.PRETRAIN_HELD_OUT}
SET = {"F": splits.TASK_FIT, "S": splits.TASK_SELECT, "E": splits.TASK_EVALUATE}

#: Each draw path's tokens, one per person in ``IDS`` order.
PINNED = {
    "hash": "f-- h-- s-- f-- f-- f-- f-- s-- s-- h-- h-- f-- s-- s-- f-- h-- f-- s-- f-- f-- f-- f-- s-- h-- h-- s-- "
            "f-- h-- f-- f-- f-- h-- h-- f-- h-- f-- s-- s-- f-- f--",
    "permutation": "s-- f-- f-- h-- s-- f-- f-- f-- f-- h-- s-- f-- s-- h-- h-- f-- f-- h-- f-- h-- s-- f-- h-- f-- "
                   "h-- f-- h-- h-- s-- f-- s-- f-- s-- f-- f-- f-- f-- f-- h-- h--",
    "folds_dealt_stratified": "h-0 h-2 h-1 h-1 h-1 h-0 h-0 h-2 h-1 h-0 h-1 h-2 f-- h-1 f-- h-1 s-- f-- h-0 h-0 h-2 "
                              "f-- h-0 h-0 h-1 h-0 s-- h-2 f-- h-2 h-1 h-0 h-1 h-2 h-2 h-1 h-2 h-2 h-0 f--",
    "folds_hash": "h-2 h-3 h-3 h-0 h-2 f-- h-3 h-2 f-- h-2 h-3 h-2 h-1 h-2 h-3 f-- h-0 h-3 f-- f-- h-1 h-1 f-- h-2 "
                  "h-2 s-- h-1 f-- h-2 h-3 h-2 h-2 h-0 h-1 h-2 h-1 s-- f-- s-- s--",
    "folds_with_mapping": "hE0 hF4 hF2 hS1 hS1 hF4 hS1 hF3 hF3 hF3 hE0 hS1 hF3 hF2 hF2 hE0 hE0 hF4 hF2 hS1 hF3 hF4 "
                          "hF3 hF3 hE0 hF2 hF2 hS1 hF4 hS1 hF4 hS1 hE0 hF2 hF4 hE0 hF3 hE0 hF4 hF2",
    "fractions_stratified": "hF- hE- hE- hF- hE- hF- hF- hF- s-- f-- f-- hE- hE- s-- hS- hF- s-- s-- s-- s-- hS- "
                            "hS- hF- hF- hF- hS- hF- hE- s-- hF- hF- hS- hF- hF- hF- hF- hS- hF- hF- f--",
    "folds_and_fractions": "hF0 hF0 hF1 hE0 hE0 hF2 hE1 hF0 hS0 hF2 hF0 hF2 hF2 hF1 hE1 hE1 hS1 hF0 f-- hS2 hF0 "
                           "hS1 hE1 hF2 f-- hF0 hE2 f-- hE2 hS1 hE0 hS1 hF1 hS2 hS2 hS1 hF2 hF0 hF2 f--",
    "add_subsets": "hF0 hF0 hE1 s-- f-- hF0 hE1 hE1 hF3 hS2 hF3 hS2 hF0 hF0 hS2 s-- hF3 hF0 hS2 hE1 hE1 hF3 f-- hS2 "
                   "hF3 hS2 hS2 hE1 hF3 hE1 s-- hS2 hE1 hE1 hF0 hF0 hF3 hF3 hF0 hS2",
}


def _expected(path: str) -> pd.DataFrame:
    rows = []
    for pid, token in zip(IDS, PINNED[path].split()):
        rows.append({"participant_id": pid, "part": PART.get(token[0]), "set": SET.get(token[1]),
                     "fold": None if token[2] == "-" else int(token[2])})
    return pd.DataFrame(rows).set_index("participant_id")


def _observed(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.set_index(frame["participant_id"].astype(str)).reindex(IDS)

    def column(name):
        if name not in frame.columns:
            return [None] * len(frame)
        return [None if pd.isna(v) else v for v in frame[name]]

    out = pd.DataFrame({"part": column(splits.PRETRAIN_SET_COLUMN), "set": column(splits.TASK_SET_COLUMN),
                        "fold": [None if v is None else int(v) for v in column(splits.TASK_FOLD_COLUMN)]},
                       index=pd.Index(IDS, name="participant_id"))
    return out


def _from_assignment(parts: dict) -> pd.DataFrame:
    part_of = {pid: name for name, ids in parts.items() for pid in ids}
    return pd.DataFrame({"participant_id": IDS, splits.PRETRAIN_SET_COLUMN: [part_of.get(pid) for pid in IDS]})


def _draw(path: str, tmp_path) -> pd.DataFrame:
    if path in ("hash", "permutation"):
        return _from_assignment(splits.assign(IDS, pretrain_select_fraction=0.2, pretrain_held_out_fraction=0.3,
                                              seed=7, strategy=path))
    if path == "folds_dealt_stratified":
        return splits.draw_split(IDS, pretrain_held_out_fraction=0.7, pretrain_select_fraction=0.1, seed=11, n_folds=3,
                                 fold_rule="dealt", fractions=None, subset_mapping=None, strata=STRATA)
    if path == "folds_hash":
        return splits.draw_split(IDS, pretrain_held_out_fraction=0.8, pretrain_select_fraction=0.1, seed=5, n_folds=4,
                                 fold_rule="hash", fractions=None, subset_mapping=None)
    if path == "folds_with_mapping":
        return splits.draw_split(IDS, pretrain_held_out_fraction=1.0, pretrain_select_fraction=0.0, seed=2, n_folds=5,
                                 fold_rule="dealt", fractions=None, subset_mapping=splits.default_subset_mapping(5),
                                 strata=STRATA)
    if path == "fractions_stratified":
        return splits.draw_split(IDS, pretrain_held_out_fraction=0.75, pretrain_select_fraction=0.15, seed=13,
                                 n_folds=None, fold_rule=None, fractions={"fit": 0.6, "select": 0.2, "evaluate": 0.2},
                                 subset_mapping=None, strata=STRATA)
    if path == "folds_and_fractions":
        return splits.draw_split(IDS, pretrain_held_out_fraction=0.9, pretrain_select_fraction=0.0, seed=17, n_folds=3,
                                 fold_rule="dealt", fractions={"fit": "1/2", "select": "1/4", "evaluate": "1/4"},
                                 subset_mapping=None)
    assert path == "add_subsets"
    from riseup.run import split as split_runner

    frame = splits.draw_split(IDS, pretrain_held_out_fraction=0.85, pretrain_select_fraction=0.05, seed=19, n_folds=4,
                              fold_rule="dealt", fractions=None, subset_mapping=None)
    split_files.freeze_split(tmp_path, "draws_v1", frame, provenance={"strategy": "hash"})
    assert split_runner.main(["--data-root", str(tmp_path), "--name", "draws_v1", "--add-subsets",
                              "fit=0+3,select=2,evaluate=1"]) == 0
    return split_files.read_frozen_split(tmp_path, "draws_v1").frame


@pytest.mark.parametrize("path", sorted(PINNED))
def test_every_draw_path_puts_each_person_in_the_pinned_part_set_and_fold(path, tmp_path):
    pd.testing.assert_frame_equal(_observed(_draw(path, tmp_path)), _expected(path), check_dtype=False)


# --- the gate: a file in names RISE UP does not read is refused, with the map, by both ways in -----------------

OTHER_NAMES = pd.DataFrame({"participant_id": IDS[:6], "split": ["train", "val", "test", "test", "test", "test"],
                          "test_fold": [None, None, 0, 1, 0, 1]})


def _refused_with_the_map(message: str) -> bool:
    """The refusal lists the columns, then the values, each with the name RISE UP reads in its place."""
    columns = (splits.PRETRAIN_SET_COLUMN, splits.TASK_SET_COLUMN, splits.TASK_FOLD_COLUMN)
    listed = message.split("Columns: ")[1].split(" Values: ")
    return len(listed) == 2 and all(f"{other} -> {new}" in listed[new not in columns]
                                    for other, new in splits.OLD_SPLIT_NAMES.items())


def test_a_frozen_file_in_names_riseup_does_not_read_is_refused_with_the_map(tmp_path):
    (tmp_path / "splits").mkdir()
    OTHER_NAMES.to_parquet(tmp_path / "splits" / "theirs_v1.parquet", index=False)
    with pytest.raises(ValueError) as refused:
        split_files.read_frozen_split(tmp_path, "theirs_v1", allow_unfrozen=True)
    assert _refused_with_the_map(str(refused.value))
    renamed = OTHER_NAMES.rename(columns={"split": splits.PRETRAIN_SET_COLUMN, "test_fold": splits.TASK_FOLD_COLUMN})
    renamed.to_parquet(tmp_path / "splits" / "theirs_v1.parquet", index=False)  # RISE UP's columns, other values
    with pytest.raises(ValueError) as refused:
        split_files.read_frozen_split(tmp_path, "theirs_v1", allow_unfrozen=True)
    assert _refused_with_the_map(str(refused.value)) and "'test'" in str(refused.value)


def test_a_supplied_file_in_names_riseup_does_not_read_is_refused_with_the_map(tmp_path, capsys):
    from riseup.run import split as split_runner
    from tests.models.data.test_reader import _store

    (tmp_path / "store").mkdir()
    root = _store(tmp_path / "store", n_participants=6, persons_per_shard=3, n_days=3)
    path = tmp_path / "theirs.parquet"
    OTHER_NAMES.assign(participant_id=[f"sub-{i:03d}" for i in range(1, 7)]).to_parquet(path, index=False)
    assert split_runner.main(["--data-root", str(root), "--name", "theirs", "--from-file", str(path)]) == 1
    err = capsys.readouterr().err
    assert "theirs.parquet uses names RISE UP does not read" in err and _refused_with_the_map(err)
    assert not (root / "splits").exists()
