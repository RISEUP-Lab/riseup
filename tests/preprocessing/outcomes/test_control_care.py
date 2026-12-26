"""``outcomes.control_care``: the table of the controls' care, its gate, writer and reader, on a split frozen here.

Two labellings. ``low_mood`` has three matched sets: Person A with Person B, Person C with Persons B and D, and Person
E, whose set has no control. ``infection`` has one: Person A with Person D. So Person B serves two starts of
``low_mood``, with a value of each characteristic for each.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from riseup.preprocessing.io import budget
from riseup.preprocessing.outcomes import control_care as cc
from riseup.preprocessing.outcomes import split_files

SPLIT = "invented_v1"
MEMBERS = [(1, "low_mood", "A", 0), (1, "low_mood", "B", 1), (2, "low_mood", "C", 0), (2, "low_mood", "B", 1),
           (2, "low_mood", "D", 2), (3, "low_mood", "E", 0), (4, "infection", "A", 0), (4, "infection", "D", 1)]
DECLARED = {
    "visit_days": cc.Characteristic(cc.NUMBER, "days with a visit in the year before", ("low_mood", "infection")),
    "treated": cc.Characteristic(cc.YES_NO, "a treatment on record in the year before", ("low_mood",))}
CARE = pd.DataFrame([(1, "B", "visit_days", 2.0), (2, "B", "visit_days", 9.0), (2, "D", "visit_days", 0.0),
                     (4, "D", "visit_days", 5.0), (1, "B", "treated", 0.0), (2, "B", "treated", 1.0),
                     (2, "D", "treated", 0.0)], columns=list(cc.CARE_COLUMNS))


def _sets(members=MEMBERS) -> pd.DataFrame:
    return pd.DataFrame([{"set_id": s, "task": "state", "labelling": lab, "case_state": "low",
                          "role": "case" if rank == 0 else "control", "participant_id": pid, "rank": rank,
                          "window_start": pd.Timestamp("2024-01-01") + pd.Timedelta(s, "D"),
                          "window_end": pd.Timestamp("2024-01-07") + pd.Timedelta(s, "D")}
                         for s, lab, pid, rank in members])


def _freeze(root, name=SPLIT, *, members=MEMBERS, people="ABCDEF"):
    frame = pd.DataFrame({"participant_id": list(people), "pretrain_set": "pretrain_held_out", "task_fold": 0})
    split_files.freeze_split(root, name, frame, provenance={}, matched_sets=_sets(members))
    return split_files.read_frozen_split(root, name)


@pytest.fixture
def frozen(tmp_path):
    return _freeze(tmp_path)


def test_the_table_is_written_and_read_back_with_what_it_declares(tmp_path, frozen):
    """The rows come back sorted, whatever their order; the file says which split it is of, what each characteristic
    is, and what the study recorded of how it was built. The freeze record does not change."""
    record = (tmp_path / "splits" / f"{SPLIT}.frozen.json").read_bytes()
    version = cc.write_control_care(tmp_path, frozen, CARE.sample(frac=1, random_state=1), characteristics=DECLARED,
                                    source={"release": "R1"})
    read = cc.read_control_care(tmp_path, frozen)
    assert read.version == version == cc.control_care_version(CARE) and read.source == {"release": "R1"}
    assert (read.split, read.assignment_hash) == (SPLIT, frozen.assignment_hash)
    assert read.matching_hash == frozen.record[split_files.MATCHING_RECORD_KEY]
    assert read.characteristics["treated"] == DECLARED["treated"]
    assert read.characteristics["visit_days"].labellings == ("infection", "low_mood")
    assert set(map(tuple, read.rows.itertuples(index=False))) == set(map(tuple, CARE.itertuples(index=False)))
    assert (tmp_path / "splits" / f"{SPLIT}.frozen.json").read_bytes() == record
    assert split_files.list_splits(tmp_path) == [SPLIT]                     # the table is no split


def test_a_reading_gets_one_labellings_controls_one_row_a_set_and_control(tmp_path, frozen):
    cc.write_control_care(tmp_path, frozen, CARE, characteristics=DECLARED)
    care = cc.read_control_care(tmp_path, frozen)
    table = care.of("low_mood", {"treated": "yes_no", "visit_days": "thirds"})
    assert list(table.columns) == ["set_id", "participant_id", "treated", "visit_days"]
    assert list(map(tuple, table.itertuples(index=False))) == [
        (1, "B", False, 2.0), (2, "B", True, 9.0), (2, "D", False, 0.0)]
    assert table["treated"].dtype == bool and table["visit_days"].dtype == "float64"
    assert list(map(tuple, care.of("infection", {"visit_days": "thirds"}).itertuples(index=False))) == [(4, "D", 5.0)]
    for labelling, rules, message in (("infection", {"treated": "yes_no"}, "holds no 'treated' for the controls of "
                                                                           r"'infection': it holds \['visit_days'\]"),
                                      ("low_mood", {"scans": "yes_no"}, "holds no 'scans'"),
                                      ("low_mood", {"treated": "thirds"}, "is of kind 'yes_no'"),
                                      ("low_mood", {"visit_days": "halves"}, "does not read it"),
                                      ("low_mood", {}, "no characteristic")):
        with pytest.raises(ValueError, match=message):
            care.of(labelling, rules)


@pytest.mark.parametrize("change, message", [
    (lambda f: f.iloc[1:], "'visit_days' covers the controls .* 1 of the 4 have no value, and 0 rows"),
    (lambda f: f.assign(participant_id=f["participant_id"].where(f.index != 3, "A")), "1 of the 4 .* and 1 rows are of"),
    (lambda f: pd.concat([f, f.iloc[:1]], ignore_index=True), "repeat a matched set and control"),
    (lambda f: f.assign(value=f["value"].where(f.index != 0)), "not known is not one without it"),
    (lambda f: f.assign(value=f["value"].where(f.index != 0, float("inf"))), "not finite"),
    (lambda f: f.assign(value=f["value"].where(f.index != 5, 2.0)), "neither 1 nor 0"),
    (lambda f: f.assign(value=f["value"].astype(str)), "every value is a number"),
    (lambda f: f.assign(name=f["name"].where(f.index != 0, "scans")), "does not declare"),
    (lambda f: f.assign(set_id=f["set_id"] + 0.5), "whole"),
    (lambda f: f.assign(participant_id=f["participant_id"].where(f.index != 0, "a b")), "not an identifier"),
    (lambda f: f.assign(age=1), "exactly"), (lambda f: f.drop(columns="value"), "exactly"),
])
def test_a_table_that_does_not_give_every_control_one_value_is_refused_and_not_written(tmp_path, frozen, change, message):
    with pytest.raises(ValueError, match=message):
        cc.write_control_care(tmp_path, frozen, change(CARE), characteristics=DECLARED)
    assert not (tmp_path / "splits" / split_files.care_file(SPLIT)).exists()


def test_what_a_table_declares_is_checked(tmp_path, frozen):
    for bad in (dict(kind="share"), dict(description=" "), dict(labellings=()), dict(labellings="low_mood"),
                dict(labellings=("low_mood", "low_mood"))):
        with pytest.raises(ValueError):
            cc.Characteristic(**{"kind": cc.NUMBER, "description": "days", "labellings": ("low_mood",), **bad})
    elsewhere = {**DECLARED, "treated": cc.Characteristic(cc.YES_NO, "a treatment", ("sleep",))}
    with pytest.raises(ValueError, match=r"hold none of 'sleep'; they are of \['infection', 'low_mood'\]"):
        cc.write_control_care(tmp_path, frozen, CARE, characteristics=elsewhere)
    with pytest.raises(ValueError, match="at least one characteristic"):
        cc.write_control_care(tmp_path, frozen, CARE.iloc[:0], characteristics={})
    with pytest.raises(ValueError, match="JSON"):
        cc.write_control_care(tmp_path, frozen, CARE, characteristics=DECLARED, source={"a": object()})


def test_the_same_table_is_written_once_and_another_needs_overwrite(tmp_path, frozen):
    path = tmp_path / "splits" / split_files.care_file(SPLIT)
    assert cc.write_control_care(tmp_path, frozen, CARE, characteristics=DECLARED, dry_run=True)
    assert not path.exists()
    first = cc.write_control_care(tmp_path, frozen, CARE, characteristics=DECLARED)
    written = path.stat().st_mtime_ns
    assert cc.write_control_care(tmp_path, frozen, CARE, characteristics=DECLARED, source={"release": "R1"}) == first
    assert path.stat().st_mtime_ns == written
    other = CARE.assign(value=CARE["value"].where(CARE.index != 0, 3.0))
    with pytest.raises(FileExistsError, match="overwrite=True"):
        cc.write_control_care(tmp_path, frozen, other, characteristics=DECLARED)
    assert cc.read_control_care(tmp_path, frozen).version == first
    second = cc.write_control_care(tmp_path, frozen, other, characteristics=DECLARED, overwrite=True)
    assert second != first and cc.read_control_care(tmp_path, frozen).version == second


def test_a_table_of_another_split_or_changed_since_is_refused(tmp_path, frozen):
    """Copied beside another split, or left beside a split whose matched sets were drawn again; edited after it was
    written; or written by nobody's writer."""
    with pytest.raises(FileNotFoundError, match="no table of its controls' care"):
        cc.read_control_care(tmp_path, frozen)
    cc.write_control_care(tmp_path, frozen, CARE, characteristics=DECLARED)
    path = tmp_path / "splits" / split_files.care_file(SPLIT)
    with pytest.raises(budget.OverBudget):
        cc.read_control_care(tmp_path, frozen, byte_budget=10)

    for name, people, members, message in (
            ("invented_v2", "ABCDEF", MEMBERS, "its split is invented_v1, the split's invented_v2$"),
            ("invented_v3", "ABCDEFG", MEMBERS, "its assignment_hash is"),
            ("invented_v4", "ABCDEF", [*MEMBERS, (5, "infection", "F", 0)], "its matching_hash is")):
        other = _freeze(tmp_path, name, members=members, people=people)
        (tmp_path / "splits" / split_files.care_file(name)).write_bytes(path.read_bytes())
        with pytest.raises(ValueError, match=f"written for another split: .*{message}"):
            cc.read_control_care(tmp_path, other)

    import pyarrow.parquet as pq

    table = pq.read_table(path)
    edited = table.to_pandas()
    edited.loc[edited["value"] == 9.0, "value"] = 8.0
    import pyarrow as pa

    pq.write_table(pa.Table.from_pandas(edited, preserve_index=False).replace_schema_metadata(table.schema.metadata), path)
    with pytest.raises(ValueError, match="changed after it was written"):
        cc.read_control_care(tmp_path, frozen)
    edited.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="write_control_care"):
        cc.read_control_care(tmp_path, frozen)


def test_a_split_whose_matched_sets_are_not_frozen_has_no_table(tmp_path):
    frame = pd.DataFrame({"participant_id": list("AB"), "pretrain_set": "pretrain_held_out", "task_fold": 0})
    split_files.freeze_split(tmp_path, "plain_v1", frame, provenance={})
    plain = split_files.read_frozen_split(tmp_path, "plain_v1")
    with pytest.raises(FileNotFoundError, match="no matched sets"):
        cc.write_control_care(tmp_path, plain, CARE, characteristics=DECLARED)


def test_the_record_in_the_file_is_plain_json(tmp_path, frozen):
    import pyarrow.parquet as pq

    cc.write_control_care(tmp_path, frozen, CARE, characteristics=DECLARED)
    held = json.loads(pq.read_schema(tmp_path / "splits" / split_files.care_file(SPLIT)).metadata[cc.RECORD_METADATA_KEY])
    assert set(held) == {"split", "assignment_hash", "matching_hash", "version", "characteristics", "source"}
    assert held["characteristics"]["treated"] == {"kind": "yes_no", "labellings": ["low_mood"],
                                                  "description": "a treatment on record in the year before"}


@pytest.mark.parametrize("call", [
    pytest.param(lambda root, frozen: cc.write_control_care(root, frozen, CARE, characteristics=DECLARED), id="write"),
    pytest.param(lambda root, frozen: cc.write_control_care(root, frozen, CARE, characteristics=DECLARED,
                                                            dry_run=True), id="dry_run"),
    pytest.param(lambda root, frozen: cc.read_control_care(root, frozen), id="read"),
])
def test_a_cloud_location_without_its_filesystem_is_refused(tmp_path, monkeypatch, frozen, call):
    here = tmp_path / "here"
    here.mkdir()
    monkeypatch.chdir(here)
    with pytest.raises(ValueError, match="is a URI but no filesystem= was given"):
        call("gs://bucket/study", frozen)
    assert list(here.iterdir()) == []
