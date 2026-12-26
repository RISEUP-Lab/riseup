"""``outcomes.control_windows``: the table of the controls' windows, its gate, writer and reader, on a split frozen here.

The split is ``test_control_care``'s: the controls of ``low_mood`` are Persons B and D, that of ``infection`` Person D.
Three kinds of window: ``before_exam`` (``within_person``), the days before an exam, compared a second time without
``near_exam`` (``left_out``), and ``new_job`` (``false_alarms``), of both labellings' controls.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from riseup.preprocessing.io import budget
from riseup.preprocessing.outcomes import control_windows as cw
from riseup.preprocessing.outcomes import split_files
from tests.preprocessing.outcomes.test_control_care import MEMBERS, SPLIT, _freeze

DECLARED = {
    "before_exam": cw.ControlWindows(cw.WITHIN_PERSON, "the 10 days before an exam", ("low_mood",), "near_exam"),
    "near_exam": cw.ControlWindows(cw.LEFT_OUT, "from 10 days before any exam to its day", ("low_mood",)),
    "new_job": cw.ControlWindows(cw.FALSE_ALARMS, "30 days from a new job", ("low_mood", "infection"))}


def _rows(*rows) -> pd.DataFrame:
    out = pd.DataFrame(rows, columns=list(cw.WINDOW_COLUMNS))
    for c in ("window_start", "window_end"):
        out[c] = pd.to_datetime(out[c])
    return out


#: Person B sat exams on 11 and 25 March and one on 1 June; Person D changed job twice within a month.
WINDOWS = _rows(("B", "before_exam", "2024-03-01", "2024-03-10"), ("B", "before_exam", "2024-05-22", "2024-05-31"),
                ("B", "near_exam", "2024-03-01", "2024-03-11"), ("B", "near_exam", "2024-03-15", "2024-03-25"),
                ("B", "near_exam", "2024-05-22", "2024-06-01"), ("D", "new_job", "2024-01-01", "2024-01-30"),
                ("D", "new_job", "2024-01-20", "2024-02-18"))


@pytest.fixture
def frozen(tmp_path):
    return _freeze(tmp_path)


def _path(root, name=SPLIT):
    return root / "splits" / split_files.windows_file(name)


def test_the_table_is_written_and_read_back_with_what_it_declares(tmp_path, frozen):
    """The rows come back sorted, whatever their order; the file says which split it is of, how each kind is read, and
    what the study recorded of how it was built. The freeze record does not change, and the table is no split."""
    record = (tmp_path / "splits" / f"{SPLIT}.frozen.json").read_bytes()
    version = cw.write_control_windows(tmp_path, frozen, WINDOWS.sample(frac=1, random_state=1), windows=DECLARED,
                                       source={"release": "R1"})
    read = cw.read_control_windows(tmp_path, frozen)
    assert read.version == version == cw.control_windows_version(WINDOWS) and read.source == {"release": "R1"}
    assert (read.split, read.assignment_hash) == (SPLIT, frozen.assignment_hash)
    assert read.matching_hash == frozen.record[split_files.MATCHING_RECORD_KEY]
    assert read.windows["before_exam"] == DECLARED["before_exam"] and read.windows["near_exam"].left_out is None
    pd.testing.assert_frame_equal(read.rows.astype(object), WINDOWS.astype(object))       # WINDOWS is in stored order
    assert (tmp_path / "splits" / f"{SPLIT}.frozen.json").read_bytes() == record
    assert split_files.list_splits(tmp_path) == [SPLIT]


def test_a_reading_gets_the_windows_of_its_names_and_those_they_leave_out(tmp_path, frozen):
    cw.write_control_windows(tmp_path, frozen, WINDOWS, windows=DECLARED)
    table = cw.read_control_windows(tmp_path, frozen)
    assert table.of("low_mood", ["before_exam"])["name"].tolist() == ["before_exam"] * 2 + ["near_exam"] * 3
    assert table.of("low_mood", ["new_job"])["participant_id"].tolist() == ["D", "D"]
    assert len(table.of("infection", ["new_job"])) == 2 and len(table.of("low_mood", list(DECLARED)[::2])) == 7
    for labelling, names, message in (
            ("infection", ["before_exam"], r"holds no 'before_exam' windows .* 'infection': it holds \['new_job'\]"),
            ("low_mood", ["holiday"], r"holds no 'holiday' .*it holds \['before_exam', 'new_job'\]"),
            ("low_mood", ["near_exam"], r"of rule 'left_out': its windows are left out of what \['before_exam'\]"),
            ("low_mood", [], "no kind of window")):
        with pytest.raises(ValueError, match=message):
            table.of(labelling, names)


def test_a_reading_gets_no_window_of_another_labellings_control(tmp_path):
    """Person F is a control of ``infection`` alone: their new job is not among the windows ``low_mood`` reads."""
    frozen = _freeze(tmp_path, members=[*MEMBERS, (5, "infection", "C", 0), (5, "infection", "F", 1)])
    cw.write_control_windows(tmp_path, frozen, pd.concat([WINDOWS, _rows(("F", "new_job", "2024-04-01", "2024-04-30"))]),
                             windows=DECLARED)
    table = cw.read_control_windows(tmp_path, frozen)
    assert set(table.of("low_mood", ["new_job"])["participant_id"]) == {"D"}
    assert set(table.of("infection", ["new_job"])["participant_id"]) == {"D", "F"}


@pytest.mark.parametrize("change, message", [
    (lambda f: f.assign(name=f["name"].where(f.index != 0, "holiday")), r"rows of \['holiday'\], which the table does"),
    (lambda f: f.assign(participant_id=f["participant_id"].where(f.index != 0, "A")),
     "1 of the 2 'before_exam' windows are of nobody among the controls"),                    # a case, and no control
    (lambda f: f.assign(participant_id=f["participant_id"].where(f.index != 0, "F")), "of nobody among the controls"),
    (lambda f: f.assign(window_end=f["window_end"].where(f.index != 0, pd.Timestamp("2024-02-29"))),
     "1 windows end before they start"),
    (lambda f: pd.concat([f, f.iloc[-1:]], ignore_index=True), "1 rows appear twice"),
    (lambda f: f.assign(window_start=f["window_start"].where(f.index != 1, pd.Timestamp("2024-03-10"))),
     "1 'before_exam' windows overlap another of the same person"),                           # one shared day
    (lambda f: f.assign(window_end=f["window_end"].where(f.index != 0)), "missing values in .'window_end'."),
    (lambda f: f.assign(window_end=f["window_end"] + pd.Timedelta(1, "h")), "window_end holds a time of day"),
    (lambda f: f.assign(window_start=f["window_start"].dt.tz_localize("UTC")), "without a time zone"),
    (lambda f: f.assign(window_start=f["window_start"].astype(str)), "the table's dates are datetimes"),
    (lambda f: f.assign(participant_id=f["participant_id"].where(f.index != 0, "a b")), "not an identifier"),
    (lambda f: f.assign(set_id=1), "exactly"), (lambda f: f.drop(columns="window_end"), "exactly"),
])
def test_rows_the_table_may_not_hold_are_refused_and_not_written(tmp_path, frozen, change, message):
    with pytest.raises(ValueError, match=message):
        cw.write_control_windows(tmp_path, frozen, change(WINDOWS), windows=DECLARED)
    assert not _path(tmp_path).exists()


def test_windows_that_touch_and_windows_of_another_rule_that_overlap_are_accepted(tmp_path, frozen):
    """The day after one window's last day may open the next; only days a ``within_person`` name would read twice are
    refused, so Person D's two new jobs a month apart stay (``WINDOWS`` holds them)."""
    touching = pd.concat([WINDOWS, _rows(("B", "before_exam", "2024-03-11", "2024-03-20"))], ignore_index=True)
    cw.write_control_windows(tmp_path, frozen, touching, windows=DECLARED)
    assert len(cw.read_control_windows(tmp_path, frozen).rows) == 8


def test_a_declared_name_may_have_no_row_and_so_may_the_table(tmp_path, frozen):
    for rows in (WINDOWS.loc[WINDOWS["name"] == "new_job"], WINDOWS.iloc[:0], pd.DataFrame(columns=cw.WINDOW_COLUMNS)):
        cw.write_control_windows(tmp_path, frozen, rows, windows=DECLARED, overwrite=True)
        table = cw.read_control_windows(tmp_path, frozen)
        assert len(table.rows) == len(rows) and set(table.windows) == set(DECLARED)
        assert table.of("low_mood", ["before_exam"]).empty


def test_what_a_table_declares_is_checked(tmp_path, frozen):
    for bad in (dict(rule="before"), dict(description=" "), dict(labellings=()), dict(labellings="low_mood"),
                dict(labellings=("low_mood", "low_mood")), dict(left_out="a b"), dict(left_out=3),
                dict(rule=cw.FALSE_ALARMS, left_out="near_exam"), dict(rule=cw.LEFT_OUT, left_out="near_exam")):
        with pytest.raises(ValueError):
            cw.ControlWindows(**{"rule": cw.WITHIN_PERSON, "description": "days", "labellings": ("low_mood",), **bad})

    def refused(message, rows=WINDOWS, **changed):
        windows = {k: v for k, v in {**DECLARED, **changed}.items() if v is not None}
        with pytest.raises(ValueError, match=message):
            cw.write_control_windows(tmp_path, frozen, rows, windows=windows)

    refused("leaves out 'near_exam', which the table does not declare", near_exam=None)
    refused("leaves out 'near_exam', which the table declares of rule 'false_alarms'",
            near_exam=cw.ControlWindows(cw.FALSE_ALARMS, "days", ("low_mood",)))
    refused(r"does not cover the controls of \['infection'\]",
            before_exam=cw.ControlWindows(cw.WITHIN_PERSON, "days", ("low_mood", "infection"), "near_exam"))
    refused(r"hold none of 'sleep'; they are of \['infection', 'low_mood'\]",
            new_job=cw.ControlWindows(cw.FALSE_ALARMS, "days", ("sleep",)))
    refused("each named with", **{"a b": DECLARED["new_job"]})
    with pytest.raises(ValueError, match="at least one kind of window"):
        cw.write_control_windows(tmp_path, frozen, WINDOWS.iloc[:0], windows={})
    with pytest.raises(ValueError, match="JSON"):
        cw.write_control_windows(tmp_path, frozen, WINDOWS, windows=DECLARED, source={"a": object()})


def test_the_same_table_is_written_once_and_another_needs_overwrite(tmp_path, frozen):
    path = _path(tmp_path)
    assert cw.write_control_windows(tmp_path, frozen, WINDOWS, windows=DECLARED, dry_run=True)
    assert not path.exists()
    first = cw.write_control_windows(tmp_path, frozen, WINDOWS, windows=DECLARED)
    written = path.stat().st_mtime_ns
    assert cw.write_control_windows(tmp_path, frozen, WINDOWS, windows=DECLARED, source={"release": "R1"}) == first
    assert path.stat().st_mtime_ns == written
    with pytest.raises(FileExistsError, match="overwrite=True"):
        cw.write_control_windows(tmp_path, frozen, WINDOWS.iloc[1:], windows=DECLARED)
    reworded = {**DECLARED, "new_job": cw.ControlWindows(cw.FALSE_ALARMS, "a month from a new job", ("low_mood",))}
    with pytest.raises(FileExistsError, match="overwrite=True"):              # the same rows, declared otherwise
        cw.write_control_windows(tmp_path, frozen, WINDOWS, windows=reworded)
    assert cw.read_control_windows(tmp_path, frozen).version == first
    second = cw.write_control_windows(tmp_path, frozen, WINDOWS.iloc[1:], windows=DECLARED, overwrite=True)
    assert second != first and cw.read_control_windows(tmp_path, frozen).version == second


def test_the_version_follows_the_days_and_not_how_they_are_stored():
    coarse = WINDOWS.assign(window_start=WINDOWS["window_start"].astype("datetime64[s]"),
                            participant_id=WINDOWS["participant_id"].astype("string"))
    assert cw.control_windows_version(coarse.iloc[::-1]) == cw.control_windows_version(WINDOWS)
    moved = WINDOWS.assign(window_end=WINDOWS["window_end"].where(WINDOWS.index != 6, pd.Timestamp("2024-02-19")))
    assert cw.control_windows_version(moved) != cw.control_windows_version(WINDOWS)


def test_a_table_of_another_split_or_changed_since_is_refused(tmp_path, frozen):
    """Copied beside another split, or left beside a split whose matched sets were drawn again; edited after it was
    written; or written by nobody's writer."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    with pytest.raises(FileNotFoundError, match="no table of its controls' windows"):
        cw.read_control_windows(tmp_path, frozen)
    cw.write_control_windows(tmp_path, frozen, WINDOWS, windows=DECLARED)
    path = _path(tmp_path)
    with pytest.raises(budget.OverBudget):
        cw.read_control_windows(tmp_path, frozen, byte_budget=10)
    for name, people, members, message in (
            ("invented_v2", "ABCDEF", MEMBERS, "its split is invented_v1, the split's invented_v2$"),
            ("invented_v3", "ABCDEFG", MEMBERS, "its assignment_hash is"),
            ("invented_v4", "ABCDEF", [*MEMBERS, (5, "infection", "F", 0)], "its matching_hash is")):
        other = _freeze(tmp_path, name, members=members, people=people)
        _path(tmp_path, name).write_bytes(path.read_bytes())
        with pytest.raises(ValueError, match=f"written for another split: .*{message}"):
            cw.read_control_windows(tmp_path, other)

    table = pq.read_table(path)
    edited = table.to_pandas()
    edited.loc[0, "window_start"] += pd.Timedelta(1, "D")
    pq.write_table(pa.Table.from_pandas(edited, preserve_index=False).replace_schema_metadata(table.schema.metadata), path)
    with pytest.raises(ValueError, match="changed after it was written"):
        cw.read_control_windows(tmp_path, frozen)
    edited.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="write_control_windows"):
        cw.read_control_windows(tmp_path, frozen)


def test_a_split_whose_matched_sets_are_not_frozen_has_no_table(tmp_path):
    frame = pd.DataFrame({"participant_id": list("AB"), "pretrain_set": "pretrain_held_out", "task_fold": 0})
    split_files.freeze_split(tmp_path, "plain_v1", frame, provenance={})
    plain = split_files.read_frozen_split(tmp_path, "plain_v1")
    with pytest.raises(FileNotFoundError, match="no matched sets"):
        cw.write_control_windows(tmp_path, plain, WINDOWS, windows=DECLARED)


def test_the_record_in_the_file_is_plain_json(tmp_path, frozen):
    import pyarrow.parquet as pq

    cw.write_control_windows(tmp_path, frozen, WINDOWS, windows=DECLARED)
    held = json.loads(pq.read_schema(_path(tmp_path)).metadata[cw.RECORD_METADATA_KEY])
    assert set(held) == {"split", "assignment_hash", "matching_hash", "version", "windows", "source"}
    assert held["windows"]["before_exam"] == {"rule": "within_person", "labellings": ["low_mood"],
                                              "description": "the 10 days before an exam", "left_out": "near_exam"}


@pytest.mark.parametrize("call", [
    pytest.param(lambda root, frozen: cw.write_control_windows(root, frozen, WINDOWS, windows=DECLARED), id="write"),
    pytest.param(lambda root, frozen: cw.write_control_windows(root, frozen, WINDOWS, windows=DECLARED, dry_run=True),
                 id="dry_run"),
    pytest.param(lambda root, frozen: cw.read_control_windows(root, frozen), id="read"),
])
def test_a_cloud_location_without_its_filesystem_is_refused(tmp_path, monkeypatch, frozen, call):
    here = tmp_path / "here"
    here.mkdir()
    monkeypatch.chdir(here)
    with pytest.raises(ValueError, match="is a URI but no filesystem= was given"):
        call("gs://bucket/study", frozen)
    assert list(here.iterdir()) == []
