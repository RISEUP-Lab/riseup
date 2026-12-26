"""The demo's one writer (``riseup.demo.write``): an empty folder only, the canonical writer's gates, the order."""

from __future__ import annotations

import dataclasses
import json
import os
import socket

import pandas as pd
import pytest

from riseup.demo import longitudinal, write
from riseup.demo.root import DemoRoot
from riseup.preprocessing import schema
from riseup.preprocessing.io import canonical, run_marker
from riseup.preprocessing.tables import participants as participants_table
from tests._requires import symlink_or_skip


@pytest.fixture(scope="module")
def demo():
    return longitudinal.build(0, n_participants=8, n_days=56, progress=False)


@pytest.fixture(scope="module")
def written(demo, tmp_path_factory):
    root = tmp_path_factory.mktemp("written") / "riseup-demo-longitudinal"
    write.write_root(root, demo, command="python -m riseup.run.demo --kind longitudinal")
    return root


# --- an empty folder only ---------------------------------------------------------------------------------------


def test_is_empty(tmp_path):
    assert write.is_empty(tmp_path / "absent")
    assert write.is_empty(tmp_path)
    (tmp_path / ".DS_Store").write_bytes(b"")
    (tmp_path / "Thumbs.db").write_bytes(b"")
    assert write.is_empty(tmp_path)
    (tmp_path / "notes.txt").write_text("mine", encoding="utf-8", newline="\n")
    assert not write.is_empty(tmp_path)
    assert not write.is_empty(tmp_path / "notes.txt")  # a file is not an empty folder


def test_a_link_to_nothing_is_not_an_empty_folder(tmp_path):
    """No folder can be made where a link points at nothing."""
    symlink_or_skip(tmp_path / "link", tmp_path / "nowhere")
    assert not write.is_empty(tmp_path / "link")


def test_a_folder_holding_one_file_is_refused(demo, tmp_path):
    (tmp_path / "keep.csv").write_text("x\n1\n", encoding="utf-8", newline="\n")
    with pytest.raises(write.FolderNotEmpty):
        write.write_root(tmp_path, demo, command="test")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["keep.csv"]


def test_an_ignored_entry_alone_is_written_beside(demo, tmp_path):
    (tmp_path / ".DS_Store").write_bytes(b"\x00")
    write.write_root(tmp_path, demo, command="test")
    assert (tmp_path / "dataset_description.json").is_file()


# --- what is written ------------------------------------------------------------------------------------------


def test_the_root_holds_its_files(written):
    names = sorted(p.relative_to(written).as_posix() for p in written.rglob("*") if p.is_file())
    assert names == [
        "dataset_description.json", "participants.json", "participants.tsv", "wearables/_BUILD.json",
        "wearables/coverage/coverage_3600s.parquet", "wearables/daily.parquet",
        "wearables/epochs/epoch_3600s.parquet", "wearables/intervals.parquet",
    ]
    assert not (written / run_marker.MARKER).exists()


def test_the_canonical_tables_read_back_through_their_gates(demo, written):
    tables = canonical.read_canonical_tables(written, epoch_length_s=3600, progress=False)
    for name in ("epochs", "intervals", "daily"):
        pd.testing.assert_frame_equal(tables[name].reset_index(drop=True), demo.canonical[name].reset_index(drop=True))
    for table in ("epochs", "coverage"):
        assert canonical.canonical_table_state(written, table, epoch_length_s=3600) == canonical.STATE_COMPLETE
    schema.assert_canonical_coverage(tables["coverage"])


def test_the_build_is_recorded(demo, written):
    record = canonical.read_build_record(written)
    assert record["complete"] is True and record["runner"] == write.RUNNER == "demo"
    assert record["settings"] == json.loads(json.dumps(demo.settings))
    assert record["command"] == "python -m riseup.run.demo --kind longitudinal"


def test_the_supplied_files_read_back(demo, written):
    frame = participants_table.read_participants(written)
    assert participants_table.check_participants(frame) == []
    assert participants_table.check_dictionary(frame, participants_table.read_dictionary(written)) == []
    pd.testing.assert_frame_equal(frame, demo.participants, check_dtype=False)
    text = (written / "participants.tsv").read_bytes()
    assert b"\r" not in text and text.endswith(b"\n")
    assert text.splitlines()[0].decode("utf-8").split("\t") == list(demo.participants.columns)
    assert b"2025-0" in text.splitlines()[1]  # a date, written as YYYY-MM-DD
    description = (written / "dataset_description.json").read_text(encoding="utf-8")
    assert json.loads(description) == demo.description
    assert description.endswith("}\n") and "\r" not in description
    assert json.loads((written / "participants.json").read_text(encoding="utf-8")) == demo.dictionary


def test_a_finished_root_holds_no_unfinished_file(written):
    assert not write.is_unfinished(written)


def test_a_supplied_file_is_never_overwritten(demo, tmp_path, monkeypatch):
    """The supplied files are created exclusively: one that appears after the folder was found empty is kept."""
    root = tmp_path / "root"
    root.mkdir()
    owners = "participant_id\nmine\n"
    (root / write.PARTICIPANTS_FILENAME).write_text(owners, encoding="utf-8", newline="\n")
    monkeypatch.setattr(write, "is_empty", lambda path: True)
    with pytest.raises(FileExistsError):
        write.write_root(root, demo, command="test")
    assert (root / write.PARTICIPANTS_FILENAME).read_text(encoding="utf-8") == owners
    assert not (root / "dataset_description.json").exists()


def test_a_live_run_is_refused_before_the_folder_is_judged(demo, tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (root / run_marker.MARKER).write_text(json.dumps({"host": socket.gethostname(), "pid": os.getpid()}),
                                          encoding="utf-8", newline="\n")
    with pytest.raises(run_marker.RunInProgress):
        write.write_root(root, demo, command="test")


def test_the_summary_gains_what_was_written(demo, written):
    assert demo.summary["files"] == 8
    assert demo.summary["bytes"] == sum(p.stat().st_size for p in written.rglob("*") if p.is_file())


# --- the order, and the gates ---------------------------------------------------------------------------------


def test_the_description_is_written_last(demo, tmp_path, monkeypatch):
    """A writer stopped after the participants files leaves no description: the folder reads as unfinished."""
    def stop(root):
        raise KeyboardInterrupt

    monkeypatch.setattr(write, "_check_participants", stop)
    with pytest.raises(KeyboardInterrupt):
        write.write_root(tmp_path / "root", demo, command="test")
    root = tmp_path / "root"
    assert (root / "participants.tsv").is_file() and (root / "participants.json").is_file()
    assert canonical.read_build_record(root)["complete"] is True
    assert not (root / "dataset_description.json").exists()
    assert not (root / run_marker.MARKER).exists()  # the marker is released on the way out
    assert write.is_unfinished(root)  # and the unfinished file says the run stopped


def test_a_table_failing_its_gate_writes_no_table_and_no_description(demo, tmp_path):
    epochs = demo.canonical["epochs"]
    broken = dataclasses.replace(demo, canonical={**demo.canonical,
                                                  "epochs": pd.concat([epochs, epochs.iloc[:1]], ignore_index=True)})
    with pytest.raises(schema.SchemaError):
        write.write_root(tmp_path / "root", broken, command="test")
    root = tmp_path / "root"
    assert not (root / "wearables" / "epochs").exists() and not (root / "dataset_description.json").exists()


def test_a_participants_file_failing_its_checks_leaves_no_description(demo, tmp_path):
    bad = dataclasses.replace(demo, dictionary={**demo.dictionary, "visit": {**demo.dictionary["visit"], "Maximum": 1}})
    with pytest.raises(schema.SchemaError, match="participants"):
        write.write_root(tmp_path / "root", bad, command="test")
    assert not (tmp_path / "root" / "dataset_description.json").exists()


def test_recordings_land_under_sourcedata(demo, tmp_path):
    files = [("sourcedata/sub-demo-001/ses-01/wearable/acc.csv", b"1738612800.000000\n32.000000\n1,2,3\n"),
             ("sourcedata/sub-demo-001/ses-01/wearable/temp.csv", b"1738612800.000000\n4.000000\n33.21\n")]
    recordings = dataclasses.replace(demo, canonical=None, sourcedata=lambda: iter(files), summary={})
    write.write_root(tmp_path / "root", recordings, command="test")
    for path, data in files:
        assert (tmp_path / "root" / path).read_bytes() == data
    assert not (tmp_path / "root" / "wearables").exists()
    assert recordings.summary["files"] == 5


@pytest.mark.parametrize("path", ["wearables/x.csv", "/sourcedata/x.csv", "sourcedata/../x.csv"])
def test_a_recording_outside_sourcedata_is_refused(demo, tmp_path, path):
    recordings = dataclasses.replace(demo, canonical=None, sourcedata=lambda: iter([(path, b"x")]), summary={})
    with pytest.raises(ValueError, match="sourcedata"):
        write.write_root(tmp_path / "root", recordings, command="test")


def test_a_demo_root_holds_tables_or_recordings_not_both(demo):
    with pytest.raises(ValueError, match="exactly one"):
        DemoRoot(kind="longitudinal", seed=0, description={}, participants=pd.DataFrame(), dictionary={}, settings={})
    with pytest.raises(ValueError, match="exactly one"):
        dataclasses.replace(demo, sourcedata=lambda: iter(()))


def test_a_coarser_epochs_table_belongs_beside_canonical_tables(demo):
    hourly = demo.canonical["epochs"]
    with pytest.raises(ValueError, match="coarser epochs table"):
        dataclasses.replace(demo, canonical=None, sourcedata=lambda: iter(()), epochs_aggregated=hourly)

