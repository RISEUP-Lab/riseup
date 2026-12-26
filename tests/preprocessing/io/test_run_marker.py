"""``io/run_marker``: one run writes a dataset at a time."""

from __future__ import annotations

import json
import os
import pathlib
import re
import shlex
import signal
import socket
import subprocess
import sys

import pytest

from riseup.preprocessing.io import batch_run, canonical, paths, run_marker

from .test_batch_run import PIDS, _Process, _run
from .test_canonical import _store


def _write(root, **fields):
    marker = {"host": socket.gethostname(), "pid": os.getpid(), "command": "python -m x",
              "started_utc": "2026-09-18T10:00:00Z", **fields}
    (root / run_marker.MARKER).write_text(json.dumps(marker), encoding="utf-8", newline="\n")
    return marker


def _dead_pid() -> int:
    """A pid that was alive a moment ago and is not any more."""
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


def test_a_held_marker_exists_during_the_run_and_is_gone_after(tmp_path):
    with run_marker.hold(tmp_path, command="python -m riseup.run.axivity") as path:
        marker = json.loads(path.read_text(encoding="utf-8"))
        assert marker["pid"] == os.getpid() and marker["command"].endswith("axivity")
        assert run_marker.marker_state(marker) == run_marker.LIVE
    assert run_marker.read_marker(tmp_path) is None


def test_the_marker_is_removed_when_the_run_crashes(tmp_path):
    with pytest.raises(RuntimeError):
        with run_marker.hold(tmp_path, command="x"):
            raise RuntimeError("boom")
    assert run_marker.read_marker(tmp_path) is None


def test_a_live_marker_refuses_a_second_run(tmp_path):
    _write(tmp_path)
    with pytest.raises(run_marker.RunInProgress, match="Another run is writing this dataset"):
        with run_marker.hold(tmp_path, command="y"):
            pass
    assert run_marker.read_marker(tmp_path)["command"] == "python -m x"  # left alone


def test_a_stale_marker_is_replaced(tmp_path):
    _write(tmp_path, pid=_dead_pid())
    assert run_marker.marker_state(run_marker.read_marker(tmp_path)) == run_marker.STALE
    with run_marker.hold(tmp_path, command="new"):
        assert run_marker.read_marker(tmp_path)["command"] == "new"


def test_a_marker_from_another_machine_refuses_and_names_the_machine(tmp_path):
    _write(tmp_path, host="some-other-vm")
    assert run_marker.marker_state(run_marker.read_marker(tmp_path)) == run_marker.UNVERIFIABLE
    with pytest.raises(run_marker.RunInProgress, match="some-other-vm.*clear"):
        with run_marker.hold(tmp_path, command="y"):
            pass
    run_marker.clear_marker(tmp_path)
    assert run_marker.read_marker(tmp_path) is None


def test_a_damaged_marker_is_unverifiable_rather_than_ignored(tmp_path):
    (tmp_path / run_marker.MARKER).write_text("{not json", encoding="utf-8", newline="\n")
    assert run_marker.marker_state(run_marker.read_marker(tmp_path)) == run_marker.UNVERIFIABLE


def test_a_bucket_root_holds_the_marker_through_the_filesystem(tmp_path):
    from pyarrow import fs

    local = fs.SubTreeFileSystem(str(tmp_path), fs.LocalFileSystem())
    (tmp_path / "bucket").mkdir()
    with run_marker.hold("gs://bucket", command="x", filesystem=local):
        assert (tmp_path / "bucket" / run_marker.MARKER).is_file()
    assert not (tmp_path / "bucket" / run_marker.MARKER).exists()


def test_age_is_measured_from_the_start(tmp_path):
    import datetime as dt

    marker = {"started_utc": "2026-09-18T10:00:00Z"}
    assert run_marker.age(marker, now=dt.datetime(2026, 9, 18, 12, 30)) == dt.timedelta(hours=2, minutes=30)
    assert run_marker.age({}) is None


# --- the batch loop holds it ------------------------------------------------------


def test_the_batch_loop_refuses_before_touching_anything(tmp_path):
    root = _store(tmp_path)
    plan = canonical.plan_shards(PIDS, persons_per_shard=2)
    _run(root, _Process())  # a finished store
    before = sorted(p.relative_to(root) for p in root.rglob("*"))
    _write(root)
    with pytest.raises(run_marker.RunInProgress):
        batch_run.run_batches(root, plan, process=_Process(), epoch_length_s=60,
                              aggregate_to=None, overwrite=True)
    after = sorted(p.relative_to(root) for p in root.rglob("*"))
    # --overwrite would have deleted the shards; refused first, nothing moved.
    assert set(after) == set(before) | {pathlib.Path(run_marker.MARKER)}


def test_the_batch_loop_leaves_no_marker_behind(tmp_path):
    root = _store(tmp_path)
    _run(root, _Process())
    assert run_marker.read_marker(root) is None


# --- model runs register as readers, and a run that would write refuses ------------------------------------------

_EXPERIMENT = "python -m riseup.run.experiment --data-root d --experiment e.json"


def _reader(root, name="reader", **fields):
    """A registration as a model run leaves it, live on this machine unless ``fields`` say otherwise."""
    record = {"host": socket.gethostname(), "pid": os.getpid(), "command": _EXPERIMENT,
              "run_directory": str(root / "runs"), "started_utc": "2026-12-13T10:00:00Z", **fields}
    folder = root / run_marker.READING
    folder.mkdir(exist_ok=True)
    path = folder / f"{name}.json"
    path.write_text(json.dumps(record), encoding="utf-8", newline="\n")
    return path


def test_a_run_that_would_write_the_dataset_is_refused_while_a_model_run_reads_it(tmp_path):
    with run_marker.reading(tmp_path, command=_EXPERIMENT, run_directory=tmp_path / "runs") as registered:
        assert registered.parent == tmp_path / run_marker.READING and registered.is_file()
        with pytest.raises(run_marker.TablesBeingRead) as refused:
            with run_marker.hold(tmp_path, command="python -m riseup.run.coverage --apply"):
                pytest.fail("a run wrote the dataset under a model run reading it")
        assert isinstance(refused.value, run_marker.RunInProgress)  # every runner's exit 4
        assert str(refused.value) == (
            "A model run is reading the canonical tables, the label files, the splits, the feature sets and the "
            f"embedding runs, which this run would write, so it may not start now: process {os.getpid()} on this "
            "machine, started "
            f"{json.loads(registered.read_text(encoding='utf-8'))['started_utc']}, running `{_EXPERIMENT}`, which "
            f"writes to {tmp_path / 'runs'}. Wait for it to finish.")
        assert run_marker.read_marker(tmp_path) is None  # the refused run's marker is taken back
    assert not (tmp_path / run_marker.READING).exists()  # the registration is gone, and its folder with it
    with run_marker.hold(tmp_path, command="python -m riseup.run.coverage --apply"):
        pass


def test_a_model_run_is_refused_while_a_run_writes_the_dataset(tmp_path):
    with run_marker.hold(tmp_path, command="python -m riseup.run.aou --overwrite"):
        with pytest.raises(run_marker.RunInProgress, match="Another run is writing this dataset") as refused:
            with run_marker.reading(tmp_path, command=_EXPERIMENT):
                pytest.fail("a model run read the dataset while a run wrote it")
        assert not isinstance(refused.value, run_marker.TablesBeingRead)
        assert run_marker.read_readers(tmp_path) == []  # its registration is taken back
    assert not (tmp_path / run_marker.READING).exists()


def test_a_stale_marker_does_not_refuse_a_model_run_and_is_left_for_the_next_writer(tmp_path):
    _write(tmp_path, pid=_dead_pid())
    with run_marker.reading(tmp_path, command=_EXPERIMENT):
        pass
    assert run_marker.marker_state(run_marker.read_marker(tmp_path)) == run_marker.STALE


def test_model_runs_read_one_dataset_side_by_side(tmp_path):
    with run_marker.reading(tmp_path, command="first") as first, run_marker.reading(tmp_path, command="second") as second:
        assert first != second
        assert {record["command"] for _, record in run_marker.read_readers(tmp_path)} == {"first", "second"}
        with pytest.raises(run_marker.TablesBeingRead, match=r"^2 model runs are reading what this run would write") \
                as refused:
            with run_marker.hold(tmp_path, command="x"):
                pass
        assert "`first`" in str(refused.value) and "`second`" in str(refused.value)
        assert str(refused.value).endswith("\nWait for them to finish.")
    assert not (tmp_path / run_marker.READING).exists()


def test_a_registration_is_removed_when_the_model_run_crashes(tmp_path):
    with pytest.raises(RuntimeError):
        with run_marker.reading(tmp_path, command=_EXPERIMENT):
            raise RuntimeError("boom")
    assert run_marker.read_readers(tmp_path) == [] and not (tmp_path / run_marker.READING).exists()


def test_a_registration_a_dead_process_left_is_removed_by_the_next_writer(tmp_path):
    left = _reader(tmp_path, pid=_dead_pid())
    assert run_marker.marker_state(run_marker.read_readers(tmp_path)[0][1]) == run_marker.STALE
    with run_marker.hold(tmp_path, command="x"):
        assert not left.exists()
    assert not (tmp_path / run_marker.READING).exists()


def test_a_registration_from_another_machine_refuses_and_names_its_file(tmp_path):
    left = _reader(tmp_path, host="some-other-vm")
    with pytest.raises(run_marker.TablesBeingRead,
                       match=r"process \d+ on 'some-other-vm', which cannot be checked from here") as refused:
        with run_marker.hold(tmp_path, command="x"):
            pass
    assert str(refused.value).endswith(
        "Wait for it to finish, or, if you know it has stopped, clear its registration: python -c \"from "
        f"riseup.preprocessing.io import run_marker; run_marker.clear_reader({str(tmp_path)!r}, {left.name!r})\"")
    assert left.exists()  # never removed automatically


def test_a_registration_left_on_another_machine_is_cleared_by_the_command_the_refusal_gives(tmp_path):
    left = _reader(tmp_path, host="some-other-vm")
    with pytest.raises(run_marker.TablesBeingRead) as refused:
        with run_marker.hold(tmp_path, command="x"):
            pass
    command = str(refused.value).rsplit("clear its registration: ", 1)[1]
    assert command == run_marker.clear_reader_command(left)
    done = subprocess.run(shlex.split(command), capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert done.returncode == 0, done.stderr
    assert not left.exists() and not (tmp_path / run_marker.READING).exists()
    with run_marker.hold(tmp_path, command="x"):
        pass


def test_clearing_refuses_a_live_registration_and_a_missing_one(tmp_path):
    with run_marker.reading(tmp_path, command=_EXPERIMENT) as registered:
        with pytest.raises(ValueError, match="still running on this machine"):
            run_marker.clear_reader(tmp_path, registered.name)
        assert registered.exists()
    with pytest.raises(FileNotFoundError, match="no model run is registered"):
        run_marker.clear_reader(tmp_path, registered.name)
    left = _reader(tmp_path, host="some-other-vm", name="other")
    assert run_marker.clear_reader(tmp_path, "../../" + left.name) == left  # a name, never a path elsewhere
    assert not left.exists()


def test_a_damaged_registration_refuses_rather_than_being_ignored(tmp_path):
    (tmp_path / run_marker.READING).mkdir()
    damaged = tmp_path / run_marker.READING / "x.json"
    damaged.write_text("{not json", encoding="utf-8", newline="\n")
    with pytest.raises(run_marker.TablesBeingRead, match="a run whose registration cannot be read"):
        with run_marker.hold(tmp_path, command="x"):
            pass
    assert damaged.exists()


def test_a_model_run_in_another_process_refuses_a_writer_until_it_ends(tmp_path):
    script = ("import sys\nfrom riseup.preprocessing.io import run_marker\n"
              f"with run_marker.reading({str(tmp_path)!r}, command='python -m riseup.run.pretrain', "
              f"run_directory={str(tmp_path / 'runs' / 'r')!r}):\n"
              "    print('reading', flush=True)\n    sys.stdin.read()\n")
    proc = subprocess.Popen([sys.executable, "-c", script], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            text=True, encoding="utf-8")
    try:
        assert proc.stdout.readline().strip() == "reading"
        with pytest.raises(run_marker.TablesBeingRead, match=rf"process {proc.pid} on this machine.*riseup\.run\.pretrain"):
            with run_marker.hold(tmp_path, command="x"):
                pass
    finally:
        proc.communicate(input="", timeout=60)
    assert proc.returncode == 0
    with run_marker.hold(tmp_path, command="x"):
        pass


def test_a_bucket_root_registers_through_the_filesystem(tmp_path):
    from pyarrow import fs

    local = fs.SubTreeFileSystem(str(tmp_path), fs.LocalFileSystem())
    (tmp_path / "bucket").mkdir()
    with run_marker.reading("gs://bucket", command=_EXPERIMENT, filesystem=local):
        assert len(list((tmp_path / "bucket" / run_marker.READING).glob("*.json"))) == 1
        with pytest.raises(run_marker.TablesBeingRead):
            with run_marker.hold("gs://bucket", command="x", filesystem=local):
                pass
        assert not (tmp_path / "bucket" / run_marker.MARKER).exists()
    assert not list((tmp_path / "bucket").rglob("*.json"))


# --- a run is refused only where what it writes overlaps what a model run reads ---------------------------------

def test_what_overlaps_has_one_definition():
    parts = run_marker.parts
    reads = parts(tables=True, labels=["depression", None], splits=["aou_v1"], features=["classical_7d"])
    assert reads == {"tables": True, "labels": ["depression"], "splits": ["aou_v1"], "features": ["classical_7d"],
                     "embeddings": []}
    assert run_marker.overlap(parts(tables=True), reads) == ["the canonical tables"]
    assert run_marker.overlap(parts(features=["classical_7d"]), reads) == ["feature set 'classical_7d'"]
    assert run_marker.overlap(parts(features=["classical_1d"]), reads) == []
    assert run_marker.overlap(parts(labels=["depression"]), reads) == ["label file 'depression'"]
    assert run_marker.overlap(parts(labels=["anxiety"]), reads) == []
    assert run_marker.overlap(parts(splits=["aou_v2"]), reads) == []
    assert run_marker.overlap(parts(splits=["aou_v1"]), parts(tables=True, splits=None)) == ["split 'aou_v1'"]
    assert run_marker.overlap(parts(features=["a"]), parts(tables=True)) == []  # a model run reading no feature set
    # Saying nothing is the whole dataset, on either side; so is a damaged record.
    assert run_marker.overlap(None, reads) == ["the canonical tables", "label file 'depression'", "split 'aou_v1'",
                                               "feature set 'classical_7d'"]
    assert run_marker.overlap(parts(features=["a"]), None) == ["feature set 'a'"]
    assert run_marker.overlap(parts(labels=["x"]), {}) == ["label file 'x'"]
    assert run_marker.overlap(parts(), reads) == []
    # A disk that ignores case holds one file for both spellings: they overlap, named as the writer spells it.
    assert run_marker.overlap(parts(labels=["Depression"]), reads) == ["label file 'Depression'"]
    assert run_marker.overlap(parts(splits=["AOU_V1"]), reads) == ["split 'AOU_V1'"]
    assert run_marker.overlap(parts(embeddings=["embed-1"]), parts(tables=True, embeddings=["embed-1"])) == [
        "embedding run 'embed-1'"]


def test_a_writer_is_refused_only_by_a_model_run_reading_what_it_writes(tmp_path):
    reads = run_marker.parts(tables=True, labels=["depression"], features=["classical_7d"])
    with run_marker.reading(tmp_path, command=_EXPERIMENT, reads=reads):
        with run_marker.hold(tmp_path, command="windowing another set", writes=run_marker.parts(features=["other"])):
            pass
        with run_marker.hold(tmp_path, command="a new label file", writes=run_marker.parts(labels=["anxiety"])):
            pass
        with pytest.raises(run_marker.TablesBeingRead, match=r"^A model run is reading feature set 'classical_7d', "
                                                             r"which this run would write"):
            with run_marker.hold(tmp_path, command="windowing", writes=run_marker.parts(features=["classical_7d"])):
                pytest.fail("a feature set was written under a model run reading it")
        with pytest.raises(run_marker.TablesBeingRead, match=r"^A model run is reading the canonical tables, "):
            with run_marker.hold(tmp_path, command="coverage --apply", writes=run_marker.parts(tables=True)):
                pass


def test_a_model_run_is_refused_only_by_a_run_writing_what_it_reads(tmp_path):
    reads = run_marker.parts(tables=True, labels=["depression"], features=["classical_7d"])
    with run_marker.hold(tmp_path, command="windowing other", writes=run_marker.parts(features=["other"])):
        assert run_marker.read_marker(tmp_path)["writes"]["features"] == ["other"]
        with run_marker.reading(tmp_path, command=_EXPERIMENT, reads=reads):
            pass
    with run_marker.hold(tmp_path, command="labels depression", writes=run_marker.parts(labels=["depression"])):
        with pytest.raises(run_marker.RunInProgress, match=r"^Another run is writing this dataset \(label file "
                                                           r"'depression', which this run reads\): process"):
            with run_marker.reading(tmp_path, command=_EXPERIMENT, reads=reads):
                pytest.fail("a model run started reading a label file being written")
    with run_marker.hold(tmp_path, command="python -m riseup.run.aou"):  # a marker saying nothing: the dataset
        with pytest.raises(run_marker.RunInProgress, match=r"^Another run is writing this dataset: process"):
            with run_marker.reading(tmp_path, command=_EXPERIMENT, reads=run_marker.parts(tables=True)):
                pass


def test_a_writer_refused_by_a_model_run_already_reading_never_takes_the_marker(tmp_path, monkeypatch):
    """A refused writer holding the marker even briefly would refuse a model run starting at that moment."""
    created = []
    real = run_marker._create
    monkeypatch.setattr(run_marker, "_create", lambda path, *a: (created.append(path), real(path, *a))[1])
    with run_marker.reading(tmp_path, command=_EXPERIMENT):
        created.clear()
        with pytest.raises(run_marker.TablesBeingRead):
            with run_marker.hold(tmp_path, command="x"):
                pass
        assert created == []


def test_a_writer_sees_a_model_run_that_registered_while_it_took_the_marker(tmp_path, monkeypatch):
    real = run_marker._create

    def create(path, text, filesystem):
        real(path, text, filesystem)
        if pathlib.Path(path).name == run_marker.MARKER:  # a model run registering between the writer's two looks
            _reader(tmp_path)

    monkeypatch.setattr(run_marker, "_create", create)
    with pytest.raises(run_marker.TablesBeingRead):
        with run_marker.hold(tmp_path, command="x"):
            pytest.fail("a writer ran beside a model run that registered as it took the marker")
    assert run_marker.read_marker(tmp_path) is None


#: A folder's write permission is enforced on POSIX for a user other than root.
_READ_ONLY_ENFORCED = pytest.mark.skipif(os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
                                         reason="a folder's write permission is not enforced here")


@_READ_ONLY_ENFORCED
def test_a_model_run_on_a_folder_it_cannot_write_runs_unregistered_with_a_warning(tmp_path):
    """Its results go to a folder it can write: it runs, says in one warning that it is not registered, and leaves
    nothing in the dataset folder."""
    root, elsewhere = tmp_path / "read_only", tmp_path / "elsewhere"
    root.mkdir()
    elsewhere.mkdir()
    root.chmod(0o555)
    ran = False
    try:
        with pytest.warns(run_marker.NotRegistered) as warned:
            with run_marker.reading(root, command=_EXPERIMENT, run_directory=elsewhere / "runs" / "x") as registered:
                ran = True
                assert registered is None
                assert run_marker.read_readers(root) == []
    finally:
        root.chmod(0o755)
    assert ran
    (warning,) = [w for w in warned if w.category is run_marker.NotRegistered]
    assert str(warning.message).startswith(f"this run is not registered as reading the dataset: {root / run_marker.READING} "
                                           "cannot be written (Permission denied). It runs, but a run that rewrites")
    assert sorted(p.name for p in root.iterdir()) == []


@_READ_ONLY_ENFORCED
def test_a_model_run_that_could_not_write_its_results_either_is_refused_in_one_line(tmp_path):
    """Its run directory is inside the folder it cannot write: it would stop at its first write with a Python error,
    so it is refused before anything runs, naming the folder that keeps it out (``runs/`` does not exist yet)."""
    root = tmp_path / "read_only"
    root.mkdir()
    root.chmod(0o555)
    try:
        with pytest.raises(run_marker.CannotRegister,
                           match=r"^this run cannot register as reading the dataset: .* cannot be written \(Permission "
                                 rf"denied\), and nor can {re.escape(str(root))}, where it writes its results\. "):
            with run_marker.reading(root, command=_EXPERIMENT, run_directory=root / "runs"):
                pytest.fail("a model run read a dataset it could not write its results to")
    finally:
        root.chmod(0o755)
    assert not isinstance(run_marker.CannotRegister("x"), OSError)  # no runner's own file handling takes it


@_READ_ONLY_ENFORCED
def test_a_read_only_folder_whose_record_folder_cannot_be_made_is_refused_though_its_runs_folder_can_be_written(
        tmp_path):
    """Every folder the results go to is checked, not the run directory alone: on a folder shared read-only with a
    ``runs/`` this account may write, ``analysis/`` cannot be made, so an experiment would train every round and then
    fail writing its record. Refused in one line before anything is read, naming the folder ``analysis/`` cannot be
    made in."""
    root = tmp_path / "read_only"
    (root / "runs").mkdir(parents=True)
    root.chmod(0o555)
    try:
        with pytest.raises(run_marker.CannotRegister,
                           match=r"^this run cannot register as reading the dataset: .* cannot be written \(Permission "
                                 rf"denied\), and nor can {re.escape(str(root))}, where it writes its results\. "):
            with run_marker.reading(root, command=_EXPERIMENT, run_directory=root / "runs",
                                    also_writes_to=[root / "analysis"]):
                pytest.fail("a model run read a dataset it could not write its record to")
    finally:
        root.chmod(0o755)
    assert sorted(p.name for p in root.iterdir()) == ["runs"]


@_READ_ONLY_ENFORCED
def test_a_folder_the_results_go_to_that_another_account_made_is_refused_on_a_folder_this_one_can_write(
        tmp_path, monkeypatch):
    """The dataset folder can be written, but ``analysis/``, where its record goes, was made by another account
    (umask 022). Refused in one line rather than failing after the last round, and before it registers: nothing is
    written to the dataset folder, not even a registration removed again. A run whose every folder can be written
    runs."""
    root = tmp_path / "shared"
    (root / "analysis").mkdir(parents=True)
    (root / "analysis").chmod(0o555)
    register = run_marker._register
    monkeypatch.setattr(run_marker, "_register", lambda *args: pytest.fail("a run refused for its results registered"))
    try:
        with pytest.raises(run_marker.CannotRegister,
                           match=rf"^this run cannot write its results: {re.escape(str(root / 'analysis'))} cannot be "
                                 r"written by this account, so it would stop with an error when it came to write "
                                 r"there\. "):
            with run_marker.reading(root, command=_EXPERIMENT, run_directory=root / "runs",
                                    also_writes_to=[root / "analysis"]):
                pytest.fail("a model run started that could not write its record")
        assert sorted(p.name for p in root.iterdir()) == ["analysis"]
    finally:
        (root / "analysis").chmod(0o755)
    monkeypatch.setattr(run_marker, "_register", register)
    with run_marker.reading(root, command=_EXPERIMENT, run_directory=root / "runs",
                            also_writes_to=[root / "analysis"]) as registered:
        assert registered.is_file()


@_READ_ONLY_ENFORCED
def test_a_refusal_names_the_folder_that_keeps_the_run_out_not_one_it_would_make(tmp_path):
    """A run's own folder (``runs/apply-<id>``) does not exist before it runs: the refusal names ``runs/``, the
    nearest folder that exists, which another account made and this one cannot write: the folder whose rights are to
    change. Two folders kept out by the same one name it once."""
    root = tmp_path / "shared"
    (root / "runs").mkdir(parents=True)
    (root / "runs").chmod(0o555)
    run_directory = root / "runs" / "apply-0a1b2c3d"
    try:
        with pytest.raises(run_marker.CannotRegister) as refused:
            with run_marker.reading(root, command=_EXPERIMENT, run_directory=run_directory,
                                    also_writes_to=[run_directory / "scores"]):
                pytest.fail("a model run started that could not write its run directory")
    finally:
        (root / "runs").chmod(0o755)
    assert str(refused.value).startswith(
        f"this run cannot write its results: {root / 'runs'} cannot be written by this account, so it would stop ")
    assert "apply-0a1b2c3d" not in str(refused.value)


@_READ_ONLY_ENFORCED
def test_a_run_registered_on_a_folder_it_cannot_write_is_refused_where_its_results_cannot_go_and_unregistered(
        tmp_path):
    """A folder this account cannot write, but whose ``_READING/`` it can (made before the folder was shared
    read-only): the run registers, so it is not read unregistered; its run directory cannot be made, so it is refused
    all the same, its registration removed."""
    root = tmp_path / "read_only"
    (root / run_marker.READING).mkdir(parents=True)
    root.chmod(0o555)
    try:
        with pytest.raises(run_marker.CannotRegister,
                           match=rf"^this run cannot write its results: {re.escape(str(root))} cannot be written by "
                                 r"this account, "):
            with run_marker.reading(root, command=_EXPERIMENT, run_directory=root / "runs"):
                pytest.fail("a model run started that could not write its run directory")
        assert list((root / run_marker.READING).iterdir()) == []
    finally:
        root.chmod(0o755)


@_READ_ONLY_ENFORCED
def test_a_read_only_folder_whose_results_folders_can_be_written_is_read_unregistered_with_one_warning(tmp_path):
    """Shared read-only, with a ``runs/`` and an ``analysis/`` this account may write: every folder its results go to
    can be written, so it runs, unregistered, with one warning, and writes nothing else to the dataset folder."""
    root = tmp_path / "read_only"
    (root / "runs").mkdir(parents=True)
    (root / "analysis").mkdir()
    root.chmod(0o555)
    ran = False
    try:
        with pytest.warns(run_marker.NotRegistered) as warned:
            with run_marker.reading(root, command=_EXPERIMENT, run_directory=root / "runs",
                                    also_writes_to=[root / "analysis"]) as registered:
                ran = True
                assert registered is None
    finally:
        root.chmod(0o755)
    assert ran
    assert len([w for w in warned if w.category is run_marker.NotRegistered]) == 1
    assert sorted(p.name for p in root.iterdir()) == ["analysis", "runs"]


@pytest.mark.skipif(os.access not in os.supports_effective_ids, reason="this system's os.access takes no "
                                                                       "effective_ids")
def test_whether_a_folder_can_be_written_is_asked_with_the_ids_a_write_meets(tmp_path, monkeypatch):
    """A set-user-id process writes with its effective user's rights, which ``os.access`` does not read unless asked
    (``effective_ids``): the check asks with them, where the system takes it."""
    asked = []
    access = os.access

    def recording(path, mode, **kwargs):
        asked.append(kwargs)
        return access(path, mode, **kwargs)

    monkeypatch.setattr(os, "access", recording)
    assert run_marker._can_write(tmp_path / "runs" / "apply-0a1b2c3d", None)
    assert asked == [{"effective_ids": True}]


@_READ_ONLY_ENFORCED
def test_a_model_run_unregistered_on_a_folder_it_cannot_write_still_refuses_while_a_run_writes_what_it_reads(tmp_path):
    """Seeing the marker needs no write: a run rewriting the tables refuses the model run, as on any folder."""
    root, elsewhere = tmp_path / "read_only", tmp_path / "elsewhere"
    root.mkdir()
    elsewhere.mkdir()
    _write(root)  # a live marker: this process, writing the whole dataset
    root.chmod(0o555)
    try:
        with pytest.warns(run_marker.NotRegistered), pytest.raises(run_marker.RunInProgress):
            with run_marker.reading(root, command=_EXPERIMENT, run_directory=elsewhere):
                pytest.fail("a model run read the tables while a run was rewriting them")
    finally:
        root.chmod(0o755)


@_READ_ONLY_ENFORCED
def test_a_registration_folder_another_account_made_is_refused_on_a_folder_this_one_can_write(tmp_path):
    """The dataset folder can be written, so this account could rebuild it, and so could another: a run read
    unregistered there could have the tables rewritten under it. Refused as before, in one line, nothing read."""
    root, elsewhere = tmp_path / "shared", tmp_path / "elsewhere"
    (root / run_marker.READING).mkdir(parents=True)
    elsewhere.mkdir()
    (root / run_marker.READING).chmod(0o555)  # made by another account, umask 022
    try:
        with pytest.raises(run_marker.CannotRegister,
                           match=r"^this run cannot register as reading the dataset: .*_READING cannot be written "
                                 r"\(Permission denied\), yet the dataset folder can be, or this computer cannot tell"):
            with run_marker.reading(root, command=_EXPERIMENT, run_directory=elsewhere):
                pytest.fail("a model run read, unregistered, a folder a command could rebuild")
    finally:
        (root / run_marker.READING).chmod(0o755)


def test_a_registration_that_fails_for_want_of_space_is_refused(tmp_path, monkeypatch):
    """A full disk is no read-only folder: refused, not read unregistered."""
    import errno

    def full(path, text, filesystem):
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), str(path))

    monkeypatch.setattr(run_marker, "_create", full)
    with pytest.raises(run_marker.CannotRegister, match=r"No space left on device\), yet the dataset folder can be"):
        with run_marker.reading(tmp_path, command=_EXPERIMENT, run_directory=tmp_path / "runs"):
            pytest.fail("a model run read, unregistered, a folder it could have registered on")


def test_a_link_made_although_the_call_reported_an_error_is_the_runs_own_marker(tmp_path, monkeypatch):
    """A network drive may link and lose the reply: the marker is this run's, whole, and not created twice."""
    import errno

    real_link = os.link

    def lost_reply(source, target, *args, **kwargs):
        real_link(source, target, *args, **kwargs)
        raise OSError(errno.EIO, os.strerror(errno.EIO))

    monkeypatch.setattr(run_marker.os, "link", lost_reply)
    with run_marker.hold(tmp_path, command="python -m riseup.run.axivity") as path:
        assert json.loads(path.read_text(encoding="utf-8"))["pid"] == os.getpid()
        assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".")] == []
    assert run_marker.read_marker(tmp_path) is None


def test_a_registration_whose_folder_vanishes_at_every_try_is_refused(tmp_path, monkeypatch):
    def vanished(path, text, filesystem):
        raise FileNotFoundError(path)

    monkeypatch.setattr(run_marker, "_create", vanished)
    with pytest.raises(run_marker.CannotRegister, match="^this run could not register as reading the dataset in "):
        with run_marker.reading(tmp_path, command=_EXPERIMENT, run_directory=tmp_path / "runs"):
            pytest.fail("a model run read a dataset it never registered on")


def test_the_marker_is_whole_from_the_instant_it_exists(tmp_path, monkeypatch):
    """Written beside its place and linked in: at no moment is there an empty or torn marker, which a run killed
    between creating and writing it would leave, and which would read as unverifiable until cleared by hand."""
    seen = []
    real_link = os.link

    def watched(source, target, *args, **kwargs):
        assert not pathlib.Path(target).exists()
        seen.append(pathlib.Path(source).read_text(encoding="utf-8"))
        real_link(source, target, *args, **kwargs)
        assert pathlib.Path(target).read_text(encoding="utf-8") == seen[-1]

    monkeypatch.setattr(run_marker.os, "link", watched)
    with run_marker.hold(tmp_path, command="python -m riseup.run.axivity") as path:
        assert json.loads(path.read_text(encoding="utf-8"))["command"] == "python -m riseup.run.axivity"
        assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".")] == []  # no temporary file left
    assert len(seen) == 1 and json.loads(seen[0])["pid"] == os.getpid()


def test_a_run_killed_before_the_marker_is_linked_leaves_no_marker(tmp_path, monkeypatch):
    def killed(source, target, *args, **kwargs):
        raise KeyboardInterrupt  # the run stopped between writing the text and linking it into place

    monkeypatch.setattr(run_marker.os, "link", killed)
    with pytest.raises(KeyboardInterrupt):
        with run_marker.hold(tmp_path, command="x"):
            pytest.fail("the run went on without its marker")
    assert run_marker.read_marker(tmp_path) is None
    assert list(tmp_path.iterdir()) == []


def test_a_marker_that_exists_refuses_a_second_creation_by_link(tmp_path):
    """The link is refused where the marker exists: creating it is still the lock."""
    path = tmp_path / run_marker.MARKER
    run_marker._create(path, '{"first": true}', None)
    with pytest.raises(FileExistsError):
        run_marker._create(path, '{"second": true}', None)
    assert json.loads(path.read_text(encoding="utf-8")) == {"first": True}
    assert [p.name for p in tmp_path.iterdir()] == [run_marker.MARKER]  # the second's temporary file removed


def test_without_hard_links_the_marker_is_created_exclusively_and_written(tmp_path, monkeypatch):
    """A file system that makes no hard links (a FAT-formatted drive, some network shares): the marker is created
    with O_EXCL and written, still refusing a second run."""
    import errno

    def unsupported(source, target, *args, **kwargs):
        raise OSError(errno.ENOTSUP, "Operation not supported")

    monkeypatch.setattr(run_marker.os, "link", unsupported)
    with run_marker.hold(tmp_path, command="python -m riseup.run.axivity") as path:
        assert json.loads(path.read_text(encoding="utf-8"))["command"] == "python -m riseup.run.axivity"
        assert [p.name for p in tmp_path.iterdir()] == [run_marker.MARKER]  # no temporary file left
        with pytest.raises(FileExistsError):
            run_marker._create(path, "{}", None)
    assert run_marker.read_marker(tmp_path) is None


def _temporaries(root) -> list[str]:
    """The hidden files in ``root``'s ``_READING/``."""
    folder = root / run_marker.READING
    return sorted(p.name for p in folder.iterdir() if p.name.startswith(".")) if folder.is_dir() else []


#: A model run killed outright between writing its registration's text and linking it into place: SIGKILL where
#: there is one, else an exit that runs no ``finally`` either, as SIGKILL does not.
_KILLED_BEFORE_THE_LINK = (
    "import os, signal, sys\nfrom riseup.preprocessing.io import run_marker\n"
    "def killed(source, target, *args, **kwargs):\n"
    "    if hasattr(signal, 'SIGKILL'):\n        os.kill(os.getpid(), signal.SIGKILL)\n    os._exit(9)\n"
    "run_marker.os.link = killed\n"
    "with run_marker.reading(sys.argv[1], command='python -m riseup.run.experiment'):\n    pass\n")


def test_a_temporary_file_a_run_killed_while_registering_left_does_not_keep_the_folder(tmp_path):
    """Killed between writing its registration and linking it, a run leaves a hidden temporary file in ``_READING/``.
    Its process is dead, so the next clean-up removes it, and the folder empties and goes."""
    killed = subprocess.run([sys.executable, "-c", _KILLED_BEFORE_THE_LINK, str(tmp_path)], capture_output=True,
                            text=True, encoding="utf-8", timeout=120)
    assert killed.returncode != 0, killed.stdout + killed.stderr
    (left,) = _temporaries(tmp_path)
    assert run_marker.read_readers(tmp_path) == []  # a temporary file is no registration
    with run_marker.reading(tmp_path, command=_EXPERIMENT) as registered:
        assert registered.is_file()
    assert not (tmp_path / run_marker.READING).exists(), f"{left} kept the folder"


def test_a_temporary_file_a_run_killed_while_registering_left_is_tidied_with_a_stale_registration(tmp_path):
    """The next run writing the dataset removes a dead run's registration and, with it, a temporary file a dead
    process left."""
    subprocess.run([sys.executable, "-c", _KILLED_BEFORE_THE_LINK, str(tmp_path)], capture_output=True, timeout=120)
    assert len(_temporaries(tmp_path)) == 1
    _reader(tmp_path, pid=_dead_pid())
    with run_marker.hold(tmp_path, command="x"):
        pass
    assert not (tmp_path / run_marker.READING).exists()


def test_a_temporary_file_a_live_run_is_about_to_link_is_never_removed(tmp_path):
    """A run paused between writing its registration's text and linking it: a run ending meanwhile tidies
    ``_READING/`` and leaves that file, so the paused run then links it and registers whole."""
    script = ("import pathlib, sys\nfrom riseup.preprocessing.io import run_marker\nlink = run_marker.os.link\n"
              "def paused(source, target, *args, **kwargs):\n"
              "    print('linking', flush=True)\n    sys.stdin.readline()\n    link(source, target, *args, **kwargs)\n"
              "run_marker.os.link = paused\n"
              "with run_marker.reading(pathlib.Path(sys.argv[1]), command='python -m riseup.run.pretrain') as path:\n"
              "    print('registered', path.name, flush=True)\n")
    proc = subprocess.Popen([sys.executable, "-c", script, str(tmp_path)], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, text=True, encoding="utf-8")
    try:
        assert proc.stdout.readline().strip() == "linking"
        (waiting,) = _temporaries(tmp_path)
        with run_marker.reading(tmp_path, command=_EXPERIMENT):
            pass
        assert _temporaries(tmp_path) == [waiting]
        out, _ = proc.communicate(input="\n", timeout=120)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert proc.returncode == 0 and out.startswith("registered "), out
    assert not (tmp_path / run_marker.READING).exists()


def test_a_temporary_file_another_machine_left_is_never_removed(tmp_path):
    """Whether its process lives cannot be seen from here: it is left, as another machine's registration is."""
    dead = _dead_pid()
    folder = tmp_path / run_marker.READING
    folder.mkdir()
    name = f".some-other-vm-{dead}-0a1b2c3d.json.{dead}.4e5f6a7b.tmp"
    assert paths.parse_temporary_name(name) == (f"some-other-vm-{dead}-0a1b2c3d.json", dead)
    (folder / name).write_text("{}", encoding="utf-8", newline="\n")
    with run_marker.reading(tmp_path, command=_EXPERIMENT):
        pass
    assert _temporaries(tmp_path) == [name]


@pytest.mark.parametrize("pid", [2**31, 9_999_999_999])
def test_a_temporary_file_naming_a_process_id_no_system_gives_is_kept_and_breaks_no_run(tmp_path, pid):
    """A process id past a signed 32-bit number (the widest a temporary name holds is ten digits) cannot be asked
    about (``os.kill`` raises ``OverflowError``): the file is not judged, kept, and the run ends as usual."""
    folder = tmp_path / run_marker.READING
    folder.mkdir()
    name = f".{run_marker._host_label()}-{pid}-0a1b2c3d.json.{pid}.4e5f6a7b.tmp"
    assert paths.parse_temporary_name(name) == (f"{run_marker._host_label()}-{pid}-0a1b2c3d.json", pid)
    (folder / name).write_text("{}", encoding="utf-8", newline="\n")
    with run_marker.reading(tmp_path, command=_EXPERIMENT) as registered:
        assert registered.is_file()
    _reader(tmp_path, pid=_dead_pid())
    with run_marker.hold(tmp_path, command="x"):
        pass
    run_marker.clear_reader(tmp_path, _reader(tmp_path, host="some-other-vm").name)
    assert _temporaries(tmp_path) == [name]


#: The runners whose run reads the dataset for a model, each registered for it (``run_marker.reading``).
READING_RUNNERS = ("apply", "embed", "experiment", "explain", "predict", "pretrain")


def test_every_runner_that_reads_the_dataset_for_a_model_registers_and_no_other_does():
    import pathlib as _pathlib

    import riseup.run

    folder = _pathlib.Path(riseup.run.__file__).parent
    registering = sorted(path.stem for path in folder.glob("*.py")
                         if "run_marker.reading(" in path.read_text(encoding="utf-8"))
    assert registering == sorted(READING_RUNNERS)


@pytest.mark.skipif(not hasattr(signal, "SIGTERM") or os.name == "nt", reason="no SIGTERM to send here")
def test_a_model_run_stopped_by_sigterm_removes_its_registration(tmp_path):
    """A stop request (the dashboard's Stop, ``kill``) unwinds through the registration, as it does through the
    marker, and exits 143."""
    script = ("import sys, time\nfrom riseup.preprocessing.io import run_marker\nfrom riseup.run import _entry\n"
              "def run(args):\n"
              f"    with run_marker.reading({str(tmp_path)!r}, command=_entry.command_line('pretrain')):\n"
              "        print('reading', flush=True)\n        time.sleep(300)\n    return 0\n"
              "sys.exit(_entry.run_main('pretrain', run, lambda argv: None, []))\n")
    proc = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, encoding="utf-8")
    try:
        assert proc.stdout.readline().strip() == "reading"
        assert len(run_marker.read_readers(tmp_path)) == 1
        proc.send_signal(signal.SIGTERM)
        proc.communicate(timeout=120)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert proc.returncode == run_marker.EXIT_STOPPED
    assert run_marker.read_readers(tmp_path) == [] and not (tmp_path / run_marker.READING).exists()


# --- the verdict hold would give, asked first ------------------------------------------------------------------------


def _files(root) -> dict:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def _left_here(root):
    _write(root, pid=_dead_pid())
    _reader(root, pid=_dead_pid())


@pytest.mark.parametrize("prepare", [
    pytest.param(lambda root: _write(root, pid=os.getppid()), id="a live run"),
    pytest.param(lambda root: _write(root, host="some-other-vm"), id="a run on another machine"),
    pytest.param(lambda root: _reader(root, reads=run_marker.parts(labels=["mood"])), id="a reader of it"),
    pytest.param(lambda root: _reader(root, reads=run_marker.parts(labels=["other"])), id="a reader of another"),
    pytest.param(_left_here, id="only what dead processes left"),
    pytest.param(lambda root: None, id="nobody"),
])
def test_asking_first_gives_the_verdict_of_taking_the_marker_and_changes_nothing(tmp_path, prepare):
    prepare(tmp_path)
    before = _files(tmp_path)
    writes = run_marker.parts(labels=["mood"])
    asked = taken = None
    try:
        run_marker.refuse_if_held(tmp_path, writes=writes)
    except run_marker.RunInProgress as refused:
        asked = refused
    assert _files(tmp_path) == before  # a stale marker and a stale registration are left for the run that writes
    try:
        with run_marker.hold(tmp_path, command="x", writes=writes):
            pass
    except run_marker.RunInProgress as refused:
        taken = refused
    assert (type(asked), str(asked)) == (type(taken), str(taken))


def test_asking_first_without_saying_what_is_written_asks_for_the_whole_dataset(tmp_path):
    _reader(tmp_path, reads=run_marker.parts(labels=["mood"]))
    with pytest.raises(run_marker.TablesBeingRead):
        run_marker.refuse_if_held(tmp_path)
