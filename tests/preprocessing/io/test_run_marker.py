"""``io/run_marker``: one run writes a dataset at a time."""

from __future__ import annotations

import json
import os
import pathlib
import socket
import subprocess
import sys

import pytest

from riseup.preprocessing.io import batch_run, canonical, run_marker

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
