"""``--workers`` through the runners themselves: what the dashboard's effort levels launch.

``tests/preprocessing/io/test_batch_run.py`` holds the engine to its rules with stand-ins. Here the real command
runs: ``python -m riseup.run.e4`` in its own process, so its worker processes are started the way the operating
system starts them (spawn on macOS and Windows) and receive the runner's own module-level function, on the
package's own demo recordings (``riseup.demo.sessions``). And a worker that dies reaches the user as running out
of memory, never as a traceback.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys

from riseup.preprocessing.io import batch_run
from riseup.preprocessing.tables.epochs import NO_AGGREGATE
from riseup.run import _entry
from riseup.run import axivity
from riseup.run import demo
from tests.preprocessing.datasets.axivity.test_run_axivity import _root as axivity_root


def _e4(root, workers: int) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "riseup.run.e4", "--data-root", str(root), "--sensors", "accelerometer",
         "--workers", str(workers)],
        capture_output=True, text=True, encoding="utf-8", timeout=600, check=False)


def _files(root) -> dict[str, bytes]:
    store = root / "wearables"
    return {str(path.relative_to(store)): path.read_bytes()
            for path in sorted(store.rglob("*")) if path.is_file() and path.name != "_BUILD.json"}


def test_an_e4_build_on_two_workers_writes_the_same_bytes_as_on_one(tmp_path):
    base = tmp_path / "riseup-demo-sessions"
    assert demo.main(["--data-root", str(base), "--kind", "sessions", "--participants", "4"]) == 0
    roots = {}
    for workers in (1, 2):
        roots[workers] = shutil.copytree(base, tmp_path / f"workers-{workers}")
        done = _e4(roots[workers], workers)
        assert done.returncode == 0, done.stderr[-2000:]
    one, two = _files(roots[1]), _files(roots[2])
    assert one and one.keys() == two.keys()
    assert [name for name in one if one[name] != two[name]] == []
    records = [json.loads((roots[w] / "wearables" / "_BUILD.json").read_text(encoding="utf-8")) for w in (1, 2)]
    assert records[0]["fingerprint"] == records[1]["fingerprint"]  # the count is recorded, not fingerprinted
    assert [record["settings"]["workers"] for record in records] == [1, 2]
    assert all("workers" in record["unhashed"] for record in records)


def test_a_worker_that_dies_is_said_as_running_out_of_memory(tmp_path, monkeypatch, capsys):
    def dies(*args, **kwargs):
        raise batch_run.WorkerDied("a worker process ended without finishing its participant; run again with "
                                   "fewer workers (--workers) to resume.")

    monkeypatch.setattr(axivity.batch_run, "run_batches", dies)
    root = axivity_root(tmp_path)
    assert axivity.main(["--data-root", str(root), "--aggregate-to", NO_AGGREGATE, "--workers", "2"]) \
        == _entry.EXIT_OUT_OF_MEMORY
    err = capsys.readouterr().err
    assert "OUT OF MEMORY" in err and "fewer workers" in err and "Traceback" not in err
