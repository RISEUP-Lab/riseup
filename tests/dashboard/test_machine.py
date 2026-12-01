"""What the dashboard reads of this computer: a container's limits first, and the engine from a child process."""

from __future__ import annotations

import subprocess
import sys
import types

import pytest

from riseup.dashboard import machine
from riseup.preprocessing.io import processes
from riseup.viz.views import machine as view

GB = 1024 ** 3


@pytest.mark.parametrize(("text", "expected"), [("400000 100000\n", 4), ("150000 100000\n", 2), ("1000 100000\n", 1),
                                                ("max 100000\n", None)])
def test_container_cores(tmp_path, text, expected):
    path = tmp_path / "cpu.max"
    path.write_text(text, encoding="utf-8", newline="\n")
    assert processes.container_cores(path) == expected


def test_no_cgroup_file_means_no_limit(tmp_path):
    assert processes.container_cores(tmp_path / "absent") is None
    assert processes.container_memory_bytes(tmp_path / "absent") is None


@pytest.mark.parametrize(("text", "expected"), [("32000000000\n", 32000000000), ("max\n", None)])
def test_container_memory(tmp_path, text, expected):
    path = tmp_path / "memory.max"
    path.write_text(text, encoding="utf-8", newline="\n")
    assert processes.container_memory_bytes(path) == expected


def _machine(monkeypatch, *, cores=16, memory=64 * GB, cores_limit=None, memory_limit=None, engine=("cpu", "cpu")):
    monkeypatch.setattr(processes.os, "process_cpu_count", lambda: cores)
    monkeypatch.setattr(processes, "machine_memory_bytes", lambda: memory)
    monkeypatch.setattr(processes, "container_cores", lambda: cores_limit)
    monkeypatch.setattr(processes, "container_memory_bytes", lambda: memory_limit)
    monkeypatch.setattr(machine, "_engine", lambda: engine)
    return machine.read()


def test_a_container_limit_replaces_the_machine(monkeypatch):
    read = _machine(monkeypatch, cores_limit=8, memory_limit=26 * GB)
    assert (read.cores, read.memory_bytes, read.within_limit) == (8, 26 * GB, True)


def test_no_limit_reads_the_machine(monkeypatch):
    read = _machine(monkeypatch)
    assert (read.cores, read.memory_bytes, read.within_limit) == (16, 64 * GB, False)


def test_a_limit_above_the_machine_is_not_a_limit(monkeypatch):
    read = _machine(monkeypatch, memory_limit=128 * GB)
    assert (read.memory_bytes, read.within_limit) == (64 * GB, False)


def _child(monkeypatch, *, stdout="", returncode=0, raises=None):
    def run(*_args, **_kwargs):
        if raises is not None:
            raise raises
        return types.SimpleNamespace(stdout=stdout, returncode=returncode)

    monkeypatch.setattr(machine.subprocess, "run", run)


def test_the_engine_is_the_childs_last_line(monkeypatch):
    _child(monkeypatch, stdout='a library spoke\n{"engine": "cuda", "name": "NVIDIA A100"}\n')
    assert machine._engine() == ("cuda", "NVIDIA A100")


@pytest.mark.parametrize("kwargs", [{"returncode": 1, "stdout": ""}, {"stdout": ""}, {"stdout": "not json\n"},
                                    {"raises": subprocess.TimeoutExpired("python", 1)}, {"raises": OSError("no")}])
def test_a_child_that_cannot_answer_says_nothing_rather_than_cpu(monkeypatch, kwargs):
    _child(monkeypatch, **kwargs)
    assert machine._engine() == (None, None)


def test_the_probe_says_no_pytorch_where_torch_will_not_import():
    done = subprocess.run([sys.executable, "-c", "import sys; sys.modules['torch'] = None\n" + machine._ENGINE_PROBE],
                          capture_output=True, text=True, encoding="utf-8", timeout=120, check=True)
    assert f'"{view.NO_PYTORCH}"' in done.stdout.strip().splitlines()[-1]


def test_the_engine_comes_from_trainings_own_rule_and_torch_stays_out_of_this_process():
    pytest.importorskip("torch")
    from riseup.models.train import device

    engine, name = machine._engine()
    expected = device.resolve_device("auto")
    assert (engine, name) == (expected.type, device.device_name(expected))
