"""Reads this computer: its processors, its memory and the engine deep-learning models would use.

Facts only; the sentence is ``riseup.viz.views.machine.machine_line``'s. No hostname, username or path is read.

**The engine is asked of a short child process.** This process has loaded ``skdh`` and never loads torch; on macOS
torch loaded after ``skdh`` crashes on its first threaded operation (``riseup.models.openmp``), and torch would stay
in the app's memory for good. The child applies training's own rule (``riseup.models.train.device.resolve_device``)
and is gone. The result is cached, once, by ``riseup.dashboard.cache.this_machine``.
"""

from __future__ import annotations

import json
import subprocess
import sys

from riseup.preprocessing.io import processes
from riseup.viz.views import machine as machine_view

#: How long the child may take: importing torch from a cold disk takes tens of seconds at worst.
ENGINE_TIMEOUT_S: int = 180

_ENGINE_PROBE: str = f"""
import json
try:
    from riseup.models.train import device
except ImportError:
    print(json.dumps({{"engine": {machine_view.NO_PYTORCH!r}, "name": None}}))
else:
    found = device.resolve_device("auto")
    print(json.dumps({{"engine": found.type, "name": device.device_name(found)}}))
"""


def _engine() -> tuple[str | None, str | None]:
    """The engine and its name; ``(None, None)`` where the child could not say."""
    try:
        done = subprocess.run([sys.executable, "-c", _ENGINE_PROBE], capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=ENGINE_TIMEOUT_S, check=False)
    except (OSError, subprocess.SubprocessError):
        return None, None
    lines = done.stdout.strip().splitlines()
    if done.returncode != 0 or not lines:
        return None, None
    try:
        answer = json.loads(lines[-1])
    except json.JSONDecodeError:
        return None, None
    return answer.get("engine"), answer.get("name")


def read() -> machine_view.Machine:
    """What this computer offers a run, a container's limits applied (``io.processes.cpu_allowance`` and
    ``memory_allowance``, which a pool's default size reads too).

    Returns
    -------
    riseup.viz.views.machine.Machine
    """
    cores, cores_limited = processes.cpu_allowance()
    memory, memory_limited = processes.memory_allowance()
    engine, name = _engine()
    return machine_view.Machine(cores=cores, memory_bytes=memory, within_limit=cores_limited or memory_limited,
                                engine=engine, engine_name=name)


def capacity() -> tuple[int | None, int | None, int | None]:
    """The processor cores this app may use, the memory free now and the memory in all (bytes), a container's limits
    applied: what the Preprocess tab's effort levels are offered by (``riseup.viz.views.effort``), read each time the
    page is drawn, since free memory changes, and without asking for the engine. ``None`` where a fact cannot be
    read."""
    return processes.cpu_allowance()[0], processes.memory_free_bytes(), processes.memory_allowance()[0]


__all__ = ["ENGINE_TIMEOUT_S", "capacity", "read"]
