"""Checkpoints -- everything an exact resume needs, written whole to a path or a bucket.

A checkpoint is serialised to memory and handed to ``io/paths.write_bytes``,
which is atomic on a local disk (temp file, then rename) and publishes whole on
an object store. So the same code writes ``data/my_study/runs/...`` and
``gs://.../runs/...``, a killed run never leaves a half-written ``latest.pt``,
and on the Workbench a checkpoint -- bulk *and* persistent -- lands in the
bucket rather than on the VM disk.

The fitted ``ChannelTransform`` rides inside: weights without their input
transform cannot be run on another cohort.
"""

from __future__ import annotations

import io
import re
import typing as t

import torch

from riseup.models.io import runs
from riseup.preprocessing.io import paths

LATEST = "latest.pt"
BEST = "best.pt"
_STEP = re.compile(r"^step_(\d+)\.pt$")


def checkpoint_dir(run_dir: paths.StorePath) -> paths.StorePath:
    """A run's ``checkpoints/``: the name the run store defines (``runs.CHECKPOINTS_DIRNAME``), its one definition."""
    return paths.join(run_dir, runs.CHECKPOINTS_DIRNAME)


def save(
    state: t.Mapping[str, t.Any], run_dir: paths.StorePath, name: str, *, filesystem=None
) -> paths.StorePath:
    directory = checkpoint_dir(run_dir)
    paths.mkdir(directory, filesystem)
    buffer = io.BytesIO()
    torch.save(dict(state), buffer)
    path = paths.join(directory, name)
    paths.write_bytes(path, buffer.getvalue(), filesystem)
    return path


def exists(run_dir: paths.StorePath, name: str = LATEST, *, filesystem=None) -> bool:
    """Whether the run has the named checkpoint, so :func:`load` would find one."""
    return paths.exists(paths.join(checkpoint_dir(run_dir), name), filesystem)


def load(
    run_dir: paths.StorePath, name: str = LATEST, *, filesystem=None, map_location="cpu"
) -> dict[str, t.Any] | None:
    """The named checkpoint, or ``None`` when the run has none."""
    if not exists(run_dir, name, filesystem=filesystem):
        return None
    path = paths.join(checkpoint_dir(run_dir), name)
    # weights_only=False: the file is this package's own, and it carries python
    # and numpy RNG states, which are not tensors.
    return torch.load(
        io.BytesIO(paths.read_bytes(path, filesystem)),
        map_location=map_location,
        weights_only=False,
    )


def prune(run_dir: paths.StorePath, *, keep: int, filesystem=None) -> None:
    """Keep the ``keep`` most recent ``step_*`` checkpoints; ``latest`` and ``best`` stay."""
    directory = checkpoint_dir(run_dir)
    if not paths.exists(directory, filesystem):
        return
    steps = sorted(
        (int(match.group(1)), name)
        for name, is_file in paths.list_dir(directory, filesystem)
        if is_file and (match := _STEP.match(name))
    )
    for _, name in steps[: max(len(steps) - keep, 0)]:
        paths.remove_file(paths.join(directory, name), filesystem)


def step_name(step: int) -> str:
    return f"step_{step:08d}.pt"
