"""The local record -- ``scalars.jsonl`` plus TensorBoard, inside the run directory.

Everything a run logs lands here, whatever its type; nothing here leaves the
machine, so nothing here is floored.

On a bucket
-----------

An object store cannot append and TensorBoard cannot write to ``gs://`` without
TensorFlow. So for a remote run directory the files are written to a **bounded
local scratch directory** -- scalars and event files, kilobytes to a few
megabytes -- and :meth:`LocalLogger.mirror` publishes them whole into the run
directory at every checkpoint and at close, after which the scratch is deleted.
Since publishing replaces the bucket's ``scalars.jsonl``, a resumed run's
scratch copy starts from it: the record continues, as a local one does.
That is the permitted shape of scratch on the Workbench VM's disk: bounded,
deleted on exit, and the persistent copy is in the bucket. Point TensorBoard at
:attr:`LocalLogger.directory` while the run is live.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import typing as t
from pathlib import Path

from riseup.models.io import runs
from riseup.models.train.meters import Scalar
from riseup.preprocessing.io import paths

#: The record's names are the run store's, which defines every name under ``runs/``.
SCALARS_NAME = runs.SCALARS_NAME
TENSORBOARD_DIRNAME = runs.TENSORBOARD_DIRNAME


class LocalLogger:
    """JSON-lines scalars and TensorBoard events for one run.

    Parameters
    ----------
    run_dir : Path or str
        The run directory, local or a bucket URI.
    filesystem : pyarrow.fs.FileSystem or None
        ``None`` for a local run directory.
    tensorboard : bool
        Write event files as well as the JSON-lines log.
    """

    def __init__(self, run_dir: paths.StorePath, *, filesystem=None, tensorboard: bool = True):
        self.run_dir = run_dir
        self.filesystem = filesystem
        self._scratch = filesystem is not None
        if self._scratch:
            self.directory = Path(tempfile.mkdtemp(prefix="riseup-run-"))
            published = paths.join(run_dir, runs.SCALARS_NAME)
            if paths.exists(published, filesystem):
                (self.directory / runs.SCALARS_NAME).write_bytes(paths.read_bytes(published, filesystem))
        else:
            self.directory = Path(run_dir)
            self.directory.mkdir(parents=True, exist_ok=True)
        # Append: a resumed run continues the same record.
        self._scalars = open(self.directory / runs.SCALARS_NAME, "a", encoding="utf-8", newline="\n")
        self._writer = None
        if tensorboard:
            from torch.utils.tensorboard import SummaryWriter

            self._writer = SummaryWriter(log_dir=str(self.directory / runs.TENSORBOARD_DIRNAME))

    def log_scalars(self, scalars: t.Iterable[Scalar]) -> None:
        for scalar in scalars:
            self._scalars.write(json.dumps(scalar._asdict()) + "\n")
            if self._writer is not None:
                self._writer.add_scalar(scalar.name, scalar.value, scalar.step)
        self._scalars.flush()

    def log_text(self, name: str, text: str, step: int) -> None:
        if self._writer is not None:
            self._writer.add_text(name, text, step)

    def log_histogram(self, name: str, values, step: int) -> None:
        if self._writer is not None:
            self._writer.add_histogram(name, values, step)

    def log_figure(self, name: str, figure, step: int) -> None:
        if self._writer is not None:
            self._writer.add_figure(name, figure, step)

    def mirror(self) -> None:
        """Publish the scratch files into a remote run directory. No-op locally."""
        if not self._scratch:
            return
        if not self._scalars.closed:
            self._scalars.flush()
        if self._writer is not None:
            self._writer.flush()
        for file in sorted(p for p in self.directory.rglob("*") if p.is_file()):
            relative = file.relative_to(self.directory).as_posix().split("/")
            target = paths.join(self.run_dir, *relative)
            paths.mkdir(paths.parent(target), self.filesystem)
            paths.write_bytes(target, file.read_bytes(), self.filesystem)

    def close(self, exit_code: int = 0) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None
        self._scalars.close()
        if self._scratch:
            self.mirror()
            shutil.rmtree(self.directory, ignore_errors=True)
