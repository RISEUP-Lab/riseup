"""The local record -- ``scalars.jsonl`` plus TensorBoard, inside the run directory.

Everything a run logs lands here, whatever its type; nothing here leaves the
machine, so nothing here is floored.

TensorBoard's event file is written by the run store's one event-file writer
(``logging/recording.EventFile``), named by ``runs.event_file_name`` with a
neutral host, so no machine's name is written to disk. Each event's summary is
built by torch's own TensorBoard summaries (``torch.utils.tensorboard.summary``),
the ones its ``SummaryWriter`` writes.

A resumed run
-------------

A run resumed from its checkpoint trains, and logs, the steps after it again.
:meth:`LocalLogger.continue_from` keeps the record's rows up to the
checkpoint's step and tells TensorBoard to drop the events an earlier attempt
wrote after it, so each step is in the record once and TensorBoard reads it
once.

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
import time
import typing as t
from pathlib import Path

from riseup.models.io import runs
from riseup.models.train.logging.recording import EventFile
from riseup.models.train.meters import Scalar
from riseup.preprocessing.io import paths

#: The record's names are the run store's, which defines every name under ``runs/``.
SCALARS_NAME = runs.SCALARS_NAME
TENSORBOARD_DIRNAME = runs.TENSORBOARD_DIRNAME

#: How :meth:`LocalLogger.log_histogram` bins its values: NumPy's ``"auto"`` rule (``numpy.histogram_bin_edges``).
HISTOGRAM_BINS: str = "auto"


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
        self._scalars = self._open_scalars()
        self._events: EventFile | None = None
        if tensorboard:
            self._events = EventFile(self.directory / runs.TENSORBOARD_DIRNAME)

    def _open_scalars(self) -> t.TextIO:
        return open(self.directory / runs.SCALARS_NAME, "a", encoding="utf-8", newline="\n")  # noqa: SIM115

    def continue_from(self, step: int) -> None:
        """Continue the record of a run resumed from its checkpoint at ``step`` (module docstring).

        The steps after the checkpoint are trained and logged again, so the rows an earlier attempt wrote after it
        would be there twice: ``scalars.jsonl`` keeps its rows at ``step`` or before, and the event file starts with
        TensorBoard's restart event at ``step + 1`` (a ``SessionLog.START``, what ``SummaryWriter(purge_step=)``
        writes), on which TensorBoard drops every earlier event from that step on. A row that does not parse can
        only be one torn by the crash, after the checkpoint: it is dropped with them. The record is rewritten
        beside itself and renamed into place, so a continuation killed while it writes leaves it whole.

        Raises
        ------
        ValueError
            ``step`` is not a whole number from 0.
        """
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError(f"a checkpoint's step is a whole number from 0, got {step!r}")
        self._scalars.close()
        path = self.directory / runs.SCALARS_NAME
        kept = []
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if int(row["step"]) <= step:
                kept.append(line)
        # Written beside it and renamed into place (paths.write_bytes), so a process killed mid-write leaves the
        # record whole.
        paths.write_bytes(path, "".join(f"{line}\n" for line in kept).encode("utf-8"), None)
        self._scalars = self._open_scalars()
        if self._events is not None:
            from tensorboard.compat.proto import event_pb2

            self._events.add(event_pb2.Event(wall_time=time.time(), step=step + 1,
                                             session_log=event_pb2.SessionLog(status=event_pb2.SessionLog.START)))
            self._events.flush()

    def _add(self, summary, step: int) -> None:
        from tensorboard.compat.proto import event_pb2

        self._events.add(event_pb2.Event(wall_time=time.time(), step=int(step), summary=summary))

    def log_scalars(self, scalars: t.Iterable[Scalar]) -> None:
        from torch.utils.tensorboard import summary

        for scalar in scalars:
            self._scalars.write(json.dumps(scalar._asdict()) + "\n")
            if self._events is not None:
                self._add(summary.scalar(scalar.name, scalar.value), scalar.step)
        self._scalars.flush()
        if self._events is not None:
            self._events.flush()  # a live run's curves readable as they come

    def log_text(self, name: str, text: str, step: int) -> None:
        if self._events is not None:
            from torch.utils.tensorboard import summary

            self._add(summary.text(name, text), step)
            self._events.flush()

    def log_histogram(self, name: str, values, step: int) -> None:
        """A histogram of ``values`` at ``step``, binned by :data:`HISTOGRAM_BINS` (not ``SummaryWriter``'s
        ``bins="tensorflow"`` default)."""
        if self._events is not None:
            from torch.utils.tensorboard import summary

            self._add(summary.histogram(name, values, HISTOGRAM_BINS), step)
            self._events.flush()

    def log_figure(self, name: str, figure, step: int) -> None:
        """One matplotlib figure (not a list) at ``step``, drawn to an image (torch's own rendering) and closed."""
        if self._events is not None:
            from torch.utils.tensorboard import summary
            from torch.utils.tensorboard._utils import figure_to_image

            self._add(summary.image(name, figure_to_image(figure, close=True), dataformats="CHW"), step)
            self._events.flush()

    def mirror(self) -> None:
        """Publish the scratch files into a remote run directory. No-op locally."""
        if not self._scratch:
            return
        if not self._scalars.closed:
            self._scalars.flush()
        if self._events is not None:
            self._events.flush()
        for file in sorted(p for p in self.directory.rglob("*") if p.is_file()):
            relative = file.relative_to(self.directory).as_posix().split("/")
            target = paths.join(self.run_dir, *relative)
            paths.mkdir(paths.parent(target), self.filesystem)
            paths.write_bytes(target, file.read_bytes(), self.filesystem)

    def close(self, exit_code: int = 0) -> None:
        if self._events is not None:
            self._events.close()
            self._events = None
        self._scalars.close()
        if self._scratch:
            self.mirror()
            shutil.rmtree(self.directory, ignore_errors=True)
