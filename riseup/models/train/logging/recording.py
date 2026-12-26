"""The recording context: what a round keeps of what its fit reports -- a history, TensorBoard, W&B.

The big picture
---------------
A fit reports what it measures to its round's **trial context**
(``train/context.py``): a network per epoch, the pre-training engine per
optimiser step, a boosting model once with its per-iteration curve. This
module's :class:`RecordingContext` is the context that keeps those numbers,
three times over and all inside the round's directory of the run tree:

- ``history.parquet`` -- **the record**: one row per (step, set, name),
  every value as reported (a NaN, a value over two people), with the columns
  of :data:`HISTORY_DTYPES`;
- ``tensorboard/`` -- TensorBoard event files of the same series, each scalar
  tagged ``<set>/<name>`` at its step, for looking at the curves;
- ``wandb/`` -- with W&B on (``--wandb``), the round's W&B run: what W&B
  writes on disk, and online what it sent, which is only what the sink's
  allow-list lets through (``wandb_sink.py``).

``experiments.pipeline.run_rounds`` hands :func:`recording_factory` to every
experiment, so every round fitted records; the null context
(``context.NullContext``) records nothing.

**Nothing is created until a fit reports a scalar.** A round whose model
reports nothing (a logistic regression, a dummy, a boosting refit with no
curve) holds no history, no event file and no W&B run -- an empty file would
look like a fit that measured nothing. A round fitted again (a crash resumed,
``--overwrite``) starts its records afresh: the context removes the earlier
attempt's three when it is made, under the round's marker.

How a report becomes rows
-------------------------
``report(step, scalars, *, epoch=None)`` (``context.TrialContext``): each
:class:`~riseup.models.train.meters.Scalar` is one row --

- ``step`` is **the scalar's own step** (``Scalar.step``), never the call's:
  an array model's per-epoch call carries that epoch's per-step training
  scalars, each at its optimiser step;
- ``set`` and ``name`` split ``<set>/<name>`` (``context.scalar_name``);
- ``epoch`` is the call's epoch, missing when it has none (pre-training), and
  under ``epoch=context.ITERATIONS`` (a boosting curve) each scalar's own step,
  the iteration;
- ``value`` as reported, ``n_participants`` the people it is a statistic of
  (missing for a learning rate or a throughput);
- ``seconds`` since the context was made -- the round's start -- **when the
  report reached it**: per-step scalars reported at an epoch's end carry the
  epoch's end, and a boosting curve the end of its fit.

A scalar reported twice at one (step, set, name), or named outside
``<set>/<name>`` with a set of ``context.SETS``, is refused: a gate, not a
repair.

On a bucket
-----------
On a remote round (``filesystem`` given) TensorBoard and W&B write to one
bounded scratch directory -- kilobytes to a few megabytes, a round's curves --
which :meth:`RecordingContext.close` copies into the round's ``tensorboard/``
and ``wandb/`` and then deletes: the permitted shape of scratch.
``history.parquet`` is written straight into the round. On a local round all
three are written in place.
"""

from __future__ import annotations

import dataclasses
import io
import numbers
import shutil
import sys
import tempfile
import time
import typing as t
from pathlib import Path

import pandas as pd

from riseup.models.io import runs
from riseup.models.train import context as trial_context
from riseup.models.train.logging import wandb_sink
from riseup.models.train.meters import Scalar
from riseup.preprocessing.io import paths

__all__ = [
    "EventFile",
    "HISTORY_COLUMNS",
    "HISTORY_DTYPES",
    "RecordingContext",
    "WandbTarget",
    "assert_history",
    "read_history",
    "recording_factory",
    "run_name",
]

#: ``history.parquet``'s columns and dtypes, in order: the step a value
#: was measured at, its epoch (missing without one), its set and name, the
#: value, the participants it is a statistic of (missing for none), and the
#: seconds since the round began when it was reported.
HISTORY_DTYPES: dict[str, str] = {
    "step": "int64",
    "epoch": "Int64",
    "set": "string",
    "name": "string",
    "value": "float64",
    "n_participants": "Int64",
    "seconds": "float64",
}
HISTORY_COLUMNS: tuple[str, ...] = tuple(HISTORY_DTYPES)

#: A history's key: one row per scalar series at one step.
HISTORY_KEY: tuple[str, ...] = ("step", "set", "name")


@dataclasses.dataclass(frozen=True)
class WandbTarget:
    """Where a round's W&B run goes, and what may reach it.

    Attributes
    ----------
    project : str
        ``--wandb-project``.
    mode : {"online", "offline"}
        ``wandb_sink.mode_for_root(root)``, the one decision.
    floor : int
        ``wandb_sink.floor_for_root(root)``: a sent value must be a
        statistic of more participants than this, which is never below
        ``schema.DISCLOSURE_FLOOR`` (``wandb_sink.check_floor``). No default:
        it decides what leaves.
    entity : str, optional
        ``--wandb-entity``; W&B's default when ``None``.
    """

    project: str
    mode: str
    floor: int
    entity: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.project, str) or not self.project:
            raise ValueError(f"a W&B project is a non-empty name, got {self.project!r}")
        if self.mode not in wandb_sink.MODES:
            raise ValueError(f"W&B's mode is one of {list(wandb_sink.MODES)}, got {self.mode!r}")
        wandb_sink.check_floor(self.floor)


def run_name(labels: t.Mapping[str, t.Any]) -> str:
    """A round's W&B run name: ``setting-<h16>/round-[o<k>-]<role>-<h16>``, its last two levels.

    The task node is the run's group and the learner its job type, so the
    name says which setting and which round of it; two settings' rounds over
    the same people share a round hash, never a name.
    """
    parts = [str(labels[k]) for k in ("setting", "round") if labels.get(k)]
    return "/".join(parts) or "round"


class RecordingContext:
    """The trial context that records (module docstring): a round's history, TensorBoard and W&B run.

    Parameters
    ----------
    directory : Path or str
        The round's directory; a URI with ``filesystem``.
    labels : mapping, optional
        The round's identity labels (``models.fit.round_labels``): ``task``,
        ``learner``, ``setting`` and ``round`` name the W&B run, ``params``
        (the resolved setting) is its config.
    wandb : WandbTarget, optional
        W&B on; ``None`` (the default) never imports ``wandb``.
    filesystem : pyarrow.fs.FileSystem, optional
        ``None`` for a local round.
    """

    def __init__(self, directory: paths.StorePath, labels: t.Mapping[str, t.Any] | None = None, *,
                 wandb: WandbTarget | None = None, filesystem=None) -> None:
        self.directory = directory if filesystem is not None else paths.location(directory)
        self.labels = dict(labels or {})
        self.filesystem = filesystem
        self._wandb = wandb
        self._started = time.perf_counter()
        self._rows: list[tuple] = []
        self._seen: set[tuple[int, str, str]] = set()
        self._events = None
        self._sink: wandb_sink.WandbSink | None = None
        self._scratch: Path | None = None
        self._closed = False
        # A round fitted again starts its records afresh (module docstring); the marker is held.
        paths.remove_file(paths.join(self.directory, runs.HISTORY_NAME), filesystem)
        for name in (runs.TENSORBOARD_DIRNAME, runs.WANDB_DIRNAME):
            paths.remove_tree(paths.join(self.directory, name), filesystem)

    # --- where the files go -----------------------------------------------------------------

    def _local(self) -> Path:
        """The local directory TensorBoard and W&B write into: the round itself, or the bucket round's scratch."""
        if self.filesystem is None:
            path = Path(self.directory)
            path.mkdir(parents=True, exist_ok=True)
            return path
        if self._scratch is None:
            self._scratch = Path(tempfile.mkdtemp(prefix="riseup-round-"))
        return self._scratch

    def _tensorboard(self) -> EventFile:
        if self._events is None:
            self._events = EventFile(self._local() / runs.TENSORBOARD_DIRNAME)
        return self._events

    def _wandb_sink(self) -> wandb_sink.WandbSink:
        if self._sink is None:
            target = self._wandb
            self._sink = wandb_sink.WandbSink(
                project=target.project, entity=target.entity, mode=target.mode, floor=target.floor,
                group=self.labels.get("task"), job_type=self.labels.get("learner"), name=run_name(self.labels),
                config=dict(self.labels.get("params") or {}), directory=self._local(),
            )
        return self._sink

    # --- the protocol -----------------------------------------------------------------------

    def report(self, step: int, scalars: t.Iterable[Scalar], *, epoch: int | str | None = None) -> None:
        """Record one report (module docstring, *How a report becomes rows*).

        Raises
        ------
        TypeError
            Something other than a ``meters.Scalar``, or a value that is not a number.
        ValueError
            A name outside ``<set>/<name>``, a step or epoch that is not a whole
            number from 0, or a scalar reported twice at one step.
        RuntimeError
            A report after :meth:`close`.
        """
        if self._closed:
            raise RuntimeError("a closed recording context takes no report")
        if not (epoch is None or epoch == trial_context.ITERATIONS or _whole(epoch)):
            raise ValueError(f"an epoch is a whole number from 0, None or context.ITERATIONS, got {epoch!r}")
        seconds = time.perf_counter() - self._started
        taken: list[Scalar] = []
        rows: list[tuple] = []
        keys: set[tuple[int, str, str]] = set()
        for scalar in scalars:
            if not isinstance(scalar, Scalar):
                raise TypeError(f"a report holds meters.Scalar, got {type(scalar).__name__}")
            set_name, _, name = scalar.name.partition("/")
            if set_name not in trial_context.SETS or not wandb_sink.SCALAR_NAME.fullmatch(scalar.name):
                raise ValueError(f"{scalar.name!r} is not <set>/<name> with a set of {list(trial_context.SETS)} "
                                 "(context.scalar_name)")
            if not _whole(scalar.step):
                raise ValueError(f"{scalar.name}: a step is a whole number from 0, got {scalar.step!r}")
            if not wandb_sink.is_number(scalar.value):
                raise TypeError(f"{scalar.name}: a value is a number, got {type(scalar.value).__name__}")
            people = scalar.n_participants
            if people is not None and not _whole(people):
                raise ValueError(f"{scalar.name}: a participant count is a whole number or None, got {people!r}")
            key = (int(scalar.step), set_name, name)
            if key in self._seen or key in keys:
                raise ValueError(f"{scalar.name} reported twice at step {key[0]}")
            keys.add(key)
            row_epoch = int(scalar.step) if epoch == trial_context.ITERATIONS else epoch
            rows.append((key[0], None if row_epoch is None else int(row_epoch), set_name, name,
                         float(scalar.value), None if people is None else int(people), seconds))
            taken.append(scalar)
        if not rows:
            return
        self._seen |= keys
        self._rows.extend(rows)
        self._write_events(rows)
        if self._wandb is not None:
            self._wandb_sink().log_scalars(taken)

    def _write_events(self, rows: t.Sequence[tuple]) -> None:
        from tensorboard.compat.proto import event_pb2, summary_pb2

        writer = self._tensorboard()
        by_step: dict[int, list] = {}
        for step, _, set_name, name, value, _, _ in rows:
            by_step.setdefault(step, []).append(summary_pb2.Summary.Value(tag=f"{set_name}/{name}",
                                                                         simple_value=value))
        wall = time.time()
        for step, values in by_step.items():
            writer.add(event_pb2.Event(wall_time=wall, step=step, summary=summary_pb2.Summary(value=values)))
        writer.flush()  # a live round's curves readable as they come

    def close(self, exit_code: int | None = None) -> None:
        """Finish the round's records: write the history, close TensorBoard, finish W&B; then copy and clean up.

        Called once when the round ends (``context.close``), whether its fit
        succeeded or not -- a failed fit keeps the history it reached. W&B is
        told the round's exit code: ``exit_code``, else 1 when called while an
        exception propagates (``fit.fit_round`` closes the context in its
        ``finally``), else 0. Every step is attempted; the first error is
        raised after the scratch is deleted. A second call does nothing.
        """
        if self._closed:
            return
        self._closed = True
        if exit_code is None:
            active = sys.exc_info()[1]
            exit_code = 0 if active is None else (
                active.code if isinstance(active, SystemExit) and isinstance(active.code, int) else 1)
        errors: list[BaseException] = []
        steps = (self._write_history, self._close_events, lambda: self._close_wandb(exit_code), self._publish)
        try:
            for finish in steps:
                try:
                    finish()
                except Exception as error:  # every step is attempted; the first error is the one raised
                    errors.append(error)
        finally:
            if self._scratch is not None:
                shutil.rmtree(self._scratch, ignore_errors=True)
                self._scratch = None
        if errors:
            raise errors[0]

    def _write_history(self) -> None:
        if not self._rows:
            return
        frame = pd.DataFrame.from_records(self._rows, columns=list(HISTORY_COLUMNS)).astype(HISTORY_DTYPES)
        assert_history(frame)
        buffer = io.BytesIO()
        frame.to_parquet(buffer, index=False)
        paths.write_bytes(paths.join(self.directory, runs.HISTORY_NAME), buffer.getvalue(), self.filesystem)

    def _close_events(self) -> None:
        if self._events is not None:
            events, self._events = self._events, None
            events.close()

    def _close_wandb(self, exit_code: int) -> None:
        if self._sink is not None:
            sink, self._sink = self._sink, None
            sink.close(exit_code)

    def _publish(self) -> None:
        """A bucket round: copy the scratch's ``tensorboard/`` and ``wandb/`` into the round, files only."""
        if self._scratch is None:
            return
        for file in sorted(self._scratch.rglob("*")):
            if file.is_symlink() or not file.is_file():
                continue  # W&B's latest-run link points at a folder copied on its own
            relative = file.relative_to(self._scratch).as_posix().split("/")
            paths.write_bytes(paths.join(self.directory, *relative), file.read_bytes(), self.filesystem)


class EventFile:
    """One TensorBoard event file: TensorBoard's own record framing (``RecordWriter``) on one buffered file.

    TensorBoard's ``EventFileWriter`` reaches the disk through its filesystem
    stub, which opens and closes the file for every event (about 11 ms each,
    measured): an array round's history of a few thousand rows then cost more
    than its fit. Here the framing and checksums are TensorBoard's, the file is
    opened once, and the name is the run store's (``runs.event_file_name``: TensorBoard's pattern with
    ``runs.NEUTRAL_HOST`` for the host, so no machine is named on disk). The one writer of event files under
    ``runs/``: a round's (:class:`RecordingContext`) and a pre-training run's (``logging/local.LocalLogger``).
    """

    def __init__(self, directory: Path) -> None:
        from tensorboard.compat.proto import event_pb2
        from tensorboard.summary.writer.record_writer import RecordWriter

        directory.mkdir(parents=True, exist_ok=True)
        name = runs.event_file_name()
        self._records = RecordWriter(open(directory / name, "wb"))  # noqa: SIM115 -- closed by close()
        self.add(event_pb2.Event(wall_time=time.time(), file_version="brain.Event:2",
                                 source_metadata=event_pb2.SourceMetadata(writer=__name__)))
        self.flush()

    def add(self, event: t.Any) -> None:
        self._records.write(event.SerializeToString())

    def flush(self) -> None:
        self._records.flush()

    def close(self) -> None:
        self._records.close()


def _whole(value: t.Any) -> bool:
    return isinstance(value, numbers.Integral) and not isinstance(value, bool) and int(value) >= 0


def recording_factory(*, wandb: WandbTarget | None = None, filesystem=None) -> trial_context.ContextFactory:
    """The factory an experiment hands ``run_experiment(..., context_factory=)``: one recording context per round.

    Parameters
    ----------
    wandb : WandbTarget, optional
        W&B on (``--wandb``), with its project, mode and floor; ``None``: off,
        and ``wandb`` is never imported.
    filesystem : pyarrow.fs.FileSystem, optional
        The root's filesystem, ``None`` for a local root.

    Returns
    -------
    callable
        ``(round directory, round labels) -> RecordingContext`` (``context.ContextFactory``).
    """

    def make(directory: paths.StorePath, labels: t.Mapping[str, t.Any]) -> RecordingContext:
        return RecordingContext(directory, labels, wandb=wandb, filesystem=filesystem)

    return make


def assert_history(frame: pd.DataFrame) -> None:
    """The gate of ``history.parquet``: exactly :data:`HISTORY_DTYPES`, one row per (step, set, name).

    Raises
    ------
    ValueError
        Other columns or dtypes, a set outside ``context.SETS``, a negative
        step, epoch, count or time, or two rows at one (step, set, name).
    """
    found = {c: str(d) for c, d in frame.dtypes.items()}
    if found != HISTORY_DTYPES or list(frame.columns) != list(HISTORY_COLUMNS):
        raise ValueError(f"a history has the columns and dtypes {HISTORY_DTYPES}, got {found}")
    if frame[["step", "set", "name", "seconds"]].isna().any().any():
        raise ValueError("a history's step, set, name and seconds are never missing")
    unknown = sorted(set(frame["set"]) - set(trial_context.SETS))
    if unknown:
        raise ValueError(f"a history's sets are {list(trial_context.SETS)}, got {unknown}")
    for column in ("step", "epoch", "n_participants", "seconds"):
        if (frame[column].dropna() < 0).any():
            raise ValueError(f"a history's {column} is never negative")
    twice = frame.duplicated(list(HISTORY_KEY), keep=False)
    if twice.any():
        first = frame[twice].iloc[0]
        raise ValueError(f"a history holds {first['set']}/{first['name']} twice at step {first['step']}")


def read_history(round_dir: paths.StorePath, *, filesystem=None) -> pd.DataFrame | None:
    """A round's ``history.parquet``, gated (:func:`assert_history`); ``None`` where the round has none."""
    path = paths.join(round_dir, runs.HISTORY_NAME)
    if not paths.exists(path, filesystem):
        return None
    if filesystem is None:
        frame = pd.read_parquet(path)
    else:
        frame = pd.read_parquet(io.BytesIO(paths.read_bytes(path, filesystem)))
    assert_history(frame)
    return frame
