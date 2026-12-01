"""The training loop.

One engine for every objective: the loop, the optimiser step, the schedule,
validation, checkpointing and logging live here, and *what a step is* belongs
to the objective it is handed (``riseup/models/objectives.py``).

What it promises
----------------

- **Budgeted in steps; passes are counted.** The reader is an
  ``IterableDataset`` with no length, so the run length and every cadence are
  optimiser steps and the loop never calls ``len(loader)``. It still knows which
  pass over the data it is in (``Trainer.epoch``, from the dataset's own record),
  re-seeds the order at each pass (``dataset.set_epoch``) and logs
  ``train/epoch``. A pass-denominated budget is not built yet.
- **Exact resume.** A checkpoint holds the model, optimiser, scheduler, gradient
  scaler, every RNG, the objective's generator, the compute ledger and the data
  position. *Train N steps* equals *train k, stop, resume, train N - k* --
  bitwise on the CPU with ``num_workers=0``, which a test holds.
- **A stop request lands on a step boundary.** SIGTERM sets a flag; the loop
  finishes the step in hand, writes ``latest.pt`` and exits 143 -- the same
  contract as every ``riseup.run`` runner.
- **A non-finite loss stops the run** instead of training on it.
- **Validation is a fixed sample** (``reader.ValidationSample``): the same
  windows, read once per run, scored at every evaluation with the same masking
  seed, so successive losses are paired. ``val/loss`` is a mean over
  participants, so everyone counts once.
- **Early stopping ends a run complete.** With ``patience``, that many
  validations in a row without ``val/loss`` improving by more than ``min_delta``
  end the loop with a ``break`` -- never ``SystemExit``, which would leave the run
  resumable and let the next command train past the chosen point.
- **``best.pt`` is the lowest ``val/loss``**, whatever ``min_delta`` is, and its
  weights become the artifact (``pretrain._ship_best``). ``min_delta`` governs
  patience only, so a validation lower than the best by less than ``min_delta``
  is saved without resetting the counter.
- **A trial context watches every optimiser step** (``train/context.py``):
  with one, each step reports ``train/loss`` (and the objective's other
  training scalars, the step's mean over its micro-batches), ``train/lr`` (the
  rate the step applied), ``train/grad_norm`` (before clipping) and
  ``train/windows_per_s``, plus the ``val/...`` scalars at a step that
  validates -- one call per step, ``epoch`` ``None``. Without one (or with the
  null context) nothing is computed for it. Either way the run trains and logs
  exactly as it would without (a test holds it).

Scalars logged here are model-selection devices; no
scientific metric is computed in ``riseup/models``.
"""

from __future__ import annotations

import contextlib
import math
import signal
import time
import typing as t

import torch
from tqdm.auto import tqdm

from riseup.models import objectives
from riseup.models.data.normalise import ChannelTransform
from riseup.models.train import checkpoint
from riseup.models.train import context as trial_context
from riseup.models.train import device as devices
from riseup.models.train.config import TrainConfig
from riseup.models.train.ledger import Ledger
from riseup.models.train.meters import Scalar
from riseup.models.train.meters import ScalarMeter
from riseup.preprocessing.io import paths, run_marker

#: Exit code of a run stopped by SIGTERM: ``run_marker.EXIT_STOPPED``, the runners' (``riseup.run._entry``) too.
EXIT_STOPPED: int = run_marker.EXIT_STOPPED


def _iterate(loader: t.Iterable) -> t.Iterator:
    """``iter(loader)`` without touching the global RNG.

    A ``DataLoader`` draws a base seed from torch's global generator every time
    an iterator is made. A resumed run makes one more iterator than the
    uninterrupted one (the remainder of the interrupted pass), so that draw
    would shift every later dropout mask and break the exact-resume promise.
    The reader seeds its own order, so nothing is lost by putting the state back.
    """
    state = torch.get_rng_state()
    iterator = iter(loader)
    torch.set_rng_state(state)
    return iterator


class NonFiniteLoss(RuntimeError):
    """The loss became NaN or infinite; the run is stopped rather than continued."""


class _Validation(t.Protocol):
    def batches(self) -> t.Iterable[t.Mapping[str, t.Any]]: ...


class Logger(t.Protocol):
    def log_scalars(self, scalars: t.Iterable[Scalar]) -> None: ...
    def mirror(self) -> None: ...
    def close(self, exit_code: int = 0) -> None: ...


class Trainer:
    """Train ``model`` under ``objective``.

    Parameters
    ----------
    model : torch.nn.Module
        Already on ``device``.
    objective
        Anything with ``step(model, batch, transform, *, device, generator) ->
        StepOutput``.
    transform : ChannelTransform
        The fitted input normalisation; saved inside every checkpoint.
    optimiser, scheduler
        Built by the caller from the registries.
    train_loader : DataLoader
        Over a dataset exposing ``set_epoch`` and, for an exact resume,
        ``state_dict``/``load_state_dict``.
    validation : ValidationSample or None
        The fixed validation sample (``reader.ValidationSample``): anything
        whose ``batches()`` yields the same batches every time. ``None`` when
        the run has no validation split.
    config : TrainConfig
    device : torch.device
    precision : str
        Resolved (``fp32``/``bf16``/``fp16``), not ``"auto"``.
    run_dir, filesystem
        Where checkpoints go: a local path, or a bucket URI with its filesystem.
    loggers : sequence of Logger
    extra_state : mapping, optional
        Written into every checkpoint as ``"extra"`` (the data configuration,
        the split description) so a checkpoint is self-describing.
    context : TrialContext, optional
        What each optimiser step reports to (module docstring;
        ``train/context.py``). ``None``: the null context, nothing computed for it.
    """

    def __init__(
        self,
        *,
        model: torch.nn.Module,
        objective: t.Any,
        transform: ChannelTransform,
        optimiser: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        train_loader: t.Iterable,
        validation: "_Validation | None",
        config: TrainConfig,
        device: torch.device,
        precision: str,
        run_dir: paths.StorePath,
        filesystem=None,
        loggers: t.Sequence[Logger] = (),
        extra_state: t.Mapping[str, t.Any] | None = None,
        progress: bool = True,
        context: trial_context.TrialContext | None = None,
    ) -> None:
        self.model = model
        self.objective = objective
        self.transform = transform
        self.optimiser = optimiser
        self.scheduler = scheduler
        self.train_loader = train_loader
        self.validation = validation
        self.config = config
        self.device = device
        self.precision = precision
        self.run_dir = run_dir
        self.filesystem = filesystem
        self.loggers = list(loggers)
        self.extra_state = dict(extra_state or {})
        self.progress = progress
        self.context = trial_context.NullContext(run_dir) if context is None else context
        #: Whether the steps report anything (a null context is handed nothing, and nothing is computed for it).
        self._watched = not trial_context.is_null(self.context)
        #: The step in hand's training scalars for the context, as detached device tensors (one per
        #: micro-batch), moved to the host once, at the step's end (``_step_scalars``); the step's people.
        self._step_values: dict[str, list[torch.Tensor]] = {}
        self._step_people: set[str] = set()

        self.step = 0
        #: The pass over the training data the loop is in: 0 during the first,
        #: so also the number of passes completed. Read from the dataset's own
        #: record (its ``state_dict``) when the loop starts, never kept twice.
        self.epoch = 0
        self.best_val: float | None = None
        #: Where the best validation was: what the artifact ships.
        self.best_step: int | None = None
        self.best_epoch: int | None = None
        #: The loss patience measures improvement against: the last validation
        #: that beat the one before it by more than ``min_delta``. Equal to
        #: ``best_val`` when ``min_delta`` is 0.
        self.patience_ref: float | None = None
        #: Validations in a row without improvement (early stopping).
        self.patience_count = 0
        self.stop_reason: str | None = None
        self.last_val: float | None = None
        self.ledger = Ledger(device, precision)
        self.scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
        # The objective's own randomness (which slots are hidden). On the CPU so
        # one seeded stream serves every device.
        self.generator = torch.Generator().manual_seed(config.seed)
        self._stop_requested = False
        self._compiled = torch.compile(model) if config.compile else model

    # -- state ---------------------------------------------------------------

    def _dataset(self):
        return getattr(self.train_loader, "dataset", None)

    def state_dict(self) -> dict[str, t.Any]:
        dataset = self._dataset()
        return {
            "model": self.model.state_dict(),
            "optimiser": self.optimiser.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "step": self.step,
            "best_val": self.best_val,
            "best_step": self.best_step,
            "best_epoch": self.best_epoch,
            "patience_ref": self.patience_ref,
            "patience_count": self.patience_count,
            "rng": devices.rng_state(),
            "generator": self.generator.get_state(),
            "data": dataset.state_dict() if hasattr(dataset, "state_dict") else None,
            "ledger": self.ledger.state_dict(),
            "transform": self.transform.state_dict(),
            "config": self.config.to_dict(),
            "extra": self.extra_state,
        }

    def load_state_dict(self, state: t.Mapping[str, t.Any]) -> None:
        self.model.load_state_dict(state["model"])
        self.optimiser.load_state_dict(state["optimiser"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.scaler.load_state_dict(state["scaler"])
        self.step = int(state["step"])
        self.best_val = state["best_val"]
        self.best_step = state.get("best_step")
        self.best_epoch = state.get("best_epoch")
        # A checkpoint from before ``patience_ref`` existed kept one value for both.
        self.patience_ref = state.get("patience_ref", self.best_val)
        self.patience_count = int(state.get("patience_count", 0))
        self.generator.set_state(state["generator"])
        self.ledger.load_state_dict(state["ledger"])
        dataset = self._dataset()
        if state.get("data") is not None and hasattr(dataset, "load_state_dict"):
            dataset.load_state_dict(state["data"])
        # Last: restoring the other parts must not disturb the streams.
        devices.load_rng_state(state["rng"])

    def resume(self, name: str = checkpoint.LATEST) -> bool:
        """Continue from the run directory's checkpoint. False when there is none."""
        state = checkpoint.load(self.run_dir, name, filesystem=self.filesystem)
        if state is None:
            return False
        self.load_state_dict(state)
        return True

    def save(self, name: str = checkpoint.LATEST) -> None:
        checkpoint.save(self.state_dict(), self.run_dir, name, filesystem=self.filesystem)
        for logger in self.loggers:
            logger.mirror()

    # -- data ----------------------------------------------------------------

    def _batches(self) -> t.Iterator:
        """Micro-batches for ever, re-seeding the order at each pass over the data."""
        dataset = self._dataset()
        position = dataset.state_dict() if hasattr(dataset, "state_dict") else {"epoch": 0}
        self.epoch = int(position["epoch"])
        # A resumed pass may legitimately be empty: the checkpoint can fall on
        # the last batch of a pass. Only a whole pass with nothing in it is an error.
        partial = any(value for key, value in position.items() if key != "epoch")
        while True:
            produced = False
            for batch in _iterate(self.train_loader):
                produced = True
                yield batch
            if not produced and not partial:
                raise RuntimeError("the training loader produced no batch")
            partial = False
            self.epoch += 1
            if hasattr(dataset, "set_epoch"):
                dataset.set_epoch(self.epoch)

    def _autocast(self):
        dtype = devices.autocast_dtype(self.precision)
        if dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(device_type=self.device.type, dtype=dtype)

    # -- the loop ------------------------------------------------------------

    def _log(self, scalars: list[Scalar]) -> None:
        for logger in self.loggers:
            logger.log_scalars(scalars)

    def _train_step(self, batches: t.Iterator, meter: ScalarMeter) -> None:
        self.model.train()
        if self._watched:
            self._step_values, self._step_people = {}, set()
            self._step_lr = float(self.optimiser.param_groups[0]["lr"])
            self._step_windows = self.ledger.windows
        for _ in range(self.config.grad_accum):
            batch = next(batches)
            with self._autocast():
                output = self.objective.step(
                    self._compiled, batch, self.transform,
                    device=self.device, generator=self.generator,
                )
            if not torch.isfinite(output.loss):
                raise NonFiniteLoss(f"non-finite loss at step {self.step}")
            self.scaler.scale(output.loss / self.config.grad_accum).backward()
            meter.update(output.scalars, batch["participant_id"])
            if self._watched:
                # Kept on the device: no host synchronisation per micro-batch.
                for name, value in output.scalars.items():
                    self._step_values.setdefault(name, []).append(value.detach())
                self._step_people.update(map(str, batch["participant_id"]))
            self.ledger.windows += len(batch["participant_id"])
            self.ledger.scored_entries += int(output.n_scored)

        self.scaler.unscale_(self.optimiser)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(),
            self.config.grad_clip if self.config.grad_clip is not None else float("inf"),
        )
        meter.update({"grad_norm": grad_norm}, ())
        if self._watched:
            self._step_grad_norm = grad_norm.detach()
        self.scaler.step(self.optimiser)
        self.scaler.update()
        self.scheduler.step()
        self.optimiser.zero_grad(set_to_none=True)
        self.step += 1
        self.ledger.steps = self.step

    @torch.no_grad()
    def validate(self) -> list[Scalar]:
        """The objective's scalars over the fixed validation sample.

        ``val/loss`` -- the one scalar that selects anything (``best.pt``, and
        patience) -- is a **mean over participants**: each participant's windows
        are averaged first, then the participants, so everyone counts once
        whatever the length of their recording, and sampling ``k`` windows per
        person or all of them changes the precision, not the meaning.
        It is averaged from the objective's
        per-window error (``objectives.per_window_error``); a window with
        nothing scored is skipped, and a participant with no scored window is
        left out and counted as ``val/participants_unscored``. The other
        scalars are batch means, kept as reading aids.
        """
        if self.validation is None:
            return []
        error = objectives.per_window_error(self.objective)
        self.model.eval()
        meter = ScalarMeter()
        sums: dict[str, float] = {}
        counts: dict[str, int] = {}
        # Re-seeded each time: the same slots are hidden at every validation.
        generator = torch.Generator().manual_seed(self.config.seed + 1)
        for batch in self.validation.batches():
            with self._autocast():
                output = self.objective.step(
                    self._compiled, batch, self.transform, device=self.device, generator=generator
                )
            meter.update(output.scalars, batch["participant_id"])
            if error is None:
                continue
            values = output.per_window[error].detach().float().cpu().tolist()
            for participant, value in zip(map(str, batch["participant_id"]), values):
                sums.setdefault(participant, 0.0)
                counts.setdefault(participant, 0)
                if math.isfinite(value):
                    sums[participant] += value
                    counts[participant] += 1
        if not len(meter):
            return []
        scalars = meter.flush(prefix="val", step=self.step)
        if error is None:
            return scalars
        means = [sums[p] / counts[p] for p in sums if counts[p]]
        scalars = [s for s in scalars if s.name != "val/loss"]
        if means:
            scalars.append(Scalar("val/loss", sum(means) / len(means), self.step, len(means)))
        scalars.append(
            Scalar("val/participants_unscored", float(len(sums) - len(means)), self.step, len(sums))
        )
        return scalars

    def _step_scalars(self, seconds: float) -> list[Scalar]:
        """The step just taken, for the trial context: its training scalars, learning rate, gradient norm, speed.

        Each training scalar is the step's mean over its micro-batches, over
        the participants of the step's windows; the learning rate is the one
        the step applied (read before the schedule moved it); the gradient
        norm is the total before clipping. The micro-batches' values reach the
        host here, once per scalar per step (as ``ScalarMeter`` moves them once
        per interval), and are summed in micro-batch order as Python floats.
        """
        name = trial_context.scalar_name
        n_people = len(self._step_people)
        out = []
        for key, values in self._step_values.items():
            floats = torch.stack([v.reshape(()) for v in values]).tolist()
            out.append(Scalar(name("train", key), sum(floats) / len(floats), self.step, n_people))
        out.append(Scalar(name("train", "lr"), self._step_lr, self.step, None))
        out.append(Scalar(name("train", "grad_norm"), float(self._step_grad_norm), self.step, n_people))
        windows = self.ledger.windows - self._step_windows
        out.append(Scalar(name("train", "windows_per_s"), windows / max(seconds, 1e-9), self.step, None))
        return out

    def _request_stop(self, signum, frame) -> None:  # noqa: ARG002
        self._stop_requested = True

    def fit(self) -> dict[str, t.Any]:
        """Train to ``config.max_steps``. Returns a summary for the manifest."""
        config = self.config
        previous_handler = None
        with contextlib.suppress(ValueError):  # not the main thread: no handler, no stop flag
            previous_handler = signal.signal(signal.SIGTERM, self._request_stop)

        meter = ScalarMeter()
        batches = self._batches()
        self.ledger.start()
        interval_started, interval_windows = self.ledger.elapsed(), self.ledger.windows
        bar = tqdm(
            total=config.max_steps, initial=self.step, desc="train", unit="step",
            disable=not self.progress,
        )
        try:
            while self.step < config.max_steps:
                step_started = time.perf_counter()
                self._train_step(batches, meter)
                step_seconds = time.perf_counter() - step_started
                bar.update(1)
                reported = self._step_scalars(step_seconds) if self._watched else []

                if self.step % config.log_every == 0 or self.step == config.max_steps:
                    scalars = meter.flush(prefix="train", step=self.step)
                    elapsed = self.ledger.elapsed() - interval_started
                    scalars.append(
                        Scalar("train/lr", self.scheduler.get_last_lr()[0], self.step, None)
                    )
                    scalars.append(Scalar("train/epoch", float(self.epoch), self.step, None))
                    scalars.append(
                        Scalar(
                            "train/windows_per_s",
                            (self.ledger.windows - interval_windows) / max(elapsed, 1e-9),
                            self.step,
                            None,
                        )
                    )
                    interval_started, interval_windows = self.ledger.elapsed(), self.ledger.windows
                    self._log(scalars)
                    loss = next((s.value for s in scalars if s.name == "train/loss"), None)
                    if loss is not None:
                        bar.set_postfix(loss=f"{loss:.4f}", val=self.last_val)

                early_stop = False
                if self.step % config.val_every == 0 or self.step == config.max_steps:
                    scalars = self.validate()
                    self._log(scalars)
                    reported += scalars if self._watched else []
                    value = next((s.value for s in scalars if s.name == "val/loss"), None)
                    if value is not None:
                        self.last_val = round(value, 4)
                        # best.pt is the lowest loss; min_delta governs patience only.
                        if self.best_val is None or value < self.best_val:
                            self.best_val = value
                            self.best_step, self.best_epoch = self.step, self.epoch
                            self.save(checkpoint.BEST)
                        if self.patience_ref is None or value < self.patience_ref - config.min_delta:
                            self.patience_ref = value
                            self.patience_count = 0
                        else:
                            self.patience_count += 1
                            early_stop = (
                                config.patience is not None
                                and self.patience_count >= config.patience
                            )

                if self._watched:
                    # One report per optimiser step, after its validation (train/context.py).
                    self.context.report(self.step, reported, epoch=None)

                if self.step % config.checkpoint_every == 0 or self.step == config.max_steps:
                    self.save(checkpoint.LATEST)
                    self.save(checkpoint.step_name(self.step))
                    checkpoint.prune(
                        self.run_dir, keep=config.keep_checkpoints, filesystem=self.filesystem
                    )

                if early_stop:
                    # 🛑 A `break`, never SystemExit: a stopped run is resumable, so
                    # the next identical command would train past the point early
                    # stopping chose. This run ends complete.
                    self.stop_reason = "early_stop"
                    self.save(checkpoint.LATEST)
                    break

                if self._stop_requested:
                    self.save(checkpoint.LATEST)
                    raise SystemExit(EXIT_STOPPED)
            else:
                self.stop_reason = "budget"
        finally:
            bar.close()
            self.ledger.stop()
            if previous_handler is not None:
                signal.signal(signal.SIGTERM, previous_handler)

        return {
            "steps": self.step,
            "epochs_completed": self.epoch,
            "stop_reason": self.stop_reason,
            "best_val_loss": self.best_val,
            "best_step": self.best_step,
            "best_epoch": self.best_epoch,
            "ledger": self.ledger.summary(),
        }
