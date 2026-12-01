"""The run configuration -- a typed dataclass, and the one record of what ran.

A command line may *fill* it; what is written into the
run's manifest is this object, whole. Parts are named by registry key
(``riseup/models/registry.py``) plus a parameter dict, so the manifest records
keys rather than class names that may move.

It deliberately holds **no path and no identifier**: where the data is belongs
to the reader's configuration, and keeping locations out of here is what lets
the whole object be sent to an experiment tracker.
"""

from __future__ import annotations

import dataclasses
import typing as t

PRECISIONS: tuple[str, ...] = ("auto", "fp32", "bf16", "fp16")
DEVICES: tuple[str, ...] = ("auto", "cpu", "mps", "cuda")


@dataclasses.dataclass(frozen=True)
class TrainConfig:
    """Everything that decides how a run trains.

    Attributes
    ----------
    model, objective, optimiser, scheduler : str
        Registry keys.
    model_params, objective_params, optimiser_params, scheduler_params : dict
        Passed to the builders. ``n_channels`` and ``total_steps`` are supplied
        by the caller, not written here.
    max_steps : int
        Optimiser steps. The unit of a run is the step, never the epoch: an
        epoch is not a stable quantity when one run streams two shards and
        another the cohort.
    grad_accum : int
        Micro-batches per optimiser step.
    grad_clip : float or None
        Max gradient norm; ``None`` measures the norm without clipping.
    log_every, val_every, checkpoint_every : int
        In optimiser steps.
    val_shards : int
        How many shards the validation sample reads, spread across shard order
        (``normalise.plan_shards``); ``0`` reads every shard holding a val
        participant. Read **once per run**: the sample is held fixed, so
        successive validation losses are paired and comparable
        (``reader.ValidationSample``).
    val_windows_per_participant : int
        Windows drawn per val participant, without overlapping spans; ``0``
        keeps every window. Precision comes from people, not windows, so the
        default is many people with a few windows each. ``val_shards=0`` with
        this ``0`` scores every window of every val participant. Both defaults
        are **provisional**, pending the frozen split.
    patience : int or None
        Early stopping: end the run after this many **validations** in a row
        without improvement. ``None`` (default) never stops early. Counted in
        validations, not steps or passes, so it means the same on a cohort
        whose pass is hundreds of thousands of steps and on a store whose pass is ten.
    min_delta : float
        What counts as an improvement **for patience**: a ``val/loss`` more
        than ``min_delta`` below the last such improvement, in ``val/loss``
        units. It does not decide ``best.pt``, which is always the lowest
        ``val/loss``.
    keep_checkpoints : int
        How many ``step_*`` checkpoints to keep, beside ``latest`` and ``best``.
    precision : {"auto", "fp32", "bf16", "fp16"}
        ``auto``: bf16 on a CUDA device that has it, fp16 on one that does not,
        fp32 on MPS and CPU.
    device : {"auto", "cpu", "mps", "cuda"}
    compile : bool
        ``torch.compile`` the model. Opt-in.
    deterministic : bool
        Deterministic kernels, at some cost in speed.
    seed : int
        Seeds initialisation, dropout and the objective's masking. The data
        order is seeded by the reader's own configuration.
    """

    model: str
    objective: str
    optimiser: str = "adamw"
    scheduler: str = "warmup_cosine"
    model_params: dict[str, t.Any] = dataclasses.field(default_factory=dict)
    objective_params: dict[str, t.Any] = dataclasses.field(default_factory=dict)
    optimiser_params: dict[str, t.Any] = dataclasses.field(default_factory=dict)
    scheduler_params: dict[str, t.Any] = dataclasses.field(default_factory=dict)
    max_steps: int = 1000
    grad_accum: int = 1
    grad_clip: float | None = 1.0
    log_every: int = 20
    val_every: int = 200
    val_shards: int = 20
    val_windows_per_participant: int = 4
    patience: int | None = None
    min_delta: float = 0.0
    checkpoint_every: int = 200
    keep_checkpoints: int = 2
    precision: str = "auto"
    device: str = "auto"
    compile: bool = False
    deterministic: bool = False
    seed: int = 1234

    def __post_init__(self) -> None:
        if self.precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}, got {self.precision!r}")
        if self.device not in DEVICES:
            raise ValueError(f"device must be one of {DEVICES}, got {self.device!r}")
        for name in ("max_steps", "grad_accum", "log_every", "val_every", "checkpoint_every"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1, got {getattr(self, name)!r}")
        if self.patience is not None and self.patience < 1:
            raise ValueError(f"patience must be at least 1 or None, got {self.patience!r}")
        if self.min_delta < 0:
            raise ValueError(f"min_delta must be non-negative, got {self.min_delta!r}")
        for name in ("val_shards", "val_windows_per_participant"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be 0 (all) or positive, got {getattr(self, name)!r}")
        if self.grad_clip is not None and self.grad_clip <= 0:
            raise ValueError(f"grad_clip must be positive or None, got {self.grad_clip!r}")

    def to_dict(self) -> dict[str, t.Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, values: t.Mapping[str, t.Any]) -> "TrainConfig":
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in values.items() if k in names})
