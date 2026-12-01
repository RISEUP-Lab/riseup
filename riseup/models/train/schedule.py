"""Learning-rate schedules: by optimiser step (``registry.SCHEDULERS``) or by epoch (``registry.EPOCH_SCHEDULERS``).

**By optimiser step** -- :func:`warmup_cosine` and :func:`constant`, a
multiplier on each group's own rate, advanced after every optimiser step over
``total_steps``. Pre-training's ``--scheduler`` chooses among these, and a
supervised array network may too (``total_steps`` = its ``max_epochs`` times
its batches per epoch).

**By epoch** -- :func:`step_decay` and :func:`plateau`, advanced once after
each epoch; a supervised array network's only (``supervised/base.py``), never
offered to pre-training, whose loop counts steps, not epochs.
:func:`plateau` reads the score early stopping reads, so it is given that
score's direction and needs a tuning fold (``registry.SCORE_SCHEDULERS``).
"""

from __future__ import annotations

import math

import torch
from torch.optim.lr_scheduler import LambdaLR, ReduceLROnPlateau, StepLR


def _warmup(step: int, warmup_steps: int) -> float:
    return (step + 1) / max(warmup_steps, 1)


def warmup_cosine(
    optimiser: torch.optim.Optimizer,
    *,
    total_steps: int,
    warmup_fraction: float = 0.05,
    final_fraction: float = 0.0,
) -> LambdaLR:
    """Linear warmup over ``warmup_fraction`` of the run, then cosine decay to ``final_fraction``."""
    warmup_steps = int(round(total_steps * warmup_fraction))

    def factor(step: int) -> float:
        if step < warmup_steps:
            return _warmup(step, warmup_steps)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
        return final_fraction + (1.0 - final_fraction) * cosine

    return LambdaLR(optimiser, factor)


def constant(
    optimiser: torch.optim.Optimizer, *, total_steps: int, warmup_fraction: float = 0.0
) -> LambdaLR:
    """Linear warmup, then the base rate."""
    warmup_steps = int(round(total_steps * warmup_fraction))
    return LambdaLR(
        optimiser, lambda step: _warmup(step, warmup_steps) if step < warmup_steps else 1.0
    )


def step_decay(optimiser: torch.optim.Optimizer, *, step_epochs: int, gamma: float) -> StepLR:
    """Multiply the rate by ``gamma`` every ``step_epochs`` epochs (torch's ``StepLR``), stepped once per epoch.

    Epoch ``e`` (counted from 1) trains at ``lr * gamma ** ((e - 1) // step_epochs)``.

    Parameters
    ----------
    optimiser : torch.optim.Optimizer
        Whose groups' rates it moves.
    step_epochs : int
        Epochs between two decays, at least 1 (``StepLR``'s ``step_size``).
    gamma : float
        The factor of each decay, above 0.
    """
    if isinstance(step_epochs, bool) or not isinstance(step_epochs, int) or step_epochs < 1:
        raise ValueError(f"step_epochs must be a whole number of at least 1, got {step_epochs!r}")
    if isinstance(gamma, bool) or not isinstance(gamma, (int, float)) or not math.isfinite(gamma) or gamma <= 0:
        raise ValueError(f"gamma must be a number above 0, got {gamma!r}")
    return StepLR(optimiser, step_size=step_epochs, gamma=float(gamma))


def plateau(optimiser: torch.optim.Optimizer, *, greater_is_better: bool, factor: float,
            patience: int) -> ReduceLROnPlateau:
    """Multiply the rate by ``factor`` when the epoch's score has not improved for ``patience`` epochs.

    Torch's ``ReduceLROnPlateau``, stepped once per epoch with the score early
    stopping reads (the selection metric, or the weighted validation loss);
    its other settings are torch's defaults (a relative ``threshold`` of
    ``1e-4``, no ``cooldown``, a ``min_lr`` of 0). A score that is not a number
    never counts as an improvement.

    Parameters
    ----------
    optimiser : torch.optim.Optimizer
        Whose groups' rates it moves.
    greater_is_better : bool
        The score's direction, supplied by the loop (``mode`` ``"max"`` or ``"min"``).
    factor : float
        The factor of each reduction, in ``(0, 1)`` (torch refuses 1 and above).
    patience : int
        Epochs without improvement before a reduction, at least 0.
    """
    if isinstance(patience, bool) or not isinstance(patience, int) or patience < 0:
        raise ValueError(f"patience must be a whole number of at least 0, got {patience!r}")
    if isinstance(factor, bool) or not isinstance(factor, (int, float)) or not 0 < factor < 1:
        raise ValueError(f"factor must be a number in (0, 1), got {factor!r}")
    return ReduceLROnPlateau(optimiser, mode="max" if greater_is_better else "min", factor=float(factor),
                             patience=patience)
