"""The losses a supervised array network is trained on (``registry.TRAINING_LOSSES``).

The big picture
---------------
A supervised array model (``models/supervised/base.py``) minimises one
**weighted loss**: each row (a unit, or a sequence) contributes its own loss
times its weight, and the sum is divided by a normaliser. The loss a network is
trained on is its ``loss`` parameter, a key of ``registry.TRAINING_LOSSES``,
and the task kinds each serves are ``registry.TRAINING_LOSS_TASK_KINDS``:

| Key | Serves | A row's loss |
|---|---|---|
| ``cross_entropy`` | binary, multiclass | ``-log p``, ``p`` the probability given to the row's own class |
| ``focal`` | binary, multiclass | ``-(1 - p)^gamma * log p`` (Lin et al., 2017) |
| ``mse`` | regression | ``(prediction - target)^2`` |
| ``mae`` | regression | ``|prediction - target|`` |
| ``huber`` | regression | ``e^2 / 2`` within ``delta`` of the target, ``delta * (|e| - delta / 2)`` beyond |

Weighting and normalising
-------------------------
**Every loss is weighted and normalised the same way**:
``sum(w * loss) / normaliser``, the normaliser ``sum(w)`` by default -- the
tuning fold's loss, which early stopping may read -- and the batch size in
training, where the weights are first scaled to mean 1 over the fit rows
(``base.py``'s *Weights*). So per-person weighting keeps its nominal meaning
under every loss: each person's rows weigh the same in total. Under ``focal``
the modulating factor ``(1 - p)^gamma`` then scales each row's contribution by
how badly it is fitted, so a person whose rows are already classified well
counts for less than per-person weighting alone says; ``gamma`` 0 is the
cross-entropy. No class-balancing ``alpha`` is applied (Lin et al.'s
``alpha``-balanced form): what each row weighs is the caller's weights.

The focal loss follows the reference implementation's arithmetic
(``torchvision.ops.sigmoid_focal_loss``, ``alpha`` off): the cross-entropy is
computed from the logits, ``p = exp(-cross-entropy)``, and the factor is not
detached, so its gradient flows. Torchvision is not a dependency, hence the
few lines here.

What a builder is
-----------------
Each registry entry's builder returns the **loss function**,
``fn(outputs, targets, weights, *, normaliser=None) -> tensor``, its own
setting bound (``focal``'s ``gamma``, ``huber``'s ``delta``): what the model
calls on every batch and on the tuning fold. A network's flat parameters
(``focal_gamma``, ``huber_delta``) become those arguments in
``supervised/base.BUILDER_ARGUMENTS``.
"""

from __future__ import annotations

import functools
import math
import typing as t

import torch
from torch import nn

__all__ = [
    "LossFunction",
    "cross_entropy",
    "focal",
    "huber",
    "mae",
    "mse",
    "one_column",
    "weighted_cross_entropy",
    "weighted_focal",
    "weighted_huber",
    "weighted_mae",
    "weighted_mse",
]

#: What a builder returns: ``fn(outputs, targets, weights, *, normaliser=None)``, the weighted loss.
LossFunction = t.Callable[..., torch.Tensor]


def _weighted(per_row: torch.Tensor, weights: torch.Tensor, normaliser: float | torch.Tensor | None) -> torch.Tensor:
    """``sum(w * per_row) / normaliser`` (default ``sum(w)``): the one weighting and normalising of every loss."""
    total = (weights.to(per_row.dtype) * per_row).sum()
    return total / (weights.sum() if normaliser is None else normaliser)


def _class_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Each row's cross-entropy: one logit and a sigmoid for a binary task, one per class and a softmax else."""
    if logits.shape[-1] == 1:
        return nn.functional.binary_cross_entropy_with_logits(logits[:, 0], targets.to(logits.dtype),
                                                              reduction="none")
    return nn.functional.cross_entropy(logits, targets, reduction="none")


def one_column(predictions: torch.Tensor) -> torch.Tensor:
    """A regressor's ``(n, 1)`` network output (or ``(n,)``) as ``(n,)``."""
    if predictions.ndim == 2 and predictions.shape[-1] == 1:
        return predictions[:, 0]
    if predictions.ndim != 1:
        raise ValueError(f"a regressor's predictions are (n, 1) or (n,), got shape {tuple(predictions.shape)}")
    return predictions


def weighted_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor,
    *,
    normaliser: float | torch.Tensor | None = None,
) -> torch.Tensor:
    """``sum(w * cross-entropy) / normaliser`` (default ``sum(w)``).

    Parameters
    ----------
    logits : torch.Tensor
        ``(n, 1)`` for a binary task (the positive class's logit, class index 1),
        ``(n, K)`` for ``K`` classes.
    targets : torch.Tensor
        ``(n,)`` integer class indices.
    weights : torch.Tensor
        ``(n,)`` non-negative.
    normaliser : float or tensor, optional
        What the weighted sum is divided by.
    """
    return _weighted(_class_cross_entropy(logits, targets), weights, normaliser)


def weighted_focal(
    logits: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor,
    *,
    gamma: float,
    normaliser: float | torch.Tensor | None = None,
) -> torch.Tensor:
    """``sum(w * (1 - p)^gamma * cross-entropy) / normaliser``, weighted as :func:`weighted_cross_entropy` is.

    ``p = exp(-cross-entropy)`` is the probability the network gives each row's
    own class (module docstring). The factor ``(1 - p)^gamma`` scales each
    row's contribution by its difficulty: a row fitted well (``p`` near 1)
    contributes little. ``gamma`` 0 is :func:`weighted_cross_entropy` exactly.

    Parameters
    ----------
    logits, targets, weights, normaliser
        As :func:`weighted_cross_entropy`.
    gamma : float
        The focusing parameter, at least 0 (Lin et al., 2017, use 2).
    """
    cross_entropy_ = _class_cross_entropy(logits, targets)
    p = torch.exp(-cross_entropy_)
    return _weighted((1 - p) ** gamma * cross_entropy_, weights, normaliser)


def weighted_mse(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor,
    *,
    normaliser: float | torch.Tensor | None = None,
) -> torch.Tensor:
    """``sum(w * (prediction - target)^2) / normaliser`` (default ``sum(w)``), weighted as the cross-entropy is.

    Parameters
    ----------
    predictions : torch.Tensor
        ``(n, 1)`` (the network's one output) or ``(n,)``.
    targets : torch.Tensor
        ``(n,)`` numbers, on the predictions' scale (a regressor's standardised target).
    weights : torch.Tensor
        ``(n,)`` non-negative.
    normaliser : float or tensor, optional
        What the weighted sum is divided by.
    """
    predictions = one_column(predictions)
    per_row = nn.functional.mse_loss(predictions, targets.to(predictions.dtype), reduction="none")
    return _weighted(per_row, weights, normaliser)


def weighted_mae(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor,
    *,
    normaliser: float | torch.Tensor | None = None,
) -> torch.Tensor:
    """``sum(w * |prediction - target|) / normaliser`` (default ``sum(w)``), weighted as the others.

    The absolute error: a large error pulls the fit in proportion to its size,
    not its square. Parameters as :func:`weighted_mse`.
    """
    predictions = one_column(predictions)
    per_row = nn.functional.l1_loss(predictions, targets.to(predictions.dtype), reduction="none")
    return _weighted(per_row, weights, normaliser)


def weighted_huber(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor,
    *,
    delta: float,
    normaliser: float | torch.Tensor | None = None,
) -> torch.Tensor:
    """``sum(w * huber_delta(prediction - target)) / normaliser`` (default ``sum(w)``), weighted as the others.

    Huber's loss of an error ``e``: ``e^2 / 2`` where ``|e| <= delta``, else
    ``delta * (|e| - delta / 2)`` (``torch.nn.functional.huber_loss``): the
    squared error near the target, the absolute error beyond ``delta``, so a
    few large errors pull the fit less than under :func:`weighted_mse`.

    Parameters
    ----------
    predictions, targets, weights, normaliser
        As :func:`weighted_mse`.
    delta : float
        Where the loss turns linear, on the targets' scale (a regressor's SD units).
    """
    predictions = one_column(predictions)
    per_row = nn.functional.huber_loss(predictions, targets.to(predictions.dtype), reduction="none", delta=delta)
    return _weighted(per_row, weights, normaliser)


def _finite_number(name: str, value: t.Any, *, low: float, low_open: bool) -> float:
    if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
            or value < low or (low_open and value == low)):
        bound = f"above {low:g}" if low_open else f"at least {low:g}"
        raise ValueError(f"{name} must be a number {bound}, got {value!r}")
    return float(value)


# --- the builders (registry.TRAINING_LOSSES): each returns its loss function ------------------------


def cross_entropy() -> LossFunction:
    """The weighted cross-entropy (:func:`weighted_cross_entropy`)."""
    return weighted_cross_entropy


def focal(*, gamma: float) -> LossFunction:
    """The weighted focal loss with focusing parameter ``gamma`` (:func:`weighted_focal`); ``gamma`` at least 0."""
    return functools.partial(weighted_focal, gamma=_finite_number("focal's gamma", gamma, low=0.0, low_open=False))


def mse() -> LossFunction:
    """The weighted squared error (:func:`weighted_mse`)."""
    return weighted_mse


def mae() -> LossFunction:
    """The weighted absolute error (:func:`weighted_mae`)."""
    return weighted_mae


def huber(*, delta: float) -> LossFunction:
    """The weighted Huber loss turning linear at ``delta`` (:func:`weighted_huber`); ``delta`` above 0."""
    return functools.partial(weighted_huber, delta=_finite_number("huber's delta", delta, low=0.0, low_open=True))
