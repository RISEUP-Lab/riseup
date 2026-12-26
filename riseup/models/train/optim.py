"""Optimiser construction -- parameter groups are a first-class step, not an afterthought.

Three optimisers, each a builder of ``registry.OPTIMISERS`` and each built
through :func:`parameter_groups` (no weight decay on norms, biases and
embeddings; a learning-rate multiplier per name prefix):

- ``adamw`` (:func:`build_adamw`) -- AdamW, weight decay decoupled from the
  gradient step;
- ``adam`` (:func:`build_adam`) -- Adam, weight decay as an L2 penalty added
  to the gradient (torch's ``Adam``);
- ``sgd`` (:func:`build_sgd`) -- stochastic gradient descent with momentum,
  optionally Nesterov's, weight decay as an L2 penalty (torch's ``SGD``).

A builder's own defaults are pre-training's (``riseup.run.pretrain`` sets the
rate and the decay, and leaves the rest at these); a supervised array network
passes every argument from its own parameters (``supervised/base.py``).
``adam`` and ``sgd`` take ``adamw``'s defaults where they share an argument, so
choosing another optimiser changes the optimiser and nothing else.
"""

from __future__ import annotations

import typing as t

import torch
from torch import nn

#: The modules whose parameters take no weight decay; with them, every bias and every other parameter of one dimension
#: (:func:`parameter_groups`). The field's convention, each source for what it covers: biases and normalisation
#: layers are exempt in transformers 5.19.0 (``Trainer.get_decay_parameter_names``: LayerNorm layers, and names
#: holding "bias" or a "norm"), in minGPT (``configure_optimizers`` at commit 37baab71b9ab: biases, LayerNorm and
#: Embedding weights) and in nanoGPT (``configure_optimizers`` at commit 3adf61e154c3: every parameter of fewer than
#: two dimensions); embeddings follow minGPT, where transformers and nanoGPT decay them; any other one-dimensional
#: parameter (a learned token, a scale) follows nanoGPT. PyTorch's optimisers alone decay every parameter given.
#: Embeddings are exempt because the decay shrinks every row of the table at every step, while a row's gradient
#: reaches it only when its input occurs: the rows of inputs seen rarely would fade for being rare, not for being
#: unhelpful.
NO_DECAY_MODULES: tuple[type, ...] = (nn.LayerNorm, nn.Embedding, nn.BatchNorm1d, nn.GroupNorm)


def parameter_groups(
    model: nn.Module,
    *,
    lr: float,
    weight_decay: float,
    lr_multipliers: t.Mapping[str, float] | None = None,
) -> list[dict]:
    """Group parameters by whether they decay and by learning-rate multiplier.

    No weight decay on norms, embeddings, biases and any other 1-d parameter (a
    learned token, a scale). ``lr_multipliers`` maps a parameter-name *prefix*
    to a factor on ``lr`` -- the mechanism behind a separate rate for a
    re-initialised input projection over a kept backbone, and, at 0.0, a frozen
    backbone under a linear probe. The longest matching prefix wins.
    """
    lr_multipliers = dict(lr_multipliers or {})
    no_decay = {
        f"{module_name}.{name}" if module_name else name
        for module_name, module in model.named_modules()
        if isinstance(module, NO_DECAY_MODULES)
        for name, _ in module.named_parameters(recurse=False)
    }
    groups: dict[tuple[bool, float], list] = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        prefixes = [p for p in lr_multipliers if name.startswith(p)]
        multiplier = lr_multipliers[max(prefixes, key=len)] if prefixes else 1.0
        if multiplier == 0.0:
            parameter.requires_grad_(False)
            continue
        decays = name not in no_decay and parameter.ndim > 1
        groups.setdefault((decays, multiplier), []).append(parameter)
    return [
        {
            "params": parameters,
            "weight_decay": weight_decay if decays else 0.0,
            "lr": lr * multiplier,
        }
        for (decays, multiplier), parameters in sorted(groups.items(), key=lambda kv: kv[0])
    ]


def build_adamw(
    model: nn.Module,
    *,
    lr: float = 3e-4,
    weight_decay: float = 0.05,
    betas: tuple[float, float] = (0.9, 0.95),
    lr_multipliers: t.Mapping[str, float] | None = None,
) -> torch.optim.Optimizer:
    """AdamW over :func:`parameter_groups`: ``lr``, decoupled ``weight_decay``, the moment decay rates ``betas``."""
    groups = parameter_groups(
        model, lr=lr, weight_decay=weight_decay, lr_multipliers=lr_multipliers
    )
    return torch.optim.AdamW(groups, lr=lr, betas=tuple(betas))


def build_adam(
    model: nn.Module,
    *,
    lr: float = 3e-4,
    weight_decay: float = 0.05,
    betas: tuple[float, float] = (0.9, 0.95),
    lr_multipliers: t.Mapping[str, float] | None = None,
) -> torch.optim.Optimizer:
    """Adam over :func:`parameter_groups`, as :func:`build_adamw` with weight decay as an L2 penalty.

    Parameters
    ----------
    model : torch.nn.Module
        Whose parameters are optimised.
    lr : float
        The base learning rate (a group's is ``lr`` times its multiplier).
    weight_decay : float
        Added to the gradient as ``weight_decay * parameter`` (torch's ``Adam``),
        on the groups that decay.
    betas : tuple of float
        The first- and second-moment decay rates, each in ``[0, 1)``.
    lr_multipliers : mapping, optional
        As :func:`parameter_groups`.
    """
    groups = parameter_groups(
        model, lr=lr, weight_decay=weight_decay, lr_multipliers=lr_multipliers
    )
    return torch.optim.Adam(groups, lr=lr, betas=tuple(betas))


def build_sgd(
    model: nn.Module,
    *,
    lr: float = 3e-4,
    weight_decay: float = 0.05,
    momentum: float = 0.9,
    nesterov: bool = False,
    lr_multipliers: t.Mapping[str, float] | None = None,
) -> torch.optim.Optimizer:
    """Stochastic gradient descent with momentum over :func:`parameter_groups` (torch's ``SGD``).

    Parameters
    ----------
    model : torch.nn.Module
        Whose parameters are optimised.
    lr : float
        The base learning rate (a group's is ``lr`` times its multiplier).
    weight_decay : float
        Added to the gradient as ``weight_decay * parameter``, on the groups that decay.
    momentum : float
        The momentum factor, at least 0 (0 is plain SGD). Default 0.9, the
        usual setting; torch's own default is 0.
    nesterov : bool
        Nesterov's momentum; torch refuses it without a momentum above 0.
    lr_multipliers : mapping, optional
        As :func:`parameter_groups`.
    """
    groups = parameter_groups(
        model, lr=lr, weight_decay=weight_decay, lr_multipliers=lr_multipliers
    )
    return torch.optim.SGD(groups, lr=lr, momentum=momentum, nesterov=bool(nesterov))
