"""The fitting loop every supervised array model shares, behind a scikit-learn-like interface.

The big picture
---------------
A **supervised array model** learns a unit's target from its hourly arrays
(``models/data/arrays``): a **classifier** tells classes apart (``case`` /
``control``), a **regressor** predicts a number (a rating-scale total). One call
of ``fit`` is one **round** of an experiment: it is given the fit folds' arrays
and targets, optionally the **tuning fold**'s (a held-out fold it may use to
decide when to stop), and it keeps the best state in memory. A classifier's
:meth:`SupervisedArrayModel.predict_proba` then gives probabilities, a
regressor's :meth:`SupervisedArrayRegressor.predict` numbers in the target's
units. The loop writes **no file**: a model is written only when it is **kept**,
by ``models/io/artifacts.py`` as
safetensors beside a JSON spec, from ``kept_state`` and the network's
``state_dict``, and read back by ``restore``.

Three classes: :class:`ArrayModelBase` holds the input shape, the training
settings and the loop; :class:`SupervisedArrayModel` (the classifier) and
:class:`SupervisedArrayRegressor` (the regressor) each say what the network is
trained on and what a prediction is. The loop is one function
(:meth:`ArrayModelBase._train`), so a classifier and a regressor run the same
operations, draws and batches in the same order.

The loop, in plain words
------------------------
1. Seed everything (``train/device.seed_everything``), build the network -- the
   model's encoder and one linear **head** (``networks.Classifier``) with one
   output per class (one for a binary task) or one output for a regressor --
   and move it to the device (``cpu``/``mps``/``cuda``,
   ``train/device.resolve_device``).
2. Each epoch -- one pass over the fit rows in a seeded random order, in
   batches -- minimise the model's **weighted loss** (its ``loss``, a key of
   ``registry.TRAINING_LOSSES``) with its **optimiser** (``optimiser``, a key of
   ``registry.OPTIMISERS``), the gradients clipped to :data:`MAX_GRAD_NORM`,
   the rate moved by its **scheduler** (*The training menus* below). A
   classifier's loss is a loss of classes -- the weighted cross-entropy by
   default, or the focal loss; binary tasks use one logit and a sigmoid,
   multiclass tasks one logit per class and a softmax. A regressor's is a loss
   of values -- the squared error by default, the absolute error or Huber's --
   of its **standardised target** (*Regression* below).
3. After each epoch, with a tuning fold: score it. The score is the caller's
   **selection** callable when given (e.g. person-level AUROC, or a
   regression's MAE, from ``riseup.analysis.selection``), else the **weighted
   validation loss**. The state with the best score is copied aside; training
   stops once ``patience`` epochs pass without improvement, or at
   ``max_epochs``. A score that is not finite is never an improvement, the
   first epoch's included; a fit no epoch of which scored finite has no epoch
   count to choose and fails as a trial (``search.TrialFailed``,
   :data:`NO_FINITE_SCORE`), so it is not chosen. Without a tuning fold it
   runs ``max_epochs`` epochs and keeps the last state.

The training menus
------------------
Every setting is a flat parameter of
the model, **its default today's behaviour**: AdamW with betas
:data:`ADAMW_BETAS`, a constant rate, the cross-entropy or the squared error.

- **The optimiser** (``optimiser``): ``adamw`` (``beta1``, ``beta2``),
  ``adam`` (the same two) or ``sgd`` (``momentum``, ``nesterov``), each with
  ``lr`` and ``weight_decay`` (``train/optim.py``).
- **The scheduler** (``scheduler``), by optimiser step -- ``constant``
  (``warmup_fraction``) and ``warmup_cosine`` (``warmup_fraction``,
  ``final_fraction``), from ``registry.SCHEDULERS``, over ``max_epochs`` times
  the batches per epoch -- or by epoch -- ``step`` (``step_epochs``,
  ``gamma``) and ``plateau`` (``plateau_factor``, ``plateau_patience``), from
  ``registry.EPOCH_SCHEDULERS``. ``plateau`` lowers the rate on the score
  early stopping reads, so it needs a tuning fold.
- **The loss** (``loss``): ``cross_entropy`` or ``focal`` (``focal_gamma``)
  for a classifier, ``mse``, ``mae`` or ``huber`` (``huber_delta``) for a
  regressor (``train/losses.py``), each weighted and normalised as *Weights*
  below says.

How each flat setting becomes a builder's argument is :data:`BUILDER_ARGUMENTS`.
Which choice reads which setting is the domain's (``models/domains.py``,
``read_when``), which refuses a setting the user set that its choice ignores.

**A refit replays its select round's rates.** A fit with no tuning fold that
stands for a chosen setting -- the refit on fit and select data together, for
the chosen number of epochs (``models/fit.py``) -- is given the select round's
learning rates (``rates``: per epoch, the rate of each of its optimiser steps)
and replays them instead of running its own schedule: epoch ``e``'s step
``k`` of ``n`` takes ``rates[e - 1][floor(k * m / n)]``, ``m`` the select
round's steps that epoch -- the rate the select round had at the same fraction
of the same epoch. So a rate that was constant over an epoch (``constant``
past its warm-up, ``step``, ``plateau``) is replayed exactly, and a warm-up or
a cosine keeps its shape, though the refit has more rows and stops earlier
than ``max_epochs``.
The
trajectory was set on selection data, so replaying it chooses on nothing else.
:meth:`ArrayModelBase.scheduled_rates` gives the rates of a schedule that reads
no score without fitting anything.

Regression
----------
A regressor is trained on the **standardised target**: ``(y - mean) / sd``,
the mean and the standard deviation (``ddof=0``, unweighted) of the fit rows'
targets, the SD taken as 1 where it is 0 or not finite
(:func:`target_standardisation`).
Why: an untrained head starts near 0, and a target on a 0--50 scale would
make the first epochs a search for its mean; standardising changes nothing in
what is predicted, since every prediction is returned in the target's units
(``prediction * sd + mean``). The two numbers are recorded in the fit record
and the kept state. Its loss (``loss``) is ``"mse"`` (``losses.weighted_mse``, the
default), ``"huber"`` (``losses.weighted_huber``, quadratic within
``huber_delta`` of the target and linear beyond it, ``huber_delta`` in SD units
of the target), or ``"mae"`` (``losses.weighted_mae``, the absolute error),
each weighted and normalised exactly as ``losses.weighted_cross_entropy`` is;
the tuning fold's loss is computed in SD units too, with the fit rows'
standardisation.

What a fit reports
------------------
With a trial context (``train/context.py``; ``context=`` of :meth:`SupervisedArrayModel.fit`),
the loop reports **once per epoch**, after the epoch's tuning-fold score, one
call holding:

- per optimiser step of the epoch, at that step: ``train/loss`` (the batch's
  weighted loss as minimised), ``train/lr`` (the rate applied),
  ``train/grad_norm`` (the total norm before clipping) and
  ``train/rows_per_s``;
- at the epoch's last step, per set the round holds -- ``fit``, and
  ``select`` with a tuning fold -- the weighted loss of the model as it stands
  (in evaluation mode, the tuning fold's the same number early stopping reads)
  and every tracked metric, computed by the set's scorer (:class:`Watched`),
  which ``riseup.experiments`` lends: ``riseup/models`` computes no metric.

Steps count from 1 over the whole fit, epochs from 1. Scoring the fit rows is
one more forward pass per epoch, in evaluation mode and without gradients, so
it changes no weight and draws nothing at random; it is made only for a
context that records (``context.is_null``), so a fit without one costs what it
did before.

Weights
-------
``sample_weight`` is one non-negative weight per row; the caller makes each
person's rows sum to the same total. The loss over
a set of rows is ``sum(w * loss) / sum(w)``, under every loss
(``train/losses.py``); in training the weights are first scaled to mean 1 over
the fit rows, and a batch's loss is ``sum(w * loss) / batch size``, so an epoch
minimises the weighted loss of the fit rows whatever the batch composition.
Under ``focal`` each row's loss is further scaled by its difficulty, so a person
whose rows are fitted well counts for less than the weights alone say. A
regressor's standardisation is unweighted: it rescales the target, it does not
weigh anyone.
"""

from __future__ import annotations

import copy
import dataclasses
import inspect
import math
import time
import typing as t

import numpy as np
import torch
from torch import nn
from tqdm.auto import tqdm

from riseup.models import registry
from riseup.models.train import context as trial_context
from riseup.models.train import device as train_device
from riseup.models.train.losses import one_column
from riseup.models.train.meters import Scalar

__all__ = [
    "ADAMW_BETAS",
    "BUILDER_ARGUMENTS",
    "LEVELS",
    "MAX_GRAD_NORM",
    "NO_FINITE_SCORE",
    "VALIDATION_LOSS_NAME",
    "ArrayModelBase",
    "Selection",
    "SupervisedArrayModel",
    "SupervisedArrayRegressor",
    "TuneSet",
    "Watched",
    "as_selection",
    "target_standardisation",
]

#: The two levels a model scores at; the same vocabulary as ``models/data/arrays.LEVELS``.
LEVELS: tuple[str, ...] = ("unit", "sequence")

#: Gradients are clipped to this norm at every step. Fixed, not a parameter:
#: a guard against an LSTM's occasional exploding step, not a tuning knob.
MAX_GRAD_NORM: float = 1.0

#: Adam's and AdamW's moment decay rates by default (``beta1``, ``beta2``): torch's
#: defaults, the usual choice for a small supervised network (the pre-training
#: engine uses (0.9, 0.95)).
ADAMW_BETAS: tuple[float, float] = (0.9, 0.999)

#: How a network's flat settings become each part's builder arguments, by the part's kind
#: (``"optimiser"``, ``"scheduler"``, ``"loss"``) and key: the arguments beyond what the loop
#: supplies (an optimiser's ``model``, a scheduler's ``optimiser`` and ``total_steps``, a
#: plateau's ``greater_is_better``). The settings each reads are the ones the domain says
#: its key reads (``models/domains.py``, ``read_when``; a test holds the two alike), and the
#: names each gives are its registry entry's ``params``. Adding a part is one line here.
BUILDER_ARGUMENTS: dict[str, dict[str, t.Callable[["ArrayModelBase"], dict[str, t.Any]]]] = {
    "optimiser": {
        "adamw": lambda m: {"lr": m.lr, "weight_decay": m.weight_decay, "betas": (m.beta1, m.beta2)},
        "adam": lambda m: {"lr": m.lr, "weight_decay": m.weight_decay, "betas": (m.beta1, m.beta2)},
        "sgd": lambda m: {"lr": m.lr, "weight_decay": m.weight_decay, "momentum": m.momentum,
                          "nesterov": m.nesterov},
    },
    "scheduler": {
        "constant": lambda m: {"warmup_fraction": m.warmup_fraction},
        "warmup_cosine": lambda m: {"warmup_fraction": m.warmup_fraction, "final_fraction": m.final_fraction},
        "step": lambda m: {"step_epochs": m.step_epochs, "gamma": m.gamma},
        "plateau": lambda m: {"factor": m.plateau_factor, "patience": m.plateau_patience},
    },
    "loss": {
        "cross_entropy": lambda m: {},
        "focal": lambda m: {"gamma": m.focal_gamma},
        "mse": lambda m: {},
        "mae": lambda m: {},
        "huber": lambda m: {"delta": m.huber_delta},
    },
}

#: Why a fit stopped early on a tuning fold fails when no epoch scored finite there (``search.TrialFailed``):
#: ``name``, the score (``Selection.name``, or the validation loss), and ``n``, the epochs run. No epoch count can be
#: chosen on such a fold, and a model that cannot be scored on its selection data is not chosen.
NO_FINITE_SCORE: str = ("no epoch could be scored on the tuning data: its {name} was not finite in any of its {n} "
                        "epoch(s), so no epoch count can be chosen")

#: :data:`NO_FINITE_SCORE`'s ``name`` when the tuning fold's weighted loss chooses (no ``selection``).
VALIDATION_LOSS_NAME: str = "validation loss"

_DIRECTIONS = {"max": True, "min": False}


@dataclasses.dataclass(frozen=True)
class Selection:
    """How a tuning fold is scored: a callable and which way is better.

    Attributes
    ----------
    score : callable
        ``score(y_true, y_score) -> float``. ``y_true`` is the tuning fold's
        targets exactly as passed in ``tune``; ``y_score`` is a classifier's
        :meth:`SupervisedArrayModel.predict_proba` of the tuning fold,
        ``(n, n_classes)`` in ``classes_`` order, or a regressor's
        :meth:`SupervisedArrayRegressor.predict`, ``(n,)`` in the target's
        units. A NaN score never counts as an improvement.
    greater_is_better : bool
    name : str
        For the fit history.
    """

    score: t.Callable[[np.ndarray, np.ndarray], float]
    greater_is_better: bool
    name: str = "selection"


def as_selection(selection: t.Any) -> Selection | None:
    """``None``, a :class:`Selection`, or a ``(callable, "max" | "min")`` pair -> :class:`Selection` or ``None``."""
    if selection is None or isinstance(selection, Selection):
        return selection
    if isinstance(selection, tuple) and len(selection) == 2 and callable(selection[0]):
        direction = selection[1]
        if direction not in _DIRECTIONS:
            raise ValueError(f"a selection's direction is 'max' or 'min', got {direction!r}")
        return Selection(score=selection[0], greater_is_better=_DIRECTIONS[direction],
                         name=getattr(selection[0], "__name__", "selection"))
    raise TypeError("selection must be None, a Selection, or a (callable, 'max' | 'min') pair")


@dataclasses.dataclass(frozen=True, eq=False)
class TuneSet:
    """A tuning fold: its arrays, its targets, optionally its weights.

    ``unit_mask`` and ``day_offset`` are the sequence level's, as
    ``ArrayInputs.model_inputs()`` gives them.
    """

    values: np.ndarray
    mask: np.ndarray
    y: np.ndarray
    sample_weight: np.ndarray | None = None
    unit_mask: np.ndarray | None = None
    day_offset: np.ndarray | None = None

    @classmethod
    def from_inputs(cls, inputs: t.Any, y: t.Sequence, sample_weight: t.Sequence[float] | None = None) -> "TuneSet":
        """From an ``arrays.ArrayInputs``."""
        return cls(y=np.asarray(y), sample_weight=None if sample_weight is None else np.asarray(sample_weight),
                   **inputs.model_inputs())


@dataclasses.dataclass(frozen=True, eq=False)
class Watched:
    """One set a fit reports on per epoch (module docstring, *What a fit reports*).

    Attributes
    ----------
    participant_ids : numpy.ndarray
        One participant id per row of the set, in its row order: whom each
        reported number is a statistic of (``meters.Scalar.n_participants``).
    score : callable, optional
        ``score(y_true, y_score) -> {name: value}``: the tracked metrics on the
        set, ``y_score`` the model's predictions of its rows as
        :class:`Selection` describes them. Lent by ``riseup.experiments``
        (``models.fit``); ``None`` reports the loss alone.
    """

    participant_ids: np.ndarray
    score: t.Callable[[np.ndarray, np.ndarray], t.Mapping[str, float]] | None = None

    def n_participants(self, rows: np.ndarray | None = None) -> int:
        """The distinct people among all the set's rows, or among ``rows`` (positions)."""
        ids = self.participant_ids if rows is None else np.asarray(self.participant_ids)[rows]
        return int(len(set(map(str, ids))))


def _as_tune(tune: t.Any) -> TuneSet | None:
    if tune is None or isinstance(tune, TuneSet):
        return tune
    if isinstance(tune, t.Mapping):
        return TuneSet(**tune)
    if isinstance(tune, tuple) and len(tune) in (3, 4):
        return TuneSet(*tune)
    raise TypeError("tune must be None, a TuneSet, a mapping of its fields, or (values, mask, y[, sample_weight])")


def target_standardisation(y: np.ndarray) -> tuple[float, float]:
    """A regressor's target standardisation: the fit rows' mean and standard deviation (module docstring).

    ``ddof=0`` and unweighted: it
    rescales the target and weighs no one. The SD is 1.0 where it is 0 (every
    target equal) or not finite, so standardising never divides by nothing.
    """
    y = np.asarray(y, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):  # an SD that overflows is the not-finite case below
        mean = float(np.mean(y))
        sd = float(np.std(y, ddof=0))
    if not math.isfinite(sd) or sd == 0.0:
        sd = 1.0
    return mean, sd


def _probabilities(logits: torch.Tensor) -> torch.Tensor:
    if logits.shape[-1] == 1:
        positive = torch.sigmoid(logits[:, 0])
        return torch.stack([1 - positive, positive], dim=-1)
    return torch.softmax(logits, dim=-1)


@dataclasses.dataclass(frozen=True, eq=False)
class _Fold:
    """A set the loop trains on or scores: its arrays, its encoded targets, its weights, its targets as given."""

    arrays: tuple
    targets: np.ndarray
    weights: np.ndarray
    y: np.ndarray


def _number(name: str, value: t.Any, *, low: float, high: float | None = None, low_open: bool = False,
            high_open: bool = False) -> float:
    """``value`` as a float when it is a finite number in its range (a bool is none), else a ValueError naming it."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    below = value < low or (low_open and value == low)
    above = high is not None and (value > high or (high_open and value == high))
    if below or above:
        left, right = "(" if low_open else "[", ")" if high_open or high is None else "]"
        raise ValueError(f"{name} must lie in {left}{low:g}, {'inf' if high is None else f'{high:g}'}{right}, "
                         f"got {value!r}")
    return float(value)


def _whole(name: str, value: t.Any, *, low: int) -> int:
    """``value`` as an int when it is a whole number of at least ``low`` (a bool is none), else a ValueError."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < low:
        raise ValueError(f"{name} must be a whole number of at least {low}, got {value!r}")
    return int(value)


def _part(kind: str, key: t.Any, keys: t.Iterable[str]) -> str:
    """A part's key (``optimiser``, ``scheduler``, ``loss``) when the registries and :data:`BUILDER_ARGUMENTS` both
    know it, else a ValueError listing those that are offered."""
    offered = sorted(set(keys) & set(BUILDER_ARGUMENTS[kind]))
    if key not in offered:
        raise ValueError(f"{kind} must be one of {offered}, got {key!r}")
    return str(key)


class _Rates:
    """How a fit's learning rate moves (module docstring, *The training menus*): the setting's own schedule, or a
    select round's rates replayed.

    The loop calls :meth:`before_step` before each optimiser step (a replay sets
    the step's rate), :meth:`after_step` after it (a per-step schedule advances)
    and :meth:`after_epoch` after each epoch's score (a per-epoch schedule
    advances, :data:`registry.SCORE_SCHEDULERS` on the score).
    """

    def __init__(self, model: "ArrayModelBase", optimiser: torch.optim.Optimizer, *, n_batches: int,
                 max_epochs: int, greater_is_better: bool, rates: t.Sequence[t.Sequence[float]] | None) -> None:
        self.optimiser = optimiser
        self.n_batches = int(n_batches)
        self.rates = rates
        self.per_step: t.Any = None
        self.per_epoch: t.Any = None
        self.reads_score = False
        if rates is not None:
            return
        key = model.scheduler
        arguments = BUILDER_ARGUMENTS["scheduler"][key](model)
        if key in registry.SCHEDULERS.keys():
            self.per_step = registry.SCHEDULERS.build(key, optimiser=optimiser, total_steps=max_epochs * self.n_batches,
                                                      **arguments)
            return
        self.reads_score = key in registry.SCORE_SCHEDULERS
        if self.reads_score:
            arguments["greater_is_better"] = bool(greater_is_better)
        self.per_epoch = registry.EPOCH_SCHEDULERS.build(key, optimiser=optimiser, **arguments)

    def before_step(self, epoch: int, batch: int) -> None:
        """A replay: epoch ``epoch``'s step ``batch`` (from 0) of ``n_batches`` takes the select round's rate at the
        same fraction of the same epoch, every group alike."""
        if self.rates is None:
            return
        row = self.rates[epoch - 1]
        rate = float(row[batch * len(row) // self.n_batches])
        for group in self.optimiser.param_groups:
            group["lr"] = rate

    def after_step(self) -> None:
        if self.per_step is not None:
            self.per_step.step()

    def after_epoch(self, score: float | None) -> None:
        if self.per_epoch is None:
            return
        if self.reads_score:
            self.per_epoch.step(score)
        else:
            self.per_epoch.step()


def _check_rates(rates: t.Any, max_epochs: int) -> list[list[float]]:
    """Replayed rates as lists of floats: one non-empty row of finite, non-negative rates per epoch to be fitted."""
    rows = [list(map(float, row)) for row in rates]
    if len(rows) < max_epochs:
        raise ValueError(f"rates hold {len(rows)} epoch(s), and the fit runs {max_epochs}")
    for epoch, row in enumerate(rows, start=1):
        if not row or not all(math.isfinite(r) and r >= 0 for r in row):
            raise ValueError(f"rates of epoch {epoch} must be one or more finite, non-negative numbers")
    return rows


class ArrayModelBase:
    """The input shape, the training settings and the fitting loop every supervised array model shares.

    Not registered itself: :class:`SupervisedArrayModel` (a classifier) and
    :class:`SupervisedArrayRegressor` (a regressor) say what the network is
    trained on (:meth:`_loss`) and what a prediction is (:meth:`_scores`), and
    a model of ``models.py`` adds its network (:meth:`_encoder`) and its sizes.
    A subclass sets :attr:`level`; its ``__init__`` lists the input shape and
    every size it takes explicitly, and passes the training settings on as
    ``**training``. Its signature, as ``inspect`` reads it, is then its own
    parameters followed by every training setting of the class above it, with
    that class's default (:meth:`__init_subclass__`): ``registry.Entry.params``
    is held against that signature, ``fit.resolve_params`` reads its defaults,
    and :meth:`get_params` its names, so each training setting's default is
    written once, here or in the classifier's or the regressor's ``__init__``.
    A subclass that changes a default (a sequence model's ``batch_size``) names
    the setting in its own signature.

    Parameters
    ----------
    n_channels, epochs_per_day, window_len : int
        The input shape (``registry.INPUT_SHAPE_KWARGS``).
    lr : float
        The optimiser's base learning rate.
    weight_decay : float
        Weight decay: decoupled under ``adamw``, an L2 penalty under ``adam`` and ``sgd``.
    batch_size : int
        Rows per optimiser step, in fitting and in prediction.
    patience : int
        Epochs without improvement on the tuning fold before stopping.
    optimiser : {"adamw", "adam", "sgd"}
        A key of ``registry.OPTIMISERS`` (module docstring, *The training menus*).
    beta1, beta2 : float
        Adam's and AdamW's moment decay rates, each in ``[0, 1)``; default :data:`ADAMW_BETAS`.
    momentum : float
        SGD's momentum, at least 0.
    nesterov : bool
        Nesterov's momentum under SGD; refused without a momentum above 0.
    scheduler : {"constant", "warmup_cosine", "step", "plateau"}
        A key of ``registry.SCHEDULERS`` (by optimiser step) or ``registry.EPOCH_SCHEDULERS`` (by epoch).
    warmup_fraction : float
        ``constant``'s and ``warmup_cosine``'s share of the run's steps spent warming up, in ``[0, 1]``.
    final_fraction : float
        ``warmup_cosine``'s final rate as a share of ``lr``, in ``[0, 1]``.
    step_epochs : int
        ``step``'s epochs between two decays, at least 1.
    gamma : float
        ``step``'s factor per decay, above 0.
    plateau_factor : float
        ``plateau``'s factor per reduction, in ``(0, 1)``.
    plateau_patience : int
        ``plateau``'s epochs without improvement before a reduction, at least 0.

    Attributes (after ``fit``)
    --------------------------
    network_ : torch.nn.Module
        The fitted network, in its best state, on ``device_``.
    history_ : list of dict
        Per epoch: ``epoch``, ``train_loss``, ``tune_loss``, ``tune_score``.
    best_epoch_, n_epochs_ : int
        The epoch whose state was kept (1-based), and how many ran.
    stopped_early_ : bool
    """

    level: t.ClassVar[str] = "unit"
    #: The task kinds the model serves, which its loss must serve (``registry.TRAINING_LOSS_TASK_KINDS``).
    TASK_KINDS: t.ClassVar[tuple[str, ...]] = ()

    def __init__(self, n_channels: int, *, epochs_per_day: int, window_len: int, lr: float = 1e-3,
                 weight_decay: float = 0.01, batch_size: int = 64, patience: int = 5, optimiser: str = "adamw",
                 beta1: float = ADAMW_BETAS[0], beta2: float = ADAMW_BETAS[1], momentum: float = 0.9,
                 nesterov: bool = False, scheduler: str = "constant", warmup_fraction: float = 0.0,
                 final_fraction: float = 0.0, step_epochs: int = 10, gamma: float = 0.1,
                 plateau_factor: float = 0.5, plateau_patience: int = 2) -> None:
        if n_channels < 1 or epochs_per_day < 1 or window_len < 1:
            raise ValueError("n_channels, epochs_per_day and window_len must be at least 1")
        if batch_size < 1 or patience < 1:
            raise ValueError("batch_size and patience must be at least 1")
        self.n_channels = int(n_channels)
        self.epochs_per_day = int(epochs_per_day)
        self.window_len = int(window_len)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.batch_size = int(batch_size)
        self.patience = int(patience)
        # The training menus (module docstring): checked here, so a setting no fit could run is refused when built.
        self.optimiser = _part("optimiser", optimiser, registry.OPTIMISERS.keys())
        self.beta1 = _number("beta1", beta1, low=0.0, high=1.0, high_open=True)
        self.beta2 = _number("beta2", beta2, low=0.0, high=1.0, high_open=True)
        self.momentum = _number("momentum", momentum, low=0.0)
        if not isinstance(nesterov, (bool, np.bool_)):
            raise ValueError(f"nesterov must be true or false, got {nesterov!r}")
        self.nesterov = bool(nesterov)
        if self.optimiser == "sgd" and self.nesterov and self.momentum <= 0:
            raise ValueError("nesterov needs a momentum above 0 (torch's SGD)")
        self.scheduler = _part("scheduler", scheduler, [*registry.SCHEDULERS.keys(), *registry.EPOCH_SCHEDULERS.keys()])
        self.warmup_fraction = _number("warmup_fraction", warmup_fraction, low=0.0, high=1.0)
        self.final_fraction = _number("final_fraction", final_fraction, low=0.0, high=1.0)
        self.step_epochs = _whole("step_epochs", step_epochs, low=1)
        self.gamma = _number("gamma", gamma, low=0.0, low_open=True)
        self.plateau_factor = _number("plateau_factor", plateau_factor, low=0.0, high=1.0, low_open=True,
                                      high_open=True)
        self.plateau_patience = _whole("plateau_patience", plateau_patience, low=0)

    def __init_subclass__(cls, **kwargs: t.Any) -> None:
        """Give a subclass's ``__init__`` taking ``**training`` its full signature (class docstring).

        Its own parameters (the ``**training`` catch-all left out), then each
        keyword-only parameter of the class above it that it does not name,
        with that class's default; ``inspect.signature`` reads ``__signature__``.
        """
        super().__init_subclass__(**kwargs)
        init = cls.__dict__.get("__init__")
        if init is None:
            return
        own = inspect.signature(init)
        if not any(p.kind is p.VAR_KEYWORD for p in own.parameters.values()):
            return
        mine = [p for p in own.parameters.values() if p.kind is not p.VAR_KEYWORD]
        named = {p.name for p in mine}
        above = inspect.signature(super(cls, cls).__init__)
        mine += [p for p in above.parameters.values() if p.kind is p.KEYWORD_ONLY and p.name not in named]
        init.__signature__ = own.replace(parameters=mine)

    def _set_loss(self, loss: t.Any) -> None:
        """Check the loss (a key of ``registry.TRAINING_LOSSES`` serving :attr:`TASK_KINDS`) and build it once."""
        self.loss = _part("loss", loss, [k for k in registry.TRAINING_LOSSES.keys()
                                         if set(self.TASK_KINDS) <= set(registry.TRAINING_LOSS_TASK_KINDS[k])])
        self._loss_function = registry.TRAINING_LOSSES.build(self.loss, **BUILDER_ARGUMENTS["loss"][self.loss](self))

    # --- for subclasses -------------------------------------------------------

    def _encoder(self) -> nn.Module:
        """The network up to its representation; it carries ``out_dim``."""
        raise NotImplementedError

    def _loss(self, outputs: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor, *,
              normaliser: float | torch.Tensor | None = None) -> torch.Tensor:
        """The weighted loss of the network's ``outputs`` against the encoded ``targets``: what the loop minimises,
        the model's ``loss`` (``train/losses.py``)."""
        return self._loss_function(outputs, targets, weights, normaliser=normaliser)

    def _scores(self, outputs: torch.Tensor) -> np.ndarray:
        """The network's ``outputs`` as a selection or a tracked metric reads them (:class:`Selection`), ``float64``."""
        raise NotImplementedError

    def get_params(self) -> dict[str, t.Any]:
        """The constructor's arguments as set: what a run records of the model."""
        names = [n for n in inspect.signature(type(self).__init__).parameters if n != "self"]
        return {name: getattr(self, name) for name in names}

    # --- the training menus --------------------------------------------------------

    def _optimiser(self, network: nn.Module) -> torch.optim.Optimizer:
        """The model's optimiser over ``network``'s parameters, through ``registry.OPTIMISERS``."""
        return registry.OPTIMISERS.build(self.optimiser, model=network,
                                         **BUILDER_ARGUMENTS["optimiser"][self.optimiser](self))

    def _check_schedule(self, *, tune: t.Any, rates: t.Any, max_epochs: int) -> list[list[float]] | None:
        """Refuse a schedule no fit could run, before any work: rates replayed beside a tuning fold, rates too few,
        or a scheduler reading the tuning score (``registry.SCORE_SCHEDULERS``) with neither."""
        if rates is not None:
            if tune is not None:
                raise ValueError("a fit replays a select round's rates (rates=) only without a tuning fold: one with "
                                 "a tuning fold runs its own schedule")
            return _check_rates(rates, max_epochs)
        if tune is None and self.scheduler in registry.SCORE_SCHEDULERS:
            raise ValueError(f"scheduler {self.scheduler!r} lowers the rate on the score early stopping reads, so it "
                             "needs a tuning fold; a refit replays its select round's rates instead (rates=)")
        return None

    def scheduled_rates(self, n_rows: int, *, max_epochs: int, n_epochs: int) -> list[list[float]]:
        """The rate of every optimiser step of a fit's first ``n_epochs`` epochs, by epoch, without fitting anything.

        What a fit of ``n_rows`` rows (units or sequences) with a ``max_epochs``
        budget applies under this model's schedule: the same optimiser and
        scheduler stepped as the loop steps them, on a stand-in parameter with
        no gradient (so no weight moves and nothing is drawn at random). The
        rates a refit replays when its select round's record holds none
        (``models/fit.py``).

        Raises
        ------
        ValueError
            A scheduler reading the tuning score (``registry.SCORE_SCHEDULERS``):
            its rates depend on the scores, which only a fit has.
        """
        if self.scheduler in registry.SCORE_SCHEDULERS:
            raise ValueError(f"scheduler {self.scheduler!r} moves the rate on each epoch's tuning score, so its rates "
                             "are known only from a fit that recorded them")
        stand_in = nn.Module()
        stand_in.weight = nn.Parameter(torch.zeros(1, 1))
        optimiser = self._optimiser(stand_in)
        n_batches = math.ceil(int(n_rows) / self.batch_size)
        rates = _Rates(self, optimiser, n_batches=n_batches, max_epochs=int(max_epochs), greater_is_better=False,
                       rates=None)
        out = []
        for _ in range(int(n_epochs)):
            row = []
            for _ in range(n_batches):
                row.append(float(optimiser.param_groups[0]["lr"]))
                optimiser.step()  # no gradient: moves nothing, and keeps torch's scheduler in step with an optimiser
                rates.after_step()
            rates.after_epoch(None)
            out.append(row)
        return out

    # --- input checks ----------------------------------------------------------

    def _check_inputs(self, values, mask, unit_mask, day_offset) -> tuple[np.ndarray, ...]:
        values = np.asarray(values)
        mask = np.asarray(mask)
        unit_shape = (self.window_len, self.epochs_per_day, self.n_channels)
        expected_ndim = 4 if self.level == "unit" else 5
        if values.ndim != expected_ndim or tuple(values.shape[-3:]) != unit_shape:
            lead = "(n," if self.level == "unit" else "(n, max_units,"
            raise ValueError(f"a {self.level}-level model takes values of shape {lead} {unit_shape[0]}, "
                             f"{unit_shape[1]}, {unit_shape[2]}), got {values.shape}")
        if mask.shape != values.shape or mask.dtype != np.bool_:
            raise ValueError("mask must be a bool array of the values' shape")
        if self.level == "unit":
            if unit_mask is not None or day_offset is not None:
                raise ValueError("unit_mask and day_offset belong to sequence-level models")
            return values, mask, None, None
        if unit_mask is None or day_offset is None:
            raise ValueError("a sequence-level model needs unit_mask and day_offset (ArrayInputs.model_inputs())")
        unit_mask = np.asarray(unit_mask, dtype=bool)
        day_offset = np.asarray(day_offset, dtype=np.int64)
        if unit_mask.shape != values.shape[:2] or day_offset.shape != values.shape[:2]:
            raise ValueError("unit_mask and day_offset must be (n, max_units)")
        if not unit_mask.any(axis=1).all():
            raise ValueError("every sequence must hold at least one unit")
        if (unit_mask[:, 1:] & ~unit_mask[:, :-1]).any():
            raise ValueError("padding must follow a sequence's units: unit_mask is True then False")
        return values, mask, unit_mask, day_offset

    @staticmethod
    def _check_weights(sample_weight, n: int) -> np.ndarray:
        weights = np.ones(n, dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
        if weights.shape != (n,):
            raise ValueError(f"sample_weight must have one weight per row ({n}), got shape {weights.shape}")
        if not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
            raise ValueError("sample_weight must be finite, non-negative and not all zero")
        return weights

    # --- the loop ---------------------------------------------------------------

    def _batch(self, arrays: tuple, rows: np.ndarray) -> list[torch.Tensor]:
        out = []
        for array in arrays:
            if array is None:
                continue
            out.append(torch.from_numpy(np.ascontiguousarray(array[rows])).to(self.device_))
        return out

    def _logits(self, arrays: tuple, batch_size: int | None = None) -> torch.Tensor:
        size = self.batch_size if batch_size is None else int(batch_size)
        n = len(arrays[0])
        self.network_.eval()
        chunks = []
        with torch.no_grad():
            for begin in range(0, n, size):
                rows = np.arange(begin, min(begin + size, n))
                chunks.append(self.network_(*self._batch(arrays, rows)).float())
        return torch.cat(chunks) if chunks else torch.zeros((0, self._n_outputs), device=self.device_)

    def _train(self, fit: _Fold, *, tune: _Fold | None, selection: Selection | None, device: str, seed: int,
               max_epochs: int, progress: bool, context: t.Any, watch: t.Mapping[str, Watched] | None,
               rates: t.Sequence[t.Sequence[float]] | None = None) -> None:
        """The loop (module docstring): seed, build the network of :attr:`_n_outputs` outputs, train, keep the best.

        One function for every supervised array model, so a classifier and a
        regressor run the same operations, draws and batches in the same order;
        what differs is :meth:`_loss` and :meth:`_scores`. ``fit.weights`` are
        scaled to mean 1 already; ``tune.weights`` as given. ``rates``, a
        refit's only, replays a select round's rates (module docstring).
        """
        values = fit.arrays[0]
        rates = self._check_schedule(tune=tune, rates=rates, max_epochs=max_epochs)
        self.device_ = train_device.resolve_device(device)
        train_device.seed_everything(seed)
        from riseup.models.supervised.networks import Classifier

        self.network_ = Classifier(self._encoder(), self._n_outputs).to(self.device_)
        optimiser = self._optimiser(self.network_)
        schedule = _Rates(self, optimiser, n_batches=math.ceil(len(values) / self.batch_size), max_epochs=max_epochs,
                          greater_is_better=bool(selection is not None and selection.greater_is_better), rates=rates)
        order = np.random.default_rng(seed)
        arrays = fit.arrays
        targets_t = torch.from_numpy(fit.targets).to(self.device_)
        weights_t = torch.from_numpy(fit.weights.astype(np.float32)).to(self.device_)

        watched = not trial_context.is_null(context)
        if watched:
            watch = dict(watch or {})
            if "fit" not in watch:
                raise ValueError("a fit that reports says how many people each number covers: pass watch['fit']")
            for name, held in watch.items():
                expected = len(values) if name == "fit" else (len(tune.y) if tune is not None else None)
                if name not in ("fit", "select") or expected is None or len(held.participant_ids) != expected:
                    raise ValueError(f"watch[{name!r}] must give one participant id per row of the "
                                     f"{'fit' if name == 'fit' else 'tuning'} set")
        step = 0

        self.history_ = []
        best_score: float | None = None
        best_state = None
        self.best_epoch_ = 0
        self.stopped_early_ = False
        epochs = tqdm(range(1, max_epochs + 1), desc=type(self).__name__, unit="epoch", disable=not progress)
        for epoch in epochs:
            self.network_.train()
            permutation = order.permutation(len(values))
            total, seen = 0.0, 0
            reported: list[Scalar] = []
            for batch, begin in enumerate(range(0, len(values), self.batch_size)):
                started = time.perf_counter() if watched else 0.0
                schedule.before_step(epoch, batch)
                rows = permutation[begin:begin + self.batch_size]
                index = torch.from_numpy(rows).to(self.device_)
                logits = self.network_(*self._batch(arrays, rows))
                loss = self._loss(logits, targets_t[index], weights_t[index], normaliser=len(rows))
                optimiser.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = nn.utils.clip_grad_norm_(self.network_.parameters(), MAX_GRAD_NORM)
                lr = optimiser.param_groups[0]["lr"]
                optimiser.step()
                schedule.after_step()
                batch_loss = float(loss.detach())
                total += batch_loss * len(rows)
                seen += len(rows)
                step += 1
                if watched:
                    people = watch["fit"].n_participants(rows)
                    name = trial_context.scalar_name
                    reported += [
                        Scalar(name("train", "loss"), batch_loss, step, people),
                        Scalar(name("train", "lr"), float(lr), step, None),
                        Scalar(name("train", "grad_norm"), float(grad_norm.detach()), step, people),
                        Scalar(name("train", "rows_per_s"), len(rows) / max(time.perf_counter() - started, 1e-9),
                               step, None),
                    ]
            entry = {"epoch": epoch, "train_loss": total / seen, "tune_loss": None, "tune_score": None}
            score = None
            if watched:
                reported += self._set_scalars("fit", watch["fit"], self._logits(arrays), targets_t, weights_t, fit.y,
                                              step)
            if tune is not None:
                logits = self._logits(tune.arrays)
                tune_weights_t = torch.from_numpy(tune.weights.astype(np.float32)).to(self.device_)
                tune_targets_t = torch.from_numpy(tune.targets).to(self.device_)
                tune_loss = float(self._loss(logits, tune_targets_t, tune_weights_t))
                entry["tune_loss"] = tune_loss
                if selection is None:
                    score, better_high = tune_loss, False
                else:
                    probabilities = self._scores(logits)
                    score, better_high = float(selection.score(tune.y, probabilities)), selection.greater_is_better
                entry["tune_score"] = score
                if watched and "select" in watch:
                    reported += self._set_scalars("select", watch["select"], logits, tune_targets_t, tune_weights_t,
                                                  tune.y, step, loss=tune_loss)
                # A NaN (or infinite) score is never an improvement, the first epoch's included: the best is
                # always a scored epoch.
                improved = math.isfinite(score) and (
                    best_score is None or (score > best_score if better_high else score < best_score))
                if improved:
                    best_score, self.best_epoch_ = score, epoch
                    best_state = {k: v.detach().to("cpu", copy=True) for k, v in self.network_.state_dict().items()}
            schedule.after_epoch(score)
            self.history_.append(entry)
            if watched:
                context.report(step, reported, epoch=epoch)
            if tune is not None and epoch - self.best_epoch_ >= self.patience:
                self.stopped_early_ = epoch < max_epochs
                break
        self.n_epochs_ = len(self.history_)
        if tune is not None and best_state is None:
            # Stopped early on a fold that scored no epoch: nothing to choose the epoch count on, so the fit fails as
            # a trial (models.search.TrialFailed), as a diverged one does, and is not chosen.
            from riseup.models import search

            name = VALIDATION_LOSS_NAME if selection is None else selection.name
            raise search.TrialFailed(NO_FINITE_SCORE.format(name=name, n=self.n_epochs_))
        if best_state is not None:
            self.network_.load_state_dict(best_state)
        else:
            self.best_epoch_ = self.n_epochs_
        self.network_.eval()

    def _set_scalars(self, set_name: str, held: Watched, logits: torch.Tensor, targets: torch.Tensor,
                     weights: torch.Tensor, y: np.ndarray, step: int, *, loss: float | None = None) -> list[Scalar]:
        """One set's end-of-epoch scalars: the weighted loss of the model as it stands and its tracked metrics.

        ``loss`` is the set's loss when the caller computed it already (the
        tuning fold's, which early stopping reads), so it is computed once.
        """
        name = trial_context.scalar_name
        people = held.n_participants()
        if loss is None:
            loss = float(self._loss(logits, targets, weights))
        out = [Scalar(name(set_name, "loss"), loss, step, people)]
        if held.score is not None:
            for metric, value in held.score(y, self._scores(logits)).items():
                out.append(Scalar(name(set_name, metric), float(value), step, people))
        return out

    def _outputs(self, values, mask, unit_mask, day_offset, batch_size: int | None) -> torch.Tensor:
        """The fitted network's outputs on any arrays, checked as the fit's were."""
        if not hasattr(self, "network_"):
            raise RuntimeError("fit the model before predicting")
        return self._logits(self._check_inputs(values, mask, unit_mask, day_offset), batch_size)

    def _rebuild(self, state_dict: t.Mapping[str, torch.Tensor], device: str) -> None:
        """The kept network rebuilt: the encoder and its head of :attr:`_n_outputs`, ``state_dict``'s weights."""
        from riseup.models.supervised.networks import Classifier

        self.device_ = train_device.resolve_device(device)
        network = Classifier(self._encoder(), self._n_outputs)
        network.load_state_dict(dict(state_dict))
        self.network_ = network.to(self.device_).eval()
        self.history_, self.best_epoch_, self.n_epochs_, self.stopped_early_ = [], 0, 0, False

    def _loop_record(self) -> dict[str, t.Any]:
        """How the loop ended, for :meth:`fit_record`: the device, the epochs, the history."""
        return {
            "device": train_device.device_name(self.device_),
            "n_epochs": self.n_epochs_,
            "best_epoch": self.best_epoch_,
            "stopped_early": self.stopped_early_,
            "history": copy.deepcopy(self.history_),
        }


class SupervisedArrayModel(ArrayModelBase):
    """A supervised array **classifier**: ``fit`` on class labels, ``predict_proba`` (module docstring).

    A binary task's network has one output (the positive class's logit), a
    multiclass task's one per class.

    Parameters
    ----------
    loss : {"cross_entropy", "focal"}
        A key of ``registry.TRAINING_LOSSES`` serving classes:
        ``losses.weighted_cross_entropy`` (the default) or ``losses.weighted_focal``.
    focal_gamma : float
        The focal loss's focusing parameter, at least 0; read under ``loss="focal"`` only.
    n_channels, epochs_per_day, window_len, **training
        As :class:`ArrayModelBase`.

    Attributes (after ``fit``)
    --------------------------
    classes_ : numpy.ndarray
        The class labels, in ``predict_proba``'s column order.
    network_, history_, best_epoch_, n_epochs_, stopped_early_
        As :class:`ArrayModelBase`.
    """

    TASK_KINDS = registry.SUPERVISED_TASK_KINDS

    def __init__(self, n_channels: int, *, epochs_per_day: int, window_len: int, loss: str = "cross_entropy",
                 focal_gamma: float = 2.0, **training: t.Any) -> None:
        super().__init__(n_channels, epochs_per_day=epochs_per_day, window_len=window_len, **training)
        self.focal_gamma = _number("focal_gamma", focal_gamma, low=0.0)
        self._set_loss(loss)

    def _encode_targets(self, y: t.Sequence) -> np.ndarray:
        y = np.asarray(y)
        position = {label: i for i, label in enumerate(self.classes_.tolist())}
        unknown = sorted({str(v) for v in y.tolist() if v not in position})
        if unknown:
            raise ValueError(f"targets {unknown} are not among the classes {self.classes_.tolist()}")
        return np.array([position[v] for v in y.tolist()], dtype=np.int64)

    def _scores(self, outputs):
        return _probabilities(outputs).cpu().numpy().astype(np.float64)

    def fit(
        self,
        values: np.ndarray,
        mask: np.ndarray,
        y: t.Sequence,
        sample_weight: t.Sequence[float] | None = None,
        *,
        tune: t.Any = None,
        selection: t.Any = None,
        device: str,
        seed: int,
        max_epochs: int,
        classes: t.Sequence | None = None,
        unit_mask: np.ndarray | None = None,
        day_offset: np.ndarray | None = None,
        progress: bool = False,
        context: t.Any = None,
        watch: t.Mapping[str, Watched] | None = None,
        rates: t.Sequence[t.Sequence[float]] | None = None,
    ) -> "SupervisedArrayModel":
        """Fit on one round's rows; keep the best state on the tuning fold, if any (module docstring).

        Parameters
        ----------
        values, mask : numpy.ndarray
            ``ArrayInputs.values`` / ``.mask`` of the fit rows (standardised).
        y : sequence
            One class label per row.
        sample_weight : sequence of float, optional
            One weight per row (module docstring); ``None`` weighs rows equally.
        tune : TuneSet, mapping or tuple, optional
            The tuning fold; without it, no early stopping.
        selection : Selection or (callable, "max" | "min"), optional
            How the tuning fold is scored; default the weighted validation loss.
        device : str
            ``"cpu"``, ``"mps"``, ``"cuda"`` or ``"auto"`` (``train/device.resolve_device``).
        seed : int
            Seeds the initialisation, the row order and dropout. Runs are
            repeatable on the CPU; GPU kernels may differ in the last digits.
        max_epochs : int
            Passes over the fit rows at most.
        classes : sequence, optional
            The class labels, in the order ``predict_proba`` reports them.
            Default: the sorted distinct labels of ``y``. At least two.
        unit_mask, day_offset : numpy.ndarray, optional
            Sequence-level models only, and required by them.
        progress : bool
            A progress bar over epochs.
        context : TrialContext, optional
            What the fit reports to, once per epoch (module docstring). ``None``
            or the null context: nothing is computed for it.
        watch : mapping, optional
            ``{"fit": Watched, "select": Watched}``: each set's people and
            tracked-metric scorer; ``"select"`` is the tuning fold's. Required
            with a context that records (``"fit"`` at least: every reported
            number says how many people it covers).
        rates : sequence of sequences of float, optional
            A refit's: the select round's rate at each optimiser step, by epoch
            (at least ``max_epochs`` epochs), replayed in place of the model's
            own schedule (module docstring, *The training menus*). Only without
            ``tune``.

        Returns
        -------
        self

        Raises
        ------
        models.search.TrialFailed
            With ``tune``: no epoch scored finite on it (:data:`NO_FINITE_SCORE`).
        """
        if max_epochs < 1:
            raise ValueError(f"max_epochs must be at least 1, got {max_epochs!r}")
        values, mask, unit_mask, day_offset = self._check_inputs(values, mask, unit_mask, day_offset)
        y = np.asarray(y)
        if len(y) != len(values):
            raise ValueError(f"y has {len(y)} labels for {len(values)} rows")
        self.classes_ = np.asarray(sorted(set(y.tolist())) if classes is None else list(classes))
        if len(self.classes_) < 2 or len(set(self.classes_.tolist())) != len(self.classes_):
            raise ValueError(f"a classifier needs at least two distinct classes, got {self.classes_.tolist()}")
        targets = self._encode_targets(y)
        weights = self._check_weights(sample_weight, len(values))
        weights = weights / weights.mean()
        tune = _as_tune(tune)
        selection = as_selection(selection)
        held = None
        if tune is not None:
            tune_values, tune_mask, tune_unit_mask, tune_offset = self._check_inputs(
                tune.values, tune.mask, tune.unit_mask, tune.day_offset)
            held = _Fold(arrays=(tune_values, tune_mask, tune_unit_mask, tune_offset),
                         targets=self._encode_targets(tune.y),
                         weights=self._check_weights(tune.sample_weight, len(tune_values)), y=tune.y)
        self._n_outputs = 1 if len(self.classes_) == 2 else len(self.classes_)
        self._train(_Fold(arrays=(values, mask, unit_mask, day_offset), targets=targets, weights=weights, y=y),
                    tune=held, selection=selection, device=device, seed=seed, max_epochs=max_epochs,
                    progress=progress, context=context, watch=watch, rates=rates)
        return self

    def predict_proba(
        self,
        values: np.ndarray,
        mask: np.ndarray,
        *,
        unit_mask: np.ndarray | None = None,
        day_offset: np.ndarray | None = None,
        batch_size: int | None = None,
    ) -> np.ndarray:
        """``(n, n_classes)`` probabilities, columns in ``classes_`` order; rows sum to 1."""
        return self._scores(self._outputs(values, mask, unit_mask, day_offset, batch_size))

    def kept_state(self) -> dict[str, t.Any]:
        """What a kept model's ``spec.json`` holds of the fitted model: its constructor's arguments, its classes
        and its output count. Plain data, so what a kept network expects is read without torch."""
        if not hasattr(self, "network_"):
            raise RuntimeError("fit the model before keeping it")
        return {"params": self.get_params(), "classes": [c.item() if hasattr(c, "item") else c for c in self.classes_],
                "n_outputs": int(self._n_outputs), "level": self.level}

    def restore(self, state: t.Mapping[str, t.Any], state_dict: t.Mapping[str, torch.Tensor], *,
                device: str = "cpu") -> "SupervisedArrayModel":
        """Make this freshly built model the kept one: its classes, its network with ``state_dict``'s weights.

        Parameters
        ----------
        state : mapping
            :meth:`kept_state`'s record, read from the kept model's ``spec.json``.
        state_dict : mapping
            The network's parameters (``artifacts.load_weights``).
        device : str
            Where it predicts (``train/device.resolve_device``).

        Returns
        -------
        self, in evaluation mode.
        """
        self.classes_ = np.asarray(list(state["classes"]))
        self._n_outputs = int(state["n_outputs"])
        self._rebuild(state_dict, device)
        return self

    def fit_record(self) -> dict[str, t.Any]:
        """What a run records of a fit: the model's settings and how the loop ended. No participant."""
        return {
            "model": type(self).__name__,
            "level": self.level,
            "params": self.get_params(),
            "classes": [str(c) for c in self.classes_],
            **self._loop_record(),
        }


class SupervisedArrayRegressor(ArrayModelBase):
    """A supervised array **regressor**: ``fit`` on numbers, ``predict`` in the target's units (module docstring).

    The classifier's encoder with one linear output, trained on the
    standardised target (*Regression* in the module docstring).
    No ``predict_proba``: a number is
    no probability.

    Parameters
    ----------
    loss : {"mse", "mae", "huber"}
        A key of ``registry.TRAINING_LOSSES`` serving values: ``losses.weighted_mse``
        (the default), ``losses.weighted_mae`` or ``losses.weighted_huber``.
    huber_delta : float
        Where Huber's loss turns linear, in SD units of the target; read under
        ``loss="huber"`` only. Above 0.
    n_channels, epochs_per_day, window_len, **training
        As :class:`ArrayModelBase`.

    Attributes (after ``fit``)
    --------------------------
    target_mean_, target_sd_ : float
        The fit rows' standardisation (:func:`target_standardisation`).
    network_, history_, best_epoch_, n_epochs_, stopped_early_
        As :class:`ArrayModelBase`.
    """

    TASK_KINDS = registry.REGRESSION_TASK_KINDS

    def __init__(self, n_channels: int, *, epochs_per_day: int, window_len: int, loss: str = "mse",
                 huber_delta: float = 1.0, **training: t.Any) -> None:
        super().__init__(n_channels, epochs_per_day=epochs_per_day, window_len=window_len, **training)
        if (isinstance(huber_delta, bool) or not isinstance(huber_delta, (int, float))
                or not math.isfinite(huber_delta) or huber_delta <= 0):
            raise ValueError(f"huber_delta must be a number above 0, got {huber_delta!r}")
        self.huber_delta = float(huber_delta)
        self._set_loss(loss)

    @staticmethod
    def _check_values(y: t.Sequence, n: int) -> np.ndarray:
        y = np.asarray(y, dtype=np.float64)
        if y.shape != (n,):
            raise ValueError(f"y must hold one number per row ({n}), got shape {y.shape}")
        if not np.isfinite(y).all():
            raise ValueError(f"y holds {int((~np.isfinite(y)).sum())} value(s) that are not finite")
        return y

    def _standardised(self, y: np.ndarray) -> np.ndarray:
        return ((y - self.target_mean_) / self.target_sd_).astype(np.float32)

    def _scores(self, outputs):
        """The network's standardised outputs back in the target's units, ``(n,)``."""
        standard = one_column(outputs).cpu().numpy().astype(np.float64)
        return standard * self.target_sd_ + self.target_mean_

    def fit(
        self,
        values: np.ndarray,
        mask: np.ndarray,
        y: t.Sequence[float],
        sample_weight: t.Sequence[float] | None = None,
        *,
        tune: t.Any = None,
        selection: t.Any = None,
        device: str,
        seed: int,
        max_epochs: int,
        unit_mask: np.ndarray | None = None,
        day_offset: np.ndarray | None = None,
        progress: bool = False,
        context: t.Any = None,
        watch: t.Mapping[str, Watched] | None = None,
        rates: t.Sequence[t.Sequence[float]] | None = None,
    ) -> "SupervisedArrayRegressor":
        """Fit on one round's rows and their numbers; keep the best state on the tuning fold, if any.

        As :meth:`SupervisedArrayModel.fit` (``rates`` included), with ``y``
        one finite number per row (the target, in its own units) and no ``classes``. The target is
        standardised with the fit rows' mean and SD (module docstring), the
        tuning fold's with the same two numbers; ``selection`` reads the tuning
        fold's predictions in the target's units.

        Returns
        -------
        self

        Raises
        ------
        ValueError
            Inputs of the wrong shape, a target that is not finite, weights
            that are not one finite non-negative number per row.
        models.search.TrialFailed
            With ``tune``: no epoch scored finite on it (:data:`NO_FINITE_SCORE`).
        """
        if max_epochs < 1:
            raise ValueError(f"max_epochs must be at least 1, got {max_epochs!r}")
        values, mask, unit_mask, day_offset = self._check_inputs(values, mask, unit_mask, day_offset)
        y = self._check_values(y, len(values))
        self.target_mean_, self.target_sd_ = target_standardisation(y)
        weights = self._check_weights(sample_weight, len(values))
        weights = weights / weights.mean()
        tune = _as_tune(tune)
        selection = as_selection(selection)
        held = None
        if tune is not None:
            tune_values, tune_mask, tune_unit_mask, tune_offset = self._check_inputs(
                tune.values, tune.mask, tune.unit_mask, tune.day_offset)
            tune_y = self._check_values(tune.y, len(tune_values))
            held = _Fold(arrays=(tune_values, tune_mask, tune_unit_mask, tune_offset),
                         targets=self._standardised(tune_y),
                         weights=self._check_weights(tune.sample_weight, len(tune_values)), y=tune_y)
        self._n_outputs = 1
        self._train(_Fold(arrays=(values, mask, unit_mask, day_offset), targets=self._standardised(y),
                          weights=weights, y=y),
                    tune=held, selection=selection, device=device, seed=seed, max_epochs=max_epochs,
                    progress=progress, context=context, watch=watch, rates=rates)
        return self

    def predict(
        self,
        values: np.ndarray,
        mask: np.ndarray,
        *,
        unit_mask: np.ndarray | None = None,
        day_offset: np.ndarray | None = None,
        batch_size: int | None = None,
    ) -> np.ndarray:
        """``(n,)`` predictions in the target's units (the standardised outputs times the SD, plus the mean)."""
        return self._scores(self._outputs(values, mask, unit_mask, day_offset, batch_size))

    def _standardisation(self) -> dict[str, float]:
        return {"mean": float(self.target_mean_), "sd": float(self.target_sd_)}

    def kept_state(self) -> dict[str, t.Any]:
        """What a kept regressor's ``spec.json`` holds of it: its constructor's arguments (the loss and
        ``huber_delta`` among them), its one output, its level and its target standardisation. Plain data."""
        if not hasattr(self, "network_"):
            raise RuntimeError("fit the model before keeping it")
        return {"params": self.get_params(), "n_outputs": 1, "level": self.level,
                "target_standardisation": self._standardisation()}

    def restore(self, state: t.Mapping[str, t.Any], state_dict: t.Mapping[str, torch.Tensor], *,
                device: str = "cpu") -> "SupervisedArrayRegressor":
        """Make this freshly built regressor the kept one: its standardisation, its network with ``state_dict``'s
        weights (as :meth:`SupervisedArrayModel.restore`). Returns self, in evaluation mode."""
        standardisation = state["target_standardisation"]
        self.target_mean_, self.target_sd_ = float(standardisation["mean"]), float(standardisation["sd"])
        self._n_outputs = int(state["n_outputs"])
        self._rebuild(state_dict, device)
        return self

    def fit_record(self) -> dict[str, t.Any]:
        """What a run records of a fit: the model's settings, its target standardisation, how the loop ended."""
        return {
            "model": type(self).__name__,
            "level": self.level,
            "params": self.get_params(),
            "target_standardisation": self._standardisation(),
            **self._loop_record(),
        }
