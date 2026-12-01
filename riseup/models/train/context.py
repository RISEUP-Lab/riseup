"""The trial context: the one seam through which a fit reports what it measures while it runs.

The big picture
---------------
A **round** of the run tree (``models/io/runs.py``) is one fit. While it runs,
a fit measures things -- a network's training loss at every optimiser step, its
loss and tracked metrics on each set at the end of every epoch, a boosting
model's per-iteration loss curve. The fit does not decide where those numbers
go. It hands them to a **trial context**, one per round, made by a **context
factory** the caller passes in, and the context records them (a history table,
TensorBoard, W&B: ``models/train/logging/``). With no factory a round gets the
:class:`NullContext`, which keeps nothing, and the fit computes nothing it
would only report (:func:`is_null`), so a run without recording costs what it
did before the seam existed.

Who reports what:

- ``models/supervised/base.py`` -- an array model -- reports **once per
  epoch**: that epoch's per-step training scalars (``train/loss``,
  ``train/lr``, ``train/grad_norm``, ``train/rows_per_s``, each at its own
  optimiser step), then, at the epoch's last step, the loss and every tracked
  metric on each set it holds (``fit/...``, and ``select/...`` when the round
  has selection data);
- ``models/train/engine.py`` -- pre-training -- reports **once per optimiser
  step**: ``train/loss`` (and the objective's other training scalars),
  ``train/lr``, ``train/grad_norm``, ``train/windows_per_s``, and at a step
  where the run validates, its ``val/...`` scalars;
- ``models/tabular/models.py`` -- a boosting model (``hgb``, ``xgboost``) --
  reports **once after its fit**, its per-iteration curve in that one call,
  with ``epoch=ITERATIONS`` (each scalar's epoch is its own step, the
  iteration): the library's own loss on each set it recorded;
- no other table model reports.

The contract of a report
------------------------
``report(step, scalars, *, epoch=None)``:

- ``scalars`` are :class:`~riseup.models.train.meters.Scalar` -- a name, a
  value, **the step it was measured at**, and the number of participants it is
  a statistic of (``None`` for a value of nobody's data: a learning rate, a
  throughput). A record keeps one row per scalar at the scalar's own step
  (``Scalar.step``), so one call may carry scalars of several steps;
- every name is ``<set>/<name>``, made by :func:`scalar_name`, the one
  function, so every name is one the W&B sink lets through
  (``wandb_sink.SCALAR_NAME``). The sets: ``train`` (what the optimiser loop
  measured on its own batches), ``fit`` and ``select`` (a model scored on a
  round's fit or selection data -- an ``inner`` round's selection data
  included: a round reports on its own data, whatever its role) and ``val``
  (pre-training's validation sample). ``inner`` is **reserved**: nothing
  reports under it today, and a recorder adds no other convention for an
  inner round;
- ``step`` is the step at which the call is made (the last step any of its
  scalars carries);
- ``epoch`` is the epoch every scalar of the call belongs to (an int, counted
  from 1 in ``base.py``), ``None`` when there is none, or :data:`ITERATIONS`
  for a per-iteration curve, whose every scalar's epoch is its own step.

A context only watches: reporting changes no weight, no random draw, no
prediction (tests hold it for the engine and the experiment runner). A
context may have ``close()``; the round calls it when the round ends
(:func:`close`). The factory receives the round's directory and its identity
labels (``models.fit.round_labels``): the four level directories' names, the
round's role, outer and inner round, the model's key and the resolved setting
-- readable, and no data.
"""

from __future__ import annotations

import re
import typing as t

from riseup.models.train.meters import Scalar
from riseup.preprocessing.io import paths

__all__ = [
    "ContextFactory",
    "ITERATIONS",
    "NullContext",
    "SETS",
    "TrialContext",
    "close",
    "is_null",
    "scalar_name",
]

#: ``report(..., epoch=ITERATIONS)``: every scalar's epoch is its own step. A
#: boosting model's curve, where one iteration is one pass over the fit rows
#: (epoch = iteration).
ITERATIONS: str = "iterations"

#: The sets a scalar may name (:func:`scalar_name`): the training loop's own
#: batches, a round's fit and selection data (an inner round's included, under
#: ``select``), and pre-training's validation sample. ``inner`` is reserved:
#: nothing reports under it today (module docstring).
SETS: tuple[str, ...] = ("train", "fit", "select", "inner", "val")


@t.runtime_checkable
class TrialContext(t.Protocol):
    """What a fit reports through (module docstring): a round's directory and one method."""

    directory: paths.StorePath

    def report(self, step: int, scalars: t.Iterable[Scalar], *, epoch: int | str | None = None) -> None:
        """Take one report: ``scalars`` measured up to ``step`` (module docstring)."""
        ...


class NullContext:
    """The context of a round nothing records: it takes every report and keeps nothing."""

    def __init__(self, directory: paths.StorePath | None = None) -> None:
        self.directory = directory

    def report(self, step: int, scalars: t.Iterable[Scalar], *, epoch: int | str | None = None) -> None:
        """Keep nothing."""
        return None

    def close(self) -> None:
        """Nothing to finish."""
        return None


#: ``(round directory, the round's identity labels) -> TrialContext``: what a
#: caller hands an experiment (``run_experiment(..., context_factory=...)``), so
#: each round fitted gets a context of its own.
ContextFactory = t.Callable[[paths.StorePath, t.Mapping[str, t.Any]], TrialContext]


def is_null(context: t.Any) -> bool:
    """Whether a context records nothing (``None`` or a :class:`NullContext`): a fit then computes nothing it
    would only report."""
    return context is None or isinstance(context, NullContext)


def close(context: t.Any) -> None:
    """Finish a context at the end of its round: its ``close()``, where it has one."""
    finish = getattr(context, "close", None)
    if callable(finish):
        finish()


_NOT_A_NAME = re.compile(r"[^a-z0-9_]+")


def scalar_name(set_name: str, name: str) -> str:
    """The one name of a reported scalar: ``<set>/<name>``, as ``wandb_sink.SCALAR_NAME`` requires.

    ``set_name`` is one of :data:`SETS`; ``name`` is lower-cased and every run
    of characters outside ``[a-z0-9_]`` becomes one ``_``, so a per-class
    metric keeps its class (``auroc_ovr:case`` -> ``auroc_ovr_case``).

    Raises
    ------
    ValueError
        A set that is not one of :data:`SETS`, or a name with no letter or digit.
    """
    from riseup.models.train.logging import wandb_sink

    if set_name not in SETS:
        raise ValueError(f"a scalar's set is one of {list(SETS)}, got {set_name!r}")
    cleaned = _NOT_A_NAME.sub("_", str(name).lower()).strip("_")
    if not cleaned:
        raise ValueError(f"{name!r} has no letter or digit to name a scalar by")
    out = f"{set_name}/{cleaned}"
    if not wandb_sink.SCALAR_NAME.fullmatch(out):  # pragma: no cover -- the two rules agree by construction
        raise ValueError(f"{out!r} is not a <set>/<name> scalar name")
    return out
