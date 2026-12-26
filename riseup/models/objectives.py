"""Training objectives -- the one hook the engine calls.

The engine owns the loop; an objective owns *what a step is*:

    output = objective.step(model, batch, transform, device=..., generator=...)
    output.loss.backward()

so a self-supervised objective here and a supervised one later (a head, a label
and a classification loss) train through the same engine.

Three ship. :class:`NextToken` and :class:`MaskedReconstruction` are scored
*within* the window and call ``model(values, observed[, hidden])``;
:class:`Forecast` predicts the reader's target span *after* the window and
calls ``model.forecast(values, observed, n_slots)`` -- a method rather than a
flag, so a backbone without one fails in :meth:`Forecast.step` with a
``TypeError`` naming it (the registry's input-contract check refuses, before
that, a model whose ``ModelSpec.objectives`` does not list ``forecast``), and a
forecast head is a backbone's own design decision (none of the transformer
placeholders has one; the controls do).

Three rules every objective keeps:

- **A position nothing was observed at is never scored.** The reader hands over
  NaN plus a mask; :func:`prepare` fills NaN with zero for the network, and the
  loss is reduced over observed targets only -- otherwise the model is graded on
  the zeros written in.
- **Scalars are training-time devices, not claims**: a loss,
  its per-channel parts, and a ``reference_mse`` that says what a trivial
  predictor scores on the same targets, so a curve can be read against
  something. Nothing here is an evaluation metric.
- **Units are normalised units.** ``mse_<channel>`` is comparable across
  channels and not interpretable in steps or beats; ``ChannelTransform.invert``
  exists for the day someone needs those.
"""

from __future__ import annotations

import types
import typing as t

import torch
import torch.nn.functional as F

from riseup.models.data.normalise import ChannelTransform

LOSSES: tuple[str, ...] = ("mse", "huber")


class StepOutput(t.NamedTuple):
    """One step's result.

    ``loss`` carries the graph; ``scalars`` are detached 0-d tensors (left on
    the device -- the engine moves them once per logging interval, not per
    step); ``n_scored`` is how many target entries the loss was reduced over.

    ``per_window`` is what ``predict`` writes: named outputs, one value per
    window of the batch, each ``(batch,)``. The engine reads it when it
    validates: ``val/loss`` is averaged from the per-window error output
    (:func:`per_window_error`). A window
    with nothing scored is ``NaN`` there, never zero -- a computed-nothing
    must not read as data -- and ``predict`` drops it and counts it. What each
    name means is the objective's ``output_kind`` (``schema.OUTPUT_KINDS``),
    declared once in the run's manifest; a classification objective later
    emits a probability per class through the same seam.
    """

    loss: torch.Tensor
    scalars: dict[str, torch.Tensor]
    n_scored: torch.Tensor
    #: Empty for an objective that trains but is never predicted from; an
    #: immutable default so no two outputs can share a mutable one.
    per_window: t.Mapping[str, torch.Tensor] = types.MappingProxyType({})


def prepare(
    batch: t.Mapping[str, t.Any], transform: ChannelTransform, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """A reader batch -> ``(values, observed)``, each ``(batch, T, channels)``, on ``device``.

    Normalises, flattens days x epochs into one token axis, and fills NaN with
    zero. ``observed`` is the reader's mask narrowed to finite values, and is
    the only record of which zeros are real.
    """
    values = batch["values"].to(device, non_blocking=True)
    observed = batch["mask"].to(device, non_blocking=True)
    values = transform.apply(values.flatten(1, 2))
    observed = observed.flatten(1, 2) & torch.isfinite(values)
    return torch.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0), observed


def prepare_target(
    batch: t.Mapping[str, t.Any], transform: ChannelTransform, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """The reader's forecasting target -> ``(values, observed)``, as :func:`prepare` does.

    Raises
    ------
    KeyError
        When the loaders were built without a target: a forecast scored
        against nothing is not a forecast.
    """
    if "target_values" not in batch:
        raise KeyError(
            "the batch carries no 'target_values'; a forecasting objective needs the loaders "
            "built with --target-gap-days and --target-horizon-days"
        )
    return prepare({"values": batch["target_values"], "mask": batch["target_mask"]}, transform, device)


def _masked_mean(error: torch.Tensor, scored: torch.Tensor) -> torch.Tensor:
    return (error * scored).sum() / scored.sum().clamp(min=1)


def _surprise(error: torch.Tensor, scored: torch.Tensor) -> dict[str, torch.Tensor]:
    """The per-window masked mean error -- ``NaN`` for a window with nothing scored."""
    with torch.no_grad():
        axes = tuple(range(1, error.ndim))
        count = scored.sum(dim=axes)
        total = (error.detach().float() * scored).sum(dim=axes)
        value = torch.where(count > 0, total / count.clamp(min=1), torch.full_like(total, float("nan")))
    return {"surprise": value}


def _error(prediction: torch.Tensor, target: torch.Tensor, loss: str) -> torch.Tensor:
    if loss == "mse":
        return (prediction - target) ** 2
    return F.huber_loss(prediction, target, reduction="none")


def _scalars(
    prediction: torch.Tensor,
    target: torch.Tensor,
    scored: torch.Tensor,
    reference: torch.Tensor,
    reference_scored: torch.Tensor,
    channels: t.Sequence[str],
    loss: torch.Tensor,
) -> dict[str, torch.Tensor]:
    with torch.no_grad():
        difference = prediction.detach().float() - target.float()
        scalars = {"loss": loss.detach().float()}
        for index, channel in enumerate(channels):
            where = scored[..., index]
            scalars[f"mse_{channel}"] = _masked_mean(difference[..., index] ** 2, where)
            scalars[f"mae_{channel}"] = _masked_mean(difference[..., index].abs(), where)
        scalars["mse"] = _masked_mean(difference**2, scored)
        scalars["reference_mse"] = _masked_mean(
            (reference.float() - target.float()) ** 2, reference_scored
        )
    return scalars


class NextToken:
    """Regress slot ``t+1`` from slots ``<= t``.

    ``reference_mse`` is **persistence** -- slot ``t`` offered as the prediction
    of ``t+1`` -- scored where both slots were observed.

    Parameters
    ----------
    loss : {"mse", "huber"}
    """

    #: What ``per_window`` holds, and what it means (``schema.OUTPUT_KINDS``).
    outputs: tuple[str, ...] = ("surprise",)
    output_kind: str = "error"
    #: Which statistics standardise the channels (``normalise.STATISTICS``).
    statistic: str = "moments"

    def __init__(self, *, loss: str = "mse") -> None:
        if loss not in LOSSES:
            raise ValueError(f"loss must be one of {LOSSES}, got {loss!r}")
        self.loss = loss

    def step(
        self,
        model: torch.nn.Module,
        batch: t.Mapping[str, t.Any],
        transform: ChannelTransform,
        *,
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> StepOutput:
        values, observed = prepare(batch, transform, device)
        prediction = model(values[:, :-1], observed[:, :-1])
        target, scored = values[:, 1:], observed[:, 1:]
        error = _error(prediction, target, self.loss)
        loss = _masked_mean(error, scored)
        scalars = _scalars(
            prediction,
            target,
            scored,
            reference=values[:, :-1],
            reference_scored=scored & observed[:, :-1],
            channels=transform.channels,
            loss=loss,
        )
        return StepOutput(loss, scalars, scored.sum(), _surprise(error, scored))


class MaskedReconstruction:
    """Hide a fraction of observed slots and regress them.

    Whole slots are hidden (every channel of an hour), drawn only among slots
    with at least one observed channel -- hiding a slot nothing was observed at
    teaches nothing and would be scored on nothing. The loss is reduced over
    hidden-and-observed entries.

    ``reference_mse`` is the **zero prediction**, which after normalisation is
    the population mean: about 1.0 by construction, and the level a model must
    fall below to have learned anything.

    Parameters
    ----------
    mask_ratio : float
        Fraction of eligible slots hidden per window, in ``(0, 1)``.
    loss : {"mse", "huber"}
    """

    outputs: tuple[str, ...] = ("surprise",)
    output_kind: str = "error"
    #: Which statistics standardise the channels (``normalise.STATISTICS``).
    statistic: str = "moments"

    def __init__(self, *, mask_ratio: float = 0.3, loss: str = "mse") -> None:
        if not 0.0 < mask_ratio < 1.0:
            raise ValueError(f"mask_ratio must be in (0, 1), got {mask_ratio!r}")
        if loss not in LOSSES:
            raise ValueError(f"loss must be one of {LOSSES}, got {loss!r}")
        self.mask_ratio = mask_ratio
        self.loss = loss

    def draw_hidden(
        self, observed: torch.Tensor, generator: torch.Generator | None
    ) -> torch.Tensor:
        """``(batch, T)`` bool: which slots to hide. Drawn on the CPU so one seeded
        generator serves every device, then moved."""
        uniform = torch.rand(observed.shape[:2], generator=generator)
        return observed.any(dim=-1) & (uniform.to(observed.device) < self.mask_ratio)

    def step(
        self,
        model: torch.nn.Module,
        batch: t.Mapping[str, t.Any],
        transform: ChannelTransform,
        *,
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> StepOutput:
        values, observed = prepare(batch, transform, device)
        hidden = self.draw_hidden(observed, generator)
        prediction = model(values, observed, hidden)
        scored = observed & hidden.unsqueeze(-1)
        error = _error(prediction, values, self.loss)
        loss = _masked_mean(error, scored)
        scalars = _scalars(
            prediction,
            values,
            scored,
            reference=torch.zeros_like(values),
            reference_scored=scored,
            channels=transform.channels,
            loss=loss,
        )
        return StepOutput(loss, scalars, scored.sum(), _surprise(error, scored))


class Forecast:
    """Predict the reader's target span from the window.

    The project's primary task in its self-supervised form (``docs/developer/models/
    index.md``): forecast the day after the window from the window, and read
    the error as a surprise signal. The target is the reader's
    ``target_values``/``target_mask``, configured by ``target_gap_days`` and
    ``target_horizon_days``; the model supplies ``forecast(values, observed,
    n_slots)`` and is scored where the target was observed. Nothing after the
    window's end reaches the model.

    ``reference_mse`` is **persistence at one horizon**: the last ``n_slots`` of
    the window offered as the forecast -- for a one-day horizon, *yesterday*
    -- scored where both were observed. (The seasonal control is a *model*,
    scored through this same objective, not a reference scalar.) A window
    shorter than the horizon holds its last slot instead.

    Parameters
    ----------
    loss : {"mse", "huber"}
    """

    #: The reader must yield a target; ``pretrain`` checks this against the
    #: reader's configuration before anything is read.
    needs_target: bool = True

    outputs: tuple[str, ...] = ("surprise",)
    output_kind: str = "error"
    #: Which statistics standardise the channels (``normalise.STATISTICS``).
    statistic: str = "moments"

    def __init__(self, *, loss: str = "mse") -> None:
        if loss not in LOSSES:
            raise ValueError(f"loss must be one of {LOSSES}, got {loss!r}")
        self.loss = loss

    def step(
        self,
        model: torch.nn.Module,
        batch: t.Mapping[str, t.Any],
        transform: ChannelTransform,
        *,
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> StepOutput:
        forecast = getattr(model, "forecast", None)
        if forecast is None:
            raise TypeError(
                f"{type(model).__name__} has no forecast(values, observed, n_slots) and cannot "
                "train under the forecast objective"
            )
        values, observed = prepare(batch, transform, device)
        target, scored = prepare_target(batch, transform, device)
        n_slots = target.shape[1]
        prediction = forecast(values, observed, n_slots)
        error = _error(prediction, target, self.loss)
        loss = _masked_mean(error, scored)

        n_tokens = values.shape[1]
        if n_slots <= n_tokens:
            reference, reference_observed = values[:, -n_slots:], observed[:, -n_slots:]
        else:
            reference = values[:, -1:].expand(-1, n_slots, -1)
            reference_observed = observed[:, -1:].expand(-1, n_slots, -1)
        scalars = _scalars(
            prediction,
            target,
            scored,
            reference=reference,
            reference_scored=scored & reference_observed,
            channels=transform.channels,
            loss=loss,
        )
        return StepOutput(loss, scalars, scored.sum(), _surprise(error, scored))


#: The output kinds a validation loss may be averaged from (``schema.OUTPUT_KINDS``): a window's error, or its
#: negative log-likelihood (``models.day_reconstruction``). Lower is better for both.
LOSS_OUTPUT_KINDS: tuple[str, ...] = ("error", "nll")


def per_window_error(objective: t.Any) -> str | None:
    """The name of ``objective``'s per-window error output, or ``None`` when it has none.

    The output the validation loss is averaged from:
    the first of ``objective.outputs`` when its ``output_kind`` is one of
    :data:`LOSS_OUTPUT_KINDS`. Every objective here declares ``surprise``; the day
    reconstruction declares ``nll``.
    """
    if getattr(objective, "output_kind", None) not in LOSS_OUTPUT_KINDS:
        return None
    outputs = tuple(getattr(objective, "outputs", ()))
    return outputs[0] if outputs else None


__all__ = [
    "LOSSES",
    "LOSS_OUTPUT_KINDS",
    "Forecast",
    "MaskedReconstruction",
    "NextToken",
    "StepOutput",
    "per_window_error",
    "prepare",
    "prepare_target",
]
