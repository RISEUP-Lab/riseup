"""The day tokeniser's objective: hide blocks of a day, and score how well its token lets each hour be reconstructed.

``models.backbones.day_tokeniser`` is the
model. One training step, for a batch of one-day windows:

1. **the facts of each hour** come from the batch: the values (``prepare``, scaled by the robust statistics),
   whether each value is present, whether the hour was worn (the ``wear_flag`` flag; ``<NA>`` or no row is not
   worn) and whether it lies in its block's recording span (``in_span``);
2. **a training mask** hides blocks of in-span hours, worn or not (:func:`draw_day_mask`);
3. the model encodes the visible day into a token and its head gives every hour a distribution of wear, steps
   and heart rate, conditioned on the calendar (``models.data.calendar``);
4. **the loss** is the negative log-likelihood (NLL) of the hours as they were: wear over the in-span
   hours, steps and heart rate over the worn hours that carry a value, hidden and visible alike, each channel
   averaged over its own terms, summed over the channels, averaged over the batch's **eligible** days (at
   least ``min_worn_hours`` worn hours).

Its per-window output is that NLL, in nats per hour, named ``nll`` (output kind ``nll``): lower is better, and
it can be negative, since a likelihood here is a density. A day that is not eligible scores NaN, so
``predict`` writes no row for it.

The defaults marked *provisional* are open to change, and so is every value this module chooses on its own
(:data:`MAX_MASK_REDRAWS`).
"""

from __future__ import annotations

import math
import typing as t

import numpy as np
import torch
import torch.nn.functional as F

from riseup.models.data import calendar
from riseup.models.data.normalise import RobustTransform
from riseup.models.objectives import StepOutput, prepare

#: Student-t degrees of freedom for heart rate, **fixed**: training must not tune the
#: robustness away.
STUDENT_T_DF: float = 4.0

#: How many times a day's mask is redrawn to keep ``min_visible_worn_hours`` worn hours visible before the day
#: is marked infeasible and left out of the loss.
MAX_MASK_REDRAWS: int = 10

#: The three channels of the loss, in order: wear, steps given worn, heart rate given steps.
CHANNELS: tuple[str, ...] = ("wear", "steps", "hr")

#: The epoch columns the batch's values carry, in order, and the target transform each is scored on
#: (``normalise.ROBUST_TARGET_TRANSFORMS``): the hurdle reads log steps, the Student-t heart rate as it is.
INPUT_CHANNELS: tuple[str, ...] = ("steps", "hr_avg")
TARGET_TRANSFORMS: tuple[str, ...] = ("log_positive", "raw")


def draw_day_mask(
    in_span: np.ndarray,
    worn: np.ndarray,
    night: np.ndarray,
    eligible: np.ndarray,
    *,
    hidden_fraction: float,
    min_block_hours: int,
    max_block_hours: int,
    p_night: float,
    min_visible_worn_hours: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """The training mask of a batch of days: ``(hidden (B, T) bool, infeasible (B,) bool)``.

    For each eligible day, blocks of ``min_block_hours`` to ``max_block_hours`` contiguous **in-span** hours,
    worn or not, are hidden at uniform starts until at least ``hidden_fraction`` of the in-span hours are; with
    probability ``p_night`` the first block is forced to overlap the night. A draw leaving fewer than
    ``min_visible_worn_hours`` worn hours visible is redrawn, up to :data:`MAX_MASK_REDRAWS` times, after which
    the day is **infeasible**: hidden nothing, and left out of the loss. A day that is not eligible hides
    nothing. An out-of-span hour is never hidden.

    Pure and seeded: the same ``rng`` state gives the same mask, whatever the device.
    """
    batch, slots = in_span.shape
    hidden = np.zeros((batch, slots), dtype=bool)
    infeasible = np.zeros(batch, dtype=bool)
    lengths = np.arange(min_block_hours, max_block_hours + 1)
    for day in np.flatnonzero(eligible):
        span = in_span[day]
        n_span = int(span.sum())
        target = math.ceil(hidden_fraction * n_span)
        # A block of length L may start at s when hours s .. s+L-1 are all in span.
        starts = {int(length): np.flatnonzero(np.convolve(span, np.ones(length, dtype=int), "valid") == length)
                  for length in lengths}
        nightly = {length: s[[bool((night[day, a:a + length] & span[a:a + length]).any()) for a in s]]
                   for length, s in starts.items()}
        for _ in range(MAX_MASK_REDRAWS):
            mask = np.zeros(slots, dtype=bool)
            first = True
            for _ in range(4 * slots):  # bounded: in-span runs shorter than a block can never be reached
                if mask.sum() >= target:
                    break
                length = int(rng.choice(lengths))
                pool = nightly[length] if first and rng.random() < p_night and len(nightly[length]) else starts[length]
                if not len(pool):
                    continue
                start = int(rng.choice(pool))
                mask[start:start + length] = True
                first = False
            if int((worn[day] & ~mask).sum()) >= min_visible_worn_hours:
                hidden[day] = mask
                break
        else:
            infeasible[day] = True
    return hidden, infeasible


def _gaussian_log_density(x: torch.Tensor, mean: torch.Tensor, log_scale: torch.Tensor) -> torch.Tensor:
    return -0.5 * math.log(2 * math.pi) - log_scale - 0.5 * ((x - mean) / log_scale.exp()) ** 2


def _student_t_log_density(x: torch.Tensor, mean: torch.Tensor, log_scale: torch.Tensor) -> torch.Tensor:
    nu = STUDENT_T_DF
    z = (x - mean) / log_scale.exp()
    constant = math.lgamma((nu + 1) / 2) - math.lgamma(nu / 2) - 0.5 * math.log(nu * math.pi)
    return constant - log_scale - (nu + 1) / 2 * torch.log1p(z**2 / nu)


def _mean_over(terms: torch.Tensor, where: torch.Tensor) -> torch.Tensor:
    """Each day's mean of ``terms`` over ``where`` (``(B, T)``), 0 for a day with none."""
    count = where.sum(dim=1)
    return (terms * where).sum(dim=1) / count.clamp(min=1)


def _pooled(terms: torch.Tensor, where: torch.Tensor) -> torch.Tensor:
    """The mean of ``terms`` over every ``where`` in the batch, 0 where there is none: a logged scalar never NaN."""
    return (terms * where).sum() / where.sum().clamp(min=1)


class DayReconstruction:
    """Hide blocks of each day, and score the reconstruction of every hour as it was.

    Parameters
    ----------
    hidden_fraction : float
        ρ, the fraction of a day's in-span hours the mask hides (*provisional* 0.5; swept over 0.3/0.5/0.7).
    min_block_hours, max_block_hours : int
        The mask's block lengths, inclusive (*provisional* 2 to 6).
    p_night : float
        The probability the first block is forced onto the night (*provisional* 0.3).
    min_visible_worn_hours : int
        V_min, the worn hours a mask leaves visible (*provisional* 4).
    min_worn_hours : int
        H_min, the worn hours a day needs to be scored (*provisional* 6).
    wear_weight, steps_weight, hr_weight : float
        The channels' weights α (default 1 each).
    """

    #: What ``per_window`` holds, and what it means (``schema.OUTPUT_KINDS``).
    outputs: tuple[str, ...] = ("nll",)
    output_kind: str = "nll"
    #: Which statistics standardise the channels (``normalise.STATISTICS``): median and IQR over worn hours.
    statistic: str = "robust"
    #: The flag columns the batch must carry beside the channels (``reader.ReaderConfig.flag_channels``).
    needs_flags: tuple[str, ...] = ("wear_flag",)
    #: The flag that says an hour was worn, for the robust fit (``normalise.fit_robust``) and the loss.
    worn_column: str = "wear_flag"

    def __init__(
        self,
        *,
        hidden_fraction: float = 0.5,
        min_block_hours: int = 2,
        max_block_hours: int = 6,
        p_night: float = 0.3,
        min_visible_worn_hours: int = 4,
        min_worn_hours: int = 6,
        wear_weight: float = 1.0,
        steps_weight: float = 1.0,
        hr_weight: float = 1.0,
    ) -> None:
        if not 0 < hidden_fraction < 1:
            raise ValueError(f"hidden_fraction must lie in (0, 1), got {hidden_fraction!r}")
        if not 1 <= min_block_hours <= max_block_hours:
            raise ValueError(f"block hours must satisfy 1 <= min <= max, got {min_block_hours}, {max_block_hours}")
        if not 0 <= p_night <= 1:
            raise ValueError(f"p_night must lie in [0, 1], got {p_night!r}")
        if min_visible_worn_hours < 0 or min_worn_hours < 1:
            raise ValueError("min_visible_worn_hours must be at least 0, min_worn_hours at least 1")
        if min(wear_weight, steps_weight, hr_weight) < 0:
            raise ValueError("the channel weights must not be negative")
        self.hidden_fraction = float(hidden_fraction)
        self.min_block_hours, self.max_block_hours = int(min_block_hours), int(max_block_hours)
        self.p_night = float(p_night)
        self.min_visible_worn_hours, self.min_worn_hours = int(min_visible_worn_hours), int(min_worn_hours)
        self.weights = (float(wear_weight), float(steps_weight), float(hr_weight))

    def facts(self, batch: t.Mapping[str, t.Any], transform: RobustTransform, device: torch.device):
        """What a batch says of each hour: the scaled input, its presence, the targets, wear, span and calendar."""
        for key in ("flags", "in_span", "window_start_ns"):
            if key not in batch:
                raise KeyError(f"the batch carries no {key!r}; the day tokeniser needs the reader's flags "
                               "(flag_channels=('wear_flag',)), its in-span mask and each window's start")
        if not isinstance(transform, RobustTransform):
            raise TypeError("the day tokeniser reads the robust statistics (normalise.RobustTransform)")
        if tuple(transform.channels) != INPUT_CHANNELS or tuple(transform.target_transforms) != TARGET_TRANSFORMS:
            raise ValueError(
                f"the day reconstruction scores the channels {list(INPUT_CHANNELS)} on the targets "
                f"{list(TARGET_TRANSFORMS)}, in that order; the statistics hold {list(transform.channels)} on "
                f"{list(transform.target_transforms)}"
            )
        values, present = prepare(batch, transform, device)  # (B, T, 2), scaled, NaN filled; present per value
        raw = batch["values"].to(device, non_blocking=True).flatten(1, 2)
        target = transform.apply_target(raw)
        in_span = batch["in_span"].to(device).flatten(1).bool()
        worn = (batch["flags"][..., 0].to(device).flatten(1) == 1) & in_span
        present = present & worn.unsqueeze(-1)
        start = batch["window_start_ns"]
        start = start.cpu().numpy() if isinstance(start, torch.Tensor) else np.asarray(start)
        slots = values.shape[1]
        night = torch.from_numpy(calendar.night_mask(start, epochs_per_day=slots)).to(device)
        covariates = torch.from_numpy(calendar.day_covariates(start)).to(device)
        return values, present, raw, target, worn, in_span, night, covariates

    def nll_terms(self, params, raw, target, present, worn, in_span):
        """Each hour's NLL per channel, and where each is scored: ``{channel: (terms (B, T), where (B, T))}``."""
        wear = worn.float()
        wear_terms = -(wear * F.logsigmoid(params["wear_logit"]) + (1 - wear) * F.logsigmoid(-params["wear_logit"]))
        steps_where = present[..., 0]
        zero = steps_where & (raw[..., 0] == 0)
        log_steps = torch.nan_to_num(target[..., 0], nan=0.0)
        steps_terms = -torch.where(
            zero,
            F.logsigmoid(-params["hurdle_logit"]),
            F.logsigmoid(params["hurdle_logit"])
            + _gaussian_log_density(log_steps, params["steps_mean"], params["steps_log_scale"]),
        )
        hr_where = present[..., 1]
        hr = torch.nan_to_num(target[..., 1], nan=0.0)
        hr_terms = -_student_t_log_density(hr, params["hr_mean"], params["hr_log_scale"])
        return {"wear": (wear_terms, in_span), "steps": (steps_terms, steps_where), "hr": (hr_terms, hr_where)}

    def day_loss(self, terms) -> torch.Tensor:
        """Each day's loss: each channel's mean over its own terms, weighted and summed."""
        return sum(weight * _mean_over(*terms[name]) for weight, name in zip(self.weights, CHANNELS))

    def step(
        self,
        model: torch.nn.Module,
        batch: t.Mapping[str, t.Any],
        transform: RobustTransform,
        *,
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> StepOutput:
        values, present, raw, target, worn, in_span, night, covariates = self.facts(batch, transform, device)
        eligible = worn.sum(dim=1) >= self.min_worn_hours
        # The mask is drawn on the CPU from the step's generator, so a resumed run draws the masks the
        # uninterrupted one would have.
        seed = int(torch.randint(0, 2**62, (1,), generator=generator).item()) if generator is not None else 0
        hidden, infeasible = draw_day_mask(
            in_span.cpu().numpy(), worn.cpu().numpy(), night.cpu().numpy(), eligible.cpu().numpy(),
            hidden_fraction=self.hidden_fraction, min_block_hours=self.min_block_hours,
            max_block_hours=self.max_block_hours, p_night=self.p_night,
            min_visible_worn_hours=self.min_visible_worn_hours, rng=np.random.default_rng(seed),
        )
        hidden = torch.from_numpy(hidden).to(device)
        scored = eligible & ~torch.from_numpy(infeasible).to(device)

        token, _, params = model(values, present, worn, in_span, night, covariates, hidden)
        params = {k: v.float() for k, v in params.items()}
        terms = self.nll_terms(params, raw.float(), target.float(), present, worn, in_span)
        day = self.day_loss(terms)
        n_days = scored.sum()
        loss = (day * scored).sum() / n_days.clamp(min=1)
        n_scored = sum((where & scored.unsqueeze(1)).sum() for _, where in terms.values())

        with torch.no_grad():
            scalars = {"loss": loss.detach()}
            for name, (term, where) in terms.items():
                where = where & scored.unsqueeze(1)
                scalars[f"nll_{name}_visible"] = _pooled(term.detach(), where & ~hidden)
                scalars[f"nll_{name}_hidden"] = _pooled(term.detach(), where & hidden)
            batch_days = torch.tensor(max(len(scored), 1), device=device)
            scalars["eligible_fraction"] = eligible.sum() / batch_days
            scalars["mask_infeasible"] = (eligible & torch.from_numpy(infeasible).to(device)).sum() / batch_days
            span_scored = in_span & scored.unsqueeze(1)
            scalars["hidden_fraction"] = (hidden & span_scored).sum() / span_scored.sum().clamp(min=1)
            if not model.training:
                # The information path: the head given another day's token must do worse. Both
                # are batch means over the same days and masks (``val/loss`` is a mean over participants).
                scalars["nll"] = loss.detach()
                order = torch.randperm(len(token), generator=generator).to(token.device)
                shuffled = {k: v.float() for k, v in model.head(token[order], covariates, values[..., 0],
                                                                 present[..., 0]).items()}
                shuffled_day = self.day_loss(self.nll_terms(shuffled, raw.float(), target.float(), present, worn,
                                                            in_span))
                scalars["nll_token_shuffled"] = (shuffled_day * scored).sum() / n_days.clamp(min=1)
            per_day = torch.where(scored, day.detach(), torch.full_like(day, float("nan")))
        return StepOutput(loss, scalars, n_scored, {"nll": per_day})


__all__ = [
    "CHANNELS",
    "INPUT_CHANNELS",
    "MAX_MASK_REDRAWS",
    "STUDENT_T_DF",
    "TARGET_TRANSFORMS",
    "DayReconstruction",
    "draw_day_mask",
]
