"""The day tokeniser: one noon-to-noon day of hourly steps, heart rate and wear into one vector, a **day token**.

A *day token* is the vector a day is
summarised into, not the per-slot *token* of the other backbones (one slot of a window). A day of 24 hours goes
through four steps:

- **each hour is embedded** as what was measured, if the hour was worn and visible, plus what kind of
  hour it is (:data:`STATES`), plus where in the day it is;
- **an encoder**, pre-norm transformer layers in which every in-span hour attends to every other and
  an out-of-span hour is invisible;
- **K learned queries pool** the hours into the token, each free to ask about a different part of the
  day, beside a coverage vector κ kept outside the token;
- **a reconstruction head**, training only, maps the token, the hour's position and the day's
  calendar to each hour's predictive distribution. Its scales see only the position and the calendar, so
  everything specific about a day has to pass through the token.

The objective (``models.day_reconstruction``) supplies the facts a day carries -- which values are present,
which hours are worn and in span, which are hidden -- and scores the head's distributions; the states are
built here from those facts, so their vocabulary lives in one place.

**A provisional choice**: a worn hour's values could enter as ``[S, R]``, but on a vendor store a worn hour can
lack its steps value. Each value enters with its own presence flag, ``[S·p_S, R·p_R, p_S, p_R]``, so a missing
value is never read as a zero.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from riseup.models.data import calendar

#: The four states of an hour, in the order of the state table's rows.
STATES: tuple[str, ...] = ("OBS", "OFF", "HID", "OUT")
OBS, OFF, HID, OUT = range(len(STATES))

#: The coverage vector's entries: the worn fraction of the in-span hours over the whole day, the
#: night block and the rest.
COVERAGE: tuple[str, ...] = ("all", "night", "day")


def hour_states(worn: torch.Tensor, in_span: torch.Tensor, hidden: torch.Tensor | None) -> torch.Tensor:
    """``(B, T)`` long: each hour's state (:data:`STATES`) from three facts, out-of-span first."""
    hidden = torch.zeros_like(in_span) if hidden is None else hidden
    state = torch.full(in_span.shape, OUT, dtype=torch.long, device=in_span.device)
    state = torch.where(in_span & hidden, torch.full_like(state, HID), state)
    state = torch.where(in_span & ~hidden & worn, torch.full_like(state, OBS), state)
    return torch.where(in_span & ~hidden & ~worn, torch.full_like(state, OFF), state)


def coverage(worn: torch.Tensor, in_span: torch.Tensor, night: torch.Tensor) -> torch.Tensor:
    """``(B, 3)``: the worn fraction of the in-span hours over :data:`COVERAGE`; NaN where there are none."""
    columns = []
    for part in (torch.ones_like(night), night, ~night):
        held = (in_span & part).sum(dim=1)
        worn_held = (worn & in_span & part).sum(dim=1)
        columns.append(torch.where(held > 0, worn_held / held.clamp(min=1), torch.full_like(held, float("nan"),
                                                                                              dtype=torch.float)))
    return torch.stack(columns, dim=1).float()


def _mlp(d_in: int, d_hidden: int, d_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_in, d_hidden), nn.GELU(), nn.Linear(d_hidden, d_out))


class DayReconstructionHead(nn.Module):
    """``(token, covariates, steps_in, steps_present) -> each hour's predictive parameters``.

    Deliberately shallow: a clever head could make up for a lazy token. Locations read the token; the
    log-scales read only the hour's position and the calendar.
    """

    def __init__(self, *, d_day: int, d_head: int, n_covariates: int, epochs_per_day: int) -> None:
        super().__init__()
        self.position = nn.Embedding(epochs_per_day, d_head)
        self.covariates = nn.Linear(n_covariates, d_head)
        self.location = _mlp(d_day + 2 * d_head, d_head, d_head)
        self.dispersion = _mlp(2 * d_head, d_head, d_head)
        # wear logit, hurdle logit and the steps Gaussian's mean, from the full representation
        self.wear = nn.Linear(d_head, 1)
        self.hurdle = nn.Linear(d_head, 1)
        self.steps_mean = nn.Linear(d_head, 1)
        # heart rate's mean reads the representation and that hour's own observed steps
        self.hr_mean = _mlp(d_head + 2, d_head, 1)
        # the log-scales, from the covariate-only representation
        self.steps_log_scale = nn.Linear(d_head, 1)
        self.hr_log_scale = nn.Linear(d_head, 1)

    def forward(
        self,
        token: torch.Tensor,
        covariates: torch.Tensor,
        steps_in: torch.Tensor,
        steps_present: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        batch, slots = steps_in.shape
        position = self.position.weight.unsqueeze(0).expand(batch, slots, -1)
        phi = self.covariates(covariates).unsqueeze(1).expand(-1, slots, -1)
        g = self.location(torch.cat([token.unsqueeze(1).expand(-1, slots, -1), position, phi], dim=-1))
        g_cov = self.dispersion(torch.cat([position, phi], dim=-1))
        present = steps_present.to(g.dtype)
        hr_in = torch.cat([g, (steps_in * present).unsqueeze(-1), present.unsqueeze(-1)], dim=-1)
        return {
            "wear_logit": self.wear(g).squeeze(-1),
            "hurdle_logit": self.hurdle(g).squeeze(-1),
            "steps_mean": self.steps_mean(g).squeeze(-1),
            "steps_log_scale": self.steps_log_scale(g_cov).squeeze(-1),
            "hr_mean": self.hr_mean(hr_in).squeeze(-1),
            "hr_log_scale": self.hr_log_scale(g_cov).squeeze(-1),
        }


class DayTokeniser(nn.Module):
    """``(values, present, worn, in_span, night, covariates, hidden) -> (token, κ, the head's parameters)``.

    Parameters
    ----------
    n_channels, epochs_per_day, window_len : int
        The input shape the engine supplies (``registry.INPUT_SHAPE_KWARGS``). v1 reads one hourly day of two
        channels, ``steps`` then ``hr_avg``: anything else is refused, since the head's likelihoods are
        written for exactly those.
    d_model, n_layers, n_heads, dropout : optional
        The encoder (*provisional* 128, 4, 4).
    n_queries : int, optional
        The pooling queries, K (*provisional* 4).
    d_day : int, optional
        The day token's width, d_h (*provisional* 64). Not ``d_token``: no flag may name a token (a W&B one).
    d_head : int, optional
        The reconstruction head's width (this module's choice).
    """

    def __init__(
        self,
        n_channels: int,
        *,
        epochs_per_day: int,
        window_len: int,
        d_model: int = 128,
        n_layers: int = 4,
        n_heads: int = 4,
        dropout: float = 0.1,
        n_queries: int = 4,
        d_day: int = 64,
        d_head: int = 128,
    ) -> None:
        super().__init__()
        if n_channels != 2 or window_len != 1 or epochs_per_day != 24:
            raise ValueError(
                "the day tokeniser reads one hourly day of steps and hr_avg (n_channels 2, window_len 1, "
                f"24 slots a day), got n_channels {n_channels}, window_len {window_len}, {epochs_per_day} slots"
            )
        if d_model % n_heads:
            raise ValueError(f"d_model ({d_model}) must divide by n_heads ({n_heads})")
        self.d_model, self.d_day = d_model, d_day
        # hour embedding: what was measured, what kind of hour, and when. The state and the position
        # start on one scale (``nn.Embedding``'s, as ``backbones.embedding`` does): a day's token is told a
        # morning from an evening by where its hours were, which a position drowned by the state could not say.
        self.values = _mlp(2 * n_channels, d_model, d_model)
        self.state = nn.Embedding(len(STATES), d_model)
        self.position = nn.Embedding(epochs_per_day, d_model)
        # encoder
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        # pooling: K learned queries over the hours, then one projection to the token
        self.queries = nn.Parameter(torch.zeros(n_queries, d_model))
        nn.init.normal_(self.queries, std=0.02)
        self.query = nn.Linear(d_model, d_model, bias=False)
        self.key = nn.Linear(d_model, d_model, bias=False)
        self.value = nn.Linear(d_model, d_model, bias=False)
        self.out = nn.Linear(n_queries * d_model, d_day)
        self.head = DayReconstructionHead(d_day=d_day, d_head=d_head, n_covariates=len(calendar.DAY_COVARIATES),
                                          epochs_per_day=epochs_per_day)

    def encode(
        self,
        values: torch.Tensor,
        present: torch.Tensor,
        worn: torch.Tensor,
        in_span: torch.Tensor,
        night: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(token (B, d_day), κ (B, 3))`` of days ``(B, T, 2)``; ``values`` finite, ``present`` its flags."""
        state = hour_states(worn, in_span, hidden)
        observed = (state == OBS).unsqueeze(-1).to(values.dtype)
        flags = present.to(values.dtype)
        measured = self.values(torch.cat([values * flags, flags], dim=-1)) * observed
        x = measured + self.state(state) + self.position.weight.unsqueeze(0)
        # An out-of-span hour cannot be attended to. A day with no in-span hour would mask every key
        # and fill the softmax with NaN; it attends to everything instead, and its token is never scored.
        out = state == OUT
        out = out & out.logical_not().any(dim=1, keepdim=True)
        h = self.norm(self.encoder(x, src_key_padding_mask=out))
        keys, vals = self.key(h), self.value(h)
        scores = torch.einsum("kd,btd->bkt", self.query(self.queries), keys) / math.sqrt(self.d_model)
        scores = scores.masked_fill(out.unsqueeze(1), float("-inf"))
        pooled = torch.einsum("bkt,btd->bkd", scores.softmax(dim=-1), vals)
        token = self.out(pooled.flatten(1))
        return token, coverage(worn, in_span, night)

    def forward(
        self,
        values: torch.Tensor,
        present: torch.Tensor,
        worn: torch.Tensor,
        in_span: torch.Tensor,
        night: torch.Tensor,
        covariates: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        token, kappa = self.encode(values, present, worn, in_span, night, hidden)
        return token, kappa, self.head(token, covariates, values[..., 0], present[..., 0])


__all__ = ["COVERAGE", "STATES", "DayReconstructionHead", "DayTokeniser", "coverage", "hour_states"]
