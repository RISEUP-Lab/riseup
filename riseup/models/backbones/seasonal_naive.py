"""🛑 The control, not a model: predict the horizon as the same slots one period earlier.

Same weekday last week. It has no parameters, learns nothing, and is the number
every learned forecaster must beat before any claim is made about it --
rest-activity data is strongly weekly, so a model that cannot clear this has
found nothing a calendar does not already give you.

The controls include a naive forecaster, and this is it. It is
registered here, rather than bolted on at reporting time, so that it runs
through the identical loop, loss and objective as everything else: a control
scored by a different code path is not a control.

**It forecasts, and only forecasts.** Within a window the same-weekday
reference of slot ``t`` is slot ``t - period``, which for a seven-day window of
seven-day period exists for no slot at all; and asked to reconstruct the window
it would reproduce it exactly and score zero. So it is registered under the
``forecast`` objective alone and refused under the others, by the registry's
own input-contract check rather than by a special case.

Falls back to the last available slot when the window is shorter than a
period, and forecasts the channel mean where the referenced slot was itself
unobserved (the engine fills an unobserved slot with zero, which after
normalisation is the mean).
"""

from __future__ import annotations

import torch
from torch import nn


class SeasonalNaive(nn.Module):
    """``forecast(values, observed, n_slots)`` -> the slots one period before the horizon.

    Parameters
    ----------
    n_channels, epochs_per_day, window_len : int
        The input shape the engine supplies (``registry.INPUT_SHAPE_KWARGS``).
    period_days : int
        The seasonal period, in days. Seven is the calendar's week.
    """

    def __init__(
        self, n_channels: int, *, epochs_per_day: int, window_len: int, period_days: int = 7
    ) -> None:
        super().__init__()
        if period_days < 1:
            raise ValueError(f"period_days must be at least 1, got {period_days!r}")
        self.period_slots = int(period_days) * int(epochs_per_day)
        # A parameter that is never optimised, so the shared optimiser and
        # checkpoint paths work unchanged on a model with nothing to learn, and
        # `loss.backward()` has a graph to walk. It contributes exactly zero.
        self.register_parameter("_unused", nn.Parameter(torch.zeros(1)))

    def forecast(self, values: torch.Tensor, observed: torch.Tensor, n_slots: int) -> torch.Tensor:
        """``(batch, n_slots, channels)``: slot ``T - period + j`` for horizon slot ``j``.

        For a seven-day window forecasting day 8, that is window day 0 -- the
        same weekday. A multi-day horizon takes the *consecutive* slots from
        there, so day 9 comes from day 1 rather than from day 0 again; repeating
        one day would make the control worse than it should be, which flatters
        every model scored against it.
        """
        n_tokens = values.shape[1]
        start = max(n_tokens - self.period_slots, 0)
        available = values[:, start : start + n_slots]
        if available.shape[1] < n_slots:
            # The window is shorter than one period, so there is no same-weekday
            # reference for the later slots. Hold the last available one: a
            # persistence forecast, which is the honest fallback and still a
            # real control rather than a zero.
            pad = available[:, -1:].expand(-1, n_slots - available.shape[1], -1)
            available = torch.cat([available, pad], dim=1)
        return available + self._unused * 0.0
