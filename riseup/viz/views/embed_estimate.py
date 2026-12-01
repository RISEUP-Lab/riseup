"""How long a foundation model will take to read a study's windows, said before it starts. **Pure.**

A reading (``riseup.run.embed``, one embedding set) is modelled as a fixed cost
plus a cost per window, itself a part per window and a part per measure read::

    seconds = fixed_s + (per_window_s(slots) + per_channel_s(slots) x measures) x windows

``fixed_s`` is what a reading costs whatever its size: starting Python, building
the study's windows and loading the weights, measured on synthetic studies of about two hundred
people and checked on a demo study (a larger study takes longer to build). The
cost per window is the loop over the parts: reading the epochs, the model,
writing. Each model reads one series per measure, so it grows with the
measures: close to in proportion to them for Chronos-2 and MOMENT, and only a
little for MantisV2, whose cost is largely per window. It also grows with how
many values a window holds per measure (its *slots*: a week of hours is 168, a
day of minutes 1,440). Both parts were fitted at each length measured on
readings of one, two and three measures (:attr:`EmbedRates.channels`); between
two lengths measured each part is read off the straight line joining them,
the cost having grown along close to a straight line where it was measured.
**For another number of measures, outside the lengths measured, for a model not
measured, or on a device not measured (a CUDA GPU), there is no estimate**, and
the page shows no time rather than a guess. A reading resumed after a stop is
said at its full time.

The rates are a property of the code and the computer, not of a dataset, as
:mod:`riseup.viz.views.build_estimate`'s are, and were measured on the same
computer (:data:`build_estimate.MEASURED_ON`); the page says so. The device is
the one the reading would use: ``--device auto`` takes a CUDA GPU, then Apple's
MPS, then the processor (``riseup.models.train.device.resolve_device``), which
the dashboard reads once as ``viz.views.machine.Machine.engine``. The estimate
is not adjusted to the computer the app runs on.
"""

from __future__ import annotations

import bisect
import dataclasses

#: The devices measured, as ``viz.views.machine.Machine.engine`` names them.
DEVICES: tuple[str, ...] = ("mps", "cpu")


@dataclasses.dataclass(frozen=True)
class ReadRates:
    """One model's measured reading costs on one device.

    Attributes
    ----------
    fixed_s : float
        Seconds a reading costs whatever its size.
    per_window_s : dict
        Slots per measure -> seconds per window whatever the measures, at each length measured.
    per_channel_s : dict
        Slots per measure -> seconds per window for each measure read, at the same lengths.
    """

    fixed_s: float
    per_window_s: dict[int, float]
    per_channel_s: dict[int, float]


@dataclasses.dataclass(frozen=True)
class EmbedRates:
    """One model's measured reading costs.

    Attributes
    ----------
    devices : dict
        Device (:data:`DEVICES`) -> its :class:`ReadRates`.
    channels : tuple of int
        The numbers of measures the rates were fitted on; another number gets no estimate.
    measured : str
        Where and how the rates were measured, in a sentence.
    checked : str
        The readings the rates were checked against, and how close they came.
    """

    devices: dict[str, ReadRates]
    channels: tuple[int, ...]
    measured: str
    checked: str


_MEASURED: str = ("2026-11-10, Apple M4 Pro (torch on 10 CPU threads; parts written with the key "
                  "columns alone dictionary-encoded): riseup.run.embed on synthetic All of Us, hourly windows of 7, 21 "
                  "and 60 days (168, 504 and 1,440 slots; 9,154, 2,855 and 844 windows of 202 to 223 people) reading "
                  "steps; steps and hr_avg (twice); and steps, hr_avg and n_valid_minutes. Per window, the loop over "
                  "the parts, fitted at each length as a part per window and a part per measure, neither below zero; "
                  "fixed, the median of the readings' whole command less their loop")

#: The numbers of measures every rate below was fitted on.
_CHANNELS: tuple[int, ...] = (1, 2, 3)

#: The measured rates, per catalogue key (``models.foundation.catalogue``), as the readings above gave them. A model
#: with no entry gets no estimate; MOMENT-small reads no window over 512 slots, so it was measured at 168 and 504.
EMBED_RATES: dict[str, EmbedRates] = {
    "chronos2": EmbedRates(
        devices={
            "mps": ReadRates(fixed_s=7.0,
                             per_window_s={168: 0.000045, 504: 0.0, 1440: 0.0},
                             per_channel_s={168: 0.001219, 504: 0.003094, 1440: 0.008302}),
            "cpu": ReadRates(fixed_s=7.1,
                             per_window_s={168: 0.000474, 504: 0.000107, 1440: 0.000012},
                             per_channel_s={168: 0.00137, 504: 0.003807, 1440: 0.009887}),
        },
        channels=_CHANNELS,
        measured=_MEASURED,
        checked="the fit is within 23 % of every reading on MPS and 4 % on the CPU; the line from 168 to 1,440 alone "
                "gives each reading at 504 within 20 % on MPS and 4 % on the CPU; readings of a study of one-day "
                "windows of minutes, with one to three measures, came within 8 % of their modelled times",
    ),
    "mantis_v2": EmbedRates(
        devices={
            "mps": ReadRates(fixed_s=4.1,
                             per_window_s={168: 0.0, 504: 0.000442, 1440: 0.001395},
                             per_channel_s={168: 0.000486, 504: 0.000347, 1440: 0.000278}),
            "cpu": ReadRates(fixed_s=4.1,
                             per_window_s={168: 0.000238, 504: 0.000414, 1440: 0.000951},
                             per_channel_s={168: 0.000477, 504: 0.000517, 1440: 0.000586}),
        },
        channels=_CHANNELS,
        measured=_MEASURED,
        checked="the fit is within 14 % of every reading on MPS and 6 % on the CPU; the line from 168 to 1,440 alone "
                "gives each reading at 504 within 15 % on MPS and 6 % on the CPU; readings of a study of one-day "
                "windows of minutes, with one to three measures, came 6 to 11 % above their modelled times",
    ),
    "moment_small": EmbedRates(
        devices={
            "mps": ReadRates(fixed_s=7.8,
                             per_window_s={168: 0.0, 504: 0.000324},
                             per_channel_s={168: 0.001136, 504: 0.000883}),
            "cpu": ReadRates(fixed_s=8.2,
                             per_window_s={168: 0.0, 504: 0.000268},
                             per_channel_s={168: 0.001628, 504: 0.001613}),
        },
        channels=_CHANNELS,
        measured=_MEASURED,
        checked="the fit is within 22 % of every reading on MPS and 6 % on the CPU; no reading of another length "
                "(it reads no window over 512 slots)",
    ),
}


def _on_line(points: dict[int, float], slots: int) -> float | None:
    """The value at ``slots``: as measured at a length measured, on the straight line between the two lengths
    measured around it, and ``None`` outside them."""
    lengths = sorted(points)
    if not lengths or slots < lengths[0] or slots > lengths[-1]:
        return None
    if slots in points:
        return float(points[slots])
    upper = bisect.bisect_left(lengths, slots)
    low, high = lengths[upper - 1], lengths[upper]
    share = (slots - low) / (high - low)
    return float(points[low] + share * (points[high] - points[low]))


def per_window_seconds(rates: ReadRates, slots: int, n_channels: int) -> float | None:
    """Seconds per window reading ``n_channels`` measures of ``slots`` values each, ``None`` outside the lengths
    measured. **Pure.**"""
    base, each = _on_line(rates.per_window_s, int(slots)), _on_line(rates.per_channel_s, int(slots))
    if base is None or each is None:
        return None
    return base + each * int(n_channels)


def estimate_seconds(embedder: str, *, n_windows: int, slots: int | None, n_channels: int,
                     engine: str | None) -> float | None:
    """How long ``embedder`` will take to read ``n_windows`` windows of ``n_channels`` measures of ``slots`` values
    each on the device ``engine`` (``Machine.engine``), or ``None`` where nothing measured says. **Pure.**"""
    model = EMBED_RATES.get(embedder)
    rates = model.devices.get(str(engine)) if model is not None else None
    if rates is None or slots is None or int(n_channels) not in model.channels:
        return None
    each = per_window_seconds(rates, slots, n_channels)
    return None if each is None else rates.fixed_s + each * int(n_windows)


__all__ = [
    "DEVICES",
    "EMBED_RATES",
    "EmbedRates",
    "ReadRates",
    "estimate_seconds",
    "per_window_seconds",
]
