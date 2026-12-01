"""The compute ledger -- what a run cost, measured rather than remembered."""

from __future__ import annotations

import time
import typing as t

import torch

from riseup.models.train import device as devices


class Ledger:
    """Wall time, steps, windows and scored entries seen, device and peak memory."""

    def __init__(self, device: torch.device, precision: str) -> None:
        self.device = device
        self.precision = precision
        self.steps = 0
        self.windows = 0
        self.scored_entries = 0
        self.wall_seconds = 0.0
        self._started: float | None = None

    def start(self) -> None:
        self._started = time.perf_counter()

    def stop(self) -> None:
        if self._started is not None:
            self.wall_seconds += time.perf_counter() - self._started
            self._started = None

    def elapsed(self) -> float:
        running = time.perf_counter() - self._started if self._started is not None else 0.0
        return self.wall_seconds + running

    def state_dict(self) -> dict[str, t.Any]:
        return {
            "steps": self.steps,
            "windows": self.windows,
            "scored_entries": self.scored_entries,
            "wall_seconds": self.elapsed(),
        }

    def load_state_dict(self, state: t.Mapping[str, t.Any]) -> None:
        self.steps = int(state["steps"])
        self.windows = int(state["windows"])
        self.scored_entries = int(state["scored_entries"])
        self.wall_seconds = float(state["wall_seconds"])

    def summary(self) -> dict[str, t.Any]:
        return {
            **self.state_dict(),
            "device": devices.device_name(self.device),
            "device_type": self.device.type,
            "precision": self.precision,
            "peak_memory_bytes": devices.peak_memory_bytes(self.device),
            "peak_rss_bytes": devices.peak_rss_bytes(),
            "torch_version": torch.__version__,
        }
