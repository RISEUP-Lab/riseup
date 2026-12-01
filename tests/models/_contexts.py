"""A recording trial context and its factory, for the tests of what a fit reports.

The fake keeps every ``report(step, scalars, *, epoch=None)`` call it is given,
the scalars materialised at the call, so a test can say which fits reported,
how often, and what. :class:`RecordingFactory` is a ``ContextFactory``:
``(round directory, the round's identity labels) -> context``, keeping every
context it made. Nothing here writes anything.
"""

from __future__ import annotations

import dataclasses
import typing as t


@dataclasses.dataclass
class Call:
    step: t.Any
    scalars: list
    epoch: t.Any


class Recording:
    """A trial context that keeps what it is given."""

    def __init__(self, directory: t.Any = None, labels: t.Any = None) -> None:
        self.directory = directory
        self.labels = labels
        self.calls: list[Call] = []

    def report(self, step, scalars, *, epoch=None) -> None:
        self.calls.append(Call(step=step, scalars=list(scalars), epoch=epoch))


class RecordingFactory:
    """A ``ContextFactory`` keeping each context it made, in order."""

    def __init__(self) -> None:
        self.made: list[Recording] = []

    def __call__(self, directory, labels) -> Recording:
        context = Recording(directory, labels)
        self.made.append(context)
        return context
