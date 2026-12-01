"""Interval aggregation of scalars -- **with the number of participants behind each value**.

A logged value is a statistic over the people whose windows produced it. The
meter therefore carries the set of distinct ``participant_id``s seen in the
interval, and every :class:`Scalar` it emits says how many there were. That
count is what an *export* (``logging/wandb_sink.py``) checks against
``schema.DISCLOSURE_FLOOR`` (``schema.exceeds_floor``: sent only over more
participants than the floor); the local record keeps everything.

Tensors are accumulated on their device and moved once per interval, so
logging costs no per-step synchronisation.

The module imports no torch: :class:`Scalar` is also what a table model's fit
reports through its trial context (``train/context.py``), and a table-only
experiment never loads torch (``riseup.run.experiment``). :class:`ScalarMeter`
is handed tensors and calls only their own methods.
"""

from __future__ import annotations

import typing as t

if t.TYPE_CHECKING:  # pragma: no cover
    import torch


class Scalar(t.NamedTuple):
    """One logged value.

    ``n_participants`` is the number of distinct participants it was computed
    over, or ``None`` for a value that is not a statistic of anyone's data (a
    learning rate, a throughput).
    """

    name: str
    value: float
    step: int
    n_participants: int | None


class ScalarMeter:
    """Mean of each scalar over an interval, one weight per update it appeared in."""

    def __init__(self) -> None:
        self._sums: dict[str, torch.Tensor] = {}
        self._counts: dict[str, int] = {}
        self._participants: set[str] = set()

    def update(
        self, scalars: t.Mapping[str, torch.Tensor], participant_ids: t.Iterable[str]
    ) -> None:
        for name, value in scalars.items():
            value = value.detach()
            self._sums[name] = self._sums[name] + value if name in self._sums else value.clone()
            self._counts[name] = self._counts.get(name, 0) + 1
        self._participants.update(map(str, participant_ids))

    def __len__(self) -> int:
        return max(self._counts.values(), default=0)

    def flush(self, *, prefix: str, step: int) -> list[Scalar]:
        """The interval's means as ``<prefix>/<name>``, then reset."""
        n_participants = len(self._participants)
        emitted = [
            Scalar(
                f"{prefix}/{name}", float(total.item()) / self._counts[name], step, n_participants
            )
            for name, total in self._sums.items()
        ]
        self._sums, self._counts, self._participants = {}, {}, set()
        return emitted
