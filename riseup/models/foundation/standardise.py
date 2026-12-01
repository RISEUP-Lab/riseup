"""Input statistics fitted on people: the published per-position z-score, fitted on one job's fit people.

Some frozen networks were pre-trained on input standardised **across people**:
PAT's authors scaled a ``(people, minutes)`` matrix column by column with
scikit-learn's ``StandardScaler`` (``foundation/pat.py``). Such an embedder
declares it (``base.Embedder.FITTED_INPUT = "per_position_zscore"``); the
embeddings cache (``foundation/cache.py``) fits the statistics here and hands
them over (``base.Embedder.use_statistics``); the embedder applies them.

The rule
--------
Position *p* of channel *c* is slot *p* of that channel's flattened window
(``base.Embedder.to_series``): windows are whole calendar days, so *p* is
minute ``p % 1440`` of day ``p // 1440`` at one value a minute. Per (*c*, *p*),
over the observed slots of the windows of the people the statistics are
fitted on, **each person counts once**: person *i*'s *n_ip* observed values
at *p* each weigh ``1 / n_ip``, so

- ``mean = (1 / N_p) * sum_i (1 / n_ip) * sum_w x``, and
- ``var = (1 / N_p) * sum_i (1 / n_ip) * sum_w x**2 - mean**2`` (``ddof = 0``),

over the *N_p* people observed at *p*. With one fully observed window per
person (the published data: one week each) this is ``StandardScaler.fit``. A
standard deviation of zero is used as one (:attr:`PositionStatistics.scale`;
``StandardScaler``'s convention for a constant column).

Who the people are is decided outside this module: in an experiment, the
people one job is fitted on (``models.experiment._job_fit_people``), never
those it chooses on or predicts.

Refused
-------
A channel no person was observed on at all (named), and a position no person
was observed at (counted): a value there could not be standardised, and
leaving it out silently would make data look like absence.

In bounded memory
-----------------
:class:`PersonMoments` reads windows in the grid's order (sorted by
participant), part by part: a person's sums carry across a part boundary and
are folded into the population when their last window has passed. Memory is
three ``(channels, positions)`` arrays per person and per population.
"""

from __future__ import annotations

import dataclasses
import hashlib
import typing as t

import numpy as np
import pandas as pd

from riseup.models.foundation import base

#: The step this module fits (``base.FITTED_INPUTS``).
METHOD: str = "per_position_zscore"
#: How people are weighted: each counts once at every position (module docstring).
WEIGHTING: str = "person"


@dataclasses.dataclass(frozen=True, eq=False)
class PositionStatistics:
    """A mean and a standard deviation per channel per position of the window.

    Attributes
    ----------
    mean, sd : ndarray, shape (n_channels, series_length)
        Finite; ``sd`` not negative. A standard deviation of zero is used as
        one (:attr:`scale`). Stored as read-only float64 copies.
    """

    mean: np.ndarray
    sd: np.ndarray

    def __post_init__(self) -> None:
        mean = np.array(self.mean, dtype=np.float64)
        sd = np.array(self.sd, dtype=np.float64)
        if mean.ndim != 2 or mean.shape != sd.shape:
            raise base.EmbedderError(f"position statistics must be two (channels, minutes) arrays of one shape, "
                                     f"got {mean.shape} and {sd.shape}")
        if not (np.isfinite(mean).all() and np.isfinite(sd).all()) or (sd < 0).any():
            raise base.EmbedderError("position statistics must be finite, and no standard deviation negative")
        mean.setflags(write=False)
        sd.setflags(write=False)
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "sd", sd)

    @property
    def scale(self) -> np.ndarray:
        """What each value is divided by: ``sd``, with zero replaced by one."""
        return np.where(self.sd > 0, self.sd, 1.0)

    def digest(self) -> str:
        """A SHA-256 of the shape and both arrays: what a record can name the statistics by."""
        hasher = hashlib.sha256(repr(self.mean.shape).encode("utf-8"))
        hasher.update(np.ascontiguousarray(self.mean).tobytes())
        hasher.update(np.ascontiguousarray(self.sd).tobytes())
        return hasher.hexdigest()


class PersonMoments:
    """Person-weighted first and second moments per (channel, position), fed window by window.

    Parameters
    ----------
    n_channels, length : int
        The shape of one window's series: ``(n_channels, length)``.
    """

    def __init__(self, n_channels: int, length: int) -> None:
        shape = (int(n_channels), int(length))
        self._shape = shape
        self._mean_sum = np.zeros(shape)  # sum over people of their mean at p
        self._square_sum = np.zeros(shape)  # sum over people of their mean square at p
        self._people = np.zeros(shape, dtype=np.int64)  # people observed at p
        self._person: str | None = None
        self._sum = np.zeros(shape)
        self._square = np.zeros(shape)
        self._count = np.zeros(shape, dtype=np.int64)
        self._closed: set[str] = set()

    @property
    def n_people(self) -> int:
        """People whose windows have been read so far, the current one included."""
        return len(self._closed) + (self._person is not None)

    def update(self, participant_ids: t.Sequence[str], series: np.ndarray, observed: np.ndarray) -> None:
        """Add windows: ``series`` and ``observed`` of shape ``(n, n_channels, length)``, in participant order.

        A participant's windows must come together (across calls too): one seen
        again after another's is refused, since their sums were already closed.
        """
        ids = np.asarray([str(p) for p in participant_ids], dtype=object)
        if series.shape != observed.shape or series.shape[1:] != self._shape or len(ids) != series.shape[0]:
            raise base.EmbedderError(f"windows must be (n, {self._shape[0]}, {self._shape[1]}) with one id each, got "
                                     f"{series.shape}, {observed.shape} and {len(ids)} ids")
        if not len(ids):
            return
        values = np.where(observed, series.astype(np.float64), 0.0)
        starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
        for start, end in zip(starts, np.r_[starts[1:], len(ids)]):
            person = ids[start]
            if person != self._person:
                self._close()
                if person in self._closed:
                    raise base.EmbedderError(f"participant {person}'s windows are not together: the windows must "
                                             "come in participant order")
                self._person = person
            chunk = values[start:end]
            self._sum += chunk.sum(axis=0)
            self._square += (chunk * chunk).sum(axis=0)
            self._count += observed[start:end].sum(axis=0)

    def _close(self) -> None:
        if self._person is None:
            return
        seen = self._count > 0
        self._mean_sum[seen] += self._sum[seen] / self._count[seen]
        self._square_sum[seen] += self._square[seen] / self._count[seen]
        self._people += seen
        self._closed.add(self._person)
        self._person = None
        self._sum[...] = 0.0
        self._square[...] = 0.0
        self._count[...] = 0

    def finalise(self, channels: t.Sequence[str]) -> tuple[PositionStatistics, np.ndarray]:
        """The statistics and the people observed at each position, ``(n_channels, length)``.

        Raises
        ------
        base.EmbedderError
            No window read; a channel no person was observed on (named); a
            position no person was observed at (counted, per channel).
        """
        self._close()
        channels = list(channels)
        if len(channels) != self._shape[0]:
            raise base.EmbedderError(f"{len(channels)} channel name(s) for {self._shape[0]} channel(s)")
        if not self._closed:
            raise base.EmbedderError("no window to fit the input statistics on")
        never = [c for c, people in zip(channels, self._people) if not people.any()]
        if never:
            raise base.EmbedderError(
                f"channel(s) {never} were never recorded in the windows of the {len(self._closed)} people the input "
                "statistics are fitted on: they cannot be standardised. Leave them out of the set")
        empty = {c: int((people == 0).sum()) for c, people in zip(channels, self._people) if (people == 0).any()}
        if empty:
            raise base.EmbedderError(
                f"positions of the window where none of the {len(self._closed)} people the input statistics are "
                f"fitted on was observed, per channel: {empty} (of {self._shape[1]}). A value there could not be "
                "standardised")
        mean = self._mean_sum / self._people
        variance = np.clip(self._square_sum / self._people - mean * mean, 0.0, None)
        return PositionStatistics(mean=mean, sd=np.sqrt(variance)), self._people.copy()


def to_frame(statistics: PositionStatistics, n_people: np.ndarray, channels: t.Sequence[str]) -> pd.DataFrame:
    """The statistics as a long table (``models.schema.STANDARDISATION_COLUMNS``): one row per channel and position."""
    n_channels, length = statistics.mean.shape
    return pd.DataFrame({
        "channel": pd.array(np.repeat(np.asarray(list(channels), dtype=object), length), dtype="string"),
        "position": np.tile(np.arange(length, dtype=np.int64), n_channels),
        "mean": statistics.mean.reshape(-1),
        "sd": statistics.sd.reshape(-1),
        "n_people": np.asarray(n_people, dtype=np.int64).reshape(-1),
    })


def from_frame(frame: pd.DataFrame, channels: t.Sequence[str], length: int) -> PositionStatistics:
    """The statistics a run stored (:func:`to_frame`), in ``channels``' order; refused when they do not fit."""
    channels = list(channels)
    if sorted(set(frame["channel"])) != sorted(channels) or len(frame) != len(channels) * int(length):
        raise base.EmbedderError(f"the stored input statistics hold {len(frame)} row(s) for channel(s) "
                                 f"{sorted(set(frame['channel']))}; this run reads {channels} over {length} positions")
    ordered = frame.set_index(["channel", "position"]).loc[
        pd.MultiIndex.from_product([channels, range(int(length))])]
    shape = (len(channels), int(length))
    return PositionStatistics(mean=ordered["mean"].to_numpy().reshape(shape),
                              sd=ordered["sd"].to_numpy().reshape(shape))


__all__ = ["METHOD", "WEIGHTING", "PersonMoments", "PositionStatistics", "from_frame", "to_frame"]
