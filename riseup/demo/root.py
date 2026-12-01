"""``DemoRoot``: everything one demo dataset folder holds, in memory, before ``write.write_root`` writes it."""

from __future__ import annotations

import dataclasses
import typing as t

import pandas as pd


@dataclasses.dataclass(frozen=True)
class DemoRoot:
    """One demo root, made by a builder (``riseup.demo.builder(kind).build``) and written by ``write.write_root``.

    Attributes
    ----------
    kind : str
        A ``riseup.demo.KINDS`` entry.
    seed : int
        The seed it was made with.
    description : dict
        ``dataset_description.json``'s content.
    participants : pandas.DataFrame
        The participants file's rows, passing ``tables.participants.check_participants``.
    dictionary : dict
        ``participants.json``, passing ``tables.participants.check_dictionary``.
    settings : dict
        Every value-deciding setting, JSON-able: what the root was made with.
        A root of canonical tables records them in its build record
        (``wearables/_BUILD.json``); a root of recordings has no build record.
    canonical : dict of pandas.DataFrame, optional
        ``{"epochs", "intervals", "daily"}``, each passing its gate, for a root
        delivered as canonical tables.
    epochs_aggregated : pandas.DataFrame, optional
        A second, coarser ``epochs`` table beside ``canonical``'s (as a raw-sensor
        pathway writes one with ``--aggregate-to``), passing the same gate; only
        with ``canonical``.
    sourcedata : callable, optional
        For a root delivered as recordings: a zero-argument callable returning
        a fresh iterator of ``(path, bytes)`` pairs, each path posix and
        relative to the root, beginning ``sourcedata/``, so a root can be
        written without holding every recording at once.
    summary : dict
        JSON-able facts printed after writing: ``participants``, ``sessions``,
        ``days``, ``files``, ``bytes``, and on the longitudinal root ``onsets``
        and ``quality_cases``.

    Raises
    ------
    ValueError
        Unless exactly one of ``canonical`` and ``sourcedata`` is set, or when
        ``epochs_aggregated`` is set without ``canonical``.
    """

    kind: str
    seed: int
    description: dict[str, t.Any]
    participants: pd.DataFrame
    dictionary: dict[str, dict[str, t.Any]]
    settings: dict[str, t.Any]
    canonical: dict[str, pd.DataFrame] | None = None
    sourcedata: t.Callable[[], t.Iterator[tuple[str, bytes]]] | None = None
    summary: dict[str, t.Any] = dataclasses.field(default_factory=dict)
    epochs_aggregated: pd.DataFrame | None = None

    def __post_init__(self) -> None:
        if (self.canonical is None) == (self.sourcedata is None):
            raise ValueError("a demo root holds canonical tables or source recordings: exactly one of the two")
        if self.epochs_aggregated is not None and self.canonical is None:
            raise ValueError("a coarser epochs table belongs beside canonical tables: set canonical too")


__all__ = ["DemoRoot"]
