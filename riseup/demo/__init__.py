"""Synthetic demo datasets: invented people and invented data, made on the user's own machine for learning RISE UP.

Three kinds of **demo root** (a dataset folder ``python -m riseup.run.demo``
writes):

- ``longitudinal``: shaped like a consumer-wristband cohort followed for
  months in daily life, delivered already as canonical tables (hourly steps
  and heart rate, nights, days): the modelling demo (classification,
  regression, clustering);
- ``episodic``: shaped like a wrist-sensor study with a short recording at
  each of four visits a month apart, delivered already as the canonical tables
  that sensor's processing writes: modelling an episodic study;
- ``sessions``: shaped like a wrist-sensor study of short recordings, written
  in the device's own export format: the processing demo.

Every effect in them is planted, moderate, seeded and documented, and has no
clinical meaning. The generators are pure (seeded; they return frames and
bytes and write nothing); ``write.write_root`` is the one writer. Nothing in
the package imports this package but its runner, ``riseup.run.demo``.

Importing ``riseup.demo`` loads nothing heavier than the standard library:
a builder is resolved by its module path (:func:`builder`) when a root is made.
"""

from __future__ import annotations

import importlib
import types

#: Each kind's builder module, resolved when needed (:func:`builder`). Each exposes ``N_PARTICIPANTS``,
#: ``DEFAULT_SEED``, ``build(seed, *, n_participants, **sizes) -> DemoRoot`` and ``estimate(n_participants)``.
BUILDERS: dict[str, str] = {"episodic": "riseup.demo.episodic", "longitudinal": "riseup.demo.longitudinal",
                             "sessions": "riseup.demo.sessions"}

#: The kinds, sorted: the runner's ``--kind`` choices.
KINDS: tuple[str, ...] = tuple(sorted(BUILDERS))

#: The most people the runner makes of each kind (``--participants``). The longitudinal root holds every
#: person's hourly rows in memory until its one write: 480 people peaked at 1.8 GB on the reference laptop (0.8 GB
#: at the default 120). The episodic root holds every person's minute rows likewise, about 8 MiB a person: 160
#: people peaked at 1.6 GiB (1.0 GiB at the default 80). The sessions root makes one recording at a time, so its
#: bound is the disk and the time to process it: 40 recordings are about 4.4 GB, and about an hour to process with
#: every sensor.
MAX_PARTICIPANTS: dict[str, int] = {"episodic": 160, "longitudinal": 480, "sessions": 40}

#: The key of ``dataset_description.json`` that names a demo root: its kind, seed and number of people. Written by
#: each builder, read by the runner alone.
DEMO_KEY: str = "RISEUPDemo"


def duration_words(seconds: float) -> str:
    """An estimated duration in words: ``about 25 s`` (to 5 s), ``about 13 min``, ``about 1.5 h``."""
    if seconds < 90:
        return f"about {max(5, int(round(seconds / 5.0)) * 5)} s"
    if seconds < 90 * 60:
        return f"about {int(round(seconds / 60.0))} min"
    return f"about {seconds / 3600.0:.1f} h"


def builder(kind: str) -> types.ModuleType:
    """The builder module of ``kind``.

    Raises
    ------
    KeyError
        An unknown kind, naming :data:`KINDS`.
    """
    if kind not in BUILDERS:
        raise KeyError(f"unknown demo kind {kind!r}; the kinds are {', '.join(KINDS)}")
    return importlib.import_module(BUILDERS[kind])


__all__ = ["BUILDERS", "DEMO_KEY", "KINDS", "MAX_PARTICIPANTS", "builder", "duration_words"]
