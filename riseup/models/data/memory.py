"""The memory ceiling an experiment's in-memory inputs are held to, by default.

One number, defined here so that a check reading it loads nothing else.
:mod:`riseup.models.data.arrays` prices an array rung's arrays against it
(``arrays.price_memory``, which re-exports it), and an experiment's planning
compares Ward's distance matrix with it (``experiment.ward_bytes``, in
``descriptive``'s planning check and the clustering preview of ``--dry-run``).
``--memory-limit-gib`` overrides it for one run.

Importing :mod:`~riseup.models.data.arrays` loads torch (through
``models.data.reader``). A clustering experiment's dry run, which runs after
``riseup.preprocessing`` is loaded and needs no torch, reads the ceiling from
here instead: loading torch then would hold it to one CPU thread on macOS
(``models.openmp``). This module imports nothing.
"""

from __future__ import annotations

__all__ = ["MEMORY_LIMIT_BYTES"]

#: Memory the arrays of one ``arrays.assemble`` call may hold, in bytes: the
#: dense hydration and the gathered windows together. 4 GiB leaves room, under a
#: per-operation peak of about 10 GB, for a standardised copy and the training
#: tensors. Provisional; a parameter of ``arrays.assemble``, and of a run
#: (``--memory-limit-gib``).
MEMORY_LIMIT_BYTES: int = 4 * 1024**3
