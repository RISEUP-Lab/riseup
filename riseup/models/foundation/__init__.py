"""Frozen pre-trained time-series models, used as **embedders** for the supervised trait task.

An embedder turns one unit's array -- *L* days x epochs per day x channels,
with its observed mask -- into a fixed-length vector (an *embedding*), using a
released checkpoint whose weights are never updated. A probe (logistic
regression, ``models/tabular``) is then fitted on those vectors like on any
other table of features. So a foundation
model enters an experiment as a **table model's input source**,
``embeddings:<run_id>``, not as a model of its own.

The modules, top-down:

- :mod:`.catalogue` -- which embedders exist, their licences (from the model
  cards) and their pinned weights. Pure data, no torch: listing it is free.
- :mod:`.weights` -- where a checkpoint is on this machine; downloads only when
  asked.
- :mod:`.base` -- the one interface, :class:`base.Embedder`: ``embed(values,
  mask, *, batch_size, device) -> (n, d)``, how a window is flattened, and the
  rule for a window that cannot be embedded.
- :mod:`.chronos2`, :mod:`.moment`, :mod:`.mantis` -- one adapter per model
  family, each stating how it feeds a missing slot and how it pools.
- :mod:`.chronos3` -- Chronos-3, read as Chronos-2 is (its subclass); in the
  catalogue as ``chronos3_small`` and ``chronos3_tiny``.
- :mod:`.timesfm` -- TimesFM 2.5 through ``transformers``, gaps filled by its
  makers' rule; in the catalogue as ``timesfm_2p5``.
- :mod:`.pat` -- the Pretrained Actigraphy Transformer, ported from Keras
  (:mod:`.pat_network` is its PyTorch network); in the catalogue as
  ``pat_small``, ``pat_medium`` and ``pat_large``.
- :mod:`.standardise` -- the statistics of an input step fitted on people
  (PAT's per-minute z-score), fitted on one job's fit people.
- :mod:`.cache` -- embed a unit grid once, write it into a run directory
  (``runs/predict-<hash>/embeddings/``), read it back as a table.

Importing this package imports nothing heavy; the model packages
(``riseup[foundation]``) and torch load inside the functions that run a model.
"""
