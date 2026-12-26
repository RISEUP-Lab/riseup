"""On-disk formats for the canonical tables.

Unlike ``datasets/`` (one adapter per dataset, each knowing exactly one
native format), this subpackage has no per-dataset code: every dataset's
canonical tables, whichever adapter produced them, are read and written by the
same code from here on.

- ``canonical.py`` -- **the canonical table store**: read *and* write
  ``<root>/wearables/``, single-file or sharded.
  This is the package's on-disk layout, and the one writer of ``wearables/``
  but its ``qc/`` folder.
- ``features.py`` -- **the derived feature store**: ``<root>/features/<config>/``,
  sharded, the configuration in the path.
- ``qc_summary.py`` -- **the per-participant quality record** every raw-sensor runner
  writes into ``wearables/qc/``: one shape, one writer.
- ``paths.py``, ``tree.py``, ``budget.py`` -- local-path/bucket algebra, store
  sizes from listings, and the byte budget on top of them.
"""
