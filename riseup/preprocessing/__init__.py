"""RISE UP preprocessing package.

Re-exports three entry points. Two are for callers, the public contract:
``extract_epochs`` and ``extract_classical_features``. The third,
``extract_canonical_tables``, is for building a store and is what the raw-sensor
runners call. Internal modules are implementation detail behind them.
"""

from riseup.preprocessing._lightgbm import stand_in_if_unloadable

# Before anything below imports scikit-digital-health, which imports LightGBM: where LightGBM's
# native library cannot load (macOS without libomp), a placeholder stands in for it
# (riseup/preprocessing/_lightgbm.py).
stand_in_if_unloadable()

from riseup.preprocessing.sensors_extraction import (  # noqa: E402
    extract_canonical_tables,
    extract_classical_features,
    extract_epochs,
)

__all__ = ["extract_canonical_tables", "extract_classical_features", "extract_epochs"]
