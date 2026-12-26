"""RISE UP preprocessing package.

Re-exports the functions a user calls. ``extract_epochs`` and
``extract_classical_features`` compute in memory; ``extract_canonical_tables`` builds a
store and is what the raw-sensor runners call; ``read_canonical_tables`` reads a
dataset's canonical tables back. The errors those functions raise by a name of their own
(``SchemaError``, ``ParticipantRefused``, ``OverBudget``) are here too, to catch by name.
Internal modules are implementation detail behind them.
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
from riseup.preprocessing.io.budget import OverBudget  # noqa: E402
from riseup.preprocessing.io.canonical import read_canonical_tables, write_canonical_tables  # noqa: E402
from riseup.preprocessing.io.features import list_feature_sets, read_feature_tables  # noqa: E402
from riseup.preprocessing.outcomes.labels import list_labellings, read_labelling, write_label_file  # noqa: E402
from riseup.preprocessing.outcomes.split_files import freeze_split, list_splits, read_frozen_split  # noqa: E402
from riseup.preprocessing.provenance import ParticipantRefused  # noqa: E402
from riseup.preprocessing.schema import (  # noqa: E402
    SchemaError,
    assert_canonical_daily,
    assert_canonical_epochs,
    assert_canonical_intervals,
    assert_canonical_sessions,
)
from riseup.preprocessing.tables.covariates import check_covariates, read_covariates  # noqa: E402
from riseup.preprocessing.tables.daily import build_daily_table  # noqa: E402
from riseup.preprocessing.tables.epochs import aggregate_epochs, wear_from_coverage  # noqa: E402
from riseup.preprocessing.tables.participants import read_participants, validate_participants_file  # noqa: E402
from riseup.preprocessing.windowing.features.circadian.cosinor import (  # noqa: E402
    fit_cosinor_profile,
    fit_cosinor_series,
)
from riseup.preprocessing.windowing.features.circadian.nonparametric import (  # noqa: E402
    compute_is,
    compute_iv,
    compute_l5_m10,
    compute_ra,
)

__all__ = [
    "OverBudget",
    "ParticipantRefused",
    "SchemaError",
    "aggregate_epochs",
    "assert_canonical_daily",
    "assert_canonical_epochs",
    "assert_canonical_intervals",
    "assert_canonical_sessions",
    "build_daily_table",
    "check_covariates",
    "compute_is",
    "compute_iv",
    "compute_l5_m10",
    "compute_ra",
    "extract_canonical_tables",
    "extract_classical_features",
    "extract_epochs",
    "fit_cosinor_profile",
    "fit_cosinor_series",
    "freeze_split",
    "list_feature_sets",
    "list_labellings",
    "list_splits",
    "read_canonical_tables",
    "read_covariates",
    "read_feature_tables",
    "read_frozen_split",
    "read_labelling",
    "read_participants",
    "validate_participants_file",
    "wear_from_coverage",
    "write_canonical_tables",
    "write_label_file",
]
