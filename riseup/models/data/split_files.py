"""Re-exports :mod:`riseup.preprocessing.outcomes.split_files`, where the split files' code lives.

Freezing, reading and gating a split file and its freeze record belong to the
outcome contract, which ``riseup.preprocessing`` delivers.
This module defines nothing: every name below is
the object ``riseup.preprocessing.outcomes.split_files`` defines, so there is
one definition. It re-exports the outcome contract under ``riseup.models.data``
for code that imports it from there. New code imports
``riseup.preprocessing.outcomes.split_files``.
"""

from riseup.preprocessing.outcomes.split_files import (
    FOLD_RECORD_KEY,
    MATCHING_RECORD_KEY,
    FROZEN_RECORD_FILENAME,
    FROZEN_RECORD_SUFFIX,
    SPLITS_DIRNAME,
    SUBSETS_FROM_FOLDS,
    SUBSETS_FROM_FRACTIONS,
    SUBSETS_RECORD_KEY,
    SUBSETS_SUPPLIED,
    SUBSET_RECORD_KEY,
    FROZEN_BY,
    FROZEN_BY_EARLIER,
    FROZEN_BY_KEY,
    FrozenSplit,
    add_subsets,
    check_matched_sets,
    freeze_split,
    frozen_by_package,
    frozen_record_file,
    matching_file,
    parts_for_store,
    read_frozen_split,
    read_matched_sets,
    record_file_in_force,
    subsets_from_frozen_folds,
)

__all__ = [
    "FOLD_RECORD_KEY",
    "MATCHING_RECORD_KEY",
    "FROZEN_RECORD_FILENAME",
    "FROZEN_RECORD_SUFFIX",
    "SPLITS_DIRNAME",
    "SUBSETS_FROM_FOLDS",
    "SUBSETS_FROM_FRACTIONS",
    "SUBSETS_RECORD_KEY",
    "SUBSETS_SUPPLIED",
    "SUBSET_RECORD_KEY",
    "FROZEN_BY",
    "FROZEN_BY_EARLIER",
    "FROZEN_BY_KEY",
    "FrozenSplit",
    "add_subsets",
    "check_matched_sets",
    "freeze_split",
    "frozen_by_package",
    "frozen_record_file",
    "matching_file",
    "parts_for_store",
    "read_frozen_split",
    "read_matched_sets",
    "record_file_in_force",
    "subsets_from_frozen_folds",
]
