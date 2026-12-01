"""Re-exports :mod:`riseup.preprocessing.outcomes.labels`, where the label files' code lives.

Reading, gating and writing a label file and the label catalogue belong to the
outcome contract, which ``riseup.preprocessing`` delivers.
This module defines nothing: every name below is
the object ``riseup.preprocessing.outcomes.labels`` defines, so there is one
definition. It re-exports the outcome contract under ``riseup.models.data``
for code that imports it from there. New code imports
``riseup.preprocessing.outcomes.labels``.
"""

from riseup.preprocessing.outcomes.labels import (
    CATALOGUE_FILENAME,
    LABELS_DIRNAME,
    BuiltLabels,
    Labelling,
    OCCASION_PREFIX,
    PLACED_BY_SESSIONS_TABLE,
    PLACED_BY_SESSION_ID,
    PLACED_BY_SPAN,
    RESERVED_SUFFIXES,
    STATE_SEPARATOR,
    kept_states,
    label_rows_from_columns,
    label_rows_from_participants,
    labelling_id,
    list_labellings,
    read_catalogue,
    read_labelling,
    selections_of,
    write_catalogue,
    write_label_file,
)

__all__ = [
    "CATALOGUE_FILENAME",
    "LABELS_DIRNAME",
    "BuiltLabels",
    "Labelling",
    "OCCASION_PREFIX",
    "PLACED_BY_SESSIONS_TABLE",
    "PLACED_BY_SESSION_ID",
    "PLACED_BY_SPAN",
    "RESERVED_SUFFIXES",
    "STATE_SEPARATOR",
    "kept_states",
    "label_rows_from_columns",
    "label_rows_from_participants",
    "labelling_id",
    "list_labellings",
    "read_catalogue",
    "read_labelling",
    "selections_of",
    "write_catalogue",
    "write_label_file",
]
