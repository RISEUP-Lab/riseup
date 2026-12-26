"""The outcome contract: label files, their catalogue and frozen participant splits.

A dataset root carries its outcomes (*y*) as files beside the canonical tables
(*X*): ``labels/<labelling>.parquet`` with ``labels/_CATALOGUE.json``, and
``splits/<name>.parquet`` with its freeze record ``splits/<name>.frozen.json``
(the dataset-root contract). This subpackage reads them, gates them,
writes them and draws the splits a study freezes, so every layer above it --
``riseup.models``, the runners, ``riseup.viz`` -- reads one definition.

- ``labels.py`` -- read a labelling (one label file) with an optional
  selection of its states, its ``labelling_id``; the one writer of a label
  file (``labels.write_label_file``) and of the catalogue
  (``labels.write_catalogue``); label rows built from a participants file's
  columns (``labels.label_rows_from_columns``); a states labelling, each
  day's detector state, its role and gate offered to a study that writes one
  (``labels.read_states``, ``labels.write_states_file``).
- ``other_events.py`` -- the other-events table (recorded events outside the
  condition studied, each with its window), its gate, its one writer and its reader;
  ``labels/<labelling>__other_events.parquet``, never a labelling.
- ``control_care.py`` -- the table of the controls' care (what is known of each
  matched control before the start they are matched to), its gate, its one writer and its
  reader; ``splits/<name>_control_care.parquet``, beside the matched sets it describes.
- ``control_windows.py`` -- the table of the controls' windows (dated stretches of the matched
  controls' lives that an analysis reads apart), its gate, its one writer and its reader;
  ``splits/<name>_control_windows.parquet``, beside the matched sets too. What the two tables
  share is in ``_split_tables.py``.
- ``split_files.py`` -- freeze and read a split file and its freeze record
  (``split_files.freeze_split``, the one writer of a split;
  ``split_files.read_frozen_split``), its task sets
  (``split_files.add_subsets``) and its matched sets.
- ``splits.py`` -- pure: the split strategies (``splits.assign``), the draws a
  study freezes (``splits.draw_split``: membership, parts, task sets from
  parts or from fractions), the strata a draw balances on, and
  every fingerprint of a split (``splits.assignment_hash``,
  ``splits.fold_assignment_hash``, ``splits.subset_assignment_hash``,
  ``splits.matched_sets_hash``).

The row-level gate of a label file stays in ``riseup.preprocessing.labeling``
(``labeling.assert_label_file``), beside the label join it shares rules with.

These modules import nothing above ``riseup.preprocessing``, so the dashboard
can read a label file without ``riseup.models``.
``riseup.models.data.labels``,
``riseup.models.data.split_files`` and ``riseup.models.data.splits`` re-export
them and define nothing, for code written against those paths.
"""
