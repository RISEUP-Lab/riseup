"""The names of the generic ``sourcedata/`` layout, defined once for every pathway.

The dataset-root contract lays a dataset's recordings out as::

    <root>/sourcedata/sub-XX/[ses-YY/]wearable/

one folder per participant, one per session where there are several, and the
modality folder inside. The Axivity pathway reads this layout and nothing else;
the Empatica E4 pathway reads it beside the vendor's own export
(``datasets/e4/fetch.detect_layout``). Each pathway decides what a folder must
hold; what the folders are called is decided here, so the two cannot drift
apart.

Standard library only, like the rest of ``riseup.preprocessing.datasets``'
top level: importing it loads no cohort.
"""

#: The folder under a dataset root holding the recordings exactly as received.
SOURCEDATA_DIR: str = "sourcedata"

#: A participant folder's name starts with this (``sub-001``).
SUBJECT_PREFIX: str = "sub-"

#: A session folder's name starts with this (``ses-01``).
SESSION_PREFIX: str = "ses-"

#: The modality folder holding one session's device files.
MODALITY_DIR: str = "wearable"


__all__ = ["MODALITY_DIR", "SESSION_PREFIX", "SOURCEDATA_DIR", "SUBJECT_PREFIX"]
