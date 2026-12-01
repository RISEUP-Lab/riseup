"""Label files in Explore ▸ Cohort: keep the people a label file gives a category, and split a measure by one.

A dataset's outcomes are its **label files** (``labels/<name>.parquet`` and
their catalogue, ``outcomes/labels``): which category each person was in, per
recording session (session mode) or over dated periods (span mode). A dataset may keep
every condition there and none in its participants file, so a Cohort page
reading only the participants file could ask nothing about them. This module offers each label file the way
the participants file's columns are offered:

- **as a condition** (:func:`people_with`): keep the people with at least one
  recording session or period labelled one of the chosen categories, wherever it falls;
- **as a split** (:func:`state_per_person`): each person's one category, with the
  people the file gives more than one category in a group of their own, as a
  participants column's "Differs between visits", and the people it gives
  none in another.

**In the dashboard's words** (Study design's): a label file holds **categories**
(the code calls them states, ``label_state``) and a row is **a label per
recording session** or **per period of dates** (``viz.views.model.MODE_WORDS``).

Files are read through the outcome gate (``labels.read_labelling``), as a
task reads them, and listed by ``viz.views.model.label_files``, which the
Study design tab lists them with. Only a **state** file is offered: a value file
(a number per recording session) holds no categories to choose. A file the gate refuses is not
offered, and the page counts it; the Study design tab says why. Counts are exact.
"""

from __future__ import annotations

import dataclasses
import typing as t

import pandas as pd

from riseup.preprocessing import schema
from riseup.preprocessing.io import paths
from riseup.preprocessing.outcomes import labels as labels_io
from riseup.viz.views import cohort as cohort_view
from riseup.viz.views import model as model_view
from riseup.viz.words import plural

#: A label file's option in the Cohort tab's column picker and split list:
#: this prefix, then the file's name. A participants column is never offered
#: with it, since ``labels/`` names a folder of the root, not a column.
OPTION_PREFIX: str = f"{labels_io.LABELS_DIRNAME}/"

#: A person a label file gives more than one category, as a group of their own.
SEVERAL_GROUP: str = "More than one category"
#: A person a label file gives no category, as a group of their own.
UNLABELLED_GROUP: str = "No label in this file"

#: What one row of a label file is, in Study design's words: the one map.
MODE_WORDS: dict[str, str] = model_view.MODE_WORDS


def categories_words(n: int) -> str:
    """A count of a label file's categories: ``"2 categories"``."""
    return plural(n, "category", "categories")


def option(name: str) -> str:
    """A label file's option: ``labels/<name>``."""
    return f"{OPTION_PREFIX}{name}"


def is_option(value: t.Any) -> bool:
    """Whether a picker's value names a label file rather than a participants column."""
    return isinstance(value, str) and value.startswith(OPTION_PREFIX)


def name_of(value: str) -> str:
    """The label file an option names."""
    if not is_option(value):
        raise ValueError(f"{value!r} does not name a label file (no {OPTION_PREFIX!r} prefix).")
    return value[len(OPTION_PREFIX):]


@dataclasses.dataclass(frozen=True)
class Offered:
    """The label files the Cohort tab can use, and how many it cannot.

    Attributes
    ----------
    files : tuple of viz.views.model.LabelFile
        Readable state files with at least one state, by name.
    n_unreadable : int
        Files the outcome gate refuses (the Study design tab says why).
    n_value : int
        Readable value files: a score per visit, no states to choose.
    """

    files: tuple[model_view.LabelFile, ...]
    n_unreadable: int
    n_value: int

    def get(self, name: str) -> model_view.LabelFile:
        for f in self.files:
            if f.name == name:
                return f
        raise KeyError(f"{name!r} is not a label file the Cohort tab offers.")


def offered(files: t.Sequence[model_view.LabelFile]) -> Offered:
    """The label files to offer, from ``viz.views.model.label_files``. **Pure.**"""
    usable = tuple(f for f in files if f.problem is None and f.kind == "state" and f.states)
    return Offered(
        files=usable,
        n_unreadable=sum(1 for f in files if f.problem is not None),
        n_value=sum(1 for f in files if f.problem is None and f.kind == "value"),
    )


def offered_words(o: Offered) -> str | None:
    """What the picker cannot offer, in one line; ``None`` when it offers every file."""
    parts = []
    if o.n_unreadable:
        parts.append(f"{plural(o.n_unreadable, 'label file')} could not be read (the Study design tab says why)")
    if o.n_value:
        parts.append(f"{plural(o.n_value, 'label file')} holding a number rather than categories "
                     f"{'is' if o.n_value == 1 else 'are'} not offered")
    return "; ".join(parts) + "." if parts else None


def file_words(f: model_view.LabelFile) -> str:
    """How the picker names a label file: its name, its description's title, what a row is, its categories."""
    title = cohort_view.short_title(f.description) if f.description else None
    head = f"{f.name}: {title}" if title else f.name
    return (f"{head} · label file · {MODE_WORDS.get(f.mode or '', f.mode or '')} · "
            f"{categories_words(len(f.states))}")


def state_words(state: model_view.LabelState) -> str:
    """A category as a picker offers it: its description, else its name, and the people it holds."""
    n = state.n_participants
    return f"{state.description or state.state} · {n:,} {'person' if n == 1 else 'people'}"


def state_name_words(f: model_view.LabelFile, state: str) -> str:
    """A category in words, as a group or a table cell: its description, else its name."""
    for s in f.states:
        if s.state == state:
            return s.description or s.state
    return state


def read_rows(root: paths.StorePath, name: str, *, filesystem=None) -> pd.DataFrame:
    """One label file's rows as a task reads them, one row per label, ``participant_id`` and ``label_state`` as text.

    Every column the file holds, in its order (``labeling.label_file_columns``):
    the page reads the two above, and the Cohort tab's download writes them all
    (``viz.views.cohort_export``). A value label file holds ``label_value``, a
    number, in place of ``label_state``, and its numbers are kept as they are
    (Study design ④ reads them, ``study_design.label_facts``). Read through the
    outcome gate (``labels.read_labelling``), priced against the byte budget
    like every label read.
    """
    rows = labels_io.read_labelling(root, name, filesystem=filesystem).rows.reset_index(drop=True).copy()
    for column in (schema.PARTICIPANT_ID_COLUMN, schema.LABEL_STATE_COLUMN):
        if column in rows.columns:
            rows[column] = rows[column].astype(str).to_numpy()
    return rows


def people_with(rows: pd.DataFrame, states: t.Iterable[str]) -> frozenset[str]:
    """The people with at least one row of the file in one of ``states``. **Pure.**"""
    wanted = {str(s) for s in states}
    hit = rows[rows[schema.LABEL_STATE_COLUMN].astype(str).isin(wanted)]
    return frozenset(hit[schema.PARTICIPANT_ID_COLUMN].astype(str))


def state_per_person(rows: pd.DataFrame) -> pd.Series:
    """Each person's one category, or :data:`SEVERAL_GROUP` when the file gives them more than one. **Pure.**

    Indexed by ``participant_id``; a person the file never names is absent,
    which a split reads as :data:`UNLABELLED_GROUP`.
    """
    pid = rows[schema.PARTICIPANT_ID_COLUMN].astype(str)
    held = rows[schema.LABEL_STATE_COLUMN].astype(str).groupby(pid.to_numpy()).unique()
    out = pd.Series({p: (s[0] if len(s) == 1 else SEVERAL_GROUP) for p, s in held.items()}, dtype=object)
    out.index = out.index.astype(str).rename(schema.PARTICIPANT_ID_COLUMN)
    return out


@dataclasses.dataclass(frozen=True)
class LabelSplit:
    """A measure split by a label file: the file, and each person's one category (:func:`state_per_person`)."""

    file: model_view.LabelFile
    per_person: pd.Series


def states_cell(rows: pd.DataFrame, f: model_view.LabelFile) -> pd.Series:
    """Each person's categories in words, joined, for the table of people. **Pure.**"""
    pid = rows[schema.PARTICIPANT_ID_COLUMN].astype(str)
    order = {s.state: i for i, s in enumerate(f.states)}
    held = rows[schema.LABEL_STATE_COLUMN].astype(str).groupby(pid.to_numpy()).unique()
    return pd.Series({p: ", ".join(state_name_words(f, s) for s in sorted(states, key=lambda s: order.get(s, len(order))))
                      for p, states in held.items()}, dtype=object)


__all__ = [
    "LabelSplit",
    "MODE_WORDS",
    "OPTION_PREFIX",
    "Offered",
    "SEVERAL_GROUP",
    "UNLABELLED_GROUP",
    "categories_words",
    "file_words",
    "is_option",
    "name_of",
    "offered",
    "offered_words",
    "option",
    "people_with",
    "read_rows",
    "state_name_words",
    "state_per_person",
    "state_words",
    "states_cell",
]
