"""Explore ▸ Cohort's label files: a condition on a file's states, and a split by one.

Held on the stranger's outcome root: a session-mode label file whose people
change state between visits and miss an assessment, written by the package's
own writer, so it passes the outcome gate as a task reads it.
"""

from __future__ import annotations

import pandas as pd
import pytest

from riseup.preprocessing import schema
from riseup.viz.views import cohort
from riseup.viz.views import cohort_labels as labels
from riseup.viz.views import cohort_summary as summary
from riseup.viz.views import model

from . import _fixtures as fx


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    return fx.write_outcome_root(tmp_path_factory.mktemp("outcome") / "root", n_participants=12)


def test_a_readable_state_file_is_offered_and_named_by_its_option(root):
    offered = labels.offered(model.label_files(root))
    [f] = offered.files
    assert f.name == fx.OUTCOME_LABELLING and offered.n_unreadable == 0
    assert labels.is_option(labels.option(f.name)) and not labels.is_option("kohorte")
    assert labels.name_of(labels.option(f.name)) == f.name
    words = labels.file_words(f)
    assert words.startswith(f"{f.name}: Befund je Besuch: 1 stabil")
    # In Study design's words: a label per recording session, and categories, never states or visits.
    assert f"· {model.MODE_WORDS['session']} ·" in words and "a label per recording session" in words
    assert words.endswith(f"· {len(f.states)} categories") and "state" not in words.lower()
    assert labels.offered_words(offered) is None


def test_unreadable_and_value_files_are_counted_not_offered():
    broken = model.LabelFile(name="kaputt", mode=None, kind=None, states=(), n_rows=0, n_participants=0,
                             values=None, made="", description=None, problem="no")
    scores = model.LabelFile(name="score", mode="session", kind="value", states=(), n_rows=3,
                             n_participants=3, values="0-9", made="", description=None, problem=None)
    o = labels.offered([broken, scores])
    assert o.files == () and (o.n_unreadable, o.n_value) == (1, 1)
    assert labels.offered_words(o) == ("1 label file could not be read (the Study design tab says why); "
                                       "1 label file holding a number rather than categories is not offered.")


def test_a_condition_keeps_the_people_with_a_visit_in_a_chosen_state(root):
    rows = labels.read_rows(root, fx.OUTCOME_LABELLING)
    manic = labels.people_with(rows, [fx.CODE_MANIC])
    expected = set(rows.loc[rows[schema.LABEL_STATE_COLUMN] == fx.CODE_MANIC, "participant_id"])
    assert manic == expected and manic
    participants = pd.read_parquet(root / "participants.parquet")
    match = cohort.apply_filter(participants, [], labelled=[manic])
    assert set(match.people) == manic and match.active


def test_a_split_gives_each_person_one_state_and_keeps_the_rest_apart(root):
    rows = labels.read_rows(root, fx.OUTCOME_LABELLING)
    per_person = labels.state_per_person(rows)
    held = rows.groupby("participant_id")[schema.LABEL_STATE_COLUMN].nunique()
    assert set(per_person[per_person == labels.SEVERAL_GROUP].index) == set(held[held > 1].index)
    [f] = labels.offered(model.label_files(root)).files
    ids = fx.participant_ids(12) + ["NK-99"]
    s = pd.DataFrame({"participant_id": ids, "recorded_days": range(len(ids))})
    d = summary.distribution(s, "recorded_days", label_split=labels.LabelSplit(f, per_person))
    names = [g for g, _ in d.groups]
    assert names[-1] == labels.UNLABELLED_GROUP, "NK-99 has no label in this file"
    assert labels.SEVERAL_GROUP in names and set(d.grey) == {labels.SEVERAL_GROUP, labels.UNLABELLED_GROUP}
    assert sum(len(v) for _, v in d.groups) == len(ids)
    cells = labels.states_cell(rows, f)
    assert all(cells[p] for p in held.index)
