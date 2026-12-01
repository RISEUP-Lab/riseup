"""``outcomes.labels``' states role: a states labelling written, gated and read (``write_states_file``,
``assert_states_rows``, ``read_states``).

A states labelling holds each participant's detector states as runs covering their record without a hole; the
evaluation and the detectors read one file.
"""

from __future__ import annotations

import pandas as pd
import pytest

from riseup.preprocessing.outcomes import labels


def _rows(spans):
    """spans: (participant, first day, last day, state), both days in."""
    return pd.DataFrame({
        "participant_id": pd.array([s[0] for s in spans], dtype="string"),
        "label_start": pd.to_datetime([s[1] for s in spans]),
        "label_end": pd.to_datetime([s[2] for s in spans]),
        "label_state": pd.array([s[3] for s in spans], dtype="string"),
    })


#: Person A's states, and a second person.
STATES = _rows([
    ("1", "2021-03-01", "2021-04-25", "burn_in"), ("1", "2021-04-26", "2023-02-28", "ready"),
    ("1", "2023-03-01", "2023-06-04", "dormant_record"), ("1", "2023-06-05", "2023-06-29", "burn_in"),
    ("1", "2023-06-30", "2023-08-24", "dormant_record"), ("1", "2023-08-25", "2023-10-19", "burn_in"),
    ("1", "2023-10-20", "2023-12-31", "ready"),
    ("2", "2022-01-01", "2022-01-14", "burn_in"), ("2", "2022-01-15", "2022-01-19", "dormant_silence"),
    ("2", "2022-01-20", "2022-03-16", "burn_in"), ("2", "2022-03-17", "2022-12-31", "ready"),
])


@pytest.fixture
def root(tmp_path):
    (tmp_path / labels.LABELS_DIRNAME).mkdir()
    labels.write_states_file(tmp_path, "study_a__states", STATES, entry={"family": "depression"})
    return tmp_path


def test_the_states_and_the_role():
    assert labels.DETECTOR_STATES == ("burn_in", "ready", "dormant_record", "dormant_silence")
    assert labels.STATES_ROLE == "states" and labels.STATES_ROLE not in labels.EVENTS_ROLES


def test_a_states_labelling_is_written_marked_and_read_whole(root):
    read = labels.read_states(root, "study_a__states")
    pd.testing.assert_frame_equal(read.rows.reset_index(drop=True), STATES, check_dtype=False)
    assert read.entry[labels.STATES_KEY] == labels.STATES_ROLE and read.entry["family"] == "depression"


def test_a_states_labelling_is_not_an_events_labelling(root):
    with pytest.raises(ValueError, match="longer than one day"):
        labels.read_events(root, "study_a__states", role="anchors")


@pytest.mark.parametrize("change, why", [
    (lambda f: f.drop(index=1), "a day between two spans"),
    (lambda f: f.assign(label_state=f["label_state"].replace({"dormant_record": "burn_in"})), "two consecutive"),
    (lambda f: f.assign(label_state=f["label_state"].replace({"ready": "hot"})), "holds only the states"),
    (lambda f: f.drop(index=[0]), "begins ready"),
    (lambda f: _rows([("3", "2022-01-01", "2022-02-25", "burn_in"), ("3", "2022-02-26", "2022-03-01", "ready"),
                      ("3", "2022-03-02", "2022-03-09", "burn_in")]), "cannot follow"),
    (lambda f: _rows([("3", "2022-01-01", "2022-01-10", "dormant_record"), ("3", "2022-01-11", "2022-01-20", "ready")]),
     "cannot follow"),
])
def test_the_gate_refuses_rows_that_are_not_states(tmp_path, change, why):
    rows = change(STATES).reset_index(drop=True)
    with pytest.raises(ValueError, match=why):
        labels.assert_states_rows(rows)
    with pytest.raises(ValueError, match=why):
        labels.write_states_file(tmp_path, "bad__states", rows, entry=None)
    assert not (tmp_path / labels.LABELS_DIRNAME / "bad__states.parquet").exists()


def test_a_file_written_without_the_mark_is_refused_in_the_states_role(tmp_path):
    labels.write_label_file(tmp_path, "unmarked", STATES, mode="span", entry={"family": "depression"})
    with pytest.raises(ValueError, match="does not mark it"):
        labels.read_states(tmp_path, "unmarked")
    labels.write_label_file(tmp_path, "anchors_like", STATES, mode="span", entry={labels.EVENTS_ROLE_KEY: "anchors"})
    with pytest.raises(ValueError, match="events labelling"):
        labels.read_states(tmp_path, "anchors_like")
    with pytest.raises(ValueError, match="events role"):
        labels.write_states_file(tmp_path, "x__states", STATES, entry={labels.EVENTS_ROLE_KEY: "anchors"})


def test_a_states_file_without_a_catalogue_is_read_by_its_rows(tmp_path):
    (tmp_path / labels.LABELS_DIRNAME).mkdir()
    STATES.to_parquet(tmp_path / labels.LABELS_DIRNAME / "loose.parquet", index=False)
    assert len(labels.read_states(tmp_path, "loose").rows) == len(STATES)


def test_the_other_events_suffix_is_reserved(tmp_path):
    assert "__other_events" in labels.RESERVED_SUFFIXES
    with pytest.raises(ValueError, match="reserved"):
        labels.check_labelling_name("study_a__other_events")
