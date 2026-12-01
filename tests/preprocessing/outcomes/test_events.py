"""``preprocessing/outcomes/labels.read_events``: an events labelling read in its role.

An events labelling is a span-mode state file whose every span is one day. A task names it in a role,
``anchors`` or ``resumes``; the reader refuses a span longer than a day, a file of another form, and a
catalogue entry declaring the other role.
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


KNOWN = _rows([("p1", "2022-03-01", "2022-03-01", "known"), ("p2", "2022-04-02", "2022-04-02", "known"),
               ("p2", "2022-09-09", "2022-09-09", "known")])


@pytest.fixture
def root(tmp_path):
    (tmp_path / labels.LABELS_DIRNAME).mkdir()
    labels.write_label_file(tmp_path, "dep_state__anchors", KNOWN, mode="span", one_day_spans=True,
                            entry={labels.EVENTS_ROLE_KEY: "anchors"})
    return tmp_path


def test_the_roles_and_their_key():
    assert labels.EVENTS_ROLES == ("anchors", "resumes")
    assert labels.EVENTS_ROLE_KEY == "events_role"


def test_an_events_labelling_is_read_whole_in_its_role(root):
    read = labels.read_events(root, "dep_state__anchors", role="anchors")
    pd.testing.assert_frame_equal(read.rows.reset_index(drop=True), KNOWN, check_dtype=False)
    assert read.entry[labels.EVENTS_ROLE_KEY] == "anchors"


def test_the_listing_says_its_role(root):
    listed = labels.list_labellings(root).set_index("name")
    assert listed.loc["dep_state__anchors", "events_role"] == "anchors"


def test_a_file_named_in_the_other_role_is_refused(root):
    with pytest.raises(ValueError, match="'anchors' role"):
        labels.read_events(root, "dep_state__anchors", role="resumes")


def test_an_unknown_role_is_refused(root):
    with pytest.raises(ValueError, match="roles"):
        labels.read_events(root, "dep_state__anchors", role="knowledge")


def test_a_span_longer_than_a_day_is_refused(tmp_path):
    (tmp_path / labels.LABELS_DIRNAME).mkdir()
    long = _rows([("p1", "2022-03-01", "2022-03-02", "known")])
    labels.write_label_file(tmp_path, "dep_state__anchors", long, mode="span")  # written without the check
    with pytest.raises(ValueError, match="longer than one day"):
        labels.read_events(tmp_path, "dep_state__anchors", role="anchors")
    with pytest.raises(ValueError, match="longer than one day"):
        labels.write_label_file(tmp_path, "other", long, mode="span", one_day_spans=True)


def test_a_session_mode_file_is_refused(tmp_path):
    (tmp_path / labels.LABELS_DIRNAME).mkdir()
    rows = pd.DataFrame({"participant_id": pd.array(["p1"], dtype="string"),
                         "session_id": pd.array(["s1"], dtype="string"),
                         "label_state": pd.array(["known"], dtype="string")})
    labels.write_label_file(tmp_path, "visits", rows, mode="session")
    with pytest.raises(ValueError, match="span-mode state file"):
        labels.read_events(tmp_path, "visits", role="anchors")


def test_an_entry_without_a_role_is_read_in_the_one_it_is_named_in(tmp_path):
    (tmp_path / labels.LABELS_DIRNAME).mkdir()
    labels.write_label_file(tmp_path, "starts", KNOWN, mode="span", one_day_spans=True)
    assert len(labels.read_events(tmp_path, "starts", role="resumes").rows) == len(KNOWN)


def test_an_empty_events_file_reads_as_no_event(tmp_path):
    (tmp_path / labels.LABELS_DIRNAME).mkdir()
    labels.write_label_file(tmp_path, "none", KNOWN.iloc[:0], mode="span", one_day_spans=True)
    assert labels.read_events(tmp_path, "none", role="anchors").rows.empty
