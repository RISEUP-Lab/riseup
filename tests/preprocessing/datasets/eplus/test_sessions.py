"""``datasets/eplus/sessions.session_rows``: the store's sessions table from the segment index's join."""

import pandas as pd
import pytest

from riseup.preprocessing import schema
from riseup.preprocessing.datasets.eplus import sessions as es
from riseup.preprocessing.datasets.eplus.materialize._constants import EXTRA_DEPLOYMENT, MATCHED


def _deployments():
    return pd.DataFrame({
        "deployment_id": pd.array(["ZZZ_101-001-20240123T1000", "ZZZ_101-001-20240124T0900",
                                   "ZZZ_102-002-20240123T1000", "ZZZ_109-009-20240101T0000"], dtype="string"),
        "participant_id": pd.array(["p1", "p1", "p2", None], dtype="string"),
        "code": pd.array(["ZZZ_101", "ZZZ_101", "ZZZ_102", "ZZZ_109"], dtype="string"),
        "visit_date": pd.to_datetime(["2024-01-23", "2024-01-23", "2024-01-23", None]),
        "reconciliation": pd.array([MATCHED, MATCHED, MATCHED, EXTRA_DEPLOYMENT], dtype="string"),
    })


def _people(rows):
    frame = pd.DataFrame(rows, columns=["participant_id", "session_id", "timestamp", "device_sn"])
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    return frame.astype({"participant_id": "string", "session_id": "string"})


PEOPLE = _people([("p1", "ZZZ_101", "2024-01-23 11:00", "001"), ("p1", "ZZZ_101", "2024-03-01 10:00", "001"),
                  ("p2", "ZZZ_102", "2024-01-23 11:30", "002")])


def _stored(ids):
    return pd.DataFrame({"participant_id": [p for p, _ in ids], "session_id": [s for _, s in ids]}).astype("string")


def test_each_deployment_takes_its_visit_row_and_two_deployments_of_one_visit_share_it():
    stored = _stored([("p1", "ZZZ_101-001-20240123T1000"), ("p1", "ZZZ_101-001-20240124T0900"),
                      ("p1", "ZZZ_101-001-20240123T1000"), ("p2", "ZZZ_102-002-20240123T1000")])
    rows = es.session_rows(_deployments(), PEOPLE, stored)
    schema.assert_canonical_sessions(rows)
    assert list(rows.columns) == schema.SESSIONS_COLUMNS and len(rows) == 3
    assert rows["participants_session_id"].tolist() == ["ZZZ_101", "ZZZ_101", "ZZZ_102"]
    assert rows["participants_timestamp"].dt.strftime("%m-%d %H:%M").tolist() == ["01-23 11:00", "01-23 11:00",
                                                                                   "01-23 11:30"]


def test_a_session_the_index_did_not_match_is_refused():
    stored = _stored([("p1", "ZZZ_101-001-20240123T1000"), ("p1", "ZZZ_109-009-20240101T0000")])
    with pytest.raises(ValueError, match=r"1 stored session\(s\) of 1 participant\(s\) are not sessions the "
                                         "segment index matched"):
        es.session_rows(_deployments(), PEOPLE, stored)


def test_a_visit_row_gone_or_doubled_on_its_day_is_refused():
    stored = _stored([("p2", "ZZZ_102-002-20240123T1000")])
    with pytest.raises(ValueError, match="name no participants row"):
        es.session_rows(_deployments(), PEOPLE.iloc[:2], stored)
    doubled = pd.concat([PEOPLE, _people([("p2", "ZZZ_102", "2024-01-23 15:00", "002")])], ignore_index=True)
    with pytest.raises(ValueError, match="two or more participants rows on one day") as refused:
        es.session_rows(_deployments(), doubled, stored)
    # Said plainly: a swap within a visit is not supported yet, rather than the file being wrong.
    assert "device swapped within a visit" in str(refused.value) and "not supported yet" in str(refused.value)
    with pytest.raises(ValueError, match="has no 'timestamp'"):
        es.session_rows(_deployments(), PEOPLE.drop(columns="timestamp"), stored)


# --- two recordings of one person overlapping in time: refused, never chosen between ---------------------------


def _spans(rows):
    """Deployments ``(deployment_id, participant_id, start_utc, end_utc)``, matched."""
    frame = pd.DataFrame(rows, columns=["deployment_id", "participant_id", "start_utc", "end_utc"])
    for column in ("start_utc", "end_utc"):
        frame[column] = pd.to_datetime(frame[column], utc=True)
    return frame.astype({"deployment_id": "string", "participant_id": "string"}).assign(
        reconciliation=pd.array([MATCHED] * len(frame), dtype="string"))


SPANS = _spans([("dep-a", "p1", "2024-01-23 10:00", "2024-01-24 10:00"),
                ("dep-b", "p1", "2024-01-25 10:00", "2024-01-26 10:00"),
                ("dep-c", "p2", "2024-01-23 10:00", "2024-01-24 10:00"),
                ("dep-d", "p2", "2024-01-24 09:59", "2024-01-25 10:00"),
                ("dep-e", "p3", "2024-01-23 10:00", "2024-01-24 10:00"),
                ("dep-f", "p3", "2024-01-24 10:00", "2024-01-25 10:00")])


def test_two_recordings_of_one_person_overlapping_by_any_amount_are_refused():
    """One minute of overlap is an overlap; recordings that only touch, or of two people, are not."""
    es.refuse_overlapping_recordings(SPANS, _stored([("p1", "dep-a"), ("p1", "dep-b"), ("p2", "dep-c"),
                                                     ("p3", "dep-e"), ("p3", "dep-f")]))
    with pytest.raises(ValueError) as refused:
        es.refuse_overlapping_recordings(SPANS, _stored([("p1", "dep-a"), ("p2", "dep-c"), ("p2", "dep-d")]))
    message = str(refused.value)
    assert "1 participant(s)" in message and "overlap in time" in message
    assert "keep one of the two visit rows in the participants file" in message
    assert "dep-" not in message and "p2" not in message  # counts only, never an identifier


def test_only_the_recordings_asked_about_are_held_to_it():
    """A short recording the run will not process overlaps nothing it writes."""
    es.refuse_overlapping_recordings(SPANS, _stored([("p2", "dep-c")]))


def test_no_recording_asked_about_holds_no_overlap():
    """An empty set of deployments (a run that names no one with a usable one) passes, never a TypeError."""
    es.refuse_overlapping_recordings(SPANS, _stored([]))
    es.refuse_overlapping_recordings(SPANS, _stored([("nobody", "dep-z")]))
    assert es.overlapping_sessions(SPANS, _stored([])) == {}


def test_a_build_refuses_only_the_participant_whose_recordings_overlap_naming_the_two():
    """The same rule, per participant: p2 is named with its two sessions and their times, p1 and p3 not at all, and
    the reason does not repeat the participant."""
    stored = _stored([("p1", "dep-a"), ("p1", "dep-b"), ("p2", "dep-c"), ("p2", "dep-d"), ("p3", "dep-e"),
                      ("p3", "dep-f")])
    assert es.overlapping_sessions(SPANS, stored) == {
        "p2": "dep-c (2024-01-23 10:00:00 to 2024-01-24 10:00:00 UTC) and "
              "dep-d (2024-01-24 09:59:00 to 2024-01-25 10:00:00 UTC)"}
    reasons = es.refusals_for_overlaps(SPANS, stored)
    assert list(reasons) == ["p2"]
    assert reasons["p2"].startswith("two of their sessions overlap in time: dep-c (")
    assert reasons["p2"].endswith(f"{es.OVERLAP_REMEDY}.") and "p2" not in reasons["p2"]
    # The run-wide refusal (--backfill-sessions) counts the same participants.
    with pytest.raises(ValueError, match=r"^1 participant\(s\) have two recordings that overlap in time"):
        es.refuse_overlapping_recordings(SPANS, stored)


def test_the_overlap_remedy_names_the_index_command_as_it_runs(tmp_path):
    """The index command in the refusal carries the two settings the command requires and --overwrite, so the line,
    its placeholders filled, is one the command accepts."""
    import re
    import shlex

    from riseup.run import eplus_materialize

    found = re.search(r"\((python -m riseup\.run\.eplus_materialize [^,]+), with the settings its manifest records\)",
                      es.OVERLAP_REMEDY)
    assert found, es.OVERLAP_REMEDY
    words = shlex.split(found.group(1).replace("<folder>", str(tmp_path)).replace("<hours>", "6")
                        .replace("<days>", "7"))
    args = eplus_materialize.get_args(words[3:])
    assert (args.gap_hours, args.join_tolerance_days, args.overwrite) == (6.0, 7.0, True)
    assert es.OVERLAP_REMEDY.endswith("and the tables again with --overwrite")


# --- two bands under one code that the join cannot tell apart ---------------------------------------------------------


def _bands(rows):
    return pd.DataFrame(rows, columns=["code", "device_sn"])


_LISTED = pd.DataFrame({"participant_id": ["P1", "P2", "P3", "P3"],
                        "session_id": ["ZZZ_101", "ZZZ_101", "ZZZ_102", "ZZZ_101"]})


def test_bands_of_a_listed_code_whose_serials_end_alike_clash_and_name_everyone_listed_under_it():
    bands = _bands([("ZZZ_101", "X00001"), ("ZZZ_101", "X00001"), ("ZZZ_101", "Y00001"),  # repeats are harmless
                    ("ZZZ_102", "X00002"), ("ZZZ_102", "Y00003"),  # alike in nothing
                    ("ZZZ_190", "X00009"), ("ZZZ_190", "Y00009")])  # a code nobody is listed under
    assert es.serial_clashes(_LISTED, bands) == [
        {"code": "ZZZ_101", "suffix": "001", "serials": ("X00001", "Y00001"), "participants": ("P1", "P2", "P3")}]


def test_each_participant_listed_under_a_clash_is_refused_with_the_code_the_bands_and_the_way_out():
    refused = es.refusals_for_serial_clashes(_LISTED, _bands([("ZZZ_101", "X00001"), ("ZZZ_101", "Y00001")]))
    assert sorted(refused) == ["P1", "P2", "P3"]
    assert refused["P3"] == (
        "the participants file lists them under session_id ZZZ_101 (bands X00001 and Y00001 both end in 001). "
        f"{es.CANNOT_TELL}. To build them, {es.SERIAL_REMEDY}.")
    assert "remove that code's rows from the participants file" in es.SERIAL_REMEDY
    assert es.index_command(overwrite=True) in es.SERIAL_REMEDY  # a command that runs as written


def test_no_band_or_no_clash_refuses_nobody():
    assert es.refusals_for_serial_clashes(_LISTED, _bands([])) == {}
    assert es.refusals_for_serial_clashes(_LISTED, _bands([("ZZZ_101", "X00001"), ("ZZZ_101", "X00002")])) == {}
