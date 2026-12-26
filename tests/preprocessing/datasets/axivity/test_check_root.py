"""The Axivity adapter's folder check, on tmp folders.

Most tests write empty ``.cwa`` files, which the layout checks never open. The tests of sessions in time write real
ones, block by block from the CWA specification (``test_cwa_reader.recording``), since the check reads each file's
first and last blocks.
"""

import json

import pandas as pd
import pytest

from riseup.preprocessing.datasets.compliance import FAIL
from riseup.preprocessing.datasets.compliance import WARN
from riseup.preprocessing.datasets.axivity import compliance
from riseup.preprocessing.datasets.axivity import fetch
from riseup.preprocessing.datasets.axivity import synthetic


def _describe(root):
    root.mkdir(parents=True, exist_ok=True)
    (root / "dataset_description.json").write_text(
        json.dumps({"Acronym": "mystudy", "TabularFileFormat": "parquet"}), encoding="utf-8", newline="\n"
    )


@pytest.fixture(autouse=True)
def _described(tmp_path):
    """Every root here declares what the description check asks for; that check is tested on its own."""
    _describe(tmp_path)


def _session(root, subject, session=None, *, sidecar=synthetic.DEFAULT_SIDECAR, n_raw=1):
    d = root / "sourcedata" / subject
    if session:
        d = d / session
    d = d / fetch.MODALITY_DIR
    d.mkdir(parents=True, exist_ok=True)
    for i in range(n_raw):
        (d / f"{subject}_{i}.cwa").write_bytes(b"")
    if sidecar is not None:
        (d / fetch.SIDECAR_NAME).write_text(json.dumps(sidecar), encoding="utf-8", newline="\n")


def _failed(report):
    return {c.name: c for c in report.checks if c.status == FAIL}


def test_a_good_root_passes_without_a_participants_file(tmp_path):
    _session(tmp_path, "sub-001")
    _session(tmp_path, "sub-002", "ses-001")
    _session(tmp_path, "sub-002", "ses-002")
    report = compliance.check_root(tmp_path)
    assert report.ok, report.format()
    assert "grouping and labels" in report.format()


def test_the_sidecar_check_names_the_keys_it_needs_in_plain_words(tmp_path):
    """The keys a sidecar must declare are written as words, never as a Python list."""
    _session(tmp_path, "sub-001")
    passed = {c.name: c for c in compliance.check_root(tmp_path).checks}
    assert passed["meta.json sidecars"].detail == "every session declares RecordingTimezone."
    _session(tmp_path, "sub-002", sidecar={"accelRange": 8})
    failed = _failed(compliance.check_root(tmp_path))["meta.json sidecars"]
    assert failed.detail == "each session needs a meta.json declaring RecordingTimezone."
    (item,) = failed.items
    assert item.endswith("meta.json lacks RecordingTimezone, which every session must declare"), item
    assert "[" not in item
    with pytest.raises(FileNotFoundError, match=r"declaring at least RecordingTimezone$"):
        fetch.read_sidecar(tmp_path / "nowhere" / fetch.SIDECAR_NAME)


def test_every_problem_is_collected_not_just_the_first(tmp_path):
    _session(tmp_path, "sub-001", sidecar=None)  # no meta.json
    _session(tmp_path, "sub-002", sidecar={"accelRange": 8})  # no timezone
    _session(tmp_path, "sub-003", n_raw=2)  # ambiguous
    report = compliance.check_root(tmp_path)
    failed = _failed(report)
    assert not report.ok
    assert len(failed["session layout"].items) == 1 and "sub-003" in failed["session layout"].items[0]
    sidecars = failed["meta.json sidecars"].items
    assert len(sidecars) == 2
    assert any("sub-001" in s for s in sidecars) and any("sub-002" in s for s in sidecars)


def test_a_subject_holding_both_layouts_fails_naming_it(tmp_path):
    _session(tmp_path, "sub-001")
    _session(tmp_path, "sub-001", "ses-002")
    failed = _failed(compliance.check_root(tmp_path))
    assert len(failed["session layout"].items) == 1 and "sub-001" in failed["session layout"].items[0]


def test_no_sourcedata_fails_with_one_named_check(tmp_path):
    report = compliance.check_root(tmp_path)
    assert not report.ok and list(_failed(report)) == ["sourcedata/"]


def test_a_non_conformant_participants_file_fails(tmp_path):
    _session(tmp_path, "sub-001")
    pd.DataFrame({"participant_id": ["bad id!"]}).to_csv(tmp_path / "participants.csv", index=False, lineterminator="\n")
    assert "participants file" in _failed(compliance.check_root(tmp_path))


# --- sessions in time, from the files' own blocks -----------------------------------------------------------------


T = pd.Timestamp("2026-03-02 09:00:00")


def _recorded(root, subject, session, *, start, minutes):
    """A session holding a real (written) ``.cwa`` file, ``minutes`` long from ``start``."""
    from tests.preprocessing.sensors.accelerometer.test_cwa_reader import recording

    d = root / "sourcedata" / subject / session / fetch.MODALITY_DIR
    d.mkdir(parents=True)
    recording(d / f"{subject}_{session}.cwa", start=start, minutes=minutes)
    (d / fetch.SIDECAR_NAME).write_text(json.dumps(synthetic.DEFAULT_SIDECAR), encoding="utf-8", newline="\n")


def _warned(report):
    return {c.name: c for c in report.checks if c.status == WARN}


def test_sessions_of_a_participant_that_overlap_are_warned_of_naming_both_with_their_times(tmp_path):
    """The participant is refused when the tables are built, the others built: a warning, not a failure."""
    _recorded(tmp_path, "sub-001", "ses-001", start=T, minutes=120)
    _recorded(tmp_path, "sub-001", "ses-002", start=T + pd.Timedelta(minutes=90), minutes=60)
    _recorded(tmp_path, "sub-002", "ses-001", start=T, minutes=60)
    _recorded(tmp_path, "sub-002", "ses-002", start=T + pd.Timedelta(minutes=60), minutes=60)  # touches only
    _recorded(tmp_path, "sub-003", "ses-001", start=T, minutes=60)  # another person, the same hours

    report = compliance.check_root(tmp_path)

    assert report.ok and not _failed(report), report.format()
    warned = _warned(report)
    assert list(warned) == ["sessions in time"]
    assert warned["sessions in time"].items == (
        "sub-001: ses-001 (2026-03-02 09:00:00 to 2026-03-02 11:00:00) and "
        "ses-002 (2026-03-02 10:30:00 to 2026-03-02 11:30:00) overlap",)
    assert compliance.KEEP_ONE in warned["sessions in time"].detail
    assert "Each participant named is refused when the tables are built" in warned["sessions in time"].detail


def test_sessions_that_meet_inside_one_minute_are_warned_of_and_sessions_that_meet_on_a_minute_pass(tmp_path):
    # The first ends at 10:02:20 and the second begins then: both would fill the epoch of 10:02.
    _recorded(tmp_path / "inside", "sub-001", "ses-001", start=T, minutes=62 + 20 / 60)
    _recorded(tmp_path / "inside", "sub-001", "ses-002", start=T + pd.Timedelta(minutes=62, seconds=20), minutes=30)
    warned = _warned(compliance.check_root(tmp_path / "inside"))
    assert warned["sessions in time"].items == (
        "sub-001: ses-001 (2026-03-02 09:00:00 to 2026-03-02 10:02:20) and "
        "ses-002 (2026-03-02 10:02:20 to 2026-03-02 10:32:20) meet inside one minute",)

    _describe(tmp_path / "on")
    _recorded(tmp_path / "on", "sub-001", "ses-001", start=T, minutes=62)
    _recorded(tmp_path / "on", "sub-001", "ses-002", start=T + pd.Timedelta(minutes=62), minutes=30)
    report = compliance.check_root(tmp_path / "on")
    assert report.ok, report.format()


def test_the_adapter_refuses_the_participant_by_the_same_rule_before_reading_its_signal(tmp_path, monkeypatch):
    """``fetch.fetch_subject`` reads the spans, never the samples, and refuses the participant, as a build records."""
    from riseup.preprocessing.provenance import ParticipantRefused
    from riseup.preprocessing.sensors.accelerometer import readers

    _recorded(tmp_path, "sub-001", "ses-001", start=T, minutes=62 + 20 / 60)
    _recorded(tmp_path, "sub-001", "ses-002", start=T + pd.Timedelta(minutes=62, seconds=20), minutes=30)
    monkeypatch.setattr(readers, "read_raw_signal", lambda *a, **k: pytest.fail("read the signal"))
    with pytest.raises(ParticipantRefused) as refused:
        fetch.fetch_subject(tmp_path, "sub-001", progress=False)
    assert str(refused.value) == (
        "sessions ses-001 (2026-03-02 09:00:00 to 2026-03-02 10:02:20) and ses-002 (2026-03-02 10:02:20 "
        "to 2026-03-02 10:32:20) meet inside one minute, and two such sessions would both give a row for the same "
        f"minute. {fetch.KEEP_ONE} Then build the tables again with --overwrite.")


def test_sessions_that_do_not_overlap_pass_and_a_single_session_needs_no_check(tmp_path):
    _recorded(tmp_path, "sub-001", "ses-001", start=T, minutes=60)
    _recorded(tmp_path, "sub-001", "ses-002", start=T + pd.Timedelta(days=7), minutes=60)
    report = compliance.check_root(tmp_path)
    assert report.ok, report.format()
    assert "1 participant(s) with several sessions; no two of a participant's overlap." in report.format()

    _session(tmp_path / "flat", "sub-001")
    assert "sessions in time" not in {c.name for c in compliance.check_root(tmp_path / "flat").checks}


def test_a_session_file_that_cannot_be_placed_is_not_compared_and_is_counted(tmp_path):
    _session(tmp_path, "sub-001", "ses-001")  # an empty .cwa
    _session(tmp_path, "sub-001", "ses-002")
    report = compliance.check_root(tmp_path)
    assert report.ok, report.format()
    assert "2 session file(s) could not be read for their times and were not compared" in report.format()


# --- the extension, in any case -----------------------------------------------------------------------------------


def test_a_recording_is_found_whatever_the_case_of_its_extension(tmp_path):
    d = tmp_path / "sourcedata" / "sub-001" / fetch.MODALITY_DIR
    d.mkdir(parents=True)
    (d / "CWA-DATA.CWA").write_bytes(b"")
    (d / fetch.SIDECAR_NAME).write_text(json.dumps(synthetic.DEFAULT_SIDECAR), encoding="utf-8", newline="\n")
    assert [s["raw_path"].name for s in fetch.find_sessions(tmp_path, "sub-001")] == ["CWA-DATA.CWA"]
    assert compliance.check_root(tmp_path).ok

    (d / "second.cwa").write_bytes(b"")
    failed = _failed(compliance.check_root(tmp_path))
    assert "found 2" in failed["session layout"].items[0]
