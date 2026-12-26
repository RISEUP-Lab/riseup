"""The E4 pathway's input gate, on fixture roots. Parses no CSV.

A test taking ``layout`` runs once per layout the pathway reads (the vendor
export and the generic ``sub-XX/ses-YY/wearable/``); the vendor run is the test
as it was before the generic layout existed. The generic layout's own checks
follow.
"""

import pytest

from riseup.preprocessing.datasets.compliance import FAIL
from riseup.preprocessing.datasets.compliance import PASS
from riseup.preprocessing.datasets.compliance import WARN
from riseup.preprocessing.datasets.e4 import compliance
from riseup.preprocessing.datasets.e4 import fetch

from . import _fixtures as fx


@pytest.fixture(params=fx.LAYOUTS)
def layout(request) -> str:
    return request.param


def _by_status(report, status):
    return {c.name: c for c in report.checks if c.status == status}


def test_a_good_root_passes(tmp_path, layout):
    report = compliance.check_root(fx.write_root(tmp_path / "E4", layout=layout))
    assert report.ok, report.format()


def test_an_unlisted_folder_and_a_missing_folder_are_warnings_not_failures(tmp_path, layout):
    root = fx.write_root(
        tmp_path / "E4",
        sessions=[
            {"session_id": "1000001", "participant_id": "P1"},
            {"session_id": "1000002", "participant_id": "P2", "on_disk": False},
        ],
        layout=layout,
    )
    fx.write_recording(root, "P3", "1000003", layout=layout)
    report = compliance.check_root(root)
    warned = _by_status(report, WARN)
    assert report.ok
    assert warned["not listed"].items == (fx.label(layout, "P3", "1000003"),)
    assert warned["no folder"].items == (fx.label(layout, "P2", "1000002"),)


def test_a_missing_timezone_column_and_a_folder_without_acc_both_fail(tmp_path, layout):
    root = fx.write_root(tmp_path / "E4", layout=layout)
    folder = fetch.recording_dir(
        root, *fx.ids(layout, "ZZZ_001", "1000001"), layout_name=layout
    )
    fetch.find_stream_file(folder, "ACC").unlink()
    fx.write_participants(root, fx.participants_frame(root).drop(columns=["timezone"]))
    failed = _by_status(compliance.check_root(root), FAIL)
    assert failed["session streams"].items == (fx.label(layout, "ZZZ_001", "1000001"),)
    assert failed["participants columns"].items == ("timezone",)


def test_an_unknown_timezone_fails_naming_it(tmp_path, layout):
    root = fx.write_root(
        tmp_path / "E4",
        sessions=[{"session_id": "1000001", "participant_id": "P1", "timezone": "Europe/Nowhere"}],
        layout=layout,
    )
    failed = _by_status(compliance.check_root(root), FAIL)
    assert "Europe/Nowhere" in failed["session index"].detail


def test_no_listed_folder_at_all_fails(tmp_path, layout):
    root = fx.write_root(
        tmp_path / "E4",
        sessions=[{"session_id": "1000001", "participant_id": "P1", "on_disk": False}],
        layout=layout,
    )
    fx.write_recording(root, "P9", "1000009", layout=layout)
    assert "sessions to process" in _by_status(compliance.check_root(root), FAIL)


# --- the generic layout -------------------------------------------------------


def test_a_release_shaped_root_passes_with_its_unassigned_folder_warned(tmp_path):
    report = compliance.check_root(fx.write_release_root(tmp_path / "E4", hours=0.05))
    assert report.ok, report.format()
    warned = _by_status(report, WARN)
    assert set(warned) == {"not participant folders"}
    assert warned["not participant folders"].items == (fx.NO_METADATA_DIR,)
    passed = _by_status(report, PASS)
    assert "3 session folder(s) (sub-*/ses-*/wearable/)" in passed["session streams"].detail
    assert "3 session folder(s) listed" in passed["sessions to process"].detail


#: Each malformed case, and the check that fails naming it.
_FAILED_BY = {
    "no_session_level": "no session level",
    "no_modality_dir": "sessions without wearable/",
    "no_sessions": "participants without sessions",
    "mixed": "two layouts",
    "case_collision": "stream file names",
}


@pytest.mark.parametrize("case", fx.MALFORMED_CASES)
def test_each_malformed_folder_fails_naming_the_folder(tmp_path, case):
    root = fx.write_release_root(tmp_path / "E4", hours=0.05)
    if case == "case_collision" and not fx.case_sensitive(root):
        pytest.skip("this file system does not tell ACC.csv from acc.csv")
    named = fx.write_malformed(root, case)
    report = compliance.check_root(root)
    failed = _by_status(report, FAIL)
    assert set(failed) == {_FAILED_BY[case]}, report.format()
    assert any(item.startswith(named) for item in failed[_FAILED_BY[case]].items)
    # The other checks still ran: every problem is reported at once.
    assert "sessions to process" in _by_status(report, PASS)


def test_every_malformed_folder_is_reported_at_once(tmp_path):
    root = fx.write_release_root(tmp_path / "E4", hours=0.05)
    for case in fx.MALFORMED_CASES[:4]:
        fx.write_malformed(root, case)
    failed = _by_status(compliance.check_root(root), FAIL)
    assert {_FAILED_BY[c] for c in fx.MALFORMED_CASES[:4]} <= set(failed)


def test_a_root_whose_only_participant_has_no_session_fails_with_no_session_folder(tmp_path):
    root = tmp_path / "E4"
    (root / "sourcedata" / "sub-001").mkdir(parents=True)
    failed = _by_status(compliance.check_root(root), FAIL)
    assert failed["participants without sessions"].items == ("sub-001",)
    assert "session folders" in failed


def test_the_vendor_layouts_report_reads_as_it_did(tmp_path):
    # The printed report of a vendor root is the one it always was, after the
    # description check every adapter runs first: the generic layout's checks
    # never appear there.
    root = fx.write_root(tmp_path / "E4")
    lines = compliance.check_root(root).format().splitlines()
    assert [line.split(":")[0].strip() for line in lines[1:]] == [
        "[ok  ] dataset_description.json",
        "[ok  ] session streams",
        "[ok  ] participants file",
        "[ok  ] participants columns",
        "[ok  ] timezones",
        "[ok  ] sessions to process",
    ]
    assert lines[2].endswith("2 folder(s), each with ACC.csv.")
