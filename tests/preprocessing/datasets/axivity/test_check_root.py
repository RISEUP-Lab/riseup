"""The Axivity pathway's input gate, on tmp roots. Opens no ``.cwa``."""

import json

import pandas as pd

from riseup.preprocessing.datasets.compliance import FAIL
from riseup.preprocessing.datasets.axivity import compliance
from riseup.preprocessing.datasets.axivity import fetch
from riseup.preprocessing.datasets.axivity import synthetic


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
