"""The manifest's three answers: absent, current, stale."""

import json

from riseup.preprocessing.datasets.eplus.materialize import _manifest as mf
from riseup.preprocessing.datasets.eplus.materialize._constants import DEPLOYMENT_COLUMNS
from riseup.preprocessing.datasets.eplus.materialize._constants import SEGMENT_COLUMNS


def _write(root, **overrides):
    manifest = mf.build_manifest(
        columns={"segments": SEGMENT_COLUMNS, "deployments": DEPLOYMENT_COLUMNS},
        n_files=5, n_segments=40, n_deployments=2, gap_hours=6.0, join_tolerance_days=7.0,
        participants_sha256="abc",
    )
    manifest.update(overrides)
    mf.write_manifest(root, manifest)
    return manifest


def test_an_empty_root_is_absent(tmp_path):
    assert mf.classify(tmp_path)[0] is mf.Status.ABSENT


def test_a_manifest_agreeing_with_every_parameter_is_current(tmp_path):
    _write(tmp_path)
    status, reason = mf.classify(tmp_path, gap_hours=6, join_tolerance_days=7, participants_sha256="abc")
    assert status is mf.Status.CURRENT
    assert "--gap-hours 6 and --join-tolerance-days 7" in reason


def test_none_means_do_not_check_not_expect_none(tmp_path):
    _write(tmp_path)
    assert mf.classify(tmp_path)[0] is mf.Status.CURRENT


def test_a_different_cut_or_join_or_participants_file_is_stale(tmp_path):
    _write(tmp_path)
    assert mf.classify(tmp_path, gap_hours=24)[0] is mf.Status.STALE
    assert mf.classify(tmp_path, join_tolerance_days=3)[0] is mf.Status.STALE
    status, reason = mf.classify(tmp_path, participants_sha256="def")
    assert status is mf.Status.STALE and "participants file" in reason


def test_an_unknown_version_or_layout_or_column_set_is_stale(tmp_path):
    _write(tmp_path, manifest_version=99)
    assert mf.classify(tmp_path)[0] is mf.Status.STALE
    _write(tmp_path, layout_version=99)
    assert mf.classify(tmp_path)[0] is mf.Status.STALE
    _write(tmp_path, columns={"segments": SEGMENT_COLUMNS[:-1], "deployments": DEPLOYMENT_COLUMNS})
    status, reason = mf.classify(tmp_path)
    assert status is mf.Status.STALE and "columns disagree: missing deployment_id, unexpected none" in reason


def test_an_unreadable_marker_is_stale_not_absent(tmp_path):
    path = mf.manifest_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"")
    assert mf.classify(tmp_path)[0] is mf.Status.STALE
    assert mf.read_manifest(tmp_path) is None


def test_the_manifest_is_sorted_json_with_provenance(tmp_path):
    manifest = _write(tmp_path)
    text = mf.manifest_path(tmp_path).read_text(encoding="utf-8")
    assert json.loads(text) == manifest
    assert list(json.loads(text)) == sorted(manifest)
    assert set(manifest) >= {"built_at", "git_sha", "git_dirty", "gap_hours", "join_tolerance_days", "participants_sha256"}


def test_a_root_that_gained_or_lost_files_makes_the_index_stale(tmp_path):
    _write(tmp_path)
    assert mf.classify(tmp_path, n_files=5)[0] is mf.Status.CURRENT
    status, reason = mf.classify(tmp_path, n_files=6)
    assert status is mf.Status.STALE and "folder that has changed" in reason
