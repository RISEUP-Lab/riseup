"""The canonical store's build record, and a feature store's link to it."""

from __future__ import annotations

import json

import pytest

from riseup.preprocessing.io import canonical
from riseup.preprocessing.io import features as features_io

from .test_batch_run import _Process, _run, _stored_config, _sweep_kwargs
from .test_canonical import _store


def test_an_old_store_has_an_unknown_build(tmp_path):
    assert canonical.read_build_record(_store(tmp_path)) is None


def test_a_fresh_build_opens_and_a_resume_keeps_its_id(tmp_path):
    root = _store(tmp_path)
    first = canonical.start_build(root, command="x", overwrite=False)
    assert canonical.read_build_record(root)["complete"] is False
    assert canonical.start_build(root, command="x", overwrite=False) == first  # resume
    assert canonical.start_build(root, command="x", overwrite=True) != first  # rebuild


def test_a_finished_build_is_not_resumed(tmp_path):
    root = _store(tmp_path)
    first = canonical.start_build(root, command="x", overwrite=False)
    canonical.finish_build(root, first)
    record = canonical.read_build_record(root)
    assert record["complete"] is True and record["finished_utc"]
    assert canonical.start_build(root, command="x", overwrite=False) != first


def test_a_clean_run_finishes_its_build(tmp_path):
    root = _store(tmp_path)
    _run(root, _Process())
    record = canonical.read_build_record(root)
    assert record["complete"] is True and len(record["build_id"]) == 32


def test_a_crashed_run_leaves_the_build_open_and_its_retry_resumes_it(tmp_path):
    root = _store(tmp_path)
    _run(root, _Process(crash={"sub-003"}))
    open_record = canonical.read_build_record(root)
    assert open_record["complete"] is False
    _run(root, _Process())
    closed = canonical.read_build_record(root)
    assert closed["complete"] is True and closed["build_id"] == open_record["build_id"]


def test_a_sweep_in_the_same_run_records_the_build_it_came_from(tmp_path):
    root = _store(tmp_path)
    kwargs = _sweep_kwargs()
    _run(root, _Process(), **kwargs)
    config = _stored_config(root, kwargs["feature_slug"])
    assert config["canonical_build_id"] == canonical.read_build_record(root)["build_id"]
    # Recorded, never compared: it is not one of the analysis's thresholds.
    assert "canonical_build_id" not in features_io.CONFIG_KEYS


def test_only_a_complete_build_has_an_id_to_record(tmp_path):
    """``canonical.complete_build_id``: what a feature set, statistics or a run records as the build it read."""
    root = _store(tmp_path)
    assert canonical.complete_build_id(root) is None  # no record: unknown
    build_id = canonical.start_build(root, command="x", overwrite=False)
    assert canonical.complete_build_id(root) is None  # unfinished: unknown
    canonical.finish_build(root, build_id)
    assert canonical.complete_build_id(root) == build_id


@pytest.mark.parametrize("recorded, current, other", [
    ("a" * 32, "a" * 32, False),  # the same build
    ("a" * 32, "b" * 32, True),  # another build: the one refusal
    (None, "b" * 32, False),  # recorded before build records existed: unknown, never out of date
    ("a" * 32, None, False),  # a store without a record: unknown
    ("", "b" * 32, False),
])
def test_another_build_is_known_on_both_sides_and_different(recorded, current, other):
    assert canonical.is_other_build(recorded, current) is other


def test_the_build_record_is_not_mistaken_for_a_table(tmp_path):
    root = _store(tmp_path)
    _run(root, _Process())
    tables = canonical.read_canonical_tables(root, epoch_length_s=60, progress=False)
    assert set(tables) == set(canonical.CANONICAL_TABLES)
    assert json.loads((root / "wearables" / canonical.BUILD_RECORD).read_text(encoding="utf-8"))["complete"]


# --- what a build was made with ----------------------------------------------------------------

from riseup.preprocessing.build_settings import BuildSettings, BuildSettingsMismatch  # noqa: E402

SOFTWARE = {"riseup": "0.1", "scikit-digital-health": "0.17.15", "neurokit2": "0.2.13",
            "numpy": "2", "python": "3.14"}


def _settings(**changes) -> BuildSettings:
    settings = {"epoch_length_s": 60, "calibration_min_hours": 24.0, "batch_size": 5, "workers": 1,
                "participants": None}
    software = {**SOFTWARE, **changes.pop("software", {})}
    settings.update(changes)
    return BuildSettings(runner="e4", settings=settings, unhashed=("batch_size", "participants", "workers"),
                         software=software, commit="abc123")


def test_a_build_records_its_settings_software_and_fingerprint(tmp_path):
    canonical.start_build(tmp_path, command="test", overwrite=True, settings=_settings())
    record = canonical.read_build_record(tmp_path)
    assert record["settings"]["calibration_min_hours"] == 24.0
    assert record["software"]["scikit-digital-health"] == "0.17.15"
    assert record["commit"] == "abc123" and record["runner"] == "e4"
    assert record["fingerprint"] == _settings().fingerprint and record["fingerprint"].startswith("sha256:")
    canonical.finish_build(tmp_path, record["build_id"])
    assert canonical.read_build_record(tmp_path)["fingerprint"] == record["fingerprint"]  # kept on finishing


def test_who_was_processed_how_many_at_a_time_and_the_commit_leave_the_fingerprint_alone():
    base = _settings().fingerprint
    assert _settings(batch_size=50, participants=["sub-001"]).fingerprint == base
    assert _settings(workers=4).fingerprint == base
    assert dataclasses_replace_commit(_settings(), "def456").fingerprint == base
    assert _settings(calibration_min_hours=36.0).fingerprint != base
    assert _settings(software={"scikit-digital-health": "0.18.0"}).fingerprint != base
    assert _settings(software={"numpy": "3"}).fingerprint == base  # recorded, not fingerprinted


def test_a_pathway_package_enters_that_pathways_fingerprint_alone(monkeypatch):
    # Installing a package only one pathway uses, or not, moves no other pathway's fingerprint.
    import dataclasses

    from riseup.preprocessing import build_settings

    monkeypatch.setitem(build_settings.PATHWAY_PACKAGES, "axivity", ("a-reader",))
    without, with_it = {"software": {"a-reader": None}}, {"software": {"a-reader": "1.0"}}
    assert _settings(**without).fingerprint == _settings(**with_it).fingerprint  # the E4 pathway
    on_axivity = dataclasses.replace(_settings(**with_it), runner="axivity")
    assert dataclasses.replace(_settings(**without), runner="axivity").fingerprint != on_axivity.fingerprint


def test_no_build_records_or_fingerprints_actipy():
    # RISE UP reads Axivity files without actipy, so no build depends on it.
    from riseup.preprocessing import build_settings

    assert "actipy" not in build_settings.RECORDED_PACKAGES
    assert all("actipy" not in build_settings.fingerprinted_packages(r) for r in ("axivity", "e4", "eplus"))


def test_every_pathway_with_its_own_packages_is_a_runner():
    import importlib

    from riseup.preprocessing import build_settings

    for runner in build_settings.PATHWAY_PACKAGES:
        assert hasattr(importlib.import_module(f"riseup.run.{runner}"), "run"), runner


def dataclasses_replace_commit(settings: BuildSettings, commit: str) -> BuildSettings:
    import dataclasses

    return dataclasses.replace(settings, commit=commit)


def test_a_resume_with_other_settings_is_refused_naming_each_difference(tmp_path):
    build = canonical.start_build(tmp_path, command="test", overwrite=True, settings=_settings())
    assert canonical.start_build(tmp_path, command="test", overwrite=False,
                                 settings=_settings(batch_size=5)) == build
    # A build started on several cores may be finished on one: the count changes only the speed.
    assert canonical.start_build(tmp_path, command="test", overwrite=False,
                                 settings=_settings(workers=8)) == build
    with pytest.raises(BuildSettingsMismatch, match="calibration_min_hours: started 24.0, now 36.0"):
        canonical.start_build(tmp_path, command="test", overwrite=False, settings=_settings(calibration_min_hours=36.0))
    with pytest.raises(BuildSettingsMismatch, match="scikit-digital-health: started 0.17.15, now 0.18.0"):
        canonical.start_build(tmp_path, command="test", overwrite=False,
                              settings=_settings(software={"scikit-digital-health": "0.18.0"}))
    # --overwrite starts a new build with the new settings.
    assert canonical.start_build(tmp_path, command="test", overwrite=True,
                                 settings=_settings(calibration_min_hours=36.0)) != build


def test_a_build_that_recorded_no_settings_resumes_whatever_is_asked(tmp_path):
    build = canonical.start_build(tmp_path, command="test", overwrite=True)
    assert canonical.start_build(tmp_path, command="test", overwrite=False,
                                 settings=_settings(calibration_min_hours=36.0)) == build


def test_a_runner_records_every_build_setting_and_nothing_else():
    from riseup.run import _entry, e4

    settings = _entry.build_settings("e4", e4.get_args(["--data-root", "/tmp/x", "--sensors", "accelerometer", "--batch-size", "7"]))
    assert {"calibration_min_hours", "sensors", "eda_range_us", "min_session_hours"} <= set(settings.settings)
    assert not set(settings.settings) & {"data_root", "overwrite", "dry_run", "with_features", "signal_column"}
    assert set(settings.unhashed) == {"batch_size", "participants", "workers"}


def test_a_runner_refuses_a_resume_with_other_settings_with_exit_code_one(tmp_path, capsys, monkeypatch):
    from riseup.run import _entry

    canonical.start_build(tmp_path, command="test", overwrite=True, settings=_settings())

    def run(args):
        canonical.start_build(tmp_path, command="test", overwrite=False, settings=_settings(epoch_length_s=30))
        return 0

    assert _entry.run_main("e4", run, lambda argv: None, []) == 1
    assert "REFUSED: this store's unfinished build was started with different settings" in capsys.readouterr().err


# --- did the last recorded build finish? (canonical.last_build) ------------------------------------------------------


def _marker(root, pid: int, host: str | None = None) -> None:
    import socket

    from riseup.preprocessing.io import run_marker

    run_marker.marker_path(root).write_text(json.dumps({
        "host": host or socket.gethostname(), "pid": pid, "command": "x"}), encoding="utf-8", newline="\n")


def test_last_build_is_unrecorded_finished_stopped_or_running(tmp_path):
    """One reading of the record beside the run marker, which the runner's check and the dashboard share."""
    import os

    root = _store(tmp_path)
    assert canonical.last_build(root).state == canonical.BUILD_UNRECORDED
    assert not canonical.last_build(root).unfinished  # unknown, never unfinished

    build = canonical.start_build(root, command="x", overwrite=False)
    stopped = canonical.last_build(root)
    assert stopped.state == canonical.BUILD_STOPPED and stopped.unfinished
    assert stopped.started_utc == canonical.read_build_record(root)["started_utc"]

    _marker(root, 999_999_9)  # a dead process's marker: the build still stopped
    assert canonical.last_build(root).state == canonical.BUILD_STOPPED
    _marker(root, os.getpid())  # a live one: a run is writing the dataset now
    running = canonical.last_build(root)
    assert running.state == canonical.BUILD_RUNNING and running.marker["pid"] == os.getpid()
    _marker(root, 1, host="another-machine")  # cannot be checked from here: running, as the runners treat it
    assert canonical.last_build(root).state == canonical.BUILD_RUNNING

    canonical.finish_build(root, build)
    finished = canonical.last_build(root)
    assert finished.state == canonical.BUILD_FINISHED and not finished.unfinished
    assert canonical.complete_build_id(root) == finished.record["build_id"] == build
