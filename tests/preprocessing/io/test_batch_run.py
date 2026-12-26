"""``io/batch_run.run_batches``: the store-building loop the raw-sensor runners share.

Driven with a fake ``process`` returning small conformant frames, so each rule is
pinned with no signal: a refusal is recorded and the store completes; a crash
leaves its whole batch unwritten and the store pending; a retry without
``overwrite`` redoes exactly that batch; ``overwrite`` removes a shard a previous
run left before it writes.
"""

import concurrent.futures
import contextlib
import dataclasses
import functools
import json
import multiprocessing
import os
import pathlib
import time
import warnings

import pandas as pd
import pytest

from riseup.preprocessing.build_settings import BuildSettings, BuildSettingsMismatch
from riseup.preprocessing.io import batch_run, canonical
from riseup.preprocessing.io import features as features_io
from riseup.preprocessing.provenance import ParticipantRefused
from riseup.preprocessing.tables import epochs as epoch_table

from .test_canonical import _all_tables, _epochs, _store

#: Two batches at two per shard: sub-001/sub-002 in shard 0, sub-003/sub-004 in 1.
PIDS = ["sub-001", "sub-002", "sub-003", "sub-004"]


def _provenance() -> dict:
    return {
        "dataset": "axivity", "qc": {}, "time_axis": "recorded", "fs": 100.0,
        "wear_method": "accel_threshold", "timezone": "Europe/London",
        "single_timezone_assumed": True, "resampling": None, "n_sessions": 1,
        "n_sessions_calibrated": 1, "n_sessions_calibrated_above_target": 0, "n_sessions_without_night": 0,
        "sessions": [],
    }


class _Process:
    """A ``process`` callable whose answer per participant the test sets."""

    def __init__(self, refuse=(), crash=()):
        self.refuse, self.crash, self.calls = set(refuse), set(crash), []

    def __call__(self, participant):
        self.calls.append(participant)
        if participant in self.refuse:
            raise ParticipantRefused(f"{participant} declined by design")
        if participant in self.crash:
            raise RuntimeError(f"{participant} crashed")
        return {
            "participant_id": participant,
            **_all_tables(pid=participant),
            "epochs_aggregated": None,
            "nightly": None,
            "provenance": _provenance(),
        }


def _run(root, process, *, overwrite=False, **kwargs):
    plan = canonical.plan_shards(PIDS, persons_per_shard=2)
    result = batch_run.run_batches(
        root, plan, process=process, epoch_length_s=60, aggregate_to=None,
        overwrite=overwrite, **kwargs,
    )
    return plan, result


def _stored(root):
    epochs = canonical.read_canonical_tables(
        root, tables=["epochs"], epoch_length_s=60, progress=False
    )["epochs"]
    return set(epochs["participant_id"])


def _empty_sweep(subject):
    return {
        "features": batch_run.batch_frame([], "windowed_features"),
        "qc": batch_run.batch_frame([], "window_qc"),
    }


def _sweep_kwargs(**thresholds):
    """The sweep's keyword arguments; ``thresholds`` override the config's values."""
    config = dict(epoch_length_s=60, length=1, step_size=1, signal_column="enmo")
    values = dict(
        min_wear_fraction_per_hour=0.5, min_valid_hours_per_day=16,
        min_valid_days_per_window=5, min_populated_profile_bins=16,
        cosinor_transform="log_mg_plus_1", max_gap_days=0, descriptive_gate="worn",
        hourly_wear_rule="flag", max_signal_value=None,
    ) | thresholds
    return {
        "sweep": _empty_sweep,
        "feature_slug": features_io.config_slug(**config),
        "feature_config": features_io.store_config(**config, **values),
    }


def _stored_config(root, slug):
    return json.loads((features_io.config_dir(root, slug) / "config.json").read_text(encoding="utf-8"))


def test_a_clean_run_finishes_and_coalesces(tmp_path):
    root = _store(tmp_path)
    _, result = _run(root, _Process())
    assert result.complete and result.exit_code == 0 and result.n_written == 4
    for table, length in [("epochs", 60), ("intervals", None), ("daily", None)]:
        assert canonical.canonical_path(root, table, epoch_length_s=length).exists()
        assert not canonical.canonical_shard_dir(root, table, epoch_length_s=length).is_dir()
    assert _stored(root) == set(PIDS)
    assert all(canonical.qc_path(root, pid).exists() for pid in PIDS)


# --- the recordings over the clipped limit, named at a build's end -------------------------------------


class _Clipped(_Process):
    """A ``process`` whose participants' sessions hold the clipped shares given; everyone else's hold 0."""

    def __init__(self, shares, **kwargs):
        super().__init__(**kwargs)
        self.shares = shares

    def __call__(self, participant):
        subject = super().__call__(participant)
        subject["provenance"]["sessions"] = [
            {"session_id": f"ses-{i + 1:02d}", "qc": {"frac_accel_axis_saturated": share,
                                                     "accel_rails_g": None if share is None else [-2.0, 1.984375]}}
            for i, share in enumerate(self.shares.get(participant, [0.0]))]
        return subject


def test_a_build_names_the_recordings_over_the_clipped_limit_and_removes_none(tmp_path, capsys):
    root = _store(tmp_path)
    _, result = _run(root, _Clipped({"sub-002": [0.0, 0.612], "sub-004": [None]}))
    capsys.readouterr()
    batch_run.report_clipped_recordings(result, root)
    said = capsys.readouterr().out
    assert "1 of 4 recording(s) checked have more than 1 % of samples" in said
    assert "sub-002 ses-02: 61.2 %" in said and "sub-001" not in said
    assert "Nothing was removed. To leave one out, " in said and "participants file" in said
    # Only what a source supports: no protocol is said to leave such a recording out.
    assert "UK Biobank" not in said and "protocol" not in said
    assert "1 recording(s) could not be checked" in said
    assert _stored(root) == set(PIDS)


def test_a_resumed_build_counts_the_recordings_written_before_it_stopped(tmp_path, capsys):
    root = _store(tmp_path)
    _run(root, _Clipped({"sub-001": [0.2]}, crash={"sub-003"}))
    _, result = _run(root, _Clipped({}))
    assert result.complete and result.n_written == 2
    capsys.readouterr()
    batch_run.report_clipped_recordings(result, root)
    assert "sub-001 ses-01: 20 %" in capsys.readouterr().out


def test_the_recordings_over_the_clipped_limit_are_listed_in_order(tmp_path, capsys, monkeypatch):
    root = _store(tmp_path)
    _, result = _run(root, _Clipped({"sub-001": [0.2, 0.3], "sub-003": [0.4]}))
    listed = sorted(canonical.qc_records(root), reverse=True)  # a listing comes in any order
    monkeypatch.setattr(canonical, "qc_records", lambda root: listed)
    capsys.readouterr()
    batch_run.report_clipped_recordings(result, root)
    named = [line.split(":")[0].strip() for line in capsys.readouterr().out.splitlines() if line.startswith("  sub-")]
    assert named == ["sub-001 ses-01", "sub-001 ses-02", "sub-003 ses-01"]


@pytest.mark.parametrize("text", ["{not json", "[]", "{}", '{"participant_id": "sub-002", "sessions": 3}',
                                  '{"participant_id": "sub-002", "sessions": [{"qc": {"accel_rails_g": [-2, 2], '
                                  '"frac_accel_axis_saturated": "much"}}]}'])
def test_a_qc_record_that_cannot_be_read_never_fails_a_finished_build(tmp_path, capsys, text):
    root = _store(tmp_path)
    _, result = _run(root, _Clipped({"sub-001": [0.2]}))
    pathlib.Path(canonical.qc_path(root, "sub-002")).write_text(text, encoding="utf-8", newline="\n")
    capsys.readouterr()
    batch_run.report_clipped_recordings(result, root)
    said = capsys.readouterr().out
    assert "sub-001 ses-01: 20 %" in said
    assert "1 quality record(s) could not be read" in said and "sub-002" in said


def test_a_build_with_none_over_the_clipped_limit_says_so_and_an_unfinished_one_says_nothing(tmp_path, capsys):
    root = _store(tmp_path)
    _, unfinished = _run(root, _Clipped({"sub-001": [0.2]}, crash={"sub-003"}))
    capsys.readouterr()
    batch_run.report_clipped_recordings(unfinished, root)
    assert capsys.readouterr().out == ""
    _, finished = _run(root, _Clipped({"sub-002": [None]}), overwrite=True)
    capsys.readouterr()
    batch_run.report_clipped_recordings(finished, root)
    said = capsys.readouterr().out
    assert "0 of 3 recording(s) checked have more than 1 % of samples" in said
    assert "1 recording(s) could not be checked" in said and "To leave one out" not in said


class _Stopped(Exception):
    """Raised by a spy to stop a run once it has seen what it needs."""


def test_a_batch_writes_the_tables_the_store_declares_computed(tmp_path, monkeypatch):
    """The tables a batch hands the writer are ``canonical.COMPUTED_TABLES``, the one definition."""
    root = _store(tmp_path)
    handed = []

    def spy(tables, *args, **kwargs):
        handed.append(tuple(tables))
        raise _Stopped

    monkeypatch.setattr(canonical, "COMPUTED_TABLES", ("epochs", "intervals"))
    monkeypatch.setattr(canonical, "write_canonical_shard", spy)
    with pytest.raises(_Stopped):
        _run(root, _Process())
    assert handed == [("epochs", "intervals")]


def test_a_refusal_is_recorded_and_does_not_block_completion(tmp_path, capsys):
    root = _store(tmp_path)
    _, result = _run(root, _Process(refuse={"sub-002"}))
    assert result.complete and result.exit_code == 0
    assert [p for p, _ in result.refused] == ["sub-002"] and result.failed == ()
    assert _stored(root) == set(PIDS) - {"sub-002"}
    assert not canonical.qc_path(root, "sub-002").exists()
    assert "sub-002: REFUSED" in capsys.readouterr().out


def _refused(root):
    """The build record's refusals, as ``(participant_id, reason)``."""
    return [(item["participant_id"], item["reason"]) for item in canonical.recorded_refusals(root)]


def test_the_build_record_keeps_a_refusal_and_an_empty_list_when_there_is_none(tmp_path):
    root = _store(_folder(tmp_path, "refused"))
    _run(root, _Process(refuse={"sub-002"}))
    assert canonical.read_build_record(root)["participants_refused"] == [
        {"participant_id": "sub-002", "reason": "sub-002 declined by design"}]
    other = _store(_folder(tmp_path, "none"))
    _run(other, _Process())
    assert canonical.read_build_record(other)["participants_refused"] == []
    # A result, never a setting: the fingerprint does not move.
    assert "participants_refused" not in (canonical.read_build_record(root).get("settings") or {})


def test_a_refusal_and_a_failure_then_a_resume_end_with_the_refusal_in_the_build_record(tmp_path):
    """The refused participant's batch is written in the first run, never met again; the failed one's is redone."""
    root = _store(tmp_path)
    _, first = _run(root, _Process(refuse={"sub-001"}, crash={"sub-003"}))
    assert not first.complete and _refused(root) == [("sub-001", "sub-001 declined by design")]
    _, resumed = _run(root, _Process())
    assert resumed.complete and resumed.refused == ()  # this run's alone
    assert _refused(root) == [("sub-001", "sub-001 declined by design")]
    assert canonical.read_build_record(root)["complete"] is True


def test_a_refusal_in_a_crashed_batch_reaches_the_build_record_when_a_resume_writes_the_batch(tmp_path):
    root = _store(tmp_path)
    _, first = _run(root, _Process(refuse={"sub-003"}, crash={"sub-004"}))
    assert first.refused == (("sub-003", "sub-003 declined by design"),) and _refused(root) == []
    assert batch_run.build_refusals(root, first) == [
        {"participant_id": "sub-003", "reason": "sub-003 declined by design"}]
    _run(root, _Process(refuse={"sub-003"}))
    assert _refused(root) == [("sub-003", "sub-003 declined by design")]


def _stop_at_sub_003(subject, features):
    """A ``describe`` that stops the run at sub-003, the second batch's first member: the first batch is written."""
    if subject["participant_id"] == "sub-003":
        raise _Stop
    return []


def test_a_refusal_in_a_written_batch_survives_a_run_stopped_before_its_end_and_a_resume(tmp_path):
    root = _store(tmp_path)
    with pytest.raises(_Stop):
        _run(root, _Process(refuse={"sub-002"}), describe=_stop_at_sub_003)
    record = canonical.read_build_record(root)
    assert record["complete"] is False and _refused(root) == [("sub-002", "sub-002 declined by design")]
    _, resumed = _run(root, _Process())
    assert resumed.complete and resumed.n_batches_already_done == 1
    assert _refused(root) == [("sub-002", "sub-002 declined by design")]
    assert canonical.read_build_record(root)["build_id"] == record["build_id"]


def test_a_build_record_written_before_refusals_were_kept_resumes(tmp_path):
    """A record with no ``participants_refused`` is an empty list: the resume is not refused, and the key is added."""
    root = _store(tmp_path)
    _run(root, _Process(crash={"sub-003"}))
    path = canonical.build_record_path(root)
    record = json.loads(path.read_text(encoding="utf-8"))
    del record["participants_refused"]
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    _, resumed = _run(root, _Process(refuse={"sub-004"}))
    assert resumed.complete
    finished = canonical.read_build_record(root)
    assert finished["build_id"] == record["build_id"]
    assert _refused(root) == [("sub-004", "sub-004 declined by design")]


def test_overwrite_starts_the_build_records_refusals_empty(tmp_path):
    root = _store(tmp_path)
    _run(root, _Process(refuse={"sub-002"}))
    _run(root, _Process(), overwrite=True)
    assert _refused(root) == []


def test_the_summary_says_where_the_refusals_are_kept(tmp_path, capsys):
    root = _store(tmp_path)
    _, result = _run(root, _Process(refuse={"sub-002"}))
    batch_run.print_result(result, root)
    assert f"kept in the build record ({canonical.build_record_path(root)}):" in capsys.readouterr().out


class _Averaging(_Process):
    """A process that averages its epochs to hours as ``extract_canonical_tables`` does, ``mad`` computed or not."""

    def __init__(self, mad=0.02):
        super().__init__()
        self.mad = mad

    def __call__(self, participant):
        subject = super().__call__(participant)
        subject["epochs"]["mad"] = self.mad
        subject["epochs_aggregated"] = epoch_table.aggregate_epochs(
            subject["epochs"], target_epoch_length_s=3600, worn_only_means=epoch_table.WORN_MEAN_CHANNELS,
            min_valid_fraction=0.5)
        return subject


def _aggregate_and_report(root, process, capfd, workers=1):
    plan = canonical.plan_shards(PIDS, persons_per_shard=2)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        result = batch_run.run_batches(root, plan, process=process, epoch_length_s=60, aggregate_to=3600,
                                       overwrite=False, workers=workers)
    batch_run.print_result(result, root)
    assert result.complete
    return capfd.readouterr()  # what the worker processes print too


@pytest.mark.parametrize("workers", [1, 2])
def test_mad_left_out_of_the_hourly_table_is_said_once_a_run_as_a_note(tmp_path, capfd, workers):
    """The default settings compute it and write an hourly table: four participants, one note, and no warning."""
    said = _aggregate_and_report(_store(tmp_path), _Averaging(), capfd, workers)
    assert said.out.count("note: mad is not carried to the 3600 s epochs") == 1
    assert "dropping a populated" not in said.out + said.err


def test_a_build_with_no_mad_to_leave_out_says_nothing_of_it(tmp_path, capfd):
    said = _aggregate_and_report(_store(tmp_path), _Averaging(mad=float("nan")), capfd)
    assert "note:" not in said.out


def _lacking_eda(subject):
    """A quality record's skin conductance summary: sub-002 has none in its one session, sub-003 in one of two."""
    participant = subject["participant_id"]
    n_sessions = 2 if participant == "sub-003" else 1
    n_skipped = 1 if participant in ("sub-002", "sub-003") else 0
    return {"modalities": {"eda": {"n_sessions": n_sessions, "n_sessions_skipped": n_skipped}}}


LACKING_EDA = {"eda": {"every_session": ["sub-002"], "some_sessions": ["sub-003"]}}


def test_the_build_record_keeps_the_participants_built_without_a_sensor_and_an_empty_map_when_there_is_none(tmp_path):
    root = _store(_folder(tmp_path, "lacking"))
    _run(root, _Process(), qc_extra=_lacking_eda)
    assert canonical.read_build_record(root)[canonical.PARTICIPANTS_WITHOUT_SENSORS] == LACKING_EDA
    other = _store(_folder(tmp_path, "none"))
    _run(other, _Process())
    assert canonical.read_build_record(other)[canonical.PARTICIPANTS_WITHOUT_SENSORS] == {}
    # A result, never a setting: the fingerprint does not move.
    assert canonical.PARTICIPANTS_WITHOUT_SENSORS not in (canonical.read_build_record(root).get("settings") or {})


def test_the_participants_built_without_a_sensor_are_kept_across_a_failure_and_a_resume(tmp_path):
    """sub-002's batch is written in the first run and never met again; sub-003's fails with sub-004 and is redone."""
    root = _store(tmp_path)
    _, first = _run(root, _Process(crash={"sub-004"}), qc_extra=_lacking_eda)
    assert not first.complete
    assert canonical.recorded_without_sensors(root) == {"eda": {"every_session": ["sub-002"], "some_sessions": []}}
    _, resumed = _run(root, _Process(), qc_extra=_lacking_eda)
    assert resumed.complete and canonical.recorded_without_sensors(root) == LACKING_EDA


def test_a_build_record_written_before_the_participants_without_a_sensor_were_kept_resumes(tmp_path):
    root = _store(tmp_path)
    _run(root, _Process(crash={"sub-004"}), qc_extra=_lacking_eda)
    path = canonical.build_record_path(root)
    record = json.loads(path.read_text(encoding="utf-8"))
    del record[canonical.PARTICIPANTS_WITHOUT_SENSORS]
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    assert canonical.recorded_without_sensors(root) == {}
    _, resumed = _run(root, _Process(), qc_extra=_lacking_eda)
    assert resumed.complete
    # The earlier run's sub-002 is not met again, so it is not listed: the record keeps what it was told.
    assert canonical.recorded_without_sensors(root) == {"eda": {"every_session": [], "some_sessions": ["sub-003"]}}


def test_overwrite_starts_the_participants_built_without_a_sensor_empty(tmp_path):
    root = _store(tmp_path)
    _run(root, _Process(), qc_extra=_lacking_eda)
    _run(root, _Process(), overwrite=True)
    assert canonical.recorded_without_sensors(root) == {}


def test_a_participant_met_again_is_listed_as_this_run_made_them():
    recorded = {"eda": {"every_session": ["sub-001", "sub-002"], "some_sessions": []}}
    assert canonical._without_sensors(recorded, {"sub-001"}, [("sub-001", {"bvp": "some_sessions"})]) == {
        "bvp": {"every_session": [], "some_sessions": ["sub-001"]},
        "eda": {"every_session": ["sub-002"], "some_sessions": []},
    }
    with pytest.raises(ValueError, match="not one of"):
        canonical._without_sensors({}, set(), [("sub-001", {"eda": "half"})])


def test_a_store_with_no_build_record_is_told_nothing(tmp_path):
    root = _store(tmp_path)
    assert canonical.record_without_sensors(root, [("sub-001", {"eda": "every_session"})]) == {
        "eda": {"every_session": ["sub-001"], "some_sessions": []}}
    assert not canonical.build_record_path(root).exists()


def test_the_summary_names_the_participants_built_without_a_sensor_per_sensor(tmp_path, capsys):
    root = _store(tmp_path)
    _, result = _run(root, _Process(), qc_extra=_lacking_eda)
    capsys.readouterr()
    batch_run.print_result(result, root)
    out = capsys.readouterr().out
    assert (f"2 participant(s) built without a sensor in some or all of their sessions, kept in the build record "
            f"({canonical.build_record_path(root)})") in out
    assert "  eda in every session: 1 (sub-002)\n  eda in some sessions: 1 (sub-003)" in out
    other = _store(_folder(tmp_path, "none"))
    _, result = _run(other, _Process())
    capsys.readouterr()
    batch_run.print_result(result, other)
    assert "built without a sensor" not in capsys.readouterr().out


class _Killed(BaseException):
    """A kill between the build record's refusals and the batch's shards (a ``BaseException``, as an interrupt is)."""


def test_a_participant_refused_in_a_batch_that_never_landed_and_built_on_the_resume_leaves_the_refusals(
        tmp_path, monkeypatch):
    """The refusals are recorded before the batch's shards: a kill between the two leaves sub-001 recorded and its
    batch pending. Its input fixed, the resume builds sub-001, and the record no longer lists it."""
    root = _store(tmp_path)
    real = canonical.write_canonical_shard

    def killed(*args, **kwargs):
        raise _Killed

    monkeypatch.setattr(canonical, "write_canonical_shard", killed)
    with pytest.raises(_Killed):
        _run(root, _Process(refuse={"sub-001"}))
    assert _refused(root) == [("sub-001", "sub-001 declined by design")]
    monkeypatch.setattr(canonical, "write_canonical_shard", real)
    _, resumed = _run(root, _Process())
    assert resumed.complete and _stored(root) == set(PIDS)
    assert _refused(root) == [] and batch_run.build_refusals(root, resumed) == []


def test_a_participant_listed_without_a_sensor_in_a_batch_that_never_landed_and_refused_on_the_resume_leaves_it(
        tmp_path, monkeypatch):
    """Who was built without a sensor is recorded before the batch's shards: a kill between the two leaves sub-002
    listed and its batch pending. The resume refuses sub-002, whose entry is set anew with its batch: it leaves the
    list of those built without a sensor and joins the refusals, since it has no tables."""
    root = _store(tmp_path)
    real = canonical.write_canonical_shard

    def killed(*args, **kwargs):
        raise _Killed

    monkeypatch.setattr(canonical, "write_canonical_shard", killed)
    with pytest.raises(_Killed):
        _run(root, _Process(), qc_extra=_lacking_eda)
    assert canonical.recorded_without_sensors(root) == {"eda": {"every_session": ["sub-002"], "some_sessions": []}}
    monkeypatch.setattr(canonical, "write_canonical_shard", real)
    _, resumed = _run(root, _Process(refuse={"sub-002"}), qc_extra=_lacking_eda)
    assert resumed.complete and _stored(root) == set(PIDS) - {"sub-002"}
    assert canonical.recorded_without_sensors(root) == {"eda": {"every_session": [], "some_sessions": ["sub-003"]}}
    assert _refused(root) == [("sub-002", "sub-002 declined by design")]


def test_a_build_recorded_without_the_batch_loop_has_no_participants_without_sensors(tmp_path):
    """A command that opens and finishes its build record itself, without ``io/batch_run``, writes neither list:
    only the batch loop keeps them."""
    root = _store(tmp_path)
    build_id = canonical.start_build(root, command="a command", overwrite=True)
    canonical.finish_build(root, build_id)
    record = canonical.read_build_record(root)
    assert record["complete"] is True
    assert canonical.PARTICIPANTS_WITHOUT_SENSORS not in record and canonical.PARTICIPANTS_REFUSED not in record


def test_the_build_records_refusals_are_written_whole_and_only_when_they_change(tmp_path, monkeypatch):
    """Renamed into place, so a write that fails leaves the record as it was, never torn (a torn record reads as no
    record, and the resume would start a new build over the old shards); and written only when the list changes."""
    root = _store(tmp_path)
    record_path = pathlib.Path(canonical.build_record_path(root))
    real_write_bytes = canonical.paths.write_bytes
    writes = []

    def counted(path, data, filesystem):
        if pathlib.Path(path) == record_path:
            record = json.loads(data)
            writes.append((record.get("participants_refused"), record.get(canonical.PARTICIPANTS_WITHOUT_SENSORS),
                           record["complete"]))
        return real_write_bytes(path, data, filesystem)

    monkeypatch.setattr(canonical.paths, "write_bytes", counted)
    _run(root, _Process(refuse={"sub-001"}, crash={"sub-003"}))
    # The build opened (every write of the record is renamed into place, its opening too), the two keys set empty,
    # then the refusal; nobody was made without a sensor.
    refusal = [{"participant_id": "sub-001", "reason": "sub-001 declined by design"}]
    assert writes == [(None, None, False), ([], None, False), ([], {}, False), (refusal, {}, False)]
    writes.clear()
    # The resume: the record has the key, and the second batch adds and drops nothing, so the writes are the resume's
    # own entry (canonical.start_build) and the end's.
    _run(root, _Process())
    assert writes == [(refusal, {}, False), (refusal, {}, True)]
    assert len(canonical.read_build_record(root)[canonical.RESUMED]) == 1

    before = record_path.read_bytes()

    def half_then_full_disk(self, data, *args, **kwargs):
        """The disk fills half-way through the write."""
        with open(self, "wb") as handle:
            handle.write(data[: len(data) // 2] if isinstance(data, bytes) else data[: len(data) // 2].encode())
        raise OSError("No space left on device")

    monkeypatch.setattr(pathlib.Path, "write_bytes", half_then_full_disk)
    monkeypatch.setattr(pathlib.Path, "write_text", half_then_full_disk)
    with pytest.raises(OSError, match="No space left"):
        canonical.record_refusals(root, [("sub-004", "declined")], members=["sub-004"])
    monkeypatch.undo()
    assert record_path.read_bytes() == before and canonical.read_build_record(root) is not None


def test_a_crash_leaves_its_whole_batch_unwritten_and_the_store_pending(tmp_path, capsys):
    root = _store(tmp_path)
    plan, result = _run(root, _Process(crash={"sub-003"}))
    assert not result.complete and result.exit_code == 1
    assert [p for p, _ in result.failed] == ["sub-003"] and result.n_batches_pending == 1
    assert batch_run.pending_batches(root, plan, [60]) == {1}
    # The crashed batch's healthy member did not land either: a shard is all of
    # its participants or none.
    assert not canonical.qc_path(root, "sub-004").exists()
    assert canonical.qc_path(root, "sub-001").exists()
    # Nothing finalized, nothing coalesced.
    assert not canonical.canonical_path(root, "epochs", epoch_length_s=60).exists()
    assert not (
        canonical.canonical_shard_dir(root, "epochs", epoch_length_s=60) / canonical.COMPLETE_MARKER
    ).exists()
    assert "The build is left unfinished" in capsys.readouterr().err


class _OutOfMemory(_Process):
    """A participant whose processing the computer has not the memory for, as NumPy says it (``sub-003`` unless
    another is named)."""

    def __init__(self, runs_out: str = "sub-003", **kwargs):
        super().__init__(**kwargs)
        self.runs_out = runs_out

    def __call__(self, participant):
        if participant == self.runs_out:
            import numpy as np

            np.empty(2**52, dtype=np.uint8)  # 4 PiB: refused at once, before anything is allocated
        return super().__call__(participant)


@pytest.mark.parametrize("workers", [1, 2])
def test_running_out_of_memory_in_a_participant_ends_the_run_with_its_batch_unwritten_and_resumable(tmp_path,
                                                                                                    workers):
    """Not that participant's failure: the run ends at once, as running out of memory does anywhere (exit 6 at the
    runner), the batch before it kept, its own unwritten, and the same run resumes there; with workers alike."""
    root = _store(tmp_path)
    process = _OutOfMemory()
    with pytest.raises(batch_run.ParticipantOutOfMemory, match="while sub-003 was processed: Unable to allocate") \
            as raised:
        _run(root, process, workers=workers)
    assert isinstance(raised.value, MemoryError) and raised.value.participant == "sub-003"
    if workers == 1:
        assert process.calls == ["sub-001", "sub-002"]  # and sub-003, which ran out: sub-004 is never started
    assert multiprocessing.active_children() == []
    assert canonical.qc_path(root, "sub-002").exists() and not canonical.qc_path(root, "sub-003").exists()
    assert not canonical.epochs_in_one_file(root, 60)
    assert canonical.read_build_record(root)["complete"] is False
    retry = _Process()
    _, result = _run(root, retry)
    assert retry.calls == ["sub-003", "sub-004"]
    assert result.complete and _stored(root) == set(PIDS)


@pytest.mark.parametrize("workers", [1, 2])
def test_running_out_of_memory_in_a_participant_not_first_in_its_batch_leaves_the_whole_batch_unwritten(tmp_path,
                                                                                                         workers):
    """sub-004, second in its batch, runs out after sub-003 was processed: the batch is written whole or not at all,
    so sub-003's tables and quality record are not written either, and the resume processes both again."""
    root = _store(tmp_path)
    process = _OutOfMemory("sub-004")
    with pytest.raises(batch_run.ParticipantOutOfMemory, match="while sub-004 was processed") as raised:
        _run(root, process, workers=workers)
    assert raised.value.participant == "sub-004"
    if workers == 1:
        assert process.calls == ["sub-001", "sub-002", "sub-003"]  # and sub-004, which ran out
    assert multiprocessing.active_children() == []
    assert canonical.qc_path(root, "sub-002").exists()
    assert not canonical.qc_path(root, "sub-003").exists() and not canonical.qc_path(root, "sub-004").exists()
    assert _stored(root) == {"sub-001", "sub-002"}
    assert canonical.read_build_record(root)["complete"] is False
    retry = _Process()
    _, result = _run(root, retry)
    assert retry.calls == ["sub-003", "sub-004"] and result.n_batches_already_done == 1
    assert result.complete and _stored(root) == set(PIDS)


def test_a_participant_over_a_memory_ceiling_the_run_was_given_is_that_participants_failure(tmp_path):
    """``processes.MemoryCeiling`` is a refusal of a size, not the computer running out: a crash, as before."""
    from riseup.preprocessing.io import processes

    def over(participant):
        raise processes.MemoryCeiling(f"{participant}: over the ceiling")

    root = _store(tmp_path)
    _, result = _run(root, over)
    assert not result.complete and [p for p, _ in result.failed] == PIDS


def test_a_retry_without_overwrite_redoes_only_the_crashed_batch(tmp_path):
    root = _store(tmp_path)
    _run(root, _Process(crash={"sub-003"}))
    retry = _Process()
    _, result = _run(root, retry)
    assert retry.calls == ["sub-003", "sub-004"]
    assert result.complete and result.n_batches_already_done == 1
    assert _stored(root) == set(PIDS)


def test_overwrite_removes_a_shard_a_previous_run_left(tmp_path):
    root = _store(tmp_path)
    plan = canonical.plan_shards(PIDS, persons_per_shard=2)
    # A previous run wrote batch 1 and was killed before batch 0.
    previous = {
        name: pd.concat([_all_tables(pid=p)[name] for p in ("sub-003", "sub-004")], ignore_index=True)
        for name in canonical.COMPUTED_TABLES
    }
    canonical.write_canonical_shard(previous, root, shard_idx=1, shard_index=plan, epoch_length_s=60)
    assert batch_run.pending_batches(root, plan, [60]) == {0}
    # This rebuild crashes in batch 1. Had last run's shard survived, a resume
    # would count the batch as done.
    _, result = _run(root, _Process(crash={"sub-003"}), overwrite=True)
    assert not result.complete
    assert batch_run.pending_batches(root, plan, [60]) == {1}


def test_a_crashed_overwrite_never_leaves_the_previous_build_reading_as_complete(tmp_path, capsys):
    """The Windows check's sequence: a finished store of one participant, then a rebuild of
    everyone under ``overwrite`` in which the others crash, so its only batch is not written.
    The previous build's coalesced tables must not survive it: they would read as complete, and
    as the current build, beside a QC folder the rebuild emptied. The store reads as absent until
    the rebuild finishes, and a re-run without ``overwrite`` finishes it."""
    root = _store(tmp_path)
    one = canonical.plan_shards(["sub-001"], persons_per_shard=len(PIDS))
    batch_run.run_batches(root, one, process=_Process(), epoch_length_s=60, aggregate_to=None, overwrite=False)
    assert canonical.complete_build_id(root) is not None

    everyone = canonical.plan_shards(PIDS, persons_per_shard=len(PIDS))  # one batch
    result = batch_run.run_batches(root, everyone, process=_Process(crash=set(PIDS) - {"sub-001"}),
                                   epoch_length_s=60, aggregate_to=None, overwrite=True)
    assert not result.complete and result.exit_code == 1 and result.n_batches_pending == 1
    assert "removed the previous build" in capsys.readouterr().out
    for table, length in canonical.table_resolutions([60], canonical.CANONICAL_TABLES):
        assert canonical.canonical_table_state(root, table, epoch_length_s=length) == canonical.STATE_ABSENT, table
    assert canonical.complete_build_id(root) is None
    assert not canonical.qc_path(root, "sub-001").exists()

    retry = _Process()
    result = batch_run.run_batches(root, everyone, process=retry, epoch_length_s=60, aggregate_to=None,
                                   overwrite=False)
    assert result.complete and retry.calls == PIDS and _stored(root) == set(PIDS)
    assert canonical.complete_build_id(root) is not None


class _Rebuilt(_Process):
    """The same participants, every epoch's ENMO changed: a build a reader can tell from the first."""

    def __call__(self, participant):
        subject = super().__call__(participant)
        subject["epochs"] = subject["epochs"].assign(enmo=subject["epochs"]["enmo"] + 1.0)
        return subject


def test_an_overwrite_killed_before_its_coalesce_never_reads_as_the_previous_build(tmp_path, monkeypatch):
    """A rebuild over a finished single-file store, killed after its shard directories
    are marked complete and before they are folded into single files: the tables read
    as complete with the new build's rows, never the previous build's."""
    root = _store(tmp_path)
    _run(root, _Process())
    previous = canonical.read_canonical_tables(root, tables=["epochs"], epoch_length_s=60, progress=False)["epochs"]

    def killed(*args, **kwargs):
        raise KeyboardInterrupt("killed between the marker and the coalesce")

    monkeypatch.setattr(canonical, "coalesce_canonical_table", killed)
    with pytest.raises(KeyboardInterrupt):
        _run(root, _Rebuilt(), overwrite=True)
    assert canonical.canonical_table_state(root, "epochs", epoch_length_s=60) == canonical.STATE_COMPLETE
    assert not canonical.canonical_path(root, "epochs", epoch_length_s=60).exists()
    read = canonical.read_canonical_tables(
        root, tables=["epochs"], epoch_length_s=60, require_complete=True, progress=False)["epochs"]
    key = ["participant_id", "timestamp"]
    pd.testing.assert_series_equal(
        read.sort_values(key)["enmo"].reset_index(drop=True),
        previous.sort_values(key)["enmo"].reset_index(drop=True) + 1.0)


def test_a_run_in_which_everyone_is_refused_is_not_finalized(tmp_path):
    root = _store(tmp_path)
    _, result = _run(root, _Process(refuse=set(PIDS)))
    assert not result.complete and result.exit_code == 1 and result.n_written == 0
    assert not canonical.canonical_path(root, "epochs", epoch_length_s=60).exists()


def test_a_rerun_after_everyone_was_refused_is_still_not_finalized(tmp_path, capsys):
    """Every batch's (empty) shard is written, so the store holds nobody: the re-run starts a new build, processes
    everyone again, and a store that still holds nobody is not finalized by the second asking. The summary says
    that the next run starts afresh."""
    root = _store(tmp_path)
    _run(root, _Process(refuse=set(PIDS)))
    assert "the next run starts a new build" in capsys.readouterr().err
    again = _Process(refuse=set(PIDS))
    _, result = _run(root, again)
    assert again.calls == PIDS and result.n_batches_already_done == 0
    assert not result.complete and result.exit_code == 1
    assert not canonical.canonical_path(root, "epochs", epoch_length_s=60).exists()
    assert not (canonical.read_build_record(root) or {}).get("complete")


def test_a_run_after_everyone_was_refused_starts_afresh_with_its_own_settings_and_participants(tmp_path, capsys):
    """Every participant refused: each batch was written, empty, and no QC record. A run with other settings, another
    batch size and other participants has nothing to be mixed with, so it is neither refused for its settings nor
    for its plan: the empty batches are removed, it starts a new build, and it finishes."""
    root = _store(tmp_path)
    assert not _run_plan(root, _Process(refuse=set(PIDS)), batch_size=2).complete
    assert canonical.canonical_shard_dir(root, "epochs", epoch_length_s=60).is_dir()
    started = canonical.read_build_record(root)
    capsys.readouterr()
    retry = _Process()
    result = _run_plan(root, retry, PIDS[:3], batch_size=1, source="demo")
    assert retry.calls == PIDS[:3] and result.n_batches_already_done == 0
    assert result.complete and _stored(root) == set(PIDS[:3])
    record = canonical.read_build_record(root)
    assert record["build_id"] != started["build_id"] and record["settings"]["source"] == "demo"
    assert "Starting a new build: the unfinished build in this dataset folder holds no participant" in (
        capsys.readouterr().out)


def test_a_build_whose_written_batch_was_refused_whole_and_whose_other_crashed_holds_nobody(tmp_path):
    """One batch refused whole (written, empty) and the other crashed (unwritten): no QC record, so the store holds
    nobody, and a retry with another setting starts afresh and processes both batches. One QC record is enough to
    hold someone (``test_an_unfinished_build_that_left_nothing_starts_afresh_with_other_settings``)."""
    root = _store(tmp_path)
    assert not _run_plan(root, _Process(refuse={"sub-001", "sub-002"}, crash={"sub-003"}), batch_size=2).complete
    assert batch_run.holds_nobody(root, [60])
    retry = _Process()
    assert _run_plan(root, retry, batch_size=2, source="demo").complete
    assert retry.calls == PIDS and _stored(root) == set(PIDS)


def test_a_resume_whose_batches_are_all_refused_completes_over_those_written_before(tmp_path):
    root = _store(tmp_path)
    _run(root, _Process(crash={"sub-003"}))
    _, result = _run(root, _Process(refuse={"sub-003", "sub-004"}))
    assert result.n_written == 0 and result.n_batches_already_done == 1
    assert result.complete and _stored(root) == {"sub-001", "sub-002"}


def test_a_run_killed_while_coalescing_resumes_without_reprocessing(tmp_path, monkeypatch):
    """Killed after its first table is folded into one file: every table is already
    complete, so the resume coalesces the rest and recomputes no batch."""
    root = _store(tmp_path)
    real = canonical.coalesce_canonical_table
    calls = []

    def killed_after_the_first(*args, **kwargs):
        calls.append(args[1])
        if len(calls) > 1:
            raise KeyboardInterrupt("killed after the first table was coalesced")
        return real(*args, **kwargs)

    monkeypatch.setattr(canonical, "coalesce_canonical_table", killed_after_the_first)
    with pytest.raises(KeyboardInterrupt):
        _run(root, _Process())
    monkeypatch.setattr(canonical, "coalesce_canonical_table", real)
    assert calls[0] == "epochs"
    assert canonical.canonical_path(root, "epochs", epoch_length_s=60).exists()
    assert not canonical.canonical_shard_dir(root, "epochs", epoch_length_s=60).is_dir()
    assert canonical.shards_present(root, [60])

    plan = canonical.plan_shards(PIDS, persons_per_shard=2)
    assert batch_run.pending_batches(root, plan, [60]) == set()
    retry = _Process()
    _, result = _run(root, retry)
    assert retry.calls == [] and result.n_batches_already_done == 2
    assert result.complete and _stored(root) == set(PIDS)
    assert (canonical.read_build_record(root) or {}).get("complete")


def test_a_crashed_batch_writes_no_feature_shard(tmp_path):
    root = _store(tmp_path)
    kwargs = _sweep_kwargs()
    plan, result = _run(root, _Process(crash={"sub-001"}), **kwargs)
    assert result.feature_store_complete is None
    assert features_io.pending_feature_shards(root, kwargs["feature_slug"], plan) == {0}

    _, result = _run(root, _Process(), **kwargs)
    assert result.complete and result.feature_store_complete is True
    assert features_io.is_feature_store_complete(root, kwargs["feature_slug"])


def test_a_sweep_needs_its_slug_and_config(tmp_path):
    with pytest.raises(ValueError, match="feature_slug"):
        _run(_store(tmp_path), _Process(), sweep=_empty_sweep)


def test_format_provenance_names_the_axis_the_grid_and_calibration():
    provenance = _provenance() | {
        "time_axis": "reconstructed",
        "resampling": {"n_samples_in": 1000, "n_samples_out": 998, "target_hz": 64.0},
        "n_sessions": 3, "n_sessions_calibrated": 2,
    }
    assert batch_run.format_provenance(provenance) == (
        "time axis reconstructed, resampled 1,000 -> 998 samples onto a 64 Hz grid, 2/3 calibrated"
    )


def test_format_provenance_names_each_grid_when_sessions_ran_at_different_rates():
    # A subject re-gridded at 100 Hz in one session and 12.5 Hz in the next has
    # no subject-level target (None by design); formatting it with `:g` raised.
    provenance = _provenance() | {
        "resampling": {"n_samples_in": 2000, "n_samples_out": 1990, "target_hz": None},
        "sessions": [
            {"resampling": {"target_hz": 100.0}},
            {"resampling": {"target_hz": 12.5}},
        ],
        "n_sessions": 2, "n_sessions_calibrated": 2,
    }
    assert batch_run.format_provenance(provenance) == (
        "time axis recorded, resampled 2,000 -> 1,990 samples onto per-session grids "
        "(100, 12.5 Hz), 2/2 calibrated"
    )


def test_a_resume_with_a_changed_configuration_is_refused(tmp_path):
    """A crash, a changed threshold and a resume must not blend two rules into one
    store: the sidecar is compared on the resume, exactly as it is through
    ``run_windowing.py``. Only an ``overwrite`` run passes ``overwrite`` to the
    feature writes, so a resume never replaces ``config.json``."""
    root = _store(tmp_path)
    first = _sweep_kwargs()
    _run(root, _Process(crash={"sub-003"}), **first)
    assert _stored_config(root, first["feature_slug"])["min_valid_days_per_window"] == 5

    changed = _sweep_kwargs(min_valid_days_per_window=7, cosinor_transform="raw")
    process, record = _Process(), canonical.read_build_record(root)
    with pytest.raises(BuildSettingsMismatch) as refused:
        _run(root, process, **changed)
    said = str(refused.value)
    assert "min_valid_days_per_window: started with 5, now 7" in said
    assert "cosinor_transform: started with log_mg_plus_1, now raw" in said
    # Refused before a participant is processed, and with nothing written: a cohort's hours were lost to it before.
    assert process.calls == [] and canonical.read_build_record(root) == record
    stored = _stored_config(root, first["feature_slug"])
    assert stored["min_valid_days_per_window"] == 5
    assert stored["cosinor_transform"] == "log_mg_plus_1"
    assert not features_io.is_feature_store_complete(root, first["feature_slug"])

    # The same change WITH overwrite is a rebuild, and the sidecar follows it.
    _, result = _run(root, _Process(), overwrite=True, **changed)
    assert result.complete and result.feature_store_complete is True
    assert _stored_config(root, first["feature_slug"])["min_valid_days_per_window"] == 7


def test_a_resume_refused_over_its_feature_settings_names_the_options(tmp_path):
    """Where the build's own settings agree (or none were recorded) and the feature set's do not: named as the
    command's options. Where the build's differ too, its refusal, which names them all, is the one given."""
    root = _store(tmp_path)

    def settings(**values):
        return BuildSettings(runner="axivity", settings=values, software={}, commit=None,
                             names={"max_gap_days": "--max-gap-days", "resample_hz": "--resample-hz"})

    _run(root, _Process(crash={"sub-003"}), build_settings=settings(resample_hz=50.0), **_sweep_kwargs())
    process = _Process()
    with pytest.raises(BuildSettingsMismatch, match="--max-gap-days: started with 0, now 2"):
        _run(root, process, build_settings=settings(resample_hz=50.0), **_sweep_kwargs(max_gap_days=2))
    with pytest.raises(BuildSettingsMismatch, match="--resample-hz: started with 50, now 100"):
        _run(root, process, build_settings=settings(resample_hz=100.0), **_sweep_kwargs(max_gap_days=2))
    assert process.calls == []


def test_overwrite_removes_the_previous_qc_records_and_keeps_the_rest(tmp_path):
    """A participant the rebuild refuses must not keep last run's QC record beside
    tables that no longer describe them; a runner's reconciliation JSON in the
    same directory is not a per-recording record and survives."""
    root = _store(tmp_path)
    _run(root, _Process())
    assert all(canonical.qc_path(root, pid).exists() for pid in PIDS)
    other = canonical.qc_dir(root) / "e4_session_reconciliation.json"
    other.write_text("{}", encoding="utf-8", newline="\n")

    _, result = _run(root, _Process(refuse={"sub-002"}), overwrite=True)
    assert result.complete
    assert not canonical.qc_path(root, "sub-002").exists()
    assert all(canonical.qc_path(root, pid).exists() for pid in PIDS if pid != "sub-002")
    assert other.exists()


# --- an optional table ---------------------------------------------------------------


class _WithSessions(_Process):
    def __call__(self, participant):
        subject = super().__call__(participant)
        sessions = subject["epochs"][["participant_id", "session_id"]].drop_duplicates().astype("string")
        subject["sessions"] = sessions.assign(
            participants_session_id=sessions["session_id"], participants_timestamp=pd.NaT
        ).astype({"participants_timestamp": "datetime64[ns]"}).reset_index(drop=True)
        return subject


def test_an_optional_table_is_written_finalized_and_coalesced_with_the_build(tmp_path):
    root = _store(tmp_path)
    plan, result = _run(root, _WithSessions(), optional_tables=("sessions",))
    assert result.complete and ("sessions", canonical.canonical_path(root, "sessions")) in result.written
    sessions = canonical.read_canonical_tables(root, tables=["sessions"], progress=False)["sessions"]
    assert set(sessions["participant_id"]) == set(PIDS)
    assert not canonical.canonical_shard_dir(root, "sessions").is_dir()
    # A run without it writes none, and a pending check counts it only when asked.
    (tmp_path / "other").mkdir()
    (tmp_path / "third").mkdir()
    other = _store(tmp_path / "other")
    _run(other, _Process())
    assert not canonical.canonical_path(other, "sessions").exists()
    with pytest.raises(ValueError, match="not among"):
        _run(_store(tmp_path / "third"), _Process(), optional_tables=("nightly",))


def test_a_batch_missing_its_optional_shard_is_pending(tmp_path):
    root = _store(tmp_path)
    plan, _ = _run(root, _WithSessions(crash={"sub-003"}), optional_tables=("sessions",))
    assert batch_run.pending_batches(root, plan, [60], ("sessions",)) == {1}
    canonical.canonical_shard_dir(root, "sessions").joinpath("shard_00000.parquet").unlink()
    assert batch_run.pending_batches(root, plan, [60]) == {1}
    assert batch_run.pending_batches(root, plan, [60], ("sessions",)) == {0, 1}


def test_a_rebuild_without_an_optional_table_removes_the_previous_builds(tmp_path):
    """A sessions table left by another build would describe sessions that are not these, so it is removed."""
    root = _store(tmp_path)
    _run(root, _WithSessions(), optional_tables=("sessions",))
    assert canonical.canonical_path(root, "sessions").exists()
    _, result = _run(root, _Process(), overwrite=True)
    assert result.complete and not canonical.canonical_path(root, "sessions").exists()


def test_a_subject_without_its_optional_frame_is_a_crash_and_its_batch_stays_pending(tmp_path):
    root = _store(tmp_path)

    class _Half(_WithSessions):
        def __call__(self, participant):
            subject = super().__call__(participant)
            if participant == "sub-004":
                del subject["sessions"]  # as when the pathway could not map a session
            return subject

    plan, result = _run(root, _Half(), optional_tables=("sessions",))
    assert not result.complete and [p for p, _ in result.failed] == ["sub-004"]
    assert batch_run.pending_batches(root, plan, [60], ("sessions",)) == {1}


class _Aggregating(_Process):
    """Each subject also carries a 3600 s epoch table, as with ``--aggregate-to 3600``."""

    def __call__(self, participant):
        subject = super().__call__(participant)
        subject["epochs_aggregated"] = _epochs(n=2, pid=participant, length=3600)
        return subject


@pytest.mark.parametrize("overwrite", [True, False])
def test_a_rebuild_at_fewer_resolutions_leaves_no_table_of_the_previous_build(tmp_path, capsys, overwrite):
    """``--aggregate-to off`` over a store built at 3600 s removes that table, rather than leaving it complete:
    under ``overwrite`` before the first batch, with every other table of the previous build
    (``canonical.discard_for_rebuild``); in a build begun without it, at the end
    (``canonical.discard_other_resolutions``)."""
    root = _store(tmp_path)
    plan = canonical.plan_shards(PIDS, persons_per_shard=2)
    batch_run.run_batches(root, plan, process=_Aggregating(), epoch_length_s=60, aggregate_to=3600,
                          overwrite=False)
    assert canonical.available_epoch_lengths(root) == [60, 3600]
    capsys.readouterr()

    _, result = _run(root, _Process(), overwrite=overwrite)
    assert result.complete and canonical.read_build_record(root)["complete"]
    for table in canonical.PER_RESOLUTION_TABLES:
        assert canonical.canonical_table_state(root, table, epoch_length_s=3600) == canonical.STATE_ABSENT, table
    assert canonical.available_epoch_lengths(root) == [60]
    out = capsys.readouterr().out
    if overwrite:
        assert "--overwrite: removed the previous build: 6 table file(s)" in out
    else:
        assert "removed epochs@3600s" in out


# --- several workers ---------------------------------------------------------------------
# The pool's workers are fresh processes: what they run must be picklable, so these use the
# module-level ``_Process`` (its ``calls`` stay in the worker) and module-level callables.


def _folder(parent, name):
    folder = parent / name
    folder.mkdir()
    return folder


#: What differs between two builds of the same data by design: when each was written, and which build it was.
_PER_BUILD_KEYS = frozenset({"written_utc", "canonical_build_id"})


def _store_bytes(root) -> dict[str, bytes]:
    """Every file a build left, by path under the root, but the build record and the run marker (the time and the
    settings, ``workers`` among them), and :data:`_PER_BUILD_KEYS` taken out of the other JSON files."""
    found = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name in {"_BUILD.json", "_RUNNING.json"}:
            continue
        content = path.read_bytes()
        if path.name == "_COMPLETE" or path.suffix == ".json":
            payload = json.loads(content)
            if isinstance(payload, dict):
                content = json.dumps({k: v for k, v in payload.items() if k not in _PER_BUILD_KEYS}).encode()
        found[path.relative_to(root).as_posix()] = content
    return found


def test_two_workers_write_the_same_bytes_as_one(tmp_path):
    """Only the computation moves to the workers; this process writes every file, in plan order."""
    one, two = _store(_folder(tmp_path, "one")), _store(_folder(tmp_path, "two"))
    _, by_one = _run(one, _Process(refuse=["sub-002"]), **_sweep_kwargs())
    _, by_two = _run(two, _Process(refuse=["sub-002"]), workers=2, **_sweep_kwargs())
    assert by_one.complete and by_two.complete
    assert _store_bytes(one) == _store_bytes(two)
    assert (by_one.n_written, by_one.refused) == (by_two.n_written, by_two.refused)


def test_two_workers_record_refusals_and_crashes_as_one_does(tmp_path, capsys):
    results = []
    for workers in (1, 2):
        root = _store(_folder(tmp_path, str(workers)))
        _, result = _run(root, _Process(refuse=["sub-001"], crash=["sub-004"]), workers=workers)
        results.append(dataclasses.replace(result, written=(), feature_dir=None))
        assert _stored_or_none(root) is None
    assert results[0] == results[1]
    assert results[1].failed == (("sub-004", "RuntimeError: sub-004 crashed"),)
    assert results[1].n_batches_pending == 1


def _stored_or_none(root):
    """The participants of a finished store, ``None`` while it is pending."""
    return _stored(root) if canonical.epochs_in_one_file(root, 60) else None


class _Slow(_Process):
    """A participant that takes a minute: what a stop must not wait for."""

    def __call__(self, participant):
        if participant != "sub-001":
            time.sleep(60)
        return super().__call__(participant)


class _Stop(Exception):
    """Stands in for the stop a signal raises in the main process."""


def _stop_after_the_first(subject, features):
    raise _Stop


def test_a_stop_ends_the_workers_at_once_and_the_store_resumes(tmp_path):
    root = _store(tmp_path)
    started = time.monotonic()
    with pytest.raises(_Stop):
        _run(root, _Slow(), workers=2, describe=_stop_after_the_first)
    assert time.monotonic() - started < 30, "the stop waited for the workers' participants"
    assert multiprocessing.active_children() == []
    _, result = _run(root, _Process())
    assert result.complete and _stored(root) == set(PIDS)


class _Dies(_Process):
    """A worker that ends without answering, as one the system stops for want of memory does."""

    def __call__(self, participant):
        if participant == "sub-003":
            os._exit(1)
        return super().__call__(participant)


def test_a_worker_that_dies_ends_the_run_and_keeps_what_was_written(tmp_path):
    root = _store(tmp_path)
    with pytest.raises(batch_run.WorkerDied, match="ran out of memory"):
        _run(root, _Dies(), workers=2)
    assert multiprocessing.active_children() == []
    _, result = _run(root, _Process())
    assert result.complete and _stored(root) == set(PIDS)


class _KillAnIdleWorker:
    """A ``describe`` that, at the first answer, ends a worker holding no participant, as the system may end any
    process for want of memory, and waits until the pool has seen it go."""

    def __init__(self):
        self.done = False

    def __call__(self, subject, features):
        if not self.done:
            self.done = True
            time.sleep(2)  # every participant handed out so far has answered: both workers are idle
            worker = multiprocessing.active_children()[0]
            worker.kill()
            worker.join()
            time.sleep(2)  # the pool notices; the next participant is handed to a broken pool
        return []


def test_a_worker_that_dies_idle_ends_the_run_as_one_that_dies_computing(tmp_path):
    """The pool breaks between two participants: handing it the next one raises, and that is the same end."""
    root = _store(tmp_path)
    pids = [f"sub-{i:03d}" for i in range(1, 11)]
    plan = canonical.plan_shards(pids, persons_per_shard=2)
    with pytest.raises(batch_run.WorkerDied, match="ran out of memory"):
        batch_run.run_batches(root, plan, process=_Process(), epoch_length_s=60, aggregate_to=None,
                              overwrite=False, workers=2, describe=_KillAnIdleWorker())
    assert multiprocessing.active_children() == []
    result = batch_run.run_batches(root, plan, process=_Process(), epoch_length_s=60, aggregate_to=None,
                                   overwrite=False)
    assert result.complete and _stored(root) == set(pids)


def test_workers_must_be_at_least_one(tmp_path):
    with pytest.raises(ValueError, match="at least 1"):
        _run(_store(tmp_path), _Process(), workers=0)


class _HeldPool:
    """A pool that starts no process: each participant's answer is a future the test finishes, so the order in which
    participants finish is the test's, not a race's."""

    def __init__(self, futures):
        self.futures = futures

    def __call__(self, *args, **kwargs):  # stands in for the ProcessPoolExecutor class
        return self

    def submit(self, task, participant):
        return self.futures[participant]

    def shutdown(self, wait=True, cancel_futures=False):
        pass


def test_a_participant_that_finishes_while_the_caller_holds_an_answer_does_not_end_the_run(monkeypatch):
    """While the caller writes a batch with one answer, the next participant finishes; it is handed on in its turn
    and the run goes on (it stopped with a ``KeyError`` when that participant was still counted as running)."""
    futures = {participant: concurrent.futures.Future() for participant in PIDS}

    def finish(*participants):
        for participant in participants:
            futures[participant].set_result(("refused", participant))

    # Each wait of the generator finishes the next group, in this order: what finishes while it waits.
    finished_while_waiting = [["sub-001"], ["sub-003", "sub-004"]]

    def wait(pending, timeout=None, return_when=None):
        assert finished_while_waiting, "the generator waited more often than the test planned"
        finish(*finished_while_waiting.pop(0))

    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", _HeldPool(futures))
    monkeypatch.setattr(concurrent.futures, "wait", wait)
    answers = batch_run._pool_outcomes(PIDS, process=_Process(), sweep=None, optional_tables=(), workers=2)
    with contextlib.closing(answers):
        got = [next(answers)]  # sub-001, the head, finished during the first wait
        finish("sub-002")  # while the caller holds sub-001's answer
        got.append(next(answers))
        got += list(answers)  # sub-003 and sub-004 finish during the next wait
    assert got == [("refused", participant) for participant in PIDS]
    assert finished_while_waiting == []


class _Timed(_Process):
    """Each participant takes a second (or ``seconds``) and leaves a file saying when it ran: what the memory rule is
    checked on."""

    def __init__(self, folder, seconds=None, **kwargs):
        super().__init__(**kwargs)
        self.folder, self.seconds = str(folder), dict(seconds or {})

    def __call__(self, participant):
        started = time.time()
        time.sleep(self.seconds.get(participant, 1.0))
        subject = super().__call__(participant)
        (pathlib.Path(self.folder) / f"{participant}.json").write_text(json.dumps([started, time.time()]),
                                                                       encoding="utf-8", newline="\n")
        return subject


def _ran(folder):
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in pathlib.Path(folder).glob("*.json")}


def test_participants_run_together_only_while_their_memory_fits_and_in_their_order(tmp_path, capsys):
    """Two large ones never together; a large and a small one together; the same bytes as one at a time."""
    memory = {"sub-001": 3.0, "sub-002": 3.0, "sub-003": 1.0, "sub-004": 1.0}
    one, two = _store(_folder(tmp_path, "one")), _store(_folder(tmp_path, "two"))
    times = _folder(tmp_path, "times")
    _run(one, _Process())
    # sub-002 is long enough for the second worker to start beside it (Windows starts a worker when first needed).
    _, result = _run(two, _Timed(times, seconds={"sub-002": 8.0}), workers=2, memory_bytes=memory,
                     memory_budget_bytes=4.0)
    assert result.complete and _store_bytes(one) == _store_bytes(two)
    ran = _ran(times)
    overlapping = [(a, b) for a in ran for b in ran
                   if a < b and ran[a][0] < ran[b][1] and ran[b][0] < ran[a][1]]
    assert all(memory[a] + memory[b] <= 4.0 for a, b in overlapping), overlapping
    assert ("sub-002", "sub-003") in overlapping  # two at once where they fit
    assert sorted(ran, key=lambda p: ran[p][0]) == sorted(ran)  # started in plan order
    assert "sub-002: waits for room" in capsys.readouterr().out


def test_a_participant_larger_than_the_memory_still_runs_alone(tmp_path):
    root = _store(tmp_path)
    times = _folder(tmp_path, "times")
    memory = {"sub-001": 10.0, "sub-002": 1.0, "sub-003": 1.0, "sub-004": 1.0}
    _, result = _run(root, _Timed(times), workers=2, memory_bytes=memory, memory_budget_bytes=4.0)
    assert result.complete and _stored(root) == set(PIDS)
    ran = _ran(times)
    assert ran["sub-001"][1] <= ran["sub-002"][0]  # nobody beside it


# --- a resume brings the plan its build started with -----------------------------------------------------------


def _settings(batch_size: int, workers: int = 1, **settings) -> BuildSettings:
    """What a runner records: the batch size and the workers among the settings, both outside the fingerprint."""
    return BuildSettings(runner="e4", settings={"epoch_length_s": 60, "batch_size": batch_size, "workers": workers,
                                                **settings},
                         unhashed=("batch_size", "workers"), software={"riseup": "0"}, commit=None)


def _run_plan(root, process, participants=PIDS, *, batch_size, settings=True, **kwargs):
    plan = canonical.plan_shards(participants, persons_per_shard=batch_size)
    return batch_run.run_batches(root, plan, process=process, epoch_length_s=60, aggregate_to=None, overwrite=False,
                                 build_settings=_settings(batch_size, **kwargs) if settings else None)


WAY_OUT = "Resume with the --batch-size and the participants it was started with, or rebuild with --overwrite."


@pytest.mark.parametrize("settings, says", [
    (True, "--batch-size: started with 1, now 5"),
    (False, "--batch-size: started with 1, now 4 or more"),
])
def test_a_resume_with_another_batch_size_is_refused_before_any_participant_is_processed(tmp_path, settings, says):
    """One participant per batch and the third fails: three batches written, one pending. Resumed at five per batch,
    the plan's one batch reads as written already, and the store would finish without the participant who failed.
    Refused instead, before anyone is processed and before anything is written; without a recorded batch size, a
    plan of one batch says only that its batch size was at least its size."""
    root = _store(tmp_path)
    assert not _run_plan(root, _Process(crash={"sub-003"}), batch_size=1, settings=settings).complete
    record = canonical.read_build_record(root)
    resumed = _Process()
    with pytest.raises(BuildSettingsMismatch) as refused:
        _run_plan(root, resumed, batch_size=5, settings=settings)
    assert resumed.calls == []
    assert says in str(refused.value) and WAY_OUT in str(refused.value)
    assert canonical.read_build_record(root) == record
    assert not canonical.epochs_in_one_file(root, 60)
    # The same plan resumes, and redoes only the batch that failed.
    retried = _Process()
    assert _run_plan(root, retried, batch_size=1, settings=settings).complete
    assert retried.calls == ["sub-003"] and _stored(root) == set(PIDS)


def test_a_resume_with_other_participants_is_refused_naming_a_few_of_them(tmp_path):
    root = _store(tmp_path)
    assert not _run_plan(root, _Process(crash={"sub-003"}), batch_size=2).complete
    others = ["sub-001", "sub-002", "sub-005", "sub-006", "sub-007", "sub-008", "sub-009"]
    with pytest.raises(BuildSettingsMismatch) as refused:
        _run_plan(root, _Process(), others, batch_size=2)
    said = str(refused.value)
    assert "participants: 5 added (sub-005, sub-006, sub-007, and 2 more); 2 removed (sub-003, sub-004)" in said
    assert "- batch size:" not in said


def test_a_store_whose_build_recorded_nothing_is_compared_with_its_shard_indexes(tmp_path):
    """A store begun before build records, or before this check: its shard indexes hold the plan all the same."""
    root = _store(tmp_path)
    assert not _run_plan(root, _Process(crash={"sub-003"}), batch_size=1).complete
    canonical.build_record_path(root).unlink()
    with pytest.raises(BuildSettingsMismatch, match="--batch-size: started with 1, now 2"):
        _run_plan(root, _Process(), batch_size=2)
    assert canonical.read_build_record(root) is None


def test_a_resume_may_use_other_workers(tmp_path):
    root = _store(tmp_path)
    assert not _run_plan(root, _Process(crash={"sub-003"}), batch_size=2).complete
    assert _run_plan(root, _Process(), batch_size=2, workers=4).complete
    assert _stored(root) == set(PIDS)


def test_plans_cut_the_same_way_agree_whatever_batch_size_cut_them():
    """Four participants at five or at ten per batch make one batch of four: nothing to refuse. Without the batch
    size, a plan of one batch is known only to be cut at its size or more."""
    four = canonical.plan_shards(PIDS, persons_per_shard=5)
    assert batch_run.plan_differences(four, canonical.plan_shards(PIDS, persons_per_shard=10), batch_size=10) == []
    assert batch_run.plan_differences(four, canonical.plan_shards(PIDS, persons_per_shard=2)) == [
        "--batch-size: started with 4 or more, now 2"]
    assert batch_run.plan_differences(four, canonical.plan_shards(PIDS[:3], persons_per_shard=5)) == [
        "participants: 1 removed (sub-004)"]


@pytest.mark.parametrize("wrote", [False, True])
def test_an_unfinished_build_that_left_nothing_starts_afresh_with_other_settings(tmp_path, wrote):
    """Every participant of the only batch failed, so the build left no shard, table or QC record: the retry
    with a source starts a new build with its own settings. One that wrote a batch is still refused."""
    root = _store(tmp_path)
    first = _Process(crash=set(PIDS) if not wrote else {"sub-003"})
    assert not _run_plan(root, first, batch_size=2 if wrote else 5).complete
    started = canonical.read_build_record(root)
    retry = functools.partial(_run_plan, root, _Process(), batch_size=2 if wrote else 5)
    if wrote:
        with pytest.raises(BuildSettingsMismatch, match="started with different settings"):
            retry(source="demo")
        return
    assert retry(source="demo").complete and _stored(root) == set(PIDS)
    record = canonical.read_build_record(root)
    assert record["build_id"] != started["build_id"] and record["settings"]["source"] == "demo"
    assert record["complete"] is True


@pytest.mark.parametrize("left", ["a coalesced daily table", "a quality record"])
def test_an_unfinished_build_that_left_one_file_is_resumed_strictly_not_started_afresh(tmp_path, left):
    """The strict fresh start: an unfinished build whose folder holds only one participant's file, a table already
    folded into one file or a quality record, holds someone, so a retry with other settings is refused and nothing
    is removed; only a folder that holds nobody starts afresh (``holds_nobody``)."""
    root = _store(tmp_path)
    canonical.start_build(root, command="x", overwrite=False, settings=_settings(2))
    if left == "a quality record":
        path = canonical.qc_path(root, "sub-001")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8", newline="\n")
    else:
        canonical.write_canonical_tables({"daily": _all_tables(pid="sub-001")["daily"]}, root)
        path = canonical.canonical_path(root, "daily")
    assert path.is_file() and not batch_run.holds_nobody(root, [60])
    retry = _Process()
    with pytest.raises(BuildSettingsMismatch, match="started with different settings"):
        _run_plan(root, retry, batch_size=2, source="demo")
    assert retry.calls == [] and path.is_file()


def test_a_folder_holds_a_build_with_a_record_or_an_epochs_table(tmp_path):
    """--reconcile-only writes its file only into a folder that holds no build, whose file it would replace."""
    assert not batch_run.holds_a_build(tmp_path)
    epochs = pathlib.Path(canonical.table_dir(tmp_path, "epochs"))
    epochs.mkdir(parents=True)
    assert not batch_run.holds_a_build(tmp_path)  # an empty folder holds nothing
    (epochs / "epochs_60s.parquet").write_bytes(b"")  # a store built before build records existed
    assert batch_run.holds_a_build(tmp_path)
    (epochs / "epochs_60s.parquet").unlink()
    canonical.start_build(tmp_path, command="x", overwrite=False)
    assert batch_run.holds_a_build(tmp_path)
    words = batch_run.kept_reconciliation(tmp_path, tmp_path / "r.json")
    assert "was left as it is" in words and "made at" not in words  # a record without settings names none
