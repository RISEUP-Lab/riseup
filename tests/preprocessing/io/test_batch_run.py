"""``io/batch_run.run_batches``: the store-building loop the raw-sensor runners share.

Driven with a fake ``process`` returning small conformant frames, so each rule is
pinned with no signal: a refusal is recorded and the store completes; a crash
leaves its whole batch unwritten and the store pending; a retry without
``overwrite`` redoes exactly that batch; ``overwrite`` removes a shard a previous
run left before it writes.
"""

import dataclasses
import json
import multiprocessing
import os
import pathlib
import time

import pandas as pd
import pytest

from riseup.preprocessing.io import batch_run, canonical
from riseup.preprocessing.io import features as features_io
from riseup.preprocessing.provenance import ParticipantRefused

from .test_canonical import _all_tables, _epochs, _store

#: Two batches at two per shard: sub-001/sub-002 in shard 0, sub-003/sub-004 in 1.
PIDS = ["sub-001", "sub-002", "sub-003", "sub-004"]


def _provenance() -> dict:
    return {
        "dataset": "axivity", "qc": {}, "time_axis": "recorded", "fs": 100.0,
        "wear_method": "accel_threshold", "timezone": "Europe/London",
        "single_timezone_assumed": True, "resampling": None, "n_sessions": 1,
        "n_sessions_calibrated": 1, "n_sessions_without_night": 0, "sessions": [],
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
    assert "PENDING" in capsys.readouterr().err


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


def test_a_resumed_run_in_which_everyone_was_refused_is_still_not_finalized(tmp_path):
    """Every batch's (empty) shard is written, so the re-run processes nobody; the
    store still holds nobody and must not be finalized by the second asking."""
    root = _store(tmp_path)
    _run(root, _Process(refuse=set(PIDS)))
    again = _Process(refuse=set(PIDS))
    _, result = _run(root, again)
    assert again.calls == [] and result.n_batches_already_done == 2
    assert not result.complete and result.exit_code == 1
    assert not canonical.canonical_path(root, "epochs", epoch_length_s=60).exists()
    assert not (canonical.read_build_record(root) or {}).get("complete")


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
    assert batch_run.store_is_partial(root, [60])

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
        "time_axis=reconstructed, resampled 1,000 -> 998 samples onto a 64 Hz grid, 2/3 calibrated"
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
        "time_axis=recorded, resampled 2,000 -> 1,990 samples onto per-session grids "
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
    with pytest.raises(ValueError, match="config"):
        _run(root, _Process(), **changed)
    stored = _stored_config(root, first["feature_slug"])
    assert stored["min_valid_days_per_window"] == 5
    assert stored["cosinor_transform"] == "log_mg_plus_1"
    assert not features_io.is_feature_store_complete(root, first["feature_slug"])

    # The same change WITH overwrite is a rebuild, and the sidecar follows it.
    _, result = _run(root, _Process(), overwrite=True, **changed)
    assert result.complete and result.feature_store_complete is True
    assert _stored_config(root, first["feature_slug"])["min_valid_days_per_window"] == 7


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
    return _stored(root) if batch_run.store_is_complete(root, 60) else None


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
    with pytest.raises(batch_run.WorkerDied, match="fewer workers"):
        _run(root, _Dies(), workers=2)
    assert multiprocessing.active_children() == []
    _, result = _run(root, _Process())
    assert result.complete and _stored(root) == set(PIDS)


def test_workers_must_be_at_least_one(tmp_path):
    with pytest.raises(ValueError, match="at least 1"):
        _run(_store(tmp_path), _Process(), workers=0)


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
