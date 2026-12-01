"""End-to-end tests for ``riseup.run.e4``, against a fixture root.

The runner is the ``riseup.run.e4`` module's own namespace (it used to be a
``runpy.run_path`` copy of the script). What
makes the script testable at all is the ``run(args)`` / ``get_args(argv)``
split; ``riseup.run.axivity`` has the same split but no equivalent test.

Everything here runs on a small real-format E4 root in ``tmp_path``, so none of
it needs a real E4 root.

A test taking ``any_root`` runs once per layout the pathway reads (the vendor
export and the generic ``sub-XX/ses-YY/wearable/``): those are the tests whose
outcome depends on where the files sit and how a recording is named -- which
recordings reach the store, under which ids, and what the reconciliation
names. Its vendor run is the test as it was. The rest pin the batch loop and
the pipelines, which read what ``fetch`` hands them whatever the layout, and
run on the vendor root alone. A release-shaped root is run end to end at the
bottom.
"""

import json
import importlib
import runpy
from pathlib import Path

import pandas as pd
import pytest

from riseup.preprocessing import schema
from riseup.preprocessing.io import canonical

from . import _fixtures as fx

SCRIPTS = Path(__file__).resolve().parents[4] / "scripts"
run_e4 = vars(importlib.import_module("riseup.run.e4"))

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


def _run(argv):
    return run_e4["run"](run_e4["get_args"](argv))


@pytest.fixture
def root(tmp_path) -> Path:
    """Two participants, one of them with two sessions a week apart.

    Long enough (26 h) that HDCZA has a day window to work with, and
    multi-session so the per-deployment grouping is actually exercised.
    """
    return fx.write_root(
        tmp_path / "E4",
        hours=26.0,
        sessions=[
            {"session_id": "1000001", "participant_id": "ZZZ_001",
             "t0_unix": fx.DEFAULT_T0_UNIX},
            {"session_id": "1000002", "participant_id": "ZZZ_001",
             "t0_unix": fx.DEFAULT_T0_UNIX + 7 * 86400},
            {"session_id": "1000003", "participant_id": "ZZZ_002",
             "t0_unix": fx.DEFAULT_T0_UNIX},
        ],
    )


@pytest.fixture(params=fx.LAYOUTS)
def layout(request) -> str:
    return request.param


@pytest.fixture
def any_root(tmp_path, layout) -> Path:
    """The ``root`` fixture's recordings, in either layout (``fx.ids`` names them)."""
    return fx.write_root(
        tmp_path / "E4",
        hours=26.0,
        sessions=[
            {"session_id": "1000001", "participant_id": "ZZZ_001",
             "t0_unix": fx.DEFAULT_T0_UNIX},
            {"session_id": "1000002", "participant_id": "ZZZ_001",
             "t0_unix": fx.DEFAULT_T0_UNIX + 7 * 86400},
            {"session_id": "1000003", "participant_id": "ZZZ_002",
             "t0_unix": fx.DEFAULT_T0_UNIX},
        ],
        layout=layout,
    )


def _args(root, *extra):
    return ["--data-root", str(root), *extra]


# --- the happy path ----------------------------------------------------------


def test_a_full_run_writes_a_conformant_store(any_root, layout):
    root = any_root
    assert _run(_args(root, "--overwrite")) == 0

    tables = canonical.read_canonical_tables(root, validate=True, epoch_length_s=60)
    assert set(tables) == {"epochs", "coverage", "intervals", "daily"}
    epochs = tables["epochs"]
    zzz_001 = fx.pid(layout, "ZZZ_001")
    assert set(epochs["participant_id"]) == {zzz_001, fx.pid(layout, "ZZZ_002")}
    assert set(epochs["source"]) == {"study_e4_E4"}
    assert epochs["epoch_length_s"].unique().tolist() == [60]
    # Both of ZZZ_001's deployments are present and distinguishable, and the
    # session marker is deliberately OUTSIDE the uniqueness key -- so two
    # overlapping deployments would still collide at the gate.
    assert set(epochs.loc[epochs["participant_id"] == zzz_001, "session_id"]) == {
        fx.sid(layout, "1000001"), fx.sid(layout, "1000002")
    }
    schema.assert_canonical_epochs(epochs)


def test_both_epoch_resolutions_are_written_to_separate_files(root):
    # Two resolutions cannot physically land in one file, which is what makes
    # "never mix resolutions" structural rather than a runtime assertion.
    _run(_args(root, "--overwrite"))
    assert canonical.available_epoch_lengths(root) == [60, 3600]
    hourly = canonical.read_canonical_tables(root, tables=["epochs"], epoch_length_s=3600)
    assert hourly["epochs"]["epoch_length_s"].unique().tolist() == [3600]
    # MAD is dropped rather than averaged when aggregating -- averaging 60 s
    # MADs would report within-60s variability under a 3600 s label.
    assert hourly["epochs"]["mad"].isna().all()


def test_the_accelerometer_path_never_writes_an_undetermined_wear_flag(root):
    # wear_flag is nullable for the vendor path. Raw signal always determines
    # wear, so E4 must emit exactly two states, under the nullable dtype.
    _run(_args(root, "--overwrite"))
    epochs = canonical.read_canonical_tables(root, tables=["epochs"], epoch_length_s=60)["epochs"]
    assert str(epochs["wear_flag"].dtype) == "boolean"
    assert epochs["wear_flag"].notna().all()


def test_a_qc_summary_is_written_per_participant(any_root, layout):
    root = any_root
    _run(_args(root, "--overwrite"))
    for participant_id in (fx.pid(layout, "ZZZ_001"), fx.pid(layout, "ZZZ_002")):
        payload = json.loads(canonical.qc_path(root, participant_id).read_text(encoding="utf-8"))
        assert payload["participant_id"] == participant_id
        assert payload["dataset"] == "e4"
        assert payload["time_axis"] == "reconstructed"
        # Per-deployment, because these do not roll up: which of a
        # participant's sessions failed to autocalibrate is not recoverable
        # from a subject-level flag.
        assert len(payload["sessions"]) == payload["n_sessions"]
    two = json.loads(canonical.qc_path(root, fx.pid(layout, "ZZZ_001")).read_text(encoding="utf-8"))
    assert two["n_sessions"] == 2


def test_the_temperature_alignment_is_recorded_in_the_qc_summary(root):
    # The upsample must be visible in the shipped artefact, not only in memory.
    _run(_args(root, "--overwrite"))
    payload = json.loads(canonical.qc_path(root, "ZZZ_002").read_text(encoding="utf-8"))
    resampling = payload["adapter_sessions"][0]["TemperatureResampling"]
    assert resampling["method"] == "nearest_hold"
    assert resampling["n_clamped_tail"] > 0  # the streams do not end together
    assert payload["raw_signal_qc"]["has_temperature"] is True


# --- the reconciliation diagnostic -------------------------------------------


def test_the_reconciliation_is_written_beside_the_store(any_root, layout):
    root = any_root
    # No participants row.
    fx.write_recording(root, "ZZZ_009", "1000099", layout=layout, hours=1.0)
    _run(_args(root, "--overwrite"))
    report = json.loads(run_e4["reconciliation_path"](root).read_text(encoding="utf-8"))
    assert report["sourcedata_only"] == [fx.label(layout, "ZZZ_009", "1000099")]
    assert report["n_participants_usable"] == 2
    assert report["layout"] == layout


def test_reconcile_only_writes_the_diagnostic_and_no_store(any_root):
    root = any_root
    assert _run(_args(root, "--reconcile-only")) == 0
    assert run_e4["reconciliation_path"](root).exists()
    assert not canonical.canonical_path(root, "epochs", epoch_length_s=60).exists()


# --- the guards --------------------------------------------------------------

def test_the_store_is_not_rebuilt_without_overwrite(root):
    assert _run(_args(root, "--overwrite")) == 0
    assert _run(_args(root)) == 3


def test_the_overwrite_guard_fires_before_any_work(root, monkeypatch):
    # A re-run that would be refused must not first spend twenty minutes
    # recomputing what it cannot write.
    _run(_args(root, "--overwrite"))

    def _boom(*args, **kwargs):
        raise AssertionError("process_subject ran despite the guard")

    # run_path returns a COPY of the module namespace, so patching that dict
    # would not reach `run` -- it resolves globals through its own __globals__.
    # A test that patched the copy would pass vacuously.
    monkeypatch.setitem(run_e4["run"].__globals__, "process_subject", _boom)
    assert _run(_args(root)) == 3


def test_dry_run_reports_and_writes_nothing(any_root, capsys):
    root = any_root
    assert _run(_args(root, "--dry-run")) == 0
    assert "Nothing was read or written" in capsys.readouterr().out
    assert not canonical.canonical_path(root, "epochs", epoch_length_s=60).exists()


def test_limit_takes_the_first_n_participants(any_root, layout):
    root = any_root
    _run(_args(root, "--overwrite", "--limit", "1"))
    epochs = canonical.read_canonical_tables(root, tables=["epochs"], epoch_length_s=60)["epochs"]
    assert set(epochs["participant_id"]) == {fx.pid(layout, "ZZZ_001")}


def test_a_subset_run_warns_that_it_replaces_the_dataset_level_store(any_root, layout):
    root = any_root
    with pytest.warns(UserWarning, match="REPLACED"):
        _run(_args(root, "--overwrite", "--participants", fx.pid(layout, "ZZZ_002")))


# --- the session gates reach the processing, not just the listing ------------


def test_a_session_left_out_of_the_participants_file_stays_out_of_the_store(any_root, layout):
    # How a study excludes a session: it does not list it. The folder is
    # still on disk, and must not reach the store.
    root = any_root
    frame = fx.participants_frame(root)
    fx.write_participants(root, frame[frame["session_id"] != fx.sid(layout, "1000002")])

    _run(_args(root, "--overwrite"))
    epochs = canonical.read_canonical_tables(root, tables=["epochs"], epoch_length_s=60)["epochs"]
    assert set(epochs["session_id"]) == {fx.sid(layout, "1000001"), fx.sid(layout, "1000003")}


def test_the_duration_gate_matches_skdhs_own_min_day_hours(root):
    # Not an arbitrary round number, and the coupling is what the test pins:
    # below skdh's `Sleep(min_day_hours)` a session yields NO nightly row, and
    # `staging.stage_sleep` then finds every one of its epochs uncovered and
    # raises -- losing the whole participant, including their good deployments.
    # A session in the 1-6 h band would lose its participant.
    import inspect

    import skdh.sleep

    skdh_default = inspect.signature(skdh.sleep.Sleep.__init__).parameters[
        "min_day_hours"
    ].default
    assert run_e4["DEFAULT_MIN_SESSION_HOURS"] == float(skdh_default)


def test_a_session_too_short_for_a_sleep_window_is_excluded_not_fatal(tmp_path, layout):
    # The regression this guards: one short session in a participant's batch
    # used to take the participant's *other* sessions down with it.
    short = fx.write_root(
        tmp_path / "E4short",
        sessions=[
            {"session_id": "2000001", "participant_id": "ZZZ_009",
             "t0_unix": fx.DEFAULT_T0_UNIX, "hours": 26.0},
            # 2.5 h: shorter than one day window's worth, so skdh's Sleep skips
            # the window entirely and produces no nightly row for it.
            {"session_id": "2000002", "participant_id": "ZZZ_009",
             "t0_unix": fx.DEFAULT_T0_UNIX + 7 * 86400, "hours": 2.5},
        ],
        layout=layout,
    )
    assert _run(_args(short, "--overwrite")) == 0
    epochs = canonical.read_canonical_tables(
        short, tables=["epochs"], epoch_length_s=60
    )["epochs"]
    # The good session survives; the short one is simply absent.
    assert set(epochs["session_id"]) == {fx.sid(layout, "2000001")}
    assert set(epochs["participant_id"]) == {fx.pid(layout, "ZZZ_009")}


# --- failure handling --------------------------------------------------------


def test_a_crashed_participant_holds_the_store_pending_until_a_retry(root, monkeypatch, capsys):
    # A crash is not an answer: its batch is not written, nothing is finalized,
    # and a re-run without --overwrite retries exactly that batch.
    real = run_e4["run"].__globals__["process_subject"]

    def _sometimes(data_root, subject_id, **kwargs):
        if subject_id == "ZZZ_001":
            raise RuntimeError("simulated bad recording")
        return real(data_root, subject_id, **kwargs)

    acc = ("--sensors", "accelerometer")
    monkeypatch.setitem(run_e4["run"].__globals__, "process_subject", _sometimes)
    # Non-zero, so a failure is never silent...
    assert _run(_args(root, *acc, "--overwrite", "--batch-size", "1")) == 1
    assert "simulated bad recording" in capsys.readouterr().err
    # ...ZZZ_002's batch landed, ZZZ_001's did not, and nothing was coalesced.
    assert canonical.qc_path(root, "ZZZ_002").exists()
    assert not canonical.qc_path(root, "ZZZ_001").exists()
    assert not canonical.canonical_path(root, "epochs", epoch_length_s=60).exists()

    monkeypatch.setitem(run_e4["run"].__globals__, "process_subject", real)
    assert _run(_args(root, *acc, "--batch-size", "1")) == 0
    out = capsys.readouterr().out
    assert "Resuming: 1 of 2 batch(es)" in out and "ZZZ_002:" not in out
    epochs = canonical.read_canonical_tables(root, tables=["epochs"], epoch_length_s=60)["epochs"]
    assert set(epochs["participant_id"]) == {"ZZZ_001", "ZZZ_002"}


def test_a_refused_participant_is_recorded_and_the_store_still_completes(root, monkeypatch, capsys):
    # A refusal is the same answer on every run, so it must not hold the store.
    from riseup.preprocessing.provenance import ParticipantRefused

    real = run_e4["run"].__globals__["process_subject"]

    def _refuse_one(data_root, subject_id, **kwargs):
        if subject_id == "ZZZ_001":
            raise ParticipantRefused("simulated: the local time axis goes backwards")
        return real(data_root, subject_id, **kwargs)

    monkeypatch.setitem(run_e4["run"].__globals__, "process_subject", _refuse_one)
    assert _run(_args(root, "--sensors", "accelerometer", "--overwrite")) == 0
    assert "ZZZ_001: REFUSED" in capsys.readouterr().out
    epochs = canonical.read_canonical_tables(root, tables=["epochs"], epoch_length_s=60)["epochs"]
    assert set(epochs["participant_id"]) == {"ZZZ_002"}
    report = json.loads(run_e4["reconciliation_path"](root).read_text(encoding="utf-8"))
    assert [r["participant_id"] for r in report["participants_refused"]] == ["ZZZ_001"]


# --- resume ------------------------------------------------------------------
#
# A cohort run takes hours. Were every frame held in memory and the store
# written once at the very end, a late kill would lose all of it, so the run
# writes a batch at a time as shards and folds them back into the single-file
# layout on success.


#: Every (table, epoch_length_s) pair a default run writes. The 3600 s
#: aggregate is easy to forget and its absence makes `pending_batches` report
#: every batch as outstanding, so it is enumerated once here.
_TABLES = [("epochs", 60), ("epochs", 3600), ("intervals", None), ("daily", None)]


def _reshard(root, plan, keep, shard_idx=0):
    """Rewind a finished store to what a kill mid-run would have left.

    The batch holding ``keep`` is written as a shard for every table, and the
    coalesced single files are removed -- so the store looks partial, with
    batch ``shard_idx`` done and the rest outstanding.
    """
    for table, length in _TABLES:
        frame = canonical.read_canonical_tables(
            root, tables=[table], epoch_length_s=length
        )[table]
        canonical.write_canonical_shard(
            {table: frame[frame["participant_id"] == keep].reset_index(drop=True)},
            root,
            shard_idx=shard_idx,
            shard_index=plan,
            epoch_length_s=length,
        )
        canonical.canonical_path(root, table, epoch_length_s=length).unlink()


def test_the_finished_store_is_single_file_not_sharded(root):
    """Sharding buys the resume; it is not a layout this cohort keeps. A store
    left sharded would also read as 'interrupted' to the next run."""
    assert _run(_args(root, "--sensors", "accelerometer", "--overwrite",
                      "--batch-size", "1")) == 0
    for table, length in _TABLES:
        assert canonical.canonical_path(root, table, epoch_length_s=length).exists()
        assert not canonical.canonical_shard_dir(root, table, epoch_length_s=length).is_dir()


def test_batch_size_changes_the_batching_not_the_content(root):
    """If the batch size showed up in the output, resuming would silently
    depend on having been killed at the same size."""
    import pandas as pd

    acc = ("--sensors", "accelerometer")
    _run(_args(root, *acc, "--overwrite", "--batch-size", "1"))
    one = canonical.read_canonical_tables(root, epoch_length_s=60)
    _run(_args(root, *acc, "--overwrite", "--batch-size", "5"))
    five = canonical.read_canonical_tables(root, epoch_length_s=60)

    assert set(one) == set(five)
    for name in one:
        pd.testing.assert_frame_equal(one[name], five[name])


def test_an_interrupted_run_resumes_at_the_missing_batch(root, capsys, monkeypatch):
    """The whole point. A killed run leaves finished shards on disk, and the
    re-run redoes only what is outstanding."""
    acc = ("--sensors", "accelerometer")
    assert _run(_args(root, *acc, "--overwrite", "--batch-size", "1")) == 0

    # Rewind to the state a kill would have left: batch 0 written, batch 1 not,
    # and no coalesced file yet.
    plan = canonical.plan_shards(["ZZZ_001", "ZZZ_002"], persons_per_shard=1)
    _reshard(root, plan, keep="ZZZ_001")

    capsys.readouterr()
    # No --overwrite: the partial store must be resumed, not refused.
    assert _run(_args(root, *acc, "--batch-size", "1")) == 0
    out = capsys.readouterr().out
    assert "Resuming: 1 of 2 batch(es)" in out
    assert "ZZZ_002" in out
    # ...and ZZZ_001 was NOT reprocessed, which is what "resume" has to mean.
    assert "ZZZ_001:" not in out

    epochs = canonical.read_canonical_tables(root, tables=["epochs"], epoch_length_s=60)["epochs"]
    assert set(epochs["participant_id"]) == {"ZZZ_001", "ZZZ_002"}


def test_a_partial_store_is_resumed_rather_than_refused_as_complete(root):
    """`--overwrite` deliberately leaves the previous single-file store readable
    until the new one is coalesced, so a half-rebuilt store has BOTH
    representations. Shards have to win, or the resume becomes a refusal."""
    acc = ("--sensors", "accelerometer")
    assert _run(_args(root, *acc, "--overwrite", "--batch-size", "1")) == 0
    plan = canonical.plan_shards(["ZZZ_001", "ZZZ_002"], persons_per_shard=1)
    daily = canonical.read_canonical_tables(root, tables=["daily"])["daily"]
    canonical.write_canonical_shard(
        {"daily": daily[daily["participant_id"] == "ZZZ_001"].reset_index(drop=True)},
        root,
        shard_idx=0,
        shard_index=plan,
    )
    # Every coalesced file is still in place, so a guard that asked
    # "is it complete?" first would return 3 and the rebuild could never resume.
    assert canonical.canonical_path(root, "epochs", epoch_length_s=60).exists()
    assert _run(_args(root, *acc, "--batch-size", "1")) == 0


def test_a_bad_batch_size_is_refused_before_any_work(root, monkeypatch):
    def _boom(*args, **kwargs):
        raise AssertionError("reconciliation ran despite the bad --batch-size")

    monkeypatch.setitem(run_e4["run"].__globals__, "process_subject", _boom)
    assert _run(_args(root, "--overwrite", "--batch-size", "0")) == 2


# --- the PRV parameters reach the pipeline, and say so in the QC file --------


def test_the_prv_parameters_reach_the_store_provenance(root):
    """`min_window_quality` has no per-row slot, so the QC JSON is the only
    place a store records which threshold produced its prv_* columns. Two
    stores built with different values are not comparable and only this file
    says so -- so it must actually carry the value that was used."""
    assert _run(_args(root, "--overwrite", "--prv-min-window-quality", "0.55",
                      "--prv-window-length-s", "120")) == 0
    payload = json.loads((canonical.qc_dir(root) / "ZZZ_002_qc_summary.json").read_text(encoding="utf-8"))
    parameters = payload["modalities"]["bvp"]["prv"]["parameters"]
    assert parameters["min_window_quality"] == 0.55
    assert parameters["window_length_s"] == 120


def test_no_prv_leaves_the_columns_null_rather_than_wrong(root):
    """A window whose quality was never computed is rejected, so switching PRV
    off must give NO PRV -- never an ungated, inflated one."""
    assert _run(_args(root, "--overwrite", "--no-prv")) == 0
    intervals = canonical.read_canonical_tables(root, tables=["intervals"])["intervals"]
    assert intervals["prv_rmssd_mean"].isna().all()
    assert intervals["prv_n_windows_total"].isna().all()


# --- a release-shaped root, end to end ------------------------------------------


@pytest.fixture
def release_root(tmp_path) -> Path:
    """``fx.write_release_root`` with sessions long enough for the sleep window."""
    return fx.write_release_root(tmp_path / "release", hours=26.0)


def test_reconcile_only_reports_a_release_without_reading_signal(release_root, capsys, monkeypatch):
    from riseup.preprocessing.datasets.e4 import fetch

    def _boom(*args, **kwargs):
        raise AssertionError("a stream was read by --reconcile-only")

    # The duration gate counts newlines in acc.csv; nothing parses a sample.
    monkeypatch.setattr(fetch, "read_stream", _boom)
    assert _run(_args(release_root, "--reconcile-only")) == 0
    out = capsys.readouterr().out
    assert "[WARN] not participant folders" in out and fx.NO_METADATA_DIR in out
    report = json.loads(run_e4["reconciliation_path"](release_root).read_text(encoding="utf-8"))
    assert report["layout"] == "generic"
    assert report["usable"] == ["sub-001/ses-01", "sub-001/ses-02", "sub-002/ses-01"]
    assert report["sourcedata_only"] == [] and report["index_only"] == []
    assert not canonical.canonical_path(release_root, "epochs", epoch_length_s=60).exists()


def test_a_release_runs_end_to_end_with_session_ids_shared_across_participants(release_root):
    assert _run(_args(release_root, "--sensors", "accelerometer", "--overwrite")) == 0
    epochs = canonical.read_canonical_tables(
        release_root, validate=True, tables=["epochs"], epoch_length_s=60
    )["epochs"]
    schema.assert_canonical_epochs(epochs)
    sessions = epochs.groupby("participant_id")["session_id"].agg(lambda s: sorted(set(s)))
    assert sessions.to_dict() == {"sub-001": ["ses-01", "ses-02"], "sub-002": ["ses-01"]}
    # Each participant's ses-01 is their own recording: sub-001's began two
    # weeks before sub-002's (fx.write_release_root), so their first epochs
    # differ by those two weeks.
    first = epochs[epochs["session_id"] == "ses-01"].groupby("participant_id")["timestamp"].min()
    assert first["sub-002"] - first["sub-001"] == pd.Timedelta(days=14)
