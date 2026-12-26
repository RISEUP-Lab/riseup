"""End-to-end tests for ``riseup.run.eplus``, against a fixture root.

The runner is the ``riseup.run.eplus`` module's own namespace, so a patch on it
reaches ``run``. The root
is a small real-format EmbracePlus root in ``tmp_path`` -- real Avro, the
index built by ``materialize()`` -- so none of this needs ``data/EP/``. The
one full pipeline run here is the slow test in this directory (about a minute:
26 h of 64 Hz signal through calibration, sleep detection, EDA and BVP).
"""

import json
import importlib
import runpy
import sys
from pathlib import Path

import pandas as pd
import pytest

from riseup.preprocessing import schema
from riseup.preprocessing.datasets.eplus import materialize
from riseup.preprocessing.io import canonical
from riseup.run import _entry

from . import _fixtures as fx

pytest.importorskip("fastavro", reason="writing the fixture's Avro needs the riseup[eplus] extra")

SCRIPT = Path(__file__).resolve().parents[4] / "scripts" / "eplus" / "run_eplus.py"
runner = vars(importlib.import_module("riseup.run.eplus"))

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


def _run(argv):
    return runner["run"](runner["get_args"](argv))


def _args(root, *extra):
    return ["--data-root", str(root), "--min-block-s", "60", *extra]


@pytest.fixture(scope="module")
def root(tmp_path_factory) -> Path:
    """Two participants; one of them also has a short deployment the gate drops.

    26 h per long deployment so HDCZA has a day window; 30-minute files as
    the device writes them. The short deployment (three one-minute files) sits a
    week later and is excluded by the default 6 h gate.
    """
    root = fx.write_root(
        tmp_path_factory.mktemp("eplus") / "EP",
        deployments=[
            {"code": "ZZZ_101", "start_utc": "2024-01-23 10:00:00", "n_files": 52, "block_s": 1800, "seed": 1},
            {"code": "ZZZ_101", "start_utc": "2024-01-30 09:00:00", "n_files": 3, "seed": 11},
            {"code": "ZZZ_102", "start_utc": "2024-01-23 10:00:00", "n_files": 52, "block_s": 1800, "seed": 21,
             "device_sn": "X00002"},
        ],
        participants=[
            {"participant_id": "0000-ZZZ_001", "session_id": "ZZZ_101", "timestamp": "2024-01-23 11:00"},
            {"participant_id": "0000-ZZZ_001", "session_id": "ZZZ_101", "timestamp": "2024-01-30 09:30"},
            {"participant_id": "0000-ZZZ_002", "session_id": "ZZZ_102", "timestamp": "2024-01-23 11:00",
             "device_sn": "002"},
        ],
    )
    materialize.materialize(root, gap_hours=6, join_tolerance_days=7, workers=1, progress=False)
    return root


# --- before any decode -------------------------------------------------------


def test_the_floor_is_required():
    with pytest.raises(SystemExit):
        runner["get_args"](["--data-root", "x"])


def test_a_reconciliation_reads_no_signal_and_so_needs_no_floor():
    args = runner["get_args"](["--data-root", "x", "--reconcile-only"])
    assert args.reconcile_only and args.min_block_s is None
    # An abbreviation argparse accepts is the same mode.
    assert runner["get_args"](["--data-root", "x", "--reconcile"]).min_block_s is None


@pytest.mark.parametrize("mode", [[], ["--dry-run"], ["--overwrite"], ["--participants", "nk-901"]])
def test_without_fastavro_a_run_that_reads_signal_is_refused_as_bad_arguments(mode, monkeypatch, capsys):
    """Exit 2, naming the extra, at parse time: before the folder is checked or anything cleared."""
    monkeypatch.setitem(sys.modules, "fastavro", None)  # as if the extra were not installed
    with pytest.raises(SystemExit) as stopped:
        runner["get_args"](_args("x", "--sensors", "accelerometer", *mode))
    assert stopped.value.code == 2
    err = capsys.readouterr().err
    assert "needs fastavro" in err and "riseup[eplus]" in err


def test_without_fastavro_a_reconciliation_and_a_backfill_still_run(monkeypatch):
    monkeypatch.setitem(sys.modules, "fastavro", None)
    assert runner["get_args"](["--data-root", "x", "--reconcile-only"]).reconcile_only
    assert runner["get_args"](["--data-root", "x", "--backfill-sessions"]).backfill_sessions


def test_a_limit_below_one_is_refused_as_bad_arguments(capsys):
    with pytest.raises(SystemExit) as stopped:
        runner["get_args"](_args("x", "--limit", "0"))
    assert stopped.value.code == 2 and "--limit" in capsys.readouterr().err


@pytest.fixture(scope="module")
def short_root(tmp_path_factory) -> Path:
    """One participant whose only deployment is shorter than the 6 h gate, one listed with no deployment."""
    root = fx.write_root(
        tmp_path_factory.mktemp("eplus_short") / "EP",
        deployments=[{"code": "ZZZ_101", "start_utc": "2024-01-23 10:00:00", "n_files": 3, "seed": 1}],
        participants=[
            {"participant_id": "nk-901", "session_id": "ZZZ_101", "timestamp": "2024-01-23 11:00"},
            {"participant_id": "nk-902", "session_id": "ZZZ_999", "timestamp": "2024-01-23 11:00"},
        ],
    )
    materialize.materialize(root, gap_hours=6, join_tolerance_days=7, workers=1, progress=False)
    return root


def test_a_participant_named_with_no_usable_session_is_refused_by_name(short_root, monkeypatch, capsys):
    """Refused before any signal is read, each named with why: never a TypeError from an empty plan."""

    def never(*args, **kwargs):
        raise AssertionError("signal processed for a participant with no usable session")

    monkeypatch.setitem(runner, "process_subject", never)
    for extra in (["--dry-run"], []):
        assert _run(_args(short_root, "--participants", "nk-901", "nk-902", "nobody", *extra)) == 1
        err = capsys.readouterr().err
        assert "--participants names 3 participant(s) with no usable session" in err
        assert "nk-901: every session matched to them is shorter than --min-session-hours (6 h)" in err
        assert "nk-902: no session in the segment index is matched to them" in err
        assert "nobody: not in the participants file" in err
    # With the gate off, the short deployment is usable: the same name passes the check.
    assert _run(_args(short_root, "--participants", "nk-901", "--min-session-hours", "0", "--dry-run")) == 0


def test_a_reconciliation_records_the_floor_given_and_leaves_a_builds_file_as_it_is(short_root, monkeypatch,
                                                                                    capsys):
    """Into a folder without tables the file records the --min-block-s given, else none. A folder that holds a
    finished build's tables keeps their build's file, whose count and refusals a run that reads no signal cannot
    remake (an unfinished build's is made again from its record: test_build_record_refusals.py)."""
    path = runner["reconciliation_path"](short_root)
    assert _run(["--data-root", str(short_root), "--reconcile-only"]) == 0
    assert json.loads(path.read_text(encoding="utf-8"))["min_block_s"] is None  # no tables, so no build record
    assert _run(["--data-root", str(short_root), "--reconcile-only", "--min-block-s", "30"]) == 0
    assert json.loads(path.read_text(encoding="utf-8"))["min_block_s"] == 30.0
    before = path.read_bytes()
    monkeypatch.setattr(canonical, "read_build_record",
                        lambda root, **kw: {"complete": True,
                                            "settings": {"min_block_s": 45.0, "min_session_hours": 0.0}})
    capsys.readouterr()
    assert _run(["--data-root", str(short_root), "--reconcile-only", "--min-block-s", "20"]) == 0
    assert path.read_bytes() == before
    out = capsys.readouterr().out
    assert "was left as it is" in out and "made at --min-session-hours 0" in out and "--overwrite" in out


def test_an_unbuilt_root_exits_one(tmp_path, capsys):
    unbuilt = fx.write_root(tmp_path / "EP")
    assert _run(_args(unbuilt, "--reconcile-only")) == 1
    assert "riseup.run.eplus_materialize" in capsys.readouterr().err


def test_reconcile_only_reports_every_state_and_decodes_nothing(root, monkeypatch, capsys):
    import fastavro

    monkeypatch.setattr(fastavro, "reader", lambda *a, **k: (_ for _ in ()).throw(AssertionError("decoded")))
    assert _run(_args(root, "--reconcile-only")) == 0
    out = capsys.readouterr().out
    assert "matched" in out and "USABLE sessions" in out and "2 participants" in out
    report = json.loads(runner["reconciliation_path"](root).read_text(encoding="utf-8"))
    assert report["per_state"]["matched"]["n_deployments"] == 3
    assert len(report["too_short"]) == 1 and len(report["usable"]) == 2
    assert report["min_block_s"] == 60.0 and report["index_status"] == "current"


def test_the_embraceplus_commands_say_session_where_the_pages_do(root, capsys):
    """What the two commands print says *session*, as the pages do. *Deployment* is left only in names the user
    reads on disk: the index's file and its ``deployment_id`` column, the state ``extra_deployment``, the
    reconciliation file, and the description's ``DeploymentRegime``."""
    import re

    from riseup.run import eplus_materialize

    capsys.readouterr()
    assert eplus_materialize.run(eplus_materialize.get_args(["--data-root", str(root), "--status"])) == 0
    assert _run(_args(root, "--reconcile-only")) == 0
    assert _run(_args(root, "--dry-run")) == 0
    assert _run(_args(root, "--participants", "nobody")) == 1
    printed = capsys.readouterr()
    said = printed.out + printed.err
    assert "Session reconciliation at" in said and "sessions in the index" in said and "USABLE sessions" in said
    assert "with no usable session" in said and "A usable session is one" in said
    names = r"extra_deployment|deployments\.parquet|deployment_id|eplus_deployment_reconciliation\.json|DeploymentRegime"
    assert "deployment" not in re.sub(names, "", said).lower(), said


def test_dry_run_prices_the_decode_and_reads_no_signal(root, monkeypatch, capsys):
    import fastavro

    monkeypatch.setattr(fastavro, "reader", lambda *a, **k: (_ for _ in ()).throw(AssertionError("decoded")))
    assert _run(_args(root, "--dry-run")) == 0
    out = capsys.readouterr().out
    assert "would process 2 participant(s), 2 session(s)" in out
    assert "would decode" in out and "Nothing was read or written" in out


def test_a_stale_index_is_refused_unless_allowed(root, capsys):
    manifest = root / materialize.MANIFEST_PATH
    original = manifest.read_text(encoding="utf-8")
    payload = json.loads(original)
    payload["n_files"] = payload["n_files"] + 1  # the root changed after the build
    manifest.write_text(json.dumps(payload), encoding="utf-8", newline="\n")
    try:
        assert _run(_args(root, "--reconcile-only")) == 1  # refused, not "already complete"
        assert "REFUSED: the segment index is stale: build it again with" in capsys.readouterr().err
        assert _run(_args(root, "--reconcile-only", "--allow-stale-index")) == 0
    finally:
        manifest.write_text(original, encoding="utf-8", newline="\n")


# --- the happy path ----------------------------------------------------------


def test_a_full_run_writes_a_conformant_store(root):
    assert _run(_args(root, "--overwrite", "--no-bvp-quality")) == 0

    tables = canonical.read_canonical_tables(root, validate=True, epoch_length_s=60)
    assert set(tables) == {"epochs", "coverage", "intervals", "daily"}
    epochs = tables["epochs"]
    assert set(epochs["participant_id"]) == {"0000-ZZZ_001", "0000-ZZZ_002"}
    assert set(epochs["source"]) == {"study_eplus_EMBRACEPLUS"}
    assert epochs["epoch_length_s"].unique().tolist() == [60]
    schema.assert_canonical_epochs(epochs)
    # The session marker is the DEPLOYMENT id the index cut, never the visit
    # code, and the short deployment the gate dropped is absent.
    sessions = set(epochs["session_id"].dropna())
    assert all(s.startswith(("ZZZ_101-001-", "ZZZ_102-002-")) for s in sessions)
    assert len(sessions) == 2
    assert "ZZZ_101" not in sessions
    # Skin temperature and the other two modalities reached the epochs.
    assert epochs["temp_avg"].notna().any()
    assert epochs["eda_scl_mean"].notna().any()
    assert epochs["hr_avg"].notna().any()
    assert canonical.available_epoch_lengths(root) == [60, 3600]
    # The store records which visit row each deployment came from,
    # written with the other tables, and it describes this store and file.
    from riseup.preprocessing.tables import participants as participants_table
    from riseup.preprocessing.tables import sessions as sessions_table

    assert sessions_table.sessions_state(root) == canonical.STATE_COMPLETE
    mapped = sessions_table.read_sessions(root)
    assert set(mapped["session_id"]) == sessions
    assert dict(zip(mapped["participant_id"], mapped["participants_session_id"])) == {
        "0000-ZZZ_001": "ZZZ_101", "0000-ZZZ_002": "ZZZ_102"}
    assert mapped["participants_timestamp"].dt.strftime("%Y-%m-%d %H:%M").tolist() == ["2024-01-23 11:00"] * 2
    coverage = canonical.read_canonical_tables(root, tables=["coverage"], epoch_length_s=60)["coverage"]
    assert sessions_table.check_sessions(mapped, coverage=coverage,
                                         participants=participants_table.read_participants(root)) == []


def test_the_qc_summary_carries_the_adapter_facts(root):
    _run(_args(root, "--overwrite", "--no-bvp-quality"))
    payload = json.loads(canonical.qc_path(root, "0000-ZZZ_001").read_text(encoding="utf-8"))
    assert payload["dataset"] == "eplus" and payload["time_axis"] == "reconstructed"
    assert payload["timezone"] is None
    adapter = payload["adapter"]
    assert adapter["n_deployments"] == 1 and adapter["n_deployments_refused"] == 0
    assert adapter["utc_offsets_s"] == [3600]
    sidecar = payload["adapter_sessions"][0]
    assert "VisitEvent" not in sidecar and sidecar["Reconciliation"] == "matched"
    assert sidecar["NFiles"] == 52 and sidecar["NBlocksDropped"]["accelerometer"] == 0
    assert sidecar["TemperatureResampling"]["method"] == "nearest_hold"
    assert sidecar["StreamRatesHz"]["accelerometer"]["n_blocks"] == 52
    # Measured beside derived, and the derived value is what was gridded onto.
    assert sidecar["StreamNominalRatesHz"] == {"accelerometer": 64.0, "temperature": 1.0, "eda": 4.0, "bvp": 64.0}
    assert sidecar["SamplingFrequency"] == 64.0
    assert payload["sessions"][0]["resampling"]["target_hz"] == 64.0
    # The adapter declares skin temperature, so temp_avg takes the skin range; the sensor check keeps the case range.
    assert payload["raw_signal_qc"]["temp_avg_range_c"] == [25.0, 40.0]
    assert payload["raw_signal_qc"]["temperature_range_c"] == [10.0, 45.0]
    report = json.loads(runner["reconciliation_path"](root).read_text(encoding="utf-8"))
    assert report["n_participants_usable"] == 2
    # Nobody was refused; the key is there so a refusal would be.
    assert report["participants_refused"] == []


def test_a_store_built_without_the_sessions_table_is_backfilled_from_the_index(root, capsys):
    """--backfill-sessions writes the table the build writes, reading no signal, and refuses to replace one."""
    if not canonical.canonical_path(root, "epochs", epoch_length_s=60).exists():
        _run(_args(root, "--overwrite", "--no-bvp-quality"))
    built = canonical.read_canonical_tables(root, tables=["sessions"])["sessions"]
    canonical.canonical_path(root, "sessions").unlink()
    assert runner["run"](runner["get_args"](["--data-root", str(root), "--backfill-sessions", "--dry-run"])) == 0
    assert "would write 2 session(s) of 2 participant(s)" in capsys.readouterr().out
    assert not canonical.canonical_path(root, "sessions").exists()
    assert runner["run"](runner["get_args"](["--data-root", str(root), "--backfill-sessions"])) == 0
    pd = pytest.importorskip("pandas")
    pd.testing.assert_frame_equal(canonical.read_canonical_tables(root, tables=["sessions"])["sessions"], built)
    assert runner["run"](runner["get_args"](["--data-root", str(root), "--backfill-sessions"])) == 3
    assert "already holds a sessions table" in capsys.readouterr().out
    assert runner["run"](runner["get_args"](["--data-root", str(root), "--backfill-sessions", "--overwrite"])) == 0


def test_building_still_needs_the_block_floor():
    with pytest.raises(SystemExit):
        runner["get_args"](["--data-root", "x", "--overwrite"])
    assert runner["get_args"](["--data-root", "x", "--backfill-sessions"]).min_block_s is None
    # An abbreviation argparse accepts is the same mode.
    assert runner["get_args"](["--data-root", "x", "--backfill"]).backfill_sessions


def test_the_backfill_refuses_an_unfinished_store(root, capsys):
    if not canonical.canonical_path(root, "epochs", epoch_length_s=60).exists():
        _run(_args(root, "--overwrite", "--no-bvp-quality"))
    pending = canonical.canonical_shard_dir(root, "epochs", epoch_length_s=60)
    pending.mkdir()
    try:
        assert runner["run"](runner["get_args"](["--data-root", str(root), "--backfill-sessions"])) == 1
        assert "the canonical tables are not finished" in capsys.readouterr().err
    finally:
        pending.rmdir()


def test_the_backfill_refuses_a_store_whose_coverage_table_is_not_complete(root, capsys):
    """The store's sessions come from the one reader, which refuses unless every coverage table is complete."""
    if not canonical.canonical_path(root, "epochs", epoch_length_s=60).exists():
        _run(_args(root, "--overwrite", "--no-bvp-quality"))
    single = canonical.canonical_path(root, "coverage", epoch_length_s=3600)
    aside = single.with_name("aside.parquet")
    single.rename(aside)
    try:
        assert runner["run"](runner["get_args"](["--data-root", str(root), "--backfill-sessions",
                                                 "--overwrite", "--dry-run"])) == 1
        err = capsys.readouterr().err
        assert "coverage table at 3600 s is absent" in err and "-m riseup.run.coverage" in err
    finally:
        aside.rename(single)


def test_a_finished_store_is_refused_without_overwrite(root, capsys):
    _run(_args(root, "--overwrite", "--no-bvp-quality"))
    assert _run(_args(root)) == 3
    assert "Pass --overwrite" in capsys.readouterr().out


def test_a_reconciliation_leaves_the_file_of_the_build_the_folder_holds(root, capsys):
    """The review's case: on a folder built at one --min-session-hours, --reconcile-only at another once replaced the
    build's file (which the dashboard and the command card read) with its own count and no refusals."""
    if not canonical.canonical_path(root, "epochs", epoch_length_s=60).exists():
        _run(_args(root, "--overwrite", "--no-bvp-quality"))
    path = runner["reconciliation_path"](root)
    before = path.read_bytes()
    assert json.loads(before)["participants_refused"] == []  # the build's: the reconciliation cannot know them
    capsys.readouterr()
    assert _run(["--data-root", str(root), "--reconcile-only", "--min-session-hours", "0"]) == 0
    out = capsys.readouterr().out
    assert path.read_bytes() == before
    assert "was left as it is" in out and "made at --min-session-hours 6" in out


def test_tables_made_from_an_index_since_rebuilt_are_refused_not_complete(root, capsys):
    """The build record names the index the tables were made from; another index now is a refusal (1), never 3."""
    if not canonical.canonical_path(root, "epochs", epoch_length_s=60).exists():
        _run(_args(root, "--overwrite", "--no-bvp-quality"))
    record = canonical.read_build_record(root)
    manifest_path = root / materialize.MANIFEST_PATH
    original = manifest_path.read_text(encoding="utf-8")
    assert record["settings"]["index_built_at"] == json.loads(original)["built_at"]
    rebuilt = json.loads(original) | {"built_at": "2099-01-01T00:00:00+00:00"}
    manifest_path.write_text(json.dumps(rebuilt), encoding="utf-8", newline="\n")
    try:
        for extra in ([], ["--dry-run"]):
            assert _run(_args(root, "--no-bvp-quality", *extra)) == 1
            err = capsys.readouterr().err
            assert "made from the segment index built" in err and "--overwrite" in err
        # A record that does not say which index it was made from is unknown, never out of date.
        path = canonical.build_record_path(root)
        kept = path.read_text(encoding="utf-8")
        payload = json.loads(kept)
        payload["settings"].pop("index_built_at")
        path.write_text(json.dumps(payload), encoding="utf-8", newline="\n")
        try:
            assert _run(_args(root, "--no-bvp-quality", "--dry-run")) == _entry.EXIT_ALREADY_COMPLETE
        finally:
            path.write_text(kept, encoding="utf-8", newline="\n")
    finally:
        manifest_path.write_text(original, encoding="utf-8", newline="\n")


def test_a_rerun_closes_the_record_of_a_build_that_wrote_every_table_and_a_dry_run_does_not(root, capsys):
    if not canonical.canonical_path(root, "epochs", epoch_length_s=60).exists():
        _run(_args(root, "--overwrite", "--no-bvp-quality"))
    path = canonical.build_record_path(root)
    record = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps(record | {"complete": False, "finished_utc": None}), encoding="utf-8", newline="\n")
    for extra in (["--no-bvp-quality", "--dry-run"], []):  # a dry run writes nothing; the second has other settings
        assert _run(_args(root, *extra)) == 3
        assert canonical.complete_build_id(root) is None
    capsys.readouterr()
    assert _run(_args(root, "--no-bvp-quality")) == 3
    assert "now recorded as finished" in capsys.readouterr().out
    assert canonical.complete_build_id(root) == record["build_id"]


@pytest.mark.parametrize("flag", [["--reconcile-only"], ["--participants", "nk-901"], ["--limit", "1"],
                                  ["--with-features"], ["--min-block-s", "60"]])
def test_the_backfill_refuses_a_flag_it_would_ignore(flag, capsys):
    with pytest.raises(SystemExit) as stopped:
        runner["get_args"](["--data-root", "x", "--backfill-sessions", *flag])
    assert stopped.value.code == 2 and f"takes no {flag[0]}" in capsys.readouterr().err


def test_a_participants_file_the_index_cannot_map_is_refused_before_any_signal(tmp_path, monkeypatch, capsys):
    """Two rows of one participant, code and day: the sessions mapping refuses up front, not after processing."""
    root = fx.write_root(
        tmp_path / "EP",
        deployments=[{"code": "ZZZ_101", "start_utc": "2024-01-23 10:00:00", "n_files": 3, "seed": 1}],
        participants=[
            {"participant_id": "nk-901", "session_id": "ZZZ_101", "timestamp": "2024-01-23 11:00"},
            {"participant_id": "nk-901", "session_id": "ZZZ_101", "timestamp": "2024-01-23 15:00"},
        ],
    )
    materialize.materialize(root, gap_hours=6, join_tolerance_days=7, workers=1, progress=False)

    def never(*args, **kwargs):
        raise AssertionError("signal processed before the sessions mapping was checked")

    monkeypatch.setitem(runner, "process_subject", never)
    assert _run(_args(root, "--min-session-hours", "0", "--dry-run")) == 1
    assert "two or more participants rows on one day" in capsys.readouterr().err
    assert _run(_args(root, "--min-session-hours", "0")) == 1


@pytest.fixture(scope="module")
def overlap_root(tmp_path_factory) -> Path:
    """P1 wore two bands at once (two recordings an hour apart, each two hours long); P2 wore one."""
    root = fx.write_root(
        tmp_path_factory.mktemp("eplus_overlap") / "EP",
        deployments=[
            {"code": "ZZZ_101", "start_utc": "2024-01-23 10:00:00", "n_files": 4, "block_s": 1800, "seed": 1},
            {"code": "ZZZ_102", "start_utc": "2024-01-23 11:00:00", "n_files": 4, "block_s": 1800, "seed": 2,
             "device_sn": "X00002"},
            {"code": "ZZZ_103", "start_utc": "2024-01-23 10:00:00", "n_files": 4, "block_s": 1800, "seed": 3,
             "device_sn": "X00003"},
        ],
        participants=[
            {"participant_id": "P1", "session_id": "ZZZ_101", "timestamp": "2024-01-23 11:00"},
            {"participant_id": "P1", "session_id": "ZZZ_102", "timestamp": "2024-01-23 11:00", "device_sn": "002"},
            {"participant_id": "P2", "session_id": "ZZZ_103", "timestamp": "2024-01-23 11:00", "device_sn": "003"},
        ],
    )
    materialize.materialize(root, gap_hours=6, join_tolerance_days=7, workers=1, progress=False)
    return root


def _overlap_args(root, *extra):
    return _args(root, "--min-session-hours", "0", "--sensors", "accelerometer", *extra)


def _overlap_reason(root) -> str:
    from riseup.preprocessing.datasets.eplus import sessions as eplus_sessions

    deployments = materialize.read_deployments(root)
    stored = deployments[["participant_id", "deployment_id"]].rename(columns={"deployment_id": "session_id"})
    return eplus_sessions.refusals_for_overlaps(deployments, stored)["P1"]


def test_a_dry_run_names_the_participant_whose_recordings_overlap(overlap_root, monkeypatch, capsys):
    def never(*args, **kwargs):
        raise AssertionError("signal processed by a dry run")

    monkeypatch.setitem(runner, "process_subject", never)
    assert _run(_overlap_args(overlap_root, "--dry-run")) == 0
    out = capsys.readouterr().out
    assert "would process 1 participant(s), 1 session(s):\n    P2\n" in out
    assert ("would refuse 1 participant(s) two of whose sessions overlap in time:\n"
            "    P1: ZZZ_101-001-20240123T0959 (2024-01-23 09:59:59 to 2024-01-23 12:00:00 UTC) and "
            "ZZZ_102-002-20240123T1059 (2024-01-23 10:59:59 to 2024-01-23 13:00:00 UTC)\n") in out


def test_two_overlapping_recordings_refuse_their_participant_by_name_and_the_others_are_built(overlap_root, capsys):
    """Two devices worn at once by one person: that participant is refused, before any of their signal is read, with
    the two sessions named; the run never chooses one, builds the other participant, and ends with 0."""
    from riseup.preprocessing.datasets.eplus import fetch
    from riseup.preprocessing.provenance import ParticipantRefused

    reason = _overlap_reason(overlap_root)
    assert reason.startswith("two of their sessions overlap in time: ZZZ_101-001-20240123T0959 (")
    assert "and ZZZ_102-002-20240123T1059 (" in reason and "keep one of the two visit rows" in reason
    with pytest.raises(ParticipantRefused) as refused:
        fetch.fetch_subject(overlap_root, "P1", min_block_s=60)
    assert str(refused.value) == reason

    assert _run(_overlap_args(overlap_root, "--overwrite")) == 0
    out = capsys.readouterr().out
    assert f"P1: REFUSED -- {reason}" in out
    epochs = canonical.read_canonical_tables(overlap_root, tables=["epochs"], epoch_length_s=60)["epochs"]
    assert set(epochs["participant_id"]) == {"P2"}
    assert not canonical.qc_path(overlap_root, "P1").exists()
    reconciliation = json.loads((canonical.qc_dir(overlap_root) / runner["RECONCILIATION_NAME"]).read_text(
        encoding="utf-8"))
    assert reconciliation["participants_refused"] == [{"participant_id": "P1", "reason": reason}]


def test_an_overlap_refusal_is_kept_in_the_build_record_across_a_stop_and_a_resume(tmp_path, monkeypatch):
    """Two participants per batch: the first batch, P1 refused for two overlapping recordings and P2 built, is written;
    the run then runs out of memory at P3, before its end, so it writes no reconciliation file. The resume builds P3
    only and never meets P1 again: the build record carries P1's refusal into the finished record and the file."""
    root = fx.write_root(
        tmp_path / "EP",
        deployments=[
            {"code": "ZZZ_101", "start_utc": "2024-01-23 10:00:00", "n_files": 4, "block_s": 1800, "seed": 1},
            {"code": "ZZZ_102", "start_utc": "2024-01-23 11:00:00", "n_files": 4, "block_s": 1800, "seed": 2,
             "device_sn": "X00002"},
            {"code": "ZZZ_103", "start_utc": "2024-01-23 10:00:00", "n_files": 4, "block_s": 1800, "seed": 3,
             "device_sn": "X00003"},
            {"code": "ZZZ_104", "start_utc": "2024-01-23 10:00:00", "n_files": 4, "block_s": 1800, "seed": 4,
             "device_sn": "X00004"},
        ],
        participants=[
            {"participant_id": "P1", "session_id": "ZZZ_101", "timestamp": "2024-01-23 11:00"},
            {"participant_id": "P1", "session_id": "ZZZ_102", "timestamp": "2024-01-23 11:00", "device_sn": "002"},
            {"participant_id": "P2", "session_id": "ZZZ_103", "timestamp": "2024-01-23 11:00", "device_sn": "003"},
            {"participant_id": "P3", "session_id": "ZZZ_104", "timestamp": "2024-01-23 11:00", "device_sn": "004"},
        ],
    )
    materialize.materialize(root, gap_hours=6, join_tolerance_days=7, workers=1, progress=False)
    reason = _overlap_reason(root)
    real = runner["process_subject"]
    met = []

    def out_of_memory_at_p3(data_root, subject_id, **kwargs):
        met.append(subject_id)
        if subject_id == "P3":
            raise MemoryError("no memory left")
        return real(data_root, subject_id, **kwargs)

    monkeypatch.setitem(runner, "process_subject", out_of_memory_at_p3)
    with pytest.raises(MemoryError):
        _run(_overlap_args(root, "--batch-size", "2"))
    record = canonical.read_build_record(root)
    assert record["complete"] is False
    assert record["participants_refused"] == [{"participant_id": "P1", "reason": reason}]
    path = canonical.qc_dir(root) / runner["RECONCILIATION_NAME"]
    assert not path.exists()

    def counted(data_root, subject_id, **kwargs):
        met.append(subject_id)
        return real(data_root, subject_id, **kwargs)

    met.clear()
    monkeypatch.setitem(runner, "process_subject", counted)
    assert _run(_overlap_args(root, "--batch-size", "2")) == 0
    assert met == ["P3"]  # P1's batch is written, so P1 is never met again
    finished = canonical.read_build_record(root)
    assert finished["complete"] is True and finished["build_id"] == record["build_id"]
    assert finished["participants_refused"] == [{"participant_id": "P1", "reason": reason}]
    assert json.loads(path.read_text(encoding="utf-8"))["participants_refused"] == finished["participants_refused"]
    epochs = canonical.read_canonical_tables(root, tables=["epochs"], epoch_length_s=60)["epochs"]
    assert set(epochs["participant_id"]) == {"P2", "P3"}


# --- two bands under one code that the index cannot tell apart ---------------------------------------------------------


@pytest.fixture(scope="module")
def clash_root(tmp_path_factory) -> Path:
    """P1 and P2 listed under ZZZ_101, whose two bands' serials both end in 001; P3 under ZZZ_102, two hours long."""
    root = fx.write_root(
        tmp_path_factory.mktemp("eplus_clash") / "EP",
        deployments=[
            {"code": "ZZZ_101", "start_utc": "2024-01-23 10:00:00", "n_files": 1, "seed": 1},
            {"code": "ZZZ_101", "start_utc": "2024-03-01 10:00:00", "n_files": 1, "seed": 2, "device_sn": "Y00001"},
            {"code": "ZZZ_102", "start_utc": "2024-01-23 10:00:00", "n_files": 4, "block_s": 1800, "seed": 3,
             "device_sn": "X00002"},
        ],
        participants=[
            {"participant_id": "P1", "session_id": "ZZZ_101", "timestamp": "2024-01-23 11:00"},
            {"participant_id": "P2", "session_id": "ZZZ_101", "timestamp": "2024-03-01 11:00"},
            {"participant_id": "P3", "session_id": "ZZZ_102", "timestamp": "2024-01-23 11:00", "device_sn": "002"},
        ],
    )
    # The folder check warns, and eplus_materialize builds the index: a clash no longer stops the folder.
    from riseup.run import eplus_materialize

    assert eplus_materialize.main(["--data-root", str(root), "--gap-hours", "6", "--join-tolerance-days", "7",
                                   "--workers", "1"]) == 0
    return root


def _clash_args(root, *extra):
    return _args(root, "--min-session-hours", "0", "--sensors", "accelerometer", *extra)


def test_a_dry_run_names_the_participants_a_serial_clash_refuses(clash_root, monkeypatch, capsys):
    def never(*args, **kwargs):
        raise AssertionError("signal processed by a dry run")

    monkeypatch.setitem(runner, "process_subject", never)
    assert _run(_clash_args(clash_root, "--dry-run")) == 0
    out = capsys.readouterr().out
    assert "[WARN] serial numbers" in out and "participants P1, P2, session_id ZZZ_101" in out
    assert "[ok  ] segment index: built, from the recordings and the participants file now in the folder." in out
    assert "would process 1 participant(s), 1 session(s):\n    P3\n" in out
    assert "would refuse 2 participant(s) listed under a code whose bands cannot be told apart" in out


def test_a_serial_clash_refuses_the_participants_listed_under_the_code_and_the_others_are_built(clash_root, capsys):
    from riseup.preprocessing.datasets.eplus import sessions as eplus_sessions
    from riseup.preprocessing.tables import participants as participants_table

    assert _run(_clash_args(clash_root, "--overwrite")) == 0
    out = capsys.readouterr().out
    reasons = eplus_sessions.refusals_for_serial_clashes(
        participants_table.read_participants(clash_root), materialize.read_deployments(clash_root))
    for who in ("P1", "P2"):
        assert f"{who}: REFUSED -- {reasons[who]}" in out
    assert "2 participant(s) REFUSED by the adapter and absent from the tables" in out
    epochs = canonical.read_canonical_tables(clash_root, tables=["epochs"], epoch_length_s=60)["epochs"]
    assert set(epochs["participant_id"]) == {"P3"}
    assert not canonical.qc_path(clash_root, "P1").exists()  # a refused participant holds no quality record
    reconciliation = json.loads((canonical.qc_dir(clash_root) / runner["RECONCILIATION_NAME"]).read_text(
        encoding="utf-8"))
    assert reconciliation["participants_refused"] == [
        {"participant_id": who, "reason": reasons[who]} for who in ("P1", "P2")]


def test_the_build_record_keeps_the_refusals_and_reconcile_only_remakes_a_file_the_build_left_none_of(clash_root,
                                                                                                    capsys):
    """The reconciliation file holds the build record's refusals; a finished build's file that is missing is made
    from the record, at the build's own --min-session-hours and --min-block-s, never at the command's defaults; and
    nothing is written while another run writes the folder."""
    from riseup.preprocessing.io import run_marker

    if not canonical.canonical_path(clash_root, "epochs", epoch_length_s=60).exists():
        assert _run(_clash_args(clash_root, "--overwrite")) == 0
    path = runner["reconciliation_path"](clash_root)
    built = json.loads(path.read_text(encoding="utf-8"))
    assert [item["participant_id"] for item in built["participants_refused"]] == ["P1", "P2"]
    assert canonical.read_build_record(clash_root)["participants_refused"] == built["participants_refused"]
    path.unlink()
    capsys.readouterr()
    with run_marker.hold(clash_root, command="a build"):  # the command's main turns this into exit code 4
        with pytest.raises(run_marker.RunInProgress):
            _run(["--data-root", str(clash_root), "--reconcile-only"])
    assert not path.exists()
    capsys.readouterr()
    assert _run(["--data-root", str(clash_root), "--reconcile-only"]) == 0  # at the default 6 h, not the build's 0
    out = capsys.readouterr().out
    assert f"wrote {path}: this folder holds a finished build's tables" in out and "--min-session-hours 0" in out
    assert json.loads(path.read_text(encoding="utf-8")) == built
    assert _run(["--data-root", str(clash_root), "--reconcile-only"]) == 0
    assert "was left as it is" in capsys.readouterr().out


# --- a signal with no block in any session ----------------------------------------------------------------------------


def test_a_participant_with_no_skin_conductance_block_in_any_session_is_built_without_it(tmp_path, capsys):
    """Every file of P1's one session holds no skin conductance sample: P1 is built from what they have, the skin
    conductance columns empty on every row of theirs, with one warning naming them, and P2 keeps the signal."""
    import warnings

    root = fx.write_root(
        tmp_path / "EP",
        deployments=[
            {"code": "ZZZ_101", "start_utc": "2024-01-23 10:00:00", "n_files": 4, "block_s": 1800, "seed": 1,
             "empty_streams": ("eda",)},
            {"code": "ZZZ_102", "start_utc": "2024-01-23 10:00:00", "n_files": 4, "block_s": 1800, "seed": 2,
             "device_sn": "X00002"},
        ],
        participants=[
            {"participant_id": "P1", "session_id": "ZZZ_101", "timestamp": "2024-01-23 11:00"},
            {"participant_id": "P2", "session_id": "ZZZ_102", "timestamp": "2024-01-23 11:00", "device_sn": "002"},
        ],
    )
    materialize.materialize(root, gap_hours=6, join_tolerance_days=7, workers=1, progress=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert _run(_args(root, "--min-session-hours", "0", "--sensors", "accelerometer", "eda")) == 0
    assert "REFUSED" not in capsys.readouterr().out
    messages = [str(w.message) for w in caught]
    assert messages.count("P1: no session holds a sample of skin conductance, so the participant is built without it: "
                          "its eda_* columns are empty.") == 1
    epochs = canonical.read_canonical_tables(root, tables=["epochs"], epoch_length_s=60, validate=True)["epochs"]
    columns = ["eda_scl_mean", "eda_valid_fraction", "eda_scr_count", "eda_scr_amplitude_sum"]
    mine = epochs[epochs["participant_id"] == "P1"]
    assert len(mine) and mine[columns].isna().all().all()
    assert epochs.loc[epochs["participant_id"] == "P2", "eda_valid_fraction"].notna().any()
    record = json.loads(canonical.qc_path(root, "P1").read_text(encoding="utf-8"))
    assert [s["modalities"]["eda"]["skipped"] for s in record["sessions"]] == ["no samples in this session"]


# --- a band whose clock runs slow -------------------------------------------------------------------------------------


def test_a_one_second_gap_tolerance_builds_a_session_measured_a_hair_below_1_hz(tmp_path, capsys):
    """A band set to record skin conductance at 1 Hz whose clock runs slow reports 0.99999 Hz, and each block is
    placed on that rate, its samples a hair more than a second apart. ``--eda-max-gap-s 1`` is accepted as the
    command is parsed, and at the session's own rate once it is read: the participant is built, with no hole found
    inside their blocks, and the quality record states the tolerance as given."""
    root = fx.write_root(
        tmp_path / "EP",
        deployments=[{"code": "ZZZ_101", "start_utc": "2024-01-23 10:00:00", "n_files": 4, "block_s": 1800,
                      "seed": 1, "eda_hz": 0.99999}],
        participants=[{"participant_id": "P1", "session_id": "ZZZ_101", "timestamp": "2024-01-23 11:00"}],
    )
    materialize.materialize(root, gap_hours=6, join_tolerance_days=7, workers=1, progress=False)
    assert _run(_args(root, "--min-session-hours", "0", "--sensors", "accelerometer", "eda",
                      "--eda-max-gap-s", "1")) == 0
    assert "FAILED" not in capsys.readouterr().out
    record = json.loads(canonical.qc_path(root, "P1").read_text(encoding="utf-8"))
    eda_qc = record["sessions"][0]["modalities"]["eda"]
    assert eda_qc["fs"] == pytest.approx(0.99999, abs=1e-6)
    assert eda_qc["n_breaks"] == 0
    assert eda_qc["parameters"]["max_gap_s"] == 1.0


def test_the_backfill_still_refuses_a_store_holding_two_overlapping_recordings_of_one_person(overlap_root, monkeypatch,
                                                                                               capsys):
    """--backfill-sessions writes one table for every stored session, so it cannot leave one participant out: a store
    holding two overlapping recordings of one person (one built before this check refused them) still stops it, with
    counts and no identifier."""
    assert _run(_overlap_args(overlap_root, "--overwrite")) == 0
    stored = runner["sessions_table"].read_store_sessions(overlap_root, epoch_lengths=[60])
    both = pd.concat([stored, pd.DataFrame({"participant_id": ["P1", "P1"],
                                            "session_id": ["ZZZ_101-001-20240123T0959", "ZZZ_102-002-20240123T1059"]})
                      .astype(stored[["participant_id", "session_id"]].dtypes.to_dict())], ignore_index=True)
    monkeypatch.setattr(runner["sessions_table"], "read_store_sessions", lambda *args, **kwargs: both)
    capsys.readouterr()
    assert _run(["--data-root", str(overlap_root), "--backfill-sessions", "--overwrite"]) == 1
    err = capsys.readouterr().err
    assert "REFUSED: 1 participant(s) have two recordings that overlap in time" in err
    assert "P1" not in err and "ZZZ_101" not in err
