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
from pathlib import Path

import pytest

from riseup.preprocessing import schema
from riseup.preprocessing.datasets.eplus import materialize
from riseup.preprocessing.io import canonical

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


def test_an_unbuilt_root_exits_one(tmp_path, capsys):
    unbuilt = fx.write_root(tmp_path / "EP")
    assert _run(_args(unbuilt, "--reconcile-only")) == 1
    assert "riseup.run.eplus_materialize" in capsys.readouterr().err


def test_reconcile_only_reports_every_state_and_decodes_nothing(root, monkeypatch, capsys):
    import fastavro

    monkeypatch.setattr(fastavro, "reader", lambda *a, **k: (_ for _ in ()).throw(AssertionError("decoded")))
    assert _run(_args(root, "--reconcile-only")) == 0
    out = capsys.readouterr().out
    assert "matched" in out and "USABLE deployments" in out and "2 participants" in out
    report = json.loads(runner["reconciliation_path"](root).read_text(encoding="utf-8"))
    assert report["per_state"]["matched"]["n_deployments"] == 3
    assert len(report["too_short"]) == 1 and len(report["usable"]) == 2
    assert report["min_block_s"] == 60.0 and report["index_status"] == "current"


def test_dry_run_prices_the_decode_and_reads_no_signal(root, monkeypatch, capsys):
    import fastavro

    monkeypatch.setattr(fastavro, "reader", lambda *a, **k: (_ for _ in ()).throw(AssertionError("decoded")))
    assert _run(_args(root, "--dry-run")) == 0
    out = capsys.readouterr().out
    assert "would process 2 participant(s), 2 deployment(s)" in out
    assert "would decode" in out and "Nothing was read or written" in out


def test_a_stale_index_is_refused_unless_allowed(root, capsys):
    manifest = root / materialize.MANIFEST_PATH
    original = manifest.read_text(encoding="utf-8")
    payload = json.loads(original)
    payload["n_files"] = payload["n_files"] + 1  # the root changed after the build
    manifest.write_text(json.dumps(payload), encoding="utf-8", newline="\n")
    try:
        assert _run(_args(root, "--reconcile-only")) == 1  # refused, not "already complete"
        assert "REFUSING TO RUN on a stale index" in capsys.readouterr().err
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
        assert "not a finished single-file store" in capsys.readouterr().err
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


@pytest.mark.parametrize("flag", [["--reconcile-only"], ["--participants", "nk-901"], ["--limit", "1"],
                                  ["--with-features"]])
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


def test_two_overlapping_recordings_of_one_person_are_refused_before_any_signal(tmp_path, monkeypatch, capsys):
    """Two devices worn at once by one person: refused up front in plain words; the run never chooses one."""
    root = fx.write_root(
        tmp_path / "EP",
        deployments=[{"code": "ZZZ_101", "start_utc": "2024-01-23 10:00:00", "n_files": 3, "seed": 1},
                     {"code": "ZZZ_102", "start_utc": "2024-01-23 10:01:00", "n_files": 3, "seed": 2,
                      "device_sn": "X00002"}],
        participants=[
            {"participant_id": "nk-901", "session_id": "ZZZ_101", "timestamp": "2024-01-23 11:00"},
            {"participant_id": "nk-901", "session_id": "ZZZ_102", "timestamp": "2024-01-23 11:00",
             "device_sn": "002"},
        ],
    )
    materialize.materialize(root, gap_hours=6, join_tolerance_days=7, workers=1, progress=False)

    def never(*args, **kwargs):
        raise AssertionError("signal processed before the overlap was checked")

    monkeypatch.setitem(runner, "process_subject", never)
    assert _run(_args(root, "--min-session-hours", "0", "--dry-run")) == 1
    err = capsys.readouterr().err
    assert "overlap in time" in err and "keep one of the two visit rows" in err
    assert _run(_args(root, "--min-session-hours", "0")) == 1
    # fetch() refuses too, before decoding anything.
    from riseup.preprocessing.datasets.eplus import fetch

    with pytest.raises(ValueError, match="overlap in time"):
        fetch.fetch_subject(root, "nk-901", min_block_s=60)
