"""Unit tests for the EmbracePlus adapter's I/O half.

These build a real EmbracePlus-format root in ``tmp_path`` (real Avro under
the vendor's writer schema), run ``materialize()`` on it, and read back
through ``fetch``. Nothing here touches ``data/EP/``.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing.datasets.eplus import adapt, fetch, materialize

from . import _fixtures as fx

pytest.importorskip("fastavro", reason="writing the fixture's Avro needs the riseup[eplus] extra")


def _built_root(tmp_path, **root_kwargs) -> Path:
    root = fx.write_root(tmp_path / "EP", **root_kwargs)
    materialize.materialize(root, gap_hours=6, join_tolerance_days=7, workers=1, progress=False)
    return root


# --- the index, never the listing --------------------------------------------


def test_an_unbuilt_root_is_refused_with_the_command_to_build_it(tmp_path):
    root = fx.write_root(tmp_path / "EP")
    with pytest.raises(FileNotFoundError, match="riseup.run.eplus_materialize"):
        fetch.read_index(root)


def test_list_subjects_returns_participants_of_matched_deployments_only(tmp_path):
    # An unknown code is indexed but never adapted, and never given a
    # synthetic participant.
    root = _built_root(
        tmp_path,
        deployments=[
            {"code": "ZZZ_101", "start_utc": "2024-01-23 10:00:00", "n_files": 2, "seed": 1},
            {"code": "ZZZ999", "start_utc": "2024-01-23 10:00:00", "n_files": 2, "seed": 5,
             "device_sn": "X00008"},
        ],
        participants=[{"participant_id": "0000-ZZZ_001", "session_id": "ZZZ_101", "timestamp": "2024-01-23 11:00"}],
    )
    deployments, _ = fetch.read_index(root)
    assert set(deployments["reconciliation"]) == {"matched", "unknown_code"}
    assert fetch.list_subjects(root) == ["0000-ZZZ_001"]


def test_the_duration_gate_reads_the_index_and_decodes_nothing(tmp_path, monkeypatch):
    # Default fixture: one participant, deployments of 3 and 2 one-minute
    # blocks. A 2.5-minute floor keeps one; a 10-minute floor keeps none.
    root = _built_root(tmp_path)
    import fastavro

    monkeypatch.setattr(fastavro, "reader", lambda *a, **k: (_ for _ in ()).throw(AssertionError("decoded")))
    assert len(fetch.deployments_for(root, "0000-ZZZ_001")) == 2
    assert len(fetch.deployments_for(root, "0000-ZZZ_001", min_session_hours=2.5 / 60)) == 1
    assert fetch.list_subjects(root, min_session_hours=10 / 60) == []
    report = fetch.deployment_report(root, min_session_hours=2.5 / 60)
    assert report["per_state"]["matched"]["n_deployments"] == 2
    assert len(report["too_short"]) == 1 and len(report["usable"]) == 1
    assert report["n_participants_usable"] == 1


def test_deployment_files_come_back_in_recording_order(tmp_path):
    root = _built_root(tmp_path)
    deployments, segments = fetch.read_index(root)
    first = deployments.sort_values("start_utc").iloc[0]
    files = fetch.deployment_files(segments, first["deployment_id"])
    assert len(files) == 3
    assert files["file_start_unix_s"].is_monotonic_increasing
    with pytest.raises(ValueError, match="no rows"):
        fetch.deployment_files(segments, "nope")


def test_a_window_decodes_only_the_files_covering_it(tmp_path, monkeypatch):
    # The raw pane's read: the index answers which files
    # hold the window, so the rest are never opened.
    root = _built_root(tmp_path)
    deployments, segments = fetch.read_index(root)
    first = deployments.sort_values("start_utc").iloc[0]
    files = fetch.deployment_files(segments, first["deployment_id"])
    assert len(files) == 3

    start_us = int(pd.Timestamp(first["start_utc"]).value // 1000)
    block_us = int(fx.DEFAULT_BLOCK_S * 1_000_000)
    covering = fetch.files_covering(segments, first["deployment_id"],
                                    start_us=start_us, end_us=start_us + block_us // 2,
                                    clock="utc")
    assert len(covering) == 1

    opened: list[str] = []
    real = fetch.read_file
    monkeypatch.setattr(fetch, "read_file",
                        lambda path, **kw: opened.append(str(path)) or real(path, **kw))
    window = fetch.fetch_window(root, first.to_dict(), segments=segments, start_us=start_us,
                                end_us=start_us + block_us // 2, clock="utc", min_block_s=60.0)
    assert len(opened) == 1 and len(window["files"]) == 1
    # The same shape adapt_session consumes, so nothing downstream branches on it.
    assert set(window) == {"deployment", "files", "session_id", "participant_id",
                           "dataset_acronym", "min_block_s"}
    assert window["session_id"] == first["deployment_id"]


def test_a_window_outside_the_deployment_decodes_nothing(tmp_path):
    root = _built_root(tmp_path)
    deployments, segments = fetch.read_index(root)
    first = deployments.sort_values("start_utc").iloc[0]
    far = int(pd.Timestamp("2000-01-01", tz="UTC").timestamp() * 1_000_000)
    window = fetch.fetch_window(root, first.to_dict(), segments=segments, start_us=far,
                                end_us=far + 3_600_000_000, clock="utc", min_block_s=60.0)
    assert window["files"] == []


def _two_offset_segments() -> pd.DataFrame:
    """Two half-hour files of one deployment, the second an hour further from UTC."""
    hour = 3_600_000_000
    t0 = int(pd.Timestamp("2024-12-11 18:00", tz="UTC").value // 1000)
    return pd.DataFrame({
        "deployment_id": "D", "stream": "accelerometer",
        "path": ["a.avro", "b.avro"],
        "first_us": [t0, t0 + hour // 2], "last_us": [t0 + hour // 2 - 1, t0 + hour - 1],
        "file_start_unix_s": [t0 // 1_000_000, (t0 + hour // 2) // 1_000_000],
        "timezone_offset_s": [3600, 7200],
        "n_bytes": 1, "device_sn": "SN", "code": "C",
    })


def test_a_local_window_is_matched_by_each_files_own_offset():
    # `adapt` places each file on the local clock by its own offset, and a
    # deployment can see two. File b (18:30-19:00 UTC, +2 h) is 20:30-21:00
    # local; with file a's +1 h it would be looked for at 19:30 and missed.
    segments = _two_offset_segments()
    us = lambda text: int(pd.Timestamp(text).value // 1000)  # noqa: E731
    covering = fetch.files_covering(segments, "D", start_us=us("2024-12-11 20:35"),
                                    end_us=us("2024-12-11 20:50"), clock="local")
    assert list(covering["path"]) == ["b.avro"]
    covering = fetch.files_covering(segments, "D", start_us=us("2024-12-11 19:05"),
                                    end_us=us("2024-12-11 19:20"), clock="local")
    assert list(covering["path"]) == ["a.avro"]
    # The hour the clock skipped holds no file.
    skipped = fetch.files_covering(segments, "D", start_us=us("2024-12-11 19:40"),
                                   end_us=us("2024-12-11 20:20"), clock="local")
    assert skipped.empty


def test_the_clock_of_a_window_must_be_named():
    with pytest.raises(ValueError, match="clock"):
        fetch.files_covering(_two_offset_segments(), "D", start_us=0, end_us=1, clock="device")


def test_a_window_may_be_confined_to_one_stream(tmp_path):
    root = _built_root(tmp_path)
    deployments, segments = fetch.read_index(root)
    first = deployments.sort_values("start_utc").iloc[0]
    start_us = int(pd.Timestamp(first["start_utc"]).value // 1000)
    window = fetch.fetch_window(root, first.to_dict(), segments=segments, start_us=start_us,
                                end_us=start_us + 1_000_000, clock="utc", min_block_s=60.0,
                                streams=("accelerometer",))
    assert [set(f["streams"]) for f in window["files"]] == [{"accelerometer"}]


# --- decoding ----------------------------------------------------------------


def test_read_file_returns_counts_as_three_columns_and_events_in_microseconds(tmp_path):
    record = fx.make_record(code="ZZZ_101", t0_us=1_706_004_000_000_000, block_s=2, n_peaks=3)
    path = fx.write_avro_file(tmp_path / "f.avro", record)
    decoded = fetch.read_file(path, streams=("accelerometer", "eda", "systolicPeaks"))
    acc = decoded["streams"]["accelerometer"]
    assert acc["values"].shape == (128, 3) and acc["values"].dtype == np.int64
    assert acc["scale_per_count"] == 16 / 32768
    assert acc["count_range"] == [-32768, 32768]
    assert decoded["imu_params"]["physicalMax"] == 16
    assert decoded["streams"]["eda"]["values"].shape == (8,)
    assert decoded["streams"]["eda"]["count_range"] is None
    assert decoded["streams"]["systolicPeaks"]["n_samples"] == 3
    assert decoded["timezone_offset_s"] == 3600 and decoded["device_model"] == "EMBRACEPLUS"


def test_an_unknown_stream_is_refused(tmp_path):
    with pytest.raises(ValueError, match="unknown EmbracePlus stream"):
        fetch.read_file(tmp_path / "f.avro", streams=("ppg",))


# --- the shapes must actually fit --------------------------------------------


def test_fetch_subject_returns_the_shape_adapt_consumes(tmp_path):
    root = _built_root(tmp_path)
    sessions = fetch.fetch_subject(root, "0000-ZZZ_001", min_block_s=30, progress=False)
    assert [sorted(s) for s in sessions] == [
        ["dataset_acronym", "deployment", "files", "min_block_s", "participant_id", "session_id"]
    ] * 2
    assert [len(s["files"]) for s in sessions] == [3, 2]
    assert all(s["min_block_s"] == 30.0 for s in sessions)
    assert all(s["dataset_acronym"] == "study_eplus" for s in sessions)
    frames, metadata = adapt.adapt_subject(sessions)
    assert sorted(frames) == ["accelerometer", "bvp", "eda"]
    acc = frames["accelerometer"]
    assert list(acc.columns) == ["time", "session_id", "x", "y", "z", "temperature"]
    assert list(frames["eda"].columns) == ["time", "session_id", "eda", "temperature"]
    assert list(frames["bvp"].columns) == ["time", "session_id", "bvp"]
    assert set(acc["session_id"]) == set(metadata["sessions"][i]["DeploymentId"] for i in range(2))
    assert acc["session_id"].str.match(r"^ZZZ_101-001-\d{8}T\d{4}$").all()
    assert metadata["source"] == "study_eplus_EMBRACEPLUS"
    assert metadata["participant_id"] == "0000-ZZZ_001"
    assert all("VisitEvent" not in s for s in metadata["sessions"])


def test_the_floor_is_required_and_a_participant_without_a_deployment_raises(tmp_path):
    root = _built_root(tmp_path)
    with pytest.raises(TypeError, match="min_block_s"):
        fetch.fetch_subject(root, "0000-ZZZ_001", progress=False)
    with pytest.raises(ValueError, match="no usable session"):
        fetch.fetch_subject(root, "nobody", min_block_s=60, progress=False)


def test_a_participant_listed_under_a_code_whose_bands_end_alike_is_refused_before_anything_is_decoded(
        tmp_path, monkeypatch):
    """The index tells a code's bands apart by their serials' last three characters: under a code whose two bands
    share them, whose each session is cannot be told, so everyone listed under it is refused, and the rest read."""
    from riseup.preprocessing.provenance import ParticipantRefused

    root = _built_root(
        tmp_path,
        deployments=[
            {"code": "ZZZ_101", "start_utc": "2024-01-23 10:00:00", "n_files": 1, "seed": 1},
            {"code": "ZZZ_101", "start_utc": "2024-03-01 10:00:00", "n_files": 1, "seed": 2, "device_sn": "Y00001"},
            {"code": "ZZZ_102", "start_utc": "2024-01-23 10:00:00", "n_files": 1, "seed": 3, "device_sn": "X00002"},
        ],
        participants=[
            {"participant_id": "P1", "session_id": "ZZZ_101", "timestamp": "2024-01-23 11:00"},
            {"participant_id": "P2", "session_id": "ZZZ_101", "timestamp": "2024-03-01 11:00"},
            {"participant_id": "P3", "session_id": "ZZZ_102", "timestamp": "2024-01-23 11:00", "device_sn": "002"},
        ],
    )
    decoded = []
    real = fetch.fetch_deployment
    monkeypatch.setattr(fetch, "fetch_deployment", lambda root, row, **kw: decoded.append(row["participant_id"])
                        or real(root, row, **kw))
    for who in ("P1", "P2"):
        with pytest.raises(ParticipantRefused, match="^the participants file lists them under session_id "
                           "ZZZ_101 \\(bands X00001 and Y00001 both end in 001\\)"):
            fetch.fetch_subject(root, who, min_block_s=30, progress=False)
    assert decoded == []
    assert [s["participant_id"] for s in fetch.fetch_subject(root, "P3", min_block_s=30, progress=False)] == ["P3"]


def test_precomputed_index_tables_give_the_same_answer(tmp_path):
    root = _built_root(tmp_path)
    deployments, segments = fetch.read_index(root)
    fast = fetch.fetch_subject(root, "0000-ZZZ_001", min_block_s=30, deployments=deployments,
                               segments=segments, progress=False)
    slow = fetch.fetch_subject(root, "0000-ZZZ_001", min_block_s=30, progress=False)
    assert [s["session_id"] for s in fast] == [s["session_id"] for s in slow]


def test_the_registry_drives_eplus_through_extract_epochs_without_a_special_case(tmp_path):
    from riseup.preprocessing import datasets

    adapter = datasets.get_adapter("eplus")
    assert adapter.fetch is fetch and adapter.adapt is adapt
    assert "eplus" in datasets.DATASET_ADAPTERS
