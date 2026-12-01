"""The I/O half: listing the root and decoding one file. Writes real Avro."""

import builtins
import pathlib

import pandas as pd
import pytest

from riseup.preprocessing.datasets.eplus.materialize import _scan
from riseup.preprocessing.datasets.eplus.materialize._constants import SEGMENT_COLUMNS
from riseup.preprocessing.datasets.eplus.materialize._constants import SEGMENT_DTYPES
from riseup.preprocessing.datasets.eplus.materialize._constants import STREAMS

from . import _fixtures as fx

pytest.importorskip("fastavro", reason="writing the fixture's Avro needs the riseup[eplus] extra")

T0_US = 1_706_007_600_000_000  # 2024-01-23T11:00:00Z


# --- inventory ---------------------------------------------------------------


def test_inventory_parses_the_vendor_layout(tmp_path):
    root = fx.write_root(tmp_path / "EP")
    inv = _scan.inventory(root)
    assert len(inv.files) == 5 and inv.codes == ["ZZZ_101"]
    assert list(inv.files.columns) == _scan.FILE_COLUMNS
    assert inv.files["path"].str.startswith("sourcedata/1/1/participant_data/2024-01-2").all()
    assert inv.files["path"].is_monotonic_increasing
    assert set(inv.files["device_sn"]) == {fx.DEFAULT_DEVICE_SN}
    assert inv.n_bytes == sum(p.stat().st_size for p in (root / "sourcedata").rglob("*.avro"))
    assert inv.stray == [] and inv.biomarker_only_dirs == [] and inv.n_ignored == 0


def test_inventory_opens_no_file(tmp_path, monkeypatch):
    root = fx.write_root(tmp_path / "EP")

    def refuse(*args, **kwargs):
        raise AssertionError("inventory must not open a file")

    monkeypatch.setattr(builtins, "open", refuse)
    monkeypatch.setattr(pathlib.Path, "open", refuse)
    assert len(_scan.inventory(root).files) == 5


def test_inventory_reports_stray_ignored_and_biomarker_only(tmp_path):
    root = fx.write_root(tmp_path / "EP")
    day = root / "sourcedata" / "1" / "1" / "participant_data" / "2024-01-23"
    (day / "ZZZ_101-X00001" / "raw_data" / "v6" / "1-1-ZZZ_101_1706007600.avro.CbcBbdbB").write_bytes(b"x")
    (day / "ZZZ_101-X00001" / "raw_data" / "v6" / "notes.txt").write_bytes(b"x")
    (day / "ZZZ_101-X00001" / "digital_biomarkers" / "aggregated_per_minute").mkdir(parents=True)
    (day / "ZZZ_101-X00001" / "digital_biomarkers" / "aggregated_per_minute" / "x.csv").write_bytes(b"x")
    (day / "ZZZ_109-X00001" / "digital_biomarkers" / "aggregated_per_minute").mkdir(parents=True)
    (day / "ZZZ_109-X00001" / "digital_biomarkers" / "aggregated_per_minute" / "y.csv").write_bytes(b"x")
    (root / "sourcedata" / "1" / "1" / "metadata").mkdir()
    (root / "sourcedata" / "1" / "1" / "metadata" / "1-1-ZZZ_101_metadata.csv").write_bytes(b"x")
    inv = _scan.inventory(root)
    assert len(inv.files) == 5
    assert [p.rsplit("/", 1)[1] for p in inv.stray] == ["1-1-ZZZ_101_1706007600.avro.CbcBbdbB", "notes.txt"]
    assert inv.n_ignored == 3
    assert inv.biomarker_only_dirs == ["2024-01-23/ZZZ_109-X00001"]


def test_a_filename_naming_another_code_is_stray(tmp_path):
    root = fx.write_root(tmp_path / "EP")
    day = root / "sourcedata" / "1" / "1" / "participant_data" / "2024-01-23" / "ZZZ_101-X00001" / "raw_data" / "v6"
    (day / "1-1-ZZZ_102_1706007600.avro").write_bytes(b"x")
    inv = _scan.inventory(root)
    assert len(inv.files) == 5 and len(inv.stray) == 1


def test_a_root_without_sourcedata_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="sourcedata"):
        _scan.inventory(tmp_path)


# --- one file ----------------------------------------------------------------


def test_read_file_segments_reduces_the_record_to_eight_rows(tmp_path):
    record = fx.make_record(code="ZZZ_101", t0_us=T0_US, block_s=60, tz_offset_s=7200, seed=3)
    path = fx.write_avro_file(tmp_path / "f.avro", record)
    rows = _scan.read_file_segments(path)
    assert [r["stream"] for r in rows] == list(STREAMS)
    by = {r["stream"]: r for r in rows}

    acc = by["accelerometer"]
    assert acc["timestamp_start_us"] == T0_US
    assert acc["sampling_frequency_hz"] == pytest.approx(63.99998, abs=1e-5)
    assert acc["n_samples"] == round(60 * 63.99998)
    assert acc["first_us"] == T0_US
    assert acc["last_us"] == T0_US + round((acc["n_samples"] - 1) * 1_000_000 / acc["sampling_frequency_hz"])
    assert acc["scale_per_count"] == pytest.approx(16 / 32768)

    assert by["eda"]["timestamp_start_us"] == T0_US - 376_000
    assert by["steps"]["n_samples"] == 12 and by["steps"]["sampling_frequency_hz"] == pytest.approx(0.2)

    gyro = by["gyroscope"]
    assert gyro["n_samples"] == 0 and gyro["first_us"] is None and gyro["scale_per_count"] is None

    peaks = by["systolicPeaks"]
    expected = record["rawData"]["systolicPeaks"]["peaksTimeNanos"]
    assert peaks["n_samples"] == len(expected) == 5
    assert peaks["first_us"] == min(expected) // 1000 and peaks["last_us"] == max(expected) // 1000
    assert peaks["timestamp_start_us"] is None and peaks["sampling_frequency_hz"] is None
    assert by["tags"]["n_samples"] == 0 and by["tags"]["first_us"] is None

    for row in rows:
        assert row["timezone_offset_s"] == 7200
        assert row["enrollment_code"] == "ZZZ_101" and row["recorded_device_sn"] == fx.DEFAULT_DEVICE_SN
        assert row["schema_version"] == "6.3.4" and row["fw_version"] == "4.24.3"
        assert row["device_model"] == "EMBRACEPLUS"


def test_an_empty_stream_yields_a_row_with_zero_samples(tmp_path):
    record = fx.make_record(code="ZZZ_101", t0_us=T0_US, empty_streams=("eda", "systolicPeaks"))
    rows = {r["stream"]: r for r in _scan.read_file_segments(fx.write_avro_file(tmp_path / "f.avro", record))}
    assert rows["eda"]["n_samples"] == 0 and rows["eda"]["first_us"] is None
    assert rows["eda"]["timestamp_start_us"] == T0_US - 376_000  # the start is still recorded
    assert rows["systolicPeaks"]["n_samples"] == 0


def test_two_records_in_one_file_are_refused(tmp_path):
    import fastavro

    schema = fastavro.parse_schema(fx.AVRO_SCHEMA)
    record = fx.make_record(code="ZZZ_101", t0_us=T0_US)
    with open(tmp_path / "two.avro", "wb") as handle:
        fastavro.writer(handle, schema, [record, record])
    with pytest.raises(ValueError, match="exactly one"):
        _scan.read_file_segments(tmp_path / "two.avro")


# --- a code's part -----------------------------------------------------------


def test_scan_files_returns_typed_segment_rows_in_file_then_stream_order(tmp_path):
    root = fx.write_root(tmp_path / "EP")
    inv = _scan.inventory(root)
    frame = _scan.scan_files(root, inv.files)
    assert list(frame.columns) == SEGMENT_COLUMNS
    assert frame.dtypes.astype(str).to_dict() == SEGMENT_DTYPES
    assert len(frame) == 5 * len(STREAMS)
    assert list(frame["stream"][: len(STREAMS)]) == list(STREAMS)
    assert frame["deployment_id"].isna().all()
    assert (frame["path"].iloc[::8].to_numpy() == inv.files["path"].to_numpy()).all()


def test_scan_code_writes_one_part_and_refuses_another_codes_files(tmp_path):
    root = fx.write_root(tmp_path / "EP")
    inv = _scan.inventory(root)
    part = tmp_path / "parts" / "ZZZ_101.parquet"
    assert _scan.scan_code(root, "ZZZ_101", inv.files, part) == 40
    assert pd.read_parquet(part).shape == (40, len(SEGMENT_COLUMNS))
    with pytest.raises(ValueError, match="another code"):
        _scan.scan_code(root, "ZZZ_102", inv.files, tmp_path / "parts" / "ZZZ_102.parquet")
