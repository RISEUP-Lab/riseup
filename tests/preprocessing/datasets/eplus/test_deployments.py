"""The deployment cut -- pure, no fixture files, no ``fastavro``."""

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing.datasets.eplus.materialize import _deployments as dep
from riseup.preprocessing.datasets.eplus.materialize._constants import DEPLOYMENT_COLUMNS
from riseup.preprocessing.datasets.eplus.materialize._constants import SEGMENT_DTYPES

T0 = 1_700_000_000_000_000  # 2023-11-14T22:13:20Z, in microseconds
US = 1_000_000


def _segments(files: list[dict]) -> pd.DataFrame:
    """Segment rows for hand-specified files.

    Each file: ``code``, ``sn``, ``start_us``, ``block_s`` and optionally
    ``tz`` and ``peak_last_us`` (a systolicPeaks event beyond the block) or
    ``no_regular`` (every regular stream empty).
    """
    rows = []
    for i, f in enumerate(files):
        base = {
            "path": f"sourcedata/1/1/participant_data/d/{f['code']}-{f['sn']}/raw_data/v6/1-1-{f['code']}_{f['start_us'] // US}.avro",
            "n_bytes": 1000 + i,
            "site": "1",
            "study": "1",
            "date_dir": "d",
            "code": f["code"],
            "device_sn": f["sn"],
            "file_start_unix_s": f["start_us"] // US,
            "timezone_offset_s": f.get("tz", 3600),
            "enrollment_code": f["code"],
            "recorded_device_sn": f["sn"],
            "device_model": "EMBRACEPLUS",
            "schema_version": "6.3.4",
            "fw_version": "4.24.3",
            "hw_version": "6.0.2",
            "algo_version": "9.0.2",
            "scale_per_count": None,
            "deployment_id": None,
        }
        n = 0 if f.get("no_regular") else int(f["block_s"] * 64)
        last = f["start_us"] + int(round((n - 1) * US / 64)) if n else None
        rows.append({**base, "stream": "accelerometer", "timestamp_start_us": f["start_us"],
                     "sampling_frequency_hz": 64.0, "n_samples": n,
                     "first_us": f["start_us"] if n else None, "last_us": last})
        peak_last = f.get("peak_last_us")
        rows.append({**base, "stream": "systolicPeaks", "timestamp_start_us": None,
                     "sampling_frequency_hz": None, "n_samples": 1 if peak_last else 0,
                     "first_us": peak_last, "last_us": peak_last})
    return pd.DataFrame(rows, columns=list(SEGMENT_DTYPES)).astype(SEGMENT_DTYPES)


def test_deployment_id_is_code_suffix_and_utc_minute():
    assert dep.deployment_id("ZZZ_521", "X00002", 1_704_099_641_000_000) == "ZZZ_521-002-20240101T0900"


def test_contiguous_files_form_one_deployment_and_a_wide_gap_cuts():
    files = [
        {"code": "A", "sn": "X00001", "start_us": T0, "block_s": 1800},
        {"code": "A", "sn": "X00001", "start_us": T0 + 1800 * US, "block_s": 1800},
        {"code": "A", "sn": "X00001", "start_us": T0 + 3600 * US + 5 * 3600 * US, "block_s": 1800},
    ]
    seg = _segments(files)
    _, six = dep.cut_deployments(seg, gap_hours=6)
    assert len(six) == 1 and six.loc[0, "n_files"] == 3
    _, four = dep.cut_deployments(seg, gap_hours=4)
    assert len(four) == 2
    assert list(four["n_files"]) == [2, 1]
    # The gap is measured from the previous file's LAST sample, not its start.
    assert four.loc[1, "gap_before_h"] == pytest.approx(5.0 + 1 / 64 / 3600, abs=1e-6)
    assert np.isnan(four.loc[0, "gap_before_h"])


def test_a_gap_exactly_at_the_threshold_does_not_cut():
    files = [
        {"code": "A", "sn": "X00001", "start_us": T0, "block_s": 60},
        {"code": "A", "sn": "X00001", "start_us": T0 + 59 * US + int(round(63 * US / 64)) + 6 * 3600 * US, "block_s": 60},
    ]
    # last sample of file 1 = T0 + (3840-1)/64 s; file 2 starts exactly 6 h after it.
    _, table = dep.cut_deployments(_segments(files), gap_hours=6)
    assert len(table) == 1


def test_a_second_serial_is_a_second_deployment_even_when_contiguous():
    files = [
        {"code": "A", "sn": "X00001", "start_us": T0, "block_s": 60},
        {"code": "A", "sn": "X00003", "start_us": T0 + 60 * US, "block_s": 60},
    ]
    _, table = dep.cut_deployments(_segments(files), gap_hours=6)
    assert list(table["device_sn_suffix"]) == ["003", "001"] or list(table["device_sn_suffix"]) == ["001", "003"]
    assert table["gap_before_h"].isna().all()


def test_every_segment_row_receives_its_deployment_id():
    files = [
        {"code": "A", "sn": "X00001", "start_us": T0, "block_s": 60},
        {"code": "A", "sn": "X00001", "start_us": T0 + 10 * 3600 * US, "block_s": 60},
    ]
    seg, table = dep.cut_deployments(_segments(files), gap_hours=6)
    assert seg["deployment_id"].notna().all()
    assert set(seg["deployment_id"]) == set(table["deployment_id"])
    assert seg.groupby("deployment_id").size().to_dict() == {d: 2 for d in table["deployment_id"]}


def test_event_streams_do_not_extend_the_span():
    # A device on a desk still reports "systolic peaks"; they are not evidence
    # of recording, so a peak after the last accelerometer sample is ignored.
    files = [{"code": "A", "sn": "X00001", "start_us": T0, "block_s": 60, "peak_last_us": T0 + 3 * 3600 * US}]
    _, table = dep.cut_deployments(_segments(files), gap_hours=6)
    assert table.loc[0, "duration_h"] == pytest.approx((3840 - 1) / 64 / 3600)


def test_a_file_with_no_regular_samples_is_placed_at_its_filename_time():
    files = [{"code": "A", "sn": "X00001", "start_us": T0, "block_s": 60, "no_regular": True}]
    seg, table = dep.cut_deployments(_segments(files), gap_hours=6)
    assert len(table) == 1 and table.loc[0, "n_files"] == 1
    assert table.loc[0, "duration_h"] == 0.0
    assert table.loc[0, "start_utc"] == pd.Timestamp(T0, unit="us", tz="UTC")


def test_timezone_offsets_are_collected_per_deployment():
    files = [
        {"code": "A", "sn": "X00001", "start_us": T0, "block_s": 60, "tz": 3600},
        {"code": "A", "sn": "X00001", "start_us": T0 + 60 * US, "block_s": 60, "tz": 7200},
        {"code": "A", "sn": "X00001", "start_us": T0 + 120 * US, "block_s": 60, "tz": 3600},
    ]
    _, table = dep.cut_deployments(_segments(files), gap_hours=6)
    assert table.loc[0, "timezone_offsets_s"] == "3600;7200"
    assert table.loc[0, "n_timezone_offsets"] == 2


def test_two_deployments_in_one_minute_collide_and_are_refused():
    files = [
        {"code": "A", "sn": "X00001", "start_us": T0, "block_s": 1},
        {"code": "A", "sn": "X00001", "start_us": T0 + 30 * US, "block_s": 1},
    ]
    with pytest.raises(ValueError, match="collide"):
        dep.cut_deployments(_segments(files), gap_hours=1 / 3600)  # 1 s threshold


def test_output_has_the_declared_columns_and_types():
    files = [{"code": "A", "sn": "X00001", "start_us": T0, "block_s": 60}]
    _, table = dep.cut_deployments(_segments(files), gap_hours=6)
    assert list(table.columns) == DEPLOYMENT_COLUMNS
    assert str(table["start_utc"].dtype) == "datetime64[us, UTC]"
    assert table["participant_id"].isna().all() and table["reconciliation"].isna().all()


def test_empty_input_yields_empty_tables():
    seg, table = dep.cut_deployments(_segments([]), gap_hours=6)
    assert seg.empty and table.empty and list(table.columns) == DEPLOYMENT_COLUMNS


@pytest.mark.parametrize("bad", [0, -1])
def test_a_non_positive_threshold_is_refused(bad):
    with pytest.raises(ValueError, match="gap_hours"):
        dep.cut_deployments(_segments([]), gap_hours=bad)
