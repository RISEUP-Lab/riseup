"""``io/canonical.cohort_participants`` -- who a store holds, without reading it.

The DL reader and ``run_windowing.py`` both ask this question, and both get
their answer from this one definition. These tests pin the property both
consumers rely on -- no epoch row is read.
"""

import json

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing import schema
from riseup.preprocessing.io import canonical


def _epochs(pid: str, n_hours: int = 48) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "participant_id": pid,
            "session_id": pd.NA,
            "timestamp": pd.date_range("2026-01-01", periods=n_hours, freq="h"),
            "epoch_length_s": 3600,
            "enmo": np.nan, "mad": np.nan, "steps": 1.0, "hr_avg": 60.0, "temp_avg": np.nan,
            "eda_scl_mean": np.nan, "eda_valid_fraction": np.nan, "eda_scr_count": np.nan,
            "eda_scr_amplitude_sum": np.nan, "bvp_quality_mean": np.nan,
            "n_valid_minutes": 60, "wear_flag": True, "sleep_stage": pd.NA, "source": "test",
        }
    )
    return frame[schema.EPOCH_COLUMNS].astype(schema.EPOCH_DTYPES)


def _root(tmp_path, fmt="parquet"):
    (tmp_path / "dataset_description.json").write_text(json.dumps({"TabularFileFormat": fmt}), encoding="utf-8", newline="\n")
    return pd.concat([_epochs(f"sub-00{i}") for i in (3, 1, 2)], ignore_index=True)


def test_a_sharded_store_answers_from_its_index(tmp_path):
    epochs = _root(tmp_path)
    canonical.write_canonical_tables({"epochs": epochs}, tmp_path, persons_per_shard=2)
    got = canonical.cohort_participants(tmp_path, "epochs", epoch_length_s=3600)
    expected = canonical.read_shard_index(tmp_path, "epochs", epoch_length_s=3600)
    pd.testing.assert_frame_equal(got, expected)
    assert got["shard_idx"].tolist() == [0, 0, 1]


@pytest.mark.parametrize("fmt", canonical.SUPPORTED_FORMATS)
def test_a_single_file_store_is_one_shard_of_everyone(tmp_path, fmt):
    epochs = _root(tmp_path, fmt)
    canonical.write_canonical_tables({"epochs": epochs}, tmp_path)
    got = canonical.cohort_participants(tmp_path, "epochs", epoch_length_s=3600)
    assert got["participant_id"].tolist() == ["sub-001", "sub-002", "sub-003"]
    assert got["shard_idx"].tolist() == [0, 0, 0]
    assert str(got["participant_id"].dtype) == schema.ID_DTYPE
    assert str(got["shard_idx"].dtype) == "int64"


def test_a_single_file_store_is_never_read_as_a_table(tmp_path, monkeypatch):
    """Pinned on the one definition: the expensive call must be
    unreachable. One column of the one file is the most this may cost."""
    epochs = _root(tmp_path)
    canonical.write_canonical_tables({"epochs": epochs}, tmp_path)

    def _refuse(*args, **kwargs):
        raise AssertionError("cohort_participants materialised the whole table")

    monkeypatch.setattr(canonical, "read_canonical_tables", _refuse)
    monkeypatch.setattr(canonical, "_read_frame", _refuse)
    monkeypatch.setattr(pd, "read_parquet", _refuse)
    got = canonical.cohort_participants(tmp_path, "epochs", epoch_length_s=3600)
    assert len(got) == 3


def test_a_table_in_neither_layout_is_a_missing_file_not_an_empty_cohort(tmp_path):
    _root(tmp_path)
    with pytest.raises(FileNotFoundError, match="neither"):
        canonical.cohort_participants(tmp_path, "epochs", epoch_length_s=3600)
