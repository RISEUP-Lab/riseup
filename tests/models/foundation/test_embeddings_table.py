"""The embeddings table's contract (models/schema.py) and its parts in a run directory (models/io/runs.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from riseup.models import schema
from riseup.models.io import runs


def _table(n: int = 3, d: int = 4) -> pd.DataFrame:
    starts = pd.date_range("2025-01-01", periods=n, freq="7D")
    key = pd.DataFrame({
        "participant_id": pd.array([f"sub-{i}" for i in range(n)], dtype="string"),
        "window_start": starts,
        "window_end": starts + np.timedelta64(7, "D"),
    })
    vectors = pd.DataFrame(np.arange(n * d, dtype=np.float32).reshape(n, d),
                           columns=schema.embedding_columns(d))
    return pd.concat([key, vectors], axis=1)


def test_a_conformant_table_passes_with_or_without_a_declared_width():
    schema.assert_embeddings(_table())
    schema.assert_embeddings(_table(), d=4)
    schema.assert_embeddings(schema.empty_embeddings(4), d=4)


def test_embedding_is_an_output_kind_no_metric_applies_to():
    assert "embedding" in schema.OUTPUT_KINDS
    assert schema.metrics_apply_to("embedding") == frozenset()


@pytest.mark.parametrize(
    "change, match",
    [
        (lambda t: t.drop(columns="emb_2"), "missing column|out of order"),
        (lambda t: t.astype({"emb_0": "float64"}), "dtype"),
        (lambda t: t.assign(emb_1=np.float32(np.nan)), "non-finite"),
        (lambda t: pd.concat([t, t.iloc[:1]], ignore_index=True), "duplicate"),
        (lambda t: t.assign(window_end=t["window_start"]), "ends at or before"),
        (lambda t: t.assign(participant_id=pd.array(["a/b"] * len(t), dtype="string")), "do not match"),
    ],
)
def test_a_malformed_table_is_refused(change, match):
    with pytest.raises(schema.SchemaError, match=match):
        schema.assert_embeddings(change(_table()), d=4)


def test_a_table_of_another_width_than_declared_is_refused():
    with pytest.raises(schema.SchemaError):
        schema.assert_embeddings(_table(d=3), d=4)


def _complete(tmp_path, run_id, n_parts, d=4):
    runs.write_manifest(runs.run_dir(tmp_path, run_id), {
        "status": "complete", "output_kind": "embedding", "d": d, "n_parts": n_parts,
    })


def test_parts_round_trip_and_concatenate_in_order(tmp_path):
    run_id = "predict-" + "a" * 16
    first, second = _table(3), _table(5).iloc[3:].reset_index(drop=True)
    runs.write_embeddings_part(tmp_path, run_id, 0, first, d=4)
    runs.write_embeddings_part(tmp_path, run_id, 1, second, d=4)
    _complete(tmp_path, run_id, 2)
    assert runs.list_embedding_parts(tmp_path, run_id) == [0, 1]
    table = runs.read_embeddings(tmp_path, run_id)
    assert len(table) == 5 and table["emb_0"].dtype == np.float32
    pd.testing.assert_frame_equal(table.iloc[:3], first)
    only = runs.read_embeddings(tmp_path, run_id, participants={"sub-4"})
    assert only["participant_id"].tolist() == ["sub-4"]


def test_a_part_is_validated_before_a_byte_is_written(tmp_path):
    run_id = "predict-" + "b" * 16
    with pytest.raises(schema.SchemaError):
        runs.write_embeddings_part(tmp_path, run_id, 0, _table(d=3), d=4)
    assert runs.list_embedding_parts(tmp_path, run_id) == []


def test_an_incomplete_run_or_a_missing_part_is_never_read_as_a_smaller_table(tmp_path):
    run_id = "predict-" + "c" * 16
    runs.write_embeddings_part(tmp_path, run_id, 0, _table(), d=4)
    runs.write_manifest(runs.run_dir(tmp_path, run_id), {"status": "running", "output_kind": "embedding"})
    with pytest.raises(ValueError, match="not a complete embedding run"):
        runs.read_embeddings(tmp_path, run_id)
    _complete(tmp_path, run_id, 2)
    with pytest.raises(ValueError, match="missing"):
        runs.read_embeddings(tmp_path, run_id)


def _wide(n: int, d: int, *, seed: int = 0) -> pd.DataFrame:
    """``n`` windows of ``d`` numbers that never repeat, as a foundation model's vectors are."""
    starts = pd.date_range("2025-01-01", periods=n, freq="D")
    key = pd.DataFrame({
        "participant_id": pd.array([f"sub-{i % 50:03d}" for i in range(n)], dtype="string"),
        "window_start": starts,
        "window_end": starts + np.timedelta64(7, "D"),
    })
    vectors = np.random.default_rng(seed).standard_normal((n, d)).astype(np.float32)
    return pd.concat([key, pd.DataFrame(vectors, columns=schema.embedding_columns(d))], axis=1)


@pytest.mark.parametrize("d", [512, 1536])  # MantisV2's and Chronos-2's widths on two channels
def test_a_part_is_written_at_about_its_price(tmp_path, d):
    from riseup.models.foundation import cache

    run_id = "predict-" + "d" * 16
    n = cache.PART_UNITS  # a whole part: each column's fixed overhead is a larger share of a smaller one
    path = runs.write_embeddings_part(tmp_path, run_id, 0, _wide(n, d), d=d)
    written = path.stat().st_size
    assert abs(written / cache.price(n, d) - 1) < 0.05, (written, cache.price(n, d))


def test_only_the_key_is_dictionary_encoded_and_a_part_reads_back_as_written(tmp_path):
    import pyarrow.parquet as pq

    run_id = "predict-" + "e" * 16
    table = _wide(300, 8)
    path = runs.write_embeddings_part(tmp_path, run_id, 0, table, d=8)
    row_group = pq.ParquetFile(path).metadata.row_group(0)
    encoded = {row_group.column(i).path_in_schema: "RLE_DICTIONARY" in row_group.column(i).encodings
               for i in range(row_group.num_columns)}
    assert encoded["participant_id"] and not any(v for k, v in encoded.items() if k.startswith("emb_"))
    _complete(tmp_path, run_id, 1, d=8)
    pd.testing.assert_frame_equal(runs.read_embeddings(tmp_path, run_id), table)


def test_a_part_written_with_parquets_default_encoding_still_reads(tmp_path):
    # A run computed before the key alone was dictionary-encoded, and resumed after: one part each way.
    run_id = "predict-" + "f" * 16
    table = _wide(200, 8)
    first, second = table.iloc[:120].reset_index(drop=True), table.iloc[120:].reset_index(drop=True)
    directory = runs.run_dir(tmp_path, run_id) / runs.EMBEDDINGS_DIRNAME
    directory.mkdir(parents=True)
    first.to_parquet(directory / "part-00000.parquet", index=False)  # every column dictionary-encoded
    runs.write_embeddings_part(tmp_path, run_id, 1, second, d=8)
    _complete(tmp_path, run_id, 2, d=8)
    pd.testing.assert_frame_equal(runs.read_embeddings(tmp_path, run_id), table)
