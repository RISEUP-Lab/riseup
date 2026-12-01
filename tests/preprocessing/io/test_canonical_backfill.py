"""Backfilling a canonical column that post-dates a store.

Why this exists: a canonical column can be added to ``schema.py`` after a store
was written. On a vendor path such columns may all be null, so a rebuild would
reproduce every existing value and add columns of nothing -- for hours of
cache-to-store work at cohort scale. The migration under test rewrites only the
store.

The property that justifies it, and the first test below:

    A patched shard is **byte-identical** to the shard a rebuild would have
    written.

That byte-identity is what makes the migration a substitute for a rebuild
rather than an approximation of one. Everything else here defends the
three restrictions that keep it safe: it may only add a column the schema
declares, only one absent from the file, and only one whose declared dtype has
a truthful null.
"""

import pandas as pd
import pyarrow.fs
import pyarrow.parquet as pq
import pytest

from riseup.preprocessing import schema
from riseup.preprocessing.io import canonical

from .test_canonical import _all_tables, _epochs, _store


def _cohort(pids):
    per_pid = [_all_tables(pid=pid) for pid in pids]
    return {
        name: pd.concat([tables[name] for tables in per_pid], ignore_index=True)
        for name in canonical.COMPUTED_TABLES
    }


NEW_COLUMNS = [
    "temp_avg",
    "eda_scl_mean",
    "eda_valid_fraction",
    "eda_scr_count",
    "eda_scr_amplitude_sum",
    "bvp_quality_mean",
]


def _store_missing(tmp_path, columns, *, persons_per_shard=None, fmt="parquet", pids=(1,)):
    """A store written as if ``columns`` had not been in the schema yet.

    Writes a conformant store, then strips the columns back out of the data
    files -- which is exactly the shape a store written before a schema
    addition has, and closer to the real thing than fabricating one would be.
    """
    tmp_path.mkdir(parents=True, exist_ok=True)
    root = _store(tmp_path, fmt=fmt)
    tables = _cohort(pids)
    if persons_per_shard is None:
        canonical.write_canonical_tables(tables, root)
    else:
        canonical.write_canonical_tables(tables, root, persons_per_shard=persons_per_shard)

    for path in (root / "wearables" / "epochs").rglob(f"*.{fmt}"):
        if path.stem == canonical.SHARD_INDEX_STEM:
            continue
        frame = pd.read_parquet(path)
        frame.drop(columns=[c for c in columns if c in frame.columns]).to_parquet(
            path, compression="zstd", index=False
        )
    return root


def _epoch_files(root, fmt="parquet"):
    directory = root / "wearables" / "epochs"
    return sorted(
        p for p in directory.rglob(f"*.{fmt}") if p.stem != canonical.SHARD_INDEX_STEM
    )


# --- the equivalence that justifies the whole design ------------------------


def test_a_patched_shard_is_byte_identical_to_a_rebuilt_one(tmp_path):
    stale = _store_missing(tmp_path / "stale", NEW_COLUMNS)
    (tmp_path / "rebuilt").mkdir(parents=True, exist_ok=True)
    rebuilt = _store(tmp_path / "rebuilt")
    canonical.write_canonical_tables(_all_tables(), rebuilt)

    for gap in canonical.plan_column_backfill(stale, "epochs", epoch_length_s=60):
        canonical.backfill_declared_columns(stale, gap)

    patched_bytes = _epoch_files(stale)[0].read_bytes()
    rebuilt_bytes = _epoch_files(rebuilt)[0].read_bytes()
    assert patched_bytes == rebuilt_bytes


def test_a_patched_sharded_store_is_byte_identical_to_a_rebuilt_one(tmp_path):
    pids = (1, 2, 3)
    stale = _store_missing(tmp_path / "stale", NEW_COLUMNS, persons_per_shard=1, pids=pids)
    (tmp_path / "rebuilt").mkdir(parents=True, exist_ok=True)
    rebuilt = _store(tmp_path / "rebuilt")
    canonical.write_canonical_tables(_cohort(pids), rebuilt, persons_per_shard=1)

    for gap in canonical.plan_column_backfill(stale, "epochs", epoch_length_s=60):
        canonical.backfill_declared_columns(stale, gap)

    for patched, original in zip(_epoch_files(stale), _epoch_files(rebuilt), strict=True):
        assert patched.name == original.name
        assert patched.read_bytes() == original.read_bytes()


def test_the_patched_store_reads_back_conformant(tmp_path):
    root = _store_missing(tmp_path, NEW_COLUMNS)
    with pytest.raises(schema.SchemaError):
        canonical.read_canonical_tables(root, tables=["epochs"], validate=True)

    for gap in canonical.plan_column_backfill(root, "epochs", epoch_length_s=60):
        canonical.backfill_declared_columns(root, gap)

    back = canonical.read_canonical_tables(root, tables=["epochs"], validate=True)["epochs"]
    pd.testing.assert_frame_equal(back, _epochs())


# --- planning is footer-only, and idempotent --------------------------------


def test_planning_names_the_missing_columns_in_declared_order(tmp_path):
    root = _store_missing(tmp_path, NEW_COLUMNS)
    gaps = canonical.plan_column_backfill(root, "epochs", epoch_length_s=60)
    assert len(gaps) == 1
    assert list(gaps[0].missing) == [c for c in schema.EPOCH_COLUMNS if c in NEW_COLUMNS]
    assert gaps[0].n_rows == 5
    assert gaps[0].n_bytes > 0


def test_a_conformant_store_plans_no_work(tmp_path):
    root = _store(tmp_path)
    canonical.write_canonical_tables(_all_tables(), root)
    for table in canonical.CANONICAL_TABLES:
        length = 60 if table in canonical.PER_RESOLUTION_TABLES else None
        assert canonical.plan_column_backfill(root, table, epoch_length_s=length) == []


def test_the_migration_is_idempotent(tmp_path):
    root = _store_missing(tmp_path, NEW_COLUMNS)
    for gap in canonical.plan_column_backfill(root, "epochs", epoch_length_s=60):
        canonical.backfill_declared_columns(root, gap)
    after = _epoch_files(root)[0].read_bytes()

    # A second pass plans nothing, so nothing is rewritten.
    assert canonical.plan_column_backfill(root, "epochs", epoch_length_s=60) == []
    assert _epoch_files(root)[0].read_bytes() == after


def test_a_stale_plan_cannot_cause_a_second_write(tmp_path):
    # `missing` is re-derived from the frame actually read, so replaying a plan
    # against an already-patched file is a no-op rather than a corruption.
    root = _store_missing(tmp_path, NEW_COLUMNS)
    (gap,) = canonical.plan_column_backfill(root, "epochs", epoch_length_s=60)
    canonical.backfill_declared_columns(root, gap)
    first = _epoch_files(root)[0].read_bytes()
    canonical.backfill_declared_columns(root, gap)
    assert _epoch_files(root)[0].read_bytes() == first


def test_shards_restricts_the_plan(tmp_path):
    root = _store_missing(tmp_path, NEW_COLUMNS, persons_per_shard=1, pids=(1, 2, 3))
    everything = canonical.plan_column_backfill(root, "epochs", epoch_length_s=60)
    assert len(everything) > 1
    one = canonical.plan_column_backfill(root, "epochs", epoch_length_s=60, shards=[0])
    assert [gap.shard_idx for gap in one] == [0]


def test_orphan_shards_are_not_patched(tmp_path):
    # `_read_sharded`'s rule, applied to the migration: a shard the index does
    # not name is not part of the table, so spending bytes on it is waste.
    root = _store_missing(tmp_path, NEW_COLUMNS, persons_per_shard=5, pids=(1, 2, 3))
    directory = root / "wearables" / "epochs" / "epoch_60s"
    orphan = directory / "shard_00009.parquet"
    orphan.write_bytes((directory / "shard_00000.parquet").read_bytes())

    planned = {gap.name for gap in canonical.plan_column_backfill(
        root, "epochs", epoch_length_s=60
    )}
    assert orphan.name not in planned


# --- the restrictions that keep it safe -------------------------------------


def test_a_column_the_schema_does_not_declare_is_never_added(tmp_path):
    root = _store_missing(tmp_path, NEW_COLUMNS)
    for gap in canonical.plan_column_backfill(root, "epochs", epoch_length_s=60):
        assert set(gap.missing) <= set(schema.EPOCH_DTYPES)
        canonical.backfill_declared_columns(root, gap)
    assert set(pd.read_parquet(_epoch_files(root)[0]).columns) == set(schema.EPOCH_COLUMNS)


def test_an_existing_value_is_never_overwritten(tmp_path):
    # Only columns ABSENT from the file are added, so a store that already
    # carries a real temp_avg keeps it.
    root = _store(tmp_path)
    tables = _all_tables()
    tables["epochs"]["temp_avg"] = [21.3, 21.4, 21.5, 21.6, 21.7]
    canonical.write_canonical_tables(tables, root)
    path = _epoch_files(root)[0]
    frame = pd.read_parquet(path)
    frame.drop(columns=["eda_scl_mean"]).to_parquet(path, compression="zstd", index=False)

    (gap,) = canonical.plan_column_backfill(root, "epochs", epoch_length_s=60)
    assert gap.missing == ("eda_scl_mean",)
    canonical.backfill_declared_columns(root, gap)

    back = canonical.read_canonical_tables(root, tables=["epochs"])["epochs"]
    assert back["temp_avg"].tolist() == [21.3, 21.4, 21.5, 21.6, 21.7]


@pytest.mark.parametrize("column", ["epoch_length_s", "source"])
def test_a_column_that_must_not_be_null_is_refused_rather_than_filled(tmp_path, column):
    # epoch_length_s is a non-nullable dtype; source is a nullable dtype the
    # gate requires populated. Neither has a truthful null, so a file missing
    # one is corrupt -- and saying so is the whole point of the schema.
    root = _store_missing(tmp_path, [column])
    with pytest.raises(schema.SchemaError, match="may not be backfilled"):
        canonical.plan_column_backfill(root, "epochs", epoch_length_s=60)


def test_the_refusal_does_not_leave_a_partly_patched_store(tmp_path):
    root = _store_missing(tmp_path, NEW_COLUMNS + ["source"])
    before = _epoch_files(root)[0].read_bytes()
    with pytest.raises(schema.SchemaError):
        canonical.plan_column_backfill(root, "epochs", epoch_length_s=60)
    assert _epoch_files(root)[0].read_bytes() == before


def test_a_frame_failing_the_gate_writes_nothing(tmp_path):
    root = _store_missing(tmp_path, NEW_COLUMNS)
    (gap,) = canonical.plan_column_backfill(root, "epochs", epoch_length_s=60)
    path = _epoch_files(root)[0]

    # Break the uniqueness key underneath the plan.
    frame = pd.read_parquet(path)
    frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    frame.to_parquet(path, compression="zstd", index=False)
    broken = path.read_bytes()

    with pytest.raises(schema.SchemaError):
        canonical.backfill_declared_columns(root, gap)
    assert path.read_bytes() == broken


def test_a_text_store_is_refused_rather_than_rewritten(tmp_path):
    root = _store(tmp_path, fmt="csv")
    canonical.write_canonical_tables(_all_tables(), root)
    with pytest.raises(NotImplementedError, match="rebuild"):
        canonical.plan_column_backfill(root, "epochs", epoch_length_s=60)


def test_dataset_specific_extra_columns_keep_their_place(tmp_path):
    # AoU's intervals table carries sleep_type/minute_awake beyond the schema.
    # The migration reorders to declared order and leaves the extras after,
    # which is where the adapter puts them.
    root = _store(tmp_path)
    tables = _all_tables()
    tables["intervals"]["minute_awake"] = 30.0
    canonical.write_canonical_tables(tables, root)
    path = root / "wearables" / "intervals.parquet"
    frame = pd.read_parquet(path)
    frame.drop(columns=["midpoint"]).to_parquet(path, compression="zstd", index=False)

    (gap,) = canonical.plan_column_backfill(root, "intervals")
    canonical.backfill_declared_columns(root, gap)

    columns = list(pd.read_parquet(path).columns)
    assert columns == schema.SLEEP_EPISODE_COLUMNS + ["minute_awake"]


# --- planning does not read the data ----------------------------------------


def test_planning_opens_no_column_chunk(tmp_path, monkeypatch):
    # The byte-volume claim the whole migration rests on:
    # a plan over a cohort store must cost footers, not the store.
    # The tiny shard index IS read -- it is the authority on which shards
    # belong to the table. What must never be opened is a shard's column data.
    root = _store_missing(tmp_path, NEW_COLUMNS, persons_per_shard=1, pids=(1, 2, 3))
    real_read_table, real_read_parquet = pq.read_table, pd.read_parquet

    def _guard(real):
        def wrapped(source, *args, **kwargs):
            if "shard_" in str(source):
                raise AssertionError(f"plan_column_backfill read column data: {source}")
            return real(source, *args, **kwargs)

        return wrapped

    monkeypatch.setattr(pq, "read_table", _guard(real_read_table))
    monkeypatch.setattr(pd, "read_parquet", _guard(real_read_parquet))
    assert len(canonical.plan_column_backfill(root, "epochs", epoch_length_s=60)) == 3


# --- over a filesystem ------------------------------------------------------


def test_backfilling_over_a_remote_filesystem(tmp_path):
    # A LocalFileSystem stands in for GcsFileSystem: same pyarrow.fs interface,
    # and it is the branch the Workbench takes. There is no temporary file on
    # this path -- an object store's write is atomic on its own.
    root = _store_missing(tmp_path, NEW_COLUMNS, persons_per_shard=1, pids=(1, 2, 3))
    filesystem = pyarrow.fs.LocalFileSystem()

    gaps = canonical.plan_column_backfill(
        str(root), "epochs", epoch_length_s=60, filesystem=filesystem
    )
    assert gaps
    for gap in gaps:
        canonical.backfill_declared_columns(str(root), gap, filesystem=filesystem)

    back = canonical.read_canonical_tables(
        str(root), tables=["epochs"], validate=True, filesystem=filesystem
    )["epochs"]
    assert list(back.columns) == schema.EPOCH_COLUMNS


def test_a_stray_non_shard_file_does_not_break_the_plan(tmp_path):
    """`_table_files` skips a `shard_notes.parquet`, as `_present_shards` and
    `_read_sharded` do via `shard_idx_of_name`: parsing shard names inline
    raised `ValueError: invalid literal for int()` on it."""
    root = _store_missing(tmp_path, NEW_COLUMNS[:1], persons_per_shard=1, pids=(1, 2))
    sharded = next(p for p in (root / "wearables" / "epochs").iterdir() if p.is_dir())
    pd.DataFrame({"a": [1]}).to_parquet(sharded / "shard_notes.parquet")

    gaps = canonical.plan_column_backfill(root, "epochs", epoch_length_s=60)

    assert sorted(gap.shard_idx for gap in gaps) == [0, 1]
    assert all(gap.name.startswith("shard_0") for gap in gaps)
