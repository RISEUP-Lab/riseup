"""The coverage table in the canonical store.

Derived by every writer from the epochs it writes, never supplied; single-file and sharded, in
every tabular format; brought forward on a store written before it existed.
"""

import json

import pandas as pd
import pytest

from riseup.preprocessing import schema
from riseup.preprocessing.io import batch_run, canonical
from riseup.preprocessing.tables import coverage

from .test_canonical import _all_tables, _epochs, _store
from .test_canonical_filesystem import _remote_store, memory_fs  # noqa: F401 -- a fixture

PIDS = [1, 2, 3, 4, 5]


def _cohort(length=60):
    """Five participants, a day and a half each from midnight, so some days are complete."""
    n = (36 * 3600) // length
    return {
        "epochs": pd.concat([_epochs(n=n, pid=p, length=length) for p in PIDS], ignore_index=True),
        "intervals": pd.concat([_all_tables(pid=p)["intervals"] for p in PIDS], ignore_index=True),
        "daily": pd.concat([_all_tables(pid=p)["daily"] for p in PIDS], ignore_index=True),
    }


def _expected(tables, length=60):
    return coverage.build_coverage_table(tables["epochs"], length)


def _read_coverage(root, length=60, **kwargs):
    return canonical.read_canonical_tables(root, tables=["coverage"], epoch_length_s=length, **kwargs)["coverage"]


# --- the writers derive it ------------------------------------------------------


@pytest.mark.parametrize("fmt", ["parquet", "csv", "tsv"])
@pytest.mark.parametrize("persons_per_shard", [None, 2])
def test_every_layout_and_format_round_trips(tmp_path, fmt, persons_per_shard):
    """Single file or shard directory, parquet or text: the coverage read back is the
    coverage of the epochs written, timestamps included."""
    root = _store(tmp_path, fmt)
    tables = _cohort()
    written = canonical.write_canonical_tables(tables, root, persons_per_shard=persons_per_shard)
    suffix = "" if persons_per_shard else f".{fmt}"
    assert written["coverage"].as_posix().endswith(f"wearables/coverage/coverage_60s{suffix}")
    back = _read_coverage(root, validate=True, require_complete=True)
    pd.testing.assert_frame_equal(back, _expected(tables))


def test_a_sharded_coverage_table_shares_the_epochs_index(tmp_path):
    """Shard n of coverage holds the participants of shard n of epochs."""
    root = _store(tmp_path)
    canonical.write_canonical_tables(_cohort(), root, persons_per_shard=2)
    epochs_index = canonical.read_shard_index(root, "epochs", epoch_length_s=60)
    coverage_index = canonical.read_shard_index(root, "coverage", epoch_length_s=60)
    pd.testing.assert_frame_equal(epochs_index, coverage_index)
    assert canonical.canonical_table_state(root, "coverage", epoch_length_s=60) == canonical.STATE_COMPLETE


def test_batched_writing_finalizes_and_coalesces_coverage_like_any_table(tmp_path):
    """The batch writer, then finalize and coalesce: byte-identical to a whole-cohort write."""
    tables = _cohort()
    (tmp_path / "whole").mkdir()
    (tmp_path / "batched").mkdir()
    whole = _store(tmp_path / "whole")
    canonical.write_canonical_tables(tables, whole)

    batched = _store(tmp_path / "batched")
    plan = canonical.plan_shards(tables["epochs"]["participant_id"], persons_per_shard=2)
    for shard_idx in sorted(plan["shard_idx"].unique()):
        members = canonical._shard_members(plan, shard_idx)
        batch = {name: frame[frame["participant_id"].isin(members)] for name, frame in tables.items()}
        canonical.write_canonical_shard(batch, batched, shard_idx=int(shard_idx), shard_index=plan)
    canonical.finalize_canonical_table(batched, "coverage", shard_index=plan, epoch_length_s=60)
    path = canonical.coalesce_canonical_table(batched, "coverage", shard_index=plan, epoch_length_s=60, progress=False)
    assert path.read_bytes() == canonical.canonical_path(whole, "coverage", epoch_length_s=60).read_bytes()


def test_coverage_follows_each_resolution(tmp_path):
    root = _store(tmp_path)
    minutes = _cohort(60)
    hours = _cohort(3600)
    canonical.write_canonical_tables({"epochs": minutes["epochs"]}, root)
    canonical.write_canonical_tables({"epochs": hours["epochs"]}, root)
    pd.testing.assert_frame_equal(_read_coverage(root, 60), _expected(minutes, 60))
    pd.testing.assert_frame_equal(_read_coverage(root, 3600), _expected(hours, 3600))


def test_supplying_coverage_is_refused(tmp_path):
    root = _store(tmp_path)
    tables = _cohort()
    with pytest.raises(ValueError, match="derived by this store"):
        canonical.write_canonical_tables({**tables, "coverage": _expected(tables)}, root)
    plan = canonical.plan_shards(tables["epochs"]["participant_id"], persons_per_shard=5)
    with pytest.raises(ValueError, match="derived by this store"):
        canonical.write_canonical_shard({"coverage": _expected(tables)}, root, shard_idx=0, shard_index=plan)


def test_overwritten_epochs_take_their_coverage_with_them(tmp_path):
    root = _store(tmp_path)
    canonical.write_canonical_tables(_cohort(), root)
    shorter = _cohort()
    shorter["epochs"] = shorter["epochs"].groupby("participant_id").head(60)
    canonical.write_canonical_tables(shorter, root, overwrite=True)
    pd.testing.assert_frame_equal(_read_coverage(root), _expected(shorter))


def test_epochs_lacking_only_their_coverage_are_refused_with_the_command_that_adds_it(tmp_path):
    """The stored epochs stay and no coverage is derived from the frame passed, which was not written:
    the refusal names the command that derives it from the stored ones."""
    root = _store(tmp_path)
    canonical.write_canonical_tables(_cohort(), root)
    canonical.canonical_path(root, "coverage", epoch_length_s=60).unlink()
    other = _cohort()
    other["epochs"] = other["epochs"].groupby("participant_id").head(60)
    with pytest.raises(FileExistsError) as refused:
        canonical.write_canonical_tables(other, root)
    assert canonical.derive_coverage_command(root) in str(refused.value)
    assert canonical.canonical_table_state(root, "coverage", epoch_length_s=60) == canonical.STATE_ABSENT


def test_the_coverage_command_is_named_only_where_coverage_alone_is_missing(tmp_path):
    root = _store(tmp_path)
    canonical.write_canonical_tables(_cohort(), root)
    with pytest.raises(FileExistsError) as refused:
        canonical.write_canonical_tables(_cohort(), root)
    assert "riseup.run.coverage" not in str(refused.value)


def test_new_epochs_replace_a_coverage_table_left_without_its_epochs(tmp_path):
    """Coverage is never passed, so an orphan refuses nothing: it is written again with the new epochs."""
    root = _store(tmp_path)
    canonical.write_canonical_tables(_cohort(), root)
    canonical.canonical_path(root, "epochs", epoch_length_s=60).unlink()
    shorter = _cohort()
    shorter["epochs"] = shorter["epochs"].groupby("participant_id").head(60)
    canonical.write_canonical_tables({"epochs": shorter["epochs"]}, root)
    pd.testing.assert_frame_equal(_read_coverage(root), _expected(shorter))


def test_a_remote_root_gets_its_coverage_too(memory_fs):  # noqa: F811
    root = _remote_store(memory_fs)
    tables = _cohort()
    canonical.write_canonical_tables(tables, root, filesystem=memory_fs)
    back = _read_coverage(root, filesystem=memory_fs)
    pd.testing.assert_frame_equal(back, _expected(tables))


# --- a store written before the coverage table ------------------------------------


def _predating(root, tables, *, persons_per_shard=None):
    """A store as it was before coverage existed: write, then remove what was derived."""
    canonical.write_canonical_tables(tables, root, persons_per_shard=persons_per_shard)
    target = canonical.canonical_path(root, "coverage", epoch_length_s=60)
    if target.exists():
        target.unlink()
    directory = canonical.canonical_shard_dir(root, "coverage", epoch_length_s=60)
    if directory.is_dir():
        for child in directory.iterdir():
            child.unlink()
        directory.rmdir()
    assert canonical.canonical_table_state(root, "coverage", epoch_length_s=60) == canonical.STATE_ABSENT
    return root


@pytest.mark.parametrize("fmt", ["parquet", "csv"])
@pytest.mark.parametrize("persons_per_shard", [None, 2])
def test_derive_coverage_brings_an_old_store_forward(tmp_path, fmt, persons_per_shard):
    tables = _cohort()
    root = _predating(_store(tmp_path, fmt), tables, persons_per_shard=persons_per_shard)
    written = canonical.derive_coverage(root, epoch_length_s=60, progress=False)
    assert len(written) == (1 if persons_per_shard is None else 3)
    pd.testing.assert_frame_equal(_read_coverage(root, validate=True, require_complete=True), _expected(tables))
    # Idempotent: nothing left to write.
    assert canonical.derive_coverage(root, epoch_length_s=60, progress=False) == []


def test_derive_coverage_runs_in_chunks_and_marks_only_when_whole(tmp_path):
    tables = _cohort()
    root = _predating(_store(tmp_path), tables, persons_per_shard=2)
    canonical.derive_coverage(root, epoch_length_s=60, shards=[0, 1], progress=False)
    assert canonical.canonical_table_state(root, "coverage", epoch_length_s=60) == canonical.STATE_PARTIAL
    canonical.derive_coverage(root, epoch_length_s=60, shards=[2], progress=False)
    assert canonical.canonical_table_state(root, "coverage", epoch_length_s=60) == canonical.STATE_COMPLETE


def test_derive_coverage_needs_epochs(tmp_path):
    with pytest.raises(FileNotFoundError, match="holds no epochs"):
        canonical.derive_coverage(_store(tmp_path), epoch_length_s=60)


def test_a_resumed_batch_run_derives_rather_than_recomputes(tmp_path):
    """A store begun before coverage: no batch is pending for it, and finishing derives it."""
    tables = _cohort()
    root = _store(tmp_path)
    plan = canonical.plan_shards(tables["epochs"]["participant_id"], persons_per_shard=2)
    for shard_idx in sorted(plan["shard_idx"].unique()):
        members = canonical._shard_members(plan, shard_idx)
        batch = {name: frame[frame["participant_id"].isin(members)] for name, frame in tables.items()}
        canonical.write_canonical_shard(batch, root, shard_idx=int(shard_idx), shard_index=plan)
    for path in canonical.canonical_shard_dir(root, "coverage", epoch_length_s=60).glob("shard_*"):
        path.unlink()
    assert batch_run.pending_batches(root, plan, [60]) == set()
    canonical.derive_coverage(root, epoch_length_s=60, progress=False)
    assert not canonical.pending_canonical_shards(root, "coverage", shard_index=plan, epoch_length_s=60)


def test_the_coverage_gate_holds_on_every_shard(tmp_path):
    root = _store(tmp_path)
    canonical.write_canonical_tables(_cohort(), root, persons_per_shard=1)
    directory = canonical.canonical_shard_dir(root, "coverage", epoch_length_s=60)
    for path in sorted(directory.glob("shard_*.parquet")):
        schema.assert_canonical_coverage(pd.read_parquet(path).astype(schema.COVERAGE_DTYPES))
    assert json.loads(canonical.complete_marker_path(directory).read_text(encoding="utf-8"))["n_shards"] == 5
