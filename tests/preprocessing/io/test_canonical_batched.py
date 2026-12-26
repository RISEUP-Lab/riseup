"""Batched writing into the canonical store -- one participant batch per shard.

Why this exists: a cohort-scale epoch table far exceeds memory in pandas,
against a container's memory cap.
``write_canonical_tables`` takes every row of a table in one frame, so it
cannot write that store at all, and neither can a runner that accumulates every
participant's frames to concatenate at the end.

The property the whole design rests on, and the first test below:

    N batches through ``write_canonical_shard`` produce a store that reads back
    **identical** to the one ``write_canonical_tables(persons_per_shard=N)``
    produces in a single call.

If that holds, batching is not a second layout -- it is the same layout written
incrementally -- which is what lets ``_read_sharded`` stay untouched and lets a
reader be indifferent to which writer made the store.

The rest defends the three layers that stop a half-written store passing as
whole: the index is written **first** and says what should exist; ``_COMPLETE``
is written **last** and only when everything does; and the reader can insist on
it.
"""

import json
from pathlib import Path

import pandas as pd
import pyarrow.fs
import pytest

from riseup.preprocessing import schema
from riseup.preprocessing.io import canonical

from .test_canonical import _all_tables, _store


def _cohort(pids):
    """One frame per table covering several participants."""
    per_pid = [_all_tables(pid=pid) for pid in pids]
    return {
        name: pd.concat([tables[name] for tables in per_pid], ignore_index=True)
        for name in canonical.COMPUTED_TABLES
    }


def _batch(tables, members):
    """The slice of each table belonging to ``members``."""
    return {
        name: frame[frame["participant_id"].isin(members)].reset_index(drop=True)
        for name, frame in tables.items()
    }


PIDS = [1, 2, 3, 4, 5]


# --- the equivalence that justifies the whole design ------------------------


def test_batched_and_whole_cohort_stores_read_back_identical(tmp_path):
    """Same layout, same bytes-worth of content, written two different ways."""
    tables = _cohort(PIDS)
    plan = canonical.plan_shards(tables["epochs"]["participant_id"], persons_per_shard=2)

    (tmp_path / "whole").mkdir()
    (tmp_path / "batched").mkdir()
    whole = _store(tmp_path / "whole")
    canonical.write_canonical_tables(tables, whole, persons_per_shard=2)

    batched = _store(tmp_path / "batched")
    for shard_idx in sorted({int(i) for i in plan["shard_idx"]}):
        members = plan.loc[plan["shard_idx"] == shard_idx, "participant_id"]
        canonical.write_canonical_shard(
            _batch(tables, list(members)),
            batched,
            shard_idx=shard_idx,
            shard_index=plan,
        )
    for table in canonical.CANONICAL_TABLES:
        canonical.finalize_canonical_table(
            batched, table, shard_index=plan, epoch_length_s=60 if table in canonical.PER_RESOLUTION_TABLES else None
        )

    left = canonical.read_canonical_tables(whole, epoch_length_s=60)
    right = canonical.read_canonical_tables(batched, epoch_length_s=60)
    assert set(left) == set(right)
    for name in left:
        pd.testing.assert_frame_equal(
            left[name].sort_values(list(left[name].columns)).reset_index(drop=True),
            right[name].sort_values(list(right[name].columns)).reset_index(drop=True),
        )


@pytest.mark.parametrize("fmt", ["csv", "tsv"])
def test_a_batched_write_survives_its_second_batch_on_a_text_root(tmp_path, fmt):
    """A ``csv``/``tsv`` store used to die at batch 2 of a many-hour run.

    ``_sync_shard_index`` takes an early-write branch on the **first** batch
    and only *reads* the index from the second on -- where it passed a
    hardcoded ``"epochs"`` to ``_read_frame``, so ``read_csv`` was told to
    parse a ``timestamp`` the index does not carry, and raised.

    Two things this pins that the parquet tests structurally cannot. The
    parquet branch returns before the date vocabulary is consulted, so format
    is the whole point; and ``_cohort`` covers all three canonical tables, so
    the ``intervals`` and ``daily`` indices go through the same call -- the
    hardcoded ``"epochs"`` was wrong for those independently of format.
    """
    tables = _cohort(PIDS)
    plan = canonical.plan_shards(tables["epochs"]["participant_id"], persons_per_shard=2)
    assert len(set(plan["shard_idx"])) > 1, "the bug needs a second batch"

    root = _store(tmp_path, fmt=fmt)
    for shard_idx in sorted({int(i) for i in plan["shard_idx"]}):
        members = plan.loc[plan["shard_idx"] == shard_idx, "participant_id"]
        canonical.write_canonical_shard(
            _batch(tables, list(members)), root, shard_idx=shard_idx, shard_index=plan
        )
    for table in canonical.CANONICAL_TABLES:
        canonical.finalize_canonical_table(
            root, table, shard_index=plan, epoch_length_s=60 if table in canonical.PER_RESOLUTION_TABLES else None
        )

    back = canonical.read_canonical_tables(root, epoch_length_s=60)
    for name, original in tables.items():
        assert len(back[name]) == len(original), name
        assert sorted(back[name]["participant_id"].unique()) == sorted(
            original["participant_id"].unique()
        ), name


def test_a_whole_cohort_sharded_write_is_marked_complete(tmp_path):
    """It is complete by construction, and says so -- otherwise a reader would
    have to know which writer made the store before it could ask."""
    tables = _cohort(PIDS)
    root = _store(tmp_path)
    canonical.write_canonical_tables(tables, root, persons_per_shard=2)
    assert canonical.is_canonical_table_complete(root, "epochs", epoch_length_s=60)


# --- plan_shards ------------------------------------------------------------


def test_plan_shards_is_deterministic_and_sorted():
    plan = canonical.plan_shards(["sub-003", "sub-001", "sub-002"], persons_per_shard=2)
    assert plan["participant_id"].tolist() == ["sub-001", "sub-002", "sub-003"]
    assert plan["shard_idx"].tolist() == [0, 0, 1]
    assert str(plan["participant_id"].dtype) == schema.ID_DTYPE
    assert str(plan["shard_idx"].dtype) == "int64"


def test_plan_shards_deduplicates():
    """A caller passing a column rather than a set must not get double rows."""
    plan = canonical.plan_shards(["sub-001"] * 10 + ["sub-002"], persons_per_shard=5)
    assert plan["participant_id"].tolist() == ["sub-001", "sub-002"]


def test_plan_shards_rejects_a_nonsense_width():
    with pytest.raises(ValueError, match="persons_per_shard"):
        canonical.plan_shards(["sub-001"], persons_per_shard=0)


def test_plan_shards_handles_an_empty_cohort():
    plan = canonical.plan_shards([], persons_per_shard=3)
    assert plan.empty
    assert list(plan.columns) == ["participant_id", "shard_idx"]


def test_both_writers_agree_on_assignment(tmp_path):
    """The stored index must equal the plan -- one derivation, not two."""
    tables = _cohort(PIDS)
    root = _store(tmp_path)
    canonical.write_canonical_tables(tables, root, persons_per_shard=2)
    stored = pd.read_parquet(
        canonical.canonical_shard_dir(root, "epochs", epoch_length_s=60) / "index.parquet"
    )
    plan = canonical.plan_shards(tables["epochs"]["participant_id"], persons_per_shard=2)
    pd.testing.assert_frame_equal(stored, plan)


# --- resumption -------------------------------------------------------------


def test_pending_shards_drives_resumption(tmp_path):
    """Write 0 and 2, and the store must ask for exactly 1 back."""
    tables = _cohort(PIDS)
    root = _store(tmp_path)
    plan = canonical.plan_shards(tables["epochs"]["participant_id"], persons_per_shard=2)

    for shard_idx in (0, 2):
        members = plan.loc[plan["shard_idx"] == shard_idx, "participant_id"]
        canonical.write_canonical_shard(
            _batch(tables, list(members)), root, shard_idx=shard_idx, shard_index=plan
        )

    pending = canonical.pending_canonical_shards(
        root, "epochs", shard_index=plan, epoch_length_s=60
    )
    assert pending == {1}

    with pytest.raises(FileNotFoundError, match=r"\[1\]"):
        canonical.finalize_canonical_table(
            root, "epochs", shard_index=plan, epoch_length_s=60
        )
    assert not canonical.is_canonical_table_complete(root, "epochs", epoch_length_s=60)

    members = plan.loc[plan["shard_idx"] == 1, "participant_id"]
    canonical.write_canonical_shard(
        _batch(tables, list(members)), root, shard_idx=1, shard_index=plan
    )
    assert canonical.pending_canonical_shards(
        root, "epochs", shard_index=plan, epoch_length_s=60
    ) == set()
    canonical.finalize_canonical_table(root, "epochs", shard_index=plan, epoch_length_s=60)
    assert canonical.is_canonical_table_complete(root, "epochs", epoch_length_s=60)


def test_rewriting_a_finished_shard_is_a_no_op(tmp_path):
    """``overwrite=False`` leaving a target untouched *is* the checkpoint."""
    tables = _cohort(PIDS)
    root = _store(tmp_path)
    plan = canonical.plan_shards(tables["epochs"]["participant_id"], persons_per_shard=2)
    members = list(plan.loc[plan["shard_idx"] == 0, "participant_id"])
    batch = _batch(tables, members)

    written = canonical.write_canonical_shard(batch, root, shard_idx=0, shard_index=plan)
    before = written["epochs"].read_bytes()

    changed = {
        name: frame.assign(source=pd.array(["changed"] * len(frame), dtype="string"))
        for name, frame in batch.items()
    }
    again = canonical.write_canonical_shard(changed, root, shard_idx=0, shard_index=plan)
    assert again["epochs"] == written["epochs"]
    assert written["epochs"].read_bytes() == before

    canonical.write_canonical_shard(
        changed, root, shard_idx=0, shard_index=plan, overwrite=True
    )
    assert written["epochs"].read_bytes() != before


def test_a_marker_records_the_layout_not_the_cohort(tmp_path):
    """Governance: shard counts are structural, participant counts are not."""
    tables = _cohort(PIDS)
    root = _store(tmp_path)
    canonical.write_canonical_tables(tables, root, persons_per_shard=2)
    directory = canonical.canonical_shard_dir(root, "epochs", epoch_length_s=60)
    payload = json.loads((directory / canonical.COMPLETE_MARKER).read_text(encoding="utf-8"))

    assert payload["n_shards"] == 3
    assert payload["layout_version"] == canonical.SHARD_LAYOUT_VERSION
    assert "written_utc" in payload
    text = json.dumps(payload)
    assert "sub-" not in text
    assert not {"n_persons", "participants", "participant_id"} & set(payload)


# --- the guards -------------------------------------------------------------


def test_a_batch_carrying_someone_elses_participant_is_refused(tmp_path):
    """The check that makes per-batch gating sound, and it writes nothing."""
    tables = _cohort(PIDS)
    root = _store(tmp_path)
    plan = canonical.plan_shards(tables["epochs"]["participant_id"], persons_per_shard=2)

    misrouted = _batch(tables, list(plan.loc[plan["shard_idx"] == 1, "participant_id"]))
    with pytest.raises(ValueError, match="different shard"):
        canonical.write_canonical_shard(misrouted, root, shard_idx=0, shard_index=plan)

    directory = canonical.canonical_shard_dir(root, "epochs", epoch_length_s=60)
    assert not (directory / "shard_00000.parquet").exists()


def test_the_refusal_does_not_echo_identifiers(tmp_path):
    """An error message is not a place to leak individual-level data."""
    tables = _cohort(PIDS)
    root = _store(tmp_path)
    plan = canonical.plan_shards(tables["epochs"]["participant_id"], persons_per_shard=2)
    misrouted = _batch(tables, list(plan.loc[plan["shard_idx"] == 1, "participant_id"]))
    with pytest.raises(ValueError) as excinfo:
        canonical.write_canonical_shard(misrouted, root, shard_idx=0, shard_index=plan)
    assert "sub-" not in str(excinfo.value)


def test_an_unknown_shard_index_is_refused(tmp_path):
    tables = _cohort(PIDS)
    root = _store(tmp_path)
    plan = canonical.plan_shards(tables["epochs"]["participant_id"], persons_per_shard=2)
    with pytest.raises(ValueError, match="not in the supplied plan"):
        canonical.write_canonical_shard(
            _batch(tables, ["sub-001"]), root, shard_idx=99, shard_index=plan
        )


def test_a_plan_that_moved_under_a_half_written_store_is_refused(tmp_path):
    """Changing ``persons_per_shard`` mid-build must not silently interleave."""
    tables = _cohort(PIDS)
    root = _store(tmp_path)
    plan = canonical.plan_shards(tables["epochs"]["participant_id"], persons_per_shard=2)
    canonical.write_canonical_shard(
        _batch(tables, list(plan.loc[plan["shard_idx"] == 0, "participant_id"])),
        root,
        shard_idx=0,
        shard_index=plan,
    )

    moved = canonical.plan_shards(
        tables["epochs"]["participant_id"].tolist() + ["sub-099"], persons_per_shard=2
    )
    with pytest.raises(ValueError, match="disagrees with the supplied plan"):
        canonical.write_canonical_shard(
            _batch(tables, ["sub-001"]), root, shard_idx=0, shard_index=moved
        )


def test_overwrite_replaces_a_plan_that_moved(tmp_path):
    """A smoke run then the cohort: ``overwrite`` is how the plan is *meant* to change.

    Refusing here used to send the operator in a circle -- the message said
    "rebuild it with overwrite", which is what they had just asked for.
    """
    tables = _cohort(PIDS)
    root = _store(tmp_path)
    full = canonical.plan_shards(tables["epochs"]["participant_id"], persons_per_shard=2)
    everyone = sorted(full["participant_id"].astype(str))

    smoke = canonical.plan_shards(everyone[:2], persons_per_shard=2)
    canonical.write_canonical_shard(
        _batch(tables, everyone[:2]), root, shard_idx=0, shard_index=smoke
    )
    canonical.finalize_canonical_table(root, "epochs", shard_index=smoke, epoch_length_s=60)

    for shard_idx in sorted({int(i) for i in full["shard_idx"]}):
        members = list(full.loc[full["shard_idx"] == shard_idx, "participant_id"])
        canonical.write_canonical_shard(
            _batch(tables, members),
            root,
            shard_idx=shard_idx,
            shard_index=full,
            overwrite=True,
        )
    canonical.finalize_canonical_table(root, "epochs", shard_index=full, epoch_length_s=60)

    stored = canonical.read_canonical_tables(root, tables=["epochs"], epoch_length_s=60)
    assert sorted(stored["epochs"]["participant_id"].astype(str).unique()) == everyone


def test_orphan_shards_from_a_superseded_plan_are_not_read_back(tmp_path):
    """A shrinking plan leaves files behind; the index, not the listing, decides.

    Globbing the directory would fold the orphans back in and return a cohort
    nobody asked for.
    """
    tables = _cohort(PIDS)
    root = _store(tmp_path)
    big = canonical.plan_shards(tables["epochs"]["participant_id"], persons_per_shard=1)
    for shard_idx in sorted({int(i) for i in big["shard_idx"]}):
        members = list(big.loc[big["shard_idx"] == shard_idx, "participant_id"])
        canonical.write_canonical_shard(
            _batch(tables, members), root, shard_idx=shard_idx, shard_index=big
        )

    kept = sorted(big["participant_id"].astype(str))[:2]
    small = canonical.plan_shards(kept, persons_per_shard=2)
    canonical.write_canonical_shard(
        _batch(tables, kept), root, shard_idx=0, shard_index=small, overwrite=True
    )
    canonical.finalize_canonical_table(root, "epochs", shard_index=small, epoch_length_s=60)

    directory = canonical.canonical_shard_dir(root, "epochs", epoch_length_s=60)
    assert len(list(directory.glob("shard_*.parquet"))) > 1, "orphans should still be on disk"

    stored = canonical.read_canonical_tables(root, tables=["epochs"], epoch_length_s=60)
    assert sorted(stored["epochs"]["participant_id"].astype(str).unique()) == kept


def test_a_failing_gate_writes_nothing(tmp_path):
    tables = _cohort(PIDS)
    root = _store(tmp_path)
    plan = canonical.plan_shards(tables["epochs"]["participant_id"], persons_per_shard=2)
    batch = _batch(tables, list(plan.loc[plan["shard_idx"] == 0, "participant_id"]))
    batch["epochs"] = batch["epochs"].assign(wear_flag="not a bool")

    with pytest.raises(schema.SchemaError):
        canonical.write_canonical_shard(batch, root, shard_idx=0, shard_index=plan)
    directory = canonical.canonical_shard_dir(root, "epochs", epoch_length_s=60)
    assert not directory.exists() or not (directory / "shard_00000.parquet").exists()


def test_an_empty_table_in_a_batch_still_gets_a_shard(tmp_path):
    """A batch where nobody logged sleep is ordinary; a missing shard is not."""
    tables = _cohort(PIDS)
    root = _store(tmp_path)
    plan = canonical.plan_shards(tables["epochs"]["participant_id"], persons_per_shard=2)
    members = list(plan.loc[plan["shard_idx"] == 0, "participant_id"])
    batch = _batch(tables, members)
    batch["intervals"] = batch["intervals"].iloc[:0]

    canonical.write_canonical_shard(batch, root, shard_idx=0, shard_index=plan)
    directory = canonical.canonical_shard_dir(root, "intervals")
    assert (directory / "shard_00000.parquet").exists()
    assert canonical.pending_canonical_shards(
        root, "intervals", shard_index=plan
    ) == {1, 2}


# --- require_complete -------------------------------------------------------


def test_require_complete_refuses_a_partly_written_store(tmp_path):
    """40 of 100 shards must not read back looking like a smaller cohort."""
    tables = _cohort(PIDS)
    root = _store(tmp_path)
    plan = canonical.plan_shards(tables["epochs"]["participant_id"], persons_per_shard=2)
    canonical.write_canonical_shard(
        _batch(tables, list(plan.loc[plan["shard_idx"] == 0, "participant_id"])),
        root,
        shard_idx=0,
        shard_index=plan,
    )

    partial = canonical.read_canonical_tables(root, tables=["epochs"], epoch_length_s=60)
    assert len(partial["epochs"]) > 0  # reads fine, and is silently a subset

    with pytest.raises(FileNotFoundError, match=canonical.COMPLETE_MARKER):
        canonical.read_canonical_tables(
            root, tables=["epochs"], epoch_length_s=60, require_complete=True
        )


def test_require_complete_is_satisfied_once_finalized(tmp_path):
    tables = _cohort(PIDS)
    root = _store(tmp_path)
    plan = canonical.plan_shards(tables["epochs"]["participant_id"], persons_per_shard=2)
    for shard_idx in sorted({int(i) for i in plan["shard_idx"]}):
        members = list(plan.loc[plan["shard_idx"] == shard_idx, "participant_id"])
        canonical.write_canonical_shard(
            _batch(tables, members), root, shard_idx=shard_idx, shard_index=plan
        )
    canonical.finalize_canonical_table(root, "epochs", shard_index=plan, epoch_length_s=60)

    complete = canonical.read_canonical_tables(
        root, tables=["epochs"], epoch_length_s=60, require_complete=True
    )
    assert set(complete["epochs"]["participant_id"]) == set(plan["participant_id"])


def test_require_complete_ignores_a_single_file_table(tmp_path):
    """A single-file table has no shards to complete, so it must not be blocked."""
    root = _store(tmp_path)
    canonical.write_canonical_tables(_all_tables(), root)
    read = canonical.read_canonical_tables(root, epoch_length_s=60, require_complete=True)
    assert set(read) == set(canonical.CANONICAL_TABLES)


def _previous_build_beside_a_rebuild(tmp_path, *, mark: bool):
    """A shard directory beside a single file of the same table -- marked (a
    coalesce that wrote the file and died before removing the directory) or not
    (a single-file store, then a rebuild in progress beside it)."""
    tables = _cohort(PIDS)
    root = _store(tmp_path)
    plan = canonical.plan_shards(tables["epochs"]["participant_id"], persons_per_shard=2)
    if not mark:
        canonical.write_canonical_tables(tables, root)
        members = list(plan.loc[plan["shard_idx"] == 0, "participant_id"])
        canonical.write_canonical_shard(
            _batch(tables, members), root, shard_idx=0, shard_index=plan
        )
        return root, tables
    for shard_idx in sorted({int(i) for i in plan["shard_idx"]}):
        members = list(plan.loc[plan["shard_idx"] == shard_idx, "participant_id"])
        canonical.write_canonical_shard(
            _batch(tables, members), root, shard_idx=shard_idx, shard_index=plan
        )
    from unittest import mock

    for table in canonical.CANONICAL_TABLES:
        length = 60 if table in canonical.PER_RESOLUTION_TABLES else None
        canonical.finalize_canonical_table(root, table, shard_index=plan, epoch_length_s=length)
        # The coalesce's first step, the single file of the same rows, and no second step.
        with mock.patch.object(canonical.paths, "remove_tree", side_effect=KeyboardInterrupt("died")), \
                pytest.raises(KeyboardInterrupt):
            canonical.coalesce_canonical_table(root, table, shard_index=plan, epoch_length_s=length,
                                               progress=False)
    assert canonical.canonical_path(root, "epochs", epoch_length_s=60).exists()
    assert canonical.canonical_shard_dir(root, "epochs", epoch_length_s=60).is_dir()
    return root, tables


def _a_rebuild_of(tables):
    """The same cohort with every epoch's ENMO changed: rows a reader can tell from ``tables``'s."""
    rebuilt = {name: frame.copy() for name, frame in tables.items()}
    rebuilt["epochs"]["enmo"] = rebuilt["epochs"]["enmo"] + 1.0
    return rebuilt


def test_an_overwrite_crashing_between_the_marker_and_the_coalesce_reads_the_new_build(tmp_path):
    """An ``overwrite`` rebuild beside a single-file store, killed after it marks the
    shard directory complete and before it coalesces.

    Marking the directory removes the previous build's single file first, so the
    table reads as complete only with the new build's rows; the previous build is
    never served as complete.
    """
    previous = _cohort(PIDS)
    root = _store(tmp_path)
    canonical.write_canonical_tables(previous, root)
    rebuilt = _a_rebuild_of(previous)
    plan = canonical.plan_shards(previous["epochs"]["participant_id"], persons_per_shard=2)
    for shard_idx in sorted({int(i) for i in plan["shard_idx"]}):
        members = list(plan.loc[plan["shard_idx"] == shard_idx, "participant_id"])
        canonical.write_canonical_shard(
            _batch(rebuilt, members), root, shard_idx=shard_idx, shard_index=plan, overwrite=True
        )
    single = canonical.canonical_path(root, "epochs", epoch_length_s=60)
    assert single.exists()
    assert canonical.canonical_table_state(root, "epochs", epoch_length_s=60) == canonical.STATE_STALE
    for table in canonical.CANONICAL_TABLES:
        canonical.finalize_canonical_table(
            root, table, shard_index=plan,
            epoch_length_s=60 if table in canonical.PER_RESOLUTION_TABLES else None,
        )
    # The crash: coalesce_canonical_table never runs.
    assert not single.exists()
    assert canonical.canonical_table_state(root, "epochs", epoch_length_s=60) == canonical.STATE_COMPLETE
    read = canonical.read_canonical_tables(
        root, tables=["epochs"], epoch_length_s=60, require_complete=True, progress=False
    )["epochs"]
    key = ["participant_id", "timestamp"]
    pd.testing.assert_frame_equal(
        read.sort_values(key).reset_index(drop=True),
        rebuilt["epochs"].sort_values(key).reset_index(drop=True),
    )


def test_a_sharded_write_without_overwrite_leaves_a_finished_single_file_alone(tmp_path):
    """Without ``overwrite`` a table that exists, in either form, refuses the write and is left untouched:
    marking a directory removes a single file only in an ``overwrite`` rebuild."""
    previous = _cohort(PIDS)
    root = _store(tmp_path)
    canonical.write_canonical_tables(previous, root)
    single = canonical.canonical_path(root, "epochs", epoch_length_s=60)
    with pytest.raises(FileExistsError, match="already holds"):
        canonical.write_canonical_tables(_a_rebuild_of(previous), root, persons_per_shard=2)
    assert single.exists()
    assert not canonical.canonical_shard_dir(root, "epochs", epoch_length_s=60).exists()
    read = canonical.read_canonical_tables(root, tables=["epochs"], epoch_length_s=60, progress=False)["epochs"]
    pd.testing.assert_frame_equal(read, previous["epochs"])


def test_a_whole_cohort_sharded_overwrite_replaces_a_single_file(tmp_path):
    """The whole-cohort sharded writer marks its directory too, so it removes the
    single file it supersedes: a read returns what it wrote, not the previous build."""
    previous = _cohort(PIDS)
    root = _store(tmp_path)
    canonical.write_canonical_tables(previous, root)
    rebuilt = _a_rebuild_of(previous)
    canonical.write_canonical_tables(rebuilt, root, persons_per_shard=2, overwrite=True)
    assert not canonical.canonical_path(root, "epochs", epoch_length_s=60).exists()
    read = canonical.read_canonical_tables(
        root, tables=["epochs"], epoch_length_s=60, require_complete=True, progress=False
    )["epochs"]
    key = ["participant_id", "timestamp"]
    pd.testing.assert_frame_equal(
        read.sort_values(key).reset_index(drop=True),
        rebuilt["epochs"].sort_values(key).reset_index(drop=True),
    )


def test_a_single_file_beside_an_unmarked_shard_directory_is_the_previous_build(tmp_path):
    """An overwrite rebuild keeps the previous single files until it coalesces,
    so a reader in the meantime gets the previous build -- and is told so, or
    refused when it asked for a complete store."""
    root, tables = _previous_build_beside_a_rebuild(tmp_path, mark=False)
    with pytest.warns(RuntimeWarning, match="previous build"):
        read = canonical.read_canonical_tables(root, tables=["epochs"], epoch_length_s=60)
    pd.testing.assert_frame_equal(read["epochs"], tables["epochs"])  # the old rows, all of them
    with pytest.raises(FileNotFoundError, match="previous build"):
        canonical.read_canonical_tables(
            root, tables=["epochs"], epoch_length_s=60, require_complete=True
        )


def test_a_single_file_beside_a_marked_shard_directory_reads_in_silence(tmp_path):
    """The other both-forms state: ``coalesce_canonical_table`` writes the single
    file before removing the directory, so a crash between the two leaves both
    holding the same rows. That guarantee stands: no warning, no refusal."""
    import warnings

    root, tables = _previous_build_beside_a_rebuild(tmp_path, mark=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        read = canonical.read_canonical_tables(
            root, tables=["epochs"], epoch_length_s=60, require_complete=True
        )
    pd.testing.assert_frame_equal(read["epochs"], tables["epochs"])


# --- a rebuild of a sharded table reads partial until it is marked again -----
#
# A sharded table's `_COMPLETE` belongs to the build that wrote it. A rebuild
# under `overwrite` removes it before its first write, so a rebuild killed part
# way reads `partial` (refused under `require_complete=True`), never `complete`
# with some shards from each build. A write without `overwrite` (a resume)
# leaves the marker as it is.


def _root_on(tmp_path, where):
    """The same empty store three ways: a local ``Path``; a ``str`` root through
    ``pyarrow.fs.LocalFileSystem`` (real directories); an in-memory bucket
    (implicit directories, like GCS)."""
    if where == "local":
        return _store(tmp_path), None
    if where == "localfs":
        return str(_store(tmp_path)), pyarrow.fs.LocalFileSystem()
    pytest.importorskip("fsspec")
    from fsspec.implementations.memory import MemoryFileSystem

    MemoryFileSystem.store.clear()
    MemoryFileSystem.pseudo_dirs[:] = [""]
    memory_fs = pyarrow.fs.PyFileSystem(pyarrow.fs.FSSpecHandler(MemoryFileSystem()))
    memory_fs.create_dir("ds")
    with memory_fs.open_output_stream("ds/dataset_description.json") as handle:
        handle.write(json.dumps({"TabularFileFormat": "parquet"}).encode())
    return "memory://ds", memory_fs


WHERE = ["local", "localfs", "memory"]


def _length(table):
    return 60 if table in canonical.PER_RESOLUTION_TABLES else None


def _states(root, filesystem=None):
    return {
        table: canonical.canonical_table_state(root, table, epoch_length_s=_length(table), filesystem=filesystem)
        for table in canonical.CANONICAL_TABLES
    }


def _write_shard(root, tables, plan, shard_idx, filesystem=None, **kwargs):
    canonical.write_canonical_shard(
        _batch(tables, canonical._shard_members(plan, shard_idx)), root,
        shard_idx=shard_idx, shard_index=plan, filesystem=filesystem, **kwargs,
    )


def _finalize(root, plan, filesystem=None):
    for table in canonical.CANONICAL_TABLES:
        canonical.finalize_canonical_table(
            root, table, shard_index=plan, epoch_length_s=_length(table), filesystem=filesystem
        )


def _sorted(frame):
    return frame.sort_values(["participant_id", "timestamp"]).reset_index(drop=True)


@pytest.mark.parametrize("where", WHERE)
def test_a_shard_rebuild_under_overwrite_reads_partial_until_it_is_finalized(tmp_path, where):
    """A finished two-shard store, then an ``overwrite`` rebuild killed after its first shard:
    every table reads ``partial`` and a complete read is refused, though one shard of each build
    is on disk. Finishing the rebuild marks it complete with the new rows only."""
    root, filesystem = _root_on(tmp_path, where)
    previous = _cohort([1, 2])
    plan = canonical.plan_shards(previous["epochs"]["participant_id"], persons_per_shard=1)
    for shard_idx in (0, 1):
        _write_shard(root, previous, plan, shard_idx, filesystem)
    _finalize(root, plan, filesystem)
    assert set(_states(root, filesystem).values()) == {canonical.STATE_COMPLETE}

    build_id = canonical.start_build(root, command="test", overwrite=True, filesystem=filesystem)
    rebuilt = _a_rebuild_of(previous)
    _write_shard(root, rebuilt, plan, 0, filesystem, overwrite=True, sync_cache=set())
    # The kill: shard 1 is never rewritten.
    assert set(_states(root, filesystem).values()) == {canonical.STATE_PARTIAL}
    with pytest.raises(FileNotFoundError, match=canonical.COMPLETE_MARKER):
        canonical.read_canonical_tables(
            root, tables=["epochs"], epoch_length_s=60, require_complete=True,
            filesystem=filesystem, progress=False,
        )
    assert canonical.read_build_record(root, filesystem=filesystem)["complete"] is False
    # The resume keeps the build's id and records itself, on a bucket as on a local disk.
    assert canonical.start_build(root, command="test", overwrite=False, filesystem=filesystem) == build_id
    resumed = canonical.read_build_record(root, filesystem=filesystem)
    assert [entry["commit"] for entry in resumed[canonical.RESUMED]] == [None] and resumed["build_id"] == build_id

    _write_shard(root, rebuilt, plan, 1, filesystem, overwrite=True, sync_cache=set())
    _finalize(root, plan, filesystem)
    read = canonical.read_canonical_tables(
        root, tables=["epochs"], epoch_length_s=60, require_complete=True,
        filesystem=filesystem, progress=False,
    )["epochs"]
    pd.testing.assert_frame_equal(_sorted(read), _sorted(rebuilt["epochs"]))


def test_a_shard_write_without_overwrite_leaves_the_marker_alone(tmp_path):
    """Only a rebuild removes the marker: a write without ``overwrite`` over a finished store
    (what a resume does to a shard already there) keeps the shard and the marker, so the
    table stays complete with the rows it had."""
    root = _store(tmp_path)
    previous = _cohort([1, 2])
    plan = canonical.plan_shards(previous["epochs"]["participant_id"], persons_per_shard=1)
    for shard_idx in (0, 1):
        _write_shard(root, previous, plan, shard_idx)
    _finalize(root, plan)

    cache: set[str] = set()
    for shard_idx in (0, 1):
        _write_shard(root, _a_rebuild_of(previous), plan, shard_idx, sync_cache=cache)
    assert set(_states(root).values()) == {canonical.STATE_COMPLETE}
    read = canonical.read_canonical_tables(
        root, tables=["epochs"], epoch_length_s=60, require_complete=True, progress=False
    )["epochs"]
    pd.testing.assert_frame_equal(_sorted(read), _sorted(previous["epochs"]))


@pytest.mark.parametrize("where", WHERE)
def test_a_whole_cohort_sharded_overwrite_killed_part_way_never_reads_complete(tmp_path, where, monkeypatch):
    """The whole-cohort writer under ``overwrite`` over a marked directory, killed after its
    first shard and before its index: the table reads ``partial`` and a complete read is
    refused, rather than the previous marker blessing one new shard beside four old ones."""
    root, filesystem = _root_on(tmp_path, where)
    previous = _cohort(PIDS)
    canonical.write_canonical_tables(previous, root, persons_per_shard=1, filesystem=filesystem)
    assert set(_states(root, filesystem).values()) == {canonical.STATE_COMPLETE}

    real = canonical._write_frame

    def killed_at_shard_1(frame, path, fmt, filesystem=None):
        if canonical.paths.basename(path).startswith("shard_00001"):
            raise KeyboardInterrupt("killed")
        return real(frame, path, fmt, filesystem)

    monkeypatch.setattr(canonical, "_write_frame", killed_at_shard_1)
    with pytest.raises(KeyboardInterrupt):
        canonical.write_canonical_tables(
            _a_rebuild_of(previous), root, persons_per_shard=1, overwrite=True, filesystem=filesystem
        )
    monkeypatch.undo()

    assert _states(root, filesystem)["epochs"] == canonical.STATE_PARTIAL
    with pytest.raises(FileNotFoundError, match=canonical.COMPLETE_MARKER):
        canonical.read_canonical_tables(
            root, tables=["epochs"], epoch_length_s=60, require_complete=True,
            filesystem=filesystem, progress=False,
        )


@pytest.mark.parametrize("where", WHERE)
def test_a_whole_cohort_sharded_overwrite_leaves_no_orphan_shard(tmp_path, where):
    """A smaller cohort written over a larger one under ``overwrite``: the directory holds the
    new plan's shards, its index and its marker, and nothing the superseded plan left."""
    root, filesystem = _root_on(tmp_path, where)
    canonical.write_canonical_tables(_cohort(PIDS), root, persons_per_shard=1, filesystem=filesystem)
    smaller = _cohort([1, 2])
    canonical.write_canonical_tables(smaller, root, persons_per_shard=1, overwrite=True, filesystem=filesystem)

    for table in canonical.CANONICAL_TABLES:
        directory = canonical.canonical_shard_dir(root, table, epoch_length_s=_length(table), filesystem=filesystem)
        names = sorted(name for name, _ in canonical.paths.list_dir(directory, filesystem))
        assert names == [canonical.COMPLETE_MARKER, "index.parquet", "shard_00000.parquet", "shard_00001.parquet"], table
    read = canonical.read_canonical_tables(
        root, tables=["epochs"], epoch_length_s=60, require_complete=True, filesystem=filesystem, progress=False
    )["epochs"]
    pd.testing.assert_frame_equal(_sorted(read), _sorted(smaller["epochs"]))


@pytest.mark.parametrize("where", WHERE)
def test_discard_for_rebuild_removes_every_table_in_both_forms_and_every_qc_record(tmp_path, where):
    """What a runner removes before an ``overwrite`` rebuild writes: every table's shard directory,
    with its index, marker and any orphan, every table's single file, and every per-recording QC
    record. A single file kept would be the previous build, reading as complete if the rebuild
    stops before marking that table."""
    root, filesystem = _root_on(tmp_path, where)
    tables = _cohort(PIDS)
    canonical.write_canonical_tables({"epochs": tables["epochs"]}, root, persons_per_shard=2, filesystem=filesystem)
    canonical.write_canonical_tables(
        {"intervals": tables["intervals"], "daily": tables["daily"]}, root, filesystem=filesystem
    )
    qc = canonical.qc_dir(canonical.paths.location(root, filesystem))
    canonical.paths.mkdir(qc, filesystem)
    for pid in ("sub-001", "sub-002"):
        canonical.paths.write_text(canonical.qc_path(root, pid), "{}", filesystem)

    measured = canonical.measure_rebuild_discard(root, [60], filesystem=filesystem)
    removed = canonical.discard_for_rebuild(root, [60], filesystem=filesystem)
    # epochs and coverage in shards, 3 each; intervals and daily as single files
    assert removed == measured == (6, 2, 2, 2)
    assert set(_states(root, filesystem).values()) == {canonical.STATE_ABSENT}
    assert not canonical.paths.exists(canonical.qc_path(root, "sub-001"), filesystem)
    assert tuple(canonical.discard_for_rebuild(root, [60], filesystem=filesystem)) == (0, 0, 0, 0)


@pytest.mark.parametrize("where", WHERE)
def test_discard_for_rebuild_removes_a_resolution_the_rebuild_does_not_write(tmp_path, where):
    """A rebuild at another resolution removes the previous build's tables at every resolution
    present, so one that stops leaves none of them reading as complete."""
    root, filesystem = _root_on(tmp_path, where)
    canonical.write_canonical_tables(_cohort(PIDS), root, filesystem=filesystem)
    assert set(_states(root, filesystem).values()) == {canonical.STATE_COMPLETE}

    removed = canonical.discard_for_rebuild(root, [3600], filesystem=filesystem)
    assert removed.single_files == 4  # epochs and coverage at 60 s, intervals, daily
    assert set(_states(root, filesystem).values()) == {canonical.STATE_ABSENT}
    assert canonical.available_epoch_lengths(root, filesystem=filesystem) == []


@pytest.mark.parametrize("where", WHERE)
def test_a_coverage_derivation_killed_under_overwrite_reads_partial(tmp_path, where, monkeypatch):
    """``derive_coverage(overwrite=True)`` removes the coverage marker before its first file, so a
    derivation killed part way reads ``partial``. A ``shards`` chunk that finishes is re-marked by
    its own finalize, since every other shard is present."""
    root, filesystem = _root_on(tmp_path, where)
    canonical.write_canonical_tables(
        {"epochs": _cohort(PIDS)["epochs"]}, root, persons_per_shard=1, filesystem=filesystem
    )
    real = canonical._derive_coverage_file
    calls = []

    def killed_at_the_second_file(*args, **kwargs):
        calls.append(None)
        if len(calls) == 2:
            raise KeyboardInterrupt("killed")
        return real(*args, **kwargs)

    monkeypatch.setattr(canonical, "_derive_coverage_file", killed_at_the_second_file)
    with pytest.raises(KeyboardInterrupt):
        canonical.derive_coverage(root, epoch_length_s=60, overwrite=True, filesystem=filesystem, progress=False)
    monkeypatch.undo()
    assert _states(root, filesystem)["coverage"] == canonical.STATE_PARTIAL

    canonical.derive_coverage(
        root, epoch_length_s=60, overwrite=True, filesystem=filesystem, shards=[0], progress=False
    )
    assert _states(root, filesystem)["coverage"] == canonical.STATE_COMPLETE


# --- and it all works over a remote filesystem ------------------------------


def test_batched_writing_over_a_remote_filesystem(tmp_path):
    """The AoU shape: batches into a bucket-like store, then finalize."""
    pytest.importorskip("fsspec")
    from fsspec.implementations.memory import MemoryFileSystem

    MemoryFileSystem.store.clear()
    MemoryFileSystem.pseudo_dirs[:] = [""]
    memory_fs = pyarrow.fs.PyFileSystem(pyarrow.fs.FSSpecHandler(MemoryFileSystem()))
    memory_fs.create_dir("ds")
    with memory_fs.open_output_stream("ds/dataset_description.json") as handle:
        handle.write(json.dumps({"TabularFileFormat": "parquet"}).encode())
    root = "memory://ds"

    tables = _cohort(PIDS)
    plan = canonical.plan_shards(tables["epochs"]["participant_id"], persons_per_shard=2)
    for shard_idx in sorted({int(i) for i in plan["shard_idx"]}):
        members = list(plan.loc[plan["shard_idx"] == shard_idx, "participant_id"])
        canonical.write_canonical_shard(
            _batch(tables, members),
            root,
            shard_idx=shard_idx,
            shard_index=plan,
            filesystem=memory_fs,
        )
    canonical.finalize_canonical_table(
        root, "epochs", shard_index=plan, epoch_length_s=60, filesystem=memory_fs
    )

    read = canonical.read_canonical_tables(
        root,
        tables=["epochs"],
        epoch_length_s=60,
        require_complete=True,
        filesystem=memory_fs,
    )
    pd.testing.assert_frame_equal(
        read["epochs"].sort_values(["participant_id", "timestamp"]).reset_index(drop=True),
        tables["epochs"].sort_values(["participant_id", "timestamp"]).reset_index(drop=True),
    )


# --- coalescing a finished shard directory back to one file per table -------
#
# Sharding is what makes a long run resumable; it is not a layout every cohort
# has to keep. A small cohort's store fits one file per table, so the E4 runner
# folds the shards back at the end. The
# property that justifies it is the first test below: the folded file is not
# merely equivalent to a whole-cohort write, it is BYTE-IDENTICAL to one.


def _write_batched(root, tables, plan, epoch_length_s=60):
    """Write every batch the plan names, then mark each table complete."""
    for shard_idx in sorted({int(i) for i in plan["shard_idx"]}):
        members = plan.loc[plan["shard_idx"] == shard_idx, "participant_id"]
        canonical.write_canonical_shard(
            _batch(tables, list(members)), root, shard_idx=shard_idx, shard_index=plan
        )
    for table in canonical.CANONICAL_TABLES:
        canonical.finalize_canonical_table(
            root,
            table,
            shard_index=plan,
            epoch_length_s=epoch_length_s if table in canonical.PER_RESOLUTION_TABLES else None,
        )


def _coalesce_all(root, plan, epoch_length_s=60):
    return {
        table: canonical.coalesce_canonical_table(
            root,
            table,
            shard_index=plan,
            epoch_length_s=epoch_length_s if table in canonical.PER_RESOLUTION_TABLES else None,
            progress=False,
        )
        for table in canonical.CANONICAL_TABLES
    }


def test_coalesced_store_is_byte_identical_to_a_whole_cohort_write(tmp_path):
    """The claim that lets a resumable run and the single-file layout coexist.

    Byte equality rather than frame equality, deliberately. Both paths go
    through the same writer in declared column order, and shards are read back
    in index order -- which reproduces the sorted participant order a
    whole-cohort write would have had -- so anything weaker than bytes would be
    conceding that coalescing may quietly reorder rows.
    """
    tables = _cohort(PIDS)
    plan = canonical.plan_shards(tables["epochs"]["participant_id"], persons_per_shard=2)

    (tmp_path / "whole").mkdir()
    (tmp_path / "batched").mkdir()
    whole = _store(tmp_path / "whole")
    canonical.write_canonical_tables(tables, whole)

    batched = _store(tmp_path / "batched")
    _write_batched(batched, tables, plan)
    _coalesce_all(batched, plan)

    for table in canonical.CANONICAL_TABLES:
        length = 60 if table in canonical.PER_RESOLUTION_TABLES else None
        left = canonical.canonical_path(whole, table, epoch_length_s=length)
        right = canonical.canonical_path(batched, table, epoch_length_s=length)
        assert right.exists(), f"{table} was not coalesced"
        assert left.read_bytes() == right.read_bytes(), f"{table} differs byte-for-byte"


def test_coalescing_removes_the_shard_directory(tmp_path):
    """Otherwise the store would carry both representations for ever, and
    `canonical.shards_present` would read a finished store as an interrupted one."""
    tables = _cohort(PIDS)
    plan = canonical.plan_shards(tables["epochs"]["participant_id"], persons_per_shard=2)
    root = _store(tmp_path)
    _write_batched(root, tables, plan)
    _coalesce_all(root, plan)

    for table in canonical.CANONICAL_TABLES:
        directory = canonical.canonical_shard_dir(
            root, table, epoch_length_s=60 if table in canonical.PER_RESOLUTION_TABLES else None
        )
        assert not directory.is_dir()


def test_coalescing_refuses_a_partial_store(tmp_path):
    """Folding a store with a missing batch would publish a subset of the
    cohort as though it were the whole thing -- the exact failure the
    completion marker exists to prevent."""
    tables = _cohort(PIDS)
    plan = canonical.plan_shards(tables["epochs"]["participant_id"], persons_per_shard=2)
    root = _store(tmp_path)
    _write_batched(root, tables, plan)

    directory = canonical.canonical_shard_dir(root, "epochs", epoch_length_s=60)
    (directory / "shard_00001.parquet").unlink()

    with pytest.raises(FileNotFoundError, match=r"\[1\]"):
        canonical.coalesce_canonical_table(
            root, "epochs", shard_index=plan, epoch_length_s=60, progress=False
        )
    # and it did not publish a half table on the way out
    assert not canonical.canonical_path(root, "epochs", epoch_length_s=60).exists()


def test_coalescing_is_idempotent(tmp_path):
    """The write and the removal are two steps, so a crash can land between
    them. Re-running must then complete rather than raise -- which is what
    makes the runner safe to simply restart."""
    tables = _cohort(PIDS)
    plan = canonical.plan_shards(tables["epochs"]["participant_id"], persons_per_shard=2)
    root = _store(tmp_path)
    _write_batched(root, tables, plan)

    first = _coalesce_all(root, plan)
    second = _coalesce_all(root, plan)
    assert first == second
    for table, path in second.items():
        assert path.exists(), table


def test_coalescing_gates_the_assembled_table(tmp_path):
    """The last check before a directory of files becomes one published table.

    Reachable only for a shard that arrived by some route other than
    `write_canonical_shard` -- a hand-edited store, or one written by an older
    writer -- which is precisely when a check is worth having.
    """
    tables = _cohort(PIDS)
    plan = canonical.plan_shards(tables["epochs"]["participant_id"], persons_per_shard=2)
    root = _store(tmp_path)
    _write_batched(root, tables, plan)

    # Corrupt one shard in place, bypassing the writer: duplicate a row, so the
    # assembled table breaks the (participant_id, timestamp) uniqueness key.
    #
    # Note what does NOT work as a corruption here, because it is worth
    # knowing: dropping a required column from one shard is invisible to this
    # gate, since `pd.concat` re-introduces it from the other shards and fills
    # this shard's rows with NaN. A nullable column's absence and its
    # null-ness are the same thing once concatenated.
    directory = canonical.canonical_shard_dir(root, "epochs", epoch_length_s=60)
    target = directory / "shard_00000.parquet"
    shard = pd.read_parquet(target)
    pd.concat([shard, shard.head(1)], ignore_index=True).to_parquet(target, index=False)

    with pytest.raises(schema.SchemaError):
        canonical.coalesce_canonical_table(
            root, "epochs", shard_index=plan, epoch_length_s=60, progress=False
        )


# --- atomicity --------------------------------------------------------------


def test_a_shard_write_leaves_no_partial_file_behind(tmp_path):
    """`_present_shards` treats a filename's existence as proof the shard is
    finished -- no size check, no footer read -- and `finalize_canonical_table`
    then marks the table complete on that basis. So a kill midway through a
    write must not leave anything matching `shard_*`."""
    tables = _cohort(PIDS)
    plan = canonical.plan_shards(tables["epochs"]["participant_id"], persons_per_shard=2)
    root = _store(tmp_path)

    boom = RuntimeError("killed mid-write")
    real = canonical._write_frame

    def explode(frame, path, fmt, filesystem=None):
        real(frame, path, fmt, filesystem)  # the temp file now exists
        raise boom

    canonical._write_frame = explode
    try:
        with pytest.raises(RuntimeError):
            canonical.write_canonical_shard(
                _batch(tables, ["sub-001", "sub-002"]),
                root,
                shard_idx=0,
                shard_index=plan,
            )
    finally:
        canonical._write_frame = real

    directory = canonical.canonical_shard_dir(root, "epochs", epoch_length_s=60)
    present = [name for name, _ in canonical.paths.list_dir(directory, None)]
    assert not [n for n in present if n.startswith("shard_")], present
    # Every batch is still outstanding, batch 0 included: nothing it wrote
    # survived, which is the point.
    assert canonical.pending_canonical_shards(
        root, "epochs", shard_index=plan, epoch_length_s=60
    ) == {0, 1, 2}


@pytest.mark.parametrize("previous", [False, True], ids=["over-nothing", "over-a-previous-file"])
def test_a_single_file_write_killed_mid_file_leaves_no_truncated_table(tmp_path, monkeypatch, previous):
    """The single-file writer, killed with half a file written: the table is left as it was
    before the write (absent, or the previous build's file, whole and readable), never a
    truncated file that reads as ``complete`` and fails when opened."""
    root = _store(tmp_path)
    first = _all_tables()
    if previous:
        canonical.write_canonical_tables(first, root)

    real = canonical._write_frame

    def half_then_killed(frame, path, fmt, filesystem=None):
        real(frame, path, fmt, filesystem)
        written = Path(path).read_bytes()
        Path(path).write_bytes(written[: len(written) // 2])
        raise RuntimeError("killed mid-write")

    monkeypatch.setattr(canonical, "_write_frame", half_then_killed)
    with pytest.raises(RuntimeError, match="killed mid-write"):
        canonical.write_canonical_tables(_a_rebuild_of(first), root, overwrite=True)
    monkeypatch.undo()

    single = canonical.canonical_path(root, "epochs", epoch_length_s=60)
    leftovers = [p.name for p in single.parent.iterdir() if p.name != single.name]
    assert leftovers == []
    if not previous:
        assert not single.exists()
        assert canonical.canonical_table_state(root, "epochs", epoch_length_s=60) == canonical.STATE_ABSENT
        return
    assert canonical.canonical_table_state(root, "epochs", epoch_length_s=60) == canonical.STATE_COMPLETE
    read = canonical.read_canonical_tables(root, tables=["epochs"], epoch_length_s=60, progress=False)["epochs"]
    pd.testing.assert_frame_equal(read, first["epochs"])


# --- the index is compared once per run, not once per batch ----------------


def test_a_sync_cache_stops_the_index_being_re_read_every_batch(tmp_path, monkeypatch):
    """On a cohort run a per-batch compare would cost three
    reads of a cohort-sized index per batch. With one caller-owned set per run, a resumed run
    reads each table's index once and a fresh run not at all."""
    reads = []
    real = canonical._read_index_frame

    def _counting(path, fmt, filesystem=None):
        reads.append(str(path))
        return real(path, fmt, filesystem)

    monkeypatch.setattr(canonical, "_read_index_frame", _counting)
    tables = _cohort(PIDS)
    plan = canonical.plan_shards(tables["epochs"]["participant_id"].unique(), persons_per_shard=2)

    root = _store(tmp_path)
    cache: set[str] = set()
    for shard_idx in sorted(plan["shard_idx"].unique()):
        canonical.write_canonical_shard(
            _batch(tables, canonical._shard_members(plan, shard_idx)), root,
            shard_idx=int(shard_idx), shard_index=plan, epoch_length_s=60, sync_cache=cache,
        )
    assert reads == []                      # a fresh run never reads the index it wrote
    assert len(cache) == len(canonical.CANONICAL_TABLES)

    # A resumed run (new process, new set) reads each table's index exactly once.
    cache = set()
    for shard_idx in sorted(plan["shard_idx"].unique()):
        canonical.write_canonical_shard(
            _batch(tables, canonical._shard_members(plan, shard_idx)), root,
            shard_idx=int(shard_idx), shard_index=plan, epoch_length_s=60, sync_cache=cache,
        )
    assert len(reads) == len(canonical.CANONICAL_TABLES)

    # Without a cache the compare runs on every call, as every store was built.
    reads.clear()
    for shard_idx in sorted(plan["shard_idx"].unique()):
        canonical.write_canonical_shard(
            _batch(tables, canonical._shard_members(plan, shard_idx)), root,
            shard_idx=int(shard_idx), shard_index=plan, epoch_length_s=60,
        )
    assert len(reads) == len(canonical.CANONICAL_TABLES) * plan["shard_idx"].nunique()

    # The cache changes how often the plan is checked, never what is written.
    read_back = canonical.read_canonical_tables(root, validate=True, require_complete=False)
    assert read_back["epochs"]["participant_id"].nunique() == len(PIDS)


def test_a_participant_read_filters_each_shard_as_it_is_read_and_returns_the_same_rows(tmp_path):
    """``participant_ids`` is applied inside the parquet read (``canonical._read_frame``), so a read of a few of a
    shard's participants never holds the whole shard; the rows, their order and dtypes are those of a whole read
    filtered afterwards."""
    tables = _cohort(PIDS)
    store = _store(tmp_path)
    canonical.write_canonical_tables(tables, store, persons_per_shard=3)
    every = canonical.read_canonical_tables(store, epoch_length_s=60)
    some = ["2", "4", "5"]
    got = canonical.read_canonical_tables(store, epoch_length_s=60, participant_ids=some)
    for name, frame in every.items():
        want = frame[frame["participant_id"].isin(some)].reset_index(drop=True)
        pd.testing.assert_frame_equal(got[name], want, check_exact=True)
    assert canonical.read_canonical_tables(store, epoch_length_s=60, participant_ids=[])["epochs"].empty


def test_a_shard_whose_ids_are_stored_as_numbers_is_read_whole_and_filtered_after(tmp_path):
    """A brought file whose ``participant_id`` is an integer column cannot take a text filter: it is read whole, and
    the caller's filter (``_keep_participants``) still applies."""
    path = tmp_path / "shard.parquet"
    pd.DataFrame({"participant_id": [1, 2, 3], "x": [0.1, 0.2, 0.3]}).to_parquet(path, index=False)
    read = canonical._read_frame(path, "parquet", "epochs", participant_ids=["2"])
    assert list(read["participant_id"]) == [1, 2, 3]
    assert list(canonical._keep_participants(read, ["2"])["x"]) == [0.2]
