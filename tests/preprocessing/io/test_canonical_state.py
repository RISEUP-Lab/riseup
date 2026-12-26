"""Unit tests for ``canonical.canonical_table_state`` -- the four store states.

Why this has its own file: the state query is the one definition of "is this
table usable", and the distinction it exists for is subtle. Two *both-forms*
states look identical to a naive check -- a single file beside a shard
directory -- and only one of them means a read returns the previous build. A
three-state check calls the dangerous one *complete*, which is how a dashboard
ends up plotting superseded data while reporting success.

Everything here runs against a ``tmp_path`` store, so the file runs in CI with
no data roots present.
"""

import json
from unittest import mock

import pandas as pd
import pytest

from riseup.preprocessing import schema
from riseup.preprocessing.io import canonical

from .test_canonical import _all_tables


# --- fixtures ---------------------------------------------------------------


def _store(tmp_path, fmt="parquet"):
    (tmp_path / "dataset_description.json").write_text(
        json.dumps({"TabularFileFormat": fmt}), encoding="utf-8", newline="\n"
    )
    return tmp_path


def _epochs(pids=("sub-001", "sub-002"), n=3, length=60):
    rows = []
    for pid in pids:
        rows.append(
            pd.DataFrame(
                {
                    "participant_id": [pid] * n,
                    "session_id": ["ses-001"] * n,
                    "timestamp": pd.date_range(
                        "2026-01-01", periods=n, freq=f"{length}s"
                    ),
                    "epoch_length_s": [length] * n,
                    "enmo": [0.01] * n,
                    "mad": [0.02] * n,
                    "steps": [float("nan")] * n,
                    "hr_avg": [float("nan")] * n,
                    "temp_avg": [float("nan")] * n,
                    "eda_scl_mean": [float("nan")] * n,
                    "eda_valid_fraction": [float("nan")] * n,
                    "eda_scr_count": [float("nan")] * n,
                    "eda_scr_amplitude_sum": [float("nan")] * n,
                    "bvp_quality_mean": [float("nan")] * n,
                    "n_valid_minutes": [pd.NA] * n,
                    "wear_flag": [True] * n,
                    "sleep_stage": ["wake"] * n,
                    "source": ["icl_raw"] * n,
                }
            )
        )
    return pd.concat(rows, ignore_index=True).astype(schema.EPOCH_DTYPES)


def _write_single(root, *, length=60):
    """The finished single-file form."""
    canonical.write_canonical_tables({"epochs": _epochs(length=length)}, root)


def _write_shards(root, *, length=60, finalize):
    """The sharded form, optionally marked complete.

    ``finalize=False`` leaves the directory unmarked, which is what a killed
    run leaves behind -- the state this module has to tell apart from a
    finished one.
    """
    epochs = _epochs(length=length)
    plan = canonical.plan_shards(epochs["participant_id"], persons_per_shard=1)
    for shard_idx in sorted({int(i) for i in plan["shard_idx"]}):
        members = list(plan.loc[plan["shard_idx"] == shard_idx, "participant_id"])
        canonical.write_canonical_shard(
            {"epochs": epochs[epochs["participant_id"].isin(members)]},
            root,
            shard_idx=shard_idx,
            shard_index=plan,
        )
    if finalize:
        # Epochs and the coverage written with them: a run finalizes both.
        for table in canonical.PER_RESOLUTION_TABLES:
            canonical.finalize_canonical_table(
                root, table, shard_index=plan, epoch_length_s=length
            )
    return plan


def _write_both_forms(root):
    """A coalesce that wrote the single file and died before removing the shards it folded."""
    plan = _write_shards(root, finalize=True)
    with mock.patch.object(canonical.paths, "remove_tree", side_effect=KeyboardInterrupt("died")), \
            pytest.raises(KeyboardInterrupt):
        canonical.coalesce_canonical_table(root, "epochs", shard_index=plan, epoch_length_s=60, progress=False)


def _state(root, *, length=60):
    return canonical.canonical_table_state(root, "epochs", epoch_length_s=length)


# --- the four states --------------------------------------------------------


def test_a_root_with_neither_representation_is_absent(tmp_path):
    assert _state(_store(tmp_path)) == canonical.STATE_ABSENT


def test_a_single_file_alone_is_complete(tmp_path):
    root = _store(tmp_path)
    _write_single(root)
    assert _state(root) == canonical.STATE_COMPLETE


def test_a_marked_shard_directory_is_complete(tmp_path):
    root = _store(tmp_path)
    _write_shards(root, finalize=True)
    assert _state(root) == canonical.STATE_COMPLETE


def test_an_unmarked_shard_directory_is_partial(tmp_path):
    """A killed run, and a read of it could return a subset of the cohort.

    Reported from the evidence on disk: a store written before markers existed
    is indistinguishable from an interrupted one, and the docstring says so
    rather than pretending the history is recoverable.
    """
    root = _store(tmp_path)
    _write_shards(root, finalize=False)
    assert _state(root) == canonical.STATE_PARTIAL


def test_a_single_file_beside_an_unmarked_directory_is_stale(tmp_path):
    """The state that reads as success.

    An ``--overwrite`` rebuild in flight or dead. The table reads fine and
    what comes back is the PREVIOUS build, which is the entire reason this
    function reports four states and not three.
    """
    root = _store(tmp_path)
    _write_single(root)
    _write_shards(root, finalize=False)
    assert _state(root) == canonical.STATE_STALE


def test_a_single_file_beside_a_marked_directory_is_complete(tmp_path):
    """The benign both-forms state, and the one a naive check would flag.

    ``coalesce_canonical_table`` wrote the single file and died before removing
    the shards it folded, so the two hold the same rows. Calling this stale
    would send an operator rebuilding a store that is already correct -- the
    mirror of the mistake the test above guards.
    """
    root = _store(tmp_path)
    _write_both_forms(root)
    assert canonical.canonical_path(root, "epochs", epoch_length_s=60).exists()
    assert canonical.canonical_shard_dir(root, "epochs", epoch_length_s=60).is_dir()
    assert _state(root) == canonical.STATE_COMPLETE


def test_the_writers_never_leave_a_single_file_beside_the_other_form_of_its_table(tmp_path):
    """Without ``overwrite`` an existing table refuses the write, in either form; with it, the other form goes.

    So a single file beside a marked directory is only ever what the coalesce leaves (the same rows).
    """
    root = _store(tmp_path)
    _write_shards(root, finalize=True)
    directory = canonical.canonical_shard_dir(root, "epochs", epoch_length_s=60)
    single = canonical.canonical_path(root, "epochs", epoch_length_s=60)
    with pytest.raises(FileExistsError, match="already holds epochs"):
        _write_single(root)
    assert directory.is_dir() and not single.exists()
    canonical.write_canonical_tables({"epochs": _epochs()}, root, overwrite=True)
    assert single.exists() and not directory.exists()
    assert _state(root) == canonical.STATE_COMPLETE


@pytest.mark.parametrize("unfinished", [canonical.STATE_PARTIAL, canonical.STATE_STALE])
@pytest.mark.parametrize("persons_per_shard", [None, 1])
def test_a_write_without_overwrite_over_an_unfinished_table_is_refused(tmp_path, unfinished, persons_per_shard):
    """Over a ``partial`` or ``stale`` table the refusal names the state, and nothing on disk changes."""
    root = _store(tmp_path)
    if unfinished == canonical.STATE_STALE:
        _write_single(root)
    _write_shards(root, finalize=False)
    assert _state(root) == unfinished
    wearables = canonical.wearables_dir(root)
    before = sorted(p.relative_to(wearables) for p in wearables.rglob("*"))

    with pytest.raises(FileExistsError, match=f"epochs is {unfinished}"):
        canonical.write_canonical_tables({"epochs": _epochs()}, root, persons_per_shard=persons_per_shard)
    assert sorted(p.relative_to(wearables) for p in wearables.rglob("*")) == before
    assert _state(root) == unfinished


def test_a_refused_write_writes_no_other_table_first(tmp_path):
    """Every table's state is checked before any table is written: a table the call could write
    (absent, and before the refused one in the store's order) is still absent after the refusal."""
    root = _store(tmp_path)
    tables = _all_tables()
    plan = canonical.plan_shards(tables["daily"]["participant_id"], persons_per_shard=1)
    canonical.write_canonical_shard({"daily": tables["daily"]}, root, shard_idx=0, shard_index=plan)
    assert canonical.canonical_table_state(root, "daily") == canonical.STATE_PARTIAL

    with pytest.raises(FileExistsError, match="daily is partial"):
        canonical.write_canonical_tables({"intervals": tables["intervals"], "daily": tables["daily"]}, root)
    assert canonical.canonical_table_state(root, "intervals") == canonical.STATE_ABSENT


def test_every_reported_state_is_one_of_the_declared_four(tmp_path):
    """Guard against a fifth spelling entering by way of a new branch."""
    root = _store(tmp_path)
    seen = {_state(root)}
    _write_single(root)
    seen.add(_state(root))
    _write_shards(root, finalize=False)  # a rebuild beside the finished file
    seen.add(_state(root))
    canonical.canonical_path(root, "epochs", epoch_length_s=60).unlink()
    seen.add(_state(root))
    assert seen <= set(canonical.CANONICAL_TABLE_STATES)
    assert len(seen) == 4  # absent, complete, stale, partial


# --- epochs carries a state per resolution ----------------------------------


def test_epochs_state_is_per_resolution(tmp_path):
    """Two resolutions are two tables, so one may be stale while the other is not.

    ``epochs`` nests one level deeper than the others
    (``epochs/epoch_60s.parquet`` beside ``epochs/epoch_60s/``), which is why
    the caller must pass ``epoch_length_s`` and why a store-wide answer would
    be wrong here.
    """
    root = _store(tmp_path)
    _write_single(root, length=60)
    _write_shards(root, length=60, finalize=False)
    _write_single(root, length=3600)

    assert _state(root, length=60) == canonical.STATE_STALE
    assert _state(root, length=3600) == canonical.STATE_COMPLETE


# --- the coupling with the reader -------------------------------------------


def test_the_reader_warns_on_exactly_the_state_this_reports_as_stale(tmp_path):
    """``read_canonical_tables`` and this query must not drift apart.

    The reader consults ``canonical_table_state`` rather than re-deriving the
    predicate; this pins that they agree, so a change to one cannot silently
    leave the other behind.
    """
    root = _store(tmp_path)
    _write_single(root)
    _write_shards(root, finalize=False)

    assert _state(root) == canonical.STATE_STALE
    with pytest.warns(RuntimeWarning, match="the previous build"):
        canonical.read_canonical_tables(root, epoch_length_s=60, progress=False)


def test_the_reader_refuses_the_stale_state_under_require_complete(tmp_path):
    root = _store(tmp_path)
    _write_single(root)
    _write_shards(root, finalize=False)

    with pytest.raises(FileNotFoundError, match="the previous build"):
        canonical.read_canonical_tables(
            root, epoch_length_s=60, require_complete=True, progress=False
        )


def test_the_reader_is_silent_on_the_benign_both_forms_state(tmp_path):
    """No warning, and `require_complete=True` accepts it."""
    root = _store(tmp_path)
    _write_both_forms(root)

    assert _state(root) == canonical.STATE_COMPLETE
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        canonical.read_canonical_tables(
            root, epoch_length_s=60, require_complete=True, progress=False
        )
