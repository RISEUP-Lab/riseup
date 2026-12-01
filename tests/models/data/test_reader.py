"""Unit tests for the preprocessing -> models handoff.

Everything here runs against a canonical store built in ``tmp_path``, so no
data root is needed and the store is *sharded* -- the local synthetic AoU
fixture holds only one canonical shard, so shard streaming would otherwise go
unexercised.

The load-bearing test is
``test_a_windows_tensor_holds_exactly_the_rows_a_timestamp_filter_returns``.
It is the reader's version of the claim ``windowing/verify.py`` makes about the
raw dense array, carried through the day/hour reshape and the torch conversion
-- which are the two steps this module adds and therefore the two that could be
wrong.
"""

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from riseup.models.data import reader  # noqa: E402
from riseup.preprocessing import schema  # noqa: E402
from riseup.preprocessing.io import canonical  # noqa: E402

HOURLY = 3600


# --- fixtures ---------------------------------------------------------------


def _label(pid: int) -> str:
    return f"sub-{pid:03d}"


def _epochs(
    pid: int,
    *,
    n_days: int = 10,
    start: str = "2026-01-01",
    drop_hours: set[int] | None = None,
    steps_of=None,
    epoch_length_s: int = HOURLY,
) -> pd.DataFrame:
    """One participant's hourly epoch rows, one row per hour actually reported.

    ``drop_hours`` removes rows by their absolute hour index, which is how an
    unreported hour is expressed: the canonical table is sparse and the outer
    join *is* the epoch grid, so an unreported hour has no row at all.
    """
    drop_hours = drop_hours or set()
    per_day = 86_400 // epoch_length_s
    hours = [h for h in range(n_days * per_day) if h not in drop_hours]
    stamps = pd.Timestamp(start) + pd.to_timedelta(
        [h * epoch_length_s for h in hours], unit="s"
    )
    n = len(hours)
    steps = (
        [float(steps_of(h)) for h in hours]
        if steps_of is not None
        else [float(100 + h) for h in hours]
    )
    frame = pd.DataFrame(
        {
            "participant_id": [_label(pid)] * n,
            "session_id": [pd.NA] * n,
            "timestamp": stamps,
            "epoch_length_s": [epoch_length_s] * n,
            "enmo": [np.nan] * n,
            "mad": [np.nan] * n,
            "steps": steps,
            "hr_avg": [float(60 + (h % 20)) for h in hours],
            "temp_avg": [np.nan] * n,
            "eda_scl_mean": [np.nan] * n,
            "eda_valid_fraction": [np.nan] * n,
            "eda_scr_count": [np.nan] * n,
            "eda_scr_amplitude_sum": [np.nan] * n,
            "bvp_quality_mean": [np.nan] * n,
            "n_valid_minutes": [max(epoch_length_s // 60, 1)] * n,
            "wear_flag": [True] * n,
            "sleep_stage": [pd.NA] * n,
            "source": ["aou"] * n,
        }
    )
    return frame.astype(schema.EPOCH_DTYPES)


def _store(tmp_path, n_participants=8, *, persons_per_shard=2, regime="continuous", **kwargs):
    """A sharded canonical store, written through the sanctioned writer."""
    description = {"Acronym": "test", "TabularFileFormat": "parquet"}
    if regime is not None:
        description["DeploymentRegime"] = regime
    (tmp_path / "dataset_description.json").write_text(json.dumps(description), encoding="utf-8", newline="\n")

    epochs = pd.concat(
        [_epochs(pid, **kwargs) for pid in range(1, n_participants + 1)], ignore_index=True
    ).astype(schema.EPOCH_DTYPES)
    canonical.write_canonical_tables(
        {"epochs": epochs}, tmp_path, persons_per_shard=persons_per_shard
    )
    return tmp_path


def _config(root, **kwargs):
    defaults = dict(
        data_root=root,
        epoch_length_s=HOURLY,
        channels=("steps", "hr_avg"),
        window_len=3,
        step_size=1,
        max_gap_days=7,
        day_start_hour=0,
        pretrain_select_fraction=0.25,
        pretrain_held_out_fraction=0.25,
        # Exact fractions: these stores hold a handful of participants, where
        # the default "hash" strategy can leave a split empty.
        split_strategy="permutation",
        seed=7,
    )
    defaults.update(kwargs)
    return reader.ReaderConfig(**defaults)


def _dataset(root, config, participant_ids=None):
    from riseup.preprocessing.io import paths

    resolved, filesystem = paths.resolve(config.data_root)
    index = reader.cohort_shards(resolved, epoch_length_s=config.epoch_length_s)
    ids = participant_ids or index["participant_id"].astype(str).tolist()
    return reader.CanonicalWindowDataset(
        config,
        ids,
        root=resolved,
        filesystem=filesystem,
        shard_index=index,
        deployment_regime=canonical.dataset_deployment_regime(resolved),
    )


# --- the split --------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"pretrain_select_fraction": 0.6, "pretrain_held_out_fraction": 0.5},
        {"pretrain_select_fraction": -0.1, "pretrain_held_out_fraction": 0.1},
        {"pretrain_select_fraction": 1.0, "pretrain_held_out_fraction": 0.0},
        {"max_shards": 0},
        {"split_strategy": "nonsense"},
        {"channels": ()},
    ],
)
def test_an_incoherent_configuration_is_refused_at_construction(tmp_path, kwargs):
    with pytest.raises(ValueError):
        _config(tmp_path, **kwargs)


# --- the cohort index -------------------------------------------------------


def test_a_sharded_store_reports_the_shard_each_participant_lives_in(tmp_path):
    root = _store(tmp_path, n_participants=8, persons_per_shard=2)
    index = reader.cohort_shards(root, epoch_length_s=HOURLY)

    assert len(index) == 8
    assert index["shard_idx"].nunique() == 4
    assert index.groupby("shard_idx").size().tolist() == [2, 2, 2, 2]


def test_a_single_file_store_reads_back_as_one_shard(tmp_path):
    """A store small enough to be one file has no index, and that is not an error."""
    (tmp_path / "dataset_description.json").write_text(
        json.dumps({"TabularFileFormat": "parquet"}), encoding="utf-8", newline="\n"
    )
    canonical.write_canonical_tables({"epochs": _epochs(1, n_days=4)}, tmp_path)

    index = reader.cohort_shards(tmp_path, epoch_length_s=HOURLY)
    assert index["shard_idx"].tolist() == [0]
    assert index["participant_id"].tolist() == ["sub-001"]


def test_listing_a_single_file_cohort_reads_one_column_not_the_table(tmp_path):
    """Listing a single-file cohort reads one column, never the whole table.

    A single-file store must not be listed by calling `read_canonical_tables`,
    which would materialise every column of the whole epoch table to call
    `.unique()` on one of them -- breaking the discipline the module exists to
    keep, and putting a byte statement after the read rather than before it.

    Pinned the way `io/tree.py`'s "opens no file" test is: by making the
    expensive call fail. `cohort_shards` must not reach `read_canonical_tables`
    at all.
    """
    (tmp_path / "dataset_description.json").write_text(
        json.dumps({"TabularFileFormat": "parquet"}), encoding="utf-8", newline="\n"
    )
    epochs = pd.concat(
        [_epochs(pid, n_days=4) for pid in (1, 2, 3)], ignore_index=True
    ).astype(schema.EPOCH_DTYPES)
    canonical.write_canonical_tables({"epochs": epochs}, tmp_path)

    def _refuse(*args, **kwargs):
        raise AssertionError("cohort_shards materialised the whole epoch table")

    original = canonical.read_canonical_tables
    canonical.read_canonical_tables = _refuse
    try:
        index = reader.cohort_shards(tmp_path, epoch_length_s=HOURLY)
    finally:
        canonical.read_canonical_tables = original

    assert index["participant_id"].tolist() == ["sub-001", "sub-002", "sub-003"]
    assert index["shard_idx"].tolist() == [0, 0, 0]


# --- the tensor -------------------------------------------------------------


def test_a_windows_tensor_holds_exactly_the_rows_a_timestamp_filter_returns(tmp_path):
    """The reader's version of ``verify.check_slices_match_filters``.

    Everything downstream of here is a slice, so a slice that disagrees with
    the timestamp filter it stands in for is a silently wrong training set --
    and this carries the claim through the reshape and the torch conversion,
    which is what this module adds.
    """
    root = _store(tmp_path, n_participants=4, persons_per_shard=2, n_days=8)
    config = _config(root, window_len=3)
    dataset = _dataset(root, config)

    epochs = canonical.read_canonical_tables(
        root, tables=["epochs"], epoch_length_s=HOURLY, progress=False
    )["epochs"]

    checked = 0
    for sample in dataset:
        start = pd.Timestamp(sample["window_start_ns"], unit="ns")
        end = start + pd.Timedelta(config.window_len, unit="D")
        rows = epochs.loc[
            (epochs["participant_id"] == sample["participant_id"])
            & (epochs["timestamp"] >= start)
            & (epochs["timestamp"] < end)
        ]
        for c, channel in enumerate(config.channels):
            sliced = sample["values"][..., c].numpy().ravel()
            sliced = sliced[~np.isnan(sliced)]
            expected = rows[channel].dropna().to_numpy(dtype=np.float32)
            assert np.array_equal(np.sort(sliced), np.sort(expected))
        checked += 1
    assert checked > 0


def test_hour_h_of_day_d_is_the_epoch_at_that_wall_clock_time(tmp_path):
    """Pins the reshape orientation: axis 0 is days, axis 1 is hours."""
    root = _store(tmp_path, n_participants=2, persons_per_shard=2, n_days=6)
    dataset = _dataset(root, _config(root, window_len=3, pretrain_select_fraction=0.0, pretrain_held_out_fraction=0.0))

    sample = next(iter(dataset))
    start = pd.Timestamp(sample["window_start_ns"], unit="ns")
    values = sample["values"].numpy()
    assert values.shape == (3, 24, 2)

    epochs = canonical.read_canonical_tables(
        root, tables=["epochs"], epoch_length_s=HOURLY, progress=False
    )["epochs"]
    mine = epochs.loc[epochs["participant_id"] == sample["participant_id"]].set_index("timestamp")

    for day in range(3):
        for hour in (0, 7, 23):
            stamp = start + pd.Timedelta(day, unit="D") + pd.Timedelta(hour, unit="h")
            assert values[day, hour, 0] == pytest.approx(mine.loc[stamp, "steps"])


def test_an_unobserved_hour_is_nan_and_masked_false_not_zero(tmp_path):
    """A missing hour is absence, and absence must not look like a measurement.

    A zero step count is a real thing a Fitbit reports, so the hole cannot be
    filled with one.
    """
    # Drop the whole of day 1, hours 24..47, for every participant.
    root = _store(
        tmp_path, n_participants=2, persons_per_shard=2, n_days=6, drop_hours=set(range(24, 48))
    )
    dataset = _dataset(root, _config(root, window_len=3, pretrain_select_fraction=0.0, pretrain_held_out_fraction=0.0))

    sample = next(iter(dataset))
    start = pd.Timestamp(sample["window_start_ns"], unit="ns")
    assert start == pd.Timestamp("2026-01-01")

    values, mask = sample["values"].numpy(), sample["mask"].numpy()
    assert np.isnan(values[1]).all(), "the dropped day must be NaN, never 0.0"
    assert not mask[1].any()
    assert mask[0].all() and mask[2].all()
    assert not np.isnan(values[0]).any()


def test_the_mask_is_true_exactly_where_the_value_is_present(tmp_path):
    root = _store(
        tmp_path, n_participants=2, persons_per_shard=2, n_days=6, drop_hours={5, 30, 31, 90}
    )
    dataset = _dataset(root, _config(root, window_len=3, pretrain_select_fraction=0.0, pretrain_held_out_fraction=0.0))

    for sample in dataset:
        values, mask = sample["values"].numpy(), sample["mask"].numpy()
        assert np.array_equal(mask, ~np.isnan(values))


def test_the_channel_axis_is_the_order_it_was_declared_in(tmp_path):
    root = _store(tmp_path, n_participants=2, persons_per_shard=2, n_days=5)
    def one(channels):
        config = _config(root, channels=channels, pretrain_select_fraction=0.0, pretrain_held_out_fraction=0.0)
        return next(iter(_dataset(root, config)))

    forwards = one(("steps", "hr_avg"))
    backwards = one(("hr_avg", "steps"))
    assert torch.allclose(
        forwards["values"], backwards["values"].flip(-1), equal_nan=True
    )


def test_a_finer_resolution_gives_more_slots_per_day_and_not_more_days(tmp_path):
    """The day axis is calendar days; the second axis is ``86400 / epoch_length_s``.

    The reader is documented as cross-cohort, and ICL and E4 stores are 60 s.
    Nothing may assume 24.
    """
    minutely = 60
    (tmp_path / "dataset_description.json").write_text(
        json.dumps({"TabularFileFormat": "parquet", "DeploymentRegime": "continuous"}), encoding="utf-8", newline="\n"
    )
    epochs = pd.concat(
        [_epochs(pid, n_days=5, epoch_length_s=minutely) for pid in (1, 2)],
        ignore_index=True,
    ).astype(schema.EPOCH_DTYPES)
    canonical.write_canonical_tables({"epochs": epochs}, tmp_path, persons_per_shard=1)

    config = _config(
        tmp_path, epoch_length_s=minutely, window_len=2, pretrain_select_fraction=0.0, pretrain_held_out_fraction=0.0
    )
    sample = next(iter(_dataset(tmp_path, config)))
    assert sample["values"].shape == (2, 1440, 2)
    assert sample["mask"].numpy().all()


def test_a_channel_the_epoch_table_does_not_carry_is_refused(tmp_path):
    root = _store(tmp_path, n_participants=2, persons_per_shard=2, n_days=5)
    dataset = _dataset(root, _config(root, channels=("steps", "not_a_column")))
    with pytest.raises(ValueError, match="not found in epochs"):
        next(iter(dataset))


# --- coverage of the stream -------------------------------------------------


def _keys(dataset):
    return [
        (s["participant_id"], s["block_id"], s["window_index"]) for s in dataset
    ]


def test_every_window_is_yielded_exactly_once_across_a_multi_shard_pass(tmp_path):
    root = _store(tmp_path, n_participants=8, persons_per_shard=2, n_days=9)
    config = _config(root, window_len=3, pretrain_select_fraction=0.0, pretrain_held_out_fraction=0.0)
    dataset = _dataset(root, config)

    keys = _keys(dataset)
    assert len(keys) == len(set(keys)), "a window was produced twice"
    # 4 shards x 2 participants, each a single 9-day block -> 7 windows of 3 days
    assert len(keys) == 8 * (9 - 3 + 1)
    assert len({pid for pid, _, _ in keys}) == 8


def test_a_split_never_sees_another_splits_participant(tmp_path):
    root = _store(tmp_path, n_participants=8, persons_per_shard=2, n_days=6)
    config = _config(root, window_len=3, pretrain_select_fraction=0.25, pretrain_held_out_fraction=0.25)

    from riseup.preprocessing.io import paths

    resolved, _ = paths.resolve(root)
    index = reader.cohort_shards(resolved, epoch_length_s=HOURLY)
    parts = reader.split_for(config, index["participant_id"].astype(str).tolist())
    for split in reader.PRETRAIN_SETS:
        dataset = _dataset(root, config, participant_ids=parts[split])
        seen = {pid for pid, _, _ in _keys(dataset)}
        assert seen <= set(parts[split])
        assert seen, f"{split} produced nothing"


def test_max_shards_bounds_the_read_without_changing_what_a_window_is(tmp_path):
    root = _store(tmp_path, n_participants=8, persons_per_shard=2, n_days=6)
    full = _dataset(root, _config(root, window_len=3, pretrain_select_fraction=0.0, pretrain_held_out_fraction=0.0))
    capped = _dataset(
        root, _config(root, window_len=3, pretrain_select_fraction=0.0, pretrain_held_out_fraction=0.0, max_shards=2)
    )

    full_keys, capped_keys = set(_keys(full)), set(_keys(capped))
    assert capped_keys < full_keys
    assert len({pid for pid, _, _ in capped_keys}) == 4  # 2 shards x 2 participants


def test_workers_partition_the_shards_disjointly_and_completely(tmp_path, monkeypatch):
    root = _store(tmp_path, n_participants=8, persons_per_shard=2, n_days=6)
    dataset = _dataset(root, _config(root, window_len=3, pretrain_select_fraction=0.0, pretrain_held_out_fraction=0.0))

    class _Info:
        def __init__(self, worker_id, num_workers):
            self.id = worker_id
            self.num_workers = num_workers

    per_worker = []
    for worker_id in range(3):
        monkeypatch.setattr(
            torch.utils.data, "get_worker_info", lambda w=worker_id: _Info(w, 3)
        )
        per_worker.append(set(dataset._my_shards()))

    assert set().union(*per_worker) == set(dataset.members)
    for i in range(3):
        for j in range(i + 1, 3):
            assert not per_worker[i] & per_worker[j]


def test_set_epoch_changes_the_order_and_not_the_contents(tmp_path):
    root = _store(tmp_path, n_participants=8, persons_per_shard=2, n_days=6)
    dataset = _dataset(root, _config(root, window_len=3, pretrain_select_fraction=0.0, pretrain_held_out_fraction=0.0))

    dataset.set_epoch(0)
    first = _keys(dataset)
    dataset.set_epoch(1)
    second = _keys(dataset)

    assert first != second, "set_epoch did not reshuffle"
    assert sorted(first) == sorted(second), "set_epoch changed which windows exist"


def test_the_same_epoch_replays_identically(tmp_path):
    root = _store(tmp_path, n_participants=4, persons_per_shard=2, n_days=6)
    dataset = _dataset(root, _config(root, window_len=3, pretrain_select_fraction=0.0, pretrain_held_out_fraction=0.0))
    dataset.set_epoch(4)
    assert _keys(dataset) == _keys(dataset)


# --- targets ----------------------------------------------------------------


def test_targets_appear_only_for_windows_that_have_one(tmp_path):
    root = _store(tmp_path, n_participants=2, persons_per_shard=2, n_days=6)
    config = _config(
        root,
        window_len=3,
        pretrain_select_fraction=0.0,
        pretrain_held_out_fraction=0.0,
        target_gap_days=0,
        target_horizon_days=1,
    )
    dataset = _dataset(root, config)

    samples = list(dataset)
    # 6 days, length 3 -> 4 windows, of which the last has no room for a
    # 1-day target, so 3 survive per participant.
    assert len(samples) == 2 * 3
    for sample in samples:
        assert sample["target_values"].shape == (1, 24, 2)
        start = pd.Timestamp(sample["window_start_ns"], unit="ns")
        assert start + pd.Timedelta(3, unit="D") <= pd.Timestamp("2026-01-06")


def test_the_target_begins_exactly_where_the_input_ends(tmp_path):
    root = _store(tmp_path, n_participants=2, persons_per_shard=2, n_days=6)
    dataset = _dataset(
        root,
        _config(
            root,
            window_len=3,
            pretrain_select_fraction=0.0,
            pretrain_held_out_fraction=0.0,
            target_gap_days=0,
            target_horizon_days=1,
        ),
    )
    epochs = canonical.read_canonical_tables(
        root, tables=["epochs"], epoch_length_s=HOURLY, progress=False
    )["epochs"].set_index(["participant_id", "timestamp"])

    for sample in dataset:
        start = pd.Timestamp(sample["window_start_ns"], unit="ns") + pd.Timedelta(3, unit="D")
        for hour in (0, 13, 23):
            expected = epochs.loc[
                (sample["participant_id"], start + pd.Timedelta(hour, unit="h")), "steps"
            ]
            assert sample["target_values"][0, hour, 0] == pytest.approx(expected)


def test_without_a_target_no_window_is_dropped(tmp_path):
    root = _store(tmp_path, n_participants=2, persons_per_shard=2, n_days=6)
    dataset = _dataset(root, _config(root, window_len=3, pretrain_select_fraction=0.0, pretrain_held_out_fraction=0.0))
    assert len(list(dataset)) == 2 * 4
    assert "target_values" not in next(iter(dataset))


# --- gaps and blocks --------------------------------------------------------


def test_a_gap_wider_than_the_budget_breaks_the_block_and_no_window_crosses_it(tmp_path):
    """The whole point of a coverage block: a window may not span the hole."""
    # 4 days, a 5-day hole, 4 more days.
    dropped = set(range(4 * 24, 9 * 24))
    root = _store(
        tmp_path, n_participants=2, persons_per_shard=2, n_days=13, drop_hours=dropped
    )
    config = _config(root, window_len=3, max_gap_days=1, pretrain_select_fraction=0.0, pretrain_held_out_fraction=0.0)

    samples = list(_dataset(root, config))
    # Two blocks of 4 days each -> 2 windows of 3 days per block, per person.
    assert len(samples) == 2 * 2 * 2
    assert {s["block_id"] for s in samples} == {0, 1}
    for sample in samples:
        assert sample["mask"].numpy().all(), "a window crossed the hole"


def test_a_generous_budget_bridges_the_hole_and_the_bridged_days_are_masked(tmp_path):
    dropped = set(range(4 * 24, 6 * 24))  # a 2-day hole
    root = _store(
        tmp_path, n_participants=2, persons_per_shard=2, n_days=10, drop_hours=dropped
    )
    config = _config(root, window_len=3, max_gap_days=7, pretrain_select_fraction=0.0, pretrain_held_out_fraction=0.0)

    samples = list(_dataset(root, config))
    assert {s["block_id"] for s in samples} == {0}, "the hole should have been bridged"
    straddling = [s for s in samples if not s["mask"].numpy().all()]
    assert straddling, "a bridged day must reach the model as a masked token"
    for sample in straddling:
        values = sample["values"].numpy()
        assert np.isnan(values[~sample["mask"].numpy()]).all()


def test_a_block_shorter_than_the_window_yields_nothing(tmp_path):
    root = _store(tmp_path, n_participants=2, persons_per_shard=2, n_days=3)
    dataset = _dataset(root, _config(root, window_len=7, pretrain_select_fraction=0.0, pretrain_held_out_fraction=0.0))
    assert list(dataset) == []


# --- guards -----------------------------------------------------------------


def test_a_gs_root_without_a_filesystem_raises_rather_than_reading_locally(tmp_path):
    """``pathlib`` would collapse ``gs://b/k`` to the relative path ``gs:/b/k``."""
    from riseup.preprocessing.io import paths

    with pytest.raises(ValueError, match="URI but no filesystem"):
        paths.location("gs://bucket/prefix")

    # paths.resolve is the entry point the reader uses, and it must NOT raise:
    # it is what supplies the filesystem in the first place.
    root, filesystem = paths.resolve("gs://bucket/prefix")
    assert root == "gs://bucket/prefix"
    assert filesystem is not None


def test_a_sharded_store_without_a_complete_marker_is_refused(tmp_path):
    root = _store(tmp_path, n_participants=4, persons_per_shard=2, n_days=5)
    marker = root / "wearables" / "epochs" / f"epoch_{HOURLY}s" / canonical.COMPLETE_MARKER
    marker.unlink()

    dataset = _dataset(root, _config(root, window_len=3, pretrain_select_fraction=0.0, pretrain_held_out_fraction=0.0))
    with pytest.raises(FileNotFoundError):
        next(iter(dataset))

    permissive = _dataset(
        root, _config(root, window_len=3, pretrain_select_fraction=0.0, pretrain_held_out_fraction=0.0, require_complete=False)
    )
    assert list(permissive), "require_complete=False should read the store anyway"


def test_an_episodic_root_refuses_a_block_that_would_span_two_deployments(tmp_path):
    root = _store(tmp_path, n_participants=2, persons_per_shard=2, n_days=5, regime="episodic")
    dataset = _dataset(
        root, _config(root, window_len=3, respect_sessions=False, pretrain_select_fraction=0.0, pretrain_held_out_fraction=0.0)
    )
    with pytest.raises(ValueError, match="episodic"):
        next(iter(dataset))


def test_a_span_that_is_not_a_whole_number_of_days_is_refused():
    with pytest.raises(ValueError, match="whole number of days"):
        reader._tensor(np.zeros((100, 2), dtype=np.float32), 0, 25, 24, 2)


# --- the args adapter -------------------------------------------------------


def test_config_from_args_falls_back_to_the_documented_defaults():
    import argparse

    config = reader.config_from_args(
        argparse.Namespace(data_root="data/AoU", max_gap_days=7, day_start_hour=0)
    )
    assert config.channels == reader.DEFAULT_CHANNELS
    assert config.max_gap_days == 7
    assert config.epoch_length_s == 3600


def test_the_gap_budget_has_no_default():
    """Value-deciding, so required everywhere it is read."""
    import argparse

    with pytest.raises(TypeError, match="max_gap_days"):
        reader.ReaderConfig(data_root="data/AoU")
    with pytest.raises(ValueError, match="max_gap_days is required"):
        reader.config_from_args(argparse.Namespace(data_root="data/AoU"))
    field = next(f for f in dataclasses.fields(reader.ReaderConfig) if f.name == "max_gap_days")
    assert field.default is dataclasses.MISSING and field.kw_only


def test_the_day_start_hour_has_no_default_and_is_a_whole_hour():
    """The hour a window's days start at decides which hours it holds, so it is required."""
    import argparse

    with pytest.raises(TypeError, match="day_start_hour"):
        reader.ReaderConfig(data_root="data/AoU", max_gap_days=7)
    with pytest.raises(ValueError, match="day_start_hour is required"):
        reader.config_from_args(argparse.Namespace(data_root="data/AoU", max_gap_days=7))
    field = next(f for f in dataclasses.fields(reader.ReaderConfig) if f.name == "day_start_hour")
    assert field.default is dataclasses.MISSING and field.kw_only
    for bad in (-1, 24, 12.0, True):
        with pytest.raises(ValueError, match="whole hour"):
            reader.ReaderConfig(data_root="data/AoU", max_gap_days=7, day_start_hour=bad)


def test_config_from_args_refuses_a_namespace_with_no_store():
    import argparse

    with pytest.raises(ValueError, match="data_root is required"):
        reader.config_from_args(argparse.Namespace())


def test_get_datasets_returns_three_loaders_over_one_store(tmp_path):
    import argparse

    root = _store(tmp_path, n_participants=8, persons_per_shard=2, n_days=6)
    args = argparse.Namespace(
        data_root=root,
        epoch_length_s=HOURLY,
        channels=["steps", "hr_avg"],
        window_len=3,
        step_size=1,
        max_gap_days=7,
        day_start_hour=0,
        pretrain_select_fraction=0.25,
        pretrain_held_out_fraction=0.25,
        seed=7,
        batch_size=4,
        num_workers=0,
    )
    train, val, test = reader.get_datasets(args)

    people = [set(d.dataset.participant_ids) for d in (train, val, test)]
    assert not people[0] & people[1] and not people[0] & people[2]
    batch = next(iter(train))
    assert batch["values"].shape == (4, 3, 24, 2)
    assert batch["mask"].dtype == torch.bool
    assert len(batch["participant_id"]) == 4


# --- what describe() says ---------------------------------------------------


def test_describe_reports_what_is_reachable_when_max_shards_caps_the_read(tmp_path):
    """🛑 A whole-split participant count beside a capped shard count is a lie.

    The whole split's count "across 2 shard(s)" under ``--max-shards 2`` would be
    two true numbers in a false sentence: the two shards hold far fewer people.
    """
    root = _store(tmp_path, n_participants=40, persons_per_shard=10)
    capped = _dataset(
        root, _config(root, pretrain_select_fraction=0.0, pretrain_held_out_fraction=0.0, max_shards=2)
    )

    assert capped.describe() == (
        "20 of 40 participants reachable -- 2 of 4 shard(s), capped by max_shards"
    )

    # And the count it reports is the one it actually reads.
    assert len({pid for pid, _, _ in _keys(capped)}) == 20


def test_describe_says_nothing_about_shards_it_does_not_skip(tmp_path):
    root = _store(tmp_path, n_participants=40, persons_per_shard=10)
    line = _dataset(root, _config(root, pretrain_select_fraction=0.0, pretrain_held_out_fraction=0.0)).describe()
    assert line == "40 participants across 4 shard(s)"


def test_describe_counts_exactly_however_few(tmp_path):
    """No floor in riseup/: eight participants are described as eight."""
    root = _store(tmp_path, n_participants=8, persons_per_shard=2)
    line = _dataset(root, _config(root, pretrain_select_fraction=0.0, pretrain_held_out_fraction=0.0)).describe()
    assert line == "8 participants across 4 shard(s)"


# --- governance -------------------------------------------------------------


@pytest.mark.parametrize(
    ("n", "expected"), [(0, "0"), (1, "≤20"), (19, "≤20"), (20, "≤20"), (21, "21"), (12_345, "12,345")]
)
def test_format_count_the_export_tool_withholds_a_count_from_one_to_the_floor(n, expected):
    assert schema.format_count(n) == expected


# --- resume -----------------------------------------------------------------


def test_a_recorded_position_continues_the_pass_exactly(tmp_path):
    root = _store(tmp_path, n_participants=6, persons_per_shard=2, n_days=6)
    config = _config(root, window_len=3, pretrain_select_fraction=0.0, pretrain_held_out_fraction=0.0)

    whole = _dataset(root, config)
    whole.set_epoch(2)
    everything = _keys(whole)

    for stop in (0, 1, 5, len(everything) - 1, len(everything)):
        first = _dataset(root, config)
        first.set_epoch(2)
        iterator = iter(first)
        head = [next(iterator) for _ in range(stop)]
        state = first.state_dict()

        second = _dataset(root, config)
        second.load_state_dict(state)
        tail = _keys(second)
        head_keys = [(s["participant_id"], s["block_id"], s["window_index"]) for s in head]
        assert head_keys + tail == everything, stop


def test_a_resumed_pass_does_not_read_the_shards_it_finished(tmp_path, monkeypatch):
    root = _store(tmp_path, n_participants=6, persons_per_shard=2, n_days=6)
    config = _config(root, window_len=3, pretrain_select_fraction=0.0, pretrain_held_out_fraction=0.0)
    dataset = _dataset(root, config)
    dataset.load_state_dict({"epoch": 0, "shards_done": 2, "windows_in_shard": 0})

    read = []
    original = dataset.hydrate_shard
    monkeypatch.setattr(dataset, "hydrate_shard", lambda shard: read.append(shard) or original(shard))
    list(dataset)
    assert len(read) == 1


def test_set_epoch_forgets_a_recorded_position(tmp_path):
    root = _store(tmp_path, n_participants=4, persons_per_shard=2, n_days=6)
    config = _config(root, window_len=3, pretrain_select_fraction=0.0, pretrain_held_out_fraction=0.0)
    dataset = _dataset(root, config)
    dataset.load_state_dict({"epoch": 0, "shards_done": 1, "windows_in_shard": 3})
    dataset.set_epoch(1)
    assert dataset.state_dict() == {"epoch": 1, "shards_done": 0, "windows_in_shard": 0}


# --- the fixed validation sample -----------------------------------------------------


def _validation(root, config, *, k, shards=None, batch_size=4, participant_ids=None):
    from riseup.preprocessing.io import paths

    resolved, filesystem = paths.resolve(config.data_root)
    index = reader.cohort_shards(resolved, epoch_length_s=config.epoch_length_s)
    ids = participant_ids or index["participant_id"].astype(str).tolist()
    held = sorted(int(s) for s in index.loc[index["participant_id"].isin(ids), "shard_idx"].unique())
    return reader.ValidationSample(
        config,
        ids,
        root=resolved,
        filesystem=filesystem,
        shard_index=index,
        deployment_regime=canonical.dataset_deployment_regime(resolved),
        shards=held if shards is None else shards,
        windows_per_participant=k,
        batch_size=batch_size,
    )


def _held_keys(validation):
    keys = []
    for batch in validation.batches():
        keys += list(zip(batch["participant_id"], batch["block_id"].tolist(),
                         batch["window_index"].tolist()))
    return keys


@pytest.mark.parametrize("target", [False, True])
def test_everything_held_is_exactly_what_the_iterator_yields(tmp_path, target):
    """k = 0 over every shard is the ``pretrain_select`` set's windows, no more, no fewer: the
    two readers share one definition of which windows exist."""
    root = _store(tmp_path, n_participants=8, persons_per_shard=2, n_days=9,
                  drop_hours={30, 31, 32})
    extra = dict(target_gap_days=0, target_horizon_days=1) if target else {}
    config = _config(root, window_len=3, **extra)
    ids = reader.split_for(config, [_label(p) for p in range(1, 9)])["pretrain_select"]
    validation = _validation(root, config, k=0, participant_ids=ids)
    assert sorted(_held_keys(validation)) == sorted(_keys(_dataset(root, config, ids)))
    batch = next(iter(validation.batches()))
    assert batch["values"].shape[1:] == (3, 24, 2)
    assert ("target_values" in batch) is target


def test_k_windows_per_participant_never_overlap_and_repeat_exactly(tmp_path):
    root = _store(tmp_path, n_participants=6, persons_per_shard=2, n_days=20)
    config = _config(root, window_len=3, pretrain_select_fraction=0.0, pretrain_held_out_fraction=0.0)
    validation = _validation(root, config, k=4)
    keys = _held_keys(validation)
    assert keys == _held_keys(validation) == _held_keys(_validation(root, config, k=4))
    assert validation.n_participants == 6 and validation.n_windows == 6 * 4
    for pid in {k[0] for k in keys}:
        starts = sorted(index for p, _, index in keys if p == pid)  # one block, step 1 day
        assert len(starts) == 4
        assert all(b - a >= 3 for a, b in zip(starts, starts[1:])), "overlapping windows"


def test_a_participant_with_too_few_windows_gives_what_they_have(tmp_path):
    """6 days hold two non-overlapping 3-day windows, and both are found."""
    root = _store(tmp_path, n_participants=2, persons_per_shard=2, n_days=6)
    config = _config(root, window_len=3, pretrain_select_fraction=0.0, pretrain_held_out_fraction=0.0)
    assert _validation(root, config, k=10).n_windows == 2 * 2


def test_the_sample_reads_only_its_shards_once_and_only_when_asked(tmp_path, monkeypatch):
    root = _store(tmp_path, n_participants=8, persons_per_shard=2, n_days=6)
    config = _config(root, window_len=3, pretrain_select_fraction=0.0, pretrain_held_out_fraction=0.0)
    validation = _validation(root, config, k=1, shards=[1, 3])
    read = []
    original = validation._dataset.hydrate_shard
    monkeypatch.setattr(validation._dataset, "hydrate_shard",
                        lambda shard: read.append(shard) or original(shard))
    assert read == []
    _held_keys(validation), _held_keys(validation)
    assert read == [1, 3]
    assert {p for p, _, _ in _held_keys(validation)} == {_label(3), _label(4), _label(7), _label(8)}


def test_a_single_file_store_is_one_shard(tmp_path):
    (tmp_path / "dataset_description.json").write_text(
        json.dumps({"Acronym": "test", "TabularFileFormat": "parquet"}), encoding="utf-8", newline="\n"
    )
    epochs = pd.concat([_epochs(1, n_days=6), _epochs(2, n_days=6)]).astype(schema.EPOCH_DTYPES)
    canonical.write_canonical_tables({"epochs": epochs}, tmp_path)
    config = _config(tmp_path, window_len=3, pretrain_select_fraction=0.0, pretrain_held_out_fraction=0.0)
    assert _validation(tmp_path, config, k=1, shards=[0]).n_windows == 2


def test_a_shard_that_holds_nobody_of_the_split_is_refused(tmp_path):
    root = _store(tmp_path, n_participants=4, persons_per_shard=2, n_days=6)
    config = _config(root, window_len=3, pretrain_select_fraction=0.0, pretrain_held_out_fraction=0.0)
    with pytest.raises(ValueError, match="hold no participant"):
        _validation(root, config, k=1, participant_ids=[_label(1)], shards=[0, 1])


def test_select_windows_draws_per_person_without_overlap():
    day = 86_400 * 10**9
    participant = np.array(["a"] * 5 + ["b"] * 2)
    start = np.array([0, 1, 2, 3, 4, 0, 10]) * day
    end = start + 3 * day
    picked = reader.select_windows(participant, start, end, k=2, seed=1)
    assert (participant[picked] == "a").sum() == 2 and (participant[picked] == "b").sum() == 2
    a = sorted(start[picked][participant[picked] == "a"] // day)
    assert a[1] - a[0] >= 3
    assert list(reader.select_windows(participant, start, end, k=0, seed=1)) == list(range(7))
    assert list(picked) == list(reader.select_windows(participant, start, end, k=2, seed=1))
    with pytest.raises(ValueError):
        reader.select_windows(participant, start, end, k=-1, seed=1)


def test_select_windows_does_not_start_everyone_on_the_same_weekday():
    """Tiling from each person's first window would put every
    pick at day 0, 7, 14...; a drawn start spreads the phase across people, and a
    person whose recording holds no more than k windows still gives all of them."""
    day = 86_400 * 10**9
    people = [f"p{i:02d}" for i in range(20)]
    participant = np.repeat(people, 54)  # 60 days, 7-day windows, daily steps
    start = np.tile(np.arange(54), 20) * day
    end = start + 7 * day
    picked = reader.select_windows(participant, start, end, k=4, seed=3)
    assert all((participant[picked] == p).sum() == 4 for p in people)
    phases = {int(s // day) % 7 for s in start[picked]}
    assert len(phases) > 1
    for p in people:  # one person's picks share a phase and never overlap
        mine = np.sort(start[picked][participant[picked] == p] // day)
        assert len({int(s) % 7 for s in mine}) == 1 and np.all(np.diff(mine) >= 7)
    assert list(picked) == list(reader.select_windows(participant, start, end, k=4, seed=3))

    short = np.arange(8) * day  # 14 days hold exactly two disjoint 7-day windows
    two = reader.select_windows(np.array(["s"] * 8), short, short + 7 * day, k=4, seed=3)
    assert list(short[two] // day) == [0, 7]
