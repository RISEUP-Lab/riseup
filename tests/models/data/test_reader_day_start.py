"""The day start hour: a window's slot ``k`` holds the epoch at ``window_start + k`` hours, at every hour.

At ``day_start_hour = h`` the reader's days are the stream's (``stream.window_date``): the day dated D holds
``[D - 1 + h, D + h)``, while the coverage blocks and the gap budget stay on calendar days. These tests compare
**every** slot of every window with the epoch row at that wall-clock time, never a sample of slots: a time axis
off by an hour anywhere is a different training set.
"""

import json

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from riseup.models.data import reader  # noqa: E402
from riseup.preprocessing import schema  # noqa: E402
from riseup.preprocessing.io import canonical  # noqa: E402
from tests.models.data.test_reader import HOURLY, _config, _dataset, _epochs  # noqa: E402

HOUR = pd.Timedelta(1, "h")
DAY = pd.Timedelta(1, "D")

#: Participant 1's record: a first day starting at 14:00, one dropped hour, a two-day hole the gap budget
#: bridges, a five-day hole it does not (so two blocks), and a last day ending at 09:00.
START = pd.Timestamp("2026-01-01 14:00")
N_HOURS = 16 * 24
MAX_GAP_DAYS = 2
#: Participant 1's blocks, as calendar days: the five-day hole of 10-14 January breaks the record.
BLOCKS = {
    ("sub-001", 0): (pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-09")),
    ("sub-001", 1): (pd.Timestamp("2026-01-15"), pd.Timestamp("2026-01-17")),
    ("sub-002", 0): (pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-08")),
}


def _dropped(offset: int) -> bool:
    stamp = START + offset * HOUR
    return (
        stamp == pd.Timestamp("2026-01-02 05:00")
        or pd.Timestamp("2026-01-05") <= stamp < pd.Timestamp("2026-01-07")
        or pd.Timestamp("2026-01-10") <= stamp < pd.Timestamp("2026-01-15")
        or stamp >= pd.Timestamp("2026-01-17 09:00")
    )


def _store(tmp_path):
    (tmp_path / "dataset_description.json").write_text(
        json.dumps({"Acronym": "test", "TabularFileFormat": "parquet", "DeploymentRegime": "continuous"}),
        encoding="utf-8", newline="\n",
    )
    # Steps unique per hour, so a value names the hour it came from.
    first = _epochs(1, n_days=16, start=str(START), steps_of=lambda h: 1000 + h,
                    drop_hours={h for h in range(N_HOURS) if _dropped(h)})
    second = _epochs(2, n_days=8, steps_of=lambda h: 5000 + h)
    # Wear in all three states: False in the small hours, <NA> at 20:00, True otherwise.
    hours = first["timestamp"].dt.hour
    first["wear_flag"] = pd.array(np.where(hours.isin([3, 4]), False, True), dtype="boolean")
    first.loc[hours == 20, "wear_flag"] = pd.NA
    epochs = pd.concat([first, second], ignore_index=True).astype(schema.EPOCH_DTYPES)
    canonical.write_canonical_tables({"epochs": epochs}, tmp_path, persons_per_shard=2)
    return tmp_path, epochs


def _expected_starts(first_date, last_date, *, hour: int, length: int) -> list[pd.Timestamp]:
    """Every window a block holds, written out independently of ``segments.window_extent``."""
    origin = first_date if hour == 0 else first_date - DAY + hour * HOUR
    end = last_date + DAY + hour * HOUR
    n_days = (end - origin) // DAY
    return [origin + k * DAY for k in range(n_days - length + 1)]


@pytest.mark.parametrize("length", [1, 3])
@pytest.mark.parametrize("hour", [0, 1, 12, 23])
def test_every_slot_of_every_window_is_the_epoch_at_that_hour(tmp_path, hour, length):
    root, epochs = _store(tmp_path)
    config = _config(root, window_len=length, max_gap_days=MAX_GAP_DAYS, day_start_hour=hour,
                     pretrain_select_fraction=0.0, pretrain_held_out_fraction=0.0)
    lookup = epochs.set_index(["participant_id", "timestamp"])[list(config.channels)]

    seen: dict[tuple[str, int], list[pd.Timestamp]] = {}
    for sample in _dataset(root, config):
        start = pd.Timestamp(sample["window_start_ns"], unit="ns")
        key = (sample["participant_id"], int(sample["block_id"]))
        seen.setdefault(key, []).append(start)
        values, mask = sample["values"].numpy(), sample["mask"].numpy()
        assert values.shape == (length, 24, 2)
        assert np.array_equal(mask, ~np.isnan(values))
        stamps = start + np.arange(length * 24) * HOUR
        index = pd.MultiIndex.from_arrays([[sample["participant_id"]] * len(stamps), stamps])
        expected = lookup.reindex(index).to_numpy(dtype=np.float32).reshape(length, 24, 2)
        np.testing.assert_array_equal(values, expected)

    assert set(seen) == set(BLOCKS)
    for key, (first_date, last_date) in BLOCKS.items():
        assert sorted(seen[key]) == _expected_starts(first_date, last_date, hour=hour, length=length)


@pytest.mark.parametrize("hour", [0, 12])
def test_one_day_windows_hold_every_recorded_hour_exactly_once(tmp_path, hour):
    """At ``length = 1``, step 1, the days of a block partition its hours: none is lost at the edges."""
    root, epochs = _store(tmp_path)
    config = _config(root, window_len=1, max_gap_days=MAX_GAP_DAYS, day_start_hour=hour,
                     pretrain_select_fraction=0.0, pretrain_held_out_fraction=0.0)
    held = np.concatenate([s["values"][..., 0].numpy().ravel() for s in _dataset(root, config)])
    held = np.sort(held[~np.isnan(held)])
    assert np.array_equal(held, np.sort(epochs["steps"].to_numpy(dtype=np.float32)))


def test_a_noon_window_starts_at_noon_and_is_dated_by_its_wake_day(tmp_path):
    root, _ = _store(tmp_path)
    config = _config(root, window_len=1, max_gap_days=MAX_GAP_DAYS, day_start_hour=12,
                     pretrain_select_fraction=0.0, pretrain_held_out_fraction=0.0)
    starts = sorted(
        pd.Timestamp(s["window_start_ns"], unit="ns")
        for s in _dataset(root, config) if s["participant_id"] == "sub-002"
    )
    # sub-002 is recorded from midnight 1 January to the end of 8 January: nine noon days, the first
    # holding only that first morning and the last only the last afternoon.
    assert starts[0] == pd.Timestamp("2025-12-31 12:00") and starts[-1] == pd.Timestamp("2026-01-08 12:00")
    assert len(starts) == 9 and all(s.hour == 12 for s in starts)


@pytest.mark.skipif(not (canonical.wearables_dir("data/AoU") / "epochs").exists(),
                    reason="needs the synthetic All of Us root, which the public tree leaves out")
def test_on_the_synthetic_aou_root_every_noon_slot_of_one_shard_is_its_epoch():
    config = reader.ReaderConfig(data_root="data/AoU", epoch_length_s=HOURLY, window_len=1, max_gap_days=7,
                                 day_start_hour=12, pretrain_select_fraction=0.0, pretrain_held_out_fraction=0.0, split_strategy="permutation")
    index = reader.cohort_shards("data/AoU", epoch_length_s=HOURLY)
    first = index.loc[index["shard_idx"] == index["shard_idx"].min(), "participant_id"].astype(str).tolist()
    dataset = _dataset("data/AoU", config, participant_ids=first)
    windows, values, mask, rows, _, _ = dataset.hydrate_shard(int(index["shard_idx"].min()))
    epochs = dataset._read_shard(int(index["shard_idx"].min()))

    assert (pd.DatetimeIndex(windows["window_start"]).hour == 12).all()
    slots = np.arange(24)
    stamps = (windows["window_start"].to_numpy("datetime64[ns]")[:, None]
              + slots[None, :] * np.timedelta64(1, "h")).ravel()
    where = (rows["row_start"].to_numpy(dtype=np.int64)[:, None] + slots[None, :]).ravel()
    keys = pd.MultiIndex.from_arrays([np.repeat(windows["participant_id"].to_numpy(), 24), stamps])
    expected = (epochs.set_index(["participant_id", "timestamp"])[list(config.channels)]
                .reindex(keys).to_numpy(dtype=np.float32))
    np.testing.assert_array_equal(values[where], expected)
    assert np.array_equal(mask[where], ~np.isnan(expected))


# --- what the batch carries beside the channels: flags and the recording span ---------------------------------


@pytest.mark.parametrize("hour", [0, 12])
def test_flags_are_wear_as_a_fact_and_in_span_is_the_blocks_extent(tmp_path, hour):
    root, epochs = _store(tmp_path)
    config = _config(root, window_len=1, max_gap_days=MAX_GAP_DAYS, day_start_hour=hour,
                     flag_channels=("wear_flag",), pretrain_select_fraction=0.0, pretrain_held_out_fraction=0.0)
    wear = epochs.set_index(["participant_id", "timestamp"])["wear_flag"]
    wear = pd.to_numeric(wear.astype("Float64"), errors="coerce").astype(np.float64)
    extent = {}
    for (pid, block), (first_date, last_date) in BLOCKS.items():
        mine = epochs.loc[(epochs["participant_id"] == pid)
                          & epochs["timestamp"].dt.normalize().between(first_date, last_date), "timestamp"]
        extent[(pid, block)] = (mine.min(), mine.max())

    for sample in _dataset(root, config):
        start = pd.Timestamp(sample["window_start_ns"], unit="ns")
        stamps = pd.DatetimeIndex(start + np.arange(24) * HOUR)
        keys = pd.MultiIndex.from_arrays([[sample["participant_id"]] * 24, stamps])
        expected_flags = wear.reindex(keys).to_numpy(dtype=np.float32).reshape(1, 24, 1)
        np.testing.assert_array_equal(sample["flags"].numpy(), expected_flags)
        first, last = extent[(sample["participant_id"], int(sample["block_id"]))]
        expected_span = np.asarray((stamps >= first) & (stamps <= last)).reshape(1, 24)
        assert np.array_equal(sample["in_span"].numpy(), expected_span)
        assert sample["values"].shape == (1, 24, 2)  # the flags never join the channels


def test_without_flag_channels_there_is_no_flags_key_and_in_span_is_still_there(tmp_path):
    root, _ = _store(tmp_path)
    config = _config(root, window_len=1, max_gap_days=MAX_GAP_DAYS, day_start_hour=12,
                     pretrain_select_fraction=0.0, pretrain_held_out_fraction=0.0)
    sample = next(iter(_dataset(root, config)))
    assert "flags" not in sample and sample["in_span"].shape == (1, 24)


@pytest.mark.parametrize("flags", [("hr_avg",), ("wear_flag", "wear_flag")])
def test_a_flag_that_is_also_a_channel_or_named_twice_is_refused(flags):
    with pytest.raises(ValueError, match="flag_channels must be distinct"):
        reader.ReaderConfig(data_root="x", max_gap_days=7, day_start_hour=0, flag_channels=flags)
