"""The densified payload, and the arithmetic that indexes into it.

The load-bearing assertions here are two. **Densification is information
preserving**: every non-null sparse value reappears, and the mask marks
exactly those slots. **Slicing equals filtering**: the rows a window's
arithmetic selects are the rows a timestamp filter would have selected. If
either fails, every window a model ever sees is quietly wrong.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing.windowing import dense, segments


def _epochs(
    start="2026-01-01",
    n_days=3,
    epoch_length_s=3600,
    participant_id="sub-001",
    session_id="ses-001",
    drop=(),
):
    """A dense hourly epoch table, minus the slot offsets in ``drop``."""
    per_day = dense.epochs_per_day(epoch_length_s)
    n = n_days * per_day
    stamps = pd.date_range(start, periods=n, freq=f"{epoch_length_s}s")
    keep = [i for i in range(n) if i not in set(drop)]
    return pd.DataFrame(
        {
            "participant_id": pd.array([participant_id] * len(keep), dtype="string"),
            "session_id": pd.array([session_id] * len(keep), dtype="string"),
            "timestamp": stamps[keep],
            "steps": np.arange(len(keep), dtype=float),
            "hr_avg": np.arange(len(keep), dtype=float) + 100.0,
        }
    )


def _layout(epochs, *, epoch_length_s=3600, max_gap_days=30):
    days = segments.recorded_days_from_epochs(epochs)
    blocks = segments.find_coverage_blocks(days, max_gap_days=max_gap_days)
    return dense.plan_dense_layout(blocks, epoch_length_s=epoch_length_s, day_start_hour=0)


# --- epochs_per_day / layout ------------------------------------------------


@pytest.mark.parametrize("length_s, expected", [(3600, 24), (60, 1440), (1800, 48), (900, 96)])
def test_epochs_per_day_tiles_the_day(length_s, expected):
    assert dense.epochs_per_day(length_s) == expected


@pytest.mark.parametrize("length_s", [0, -60, 7, 3500])
def test_a_resolution_that_does_not_tile_a_day_raises(length_s):
    """Without a whole number of epochs per day the day axis stops being an
    integer index, and every guarantee in the module dissolves."""
    with pytest.raises(ValueError, match="divide"):
        dense.epochs_per_day(length_s)


def test_the_length_of_a_day_is_written_once_in_preprocessing():
    """``dense.SECONDS_PER_DAY`` is the one 86 400 in the package's code (docstrings aside), and
    the label join counts days in the same ``dense.NS_PER_DAY``, so the two day indices agree."""
    import ast
    import inspect
    import pathlib

    from riseup.preprocessing import labeling

    package = pathlib.Path(inspect.getfile(labeling)).parent
    source = pathlib.Path(inspect.getfile(dense))
    (defined_at,) = [node.lineno for node in ast.walk(ast.parse(source.read_text(encoding="utf-8")))
                     if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == "SECONDS_PER_DAY"]
    spelled = [
        f"{path.relative_to(package.parent)}:{node.lineno}"
        for path in sorted(package.rglob("*.py"))
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Constant) and type(node.value) is int and node.value == 86_400
        and (path, node.lineno) != (source, defined_at)
    ]
    assert spelled == []
    assert labeling.NS_PER_DAY is dense.NS_PER_DAY
    assert dense.NS_PER_DAY == dense.SECONDS_PER_DAY * 10**9


def test_layout_assigns_contiguous_non_overlapping_row_ranges():
    epochs = pd.concat([_epochs(n_days=3), _epochs(n_days=5, participant_id="sub-002")])
    layout = _layout(epochs)
    assert list(layout["n_slots"]) == [3 * 24, 5 * 24]
    assert list(layout["row_start"]) == [0, 72]
    assert list(layout["row_stop"]) == [72, 192]
    assert dense.dense_length(layout) == 192


def test_layout_reserves_slots_for_bridged_days_too():
    """A bridged gap is allocated, then left masked -- that is what makes the
    day axis an integer index rather than a search."""
    epochs = _epochs(n_days=1)
    later = _epochs(start="2026-01-03", n_days=1)
    layout = _layout(pd.concat([epochs, later]), max_gap_days=1)
    assert len(layout) == 1
    assert layout.loc[0, "n_days"] == 3
    assert layout.loc[0, "n_slots"] == 72


# --- hydration --------------------------------------------------------------


def test_densification_is_information_preserving():
    epochs = _epochs(n_days=3)
    layout = _layout(epochs)
    values, mask = dense.hydrate_epochs(
        epochs, layout, channels=["steps", "hr_avg"], epoch_length_s=3600
    )
    assert mask.sum() == epochs[["steps", "hr_avg"]].notna().to_numpy().sum()
    np.testing.assert_array_equal(np.sort(values[:, 0][mask[:, 0]]), np.sort(epochs["steps"]))
    np.testing.assert_array_equal(np.sort(values[:, 1][mask[:, 1]]), np.sort(epochs["hr_avg"]))


def test_an_unreported_hour_is_masked_not_zero():
    """The failure this whole package guards against: absence must not read
    as a measured value."""
    epochs = _epochs(n_days=1, drop=(5, 6, 7))
    values, mask = dense.hydrate_epochs(
        _epochs(n_days=1, drop=(5, 6, 7)), _layout(epochs), channels=["steps"], epoch_length_s=3600
    )
    assert not mask[5:8, 0].any()
    assert np.isnan(values[5:8, 0]).all()
    assert mask[[0, 1, 2, 3, 4, 8]].all()


def test_a_null_value_is_masked_even_though_its_row_exists():
    """Row presence and value presence are different questions."""
    epochs = _epochs(n_days=1)
    epochs.loc[3, "steps"] = np.nan
    values, mask = dense.hydrate_epochs(
        epochs, _layout(epochs), channels=["steps", "hr_avg"], epoch_length_s=3600
    )
    assert not mask[3, 0]      # steps missing
    assert mask[3, 1]          # hr on the same row is not


def test_a_partial_first_day_is_padded_not_discarded():
    """complete_day_range would drop this day entirely; the DL path keeps it
    and lets the mask say which hours were real. An E4 runs about two days on
    one charge, so discarding partial days would discard most of a cohort."""
    epochs = _epochs(n_days=2, drop=tuple(range(0, 14)))  # starts 14:00 day 1
    layout = _layout(epochs)
    assert layout.loc[0, "n_days"] == 2
    values, mask = dense.hydrate_epochs(epochs, layout, channels=["steps"], epoch_length_s=3600)
    assert len(values) == 48
    assert not mask[:14, 0].any()
    assert mask[14:48, 0].all()


def _local_hours(day: str, *, tz: str = "Europe/London") -> pd.DataFrame:
    """Every real hour whose local date is the day before ``day``, ``day`` or the day after, stamped as a device on
    local time stamps it: its wall-clock time, naive (the canonical timestamps' convention). ``steps`` counts the
    real hours, so each row's value says which hour it was."""
    first = pd.Timestamp(day) - pd.Timedelta(days=1)
    instants = pd.date_range(first.tz_localize(tz), (first + pd.Timedelta(days=3)).tz_localize(tz),
                             freq="1h", inclusive="left")
    naive = instants.tz_convert(tz).tz_localize(None)
    return pd.DataFrame({
        "participant_id": pd.array(["sub-001"] * len(naive), dtype="string"),
        "session_id": pd.array(["ses-001"] * len(naive), dtype="string"),
        "timestamp": naive,
        "steps": np.arange(len(naive), dtype=float),
    })


def test_a_spring_forward_day_keeps_its_24_slots_and_masks_the_hour_that_never_happened():
    """Europe/London, 29 March 2026: 01:00 never happens, so the local day has 23 rows. It still gets
    ``epochs_per_day`` slots (the tensor stays rectangular), and the hour with no row is masked, never filled."""
    epochs = _local_hours("2026-03-29")
    assert len(epochs) == 24 + 23 + 24
    values, mask = dense.hydrate_epochs(epochs, _layout(epochs), channels=["steps"], epoch_length_s=3600)
    assert values.shape == (72, 1) and mask.sum() == 71
    (missing,) = np.flatnonzero(~mask[:, 0])
    assert missing == 24 + 1  # the change day's 01:00 slot
    assert np.isnan(values[missing, 0])


def test_a_fall_back_day_keeps_its_24_slots_and_its_repeated_hour_overwrites_the_first_unmasked():
    """Europe/London, 25 October 2026: 01:00 happens twice, so the local day has 25 rows and 24 distinct naive
    times. Hydration has one slot for both: the later row's value overwrites the earlier one, and the mask, which
    records which slots were written, looks like a complete day. The day shows nowhere in the dense array; what
    keeps the repeated time out is the canonical epochs gate, whose key ``(participant_id, timestamp)`` refuses a
    duplicate, and ``dst_affected`` in the window quality tables, where the recording declares a timezone, is
    what flags such a window."""
    epochs = _local_hours("2026-10-25")
    assert len(epochs) == 24 + 25 + 24 and epochs["timestamp"].nunique() == 72
    values, mask = dense.hydrate_epochs(epochs, _layout(epochs), channels=["steps"], epoch_length_s=3600)
    assert values.shape == (72, 1) and mask.sum() == 72  # 73 rows, 72 slots written, none masked
    repeated = 24 + 1  # the change day's 01:00 slot
    assert values[repeated, 0] == 26.0  # the second 01:00 (the 27th real hour), not the first (26th, value 25)
    assert values[repeated + 1, 0] == 27.0  # 02:00 follows it


def test_hydration_can_be_streamed_in_batches():
    """Allocate once against the whole layout, fill per participant batch --
    what makes a cohort-scale hydration possible at all."""
    a, b = _epochs(n_days=3), _epochs(n_days=3, participant_id="sub-002")
    layout = _layout(pd.concat([a, b]))
    values = mask = None
    for batch in (a, b):
        values, mask = dense.hydrate_epochs(
            batch, layout, channels=["steps"], epoch_length_s=3600, values=values, mask=mask
        )
    whole_v, whole_m = dense.hydrate_epochs(
        pd.concat([a, b]), layout, channels=["steps"], epoch_length_s=3600
    )
    np.testing.assert_array_equal(mask, whole_m)
    np.testing.assert_array_equal(np.nan_to_num(values, nan=-1), np.nan_to_num(whole_v, nan=-1))


def test_rows_outside_every_block_are_dropped_not_misplaced():
    """A day in a gap `max_gap_days` refused to bridge belongs to no block."""
    near = _epochs(n_days=1)
    far = _epochs(start="2026-06-01", n_days=1)
    layout = _layout(near, max_gap_days=0)  # layout knows only the first block
    values, mask = dense.hydrate_epochs(
        pd.concat([near, far]), layout, channels=["steps"], epoch_length_s=3600
    )
    assert mask.sum() == 24


def test_overlapping_blocks_are_refused_rather_than_double_written():
    """Two sessions on one calendar day would match an epoch row twice and the
    second write would silently win."""
    morning = _epochs(n_days=1, session_id="ses-A", drop=tuple(range(12, 24)))
    evening = _epochs(n_days=1, session_id="ses-B", drop=tuple(range(0, 12)))
    epochs = pd.concat([morning, evening])
    days = segments.recorded_days_from_epochs(epochs)
    blocks = segments.find_coverage_blocks(days, max_gap_days=0, respect_sessions=True)
    layout = dense.plan_dense_layout(blocks, epoch_length_s=3600, day_start_hour=0)
    # Same participant, same day, two blocks -- the ambiguity the guard exists for.
    assert len(layout) == 2
    stripped = epochs.drop(columns=["session_id"])
    with pytest.raises(ValueError, match="more than one coverage block"):
        dense.hydrate_epochs(stripped, layout, channels=["steps"], epoch_length_s=3600)


def test_an_undeclared_channel_raises():
    epochs = _epochs(n_days=1)
    with pytest.raises(ValueError, match="channels not found"):
        dense.hydrate_epochs(epochs, _layout(epochs), channels=["enmo"], epoch_length_s=3600)


def test_a_mis_shaped_destination_raises():
    epochs = _epochs(n_days=1)
    layout = _layout(epochs)
    with pytest.raises(ValueError, match="expected"):
        dense.hydrate_epochs(
            epochs, layout, channels=["steps"], epoch_length_s=3600,
            values=np.zeros((5, 1)), mask=np.zeros((5, 1), bool),
        )


def test_describe_allocation_states_the_cost_before_paying_it():
    layout = _layout(_epochs(n_days=3))
    text = dense.describe_allocation(layout, n_channels=2)
    assert "72 slots" in text and "GiB" in text


# --- span_rows: the arithmetic ---------------------------------------------


def test_slicing_equals_filtering():
    """THE assertion. Everything downstream is a slice, so a slice that
    disagrees with a timestamp filter is a silently wrong training set."""
    epochs = _epochs(n_days=10, drop=(3, 40, 41, 100))
    layout = _layout(epochs)
    values, _ = dense.hydrate_epochs(
        epochs, layout, channels=["steps"], epoch_length_s=3600
    )
    windows = segments.enumerate_windows(layout, length=3, step_size=1, day_start_hour=0)
    rows = dense.span_rows(windows, layout, epoch_length_s=3600)

    for i in range(len(windows)):
        w, r = windows.iloc[i], rows.iloc[i]
        sliced = values[int(r["row_start"]):int(r["row_stop"]), 0]
        assert len(sliced) == 3 * 24
        filtered = epochs.loc[
            (epochs["timestamp"] >= w["window_start"]) & (epochs["timestamp"] < w["window_end"]),
            "steps",
        ]
        np.testing.assert_array_equal(np.sort(sliced[~np.isnan(sliced)]), np.sort(filtered))


def test_the_target_span_resolves_with_the_same_function():
    """One enumeration, two questions -- input and target differ only in which
    columns span_rows is pointed at."""
    epochs = _epochs(n_days=10)
    layout = _layout(epochs)
    windows = segments.enumerate_windows(
        layout, length=7, step_size=1, target_gap_days=0, target_horizon_days=1, day_start_hour=0
    )
    inputs = dense.span_rows(windows, layout, epoch_length_s=3600)
    targets = dense.span_rows(
        windows, layout, epoch_length_s=3600,
        start_column="target_start", end_column="target_end",
    )
    usable = windows["has_target"].to_numpy()
    # The target day begins exactly where the input window ends.
    np.testing.assert_array_equal(
        inputs.loc[usable, "row_stop"].to_numpy(), targets.loc[usable, "row_start"].to_numpy()
    )
    assert (targets.loc[usable, "row_stop"] - targets.loc[usable, "row_start"] == 24).all()


def test_a_span_with_no_target_resolves_to_null_not_a_plausible_slice():
    epochs = _epochs(n_days=8)
    layout = _layout(epochs)
    windows = segments.enumerate_windows(
        layout, length=7, step_size=1, target_gap_days=0, target_horizon_days=1, day_start_hour=0
    )
    targets = dense.span_rows(
        windows, layout, epoch_length_s=3600,
        start_column="target_start", end_column="target_end",
    )
    unusable = ~windows["has_target"].to_numpy()
    assert unusable.any()
    assert targets.loc[unusable, "row_start"].isna().all()


def test_row_bounds_are_pure_arithmetic_at_60s_too():
    epochs = _epochs(n_days=4, epoch_length_s=60)
    layout = _layout(epochs, epoch_length_s=60)
    windows = segments.enumerate_windows(layout, length=2, step_size=1, day_start_hour=0)
    rows = dense.span_rows(windows, layout, epoch_length_s=60)
    assert list(rows["row_start"]) == [0, 1440, 2880]
    assert (rows["row_stop"] - rows["row_start"] == 2 * 1440).all()


def test_a_day_carrying_two_sessions_loses_no_epoch_row():
    """The silent data loss the block session reduction used to cause.

    `hydrate_epochs` adds `session_id` to its merge keys once EVERY block
    carries one. So a block that wrongly claimed a single session (an
    earlier dedup bug in `_agree_or_null_sessions`) made the other
    session's rows match no block, and the inner join dropped them into
    `mask=0` -- indistinguishable from "the device was not recording".
    Measured on this exact fixture before the fix: 34 of 45 rows survived.

    The guard is here rather than only in test_segments.py because this is where
    the damage was, and because it holds whatever the cause: every epoch row a
    layout covers must land.
    """
    rows = [("p1", "ses-A", ts)
            for ts in pd.date_range("2024-01-01 00:00", "2024-01-02 09:00", freq="h")]
    rows += [("p1", "ses-B", ts)
             for ts in pd.date_range("2024-01-02 10:00", "2024-01-02 20:00", freq="h")]
    epochs = pd.DataFrame(rows, columns=["participant_id", "session_id", "timestamp"])
    epochs = epochs.astype({"participant_id": "string", "session_id": "string"})
    epochs["epoch_length_s"] = 3600
    epochs["steps"] = 1.0

    blocks = segments.find_coverage_blocks(
        segments.recorded_days_from_epochs(epochs),
        max_gap_days=1,
        respect_sessions=False,
    )
    # ses-B lives entirely inside a day ses-A also touches, so the block spans
    # both and cannot name one.
    assert pd.isna(blocks.loc[0, "session_id"])

    layout = dense.plan_dense_layout(blocks, epoch_length_s=3600, day_start_hour=0)
    values, mask = dense.hydrate_epochs(
        epochs, layout, channels=["steps"], epoch_length_s=3600
    )
    assert int(mask.sum()) == len(epochs), (
        f"{len(epochs) - int(mask.sum())} epoch row(s) vanished into mask=0"
    )


# --- span_mask: inside the block's recording span ----------------------------


def _layout_at(epochs, *, hour, max_gap_days=30):
    days = segments.recorded_days_from_epochs(epochs)
    blocks = segments.find_coverage_blocks(days, max_gap_days=max_gap_days)
    return dense.plan_dense_layout(blocks, epoch_length_s=3600, day_start_hour=hour)


@pytest.mark.parametrize("hour", [0, 12])
def test_a_slot_is_in_span_between_its_blocks_first_and_last_epoch_row(hour):
    """A partial first and last day, a dropped hour inside, and two blocks: the span is exactly the rows' extent."""
    first = _epochs(start="2026-01-01", n_days=3, drop=range(0, 14))   # starts 14:00
    first = first.loc[first["timestamp"] != pd.Timestamp("2026-01-02 05:00")]
    second = _epochs(start="2026-01-10", n_days=2, drop=range(33, 48))  # ends 08:00 on day 2
    epochs = pd.concat([first, second], ignore_index=True)
    layout = _layout_at(epochs, hour=hour, max_gap_days=1)
    assert len(layout) == 2
    span = dense.span_mask(epochs, layout, epoch_length_s=3600)

    for _, block in layout.iterrows():
        slots = block["origin"] + np.arange(block["n_slots"]) * pd.Timedelta(1, "h")
        mine = epochs.loc[(epochs["timestamp"].dt.normalize() >= block["first_date"])
                          & (epochs["timestamp"].dt.normalize() <= block["last_date"]), "timestamp"]
        expected = (slots >= mine.min()) & (slots <= mine.max())
        assert np.array_equal(span[block["row_start"]:block["row_stop"]], np.asarray(expected))


def test_span_mask_streams_by_participant_batch():
    epochs = pd.concat(
        [_epochs(participant_id="sub-001", drop=range(0, 9)), _epochs(participant_id="sub-002", drop=range(60, 72))],
        ignore_index=True,
    )
    layout = _layout_at(epochs, hour=12)
    whole = dense.span_mask(epochs, layout, epoch_length_s=3600)
    batched = None
    for pid in ("sub-002", "sub-001"):
        batched = dense.span_mask(epochs.loc[epochs["participant_id"] == pid], layout,
                                  epoch_length_s=3600, span=batched)
    assert np.array_equal(whole, batched)
    assert whole.sum() == len(epochs)  # no hole inside either block: every in-span slot has its row
