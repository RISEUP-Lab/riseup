"""Coverage blocks and window enumeration.

The properties here are the ones the whole segmentation design rests on: a
window never crosses a block boundary, `window_index` is contiguous in time
within a block, and enumeration is pure arithmetic over the block table --
so changing `length` or the target horizon is another call, never a rebuild.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing.windowing import segments


def _days(spec: dict[str, list[str]], sessions: dict[str, str] | None = None) -> pd.DataFrame:
    """Recorded days from {participant_id: [ISO dates]}."""
    rows = []
    for pid, dates in spec.items():
        for date in dates:
            row = {"participant_id": pid, "date": pd.Timestamp(date)}
            if sessions is not None:
                row["session_id"] = sessions.get(f"{pid}|{date}")
            rows.append(row)
    columns = ["participant_id", "date"] + (["session_id"] if sessions is not None else [])
    frame = pd.DataFrame(rows, columns=columns)
    frame["participant_id"] = frame["participant_id"].astype("string")
    frame["date"] = pd.to_datetime(frame["date"])
    if sessions is not None:
        frame["session_id"] = frame["session_id"].astype("string")
    return frame


def _run(start: str, n: int) -> list[str]:
    return [str(d.date()) for d in pd.date_range(start, periods=n, freq="D")]


# --- find_coverage_blocks ---------------------------------------------------


def test_a_contiguous_record_is_one_block():
    blocks = segments.find_coverage_blocks(_days({"sub-001": _run("2026-01-01", 10)}), max_gap_days=0)
    assert len(blocks) == 1
    assert blocks.loc[0, "n_days"] == 10
    assert blocks.loc[0, "n_recorded_days"] == 10
    assert blocks.loc[0, "block_id"] == 0
    assert blocks.loc[0, "first_date"] == pd.Timestamp("2026-01-01")
    assert blocks.loc[0, "last_date"] == pd.Timestamp("2026-01-10")


def test_a_gap_wider_than_the_budget_splits_the_block():
    # Two missing days (01-06, 01-07) between the runs.
    days = _days({"sub-001": _run("2026-01-01", 5) + _run("2026-01-08", 5)})
    assert len(segments.find_coverage_blocks(days, max_gap_days=1)) == 2
    assert len(segments.find_coverage_blocks(days, max_gap_days=2)) == 1


def test_max_gap_days_counts_missing_days_not_the_step():
    """The budget is 'how many days may be absent', not 'how far apart'."""
    days = _days({"sub-001": ["2026-01-01", "2026-01-03"]})  # 01-02 missing
    assert len(segments.find_coverage_blocks(days, max_gap_days=0)) == 2
    assert len(segments.find_coverage_blocks(days, max_gap_days=1)) == 1


def test_a_bridged_gap_is_visible_as_density_not_hidden():
    """Bridging must not erase the fact that something was bridged."""
    days = _days({"sub-001": ["2026-01-01", "2026-01-03"]})
    block = segments.find_coverage_blocks(days, max_gap_days=1).iloc[0]
    assert block["n_days"] == 3          # the span, what a payload allocates
    assert block["n_recorded_days"] == 2  # what actually carried data


def test_participants_never_share_a_block():
    days = _days({"sub-001": _run("2026-01-01", 3), "sub-002": _run("2026-01-01", 3)})
    blocks = segments.find_coverage_blocks(days, max_gap_days=30)
    assert len(blocks) == 2
    assert set(blocks["participant_id"]) == {"sub-001", "sub-002"}
    # block_id restarts per participant.
    assert list(blocks["block_id"]) == [0, 0]


def test_block_id_is_sequential_within_participant():
    days = _days({"sub-001": _run("2026-01-01", 2) + _run("2026-02-01", 2) + _run("2026-03-01", 2)})
    blocks = segments.find_coverage_blocks(days, max_gap_days=0)
    assert list(blocks["block_id"]) == [0, 1, 2]


def test_abutting_sessions_still_break_the_block():
    """Two deployments that happen to touch are still two deployments."""
    sessions = {f"sub-001|{d}": ("ses-A" if i < 3 else "ses-B") for i, d in enumerate(_run("2026-01-01", 6))}
    days = _days({"sub-001": _run("2026-01-01", 6)}, sessions=sessions)
    assert len(segments.find_coverage_blocks(days, max_gap_days=0, respect_sessions=True)) == 2
    assert len(segments.find_coverage_blocks(days, max_gap_days=0, respect_sessions=False)) == 1


def test_a_null_session_is_one_unnamed_group_not_one_per_day():
    """The sentinel must not shatter a participant into single-day blocks."""
    days = _days({"sub-001": _run("2026-01-01", 5)}, sessions={})
    blocks = segments.find_coverage_blocks(days, max_gap_days=0, respect_sessions=True)
    assert len(blocks) == 1
    assert pd.isna(blocks.loc[0, "session_id"])


def test_sessions_disagreeing_inside_one_block_collapse_to_na():
    """<NA> means 'the sessions disagree', never 'no session'."""
    sessions = {f"sub-001|{d}": ("ses-A" if i < 3 else "ses-B") for i, d in enumerate(_run("2026-01-01", 6))}
    days = _days({"sub-001": _run("2026-01-01", 6)}, sessions=sessions)
    blocks = segments.find_coverage_blocks(days, max_gap_days=0, respect_sessions=False)
    assert len(blocks) == 1
    assert pd.isna(blocks.loc[0, "session_id"])


def test_duplicate_and_unsorted_days_are_tolerated():
    days = _days({"sub-001": ["2026-01-03", "2026-01-01", "2026-01-02", "2026-01-01"]})
    blocks = segments.find_coverage_blocks(days, max_gap_days=0)
    assert len(blocks) == 1
    assert blocks.loc[0, "n_recorded_days"] == 3


def test_empty_input_returns_a_typed_empty_frame():
    blocks = segments.find_coverage_blocks(_days({}), max_gap_days=0)
    assert len(blocks) == 0
    assert list(blocks.columns) == segments.BLOCK_COLUMNS


def test_negative_max_gap_days_raises():
    with pytest.raises(ValueError, match="non-negative"):
        segments.find_coverage_blocks(_days({"sub-001": ["2026-01-01"]}), max_gap_days=-1)


def test_missing_required_column_raises():
    with pytest.raises(ValueError, match="missing required column"):
        segments.find_coverage_blocks(pd.DataFrame({"participant_id": ["a"]}), max_gap_days=0)


# --- enumerate_windows ------------------------------------------------------


def _one_block(n_days: int) -> pd.DataFrame:
    return segments.find_coverage_blocks(
        _days({"sub-001": _run("2026-01-01", n_days)}), max_gap_days=0
    )


def test_window_count_is_the_stride_arithmetic():
    blocks = _one_block(10)
    assert len(segments.enumerate_windows(blocks, length=7, step_size=1, day_start_hour=0)) == 4
    assert len(segments.enumerate_windows(blocks, length=7, step_size=7, day_start_hour=0)) == 1
    assert len(segments.enumerate_windows(blocks, length=1, step_size=1, day_start_hour=0)) == 10


def test_a_block_shorter_than_the_window_yields_nothing():
    windows = segments.enumerate_windows(_one_block(3), length=7, step_size=1, day_start_hour=0)
    assert len(windows) == 0
    assert list(windows.columns) == segments.WINDOW_COLUMNS


def test_no_window_ever_crosses_a_block_boundary():
    """The property session-bounding and gap-bounding exist to guarantee."""
    days = _days({"sub-001": _run("2026-01-01", 10) + _run("2026-06-01", 10)})
    blocks = segments.find_coverage_blocks(days, max_gap_days=1)
    windows = segments.enumerate_windows(blocks, length=7, step_size=1, day_start_hour=0)
    bounds = blocks.set_index("block_id")
    for _, w in windows.iterrows():
        block = bounds.loc[w["block_id"]]
        assert w["window_start"] >= block["first_date"]
        assert w["window_end"] <= block["last_date"] + np.timedelta64(1, "D")


def test_window_index_is_contiguous_and_time_ordered_within_each_block():
    """What a recursive model walks: i-1 is the previous window, always."""
    days = _days({"sub-001": _run("2026-01-01", 10) + _run("2026-06-01", 10)})
    blocks = segments.find_coverage_blocks(days, max_gap_days=1)
    windows = segments.enumerate_windows(blocks, length=3, step_size=1, day_start_hour=0)
    for block_id, group in windows.groupby("block_id"):
        group = group.sort_values("window_start")
        assert list(group["window_index"]) == list(range(len(group)))
        assert group["window_start"].is_monotonic_increasing


def test_window_uid_is_a_dense_range_and_participants_are_contiguous_in_it():
    """Contiguous per-participant uid ranges are what make a subject-level
    split, and participant-blocked shuffling, slicing rather than a groupby."""
    days = _days({p: _run("2026-01-01", 10) for p in ("sub-003", "sub-001", "sub-002")})
    blocks = segments.find_coverage_blocks(days, max_gap_days=0)
    windows = segments.enumerate_windows(blocks, length=7, step_size=1, day_start_hour=0)
    assert list(windows["window_uid"]) == list(range(len(windows)))
    for _, group in windows.groupby("participant_id"):
        uids = np.sort(group["window_uid"].to_numpy())
        assert np.array_equal(uids, np.arange(uids[0], uids[0] + len(uids)))


def test_windows_tile_exactly_when_step_equals_length():
    windows = segments.enumerate_windows(_one_block(9), length=3, step_size=3, day_start_hour=0)
    assert list(windows["window_start"]) == [
        pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-04"), pd.Timestamp("2026-01-07")
    ]
    assert (windows["window_end"] - windows["window_start"] == np.timedelta64(3, "D")).all()


def test_target_span_follows_the_input_span_by_the_gap():
    windows = segments.enumerate_windows(
        _one_block(10), length=7, step_size=1, target_gap_days=0, target_horizon_days=1, day_start_hour=0
    )
    first = windows.iloc[0]
    assert first["window_end"] == pd.Timestamp("2026-01-08")
    assert first["target_start"] == pd.Timestamp("2026-01-08")
    assert first["target_end"] == pd.Timestamp("2026-01-09")


def test_the_last_window_of_a_block_has_no_target():
    """Usable for masked reconstruction, not for forecasting -- a filter, not
    a dropped row, so one enumeration serves both regimes."""
    windows = segments.enumerate_windows(
        _one_block(10), length=7, step_size=1, target_gap_days=0, target_horizon_days=1, day_start_hour=0
    )
    assert list(windows["has_target"]) == [True, True, True, False]


def test_no_target_requested_leaves_the_target_columns_null():
    windows = segments.enumerate_windows(_one_block(10), length=7, step_size=1, day_start_hour=0)
    assert windows["target_start"].isna().all()
    assert windows["target_end"].isna().all()
    assert not windows["has_target"].any()


def test_changing_the_horizon_does_not_change_the_input_spans():
    """The point of enumerating rather than materialising: a different task
    reads the same blocks and gets the same windows."""
    blocks = _one_block(20)
    a = segments.enumerate_windows(blocks, length=7, step_size=1, day_start_hour=0)
    b = segments.enumerate_windows(
        blocks, length=7, step_size=1, target_gap_days=0, target_horizon_days=3, day_start_hour=0
    )
    pd.testing.assert_series_equal(a["window_start"], b["window_start"])
    pd.testing.assert_series_equal(a["window_end"], b["window_end"])


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(length=0, step_size=1), "at least 1 day"),
        (dict(length=7, step_size=0), "0 < step_size"),
        (dict(length=7, step_size=8), "0 < step_size"),
        (dict(length=7, step_size=1, target_gap_days=0), "given together"),
        (dict(length=7, step_size=1, target_horizon_days=1), "given together"),
        (dict(length=7, step_size=1, target_gap_days=-1, target_horizon_days=1), "non-negative"),
        (dict(length=7, step_size=1, target_gap_days=0, target_horizon_days=0), "at least 1 day"),
    ],
)
def test_invalid_parameters_raise(kwargs, match):
    with pytest.raises(ValueError, match=match):
        segments.enumerate_windows(_one_block(10), **kwargs, day_start_hour=0)


def test_length_one_is_legal_because_some_devices_cannot_do_better():
    """An E4 battery lasts about two days; length=1 is the only usable window there."""
    windows = segments.enumerate_windows(_one_block(3), length=1, step_size=1, day_start_hour=0)
    assert len(windows) == 3
    assert (windows["window_end"] - windows["window_start"] == np.timedelta64(1, "D")).all()


# --- the day start hour -------------------------------------------------------


def test_at_midnight_the_extent_is_the_blocks_calendar_span():
    blocks = _one_block(10)
    extent = segments.window_extent(blocks, day_start_hour=0)
    assert (extent["origin"] == blocks["first_date"]).all()
    assert (extent["end"] == blocks["last_date"] + pd.Timedelta(1, "D")).all()
    assert (extent["n_window_days"] == blocks["n_days"]).all()


@pytest.mark.parametrize("hour", [1, 12, 23])
def test_at_another_hour_the_extent_gains_a_day_holding_the_first_morning_and_last_afternoon(hour):
    blocks = _one_block(10)
    extent = segments.window_extent(blocks, day_start_hour=hour)
    shift = pd.Timedelta(hour, "h")
    assert (extent["origin"] == blocks["first_date"] - pd.Timedelta(1, "D") + shift).all()
    assert (extent["end"] == blocks["last_date"] + pd.Timedelta(1, "D") + shift).all()
    assert (extent["n_window_days"] == blocks["n_days"] + 1).all()

    windows = segments.enumerate_windows(blocks, length=7, step_size=1, day_start_hour=hour)
    assert len(windows) == 10 + 1 - 7 + 1
    assert (pd.DatetimeIndex(windows["window_start"]).hour == hour).all()
    assert list(windows["window_index"]) == list(range(len(windows)))


def test_a_target_is_judged_against_the_shifted_end():
    blocks = _one_block(4)
    windows = segments.enumerate_windows(
        blocks, length=1, step_size=1, day_start_hour=12, target_gap_days=0, target_horizon_days=1
    )
    # Five noon days: each but the last has the next one as its target.
    assert list(windows["has_target"]) == [True, True, True, True, False]


@pytest.mark.parametrize("hour", [-1, 24, 12.0, True, None])
def test_a_day_start_that_is_not_a_whole_hour_is_refused(hour):
    with pytest.raises(ValueError, match="whole hour"):
        segments.window_extent(_one_block(3), day_start_hour=hour)


# --- recorded_days_from_epochs ----------------------------------------------


def _epochs(timestamps, participant_id="sub-001", session_id="ses-001"):
    return pd.DataFrame(
        {
            "participant_id": pd.array([participant_id] * len(timestamps), dtype="string"),
            "session_id": pd.array([session_id] * len(timestamps), dtype="string"),
            "timestamp": pd.to_datetime(timestamps),
        }
    )


def test_recorded_days_collapses_epochs_to_one_row_per_day():
    days = segments.recorded_days_from_epochs(
        _epochs(["2026-01-01 00:00", "2026-01-01 13:00", "2026-01-02 05:00"])
    )
    assert list(days["date"]) == [pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-02")]


def test_a_day_with_no_epochs_is_simply_absent():
    """This is the presence signal `daily` cannot give: build_daily_table pads
    the complete day range, so an unrecorded day is present there carrying
    n_valid_hours=0 -- identical to a recorded but wholly non-worn day."""
    days = segments.recorded_days_from_epochs(_epochs(["2026-01-01 00:00", "2026-01-03 00:00"]))
    assert list(days["date"]) == [pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-03")]


def test_recorded_days_on_an_empty_table_is_typed_and_empty():
    days = segments.recorded_days_from_epochs(_epochs([]))
    assert len(days) == 0
    assert "date" in days.columns


def _days_multi(rows: list[tuple[str, str, str]]) -> pd.DataFrame:
    """Recorded days from explicit ``(participant_id, date, session_id)`` triples.

    The sibling of `_days`, which keys sessions by `f"{pid}|{date}"` and so can
    only express ONE session per calendar day. That limitation is exactly why the
    bug below went unnoticed: no fixture could state the case.
    """
    frame = pd.DataFrame(rows, columns=["participant_id", "date", "session_id"])
    frame["participant_id"] = frame["participant_id"].astype("string")
    frame["session_id"] = frame["session_id"].astype("string")
    frame["date"] = pd.to_datetime(frame["date"])
    return frame


def test_two_sessions_on_one_calendar_day_collapse_to_na():
    """The case `_days` could not express, and the reduction got wrong.

    Were `_agree_or_null_sessions` to deduplicate to one row per
    (participant, date) BEFORE checking agreement, a session whose whole
    calendar-day footprint sat inside another's would be discarded by the
    dedup and the block would report the survivor as though every row agreed.
    """
    days = _days_multi([
        ("sub-001", "2026-01-01", "ses-A"),
        ("sub-001", "2026-01-01", "ses-B"),   # same day, second deployment
        ("sub-001", "2026-01-02", "ses-A"),
    ])
    blocks = segments.find_coverage_blocks(days, max_gap_days=1, respect_sessions=False)
    assert len(blocks) == 1
    assert pd.isna(blocks.loc[0, "session_id"]), (
        "the block spans ses-A and ses-B, so <NA> ('they disagree') is the only "
        "truthful value -- reporting 'ses-A' is the dedup bug"
    )


def test_a_day_whose_sessions_agree_still_reports_the_session():
    """The fix must not turn every block into <NA>."""
    days = _days_multi([
        ("sub-001", "2026-01-01", "ses-A"),
        ("sub-001", "2026-01-01", "ses-A"),   # a duplicate row, not a disagreement
        ("sub-001", "2026-01-02", "ses-A"),
    ])
    blocks = segments.find_coverage_blocks(days, max_gap_days=1, respect_sessions=False)
    assert list(blocks["session_id"]) == ["ses-A"]


# --- the deployment regime ---------------------------------------------------


def test_an_episodic_cohort_refuses_to_span_deployments():
    days = _days({"sub-001": _run("2026-01-01", 4)}, sessions={})
    with pytest.raises(ValueError, match="episodic"):
        segments.find_coverage_blocks(
            days, max_gap_days=1, respect_sessions=False, deployment_regime="episodic"
        )


@pytest.mark.parametrize("regime", ["continuous", None])
def test_a_continuous_or_undeclared_cohort_may_span_sessions(regime):
    days = _days({"sub-001": _run("2026-01-01", 4)}, sessions={})
    blocks = segments.find_coverage_blocks(
        days, max_gap_days=1, respect_sessions=False, deployment_regime=regime
    )
    assert len(blocks) == 1


def test_an_episodic_cohort_segments_normally_when_sessions_are_respected():
    # The regime forbids one combination; it must not change what a conformant
    # call produces.
    days = _days({"sub-001": _run("2026-01-01", 4)}, sessions={})
    with_regime = segments.find_coverage_blocks(
        days, max_gap_days=1, respect_sessions=True, deployment_regime="episodic"
    )
    without = segments.find_coverage_blocks(days, max_gap_days=1, respect_sessions=True)
    pd.testing.assert_frame_equal(with_regime, without)


def test_an_unknown_regime_is_refused_rather_than_ignored():
    # A typo reading back as "undeclared" would silently restore exactly the
    # permissiveness the declaration exists to remove.
    days = _days({"sub-001": _run("2026-01-01", 4)})
    with pytest.raises(ValueError, match="deployment_regime must be one of"):
        segments.find_coverage_blocks(days, max_gap_days=1, deployment_regime="episodal")
