"""The acceptance checks, and -- the point of this file -- proof they fail.

A verifier that cannot fail verifies nothing. Every check here is exercised
twice: once on a correct hydration, and once against an injected fault that
reproduces a failure mode the design actually has. The mask check is aimed at
a defect in which a block spanning two sessions dropped 24 % of a
participant's rows into ``mask=0``, indistinguishable from "not recording".
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing import schema
from riseup.preprocessing.windowing import dense, segments, verify

CHANNELS = ["steps", "hr_avg"]


def _epochs(n_days=10, participant_id="sub-001", session_id="ses-001", drop=(), start="2026-01-01"):
    per_day = dense.epochs_per_day(3600)
    n = n_days * per_day
    stamps = pd.date_range(start, periods=n, freq="3600s")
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


def _hydrate(epochs, *, max_gap_days=7):
    days = segments.recorded_days_from_epochs(epochs)
    blocks = segments.find_coverage_blocks(days, max_gap_days=max_gap_days)
    layout = dense.plan_dense_layout(blocks, epoch_length_s=3600, day_start_hour=0)
    values, mask = dense.hydrate_epochs(
        epochs, layout, channels=CHANNELS, epoch_length_s=3600
    )
    return blocks, layout, values, mask


# --- the mask check --------------------------------------------------------


def test_mask_check_passes_on_a_correct_hydration():
    epochs = _epochs(drop=(5, 6, 77))
    _, _, _, mask = _hydrate(epochs)
    result = verify.check_mask_matches_sparse_counts(epochs, mask, channels=CHANNELS)
    assert result.passed, result.detail
    assert result.measurements["per_channel"]["steps"]["expected"] == len(epochs)


def test_mask_check_catches_rows_that_vanished_into_mask_zero():
    """The failure mode: a silent drop reads as 'not recording'."""
    epochs = _epochs()
    _, _, _, mask = _hydrate(epochs)
    mask[:30, 0] = False
    result = verify.check_mask_matches_sparse_counts(epochs, mask, channels=CHANNELS)
    assert not result.passed
    assert result.measurements["max_abs_difference"] == 30
    assert "steps" in result.detail


def test_mask_check_catches_a_row_written_twice():
    # Dropped epochs are what leave unset slots to wrongly light up.
    epochs = _epochs(drop=(4, 5, 6, 7, 8, 9))
    _, _, _, mask = _hydrate(epochs)
    unset = np.flatnonzero(~mask[:, 0])[:5]
    assert len(unset) == 5
    mask[unset, 0] = True
    result = verify.check_mask_matches_sparse_counts(epochs, mask, channels=CHANNELS)
    assert not result.passed
    assert "+5" in result.detail


def test_mask_check_reports_every_disagreeing_channel_not_just_the_first():
    epochs = _epochs()
    _, _, _, mask = _hydrate(epochs)
    mask[:10, 0] = False
    mask[:20, 1] = False
    result = verify.check_mask_matches_sparse_counts(epochs, mask, channels=CHANNELS)
    assert not result.passed
    assert "steps" in result.detail and "hr_avg" in result.detail


def test_mask_check_refuses_a_channel_axis_that_does_not_match():
    epochs = _epochs()
    _, _, _, mask = _hydrate(epochs)
    with pytest.raises(ValueError, match="channel columns"):
        verify.check_mask_matches_sparse_counts(epochs, mask, channels=["steps"])


def test_mask_check_refuses_an_undeclared_channel():
    epochs = _epochs()
    _, _, _, mask = _hydrate(epochs)
    with pytest.raises(ValueError, match="not found in epochs"):
        verify.check_mask_matches_sparse_counts(
            epochs, mask, channels=["steps", "no_such_column"]
        )


# --- the slice check -------------------------------------------------------


def test_slice_check_passes_on_a_correct_hydration():
    epochs = _epochs(n_days=12, drop=(3, 40, 41, 100))
    blocks, layout, values, _ = _hydrate(epochs)
    windows = segments.enumerate_windows(blocks, length=3, step_size=1, day_start_hour=0)
    result = verify.check_slices_match_filters(
        epochs, windows, layout, values, channels=CHANNELS, epoch_length_s=3600
    )
    assert result.passed, result.detail
    assert result.measurements["n_checked"] == len(windows)


def test_slice_check_catches_a_day_origin_off_by_one():
    """Roll the array by one day -- the classic dense-indexing bug."""
    epochs = _epochs(n_days=12)
    blocks, layout, values, _ = _hydrate(epochs)
    windows = segments.enumerate_windows(blocks, length=3, step_size=1, day_start_hour=0)
    result = verify.check_slices_match_filters(
        epochs, windows, layout, np.roll(values, 24, axis=0),
        channels=CHANNELS, epoch_length_s=3600,
    )
    assert not result.passed
    assert result.measurements["n_mismatched"] > 0


def test_slice_check_catches_a_layout_whose_row_start_is_wrong():
    epochs = _epochs(n_days=12, drop=(5, 6))
    blocks, layout, values, _ = _hydrate(epochs)
    windows = segments.enumerate_windows(blocks, length=3, step_size=1, day_start_hour=0)
    shifted = layout.copy()
    shifted["row_start"] = shifted["row_start"] + 1
    result = verify.check_slices_match_filters(
        epochs, windows, shifted, values, channels=CHANNELS, epoch_length_s=3600
    )
    assert not result.passed


def test_slice_check_is_reproducible_under_a_seed():
    epochs = _epochs(n_days=40)
    blocks, layout, values, _ = _hydrate(epochs)
    windows = segments.enumerate_windows(blocks, length=7, step_size=1, day_start_hour=0)
    kwargs = dict(channels=CHANNELS, epoch_length_s=3600, n_sample=5)
    a = verify.check_slices_match_filters(epochs, windows, layout, values, seed=7, **kwargs)
    b = verify.check_slices_match_filters(epochs, windows, layout, values, seed=7, **kwargs)
    assert a.measurements == b.measurements


def test_slice_check_on_an_empty_enumeration_passes_rather_than_erroring():
    """A block too short to hold one window is a fact, not a failure."""
    epochs = _epochs(n_days=2)
    blocks, layout, values, _ = _hydrate(epochs)
    windows = segments.enumerate_windows(blocks, length=7, step_size=1, day_start_hour=0)
    assert windows.empty
    result = verify.check_slices_match_filters(
        epochs, windows, layout, values, channels=CHANNELS, epoch_length_s=3600
    )
    assert result.passed
    assert result.measurements["n_windows"] == 0


def test_slice_check_holds_across_a_bridged_gap():
    """A bridged day is empty, not absent: the slice still has full length and
    the filter still returns only the real rows."""
    epochs = pd.concat(
        [_epochs(n_days=5), _epochs(n_days=5, start="2026-01-08")], ignore_index=True
    )
    blocks, layout, values, _ = _hydrate(epochs, max_gap_days=7)
    assert len(blocks) == 1, "a 2-day hole under a 7-day budget must bridge"
    assert blocks["n_recorded_days"].iloc[0] < blocks["n_days"].iloc[0]
    windows = segments.enumerate_windows(blocks, length=7, step_size=1, day_start_hour=0)
    result = verify.check_slices_match_filters(
        epochs, windows, layout, values, channels=CHANNELS, epoch_length_s=3600
    )
    assert result.passed, result.detail


def test_slice_check_covers_multiple_participants():
    epochs = pd.concat(
        [_epochs(n_days=12, participant_id=f"sub-{i:03d}", session_id=f"ses-{i:03d}")
         for i in range(4)],
        ignore_index=True,
    )
    blocks, layout, values, _ = _hydrate(epochs)
    windows = segments.enumerate_windows(blocks, length=5, step_size=1, day_start_hour=0)
    assert windows["participant_id"].nunique() == 4
    result = verify.check_slices_match_filters(
        epochs, windows, layout, values, channels=CHANNELS, epoch_length_s=3600
    )
    assert result.passed, result.detail


# --- the block summary -----------------------------------------------------


def test_block_summary_describes_a_small_cohort_exactly():
    """No floor in riseup/: five participants are summarised in full (All of Us's notebook floors what it commits)."""
    epochs = pd.concat(
        [_epochs(n_days=8, participant_id=f"sub-{i:03d}", session_id=f"ses-{i:03d}")
         for i in range(5)],
        ignore_index=True,
    )
    blocks, _, _, _ = _hydrate(epochs)
    summary = verify.summarise_blocks(blocks)
    assert summary.set_index("statistic").loc["participants", "value"] == "5"
    assert "block length in days (median)" in summary["statistic"].tolist()


def test_block_summary_reports_quantiles_not_extrema():
    epochs = pd.concat(
        [_epochs(n_days=8 + i, participant_id=f"sub-{i:03d}", session_id=f"ses-{i:03d}")
         for i in range(schema.DISCLOSURE_FLOOR + 5)],
        ignore_index=True,
    )
    blocks, _, _, _ = _hydrate(epochs)
    summary = verify.summarise_blocks(blocks)
    stats = summary["statistic"].tolist()
    assert "block length in days (median)" in stats
    assert not any("min" in s or "max" in s for s in stats)


def test_block_summary_of_nothing_is_empty_rather_than_an_error():
    assert verify.summarise_blocks(pd.DataFrame()).empty
