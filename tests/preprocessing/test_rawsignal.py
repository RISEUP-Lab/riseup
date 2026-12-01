"""``rawsignal.time_ordered``: the one rule the raw-sensor adapters order sessions by.

It must give exactly what the expression it replaced gave,
``frame.sort_values(TIME_COLUMN, kind="stable").reset_index(drop=True)``, for
every frame: sessions in order (where it skips the sort), out of order,
interleaved, sharing a time, holding a ``NaT``, or on an index that is not
``0..n-1``.
"""

import zlib

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing import rawsignal
from riseup.preprocessing.rawsignal import SESSION_COLUMN, TIME_COLUMN, time_ordered


def _session(start: str, n: int, session_id: str, step_ms: int = 10) -> pd.DataFrame:
    """A small raw signal frame: ``n`` samples from ``start``, ``step_ms`` apart."""
    rng = np.random.default_rng(zlib.crc32(f"{start}|{session_id}".encode()))
    time = pd.Timestamp(start) + pd.to_timedelta(np.arange(n) * step_ms, unit="ms")
    return pd.DataFrame({
        TIME_COLUMN: time.to_numpy(dtype="datetime64[ns]"),
        SESSION_COLUMN: pd.array([session_id] * n, dtype="string"),
        "x": rng.normal(size=n).astype(np.float32),
        "y": rng.normal(size=n).astype(np.float32),
        "z": rng.normal(size=n).astype(np.float32),
        "temperature": np.full(n, 25.0, dtype=np.float32),
    })


def _old(frame: pd.DataFrame) -> pd.DataFrame:
    """The expression ``time_ordered`` replaced in the three adapters."""
    return frame.sort_values(TIME_COLUMN, kind="stable").reset_index(drop=True)


def _concat(*frames: pd.DataFrame) -> pd.DataFrame:
    return pd.concat(frames, ignore_index=True)


CASES = {
    "one session": lambda: _concat(_session("2024-01-01 10:00", 50, "ses-001")),
    "sessions in order": lambda: _concat(
        _session("2024-01-01 10:00", 50, "ses-001"), _session("2024-01-03 10:00", 40, "ses-002")),
    "sessions out of order": lambda: _concat(
        _session("2024-01-03 10:00", 40, "ses-002"), _session("2024-01-01 10:00", 50, "ses-001")),
    "interleaved sessions": lambda: _concat(
        _session("2024-01-01 10:00:00.000", 50, "ses-001", step_ms=20),
        _session("2024-01-01 10:00:00.010", 50, "ses-002", step_ms=20)),
    # Equal times are in order for the skip, and the stable sort would keep
    # them as they are too: the first session's sample first.
    "sessions sharing a time": lambda: _concat(
        _session("2024-01-01 10:00", 50, "ses-001"),
        _session("2024-01-01 10:00:00.490", 50, "ses-002")),
    "overlapping sessions": lambda: _concat(
        _session("2024-01-01 10:00", 50, "ses-001"), _session("2024-01-01 10:00:00.200", 50, "ses-002")),
    "empty": lambda: _concat(_session("2024-01-01 10:00", 0, "ses-001")),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_it_gives_what_the_stable_sort_gave(case):
    frame = CASES[case]()
    pd.testing.assert_frame_equal(time_ordered(frame.copy()), _old(frame), check_exact=True)


@pytest.mark.parametrize("where", [0, 25, -1])
def test_a_nat_goes_through_the_sort_and_lands_last(where):
    frame = _concat(_session("2024-01-01 10:00", 50, "ses-001"))
    frame.loc[frame.index[where], TIME_COLUMN] = pd.NaT
    result = time_ordered(frame.copy())
    pd.testing.assert_frame_equal(result, _old(frame), check_exact=True)
    assert pd.isna(result[TIME_COLUMN].iloc[-1])


def test_an_index_other_than_zero_to_n_goes_through_the_sort():
    frame = _concat(_session("2024-01-01 10:00", 50, "ses-001"))
    for index in (pd.RangeIndex(5, 55), pd.Index(np.arange(50) * 2), pd.RangeIndex(0, 50, name="row")):
        shifted = frame.set_axis(index)
        result = time_ordered(shifted)
        assert result is not shifted
        pd.testing.assert_frame_equal(result, _old(shifted), check_exact=True)


def test_a_frame_already_in_order_is_returned_without_a_copy():
    frame = _concat(_session("2024-01-01 10:00", 50, "ses-001"), _session("2024-01-03 10:00", 40, "ses-002"))
    assert time_ordered(frame) is frame


def test_a_frame_out_of_order_is_not_changed_in_place():
    frame = CASES["sessions out of order"]()
    before = frame.copy()
    time_ordered(frame)
    pd.testing.assert_frame_equal(frame, before, check_exact=True)


def test_every_adapter_orders_by_this_one_rule():
    # One definition of the rule: none of the three adapters sorts by time itself.
    from pathlib import Path

    for name in ("axivity", "e4", "eplus"):
        source = (Path(rawsignal.__file__).parent / "datasets" / name / "adapt.py").read_text(encoding="utf-8")
        assert "time_ordered" in source, name
        assert "sort_values(TIME_COLUMN" not in source, name


# --- the accelerometer's rails --------------------------------------------------


def test_accel_rails_are_the_extreme_counts_in_g_and_one_count_their_step():
    rails = rawsignal.accel_rails(-128, 127, 1 / 64)
    assert rails == {rawsignal.ACCEL_RAILS_KEY: [-2.0, 1.984375], rawsignal.ACCEL_LSB_KEY: 0.015625}


def test_accel_rails_need_not_be_symmetric_and_carry_through_any_scale():
    rails = rawsignal.accel_rails(-32768, 32767, 1 / 4096)
    assert rails[rawsignal.ACCEL_RAILS_KEY] == [-8.0, 32767 / 4096]
    assert rails[rawsignal.ACCEL_LSB_KEY] == 1 / 4096


@pytest.mark.parametrize("count_min, count_max, step", [(0, 127, 1 / 64), (-128, 0, 1 / 64), (-128, 127, 0.0)])
def test_accel_rails_refuse_counts_that_describe_no_accelerometer(count_min, count_max, step):
    with pytest.raises(ValueError):
        rawsignal.accel_rails(count_min, count_max, step)
