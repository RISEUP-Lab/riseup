"""Nearest-neighbour re-grid of a recorded signal onto a uniform clock. numpy only.

The backend of ``resampling.resample_to_uniform``: it maps a recorded, slightly
non-uniform time axis onto a grid whose ticks are exactly ``1 / hz`` apart,
copying to each tick the value recorded nearest to it. A value is never
interpolated, so the re-gridded signal holds only values the device recorded,
and a recording gap stays a gap. Its rules match those of the nearest-neighbour
re-grid in ``actipy.processing.resample``, so a recording re-gridded by either
holds the same values, with one exception: a recording already on the grid
that holds a ``NaN``, which actipy returns whole and this module, when
``drop_unmatched`` is true, returns without the rows holding one (the rules,
below). A store records which backend re-gridded it (:data:`BACKEND`, in the
per-participant quality record).

The rules
---------
Times are integer nanoseconds throughout.

- **The grid** starts at the first recorded sample. It has
  ``round(span_s * hz) + 1`` ticks (:func:`n_ticks`), ``span_s`` being the time
  from the first sample to the last in whole microseconds, rounded half to
  even. Tick ``k`` sits ``k / hz`` seconds after the first sample, to the
  nearest nanosecond (:func:`grid_ticks`).
- **Matching** (:func:`match_indices`). Each tick takes the nearer of two
  candidates: the last sample at or before it and the first sample at or after
  it. A candidate counts only if no *other* tick lies strictly between it and
  this tick, so a sample serves at most the tick on each side of it, and on a
  grid finer than the samples a recording gap leaves its ticks unmatched. A tie
  goes to the later sample. The chosen sample must also lie within
  :data:`MATCH_TOLERANCE_NS` of the tick, a bound that is tighter than the
  one-tick rule only on a grid slower than 1 Hz. A tick with no candidate is
  unmatched.
- **Unmatched ticks** are dropped when ``drop_unmatched`` is true, together
  with every tick whose matched sample holds a ``NaN`` in *any* column; when it
  is false, every tick is kept and an unmatched one holds ``NaN`` in every
  column.
- **A recording already on the grid** -- one constant step whose rate is within
  a relative :data:`UNIFORM_RTOL` of ``hz``, at least three samples -- is
  returned at its own times, as recorded, with one exception: when
  ``drop_unmatched`` is true, every row holding a ``NaN`` in *any* column is
  dropped, as the re-grid drops a tick whose sample holds one, so the setting
  means the same whichever way a recording is returned. Without such a row the
  arrays given are returned themselves, not copied.

A recording must be strictly increasing; repeated or backward timestamps are
refused, never resolved here.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pandas as pd

#: What the quality record's ``resampling.backend`` says when this module re-gridded
#: the signal. Stores re-gridded by actipy's resampler say
#: ``"actipy.processing.resample"`` instead.
BACKEND: str = "riseup.nearest_regrid"

#: The largest distance between a tick and the sample it takes, inclusive: one
#: second, in nanoseconds.
MATCH_TOLERANCE_NS: int = 1_000_000_000

#: How close a constant step's rate must be to ``hz``, relatively, for the
#: recording to count as already on the grid.
UNIFORM_RTOL: float = 1e-5

#: Ticks matched at a time: bounds the temporary arrays, changes no result.
_BLOCK_TICKS: int = 4_000_000


def _whole_ns_period(hz: float) -> int | None:
    """The grid period in nanoseconds when it is a whole number of them, else ``None``."""
    period = Fraction(10**9) / Fraction(hz)
    return int(period) if period.denominator == 1 else None


def _rows_with_nan(values: np.ndarray) -> np.ndarray:
    """``(N,)`` bool, True where a row of the ``(N, C)`` ``values`` holds a ``NaN`` in any column.

    Built a column at a time, so the temporary is one byte a row, not one a value.
    """
    has_nan = np.zeros(len(values), dtype=bool)
    for column in range(values.shape[1]):
        has_nan |= np.isnan(values[:, column])
    return has_nan


def n_ticks(t0_ns: int, t_last_ns: int, hz: float) -> int:
    """How many ticks the grid of a recording from ``t0_ns`` to ``t_last_ns`` has.

    ``round(span_s * hz) + 1``, ``span_s`` the span in whole microseconds
    (``pandas.Timedelta.total_seconds``) and the rounding half to even, so the
    last tick is the one nearest the last sample.

    Parameters
    ----------
    t0_ns, t_last_ns : int
        The first and last sample's time, in nanoseconds.
    hz : float
        The grid's rate, in Hz.

    Returns
    -------
    int
    """
    span_s = pd.Timedelta(int(t_last_ns) - int(t0_ns), unit="ns").total_seconds()
    return int(np.round(span_s * hz)) + 1


def grid_ticks(t0_ns: int, n: int, hz: float) -> np.ndarray:
    """The ``n`` tick times of a grid at ``hz`` starting at ``t0_ns``, int64 nanoseconds.

    Tick ``k`` is ``t0_ns + k * 1e9 / hz`` rounded to the nearest nanosecond:
    in integers when the period is a whole number of nanoseconds (12.5, 25, 32,
    50, 64, 100 Hz, ...), in float64 otherwise.
    """
    whole = _whole_ns_period(hz)
    k = np.arange(n, dtype=np.int64)
    if whole is not None:
        return np.int64(t0_ns) + k * np.int64(whole)
    return np.int64(t0_ns) + np.rint(k.astype(np.float64) * (1e9 / hz)).astype(np.int64)


def is_uniform_at(time_ns: np.ndarray, hz: float) -> bool:
    """Whether a recording is already on a grid at ``hz``: one constant step, at least three samples."""
    if len(time_ns) < 3:
        return False
    step = int(time_ns[1] - time_ns[0])
    if step <= 0 or int(time_ns[-1] - time_ns[0]) != step * (len(time_ns) - 1):
        return False
    if not bool((np.diff(time_ns) == step).all()):
        return False
    return bool(np.isclose(1e9 / step, hz, rtol=UNIFORM_RTOL, atol=1e-8))


def match_indices(time_ns: np.ndarray, ticks: np.ndarray) -> np.ndarray:
    """For each tick, the index of the sample it takes, or ``-1`` when it takes none.

    The matching rules are the module's (nearest candidate, one-tick rule, tie
    to the later sample, :data:`MATCH_TOLERANCE_NS`).

    Parameters
    ----------
    time_ns : numpy.ndarray
        Strictly increasing sample times, int64 nanoseconds.
    ticks : numpy.ndarray
        Strictly increasing tick times, int64 nanoseconds.

    Returns
    -------
    numpy.ndarray
        int64, one entry per tick.
    """
    n_samples, n_ticks_total = len(time_ns), len(ticks)
    lowest, highest = np.iinfo(np.int64).min, np.iinfo(np.int64).max
    out = np.empty(n_ticks_total, dtype=np.int64)
    for lo in range(0, n_ticks_total, _BLOCK_TICKS):
        hi = min(lo + _BLOCK_TICKS, n_ticks_total)
        tick = ticks[lo:hi]
        k = np.arange(lo, hi, dtype=np.int64)
        prev_tick = np.where(k > 0, ticks[np.maximum(k - 1, 0)], lowest)
        next_tick = np.where(k < n_ticks_total - 1, ticks[np.minimum(k + 1, n_ticks_total - 1)], highest)

        left = np.searchsorted(time_ns, tick, side="right") - 1  # last sample at or before
        right = np.searchsorted(time_ns, tick, side="left")  # first sample at or after
        left_c = np.clip(left, 0, n_samples - 1)
        right_c = np.clip(right, 0, n_samples - 1)
        t_left = time_ns[left_c]
        t_right = time_ns[right_c]
        # A candidate counts only if no other tick lies strictly between it and this tick.
        left_ok = (left >= 0) & ((t_left == tick) | (prev_tick <= t_left))
        right_ok = (right < n_samples) & ((t_right == tick) | (next_tick >= t_right))
        d_left = tick - t_left
        d_right = t_right - tick
        take_left = left_ok & (~right_ok | (d_left < d_right))  # a tie goes to the later sample
        take_right = right_ok & ~take_left
        index = np.where(take_left, left_c, np.where(take_right, right_c, -1))
        distance = np.where(take_left, d_left, d_right)
        index[(index >= 0) & (distance > MATCH_TOLERANCE_NS)] = -1
        out[lo:hi] = index
    return out


def nearest_regrid(
    time_ns: np.ndarray,
    values: np.ndarray,
    *,
    hz: float,
    drop_unmatched: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Re-grid columns recorded at ``time_ns`` onto a uniform grid at ``hz``.

    Parameters
    ----------
    time_ns : numpy.ndarray
        ``(N,)`` sample times, int64 nanoseconds, strictly increasing.
    values : numpy.ndarray
        ``(N, C)`` float array, one row per sample.
    hz : float
        The grid's rate, in Hz. Required, no default.
    drop_unmatched : bool
        Drop the unmatched ticks and those whose sample holds a ``NaN``
        (module docstring), or keep every tick. Required, no default: it
        decides how many rows come back.

    Returns
    -------
    tuple of numpy.ndarray
        ``(ticks, out)``: int64 tick times and the ``(M, C)`` values, of
        ``values``' dtype. A recording already on the grid comes back at its
        own times, the arrays given themselves; with ``drop_unmatched`` true,
        without its rows holding a ``NaN``, which are dropped as the re-grid
        drops them.

    Raises
    ------
    ValueError
        ``hz`` is not positive, fewer than two samples are given, the lengths
        differ, or the times are not strictly increasing.
    TypeError
        ``values`` is not a 2-D float array.
    """
    if not hz > 0:
        raise ValueError(f"hz must be positive, got {hz!r}")
    time_ns = np.asarray(time_ns, dtype=np.int64)
    values = np.asarray(values)
    if values.ndim != 2 or values.dtype.kind != "f":
        raise TypeError(f"values must be a 2-D float array, got {values.dtype} with {values.ndim} dimension(s)")
    if len(time_ns) != len(values):
        raise ValueError(f"{len(time_ns)} times for {len(values)} rows of values")
    if len(time_ns) < 2:
        raise ValueError(f"a grid needs at least 2 samples, got {len(time_ns)}")
    steps = np.diff(time_ns)
    if not bool((steps > 0).all()):
        what = "repeated timestamps" if bool((steps == 0).any()) else "timestamps that go backwards"
        raise ValueError(f"cannot re-grid a recording with {what}: the times must be strictly increasing")
    del steps

    if is_uniform_at(time_ns, hz):
        if drop_unmatched:
            has_nan = _rows_with_nan(values)
            if has_nan.any():
                return time_ns[~has_nan], values[~has_nan]
        return time_ns, values

    n = n_ticks(int(time_ns[0]), int(time_ns[-1]), hz)
    ticks = grid_ticks(int(time_ns[0]), n, hz)
    index = match_indices(time_ns, ticks)
    if drop_unmatched:
        keep = index >= 0
        has_nan = _rows_with_nan(values)
        keep[keep] = ~has_nan[index[keep]]
        return ticks[keep], values[index[keep]]
    out = np.full((n, values.shape[1]), np.nan, dtype=values.dtype)
    matched = index >= 0
    out[matched] = values[index[matched]]
    return ticks, out


__all__ = [
    "BACKEND",
    "MATCH_TOLERANCE_NS",
    "UNIFORM_RTOL",
    "grid_ticks",
    "is_uniform_at",
    "match_indices",
    "n_ticks",
    "nearest_regrid",
]
