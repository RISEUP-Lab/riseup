"""Resampling onto a true uniform clock grid. Raw accelerometer signal only.

Maps a *recorded* (and therefore slightly non-uniform) time axis onto a
genuinely uniform clock grid, so that every downstream stage's
sample-index arithmetic corresponds to real elapsed time. The re-grid itself
is ``regrid.nearest_regrid``, behind this module's interface, so stage code
never calls a backend directly and the backend stays swappable.

Why this step exists
--------------------
The dataset adapter returns the timestamps the device actually recorded
(``datasets/axivity/adapt.py``'s ``TimeAxis`` note), rather than synthesising
``StartTime + arange(n)/fs``. That fixes every *reported*
timestamp, but it is not on its own enough, because ``skdh``'s algorithms
are not time-aware: they use ``time`` only to

- derive a scalar ``fs`` when the caller supplies none
  (``skdh.preprocessing.calibrate``; the wear detectors in
  ``skdh.preprocessing.wear_detection`` infer it from ``time[1000:5000]``,
  a *local* 4000-sample window), and
- map a result index back to a timestamp (``skdh/sleep/tso.py``:
  ``time[arg_start]``).

Every window length inside them is ``int(minutes * 60 * fs)`` over a
presumed-uniform sample axis. On a device whose real rate wanders (an Axivity
AX6's interval drifts a few ms either side of its nominal 80 ms), that leaves
each window a per cent or so off its nominal duration. Resampling first makes the sample axis
match the clock, so the scalar ``fs`` handed to ``skdh`` is exactly right.

Backend choice
--------------
A nearest-neighbour re-grid (``regrid.py``, whose docstring states its rules)
rather than ``skdh.utility.internal.apply_resample``:

- It is **nearest-neighbour**, not linear interpolation -- it never invents
  a raw accelerometer sample value that the device did not record.
  ``apply_resample`` interpolates, which ``skdh.sleep.sleep.Sleep`` uses to
  bring every session to 20 Hz before sleep detection (down-sampling a
  100 Hz session, up-sampling a 12.5 Hz one), but which is not right for
  re-gridding a raw signal.
- A tick takes a sample only when no other tick lies between them (and within
  one second), so a genuine recording gap becomes unmatched rather than being
  silently bridged. ``apply_resample`` would interpolate straight across a
  multi-hour hole.

Its rules are those of ``actipy.processing.resample``, the re-grid behind
actipy's ``resample_hz`` argument (*"use this option to fix any device sampling
errors"*); the QC record's ``resampling.backend`` names which of the two
re-gridded a store (``regrid.BACKEND``).

``drop_unmatched=True`` (the default) turns unmatched grid ticks into a real
hole in ``time``, which is exactly the input ``nonwear.fill_gaps`` ->
``skdh.preprocessing.FillGaps`` already expects. The gap therefore keeps
flowing through the existing pipeline stage rather than needing new
handling here. Set it False to receive the grid intact with ``NaN`` rows.
"""

import numpy as np
import pandas as pd

from riseup.preprocessing.sensors.accelerometer import regrid

_ACCEL_COLUMNS = ("x", "y", "z")
#: The re-grid's absolute bound on the distance between a tick and the sample
#: it takes (``regrid.MATCH_TOLERANCE_NS``), recorded here for provenance.
BACKEND_MATCH_TOLERANCE = "1s"


def resample_to_uniform(
    time,
    accel: np.ndarray,
    temperature: np.ndarray | None = None,
    *,
    target_hz: float,
    drop_unmatched: bool = True,
) -> dict:
    """Re-grid a recorded, non-uniform signal onto a uniform clock grid.

    Parameters
    ----------
    time : array-like of datetime64
        Naive local timestamps as recorded by the device, one per sample
        (the adapter's ``time`` column). Need not be uniformly
        spaced -- that is the point of this function.
    accel : numpy.ndarray
        ``(N, 3)`` array of accelerations in units of ``g``, aligned to
        ``time``.
    temperature : numpy.ndarray, optional
        ``(N,)`` array of temperature in degC, aligned to ``time``. Carried
        through the same re-grid so it stays aligned to ``accel``.
    target_hz : float
        Grid frequency in Hz. Required, no default -- normally the device's
        nominal configured rate for this session, read from the adapter's
        ``sampling_frequency_by_session`` metadata.
    drop_unmatched : bool, optional
        Drop grid ticks with no recorded sample to take (``regrid.py``'s
        matching rules), leaving a real hole in ``time`` for
        ``nonwear.fill_gaps`` to fill. Default True. False returns the full
        grid with ``NaN`` rows instead.

    Returns
    -------
    dict
        ``time`` (``datetime64[ns]``), ``accel`` ``(M, 3)``,
        ``temperature`` ``(M,)`` or ``None``, and ``provenance`` -- a dict
        recording ``backend``, ``target_hz``, ``match_tolerance``,
        ``n_samples_in``, ``n_samples_out``, ``n_grid_ticks``,
        ``n_unmatched``, ``achieved_hz_in`` and ``drop_unmatched``, so a
        consumer can tell what this step did without re-deriving it.

    Raises
    ------
    ValueError
        If ``target_hz`` is not positive, fewer than two samples are
        supplied (a grid cannot be defined from a single timestamp), or two
        samples share a timestamp (a re-grid takes each tick's value from one
        sample, so the axis must be unique).
    """
    if target_hz <= 0:
        raise ValueError(f"target_hz must be positive, got {target_hz!r}")

    index = pd.DatetimeIndex(pd.to_datetime(np.asarray(time)))
    if len(index) < 2:
        raise ValueError(
            f"resample_to_uniform needs at least 2 samples to define a grid, got {len(index)}"
        )

    time_ns = index.as_unit("ns").asi8
    # A strictly increasing axis is unique, and saying so takes one pass over the
    # times; `has_duplicates` alone would build a hash table (about 22 bytes a
    # sample, alive as long as the index). Any other axis is checked by the table.
    strictly_increasing = bool((time_ns[1:] > time_ns[:-1]).all())
    if not strictly_increasing and index.has_duplicates:
        # A recorded axis never repeats a timestamp and a reconstructed one
        # repeats only where two blocks' axes land on the same tick, which is
        # the adapter's to resolve before the signal gets here
        # (``datasets/eplus/adapt`` keeps the earlier block's sample).
        n_dup = int(index.duplicated().sum())
        raise ValueError(
            f"resample_to_uniform: {n_dup} sample(s) share a timestamp with an "
            "earlier sample; the time axis must be unique. A reconstructed axis "
            "whose blocks collide is the adapter's to resolve, not the resampler's."
        )

    # Re-gridded in the dtype the signal was recorded in (float32 off a .cwa), and
    # cast to float64 after: the re-grid only copies values, and the cast is exact,
    # so the result is the same as casting first, at a third of the memory.
    accel = np.asarray(accel)
    columns = [accel[:, 0], accel[:, 1], accel[:, 2]]
    if temperature is not None:
        columns.append(np.asarray(temperature))
    values = np.column_stack([c if c.dtype.kind == "f" else c.astype(float) for c in columns])
    del columns, accel

    n_in = len(index)
    elapsed_s = (index[-1] - index[0]).total_seconds()
    achieved_hz_in = (n_in - 1) / elapsed_s if elapsed_s > 0 else float("nan")
    # The grid the re-grid builds: anchored at the first recorded sample,
    # spanning the true recording duration at `target_hz`.
    n_grid_ticks = regrid.n_ticks(int(time_ns[0]), int(time_ns[-1]), target_hz)

    ticks, out = regrid.nearest_regrid(
        time_ns, values, hz=target_hz, drop_unmatched=drop_unmatched
    )
    del values

    n_out = len(ticks)
    return {
        "time": np.asarray(ticks, dtype=np.int64).view("datetime64[ns]"),
        "accel": np.ascontiguousarray(out[:, : len(_ACCEL_COLUMNS)], dtype=float),
        "temperature": (
            np.ascontiguousarray(out[:, len(_ACCEL_COLUMNS)], dtype=float)
            if temperature is not None
            else None
        ),
        "provenance": {
            "backend": regrid.BACKEND,
            "target_hz": float(target_hz),
            "match_tolerance": BACKEND_MATCH_TOLERANCE,
            "n_samples_in": n_in,
            "n_samples_out": n_out,
            "n_grid_ticks": n_grid_ticks,
            "n_unmatched": max(n_grid_ticks - n_out, 0) if drop_unmatched else 0,
            "achieved_hz_in": achieved_hz_in,
            "drop_unmatched": drop_unmatched,
        },
    }
