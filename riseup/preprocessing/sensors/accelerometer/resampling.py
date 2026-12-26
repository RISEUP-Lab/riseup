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
errors"*), but for one case: a recording already on the grid that holds a
``NaN``, which actipy returns whole and ``regrid.py`` returns without the rows
holding one when ``drop_unmatched`` is true. The quality record's
``resampling.backend`` names which of the two re-gridded a store
(``regrid.BACKEND``).

``drop_unmatched=True`` (the default) turns unmatched grid ticks, and the ticks
or samples holding a ``NaN``, into a real hole in ``time``, which is exactly
the input ``nonwear.fill_gaps`` -> ``skdh.preprocessing.FillGaps`` already
expects. The gap therefore keeps flowing through the existing pipeline stage
rather than needing new handling here, and no ``NaN`` reaches the stages after
it, whether the recording was re-gridded or already on the grid. Set it False
to receive the grid intact with ``NaN`` rows.
"""

import numpy as np
import pandas as pd

from riseup.preprocessing import timebase
from riseup.preprocessing.sensors.accelerometer import regrid
from riseup.preprocessing.sensors.checks import check_flag, check_number, check_one_per_sample

_ACCEL_COLUMNS = ("x", "y", "z")


def _whole_seconds(bound_ns: int) -> str:
    """A bound in nanoseconds in whole seconds, as pandas writes a duration (``"1s"``); any other is refused."""
    seconds, rest = divmod(bound_ns, 1_000_000_000)
    if rest:
        raise ValueError(f"{bound_ns} ns is not a whole number of seconds, so it cannot be recorded as one")
    return f"{seconds}s"


#: The re-grid's absolute bound on the distance between a tick and the sample
#: it takes, ``regrid.MATCH_TOLERANCE_NS`` spelled in whole seconds as pandas
#: writes a duration (``"1s"``; ``pd.Timedelta`` reads it back to the same
#: nanoseconds), written into every quality record as ``resampling.match_tolerance``
#: for provenance. Derived, never restated, so the record cannot disagree with
#: the bound the re-grid applies. At any grid faster than 1 Hz the bound in
#: effect is tighter, one grid period (80 ms at 12.5 Hz): regrid's one-tick rule
#: (its module docstring) lets a tick take a sample only when no other tick lies
#: between them.
BACKEND_MATCH_TOLERANCE: str = _whole_seconds(regrid.MATCH_TOLERANCE_NS)


def check_settings(*, target_hz: float, drop_unmatched: bool = True) -> None:
    """Refuse a setting :func:`resample_to_uniform` cannot use, before any signal is read.

    Parameters
    ----------
    target_hz : float
        The uniform clock's rate, in ticks per second.
    drop_unmatched : bool, default True
        Whether ticks that found no sample are dropped.

    Raises
    ------
    TypeError
        If ``target_hz`` is not a number, or ``drop_unmatched`` is not
        ``True`` or ``False``.
    ValueError
        If ``target_hz`` is not a finite number above 0.
    """
    check_number("target_hz", target_hz, above=0)
    check_flag("drop_unmatched", drop_unmatched)


def resample_to_uniform(
    time,
    accel: np.ndarray,
    temperature: np.ndarray | None = None,
    *,
    target_hz: float,
    drop_unmatched: bool = True,
) -> dict:
    """Put a recorded signal on a uniform clock, without interpolating.

    A device's clock wanders a little, so its samples are not exactly evenly
    spaced, while the steps that follow (calibration, non-wear, sleep) count
    time in samples and assume that they are. This function builds a clock
    that ticks exactly ``target_hz`` times a second, starting at the first
    recorded sample, and gives each tick the recorded sample nearest to it.
    No value is interpolated: every value returned is one the device
    recorded. A tick with no sample near enough stays empty, so a gap in the
    recording stays a gap.

    Use it as the first step on a raw accelerometer signal, one *session* at
    a time (a session is one deployment of a device on a participant). A
    recording that is already evenly spaced at ``target_hz`` keeps its own
    times (see Notes).

    The matching rule is the one the actipy library uses for its own
    resampling: a tick takes the nearest sample only if no other tick lies
    between the two, and never a sample more than one second away.

    Parameters
    ----------
    time : array-like of datetime64
        When each sample was recorded, one value per sample, as times
        without a time zone, in the wearer's local time, as RISE UP keeps
        them. Times that carry a time zone are refused: convert them to
        local time and drop the zone first. The times need not be evenly
        spaced, but they must be in order and no two may be equal.
    accel : numpy.ndarray of shape (N, 3)
        The acceleration along the three axes, in *g*, one row per value of
        ``time``.
    temperature : numpy.ndarray of shape (N,), optional
        The device's temperature channel, in °C, one value per value of
        ``time``. It is matched tick by tick with the acceleration, so the
        two stay aligned. By default, no temperature.
    target_hz : float
        The rate of the uniform clock, in ticks per second, a finite number
        above 0. Required.
        Normally the rate the device was set to record at (32 for an
        Empatica E4). At another rate nothing is filtered or averaged. A
        lower rate skips samples. A higher one repeats a sample on the tick
        on either side of it and no further, so above about twice the
        recorded rate some ticks find no sample.
    drop_unmatched : bool, default True
        What happens to a tick that found no sample. With ``True`` it is
        dropped, together with any tick whose sample holds a ``NaN``, so the
        returned ``time`` has a hole wherever the recording had one, or a
        missing value. With ``False`` every tick is kept, and a tick that
        found no sample holds ``NaN`` in ``accel`` and ``temperature``.

    Returns
    -------
    dict
        Four entries, where M is the number of ticks returned:

        - ``"time"``: the ticks, a ``numpy.ndarray`` of ``datetime64[ns]``
          and shape (M,).
        - ``"accel"``: the acceleration at each tick, a ``numpy.ndarray`` of
          ``float64`` and shape (M, 3).
        - ``"temperature"``: the temperature at each tick, ``float64`` of
          shape (M,), or ``None`` when no temperature was given.
        - ``"provenance"``: a dict that records what the step did.
          ``n_samples_in`` and ``n_samples_out`` count the samples given and
          the ticks returned; ``n_grid_ticks`` counts the ticks of the whole
          clock, from the first sample to the last; ``n_unmatched`` is
          ``n_grid_ticks`` minus ``n_samples_out``, the ticks dropped
          (always 0 with ``drop_unmatched=False``, where the empty ticks
          are the ``NaN`` rows); ``achieved_hz_in`` is the average rate of
          the recording as it was recorded. The rest repeat
          the settings: ``target_hz``, ``drop_unmatched``,
          ``match_tolerance`` (``"1s"``) and ``backend`` (the name of the
          matching method, ``"riseup.nearest_regrid"``).

    Raises
    ------
    ValueError
        If ``target_hz`` is not a finite number above 0; if ``time``
        carries a time zone; if ``accel`` does not have one row of three
        values per value of ``time``, or ``temperature`` one value; if
        fewer than two samples are given; if two samples have the same
        time, or the times go backwards.
    TypeError
        If ``target_hz`` is not a number, or ``drop_unmatched`` is not
        ``True`` or ``False``.

    See Also
    --------
    - ``riseup.preprocessing.sensors.accelerometer.calibrate``: the next
      step, which corrects each axis's offset and scale.
    - ``riseup.preprocessing.extract_canonical_tables``: run the whole
      chain on one participant's files, including the steps that have no
      function of their own (detecting non-wear and filling gaps).

    Notes
    -----
    The clock starts at the first recorded sample, which need not fall on a
    whole second, and its last tick is the one nearest the last sample.

    A sample may be taken by the tick on each side of it. At a gap in the
    recording, the first and the last tick inside the gap can therefore
    repeat the sample next to them (they do when the samples fall on the
    ticks), and the ticks between those two are empty.

    A recording that is already on the clock (at least three samples, one
    constant step, and a rate within one part in 100,000 of ``target_hz``)
    is returned at its own times and so at its own rate. With
    ``drop_unmatched=True`` a sample holding a ``NaN``, in ``accel`` or in
    ``temperature``, is dropped from it, as the clock drops a tick whose
    sample holds one, and leaves a hole in ``time``; with ``False`` every
    sample is returned, ``NaN`` included. Its ``n_unmatched`` is, as for any
    recording, the clock's ticks minus the samples returned, so it takes in
    the samples so dropped; it can be above 0 although nothing was dropped,
    since the clock at ``target_hz`` can count a few more ticks than the
    recording has samples.

    A recording with a gap comes back with a hole in its times, or with
    ``NaN`` rows, and ``detect_sleep`` needs a signal with neither. RISE
    UP's own pipeline next fills each hole with samples marked as not worn,
    in its non-wear step, which has no public function of its own:
    ``riseup.preprocessing.extract_canonical_tables`` runs the whole chain.
    What ``detect_sleep`` makes of a hole or of ``NaN`` rows is on its card.

    Examples
    --------
    The examples read one recording of the ``sessions`` demo dataset: four
    invented people, each wearing an Empatica E4 for 41 hours. Make it
    first, in a terminal:

    ```bash
    python -m riseup.run.demo --data-root riseup-demo-sessions --kind sessions --participants 4
    ```

    An E4's ``acc.csv`` holds the start time in its first row (in seconds
    since 1970, UTC), the sampling rate in its second, and then one row per
    sample, in units of 1/64 *g*. The demo's people live in London in
    winter, where local time is UTC, so the times need no conversion:

    >>> import numpy as np
    >>> import pandas as pd
    >>> acc_file = "riseup-demo-sessions/sourcedata/sub-demo-001/ses-01/wearable/acc.csv"
    >>> start, hz = pd.read_csv(acc_file, header=None, nrows=2)[0]
    >>> accel = pd.read_csv(acc_file, header=None, skiprows=2).to_numpy() / 64
    >>> time = pd.date_range(
    ...     pd.Timestamp(start, unit="s"), periods=len(accel), freq=pd.Timedelta(1 / hz, unit="s")
    ... )
    >>> print(hz, "Hz for", len(accel) / hz / 3600, "hours")
    32.0 Hz for 41.0 hours

    The demo recording is already evenly spaced, so it comes back as it is:

    >>> from riseup.preprocessing.sensors.accelerometer import resample_to_uniform
    >>> out = resample_to_uniform(time, accel, target_hz=hz)
    >>> len(out["time"]) == len(time), out["provenance"]["n_unmatched"]
    (True, 0)

    To see the step work, give the first minute a clock that wanders by up
    to 2 ms either way. Its samples are then about 27 to 35 ms apart; after
    the step they are 31.25 ms apart again, and no value has changed:

    >>> minute = int(60 * hz)
    >>> wander = np.random.default_rng(0).integers(-2, 3, minute)
    >>> recorded = time[:minute] + pd.to_timedelta(wander, unit="ms")
    >>> gaps_ms = np.diff(recorded) / np.timedelta64(1, "ms")
    >>> print(gaps_ms.min(), gaps_ms.max())
    27.25 35.25
    >>> out = resample_to_uniform(recorded, accel[:minute], target_hz=hz)
    >>> np.unique(np.diff(out["time"]) / np.timedelta64(1, "ms"))
    array([31.25])
    >>> np.array_equal(out["accel"], accel[:minute])
    True

    A gap stays a gap. Take ten seconds (320 samples) out of that minute:
    with ``drop_unmatched=False`` the whole clock comes back, and the ticks
    inside the gap are empty, all but the first and the last (see Notes):

    >>> kept = np.r_[0:960, 1280:1920]
    >>> out = resample_to_uniform(time[kept], accel[kept], target_hz=hz, drop_unmatched=False)
    >>> len(out["time"]), int(np.isnan(out["accel"][:, 0]).sum())
    (1920, 318)
    """
    # `target_hz` has no default: the pipeline passes the session's nominal rate,
    # read from the adapter's `sampling_frequency_by_session` metadata. With
    # `drop_unmatched=True` the unmatched ticks become a hole in `time`, which is
    # what `nonwear.fill_gaps` expects to fill.
    check_settings(target_hz=target_hz, drop_unmatched=drop_unmatched)
    timebase.check_naive_times(time, name="time")
    check_one_per_sample(len(time), accel=accel, temperature=temperature)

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
