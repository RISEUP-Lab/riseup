"""Fixed-length resampling/aggregation into the canonical epoch-level table.

Bins the calibrated, gap-filled, wear-flagged raw-signal table (output of
``calibration.py`` -> ``nonwear.process()``, itself read via
the dataset adapter) into fixed-length, clock-aligned epochs matching
``schema.py``'s epoch-level table. Raw accelerometer signal only -- vendor
/ pre-epoched data is already binned, has no raw signal to aggregate, and
reaches the epoch table through its own adapter.

Epoch length is always an explicit parameter, validated against
``schema.ALLOWED_RAW_ACC_EPOCH_LENGTHS_S`` -- ``(1, 5, 10, 15, 30, 60)``.
Allow-lists are applied **per function, not per constant**: this function is the raw-accelerometer producer, so it accepts
only raw-accelerometer resolutions; ``tables/epochs.aggregate_epochs()``
validates its *target* against ``ALLOWED_EPOCH_LENGTHS_S``; and
``assert_canonical_epochs()`` accepts their union. Hourly epoching of a raw
signal stays illegal here on purpose -- it destroys exactly the sub-minute
structure ENMO/MAD exist to summarise, and is reached instead by epoching
finely and then aggregating, which records ``n_valid_minutes`` as it goes.

``(1, 5, 60)`` are the resolutions validated
end to end on real Axivity recordings; ``(10, 15, 30)`` share the same code path and
divide 60 s exactly, so they are clock-aligned like the rest.

ENMO/MAD (``sensors/accelerometer/metrics.py``, itself a thin wrapper around
``skdh.activity.metrics.metric_enmo``/``metric_mad``) are computed here,
inline, while binning the raw signal, since epoching's own per-epoch grouping
is the natural (and only non-redundant) place to compute them, rather than
a separate pass re-grouping the same raw signal again afterwards. Which of
``enmo``/``mad`` to compute is controlled by the ``metrics`` parameter --
unspecified means both. This module still owns the clock-aligned,
partial-epoch-inclusive grouping itself (via ``pd.Grouper``) -- only the
per-group reduction formula was handed off to skdh; see
``sensors/accelerometer/metrics.py``'s docstring for why calling skdh's
windowed functions with ``wlen`` set per-group (rather than once for the
whole raw-signal array) preserves that behavior exactly.

``wear_flag`` per epoch is **all-samples-worn**, not majority-vote: a wear
bout's edge is a sample index that need not fall on an epoch boundary --
``nonwear.py``'s default ``AccelThresholdWearDetection`` decides in 60-minute
windows stepped every 15 minutes, and ``DETACH`` at ~1 s -- so an epoch can
straddle a real wear/non-wear transition under either backend. The rule holds at either granularity. Per the wider actigraphy
convention of treating "worn" as an
entire-epoch property when computing summary statistics like ENMO/MAD
(e.g. GGIR, which achieves the same effect for free because its non-wear
blocks are far longer than its analysis epochs) -- rather than a
sample-weighted average -- any non-wear or gap-filled sample anywhere in
the epoch marks the whole epoch ``wear_flag=False``. ``enmo``/``mad`` are
still computed and reported unconditionally for such epochs (not masked to
NaN); it is the downstream consumer's choice whether to filter on
``wear_flag``, not this module's.

``n_valid_minutes`` is left null here -- it is a vendor-path column (native
to Fitbit's own hourly aggregates); there is no equivalent quality proxy
defined for the raw-signal path, so no value is invented for it.
(``tables/epochs.aggregate_epochs()`` does populate it when it coarsens such a
table, deriving it from ``wear_flag`` -- at that point the contributing source
epochs are many rather than one, so "how much of this epoch is valid" becomes a
measured quantity rather than an invented one.)
``steps``/``hr_avg`` are likewise always null (vendor-only columns).
``temp_avg`` is the one channel here that is null *conditionally*: populated
wherever the device records a temperature channel (Axivity ``.cwa``, GENEActiv
``.bin``, Empatica E4), null where it does not (ActiGraph ``.gt3x``). It is a
mean over the epoch's **plausible** samples only, gated by
:data:`DEFAULT_MIN_TEMPERATURE_COVERAGE`. ``sleep_stage`` stays null until ``staging.py`` fills it in.

This module used to write a placeholder ``tso_detected=False`` here too,
because that column was non-nullable and staging had not run yet. **The column
left the epoch table** precisely because of that: a value
invented to satisfy a dtype is indistinguishable downstream from a measured
one.
"""

import numpy as np
import pandas as pd

from riseup.preprocessing.sensors.accelerometer import metrics as signal_metrics
from riseup.preprocessing.schema import (
    ALLOWED_RAW_ACC_EPOCH_LENGTHS_S,
    EPOCH_COLUMNS,
    EPOCH_DTYPES,
)

ALLOWED_METRICS: tuple[str, ...] = ("enmo", "mad")

#: Fraction of an epoch's samples that must carry a *plausible* temperature
#: reading before :data:`~riseup.preprocessing.schema.EPOCH_COLUMNS`'
#: ``temp_avg`` is reported for it. Below this the epoch's mean is null.
#:
#: **What this guards, and what it does not.** Two upstream layers already fill
#: temperature: ``nonwear.fill_gaps`` writes ``0.0`` degC at every synthetic
#: sample, and E4's adapter holds 4 Hz TEMP onto the 32 Hz accelerometer grid.
#: So "fraction of *expected* samples present" is 1.0 by construction and would
#: be a check that computes nothing. Coverage here is instead **in-bound
#: samples over samples present**, and a gap-filled sample fails it because
#: ``0.0`` degC is outside ``temperature_range_c`` -- which also means those
#: epochs are already ``wear_flag=False`` (``fill_gaps`` marks fills unworn and
#: this module's ``wear_flag`` is ``all`` over the epoch).
#:
#: The one case this catches that nothing else does is a **worn device with a
#: failing temperature sensor**: ``wear_flag`` is True, the accelerometer is
#: fine, and a plain mean would report a confident number computed from a
#: minority of good samples. On healthy sensors the rule never fires, which is
#: where a safeguard should sit.
#:
#: 0.5 rather than a thermometric argument: it is ``tables/daily.py``'s own
#: ``min_wear_fraction_per_hour``, so the package holds one "was this interval
#: mostly measured" heuristic rather than two.
DEFAULT_MIN_TEMPERATURE_COVERAGE: float = 0.5

#: Canonical epoch channels produced by a *different* modality's pipeline
#: (``sensors/eda/``, ``sensors/bvp/``) and joined on afterwards. Written null
#: here so this function always returns an ``EPOCH_COLUMNS``-shaped frame --
#: ``hr_avg`` is absent from the list only because it already has its own null
#: assignment above, being a vendor column first.
_MODALITY_CHANNELS: tuple[str, ...] = (
    "eda_scl_mean",
    "eda_valid_fraction",
    "eda_scr_count",
    "eda_scr_amplitude_sum",
    "bvp_quality_mean",
)


def _per_epoch(grouped, metric) -> pd.Series:
    """``metric`` over each epoch's own samples; ``NaN`` for a bin with none.

    The route for a time axis that is out of order or holds a ``NaT``;
    :func:`_per_epoch_in_order` is the one an ordered axis takes.

    ``pd.Grouper`` visits every bin on the clock grid between the first and
    last sample, including a bin no sample fell in -- a gap the caller did not
    fill -- and skdh's windowed metrics refuse a zero-length window
    (``"wlen and skip cannot be less than or equal to 0"``). Such a bin gets
    ``NaN`` here and never reaches the table: :func:`epoch_raw_signal` keeps
    only bins with samples, and the assignment aligns on index. The guard is
    the function's own and does not rely on ``nonwear.fill_gaps`` having run
    first.
    """
    return grouped[["x", "y", "z"]].apply(
        lambda g: metric(g.to_numpy()) if len(g) else np.nan
    )


def _per_epoch_in_order(accel: np.ndarray, sizes: np.ndarray, metric) -> np.ndarray:
    """``metric`` over each epoch's own samples, for a time axis in order.

    With the times in order, ``pd.Grouper``'s bins are consecutive runs of
    rows: the bin ``k`` holds the ``sizes[k]`` rows after those of the bins
    before it. So each epoch's samples are a slice of ``accel``, and the
    groupby's copy of the whole signal, with its group index, is not needed.

    Each slice is handed to ``metric`` in the memory layout a pandas group
    has (the samples contiguous, one axis after another). The order in which
    ``numpy.linalg.norm`` adds the three squares sets the last bit of ENMO and
    MAD, and numpy is free to choose it by layout (numpy 2.5 happens to choose
    the same order for both), so the same layout keeps the values those of
    :func:`_per_epoch` whatever it chooses.
    ``tests/preprocessing/sensors/accelerometer/test_epoching.py`` compares
    the two bit for bit.

    Parameters
    ----------
    accel : numpy.ndarray
        ``(N, 3)`` float64, in time order.
    sizes : numpy.ndarray
        Samples in each bin, in time order, empty bins included; they sum to ``N``.
    metric : callable
        ``metrics.enmo`` or ``metrics.mad``.

    Returns
    -------
    numpy.ndarray
        float64, one value per bin that holds samples, in time order.
    """
    stops = np.cumsum(sizes)
    if len(stops) and stops[-1] != len(accel):
        raise ValueError(f"the bins hold {stops[-1]} samples, the signal {len(accel)}")
    starts = stops - sizes
    return np.array(
        [metric(np.asfortranarray(accel[a:b])) for a, b in zip(starts, stops) if b > a],
        dtype=float,
    )


def epoch_raw_signal(
    time,
    accel: np.ndarray,
    wear: np.ndarray,
    *,
    participant_id: str,
    session_id: str | None = None,
    source: str,
    epoch_length_s: int = 60,
    metrics: str | tuple[str, ...] = ("enmo", "mad"),
    temperature: np.ndarray | None = None,
    temperature_range_c: tuple[float, float] | None = None,
    min_temperature_coverage: float = DEFAULT_MIN_TEMPERATURE_COVERAGE,
) -> pd.DataFrame:
    """Bin a raw-signal table into the canonical epoch-level table.

    Parameters
    ----------
    time : array-like of datetime64
        Naive local timestamps, one per sample -- the continuous,
        gap-filled series ``nonwear.process()`` produces.
    accel : numpy.ndarray
        ``(N, 3)`` array of calibrated accelerations in units of ``g``,
        aligned to ``time``.
    wear : numpy.ndarray
        ``(N,)`` boolean array, aligned to ``time`` -- ``nonwear.process()``'s
        ``wear_flag`` output (already False at both real non-wear and
        gap-filled samples).
    participant_id : str
        Attached to every output row.
    session_id : str or None, optional
        The deployment these samples came from, attached to every output
        row. ``None`` (the default) writes ``<NA>``, which is what a cohort
        with no session concept means -- not a value to be filled in later.
        Callers run one session at a time (``sensors_extraction._process_session``),
        so this is a scalar rather than a per-sample array.
    source : str
        Provenance string attached to every output row, e.g. ``"icl_AX6"``
        -- study acronym and device model (``datasets/axivity/adapt.compose_source``).
    epoch_length_s : int, optional
        Epoch length in seconds. Must be one of
        :data:`~riseup.preprocessing.schema.ALLOWED_RAW_ACC_EPOCH_LENGTHS_S`
        -- any other value raises ``ValueError``. Default 60.
    metrics : str or tuple of str, optional
        Which of ``"enmo"``/``"mad"`` to compute. A single name, a tuple/list
        of names, or unspecified (default) for both. The unrequested
        column, if any, is still present in the output but left ``NaN``.
    temperature : numpy.ndarray, optional
        ``(N,)`` array of temperature in degC, aligned to ``time`` --
        ``nonwear.process()``'s ``temperature`` output. ``None`` (default) is
        a device that records none (ActiGraph ``.gt3x``, and every vendor
        path), and leaves ``temp_avg`` null on every row, exactly as
        ``steps``/``hr_avg`` are null here.
    temperature_range_c : tuple of float, optional
        ``(lower, upper)`` plausibility bound in degC. **Required whenever
        ``temperature`` is supplied** -- there is deliberately no default in
        this function body; the caller owns the bound,
        and ``sensors_extraction.DEFAULT_TEMPERATURE_RANGE_C`` is where it is
        declared. Samples outside it are excluded from the epoch mean and
        count against :data:`DEFAULT_MIN_TEMPERATURE_COVERAGE`.
    min_temperature_coverage : float, optional
        Fraction of an epoch's samples that must be in-bound before
        ``temp_avg`` is reported. Default
        :data:`DEFAULT_MIN_TEMPERATURE_COVERAGE`; see that constant for why the
        denominator is *samples present* rather than *samples expected*.

    Returns
    -------
    pd.DataFrame
        One row per epoch, columns/dtypes per ``schema.py``'s
        ``EPOCH_COLUMNS``/``EPOCH_DTYPES``. ``timestamp`` is each epoch's
        start, clock-aligned (e.g. 60s epochs start on the minute).
    """
    if epoch_length_s not in ALLOWED_RAW_ACC_EPOCH_LENGTHS_S:
        raise ValueError(
            f"epoch_length_s must be one of {ALLOWED_RAW_ACC_EPOCH_LENGTHS_S}, "
            f"got {epoch_length_s!r}. Coarser resolutions are reached by epoching "
            "finely and then calling tables/epochs.aggregate_epochs()."
        )

    if isinstance(metrics, str):
        metrics = (metrics,)
    metrics = tuple(metrics)
    if not metrics or not set(metrics) <= set(ALLOWED_METRICS):
        raise ValueError(
            f"metrics must be a non-empty subset of {ALLOWED_METRICS}, "
            f"got {metrics!r}"
        )

    if temperature is not None and temperature_range_c is None:
        raise ValueError(
            "temperature was supplied without temperature_range_c. The plausibility "
            "bound decides which samples enter temp_avg, and an epoch mean is "
            "computed once -- a contaminated one cannot be repaired downstream, only "
            "rejected. Pass the caller's own bound (sensors_extraction."
            "DEFAULT_TEMPERATURE_RANGE_C) rather than having one defaulted here."
        )
    if not 0.0 <= min_temperature_coverage <= 1.0:
        raise ValueError(
            f"min_temperature_coverage must be a fraction in [0, 1], "
            f"got {min_temperature_coverage!r}"
        )

    accel_arr = np.asarray(accel, dtype=float)
    time_index = pd.to_datetime(np.asarray(time))
    # In order (and so with no NaT), each epoch's samples are a run of rows, and
    # ENMO and MAD are taken from slices of `accel_arr` (_per_epoch_in_order);
    # otherwise the axes ride in the frame for the groupby to gather them.
    in_order = bool(time_index.is_monotonic_increasing)
    columns = {"time": time_index, "wear": np.asarray(wear, dtype=bool)}
    if not in_order:
        columns.update(x=accel_arr[:, 0], y=accel_arr[:, 1], z=accel_arr[:, 2])
    frame = pd.DataFrame(columns)
    del columns
    if temperature is not None:
        # Only the in-bound samples are kept as values; the rest become NaN and
        # are counted separately, so one groupby yields both the mean and the
        # coverage it was computed under. NaN never counts as in-bound -- an
        # absent reading is not a plausible one.
        lower, upper = temperature_range_c
        temperature_arr = np.asarray(temperature, dtype=float)
        in_bound = (temperature_arr >= lower) & (temperature_arr <= upper)
        frame["temp_in_bound"] = np.where(in_bound, temperature_arr, np.nan)

    grouped = frame.groupby(pd.Grouper(key="time", freq=f"{epoch_length_s}s"))
    epochs = grouped.agg(wear_flag=("wear", "all"), n_samples=("wear", "size"))
    # Every bin's size, the empty ones included, before they are dropped: where the
    # axis is in order, these are the runs of rows each epoch's samples occupy.
    sizes = epochs["n_samples"].to_numpy()
    epochs = epochs[epochs["n_samples"] > 0]

    # signal_metrics.enmo/mad wrap skdh.activity.metrics.metric_enmo/metric_mad,
    # called per-group with wlen = the group's own sample count -- see
    # metrics.py's docstring for why this reduces to skdh's own
    # windowed formula applied to exactly this epoch's samples.
    for name, metric in (("enmo", signal_metrics.enmo), ("mad", signal_metrics.mad)):
        if name in metrics:
            epochs[name] = (
                _per_epoch_in_order(accel_arr, sizes, metric)
                if in_order
                else _per_epoch(grouped, metric)
            )

    # temp_avg: the mean over in-bound samples, reported only where enough of
    # the epoch was in-bound. `mean` skips NaN, so the numerator is already the
    # in-bound mean; `count` gives the in-bound sample count for the coverage
    # ratio. An epoch with no in-bound sample yields NaN from `mean` and 0 from
    # `count`, so both routes to "nothing measurable here" give null.
    if temperature is not None:
        in_bound_mean = grouped["temp_in_bound"].mean().reindex(epochs.index)
        n_in_bound = grouped["temp_in_bound"].count().reindex(epochs.index)
        coverage = n_in_bound.to_numpy(dtype=float) / epochs["n_samples"].to_numpy(dtype=float)
        epochs["temp_avg"] = np.where(
            coverage >= min_temperature_coverage, in_bound_mean.to_numpy(dtype=float), np.nan
        )
    else:
        epochs["temp_avg"] = np.nan

    epochs = epochs.reset_index().rename(columns={"time": "timestamp"})
    epochs["participant_id"] = participant_id
    epochs["session_id"] = pd.NA if session_id is None else session_id
    epochs["epoch_length_s"] = epoch_length_s
    epochs["source"] = source
    for column in ALLOWED_METRICS:
        if column not in epochs:
            epochs[column] = np.nan
    epochs["steps"] = np.nan
    epochs["hr_avg"] = np.nan
    # Placeholders for the channels other modalities fill in. Written null here
    # so the frame is EPOCH_COLUMNS-shaped whatever ran, and overwritten
    # wholesale by `sensors_extraction._join_modality` where a pipeline did run.
    # Null is the right resting value: it says "no such measurement on this
    # row", which is exactly true for a device with no EDA and for an epoch the
    # EDA stream did not reach.
    for column in _MODALITY_CHANNELS:
        epochs[column] = np.nan
    epochs["n_valid_minutes"] = pd.NA
    epochs["sleep_stage"] = pd.NA

    return epochs[EPOCH_COLUMNS].astype(EPOCH_DTYPES)
