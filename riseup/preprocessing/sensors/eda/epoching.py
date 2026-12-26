"""EDA samples -> the four canonical ``epochs`` EDA channels.

Bins one session's EDA onto the same calendar-aligned grid
``sensors/accelerometer/epoching.py`` uses, so the frames join exactly on
``timestamp`` rather than approximately.

The four channels, and why two of them are computed differently
---------------------------------------------------------------

``eda_scl_mean`` and ``eda_valid_fraction`` are **sample statistics**: the mean
of the epoch's valid samples, and the share of its samples that were valid.
Neither needs the decomposition, which is the point -- tonic level is a *level*,
so a valid span far too short to filter still contributes one, and the channel
with the strongest free-living evidence behind it is also the one least coupled
to the fragile machinery.

``eda_scr_count`` and ``eda_scr_amplitude_sum`` are **event statistics**,
attributed to the epoch each response's peak falls in. They are null -- not zero
-- wherever no analysable segment covered the epoch. That distinction is the
"absence must not look like data" rule in one column: ``0.0`` asserts "no response
happened here", which is a measurement, and we did not make it.
"""

import numpy as np
import pandas as pd

from ...windowing.dense import epochs_per_day
from .. import checks

#: Fraction of an epoch's EDA samples that must be Kleckner-valid before
#: ``eda_scl_mean`` is reported. Mirrors
#: ``sensors/accelerometer/epoching.DEFAULT_MIN_TEMPERATURE_COVERAGE`` and is set
#: to the same 0.5 deliberately: two coverage rules that differ only by an
#: unexplained constant are two rules nobody can remember.
DEFAULT_MIN_EDA_COVERAGE: float = 0.5

#: The columns this module produces, in ``schema.EPOCH_COLUMNS`` order.
EDA_CHANNELS: tuple[str, ...] = (
    "eda_scl_mean",
    "eda_valid_fraction",
    "eda_scr_count",
    "eda_scr_amplitude_sum",
)


def check_min_eda_coverage(min_eda_coverage: float) -> None:
    """Refuse a coverage threshold that is not a share from 0 to 1.

    :func:`epoch_eda` calls it first, and ``eda.check_settings`` for
    ``epoch_session``, before any sample is processed.

    Raises
    ------
    TypeError
        If ``min_eda_coverage`` is not a number.
    ValueError
        If it is outside 0 to 1, or ``NaN``.
    """
    checks.check_share("min_eda_coverage", min_eda_coverage)


def epoch_eda(
    time,
    eda,
    valid,
    events: dict,
    *,
    epoch_length_s: int,
    min_eda_coverage: float = DEFAULT_MIN_EDA_COVERAGE,
) -> pd.DataFrame:
    """Bin one session's EDA into the four canonical epoch channels.

    Parameters
    ----------
    time : array-like of datetime64
        Naive local timestamps, one per EDA sample.
    eda : array-like of float
        EDA in microsiemens, aligned to ``time``.
    valid : array-like of bool
        Per-sample Kleckner verdict, aligned to ``time``.
    events : dict
        As ``decompose.scr_events`` returns.
    epoch_length_s : int
        Epoch length in seconds. No default inside a function body, by design.
        Must divide a day (``windowing.dense.epochs_per_day``): the samples
        are binned by ``pd.Grouper``, whose bins start at the first day's
        midnight, and the responses by ``DatetimeIndex.floor``, whose bins
        start at the Unix epoch, and the two grids coincide only when the
        length tiles a day.
    min_eda_coverage : float, optional
        Coverage below which ``eda_scl_mean`` is null. Default
        :data:`DEFAULT_MIN_EDA_COVERAGE`.

    Returns
    -------
    pd.DataFrame
        ``timestamp`` plus :data:`EDA_CHANNELS`, one row per epoch that has at
        least one EDA sample.

    Raises
    ------
    ValueError
        If the inputs disagree in length, ``min_eda_coverage`` is not a
        fraction, or ``epoch_length_s`` does not divide a day.
    """
    epochs_per_day(epoch_length_s)
    check_min_eda_coverage(min_eda_coverage)
    values = np.asarray(eda, dtype=float)
    flags = np.asarray(valid, dtype=bool)
    stamps = pd.to_datetime(np.asarray(time))
    if not (len(stamps) == values.size == flags.size):
        raise ValueError(
            f"time/eda/valid disagree in length: {len(stamps)}/{values.size}/{flags.size}"
        )
    if values.size == 0:
        return pd.DataFrame({"timestamp": pd.to_datetime([])}).assign(
            **{c: pd.Series(dtype="float64") for c in EDA_CHANNELS}
        )

    analysable = np.asarray(events["analysable"], dtype=bool)

    frame = pd.DataFrame(
        {
            "time": stamps,
            # Only valid samples carry a value; the rest become NaN, so one
            # groupby yields both the mean and the coverage it was computed
            # under -- the same trick `temp_avg` uses.
            "valid_value": np.where(flags, values, np.nan),
            "is_valid": flags.astype(float),
            "is_analysable": analysable.astype(float),
        }
    )
    grouped = frame.groupby(pd.Grouper(key="time", freq=f"{epoch_length_s}s"))
    epochs = grouped.agg(
        n_samples=("is_valid", "size"),
        n_valid=("is_valid", "sum"),
        n_analysable=("is_analysable", "sum"),
        valid_mean=("valid_value", "mean"),
    )
    epochs = epochs[epochs["n_samples"] > 0]

    coverage = epochs["n_valid"].to_numpy(dtype=float) / epochs["n_samples"].to_numpy(dtype=float)
    scl = np.where(
        coverage >= min_eda_coverage, epochs["valid_mean"].to_numpy(dtype=float), np.nan
    )

    # Events are attributed to the epoch their PEAK falls in -- one response,
    # one epoch, so the counts sum exactly when re-epoched to a coarser grid.
    peak_stamps = stamps[np.asarray(events["peak_index"], dtype=int)]
    counts, amplitude_sums = _bin_events(
        peak_stamps,
        np.asarray(events["amplitude"], dtype=float),
        index=epochs.index,
        epoch_length_s=epoch_length_s,
    )
    # Null, not zero, where nothing was analysable: zero would claim we looked
    # and found no response. Where a segment WAS analysed, a genuine zero is
    # exactly right and is kept.
    looked = epochs["n_analysable"].to_numpy(dtype=float) > 0
    out = pd.DataFrame(
        {
            "timestamp": epochs.index,
            "eda_scl_mean": scl,
            "eda_valid_fraction": coverage,
            "eda_scr_count": np.where(looked, counts, np.nan),
            "eda_scr_amplitude_sum": np.where(looked, amplitude_sums, np.nan),
        }
    ).reset_index(drop=True)
    return out


def _bin_events(peak_stamps, amplitudes, *, index, epoch_length_s: int):
    """Count events and sum their amplitudes into the epoch bins of ``index``.

    Refuses an ``epoch_length_s`` that does not divide a day, with or without
    events: ``floor`` places a response on a grid anchored at the Unix epoch,
    ``index`` comes from a ``pd.Grouper`` grid anchored at the first day's
    midnight, and on any other length the two disagree and responses would be
    dropped below as landing in no epoch.
    """
    epochs_per_day(epoch_length_s)
    counts = np.zeros(len(index), dtype=float)
    sums = np.zeros(len(index), dtype=float)
    if len(peak_stamps) == 0:
        return counts, sums
    bins = pd.DatetimeIndex(peak_stamps).floor(f"{epoch_length_s}s")
    position = index.get_indexer(bins)
    # -1 means a response landed outside the epochs built above, which cannot
    # happen while both come from the same samples -- guarded rather than
    # trusted, because a silent drop here would under-count.
    known = position >= 0
    np.add.at(counts, position[known], 1.0)
    np.add.at(sums, position[known], np.asarray(amplitudes, dtype=float)[known])
    return counts, sums
