"""BVP beats and quality -> the canonical ``hr_avg`` and ``bvp_quality_mean``.

Bins onto the same calendar-aligned grid as
``sensors/accelerometer/epoching.py``, so the frames join exactly.

``hr_avg`` is a **beat** statistic -- the mean of the instantaneous rates whose
closing beat falls in the epoch -- while ``bvp_quality_mean`` is a **sample**
statistic, the mean of the per-sample index over the epoch. That asymmetry is
deliberate: a rate exists only where a beat was detected, so averaging over
samples would silently weight by nothing.

Both are null where the measurement does not exist: an epoch with no plausible
beat has no rate, and ``0`` bpm is not a heart rate. An epoch in which **no
peak was detected** has no quality: NeuroKit2 scores each pulse wave and holds
that score forward to the next detected peak, so a stretch with no pulse wave
in it would otherwise inherit the score of the last wave before it, however
high. An epoch whose quality was never computed
(``--no-bvp-quality``) has no index either, and ``0.0`` would read as a
uniquely terrible one.
"""

import numpy as np
import pandas as pd

#: The columns this module produces, in ``schema.EPOCH_COLUMNS`` order.
BVP_CHANNELS: tuple[str, ...] = ("hr_avg", "bvp_quality_mean")


def epoch_bvp(
    time,
    beats: dict,
    quality_index=None,
    *,
    epoch_length_s: int,
) -> pd.DataFrame:
    """Bin one session's BVP-derived quantities into epoch channels.

    Parameters
    ----------
    time : array-like of datetime64
        Naive local timestamps, one per BVP **sample**.
    beats : dict
        As ``beats.detect_beats`` returns: ``beat_index``/``rate_bpm`` for the
        rate, ``peak_index`` (the detected, uncorrected peaks) for which
        epochs a quality is reported in.
    quality_index : array-like of float, optional
        Per-sample quality, as ``quality.pulse_quality`` returns, or ``None``
        when the pass did not run.
    epoch_length_s : int
        Epoch length in seconds. No default.

    Returns
    -------
    pd.DataFrame
        ``timestamp`` plus :data:`BVP_CHANNELS`, one row per epoch containing at
        least one BVP sample. ``bvp_quality_mean`` is null in an epoch holding
        no detected peak.
    """
    stamps = pd.to_datetime(np.asarray(time))
    if len(stamps) == 0:
        return pd.DataFrame({"timestamp": pd.to_datetime([])}).assign(
            **{c: pd.Series(dtype="float64") for c in BVP_CHANNELS}
        )

    has_quality = quality_index is not None
    index_values = (
        np.asarray(quality_index, dtype=float)
        if has_quality
        else np.full(len(stamps), np.nan)
    )
    if index_values.size != len(stamps):
        raise ValueError(
            f"quality index has length {index_values.size} against BVP's {len(stamps)}"
        )

    # The epoch spine: every bin that holds a BVP sample, so an epoch the
    # stream covered but in which no beat was found still gets a row (with a
    # null rate), rather than vanishing and reading as uncovered.
    frame = pd.DataFrame({"time": stamps, "quality": index_values})
    grouped = frame.groupby(pd.Grouper(key="time", freq=f"{epoch_length_s}s"))
    epochs = grouped.agg(n_samples=("quality", "size"), quality_mean=("quality", "mean"))
    epochs = epochs[epochs["n_samples"] > 0]

    beat_index = np.asarray(beats["beat_index"], dtype=int)
    rates = np.asarray(beats["rate_bpm"], dtype=float)
    totals, counts = _per_epoch(epochs.index, stamps, beat_index, rates, epoch_length_s)
    # Null where no beat landed -- np.where would evaluate 0/0 first.
    hr = np.divide(totals, counts, out=np.full(len(epochs), np.nan), where=counts > 0)

    quality_mean = np.full(len(epochs), np.nan)
    if has_quality:
        peak_index = np.asarray(beats["peak_index"], dtype=int)
        _, n_peaks = _per_epoch(
            epochs.index, stamps, peak_index, np.ones(peak_index.size), epoch_length_s
        )
        quality_mean = np.where(n_peaks > 0, epochs["quality_mean"].to_numpy(dtype=float), np.nan)

    return pd.DataFrame(
        {
            "timestamp": epochs.index,
            "hr_avg": hr,
            "bvp_quality_mean": quality_mean,
        }
    ).reset_index(drop=True)


def _per_epoch(epoch_starts, stamps, sample_index, values, epoch_length_s):
    """Sum and count of ``values`` by the epoch their sample falls in."""
    totals = np.zeros(len(epoch_starts))
    counts = np.zeros(len(epoch_starts))
    if sample_index.size:
        bins = pd.DatetimeIndex(stamps[sample_index]).floor(f"{epoch_length_s}s")
        position = epoch_starts.get_indexer(bins)
        known = position >= 0
        np.add.at(totals, position[known], values[known])
        np.add.at(counts, position[known], 1.0)
    return totals, counts
