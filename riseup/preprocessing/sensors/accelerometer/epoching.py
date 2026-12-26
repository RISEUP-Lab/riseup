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

The six raw resolutions share one code path and divide 60 s exactly, so
every one of them is clock-aligned.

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
still computed and reported for a non-worn epoch (not masked to NaN); it is
the downstream consumer's choice whether to filter on ``wear_flag``, not this
module's. The one exception is a sample the gap filling **wrote** rather than
the device recorded (``filled``, from ``nonwear.fill_gaps``): it is left out of
``enmo``/``mad`` as if absent, since a device at rest written into a hole is
not a measurement. An epoch filled throughout has no movement value (NaN); one
filled in part is computed from its recorded samples, as an epoch the
recording covers only in part (a recording's first and last) always was. No
threshold on the recorded share is applied, because none is applied to a
recording's edge epochs either.

``n_valid_minutes`` is left null here -- it is a vendor-path column (native
to Fitbit's own hourly aggregates); there is no equivalent quality proxy
defined for the raw-signal path, so no value is invented for it.
(``tables/epochs.aggregate_epochs()`` does populate it when it coarsens such a
table, deriving it from ``wear_flag`` -- at that point the contributing source
epochs are many rather than one, so "how much of this epoch is valid" becomes a
measured quantity rather than an invented one.)
``steps``/``hr_avg`` are likewise always null (vendor-only columns).
``temp_avg`` is the one channel here that is null *conditionally*: populated
wherever the device records a temperature channel (the Axivity devices, the
Empatica E4 and the EmbracePlus), null where a recording has none. It is a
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

from riseup.preprocessing import timebase
from riseup.preprocessing.sensors.accelerometer import metrics as signal_metrics
from riseup.preprocessing.sensors.checks import check_number, check_one_per_sample, check_ordered_pair, check_share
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


def _per_epoch(grouped, metric, *, skip_filled: bool = False) -> pd.Series:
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

    With ``skip_filled``, the grouped frame carries a ``filled`` column and
    only the samples it marks False (recorded) enter the metric, ``NaN`` for an
    epoch with none, as :func:`_recorded_metric` does on the ordered route.
    """
    if not skip_filled:
        return grouped[["x", "y", "z"]].apply(
            lambda g: metric(g.to_numpy()) if len(g) else np.nan
        )

    def recorded_only(g):
        kept = g.loc[~g["filled"].to_numpy(dtype=bool), ["x", "y", "z"]]
        return metric(kept.to_numpy()) if len(kept) else np.nan

    return grouped[["x", "y", "z", "filled"]].apply(recorded_only)


def _recorded_metric(samples: np.ndarray, filled: np.ndarray, metric) -> float:
    """``metric`` over one epoch's recorded samples: those ``filled`` marks False.

    A filled sample is treated as absent, as a sample outside the recording
    is: an epoch with no filled sample is computed exactly as without the
    mask, one filled in part from the samples it recorded, and one filled
    throughout has no value (``NaN``).
    """
    if not filled.any():
        return metric(np.asfortranarray(samples))
    if filled.all():
        return np.nan
    return metric(np.asfortranarray(samples[~filled]))


def _per_epoch_in_order(
    accel: np.ndarray, sizes: np.ndarray, metric, filled: np.ndarray | None = None
) -> np.ndarray:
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
    filled : numpy.ndarray, optional
        ``(N,)`` bool, True at the samples the gap filling wrote, which are
        left out of each epoch's metric (:func:`_recorded_metric`). ``None``
        takes every sample.

    Returns
    -------
    numpy.ndarray
        float64, one value per bin that holds samples, in time order; ``NaN``
        for a bin whose every sample ``filled`` marks.
    """
    stops = np.cumsum(sizes)
    if len(stops) and stops[-1] != len(accel):
        raise ValueError(f"the bins hold {stops[-1]} samples, the signal {len(accel)}")
    starts = stops - sizes
    if filled is None:
        return np.array(
            [metric(np.asfortranarray(accel[a:b])) for a, b in zip(starts, stops) if b > a],
            dtype=float,
        )
    return np.array(
        [_recorded_metric(accel[a:b], filled[a:b], metric) for a, b in zip(starts, stops) if b > a],
        dtype=float,
    )


def check_settings(
    *,
    epoch_length_s: int = 60,
    metrics: str | tuple[str, ...] = ("enmo", "mad"),
    temperature_range_c: tuple[float, float] | None = None,
    min_temperature_coverage: float = DEFAULT_MIN_TEMPERATURE_COVERAGE,
) -> None:
    """Refuse a setting :func:`epoch_raw_signal` cannot use, before any signal is read.

    The parameters are :func:`epoch_raw_signal`'s, with its defaults; the ones
    written to every row as given (``participant_id``, ``session_id``,
    ``source``) are the canonical gate's to check.

    Raises
    ------
    ValueError
        If ``epoch_length_s`` is not one of ``ALLOWED_RAW_ACC_EPOCH_LENGTHS_S``;
        if ``metrics`` is empty or names anything but those of
        :data:`ALLOWED_METRICS`; if ``temperature_range_c`` is given and does
        not hold two finite numbers with the lower below the upper (a reversed
        range would leave ``temp_avg`` empty in every epoch); if
        ``min_temperature_coverage`` is not between 0 and 1.
    TypeError
        If ``min_temperature_coverage`` or an end of ``temperature_range_c`` is
        not a number, or ``temperature_range_c`` is not a sequence.
    """
    if epoch_length_s not in ALLOWED_RAW_ACC_EPOCH_LENGTHS_S:
        raise ValueError(
            f"epoch_length_s must be one of {ALLOWED_RAW_ACC_EPOCH_LENGTHS_S}, "
            f"got {epoch_length_s!r}. Coarser resolutions are reached by epoching "
            "finely and then calling tables/epochs.aggregate_epochs()."
        )
    chosen = (metrics,) if isinstance(metrics, str) else tuple(metrics)
    if not chosen or not set(chosen) <= set(ALLOWED_METRICS):
        raise ValueError(
            f"metrics must be a non-empty subset of {ALLOWED_METRICS}, "
            f"got {metrics!r}"
        )
    if temperature_range_c is not None:
        check_ordered_pair(
            "temperature_range_c", temperature_range_c, unit="°C",
            why="no temperature would lie in it, and temp_avg would be empty in every epoch",
        )
    check_share("min_temperature_coverage", min_temperature_coverage)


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
    filled: np.ndarray | None = None,
) -> pd.DataFrame:
    """Summarise a raw accelerometer signal into epochs of movement, wear and temperature.

    An *epoch* is a fixed slice of time (a minute by default) that one row
    of the ``epochs`` table summarises. This function cuts one session's
    signal into epochs aligned to the clock, so that a 60-second epoch
    starts on the minute, and gives each epoch four values:

    - ``enmo``, the *Euclidean norm minus one* (van Hees et al. 2013): the
      length of each acceleration sample minus 1 *g*, with negative values
      set to zero, averaged over the epoch;
    - ``mad``, the *mean amplitude deviation* (Vähä-Ypyä et al. 2015): the
      average distance of each sample's length from the epoch's mean
      length;
    - ``wear_flag``, which is ``True`` only if every sample of the epoch was
      worn;
    - ``temp_avg``, the mean of the epoch's plausible temperature samples.

    ENMO and MAD are computed by scikit-digital-health
    (``skdh.activity.metrics.metric_enmo`` and ``metric_mad``), over each
    epoch's own samples and whether or not the epoch was worn: to keep worn
    time only, filter on ``wear_flag`` afterwards. Samples that did not come
    from the device, written to fill a gap in the recording, can be named
    with ``filled``: they are left out of ENMO and MAD, so a gap reads as
    missing movement and not as a device lying still. Use the function on a
    calibrated signal, with a record of when the device was worn
    (``wear``), one *session* at a time (a session is one deployment of a
    device on a participant).

    Parameters
    ----------
    time : array-like of datetime64
        The time of each sample, as times without a time zone, in the
        wearer's local time. Epochs are aligned to this clock. Times that
        carry a time zone are refused.
    accel : numpy.ndarray of shape (N, 3)
        The acceleration along the three axes, in *g*, one row per value of
        ``time``. ENMO subtracts exactly 1 *g*, so calibrate the signal
        first.
    wear : numpy.ndarray of bool, shape (N,)
        Whether the device was worn at each sample. In RISE UP's own
        pipeline this mask comes from the non-wear step, which also fills
        the gaps of a recording with samples marked as not worn. Where you
        have no such mask, an array of ``True`` counts every sample as
        worn.
    participant_id : str
        Written to every row.
    session_id : str or None, default None
        The session these samples belong to, written to every row. ``None``
        writes a missing value, for a study that has no sessions.
    source : str
        Written to every row's ``source`` column, which says where a row's
        values come from. RISE UP's commands write the study's acronym and
        the device model, such as ``"mystudy_E4"``.
    epoch_length_s : int, default 60
        The length of an epoch, in seconds: 1, 5, 10, 15, 30 or 60. For
        longer epochs, such as hours, make minute epochs here and combine
        them with ``riseup.preprocessing.aggregate_epochs``.
    metrics : str or tuple of str, default ("enmo", "mad")
        Which movement measures to compute: ``"enmo"``, ``"mad"`` or both.
        The column of a measure you leave out is still returned, and empty.
    temperature : numpy.ndarray of shape (N,), optional
        The temperature channel, in °C, one value per value of ``time``. By
        default there is none, and ``temp_avg`` is empty in every row.
    temperature_range_c : tuple of float, optional
        The lowest and highest plausible temperature, in °C, two finite
        numbers with the lowest below the highest; both ends are allowed.
        Required whenever ``temperature`` is given. A sample
        outside the range, or missing, does not enter ``temp_avg`` and
        counts against ``min_temperature_coverage``. RISE UP's commands use
        ``(10, 45)`` for a sensor that reads the device's own temperature
        (the Axivity's) and ``(25, 40)`` for one that reads the skin (the
        E4's and the EmbracePlus's).
    min_temperature_coverage : float, default 0.5
        The share of an epoch's samples, from 0 to 1, that must have a
        plausible temperature for ``temp_avg`` to be reported. Below it,
        ``temp_avg`` is empty for that epoch.
    filled : numpy.ndarray of bool, shape (N,), optional
        Which samples were written to fill a gap in the recording rather
        than recorded by the device, one value per value of ``time``. A
        filled sample is left out of ``enmo`` and ``mad`` as if it were
        absent: an epoch whose every sample was filled gets both empty, and
        an epoch filled in part gets them from its recorded samples alone.
        ``wear_flag`` and ``temp_avg`` do not read it; RISE UP's own
        pipeline marks every filled sample as not worn in ``wear``. By
        default no sample counts as filled, and every sample enters ENMO and
        MAD.

    Returns
    -------
    pandas.DataFrame
        One row per epoch that holds at least one sample, in time order,
        with every column of the canonical ``epochs`` table. This function
        fills these:

        - ``participant_id``, ``session_id``, ``source`` (string): as given.
        - ``timestamp`` (``datetime64[ns]``): the start of the epoch.
        - ``epoch_length_s`` (``int64``): as given.
        - ``enmo``, ``mad`` (``float64``): in *g*; empty in an epoch whose
          every sample ``filled`` marks.
        - ``temp_avg`` (``float64``): in °C.
        - ``wear_flag`` (nullable ``boolean``): never missing here.

        The other columns are returned empty, because they belong to other
        sensors, to consumer devices or to later steps: ``steps``,
        ``hr_avg``, ``eda_scl_mean``, ``eda_valid_fraction``,
        ``eda_scr_count``, ``eda_scr_amplitude_sum``, ``bvp_quality_mean``,
        ``n_valid_minutes`` and ``sleep_stage``.

        ``sleep_stage`` is the one a later accelerometer step fills: RISE
        UP's own pipeline marks each epoch from the minutes that
        ``detect_sleep`` scores. No public function does that on its own,
        and ``riseup.preprocessing.extract_canonical_tables`` runs the
        whole chain. Passed as they are to ``aggregate_sleep_episodes``,
        these epochs give nights with nothing counted from the epochs (see
        its card).

    Raises
    ------
    ValueError
        If ``epoch_length_s`` is not one of the six allowed lengths; if
        ``metrics`` is empty or names anything but ``"enmo"`` and
        ``"mad"``; if ``temperature_range_c`` is not two finite numbers
        with the lowest below the highest; if ``min_temperature_coverage``
        is not between 0 and 1; if ``time`` carries a time zone; if
        ``accel`` does not have one row of three values per value of
        ``time``, or ``wear``, ``temperature`` or ``filled`` one value; if
        ``temperature`` is given without ``temperature_range_c``. Each is
        checked before any work is done.
    TypeError
        If ``min_temperature_coverage`` or an end of
        ``temperature_range_c`` is not a number, or ``temperature_range_c``
        is not a pair at all (a single number, say).

    See Also
    --------
    - ``riseup.preprocessing.sensors.accelerometer.calibrate``: the step
      that should come before.
    - ``riseup.preprocessing.sensors.accelerometer.detect_sleep``: the
      other step that reads the same signal, for sleep.
    - ``riseup.preprocessing.aggregate_epochs``: combine these epochs into
      longer ones, such as hours.
    - ``riseup.preprocessing.extract_canonical_tables``: run the whole
      chain on one participant's files, including the steps that have no
      function of their own (detecting non-wear, filling gaps and marking
      each epoch's sleep stage).

    Notes
    -----
    An epoch that the signal covers only in part, as the first and the last
    of a recording usually are, gets a row computed from the samples it
    has. An epoch with no sample at all gets no row. A filled sample counts
    as absent for ENMO and MAD in the same way, but an epoch made only of
    filled samples keeps its row, with ``wear_flag`` from ``wear`` and the
    two movement columns empty.

    ``temp_avg``, like ``enmo`` and ``mad``, is computed whether or not the
    epoch was worn.

    References
    ----------
    van Hees VT, Gorzelniak L, Dean León EC, Eder M, Pias M, Taherian S,
    Ekelund U, Renström F, Franks PW, Horsch A, Brage S (2013). Separating
    movement and gravity components in an acceleration signal and
    implications for the assessment of human daily physical activity.
    *PLoS ONE* 8(4):e61691. doi:10.1371/journal.pone.0061691.

    Vähä-Ypyä H, Vasankari T, Husu P, Suni J, Sievänen H (2015). A
    universal, accurate intensity-based classification of different
    physical activities using raw data of accelerometer. *Clin Physiol
    Funct Imaging* 35(1):64–70. doi:10.1111/cpf.12127.

    The library that implements them: Adamowicz L, Christakis Y, Czech MD,
    Adamusiak T (2022). SciKit Digital Health: Python package for
    streamlined wearable inertial sensor data processing. *JMIR mHealth
    uHealth* 10(4):e36762. doi:10.2196/36762.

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

    The device's ``temp.csv`` has the same two header rows and one skin
    temperature every quarter of a second, so each value is repeated for
    its eight acceleration samples. The examples take the signal as it was
    read and count every sample as worn; a full run calibrates the signal
    and detects non-wear first.

    >>> temp_file = acc_file.replace("acc.csv", "temp.csv")
    >>> temperature = np.repeat(pd.read_csv(temp_file, header=None, skiprows=2)[0].to_numpy(), 8)
    >>> worn = np.ones(len(accel), dtype=bool)

    One row per minute, with the default settings:

    >>> from riseup.preprocessing.sensors.accelerometer import epoch_raw_signal
    >>> epochs = epoch_raw_signal(
    ...     time, accel, worn,
    ...     participant_id="sub-demo-001", session_id="ses-01", source="demo_sessions_E4",
    ...     temperature=temperature, temperature_range_c=(25, 40),
    ... )
    >>> epochs.shape
    (2460, 18)
    >>> epochs[["timestamp", "enmo", "mad", "temp_avg", "wear_flag"]].head(3).round(3)
                timestamp   enmo    mad  temp_avg  wear_flag
    0 2025-02-03 20:00:00  0.217  0.111    33.047       True
    1 2025-02-03 20:01:00  0.215  0.110    33.064       True
    2 2025-02-03 20:02:00  0.010  0.006    33.057       True

    One sample that was not worn makes its whole epoch not worn. Here the
    first ten seconds are marked as off the wrist, the epochs are 30 seconds
    long, and only ENMO is asked for:

    >>> worn[: int(10 * hz)] = False
    >>> halves = epoch_raw_signal(
    ...     time, accel, worn, participant_id="sub-demo-001", source="demo_sessions_E4",
    ...     epoch_length_s=30, metrics="enmo",
    ... )
    >>> halves[["timestamp", "enmo", "mad", "wear_flag"]].head(3).round(3)
                timestamp   enmo  mad  wear_flag
    0 2025-02-03 20:00:00  0.217  NaN      False
    1 2025-02-03 20:00:30  0.217  NaN       True
    2 2025-02-03 20:01:00  0.215  NaN       True

    Samples written to fill a gap in a recording are not measurements. Here
    the first 90 seconds stand for such a gap: they are marked as filled
    and, as RISE UP's pipeline marks them, not worn. The minute filled
    throughout has no ENMO or MAD; the next, filled for its first half, has
    them from its second half alone:

    >>> filled = np.zeros(len(accel), dtype=bool)
    >>> filled[: int(90 * hz)] = True
    >>> holed = epoch_raw_signal(
    ...     time, accel, ~filled, participant_id="sub-demo-001", source="demo_sessions_E4",
    ...     filled=filled,
    ... )
    >>> holed[["timestamp", "enmo", "mad", "wear_flag"]].head(3).round(3)
                timestamp   enmo    mad  wear_flag
    0 2025-02-03 20:00:00    NaN    NaN      False
    1 2025-02-03 20:01:00  0.216  0.110      False
    2 2025-02-03 20:02:00  0.010  0.006       True
    """
    check_settings(
        epoch_length_s=epoch_length_s,
        metrics=metrics,
        temperature_range_c=temperature_range_c,
        min_temperature_coverage=min_temperature_coverage,
    )
    timebase.check_naive_times(time, name="time")
    check_one_per_sample(len(time), accel=accel, wear=wear, temperature=temperature, filled=filled)
    if isinstance(metrics, str):
        metrics = (metrics,)
    metrics = tuple(metrics)

    # The plausibility bound has no default in this function on purpose: the caller
    # owns it, and sensors_extraction.DEFAULT_TEMPERATURE_RANGE_C is where the
    # pipeline declares its own.
    if temperature is not None and temperature_range_c is None:
        raise ValueError(
            "temperature was supplied without temperature_range_c. The plausibility "
            "bound decides which samples enter temp_avg, and an epoch mean is "
            "computed once -- a contaminated one cannot be repaired downstream, only "
            "rejected. Pass the caller's own bound (sensors_extraction."
            "DEFAULT_TEMPERATURE_RANGE_C) rather than having one defaulted here."
        )
    accel_arr = np.asarray(accel, dtype=float)
    time_index = pd.to_datetime(np.asarray(time))
    # The samples the gap filling wrote, left out of ENMO and MAD; None where
    # none was, so a signal with no hole takes exactly the arithmetic it took
    # before the mask existed.
    filled_arr = None
    if filled is not None:
        filled_arr = np.asarray(filled, dtype=bool)
        if not filled_arr.any():
            filled_arr = None
    # In order (and so with no NaT), each epoch's samples are a run of rows, and
    # ENMO and MAD are taken from slices of `accel_arr` (_per_epoch_in_order);
    # otherwise the axes ride in the frame for the groupby to gather them.
    in_order = bool(time_index.is_monotonic_increasing)
    columns = {"time": time_index, "wear": np.asarray(wear, dtype=bool)}
    if not in_order:
        columns.update(x=accel_arr[:, 0], y=accel_arr[:, 1], z=accel_arr[:, 2])
        if filled_arr is not None:
            columns["filled"] = filled_arr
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
    # A filled sample is left out as if absent: a hole's epoch has no movement
    # value, and a partly filled one is computed from its recorded samples, as
    # an epoch the recording covers only in part is.
    for name, metric in (("enmo", signal_metrics.enmo), ("mad", signal_metrics.mad)):
        if name in metrics:
            epochs[name] = (
                _per_epoch_in_order(accel_arr, sizes, metric, filled_arr)
                if in_order
                else _per_epoch(grouped, metric, skip_filled=filled_arr is not None)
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
    # One value for every row, not one per sample: callers run one session at a
    # time (sensors_extraction._process_session). <NA> is what a cohort with no
    # session concept means, not a value to be filled in later.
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
