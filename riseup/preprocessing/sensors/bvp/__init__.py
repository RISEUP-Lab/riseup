"""Blood volume pulse (BVP / PPG) pipeline -- raw waveform -> epoch channels.

Four stages, a module each:

1. ``beats`` -- clean, find systolic peaks, correct them for artefacts (Kubios),
   turn beat-to-beat intervals into an instantaneous rate.
2. ``quality`` -- NeuroKit's template-matching pulse quality index. Optional, and
   the expensive half.
3. ``epoching`` -- ``hr_avg`` and ``bvp_quality_mean``.
4. ``prv`` -- nocturnal pulse-rate variability, one summary per detected sleep
   episode. Runs only when the caller supplies sleep windows, and its output goes
   to ``intervals``, not to ``epochs``: a 5-minute window fits no canonical epoch
   resolution.

Why this runs over the whole recording, not only over nights
------------------------------------------------------------

Restricting BVP to detected sleep episodes was considered, on two arguments.
The **cost** argument is weak: cleaning the signal and finding the beats are
the cheap steps, and the slow one, the quality rating, can be skipped
(``compute_quality=False``). The **motion** argument holds: the pulse agrees
with the heart at rest, and the agreement worsens with physical activity
(Schaefer & Vagedes 2013), which is why the variability is computed within the
sleep period alone (``prv``).

So motion becomes a *channel* rather than a *restriction*: ``hr_avg`` is emitted
everywhere and ``bvp_quality_mean`` says how much to trust each epoch. Two
honest columns, the analyst's threshold, and no canonical table quietly
containing a decision about what counts as good enough.

NeuroKit2 arrives through the ``riseup[e4]`` extra and is imported inside the
functions that need it.
"""

from collections.abc import Mapping

import numpy as np
import pandas as pd

from ... import rawsignal, timebase
from ...windowing.dense import epochs_per_day
from .. import checks
from . import beats, epoching, prv, quality
from .beats import detect_beats
from .prv import summarise_episode

__all__ = ["epoch_session", "detect_beats", "summarise_episode"]

#: The columns ``epoch_session`` reads from ``sleep_windows``: the night's date
#: and the start and end of its sleep period, as ``detect_sleep``'s
#: ``"nightly"`` table names them.
SLEEP_WINDOW_COLUMNS: tuple[str, ...] = ("night_date", "tso_start", "tso_end")

#: The night summary's counts, nullable integers; its other columns are
#: ``float64`` whether or not a night was measured.
_PRV_COUNT_COLUMNS: tuple[str, ...] = (
    "prv_n_windows_valid", "prv_n_windows_total", "prv_window_length_s",
)
_PRV_VALUE_COLUMNS: tuple[str, ...] = tuple(
    name for name in prv.PRV_CHANNELS if name not in _PRV_COUNT_COLUMNS
)


def check_settings(
    *,
    epoch_length_s: int,
    fs: float | None = None,
    hr_range_bpm: tuple[float, float] = beats.DEFAULT_HR_RANGE_BPM,
    compute_quality: bool = True,
    clean_method: str = beats.DEFAULT_CLEAN_METHOD,
    peak_method: str = beats.DEFAULT_PEAK_METHOD,
    quality_method: str = quality.DEFAULT_QUALITY_METHOD,
    peak_refinement: str = beats.DEFAULT_PEAK_REFINEMENT,
    peak_correction: str = beats.DEFAULT_PEAK_CORRECTION,
    max_gap_s: float | None = None,
    prv_kwargs: dict | None = None,
) -> None:
    """Refuse a setting ``epoch_session`` would refuse or mishandle, whatever the recording.

    The settings are ``epoch_session``'s, every parameter but the data
    (``chunk``, ``sleep_windows``) and ``label``, with its names and
    defaults; it covers what ``epoch_session`` passes on to
    ``detect_beats`` (``beats.check_settings``), to the quality step
    (``quality.check_method``) and to ``summarise_episode``
    (``prv.check_settings``, on ``prv_kwargs``). ``epoch_session`` runs it
    first, and again once it has read the sampling rate from the times: with
    ``fs=None`` the checks that need the rate wait for it.

    Raises
    ------
    TypeError
        If a number is not a number, a method name not a ``str``,
        ``compute_quality`` not a ``bool``, or ``prv_kwargs`` not a dict; if
        ``prv_kwargs`` holds a name that is not a setting of
        ``summarise_episode``.
    ValueError
        If ``epoch_length_s`` is 0 or less or does not divide a day
        (``windowing.dense.epochs_per_day``); if ``max_gap_s`` is not
        positive, or (once the rate is known) is below one sampling interval
        once stretched by ``timebase.GAP_TOLERANCE_MARGIN``
        (``timebase.find_breaks``); any value ``beats.check_settings``,
        ``quality.check_method`` or ``prv.check_settings`` refuses; if
        ``prv_kwargs`` holds an ``hr_range_bpm`` other than the argument's.
    """
    # Epochs are binned by ``pd.Grouper`` from the first day's midnight, beats
    # by ``DatetimeIndex.floor`` from 1970: the two grids agree only for a
    # length that divides a day, as the skin conductance's do.
    checks.check_number("epoch_length_s", epoch_length_s)
    epochs_per_day(epoch_length_s)
    checks.check_flag("compute_quality", compute_quality)
    beats.check_settings(
        fs=fs,
        clean_method=clean_method,
        peak_method=peak_method,
        hr_range_bpm=hr_range_bpm,
        peak_refinement=peak_refinement,
        peak_correction=peak_correction,
    )
    # The name is checked whether or not the step runs; the rate only when it does.
    quality.check_method(quality_method, fs=fs if compute_quality else None)
    if fs is not None:
        # The one definition of a hole's tolerance: an empty axis runs its checks.
        timebase.find_breaks(np.zeros(0, dtype="datetime64[ns]"), fs=fs, max_gap_s=max_gap_s)
    elif max_gap_s is not None:
        # The rule without the rate, as ``eda.check_settings`` applies it: positive, and infinite allowed (no hole).
        checks.check_number("max_gap_s", max_gap_s, infinite=True)
        timebase.check_max_gap_s(max_gap_s)
    if prv_kwargs is not None and not isinstance(prv_kwargs, Mapping):
        raise TypeError(
            f"prv_kwargs must be a dict of summarise_episode's settings, got {prv_kwargs!r}"
        )
    prv.check_settings(**_prv_settings(hr_range_bpm, prv_kwargs))


def _check_sleep_windows(sleep_windows) -> None:
    """Refuse ``sleep_windows`` that is not a table holding :data:`SLEEP_WINDOW_COLUMNS`."""
    if sleep_windows is None:
        return
    if not isinstance(sleep_windows, pd.DataFrame):
        raise TypeError(
            f"sleep_windows must be a pandas DataFrame, such as detect_sleep's 'nightly' table; "
            f"got {type(sleep_windows).__name__}"
        )
    missing = [name for name in SLEEP_WINDOW_COLUMNS if name not in sleep_windows.columns]
    if missing:
        raise ValueError(
            f"sleep_windows has no column {missing}: it needs {list(SLEEP_WINDOW_COLUMNS)}, as "
            "detect_sleep's 'nightly' table names them"
        )


# The entry point ``sensors_extraction._join_modality`` calls.
def epoch_session(
    chunk,
    *,
    epoch_length_s: int,
    label: str = "",
    fs: float | None = None,
    hr_range_bpm: tuple[float, float] = beats.DEFAULT_HR_RANGE_BPM,
    compute_quality: bool = True,
    clean_method: str = beats.DEFAULT_CLEAN_METHOD,
    peak_method: str = beats.DEFAULT_PEAK_METHOD,
    quality_method: str = quality.DEFAULT_QUALITY_METHOD,
    peak_refinement: str = beats.DEFAULT_PEAK_REFINEMENT,
    peak_correction: str = beats.DEFAULT_PEAK_CORRECTION,
    max_gap_s: float | None = None,
    sleep_windows=None,
    prv_kwargs: dict | None = None,
) -> dict:
    """Run the whole pulse chain on one recording session.

    A *session* is one deployment of a device on a participant: the band is
    put on, records, and is taken off. From the session's pulse-wave samples
    (the blood volume pulse, BVP, read at the wrist with light), this
    function computes the pulse rate and the quality of the pulse signal in
    every *epoch*, the fixed slice of time, such as a minute, that one row
    summarises. Given each night's sleep period, it also computes the
    night's pulse-rate variability: how much the time between beats changes
    from beat to beat.

    Use it to process a session's pulse signal in one call. It is what the
    commands for the Empatica E4 and EmbracePlus run on every session to
    fill ``hr_avg`` and ``bvp_quality_mean`` in the ``epochs`` table and the
    ``prv_`` columns in ``intervals``. To run one step on its own, use
    ``detect_beats`` or ``summarise_episode``.

    The steps, in order:

    1. **Holes.** The sampling rate is read from ``time`` unless ``fs``
       gives it, and every interval between samples longer than
       ``max_gap_s`` (a value given stretched by 0.5 %) is recorded as a
       hole in the recording.
    2. **Beats.** ``detect_beats`` finds the pulse peaks over the whole
       session (Elgendi et al. 2013), corrects them for artefacts (Lipponen
       and Tarvainen 2019) and computes the pulse rate at each beat.
    3. **Quality.** NeuroKit2's ``ppg_quality`` rates every pulse wave by
       template matching (loosely after Orphanidou et al. 2015): the wave
       is correlated with the average wave of the session, and the
       correlation, 1 for a wave of exactly the average shape, is given to
       every sample from the wave's peak to the next peak.
       ``compute_quality=False`` skips this step.
    4. **Epochs.** ``hr_avg`` is the mean of the pulse rates of the beats
       that fall in the epoch, and ``bvp_quality_mean`` the mean quality of
       the epoch's samples. This step is RISE UP's own.
    5. **Nights.** For each row of ``sleep_windows``, ``summarise_episode``
       measures the pulse-rate variability of the night's sleep period,
       with the quality of step 3 as its check on quality and the holes of
       step 1 as its ``breaks_s``. Without ``sleep_windows`` this step does
       not run.

    Steps 2 and 3 use NeuroKit2's default methods and settings, with the
    one departure ``detect_beats`` describes (the artefact correction is
    applied, where NeuroKit2 leaves it off unless asked). The function needs
    NeuroKit2, which comes with the ``e4`` extra:
    ``pip install "riseup[e4]"``.

    Every setting is checked before ``chunk`` is read, and again once the
    sampling rate has been read from ``time`` for the checks that need it,
    so a value the steps cannot serve is refused by name before any work
    (see Raises).

    Parameters
    ----------
    chunk : pandas.DataFrame
        The pulse-wave samples of one session, one row per sample, in time
        order. Two columns are read: ``time``, the time of each sample as
        local time without a time zone (``datetime64``), and ``bvp``, the
        pulse wave, the right way up (see ``detect_beats``). Any other
        column is ignored.
    epoch_length_s : int
        The length of an epoch, in seconds. It must divide a day (86,400
        seconds) evenly, such as 30, 60 or 300. Epochs are aligned to the
        clock: with 60, each starts on the minute. The accelerometer's
        epochs lie on the same grid, so the two results join on
        ``timestamp``. The epochs are counted from each midnight and the
        beats from a fixed instant (midnight of 1 January 1970), and only a
        length that divides a day puts the two on one grid, so any other
        length, and one of 0 or less, is refused.
    label : str, default ""
        A name for the recording, such as the participant and the session.
        It only appears in the error raised when the sampling rate cannot
        be read from ``time``.
    fs : float, optional
        The sampling rate, in samples per second (Hz). By default it is
        read from ``time``, as one over the median interval between
        samples, which needs at least two rows. Given or read, it must be
        above twice the upper edge of the cleaning filter: above 16 with
        the default filter (see ``detect_beats``).
    hr_range_bpm : tuple of (float, float), default (30.0, 200.0)
        The lowest and the highest plausible pulse rate, in beats per
        minute. One range serves both results: a rate outside it is left
        out of ``hr_avg`` (see ``detect_beats``), and a beat interval that
        still implies such a rate after step 5 has corrected the beats is
        a gap in the pulse-rate variability (see ``summarise_episode``).
        The lowest must be above 0 and below the highest, and both finite.
    compute_quality : bool, default True
        Whether to run step 3. With ``False``, ``bvp_quality_mean`` is
        empty in every epoch, and so is the pulse-rate variability of
        every night, because ``summarise_episode`` rejects a window whose
        quality is unknown (unless ``prv_kwargs`` switches its check off
        with ``{"min_window_quality": None}``). The step is the slowest:
        about one second for each hour of signal at 64 Hz on an Apple M4
        Pro, measured on a demo recording, against under a fifth of a
        second for the beats.
    clean_method : str, default "elgendi"
        The filter that cleans the signal before the peaks are found,
        passed to ``detect_beats``.
    peak_method : str, default "elgendi"
        The peak detector, passed to ``detect_beats``.
    quality_method : str, default "templatematch"
        The method of step 3, a method name of NeuroKit2's ``ppg_quality``,
        case aside. RISE UP's commands use the default. Two are accepted:
        ``"templatematch"`` (also named ``"orphanidou2015"``), and
        ``"ho2025"`` (also ``"ho"``, ``"ibi"`` or ``"ici"``), the method of
        Ho et al. (2025), which rates each beat interval 1 when a second
        detector finds the same beats and 0 when it does not. NeuroKit2
        takes the sampling rate as a whole number for ``"ho2025"``: a whole
        rate, such as the 64.0 read from ``time``, is passed as one, and a
        rate with a fraction is refused. Every other method NeuroKit2
        offers is refused, because the check on quality of step 5 keeps a
        window whose mean quality is at least 0.9, and needs a quality from
        0 to 1 with higher better: ``"dissimilarity"`` is 0 at best,
        ``"skewness"``, ``"kurtosis"`` and ``"entropy"`` have no upper
        bound, and ``"perfusion"`` and ``"relative_power"`` need the signal
        before cleaning and give no score. The name is checked also with
        ``compute_quality=False``.
    peak_refinement : str, default "parabolic"
        Whether the peaks are placed between samples (``"parabolic"``) or
        left on whole samples (``"none"``), passed to ``detect_beats``. It
        changes the pulse-rate variability of step 5 and nothing in
        ``epochs``.
    peak_correction : str, default "kubios"
        Whether the peaks behind the pulse rate are corrected for
        artefacts (``"kubios"``) or not (``"none"``), passed to
        ``detect_beats``. It changes ``hr_avg`` and not the pulse-rate
        variability, which corrects its own peaks.
    max_gap_s : float, optional
        The longest interval between two samples of ``time`` still taken
        as continuous, in seconds. A longer one is a hole. By default, one
        and a half sampling intervals, so that any missing sample is a
        hole. A larger value bridges short holes. A value given is
        stretched by 0.5 % before an interval counts as a hole, since a
        device's clock can run a little slow and put its samples a hair
        more than one interval apart. It must be positive and, stretched,
        at least one sampling interval: a shorter one would make every
        interval between two samples a hole. The ``qc`` entry holds the
        value given, or the default worked out from the rate.
    sleep_windows : pandas.DataFrame, optional
        The nights to measure, one row each, with the columns
        ``night_date`` (the date the night belongs to), ``tso_start`` and
        ``tso_end`` (the start and the end of the night's sleep period, as
        local time without a time zone). It is the ``"nightly"`` table
        that ``detect_sleep`` returns. The columns are found by name, and
        a table without one of the three is refused. A row whose
        ``tso_start`` or ``tso_end`` is missing is a night not measured.
        By default no pulse-rate variability is computed and the result
        has no ``nights`` entry.
    prv_kwargs : dict, optional
        Settings for step 5, passed to ``summarise_episode``: any of
        ``window_length_s``, ``min_beats``, ``min_beat_coverage``,
        ``max_artefact_fraction``, ``min_window_quality`` and
        ``correction_rate_hz``. By default, that function's defaults. The
        range of plausible rates comes from ``hr_range_bpm`` above; if the
        dict also holds an ``hr_range_bpm``, it must be the same. Each
        value is checked before the work, as ``summarise_episode`` checks
        it.

    Returns
    -------
    dict
        Three entries, ``epochs``, ``nights`` and ``qc``; without
        ``sleep_windows`` there is no ``nights``.

        ``epochs`` is a pandas DataFrame with one row for every epoch that
        holds at least one sample, and three columns:

        - ``timestamp`` (``datetime64``, in the unit of ``time``:
          ``datetime64[ns]`` for times in nanoseconds): the start of the
          epoch.
        - ``hr_avg`` (float): the mean pulse rate, in beats per minute, of
          the beats that end an interval in the epoch. It is ``NaN`` when
          no plausible rate falls in the epoch.
        - ``bvp_quality_mean`` (float): the mean quality of the epoch's
          samples. It is ``NaN`` when the quality was not computed, and in
          an epoch where no peak was detected.

        ``nights`` is a pandas DataFrame with one row for each row of
        ``sleep_windows``, in the same order. Its columns are
        ``night_date`` and the seven entries of ``summarise_episode``:

        - ``night_date``: as given in ``sleep_windows``.
        - ``prv_rmssd_mean``, ``prv_rmssd_sd``, ``prv_sdnn_mean`` and
          ``prv_sdnn_sd`` (float): the mean and the standard deviation,
          across the night's windows, of the two measures of variability,
          in milliseconds. They are missing when the night was not
          measured.
        - ``prv_n_windows_valid``, ``prv_n_windows_total`` and
          ``prv_window_length_s`` (``Int64``): the windows kept, the
          windows the sleep period was cut into, and their length in
          seconds.

        The four values are floats (``NaN`` where missing) and the three
        counts ``Int64``, whatever the nights hold. A night whose start or
        end is missing was not measured at all and has all seven missing,
        the counts included (``<NA>``); so has every night of a session in
        which no peak was found. A night that was cut into windows of
        which none passed the checks has its values missing and 0 windows
        kept: the two say different things, a night with no sleep period
        and a sleep period with no usable pulse.

        ``qc`` is a dict, the record of what was done:

        - ``fs`` and ``n_samples``: the sampling rate used and the number
          of samples.
        - ``n_peaks``, ``n_peaks_flagged``, ``n_beats_used`` and
          ``n_implausible_intervals``: the peaks detected, those the
          first pass of the artefact correction flagged, the pulse rates
          kept and the rates left out for lying outside the range.
        - ``n_breaks``, ``break_seconds`` and
          ``n_intervals_across_breaks``: the holes, their total length
          and the beat intervals left out for spanning one.
        - ``quality_requested``, ``quality_computed`` and
          ``quality_skipped``: whether the quality was asked for, whether
          it was computed, and the reason when it was asked for and not
          computed (``"too_few_peaks"`` for fewer than three peaks;
          ``"no_template"`` when NeuroKit2 gave no quality, because it
          could not form the average wave or, with ``"ho2025"``, because
          the session is too short for its detector).
        - ``parameters``: the settings of steps 1 to 3 as they ran (the
          range of plausible rates, the methods, the settings of the
          artefact correction, ``max_gap_s``). The epoch length is not
          among them.
        - ``prv``, only with ``sleep_windows``: the number of nights
          (``n_nights``), of nights with at least one window kept
          (``n_nights_measured``) and of windows (``n_windows_valid``,
          ``n_windows_total``), whether step 3 gave a quality
          (``quality_available``), and the settings of step 5
          (``parameters``).

    Raises
    ------
    ValueError
        Before ``chunk`` is read, for a setting the steps cannot serve: if
        ``epoch_length_s`` is 0 or less or does not divide a day; if a
        bound of ``hr_range_bpm`` is not finite, or the range is not
        ``0 < lowest < highest``; if ``fs`` is not positive, or is not
        above twice the upper edge of the cleaning filter (16 Hz for the
        default); if ``max_gap_s`` is not positive; if a method name is not
        one NeuroKit2 takes, ``quality_method`` is not one of the two
        accepted, or ``peak_refinement`` or ``peak_correction`` is not one
        of its two values; if a value of ``prv_kwargs`` is one
        ``summarise_episode`` refuses, or its ``hr_range_bpm`` differs from
        the argument's; if ``sleep_windows`` lacks ``night_date``,
        ``tso_start`` or ``tso_end``. Once the sampling rate is known: if
        it fails the checks on ``fs`` above, or is not a whole number with
        ``quality_method="ho2025"`` or a Charlton peak detector; if
        ``max_gap_s``, stretched by 0.5 %, is shorter than one sampling
        interval. From the
        data: if ``fs`` is not given and ``chunk`` has fewer than two
        rows, or the median interval between its times is not positive;
        if every value of ``bvp`` is missing (``NaN``), or a value is
        infinite; if the session holds samples, but fewer than the peak
        detector needs (0.667 seconds, 43 samples at 64 Hz, with the
        default methods).
    TypeError
        If a number is given as something else, such as text, a method
        name is not a ``str``, ``compute_quality`` is not a ``bool``,
        ``prv_kwargs`` is not a dict or ``sleep_windows`` not a pandas
        DataFrame; if ``prv_kwargs`` holds a name that is not a setting of
        ``summarise_episode``.
    KeyError
        If ``chunk`` has no ``time`` or no ``bvp`` column.
    ImportError
        If NeuroKit2 is not installed.

    See Also
    --------
    - ``riseup.preprocessing.sensors.bvp.detect_beats``: step 2 on its
      own, with the methods and their settings.
    - ``riseup.preprocessing.sensors.bvp.summarise_episode``: step 5 on
      its own, with the checks a window must pass.
    - ``riseup.preprocessing.sensors.accelerometer.detect_sleep``: find
      each night's sleep period, the ``sleep_windows`` of this function.
    - ``riseup.run.e4.build``: build the canonical tables of a folder of
      Empatica E4 recordings, which runs this function on every session.

    Notes
    -----
    The quality is relative to the session. Each wave is compared with the
    average wave of its own recording, so ``bvp_quality_mean`` ranks the
    epochs of one recording: use it to decide which values of ``hr_avg`` to
    trust. It does not compare one recording, device or study with another.

    The function does not know whether the band was worn. ``hr_avg`` is
    given wherever plausible beats were found, and an epoch in which no
    pulse wave was found has neither a rate nor a quality.

    A hole in the recording does not split the detection: the beats are
    found over the whole session, because the detector sets part of its
    threshold from the whole signal it is given. Everything after the
    detection is split at the holes of step 1, the same holes for the
    rate and for the variability. The interval between the last beat
    before a hole and the first beat after it gives ``hr_avg`` no rate,
    and is no beat interval in the variability either, whatever its
    length. Each artefact correction, the rate's and the variability's,
    runs on each stretch between holes on its own, so the beats on either
    side of a hole are never judged as neighbours. A night's window that
    holds a hole keeps the beats of both sides and passes or fails the
    checks of ``summarise_episode`` as any window does. The hole's time
    counts towards none of the window's coverage, so a hole of a few
    seconds costs a window little, and one longer than a fifth of it (a
    minute, with the default checks) fails it. A beat found on the last
    sample before a hole or the first after it keeps its whole-sample time
    for the variability, since placing it between samples would read a
    sample across the hole. On a session with no hole, none of this
    changes a value.

    References
    ----------
    The methods:

    - Elgendi M, Norton I, Brearley M, Abbott D, Schuurmans D (2013)
      Systolic peak detection in acceleration photoplethysmograms measured
      from emergency responders in tropical conditions. *PLoS One*
      8(10):e76585. doi:10.1371/journal.pone.0076585.
    - Lipponen JA, Tarvainen MP (2019) A robust algorithm for heart rate
      variability time series artefact correction using novel beat
      classification. *J Med Eng Technol* 43:173–181.
      doi:10.1080/03091902.2019.1640306.
    - Orphanidou C, Bonnici T, Charlton P, Clifton D, Vallance D,
      Tarassenko L (2015) Signal-quality indices for the electrocardiogram
      and photoplethysmogram: derivation and applications to wireless
      monitoring. *IEEE J Biomed Health Inform* 19:832–838.
      doi:10.1109/JBHI.2014.2338351.

    The library that implements them:

    - Makowski D et al. (2021) NeuroKit2: a Python toolbox for
      neurophysiological signal processing. *Behav Res Methods*
      53:1689–1696. doi:10.3758/s13428-020-01516-y.

    Examples
    --------
    The examples read the pulse-wave file of a demo dataset: four invented
    people, each wearing an Empatica E4 for two nights. Make it first, in a
    terminal:

    ```bash
    python -m riseup.run.demo --data-root riseup-demo-sessions --kind sessions --participants 4
    ```

    An E4 file's first row is the time the recording started, its second
    row the sampling rate, and the samples follow, one per row. Read
    fifteen minutes of the first night, starting five hours into the
    recording, at 1 am:

    >>> import numpy as np
    >>> path = "riseup-demo-sessions/sourcedata/sub-demo-001/ses-01/wearable/bvp.csv"
    >>> start, fs = np.loadtxt(path, max_rows=2)
    >>> skip = int(5 * 3600 * fs)
    >>> bvp = np.loadtxt(path, skiprows=2 + skip, max_rows=int(15 * 60 * fs))

    The function takes a table with the time of every sample, in local
    time. The file gives the start as Unix time (seconds, in UTC), and the
    demo's participants file gives London as the time zone:

    >>> import pandas as pd
    >>> began = pd.Timestamp(start, unit="s", tz="UTC").tz_convert("Europe/London").tz_localize(None)
    >>> time = began + pd.to_timedelta((skip + np.arange(bvp.size)) / fs, unit="s")
    >>> chunk = pd.DataFrame({"time": time, "bvp": bvp})
    >>> chunk.head(2)
                            time   bvp
    0 2025-02-04 01:00:00.000000 -6.37
    1 2025-02-04 01:00:00.015625 -7.84

    A night's sleep period comes from ``detect_sleep`` in a real run. Here
    one is written by hand, to cover the fifteen minutes read:

    >>> nights = pd.DataFrame({
    ...     "night_date": [pd.Timestamp("2025-02-03")],
    ...     "tso_start": [pd.Timestamp("2025-02-04 01:00")],
    ...     "tso_end": [pd.Timestamp("2025-02-04 01:15")],
    ... })

    Run the chain with epochs of one minute:

    >>> from riseup.preprocessing.sensors.bvp import epoch_session
    >>> result = epoch_session(chunk, epoch_length_s=60, sleep_windows=nights)
    >>> sorted(result)
    ['epochs', 'nights', 'qc']
    >>> result["epochs"].round({"hr_avg": 1, "bvp_quality_mean": 3}).head(3)
                timestamp  hr_avg  bvp_quality_mean
    0 2025-02-04 01:00:00    59.3             0.996
    1 2025-02-04 01:01:00    59.3             0.996
    2 2025-02-04 01:02:00    58.6             0.997
    >>> result["nights"].round(1).T
                                           0
    night_date           2025-02-03 00:00:00
    prv_rmssd_mean                      31.9
    prv_rmssd_sd                         1.3
    prv_sdnn_mean                       29.2
    prv_sdnn_sd                          4.8
    prv_n_windows_valid                    3
    prv_n_windows_total                    3
    prv_window_length_s                  300

    The record of the run:

    >>> qc = result["qc"]
    >>> qc["n_peaks"], qc["n_beats_used"], qc["n_breaks"], qc["quality_computed"]
    (864, 863, 0, True)
    >>> qc["prv"]["n_nights_measured"], qc["prv"]["n_windows_valid"]
    (1, 3)

    Without the sleep periods there is no ``nights`` entry, and without the
    quality step ``bvp_quality_mean`` is empty:

    >>> quick = epoch_session(chunk, epoch_length_s=60, compute_quality=False)
    >>> sorted(quick)
    ['epochs', 'qc']
    >>> bool(quick["epochs"]["bvp_quality_mean"].isna().all())
    True
    """
    settings = {
        "hr_range_bpm": hr_range_bpm,
        "compute_quality": compute_quality,
        "clean_method": clean_method,
        "peak_method": peak_method,
        "quality_method": quality_method,
        "peak_refinement": peak_refinement,
        "peak_correction": peak_correction,
        "max_gap_s": max_gap_s,
        "prv_kwargs": prv_kwargs,
    }
    check_settings(epoch_length_s=epoch_length_s, fs=fs, **settings)
    _check_sleep_windows(sleep_windows)
    time = chunk[rawsignal.TIME_COLUMN].to_numpy()
    values = chunk[rawsignal.BVP_COLUMN].to_numpy(dtype=float)
    prv_settings = _prv_settings(hr_range_bpm, prv_kwargs)

    if fs is None:
        # The median sample interval: exact for E4's reconstructed axis.
        fs = timebase.infer_sampling_rate(time, label=f"{label} BVP")
        # The checks that need the rate, before anything uses it.
        check_settings(epoch_length_s=epoch_length_s, fs=fs, **settings)

    # Detection is not split at a recording hole; the rate is. The beats are
    # detected over the whole session, which is the opposite of
    # ``sensors/eda/`` and is deliberate. Detecting per contiguous block
    # would not confine its effect to the holes: ``neurokit2``'s
    # ``_ppg_findpeaks_elgendi`` sets its detection threshold from
    # ``np.mean(sqrd)`` over the whole array it is handed, so *any* chunking,
    # at a hole or anywhere else, can move the peaks found in every part of
    # the signal, and ``hr_avg`` with them. The hole itself is another
    # matter: peak positions are sample indices, which do not see it, so the
    # interval spanning a hole looks like an ordinary beat (1.0 s across 30
    # minutes) and implies a plausible rate. ``beats.detect_beats`` therefore
    # drops every interval whose span contains a break, counts it
    # (``n_intervals_across_breaks``), and runs the rate's Kubios correction
    # on each continuous stretch separately. PRV is split at the same breaks,
    # passed down as times (``prv.summarise_episode``'s ``breaks_s``): reading
    # beat times from the recorded axis makes the interval across a hole as
    # long as the hole, but that alone does not protect it, since PRV's own
    # Kubios pass reads a hole of a few seconds as a missed beat and fills it
    # with plausible intervals before the plausibility bounds are tested.
    breaks = timebase.find_breaks(time, fs=fs, max_gap_s=max_gap_s)

    detected = beats.detect_beats(
        values,
        fs=fs,
        clean_method=clean_method,
        peak_method=peak_method,
        hr_range_bpm=hr_range_bpm,
        peak_refinement=peak_refinement,
        peak_correction=peak_correction,
        breaks=breaks["index"],
    )
    index = None
    if compute_quality:
        index = quality.pulse_quality(
            detected["cleaned"], detected["peak_index"], fs=fs, method=quality_method
        )

    epochs = epoching.epoch_bvp(time, detected, index, epoch_length_s=epoch_length_s)

    result = {"epochs": epochs}
    # ``nights`` is present only when ``sleep_windows`` was given: an absent
    # key means "not asked for", which is what lets a caller tell it apart
    # from "asked for and found nothing". PRV reuses the beats detected for
    # ``hr_avg`` rather than re-detecting them, so the two can never disagree
    # about which pulse waves were found -- and it reads
    # ``peak_index_refined`` (the detected peaks, sub-sample, which it
    # corrects itself at 1000 Hz) where the rate reads
    # ``peak_index_corrected`` (the detected peaks, Kubios-corrected on whole
    # samples), which is the point of ``beats.py`` returning both.
    if sleep_windows is not None:
        result["nights"] = _summarise_nights(
            time,
            detected["peak_index_refined"],
            sleep_windows,
            quality_value=index,
            breaks=breaks["index"],
            peak_index=detected["peak_index"],
            **prv_settings,
        )

    result["qc"] = {
            "fs": float(fs),
            "n_samples": int(values.size),
            "n_peaks": detected["n_peaks"],
            "n_beats_used": int(detected["beat_index"].size),
            "n_implausible_intervals": detected["n_implausible"],
            # Beats the rate's Kubios correction flagged on its first pass.
            "n_peaks_flagged": detected["n_flagged"],
            # The recording holes inside this session: how many, how much wall
            # clock they span, and how many beat intervals spanned one and so
            # gave no rate.
            "n_breaks": int(breaks["index"].size),
            "break_seconds": float(breaks["gap_s"].sum()),
            "n_intervals_across_breaks": detected["n_across_breaks"],
            # Distinguishes "we chose not to" from "we tried and there were too
            # few pulse waves to build a template" -- both leave the column
            # null, and only one of them is a property of the data.
            "quality_requested": bool(compute_quality),
            "quality_computed": index is not None,
            # Why the column is null when it was asked for: "too_few_peaks"
            # (under three pulse waves, no template to average) or
            # "no_template" (enough waves, but NeuroKit could not segment
            # them). None otherwise.
            "quality_skipped": _quality_skipped(compute_quality, detected["peak_index"], index),
            "parameters": {
                "hr_range_bpm": list(hr_range_bpm),
                "clean_method": clean_method,
                "peak_method": peak_method,
                "quality_method": quality_method if compute_quality else None,
                "peak_refinement": peak_refinement,
                "peak_correction": peak_correction,
                "kubios": dict(beats.KUBIOS_SETTINGS) if peak_correction == "kubios" else None,
                "max_gap_s": float(breaks["max_gap_s"]),
            },
    }
    if sleep_windows is not None:
        nights = result["nights"]
        result["qc"]["prv"] = {
            "n_nights": int(len(nights)),
            "n_nights_measured": int((nights["prv_n_windows_valid"] > 0).sum())
            if len(nights)
            else 0,
            "n_windows_valid": int(nights["prv_n_windows_valid"].sum()) if len(nights) else 0,
            "n_windows_total": int(nights["prv_n_windows_total"].sum()) if len(nights) else 0,
            # The quality gate belongs in the quality record for the same reason the
            # SCR threshold does: it changes the MEANING of the column, has no
            # per-row slot, and two stores built with different values are not
            # comparable. Only this file says which was used.
            "quality_available": index is not None,
            # Every value-deciding setting as it ran, the bound included: the
            # one hr_avg used (a single bound governs both).
            "parameters": {
                **{
                    name: list(value) if isinstance(value, tuple) else value
                    for name, value in prv_settings.items()
                },
                # Which flags rule 5 counts: the corrector's first pass on the
                # detected train (``beats.kubios_correct``).
                "artefact_count": "kubios_first_pass",
                "kubios": dict(beats.KUBIOS_SETTINGS),
            },
        }
    return result


def _prv_settings(hr_range_bpm, prv_kwargs) -> dict:
    """PRV's resolved settings, with the rate's bound: one bound governs both."""
    overrides = dict(prv_kwargs or {})
    bound = tuple(float(v) for v in hr_range_bpm)
    given = overrides.get("hr_range_bpm")
    if given is not None and tuple(float(v) for v in given) != bound:
        raise ValueError(
            f"prv_kwargs carries hr_range_bpm={tuple(given)!r} against the rate's "
            f"{bound!r}: one bound governs hr_avg and PRV, so pass it once, as "
            "epoch_session's hr_range_bpm"
        )
    overrides["hr_range_bpm"] = bound
    return prv.episode_settings(overrides)


def _quality_skipped(requested: bool, peak_index: np.ndarray, index) -> str | None:
    """Name the reason a requested quality index is absent, or ``None``."""
    if not requested or index is not None:
        return None
    if np.asarray(peak_index).size < 3:
        return "too_few_peaks"
    return "no_template"


def _summarise_nights(time, peak_index_refined, sleep_windows, *, quality_value=None,
                      breaks=None, peak_index=None, **prv_kwargs):
    """Per-night PRV for each supplied sleep window.

    The datetime/seconds boundary lives here so :mod:`prv` stays purely numeric
    and testable without a time axis.

    Peak *times* are interpolated from the sample-time axis at the refined
    fractional indices rather than computed as ``t0 + index / fs``. On E4 the
    axis is reconstructed and uniform so the two agree, but a recorded axis
    wanders -- a real Axivity's axis can drift by minutes mid-recording -- and
    reconstructing one here would
    reintroduce exactly the error the project forbids.

    ``breaks`` are the recording holes as ``timebase.find_breaks`` gives them
    (sample positions, the ones ``beats.detect_beats`` split the rate at); they
    reach :func:`prv.summarise_episode` as times, the time of the sample before
    each hole. ``peak_index`` (the whole-sample peaks ``peak_index_refined``
    was refined from) is needed only with ``breaks``: see :func:`_seconds_axis`.

    The beat, quality and hole times in seconds are the same for every night,
    so they are computed once, at the first night that needs them
    (:func:`_seconds_axis`), and every night reads the same arrays;
    :func:`prv.summarise_episode` never writes to them.
    """
    stamps = pd.to_datetime(np.asarray(time))
    seconds = None
    rows = []
    # The columns are there (``_check_sleep_windows``); read by name, not by
    # attribute, so a column name that is no identifier still reads.
    for start, end, night_date in sleep_windows[["tso_start", "tso_end", "night_date"]].itertuples(
        index=False, name=None
    ):
        summary = dict.fromkeys(prv.PRV_CHANNELS)
        if (
            start is not None
            and end is not None
            and not pd.isna(start)
            and not pd.isna(end)
            and len(stamps) > 1
            and peak_index_refined.size
        ):
            if seconds is None:
                seconds = _seconds_axis(
                    stamps,
                    peak_index_refined,
                    quality=quality_value is not None,
                    breaks=breaks,
                    peak_index=peak_index,
                )
            origin, peak_time_s, quality_time_s, breaks_s = seconds
            summary = prv.summarise_episode(
                peak_time_s,
                start_s=(pd.Timestamp(start).value - origin) / 1e9,
                end_s=(pd.Timestamp(end).value - origin) / 1e9,
                breaks_s=breaks_s,
                quality_time_s=quality_time_s,
                quality_value=quality_value,
                **prv_kwargs,
            )
        rows.append({"night_date": night_date, **summary})

    frame = pd.DataFrame(rows, columns=["night_date", *prv.PRV_CHANNELS])
    # Typed whatever the nights hold: a column of nothing but missing values
    # would otherwise be ``object``, holding ``None``.
    for column in _PRV_VALUE_COLUMNS:
        frame[column] = frame[column].astype("float64")
    for column in _PRV_COUNT_COLUMNS:
        frame[column] = frame[column].astype("Int64")
    return frame


def _seconds_axis(stamps, peak_index_refined, *, quality: bool, breaks=None, peak_index=None):
    """``(origin, peak_time_s, quality_time_s, breaks_s)``: the recording's time
    origin in nanoseconds, the beats' times in seconds from it, every sample's
    (``None`` without ``quality``) and the time of the sample before each hole
    (``None`` without ``breaks``), as :func:`_summarise_nights` hands them to
    :func:`prv.summarise_episode`.

    A peak on the last sample before a hole or the first after it is timed at
    its whole sample. Its refinement fitted a parabola through a sample on the
    far side of the hole, and could place it between the two, inside the hole,
    where interpolating the axis would put the beat seconds or hours from any
    sample and on the wrong side of the split. ``beats.refine_peaks`` keeps
    the whole sample at either end of the array for the same reason. Without a
    hole nothing moves.
    """
    origin = stamps[0].value
    axis_ns = np.asarray(stamps.astype("int64"), dtype=float)
    positions = peak_index_refined
    breaks_s = None
    if breaks is not None:
        holes = np.asarray(breaks, dtype=np.int64)
        breaks_s = (axis_ns[holes] - origin) / 1e9
        if holes.size and peak_index is not None:
            whole = np.asarray(peak_index, dtype=np.int64)
            at_edge = np.isin(whole, holes) | np.isin(whole, holes + 1)
            positions = np.where(at_edge, whole.astype(float), peak_index_refined)
    peak_ns = np.interp(positions, np.arange(len(stamps)), axis_ns)
    return (
        origin,
        (peak_ns - origin) / 1e9,
        (axis_ns - origin) / 1e9 if quality else None,
        breaks_s,
    )
