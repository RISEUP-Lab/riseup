"""Electrodermal activity (EDA) pipeline -- raw skin conductance -> epoch channels.

Three stages, a module each, in order, and the order is the design:

1. ``quality`` -- Kleckner et al. (2018)'s despiking low-pass filter, then their
   four rules on the filtered signal, producing a per-sample validity verdict. The
   filtered signal feeds the rules only; the stages below read the signal as
   recorded.
2. ``decompose`` -- NeuroKit2 tonic/phasic separation and SCR detection, run
   **only inside** the valid spans.
3. ``epoching`` -- the four canonical ``epochs`` channels.

Quality first, and it masks rather than annotates
-------------------------------------------------

The gate runs *before* the decomposition, not after, and its verdict removes
samples from the filter's input. Two independent reasons, and the weaker one is
the one usually given:

- The 0.05 Hz phasic high-pass has no way to know that the span it is filtering
  contains a minute of off-body noise. Filtering across that junction
  manufactures a step response, and the step is then detected as a genuine SCR.
- The four rules can reject many of a session's samples, so this is not a
  correction of a few.

What EDA does *not* do is set ``wear_flag`` -- see ``quality`` for why skin contact
and wear are different claims that will legitimately disagree.

NeuroKit2 arrives through the ``riseup[e4]`` extra and is imported **inside**
the functions that need it, so importing this package costs nothing to a caller
who does not have it.
"""

import numpy as np

from ... import rawsignal, timebase
from ...windowing.dense import epochs_per_day
from .. import checks
from . import decompose, epoching, quality
from .decompose import scr_events
from .quality import despike, kleckner_validity

__all__ = ["epoch_session", "despike", "kleckner_validity", "scr_events"]

#: Why rule 3 did not run, as the quality record states it.
RULE_3_SKIPPED_NO_COLUMN: str = "no temperature channel"
RULE_3_SKIPPED_ALL_MISSING: str = "temperature channel holds no value in this session"


def check_settings(
    *,
    epoch_length_s: int,
    label: str = "",
    fs: float | None = None,
    eda_range_us: tuple[float, float] = quality.DEFAULT_EDA_RANGE_US,
    max_slew_us_per_s: float = quality.DEFAULT_MAX_SLEW_US_PER_S,
    temperature_range_c: tuple[float, float] = quality.DEFAULT_TEMPERATURE_RANGE_C,
    dilation_s: float = quality.DEFAULT_DILATION_S,
    min_segment_s: float = decompose.DEFAULT_MIN_SEGMENT_S,
    max_gap_s: float | None = decompose.DEFAULT_MAX_GAP_S,
    scr_amplitude_min_us: float = decompose.DEFAULT_SCR_AMPLITUDE_MIN_US,
    min_eda_coverage: float = epoching.DEFAULT_MIN_EDA_COVERAGE,
    phasic_method: str = decompose.DEFAULT_PHASIC_METHOD,
    peak_method: str = decompose.DEFAULT_PEAK_METHOD,
    despike: bool = True,
) -> None:
    """Refuse a setting :func:`epoch_session` would refuse or mishandle, whatever the samples.

    Takes :func:`epoch_session`'s settings, every parameter but ``chunk``, with
    its names and defaults, so the same keywords can be passed to both; an
    unknown name is a ``TypeError`` here as it is there. :func:`epoch_session`
    calls it first, and a caller holding the settings before any file is read
    calls it then. Each step's own check is called (``quality.check_rule_settings``,
    ``decompose.check_scr_settings``, ``epoching.check_min_eda_coverage``,
    ``timebase.check_max_gap_s``), so a setting is refused here exactly as the
    step would refuse it. ``label`` is accepted and not checked.

    Without ``fs`` the checks that need the sampling rate wait for it:
    :func:`epoch_session` runs them as soon as it has read the rate from the
    times, before any filter. They are ``max_gap_s`` of at least one sampling
    interval once stretched by ``timebase.GAP_TOLERANCE_MARGIN``, a rate above
    0.7 Hz when ``despike`` is ``True`` (twice the despiking cut-off), above
    0.1 Hz (twice the cut-off of NeuroKit2's high-pass filter), and at least
    0.5 Hz with a median ``phasic_method`` (so that its four-second running
    median holds two samples); and a ``min_segment_s`` whose shortest stretch
    holds enough samples for NeuroKit2 at that rate
    (``decompose.check_scr_rate``: above 2.25 s at 4 Hz with the default
    method).

    Raises
    ------
    TypeError
        If a number is not one, a range not two numbers, a method not a
        ``str``, or ``despike`` not ``True`` or ``False``.
    ValueError
        As :func:`epoch_session` lists, for every setting.
    ImportError
        If ``phasic_method`` needs a package that is not installed.
    """
    epochs_per_day(epoch_length_s)
    checks.check_flag("despike", despike)
    timebase.check_max_gap_s(max_gap_s)
    quality.check_rule_settings(
        eda_range_us=eda_range_us,
        max_slew_us_per_s=max_slew_us_per_s,
        temperature_range_c=temperature_range_c,
        dilation_s=dilation_s,
    )
    decompose.check_scr_settings(
        scr_amplitude_min_us=scr_amplitude_min_us,
        min_segment_s=min_segment_s,
        phasic_method=phasic_method,
        peak_method=peak_method,
    )
    epoching.check_min_eda_coverage(min_eda_coverage)
    if fs is not None:
        _check_rate(
            fs, despike=despike, max_gap_s=max_gap_s, phasic_method=phasic_method, min_segment_s=min_segment_s
        )


def _check_rate(
    fs: float, *, despike: bool, max_gap_s: float | None, phasic_method: str, min_segment_s: float
) -> None:
    """The checks that need the sampling rate, run as soon as it is known."""
    checks.check_rate(fs)
    timebase.check_max_gap_s(max_gap_s, fs=fs)
    if despike:
        quality.check_despike_rate(fs)
    decompose.check_scr_rate(fs, phasic_method=phasic_method, min_segment_s=min_segment_s)


def epoch_session(
    chunk,
    *,
    epoch_length_s: int,
    label: str = "",
    fs: float | None = None,
    eda_range_us: tuple[float, float] = quality.DEFAULT_EDA_RANGE_US,
    max_slew_us_per_s: float = quality.DEFAULT_MAX_SLEW_US_PER_S,
    temperature_range_c: tuple[float, float] = quality.DEFAULT_TEMPERATURE_RANGE_C,
    dilation_s: float = quality.DEFAULT_DILATION_S,
    min_segment_s: float = decompose.DEFAULT_MIN_SEGMENT_S,
    max_gap_s: float | None = decompose.DEFAULT_MAX_GAP_S,
    scr_amplitude_min_us: float = decompose.DEFAULT_SCR_AMPLITUDE_MIN_US,
    min_eda_coverage: float = epoching.DEFAULT_MIN_EDA_COVERAGE,
    phasic_method: str = decompose.DEFAULT_PHASIC_METHOD,
    peak_method: str = decompose.DEFAULT_PEAK_METHOD,
    despike: bool = True,
) -> dict:
    """Run the whole skin conductance chain on one session's samples.

    A skin conductance recording is a few samples a second, some of them
    spoiled by lost contact or a knock, and an analysis needs a few
    trustworthy numbers for each stretch of time. This function makes them.
    It takes the samples of one *session*, one deployment of a device on a
    participant, and returns four values for each *epoch*, the fixed slice
    of time (a minute, say) that one row of RISE UP's ``epochs`` table
    summarises: the skin conductance level, the share of the samples that
    can be trusted, and the number and the summed amplitude of the *skin
    conductance responses*, the quick rises of the signal that a burst of
    sweat-gland activity makes.

    RISE UP's commands run it, by default, on every session of a device
    that records skin conductance (an Empatica E4 or EmbracePlus). Call it
    yourself to process one recording, or to see what a setting changes
    before you build a whole study. It needs NeuroKit2, which comes with
    the ``e4`` extra (``pip install "riseup[e4]"``).

    The steps, in order:

    1. **Holes.** A *hole* is a time in which the device recorded nothing:
       an interval between two consecutive samples longer than
       ``max_gap_s``. The holes are found from ``time``, and no filter
       below runs across one.
    2. **Despiking.** The function ``despike`` of this module smooths the
       signal with the low-pass filter of Kleckner et al. (2018), one
       stretch between holes at a time. The smoothed signal serves step 3
       only. The parameter of the same name, ``despike``, switches this
       step on or off.
    3. **Quality.** ``kleckner_validity`` judges each sample valid or
       invalid by the four rules of the same paper, with the skin
       temperature for rule 3 where the session has one.
    4. **Responses.** ``scr_events`` detects the skin conductance responses
       in the valid stretches of the signal as recorded, with NeuroKit2
       and RISE UP's threshold in microsiemens (µS).
    5. **Epochs.** The samples and the responses are summarised into the
       four columns, one row per epoch.

    Give it one session at a time, never a participant's sessions joined
    together: the samples are processed as one recording, with one sampling
    rate.

    Parameters
    ----------
    chunk : pandas.DataFrame
        One session's samples, one row per sample, in time order. In a
        study, the device's adapter builds this frame from the device's
        files. Its columns (any other column is ignored):

        - ``time`` (datetime64): when each sample was recorded. RISE UP's
          adapters give the participant's local clock time, without a time
          zone, and the epochs' ``timestamp`` is on the same clock.
        - ``eda`` (float): the skin conductance, in µS. A missing reading
          is ``NaN``, and is invalid; an infinite one is out of range by
          rule 1, and invalid too.
        - ``temperature`` (float, optional): the skin temperature in °C at
          the same instants, for rule 3. ``kleckner_validity`` shows how to
          bring a temperature recorded at another rate to them. Without
          the column, or when it holds no value at all in the session,
          rule 3 is not applied and ``qc`` says why.
    epoch_length_s : int
        The length of an epoch, in seconds. It must divide a day exactly
        (60, 300 and 3600 do; 7 does not): epochs are aligned to the clock,
        a 60-second epoch starting on the minute, so that every sensor's
        epochs share the same starts.
    label : str, default ""
        A name for the recording, used only in the message of the error
        raised when the sampling rate cannot be worked out.
    fs : float, optional
        The sampling rate of the samples, in Hz. By default it is worked
        out from ``time``, as one over the median interval between
        consecutive samples. Given or worked out, it must be above 0.7 Hz
        while the despiking filter runs (twice its cut-off), and above
        0.1 Hz without it (see ``scr_events``).
    eda_range_us : tuple of (float, float), default (0.05, 60.0)
        Rule 1: the lowest and the highest plausible skin conductance, in
        µS, two finite numbers, the lower below the upper. A sample outside
        them is invalid. A wider range keeps more samples.
    max_slew_us_per_s : float, default 10.0
        Rule 2: the fastest plausible change, in µS per second, a positive
        number. Where the signal changes faster from one sample to the
        next, both samples are invalid. A higher value keeps more samples.
    temperature_range_c : tuple of (float, float), default (30.0, 40.0)
        Rule 3: the range of skin temperature, in °C, at which the band is
        taken to be on the skin and warmed by it, two finite numbers, the
        lower below the upper. A sample whose temperature is outside it, or
        missing, is invalid. It is checked even for a session without a
        temperature column, so a setting is refused the same way on every
        session.
    dilation_s : float, default 5.0
        Rule 4: the seconds on each side of a sample invalid by rules 1 to
        3 in which every sample is invalid too, a finite number, 0 or more.
        ``0`` switches the rule off.
    min_segment_s : float, default 60.0
        The shortest stretch of valid samples, in seconds, in which
        responses are looked for, a finite number, 0 or more, and long
        enough for NeuroKit2 to filter at the session's rate: above 2.25 s
        at 4 Hz with the default ``phasic_method`` (``scr_events`` gives the
        rule). The epochs that only shorter stretches cover get an empty
        response count.
    max_gap_s : float, optional
        The longest interval between two consecutive samples, in seconds,
        that still counts as continuous recording; a longer one is a hole.
        By default, 1.5 times the sampling interval, so that every missed
        sample is a hole. A larger value bridges the shorter holes: the
        samples on either side are then filtered as if they were
        consecutive. A value given is stretched by 0.5 % before an interval
        counts as a hole, since a device's clock can run a little slow and
        put its samples a hair more than one interval apart: so 1 second
        holds a recording measured a hair below 1 Hz. Stretched, it must be
        at least one sampling interval (0.25 seconds at 4 Hz): consecutive
        samples lie that far apart, so a shorter tolerance would make every
        interval a hole, and it is refused.
    scr_amplitude_min_us : float, default 0.05
        The smallest amplitude, in µS, that counts as a skin conductance
        response, a finite number, 0 or more. A higher value gives lower
        counts; counts made with different thresholds cannot be compared.
    min_eda_coverage : float, default 0.5
        The share of an epoch's samples, from 0 to 1, that must be valid
        for the epoch to get a level: below it ``eda_scl_mean`` is empty,
        so that a minute is never described by a few seconds of signal.
        ``1`` gives a level only to epochs whose samples are all valid;
        ``0`` to every epoch with a valid sample.
    phasic_method : str, default "highpass"
        The method of NeuroKit2's ``eda_phasic`` that separates the
        responses from the level: by default a high-pass filter at
        0.05 Hz. ``scr_events`` lists the methods accepted. RISE UP's
        commands always use the default.
    peak_method : str, default "neurokit"
        The method of NeuroKit2's ``eda_peaks`` that finds the peaks;
        ``scr_events`` lists the methods accepted. RISE UP's commands
        always use the default.
    despike : bool, default True
        Whether step 2, the despiking filter, runs. ``True`` follows the
        published procedure: the rules judge the smoothed signal. ``False``
        applies the rules to the signal as recorded.

    Returns
    -------
    dict
        Two entries, ``epochs`` and ``qc``.

        ``epochs`` is a pandas.DataFrame with one row for each epoch that
        holds at least one sample, and five columns:

        - ``timestamp`` (datetime64): the start of the epoch, on the clock
          of ``time``.
        - ``eda_scl_mean`` (float): the skin conductance level in µS, the
          mean of the epoch's valid samples as recorded. ``NaN`` when the
          valid share is below ``min_eda_coverage``.
        - ``eda_valid_fraction`` (float): the share of the epoch's samples
          that are valid, from 0 to 1.
        - ``eda_scr_count`` (float): the number of responses that peak in
          the epoch. ``NaN`` when no sample of the epoch lay in a stretch
          that was analysed, which means "not measured"; 0 means
          "measured, and no response".
        - ``eda_scr_amplitude_sum`` (float): the sum of those responses'
          amplitudes, in µS. ``NaN`` and 0 as for the count.

        ``qc`` is a dict describing the session and the processing:

        - ``fs`` (float) and ``n_samples`` (int): the sampling rate used
          and the number of samples.
        - ``valid_fraction`` (float), ``rule_fractions`` (dict) and
          ``has_temperature`` (bool): the valid share, the share each rule
          rejected and whether rule 3 was applied, as ``kleckner_validity``
          returns them.
        - ``rule_3_skipped_reason`` (str or None): why rule 3 was not
          applied, ``"no temperature channel"`` or ``"temperature channel
          holds no value in this session"``; ``None`` when it was applied.
        - ``n_breaks`` (int) and ``break_seconds`` (float): the holes found
          and the time they span in total.
        - ``n_samples_unfiltered`` (int): the samples the rules judged as
          recorded: those in a stretch too short for the despiking filter,
          or every sample when the parameter ``despike`` is ``False``.
        - ``n_segments`` (int), ``analysable_fraction`` (float) and
          ``n_scr`` (int): the valid stretches analysed for responses, the
          share of the samples inside them, and the responses found.
        - ``parameters`` (dict): the settings of the rules, of the response
          detection and of the level, each under its parameter's name, with
          ``max_gap_s`` as the number of seconds given (by default, 1.5
          sampling intervals worked out from the rate), without its 0.5 %
          stretch; and two more
          entries, ``eda_cleaned`` (whether NeuroKit2's cleaning step was
          applied, which is above 6 Hz) and one named ``despike`` (a dict:
          ``applied``, whether step 2 ran, and the filter's design when it
          did).

    Raises
    ------
    ValueError
        Before any sample is read: if ``epoch_length_s`` does not divide a
        day exactly; if a range is not two finite numbers, the lower below
        the upper; if ``max_slew_us_per_s`` is not positive, or
        ``dilation_s``, ``min_segment_s`` or ``scr_amplitude_min_us`` is
        negative or not finite; if ``min_eda_coverage`` is not between 0 and
        1; if ``max_gap_s`` is given and is not positive; if a method is not
        one ``scr_events`` accepts; if ``fs`` is given and is not positive
        and finite. Once the sampling rate is known, given or worked out,
        and before any filter: if ``max_gap_s``, stretched by 0.5 %, is
        below one sampling interval; if the rate is not above 0.7 Hz while the despiking filter
        runs, or not above 0.1 Hz (0.5 Hz for a median ``phasic_method``,
        see ``scr_events``); if ``min_segment_s`` keeps a stretch too short
        to filter at that rate. Also if ``fs`` is not given and ``chunk`` holds
        fewer than two samples, or its times do not run forwards; and in
        the cases ``scr_events`` lists as raised while a stretch is
        analysed.
    TypeError
        Before any sample is read: if a number is not one, a range is not
        two numbers, a method is not a ``str``, the parameter ``despike`` is
        not ``True`` or ``False``, or a setting is named that this function
        does not have.
    KeyError
        If ``chunk`` has no ``time`` or no ``eda`` column.
    ImportError
        If NeuroKit2 is not installed; or, before any sample is read, if
        ``phasic_method`` needs a package that is not installed (see
        ``scr_events``).

    See Also
    --------
    - ``riseup.preprocessing.sensors.eda.despike``,
      ``riseup.preprocessing.sensors.eda.kleckner_validity`` and
      ``riseup.preprocessing.sensors.eda.scr_events``: the steps, each
      usable on its own, with the methods and their publications.
    - ``riseup.preprocessing.sensors.bvp.epoch_session``: the pulse chain
      on one session.
    - ``riseup.run.e4.build``: build a study's tables from Empatica E4
      files, which runs this chain on every session.

    Notes
    -----
    The level, ``eda_scl_mean``, is the mean of the valid samples as
    recorded. It is not the *tonic component* of a decomposition, which is
    the slowly changing part of the signal once the responses have been
    taken out of it: RISE UP separates the two only to find the responses.

    An empty response count and a count of 0 are different results: empty
    where no valid stretch long enough covered the epoch, 0 where one did
    and held no response.

    The settings are not written on the rows. They are in
    ``qc["parameters"]``: keep it with the epochs, since values made with
    different settings cannot be compared. A study built with RISE UP's
    commands keeps them in the session's quality record, a file under
    ``wearables/qc/`` that says what was done to it and why.

    A recording with no hole, such as an Empatica E4 file, which stores a
    start time and a sampling rate, gives the same result for every
    ``max_gap_s``.

    The settings are checked before any sample is read, so a mistyped
    setting fails at once rather than after the filters have run.

    References
    ----------
    The despiking filter and the four rules:

    Kleckner IR, Jones RM, Wilder-Smith O, Wormwood JB, Akcakaya M, Quigley
    KS, Lord C, Goodwin MS (2018). Simple, transparent, and flexible
    automated quality assessment procedures for ambulatory electrodermal
    activity data. *IEEE Transactions on Biomedical Engineering*
    65(7):1460-1467. doi:10.1109/TBME.2017.2758643

    The threshold of the responses:

    Boucsein W, Fowles DC, Grimnes S, Ben-Shakhar G, Roth WT, Dawson ME,
    Filion DL (2012). Publication recommendations for electrodermal
    measurements. *Psychophysiology* 49(8):1017-1034.
    doi:10.1111/j.1469-8986.2012.01384.x

    The library that detects the responses:

    Makowski D, Pham T, Lau ZJ, Brammer JC, Lespinasse F, Pham H, Schölzel
    C, Chen SHA (2021). NeuroKit2: a Python toolbox for neurophysiological
    signal processing. *Behavior Research Methods* 53(4):1689-1696.
    doi:10.3758/s13428-020-01516-y

    Examples
    --------
    The examples read twenty minutes of one recording of a demo dataset of
    four invented people: the skin conductance file of an Empatica E4,
    around the moment the participant takes the band off. Make the dataset
    first, in a terminal:

    ```bash
    python -m riseup.run.demo --data-root riseup-demo-sessions --kind sessions --participants 4
    ```

    An E4 file holds one number per row: the start time, the sampling rate
    in Hz, then the samples. The band comes off a little over 17 hours into
    this recording:

    >>> import numpy as np
    >>> folder = "riseup-demo-sessions/sourcedata/sub-demo-001/ses-01/wearable/"
    >>> start, fs = np.loadtxt(folder + "eda.csv", max_rows=2)
    >>> first, count = int(17 * 3600 * fs), int(20 * 60 * fs)
    >>> eda = np.loadtxt(folder + "eda.csv", skiprows=2 + first, max_rows=count)
    >>> float(fs), eda.shape
    (4.0, (4800,))

    This recording's skin temperature file, ``temp.csv``, starts at the same
    time and has the same rate, so the same rows of it are the temperature
    at the same instants:

    >>> temperature = np.loadtxt(folder + "temp.csv", skiprows=2 + first, max_rows=count)

    Build the frame. The start time is in seconds since 1970, in UTC, and
    each sample comes ``1 / fs`` seconds after the one before. A study's
    adapter converts the times to the participant's local clock; this
    example keeps UTC:

    >>> import pandas as pd
    >>> seconds = (first + np.arange(count)) / fs
    >>> time = pd.to_datetime(start, unit="s") + pd.to_timedelta(seconds, unit="s")
    >>> session = pd.DataFrame({"time": time, "eda": eda, "temperature": temperature})

    Run the chain with one-minute epochs:

    >>> from riseup.preprocessing.sensors.eda import epoch_session
    >>> result = epoch_session(session, epoch_length_s=60)
    >>> sorted(result)
    ['epochs', 'qc']
    >>> epochs = result["epochs"]
    >>> epochs.columns.tolist()
    ['timestamp', 'eda_scl_mean', 'eda_valid_fraction', 'eda_scr_count', 'eda_scr_amplitude_sum']
    >>> len(epochs)
    20

    The band comes off at the end of the eleventh minute, the row at
    13:10. Rule 4 takes that minute's last four seconds, and the minute
    keeps its level, since most of its samples are valid. The minutes
    after it have no valid sample and no level:

    >>> epochs[["timestamp", "eda_scl_mean", "eda_valid_fraction"]].iloc[8:13].round(3)
                 timestamp  eda_scl_mean  eda_valid_fraction
    8  2025-02-04 13:08:00         2.265               1.000
    9  2025-02-04 13:09:00         2.132               1.000
    10 2025-02-04 13:10:00         2.050               0.929
    11 2025-02-04 13:11:00           NaN               0.000
    12 2025-02-04 13:12:00           NaN               0.000

    The responses of the same minutes. The tenth minute was measured and
    holds no response, so its count is 0; the minutes with the band off
    were not measured, so theirs is empty:

    >>> epochs[["timestamp", "eda_scr_count", "eda_scr_amplitude_sum"]].iloc[8:13].round(3)
                 timestamp  eda_scr_count  eda_scr_amplitude_sum
    8  2025-02-04 13:08:00            4.0                  1.228
    9  2025-02-04 13:09:00            0.0                  0.000
    10 2025-02-04 13:10:00            1.0                  0.075
    11 2025-02-04 13:11:00            NaN                    NaN
    12 2025-02-04 13:12:00            NaN                    NaN

    What was measured on the session, and the settings used:

    >>> qc = result["qc"]
    >>> qc["fs"], qc["n_samples"], round(qc["valid_fraction"], 3), qc["n_scr"]
    (4.0, 4800, 0.546, 26)
    >>> qc["has_temperature"], qc["n_breaks"], qc["n_segments"]
    (True, 0, 1)
    >>> qc["parameters"]["scr_amplitude_min_us"], qc["parameters"]["despike"]["numtaps"]
    (0.05, 257)

    Without a temperature column, rule 3 is not applied, and ``qc`` says
    why:

    >>> no_temperature = epoch_session(session[["time", "eda"]], epoch_length_s=60)
    >>> no_temperature["qc"]["has_temperature"], no_temperature["qc"]["rule_3_skipped_reason"]
    (False, 'no temperature channel')

    An epoch length that does not divide a day is refused:

    >>> epoch_session(session, epoch_length_s=7)
    Traceback (most recent call last):
        ...
    ValueError: epoch_length_s must divide 86400 exactly, got 7

    So is a gap tolerance that, stretched by 0.5 %, is still shorter than
    the 0.25 seconds between two samples at 4 Hz, which would make every
    interval a hole:

    >>> epoch_session(session, epoch_length_s=60, max_gap_s=0.2)
    Traceback (most recent call last):
        ...
    ValueError: max_gap_s must be at least 0.248757 s at 4 Hz, got 0.2: with the 0.5 % added for a device's clock running slow, a shorter tolerance is less than one sampling interval, 1/fs = 0.25 s, and makes every interval between two samples a hole
    """
    # The per-session entry point ``sensors_extraction._join_modality`` calls
    # with one session's rows of the ``"eda"`` raw frame: ``time``,
    # ``session_id``, ``eda`` and, where the device records one,
    # ``temperature`` on the EDA axis. One session, never a whole subject: two
    # deployments weeks apart share no baseline, and a filter spanning the gap
    # between them would be filtering across a month.
    # Every setting refused here, before the filter and the decomposition,
    # rather than where the step using it would meet it.
    check_settings(
        epoch_length_s=epoch_length_s,
        label=label,
        fs=fs,
        eda_range_us=eda_range_us,
        max_slew_us_per_s=max_slew_us_per_s,
        temperature_range_c=temperature_range_c,
        dilation_s=dilation_s,
        min_segment_s=min_segment_s,
        max_gap_s=max_gap_s,
        scr_amplitude_min_us=scr_amplitude_min_us,
        min_eda_coverage=min_eda_coverage,
        phasic_method=phasic_method,
        peak_method=peak_method,
        despike=despike,
    )
    time = chunk[rawsignal.TIME_COLUMN].to_numpy()
    values = chunk[rawsignal.EDA_COLUMN].to_numpy(dtype=float)
    # A `temperature` column holding no value in this session is treated as no
    # column. A participant whose sessions disagree on the channel reaches here
    # that way, the concatenated EDA frame carrying the column as all-NaN for
    # the session without it.
    temperature, rule_3_skipped_reason = _session_temperature(chunk)

    if fs is None:
        fs = timebase.infer_sampling_rate(time, label=f"{label} EDA")
        _check_rate(
            fs, despike=despike, max_gap_s=max_gap_s, phasic_method=phasic_method, min_segment_s=min_segment_s
        )

    # Where the device stopped recording. Kleckner's rules say which samples
    # are usable; this says where there are no samples at all, and both end a
    # segment. The despiking filter is cut at them, so it never smooths across
    # a hole. The verdict below is deliberately NOT told about them: rule 2's
    # slew across a hole can only ever mark a junction sample invalid, which is
    # conservative, and the published rules stay applied verbatim.
    # A session whose axis is one uninterrupted block (every E4 session, by
    # construction of ``datasets/e4/adapt.build_time_axis``) has no break, so
    # no ``max_gap_s`` can change its output: a smaller one than one sampling
    # interval, which would make every interval a break, is refused.
    breaks = timebase.find_breaks(time, fs=fs, max_gap_s=max_gap_s)

    # The filtered signal feeds the four rules and nothing else: the SCR
    # detection and `eda_scl_mean` below read `values`, the signal as recorded.
    if despike:
        despiked = quality.despike(values, fs=fs, breaks=breaks["index"])
        rule_input = despiked["eda"]
        n_samples_unfiltered = despiked["n_samples_unfiltered"]
        despike_record = {"applied": True, **despiked["design"]}
    else:
        rule_input = values
        n_samples_unfiltered = int(values.size)
        despike_record = {"applied": False}

    verdict = quality.kleckner_validity(
        rule_input,
        temperature,
        fs=fs,
        eda_range_us=eda_range_us,
        max_slew_us_per_s=max_slew_us_per_s,
        temperature_range_c=temperature_range_c,
        dilation_s=dilation_s,
    )
    events = decompose.scr_events(
        values,
        verdict["valid"],
        fs=fs,
        scr_amplitude_min_us=scr_amplitude_min_us,
        min_segment_s=min_segment_s,
        phasic_method=phasic_method,
        peak_method=peak_method,
        breaks=breaks["index"],
    )
    epochs = epoching.epoch_eda(
        time,
        values,
        verdict["valid"],
        events,
        epoch_length_s=epoch_length_s,
        min_eda_coverage=min_eda_coverage,
    )

    return {
        "epochs": epochs,
        "qc": {
            "fs": float(fs),
            "n_samples": int(values.size),
            "valid_fraction": verdict["valid_fraction"],
            "rule_fractions": verdict["rule_fractions"],
            "has_temperature": verdict["has_temperature"],
            # Why rule 3 did not run, or None when it did.
            "rule_3_skipped_reason": rule_3_skipped_reason,
            "n_segments": events["n_segments"],
            # The recording holes inside this session: how many, and how much
            # wall clock they span. The accelerometer path has recorded the
            # same fact as `n_unmatched` in its resampling provenance since it
            # existed; this closes the asymmetry.
            "n_breaks": int(breaks["index"].size),
            "break_seconds": float(breaks["gap_s"].sum()),
            "analysable_fraction": events["analysable_fraction"],
            "n_scr": int(events["peak_index"].size),
            "n_samples_unfiltered": int(n_samples_unfiltered),
            # The provenance of every number above. Recording-grain, because
            # these are run-level constants and widening `epochs` by five
            # parameter columns to say so would be worse.
            "parameters": {
                "eda_range_us": list(eda_range_us),
                "max_slew_us_per_s": max_slew_us_per_s,
                "temperature_range_c": list(temperature_range_c),
                "dilation_s": dilation_s,
                "min_segment_s": min_segment_s,
                # Resolved, never the caller's `None`: a quality record saying
                # "default" names no number, and this one changes SCR counts.
                "max_gap_s": float(breaks["max_gap_s"]),
                "scr_amplitude_min_us": scr_amplitude_min_us,
                "min_eda_coverage": min_eda_coverage,
                "phasic_method": phasic_method,
                "peak_method": peak_method,
                # False at the E4's 4 Hz: NeuroKit's cleaner is a no-op at or
                # below 6 Hz and is not called (decompose.EDA_CLEAN_MIN_FS_HZ).
                "eda_cleaned": events["eda_cleaned"],
                # Kleckner's despiking filter: whether it ran before the rules
                # and, when it did, its design (quality.despiking_filter).
                "despike": despike_record,
            },
        },
    }


def _session_temperature(chunk) -> tuple:
    """The session's temperature on the EDA axis, or ``None`` and why rule 3 cannot run.

    A column with no value is no channel. Scored as present, every sample's
    temperature would be missing and rule 3 would invalidate the whole session,
    reporting a measured 0 % valid where nothing was measured.

    Returns
    -------
    tuple of (numpy.ndarray or None, str or None)
        The temperature, and ``None``; or ``None`` and the reason
        (:data:`RULE_3_SKIPPED_NO_COLUMN`, :data:`RULE_3_SKIPPED_ALL_MISSING`).
    """
    if rawsignal.TEMPERATURE_COLUMN not in chunk.columns:
        return None, RULE_3_SKIPPED_NO_COLUMN
    temperature = chunk[rawsignal.TEMPERATURE_COLUMN].to_numpy(dtype=float)
    if np.isnan(temperature).all():
        return None, RULE_3_SKIPPED_ALL_MISSING
    return temperature, None
