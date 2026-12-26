"""Kleckner et al. (2018) automated quality assessment for ambulatory EDA.

An independent implementation of the published method: no code is copied from the authors'
reference code (EDAQA, MATLAB) or any other implementation.

A published, peer-reviewed procedure for wrist EDA, implemented here with the
paper's values as defaults. It is not a field standard: the authors write "We
are not suggesting canonical rules for the field to follow regardless of data
properties" and ask each study to tune and report its rules. The procedure is a
**despiking low-pass filter** followed by four rules (the paper's section II-C
and Table I):

===  =====================================  ==========================
  0  Despiking filter                       FIR low-pass, 0.35 Hz cut-off
  1  EDA out of range                       not within 0.05-60 microsiemens
  2  EDA changes too fast                   faster than +/-10 microsiemens/s
  3  Temperature implies the device is off  not within 30-40 degC
  4  Transitional data                      within 5 s of any span flagged above
===  =====================================  ==========================

Rules 1 and 2 judge the **filtered** signal, as the paper does ("After
filtering, we tested whether each data point was valid or invalid based on the
four rules"). Rule 3 judges the temperature as recorded: the paper describes
the filter on EDA only. The filtered signal feeds the rules and nothing else;
``eda_scl_mean`` and the SCR detection read the unfiltered signal.

Kleckner, I. R., Jones, R. M., Wilder-Smith, O., Wormwood, J. B., Akcakaya, M.,
Quigley, K. S., Lord, C., & Goodwin, M. S. (2018). Simple, Transparent, and
Flexible Automated Quality Assessment Procedures for Ambulatory Electrodermal
Activity Data. *IEEE Transactions on Biomedical Engineering*, 65(7), 1460-1467.
doi:10.1109/TBME.2017.2758643.

The despiking filter, re-derived for the device's rate
------------------------------------------------------

The paper's filter: "a low-pass FIR filter of length 2,057 (symmetric around
zero) with cutoff frequencies at 0 and 0.35 Hz and designed for a sampling
frequency of 32 Hz ... a constant group delay of 1,028 samples". Its span,
2,056 sample intervals at 32 Hz, is 64.25 s. :func:`despiking_filter` keeps
the span and the cut-off and re-derives the length for the device's rate: the
longest odd length whose span does not exceed 64.25 s, which is 257 taps at
4 Hz (64 s) and the paper's 2,057 at 32 Hz. The paper names no design method
and no window; the taps come from ``scipy.signal.firwin`` with its default
Hamming window, which is also the default of MATLAB's ``fir1``.

:func:`despike` applies it:

- **Linear phase, group delay removed.** The taps are symmetric, so the
  output is centred on the input sample rather than delayed by
  ``(numtaps - 1) / 2`` samples.
- **Per continuous stretch.** The caller passes the recording holes
  (``timebase.find_breaks``); no filter runs across a hole or across a missing
  sample. A missing sample stays missing, and rule 1's missing check
  invalidates it; the samples either side are filtered as two stretches, so
  one gap never spreads over the filter's 64 s span. :func:`kleckner_validity`
  itself is not told about holes.
- **Edges by odd reflection.** Each stretch is extended at both ends by its
  point reflection about the end sample (``numpy.pad(..., mode="reflect",
  reflect_type="odd")``), the extension MATLAB's ``filtfilt`` uses, and the
  authors' reference code filters with ``filtfilt``. A level or a linear trend
  passes the edge unchanged.
- **A stretch shorter than the filter is not filtered.** Fewer samples than
  taps cannot fill one filter span with recorded signal; its samples reach the
  rules as recorded, where a spike the filter would have smoothed still fails
  rule 1 or 2, and the quality record counts them (``n_samples_unfiltered``).

The authors' reference code, EDAQA (published at cbslab.org/EDAQA, now at
github.com/iankleckner/EDAQA), does not apply this FIR: its
``run_automated_EDAQA.m`` applies an optional moving average of
``QA_filter_window_EDA_sec`` seconds (2 s in its 2016 demo, off in its current
one) with ``filtfilt``, to EDA and to temperature alike. This module follows
the paper, and takes from the code only its edge handling.

What this is, and what it is deliberately not
---------------------------------------------

The verdict drives ``epochs.eda_valid_fraction`` and masks the input to the
decomposition. It does **not** touch ``wear_flag``, which stays on the
accelerometer definition for cross-cohort comparability.

That is not a technicality. Rules 3+4 *are* a published off-body criterion, so
this could have driven wear detection -- but ``wear_flag`` already means two
different things by source (a physical claim on the accelerometer path, a
data-quality claim on the vendor path), and an EDA-derived flag would be a
third. More importantly the two claims are **different physical events**: a
band can sit on the wrist, moving, with a dry electrode making no contact.
This module answers "was there skin contact good enough to measure conductance",
which is a strictly narrower question than "was the device worn".

What rule 2 asks at 4 Hz
------------------------

At the E4's 4 Hz, rule 2's 10 microsiemens per second is a change of more than
2.5 microsiemens between two neighbouring samples, a quarter of a second apart.
The rule is kept as the paper states it, whatever it catches on a given device.
"""

import numpy as np
from scipy import ndimage, signal

from ... import qc
from .. import checks
from . import decompose

#: Rule 1. The published plausible range for skin conductance, microsiemens.
#: The ceiling stays at Kleckner's 60 rather than the E4's own reported 100
#: maximum: the published value is the one with a citation behind it.
DEFAULT_EDA_RANGE_US: tuple[float, float] = (0.05, 60.0)

#: Rule 2. Maximum plausible rate of change, microsiemens per second. At 4 Hz
#: a jump of more than 2.5 microsiemens between neighbouring samples -- see the
#: module docstring.
DEFAULT_MAX_SLEW_US_PER_S: float = 10.0

#: Rule 3. The range within which skin temperature implies the device is being
#: worn, degrees Celsius. Narrower than
#: ``sensors_extraction.SKIN_TEMPERATURE_RANGE_C`` (25-40), ``temp_avg``'s band
#: on a skin sensor, on purpose: that one asks "is this a reading of the skin
#: at all", this one asks "is this reading a wrist".
DEFAULT_TEMPERATURE_RANGE_C: tuple[float, float] = (30.0, 40.0)

#: Rule 4. Seconds either side of a span flagged by rules 1-3 that are also
#: treated as invalid, because a transition into or out of an artefact is not
#: itself clean signal.
DEFAULT_DILATION_S: float = 5.0

#: The despiking filter's span in seconds: Kleckner's 2,057 taps at 32 Hz are
#: 2,056 sample intervals, 64.25 s. Kept across rates; the length is
#: re-derived from it by :func:`despiking_filter`.
DESPIKE_SPAN_S: float = 64.25

#: The despiking filter's cut-off, Hz (Kleckner et al. 2018, section II-C),
#: chosen "to capture the (low frequency) changes in SCL and potential SCRs".
DESPIKE_CUTOFF_HZ: float = 0.35

#: The window of the ``scipy.signal.firwin`` design. The paper names none;
#: Hamming is the default of both ``firwin`` and MATLAB's ``fir1``.
DESPIKE_WINDOW: str = "hamming"

#: Where the filter's design comes from, written into the quality record with it.
DESPIKE_REFERENCE: str = (
    "Kleckner et al. (2018) IEEE Trans Biomed Eng 65:1460-1467, section II-C; "
    "doi:10.1109/TBME.2017.2758643"
)


def check_rule_settings(
    *,
    eda_range_us: tuple[float, float] = DEFAULT_EDA_RANGE_US,
    max_slew_us_per_s: float = DEFAULT_MAX_SLEW_US_PER_S,
    temperature_range_c: tuple[float, float] = DEFAULT_TEMPERATURE_RANGE_C,
    dilation_s: float = DEFAULT_DILATION_S,
) -> None:
    """Refuse a setting of the four rules that cannot be applied, whatever the signal.

    :func:`kleckner_validity` calls it first, and ``eda.check_settings`` for
    ``epoch_session``. A range must be two finite numbers, the lower below the
    upper: reversed, it would reject every sample, and an infinite bound would
    pass an infinite sample. The slew limit must be positive (a negative one
    rejects every sample, ``NaN`` none), the dilation a finite number of
    seconds, 0 or more. The temperature range is checked even where no
    temperature is given, so a setting is refused the same way on every
    session.

    Raises
    ------
    TypeError
        If a setting is not a number, or a range not two numbers.
    ValueError
        If a range has two items that are not finite or not in order, or is not
        two items; if ``max_slew_us_per_s`` is not positive; if ``dilation_s``
        is negative or not finite.
    """
    checks.check_ordered_pair("eda_range_us", eda_range_us, unit="µS")
    if not checks.as_number("max_slew_us_per_s", max_slew_us_per_s) > 0:
        raise ValueError(f"max_slew_us_per_s must be positive, got {max_slew_us_per_s!r}")
    checks.check_ordered_pair("temperature_range_c", temperature_range_c, unit="°C")
    dilation = checks.as_number("dilation_s", dilation_s)
    if not (np.isfinite(dilation) and dilation >= 0):
        raise ValueError(f"dilation_s must be a finite number of seconds, 0 or more, got {dilation_s!r}")


def check_despike_rate(fs: float) -> None:
    """Refuse a sampling rate at which the despiking filter cannot be designed.

    The filter keeps what is below :data:`DESPIKE_CUTOFF_HZ`, and a signal
    sampled at ``fs`` holds nothing above ``fs / 2``: at or below twice the
    cut-off, the cut-off does not exist. :func:`despiking_filter` calls it
    first, and ``eda.check_settings`` when the step is switched on.

    Raises
    ------
    TypeError
        If ``fs`` is not a number.
    ValueError
        If ``fs`` is not finite and above twice :data:`DESPIKE_CUTOFF_HZ`.
    """
    checks.check_rate(
        fs, above=2 * DESPIKE_CUTOFF_HZ, why=f", twice the {DESPIKE_CUTOFF_HZ} Hz despiking cut-off"
    )


def kleckner_validity(
    eda,
    temperature=None,
    *,
    fs: float,
    eda_range_us: tuple[float, float] = DEFAULT_EDA_RANGE_US,
    max_slew_us_per_s: float = DEFAULT_MAX_SLEW_US_PER_S,
    temperature_range_c: tuple[float, float] = DEFAULT_TEMPERATURE_RANGE_C,
    dilation_s: float = DEFAULT_DILATION_S,
) -> dict:
    """Judge each skin conductance sample valid or invalid by Kleckner's four rules.

    Skin conductance measured at the wrist is easily disturbed. When the
    electrodes lose contact the signal falls to almost nothing, when the
    band is knocked it jumps, and off the skin it measures the air. So
    before anything is measured, each sample is judged: can it be trusted?
    This function applies the four rules of Kleckner et al. (2018), a
    published procedure for ambulatory skin conductance, and returns a
    verdict for every sample. Use it to choose the samples a level is
    averaged over, and the stretches of signal in which *skin conductance
    responses* (quick rises of the signal, each made by a burst of
    sweat-gland activity) are looked for: ``scr_events`` takes its verdict.

    A sample is invalid when:

    1. its skin conductance is outside 0.05 to 60 microsiemens (µS), or
       missing (``eda_range_us``);
    2. the signal changes faster than 10 µS per second between it and the
       sample before or after it (``max_slew_us_per_s``);
    3. the skin temperature at that instant is outside 30 to 40 °C, or
       missing (``temperature_range_c``; applied only when ``temperature``
       is given);
    4. it lies within 5 seconds of a sample that is invalid by rules 1 to 3
       (``dilation_s``).

    RISE UP implements the rules itself, with the paper's values as
    defaults; the authors publish their own procedure as free MATLAB
    software, EDAQA. The paper's rules are about values that are out of
    range: that a missing sample, and a sample whose temperature is
    missing, is invalid too is RISE UP's addition. The authors present
    their values as a starting point, to be adjusted to the device and the
    study and then reported, which is why each one is a parameter.

    In the paper a despiking filter smooths the signal first, and the rules
    judge the filtered signal. This function applies the rules only, to the
    signal it is given: pass it the output of ``despike`` to follow the
    published procedure.

    Parameters
    ----------
    eda : array-like of float
        The skin conductance samples, in µS, in time order and at the rate
        the device recorded them; filtered with ``despike`` first where the
        published procedure is followed. A missing sample is ``NaN``, and
        is invalid; an infinite one is out of range, and invalid too. Do
        not repeat samples to bring the signal to a faster
        rate: each change then becomes a step between two neighbouring
        samples, which rule 2 reads as a change that many times faster.
    temperature : array-like of float, optional
        The skin temperature in °C, one value for each sample of ``eda``:
        the temperature at the same instant. Where the device records
        temperature at another rate, or from another start time, bring it
        to the times of the skin conductance samples first. With the times
        of the two signals' samples in ``t`` and ``temp_t``,
        ``pandas.Series(temp, index=temp_t).reindex(t, method="nearest").to_numpy()``
        gives each skin conductance sample the temperature reading nearest
        in time. RISE UP's commands for Empatica devices do it this way
        too: they repeat a reading and never interpolate between two. A
        sample whose temperature is missing (``NaN``) is invalid. By
        default (``None``, for a device that records no temperature) rule
        3 is not applied, the result says so in ``has_temperature``, and
        the verdict rests on rules 1, 2 and 4.
    fs : float
        The sampling rate of ``eda``, in Hz, positive and finite. Rules 2
        and 4 are set in seconds and applied in samples, so a wrong rate
        changes both.
    eda_range_us : tuple of (float, float), default (0.05, 60.0)
        Rule 1: the lowest and the highest plausible skin conductance, in
        µS, two finite numbers, the lower below the upper. A sample outside
        them is invalid; a sample equal to either bound is valid. In the paper, 0.05 µS marks electrodes that have
        lost contact with the skin, and 60 µS, near the maximum of the
        device the authors used, a circuit that is overloaded. A wider
        range keeps more samples.
    max_slew_us_per_s : float, default 10.0
        Rule 2: the fastest plausible change, in µS per second, a positive
        number. Where the signal changes faster than this from one sample to the next, both
        samples are invalid, since nothing says which of the two is wrong.
        At 4 Hz the default is a jump of more than 2.5 µS between
        neighbouring samples. A higher value keeps more samples.
    temperature_range_c : tuple of (float, float), default (30.0, 40.0)
        Rule 3: the lowest and the highest skin temperature, in °C, at
        which the band is taken to be on the skin and warmed by it, two
        finite numbers, the lower below the upper. A sample whose
        temperature is outside them is invalid; equal to either bound is
        valid. It has no effect when ``temperature`` is ``None``, but it is
        checked then too.
    dilation_s : float, default 5.0
        Rule 4: the time, in seconds, on each side of a sample invalid by
        rules 1 to 3 in which every sample is invalid too, because the
        signal takes a few seconds to settle around an artefact; a finite
        number, 0 or more. It is
        applied as a whole number of samples, ``round(dilation_s * fs)``.
        ``0`` switches rule 4 off; a longer time removes more samples
        around each artefact.

    Returns
    -------
    dict
        Four entries:

        - ``valid`` (numpy.ndarray of bool, one value per sample):
          ``True`` where the sample passed every rule that was applied.
        - ``valid_fraction`` (float): the share of the samples that are
          valid, from 0 to 1 (0.0 for an empty signal).
        - ``rule_fractions`` (dict): the share of the
          samples that each rule rejected by itself, before rule 4 widens
          them: ``out_of_range`` (rule 1), ``missing`` (a ``NaN`` skin
          conductance sample, counted apart from rule 1), ``slew`` (rule 2)
          and ``temperature`` (rule 3; ``None`` when ``temperature`` was
          not given). One sample can fail several rules, so the shares do
          not add up to the invalid share.
        - ``has_temperature`` (bool): whether rule 3 was applied.

    Raises
    ------
    ValueError
        Before any sample is judged: if ``fs`` is not positive and finite;
        if a range is not two finite numbers, the lower below the upper; if
        ``max_slew_us_per_s`` is not positive; if ``dilation_s`` is
        negative or not finite; or if ``temperature`` is given and does not
        have the length of ``eda``.
    TypeError
        If ``fs`` or a rule's setting is not a number, or a range is not two
        numbers.

    See Also
    --------
    - ``riseup.preprocessing.sensors.eda.despike``: the filter the
      published procedure applies before these rules.
    - ``riseup.preprocessing.sensors.eda.scr_events``: detect skin
      conductance responses in the valid stretches.
    - ``riseup.preprocessing.sensors.eda.epoch_session``: the whole skin
      conductance chain on one session, these rules included.

    Notes
    -----
    The verdict says whether the skin conductance can be trusted, and
    nothing about whether the device was worn. A band can sit on a moving
    wrist with a dry electrode: worn, with no usable skin conductance. The
    rules do not set the wear column of RISE UP's tables, ``wear_flag``.

    The function is not told where the recording has holes. Rule 2
    compares each sample with its neighbours in the array, however far
    apart in time they were recorded, and rule 4 counts samples, not
    seconds on the clock.

    References
    ----------
    Kleckner IR, Jones RM, Wilder-Smith O, Wormwood JB, Akcakaya M, Quigley
    KS, Lord C, Goodwin MS (2018). Simple, transparent, and flexible
    automated quality assessment procedures for ambulatory electrodermal
    activity data. *IEEE Transactions on Biomedical Engineering*
    65(7):1460-1467. doi:10.1109/TBME.2017.2758643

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

    Smooth the signal, then judge it. A little over half of the twenty
    minutes is valid:

    >>> from riseup.preprocessing.sensors.eda import despike, kleckner_validity
    >>> smooth = despike(eda, fs=fs)["eda"]
    >>> verdict = kleckner_validity(smooth, temperature, fs=fs)
    >>> sorted(verdict)
    ['has_temperature', 'rule_fractions', 'valid', 'valid_fraction']
    >>> verdict["valid"].shape, verdict["valid"].dtype
    ((4800,), dtype('bool'))
    >>> round(verdict["valid_fraction"], 3)
    0.546

    The share of the samples each rule rejected. When the band comes off,
    the skin conductance falls below 0.05 µS at once; the temperature takes
    about five minutes more to fall below 30 °C:

    >>> {rule: round(share, 3) for rule, share in verdict["rule_fractions"].items()}
    {'out_of_range': 0.449, 'slew': 0.0, 'temperature': 0.196, 'missing': 0.0}

    Rule 4 takes the five seconds before the fall as well. The first sample
    below 0.05 µS is at position 2643, and the first invalid one is 20
    samples, five seconds, earlier:

    >>> int(np.argmax(smooth < 0.05)), int(np.argmin(verdict["valid"]))
    (2643, 2623)

    Without a temperature, rule 3 is not applied, and the result says so:

    >>> no_temperature = kleckner_validity(smooth, fs=fs)
    >>> no_temperature["has_temperature"], no_temperature["rule_fractions"]["temperature"]
    (False, None)
    """
    checks.check_rate(fs)
    check_rule_settings(
        eda_range_us=eda_range_us,
        max_slew_us_per_s=max_slew_us_per_s,
        temperature_range_c=temperature_range_c,
        dilation_s=dilation_s,
    )
    values = np.asarray(eda, dtype=float)

    has_temperature = temperature is not None
    if has_temperature:
        temperature = np.asarray(temperature, dtype=float)
        if temperature.shape != values.shape:
            raise ValueError(
                f"temperature has length {temperature.size} against EDA's {values.size}. "
                "Rule 3 judges each EDA sample by the temperature at that instant, so the "
                "two must be sample-aligned -- aligning them is the adapter's job, because "
                "only it knows both native rates."
            )

    n = values.size
    if n == 0:
        return {
            "valid": np.zeros(0, dtype=bool),
            "rule_fractions": {
                "out_of_range": 0.0,
                "slew": 0.0,
                "temperature": 0.0 if has_temperature else None,
                "missing": 0.0,
            },
            "valid_fraction": 0.0,
            "has_temperature": has_temperature,
        }

    # Rule 1, plus missingness. `flag_out_of_range` deliberately never flags
    # NaN -- absence is not implausibility -- so the two are counted apart and
    # both invalidate.
    missing = np.isnan(values)
    out_of_range = qc.flag_out_of_range(values, *eda_range_us)

    # Rule 2. A violation is a property of the INTERVAL between two samples, so
    # both of its endpoints are flagged: there is no way to tell which of the
    # two readings was the bad one.
    slew = np.zeros(n, dtype=bool)
    if n > 1:
        too_fast = np.abs(np.diff(values)) * fs > max_slew_us_per_s
        slew[:-1] |= too_fast
        slew[1:] |= too_fast

    # Rule 3.
    if has_temperature:
        temp_flag = qc.flag_out_of_range(temperature, *temperature_range_c) | np.isnan(
            temperature
        )
    else:
        temp_flag = np.zeros(n, dtype=bool)

    flagged = missing | out_of_range | slew | temp_flag

    # Rule 4: every flagged sample spreads `dilation_s` either side, by a
    # binary dilation with a centred structuring element of 2 * half_width + 1
    # samples; outside the array counts as unflagged.
    half_width = int(round(dilation_s * fs))
    valid = ~ndimage.binary_dilation(flagged, structure=np.ones(2 * half_width + 1, dtype=bool))

    return {
        "valid": valid,
        "rule_fractions": {
            "out_of_range": float(out_of_range.mean()),
            "slew": float(slew.mean()),
            "temperature": float(temp_flag.mean()) if has_temperature else None,
            "missing": float(missing.mean()),
        },
        "valid_fraction": float(valid.mean()),
        "has_temperature": has_temperature,
    }


def despiking_filter(fs: float) -> dict:
    """Kleckner's despiking low-pass FIR, designed for the device's rate.

    The paper's filter is 2,057 taps at 32 Hz with a 0.35 Hz cut-off. Its span,
    :data:`DESPIKE_SPAN_S`, is kept; the length is the longest odd number of
    taps whose span does not exceed it, ``2 * floor(DESPIKE_SPAN_S * fs / 2) +
    1``: 257 at 4 Hz, 2,057 at 32 Hz. The floor rather than a rounding because
    4 Hz sits exactly on a tie (128.5), and a rate inferred a hair above 4 Hz
    would otherwise flip the length to 259.

    Parameters
    ----------
    fs : float
        The EDA sampling rate in Hz. Must exceed twice the cut-off.

    Returns
    -------
    dict
        ``taps``
            The filter coefficients, symmetric and summing to 1, so a constant
            signal passes unchanged.
        ``design``
            What the quality record carries: ``method``, ``numtaps``,
            ``cutoff_hz``, ``fs``, ``window``, ``span_s`` (the span actually
            used), ``phase``, ``edges`` and ``reference``.

    Raises
    ------
    TypeError, ValueError
        As :func:`check_despike_rate`.
    """
    check_despike_rate(fs)
    numtaps = 2 * int(np.floor(DESPIKE_SPAN_S * fs / 2)) + 1
    taps = signal.firwin(numtaps, DESPIKE_CUTOFF_HZ, window=DESPIKE_WINDOW, fs=fs)
    return {
        "taps": taps,
        "design": {
            "method": "FIR low-pass, window method (scipy.signal.firwin)",
            "numtaps": int(numtaps),
            "cutoff_hz": DESPIKE_CUTOFF_HZ,
            "fs": float(fs),
            "window": DESPIKE_WINDOW,
            "span_s": float((numtaps - 1) / fs),
            "phase": "linear, group delay removed",
            "edges": "odd reflection, per continuous stretch",
            "reference": DESPIKE_REFERENCE,
        },
    }


def despike(eda, *, fs: float, breaks=None) -> dict:
    """Smooth a skin conductance signal with Kleckner's despiking filter.

    A knock on the band, or an instant of lost contact, leaves a spike in a
    skin conductance recording: a jump of a sample or two that the skin did
    not make. Kleckner et al. (2018) open their quality assessment of
    ambulatory skin conductance by smoothing such spikes away with a
    *low-pass filter*, one that keeps what changes slowly and removes what
    changes faster. Theirs keeps what is below 0.35 Hz: the slowly drifting
    level of the signal and its skin conductance responses, the rises of a
    few seconds that the skin does make. Only then do they judge each
    sample by four rules. This function is that filter: use it before
    ``kleckner_validity``, which applies the rules, to follow the published
    procedure.

    RISE UP implements the filter itself, from the paper's description,
    with SciPy; the authors' own software, EDAQA, is written for MATLAB.
    Each output value is a weighted average of the input samples around it,
    and the weights are the filter's *coefficients*. The paper's filter has
    2,057 coefficients and a cut-off at 0.35 Hz, and was designed for a
    signal sampled at 32 Hz, so it spans 64.25 seconds. RISE UP keeps the
    cut-off and the span, and works out the number of coefficients for the
    signal's own sampling rate: the largest odd number that spans at most
    64.25 seconds, which is 257 at 4 Hz (64 seconds) and 2,057 at 32 Hz.
    The paper names no design method; RISE UP uses the window method with a
    Hamming window (``scipy.signal.firwin`` with its default window). The
    output is not delayed: each value is centred on the input sample it
    describes.

    The filter runs on each *stretch* of the signal separately, a stretch
    being a run of samples with no missing value and no hole in the
    recording inside it, so it never joins signal across a gap. At each end
    a stretch is extended by its own mirror image about the end sample (an
    odd reflection, as ``scipy.signal.filtfilt`` does by default), so that a
    steady level or a steady slope passes unchanged right up to the edge. A
    stretch with fewer samples than the filter has coefficients (a little
    over a minute of signal) cannot be filtered and is returned as recorded.

    Parameters
    ----------
    eda : array-like of float
        The skin conductance samples, in microsiemens (µS), in time order
        and at the rate the device recorded them. A missing sample is
        ``NaN``.
    fs : float
        The sampling rate of ``eda``, in Hz. It sets the number of
        coefficients, so a wrong rate gives a filter with the wrong cut-off
        and the wrong span. It must be finite and above 0.7 Hz, twice the
        cut-off.
    breaks : array-like of int, optional
        Where the recording has holes: the positions, counted from 0, of
        the samples after which the device recorded nothing for a while.
        ``breaks=[1199]`` says that the sample at position 1199 and the
        next one are not consecutive in time, and the filter is cut between
        them. By default the samples are taken as one uninterrupted
        recording, which is right for a file that stores a start time and a
        sampling rate (an Empatica E4's) and wrong for samples joined from
        several blocks. For samples with times ``t`` in seconds,
        ``np.flatnonzero(np.diff(t) > 1.5 / fs)`` finds the holes, as
        ``epoch_session`` does by default. A position outside the signal is
        ignored.

    Returns
    -------
    dict
        Five entries:

        - ``eda`` (numpy.ndarray of float): the filtered signal, the same
          length as the input. A missing or infinite sample is returned as
          it is, and so are the samples of a stretch too short to filter.
        - ``n_stretches`` (int): the stretches found.
        - ``n_stretches_unfiltered`` (int): the stretches too short to
          filter.
        - ``n_samples_unfiltered`` (int): the samples in those stretches.
        - ``design`` (dict): the filter that was applied, for a record of
          the processing: ``method``, ``numtaps`` (the number of
          coefficients), ``cutoff_hz``, ``fs``, ``window``, ``span_s`` (the
          filter's span in seconds), ``phase``, ``edges`` and ``reference``
          (the publication).

    Raises
    ------
    ValueError
        Before the signal is read: if ``fs`` is not above 0.7 Hz, where
        the 0.35 Hz cut-off is beyond what a signal sampled that slowly can
        hold and the filter cannot be designed, or is not finite.
    TypeError
        If ``fs`` is not a number.

    See Also
    --------
    - ``riseup.preprocessing.sensors.eda.kleckner_validity``: judge each
      sample of the filtered signal by the four rules.
    - ``riseup.preprocessing.sensors.eda.epoch_session``: the whole skin
      conductance chain on one session, this filter included.

    Notes
    -----
    Use the filtered signal to judge the samples, not to measure them. The
    paper's authors note that the filter may also diminish skin conductance
    responses, and in RISE UP's chain (``epoch_session``) the filtered
    signal goes to the four rules only: the level and the responses are
    measured on the signal as recorded.

    The samples of a stretch shorter than the filter reach the rules as
    recorded, spikes included; ``n_samples_unfiltered`` says how many they
    are.

    References
    ----------
    Kleckner IR, Jones RM, Wilder-Smith O, Wormwood JB, Akcakaya M, Quigley
    KS, Lord C, Goodwin MS (2018). Simple, transparent, and flexible
    automated quality assessment procedures for ambulatory electrodermal
    activity data. *IEEE Transactions on Biomedical Engineering*
    65(7):1460-1467. doi:10.1109/TBME.2017.2758643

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

    Filter them. At 4 Hz the filter has 257 coefficients and spans 64
    seconds, and the twenty minutes are one stretch:

    >>> from riseup.preprocessing.sensors.eda import despike
    >>> smooth = despike(eda, fs=fs)
    >>> sorted(smooth)
    ['design', 'eda', 'n_samples_unfiltered', 'n_stretches', 'n_stretches_unfiltered']
    >>> smooth["eda"].shape
    (4800,)
    >>> smooth["design"]["numtaps"], smooth["design"]["span_s"]
    (257, 64.0)
    >>> smooth["n_stretches"], smooth["n_samples_unfiltered"]
    (1, 0)

    The fastest change in the recorded signal is the fall when the band
    comes off, from one sample to the next. The filter spreads it over
    about a second and a half, with ripples for a few seconds on either
    side:

    >>> def fastest_change(signal):  # in µS per second
    ...     return round(float(np.abs(np.diff(signal)).max() * fs), 1)
    >>> fastest_change(eda), fastest_change(smooth["eda"])
    (8.3, 1.5)

    Tell the filter that the recording has a hole after the sample at
    position 1199, and it filters two stretches:

    >>> despike(eda, fs=fs, breaks=[1199])["n_stretches"]
    2

    Forty seconds of signal are too short for a filter that spans 64, and
    come back as recorded:

    >>> short = despike(eda[:160], fs=fs)
    >>> short["n_samples_unfiltered"], bool(np.array_equal(short["eda"], eda[:160]))
    (160, True)
    """
    built = despiking_filter(fs)
    values = np.asarray(eda, dtype=float)
    taps = built["taps"]
    half = (taps.size - 1) // 2
    out = values.copy()
    # The runs of finite samples, cut at every hole: the one definition of a
    # continuous run, with no length filter.
    stretches = decompose.contiguous_segments(
        np.isfinite(values), fs=fs, min_segment_s=0.0, breaks=breaks
    )
    n_unfiltered_stretches = 0
    n_unfiltered_samples = 0
    for start, stop in stretches:
        if stop - start < taps.size:
            n_unfiltered_stretches += 1
            n_unfiltered_samples += stop - start
            continue
        padded = np.pad(values[start:stop], half, mode="reflect", reflect_type="odd")
        out[start:stop] = signal.convolve(padded, taps, mode="valid")
    return {
        "eda": out,
        "n_stretches": len(stretches),
        "n_stretches_unfiltered": n_unfiltered_stretches,
        "n_samples_unfiltered": int(n_unfiltered_samples),
        "design": built["design"],
    }
