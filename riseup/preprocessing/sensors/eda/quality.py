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
  rule 1 or 2, and the QC record counts them (``n_samples_unfiltered``).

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

How the rules behave on E4 signal
---------------------------------

The four rules together usually retain most of a session's samples, and the
despiking filter moves the valid fraction little. Two facts about the *rules*,
both of which callers should know:

- **Rule 2 is very nearly inert at 4 Hz.** A violation needs a 2.5
  microsiemens jump between consecutive samples, which the E4's front end
  rarely produces. The rule is kept because it is cheap and because dropping
  it would make the citation dishonest, not because it does much work here.
- **Rule 1 is dominated by its lower bound.** Wrist skin conductance above 60
  microsiemens is rare, which is why the ceiling is left at the published 60
  rather than the 100 some E4 papers use. Samples below 0.05 microsiemens are
  common, and rule 1 excludes samples beyond rule 3 alone -- so EDA does see
  contact loss that temperature misses.
"""

import numpy as np
from scipy import ndimage, signal

from ... import qc
from . import decompose

#: Rule 1. The published plausible range for skin conductance, microsiemens.
#: The ceiling stays at Kleckner's 60 rather than the E4's own reported 100
#: maximum: wrist skin conductance above 60 microsiemens is rare, so the
#: choice changes nothing measurable and the published value is the one
#: with a citation behind it.
DEFAULT_EDA_RANGE_US: tuple[float, float] = (0.05, 60.0)

#: Rule 2. Maximum plausible rate of change, microsiemens per second. Near-inert
#: at 4 Hz -- see the module docstring.
DEFAULT_MAX_SLEW_US_PER_S: float = 10.0

#: Rule 3. The range within which skin temperature implies the device is being
#: worn, degrees Celsius. Narrower than
#: ``sensors_extraction.DEFAULT_TEMPERATURE_RANGE_C`` (10-45) on purpose: that
#: one asks "is this reading physically plausible", this one asks "is this
#: reading a wrist".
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

#: Where the filter's design comes from, written into the QC record with it.
DESPIKE_REFERENCE: str = (
    "Kleckner et al. (2018) IEEE Trans Biomed Eng 65:1460-1467, section II-C; "
    "doi:10.1109/TBME.2017.2758643"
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
    """Score each EDA sample valid or invalid by Kleckner's four rules.

    The rules only: the paper's despiking filter runs first, in the caller,
    through :func:`despike`, which is told where the recording holes are. This
    function is not, and applies the rules to the samples it is given.

    Parameters
    ----------
    eda : array-like of float
        The EDA signal in microsiemens, at its own native rate, already
        despiked where the published procedure is followed. **Not**
        upsampled onto another stream's grid: a hold turns this signal into a
        staircase, and rule 2 reads step edges as rapid change.
    temperature : array-like of float, optional
        Skin temperature in degrees Celsius, **sample-aligned to** ``eda``.
        ``None`` (the default) means the device records none, in which case
        **rule 3 does not run** and says so via ``has_temperature`` -- it is
        never silently passed, which would report a cleaner signal than was
        measured.
    fs : float
        The EDA sampling rate in Hz. Required, never inferred: rules 2 and 4 are
        both expressed in seconds, so a wrong rate silently rescales both.
    eda_range_us, max_slew_us_per_s, temperature_range_c, dilation_s
        The four rules' thresholds. Defaults are the published values; see the
        module-level constants.

    Returns
    -------
    dict
        ``valid``
            Boolean array, ``True`` where the sample passes all applicable
            rules. ``NaN`` samples are invalid -- an absent reading is not a
            valid one.
        ``rule_fractions``
            Fraction of samples flagged by each rule *individually* (they
            overlap, so these do not sum to ``1 - valid_fraction``). Rule 3 is
            ``None`` when temperature was not supplied.
        ``valid_fraction``
            Fraction of samples surviving all rules including the dilation.
        ``has_temperature``
            Whether rule 3 ran.

    Raises
    ------
    ValueError
        If ``fs`` is not positive, if ``temperature`` is supplied but a
        different length from ``eda``, or if ``dilation_s`` is negative.
    """
    values = np.asarray(eda, dtype=float)
    if fs <= 0:
        raise ValueError(f"fs must be positive, got {fs!r}")
    if dilation_s < 0:
        raise ValueError(f"dilation_s must be non-negative, got {dilation_s!r}")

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
            What the QC record carries: ``method``, ``numtaps``,
            ``cutoff_hz``, ``fs``, ``window``, ``span_s`` (the span actually
            used), ``phase``, ``edges`` and ``reference``.

    Raises
    ------
    ValueError
        If ``fs`` is not above twice :data:`DESPIKE_CUTOFF_HZ`, where the
        cut-off does not exist.
    """
    if not fs > 2 * DESPIKE_CUTOFF_HZ:
        raise ValueError(
            f"fs must exceed twice the {DESPIKE_CUTOFF_HZ} Hz despiking cut-off, got {fs!r}"
        )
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
    """Low-pass the EDA with :func:`despiking_filter`, one continuous stretch at a time.

    A stretch is a run of finite samples with no recording hole inside it, so
    the filter never runs across a hole or a missing sample; a missing sample
    stays missing and :func:`kleckner_validity` invalidates it. Each stretch is
    extended at both ends by odd reflection, half the filter's length each
    side, and convolved with the symmetric taps, which centres the output on
    the input (the group delay is removed). A stretch with fewer samples than
    taps is returned unfiltered: the filter has no span of recorded signal to
    stand on there, and the rules then judge its samples as recorded, spikes
    included.

    Parameters
    ----------
    eda : array-like of float
        EDA in microsiemens, at its native rate.
    fs : float
        The EDA sampling rate in Hz.
    breaks : array-like of int, optional
        Sample positions **after** which the time axis is discontinuous, as
        ``timebase.find_breaks``' ``index``. ``None`` treats the samples as one
        uninterrupted series.

    Returns
    -------
    dict
        ``eda``
            The filtered signal, the same length as the input, ``NaN`` where
            the input was.
        ``n_stretches``
            Continuous stretches found.
        ``n_stretches_unfiltered``, ``n_samples_unfiltered``
            Stretches shorter than the filter, and their samples, left
            unfiltered.
        ``design``
            :func:`despiking_filter`'s ``design``.
    """
    values = np.asarray(eda, dtype=float)
    built = despiking_filter(fs)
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
