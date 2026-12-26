"""Aggregate to the shared sleep_episodes schema, from any source.

For the research-grade path: aggregates ``staging.py``'s epoch-level
sleep/wake labels into one row per person per night. For the vendor
path, a vendor adapter reformats the already-derived vendor sleep
tables (plausibility-QC'd, never re-derived) and calls :func:`attach_night_qc`.
Both converge on the one shared ``sleep_episodes`` schema in ``schema.py``.

**The `intervals` table's layout**:
**the interval type goes in the filename, not in a column** -- one logical
table, one file per type, ``wearables/intervals/sleep_episode.parquet`` beside
a future ``wearables/intervals/scr.parquet``, exactly as an epoch table puts
its resolution in the filename. *Do not build the column form.* That keeps
the schema narrow, one gate per type so the sleep-episode key stays
``(participant_id, night_date)``, and no rename of ``sleep_onset``/``wake_time``.
Split on interval **type**, never on sensor modality. A second type waits for
a consumer.

Two rules a vendor path needs: duration
bounds must apply to **main-sleep records only**, or every nap trips
``TSO_TOO_SHORT``; and ``night_date`` attribution needs a stated rule per
adapter so a nap and a main sleep cannot collide on one key.

The rules this table is built under:

- ``sleep_onset``/``wake_time`` are the night's detected TSO window
  (``nightly``'s ``tso_start``/``tso_end``), the way GGIR/HDCZA treat the
  algorithm-detected window as the sleep period itself. ``midpoint`` is
  ``onset + (offset - onset) / 2``. All three are whole nanoseconds on the
  recording's own clock (``sleep_window._build_nightly``). **The night ends at
  waking**: an epoch that starts exactly at ``wake_time`` is not in it
  (``staging.in_sleep_window``).
- **``TST``/``WASO``/``sleep_latency`` are skdh's own endpoints**, read off
  ``nightly`` with no recomputation. The epoch-based ``WASO_epoch`` beside
  them follows skdh's definition (``WakeAfterSleepOnset``): the wake strictly
  between the night's first and last asleep epoch, undefined (``NaN``) on a
  night with none asleep.
- **``sleep_efficiency`` is skdh's ``percent time asleep``**, not
  ``TST / tso_duration_min``: the latter mixes an integer-minute numerator
  with a fractional denominator and can exceed 100 % on a real night.
  It is efficiency *within the detected SPT window* -- GGIR's
  ``sleepefficiency.metric = 1`` -- **not** clinical sleep efficiency over
  time in bed, and HDCZA's window is the longest low-movement bout by
  construction, so it sits near its ceiling. Do not compare it against
  published clinical SE ranges.
- **Per-night plausibility QC** (``night_qc_pass``/``night_qc_flags``) is
  modelled on GGIR's ``cleaningcode``: flags only, nothing clamped, no row
  dropped. skdh has no per-night validity flag, so this is built, not
  wrapped. Every bound is an explicit keyword argument, reported once per
  run by the caller rather than per row.
- **A night cut short by its recording fails in two cases only**, both judged
  alike at the start and at the end of a recording. ``TOO_FEW_VALID_HOURS`` is
  GGIR's rule and default (``includenightcrit``, 16): GGIR takes the share of
  the night's 24 hours, noon to noon, that is invalid, counting every epoch
  marked invalid and every epoch missing because the recording began or ended
  inside them (``g.sib.sum``), and drops the night when that share is above
  ``(24 - 16) / 24`` (``g.part4``), so exactly 16 valid hours pass. Valid here
  is recorded and worn, as for ``daily``'s valid days. GGIR also counts a
  15-minute block that clipped at the sensor's limit as invalid; RISE UP
  counts clipping in the QC record and lets it decide nothing
  (``axis_checks.py``), here as everywhere. ``SLEEP_AT_RECORDING_EDGE`` marks
  sleep that was already under way when the recording began, or still was when
  it stopped, so that its length is not known. A recording that merely stops
  before the next noon, after the person woke, is neither.
- **The ``*_epoch`` columns are a parallel diagnostic** from ``staging.py``'s
  wear-flag-aware ``sleep_stage``, kept because they see non-wear inside a
  TSO window that skdh's endpoints cannot.
- ``coverage_fraction``: the share of the TSO window's epochs with a non-null
  ``sleep_stage`` -- how much of it was worn. ``NaN`` on the vendor path.
- **Nights with no detected TSO are omitted entirely**: no row, consistent
  with "no label, no row" elsewhere.
"""

import numpy as np
import pandas as pd

from riseup.preprocessing import schema, timebase
from riseup.preprocessing.qc import flag_out_of_range
from riseup.preprocessing.schema import SLEEP_EPISODE_COLUMNS, SLEEP_EPISODE_DTYPES
from riseup.preprocessing.sensors.checks import check_number, check_share
from riseup.preprocessing.sensors.accelerometer.staging import in_sleep_window
from riseup.preprocessing.sensors.accelerometer.sleep_window import DAY_WINDOW_PERIOD_H

#: The PRV channels this module carries through rather than computes. Derived
#: from the schema, not restated, so a column added there cannot be silently
#: dropped by the ``SLEEP_EPISODE_COLUMNS`` projection at the end of
#: :func:`aggregate_sleep_episodes`.
PRV_COLUMNS: tuple[str, ...] = tuple(
    c for c in SLEEP_EPISODE_COLUMNS if c.startswith("prv_")
)

# --- per-night plausibility QC bounds (see this module's docstring) ---------

# A main sleep period shorter/longer than this is implausible. Bounds are
# pyActigraphy's own `filter_ts_duration(duration_min='3H', duration_max='12H')`
# defaults for a sleep bout. skdh's `Sleep(min_rest_period=...)` looks like the
# right lever but is dead code in skdh 0.17.15 (assigned in `__init__`, never
# read anywhere in the package), so this filter has to live here.
DEFAULT_MIN_TSO_DURATION_MIN = 180.0
DEFAULT_MAX_TSO_DURATION_MIN = 720.0
# Minimum fraction of the TSO window that must carry a non-null sleep_stage
# (i.e. was worn). This project's own proposal, not a cited external standard.
DEFAULT_MIN_NIGHT_COVERAGE_FRACTION = 0.75
# The valid (recorded and worn) hours a night's noon-to-noon day must hold:
# GGIR's `includenightcrit` default. Fewer fails the night; exactly this passes.
DEFAULT_MIN_NIGHT_VALID_HOURS = 16.0
# Sleep efficiency is a percentage; anything outside is arithmetically
# impossible and indicates a numerator/denominator basis mismatch.
SLEEP_EFFICIENCY_BOUNDS = (0.0, 100.0)

# --- the night QC flag codes -------------------------------------------------
#
# The vocabulary of ``night_qc_flags`` that :func:`attach_night_qc` writes, one
# constant per code so a consumer (the dashboard's plain-words wording) can be
# checked against it rather than restating it. The vendor path adds one more,
# ``schema.MULTI_LOG_FLAG``, deliberately outside this set.
FLAG_EFFICIENCY_OUT_OF_RANGE = "EFFICIENCY_OUT_OF_RANGE"
FLAG_TST_EXCEEDS_TSO = "TST_EXCEEDS_TSO"
FLAG_TST_WASO_EXCEEDS_TSO = "TST_WASO_EXCEEDS_TSO"
FLAG_NEGATIVE_WASO = "NEGATIVE_WASO"
FLAG_NEGATIVE_LATENCY = "NEGATIVE_LATENCY"
FLAG_TSO_TOO_SHORT = "TSO_TOO_SHORT"
FLAG_TSO_TOO_LONG = "TSO_TOO_LONG"
FLAG_LOW_COVERAGE = "LOW_COVERAGE"
FLAG_TOO_FEW_VALID_HOURS = "TOO_FEW_VALID_HOURS"
FLAG_SLEEP_AT_RECORDING_EDGE = "SLEEP_AT_RECORDING_EDGE"
NIGHT_QC_FLAGS: tuple[str, ...] = (
    FLAG_EFFICIENCY_OUT_OF_RANGE,
    FLAG_TST_EXCEEDS_TSO,
    FLAG_TST_WASO_EXCEEDS_TSO,
    FLAG_NEGATIVE_WASO,
    FLAG_NEGATIVE_LATENCY,
    FLAG_TSO_TOO_SHORT,
    FLAG_TSO_TOO_LONG,
    FLAG_LOW_COVERAGE,
    FLAG_TOO_FEW_VALID_HOURS,
    FLAG_SLEEP_AT_RECORDING_EDGE,
)

#: A code no check writes any more, kept because tables built by an earlier
#: version hold it and a reader must still be told what it says: the night's
#: day window ended with the recording, however much of the night it held.
FLAG_TRUNCATED_DAY_WINDOW = "TRUNCATED_DAY_WINDOW"
RETIRED_NIGHT_QC_FLAGS: tuple[str, ...] = (FLAG_TRUNCATED_DAY_WINDOW,)

#: How near to the edge of the data HDCZA can place the start or the end of a
#: sleep period. skdh takes the median of the arm angle's changes over a sliding
#: five minutes (sixty 5-second blocks) and dates each median at the middle of
#: its window (``skdh.sleep.tso.get_total_sleep_opportunity``: ``arg_start + 30``
#: blocks). So rest that runs from the very first sample starts, in the output,
#: 150 s after it. At the other end the last block is lost to the library's first
#: rolling median, and the samples left over after the last whole block with it,
#: so rest that runs to the very last sample ends 149.95 to 154.95 s before it.
#: The next place the method could put either edge is one 5-second step further
#: in. A period less than this far from an edge is therefore as near as the
#: method can put it, and one this far or further is not (but at the end of a
#: recording whose last block lacks a single sample, where the period one step
#: further in ends 154.95 s before the edge and is marked too).
SLEEP_EDGE_REACH = pd.Timedelta(155, "s")
#: The day window's edges are text to the microsecond, truncated, so a gap of
#: exactly the reach can read a microsecond short. The clock skdh searches steps
#: by 50 ms, so nothing lies between the two.
_EDGE_ROUNDING = pd.Timedelta(1, "ms")

# Slack, in minutes, for comparing skdh's integer-minute endpoints against the
# fractional `tso_duration_min`. skdh counts endpoints over
# `predictions[floor(tso_start / 60fs) : floor(tso_stop / 60fs)]`, whose length
# can exceed the exact fractional duration by strictly less than one minute
# (two independent floors). One minute is therefore the exact bound on that
# gap -- between skdh's endpoints and the duration -- not a tuned fudge factor:
# a discrepancy at or beyond it is a genuine basis error, and below it is
# arithmetic. It bounds nothing about the epoch-based `TST_epoch`/`WASO_epoch`,
# which count the epochs whose span overlaps the window (staging.in_sleep_window):
# the epoch holding sleep onset, as skdh's slice does, and also the epoch
# holding `wake_time` (none does when it falls exactly on an epoch's start),
# labelled from the minute skdh's floored end leaves out.
# So, on 60 s epochs over a fully worn night, `TST_epoch` is skdh's TST plus
# that one minute when it is asleep (a session's first day window, whose
# minutes are offset from the clock, can differ by a minute either way), and
# nothing compares them with this tolerance.
_QUANTIZATION_TOLERANCE_MIN = 1.0


def check_settings(
    *,
    min_tso_duration_min: float = DEFAULT_MIN_TSO_DURATION_MIN,
    max_tso_duration_min: float = DEFAULT_MAX_TSO_DURATION_MIN,
    min_night_coverage_fraction: float = DEFAULT_MIN_NIGHT_COVERAGE_FRACTION,
    min_night_valid_hours: float = DEFAULT_MIN_NIGHT_VALID_HOURS,
) -> None:
    """Refuse a bound :func:`aggregate_sleep_episodes` cannot use, before any night is read.

    The parameters are :func:`aggregate_sleep_episodes`', with its defaults.
    ``max_tso_duration_min`` may be infinite, for no upper bound.

    Raises
    ------
    ValueError
        If ``min_tso_duration_min`` is not a finite number of 0 or more; if
        ``max_tso_duration_min`` is below it, or ``NaN``; if
        ``min_night_coverage_fraction`` is not between 0 and 1; if
        ``min_night_valid_hours`` is not between 0 and 24.
    TypeError
        If a bound is not a number.
    """
    check_number("min_tso_duration_min", min_tso_duration_min, at_least=0)
    check_number("max_tso_duration_min", max_tso_duration_min, infinite=True)
    if not max_tso_duration_min >= min_tso_duration_min:
        raise ValueError(
            f"max_tso_duration_min must be at least min_tso_duration_min, got {max_tso_duration_min!r} "
            f"below {min_tso_duration_min!r}"
        )
    check_share("min_night_coverage_fraction", min_night_coverage_fraction)
    check_number("min_night_valid_hours", min_night_valid_hours, at_least=0, at_most=24)


def aggregate_sleep_episodes(
    epochs: pd.DataFrame,
    nightly: pd.DataFrame,
    *,
    min_tso_duration_min: float = DEFAULT_MIN_TSO_DURATION_MIN,
    max_tso_duration_min: float = DEFAULT_MAX_TSO_DURATION_MIN,
    min_night_coverage_fraction: float = DEFAULT_MIN_NIGHT_COVERAGE_FRACTION,
    min_night_valid_hours: float = DEFAULT_MIN_NIGHT_VALID_HOURS,
) -> pd.DataFrame:
    """Build one row per night of sleep, as the ``intervals`` table holds them.

    The ``intervals`` table has one row for each night's sleep: when the
    *sleep period* (the long stretch in which the person lay down to sleep)
    began and ended, how much of it was spent asleep, and whether the night
    looks trustworthy. This function builds those rows for one participant
    from two inputs: the nights that
    ``riseup.preprocessing.sensors.accelerometer.detect_sleep`` found, and
    the participant's *epochs* (the fixed slices of time, a minute say, that
    the ``epochs`` table has one row for) with ``sleep_stage`` filled in.
    The nights of a participant's several *sessions* (a session is one
    deployment of a device on a participant) go in one call.

    No public function fills ``sleep_stage`` on its own. RISE UP's pipeline
    does it between ``detect_sleep`` and this step, and
    ``riseup.preprocessing.extract_canonical_tables`` runs the whole chain.

    Each night gets two sets of measures. The first (``TST``, ``WASO``,
    ``sleep_latency``, ``sleep_efficiency``) is copied from ``nightly``,
    where scikit-digital-health computed it from the scored minutes. The
    second (the columns ending in ``_epoch``) is counted here from the
    epochs' ``sleep_stage``, which is missing wherever the device was not
    worn: it is the set that sees non-wear inside a sleep period. Each
    night is then checked for plausibility and flagged. No night is dropped
    and no value is changed, so what to exclude stays your decision.

    Parameters
    ----------
    epochs : pandas.DataFrame
        One participant's epochs at one epoch length, with ``sleep_stage``
        filled in: ``asleep`` or ``awake_in_spt`` (awake within the sleep
        period) inside a sleep period, ``wake`` outside, and missing where
        the device was not worn. RISE UP's own pipeline fills it from the
        minutes ``detect_sleep`` scored. The table of minute epochs that a
        RISE UP command writes holds it; the table of hourly epochs it also
        writes does not. Where ``sleep_stage`` is empty, as in the output
        of ``epoch_raw_signal`` or in the hourly table, nothing is refused:
        every night comes back with ``TST_epoch`` 0, ``coverage_fraction``
        0, the flag ``LOW_COVERAGE`` and ``night_qc_pass`` ``False``. The
        columns read are ``participant_id``, ``timestamp``,
        ``epoch_length_s``, ``sleep_stage``, ``source``, when present
        ``session_id``, and, when ``nightly`` gives the day windows,
        ``wear_flag``.
    nightly : pandas.DataFrame
        The nights: the ``"nightly"`` table of ``detect_sleep``, or one of
        the same shape. It must have ``night_date``, ``tso_start`` and
        ``tso_end``: the start and end of the sleep period, which
        scikit-digital-health calls the *total sleep opportunity* (TSO). A
        row in which either time is missing is a night without a sleep
        period, and is left out. The other columns are optional.
        ``total_sleep_time``, ``wake_after_sleep_onset``,
        ``sleep_onset_latency`` and ``percent_time_asleep`` fill the first
        set of measures. ``tso_duration_min``, ``day_start_timestamp``,
        ``day_end_timestamp`` and ``day_window_start`` are used by the
        checks. ``session_id`` and any of the ``prv_`` columns of
        ``intervals`` are copied to the result.
    min_tso_duration_min : float, default 180
        A night whose sleep period is shorter than this many minutes is
        flagged ``TSO_TOO_SHORT``. A finite number of 0 or more.
    max_tso_duration_min : float, default 720
        A night whose sleep period is longer than this many minutes is
        flagged ``TSO_TOO_LONG``. At least ``min_tso_duration_min``;
        ``float("inf")`` sets no upper bound.
    min_night_coverage_fraction : float, default 0.75
        A night whose ``coverage_fraction`` is below this is flagged
        ``LOW_COVERAGE``. From 0 to 1.
    min_night_valid_hours : float, default 16
        A night whose day, the 24 hours from noon to noon, holds fewer valid
        hours than this is flagged ``TOO_FEW_VALID_HOURS``. An hour is valid
        when the device was recording and worn. From 0, which switches the
        check off, to 24.

    Returns
    -------
    pandas.DataFrame
        One row per night that has a sleep period and at least one epoch in
        it, ordered by ``night_date``, with the columns of the canonical
        ``intervals`` table. A night's epochs are those that overlap its
        sleep period, from the epoch that holds ``sleep_onset`` to the one
        that holds ``wake_time``. The night ends at waking, so an epoch
        that starts exactly at ``wake_time`` is not one of them. With no
        such night, the columns and no rows.

        - ``participant_id``, ``source`` (string): those of the first row of
          ``epochs``.
        - ``session_id`` (string): ``nightly``'s, or missing when it has no
          such column.
        - ``night_date`` (``datetime64[ns]``): ``nightly``'s.
        - ``sleep_onset``, ``wake_time`` (``datetime64[ns]``): ``nightly``'s
          ``tso_start`` and ``tso_end``, unchanged.
        - ``midpoint`` (``datetime64[ns]``): half way between the two.
        - ``TST``, ``WASO``, ``sleep_latency`` (``float64``, minutes): the
          total sleep time, the wake after sleep onset and the sleep
          latency, from ``nightly``'s ``total_sleep_time``,
          ``wake_after_sleep_onset`` and ``sleep_onset_latency``.
        - ``sleep_efficiency`` (``float64``, percent): ``nightly``'s
          ``percent_time_asleep``. Each of these four is missing when
          ``nightly`` has no such column.
        - ``coverage_fraction`` (``float64``): the share of the night's
          epochs whose ``sleep_stage`` is not missing, which is the share
          that was worn.
        - ``TST_epoch`` (``float64``, minutes): the time in the night's
          epochs marked ``asleep``.
        - ``WASO_epoch`` (``float64``, minutes): the time in the night's
          epochs marked ``awake_in_spt`` that lie between its first and its
          last epoch marked ``asleep``. As in ``WASO``, the time awake before
          falling asleep and after the final awakening is left out. Missing
          when no epoch of the night is marked ``asleep``, since there is then
          no sleep onset to count from.
        - ``sleep_latency_epoch`` (``float64``, minutes): from the start of
          the epoch that holds ``sleep_onset`` to the first epoch marked
          ``asleep``.
        - ``sleep_efficiency_epoch`` (``float64``, percent): ``TST_epoch`` as
          a share of all the night's epochs, worn or not.
        - ``night_qc_pass`` (bool): ``True`` when no check raised a flag.
        - ``night_qc_flags`` (string): the flags raised, separated by
          commas; empty when there is none.
        - ``prv_rmssd_mean``, ``prv_rmssd_sd``, ``prv_sdnn_mean``,
          ``prv_sdnn_sd`` (``float64``), ``prv_n_windows_valid``,
          ``prv_n_windows_total`` and ``prv_window_length_s`` (nullable
          ``Int64``): the night's pulse rate variability, copied from
          ``nightly`` where it has these columns (the pulse pipeline adds
          them), and otherwise missing.

    Raises
    ------
    ValueError
        If a bound is out of its range, or ``max_tso_duration_min`` is below
        ``min_tso_duration_min``, which is checked before anything is read;
        if ``epochs`` holds more than one ``participant_id`` or more than
        one ``epoch_length_s``, or an ``epoch_length_s`` that does not
        divide a day: the epochs start from midnight while the epoch that
        holds sleep onset is found by counting from 1970, and the two agree
        only on such a length; or if ``epochs`` has no ``wear_flag`` while
        ``nightly`` gives the day windows and ``min_night_valid_hours`` is
        above 0, since the valid hours are counted from it.
    TypeError
        If a bound is not a number.
    pandas.errors.MergeError
        If two nights of ``nightly`` that have a sleep period share a
        ``night_date``, as the last night of one session and the first of
        the next can. It is a subclass of ``ValueError``.
    KeyError
        If ``nightly`` lacks ``night_date``, ``tso_start`` or ``tso_end``,
        or ``epochs`` another column this function reads.

    See Also
    --------
    - ``riseup.preprocessing.sensors.accelerometer.detect_sleep``: find the
      nights this function takes.
    - ``riseup.preprocessing.assert_canonical_intervals``: check a table of
      nights against the canonical schema.
    - ``riseup.preprocessing.write_canonical_tables``: write the nights to
      a dataset folder as its ``intervals`` table.
    - ``riseup.preprocessing.extract_canonical_tables``: run the whole
      chain on one participant's files, including the step that fills
      ``sleep_stage``.

    Notes
    -----
    **The flags.** Three describe the night. ``TSO_TOO_SHORT`` and
    ``TSO_TOO_LONG`` compare the length of the sleep period
    (``tso_duration_min``, or ``wake_time`` minus ``sleep_onset`` when
    ``nightly`` has no such column) with the two bounds; the defaults, 3
    and 12 hours, are the defaults of the pyActigraphy library's filter on
    the duration of a bout (``filter_ts_duration``). They suit a main
    sleep, so a nap would be flagged as too short. ``LOW_COVERAGE``
    compares ``coverage_fraction`` with its bound, whose default of three
    quarters is RISE UP's own choice.

    Two find a night that its recording cut short, and treat the start and
    the end of a recording alike. A recording that starts in the evening, or
    stops once the person is up, does not fail a night by itself.

    - ``TOO_FEW_VALID_HOURS`` counts the night's valid hours: the time in
      the epochs marked worn (``wear_flag`` is ``True``) within the night's
      day, the 24 hours from ``day_window_start``. Time the device was off,
      and time before the recording started or after it stopped, is not
      valid. This is the rule of GGIR, an open-source R package for
      processing accelerometer recordings, with its default of 16 hours
      (``includenightcrit``). The first night of the example below lies in a
      recording that starts at 8 pm, so its day holds exactly 16 hours up to
      the next noon, and it passes. GGIR also counts as not valid the time in
      which the signal was cut off at the sensor's limit, which is not
      counted here.
    - ``SLEEP_AT_RECORDING_EDGE`` is raised when the sleep period starts at
      the recording's first data, or ends at its last: the person was already
      asleep when it began, or still asleep when it stopped, so how long they
      slept is not known. The method smooths the arm's movement over five
      minutes, dates each value at the middle of them, and moves in steps of
      five seconds, so the nearest it can place a sleep period to either edge
      is about two and a half minutes. A period that near, less than 155
      seconds away, is flagged.

    A recording here is the night's session, and sessions that follow one
    another without a break count as one. Where ``nightly`` gives no session,
    or one that ``epochs`` does not hold, it is the participant's whole
    record. Where ``nightly`` lacks ``day_start_timestamp`` or
    ``day_end_timestamp`` neither check runs, and where it lacks only
    ``day_window_start`` the valid hours are counted between those two.

    Five mark values that contradict one another, and point to inputs that
    do not belong together, not to an unusual night:
    ``EFFICIENCY_OUT_OF_RANGE`` (``sleep_efficiency`` outside 0 to 100),
    ``TST_EXCEEDS_TSO`` and ``TST_WASO_EXCEEDS_TSO`` (``TST``, or ``TST``
    plus ``WASO``, more than a minute longer than the sleep period),
    ``NEGATIVE_WASO`` and ``NEGATIVE_LATENCY``. A missing value never
    raises a flag.

    **Reading the two sets of measures.** ``sleep_efficiency`` is the share
    of the sleep period spent asleep, not of the time in bed as the
    clinical measure is, and the sleep period is by construction the
    longest stretch of rest, so it sits close to its maximum. The first set
    counts every scored minute of the sleep period, worn or not.
    The two sets also count slightly different minutes: the epoch that
    holds ``wake_time`` is in ``TST_epoch`` and not in ``TST``, unless the
    person woke exactly as it began, when it is in neither. ``WASO``
    and ``WASO_epoch`` both count the wake between the first and the last
    minute asleep, so on a night worn throughout they differ only where
    that last epoch is asleep.

    Examples
    --------
    The examples read one recording of the ``sessions`` demo dataset, four
    invented people each wearing an Empatica E4 for 41 hours, and the tables
    built from it. Make both first, in a terminal:

    ```bash
    python -m riseup.run.demo --data-root riseup-demo-sessions --kind sessions --participants 4
    python -m riseup.run.e4 --data-root riseup-demo-sessions --sensors accelerometer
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

    The nights come from ``detect_sleep``, as in its own example. It is not
    told which session the signal belongs to, so the example adds the
    ``session_id`` column. The epochs are the minute epochs the command
    stored, which hold ``sleep_stage``. The command looked for sleep in the
    calibrated signal, so its own nights differ by a few seconds from those
    found here in the signal as it was recorded:

    >>> from riseup.preprocessing import read_canonical_tables
    >>> from riseup.preprocessing.sensors.accelerometer import (
    ...     aggregate_sleep_episodes, detect_sleep,
    ... )
    >>> worn = np.ones(len(accel), dtype=bool)
    >>> nightly = detect_sleep(time, accel, worn, fs=hz)["nightly"].assign(session_id="ses-01")
    >>> epochs = read_canonical_tables(
    ...     "riseup-demo-sessions", tables=["epochs"], epoch_length_s=60,
    ...     participant_ids=["sub-demo-001"],
    ... )["epochs"]
    >>> nights = aggregate_sleep_episodes(epochs, nightly)
    >>> nights[["night_date", "sleep_onset", "TST", "WASO", "sleep_efficiency", "night_qc_pass"]]
      night_date         sleep_onset    TST  WASO  sleep_efficiency  night_qc_pass
    0 2025-02-03 2025-02-04 00:14:15  437.0  34.0            92.781           True
    1 2025-02-04 2025-02-04 23:29:05  501.0  21.0            95.429           True

    The measures counted from the epochs, beside them:

    >>> nights[["night_date", "TST_epoch", "WASO_epoch", "coverage_fraction"]]
      night_date  TST_epoch  WASO_epoch  coverage_fraction
    0 2025-02-03      438.0        34.0                1.0
    1 2025-02-04      502.0        21.0                1.0

    A stricter bound flags a night without removing it. The second night's
    sleep period lasts 526 minutes:

    >>> strict = aggregate_sleep_episodes(epochs, nightly, max_tso_duration_min=500)
    >>> strict[["night_date", "night_qc_pass", "night_qc_flags"]]
      night_date  night_qc_pass night_qc_flags
    0 2025-02-03           True
    1 2025-02-04          False   TSO_TOO_LONG
    """
    check_settings(
        min_tso_duration_min=min_tso_duration_min,
        max_tso_duration_min=max_tso_duration_min,
        min_night_coverage_fraction=min_night_coverage_fraction,
        min_night_valid_hours=min_night_valid_hours,
    )
    if epochs["participant_id"].nunique() > 1:
        raise ValueError(
            "aggregate_sleep_episodes operates on a single subject's epochs at a time"
        )
    if epochs["epoch_length_s"].nunique() > 1:
        raise ValueError("aggregate_sleep_episodes requires a single epoch_length_s per call")
    # Only nights that come with their day windows are judged by their valid hours.
    counts_valid_hours = min_night_valid_hours > 0 and {
        "day_start_timestamp", "day_end_timestamp"} <= set(nightly.columns)
    if counts_valid_hours and "wear_flag" not in epochs.columns:
        raise ValueError(
            "epochs has no column 'wear_flag': it says when the device was worn, which the night's valid "
            "hours are counted from. Add it, or pass min_night_valid_hours=0 to leave that check out"
        )
    if not epochs.empty:
        # The epochs start from midnight and the epoch holding sleep onset is
        # found by flooring from 1970: one grid only where the length divides a day.
        from riseup.preprocessing.windowing.dense import epochs_per_day

        epochs_per_day(int(epochs["epoch_length_s"].iloc[0]))

    empty = pd.DataFrame(columns=SLEEP_EPISODE_COLUMNS).astype(SLEEP_EPISODE_DTYPES)

    nightly = nightly.copy()
    # normalize to [ns] -- pd.to_datetime can infer [us] depending on input
    # precision, and merge_asof requires matching dtypes on both join keys
    # (same issue staging.py works around for the same reason).
    nightly["tso_start"] = pd.to_datetime(nightly["tso_start"]).astype("datetime64[ns]")
    nightly["tso_end"] = pd.to_datetime(nightly["tso_end"]).astype("datetime64[ns]")
    nightly = (
        nightly.dropna(subset=["tso_start", "tso_end"])
        .sort_values("tso_start")
        .reset_index(drop=True)
    )

    if epochs.empty or nightly.empty:
        return empty

    participant_id = epochs["participant_id"].iloc[0]
    source = epochs["source"].iloc[0]
    epoch_length_s = int(epochs["epoch_length_s"].iloc[0])

    epochs_sorted = epochs.sort_values("timestamp").reset_index(drop=True)

    # Matched by the epoch's END, to the last night starting before it ends, so
    # the epoch holding sleep onset (it starts before onset) finds its own night
    # rather than the previous one; in_sleep_window then keeps the epochs whose
    # span overlaps that night's window. The length is given with a unit, not as
    # `seconds=`: pandas 2.3's keyword form builds a NumPy timedelta with no unit,
    # which NumPy 2.5 deprecates.
    epoch_spans = epochs_sorted[["timestamp", "sleep_stage"]].assign(
        epoch_end=epochs_sorted["timestamp"] + pd.Timedelta(epoch_length_s, unit="s")
    )
    matched = pd.merge_asof(
        epoch_spans,
        nightly[["night_date", "tso_start", "tso_end"]],
        left_on="epoch_end",
        right_on="tso_start",
        direction="backward",
        allow_exact_matches=False,
    )
    within_window = in_sleep_window(
        matched["timestamp"], matched["tso_start"], matched["tso_end"],
        epoch_length_s=epoch_length_s,
    )
    matched = matched.loc[within_window].copy()

    if matched.empty:
        return empty

    sleep_stage = matched["sleep_stage"]
    matched["is_non_null"] = sleep_stage.notna()
    matched["is_asleep"] = sleep_stage.eq("asleep").fillna(False)
    matched["asleep_timestamp"] = matched["timestamp"].where(matched["is_asleep"])
    # Wake after sleep onset as skdh's `WakeAfterSleepOnset` defines it: the
    # epochs awake strictly between the night's first and last epoch asleep, so
    # neither the latency before the first nor the wake after the last counts.
    # A comparison with the NaT of a night with no epoch asleep is False.
    asleep_by_night = matched.groupby("night_date", sort=False)["asleep_timestamp"]
    matched["is_waso"] = (
        sleep_stage.eq("awake_in_spt").fillna(False)
        & (matched["timestamp"] > asleep_by_night.transform("min"))
        & (matched["timestamp"] < asleep_by_night.transform("max"))
    )

    summary = (
        matched.groupby("night_date", sort=True)
        .agg(
            total_epochs=("timestamp", "size"),
            non_null_epochs=("is_non_null", "sum"),
            asleep_epochs=("is_asleep", "sum"),
            waso_epochs=("is_waso", "sum"),
            first_asleep=("asleep_timestamp", "min"),
        )
        .reset_index()
    )

    # `validate="m:1"`: `nightly` is the concatenation of every session's HDCZA
    # output, and two deployments of one participant sharing a `night_date`
    # would fan this merge out and fail the intervals gate later with a
    # message about uniqueness rather than about the cause. Refused here, where
    # the key is named.
    result = summary.merge(nightly, on="night_date", how="left", validate="m:1")

    # epoch-based aggregation -- diagnostic only (`*_epoch` columns), from
    # staging.py's wear-flag-aware sleep_stage. Wear-flag-null-aware: a
    # non-worn epoch inside the TSO window drops out of the count rather
    # than being treated as sleep or wake.
    result["TST_epoch"] = result["asleep_epochs"] * epoch_length_s / 60.0
    # Undefined, so NaN, on a night with no epoch asleep: there is no sleep
    # onset to count wake after, as skdh's WASO and `sleep_latency_epoch` say.
    result["WASO_epoch"] = (result["waso_epochs"] * epoch_length_s / 60.0).where(
        result["asleep_epochs"] > 0
    )
    result["coverage_fraction"] = result["non_null_epochs"] / result["total_epochs"]
    # From the start of the epoch holding sleep onset, the first epoch in the
    # window, as skdh counts its latency from the minute holding onset: so it
    # is never negative when that epoch is asleep.
    result["sleep_latency_epoch"] = (
        result["first_asleep"] - result["tso_start"].dt.floor(f"{epoch_length_s}s")
    ).dt.total_seconds() / 60.0
    # Denominator is this night's own epoch count, not tso_duration_min:
    # numerator and denominator then share one basis (the epoch grid), so the
    # ratio is bounded by construction, and a non-worn epoch inside the TSO
    # window correctly counts against it -- which is this column's whole
    # purpose, being the only signal that sees non-wear skdh's endpoints
    # cannot.
    total_window_min = result["total_epochs"] * epoch_length_s / 60.0
    result["sleep_efficiency_epoch"] = result["TST_epoch"] / total_window_min * 100.0

    result["sleep_onset"] = result["tso_start"]
    result["wake_time"] = result["tso_end"]
    result["midpoint"] = result["tso_start"] + (result["tso_end"] - result["tso_start"]) / 2

    # canonical: skdh's own per-night endpoints, no recomputation -- see
    # this module's docstring for why these were promoted over the
    # epoch-based alternative.
    result["TST"] = result["total_sleep_time"] if "total_sleep_time" in result else np.nan
    result["WASO"] = (
        result["wake_after_sleep_onset"] if "wake_after_sleep_onset" in result else np.nan
    )
    result["sleep_latency"] = (
        result["sleep_onset_latency"] if "sleep_onset_latency" in result else np.nan
    )
    # skdh's own PercentTimeAsleep, not TST / tso_duration_min -- see this
    # module's docstring for why the latter can exceed 100%.
    result["sleep_efficiency"] = (
        result["percent_time_asleep"] if "percent_time_asleep" in result else np.nan
    )

    # Nocturnal PRV, carried through from `nightly` when a BVP stream supplied
    # it (sensors/bvp/prv.py, via sensors_extraction._process_session) and null
    # otherwise -- the same "present if the source computed it" idiom the four
    # skdh endpoints above use. A cohort with no PPG never has these columns on
    # `nightly`, and null is then the truthful answer rather than a zero that
    # would read as "no variability".
    for column in PRV_COLUMNS:
        result[column] = result[column] if column in result else np.nan

    result["participant_id"] = participant_id
    # Taken from `nightly`, which sensors_extraction._process_session stamps
    # per deployment, rather than reduced from the epochs: a night IS produced
    # by exactly one HDCZA run over one session, so the honest value is already
    # to hand and no agree-or-<NA> reduction is needed. A `nightly` that never
    # went through that path (a vendor source) simply has no column, and <NA>
    # is then the truthful answer.
    if schema.SESSION_COLUMN not in result.columns:
        result[schema.SESSION_COLUMN] = pd.NA
    result["source"] = source

    # Each night against the recording IT belongs to -- its session, merged with
    # any session abutting it (timebase.session_spans) -- never the
    # participant's first and last epoch. Measured against the whole
    # recording, a deployment's last night stopped being at an edge the moment
    # a later deployment existed, and a night cut off by the device coming off
    # passed QC as a real one. A night whose session is not among the epochs'
    # (no session column on `nightly`) keeps the whole-recording span.
    spans = timebase.session_spans(epochs_sorted, epoch_length_s).set_index(
        schema.SESSION_COLUMN
    )
    night_session = result[schema.SESSION_COLUMN].astype("string")
    whole_first = epochs_sorted["timestamp"].min()
    whole_last = epochs_sorted["timestamp"].max()
    span_first = _lookup_span(night_session, spans["span_first"], whole_first)
    span_last = _lookup_span(night_session, spans["span_last"], whole_last)
    epoch_length = pd.Timedelta(epoch_length_s, unit="s")
    recording_start, recording_end = span_first, span_last + epoch_length

    day_start = _optional_datetime(result, "day_start_timestamp")
    day_end = _optional_datetime(result, "day_end_timestamp")
    if day_start is not None and day_end is not None:
        # The recording's first day window opens at its first sample, and its last
        # one closes at its last.
        opens_recording = day_start < span_first + epoch_length
        closes_recording = day_end >= span_last
        if counts_valid_hours:
            result["night_valid_hours"] = _night_valid_hours(
                epochs_sorted, epoch_length,
                day=_night_day(
                    result,
                    # The window as recorded, on the epoch grid: whole epochs at the
                    # recording's edges, and the epoch nearest a boundary inside it
                    # (skdh starts a window at the sample nearest noon).
                    recorded=(
                        recording_start.where(opens_recording, day_start.dt.round(epoch_length)),
                        recording_end.where(closes_recording, day_end.dt.round(epoch_length)),
                    ),
                ),
                recording=(recording_start, recording_end),
            )
        # An epoch's start is only the recording's edge to within an epoch: where
        # a night's window is the first or the last, the sample's own time is it.
        recording_start = day_start.where(opens_recording, recording_start)
        recording_end = day_end.where(closes_recording, recording_end)

    attach_night_qc(
        result,
        epoch_span=(recording_start, recording_end),
        min_tso_duration_min=min_tso_duration_min,
        max_tso_duration_min=max_tso_duration_min,
        min_night_coverage_fraction=min_night_coverage_fraction,
        min_night_valid_hours=min_night_valid_hours,
    )

    return result[SLEEP_EPISODE_COLUMNS].astype(SLEEP_EPISODE_DTYPES)


def _lookup_span(
    night_session: pd.Series, by_session: pd.Series, fallback: pd.Timestamp
) -> pd.Series:
    """Each night's span bound by its session id, ``fallback`` where none matches.

    ``<NA>`` is looked up as the one unnamed session, the reading
    ``timebase.session_spans`` gives it.
    """
    na_value = by_session[by_session.index.isna()]
    named = by_session[by_session.index.notna()]
    values = night_session.map(named)
    if len(na_value):
        values = values.where(night_session.notna(), na_value.iloc[0])
    return values.fillna(fallback).astype("datetime64[ns]")


def _night_day(
    result: pd.DataFrame, *, recorded: tuple[pd.Series, pd.Series]
) -> tuple[pd.Series, pd.Series]:
    """Each night's whole day, ``(start, end)``: the 24 hours from the time its day window opens at.

    ``detect_sleep`` gives that time as ``day_window_start``, whether or not the
    recording held it. A frame without it has only the window as ``recorded``,
    which for one unbroken recording holds the same epochs.
    """
    opens = _optional_datetime(result, "day_window_start")
    if opens is None:
        return recorded
    return opens, opens + pd.Timedelta(DAY_WINDOW_PERIOD_H, "h")


def _night_valid_hours(
    epochs_sorted: pd.DataFrame,
    epoch_length: pd.Timedelta,
    *,
    day: tuple[pd.Series, pd.Series],
    recording: tuple[pd.Series, pd.Series],
) -> np.ndarray:
    """The hours each night's day was recorded and worn, within the night's own recording.

    The worn epochs starting in the day, times the epoch length: the wear time
    ``tables.daily`` judges a calendar day by. Only ``True`` counts as worn. An
    epoch of another recording of the participant, before or after a break, does
    not count, as GGIR counts one recording's.
    """
    start = np.maximum(day[0].to_numpy("datetime64[ns]"), recording[0].to_numpy("datetime64[ns]"))
    end = np.minimum(day[1].to_numpy("datetime64[ns]"), recording[1].to_numpy("datetime64[ns]"))
    worn = epochs_sorted["wear_flag"].fillna(False).to_numpy(dtype=bool)
    n_worn_before = np.concatenate([[0], np.cumsum(worn)])
    timestamps = epochs_sorted["timestamp"].to_numpy("datetime64[ns]")
    first, stop = np.searchsorted(timestamps, start), np.searchsorted(timestamps, end)
    n_worn = np.maximum(n_worn_before[stop] - n_worn_before[first], 0)
    return n_worn * (epoch_length / pd.Timedelta(1, "h"))


def attach_night_qc(
    result: pd.DataFrame,
    *,
    epoch_span: tuple[pd.Timestamp, pd.Timestamp] | tuple[pd.Series, pd.Series],
    min_tso_duration_min: float = DEFAULT_MIN_TSO_DURATION_MIN,
    max_tso_duration_min: float = DEFAULT_MAX_TSO_DURATION_MIN,
    min_night_coverage_fraction: float = DEFAULT_MIN_NIGHT_COVERAGE_FRACTION,
    min_night_valid_hours: float = DEFAULT_MIN_NIGHT_VALID_HOURS,
) -> None:
    """Add ``night_qc_pass``/``night_qc_flags`` to ``result``, in place.

    **Public** because the checks are source-neutral -- they read
    interval-table columns rather than anything ``skdh`` produced -- so a vendor
    path calls this same function rather than growing a second copy of the
    rules.

    **It lives here**, beside its first caller. The schema mapping is not a
    separable function but inline statements in :func:`aggregate_sleep_episodes`,
    interleaved with aggregation that requires ``skdh``'s frame, so there is no
    module to move it to; one source-neutral function beside its first caller
    is cheaper than a module that exists to hold it.

    Modelled on GGIR's per-night ``cleaningcode``: every check that fires
    contributes a named code, and a consumer decides what to exclude. Two
    kinds of check are mixed deliberately:

    - *arithmetic impossibilities* (``EFFICIENCY_OUT_OF_RANGE``,
      ``TST_EXCEEDS_TSO``, ``TST_WASO_EXCEEDS_TSO``, ``NEGATIVE_*``), which
      indicate a basis mismatch or an upstream bug rather than an unusual
      night. These should never fire; if one does, that is a defect report.
      Both TSO comparisons carry ``_QUANTIZATION_TOLERANCE_MIN`` of slack,
      since skdh's integer-minute endpoints and its fractional
      ``tso_duration_min`` are the very pair of different bases that
      produced the >100% sleep efficiency this module now avoids; without
      the tolerance these checks would re-report that same arithmetic as a
      defect on every short night.
    - *implausible-but-possible nights* (``TSO_TOO_SHORT``/``TSO_TOO_LONG``,
      ``LOW_COVERAGE``, ``TOO_FEW_VALID_HOURS``,
      ``SLEEP_AT_RECORDING_EDGE``), which are real data quality signals about
      the recording, not about the code.

    Nothing is clamped and no row is dropped. ``NaN`` inputs never flag:
    ``qc.flag_out_of_range`` treats a missing value as un-checkable rather
    than out of range, so an absent skdh endpoint stays simply absent.

    Parameters
    ----------
    result : pd.DataFrame
        The assembled interval/sleep-episode frame, **mutated in place**. Must
        carry ``TST``, ``WASO``, ``sleep_efficiency``, ``sleep_latency``,
        ``coverage_fraction``, ``sleep_onset`` and ``wake_time``.
        ``tso_duration_min`` is used when present -- it is an ``skdh``
        intermediate, not a ``SLEEP_EPISODE_COLUMNS`` member -- and derived
        from ``wake_time - sleep_onset`` when absent, which is what lets a
        source with no such intermediate call this function unchanged.
        ``night_valid_hours`` is optional, and without it the
        ``TOO_FEW_VALID_HOURS`` check does not run.
        ``day_start_timestamp``/``day_end_timestamp`` are optional too; without
        them (a source whose nights were not found in day windows of a
        recording, as a vendor's) the ``SLEEP_AT_RECORDING_EDGE`` check does
        not run.
    epoch_span : tuple of pd.Timestamp, or tuple of pd.Series
        ``(first, last)``: when the recording these nights came from starts and
        stops, the reference for ``SLEEP_AT_RECORDING_EDGE``. Either one pair of
        scalars for every night, or two Series aligned to ``result``'s index
        giving each night its own recording: :func:`aggregate_sleep_episodes`
        passes the latter, so a night is measured against its session's edges
        (``timebase.session_spans``) and not the participant's.
    min_tso_duration_min, max_tso_duration_min, min_night_coverage_fraction, min_night_valid_hours : float, optional
        Plausibility bounds. Defaults are the module-level ``DEFAULT_*``
        constants; a caller recording them per run should read them from there
        rather than restating the literals.

    Returns
    -------
    None
        ``result`` gains ``night_qc_flags`` (comma-joined codes, ``""`` when
        nothing fired) and ``night_qc_pass``.

    Notes
    -----
    The duration bounds apply to **main sleep only**. On vendor sleep logs
    ``DEFAULT_MIN_TSO_DURATION_MIN = 180`` would flag every nap, so a vendor
    path passes its main sleeps only.
    """
    flags: list[list[str]] = [[] for _ in range(len(result))]

    def _mark(mask, code: str) -> None:
        for i in np.flatnonzero(np.asarray(mask, dtype=bool)):
            flags[i].append(code)

    tso = _tso_duration_min(result)
    tst = result["TST"].to_numpy(dtype=float)
    waso = result["WASO"].to_numpy(dtype=float)

    _mark(
        flag_out_of_range(result["sleep_efficiency"].to_numpy(dtype=float), *SLEEP_EFFICIENCY_BOUNDS),
        FLAG_EFFICIENCY_OUT_OF_RANGE,
    )
    with np.errstate(invalid="ignore"):
        _mark(tst > tso + _QUANTIZATION_TOLERANCE_MIN, FLAG_TST_EXCEEDS_TSO)
        _mark((tst + waso) > tso + _QUANTIZATION_TOLERANCE_MIN, FLAG_TST_WASO_EXCEEDS_TSO)
        _mark(waso < 0, FLAG_NEGATIVE_WASO)
        _mark(result["sleep_latency"].to_numpy(dtype=float) < 0, FLAG_NEGATIVE_LATENCY)
        _mark(tso < min_tso_duration_min, FLAG_TSO_TOO_SHORT)
        _mark(tso > max_tso_duration_min, FLAG_TSO_TOO_LONG)
        _mark(
            result["coverage_fraction"].to_numpy(dtype=float) < min_night_coverage_fraction,
            FLAG_LOW_COVERAGE,
        )

    if "night_valid_hours" in result.columns:
        _mark(
            result["night_valid_hours"].to_numpy(dtype=float) < min_night_valid_hours,
            FLAG_TOO_FEW_VALID_HOURS,
        )

    # Sleep under way at the recording's first data, or at its last: the part
    # outside the recording is missing, so the period's length is not known. Only
    # for nights found in day windows of a recording: a vendor's sleep log says
    # nothing about where its recording stopped.
    if {"day_start_timestamp", "day_end_timestamp"} <= set(result.columns):
        recording_start, recording_end = epoch_span
        reach = SLEEP_EDGE_REACH - _EDGE_ROUNDING
        onset, wake = pd.to_datetime(result["sleep_onset"]), pd.to_datetime(result["wake_time"])
        _mark(
            (onset - recording_start < reach) | (recording_end - wake < reach),
            FLAG_SLEEP_AT_RECORDING_EDGE,
        )

    result["night_qc_flags"] = [",".join(codes) for codes in flags]
    result["night_qc_pass"] = [not codes for codes in flags]


def _tso_duration_min(frame: pd.DataFrame) -> np.ndarray:
    """Sleep-window duration in minutes, measured or derived.

    ``tso_duration_min`` rides in from ``skdh``'s ``nightly`` frame on the
    accelerometer path and is dropped before the table is returned -- it is not
    a ``SLEEP_EPISODE_COLUMNS`` member. A source that has no such intermediate
    still has the interval itself, so the duration is derived from
    ``wake_time - sleep_onset``. Preferring the supplied value keeps the
    accelerometer path byte-identical: skdh's own duration is what its
    endpoints were computed against, and re-deriving it would reintroduce
    exactly the basis mismatch this module documents.
    """
    if "tso_duration_min" in frame.columns:
        return frame["tso_duration_min"].to_numpy(dtype=float)
    span = pd.to_datetime(frame["wake_time"]) - pd.to_datetime(frame["sleep_onset"])
    return (span.dt.total_seconds() / 60.0).to_numpy(dtype=float)


def _optional_datetime(frame: pd.DataFrame, column: str) -> pd.Series | None:
    """``frame[column]`` as datetimes, or ``None`` if the column is absent.

    ``nightly``'s skdh-derived day-window columns are present on every real
    ``sleep_window.detect_sleep`` output but are not part of any schema this
    package owns, so they are treated as optional rather than required.
    """
    if column not in frame.columns:
        return None
    return pd.to_datetime(frame[column])
