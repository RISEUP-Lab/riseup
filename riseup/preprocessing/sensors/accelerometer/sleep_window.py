"""skdh-wrapped HDCZA sleep-period detection. Raw accelerometer signal only.

Wraps ``skdh``'s HDCZA algorithm behind this package's own module interface to detect each night's sleep-period-time (SPT/TSO)
window and, within it, real minute-level Cole-Kripke asleep/awake
classification -- not just the window boundary. Feeds ``staging.py`` for
epoch-level sleep/wake labelling. Does not apply to ``datasets/`` -- AoU's
sleep tables are already Fitbit's proprietary algorithm's output;
re-deriving sleep parameters from AoU data is explicitly disallowed.

Operates on the same calibrated, gap-filled raw signal (``time``, ``accel``,
``temperature``, native ``fs``) that ``calibration.py`` -> ``nonwear.process()``
already produce -- not the epoch grid ``epoching.py`` builds. This module and
``epoching.py`` are two independent branches off the raw signal;
``staging.stage_sleep`` is the join point that combines both.

Two skdh processes are chained, matching how skdh's own HDCZA pipeline uses
them together (day-windowing exists solely to feed ``Sleep``'s ``day_ends``
argument -- no other module in this package needs the generic day-window
concept; ``windowing/classical.py``'s window sweeping is unrelated):

- ``skdh.preprocessing.GetDayWindowIndices(bases=[b], periods=[p])`` -- day
  boundaries as sample-index pairs, keyed by ``(b, p)``.
- ``skdh.sleep.sleep.Sleep(day_window=(b, p),...)`` -- HDCZA total-sleep-
  -opportunity (TSO) detection plus, when ``save_per_minute_results=True``,
  the underlying per-minute Cole-Kripke asleep/awake classification.

``day_window`` is a single shared ``(base, period)`` parameter rather than
independently configurable ``bases``/``periods`` -- ``Sleep``'s own
``day_window`` must exactly equal the key ``GetDayWindowIndices`` produced,
or ``Sleep.predict`` raises; collapsing them into one parameter makes that
mismatch structurally impossible.

**Consecutive day windows meet exactly** (:func:`meet_day_windows`).
``GetDayWindowIndices`` gives each window as ``[start, stop]`` sample indices,
which ``Sleep`` slices as ``[start:stop)``: a window ends where the next one
begins, both at the sample nearest the same clock time (noon, for the default
window). It finds that sample twice, once as the end of one window and once as
the start of the next, each search from its own first guess, and where two
samples lie equally near the clock time (it falls exactly half way between
them) the two searches can settle on different ones: one sample then belongs
to neither window, and an epoch starting at exactly noon to no day window at
all, which ``staging.stage_sleep`` refuses. So each window's end is taken from
the next window's start before ``Sleep`` sees them: the windows then tile the
recording, every sample and every epoch in exactly one. Where the two searches
agree, as they do unless the clock time falls exactly between two samples,
this changes nothing.

Two real API details, confirmed by reading skdh's installed source and running
it against real Axivity data and a synthetic fixture:

- ``Sleep.predict(..., wear=...)`` wants ``(P, 2)`` stop-inclusive bout-index
  pairs of *worn* regions (matching ``DETACH``'s own native output format),
  not the full-length boolean array ``nonwear.process()`` returns --
  converted here via ``nonwear.bool_mask_to_bouts``.
- Called directly (outside a skdh ``Pipeline``), ``Sleep.predict()`` returns
  only a per-night summary dict; the raw index-level TSO boundaries
  (``sleep_idx``) are silently dropped by skdh's own return-handling
  decorator. Not needed: the summary dict's ``"TSO Start Timestamp"``
  (unix seconds, NaN if no rest period found) and ``"TSO Duration"``
  (minutes) are enough to reconstruct real timestamps. The per-minute
  Cole-Kripke predictions themselves are similarly not in that dict --
  read off the ``Sleep`` instance's ``sleep_aux`` attribute after
  ``predict()`` returns, only populated when ``save_per_minute_results=True``.

**Webster's rescoring is ours, not skdh's.** ``Sleep.predict`` scores each day
window with ``compute_sleep_predictions(act_index, sf=0.243)``, whose default
``rescore=True`` applies skdh's own version of Webster's rules -- and that
version is broken (an integer mask used as an index, rule (d) by position, no
rule (e); ``rescoring.py``). ``Sleep`` exposes no ``rescore`` option, so
:func:`detect_sleep` replaces the name ``compute_sleep_predictions`` that
``skdh.sleep.sleep`` imported, for the duration of the one ``predict`` call
(:func:`_webster_rescoring`): skdh's unrescored Cole-Kripke scores, then
``rescoring.webster_rescore``. Every value skdh derives from the scores -- its
endpoints (TST, WASO, latency, percent asleep) and ``sleep_aux["rest
predictions"]`` -- is therefore computed from Webster's rules as Cole et al.
(1992) publish them. The substitution is refused, not skipped, if skdh no
longer calls that name, and checked afterwards: a ``predict`` that scored a
night without calling the replacement raises.

Cole-Kripke (``skdh.sleep.sleep_classification.compute_sleep_predictions``,
``1 = asleep``, ``0 = awake``) is computed by skdh over each *entire* day
window (~1440 minutes), and so is the rescoring, but both are only validated *within* a known
rest/sleep-opportunity period -- skdh's own endpoint metrics only ever slice
``predictions[tso_start:tso_stop]``, never the full-day array, where both
indices are floored to the minute. :func:`detect_sleep`'s ``minute_sleep``
output holds the minutes from ``tso_start - 1`` to ``tso_stop + 1``:
``tso_start`` holds sleep onset, ``tso_stop`` holds ``wake_time``, which
skdh's floor leaves out, and the minute either side can cover most of the
window's first or last epoch in a session's first day window, whose minutes
are offset from the clock (``staging.py``'s docstring). Nothing outside that
range is carried; which
epochs lie *in* the window, and so take a label at all, is decided by
``staging.in_sleep_window`` on the clock, never by this range.

``sleep_aux`` entries only exist for nights with a detected TSO, and
``sleep_aux["day n"]`` is the 0-indexed loop variable skdh uses internally,
while the main results dict's ``"Day N"`` is 1-indexed and includes every
day (NaN-filled when no TSO was found). These two structures are **not**
positionally aligned -- :func:`detect_sleep` joins them via
``sleep_aux["day n"][i] + 1 == nightly["day_n"]``, never row position.

**A third, initially-missed API detail**: ``Sleep`` doesn't only rely on the
external ``wear`` argument -- it *also* runs its own, separate internal
wear estimate from temperature (``internal_wear_temp_thresh=25.0`` degC by
default) and ANDs it into the TSO computation regardless of what the
external ``wear`` array already says (``skdh/sleep/tso.py``:
``tso[temp_nonwear] = False`` unconditionally, wherever a 5-minute rolling
median of temperature falls below the threshold). The threshold is fixed and
calibrated for no device here (an Axivity reports its own device temperature,
not the skin's: ``nonwear.py``'s docstring), and wherever the median dips below
it the gate blanks the night's TSO, however good the external wear estimate
is. Since :func:`detect_sleep` already requires
a real external ``wear`` array (this module's whole reason for taking one),
skdh's own internal, uncalibrated fallback estimate is disabled by default
here (``internal_wear_temp_thresh=0.0``, ``internal_wear_move_thresh=0.0``)
-- overridable via ``sleep_kwargs`` for a dataset where re-enabling it (with
appropriately recalibrated thresholds) makes sense.

Neither ``nightly`` nor ``minute_sleep`` is a canonical ``schema.py`` table
-- both are an internal intermediate representation consumed only by
``staging.py``, so no ``participant_id``/``source`` columns are attached here;
``staging.py`` already carries ``participant_id`` from the epoch table it joins
against.
"""

import contextlib
import threading
import warnings

import numpy as np
import pandas as pd
import skdh.sleep.sleep as _skdh_sleep
from skdh.preprocessing import GetDayWindowIndices
from skdh.sleep.sleep import Sleep
from skdh.sleep.sleep_classification import compute_sleep_predictions

from riseup.preprocessing import timebase
from riseup.preprocessing.sensors.checks import (
    check_keywords,
    check_number,
    check_one_per_sample,
)
from riseup.preprocessing.sensors.accelerometer.nonwear import bool_mask_to_bouts
from riseup.preprocessing.sensors.accelerometer.rescoring import webster_rescore

#: Serialises the substitution :func:`_webster_rescoring` makes in
#: ``skdh.sleep.sleep``'s namespace, and with it **sleep detection across
#: threads**: two threads detecting sleep at once cannot interleave a replace
#: and a restore, so the second waits for the first's whole ``Sleep.predict``.
#: Nothing pays for it today: ``io/batch_run.run_batches`` processes
#: participants one after another in one thread. A runner that wanted sleep
#: detection in parallel would need processes, each with its own copy of
#: ``skdh.sleep.sleep`` (as ``datasets/eplus/materialize`` uses for its index),
#: or skdh exposing ``rescore`` on ``Sleep``; threads would only queue here.
_SUBSTITUTION_LOCK = threading.Lock()


def _webster_predictions(act_index, sf=0.243, rescore=True):
    """skdh's Cole-Kripke scores, rescored by Webster's rules as published.

    The stand-in for ``compute_sleep_predictions`` inside ``Sleep.predict``,
    with the same signature: skdh's kernel and scale factor, with its own
    rescoring off, then ``rescoring.webster_rescore``.
    """
    predictions = compute_sleep_predictions(act_index, sf=sf, rescore=False)
    return webster_rescore(predictions) if rescore else predictions


@contextlib.contextmanager
def _webster_rescoring():
    """Make ``skdh.sleep.sleep.Sleep`` rescore with Webster's rules, inside the block.

    Yields a one-element list counting the calls the replacement received, so
    the caller can check skdh did score through it.

    Raises
    ------
    RuntimeError
        If ``skdh.sleep.sleep`` no longer holds skdh's
        ``compute_sleep_predictions`` under that name: the substitution could not
        reach the scores, and skdh's own rescoring would run in its place.
    """
    with _SUBSTITUTION_LOCK:
        if getattr(_skdh_sleep, "compute_sleep_predictions", None) is not compute_sleep_predictions:
            raise RuntimeError(
                "skdh.sleep.sleep no longer calls skdh.sleep.sleep_classification."
                "compute_sleep_predictions by that name, so Webster's rescoring cannot be "
                "substituted for skdh's own: check the installed skdh against sleep_window.py")
        calls = [0]

        def counted(act_index, sf=0.243, rescore=True):
            calls[0] += 1
            return _webster_predictions(act_index, sf=sf, rescore=rescore)

        _skdh_sleep.compute_sleep_predictions = counted
        try:
            yield calls
        finally:
            _skdh_sleep.compute_sleep_predictions = compute_sleep_predictions

_NIGHTLY_RENAME = {
    "Day N": "day_n",
    "Date": "night_date",
}

#: The only ``day_window`` period this package can stage. skdh accepts 1 to 24
#: hours, but a shorter window leaves part of every day outside all windows, and
#: ``staging.stage_sleep`` refuses an epoch no nightly window covers.
DAY_WINDOW_PERIOD_H: int = 24

#: The one notice :func:`detect_sleep` silences, and only around skdh's day
#: windowing: NumPy's deprecation of the generic ``timedelta64`` unit (NumPy 2.5),
#: as raised inside ``skdh.preprocessing.window_days.GetDayWindowIndices.window_days``.
#: That function steps each window edge by ``pandas.DateOffset(days=1)``. The edge
#: keeps the first sample's sub-microsecond part, which a time in float unix seconds
#: nearly always has, and pandas 2.3 adds that part back through
#: ``Timedelta(nanoseconds=...)``, whose keyword form builds a ``timedelta64`` with no
#: unit (pandas 3 gives it one). Dropping the part from the time passed to skdh could
#: move a window edge by a sample, so the notice is filtered instead. Python credits
#: it to skdh's module, the nearest frame that is not compiled, so ``module`` names
#: that one. A filter hides only a warning: once NumPy makes this an error, the call
#: raises.
DAY_WINDOW_DEPRECATION: dict = {
    "message": r"The 'generic' unit for NumPy timedelta is deprecated",
    "category": DeprecationWarning,
    "module": r"skdh\.preprocessing\.window_days\Z",
}


#: The words :func:`check_day_window` names the window's start hour and its period with, which a command replaces
#: with its option (``riseup.run._entry.option_refusal``).
DAY_WINDOW_BASE_WORDS: str = "the sleep-search window's start hour"
DAY_WINDOW_PERIOD_WORDS: str = "the sleep-search window's period"


def check_day_window(day_window: tuple[int, int]) -> None:
    """Refuse a ``(base, period)`` sleep-search window the pipeline cannot stage.

    Called by :func:`detect_sleep`, and by the build runners before any signal
    is read, so a window that would fail every participant fails once, up front.

    Raises
    ------
    ValueError
        The base is not an hour of the day (0 to 23), or the period is not
        :data:`DAY_WINDOW_PERIOD_H`.
    """
    base, period = day_window
    if not 0 <= base <= 23:
        raise ValueError(f"{DAY_WINDOW_BASE_WORDS} must be 0 to 23, got {base}")
    if period != DAY_WINDOW_PERIOD_H:
        raise ValueError(
            f"{DAY_WINDOW_PERIOD_WORDS} must be {DAY_WINDOW_PERIOD_H} hours, got {period}: a "
            "shorter window leaves part of every day outside all windows, and sleep staging refuses "
            "an epoch no window covers")



#: The settings of ``skdh.sleep.Sleep`` that :func:`detect_sleep` sets itself, so
#: ``sleep_kwargs`` may not hold them: the one ``day_window`` must reach both of
#: skdh's processes, and the per-minute scores are what the epochs are staged from.
_SLEEP_SET_HERE: tuple[str, ...] = ("day_window", "save_per_minute_results")


def check_settings(
    *,
    fs: float | None = None,
    day_window: tuple[int, int] = (12, 24),
    sleep_kwargs: dict | None = None,
) -> None:
    """Refuse a setting :func:`detect_sleep` cannot use, before any signal is read.

    The parameters are :func:`detect_sleep`'s, with its defaults.

    Raises
    ------
    ValueError
        If ``fs`` is given and is not a finite number above 0; if
        ``day_window`` is refused by :func:`check_day_window`.
    TypeError
        If ``fs`` is not a number; if ``sleep_kwargs`` is not a dict, or holds
        ``day_window``, ``save_per_minute_results`` or a name
        ``skdh.sleep.Sleep`` does not take.
    """
    if fs is not None:
        check_number("fs", fs, above=0)
    check_day_window(day_window)
    check_keywords("sleep_kwargs", sleep_kwargs, Sleep, reserved=_SLEEP_SET_HERE)


def meet_day_windows(windows: np.ndarray) -> np.ndarray:
    """Consecutive day windows made to meet: each ends at the sample the next one starts at.

    Parameters
    ----------
    windows : numpy.ndarray
        ``(K, 2)`` ``[start, stop]`` sample indices of consecutive day windows,
        as ``GetDayWindowIndices`` gives them for one ``(base, period)`` with a
        24-hour period (:data:`DAY_WINDOW_PERIOD_H`), so that every window ends
        at the clock time the next one starts at.

    Returns
    -------
    numpy.ndarray
        A copy, with every ``stop`` but the last replaced by the next window's
        ``start``. The windows' starts, and the last window's end, are kept.
        The module docstring says why.
    """
    met = np.array(windows, copy=True)
    if len(met) > 1:
        met[:-1, 1] = met[1:, 0]
    return met


def _snake_case(name: str) -> str:
    return name.strip().lower().replace(" ", "_")


def _whole_microseconds(seconds) -> np.ndarray:
    """Seconds as ``timedelta64[ns]``, rounded to the microsecond; ``NaT`` where missing."""
    values = pd.Series(seconds, dtype="float64").to_numpy()
    micro = np.full(len(values), np.timedelta64("NaT", "us"))
    known = np.isfinite(values)
    micro[known] = np.rint(values[known] * 1e6).astype("int64").astype("timedelta64[us]")
    return micro.astype("timedelta64[ns]")


def _build_nightly(sleep_results: dict, *, first_sample: np.datetime64, base_hour: int) -> pd.DataFrame:
    """skdh's per-day results as the ``nightly`` table.

    ``tso_start`` and ``tso_end`` are computed in whole nanoseconds from
    ``first_sample``, the recording's first time. skdh gives the start in unix
    seconds, a float that holds a present-day time only to about 0.2
    microseconds, so read as it is it carries stray nanoseconds. Its offset from
    the first sample is exact to the same 0.2 microseconds and is a whole number
    of steps of the clock skdh searches (0.05 s at its 20 Hz), so rounding the
    offset to the microsecond gives the step itself; the length of the period
    is a whole number of the same steps, and is rounded alike.
    """
    # "TSO Start"/"TSO Start Timestamp"/"TSO Duration" are handled explicitly
    # below (proper datetime dtype, clean names) rather than passed through
    # the generic snake_case rename -- dropped here to avoid duplicate columns.
    raw = {
        k: v
        for k, v in sleep_results.items()
        if k not in ("TSO Start", "TSO Start Timestamp", "TSO Duration")
    }
    nightly = pd.DataFrame(raw)
    nightly = nightly.rename(
        columns={
            **_NIGHTLY_RENAME,
            **{c: _snake_case(c) for c in nightly.columns if c not in _NIGHTLY_RENAME},
        }
    )

    first_sample = np.datetime64(first_sample, "ns")
    start_s = pd.Series(sleep_results["TSO Start Timestamp"], dtype="float64")
    first_s = float(timebase.to_unix_seconds(np.array([first_sample]))[0])
    nightly["tso_duration_min"] = pd.Series(sleep_results["TSO Duration"], dtype="float64")
    nightly["tso_start"] = first_sample + _whole_microseconds(start_s - first_s)
    nightly["tso_end"] = nightly["tso_start"] + _whole_microseconds(nightly["tso_duration_min"] * 60)
    nightly["night_date"] = pd.to_datetime(nightly["night_date"])
    nightly["day_window_start"] = (
        nightly["night_date"] + pd.Timedelta(int(base_hour), "h")
    ).astype("datetime64[ns]")
    return nightly


#: Minutes carried past skdh's floored window end ``tso_stop``: ``tso_stop``
#: itself (it holds ``wake_time``) and the one after it; and before
#: ``tso_start``, the one minute that can cover most of the epoch holding sleep
#: onset in an offset first day window (module docstring).
_MINUTES_PAST_TSO_STOP: int = 2
_MINUTES_BEFORE_TSO_START: int = 1


def _build_minute_sleep(sleep_proc: Sleep) -> pd.DataFrame:
    aux = sleep_proc.sleep_aux
    if aux is None or len(aux["day n"]) == 0:
        return pd.DataFrame(
            {
                "day_n": pd.Series(dtype="int64"),
                "timestamp": pd.Series(dtype="datetime64[ns]"),
                "asleep": pd.Series(dtype="bool"),
            }
        )

    rows = []
    for start_dt, day_n_0indexed, predictions, tso_idx in zip(
        aux["start time"], aux["day n"], aux["rest predictions"], aux["tso indices"]
    ):
        day_n = day_n_0indexed + 1  # sleep_aux is 0-indexed, nightly is 1-indexed
        tso_start, tso_stop = tso_idx
        # Cole-Kripke scored the whole day window, so the minutes past skdh's
        # floored end have predictions; capped at the window's last minute.
        first = max(tso_start - _MINUTES_BEFORE_TSO_START, 0)
        stop = min(tso_stop + _MINUTES_PAST_TSO_STOP, len(predictions))
        asleep = np.asarray(predictions[first:stop]) == 1
        # The exact start of each skdh minute: the window's first sample plus
        # i minutes. staging.stage_sleep rounds it to the clock minute.
        timestamps = pd.Timestamp(start_dt) + pd.to_timedelta(
            np.arange(first, stop), unit="m"
        )
        rows.append(
            pd.DataFrame({"day_n": day_n, "timestamp": timestamps, "asleep": asleep})
        )

    return pd.concat(rows, ignore_index=True)


def _warn_of_holes(time, fs: float | None) -> None:
    """Warn when the times have a hole, which skdh scores like recorded signal.

    A hole is where ``timebase.find_breaks``, at its default tolerance, finds
    one: more than 1.5 sampling intervals between two samples, the rule by which
    skdh's own gap filling (``FillGaps``) finds them.
    """
    if fs is None:
        try:
            fs = timebase.infer_sampling_rate(time, label="detect_sleep")
        except ValueError:
            return  # fewer than two samples, or times that do not increase: no rate to judge by
    breaks = timebase.find_breaks(time, fs=fs)
    if len(breaks["index"]):
        warnings.warn(
            f"time has {len(breaks['index'])} hole(s) longer than "
            f"{timebase.BREAK_TOLERANCE_INTERVALS:g} sampling intervals, the longest "
            f"{breaks['gap_s'].max():.1f} s. scikit-digital-health counts time in samples and "
            "scores a hole like the signal around it, so a night a hole touches cannot be "
            "trusted. RISE UP's own pipeline fills each hole with samples marked as not worn "
            "before this step.",
            UserWarning,
            stacklevel=3,
        )


def detect_sleep(
    time,
    accel: np.ndarray,
    wear: np.ndarray,
    *,
    temperature: np.ndarray | None = None,
    fs: float | None = None,
    day_window: tuple[int, int] = (12, 24),
    sleep_kwargs: dict | None = None,
) -> dict[str, pd.DataFrame]:
    """Find each night's sleep period and score its minutes asleep or awake.

    Sleep is read from the signal in two stages. First comes the night's
    *sleep period*: the long stretch in which the person lay down to sleep.
    It is found with HDCZA (van Hees et al. 2018), which needs no sleep
    diary. The recording is cut into 24-hour *day windows* (noon to noon by
    default), and in each one HDCZA follows the angle of the arm, calls the
    stretches of at least half an hour in which that angle hardly changes
    rest, joins rests less than an hour apart, and takes the longest as the
    sleep period. Then each minute is scored asleep or awake with the
    Cole–Kripke algorithm (Cole et al. 1992), and the scores are corrected
    with Webster's rescoring rules (Webster et al. 1982), which turn short
    stretches of sleep after or between long stretches of wake back to
    wake.

    Both stages are run by scikit-digital-health (``skdh.sleep.Sleep``) with
    its own settings, except for the three departures given under Notes.
    Use the function on one *session* (one deployment of a device on a
    participant) of calibrated signal, with a record of when the device was
    worn (``wear``). It returns two tables: the nights, with each one's
    sleep period and summary measures, and the scored minutes.
    ``riseup.preprocessing.sensors.accelerometer.aggregate_sleep_episodes``
    turns the nights into rows of the ``intervals`` table, once the scored
    minutes have been written to the epochs (see Returns).

    Parameters
    ----------
    time : array-like of datetime64
        The time of each sample, as times without a time zone, in the
        wearer's local time: the day windows follow this clock. Times that
        carry a time zone are refused. The samples must be evenly spaced,
        with no hole in the times and no ``NaN`` in ``accel``, because the
        methods count time in samples. A hole is warned of, not refused;
        ``NaN`` is not checked (see Notes).
    accel : numpy.ndarray of shape (N, 3)
        The acceleration along the three axes, in *g*, one row per value of
        ``time``.
    wear : numpy.ndarray of bool, shape (N,)
        Whether the device was worn at each sample. Rest is detected in worn
        time only; a stretch not worn that lasts less than an hour between
        two rests is joined to them, as a stretch of movement would be. In
        RISE UP's own pipeline this mask comes from the non-wear step, which
        also fills the gaps of a recording with samples marked as not worn.
        Where you have no such mask, an array of ``True`` counts every
        sample as worn. One value per sample.
    temperature : numpy.ndarray of shape (N,), optional
        The temperature channel, in °C, one value per sample. The library
        uses it only in its own wear check, which this function switches
        off (see Notes), so with the default settings it changes nothing.
    fs : float, optional
        The sampling rate, in samples per second, above 0. By default it is
        worked out from ``time``.
    day_window : tuple of int, default (12, 24)
        The hour of the day at which each day window starts, from 0 to 23,
        and the window's length in hours, which must be 24. The default
        looks for one sleep period between each noon and the next. For
        people who sleep in the daytime the library suggests windows from
        midnight, ``(0, 24)``.
    sleep_kwargs : dict, optional
        Other settings of ``skdh.sleep.Sleep``, by name. Among them:
        ``min_rest_block`` (30, the shortest rest in minutes),
        ``max_activity_break`` (60, the longest break in minutes between
        rests that are joined), ``tso_perc``, ``tso_factor``,
        ``tso_min_thresh`` and ``tso_max_thresh`` (10, 15, 0.1 and 1: the
        arm angle counts as hardly changing below 15 times the 10th
        percentile of its changes in that day window, kept between 0.1 and
        1 degree), and ``min_day_hours`` (6, the shortest day window that is
        examined). It may also set ``internal_wear_temp_thresh`` and
        ``internal_wear_move_thresh``, which this function sets to 0 (see
        Notes). It must not hold ``day_window`` or
        ``save_per_minute_results``, which this function sets itself, nor
        a name the library does not take; either is refused before any
        work is done.

    Returns
    -------
    dict of str to pandas.DataFrame
        Two tables.

        ``"nightly"`` has one row per day window of at least 6 hours
        (``min_day_hours``). A shorter window, as the first and the last of
        a recording often are, has no row; with no window long enough, the
        table has its columns and no rows. Seven columns describe the day
        window:

        - ``day_n`` (``int64``): the number of the day window in the
          recording, from 1; a window with no row is still counted.
        - ``night_date`` (``datetime64[ns]``): the date of the clock time
          that opens the day window (noon, by default), even where the
          recording begins after it. With noon-to-noon windows, a sleep that
          begins at 00:30 on a Tuesday belongs to Monday's night.
        - ``day_window_start`` (``datetime64[ns]``): that clock time itself,
          noon of ``night_date`` by default. The 24 hours from it are the
          night's whole day, recorded or not.
        - ``day_start_timestamp``, ``day_end_timestamp`` (text, as
          ``2025-02-04 12:00:00.000000``): when the day window starts and
          ends in the recording, which may begin after ``day_window_start``
          and stop before the 24 hours are over.
        - ``total_minutes``, ``wear_minutes`` (``float64``): the length of
          the day window, and how much of it ``wear`` marks as worn.

        The others describe the sleep period, and are missing in a row
        whose day window has none:

        - ``tso_start``, ``tso_end`` (``datetime64[ns]``) and
          ``tso_duration_min`` (``float64``): the start, end and length in
          minutes of the sleep period, which the library calls the *total
          sleep opportunity* (TSO). ``tso_end`` is ``tso_start`` plus the
          length, and is the moment of waking: the sleep period runs up to
          it and does not include it.
        - ``total_sleep_time``: the minutes scored asleep in the sleep
          period.
        - ``percent_time_asleep`` (``float64``): those minutes as a
          percentage of the sleep period's minutes.
        - ``sleep_onset_latency``: the minutes from the start of the sleep
          period to the first minute asleep.
        - ``wake_after_sleep_onset``: the minutes scored awake between the
          first and the last minute asleep.
        - ``number_of_wake_bouts``: the number of times sleep gave way to
          wake in the sleep period, less one for the final waking, and never
          below 0.
        - ten measures of how fragmented the sleep was (``float64``). The
          library computes them from the lengths of the runs of sleep and
          of the runs of wake in the sleep period, after Di et al. (2017),
          once for each of the two: ``average_sleep_duration`` and
          ``average_wake_duration``, the mean length of a run in minutes;
          ``sleep_wake_transition_probability`` and
          ``wake_sleep_transition_probability``, one divided by that mean;
          ``sleep_gini_index`` and ``wake_gini_index``, near 0 where the
          runs are equally long and near 1 where a few long runs hold most
          of the time; ``sleep_average_hazard`` and
          ``wake_average_hazard``, higher where runs end more often; and
          ``sleep_power_law_distribution`` and
          ``wake_power_law_distribution``, the exponent of a power law over
          the run lengths, larger where more of the time is in short runs.
          The library's documentation gives each formula
          (``skdh.sleep.endpoints``).

        The measures are counted over the scored minutes from the one that
        holds ``tso_start`` up to, and not including, the one that holds
        ``tso_end``, worn or not. The four counts (``total_sleep_time``,
        ``sleep_onset_latency``, ``wake_after_sleep_onset`` and
        ``number_of_wake_bouts``) are ``int64`` when every row has a sleep
        period and ``float64`` otherwise.

        ``"minute_sleep"`` has one row per scored minute around each sleep
        period, from the minute before the one that holds ``tso_start`` to
        the minute after the one that holds ``tso_end``. It is empty when
        no night has a sleep period. Its columns:

        - ``day_n`` (``int64``): the night, as in ``"nightly"``.
        - ``timestamp`` (``datetime64[ns]``): the start of the minute.
          Minutes are counted from the first sample of the day window, so
          in a recording's first window they need not start on a whole
          minute of the clock.
        - ``asleep`` (bool): the score, after Webster's rescoring.

        RISE UP's own pipeline writes these minutes to the epochs, as each
        epoch's ``sleep_stage``, which ``aggregate_sleep_episodes`` then
        reads. No public function does that on its own:
        ``riseup.preprocessing.extract_canonical_tables`` runs the whole
        chain.

    Raises
    ------
    ValueError
        If ``day_window`` starts at an hour outside 0 to 23, or its length
        is not 24; if ``fs`` is given and is not a finite number above 0;
        if ``time`` carries a time zone; if ``accel`` does not have one row
        of three values per value of ``time``, or ``wear`` or
        ``temperature`` one value. Each is checked before any work is done.
    TypeError
        If ``fs`` is not a number; if ``sleep_kwargs`` is not a dict, or
        holds ``day_window``, ``save_per_minute_results`` or a name
        ``skdh.sleep.Sleep`` does not take, which the message lists.
    RuntimeError
        If the installed scikit-digital-health does not score sleep through
        the function that this step replaces to apply Webster's rules.
        RISE UP requires the version of the library it was written for, with
        which this does not happen.

    Warns
    -----
    UserWarning
        When ``time`` has a hole: two samples more than 1.5 sampling
        intervals apart. The message gives how many and the longest, in
        seconds. The nights are still found (see Notes).

    See Also
    --------
    - ``riseup.preprocessing.sensors.accelerometer.aggregate_sleep_episodes``:
      turn ``"nightly"`` into the rows of the ``intervals`` table.
    - ``riseup.preprocessing.sensors.accelerometer.epoch_raw_signal``: the
      other step that reads the same signal, for movement.
    - ``riseup.preprocessing.sensors.accelerometer.calibrate``: the step
      that should come before.
    - ``riseup.preprocessing.extract_canonical_tables``: run the whole
      chain on one participant's files, including the steps that have no
      function of their own (detecting non-wear, filling gaps and marking
      each epoch's sleep stage).

    Notes
    -----
    Three things differ from scikit-digital-health's own behaviour:

    - The library's sleep detection runs two wear checks of its own, on
      temperature (below 25 °C) and on movement (below 0.001 *g*), and
      applies them whatever ``wear`` says. Both are switched off here,
      because ``wear`` has already decided when the device was worn and one
      decision is used throughout. ``sleep_kwargs`` can switch them back
      on.
    - Webster's rescoring is done by RISE UP's own code, in place of the
      library's own rescoring. It applies the five rules as published and,
      where the paper leaves a choice, does as the pyActigraphy library
      does: every rule reads the scores as they were before any rescoring;
      a rule that rescores the first 1, 3 or 4 minutes of sleep after a
      long wake acts only on a run of sleep at least that long; and a run
      of sleep at the start of a day window, which has no scored wake
      before it, is left alone. The library's summary measures are
      computed from these scores.
    - Each day window is made to end at the sample where the next one
      starts, so that no sample falls between two windows.

    The Cole–Kripke algorithm was published for activity counts.
    scikit-digital-health applies it to its own *activity index*, which it
    bases on that of Bai et al. (2016). After a 0.25 Hz high-pass filter,
    the library takes the variance across the three axes' values at each
    sample, averages it over the minute and takes the square root. (Bai et
    al. take the variance of each axis over time.)

    The library works on a copy of the signal resampled to 20 Hz (a signal
    already at 20 Hz is used as it is). It looks for the sleep period in
    steps of 5 seconds counted from the first sample of the day window, so
    a sleep period starts and ends on such a step.

    A signal with a hole in its times, or with ``NaN`` rows, is not
    refused, and gives nights that cannot be trusted; a hole is warned of
    (two samples more than 1.5 sampling intervals apart, the rule by which
    the library's own gap filling finds one). Where the sampling
    rate is not a whole multiple of 20 Hz, the library bridges a hole with
    a straight line, which it reads as rest and scores as sleep: in the
    demo recording, at 32 Hz, a three-hour hole in the first evening
    became the start of the night. Where it is a multiple, the samples on
    the two sides of the hole are run together, and the times after it can
    shift by seconds. With ``NaN`` rows, no day window of the demo
    recording had a sleep period. RISE UP's own pipeline fills each gap
    with samples marked as not worn before this step, in its non-wear
    step, which has no public function of its own:
    ``riseup.preprocessing.extract_canonical_tables`` runs the whole chain.

    The minutes are scored for the whole day window, but only those around
    the sleep period are returned. Two calls of this function cannot run at
    the same moment in two threads of one program: the second waits for the
    first.

    References
    ----------
    van Hees VT, Sabia S, Jones SE, Wood AR, Anderson KN, Kivimäki M,
    Frayling TM, Pack AI, Bucan M, Trenell MI, Mazzotti DR, Gehrman PR,
    Singh-Manoux BA, Weedon MN (2018). Estimating sleep parameters using an
    accelerometer without sleep diary. *Sci Rep* 8:12975.
    doi:10.1038/s41598-018-31266-z.

    Cole RJ, Kripke DF, Gruen W, Mullaney DJ, Gillin JC (1992). Automatic
    sleep/wake identification from wrist activity. *Sleep* 15(5):461–469.
    doi:10.1093/sleep/15.5.461.

    Webster JB, Kripke DF, Messin S, Mullaney DJ, Wyborney G (1982). An
    activity-based sleep monitor system for ambulatory use. *Sleep*
    5(4):389–399. doi:10.1093/sleep/5.4.389.

    Bai J, Di C, Xiao L, Evenson KR, LaCroix AZ, Crainiceanu CM, Buchner DM
    (2016). An activity index for raw accelerometry data and its comparison
    with other activity metrics. *PLoS ONE* 11(8):e0160644.
    doi:10.1371/journal.pone.0160644.

    Di J, Leroux A, Urbanek J, Varadhan R, Spira AP, Schrack J, Zipunnikov
    V (2017). Patterns of sedentary and active time accumulation are
    associated with mortality in US adults: the NHANES study. *bioRxiv*
    182337. doi:10.1101/182337.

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

    The examples take the signal as it was read and count every sample as
    worn; a full run calibrates the signal and detects non-wear first. The
    recording runs from 8 pm on 3 February to 1 pm on 5 February, so it has
    two day windows of at least 6 hours, and a night in each:

    >>> from riseup.preprocessing.sensors.accelerometer import detect_sleep
    >>> worn = np.ones(len(accel), dtype=bool)
    >>> sleep = detect_sleep(time, accel, worn, fs=hz)
    >>> sorted(sleep)
    ['minute_sleep', 'nightly']
    >>> nightly = sleep["nightly"]
    >>> nightly[["night_date", "tso_start", "tso_duration_min", "total_sleep_time"]].round(1)
      night_date           tso_start  tso_duration_min  total_sleep_time
    0 2025-02-03 2025-02-04 00:14:15             470.9               437
    1 2025-02-04 2025-02-04 23:29:05             525.8               501

    The scored minutes of each night, which start one minute before the
    sleep period and end one minute after it, and how many were asleep:

    >>> sleep["minute_sleep"].head(3)
       day_n           timestamp  asleep
    0      1 2025-02-04 00:13:00    True
    1      1 2025-02-04 00:14:00    True
    2      1 2025-02-04 00:15:00    True
    >>> sleep["minute_sleep"].groupby("day_n")["asleep"].agg(["size", "sum"])
           size  sum
    day_n
    1       474  440
    2       528  503

    Where the device was not worn there is no sleep period. Mark the first
    16 hours, the whole first day window, as not worn:

    >>> worn[: int(16 * 3600 * hz)] = False
    >>> unworn = detect_sleep(time, accel, worn, fs=hz)["nightly"]
    >>> unworn[["night_date", "wear_minutes", "tso_start", "total_sleep_time"]]
      night_date  wear_minutes           tso_start  total_sleep_time
    0 2025-02-03           0.0                 NaT               NaN
    1 2025-02-04        1440.0 2025-02-04 23:29:05             501.0
    """
    # `time` is the continuous, gap-filled series `nonwear.process` produces, and
    # `wear` its `wear_flag`. The one `day_window` goes to both
    # `GetDayWindowIndices` and `Sleep`, which must agree (module docstring).
    check_settings(fs=fs, day_window=day_window, sleep_kwargs=sleep_kwargs)
    timebase.check_naive_times(time, name="time")
    check_one_per_sample(len(time), accel=accel, wear=wear, temperature=temperature)
    _warn_of_holes(time, fs)
    unix_time = timebase.to_unix_seconds(time)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", **DAY_WINDOW_DEPRECATION)
        day_ends = GetDayWindowIndices(
            bases=[day_window[0]], periods=[day_window[1]]
        ).predict(time=unix_time, fs=fs)["day_ends"]
    # Each window ends where the next begins, at the same sample (module docstring).
    day_ends = {key: meet_day_windows(windows) for key, windows in day_ends.items()}

    wear_bouts = bool_mask_to_bouts(wear)

    # skdh's own internal wear proxy (temperature/movement based) defaults to
    # ON and ANDs itself into the TSO computation regardless of the external
    # `wear` array above -- disabled by default since we already supply a
    # real external wear estimate; see this module's docstring.
    sleep_defaults = {"internal_wear_temp_thresh": 0.0, "internal_wear_move_thresh": 0.0}
    sleep_proc = Sleep(
        day_window=day_window,
        save_per_minute_results=True,
        **{**sleep_defaults, **(sleep_kwargs or {})},
    )
    with _webster_rescoring() as calls:
        sleep_results = sleep_proc.predict(
            time=unix_time,
            accel=accel,
            temperature=temperature,
            fs=fs,
            wear=wear_bouts,
            day_ends=day_ends,
        )
    # skdh scores exactly the day windows in which it found a TSO, and stores
    # each in sleep_aux: one call per stored night, or skdh scored elsewhere.
    # Checked only on skdh's own class (the tests substitute a stand-in).
    if isinstance(sleep_proc, _skdh_sleep.Sleep) and sleep_proc.sleep_aux is not None:
        n_nights = len(sleep_proc.sleep_aux["day n"])
        if calls[0] != n_nights:
            raise RuntimeError(
                f"skdh scored {n_nights} night(s) but the Webster rescoring was called "
                f"{calls[0]} time(s): skdh no longer scores through compute_sleep_predictions, "
                "and its own rescoring may have run (sleep_window._webster_rescoring)")

    nightly = _build_nightly(
        sleep_results,
        first_sample=np.asarray(time[:1], dtype="datetime64[ns]")[0],
        base_hour=day_window[0],
    )
    minute_sleep = _build_minute_sleep(sleep_proc)

    return {"nightly": nightly, "minute_sleep": minute_sleep}
