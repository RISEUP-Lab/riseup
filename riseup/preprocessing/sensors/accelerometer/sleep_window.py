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

Validated end to end, with ``staging.py``, on real Axivity recordings.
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
        raise ValueError(f"the sleep-search window's start hour must be 0 to 23, got {base}")
    if period != DAY_WINDOW_PERIOD_H:
        raise ValueError(
            f"the sleep-search window's period must be {DAY_WINDOW_PERIOD_H} hours, got {period}: a "
            "shorter window leaves part of every day outside all windows, and sleep staging refuses "
            "an epoch no window covers")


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


def _build_nightly(sleep_results: dict) -> pd.DataFrame:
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

    nightly["tso_start"] = pd.to_datetime(sleep_results["TSO Start Timestamp"], unit="s")
    nightly["tso_duration_min"] = pd.Series(sleep_results["TSO Duration"], dtype="float64")
    nightly["tso_end"] = nightly["tso_start"] + pd.to_timedelta(
        nightly["tso_duration_min"], unit="min"
    )
    nightly["night_date"] = pd.to_datetime(nightly["night_date"])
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
    """Detect nightly sleep-opportunity windows and per-minute sleep/wake state.

    Parameters
    ----------
    time : array-like of datetime64
        Naive local timestamps, one per sample -- the continuous,
        gap-filled series ``nonwear.process()`` produces.
    accel : numpy.ndarray
        ``(N, 3)`` array of calibrated accelerations in units of ``g``.
    wear : numpy.ndarray
        ``(N,)`` boolean wear mask aligned to ``time``, e.g.
        ``nonwear.process()``'s ``wear_flag`` output.
    temperature : numpy.ndarray, optional
        ``(N,)`` array of temperature in degC, if available.
    fs : float, optional
        Sampling frequency in Hz. If not provided, computed from ``time``.
    day_window : tuple of int, optional
        ``(base, period)`` hours defining a "day" for HDCZA, e.g. ``(12,
        24)`` for noon-to-noon. Passed to both ``GetDayWindowIndices`` and
        ``Sleep`` -- see this module's docstring for why they must match.
        Default ``(12, 24)``, skdh's own default.
    sleep_kwargs : dict, optional
        Extra keyword arguments passed through verbatim to
        ``skdh.sleep.sleep.Sleep`` (e.g. ``min_rest_block``,
        ``tso_min_thresh``) -- see its docstring. Overrides this function's
        own defaults for ``internal_wear_temp_thresh``/
        ``internal_wear_move_thresh`` (both ``0.0`` -- see this module's
        docstring) if supplied. ``day_window`` and
        ``save_per_minute_results`` are always set by this function and
        must not be included here.

    Returns
    -------
    dict[str, pd.DataFrame]
        ``"nightly"``: one row per day in the recording, with ``day_n``,
        ``night_date``, ``tso_start``, ``tso_end``, ``tso_duration_min``
        (all ``NaT``/``NaN`` if no TSO was detected that night), plus
        skdh's other per-night endpoint metrics (total sleep time, wake
        after sleep onset, sleep onset latency, etc.), snake_cased.
        ``"minute_sleep"``: one row per Cole-Kripke minute from the one
        before the minute holding sleep onset to the one after the minute
        holding ``wake_time``, for each night with a detected TSO -- ``day_n``,
        ``timestamp`` (naive local, the exact start of skdh's minute),
        ``asleep`` (bool, after Webster's rescoring). Empty if no night had a
        detected TSO.
    """
    check_day_window(day_window)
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

    nightly = _build_nightly(sleep_results)
    minute_sleep = _build_minute_sleep(sleep_proc)

    return {"nightly": nightly, "minute_sleep": minute_sleep}
