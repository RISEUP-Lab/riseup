"""A person's planned days rendered minute by minute: what a wrist device would see, before any device format.

``render`` takes one person's rows of a ``cohort.Plan`` and of an **events
frame** (when the device recorded nothing, and when it recorded but was not on
the wrist) and returns one row per minute: whether the device recorded and was
worn, whether the person was in their sleep window and asleep, and the
minute's steps, movement intensity, pulse rate, skin temperature and tonic skin
conductance. Each demo root then renders these minutes into its own form:
hourly epochs (the longitudinal root) or raw signal at the device's rates (the
sessions root).

How a minute is made
--------------------
- **Sleep.** Each night's window runs from its onset to its wake time; its
  awakenings (``n_awakenings`` of them, summing to ``waso_min``) lie between
  stretches of sleep, the first stretch beginning at the onset.
- **Steps** come in walking bouts at 90-125 steps a minute, mostly of one to
  three minutes, placed over the awake minutes of each calendar day by the
  day's activity profile: two peaks, about 2.5 h and 10 h after the morning's
  wake time, flattened towards uniform by the day's ``flatness``. They sum
  exactly to the day's ``steps_target``; a minute off the wrist then records 0,
  its steps lost, never placed elsewhere.
- **Pulse rate**: the day's resting rate ``rhr`` less 8 asleep, less 2 in an
  awakening, and ``rhr + 6`` plus effort awake, effort following the steps with
  a lag of about 1.5 minutes; plus slowly varying noise (an AR(1) process).
- **Skin temperature** follows a 24-hour cosine peaking at the nearest night's
  sleep midpoint, 0.4 °C warmer asleep; off the wrist it relaxes towards the
  room's temperature (23-25 °C), and back once worn again.
- **Tonic skin conductance** drifts slowly around the day's ``scl_us``, lower
  asleep, 0 off the wrist.

Everything is computed on whole calendar days and then cut to ``[start,
end)``, so a day's steps sum to its target whatever part of it is returned.
Every float is rounded to its stated decimals, and every transcendental result
deciding a discrete outcome (where a bout lands) is first rounded to the 1e-9
grid, so two machines give the same bytes.
"""

from __future__ import annotations

import typing as t

import numpy as np
import pandas as pd
from scipy import signal

from riseup.demo import cohort

#: The minute frame's columns and their dtypes, in order.
MINUTE_DTYPES: dict[str, str] = {
    "timestamp": "datetime64[ns]",
    "present": "bool",
    "worn": "bool",
    "in_sleep_window": "bool",
    "asleep": "bool",
    "steps": "float64",
    "activity_g": "float64",
    "hr_bpm": "float64",
    "temp_c": "float64",
    "scl_us": "float64",
}
MINUTE_COLUMNS: tuple[str, ...] = tuple(MINUTE_DTYPES)

#: The events frame's columns and dtypes. ``kind`` is one of :data:`EVENT_KINDS`.
EVENT_DTYPES: dict[str, str] = {
    "participant_id": "string", "start": "datetime64[ns]", "end": "datetime64[ns]", "kind": "string",
}
#: ``absent``: the device records nothing (charging, lost, after a dropout). ``off_wrist``: recording, not worn.
EVENT_KINDS: tuple[str, ...] = ("absent", "off_wrist")

#: This module's stream constant (``cohort.person_rng``).
STREAM: int = 201

MINUTES_PER_DAY: int = cohort.MINUTES_PER_DAY

#: Walking cadence, steps a minute: an integer drawn in ``[CADENCE_MIN, CADENCE_MAX]``.
CADENCE_MIN: int = 90
CADENCE_MAX: int = 125
#: Bout lengths in minutes: ``(share, shortest, longest)`` per kind, the shares in twentieths (75 %, 20 %, 5 %).
BOUT_KINDS: tuple[tuple[int, int, int], ...] = ((15, 1, 3), (4, 4, 10), (1, 11, 30))
#: The activity profile's peaks, in hours after waking, and their widths (SD, hours) and heights.
PROFILE_PEAKS: tuple[tuple[float, float, float], ...] = ((2.5, 1.5, 1.0), (10.0, 2.0, 0.9))
PROFILE_FLOOR: float = 0.4
#: Where a day has no wake time on its own date, its morning is taken to begin at this hour.
FALLBACK_WAKE_HOUR: int = 7

#: Pulse rate, bpm, relative to the day's resting rate.
HR_ASLEEP: float = -8.0
HR_AWAKENING: float = -2.0
HR_AWAKE: float = 6.0
#: Effort's weight (bpm at full effort), its input scale (steps a minute at full effort) and its cap.
HR_EFFORT_BPM: float = 45.0
HR_EFFORT_STEPS: float = 120.0
HR_EFFORT_CAP: float = 130.0
#: ``exp(-1 / 1.5)``, written out: effort follows steps with a lag of about 1.5 minutes.
HR_LAG_K: float = 0.513417119032592
#: The AR(1) noise on pulse rate: coefficient and innovation SD (bpm).
HR_NOISE_AR: float = 0.9
HR_NOISE_SD: float = 0.9

#: Skin temperature: warmer asleep (°C); the AR(1) noise; the room (°C, uniform per day); time constants (minutes).
TEMP_ASLEEP_C: float = 0.4
TEMP_NOISE_AR: float = 0.95
TEMP_NOISE_SD: float = 0.02
ROOM_TEMP_C: tuple[float, float] = (23.0, 25.0)
TEMP_COOL_MIN: float = 12.0
TEMP_WARM_MIN: float = 8.0
#: How long a relaxation is followed before it is taken as complete, in minutes.
TEMP_SETTLE_MIN: int = 120

#: Tonic skin conductance asleep, as a share of the day's level; its slow multiplicative noise (AR(1) on the log).
SCL_ASLEEP: float = 0.7
SCL_NOISE_AR: float = 0.995
SCL_NOISE_SD: float = 0.01

#: Movement intensity, g: ``base + spread * u`` by state (``u`` uniform), plus ``ACTIVITY_PER_STEP`` per step.
ACTIVITY_ASLEEP: tuple[float, float] = (0.002, 0.003)
ACTIVITY_AWAKENING: tuple[float, float] = (0.006, 0.010)
ACTIVITY_AWAKE: tuple[float, float] = (0.008, 0.012)
#: Not on the wrist, a still device's noise floor: the E4 pathway reads a still E4 at 1.4e-5 to 1.3e-4 g of ENMO
#: (median 6.4e-5 g), so 2e-5 to 1.3e-4 g here.
ACTIVITY_NOT_WORN: tuple[float, float] = (0.00002, 0.00011)
ACTIVITY_PER_STEP: float = 0.0016

#: Decimals each float column is rounded to.
DECIMALS: dict[str, int] = {"activity_g": 5, "hr_bpm": 2, "temp_c": 3, "scl_us": 4}


def _minute_of(times: t.Any, origin: pd.Timestamp) -> np.ndarray:
    """Whole minutes from ``origin``, as ``int64``."""
    values = pd.DatetimeIndex(pd.to_datetime(times)).as_unit("ns").asi8
    return (values - origin.as_unit("ns").value) // 60_000_000_000


def _check_events(events: pd.DataFrame) -> None:
    missing = [c for c in EVENT_DTYPES if c not in events.columns]
    if missing:
        raise ValueError(f"events lack column(s) {missing}")
    unknown = sorted(set(events["kind"].astype(str)) - set(EVENT_KINDS))
    if unknown:
        raise ValueError(f"unknown event kind(s) {unknown}; expected {list(EVENT_KINDS)}")
    if (pd.to_datetime(events["end"]) < pd.to_datetime(events["start"])).any():
        raise ValueError("an event ends before it starts")


def _profile(hours: np.ndarray, flatness: float) -> np.ndarray:
    """The activity propensity at ``hours`` after waking, flattened by ``flatness``, on the 1e-9 grid."""
    shape = np.full(hours.shape, PROFILE_FLOOR)
    for centre, width, height in PROFILE_PEAKS:
        shape = shape + height * np.exp(-0.5 * ((hours - centre) / width) ** 2)
    shape = cohort.on_grid(shape)
    if len(shape) == 0:
        return shape
    return cohort.on_grid((1.0 - flatness) * shape + flatness * shape.mean())


def _awakenings(rng: np.random.Generator, window: int, waso: int, count: int) -> list[tuple[int, int]]:
    """The awakenings of one night as ``(offset, length)`` minutes from its onset: ``count`` of them, summing to
    ``waso``, each between two stretches of sleep."""
    if waso <= 0 or count <= 0:
        return []
    count = min(count, waso)
    asleep = window - waso
    awake_cuts = np.sort(rng.choice(waso - 1, size=count - 1, replace=False) + 1) if count > 1 else np.array([], int)
    awake = np.diff(np.concatenate([[0], awake_cuts, [waso]])).astype("int64")
    sleep_cuts = np.sort(rng.choice(asleep - 1, size=count, replace=False) + 1)
    sleep = np.diff(np.concatenate([[0], sleep_cuts, [asleep]])).astype("int64")
    out, at = [], 0
    for k in range(count):
        at += int(sleep[k])
        out.append((at, int(awake[k])))
        at += int(awake[k])
    return out


def _place_steps(rng: np.random.Generator, steps: np.ndarray, positions: np.ndarray, propensity: np.ndarray,
                 target: int) -> None:
    """Place ``target`` steps in walking bouts on ``positions`` (one day's awake minutes), drawn by ``propensity``.

    ``steps`` is written in place. A bout runs over consecutive minutes and
    stops at the end of a run of awake minutes; a minute already walked is
    skipped. The last bout is cut so the day sums to ``target`` exactly.
    """
    if target <= 0 or len(positions) == 0:
        return
    breaks = np.flatnonzero(np.diff(positions) != 1)
    run_end = np.empty(len(positions), dtype="int64")
    starts = np.concatenate([[0], breaks + 1])
    ends = np.concatenate([breaks, [len(positions) - 1]])
    for a, b in zip(starts, ends):
        run_end[a:b + 1] = b
    cdf = cohort.on_grid(np.cumsum(propensity) / propensity.sum())
    shares = np.cumsum([share for share, _, _ in BOUT_KINDS])
    placed = 0
    capacity = len(positions) * CADENCE_MAX
    if target > capacity:
        target = capacity
    batch = 64
    while placed < target:
        u = rng.random(batch)
        kind = rng.integers(0, int(shares[-1]), size=batch)
        lengths = np.empty(batch, dtype="int64")
        draws = [rng.integers(lo, hi + 1, size=batch) for _, lo, hi in BOUT_KINDS]
        which = np.searchsorted(shares, kind, side="right")
        for k in range(len(BOUT_KINDS)):
            lengths[which == k] = draws[k][which == k]
        cadence = rng.integers(CADENCE_MIN, CADENCE_MAX + 1, size=batch)
        first = np.minimum(np.searchsorted(cdf, u, side="right"), len(positions) - 1)
        for k in range(batch):
            a = int(first[k])
            b = min(a + int(lengths[k]), int(run_end[a]) + 1)
            for minute in positions[a:b]:
                if steps[minute] != 0:
                    continue
                give = min(int(cadence[k]), target - placed)
                steps[minute] = give
                placed += give
                if placed >= target:
                    return
        if not (steps[positions] == 0).any():
            return


def _relax(values: np.ndarray, start_value: float, toward: np.ndarray, tau: float) -> np.ndarray:
    """``toward + (start_value - toward) * exp(-k / tau)`` over ``k = 0, 1, ...``, settled after
    :data:`TEMP_SETTLE_MIN` minutes."""
    k = np.arange(len(values), dtype="float64")
    decay = np.where(k < TEMP_SETTLE_MIN, np.exp(-k / tau), 0.0)
    return toward + (start_value - toward) * decay


def render(person: pd.Series, days: pd.DataFrame, nights: pd.DataFrame, events: pd.DataFrame, *,
           start: pd.Timestamp, end: pd.Timestamp, seed: int) -> pd.DataFrame:
    """One person's minutes over ``[start, end)``.

    Parameters
    ----------
    person : pandas.Series
        The person's row of ``cohort.draw_people``'s frame; its index label (the
        person's row) picks the person's random stream (``cohort.person_rng``
        on :data:`STREAM`).
    days, nights : pandas.DataFrame
        That person's rows of a ``cohort.Plan``, covering every calendar day
        that ``[start, end)`` touches and the nights around them.
    events : pandas.DataFrame
        That person's rows of an events frame (:data:`EVENT_DTYPES`): each
        ``[start, end)`` in whole minutes, ``kind`` ``absent`` or ``off_wrist``.
    start, end : pandas.Timestamp
        Whole minutes, ``start < end``.
    seed : int
        The root's seed.

    Returns
    -------
    pandas.DataFrame
        One row per minute, :data:`MINUTE_COLUMNS`: ``timestamp`` (the minute's
        start, naive local time); ``present`` (the device recorded); ``worn``
        (``False`` wherever not present); ``in_sleep_window``; ``asleep`` (in
        the window, not in an awakening, worn); ``steps`` (whole, 0 wherever
        not worn or in the window); ``activity_g`` (ENMO, *g*, the device's
        noise floor when not worn); ``hr_bpm`` (``NaN`` wherever not worn);
        ``temp_c`` (``NaN`` wherever not present); ``scl_us`` (0 off the wrist,
        ``NaN`` wherever not present).

    Raises
    ------
    ValueError
        Bounds that are not whole minutes or not ordered, a day of the span
        missing from ``days``, or a malformed events frame.
    """
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if start.floor("min") != start or end.floor("min") != end or end <= start:
        raise ValueError("start and end must be whole minutes, start before end")
    _check_events(events)
    origin = start.normalize()
    n_grid_days = int(((end - pd.Timedelta(minutes=1)).normalize() - origin) / pd.Timedelta(days=1)) + 1
    n = n_grid_days * MINUTES_PER_DAY
    grid_dates = pd.DatetimeIndex(origin + pd.to_timedelta(np.arange(n_grid_days), unit="D"))
    day_rows = days.set_index(pd.DatetimeIndex(days["date"]))
    if not grid_dates.isin(day_rows.index).all():
        raise ValueError("days must cover every calendar day from start to end")
    day_rows = day_rows.loc[grid_dates]
    day_of_minute = np.repeat(np.arange(n_grid_days), MINUTES_PER_DAY)
    rng = cohort.person_rng(seed, STREAM, int(person.name))

    # --- recording and wear ---------------------------------------------------------------------------------
    present = np.ones(n, dtype=bool)
    worn = np.ones(n, dtype=bool)
    if len(events):
        ev_start = np.clip(_minute_of(events["start"], origin), 0, n)
        ev_end = np.clip(_minute_of(events["end"], origin), 0, n)
        for a, b, kind in zip(ev_start, ev_end, events["kind"].astype(str)):
            if kind == "absent":
                present[a:b] = False
            else:
                worn[a:b] = False
    worn &= present

    # --- sleep windows and awakenings ----------------------------------------------------------------------
    in_window = np.zeros(n, dtype=bool)
    awakening = np.zeros(n, dtype=bool)
    onsets = _minute_of(nights["sleep_onset"], origin)
    wakes = _minute_of(nights["wake_time"], origin)
    midpoints = (onsets + wakes) / 2.0
    nightly = zip(onsets, wakes, nights["waso_min"].to_numpy(), nights["n_awakenings"].to_numpy())
    for onset, wake, waso, count in nightly:
        window = int(wake - onset)
        layout = _awakenings(rng, window, int(waso), int(count))
        a, b = max(0, int(onset)), min(n, int(wake))
        if a < b:
            in_window[a:b] = True
        for offset, length in layout:
            lo, hi = max(0, int(onset) + offset), min(n, int(onset) + offset + length)
            if lo < hi:
                awakening[lo:hi] = True
    asleep = in_window & ~awakening & worn

    # --- steps ---------------------------------------------------------------------------------------------
    steps = np.zeros(n, dtype="float64")
    for d in range(n_grid_days):
        lo = d * MINUTES_PER_DAY
        day_minutes = np.arange(lo, lo + MINUTES_PER_DAY)
        positions = day_minutes[~in_window[lo:lo + MINUTES_PER_DAY]]
        woke = wakes[(wakes >= lo) & (wakes < lo + MINUTES_PER_DAY)]
        wake = int(woke[0]) if len(woke) else lo + FALLBACK_WAKE_HOUR * 60
        hours = (positions - wake) / 60.0
        hours = np.where(hours < 0, hours + 24.0, hours)
        propensity = _profile(hours, float(day_rows["flatness"].iloc[d]))
        _place_steps(rng, steps, positions, propensity, int(day_rows["steps_target"].iloc[d]))
    steps[~worn] = 0.0

    # --- movement intensity --------------------------------------------------------------------------------
    u = rng.random(n)
    awake_worn = worn & ~in_window
    awakening_worn = worn & in_window & ~asleep
    activity = np.select(
        [asleep, awakening_worn, awake_worn],
        [ACTIVITY_ASLEEP[0] + ACTIVITY_ASLEEP[1] * u,
         ACTIVITY_AWAKENING[0] + ACTIVITY_AWAKENING[1] * u,
         ACTIVITY_AWAKE[0] + ACTIVITY_AWAKE[1] * u + ACTIVITY_PER_STEP * steps],
        default=ACTIVITY_NOT_WORN[0] + ACTIVITY_NOT_WORN[1] * u,
    )

    # --- pulse rate ----------------------------------------------------------------------------------------
    rhr = day_rows["rhr"].to_numpy(dtype="float64")[day_of_minute]
    effort = signal.lfilter([1.0 - HR_LAG_K], [1.0, -HR_LAG_K], np.minimum(steps, HR_EFFORT_CAP) / HR_EFFORT_STEPS)
    hr_noise = signal.lfilter([1.0], [1.0, -HR_NOISE_AR], HR_NOISE_SD * rng.standard_normal(n))
    hr = np.where(asleep, rhr + HR_ASLEEP,
                  np.where(in_window, rhr + HR_AWAKENING, rhr + HR_AWAKE + HR_EFFORT_BPM * effort)) + hr_noise
    hr = np.where(worn, hr, np.nan)

    # --- skin temperature ----------------------------------------------------------------------------------
    minute_index = np.arange(n, dtype="float64")
    nearest = np.clip(np.searchsorted(midpoints, minute_index), 0, len(midpoints) - 1)
    previous = np.clip(nearest - 1, 0, len(midpoints) - 1)
    closer = np.abs(minute_index - midpoints[previous]) < np.abs(midpoints[nearest] - minute_index)
    peak = np.where(closer, midpoints[previous], midpoints[nearest])
    mesor = day_rows["temp_mesor_c"].to_numpy(dtype="float64")[day_of_minute]
    amplitude = day_rows["temp_amplitude_c"].to_numpy(dtype="float64")[day_of_minute]
    temp_noise = signal.lfilter([1.0], [1.0, -TEMP_NOISE_AR], TEMP_NOISE_SD * rng.standard_normal(n))
    skin = mesor + amplitude * np.cos(2.0 * np.pi * (minute_index - peak) / MINUTES_PER_DAY) \
        + TEMP_ASLEEP_C * asleep + temp_noise
    room_of_day = ROOM_TEMP_C[0] + (ROOM_TEMP_C[1] - ROOM_TEMP_C[0]) * rng.random(n_grid_days)
    room = room_of_day[day_of_minute]
    temp = skin.copy()
    edges = np.flatnonzero(np.diff(np.concatenate([[1], worn.astype("int8"), [1]])))
    last = float(skin[0])
    for a, b in zip(edges[::2], edges[1::2]):  # each off-wrist (or absent) run [a, b)
        if a > 0:
            last = float(temp[a - 1])
        temp[a:b] = _relax(temp[a:b], last, room[a:b], TEMP_COOL_MIN)
        settle = min(n, b + TEMP_SETTLE_MIN)
        if b < n:
            temp[b:settle] = _relax(temp[b:settle], float(temp[b - 1]), skin[b:settle], TEMP_WARM_MIN)
    temp = np.where(present, temp, np.nan)

    # --- tonic skin conductance ----------------------------------------------------------------------------
    scl_day = day_rows["scl_us"].to_numpy(dtype="float64")[day_of_minute]
    scl_noise = signal.lfilter([1.0], [1.0, -SCL_NOISE_AR], SCL_NOISE_SD * rng.standard_normal(n))
    scl = scl_day * np.where(asleep, SCL_ASLEEP, 1.0) * np.exp(scl_noise)
    scl = np.where(worn, scl, np.where(present, 0.0, np.nan))

    # --- cut to [start, end) -------------------------------------------------------------------------------
    a = int(_minute_of(pd.DatetimeIndex([start]), origin)[0])
    b = int(_minute_of(pd.DatetimeIndex([end]), origin)[0])
    frame = pd.DataFrame({
        "timestamp": pd.DatetimeIndex(origin + pd.to_timedelta(np.arange(a, b), unit="min")),
        "present": present[a:b],
        "worn": worn[a:b],
        "in_sleep_window": in_window[a:b],
        "asleep": asleep[a:b],
        "steps": steps[a:b],
        "activity_g": np.round(activity[a:b], DECIMALS["activity_g"]),
        "hr_bpm": np.round(hr[a:b], DECIMALS["hr_bpm"]),
        "temp_c": np.round(temp[a:b], DECIMALS["temp_c"]),
        "scl_us": np.round(scl[a:b], DECIMALS["scl_us"]),
    })
    return frame.astype(MINUTE_DTYPES)


def empty_events() -> pd.DataFrame:
    """An events frame with no rows."""
    return pd.DataFrame({c: pd.Series(dtype=d) for c, d in EVENT_DTYPES.items()})


__all__ = [
    "EVENT_DTYPES",
    "EVENT_KINDS",
    "MINUTE_COLUMNS",
    "MINUTE_DTYPES",
    "STREAM",
    "empty_events",
    "render",
]
