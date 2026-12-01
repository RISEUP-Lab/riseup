"""The sessions demo root: invented people, one Empatica E4 recording each, as raw signal.

Shaped like an E4 study: eight invented people (two in each cell of group by
hidden subtype), each wearing the wristband for one recording of 41 hours, from
20:00 on its first day to 13:00 two days later, written as the E4's own CSV
export (accelerometer, skin temperature, skin conductance, pulse wave). It is
the processing demo: the user builds the canonical tables from it with the E4
pathway (``python -m riseup.run.e4``, or Preprocess) and explores what comes
out. It is not for modelling: one recording a person, and an E4 records too
briefly for circadian features.

How a root is made, per person:

1. the shared cohort model plans their days and nights
   (``riseup.demo.cohort.plan``) and renders them minute by minute
   (``riseup.demo.minutes.render``), with one off-wrist period of about three
   hours in the afternoon of the whole calendar day;
2. this module synthesises each stream from the minutes, in physical units at
   its native rate (:func:`acc_g`, :func:`temp_c`, :func:`eda_us`,
   :func:`bvp_au`);
3. the E4 pathway's own fixture generator turns the arrays into its CSV files
   (``riseup.preprocessing.datasets.e4.synthetic``, imported inside
   :func:`build` only, so importing this module loads no dataset pathway).

What the pathway must recover is the contract, not the method: wear where the
person wore the device, each planned night's onset, minute movement (ENMO)
following the planned activity, skin temperature, pulse rate and tonic skin
conductance. Two properties of the accelerometer carry most of it:

- **the wrist turns in its sleep.** The non-wear rule calls an axis still when
  its standard deviation over 60 minutes is below 13 mg and its range below
  67 mg, and an hour with two still axes non-wear. A sleeper whose wrist never
  moved would read as a device left on a table, so the gravity direction turns
  by 20 to 90 degrees every 30 to 40 minutes while in bed, on a schedule of its
  own, and once more at each awakening; a turn moves at least two axes by more
  than the range limit;
- **movement is along gravity.** A turn leaves the magnitude of the
  acceleration unchanged, so the minute's ENMO (the mean of ``|a| - 1`` above
  zero) is set by a modulation of the magnitude alone, whose minute mean is the
  planted ``activity_g``.

Determinism: every draw comes from a ``numpy.random.Generator`` made by
``cohort.person_rng(seed, stream, i)`` for person ``i`` (the row of
``cohort.draw_people``'s frame), one stream of :data:`STREAMS` per use; every discrete
outcome (a turn's time, a beat's time, a skin conductance response's onset) is
drawn or rounded on an integer grid before it is used, and every stored value
is rounded to the precision the device writes.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import importlib.metadata
import json
import math
import pathlib
import types
import typing as t
import zoneinfo

import numpy as np
import pandas as pd
from scipy import signal as sp_signal
from tqdm.auto import tqdm

import riseup.demo
from riseup.demo import cohort
from riseup.demo import minutes as minutes_model
from riseup.demo import write
from riseup.demo.root import DemoRoot
from riseup.preprocessing.io import canonical, processes

#: This module's stream constants, one per use, mixed into the seeds it draws
#: from (``cohort.person_rng``), so that no two uses, and no other module of
#: the demo, draw from one stream.
STREAMS: dict[str, int] = {
    "severity": 401, "events": 402, "acc": 403, "temp": 404, "eda": 405, "bvp": 406,
}

#: The cohort's size in the release: two people in each (group, subtype) cell.
N_PARTICIPANTS: int = 8

#: The default seed, recorded in the description (a root of recordings has no build record).
DEFAULT_SEED: int = 0

#: A session starts at this local hour on its first day.
SESSION_START_HOUR: int = 20

#: And lasts this many hours: to 13:00 two days later. It holds calendar day 1
#: whole and two complete nights for every subtype, and it runs an hour past
#: the sleep detector's noon boundary between day windows: a recording ending
#: exactly at noon leaves its last night's window ending at its last sample,
#: which the night's quality check reads as truncated (``TRUNCATED_DAY_WINDOW``).
SESSION_HOURS: int = 41

#: The first session starts on this date's evening; the next on the next
#: allowed weekday (:data:`START_WEEKDAYS`), one session a day in id order.
FIRST_DAY: str = "2025-02-03"

#: The weekdays a session may start on (Monday is 0): Sunday to Wednesday, so
#: that no session holds a Friday or Saturday night, whose planned sleep falls
#: later (``cohort.Effects.midpoint_weekend_min``) and could reach past noon,
#: where the sleep detector's day windows meet and would cut the night.
START_WEEKDAYS: tuple[int, ...] = (6, 0, 1, 2)

#: Every session's zone. The default sessions fall in February, when local
#: time is UTC; a session that would span a change of UTC offset starts on the
#: next allowed day instead.
TIMEZONE: str = "Europe/London"

#: ``dataset_description.json``'s ``Name``.
NAME: str = "RISE UP demo dataset: sessions (synthetic)"

#: ``dataset_description.json``'s ``Acronym``.
ACRONYM: str = "demo_sessions"

#: A case's severity, one uniform draw per case, held over the session.
CASE_SEVERITY: tuple[float, float] = (0.3, 1.0)

#: The one session of each person.
SESSION_ID: str = "ses-01"

#: How a person's id is spelt.
ID_FORMAT: str = "sub-demo-{:03d}"

# --- the planted events -------------------------------------------------------

#: The off-wrist period starts this many minutes after midnight of day 1,
#: a whole minute drawn uniformly from the closed range.
OFF_WRIST_START_MIN: tuple[int, int] = (13 * 60, 13 * 60 + 30)

#: And lasts this many minutes, drawn uniformly from the closed range.
OFF_WRIST_MINUTES: tuple[int, int] = (170, 190)

# --- the accelerometer --------------------------------------------------------

#: Sensor noise on each axis, g: below one count (1/64 g), so a still device
#: reads at most a count or two either side of its value.
ACC_NOISE_G: float = 0.003

#: The direction of gravity, in the device's frame, about which an awake wrist
#: wanders; a unit vector.
WRIST_DIRECTION: tuple[float, float, float] = (0.2, -0.4, 0.894427191)

#: The awake wrist's wander: a first-order autoregressive process on each
#: axis, added to :data:`WRIST_DIRECTION` and normalised, with this time
#: constant (seconds) and stationary standard deviation.
WANDER_TAU_S: float = 20.0
WANDER_SD: float = 0.35

#: During an awakening in bed the wrist keeps its posture and trembles: a
#: sinusoid on each axis at these frequencies (Hz) with this amplitude, added
#: to the direction before it is normalised. The sleep scorer (Cole-Kripke, on
#: movement high-passed at 0.25 Hz, after skdh resamples to 20 Hz) then reads a
#: sustained awakening as wake. The sleep-window detector reads the arm's angle
#: from 5-second medians: every frequency completes a whole number of cycles in
#: 5 seconds (4, 6 and 8), so each 5-second window holds the same samples of
#: the tremor and its median does not move, and the detector does not end the
#: night at an awakening. The amplitude keeps the angle's 5-minute median
#: change under the detector's floor (0.1 degrees; measured 0.05 typical,
#: 0.097 at most over twelve postures) and the scorer's activity index above
#: what sustained wake needs (0.053 g against 0.044).
AWAKENING_TREMOR: float = 0.11
TREMOR_HZ: tuple[float, float, float] = (0.8, 1.2, 1.6)

#: An awakening within this many minutes of either end of its sleep window is
#: quiet (a turn at its start, no tremor). The sleep-window detector opens and
#: closes a night only on a still stretch of at least 30 minutes (skdh's
#: ``min_rest_block``), and quantisation lets the tremor lift the arm angle's
#: change above the detector's floor now and then: a trembling awakening in a
#: night's first half hour moved its detected onset by up to half an hour.
QUIET_EDGE_MINUTES: int = 30

#: The accelerometer is made this many minutes at a time.
CHUNK_MINUTES: int = 60

#: In bed the direction holds still and turns every so often: the interval
#: between turns, whole seconds, drawn uniformly from the closed range.
TURN_INTERVAL_S: tuple[int, int] = (30 * 60, 40 * 60)

#: A turn's angle, degrees, drawn uniformly.
TURN_DEGREES: tuple[float, float] = (20.0, 90.0)

#: A turn must move at least two axes by this much, g: above the non-wear
#: rule's 67 mg range with a margin.
TURN_MIN_AXIS_CHANGE_G: float = 0.1

#: The direction of a device lying flat on a table, face up.
TABLE_DIRECTION: tuple[float, float, float] = (0.0, 0.0, 1.0)

#: The magnitude modulation is ``1 + depth * sin(2 pi f t + phase)``, whose
#: mean over a minute is about 1, so its product with ``activity_g`` has the
#: planted minute mean and never goes below zero.
MOVEMENT_DEPTH: float = 0.8

#: The modulation's frequency, Hz: the step rate in a minute with steps (at
#: least this), and this in a minute without.
MOVEMENT_MIN_HZ: float = 1.0

# --- skin temperature, skin conductance, pulse --------------------------------

#: Noise on each temperature sample, degrees Celsius.
TEMP_NOISE_C: float = 0.02

#: Skin conductance responses a minute, by state.
SCR_PER_MINUTE_AWAKE: float = 3.0
SCR_PER_MINUTE_ASLEEP: float = 0.5

#: A response's amplitude (microsiemens), rise and decay (seconds), uniform.
SCR_AMPLITUDE_US: tuple[float, float] = (0.05, 0.5)
SCR_RISE_S: tuple[float, float] = (1.0, 3.0)
SCR_DECAY_S: tuple[float, float] = (5.0, 15.0)

#: A response is drawn out to this many decay constants.
SCR_SPAN_DECAYS: float = 6.0

#: Noise on each conductance sample, microsiemens.
EDA_NOISE_US: float = 0.002

#: A person's pulse amplitude (arbitrary units), uniform; each beat's varies by
#: :data:`BEAT_AMPLITUDE_SD` of it.
BVP_AMPLITUDE: tuple[float, float] = (20.0, 60.0)
BEAT_AMPLITUDE_SD: float = 0.05

#: Beat-to-beat jitter of the interval, as a fraction of it.
IBI_JITTER: float = 0.03

#: Noise on each pulse-wave sample: worn, and off the wrist (no pulse).
BVP_NOISE_WORN: float = 0.5
BVP_NOISE_OFF: float = 1.0

#: One beat's shape over its interval (phase 0 to 1): a systolic wave and a
#: smaller diastolic one, each a Gaussian (centre, width, relative height).
SYSTOLIC: tuple[float, float, float] = (0.18, 0.06, 1.0)
DIASTOLIC: tuple[float, float, float] = (0.45, 0.08, 0.4)

#: The minute states the accelerometer distinguishes.
_AWAKE, _IN_BED, _OFF_WRIST = 0, 1, 2


def _round(values: np.ndarray, decimals: int) -> np.ndarray:
    """Round half to even, to ``decimals``: the grid every stored value is put on."""
    return np.round(np.asarray(values, dtype="float64"), decimals)


def _minute_states(minutes: pd.DataFrame) -> np.ndarray:
    """Per minute: awake and worn, in bed and worn, or off the wrist.

    Raises
    ------
    ValueError
        If any minute is not ``present``: an E4 file has no holes, so a
        recording is one unbroken span.
    """
    if not minutes["present"].all():
        raise ValueError("every minute of an E4 session is recorded; this one has absent minutes")
    worn = minutes["worn"].to_numpy(dtype=bool)
    in_bed = minutes["in_sleep_window"].to_numpy(dtype=bool) & worn
    return np.where(~worn, _OFF_WRIST, np.where(in_bed, _IN_BED, _AWAKE))


def _unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def _turn(direction: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A new direction, :data:`TURN_DEGREES` away, moving at least two axes enough.

    The axis is drawn at random perpendicular to ``direction`` (Rodrigues'
    rotation). Whether two axes moved enough is decided on the change rounded to
    1e-9 g, so a last-bit difference between platforms cannot redraw a turn.
    """
    for _ in range(1000):
        axis = rng.normal(size=3)
        axis -= axis.dot(direction) * direction
        norm = np.linalg.norm(axis)
        angle = np.deg2rad(rng.uniform(*TURN_DEGREES))
        if norm < 1e-6:
            continue
        axis /= norm
        # Rodrigues: the axis is perpendicular to the direction, so the
        # rotated vector is cos * d + sin * (k x d).
        turned = np.cos(angle) * direction + np.sin(angle) * np.cross(axis, direction)
        turned = _unit(turned)
        moved = np.round(np.abs(turned - direction), 9) >= TURN_MIN_AXIS_CHANGE_G
        if moved.sum() >= 2:
            return turned
    raise RuntimeError("no turn moved two axes in 1000 draws")  # pragma: no cover


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """``[start, stop)`` of each run of ``True``."""
    padded = np.concatenate(([False], np.asarray(mask, dtype=bool), [False]))
    edges = np.flatnonzero(np.diff(padded.astype("int8")))
    return list(zip(edges[0::2].tolist(), edges[1::2].tolist()))


def _direction_per_second(minutes: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """The gravity direction at the start of each second, ``(n_seconds, 3)``.

    Awake: :data:`WRIST_DIRECTION` plus a wander, normalised. In bed: a posture
    held still, turning every :data:`TURN_INTERVAL_S` from getting into bed and
    at the first second of each awakening (during which the wrist trembles,
    :func:`acc_g_chunks`, but keeps its posture). Off the wrist:
    :data:`TABLE_DIRECTION`.
    """
    states = np.repeat(_minute_states(minutes), 60)
    n = states.size
    phi = np.exp(-1.0 / WANDER_TAU_S)
    innovations = rng.normal(0.0, WANDER_SD * np.sqrt(1.0 - phi * phi), size=(n, 3))
    wander = sp_signal.lfilter([1.0], [1.0, -phi], innovations, axis=0)
    direction = _unit(np.asarray(WRIST_DIRECTION) + wander)

    asleep = np.repeat(minutes["asleep"].to_numpy(dtype=bool), 60)
    for start, stop in _runs(states == _IN_BED):
        turns = [start]
        at = start
        while True:
            at += int(rng.integers(TURN_INTERVAL_S[0], TURN_INTERVAL_S[1] + 1))
            if at >= stop:
                break
            turns.append(at)
        # An awakening's first second turns the wrist too, independently of
        # the schedule above.
        turns += [start + a for a, _ in _runs(~asleep[start:stop]) if a > 0]
        turns = sorted(set(turns))
        current = direction[start - 1] if start > 0 else _unit(rng.normal(size=3))
        bounds = turns + [stop]
        for first, last in zip(bounds[:-1], bounds[1:]):
            current = _turn(current, rng)
            direction[first:last] = current
    direction[states == _OFF_WRIST] = TABLE_DIRECTION
    return direction


def _restless_minutes(minutes: pd.DataFrame) -> np.ndarray:
    """The minutes awake in bed whose wrist trembles: those of an awakening at
    least :data:`QUIET_EDGE_MINUTES` from either end of its sleep window."""
    in_bed = minutes["in_sleep_window"].to_numpy(dtype=bool) & minutes["worn"].to_numpy(dtype=bool)
    awake = in_bed & ~minutes["asleep"].to_numpy(dtype=bool)
    restless = np.zeros(len(minutes), dtype=bool)
    for start, stop in _runs(in_bed):
        inner = slice(start + QUIET_EDGE_MINUTES, max(start + QUIET_EDGE_MINUTES, stop - QUIET_EDGE_MINUTES))
        restless[inner] = awake[inner]
    return restless


def acc_g(minutes: pd.DataFrame, rng: np.random.Generator, *, fs: int) -> np.ndarray:
    """The accelerometer, g, ``(n, 3)`` at ``fs`` Hz over the minutes: :func:`acc_g_chunks` joined."""
    return np.concatenate(list(acc_g_chunks(minutes, rng, fs=fs)))


def acc_g_chunks(minutes: pd.DataFrame, rng: np.random.Generator, *, fs: int) -> t.Iterator[np.ndarray]:
    """The accelerometer, g, at ``fs`` Hz, :data:`CHUNK_MINUTES` at a time, ``(n, 3)`` each.
    ``direction * (1 + m) + noise``: the direction of gravity
    (:func:`_direction_per_second`, interpolated linearly between seconds, so a
    turn takes one second; but held through the last second of a stretch awake,
    in bed or off the wrist, so the change to the next is a step at its
    boundary and no movement leaks into an off-wrist hour), a magnitude
    modulation ``m`` whose minute mean is
    the minute's ``activity_g`` while worn and zero off the wrist, and sensor
    noise of :data:`ACC_NOISE_G`. Made a chunk at a time, so its working
    memory does not grow with the session.

    Parameters
    ----------
    minutes : pandas.DataFrame
        One person's minutes (``riseup.demo.minutes.MINUTE_COLUMNS``), every
        minute present.
    rng : numpy.random.Generator
        This stream's generator.
    fs : int
        The rate, Hz.
    """
    per_second = _direction_per_second(minutes, rng)
    n_minutes = len(minutes)
    per_minute = 60 * fs
    states = np.repeat(_minute_states(minutes), 60)
    # The last second of each stretch holds its direction: no ramp across a boundary.
    holds = np.append(states[:-1] != states[1:], False)
    worn = minutes["worn"].to_numpy(dtype=bool)
    activity = np.where(worn, minutes["activity_g"].to_numpy(dtype="float64"), 0.0)
    steps = np.nan_to_num(minutes["steps"].to_numpy(dtype="float64"))
    frequency = np.maximum(steps / 60.0, MOVEMENT_MIN_HZ)
    phase = rng.uniform(0.0, 2.0 * np.pi, size=n_minutes)
    restless = _restless_minutes(minutes)
    tremor_phase = rng.uniform(0.0, 2.0 * np.pi, size=(n_minutes, 3))

    for first in range(0, n_minutes, CHUNK_MINUTES):
        last = min(first + CHUNK_MINUTES, n_minutes)
        t = np.arange(first * per_minute, last * per_minute, dtype="float64") / fs
        # The seconds this chunk interpolates between, one past its end.
        lo, hi = first * 60, min(last * 60 + 1, per_second.shape[0])
        seconds = np.arange(lo, hi, dtype="float64")
        direction = np.column_stack([np.interp(t, seconds, per_second[lo:hi, k]) for k in range(3)])
        held = np.repeat(holds[first * 60:last * 60], fs)
        direction[held] = np.repeat(per_second[first * 60:last * 60][holds[first * 60:last * 60]], fs, axis=0)
        direction = _unit(direction)
        span = slice(first, last)
        if restless[span].any():
            # Awake in bed: a fast tremor of the direction, which the sleep
            # scorer's high-passed activity index sees; a rotation, so ENMO
            # does not.
            shake = np.repeat(restless[span], per_minute)
            tremor = AWAKENING_TREMOR * np.sin(
                2.0 * np.pi * np.asarray(TREMOR_HZ) * t[shake, None]
                + np.repeat(tremor_phase[span], per_minute, axis=0)[shake]
            )
            direction[shake] = _unit(direction[shake] + tremor)
        modulation = np.repeat(activity[span], per_minute) * (
            1.0 + MOVEMENT_DEPTH * np.sin(
                2.0 * np.pi * np.repeat(frequency[span], per_minute) * t
                + np.repeat(phase[span], per_minute)
            )
        )
        chunk = direction * (1.0 + modulation)[:, None]
        chunk += rng.normal(0.0, ACC_NOISE_G, size=chunk.shape)
        yield chunk


def temp_c(minutes: pd.DataFrame, rng: np.random.Generator, *, fs: int) -> np.ndarray:
    """Skin temperature, degrees Celsius, two decimals, at ``fs`` Hz.

    The minutes' ``temp_c`` interpolated linearly between minute centres within
    each run of worn (or of off-wrist) minutes, never across the edge between
    them, where the skin's temperature and the room's meet; plus noise of
    :data:`TEMP_NOISE_C`.
    """
    worn = _minute_states(minutes) != _OFF_WRIST
    n_minutes = len(minutes)
    per_minute = 60 * fs
    centres = np.arange(n_minutes, dtype="float64") * 60.0 + 30.0
    temp = minutes["temp_c"].to_numpy(dtype="float64")
    values = np.empty(n_minutes * per_minute)
    for state in (True, False):
        for first, last in _runs(worn == state):
            t = np.arange(first * per_minute, last * per_minute, dtype="float64") / fs
            values[first * per_minute:last * per_minute] = np.interp(
                t, centres[first:last], temp[first:last]
            )
    return _round(values + rng.normal(0.0, TEMP_NOISE_C, size=values.size), 2)


def eda_us(minutes: pd.DataFrame, rng: np.random.Generator, *, fs: int) -> np.ndarray:
    """Skin conductance, microsiemens, six decimals, at ``fs`` Hz.

    Worn: the minutes' tonic ``scl_us`` (interpolated between the centres of
    worn minutes), plus skin conductance responses (:data:`SCR_PER_MINUTE_AWAKE`
    a minute awake, :data:`SCR_PER_MINUTE_ASLEEP` asleep; each a linear rise
    and an exponential decay), plus noise. Off the wrist: 0.0.
    """
    states = _minute_states(minutes)
    n_minutes = len(minutes)
    per_minute = 60 * fs
    n = n_minutes * per_minute
    worn = states != _OFF_WRIST
    t = np.arange(n, dtype="float64") / fs
    centres = np.arange(n_minutes, dtype="float64") * 60.0 + 30.0
    scl = minutes["scl_us"].to_numpy(dtype="float64")
    tonic = np.interp(t, centres[worn], scl[worn]) if worn.any() else np.zeros(n)

    phasic = np.zeros(n)
    asleep = minutes["asleep"].to_numpy(dtype=bool)
    rate = np.where(asleep, SCR_PER_MINUTE_ASLEEP, SCR_PER_MINUTE_AWAKE)
    counts = np.where(worn, rng.poisson(rate), 0)
    onsets = np.repeat(np.arange(n_minutes) * per_minute, counts) + rng.integers(
        0, per_minute, size=int(counts.sum())
    )
    amplitudes = rng.uniform(*SCR_AMPLITUDE_US, size=onsets.size)
    rises = rng.uniform(*SCR_RISE_S, size=onsets.size)
    decays = rng.uniform(*SCR_DECAY_S, size=onsets.size)
    for onset, amplitude, rise, decay in zip(onsets.tolist(), amplitudes, rises, decays):
        span = int(np.ceil((rise + SCR_SPAN_DECAYS * decay) * fs))
        local = np.arange(min(span, n - onset), dtype="float64") / fs
        shape = np.where(local < rise, local / rise, np.exp(-(local - rise) / decay))
        phasic[onset:onset + local.size] += amplitude * shape

    sample_worn = np.repeat(worn, per_minute)
    values = tonic + phasic + rng.normal(0.0, EDA_NOISE_US, size=n)
    values = np.where(sample_worn, np.maximum(values, 0.0), 0.0)
    return _round(values, 6)


def _beat_template(phase: np.ndarray) -> np.ndarray:
    """One beat's shape at ``phase`` in [0, 1), its mean over a beat removed."""
    def wave(centre, width, height):
        return height * np.exp(-0.5 * ((phase - centre) / width) ** 2)

    # The mean of each Gaussian over [0, 1) is its height * width * sqrt(2 pi),
    # to within 1e-9 for these centres and widths.
    mean = sum(h * w * np.sqrt(2.0 * np.pi) for _, w, h in (SYSTOLIC, DIASTOLIC))
    return wave(*SYSTOLIC) + wave(*DIASTOLIC) - mean


def bvp_au(minutes: pd.DataFrame, rng: np.random.Generator, *, fs: int) -> np.ndarray:
    """The pulse wave, arbitrary units, two decimals, at ``fs`` Hz.

    One pulse per beat. Beats follow the minutes' ``hr_bpm``: each interval is
    ``60 / hr_bpm`` of the minute it starts in, with :data:`IBI_JITTER`, held
    in whole microseconds. Off the wrist (``hr_bpm`` null) there is no beat,
    only noise.
    """
    states = _minute_states(minutes)
    n_minutes = len(minutes)
    per_minute = 60 * fs
    n = n_minutes * per_minute
    hr = minutes["hr_bpm"].to_numpy(dtype="float64")
    worn = states != _OFF_WRIST
    minute_us = 60_000_000
    end_us = n_minutes * minute_us

    pulsing = worn & np.isfinite(hr)
    starts: list[int] = []
    ends: list[int] = []
    at = int(rng.integers(0, 1_000_000))
    jitter = rng.normal(0.0, IBI_JITTER, size=int(n_minutes * 220) + 1)
    while at < end_us:
        minute = at // minute_us
        if not pulsing[minute]:
            # No pulse here: the next beat comes at the next worn minute.
            later = np.flatnonzero(pulsing[minute + 1:])
            if later.size == 0:
                break
            at = (minute + 1 + int(later[0])) * minute_us
            continue
        interval = int(round(60_000_000.0 / hr[minute] * (1.0 + jitter[len(starts)])))
        starts.append(at)
        ends.append(at + interval)
        at += interval
    starts_us = np.asarray(starts, dtype="int64")
    ends_us = np.asarray(ends, dtype="int64")
    amplitude = rng.uniform(*BVP_AMPLITUDE) * (
        1.0 + BEAT_AMPLITUDE_SD * rng.normal(size=starts_us.size)
    )

    values = np.empty(n)
    for first in range(0, n_minutes, CHUNK_MINUTES):
        last = min(first + CHUNK_MINUTES, n_minutes)
        sample_us = np.arange(first * per_minute, last * per_minute, dtype="int64") * (1_000_000 // fs)
        which = np.searchsorted(starts_us, sample_us, side="right") - 1
        inside = which >= 0
        inside[inside] = sample_us[inside] < ends_us[which[inside]]
        inside &= np.repeat(pulsing[first:last], per_minute)
        chunk = np.zeros(sample_us.size)
        j = which[inside]
        phase = (sample_us[inside] - starts_us[j]) / (ends_us[j] - starts_us[j])
        chunk[inside] = amplitude[j] * _beat_template(phase)
        noise = np.where(np.repeat(worn[first:last], per_minute), BVP_NOISE_WORN, BVP_NOISE_OFF)
        values[first * per_minute:last * per_minute] = _round(
            chunk + noise * rng.normal(size=sample_us.size), 2
        )
    return values


# --- the root ------------------------------------------------------------------

#: Measured on the reference laptop (Apple M4 Pro): the CSV bytes one hour of a
#: session takes over the four streams (884.1 MB for the default root, eight
#: 41-hour sessions), and the seconds to make and write one session (12.5 s for
#: the default root).
BYTES_PER_SESSION_HOUR: int = 2_695_000
SECONDS_PER_SESSION: float = 1.6

#: Measured likewise: seconds for ``riseup.run.e4`` to process one session,
#: movement only (``--sensors accelerometer``; 22.2 s for the default root) and
#: with every sensor (769 s for the default root).
BUILD_SECONDS_PER_SESSION_MOVEMENT: float = 2.8
BUILD_SECONDS_PER_SESSION_ALL: float = 96.0

#: The streams each session holds, so the files a root holds.
N_STREAMS: int = 4

#: The words a participants column is described by, every one saying the data
#: are invented.
_SYNTHETIC: str = "Synthetic: an invented person, made by RISE UP's demo generator."


def next_start_day(day: pd.Timestamp | str, *, session_hours: int = SESSION_HOURS) -> pd.Timestamp:
    """The first day from ``day`` (a naive midnight) on which a session may start.

    Its weekday is in :data:`START_WEEKDAYS`, and a session starting at
    :data:`SESSION_START_HOUR` that day and lasting ``session_hours`` does not span
    a change of :data:`TIMEZONE`'s UTC offset (a daylight-saving change): the E4
    records UTC, and a session across a change would not be the hours of local
    time it was planned as. Every root of short recordings starts its sessions by
    this rule.
    """
    zone = zoneinfo.ZoneInfo(TIMEZONE)
    day = pd.Timestamp(day).to_pydatetime()
    while True:
        first = (day + dt.timedelta(hours=SESSION_START_HOUR)).replace(tzinfo=zone)
        last = (day + dt.timedelta(hours=SESSION_START_HOUR + session_hours)).replace(tzinfo=zone)
        if day.weekday() in START_WEEKDAYS and first.utcoffset() == last.utcoffset():
            return pd.Timestamp(day)
        day += dt.timedelta(days=1)


def start_days(n_participants: int, *, session_hours: int = SESSION_HOURS) -> list[pd.Timestamp]:
    """Each session's first date, in id order: one a day on :data:`START_WEEKDAYS` from :data:`FIRST_DAY`
    (:func:`next_start_day`, the first allowed day after the previous session's)."""
    days: list[pd.Timestamp] = []
    day = pd.Timestamp(FIRST_DAY)
    while len(days) < n_participants:
        day = next_start_day(day, session_hours=session_hours)
        days.append(day)
        day += pd.Timedelta(days=1)
    return days


def _n_days(session_hours: int) -> int:
    """The calendar days a session touches, from its first."""
    return math.ceil((SESSION_START_HOUR + session_hours) / 24)


def _severity(people: pd.DataFrame, seed: int, n_days: int) -> np.ndarray:
    """``(n_people, n_days)``: 0 for a control; one draw from :data:`CASE_SEVERITY` per case, held."""
    severity = np.zeros((len(people), n_days))
    for i, group in enumerate(people["group"].tolist()):
        if group == cohort.GROUPS[1]:
            draw = cohort.person_rng(seed, STREAMS["severity"], i).uniform(*CASE_SEVERITY)
            severity[i] = round(float(draw), 3)
    return severity


def off_wrist_period(rng: np.random.Generator, *, day0: pd.Timestamp, nights: pd.DataFrame,
                     session_hours: int = SESSION_HOURS) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """A session's one off-wrist period, on the afternoon of its complete day: ``(start, end)``, or ``None``.

    Two draws from ``rng``, in this order: a start, a whole minute in
    :data:`OFF_WRIST_START_MIN` after midnight of the day after ``day0`` (the
    session's first day), and a length, whole minutes in :data:`OFF_WRIST_MINUTES`.
    The start is no sooner than an hour after the planned wake of the night
    beginning on ``day0`` (its row of ``nights``, a person's planned nights, if
    any), so the wrist is still for hours only well away from a night; the end is
    cut at the session's end. A session that ends before the start has none.
    """
    begin = int(rng.integers(OFF_WRIST_START_MIN[0], OFF_WRIST_START_MIN[1] + 1))
    length = int(rng.integers(OFF_WRIST_MINUTES[0], OFF_WRIST_MINUTES[1] + 1))
    day0 = pd.Timestamp(day0)
    start = day0 + pd.Timedelta(days=1, minutes=begin)
    first_night = nights[nights["night_date"] == day0]
    if len(first_night):
        start = max(start, pd.Timestamp(first_night["wake_time"].iloc[0]).ceil("min") + pd.Timedelta(hours=1))
    end_of_session = day0 + pd.Timedelta(hours=SESSION_START_HOUR + session_hours)
    end = min(start + pd.Timedelta(minutes=length), end_of_session)
    return (start, end) if start < end else None


def _events(people: pd.DataFrame, nights: pd.DataFrame, seed: int, *, starts: pd.Series,
            session_hours: int) -> pd.DataFrame:
    """The one off-wrist period of each session (:func:`off_wrist_period`), drawn per person from their own
    ``events`` stream."""
    rows = []
    for i, pid in enumerate(people["participant_id"].tolist()):
        rng = cohort.person_rng(seed, STREAMS["events"], i)
        period = off_wrist_period(rng, day0=starts[pid], nights=nights[nights["participant_id"] == pid],
                                  session_hours=session_hours)
        if period is not None:
            rows.append({"participant_id": pid, "start": period[0], "end": period[1], "kind": "off_wrist"})
    if not rows:
        return minutes_model.empty_events()
    return pd.DataFrame(rows).astype(minutes_model.EVENT_DTYPES)


def _participants(people: pd.DataFrame, scores: np.ndarray) -> pd.DataFrame:
    """One row per recording, sorted by ``participant_id``."""
    frame = pd.DataFrame({
        "participant_id": people["participant_id"].astype("string"),
        "session_id": pd.array([SESSION_ID] * len(people), dtype="string"),
        "timezone": pd.array([TIMEZONE] * len(people), dtype="string"),
        "group": people["group"].astype("string"),
        cohort.SUBTYPE_COLUMN: people[cohort.SUBTYPE_COLUMN].astype("string"),
        "sex": people["sex"].astype("string"),
        "age": people["age"].astype("int64"),
        "symptom_score": np.asarray(scores, dtype="int64"),
    })
    return frame.sort_values("participant_id").reset_index(drop=True)


def _dictionary() -> dict[str, dict[str, t.Any]]:
    """``participants.json``: every column described, each saying the data are synthetic."""
    return {
        "participant_id": {"Description": f"The invented person (sub-demo-NNN). {_SYNTHETIC}"},
        "session_id": {"Description": "The recording: one Empatica E4 session of 41 hours a person "
                                      "(sourcedata/<participant_id>/<session_id>/wearable/)."},
        "timezone": {"Description": "The IANA zone the recording was made in; the E4 records UTC, and the "
                                    "local clock comes from here."},
        "group": {
            "Description": f"The invented person's group. {_SYNTHETIC}",
            "Levels": {
                "control": "Synthetic control: no planted episode.",
                "case": "Synthetic case: lower activity and a higher heart rate planted, with a severity "
                        "held over the recording. No clinical meaning.",
            },
        },
        cohort.SUBTYPE_COLUMN: {
            "Description": f"{cohort.SUBTYPE_WORDS[cohort.SUBTYPE_COLUMN]}. A hidden subtype, independent of "
                           f"group. {_SYNTHETIC}",
            "Levels": {level: f"{cohort.SUBTYPE_WORDS[level]} (synthetic)." for level in cohort.SUBTYPES},
        },
        "sex": {
            "Description": f"The invented person's sex. {_SYNTHETIC}",
            "Levels": {level: f"Synthetic: {level}." for level in cohort.SEXES},
        },
        "age": {"Description": f"The invented person's age. {_SYNTHETIC}", "Format": "integer",
                "Units": "years"},
        "symptom_score": {
            "Description": "A synthetic questionnaire total over the last two weeks, following the planted "
                           "severity. No clinical meaning.",
            "Format": "integer", "Minimum": 0, "Maximum": 27,
        },
    }


def _description(seed: int, n_participants: int) -> dict[str, t.Any]:
    """``dataset_description.json``, its keys in their stated order."""
    version = importlib.metadata.version("riseup")
    return {
        "Name": NAME,
        "DatasetType": "raw",
        "Description": "Invented people and invented data, made by RISE UP's demo generator for learning the "
                       "software. Nobody's data; the effects are planted and have no clinical meaning.",
        "License": "CC-BY-4.0",
        "Authors": ["RISE UP"],
        "HowToAcknowledge": "Synthetic data generated by RISE UP (https://github.com/RISEUP-Lab/riseup), "
                            "Copyright (c) 2026 Imperial College London, CC BY 4.0.",
        "Acronym": ACRONYM,
        "TabularFileFormat": write.TABULAR_FORMAT,
        "DeploymentRegime": "episodic",
        "RISEUPVersion": version,
        "GeneratedBy": [{"Name": "riseup.run.demo", "Version": version,
                         "CodeURL": "https://github.com/RISEUP-Lab/riseup"}],
        riseup.demo.DEMO_KEY: {"kind": "sessions", "seed": seed, "participants": n_participants},
    }


def estimate(n_participants: int) -> dict[str, t.Any]:
    """What a root of ``n_participants`` holds and costs, by arithmetic alone.

    ``bytes`` and ``seconds`` (to make it) are the measured constants above,
    on the reference laptop; ``build_seconds`` the E4 pathway's time to process
    it, movement only and with every sensor.
    """
    sessions = int(n_participants)
    return {
        "participants": int(n_participants),
        "sessions": sessions,
        "files": sessions * N_STREAMS + 3,
        "bytes": sessions * SESSION_HOURS * BYTES_PER_SESSION_HOUR,
        "seconds": round(sessions * SECONDS_PER_SESSION, 1),
        "build_seconds": {
            "accelerometer": round(sessions * BUILD_SECONDS_PER_SESSION_MOVEMENT, 1),
            "all": round(sessions * BUILD_SECONDS_PER_SESSION_ALL, 1),
        },
    }


def next_steps(root: pathlib.Path | str) -> list[str]:
    """What to do with a written sessions root: the E4 pathway's commands, each with its estimated time.

    The root's size is read from its ``dataset_description.json``
    (``riseup.demo.DEMO_KEY``'s ``participants``), the one file of the root
    this reads; the times are :func:`estimate`'s, measured on the reference
    laptop (a mid-range laptop may take several times as long). Each command is
    spelled for this machine's shell (``io.processes.runner_command``).
    """
    root = pathlib.Path(root)
    try:
        description = json.loads((root / canonical.DESCRIPTION_NAME).read_text(encoding="utf-8"))
        n_participants = int(description[riseup.demo.DEMO_KEY]["participants"])
    except (OSError, ValueError, KeyError, TypeError):
        n_participants = N_PARTICIPANTS
    times = estimate(n_participants)["build_seconds"]
    about = riseup.demo.duration_words
    return [
        f"process it, movement only ({about(times['accelerometer'])} on a recent laptop): "
        + processes.runner_command("e4", ["--data-root", str(root), "--sensors", "accelerometer"]),
        f"or with every sensor, skin conductance and pulse too ({about(times['all'])}; needs riseup[e4]): "
        + processes.runner_command("e4", ["--data-root", str(root)]),
        "or in the dashboard: open the folder on the Dataset tab, then Preprocess (Empatica E4).",
    ]


@dataclasses.dataclass(frozen=True)
class SessionPlan:
    """Everything a sessions root is made from, before any signal: pure, and cheap.

    Attributes
    ----------
    seed, session_hours : int
        As given to :func:`plan_sessions`.
    people : pandas.DataFrame
        ``cohort.draw_people``'s frame, its index kept (``minutes.render``
        takes a person's stream from it).
    starts : pandas.Series
        Each session's first date (naive midnight), by ``participant_id``.
    severity : numpy.ndarray
        ``(n_people, n_days)``, held over each session.
    plan : cohort.Plan
        The days and nights planned.
    events : pandas.DataFrame
        The off-wrist periods (``minutes.render``'s events frame).
    """

    seed: int
    session_hours: int
    people: pd.DataFrame
    starts: pd.Series
    severity: np.ndarray
    plan: cohort.Plan
    events: pd.DataFrame

    def session_start(self, i: int) -> pd.Timestamp:
        """Person ``i``'s recording start, naive local time."""
        pid = self.people["participant_id"].iloc[i]
        return self.starts[pid] + pd.Timedelta(hours=SESSION_START_HOUR)

    def minutes(self, i: int) -> pd.DataFrame:
        """Person ``i``'s minutes over their recording (``minutes.render``)."""
        person = self.people.iloc[i]
        pid = person["participant_id"]
        start = self.session_start(i)
        return minutes_model.render(
            person,
            self.plan.days[self.plan.days["participant_id"] == pid],
            self.plan.nights[self.plan.nights["participant_id"] == pid],
            self.events[self.events["participant_id"] == pid],
            start=start, end=start + pd.Timedelta(hours=self.session_hours), seed=self.seed,
        )


def plan_sessions(seed: int = DEFAULT_SEED, *, n_participants: int = N_PARTICIPANTS,
                  session_hours: int = SESSION_HOURS) -> SessionPlan:
    """The people, their plans and their off-wrist periods, as :func:`build` makes them.

    Raises
    ------
    ValueError
        If ``session_hours`` is not a positive whole number, or
        ``n_participants`` not a positive multiple of 4.
    """
    if isinstance(session_hours, bool) or not isinstance(session_hours, int) or session_hours < 1:
        raise ValueError(f"session_hours must be a positive whole number of hours, got {session_hours!r}")
    people = cohort.draw_people(n_participants, seed=seed, id_format=ID_FORMAT)
    ids = people["participant_id"].tolist()
    starts = pd.Series(start_days(len(people), session_hours=session_hours), index=ids)
    n_days = _n_days(session_hours)
    severity = _severity(people, seed, n_days)
    plan = cohort.plan(people, start=starts, n_days=n_days, severity=severity, seed=seed)
    events = _events(people, plan.nights, seed, starts=starts, session_hours=session_hours)
    return SessionPlan(seed, session_hours, people, starts, severity, plan, events)


def build(seed: int = DEFAULT_SEED, *, n_participants: int = N_PARTICIPANTS,
          session_hours: int = SESSION_HOURS) -> DemoRoot:
    """The sessions root, in memory; its recordings made only when iterated.

    Parameters
    ----------
    seed : int, optional
        Every draw's seed.
    n_participants : int, optional
        A positive multiple of 4 (``cohort.draw_people`` refuses another).
    session_hours : int, optional
        Each recording's length, from 20:00 on its first day. Tests pass a
        short one.

    Returns
    -------
    DemoRoot
        ``sourcedata`` set: a callable returning a fresh iterator of
        ``(path, bytes)``, four files a person, made one person at a time.
    """
    # The E4's format is its pathway's knowledge: the writer is the pathway's
    # own fixture generator, imported here only, so importing this module
    # loads no dataset pathway.
    from riseup.preprocessing.datasets.e4 import synthetic as e4

    planned = plan_sessions(seed, n_participants=n_participants, session_hours=session_hours)
    people = planned.people
    scores = cohort.symptom_score(people, planned.severity[:, :1], seed=seed)[:, 0]
    rates = {name: int(rate) for name, rate in e4.RATES_HZ.items()}

    def recordings() -> t.Iterator[tuple[str, bytes]]:
        # The one bar while a root is written: the writer has none of its own over the files.
        for i in tqdm(range(len(people)), desc="Making E4 recordings", unit="recording"):
            rngs = {name: cohort.person_rng(seed, STREAMS[name], i) for name in ("acc", "temp", "eda", "bvp")}
            yield from recording_files(e4, people["participant_id"].iloc[i], planned.session_start(i),
                                       planned.minutes(i), rngs, rates)

    expected = estimate(len(people))
    return DemoRoot(
        kind="sessions",
        seed=seed,
        description=_description(seed, len(people)),
        participants=_participants(people, scores),
        dictionary=_dictionary(),
        settings={
            "kind": "sessions",
            "seed": seed,
            "n_participants": len(people),
            "session_hours": session_hours,
            "session_start_hour": SESSION_START_HOUR,
            "timezone": TIMEZONE,
            "stream_rates_hz": rates,
        },
        sourcedata=recordings,
        summary={
            "participants": len(people),
            "sessions": len(people),
            "hours": session_hours,
            "files": expected["files"],
            "bytes": len(people) * session_hours * BYTES_PER_SESSION_HOUR,
            "build_seconds": expected["build_seconds"],
        },
    )


def recording_files(e4: types.ModuleType, participant_id: str, start: pd.Timestamp, frame: pd.DataFrame,
                    rng: dict[str, np.random.Generator],
                    rates: dict[str, int]) -> t.Iterator[tuple[str, bytes]]:
    """One recording's four files, from its minutes; one stream's arrays in memory at a time.

    ``e4`` is the pathway's fixture generator (``datasets.e4.synthetic``),
    passed in so this module imports it only inside :func:`build`.
    """
    t0_unix = int(pd.Timestamp(start).tz_localize(TIMEZONE).timestamp())
    # Counts of 1/64 g fit an int8; each chunk is converted as it is made.
    counts = np.concatenate([e4.acc_counts(chunk).astype("int8")
                             for chunk in acc_g_chunks(frame, rng["acc"], fs=rates["ACC"])])
    makers = {
        "ACC": lambda: counts,
        "BVP": lambda: bvp_au(frame, rng["bvp"], fs=rates["BVP"]),
        "EDA": lambda: eda_us(frame, rng["eda"], fs=rates["EDA"]),
        "TEMP": lambda: temp_c(frame, rng["temp"], fs=rates["TEMP"]),
    }
    seconds = len(frame) * 60
    for name in e4.RATES_HZ:
        values = makers[name]()
        if len(values) != seconds * rates[name]:
            raise RuntimeError(f"{name}: {len(values)} samples for {seconds} s at {rates[name]} Hz")
        yield e4.stream_path(participant_id, SESSION_ID, name), e4.stream_csv(name, t0_unix, values)
        del values
