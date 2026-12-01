"""The longitudinal demo root: invented people wearing a wristband for months in daily life, as canonical tables.

Shaped like a consumer-wristband cohort: each person wears the band for
:data:`N_DAYS` days, and the root holds what such a device reports, already in
RISE UP's canonical tables (the "bring your own tables" route): hourly steps
and heart rate (``epochs``, at :data:`EPOCH_LENGTH_S`), one row per night
(``intervals``) and one per day (``daily``). The record is cut into
:data:`SESSION_DAYS`-day sessions, each closed by a visit (a participants row
with a symptom score and the mood state that day), so a label can be a
person's, a session's, or a number.

Who is in it
------------
``cohort.draw_people``: two groups (``control``, ``case``) crossed with the
hidden subtype (``cohort.SUBTYPE_COLUMN``), a quarter in each cell. Half the
cases (balanced over the subtype) have one episode, its onset uniform in
:data:`ONSET_DAYS`: severity rises from 0 at onset - 14 to 1 at onset + 14,
holds at 1 for 42-84 days, then falls to 0 over 28 days. Everyone else has
severity 0 throughout. Episodes begin after eight weeks of record, so the
first two visits are never in one.

What goes missing, and why it never tracks the label
----------------------------------------------------
Everyone alike charges the band of an evening every 4-6 days (the device
records nothing), takes it off for a shower most mornings, leaves it off for a
whole night now and then (a constant probability, :data:`NIGHT_OFF_WRIST_P`),
and loses a pulse reading now and then (:data:`HR_GAP_P`). Four **quality
cases** (:data:`QUALITY_CASES`) are each given to one control and one case.

Every effect is planted (``cohort.EFFECTS``) and has no clinical meaning.
"""

from __future__ import annotations

import importlib.metadata
import math
import typing as t
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

import riseup.demo
from riseup.demo import cohort, minutes, write
from riseup.demo.root import DemoRoot
from riseup.preprocessing import provenance, schema
from riseup.preprocessing.io import processes
from riseup.preprocessing.sensors.accelerometer.sleep_episodes import attach_night_qc
from riseup.preprocessing.tables import daily as daily_table
from riseup.preprocessing.tables import epochs as epoch_table

KIND: str = "longitudinal"
N_PARTICIPANTS: int = 120
DEFAULT_SEED: int = 0
N_DAYS: int = 168
#: Six sessions at the default size, ``ses-01`` ... ``ses-06``, each closed by a visit on its last day.
SESSION_DAYS: int = 28
#: A Monday; each person starts 0 to ``START_SPREAD_DAYS - 1`` days later.
FIRST_START: str = "2025-01-06"
START_SPREAD_DAYS: int = 28
ACRONYM: str = "demo_longitudinal"
DEVICE_MODEL: str = "wristband"
SOURCE: str = provenance.compose_source(ACRONYM, DEVICE_MODEL)
EPOCH_LENGTH_S: int = 3600
#: An hour is worn when it holds at least this many minutes of valid pulse rate (``tables.epochs.wear_from_coverage``).
WEAR_MIN_VALID_MINUTES: float = 20.0
#: The chance that a night is spent with the band off: the same for everyone, so missingness never tracks the label.
NIGHT_OFF_WRIST_P: float = 0.05
#: Inclusive.
ONSET_DAYS: tuple[int, int] = (70, 126)
#: An episode is known (its anchor) this many days after onset.
KNOWN_AFTER_DAYS: int = 14
#: A visit's ``mood_state`` is ``episode`` when the visit day's severity reaches this.
EPISODE_SEVERITY: float = 0.5
#: The symptom score summarises the severity of this many days, ending on the visit day.
SCORE_WINDOW_DAYS: int = 14

#: Charging: every 4-6 days, 60-120 minutes, starting 18:00-22:00 (whole minutes, inclusive).
CHARGE_EVERY_DAYS: tuple[int, int] = (4, 6)
CHARGE_MINUTES: tuple[int, int] = (60, 120)
CHARGE_START_MINUTE: tuple[int, int] = (18 * 60, 22 * 60)
#: A shower most mornings: off the wrist for 20-40 minutes, starting within the 20 minutes after waking.
SHOWER_P: float = 0.7
SHOWER_MINUTES: tuple[int, int] = (20, 40)
SHOWER_DELAY_MINUTES: tuple[int, int] = (0, 20)
#: A night off the wrist covers the sleep window and this many minutes either side.
NIGHT_OFF_PAD_MINUTES: int = 15
#: Each worn minute's pulse rate is missing with this probability (a measurement gap, not an event).
HR_GAP_P: float = 0.03

#: The quality cases, each given to one control and one case: the first in id order of each group who has no
#: other quality case and no episode.
QUALITY_CASES: tuple[str, ...] = ("no_hr_sensor", "low_adherence", "lost_device", "early_dropout")
LOW_ADHERENCE_P: float = 0.3
#: Inclusive.
LOST_DEVICE_DAYS: tuple[int, int] = (90, 110)
DROPOUT_DAY: int = 70

#: Stream constants (``cohort.person_rng``): each person's start, the episodes, the events, the pulse gaps.
START_STREAM: int = 301
EPISODE_STREAM: int = 302
EVENTS_STREAM: int = 303
HR_GAP_STREAM: int = 304

#: For :func:`estimate`, measured with the runner on the reference laptop (an Apple M4 Pro) at 40, 120 and 240
#: people over the default 168 days: 4.8, 10.8 and 19.7 s; 0.96, 2.8 and 5.3 MB on disk.
SECONDS_PER_PARTICIPANT: float = 0.075
SECONDS_FIXED: float = 2.0
BYTES_PER_PARTICIPANT: int = 22_300
BYTES_FIXED: int = 95_000
#: The files every longitudinal root holds: the four canonical tables (coverage among them), the build record and
#: the three supplied files.
FILES: int = 8

MINUTES_PER_DAY: int = cohort.MINUTES_PER_DAY
MINUTES_PER_HOUR: int = 60


def session_of_day(day: np.ndarray | int) -> np.ndarray:
    """The 1-based session number of each 0-based day of the record."""
    return np.asarray(day) // SESSION_DAYS + 1


def session_ids(day: np.ndarray) -> np.ndarray:
    """``ses-01`` ... for each 0-based day of the record."""
    return np.array([f"ses-{k:02d}" for k in session_of_day(np.asarray(day))], dtype=object)


def _check_sizes(n_participants: int, n_days: int) -> None:
    if isinstance(n_participants, bool) or n_participants <= 0 or n_participants % 4:
        raise ValueError(f"n_participants must be a positive multiple of 4, got {n_participants}")
    if n_days % SESSION_DAYS or n_days < 2 * SESSION_DAYS:
        raise ValueError(f"n_days must be a multiple of {SESSION_DAYS} and at least {2 * SESSION_DAYS}, got {n_days}")


def starts(people: pd.DataFrame, *, seed: int) -> pd.Series:
    """Each person's first day: :data:`FIRST_START` plus 0 to ``START_SPREAD_DAYS - 1`` days, by participant."""
    first = pd.Timestamp(FIRST_START)
    offsets = [int(cohort.person_rng(seed, START_STREAM, int(i)).integers(0, START_SPREAD_DAYS)) for i in people.index]
    return pd.Series(first + pd.to_timedelta(offsets, unit="D"), index=people["participant_id"].astype(str).to_numpy())


def episodes(people: pd.DataFrame, *, seed: int, n_days: int) -> tuple[np.ndarray, dict[str, int]]:
    """Who has an episode, and its course: the severity array (people x days) and each onset day by participant.

    Half the cases, balanced over the subtype (a subtype's share rounded up for
    the first subtype, down for the second), drawn by a seeded shuffle of each
    subtype's cases; each one's onset uniform in :data:`ONSET_DAYS` and its
    hold in ``cohort.EPISODE_HOLD_DAYS``; its course is ``cohort.episode_severity``. An onset may fall after a short
    record ends.
    """
    rng = cohort.stream_rng(seed, EPISODE_STREAM)
    case = cohort.is_case(people).astype(bool)
    subtype = people[cohort.SUBTYPE_COLUMN].astype(str).to_numpy()
    n_onsets = int(case.sum()) // 2
    chosen: list[int] = []
    for k, level in enumerate(cohort.SUBTYPES):
        rows = np.flatnonzero(case & (subtype == level))
        share = math.ceil(n_onsets / 2) if k == 0 else n_onsets - math.ceil(n_onsets / 2)
        chosen += list(rows[rng.permutation(len(rows))][:share])
    severity = np.zeros((len(people), n_days), dtype="float64")
    onsets: dict[str, int] = {}
    days = np.arange(n_days, dtype="float64")
    for row in sorted(chosen):
        person_rng = cohort.person_rng(seed, EPISODE_STREAM, int(people.index[row]))
        onset = int(person_rng.integers(ONSET_DAYS[0], ONSET_DAYS[1] + 1))
        hold = int(person_rng.integers(cohort.EPISODE_HOLD_DAYS[0], cohort.EPISODE_HOLD_DAYS[1] + 1))
        severity[row] = cohort.episode_severity(days, onset=onset, hold=hold)
        onsets[str(people["participant_id"].iloc[row])] = onset
    return severity, onsets


def quality_cases(people: pd.DataFrame, onsets: t.Mapping[str, int], *,
                  names: t.Sequence[str] = QUALITY_CASES) -> dict[str, list[str]]:
    """Each quality case's people (``names``, in order): one control and one case, the first in id order with no
    other case and no episode (no one in ``onsets``). A case finding no one left (a small cohort) lists fewer."""
    taken: set[str] = set(onsets)
    out: dict[str, list[str]] = {name: [] for name in names}
    ids = people["participant_id"].astype(str).to_numpy()
    groups = people["group"].astype(str).to_numpy()
    for name in names:
        for group in cohort.GROUPS:
            for pid, g in zip(ids, groups):
                if g == group and pid not in taken:
                    out[name].append(pid)
                    taken.add(pid)
                    break
    return out


def events(people: pd.DataFrame, nights: pd.DataFrame, *, start: pd.Series, n_days: int, seed: int,
           cases: t.Mapping[str, t.Sequence[str]]) -> pd.DataFrame:
    """The events frame (``minutes.EVENT_DTYPES``): who is absent or off the wrist, and when.

    Each person draws, in this order (``cohort.person_rng`` on
    :data:`EVENTS_STREAM`): the charging evenings, the morning showers, the
    nights off the wrist; then their quality case's draws, if any. Everyone's
    common draws are made whatever their quality case, so a case changes no
    one's other events.
    """
    case_of = {pid: name for name, pids in cases.items() for pid in pids}
    rows: list[tuple[str, pd.Timestamp, pd.Timestamp, str]] = []
    for index, person in people.iterrows():
        pid = str(person["participant_id"])
        rng = cohort.person_rng(seed, EVENTS_STREAM, int(index))
        first = pd.Timestamp(start.loc[pid])
        end_of_record = first + pd.Timedelta(days=n_days)
        mine = nights[nights["participant_id"].astype(str) == pid]

        def add(a: pd.Timestamp, b: pd.Timestamp, kind: str) -> None:
            a, b = max(a, first), min(b, end_of_record)
            if a < b:
                rows.append((pid, a, b, kind))

        day = 0
        while True:
            day += int(rng.integers(CHARGE_EVERY_DAYS[0], CHARGE_EVERY_DAYS[1] + 1))
            at = int(rng.integers(CHARGE_START_MINUTE[0], CHARGE_START_MINUTE[1] + 1))
            length = int(rng.integers(CHARGE_MINUTES[0], CHARGE_MINUTES[1] + 1))
            if day >= n_days:
                break
            a = first + pd.Timedelta(days=day, minutes=at)
            add(a, a + pd.Timedelta(minutes=length), "absent")
        wakes = pd.DatetimeIndex(mine["wake_time"])
        shower = rng.random(len(wakes)) < SHOWER_P
        delay = rng.integers(SHOWER_DELAY_MINUTES[0], SHOWER_DELAY_MINUTES[1] + 1, size=len(wakes))
        length = rng.integers(SHOWER_MINUTES[0], SHOWER_MINUTES[1] + 1, size=len(wakes))
        for wake, yes, wait, minutes_off in zip(wakes, shower, delay, length):
            if yes:
                a = wake + pd.Timedelta(minutes=int(wait))
                add(a, a + pd.Timedelta(minutes=int(minutes_off)), "off_wrist")
        off_night = rng.random(len(mine)) < NIGHT_OFF_WRIST_P
        pad = pd.Timedelta(minutes=NIGHT_OFF_PAD_MINUTES)
        for onset, wake, yes in zip(pd.DatetimeIndex(mine["sleep_onset"]), wakes, off_night):
            if yes:
                add(onset - pad, wake + pad, "off_wrist")

        case = case_of.get(pid)
        if case == "low_adherence":
            for d in np.flatnonzero(rng.random(n_days) < LOW_ADHERENCE_P):
                a = first + pd.Timedelta(days=int(d))
                add(a, a + pd.Timedelta(days=1), "off_wrist")
        elif case == "lost_device":
            add(first + pd.Timedelta(days=LOST_DEVICE_DAYS[0]), first + pd.Timedelta(days=LOST_DEVICE_DAYS[1] + 1),
                "absent")
        elif case == "early_dropout":
            add(first + pd.Timedelta(days=DROPOUT_DAY), end_of_record, "absent")
    frame = pd.DataFrame(rows, columns=list(minutes.EVENT_DTYPES)).astype(minutes.EVENT_DTYPES)
    return frame.sort_values(["participant_id", "start", "end", "kind"], kind="stable").reset_index(drop=True)


def hourly_epochs(pid: str, mins: pd.DataFrame, *, first: pd.Timestamp, hr_gap: np.ndarray,
                  has_hr_sensor: bool) -> pd.DataFrame:
    """One person's hourly ``epochs`` from their minutes: a row per hour holding at least one recorded minute."""
    n_hours = len(mins) // MINUTES_PER_HOUR
    present = mins["present"].to_numpy().reshape(n_hours, MINUTES_PER_HOUR)
    keep = present.any(axis=1)
    steps = mins["steps"].to_numpy().reshape(n_hours, MINUTES_PER_HOUR).sum(axis=1)
    valid = (mins["worn"].to_numpy() & ~hr_gap).reshape(n_hours, MINUTES_PER_HOUR)
    hr = np.where(valid, mins["hr_bpm"].to_numpy().reshape(n_hours, MINUTES_PER_HOUR), 0.0)
    n_valid = valid.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        hr_avg = np.where(n_valid > 0, np.round(hr.sum(axis=1) / np.maximum(n_valid, 1), 2), np.nan)
    hours = np.flatnonzero(keep)
    n_rows = len(hours)
    if has_hr_sensor:
        coverage = pd.array(n_valid[hours], dtype="Int64")
        hr_values = hr_avg[hours]
    else:
        coverage = pd.array([pd.NA] * n_rows, dtype="Int64")
        hr_values = np.full(n_rows, np.nan)
    wear = epoch_table.wear_from_coverage(coverage, epoch_length_s=EPOCH_LENGTH_S,
                                          min_valid_minutes=WEAR_MIN_VALID_MINUTES)
    nan = np.full(n_rows, np.nan)
    frame = pd.DataFrame({
        "participant_id": pid,
        "session_id": session_ids(hours // 24),
        "timestamp": first + pd.to_timedelta(hours, unit="h"),
        "epoch_length_s": EPOCH_LENGTH_S,
        "enmo": nan, "mad": nan,
        "steps": steps[hours].astype("float64"),
        "hr_avg": hr_values,
        "temp_avg": nan, "eda_scl_mean": nan, "eda_valid_fraction": nan, "eda_scr_count": nan,
        "eda_scr_amplitude_sum": nan, "bvp_quality_mean": nan,
        "n_valid_minutes": coverage,
        "wear_flag": pd.array(wear, dtype="boolean"),
        "sleep_stage": pd.array([pd.NA] * n_rows, dtype="string"),
        "source": SOURCE,
    })
    return frame[schema.EPOCH_COLUMNS].astype(schema.EPOCH_DTYPES)


def nightly_intervals(pid: str, mins: pd.DataFrame, nights: pd.DataFrame, *, first: pd.Timestamp,
                      n_days: int, epochs: pd.DataFrame) -> pd.DataFrame:
    """One person's ``intervals``: a row per planned night inside the record, recorded and worn for at least half
    its window; ``WASO`` the worn minutes awake in the window, ``TST`` the minutes asleep."""
    worn = mins["worn"].to_numpy()
    asleep = mins["asleep"].to_numpy()
    rows = []
    end_minute = n_days * MINUTES_PER_DAY
    for night in nights.itertuples(index=False):
        a = int((night.sleep_onset - first) / pd.Timedelta(minutes=1))
        b = int((night.wake_time - first) / pd.Timedelta(minutes=1))
        if a < 0 or b > end_minute:
            continue
        window = b - a
        n_worn = int(worn[a:b].sum())
        if 2 * n_worn < window:
            continue
        tst = float(asleep[a:b].sum())
        night_day = int((night.night_date - first) / pd.Timedelta(days=1))
        rows.append({
            "participant_id": pid, "session_id": session_ids(np.array([night_day]))[0],
            "night_date": night.night_date, "sleep_onset": night.sleep_onset, "wake_time": night.wake_time,
            "TST": tst, "WASO": float(n_worn) - tst, "sleep_efficiency": round(100.0 * tst / window, 2),
            "midpoint": night.sleep_onset + (night.wake_time - night.sleep_onset) / 2,
        })
    frame = pd.DataFrame(rows, columns=["participant_id", "session_id", "night_date", "sleep_onset", "wake_time",
                                        "TST", "WASO", "sleep_efficiency", "midpoint"])
    for column in ("sleep_latency", "coverage_fraction", "TST_epoch", "WASO_epoch", "sleep_latency_epoch",
                   "sleep_efficiency_epoch", "prv_rmssd_mean", "prv_rmssd_sd", "prv_sdnn_mean", "prv_sdnn_sd"):
        frame[column] = np.nan
    for column in ("prv_n_windows_valid", "prv_n_windows_total", "prv_window_length_s"):
        frame[column] = pd.array([pd.NA] * len(frame), dtype="Int64")
    frame["source"] = SOURCE
    span = (epochs["timestamp"].min(), epochs["timestamp"].max() + pd.Timedelta(seconds=EPOCH_LENGTH_S))
    attach_night_qc(frame, epoch_span=span)
    return frame[schema.SLEEP_EPISODE_COLUMNS].astype(schema.SLEEP_EPISODE_DTYPES)


def participants_frame(people: pd.DataFrame, *, start: pd.Series, severity: np.ndarray, n_days: int, seed: int,
                       cases: t.Mapping[str, t.Sequence[str]]) -> pd.DataFrame:
    """The participants file: one row per visit, on the last day of each session the person reached."""
    dropouts = set(cases.get("early_dropout", ()))
    n_sessions = n_days // SESSION_DAYS
    visit_days = np.arange(1, n_sessions + 1) * SESSION_DAYS - 1
    window = np.stack([severity[:, d - SCORE_WINDOW_DAYS + 1:d + 1].mean(axis=1) for d in visit_days], axis=1)
    scores = cohort.symptom_score(people, np.round(window, 9), seed=seed)
    rows = []
    for row, person in enumerate(people.itertuples(index=False)):
        pid = str(person.participant_id)
        last_day = DROPOUT_DAY - 1 if pid in dropouts else n_days - 1
        for k, day in enumerate(visit_days):
            if day > last_day:
                continue
            rows.append({
                "participant_id": pid, "session_id": f"ses-{k + 1:02d}",
                "timestamp": pd.Timestamp(start.loc[pid]) + pd.Timedelta(days=int(day)), "visit": k + 1,
                "group": person.group, cohort.SUBTYPE_COLUMN: getattr(person, cohort.SUBTYPE_COLUMN),
                "sex": person.sex, "age": int(person.age), "symptom_score": int(scores[row, k]),
                "mood_state": "episode" if severity[row, day] >= EPISODE_SEVERITY else "well",
            })
    dtypes = {"participant_id": "string", "session_id": "string", "timestamp": "datetime64[ns]", "visit": "int64",
              "group": "string", cohort.SUBTYPE_COLUMN: "string", "sex": "string", "age": "int64",
              "symptom_score": "int64", "mood_state": "string"}
    return pd.DataFrame(rows, columns=list(dtypes)).astype(dtypes)


SYNTHETIC: str = "Synthetic: invented by RISE UP's demo generator, nobody's data."


def dictionary(n_sessions: int) -> dict[str, dict[str, t.Any]]:
    """``participants.json``: every column described, each description saying the data are synthetic."""
    return {
        "participant_id": {"Description": f"Participant identifier (invented). {SYNTHETIC}"},
        "session_id": {"Description": f"The {SESSION_DAYS}-day block of the continuous recording this visit closes "
                                      f"(ses-01 to ses-{n_sessions:02d}). {SYNTHETIC}"},
        "timestamp": {"Description": f"Date of the study visit, the last day of its session. {SYNTHETIC}",
                      "Format": "date"},
        "visit": {"Description": f"Visit number, 1 at the end of the first session. {SYNTHETIC}",
                  "Format": "integer", "Minimum": 1, "Maximum": n_sessions},
        "group": {"Description": f"Study group (invented; no clinical meaning). {SYNTHETIC}",
                  "Levels": {"control": "Control (synthetic)", "case": "Case (synthetic)"}},
        cohort.SUBTYPE_COLUMN: {
            "Description": f"{cohort.SUBTYPE_WORDS[cohort.SUBTYPE_COLUMN]}. {SYNTHETIC}",
            "Levels": {level: f"{cohort.SUBTYPE_WORDS[level]} (synthetic)" for level in cohort.SUBTYPES}},
        "sex": {"Description": f"Sex (invented). {SYNTHETIC}",
                "Levels": {"female": "Female (synthetic)", "male": "Male (synthetic)"}},
        "age": {"Description": f"Age at enrolment (invented). {SYNTHETIC}", "Format": "integer", "Units": "years"},
        "symptom_score": {
            "Description": "A synthetic questionnaire total about the last two weeks (0-27, higher is more "
                           f"symptoms), following the planted episode severity; no clinical meaning. {SYNTHETIC}",
            "Format": "integer", "Minimum": 0, "Maximum": cohort.EFFECTS.score_max},
        "mood_state": {"Description": f"Mood state on the visit day (invented). {SYNTHETIC}",
                       "Levels": {"well": "Well (synthetic)", "episode": "In an episode (synthetic)"}},
    }


def riseup_version() -> str:
    """The installed package's version, for the description."""
    return importlib.metadata.version("riseup")


def description(*, seed: int, n_participants: int) -> dict[str, t.Any]:
    """``dataset_description.json``: its keys in the order written."""
    version = riseup_version()
    return {
        "Name": "RISE UP demo dataset: longitudinal (synthetic)",
        "DatasetType": "derivative",
        "Description": ("Invented people and invented data, made by RISE UP's demo generator for learning the "
                        "software. Nobody's data; the effects are planted and have no clinical meaning."),
        "License": "CC-BY-4.0",
        "Authors": ["RISE UP"],
        "HowToAcknowledge": ("Synthetic data generated by RISE UP (https://github.com/RISEUP-Lab/riseup), "
                             "Copyright (c) 2026 Imperial College London, CC BY 4.0."),
        "Acronym": ACRONYM,
        "TabularFileFormat": write.TABULAR_FORMAT,
        "DeploymentRegime": "continuous",
        "RISEUPVersion": version,
        "UnusableColumns": {"intervals": {
            "sleep_latency": "The demo wristband reports no sleep latency: the column is empty on every night."}},
        "GeneratedBy": [{"Name": "riseup.run.demo", "Version": version,
                         "CodeURL": "https://github.com/RISEUP-Lab/riseup"}],
        riseup.demo.DEMO_KEY: {"kind": KIND, "seed": int(seed), "participants": int(n_participants)},
    }


def settings(*, seed: int, n_participants: int, n_days: int) -> dict[str, t.Any]:
    """Every value-deciding setting: the build record's."""
    return {
        "kind": KIND, "seed": int(seed), "n_participants": int(n_participants), "n_days": int(n_days),
        "session_days": SESSION_DAYS, "epoch_length_s": EPOCH_LENGTH_S,
        "wear_min_valid_minutes": WEAR_MIN_VALID_MINUTES, "night_off_wrist_p": NIGHT_OFF_WRIST_P,
        "min_wear_fraction_per_hour": daily_table.DEFAULT_MIN_WEAR_FRACTION_PER_HOUR,
        "min_valid_hours_per_day": daily_table.DEFAULT_MIN_VALID_HOURS_PER_DAY,
        "onset_days": list(ONSET_DAYS), "known_after_days": KNOWN_AFTER_DAYS,
        "subtype": {"column": cohort.SUBTYPE_COLUMN, "levels": list(cohort.SUBTYPES),
                    "shifts": {k: dict(v) for k, v in cohort.SUBTYPE_SHIFTS.items()}},
        "effects": cohort.EFFECTS.as_settings(),
    }


def build(seed: int = DEFAULT_SEED, *, n_participants: int = N_PARTICIPANTS, n_days: int = N_DAYS,
          progress: bool = True) -> DemoRoot:
    """The longitudinal demo root, in memory.

    Parameters
    ----------
    seed : int
        Recorded in the description and the build record.
    n_participants : int
        A positive multiple of 4.
    n_days : int
        A multiple of :data:`SESSION_DAYS`, at least two sessions.
    progress : bool
        Show a progress bar over the people.

    Returns
    -------
    DemoRoot
        ``canonical`` set: ``epochs`` (hourly), ``intervals`` and ``daily``.
    """
    _check_sizes(n_participants, n_days)
    people = cohort.draw_people(n_participants, seed=seed, id_format="demo-{:03d}")
    start = starts(people, seed=seed)
    severity, onsets = episodes(people, seed=seed, n_days=n_days)
    cases = quality_cases(people, onsets)
    no_sensor = set(cases["no_hr_sensor"])
    the_plan = cohort.plan(people, start=start, n_days=n_days, severity=severity, seed=seed)
    the_events = events(people, the_plan.nights, start=start, n_days=n_days, seed=seed, cases=cases)
    epochs, intervals, daily = [], [], []
    days_by = dict(tuple(the_plan.days.groupby("participant_id", sort=False)))
    nights_by = dict(tuple(the_plan.nights.groupby("participant_id", sort=False)))
    events_by = dict(tuple(the_events.groupby("participant_id", sort=False)))
    for index, person in tqdm(people.iterrows(), total=len(people), desc="Demo people", disable=not progress):
        pid = str(person["participant_id"])
        first = pd.Timestamp(start.loc[pid])
        mins = minutes.render(person, days_by[pid], nights_by[pid], events_by.get(pid, minutes.empty_events()),
                              start=first, end=first + pd.Timedelta(days=n_days), seed=seed)
        hr_gap = cohort.person_rng(seed, HR_GAP_STREAM, int(index)).random(len(mins)) < HR_GAP_P
        person_epochs = hourly_epochs(pid, mins, first=first, hr_gap=hr_gap, has_hr_sensor=pid not in no_sensor)
        epochs.append(person_epochs)
        intervals.append(nightly_intervals(pid, mins, nights_by[pid], first=first, n_days=n_days,
                                           epochs=person_epochs))
        daily.append(daily_table.build_daily_table(person_epochs, signal_column="steps"))
    canonical = {
        "epochs": pd.concat(epochs, ignore_index=True).astype(schema.EPOCH_DTYPES),
        "intervals": pd.concat(intervals, ignore_index=True).astype(schema.SLEEP_EPISODE_DTYPES),
        "daily": pd.concat(daily, ignore_index=True).astype(schema.DAILY_DTYPES),
    }
    participants = participants_frame(people, start=start, severity=severity, n_days=n_days, seed=seed, cases=cases)
    n_sessions = n_days // SESSION_DAYS
    summary = {
        "participants": int(n_participants), "sessions": int(len(participants)), "days": int(n_days),
        "onsets": {pid: int(day) for pid, day in sorted(onsets.items()) if day < n_days},  # inside the record
        "quality_cases": {name: list(pids) for name, pids in cases.items()},
    }
    return DemoRoot(kind=KIND, seed=int(seed), description=description(seed=seed, n_participants=n_participants),
                    participants=participants, dictionary=dictionary(n_sessions),
                    settings=settings(seed=seed, n_participants=n_participants, n_days=n_days),
                    canonical=canonical, summary=summary)


def next_steps(root: Path | str) -> list[str]:
    """What to do with a written root, for the runner's last lines; the command spelled for this machine's shell
    (``io.processes.runner_command``)."""
    return [f"check it: {processes.runner_command('check_tables', ['--data-root', str(root)])}",
            f"explore and model it: start the dashboard (riseup-dashboard) and open {root} on the Dataset tab"]


def _dropouts(n_participants: int) -> int:
    """How many people :func:`quality_cases` makes early dropouts: one control and one case wherever the cohort
    has them free, a group's quality cases being its first people without an episode (half the cases have one)."""
    k = QUALITY_CASES.index("early_dropout")
    cases = int(n_participants) // 2
    return int(k < cases) + int(k < cases - cases // 2)


def estimate(n_participants: int) -> dict[str, t.Any]:
    """What a root of ``n_participants`` people at the default length holds and costs, from measured constants;
    generates nothing. ``sessions`` is the participants file's rows, one a visit: every session's, less the visits
    the early dropouts miss. ``seconds`` is on the reference laptop (an Apple M4 Pro)."""
    n_sessions = N_DAYS // SESSION_DAYS
    kept = sum(1 for k in range(1, n_sessions + 1) if k * SESSION_DAYS - 1 < DROPOUT_DAY)
    return {
        "participants": int(n_participants),
        "sessions": int(n_participants) * n_sessions - _dropouts(n_participants) * (n_sessions - kept),
        "files": FILES,
        "bytes": BYTES_FIXED + int(n_participants) * BYTES_PER_PARTICIPANT,
        "seconds": round(SECONDS_FIXED + int(n_participants) * SECONDS_PER_PARTICIPANT, 1),
    }


__all__ = [
    "ACRONYM",
    "DEFAULT_SEED",
    "DEVICE_MODEL",
    "EPOCH_LENGTH_S",
    "FIRST_START",
    "KIND",
    "KNOWN_AFTER_DAYS",
    "NIGHT_OFF_WRIST_P",
    "N_DAYS",
    "N_PARTICIPANTS",
    "ONSET_DAYS",
    "QUALITY_CASES",
    "SESSION_DAYS",
    "SOURCE",
    "WEAR_MIN_VALID_MINUTES",
    "build",
    "description",
    "dictionary",
    "episodes",
    "estimate",
    "events",
    "next_steps",
    "participants_frame",
    "quality_cases",
    "settings",
    "starts",
]
