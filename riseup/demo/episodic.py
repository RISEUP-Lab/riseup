"""The episodic demo root: invented people wearing an E4-like wristband at four visits, as canonical tables.

Shaped like an Empatica E4 study with repeated visits: each person wears the
wristband for one 41-hour **deployment** at each of :data:`N_VISITS` visits,
:data:`VISIT_EVERY_DAYS` days apart, and nothing is recorded between visits.
The root holds what the E4 pathway (``python -m riseup.run.e4``) writes from
such recordings, already made: minute epochs of movement, heart rate, skin
temperature, skin conductance and pulse quality (and their hourly aggregate),
one row per night with its pulse-rate variability, and one row per day. So an
episodic study can be explored and modelled with no processing; the sessions
root (``riseup.demo.sessions``) is the same kind of study as raw recordings.

The tables keep the pathway's **contract** (its tables, columns, dtypes, the
pattern of missing values, and values of the same order), not its method:
values are rendered from the shared cohort model (``cohort.plan``,
``minutes.render``) by the rules below, and the tables are built by the
package's own builders, the ones the pathway calls
(``sleep_episodes.aggregate_sleep_episodes``, ``tables.epochs.aggregate_epochs``,
``tables.daily.build_daily_table``).

Who is in it
------------
``cohort.draw_people``: two groups crossed with the hidden subtype, a quarter in
each cell. **Every case has one episode**, its onset anywhere in
:data:`ONSET_DAYS` around the first visit (so it may be under way at enrolment,
or begin after the last visit), with the cohort model's course
(``cohort.episode_severity``): about four in ten of the cases' visits fall in
one, and an episode meets each visit with about the same chance. Controls have
none. Every case having an episode is where this root differs from the
longitudinal one, where half the cases do: here a case-against-control
difference mixes a trait and a state.

What it does not imitate
------------------------
The pathway reads the last 45 to 60 minutes of an off-wrist stretch as worn,
reads ENMO about 1.5 mg below the planted movement, puts each night's onset
some seconds after the planted minute, finds about half of the planted time
awake in a night, and reports tonic skin conductance about 4.7 % above the
tonic level (the responses lift the epoch's mean). Here the planted values
stand: ``wear_flag`` is the minute's truth, and ``eda_scl_mean`` the minute's
tonic level.

What goes missing
-----------------
One off-wrist period of about three hours in the afternoon of each deployment's
complete day (``sessions.off_wrist_period``), the same for everyone, and one
quality case: one control and one case miss their last visit
(:data:`QUALITY_CASES`). An E4 records without a break while it is on.

Every effect is planted (``cohort.EFFECTS``) and has no clinical meaning.
"""

from __future__ import annotations

import math
import typing as t
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

import riseup.demo
from riseup.demo import cohort, longitudinal, minutes, sessions, write
from riseup.demo.root import DemoRoot
from riseup.preprocessing import provenance, schema
from riseup.preprocessing.io import processes
from riseup.preprocessing.sensors.accelerometer import sleep_episodes
from riseup.preprocessing.sensors.bvp import prv
from riseup.preprocessing.sensors.eda import quality as eda_quality
from riseup.preprocessing.tables import daily as daily_table
from riseup.preprocessing.tables import epochs as epoch_table

KIND: str = "episodic"
#: Twenty people in each (group, subtype) cell. Measured: at 40 people the clustering and the regression were
#: unstable from seed to seed; at 80 every analysis clears its floor on seeds 0-4.
N_PARTICIPANTS: int = 80
DEFAULT_SEED: int = 0
#: Deployments a person: ``ses-01`` ... ``ses-04``, a visit at the start of each.
N_VISITS: int = 4
#: Four weeks, so every deployment of a person starts on the same weekday.
VISIT_EVERY_DAYS: int = 28
#: A deployment runs from this hour of the visit day for :data:`SESSION_HOURS` hours, to 13:00 two days later: one
#: complete calendar day and two complete nights, past the sleep detector's noon boundary (the sessions root's).
#: A planned night running past the end has no night row, though its minutes keep their sleep stages.
SESSION_START_HOUR: int = sessions.SESSION_START_HOUR
SESSION_HOURS: int = sessions.SESSION_HOURS
#: A Monday; each person's first visit is 0 to ``START_SPREAD_DAYS - 1`` days later, then moved on to the next day a
#: session may start (``sessions.next_start_day``: Sunday to Wednesday, so no deployment holds a Friday or Saturday
#: night, whose later sleep could reach past noon).
FIRST_DAY: str = "2025-02-03"
START_SPREAD_DAYS: int = 28
#: The calendar days the deployments touch, from the first visit's: days 0 to 86.
SPAN_DAYS: int = (N_VISITS - 1) * VISIT_EVERY_DAYS + math.ceil((SESSION_START_HOUR + SESSION_HOURS) / 24)
ID_FORMAT: str = sessions.ID_FORMAT
ACRONYM: str = "demo_episodic"
DEVICE_MODEL: str = "E4"
SOURCE: str = provenance.compose_source(ACRONYM, DEVICE_MODEL)
#: The E4 pathway's default resolutions: minute epochs (``--epoch-length-s``) and their hourly aggregate
#: (``--aggregate-to``).
EPOCH_LENGTH_S: int = 60
AGGREGATE_TO_S: int = 3600
#: An episode's onset, days from the first visit, inclusive: over 32 weeks centred on it, so episodes spread evenly
#: over the four visits and the visit's number predicts little about the mood state.
ONSET_DAYS: tuple[int, int] = (-112, 112)
#: One control and one case, the first in id order of each group, miss their last visit.
QUALITY_CASES: tuple[str, ...] = ("missed_visit",)
#: The summary's words for when a listed episode is seen (the runner's line).
EPISODES_WHEN: str = "at a visit"

#: The one-day feature sets that suit the root, in ``riseup.run.windowing``'s terms: minute epochs; one-day windows,
#: since a deployment holds one complete day; no gap bridged, since every gap is a month between visits; the
#: descriptive features over worn minutes; the hour's wear from ``wear_flag``; no ceiling on these signals; and each
#: signal's own cosinor transform (unused: a one-day window is too short for the circadian features).
FEATURE_SIGNALS: tuple[str, ...] = ("enmo", "hr_avg", "eda_scl_mean")
FEATURE_ARGS: tuple[str, ...] = (
    "--epoch-length-s", str(EPOCH_LENGTH_S), "--signal-column", ",".join(FEATURE_SIGNALS),
    "--window-length", "1", "--window-step-size", "1", "--max-gap-days", "0", "--descriptive-gate", "worn",
    "--hourly-wear-rule", "flag", "--max-signal-value", "none",
    "--cosinor-transform", "enmo=log_mg_plus_1,hr_avg=raw,eda_scl_mean=raw",
)

#: Stream constants (``cohort.person_rng``): each person's first visit, the episodes, the off-wrist periods, the
#: epochs' own draws (skin conductance responses and pulse quality).
STREAMS: dict[str, int] = {"start": 501, "episode": 502, "events": 503, "epochs": 504}

# --- the value rules ---------------------------------------------------------------------------------------------
# Each measured against the E4 pathway's tables of a processed sessions root (four 41-hour recordings, every sensor,
# its defaults), joined minute by minute to the minutes the recordings were made from.

#: MAD, g: ``MAD_PER_G * activity_g`` plus a floor by wear. Fitted on worn minutes: 0.4956 x activity + 0.00174
#: (r 0.997); a still device off the wrist: 8.5e-5 to 3.5e-4 g (median 1.7e-4).
MAD_PER_G: float = 0.5
MAD_FLOOR_G: dict[str, float] = {"worn": 0.0017, "not_worn": 0.00013}
#: Skin conductance is valid where the wrist is worn and the skin temperature lies in this range (Kleckner's rule 3,
#: at the pathway's default): measured, every worn minute with no conductance read below 30 degrees C, after re-wear.
EDA_TEMPERATURE_RANGE_C: tuple[float, float] = tuple(eda_quality.DEFAULT_TEMPERATURE_RANGE_C)
#: ``temp_avg`` keeps the minutes whose skin temperature lies in this range and is missing in the others, the
#: pathway's rule for a skin sensor (``sensors_extraction.SKIN_TEMPERATURE_RANGE_C``): off the wrist the band reads
#: the room. Written out rather than imported, since the demo imports no pipeline module; a test holds the two
#: equal.
TEMP_AVG_RANGE_C: tuple[float, float] = (25.0, 40.0)
#: Pulse quality, worn: ``max(BVP_QUALITY_FLOOR, BVP_QUALITY_TOP - BVP_QUALITY_SCALE * E)``, ``E`` exponential with
#: mean 1 (median 0.984, 5th percentile 0.938). Measured: median 0.987, 5th percentile 0.952, least 0.57.
BVP_QUALITY_TOP: float = 0.998
BVP_QUALITY_SCALE: float = 0.02
BVP_QUALITY_FLOOR: float = 0.5
#: Nocturnal pulse-rate variability from the night's beat interval (IBI = 60,000 / the mean pulse rate of its asleep
#: minutes, ms): each mean a share of the IBI, each SD a share of its mean. Measured on eight nights: RMSSD 0.0300 to
#: 0.0307 of the IBI, its SD 0.063 to 0.071 of its mean; SDNN 0.0289 to 0.0305, its SD 0.20 to 0.27. Windows of the
#: pathway's default length, every one valid.
PRV_WINDOW_LENGTH_S: int = prv.DEFAULT_WINDOW_LENGTH_S
PRV_PER_IBI: dict[str, float] = {"rmssd": 0.0303, "sdnn": 0.0297}
PRV_SD_SHARE: dict[str, float] = {"rmssd": 0.066, "sdnn": 0.23}

#: For :func:`estimate`, measured with the runner on the reference laptop (an Apple M4 Pro) at 40, 80 and 160
#: people: 6.3, 10.6 and 18.2 s (while other work loaded it); 8.3, 15.5 and 30.9 MB on disk.
SECONDS_FIXED: float = 2.4
SECONDS_PER_PARTICIPANT: float = 0.099
BYTES_FIXED: int = 569_000
BYTES_PER_PARTICIPANT: int = 189_000
#: The files every episodic root holds: two epochs tables, their two coverage tables, intervals, daily, the build
#: record and the three supplied files.
FILES: int = 10

#: The day indices severity is evaluated on: from the first visit's score window to the last deployment's last day.
SEVERITY_DAYS: np.ndarray = np.arange(1 - longitudinal.SCORE_WINDOW_DAYS, SPAN_DAYS)


def severity_column(day: int) -> int:
    """The column of :data:`SEVERITY_DAYS` holding day index ``day``."""
    return int(day) + longitudinal.SCORE_WINDOW_DAYS - 1


def _check_size(n_participants: int) -> None:
    if isinstance(n_participants, bool) or n_participants <= 0 or n_participants % 4:
        raise ValueError(f"n_participants must be a positive multiple of 4, got {n_participants}")


def first_visits(people: pd.DataFrame, *, seed: int) -> pd.Series:
    """Each person's first visit, by participant: :data:`FIRST_DAY` plus 0 to ``START_SPREAD_DAYS - 1`` days, moved
    on to the next day a session may start (``sessions.next_start_day``)."""
    first = pd.Timestamp(FIRST_DAY)
    days = []
    for i in people.index:
        offset = int(cohort.person_rng(seed, STREAMS["start"], int(i)).integers(0, START_SPREAD_DAYS))
        days.append(sessions.next_start_day(first + pd.Timedelta(offset, "D"), session_hours=SESSION_HOURS))
    return pd.Series(days, index=people["participant_id"].astype(str).to_numpy())


def visit_days(first: pd.Timestamp, n_visits: int = N_VISITS) -> list[pd.Timestamp]:
    """The visit dates from a first visit: one every :data:`VISIT_EVERY_DAYS` days."""
    return [pd.Timestamp(first) + pd.Timedelta(k * VISIT_EVERY_DAYS, "D") for k in range(n_visits)]


def episodes(people: pd.DataFrame, *, seed: int) -> tuple[np.ndarray, dict[str, int]]:
    """Every case's episode: the severity array (people x :data:`SEVERITY_DAYS`) and each onset day by participant.

    Each case draws, from its own ``episode`` stream, an onset (a whole day in
    :data:`ONSET_DAYS`) and then a hold (``cohort.EPISODE_HOLD_DAYS``); the course
    is ``cohort.episode_severity``. Controls have severity 0.
    """
    severity = np.zeros((len(people), len(SEVERITY_DAYS)), dtype="float64")
    onsets: dict[str, int] = {}
    case = cohort.is_case(people).astype(bool)
    days = SEVERITY_DAYS.astype("float64")
    for row, index in enumerate(people.index):
        if not case[row]:
            continue
        rng = cohort.person_rng(seed, STREAMS["episode"], int(index))
        onset = int(rng.integers(ONSET_DAYS[0], ONSET_DAYS[1] + 1))
        hold = int(rng.integers(cohort.EPISODE_HOLD_DAYS[0], cohort.EPISODE_HOLD_DAYS[1] + 1))
        severity[row] = cohort.episode_severity(days, onset=onset, hold=hold)
        onsets[str(people["participant_id"].iloc[row])] = onset
    return severity, onsets


def events(people: pd.DataFrame, nights: pd.DataFrame, *, visits: t.Mapping[str, t.Sequence[pd.Timestamp]],
           seed: int) -> pd.DataFrame:
    """The events frame (``minutes.EVENT_DTYPES``): one off-wrist period per deployment, drawn per person from their
    ``events`` stream in visit order (``sessions.off_wrist_period``, two draws each)."""
    rows = []
    for index, person in people.iterrows():
        pid = str(person["participant_id"])
        rng = cohort.person_rng(seed, STREAMS["events"], int(index))
        mine = nights[nights["participant_id"].astype(str) == pid]
        for day0 in visits[pid]:
            period = sessions.off_wrist_period(rng, day0=day0, nights=mine, session_hours=SESSION_HOURS)
            if period is not None:
                rows.append((pid, period[0], period[1], "off_wrist"))
    frame = pd.DataFrame(rows, columns=list(minutes.EVENT_DTYPES)).astype(minutes.EVENT_DTYPES)
    return frame.sort_values(["participant_id", "start"], kind="stable").reset_index(drop=True)


def session_id(k: int) -> str:
    """The store's session of the ``k``-th (0-based) deployment: ``ses-01`` ..."""
    return f"ses-{k + 1:02d}"


def epochs_60s(pid: str, mins: pd.DataFrame, *, session: str, rng: np.random.Generator) -> pd.DataFrame:
    """One deployment's minute epochs, from its minutes (the value rules in the module's constants).

    ``rng`` (the person's ``epochs`` stream) draws, in this order: a skin
    conductance response count for every minute, the responses' amplitudes, and a
    pulse-quality exponential for every minute.
    """
    n = len(mins)
    worn = mins["worn"].to_numpy(dtype=bool)
    asleep = mins["asleep"].to_numpy(dtype=bool)
    in_window = mins["in_sleep_window"].to_numpy(dtype=bool)
    activity = mins["activity_g"].to_numpy(dtype="float64")
    temp = mins["temp_c"].to_numpy(dtype="float64")
    low, high = EDA_TEMPERATURE_RANGE_C
    eda_valid = worn & (temp >= low) & (temp <= high)
    rate = np.where(asleep, sessions.SCR_PER_MINUTE_ASLEEP, sessions.SCR_PER_MINUTE_AWAKE)
    counts = np.where(eda_valid, rng.poisson(rate), 0).astype("int64")
    amplitudes = rng.uniform(*sessions.SCR_AMPLITUDE_US, size=int(counts.sum()))
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    sums = np.where(counts > 0, np.add.reduceat(np.append(amplitudes, 0.0), starts), 0.0)
    quality = np.maximum(BVP_QUALITY_FLOOR, BVP_QUALITY_TOP - BVP_QUALITY_SCALE * rng.exponential(size=n))
    stage = np.where(in_window & asleep, "asleep", np.where(in_window, "awake_in_spt", "wake")).astype(object)
    stage[~worn] = None
    floor = np.where(worn, MAD_FLOOR_G["worn"], MAD_FLOOR_G["not_worn"])
    frame = pd.DataFrame({
        "participant_id": pid,
        "session_id": session,
        "timestamp": mins["timestamp"].to_numpy(),
        "epoch_length_s": EPOCH_LENGTH_S,
        "enmo": activity,
        "mad": np.round(MAD_PER_G * activity + floor, 6),
        "steps": np.nan,
        "hr_avg": np.where(worn, mins["hr_bpm"].to_numpy(dtype="float64"), np.nan),
        "temp_avg": np.where((temp >= TEMP_AVG_RANGE_C[0]) & (temp <= TEMP_AVG_RANGE_C[1]), temp, np.nan),
        "eda_scl_mean": np.where(eda_valid, mins["scl_us"].to_numpy(dtype="float64"), np.nan),
        "eda_valid_fraction": np.where(eda_valid, 1.0, 0.0),
        "eda_scr_count": np.where(eda_valid, counts, np.nan).astype("float64"),
        "eda_scr_amplitude_sum": np.where(eda_valid, np.round(sums, 6), np.nan),
        "bvp_quality_mean": np.where(worn, np.round(quality, 4), np.nan),
        "n_valid_minutes": pd.array([pd.NA] * n, dtype="Int64"),
        "wear_flag": pd.array(worn, dtype="boolean"),
        "sleep_stage": pd.array(stage, dtype="string"),
        "source": SOURCE,
    })
    return frame[schema.EPOCH_COLUMNS].astype(schema.EPOCH_DTYPES)


def nightly(mins: pd.DataFrame, nights: pd.DataFrame, *, session: str) -> pd.DataFrame:
    """The sleep detector's per-night frame for one deployment, from the plan: one row per planned night whose window
    lies wholly inside the deployment, with the endpoints and the pulse-rate variability
    ``sleep_episodes.aggregate_sleep_episodes`` reads.

    The pulse-rate variability comes from the heart rate of the night's worn, asleep minutes. A night with none
    has none: its means and spreads are missing and ``prv_n_windows_valid`` is 0, the rule the sensor pipeline
    keeps for a night with no valid window (``sensors.bvp.prv``)."""
    first = pd.Timestamp(mins["timestamp"].iloc[0])
    end = pd.Timestamp(mins["timestamp"].iloc[-1]) + pd.Timedelta(1, "min")
    worn = mins["worn"].to_numpy(dtype=bool)
    asleep = mins["asleep"].to_numpy(dtype=bool)
    hr = mins["hr_bpm"].to_numpy(dtype="float64")
    rows = []
    for night in nights.itertuples(index=False):
        onset, wake = pd.Timestamp(night.sleep_onset), pd.Timestamp(night.wake_time)
        if onset < first or wake > end:
            continue
        a = int((onset - first).total_seconds() // 60)
        b = int((wake - first).total_seconds() // 60)
        window = b - a
        sleep = asleep[a:b]
        tst = float(sleep.sum())
        n_windows = (window * 60) // PRV_WINDOW_LENGTH_S
        beats = hr[a:b][sleep & worn[a:b]]
        measured = beats.size > 0
        ibi = 60_000.0 / float(np.mean(beats)) if measured else float("nan")
        rmssd = PRV_PER_IBI["rmssd"] * ibi
        sdnn = PRV_PER_IBI["sdnn"] * ibi
        rows.append({
            "night_date": pd.Timestamp(night.night_date), "tso_start": onset, "tso_end": wake,
            "tso_duration_min": float(window), "total_sleep_time": tst,
            "wake_after_sleep_onset": float((worn[a:b] & ~sleep).sum()),
            "sleep_onset_latency": float(np.argmax(sleep)) if sleep.any() else float("nan"),
            "percent_time_asleep": round(100.0 * tst / window, 3),
            "prv_rmssd_mean": round(rmssd, 3), "prv_rmssd_sd": round(PRV_SD_SHARE["rmssd"] * rmssd, 3),
            "prv_sdnn_mean": round(sdnn, 3), "prv_sdnn_sd": round(PRV_SD_SHARE["sdnn"] * sdnn, 3),
            "prv_n_windows_valid": int(n_windows) if measured else 0, "prv_n_windows_total": int(n_windows),
            "prv_window_length_s": PRV_WINDOW_LENGTH_S,
            "session_id": session,
        })
    return pd.DataFrame(rows)


def participants_frame(people: pd.DataFrame, *, visits: t.Mapping[str, t.Sequence[pd.Timestamp]],
                       severity: np.ndarray, seed: int) -> pd.DataFrame:
    """The participants file: one row per deployment, a visit at its start.

    ``symptom_score`` is ``cohort.symptom_score`` of the mean severity over the 14
    days ending on the visit day (rounded to 9 decimals), drawn for all
    :data:`N_VISITS` visits of every person, so a person who misses one draws the
    same scores for the others; ``mood_state`` is ``episode`` where the visit day's
    severity reaches ``longitudinal.EPISODE_SEVERITY``.
    """
    window = longitudinal.SCORE_WINDOW_DAYS
    visit_index = np.arange(N_VISITS) * VISIT_EVERY_DAYS
    means = np.stack([severity[:, severity_column(d) - window + 1:severity_column(d) + 1].mean(axis=1)
                      for d in visit_index], axis=1)
    scores = cohort.symptom_score(people, np.round(means, 9), seed=seed)
    rows = []
    for row, person in enumerate(people.itertuples(index=False)):
        pid = str(person.participant_id)
        for k, day in enumerate(visits[pid]):
            rows.append({
                "participant_id": pid, "session_id": session_id(k), "timestamp": day, "visit": k + 1,
                "group": person.group, cohort.SUBTYPE_COLUMN: getattr(person, cohort.SUBTYPE_COLUMN),
                "sex": person.sex, "age": int(person.age), "symptom_score": int(scores[row, k]),
                "mood_state": ("episode" if severity[row, severity_column(visit_index[k])]
                               >= longitudinal.EPISODE_SEVERITY else "well"),
            })
    dtypes = {"participant_id": "string", "session_id": "string", "timestamp": "datetime64[ns]", "visit": "int64",
              "group": "string", cohort.SUBTYPE_COLUMN: "string", "sex": "string", "age": "int64",
              "symptom_score": "int64", "mood_state": "string"}
    frame = pd.DataFrame(rows, columns=list(dtypes)).astype(dtypes)
    return frame.sort_values(["participant_id", "session_id"], kind="stable").reset_index(drop=True)


def dictionary() -> dict[str, dict[str, t.Any]]:
    """``participants.json``: every column described, each description saying the data are synthetic."""
    synthetic = longitudinal.SYNTHETIC
    return {
        "participant_id": {"Description": f"Participant identifier (invented). {synthetic}"},
        "session_id": {"Description": f"The 41-hour wristband recording that starts at this visit (ses-01 to "
                                      f"ses-{N_VISITS:02d}). {synthetic}"},
        "timestamp": {"Description": f"Date of the study visit, the recording's first day. {synthetic}",
                      "Format": "date"},
        "visit": {"Description": f"Visit number, one every four weeks. {synthetic}", "Format": "integer",
                  "Minimum": 1, "Maximum": N_VISITS},
        "group": {"Description": f"Study group (invented; no clinical meaning). {synthetic}",
                  "Levels": {"control": "Control (synthetic)", "case": "Case (synthetic)"}},
        cohort.SUBTYPE_COLUMN: {
            "Description": f"{cohort.SUBTYPE_WORDS[cohort.SUBTYPE_COLUMN]}. {synthetic}",
            "Levels": {level: f"{cohort.SUBTYPE_WORDS[level]} (synthetic)" for level in cohort.SUBTYPES}},
        "sex": {"Description": f"Sex (invented). {synthetic}",
                "Levels": {"female": "Female (synthetic)", "male": "Male (synthetic)"}},
        "age": {"Description": f"Age at enrolment (invented). {synthetic}", "Format": "integer", "Units": "years"},
        "symptom_score": {
            "Description": "A synthetic questionnaire total about the two weeks before the visit (0-27, higher is "
                           f"more symptoms), following the planted episode severity; no clinical meaning. {synthetic}",
            "Format": "integer", "Minimum": 0, "Maximum": cohort.EFFECTS.score_max},
        "mood_state": {"Description": f"Mood state on the visit day (invented). {synthetic}",
                       "Levels": {"well": "Well (synthetic)", "episode": "In an episode (synthetic)"}},
    }


def description(*, seed: int, n_participants: int) -> dict[str, t.Any]:
    """``dataset_description.json``: its keys in the order written (the longitudinal root's), what every demo root
    says of itself (``riseup.demo.description_about``) after ``DatasetType``."""
    return {
        "Name": "RISE UP demo dataset: episodic (synthetic)",
        "DatasetType": "derivative",
        **riseup.demo.description_about(),
        "Acronym": ACRONYM,
        "TabularFileFormat": write.TABULAR_FORMAT,
        "DeploymentRegime": "episodic",
        "RISEUPVersion": riseup.demo.version(),
        "UnusableColumns": {"intervals": {
            "sleep_latency": "The demo's nights begin asleep: sleep latency is 0 on every night."}},
        "GeneratedBy": riseup.demo.generated_by(),
        riseup.demo.DEMO_KEY: {"kind": KIND, "seed": int(seed), "participants": int(n_participants)},
    }


def settings(*, seed: int, n_participants: int) -> dict[str, t.Any]:
    """Every value-deciding setting: the build record's."""
    return {
        "kind": KIND, "seed": int(seed), "n_participants": int(n_participants), "n_visits": N_VISITS,
        "visit_every_days": VISIT_EVERY_DAYS, "session_start_hour": SESSION_START_HOUR,
        "session_hours": SESSION_HOURS, "first_day": FIRST_DAY, "start_spread_days": START_SPREAD_DAYS,
        "start_weekdays": list(sessions.START_WEEKDAYS), "epoch_length_s": EPOCH_LENGTH_S,
        "aggregate_to_s": AGGREGATE_TO_S, "onset_days": list(ONSET_DAYS),
        "episode": {"ramp_days": cohort.EPISODE_RAMP_DAYS, "hold_days": list(cohort.EPISODE_HOLD_DAYS),
                    "recovery_days": cohort.EPISODE_RECOVERY_DAYS},
        "episode_severity": longitudinal.EPISODE_SEVERITY, "score_window_days": longitudinal.SCORE_WINDOW_DAYS,
        "min_wear_fraction_per_hour": daily_table.DEFAULT_MIN_WEAR_FRACTION_PER_HOUR,
        "min_valid_hours_per_day": daily_table.DEFAULT_MIN_VALID_HOURS_PER_DAY,
        "off_wrist": {"start_minute": list(sessions.OFF_WRIST_START_MIN), "minutes": list(sessions.OFF_WRIST_MINUTES)},
        "mad_per_g": MAD_PER_G, "mad_floor_g": dict(MAD_FLOOR_G),
        "eda_temperature_range_c": list(EDA_TEMPERATURE_RANGE_C),
        "temp_avg_range_c": list(TEMP_AVG_RANGE_C),
        "scr_per_minute": {"asleep": sessions.SCR_PER_MINUTE_ASLEEP, "otherwise": sessions.SCR_PER_MINUTE_AWAKE},
        "scr_amplitude_us": list(sessions.SCR_AMPLITUDE_US),
        "bvp_quality": {"top": BVP_QUALITY_TOP, "scale": BVP_QUALITY_SCALE, "floor": BVP_QUALITY_FLOOR},
        "prv_window_length_s": PRV_WINDOW_LENGTH_S, "prv_per_ibi": dict(PRV_PER_IBI),
        "prv_sd_share": dict(PRV_SD_SHARE), "quality_cases": list(QUALITY_CASES),
        "subtype": {"column": cohort.SUBTYPE_COLUMN, "levels": list(cohort.SUBTYPES),
                    "shifts": {k: dict(v) for k, v in cohort.SUBTYPE_SHIFTS.items()}},
        "effects": cohort.EFFECTS.as_settings(),
    }


def build(seed: int = DEFAULT_SEED, *, n_participants: int = N_PARTICIPANTS, progress: bool = True) -> DemoRoot:
    """The episodic demo root, in memory.

    Parameters
    ----------
    seed : int
        Recorded in the description and the build record.
    n_participants : int
        A positive multiple of 4.
    progress : bool
        Show a progress bar over the people.

    Returns
    -------
    DemoRoot
        ``canonical`` set (minute ``epochs``, ``intervals``, ``daily``) and
        ``epochs_aggregated`` (the hourly ``epochs``).
    """
    _check_size(n_participants)
    people = cohort.draw_people(n_participants, seed=seed, id_format=ID_FORMAT)
    first = first_visits(people, seed=seed)
    cases = longitudinal.quality_cases(people, {}, names=QUALITY_CASES)
    missed = set(cases["missed_visit"])
    visits = {pid: visit_days(first[pid], N_VISITS - (1 if pid in missed else 0))
              for pid in people["participant_id"].astype(str)}
    severity, onsets = episodes(people, seed=seed)
    planned = severity[:, severity_column(0):severity_column(0) + SPAN_DAYS]
    the_plan = cohort.plan(people, start=first, n_days=SPAN_DAYS, severity=planned, seed=seed)
    the_events = events(people, the_plan.nights, visits=visits, seed=seed)
    days_by = dict(tuple(the_plan.days.groupby("participant_id", sort=False)))
    nights_by = dict(tuple(the_plan.nights.groupby("participant_id", sort=False)))
    events_by = dict(tuple(the_events.groupby("participant_id", sort=False)))
    epochs, intervals, daily = [], [], []
    session_span = pd.Timedelta(SESSION_HOURS, "h")
    for index, person in tqdm(people.iterrows(), total=len(people), desc="Demo people", disable=not progress):
        pid = str(person["participant_id"])
        starts = [day + pd.Timedelta(SESSION_START_HOUR, "h") for day in visits[pid]]
        # One render over the whole span, gaps included: a person's minutes come from one stream, so no two
        # deployments repeat each other's noise.
        mins = minutes.render(person, days_by[pid], nights_by[pid], events_by.get(pid, minutes.empty_events()),
                              start=starts[0], end=starts[-1] + session_span, seed=seed)
        rng = cohort.person_rng(seed, STREAMS["epochs"], int(index))
        person_epochs, person_nights = [], []
        for k, start in enumerate(starts):
            stamps = mins["timestamp"]
            deployment = mins[(stamps >= start) & (stamps < start + session_span)].reset_index(drop=True)
            person_epochs.append(epochs_60s(pid, deployment, session=session_id(k), rng=rng))
            person_nights.append(nightly(deployment, nights_by[pid], session=session_id(k)))
        frame = pd.concat(person_epochs, ignore_index=True)
        epochs.append(frame)
        intervals.append(sleep_episodes.aggregate_sleep_episodes(frame, pd.concat(person_nights, ignore_index=True)))
        daily.append(daily_table.build_daily_table(frame))
    minute_epochs = pd.concat(epochs, ignore_index=True).astype(schema.EPOCH_DTYPES)
    with warnings.catch_warnings():
        # MAD is a deviation about each minute's own mean and is never averaged: the aggregate drops it, and says so.
        warnings.simplefilter("ignore", epoch_table.NotAggregatedWarning)
        hourly = epoch_table.aggregate_epochs(minute_epochs, target_epoch_length_s=AGGREGATE_TO_S,
                                              worn_only_means=epoch_table.WORN_MEAN_CHANNELS,
                                              min_valid_fraction=daily_table.DEFAULT_MIN_WEAR_FRACTION_PER_HOUR)
    canonical = {
        "epochs": minute_epochs,
        "intervals": pd.concat(intervals, ignore_index=True).astype(schema.SLEEP_EPISODE_DTYPES),
        "daily": pd.concat(daily, ignore_index=True).astype(schema.DAILY_DTYPES),
    }
    participants = participants_frame(people, visits=visits, severity=severity, seed=seed)
    in_episode = set(participants.loc[participants["mood_state"] == "episode", "participant_id"].astype(str))
    summary = {
        "participants": int(n_participants), "sessions": int(len(participants)),
        "onsets": {pid: int(day) for pid, day in sorted(onsets.items()) if pid in in_episode},
        "quality_cases": {name: list(pids) for name, pids in cases.items()},
    }
    return DemoRoot(kind=KIND, seed=int(seed), description=description(seed=seed, n_participants=n_participants),
                    participants=participants, dictionary=dictionary(),
                    settings=settings(seed=seed, n_participants=n_participants),
                    canonical=canonical, epochs_aggregated=hourly, summary=summary)


def next_steps(root: Path | str) -> list[str]:
    """What to do with a written root, for the runner's last lines; each command spelled for this machine's shell
    (``io.processes.runner_command``)."""
    return [f"check it: {processes.runner_command('check_tables', ['--data-root', str(root)])}",
            "compute its one-day feature sets of movement, heart rate and skin conductance: "
            + processes.runner_command("windowing", ["--data-root", str(root), *FEATURE_ARGS]),
            f"explore and model it: start the dashboard (riseup-dashboard) and open {root} on the Dataset tab"]


def estimate(n_participants: int) -> dict[str, t.Any]:
    """What a root of ``n_participants`` people holds and costs, from measured constants; generates nothing.
    ``sessions`` is the participants file's rows, one a deployment: four a person, less the two missed visits.
    ``seconds`` is on the reference laptop (an Apple M4 Pro)."""
    n = int(n_participants)
    return {
        "participants": n,
        "sessions": n * N_VISITS - len(QUALITY_CASES) * len(cohort.GROUPS),
        "files": FILES,
        "bytes": BYTES_FIXED + n * BYTES_PER_PARTICIPANT,
        "seconds": round(SECONDS_FIXED + n * SECONDS_PER_PARTICIPANT, 1),
    }


__all__ = [
    "ACRONYM",
    "AGGREGATE_TO_S",
    "DEFAULT_SEED",
    "DEVICE_MODEL",
    "EPISODES_WHEN",
    "EPOCH_LENGTH_S",
    "FEATURE_ARGS",
    "FEATURE_SIGNALS",
    "FIRST_DAY",
    "KIND",
    "N_PARTICIPANTS",
    "N_VISITS",
    "ONSET_DAYS",
    "QUALITY_CASES",
    "SOURCE",
    "SPAN_DAYS",
    "VISIT_EVERY_DAYS",
    "build",
    "description",
    "dictionary",
    "episodes",
    "epochs_60s",
    "estimate",
    "events",
    "first_visits",
    "next_steps",
    "nightly",
    "participants_frame",
    "session_id",
    "settings",
    "severity_column",
    "visit_days",
]
