"""The longitudinal demo root (``riseup.demo.longitudinal``): its tables, its people, its planted effects.

Two small builds carry the structural checks: ``(16 people, 56 days)``, and
``(16, 112)`` where a quality case or an episode needs the longer record. The
planted effects are measured on the **full** default build, written to disk and
read back (``tests/demo/_effects.py``): seeds 0 (the shared default root,
``conftest.py``) and 1 in every run, seeds 2-4 marked ``slow``. The clustering
is the acceptance's (``test_acceptance_longitudinal.py``).
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import pytest

from riseup.demo import cohort, longitudinal, minutes, write
from riseup.preprocessing import schema
from riseup.preprocessing.tables import daily as daily_table
from riseup.preprocessing.tables import participants as participants_table
from tests.demo import _effects

DAY = pd.Timedelta(days=1)


@pytest.fixture(scope="module")
def small():
    # The package's own calls name no deprecated parameter: a FutureWarning about one fails the build here.
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*signal_column is deprecated", category=FutureWarning)
        return longitudinal.build(0, n_participants=16, n_days=56, progress=False)


@pytest.fixture(scope="module")
def longer():
    return longitudinal.build(0, n_participants=16, n_days=112, progress=False)


@pytest.fixture(scope="module")
def four():
    """The size the public pages' examples use: four people over the default record."""
    return longitudinal.build(0, n_participants=4, progress=False)


def _first_day(demo) -> pd.Series:
    return demo.canonical["epochs"].groupby("participant_id")["timestamp"].min().dt.normalize()


def _day_of(frame: pd.DataFrame, column: str, first: pd.Series) -> pd.Series:
    return ((frame[column].dt.normalize() - frame["participant_id"].map(first)) / DAY).astype(int)


# --- the tables --------------------------------------------------------------------------------------------------


def test_every_table_passes_its_gate(small):
    schema.assert_canonical_epochs(small.canonical["epochs"])
    schema.assert_canonical_intervals(small.canonical["intervals"])
    schema.assert_canonical_daily(small.canonical["daily"])
    assert small.sourcedata is None and set(small.canonical) == {"epochs", "intervals", "daily"}


def test_epochs_are_hourly_wristband_rows(small):
    epochs = small.canonical["epochs"]
    assert list(epochs.columns) == schema.EPOCH_COLUMNS
    assert (epochs["epoch_length_s"] == longitudinal.EPOCH_LENGTH_S).all()
    for column in ("enmo", "mad", "temp_avg", "eda_scl_mean", "eda_valid_fraction", "eda_scr_count",
                   "eda_scr_amplitude_sum", "bvp_quality_mean"):
        assert epochs[column].isna().all(), column
    assert epochs["sleep_stage"].isna().all()
    assert (epochs["source"] == longitudinal.SOURCE).all() and longitudinal.SOURCE == "demo_longitudinal_wristband"
    assert (epochs["steps"] == epochs["steps"].round()).all() and (epochs["steps"] >= 0).all()
    assert epochs["n_valid_minutes"].dropna().between(0, 60).all()
    measured = epochs["n_valid_minutes"].notna()
    expected = epochs.loc[measured, "n_valid_minutes"] >= longitudinal.WEAR_MIN_VALID_MINUTES
    assert (epochs.loc[measured, "wear_flag"] == expected).all()
    assert (epochs.loc[epochs["n_valid_minutes"].eq(0).fillna(False), "hr_avg"].isna()).all()


def test_sessions_are_blocks_of_28_days(small):
    epochs = small.canonical["epochs"]
    first = _first_day(small)
    day = _day_of(epochs, "timestamp", first)
    assert (epochs["session_id"] == [f"ses-{k:02d}" for k in day // longitudinal.SESSION_DAYS + 1]).all()
    nights = small.canonical["intervals"]
    night_day = _day_of(nights, "night_date", first).clip(lower=0)  # a night dated the eve of day 0 is day 0's
    assert (nights["session_id"] == [f"ses-{k:02d}" for k in night_day // longitudinal.SESSION_DAYS + 1]).all()
    starts = first - pd.Timestamp(longitudinal.FIRST_START)
    assert (starts >= pd.Timedelta(0)).all() and (starts < longitudinal.START_SPREAD_DAYS * DAY).all()


def _pairs(frame: pd.DataFrame) -> set[tuple[str, str]]:
    return set(zip(frame["participant_id"].astype(str), frame["session_id"].astype(str)))


@pytest.mark.parametrize("name", ["four", "longer"])
def test_every_night_names_a_session_of_its_epochs_and_its_visits(name, request):
    """A night's session is one its person's epochs and visits hold, a night dated the evening before the record's
    first day included: its sleep lies in the first session's epochs, so it is the first session's. Every session a
    table holds is closed by a visit, an early dropout's included: their record ends on their last visit's day. (A day
    of ``daily`` with no record at all, a lost device's, names no session, and is left out here.)"""
    demo = request.getfixturevalue(name)
    nights = demo.canonical["intervals"]
    before_first = nights["night_date"] < nights["participant_id"].map(_first_day(demo))
    assert before_first.any(), "the build holds no night dated before its person's first day"
    assert (nights.loc[before_first, "session_id"] == longitudinal.session_ids(np.array([0]))[0]).all()
    assert _pairs(nights) <= _pairs(demo.canonical["epochs"])
    for table in ("epochs", "intervals", "daily"):
        frame = demo.canonical[table]
        assert _pairs(frame[frame["session_id"].notna()]) <= _pairs(demo.participants), table


def test_nights_follow_the_device_and_the_rules(small):
    nights = small.canonical["intervals"]
    assert (nights["source"] == small.canonical["epochs"]["source"].iloc[0]).all()
    window = (nights["wake_time"] - nights["sleep_onset"]) / pd.Timedelta(minutes=1)
    assert (nights["TST"] + nights["WASO"] <= window).all()
    np.testing.assert_allclose(nights["sleep_efficiency"], np.round(100 * nights["TST"] / window, 2))
    assert (nights["midpoint"] == nights["sleep_onset"] + (nights["wake_time"] - nights["sleep_onset"]) / 2).all()
    for column in ("sleep_latency", "coverage_fraction", "TST_epoch", "prv_rmssd_mean"):
        assert nights[column].isna().all(), column
    assert nights["prv_n_windows_valid"].isna().all()
    assert nights["night_qc_pass"].mean() > 0.95


def test_daily_is_built_from_the_epochs(small):
    daily = small.canonical["daily"]
    assert daily["resting_hr"].isna().all()
    assert (daily["min_wear_fraction_per_hour"] == daily_table.DEFAULT_MIN_WEAR_FRACTION_PER_HOUR).all()
    assert (daily["min_valid_hours_per_day"] == daily_table.DEFAULT_MIN_VALID_HOURS_PER_DAY).all()
    assert daily["is_valid_day"].mean() > 0.8


@pytest.mark.parametrize("column", ["steps", "hr_avg", "source"])
def test_daily_is_the_same_whichever_signal_column_is_named(small, column):
    """The deprecated parameter changes no value: a numeric column, one of text, against the stored daily."""
    epochs, stored = small.canonical["epochs"], small.canonical["daily"]
    for pid in epochs["participant_id"].drop_duplicates().iloc[:2]:
        with pytest.warns(FutureWarning, match="build_daily_table: signal_column is deprecated"):
            given = daily_table.build_daily_table(epochs[epochs["participant_id"] == pid], signal_column=column)
        expected = stored[stored["participant_id"] == pid].reset_index(drop=True)
        assert len(expected) > 0
        pd.testing.assert_frame_equal(given.astype(schema.DAILY_DTYPES), expected)


def test_a_part_recorded_last_day_is_left_out_of_daily(small):
    """A charge in the record's last hours: the last day is part-recorded, and ``daily`` has no row for it."""
    epochs = small.canonical["epochs"]
    pid = epochs["participant_id"].iloc[0]
    mine = epochs[epochs["participant_id"] == pid]
    last_day = mine["timestamp"].max().normalize()
    full = daily_table.build_daily_table(mine)
    assert last_day in set(full["date"])
    cut = mine[mine["timestamp"] < last_day + pd.Timedelta(hours=22)]  # absent from 22:00 on the last evening
    assert last_day not in set(daily_table.build_daily_table(cut)["date"])
    # the root's own rule, person by person: the last day is in daily exactly when its 23:00 hour was recorded
    daily = small.canonical["daily"]
    for person, rows in epochs.groupby("participant_id"):
        last = rows["timestamp"].max()
        has = (daily["participant_id"] == person) & (daily["date"] == last.normalize())
        assert has.any() == (last.hour == 23), person


# --- the people, the visits and the quality cases --------------------------------------------------------------


def test_participants_pass_their_checks(small):
    frame = small.participants
    assert participants_table.check_participants(frame) == []
    assert participants_table.check_dictionary(frame, small.dictionary) == []
    assert list(frame.columns) == ["participant_id", "session_id", "timestamp", "visit", "group",
                                   cohort.SUBTYPE_COLUMN, "sex", "age", "symptom_score", "mood_state"]
    assert set(small.dictionary) == set(frame.columns)
    for entry in small.dictionary.values():
        assert "synthetic" in entry["Description"].lower() or "invented" in entry["Description"].lower()
        assert all("synthetic" in text for text in (entry.get("Levels") or {}).values())
    per_person = frame.groupby("participant_id")[["group", cohort.SUBTYPE_COLUMN, "sex", "age"]].nunique()
    assert (per_person == 1).all().all()
    assert frame["symptom_score"].between(0, 27).all()
    assert set(frame["mood_state"]) <= {"well", "episode"}


def test_one_visit_per_reached_session(longer):
    frame = longer.participants
    first = _first_day(longer)
    days = ((frame["timestamp"] - frame["participant_id"].map(first)) / DAY).astype(int)
    assert (days == frame["visit"] * longitudinal.SESSION_DAYS - 1).all()
    assert (frame["session_id"] == [f"ses-{v:02d}" for v in frame["visit"]]).all()
    dropouts = set(longer.summary["quality_cases"]["early_dropout"])
    visits = frame.groupby("participant_id").size()
    assert (visits[visits.index.isin(dropouts)] == 2).all()
    assert (visits[~visits.index.isin(dropouts)] == 112 // longitudinal.SESSION_DAYS).all()


def test_each_quality_case_is_one_control_and_one_case(longer):
    cases = longer.summary["quality_cases"]
    people = longer.participants.drop_duplicates("participant_id").set_index("participant_id")
    assert list(cases) == list(longitudinal.QUALITY_CASES)
    everyone = [pid for pids in cases.values() for pid in pids]
    assert len(everyone) == len(set(everyone)) == 8
    for case, pids in cases.items():
        assert sorted(people.loc[pids, "group"]) == ["case", "control"], case
        assert not set(pids) & set(longer.summary["onsets"]), case


def test_the_quality_cases_look_as_specified(longer):
    cases = longer.summary["quality_cases"]
    epochs = longer.canonical["epochs"]
    first = _first_day(longer)
    day = _day_of(epochs, "timestamp", first)
    for pid in cases["no_hr_sensor"]:
        mine = epochs[epochs["participant_id"] == pid]
        assert mine["hr_avg"].isna().all() and mine["n_valid_minutes"].isna().all() and mine["wear_flag"].isna().all()
        assert mine["steps"].sum() > 0
    others = epochs[~epochs["participant_id"].isin(cases["no_hr_sensor"])]
    assert others["wear_flag"].notna().all()
    for pid in cases["lost_device"]:
        days = set(day[epochs["participant_id"] == pid])
        lost = set(range(longitudinal.LOST_DEVICE_DAYS[0], longitudinal.LOST_DEVICE_DAYS[1] + 1))
        assert not days & lost and min(lost) - 1 in days and max(lost) + 1 in days
    visits = longer.participants.groupby("participant_id")["timestamp"].max()
    for pid in cases["early_dropout"]:
        assert day[epochs["participant_id"] == pid].max() == longitudinal.DROPOUT_DAY - 1
        assert first[pid] + pd.Timedelta(days=longitudinal.DROPOUT_DAY - 1) == visits[pid]  # the record ends on a visit
    daily = longer.canonical["daily"]
    unworn = daily.assign(off=daily["wear_minutes"] == 0).groupby("participant_id")["off"].mean()
    low = unworn[cases["low_adherence"]]
    usual = unworn.drop([pid for pids in cases.values() for pid in pids])
    assert (low > 0.15).all() and (usual < 0.05).all()


def test_episodes_are_half_the_cases_balanced_over_the_subtype():
    people = cohort.draw_people(40, seed=0, id_format="demo-{:03d}")
    severity, onsets = longitudinal.episodes(people, seed=0, n_days=longitudinal.N_DAYS)
    ill = people[people["participant_id"].isin(list(onsets))]
    assert len(ill) == 10 and (ill["group"] == "case").all()
    assert sorted(ill[cohort.SUBTYPE_COLUMN].value_counts().tolist()) == [5, 5]
    assert all(longitudinal.ONSET_DAYS[0] <= day <= longitudinal.ONSET_DAYS[1] for day in onsets.values())
    rows = people["participant_id"].isin(list(onsets)).to_numpy()
    assert (severity[~rows] == 0).all()
    for row in np.flatnonzero(rows):
        onset = onsets[people["participant_id"].iloc[row]]
        course = severity[row]
        assert course[: onset - cohort.EPISODE_RAMP_DAYS + 1].max() == 0
        assert course[onset] == pytest.approx(0.5) and course[onset + cohort.EPISODE_RAMP_DAYS] == 1.0
        assert (course[longitudinal.ONSET_DAYS[0] - cohort.EPISODE_RAMP_DAYS:] >= 0).all()


def test_mood_state_and_the_score_follow_severity():
    demo = longitudinal.build(0, n_participants=16, n_days=168, progress=False)
    people = cohort.draw_people(16, seed=0, id_format="demo-{:03d}")
    severity, _ = longitudinal.episodes(people, seed=0, n_days=168)
    row = {pid: k for k, pid in enumerate(people["participant_id"])}
    frame = demo.participants
    for visit in frame.itertuples():
        on_visit = severity[row[visit.participant_id], visit.visit * longitudinal.SESSION_DAYS - 1]
        assert (visit.mood_state == "episode") == (on_visit >= longitudinal.EPISODE_SEVERITY)
    assert (frame.loc[frame["visit"] <= 2, "mood_state"] == "well").all()  # episodes begin after day 56
    assert (frame["mood_state"] == "episode").any()


# --- the description, the settings and the summary ------------------------------------------------------------


def test_the_description_has_its_keys_in_order(small):
    description = small.description
    assert list(description) == ["Name", "DatasetType", "Description", "License", "Authors", "HowToAcknowledge",
                                 "Acronym", "TabularFileFormat", "DeploymentRegime", "RISEUPVersion",
                                 "UnusableColumns", "GeneratedBy", "RISEUPDemo"]
    assert description["License"] == "CC-BY-4.0" and description["Authors"] == ["RISE UP"]
    assert description["RISEUPDemo"] == {"kind": "longitudinal", "seed": 0, "participants": 16}
    assert description["GeneratedBy"][0]["Version"] == description["RISEUPVersion"]
    assert description["UnusableColumns"] == {"intervals": {"sleep_latency": pytest.approx(
        description["UnusableColumns"]["intervals"]["sleep_latency"])}}
    from riseup.viz.views import dataset

    assert set(dataset.DESCRIPTION_KEYS) <= set(description)
    json.dumps(small.settings)


def test_the_settings_and_the_summary(small):
    settings = small.settings
    for key in ("kind", "seed", "n_participants", "n_days", "session_days", "epoch_length_s", "wear_min_valid_minutes",
                "night_off_wrist_p", "min_wear_fraction_per_hour", "min_valid_hours_per_day", "onset_days",
                "known_after_days", "subtype", "effects"):
        assert key in settings, key
    assert settings["effects"] == cohort.EFFECTS.as_settings()
    summary = small.summary
    assert summary["participants"] == 16 and summary["days"] == 56 and summary["sessions"] == len(small.participants)
    assert summary["onsets"] == {}  # onsets fall after a 56-day record
    estimate = longitudinal.estimate(120)
    assert set(estimate) == {"participants", "sessions", "files", "bytes", "seconds"}


@pytest.mark.parametrize("n, days", [(6, 56), (0, 56), (16, 50), (16, 28)])
def test_bad_sizes_are_refused(n, days):
    with pytest.raises(ValueError):
        longitudinal.build(0, n_participants=n, n_days=days, progress=False)


def test_an_hour_wholly_absent_has_no_row():
    people = cohort.draw_people(4, seed=0, id_format="demo-{:03d}")
    start = pd.Timestamp("2025-01-06")
    the_plan = cohort.plan(people, start=pd.Series(start, index=people["participant_id"].astype(str).to_numpy()),
                           n_days=2, severity=np.zeros((4, 2)), seed=0)
    person = people.iloc[0]
    pid = person["participant_id"]
    events = pd.DataFrame([(pid, start + pd.Timedelta(hours=10), start + pd.Timedelta(hours=12, minutes=30), "absent")],
                          columns=list(minutes.EVENT_DTYPES)).astype(minutes.EVENT_DTYPES)
    mins = minutes.render(person, the_plan.days[the_plan.days["participant_id"] == pid],
                          the_plan.nights[the_plan.nights["participant_id"] == pid], events,
                          start=start, end=start + 2 * DAY, seed=0)
    hours = longitudinal.hourly_epochs(pid, mins, first=start, hr_gap=np.zeros(len(mins), bool), has_hr_sensor=True)
    stamps = set(hours["timestamp"])
    assert start + pd.Timedelta(hours=10) not in stamps and start + pd.Timedelta(hours=11) not in stamps
    assert start + pd.Timedelta(hours=12) in stamps and len(hours) == 48 - 2
    schema.assert_canonical_epochs(hours)


# --- the planted effects, on the full default build -------------------------------------------------------------

#: The acceptance ranges.
ACCEPT = {"E1": (-0.85, -0.45), "E2": (0.40, 0.85), "E3": (0.40, 0.85), "E4": (-0.30, 0.30)}


def _effects_hold(found: dict[str, float]) -> None:
    for name, (low, high) in ACCEPT.items():
        assert low <= found[name] <= high, (name, found[name])
    assert found["W1_share"] >= 0.80 and found["W1_n"] >= 20
    assert found["R1"] >= 0.70


def test_the_planted_effects_hold_on_the_default_root(default_demo, default_root):
    _effects_hold(_effects.effects(default_root, seed=0, onsets=default_demo.summary["onsets"]))


@pytest.mark.parametrize("seed", [1, pytest.param(2, marks=pytest.mark.slow), pytest.param(3, marks=pytest.mark.slow),
                                  pytest.param(4, marks=pytest.mark.slow)])
def test_the_planted_effects_hold_on_other_seeds(seed, tmp_path):
    demo = longitudinal.build(seed, progress=False)
    write.write_root(tmp_path / "root", demo, command="test")
    _effects_hold(_effects.effects(tmp_path / "root", seed=seed, onsets=demo.summary["onsets"]))


@pytest.mark.parametrize("n", [8, 16])
def test_the_estimate_counts_the_sessions_the_root_holds(n):
    """The participants file's rows, one a visit: the early dropouts' missed visits included."""
    demo = longitudinal.build(0, n_participants=n, progress=False)
    assert longitudinal.estimate(n)["sessions"] == len(demo.participants) == demo.summary["sessions"]
