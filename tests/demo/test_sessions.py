"""The sessions demo root: an E4 study in the device's own format, and what the E4 pathway recovers.

The contract is the pathway's recovery of the plan, measured on the processed
store against the minutes the root was made from (``sessions.plan_sessions``):
wear, the off-wrist period as far as the non-wear rule resolves it, each night's
onset and no other night, minute movement, skin temperature; and, with the
``riseup[e4]`` extra, pulse rate and tonic skin conductance.
"""

from __future__ import annotations

import dataclasses
import importlib
import json

import numpy as np
import pandas as pd
import pytest

from riseup.demo import cohort
from riseup.demo import sessions
from riseup.demo import write
from riseup.preprocessing import schema
from riseup.preprocessing.datasets import compliance as compliance_base
from riseup.preprocessing.datasets.e4 import compliance
from riseup.preprocessing.datasets.e4 import fetch
from riseup.preprocessing.datasets.e4 import synthetic as e4
from riseup.preprocessing.io import canonical, processes
from riseup.preprocessing.tables import participants as participants_table

run_e4 = importlib.import_module("riseup.run.e4")

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

#: The skdh non-wear rule's step: each 15-minute block is decided by the hour
#: that starts at it (``sensors/accelerometer/nonwear.py``).
BLOCK = pd.Timedelta("15min")
WINDOW = pd.Timedelta("60min")


#: The recordings the module's root holds: the first two people's (a cell's worth), not all four.
KEPT: int = 2


def _write(root, demo):
    write.write_root(root, demo, command="pytest")
    return root


def _first(demo, n: int):
    """``demo`` holding only its first ``n`` people's recordings and participants rows. The recordings are made as
    they are iterated, one person at a time, so the iteration stops before the others are made at all."""
    kept = sorted(demo.participants["participant_id"])[:n]

    def recordings():
        for path, data in demo.sourcedata():
            if path.split("/")[1] not in kept:
                return
            yield path, data

    participants = demo.participants[demo.participants["participant_id"].isin(kept)].reset_index(drop=True)
    return dataclasses.replace(demo, participants=participants, sourcedata=recordings, summary=dict(demo.summary))


@pytest.fixture(scope="module")
def plan():
    return sessions.plan_sessions(0, n_participants=4)


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    return _write(tmp_path_factory.mktemp("demo") / "riseup-demo-sessions",
                  _first(sessions.build(0, n_participants=4), KEPT))


@pytest.fixture(scope="module")
def processed(root, plan):
    """The movement-only E4 build of the first participant."""
    pid = plan.people["participant_id"].iloc[0]
    code = run_e4.run(run_e4.get_args(
        ["--data-root", str(root), "--sensors", "accelerometer", "--participants", pid]
    ))
    assert code == 0
    return root


def _tables(root) -> dict[str, pd.DataFrame]:
    """The processed store at the minute, every table through its gate."""
    return canonical.read_canonical_tables(root, epoch_length_s=60, validate=True, progress=False)


def _joined(root, frame: pd.DataFrame, pid: str) -> pd.DataFrame:
    """The planned minutes beside the store's minute epochs."""
    epochs = _tables(root)["epochs"]
    mine = epochs[epochs["participant_id"] == pid].set_index("timestamp")
    return frame.set_index("timestamp").join(mine, how="left", rsuffix="_store")


# --- the root on disk -------------------------------------------------------------


def test_the_root_passes_the_e4_input_gate_with_nothing_to_report(root):
    report = compliance.check_root(root)
    assert report.ok, report.format()
    assert {c.status for c in report.checks} == {compliance_base.PASS}, report.format()
    assert fetch.detect_layout(root) == fetch.LAYOUT_GENERIC


def test_every_recording_holds_all_four_streams_of_one_length(root, plan):
    for i, pid in enumerate(plan.people["participant_id"].iloc[:KEPT]):
        directory = fetch.recording_dir(root, pid, sessions.SESSION_ID, layout_name=fetch.LAYOUT_GENERIC)
        assert sorted(p.name for p in directory.iterdir()) == ["acc.csv", "bvp.csv", "eda.csv", "temp.csv"]
        start = int(plan.session_start(i).tz_localize(sessions.TIMEZONE).timestamp())
        for stream, rate in e4.RATES_HZ.items():
            hours = fetch.measure_duration_hours(directory, stream)
            assert hours == sessions.SESSION_HOURS
            head = fetch.read_stream(directory, stream, start=start, duration=1)
            assert head["t0_unix"] == start and head["n_samples"] == rate


def test_the_participants_file_and_its_dictionary_pass(root, plan):
    frame = participants_table.read_participants(root)
    assert participants_table.check_participants(frame) == []
    dictionary = json.loads((root / "participants.json").read_text(encoding="utf-8"))
    assert participants_table.check_dictionary(frame, dictionary) == []
    assert list(frame.columns) == [
        "participant_id", "session_id", "timezone", "group", cohort.SUBTYPE_COLUMN, "sex", "age",
        "symptom_score",
    ]
    assert frame["participant_id"].tolist() == plan.people["participant_id"].iloc[:KEPT].tolist()
    assert set(frame["session_id"]) == {sessions.SESSION_ID}
    assert set(frame["timezone"]) == {sessions.TIMEZONE}
    assert frame["symptom_score"].between(0, 27).all()
    assert all("ynthetic" in entry["Description"] or "invented" in entry["Description"]
               for column, entry in dictionary.items() if column not in ("session_id", "timezone"))


def test_the_description_names_the_licence_the_kind_and_every_key_the_dataset_tab_reads(root):
    from riseup.viz.views import dataset

    description = json.loads((root / "dataset_description.json").read_text(encoding="utf-8"))
    assert set(dataset.DESCRIPTION_KEYS) <= set(description)
    assert description["License"] == "CC-BY-4.0"
    assert description["DatasetType"] == "raw"
    assert description["DeploymentRegime"] == "episodic"
    assert description["Acronym"] == sessions.ACRONYM
    assert description["RISEUPDemo"] == {"kind": "sessions", "seed": 0, "participants": 4}
    assert "UnusableColumns" not in description


# --- the plan ----------------------------------------------------------------------


def test_the_cohort_is_two_people_a_cell_with_case_severity_held(plan):
    people = plan.people
    assert people.groupby(["group", cohort.SUBTYPE_COLUMN]).size().eq(1).all()
    case = (people["group"] == cohort.GROUPS[1]).to_numpy()
    assert (plan.severity[~case] == 0).all()
    low, high = sessions.CASE_SEVERITY
    assert ((plan.severity[case] >= low) & (plan.severity[case] <= high)).all()
    assert (plan.severity == plan.severity[:, :1]).all()


def test_sessions_start_on_the_allowed_weekdays_and_hold_no_weekend_night():
    days = sessions.start_days(60)
    assert days[0] == pd.Timestamp(sessions.FIRST_DAY)
    assert all(d.dayofweek in sessions.START_WEEKDAYS for d in days)
    assert days == sorted(set(days))
    # Neither night (the evenings of day 0 and day 1) wakes on a Saturday or Sunday.
    assert all((d + pd.Timedelta(days=k)).dayofweek < 5 for d in days for k in (1, 2))


def test_a_session_that_would_span_a_clock_change_starts_another_day(monkeypatch):
    # Every day allowed, so Saturday 29 March 2025, whose session spans the
    # spring change of Sunday 30 March, would be taken if nothing skipped it.
    monkeypatch.setattr(sessions, "START_WEEKDAYS", tuple(range(7)))
    monkeypatch.setattr(sessions, "FIRST_DAY", "2025-03-27")
    days = sessions.start_days(4)
    assert pd.Timestamp("2025-03-29") not in days
    for day in days:
        first = (day + pd.Timedelta(hours=sessions.SESSION_START_HOUR)).tz_localize(sessions.TIMEZONE)
        last = (day + pd.Timedelta(hours=sessions.SESSION_START_HOUR + sessions.SESSION_HOURS)).tz_localize(
            sessions.TIMEZONE)
        assert first.utcoffset() == last.utcoffset(), day


def test_each_session_has_one_afternoon_off_wrist_period_after_its_first_night(plan):
    assert len(plan.events) == len(plan.people)
    assert set(plan.events["kind"]) == {"off_wrist"}
    for _, event in plan.events.iterrows():
        day1 = plan.starts[event["participant_id"]] + pd.Timedelta(days=1)
        minutes = (event["end"] - event["start"]) / pd.Timedelta(minutes=1)
        assert sessions.OFF_WRIST_MINUTES[0] <= minutes <= sessions.OFF_WRIST_MINUTES[1]
        assert event["start"] >= day1 + pd.Timedelta(minutes=sessions.OFF_WRIST_START_MIN[0])
        night = plan.plan.nights[(plan.plan.nights["participant_id"] == event["participant_id"])
                                 & (plan.plan.nights["night_date"] == day1 - pd.Timedelta(days=1))]
        assert event["start"] >= night["wake_time"].iloc[0] + pd.Timedelta(minutes=60)


def test_the_session_holds_its_two_planned_nights_whole(plan):
    for i, pid in enumerate(plan.people["participant_id"]):
        start = plan.session_start(i)
        end = start + pd.Timedelta(hours=plan.session_hours)
        nights = plan.plan.nights[plan.plan.nights["participant_id"] == pid]
        inside = nights[(nights["sleep_onset"] >= start) & (nights["wake_time"] <= end)]
        assert len(inside) == 2, pid


def test_build_refuses_a_session_of_no_whole_hours():
    for hours in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="session_hours"):
            sessions.plan_sessions(0, n_participants=4, session_hours=hours)


def test_the_same_seed_makes_the_same_bytes_and_another_seed_others():
    def first_files(seed):
        files = sessions.build(seed, n_participants=4, session_hours=2).sourcedata()
        return [next(files) for _ in range(4)]

    assert first_files(0) == first_files(0)
    assert [d for _, d in first_files(0)] != [d for _, d in first_files(1)]


def test_the_estimate_is_arithmetic_on_the_measured_constants():
    expected = sessions.estimate(8)
    assert set(expected) >= {"participants", "sessions", "files", "bytes", "seconds"}
    assert expected["files"] == 8 * 4 + 3
    assert expected["bytes"] == 8 * sessions.SESSION_HOURS * sessions.BYTES_PER_SESSION_HOUR


# --- what the E4 pathway recovers ---------------------------------------------------


def test_the_processed_tables_pass_their_gates(processed):
    tables = _tables(processed)
    schema.assert_canonical_epochs(tables["epochs"])
    schema.assert_canonical_intervals(tables["intervals"])
    schema.assert_canonical_daily(tables["daily"])


def test_wear_agrees_with_the_plan_and_the_off_wrist_period_is_flagged_as_far_as_the_rule_resolves(
    processed, plan
):
    pid = plan.people["participant_id"].iloc[0]
    joined = _joined(processed, plan.minutes(0), pid)
    flag = joined["wear_flag"].fillna(False).astype(bool)
    assert (flag == joined["worn"]).mean() >= 0.95
    # Non-wear only where the device was off the wrist.
    assert not (~flag & joined["worn"]).any()
    # The off-wrist period: from its first quarter hour to the end of the last
    # quarter hour whose hour fits inside it.
    session_start = plan.session_start(0)
    event = plan.events[plan.events["participant_id"] == pid].iloc[0]
    first = session_start + BLOCK * int(np.ceil((event["start"] - session_start) / BLOCK))
    last = session_start + BLOCK * int((event["end"] - WINDOW - session_start) // BLOCK) + BLOCK
    resolved = joined.loc[first:last - pd.Timedelta(minutes=1)]
    assert len(resolved) >= 100
    assert not resolved["wear_flag"].fillna(False).astype(bool).any()


def test_each_planned_night_is_found_near_its_onset_and_no_other(processed, plan):
    pid = plan.people["participant_id"].iloc[0]
    intervals = _tables(processed)["intervals"]
    found = intervals[intervals["participant_id"] == pid].sort_values("sleep_onset")
    start = plan.session_start(0)
    nights = plan.plan.nights[plan.plan.nights["participant_id"] == pid]
    planned = nights[(nights["sleep_onset"] >= start)
                     & (nights["wake_time"] <= start + pd.Timedelta(hours=plan.session_hours))]
    assert len(found) == len(planned)
    gaps = (found["sleep_onset"].to_numpy() - planned["sleep_onset"].to_numpy()) / pd.Timedelta(minutes=1)
    assert (np.abs(gaps) <= 30).all(), gaps
    assert found["night_qc_pass"].all(), found["night_qc_flags"].tolist()


def test_minute_movement_and_skin_temperature_follow_the_plan(processed, plan):
    pid = plan.people["participant_id"].iloc[0]
    worn = _joined(processed, plan.minutes(0), pid)
    worn = worn[worn["worn"]]
    assert np.corrcoef(worn["activity_g"], worn["enmo"])[0, 1] >= 0.9
    gap = (worn["temp_avg"] - worn["temp_c"]).abs()
    assert gap.median() <= 0.2 and (gap <= 0.2).mean() >= 0.95


def test_every_sensor_builds_and_recovers_pulse_rate_and_tonic_conductance(tmp_path):
    pytest.importorskip("neurokit2")
    root = _write(tmp_path / "riseup-demo-sessions", _first(sessions.build(0, n_participants=4, session_hours=7), 1))
    plan = sessions.plan_sessions(0, n_participants=4, session_hours=7)
    pid = plan.people["participant_id"].iloc[0]
    assert run_e4.run(run_e4.get_args(["--data-root", str(root), "--participants", pid])) == 0
    worn = _joined(root, plan.minutes(0), pid)
    worn = worn[worn["worn"]]
    assert (worn["hr_avg"] - worn["hr_bpm"]).abs().median() <= 3.0
    valid = worn[worn["eda_scl_mean"].notna()]
    assert len(valid) >= 0.5 * len(worn)
    assert ((valid["eda_scl_mean"] - valid["scl_us"]).abs() / valid["scl_us"]).median() <= 0.15


# --- the properties the pathway's detectors rely on -----------------------------------


def test_the_tremor_completes_whole_cycles_in_the_sleep_detectors_five_seconds():
    # skdh's sleep-window detector reads the arm's angle from 5-second medians
    # at 20 Hz: a tremor of whole cycles in 5 s shows each window the same samples.
    for hz in sessions.TREMOR_HZ:
        assert round(hz * 5, 9) % 1 == 0, hz
        assert hz > 0.25  # above the sleep scorer's high-pass


def test_awakenings_near_either_end_of_a_window_are_quiet():
    n = 180
    frame = pd.DataFrame({
        "worn": np.ones(n, dtype=bool),
        "in_sleep_window": np.r_[np.zeros(20, bool), np.ones(140, bool), np.zeros(20, bool)],
        "asleep": np.ones(n, dtype=bool),
    })
    awake = [25, 26, 60, 61, 150]          # minutes 5, 40 and 130 into the window
    frame.loc[awake, "asleep"] = False
    frame.loc[:19, "asleep"] = False
    frame.loc[160:, "asleep"] = False
    restless = sessions._restless_minutes(frame)
    assert np.flatnonzero(restless).tolist() == [60, 61]


def test_next_steps_name_the_e4_commands_with_their_times(root):
    lines = sessions.next_steps(root)
    movement = ["--data-root", str(root), "--sensors", "accelerometer"]
    assert lines[0].endswith(processes.runner_command("e4", movement))
    assert lines[1].endswith(processes.runner_command("e4", ["--data-root", str(root)]))
    assert all("about" in line for line in lines[:2])
    # The two commands parse with the runner's own parser.
    for argv in (movement, ["--data-root", str(root)]):
        run_e4.build_parser().parse_args(argv)
