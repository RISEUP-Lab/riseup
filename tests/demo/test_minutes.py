"""One person's planned days rendered minute by minute (``riseup.demo.minutes.render``)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from riseup.demo import cohort, minutes

START = pd.Timestamp("2025-01-06")
N_DAYS = 7


@pytest.fixture(scope="module")
def planned():
    people = cohort.draw_people(8, seed=0, id_format="demo-{:03d}")
    start = pd.Series(START, index=people["participant_id"].astype(str).to_numpy())
    severity = np.zeros((len(people), N_DAYS))
    severity[cohort.is_case(people).astype(bool), 3:] = 0.7
    return people, cohort.plan(people, start=start, n_days=N_DAYS, severity=severity, seed=0)


def _person(planned, row: int = 1):
    people, the_plan = planned
    person = people.iloc[row]
    pid = person["participant_id"]
    return (person, the_plan.days[the_plan.days["participant_id"] == pid],
            the_plan.nights[the_plan.nights["participant_id"] == pid])


def _events(pid: str, *spans: tuple[str, str, str]) -> pd.DataFrame:
    rows = [(pid, pd.Timestamp(a), pd.Timestamp(b), kind) for a, b, kind in spans]
    return pd.DataFrame(rows, columns=list(minutes.EVENT_DTYPES)).astype(minutes.EVENT_DTYPES)


def _render(planned, events=None, *, start=START, end=START + pd.Timedelta(days=N_DAYS), row: int = 1, seed: int = 0):
    person, days, nights = _person(planned, row)
    events = minutes.empty_events() if events is None else events
    return minutes.render(person, days, nights, events, start=start, end=end, seed=seed)


@pytest.fixture(scope="module")
def with_events(planned):
    person, _, _ = _person(planned)
    pid = person["participant_id"]
    events = _events(pid, ("2025-01-07 19:00", "2025-01-07 20:30", "absent"),
                     ("2025-01-08 00:00", "2025-01-09 00:00", "off_wrist"),
                     ("2025-01-10 13:00", "2025-01-10 15:00", "off_wrist"))
    return _render(planned, events), events


def test_columns_dtypes_and_one_row_per_minute(planned):
    frame = _render(planned)
    assert tuple(frame.columns) == minutes.MINUTE_COLUMNS
    assert {c: str(d) for c, d in frame.dtypes.items()} == minutes.MINUTE_DTYPES
    assert len(frame) == N_DAYS * 1440
    assert (frame["timestamp"].diff().dropna() == pd.Timedelta(minutes=1)).all()
    assert frame["timestamp"].iloc[0] == START


def test_the_minute_invariants_hold(with_events):
    frame, _ = with_events
    present, worn = frame["present"], frame["worn"]
    assert not (worn & ~present).any()
    assert not (frame["asleep"] & ~(worn & frame["in_sleep_window"])).any()
    assert (frame.loc[~worn | frame["in_sleep_window"], "steps"] == 0).all()
    assert (frame["hr_bpm"].isna() == ~worn).all()
    assert (frame["temp_c"].isna() == ~present).all()
    assert (frame["scl_us"].isna() == ~present).all()
    assert (frame.loc[present & ~worn, "scl_us"] == 0).all()
    assert (frame.loc[worn, "scl_us"] > 0).all()
    assert (frame["steps"] == frame["steps"].round()).all() and (frame["steps"] >= 0).all()
    assert frame.loc[frame["steps"] > 0, "steps"].max() <= minutes.CADENCE_MAX
    for column, decimals in minutes.DECIMALS.items():
        values = frame[column].dropna().to_numpy()
        np.testing.assert_array_equal(values, np.round(values, decimals))


def test_a_fully_worn_day_walks_its_target(planned):
    _, days, _ = _person(planned)
    frame = _render(planned)
    per_day = frame.groupby(frame["timestamp"].dt.normalize())["steps"].sum()
    np.testing.assert_array_equal(per_day.to_numpy(), days["steps_target"].to_numpy())


def test_steps_off_the_wrist_are_lost(planned, with_events):
    """Events change no draw: a minute off the wrist loses its steps, and no step moves elsewhere."""
    frame, _ = with_events
    plain = _render(planned)
    np.testing.assert_array_equal(frame["steps"], np.where(frame["worn"], plain["steps"], 0.0))
    assert frame.loc[frame["timestamp"].dt.normalize() == "2025-01-08", "steps"].sum() == 0
    np.testing.assert_array_equal(frame.loc[frame["worn"], "activity_g"], plain.loc[frame["worn"], "activity_g"])


def test_a_worn_night_has_its_planned_awake_minutes(planned):
    _, _, nights = _person(planned)
    frame = _render(planned).set_index("timestamp")
    inside = nights[(nights["sleep_onset"] >= START) & (nights["wake_time"] <= START + pd.Timedelta(days=N_DAYS))]
    assert len(inside) >= N_DAYS - 2
    for night in inside.itertuples():
        window = frame.loc[night.sleep_onset:night.wake_time - pd.Timedelta(minutes=1)]
        assert len(window) == (night.wake_time - night.sleep_onset) / pd.Timedelta(minutes=1)
        assert window["in_sleep_window"].all()
        assert int((~window["asleep"]).sum()) == night.waso_min
        bouts = (window["asleep"].astype(int).diff() == -1).sum()
        assert bouts == night.n_awakenings
        assert window["asleep"].iloc[0]  # sleep begins at the onset


def test_physiology_follows_the_plan(planned, with_events):
    _, days, _ = _person(planned)
    frame, _ = with_events
    rhr = days.set_index("date")["rhr"]
    by_day = frame["timestamp"].dt.normalize()
    asleep_hr = frame[frame["asleep"]].groupby(by_day)["hr_bpm"].mean()
    awake_hr = frame[frame["worn"] & ~frame["in_sleep_window"]].groupby(by_day)["hr_bpm"].mean()
    assert ((asleep_hr - rhr.reindex(asleep_hr.index) - minutes.HR_ASLEEP).abs() < 2).all()
    assert (awake_hr > asleep_hr.reindex(awake_hr.index) + 10).all()
    off = frame.set_index("timestamp").loc["2025-01-08 06:00":"2025-01-08 23:59", "temp_c"]
    assert off.between(minutes.ROOM_TEMP_C[0] - 0.3, minutes.ROOM_TEMP_C[1] + 0.3).all()
    walking = frame["steps"] > 0
    assert frame.loc[walking, "activity_g"].mean() > 5 * frame.loc[frame["asleep"], "activity_g"].mean()


def test_a_span_is_cut_from_whole_days(planned):
    """A span cut from the calendar days it touches gives those minutes exactly as the whole days do."""
    whole = _render(planned, end=START + pd.Timedelta(days=3)).set_index("timestamp")
    part = _render(planned, start=START + pd.Timedelta(hours=20), end=START + pd.Timedelta(days=2, hours=12))
    assert len(part) == 40 * 60
    pd.testing.assert_frame_equal(part.set_index("timestamp"), whole.loc[part["timestamp"].iloc[0]:
                                                                        part["timestamp"].iloc[-1]])


def test_render_is_deterministic(planned):
    pd.testing.assert_frame_equal(_render(planned), _render(planned))
    assert not _render(planned, seed=1).equals(_render(planned))
    assert not _render(planned, row=2)["hr_bpm"].equals(_render(planned)["hr_bpm"])


def test_render_refuses_bad_input(planned):
    person, days, nights = _person(planned)
    with pytest.raises(ValueError, match="whole minutes"):
        minutes.render(person, days, nights, minutes.empty_events(), start=START + pd.Timedelta(seconds=30),
                       end=START + pd.Timedelta(days=1), seed=0)
    with pytest.raises(ValueError, match="start before end"):
        minutes.render(person, days, nights, minutes.empty_events(), start=START, end=START, seed=0)
    with pytest.raises(ValueError, match="cover"):
        minutes.render(person, days.iloc[:2], nights, minutes.empty_events(), start=START,
                       end=START + pd.Timedelta(days=3), seed=0)
    with pytest.raises(ValueError, match="unknown event kind"):
        minutes.render(person, days, nights, _events(person["participant_id"], ("2025-01-07", "2025-01-08", "lost")),
                       start=START, end=START + pd.Timedelta(days=2), seed=0)
