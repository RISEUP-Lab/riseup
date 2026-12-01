"""``windowing/stream.py``: the streamed day.

A hand-built participant: days of hourly epochs and their nights, so the noon boundary is where it is,
a sleep goes to the window its wake time falls in, and a night failing QC gives no sleep.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing.windowing import stream

PID = "p1"


def _epochs(start: str, hours: int, *, steps=None, hr=None, wear=None) -> pd.DataFrame:
    stamps = pd.date_range(start, periods=hours, freq="h")
    return pd.DataFrame({
        "participant_id": pd.array([PID] * hours, dtype="string"),
        "timestamp": stamps,
        "steps": np.asarray(steps if steps is not None else [100.0] * hours, dtype="float64"),
        "hr_avg": np.asarray(hr if hr is not None else [70.0] * hours, dtype="float64"),
        "wear_flag": pd.array(wear if wear is not None else [True] * hours, dtype="boolean"),
    })


def _nights(rows) -> pd.DataFrame:
    """rows: (night_date, onset, wake, TST, WASO, qc)."""
    return pd.DataFrame({
        "participant_id": pd.array([PID] * len(rows), dtype="string"),
        "night_date": pd.to_datetime([r[0] for r in rows]),
        "sleep_onset": pd.to_datetime([r[1] for r in rows]),
        "wake_time": pd.to_datetime([r[2] for r in rows]),
        "TST": [float(r[3]) for r in rows],
        "WASO": [float(r[4]) for r in rows],
        "night_qc_pass": [bool(r[5]) for r in rows],
    })


def _windows(epochs, nights=None, **kw):
    kw.setdefault("day_start_hour", 12)
    kw.setdefault("min_worn_hours", 16)
    return stream.stream_windows(epochs, nights, epoch_length_s=3600, **kw)


def test_the_window_dated_d_runs_from_noon_on_the_day_before_to_noon_on_d():
    # Epochs from midnight 1 March to 23:00 on 2 March: windows dated 1, 2 and 3 March.
    days = _windows(_epochs("2022-03-01 00:00", 48))
    assert list(days.dates) == list(pd.to_datetime(["2022-03-01", "2022-03-02", "2022-03-03"]))
    assert list(days.starts()) == list(pd.to_datetime(["2022-02-28 12:00", "2022-03-01 12:00", "2022-03-02 12:00"]))
    # 1 March's window holds midnight-to-noon of 1 March (hours 12-23 of the window); 2 March's is whole.
    assert list(days.worn_hours) == [12, 24, 12]
    assert list(days.scored) == [False, True, False]
    assert stream.window_date(pd.to_datetime(["2022-03-01 11:59", "2022-03-01 12:00"]), day_start_hour=12).tolist() \
        == list(pd.to_datetime(["2022-03-01", "2022-03-02"]))


def test_min_worn_hours_is_the_scored_rule():
    wear = [True] * 24 + [False] * 9 + [True] * 15  # the window dated 2 March: 15 hours worn
    days = _windows(_epochs("2022-03-01 00:00", 48, wear=wear))
    assert days.worn_hours[1] == 15 + 0 and not days.scored[1]
    assert _windows(_epochs("2022-03-01 00:00", 48, wear=wear), min_worn_hours=15).scored[1]


def test_a_hole_is_a_run_of_unscored_windows_never_a_missing_row():
    epochs = pd.concat([_epochs("2022-03-01 00:00", 24), _epochs("2022-03-05 00:00", 24)], ignore_index=True)
    days = _windows(epochs)
    assert len(days) == 6 and list(days.worn_hours) == [12, 12, 0, 0, 12, 12]


def test_a_sleep_goes_to_the_window_its_wake_time_falls_in():
    """An afternoon nap on 2 March (13:00-15:00) wakes in the window dated 3 March, still open; a night begun on
    1 March and ended at 07:00 on 2 March goes to the window dated 2 March. By night_date both would be early."""
    nights = _nights([("2022-03-01", "2022-03-01 23:00", "2022-03-02 07:00", 420, 30, True),
                      ("2022-03-02", "2022-03-02 13:00", "2022-03-02 15:00", 110, 10, True)])
    days = _windows(_epochs("2022-03-01 00:00", 72), nights)
    sleep = days.sleep.set_index(days.dates)
    assert sleep.loc["2022-03-02", "onset_h"] == 11.0 and sleep.loc["2022-03-02", "wake_h"] == 19.0
    assert sleep.loc["2022-03-03", "onset_h"] == 1.0 and sleep.loc["2022-03-03", "TST"] == 110
    assert np.isnan(sleep.loc["2022-03-01", "TST"])


def test_a_night_failing_qc_or_with_no_wake_time_gives_no_sleep_row():
    nights = _nights([("2022-03-01", "2022-03-01 23:00", "2022-03-02 07:00", 420, 30, False)])
    assert _windows(_epochs("2022-03-01 00:00", 48), nights).sleep["TST"].isna().all()
    nights = _nights([("2022-03-01", "2022-03-01 23:00", "2022-03-02 07:00", 420, 30, True)])
    nights.loc[0, "wake_time"] = pd.NaT
    assert _windows(_epochs("2022-03-01 00:00", 48), nights).sleep["TST"].isna().all()


def test_two_sleeps_waking_in_one_window_the_longer_wins():
    nights = _nights([("2022-03-01", "2022-03-01 22:00", "2022-03-02 01:00", 160, 5, True),
                      ("2022-03-02", "2022-03-02 02:00", "2022-03-02 08:00", 350, 20, True)])
    sleep = _windows(_epochs("2022-03-01 00:00", 48), nights).sleep
    assert sleep.loc[1, "TST"] == 350 and sleep.loc[1, "onset_h"] == 14.0


def test_refusals():
    with pytest.raises(ValueError, match="3600"):
        stream.stream_windows(_epochs("2022-03-01", 24), None, day_start_hour=12, min_worn_hours=16, epoch_length_s=60)
    with pytest.raises(ValueError, match="day_start_hour"):
        _windows(_epochs("2022-03-01", 24), day_start_hour=24)
    with pytest.raises(ValueError, match="min_worn_hours"):
        _windows(_epochs("2022-03-01", 24), min_worn_hours=0)
    off = _epochs("2022-03-01", 24)
    off["timestamp"] = off["timestamp"] + pd.Timedelta(30, "min")
    with pytest.raises(ValueError, match="on the hour"):
        _windows(off)


def test_a_stream_reads_nothing_of_daily():
    """A detector's burn-in counts the stream's own scored windows (noon valid days), so the stream declares no
    ``daily`` columns and offers no calendar valid days."""
    assert not hasattr(stream, "valid_dates") and not hasattr(stream, "STREAM_DAILY_COLUMNS")


# --- noon_valid_days: the one reduction of hourly wear to valid days --------------------------------------------

def _wear_rows(pid: str, stamps, wear) -> pd.DataFrame:
    return pd.DataFrame({"participant_id": pd.array([pid] * len(stamps), dtype="string"),
                         "timestamp": pd.DatetimeIndex(stamps), "wear_flag": pd.array(list(wear), dtype="boolean")})


def _night_shift() -> pd.DataFrame:
    """Person Q: worn from noon on 4 May 2021 to 06:00 on 5 May, then 18:00 on 5 May to noon on
    6 May, a heart-rate reading in every minute; hourly rows from noon on 4 May to 11:00 on 6 May."""
    stamps = pd.date_range("2021-05-04 12:00", "2021-05-06 11:00", freq="h")
    worn = (stamps < pd.Timestamp("2021-05-05 06:00")) | (stamps >= pd.Timestamp("2021-05-05 18:00"))
    return _wear_rows("Q", stamps, worn)


def test_noon_valid_days_counts_person_q_noon_to_noon():
    days = stream.noon_valid_days(_night_shift(), day_start_hour=12, min_worn_hours=16)
    assert list(days.columns) == list(stream.VALID_DAY_COLUMNS)
    assert days["date"].tolist() == list(pd.to_datetime(["2021-05-05", "2021-05-06"]))
    assert days["worn_hours"].tolist() == [18, 18] and days["is_valid"].tolist() == [True, True]
    # Midnight to midnight, the same hours give 12, 12 and 12: no valid day.
    calendar = stream.noon_valid_days(_night_shift(), day_start_hour=0, min_worn_hours=16)
    assert calendar["worn_hours"].tolist() == [12, 12, 12] and not calendar["is_valid"].any()


def test_noon_valid_days_reads_na_as_not_worn_and_noon_opens_the_next_day():
    stamps = pd.to_datetime(["2022-03-01 11:00", "2022-03-01 12:00", "2022-03-01 13:00", "2022-03-02 11:00"])
    days = stream.noon_valid_days(_wear_rows("a", stamps, [True, True, None, None]), day_start_hour=12,
                                  min_worn_hours=1)
    # 11:00 on 1 March is the day dated 1 March; 12:00 opens the day dated 2 March, which holds three rows, one worn.
    assert days["date"].tolist() == list(pd.to_datetime(["2022-03-01", "2022-03-02"]))
    assert days["worn_hours"].tolist() == [1, 1]


def test_noon_valid_days_takes_many_people_and_keeps_only_days_with_rows():
    a = _wear_rows("b", pd.date_range("2022-03-01 12:00", periods=24, freq="h"), [False] * 24)
    b = _wear_rows("a", pd.date_range("2022-03-05 12:00", periods=48, freq="h"), [True] * 16 + [False] * 32)
    days = stream.noon_valid_days(pd.concat([a, b], ignore_index=True), day_start_hour=12, min_worn_hours=16)
    assert days[["participant_id", "worn_hours", "is_valid"]].values.tolist() == [
        ["a", 16, True], ["a", 0, False], ["b", 0, False]]
    assert str(days["participant_id"].dtype) == "string" and str(days["worn_hours"].dtype) == "int64"
    empty = stream.noon_valid_days(a.iloc[:0], day_start_hour=12, min_worn_hours=16)
    assert list(empty.columns) == list(stream.VALID_DAY_COLUMNS) and empty.empty


def _grid_count(days: stream.StreamDays) -> np.ndarray:
    """The worn hours counted on the window grid, independently of the reduction."""
    return (days.wear == 1.0).sum(axis=1)


def test_noon_valid_days_agrees_with_the_stream_on_random_people():
    rng = np.random.default_rng(20261117)
    for _ in range(25):
        start = pd.Timestamp("2022-01-01") + pd.Timedelta(int(rng.integers(0, 24 * 30)), "h")
        stamps = pd.date_range(start, periods=int(rng.integers(30, 24 * 20)), freq="h")
        stamps = stamps[rng.random(len(stamps)) > 0.2]  # holes
        wear = pd.array(rng.choice([True, False, None], size=len(stamps), p=[0.7, 0.15, 0.15]), dtype="boolean")
        epochs = pd.DataFrame({"participant_id": pd.array([PID] * len(stamps), dtype="string"), "timestamp": stamps,
                               "steps": 1.0, "hr_avg": 60.0, "wear_flag": wear})
        hour, need = int(rng.integers(0, 24)), int(rng.integers(1, 25))
        windows = stream.stream_windows(epochs, None, day_start_hour=hour, min_worn_hours=need, epoch_length_s=3600)
        days = stream.noon_valid_days(epochs, day_start_hour=hour, min_worn_hours=need).set_index("date")
        assert days["worn_hours"].reindex(windows.dates, fill_value=0).tolist() == windows.worn_hours.tolist()
        assert days["is_valid"].reindex(windows.dates, fill_value=False).tolist() == windows.scored.tolist()
        assert windows.worn_hours.tolist() == _grid_count(windows).tolist()
        assert windows.scored.tolist() == (_grid_count(windows) >= need).tolist()


def test_noon_valid_days_and_the_stream_agree_across_daylight_saving_with_na_wear():
    """Naive local wall clock, as the canonical tables hold it: the spring-forward day (13 March 2022, New York) has
    no 02:00 row, and the fall-back day (6 November) one 01:00 row for its two hours."""
    zoned = pd.date_range("2022-03-11 12:00", "2022-11-08 11:00", freq="h", tz="America/New_York")
    stamps = pd.DatetimeIndex(zoned.tz_localize(None)).drop_duplicates()
    rng = np.random.default_rng(7)
    wear = pd.array(rng.choice([True, None], size=len(stamps), p=[0.9, 0.1]), dtype="boolean")
    spring = (stamps >= pd.Timestamp("2022-03-12 12:00")) & (stamps < pd.Timestamp("2022-03-13 12:00"))
    fall = (stamps >= pd.Timestamp("2022-11-05 12:00")) & (stamps < pd.Timestamp("2022-11-06 12:00"))
    wear[spring | fall] = True
    epochs = pd.DataFrame({"participant_id": pd.array([PID] * len(stamps), dtype="string"), "timestamp": stamps,
                           "steps": 1.0, "hr_avg": 60.0, "wear_flag": wear})
    windows = stream.stream_windows(epochs, None, day_start_hour=12, min_worn_hours=16, epoch_length_s=3600)
    days = stream.noon_valid_days(epochs, day_start_hour=12, min_worn_hours=16).set_index("date")
    assert days.index.equals(windows.dates)
    assert days["worn_hours"].tolist() == windows.worn_hours.tolist() == _grid_count(windows).tolist()
    assert days["is_valid"].tolist() == windows.scored.tolist()
    assert days.loc["2022-03-13", "worn_hours"] == 23 and days.loc["2022-11-06", "worn_hours"] == 24
    assert (days["worn_hours"] < 24).any()          # the <NA> hours are not worn


def test_noon_valid_days_refusals():
    rows = _night_shift()
    with pytest.raises(ValueError, match="repeat"):
        stream.noon_valid_days(pd.concat([rows, rows.iloc[:1]]), day_start_hour=12, min_worn_hours=16)
    off = rows.assign(timestamp=rows["timestamp"] + pd.Timedelta(30, "min"))
    with pytest.raises(ValueError, match="on the hour"):
        stream.noon_valid_days(off, day_start_hour=12, min_worn_hours=16)
    with pytest.raises(ValueError, match="3600"):
        stream.noon_valid_days(rows.assign(epoch_length_s=60), day_start_hour=12, min_worn_hours=16)
    with pytest.raises(ValueError, match="wear_flag"):
        stream.noon_valid_days(rows.drop(columns="wear_flag"), day_start_hour=12, min_worn_hours=16)
    with pytest.raises(ValueError, match="participant_id"):
        stream.noon_valid_days(rows.assign(participant_id=pd.array([None] * len(rows), dtype="string")),
                               day_start_hour=12, min_worn_hours=16)
    with pytest.raises(ValueError, match="min_worn_hours"):
        stream.noon_valid_days(rows, day_start_hour=12, min_worn_hours=25)
    with pytest.raises(ValueError, match="day_start_hour"):
        stream.noon_valid_days(rows, day_start_hour=-1, min_worn_hours=16)
