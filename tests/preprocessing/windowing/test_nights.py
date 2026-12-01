"""``windowing/nights.py``: a window's nights, summarised.

Worked examples, and each rule: a night belongs to a window by its own
date and the window's session; a night failing ``night_qc_pass`` is missing for every
column; ``min_nights`` applies per column; ``sd`` is the sample SD and needs two nights;
a clock time is hours since the noon of the night's date. Every frame is invented.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing.windowing import nights

DATES = pd.date_range("2031-03-02", periods=7, freq="D")


def _nights(rows: list[dict]) -> pd.DataFrame:
    """Nights of the given fields; every other column the summary reads, missing, and QC passed."""
    frame = pd.DataFrame(rows)
    defaults = {"session_id": pd.NA, "night_qc_pass": True, "TST": np.nan, "WASO": np.nan,
                "prv_rmssd_mean": np.nan, "sleep_onset": pd.NaT}
    for column, value in defaults.items():
        if column not in frame.columns:
            frame[column] = value
    return frame.astype({"participant_id": "string", "session_id": "string", "night_date": "datetime64[ns]",
                         "night_qc_pass": "bool", "TST": "float64", "WASO": "float64", "prv_rmssd_mean": "float64",
                         "sleep_onset": "datetime64[ns]"})


def _windows(rows: list[tuple]) -> pd.DataFrame:
    """Windows ``(participant_id, session_id, start, days)``."""
    frame = pd.DataFrame(rows, columns=["participant_id", "session_id", "window_start", "days"])
    frame["window_start"] = pd.to_datetime(frame["window_start"])
    frame["window_end"] = frame["window_start"] + pd.to_timedelta(frame.pop("days"), unit="D")
    return frame.astype({"participant_id": "string", "session_id": "string"})


WEEK = _nights([{"participant_id": "p", "night_date": d, "TST": v}
                for d, v in zip(DATES, [420, 390, np.nan, 445, 400, 380, 410])])


def test_the_worked_example_a_weeks_total_sleep_time():
    out = nights.summarise(WEEK, _windows([("p", None, "2031-03-02", 7)]), columns=["TST"],
                           statistics=["mean", "sd", "n"], min_nights=1)
    assert list(out.columns) == ["participant_id", "window_start", "window_end", "TST__mean", "TST__sd", "TST__n"]
    assert out.loc[0, "TST__mean"] == 407.5 and round(out.loc[0, "TST__sd"], 2) == 23.18
    assert out.loc[0, "TST__n"] == 6.0
    assert out[["TST__mean", "TST__sd", "TST__n"]].dtypes.eq("float64").all()


def test_the_worked_example_clock_hours_across_midnight():
    onsets = _nights([{"participant_id": "p", "night_date": "2031-03-02", "sleep_onset": "2031-03-02 23:30"},
                      {"participant_id": "p", "night_date": "2031-03-03", "sleep_onset": "2031-03-04 00:30"}])
    hours = nights.clock_hours(onsets["night_date"], onsets["sleep_onset"])
    assert hours.tolist() == [11.5, 12.5] and hours.dtype == "float64"
    out = nights.summarise(onsets, _windows([("p", None, "2031-03-02", 7)]), columns=["sleep_onset"],
                           statistics=["mean", "sd"], min_nights=1)
    assert out.loc[0, "sleep_onset__mean"] == 12.0 and round(out.loc[0, "sleep_onset__sd"], 3) == 0.707
    assert np.isnan(nights.clock_hours(pd.Series([pd.Timestamp("2031-03-02")]), pd.Series([pd.NaT]))[0])


def test_a_night_belongs_by_its_own_date_and_the_window_is_half_open():
    # The night dated the window's end belongs to the next window; the night of the start belongs.
    out = nights.summarise(WEEK, _windows([("p", None, "2031-03-03", 2)]), columns=["TST"], statistics=["n", "mean"],
                           min_nights=1)
    # [3, 5 March): the nights of the 3rd (390) and the 4th (no TST); the 5th's is the next window's.
    assert out.loc[0, "TST__n"] == 1.0 and out.loc[0, "TST__mean"] == 390.0


def test_a_night_of_another_session_is_left_out():
    rows = _nights([{"participant_id": "p", "session_id": "ses-1", "night_date": "2031-03-02", "TST": 400.0},
                    {"participant_id": "p", "session_id": "ses-2", "night_date": "2031-03-03", "TST": 300.0},
                    {"participant_id": "p", "session_id": None, "night_date": "2031-03-04", "TST": 200.0}])
    windows = _windows([("p", "ses-1", "2031-03-02", 7), ("p", None, "2031-03-09", 7)])
    out = nights.summarise(rows, windows.iloc[:1], columns=["TST"], statistics=["n", "mean"], min_nights=1)
    # The window of ses-1 takes its own night only: the next deployment's and the unlabelled night stay out.
    assert out.loc[0, "TST__n"] == 1.0 and out.loc[0, "TST__mean"] == 400.0
    anywhere = _windows([("p", None, "2031-03-02", 7)])
    out = nights.summarise(rows, anywhere, columns=["TST"], statistics=["n"], min_nights=1)
    assert out.loc[0, "TST__n"] == 3.0  # a window with no session takes every session's nights


def test_a_night_failing_qc_is_missing_for_every_column():
    rows = _nights([{"participant_id": "p", "night_date": "2031-03-02", "TST": 400.0, "WASO": 30.0},
                    {"participant_id": "p", "night_date": "2031-03-03", "TST": 100.0, "WASO": 90.0,
                     "night_qc_pass": False}])
    out = nights.summarise(rows, _windows([("p", None, "2031-03-02", 7)]), columns=["TST", "WASO"],
                           statistics=["mean", "n"], min_nights=1)
    assert out.loc[0, ["TST__mean", "TST__n", "WASO__mean", "WASO__n"]].tolist() == [400.0, 1.0, 30.0, 1.0]


def test_min_nights_applies_per_column_and_n_is_always_given():
    rows = WEEK.assign(prv_rmssd_mean=[35.0, np.nan, np.nan, np.nan, np.nan, 40.0, np.nan])
    out = nights.summarise(rows, _windows([("p", None, "2031-03-02", 7), ("q", None, "2031-03-02", 7)]),
                           columns=["TST", "prv_rmssd_mean"], statistics=["mean", "sd", "n"], min_nights=4)
    assert out.loc[0, "TST__mean"] == 407.5 and out.loc[0, "TST__n"] == 6.0
    assert np.isnan(out.loc[0, "prv_rmssd_mean__mean"]) and np.isnan(out.loc[0, "prv_rmssd_mean__sd"])
    assert out.loc[0, "prv_rmssd_mean__n"] == 2.0
    # A window with no night at all: n is 0, the rest missing.
    assert out.loc[1, "TST__n"] == 0.0 and np.isnan(out.loc[1, "TST__mean"])


def test_one_value_has_no_sd_and_a_one_day_window_holds_one_night():
    out = nights.summarise(WEEK, _windows([("p", None, "2031-03-02", 1), ("p", None, "2031-03-04", 1)]),
                           columns=["TST"], statistics=["mean", "sd", "n"], min_nights=1)
    assert out.loc[0, ["TST__mean", "TST__n"]].tolist() == [420.0, 1.0] and np.isnan(out.loc[0, "TST__sd"])
    assert out.loc[1, "TST__n"] == 0.0 and np.isnan(out.loc[1, "TST__mean"])  # the night of the 4th has no TST


def test_overlapping_windows_each_count_the_same_night():
    windows = _windows([("p", None, d, 7) for d in ("2031-03-02", "2031-03-03", "2031-03-04")])
    out = nights.summarise(WEEK, windows, columns=["TST"], statistics=["n"], min_nights=1)
    assert out["TST__n"].tolist() == [6.0, 5.0, 4.0]  # 2 March leaves, then 3 March, and nothing comes in


def test_the_windows_order_is_kept_and_their_key_columns_are_returned():
    windows = _windows([("q", None, "2031-03-02", 7), ("p", None, "2031-03-02", 7)]).set_index(pd.Index([5, 9]))
    out = nights.summarise(WEEK, windows, columns=["TST"], statistics=["n"], min_nights=1)
    assert out["participant_id"].tolist() == ["q", "p"] and out["TST__n"].tolist() == [0.0, 6.0]
    assert list(out.index) == [0, 1]


@pytest.mark.parametrize("kwargs, message", [
    ({"columns": ["night_qc_flags"]}, "unknown night column"),
    ({"columns": ["prv_rmssd_sd"]}, "unknown night column"),
    ({"columns": []}, "at least one night column"),
    ({"columns": ["TST", "TST"]}, "named twice"),
    ({"columns": "TST"}, "a list of names"),
    ({"statistics": ["median"]}, "unknown statistic"),
    ({"statistics": ["mean", "mean"]}, "named twice"),
    ({"min_nights": 0}, "at least 1"),
    ({"min_nights": True}, "at least 1"),
    ({"min_nights": 2.0}, "at least 1"),
])
def test_a_malformed_request_is_refused(kwargs, message):
    arguments = {"columns": ["TST"], "statistics": ["mean"], "min_nights": 1, **kwargs}
    with pytest.raises(ValueError, match=message):
        nights.summarise(WEEK, _windows([("p", None, "2031-03-02", 7)]), **arguments)


def test_inputs_lacking_a_column_or_repeating_a_key_are_refused():
    windows = _windows([("p", None, "2031-03-02", 7)])
    with pytest.raises(ValueError, match="the windows repeat"):
        nights.summarise(WEEK, pd.concat([windows, windows]), columns=["TST"], statistics=["n"], min_nights=1)
    with pytest.raises(ValueError, match="the intervals repeat"):
        nights.summarise(pd.concat([WEEK, WEEK.iloc[:1]]), windows, columns=["TST"], statistics=["n"], min_nights=1)
    with pytest.raises(ValueError, match="the windows lack column\\(s\\) \\['session_id'\\]"):
        nights.summarise(WEEK, windows.drop(columns="session_id"), columns=["TST"], statistics=["n"], min_nights=1)
    with pytest.raises(ValueError, match="the intervals lack column\\(s\\) \\['WASO'\\]"):
        nights.summarise(WEEK.drop(columns="WASO"), windows, columns=["WASO"], statistics=["n"], min_nights=1)


def test_a_quantity_that_is_no_number_is_refused_not_read_as_missing():
    rows = WEEK.astype({"TST": "object"})
    rows.loc[0, "TST"] = "about seven hours"
    with pytest.raises(ValueError):
        nights.summarise(rows, _windows([("p", None, "2031-03-02", 7)]), columns=["TST"], statistics=["n"],
                         min_nights=1)


def test_the_request_is_checked_by_one_function():
    assert nights.check_request(("TST",), ["mean", "n"], 2) == (["TST"], ["mean", "n"], 2)
    with pytest.raises(ValueError, match="at least 1"):
        nights.check_request(["TST"], ["mean"], np.bool_(True))


def test_no_window_gives_an_empty_frame_with_every_column():
    out = nights.summarise(WEEK, _windows([]), columns=["TST"], statistics=["mean", "n"], min_nights=1)
    assert out.empty and list(out.columns) == ["participant_id", "window_start", "window_end", "TST__mean", "TST__n"]


def test_the_module_imports_nothing_above_preprocessing():
    """The layering rule (``tests/preprocessing/outcomes/test_layering.py``'s): no I/O module either."""
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(nights))
    imported = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module} | {
        a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert not {m for m in imported if m.startswith("riseup")}, imported
