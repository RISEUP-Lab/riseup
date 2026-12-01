"""The calendar a day's reconstruction is conditioned on, and the night of a day, from its start alone.

What this file holds: a noon day carries the calendar of the two dates it covers and a midnight day of one;
the night block falls on the clock hours 22 to 08 whatever hour the day starts at; a non-hourly grid or a start
off the hour is refused; and the module loads no torch.
"""

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from riseup.models import schema
from riseup.models.data import calendar


def _start(text):
    return np.array([pd.Timestamp(text).value], dtype=np.int64)


def _row(start):
    return dict(zip(calendar.DAY_COVARIATES, calendar.day_covariates(start)[0]))


def test_a_noon_day_carries_the_calendar_of_both_dates_it_covers():
    # Friday 6 March 2026, 12:00 to Saturday 7 March, 12:00: the day dated Saturday.
    row = _row(_start("2026-03-06 12:00"))
    assert row["weekend_first"] == 0.0 and row["weekend_last"] == 1.0
    saturday = 2 * np.pi * 5 / 7
    assert row["dow_cos"] == pytest.approx(np.cos(saturday)) and row["dow_sin"] == pytest.approx(np.sin(saturday))
    season = 2 * np.pi * pd.Timestamp("2026-03-07").dayofyear / schema.PERSON_YEAR_DAYS
    assert row["season_cos"] == pytest.approx(np.cos(season), abs=1e-6)
    # Sunday night into Monday is not Friday night into Saturday.
    sunday_night = _row(_start("2026-03-08 12:00"))
    assert sunday_night["weekend_first"] == 1.0 and sunday_night["weekend_last"] == 0.0


def test_a_midnight_day_covers_one_date():
    row = _row(_start("2026-03-07 00:00"))
    assert row["weekend_first"] == row["weekend_last"] == 1.0
    assert calendar.day_covariates(np.array([], dtype=np.int64)).shape == (0, len(calendar.DAY_COVARIATES))


@pytest.mark.parametrize("hour", [0, 1, 12, 23])
def test_the_night_block_is_the_clock_hours_22_to_08_whatever_the_start(hour):
    start = _start(f"2026-03-06 {hour:02d}:00")
    hours = calendar.clock_hours(start, epochs_per_day=24)[0]
    assert hours[0] == hour and sorted(hours) == list(range(24))
    night = calendar.night_mask(start, epochs_per_day=24)[0]
    assert night.sum() == 10 and set(hours[night]) == calendar.NIGHT_CLOCK_HOURS


def test_a_grid_other_than_hourly_or_a_start_off_the_hour_is_refused():
    with pytest.raises(ValueError, match="hourly"):
        calendar.clock_hours(_start("2026-03-06 12:00"), epochs_per_day=48)
    with pytest.raises(ValueError, match="on the hour"):
        calendar.night_mask(_start("2026-03-06 12:30"), epochs_per_day=24)


def test_the_calendar_loads_no_torch():
    code = ("import sys; from riseup.models.data import calendar; "
            "assert 'torch' not in sys.modules, 'torch loaded'")
    subprocess.run([sys.executable, "-c", code], check=True)
