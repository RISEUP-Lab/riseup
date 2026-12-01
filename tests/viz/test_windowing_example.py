"""The example sketch beside Study design ③: cut by the library's own placement, never a second one.

``riseup.viz.views.windowing_example`` builds a made-up recording (the methods page's worked example) as a coverage
table, and takes its stretches and windows from ``windowing.segments`` and ``windowing.classical``; these tests hold
the sketch equal to the placement, and to the worked example the docs page draws by hand.
"""

from __future__ import annotations

import pandas as pd
import pytest

from riseup.preprocessing import schema
from riseup.preprocessing.windowing import classical
from riseup.viz.render import mpl
from riseup.viz.views import study_design as view
from riseup.viz.views import windowing_example as example

SETTINGS = [
    (7, 1, 2), (7, 1, 0), (7, 7, 2), (3, 3, 2), (3, 1, 1), (1, 1, 0), (1, 1, 9), (14, 1, 9), (14, 7, 9), (28, 1, 9),
]


def test_the_example_recording_is_a_canonical_coverage_table():
    coverage = example.example_coverage()
    schema.assert_canonical_coverage(coverage)
    days = coverage["date"].dt.day.tolist()
    assert days == [d for d in range(1, 28) if d != 6 and not 11 <= d <= 19]
    assert (coverage["last_epoch_end"] - coverage["first_epoch"] == pd.Timedelta(1, "D")).all()


@pytest.mark.parametrize("length, step_size, max_gap_days", SETTINGS)
def test_the_stretches_and_windows_are_the_placements_own(length, step_size, max_gap_days):
    drawn = example.windowing_example(length=length, step_size=step_size, max_gap_days=max_gap_days)
    coverage = example.example_coverage()
    placed = classical.place_windows_from_coverage(coverage, length=length, step_size=step_size,
                                                   max_gap_days=max_gap_days, respect_sessions=True)
    assert list(zip(drawn.windows["window_start"], drawn.windows["window_end"])) == list(
        zip(placed["window_start"], placed["window_end"]))
    whole = classical.block_whole_days(coverage, max_gap_days=max_gap_days, respect_sessions=True)
    assert drawn.stretches["n_days"].tolist() == whole["whole_days"].tolist()
    assert ((drawn.stretches["end"] - drawn.stretches["first_date"]).dt.days == drawn.stretches["n_days"]).all()


def test_the_worked_example_of_the_methods_page():
    drawn = example.windowing_example(**example.EXAMPLE_SETTINGS)
    assert example.EXAMPLE_SETTINGS == {"length": 7, "step_size": 1, "max_gap_days": 2}
    assert drawn.stretches["n_days"].tolist() == [10, 8]
    assert drawn.stretches["n_recorded_days"].tolist() == [9, 8]
    assert len(drawn.windows) == 6
    assert len(example.windowing_example(length=7, step_size=7, max_gap_days=2).windows) == 2
    assert len(example.windowing_example(length=3, step_size=3, max_gap_days=2).windows) == 5


def test_the_longest_gap_bridged_changes_the_stretches():
    none = example.windowing_example(length=1, step_size=1, max_gap_days=0)
    two = example.windowing_example(length=1, step_size=1, max_gap_days=2)
    nine = example.windowing_example(length=1, step_size=1, max_gap_days=9)
    assert len(none.stretches) == 3 and len(two.stretches) == 2 and len(nine.stretches) == 1
    assert none.stretches["n_days"].tolist() == [5, 4, 8]


def test_the_days_are_every_calendar_day_with_whether_it_was_recorded():
    drawn = example.windowing_example(**example.EXAMPLE_SETTINGS)
    assert len(drawn.days) == example.EXAMPLE_DAYS == 27
    missing = drawn.days.loc[~drawn.days["recorded"], "date"].dt.day.tolist()
    assert missing == sorted(example.EXAMPLE_MISSING_DAYS) == [6, *range(11, 20)]


@pytest.mark.parametrize("length, step_size, max_gap_days", SETTINGS)
def test_windows_sharing_a_lane_never_overlap(length, step_size, max_gap_days):
    drawn = example.windowing_example(length=length, step_size=step_size, max_gap_days=max_gap_days)
    for _, lane in drawn.windows.groupby("lane"):
        lane = lane.sort_values("window_start")
        assert (lane["window_start"].iloc[1:].to_numpy() >= lane["window_end"].iloc[:-1].to_numpy()).all()
    assert drawn.n_lanes == (int(drawn.windows["lane"].max()) + 1 if len(drawn.windows) else 1)


def test_settings_the_placement_refuses_are_refused_in_its_words():
    with pytest.raises(ValueError, match="step_size"):
        example.windowing_example(length=3, step_size=4, max_gap_days=0)


def _texts(fig) -> list[str]:
    ax = fig.axes[0]
    return [t.get_text() for t in ax.texts] + [t.get_text() for t in ax.get_yticklabels()]


def test_the_figure_draws_three_rows_and_says_when_no_window_fits():
    fig = mpl.windowing_example_figure(example.windowing_example(**example.EXAMPLE_SETTINGS))
    texts = _texts(fig)
    assert [t for t in texts if t in mpl.WINDOWING_ROWS] == list(mpl.WINDOWING_ROWS)
    assert "No window fits" not in texts
    assert [t.get_text() for t in fig.axes[0].get_xticklabels()] == [str(d) for d in range(1, 28)]
    empty = mpl.windowing_example_figure(example.windowing_example(length=28, step_size=1, max_gap_days=9))
    assert "No window fits" in _texts(empty)


def test_the_caption_says_whose_settings_are_drawn():
    worked = view.sketch_caption(**example.EXAMPLE_SETTINGS, yours=False)
    assert worked == ("An example recording, not your data. Example settings: 7-day windows, a new one every day; "
                      "gaps of up to 2 days are bridged.")
    assert view.sketch_caption(length=1, step_size=1, max_gap_days=0, yours=True) == (
        "Your settings, on an example recording.")
