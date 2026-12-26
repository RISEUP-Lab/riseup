"""An example recording cut into stretches and windows: the sketch beside Study design ③ and in the docs.

**Made up, then cut by the real placement.** The recording is the worked example of the methods page
(``docs/developer/preprocessing/user-guide/methods/segmentation-and-windowing.md``): 1 to 27 March, with 6 March missing (one
day) and 11 to 19 March missing (nine days). It is written as a small canonical coverage table
(:func:`example_coverage`), and the two steps are the library's own:

- **segmentation**, the stretches: ``windowing.segments.find_coverage_blocks``, the call
  ``classical.place_windows_from_coverage`` makes for its block bounds;
- **windowing**, the windows: ``windowing.classical.place_windows_from_coverage``, the placement a task's units
  (``models.tasks.units.unit_grid``) and a feature set's sweep both use.

Nothing here re-implements either, so the sketch shows what those settings would do to a recording, and a test
holds it to the placement. Every example day is recorded from midnight to midnight, so a stretch's whole days are
its days and the sweep's clip to complete days changes nothing. The resolution does not change where windows fall,
so the example has one (hourly), and the sketch is the same at any.

**Pure**: no file, no figure. ``riseup.viz.render.mpl.windowing_example_figure`` draws it, and
``riseup.viz.views.study_design.sketch_caption`` says what it shows.
"""

from __future__ import annotations

import dataclasses
import math

import pandas as pd

from riseup.preprocessing import schema
from riseup.preprocessing.windowing import classical
from riseup.preprocessing.windowing import segments

__all__ = [
    "EXAMPLE_DAYS",
    "EXAMPLE_MISSING_DAYS",
    "EXAMPLE_SETTINGS",
    "EXAMPLE_START",
    "WindowingExample",
    "example_coverage",
    "windowing_example",
]

#: The example's first day.
EXAMPLE_START: pd.Timestamp = pd.Timestamp("2026-03-01")

#: The example's calendar days, from :data:`EXAMPLE_START`: 1 to 27 March.
EXAMPLE_DAYS: int = 27

#: The days of the month with no recording: 6 March, and 11 to 19 March.
EXAMPLE_MISSING_DAYS: frozenset[int] = frozenset({6, *range(11, 20)})

#: The worked example's settings, drawn until the reader's own are complete: 7-day windows, a new one every day,
#: gaps of up to 2 days bridged (the methods page's step 2).
EXAMPLE_SETTINGS: dict[str, int] = {"length": 7, "step_size": 1, "max_gap_days": 2}

#: The example's one participant and resolution. One session, unnamed: a session boundary would end a stretch too,
#: and the example shows gaps only.
_PERSON = "example"
_EPOCH_LENGTH_S = 3600
#: Whether a session boundary ends a stretch, as a task's windows have it (``models.tasks.units.RESPECT_SESSIONS``,
#: which ``viz`` may not import). With one session it changes nothing here.
_RESPECT_SESSIONS = True


def example_coverage() -> pd.DataFrame:
    """The example recording as a canonical coverage table: one row per recorded day, each midnight to midnight.

    Passes ``schema.assert_canonical_coverage``.
    """
    day = pd.Timedelta(1, "D")
    dates = [EXAMPLE_START + i * day for i in range(EXAMPLE_DAYS) if (i + 1) not in EXAMPLE_MISSING_DAYS]
    per_day = 86_400 // _EPOCH_LENGTH_S
    frame = pd.DataFrame({
        schema.PARTICIPANT_ID_COLUMN: _PERSON,
        schema.SESSION_COLUMN: pd.NA,
        "date": dates,
        "first_epoch": dates,
        "last_epoch_end": [d + day for d in dates],
        "n_epochs": per_day,
        "epoch_length_s": _EPOCH_LENGTH_S,
    })
    return frame[schema.COVERAGE_COLUMNS].astype(schema.COVERAGE_DTYPES)


@dataclasses.dataclass(frozen=True)
class WindowingExample:
    """What the sketch draws, for one set of window settings.

    Attributes
    ----------
    days : pandas.DataFrame
        Every calendar day of the example: ``date``, ``recorded`` (bool).
    stretches : pandas.DataFrame
        One row per stretch segmentation finds: ``first_date``, ``end`` (the day after its last), ``n_days`` and
        ``n_recorded_days`` (``segments.BLOCK_COLUMNS``' meanings).
    windows : pandas.DataFrame
        One row per window cut: ``window_start``, ``window_end`` (the day after its last) and ``lane``, the row it is
        drawn in so that overlapping windows sit one under another (windows ``k`` apart in a stretch, ``k`` being
        the window length over the step rounded up, never overlap, and share a lane).
    length, step_size, max_gap_days : int
        The settings drawn.
    n_lanes : int
        How many lanes the windows take; at least 1, so an empty row is still drawn.
    """

    days: pd.DataFrame
    stretches: pd.DataFrame
    windows: pd.DataFrame
    length: int
    step_size: int
    max_gap_days: int
    n_lanes: int


def windowing_example(*, length: int, step_size: int, max_gap_days: int) -> WindowingExample:
    """The example recording's stretches and windows under these settings. **Pure.**

    Parameters
    ----------
    length, step_size, max_gap_days : int
        A task's ``unit`` settings, in whole days, as ``classical.place_windows_from_coverage`` takes them (no
        defaults; :data:`EXAMPLE_SETTINGS` are the worked example's).

    Raises
    ------
    ValueError
        Settings the placement refuses (a step longer than the window, say), in its own words.
    """
    coverage = example_coverage()
    day = pd.Timedelta(1, "D")
    recorded = set(coverage["date"])
    every = [EXAMPLE_START + i * day for i in range(EXAMPLE_DAYS)]
    days = pd.DataFrame({"date": every, "recorded": [d in recorded for d in every]})
    blocks = segments.find_coverage_blocks(
        coverage[[schema.PARTICIPANT_ID_COLUMN, schema.SESSION_COLUMN, "date"]],
        max_gap_days=max_gap_days, respect_sessions=_RESPECT_SESSIONS,
    )
    stretches = pd.DataFrame({
        "first_date": blocks["first_date"].to_numpy(),
        "end": (blocks["last_date"] + day).to_numpy(),
        "n_days": blocks["n_days"].to_numpy(),
        "n_recorded_days": blocks["n_recorded_days"].to_numpy(),
    })
    placed = classical.place_windows_from_coverage(
        coverage, length=length, step_size=step_size, max_gap_days=max_gap_days,
        respect_sessions=_RESPECT_SESSIONS,
    )
    every_k = math.ceil(length / step_size)
    lanes = []
    for _, stretch in stretches.iterrows():
        inside = placed.loc[(placed["window_start"] >= stretch["first_date"])
                            & (placed["window_end"] <= stretch["end"])].sort_values("window_start")
        lanes += [(start, end, i % every_k) for i, (start, end) in
                  enumerate(zip(inside["window_start"], inside["window_end"]))]
    windows = pd.DataFrame(lanes, columns=["window_start", "window_end", "lane"]).astype(
        {"window_start": "datetime64[ns]", "window_end": "datetime64[ns]", "lane": "int64"})
    n_lanes = int(windows["lane"].max()) + 1 if len(windows) else 1
    return WindowingExample(days=days, stretches=stretches, windows=windows, length=int(length),
                            step_size=int(step_size), max_gap_days=int(max_gap_days), n_lanes=n_lanes)
