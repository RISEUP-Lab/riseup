"""Windows placed from coverage rows.

``classical.place_windows`` builds coverage rows from the epochs it holds and places from them;
``place_windows_from_coverage`` does the same over a stored coverage table, for every participant
at once. ``place_windows`` once placed from the epochs directly, and on the local roots at six
settings of length, step and gap budget the two gave the same windows for every participant. The
last test here keeps that claim alive against feature stores written by the old code.
"""

import json

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing import schema
from riseup.preprocessing.io import canonical
from riseup.preprocessing.io import features as features_io
from riseup.preprocessing.tables import coverage
from riseup.preprocessing.windowing import classical

T = pd.Timestamp


def _epochs(spans, *, epoch_length_s=3600, participant_id="p1", session_id="s1"):
    stamps = np.concatenate(
        [pd.date_range(T(a), T(b), freq=f"{epoch_length_s}s", inclusive="left").to_numpy() for a, b in spans]
    )
    return pd.DataFrame(
        {
            "participant_id": pd.array([participant_id] * len(stamps), dtype="string"),
            "session_id": pd.array([session_id] * len(stamps), dtype="string"),
            "timestamp": stamps,
            "epoch_length_s": epoch_length_s,
        }
    )


#: A worked example: 1 March from 14:00, a 1-day hole (10 March), a 4-day hole
#: (21-24 March), 31 March until 19:00.
EXAMPLE = [("2026-03-01 14:00", "2026-03-10"), ("2026-03-11", "2026-03-21"), ("2026-03-25", "2026-03-31 19:00")]


def _grid(rows, length, step, gap=1):
    placed = classical.place_windows_from_coverage(
        rows, length=length, step_size=step, max_gap_days=gap, respect_sessions=True, deployment_regime="continuous"
    )
    return [(s.strftime("%d %b"), (e - pd.Timedelta(1, "D")).strftime("%d %b")) for s, e in
            zip(placed["window_start"], placed["window_end"])]


@pytest.mark.parametrize(
    "length, step, expected",
    [
        (7, 7, [("08 Mar", "14 Mar")]),
        (4, 4, [("05 Mar", "08 Mar"), ("09 Mar", "12 Mar"), ("13 Mar", "16 Mar"), ("17 Mar", "20 Mar"),
                ("25 Mar", "28 Mar")]),
    ],
)
def test_the_worked_example_places_exactly_its_units(length, step, expected):
    rows = coverage.build_coverage_table(_epochs(EXAMPLE), 3600)
    assert _grid(rows, length, step) == expected


@pytest.mark.parametrize("gap, whole_days", [(0, [8, 10, 6]), (1, [19, 6]), (4, [29])])
def test_a_blocks_whole_days_are_the_longest_window_placed_in_it(gap, whole_days):
    """1 March is partial, 31 March too, and a bridged hole counts: each block's whole days, and
    with a step of 1 a block of n whole days holds n - L + 1 windows of L days, none longer."""
    rows = coverage.build_coverage_table(_epochs(EXAMPLE), 3600)
    blocks = classical.block_whole_days(rows, max_gap_days=gap, respect_sessions=True,
                                        deployment_regime="continuous")
    assert list(blocks.columns) == classical.BLOCK_WHOLE_DAYS_COLUMNS
    assert list(blocks["whole_days"]) == whole_days
    for length in (1, 6, 8, max(whole_days), max(whole_days) + 1):
        assert len(_grid(rows, length, 1, gap)) == sum(max(0, n - length + 1) for n in whole_days)


def test_a_block_of_one_partial_day_holds_no_whole_day():
    rows = coverage.build_coverage_table(_epochs([("2026-03-01 09:00", "2026-03-01 17:00")]), 3600)
    blocks = classical.block_whole_days(rows, max_gap_days=0, respect_sessions=True)
    assert list(blocks["whole_days"]) == [0]
    assert classical.block_whole_days(rows.iloc[:0], max_gap_days=0, respect_sessions=True).empty


def test_one_day_units_include_a_bridged_empty_day():
    """A bridged hole is inside its block, so a one-day grid places it: an empty unit, recorded
    as such, never a silently missing one. Whether a task scores it is the task's question."""
    days = [s for s, _ in _grid(coverage.build_coverage_table(_epochs(EXAMPLE), 3600), 1, 1)]
    assert "10 Mar" in days and "01 Mar" not in days and "31 Mar" not in days
    assert len(days) == 19 + 6


def test_many_participants_at_once_equal_one_at_a_time():
    """Two sessions sharing a day, a session boundary, several people: the multi-participant
    grid is the per-participant placement, row for row."""
    epochs = pd.concat(
        [
            _epochs([("2026-01-01 10:00", "2026-01-09 09:00")], participant_id="a", session_id="s1"),
            _epochs([("2026-01-09 11:00", "2026-01-20")], participant_id="a", session_id="s2"),
            _epochs([("2026-02-01", "2026-02-05"), ("2026-02-08 06:00", "2026-03-01")], participant_id="b"),
        ],
        ignore_index=True,
    )
    rows = coverage.build_coverage_table(epochs, 3600)
    for respect in (True, False):
        for length, step, gap in [(7, 7, 1), (3, 1, 0), (2, 2, 3)]:
            grid = classical.place_windows_from_coverage(
                rows, length=length, step_size=step, max_gap_days=gap, respect_sessions=respect
            )
            expected = [
                (person, s, e)
                for person, frame in epochs.groupby("participant_id", sort=True)
                for s, e in classical.place_windows(
                    frame, epoch_length_s=3600, length=length, step_size=step, max_gap_days=gap,
                    respect_sessions=respect,
                )
            ]
            got = grid[["participant_id", "window_start", "window_end"]]
            assert list(got.itertuples(index=False, name=None)) == expected


def test_each_window_carries_its_blocks_session():
    """A window never spans two blocks, so it takes its block's session_id; a store recording no
    session gives <NA>; never part of the key."""
    epochs = pd.concat(
        [
            _epochs([("2026-01-01", "2026-01-09")], participant_id="a", session_id="s1"),
            _epochs([("2026-01-09 11:00", "2026-01-20")], participant_id="a", session_id="s2"),
            _epochs([("2026-02-01", "2026-02-10")], participant_id="b").assign(
                session_id=pd.array([None] * 216, dtype="string")),
        ],
        ignore_index=True,
    )
    grid = classical.place_windows_from_coverage(
        coverage.build_coverage_table(epochs, 3600), length=3, step_size=3, max_gap_days=1, respect_sessions=True)
    assert list(grid.columns) == ["participant_id", "session_id", "window_start", "window_end"]
    assert str(grid["session_id"].dtype) == schema.ID_DTYPE
    a = grid.loc[grid["participant_id"] == "a"]
    assert set(a.loc[a["window_end"] <= T("2026-01-09"), "session_id"]) == {"s1"}
    assert set(a.loc[a["window_start"] >= T("2026-01-10"), "session_id"]) == {"s2"}
    assert grid.loc[grid["participant_id"] == "b", "session_id"].isna().all()


def test_session_ids_on_placed_windows_leave_the_sweep_unchanged():
    """The sweep places from the same block bounds; its rows are the placement, session for session."""
    epochs = pd.concat(
        [
            _epochs([("2026-01-01 10:00", "2026-01-09 09:00")], participant_id="a", session_id="s1"),
            _epochs([("2026-01-09 11:00", "2026-01-20")], participant_id="a", session_id="s2"),
        ],
        ignore_index=True,
    )
    for length, step in [(1, 1), (3, 2)]:
        placed = classical.place_windows(epochs, epoch_length_s=3600, length=length, step_size=step,
                                         max_gap_days=1, respect_sessions=True)
        grid = classical.place_windows_from_coverage(
            coverage.build_coverage_table(epochs, 3600), length=length, step_size=step, max_gap_days=1,
            respect_sessions=True)
        assert list(zip(grid["window_start"], grid["window_end"])) == [(T(s), T(e)) for s, e in placed]


def test_an_empty_table_places_nothing_and_bad_settings_are_refused():
    empty = pd.DataFrame(columns=schema.COVERAGE_COLUMNS).astype(schema.COVERAGE_DTYPES)
    placed = classical.place_windows_from_coverage(empty, length=7, step_size=7, max_gap_days=1, respect_sessions=True)
    assert placed.empty and list(placed.columns) == classical.PLACED_WINDOW_COLUMNS
    with pytest.raises(ValueError, match="step_size"):
        classical.place_windows_from_coverage(empty, length=7, step_size=8, max_gap_days=1, respect_sessions=True)


@pytest.mark.parametrize("slug", ["E60_L5_S1_enmo", "E3600_L5_S1_enmo"])
def test_the_grid_is_the_feature_store_the_old_code_wrote(icl_store, slug):
    """The ICL feature stores were placed by the code before this change, from the same
    canonical build: their windows are the grid computed from coverage, exactly."""
    config = json.loads((icl_store / "features" / slug / "config.json").read_text(encoding="utf-8"))
    build = canonical.read_build_record(icl_store) or {}
    if config.get("canonical_build_id") is None or config["canonical_build_id"] != build.get("build_id"):
        pytest.skip(f"{slug} was not computed from the current canonical build")
    length_s = int(slug.split("_")[0][1:])
    epochs = canonical.read_canonical_tables(icl_store, tables=["epochs"], epoch_length_s=length_s,
                                             progress=False)["epochs"]
    grid = classical.place_windows_from_coverage(
        coverage.build_coverage_table(epochs, length_s),
        length=int(config["length"]), step_size=int(config["step_size"]),
        max_gap_days=int(config["max_gap_days"]), respect_sessions=bool(config["respect_sessions"]),
        deployment_regime=canonical.dataset_deployment_regime(icl_store),
    )
    stored = features_io.read_feature_tables(icl_store, slug, tables=["window_qc"])["window_qc"]
    # The windows, then each window's session: the sweep's row reduces its epochs' sessions
    # (agree or <NA>), the placement takes its block's, and with respect_sessions the two agree.
    key = ["participant_id", "window_start", "window_end"]
    columns = key if not config["respect_sessions"] else classical.PLACED_WINDOW_COLUMNS
    stored = (
        stored[columns]
        .astype(grid[columns].dtypes.to_dict())
        .sort_values(key)
        .reset_index(drop=True)
    )
    assert len(stored) > 0
    pd.testing.assert_frame_equal(grid[columns].sort_values(key).reset_index(drop=True), stored)


def test_a_coverage_table_of_two_resolutions_is_refused():
    hourly = coverage.build_coverage_table(_epochs(EXAMPLE), 3600)
    minutes = coverage.build_coverage_table(_epochs(EXAMPLE, epoch_length_s=60), 60)
    with pytest.raises(ValueError, match="one resolution per call"):
        classical.place_windows_from_coverage(
            pd.concat([hourly, minutes], ignore_index=True), length=4, step_size=4, max_gap_days=1,
            respect_sessions=True, deployment_regime="continuous",
        )
