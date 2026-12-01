"""``classical._bounds_from_coverage`` in one pass gives exactly what the block-by-block loop gave.

The loop selected each block's rows with a boolean mask over its participant's rows: one selection
per block, and a cohort can hold many blocks per participant, so an experiment's unit grid at
cohort scale spent most of planning there.
``_block_extents`` assigns every row to its block in one
pass. ``_loop_bounds`` below is the replaced loop, verbatim: the oracle every case is checked
against, field by field and type by type, so a block's clip, its session and the order of blocks and
participants are all held.
"""

import numpy as np
import pandas as pd
import pytest

from riseup.preprocessing import schema
from riseup.preprocessing.windowing import classical, segments


def _loop_bounds(rows, *, max_gap_days, respect_sessions, deployment_regime=None):
    """The block-by-block implementation ``_block_extents`` replaced (verbatim but for its name)."""
    blocks = segments.find_coverage_blocks(
        rows[[schema.PARTICIPANT_ID_COLUMN, schema.SESSION_COLUMN, "date"]],
        max_gap_days=max_gap_days,
        respect_sessions=respect_sessions,
        deployment_regime=deployment_regime,
    )
    one_day = pd.Timedelta(1, "D")
    by_person = dict(tuple(rows.groupby(schema.PARTICIPANT_ID_COLUMN, sort=False)))
    out = []
    for person, person_blocks in blocks.groupby(schema.PARTICIPANT_ID_COLUMN, sort=True):
        own = by_person[person]
        day = own["date"]
        sessions = own[schema.SESSION_COLUMN].astype("string") if respect_sessions else None
        spans = []
        for row in person_blocks.itertuples():
            inside = ((day >= row.first_date) & (day <= row.last_date)).to_numpy(dtype=bool)
            if sessions is not None:
                same = sessions.isna() if pd.isna(row.session_id) else sessions == row.session_id
                inside &= same.to_numpy(dtype=bool, na_value=False)
            if not inside.any():
                continue
            first = own.loc[inside, "first_epoch"].min()
            clip_start = first.normalize() + (one_day if first != first.normalize() else pd.Timedelta(0))
            clip_end = own.loc[inside, "last_epoch_end"].max().normalize()
            spans.append(classical._BlockSpan(row.first_date, row.last_date + one_day, clip_start, clip_end,
                                              session_id=row.session_id))
        out.append((str(person), spans))
    return out


def _same_value(a, b) -> bool:
    if type(a) is not type(b):
        return False
    if a is pd.NA or a is pd.NaT:
        return b is a
    if isinstance(a, pd.Timestamp):
        return a == b and a.unit == b.unit
    return a == b


def _assert_same(got, want):
    assert [p for p, _ in got] == [p for p, _ in want]
    for (person, spans), (_, expected) in zip(got, want):
        assert len(spans) == len(expected), person
        for span, other in zip(spans, expected):
            for field in classical._BlockSpan._fields:
                assert _same_value(getattr(span, field), getattr(other, field)), (person, field, span, other)


def _random_coverage(rng, *, n_people, sessions, partial_days, nat_epochs=False):
    frames = []
    for i in range(n_people):
        n_sessions = int(rng.integers(1, 4)) if sessions else 1
        for s in range(n_sessions):
            n_days = int(rng.integers(1, 60))
            steps = rng.choice([1, 1, 1, 2, 3, 9], size=n_days)
            start = pd.Timestamp("2024-01-01") + pd.Timedelta(int(rng.integers(0, 90)), "D")
            date = start + pd.to_timedelta(np.cumsum(steps) - steps[0], "D")
            hours = rng.integers(0, 23, size=n_days) * (rng.random(n_days) < (0.3 if partial_days else 0))
            first = date + pd.to_timedelta(hours, "h")
            ends = date + pd.Timedelta(1, "D") - pd.to_timedelta(
                rng.integers(0, 5, size=n_days) * (rng.random(n_days) < (0.3 if partial_days else 0)), "h")
            if nat_epochs:
                first = pd.Series(first).where(rng.random(n_days) > 0.2).to_numpy()
            session = (pd.NA if (sessions and rng.random() < 0.3) else f"s{s}") if sessions else pd.NA
            frames.append(pd.DataFrame({
                "participant_id": f"p{i:03d}", "session_id": session, "date": date, "first_epoch": first,
                "last_epoch_end": ends, "n_epochs": 24, "epoch_length_s": 3600}))
    rows = pd.concat(frames, ignore_index=True)
    rows = rows.sample(frac=1.0, random_state=int(rng.integers(0, 1000))).reset_index(drop=True)
    return rows.astype({"participant_id": "string", "session_id": "string", "date": "datetime64[ns]",
                        "first_epoch": "datetime64[ns]", "last_epoch_end": "datetime64[ns]"})


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("respect_sessions", [True, False])
@pytest.mark.parametrize("max_gap_days", [0, 1, 3])
def test_one_pass_equals_the_block_by_block_loop(seed, respect_sessions, max_gap_days):
    rng = np.random.default_rng(seed)
    rows = _random_coverage(rng, n_people=int(rng.integers(1, 12)), sessions=seed % 3 != 0,
                            partial_days=seed % 2 == 0, nat_epochs=seed % 4 == 1)
    regime = None if seed % 2 else "continuous"
    outcomes = []
    for bounds in (classical._bounds_from_coverage, _loop_bounds):
        try:
            outcomes.append(bounds(rows, max_gap_days=max_gap_days, respect_sessions=respect_sessions,
                                   deployment_regime=regime))
        except AttributeError as error:  # a block whose every first_epoch is NaT: NaT has no normalize()
            outcomes.append(type(error))
    got, want = outcomes
    if isinstance(want, type):
        assert got is want
    else:
        _assert_same(got, want)


def test_two_sessions_sharing_a_day_keep_their_own_rows():
    # Two deployments meet on 10 Jan, each with its own row for it: under respect_sessions each block's
    # clip is read from its own rows only, so the first ends at its own last epoch and the second
    # starts at its own first.
    rows = pd.DataFrame({
        "participant_id": ["a"] * 4, "session_id": ["s1", "s1", "s2", "s2"],
        "date": pd.to_datetime(["2024-01-09", "2024-01-10", "2024-01-10", "2024-01-11"]),
        "first_epoch": pd.to_datetime(["2024-01-09 05:00", "2024-01-10 00:00", "2024-01-10 13:00", "2024-01-11 00:00"]),
        "last_epoch_end": pd.to_datetime(
            ["2024-01-10 00:00", "2024-01-10 12:00", "2024-01-11 00:00", "2024-01-11 20:00"]),
        "n_epochs": 1, "epoch_length_s": 3600,
    }).astype({"participant_id": "string", "session_id": "string"})
    for respect in (True, False):
        _assert_same(classical._bounds_from_coverage(rows, max_gap_days=1, respect_sessions=respect),
                     _loop_bounds(rows, max_gap_days=1, respect_sessions=respect))


def test_no_rows_gives_no_blocks():
    rows = pd.DataFrame({c: [] for c in ("participant_id", "session_id", "date", "first_epoch", "last_epoch_end",
                                         "n_epochs", "epoch_length_s")}).astype(
        {"participant_id": "string", "session_id": "string", "date": "datetime64[ns]",
         "first_epoch": "datetime64[ns]", "last_epoch_end": "datetime64[ns]"})
    assert classical._bounds_from_coverage(rows, max_gap_days=1, respect_sessions=True) == []
