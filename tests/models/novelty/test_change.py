"""``models.novelty.change``: the recent and usual averages against a day-by-day loop, what each may look back to, the
two changes, the normal size by the usual's length, and the planted falls at the days their shapes turn."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from riseup.models.novelty import change as ch
from riseup.models.novelty import scorer

SPANS = ch.Spans(recent_days=28, usual_ends=90, usual_days=365, min_recent=14, min_usual=56)
WHOLE_PAST = ch.Spans(recent_days=28, usual_ends=90, usual_days=None, min_recent=14, min_usual=56)
FAST = ch.Spans(recent_days=3, usual_ends=7, usual_days=28, min_recent=2, min_usual=14)


def _person(seed: int, n_days: int = 900):
    """Steps with ties, days without wear or value, and a detector that learns afresh on day 400."""
    rng = np.random.default_rng(seed)
    values = rng.integers(0, 30, size=n_days).astype("float64") * 500.0
    values[rng.random(n_days) < 0.05] = np.nan
    valid = rng.random(n_days) > 0.2
    since = np.where(np.arange(n_days) >= 400, 400, 0)
    return values, valid, since


def _days_of(day: int, values, valid, since, spans):
    """The recent and usual values of one day, from the definition."""
    def held(first, last):
        return [values[d] for d in range(max(first, since[day]), last + 1)
                if 0 <= d < len(values) and valid[d] and np.isfinite(values[d])]
    last = day - spans.usual_ends
    first = 0 if spans.usual_days is None else last - spans.usual_days + 1
    return held(day - spans.recent_days + 1, day), held(first, last)


@pytest.mark.parametrize("spans", [SPANS, WHOLE_PAST, FAST], ids=["a year", "whole past", "fast"])
def test_the_averages_are_the_definitions_day_by_day(spans):
    values, valid, since = _person(1)
    found = ch.gap(values, valid, since, spans)
    share, units = ch.change(found, relative=True), ch.change(found, relative=False)
    ranks = ch.rank_change(values, valid, since, spans)
    seen = 0
    for day in range(len(values)):
        recent, usual = _days_of(day, values, valid, since, spans)
        assert (found.n_recent[day], found.n_usual[day]) == (len(recent), len(usual))
        if len(recent) < spans.min_recent or len(usual) < spans.min_usual:
            assert not found.enough[day]
            assert np.isnan([share[day], units[day], ranks[day]]).all()
            continue
        seen += 1
        assert units[day] == pytest.approx(np.mean(recent) - np.mean(usual), abs=1e-6)
        assert share[day] == pytest.approx(np.mean(recent) / np.mean(usual) - 1.0, abs=1e-9)
        u = stats.mannwhitneyu(recent, usual).statistic / (len(recent) * len(usual))
        assert ranks[day] == pytest.approx(u - 0.5, abs=1e-12)
    assert seen > 200


def test_the_days_wanted_alone_give_the_same_ranks():
    values, valid, since = _person(2)
    every = ch.rank_change(values, valid, since, SPANS)
    at = np.array([899, 0, 250, 700])
    np.testing.assert_array_equal(ch.rank_change(values, valid, since, SPANS, at=at), every[at])


def test_nothing_after_a_day_changes_that_day():
    values, valid, since = _person(3)
    later, worn = values.copy(), valid.copy()
    later[601:] = 99_999.0
    worn[601:] = ~worn[601:]
    for spans in (SPANS, WHOLE_PAST, FAST):
        a, b = (ch.change(ch.gap(v, w, since, spans), relative=True) for v, w in ((values, valid), (later, worn)))
        np.testing.assert_array_equal(a[:601], b[:601])
        np.testing.assert_array_equal(ch.rank_change(values, valid, since, spans)[:601],
                                      ch.rank_change(later, worn, since, spans)[:601])


def test_a_fall_of_five_per_cent():
    values = np.r_[np.full(365, 7000.0), np.full(62, 9000.0), np.full(28, 6650.0)]
    every = np.ones(len(values), dtype=bool)
    found = ch.gap(values, every, np.zeros(len(values), dtype="int64"), SPANS)
    assert (found.recent[-1], found.usual[-1]) == (6650.0, 7000.0)
    assert (found.n_recent[-1], found.n_usual[-1]) == (28, 365)      # days 0 to 27 and 90 to 454 ago
    assert ch.change(found, relative=True)[-1] == pytest.approx(-0.05)


def test_a_usual_of_no_steps_has_no_share():
    values = np.zeros(400)
    found = ch.gap(values, np.ones(400, dtype=bool), np.zeros(400, dtype="int64"), SPANS)
    assert found.enough[-1] and np.isnan(ch.change(found, relative=True)[-1])
    assert ch.change(found, relative=False)[-1] == 0.0


def test_a_silence_keeps_the_usual_and_a_record_starts_it_again():
    day = np.arange(500)
    worn = np.ones(500, dtype=bool)
    worn[50:70] = False
    first = pd.Timestamp("2022-01-01")
    number = (first.to_datetime64().astype("datetime64[D]").astype("int64")) + day
    events = scorer.PersonEvents(known=pd.DatetimeIndex([first + pd.Timedelta(200, "D")]),
                                 over=pd.DatetimeIndex([first + pd.Timedelta(256, "D")]))
    states = scorer.window_states(number, worn, events, min_history_days=56, silence_days=15)
    since = ch.learned_since(states)
    assert states.restart[70] == scorer.RESTART_KEEP
    assert (since[:256] == 0).all() and (since[256:] == 256).all()
    found = ch.gap(np.ones(500), worn, since, SPANS)
    assert found.n_usual[199] == 90                       # days 0 to 109, less the 20 of the silence
    assert found.n_usual[345] == 0 and found.n_usual[346] == 1      # day 256 is the first of the new usual


def test_the_normal_size_is_the_spread_among_people_with_as_long_a_usual():
    rng = np.random.default_rng(0)
    n_usual = np.repeat([55, 56, 119, 120, 239, 240, 365], 400)
    spread = np.repeat([9.0, 0.4, 0.4, 0.3, 0.3, 0.2, 0.2], 400)
    changes = rng.normal(0, spread)
    changes[10] = changes[500] = np.nan
    people = np.arange(len(changes)) // 4
    size = ch.normal_size(changes, n_usual, people)
    for k, members in enumerate(([56, 119], [120, 239], [240, 365])):
        mine = np.isin(n_usual, members) & np.isfinite(changes)
        assert size.size[k] == pytest.approx(stats.median_abs_deviation(changes[mine], scale="normal"), rel=1e-4)
        assert size.size[k] == pytest.approx(spread[mine][0], rel=0.1)        # the SD, for a normal curve
        assert size.n_windows[k] == mine.sum() and size.n_people[k] == 200
    scores = size.score(changes, n_usual)
    assert np.isnan(scores[:400]).all()                    # under 56 days there is no normal size
    assert scores[401] == pytest.approx(changes[401] / size.size[0])


def test_a_few_extreme_changes_do_not_set_the_normal_size():
    changes = np.random.default_rng(1).normal(0, 0.22, size=8000)
    wild = np.r_[changes, np.full(5, 9.0)]
    assert np.std(wild) > 0.3
    plain, with_wild = (ch.normal_size(c, np.full(len(c), 300), np.arange(len(c))).size[2] for c in (changes, wild))
    assert plain == pytest.approx(0.22, rel=0.05) and with_wild == pytest.approx(plain, rel=0.01)


def test_the_falls_hold_their_sizes_on_the_days_they_turn():
    before = np.array([400, 365, 120, 91, 90, 29, 28, 1, 0, -5])
    slow = ch.fall("slow", before, size=1.0)
    assert slow[[0, 1, 2]] == pytest.approx([0.0, 0.0, 0.02]) and slow[7] == pytest.approx(0.06 - 0.04 / 120)
    assert ch.fall("plateau", before, size=1.0) == pytest.approx([0, 0, 0, 0, .06, .06, .06, .06, 0, 0])
    assert ch.fall("late", before, size=2.0) == pytest.approx([0, 0, 0, 0, 0, 0, .12, .12, 0, 0])
    assert ch.fall("uneven", before, size=0.5) == pytest.approx(2.0 * slow)
    steady = ch.fall("steady", before, size=1.0)
    assert steady[:5] == pytest.approx(0.0) and steady[7:] == pytest.approx([0.06 * 89 / 90, 0, 0])
    assert np.diff(ch.fall("steady", np.arange(90, 0, -1), size=2.0)) == pytest.approx(0.12 / 90)
    assert (ch.fall("slow", before, size=1.0)[8:] == 0).all()
    assert ch.fall("uneven", np.array([1]), size=50.0) == 1.0
    with pytest.raises(ValueError, match="shape"):
        ch.fall("sudden", before, size=1.0)


def test_the_published_fall_is_a_change_of_minus_4_7_per_cent():
    """A slow fall to 6 % at the record, read on the last 28 days: 5.5 % below, against a usual already 0.9 % down."""
    steps = np.full(500, 7000.0)
    planted = ch.plant(steps, 500, "slow", size=1.0)
    assert planted is not steps and (steps == 7000.0).all()
    found = ch.gap(planted, np.ones(500, dtype=bool), np.zeros(500, dtype="int64"), SPANS)
    assert ch.change(found, relative=True)[-1] == pytest.approx(-0.0468, abs=0.0001)


@pytest.mark.parametrize("bad", [dict(usual_ends=27), dict(recent_days=0), dict(min_recent=29), dict(min_usual=366),
                                 dict(usual_days=0), dict(min_usual=1.5)])
def test_spans_that_cannot_hold_are_refused(bad):
    good = dict(recent_days=28, usual_ends=90, usual_days=365, min_recent=14, min_usual=56)
    with pytest.raises(ValueError):
        ch.Spans(**{**good, **bad})
