"""``models.novelty.recent_change``: the score against the definition worked by hand on both comparisons and both
directions, that nothing after a day changes it, what a record and a silence do to the days read, the rows a round
stores, and what is refused."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from riseup.models import registry
from riseup.models.novelty import change
from riseup.models.novelty import recent_change as rc
from riseup.models.novelty import scorer
from riseup.preprocessing.windowing import stream

SLOW = change.Spans(recent_days=28, usual_ends=90, usual_days=365, min_recent=14, min_usual=56)
FAST = change.Spans(recent_days=3, usual_ends=7, usual_days=28, min_recent=2, min_usual=14)
START = pd.Timestamp("2022-01-01")
NONE = scorer.PersonEvents(pd.DatetimeIndex([]), pd.DatetimeIndex([]))


def _config(spans=SLOW, compare="places", direction="low", feature="steps_total", **kw):
    return rc.Config(spans=spans, compare=compare, domain="activity", feature=feature, direction=direction,
                     min_history_days=kw.pop("min_history_days", 56), reset_after_days=kw.pop("reset_after_days", 15))


def _days(valid) -> stream.StreamDays:
    """Consecutive windows whose valid days are ``valid``: the model reads their dates and that flag alone."""
    valid = np.asarray(valid, dtype=bool)
    n = len(valid)
    dates = pd.date_range(START, periods=n, freq="D")
    held = {"participant_id": "p1", "dates": dates, "scored": valid}
    return stream.StreamDays(**{f.name: held.get(f.name) for f in dataclasses.fields(stream.StreamDays)})


def _person(seed: int = 0, n: int = 700, worn: float = 0.9):
    rng = np.random.default_rng(seed)
    return rng.integers(4, 30, size=n) * 500.0, rng.random(n) < worn


def _score(values, valid, config, events=NONE) -> pd.DataFrame:
    """One row a valid day, a column an output, missing where nothing is stored."""
    scores, features = rc.score_person(_days(valid), pd.DataFrame({config.feature: values}), events, config)
    rows = pd.concat([scores, features], ignore_index=True)
    return rows.pivot(index="date", columns="output", values="value")


def _by_hand(values, valid, day: int, config, first: int = 0):
    """The score of one day from the definition, or None without enough days."""
    s = config.spans
    recent = [values[d] for d in range(max(first, day - s.recent_days + 1), day + 1) if valid[d]]
    last = day - s.usual_ends
    usual = [values[d] for d in range(max(first, last - s.usual_days + 1), last + 1) if valid[d]]
    if len(recent) < s.min_recent or len(usual) < s.min_usual:
        return None
    if config.compare == "averages":
        found = np.mean(recent) - np.mean(usual)
        return found if config.direction == "high" else -found
    place = np.mean([(np.sum(np.less(usual, x)) + 0.5 * np.sum(np.equal(usual, x))) / len(usual) for x in recent])
    return place if config.direction == "high" else 1 - place


@pytest.mark.parametrize("direction", scorer.DIRECTIONS)
@pytest.mark.parametrize("compare", rc.COMPARISONS)
@pytest.mark.parametrize("spans", [SLOW, FAST], ids=["slow", "fast"])
def test_the_score_is_the_definitions_day_by_day(spans, compare, direction):
    values, valid = _person(1)
    config = _config(spans, compare, direction)
    got = _score(values, valid, config)["daily.m1"]
    ready = np.flatnonzero(np.cumsum(valid) - valid >= 56)[0]                 # the first day after 56 valid ones
    seen = 0
    for day in np.flatnonzero(valid):
        expected = _by_hand(values, valid, day, config) if day >= ready else None
        found = got[START + pd.Timedelta(int(day), "D")]
        if expected is None:
            assert np.isnan(found)
        else:
            seen += 1
            assert found == pytest.approx(expected, abs=1e-6)
    assert seen > 300


def test_a_fall_in_a_feature_read_low_raises_the_score_and_a_rise_lowers_it():
    values, valid = _person(2)
    usual = _score(values, valid, _config())["daily.m1"].iloc[-1]
    for factor, higher in ((0.7, True), (1.3, False)):
        moved = values.copy()
        moved[-28:] *= factor
        assert (_score(moved, valid, _config())["daily.m1"].iloc[-1] > usual) == higher
        assert (_score(moved, valid, _config(direction="high"))["daily.m1"].iloc[-1] < 1 - usual) == higher
    lowest = values.copy()
    lowest[-28:] = 0.0                                                         # every recent day below every usual one
    assert _score(lowest, valid, _config())["daily.m1"].iloc[-1] == 1.0


def test_nothing_after_a_day_changes_its_rows():
    values, valid = _person(3)
    later, worn = values.copy(), valid.copy()
    later[501:] = 99_999.0
    worn[501:] = ~worn[501:]
    eve = START + pd.Timedelta(500, "D")
    record = scorer.PersonEvents(pd.DatetimeIndex([eve + pd.Timedelta(1, "D")]), pd.DatetimeIndex([]))
    for spans, compare in ((SLOW, "places"), (FAST, "averages")):
        config = _config(spans, compare)
        before = _score(values, valid, config).loc[:eve]
        assert before["daily.m1"].notna().sum() > 200
        pd.testing.assert_frame_equal(before, _score(later, worn, config).loc[:eve])
        pd.testing.assert_frame_equal(before, _score(values, valid, config, record).loc[:eve])


def test_after_a_record_only_the_days_since_are_read_and_a_silence_forgets_nothing():
    values, valid = _person(4, n=900, worn=1.1)
    config = _config()
    # A record on day 400, over on day 456: learned afresh from day 456. A score needs 56 days that ended 90 days
    # before it, so the first is on day 456 + 56 - 1 + 90 = 601.
    events = scorer.PersonEvents(pd.DatetimeIndex([START + pd.Timedelta(400, "D")]),
                                 pd.DatetimeIndex([START + pd.Timedelta(456, "D")]))
    ill = _score(values, valid, config, events)
    after = ill.loc[START + pd.Timedelta(456, "D"):, "daily.m1"].dropna()
    assert after.index[0] == START + pd.Timedelta(601, "D")
    for day in (601, 700, 899):
        assert after[START + pd.Timedelta(day, "D")] == pytest.approx(_by_hand(values, valid, day, config, first=456))
    # The days between the record and its end keep a score, marked frozen, and are not joined.
    dormant = ill.loc[START + pd.Timedelta(400, "D"):START + pd.Timedelta(455, "D")]
    assert (dormant["frozen"] == 1).all() and (dormant["joined"] == 0).all() and dormant["daily.m1"].notna().all()

    # Twenty days without data from day 400, then a burn-in of 56 valid days without a score; the first after it reads
    # the days before the silence.
    silent = valid.copy()
    silent[400:420] = False
    quiet = _score(values, silent, config)
    assert (quiet.loc[START + pd.Timedelta(420, "D"):START + pd.Timedelta(475, "D"), "burn_in"] == 1).all()
    assert quiet.loc[START + pd.Timedelta(420, "D"):START + pd.Timedelta(475, "D"), "daily.m1"].isna().all()
    assert quiet.loc[START + pd.Timedelta(476, "D"), "daily.m1"] == pytest.approx(_by_hand(values, silent, 476, config))


def test_a_round_holds_the_score_the_change_and_the_flags_and_no_rank():
    values, valid = _person(5)
    for compare, direction in (("places", "low"), ("averages", "low"), ("averages", "high")):
        got = _score(values, valid, _config(compare=compare, direction=direction))
        assert sorted(got.columns) == ["burn_in", "daily.m1", "domain.activity", "feature.steps_total", "frozen", "joined"]
        assert list(got.index) == list(pd.date_range(START, periods=len(valid), freq="D")[valid])
        assert got[["burn_in", "frozen", "joined"]].notna().all().all()
        held = got.dropna()
        assert len(held) and held["daily.m1"].equals(held["domain.activity"].rename("daily.m1"))
        back = 1 - held["feature.steps_total"] if compare == "places" else held["feature.steps_total"]
        back = -back if (compare, direction) == ("averages", "low") else back
        np.testing.assert_allclose(held["daily.m1"], back, atol=1e-12)


def test_a_day_whose_feature_is_missing_is_read_by_no_stretch():
    values, valid = _person(6)
    holes = values.copy()
    holes[600:610] = np.nan
    config = _config(FAST, "averages", "high")
    got = _score(holes, valid, config)["daily.m1"]
    without = valid.copy()
    without[600:610] = False
    for day in np.flatnonzero(valid[:640]):
        if day < 600:
            continue
        expected = _by_hand(values, without, day, config)
        found = got.get(START + pd.Timedelta(int(day), "D"), np.nan)
        assert np.isnan(found) if expected is None else found == pytest.approx(expected, abs=1e-6)


def test_a_person_without_a_window_and_one_without_a_score_have_no_score_row():
    empty = rc.score_person(_days([]), pd.DataFrame({"steps_total": []}), NONE, _config())
    assert [len(t) for t in empty] == [0, 0]
    scores, features = rc.score_person(_days(np.ones(100)), pd.DataFrame({"steps_total": np.ones(100)}), NONE, _config())
    assert set(scores["output"]) == {"joined", "frozen", "burn_in"} and not len(features)


def test_windows_with_a_date_missing_are_refused():
    days = _days(np.ones(10))
    days = dataclasses.replace(days, dates=days.dates.delete(4), scored=days.scored[1:])
    with pytest.raises(ValueError, match="not consecutive"):
        rc.score_person(days, pd.DataFrame({"steps_total": np.ones(9)}), NONE, _config())


# --- the registry's model, and what is refused ----------------------------------------------------------------------

PARAMS = dict(recent_days=28, usual_ends=90, usual_days=365, min_recent=14, min_usual=56, compare="places")


def test_the_model_carries_its_parameters_into_the_configuration():
    model = registry.MODELS.build("recent_change", **PARAMS, direction={"steps_total": "low"})
    config = model.config(domains={"activity": ["steps_total"]}, features=("steps_total",), min_history_days=56,
                          reset_after_days=15)
    assert config == _config()
    assert registry.MODELS.build("recent_change", **{**PARAMS, "usual_days": None},
                                 direction={"steps_total": "low"}).usual_days is None


@pytest.mark.parametrize("missing", sorted(PARAMS))
def test_every_parameter_is_said(missing):
    with pytest.raises((TypeError, ValueError), match=missing):
        registry.MODELS.build("recent_change", **{k: v for k, v in PARAMS.items() if k != missing},
                              direction={"steps_total": "low"})


@pytest.mark.parametrize("changes, message", [
    ({"compare": "medians"}, "compare"),
    ({"usual_ends": 20}, "usual"),          # the usual would share days with the recent
    ({"min_recent": 40}, "cannot be found among 28"),
    ({"recent_days": 0}, "recent"),
])
def test_a_setting_off_its_form_is_refused(changes, message):
    with pytest.raises(ValueError, match=message):
        registry.MODELS.build("recent_change", **{**PARAMS, **changes}, direction={"steps_total": "low"})


@pytest.mark.parametrize("domains, direction, message", [
    ([("activity", ("steps_total", "worn_hours"))], {"steps_total": "low"}, "one feature"),
    ([("activity", ("steps_total",)), ("sleep", ("TST",))], {"steps_total": "low"}, "one feature"),
    ([("activity", ("peak_activity_hour",))], {}, "time of day"),
    ([("activity", ("steps_total",))], {}, "names none for it"),
])
def test_a_rung_off_its_form_is_refused(domains, direction, message):
    with pytest.raises(ValueError, match=message):
        rc.check_rung("mine", domains, direction)
