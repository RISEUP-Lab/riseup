"""``models.novelty.scorer``: the per-person online scorer.

A fixture person: every hour worn, so every noon-to-noon window but the first (12 hours) is a noon valid day, a
night each night, steps and heart rate drawn from a seeded generator, so the burn-in, the online property, the
dormancy after a record and the restarts can be read off the scores exactly. The states against the labels', and
what a detector keeps at a restart, are in ``test_detector_states.py``.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from riseup.models.novelty import scorer
from riseup.preprocessing.windowing import stream
from riseup.preprocessing.windowing.features import day

PID = "p1"
DOMAINS = (("activity", ("steps_total", "worn_hours")), ("heart_rate", ("hr_waking_mean", "hr_sleep_min")),
           ("sleep", ("TST", "WASO")), ("timing", ("sleep_onset", "wake_time", "l5_start", "peak_activity_hour")))
START = pd.Timestamp("2022-01-01")


def _person(n_days: int = 200, *, seed: int = 0, skip: tuple[int, int] | None = None):
    """Epochs from midnight of START for n_days days, every hour worn, and intervals for every night; ``skip``
    removes the epochs of days [a, b)."""
    rng = np.random.default_rng(seed)
    hours = n_days * 24
    stamps = pd.date_range(START, periods=hours, freq="h")
    steps = rng.poisson(300, hours).astype(float)
    steps[(stamps.hour < 7)] = 0.0
    hr = rng.normal(75, 5, hours)
    hr[(stamps.hour < 7)] = rng.normal(58, 3, int((stamps.hour < 7).sum()))
    epochs = pd.DataFrame({"participant_id": pd.array([PID] * hours, dtype="string"), "timestamp": stamps,
                           "steps": steps, "hr_avg": hr, "wear_flag": pd.array([True] * hours, dtype="boolean")})
    dates = pd.date_range(START, periods=n_days, freq="D")
    onset = dates - pd.Timedelta(1, "D") + pd.to_timedelta(23 * 60 + rng.integers(-40, 40, n_days), "min")
    wake = dates + pd.to_timedelta(7 * 60 + rng.integers(-40, 40, n_days), "min")
    nights = pd.DataFrame({"participant_id": pd.array([PID] * n_days, dtype="string"),
                           "night_date": dates - pd.Timedelta(1, "D"), "sleep_onset": onset, "wake_time": wake,
                           "TST": rng.normal(420, 30, n_days), "WASO": rng.normal(40, 10, n_days),
                           "night_qc_pass": True})
    if skip is not None:
        a, b = START + pd.Timedelta(skip[0], "D"), START + pd.Timedelta(skip[1], "D")
        epochs = epochs.loc[(epochs["timestamp"] < a) | (epochs["timestamp"] >= b)]
        nights = nights.loc[(nights["wake_time"] < a) | (nights["wake_time"] >= b)]
    return epochs.reset_index(drop=True), nights.reset_index(drop=True)


def _config(window="expanding", gate="vote", members=(("median_forecaster", "median"),), **kw):
    return scorer.ScorerConfig(forecasters=tuple(members), window=window, window_days=kw.pop("window_days", 90),
                               lag_days=kw.pop("lag_days", 56 if window == "lagged" else None), gate=gate,
                               q_update=0.9 if gate == "vote" else None, domains=DOMAINS,
                               direction=(("steps_total", "low"),), min_history_days=kw.pop("min_history_days", 56),
                               reset_after_days=kw.pop("reset_after_days", 15))


def _score(person, config, known=(), over=()):
    epochs, nights = person
    days = stream.stream_windows(epochs, nights, day_start_hour=12, min_worn_hours=16, epoch_length_s=3600)
    feats = day.day_features(days, max_signal_value=15000, hourly_wear_rule="flag_or_signal",
                             features=config.features)
    events = scorer.PersonEvents(pd.DatetimeIndex(pd.to_datetime(list(known))),
                                 pd.DatetimeIndex(pd.to_datetime(list(over))))
    return scorer.score_person(days, feats, events, config)


def _wide(table: pd.DataFrame) -> pd.DataFrame:
    return table.pivot(index="date", columns="output", values="value").sort_index()


SETTINGS = [dict(window=w, gate=g) for w, g in itertools.product(scorer.WINDOWS, scorer.GATES)]


def test_the_first_scored_window_follows_exactly_the_burn_in_and_the_histories_lack_the_fit_days():
    """The burn-in counts noon valid days. Every hour worn from midnight on 1 January: the window dated 1 January
    holds 12 hours and is not valid, every later one is, so the noon valid days are 2 January on. The window dated
    D counts those dated up to D - 1: the windows dated 2-29 January fit (28), 30 January to 26 February seed (28),
    and the window dated 27 February, after the 56 noon valid days 2 January-26 February, is the first scored, the
    day after the 56th valid day. Its residual history holds the 28 seed days, not the 56 of the reference: every
    feature score is (k + 1/2) / 29 for whole or half-whole k."""
    scores, features = _score(_person(), _config())
    wide = _wide(scores)
    burn = wide.index[wide["burn_in"] == 1]
    assert burn.min() == pd.Timestamp("2022-01-02") and burn.max() == pd.Timestamp("2022-02-26") and len(burn) == 56
    first = wide.index[wide["daily.m1"].notna()].min()
    assert first == pd.Timestamp("2022-02-27")
    assert (wide.loc[burn, ["joined"]] == 1).all().all()     # burn-in days always join
    q = features.loc[(features["date"] == first) & features["output"].str.startswith(scorer.FEATURE_PREFIX), "value"]
    assert len(q) and np.allclose((q * 58) % 1, 0)            # denominators of 29 = 28 history residuals + 1


@pytest.mark.parametrize("setting", SETTINGS, ids=lambda s: f"{s['window']}-{s['gate']}")
def test_online_no_score_reads_a_later_day(setting):
    """Changing everything after a window's date changes no score dated on or before it."""
    config = _config(**setting)
    base = _score(_person(seed=0), config)
    epochs, nights = _person(seed=0)
    cut = pd.Timestamp("2022-04-10 12:00")                   # the end of the window dated 10 April
    other_e, other_n = _person(seed=99)
    epochs = pd.concat([epochs.loc[epochs["timestamp"] < cut], other_e.loc[other_e["timestamp"] >= cut]])
    nights = pd.concat([nights.loc[nights["wake_time"] < cut], other_n.loc[other_n["wake_time"] >= cut]])
    changed = _score((epochs.reset_index(drop=True), nights.reset_index(drop=True)), config)
    for a, b in zip(base, changed):
        upto = lambda t: t.loc[t["date"] <= pd.Timestamp("2022-04-10")].reset_index(drop=True)  # noqa: E731
        pd.testing.assert_frame_equal(upto(a), upto(b))
        assert not a.equals(b)                               # and the later days did move


#: A detector on the extra features, nightly heart rate beside the steps.
NIGHTLY = (("heart_rate", ("hr_sleep_rest", "hr_activity_adj")), ("activity", ("steps_total",)))


@pytest.mark.parametrize("setting", SETTINGS, ids=lambda s: f"{s['window']}-{s['gate']}")
def test_online_on_the_extra_features_no_score_reads_a_later_day(setting):
    """On a detector scoring the extra features: the activity slope of ``hr_activity_adj`` is the one
    rule fitted across windows, and it reads none later than the first it applies to."""
    import dataclasses

    config = dataclasses.replace(_config(**setting), domains=NIGHTLY, features=day.ALL_FEATURES,
                                 direction=(("hr_activity_adj", "high"), ("hr_sleep_rest", "high"),
                                            ("steps_total", "low")))
    base = _score(_person(seed=0), config)
    epochs, nights = _person(seed=0)
    cut = pd.Timestamp("2022-04-10 12:00")
    other_e, other_n = _person(seed=99)
    epochs = pd.concat([epochs.loc[epochs["timestamp"] < cut], other_e.loc[other_e["timestamp"] >= cut]])
    nights = pd.concat([nights.loc[nights["wake_time"] < cut], other_n.loc[other_n["wake_time"] >= cut]])
    changed = _score((epochs.reset_index(drop=True), nights.reset_index(drop=True)), config)
    for a, b in zip(base, changed):
        upto = lambda t: t.loc[t["date"] <= pd.Timestamp("2022-04-10")].reset_index(drop=True)  # noqa: E731
        pd.testing.assert_frame_equal(upto(a), upto(b))
        assert not a.equals(b)
    outputs = set(base[1]["output"].astype(str))
    assert {"feature.hr_sleep_rest", "feature.hr_activity_adj", "domain.heart_rate"} <= outputs
    assert base[1].loc[base[1]["output"] == "feature.hr_activity_adj", "value"].notna().any()


def test_a_scorer_reads_only_the_features_named_and_refuses_one_it_does_not_hold():
    import dataclasses

    with pytest.raises(ValueError, match="features are distinct names"):
        dataclasses.replace(_config(), features=("steps_total", "not_a_feature"))
    with pytest.raises(ValueError, match="not in the detector.s feature list"):
        dataclasses.replace(_config(), domains=NIGHTLY)          # the first list holds neither extra feature


def test_from_a_known_event_nothing_joins_until_the_resume_then_a_fresh_burn_in():
    """Dormant from the known to the day before the over (joined 0; the detector was ready, so each window still holds
    a score, stored for diagnostics and read by no alarm policy); the window dated with the over restarts the
    detector afresh, and no score comes until a new burn-in of 56 valid days ends."""
    scores, _ = _score(_person(260), _config(), known=["2022-04-01"], over=["2022-05-01"])
    wide = _wide(scores)
    frozen = wide.loc["2022-04-01":"2022-04-30"]
    assert (frozen["frozen"] == 1).all() and (frozen["joined"] == 0).all() and frozen["daily.m1"].notna().all()
    assert (wide.loc[:"2022-03-31", "frozen"] == 0).all() and (wide.loc["2022-05-01":, "frozen"] == 0).all()
    after = wide.loc["2022-05-01":]
    # The over day, 1 May, is the first day after the dormancy: its window is not frozen and starts the new burn-in.
    # Valid days counted from 1 May: the 56th is 25 June, so the windows dated 1 May to 25 June burn in, all 56 of them
    # joining (28 fit and 28 seed, as in the first burn-in), and the one dated 26 June, the day after the 56th, is the
    # first scored.
    assert after.index[0] == pd.Timestamp("2022-05-01")
    assert (after["burn_in"].iloc[:56] == 1).all() and after["burn_in"].iloc[56] == 0
    assert (after["joined"].iloc[:56] == 1).all()
    assert after["daily.m1"].iloc[:56].isna().all()
    assert after.index[after["daily.m1"].notna()].min() == pd.Timestamp("2022-06-26")


def test_a_known_inside_a_burn_in_freezes_it_and_scores_nothing():
    scores, _ = _score(_person(200), _config(), known=["2022-01-20"], over=["2022-02-10"])
    wide = _wide(scores)
    assert (wide.loc["2022-01-20":"2022-02-09", "joined"] == 0).all() and wide.loc["2022-02-10", "joined"] == 1
    # The burn-in restarts from 10 February: its 56th valid day is 6 April, so 7 April is the first scored window.
    assert wide.index[wide["daily.m1"].notna()].min() == pd.Timestamp("2022-04-07")


def test_fifteen_days_without_a_valid_window_start_a_new_burn_in_and_fourteen_do_not():
    """A silence: 15 calendar days in a row with no eligible window (``reset_after_days`` 15) start a new burn-in of
    56 valid days, none of them scored; 14 are bridged, the detector ready on the next window."""
    # No data on days 120-133: the windows dated 120 to 134 hold at most 12 hours each, so 15 days with no valid
    # window between the one dated 119 and the one dated 135. One day fewer of no data: 14.
    silent = _wide(_score(_person(260, skip=(120, 134)), _config())[0])
    bridged = _wide(_score(_person(260, skip=(120, 133)), _config())[0])
    after_silence = silent.loc[START + pd.Timedelta(135, "D"):]
    assert after_silence.index[0] == START + pd.Timedelta(135, "D")
    assert (after_silence["burn_in"].iloc[:56] == 1).all() and after_silence["burn_in"].iloc[56] == 0
    assert after_silence["daily.m1"].iloc[:56].isna().all() and (after_silence["joined"].iloc[:56] == 1).all()
    after_bridge = bridged.loc[START + pd.Timedelta(134, "D"):]
    assert after_bridge.index[0] == START + pd.Timedelta(134, "D")
    assert (after_bridge["burn_in"] == 0).all() and after_bridge["daily.m1"].iloc[:5].notna().all()


def test_moving_an_event_moves_scores_only_from_the_earlier_of_its_dates_on():
    """An anchors event moved from 1 April to 15 April leaves every score before 1 April as it was."""
    config = _config(window="sliding")
    a = _score(_person(260), config, known=["2022-04-01"], over=["2022-05-01"])
    b = _score(_person(260), config, known=["2022-04-15"], over=["2022-05-01"])
    for x, y in zip(a, b):
        before = lambda t: t.loc[t["date"] < pd.Timestamp("2022-04-01")].reset_index(drop=True)  # noqa: E731
        pd.testing.assert_frame_equal(before(x), before(y))


def test_the_gate_withholds_a_broadly_unusual_day():
    """A day unusual in every domain at once is withheld under the vote gate and joins with no gate."""
    epochs, nights = _person(200)
    odd = (epochs["timestamp"] >= "2022-04-09 12:00") & (epochs["timestamp"] < "2022-04-10 12:00")
    epochs.loc[odd, "steps"] = 5000.0
    epochs.loc[odd, "hr_avg"] = 140.0
    shift = (nights["wake_time"] >= "2022-04-09 12:00") & (nights["wake_time"] < "2022-04-10 12:00")
    nights.loc[shift, ["TST", "WASO"]] = [60.0, 300.0]
    nights.loc[shift, "sleep_onset"] = nights.loc[shift, "sleep_onset"] + pd.Timedelta(5, "h")
    voted = _wide(_score((epochs, nights), _config(gate="vote"))[0])
    none = _wide(_score((epochs, nights), _config(gate="none"))[0])
    assert voted.loc["2022-04-10", "joined"] == 0 and none.loc["2022-04-10", "joined"] == 1
    assert voted.loc["2022-04-10", "daily.m2"] > 0.95


def test_a_step_decline_reads_low_in_the_activity_domain_under_its_direction():
    epochs, nights = _person(200)
    late = epochs["timestamp"] >= "2022-05-01"
    epochs.loc[late, "steps"] = epochs.loc[late, "steps"] * 0.3
    _, features = _score((epochs, nights), _config())
    wide = _wide(features)
    assert wide.loc["2022-05-02":"2022-05-10", "feature.steps_total"].max() < 0.1
    # The first days of the decline top their domain's history; under the vote gate they join (one domain of four
    # is unusual), so the decline's later days are ranked against the earlier ones.
    assert wide.loc["2022-05-02":"2022-05-04", "domain.activity"].min() > 0.9


def test_the_ensemble_scores_its_members_under_one_gate_and_stores_them():
    members = (("median_forecaster", "median"), ("median_weekend_forecaster", "median_weekend"))
    _, features = _score(_person(), _config(members=members))
    wide = _wide(features)
    one = wide["member.median_forecaster.feature.steps_total"]
    two = wide["member.median_weekend_forecaster.feature.steps_total"]
    both = one.notna() & two.notna()
    assert np.allclose(wide.loc[both, "feature.steps_total"], (one[both] + two[both]) / 2)


def test_midrank_and_frozen_intervals():
    assert scorer.midrank(5.0, np.array([1.0, 5.0, 9.0])) == pytest.approx((1 + 0.5 + 0.5) / 4)
    assert np.isnan(scorer.midrank(5.0, np.array([np.nan])))
    day0 = pd.Timestamp("1970-01-01")

    def as_dates(known, over):
        events = scorer.PersonEvents(pd.DatetimeIndex(pd.to_datetime(known)), pd.DatetimeIndex(pd.to_datetime(over)))
        date = lambda d: None if d is None else str((day0 + pd.Timedelta(d, "D")).date())  # noqa: E731
        return [(date(a), date(b)) for a, b in scorer.frozen_intervals(events)]

    # A stretch ends on the day before its over, the last dormant day: the over's own window is not frozen.
    assert as_dates(["2022-01-10", "2022-03-01", "2022-03-20"], ["2022-02-01", "2022-03-21", "2022-04-30"]) == \
        [("2022-01-10", "2022-01-31"), ("2022-03-01", "2022-04-29")]           # the second pair, nested, is one
    # A known on the over day (the over read first) abuts the stretch it closed and is merged; a known the day after
    # is not, and the over day between them is not frozen.
    assert as_dates(["2022-01-10", "2022-02-01"], ["2022-02-01", "2022-02-20"]) == [("2022-01-10", "2022-02-19")]
    assert as_dates(["2022-01-10", "2022-02-02"], ["2022-02-01", "2022-02-20"]) == \
        [("2022-01-10", "2022-01-31"), ("2022-02-02", "2022-02-19")]
    assert as_dates(["2022-01-10"], []) == [("2022-01-10", None)]                 # no over: frozen to the end


def test_the_config_refuses_what_it_cannot_run():
    with pytest.raises(ValueError, match="lag_days"):
        _config(window="lagged", lag_days=0)
    with pytest.raises(ValueError, match="not in the detector.s feature list"):
        scorer.ScorerConfig(forecasters=(("m", "median"),), window="expanding", window_days=90, lag_days=None,
                            gate="none", q_update=None, domains=(("x", ("not_a_feature",)),), direction=(),
                            min_history_days=56, reset_after_days=28)
    with pytest.raises(ValueError, match="even"):
        _config(min_history_days=55)


# --- the burn-in counts noon valid days, as the labels' states do --------------------------------------------------


def _patchy(n_days: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A person whose noon windows are each fully worn or worn 8 hours (not valid), drawn at random, with no run of
    windows without a valid one long enough to be a silence (neither the labels nor the scorer restart: at most 13). The unworn
    hours straddle midnight, so a noon window and a calendar day disagree."""
    rng = np.random.default_rng(seed)
    epochs, nights = _person(n_days, seed=seed)
    days = pd.date_range(START, periods=n_days + 1, freq="D")
    while True:
        invalid = rng.random(len(days)) < 0.35
        runs = np.diff(np.flatnonzero(np.r_[True, ~invalid, True])) - 1
        if runs.max(initial=0) < 14:
            break
    window = stream.window_date(epochs["timestamp"], day_start_hour=12)
    hour = pd.DatetimeIndex(epochs["timestamp"]).hour
    off = pd.Index(days[invalid]).get_indexer(window) >= 0
    off &= ~((hour >= 20) | (hour < 4))                       # 8 worn hours, 20:00 to 04:00, in an invalid window
    epochs.loc[off, "wear_flag"] = False
    return epochs, nights


def test_the_round_marks_say_how_the_burn_in_was_counted_and_an_unmarked_round_is_refused():
    """A round records the scorer's burn-in count and restart rule; a round without them, or under another, is refused
    on reuse."""
    from riseup.models.novelty import rounds

    assert rounds.ROUND_MARKS == {"burn_in_days": "noon_valid", "burn_in_lag_days": scorer.BURN_IN_LAG_DAYS,
                                  "restart_rule": scorer.RESTART_RULE}
    rounds.check_reused({"state": "complete", **rounds.ROUND_MARKS}, "round-x")
    # A round scored under the count up to D - 2 is refused, as is one without marks or on calendar days.
    for manifest in ({"state": "complete"}, {**rounds.ROUND_MARKS, "burn_in_lag_days": 2},
                     {**rounds.ROUND_MARKS, "burn_in_days": "calendar"}):
        with pytest.raises(rounds.RoundOutOfDate, match="--overwrite"):
            rounds.check_reused(manifest, "round-x")
    # One definition of marks that differ, the contrast target's too (contrast.read).
    assert scorer.burn_in_marks_differ({"x": 1, **scorer.BURN_IN_MARKS}) is None
    assert "made before they were recorded" in scorer.burn_in_marks_differ({"state": "complete"})
    assert scorer.burn_in_marks_differ({**scorer.BURN_IN_MARKS, "burn_in_lag_days": 2}) == \
        "records {'burn_in_lag_days': 2}"
    assert scorer.burn_in_marks_differ({"burn_in_lag_days": 2}) == \
        "records {'burn_in_lag_days': 2} and none of ['burn_in_days', 'restart_rule']"
