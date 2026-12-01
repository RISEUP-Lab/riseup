"""``models.novelty.common_mode``: the population's same-day change, fitted on pretrain_fit people and subtracted.

Invented people: every day worn and valid, a night each night, steps and heart rate drawn from a seeded
generator; a shock planted on every one of them on one date. The term is built from the pure steps
(:func:`common_mode.deviations`, :func:`common_mode.term`) and read by the scorer through
``rounds.score_people``, as a round reads it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from riseup.models.novelty import common_mode, rounds, scorer
from riseup.preprocessing.windowing import stream
from riseup.preprocessing.windowing.features import day

START = pd.Timestamp("2022-01-01")
DOMAINS = (("activity", ("steps_total", "worn_hours")), ("heart_rate", ("hr_waking_mean", "hr_sleep_min")),
           ("timing", ("peak_activity_hour",)))
SHOCK = pd.Timestamp("2022-04-20")          # the window dated 20 April: noon 19 April to noon 20 April
SETTINGS = {"people": "pretrain_fit", "sample_shards": 2, "seed": 0, "trailing_windows": 90, "min_people": 50}


def _person(pid: str, n_days: int = 150, *, seed: int, shock: float = 1.0):
    """Epochs from midnight of START, every night's sleep, every day valid; steps × ``shock`` in the window dated
    :data:`SHOCK`."""
    rng = np.random.default_rng(seed)
    hours = n_days * 24
    stamps = pd.date_range(START, periods=hours, freq="h")
    steps = rng.poisson(300, hours).astype(float)
    steps[stamps.hour < 7] = 0.0
    inside = (stamps >= SHOCK - pd.Timedelta(12, "h")) & (stamps < SHOCK + pd.Timedelta(12, "h"))
    steps[inside] *= shock
    hr = rng.normal(75, 5, hours)
    hr[stamps.hour < 7] = rng.normal(58, 3, int((stamps.hour < 7).sum()))
    epochs = pd.DataFrame({"participant_id": pd.array([pid] * hours, dtype="string"), "timestamp": stamps,
                           "steps": steps, "hr_avg": hr, "wear_flag": pd.array([True] * hours, dtype="boolean")})
    dates = pd.date_range(START, periods=n_days, freq="D")
    nights = pd.DataFrame({"participant_id": pd.array([pid] * n_days, dtype="string"),
                           "night_date": dates - pd.Timedelta(1, "D"),
                           "sleep_onset": dates - pd.Timedelta(1, "D") + pd.to_timedelta(
                               23 * 60 + rng.integers(-40, 40, n_days), "min"),
                           "wake_time": dates + pd.to_timedelta(7 * 60 + rng.integers(-40, 40, n_days), "min"),
                           "TST": rng.normal(420, 30, n_days), "WASO": rng.normal(40, 10, n_days),
                           "night_qc_pass": True})
    daily = pd.DataFrame({"participant_id": pid, "date": dates, "is_valid_day": True})
    return epochs, nights, daily


def _days(person):
    epochs, nights, _ = person
    return stream.stream_windows(epochs, nights, day_start_hour=12, min_worn_hours=16, epoch_length_s=3600)


def _deviations(person):
    days = _days(person)
    frame = day.day_features(days, max_signal_value=15000, hourly_wear_rule="flag_or_signal",
                             features=day.ALL_FEATURES)
    return common_mode.deviations(days, frame, trailing_windows=90)


def _term(people, *, min_people=50):
    return common_mode.term([_deviations(p) for p in people], min_people=min_people)


def _task(people_tables, *, term=None, features=day.FEATURES):
    return rounds.StreamTask(people=tuple(people_tables), known=pd.DataFrame(columns=["participant_id", "label_start"]),
                             over=pd.DataFrame(columns=["participant_id", "label_start"]), epoch_length_s=3600,
                             day_start_hour=12, min_worn_hours=16, reset_after_days=14, min_history_days=30,
                             max_signal_value=15000, hourly_wear_rule="flag_or_signal",
                             domains={d: list(fs) for d, fs in DOMAINS}, features=tuple(features),
                             common_mode=None if term is None else common_mode.adjustment(term, features))


def _config(features=day.FEATURES):
    return scorer.ScorerConfig(forecasters=(("median_forecaster", "median"),), window="expanding", window_days=60,
                               lag_days=None, gate="vote", q_update=0.8, domains=DOMAINS,
                               direction=(("steps_total", "low"),), min_history_days=30, reset_after_days=14,
                               features=tuple(features))


def _score(person, *, term=None):
    epochs, nights, daily = person
    pid = str(epochs["participant_id"].iloc[0])
    tables = {"epochs": epochs, "intervals": nights, "daily": daily}
    return rounds.score_people(tables, [pid], _task([pid], term=term), _config())


@pytest.fixture(scope="module")
def train():
    """Sixty pretrain_fit people, the shock (steps × 0.3) on all of them."""
    return [_person(f"t{k:02d}", seed=k, shock=0.3) for k in range(60)]


# --- the field and the identity --------------------------------------------------------------------------------


@pytest.mark.parametrize("change, message", [
    ({"people": "pretrain_held_out"}, "people is one of"),
    ({"sample_shards": 0}, "sample_shards is a positive"),
    ({"trailing_windows": 1}, "at least 2"),
    ({"min_people": True}, "min_people is a positive"),
    ({"seed": "0"}, "seed is a whole number"),
])
def test_the_field_is_checked_for_its_form(change, message):
    with pytest.raises(ValueError, match=message):
        common_mode.check_field({**SETTINGS, **change})
    with pytest.raises(ValueError, match="every key required"):
        common_mode.check_field({k: v for k, v in SETTINGS.items() if k != "seed"})
    assert common_mode.check_field(dict(SETTINGS)) == SETTINGS


def test_the_id_hashes_what_decides_the_table():
    unit = {"epoch_length_s": 3600, "day_start_hour": 12, "min_worn_hours": 16}
    dayblock = {"max_signal_value": 15000, "hourly_wear_rule": "flag_or_signal"}
    base = common_mode.identity(SETTINGS, split_id="s", canonical_build_id="b", unit=unit, day=dayblock)
    assert base["id"].startswith("cm-") and {k: base[k] for k in common_mode.FIELDS} == SETTINGS
    moved = [common_mode.identity({**SETTINGS, "seed": 1}, split_id="s", canonical_build_id="b", unit=unit,
                                  day=dayblock),
             common_mode.identity(SETTINGS, split_id="t", canonical_build_id="b", unit=unit, day=dayblock),
             common_mode.identity(SETTINGS, split_id="s", canonical_build_id="c", unit=unit, day=dayblock),
             common_mode.identity(SETTINGS, split_id="s", canonical_build_id="b",
                                  unit={**unit, "day_start_hour": 0}, day=dayblock),
             common_mode.identity(SETTINGS, split_id="s", canonical_build_id="b", unit=unit,
                                  day={**dayblock, "max_signal_value": None})]
    assert len({base["id"], *(m["id"] for m in moved)}) == 6


def test_the_shards_are_evenly_spaced_from_a_seeded_phase_and_hold_a_train_person():
    index = pd.DataFrame({"participant_id": [f"p{k}" for k in range(100)], "shard_idx": [k // 5 for k in range(100)]})
    train = [f"p{k}" for k in range(100) if k // 5 != 3]              # shard 3 holds no pretrain_fit person
    picks = {seed: common_mode.sample_shards(index, train, n=4, seed=seed) for seed in range(6)}
    for chosen in picks.values():
        assert len(chosen) == 4 and 3 not in chosen
        holding = [s for s in range(20) if s != 3]
        positions = [holding.index(s) for s in chosen]
        assert all(4 <= b - a <= 5 for a, b in zip(positions, positions[1:]))   # one in every 19/4 shards
    assert len({tuple(v) for v in picks.values()}) > 1                       # the seed moves the phase
    assert picks[0] == common_mode.sample_shards(index, train, n=4, seed=0)  # and fixes it
    assert common_mode.sample_shards(index, train, n=40, seed=0) == [s for s in range(20) if s != 3]
    assert common_mode.sample_shards(None, train, n=4, seed=0) is None


# --- the deviations, the term and the subtraction ---------------------------------------------------------------


def test_a_deviation_is_the_value_less_the_median_of_the_previous_eligible_windows_half_present():
    person = _person("p1", 120, seed=1)
    days = _days(person)
    frame = day.day_features(days, max_signal_value=15000, hourly_wear_rule="flag_or_signal")
    frame.loc[10:30, "TST"] = np.nan                       # a stretch without the feature
    got = common_mode.deviations(days, frame, trailing_windows=20)
    eligible = np.flatnonzero(days.scored)
    for name in ("steps_total", "TST"):
        numbers, gaps = got[name]
        by_day = dict(zip(numbers.tolist(), gaps.tolist()))
        values = frame[name].to_numpy()[eligible]
        for i in range(len(eligible)):
            previous = values[max(0, i - 20):i]
            number = int(days.dates[eligible[i]].value // 86_400_000_000_000)
            if np.isnan(values[i]) or (~np.isnan(previous)).sum() < 10:
                assert number not in by_day
            else:
                assert by_day[number] == pytest.approx(values[i] - np.nanmedian(previous))
    numbers, gaps = got["peak_activity_hour"]
    assert np.all(np.abs(gaps) <= 12)                       # wrapped to ± half a period


def test_the_term_is_the_median_over_people_and_none_below_min_people():
    parts = [{"steps_total": (np.array([0, 1], dtype="int32"), np.array([float(k), -float(k)]))} for k in range(5)]
    parts.append({"steps_total": (np.array([0], dtype="int32"), np.array([100.0]))})
    table = common_mode.term(parts, min_people=6)
    assert list(table.columns) == list(common_mode.TERM_COLUMNS)
    first, second = table.iloc[0], table.iloc[1]
    assert (first["date"], first["n_people"], first["value"]) == (pd.Timestamp("1970-01-01"), 6, 2.5)
    assert second["n_people"] == 5 and np.isnan(second["value"])       # below min_people: counted, no term


def test_the_subtraction_wraps_a_circular_feature_and_skips_a_date_without_a_term():
    dates = pd.date_range("2022-01-01", periods=3, freq="D")
    frame = pd.DataFrame({"steps_total": [100.0, 200.0, 300.0], "peak_activity_hour": [1.0, 23.0, 5.0]})
    term_wide = pd.DataFrame({"steps_total": [10.0, np.nan], "peak_activity_hour": [3.0, -2.0]}, index=dates[:2])
    got = common_mode.adjust(frame, dates, term_wide)
    assert got["steps_total"].tolist() == [90.0, 200.0, 300.0]
    assert got["peak_activity_hour"].tolist() == [22.0, 1.0, 5.0]
    with pytest.raises(ValueError, match="no column"):
        common_mode.adjust(frame.assign(TST=1.0), dates, term_wide)


def test_the_scorer_with_an_all_zero_term_scores_exactly_as_without_one():
    person = _person("p1", 150, seed=7)
    zero = _term([person], min_people=1).assign(value=0.0)
    for a, b in zip(_score(person), _score(person, term=zero)):
        pd.testing.assert_frame_equal(a, b)


def test_a_shock_shared_by_every_person_on_one_date_is_removed(train):
    """Steps × 0.3 in everyone's window dated 20 April: the term holds the drop, and the scored person's step score
    that day, extreme without it, is ordinary with it."""
    table = _term(train)
    steps = table.loc[table["feature"] == "steps_total"].set_index("date")
    assert steps.loc[SHOCK, "n_people"] == 60
    assert steps.loc[SHOCK, "value"] < -0.5 * 300 * 17          # most of the day's ~5,000 steps gone
    ordinary = steps["value"].drop(SHOCK).dropna()
    assert ordinary.abs().median() < 0.1 * abs(steps.loc[SHOCK, "value"])
    scored = _person("s1", seed=99, shock=0.3)
    q = {}
    for name, term in (("without", None), ("with", table)):
        features = _score(scored, term=term)[1]
        q[name] = float(features.loc[(features["date"] == SHOCK) & (features["output"] == "feature.steps_total"),
                                     "value"].iloc[0])
    assert q["without"] < 0.05 and q["with"] > 0.1


def test_changing_a_pretrain_fit_persons_data_after_a_date_moves_no_term_and_no_score_on_or_before_it(train):
    """Online: a deviation on D reads the person's windows up to D, the median on D only those."""
    cut = pd.Timestamp("2022-04-10 12:00")                     # the end of the window dated 10 April
    epochs, nights, daily = train[0]
    other_e, other_n, _ = _person("t00", seed=12345)
    changed = (pd.concat([epochs.loc[epochs["timestamp"] < cut], other_e.loc[other_e["timestamp"] >= cut]],
                         ignore_index=True),
               pd.concat([nights.loc[nights["wake_time"] < cut], other_n.loc[other_n["wake_time"] >= cut]],
                         ignore_index=True), daily)
    a, b = _term(train), _term([changed, *train[1:]])
    upto = lambda t: t.loc[t["date"] <= pd.Timestamp("2022-04-10")].reset_index(drop=True)  # noqa: E731
    pd.testing.assert_frame_equal(upto(a), upto(b))
    assert not a.equals(b)
    scored = _person("s1", seed=99)
    for x, y in zip(_score(scored, term=a), _score(scored, term=b)):
        pd.testing.assert_frame_equal(upto(x), upto(y))


# --- the spec field and the wide term ---------------------------------------------------------------------------


def test_the_spec_field_is_optional_checked_and_recorded_only_when_given():
    import copy

    from riseup.models import experiment as ex
    from riseup.models.novelty import experiment as novelty_experiment
    from tests.models.novelty.test_experiment_spec import SPEC

    plain = ex.load_experiment(copy.deepcopy(SPEC))
    assert "common_mode" not in plain.novelty and "common_mode" not in plain.raw
    reading = copy.deepcopy(SPEC)
    reading["rungs"]["median"]["common_mode"] = True
    with_term = ex.load_experiment({**reading, "common_mode": dict(SETTINGS)})
    assert with_term.novelty["common_mode"] == SETTINGS and with_term.raw["common_mode"] == SETTINGS
    with pytest.raises(ex.ExperimentError, match="every key required"):
        ex.load_experiment({**copy.deepcopy(reading), "common_mode": {"people": "pretrain_fit"}})
    # The term's identity enters the learner's inputs of a rung that reads it, and nothing when not.
    rung = with_term.rungs[0]
    term_identity = novelty_experiment.common_mode_identity(with_term, split_id="s", canonical_build_id="b")
    assert novelty_experiment.common_mode_identity(plain, split_id="s", canonical_build_id="b") is None
    inputs = novelty_experiment.stream_inputs(rung, with_term, common_mode=term_identity)[0]
    assert inputs.pop("common_mode") == term_identity
    assert inputs == novelty_experiment.stream_inputs(plain.rungs[0], plain)[0]


def test_the_wide_term_holds_every_feature_asked_and_refuses_one_never_fitted():
    table = common_mode.term([{"steps_total": (np.array([0], dtype="int32"), np.array([5.0]))}], min_people=1)
    got = common_mode.wide(table, ["steps_total", "TST"])
    assert got["steps_total"].tolist() == [5.0] and got["TST"].isna().all()   # no deviation: nothing to subtract
    with pytest.raises(ValueError, match="fitted for"):
        common_mode.wide(table, ["cadence"])
