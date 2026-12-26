"""The annual common-mode term.

Invented peers' days as ``peers.read`` gives them (:class:`peers.PeerDays`), fitted by the pure step
(:func:`common_mode.annual_term`), so each claim is checked on a planted change with nothing else in the way; the scored
side through ``common_mode.adjust`` and ``rounds.score_people``; the field and the identity. Each test's docstring says
why its claim is needed.
"""

from __future__ import annotations

import json
import pathlib
import types

import numpy as np
import pandas as pd
import pytest

from riseup.models.novelty import common_mode, forecasters, peers, rounds
from riseup.models.novelty import experiment as novelty_experiment
from riseup.preprocessing.outcomes import split_files
from riseup.preprocessing.windowing.features import day as day_features
from tests.models.novelty import test_common_mode as trailing_tests

START = 18262                                     # 2020-01-01 as days since 1970-01-01
YEAR = 365.25
ANNUAL ={"people": ["pretrain_fit", "pretrain_select"], "frame_days": 365, "strata": None, "log_features": ["steps_total"],
          "min_people": 20, "sample_shards": None, "seed": None}

#: The trailing term's table, stored, and how close today's must be
#: (:func:`test_trailing_term_keeps_its_id_and_its_values`).
TRAILING_TERM = pathlib.Path(__file__).with_name("trailing_term_fixture.json")
TRAILING_RTOL, TRAILING_ATOL = 1e-7, 1e-9


def _days(frame: pd.DataFrame, features) -> peers.PeerDays:
    """A long frame (``participant_id``, ``day``, the features) as ``peers.read`` returns it."""
    frame = frame.sort_values(["day", "participant_id"], kind="stable")
    people = tuple(sorted(frame["participant_id"].unique()))
    position = {p: i for i, p in enumerate(people)}
    return peers.PeerDays(people=people, person=frame["participant_id"].map(position).to_numpy("int32"),
                          day=frame["day"].to_numpy("int32"),
                          values=np.asfortranarray(frame[list(features)].to_numpy("float32")),
                          features=tuple(features))


def _fit(frame, features, *, log=(), bands=None, groups=0, min_people=20, frame_days=365):
    table, _ = common_mode.annual_term(_days(frame, features), bands=bands, groups=groups, frame_days=frame_days,
                                       min_people=min_people, log_features=log, workers=1, progress=False)
    return table


def _series(table, feature, stratum=common_mode.ALL) -> pd.Series:
    rows = table.loc[(table["feature"] == feature) & (table["stratum"] == stratum)]
    return rows.set_index("date")["value"]


def _dates(numbers) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(np.asarray(numbers).astype("datetime64[D]").astype("datetime64[ns]"))


def _adjusted(table, numbers, values, feature, *, log=(), stratum=common_mode.ALL) -> np.ndarray:
    frame = pd.DataFrame({feature: values})
    return common_mode.adjust(frame, _dates(numbers), common_mode.wide(table, [feature], stratum=stratum),
                              log_features=log)[feature].to_numpy()


def _harmonic(numbers, values, phase_day=START) -> tuple[float, float]:
    """The least-squares annual harmonic of ``values``: its amplitude and its lag, in days, behind a sine starting at
    ``phase_day``."""
    w = 2 * np.pi * (np.asarray(numbers) - phase_day) / YEAR
    design = np.column_stack([np.ones_like(w), np.sin(w), np.cos(w)])
    keep = ~np.isnan(values)
    (_, b_sin, b_cos), *_ = np.linalg.lstsq(design[keep], values[keep], rcond=None)
    return float(np.hypot(b_sin, b_cos)), float(-np.arctan2(b_cos, b_sin) / (2 * np.pi) * YEAR)


def _expanding_residual(values: np.ndarray) -> np.ndarray:
    """Each day less the median of every earlier day: what a detector with an expanding reference ranks."""
    reference = pd.Series(values).expanding(min_periods=56).median().shift(1).to_numpy()
    return values - reference


def _seasonal_people(n, n_days, *, amplitude, seed, level_sd=40.0, noise=20.0, feature="TST"):
    rng = np.random.default_rng(seed)
    numbers = START + np.arange(n_days)
    season = amplitude * np.sin(2 * np.pi * (numbers - START) / YEAR)
    rows = [pd.DataFrame({"participant_id": f"p{k:04d}", "day": numbers,
                          feature: 420 + rng.normal(0, level_sd) + season + rng.normal(0, noise, n_days)})
            for k in range(n)]
    return pd.concat(rows, ignore_index=True), numbers, season


# --- the frame -----------------------------------------------------------------------------------------------------


def test_the_annual_frame_leaves_no_season_where_the_trailing_frame_leaves_nine_tenths_six_weeks_late():
    """Why the frame changed. Every person carries the same annual cycle of amplitude *A*. The trailing term
    on D is the season less its average over the last 90 windows, so a scored person keeps that average: about 0.9 *A*
    (a 90-day boxcar passes sin(π·90/365)/(π·90/365) ≈ 0.90 of an annual sine), about 45 days late, which an expanding
    reference does not cancel. The annual frame's term is the season less its annual mean: nothing is left."""
    amplitude = 30.0
    frame, numbers, season = _seasonal_people(200, 4 * 365, amplitude=amplitude, seed=1)
    rng = np.random.default_rng(99)
    scored = 450 + season + rng.normal(0, 20, len(numbers))
    later = numbers >= START + 2 * 365                    # years three and four: both terms well formed

    annual = _fit(frame, ["TST"])
    residual = _expanding_residual(_adjusted(annual, numbers, scored, "TST"))
    left, _ = _harmonic(numbers[later], residual[later])
    assert left < 0.1 * amplitude

    eligible = types.SimpleNamespace(scored=np.ones(len(numbers), bool), dates=_dates(numbers))
    parts = [common_mode.deviations(eligible, rows[["TST"]].reset_index(drop=True), trailing_windows=90)
             for _, rows in frame.groupby("participant_id", sort=True)]
    trailing = common_mode.term(parts, min_people=20)
    residual = _expanding_residual(_adjusted(trailing, numbers, scored, "TST"))
    left, lag = _harmonic(numbers[later], residual[later])
    assert 0.8 * amplitude < left < 1.0 * amplitude
    assert 35 < lag < 55


# --- trends and lasting shifts -------------------------------------------------------------------------------------


def _trend_and_drop(n, n_days, *, seed, level, beta, drop_day):
    rng = np.random.default_rng(seed)
    numbers = START + np.arange(n_days)
    shared = beta * (numbers - START) + np.where(numbers >= drop_day, np.log(0.9), 0.0)
    rows = [pd.DataFrame({"participant_id": f"p{k:04d}", "day": numbers,
                          "steps_total": np.exp(np.log(level) + rng.normal(0, 0.4) + shared
                                                + rng.normal(0, 0.25, n_days))}) for k in range(n)]
    return pd.concat(rows, ignore_index=True), numbers, shared


def _raw_baseline_term(frame, *, frame_days=365, min_people=20) -> pd.Series:
    """The same term with each peer's **raw** past-year median as the baseline, every day
    present: a test-local reference, not the module's."""
    wide = frame.pivot(index="day", columns="participant_id", values="steps_total").sort_index()
    logged = np.log1p(wide)
    baseline = logged.rolling(frame_days, min_periods=int(np.ceil(frame_days / 2))).median().shift(1)
    gaps = logged - baseline
    term = gaps.median(axis=1).where(gaps.notna().sum(axis=1) >= min_people)
    return pd.Series(term.to_numpy(), index=_dates(term.index))


def _leftover(table_or_series, frame, numbers, shared, *, raw: bool) -> np.ndarray:
    """A noise-free scored person's adjusted log steps (``log(6000) + shared``, the shared change alone): what the
    term leaves of the shared change."""
    scored = np.exp(np.log(6000.0) + shared)
    if raw:
        return np.log1p(scored) - np.nan_to_num(table_or_series.reindex(_dates(numbers)).to_numpy())
    return np.log1p(_adjusted(table_or_series, numbers, scored, "steps_total", log=["steps_total"]))


def test_a_shared_trend_and_a_lasting_drop_stay_removed_where_a_raw_baseline_lets_both_through():
    """Why the baseline is adjusted. Every person carries a shared trend (+10 % a year) or a lasting
    10 % drop in steps from the third year. With each peer's past cleaned by the term, the cleaned past stays at its own
    level, so the term follows the trend and keeps the drop: a scored person's adjusted steps hold neither, a year after
    the drop. With the raw yearly median as the baseline the trend passes (the term is about β·183, a constant) and the
    drop is undone once half of a peer's past year follows it, about six months on."""
    drop_day = START + 2 * 365
    before = lambda n: (n >= drop_day - 120) & (n < drop_day)                     # noqa: E731
    after = lambda n: (n >= drop_day + 365) & (n < drop_day + 485)                # noqa: E731

    frame, numbers, shared = _trend_and_drop(200, 4 * 365, seed=3, level=7000.0, beta=0.0, drop_day=drop_day)
    for raw, term in ((False, _fit(frame, ["steps_total"], log=["steps_total"])), (True, _raw_baseline_term(frame))):
        left = _leftover(term, frame, numbers, shared, raw=raw)
        change = np.mean(left[after(numbers)]) - np.mean(left[before(numbers)])
        if raw:
            assert change == pytest.approx(np.log(0.9), abs=0.02)                 # the drop is back
        else:
            assert abs(change) < 0.01                                             # the drop stays removed

    frame, numbers, shared = _trend_and_drop(200, 4 * 365, seed=4, level=7000.0, beta=0.1 / 365, drop_day=10 ** 6)
    steady = numbers >= START + 365
    for raw, term in ((False, _fit(frame, ["steps_total"], log=["steps_total"])), (True, _raw_baseline_term(frame))):
        left = _leftover(term, frame, numbers, shared, raw=raw)
        slope = np.polyfit(numbers[steady] - START, left[steady], 1)[0] * 365
        if raw:
            assert slope == pytest.approx(0.1, abs=0.02)                          # the trend passed
        else:
            assert abs(slope) < 0.01                                              # the trend is removed


# --- no drift of its own -------------------------------------------------------------------------------------------


def test_on_five_years_of_noise_two_halves_of_the_peers_give_terms_whose_difference_does_not_spread():
    """On synthetic data. The adjusted baseline makes each date's term lean on
    the terms before it, so a noise term could accumulate. On five years of noise with no shared change, the term
    fitted on two random halves of the peers: their difference's spread per year shows no trend, for an additive, a
    log and a circular feature."""
    rng = np.random.default_rng(0)
    n_days, rows = 5 * 365, []
    for k in range(400):
        numbers = START + np.arange(n_days)
        keep = rng.random(n_days) > 0.2
        rows.append(pd.DataFrame({
            "participant_id": f"p{k:04d}", "day": numbers[keep],
            "TST": rng.normal(420 + rng.normal(0, 40), 40, keep.sum()),
            "steps_total": np.exp(rng.normal(np.log(7000) + rng.normal(0, 0.4), 0.3, keep.sum())),
            "peak_activity_hour": np.mod(np.round(rng.normal(8 + rng.normal(0, 2), 3, keep.sum())), 24)}))
    frame = pd.concat(rows, ignore_index=True)
    ids = np.array(sorted(frame["participant_id"].unique()))
    half = set(np.random.default_rng(1).choice(ids, 200, replace=False))
    features = ["steps_total", "TST", "peak_activity_hour"]
    first, second = (_fit(frame.loc[mask], features, log=["steps_total"], min_people=50)
                     for mask in (frame["participant_id"].isin(half), ~frame["participant_id"].isin(half)))
    for feature in features:
        difference = (_series(first, feature) - _series(second, feature)).dropna()
        if feature == "peak_activity_hour":
            difference = (difference + 12) % 24 - 12
        spread = difference.groupby(difference.index.year).std().to_numpy()
        assert len(spread) == 5
        slope = np.polyfit(np.arange(len(spread)), spread, 1)[0]
        assert slope < 0.05 * spread.mean(), (feature, spread)
        assert spread[-2:].mean() < 1.2 * spread[:2].mean(), (feature, spread)


# --- proportional steps --------------------------------------------------------------------------------------------


def test_a_proportional_winter_is_removed_for_a_low_and_a_high_walker_alike_and_the_additive_form_is_not():
    """Steps × 0.9 in December to February for everyone. On log(1 + steps) the term is the same
    proportion for every level, so a person walking 3,000 and one walking 12,000 both lose their winter. An additive
    term subtracts the peers' median loss in steps (about 0.1 × 5,500), over-correcting the low walker and
    under-correcting the high one; where two groups walk different amounts, the bias would fall on the
    comparison itself."""
    rng = np.random.default_rng(5)
    n_days = 3 * 365
    numbers = START + np.arange(n_days)
    months = _dates(numbers).month
    winter = np.isin(months, [12, 1, 2])
    factor = np.where(winter, 0.9, 1.0)
    levels = np.exp(rng.uniform(np.log(2000), np.log(15000), 200))
    frame = pd.concat([pd.DataFrame({"participant_id": f"p{k:04d}", "day": numbers,
                                     "steps_total": level * factor * np.exp(rng.normal(0, 0.2, n_days))})
                       for k, level in enumerate(levels)], ignore_index=True)
    proportional = _fit(frame, ["steps_total"], log=["steps_total"])
    additive = _fit(frame, ["steps_total"])
    last = numbers >= START + 2 * 365
    effects = {}
    for level in (3000.0, 12000.0):
        scored = level * factor * np.exp(np.random.default_rng(int(level)).normal(0, 0.2, n_days))
        for name, table, log in (("log", proportional, ["steps_total"]), ("additive", additive, [])):
            adjusted = np.log1p(_adjusted(table, numbers, scored, "steps_total", log=log))
            effects[name, level] = float(np.median(adjusted[last & winter]) - np.median(adjusted[last & ~winter]))
    assert abs(effects["log", 3000.0]) < 0.03 and abs(effects["log", 12000.0]) < 0.03
    assert effects["additive", 3000.0] > 0.05                  # over-corrected
    assert effects["additive", 12000.0] < -0.03                # under-corrected


def test_a_log_feature_is_refused_where_it_can_be_negative_and_a_negative_value_is_refused():
    with pytest.raises(ValueError, match="can be negative or is circular"):
        common_mode.check_field({**ANNUAL, "log_features": ["sleep_onset"]})
    with pytest.raises(ValueError, match="can be negative or is circular"):
        common_mode.check_field({**ANNUAL, "log_features": ["peak_activity_hour"]})
    frame = pd.DataFrame({"steps_total": [100.0, -1.0]})
    term = pd.DataFrame({"steps_total": [0.1, 0.1]}, index=_dates([START, START + 1]))
    with pytest.raises(ValueError, match="negative"):
        common_mode.adjust(frame, _dates([START, START + 1]), term, log_features=["steps_total"])


def test_a_log_term_subtracts_a_proportion_and_a_date_without_one_leaves_the_value_exactly():
    frame = pd.DataFrame({"steps_total": [999.0, 4999.0, 77.0], "TST": [400.0, 410.0, 420.0]})
    dates = _dates([START, START + 1, START + 2])
    term = pd.DataFrame({"steps_total": [np.log(0.9), np.log(0.9), np.nan], "TST": [5.0, np.nan, 1.0]}, index=dates)
    got = common_mode.adjust(frame, dates, term, log_features=["steps_total"])
    assert got["steps_total"].tolist()[:2] == pytest.approx([1000 / 0.9 - 1, 5000 / 0.9 - 1])
    assert got["steps_total"].iloc[2] == 77.0 and got["TST"].tolist() == [395.0, 410.0, 419.0]


# --- strata --------------------------------------------------------------------------------------------------------


def test_each_band_follows_its_own_season_and_a_band_below_min_people_takes_the_pooled_term():
    """The fit: a band's term is fitted from the band's peers (its season's amplitude), the pooled term
    from every peer; a band with fewer than ``min_people`` deviations on a date has no term of its own there, and
    the scored side then takes the pooled term (``common_mode.adjustment``)."""
    numbers = START + np.arange(3 * 365)
    parts, bands = [], []
    for band, (n, amplitude) in enumerate(((60, 10.0), (60, 40.0), (5, 25.0))):
        frame, _, _ = _seasonal_people(n, len(numbers), amplitude=amplitude, seed=10 + band)
        frame["participant_id"] = f"b{band}-" + frame["participant_id"]
        parts.append(frame)
    frame = pd.concat(parts, ignore_index=True)
    days = _days(frame, ["TST"])
    bands = np.array([int(p[1]) for p in days.people])
    table, _ = common_mode.annual_term(days, bands=bands, groups=3, frame_days=365, min_people=20,
                                       log_features=(), workers=1, progress=False)
    late = _dates(numbers[numbers >= START + 2 * 365])
    amplitudes = {s: _harmonic((late.values.astype("datetime64[D]").astype(int)),
                               _series(table, "TST", s).reindex(late).to_numpy())[0] for s in ("0", "1", "all")}
    assert amplitudes["0"] == pytest.approx(10, abs=2) and amplitudes["1"] == pytest.approx(40, abs=3)
    assert amplitudes["0"] < amplitudes["all"] < amplitudes["1"]
    small = table.loc[(table["stratum"] == "2") & (table["feature"] == "TST")]
    assert len(small) and small["value"].isna().all() and small["n_people"].max() == 5
    adjust = common_mode.adjustment(table, ["TST"], groups=3, stratum_of={"x": "2"})
    pd.testing.assert_series_equal(adjust.terms["2"]["TST"].reindex(late), adjust.terms["all"]["TST"].reindex(late))
    counts = common_mode._counts(table)
    assert counts["band_fallbacks"]["2"]["n_cells_pooled"] > 0


def test_a_band_and_date_below_min_people_takes_the_pooled_term_and_a_date_with_neither_subtracts_nothing():
    """The scored side, on a hand-made table."""
    dates = _dates([START, START + 1, START + 2])
    table = common_mode._typed(pd.DataFrame({
        "date": [*dates, *dates], "feature": "TST", "stratum": ["all"] * 3 + ["0"] * 3,
        "value": [1.0, 2.0, np.nan, 10.0, np.nan, np.nan], "n_people": [50, 50, 3, 50, 4, 2]}))
    adjust = common_mode.adjustment(table, ["TST"], groups=2, stratum_of={"a": "0", "b": "1"})
    frame = pd.DataFrame({"TST": [400.0, 400.0, 400.0]})
    assert adjust.apply("a", frame, dates)["TST"].tolist() == [390.0, 398.0, 400.0]
    assert adjust.apply("b", frame, dates)["TST"].tolist() == [399.0, 398.0, 400.0]   # band 1: no peer, pooled
    assert adjust.apply("c", frame, dates)["TST"].tolist() == [399.0, 398.0, 400.0]   # no stratum: pooled
    with pytest.raises(ValueError, match="no term for the strata"):
        common_mode.Adjustment(terms={"all": adjust.terms["all"]}, log_features=(), stratum_of={"a": "0"})


@pytest.fixture()
def banded_root(tmp_path):
    frame = pd.DataFrame({"participant_id": pd.array(["a", "b", "c", "d", "e", "e"], dtype="string"),
                          "home_latitude_deg": [30.0, 35.0, 40.0, np.nan, 45.0, 46.0]})
    frame.to_parquet(tmp_path / "participants.parquet", index=False)
    return tmp_path


def test_a_scored_persons_band_follows_their_own_value_none_takes_the_pooled_term_and_is_counted(banded_root):
    """The scored people: a band from the person's own value at the term's cut points (a value on a cut
    point to the upper band), the pooled term without one, counted; two distinct values for one person refused (a
    stratum is a property of the person)."""
    strata, without = common_mode.strata_of(banded_root, ["a", "b", "c", "d", "zz"], column="home_latitude_deg",
                                            cuts=[35.0, 40.0])
    assert strata == {"a": "0", "b": "1", "c": "2", "d": "all", "zz": "all"} and without == 2
    with pytest.raises(ValueError, match="1 people"):
        common_mode.strata_of(banded_root, ["a", "e"], column="home_latitude_deg", cuts=[35.0, 40.0])


# --- online --------------------------------------------------------------------------------------------------------


def test_changing_any_peers_data_after_a_date_moves_no_term_and_no_score_on_or_before_it():
    """A deviation on D reads the peer's windows up to D, cleaned by the terms of earlier dates, and the
    median on D only those; so changing every peer's data after D moves no term dated D or earlier (pooled or band)
    and no scored person's score dated D or earlier."""
    first = pd.Timestamp("2021-06-01")
    numbers = (np.arange(600) + (first - pd.Timestamp("1970-01-01")).days).astype(int)
    rng = np.random.default_rng(4)
    frame = pd.concat([pd.DataFrame({"participant_id": f"p{k:03d}", "day": numbers,
                                     "steps_total": np.exp(rng.normal(8.5, 0.3, len(numbers))),
                                     "TST": rng.normal(420, 30, len(numbers)),
                                     "peak_activity_hour": rng.integers(0, 24, len(numbers)).astype(float)})
                       for k in range(90)], ignore_index=True)
    cut = int((trailing_tests.SHOCK - pd.Timestamp("1970-01-01")).days) - 10
    changed = frame.copy()
    later = changed["day"] > cut
    changed.loc[later, ["steps_total", "TST"]] *= 1.7
    features = ["steps_total", "TST", "peak_activity_hour"]
    days_a, days_b = _days(frame, features), _days(changed, features)
    bands = np.array([k % 3 for k in range(90)])
    a = common_mode.annual_term(days_a, bands=bands, groups=3, frame_days=365, min_people=20,
                                log_features=["steps_total"], workers=1, progress=False)[0]
    b = common_mode.annual_term(days_b, bands=bands, groups=3, frame_days=365, min_people=20,
                                log_features=["steps_total"], workers=1, progress=False)[0]
    boundary = pd.Timestamp(np.datetime64(cut, "D"))
    upto = lambda t: t.loc[t["date"] <= boundary].reset_index(drop=True)  # noqa: E731
    assert upto(a)["value"].notna().any()
    pd.testing.assert_frame_equal(upto(a), upto(b))
    assert not a.equals(b)
    person = trailing_tests._person("s1", 150, seed=99)
    pid = "s1"
    scores = []
    for table in (a, b):
        adjust = common_mode.adjustment(table, list(day_features.FEATURES), groups=3, log_features=["steps_total"],
                                        stratum_of={pid: "1"})
        task = trailing_tests._task([pid])
        task = rounds.StreamTask(**{**task.__dict__, "common_mode": adjust})
        epochs, nights, daily = person
        scores.append(rounds.score_people({"epochs": epochs, "intervals": nights, "daily": daily}, [pid], task,
                                          trailing_tests._config()))
    for x, y in zip(*scores):
        pd.testing.assert_frame_equal(upto(x), upto(y))


# --- the circular baseline: one rule, batched ----------------------------------------------------------------------


def _ragged(rng: np.random.Generator, n_rows: int, width: int, draw) -> np.ndarray:
    """``n_rows`` rows of ``width`` values from ``draw``, each with a random share missing (at least one value held)."""
    rows = draw((n_rows, width)).astype("float64")
    rows[rng.random(rows.shape) < rng.uniform(0.0, 0.7, size=(n_rows, 1))] = np.nan
    rows[:, 0] = np.where(np.isnan(rows[:, 0]), draw((n_rows,)), rows[:, 0])
    return rows


@pytest.mark.parametrize("kind", ["float", "decimals", "float32", "integer", "half"])
def test_the_batched_circular_median_is_forecasters_circular_median_on_every_row(kind):
    """The annual baseline of a circular feature is ``forecasters.circular_median`` (the one definition), batched for
    speed (``common_mode._circular_medians``). The batch adds the same distances in another order, so on an even count
    the two middle values, tied exactly in arithmetic, round apart: the tie rule (``forecasters.tie_margin``) is what
    keeps the two equal, on float rows of either parity with NaNs, on rows of two decimals (the shape of the finding:
    ``[1.69, 3.25, 13.52, 17.42]``), on the rings' float32, and on the integer and half-hour grids the trailing form
    reads, in batches of many rows so each row sits far from the start of the sums."""
    rng = np.random.default_rng(20261027)
    draws = {"float": lambda shape: rng.uniform(0.0, 24.0, size=shape),
             "decimals": lambda shape: np.round(rng.uniform(0.0, 24.0, size=shape), 2),
             "float32": lambda shape: rng.uniform(0.0, 24.0, size=shape).astype("float32"),
             "integer": lambda shape: rng.integers(0, 24, size=shape),
             "half": lambda shape: rng.integers(0, 48, size=shape) / 2.0}
    for width in (1, 2, 3, 4, 7, 8, 30, 365):
        rows = _ragged(rng, 600 if width < 365 else 200, width, draws[kind])
        expected = np.array([forecasters.circular_median(r, 24.0) for r in rows])
        np.testing.assert_array_equal(common_mode._circular_medians(rows, 24.0), expected)
    finding = np.array([[1.69, 3.25, 13.52, 17.42]])
    assert common_mode._circular_medians(finding, 24.0)[0] == forecasters.circular_median(finding[0], 24.0) == 1.69


def test_the_circular_median_takes_the_smallest_of_values_tied_in_exact_arithmetic():
    """``forecasters.circular_median`` says "the smallest on a tie": checked against exact rational arithmetic on the
    rows' own float values, where rounding cannot decide a tie, so the rule holds for both implementations and not
    only between them."""
    from fractions import Fraction

    def exact(row: np.ndarray) -> float:
        values = [Fraction(float(v)) for v in np.mod(row[~np.isnan(row)], 24.0)]
        period = Fraction(24)
        cost = {c: sum(min((c - u) % period, (u - c) % period) for u in values) for c in sorted(set(values))}
        least = min(cost.values())
        return float(min(c for c, v in cost.items() if v == least))

    rng = np.random.default_rng(7)
    rows = _ragged(rng, 400, 9, lambda shape: rng.uniform(0.0, 24.0, size=shape))
    expected = np.array([exact(r) for r in rows])
    np.testing.assert_array_equal(np.array([forecasters.circular_median(r, 24.0) for r in rows]), expected)
    np.testing.assert_array_equal(common_mode._circular_medians(rows, 24.0), expected)


# --- the field and the identity ------------------------------------------------------------------------------------


@pytest.mark.parametrize("change, message", [
    ({"people": "pretrain_fit"}, "non-empty list"),
    ({"people": ["pretrain_held_out"]}, "never scores"),
    ({"frame_days": 1}, "at least 2"),
    ({"strata": {"column": "x"}}, "strata is null or"),
    ({"strata": {"column": "x", "groups": 1}}, "at least 2"),
    ({"strata": {"column": "x", "groups": 3, "cuts": "peers"}}, "strata.cuts is 'split'"),
    ({"strata": {"column": "x", "groups": 3, "edges": [1, 2]}}, "strata is null or"),
    ({"log_features": ["cadence"]}, "not features of"),
    ({"min_people": 0}, "positive whole"),
    ({"sample_shards": 3}, "null exactly when"),
    ({"seed": 0}, "null exactly when"),
    ({"trailing_windows": 90}, "exactly one of"),
])
def test_the_annual_field_is_checked_for_its_form(change, message):
    with pytest.raises(ValueError, match=message):
        common_mode.check_field({**ANNUAL, **change})
    with pytest.raises(ValueError, match="every key required"):
        common_mode.check_field({k: v for k, v in ANNUAL.items() if k != "seed"})
    got = common_mode.check_field({**ANNUAL, "people": ["pretrain_select", "pretrain_fit"], "log_features": ["TST", "steps_total"]})
    assert got["people"] == ["pretrain_fit", "pretrain_select"] and got["log_features"] == ["steps_total", "TST"]
    assert common_mode.form(got) == "annual" and common_mode.form(trailing_tests.SETTINGS) == "trailing"


def test_trailing_term_keeps_its_id_and_its_values():
    """The trailing form: its identity and its values are pinned to the stored ones; its table gains only the
    ``stratum`` column, ``all``.

    The values are stored (:data:`TRAILING_TERM`, written on arm64 from the table whose digest this test once pinned,
    ``ec13c301ac308533``) and compared at :data:`TRAILING_RTOL` and :data:`TRAILING_ATOL`, because platforms round the
    day features differently in the last places: measured under x86_64 against arm64, 44 of the 1,341 values
    differ, by at most 6.9e-13. The dates, features, counts and missing values compare exactly; a changed rule moves
    a value by far more than the tolerance."""
    unit = {"epoch_length_s": 3600, "day_start_hour": 12, "min_worn_hours": 16}
    dayblock = {"max_signal_value": 15000, "hourly_wear_rule": "flag_or_signal"}
    assert common_mode.identity(trailing_tests.SETTINGS, split_id="s", canonical_build_id="b", unit=unit,
                                day=dayblock)["id"] == "cm-54f230351207e7af"
    train = [trailing_tests._person(f"t{k:02d}", seed=k, shock=0.3) for k in range(60)]
    table = trailing_tests._term(train)
    assert set(table["stratum"]) == {"all"}
    stored = json.loads(TRAILING_TERM.read_text(encoding="utf-8"))
    expected = pd.DataFrame(stored["rows"], columns=stored["columns"])
    assert len(table) == len(expected) == 1341
    assert table["date"].dt.strftime("%Y-%m-%d").tolist() == expected["date"].tolist()
    assert table["feature"].tolist() == expected["feature"].tolist()
    assert table["n_people"].tolist() == expected["n_people"].tolist()
    np.testing.assert_allclose(table["value"].to_numpy("float64"), expected["value"].to_numpy("float64"),
                               rtol=TRAILING_RTOL, atol=TRAILING_ATOL)


def test_the_identity_hashes_the_participants_fingerprint_with_strata_and_only_then():
    unit = {"epoch_length_s": 3600, "day_start_hour": 12, "min_worn_hours": 16}
    dayblock = {"max_signal_value": 15000, "hourly_wear_rule": "flag_or_signal"}
    settings = common_mode.check_field({**ANNUAL, "strata": {"column": "lat", "groups": 3}})
    kw = {"split_id": "s", "canonical_build_id": "b", "unit": unit, "day": dayblock}
    one = common_mode.identity(settings, participants_fingerprint="sha256:1", **kw)
    two = common_mode.identity(settings, participants_fingerprint="sha256:2", **kw)
    assert one["id"] != two["id"] and common_mode.settings_of(one) == settings
    with pytest.raises(ValueError, match="fingerprint"):
        common_mode.identity(settings, **kw)
    pooled = common_mode.check_field(dict(ANNUAL))
    with pytest.raises(ValueError, match="fingerprint"):
        common_mode.identity(pooled, participants_fingerprint="sha256:1", **kw)
    assert common_mode.identity(pooled, **kw)["id"] != one["id"]


# --- the bands a split records ---------------------------------------------------------------------------------------

OWN = {"column": "lat", "groups": 3}
SPLITS = {**OWN, "cuts": "split"}
UNIT = {"epoch_length_s": 3600, "day_start_hour": 12, "min_worn_hours": 16}
DAY_BLOCK = {"max_signal_value": 15000, "hourly_wear_rule": "flag_or_signal"}
#: The peers' ``lat``, ten people at each: their own tertiles fall between them, so each is a band of its own.
LATS = (30.0, 31.0, 32.0)
#: The cut points the split records: everyone at 30 and 31 is below the first, and nobody above the second.
RECORDED = [31.5, 40.0]


def test_the_cut_points_values_enter_the_identity_with_the_key_and_a_term_without_it_keeps_its_id():
    kw = {"split_id": "s", "canonical_build_id": "b", "unit": UNIT, "day": DAY_BLOCK, "participants_fingerprint": "f"}
    own, splits_ = (common_mode.check_field({**ANNUAL, "strata": strata}) for strata in (OWN, SPLITS))
    assert own["strata"] == OWN and splits_["strata"] == SPLITS
    plain = common_mode.identity(own, **kw)
    assert plain["id"] == "cm-05268c82587f71b3" and "split_cut_points" not in plain    # its id before the key existed
    one = common_mode.identity(splits_, split_cut_points={"lat": [31.5, 40.0]}, **kw)
    two = common_mode.identity(splits_, split_cut_points={"lat": [31.5, 41.0]}, **kw)
    assert len({plain["id"], one["id"], two["id"]}) == 3
    assert one["split_cut_points"] == {"lat": [31.5, 40.0]} and common_mode.settings_of(one) == splits_
    with pytest.raises(ValueError, match="cut points"):
        common_mode.identity(splits_, **kw)
    with pytest.raises(ValueError, match="cut points"):
        common_mode.identity(own, split_cut_points={"lat": [31.5, 40.0]}, **kw)


@pytest.fixture()
def recorded_root(tmp_path):
    """Thirty peers, ten at each of :data:`LATS`, two scored people and one without a ``lat``, under a split whose
    record holds :data:`RECORDED`; beside it a split that records none."""
    ids = [f"p{i:02d}" for i in range(30)] + ["scored_low", "scored_mid", "scored_none"]
    lats = [v for v in LATS for _ in range(10)] + [31.0, 39.9, np.nan]
    pd.DataFrame({"participant_id": pd.array(ids, dtype="string"), "lat": lats}).to_parquet(
        tmp_path / "participants.parquet", index=False)
    frame = pd.DataFrame({"participant_id": pd.array(ids, dtype="string"),
                          "pretrain_set": pd.array(["pretrain_fit"] * 25 + ["pretrain_select"] * 5
                                                   + ["pretrain_held_out"] * 3, dtype="string")})
    split_files.freeze_split(tmp_path, "recorded", frame, provenance={"lat_cut_points": RECORDED})
    split_files.freeze_split(tmp_path, "silent", frame, provenance={})
    return tmp_path


def _spec(split: str, strata) -> types.SimpleNamespace:
    """What ``common_mode_identity`` reads of an experiment."""
    return types.SimpleNamespace(novelty={"common_mode": common_mode.check_field({**ANNUAL, "strata": strata}),
                                          "day": DAY_BLOCK},
                                 task=types.SimpleNamespace(split=split, unit=types.SimpleNamespace(**UNIT)))


def _peers_days() -> pd.DataFrame:
    """Two years of the thirty peers' sleep, those at latitude 32 forty minutes longer from the second year on."""
    rng = np.random.default_rng(3)
    day = np.arange(600)
    rows = [pd.DataFrame({"participant_id": f"p{i:02d}", "day": START + day,
                          "TST": 420.0 + rng.normal(0, 5, 600) + np.where((day >= 400) & (i >= 20), 40.0, 0.0)})
            for i in range(30)]
    return pd.concat(rows, ignore_index=True)


def test_a_term_bands_its_peers_and_the_scored_people_at_the_cut_points_the_split_records(recorded_root, monkeypatch):
    """The split's cut points, resolved by the experiment's identity, band the peers of the fit and, through its
    record, the scored people: a peer and a scored person of one latitude share a band. Without the key the same
    people are banded at the peers' own tertiles."""
    monkeypatch.setattr(peers, "read", lambda *a, **k: _days(_peers_days(), ["TST"]))
    plan = types.SimpleNamespace(people=tuple(f"p{i:02d}" for i in range(30)))

    def fitted(strata):
        identity = novelty_experiment.common_mode_identity(_spec("recorded", strata), split_id="s",
                                                           canonical_build_id="b", root=recorded_root)
        settings = {**common_mode.settings_of(identity), "min_people": 5, "log_features": []}
        table, facts = common_mode.fit_annual(recorded_root, settings=settings, plan_=plan, unit=UNIT, day=DAY_BLOCK,
                                              workers=1, progress=False,
                                              split_cut_points=identity.get("split_cut_points"))
        return identity, table, facts

    identity, table, facts = fitted(SPLITS)
    assert identity["split_cut_points"] == {"lat": RECORDED}
    assert facts["cut_points"] == RECORDED and facts["cut_points_from"] == "split"
    assert facts["n_peers_by_band"] == {"0": 20, "1": 10, "2": 0} and facts["n_peers_without_value"] == 0
    people = ["p00", "p10", "p20", "scored_low", "scored_mid", "scored_none"]
    strata, without = common_mode.strata_of(recorded_root, people, column="lat", cuts=facts["cut_points"])
    assert strata == {"p00": "0", "p10": "0", "p20": "1", "scored_low": "0", "scored_mid": "1",
                      "scored_none": common_mode.ALL} and without == 1
    late = START + 450
    of_band = {b: float(_series(table, "TST", b).loc[_dates([late])[0]]) for b in ("0", "1")}
    assert abs(of_band["0"]) < 8 and of_band["1"] > 30                # the change is the upper band's alone
    # A band no peer is in (an empty one, as tied cut points leave) holds no term of its own on any date.
    assert _series(table, "TST", "2").isna().all()

    plain, _, own = fitted(OWN)
    assert own["cut_points"] == pytest.approx([30 + 2 / 3, 31 + 1 / 3]) and own["cut_points_from"] == "peers"
    assert own["n_peers_by_band"] == {"0": 10, "1": 10, "2": 10} and plain["id"] != identity["id"]


def test_an_experiment_whose_split_does_not_record_the_cut_points_is_refused_before_anything_is_fitted(recorded_root):
    kw = {"split_id": "s", "canonical_build_id": "b", "root": recorded_root}
    with pytest.raises(ValueError, match="'silent'.*holds no lat_cut_points"):
        novelty_experiment.common_mode_identity(_spec("silent", SPLITS), **kw)
    with pytest.raises(ValueError, match="not the 4 asked for"):
        novelty_experiment.common_mode_identity(_spec("recorded", {**SPLITS, "groups": 4}), **kw)
    assert novelty_experiment.common_mode_identity(_spec("silent", OWN), **kw)["id"].startswith("cm-")


def test_the_records_statement_says_where_the_bands_come_from():
    own, splits_, pooled = (common_mode.check_field({**ANNUAL, "strata": strata}) for strata in (OWN, SPLITS, None))
    said = novelty_experiment.common_mode_statement
    assert "(by 3 bands of the participants column 'lat', with a pooled" in said(own)
    assert "'lat', at the cut points the split's freeze record holds, with a pooled" in said(splits_)
    assert "freeze record" not in said(pooled)
