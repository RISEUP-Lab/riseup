"""``analysis.novelty.alarms``: the per-domain accumulators, ``domain_cusum`` and ``domain_ewma``,
on hand-built series.

Each domain *d* carries its own statistic on ``z_{d,t} = Φ⁻¹(domain.<d>)``, and the policy's statistic is the sum of the
top ``r`` of them; an alarm fires on a scored day (``daily.m1`` present) only, every per-domain statistic restarting
after it and at a scorer reset, a day with no value for a domain carrying that domain's statistic over. The inputs here
are built as ``Φ(z)`` so the hand counts read in ``z``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtr

from riseup.analysis.novelty import alarms, calibrate

NAN = float("nan")


def _series(domains: dict[str, list[float]], *, scored: list[bool] | None = None,
            restart: list[bool] | None = None) -> alarms.DaySeries:
    """One person: each domain's ``z`` (NaN: no value), stored as ``Φ(z)``; ``daily.m1`` present where ``scored``
    (every day with a domain value when ``None``)."""
    grids = {f"domain.{name}": ndtr(np.array([z], dtype="float64")) for name, z in domains.items()}
    n = len(next(iter(domains.values())))
    if scored is None:
        scored = list(np.any([~np.isnan(np.asarray(z, dtype="float64")) for z in domains.values()], axis=0))
    daily = np.where(np.array([scored]), 0.5, np.nan)
    return alarms.DaySeries(people=pd.Index(["p"]), first_day=np.array([0]), values={"daily.m1": daily, **grids},
                            restart=np.array([restart or [False] * n]))


def _days(series, spec, threshold, quiet_period=1):
    policy = alarms.parse_policy(spec)
    return list(np.flatnonzero(alarms.alarm_days(series, policy, 1, threshold, quiet_period=quiet_period)[0]))


def _free(series, spec):
    return alarms.free_statistic(series, alarms.parse_policy(spec), 1)[0]


def test_the_policies_parse_record_and_label_with_r_their_own_field():
    cusum = alarms.parse_policy({"policy": "domain_cusum", "reference": 0.25, "r": 2})
    ewma = alarms.parse_policy({"policy": "domain_ewma", "lambda": 0.05, "r": 1})
    assert cusum.per_domain and ewma.per_domain and cusum.accumulates and not cusum.reads_z
    assert cusum.record() == {"policy": "domain_cusum", "reference": 0.25, "r": 2}
    assert ewma.record() == {"policy": "domain_ewma", "lambda": 0.05, "r": 1}
    assert alarms.parse_policy(cusum.record()) == cusum and alarms.parse_policy(ewma.record()) == ewma
    assert cusum.label() == "domain_cusum(0.25,r2)" and ewma.label() == "domain_ewma(0.05,r1)"
    # Its scored-day marker is daily.m1: what the readings' floors count (readings._scored).
    assert cusum.statistic(1) == "daily.m1"


@pytest.mark.parametrize("value, message", [
    ({"policy": "domain_cusum", "reference": 0.5}, "exactly"),
    ({"policy": "domain_cusum", "reference": 0.5, "r": 3}, "one of"),
    ({"policy": "domain_cusum", "reference": 0.5, "r": 1.0}, "whole"),
    ({"policy": "domain_ewma", "lambda": 0, "r": 1}, "lambda"),
    ({"policy": "domain_ewma", "lambda": 0.1, "r": 1, "k": 2}, "exactly"),
])
def test_a_domain_policy_off_its_form_is_refused(value, message):
    with pytest.raises(ValueError, match=message):
        alarms.parse_policy(value)


def test_a_domain_policy_runs_in_a_block_of_m_1_and_is_refused_beside_another_m():
    """A per-domain policy runs at M = 1: in a block whose top_m holds an M other than 1 it is refused, in
    ``parse_grid`` and in ``parse_downstream`` (one block) alike, never paired with M = 1 alone."""
    policies = [{"policy": "cusum", "reference": 0.5}, {"policy": "domain_cusum", "reference": 0.1, "r": 2}]
    budget = {"strict": 1.0, "lenient": 1.0}
    grid = calibrate.parse_grid("g", budget, [{"top_m": [1, 2], "alarm_policies": policies[:1]},
                                              {"top_m": [1], "alarm_policies": policies[1:]}], quiet_period=56)
    assert [c.label() for c in grid.configurations()] == ["M1:cusum(0.5)", "M2:cusum(0.5)", "M1:domain_cusum(0.1,r2)"]
    for top_m in ([1, 2], [2]):
        with pytest.raises(ValueError, match="M = 1 only"):
            calibrate.parse_downstream(budget, top_m, policies, quiet_period=56)
        with pytest.raises(ValueError, match=r"alarm_grids\.g\[0\]: a per-domain policy runs at M = 1 only"):
            calibrate.parse_grid("g", budget, [{"top_m": top_m, "alarm_policies": policies}], quiet_period=56)
    with pytest.raises(ValueError, match="M = 1 only"):
        alarms.free_statistic(_series({"a": [1.0]}), alarms.parse_policy(policies[1]), 2)


def test_r_is_at_most_the_domains_the_series_holds():
    one = _series({"a": [1.0, 1.0]})
    with pytest.raises(ValueError, match="top 2"):
        _days(one, {"policy": "domain_cusum", "reference": 0.5, "r": 2}, 1.0)
    assert _days(one, {"policy": "domain_cusum", "reference": 0.5, "r": 1}, 0.9) == [1]


def test_cusum_sums_the_top_r_of_the_per_domain_statistics_on_a_hand_count():
    # k = 0.5. a: z = 1 every day, C_a = 0.5, 1.0, 1.5, 2.0; b: z = 2, 0, (none), 0: C_b = 1.5, 1.0, 1.0 (carried),
    # 0.5; c: z = 0: C_c = 0 throughout.
    series = _series({"a": [1, 1, 1, 1], "b": [2, 0, NAN, 0], "c": [0, 0, 0, 0]})
    top1 = _free(series, {"policy": "domain_cusum", "reference": 0.5, "r": 1})
    top2 = _free(series, {"policy": "domain_cusum", "reference": 0.5, "r": 2})
    np.testing.assert_allclose(top1, [1.5, 1.0, 1.5, 2.0], atol=1e-9)
    np.testing.assert_allclose(top2, [2.0, 2.0, 2.5, 2.5], atol=1e-9)


def test_ewma_sums_the_top_r_of_the_per_domain_statistics_on_a_hand_count():
    # λ = 0.5. a: z = 2, 2: E_a = 1.0, 1.5; b: z = 0, 4: E_b = 0.0, 2.0; c: z = −2, −2: E_c = −1.0, −1.5.
    series = _series({"a": [2, 2], "b": [0, 4], "c": [-2, -2]})
    np.testing.assert_allclose(_free(series, {"policy": "domain_ewma", "lambda": 0.5, "r": 1}), [1.0, 2.0], atol=1e-9)
    np.testing.assert_allclose(_free(series, {"policy": "domain_ewma", "lambda": 0.5, "r": 2}), [1.0, 3.5], atol=1e-9)


def test_every_per_domain_statistic_restarts_after_an_alarm():
    # k = 0.5: a gains 1.5 a day, b 0.5. With r = 2 the sum is 2.0 on day 0 and 4.0 on day 1: an alarm at h = 3.
    # Both restart: day 2 sums 2.0, day 3 4.0 (an alarm). Had b not restarted, day 2 would sum 1.5 + 1.5 = 3.0.
    series = _series({"a": [2.0] * 6, "b": [1.0] * 6})
    assert _days(series, {"policy": "domain_cusum", "reference": 0.5, "r": 2}, 3.0) == [1, 3, 5]


def test_the_quiet_period_holds_for_a_domain_policy():
    # r = 1: the largest, a's, reaches 3.0 on day 1 (h = 2.9); restarted, again on day 3, held off until day 1 + 7.
    series = _series({"a": [2.0] * 20, "b": [0.0] * 20})
    assert _days(series, {"policy": "domain_cusum", "reference": 0.5, "r": 1}, 2.9, quiet_period=7) == [1, 8, 15]
    ewma = _series({"a": [3.0] * 20, "b": [0.0] * 20})
    # λ = 0.5: E_a = 1.5, 2.25, ... reaches 2.0 on day 1; restarted, on day 3 again, held off until day 8.
    assert _days(ewma, {"policy": "domain_ewma", "lambda": 0.5, "r": 1}, 2.0, quiet_period=7) == [1, 8, 15]


def test_a_day_with_no_value_for_a_domain_carries_its_statistic_and_an_unscored_day_never_alarms():
    # Day 2: no value in either domain and no daily score: both statistics carried, the day neither stepped nor
    # alarmed on, though the carried sum is over h. Day 3 is scored: its sum fires.
    series = _series({"a": [2.0, 2.0, NAN, 0.5], "b": [1.0, NAN, NAN, 0.5]}, scored=[True, True, False, True])
    free = _free(series, {"policy": "domain_cusum", "reference": 0.5, "r": 2})
    np.testing.assert_allclose(free[[0, 1, 3]], [2.0, 3.5, 3.5], atol=1e-9)    # day 1: a 3.0 + b 0.5 (carried)
    assert np.isnan(free[2])
    assert _days(series, {"policy": "domain_cusum", "reference": 0.5, "r": 2}, 3.4) == [1]
    held = _series({"a": [2.0, 2.0, NAN, 0.5], "b": [1.0, NAN, NAN, 0.5]}, scored=[True, False, False, True])
    # Day 1 has a value for a but no daily score: a steps (3.0) and nothing fires; day 3 then sums 3.0 + 0.5 = 3.5.
    assert _days(held, {"policy": "domain_cusum", "reference": 0.5, "r": 2}, 3.4) == [3]


def test_a_scorer_reset_restarts_every_per_domain_statistic():
    series = _series({"a": [1.0] * 5, "b": [2.0] * 5}, restart=[False, False, False, True, False])
    np.testing.assert_allclose(_free(series, {"policy": "domain_cusum", "reference": 0.5, "r": 2}),
                               [2.0, 4.0, 6.0, 2.0, 4.0], atol=1e-9)


def test_a_score_outside_the_unit_interval_is_refused():
    series = _series({"a": [1.0, 1.0]})
    series.values["domain.a"][0, 1] = 1.0
    with pytest.raises(ValueError, match=r"outside \(0, 1\)"):
        _days(series, {"policy": "domain_cusum", "reference": 0.5, "r": 1}, 1.0)


def _random_people(rng, policy_r: int, n_people: int = 7, n_days: int = 60, n_domains: int = 3):
    lengths = rng.integers(0, n_days + 1, n_people)
    lengths[0] = n_days
    values, scored = {}, np.zeros((n_people, n_days), dtype=bool)
    for i, n in enumerate(lengths):
        scored[i, :n] = rng.random(n) > 0.2
    for j in range(n_domains):
        z = rng.normal(0.6, 1.0, (n_people, n_days))
        z[~scored | (rng.random((n_people, n_days)) < 0.3)] = np.nan
        values[f"domain.d{j}"] = ndtr(z)
    values["daily.m1"] = np.where(scored, rng.uniform(0.01, 0.99, (n_people, n_days)), np.nan)
    values["z.m1"] = np.where(scored, rng.normal(0.4, 1.0, (n_people, n_days)), np.nan)
    restart = (rng.random((n_people, n_days)) < 0.04) & (np.arange(n_days)[None, :] < lengths[:, None])
    return alarms.DaySeries(people=pd.Index([f"p{i}" for i in range(n_people)]),
                            first_day=np.zeros(n_people, dtype="int64"), values=values, restart=restart)


def _reference(series, policy, threshold, quiet_period):
    """A person-by-person, day-by-day reading of the module docstring, written apart from the stepping."""
    names = alarms.domain_outputs(series)
    out = np.zeros(series.restart.shape, dtype=bool)
    from scipy.special import ndtri

    for i in range(len(series.people)):
        state = {name: 0.0 for name in names}
        allowed = 0
        for d in range(series.n_days):
            if series.restart[i, d]:
                state = {name: 0.0 for name in names}
            for name in names:
                v = series.values[name][i, d]
                if not np.isnan(v):
                    z = float(ndtri(v))
                    state[name] = (max(0.0, state[name] + z - policy.reference) if policy.policy == "domain_cusum"
                                   else policy.lam * z + (1 - policy.lam) * state[name])
            total = sum(sorted(state.values(), reverse=True)[:policy.r])
            if not np.isnan(series.values["daily.m1"][i, d]) and d >= allowed and total >= threshold:
                out[i, d] = True
                state = {name: 0.0 for name in names}
                allowed = d + quiet_period
    return out


@pytest.mark.parametrize("spec", [{"policy": "domain_cusum", "reference": 0.25, "r": 1},
                                  {"policy": "domain_cusum", "reference": 0.1, "r": 2},
                                  {"policy": "domain_ewma", "lambda": 0.1, "r": 1},
                                  {"policy": "domain_ewma", "lambda": 0.3, "r": 2}])
def test_many_people_in_blocks_step_as_a_day_by_day_reading_of_the_rule(spec, monkeypatch):
    rng = np.random.default_rng(17)
    policy = alarms.parse_policy(spec)
    series = _random_people(rng, policy.r)
    free = alarms.free_statistic(series, policy, 1)
    thresholds = np.unique(np.quantile(free[np.isfinite(free)], [0.2, 0.5, 0.8, 0.95]))
    windows = [(0, 5, 40), (3, 0, 59), (2, 10, 20), (6, 30, 59)]
    monkeypatch.setattr(alarms, "BLOCK_PEOPLE", 2)       # people in blocks of two
    monkeypatch.setattr(alarms, "MAX_CELLS", 5)         # and one threshold of three domains a pass
    run = alarms.run_policy(series, policy, 1, thresholds, quiet_period=4,
                            count_mask=np.ones(series.restart.shape, bool), windows=windows)
    keep = np.array([True, False, True, True, False, True, True])
    some = alarms.run_policy(series, policy, 1, thresholds, quiet_period=4, windows=windows, people=keep)
    for k, threshold in enumerate(thresholds):
        expected = _reference(series, policy, threshold, 4)
        fired = alarms.alarm_days(series, policy, 1, threshold, quiet_period=4)
        assert (fired == expected).all()
        assert not (fired & np.isnan(series.values["daily.m1"])).any()          # only on a scored day
        assert (run.n_alarms[:, k] == expected.sum(axis=1)).all() and (run.counted[:, k] == run.n_alarms[:, k]).all()
        assert (some.n_alarms[:, k] == np.where(keep, expected.sum(axis=1), 0)).all()
        for w, (row, lo, hi) in enumerate(windows):
            inside = np.flatnonzero(expected[row, lo:hi + 1])
            assert run.first[w, k] == (lo + inside[0] if inside.size else -1)
            assert run.n_in[w, k] == inside.size
            assert some.first[w, k] == (run.first[w, k] if keep[row] else -1)
    # The free statistic is the stepping's with no alarm: a level above every value never fires.
    assert not alarms.alarm_days(series, policy, 1, float(np.nanmax(free)) + 1.0, quiet_period=4).any()


def _shift_series(rng, n_people: int, n_null: int, n_shift: int, delta: float):
    """Four domains, iid uniform scores (the null); on the last ``n_shift`` days domain 0's ``z`` shifted by ``delta``.
    The daily score is the top domain (*M* = 1) and its ``z`` is Φ⁻¹ of its null distribution function (``u⁴``): what
    re-ranking it in a long history gives."""
    n_days = n_null + n_shift
    z = rng.normal(0.0, 1.0, (4, n_people, n_days))
    z[0, :, n_null:] += delta
    u = ndtr(z)
    daily = u.max(axis=0)
    from scipy.special import ndtri

    values = {f"domain.d{j}": u[j] for j in range(4)}
    values.update({"daily.m1": daily, "z.m1": ndtri(daily ** 4)})
    return alarms.DaySeries(people=pd.Index([f"p{i}" for i in range(n_people)]),
                            first_day=np.zeros(n_people, dtype="int64"), values=values,
                            restart=np.zeros((n_people, n_days), dtype=bool))


def _calibrated(series, policy, null_mask, budget_alarms):
    """The smallest of 400 quantile candidates with at most ``budget_alarms`` alarms on the null days, and its run."""
    free = alarms.free_statistic(series, policy, 1)
    grid = np.unique(np.quantile(free[np.isfinite(free)], np.linspace(0.5, 1.0, 400)))
    run = alarms.run_policy(series, policy, 1, grid, quiet_period=56, count_mask=null_mask)
    ok = np.flatnonzero(run.counted.sum(axis=0) <= budget_alarms)
    return float(grid[ok[0]]), int(run.counted.sum(axis=0)[ok[0]])


def test_a_shift_confined_to_one_of_four_domains_is_caught_sooner_than_by_cusum_on_the_daily_score():
    """The claim of Mei (2010): accumulating per domain and combining after does not dilute a change in one domain.

    Both policies calibrated to the same false-alarm count on the null days (the domain policy to at most the
    combined CUSUM's achieved count), at the same reference ``k = 0.25``; the domain policy's first alarm after the
    onset comes sooner, and on more people."""
    rng = np.random.default_rng(2026)
    n_people, n_null, n_shift = 300, 700, 120
    series = _shift_series(rng, n_people, n_null, n_shift, delta=0.6)
    null = np.zeros(series.restart.shape, dtype=bool)
    null[:, :n_null] = True
    combined = alarms.parse_policy({"policy": "cusum", "reference": 0.25})
    domain = alarms.parse_policy({"policy": "domain_cusum", "reference": 0.25, "r": 1})
    h_c, fa_c = _calibrated(series, combined, null, budget_alarms=n_people * n_null / 365.25)
    h_d, fa_d = _calibrated(series, domain, null, budget_alarms=fa_c)
    assert fa_d <= fa_c

    def delays(policy, h):
        fired = alarms.alarm_days(series, policy, 1, h, quiet_period=56)[:, n_null:]
        first = np.where(fired.any(axis=1), fired.argmax(axis=1), n_shift)
        return first, fired.any(axis=1)

    first_c, caught_c = delays(combined, h_c)
    first_d, caught_d = delays(domain, h_d)
    assert caught_d.mean() > caught_c.mean()
    assert np.median(first_d) < np.median(first_c) and first_d.mean() < first_c.mean()


@pytest.mark.parametrize("spec", [{"policy": "threshold"}, {"policy": "k_of_n", "k": 2, "n": 3},
                                  {"policy": "cusum", "reference": 0.5}, {"policy": "ewma", "lambda": 0.1},
                                  {"policy": "domain_cusum", "reference": 0.25, "r": 2},
                                  {"policy": "domain_ewma", "lambda": 0.1, "r": 1}])
def test_the_values_alone_draw_the_grids_candidates_and_the_totals_are_its_sums(spec):
    """``calibrate.candidates`` reads ``free_values`` (no people x days grid) and the calibration ``run_policy``'s
    ``totals`` (no people x thresholds count): the same candidates and counts as the grid and the per-person counts."""
    rng = np.random.default_rng(23)
    policy = alarms.parse_policy(spec)
    series = _random_people(rng, policy.r or 1, n_people=9, n_days=80)
    free = alarms.free_statistic(series, policy, 1)
    values = alarms.free_values(series, policy, 1)
    np.testing.assert_array_equal(np.sort(values), np.sort(free[np.isfinite(free)]))
    q = np.linspace(0.0, 1.0, 200)
    expected = np.unique(np.quantile(free[np.isfinite(free)], q))
    np.testing.assert_array_equal(np.unique(np.quantile(values, q, overwrite_input=True)), expected)
    keep = np.array([True, False, True, True, True, False, True, True, True])
    mask = rng.random(series.restart.shape) < 0.6
    windows = [(0, 3, 40), (2, 10, 60), (5, 0, 79)]
    each = alarms.run_policy(series, policy, 1, expected, quiet_period=5, count_mask=mask, windows=windows, people=keep)
    summed = alarms.run_policy(series, policy, 1, expected, quiet_period=5, count_mask=mask, windows=windows,
                               people=keep, totals=True)
    np.testing.assert_array_equal(summed.counted, each.counted.sum(axis=0, keepdims=True))
    np.testing.assert_array_equal(summed.n_alarms, each.n_alarms.sum(axis=0, keepdims=True))
    np.testing.assert_array_equal(summed.first, each.first)
    np.testing.assert_array_equal(summed.n_in, each.n_in)
