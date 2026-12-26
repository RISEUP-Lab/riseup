"""Tests for riseup.preprocessing.windowing.features.circadian.nonparametric.

Pure unit tests on small, hand-built profiles/matrices -- no disk I/O.
"""

import warnings

import numpy as np
import pytest

from riseup.preprocessing.windowing.features.circadian import nonparametric

# --- compute_l5_m10 / compute_ra --------------------------------------------


def _profile_with_known_blocks(rest_hours, rest_value, active_hours, active_value, baseline):
    profile = np.full(24, baseline, dtype=float)
    profile[list(rest_hours)] = rest_value
    profile[list(active_hours)] = active_value
    return profile


def test_compute_l5_m10_known_blocks_no_wraparound():
    # Rest block hours 1-5 (5h), active block hours 12-21 (10h), value 10
    # elsewhere baseline 5.
    profile = _profile_with_known_blocks(
        rest_hours=range(1, 6), rest_value=1.0, active_hours=range(12, 22), active_value=10.0, baseline=5.0
    )
    result = nonparametric.compute_l5_m10(profile)
    assert result is not None
    np.testing.assert_allclose(result.l5, 1.0)
    assert result.l5_onset == 1.0
    np.testing.assert_allclose(result.m10, 10.0)
    assert result.m10_onset == 12.0


def test_compute_l5_m10_wraparound_active_block_straddles_midnight():
    # Active block wraps: hours 20,21,22,23,0,1,2,3,4,5 (10h) value 10;
    # rest block hours 10-14 (5h) value 1; baseline 5 elsewhere.
    profile = np.full(24, 5.0)
    wrap_active_hours = [20, 21, 22, 23, 0, 1, 2, 3, 4, 5]
    profile[wrap_active_hours] = 10.0
    profile[10:15] = 1.0

    result = nonparametric.compute_l5_m10(profile)
    assert result is not None
    np.testing.assert_allclose(result.m10, 10.0)
    assert result.m10_onset == 20.0
    np.testing.assert_allclose(result.l5, 1.0)
    assert result.l5_onset == 10.0


def test_compute_l5_m10_degenerate_input_returns_none():
    assert nonparametric.compute_l5_m10(np.zeros(23)) is None
    # Every bin missing: no span can meet required_points, so no span scores.
    assert nonparametric.compute_l5_m10(np.full(24, np.nan)) is None


def test_compute_l5_m10_tolerates_missing_bins():
    # A single missing hour no longer voids the whole result (GGIR computes
    # its non-parametric metrics with na.rm=TRUE); the span is scored from
    # its populated bins, since 9/10 and 4/5 both clear required_points=0.5.
    profile = _profile_with_known_blocks(
        rest_hours=range(1, 6), rest_value=2.0, active_hours=range(12, 22), active_value=8.0, baseline=5.0
    )
    gapped = profile.copy()
    gapped[3] = np.nan

    result = nonparametric.compute_l5_m10(gapped)

    assert result is not None
    assert result.l5_onset == 1.0
    assert result.m10_onset == 12.0
    assert result.l5 == 2.0  # the surviving rest bins are all 2.0
    assert result.m10 == 8.0


def test_compute_l5_m10_span_below_required_points_is_not_scored():
    # Only hours 0-2 populated: every 5-hour span has at most 3 of 5 bins and
    # every 10-hour span at most 3 of 10, so only the L5 search can score.
    sparse = np.full(24, np.nan)
    sparse[0:3] = 1.0

    assert nonparametric.compute_l5_m10(sparse, required_points=1.0) is None
    assert nonparametric.compute_l5_m10(sparse) is None  # 3/10 < 0.5 for M10


def test_starts_that_tie_on_paper_give_the_earliest_whatever_the_rounding():
    """The means of two runs equal on paper can differ in their last digit, by the order in which the same hours are
    added; the later start was then returned. The value is the best mean itself, as before."""
    rng = np.random.default_rng(0)
    moved = 0
    for _ in range(300):
        # Two rest blocks, and two active ones, each holding the same hours in another order.
        rest, active = rng.uniform(0.1, 0.4, 5), rng.uniform(5, 9, 7)
        profile = np.concatenate([rng.permutation(rest), rng.permutation(active), rng.permutation(rest),
                                  rng.permutation(active)])
        spans = np.array([np.concatenate([profile, profile])[i:i + 5].mean() for i in range(24)])
        result = nonparametric.compute_l5_m10(profile)
        assert result.l5_onset == 0.0
        assert result.l5 == spans.min()
        moved += int(np.argmin(spans) != 0)
    assert moved  # the rounding did pass over the earliest start in some of them


def test_a_tie_is_the_rounding_and_no_more():
    """A difference far below any a recording can hold still chooses the hour, and the scale of the signal does not
    enter: the tolerance is a share of the average day's largest value."""
    for scale in (1e-6, 1.0, 1e6):
        profile = np.full(24, 5.0)
        profile[2:7], profile[12:17] = 1.0, 1.0 - 1e-9
        assert nonparametric.compute_l5_m10(profile * scale).l5_onset == 12.0
        profile[12:17] = 1.0 - 1e-14
        assert nonparametric.compute_l5_m10(profile * scale).l5_onset == 2.0
    # Around midnight the earliest is counted from 0:00, so 23:00 is the latest.
    profile = np.full(24, 5.0)
    profile[[23, 0, 1, 2, 3, 4]] = 0.0
    assert nonparametric.compute_l5_m10(profile).l5_onset == 0.0


def test_compute_ra_matches_l5_m10_formula():
    profile = _profile_with_known_blocks(
        rest_hours=range(1, 6), rest_value=2.0, active_hours=range(12, 22), active_value=8.0, baseline=5.0
    )
    l5_m10 = nonparametric.compute_l5_m10(profile)
    ra = nonparametric.compute_ra(profile)
    expected = (l5_m10.m10 - l5_m10.l5) / (l5_m10.m10 + l5_m10.l5)
    np.testing.assert_allclose(ra, expected)


def test_compute_ra_degenerate_profile_returns_none():
    assert nonparametric.compute_ra(np.zeros(24)) is None  # M10 + L5 == 0


# --- compute_is --------------------------------------------------------------


def test_compute_is_hand_built_matrix():
    # 2 days, identical profile each day -> perfect day-to-day consistency;
    # complete data, so the count-weighted form is van Someren's exactly.
    profile = np.arange(24, dtype=float)
    raw_hourly = np.vstack([profile, profile])
    mean_profile = np.nanmean(raw_hourly, axis=0)

    result = nonparametric.compute_is(mean_profile, raw_hourly)

    x_bar = np.mean(raw_hourly)
    N = raw_hourly.size
    num = N * np.sum((mean_profile - x_bar) ** 2)
    denom = 24 * np.sum((raw_hourly - x_bar) ** 2)
    np.testing.assert_allclose(result, num / denom)


def test_compute_is_wrong_shape_returns_none():
    assert nonparametric.compute_is(np.zeros(24), np.zeros((2, 23))) is None
    assert nonparametric.compute_is(np.zeros(23), np.zeros((2, 24))) is None


# --- compute_iv ---------------------------------------------------------------


def test_compute_iv_all_valid_matches_pre_fix_formula():
    rng = np.random.default_rng(0)
    raw_hourly = rng.normal(size=(3, 24))

    result = nonparametric.compute_iv(raw_hourly)

    # Pre-fix formula: flatten + drop NaN (none here) + diff.
    x = raw_hourly.flatten()
    expected = np.mean(np.diff(x) ** 2) / np.var(x, ddof=0)
    np.testing.assert_allclose(result, expected)


def test_compute_iv_excludes_diff_across_an_entirely_missing_day():
    # 3 days; middle day (index 1) is entirely NaN (invalid/missing, per the
    # raw_hourly contract). The cross-midnight diffs touching day 1 must be
    # excluded, not silently bridged between day 0's last hour and day 2's
    # first hour.
    day0 = np.arange(24, dtype=float)
    day1 = np.full(24, np.nan)
    day2 = np.arange(100, 124, dtype=float)
    raw_hourly = np.vstack([day0, day1, day2])

    result = nonparametric.compute_iv(raw_hourly)

    # Expected: only within-day diffs for day0 and day2 count (23 + 23 = 46
    # diffs) -- no diff bridges day0->day1, day1->day2, or (since day1 is
    # fully NaN) any pair touching day1 at all.
    diffs_day0 = np.diff(day0)
    diffs_day2 = np.diff(day2)
    expected_diffs = np.concatenate([diffs_day0, diffs_day2])
    x_valid = np.concatenate([day0, day2])
    expected = np.mean(expected_diffs**2) / np.var(x_valid, ddof=0)
    np.testing.assert_allclose(result, expected)

    # And confirm this genuinely differs from the old (buggy) behavior,
    # which would have also included a bridging diff (day0[23] -> day2[0]).
    naive_x = np.concatenate([day0, day2])  # NaN-dropped, old behavior
    naive_diffs = np.diff(naive_x)
    naive = np.mean(naive_diffs**2) / np.var(naive_x, ddof=0)
    assert not np.isclose(result, naive)


def test_compute_iv_excludes_diff_across_a_single_missing_hour():
    day = np.arange(24, dtype=float)
    day[12] = np.nan  # one missing hour mid-day
    raw_hourly = day.reshape(1, 24)

    result = nonparametric.compute_iv(raw_hourly)

    x = day
    valid = ~np.isnan(x)
    pair_valid = valid[:-1] & valid[1:]
    expected_diffs = np.diff(x)[pair_valid]
    expected = np.mean(expected_diffs**2) / np.var(x[valid], ddof=0)
    np.testing.assert_allclose(result, expected)
    # Exactly 2 diffs excluded (11->12 and 12->13), so 21 of 23 remain.
    assert pair_valid.sum() == 21


def test_compute_iv_cross_midnight_diff_counted_when_both_valid():
    day0 = np.zeros(24)
    day0[23] = 5.0
    day1 = np.zeros(24)
    day1[0] = 9.0
    raw_hourly = np.vstack([day0, day1])

    result = nonparametric.compute_iv(raw_hourly)
    x = raw_hourly.flatten()
    expected = np.mean(np.diff(x) ** 2) / np.var(x, ddof=0)
    np.testing.assert_allclose(result, expected)
    # sanity: the day-boundary diff (5.0 -> 9.0) is the largest and must be
    # included -- confirm it's not accidentally zero.
    assert np.diff(x)[23] == 4.0


def test_compute_iv_degenerate_cases_return_none():
    assert nonparametric.compute_iv(np.array([[1.0]])) is None  # wrong shape
    assert nonparametric.compute_iv(np.full((2, 24), np.nan)) is None  # <2 valid obs
    assert nonparametric.compute_iv(np.full((2, 24), 3.0)) is None  # zero variance
    single_valid = np.full((1, 24), np.nan)
    single_valid[0, 0] = 1.0
    assert nonparametric.compute_iv(single_valid) is None  # exactly 1 valid obs


def test_module_docstring_no_longer_has_the_stale_src_header():
    assert "src/nonparametric.py" not in (nonparametric.__doc__ or "")


# --- cross-checks against GGIR's own g.IVIS.R expressions --------------------


def _ggir_is(raw_hourly):
    """IS as GGIR 3.3.2's ``g.IVIS`` writes it, transcribed.

    ``Xh`` the hourly averages, ``Xm = mean(Xh, na.rm = TRUE)`` -- the mean of
    the *profile* -- and ``N`` the count of non-NA observations::

        ISnum = sum((Xh - Xm)^2, na.rm = TRUE) * N
        ISdenom = 24 * sum((Xi - Xm)^2, na.rm = TRUE)

    Transcribed rather than described, so a test fails if our formula drifts
    from GGIR's rather than from a paraphrase of it. Equal to ``compute_is`` on
    complete data only: under missing hours GGIR's literal 24 and profile mean
    and ``compute_is``'s count weights part (see the tests below).
    """
    X = np.asarray(raw_hourly, dtype=float)
    N = np.sum(~np.isnan(X))
    with warnings.catch_warnings():  # an all-NaN hour-of-day column is the point
        warnings.simplefilter("ignore", category=RuntimeWarning)
        Xh = np.nanmean(X, axis=0)
    Xm = np.nanmean(Xh)
    return (np.nansum((Xh - Xm) ** 2) * N) / (24 * np.nansum((X - Xm) ** 2))


def _ggir_iv(raw_hourly):
    """IV as GGIR's R/g.IVIS.R writes it, on fully-populated input.

    ``IV = [sum(diff(Xi)^2) * N] / [(N - 1) * sum((Xi - Xm)^2)]``.

    Same ``Xm`` caveat as :func:`_ggir_is`, plus a second one: GGIR divides
    ``sum(d^2)`` by ``N - 1``, while ``compute_iv`` divides by the count of
    genuinely adjacent valid pairs. Identical when nothing is missing, which
    is the only regime these cross-checks exercise.
    """
    x = np.asarray(raw_hourly, dtype=float).flatten()
    Xm = np.nanmean(x)
    N = np.sum(~np.isnan(x))
    d2 = np.nansum(np.diff(x) ** 2)
    return (d2 * N) / ((N - 1) * np.nansum((x - Xm) ** 2))


def test_compute_is_matches_ggir_formula_when_fully_populated():
    rng = np.random.default_rng(0)
    raw_hourly = rng.gamma(shape=2.0, scale=0.01, size=(7, 24))

    result = nonparametric.compute_is(np.nanmean(raw_hourly, axis=0), raw_hourly)

    np.testing.assert_allclose(result, _ggir_is(raw_hourly), rtol=1e-12)


def test_compute_iv_matches_ggir_formula_when_fully_populated():
    rng = np.random.default_rng(1)
    raw_hourly = rng.gamma(shape=2.0, scale=0.01, size=(7, 24))

    result = nonparametric.compute_iv(raw_hourly)

    np.testing.assert_allclose(result, _ggir_iv(raw_hourly), rtol=1e-12)


def test_compute_iv_ddof_choice_is_ggir_not_pyactigraphy():
    # The two conventions differ by exactly (n-1)/n. Pin the direction and the
    # magnitude so a silent revert to pandas' ddof=1 default is caught.
    rng = np.random.default_rng(2)
    raw_hourly = rng.gamma(shape=2.0, scale=0.01, size=(7, 24))
    x = raw_hourly.flatten()
    n = x.size

    ours = nonparametric.compute_iv(raw_hourly)
    pyactigraphy_convention = np.mean(np.diff(x) ** 2) / np.var(x, ddof=1)

    np.testing.assert_allclose(ours * (n - 1) / n, pyactigraphy_convention, rtol=1e-12)
    assert ours > pyactigraphy_convention


def test_compute_is_is_one_for_a_perfectly_repeating_profile():
    # Ground truth, not a plausibility band: every day identical means the
    # between-day variance is zero and IS is exactly 1.
    profile = 2.0 + np.cos(2 * np.pi * (np.arange(24.0) - 16) / 24)
    raw_hourly = np.tile(profile, (7, 1))

    np.testing.assert_allclose(
        nonparametric.compute_is(profile, raw_hourly), 1.0, rtol=1e-9
    )


def test_compute_is_stays_one_when_whole_hour_of_day_bins_are_empty():
    # Empty bins contribute nothing (n_h = 0) rather than shrinking IS: the
    # days remain identical to each other, so IS is still exactly 1. GGIR's
    # literal 24 would report 20/24 of that.
    profile = 2.0 + np.cos(2 * np.pi * (np.arange(24.0) - 16) / 24)
    raw_hourly = np.tile(profile, (7, 1))
    raw_hourly[:, [3, 4, 11, 12]] = np.nan  # 4 hour-of-day bins never valid
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        gapped_profile = np.nanmean(raw_hourly, axis=0)

    result = nonparametric.compute_is(gapped_profile, raw_hourly)

    np.testing.assert_allclose(result, 1.0, rtol=1e-9)
    np.testing.assert_allclose(_ggir_is(raw_hourly), 20 / 24, rtol=1e-9)


def _noisy_week(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    hours = np.arange(24.0) + 0.5
    peaks = rng.normal(15.0, 1.0, size=(7, 1))
    return 10 + 5 * np.cos(2 * np.pi * (hours - peaks) / 24) + rng.normal(0, 1.0, size=(7, 24))


def test_compute_is_is_the_between_hour_share_of_variance():
    # The definition, on gapped input: between-hour sum of squares (each hour
    # weighted by its own count) over the total sum of squares, both about the
    # grand mean of the observed values.
    X = _noisy_week(3)
    X[[0, 2, 4, 5], :6] = np.nan  # nights missing on four days
    X[1, 19] = X[6, 8] = np.nan
    n_h = np.sum(~np.isnan(X), axis=0)
    x_bar_h = np.nanmean(X, axis=0)
    x_bar = np.nanmean(X)
    expected = np.sum(n_h * (x_bar_h - x_bar) ** 2) / np.nansum((X - x_bar) ** 2)

    assert nonparametric.compute_is(x_bar_h, X) == pytest.approx(expected, rel=1e-12)


def test_compute_is_equals_van_someren_on_complete_data():
    X = _noisy_week(4)
    x_bar = X.mean()
    van_someren = X.size * np.sum((X.mean(axis=0) - x_bar) ** 2) / (24 * np.sum((X - x_bar) ** 2))
    assert nonparametric.compute_is(X.mean(axis=0), X) == pytest.approx(van_someren, rel=1e-12)


@pytest.mark.parametrize("seed", range(20))
def test_compute_is_never_exceeds_one_when_missing_hours_cluster_at_night(seed):
    # The failure the count weights remove: with the low night hours missing on
    # most days, weighting every hour of day equally (van Someren's form,
    # which this package used to apply with the populated-bin count) lets the
    # numerator outgrow the total variance.
    X = _noisy_week(seed)
    X[[0, 1, 2, 3], :7] = np.nan
    x_bar_h = np.nanmean(X, axis=0)
    value = nonparametric.compute_is(x_bar_h, X)
    assert 0.0 <= value <= 1.0


def test_the_equal_weight_form_does_exceed_one_on_that_pattern():
    # Pins that the test above is not vacuous.
    X = _noisy_week(0)
    X[[0, 1, 2, 3], :7] = np.nan
    x_bar_h = np.nanmean(X, axis=0)
    x_bar = np.nanmean(X)
    N = np.sum(~np.isnan(X))
    equal_weight = N * np.sum((x_bar_h - x_bar) ** 2) / (24 * np.nansum((X - x_bar) ** 2))
    assert equal_weight > 1.0


# --- ra_from_l5_m10 -----------------------------------------------------------


def test_ra_from_l5_m10_is_the_ratio_of_the_l5_and_m10_it_is_given():
    profile = _profile_with_known_blocks(range(1, 6), 1.0, range(8, 18), 9.0, 4.0)
    result = nonparametric.compute_l5_m10(profile, required_points=1.0)
    ra = nonparametric.ra_from_l5_m10(result)
    assert ra == pytest.approx((result.m10 - result.l5) / (result.m10 + result.l5))
    assert nonparametric.compute_ra(profile) == pytest.approx(ra)


def test_ra_is_exactly_one_whenever_l5_is_zero():
    # Hourly step counts: no steps during sleep, so L5 = 0 and RA = 1 whatever
    # M10 is -- RA then carries no amplitude information.
    for m10_level in (50.0, 500.0, 5000.0):
        profile = np.where((np.arange(24) >= 8) & (np.arange(24) < 22), m10_level, 0.0)
        assert nonparametric.compute_ra(profile) == 1.0
