"""Tests for riseup.preprocessing.windowing.features.descriptive.

Pure unit tests on small, hand-checked synthetic arrays -- no disk I/O.
Mean/SD are hand-checked against the closed-form formulas (sample SD,
ddof=1).

Entropy is no longer a shipped feature (see ``descriptive.py``'s docstring
for the wear-time confound that removed it). The tests below pin both halves
of that decision: it is absent by default, and still correct when explicitly
requested.
"""

import numpy as np
import pytest

from riseup.preprocessing.windowing.features import descriptive


def test_descriptive_stats_hand_checked_mean_and_sd():
    values = np.array([1.0, 2.0, 3.0, 4.0])
    result = descriptive.descriptive_stats(values)
    assert result["mean"] == 2.5
    # sample SD, ddof=1: sqrt(((1.5)^2+(0.5)^2+(0.5)^2+(1.5)^2)/3)
    np.testing.assert_allclose(result["sd"], 1.2909944487358056)


def test_descriptive_stats_cv_is_sd_over_mean():
    values = np.array([1.0, 2.0, 3.0, 4.0])
    result = descriptive.descriptive_stats(values)
    assert result["cv"] == result["sd"] / result["mean"]


def test_descriptive_stats_omits_entropy_by_default():
    # Not in the shipped feature set: skdh's SignalEntropy
    # sizes its histogram as ceil(sqrt(N)) with an N-dependent bias term, so
    # its value tracks the window's worn-epoch count -- i.e. wear adherence.
    result = descriptive.descriptive_stats(np.array([1.0, 2.0, 3.0, 4.0]))
    assert "entropy" not in result
    assert set(result) == set(descriptive.DESCRIPTIVE_KEYS)


def test_descriptive_stats_entropy_matches_skdh_when_explicitly_requested():
    from skdh.features.lib import SignalEntropy

    values = np.array([1.0, 2.0, 3.0, 4.0])
    result = descriptive.descriptive_stats(values, include_entropy=True)
    expected = float(SignalEntropy().compute(values))
    np.testing.assert_allclose(result["entropy"], expected)


def test_descriptive_stats_entropy_depends_on_sample_count():
    # The measurement behind the removal, pinned as a test so the reason
    # cannot quietly stop being true: identical distribution, different N,
    # materially different entropy. Nothing else in this module behaves this
    # way, which is why entropy alone was pulled.
    rng = np.random.default_rng(0)
    small = descriptive.descriptive_stats(
        rng.lognormal(mean=-3.0, sigma=1.0, size=100), include_entropy=True
    )
    large = descriptive.descriptive_stats(
        rng.lognormal(mean=-3.0, sigma=1.0, size=10080), include_entropy=True
    )
    assert abs(small["entropy"] - large["entropy"]) > 0.3


def test_descriptive_stats_entropy_is_scale_invariant():
    # The other half of the reason: skdh standardises before histogramming,
    # so the feature carries no activity-level information at all.
    values = np.array([1.0, 2.0, 3.0, 4.0])
    base = descriptive.descriptive_stats(values, include_entropy=True)
    scaled = descriptive.descriptive_stats(values * 1000.0, include_entropy=True)
    assert base["entropy"] == pytest.approx(scaled["entropy"])
    assert base["mean"] != pytest.approx(scaled["mean"])


def test_descriptive_stats_constant_array_zero_sd_and_entropy():
    values = np.full(5, 2.0)
    result = descriptive.descriptive_stats(values, include_entropy=True)
    assert result["mean"] == 2.0
    assert result["sd"] == 0.0
    assert result["entropy"] == 0.0


def test_descriptive_stats_cv_nan_when_mean_is_zero():
    values = np.array([-1.0, 0.0, 1.0])
    result = descriptive.descriptive_stats(values)
    assert result["mean"] == 0.0
    assert np.isnan(result["cv"])


def test_descriptive_stats_all_nan_returns_all_nan():
    values = np.array([np.nan, np.nan])
    result = descriptive.descriptive_stats(values)
    assert all(np.isnan(v) for v in result.values())


def test_descriptive_stats_single_valid_sample_mean_defined_rest_nan():
    values = np.array([np.nan, 3.0, np.nan])
    result = descriptive.descriptive_stats(values, include_entropy=True)
    assert result["mean"] == 3.0
    assert np.isnan(result["sd"])
    assert np.isnan(result["entropy"])
    assert np.isnan(result["cv"])


def test_descriptive_stats_drops_nans_before_computing():
    with_nans = np.array([1.0, np.nan, 2.0, 3.0, np.nan, 4.0])
    without_nans = np.array([1.0, 2.0, 3.0, 4.0])
    result_with = descriptive.descriptive_stats(with_nans)
    result_without = descriptive.descriptive_stats(without_nans)
    assert result_with == result_without


def test_descriptive_stats_empty_array_returns_all_nan():
    result = descriptive.descriptive_stats(np.array([]))
    assert all(np.isnan(v) for v in result.values())
