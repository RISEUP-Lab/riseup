"""The mean over rounds and its interval (``analysis.bootstrap.mean_of_rounds``), the one definition the
experiments' tables and a pooled explanation read, and the corrected t interval read beside it.

What it pins:

- the estimate is the mean of the rounds' estimates; the interval is the percentile interval of the per-draw
  means over rounds, a draw where any round's value is not finite left out;
- the bounds are NaN where no round can vary, and where no draw was made;
- ``analysis.experiment._summarise`` calls it, and the results tables it writes are the ones the earlier,
  inline rule gave, bit for bit, at the fold and the pooled row, matched and unmatched, with and without draws;
- the second reading beside it, ``analysis.bootstrap.corrected_t_interval``: Nadeau and Bengio's corrected
  resampled t interval in its K-fold form, checked by hand and against ``scipy.stats.t``; NaN with fewer than two
  values or one not finite; zero width on equal values; the plain t interval widened by
  ``sqrt((1/K + 1/(K - 1)) * K)``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from riseup.analysis import bootstrap, experiment
from riseup.models import schema
from tests.analysis._rows import SCORING, people

BINARY = dict(task_kind=schema.BINARY, positive_class="case", **SCORING)


def test_the_estimate_is_the_mean_and_the_interval_that_of_the_per_draw_means():
    rng = np.random.default_rng(3)
    draws = [rng.normal(0.6, 0.05, 400), rng.normal(0.8, 0.05, 400), rng.normal(0.7, 0.05, 400)]
    estimate, low, high = bootstrap.mean_of_rounds([0.6, 0.8, 0.7], draws, [True, True, True], 0.05)
    assert estimate == pytest.approx(0.7, abs=1e-15)
    expected = np.quantile(np.mean(np.vstack(draws), axis=0), [0.025, 0.975])
    assert (low, high) == (float(expected[0]), float(expected[1]))


def test_a_draw_undefined_in_any_round_drops_out():
    first = np.array([0.1, 0.2, np.nan, 0.4])
    second = np.array([0.3, np.nan, 0.5, 0.6])
    _, low, high = bootstrap.mean_of_rounds([0.0, 0.0], [first, second], [True, True], 0.5)
    expected = np.quantile([0.2, 0.5], [0.25, 0.75])
    assert (low, high) == (float(expected[0]), float(expected[1]))


@pytest.mark.parametrize("draws, varies", [
    ([np.array([0.1, 0.2]), np.array([0.3, 0.4])], [False, False]),
    ([np.empty(0), np.empty(0)], [True, True]),
    ([], []),
])
def test_no_interval_where_no_round_varies_or_no_draw_was_made(draws, varies):
    estimate, low, high = bootstrap.mean_of_rounds([0.5, 0.7], draws, varies, 0.05)
    assert estimate == pytest.approx(0.6) and np.isnan(low) and np.isnan(high)


def _summarise_inline(per_fold: dict, ctx) -> dict:
    """``_summarise`` as it was before the mean over rounds was factored out, kept verbatim as the reference."""
    nan = float("nan")
    out = {}
    for fold, (estimate, draws, varies) in per_fold.items():
        out[str(fold)] = (estimate, *(bootstrap.percentile_interval(draws, ctx.alpha) if varies else (nan, nan)))
    estimates = np.array([e for e, _, _ in per_fold.values()])
    if ctx.bootstrap_n and any(varies for _, _, varies in per_fold.values()):
        mean_draws = np.mean(np.vstack([d for _, d, _ in per_fold.values()]), axis=0)
        low, high = bootstrap.percentile_interval(mean_draws, ctx.alpha)
    else:
        low = high = nan
    out[schema.FOLD_ALL] = (float(estimates.mean()), low, high)
    return out


def _rows() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    model = people(6, 4, score=lambda case, r: r.uniform(0.2, 0.9) if case else r.uniform(0.0, 0.7), rng=rng,
                   representative=True)
    other = people(6, 4, score=lambda case, r: r.random(), rung="other", rng=rng, representative=True)
    one_each = people(1, 4, score=lambda case, r: 0.8 if case else 0.3, rung="tiny", rng=rng, representative=True)
    return pd.concat([model, other, one_each], ignore_index=True)


@pytest.mark.parametrize("n", [0, 150])
def test_the_experiments_results_tables_do_not_move(monkeypatch, n):
    def evaluate():
        return experiment.evaluate(_rows(), metrics=["auroc", "brier"], threshold_policy=None, matched=False,
                                   report_groups=None, bootstrap_n=n, seed=0, progress=False, **BINARY)

    after = evaluate()
    with monkeypatch.context() as patch:
        patch.setattr(experiment, "_summarise", _summarise_inline)
        before = evaluate()
    assert len(after) == len(before)
    for new, old in zip(after, before):
        if isinstance(new, pd.DataFrame):
            pd.testing.assert_frame_equal(new, old, check_exact=True)
            assert new.attrs == old.attrs
        else:
            assert new == old


# The corrected resampled t interval: the second reading beside the people interval.

def test_the_corrected_interval_by_hand():
    # Five rounds: mean 0.65, sample variance 0.0148 / 4 = 0.0037, K-fold factor 1/5 + 1/4 = 0.45, and the 97.5th
    # percentile of Student's t with 4 degrees of freedom, 2.7764451051977987 (a table value).
    low, high = bootstrap.corrected_t_interval([0.6, 0.7, 0.65, 0.72, 0.58], 0.05)
    half = 2.7764451051977987 * np.sqrt(0.45 * 0.0037)
    assert low == pytest.approx(0.65 - half, abs=1e-12)
    assert high == pytest.approx(0.65 + half, abs=1e-12)


@pytest.mark.parametrize("k", [2, 3, 5, 10])
@pytest.mark.parametrize("alpha", [0.05, 0.1, 0.32])
def test_the_corrected_interval_takes_scipys_t_quantile(k, alpha):
    from scipy import stats

    values = np.random.default_rng(k).normal(0.7, 0.05, k)
    low, high = bootstrap.corrected_t_interval(values, alpha)
    scale = np.sqrt((1 / k + 1 / (k - 1)) * values.var(ddof=1))
    assert (high - low) / 2 / scale == pytest.approx(stats.t.ppf(1 - alpha / 2, k - 1), rel=1e-12)
    assert (low + high) / 2 == pytest.approx(values.mean(), abs=1e-12)


@pytest.mark.parametrize("values", [[], [0.7], [0.6, np.nan, 0.7], [0.6, np.inf, 0.7], [-np.inf, 0.5]])
def test_no_corrected_interval_with_fewer_than_two_values_or_one_not_finite(values):
    low, high = bootstrap.corrected_t_interval(values, 0.05)
    assert np.isnan(low) and np.isnan(high)


@pytest.mark.parametrize("values", [[0.62] * 5, [0.5] * 5, [0.5833333333333333, 0.5833333333333334, 0.5833333333333333]],
                         ids=["equal", "a-trivial-baseline", "one-score-as-two-floats"])
def test_rounds_that_agree_give_no_corrected_interval(values):
    """Rounds whose values are one value (``models.schema.scores_tie`` between the smallest and the largest) have a
    sample variance of zero, and the t interval no spread to estimate: empty bounds, never an interval of width zero,
    which would read as certainty (scipy's t distribution takes a positive scale only)."""
    from scipy import stats

    low, high = bootstrap.corrected_t_interval(values, 0.05)
    assert np.isnan(low) and np.isnan(high)
    assert all(np.isnan(stats.t.interval(0.95, 4, loc=0.5, scale=0.0)))


def test_rounds_that_differ_beyond_the_tie_tolerance_keep_their_corrected_interval():
    low, high = bootstrap.corrected_t_interval([0.62, 0.62 + 1e-9, 0.62], 0.05)
    assert np.isfinite(low) and np.isfinite(high) and low < 0.62 < high


@pytest.mark.parametrize("k", [2, 5, 10])
def test_the_corrected_interval_is_the_plain_t_interval_widened_by_the_k_fold_factor(k):
    from scipy import stats

    values = np.random.default_rng(100 + k).normal(0.6, 0.08, k)
    low, high = bootstrap.corrected_t_interval(values, 0.05)
    plain = 2 * stats.t.ppf(0.975, k - 1) * values.std(ddof=1) / np.sqrt(k)
    assert (high - low) / plain == pytest.approx(np.sqrt((1 / k + 1 / (k - 1)) * k), rel=1e-12)
