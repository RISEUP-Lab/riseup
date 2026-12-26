"""Tests for riseup.preprocessing.windowing.features.circadian.cosinor.

Pure unit tests on small, hand-built profiles/matrices -- no disk I/O.

Covers both shipped variants (:func:`fit_cosinor_profile`,
:func:`fit_cosinor_series`) and the input transform, including the property
that motivates shipping both: the two agree on MESOR/amplitude/acrophase and
disagree on ``r2``.
"""

import numpy as np
import pytest

from riseup.preprocessing.windowing.features.circadian import cosinor


def _known_rhythm(mesor: float = 2.0, amplitude: float = 0.75, peak_hour: float = 16.0):
    """A rhythm's value at the centre of each hourly bin, where the fit places it."""
    hours = np.arange(24.0) + cosinor.BIN_CENTRE_H
    return mesor + amplitude * np.cos(2 * np.pi * (hours - peak_hour) / 24.0)


# --- where in its hour an observation sits ------------------------------------


def _hourly_means_of_a_cosine(peak_hour: float, days: int = 7) -> np.ndarray:
    """``(days, 24)`` hourly means of a cosine sampled every second -- what an
    hourly bin of a real signal is: the mean over ``[h, h + 1)``."""
    seconds = (np.arange(days * 86400) + 0.5) / 3600.0
    signal = 10.0 + 5.0 * np.cos(2 * np.pi * (seconds - peak_hour) / 24.0)
    return signal.reshape(days * 24, 3600).mean(axis=1).reshape(days, 24)


@pytest.mark.parametrize("peak_hour", [0.0, 3.25, 15.25, 15.5, 23.9])
def test_hourly_means_recover_the_true_peak_exactly(peak_hour):
    # A bin is the mean over its hour, so its time is the hour's centre. With
    # the centre, the peak of a cosine comes back exactly; labelled by the
    # bin's start it came back 0.5 h early, by its end (ActCR) 0.5 h late.
    matrix = _hourly_means_of_a_cosine(peak_hour)
    for fit in (cosinor.fit_cosinor_series(matrix), cosinor.fit_cosinor_profile(matrix.mean(axis=0))):
        assert fit is not None
        delta = (fit.acrophase - peak_hour + 12) % 24 - 12
        assert abs(delta) < 1e-9
        assert fit.mesor == pytest.approx(10.0)
        assert fit.r2 == pytest.approx(1.0)


def test_the_bin_label_moves_the_acrophase_and_nothing_else():
    # Fitting the same values one hour later in clock time -- as a later label
    # would -- moves only the acrophase, by exactly the hour.
    matrix = _hourly_means_of_a_cosine(15.25)
    later = np.roll(matrix.reshape(-1), 1).reshape(matrix.shape)
    a, b = cosinor.fit_cosinor_series(matrix), cosinor.fit_cosinor_series(later)
    assert (b.mesor, b.amplitude, b.r2) == pytest.approx((a.mesor, a.amplitude, a.r2))
    assert (b.acrophase - a.acrophase) % 24 == pytest.approx(1.0)


def _actcr_fixture() -> np.ndarray:
    """The input pinned against ``ActCR::ActCosinor`` below: a 7-day hourly
    cosine with deterministic disturbance, day 3 missing and 19:00 missing
    every day. Written as a formula so the R side can rebuild it exactly::

        i <- 0:(7*24-1); t <- i + 0.5
        y <- 10 + 5*cos(2*pi*(t-15.25)/24) + 1.5*sin(1.7*i) + 0.8*cos(0.31*i*i)
        y[(i %/% 24) == 3] <- NA; y[(i %% 24) == 19] <- NA
    """
    i = np.arange(7 * 24)
    t = i + 0.5
    y = 10 + 5 * np.cos(2 * np.pi * (t - 15.25) / 24) + 1.5 * np.sin(1.7 * i) + 0.8 * np.cos(0.31 * i * i)
    y[(i // 24) == 3] = np.nan
    y[(i % 24) == 19] = np.nan
    return y.reshape(7, 24)


def test_fit_cosinor_series_matches_actcr_actcosinor():
    # Pinned from ActCR 0.3.0 (the cosinor GGIR 3.3.2 calls):
    #   f <- ActCR::ActCosinor(x = y, window = 60)
    #   e <- ActCR::ActExtendCosinor(x = y, window = 60, export_ts = TRUE)
    #   f$params$mes, f$params$amp, f$params$acrotime,
    #   cor(e$cosinor_ts$original, e$cosinor_ts$fittedY)^2   # GGIR's R2
    # ActCR labels hourly bin h by its END (time 1..24), so its acrotime is
    # this package's centre-labelled acrophase plus half an hour.
    actcr_mesor, actcr_amp, actcr_acrotime, actcr_r2 = 10.0775986419, 5.1485136896, 15.8373506120, 0.9022023834
    fit = cosinor.fit_cosinor_series(_actcr_fixture())
    assert fit.mesor == pytest.approx(actcr_mesor, abs=1e-8)
    assert fit.amplitude == pytest.approx(actcr_amp, abs=1e-8)
    assert fit.r2 == pytest.approx(actcr_r2, abs=1e-8)
    assert fit.acrophase + 0.5 == pytest.approx(actcr_acrotime, abs=1e-8)


# --- profile-based variant ---------------------------------------------------


def test_fit_cosinor_profile_recovers_known_amplitude_and_acrophase():
    # y_h = M + A*cos(2*pi*(h - phi)/24), M=10, A=3, phi=6 (peak at hour 6)
    profile = _known_rhythm(mesor=10.0, amplitude=3.0, peak_hour=6.0)

    result = cosinor.fit_cosinor_profile(profile)

    assert result is not None
    np.testing.assert_allclose(result.mesor, 10.0, atol=1e-8)
    np.testing.assert_allclose(result.amplitude, 3.0, atol=1e-8)
    np.testing.assert_allclose(result.acrophase, 6.0, atol=1e-8)
    np.testing.assert_allclose(result.r2, 1.0, atol=1e-8)


def test_a_peak_at_midnight_is_0_and_never_24(monkeypatch):
    """The remainder of an angle a rounding error below zero is 24.0 itself, which is the hour 0."""
    assert np.float64(-1e-17) % 24 == 24.0
    seen = set()
    for amplitude in np.linspace(0.5, 50, 400):
        profile = 100 + amplitude * np.cos(2 * np.pi * cosinor.BIN_CENTRE_H / 24 + 2 * np.pi * np.arange(24) / 24)
        for fit in (cosinor.fit_cosinor_profile(profile), cosinor.fit_cosinor_series(np.tile(profile, (3, 1)))):
            assert 0 <= fit.acrophase < 24
            seen.add(fit.acrophase)
    assert 0.0 in seen
    # The solver's own answer, set to a peak a rounding error before midnight.
    monkeypatch.setattr(cosinor.np.linalg, "lstsq", lambda *a, **k: (np.array([1.0, 2.0, -1e-17]), None, None, None))
    assert cosinor.fit_cosinor_profile(np.arange(24.0)).acrophase == 0.0


def test_log1p_is_log_x_plus_one_with_no_unit_conversion():
    # The count analogue of GGIR's ENMO rule. On the same
    # values the ENMO rule is log(1000x + 1) -- log(x) + 6.9 for any non-zero
    # count -- which is why the two carry distinct names.
    values = np.array([0.0, 1.0, 99.0, np.nan])
    out = cosinor.apply_transform(values, "log1p")
    np.testing.assert_allclose(out[:3], np.log(values[:3] + 1.0))
    assert np.isnan(out[3])
    assert out[1] != cosinor.apply_transform(values, "log_mg_plus_1")[1]


def test_log1p_refuses_negative_input_like_the_enmo_rule():
    with pytest.raises(ValueError, match="non-negative"):
        cosinor.apply_transform(np.array([1.0, -1.0]), "log1p")


def test_check_transform_applies_binds_each_transform_to_its_unit():
    cosinor.check_transform_applies("log_mg_plus_1", "enmo")
    cosinor.check_transform_applies("log1p", "steps")
    cosinor.check_transform_applies("raw", "hr_avg")  # raw applies to anything
    with pytest.raises(ValueError, match="refused on signal_column 'steps'"):
        cosinor.check_transform_applies("log_mg_plus_1", "steps")
    with pytest.raises(ValueError, match="refused on signal_column 'hr_avg'"):
        cosinor.check_transform_applies("log1p", "hr_avg")
    with pytest.raises(ValueError, match="transform must be one of"):
        cosinor.check_transform_applies("sqrt", "enmo")


def test_fit_cosinor_profile_wrong_length_returns_none():
    assert cosinor.fit_cosinor_profile(np.zeros(23)) is None
    assert cosinor.fit_cosinor_profile(np.zeros(25)) is None


def test_fit_cosinor_profile_zero_variance_returns_none():
    assert cosinor.fit_cosinor_profile(np.full(24, 5.0)) is None


def test_fit_cosinor_profile_recovers_a_known_rhythm_exactly():
    # Ground truth rather than a plausibility band: a noiseless 24h cosine
    # with known MESOR/amplitude/peak-hour must come back exactly, which is
    # also what pins the acrophase convention (peak clock time, from
    # atan2(b2, b1) -- see the note in cosinor.py).
    result = cosinor.fit_cosinor_profile(_known_rhythm())

    assert result is not None
    assert result.mesor == pytest.approx(2.0)
    assert result.amplitude == pytest.approx(0.75)
    assert result.acrophase == pytest.approx(16.0)
    assert result.r2 == pytest.approx(1.0)


def test_fit_cosinor_profile_tolerates_missing_bins():
    # Replaces an earlier test that asserted a single NaN bin voided the fit.
    # That contract was deliberately dropped (GGIR fits with na.rm=TRUE), and
    # the old test passed only by accident: its all-zeros profile was
    # zero-variance, so it exited via the degenerate branch, never the NaN one.
    gapped = _known_rhythm()
    gapped[[3, 4, 11]] = np.nan  # e.g. a shower slot missing on every valid day

    result = cosinor.fit_cosinor_profile(gapped)

    # The model is still exactly identified by the surviving bins, so this is
    # not "close enough" -- it is the same fit.
    assert result is not None
    assert result.mesor == pytest.approx(2.0)
    assert result.amplitude == pytest.approx(0.75)
    assert result.acrophase == pytest.approx(16.0)


def test_fit_cosinor_profile_returns_none_below_the_minimum_populated_bins():
    profile = np.full(24, np.nan)
    profile[[0, 6, 12]] = [1.0, 2.0, 1.0]  # 3 bins: identified but zero residual df

    assert cosinor.fit_cosinor_profile(profile) is None
    assert cosinor.MIN_POPULATED_BINS_FOR_FIT == 4


# --- series-based variant ----------------------------------------------------


def test_fit_cosinor_series_recovers_a_known_rhythm_exactly():
    # Same rhythm repeated on 7 identical days: the series fit must recover
    # it exactly, same as the profile fit does.
    matrix = np.tile(_known_rhythm(), (7, 1))

    result = cosinor.fit_cosinor_series(matrix)

    assert result is not None
    assert result.mesor == pytest.approx(2.0)
    assert result.amplitude == pytest.approx(0.75)
    assert result.acrophase == pytest.approx(16.0)
    assert result.r2 == pytest.approx(1.0)


def test_fit_cosinor_series_wrong_shape_returns_none():
    assert cosinor.fit_cosinor_series(np.zeros(24)) is None  # 1-D
    assert cosinor.fit_cosinor_series(np.zeros((7, 23))) is None


def test_fit_cosinor_series_ignores_row_order():
    # Phase comes from hour-of-day (the column index), not from position in
    # the series -- unlike compute_iv, which depends on row order. Shuffling
    # days must not move the fit at all.
    rng = np.random.default_rng(0)
    matrix = _known_rhythm() + rng.normal(scale=0.05, size=(7, 24))

    ordered = cosinor.fit_cosinor_series(matrix)
    shuffled = cosinor.fit_cosinor_series(matrix[[4, 0, 6, 2, 1, 5, 3]])

    assert ordered is not None and shuffled is not None
    assert ordered.mesor == pytest.approx(shuffled.mesor)
    assert ordered.amplitude == pytest.approx(shuffled.amplitude)
    assert ordered.acrophase == pytest.approx(shuffled.acrophase)
    assert ordered.r2 == pytest.approx(shuffled.r2)


def test_fit_cosinor_series_tolerates_missing_days_and_hours():
    matrix = np.tile(_known_rhythm(), (7, 1))
    matrix[2, :] = np.nan  # a whole invalid day, per the raw_hourly contract
    matrix[5, [3, 4]] = np.nan  # individual missing hours

    result = cosinor.fit_cosinor_series(matrix)

    assert result is not None
    assert result.mesor == pytest.approx(2.0)
    assert result.acrophase == pytest.approx(16.0)


# --- the property that motivates shipping both -------------------------------


def test_profile_and_series_agree_on_rhythm_parameters_but_not_r2():
    # This is the whole reason both variants exist. Day-averaging is an exact
    # reweighting of the same OLS problem, so the rhythm parameters survive
    # it; but it removes between-day variance *before* the fit, so the
    # profile-based r2 is inflated relative to the series-based one; this
    # reproduces the direction on a synthetic rhythm with day-to-day noise.
    rng = np.random.default_rng(7)
    matrix = _known_rhythm() + rng.normal(scale=0.4, size=(7, 24))

    series = cosinor.fit_cosinor_series(matrix)
    profile = cosinor.fit_cosinor_profile(np.nanmean(matrix, axis=0))

    assert series is not None and profile is not None
    assert profile.mesor == pytest.approx(series.mesor, abs=1e-9)
    assert profile.amplitude == pytest.approx(series.amplitude, rel=0.02)
    assert profile.acrophase == pytest.approx(series.acrophase, abs=0.25)

    # The r2 values are NOT interchangeable -- that is the point.
    assert profile.r2 > series.r2
    assert profile.r2 - series.r2 > 0.2


# --- input transform ---------------------------------------------------------


def test_apply_transform_log_mg_plus_1_matches_ggir_expression():
    # GGIR: Xi_mg = Xi_g * 1000; Xi_log = log(Xi_mg + 1). Transcribed here so
    # the test fails if our formula drifts from GGIR's rather than from a
    # paraphrase of it. (GGIR reaches mg via a units-guessing heuristic --
    # `if (max < 13 && mean < 1)` -- which we deliberately replace with a
    # deterministic conversion, since this package knows its own units.)
    values_g = np.array([0.0, 0.002, 0.05, 0.3])
    expected = np.log(values_g * 1000.0 + 1.0)

    np.testing.assert_allclose(cosinor.apply_transform(values_g, "log_mg_plus_1"), expected)


def test_apply_transform_keeps_zero_finite():
    # ENMO is genuinely 0 for long stretches of a still night; the +1 is what
    # keeps those samples in the fit instead of turning them into -inf.
    assert cosinor.apply_transform(np.array([0.0]), "log_mg_plus_1")[0] == 0.0


def test_apply_transform_raw_is_identity_and_preserves_nan():
    values = np.array([0.0, 0.5, np.nan])
    out = cosinor.apply_transform(values, "raw")
    np.testing.assert_array_equal(out[:2], values[:2])
    assert np.isnan(out[2])


def test_apply_transform_propagates_nan():
    out = cosinor.apply_transform(np.array([0.01, np.nan]), "log_mg_plus_1")
    assert not np.isnan(out[0])
    assert np.isnan(out[1])


def test_apply_transform_rejects_unknown_transform():
    with pytest.raises(ValueError, match="transform must be one of"):
        cosinor.apply_transform(np.array([0.1]), "sqrt")


def test_apply_transform_rejects_negative_values_under_log():
    with pytest.raises(ValueError, match="non-negative"):
        cosinor.apply_transform(np.array([0.1, -0.2]), "log_mg_plus_1")


def test_transform_before_averaging_is_not_the_same_as_after():
    # Why windowing/classical.py transforms the hourly matrix once, before the
    # profile is derived from it: log(mean(x)) != mean(log(x)), so doing it
    # in the other order would make the two variants views of different data.
    matrix = np.array([[0.001, 0.20], [0.30, 0.002]])
    transform_then_average = np.nanmean(cosinor.apply_transform(matrix, "log_mg_plus_1"), axis=0)
    average_then_transform = cosinor.apply_transform(np.nanmean(matrix, axis=0), "log_mg_plus_1")

    assert not np.allclose(transform_then_average, average_then_transform)


def test_module_docstring_no_longer_has_the_stale_src_header():
    assert "src/cosinor.py" not in (cosinor.__doc__ or "")


def test_is_valid_cosinor_window_was_retired():
    # Its ad hoc ">=48 valid HR observations" threshold duplicated (and could
    # disagree with) windowing/classical.py's centralized QC design -- removed
    # rather than kept as a second, uncoordinated policy.
    assert not hasattr(cosinor, "is_valid_cosinor_window")


def test_the_ambiguous_fit_cosinor_name_is_gone():
    # Renamed to fit_cosinor_profile when the series-based variant landed:
    # with two variants, an unqualified "fit_cosinor" no longer says which
    # one a caller gets.
    assert not hasattr(cosinor, "fit_cosinor")
