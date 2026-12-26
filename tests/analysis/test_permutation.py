"""``analysis.permutation``: a permutation control read on the mean of its draws, and the original's p-value.

With no leak every draw's expected
AUROC is exactly 0.5, so the draws' mean is tested against 0.5, two-sided
(Student's t on the draws' own standard deviation, B - 1 degrees of freedom);
fewer than 20 draws are read and marked weak, one draw is not read; the original
rung's permutation p-value is (k + 1) / (B + 1).
An experiment's *m* tested readings are
each read at 5 % / *m* (Bonferroni), so one reading is read at 5 % and the two of
one control under ``single_split`` at 2.5 % each. Every number here is made up,
and each expected value is worked out in the test.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from riseup.analysis import permutation


def _draws(shift: float, *, spread: float = 0.05, n: int = 20) -> list[float]:
    """``n`` draws, half at 0.5 + shift + spread and half at 0.5 + shift - spread.

    Their mean is 0.5 + shift and their standard deviation spread * sqrt(n / (n - 1)), so
    t = shift * sqrt(n - 1) / spread.
    """
    return [0.5 + shift + (spread if i % 2 else -spread) for i in range(n)]


def _shift_for(t: float, *, spread: float = 0.05, n: int = 20) -> float:
    return t * spread / math.sqrt(n - 1)


def _read(values) -> dict:
    """One reading, the experiment's only one (*m* = 1): read at the whole 5 %."""
    return permutation.read_draws(values, family_size=1)


def test_the_mean_far_above_chance_is_flagged_above():
    reading = _read(_draws(0.1))
    assert reading["flagged"] and reading["side"] == permutation.ABOVE
    assert reading["n_draws"] == 20 and reading["df"] == 19 and reading["mark"] is None
    assert reading["mean"] == pytest.approx(0.6)
    assert reading["sd"] == pytest.approx(0.05 * math.sqrt(20 / 19))
    assert reading["t"] == pytest.approx(0.1 * math.sqrt(19) / 0.05)
    assert reading["level"] == 0.05 == reading["family_level"] and reading["family_size"] == 1


def test_the_mean_far_below_chance_is_flagged_below():
    """Below chance by more than the spread allows is flagged too (a defect such as a flipped label)."""
    reading = _read(_draws(-0.1))
    assert reading["flagged"] and reading["side"] == permutation.BELOW
    assert reading["t"] == pytest.approx(-0.1 * math.sqrt(19) / 0.05)


def test_draws_around_chance_are_not_flagged():
    reading = _read(_draws(0.0))
    assert not reading["flagged"] and reading["side"] is None and reading["t"] == pytest.approx(0.0)


@pytest.mark.parametrize("sign", [1, -1])
def test_the_threshold_is_two_sided_at_five_percent_on_b_minus_one_degrees_of_freedom(sign):
    """At 20 draws the critical t is 2.0930 (19 degrees of freedom, 2.5 % in each tail). A t of 2.09 is not
    flagged -- it would be one-sided (1.729) or on 20 degrees of freedom (2.0860) -- and a t of 2.10 is."""
    assert _read(_draws(sign * 0.1))["t_critical"] == pytest.approx(2.0930240544, abs=1e-9)
    inside = _read(_draws(sign * _shift_for(2.09)))
    assert inside["t"] == pytest.approx(sign * 2.09) and not inside["flagged"]
    beyond = _read(_draws(sign * _shift_for(2.10)))
    assert beyond["flagged"] and beyond["side"] == (permutation.ABOVE if sign > 0 else permutation.BELOW)


def test_fewer_than_twenty_draws_are_read_and_marked_weak():
    """Run and read, marked; its critical t is the wider one of its own degrees of freedom."""
    reading = _read(_draws(0.1, n=5))
    assert reading["mark"] == permutation.WEAK == "weak: fewer than 20 draws"
    assert reading["flagged"] and reading["side"] == permutation.ABOVE and reading["df"] == 4
    assert reading["t_critical"] == pytest.approx(2.7764451052, abs=1e-9)
    assert _read(_draws(0.1, n=19))["mark"] == permutation.WEAK
    assert _read(_draws(0.1, n=20))["mark"] is None


def test_one_draw_is_not_read():
    """One draw has no spread, so it is not read, whatever its value."""
    reading = _read([0.9])
    assert reading["mark"] == permutation.NOT_READ and not reading["flagged"] and reading["side"] is None
    assert reading["n_draws"] == 1 and reading["mean"] == 0.9
    assert reading["sd"] is None and reading["t"] is None and reading["df"] is None and reading["t_critical"] is None
    assert reading["level"] is None  # it tests nothing


def test_draws_with_no_spread_are_flagged_only_off_chance():
    """Identical draws give no t (no spread to divide by): flagged when their mean is not 0.5, on its side."""
    off = _read([0.6] * 20)
    assert off["flagged"] and off["side"] == permutation.ABOVE and off["t"] is None and off["sd"] == 0.0
    on = _read([0.5] * 20)
    assert not on["flagged"] and on["t"] is None
    # A mean off chance by floating-point rounding only is chance.
    rounding = _read([math.nextafter(0.5, 1.0)] * 20)
    assert not rounding["flagged"] and rounding["side"] is None


@pytest.mark.parametrize("bad", [[], [0.5, float("nan")], [0.5, float("inf")]])
def test_no_draw_or_a_draw_with_no_value_is_refused(bad):
    with pytest.raises(ValueError, match="draw"):
        _read(bad)


@pytest.mark.parametrize("sign", [1, -1])
def test_two_readings_are_each_read_at_half_the_family_level(sign):
    """One control under single_split, read on task_select and task_evaluate, is two readings, each at
    2.5 % (1.25 % in each tail): at 20 draws the critical t is 2.4334, so a t of 2.2 -- beyond 5 %'s 2.093 -- is
    no longer flagged, and a t of 2.45 is."""
    inside, beyond = permutation.read_family([_draws(sign * _shift_for(2.2)), _draws(sign * _shift_for(2.45))])
    for reading in (inside, beyond):
        assert reading["family_size"] == 2 and reading["family_level"] == 0.05
        assert reading["level"] == pytest.approx(0.025)
        assert reading["t_critical"] == pytest.approx(2.4334402114, abs=1e-9)
    assert inside["t"] == pytest.approx(sign * 2.2) and not inside["flagged"] and inside["side"] is None
    assert beyond["flagged"] and beyond["side"] == (permutation.ABOVE if sign > 0 else permutation.BELOW)
    # The same t, the experiment's only reading (nested_cv: m = 1), is flagged at 5 %.
    (alone,) = permutation.read_family([_draws(sign * _shift_for(2.2))])
    assert alone["family_size"] == 1 and alone["level"] == 0.05 and alone["flagged"]
    assert alone == _read(_draws(sign * _shift_for(2.2)))


def test_a_one_draw_reading_takes_no_share_of_the_family_level():
    """A reading of one draw tests nothing: m counts only readings of two draws or more."""
    assert permutation.family_size([20, 20, 1, 5]) == 3 and permutation.family_size([1, 1]) == 0
    one, twenty = permutation.read_family([[0.9], _draws(0.0)])
    assert one["mark"] == permutation.NOT_READ and one["level"] is None and not one["flagged"]
    assert twenty["family_size"] == one["family_size"] == 1 and twenty["level"] == 0.05
    assert [r["level"] for r in permutation.read_family([[0.9], [0.1]])] == [None, None]


def test_the_level_of_a_reading_is_the_family_level_over_m():
    assert permutation.reading_level(1) == permutation.FAMILY_LEVEL == 0.05
    assert permutation.reading_level(2) == pytest.approx(0.025)
    assert permutation.reading_level(4) == pytest.approx(0.0125)
    with pytest.raises(ValueError, match="at least one"):
        permutation.reading_level(0)
    with pytest.raises(ValueError, match="at least one"):
        permutation.read_draws(_draws(0.1), family_size=0)


def test_a_level_reads_in_words_without_rounding_it_away():
    """2.5 % prints as 2.5 %, never 2 % or 3 %; the rule beside it names the experiment's readings."""
    assert [permutation.percent(v) for v in (0.05, 0.025, 0.05 / 3, 0.0125, 0.01)] == [
        "5 %", "2.5 %", "1.67 %", "1.25 %", "1 %"]
    two = permutation.read_family([_draws(0.0), _draws(0.0)])[0]
    assert permutation.level_words(two) == "2.5 %: 5 % over the experiment's 2 readings"
    assert permutation.level_words(_read(_draws(0.0))) == "5 %: the experiment's one reading"


def test_the_permutation_p_value_counts_the_draws_reaching_the_original():
    """(k + 1) / (B + 1), a draw equal to the original reaching it; its floor is 1 / (B + 1)."""
    draws = [0.40, 0.45, 0.50, 0.55, 0.60] * 4  # 20 draws, four of each value
    none = permutation.permutation_p_value(0.662, draws)
    assert (none["n_draws"], none["n_reaching"]) == (20, 0)
    assert none["p_value"] == pytest.approx(1 / 21) == none["p_floor"]
    assert round(none["p_floor"], 3) == 0.048  # the floor the docs quote at 20 draws
    ties = permutation.permutation_p_value(0.55, draws)
    assert ties["n_reaching"] == 8 and ties["p_value"] == pytest.approx(9 / 21)
    assert permutation.permutation_p_value(0.1, draws)["p_value"] == 1.0
    assert round(permutation.permutation_p_value(0.9, [0.5] * permutation.REPORT_MIN_DRAWS)["p_value"], 3) == 0.010


def test_a_draw_that_ties_the_original_as_another_float_reaches_it():
    """The demo's draws hold an AUROC of 21/36 as both 0.5833333333333333 and 0.5833333333333334: a draw one unit
    in the last place below the real model's score scored as well as it and is counted, so the p-value is not too
    small by 1 / (B + 1) for each such draw."""
    low, high = 0.5833333333333333, 0.5833333333333334
    draws = [low] * 3 + [0.5] * 17  # 20 draws, three tied with the original below it as floats
    read = permutation.permutation_p_value(high, draws)
    assert (read["n_draws"], read["n_reaching"]) == (20, 3) and read["p_value"] == pytest.approx(4 / 21)
    assert permutation.permutation_p_value(high + 1e-9, draws)["n_reaching"] == 0  # a real difference is not a tie


def test_the_p_value_refuses_an_original_or_a_draw_with_no_value():
    with pytest.raises(ValueError, match="original"):
        permutation.permutation_p_value(float("nan"), [0.5, 0.6])
    with pytest.raises(ValueError, match="draw"):
        permutation.permutation_p_value(0.6, [0.5, np.nan])
