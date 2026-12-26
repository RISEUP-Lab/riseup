"""An alarm grid (``analysis.novelty.calibrate.parse_grid``): its blocks expanded in order, its refusals named, and
what the scoring configuration hashes of it.

A grid is a list of blocks ``{"top_m": [...], "alarm_policies": [...]}``, each every *M* (outer) with every policy,
the grid their union; ``parse_downstream`` is one block by the same rules. The record is the grid's content: the
configurations in order, never the grid's name nor how its blocks are written.
"""

from __future__ import annotations

import pytest

from riseup.analysis.novelty import calibrate
from riseup.models import schema as models_schema
from riseup.models.io import runs
from riseup.models.novelty import scorer

BUDGET = {"strict": 1.0, "lenient": 2.0}
BASE = [{"policy": "threshold"}, {"policy": "k_of_n", "k": 2, "n": 3}, {"policy": "cusum", "reference": 0.5}]
DOMAIN = [{"policy": "domain_cusum", "reference": 0.1, "r": 1}, {"policy": "domain_ewma", "lambda": 0.05, "r": 2}]


def _labels(grid) -> list[str]:
    return [c.label() for c in grid.configurations()]


def test_the_blocks_expand_in_order_each_m_outer():
    grid = calibrate.parse_grid("g", BUDGET, [{"top_m": [1, 2], "alarm_policies": BASE},
                                              {"top_m": [1], "alarm_policies": DOMAIN}], quiet_period=90)
    assert _labels(grid) == ["M1:threshold", "M1:k_of_n(2,3)", "M1:cusum(0.5)", "M2:threshold", "M2:k_of_n(2,3)",
                             "M2:cusum(0.5)", "M1:domain_cusum(0.1,r1)", "M1:domain_ewma(0.05,r2)"]
    assert grid.top_m == (1, 2)
    assert [p.label() for p in grid.policies] == ["threshold", "k_of_n(2,3)", "cusum(0.5)", "domain_cusum(0.1,r1)",
                                                 "domain_ewma(0.05,r2)"]
    assert grid.budgets == BUDGET and grid.quiet_period == 90


def test_parse_downstream_is_one_block_of_parse_grid():
    one = calibrate.parse_downstream(BUDGET, [1, 2], BASE, quiet_period=7)
    assert one == calibrate.parse_grid("anything", BUDGET, [{"top_m": [1, 2], "alarm_policies": BASE}], quiet_period=7)


def test_the_record_is_the_ordered_configurations_whatever_the_blocks_or_the_name():
    one = calibrate.parse_grid("a", BUDGET, [{"top_m": [1, 2], "alarm_policies": BASE[:1]}], quiet_period=7)
    two = calibrate.parse_grid("b", BUDGET, [{"top_m": [1], "alarm_policies": BASE[:1]},
                                             {"top_m": [2], "alarm_policies": BASE[:1]}], quiet_period=7)
    assert one.record() == two.record()
    assert one.record()["configurations"] == [{"top_m": 1, "alarm_policy": {"policy": "threshold"}},
                                              {"top_m": 2, "alarm_policy": {"policy": "threshold"}}]
    assert set(one.record()) == {"budget", "configurations", "quiet_period_days", "population", "candidates",
                                 "threshold_rule", "choice"}
    # Another order is another grid: an exact tie is drawn over the tied labels in the grid's order.
    other = calibrate.parse_grid("a", BUDGET, [{"top_m": [2, 1], "alarm_policies": BASE[:1]}], quiet_period=7)
    assert runs.h16(other.record()) != runs.h16(one.record())


def test_the_values_of_m_have_one_definition():
    assert scorer.TOP_M is models_schema.TOP_M == (1, 2)
    with pytest.raises(ValueError, match=r"alarm_grids\.g\[0\]: top_m is a non-empty list of distinct values among "
                                         r"\[1, 2\]"):
        calibrate.parse_grid("g", BUDGET, [{"top_m": [3], "alarm_policies": BASE}], quiet_period=7)


@pytest.mark.parametrize("grid, message", [
    ({"top_m": [1], "alarm_policies": BASE}, r"alarm_grids\.g: an alarm grid is a non-empty list of blocks"),
    ([["top_m", "alarm_policies"]], r"alarm_grids\.g\[0\]: a block is exactly"),
    ([{"top_m": [1], "alarm_policies": BASE}, {"top_m": [1], "alarm_policies": [{"policy": "cusum", "reference": 2}]},
      {"top_m": [1], "alarm_policies": BASE[1:2]}], r"alarm_grids\.g\[2\]: the grid repeats M1:k_of_n\(2,3\)"),
    ([{"top_m": [1], "alarm_policies": [{"policy": "k_of_n", "k": 4, "n": 3}]}],
     r"alarm_grids\.g\[0\]\.alarm_policies\[0\]: alarm policy 'k_of_n': 1 <= k <= n"),
])
def test_a_grid_off_its_form_is_refused_naming_where(grid, message):
    with pytest.raises(ValueError, match=message):
        calibrate.parse_grid("g", BUDGET, grid, quiet_period=7)


def test_the_budget_and_the_quiet_period_are_checked_for_every_grid():
    with pytest.raises(ValueError, match="budget is"):
        calibrate.parse_grid("g", {"strict": 0}, [{"top_m": [1], "alarm_policies": BASE}], quiet_period=7)
    with pytest.raises(ValueError, match="at least one day"):
        calibrate.parse_grid("g", BUDGET, [{"top_m": [1], "alarm_policies": BASE}], quiet_period=0)
