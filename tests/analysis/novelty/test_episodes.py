"""``analysis.metrics.episodes``: the hit stretch, a record inside it, and the episode metrics on hand counts.

The arithmetic half of the episode metrics' acceptance: the evaluation (``analysis.novelty``) runs
the alarms and hands these functions its counts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from riseup.analysis.metrics import episodes, registry
from riseup.models import schema


def _starts(*rows):
    return pd.DataFrame({"participant_id": pd.array([r[0] for r in rows], dtype="string"),
                         "anchor": pd.to_datetime([r[1] for r in rows]),
                         "hot_pre": [56] * len(rows), "hot_post": [7] * len(rows)})


def _known(*rows):
    return pd.DataFrame({"participant_id": pd.array([r[0] for r in rows], dtype="string"),
                         "label_start": pd.to_datetime([r[1] for r in rows])})


def test_the_hit_stretch_is_the_hot_window_before_the_anchor_and_the_late_window_runs_to_hot_post():
    got = episodes.hit_stretches(_starts(("p1", "2022-05-27")), None).iloc[0]
    assert got["stretch_start"] == pd.Timestamp("2022-04-01") and got["stretch_end"] == pd.Timestamp("2022-05-26")
    assert got["late_start"] == pd.Timestamp("2022-05-27") and got["late_end"] == pd.Timestamp("2022-06-03")
    assert got["stretch_days"] == 56 and not got["shortened"]


def test_a_record_inside_the_stretch_ends_it_the_day_before_the_earliest_one():
    starts = _starts(("p1", "2022-05-27"), ("p2", "2022-05-27"), ("p3", "2022-05-27"), ("p4", "2022-05-27"),
                     ("p5", "2022-05-27"))
    known = _known(("p2", "2022-05-10"),                          # inside: ends it on 9 May
                   ("p3", "2022-04-01"),                          # the stretch's first day: empties it
                   ("p4", "2022-03-31"), ("p4", "2022-05-27"),    # before the stretch, and the anchor: neither
                   ("p5", "2022-05-20"), ("p5", "2022-05-01"),    # two inside: the earliest
                   ("p9", "2022-05-01"))                          # someone else's record ends no one's stretch
    got = episodes.hit_stretches(starts, known).set_index("participant_id")
    assert got["shortened"].to_dict() == {"p1": False, "p2": True, "p3": True, "p4": False, "p5": True}
    assert got["stretch_days"].to_dict() == {"p1": 56, "p2": 39, "p3": 0, "p4": 56, "p5": 30}
    assert got.loc["p2", "stretch_end"] == pd.Timestamp("2022-05-09")
    assert got.loc["p3", "stretch_end"] < got.loc["p3", "stretch_start"]
    # From the record to the anchor + hot_post is the late window.
    assert got.loc["p2", "late_start"] == pd.Timestamp("2022-05-10")
    assert got.loc["p5", "late_start"] == pd.Timestamp("2022-05-01")
    assert got.loc["p1", "late_start"] == pd.Timestamp("2022-05-27")
    assert (got["late_end"] == pd.Timestamp("2022-06-03")).all()


def test_a_record_shortens_only_the_stretch_it_falls_in_for_a_person_with_two_starts():
    starts = _starts(("p1", "2022-05-27"), ("p1", "2023-05-27"))
    got = episodes.hit_stretches(starts, _known(("p1", "2023-05-01"))).reset_index(drop=True)
    assert got["shortened"].tolist() == [False, True] and got["stretch_days"].tolist() == [56, 30]


def test_sensitivity_and_late_share_are_weighted_shares():
    hits = np.array([1, 0, 1, 1])
    assert episodes.sensitivity(None, hits) == 0.75
    # A people-resampling draw: the first start twice, the second not at all.
    assert episodes.sensitivity(None, hits, sample_weight=np.array([2, 0, 1, 1])) == 1.0
    with pytest.raises(ValueError, match="at least one scored start"):
        episodes.sensitivity(None, np.array([]))


def test_the_false_alarm_rate_is_pooled_per_cold_person_year():
    # Two people: 365 cold days with 1 false alarm, 730.5 with 2 -- 3 alarms over 1,095.5 / 365.25 years.
    days, alarms = np.array([365.0, 730.5]), np.array([1, 2])
    assert episodes.false_alarm_rate(days, alarms) == pytest.approx(3 / (1095.5 / 365.25))
    assert episodes.false_alarm_rate(days, alarms, sample_weight=np.array([0, 1])) == pytest.approx(2 / 2.0)
    with pytest.raises(ValueError, match="cold day"):
        episodes.false_alarm_rate(np.array([0.0]), np.array([0]))


def test_the_median_lead_repeats_each_hit_by_its_draw_weight():
    leads = np.array([3.0, 10.0, 40.0])
    assert episodes.lead_time_median(None, leads) == 10.0
    assert episodes.lead_time_median(None, leads, sample_weight=np.array([3, 1, 0])) == 3.0
    with pytest.raises(TypeError, match="whole-number"):
        episodes.lead_time_median(None, leads, sample_weight=np.array([0.5, 1, 1]))
    with pytest.raises(ValueError, match="at least one hit"):
        episodes.lead_time_median(None, np.array([]))


def test_floor_a_averages_each_starts_own_chance_over_its_stretch():
    # A stretch of at most R days holds at most one alarm, so its chance is the expected number
    # of alarms in it, p * L. At p = 0.1 a window: 0.1 and 0.2 (the independent-days form would give 0.19); an emptied
    # stretch no detector can hit; and a chance is never above 1 (20 windows at 0.1).
    assert episodes.chance_analytic(np.array([1, 2, 0]), 0.1) == pytest.approx((0.1 + 0.2 + 0.0) / 3)
    assert episodes.chance_analytic(np.array([20, 5]), 0.1) == pytest.approx((1.0 + 0.5) / 2)
    # At one alarm a year, a 56-day stretch scored every day: 56 / 365.25 = 0.153, not 1 - exp(-0.153) = 0.142.
    assert episodes.chance_analytic(np.array([56]), 1 / 365.25) == pytest.approx(0.1533, abs=1e-4)
    with pytest.raises(ValueError, match="at least one scored start"):
        episodes.chance_analytic(np.array([]), 0.1)


def test_floor_a_applies_only_where_no_stretch_is_longer_than_the_refractory_period():
    # R = 56: stretches of 56 and 39 calendar days hold at most one alarm each; one of 112 can
    # hold two (alarms on its days 0 and 56), so the form is not exact and the note names floor (b).
    assert episodes.analytic_floor_applies(np.array([56, 39, 0]), 56)
    assert episodes.analytic_floor_applies(np.array([], dtype="int64"), 7)
    assert not episodes.analytic_floor_applies(np.array([56, 112]), 56)
    assert episodes.analytic_floor_note(np.array([56, 39]), 56) is None
    assert episodes.analytic_floor_note(np.array([56, 112, 80]), 56) == (
        "not applicable: a stretch longer than the refractory period (R = 56 < 112 days) can hold two alarms; "
        "read chance_time_shift (floor b)")
    assert episodes.analytic_floor_note(np.array([56]), 7).startswith(episodes.NOT_APPLICABLE)
    # An emptied stretch (0 days: a record emptied it, or a lead left nothing of it) decides nothing.
    assert episodes.analytic_floor_applies(np.array([0, 0]), 7)
    assert episodes.analytic_floor_note(np.array([0, 14, 3]), 7).startswith(
        "not applicable: a stretch longer than the refractory period (R = 7 < 14 days)")


def test_a_budget_above_one_alarm_every_refractory_period_is_unreachable_by_construction():
    # At R = 56 a detector raises at most 365.25 / 56 = 6.52 alarms a person-year: a budget of 12 is met by every
    # candidate, so its rows read the smallest one, and say so; 4 is within reach. At R = 7 the ceiling is 52.18.
    assert episodes.budget_note(4.0, 56) is None and episodes.budget_note(12.0, 7) is None
    assert episodes.budget_note(12.0, 56) == (
        "unreachable by construction: at R = 56 a detector raises at most 365.25 / R = 6.52 alarms a cold "
        "person-year, below this budget of 12, so every candidate meets it and these rows read the smallest; "
        "not a failure")


def test_the_reported_metrics_are_registered_for_the_novelty_kind_and_only_the_improvement_chooses():
    assert registry.metric_names(schema.NOVELTY) == sorted([*episodes.REPORTED_METRICS, "lead_time_median"])
    target = registry.get_metric("improvement_over_chance", schema.NOVELTY)
    assert target.selectable and target.reads == registry.SCORES and target.greater_is_better
    assert registry.get_metric("false_alarms_per_person_year", schema.NOVELTY).greater_is_better is False
    for name in (*episodes.REPORTED_METRICS[1:], "lead_time_median"):
        assert not registry.get_metric(name, schema.NOVELTY).selectable
    assert {registry.family_of(n) for n in registry.metric_names(schema.NOVELTY)} == {"novelty"}
