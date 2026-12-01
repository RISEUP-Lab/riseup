"""How a matched set is scored: the ``matched_scoring`` setting and the common-range trim, on invented specs and units.

The ``matched`` reading always scores each member over the case's period, ``matched_common`` the sets
trimmed to the range of dates every member covers (``tasks.units.common_dates``).
"""

from __future__ import annotations

import pandas as pd
import pytest

from riseup.models import experiment as ex
from riseup.models import schema
from riseup.models.tasks import units as task_units
from tests.models.tasks._frames import PRIMARY

DAY = pd.Timedelta(1, "D")


def _raw(**changes):
    """An invented experiment on a matched task."""
    raw = {
        "task": {**PRIMARY, "matched": True},
        "protocol": "nested_cv",
        "inner": "holdout",
        "weighting": "per_person",
        "level_aggregation": {"units": "mean_probability", "blocks": "mean"},
        "rungs": {"dummy": {"model": "dummy_random", "sources": []}},
        "selection": {"metric": "auroc", "level": "person"},
        "metrics": {"report": ["auroc"], "threshold_policy": None},
        "bootstrap": {"n": 10, "seed": 0},
        "seed": 0,
    }
    raw.update(changes)
    return raw


# --- the setting ------------------------------------------------------------------------------


def test_absent_is_t17s_rule_and_is_not_recorded():
    spec = ex.load_experiment(_raw())
    assert spec.matched_dates == ("case_period",) and spec.matched_readings == ("matched",)
    assert "matched_scoring" not in spec.raw


@pytest.mark.parametrize("dates", ["case_period", ["case_period"]])
def test_case_period_alone_is_the_same_question_as_absent(dates):
    spec = ex.load_experiment(_raw(matched_scoring={"dates": dates}))
    assert spec.raw == ex.load_experiment(_raw()).raw


def test_two_rules_give_two_readings_named_by_rule_the_first_primary():
    spec = ex.load_experiment(_raw(matched_scoring={"dates": ["case_period", "common"]}))
    assert spec.matched_readings == ("matched", "matched_common")
    assert spec.raw["matched_scoring"] == {"dates": ["case_period", "common"]}
    flipped = ex.load_experiment(_raw(matched_scoring={"dates": ["common", "case_period"]}))
    assert flipped.matched_readings == ("matched_common", "matched")
    assert ex.load_experiment(_raw(matched_scoring={"dates": "common"})).matched_readings == ("matched_common",)
    assert set(ex.MATCHED_READING.values()) == set(schema.MATCHED_ANALYSES)


@pytest.mark.parametrize("scoring, message", [
    ({"dates": "pairwise"}, "names"),
    ({"dates": ["common", "common"]}, "distinct"),
    ({"dates": []}, "distinct"),
    ({"rule": "common"}, "matched_scoring must be"),
    ("common", "matched_scoring must be"),
])
def test_a_malformed_setting_is_refused(scoring, message):
    with pytest.raises(ex.ExperimentError, match=message):
        ex.load_experiment(_raw(matched_scoring=scoring))


def test_the_setting_is_refused_on_a_task_without_matched_sets():
    raw = _raw(matched_scoring={"dates": ["case_period", "common"]})
    raw["task"]["matched"] = False
    with pytest.raises(ex.ExperimentError, match="reads none"):
        ex.load_experiment(raw)


# --- the trim ---------------------------------------------------------------------------------


def _members(rows):
    """Matched units from ``(set_id, participant_id, role, first_day_offset)``: one 7-day unit each."""
    records = []
    for set_id, pid, role, day in rows:
        start = pd.Timestamp("2022-01-03") + day * DAY
        target = "case" if role == "case" else "control"
        records.append({"participant_id": pid, "window_start": start, "window_end": start + 7 * DAY,
                        "outer_fold": 0, "label_state": target, "target": target, "representative": False,
                        "set_id": set_id, "role": role})
    return pd.DataFrame(records, columns=task_units.UNITS_COLUMNS).astype(task_units.UNITS_DTYPES)


def test_one_short_control_trims_every_member_of_its_set():
    units = _members(
        [(1, "A", "case", d) for d in (0, 7, 14, 21, 28)]          # case: days 0-35
        + [(1, "B", "control", d) for d in (0, 7, 14, 21, 28)]     # full control
        + [(1, "C", "control", d) for d in (7, 14)])               # short control: days 7-21
    kept, counts = task_units.common_dates(units)
    starts = kept.groupby("participant_id", observed=True)["window_start"].agg(["min", "max"])
    assert (starts["min"] == pd.Timestamp("2022-01-10")).all() and (starts["max"] == pd.Timestamp("2022-01-17")).all()
    assert counts == {"units_dropped": 6, "members_dropped": 0, "sets_dropped": 0, "units": 12, "members": 3,
                      "sets": 1, "n_participants": 3}


def test_a_reused_control_is_trimmed_by_each_set_on_its_own_and_a_member_with_nothing_left_drops():
    units = _members(
        [(1, "A", "case", d) for d in (0, 7)] + [(1, "B", "control", d) for d in (0, 7, 14)]
        # set 2: B reused over other dates; its case starts after B's last unit: the set loses its members
        + [(2, "D", "case", d) for d in (70, 77)] + [(2, "B", "control", 63)])
    kept, counts = task_units.common_dates(units)
    set_one = kept[kept["set_id"] == 1]
    assert len(set_one) == 4 and set_one["window_end"].max() == pd.Timestamp("2022-01-17")
    assert kept[kept["set_id"] == 2].empty
    assert counts["sets_dropped"] == 1 and counts["members_dropped"] == 2 and counts["n_participants"] == 3
